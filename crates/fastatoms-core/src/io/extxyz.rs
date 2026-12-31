use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::sync::Mutex;

use memmap2::Mmap;
use once_cell::sync::Lazy;

use crate::calculators::voigt_to_matrix;
use crate::core::atoms::Atoms;
use crate::core::elements::symbol_from_number;
use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::util::text::{format_general, lowercase};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PropertyColumn {
    pub name: String,
    pub kind: char,
    pub count: usize,
}

impl PropertyColumn {
    pub fn new(name: impl Into<String>, kind: char, count: usize) -> Self {
        Self {
            name: name.into(),
            kind,
            count,
        }
    }

    pub fn to_string(&self) -> String {
        format!("{}:{}:{}", self.name, self.kind, self.count)
    }
}

#[inline]
fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r')
}

#[inline]
fn skip_blank(buf: &[u8], mut p: usize) -> usize {
    while p < buf.len() && is_space(buf[p]) {
        p += 1;
    }
    p
}

#[inline]
fn skip_to_line_end(buf: &[u8], mut p: usize) -> usize {
    while p < buf.len() && buf[p] != b'\n' {
        p += 1;
    }
    p
}

#[inline]
fn next_line(buf: &[u8], p: usize) -> usize {
    let end = skip_to_line_end(buf, p);
    if end < buf.len() {
        end + 1
    } else {
        buf.len()
    }
}

#[inline]
fn next_token<'a>(buf: &'a [u8], p: &mut usize) -> Option<&'a [u8]> {
    *p = skip_blank(buf, *p);
    if *p >= buf.len() || buf[*p] == b'\n' {
        return None;
    }
    let start = *p;
    while *p < buf.len() && !is_space(buf[*p]) && buf[*p] != b'\n' {
        *p += 1;
    }
    Some(&buf[start..*p])
}

#[inline]
fn to_double_bytes(bytes: &[u8]) -> Option<f64> {
    if bytes.is_empty() {
        return None;
    }
    let s = std::str::from_utf8(bytes).ok()?;
    let trimmed = s.strip_prefix('+').unwrap_or(s);
    trimmed.parse::<f64>().ok()
}

#[inline]
fn to_long_bytes(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return None;
    }
    let s = std::str::from_utf8(bytes).ok()?;
    let trimmed = s.strip_prefix('+').unwrap_or(s);
    trimmed.parse::<i64>().ok()
}

struct SymbolTable {
    entries: [i32; 512],
    keys: [u32; 512],
    last: Mutex<(u32, i32)>,
}

impl SymbolTable {
    const SLOTS: usize = 512;

    fn pack(bytes: &[u8]) -> u32 {
        if bytes.is_empty() || bytes.len() > 3 {
            return 0;
        }
        let mut key = 0u32;
        for (k, &b) in bytes.iter().enumerate() {
            if !b.is_ascii_alphabetic() {
                return 0;
            }
            let norm = if k == 0 {
                b.to_ascii_uppercase()
            } else {
                b.to_ascii_lowercase()
            } as u32;
            key = (key << 8) | norm;
        }
        key | ((bytes.len() as u32) << 24)
    }

    #[inline]
    fn slot(key: u32) -> usize {
        (key.wrapping_mul(2654435761u32) as usize) % Self::SLOTS
    }

    fn new() -> Self {
        let mut table = Self {
            entries: [0; 512],
            keys: [0; 512],
            last: Mutex::new((0, -1)),
        };
        for z in 1..=118 {
            if let Ok(sym) = symbol_from_number(z) {
                let key = Self::pack(sym.as_bytes());
                if key == 0 {
                    continue;
                }
                let mut index = Self::slot(key);
                while table.keys[index] != 0 && table.keys[index] != key {
                    index = (index + 1) % Self::SLOTS;
                }
                table.keys[index] = key;
                table.entries[index] = z;
            }
        }
        table
    }

    fn lookup(&self, bytes: &[u8]) -> i32 {
        let key = Self::pack(bytes);
        if key != 0 {
            if let Ok(last) = self.last.lock() {
                if last.0 == key {
                    return last.1;
                }
            }
            let mut index = Self::slot(key);
            for _ in 0..Self::SLOTS {
                if self.keys[index] == 0 {
                    break;
                }
                if self.keys[index] == key {
                    let z = self.entries[index];
                    if let Ok(mut last) = self.last.lock() {
                        *last = (key, z);
                    }
                    return z;
                }
                index = (index + 1) % Self::SLOTS;
            }
        }
        if let Some(z) = to_long_bytes(bytes) {
            if (0..=118).contains(&z) {
                return z as i32;
            }
        }
        -1
    }
}

static SYMBOLS: Lazy<SymbolTable> = Lazy::new(SymbolTable::new);

fn numbers_in(text: &str) -> Vec<f64> {
    let mut values = Vec::new();
    for tok in text.split(|c: char| c.is_ascii_whitespace() || c == ',') {
        if tok.is_empty() {
            continue;
        }
        if let Some(val) = to_double_bytes(tok.as_bytes()) {
            values.push(val);
        } else {
            return Vec::new();
        }
    }
    values
}

fn value_numbers(value: &Value) -> Vec<f64> {
    match value {
        Value::String(s) => numbers_in(s),
        Value::Int(_) | Value::Float(_) => vec![value.as_double().unwrap_or(0.0)],
        Value::List(list) => {
            let mut out = Vec::new();
            for item in list {
                if item.is_number() {
                    out.push(item.as_double().unwrap_or(0.0));
                } else if let Ok(s) = item.as_string() {
                    out.extend(numbers_in(s));
                }
            }
            out
        }
        _ => Vec::new(),
    }
}

fn line_of(buf: &[u8], pos: usize) -> usize {
    1 + buf[..pos.min(buf.len())]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
}

fn fail_at<T>(buf: &[u8], pos: usize, msg: &str) -> Result<T> {
    Err(FastAtomsError::extxyz(format!(
        "extxyz: line {}: {}",
        line_of(buf, pos),
        msg
    )))
}

pub fn parse_properties(spec: &str) -> Result<Vec<PropertyColumn>> {
    let mut columns = Vec::new();
    let mut parts = spec.split(':');
    while let Some(name) = parts.next() {
        if name.is_empty() {
            break;
        }
        let kind_str = parts.next().unwrap_or("");
        let count_str = parts.next().unwrap_or("");
        if kind_str.len() != 1 || count_str.is_empty() {
            return Err(FastAtomsError::extxyz(format!(
                "extxyz: Properties entry '{}' is not name:type:count",
                name
            )));
        }
        let kind = kind_str.as_bytes()[0].to_ascii_uppercase() as char;
        if !matches!(kind, 'S' | 'R' | 'I' | 'L') {
            return Err(FastAtomsError::extxyz(format!(
                "extxyz: Properties type '{}' is not one of S, R, I, L",
                kind_str
            )));
        }
        let width: i64 = count_str.parse().unwrap_or(0);
        if width <= 0 {
            return Err(FastAtomsError::extxyz(format!(
                "extxyz: Properties count '{}' is not a positive integer",
                count_str
            )));
        }
        columns.push(PropertyColumn::new(name, kind, width as usize));
    }
    if columns.is_empty() {
        return Err(FastAtomsError::extxyz("extxyz: Properties is empty"));
    }
    Ok(columns)
}

pub fn format_properties(columns: &[PropertyColumn]) -> String {
    columns
        .iter()
        .map(PropertyColumn::to_string)
        .collect::<Vec<_>>()
        .join(":")
}

pub fn parse_comment_line(line: &str) -> Value {
    let bytes = line.as_bytes();
    let mut pos = 0usize;
    let mut fields = Vec::new();

    loop {
        while pos < bytes.len() && is_space(bytes[pos]) {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }

        let key_start = pos;
        while pos < bytes.len() && bytes[pos] != b'=' && !is_space(bytes[pos]) {
            pos += 1;
        }
        let key = std::str::from_utf8(&bytes[key_start..pos])
            .unwrap_or("")
            .to_string();
        if key.is_empty() {
            pos += 1;
            continue;
        }

        if pos >= bytes.len() || bytes[pos] != b'=' {
            fields.push((key, Value::Bool(true)));
            continue;
        }
        pos += 1;

        let text = if pos < bytes.len() && (bytes[pos] == b'"' || bytes[pos] == b'\'') {
            let quote = bytes[pos];
            pos += 1;
            let mut s = String::new();
            while pos < bytes.len() && bytes[pos] != quote {
                if bytes[pos] == b'\\' && pos + 1 < bytes.len() {
                    pos += 1;
                }
                s.push(bytes[pos] as char);
                pos += 1;
            }
            if pos < bytes.len() {
                pos += 1;
            }
            s
        } else {
            let val_start = pos;
            while pos < bytes.len() && !is_space(bytes[pos]) {
                pos += 1;
            }
            std::str::from_utf8(&bytes[val_start..pos])
                .unwrap_or("")
                .to_string()
        };

        let val = if let Some(i) = to_long_bytes(text.as_bytes()) {
            Value::Int(i)
        } else if let Some(f) = to_double_bytes(text.as_bytes()) {
            Value::Float(f)
        } else if matches!(text.as_str(), "T" | "True" | "true") {
            Value::Bool(true)
        } else if matches!(text.as_str(), "F" | "False" | "false") {
            Value::Bool(false)
        } else {
            Value::String(text)
        };
        fields.push((key, val));
    }

    Value::Map(fields)
}

#[derive(Clone, Debug)]
pub struct ExtxyzOptions {
    pub append: bool,
    pub arrays: Vec<String>,
    pub velocities: bool,
    pub forces: bool,
    pub results: bool,
    pub masses: bool,
    pub charges: bool,
    pub precision: i32,
    pub info: Value,
}

impl Default for ExtxyzOptions {
    fn default() -> Self {
        Self {
            append: false,
            arrays: Vec::new(),
            velocities: true,
            forces: true,
            results: true,
            masses: false,
            charges: false,
            precision: 0,
            info: Value::Null,
        }
    }
}

enum SourceData {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl SourceData {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mapped(m) => m.as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Destination {
    Skip,
    Species,
    Position,
    Force,
    Velocity,
    Momentum,
    Mass,
    Charge,
    Tag,
    Magmom,
    Custom,
}

fn destination_of(column: &PropertyColumn) -> Destination {
    match lowercase(&column.name).as_str() {
        "species" | "z" | "numbers" | "symbol" => Destination::Species,
        "pos" | "positions" => Destination::Position,
        "forces" | "force" => Destination::Force,
        "velo" | "velocities" | "vel" => Destination::Velocity,
        "momenta" | "momentum" => Destination::Momentum,
        "masses" | "mass" => Destination::Mass,
        "charges" | "charge" | "initial_charges" => Destination::Charge,
        "tags" | "tag" => Destination::Tag,
        "magmom" | "magmoms" | "initial_magmoms" | "magnetic_moments" => Destination::Magmom,
        _ if column.kind == 'S' => Destination::Skip,
        _ => Destination::Custom,
    }
}

pub struct ExtxyzReader {
    data: SourceData,
    path: String,
    cursor: usize,
    frames_read: usize,
    index: Vec<usize>,
    indexed: bool,
}

impl ExtxyzReader {
    pub fn open(path: &str) -> Result<Self> {
        let file = File::open(path).map_err(|e| {
            FastAtomsError::extxyz(format!("extxyz: cannot open '{}': {}", path, e))
        })?;
        let meta = file.metadata().map_err(|e| {
            FastAtomsError::extxyz(format!("extxyz: cannot stat '{}': {}", path, e))
        })?;
        let data = if meta.is_file() && meta.len() > 0 {
            // SAFETY: File is opened read-only and mapping is immutable.
            match unsafe { Mmap::map(&file) } {
                Ok(mmap) => SourceData::Mapped(mmap),
                Err(_) => SourceData::Owned(std::fs::read(path).map_err(|e| {
                    FastAtomsError::extxyz(format!("extxyz: cannot read '{}': {}", path, e))
                })?),
            }
        } else {
            SourceData::Owned(std::fs::read(path).map_err(|e| {
                FastAtomsError::extxyz(format!("extxyz: cannot read '{}': {}", path, e))
            })?)
        };
        Ok(Self {
            data,
            path: path.to_string(),
            cursor: 0,
            frames_read: 0,
            index: Vec::new(),
            indexed: false,
        })
    }

    pub fn from_string(text: impl Into<String>) -> Self {
        let s: String = text.into();
        Self {
            data: SourceData::Owned(s.into_bytes()),
            path: "<string>".to_string(),
            cursor: 0,
            frames_read: 0,
            index: Vec::new(),
            indexed: false,
        }
    }

    pub fn frames_read(&self) -> usize {
        self.frames_read
    }

    pub fn rewind(&mut self) {
        self.cursor = 0;
        self.frames_read = 0;
    }

    pub fn next_frame(&mut self) -> Result<Option<Atoms>> {
        let buf = self.data.as_bytes();
        let mut p = self.cursor;

        while p < buf.len() {
            let probe = skip_blank(buf, p);
            if probe < buf.len() && buf[probe] != b'\n' {
                p = probe;
                break;
            }
            p = next_line(buf, p);
        }
        if p >= buf.len() {
            self.cursor = buf.len();
            return Ok(None);
        }

        let count_line = p;
        let count_token = next_token(buf, &mut p).unwrap_or(b"");
        let natoms = match to_long_bytes(count_token) {
            Some(n) if n >= 0 => n as usize,
            _ => {
                let tok_str = std::str::from_utf8(count_token).unwrap_or("");
                return fail_at(
                    buf,
                    count_line,
                    &format!("expected an atom count, found '{}'", tok_str),
                );
            }
        };
        p = next_line(buf, p);

        if p >= buf.len() {
            return fail_at(buf, count_line, "the frame ends before its comment line");
        }
        let comment_start = p;
        let comment_stop = skip_to_line_end(buf, p);
        let comment_str = std::str::from_utf8(&buf[comment_start..comment_stop])
            .map_err(|_| FastAtomsError::extxyz("extxyz: invalid UTF-8 in comment line"))?;
        let info = parse_comment_line(comment_str);
        p = if comment_stop < buf.len() {
            comment_stop + 1
        } else {
            buf.len()
        };

        let columns = if let Some(props) = info.find("Properties") {
            if let Ok(spec) = props.as_string() {
                parse_properties(spec)?
            } else {
                vec![
                    PropertyColumn::new("species", 'S', 1),
                    PropertyColumn::new("pos", 'R', 3),
                ]
            }
        } else {
            vec![
                PropertyColumn::new("species", 'S', 1),
                PropertyColumn::new("pos", 'R', 3),
            ]
        };

        struct ColumnBuffer {
            dest: Destination,
            name: String,
            count: usize,
            values: Vec<f64>,
            offset: usize,
        }

        let mut buffers = Vec::with_capacity(columns.len());
        let mut token_offset = 0usize;
        let mut has_species = false;
        let mut has_position = false;
        for col in &columns {
            let dest = destination_of(col);
            let mut values = Vec::new();
            if dest == Destination::Species {
                has_species = true;
            } else if dest == Destination::Position {
                has_position = true;
            } else if dest != Destination::Skip {
                values = Vec::with_capacity(natoms * col.count);
            }
            buffers.push(ColumnBuffer {
                dest,
                name: col.name.clone(),
                count: col.count,
                values,
                offset: token_offset,
            });
            token_offset += col.count;
        }
        let tokens_per_atom = token_offset;

        if !has_species {
            return fail_at(buf, comment_start, "Properties names no species column");
        }
        if !has_position {
            return fail_at(buf, comment_start, "Properties names no pos column");
        }

        let mut numbers = Vec::with_capacity(natoms);
        let mut positions = Vec::with_capacity(3 * natoms);
        let mut fields: Vec<&[u8]> = vec![b""; tokens_per_atom];

        for atom in 0..natoms {
            let line_start = p;
            if p >= buf.len() {
                return fail_at(
                    buf,
                    line_start,
                    &format!(
                        "the frame declares {} atoms but ends after {}",
                        natoms, atom
                    ),
                );
            }
            for field in fields.iter_mut() {
                let Some(tok) = next_token(buf, &mut p) else {
                    return fail_at(
                        buf,
                        line_start,
                        &format!(
                            "atom {} has fewer than the {} columns Properties declares",
                            atom + 1,
                            tokens_per_atom
                        ),
                    );
                };
                *field = tok;
            }
            p = next_line(buf, p);

            for buf_col in &mut buffers {
                let width = buf_col.count;
                let base = buf_col.offset;
                match buf_col.dest {
                    Destination::Skip => {}
                    Destination::Species => {
                        let z = SYMBOLS.lookup(fields[base]);
                        if z < 0 {
                            let sym = std::str::from_utf8(fields[base]).unwrap_or("");
                            return fail_at(
                                buf,
                                line_start,
                                &format!("'{}' is not a chemical symbol", sym),
                            );
                        }
                        numbers.push(z);
                    }
                    Destination::Position => {
                        for k in 0..width.min(3) {
                            let Some(val) = to_double_bytes(fields[base + k]) else {
                                let txt = std::str::from_utf8(fields[base + k]).unwrap_or("");
                                return fail_at(
                                    buf,
                                    line_start,
                                    &format!("position '{}' is not a number", txt),
                                );
                            };
                            positions.push(val);
                        }
                    }
                    _ => {
                        for k in 0..width {
                            let raw = fields[base + k];
                            let val = if let Some(v) = to_double_bytes(raw) {
                                v
                            } else if raw == b"T" || raw == b"True" {
                                1.0
                            } else if raw == b"F" || raw == b"False" {
                                0.0
                            } else {
                                let txt = std::str::from_utf8(raw).unwrap_or("");
                                return fail_at(
                                    buf,
                                    line_start,
                                    &format!("column '{}' value '{}' is not a number", buf_col.name, txt),
                                );
                            };
                            buf_col.values.push(val);
                        }
                    }
                }
            }
        }

        let mut atoms = Atoms::new(numbers, positions, Default::default())?;

        if let Some(lattice) = info.find("Lattice") {
            let entries = value_numbers(lattice);
            if entries.len() == 9 {
                atoms.set_cell_matrix(
                    Mat3::new(
                        entries[0], entries[1], entries[2], entries[3], entries[4], entries[5],
                        entries[6], entries[7], entries[8],
                    ),
                    false,
                )?;
            } else if entries.len() == 3 {
                atoms.set_cell_matrix(
                    Mat3::diagonal(entries[0], entries[1], entries[2]),
                    false,
                )?;
            } else if !entries.is_empty() {
                return fail_at(
                    buf,
                    comment_start,
                    &format!(
                        "Lattice has {} numbers, expected 9 or 3",
                        entries.len()
                    ),
                );
            }
            atoms.set_pbc([true, true, true]);
        }

        if let Some(pbc_val) = info.find("pbc") {
            let mut flags = [false, false, false];
            if let Ok(text) = pbc_val.as_string() {
                let mut axis = 0;
                for c in text.bytes() {
                    if is_space(c) {
                        continue;
                    }
                    if axis < 3 {
                        flags[axis] = matches!(c, b'T' | b't' | b'1');
                        axis += 1;
                    }
                }
            } else if pbc_val.is_bool() {
                let b = pbc_val.as_bool()?;
                flags = [b, b, b];
            } else if pbc_val.is_list() {
                let entries = value_numbers(pbc_val);
                for (axis, &v) in entries.iter().take(3).enumerate() {
                    flags[axis] = v != 0.0;
                }
            }
            atoms.set_pbc(flags);
        }

        for buf_col in buffers {
            if buf_col.values.is_empty() {
                continue;
            }
            match buf_col.dest {
                Destination::Force => atoms.set_array("forces", buf_col.values, 3)?,
                Destination::Velocity => atoms.set_velocities(&buf_col.values)?,
                Destination::Momentum => atoms.set_momenta(&buf_col.values)?,
                Destination::Mass => atoms.set_masses(&buf_col.values)?,
                Destination::Charge => atoms.set_charges(&buf_col.values)?,
                Destination::Tag => {
                    let tags: Vec<i32> = buf_col.values.into_iter().map(|v| v as i32).collect();
                    atoms.set_tags(&tags)?;
                }
                Destination::Magmom => {
                    if buf_col.count == 1 {
                        atoms.set_collinear_magmoms(buf_col.values)?;
                    } else if buf_col.count == 3 {
                        let mut vecs = Vec::with_capacity(atoms.size());
                        for chunk in buf_col.values.chunks_exact(3) {
                            vecs.push(crate::core::vec3::Vec3::new(chunk[0], chunk[1], chunk[2]));
                        }
                        atoms.set_noncollinear_magmoms(vecs)?;
                    } else {
                        atoms.set_array(&buf_col.name, buf_col.values, buf_col.count)?;
                    }
                }
                Destination::Custom => {
                    atoms.set_array(&buf_col.name, buf_col.values, buf_col.count)?;
                }
                _ => {}
            }
        }

        if let Ok(map) = info.as_map() {
            let carried: Vec<(String, Value)> = map
                .iter()
                .filter(|(k, _)| k != "Lattice" && k != "Properties" && k != "pbc")
                .cloned()
                .collect();
            atoms.set_info(Value::Map(carried))?;
        }

        self.cursor = p;
        self.frames_read += 1;
        Ok(Some(atoms))
    }

    pub fn index(&mut self) -> Result<&[usize]> {
        if self.indexed {
            return Ok(&self.index);
        }
        let buf = self.data.as_bytes();
        let mut p = 0usize;
        while p < buf.len() {
            while p < buf.len() {
                let probe = skip_blank(buf, p);
                if probe < buf.len() && buf[probe] != b'\n' {
                    p = probe;
                    break;
                }
                p = next_line(buf, p);
            }
            if p >= buf.len() {
                break;
            }
            let frame_start = p;
            let token = next_token(buf, &mut p).unwrap_or(b"");
            let natoms = match to_long_bytes(token) {
                Some(n) if n >= 0 => n as usize,
                _ => {
                    let tok_str = std::str::from_utf8(token).unwrap_or("");
                    return fail_at(
                        buf,
                        frame_start,
                        &format!("expected an atom count, found '{}'", tok_str),
                    );
                }
            };
            self.index.push(frame_start);
            p = next_line(buf, p);
            p = next_line(buf, p);
            for _ in 0..natoms {
                if p >= buf.len() {
                    break;
                }
                p = next_line(buf, p);
            }
        }
        self.indexed = true;
        Ok(&self.index)
    }

    pub fn size(&mut self) -> Result<usize> {
        Ok(self.index()?.len())
    }

    pub fn at(&mut self, frame: isize) -> Result<Atoms> {
        self.index()?;
        if self.index.is_empty() {
            return Err(FastAtomsError::extxyz(format!(
                "extxyz: '{}' holds no frames",
                self.path
            )));
        }
        let total = self.index.len() as isize;
        let wanted = if frame < 0 { total + frame } else { frame };
        if wanted < 0 || wanted >= total {
            return Err(FastAtomsError::extxyz(format!(
                "extxyz: frame {} is out of range for {} frames",
                frame, total
            )));
        }
        self.cursor = self.index[wanted as usize];
        self.next_frame()?.ok_or_else(|| {
            FastAtomsError::extxyz(format!("extxyz: frame {} could not be read", frame))
        })
    }
}

pub fn read_extxyz(path: &str, frame: isize) -> Result<Atoms> {
    let mut reader = ExtxyzReader::open(path)?;
    if frame == -1 {
        let mut latest = None;
        while let Some(atoms) = reader.next_frame()? {
            latest = Some(atoms);
        }
        return latest.ok_or_else(|| {
            FastAtomsError::extxyz(format!("extxyz: '{}' holds no frames", path))
        });
    }
    reader.at(frame)
}

pub fn read_extxyz_frames(path: &str) -> Result<Vec<Atoms>> {
    let mut reader = ExtxyzReader::open(path)?;
    let mut frames = Vec::new();
    while let Some(atoms) = reader.next_frame()? {
        frames.push(atoms);
    }
    Ok(frames)
}

pub fn parse_extxyz(text: &str, frame: isize) -> Result<Atoms> {
    let mut reader = ExtxyzReader::from_string(text);
    if frame == -1 {
        let mut latest = None;
        while let Some(atoms) = reader.next_frame()? {
            latest = Some(atoms);
        }
        return latest.ok_or_else(|| {
            FastAtomsError::extxyz("extxyz: the text holds no frames".to_string())
        });
    }
    reader.at(frame)
}

pub fn parse_extxyz_frames(text: &str) -> Result<Vec<Atoms>> {
    let mut reader = ExtxyzReader::from_string(text);
    let mut frames = Vec::new();
    while let Some(atoms) = reader.next_frame()? {
        frames.push(atoms);
    }
    Ok(frames)
}

fn append_number(out: &mut String, value: f64, precision: i32) {
    if precision > 0 {
        out.push_str(&format_general(value, precision as usize));
    } else if value.is_finite() {
        let mut buf = ryu::Buffer::new();
        let s = buf.format(value);
        // Strip trailing `.0` when exact integer representation matches C++ std::to_chars shortest form
        if let Some(stripped) = s.strip_suffix(".0") {
            out.push_str(stripped);
        } else {
            out.push_str(s);
        }
    } else if value.is_nan() {
        out.push_str("nan");
    } else if value.is_sign_positive() {
        out.push_str("inf");
    } else {
        out.push_str("-inf");
    }
}

fn append_value(out: &mut String, value: &Value, precision: i32) {
    match value {
        Value::Bool(b) => out.push(if *b { 'T' } else { 'F' }),
        Value::Int(i) => out.push_str(&i.to_string()),
        Value::Float(f) => append_number(out, *f, precision),
        Value::List(list) => {
            out.push('"');
            for (k, item) in list.iter().enumerate() {
                if k != 0 {
                    out.push(' ');
                }
                append_value(out, item, precision);
            }
            out.push('"');
        }
        _ => {
            let text = value
                .as_string()
                .map(str::to_string)
                .unwrap_or_else(|_| value.to_string());
            if text.is_empty() || text.chars().any(|c| matches!(c, ' ' | '\t' | '"' | '\'' | '=')) {
                out.push('"');
                for c in text.chars() {
                    if c == '"' || c == '\\' {
                        out.push('\\');
                    }
                    out.push(c);
                }
                out.push('"');
            } else {
                out.push_str(&text);
            }
        }
    }
}

pub fn append_extxyz_frame(out: &mut String, atoms: &Atoms, options: &ExtxyzOptions) {
    let count = atoms.size();
    let precision = options.precision;

    enum ColumnData<'a> {
        Species,
        Borrowed(&'a [f64]),
        Owned(Vec<f64>),
    }

    struct OutputColumn<'a> {
        spec: PropertyColumn,
        data: ColumnData<'a>,
    }

    impl<'a> OutputColumn<'a> {
        fn slice(&self) -> &[f64] {
            match &self.data {
                ColumnData::Borrowed(s) => s,
                ColumnData::Owned(v) => v.as_slice(),
                ColumnData::Species => &[],
            }
        }
    }

    let wanted = |name: &str| {
        options.arrays.is_empty() || options.arrays.iter().any(|a| a == name)
    };

    let mut columns = Vec::new();
    columns.push(OutputColumn {
        spec: PropertyColumn::new("species", 'S', 1),
        data: ColumnData::Species,
    });
    columns.push(OutputColumn {
        spec: PropertyColumn::new("pos", 'R', 3),
        data: ColumnData::Borrowed(atoms.positions()),
    });

    if options.velocities && atoms.has_momenta() && wanted("velo") {
        columns.push(OutputColumn {
            spec: PropertyColumn::new("velo", 'R', 3),
            data: ColumnData::Owned(atoms.velocities()),
        });
    }
    if options.forces && atoms.has_array("forces") && wanted("forces") {
        if let Ok(arr) = atoms.array("forces") {
            if arr.ncols == 3 && arr.data.len() == 3 * count {
                columns.push(OutputColumn {
                    spec: PropertyColumn::new("forces", 'R', 3),
                    data: ColumnData::Borrowed(&arr.data),
                });
            }
        }
    }
    if options.masses && atoms.has_masses() && wanted("masses") {
        columns.push(OutputColumn {
            spec: PropertyColumn::new("masses", 'R', 1),
            data: ColumnData::Owned(atoms.masses()),
        });
    }
    if options.charges && atoms.has_charges() && wanted("charges") {
        columns.push(OutputColumn {
            spec: PropertyColumn::new("charges", 'R', 1),
            data: ColumnData::Owned(atoms.charges()),
        });
    }
    if atoms.has_magmoms() && (wanted("magmom") || wanted("magmoms")) {
        match atoms.magmoms() {
            crate::core::atoms::MagneticMoments::Collinear(m) => {
                columns.push(OutputColumn {
                    spec: PropertyColumn::new("magmom", 'R', 1),
                    data: ColumnData::Borrowed(m),
                });
            }
            crate::core::atoms::MagneticMoments::NonCollinear(vecs) => {
                let mut flat = Vec::with_capacity(3 * vecs.len());
                for v in vecs {
                    flat.push(v.x);
                    flat.push(v.y);
                    flat.push(v.z);
                }
                columns.push(OutputColumn {
                    spec: PropertyColumn::new("magmoms", 'R', 3),
                    data: ColumnData::Owned(flat),
                });
            }
            crate::core::atoms::MagneticMoments::None => {}
        }
    }
    for name in &options.arrays {
        if matches!(name.as_str(), "forces" | "velo" | "masses" | "charges") {
            continue;
        }
        if let Ok(arr) = atoms.array(name) {
            columns.push(OutputColumn {
                spec: PropertyColumn::new(name.clone(), 'R', arr.ncols),
                data: ColumnData::Borrowed(&arr.data),
            });
        }
    }

    let specs: Vec<PropertyColumn> = columns.iter().map(|c| c.spec.clone()).collect();
    out.reserve(count * (specs.len() * 14 + 8) + 256);

    out.push_str(&count.to_string());
    out.push('\n');

    let cell = atoms.cell().matrix();
    if cell.determinant() != 0.0 || atoms.cell().any_pbc() {
        out.push_str("Lattice=\"");
        for (k, &val) in cell.m.iter().enumerate() {
            if k != 0 {
                out.push(' ');
            }
            append_number(out, val, precision);
        }
        out.push_str("\" ");
    }

    out.push_str("Properties=");
    out.push_str(&format_properties(&specs));

    let pbc = atoms.pbc();
    out.push_str(" pbc=\"");
    for (axis, &flag) in pbc.iter().enumerate() {
        if axis != 0 {
            out.push(' ');
        }
        out.push(if flag { 'T' } else { 'F' });
    }
    out.push('"');

    let mut merged: Vec<(String, Value)> = Vec::new();
    let mut put = |key: String, value: Value| {
        for (k, v) in &mut merged {
            if k == &key {
                *v = value;
                return;
            }
        }
        merged.push((key, value));
    };

    if options.results {
        if let Some(calc) = atoms.calculator() {
            if let Ok(guard) = calc.lock() {
                let res = guard.results();
                if let Some(e) = res.energy {
                    put("energy".to_string(), Value::Float(e));
                }
                if let Some(fe) = res.free_energy {
                    if res.energy.is_none_or(|e| fe != e) {
                        put("free_energy".to_string(), Value::Float(fe));
                    }
                }
                if let Some(stress) = res.stress {
                    let matrix = voigt_to_matrix(&stress);
                    let flat: Vec<Value> = matrix.m.iter().map(|&v| Value::Float(v)).collect();
                    put("stress".to_string(), Value::List(flat));
                }
            }
        }
    }
    if let Ok(map) = atoms.info().as_map() {
        for (k, v) in map {
            put(k.clone(), v.clone());
        }
    }
    if let Ok(map) = options.info.as_map() {
        for (k, v) in map {
            put(k.clone(), v.clone());
        }
    }

    for (key, value) in merged {
        if matches!(key.as_str(), "Lattice" | "Properties" | "pbc") {
            continue;
        }
        out.push(' ');
        out.push_str(&key);
        out.push('=');
        append_value(out, &value, precision);
    }
    out.push('\n');

    for atom in 0..count {
        for (c, col) in columns.iter().enumerate() {
            if c != 0 {
                out.push(' ');
            }
            if col.spec.name == "species" {
                let sym = symbol_from_number(atoms.number(atom)).unwrap_or("X");
                out.push_str(sym);
                continue;
            }
            let width = col.spec.count;
            let slice = col.slice();
            for k in 0..width {
                if k != 0 {
                    out.push(' ');
                }
                append_number(out, slice[atom * width + k], precision);
            }
        }
        out.push('\n');
    }
}

pub fn extxyz_string(atoms: &Atoms, options: ExtxyzOptions) -> String {
    let mut out = String::new();
    append_extxyz_frame(&mut out, atoms, &options);
    out
}

pub struct ExtxyzWriter {
    writer: Option<BufWriter<File>>,
    buffer: String,
    path: String,
    options: ExtxyzOptions,
    frames_written: usize,
}

impl ExtxyzWriter {
    pub fn open(path: &str, options: ExtxyzOptions) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(options.append)
            .truncate(!options.append)
            .open(path)
            .map_err(|e| {
                FastAtomsError::extxyz(format!(
                    "extxyz: cannot open '{}' for writing: {}",
                    path, e
                ))
            })?;
        Ok(Self {
            writer: Some(BufWriter::new(file)),
            buffer: String::new(),
            path: path.to_string(),
            options,
            frames_written: 0,
        })
    }

    pub fn write(&mut self, atoms: &Atoms, info: &Value) -> Result<()> {
        let mut opts = self.options.clone();
        if let Ok(extra) = info.as_map() {
            let mut merged = opts
                .info
                .as_map()
                .map(|m| m.to_vec())
                .unwrap_or_default();
            for (k, v) in extra {
                merged.push((k.clone(), v.clone()));
            }
            opts.info = Value::Map(merged);
        }
        append_extxyz_frame(&mut self.buffer, atoms, &opts);
        self.frames_written += 1;
        if self.buffer.len() >= (1 << 20) {
            self.flush()?;
        }
        Ok(())
    }

    pub fn flush(&mut self) -> Result<()> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        if let Some(writer) = self.writer.as_mut() {
            writer.write_all(self.buffer.as_bytes()).map_err(|_| {
                FastAtomsError::extxyz(format!("extxyz: writing '{}' failed", self.path))
            })?;
            writer.flush().map_err(|_| {
                FastAtomsError::extxyz(format!("extxyz: writing '{}' failed", self.path))
            })?;
        }
        self.buffer.clear();
        Ok(())
    }

    pub fn frames_written(&self) -> usize {
        self.frames_written
    }
}

impl Drop for ExtxyzWriter {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

pub fn write_extxyz(path: &str, atoms: &Atoms, options: ExtxyzOptions) -> Result<()> {
    let mut writer = ExtxyzWriter::open(path, options)?;
    writer.write(atoms, &Value::Null)?;
    writer.flush()
}

pub fn write_extxyz_frames(path: &str, frames: &[Atoms], options: ExtxyzOptions) -> Result<()> {
    let mut writer = ExtxyzWriter::open(path, options)?;
    for frame in frames {
        writer.write(frame, &Value::Null)?;
    }
    writer.flush()
}
