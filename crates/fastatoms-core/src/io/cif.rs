use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;

use crate::core::atoms::Atoms;
use crate::core::elements::try_number_from_symbol;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};

#[derive(Clone, Debug)]
pub struct CifOptions {
    pub name: String,
    pub fractional: bool,
    pub precision: usize,
}

impl Default for CifOptions {
    fn default() -> Self {
        Self {
            name: String::new(),
            fractional: true,
            precision: 8,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Operation {
    rotation: Mat3,
    translation: Vec3,
}

fn unquote(text: &str) -> String {
    let t = text.trim();
    if t.len() >= 2
        && ((t.starts_with('\'') && t.ends_with('\''))
            || (t.starts_with('"') && t.ends_with('"')))
    {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn number(text: &str, origin: &str, what: &str) -> Result<f64> {
    let mut clean = unquote(text);
    if let Some(bracket) = clean.find('(') {
        clean.truncate(bracket);
    }
    if clean == "?" || clean == "." || clean.is_empty() {
        return Err(FastAtomsError::extxyz(format!(
            "cif: '{}': the {} is not given",
            origin, what
        )));
    }
    clean.parse::<f64>().map_err(|_| {
        FastAtomsError::extxyz(format!(
            "cif: '{}': the {} should be a number, not '{}'",
            origin, what, text
        ))
    })
}

fn split_values(line: &str) -> Vec<String> {
    let bytes = line.as_bytes();
    let mut values = Vec::new();
    let mut idx = 0usize;
    while idx < bytes.len() {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() || bytes[idx] == b'#' {
            break;
        }
        if bytes[idx] == b'\'' || bytes[idx] == b'"' {
            let quote = bytes[idx];
            idx += 1;
            let mut val = String::new();
            while idx < bytes.len() && bytes[idx] != quote {
                val.push(bytes[idx] as char);
                idx += 1;
            }
            if idx < bytes.len() {
                idx += 1;
            }
            values.push(val);
        } else {
            let mut val = String::new();
            while idx < bytes.len() && !bytes[idx].is_ascii_whitespace() {
                val.push(bytes[idx] as char);
                idx += 1;
            }
            values.push(val);
        }
    }
    values
}

fn parse_component(text: &str, row: usize, operation: &mut Operation, origin: &str) -> Result<()> {
    let clean: Vec<u8> = text
        .to_ascii_lowercase()
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    let mut sign = 1.0f64;
    let mut index = 0usize;

    while index < clean.len() {
        match clean[index] {
            b'+' => {
                sign = 1.0;
                index += 1;
            }
            b'-' => {
                sign = -1.0;
                index += 1;
            }
            b'x' | b'y' | b'z' => {
                let axis = (clean[index] - b'x') as usize;
                operation.rotation.m[3 * row + axis] += sign;
                index += 1;
                sign = 1.0;
            }
            c if c.is_ascii_digit() || c == b'.' => {
                let mut end = index;
                while end < clean.len() && (clean[end].is_ascii_digit() || clean[end] == b'.') {
                    end += 1;
                }
                let num_str = std::str::from_utf8(&clean[index..end]).unwrap_or("");
                let mut value = num_str.parse::<f64>().map_err(|_| {
                    FastAtomsError::extxyz(format!(
                        "cif: '{}': '{}' is not a symmetry operation this can read",
                        origin, text
                    ))
                })?;
                index = end;
                if index < clean.len() && clean[index] == b'/' {
                    index += 1;
                    let denom_start = index;
                    while index < clean.len() && clean[index].is_ascii_digit() {
                        index += 1;
                    }
                    let denom_str = std::str::from_utf8(&clean[denom_start..index]).unwrap_or("");
                    let denom = denom_str.parse::<f64>().unwrap_or(0.0);
                    if denom == 0.0 {
                        return Err(FastAtomsError::extxyz(format!(
                            "cif: '{}': a symmetry operation divides by zero: '{}'",
                            origin, text
                        )));
                    }
                    value /= denom;
                }
                if index < clean.len() && matches!(clean[index], b'x' | b'y' | b'z') {
                    let axis = (clean[index] - b'x') as usize;
                    operation.rotation.m[3 * row + axis] += sign * value;
                    index += 1;
                } else {
                    operation.translation[row] += sign * value;
                }
                sign = 1.0;
            }
            _ => {
                return Err(FastAtomsError::extxyz(format!(
                    "cif: '{}': '{}' is not a symmetry operation this can read",
                    origin, text
                )));
            }
        }
    }
    Ok(())
}

fn parse_operation(text: &str, origin: &str) -> Result<Operation> {
    let cleaned = unquote(text);
    let parts: Vec<&str> = cleaned.split(',').collect();
    if parts.len() != 3 {
        return Err(FastAtomsError::extxyz(format!(
            "cif: '{}': a symmetry operation has three parts, and '{}' has {}",
            origin,
            text,
            parts.len()
        )));
    }
    let mut op = Operation::default();
    for (row, part) in parts.iter().enumerate() {
        parse_component(part, row, &mut op, origin)?;
    }
    Ok(op)
}

fn element_of(label: &str, origin: &str) -> Result<String> {
    let letters: String = label.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
    if letters.len() >= 2 {
        let two = &letters[..2];
        if try_number_from_symbol(two) > 0 {
            return Ok(two.to_string());
        }
    }
    if !letters.is_empty() && try_number_from_symbol(&letters[..1]) > 0 {
        return Ok(letters[..1].to_string());
    }
    Err(FastAtomsError::extxyz(format!(
        "cif: '{}': '{}' does not name an element",
        origin, label
    )))
}

fn wrapped(val: f64) -> f64 {
    let mut v = val % 1.0;
    if v < 0.0 {
        v += 1.0;
    }
    v
}

fn cell_from_parameters(a: f64, b: f64, c: f64, alpha: f64, beta: f64, gamma: f64) -> Mat3 {
    let to_rad = PI / 180.0;
    let ca = (alpha * to_rad).cos();
    let cb = (beta * to_rad).cos();
    let cg = (gamma * to_rad).cos();
    let sg = (gamma * to_rad).sin();

    let mut cell = Mat3::default();
    cell.m[0] = a;
    cell.m[3] = b * cg;
    cell.m[4] = b * sg;
    cell.m[6] = c * cb;
    cell.m[7] = c * (ca - cb * cg) / sg;
    let z = c * c - cell.m[6] * cell.m[6] - cell.m[7] * cell.m[7];
    cell.m[8] = if z > 0.0 { z.sqrt() } else { 0.0 };
    cell
}

#[derive(Default)]
struct Block {
    started: bool,
    values: BTreeMap<String, String>,
    operations: Vec<Operation>,
    labels: Vec<String>,
    types: Vec<String>,
    sites: Vec<[f64; 3]>,
}

fn build_block(block: &Block, origin: &str, tolerance: f64) -> Result<Atoms> {
    let required = |key: &str, what: &str| -> Result<f64> {
        let found = block.values.get(key).ok_or_else(|| {
            FastAtomsError::extxyz(format!(
                "cif: '{}' does not give the {} ({})",
                origin, what, key
            ))
        })?;
        number(found, origin, what)
    };

    let cell = cell_from_parameters(
        required("_cell_length_a", "cell length a")?,
        required("_cell_length_b", "cell length b")?,
        required("_cell_length_c", "cell length c")?,
        required("_cell_angle_alpha", "cell angle alpha")?,
        required("_cell_angle_beta", "cell angle beta")?,
        required("_cell_angle_gamma", "cell angle gamma")?,
    );

    if block.sites.is_empty() {
        return Err(FastAtomsError::extxyz(format!(
            "cif: '{}' lists no atom sites",
            origin
        )));
    }

    let mut operations = block.operations.clone();
    if operations.is_empty() {
        let number_text = block
            .values
            .get("_space_group_it_number")
            .or_else(|| block.values.get("_symmetry_int_tables_number"));
        let symbol = block
            .values
            .get("_space_group_name_h-m_alt")
            .or_else(|| block.values.get("_symmetry_space_group_name_h-m"));
        let is_p1 = number_text.is_some_and(|t| unquote(t).trim() == "1")
            || symbol.is_some_and(|s| {
                let u = unquote(s);
                u == "P 1" || u == "P1"
            });
        if !is_p1 {
            return Err(FastAtomsError::extxyz(format!(
                "cif: '{}' gives no symmetry operations, only a space-group name. Reading it as a plain list of sites would drop every atom the symmetry was meant to generate. Re-export it with a _space_group_symop_operation_xyz loop, which is what published CIFs carry.",
                origin
            )));
        }
        operations.push(Operation {
            rotation: Mat3::identity(),
            translation: Vec3::default(),
        });
    }

    let mut symbols: Vec<String> = Vec::new();
    let mut scaled: Vec<f64> = Vec::new();
    for (site, &position) in block.sites.iter().enumerate() {
        let element = if site < block.types.len() && !block.types[site].is_empty() {
            element_of(&block.types[site], origin)?
        } else {
            element_of(&block.labels[site], origin)?
        };
        for op in &operations {
            let mut image = [0.0; 3];
            for row in 0..3 {
                let mut val = op.translation[row];
                for col in 0..3 {
                    val += op.rotation.m[3 * row + col] * position[col];
                }
                image[row] = wrapped(val);
            }
            let mut duplicate = false;
            for existing in 0..symbols.len() {
                let mut worst = 0.0f64;
                for axis in 0..3 {
                    let mut delta = (scaled[3 * existing + axis] - image[axis]).abs();
                    delta = delta.min(1.0 - delta);
                    worst = worst.max(delta);
                }
                if worst < tolerance {
                    duplicate = true;
                    break;
                }
            }
            if duplicate {
                continue;
            }
            symbols.push(element.clone());
            scaled.extend_from_slice(&image);
        }
    }

    let mut atoms = Atoms::from_symbols(&symbols, vec![0.0; scaled.len()], Default::default())?;
    atoms.set_cell_matrix(cell, false)?;
    atoms.set_pbc_all(true);
    atoms.set_scaled_positions(&scaled)?;
    Ok(atoms)
}

fn parse_blocks(text: &str, origin: &str) -> Result<Vec<Block>> {
    let mut blocks = Vec::new();
    let mut current = Block::default();
    let mut lines = text.lines();
    let mut headers: Vec<String> = Vec::new();
    let mut in_loop = false;

    while let Some(line) = lines.next() {
        let stripped = line.trim();
        if stripped.is_empty() || stripped.starts_with('#') {
            continue;
        }
        let lower = stripped.to_ascii_lowercase();
        if lower.starts_with("data_") {
            if current.started {
                blocks.push(current);
            }
            current = Block {
                started: true,
                ..Block::default()
            };
            in_loop = false;
            headers.clear();
            continue;
        }
        if lower == "loop_" {
            in_loop = true;
            headers.clear();
            continue;
        }
        if stripped.starts_with(';') {
            for next in lines.by_ref() {
                if next.trim() == ";" {
                    break;
                }
            }
            continue;
        }
        if stripped.starts_with('_') {
            let values = split_values(stripped);
            if in_loop && values.len() == 1 {
                headers.push(values[0].to_ascii_lowercase());
                continue;
            }
            in_loop = false;
            if values.len() >= 2 {
                current
                    .values
                    .insert(values[0].to_ascii_lowercase(), values[1..].join(" "));
            } else if values.len() == 1 {
                if let Some(next) = lines.next() {
                    let trimmed = next.trim();
                    if trimmed.starts_with(';') {
                        for more in lines.by_ref() {
                            if more.trim() == ";" {
                                break;
                            }
                        }
                    } else {
                        current
                            .values
                            .insert(values[0].to_ascii_lowercase(), trimmed.to_string());
                    }
                }
            }
            continue;
        }
        if !in_loop || headers.is_empty() {
            continue;
        }
        let row = split_values(stripped);
        if row.len() != headers.len() {
            continue;
        }
        let column = |name: &str| -> Option<&str> {
            headers
                .iter()
                .position(|h| h == name)
                .map(|idx| row[idx].as_str())
        };

        if let Some(xyz) = column("_space_group_symop_operation_xyz")
            .or_else(|| column("_symmetry_equiv_pos_as_xyz"))
        {
            current.operations.push(parse_operation(xyz, origin)?);
            continue;
        }

        if let (Some(fx), Some(fy), Some(fz)) = (
            column("_atom_site_fract_x"),
            column("_atom_site_fract_y"),
            column("_atom_site_fract_z"),
        ) {
            current
                .labels
                .push(column("_atom_site_label").map(unquote).unwrap_or_default());
            current.types.push(
                column("_atom_site_type_symbol")
                    .map(unquote)
                    .unwrap_or_default(),
            );
            current.sites.push([
                number(fx, origin, "fractional x")?,
                number(fy, origin, "fractional y")?,
                number(fz, origin, "fractional z")?,
            ]);
        }
    }
    if current.started {
        blocks.push(current);
    }
    Ok(blocks)
}

pub fn parse_cif(text: &str, origin: &str, tolerance: f64) -> Result<Atoms> {
    let blocks = parse_blocks(text, origin)?;
    let first = blocks.first().ok_or_else(|| {
        FastAtomsError::extxyz(format!("cif: '{}' holds no data block", origin))
    })?;
    build_block(first, origin, tolerance)
}

pub fn read_cif(path: &str, tolerance: f64) -> Result<Atoms> {
    let text = fs::read_to_string(path)
        .map_err(|_| FastAtomsError::extxyz(format!("cif: cannot open '{}'", path)))?;
    parse_cif(&text, path, tolerance)
}

pub fn read_cif_frames(path: &str, tolerance: f64) -> Result<Vec<Atoms>> {
    let text = fs::read_to_string(path)
        .map_err(|_| FastAtomsError::extxyz(format!("cif: cannot open '{}'", path)))?;
    let blocks = parse_blocks(&text, path)?;
    if blocks.is_empty() {
        return Err(FastAtomsError::extxyz(format!(
            "cif: '{}' holds no data block",
            path
        )));
    }
    blocks
        .iter()
        .map(|b| build_block(b, path, tolerance))
        .collect()
}

pub fn cif_to_string(atoms: &Atoms, options: CifOptions) -> Result<String> {
    if atoms.empty() {
        return Err(FastAtomsError::extxyz("cif: a CIF needs at least one atom"));
    }
    let cell = atoms.cell();
    if cell.matrix().determinant().abs() < 1e-12 {
        return Err(FastAtomsError::extxyz(
            "cif: a CIF needs a cell; this structure has none",
        ));
    }

    let name = if options.name.is_empty() {
        atoms.formula()
    } else {
        options.name
    };
    let mut out = format!("data_{}\n", name);

    let lengths = cell.lengths();
    let angles = cell.angles();
    let length_keys = ["_cell_length_a", "_cell_length_b", "_cell_length_c"];
    let angle_keys = ["_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma"];
    for k in 0..3 {
        out.push_str(&format!(
            "{}   {:.*}\n",
            length_keys[k], options.precision, lengths[k]
        ));
    }
    for k in 0..3 {
        out.push_str(&format!(
            "{}   {:.*}\n",
            angle_keys[k], options.precision, angles[k]
        ));
    }

    out.push_str("_space_group_name_H-M_alt   'P 1'\n");
    out.push_str("_space_group_IT_number      1\n");
    out.push_str("\nloop_\n_space_group_symop_operation_xyz\n  'x, y, z'\n");
    out.push_str(
        "\nloop_\n  _atom_site_label\n  _atom_site_type_symbol\n  _atom_site_fract_x\n  _atom_site_fract_y\n  _atom_site_fract_z\n  _atom_site_occupancy\n",
    );

    let symbols = atoms.symbols();
    let scaled = atoms.scaled_positions(false)?;
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for (atom, sym) in symbols.iter().enumerate() {
        let ordinal = seen.entry(sym.clone()).or_insert(0);
        *ordinal += 1;
        out.push_str(&format!("  {}{}  {}  ", sym, *ordinal, sym));
        for axis in 0..3 {
            out.push_str(&format!(
                "{:.*}  ",
                options.precision,
                scaled[3 * atom + axis]
            ));
        }
        out.push_str("1.0\n");
    }
    Ok(out)
}

pub fn write_cif(path: &str, atoms: &Atoms, options: CifOptions) -> Result<()> {
    let text = cif_to_string(atoms, options)?;
    fs::write(path, text.as_bytes())
        .map_err(|_| FastAtomsError::extxyz(format!("cif: writing '{}' failed", path)))
}
