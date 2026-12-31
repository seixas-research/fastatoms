use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use once_cell::sync::Lazy;

use crate::calculators::calculator::{Calculator, CalculatorState};
use crate::calculators::file_io_calculator::{abs_path_string, FileIOBackend};
use crate::calculators::results::{Property, Results};
use crate::core::atoms::Atoms;
use crate::core::units;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::util::process::{environment_value, ProcessResult};
use crate::util::text::{find_last_line, format_real, read_text_file, scan_numbers, split_lines, uppercase, write_text_file, lowercase};

static RESERVED_KEYS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "directory",
        "command",
        "log_file",
        "timeout",
        "environment",
        "xc",
        "kpts",
        "kpts_shift",
        "gamma",
        "incar",
        "pp_path",
        "pp_flavour",
        "setups",
        "write_potcar",
        "direct",
        "execution",
        "use_cache",
        "job_name",
    ]
    .into_iter()
    .collect()
});

fn gga_tag(xc: &str) -> &'static str {
    match lowercase(xc).as_str() {
        "pbe" => "PE",
        "pbesol" | "ps" => "PS",
        "rpbe" => "RP",
        "revpbe" => "RE",
        "am05" => "AM",
        "b3lyp" => "B3",
        "pw91" => "91",
        _ => "",
    }
}

fn incar_value(value: &Value) -> String {
    match value {
        Value::Bool(b) => if *b { ".TRUE." } else { ".FALSE." }.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => format_real(*f, 12),
        Value::String(s) => s.clone(),
        Value::List(list) => {
            let parts: Vec<String> = list.iter().map(incar_value).collect();
            parts.join(" ")
        }
        _ => value.to_string(),
    }
}

fn format_coordinate(v: f64) -> String {
    format!("{:22.16}", v)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VaspSpeciesLayout {
    pub symbols: Vec<String>,
    pub counts: Vec<usize>,
    pub order: Vec<usize>,
}

pub fn vasp_species_layout(atoms: &Atoms) -> Result<VaspSpeciesLayout> {
    let mut layout = VaspSpeciesLayout::default();
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    for i in 0..atoms.size() {
        let symbol = atoms.symbol(i)?;
        if let Some(pos) = layout.symbols.iter().position(|s| s == &symbol) {
            buckets[pos].push(i);
        } else {
            layout.symbols.push(symbol);
            buckets.push(vec![i]);
        }
    }
    for bucket in buckets {
        layout.counts.push(bucket.len());
        layout.order.extend(bucket);
    }
    Ok(layout)
}

#[derive(Clone, Debug)]
pub struct VaspCalculator {
    state: CalculatorState,
    last_process: ProcessResult,
    order: Vec<usize>,
}

impl Default for VaspCalculator {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl VaspCalculator {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            state: CalculatorState::new(parameters)?,
            last_process: ProcessResult::default(),
            order: Vec::new(),
        })
    }

    pub fn poscar_string(&self, atoms: &Atoms, layout: &VaspSpeciesLayout) -> Result<String> {
        let direct = self.parameter("direct").value_or_bool(true)?;
        if direct && !atoms.cell().is_invertible() {
            return Err(self.fail(
                "fractional POSCAR coordinates need a full 3x3 cell; set direct: false",
            ));
        }

        let mut out = String::new();
        out.push_str(&format!("{} (written by FastAtoms)\n", atoms.formula()));
        out.push_str("   1.00000000000000\n");

        let cell = atoms.cell().matrix();
        for row in 0..3 {
            let v = cell.row(row);
            out.push_str(&format!(
                "  {}{}{}\n",
                format_coordinate(v.x),
                format_coordinate(v.y),
                format_coordinate(v.z)
            ));
        }

        out.push_str("  ");
        for symbol in &layout.symbols {
            out.push_str(&format!(" {:>4}", symbol));
        }
        out.push_str("\n  ");
        for count in &layout.counts {
            out.push_str(&format!(" {:>4}", count));
        }
        out.push('\n');

        let selective = atoms.has_constraints();
        if selective {
            out.push_str("Selective dynamics\n");
        }
        out.push_str(if direct { "Direct\n" } else { "Cartesian\n" });
        let coords = if direct {
            atoms.scaled_positions(false)?
        } else {
            atoms.positions().to_vec()
        };
        let free_flags = if selective {
            free_axis_flags(atoms)
        } else {
            Vec::new()
        };
        for &index in &layout.order {
            out.push_str(&format!(
                "  {}{}{}",
                format_coordinate(coords[3 * index]),
                format_coordinate(coords[3 * index + 1]),
                format_coordinate(coords[3 * index + 2])
            ));
            if selective {
                let f = free_flags[index];
                out.push_str(&format!(
                    "   {} {} {}",
                    if f[0] { "T" } else { "F" },
                    if f[1] { "T" } else { "F" },
                    if f[2] { "T" } else { "F" }
                ));
            }
            out.push('\n');
        }
        Ok(out)
    }

    pub fn incar_string(&self, properties: &[Property]) -> Result<String> {
        let mut tags: Vec<(String, String)> = Vec::new();
        let set_tag = |tags: &mut Vec<(String, String)>, key: String, value: String| {
            if let Some(entry) = tags.iter_mut().find(|(k, _)| k == &key) {
                entry.1 = value;
            } else {
                tags.push((key, value));
            }
        };

        let xc = self.parameter("xc").value_or_str("")?;
        if !xc.is_empty() {
            let tag = gga_tag(&xc);
            if !tag.is_empty() {
                set_tag(&mut tags, "GGA".to_string(), tag.to_string());
            } else if lowercase(&xc) != "lda" {
                return Err(self.fail(&format!(
                    "unknown functional '{}'; use one of pbe, pbesol, rpbe, revpbe, am05, pw91, b3lyp, lda, or set the GGA tag directly",
                    xc
                )));
            }
        }

        if properties.contains(&Property::Stress) {
            set_tag(&mut tags, "ISIF".to_string(), "2".to_string());
        }

        for (key, value) in self.parameters().as_map()? {
            if RESERVED_KEYS.contains(key.as_str()) {
                continue;
            }
            set_tag(&mut tags, uppercase(key), incar_value(value));
        }

        let block = self.parameter("incar");
        if !block.is_null() {
            let map = block.as_map().map_err(|_| {
                self.fail("the 'incar' parameter must be a mapping of tags to values")
            })?;
            for (key, value) in map {
                set_tag(&mut tags, uppercase(key), incar_value(value));
            }
        }

        let mut out = String::from("! INCAR written by FastAtoms\n");
        for (key, value) in tags {
            out.push_str(&format!("{} = {}\n", key, value));
        }
        Ok(out)
    }

    /// Generate INCAR including automatic `ISPIN`/`MAGMOM`/`LNONCOLLINEAR` tags
    /// derived from `atoms.magmoms()` (reordered into `POSCAR` species order)
    /// when not explicitly overridden in calculator parameters.
    pub fn incar_string_for_atoms(
        &self,
        atoms: &Atoms,
        layout: &VaspSpeciesLayout,
        properties: &[Property],
    ) -> Result<String> {
        let mut text = self.incar_string(properties)?;
        if !atoms.has_magmoms() {
            return Ok(text);
        }
        let upper = text.to_ascii_uppercase();
        let has_tag = |k: &str| {
            upper
                .lines()
                .any(|l| l.trim_start().starts_with(k) && l.contains('='))
        };
        match atoms.magmoms() {
            crate::core::atoms::MagneticMoments::Collinear(m) => {
                if !has_tag("ISPIN") {
                    text.push_str("ISPIN = 2\n");
                }
                if !has_tag("MAGMOM") {
                    let vals: Vec<String> = layout
                        .order
                        .iter()
                        .map(|&idx| format!("{:.4}", m[idx]))
                        .collect();
                    text.push_str(&format!("MAGMOM = {}\n", vals.join(" ")));
                }
            }
            crate::core::atoms::MagneticMoments::NonCollinear(vecs) => {
                if !has_tag("LNONCOLLINEAR") {
                    text.push_str("LNONCOLLINEAR = .TRUE.\n");
                }
                if !has_tag("MAGMOM") {
                    let mut vals = Vec::with_capacity(3 * layout.order.len());
                    for &idx in &layout.order {
                        let v = vecs[idx];
                        vals.push(format!("{:.4} {:.4} {:.4}", v.x, v.y, v.z));
                    }
                    text.push_str(&format!("MAGMOM = {}\n", vals.join(" ")));
                }
            }
            crate::core::atoms::MagneticMoments::None => {}
        }
        Ok(text)
    }

    pub fn kpoints_string(&self) -> Result<String> {
        for (key, _) in self.parameters().as_map()? {
            if uppercase(key) == "KSPACING" {
                return Ok(String::new());
            }
        }
        if let Ok(map) = self.parameter("incar").as_map() {
            for (key, _) in map {
                if uppercase(key) == "KSPACING" {
                    return Ok(String::new());
                }
            }
        }

        let mut grid = [1i64, 1, 1];
        let kpts = self.parameter("kpts");
        if kpts.is_number() {
            let n = kpts.as_int()?;
            grid = [n, n, n];
        } else if kpts.is_list() {
            if kpts.size() != 3 {
                return Err(self.fail("'kpts' must be a single integer or a list of three integers"));
            }
            for k in 0..3 {
                grid[k] = kpts.at(k)?.as_int()?;
            }
        } else if !kpts.is_null() {
            return Err(self.fail("'kpts' must be a single integer or a list of three integers"));
        }
        for n in grid {
            if n < 1 {
                return Err(self.fail("'kpts' entries must be at least 1"));
            }
        }

        let mut shift = [0.0, 0.0, 0.0];
        let shift_val = self.parameter("kpts_shift");
        if !shift_val.is_null() {
            let values = shift_val.as_doubles()?;
            if values.len() != 3 {
                return Err(self.fail("'kpts_shift' must have three components"));
            }
            shift.copy_from_slice(&values);
        }

        let gamma_centred = self.parameter("gamma").value_or_bool(true)?;
        let mut out = String::new();
        out.push_str("Automatic mesh written by FastAtoms\n");
        out.push_str("0\n");
        out.push_str(if gamma_centred { "Gamma\n" } else { "Monkhorst-Pack\n" });
        out.push_str(&format!(" {} {} {}\n", grid[0], grid[1], grid[2]));
        out.push_str(&format!(
            " {} {} {}\n",
            format_real(shift[0], 12),
            format_real(shift[1], 12),
            format_real(shift[2], 12)
        ));
        Ok(out)
    }

    fn write_potcar(&self, directory: &Path, symbols: &[String]) -> Result<()> {
        if !self.parameter("write_potcar").value_or_bool(true)? {
            return Ok(());
        }

        let root = {
            let p = self.parameter("pp_path");
            if p.is_null() {
                environment_value("VASP_PP_PATH", "")
            } else {
                p.as_string()?.to_string()
            }
        };
        if root.is_empty() {
            if directory.join("POTCAR").exists() {
                return Ok(());
            }
            return Err(self.fail(&format!(
                "no POTCAR library configured: set the 'pp_path' parameter or the VASP_PP_PATH environment variable, place a POTCAR in '{}', or set write_potcar: false",
                directory.display()
            )));
        }

        let mut flavour = self.parameter("pp_flavour").value_or_str("")?;
        if flavour.is_empty() {
            let xc = lowercase(&self.parameter("xc").value_or_str("pbe")?);
            flavour = if xc == "lda" {
                "potpaw_LDA".to_string()
            } else {
                "potpaw_PBE".to_string()
            };
        }

        let setups = self.parameter("setups");
        if !setups.is_null() && !setups.is_map() {
            return Err(self.fail("the 'setups' parameter must be a mapping of element to POTCAR name"));
        }

        let mut combined = String::new();
        for symbol in symbols {
            let mut folder = symbol.clone();
            if let Some(choice) = setups.find(symbol) {
                let requested = choice.as_string()?;
                if !requested.is_empty() {
                    folder = if requested.starts_with('_') {
                        format!("{}{}", symbol, requested)
                    } else {
                        requested.to_string()
                    };
                }
            }

            let candidates = [
                PathBuf::from(&root).join(&flavour).join(&folder).join("POTCAR"),
                PathBuf::from(&root).join(&folder).join("POTCAR"),
            ];
            let found_plain = candidates.iter().find(|c| c.is_file());
            let potcar_text = if let Some(found_path) = found_plain {
                read_text_file(found_path)?
            } else {
                let gz_candidates = [
                    PathBuf::from(&root).join(&flavour).join(&folder).join("POTCAR.gz"),
                    PathBuf::from(&root).join(&folder).join("POTCAR.gz"),
                ];
                if let Some(gz_path) = gz_candidates.iter().find(|c| c.is_file()) {
                    use std::io::Read;
                    let file = fs::File::open(gz_path).map_err(|e| {
                        self.fail(&format!("cannot open '{}': {}", gz_path.display(), e))
                    })?;
                    let mut decoder = flate2::read::GzDecoder::new(file);
                    let mut decoded = String::new();
                    decoder.read_to_string(&mut decoded).map_err(|e| {
                        self.fail(&format!("cannot decompress '{}': {}", gz_path.display(), e))
                    })?;
                    decoded
                } else {
                    let mut tried = String::new();
                    for c in &candidates {
                        tried.push_str(&format!("\n    {}", c.display()));
                    }
                    for c in &gz_candidates {
                        tried.push_str(&format!("\n    {}", c.display()));
                    }
                    return Err(self.fail(&format!("no POTCAR found for {}; tried:{}", symbol, tried)));
                }
            };
            combined.push_str(&potcar_text);
            if !combined.is_empty() && !combined.ends_with('\n') {
                combined.push('\n');
            }
        }
        write_text_file(&directory.join("POTCAR"), &combined)
    }

    pub fn parse_outcar(text: &str) -> Result<Results> {
        let lines = split_lines(text);
        let mut results = Results::default();

        for line in lines.iter().rev() {
            if line.contains("TOTEN") && line.contains("free") {
                let values = scan_numbers(line);
                if let Some(&v) = values.last() {
                    results.free_energy = Some(v);
                }
                break;
            }
        }
        for line in lines.iter().rev() {
            if let Some(at) = line.find("energy(sigma->0)") {
                let values = scan_numbers(&line[at..]);
                if let Some(&v) = values.last() {
                    results.energy = Some(v);
                }
                break;
            }
        }
        if results.energy.is_none() && results.free_energy.is_some() {
            results.energy = results.free_energy;
        }
        if results.free_energy.is_none() && results.energy.is_some() {
            results.free_energy = results.energy;
        }

        if let Some(force_header) = find_last_line(&lines, "TOTAL-FORCE") {
            let mut row = force_header + 1;
            while row < lines.len() && lines[row].contains("---") {
                row += 1;
            }
            while row < lines.len() {
                let values = scan_numbers(&lines[row]);
                if values.len() < 6 {
                    break;
                }
                results.forces.push(values[3]);
                results.forces.push(values[4]);
                results.forces.push(values[5]);
                row += 1;
            }
        }

        if let Some(stress_line) = find_last_line(&lines, "in kB") {
            let line = &lines[stress_line];
            if let Some(at) = line.find("in kB") {
                let values = scan_numbers(&line[at + 5..]);
                if values.len() >= 6 {
                    let scale = -0.1 * units::GPa;
                    results.stress = Some([
                        values[0] * scale,
                        values[1] * scale,
                        values[2] * scale,
                        values[4] * scale,
                        values[5] * scale,
                        values[3] * scale,
                    ]);
                }
            }
        }

        let mut extra = Value::empty_map();
        if let Some(fermi) = find_last_line(&lines, "E-fermi") {
            let values = scan_numbers(&lines[fermi]);
            if let Some(&first) = values.first() {
                extra.insert("fermi_energy".to_string(), Value::Float(first))?;
            }
        }
        if let Some(mag) = find_last_line(&lines, "magnetization") {
            let line = &lines[mag];
            if line.contains("number of electron") {
                let values = scan_numbers(line);
                if values.len() >= 2 {
                    results.magmom = Some(*values.last().unwrap());
                    extra.insert(
                        "nelect".to_string(),
                        Value::Float(values[values.len() - 2]),
                    )?;
                }
            }
        }
        // Parse final per-atom magnetic moments from `magnetization (x)`, `(y)`, `(z)` tables.
        let parse_mag_table = |header: &str| -> Option<Vec<f64>> {
            let idx = find_last_line(&lines, header)?;
            let mut row = idx + 1;
            while row < lines.len() && !lines[row].contains("---") {
                row += 1;
            }
            if row >= lines.len() {
                return None;
            }
            row += 1;
            let mut vals = Vec::new();
            while row < lines.len() {
                let l = lines[row].trim();
                if l.is_empty() || l.starts_with("---") || l.starts_with("tot") {
                    break;
                }
                let nums = scan_numbers(l);
                if nums.len() < 2 {
                    break;
                }
                vals.push(*nums.last().unwrap());
                row += 1;
            }
            if vals.is_empty() {
                None
            } else {
                Some(vals)
            }
        };
        if let Some(mx) = parse_mag_table("magnetization (x)") {
            if let (Some(my), Some(mz)) = (
                parse_mag_table("magnetization (y)"),
                parse_mag_table("magnetization (z)"),
            ) {
                if my.len() == mx.len() && mz.len() == mx.len() {
                    let vecs: Vec<crate::core::vec3::Vec3> = (0..mx.len())
                        .map(|i| crate::core::vec3::Vec3::new(mx[i], my[i], mz[i]))
                        .collect();
                    results.magmoms = crate::core::atoms::MagneticMoments::NonCollinear(vecs);
                } else {
                    results.magmoms = crate::core::atoms::MagneticMoments::Collinear(mx);
                }
            } else {
                results.magmoms = crate::core::atoms::MagneticMoments::Collinear(mx);
            }
        }
        extra.insert(
            "converged".to_string(),
            Value::Bool(find_last_line(&lines, "reached required accuracy").is_some()),
        )?;
        if let Some(iterations) = find_last_line(&lines, "Iteration") {
            let values = scan_numbers(&lines[iterations]);
            if values.len() >= 2 {
                extra.insert("ionic_steps".to_string(), Value::Int(values[0] as i64))?;
                extra.insert(
                    "electronic_steps".to_string(),
                    Value::Int(values[1] as i64),
                )?;
            }
        }
        results.extra = extra;
        Ok(results)
    }
}

/// Compute per-atom `[x, y, z]` freedom flags from `FixAtoms` and
/// axis-aligned `FixLine` / `FixPlane` constraints.
pub fn free_axis_flags(atoms: &Atoms) -> Vec<[bool; 3]> {
    use crate::core::constraints::{Constraint, FixAtoms, FixLine, FixPlane};

    let mut flags = vec![[true, true, true]; atoms.size()];
    for c in atoms.constraints() {
        let any = c.as_any();
        if let Some(fix) = any.downcast_ref::<FixAtoms>() {
            for &i in fix.indices() {
                if i < flags.len() {
                    flags[i] = [false, false, false];
                }
            }
        } else if let Some(line) = any.downcast_ref::<FixLine>() {
            let d = line.direction().normalized();
            let axis = [d.x.abs() > 0.999999, d.y.abs() > 0.999999, d.z.abs() > 0.999999];
            if axis[0] || axis[1] || axis[2] {
                for &i in line.indices() {
                    if i < flags.len() {
                        for k in 0..3 {
                            flags[i][k] &= axis[k];
                        }
                    }
                }
            }
        } else if let Some(plane) = any.downcast_ref::<FixPlane>() {
            let n = plane.normal().normalized();
            for &i in plane.indices() {
                if i < flags.len() {
                    if n.x.abs() > 0.999999 {
                        flags[i][0] = false;
                    } else if n.y.abs() > 0.999999 {
                        flags[i][1] = false;
                    } else if n.z.abs() > 0.999999 {
                        flags[i][2] = false;
                    }
                }
            }
        }
    }
    flags
}

/// Parse a VASP `CONTCAR` (identical format to `POSCAR`) into [`Atoms`].
pub fn parse_contcar(text: &str) -> Result<Atoms> {
    crate::io::vasp::parse_poscar(text, "CONTCAR")
}

/// Read a VASP `CONTCAR` from disk.
pub fn read_contcar(path: &Path) -> Result<Atoms> {
    parse_contcar(&read_text_file(path)?)
}

impl VaspCalculator {
    /// Read `CONTCAR` from `directory` and reorder atoms back to the caller's
    /// original indexing if `self.order` was recorded during `write_input`.
    pub fn read_relaxed_structure(&self, directory: &Path) -> Result<Atoms> {
        let contcar = directory.join("CONTCAR");
        let parsed = read_contcar(&contcar)?;
        if self.order.is_empty() || self.order.len() != parsed.size() {
            return Ok(parsed);
        }
        let n = parsed.size();
        let mut numbers = vec![0i32; n];
        let mut positions = vec![0.0f64; 3 * n];
        for (row, &target) in self.order.iter().enumerate() {
            numbers[target] = parsed.number(row);
            positions[3 * target] = parsed.positions()[3 * row];
            positions[3 * target + 1] = parsed.positions()[3 * row + 1];
            positions[3 * target + 2] = parsed.positions()[3 * row + 2];
        }
        Atoms::new(numbers, positions, *parsed.cell())
    }
}

/// Streaming `quick-xml` parser for VASP `vasprun.xml`.
///
/// Extracts the last `<calculation>` block's `e_wo_entrp` (energy),
/// `e_fr_energy` (free energy), `<varray name="forces">`,
/// `<varray name="stress">`, and `efermi`.
pub fn parse_vasprun_xml(xml: &str) -> Result<Results> {
    use quick_xml::events::Event;
    use quick_xml::{Reader, XmlVersion};

    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);

    let mut results = Results::default();
    let mut efermi: Option<f64> = None;

    let mut in_calc = false;
    let mut cur_varray = String::new();
    let mut cur_item_name = String::new();
    let mut in_v = false;
    let mut cur_forces: Vec<f64> = Vec::new();
    let mut cur_stress: Vec<Vec<f64>> = Vec::new();
    let mut cur_energy: Option<f64> = None;
    let mut cur_free_energy: Option<f64> = None;
    let mut cur_efermi: Option<f64> = None;
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match e.name().as_ref() {
                "calculation" => {
                    in_calc = true;
                    cur_forces.clear();
                    cur_stress.clear();
                    cur_energy = None;
                    cur_free_energy = None;
                    cur_efermi = None;
                }
                "varray" if in_calc => {
                    cur_varray.clear();
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == "name" {
                            if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                                cur_varray = v.into_owned();
                            }
                        }
                    }
                }
                "i" if in_calc => {
                    cur_item_name.clear();
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == "name" {
                            if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                                cur_item_name = v.into_owned();
                            }
                        }
                    }
                }
                "v" if in_calc => {
                    in_v = true;
                }
                _ => {}
            },
            Ok(Event::Text(t)) if in_calc => {
                let txt = t.xml_content(XmlVersion::Implicit1_0);
                {
                    if in_v {
                        let vals = scan_numbers(&txt);
                        if cur_varray == "forces" && vals.len() >= 3 {
                            cur_forces.extend_from_slice(&[vals[0], vals[1], vals[2]]);
                        } else if cur_varray == "stress" && vals.len() >= 3 {
                            cur_stress.push(vec![vals[0], vals[1], vals[2]]);
                        }
                    } else if !cur_item_name.is_empty() {
                        if let Ok(val) = txt.trim().parse::<f64>() {
                            match cur_item_name.as_str() {
                                "e_wo_entrp" => cur_energy = Some(val),
                                "e_0_energy" if cur_energy.is_none() => cur_energy = Some(val),
                                "e_fr_energy" => cur_free_energy = Some(val),
                                "efermi" => cur_efermi = Some(val),
                                _ => {}
                            }
                        }
                    }
                }
            }
            Ok(Event::End(e)) => match e.name().as_ref() {
                "v" => in_v = false,
                "i" => cur_item_name.clear(),
                "varray" => cur_varray.clear(),
                "calculation" => {
                    in_calc = false;
                    results.energy = cur_energy.or(cur_free_energy);
                    results.free_energy = cur_free_energy.or(cur_energy);
                    if !cur_forces.is_empty() {
                        results.forces = cur_forces.clone();
                    }
                    if cur_stress.len() == 3 {
                        let scale = -0.1 * units::GPa;
                        results.stress = Some([
                            cur_stress[0][0] * scale,
                            cur_stress[1][1] * scale,
                            cur_stress[2][2] * scale,
                            0.5 * (cur_stress[1][2] + cur_stress[2][1]) * scale,
                            0.5 * (cur_stress[0][2] + cur_stress[2][0]) * scale,
                            0.5 * (cur_stress[0][1] + cur_stress[1][0]) * scale,
                        ]);
                    }
                    if cur_efermi.is_some() {
                        efermi = cur_efermi;
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) => break,
            Err(e) => {
                return Err(FastAtomsError::calculator(format!(
                    "vasprun.xml parse error: {}",
                    e
                )));
            }
            _ => {}
        }
        buf.clear();
    }

    let mut extra = Value::empty_map();
    if let Some(ef) = efermi {
        extra.insert("fermi_energy".to_string(), Value::Float(ef))?;
    }
    extra.insert(
        "source".to_string(),
        Value::String("vasprun.xml".to_string()),
    )?;
    results.extra = extra;
    Ok(results)
}

/// Read and parse a VASP `OUTCAR` file using `memmap2` for large files.
///
/// For files larger than 16 MiB, scans only the trailing 16 MiB window (which
/// contains the final ionic step's energy, forces, stress, Fermi energy, and
/// convergence banner) without loading the entire multi-GB log into memory.
pub fn read_outcar_tail(path: &Path) -> Result<Results> {
    use memmap2::Mmap;
    const WINDOW_BYTES: usize = 16 * 1024 * 1024;

    let file = fs::File::open(path).map_err(|e| {
        FastAtomsError::calculator(format!("vasp: cannot open '{}': {}", path.display(), e))
    })?;
    let meta = file.metadata().map_err(|e| {
        FastAtomsError::calculator(format!("vasp: cannot stat '{}': {}", path.display(), e))
    })?;
    if meta.len() == 0 {
        return Ok(Results::default());
    }
    let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
        FastAtomsError::calculator(format!("vasp: cannot mmap '{}': {}", path.display(), e))
    })?;
    let mut start = mmap.len().saturating_sub(WINDOW_BYTES);
    if start > 0 {
        // Advance past any partial leading line so we never start mid-line or mid-UTF-8 char.
        if let Some(rel_nl) = mmap[start..].iter().position(|&b| b == b'\n') {
            start += rel_nl + 1;
        }
    }
    let slice = &mmap[start..];
    let text = String::from_utf8_lossy(slice);
    VaspCalculator::parse_outcar(&text)
}

impl Calculator for VaspCalculator {
    fn name(&self) -> &str {
        "vasp"
    }

    fn implemented_properties(&self) -> Vec<Property> {
        vec![
            Property::Energy,
            Property::FreeEnergy,
            Property::Forces,
            Property::Stress,
            Property::Magmom,
        ]
    }

    fn state(&self) -> &CalculatorState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut CalculatorState {
        &mut self.state
    }

    fn to_string(&self) -> String {
        self.file_io_to_string()
    }

    fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
        self.compute_file_io(atoms, properties)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn clone_for_directory(
        &self,
        subdir: Option<&Path>,
    ) -> Result<Option<Box<dyn Calculator>>> {
        let mut params = self.parameters().clone();
        if let Some(dir) = subdir {
            params.insert("directory".to_string(), Value::String(dir.display().to_string()))?;
        }
        Ok(Some(Box::new(VaspCalculator::new(params)?)))
    }
}

impl FileIOBackend for VaspCalculator {
    fn default_command(&self) -> &str {
        "vasp_std"
    }

    fn command_environment_names(&self) -> Vec<String> {
        vec![
            "FASTATOMS_VASP_COMMAND".to_string(),
            "ASE_VASP_COMMAND".to_string(),
            "VASP_COMMAND".to_string(),
            "VASP_SCRIPT".to_string(),
        ]
    }

    fn last_process(&self) -> &ProcessResult {
        &self.last_process
    }

    fn set_last_process(&mut self, result: ProcessResult) {
        self.last_process = result;
    }

    fn prepare_parse(&mut self, atoms: &Atoms) -> Result<()> {
        let layout = vasp_species_layout(atoms)?;
        self.order = layout.order;
        Ok(())
    }

    fn write_input(
        &mut self,
        directory: &Path,
        atoms: &Atoms,
        properties: &[Property],
    ) -> Result<()> {
        let layout = vasp_species_layout(atoms)?;
        self.order = layout.order.clone();

        write_text_file(&directory.join("POSCAR"), &self.poscar_string(atoms, &layout)?)?;
        write_text_file(
            &directory.join("INCAR"),
            &self.incar_string_for_atoms(atoms, &layout, properties)?,
        )?;

        let kpoints = self.kpoints_string()?;
        if kpoints.is_empty() {
            let _ = fs::remove_file(directory.join("KPOINTS"));
        } else {
            write_text_file(&directory.join("KPOINTS"), &kpoints)?;
        }

        self.write_potcar(directory, &layout.symbols)
    }

    fn parse_output(&mut self, directory: &Path) -> Result<()> {
        let outcar = directory.join("OUTCAR");
        let vasprun = directory.join("vasprun.xml");
        let mut parsed = if outcar.is_file() {
            read_outcar_tail(&outcar)?
        } else if vasprun.is_file() {
            parse_vasprun_xml(&read_text_file(&vasprun)?)?
        } else {
            return Err(FastAtomsError::calculator(format!(
                "{}: neither OUTCAR nor vasprun.xml found in '{}'; the run may not have started",
                self.name(),
                abs_path_string(directory)
            )));
        };
        if parsed.energy.is_none() {
            return Err(FastAtomsError::calculator(format!(
                "{}: output contains no total energy; the run probably failed - see '{}'",
                self.name(),
                abs_path_string(directory)
            )));
        }

        if !self.order.is_empty() && parsed.forces.len() == 3 * self.order.len() {
            let mut reordered = vec![0.0; parsed.forces.len()];
            for (row, &target) in self.order.iter().enumerate() {
                reordered[3 * target] = parsed.forces[3 * row];
                reordered[3 * target + 1] = parsed.forces[3 * row + 1];
                reordered[3 * target + 2] = parsed.forces[3 * row + 2];
            }
            parsed.forces = reordered;
        }

        self.state.results = parsed;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;
    use crate::core::constraints::{FixAtoms, FixLine, FixPlane};
    use crate::core::vec3::Vec3;
    use std::sync::Arc;

    #[test]
    fn poscar_writes_selective_dynamics_and_contcar_round_trips() {
        let mut atoms = Atoms::from_symbols(
            &["Si".into(), "Si".into(), "Si".into()],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            Cell::cubic(5.43),
        )
        .unwrap();
        atoms
            .set_constraints(vec![
                Arc::new(FixAtoms::new(vec![0])),
                Arc::new(FixLine::new(vec![1], Vec3::new(0.0, 0.0, 1.0)).unwrap()),
                Arc::new(FixPlane::new(vec![2], Vec3::new(0.0, 1.0, 0.0)).unwrap()),
            ])
            .unwrap();

        let calc = VaspCalculator::default();
        let layout = vasp_species_layout(&atoms).unwrap();
        let text = calc.poscar_string(&atoms, &layout).unwrap();
        assert!(text.contains("Selective dynamics"));
        assert!(text.contains("F F F"));
        assert!(text.contains("F F T"));
        assert!(text.contains("T F T"));

        let back = parse_contcar(&text).unwrap();
        assert_eq!(back.size(), 3);
        assert_eq!(back.formula(), "Si3");
    }

    #[test]
    fn parses_vasprun_xml_last_calculation() {
        let xml = r#"
<modeling>
  <calculation>
    <energy>
      <i name="e_fr_energy">-10.0</i>
      <i name="e_wo_entrp">-9.9</i>
    </energy>
  </calculation>
  <calculation>
    <dos><i name="efermi">5.25</i></dos>
    <varray name="forces">
      <v>0.10 -0.20 0.30</v>
      <v>-0.10 0.20 -0.30</v>
    </varray>
    <varray name="stress">
      <v>1.0 0.0 0.0</v>
      <v>0.0 2.0 0.0</v>
      <v>0.0 0.0 3.0</v>
    </varray>
    <energy>
      <i name="e_fr_energy">-11.5</i>
      <i name="e_wo_entrp">-11.4</i>
    </energy>
  </calculation>
</modeling>
"#;
        let res = parse_vasprun_xml(xml).unwrap();
        approx::assert_abs_diff_eq!(res.energy.unwrap(), -11.4, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(res.free_energy.unwrap(), -11.5, epsilon = 1e-12);
        assert_eq!(res.forces.len(), 6);
        approx::assert_abs_diff_eq!(res.forces[0], 0.10, epsilon = 1e-12);
        assert!(res.stress.is_some());
        approx::assert_abs_diff_eq!(
            res.extra.find("fermi_energy").unwrap().as_double().unwrap(),
            5.25,
            epsilon = 1e-12
        );
    }

    #[test]
    fn vasp_reserved_keys_do_not_leak_and_cache_hit_preserves_force_order() {
        let dir = std::env::temp_dir().join(format!("fa_vasp_cache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // Interleaved species: H(0), O(1), H(2) -> POSCAR order is H(0), H(2), O(1).
        let atoms = Atoms::from_symbols(
            &["H".into(), "O".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            Cell::cubic(10.0),
        )
        .unwrap();

        let mut params = Value::empty_map();
        params
            .insert("directory".to_string(), Value::String(dir.display().to_string()))
            .unwrap();
        params
            .insert("execution".to_string(), Value::String("local".to_string()))
            .unwrap();
        params.insert("use_cache".to_string(), Value::Bool(true)).unwrap();
        params
            .insert("job_name".to_string(), Value::String("water-test".to_string()))
            .unwrap();
        let mut calc = VaspCalculator::new(params).unwrap();

        // 1. INCAR must not contain leaked execution/use_cache/job_name keys.
        let incar = calc.incar_string(&[Property::Energy, Property::Forces]).unwrap();
        assert!(!incar.contains("EXECUTION"));
        assert!(!incar.contains("USE_CACHE"));
        assert!(!incar.contains("JOB_NAME"));

        // 2. Seed a cached vasprun.xml + matching CacheMetadata with forces in POSCAR order
        //    (row 0 -> atom 0 [H], row 1 -> atom 2 [H], row 2 -> atom 1 [O]).
        let xml = r#"<modeling><calculation>
  <varray name="forces">
    <v>1.0 0.0 0.0</v>
    <v>3.0 0.0 0.0</v>
    <v>2.0 0.0 0.0</v>
  </varray>
  <energy><i name="e_fr_energy">-14.0</i><i name="e_wo_entrp">-14.0</i></energy>
</calculation></modeling>"#;
        fs::write(dir.join("vasprun.xml"), xml).unwrap();
        let props = [Property::Energy, Property::Forces];
        let fp = crate::calculators::execution::calculation_fingerprint(
            &atoms,
            calc.name(),
            calc.parameters(),
            &props,
        );
        let meta = crate::calculators::execution::CacheMetadata::new(
            calc.name(),
            fp,
            atoms.size(),
            true,
            &props,
        );
        meta.save(&dir).unwrap();

        // Compute via cache hit WITHOUT calling write_input first: forces must be
        // permuted back into atoms order: atom 0 -> 1.0, atom 1 -> 2.0, atom 2 -> 3.0.
        calc.compute(&atoms, &props).unwrap();
        let f = &calc.results().forces;
        approx::assert_abs_diff_eq!(f[0], 1.0, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(f[3], 2.0, epsilon = 1e-12);
        approx::assert_abs_diff_eq!(f[6], 3.0, epsilon = 1e-12);

        let _ = fs::remove_dir_all(&dir);
    }
}
