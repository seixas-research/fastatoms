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

        out.push_str(if direct { "Direct\n" } else { "Cartesian\n" });
        let coords = if direct {
            atoms.scaled_positions(false)?
        } else {
            atoms.positions().to_vec()
        };
        for &index in &layout.order {
            out.push_str(&format!(
                "  {}{}{}\n",
                format_coordinate(coords[3 * index]),
                format_coordinate(coords[3 * index + 1]),
                format_coordinate(coords[3 * index + 2])
            ));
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
            let found = candidates.iter().find(|c| c.is_file());
            let Some(found_path) = found else {
                let mut tried = String::new();
                for c in &candidates {
                    tried.push_str(&format!("\n    {}", c.display()));
                    for suffix in [".gz", ".Z", ".bz2"] {
                        let compressed = PathBuf::from(format!("{}{}", c.display(), suffix));
                        if compressed.exists() {
                            tried.push_str(&format!(
                                "  (found {} - FastAtoms reads plain POTCAR files, please decompress it)",
                                compressed.display()
                            ));
                        }
                    }
                }
                return Err(self.fail(&format!("no POTCAR found for {}; tried:{}", symbol, tried)));
            };
            combined.push_str(&read_text_file(found_path)?);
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

    fn write_input(
        &mut self,
        directory: &Path,
        atoms: &Atoms,
        properties: &[Property],
    ) -> Result<()> {
        let layout = vasp_species_layout(atoms)?;
        self.order = layout.order.clone();

        write_text_file(&directory.join("POSCAR"), &self.poscar_string(atoms, &layout)?)?;
        write_text_file(&directory.join("INCAR"), &self.incar_string(properties)?)?;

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
        if !outcar.is_file() {
            return Err(FastAtomsError::calculator(format!(
                "{}: no OUTCAR in '{}'; the run may not have started",
                self.name(),
                abs_path_string(directory)
            )));
        }

        let mut parsed = Self::parse_outcar(&read_text_file(&outcar)?)?;
        if parsed.energy.is_none() {
            return Err(FastAtomsError::calculator(format!(
                "{}: OUTCAR contains no total energy; the run probably failed - see '{}'",
                self.name(),
                abs_path_string(&outcar)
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
