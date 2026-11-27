use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use once_cell::sync::Lazy;

use crate::calculators::calculator::{Calculator, CalculatorState};
use crate::calculators::file_io_calculator::{abs_path_string, FileIOBackend};
use crate::calculators::results::{matrix_to_voigt, Property, Results};
use crate::core::atoms::Atoms;
use crate::core::elements::number_from_symbol;
use crate::core::units;
use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::util::process::{environment_value, first_environment_value, ProcessResult};
use crate::util::text::{
    find_last_line, format_real, lowercase, read_text_file, scan_numbers, split_lines, trim,
    write_text_file,
};

static RESERVED_KEYS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "directory",
        "command",
        "log_file",
        "timeout",
        "environment",
        "label",
        "xc",
        "kpts",
        "kpts_shift",
        "pp_path",
        "fractional",
        "fdf",
        "mesh_cutoff",
    ]
    .into_iter()
    .collect()
});

fn xc_setting(xc: &str) -> Option<(&'static str, &'static str)> {
    match lowercase(xc).as_str() {
        "lda" | "pz" => Some(("LDA", "PZ")),
        "ca" => Some(("LDA", "CA")),
        "pw92" => Some(("LDA", "PW92")),
        "pbe" => Some(("GGA", "PBE")),
        "pbesol" => Some(("GGA", "PBEsol")),
        "revpbe" => Some(("GGA", "revPBE")),
        "rpbe" => Some(("GGA", "RPBE")),
        "blyp" => Some(("GGA", "LYP")),
        "wc" => Some(("GGA", "WC")),
        "vdw" => Some(("VDW", "DRSLL")),
        _ => None,
    }
}

fn fdf_key(key: &str) -> String {
    key.replace('_', ".")
}

fn fdf_scalar(value: &Value) -> String {
    match value {
        Value::Bool(b) => if *b { ".true." } else { ".false." }.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => format_real(*f, 12),
        Value::String(s) => s.clone(),
        _ => value.to_string(),
    }
}

fn fdf_directive(key: &str, value: &Value) -> String {
    let name = fdf_key(key);
    let Value::List(list) = value else {
        return format!("{}  {}\n", name, fdf_scalar(value));
    };
    let mut out = format!("%block {}\n", name);
    for row in list {
        out.push_str("   ");
        if let Value::List(inner) = row {
            for item in inner {
                out.push_str(&fdf_scalar(item));
                out.push(' ');
            }
        } else {
            out.push_str(&fdf_scalar(row));
        }
        out.push('\n');
    }
    out.push_str(&format!("%endblock {}\n", name));
    out
}

fn format_coordinate(v: f64) -> String {
    format!("{:16.9}", v)
}

#[derive(Clone, Debug)]
pub struct SiestaCalculator {
    state: CalculatorState,
    last_process: ProcessResult,
}

impl Default for SiestaCalculator {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl SiestaCalculator {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            state: CalculatorState::new(parameters)?,
            last_process: ProcessResult::default(),
        })
    }

    pub fn label(&self) -> String {
        self.parameter("label")
            .value_or_str("siesta")
            .unwrap_or_else(|_| "siesta".to_string())
    }

    pub fn fdf_string(&self, atoms: &Atoms) -> Result<String> {
        if !atoms.cell().is_invertible() {
            return Err(self.fail(
                "SIESTA needs a full 3x3 cell; give the structure a cell (for a molecule, call center(vacuum=...)) before running",
            ));
        }

        let mut species: Vec<String> = Vec::new();
        let mut species_of_atom = Vec::with_capacity(atoms.size());
        for i in 0..atoms.size() {
            let symbol = atoms.symbol(i)?;
            if let Some(pos) = species.iter().position(|s| s == &symbol) {
                species_of_atom.push(pos);
            } else {
                species_of_atom.push(species.len());
                species.push(symbol);
            }
        }

        let mut out = String::new();
        out.push_str("# fdf deck written by FastAtoms\n\n");
        out.push_str(&format!("SystemName      {}\n", atoms.formula()));
        out.push_str(&format!("SystemLabel     {}\n", self.label()));
        out.push_str(&format!("NumberOfAtoms   {}\n", atoms.size()));
        out.push_str(&format!("NumberOfSpecies {}\n\n", species.len()));

        out.push_str("%block ChemicalSpeciesLabel\n");
        for (k, symbol) in species.iter().enumerate() {
            out.push_str(&format!(
                "   {}  {}  {}\n",
                k + 1,
                number_from_symbol(symbol)?,
                symbol
            ));
        }
        out.push_str("%endblock ChemicalSpeciesLabel\n\n");

        out.push_str("LatticeConstant 1.0 Ang\n%block LatticeVectors\n");
        for row in 0..3 {
            let v = atoms.cell().matrix().row(row);
            out.push_str(&format!(
                "   {}{}{}\n",
                format_coordinate(v.x),
                format_coordinate(v.y),
                format_coordinate(v.z)
            ));
        }
        out.push_str("%endblock LatticeVectors\n\n");

        let fractional = self.parameter("fractional").value_or_bool(true)?;
        out.push_str(&format!(
            "AtomicCoordinatesFormat {}\n%block AtomicCoordinatesAndAtomicSpecies\n",
            if fractional { "Fractional" } else { "Ang" }
        ));
        let coords = if fractional {
            atoms.scaled_positions(false)?
        } else {
            atoms.positions().to_vec()
        };
        for i in 0..atoms.size() {
            out.push_str(&format!(
                "   {}{}{}   {}\n",
                format_coordinate(coords[3 * i]),
                format_coordinate(coords[3 * i + 1]),
                format_coordinate(coords[3 * i + 2]),
                species_of_atom[i] + 1
            ));
        }
        out.push_str("%endblock AtomicCoordinatesAndAtomicSpecies\n\n");

        let kpts = self.parameter("kpts");
        if !kpts.is_null() {
            let mut grid = [1i64, 1, 1];
            if kpts.is_number() {
                let n = kpts.as_int()?;
                grid = [n, n, n];
            } else if kpts.is_list() && kpts.size() == 3 {
                for k in 0..3 {
                    grid[k] = kpts.at(k)?.as_int()?;
                }
            } else {
                return Err(self.fail("'kpts' must be a single integer or a list of three integers"));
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

            out.push_str("%block kgrid_Monkhorst_Pack\n");
            for row in 0..3 {
                for col in 0..3 {
                    out.push_str(&format!("   {}", if row == col { grid[row] } else { 0 }));
                }
                out.push_str(&format!("   {}\n", format_real(shift[row], 12)));
            }
            out.push_str("%endblock kgrid_Monkhorst_Pack\n\n");
        }

        let mut directives: Vec<(String, String)> = Vec::new();
        let emit = |dirs: &mut Vec<(String, String)>, key: String, text: String| {
            if let Some(entry) = dirs.iter_mut().find(|(k, _)| k == &key) {
                entry.1 = text;
            } else {
                dirs.push((key, text));
            }
        };

        let xc = self.parameter("xc").value_or_str("pbe")?;
        if !xc.is_empty() {
            let Some((functional, authors)) = xc_setting(&xc) else {
                return Err(self.fail(&format!(
                    "unknown functional '{}'; use lda, pz, ca, pw92, pbe, pbesol, revpbe, rpbe, blyp, wc or vdw, or set XC.functional directly",
                    xc
                )));
            };
            emit(
                &mut directives,
                "XC.functional".to_string(),
                format!("XC.functional  {}\n", functional),
            );
            emit(
                &mut directives,
                "XC.authors".to_string(),
                format!("XC.authors     {}\n", authors),
            );
        }

        let mesh_cutoff = self.parameter("mesh_cutoff");
        if !mesh_cutoff.is_null() {
            emit(
                &mut directives,
                "MeshCutoff".to_string(),
                format!("MeshCutoff     {} Ry\n", format_real(mesh_cutoff.as_double()?, 12)),
            );
        }

        emit(
            &mut directives,
            "WriteForces".to_string(),
            "WriteForces    .true.\n".to_string(),
        );

        for (key, value) in self.parameters().as_map()? {
            if RESERVED_KEYS.contains(key.as_str()) {
                continue;
            }
            emit(&mut directives, fdf_key(key), fdf_directive(key, value));
        }

        let block = self.parameter("fdf");
        if !block.is_null() {
            let map = block.as_map().map_err(|_| {
                self.fail("the 'fdf' parameter must be a mapping of directives to values")
            })?;
            for (key, value) in map {
                emit(&mut directives, fdf_key(key), fdf_directive(key, value));
            }
        }

        for (_, text) in directives {
            out.push_str(&text);
        }
        Ok(out)
    }

    fn copy_pseudopotentials(&self, directory: &Path, symbols: &[String]) -> Result<()> {
        let root = {
            let p = self.parameter("pp_path");
            if p.is_null() {
                environment_value("SIESTA_PP_PATH", "")
            } else {
                p.as_string()?.to_string()
            }
        };

        for symbol in symbols {
            let present = [".psf", ".psml", ".vps"]
                .iter()
                .any(|ext| directory.join(format!("{}{}", symbol, ext)).exists());
            if present {
                continue;
            }
            if root.is_empty() {
                return Err(self.fail(&format!(
                    "no pseudopotential for {}: set the 'pp_path' parameter or the SIESTA_PP_PATH environment variable, or place {}.psf in '{}'",
                    symbol,
                    symbol,
                    directory.display()
                )));
            }

            let mut source: Option<PathBuf> = None;
            let mut tried = String::new();
            for ext in [".psf", ".psml", ".vps"] {
                let candidate = PathBuf::from(&root).join(format!("{}{}", symbol, ext));
                tried.push_str(&format!("\n    {}", candidate.display()));
                if candidate.is_file() {
                    source = Some(candidate);
                    break;
                }
            }
            let Some(src) = source else {
                return Err(self.fail(&format!(
                    "no pseudopotential found for {}; tried:{}",
                    symbol, tried
                )));
            };
            let dest = directory.join(src.file_name().unwrap());
            fs::copy(&src, &dest).map_err(|e| {
                self.fail(&format!(
                    "could not copy '{}' into the run directory: {}",
                    src.display(),
                    e
                ))
            })?;
        }
        Ok(())
    }

    pub fn parse_output_text(text: &str) -> Result<Results> {
        let lines = split_lines(text);
        let mut results = Results::default();
        let mut extra = Value::empty_map();

        let last_value_where = |pred: &dyn Fn(&str) -> bool| -> Option<f64> {
            for line in lines.iter().rev() {
                let lowered = lowercase(trim(line));
                if pred(&lowered) {
                    let values = scan_numbers(line);
                    if let Some(&v) = values.last() {
                        return Some(v);
                    }
                }
            }
            None
        };
        let is_siesta_line = |lowered: &str, key: &str| {
            lowered.starts_with("siesta:") && lowered.contains(key)
        };

        results.energy = last_value_where(&|l| is_siesta_line(l, "etot"));
        if results.energy.is_none() {
            results.energy = last_value_where(&|l| is_siesta_line(l, "total ="));
        }
        if results.energy.is_none() {
            results.energy = last_value_where(&|l| is_siesta_line(l, "e_ks(ev)"));
        }

        results.free_energy =
            last_value_where(&|l| is_siesta_line(l, "freeeng") || is_siesta_line(l, "free ="));
        if results.free_energy.is_none() {
            results.free_energy = results.energy;
        }
        if results.energy.is_none() {
            results.energy = results.free_energy;
        }

        if let Some(force_header) = find_last_line(&lines, "Atomic forces") {
            for line in &lines[force_header + 1..] {
                let values = scan_numbers(line);
                if values.len() < 4 {
                    break;
                }
                let n = values.len();
                results.forces.push(values[n - 3]);
                results.forces.push(values[n - 2]);
                results.forces.push(values[n - 1]);
            }
        }

        if let Some(stress_header) = find_last_line(&lines, "Stress tensor") {
            if stress_header + 3 < lines.len() {
                let mut tensor = Mat3::default();
                let mut complete = true;
                for row in 0..3 {
                    let values = scan_numbers(&lines[stress_header + 1 + row]);
                    if values.len() < 3 {
                        complete = false;
                        break;
                    }
                    let n = values.len();
                    for col in 0..3 {
                        tensor[(row, col)] = values[n - 3 + col];
                    }
                }
                if complete {
                    results.stress = Some(matrix_to_voigt(&tensor));
                }
            }
        }

        if let Some(fermi) = find_last_line(&lines, "Fermi =") {
            let values = scan_numbers(&lines[fermi]);
            if let Some(&v) = values.last() {
                extra.insert("fermi_energy".to_string(), Value::Float(v))?;
            }
        }
        extra.insert(
            "job_completed".to_string(),
            Value::Bool(find_last_line(&lines, "Job completed").is_some()),
        )?;
        results.extra = extra;
        Ok(results)
    }

    pub fn parse_force_stress(text: &str, results: &mut Results) {
        let lines = split_lines(text);
        if lines.len() < 5 {
            return;
        }

        let stress_scale = units::Rydberg / (units::Bohr * units::Bohr * units::Bohr);
        let mut tensor = Mat3::default();
        for row in 0..3 {
            let values = scan_numbers(&lines[1 + row]);
            if values.len() < 3 {
                return;
            }
            for col in 0..3 {
                tensor[(row, col)] = values[col] * stress_scale;
            }
        }
        results.stress = Some(matrix_to_voigt(&tensor));

        let count_values = scan_numbers(&lines[4]);
        if count_values.is_empty() {
            return;
        }
        let natoms = count_values[0] as usize;

        let force_scale = units::Rydberg / units::Bohr;
        let mut forces = Vec::with_capacity(3 * natoms);
        for line in &lines[5..] {
            if forces.len() >= 3 * natoms {
                break;
            }
            let values = scan_numbers(line);
            if values.len() < 5 {
                continue;
            }
            forces.push(values[2] * force_scale);
            forces.push(values[3] * force_scale);
            forces.push(values[4] * force_scale);
        }
        if forces.len() == 3 * natoms {
            results.forces = forces;
        }
    }
}

impl Calculator for SiestaCalculator {
    fn name(&self) -> &str {
        "siesta"
    }

    fn implemented_properties(&self) -> Vec<Property> {
        vec![
            Property::Energy,
            Property::FreeEnergy,
            Property::Forces,
            Property::Stress,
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

impl FileIOBackend for SiestaCalculator {
    fn default_command(&self) -> &str {
        "siesta < siesta.fdf > siesta.out"
    }

    fn command(&self) -> String {
        let configured = self
            .parameter("command")
            .value_or_str("")
            .unwrap_or_default();
        if !configured.is_empty() {
            return configured;
        }
        let lbl = self.label();
        let default = format!("siesta < {}.fdf > {}.out", lbl, lbl);
        first_environment_value(&self.command_environment_names(), &default)
    }

    fn command_environment_names(&self) -> Vec<String> {
        vec![
            "FASTATOMS_SIESTA_COMMAND".to_string(),
            "ASE_SIESTA_COMMAND".to_string(),
            "SIESTA_COMMAND".to_string(),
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
        _properties: &[Property],
    ) -> Result<()> {
        let mut species = Vec::new();
        for i in 0..atoms.size() {
            let symbol = atoms.symbol(i)?;
            if !species.contains(&symbol) {
                species.push(symbol);
            }
        }
        write_text_file(
            &directory.join(format!("{}.fdf", self.label())),
            &self.fdf_string(atoms)?,
        )?;
        self.copy_pseudopotentials(directory, &species)
    }

    fn parse_output(&mut self, directory: &Path) -> Result<()> {
        let lbl = self.label();
        let output = directory.join(format!("{}.out", lbl));
        if !output.is_file() {
            return Err(FastAtomsError::calculator(format!(
                "{}: no '{}.out' in '{}'; check that the run command redirects SIESTA's output there",
                self.name(),
                lbl,
                abs_path_string(directory)
            )));
        }

        let mut parsed = Self::parse_output_text(&read_text_file(&output)?)?;
        let force_stress = directory.join(format!("{}.FORCE_STRESS", lbl));
        if force_stress.is_file() {
            Self::parse_force_stress(&read_text_file(&force_stress)?, &mut parsed);
        }
        if parsed.energy.is_none() {
            return Err(self.fail(&format!(
                "no total energy in '{}'; the run probably failed",
                abs_path_string(&output)
            )));
        }
        self.state.results = parsed;
        Ok(())
    }
}
