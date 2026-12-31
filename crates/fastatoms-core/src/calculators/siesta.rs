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
        "execution",
        "use_cache",
        "job_name",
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

        if atoms.has_magmoms() {
            match atoms.magmoms() {
                crate::core::atoms::MagneticMoments::Collinear(m) => {
                    out.push_str("Spin            polarized\n");
                    out.push_str("%block DM.InitSpin\n");
                    for (i, &val) in m.iter().enumerate() {
                        if val.abs() > 1e-8 {
                            out.push_str(&format!("   {}  {:+.6}\n", i + 1, val));
                        }
                    }
                    out.push_str("%endblock DM.InitSpin\n\n");
                }
                crate::core::atoms::MagneticMoments::NonCollinear(vecs) => {
                    out.push_str("Spin            non-collinear\n");
                    out.push_str("%block DM.InitSpin\n");
                    for (i, &v) in vecs.iter().enumerate() {
                        let mag = v.norm();
                        if mag > 1e-8 {
                            let theta = (v.z / mag).clamp(-1.0, 1.0).acos().to_degrees();
                            let phi = v.y.atan2(v.x).to_degrees();
                            out.push_str(&format!(
                                "   {}  {:.6}  {:.4}  {:.4}\n",
                                i + 1, mag, theta, phi
                            ));
                        }
                    }
                    out.push_str("%endblock DM.InitSpin\n\n");
                }
                crate::core::atoms::MagneticMoments::None => {}
            }
        }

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

    /// Parse a SIESTA `.XV` file (lattice vectors, positions, and velocities
    /// in Bohr and Bohr/fs) into an [`Atoms`] structure in Å and Å/fs.
    pub fn parse_xv_text(text: &str) -> Result<Atoms> {
        let lines = split_lines(text);
        if lines.len() < 5 {
            return Err(FastAtomsError::calculator(
                "siesta: .XV file has fewer than 5 lines",
            ));
        }

        let mut cell_mat = Mat3::default();
        for row in 0..3 {
            let values = scan_numbers(&lines[row]);
            if values.len() < 3 {
                return Err(FastAtomsError::calculator(format!(
                    "siesta: .XV lattice line {} has fewer than 3 numbers",
                    row + 1
                )));
            }
            for col in 0..3 {
                cell_mat[(row, col)] = values[col] * units::Bohr;
            }
        }

        let count_vals = scan_numbers(&lines[3]);
        if count_vals.is_empty() {
            return Err(FastAtomsError::calculator(
                "siesta: .XV missing atom count on line 4",
            ));
        }
        let natoms = count_vals[0] as usize;
        let mut numbers = Vec::with_capacity(natoms);
        let mut positions = Vec::with_capacity(3 * natoms);
        let mut velocities = Vec::with_capacity(3 * natoms);
        let mut has_vel = false;

        for line in &lines[4..] {
            if numbers.len() >= natoms {
                break;
            }
            let values = scan_numbers(line);
            if values.len() < 5 {
                continue;
            }
            let z = values[1].round() as i32;
            numbers.push(z);
            positions.push(values[2] * units::Bohr);
            positions.push(values[3] * units::Bohr);
            positions.push(values[4] * units::Bohr);
            if values.len() >= 8 {
                let vx = values[5] * units::Bohr / units::fs;
                let vy = values[6] * units::Bohr / units::fs;
                let vz = values[7] * units::Bohr / units::fs;
                if vx != 0.0 || vy != 0.0 || vz != 0.0 {
                    has_vel = true;
                }
                velocities.push(vx);
                velocities.push(vy);
                velocities.push(vz);
            } else {
                velocities.extend_from_slice(&[0.0, 0.0, 0.0]);
            }
        }

        if numbers.len() != natoms {
            return Err(FastAtomsError::calculator(format!(
                "siesta: .XV declared {} atoms but found {}",
                natoms,
                numbers.len()
            )));
        }

        let mut cell = crate::core::cell::Cell::default();
        cell.set_matrix(cell_mat);
        cell.set_pbc([true, true, true]);
        let mut atoms = Atoms::new(numbers, positions, cell)?;
        if has_vel {
            atoms.set_velocities(&velocities)?;
        }
        Ok(atoms)
    }

    /// Serialize an [`Atoms`] structure to SIESTA `.XV` format (Bohr / Bohr/fs).
    pub fn xv_string(atoms: &Atoms) -> Result<String> {
        let m = atoms.cell().matrix();
        let mut out = String::new();
        for row in 0..3 {
            let v = m.row(row);
            out.push_str(&format!(
                "  {:18.9} {:18.9} {:18.9}   0.000000000   0.000000000   0.000000000\n",
                v.x / units::Bohr,
                v.y / units::Bohr,
                v.z / units::Bohr
            ));
        }
        out.push_str(&format!("{:12}\n", atoms.size()));

        let mut species: Vec<i32> = Vec::new();
        for &z in atoms.numbers() {
            if !species.contains(&z) {
                species.push(z);
            }
        }
        let velocities = atoms.velocities();
        let vel_scale = units::fs / units::Bohr;
        for i in 0..atoms.size() {
            let z = atoms.number(i);
            let idx = species.iter().position(|&s| s == z).unwrap_or(0) + 1;
            let p = atoms.position(i);
            out.push_str(&format!(
                "{:4} {:4} {:18.9} {:18.9} {:18.9} {:18.9} {:18.9} {:18.9}\n",
                idx,
                z,
                p.x / units::Bohr,
                p.y / units::Bohr,
                p.z / units::Bohr,
                velocities[3 * i] * vel_scale,
                velocities[3 * i + 1] * vel_scale,
                velocities[3 * i + 2] * vel_scale
            ));
        }
        Ok(out)
    }

    /// Parse a SIESTA `.FA` forces file (atom count, then `idx fx fy fz` in eV/Å).
    pub fn parse_fa_text(text: &str) -> Result<Vec<f64>> {
        let lines = split_lines(text);
        if lines.is_empty() {
            return Err(FastAtomsError::calculator("siesta: empty .FA file"));
        }
        let header = scan_numbers(&lines[0]);
        if header.is_empty() {
            return Err(FastAtomsError::calculator(
                "siesta: .FA missing atom count on first line",
            ));
        }
        let natoms = header[0] as usize;
        let mut forces = Vec::with_capacity(3 * natoms);
        for line in &lines[1..] {
            if forces.len() >= 3 * natoms {
                break;
            }
            let values = scan_numbers(line);
            if values.len() < 4 {
                continue;
            }
            forces.push(values[1]);
            forces.push(values[2]);
            forces.push(values[3]);
        }
        if forces.len() != 3 * natoms {
            return Err(FastAtomsError::calculator(format!(
                "siesta: .FA declared {} atoms but found {} force rows",
                natoms,
                forces.len() / 3
            )));
        }
        Ok(forces)
    }

    /// Parse a SIESTA `.EIG` eigenvalue file returning `(fermi_ev, n_bands, n_spin, n_kpts, band_gap_ev)`.
    pub fn parse_eig_text(text: &str) -> Result<(f64, usize, usize, usize, Option<f64>)> {
        let lines = split_lines(text);
        if lines.len() < 2 {
            return Err(FastAtomsError::calculator("siesta: .EIG file too short"));
        }
        let fermi_vals = scan_numbers(&lines[0]);
        if fermi_vals.is_empty() {
            return Err(FastAtomsError::calculator(
                "siesta: .EIG missing Fermi energy on line 1",
            ));
        }
        let fermi = fermi_vals[0];
        let meta = scan_numbers(&lines[1]);
        if meta.len() < 3 {
            return Err(FastAtomsError::calculator(
                "siesta: .EIG missing (nbands, nspin, nkpts) on line 2",
            ));
        }
        let nbands = meta[0] as usize;
        let nspin = meta[1] as usize;
        let nkpts = meta[2] as usize;

        let mut vbm: Option<f64> = None;
        let mut cbm: Option<f64> = None;
        for line in &lines[2..] {
            let values = scan_numbers(line);
            if values.is_empty() {
                continue;
            }
            // Subsequent continuation lines contain only eigenvalues; the first
            // line of each k-point block starts with the integer k-point index.
            let start_idx = if values.len() > 1
                && values[0].fract() == 0.0
                && values[0] >= 1.0
                && values[0] <= nkpts as f64
                && trim(line).starts_with(|c: char| c.is_ascii_digit())
            {
                1
            } else {
                0
            };
            for &e in &values[start_idx..] {
                if e <= fermi {
                    vbm = Some(vbm.map_or(e, |cur| cur.max(e)));
                } else {
                    cbm = Some(cbm.map_or(e, |cur| cur.min(e)));
                }
            }
        }
        let gap = match (vbm, cbm) {
            (Some(v), Some(c)) if c > v => Some(c - v),
            _ => None,
        };
        Ok((fermi, nbands, nspin, nkpts, gap))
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

    fn clone_for_directory(
        &self,
        subdir: Option<&Path>,
    ) -> Result<Option<Box<dyn Calculator>>> {
        let mut params = self.parameters().clone();
        if let Some(dir) = subdir {
            params.insert("directory".to_string(), Value::String(dir.display().to_string()))?;
        }
        Ok(Some(Box::new(SiestaCalculator::new(params)?)))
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
        } else {
            let fa_path = directory.join(format!("{}.FA", lbl));
            if fa_path.is_file() {
                if let Ok(forces) = Self::parse_fa_text(&read_text_file(&fa_path)?) {
                    parsed.forces = forces;
                }
            }
        }
        let eig_path = directory.join(format!("{}.EIG", lbl));
        if eig_path.is_file() {
            if let Ok((fermi, nbands, nspin, nkpts, gap)) =
                Self::parse_eig_text(&read_text_file(&eig_path)?)
            {
                let _ = parsed
                    .extra
                    .insert("fermi_energy".to_string(), Value::Float(fermi));
                let _ = parsed
                    .extra
                    .insert("nbands".to_string(), Value::Int(nbands as i64));
                let _ = parsed
                    .extra
                    .insert("nspin".to_string(), Value::Int(nspin as i64));
                let _ = parsed
                    .extra
                    .insert("nkpts".to_string(), Value::Int(nkpts as i64));
                if let Some(g) = gap {
                    let _ = parsed.extra.insert("band_gap".to_string(), Value::Float(g));
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn parses_xv_fa_and_eig_outputs() {
        let xv = "\
  10.0  0.0  0.0  0.0  0.0  0.0
   0.0 10.0  0.0  0.0  0.0  0.0
   0.0  0.0 10.0  0.0  0.0  0.0
   2
   1  14  0.0  0.0  0.0  0.0  0.0  0.0
   1  14  2.5  2.5  2.5  0.1  0.0  0.0
";
        let atoms = SiestaCalculator::parse_xv_text(xv).unwrap();
        assert_eq!(atoms.size(), 2);
        assert_eq!(atoms.number(0), 14);
        assert_abs_diff_eq!(atoms.cell().lengths().x, 10.0 * units::Bohr, epsilon = 1e-10);
        assert_abs_diff_eq!(atoms.position(1).x, 2.5 * units::Bohr, epsilon = 1e-10);
        assert!(atoms.has_momenta());

        let xv_out = SiestaCalculator::xv_string(&atoms).unwrap();
        let xv_back = SiestaCalculator::parse_xv_text(&xv_out).unwrap();
        assert_eq!(xv_back.size(), 2);
        assert_abs_diff_eq!(xv_back.cell().lengths().x, atoms.cell().lengths().x, epsilon = 1e-8);
        assert_abs_diff_eq!(xv_back.position(1).x, atoms.position(1).x, epsilon = 1e-8);

        let fa = "\
  2
  1   0.10  -0.20   0.30
  2  -0.10   0.20  -0.30
";
        let forces = SiestaCalculator::parse_fa_text(fa).unwrap();
        assert_eq!(forces.len(), 6);
        assert_abs_diff_eq!(forces[0], 0.10, epsilon = 1e-12);
        assert_abs_diff_eq!(forces[5], -0.30, epsilon = 1e-12);

        let eig = "\
 -1.500
  4  1  2
  1  -5.0  -2.0   0.5   2.0
  2  -4.8  -1.9   0.6   2.1
";
        let (fermi, nbands, nspin, nkpts, gap) = SiestaCalculator::parse_eig_text(eig).unwrap();
        assert_abs_diff_eq!(fermi, -1.5, epsilon = 1e-12);
        assert_eq!((nbands, nspin, nkpts), (4, 1, 2));
        assert_abs_diff_eq!(gap.unwrap(), 2.4, epsilon = 1e-12);
    }
}
