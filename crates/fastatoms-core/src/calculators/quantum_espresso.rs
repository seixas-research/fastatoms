use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use once_cell::sync::Lazy;

use crate::calculators::calculator::{Calculator, CalculatorState};
use crate::calculators::file_io_calculator::{abs_path_string, FileIOBackend};
use crate::calculators::results::{matrix_to_voigt, Property, Results};
use crate::core::atoms::Atoms;
use crate::core::elements::{atomic_mass, number_from_symbol};
use crate::core::units;
use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::util::process::{environment_value, ProcessResult};
use crate::util::text::{
    find_last_line, format_real, lowercase, read_text_file, scan_numbers, split_lines, tail, trim,
    uppercase, write_text_file,
};

static RESERVED_KEYS: Lazy<HashSet<&'static str>> = Lazy::new(|| {
    [
        "directory",
        "command",
        "log_file",
        "timeout",
        "environment",
        "pseudopotentials",
        "pseudo_dir",
        "kpts",
        "kpts_shift",
        "input_file",
        "output_file",
        "crystal_coordinates",
        "control",
        "system",
        "electrons",
        "ions",
        "cell",
    ]
    .into_iter()
    .collect()
});

static KEYWORD_NAMELISTS: Lazy<HashMap<&'static str, &'static str>> = Lazy::new(|| {
    let mut map = HashMap::new();
    let groups: &[(&str, &[&str])] = &[
        (
            "control",
            &[
                "calculation",
                "title",
                "verbosity",
                "restart_mode",
                "wf_collect",
                "nstep",
                "iprint",
                "tstress",
                "tprnfor",
                "dt",
                "outdir",
                "wfcdir",
                "prefix",
                "lkpoint_dir",
                "max_seconds",
                "etot_conv_thr",
                "forc_conv_thr",
                "disk_io",
                "pseudo_dir",
                "tefield",
                "dipfield",
                "lelfield",
                "nberrycyc",
                "lorbm",
                "lberry",
                "gdir",
                "nppstr",
            ],
        ),
        (
            "system",
            &[
                "ibrav",
                "nat",
                "ntyp",
                "nbnd",
                "tot_charge",
                "tot_magnetization",
                "starting_magnetization",
                "ecutwfc",
                "ecutrho",
                "ecutfock",
                "nosym",
                "noinv",
                "no_t_rev",
                "force_symmorphic",
                "occupations",
                "degauss",
                "smearing",
                "nspin",
                "noncolin",
                "input_dft",
                "exx_fraction",
                "screening_parameter",
                "exxdiv_treatment",
                "nqx1",
                "nqx2",
                "nqx3",
                "lda_plus_u",
                "lda_plus_u_kind",
                "u_projection_type",
                "edir",
                "emaxpos",
                "eopreg",
                "eamp",
                "lspinorb",
                "assume_isolated",
                "esm_bc",
                "vdw_corr",
                "london",
                "london_s6",
                "london_rcut",
                "xdm",
                "space_group",
            ],
        ),
        (
            "electrons",
            &[
                "electron_maxstep",
                "scf_must_converge",
                "conv_thr",
                "adaptive_thr",
                "conv_thr_init",
                "conv_thr_multi",
                "mixing_mode",
                "mixing_beta",
                "mixing_ndim",
                "mixing_fixed_ns",
                "diagonalization",
                "diago_thr_init",
                "diago_cg_maxiter",
                "diago_david_ndim",
                "diago_full_acc",
                "startingpot",
                "startingwfc",
                "tqr",
            ],
        ),
        (
            "ions",
            &[
                "ion_dynamics",
                "ion_positions",
                "pot_extrapolation",
                "wfc_extrapolation",
                "remove_rigid_rot",
                "ion_temperature",
                "tempw",
                "tolp",
                "delta_t",
                "nraise",
                "refold_pos",
                "upscale",
                "bfgs_ndim",
                "trust_radius_max",
                "trust_radius_min",
                "trust_radius_ini",
                "w_1",
                "w_2",
            ],
        ),
        (
            "cell",
            &[
                "cell_dynamics",
                "press",
                "wmass",
                "cell_factor",
                "press_conv_thr",
                "cell_dofree",
            ],
        ),
    ];
    for &(namelist, keys) in groups {
        for &key in keys {
            map.insert(key, namelist);
        }
    }
    map
});

fn namelist_value(value: &Value) -> String {
    match value {
        Value::Bool(b) => if *b { ".true." } else { ".false." }.to_string(),
        Value::Int(i) => i.to_string(),
        Value::Float(f) => format_real(*f, 12),
        Value::String(s) => format!("'{}'", s),
        _ => value.to_string(),
    }
}

fn format_coordinate(v: f64) -> String {
    format!("{:18.10}", v)
}

type Namelists = BTreeMap<&'static str, Vec<(String, Value)>>;

fn set_key(namelists: &mut Namelists, group: &'static str, key: String, value: Value) {
    let entries = namelists.entry(group).or_default();
    if let Some(pair) = entries.iter_mut().find(|(k, _)| k == &key) {
        pair.1 = value;
    } else {
        entries.push((key, value));
    }
}

#[derive(Clone, Debug)]
pub struct QuantumEspressoCalculator {
    state: CalculatorState,
    last_process: ProcessResult,
}

impl Default for QuantumEspressoCalculator {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl QuantumEspressoCalculator {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            state: CalculatorState::new(parameters)?,
            last_process: ProcessResult::default(),
        })
    }

    pub fn namelist_for(keyword: &str) -> &'static str {
        KEYWORD_NAMELISTS
            .get(lowercase(keyword).as_str())
            .copied()
            .unwrap_or("system")
    }

    fn input_file_name(&self) -> String {
        self.parameter("input_file")
            .value_or_str("pw.in")
            .unwrap_or_else(|_| "pw.in".to_string())
    }

    fn output_file_name(&self) -> String {
        self.parameter("output_file")
            .value_or_str("pw.out")
            .unwrap_or_else(|_| "pw.out".to_string())
    }

    pub fn input_string(&self, atoms: &Atoms, properties: &[Property]) -> Result<String> {
        if !atoms.cell().is_invertible() {
            return Err(self.fail(
                "pw.x needs a full 3x3 cell; give the structure a cell before running",
            ));
        }

        let mut species: Vec<String> = Vec::new();
        for i in 0..atoms.size() {
            let symbol = atoms.symbol(i)?;
            if !species.contains(&symbol) {
                species.push(symbol);
            }
        }

        let pseudos = self.parameter("pseudopotentials");
        if pseudos.is_null() {
            return Err(self.fail(
                "no pseudopotentials given; set the 'pseudopotentials' parameter, e.g. {Si: Si.pbe-n-kjpaw_psl.1.0.0.UPF}",
            ));
        }
        if !pseudos.is_map() {
            return Err(self.fail(
                "the 'pseudopotentials' parameter must be a mapping of element to UPF file name",
            ));
        }
        for symbol in &species {
            if pseudos.find(symbol).is_none() {
                return Err(self.fail(&format!(
                    "no pseudopotential given for {}; add it to the 'pseudopotentials' mapping",
                    symbol
                )));
            }
        }

        let mut namelists = Namelists::new();
        set_key(
            &mut namelists,
            "control",
            "calculation".to_string(),
            Value::String("scf".to_string()),
        );
        set_key(
            &mut namelists,
            "control",
            "outdir".to_string(),
            Value::String("./out".to_string()),
        );
        set_key(
            &mut namelists,
            "control",
            "prefix".to_string(),
            Value::String("pwscf".to_string()),
        );

        let pseudo_dir = {
            let p = self.parameter("pseudo_dir");
            if p.is_null() {
                environment_value("ESPRESSO_PSEUDO", "")
            } else {
                p.as_string()?.to_string()
            }
        };
        if !pseudo_dir.is_empty() {
            set_key(
                &mut namelists,
                "control",
                "pseudo_dir".to_string(),
                Value::String(pseudo_dir),
            );
        }

        let wants = |prop: Property| properties.contains(&prop);
        set_key(
            &mut namelists,
            "control",
            "tprnfor".to_string(),
            Value::Bool(wants(Property::Forces)),
        );
        set_key(
            &mut namelists,
            "control",
            "tstress".to_string(),
            Value::Bool(wants(Property::Stress)),
        );

        set_key(&mut namelists, "system", "ibrav".to_string(), Value::Int(0));
        set_key(
            &mut namelists,
            "system",
            "nat".to_string(),
            Value::Int(atoms.size() as i64),
        );
        set_key(
            &mut namelists,
            "system",
            "ntyp".to_string(),
            Value::Int(species.len() as i64),
        );

        for (key, value) in self.parameters().as_map()? {
            if RESERVED_KEYS.contains(key.as_str()) {
                continue;
            }
            set_key(
                &mut namelists,
                Self::namelist_for(key),
                lowercase(key),
                value.clone(),
            );
        }

        for group in ["control", "system", "electrons", "ions", "cell"] {
            let block = self.parameter(group);
            if block.is_null() {
                continue;
            }
            let map = block
                .as_map()
                .map_err(|_| self.fail(&format!("the '{}' parameter must be a mapping", group)))?;
            for (key, value) in map {
                set_key(&mut namelists, group, lowercase(key), value.clone());
            }
        }

        let mut out = String::new();
        for group in ["control", "system", "electrons", "ions", "cell"] {
            let entries = namelists.get(group);
            if entries.is_none_or(|e| e.is_empty()) {
                if group == "electrons" {
                    out.push_str("&ELECTRONS\n/\n");
                }
                continue;
            }
            out.push_str(&format!("&{}\n", uppercase(group)));
            for (key, value) in entries.unwrap() {
                out.push_str(&format!("   {:<20} = {}\n", key, namelist_value(value)));
            }
            out.push_str("/\n");
        }

        out.push_str("\nATOMIC_SPECIES\n");
        for symbol in &species {
            let mass = atomic_mass(number_from_symbol(symbol)?)?;
            let upf = pseudos.at_key(symbol)?.as_string()?;
            out.push_str(&format!(
                " {:<4} {} {}\n",
                symbol,
                format_real(mass, 8),
                upf
            ));
        }

        out.push_str("\nCELL_PARAMETERS angstrom\n");
        for row in 0..3 {
            let v = atoms.cell().matrix().row(row);
            out.push_str(&format!(
                " {}{}{}\n",
                format_coordinate(v.x),
                format_coordinate(v.y),
                format_coordinate(v.z)
            ));
        }

        let crystal = self.parameter("crystal_coordinates").value_or_bool(true)?;
        out.push_str(&format!(
            "\nATOMIC_POSITIONS {}\n",
            if crystal { "crystal" } else { "angstrom" }
        ));
        let coords = if crystal {
            atoms.scaled_positions(false)?
        } else {
            atoms.positions().to_vec()
        };
        for i in 0..atoms.size() {
            out.push_str(&format!(
                " {:<4} {}{}{}\n",
                atoms.symbol(i)?,
                format_coordinate(coords[3 * i]),
                format_coordinate(coords[3 * i + 1]),
                format_coordinate(coords[3 * i + 2])
            ));
        }

        let kpts = self.parameter("kpts");
        if kpts.is_null()
            || kpts
                .as_string()
                .map(|s| lowercase(s) == "gamma")
                .unwrap_or(false)
        {
            out.push_str("\nK_POINTS gamma\n");
        } else {
            let mut grid = [1i64, 1, 1];
            if kpts.is_number() {
                let n = kpts.as_int()?;
                grid = [n, n, n];
            } else if kpts.is_list() && kpts.size() == 3 {
                for k in 0..3 {
                    grid[k] = kpts.at(k)?.as_int()?;
                }
            } else {
                return Err(self.fail(
                    "'kpts' must be 'gamma', a single integer, or a list of three integers",
                ));
            }
            let mut shift = [0i64, 0, 0];
            let shift_val = self.parameter("kpts_shift");
            if !shift_val.is_null() {
                if !shift_val.is_list() || shift_val.size() != 3 {
                    return Err(self.fail("'kpts_shift' must be a list of three values"));
                }
                for k in 0..3 {
                    shift[k] = if shift_val.at(k)?.as_int()? != 0 {
                        1
                    } else {
                        0
                    };
                }
            }
            out.push_str(&format!(
                "\nK_POINTS automatic\n {} {} {} {} {} {}\n",
                grid[0], grid[1], grid[2], shift[0], shift[1], shift[2]
            ));
        }

        Ok(out)
    }

    pub fn parse_output_text(text: &str) -> Result<Results> {
        let lines = split_lines(text);
        let mut results = Results::default();
        let mut extra = Value::empty_map();

        for raw in lines.iter().rev() {
            let line = trim(raw);
            if line.starts_with('!') && line.contains("total energy") {
                let values = scan_numbers(line);
                if let Some(&v) = values.last() {
                    let e = v * units::Rydberg;
                    results.free_energy = Some(e);
                    results.energy = Some(e);
                }
                break;
            }
        }

        if let Some(smearing) = find_last_line(&lines, "smearing contrib. (-TS)") {
            let values = scan_numbers(&lines[smearing]);
            if let Some(&v) = values.last() {
                extra.insert(
                    "smearing_contribution".to_string(),
                    Value::Float(v * units::Rydberg),
                )?;
            }
        }
        if let Some(internal) = find_last_line(&lines, "internal energy E=F+TS") {
            let values = scan_numbers(&lines[internal]);
            if let Some(&v) = values.last() {
                extra.insert(
                    "internal_energy".to_string(),
                    Value::Float(v * units::Rydberg),
                )?;
            }
        }

        if let Some(force_header) = find_last_line(&lines, "Forces acting on atoms") {
            let scale = units::Rydberg / units::Bohr;
            for line in &lines[force_header + 1..] {
                if !line.contains("force =") {
                    if !results.forces.is_empty() {
                        break;
                    }
                    continue;
                }
                if !line.contains("atom") {
                    continue;
                }
                let values = scan_numbers(line);
                if values.len() < 5 {
                    continue;
                }
                let n = values.len();
                results.forces.push(values[n - 3] * scale);
                results.forces.push(values[n - 2] * scale);
                results.forces.push(values[n - 1] * scale);
            }
        }

        if let Some(stress_header) = find_last_line(&lines, "total   stress") {
            if stress_header + 3 < lines.len() {
                let mut tensor = Mat3::default();
                let mut complete = true;
                for row in 0..3 {
                    let values = scan_numbers(&lines[stress_header + 1 + row]);
                    if values.len() < 3 {
                        complete = false;
                        break;
                    }
                    for col in 0..3 {
                        tensor[(row, col)] = values[col];
                    }
                }
                if complete {
                    let scale = -units::Rydberg / (units::Bohr * units::Bohr * units::Bohr);
                    for v in &mut tensor.m {
                        *v *= scale;
                    }
                    results.stress = Some(matrix_to_voigt(&tensor));
                }
            }
        }

        if let Some(fermi) = find_last_line(&lines, "the Fermi energy is") {
            let values = scan_numbers(&lines[fermi]);
            if let Some(&v) = values.last() {
                extra.insert("fermi_energy".to_string(), Value::Float(v))?;
            }
        }
        if let Some(magnetization) = find_last_line(&lines, "total magnetization") {
            let values = scan_numbers(&lines[magnetization]);
            if let Some(&v) = values.last() {
                results.magmom = Some(v);
            }
        }
        let converged = find_last_line(&lines, "convergence has been achieved");
        extra.insert("converged".to_string(), Value::Bool(converged.is_some()))?;
        if let Some(idx) = converged {
            let values = scan_numbers(&lines[idx]);
            if let Some(&v) = values.first() {
                extra.insert("scf_iterations".to_string(), Value::Int(v as i64))?;
            }
        }
        extra.insert(
            "job_done".to_string(),
            Value::Bool(find_last_line(&lines, "JOB DONE").is_some()),
        )?;
        results.extra = extra;
        Ok(results)
    }
}

impl Calculator for QuantumEspressoCalculator {
    fn name(&self) -> &str {
        "espresso"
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

impl FileIOBackend for QuantumEspressoCalculator {
    fn default_command(&self) -> &str {
        "pw.x -in pw.in > pw.out"
    }

    fn command(&self) -> String {
        let configured = self
            .parameter("command")
            .value_or_str("")
            .unwrap_or_default();
        if !configured.is_empty() {
            return configured;
        }
        let default = format!("pw.x -in {} > {}", self.input_file_name(), self.output_file_name());
        crate::util::process::first_environment_value(&self.command_environment_names(), &default)
    }

    fn command_environment_names(&self) -> Vec<String> {
        vec![
            "FASTATOMS_ESPRESSO_COMMAND".to_string(),
            "ASE_ESPRESSO_COMMAND".to_string(),
            "ESPRESSO_COMMAND".to_string(),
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
        write_text_file(
            &directory.join(self.input_file_name()),
            &self.input_string(atoms, properties)?,
        )
    }

    fn parse_output(&mut self, directory: &Path) -> Result<()> {
        let out_name = self.output_file_name();
        let output = directory.join(&out_name);
        if !output.is_file() {
            return Err(FastAtomsError::calculator(format!(
                "{}: no '{}' in '{}'; check that the run command redirects pw.x output there",
                self.name(),
                out_name,
                abs_path_string(directory)
            )));
        }

        let text = read_text_file(&output)?;
        let parsed = Self::parse_output_text(&text)?;
        if parsed.energy.is_none() {
            let mut msg = format!(
                "no total energy in '{}'",
                abs_path_string(&output)
            );
            let lines = split_lines(&text);
            if find_last_line(&lines, "%%%%%%%%%%%%").is_some() {
                msg.push_str("\n--- pw.x reported ---\n");
                msg.push_str(&tail(&text, 15));
            }
            return Err(self.fail(&msg));
        }
        self.state.results = parsed;
        Ok(())
    }
}
