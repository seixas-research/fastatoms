pub mod batch;
pub mod bias;
pub mod execution;
pub mod mlip;
pub mod quantum_espresso;
pub mod registry;
pub mod siesta;
pub mod vasp;

pub mod results {
    use crate::core::atoms::MagneticMoments;
    use crate::core::vec3::Mat3;
    use crate::error::{FastAtomsError, Result};
    use crate::io::parameters::Value;
    use crate::util::text::lowercase;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Property {
        Energy,
        FreeEnergy,
        Forces,
        Stress,
        Charges,
        Magmom,
    }

    pub fn property_name(property: Property) -> &'static str {
        match property {
            Property::Energy => "energy",
            Property::FreeEnergy => "free_energy",
            Property::Forces => "forces",
            Property::Stress => "stress",
            Property::Charges => "charges",
            Property::Magmom => "magmom",
        }
    }

    pub fn property_from_string(name: &str) -> Result<Property> {
        match lowercase(name).as_str() {
            "energy" => Ok(Property::Energy),
            "free_energy" | "free-energy" => Ok(Property::FreeEnergy),
            "forces" | "force" => Ok(Property::Forces),
            "stress" => Ok(Property::Stress),
            "charges" | "charge" => Ok(Property::Charges),
            "magmom" | "magnetic_moment" => Ok(Property::Magmom),
            _ => Err(FastAtomsError::calculator(format!(
                "unknown property '{}'",
                name
            ))),
        }
    }

    pub fn default_properties() -> Vec<Property> {
        vec![Property::Energy, Property::Forces, Property::Stress]
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Results {
        pub energy: Option<f64>,
        pub free_energy: Option<f64>,
        pub forces: Vec<f64>,
        pub stress: Option<[f64; 6]>,
        pub charges: Vec<f64>,
        pub magmom: Option<f64>,
        pub magmoms: MagneticMoments,
        pub extra: Value,
    }

    impl Results {
        pub fn clear(&mut self) {
            self.energy = None;
            self.free_energy = None;
            self.forces.clear();
            self.stress = None;
            self.charges.clear();
            self.magmom = None;
            self.magmoms = MagneticMoments::None;
            self.extra = Value::Null;
        }

        pub fn has(&self, property: Property) -> bool {
            match property {
                Property::Energy => self.energy.is_some(),
                Property::FreeEnergy => self.free_energy.is_some(),
                Property::Forces => !self.forces.is_empty(),
                Property::Stress => self.stress.is_some(),
                Property::Charges => !self.charges.is_empty(),
                Property::Magmom => self.magmom.is_some() || !self.magmoms.is_none(),
            }
        }
    }

    pub fn voigt_to_matrix(v: &[f64; 6]) -> Mat3 {
        Mat3::new(v[0], v[5], v[4], v[5], v[1], v[3], v[4], v[3], v[2])
    }

    pub fn matrix_to_voigt(m: &Mat3) -> [f64; 6] {
        [
            m[(0, 0)],
            m[(1, 1)],
            m[(2, 2)],
            0.5 * (m[(1, 2)] + m[(2, 1)]),
            0.5 * (m[(0, 2)] + m[(2, 0)]),
            0.5 * (m[(0, 1)] + m[(1, 0)]),
        ]
    }

    pub fn pressure_from_stress(stress: &[f64; 6]) -> f64 {
        -(stress[0] + stress[1] + stress[2]) / 3.0
    }
}

pub mod calculator {
    use crate::calculators::results::{property_name, Property, Results};
    use crate::core::atoms::Atoms;
    use crate::core::constraint::DistanceConstraint;
    use crate::core::vec3::Mat3;
    use crate::error::{FastAtomsError, Result};
    use crate::io::parameters::Value;

    #[derive(Clone, Debug, Default)]
    pub struct SystemState {
        pub valid: bool,
        pub numbers: Vec<i32>,
        pub positions: Vec<f64>,
        pub cell: Mat3,
        pub pbc: [bool; 3],
    }

    impl SystemState {
        pub fn matches(&self, atoms: &Atoms) -> bool {
            self.valid
                && self.numbers == atoms.numbers()
                && self.positions == atoms.positions()
                && self.cell == *atoms.cell().matrix()
                && self.pbc == atoms.pbc()
        }

        pub fn capture(&mut self, atoms: &Atoms) {
            self.valid = true;
            self.numbers = atoms.numbers().to_vec();
            self.positions = atoms.positions().to_vec();
            self.cell = *atoms.cell().matrix();
            self.pbc = atoms.pbc();
        }
    }

    #[derive(Clone, Debug)]
    pub struct CalculatorState {
        pub results: Results,
        pub parameters: Value,
        pub system: SystemState,
        pub call_count: usize,
    }

    impl CalculatorState {
        pub fn new(parameters: Value) -> Result<Self> {
            let params = if parameters.is_null() {
                Value::empty_map()
            } else if parameters.is_map() {
                parameters
            } else {
                return Err(FastAtomsError::calculator(format!(
                    "calculator parameters must be a mapping, got {}",
                    parameters.type_name()
                )));
            };
            Ok(Self {
                results: Results::default(),
                parameters: params,
                system: SystemState::default(),
                call_count: 0,
            })
        }

        pub fn reset(&mut self) {
            self.results.clear();
            self.system = SystemState::default();
        }

        pub fn parameter(&self, key: &str) -> &Value {
            self.parameters.find(key).unwrap_or_else(|| Value::null())
        }
    }

    pub trait Calculator: Send + Sync {
        fn name(&self) -> &str;
        fn implemented_properties(&self) -> Vec<Property>;
        fn state(&self) -> &CalculatorState;
        fn state_mut(&mut self) -> &mut CalculatorState;
        fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()>;

        fn rigid_constraints(&self) -> Option<&[DistanceConstraint]> {
            None
        }

        fn as_any(&self) -> Option<&dyn std::any::Any> {
            None
        }

        fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
            None
        }

        /// Spawn an isolated clone of this calculator (optionally rooted at `subdir`
        /// for file-based DFT codes) to enable lock-free parallel batch evaluation.
        fn clone_for_directory(
            &self,
            _subdir: Option<&std::path::Path>,
        ) -> Result<Option<Box<dyn Calculator>>> {
            Ok(None)
        }

        fn to_string(&self) -> String {
            format!("{}()", self.name())
        }

        fn implements(&self, property: Property) -> bool {
            self.implemented_properties().contains(&property)
        }

        fn results(&self) -> &Results {
            &self.state().results
        }

        fn set_results(&mut self, results: Results) {
            self.state_mut().results = results;
        }

        fn call_count(&self) -> usize {
            self.state().call_count
        }

        fn parameters(&self) -> &Value {
            &self.state().parameters
        }

        fn set_parameters(&mut self, parameters: Value) -> Result<()> {
            let params = if parameters.is_null() {
                Value::empty_map()
            } else if parameters.is_map() {
                parameters
            } else {
                return Err(FastAtomsError::calculator(format!(
                    "calculator parameters must be a mapping, got {}",
                    parameters.type_name()
                )));
            };
            let st = self.state_mut();
            st.parameters = params;
            st.reset();
            Ok(())
        }

        fn set_parameter(&mut self, key: String, value: Value) -> Result<()> {
            let st = self.state_mut();
            st.parameters.insert(key, value)?;
            st.reset();
            Ok(())
        }

        fn reset(&mut self) {
            self.state_mut().reset();
        }

        fn parameter<'a>(&'a self, key: &str) -> &'a Value {
            self.state().parameter(key)
        }

        fn fail(&self, message: &str) -> FastAtomsError {
            FastAtomsError::calculator(format!("{}: {}", self.name(), message))
        }

        fn needs_calculation(&self, atoms: &Atoms, properties: &[Property]) -> bool {
            let st = self.state();
            if !st.system.matches(atoms) {
                return true;
            }
            properties.iter().any(|&p| !st.results.has(p))
        }

        fn calculate(&mut self, atoms: &mut Atoms, properties: &[Property]) -> Result<()> {
            for &property in properties {
                if !self.implements(property) {
                    return Err(FastAtomsError::property_not_implemented(format!(
                        "{}: does not implement the property '{}'",
                        self.name(),
                        property_name(property)
                    )));
                }
            }
            if !self.needs_calculation(atoms, properties) {
                return Ok(());
            }

            if !self.state().system.matches(atoms) {
                self.state_mut().results.clear();
            }

            self.compute(atoms, properties)?;
            {
                let st = self.state_mut();
                st.call_count += 1;
                st.system.capture(atoms);
            }
            store_on_atoms(atoms, &self.state().results);

            for &property in properties {
                if !self.state().results.has(property) {
                    let listing: Vec<&str> = self
                        .implemented_properties()
                        .into_iter()
                        .map(property_name)
                        .collect();
                    let offered = if listing.is_empty() {
                        "nothing".to_string()
                    } else {
                        listing.join(", ")
                    };
                    return Err(FastAtomsError::property_not_implemented(format!(
                        "{}: no '{}'; this calculator produces {}",
                        self.name(),
                        property_name(property),
                        offered
                    )));
                }
            }
            Ok(())
        }

        fn get_potential_energy(
            &mut self,
            atoms: &mut Atoms,
            force_consistent: bool,
        ) -> Result<f64> {
            let wanted = if force_consistent {
                Property::FreeEnergy
            } else {
                Property::Energy
            };
            self.calculate(atoms, &[wanted])?;
            let res = &self.state().results;
            Ok(if force_consistent {
                res.free_energy.unwrap()
            } else {
                res.energy.unwrap()
            })
        }

        fn get_forces(&mut self, atoms: &mut Atoms) -> Result<Vec<f64>> {
            self.calculate(atoms, &[Property::Forces])?;
            Ok(self.state().results.forces.clone())
        }

        fn get_stress(&mut self, atoms: &mut Atoms) -> Result<[f64; 6]> {
            self.calculate(atoms, &[Property::Stress])?;
            Ok(self.state().results.stress.unwrap())
        }

        fn get_charges(&mut self, atoms: &mut Atoms) -> Result<Vec<f64>> {
            self.calculate(atoms, &[Property::Charges])?;
            Ok(self.state().results.charges.clone())
        }

        fn get_magnetic_moment(&mut self, atoms: &mut Atoms) -> Result<f64> {
            self.calculate(atoms, &[Property::Magmom])?;
            Ok(self.state().results.magmom.unwrap())
        }
    }

    fn store_on_atoms(atoms: &mut Atoms, results: &Results) {
        if results.forces.len() == 3 * atoms.size() {
            let _ = atoms.set_array("forces", results.forces.clone(), 3);
        }
        if results.charges.len() == atoms.size() {
            let _ = atoms.set_charges(&results.charges);
        }
    }
}

pub mod single_point {
    use std::sync::{Arc, Mutex};

    use crate::calculators::calculator::{Calculator, CalculatorState};
    use crate::calculators::results::{matrix_to_voigt, property_name, Property, Results};
    use crate::core::atoms::Atoms;
    use crate::core::vec3::Mat3;
    use crate::error::{FastAtomsError, Result};
    use crate::io::parameters::Value;

    fn differs(atoms: &Atoms, positions: &[f64], cell: &Mat3, numbers: &[i32]) -> bool {
        atoms.size() * 3 != positions.len()
            || atoms.numbers() != numbers
            || atoms.positions() != positions
            || *atoms.cell().matrix() != *cell
    }

    #[derive(Clone, Debug)]
    pub struct SinglePointCalculator {
        state: CalculatorState,
        stored: Results,
        reference_positions: Vec<f64>,
        reference_cell: Mat3,
        reference_numbers: Vec<i32>,
    }

    impl SinglePointCalculator {
        pub fn new(atoms: &Atoms, results: Results) -> Self {
            Self {
                state: CalculatorState::new(Value::empty_map()).expect("empty map is valid"),
                stored: results,
                reference_positions: atoms.positions().to_vec(),
                reference_cell: *atoms.cell().matrix(),
                reference_numbers: atoms.numbers().to_vec(),
            }
        }

        pub fn stored(&self) -> &Results {
            &self.stored
        }
    }

    impl Calculator for SinglePointCalculator {
        fn name(&self) -> &str {
            "single_point"
        }

        fn implemented_properties(&self) -> Vec<Property> {
            let mut out = Vec::new();
            if self.stored.energy.is_some() {
                out.push(Property::Energy);
            }
            if self.stored.free_energy.is_some() {
                out.push(Property::FreeEnergy);
            }
            if !self.stored.forces.is_empty() {
                out.push(Property::Forces);
            }
            if self.stored.stress.is_some() {
                out.push(Property::Stress);
            }
            if !self.stored.charges.is_empty() {
                out.push(Property::Charges);
            }
            if self.stored.magmom.is_some() {
                out.push(Property::Magmom);
            }
            out
        }

        fn state(&self) -> &CalculatorState {
            &self.state
        }

        fn state_mut(&mut self) -> &mut CalculatorState {
            &mut self.state
        }

        fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
            if differs(
                atoms,
                &self.reference_positions,
                &self.reference_cell,
                &self.reference_numbers,
            ) {
                return Err(self.fail(
                    "these results were computed for a different geometry; they belong to the structure they were read with, and moving an atom does not move them with it",
                ));
            }
            for &property in properties {
                if !self.stored.has(property) {
                    return Err(FastAtomsError::calculator(format!(
                        "{}: no stored {}: this structure carried only what its file recorded",
                        self.name(),
                        property_name(property)
                    )));
                }
            }
            self.state.results = self.stored.clone();
            Ok(())
        }

        fn to_string(&self) -> String {
            let props: Vec<&str> = self
                .implemented_properties()
                .into_iter()
                .map(property_name)
                .collect();
            if props.is_empty() {
                "SinglePointCalculator(nothing stored)".to_string()
            } else {
                format!("SinglePointCalculator({})", props.join(", "))
            }
        }

        fn as_any(&self) -> Option<&dyn std::any::Any> {
            Some(self)
        }

        fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
            Some(self)
        }
    }

    pub fn attach_stored_results(atoms: &mut Atoms) -> bool {
        let mut results = Results::default();
        let info = atoms.info();

        if let Some(e) = info.get_path("energy").as_double().ok().filter(|_| info.get_path("energy").is_number()) {
            results.energy = Some(e);
        }
        if let Some(fe) = info.get_path("free_energy").as_double().ok().filter(|_| info.get_path("free_energy").is_number()) {
            results.free_energy = Some(fe);
        }
        if results.energy.is_some() && results.free_energy.is_none() {
            results.free_energy = results.energy;
        }

        if let Ok(forces) = atoms.array("forces") {
            if forces.ncols == 3 && forces.data.len() == 3 * atoms.size() {
                results.forces = forces.data.clone();
            }
        }

        for key in ["stress", "virial"] {
            let entry = info.get_path(key);
            if entry.is_null() {
                continue;
            }
            let values: Vec<f64> = if let Ok(s) = entry.as_string() {
                s.split_whitespace()
                    .filter_map(|tok| tok.parse::<f64>().ok())
                    .collect()
            } else if let Ok(v) = entry.as_doubles() {
                v
            } else {
                continue;
            };
            if values.len() != 6 && values.len() != 9 {
                continue;
            }
            let volume = atoms.volume();
            if values.len() == 9 {
                let mut m = Mat3::new(
                    values[0], values[1], values[2], values[3], values[4], values[5], values[6],
                    values[7], values[8],
                );
                if key == "virial" && volume > 0.0 {
                    for x in &mut m.m {
                        *x /= -volume;
                    }
                }
                results.stress = Some(matrix_to_voigt(&m));
                break;
            }
            if values.len() == 6 {
                let mut voigt = [values[0], values[1], values[2], values[3], values[4], values[5]];
                if key == "virial" && volume > 0.0 {
                    for x in &mut voigt {
                        *x /= -volume;
                    }
                }
                results.stress = Some(voigt);
                break;
            }
        }

        if results.energy.is_none() && results.forces.is_empty() && results.stress.is_none() {
            return false;
        }
        let calc = Arc::new(Mutex::new(SinglePointCalculator::new(atoms, results)));
        atoms.set_calculator(Some(calc));
        true
    }
}

pub mod file_io_calculator {
    use std::env;
    use std::fs;
    use std::path::{Path, PathBuf};

    use crate::calculators::calculator::Calculator;
    use crate::calculators::results::Property;
    use crate::core::atoms::Atoms;
    use crate::error::{FastAtomsError, Result};
    use crate::io::parameters::Value;
    use crate::util::process::{first_environment_value, run_command, ProcessOptions, ProcessResult};
    use crate::util::text::{tail, trim};

    pub fn abs_path_string(p: &Path) -> String {
        if let Ok(canon) = fs::canonicalize(p) {
            return canon.to_string_lossy().into_owned();
        }
        if p.is_absolute() {
            p.to_string_lossy().into_owned()
        } else if let Ok(cwd) = env::current_dir() {
            cwd.join(p).to_string_lossy().into_owned()
        } else {
            p.to_string_lossy().into_owned()
        }
    }

    pub trait FileIOBackend: Calculator {
        fn write_input(&mut self, directory: &Path, atoms: &Atoms, properties: &[Property]) -> Result<()>;
        fn parse_output(&mut self, directory: &Path) -> Result<()>;
        fn default_command(&self) -> &str;
        fn command_environment_names(&self) -> Vec<String>;
        fn last_process(&self) -> &ProcessResult;
        fn set_last_process(&mut self, result: ProcessResult);

        fn default_log_name(&self) -> String {
            format!("{}.log", self.name())
        }

        fn directory(&self) -> PathBuf {
            let configured = self
                .parameter("directory")
                .value_or_str("")
                .unwrap_or_default();
            if configured.is_empty() {
                PathBuf::from(self.name())
            } else {
                PathBuf::from(configured)
            }
        }

        fn set_directory(&mut self, directory: &Path) -> Result<()> {
            self.set_parameter(
                "directory".to_string(),
                Value::String(directory.to_string_lossy().into_owned()),
            )
        }

        fn command(&self) -> String {
            let configured = self
                .parameter("command")
                .value_or_str("")
                .unwrap_or_default();
            if !configured.is_empty() {
                configured
            } else {
                first_environment_value(&self.command_environment_names(), self.default_command())
            }
        }

        fn set_command(&mut self, command: String) -> Result<()> {
            self.set_parameter("command".to_string(), Value::String(command))
        }

        fn prepare_directory(&self, requested: &Path) -> Result<PathBuf> {
            let target = if requested.as_os_str().is_empty() {
                self.directory()
            } else {
                requested.to_path_buf()
            };
            if let Err(err) = fs::create_dir_all(&target) {
                if !target.is_dir() {
                    return Err(FastAtomsError::calculator(format!(
                        "{}: cannot create the working directory '{}': {}",
                        self.name(),
                        target.display(),
                        err
                    )));
                }
            }
            if !target.is_dir() {
                return Err(FastAtomsError::calculator(format!(
                    "{}: cannot create the working directory '{}'",
                    self.name(),
                    target.display()
                )));
            }
            Ok(target)
        }

        fn child_environment(&self) -> Result<Vec<(String, String)>> {
            let env = self.parameter("environment");
            if env.is_null() {
                return Ok(Vec::new());
            }
            let map = env.as_map().map_err(|_| {
                FastAtomsError::calculator(format!(
                    "{}: the 'environment' parameter must be a mapping of variable names to values",
                    self.name()
                ))
            })?;
            Ok(map
                .iter()
                .map(|(k, v)| {
                    let s = v.as_string().map(str::to_string).unwrap_or_else(|_| v.to_string());
                    (k.clone(), s)
                })
                .collect())
        }

        fn run_engine(&mut self, directory: &Path) -> Result<()> {
            let to_run = self.command();
            if trim(&to_run).is_empty() {
                let names = self.command_environment_names().join(", ");
                return Err(FastAtomsError::calculator(format!(
                    "{}: no run command is configured; set the 'command' parameter or one of {}",
                    self.name(),
                    names
                )));
            }
            let mut options = ProcessOptions {
                working_directory: directory.to_path_buf(),
                environment: self.child_environment()?,
                timeout_seconds: self.parameter("timeout").value_or_f64(0.0).unwrap_or(0.0),
                ..ProcessOptions::default()
            };
            let default_log = self.default_log_name();
            let log_name = self
                .parameter("log_file")
                .value_or_str(&default_log)
                .unwrap_or(default_log);
            if !log_name.is_empty() {
                options.log_path = directory.join(log_name);
            }
            let proc_res = run_command(&to_run, &options)?;
            let ok = proc_res.ok();
            self.set_last_process(proc_res);
            if !ok {
                let proc_ref = self.last_process();
                let abs_dir = fs::canonicalize(directory).unwrap_or_else(|_| directory.to_path_buf());
                let mut msg = format!(
                    "the run command failed ({})\n  command   : {}\n  directory : {}\n",
                    proc_ref.status_string(),
                    to_run,
                    abs_dir.display()
                );
                if !proc_ref.log_path.as_os_str().is_empty() {
                    let abs_log = fs::canonicalize(&proc_ref.log_path)
                        .unwrap_or_else(|_| proc_ref.log_path.clone());
                    msg.push_str(&format!("  log       : {}\n", abs_log.display()));
                }
                let excerpt = tail(&proc_ref.log_tail, 20);
                if !trim(&excerpt).is_empty() {
                    msg.push_str("--- last lines of the log ---\n");
                    msg.push_str(&excerpt);
                }
                return Err(self.fail(&msg));
            }
            Ok(())
        }

        fn write_inputs(
            &mut self,
            atoms: &Atoms,
            directory: &Path,
            properties: &[Property],
        ) -> Result<()> {
            if atoms.empty() {
                return Err(self.fail("cannot write input files for an empty structure"));
            }
            let dir = self.prepare_directory(directory)?;
            self.write_input(&dir, atoms, properties)
        }

        fn read_results(&mut self, directory: &Path) -> Result<()> {
            let source = if directory.as_os_str().is_empty() {
                self.directory()
            } else {
                directory.to_path_buf()
            };
            if !source.is_dir() {
                return Err(self.fail(&format!("'{}' is not a directory", source.display())));
            }
            self.state_mut().results.clear();
            self.parse_output(&source)
        }

        fn prepare_parse(&mut self, _atoms: &Atoms) -> Result<()> {
            Ok(())
        }

        fn compute_file_io(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
            use crate::calculators::execution::{
                calculation_fingerprint, CacheMetadata, ExecutionMode, SlurmConfig,
            };

            if atoms.empty() {
                return Err(self.fail("cannot run a calculation on an empty structure"));
            }
            let target = self.prepare_directory(Path::new(""))?;

            let use_cache = self.parameter("use_cache").value_or_bool(false)?;
            let fingerprint = calculation_fingerprint(atoms, self.name(), self.parameters(), properties);
            if use_cache {
                if let Ok(Some(meta)) = CacheMetadata::load(&target) {
                    if meta.matches(self.name(), &fingerprint, true) {
                        self.prepare_parse(atoms)?;
                        if self.parse_output(&target).is_ok() {
                            return Ok(());
                        }
                    }
                }
            }

            self.write_input(&target, atoms, properties)?;

            let mode_str = self
                .parameter("execution")
                .value_or_str("local")
                .unwrap_or_else(|_| "local".to_string());
            let mode = match mode_str.to_ascii_lowercase().as_str() {
                "dry_run" | "dry-run" | "dryrun" => ExecutionMode::DryRun,
                "slurm" => ExecutionMode::Slurm,
                _ => ExecutionMode::Local,
            };

            match mode {
                ExecutionMode::DryRun => {
                    let meta = CacheMetadata::new(self.name(), fingerprint, atoms.size(), false, properties);
                    let _ = meta.save(&target);
                    return Err(self.fail(&format!(
                        "dry_run: input files written to '{}' (engine not executed)",
                        target.display()
                    )));
                }
                ExecutionMode::Slurm => {
                    let cfg = SlurmConfig {
                        job_name: self
                            .parameter("job_name")
                            .value_or_str(&format!("fa-{}", self.name()))
                            .unwrap_or_else(|_| format!("fa-{}", self.name())),
                        ..SlurmConfig::default()
                    };
                    let script_path = target.join("submit.sh");
                    let script = cfg.render_script(&self.command(), self.name());
                    std::fs::write(&script_path, script).map_err(|e| {
                        self.fail(&format!(
                            "cannot write Slurm script '{}': {}",
                            script_path.display(),
                            e
                        ))
                    })?;
                    let meta = CacheMetadata::new(self.name(), fingerprint, atoms.size(), false, properties);
                    let _ = meta.save(&target);
                    return Err(self.fail(&format!(
                        "slurm: input files and submit script written to '{}'",
                        script_path.display()
                    )));
                }
                ExecutionMode::Local => {
                    self.run_engine(&target)?;
                    self.parse_output(&target)?;
                    let converged = self
                        .state()
                        .results
                        .extra
                        .find("converged")
                        .and_then(|v| v.as_bool().ok())
                        .or_else(|| {
                            self.state()
                                .results
                                .extra
                                .find("job_completed")
                                .and_then(|v| v.as_bool().ok())
                        })
                        .unwrap_or(true);
                    let meta = CacheMetadata::new(
                        self.name(),
                        fingerprint,
                        atoms.size(),
                        converged,
                        properties,
                    );
                    let _ = meta.save(&target);
                    Ok(())
                }
            }
        }

        fn file_io_to_string(&self) -> String {
            format!(
                "{}(directory='{}', command='{}')",
                self.name(),
                self.directory().display(),
                self.command()
            )
        }
    }
}

pub mod lennard_jones {
    use crate::calculators::calculator::{Calculator, CalculatorState};
    use crate::calculators::results::{matrix_to_voigt, Property};
    use crate::core::atoms::Atoms;
    use crate::core::neighbor_list::{NeighborListCache, NeighborListOptions, PositionSoA};
    use crate::core::vec3::{Mat3, Vec3};
    use crate::error::Result;
    use crate::io::parameters::Value;

    #[derive(Clone, Debug)]
    pub struct LennardJonesCalculator {
        state: CalculatorState,
        nl_cache: NeighborListCache,
        soa: PositionSoA,
    }

    impl LennardJonesCalculator {
        pub fn new(parameters: Value) -> Result<Self> {
            Ok(Self {
                state: CalculatorState::new(parameters)?,
                nl_cache: NeighborListCache::new(0.5),
                soa: PositionSoA::default(),
            })
        }

        pub fn neighbor_list_rebuilds(&self) -> usize {
            self.nl_cache.rebuild_count()
        }

        pub fn to_string_repr(&self) -> String {
            let eps = self.parameter("epsilon").value_or_f64(0.0103).unwrap_or(0.0103);
            let sig = self.parameter("sigma").value_or_f64(3.40).unwrap_or(3.40);
            format!("lennard_jones(epsilon={}, sigma={})", eps, sig)
        }
    }

    impl Default for LennardJonesCalculator {
        fn default() -> Self {
            Self::new(Value::empty_map()).expect("empty map is valid")
        }
    }

    impl std::fmt::Display for LennardJonesCalculator {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    impl Calculator for LennardJonesCalculator {
        fn name(&self) -> &str {
            "lennard_jones"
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
            self.to_string_repr()
        }

        fn as_any(&self) -> Option<&dyn std::any::Any> {
            Some(self)
        }

        fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
            Some(self)
        }

        fn clone_for_directory(
            &self,
            _subdir: Option<&std::path::Path>,
        ) -> Result<Option<Box<dyn Calculator>>> {
            let mut copy = LennardJonesCalculator::new(self.parameters().clone())?;
            copy.nl_cache.set_skin(self.nl_cache.skin());
            Ok(Some(Box::new(copy)))
        }

        fn compute(&mut self, atoms: &Atoms, _properties: &[Property]) -> Result<()> {
            let epsilon = self.parameter("epsilon").value_or_f64(0.0103)?;
            let sigma = self.parameter("sigma").value_or_f64(3.40)?;
            let cutoff = self.parameter("cutoff").value_or_f64(3.0 * sigma)?;
            let shift = self.parameter("shift").value_or_bool(true)?;
            let skin = self.parameter("skin").value_or_f64(0.5)?;

            if !(epsilon > 0.0) || !(sigma > 0.0) || !(cutoff > 0.0) {
                return Err(self.fail("epsilon, sigma and cutoff must all be positive"));
            }
            if skin < 0.0 || !skin.is_finite() {
                return Err(self.fail("skin must be non-negative and finite"));
            }

            let energy_shift = if shift {
                let ratio6 = (sigma / cutoff).powi(6);
                4.0 * epsilon * (ratio6 * ratio6 - ratio6)
            } else {
                0.0
            };

            self.nl_cache.set_skin(skin);
            let (pairs, _) = self.nl_cache.get_or_update(
                atoms,
                &NeighborListOptions {
                    cutoff,
                    full: false,
                    store_vectors: false,
                    store_distances: false,
                    ..NeighborListOptions::default()
                },
            )?;

            let natoms = atoms.size();
            let cell_mat = *atoms.cell().matrix();
            let b0 = cell_mat.row(0);
            let b1 = cell_mat.row(1);
            let b2 = cell_mat.row(2);
            self.soa.load_from_aos(atoms.positions());
            let px = &self.soa.x;
            let py = &self.soa.y;
            let pz = &self.soa.z;
            let cutoff2 = cutoff * cutoff;
            let sigma2 = sigma * sigma;
            let npairs = pairs.size();

            let eval_range = |start: usize, end: usize| -> (f64, Vec<f64>, Mat3) {
                let mut e_loc = 0.0;
                let mut f_loc = vec![0.0; 3 * natoms];
                let mut v_loc = Mat3::default();
                for k in start..end {
                    let i = pairs.i[k] as usize;
                    let j = pairs.j[k] as usize;
                    let sx = pairs.shifts[3 * k] as f64;
                    let sy = pairs.shifts[3 * k + 1] as f64;
                    let sz = pairs.shifts[3 * k + 2] as f64;
                    let dr = Vec3::new(
                        px[j] - px[i] + b0.x * sx + b1.x * sy + b2.x * sz,
                        py[j] - py[i] + b0.y * sx + b1.y * sy + b2.y * sz,
                        pz[j] - pz[i] + b0.z * sx + b1.z * sy + b2.z * sz,
                    );
                    let r2 = dr.norm2();
                    if r2 <= 0.0 || r2 >= cutoff2 {
                        continue;
                    }
                    let inv2 = sigma2 / r2;
                    let inv6 = inv2 * inv2 * inv2;
                    let inv12 = inv6 * inv6;
                    e_loc += 4.0 * epsilon * (inv12 - inv6) - energy_shift;

                    // F_i = -(24 eps / r^2) (2 (s/r)^12 - (s/r)^6) dr, and F_j = -F_i.
                    let coefficient = 24.0 * epsilon * (2.0 * inv12 - inv6) / r2;
                    let force_on_i = dr * (-coefficient);

                    for a in 0..3 {
                        f_loc[3 * i + a] += force_on_i[a];
                        f_loc[3 * j + a] -= force_on_i[a];
                        for b in 0..3 {
                            v_loc[(a, b)] += force_on_i[a] * dr[b];
                        }
                    }
                }
                (e_loc, f_loc, v_loc)
            };

            let (energy, forces, mut virial) = if npairs >= 4096 {
                use rayon::prelude::*;
                let nthreads = rayon::current_num_threads().max(1);
                let chunk = npairs.div_ceil(nthreads);
                (0..nthreads)
                    .into_par_iter()
                    .map(|tid| {
                        let start = (tid * chunk).min(npairs);
                        let end = (start + chunk).min(npairs);
                        eval_range(start, end)
                    })
                    .reduce(
                        || (0.0, vec![0.0; 3 * natoms], Mat3::default()),
                        |(mut e1, mut f1, mut v1), (e2, f2, v2)| {
                            e1 += e2;
                            for (dst, src) in f1.iter_mut().zip(f2.iter()) {
                                *dst += *src;
                            }
                            for idx in 0..9 {
                                v1.m[idx] += v2.m[idx];
                            }
                            (e1, f1, v1)
                        },
                    )
            } else {
                eval_range(0, npairs)
            };

            self.state.results.energy = Some(energy);
            self.state.results.free_energy = Some(energy);
            self.state.results.forces = forces;

            if atoms.cell().any_pbc() && atoms.cell().is_invertible() {
                let inv_vol = 1.0 / atoms.volume();
                for v in &mut virial.m {
                    *v *= inv_vol;
                }
                self.state.results.stress = Some(matrix_to_voigt(&virial));
            }
            Ok(())
        }
    }
}

pub use batch::*;
pub use bias::*;
pub use calculator::*;
pub use execution::*;
pub use file_io_calculator::*;
pub use lennard_jones::*;
pub use mlip::*;
pub use quantum_espresso::*;
pub use registry::*;
pub use results::*;
pub use siesta::*;
pub use single_point::*;
pub use vasp::*;
