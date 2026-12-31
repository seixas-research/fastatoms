//! Execution backends, HPC job script rendering, and content-hash caching
//! metadata for external file-based calculators (VASP, SIESTA, Quantum ESPRESSO).

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::calculators::results::{property_name, Property};
use crate::core::atoms::Atoms;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;

/// File name written inside a calculator working directory to record the input
/// fingerprint and convergence state for restart/cache reuse.
pub const CACHE_META_FILE: &str = ".fastatoms_meta.json";

/// How a file-based calculator should execute its external engine.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Run the command locally as a blocking subprocess (default).
    #[default]
    Local,
    /// Write input files and cache metadata without launching the engine.
    DryRun,
    /// Render a Slurm batch script in the working directory.
    Slurm,
}

/// Configuration for generating a Slurm submission script.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlurmConfig {
    pub job_name: String,
    pub partition: Option<String>,
    pub account: Option<String>,
    pub nodes: usize,
    pub ntasks_per_node: usize,
    pub cpus_per_task: usize,
    pub walltime: String,
    pub modules: Vec<String>,
    pub extra_directives: Vec<String>,
}

impl Default for SlurmConfig {
    fn default() -> Self {
        Self {
            job_name: "fastatoms-dft".to_string(),
            partition: None,
            account: None,
            nodes: 1,
            ntasks_per_node: 16,
            cpus_per_task: 1,
            walltime: "04:00:00".to_string(),
            modules: Vec::new(),
            extra_directives: Vec::new(),
        }
    }
}

impl SlurmConfig {
    /// Render a ready-to-submit `sbatch` script for the given command.
    pub fn render_script(&self, command: &str, log_prefix: &str) -> String {
        let mut out = String::from("#!/bin/bash\n");
        out.push_str(&format!("#SBATCH --job-name={}\n", self.job_name));
        if let Some(ref part) = self.partition {
            out.push_str(&format!("#SBATCH --partition={}\n", part));
        }
        if let Some(ref acct) = self.account {
            out.push_str(&format!("#SBATCH --account={}\n", acct));
        }
        out.push_str(&format!("#SBATCH --nodes={}\n", self.nodes.max(1)));
        out.push_str(&format!(
            "#SBATCH --ntasks-per-node={}\n",
            self.ntasks_per_node.max(1)
        ));
        if self.cpus_per_task > 1 {
            out.push_str(&format!("#SBATCH --cpus-per-task={}\n", self.cpus_per_task));
        }
        out.push_str(&format!("#SBATCH --time={}\n", self.walltime));
        out.push_str(&format!("#SBATCH --output={}-%j.out\n", log_prefix));
        out.push_str(&format!("#SBATCH --error={}-%j.err\n", log_prefix));
        for directive in &self.extra_directives {
            out.push_str(&format!("#SBATCH {}\n", directive));
        }
        out.push('\n');
        out.push_str("set -euo pipefail\n");
        if !self.modules.is_empty() {
            out.push_str("module purge\n");
            for m in &self.modules {
                out.push_str(&format!("module load {}\n", m));
            }
            out.push('\n');
        }
        out.push_str(command);
        if !command.ends_with('\n') {
            out.push('\n');
        }
        out
    }
}

/// Metadata stored in `.fastatoms_meta.json` inside a run directory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheMetadata {
    pub version: String,
    pub calculator: String,
    pub fingerprint: String,
    pub natoms: usize,
    pub converged: bool,
    pub properties: Vec<String>,
}

impl CacheMetadata {
    pub fn new(
        calculator: &str,
        fingerprint: String,
        natoms: usize,
        converged: bool,
        properties: &[Property],
    ) -> Self {
        Self {
            version: crate::VERSION.to_string(),
            calculator: calculator.to_string(),
            fingerprint,
            natoms,
            converged,
            properties: properties
                .iter()
                .map(|&p| property_name(p).to_string())
                .collect(),
        }
    }

    pub fn matches(&self, calculator: &str, fingerprint: &str, converged_required: bool) -> bool {
        self.calculator == calculator
            && self.fingerprint == fingerprint
            && (!converged_required || self.converged)
    }

    pub fn load(directory: &Path) -> Result<Option<Self>> {
        let path = directory.join(CACHE_META_FILE);
        if !path.is_file() {
            return Ok(None);
        }
        let text = fs::read_to_string(&path).map_err(|e| {
            FastAtomsError::calculator(format!("cannot read '{}': {}", path.display(), e))
        })?;
        let meta: Self = serde_json::from_str(&text).map_err(|e| {
            FastAtomsError::calculator(format!("invalid cache metadata '{}': {}", path.display(), e))
        })?;
        Ok(Some(meta))
    }

    pub fn save(&self, directory: &Path) -> Result<()> {
        let path = directory.join(CACHE_META_FILE);
        let text = serde_json::to_string_pretty(self).map_err(|e| {
            FastAtomsError::calculator(format!("cannot serialize cache metadata: {}", e))
        })?;
        fs::write(&path, text).map_err(|e| {
            FastAtomsError::calculator(format!("cannot write '{}': {}", path.display(), e))
        })
    }
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn feed_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn feed_str(&mut self, s: &str) {
        self.feed_bytes(s.as_bytes());
        self.feed_bytes(&[0xff]);
    }

    fn feed_f64(&mut self, v: f64) {
        let canon = if v == 0.0 { 0.0 } else { v };
        self.feed_bytes(&canon.to_le_bytes());
    }

    fn feed_i64(&mut self, v: i64) {
        self.feed_bytes(&v.to_le_bytes());
    }

    fn feed_value(&mut self, value: &Value) {
        match value {
            Value::Null => self.feed_bytes(&[0]),
            Value::Bool(b) => self.feed_bytes(&[1, *b as u8]),
            Value::Int(i) => {
                self.feed_bytes(&[2]);
                self.feed_i64(*i);
            }
            Value::Float(f) => {
                self.feed_bytes(&[3]);
                self.feed_f64(*f);
            }
            Value::String(s) => {
                self.feed_bytes(&[4]);
                self.feed_str(s);
            }
            Value::List(items) => {
                self.feed_bytes(&[5]);
                self.feed_i64(items.len() as i64);
                for item in items {
                    self.feed_value(item);
                }
            }
            Value::Map(entries) => {
                self.feed_bytes(&[6]);
                let mut sorted: Vec<&(String, Value)> = entries.iter().collect();
                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                self.feed_i64(sorted.len() as i64);
                for (k, v) in sorted {
                    self.feed_str(k);
                    self.feed_value(v);
                }
            }
        }
    }

    fn finish_hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

/// Compute a deterministic 64-bit hex fingerprint of a calculation setup
/// (calculator name, atomic numbers, positions, cell, PBC, parameters, and
/// requested properties). Parameter map keys are sorted so insertion order does
/// not affect the fingerprint.
pub fn calculation_fingerprint(
    atoms: &Atoms,
    calculator_name: &str,
    parameters: &Value,
    properties: &[Property],
) -> String {
    let mut h = Fnv1a64::new();
    h.feed_str(calculator_name);
    h.feed_i64(atoms.size() as i64);
    for &z in atoms.numbers() {
        h.feed_i64(z as i64);
    }
    for &x in atoms.positions() {
        h.feed_f64(x);
    }
    for &m in &atoms.cell().matrix().m {
        h.feed_f64(m);
    }
    for &p in &atoms.pbc() {
        h.feed_bytes(&[p as u8]);
    }
    h.feed_value(parameters);

    let mut prop_names: Vec<&'static str> = properties.iter().map(|&p| property_name(p)).collect();
    prop_names.sort_unstable();
    prop_names.dedup();
    for name in prop_names {
        h.feed_str(name);
    }
    h.finish_hex()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;

    #[test]
    fn fingerprint_is_order_independent_and_sensitive_to_geometry() {
        let mut atoms = Atoms::from_symbols(
            &["Si".into(), "Si".into()],
            vec![0.0, 0.0, 0.0, 1.3575, 1.3575, 1.3575],
            Cell::cubic(5.43),
        )
        .unwrap();

        let mut p1 = Value::empty_map();
        p1.insert("encut".to_string(), Value::Int(400)).unwrap();
        p1.insert("xc".to_string(), Value::String("pbe".to_string()))
            .unwrap();

        let mut p2 = Value::empty_map();
        p2.insert("xc".to_string(), Value::String("pbe".to_string()))
            .unwrap();
        p2.insert("encut".to_string(), Value::Int(400)).unwrap();

        let fp1 = calculation_fingerprint(&atoms, "vasp", &p1, &[Property::Forces, Property::Energy]);
        let fp2 = calculation_fingerprint(&atoms, "vasp", &p2, &[Property::Energy, Property::Forces]);
        assert_eq!(fp1, fp2);

        let mut pos = atoms.position(1);
        pos.x += 0.01;
        atoms.set_position(1, pos);
        let fp3 = calculation_fingerprint(&atoms, "vasp", &p1, &[Property::Energy, Property::Forces]);
        assert_ne!(fp1, fp3);
    }

    #[test]
    fn slurm_script_and_cache_metadata_round_trip() {
        let cfg = SlurmConfig {
            job_name: "si-relax".to_string(),
            partition: Some("compute".to_string()),
            account: Some("proj123".to_string()),
            nodes: 2,
            ntasks_per_node: 32,
            cpus_per_task: 2,
            walltime: "08:00:00".to_string(),
            modules: vec!["vasp/6.4.2".to_string()],
            extra_directives: vec!["--exclusive".to_string()],
        };
        let script = cfg.render_script("srun vasp_std", "vasp");
        assert!(script.contains("#SBATCH --job-name=si-relax"));
        assert!(script.contains("#SBATCH --partition=compute"));
        assert!(script.contains("#SBATCH --account=proj123"));
        assert!(script.contains("#SBATCH --exclusive"));
        assert!(script.contains("module load vasp/6.4.2"));
        assert!(script.contains("srun vasp_std"));

        let meta = CacheMetadata::new(
            "vasp",
            "0123456789abcdef".to_string(),
            8,
            true,
            &[Property::Energy, Property::Forces],
        );
        assert!(meta.matches("vasp", "0123456789abcdef", true));
        assert!(!meta.matches("siesta", "0123456789abcdef", true));
        assert!(!meta.matches("vasp", "deadbeefdeadbeef", true));

        let dir = std::env::temp_dir().join("fastatoms_exec_cache_test");
        let _ = fs::create_dir_all(&dir);
        meta.save(&dir).unwrap();
        let loaded = CacheMetadata::load(&dir).unwrap().unwrap();
        assert_eq!(loaded, meta);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_io_dry_run_slurm_and_cache_modes_work() {
        use crate::calculators::calculator::{Calculator, CalculatorState};
        use crate::calculators::file_io_calculator::FileIOBackend;
        use crate::util::process::ProcessResult;

        struct MockDft {
            state: CalculatorState,
            last_process: ProcessResult,
            runs: usize,
        }
        impl Calculator for MockDft {
            fn name(&self) -> &str {
                "mock_dft"
            }
            fn implemented_properties(&self) -> Vec<Property> {
                vec![Property::Energy]
            }
            fn state(&self) -> &CalculatorState {
                &self.state
            }
            fn state_mut(&mut self) -> &mut CalculatorState {
                &mut self.state
            }
            fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
                self.compute_file_io(atoms, properties)
            }
        }
        impl FileIOBackend for MockDft {
            fn write_input(&mut self, dir: &Path, _a: &Atoms, _p: &[Property]) -> Result<()> {
                fs::write(dir.join("input.dat"), "mock")?;
                Ok(())
            }
            fn parse_output(&mut self, dir: &Path) -> Result<()> {
                if !dir.join("output.dat").is_file() {
                    return Err(FastAtomsError::calculator("missing output"));
                }
                self.state.results.energy = Some(-42.0);
                let mut extra = Value::empty_map();
                extra.insert("converged".to_string(), Value::Bool(true))?;
                self.state.results.extra = extra;
                Ok(())
            }
            fn default_command(&self) -> &str {
                "echo ok"
            }
            fn command_environment_names(&self) -> Vec<String> {
                Vec::new()
            }
            fn last_process(&self) -> &ProcessResult {
                &self.last_process
            }
            fn set_last_process(&mut self, result: ProcessResult) {
                self.last_process = result;
            }
            fn run_engine(&mut self, dir: &Path) -> Result<()> {
                self.runs += 1;
                fs::write(dir.join("output.dat"), "-42.0")?;
                Ok(())
            }
        }

        let dir = std::env::temp_dir().join("fastatoms_mock_dft_modes");
        let _ = fs::remove_dir_all(&dir);
        let atoms = Atoms::from_symbols(
            &["Ar".into()],
            vec![0.0, 0.0, 0.0],
            Cell::cubic(5.0),
        )
        .unwrap();

        // 1. Dry-run writes input + metadata and does not execute.
        let mut p_dry = Value::empty_map();
        p_dry.insert("directory".to_string(), Value::String(dir.to_string_lossy().into_owned())).unwrap();
        p_dry.insert("execution".to_string(), Value::String("dry_run".to_string())).unwrap();
        let mut calc = MockDft {
            state: CalculatorState::new(p_dry).unwrap(),
            last_process: ProcessResult::default(),
            runs: 0,
        };
        assert!(calc.compute(&atoms, &[Property::Energy]).is_err());
        assert_eq!(calc.runs, 0);
        assert!(dir.join("input.dat").is_file());
        assert!(dir.join(CACHE_META_FILE).is_file());

        // 2. Slurm mode writes submit.sh.
        let mut p_slurm = Value::empty_map();
        p_slurm.insert("directory".to_string(), Value::String(dir.to_string_lossy().into_owned())).unwrap();
        p_slurm.insert("execution".to_string(), Value::String("slurm".to_string())).unwrap();
        calc.set_parameters(p_slurm).unwrap();
        assert!(calc.compute(&atoms, &[Property::Energy]).is_err());
        assert_eq!(calc.runs, 0);
        assert!(dir.join("submit.sh").is_file());

        // 3. Local run populates cache; second run with use_cache=true skips engine.
        let mut p_cache = Value::empty_map();
        p_cache.insert("directory".to_string(), Value::String(dir.to_string_lossy().into_owned())).unwrap();
        p_cache.insert("use_cache".to_string(), Value::Bool(true)).unwrap();
        calc.set_parameters(p_cache.clone()).unwrap();
        calc.compute(&atoms, &[Property::Energy]).unwrap();
        assert_eq!(calc.runs, 1);
        assert_eq!(calc.results().energy, Some(-42.0));

        calc.set_parameters(p_cache).unwrap();
        calc.compute(&atoms, &[Property::Energy]).unwrap();
        assert_eq!(calc.runs, 1); // cache hit!
        assert_eq!(calc.results().energy, Some(-42.0));

        let _ = fs::remove_dir_all(&dir);
    }
}
