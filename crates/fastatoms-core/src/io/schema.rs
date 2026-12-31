//! Strongly-typed, `serde`-backed declarative YAML workflow schema.
//!
//! Uses `#[serde(deny_unknown_fields)]` on workflow/simulation sections to catch
//! typos immediately while allowing engine-specific pass-through keys inside
//! `calculator.parameters`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::calculators::execution::{ExecutionMode, SlurmConfig};
use crate::error::{FastAtomsError, Result};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowSchema {
    pub structure: StructureSchema,
    #[serde(default)]
    pub simulation: SimulationSchema,
    #[serde(default)]
    pub stages: Vec<StageSchema>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PbcSchema {
    All(bool),
    Axes([bool; 3]),
    Text(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StructureSchema {
    File {
        file: String,
        #[serde(default)]
        frame: Option<isize>,
    },
    Inline {
        #[serde(default)]
        symbols: Vec<String>,
        #[serde(default)]
        positions: Vec<[f64; 3]>,
        #[serde(default)]
        atoms: Vec<serde_yaml::Value>,
        #[serde(default)]
        cell: Option<CellSchema>,
        #[serde(default)]
        pbc: Option<PbcSchema>,
        #[serde(default)]
        coordinates: Option<String>,
        #[serde(default)]
        masses: Option<Vec<f64>>,
        #[serde(default)]
        charges: Option<Vec<f64>>,
        #[serde(default)]
        tags: Option<Vec<i32>>,
        #[serde(default)]
        momenta: Option<Vec<[f64; 3]>>,
        #[serde(default)]
        velocities: Option<Vec<[f64; 3]>>,
        #[serde(default)]
        constraints: Option<Vec<serde_yaml::Value>>,
        #[serde(default)]
        arrays: Option<BTreeMap<String, serde_yaml::Value>>,
        #[serde(default)]
        info: Option<BTreeMap<String, serde_yaml::Value>>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CellSchema {
    Cubic(f64),
    Orthorhombic([f64; 3]),
    LengthsAngles([f64; 6]),
    Parameters {
        a: f64,
        b: f64,
        c: f64,
        #[serde(default = "default_angle")]
        alpha: f64,
        #[serde(default = "default_angle")]
        beta: f64,
        #[serde(default = "default_angle")]
        gamma: f64,
    },
    Matrix([[f64; 3]; 3]),
}

fn default_angle() -> f64 {
    90.0
}

fn default_task() -> String {
    "single_point".to_string()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SimulationSchema {
    #[serde(default = "default_task")]
    pub task: String,
    #[serde(default)]
    pub calculator: Option<CalculatorSchema>,
    #[serde(default)]
    pub optimizer: Option<OptimizerSchema>,
    #[serde(default)]
    pub md: Option<MdSchema>,
    #[serde(default)]
    pub phonon: Option<PhononSchema>,
    #[serde(default)]
    pub neb: Option<NebSchema>,
    #[serde(default)]
    pub globalopt: Option<GlobalOptSchema>,
    #[serde(default)]
    pub output: Option<OutputSchema>,
    #[serde(default)]
    pub execution: ExecutionMode,
    #[serde(default)]
    pub slurm: Option<SlurmConfig>,
}

impl Default for SimulationSchema {
    fn default() -> Self {
        Self {
            task: default_task(),
            calculator: None,
            optimizer: None,
            md: None,
            phonon: None,
            neb: None,
            globalopt: None,
            output: None,
            execution: ExecutionMode::default(),
            slurm: None,
        }
    }
}

/// One stage in a declarative multi-stage workflow pipeline (e.g. `relax -> phonon`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageSchema {
    pub id: String,
    pub task: String,
    #[serde(default)]
    pub input_from: Option<String>,
    #[serde(default)]
    pub calculator: Option<CalculatorSchema>,
    #[serde(default)]
    pub optimizer: Option<OptimizerSchema>,
    #[serde(default)]
    pub md: Option<MdSchema>,
    #[serde(default)]
    pub phonon: Option<PhononSchema>,
    #[serde(default)]
    pub neb: Option<NebSchema>,
    #[serde(default)]
    pub output: Option<OutputSchema>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NebSchema {
    #[serde(default)]
    pub images: Option<usize>,
    #[serde(default)]
    pub spring_constant: Option<f64>,
    #[serde(default)]
    pub climbing: Option<bool>,
    #[serde(default)]
    pub climb_threshold: Option<f64>,
    #[serde(default)]
    pub tangent: Option<String>,
    #[serde(default)]
    pub variable_springs: Option<bool>,
    #[serde(default)]
    pub spring_softening: Option<f64>,
    #[serde(default)]
    pub minimum_image: Option<bool>,
    #[serde(default)]
    pub fixed_atoms: Option<Vec<usize>>,
    #[serde(default)]
    pub initial: Option<serde_yaml::Value>,
    #[serde(default, rename = "final")]
    pub final_structure: Option<serde_yaml::Value>,
    #[serde(default)]
    pub band: Option<serde_yaml::Value>,
    #[serde(default)]
    pub autoneb: Option<bool>,
    #[serde(default)]
    pub max_images: Option<usize>,
    #[serde(default)]
    pub coarse_fmax: Option<f64>,
    #[serde(default)]
    pub fmax: Option<f64>,
    #[serde(default)]
    pub max_steps: Option<usize>,
    #[serde(default)]
    pub insertion: Option<String>,
    #[serde(default)]
    pub prune: Option<bool>,
    #[serde(default)]
    pub prune_tolerance: Option<f64>,
    #[serde(default)]
    pub redistribute: Option<bool>,
    #[serde(default)]
    pub climb: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlobalOptSchema {
    #[serde(default = "default_globalopt")]
    pub algorithm: String,
    #[serde(default = "default_globalopt_steps")]
    pub steps: usize,
    #[serde(default = "default_globalopt_temp")]
    pub temperature: f64,
    #[serde(default)]
    pub step_size: Option<f64>,
    #[serde(default)]
    pub seed: Option<u64>,
}

fn default_globalopt() -> String {
    "basin_hopping".to_string()
}
fn default_globalopt_steps() -> usize {
    50
}
fn default_globalopt_temp() -> f64 {
    300.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NacSchema {
    pub born: Vec<[[f64; 3]; 3]>,
    pub dielectric: [[f64; 3]; 3],
    #[serde(default)]
    pub factor: Option<f64>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub thickness_a: Option<f64>,
    #[serde(default)]
    pub polarizability_2d: Option<[[f64; 2]; 2]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotationalSchema {
    #[serde(default = "default_rot_method")]
    pub method: String,
    #[serde(default = "default_rot_max_iters")]
    pub max_iters: usize,
    #[serde(default = "default_rot_tol")]
    pub tolerance: f64,
}

fn default_rot_method() -> String {
    "cls".to_string()
}
fn default_rot_max_iters() -> usize {
    200
}
fn default_rot_tol() -> f64 {
    1e-10
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModulationSchema {
    pub q_point: [f64; 3],
    pub band_index: usize,
    pub amplitude: f64,
    #[serde(default)]
    pub phase_rad: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThermalConductivitySchema {
    #[serde(default = "default_tc_method")]
    pub method: String,
    pub mesh: [usize; 3],
    pub temperatures_k: Vec<f64>,
    #[serde(default)]
    pub smearing_thz: Option<f64>,
    #[serde(default)]
    pub cumulative_by: Option<String>,
}

fn default_tc_method() -> String {
    "rta".to_string()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhononSchema {
    #[serde(default = "default_supercell")]
    pub supercell: [usize; 3],
    #[serde(default = "default_displacement")]
    pub displacement: f64,
    #[serde(default = "default_true")]
    pub symmetry: bool,
    #[serde(default)]
    pub central: Option<bool>,
    #[serde(default)]
    pub acoustic_sum_rule: Option<bool>,
    #[serde(default)]
    pub symmetry_tolerance: Option<f64>,
    #[serde(default)]
    pub mesh: Option<[usize; 3]>,
    #[serde(default)]
    pub nac: Option<NacSchema>,
    #[serde(default)]
    pub rotational_invariance: Option<RotationalSchema>,
    #[serde(default)]
    pub modulation: Option<Vec<ModulationSchema>>,
    #[serde(default)]
    pub thermal_conductivity: Option<ThermalConductivitySchema>,
}

fn default_supercell() -> [usize; 3] {
    [2, 2, 2]
}
fn default_displacement() -> f64 {
    0.01
}
fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CalculatorSchema {
    pub name: String,
    #[serde(default)]
    pub parameters: BTreeMap<String, serde_yaml::Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OptimizerSchema {
    #[serde(default = "default_optimizer")]
    pub algorithm: String,
    #[serde(default = "default_fmax")]
    pub fmax: f64,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default)]
    pub relax_cell: bool,
    #[serde(default)]
    pub max_step: Option<f64>,
    #[serde(default)]
    pub line_search: Option<String>,
    #[serde(default)]
    pub pressure: Option<f64>,
    #[serde(default)]
    pub memory: Option<usize>,
    #[serde(default)]
    pub alpha: Option<f64>,
}

fn default_optimizer() -> String {
    "bfgs".to_string()
}
fn default_fmax() -> f64 {
    0.05
}
fn default_max_steps() -> usize {
    200
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MdSchema {
    #[serde(default = "default_ensemble")]
    pub ensemble: String,
    #[serde(default = "default_timestep", alias = "timestep")]
    pub timestep_fs: f64,
    #[serde(default)]
    pub steps: usize,
    #[serde(default, alias = "temperature")]
    pub temperature_k: f64,
    #[serde(default, alias = "pressure")]
    pub pressure_gpa: f64,
    #[serde(default)]
    pub integrator: Option<String>,
    #[serde(default)]
    pub thermostat: Option<String>,
    #[serde(default)]
    pub barostat: Option<String>,
    #[serde(default)]
    pub friction: Option<f64>,
    #[serde(default)]
    pub thermostat_time: Option<f64>,
    #[serde(default)]
    pub barostat_time: Option<f64>,
    #[serde(default)]
    pub initialize_velocities: Option<bool>,
    #[serde(default)]
    pub seed: Option<i64>,
}

fn default_ensemble() -> String {
    "nve".to_string()
}
fn default_timestep() -> f64 {
    1.0
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputSchema {
    #[serde(default)]
    pub trajectory: Option<String>,
    #[serde(default)]
    pub log: Option<String>,
    #[serde(default = "default_interval")]
    pub interval: usize,
}

fn default_interval() -> usize {
    1
}

impl WorkflowSchema {
    /// Parse and validate a YAML workflow string.
    pub fn from_yaml_str(yaml: &str) -> Result<Self> {
        let schema: Self = serde_yaml::from_str(yaml)
            .map_err(|e| FastAtomsError::input(format!("YAML schema error: {}", e)))?;
        schema.validate()?;
        Ok(schema)
    }

    /// Read, parse, and validate a YAML workflow file from disk.
    pub fn from_yaml_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| {
            FastAtomsError::input(format!("cannot read YAML '{}': {}", path.display(), e))
        })?;
        Self::from_yaml_str(&text)
    }

    /// Serialize this workflow back to YAML.
    pub fn to_yaml_string(&self) -> Result<String> {
        serde_yaml::to_string(self)
            .map_err(|e| FastAtomsError::input(format!("YAML serialization error: {}", e)))
    }

    /// Run semantic validation with clear field-path error messages.
    pub fn validate(&self) -> Result<()> {
        if let StructureSchema::Inline {
            symbols,
            positions,
            atoms,
            ..
        } = &self.structure
        {
            if atoms.is_empty() && symbols.len() != positions.len() {
                return Err(FastAtomsError::input(format!(
                    "structure.positions: expected {} entries to match structure.symbols, got {}",
                    symbols.len(),
                    positions.len()
                )));
            }
        }
        // Validate stage DAG references when multi-stage `stages:` is present.
        let mut seen_ids = std::collections::HashSet::new();
        for stage in &self.stages {
            if stage.id.trim().is_empty() {
                return Err(FastAtomsError::input("stages: stage id cannot be empty"));
            }
            if let Some(ref dep) = stage.input_from {
                if !seen_ids.contains(dep) {
                    return Err(FastAtomsError::input(format!(
                        "stages.{}.input_from: references unknown or later stage '{}'",
                        stage.id, dep
                    )));
                }
            }
            seen_ids.insert(stage.id.clone());
        }
        if let Some(opt) = &self.simulation.optimizer {
            if !(opt.fmax > 0.0) || !opt.fmax.is_finite() {
                return Err(FastAtomsError::input(format!(
                    "simulation.optimizer.fmax: expected positive finite float, got {}",
                    opt.fmax
                )));
            }
            if opt.max_steps == 0 {
                return Err(FastAtomsError::input(
                    "simulation.optimizer.max_steps: must be at least 1",
                ));
            }
        }
        if let Some(md) = &self.simulation.md {
            if !(md.timestep_fs > 0.0) || !md.timestep_fs.is_finite() {
                return Err(FastAtomsError::input(format!(
                    "simulation.md.timestep_fs: expected positive finite float, got {}",
                    md.timestep_fs
                )));
            }
            if md.temperature_k < 0.0 {
                return Err(FastAtomsError::input(format!(
                    "simulation.md.temperature_k: cannot be negative (got {})",
                    md.temperature_k
                )));
            }
        }
        if let Some(ph) = &self.simulation.phonon {
            if ph.supercell.iter().any(|&n| n == 0) {
                return Err(FastAtomsError::input(
                    "simulation.phonon.supercell: all entries must be >= 1",
                ));
            }
            if !(ph.displacement > 0.0) || !ph.displacement.is_finite() {
                return Err(FastAtomsError::input(format!(
                    "simulation.phonon.displacement: expected positive finite float, got {}",
                    ph.displacement
                )));
            }
            if let Some(mesh) = ph.mesh {
                if mesh.iter().any(|&n| n == 0) {
                    return Err(FastAtomsError::input(
                        "simulation.phonon.mesh: all entries must be >= 1",
                    ));
                }
            }
            if let Some(nac) = &ph.nac {
                if let Some(mode) = &nac.mode {
                    match mode.to_ascii_lowercase().as_str() {
                        "bulk_3d" => {}
                        "slab_2d" => match nac.thickness_a {
                            Some(t) if t > 0.0 && t.is_finite() => {}
                            _ => {
                                return Err(FastAtomsError::input(
                                    "simulation.phonon.nac.thickness_a: required and must be positive for slab_2d mode",
                                ));
                            }
                        },
                        other => {
                            return Err(FastAtomsError::input(format!(
                                "simulation.phonon.nac.mode: expected 'bulk_3d' or 'slab_2d', got '{}'",
                                other
                            )));
                        }
                    }
                }
            }
            if let Some(rot) = &ph.rotational_invariance {
                match rot.method.to_ascii_lowercase().as_str() {
                    "cls" | "iterative" => {}
                    other => {
                        return Err(FastAtomsError::input(format!(
                            "simulation.phonon.rotational_invariance.method: expected 'cls' or 'iterative', got '{}'",
                            other
                        )));
                    }
                }
                if !(rot.tolerance > 0.0) || !rot.tolerance.is_finite() {
                    return Err(FastAtomsError::input(
                        "simulation.phonon.rotational_invariance.tolerance: must be positive and finite",
                    ));
                }
            }
            if let Some(tc) = &ph.thermal_conductivity {
                match tc.method.to_ascii_lowercase().as_str() {
                    "rta" | "lbte" | "wigner" => {}
                    other => {
                        return Err(FastAtomsError::input(format!(
                            "simulation.phonon.thermal_conductivity.method: expected 'rta', 'lbte', or 'wigner', got '{}'",
                            other
                        )));
                    }
                }
                if tc.mesh.iter().any(|&n| n == 0) {
                    return Err(FastAtomsError::input(
                        "simulation.phonon.thermal_conductivity.mesh: all entries must be >= 1",
                    ));
                }
                if tc.temperatures_k.is_empty()
                    || tc
                        .temperatures_k
                        .iter()
                        .any(|&t| !(t > 0.0) || !t.is_finite())
                {
                    return Err(FastAtomsError::input(
                        "simulation.phonon.thermal_conductivity.temperatures_k: must be non-empty positive finite temperatures",
                    ));
                }
                if let Some(by) = &tc.cumulative_by {
                    match by.to_ascii_lowercase().as_str() {
                        "mfp" | "frequency" | "freq" | "omega" => {}
                        other => {
                            return Err(FastAtomsError::input(format!(
                                "simulation.phonon.thermal_conductivity.cumulative_by: expected 'mfp' or 'frequency', got '{}'",
                                other
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workflow_schema_parses_valid_and_rejects_typos() {
        let valid = r#"
structure:
  symbols: [Si, Si]
  positions:
    - [0.0, 0.0, 0.0]
    - [0.25, 0.25, 0.25]
  cell: {a: 5.43, b: 5.43, c: 5.43}
  pbc: [true, true, true]
  coordinates: fractional
simulation:
  task: optimize
  execution: slurm
  calculator:
    name: vasp
    parameters:
      xc: pbe
      encut: 400
  optimizer:
    algorithm: lbfgs
    fmax: 0.01
    max_steps: 100
"#;
        let schema = WorkflowSchema::from_yaml_str(valid).unwrap();
        assert_eq!(schema.simulation.task, "optimize");
        assert_eq!(schema.simulation.execution, ExecutionMode::Slurm);
        let round_trip = WorkflowSchema::from_yaml_str(&schema.to_yaml_string().unwrap()).unwrap();
        assert_eq!(round_trip, schema);

        // Unknown field must be rejected.
        let typo = valid.replace("fmax: 0.01", "fmaxx: 0.01");
        assert!(WorkflowSchema::from_yaml_str(&typo).is_err());

        // Negative fmax must be rejected with clear path.
        let bad_fmax = valid.replace("fmax: 0.01", "fmax: -0.5");
        let err = WorkflowSchema::from_yaml_str(&bad_fmax).unwrap_err();
        assert!(err.message().contains("simulation.optimizer.fmax"));
    }

    #[test]
    fn workflow_schema_validates_phonon_wigner_and_2d_nac() {
        let valid = r#"
structure:
  symbols: [B, N]
  positions:
    - [0.0, 0.0, 0.0]
    - [0.3333, 0.6667, 0.0]
  cell: [[2.5, 0.0, 0.0], [-1.25, 2.165, 0.0], [0.0, 0.0, 15.0]]
  pbc: [true, true, false]
  coordinates: fractional
simulation:
  task: phonon
  phonon:
    supercell: [2, 2, 1]
    displacement: 0.01
    symmetry: true
    mesh: [6, 6, 1]
    nac:
      born:
        - [[2.7, 0.0, 0.0], [0.0, 2.7, 0.0], [0.0, 0.0, 0.2]]
        - [[-2.7, 0.0, 0.0], [0.0, -2.7, 0.0], [0.0, 0.0, -0.2]]
      dielectric: [[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 1.2]]
      mode: slab_2d
      thickness_a: 15.0
    rotational_invariance:
      method: cls
      max_iters: 200
      tolerance: 1e-10
    modulation:
      - q_point: [0.5, 0.0, 0.0]
        band_index: 0
        amplitude: 0.1
        phase_rad: 0.0
    thermal_conductivity:
      method: wigner
      mesh: [8, 8, 1]
      temperatures_k: [300.0, 500.0]
      cumulative_by: mfp
"#;
        let schema = WorkflowSchema::from_yaml_str(valid).unwrap();
        assert_eq!(schema.simulation.task, "phonon");

        // slab_2d without thickness_a must fail cleanly.
        let missing_thick = valid.replace("thickness_a: 15.0", "");
        let err = WorkflowSchema::from_yaml_str(&missing_thick).unwrap_err();
        assert!(err.message().contains("thickness_a"));

        // Invalid thermal_conductivity.method must fail cleanly.
        let bad_tc = valid.replace("method: wigner", "method: invalid");
        let err = WorkflowSchema::from_yaml_str(&bad_tc).unwrap_err();
        assert!(err.message().contains("thermal_conductivity.method"));
    }
}
