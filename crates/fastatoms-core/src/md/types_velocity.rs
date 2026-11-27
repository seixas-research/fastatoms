use std::fmt;
use std::sync::Arc;

use rand::RngCore;
use rand_distr::{Distribution, StandardNormal};
use rand_mt::Mt64;

use crate::core::atoms::Atoms;
use crate::core::units;
use crate::error::{FastAtomsError, Result};
use crate::md::constraints::Constraints;
use crate::util::text::format_general;

pub use crate::analysis::stress::{instantaneous_pressure, kinetic_stress, total_stress};

/// Settings the integrator, thermostat and barostat all need to see.
#[derive(Clone, Debug)]
pub struct DynamicsContext {
    /// Timestep in the internal time unit.
    pub timestep: f64,
    /// Momentum degrees of freedom, `3N` minus three when COM motion is removed.
    pub degrees_of_freedom: i32,
    /// Target temperature in kelvin; zero when no thermostat is attached.
    pub temperature: f64,
    /// Target pressure in eV/angstrom^3; use `units::GPa` to convert.
    pub pressure: f64,
    /// Whether the net momentum is being held at zero.
    pub fix_center_of_mass: bool,
    /// Steps taken so far, for reporting.
    pub step: i32,
    /// Rigid-geometry constraints to enforce, or None for a flexible system.
    pub constraints: Option<Arc<Constraints>>,
}

impl Default for DynamicsContext {
    fn default() -> Self {
        Self {
            timestep: 0.0,
            degrees_of_freedom: 0,
            temperature: 0.0,
            pressure: 0.0,
            fix_center_of_mass: true,
            step: 0,
            constraints: None,
        }
    }
}

/// How a thermostat changed the velocities: `v <- factor * v + shift`.
#[derive(Clone, Debug, PartialEq)]
pub struct VelocityUpdate {
    pub factor: f64,
    pub shift: Vec<f64>,
}

impl Default for VelocityUpdate {
    fn default() -> Self {
        Self {
            factor: 1.0,
            shift: Vec::new(),
        }
    }
}

impl VelocityUpdate {
    pub fn is_identity(&self) -> bool {
        self.factor == 1.0 && self.shift.is_empty()
    }
}

/// One sampled frame of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DynamicsStep {
    pub step: i32,
    pub time: f64,
    pub potential_energy: f64,
    pub kinetic_energy: f64,
    pub total_energy: f64,
    pub conserved_energy: f64,
    pub temperature: f64,
    pub pressure: f64,
    pub volume: f64,
}

pub type DynamicsCallback = Box<dyn FnMut(&Atoms, &DynamicsStep) -> bool + Send + Sync>;

/// Why a run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DynamicsStopReason {
    Completed,
    Interrupted,
    Unstable,
}

pub fn dynamics_stop_reason_name(reason: DynamicsStopReason) -> &'static str {
    match reason {
        DynamicsStopReason::Completed => "completed",
        DynamicsStopReason::Interrupted => "interrupted",
        DynamicsStopReason::Unstable => "unstable",
    }
}

/// The outcome of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicsResult {
    pub reason: DynamicsStopReason,
    pub steps: i32,
    pub evaluations: i32,
    pub time: f64,
    pub message: String,
    pub history: Vec<DynamicsStep>,
}

impl Default for DynamicsResult {
    fn default() -> Self {
        Self {
            reason: DynamicsStopReason::Completed,
            steps: 0,
            evaluations: 0,
            time: 0.0,
            message: String::new(),
            history: Vec::new(),
        }
    }
}

impl DynamicsResult {
    pub fn energy_drift_per_atom(&self, natoms: usize) -> f64 {
        if self.history.len() < 2 || natoms == 0 {
            return 0.0;
        }
        let change =
            self.history.last().unwrap().conserved_energy - self.history[0].conserved_energy;
        change / (natoms as f64)
    }

    pub fn to_string_repr(&self) -> String {
        format!(
            "DynamicsResult({}, steps={}, evaluations={}, time={} fs)",
            dynamics_stop_reason_name(self.reason),
            self.steps,
            self.evaluations,
            format_general(self.time, 6)
        )
    }
}

impl fmt::Display for DynamicsResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_repr())
    }
}

// ---------------------------------------------------------------------------
// Velocity setup
// ---------------------------------------------------------------------------

pub fn momentum_degrees_of_freedom(atoms: &Atoms, remove_center_of_mass: bool) -> i32 {
    let total = 3 * (atoms.size() as i32);
    if !remove_center_of_mass {
        return total;
    }
    if total > 3 {
        total - 3
    } else {
        total
    }
}

pub fn rescale_to_temperature(atoms: &mut Atoms, temperature: f64, degrees_of_freedom: i32) {
    if degrees_of_freedom <= 0 {
        return;
    }
    let current = atoms.temperature(Some(degrees_of_freedom));
    if !(current > 0.0) || !(temperature > 0.0) {
        return;
    }
    let factor = (temperature / current).sqrt();
    let mut momenta = atoms.momenta();
    for value in &mut momenta {
        *value *= factor;
    }
    let _ = atoms.set_momenta(&momenta);
}

pub fn set_maxwell_boltzmann_velocities(
    atoms: &mut Atoms,
    temperature: f64,
    seed: i64,
    remove_center_of_mass: bool,
    exact: bool,
) -> Result<()> {
    if temperature < 0.0 {
        return Err(FastAtomsError::dynamics(
            "the temperature must not be negative",
        ));
    }
    if atoms.empty() {
        return Ok(());
    }

    if temperature == 0.0 {
        atoms.set_momenta(&vec![0.0; 3 * atoms.size()])?;
        return Ok(());
    }

    let seed_u64 = if seed != 0 {
        seed as u64
    } else {
        rand::thread_rng().next_u64()
    };
    let mut rng = Mt64::new(seed_u64);

    let masses = atoms.masses();
    let mut velocities = vec![0.0; 3 * atoms.size()];
    for i in 0..atoms.size() {
        if !(masses[i] > 0.0) {
            return Err(FastAtomsError::dynamics(format!(
                "atom {} has a non-positive mass",
                i
            )));
        }
        let sigma = (units::kB * temperature / masses[i]).sqrt();
        for k in 0..3 {
            let z: f64 = StandardNormal.sample(&mut rng);
            velocities[3 * i + k] = sigma * z;
        }
    }
    atoms.set_velocities(&velocities)?;

    let translations = atoms.free_translations()?;
    if remove_center_of_mass && translations == 3 {
        atoms.zero_center_of_mass_momentum();
    }
    if exact {
        let mut dof = momentum_degrees_of_freedom(atoms, false)
            - atoms.constrained_degrees_of_freedom()?;
        if remove_center_of_mass {
            dof -= translations;
        }
        rescale_to_temperature(atoms, temperature, dof);
    }
    Ok(())
}
