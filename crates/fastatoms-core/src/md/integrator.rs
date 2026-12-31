use std::any::Any;
use std::sync::{Arc, Mutex};

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::md::types_velocity::{DynamicsContext, VelocityUpdate};
use crate::util::text::canonical_key;

fn inverse_masses(atoms: &Atoms) -> Result<Vec<f64>> {
    let masses = atoms.masses();
    let mut inverse = Vec::with_capacity(masses.len());
    for (i, &m) in masses.iter().enumerate() {
        if !(m > 0.0) {
            return Err(FastAtomsError::dynamics(format!(
                "atom {} has a non-positive mass, so it cannot be integrated",
                i
            )));
        }
        inverse.push(1.0 / m);
    }
    Ok(inverse)
}

fn kick(velocities: &mut [f64], forces: &[f64], inverse_mass: &[f64], factor: f64) {
    for i in 0..inverse_mass.len() {
        let scale = factor * inverse_mass[i];
        velocities[3 * i] += scale * forces[3 * i];
        velocities[3 * i + 1] += scale * forces[3 * i + 1];
        velocities[3 * i + 2] += scale * forces[3 * i + 2];
    }
}

fn drift(atoms: &mut Atoms, velocities: &[f64], factor: f64) -> Result<()> {
    if !atoms.has_constraints() {
        let positions = atoms.positions_mut();
        for (p, &v) in positions.iter_mut().zip(velocities.iter()) {
            *p += factor * v;
        }
        return Ok(());
    }
    let mut moved = atoms.positions().to_vec();
    for (m, &v) in moved.iter_mut().zip(velocities.iter()) {
        *m += factor * v;
    }
    atoms.move_to(&moved)
}

pub trait Integrator: Send + Sync {
    fn name(&self) -> &str;

    fn begin(&mut self, _atoms: &mut Atoms, _context: &DynamicsContext) -> Result<()> {
        Ok(())
    }

    fn step(&mut self, atoms: &mut Atoms, context: &DynamicsContext) -> Result<()>;

    fn adjust_velocities(&mut self, _update: &VelocityUpdate) {}

    fn transform_velocities(&mut self, _transform: &Mat3) {}

    fn is_symplectic(&self) -> bool {
        true
    }

    fn to_string_repr(&self) -> String {
        format!("{}()", self.name())
    }

    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

// ---------------------------------------------------------------------------
// Euler
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct EulerIntegrator;

impl Integrator for EulerIntegrator {
    fn name(&self) -> &str {
        "euler"
    }

    fn step(&mut self, atoms: &mut Atoms, context: &DynamicsContext) -> Result<()> {
        let dt = context.timestep;
        let inverse_mass = inverse_masses(atoms)?;
        let forces = atoms.get_forces()?;
        let mut velocities = atoms.velocities();
        let active_constraints = context.constraints.as_ref().filter(|c| !c.empty());
        let reference = if active_constraints.is_some() {
            atoms.positions().to_vec()
        } else {
            Vec::new()
        };

        drift(atoms, &velocities, dt)?;
        if let Some(c) = active_constraints {
            c.shake(atoms, &reference, Some(&mut velocities), dt)?;
        }
        kick(&mut velocities, &forces, &inverse_mass, dt);
        if let Some(c) = active_constraints {
            c.rattle(atoms, &mut velocities)?;
        }
        atoms.set_velocities(&velocities)
    }

    fn is_symplectic(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Velocity Verlet
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct VelocityVerletIntegrator;

impl Integrator for VelocityVerletIntegrator {
    fn name(&self) -> &str {
        "velocity_verlet"
    }

    fn step(&mut self, atoms: &mut Atoms, context: &DynamicsContext) -> Result<()> {
        let dt = context.timestep;
        let inverse_mass = inverse_masses(atoms)?;
        let mut velocities = atoms.velocities();
        let active_constraints = context.constraints.as_ref().filter(|c| !c.empty());

        let forces_before = atoms.get_forces()?;
        kick(&mut velocities, &forces_before, &inverse_mass, 0.5 * dt);

        let reference = if active_constraints.is_some() {
            atoms.positions().to_vec()
        } else {
            Vec::new()
        };
        drift(atoms, &velocities, dt)?;
        if let Some(c) = active_constraints {
            c.shake(atoms, &reference, Some(&mut velocities), dt)?;
        }

        let forces_after = atoms.get_forces()?;
        kick(&mut velocities, &forces_after, &inverse_mass, 0.5 * dt);

        if let Some(c) = active_constraints {
            c.rattle(atoms, &mut velocities)?;
        }
        atoms.set_velocities(&velocities)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Leapfrog
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct LeapfrogIntegrator {
    half_velocities: Vec<f64>,
    started: bool,
}

impl LeapfrogIntegrator {
    pub fn half_step_velocities(&self) -> &[f64] {
        &self.half_velocities
    }
}

impl Integrator for LeapfrogIntegrator {
    fn name(&self) -> &str {
        "leapfrog"
    }

    fn begin(&mut self, atoms: &mut Atoms, context: &DynamicsContext) -> Result<()> {
        let inverse_mass = inverse_masses(atoms)?;
        self.half_velocities = atoms.velocities();
        let forces = atoms.get_forces()?;
        kick(
            &mut self.half_velocities,
            &forces,
            &inverse_mass,
            -0.5 * context.timestep,
        );
        self.started = true;
        Ok(())
    }

    fn step(&mut self, atoms: &mut Atoms, context: &DynamicsContext) -> Result<()> {
        if !self.started || self.half_velocities.len() != 3 * atoms.size() {
            self.begin(atoms, context)?;
        }

        let dt = context.timestep;
        let inverse_mass = inverse_masses(atoms)?;
        let active_constraints = context.constraints.as_ref().filter(|c| !c.empty());
        let reference = if active_constraints.is_some() {
            atoms.positions().to_vec()
        } else {
            Vec::new()
        };

        let forces = atoms.get_forces()?;
        kick(&mut self.half_velocities, &forces, &inverse_mass, dt);
        drift(atoms, &self.half_velocities, dt)?;
        if let Some(c) = active_constraints {
            c.shake(atoms, &reference, Some(&mut self.half_velocities), dt)?;
        }

        let mut on_step = self.half_velocities.clone();
        let forces_after = atoms.get_forces()?;
        kick(&mut on_step, &forces_after, &inverse_mass, 0.5 * dt);
        if let Some(c) = active_constraints {
            c.rattle(atoms, &mut on_step)?;
        }
        atoms.set_velocities(&on_step)
    }

    fn adjust_velocities(&mut self, update: &VelocityUpdate) {
        if update.is_identity() {
            return;
        }
        let has_shift = update.shift.len() == self.half_velocities.len();
        for (k, hv) in self.half_velocities.iter_mut().enumerate() {
            *hv *= update.factor;
            if has_shift {
                *hv += update.shift[k];
            }
        }
    }

    fn transform_velocities(&mut self, transform: &Mat3) {
        let n = self.half_velocities.len() / 3;
        for i in 0..n {
            let v = Vec3::load(&self.half_velocities[3 * i..3 * i + 3]) * *transform;
            v.store(&mut self.half_velocities[3 * i..3 * i + 3]);
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// BAOAB / g-BAOAB Langevin Integrator (Leimkuhler & Matthews 2013)
// ---------------------------------------------------------------------------

/// Geodesic BAOAB (g-BAOAB) stochastic Langevin integrator achieving O(dt²)
/// configurational sampling accuracy with exact Ornstein–Uhlenbeck velocity
/// updates and SHAKE/RATTLE geodesic projection on constrained manifolds.
#[derive(Clone, Debug)]
pub struct BaoabIntegrator {
    pub temperature_k: f64,
    /// Friction coefficient in internal time units (`1 / t_internal`).
    pub friction: f64,
    rng_state: u64,
    spare_normal: Option<f64>,
}

impl Default for BaoabIntegrator {
    fn default() -> Self {
        Self::new(300.0, 0.01 / crate::core::units::fs, 42)
    }
}

impl BaoabIntegrator {
    pub fn new(temperature_k: f64, friction_internal: f64, seed: u64) -> Self {
        Self {
            temperature_k: temperature_k.max(0.0),
            friction: friction_internal.max(0.0),
            rng_state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
            spare_normal: None,
        }
    }

    fn next_normal(&mut self) -> f64 {
        if let Some(s) = self.spare_normal.take() {
            return s;
        }
        let mut next_u = || -> f64 {
            let mut x = self.rng_state;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.rng_state = x;
            let u = (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / ((1u64 << 53) as f64);
            u.clamp(1e-15, 1.0 - 1e-15)
        };
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }
}

impl Integrator for BaoabIntegrator {
    fn name(&self) -> &str {
        "baoab"
    }

    fn is_symplectic(&self) -> bool {
        false
    }

    fn step(&mut self, atoms: &mut Atoms, context: &DynamicsContext) -> Result<()> {
        let dt = context.timestep;
        let half = 0.5 * dt;
        let inverse_mass = inverse_masses(atoms)?;
        let mut velocities = atoms.velocities();
        let active_constraints = context.constraints.as_ref().filter(|c| !c.empty());

        // B (half kick)
        let forces_before = atoms.get_forces()?;
        kick(&mut velocities, &forces_before, &inverse_mass, half);
        if let Some(c) = active_constraints {
            c.rattle(atoms, &mut velocities)?;
        }

        // A (first half drift + geodesic SHAKE/RATTLE)
        let ref1 = if active_constraints.is_some() {
            atoms.positions().to_vec()
        } else {
            Vec::new()
        };
        drift(atoms, &velocities, half)?;
        if let Some(c) = active_constraints {
            c.shake(atoms, &ref1, Some(&mut velocities), half)?;
            c.rattle(atoms, &mut velocities)?;
        }

        // O (exact Ornstein–Uhlenbeck stochastic velocity update)
        let gamma = self.friction.max(0.0);
        let c1 = (-gamma * dt).exp();
        let c2 = (1.0 - c1 * c1).max(0.0).sqrt();
        let kbt = crate::core::units::kB * self.temperature_k;
        for i in 0..inverse_mass.len() {
            let sigma = (kbt * inverse_mass[i]).sqrt();
            for a in 0..3 {
                let xi = self.next_normal();
                velocities[3 * i + a] = c1 * velocities[3 * i + a] + c2 * sigma * xi;
            }
        }
        if let Some(c) = active_constraints {
            c.rattle(atoms, &mut velocities)?;
        }

        // A (second half drift + geodesic SHAKE/RATTLE)
        let ref2 = if active_constraints.is_some() {
            atoms.positions().to_vec()
        } else {
            Vec::new()
        };
        drift(atoms, &velocities, half)?;
        if let Some(c) = active_constraints {
            c.shake(atoms, &ref2, Some(&mut velocities), half)?;
            c.rattle(atoms, &mut velocities)?;
        }

        // B (second half kick at updated positions)
        let forces_after = atoms.get_forces()?;
        kick(&mut velocities, &forces_after, &inverse_mass, half);
        if let Some(c) = active_constraints {
            c.rattle(atoms, &mut velocities)?;
        }
        atoms.set_velocities(&velocities)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

pub fn make_integrator(name: &str) -> Result<Arc<Mutex<dyn Integrator>>> {
    let key = canonical_key(name);
    match key.as_str() {
        "" | "velocityverlet" | "verlet" | "vv" => {
            Ok(Arc::new(Mutex::new(VelocityVerletIntegrator)))
        }
        "euler" => Ok(Arc::new(Mutex::new(EulerIntegrator))),
        "leapfrog" | "lf" => Ok(Arc::new(Mutex::new(LeapfrogIntegrator::default()))),
        "baoab" | "gbaoab" => Ok(Arc::new(Mutex::new(BaoabIntegrator::default()))),
        _ => Err(FastAtomsError::dynamics(format!(
            "unknown integrator '{}'; use euler, velocity_verlet, leapfrog or baoab",
            name
        ))),
    }
}

pub fn integrator_names() -> Vec<String> {
    vec![
        "baoab".to_string(),
        "euler".to_string(),
        "leapfrog".to_string(),
        "velocity_verlet".to_string(),
    ]
}
