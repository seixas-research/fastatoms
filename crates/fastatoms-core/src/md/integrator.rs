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
        _ => Err(FastAtomsError::dynamics(format!(
            "unknown integrator '{}'; use euler, velocity_verlet or leapfrog",
            name
        ))),
    }
}

pub fn integrator_names() -> Vec<String> {
    vec![
        "euler".to_string(),
        "leapfrog".to_string(),
        "velocity_verlet".to_string(),
    ]
}
