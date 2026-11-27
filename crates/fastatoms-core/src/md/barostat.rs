use std::any::Any;
use std::sync::{Arc, Mutex};

use crate::core::atoms::Atoms;
use crate::core::units;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::md::types_velocity::{instantaneous_pressure, total_stress, DynamicsContext};
use crate::util::text::{canonical_key, format_general};

fn normalize_parameters(parameters: Value) -> Result<Value> {
    if parameters.is_null() {
        Ok(Value::empty_map())
    } else if parameters.is_map() {
        Ok(parameters)
    } else {
        Err(FastAtomsError::dynamics(format!(
            "barostat parameters must be a mapping, got {}",
            parameters.type_name()
        )))
    }
}

#[inline]
fn find_param<'a>(params: &'a Value, key: &str) -> &'a Value {
    params.find(key).unwrap_or_else(|| Value::null())
}

fn isotropic_part(m: &Mat3) -> Mat3 {
    let average = (m[(0, 0)] + m[(1, 1)] + m[(2, 2)]) / 3.0;
    Mat3::diagonal(average, average, average)
}

fn deform_atoms(atoms: &mut Atoms, deformation: &Mat3) -> Result<()> {
    let new_matrix = *atoms.cell().matrix() * *deformation;
    atoms.set_cell_matrix(new_matrix, true)
}

fn require_periodic(atoms: &Atoms, name: &str) -> Result<()> {
    if !atoms.cell().is_invertible() {
        return Err(FastAtomsError::dynamics(format!(
            "{} barostat: the structure needs a full 3x3 cell before its pressure can be controlled",
            name
        )));
    }
    if !atoms.cell().any_pbc() {
        return Err(FastAtomsError::dynamics(format!(
            "{} barostat: the structure needs periodic boundary conditions",
            name
        )));
    }
    Ok(())
}

pub trait Barostat: Send + Sync {
    fn name(&self) -> &str;

    fn begin(&mut self, _atoms: &Atoms, _context: &DynamicsContext) -> Result<()> {
        Ok(())
    }

    fn kick(&mut self, _atoms: &mut Atoms, _dt: f64, _context: &DynamicsContext) -> Result<()> {
        Ok(())
    }

    fn deform_cell(
        &mut self,
        atoms: &mut Atoms,
        dt: f64,
        context: &DynamicsContext,
    ) -> Result<Mat3>;

    fn conserved_energy(&self, _atoms: &Atoms, _context: &DynamicsContext) -> Result<f64> {
        Ok(0.0)
    }

    fn samples_isobaric(&self) -> bool {
        true
    }

    fn parameters(&self) -> &Value;

    fn time_constant_fs(&self) -> Result<f64> {
        let mut value = find_param(self.parameters(), "tau").value_or_f64(0.0)?;
        if value <= 0.0 {
            value = find_param(self.parameters(), "time_constant").value_or_f64(0.0)?;
        }
        if value <= 0.0 {
            value = 1000.0;
        }
        Ok(value)
    }

    fn is_isotropic(&self) -> Result<bool> {
        find_param(self.parameters(), "isotropic").value_or_bool(true)
    }

    fn to_string_repr(&self) -> String {
        let tau = self.time_constant_fs().unwrap_or(1000.0);
        let iso = self.is_isotropic().unwrap_or(true);
        format!(
            "{}(tau={} fs{})",
            self.name(),
            format_general(tau, 4),
            if iso { ", isotropic" } else { ", full cell" }
        )
    }

    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

// ---------------------------------------------------------------------------
// Berendsen
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BerendsenBarostat {
    parameters: Value,
}

impl BerendsenBarostat {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            parameters: normalize_parameters(parameters)?,
        })
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::dynamics(format!("{} barostat: {}", self.name(), message))
    }

    pub fn compressibility(&self) -> Result<f64> {
        let value = find_param(&self.parameters, "compressibility").value_or_f64(0.1)?;
        if !(value > 0.0) {
            return Err(self.fail("'compressibility' must be positive (units of 1/GPa)"));
        }
        Ok(value)
    }
}

impl Barostat for BerendsenBarostat {
    fn name(&self) -> &str {
        "berendsen"
    }

    fn deform_cell(
        &mut self,
        atoms: &mut Atoms,
        dt: f64,
        context: &DynamicsContext,
    ) -> Result<Mat3> {
        require_periodic(atoms, self.name())?;

        let tau = self.time_constant_fs()? * units::fs;
        let kappa = self.compressibility()? / units::GPa;
        let limit = find_param(&self.parameters, "max_strain").value_or_f64(0.01)?;

        let deformation = if self.is_isotropic()? {
            let pressure = instantaneous_pressure(atoms)?;
            let mu = (1.0 - kappa * (dt / tau) * (context.pressure - pressure))
                .cbrt()
                .clamp(1.0 - limit, 1.0 + limit);
            Mat3::diagonal(mu, mu, mu)
        } else {
            let stress = total_stress(atoms)?;
            let mut m = Mat3::identity();
            for k in 0..3 {
                let pressure = -stress[(k, k)];
                let mu = (1.0 - kappa * (dt / tau) * (context.pressure - pressure))
                    .cbrt()
                    .clamp(1.0 - limit, 1.0 + limit);
                m[(k, k)] = mu;
            }
            m
        };

        deform_atoms(atoms, &deformation)?;
        Ok(Mat3::identity())
    }

    fn samples_isobaric(&self) -> bool {
        false
    }

    fn parameters(&self) -> &Value {
        &self.parameters
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// Parrinello-Rahman
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ParrinelloRahmanBarostat {
    parameters: Value,
    strain_rate: Mat3,
}

impl ParrinelloRahmanBarostat {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            parameters: normalize_parameters(parameters)?,
            strain_rate: Mat3::default(),
        })
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::dynamics(format!("{} barostat: {}", self.name(), message))
    }

    pub fn strain_rate(&self) -> &Mat3 {
        &self.strain_rate
    }

    pub fn mass(&self, context: &DynamicsContext) -> Result<f64> {
        let given = find_param(&self.parameters, "mass").value_or_f64(0.0)?;
        if given > 0.0 {
            return Ok(given);
        }
        let tau = self.time_constant_fs()? * units::fs;
        let temperature = if context.temperature > 0.0 {
            context.temperature
        } else {
            300.0
        };
        Ok(((context.degrees_of_freedom as f64) + 3.0) * units::kB * temperature * tau * tau)
    }
}

impl Barostat for ParrinelloRahmanBarostat {
    fn name(&self) -> &str {
        "parrinello_rahman"
    }

    fn begin(&mut self, atoms: &Atoms, _context: &DynamicsContext) -> Result<()> {
        require_periodic(atoms, self.name())?;
        self.strain_rate = Mat3::default();
        Ok(())
    }

    fn kick(&mut self, atoms: &mut Atoms, dt: f64, context: &DynamicsContext) -> Result<()> {
        require_periodic(atoms, self.name())?;

        let w = self.mass(context)?;
        if !(w > 0.0) {
            return Err(self.fail("the barostat mass must be positive"));
        }

        let stress = total_stress(atoms)?;
        let volume = atoms.volume();
        let mut driving = Mat3::default();
        for a in 0..3 {
            for b in 0..3 {
                let external = if a == b { context.pressure } else { 0.0 };
                driving[(a, b)] = (-stress[(a, b)] - external) * volume / w;
            }
        }
        let iso = self.is_isotropic()?;
        if iso {
            driving = isotropic_part(&driving);
        }

        for k in 0..9 {
            self.strain_rate.m[k] += driving.m[k] * dt;
        }
        if iso {
            self.strain_rate = isotropic_part(&self.strain_rate);
        }
        Ok(())
    }

    fn deform_cell(
        &mut self,
        atoms: &mut Atoms,
        dt: f64,
        _context: &DynamicsContext,
    ) -> Result<Mat3> {
        require_periodic(atoms, self.name())?;

        let mut deformation = Mat3::identity();
        let mut velocity_transform = Mat3::identity();
        for a in 0..3 {
            for b in 0..3 {
                deformation[(a, b)] += self.strain_rate[(a, b)] * dt;
                velocity_transform[(a, b)] -= self.strain_rate[(a, b)] * dt;
            }
        }

        if !(deformation.determinant() > 0.0) {
            return Err(self.fail(
                "the cell collapsed; the barostat mass or timestep is too small",
            ));
        }

        deform_atoms(atoms, &deformation)?;

        let mut velocities = atoms.velocities();
        for i in 0..atoms.size() {
            let v = Vec3::load(&velocities[3 * i..3 * i + 3]) * velocity_transform;
            v.store(&mut velocities[3 * i..3 * i + 3]);
        }
        atoms.set_velocities(&velocities)?;

        Ok(velocity_transform)
    }

    fn conserved_energy(&self, atoms: &Atoms, context: &DynamicsContext) -> Result<f64> {
        let w = self.mass(context)?;
        let kinetic: f64 = self.strain_rate.m.iter().map(|&v| v * v).sum();
        Ok(0.5 * w * kinetic + context.pressure * atoms.volume())
    }

    fn parameters(&self) -> &Value {
        &self.parameters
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

pub fn make_barostat(name: &str, parameters: Value) -> Result<Option<Arc<Mutex<dyn Barostat>>>> {
    let key = canonical_key(name);
    match key.as_str() {
        "" | "none" | "off" | "nvt" | "nve" => Ok(None),
        "berendsen" => Ok(Some(Arc::new(Mutex::new(BerendsenBarostat::new(
            parameters,
        )?)))),
        "parrinellorahman" | "pr" | "npt" => Ok(Some(Arc::new(Mutex::new(
            ParrinelloRahmanBarostat::new(parameters)?,
        )))),
        _ => Err(FastAtomsError::dynamics(format!(
            "unknown barostat '{}'; use berendsen or parrinello_rahman",
            name
        ))),
    }
}

pub fn barostat_names() -> Vec<String> {
    vec!["berendsen".to_string(), "parrinello_rahman".to_string()]
}
