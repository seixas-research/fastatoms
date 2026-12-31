use std::any::Any;
use std::sync::{Arc, Mutex};

use rand::RngCore;
use rand_distr::{Distribution, StandardNormal};
use rand_mt::Mt64;

use crate::core::atoms::Atoms;
use crate::core::units;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::md::types_velocity::{instantaneous_pressure, total_stress, DynamicsContext};
use crate::util::text::{canonical_key, format_general};

/// Exact 3×3 matrix exponential `exp(M)` via scaling-and-squaring with a
/// 10-term Taylor series. Guarantees `det(exp(M)) = exp(tr(M)) > 0`.
pub(crate) fn mat3_exp(m: &Mat3) -> Mat3 {
    let mut inf_norm = 0.0_f64;
    for r in 0..3 {
        let row_sum = m[(r, 0)].abs() + m[(r, 1)].abs() + m[(r, 2)].abs();
        inf_norm = inf_norm.max(row_sum);
    }
    let s = if inf_norm > 0.25 {
        (inf_norm * 4.0).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let scale = 0.5_f64.powi(s as i32);
    let a = *m * scale;

    let mut result = Mat3::identity();
    let mut term = Mat3::identity();
    for k in 1..=12 {
        term = (term * a) * (1.0 / (k as f64));
        for idx in 0..9 {
            result.m[idx] += term.m[idx];
        }
    }
    for _ in 0..s {
        result = result * result;
    }
    result
}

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

fn stress_with_constraints(atoms: &mut Atoms, context: &DynamicsContext) -> Result<Mat3> {
    let mut s = total_stress(atoms)?;
    if let Some(ref c) = context.constraints {
        if !c.empty() {
            let vol = atoms.volume();
            if vol > 0.0 {
                let sc = c.constraint_stress(vol);
                for k in 0..9 {
                    s.m[k] += sc.m[k];
                }
            }
        }
    }
    Ok(s)
}

fn pressure_with_constraints(atoms: &mut Atoms, context: &DynamicsContext) -> Result<f64> {
    if context.constraints.as_ref().is_some_and(|c| !c.empty()) {
        let s = stress_with_constraints(atoms, context)?;
        Ok(-(s[(0, 0)] + s[(1, 1)] + s[(2, 2)]) / 3.0)
    } else {
        instantaneous_pressure(atoms)
    }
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

    /// True when `deform_cell()` queries instantaneous stress/pressure directly
    /// (Berendsen, C-rescale) rather than evolving an extended barostat momentum
    /// (Parrinello-Rahman). Used by `Dynamics::step` to avoid redundant force/stress
    /// evaluations.
    fn uses_stress_in_deform(&self) -> bool {
        false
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
            let pressure = pressure_with_constraints(atoms, context)?;
            let mu = (1.0 - kappa * (dt / tau) * (context.pressure - pressure))
                .max(0.1)
                .cbrt()
                .clamp(1.0 - limit, 1.0 + limit);
            Mat3::diagonal(mu, mu, mu)
        } else {
            let stress = stress_with_constraints(atoms, context)?;
            let factor = kappa * (dt / (3.0 * tau));
            let mut m = Mat3::identity();
            for a in 0..3 {
                for b in 0..3 {
                    let ext = if a == b { context.pressure } else { 0.0 };
                    // Symmetric Berendsen full-cell strain including shear stress components.
                    let delta = -factor * (ext + stress[(a, b)]);
                    let clamped = delta.clamp(-limit, limit);
                    m[(a, b)] += clamped;
                }
            }
            m
        };

        deform_atoms(atoms, &deformation)?;
        Ok(Mat3::identity())
    }

    fn samples_isobaric(&self) -> bool {
        false
    }

    fn uses_stress_in_deform(&self) -> bool {
        true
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

        let stress = stress_with_constraints(atoms, context)?;
        let volume = atoms.volume();
        let dof = (context.degrees_of_freedom as f64).max(1.0);
        // Martyna-Tobias-Klein (1994) exact NPT correction term: (2 K / N_f) I
        let mtk_diag = 2.0 * atoms.kinetic_energy() / dof;
        let mut driving = Mat3::default();
        for a in 0..3 {
            for b in 0..3 {
                let external = if a == b { context.pressure } else { 0.0 };
                let mtk = if a == b { mtk_diag } else { 0.0 };
                driving[(a, b)] = ((-stress[(a, b)] - external) * volume + mtk) / w;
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
        context: &DynamicsContext,
    ) -> Result<Mat3> {
        require_periodic(atoms, self.name())?;

        // Exact matrix exponential exp(±v_g dt) guarantees det > 0 and time reversibility.
        let scaled_pos = self.strain_rate * dt;
        let deformation = mat3_exp(&scaled_pos);
        let dof = (context.degrees_of_freedom as f64).max(1.0);
        let mtk_vel_scale = 1.0 + 3.0 / dof;
        let scaled_vel = self.strain_rate * (-mtk_vel_scale * dt);
        let velocity_transform = mat3_exp(&scaled_vel);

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
// C-rescale (Bernetti & Bussi 2020 stochastic cell rescaling)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct CRescaleBarostat {
    parameters: Value,
    generator: Mt64,
}

impl CRescaleBarostat {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            parameters: normalize_parameters(parameters)?,
            generator: Mt64::new(0),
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

impl Barostat for CRescaleBarostat {
    fn name(&self) -> &str {
        "c_rescale"
    }

    fn begin(&mut self, atoms: &Atoms, _context: &DynamicsContext) -> Result<()> {
        require_periodic(atoms, self.name())?;
        let seed = find_param(&self.parameters, "seed").value_or_i64(0)?;
        let seed_u64 = if seed != 0 {
            seed as u64
        } else {
            rand::thread_rng().next_u64()
        };
        self.generator = Mt64::new(seed_u64);
        Ok(())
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
        let limit = find_param(&self.parameters, "max_strain").value_or_f64(0.05)?;
        let volume = atoms.volume();
        let temperature = if context.temperature > 0.0 {
            context.temperature
        } else {
            300.0
        };
        let kt = units::kB * temperature;

        // Bernetti & Bussi (2020) JCP 153, 114107 Eq. (6):
        // d(ln V) = -(kappa_T / tau_p) (P_ext - P) dt + sqrt(2 k_B T kappa_T / (V tau_p)) dW
        let pressure = pressure_with_constraints(atoms, context)?;
        let drift = -(kappa / tau) * (context.pressure - pressure) * dt;
        let noise_std = (2.0 * kt * kappa * dt / (volume * tau)).max(0.0).sqrt();
        let z: f64 = StandardNormal.sample(&mut self.generator);
        let d_ln_v = (drift + noise_std * z).clamp(-3.0 * limit, 3.0 * limit);
        let mu = (d_ln_v / 3.0).exp();
        let inv_mu = (-d_ln_v / 3.0).exp();

        let deformation = Mat3::diagonal(mu, mu, mu);
        let velocity_transform = Mat3::diagonal(inv_mu, inv_mu, inv_mu);

        deform_atoms(atoms, &deformation)?;
        let mut velocities = atoms.velocities();
        for v in &mut velocities {
            *v *= inv_mu;
        }
        atoms.set_velocities(&velocities)?;
        Ok(velocity_transform)
    }

    fn conserved_energy(&self, atoms: &Atoms, context: &DynamicsContext) -> Result<f64> {
        Ok(context.pressure * atoms.volume())
    }

    fn uses_stress_in_deform(&self) -> bool {
        true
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
        "crescale" | "bernettibussi" => Ok(Some(Arc::new(Mutex::new(CRescaleBarostat::new(
            parameters,
        )?)))),
        "parrinellorahman" | "pr" | "npt" => Ok(Some(Arc::new(Mutex::new(
            ParrinelloRahmanBarostat::new(parameters)?,
        )))),
        _ => Err(FastAtomsError::dynamics(format!(
            "unknown barostat '{}'; use berendsen, c_rescale or parrinello_rahman",
            name
        ))),
    }
}

pub fn barostat_names() -> Vec<String> {
    vec![
        "berendsen".to_string(),
        "c_rescale".to_string(),
        "parrinello_rahman".to_string(),
    ]
}
