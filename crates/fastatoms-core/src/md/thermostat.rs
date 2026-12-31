use std::any::Any;
use std::sync::{Arc, Mutex};

use rand::RngCore;
use rand_distr::{Distribution, Gamma, StandardNormal};
use rand_mt::Mt64;

use crate::core::atoms::Atoms;
use crate::core::units;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::md::types_velocity::{DynamicsContext, VelocityUpdate};
use crate::util::text::{canonical_key, format_general};

fn scale_velocities(atoms: &mut Atoms, factor: f64) -> Result<()> {
    if factor == 1.0 {
        return Ok(());
    }
    let mut momenta = atoms.momenta();
    for value in &mut momenta {
        *value *= factor;
    }
    atoms.set_momenta(&momenta)
}

fn normalize_parameters(parameters: Value) -> Result<Value> {
    if parameters.is_null() {
        Ok(Value::empty_map())
    } else if parameters.is_map() {
        Ok(parameters)
    } else {
        Err(FastAtomsError::dynamics(format!(
            "thermostat parameters must be a mapping, got {}",
            parameters.type_name()
        )))
    }
}

pub trait Thermostat: Send + Sync {
    fn name(&self) -> &str;

    fn begin(&mut self, _atoms: &Atoms, _context: &DynamicsContext) -> Result<()> {
        Ok(())
    }

    fn apply(
        &mut self,
        atoms: &mut Atoms,
        dt: f64,
        context: &DynamicsContext,
    ) -> Result<VelocityUpdate>;

    fn conserved_energy(&self, _context: &DynamicsContext) -> Result<f64> {
        Ok(0.0)
    }

    fn samples_canonical(&self) -> bool {
        true
    }

    fn parameters(&self) -> &Value;

    fn time_constant_fs(&self) -> Result<f64> {
        let mut value = find_param(self.parameters(), "tau").value_or_f64(0.0)?;
        if value <= 0.0 {
            value = find_param(self.parameters(), "time_constant").value_or_f64(0.0)?;
        }
        if value <= 0.0 {
            value = 100.0;
        }
        Ok(value)
    }

    fn to_string_repr(&self) -> String {
        let tau = self.time_constant_fs().unwrap_or(100.0);
        format!("{}(tau={} fs)", self.name(), format_general(tau, 4))
    }

    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

#[inline]
fn find_param<'a>(params: &'a Value, key: &str) -> &'a Value {
    params.find(key).unwrap_or_else(|| Value::null())
}

// ---------------------------------------------------------------------------
// Berendsen
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct BerendsenThermostat {
    parameters: Value,
}

impl BerendsenThermostat {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            parameters: normalize_parameters(parameters)?,
        })
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::dynamics(format!("{} thermostat: {}", self.name(), message))
    }
}

impl Thermostat for BerendsenThermostat {
    fn name(&self) -> &str {
        "berendsen"
    }

    fn apply(
        &mut self,
        atoms: &mut Atoms,
        dt: f64,
        context: &DynamicsContext,
    ) -> Result<VelocityUpdate> {
        let target = context.temperature;
        if !(target > 0.0) {
            return Err(self.fail("a target temperature is required"));
        }
        let current = atoms.temperature(Some(context.degrees_of_freedom));
        if !(current > 0.0) {
            return Ok(VelocityUpdate::default());
        }

        let tau = self.time_constant_fs()? * units::fs;
        let radicand = (1.0 + (dt / tau) * (target / current - 1.0)).max(0.0);
        let mut factor = radicand.sqrt();

        let limit = find_param(&self.parameters, "max_scale").value_or_f64(1.25)?;
        factor = factor.clamp(1.0 / limit, limit);

        scale_velocities(atoms, factor)?;
        Ok(VelocityUpdate {
            factor,
            shift: Vec::new(),
        })
    }

    fn samples_canonical(&self) -> bool {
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
// Nose
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct NoseThermostat {
    parameters: Value,
    eta: f64,
    friction: f64,
}

impl NoseThermostat {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            parameters: normalize_parameters(parameters)?,
            eta: 0.0,
            friction: 0.0,
        })
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::dynamics(format!("{} thermostat: {}", self.name(), message))
    }

    pub fn s(&self) -> f64 {
        self.eta.exp()
    }

    pub fn eta(&self) -> f64 {
        self.eta
    }

    pub fn friction(&self) -> f64 {
        self.friction
    }

    pub fn mass(&self, context: &DynamicsContext) -> Result<f64> {
        let given = find_param(&self.parameters, "mass").value_or_f64(0.0)?;
        if given > 0.0 {
            return Ok(given);
        }
        let tau = self.time_constant_fs()? * units::fs;
        let g = (context.degrees_of_freedom as f64).max(1.0);
        Ok(g * units::kB * context.temperature * tau * tau)
    }
}

impl Thermostat for NoseThermostat {
    fn name(&self) -> &str {
        "nose"
    }

    fn begin(&mut self, _atoms: &Atoms, _context: &DynamicsContext) -> Result<()> {
        self.eta = 0.0;
        self.friction = 0.0;
        Ok(())
    }

    fn apply(
        &mut self,
        atoms: &mut Atoms,
        dt: f64,
        context: &DynamicsContext,
    ) -> Result<VelocityUpdate> {
        if !(context.temperature > 0.0) {
            return Err(self.fail("a target temperature is required"));
        }
        let q = self.mass(context)?;
        if !(q > 0.0) {
            return Err(self.fail("the thermostat mass must be positive"));
        }

        let g = (context.degrees_of_freedom as f64).max(1.0);
        let target = g * units::kB * context.temperature;

        let mut kinetic = atoms.kinetic_energy();
        self.friction += 0.5 * dt * (2.0 * kinetic - target) / q;

        let factor = (-self.friction * dt).exp();
        scale_velocities(atoms, factor)?;
        kinetic *= factor * factor;

        // Track eta = ln(s) directly to avoid exponential overflow/underflow.
        self.eta += self.friction * dt;
        self.friction += 0.5 * dt * (2.0 * kinetic - target) / q;
        Ok(VelocityUpdate {
            factor,
            shift: Vec::new(),
        })
    }

    fn conserved_energy(&self, context: &DynamicsContext) -> Result<f64> {
        let q = self.mass(context)?;
        let g = (context.degrees_of_freedom as f64).max(1.0);
        Ok(0.5 * q * self.friction * self.friction + g * units::kB * context.temperature * self.eta)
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
// Nose-Hoover (with chains)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct NoseHooverThermostat {
    parameters: Value,
    friction: Vec<f64>,
    position: Vec<f64>,
}

impl NoseHooverThermostat {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            parameters: normalize_parameters(parameters)?,
            friction: Vec::new(),
            position: Vec::new(),
        })
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::dynamics(format!("{} thermostat: {}", self.name(), message))
    }

    pub fn chain_length(&self) -> Result<usize> {
        let value = find_param(&self.parameters, "chain_length").value_or_i64(1)?;
        if value < 1 {
            return Err(self.fail("'chain_length' must be at least 1"));
        }
        Ok(value as usize)
    }

    pub fn friction(&self) -> &[f64] {
        &self.friction
    }

    pub fn masses(&self, context: &DynamicsContext) -> Result<Vec<f64>> {
        let length = self.chain_length()?;
        let tau = self.time_constant_fs()? * units::fs;
        let kt = units::kB * context.temperature;

        let mut q = vec![kt * tau * tau; length];
        q[0] = (context.degrees_of_freedom as f64) * kt * tau * tau;

        let given = find_param(&self.parameters, "mass").value_or_f64(0.0)?;
        if given > 0.0 {
            let dof = (context.degrees_of_freedom as f64).max(1.0);
            q[0] = given;
            let chain_q = (given / dof).max(1e-12);
            for slot in q.iter_mut().skip(1) {
                *slot = chain_q;
            }
        }
        Ok(q)
    }
}

impl Thermostat for NoseHooverThermostat {
    fn name(&self) -> &str {
        "nose_hoover"
    }

    fn begin(&mut self, _atoms: &Atoms, _context: &DynamicsContext) -> Result<()> {
        let m = self.chain_length()?;
        self.friction = vec![0.0; m];
        self.position = vec![0.0; m];
        Ok(())
    }

    fn apply(
        &mut self,
        atoms: &mut Atoms,
        dt: f64,
        context: &DynamicsContext,
    ) -> Result<VelocityUpdate> {
        if !(context.temperature > 0.0) {
            return Err(self.fail("a target temperature is required"));
        }
        let m = self.chain_length()?;
        if self.friction.len() != m {
            self.begin(atoms, context)?;
        }

        let q = self.masses(context)?;
        for &value in &q {
            if !(value > 0.0) {
                return Err(self.fail("the thermostat masses must be positive"));
            }
        }

        let kt = units::kB * context.temperature;
        let target = (context.degrees_of_freedom as f64) * kt;
        let n_steps = find_param(&self.parameters, "n_steps")
            .value_or_i64(1)?
            .max(1) as usize;
        // 3rd-order Yoshida-Suzuki weights (Martyna-Tuckerman-Tobias-Klein 1996)
        let ys_w1 = 1.0 / (2.0 - 2.0_f64.cbrt());
        let ys_weights = [ys_w1, 1.0 - 2.0 * ys_w1, ys_w1];

        let mut kinetic = atoms.kinetic_energy();
        let mut total_factor = 1.0;
        let mut g = vec![0.0; m];

        let refresh_forces = |current_kinetic: f64, friction: &[f64], g: &mut [f64]| {
            g[0] = (2.0 * current_kinetic - target) / q[0];
            for j in 1..m {
                g[j] = (q[j - 1] * friction[j - 1] * friction[j - 1] - kt) / q[j];
            }
        };

        let sub_dt_base = dt / (n_steps as f64);
        for _ in 0..n_steps {
            for &w in &ys_weights {
                let sub_dt = sub_dt_base * w;
                let half = 0.5 * sub_dt;

                // inward sweep
                refresh_forces(kinetic, &self.friction, &mut g);
                self.friction[m - 1] += g[m - 1] * half;
                for j in (0..m - 1).rev() {
                    let damping = (-self.friction[j + 1] * 0.25 * sub_dt).exp();
                    self.friction[j] = (self.friction[j] * damping + g[j] * half) * damping;
                }

                // physical velocities
                let factor = (-self.friction[0] * sub_dt).exp();
                total_factor *= factor;
                kinetic *= factor * factor;
                for j in 0..m {
                    self.position[j] += self.friction[j] * sub_dt;
                }

                // outward sweep
                refresh_forces(kinetic, &self.friction, &mut g);
                for j in 0..(m - 1) {
                    let damping = (-self.friction[j + 1] * 0.25 * sub_dt).exp();
                    self.friction[j] = (self.friction[j] * damping + g[j] * half) * damping;
                    g[j + 1] = (q[j] * self.friction[j] * self.friction[j] - kt) / q[j + 1];
                }
                self.friction[m - 1] += g[m - 1] * half;
            }
        }
        scale_velocities(atoms, total_factor)?;

        Ok(VelocityUpdate {
            factor: total_factor,
            shift: Vec::new(),
        })
    }

    fn conserved_energy(&self, context: &DynamicsContext) -> Result<f64> {
        if self.friction.is_empty() {
            return Ok(0.0);
        }
        let q = self.masses(context)?;
        let kt = units::kB * context.temperature;

        let mut energy = 0.0;
        for j in 0..self.friction.len() {
            energy += 0.5 * q[j] * self.friction[j] * self.friction[j];
        }
        energy += (context.degrees_of_freedom as f64) * kt * self.position[0];
        for j in 1..self.position.len() {
            energy += kt * self.position[j];
        }
        Ok(energy)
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
// Langevin
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LangevinThermostat {
    parameters: Value,
    generator: Mt64,
    heat: f64,
}

impl LangevinThermostat {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            parameters: normalize_parameters(parameters)?,
            generator: Mt64::new(0),
            heat: 0.0,
        })
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::dynamics(format!("{} thermostat: {}", self.name(), message))
    }

    pub fn friction(&self) -> Result<f64> {
        let given = find_param(&self.parameters, "friction").value_or_f64(0.0)?;
        if given > 0.0 {
            return Ok(given);
        }
        Ok(1.0 / self.time_constant_fs()?)
    }

    pub fn heat(&self) -> f64 {
        self.heat
    }
}

impl Thermostat for LangevinThermostat {
    fn name(&self) -> &str {
        "langevin"
    }

    fn begin(&mut self, _atoms: &Atoms, _context: &DynamicsContext) -> Result<()> {
        let seed = find_param(&self.parameters, "seed").value_or_i64(0)?;
        let seed_u64 = if seed != 0 {
            seed as u64
        } else {
            rand::thread_rng().next_u64()
        };
        self.generator = Mt64::new(seed_u64);
        self.heat = 0.0;
        Ok(())
    }

    fn apply(
        &mut self,
        atoms: &mut Atoms,
        dt: f64,
        context: &DynamicsContext,
    ) -> Result<VelocityUpdate> {
        if !(context.temperature > 0.0) {
            return Err(self.fail("a target temperature is required"));
        }
        let gamma = self.friction()? / units::fs;
        if !(gamma > 0.0) {
            return Err(self.fail("'friction' must be positive"));
        }

        let c1 = (-gamma * dt).exp();
        let c2 = (1.0 - c1 * c1).max(0.0).sqrt();

        let before = atoms.velocities();
        let masses = atoms.masses();
        let kinetic_before = atoms.kinetic_energy();

        let mut after = vec![0.0; before.len()];
        for i in 0..atoms.size() {
            if !(masses[i] > 0.0) {
                return Err(self.fail(&format!("atom {} has a non-positive mass", i)));
            }
            let width = c2 * (units::kB * context.temperature / masses[i]).sqrt();
            for k in 0..3 {
                let z: f64 = StandardNormal.sample(&mut self.generator);
                after[3 * i + k] = c1 * before[3 * i + k] + width * z;
            }
        }
        atoms.set_velocities(&after)?;

        if context.fix_center_of_mass {
            atoms.zero_center_of_mass_momentum();
            after = atoms.velocities();
        }

        self.heat -= atoms.kinetic_energy() - kinetic_before;

        let shift = after
            .iter()
            .zip(before.iter())
            .map(|(&a, &b)| a - c1 * b)
            .collect();
        Ok(VelocityUpdate { factor: c1, shift })
    }

    fn conserved_energy(&self, _context: &DynamicsContext) -> Result<f64> {
        Ok(self.heat)
    }

    fn parameters(&self) -> &Value {
        &self.parameters
    }

    fn to_string_repr(&self) -> String {
        let gamma = self.friction().unwrap_or(0.01);
        format!("{}(friction={} /fs)", self.name(), format_general(gamma, 4))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

// ---------------------------------------------------------------------------
// CSVR (Bussi-Donadio-Parrinello 2007 canonical velocity rescaling)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct CsvrThermostat {
    parameters: Value,
    generator: Mt64,
    heat: f64,
}

impl CsvrThermostat {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            parameters: normalize_parameters(parameters)?,
            generator: Mt64::new(0),
            heat: 0.0,
        })
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::dynamics(format!("{} thermostat: {}", self.name(), message))
    }

    pub fn heat(&self) -> f64 {
        self.heat
    }
}

impl Thermostat for CsvrThermostat {
    fn name(&self) -> &str {
        "csvr"
    }

    fn begin(&mut self, _atoms: &Atoms, _context: &DynamicsContext) -> Result<()> {
        let seed = find_param(&self.parameters, "seed").value_or_i64(0)?;
        let seed_u64 = if seed != 0 {
            seed as u64
        } else {
            rand::thread_rng().next_u64()
        };
        self.generator = Mt64::new(seed_u64);
        self.heat = 0.0;
        Ok(())
    }

    fn apply(
        &mut self,
        atoms: &mut Atoms,
        dt: f64,
        context: &DynamicsContext,
    ) -> Result<VelocityUpdate> {
        if !(context.temperature > 0.0) {
            return Err(self.fail("a target temperature is required"));
        }
        let dof = context.degrees_of_freedom.max(1) as usize;
        let tau = self.time_constant_fs()? * units::fs;
        let c = (-dt / tau).exp();
        let k_target = 0.5 * (dof as f64) * units::kB * context.temperature;
        let k_before = atoms.kinetic_energy();

        if !(k_before > 1e-30) {
            // Draw small thermal kick when starting from zero velocities.
            let masses = atoms.masses();
            let mut v = vec![0.0; 3 * atoms.size()];
            let scale = (1.0 - c).max(0.0).sqrt();
            for i in 0..atoms.size() {
                if !(masses[i] > 0.0) {
                    return Err(self.fail(&format!("atom {} has a non-positive mass", i)));
                }
                let sigma = scale * (units::kB * context.temperature / masses[i]).sqrt();
                for a in 0..3 {
                    let z: f64 = StandardNormal.sample(&mut self.generator);
                    v[3 * i + a] = sigma * z;
                }
            }
            atoms.set_velocities(&v)?;
            if context.fix_center_of_mass {
                atoms.zero_center_of_mass_momentum();
            }
            self.heat -= atoms.kinetic_energy() - k_before;
            return Ok(VelocityUpdate {
                factor: 0.0,
                shift: atoms.velocities(),
            });
        }

        // Exact Bussi-Donadio-Parrinello (2007) Eq. (A7):
        // K_new = K * [ c + (1-c) * K_target / (Nf * K) * (R1^2 + S_{Nf-1})
        //             + 2 * R1 * sqrt(c * (1-c) * K_target / (Nf * K)) ]
        let r1: f64 = StandardNormal.sample(&mut self.generator);
        let sum_sq = if dof > 1 {
            let gamma_dist = Gamma::new(0.5 * ((dof - 1) as f64), 2.0)
                .map_err(|e| self.fail(&format!("gamma distribution error: {}", e)))?;
            gamma_dist.sample(&mut self.generator)
        } else {
            0.0
        };
        let ratio = (1.0 - c) * k_target / ((dof as f64) * k_before);
        let alpha2 = (c + ratio * (r1 * r1 + sum_sq) + 2.0 * r1 * (c * ratio).sqrt()).max(0.0);
        let sign = if r1 + (c / ratio.max(1e-300)).sqrt() >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let factor = sign * alpha2.sqrt();

        scale_velocities(atoms, factor)?;
        let k_after = atoms.kinetic_energy();
        self.heat -= k_after - k_before;

        Ok(VelocityUpdate {
            factor,
            shift: Vec::new(),
        })
    }

    fn conserved_energy(&self, _context: &DynamicsContext) -> Result<f64> {
        Ok(self.heat)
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

pub fn make_thermostat(
    name: &str,
    parameters: Value,
) -> Result<Option<Arc<Mutex<dyn Thermostat>>>> {
    let key = canonical_key(name);
    match key.as_str() {
        "" | "none" | "off" | "nve" => Ok(None),
        "berendsen" => Ok(Some(Arc::new(Mutex::new(BerendsenThermostat::new(
            parameters,
        )?)))),
        "csvr" | "bussi" | "vrescale" => {
            Ok(Some(Arc::new(Mutex::new(CsvrThermostat::new(parameters)?))))
        }
        "langevin" => Ok(Some(Arc::new(Mutex::new(LangevinThermostat::new(
            parameters,
        )?)))),
        "nose" => Ok(Some(Arc::new(Mutex::new(NoseThermostat::new(parameters)?)))),
        "nosehoover" | "nh" | "nvt" | "nosehooverchain" | "nhc" => Ok(Some(Arc::new(
            Mutex::new(NoseHooverThermostat::new(parameters)?),
        ))),
        _ => Err(FastAtomsError::dynamics(format!(
            "unknown thermostat '{}'; use berendsen, csvr, langevin, nose or nose_hoover",
            name
        ))),
    }
}

pub fn thermostat_names() -> Vec<String> {
    vec![
        "berendsen".to_string(),
        "csvr".to_string(),
        "langevin".to_string(),
        "nose".to_string(),
        "nose_hoover".to_string(),
    ]
}
