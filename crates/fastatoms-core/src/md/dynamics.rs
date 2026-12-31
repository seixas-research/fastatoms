use std::fmt;
use std::sync::{Arc, Mutex};

use crate::calculators::results::Property;
use crate::core::atoms::Atoms;
use crate::core::units;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::{MolecularDynamicsParameters, SimulationParameters, Value};
use crate::md::barostat::{make_barostat, Barostat};
use crate::md::constraints::Constraints;
use crate::md::integrator::{make_integrator, Integrator};
use crate::md::thermostat::{make_thermostat, Thermostat};
use crate::md::trajectory::{LogWriter, TrajectoryOptions, TrajectoryWriter};
use crate::md::types_velocity::{
    instantaneous_pressure, momentum_degrees_of_freedom, set_maxwell_boltzmann_velocities,
    DynamicsCallback, DynamicsContext, DynamicsResult, DynamicsStep, DynamicsStopReason,
};
use crate::util::text::format_general;

struct Observer {
    callback: DynamicsCallback,
    interval: i32,
}

fn split_named_block(node: &Value, fallback: &Value) -> (String, Value) {
    if let Ok(name) = node.as_string() {
        return (name.to_string(), fallback.clone());
    }
    if let Ok(map) = node.as_map() {
        let name = node
            .find("name")
            .and_then(|v| v.as_string().ok())
            .unwrap_or("")
            .to_string();
        let mut merged = if fallback.is_map() {
            fallback.clone()
        } else {
            Value::empty_map()
        };
        for (key, value) in map {
            if key != "name" {
                let _ = merged.insert(key.clone(), value.clone());
            }
        }
        return (name, merged);
    }
    (String::new(), fallback.clone())
}

fn all_finite(values: &[f64]) -> bool {
    values.iter().all(|v| v.is_finite())
}

#[inline]
fn find_param<'a>(params: &'a Value, key: &str) -> &'a Value {
    params.find(key).unwrap_or_else(|| Value::null())
}

pub struct Dynamics {
    parameters: Value,
    context: DynamicsContext,
    integrator: Option<Arc<Mutex<dyn Integrator>>>,
    thermostat: Option<Arc<Mutex<dyn Thermostat>>>,
    barostat: Option<Arc<Mutex<dyn Barostat>>>,
    constraints: Option<Arc<Constraints>>,
    integrator_is_explicit: bool,
    thermostat_is_explicit: bool,
    barostat_is_explicit: bool,
    constraints_are_explicit: bool,
    observers: Vec<Observer>,
    trajectory: Option<TrajectoryWriter>,
    log: Option<LogWriter>,
    time_fs: f64,
    track_pressure: bool,
    prepared: bool,
}

impl Default for Dynamics {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl Dynamics {
    pub fn new(parameters: Value) -> Result<Self> {
        let params = if parameters.is_null() {
            Value::empty_map()
        } else if parameters.is_map() {
            parameters
        } else {
            return Err(FastAtomsError::dynamics(format!(
                "dynamics parameters must be a mapping, got {}",
                parameters.type_name()
            )));
        };

        let mut dyn_obj = Self {
            parameters: params,
            context: DynamicsContext::default(),
            integrator: None,
            thermostat: None,
            barostat: None,
            constraints: None,
            integrator_is_explicit: false,
            thermostat_is_explicit: false,
            barostat_is_explicit: false,
            constraints_are_explicit: false,
            observers: Vec::new(),
            trajectory: None,
            log: None,
            time_fs: 0.0,
            track_pressure: false,
            prepared: false,
        };
        dyn_obj.build_pieces()?;
        Ok(dyn_obj)
    }

    pub fn name(&self) -> &str {
        "dynamics"
    }

    fn parameter<'a>(&'a self, key: &str) -> &'a Value {
        find_param(&self.parameters, key)
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::dynamics(format!("dynamics: {}", message))
    }

    pub fn parameters(&self) -> &Value {
        &self.parameters
    }

    pub fn set_parameters(&mut self, parameters: Value) -> Result<()> {
        let params = if parameters.is_null() {
            Value::empty_map()
        } else if parameters.is_map() {
            parameters
        } else {
            return Err(FastAtomsError::dynamics(
                "dynamics parameters must be a mapping",
            ));
        };
        self.parameters = params;
        self.prepared = false;
        self.build_pieces()
    }

    pub fn set_parameter(&mut self, key: String, value: Value) -> Result<()> {
        self.parameters.insert(key, value)?;
        self.prepared = false;
        self.build_pieces()
    }

    pub fn timestep_fs(&self) -> Result<f64> {
        let dt_fallback = self.parameter("dt").value_or_f64(1.0)?;
        let value = self.parameter("timestep").value_or_f64(dt_fallback)?;
        if !(value > 0.0) {
            return Err(self.fail("'timestep' must be positive"));
        }
        Ok(value)
    }

    pub fn timestep(&self) -> Result<f64> {
        Ok(self.timestep_fs()? * units::fs)
    }

    pub fn configured_steps(&self) -> Result<i32> {
        let value = self.parameter("steps").value_or_i64(0)? as i32;
        if value < 0 {
            return Err(self.fail("'steps' must not be negative"));
        }
        Ok(value)
    }

    pub fn temperature(&self) -> Result<f64> {
        let value = self.parameter("temperature").value_or_f64(0.0)?;
        if value < 0.0 {
            return Err(self.fail("'temperature' must not be negative"));
        }
        Ok(value)
    }

    pub fn pressure(&self) -> Result<f64> {
        let mut gpa = self.parameter("pressure_GPa").value_or_f64(0.0)?;
        if gpa == 0.0 {
            gpa = self.parameter("pressure").value_or_f64(0.0)?;
        }
        Ok(gpa * units::GPa)
    }

    pub fn set_integrator(&mut self, integrator: Option<Arc<Mutex<dyn Integrator>>>) {
        self.integrator = integrator;
        self.integrator_is_explicit = true;
        self.prepared = false;
    }

    pub fn set_thermostat(&mut self, thermostat: Option<Arc<Mutex<dyn Thermostat>>>) {
        self.thermostat = thermostat;
        self.thermostat_is_explicit = true;
        self.prepared = false;
    }

    pub fn set_barostat(&mut self, barostat: Option<Arc<Mutex<dyn Barostat>>>) {
        self.barostat = barostat;
        self.barostat_is_explicit = true;
        self.prepared = false;
    }

    pub fn set_constraints(&mut self, constraints: Option<Arc<Constraints>>) {
        self.constraints = constraints.clone();
        self.context.constraints = constraints;
        self.constraints_are_explicit = true;
        self.prepared = false;
    }

    pub fn integrator(&self) -> Option<&Arc<Mutex<dyn Integrator>>> {
        self.integrator.as_ref()
    }

    pub fn thermostat(&self) -> Option<&Arc<Mutex<dyn Thermostat>>> {
        self.thermostat.as_ref()
    }

    pub fn barostat(&self) -> Option<&Arc<Mutex<dyn Barostat>>> {
        self.barostat.as_ref()
    }

    pub fn constraints(&self) -> Option<&Arc<Constraints>> {
        self.constraints.as_ref()
    }

    pub fn ensemble(&self) -> &'static str {
        if self.barostat.is_some() {
            "npt"
        } else if self.thermostat.is_some() {
            "nvt"
        } else {
            "nve"
        }
    }

    pub fn time_fs(&self) -> f64 {
        self.time_fs
    }

    pub fn context(&self) -> &DynamicsContext {
        &self.context
    }

    pub fn attach(&mut self, callback: DynamicsCallback, interval: i32) -> Result<()> {
        if interval < 1 {
            return Err(self.fail("an observer interval must be at least 1"));
        }
        self.observers.push(Observer { callback, interval });
        Ok(())
    }

    pub fn clear_callbacks(&mut self) {
        self.observers.clear();
    }

    pub fn to_string_repr(&self) -> String {
        let int_name = self
            .integrator
            .as_ref()
            .and_then(|arc| arc.lock().ok().map(|g| g.name().to_string()))
            .unwrap_or_else(|| "unset".to_string());
        let dt = self.timestep_fs().unwrap_or(1.0);
        let mut out = format!(
            "Dynamics({}, {}, dt={} fs",
            self.ensemble(),
            int_name,
            format_general(dt, 4)
        );
        if let Some(ref th) = self.thermostat {
            if let Ok(g) = th.lock() {
                out.push_str(&format!(
                    ", {} at {} K",
                    g.to_string_repr(),
                    format_general(self.temperature().unwrap_or(0.0), 4)
                ));
            }
        }
        if let Some(ref bar) = self.barostat {
            if let Ok(g) = bar.lock() {
                out.push_str(&format!(", {}", g.to_string_repr()));
            }
        }
        out.push(')');
        out
    }

    fn build_pieces(&mut self) -> Result<()> {
        if !self.integrator_is_explicit {
            let name = self.parameter("integrator").value_or_str("")?;
            self.integrator = Some(make_integrator(&name)?);
        }

        let ensemble_name = self.parameter("ensemble").value_or_str("")?;

        if !self.thermostat_is_explicit {
            let (name, settings) = split_named_block(self.parameter("thermostat"), &self.parameters);
            let mut chosen = name;
            if chosen.is_empty() && (ensemble_name == "nvt" || ensemble_name == "npt") {
                chosen = "nose_hoover".to_string();
            }
            self.thermostat = make_thermostat(&chosen, settings)?;
        }

        if !self.barostat_is_explicit {
            let (name, settings) = split_named_block(self.parameter("barostat"), &self.parameters);
            let mut chosen = name;
            if chosen.is_empty() && ensemble_name == "npt" {
                chosen = "parrinello_rahman".to_string();
            }
            self.barostat = make_barostat(&chosen, settings)?;
        }
        Ok(())
    }

    pub fn prepare(&mut self, atoms: &mut Atoms) -> Result<()> {
        if atoms.empty() {
            return Err(self.fail("cannot run dynamics on an empty structure"));
        }
        if !atoms.has_calculator() {
            return Err(self.fail(
                "the structure has no calculator; attach one before running dynamics (Python: atoms.calc = ...)",
            ));
        }
        if self.integrator.is_none() {
            self.build_pieces()?;
        }

        if !self.constraints_are_explicit {
            self.constraints = None;
            let wanted = self.parameter("constraints");
            let enabled = if wanted.is_bool() {
                wanted.as_bool()?
            } else {
                true
            };
            if enabled {
                let _ = atoms.get_potential_energy(false)?;
                let declared = {
                    let calc = atoms.calculator().unwrap().clone();
                    let guard = calc
                        .lock()
                        .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
                    guard.rigid_constraints().map(|s| s.to_vec())
                };
                if let Some(bonds) = declared {
                    if !bonds.is_empty() {
                        let mut built = Constraints::with_bonds(bonds)?;
                        let tol = self.parameter("constraint_tolerance");
                        if tol.is_number() {
                            built.set_tolerance(tol.as_double()?)?;
                        }
                        self.constraints = Some(Arc::new(built));
                    }
                }
            }
        }

        let fix_com = self.parameter("fix_center_of_mass").value_or_bool(true)?;
        self.context.timestep = self.timestep()?;
        self.context.degrees_of_freedom = momentum_degrees_of_freedom(atoms, false);
        self.context.constraints = self.constraints.clone();

        if let Some(ref c) = self.constraints {
            if !c.empty() {
                self.context.degrees_of_freedom -= c.removed_degrees_of_freedom();
                if self.context.degrees_of_freedom < 1 {
                    return Err(self.fail(
                        "the constraints remove every degree of freedom this structure has",
                    ));
                }
                c.enforce(atoms)?;
            }
        }

        if atoms.has_constraints() {
            self.context.degrees_of_freedom -= atoms.constrained_degrees_of_freedom()?;
        }
        let translations = atoms.free_translations()?;
        if fix_com {
            self.context.degrees_of_freedom -= translations;
        }
        if self.context.degrees_of_freedom < 1 {
            return Err(self.fail(
                "the constraints remove every degree of freedom this structure has",
            ));
        }

        self.context.temperature = self.temperature()?;
        self.context.pressure = self.pressure()?;
        self.context.fix_center_of_mass = fix_com && translations == 3;
        self.context.step = 0;
        self.time_fs = 0.0;

        if let Some(ref th) = self.thermostat {
            if !(self.context.temperature > 0.0) {
                let th_name = th
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("thermostat mutex poisoned"))?
                    .name()
                    .to_string();
                return Err(self.fail(&format!(
                    "a '{}' thermostat needs a target temperature; set 'temperature'",
                    th_name
                )));
            }
        }
        if let Some(ref bar) = self.barostat {
            let mut g = bar
                .lock()
                .map_err(|_| FastAtomsError::runtime("barostat mutex poisoned"))?;
            g.begin(atoms, &self.context)?;
        }

        let has_momenta = atoms.has_momenta();
        let initialize = self
            .parameter("initialize_velocities")
            .value_or_bool(!has_momenta && self.context.temperature > 0.0)?;
        if initialize {
            let seed = self.parameter("seed").value_or_i64(0)?;
            set_maxwell_boltzmann_velocities(
                atoms,
                self.context.temperature,
                seed,
                fix_com,
                true,
            )?;
        } else if fix_com && has_momenta {
            atoms.zero_center_of_mass_momentum();
        }

        if let Some(ref c) = self.constraints {
            if !c.empty() && atoms.has_momenta() {
                let mut velocities = atoms.velocities();
                c.rattle(atoms, &mut velocities)?;
                atoms.set_velocities(&velocities)?;
                if fix_com {
                    atoms.zero_center_of_mass_momentum();
                }
            }
        }

        if let Some(ref int) = self.integrator {
            let mut g = int
                .lock()
                .map_err(|_| FastAtomsError::runtime("integrator mutex poisoned"))?;
            g.begin(atoms, &self.context)?;
        }
        if let Some(ref th) = self.thermostat {
            let mut g = th
                .lock()
                .map_err(|_| FastAtomsError::runtime("thermostat mutex poisoned"))?;
            g.begin(atoms, &self.context)?;
        }

        let implements_stress = {
            let calc = atoms.calculator().unwrap().clone();
            let guard = calc
                .lock()
                .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
            guard.implements(Property::Stress)
        };
        self.track_pressure =
            atoms.cell().is_invertible() && atoms.cell().any_pbc() && implements_stress;
        if self.barostat.is_some() && !self.track_pressure {
            return Err(self.fail(
                "a barostat needs a periodic cell and a calculator that reports stress",
            ));
        }

        self.trajectory = None;
        self.log = None;

        let traj_path = self.parameter("trajectory").value_or_str("")?;
        if !traj_path.is_empty() {
            let default_interval = self.parameter("interval").value_or_i64(1)?;
            let options = TrajectoryOptions {
                interval: self
                    .parameter("trajectory_interval")
                    .value_or_i64(default_interval)? as i32,
                positions: true,
                velocities: self.parameter("trajectory_velocities").value_or_bool(true)?,
                forces: self.parameter("trajectory_forces").value_or_bool(true)?,
                append: self.parameter("trajectory_append").value_or_bool(false)?,
            };
            self.trajectory = Some(TrajectoryWriter::new(traj_path, options)?);
        }

        let log_val = self.parameter("log");
        if !log_val.is_null() {
            let (wanted, path) = if log_val.is_bool() {
                (log_val.as_bool()?, String::new())
            } else {
                let s = log_val.as_string()?.to_string();
                (!s.is_empty(), s)
            };
            if wanted {
                let default_interval = self.parameter("interval").value_or_i64(1)?;
                let interval = self
                    .parameter("log_interval")
                    .value_or_i64(default_interval)? as i32;
                self.log = Some(LogWriter::new(path, interval)?);
            }
        }

        self.prepared = true;
        Ok(())
    }

    fn apply_thermostat(&self, atoms: &mut Atoms, dt: f64) -> Result<()> {
        let Some(ref th) = self.thermostat else {
            return Ok(());
        };
        let update = {
            let mut g = th
                .lock()
                .map_err(|_| FastAtomsError::runtime("thermostat mutex poisoned"))?;
            g.apply(atoms, dt, &self.context)?
        };
        if let Some(ref int) = self.integrator {
            let mut g = int
                .lock()
                .map_err(|_| FastAtomsError::runtime("integrator mutex poisoned"))?;
            g.adjust_velocities(&update);
        }
        Ok(())
    }

    fn apply_barostat(&self, atoms: &mut Atoms, dt: f64) -> Result<()> {
        let Some(ref bar) = self.barostat else {
            return Ok(());
        };
        let transform = {
            let mut g = bar
                .lock()
                .map_err(|_| FastAtomsError::runtime("barostat mutex poisoned"))?;
            g.deform_cell(atoms, dt, &self.context)?
        };
        if let Some(ref int) = self.integrator {
            let mut g = int
                .lock()
                .map_err(|_| FastAtomsError::runtime("integrator mutex poisoned"))?;
            g.transform_velocities(&transform);
        }
        Ok(())
    }

    pub fn step(&mut self, atoms: &mut Atoms) -> Result<()> {
        let dt = self.context.timestep;
        let half = 0.5 * dt;

        if self.thermostat.is_some() {
            self.apply_thermostat(atoms, half)?;
        }

        // Fast 1-eval/step time-reversible NPT splitting for Velocity Verlet:
        // Thermostat(dt/2) -> BaroKick(dt/2) -> VelKick(dt/2, cached F) ->
        // BaroDeform(dt/2) -> Drift(dt)+SHAKE -> BaroDeform(dt/2) ->
        // [SINGLE force+stress eval] -> VelKick(dt/2)+RATTLE -> BaroKick(dt/2) -> Thermostat(dt/2)
        let use_split_npt = self.barostat.is_some()
            && self
                .integrator
                .as_ref()
                .and_then(|i| i.lock().ok().map(|g| g.name() == "velocity_verlet"))
                .unwrap_or(false);

        if use_split_npt {
            if let Some(ref bar) = self.barostat {
                let mut g = bar
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("barostat mutex poisoned"))?;
                g.kick(atoms, half, &self.context)?;
            }
            let masses = atoms.masses();
            let mut inv_mass = Vec::with_capacity(masses.len());
            for (i, &m) in masses.iter().enumerate() {
                if !(m > 0.0) {
                    return Err(FastAtomsError::dynamics(format!(
                        "atom {} has a non-positive mass, so it cannot be integrated",
                        i
                    )));
                }
                inv_mass.push(1.0 / m);
            }
            let forces_before = atoms.get_forces()?;
            let mut velocities = atoms.velocities();
            for i in 0..inv_mass.len() {
                let s = half * inv_mass[i];
                velocities[3 * i] += s * forces_before[3 * i];
                velocities[3 * i + 1] += s * forces_before[3 * i + 1];
                velocities[3 * i + 2] += s * forces_before[3 * i + 2];
            }
            atoms.set_velocities(&velocities)?;

            let stress_in_deform = self
                .barostat
                .as_ref()
                .and_then(|b| b.lock().ok().map(|g| g.uses_stress_in_deform()))
                .unwrap_or(false);

            if stress_in_deform {
                // Single deform using cached stress before drift -> 1 eval/step!
                self.apply_barostat(atoms, dt)?;
            } else {
                // Symmetric half-deform before and after drift (exact MTK splitting) -> 1 eval/step!
                self.apply_barostat(atoms, half)?;
            }
            velocities = atoms.velocities();

            let active_constraints = self.context.constraints.as_ref().filter(|c| !c.empty());
            let reference = if active_constraints.is_some() {
                atoms.positions().to_vec()
            } else {
                Vec::new()
            };
            if !atoms.has_constraints() {
                let positions = atoms.positions_mut();
                for (p, &v) in positions.iter_mut().zip(velocities.iter()) {
                    *p += dt * v;
                }
            } else {
                let mut moved = atoms.positions().to_vec();
                for (m, &v) in moved.iter_mut().zip(velocities.iter()) {
                    *m += dt * v;
                }
                atoms.move_to(&moved)?;
            }
            if let Some(c) = active_constraints {
                c.shake(atoms, &reference, Some(&mut velocities), dt)?;
                atoms.set_velocities(&velocities)?;
            }

            if !stress_in_deform {
                self.apply_barostat(atoms, half)?;
                velocities = atoms.velocities();
            }

            // Single calculator evaluation for both forces and stress at the new state
            let forces_after = atoms.get_forces()?;
            for i in 0..inv_mass.len() {
                let s = half * inv_mass[i];
                velocities[3 * i] += s * forces_after[3 * i];
                velocities[3 * i + 1] += s * forces_after[3 * i + 1];
                velocities[3 * i + 2] += s * forces_after[3 * i + 2];
            }
            if let Some(c) = active_constraints {
                c.rattle(atoms, &mut velocities)?;
            }
            atoms.set_velocities(&velocities)?;

            if let Some(ref bar) = self.barostat {
                let mut g = bar
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("barostat mutex poisoned"))?;
                g.kick(atoms, half, &self.context)?;
            }
        } else {
            if let Some(ref bar) = self.barostat {
                {
                    let mut g = bar
                        .lock()
                        .map_err(|_| FastAtomsError::runtime("barostat mutex poisoned"))?;
                    g.kick(atoms, half, &self.context)?;
                }
                self.apply_barostat(atoms, dt)?;
            }

            if let Some(ref int) = self.integrator {
                let mut g = int
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("integrator mutex poisoned"))?;
                g.step(atoms, &self.context)?;
            }

            if let Some(ref bar) = self.barostat {
                let mut g = bar
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("barostat mutex poisoned"))?;
                g.kick(atoms, half, &self.context)?;
            }
        }

        if self.thermostat.is_some() {
            self.apply_thermostat(atoms, half)?;
        }

        self.context.step += 1;
        Ok(())
    }

    pub fn sample(&self, atoms: &mut Atoms) -> Result<DynamicsStep> {
        let potential_energy = atoms.get_potential_energy(false)?;
        let kinetic_energy = atoms.kinetic_energy();
        let total_energy = potential_energy + kinetic_energy;
        let temperature = atoms.temperature(Some(self.context.degrees_of_freedom));
        let volume = atoms.volume();
        let pressure = if self.track_pressure {
            let mut p = instantaneous_pressure(atoms)?;
            if let Some(ref c) = self.constraints {
                if !c.empty() && volume > 0.0 {
                    let s_c = c.constraint_stress(volume);
                    p += -(s_c[(0, 0)] + s_c[(1, 1)] + s_c[(2, 2)]) / 3.0;
                }
            }
            p
        } else {
            0.0
        };

        let mut conserved_energy = total_energy;
        if let Some(ref th) = self.thermostat {
            let g = th
                .lock()
                .map_err(|_| FastAtomsError::runtime("thermostat mutex poisoned"))?;
            conserved_energy += g.conserved_energy(&self.context)?;
        }
        if let Some(ref bar) = self.barostat {
            let g = bar
                .lock()
                .map_err(|_| FastAtomsError::runtime("barostat mutex poisoned"))?;
            conserved_energy += g.conserved_energy(atoms, &self.context)?;
        }

        Ok(DynamicsStep {
            step: self.context.step,
            time: self.time_fs,
            potential_energy,
            kinetic_energy,
            total_energy,
            conserved_energy,
            temperature,
            pressure,
            volume,
        })
    }

    fn record_frame(
        &mut self,
        atoms: &mut Atoms,
        force: bool,
        interval: i32,
        result: &mut DynamicsResult,
    ) -> Result<bool> {
        let step_num = self.context.step;
        let wanted = force || step_num % interval == 0;
        let want_traj = self
            .trajectory
            .as_ref()
            .is_some_and(|w| force || w.wants(step_num));
        let want_log = self
            .log
            .as_ref()
            .is_some_and(|w| force || w.wants(step_num));
        let want_obs = self
            .observers
            .iter()
            .any(|o| force || step_num % o.interval == 0);
        if !wanted && !want_traj && !want_log && !want_obs {
            return Ok(true);
        }

        let frame = self.sample(atoms)?;
        if wanted {
            result.history.push(frame);
        }
        if want_traj {
            if let Some(ref mut traj) = self.trajectory {
                traj.write(atoms, &frame)?;
            }
        }
        if want_log {
            if let Some(ref mut log) = self.log {
                log.write(&frame)?;
            }
        }
        for obs in &mut self.observers {
            if step_num % obs.interval == 0 || force {
                if !(obs.callback)(atoms, &frame) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn call_count(atoms: &Atoms) -> Result<usize> {
        let calc = atoms.calculator().unwrap().clone();
        let guard = calc
            .lock()
            .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
        Ok(guard.call_count())
    }

    pub fn run(&mut self, atoms: &mut Atoms, steps: i32) -> Result<DynamicsResult> {
        let requested = if steps >= 0 {
            steps
        } else {
            self.configured_steps()?
        };

        if !atoms.has_calculator() {
            return Err(self.fail(
                "the structure has no calculator; attach one before running dynamics (Python: atoms.calc = ...)",
            ));
        }
        let calls_before = Self::call_count(atoms)?;

        self.prepare(atoms)?;

        let interval = self.parameter("interval").value_or_i64(1)? as i32;
        if interval < 1 {
            return Err(self.fail("'interval' must be at least 1"));
        }

        let mut result = DynamicsResult::default();
        let finish = |mut result: DynamicsResult,
                      reason: DynamicsStopReason,
                      message: String,
                      time: f64,
                      atoms: &Atoms|
         -> Result<DynamicsResult> {
            result.reason = reason;
            result.time = time;
            result.evaluations = (Self::call_count(atoms)? - calls_before) as i32;
            result.message = message;
            Ok(result)
        };

        if !self.record_frame(atoms, true, interval, &mut result)? {
            return finish(
                result,
                DynamicsStopReason::Interrupted,
                "an observer stopped the run at step 0".to_string(),
                self.time_fs,
                atoms,
            );
        }

        let dt_fs = self.timestep_fs()?;
        for k in 1..=requested {
            self.step(atoms)?;
            self.time_fs += dt_fs;
            result.steps += 1;

            if !all_finite(atoms.positions()) || !all_finite(&atoms.momenta()) {
                let _ = self.record_frame(atoms, true, interval, &mut result);
                return finish(
                    result,
                    DynamicsStopReason::Unstable,
                    format!(
                        "the trajectory stopped being finite at step {}; the timestep is almost certainly too large",
                        k
                    ),
                    self.time_fs,
                    atoms,
                );
            }

            let last = k == requested;
            if !self.record_frame(atoms, last, interval, &mut result)? {
                return finish(
                    result,
                    DynamicsStopReason::Interrupted,
                    format!("an observer stopped the run at step {}", k),
                    self.time_fs,
                    atoms,
                );
            }
        }

        finish(
            result,
            DynamicsStopReason::Completed,
            format!("completed {} steps ({:.6} fs)", requested, self.time_fs),
            self.time_fs,
            atoms,
        )
    }
}

impl fmt::Display for Dynamics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_repr())
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

fn fill(target: &mut Value, key: &str, value: Value) {
    if !target.contains(key) {
        let _ = target.insert(key.to_string(), value);
    }
}

pub fn make_dynamics(parameters: Value) -> Result<Dynamics> {
    Dynamics::new(parameters)
}

pub fn make_dynamics_from_spec(spec: &MolecularDynamicsParameters) -> Result<Dynamics> {
    let mut parameters = if spec.parameters.is_map() {
        spec.parameters.clone()
    } else {
        Value::empty_map()
    };

    fill(&mut parameters, "timestep", Value::Float(spec.timestep_fs));
    fill(&mut parameters, "steps", Value::Int(spec.steps));
    fill(
        &mut parameters,
        "ensemble",
        Value::String(spec.ensemble.clone()),
    );
    fill(&mut parameters, "seed", Value::Int(spec.seed));
    if spec.temperature_k > 0.0 {
        fill(
            &mut parameters,
            "temperature",
            Value::Float(spec.temperature_k),
        );
    }
    if spec.pressure_gpa != 0.0 {
        fill(&mut parameters, "pressure", Value::Float(spec.pressure_gpa));
    }
    if !spec.thermostat.is_empty() {
        fill(
            &mut parameters,
            "thermostat",
            Value::String(spec.thermostat.clone()),
        );
    }
    if spec.initialize_velocities {
        fill(&mut parameters, "initialize_velocities", Value::Bool(true));
    }
    if spec.friction > 0.0 && !parameters.contains("tau") {
        fill(&mut parameters, "tau", Value::Float(1.0 / spec.friction));
    }

    make_dynamics(parameters)
}

pub fn make_dynamics_from_simulation(simulation: &SimulationParameters) -> Result<Dynamics> {
    let mut dynamics = make_dynamics_from_spec(&simulation.md)?;
    let mut parameters = dynamics.parameters().clone();
    let output = &simulation.output;
    if !output.trajectory.is_empty() {
        fill(
            &mut parameters,
            "trajectory",
            Value::String(output.trajectory.clone()),
        );
    }
    if !output.log.is_empty() {
        fill(&mut parameters, "log", Value::String(output.log.clone()));
    }
    if output.interval > 0 {
        fill(&mut parameters, "interval", Value::Int(output.interval));
    }
    dynamics.set_parameters(parameters)?;
    Ok(dynamics)
}
