use std::f64::consts::PI;

use rand::RngCore;
use rand_mt::Mt64;

use crate::core::atoms::Atoms;
use crate::core::units;
use crate::core::vec3::{cross, dot, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::optimize::make_optimizer;
use crate::util::text::canonical_key;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Move {
    Cartesian,
    Single,
    Twist,
    Exchange,
    Mixed,
}

pub fn move_name(m: Move) -> &'static str {
    match m {
        Move::Cartesian => "cartesian",
        Move::Single => "single",
        Move::Twist => "twist",
        Move::Exchange => "exchange",
        Move::Mixed => "mixed",
    }
}

pub fn move_from_string(name: &str) -> Result<Move> {
    match canonical_key(name).as_str() {
        "cartesian" | "displace" | "all" => Ok(Move::Cartesian),
        "single" | "oneatom" => Ok(Move::Single),
        "twist" | "rotate" => Ok(Move::Twist),
        "exchange" | "swap" => Ok(Move::Exchange),
        "mixed" | "random" => Ok(Move::Mixed),
        _ => Err(FastAtomsError::global_optimization(format!(
            "'{}' is not a move; use cartesian, single, twist, exchange or mixed",
            name
        ))),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BasinHoppingOptions {
    pub steps: i32,
    pub temperature: f64,
    pub step_size: f64,
    pub move_kind: Move,
    pub seed: u64,
    pub adapt_step: bool,
    pub target_acceptance: f64,
    pub adapt_factor: f64,
    pub adapt_interval: i32,
    pub optimizer: String,
    pub fmax: f64,
    pub max_steps: i32,
    pub stall_limit: i32,
    pub improvement_tolerance: f64,
    pub minimum_distance: f64,
}

impl Default for BasinHoppingOptions {
    fn default() -> Self {
        Self {
            steps: 100,
            temperature: 100.0,
            step_size: 0.4,
            move_kind: Move::Cartesian,
            seed: 0,
            adapt_step: true,
            target_acceptance: 0.5,
            adapt_factor: 0.9,
            adapt_interval: 25,
            optimizer: "lbfgs".to_string(),
            fmax: 0.05,
            max_steps: 200,
            stall_limit: 0,
            improvement_tolerance: 1e-9,
            minimum_distance: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BasinHoppingStep {
    pub step: i32,
    pub energy: f64,
    pub current_energy: f64,
    pub best_energy: f64,
    pub accepted: bool,
    pub improved: bool,
    pub step_size: f64,
    pub evaluations: i32,
}

impl BasinHoppingStep {
    pub fn to_string(&self) -> String {
        format!(
            "step {}: E = {}{}{}, best {}",
            self.step,
            self.energy,
            if self.accepted {
                " accepted"
            } else {
                " rejected"
            },
            if self.improved { " (new best)" } else { "" },
            self.best_energy
        )
    }
}

#[derive(Clone, Debug, Default)]
pub struct BasinHoppingResult {
    pub best: Atoms,
    pub best_energy: f64,
    pub initial_energy: f64,
    pub steps: i32,
    pub accepted: i32,
    pub improved: i32,
    pub evaluations: i32,
    pub acceptance_ratio: f64,
    pub best_step: i32,
    pub history: Vec<BasinHoppingStep>,
    pub message: String,
}

impl BasinHoppingResult {
    pub fn to_string(&self) -> String {
        format!(
            "BasinHoppingResult(best {} eV at step {}, {} steps, {} accepted, {} evaluations)",
            self.best_energy, self.best_step, self.steps, self.accepted, self.evaluations
        )
    }
}

pub type BasinHoppingCallback = Box<dyn FnMut(&BasinHoppingStep) -> bool + Send + Sync>;

fn unit_f64(rng: &mut Mt64) -> f64 {
    (rng.next_u64() as f64) * (1.0 / 18446744073709551616.0)
}

fn sym_f64(rng: &mut Mt64) -> f64 {
    2.0 * unit_f64(rng) - 1.0
}

fn closest_pair(atoms: &Atoms) -> f64 {
    let mut best = f64::INFINITY;
    let n = atoms.size();
    for i in 0..n {
        let ri = atoms.position(i);
        for j in (i + 1)..n {
            best = best.min((ri - atoms.position(j)).norm());
        }
    }
    best
}

pub struct BasinHopping {
    options: BasinHoppingOptions,
    callback: Option<BasinHoppingCallback>,
}

impl Default for BasinHopping {
    fn default() -> Self {
        Self::new(BasinHoppingOptions::default()).expect("default BasinHoppingOptions are valid")
    }
}

impl BasinHopping {
    pub fn new(options: BasinHoppingOptions) -> Result<Self> {
        if options.steps < 0 {
            return Err(FastAtomsError::global_optimization(
                "the number of steps must not be negative",
            ));
        }
        if options.temperature < 0.0 {
            return Err(FastAtomsError::global_optimization(
                "the temperature must not be negative",
            ));
        }
        if !(options.step_size > 0.0) {
            return Err(FastAtomsError::global_optimization(
                "the step size must be positive",
            ));
        }
        if options.adapt_step && (!(options.adapt_factor > 0.0) || options.adapt_factor >= 1.0) {
            return Err(FastAtomsError::global_optimization(
                "the adaptation factor must lie between zero and one",
            ));
        }
        Ok(Self {
            options,
            callback: None,
        })
    }

    pub fn options(&self) -> &BasinHoppingOptions {
        &self.options
    }

    pub fn attach(&mut self, callback: BasinHoppingCallback) {
        self.callback = Some(callback);
    }

    fn apply_perturb(options: &BasinHoppingOptions, atoms: &mut Atoms, seed: u64) -> Result<()> {
        if atoms.empty() {
            return Err(FastAtomsError::global_optimization(
                "there is nothing to perturb",
            ));
        }
        let mut rng = Mt64::new(seed);
        let mut move_kind = options.move_kind;
        if move_kind == Move::Mixed {
            let z0 = atoms.number(0);
            let mixed_species = (1..atoms.size()).any(|k| atoms.number(k) != z0);
            let choices = if mixed_species { 4 } else { 3 };
            let pick = (unit_f64(&mut rng) * choices as f64) as i32;
            move_kind = match pick {
                0 => Move::Cartesian,
                1 => Move::Single,
                2 => Move::Twist,
                _ => Move::Exchange,
            };
        }

        let mut positions = atoms.positions().to_vec();
        let n = atoms.size();

        match move_kind {
            Move::Cartesian => {
                for val in &mut positions {
                    *val += options.step_size * sym_f64(&mut rng);
                }
            }
            Move::Single => {
                let which = ((unit_f64(&mut rng) * n as f64) as usize) % n;
                for c in 0..3 {
                    positions[3 * which + c] += options.step_size * sym_f64(&mut rng);
                }
            }
            Move::Twist => {
                let centre = atoms.center_of_mass();
                let axis = Vec3::new(sym_f64(&mut rng), sym_f64(&mut rng), sym_f64(&mut rng));
                let length = axis.norm();
                if length > 1e-9 {
                    let axis = axis / length;
                    let plane = Vec3::new(sym_f64(&mut rng), sym_f64(&mut rng), sym_f64(&mut rng));
                    let plane_len = plane.norm();
                    if plane_len > 1e-9 {
                        let plane = plane / plane_len;
                        let angle = options.step_size * sym_f64(&mut rng) * PI;
                        let cosine = angle.cos();
                        let sine = angle.sin();
                        for k in 0..n {
                            let relative = Vec3::new(
                                positions[3 * k] - centre.x,
                                positions[3 * k + 1] - centre.y,
                                positions[3 * k + 2] - centre.z,
                            );
                            if dot(relative, plane) < 0.0 {
                                continue;
                            }
                            let crossed = cross(axis, relative);
                            let along = dot(axis, relative);
                            let turned = Vec3::new(
                                relative.x * cosine
                                    + crossed.x * sine
                                    + axis.x * along * (1.0 - cosine),
                                relative.y * cosine
                                    + crossed.y * sine
                                    + axis.y * along * (1.0 - cosine),
                                relative.z * cosine
                                    + crossed.z * sine
                                    + axis.z * along * (1.0 - cosine),
                            );
                            positions[3 * k] = centre.x + turned.x;
                            positions[3 * k + 1] = centre.y + turned.y;
                            positions[3 * k + 2] = centre.z + turned.z;
                        }
                    }
                }
            }
            Move::Exchange => {
                let mut pairs = Vec::new();
                for i in 0..n {
                    for j in (i + 1)..n {
                        if atoms.number(i) != atoms.number(j) {
                            pairs.push((i, j));
                        }
                    }
                }
                if !pairs.is_empty() {
                    let idx = ((unit_f64(&mut rng) * pairs.len() as f64) as usize) % pairs.len();
                    let (i, j) = pairs[idx];
                    for c in 0..3 {
                        positions.swap(3 * i + c, 3 * j + c);
                    }
                }
            }
            Move::Mixed => {}
        }

        atoms.move_to(&positions)
    }

    pub fn perturb(&self, atoms: &mut Atoms, seed: u64) -> Result<()> {
        Self::apply_perturb(&self.options, atoms, seed)
    }

    pub fn run(&mut self, atoms: &mut Atoms) -> Result<BasinHoppingResult> {
        if atoms.empty() {
            return Err(FastAtomsError::global_optimization(
                "there is nothing to optimise",
            ));
        }
        if !atoms.has_calculator() {
            return Err(FastAtomsError::global_optimization(
                "basin hopping needs a calculator: every step relaxes the structure, and a relaxation needs forces",
            ));
        }

        let mut opt_params = Value::empty_map();
        opt_params.insert("fmax".to_string(), Value::Float(self.options.fmax))?;
        opt_params.insert(
            "max_steps".to_string(),
            Value::Int(self.options.max_steps as i64),
        )?;

        let local = make_optimizer(&self.options.optimizer, &opt_params)?;
        let seed = if self.options.seed != 0 {
            self.options.seed
        } else {
            rand::thread_rng().next_u64()
        };
        let mut rng = Mt64::new(seed);

        let mut result = BasinHoppingResult::default();
        let first = {
            let mut guard = local
                .lock()
                .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
            guard.run(atoms)?
        };
        result.evaluations += first.evaluations;

        let mut current = atoms.clone();
        let mut current_energy = current.get_potential_energy(false)?;
        result.initial_energy = current_energy;
        result.best = current.clone();
        result.best_energy = current_energy;
        result.best_step = 0;

        let kt = units::kB * self.options.temperature;
        let mut step_size = self.options.step_size;
        let configured = self.options.step_size;

        let mut since_improvement = 0i32;
        let mut accepted_in_window = 0i32;
        let mut window = 0i32;

        for step in 1..=self.options.steps {
            let mut trial;
            let mut mover_opts = self.options.clone();
            mover_opts.step_size = step_size;
            let mut attempts = 0i32;
            loop {
                trial = current.clone();
                Self::apply_perturb(&mover_opts, &mut trial, rng.next_u64())?;
                attempts += 1;
                if !(self.options.minimum_distance > 0.0
                    && trial.size() > 1
                    && closest_pair(&trial) < self.options.minimum_distance
                    && attempts < 50)
                {
                    break;
                }
            }

            let relaxer = make_optimizer(&self.options.optimizer, &opt_params)?;
            let relaxed = {
                let mut guard = relaxer
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
                guard.run(&mut trial)?
            };
            let energy = trial.get_potential_energy(false)?;
            result.evaluations += relaxed.evaluations;

            let difference = energy - current_energy;
            let mut accept = difference <= 0.0;
            if !accept && kt > 0.0 {
                accept = unit_f64(&mut rng) < (-difference / kt).exp();
            }

            if accept {
                current = trial.clone();
                current_energy = energy;
                result.accepted += 1;
                accepted_in_window += 1;
            }

            let meaningful = energy < result.best_energy - self.options.improvement_tolerance;
            if energy < result.best_energy {
                result.best = trial;
                result.best_energy = energy;
                if meaningful {
                    result.best_step = step;
                }
            }
            let improved = if meaningful {
                result.improved += 1;
                since_improvement = 0;
                true
            } else {
                since_improvement += 1;
                false
            };

            let record = BasinHoppingStep {
                step,
                energy,
                current_energy,
                best_energy: result.best_energy,
                accepted: accept,
                improved,
                step_size,
                evaluations: relaxed.evaluations,
            };
            result.history.push(record);
            result.steps = step;

            if let Some(cb) = &mut self.callback {
                if !cb(&record) {
                    result.message = format!("stopped by the callback after {} steps", step);
                    break;
                }
            }

            window += 1;
            if self.options.adapt_step && window >= self.options.adapt_interval {
                let ratio = (accepted_in_window as f64) / (window as f64);
                step_size *= if ratio > self.options.target_acceptance {
                    1.0 / self.options.adapt_factor
                } else {
                    self.options.adapt_factor
                };
                step_size = step_size.clamp(0.01 * configured, 100.0 * configured);
                accepted_in_window = 0;
                window = 0;
            }

            if self.options.stall_limit > 0 && since_improvement >= self.options.stall_limit {
                result.message = format!(
                    "stopped after {} steps without improvement",
                    since_improvement
                );
                break;
            }
        }

        result.acceptance_ratio = if result.steps > 0 {
            (result.accepted as f64) / (result.steps as f64)
        } else {
            0.0
        };
        if result.message.is_empty() {
            result.message = format!("completed {} steps", result.steps);
        }

        *atoms = result.best.clone();
        Ok(result)
    }
}
