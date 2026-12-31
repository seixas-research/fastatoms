use crate::core::atoms::Atoms;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::optimize::line_search::{
    line_search, line_search_from_string, line_search_name, LineSearchKind, LineSearchOptions,
    LineSearchResult,
};
use crate::optimize::types_math::vector_math::{dot, max_general_norm, max_row_norm_range, scale, scaled, subtract};
use crate::optimize::types_math::{
    Evaluation, OptimizationResult, OptimizationStep, StepCallback, StopReason,
};
use crate::optimize::variables::{
    AtomicVariables, CellVariables, CellVariablesOptions, ExpCellVariables, Variables,
};

pub struct OptimizerState {
    pub parameters: Value,
    pub callbacks: Vec<StepCallback>,
    pub atom_rows: usize,
}

impl OptimizerState {
    pub fn new(parameters: Value) -> Result<Self> {
        let params = if parameters.is_null() {
            Value::empty_map()
        } else if parameters.is_map() {
            parameters
        } else {
            return Err(FastAtomsError::optimizer(format!(
                "optimizer parameters must be a mapping, got {}",
                parameters.type_name()
            )));
        };
        Ok(Self {
            parameters: params,
            callbacks: Vec::new(),
            atom_rows: 0,
        })
    }

    pub fn parameter(&self, key: &str) -> &Value {
        self.parameters.find(key).unwrap_or_else(|| Value::null())
    }
}

pub trait Optimizer: Send + Sync {
    fn name(&self) -> &str;
    fn opt_state(&self) -> &OptimizerState;
    fn opt_state_mut(&mut self) -> &mut OptimizerState;

    fn begin(&mut self, ndof: usize) -> Result<()>;
    fn direction(&mut self, x: &[f64], gradient: &[f64]) -> Result<Vec<f64>>;
    fn accept(&mut self, dx: &[f64], dg: &[f64]) -> Result<()>;
    fn restart(&mut self) -> Result<()>;

    fn default_line_search(&self) -> LineSearchKind {
        LineSearchKind::StrongWolfe
    }

    fn default_c2(&self) -> f64 {
        0.9
    }

    fn has_natural_unit_step(&self) -> bool {
        true
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }

    fn parameters(&self) -> &Value {
        &self.opt_state().parameters
    }

    fn set_parameters(&mut self, parameters: Value) -> Result<()> {
        let params = if parameters.is_null() {
            Value::empty_map()
        } else if parameters.is_map() {
            parameters
        } else {
            return Err(FastAtomsError::optimizer(format!(
                "optimizer parameters must be a mapping, got {}",
                parameters.type_name()
            )));
        };
        self.opt_state_mut().parameters = params;
        Ok(())
    }

    fn set_parameter(&mut self, key: String, value: Value) -> Result<()> {
        self.opt_state_mut().parameters.insert(key, value)
    }

    fn parameter<'a>(&'a self, key: &str) -> &'a Value {
        self.opt_state().parameter(key)
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::optimizer(format!("{}: {}", self.name(), message))
    }

    fn fmax(&self) -> Result<f64> {
        let value = self.parameter("fmax").value_or_f64(0.05)?;
        if !(value > 0.0) {
            return Err(self.fail("'fmax' must be positive"));
        }
        Ok(value)
    }

    fn max_steps(&self) -> Result<i32> {
        let value = self.parameter("max_steps").value_or_i64(200)? as i32;
        if value < 0 {
            return Err(self.fail("'max_steps' must not be negative"));
        }
        Ok(value)
    }

    fn max_step(&self) -> Result<f64> {
        let p = self.parameter("max_step");
        let value = if !p.is_null() {
            p.as_double()?
        } else {
            self.parameter("maxstep").value_or_f64(0.2)?
        };
        if !(value > 0.0) {
            return Err(self.fail("'max_step' must be positive"));
        }
        Ok(value)
    }

    fn alpha(&self) -> Result<f64> {
        let value = self.parameter("alpha").value_or_f64(70.0)?;
        if !(value > 0.0) {
            return Err(self.fail("'alpha' must be positive"));
        }
        Ok(value)
    }

    fn line_search_kind(&self) -> Result<LineSearchKind> {
        let value = self.parameter("line_search");
        if value.is_null() {
            return Ok(self.default_line_search());
        }
        if value.is_bool() {
            return Ok(if value.as_bool()? {
                LineSearchKind::StrongWolfe
            } else {
                LineSearchKind::None
            });
        }
        line_search_from_string(value.as_string()?)
    }

    fn line_search_options(&self) -> Result<LineSearchOptions> {
        Ok(LineSearchOptions {
            kind: self.line_search_kind()?,
            c1: self.parameter("c1").value_or_f64(1e-4)?,
            c2: self.parameter("c2").value_or_f64(self.default_c2())?,
            max_evaluations: self
                .parameter("max_line_search_evaluations")
                .value_or_i64(20)? as i32,
            max_step: 1.0,
            initial_step: 1.0,
            ..LineSearchOptions::default()
        })
    }

    fn attach(&mut self, callback: StepCallback) {
        self.opt_state_mut().callbacks.push(callback);
    }

    fn clear_callbacks(&mut self) {
        self.opt_state_mut().callbacks.clear();
    }

    fn to_string(&self) -> String {
        let fmax = self.fmax().unwrap_or(0.05);
        let max_steps = self.max_steps().unwrap_or(200);
        let max_step = self.max_step().unwrap_or(0.2);
        let ls = line_search_name(self.line_search_kind().unwrap_or(self.default_line_search()));
        let mut out = format!(
            "{}(fmax={}, max_steps={}, max_step={}, line_search='{}'",
            self.name(),
            crate::util::text::format_general(fmax, 4),
            max_steps,
            crate::util::text::format_general(max_step, 4),
            ls
        );
        if self.parameter("relax_cell").value_or_bool(false).unwrap_or(false) {
            out.push_str(", relax_cell=True");
        }
        out.push(')');
        out
    }

    fn steepest_direction(&self, gradient: &[f64]) -> Result<Vec<f64>> {
        let inv_alpha = -1.0 / self.alpha()?;
        Ok(scaled(inv_alpha, gradient.to_vec()))
    }

    fn notify(&mut self, step: &OptimizationStep) -> bool {
        if self.parameter("verbose").value_or_bool(false).unwrap_or(false) {
            if step.step == 0 {
                println!(
                    "{:<10} {:>6} {:>16} {:>14} {:>14}",
                    self.name(),
                    "step",
                    "energy [eV]",
                    "fmax [eV/A]",
                    "dE [eV]"
                );
            }
            println!(
                "{:<10} {:>6} {:>16.6} {:>14.6} {:>14.3e}",
                "", step.step, step.energy, step.fmax, step.energy_change
            );
        }
        for cb in &mut self.opt_state_mut().callbacks {
            if !cb(step) {
                return false;
            }
        }
        true
    }

    fn minimize(
        &mut self,
        objective: &mut dyn FnMut(&[f64]) -> Result<Evaluation>,
        x: &mut Vec<f64>,
    ) -> Result<OptimizationResult> {
        if x.is_empty() {
            return Err(self.fail("there is nothing to optimise: the coordinate vector is empty"));
        }

        let threshold = self.fmax()?;
        let budget = self.max_steps()?;
        let max_step = self.max_step()?;
        let search = self.line_search_options()?;
        let atom_rows = if self.opt_state().atom_rows != 0 {
            self.opt_state().atom_rows
        } else {
            x.len() / 3
        };
        let has_nat_unit = self.has_natural_unit_step();

        let mut result = OptimizationResult::default();
        let mut current = objective(x)?;
        result.evaluations += 1;

        let make_step = |step_index: i32,
                         evals: i32,
                         cur: &Evaluation,
                         energy_change: f64,
                         displacement: f64,
                         step_length: f64|
         -> Result<OptimizationStep> {
            Ok(OptimizationStep {
                step: step_index,
                evaluations: evals,
                energy: cur.energy,
                fmax: max_general_norm(&cur.gradient),
                atomic_fmax: max_row_norm_range(&cur.gradient, 0, atom_rows),
                energy_change,
                max_displacement: displacement,
                step_length,
            })
        };

        let finish = |mut result: OptimizationResult,
                      reason: StopReason,
                      message: String,
                      cur: &Evaluation|
         -> Result<OptimizationResult> {
            result.reason = reason;
            result.converged = reason == StopReason::Converged;
            result.energy = cur.energy;
            result.fmax = max_general_norm(&cur.gradient);
            result.message = message;
            Ok(result)
        };

        let step0 = make_step(0, result.evaluations, &current, 0.0, 0.0, 0.0)?;
        result.history.push(step0);
        if !self.notify(&step0) {
            return finish(
                result,
                StopReason::Interrupted,
                "a callback stopped the run before it started".to_string(),
                &current,
            );
        }
        if max_general_norm(&current.gradient) <= threshold {
            return finish(
                result,
                StopReason::Converged,
                "the starting geometry already meets fmax".to_string(),
                &current,
            );
        }

        self.begin(x.len())?;

        let mut carried_scale = 1.0f64;
        let mut previous_slope = 0.0f64;

        for step_index in 1..=budget {
            let mut proposed = self.direction(x, &current.gradient)?;
            if proposed.len() != x.len() {
                return Err(self.fail("the search direction has the wrong length"));
            }

            if dot(&proposed, &current.gradient)? >= 0.0 {
                self.restart()?;
                proposed = self.steepest_direction(&current.gradient)?;
            }

            let mut slope = dot(&current.gradient, &proposed)?;

            let search_along = |obj: &mut dyn FnMut(&[f64]) -> Result<Evaluation>,
                                cur: &Evaluation,
                                x_cur: &[f64],
                                mut d: Vec<f64>,
                                initial_guess: f64,
                                slope_ref: &mut f64|
             -> Result<LineSearchResult> {
                let mut attempt = search;
                let longest = max_general_norm(&d);
                if longest <= 0.0 {
                    return Ok(LineSearchResult::default());
                }
                let ceiling = (max_step / longest).min(1e6);
                match attempt.kind {
                    LineSearchKind::None => {
                        if longest > max_step {
                            scale(max_step / longest, &mut d);
                            *slope_ref = dot(&cur.gradient, &d)?;
                        }
                    }
                    LineSearchKind::Backtracking => {
                        attempt.max_step = 1.0f64.min(ceiling);
                        attempt.initial_step = attempt.max_step;
                    }
                    LineSearchKind::StrongWolfe => {
                        attempt.max_step = ceiling;
                        let lo = attempt.min_step.min(ceiling);
                        attempt.initial_step = initial_guess.clamp(lo, ceiling);
                    }
                }
                line_search(obj, x_cur, cur, &d, &attempt)
            };

            let mut initial_guess = 1.0;
            if !has_nat_unit {
                initial_guess = carried_scale;
                if previous_slope < 0.0 && slope < 0.0 {
                    initial_guess = carried_scale * previous_slope / slope;
                }
            }

            let mut found =
                search_along(objective, &current, x, proposed, initial_guess, &mut slope)?;
            result.evaluations += found.evaluations;

            if !found.ok {
                self.restart()?;
                let fallback = self.steepest_direction(&current.gradient)?;
                slope = dot(&current.gradient, &fallback)?;
                found = search_along(objective, &current, x, fallback, 1.0, &mut slope)?;
                result.evaluations += found.evaluations;
                carried_scale = 1.0;
                previous_slope = 0.0;
            }
            if !found.ok {
                return finish(
                    result,
                    StopReason::LineSearchFailed,
                    "no downhill step could be found along the search direction".to_string(),
                    &current,
                );
            }

            let dx = subtract(&found.x, x)?;
            let dg = subtract(&found.evaluation.gradient, &current.gradient)?;
            let displacement = max_general_norm(&dx);
            let energy_change = found.evaluation.energy - current.energy;

            if !has_nat_unit && found.step > 0.0 {
                carried_scale = found.step;
                previous_slope = slope;
            }
            self.accept(&dx, &dg)?;
            *x = found.x;
            current = found.evaluation;
            result.steps += 1;

            let step_rec = make_step(
                step_index,
                result.evaluations,
                &current,
                energy_change,
                displacement,
                found.step,
            )?;
            result.history.push(step_rec);
            if !self.notify(&step_rec) {
                return finish(
                    result,
                    StopReason::Interrupted,
                    "a callback stopped the run".to_string(),
                    &current,
                );
            }
            if max_general_norm(&current.gradient) <= threshold {
                let msg = format!("converged in {} steps", result.steps);
                return finish(result, StopReason::Converged, msg, &current);
            }
            if displacement < 1e-12 {
                return finish(
                    result,
                    StopReason::NoProgress,
                    "the step shrank below rounding noise before reaching fmax".to_string(),
                    &current,
                );
            }
        }

        let msg = format!(
            "stopped after {} steps without reaching fmax",
            budget
        );
        finish(result, StopReason::MaxSteps, msg, &current)
    }

    fn run(&mut self, atoms: &mut Atoms) -> Result<OptimizationResult> {
        if atoms.empty() {
            return Err(self.fail("cannot relax an empty structure"));
        }
        let variables: Box<dyn Variables> =
            if !self.parameter("relax_cell").value_or_bool(false)? {
                Box::new(AtomicVariables::new(atoms.size()))
            } else {
                let mut opts = CellVariablesOptions::default();
                opts.cell_factor = self.parameter("cell_factor").value_or_f64(0.0)?;
                opts.pressure = self.parameter("pressure").value_or_f64(0.0)?;
                let mask_val = self.parameter("mask");
                if !mask_val.is_null() {
                    let values = mask_val.as_doubles()?;
                    if values.len() != 6 {
                        return Err(self.fail(
                            "'mask' must have six entries in Voigt order (xx, yy, zz, yz, xz, xy)",
                        ));
                    }
                    opts.mask.copy_from_slice(&values);
                }
                let cell_filter = self.parameter("cell_filter");
                let use_exp = if !cell_filter.is_null() {
                    let s = crate::util::text::canonical_key(cell_filter.as_string()?);
                    matches!(s.as_str(), "exp" | "frechet" | "expcell" | "frechetcell")
                } else {
                    false
                };
                if use_exp {
                    Box::new(ExpCellVariables::new(atoms, opts)?)
                } else {
                    Box::new(CellVariables::new(atoms, opts)?)
                }
            };

        let snapshot_positions = atoms.positions().to_vec();
        let snapshot_cell = *atoms.cell().matrix();
        self.opt_state_mut().atom_rows = variables.atom_rows();
        let mut x = variables.pack(atoms)?;
        let res = {
            let vars = &*variables;
            let mut objective = |trial: &[f64]| -> Result<Evaluation> {
                vars.unpack(trial, atoms)?;
                vars.evaluate(atoms)
            };
            self.minimize(&mut objective, &mut x)
        };
        self.opt_state_mut().atom_rows = 0;
        let result = match res {
            Ok(r) => r,
            Err(err) => {
                // Restore original geometry on calculator/optimizer error
                let _ = atoms.set_cell_matrix(snapshot_cell, false);
                let _ = atoms.set_positions(&snapshot_positions);
                return Err(err);
            }
        };
        variables.unpack(&x, atoms)?;
        Ok(result)
    }
}
