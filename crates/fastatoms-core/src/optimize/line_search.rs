use crate::error::{FastAtomsError, Result};
use crate::optimize::types_math::vector_math::{axpy, dot};
use crate::optimize::types_math::Evaluation;
use crate::util::text::canonical_key;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LineSearchKind {
    None,
    Backtracking,
    StrongWolfe,
}

pub fn line_search_from_string(name: &str) -> Result<LineSearchKind> {
    let key = canonical_key(name);
    match key.as_str() {
        "" | "none" | "off" | "false" | "fixed" => Ok(LineSearchKind::None),
        "backtracking" | "armijo" => Ok(LineSearchKind::Backtracking),
        "wolfe" | "strongwolfe" | "true" => Ok(LineSearchKind::StrongWolfe),
        _ => Err(FastAtomsError::optimizer(format!(
            "unknown line search '{}'; use none, backtracking or wolfe",
            name
        ))),
    }
}

pub fn line_search_name(kind: LineSearchKind) -> &'static str {
    match kind {
        LineSearchKind::None => "none",
        LineSearchKind::Backtracking => "backtracking",
        LineSearchKind::StrongWolfe => "wolfe",
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineSearchOptions {
    pub kind: LineSearchKind,
    pub c1: f64,
    pub c2: f64,
    pub initial_step: f64,
    pub max_step: f64,
    pub min_step: f64,
    pub contraction: f64,
    pub expansion: f64,
    pub max_evaluations: i32,
}

impl Default for LineSearchOptions {
    fn default() -> Self {
        Self {
            kind: LineSearchKind::None,
            c1: 1e-4,
            c2: 0.9,
            initial_step: 1.0,
            max_step: 10.0,
            min_step: 1e-10,
            contraction: 0.5,
            expansion: 2.0,
            max_evaluations: 20,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LineSearchResult {
    pub ok: bool,
    pub step: f64,
    pub evaluation: Evaluation,
    pub x: Vec<f64>,
    pub evaluations: i32,
}

fn shifted(x: &[f64], alpha: f64, direction: &[f64]) -> Result<Vec<f64>> {
    let mut out = x.to_vec();
    axpy(alpha, direction, &mut out)?;
    Ok(out)
}

fn quadratic_minimum(a: f64, phi_a: f64, dphi_a: f64, b: f64, phi_b: f64) -> f64 {
    let width = b - a;
    let denom = 2.0 * (phi_b - phi_a - dphi_a * width);
    if denom.abs() < 1e-300 {
        f64::NAN
    } else {
        a - dphi_a * width * width / denom
    }
}

#[derive(Default)]
struct BestPoint {
    valid: bool,
    step: f64,
    evaluation: Evaluation,
    x: Vec<f64>,
}

impl BestPoint {
    fn offer(&mut self, alpha: f64, evaluation_at: &Evaluation, point: Vec<f64>) {
        if !self.valid || evaluation_at.energy < self.evaluation.energy {
            self.valid = true;
            self.step = alpha;
            self.evaluation = evaluation_at.clone();
            self.x = point;
        }
    }
}

fn backtracking(
    objective: &mut dyn FnMut(&[f64]) -> Result<Evaluation>,
    x: &[f64],
    start: &Evaluation,
    direction: &[f64],
    options: &LineSearchOptions,
    slope: f64,
) -> Result<LineSearchResult> {
    let mut result = LineSearchResult::default();
    let mut best = BestPoint::default();
    let mut alpha = options.initial_step;

    for _ in 0..options.max_evaluations {
        let trial = shifted(x, alpha, direction)?;
        let evaluation = objective(&trial)?;
        result.evaluations += 1;
        best.offer(alpha, &evaluation, trial.clone());

        if evaluation.energy <= start.energy + options.c1 * alpha * slope {
            result.ok = true;
            result.step = alpha;
            result.evaluation = evaluation;
            result.x = trial;
            return Ok(result);
        }

        let mut next = quadratic_minimum(0.0, start.energy, slope, alpha, evaluation.energy);
        if !next.is_finite() || next < 0.1 * alpha || next > 0.9 * alpha {
            next = options.contraction * alpha;
        }
        alpha = next;
        if alpha < options.min_step {
            break;
        }
    }

    if best.valid && best.evaluation.energy < start.energy {
        result.ok = true;
        result.step = best.step;
        result.evaluation = best.evaluation;
        result.x = best.x;
    }
    Ok(result)
}

fn strong_wolfe(
    objective: &mut dyn FnMut(&[f64]) -> Result<Evaluation>,
    x: &[f64],
    start: &Evaluation,
    direction: &[f64],
    options: &LineSearchOptions,
    slope: f64,
) -> Result<LineSearchResult> {
    let mut result = LineSearchResult::default();
    let mut best = BestPoint::default();
    let phi0 = start.energy;
    let dphi0 = slope;

    let zoom = |result: &mut LineSearchResult,
                best: &mut BestPoint,
                objective: &mut dyn FnMut(&[f64]) -> Result<Evaluation>,
                mut lo: f64,
                mut phi_lo: f64,
                mut dphi_lo: f64,
                mut hi: f64,
                mut phi_hi: f64|
     -> Result<bool> {
        while result.evaluations < options.max_evaluations {
            let mut trial_step = quadratic_minimum(lo, phi_lo, dphi_lo, hi, phi_hi);
            let low = lo.min(hi);
            let high = lo.max(hi);
            let margin = 0.1 * (high - low);
            if !trial_step.is_finite() || trial_step < low + margin || trial_step > high - margin {
                trial_step = 0.5 * (lo + hi);
            }

            let trial = shifted(x, trial_step, direction)?;
            let evaluation = objective(&trial)?;
            result.evaluations += 1;
            best.offer(trial_step, &evaluation, trial.clone());
            let phi_j = evaluation.energy;
            let dphi_j = dot(&evaluation.gradient, direction)?;

            if phi_j > phi0 + options.c1 * trial_step * dphi0 || phi_j >= phi_lo {
                hi = trial_step;
                phi_hi = phi_j;
            } else {
                if dphi_j.abs() <= -options.c2 * dphi0 {
                    result.ok = true;
                    result.step = trial_step;
                    result.evaluation = evaluation;
                    result.x = trial;
                    return Ok(true);
                }
                if dphi_j * (hi - lo) >= 0.0 {
                    hi = lo;
                    phi_hi = phi_lo;
                }
                lo = trial_step;
                phi_lo = phi_j;
                dphi_lo = dphi_j;
            }

            if (hi - lo).abs() < options.min_step {
                break;
            }
        }
        Ok(false)
    };

    let mut previous_step = 0.0;
    let mut previous_phi = phi0;
    let mut previous_dphi = dphi0;
    let mut alpha = options.initial_step.min(options.max_step);

    while result.evaluations < options.max_evaluations {
        let trial = shifted(x, alpha, direction)?;
        let evaluation = objective(&trial)?;
        result.evaluations += 1;
        best.offer(alpha, &evaluation, trial.clone());
        let phi_a = evaluation.energy;

        let violates_armijo = phi_a > phi0 + options.c1 * alpha * dphi0;
        let rose_again = result.evaluations > 1 && phi_a >= previous_phi;
        if violates_armijo || rose_again {
            if zoom(
                &mut result,
                &mut best,
                objective,
                previous_step,
                previous_phi,
                previous_dphi,
                alpha,
                phi_a,
            )? {
                return Ok(result);
            }
            break;
        }

        let dphi_a = dot(&evaluation.gradient, direction)?;
        if dphi_a.abs() <= -options.c2 * dphi0 {
            result.ok = true;
            result.step = alpha;
            result.evaluation = evaluation;
            result.x = trial;
            return Ok(result);
        }
        if dphi_a >= 0.0 {
            if zoom(
                &mut result,
                &mut best,
                objective,
                alpha,
                phi_a,
                dphi_a,
                previous_step,
                previous_phi,
            )? {
                return Ok(result);
            }
            break;
        }

        if alpha >= options.max_step {
            break;
        }
        previous_step = alpha;
        previous_phi = phi_a;
        previous_dphi = dphi_a;
        alpha = (alpha * options.expansion).min(options.max_step);
    }

    if best.valid && best.evaluation.energy < phi0 {
        result.ok = true;
        result.step = best.step;
        result.evaluation = best.evaluation;
        result.x = best.x;
    }
    Ok(result)
}

pub fn line_search(
    objective: &mut dyn FnMut(&[f64]) -> Result<Evaluation>,
    x: &[f64],
    start: &Evaluation,
    direction: &[f64],
    options: &LineSearchOptions,
) -> Result<LineSearchResult> {
    let mut result = LineSearchResult::default();
    let slope = dot(&start.gradient, direction)?;
    if !(slope < 0.0) {
        return Ok(result);
    }

    if options.kind == LineSearchKind::None {
        let trial = shifted(x, 1.0, direction)?;
        result.evaluation = objective(&trial)?;
        result.evaluations = 1;
        result.ok = true;
        result.step = 1.0;
        result.x = trial;
        return Ok(result);
    }

    if options.kind == LineSearchKind::Backtracking {
        backtracking(objective, x, start, direction, options, slope)
    } else {
        strong_wolfe(objective, x, start, direction, options, slope)
    }
}
