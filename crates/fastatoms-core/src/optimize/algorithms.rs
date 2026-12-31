use std::collections::VecDeque;

use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;
use crate::optimize::line_search::LineSearchKind;
use crate::optimize::optimizer::{Optimizer, OptimizerState};
use crate::optimize::types_math::vector_math::{axpy, dot, norm, scale, scaled, subtract, SymmetricMatrix};
use crate::util::text::canonical_key;

// ---------------------------------------------------------------------------
// SteepestDescent
// ---------------------------------------------------------------------------

pub struct SteepestDescent {
    state: OptimizerState,
}

impl Default for SteepestDescent {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl SteepestDescent {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            state: OptimizerState::new(parameters)?,
        })
    }
}

impl Optimizer for SteepestDescent {
    fn name(&self) -> &str {
        "sd"
    }

    fn opt_state(&self) -> &OptimizerState {
        &self.state
    }

    fn opt_state_mut(&mut self) -> &mut OptimizerState {
        &mut self.state
    }

    fn begin(&mut self, _ndof: usize) -> Result<()> {
        Ok(())
    }

    fn restart(&mut self) -> Result<()> {
        Ok(())
    }

    fn accept(&mut self, _dx: &[f64], _dg: &[f64]) -> Result<()> {
        Ok(())
    }

    fn direction(&mut self, _x: &[f64], gradient: &[f64]) -> Result<Vec<f64>> {
        self.steepest_direction(gradient)
    }

    fn has_natural_unit_step(&self) -> bool {
        false
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

// ---------------------------------------------------------------------------
// ConjugateGradient
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConjugateGradientVariant {
    PolakRibiere,
    FletcherReeves,
    HestenesStiefel,
}

pub fn cg_variant_from_string(name: &str) -> Result<ConjugateGradientVariant> {
    let stripped: String = canonical_key(name).chars().filter(|&c| c != '+').collect();
    match stripped.as_str() {
        "" | "polakribiere" | "pr" | "prplus" => Ok(ConjugateGradientVariant::PolakRibiere),
        "fletcherreeves" | "fr" => Ok(ConjugateGradientVariant::FletcherReeves),
        "hestenesstiefel" | "hs" => Ok(ConjugateGradientVariant::HestenesStiefel),
        _ => Err(FastAtomsError::optimizer(format!(
            "unknown conjugate gradient variant '{}'; use polak_ribiere, fletcher_reeves or hestenes_stiefel",
            name
        ))),
    }
}

pub fn cg_variant_name(variant: ConjugateGradientVariant) -> &'static str {
    match variant {
        ConjugateGradientVariant::PolakRibiere => "polak_ribiere",
        ConjugateGradientVariant::FletcherReeves => "fletcher_reeves",
        ConjugateGradientVariant::HestenesStiefel => "hestenes_stiefel",
    }
}

pub struct ConjugateGradient {
    state: OptimizerState,
    previous_gradient: Vec<f64>,
    previous_direction: Vec<f64>,
    has_history: bool,
    since_restart: i32,
    ndof: usize,
}

impl Default for ConjugateGradient {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl ConjugateGradient {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            state: OptimizerState::new(parameters)?,
            previous_gradient: Vec::new(),
            previous_direction: Vec::new(),
            has_history: false,
            since_restart: 0,
            ndof: 0,
        })
    }

    pub fn variant(&self) -> Result<ConjugateGradientVariant> {
        let value = self.parameter("variant");
        if value.is_null() {
            Ok(ConjugateGradientVariant::PolakRibiere)
        } else {
            cg_variant_from_string(value.as_string()?)
        }
    }

    pub fn restart_period(&self) -> Result<i32> {
        let value = self.parameter("restart").value_or_i64(0)? as i32;
        if value < 0 {
            return Err(self.fail("'restart' must not be negative"));
        }
        Ok(value)
    }
}

impl Optimizer for ConjugateGradient {
    fn name(&self) -> &str {
        "cg"
    }

    fn opt_state(&self) -> &OptimizerState {
        &self.state
    }

    fn opt_state_mut(&mut self) -> &mut OptimizerState {
        &mut self.state
    }

    fn default_c2(&self) -> f64 {
        0.1
    }

    fn has_natural_unit_step(&self) -> bool {
        false
    }

    fn begin(&mut self, ndof: usize) -> Result<()> {
        self.ndof = ndof;
        self.restart()
    }

    fn restart(&mut self) -> Result<()> {
        self.previous_gradient.clear();
        self.previous_direction.clear();
        self.has_history = false;
        self.since_restart = 0;
        Ok(())
    }

    fn accept(&mut self, _dx: &[f64], _dg: &[f64]) -> Result<()> {
        Ok(())
    }

    fn direction(&mut self, _x: &[f64], gradient: &[f64]) -> Result<Vec<f64>> {
        let rp = self.restart_period()?;
        let period = if rp > 0 { rp } else { self.ndof as i32 };
        let mut force_restart = self.has_history && period > 0 && self.since_restart >= period;

        if self.has_history && !force_restart {
            let overlap = dot(gradient, &self.previous_gradient)?.abs();
            if overlap >= 0.2 * dot(gradient, gradient)? {
                force_restart = true;
            }
        }
        if force_restart {
            self.restart()?;
        }

        let mut d = scaled(-1.0, gradient.to_vec());
        if self.has_history {
            let prev_norm2 = dot(&self.previous_gradient, &self.previous_gradient)?;
            if prev_norm2 > 0.0 {
                let y = subtract(gradient, &self.previous_gradient)?;
                let beta = match self.variant()? {
                    ConjugateGradientVariant::FletcherReeves => {
                        dot(gradient, gradient)? / prev_norm2
                    }
                    ConjugateGradientVariant::PolakRibiere => {
                        (dot(gradient, &y)? / prev_norm2).max(0.0)
                    }
                    ConjugateGradientVariant::HestenesStiefel => {
                        let denom = dot(&self.previous_direction, &y)?;
                        if denom.abs() > 0.0 {
                            (dot(gradient, &y)? / denom).max(0.0)
                        } else {
                            0.0
                        }
                    }
                };
                if beta.is_finite() && beta != 0.0 {
                    axpy(beta, &self.previous_direction, &mut d)?;
                    if dot(&d, gradient)? >= 0.0 {
                        d = scaled(-1.0, gradient.to_vec());
                        self.since_restart = 0;
                    }
                }
            }
        }

        self.previous_gradient = gradient.to_vec();
        self.previous_direction = d.clone();
        self.has_history = true;
        self.since_restart += 1;

        let alpha = self.alpha()?;
        Ok(scaled(1.0 / alpha, d))
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

// ---------------------------------------------------------------------------
// BFGS
// ---------------------------------------------------------------------------

pub struct BFGS {
    state: OptimizerState,
    hessian: SymmetricMatrix,
    ndof: usize,
    first_update: bool,
    skipped: i32,
}

impl Default for BFGS {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl BFGS {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            state: OptimizerState::new(parameters)?,
            hessian: SymmetricMatrix::default(),
            ndof: 0,
            first_update: true,
            skipped: 0,
        })
    }

    pub fn inverse_hessian(&self) -> &SymmetricMatrix {
        &self.hessian
    }

    pub fn skipped_updates(&self) -> i32 {
        self.skipped
    }
}

impl Optimizer for BFGS {
    fn name(&self) -> &str {
        "bfgs"
    }

    fn opt_state(&self) -> &OptimizerState {
        &self.state
    }

    fn opt_state_mut(&mut self) -> &mut OptimizerState {
        &mut self.state
    }

    fn begin(&mut self, ndof: usize) -> Result<()> {
        self.ndof = ndof;
        self.skipped = 0;
        self.restart()
    }

    fn restart(&mut self) -> Result<()> {
        let diag = 1.0 / self.alpha()?;
        self.hessian.reset(self.ndof, diag);
        self.first_update = true;
        Ok(())
    }

    fn direction(&mut self, _x: &[f64], gradient: &[f64]) -> Result<Vec<f64>> {
        if self.hessian.size() != gradient.len() {
            let diag = 1.0 / self.alpha()?;
            self.hessian.reset(gradient.len(), diag);
        }
        Ok(scaled(-1.0, self.hessian.apply(gradient)?))
    }

    fn accept(&mut self, dx: &[f64], dg: &[f64]) -> Result<()> {
        let sy = dot(dx, dg)?;
        let ss = dot(dx, dx)?;
        let yy = dot(dg, dg)?;
        if !(sy > 1e-12 * (ss * yy).sqrt()) || !sy.is_finite() {
            self.skipped += 1;
            return Ok(());
        }
        if self.first_update && self.parameter("initial_scaling").value_or_bool(true)? {
            self.hessian.reset(dx.len(), sy / yy);
        }
        self.first_update = false;

        let hy = self.hessian.apply(dg)?;
        let yhy = dot(dg, &hy)?;
        let rho = 1.0 / sy;
        self.hessian
            .add_symmetric_updates(-rho, dx, &hy, rho * rho * yhy + rho);
        Ok(())
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

// ---------------------------------------------------------------------------
// LBFGS
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Correction {
    s: Vec<f64>,
    y: Vec<f64>,
    rho: f64,
}

pub struct LBFGS {
    state: OptimizerState,
    history: VecDeque<Correction>,
    skipped: i32,
}

impl Default for LBFGS {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl LBFGS {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            state: OptimizerState::new(parameters)?,
            history: VecDeque::new(),
            skipped: 0,
        })
    }

    pub fn memory(&self) -> Result<usize> {
        let value = self.parameter("memory").value_or_i64(10)?;
        if value < 1 {
            return Err(self.fail("'memory' must be at least 1"));
        }
        Ok(value as usize)
    }

    pub fn history_size(&self) -> usize {
        self.history.len()
    }

    pub fn skipped_updates(&self) -> i32 {
        self.skipped
    }
}

/// Packwood et al. (JCP 144, 164109 (2016)) exponential preconditioner:
/// constructs the symmetric positive-definite N×N bond-graph Laplacian
/// `L_ij = -mu * exp(-A * (r_ij / r_nn - 1))`, `L_ii = c_stab + Σ_{j≠i} |L_ij|`,
/// and solves `L z = q` per Cartesian component via Conjugate Gradient.
fn apply_packwood_preconditioner(
    x: &[f64],
    q: &[f64],
    a_param: f64,
    mu: f64,
    c_stab: f64,
    r_cut_factor: f64,
) -> Vec<f64> {
    let n3 = q.len();
    if n3 == 0 || n3 % 3 != 0 || x.len() != n3 {
        return q.to_vec();
    }
    let nat = n3 / 3;
    if nat <= 1 {
        return q.iter().map(|&v| v / c_stab.max(1e-6)).collect();
    }

    // Estimate characteristic nearest-neighbor distance r_nn
    let mut r_nn = f64::INFINITY;
    for i in 0..nat {
        let mut best_i = f64::INFINITY;
        for j in 0..nat {
            if i == j {
                continue;
            }
            let dx = x[3 * i] - x[3 * j];
            let dy = x[3 * i + 1] - x[3 * j + 1];
            let dz = x[3 * i + 2] - x[3 * j + 2];
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d > 1e-6 {
                best_i = best_i.min(d);
            }
        }
        if best_i.is_finite() {
            r_nn = r_nn.min(best_i);
        }
    }
    if !r_nn.is_finite() || r_nn < 0.2 {
        r_nn = 1.5;
    }
    let r_cut = r_cut_factor.max(1.5) * r_nn;
    let r_cut2 = r_cut * r_cut;

    // Build sparse symmetric Laplacian rows
    let mut diag = vec![c_stab.max(1e-4); nat];
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nat];
    for i in 0..nat {
        for j in (i + 1)..nat {
            let dx = x[3 * i] - x[3 * j];
            let dy = x[3 * i + 1] - x[3 * j + 1];
            let dz = x[3 * i + 2] - x[3 * j + 2];
            let r2 = dx * dx + dy * dy + dz * dz;
            if r2 <= r_cut2 && r2 > 1e-12 {
                let r = r2.sqrt();
                let w = mu * (-a_param * (r / r_nn - 1.0)).exp();
                diag[i] += w;
                diag[j] += w;
                adj[i].push((j, w));
                adj[j].push((i, w));
            }
        }
    }

    // Solve (L ⊗ I_3) z = q via Jacobi-preconditioned Conjugate Gradient
    let apply_l = |v: &[f64], out: &mut [f64]| {
        for i in 0..nat {
            let mut sum = diag[i] * v[i];
            for &(j, w) in &adj[i] {
                sum -= w * v[j];
            }
            out[i] = sum;
        }
    };

    let mut result = vec![0.0; n3];
    let mut rhs = vec![0.0; nat];
    let mut z = vec![0.0; nat];
    let mut r = vec![0.0; nat];
    let mut p = vec![0.0; nat];
    let mut ap = vec![0.0; nat];
    let mut y = vec![0.0; nat];

    for comp in 0..3 {
        let mut rhs_norm2 = 0.0;
        for i in 0..nat {
            rhs[i] = q[3 * i + comp];
            rhs_norm2 += rhs[i] * rhs[i];
            z[i] = 0.0;
            r[i] = rhs[i];
            y[i] = r[i] / diag[i];
            p[i] = y[i];
        }
        if rhs_norm2 < 1e-30 {
            continue;
        }
        let mut rz: f64 = r.iter().zip(y.iter()).map(|(&a, &b)| a * b).sum();
        let tol2 = 1e-16 * rhs_norm2;
        for _ in 0..(nat.min(64) + 16) {
            apply_l(&p, &mut ap);
            let pap: f64 = p.iter().zip(ap.iter()).map(|(&a, &b)| a * b).sum();
            if pap <= 1e-30 {
                break;
            }
            let alpha = rz / pap;
            let mut r_norm2 = 0.0;
            for i in 0..nat {
                z[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                r_norm2 += r[i] * r[i];
            }
            if r_norm2 <= tol2 {
                break;
            }
            let mut rz_new = 0.0;
            for i in 0..nat {
                y[i] = r[i] / diag[i];
                rz_new += r[i] * y[i];
            }
            let beta = rz_new / rz.max(1e-30);
            for i in 0..nat {
                p[i] = y[i] + beta * p[i];
            }
            rz = rz_new;
        }
        for i in 0..nat {
            result[3 * i + comp] = z[i];
        }
    }
    result
}

impl Optimizer for LBFGS {
    fn name(&self) -> &str {
        "lbfgs"
    }

    fn opt_state(&self) -> &OptimizerState {
        &self.state
    }

    fn opt_state_mut(&mut self) -> &mut OptimizerState {
        &mut self.state
    }

    fn begin(&mut self, _ndof: usize) -> Result<()> {
        self.skipped = 0;
        self.restart()
    }

    fn restart(&mut self) -> Result<()> {
        self.history.clear();
        Ok(())
    }

    fn accept(&mut self, dx: &[f64], dg: &[f64]) -> Result<()> {
        let sy = dot(dx, dg)?;
        let ss = dot(dx, dx)?;
        let yy = dot(dg, dg)?;
        if !(sy > 1e-12 * (ss * yy).sqrt()) || !sy.is_finite() {
            self.skipped += 1;
            return Ok(());
        }
        let mem = self.memory()?;
        self.history.push_back(Correction {
            s: dx.to_vec(),
            y: dg.to_vec(),
            rho: 1.0 / sy,
        });
        while self.history.len() > mem {
            self.history.pop_front();
        }
        Ok(())
    }

    fn direction(&mut self, x: &[f64], gradient: &[f64]) -> Result<Vec<f64>> {
        let precond = self
            .parameter("preconditioner")
            .value_or_str("none")?
            .to_ascii_lowercase();
        let use_exp = precond == "exp" || precond == "packwood";
        let precond_a = self.parameter("precond_a").value_or_f64(3.0)?;
        let precond_mu = self.parameter("precond_mu").value_or_f64(1.0)?;
        let precond_c = self.parameter("precond_c_stab").value_or_f64(0.1)?;

        if self.history.is_empty() {
            if use_exp {
                let p_inv_g =
                    apply_packwood_preconditioner(x, gradient, precond_a, precond_mu, precond_c, 2.5);
                return Ok(scaled(-1.0 / self.alpha()?, p_inv_g));
            }
            return self.steepest_direction(gradient);
        }
        let m = self.history.len();
        let mut q = gradient.to_vec();
        let mut alphas = vec![0.0; m];

        for k in (0..m).rev() {
            let c = &self.history[k];
            let a = c.rho * dot(&c.s, &q)?;
            alphas[k] = a;
            axpy(-a, &c.y, &mut q)?;
        }

        if use_exp {
            q = apply_packwood_preconditioner(x, &q, precond_a, precond_mu, precond_c, 2.5);
        } else {
            let newest = self.history.back().unwrap();
            let mut gamma = 1.0 / self.alpha()?;
            if self.parameter("initial_scaling").value_or_bool(true)? {
                let yy = dot(&newest.y, &newest.y)?;
                if yy > 0.0 {
                    gamma = dot(&newest.s, &newest.y)? / yy;
                }
            }
            scale(gamma, &mut q);
        }

        for k in 0..m {
            let c = &self.history[k];
            let beta = c.rho * dot(&c.y, &q)?;
            axpy(alphas[k] - beta, &c.s, &mut q)?;
        }
        Ok(scaled(-1.0, q))
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

// ---------------------------------------------------------------------------
// Fire (FIRE 2.0: Guénolé et al. 2020, Comput. Mater. Sci. 175, 109584)
// ---------------------------------------------------------------------------

pub struct Fire {
    state: OptimizerState,
    velocity: Vec<f64>,
    last_step: Vec<f64>,
    dt: f64,
    mixing: f64,
    downhill: i32,
    first_step: bool,
}

impl Default for Fire {
    fn default() -> Self {
        Self::new(Value::empty_map()).expect("empty map is valid")
    }
}

impl Fire {
    pub fn new(parameters: Value) -> Result<Self> {
        Ok(Self {
            state: OptimizerState::new(parameters)?,
            velocity: Vec::new(),
            last_step: Vec::new(),
            dt: 0.1,
            mixing: 0.1,
            downhill: 0,
            first_step: true,
        })
    }

    pub fn timestep(&self) -> f64 {
        self.dt
    }

    pub fn mixing(&self) -> f64 {
        self.mixing
    }

    pub fn downhill_steps(&self) -> i32 {
        self.downhill
    }

    fn initial_timestep(&self) -> Result<f64> {
        let p = self.parameter("dt");
        let value = if !p.is_null() {
            p.as_double()?
        } else {
            self.parameter("timestep").value_or_f64(0.1)?
        };
        if !(value > 0.0) {
            return Err(self.fail("'dt' must be positive"));
        }
        Ok(value)
    }

    fn maximum_timestep(&self) -> Result<f64> {
        let value = self.parameter("dt_max").value_or_f64(1.0)?;
        if !(value > 0.0) {
            return Err(self.fail("'dt_max' must be positive"));
        }
        Ok(value)
    }

    fn minimum_timestep(&self) -> Result<f64> {
        let default_min = 0.02 * self.initial_timestep()?;
        let value = self.parameter("dt_min").value_or_f64(default_min)?;
        if !(value > 0.0) {
            return Err(self.fail("'dt_min' must be positive"));
        }
        Ok(value)
    }

    fn initial_mixing(&self) -> Result<f64> {
        let p = self.parameter("mixing");
        let value = if !p.is_null() {
            p.as_double()?
        } else {
            self.parameter("f_alpha_start").value_or_f64(0.1)?
        };
        if !(value > 0.0) || value > 1.0 {
            return Err(self.fail("'mixing' must be in (0, 1]"));
        }
        Ok(value)
    }
}

impl Optimizer for Fire {
    fn name(&self) -> &str {
        "fire"
    }

    fn opt_state(&self) -> &OptimizerState {
        &self.state
    }

    fn opt_state_mut(&mut self) -> &mut OptimizerState {
        &mut self.state
    }

    fn default_line_search(&self) -> LineSearchKind {
        LineSearchKind::None
    }

    fn begin(&mut self, ndof: usize) -> Result<()> {
        self.velocity = vec![0.0; ndof];
        self.last_step = vec![0.0; ndof];
        self.dt = self.initial_timestep()?;
        self.mixing = self.initial_mixing()?;
        self.downhill = 0;
        self.first_step = true;
        Ok(())
    }

    fn restart(&mut self) -> Result<()> {
        self.velocity.fill(0.0);
        self.last_step.fill(0.0);
        self.dt = self.initial_timestep()?;
        self.mixing = self.initial_mixing()?;
        self.downhill = 0;
        self.first_step = true;
        Ok(())
    }

    fn accept(&mut self, dx: &[f64], _dg: &[f64]) -> Result<()> {
        if self.last_step.len() != dx.len() {
            self.last_step = dx.to_vec();
        } else {
            self.last_step.copy_from_slice(dx);
        }
        Ok(())
    }

    fn direction(&mut self, _x: &[f64], gradient: &[f64]) -> Result<Vec<f64>> {
        let n = gradient.len();
        if self.velocity.len() != n {
            self.velocity = vec![0.0; n];
            self.last_step = vec![0.0; n];
            self.first_step = true;
        }

        let dt_max = self.maximum_timestep()?;
        let dt_min = self.minimum_timestep()?;
        let n_min = self.parameter("n_min").value_or_i64(5)? as i32;
        let f_inc = self.parameter("f_inc").value_or_f64(1.1)?;
        let f_dec = self.parameter("f_dec").value_or_f64(0.5)?;
        let f_alpha = self.parameter("f_alpha").value_or_f64(0.99)?;
        let rollback = self.parameter("rollback").value_or_bool(true)?;

        let force: Vec<f64> = gradient.iter().map(|&g| -g).collect();
        let power = dot(&force, &self.velocity)?;

        if self.first_step {
            // Do NOT halve dt on step 1 when velocity is initialized to zero.
            self.first_step = false;
        } else if power > 0.0 {
            let speed = norm(&self.velocity)?;
            let force_norm = norm(&force)?;
            if force_norm > 0.0 {
                let sc = self.mixing * speed / force_norm;
                for k in 0..n {
                    self.velocity[k] = (1.0 - self.mixing) * self.velocity[k] + sc * force[k];
                }
            }
            self.downhill += 1;
            if self.downhill > n_min {
                self.dt = (self.dt * f_inc).min(dt_max);
                self.mixing *= f_alpha;
            }
        } else {
            self.velocity.fill(0.0);
            self.downhill = 0;
            self.dt = (self.dt * f_dec).max(dt_min);
            self.mixing = self.initial_mixing()?;
            // FIRE 2.0 uphill half-step rollback + fresh downhill Euler step
            if rollback && !self.last_step.is_empty() {
                for k in 0..n {
                    self.velocity[k] = self.dt * force[k];
                }
                let mut step: Vec<f64> = (0..n)
                    .map(|k| -0.5 * self.last_step[k] + self.dt * self.velocity[k])
                    .collect();
                // Ensure proposed step remains a descent direction (required by Optimizer::minimize)
                if dot(&step, gradient)? >= 0.0 {
                    step = self.velocity.iter().map(|&v| self.dt * v).collect();
                }
                return Ok(step);
            }
        }

        // Semi-implicit Euler (FIRE 2.0): v <- v + dt * F, dx = dt * v
        for k in 0..n {
            self.velocity[k] += self.dt * force[k];
        }
        let mut step: Vec<f64> = self.velocity.iter().map(|&v| self.dt * v).collect();
        // Synchronize velocity if step exceeds max_step so momentum doesn't overshoot.
        let max_s = self.max_step()?;
        let longest = crate::optimize::types_math::vector_math::max_general_norm(&step);
        if longest > max_s && longest > 0.0 {
            let factor = max_s / longest;
            for k in 0..n {
                step[k] *= factor;
                self.velocity[k] *= factor;
            }
        }
        Ok(step)
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}
