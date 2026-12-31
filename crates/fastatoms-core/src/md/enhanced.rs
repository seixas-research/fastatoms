//! Enhanced sampling and quantum nuclear dynamics in pure Rust:
//! - Collective variables (`Distance`, `BondAngle`, `Coordination`) with exact
//!   analytical gradients (minimum-image aware).
//! - Umbrella sampling (`UmbrellaBias`) and 1D WHAM free-energy reconstruction
//!   (`wham_1d`).
//! - Standard and well-tempered metadynamics (`MetadynamicsBias`) with Gaussian
//!   hill deposition and FES reconstruction.
//! - Ring-Polymer / Path-Integral MD (`RingPolymer`, `PimdConfig`) with exact
//!   normal-mode harmonic spring propagation, centroid coordinates, primitive
//!   quantum kinetic energy estimator, and radius of gyration.

use std::f64::consts::{PI, TAU};

use rand_distr::{Distribution, StandardNormal};
use rand_mt::Mt64;

use crate::core::atoms::Atoms;
use crate::core::units;
use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};

#[inline]
fn log_sum_exp(values: &[f64]) -> f64 {
    let max_v = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (v - max_v).exp())
        .sum();
    max_v + sum.ln()
}

const KB_EV_PER_K: f64 = 8.617_333_262_145e-5;
/// Reduced Planck constant `ħ` in `eV · fs`.
const HBAR_EV_FS: f64 = 0.658_211_956_9;

/// Analytical collective variable `s(r)`.
#[derive(Clone, Debug, PartialEq)]
pub enum CollectiveVariable {
    /// Pair distance `|r_j - r_i|` (minimum-image aware) in Å.
    Distance { i: usize, j: usize },
    /// Bond angle `∠ijk` (vertex at `j`) in radians.
    BondAngle { i: usize, j: usize, k: usize },
    /// Smooth rational coordination number of atom `i` with respect to `targets`:
    /// `Σ_j (1 - (r_ij / r0)^n) / (1 - (r_ij / r0)^m)`.
    Coordination {
        i: usize,
        targets: Vec<usize>,
        r0: f64,
        n: u32,
        m: u32,
    },
}

impl CollectiveVariable {
    /// Evaluate `(value, gradients)` where `gradients` is a list of
    /// `(atom_index, ∂s/∂r_atom)`.
    pub fn evaluate(&self, atoms: &Atoms) -> Result<(f64, Vec<(usize, Vec3)>)> {
        let nat = atoms.size();
        let pos = atoms.positions();
        let cell = atoms.cell();
        let has_cell = cell.is_invertible();
        let diff = |a: usize, b: usize| -> Vec3 {
            let ra = Vec3::new(pos[3 * a], pos[3 * a + 1], pos[3 * a + 2]);
            let rb = Vec3::new(pos[3 * b], pos[3 * b + 1], pos[3 * b + 2]);
            let d = rb - ra;
            if has_cell {
                cell.minimum_image(d)
            } else {
                d
            }
        };

        match self {
            Self::Distance { i, j } => {
                if *i >= nat || *j >= nat {
                    return Err(FastAtomsError::input("cv::Distance: atom index out of range"));
                }
                let d = diff(*i, *j);
                let r = d.norm();
                if r < 1e-12 {
                    return Ok((0.0, Vec::new()));
                }
                let u = d / r;
                Ok((r, vec![(*i, -u), (*j, u)]))
            }
            Self::BondAngle { i, j, k } => {
                if *i >= nat || *j >= nat || *k >= nat {
                    return Err(FastAtomsError::input("cv::BondAngle: atom index out of range"));
                }
                let v1 = diff(*j, *i);
                let v2 = diff(*j, *k);
                let r1 = v1.norm();
                let r2 = v2.norm();
                if r1 < 1e-12 || r2 < 1e-12 {
                    return Ok((0.0, Vec::new()));
                }
                let u1 = v1 / r1;
                let u2 = v2 / r2;
                let cos_t = u1.dot(u2).clamp(-1.0, 1.0);
                let theta = cos_t.acos();
                let sin_t = (1.0 - cos_t * cos_t).max(1e-12).sqrt();
                let gi = (u1 * cos_t - u2) / (r1 * sin_t);
                let gk = (u2 * cos_t - u1) / (r2 * sin_t);
                let gj = -(gi + gk);
                Ok((theta, vec![(*i, gi), (*j, gj), (*k, gk)]))
            }
            Self::Coordination {
                i,
                targets,
                r0,
                n,
                m,
            } => {
                if *i >= nat {
                    return Err(FastAtomsError::input(
                        "cv::Coordination: atom index out of range",
                    ));
                }
                if !(*r0 > 0.0) || *n == 0 || *m <= *n {
                    return Err(FastAtomsError::input(
                        "cv::Coordination: require r0 > 0 and 0 < n < m",
                    ));
                }
                let mut val = 0.0;
                let mut grad_i = Vec3::default();
                let mut grads = Vec::with_capacity(targets.len() + 1);
                for &j in targets {
                    if j >= nat || j == *i {
                        continue;
                    }
                    let d = diff(*i, j);
                    let r = d.norm();
                    if r < 1e-12 {
                        val += 1.0;
                        continue;
                    }
                    let x = r / *r0;
                    let (f, df_dx) = if (x - 1.0).abs() < 1e-7 {
                        let nf = *n as f64;
                        let mf = *m as f64;
                        (nf / mf, -0.5 * nf * (mf - nf) / mf)
                    } else {
                        let xn = x.powi(*n as i32);
                        let xm = x.powi(*m as i32);
                        let num = 1.0 - xn;
                        let den = 1.0 - xm;
                        let f = num / den;
                        let dnum = -(*n as f64) * xn / x;
                        let dden = -(*m as f64) * xm / x;
                        (f, (dnum * den - num * dden) / (den * den))
                    };
                    val += f;
                    let u = d / r;
                    let gj = u * (df_dx / *r0);
                    grad_i -= gj;
                    grads.push((j, gj));
                }
                grads.push((*i, grad_i));
                Ok((val, grads))
            }
        }
    }
}

/// Harmonic umbrella sampling restraint `U_bias(s) = 0.5 * k * (s - s0)^2`.
#[derive(Clone, Debug, PartialEq)]
pub struct UmbrellaBias {
    pub cv: CollectiveVariable,
    pub target: f64,
    pub spring_k: f64,
}

impl UmbrellaBias {
    pub fn new(cv: CollectiveVariable, target: f64, spring_k: f64) -> Self {
        Self {
            cv,
            target,
            spring_k,
        }
    }

    /// Evaluate `(cv_value, bias_energy_ev, biasing_forces_flat)`.
    pub fn evaluate(&self, atoms: &Atoms) -> Result<(f64, f64, Vec<f64>)> {
        let (s, grads) = self.cv.evaluate(atoms)?;
        let ds = s - self.target;
        let energy = 0.5 * self.spring_k * ds * ds;
        let mut forces = vec![0.0; 3 * atoms.size()];
        let pref = -self.spring_k * ds;
        for (idx, g) in grads {
            forces[3 * idx] += pref * g.x;
            forces[3 * idx + 1] += pref * g.y;
            forces[3 * idx + 2] += pref * g.z;
        }
        Ok((s, energy, forces))
    }
}

/// 1D Weighted Histogram Analysis Method (WHAM) for reconstructing the
/// unbiased potential of mean force `F(s)` from umbrella sampling windows.
///
/// Each entry in `windows` is `(bias, samples)`.
pub fn wham_1d(
    windows: &[(UmbrellaBias, &[f64])],
    temperature_k: f64,
    bins: usize,
    s_min: f64,
    s_max: f64,
    max_iters: usize,
    tolerance: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if windows.is_empty() || bins < 2 || !(s_max > s_min) || !(temperature_k > 0.0) {
        return Err(FastAtomsError::input("wham_1d: invalid inputs"));
    }
    let beta = 1.0 / (KB_EV_PER_K * temperature_k);
    let ds = (s_max - s_min) / bins as f64;
    let centers: Vec<f64> = (0..bins).map(|b| s_min + (b as f64 + 0.5) * ds).collect();

    let mut total_hist = vec![0.0_f64; bins];
    let mut counts: Vec<f64> = Vec::with_capacity(windows.len());
    for (_, samples) in windows {
        let mut n_win = 0.0_f64;
        for &s in *samples {
            if s >= s_min && s <= s_max {
                let b = (((s - s_min) / ds).floor() as usize).min(bins - 1);
                total_hist[b] += 1.0;
                n_win += 1.0;
            }
        }
        counts.push(n_win);
    }

    let mut f_win = vec![0.0; windows.len()];
    let mut log_prob = vec![f64::NEG_INFINITY; bins];
    let mut terms = Vec::with_capacity(windows.len().max(bins));

    // Numerically stable log-sum-exp WHAM iteration (immune to exp() overflow/underflow).
    for _ in 0..max_iters {
        let mut max_df = 0.0f64;
        for b in 0..bins {
            if total_hist[b] <= 0.0 {
                log_prob[b] = f64::NEG_INFINITY;
                continue;
            }
            let s = centers[b];
            terms.clear();
            for (wi, (bias, _)) in windows.iter().enumerate() {
                if counts[wi] > 0.0 {
                    let u = 0.5 * bias.spring_k * (s - bias.target).powi(2);
                    terms.push(counts[wi].ln() + beta * (f_win[wi] - u));
                }
            }
            let log_denom = log_sum_exp(&terms);
            log_prob[b] = if log_denom.is_finite() {
                total_hist[b].ln() - log_denom
            } else {
                f64::NEG_INFINITY
            };
        }

        let mut f_new = vec![0.0; windows.len()];
        for (wi, (bias, _)) in windows.iter().enumerate() {
            terms.clear();
            for b in 0..bins {
                if log_prob[b].is_finite() {
                    let s = centers[b];
                    let u = 0.5 * bias.spring_k * (s - bias.target).powi(2);
                    terms.push(log_prob[b] - beta * u);
                }
            }
            let lse = log_sum_exp(&terms);
            f_new[wi] = if lse.is_finite() { -lse / beta } else { 0.0 };
        }
        let shift = f_new[0];
        for v in &mut f_new {
            *v -= shift;
        }
        for wi in 0..windows.len() {
            max_df = max_df.max((f_new[wi] - f_win[wi]).abs());
        }
        f_win = f_new;
        if max_df < tolerance {
            break;
        }
    }

    let max_log_p = log_prob
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let fes: Vec<f64> = log_prob
        .iter()
        .map(|&lp| {
            if lp.is_finite() && max_log_p.is_finite() {
                -(lp - max_log_p) / beta
            } else {
                f64::INFINITY
            }
        })
        .collect();
    Ok((centers, fes))
}

/// A single deposited Gaussian hill in 1D metadynamics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianHill {
    pub center: f64,
    pub height_ev: f64,
    pub width: f64,
}

/// Standard or well-tempered 1D metadynamics bias potential.
#[derive(Clone, Debug, PartialEq)]
pub struct MetadynamicsBias {
    pub cv: CollectiveVariable,
    pub hill_height_ev: f64,
    pub hill_width: f64,
    pub stride: usize,
    /// Bias factor `γ = (T + ΔT) / T`. Set `None` for standard metadynamics.
    pub bias_factor: Option<f64>,
    pub temperature_k: f64,
    pub hills: Vec<GaussianHill>,
}

impl MetadynamicsBias {
    pub fn new(
        cv: CollectiveVariable,
        hill_height_ev: f64,
        hill_width: f64,
        stride: usize,
        temperature_k: f64,
    ) -> Self {
        Self {
            cv,
            hill_height_ev,
            hill_width,
            stride: stride.max(1),
            bias_factor: None,
            temperature_k,
            hills: Vec::new(),
        }
    }

    /// Enable well-tempered metadynamics with bias factor `gamma > 1`.
    pub fn well_tempered(mut self, gamma: f64) -> Result<Self> {
        if !(gamma > 1.0) || !gamma.is_finite() {
            return Err(FastAtomsError::input(
                "metadynamics: bias_factor γ must be > 1",
            ));
        }
        self.bias_factor = Some(gamma);
        Ok(self)
    }

    /// Evaluate the accumulated bias potential `V(s)` and derivative `∂V/∂s`.
    pub fn potential_and_deriv(&self, s: f64) -> (f64, f64) {
        let mut v = 0.0;
        let mut dv = 0.0;
        for h in &self.hills {
            let inv_w2 = 1.0 / (h.width * h.width);
            let ds = s - h.center;
            let g = h.height_ev * (-0.5 * ds * ds * inv_w2).exp();
            v += g;
            dv += -g * ds * inv_w2;
        }
        (v, dv)
    }

    /// Deposit a new Gaussian hill at the current CV value (applying
    /// well-tempered height scaling if enabled).
    pub fn deposit(&mut self, s: f64) -> GaussianHill {
        let height_ev = if let Some(gamma) = self.bias_factor {
            let (v_cur, _) = self.potential_and_deriv(s);
            let kb_dt = KB_EV_PER_K * self.temperature_k * (gamma - 1.0);
            self.hill_height_ev * (-v_cur / kb_dt).exp()
        } else {
            self.hill_height_ev
        };
        let hill = GaussianHill {
            center: s,
            height_ev,
            width: self.hill_width,
        };
        self.hills.push(hill);
        hill
    }

    /// Evaluate `(cv_value, bias_energy_ev, biasing_forces_flat)` and deposit
    /// a hill when `step > 0 && step % stride == 0`.
    pub fn step_and_evaluate(
        &mut self,
        atoms: &Atoms,
        step: usize,
    ) -> Result<(f64, f64, Vec<f64>)> {
        let (s, grads) = self.cv.evaluate(atoms)?;
        if step > 0 && step % self.stride == 0 {
            self.deposit(s);
        }
        let (v, dv_ds) = self.potential_and_deriv(s);
        let mut forces = vec![0.0; 3 * atoms.size()];
        let pref = -dv_ds;
        for (idx, g) in grads {
            forces[3 * idx] += pref * g.x;
            forces[3 * idx + 1] += pref * g.y;
            forces[3 * idx + 2] += pref * g.z;
        }
        Ok((s, v, forces))
    }

    /// Reconstruct the free-energy surface `F(s)` on `grid` (shifted so min = 0).
    pub fn reconstruct_fes(&self, grid: &[f64]) -> Vec<f64> {
        let scale = if let Some(gamma) = self.bias_factor {
            -gamma / (gamma - 1.0)
        } else {
            -1.0
        };
        let mut fes: Vec<f64> = grid
            .iter()
            .map(|&s| scale * self.potential_and_deriv(s).0)
            .collect();
        let min_f = fes.iter().copied().fold(f64::INFINITY, f64::min);
        if min_f.is_finite() {
            for v in &mut fes {
                *v -= min_f;
            }
        }
        fes
    }
}

/// Configuration for Ring-Polymer / Path-Integral Molecular Dynamics (`PIMD`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PimdConfig {
    /// Number of imaginary-time Trotter beads `P >= 1`.
    pub n_beads: usize,
    /// Target temperature `T` in K.
    pub temperature_k: f64,
    /// Time step in fs.
    pub timestep_fs: f64,
}

impl Default for PimdConfig {
    fn default() -> Self {
        Self {
            n_beads: 8,
            temperature_k: 300.0,
            timestep_fs: 0.5,
        }
    }
}

/// Classical-isomorphic ring polymer of `P` coupled `Atoms` beads.
#[derive(Clone, Debug)]
pub struct RingPolymer {
    pub config: PimdConfig,
    pub beads: Vec<Atoms>,
    /// Velocities per bead in internal units (`Å / internal_time`), length `3 * nat`.
    pub velocities: Vec<Vec<f64>>,
    /// Ring-polymer angular frequency `ω_P = sqrt(P) k_B T / ħ` in `1 / fs`.
    pub omega_p_inv_fs: f64,
}

impl RingPolymer {
    pub fn new(initial: &Atoms, config: PimdConfig) -> Result<Self> {
        if config.n_beads == 0 {
            return Err(FastAtomsError::input("pimd: n_beads must be >= 1"));
        }
        if !(config.temperature_k > 0.0) || !config.temperature_k.is_finite() {
            return Err(FastAtomsError::input("pimd: temperature_k must be positive"));
        }
        if !(config.timestep_fs > 0.0) || !config.timestep_fs.is_finite() {
            return Err(FastAtomsError::input("pimd: timestep_fs must be positive"));
        }
        let nat = initial.size();
        let beads = vec![initial.clone(); config.n_beads];
        let velocities = vec![vec![0.0; 3 * nat]; config.n_beads];
        let omega_p_inv_fs =
            (config.n_beads as f64).sqrt() * KB_EV_PER_K * config.temperature_k / HBAR_EV_FS;
        Ok(Self {
            config,
            beads,
            velocities,
            omega_p_inv_fs,
        })
    }

    /// Compute centroid positions (average over all `P` beads), length `3 * nat`.
    pub fn centroid_positions(&self) -> Vec<f64> {
        let nat = self.beads[0].size();
        let inv_p = 1.0 / self.config.n_beads as f64;
        let mut out = vec![0.0; 3 * nat];
        for bead in &self.beads {
            let pos = bead.positions();
            for k in 0..out.len() {
                out[k] += pos[k] * inv_p;
            }
        }
        out
    }

    /// Compute mean ring-polymer radius of gyration per atom (in Å), quantifying
    /// quantum nuclear delocalization.
    pub fn radii_of_gyration(&self) -> Vec<f64> {
        let nat = self.beads[0].size();
        let inv_p = 1.0 / self.config.n_beads as f64;
        let centroid = self.centroid_positions();
        let mut rg2 = vec![0.0; nat];
        for bead in &self.beads {
            let pos = bead.positions();
            for i in 0..nat {
                let mut d2 = 0.0;
                for a in 0..3 {
                    let d = pos[3 * i + a] - centroid[3 * i + a];
                    d2 += d * d;
                }
                rg2[i] += d2 * inv_p;
            }
        }
        rg2.into_iter().map(f64::sqrt).collect()
    }

    /// Ring-polymer spring potential energy `U_spring` in eV.
    pub fn spring_energy_ev(&self) -> f64 {
        let p = self.config.n_beads;
        if p <= 1 {
            return 0.0;
        }
        let nat = self.beads[0].size();
        let masses = self.beads[0].masses();
        // Convert m [amu] * ω_P² [1/fs²] * r² [Å²] -> eV using internal unit fs.
        let omega_int = self.omega_p_inv_fs / units::fs;
        let w2 = omega_int * omega_int;
        let mut energy = 0.0;
        for k in 0..p {
            let r0 = self.beads[k].positions();
            let r1 = self.beads[(k + 1) % p].positions();
            for i in 0..nat {
                let mut d2 = 0.0;
                for a in 0..3 {
                    let d = r1[3 * i + a] - r0[3 * i + a];
                    d2 += d * d;
                }
                energy += 0.5 * masses[i] * w2 * d2;
            }
        }
        energy
    }

    /// Primitive quantum kinetic energy estimator (in eV):
    /// `K_prim = (3 N P / 2) k_B T - U_spring`.
    pub fn primitive_kinetic_energy_ev(&self) -> f64 {
        let n = self.beads[0].size() as f64;
        let p = self.config.n_beads as f64;
        1.5 * n * p * KB_EV_PER_K * self.config.temperature_k - self.spring_energy_ev()
    }

    /// Centroid-virial quantum kinetic energy estimator (Herman-Bruskin-Berne 1982)
    /// in eV: `K_cv = (3 N / 2) k_B T - (1 / (2 P)) Σ_{k,i} (r_{k,i} - r̄_i) · F_{k,i}`.
    /// Unlike `primitive_kinetic_energy_ev`, its statistical variance does NOT grow with `P`.
    pub fn centroid_virial_kinetic_energy_ev(
        &self,
        forces_per_bead: &[Vec<f64>],
    ) -> Result<f64> {
        let p = self.config.n_beads;
        if forces_per_bead.len() != p {
            return Err(FastAtomsError::input(
                "pimd: forces_per_bead length must equal n_beads",
            ));
        }
        let nat = self.beads[0].size();
        let centroid = self.centroid_positions();
        let mut virial = 0.0;
        for k in 0..p {
            let pos = self.beads[k].positions();
            let f = &forces_per_bead[k];
            for idx in 0..(3 * nat) {
                virial += (pos[idx] - centroid[idx]) * f[idx];
            }
        }
        Ok(1.5 * (nat as f64) * KB_EV_PER_K * self.config.temperature_k
            - 0.5 * virial / (p as f64))
    }

    /// Apply a physical-force half-kick (`dt / 2`) using the scaled ring-polymer
    /// Hamiltonian `H = H_P / P` (so physical forces are scaled by `1 / P` to
    /// match `ω_eff = sqrt(P) k_B T / ħ` at temperature `T`).
    pub fn half_kick(&mut self, forces_per_bead: &[Vec<f64>]) -> Result<()> {
        let p = self.config.n_beads;
        if forces_per_bead.len() != p {
            return Err(FastAtomsError::input(
                "pimd: forces_per_bead length must equal n_beads",
            ));
        }
        let nat = self.beads[0].size();
        let masses = self.beads[0].masses().to_vec();
        let half_dt = 0.5 * self.config.timestep_fs * units::fs;
        let inv_p = 1.0 / (p as f64);
        for k in 0..p {
            let f = &forces_per_bead[k];
            let v = &mut self.velocities[k];
            for i in 0..nat {
                let scale = half_dt * inv_p / masses[i];
                for a in 0..3 {
                    v[3 * i + a] += f[3 * i + a] * scale;
                }
            }
        }
        Ok(())
    }

    /// Exact free-ring-polymer normal-mode propagation for one full step `dt`.
    pub fn propagate_free_ring_polymer(&mut self) {
        let p = self.config.n_beads;
        let nat = self.beads[0].size();
        let dt = self.config.timestep_fs * units::fs;
        let omega_int = self.omega_p_inv_fs / units::fs;

        if p == 1 {
            let pos = self.beads[0].positions_mut();
            let v = &self.velocities[0];
            for k in 0..pos.len() {
                pos[k] += v[k] * dt;
            }
            return;
        }

        let inv_sqrt_p = 1.0 / (p as f64).sqrt();
        let mut q_re = vec![0.0; p];
        let mut q_im = vec![0.0; p];
        let mut p_re = vec![0.0; p];
        let mut p_im = vec![0.0; p];

        for coord in 0..(3 * nat) {
            for m in 0..p {
                let mut sr = 0.0;
                let mut si = 0.0;
                let mut vr = 0.0;
                let mut vi = 0.0;
                for k in 0..p {
                    let ang = TAU * (m * k) as f64 / p as f64;
                    let (sn, cs) = ang.sin_cos();
                    let rk = self.beads[k].positions()[coord];
                    let vk = self.velocities[k][coord];
                    sr += rk * cs;
                    si -= rk * sn;
                    vr += vk * cs;
                    vi -= vk * sn;
                }
                q_re[m] = sr * inv_sqrt_p;
                q_im[m] = si * inv_sqrt_p;
                p_re[m] = vr * inv_sqrt_p;
                p_im[m] = vi * inv_sqrt_p;
            }

            for m in 0..p {
                let w_m = 2.0 * omega_int * (PI * m as f64 / p as f64).sin();
                if w_m.abs() < 1e-12 {
                    q_re[m] += p_re[m] * dt;
                    q_im[m] += p_im[m] * dt;
                } else {
                    let (sn, cs) = (w_m * dt).sin_cos();
                    let q0r = q_re[m];
                    let q0i = q_im[m];
                    let v0r = p_re[m];
                    let v0i = p_im[m];
                    q_re[m] = q0r * cs + (v0r / w_m) * sn;
                    q_im[m] = q0i * cs + (v0i / w_m) * sn;
                    p_re[m] = -q0r * w_m * sn + v0r * cs;
                    p_im[m] = -q0i * w_m * sn + v0i * cs;
                }
            }

            for k in 0..p {
                let mut rk = 0.0;
                let mut vk = 0.0;
                for m in 0..p {
                    let ang = TAU * (m * k) as f64 / p as f64;
                    let (sn, cs) = ang.sin_cos();
                    rk += q_re[m] * cs - q_im[m] * sn;
                    vk += p_re[m] * cs - p_im[m] * sn;
                }
                self.beads[k].positions_mut()[coord] = rk * inv_sqrt_p;
                self.velocities[k][coord] = vk * inv_sqrt_p;
            }
        }
    }

    /// Apply a half-step (`dt / 2`) PILE-L normal-mode Langevin thermostat
    /// (Ceriotti et al. 2010 JCP 133, 124104): critical damping `γ_m = 2 ω_m`
    /// on internal ring-polymer modes `m >= 1` and `γ_0 = 1 / tau_centroid_fs`
    /// on the centroid mode `m = 0`.
    pub fn apply_pile_l(&mut self, tau_centroid_fs: f64, rng: &mut Mt64) -> Result<()> {
        if !(tau_centroid_fs > 0.0) {
            return Err(FastAtomsError::input("pimd: tau_centroid_fs must be positive"));
        }
        let p = self.config.n_beads;
        let nat = self.beads[0].size();
        let masses = self.beads[0].masses().to_vec();
        let half_dt = 0.5 * self.config.timestep_fs * units::fs;
        let kt = KB_EV_PER_K * self.config.temperature_k;
        let omega_int = self.omega_p_inv_fs / units::fs;
        let gamma_0 = 1.0 / (tau_centroid_fs * units::fs);

        let inv_sqrt_p = 1.0 / (p as f64).sqrt();
        let mut v_re = vec![0.0; p];
        let mut v_im = vec![0.0; p];

        for coord in 0..(3 * nat) {
            let mass = masses[coord / 3];
            let sigma_v = (kt / mass).sqrt();
            // Forward DFT of velocities
            for m in 0..p {
                let mut vr = 0.0;
                let mut vi = 0.0;
                for k in 0..p {
                    let ang = TAU * (m * k) as f64 / p as f64;
                    let (sn, cs) = ang.sin_cos();
                    let vk = self.velocities[k][coord];
                    vr += vk * cs;
                    vi -= vk * sn;
                }
                v_re[m] = vr * inv_sqrt_p;
                v_im[m] = vi * inv_sqrt_p;
            }

            // OU thermostat in normal-mode space respecting conjugate symmetry v_{P-m} = v_m*
            for m in 0..=(p / 2) {
                let w_m = 2.0 * omega_int * (PI * m as f64 / p as f64).sin();
                let gamma = if m == 0 { gamma_0 } else { 2.0 * w_m };
                let c1 = (-gamma * half_dt).exp();
                let c2 = (1.0 - c1 * c1).max(0.0).sqrt();
                let is_real_mode = m == 0 || (p % 2 == 0 && m == p / 2);
                if is_real_mode {
                    let z: f64 = StandardNormal.sample(rng);
                    v_re[m] = c1 * v_re[m] + c2 * sigma_v * z;
                    v_im[m] = 0.0;
                } else {
                    let zr: f64 = StandardNormal.sample(rng);
                    let zi: f64 = StandardNormal.sample(rng);
                    let s_half = sigma_v * std::f64::consts::FRAC_1_SQRT_2;
                    v_re[m] = c1 * v_re[m] + c2 * s_half * zr;
                    v_im[m] = c1 * v_im[m] + c2 * s_half * zi;
                    v_re[p - m] = v_re[m];
                    v_im[p - m] = -v_im[m];
                }
            }

            // Inverse DFT back to bead velocities
            for k in 0..p {
                let mut vk = 0.0;
                for m in 0..p {
                    let ang = TAU * (m * k) as f64 / p as f64;
                    let (sn, cs) = ang.sin_cos();
                    vk += v_re[m] * cs - v_im[m] * sn;
                }
                self.velocities[k][coord] = vk * inv_sqrt_p;
            }
        }
        Ok(())
    }

    /// Perform one full symmetric O-B-A-B-O PIMD step with fresh force
    /// evaluation after the free ring-polymer drift.
    pub fn step_with_evaluator<F>(
        &mut self,
        forces_before: &[Vec<f64>],
        mut eval_forces: F,
        pile_tau_fs: Option<f64>,
        rng: Option<&mut Mt64>,
    ) -> Result<Vec<Vec<f64>>>
    where
        F: FnMut(&[Atoms]) -> Result<Vec<Vec<f64>>>,
    {
        let mut fallback_rng;
        let mut rng_opt = rng;
        if let Some(tau) = pile_tau_fs {
            let r = match rng_opt.as_deref_mut() {
                Some(r) => r,
                None => {
                    fallback_rng = Mt64::new(42);
                    &mut fallback_rng
                }
            };
            self.apply_pile_l(tau, r)?;
            self.half_kick(forces_before)?;
            self.propagate_free_ring_polymer();
            let forces_after = eval_forces(&self.beads)?;
            self.half_kick(&forces_after)?;
            self.apply_pile_l(tau, r)?;
            return Ok(forces_after);
        }
        self.half_kick(forces_before)?;
        self.propagate_free_ring_polymer();
        let forces_after = eval_forces(&self.beads)?;
        self.half_kick(&forces_after)?;
        Ok(forces_after)
    }

    /// Advance the ring polymer by one step using the supplied physical forces
    /// (retained for backward compatibility; prefer `step_with_evaluator` or
    /// `half_kick` + `propagate_free_ring_polymer` + re-evaluate + `half_kick`
    /// for energy-conserving integration).
    pub fn step_with_forces(&mut self, forces_per_bead: &[Vec<f64>]) -> Result<()> {
        self.half_kick(forces_per_bead)?;
        self.propagate_free_ring_polymer();
        self.half_kick(forces_per_bead)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;
    use approx::assert_abs_diff_eq;

    #[test]
    fn collective_variables_and_umbrella_bias_match_finite_difference() {
        let atoms = Atoms::from_symbols(
            &["O".into(), "H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.3, 0.9, 0.0],
            Cell::default(),
        )
        .unwrap();

        let umb = UmbrellaBias::new(CollectiveVariable::Distance { i: 0, j: 1 }, 1.2, 5.0);
        let (s, e0, f0) = umb.evaluate(&atoms).unwrap();
        assert_abs_diff_eq!(s, 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(e0, 0.5 * 5.0 * 0.04, epsilon = 1e-12);

        // Central FD check on H(1) x-force
        let h = 1e-5;
        let mut ap = atoms.clone();
        ap.positions_mut()[3] += h;
        let mut am = atoms.clone();
        am.positions_mut()[3] -= h;
        let ep = umb.evaluate(&ap).unwrap().1;
        let em = umb.evaluate(&am).unwrap().1;
        assert_abs_diff_eq!(f0[3], -(ep - em) / (2.0 * h), epsilon = 1e-6);

        // Coordination number smoke check
        let cn = CollectiveVariable::Coordination {
            i: 0,
            targets: vec![1, 2],
            r0: 1.5,
            n: 6,
            m: 12,
        };
        let (cval, _) = cn.evaluate(&atoms).unwrap();
        assert!(cval > 1.5 && cval < 2.0);
    }

    #[test]
    fn well_tempered_metadynamics_decays_hill_heights_and_reconstructs_fes() {
        let atoms = Atoms::from_symbols(
            &["H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            Cell::default(),
        )
        .unwrap();
        let mut meta = MetadynamicsBias::new(
            CollectiveVariable::Distance { i: 0, j: 1 },
            0.05,
            0.1,
            1,
            300.0,
        )
        .well_tempered(5.0)
        .unwrap();

        let h1 = meta.deposit(1.0).height_ev;
        let h2 = meta.deposit(1.0).height_ev;
        assert!(h2 < h1, "well-tempered hill height must decay");

        let grid = [0.5, 1.0, 1.5];
        let fes = meta.reconstruct_fes(&grid);
        assert_abs_diff_eq!(fes[1], 0.0, epsilon = 1e-12);
        assert!(fes[0] > 0.0 && fes[2] > 0.0);
        let (_, v, _) = meta.step_and_evaluate(&atoms, 1).unwrap();
        assert!(v > 0.0);
    }

    #[test]
    fn pimd_normal_mode_propagator_preserves_centroid_and_computes_rg() {
        let h2 = Atoms::from_symbols(
            &["H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 0.74, 0.0, 0.0],
            Cell::default(),
        )
        .unwrap();
        let mut rp = RingPolymer::new(
            &h2,
            PimdConfig {
                n_beads: 4,
                temperature_k: 300.0,
                timestep_fs: 0.5,
            },
        )
        .unwrap();

        // Give bead 0 a tiny displacement to verify non-zero spring energy & Rg.
        rp.beads[0].positions_mut()[0] += 0.05;
        let c0 = rp.centroid_positions();
        assert!(rp.spring_energy_ev() > 0.0);
        assert!(rp.radii_of_gyration()[0] > 0.0);

        // Zero external forces: centroid velocity is 0, so centroid must remain invariant.
        let zero_forces = vec![vec![0.0; 6]; 4];
        for _ in 0..5 {
            rp.step_with_forces(&zero_forces).unwrap();
        }
        let c1 = rp.centroid_positions();
        for k in 0..6 {
            assert_abs_diff_eq!(c1[k], c0[k], epsilon = 1e-10);
        }
    }
}
