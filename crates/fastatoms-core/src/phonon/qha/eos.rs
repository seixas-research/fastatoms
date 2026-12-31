//! Pure-Rust equation-of-state (EOS) evaluation and Levenberg–Marquardt fitting.
//!
//! Supported models:
//! - 3rd-order Birch–Murnaghan (`EosModel::BirchMurnaghan3`)
//! - Vinet (`EosModel::Vinet`)
//! - Murnaghan (`EosModel::Murnaghan`)
//!
//! Internal units: volume in `Å³`, energy in `eV`, bulk modulus / pressure in `eV/Å³`
//! (multiply by [`EV_A3_TO_GPA`] = `160.21766208` for GPa).

use nalgebra::{Matrix4, Vector4};

use crate::error::{FastAtomsError, Result};

/// Conversion factor from `eV/Å³` to `GPa`.
pub const EV_A3_TO_GPA: f64 = 160.217_662_08;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EosModel {
    #[default]
    BirchMurnaghan3,
    Vinet,
    Murnaghan,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EosParams {
    pub model: EosModel,
    /// Equilibrium energy `E₀` in `eV`.
    pub e0: f64,
    /// Equilibrium volume `V₀` in `Å³`.
    pub v0: f64,
    /// Equilibrium bulk modulus `B₀` in `eV/Å³`.
    pub b0: f64,
    /// Pressure derivative of bulk modulus `B₀'` (dimensionless).
    pub b0_prime: f64,
}

impl EosParams {
    /// Bulk modulus at equilibrium in GPa.
    pub fn b0_gpa(&self) -> f64 {
        self.b0 * EV_A3_TO_GPA
    }

    /// Evaluate `E(V)` in `eV`.
    pub fn energy(&self, v: f64) -> f64 {
        match self.model {
            EosModel::BirchMurnaghan3 => {
                let eta = (self.v0 / v).powf(2.0 / 3.0);
                let em1 = eta - 1.0;
                self.e0
                    + (9.0 * self.v0 * self.b0 / 16.0)
                        * (em1 * em1 * em1 * self.b0_prime + em1 * em1 * (6.0 - 4.0 * eta))
            }
            EosModel::Vinet => {
                let x = (v / self.v0).cbrt();
                let bp = self.b0_prime - 1.0;
                if bp.abs() < 1e-8 {
                    let dv = v - self.v0;
                    return self.e0 + 0.5 * self.b0 * dv * dv / self.v0;
                }
                let exp_term = (-1.5 * bp * (x - 1.0)).exp();
                self.e0
                    + (2.0 * self.b0 * self.v0 / (bp * bp))
                        * (2.0 - (5.0 + 3.0 * self.b0_prime * (x - 1.0) - 3.0 * x) * exp_term)
            }
            EosModel::Murnaghan => {
                let bp = self.b0_prime;
                if bp.abs() < 1e-8 {
                    let dv = v - self.v0;
                    return self.e0 + 0.5 * self.b0 * dv * dv / self.v0;
                }
                if (bp - 1.0).abs() < 1e-7 {
                    // Exact L'Hopital limit as B0' -> 1: E0 + B0 * [V0 ln(V0/V) + V - V0]
                    return self.e0 + self.b0 * (self.v0 * (self.v0 / v).ln() + (v - self.v0));
                }
                self.e0
                    + (self.b0 * v / bp) * ((self.v0 / v).powf(bp) / (bp - 1.0) + 1.0)
                    - self.b0 * self.v0 / (bp - 1.0)
            }
        }
    }

    /// Numerical bulk modulus `B(V) = V * d²E/dV²` in `eV/Å³` via central FD.
    pub fn bulk_modulus(&self, v: f64) -> f64 {
        let h = 1e-4 * v;
        let d2e = (self.energy(v + h) - 2.0 * self.energy(v) + self.energy(v - h)) / (h * h);
        v * d2e
    }
}

fn eval_model(model: EosModel, p: &[f64; 4], v: f64) -> f64 {
    EosParams {
        model,
        e0: p[0],
        v0: p[1],
        b0: p[2],
        b0_prime: p[3],
    }
    .energy(v)
}

fn initial_guess(volumes: &[f64], energies: &[f64]) -> [f64; 4] {
    let mut best_i = 0;
    for i in 1..energies.len() {
        if energies[i] < energies[best_i] {
            best_i = i;
        }
    }
    let e0 = energies[best_i];
    let v0 = volumes[best_i];
    let v_span = volumes.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - volumes.iter().cloned().fold(f64::INFINITY, f64::min);
    let e_span = energies.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - e0;
    // Rough curvature estimate from quadratic E - E0 ~ (B0 / (2 V0)) (V - V0)^2.
    let b0 = if v_span > 0.0 && e_span > 0.0 {
        (8.0 * v0 * e_span / (v_span * v_span)).clamp(1e-4, 10.0)
    } else {
        0.5
    };
    [e0, v0, b0, 4.0]
}

fn rss(model: EosModel, p: &[f64; 4], volumes: &[f64], energies: &[f64]) -> f64 {
    let mut s = 0.0;
    for (&v, &e) in volumes.iter().zip(energies.iter()) {
        let r = eval_model(model, p, v) - e;
        s += r * r;
    }
    s
}

/// Fit an equation of state to `(volume, energy)` data using Levenberg–Marquardt.
pub fn fit_eos(volumes: &[f64], energies: &[f64], model: EosModel) -> Result<EosParams> {
    if volumes.len() != energies.len() {
        return Err(FastAtomsError::phonon(
            "eos: volumes and energies must have the same length",
        ));
    }
    if volumes.len() < 4 {
        return Err(FastAtomsError::phonon(
            "eos: at least 4 (V, E) points are required to fit a 4-parameter EOS",
        ));
    }
    for (&v, &e) in volumes.iter().zip(energies.iter()) {
        if !(v > 0.0) || !v.is_finite() || !e.is_finite() {
            return Err(FastAtomsError::phonon(
                "eos: all volumes must be positive and all values finite",
            ));
        }
    }

    let mut p = initial_guess(volumes, energies);
    let mut cost = rss(model, &p, volumes, energies);
    let mut lambda = 1e-4_f64;

    for _ in 0..200 {
        let mut jtj = Matrix4::<f64>::zeros();
        let mut jtr = Vector4::<f64>::zeros();

        for (&v, &e) in volumes.iter().zip(energies.iter()) {
            let r = eval_model(model, &p, v) - e;
            let mut jac = Vector4::<f64>::zeros();
            for k in 0..4 {
                let h = 1e-6 * p[k].abs().max(1.0);
                let mut pp = p;
                let mut pm = p;
                pp[k] += h;
                pm[k] -= h;
                jac[k] = (eval_model(model, &pp, v) - eval_model(model, &pm, v)) / (2.0 * h);
            }
            jtj += jac * jac.transpose();
            jtr += jac * r;
        }

        let mut accepted = false;
        for _ in 0..20 {
            let mut a = jtj;
            for k in 0..4 {
                a[(k, k)] += lambda * jtj[(k, k)].max(1e-12);
            }
            let Some(step) = a.lu().solve(&(-jtr)) else {
                lambda *= 10.0;
                continue;
            };
            let cand = [p[0] + step[0], p[1] + step[1], p[2] + step[2], p[3] + step[3]];
            if cand[1] <= 0.0 || cand[2] <= 0.0 || !cand.iter().all(|x| x.is_finite()) {
                lambda *= 10.0;
                continue;
            }
            let cand_cost = rss(model, &cand, volumes, energies);
            if cand_cost <= cost {
                let rel_step = step.norm() / p[1].max(1.0);
                p = cand;
                let improvement = cost - cand_cost;
                cost = cand_cost;
                lambda = (lambda * 0.3).max(1e-12);
                accepted = true;
                if improvement <= 1e-16 * cost.max(1e-12) && rel_step < 1e-9 {
                    return Ok(EosParams {
                        model,
                        e0: p[0],
                        v0: p[1],
                        b0: p[2],
                        b0_prime: p[3],
                    });
                }
                break;
            } else {
                lambda *= 10.0;
            }
        }
        if !accepted && lambda > 1e12 {
            break;
        }
    }

    Ok(EosParams {
        model,
        e0: p[0],
        v0: p[1],
        b0: p[2],
        b0_prime: p[3],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn fits_all_three_eos_models_accurately() {
        for model in [EosModel::BirchMurnaghan3, EosModel::Vinet, EosModel::Murnaghan] {
            let truth = EosParams {
                model,
                e0: -10.5,
                v0: 40.0,
                b0: 0.62,
                b0_prime: 4.3,
            };
            let vols: Vec<f64> = (0..9).map(|i| 34.0 + i as f64 * 1.5).collect();
            let engs: Vec<f64> = vols.iter().map(|&v| truth.energy(v)).collect();

            let fitted = fit_eos(&vols, &engs, model).unwrap();
            assert_abs_diff_eq!(fitted.e0, truth.e0, epsilon = 1e-6);
            assert_abs_diff_eq!(fitted.v0, truth.v0, epsilon = 1e-5);
            assert_abs_diff_eq!(fitted.b0, truth.b0, epsilon = 1e-5);
            assert_abs_diff_eq!(fitted.b0_prime, truth.b0_prime, epsilon = 1e-4);
        }
    }
}
