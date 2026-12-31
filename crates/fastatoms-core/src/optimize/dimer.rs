//! Dimer single-ended first-order saddle-point (transition-state) search
//! (Henkelman & Jónsson 1999; Kästner & Sherwood 2008).
//!
//! Locates index-1 transition states starting from a single atomic geometry
//! and an initial (or pseudo-random) trial direction without requiring a
//! final product structure or explicit Hessian matrix.

use crate::core::atoms::Atoms;
use crate::error::{FastAtomsError, Result};

/// Configuration for [`Dimer`].
#[derive(Clone, Debug)]
pub struct DimerOptions {
    /// Half-separation `dR` between the dimer center and displaced image `R_1 = R_0 + dR * N` (Å).
    pub dimer_separation: f64,
    /// Force convergence threshold on the true force at the saddle point (eV/Å).
    pub fmax: f64,
    /// Maximum translation steps.
    pub max_steps: usize,
    /// Maximum dimer rotation iterations per translation step.
    pub max_rotations: usize,
    /// Rotational angle tolerance (rad) to terminate rotation.
    pub angle_tol: f64,
    /// Trial rotation angle `φ_1` for finite-difference rotational curvature (rad).
    pub trial_angle: f64,
    /// Maximum translation step norm (Å).
    pub max_step: f64,
    /// Initial translation step multiplier (Å²/eV).
    pub step_scale: f64,
    /// RNG seed when no explicit initial mode is supplied.
    pub seed: u64,
}

impl Default for DimerOptions {
    fn default() -> Self {
        Self {
            dimer_separation: 0.005,
            fmax: 1e-2,
            max_steps: 200,
            max_rotations: 8,
            angle_tol: 0.02,
            trial_angle: 0.02,
            max_step: 0.15,
            step_scale: 0.08,
            seed: 42,
        }
    }
}

/// Result of a Dimer saddle-point search.
#[derive(Clone, Debug)]
pub struct DimerResult {
    pub converged: bool,
    pub steps: usize,
    pub force_calls: usize,
    pub energy: f64,
    pub fmax: f64,
    /// Lowest curvature `C` along the converged dimer axis (negative at a true saddle point).
    pub curvature: f64,
    /// Converged unit dimer axis `N` pointing along the unstable transition mode.
    pub mode: Vec<f64>,
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn norm_slice(a: &[f64]) -> f64 {
    dot_slice(a, a).sqrt()
}

fn normalize_vec(v: &mut [f64]) -> f64 {
    let n = norm_slice(v);
    if n > 1e-18 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
    n
}

fn max_atom_force(forces: &[f64]) -> f64 {
    forces
        .chunks_exact(3)
        .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
        .fold(0.0f64, f64::max)
}

/// Dimer transition-state finder.
#[derive(Clone, Debug)]
pub struct Dimer {
    pub options: DimerOptions,
}

impl Default for Dimer {
    fn default() -> Self {
        Self {
            options: DimerOptions::default(),
        }
    }
}

impl Dimer {
    pub fn new(options: DimerOptions) -> Self {
        Self { options }
    }

    /// Run a single-ended Dimer search on `atoms` (mutated in-place to the
    /// converged saddle point). Optionally accepts an initial mode vector `initial_mode`.
    pub fn run(&self, atoms: &mut Atoms, initial_mode: Option<&[f64]>) -> Result<DimerResult> {
        if !atoms.has_calculator() {
            return Err(FastAtomsError::optimizer(
                "dimer: atoms must have an attached calculator",
            ));
        }
        let n3 = 3 * atoms.size();
        if n3 == 0 {
            return Err(FastAtomsError::optimizer("dimer: empty structure"));
        }
        let dr = self.options.dimer_separation.max(1e-5);

        // Initialize unit dimer axis N (removing rigid translation)
        let mut axis = if let Some(m) = initial_mode {
            if m.len() != n3 {
                return Err(FastAtomsError::optimizer(format!(
                    "dimer: initial_mode length {} does not match 3*N={}",
                    m.len(),
                    n3
                )));
            }
            m.to_vec()
        } else {
            let mut state = self.options.seed.max(1);
            let mut v = vec![0.0; n3];
            for val in &mut v {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *val = ((state >> 11) as f64 / ((1u64 << 53) as f64)) - 0.5;
            }
            v
        };
        if normalize_vec(&mut axis) < 1e-12 {
            axis[0] = 1.0;
        }

        let mut force_calls = 0usize;
        let eval_at = |atoms: &mut Atoms, pos: &[f64], calls: &mut usize| -> Result<(f64, Vec<f64>)> {
            atoms.set_positions(pos)?;
            let e = atoms.get_potential_energy(false)?;
            let f = atoms.get_forces()?;
            *calls += 1;
            Ok((e, f))
        };

        let mut pos = atoms.positions().to_vec();
        let (mut energy, mut f0) = eval_at(atoms, &pos, &mut force_calls)?;
        let mut curvature = 0.0;
        let mut converged = false;
        let mut steps_done = 0usize;

        // Simple velocity / momentum state for stable translation climbing
        let mut prev_pos: Option<Vec<f64>> = None;
        let mut prev_feff: Option<Vec<f64>> = None;

        for step in 0..self.options.max_steps {
            let fmax = max_atom_force(&f0);
            // 1. Dimer Rotation: find lowest curvature eigenvector N
            let mut f1 = {
                let p1: Vec<f64> = pos
                    .iter()
                    .zip(axis.iter())
                    .map(|(&x, &n)| x + dr * n)
                    .collect();
                eval_at(atoms, &p1, &mut force_calls)?.1
            };

            for _rot in 0..self.options.max_rotations {
                // Curvature C = (F0 - F1)·N / dR  (since F1 - F0 ≈ -H * dR * N)
                let mut df = vec![0.0; n3];
                for k in 0..n3 {
                    df[k] = f1[k] - f0[k];
                }
                curvature = -dot_slice(&df, &axis) / dr;

                // Rotational force F_rot = 2 * ((F1 - F0) - ((F1 - F0)·N) N) / dR
                let proj = dot_slice(&df, &axis);
                let mut theta = vec![0.0; n3];
                for k in 0..n3 {
                    theta[k] = 2.0 * (df[k] - proj * axis[k]) / dr;
                }
                let f_rot_norm = normalize_vec(&mut theta);
                if f_rot_norm < 1e-6 {
                    break;
                }

                // Trial rotation by phi1 to compute exact optimal angle (Kästner & Sherwood 2008)
                let phi1 = self.options.trial_angle;
                let (s1, c1) = phi1.sin_cos();
                let axis_trial: Vec<f64> = axis
                    .iter()
                    .zip(theta.iter())
                    .map(|(&n, &t)| n * c1 + t * s1)
                    .collect();
                let p1_trial: Vec<f64> = pos
                    .iter()
                    .zip(axis_trial.iter())
                    .map(|(&x, &n)| x + dr * n)
                    .collect();
                let f1_trial = eval_at(atoms, &p1_trial, &mut force_calls)?.1;

                let mut df_trial = vec![0.0; n3];
                for k in 0..n3 {
                    df_trial[k] = f1_trial[k] - f0[k];
                }
                let c_trial = -dot_slice(&df_trial, &axis_trial) / dr;
                let dc_dphi = -f_rot_norm;
                // Fourier model C(φ) = C0 + a1 cos(2φ) + b1 sin(2φ)
                let b1 = 0.5 * dc_dphi;
                let a1 = (curvature - c_trial + b1 * (2.0 * phi1).sin())
                    / (1.0 - (2.0 * phi1).cos()).max(1e-12);
                let mut phi_min = 0.5 * b1.atan2(a1);
                // Ensure we move to minimum curvature, not maximum
                let c_pred =
                    curvature + a1 * ((2.0 * phi_min).cos() - 1.0) + b1 * (2.0 * phi_min).sin();
                if c_pred > curvature {
                    phi_min += 0.5 * std::f64::consts::PI;
                }
                if phi_min.abs() < self.options.angle_tol {
                    break;
                }
                let (sm, cm) = phi_min.sin_cos();
                for k in 0..n3 {
                    axis[k] = axis[k] * cm + theta[k] * sm;
                }
                normalize_vec(&mut axis);

                // Extrapolate F1 at the rotated dimer endpoint (saves a force call on final rot)
                let p1_new: Vec<f64> = pos
                    .iter()
                    .zip(axis.iter())
                    .map(|(&x, &n)| x + dr * n)
                    .collect();
                f1 = eval_at(atoms, &p1_new, &mut force_calls)?.1;
            }

            // Recompute final curvature after rotation
            let mut df = vec![0.0; n3];
            for k in 0..n3 {
                df[k] = f1[k] - f0[k];
            }
            curvature = -dot_slice(&df, &axis) / dr;

            if fmax <= self.options.fmax && curvature < 0.0 {
                converged = true;
                steps_done = step;
                break;
            }

            // 2. Effective Dimer Translation Force:
            // If C < 0: invert component along unstable mode N: F_eff = F0 - 2 (F0·N) N
            // If C >= 0: climb purely uphill along -N: F_eff = -(F0·N) N
            let f_par = dot_slice(&f0, &axis);
            let mut f_eff = vec![0.0; n3];
            if curvature < 0.0 {
                for k in 0..n3 {
                    f_eff[k] = f0[k] - 2.0 * f_par * axis[k];
                }
            } else {
                for k in 0..n3 {
                    f_eff[k] = -f_par * axis[k];
                }
            }

            // Barzilai–Borwein adaptive step length clamped to max_step
            let mut step_len = self.options.step_scale;
            if let (Some(ref pp), Some(ref pf)) = (&prev_pos, &prev_feff) {
                let mut s_dot_y = 0.0;
                let mut y_dot_y = 0.0;
                for k in 0..n3 {
                    let sk = pos[k] - pp[k];
                    let yk = pf[k] - f_eff[k]; // change in -F_eff
                    s_dot_y += sk * yk;
                    y_dot_y += yk * yk;
                }
                if s_dot_y > 1e-12 && y_dot_y > 1e-18 {
                    step_len = (s_dot_y / y_dot_y).clamp(0.01 * self.options.step_scale, 5.0);
                }
            }

            let mut disp: Vec<f64> = f_eff.iter().map(|&f| step_len * f).collect();
            let d_norm = norm_slice(&disp);
            if d_norm > self.options.max_step {
                let s = self.options.max_step / d_norm;
                for d in &mut disp {
                    *d *= s;
                }
            }

            prev_pos = Some(pos.clone());
            prev_feff = Some(f_eff);
            for k in 0..n3 {
                pos[k] += disp[k];
            }
            let (e_new, f_new) = eval_at(atoms, &pos, &mut force_calls)?;
            energy = e_new;
            f0 = f_new;
            steps_done = step + 1;
        }

        // Restore atoms to the converged saddle center `pos`
        atoms.set_positions(&pos)?;
        let fmax = max_atom_force(&f0);
        Ok(DimerResult {
            converged,
            steps: steps_done,
            force_calls,
            energy,
            fmax,
            curvature,
            mode: axis,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculators::{Calculator, CalculatorState, Property, Results};
    use crate::core::cell::Cell;
    use std::sync::{Arc, Mutex};

    /// Analytic 2D double-well / saddle PES on atom 0:
    /// V(x, y, z) = (x² - 1)² + 2 y² + 2 z²
    /// Saddle point is at (0, 0, 0) with V=1.0, curvature C_x = -4.0, C_y = C_z = +4.0.
    struct DoubleWellCalc {
        state: CalculatorState,
    }
    impl DoubleWellCalc {
        fn new() -> Self {
            Self {
                state: CalculatorState::new(crate::io::parameters::Value::empty_map())
                    .unwrap(),
            }
        }
    }
    impl Calculator for DoubleWellCalc {
        fn name(&self) -> &str {
            "double_well"
        }
        fn state(&self) -> &CalculatorState {
            &self.state
        }
        fn state_mut(&mut self) -> &mut CalculatorState {
            &mut self.state
        }
        fn implemented_properties(&self) -> Vec<Property> {
            vec![Property::Energy, Property::Forces]
        }
        fn compute(&mut self, atoms: &Atoms, _props: &[Property]) -> Result<()> {
            let p = atoms.position(0);
            let e = (p.x * p.x - 1.0).powi(2) + 2.0 * p.y * p.y + 2.0 * p.z * p.z;
            let fx = -4.0 * p.x * (p.x * p.x - 1.0);
            let fy = -4.0 * p.y;
            let fz = -4.0 * p.z;
            self.state.results = Results {
                energy: Some(e),
                forces: vec![fx, fy, fz],
                ..Default::default()
            };
            Ok(())
        }
    }

    #[test]
    fn dimer_locates_exact_index1_saddle_point_and_negative_curvature() {
        let mut atoms = Atoms::new(vec![1], vec![0.35, 0.25, -0.15], Cell::default()).unwrap();
        atoms.set_calculator(Some(Arc::new(Mutex::new(DoubleWellCalc::new()))));

        let dimer = Dimer::new(DimerOptions {
            fmax: 1e-4,
            max_steps: 100,
            ..Default::default()
        });
        let res = dimer.run(&mut atoms, Some(&[0.8, 0.5, 0.3])).unwrap();
        assert!(res.converged, "dimer did not converge: fmax={}, C={}", res.fmax, res.curvature);
        assert!(atoms.position(0).norm() < 1e-3, "expected saddle at origin, got {:?}", atoms.position(0));
        assert!((res.energy - 1.0).abs() < 1e-5);
        assert!((res.curvature + 4.0).abs() < 0.05, "expected C=-4.0, got {}", res.curvature);
        // Mode should align along ±x
        assert!(res.mode[0].abs() > 0.999);
    }
}
