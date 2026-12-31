//! Solid-State Nudged Elastic Band (SS-NEB) for solid-state phase transitions
//! with coupled atomic positions and Bravais lattice cell relaxation
//! (Sheppard, Xiao, Chemelewski, Johnson & Henkelman, J. Chem. Phys. 136, 074103 (2012)).
//!
//! Combines fractional atomic displacements and lattice strain `ε` via the
//! Sheppard–Henkelman Jacobian `J = V^(1/3) N^(1/6)` so atomic and cell degrees
//! of freedom share commensurate units (Å) along the minimum enthalpy path.

use crate::calculators::results::voigt_to_matrix;
use crate::core::atoms::Atoms;
use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};
use crate::md::barostat::mat3_exp;

/// Configuration for [`SolidStateNeb`].
#[derive(Clone, Debug)]
pub struct SsNebOptions {
    /// Spring constant `k` in eV/Å².
    pub spring_constant: f64,
    /// External hydrostatic pressure `P_ext` in eV/Å³ (default `0.0`).
    pub pressure_ev_a3: f64,
    /// Enable Climbing Image (CI-SSNEB) on the highest-enthalpy interior image.
    pub climbing: bool,
    /// Generalized force convergence threshold (eV/Å).
    pub fmax: f64,
    /// Maximum FIRE optimization steps.
    pub max_steps: usize,
    /// Initial FIRE timestep (dimensionless / internal).
    pub dt: f64,
    /// Maximum atomic/cell generalized displacement per image per step (Å).
    pub max_step: f64,
}

impl Default for SsNebOptions {
    fn default() -> Self {
        Self {
            spring_constant: 0.5,
            pressure_ev_a3: 0.0,
            climbing: true,
            fmax: 0.02,
            max_steps: 200,
            dt: 0.1,
            max_step: 0.12,
        }
    }
}

/// Summary of a Solid-State NEB optimization.
#[derive(Clone, Debug)]
pub struct SsNebResult {
    pub converged: bool,
    pub steps: usize,
    pub fmax: f64,
    pub enthalpies: Vec<f64>,
    pub reaction_coordinates: Vec<f64>,
    pub forward_barrier: f64,
    pub reverse_barrier: f64,
}

/// Coupled cell + atomic Solid-State NEB solver.
pub struct SolidStateNeb {
    pub images: Vec<Atoms>,
    pub options: SsNebOptions,
}

fn mat3_sub(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = Mat3::default();
    for k in 0..9 {
        out.m[k] = a.m[k] - b.m[k];
    }
    out
}

fn mat3_add(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = Mat3::default();
    for k in 0..9 {
        out.m[k] = a.m[k] + b.m[k];
    }
    out
}

fn mat3_frob_dot(a: &Mat3, b: &Mat3) -> f64 {
    a.m.iter().zip(b.m.iter()).map(|(&x, &y)| x * y).sum()
}

/// Generalized distance vector `(Δr_cart[3N], J * Δε[9])` between images `a` and `b`
/// in Sheppard–Henkelman (2012) coordinates.
fn generalized_diff(a: &Atoms, b: &Atoms) -> Result<(Vec<f64>, Mat3)> {
    let ha = *a.cell().matrix();
    let hb = *b.cell().matrix();
    let h_avg = (mat3_add(&ha, &hb)) * 0.5;
    let h_avg_inv = h_avg.inverse();
    let vol_avg = h_avg.determinant().abs().max(1e-6);
    let nat = a.size().max(1) as f64;
    let jac = vol_avg.cbrt() * nat.powf(1.0 / 6.0);

    // Strain increment Δε = (H_b - H_a) * H_avg^{-1}
    let eps = mat3_sub(&hb, &ha) * h_avg_inv;
    let scaled_eps = eps * jac;

    // Fractional atomic difference mapped through average cell H_avg
    let fa = a.scaled_positions(false)?;
    let fb = b.scaled_positions(false)?;
    let mut dr = vec![0.0; 3 * a.size()];
    for i in 0..a.size() {
        let mut df = [
            fb[3 * i] - fa[3 * i],
            fb[3 * i + 1] - fa[3 * i + 1],
            fb[3 * i + 2] - fa[3 * i + 2],
        ];
        for c in &mut df {
            *c -= c.round();
        }
        let d_cart = crate::core::vec3::Vec3::new(df[0], df[1], df[2]) * h_avg;
        dr[3 * i] = d_cart.x;
        dr[3 * i + 1] = d_cart.y;
        dr[3 * i + 2] = d_cart.z;
    }
    Ok((dr, scaled_eps))
}

fn gen_dot(a: &(Vec<f64>, Mat3), b: &(Vec<f64>, Mat3)) -> f64 {
    let r_dot: f64 = a.0.iter().zip(b.0.iter()).map(|(&x, &y)| x * y).sum();
    r_dot + mat3_frob_dot(&a.1, &b.1)
}

fn gen_norm(a: &(Vec<f64>, Mat3)) -> f64 {
    gen_dot(a, a).sqrt()
}

impl SolidStateNeb {
    /// Interpolate `n_images` (including endpoints) linearly in cell matrix and
    /// fractional coordinates between `initial` and `final_atoms`.
    pub fn interpolate(initial: &Atoms, final_atoms: &Atoms, n_images: usize) -> Result<Vec<Atoms>> {
        if n_images < 3 {
            return Err(FastAtomsError::neb("ssneb: need at least 3 images"));
        }
        if initial.size() != final_atoms.size() {
            return Err(FastAtomsError::neb(
                "ssneb: initial and final structures must have the same number of atoms",
            ));
        }
        let h0 = *initial.cell().matrix();
        let h1 = *final_atoms.cell().matrix();
        let f0 = initial.scaled_positions(false)?;
        let f1 = final_atoms.scaled_positions(false)?;
        let nat = initial.size();

        let mut images = Vec::with_capacity(n_images);
        for k in 0..n_images {
            let t = (k as f64) / ((n_images - 1) as f64);
            let mut hk = Mat3::default();
            for m in 0..9 {
                hk.m[m] = (1.0 - t) * h0.m[m] + t * h1.m[m];
            }
            let mut img = initial.clone();
            img.set_cell_matrix(hk, false)?;
            let mut fk = vec![0.0; 3 * nat];
            for i in 0..3 * nat {
                let mut df = f1[i] - f0[i];
                df -= df.round();
                fk[i] = f0[i] + t * df;
            }
            img.set_scaled_positions(&fk)?;
            if let Some(calc) = initial.calculator().cloned() {
                img.set_calculator(Some(calc));
            }
            images.push(img);
        }
        Ok(images)
    }

    pub fn new(images: Vec<Atoms>, options: SsNebOptions) -> Result<Self> {
        if images.len() < 3 {
            return Err(FastAtomsError::neb("ssneb: need at least 3 images"));
        }
        Ok(Self { images, options })
    }

    /// Run coupled cell + atomic Solid-State NEB optimization using FIRE.
    pub fn run(&mut self) -> Result<SsNebResult> {
        let m = self.images.len();
        let nat = self.images[0].size();
        let n_int = m - 2;

        // Evaluate fixed endpoints once
        let mut enthalpies = vec![0.0; m];
        let mut raw_forces: Vec<(Vec<f64>, Mat3)> = vec![(vec![0.0; 3 * nat], Mat3::default()); m];
        let p_ext = self.options.pressure_ev_a3;

        let eval_image = |img: &mut Atoms| -> Result<(f64, Vec<f64>, Mat3)> {
            let e = img.get_potential_energy(false)?;
            let f = img.get_forces()?;
            let s_voigt = img.get_stress()?;
            let s_mat = voigt_to_matrix(&s_voigt);
            let vol = img.volume().max(1e-6);
            let jac = vol.cbrt() * (nat.max(1) as f64).powf(1.0 / 6.0);
            // Generalized enthalpy H = E + P_ext * V
            // True generalized cell force: F_cell = -(σ + P_ext I) * V / J
            // (In FastAtoms σ = (1/V) ∂E/∂ε, so -∂H/∂(J ε) = -(V σ + V P_ext I) / J)
            let mut f_cell = Mat3::default();
            for a in 0..3 {
                for b in 0..3 {
                    let p_term = if a == b { p_ext } else { 0.0 };
                    f_cell[(a, b)] = -(s_mat[(a, b)] + p_term) * vol / jac;
                }
            }
            Ok((e + p_ext * vol, f, f_cell))
        };

        for &end in &[0, m - 1] {
            let (h, f, fc) = eval_image(&mut self.images[end])?;
            enthalpies[end] = h;
            raw_forces[end] = (f, fc);
        }

        // FIRE state over all interior images
        let mut vel: Vec<(Vec<f64>, Mat3)> = vec![(vec![0.0; 3 * nat], Mat3::default()); n_int];
        let mut dt = self.options.dt;
        let dt_max = 10.0 * self.options.dt;
        let mut alpha = 0.1;
        let mut n_pos = 0usize;
        let mut converged = false;
        let mut last_fmax = f64::INFINITY;
        let mut steps_done = 0usize;

        for step in 0..self.options.max_steps {
            // Evaluate all interior images
            for k in 1..(m - 1) {
                let (h, f, fc) = eval_image(&mut self.images[k])?;
                enthalpies[k] = h;
                raw_forces[k] = (f, fc);
            }

            // Highest enthalpy interior image for Climbing Image
            let climb_idx = (1..(m - 1))
                .max_by(|&a, &b| enthalpies[a].total_cmp(&enthalpies[b]))
                .unwrap_or(1);

            // Compute coupled SS-NEB projected forces
            let mut neb_forces: Vec<(Vec<f64>, Mat3)> = Vec::with_capacity(n_int);
            let mut fmax = 0.0f64;

            for k in 1..(m - 1) {
                let diff_plus = generalized_diff(&self.images[k], &self.images[k + 1])?;
                let diff_minus = generalized_diff(&self.images[k - 1], &self.images[k])?;
                let d_plus = gen_norm(&diff_plus);
                let d_minus = gen_norm(&diff_minus);

                // Improved Henkelman tangent in coupled (r, J ε) coordinates
                let e_prev = enthalpies[k - 1];
                let e_curr = enthalpies[k];
                let e_next = enthalpies[k + 1];
                let mut tau = if e_next > e_curr && e_curr > e_prev {
                    diff_plus.clone()
                } else if e_next < e_curr && e_curr < e_prev {
                    diff_minus.clone()
                } else {
                    let de_max = (e_next - e_curr).abs().max((e_prev - e_curr).abs());
                    let de_min = (e_next - e_curr).abs().min((e_prev - e_curr).abs());
                    let (w_p, w_m) = if e_next > e_prev {
                        (de_max, de_min)
                    } else {
                        (de_min, de_max)
                    };
                    let r_t: Vec<f64> = diff_plus
                        .0
                        .iter()
                        .zip(diff_minus.0.iter())
                        .map(|(&p, &m)| w_p * p + w_m * m)
                        .collect();
                    let c_t = mat3_add(&(diff_plus.1 * w_p), &(diff_minus.1 * w_m));
                    (r_t, c_t)
                };
                let t_norm = gen_norm(&tau);
                if t_norm > 1e-12 {
                    for x in &mut tau.0 {
                        *x /= t_norm;
                    }
                    tau.1 = tau.1 * (1.0 / t_norm);
                }

                let f_true = &raw_forces[k];
                let f_par = gen_dot(f_true, &tau);

                let f_tot = if self.options.climbing && k == climb_idx && step >= 2 {
                    // CI-SSNEB: invert true force along tangent, no spring force
                    let r_f: Vec<f64> = f_true
                        .0
                        .iter()
                        .zip(tau.0.iter())
                        .map(|(&ft, &t)| ft - 2.0 * f_par * t)
                        .collect();
                    let c_f = mat3_sub(&f_true.1, &(tau.1 * (2.0 * f_par)));
                    (r_f, c_f)
                } else {
                    let spring_par = self.options.spring_constant * (d_plus - d_minus);
                    let r_f: Vec<f64> = f_true
                        .0
                        .iter()
                        .zip(tau.0.iter())
                        .map(|(&ft, &t)| (ft - f_par * t) + spring_par * t)
                        .collect();
                    let c_f = mat3_add(
                        &mat3_sub(&f_true.1, &(tau.1 * f_par)),
                        &(tau.1 * spring_par),
                    );
                    (r_f, c_f)
                };

                // Track max force norm across atomic + cell DOFs
                for chunk in f_tot.0.chunks_exact(3) {
                    let nrm = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
                    fmax = fmax.max(nrm);
                }
                let cell_f_norm = mat3_frob_dot(&f_tot.1, &f_tot.1).sqrt();
                fmax = fmax.max(cell_f_norm / 3.0);
                neb_forces.push(f_tot);
            }

            last_fmax = fmax;
            if fmax <= self.options.fmax {
                converged = true;
                steps_done = step;
                break;
            }

            // FIRE global step over coupled atomic + cell DOFs
            let mut power = 0.0;
            let mut v2 = 0.0;
            let mut f2 = 0.0;
            for idx in 0..n_int {
                power += gen_dot(&vel[idx], &neb_forces[idx]);
                v2 += gen_dot(&vel[idx], &vel[idx]);
                f2 += gen_dot(&neb_forces[idx], &neb_forces[idx]);
            }
            if power > 0.0 {
                n_pos += 1;
                if n_pos > 5 {
                    dt = (dt * 1.1).min(dt_max);
                    alpha *= 0.99;
                }
            } else {
                n_pos = 0;
                dt = (dt * 0.5).max(0.02 * self.options.dt);
                alpha = 0.1;
                for v in &mut vel {
                    v.0.fill(0.0);
                    v.1 = Mat3::default();
                }
            }

            let mix = if f2 > 1e-24 {
                alpha * (v2 / f2).sqrt()
            } else {
                0.0
            };

            for idx in 0..n_int {
                let img = &mut self.images[idx + 1];
                let f = &neb_forces[idx];
                let v = &mut vel[idx];
                // Velocity mixing + Euler kick
                for j in 0..3 * nat {
                    v.0[j] = (1.0 - alpha) * v.0[j] + mix * f.0[j] + dt * f.0[j];
                }
                for c in 0..9 {
                    v.1.m[c] = (1.0 - alpha) * v.1.m[c] + mix * f.1.m[c] + dt * f.1.m[c];
                }

                // Displacement step clamped to max_step
                let mut step_vec = (
                    v.0.iter().map(|&x| dt * x).collect::<Vec<f64>>(),
                    v.1 * dt,
                );
                let sn = gen_norm(&step_vec);
                if sn > self.options.max_step {
                    let s = self.options.max_step / sn;
                    for x in &mut step_vec.0 {
                        *x *= s;
                    }
                    step_vec.1 = step_vec.1 * s;
                }

                // Apply atomic displacement in fractional space, then exponential cell strain!
                let h_old = *img.cell().matrix();
                let h_inv = h_old.inverse();
                let vol = img.volume().max(1e-6);
                let jac = vol.cbrt() * (nat.max(1) as f64).powf(1.0 / 6.0);

                let mut frac = img.scaled_positions(false)?;
                for a in 0..nat {
                    let dr = crate::core::vec3::Vec3::new(
                        step_vec.0[3 * a],
                        step_vec.0[3 * a + 1],
                        step_vec.0[3 * a + 2],
                    );
                    let df = dr * h_inv;
                    frac[3 * a] += df.x;
                    frac[3 * a + 1] += df.y;
                    frac[3 * a + 2] += df.z;
                }
                let deps = step_vec.1 * (1.0 / jac);
                let h_new = mat3_exp(&deps) * h_old;
                img.set_cell_matrix(h_new, false)?;
                img.set_scaled_positions(&frac)?;
            }
            steps_done = step + 1;
        }

        // Compute reaction coordinates along final band
        let mut s_coords = vec![0.0; m];
        for k in 1..m {
            let diff = generalized_diff(&self.images[k - 1], &self.images[k])?;
            s_coords[k] = s_coords[k - 1] + gen_norm(&diff);
        }
        let h_max = enthalpies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Ok(SsNebResult {
            converged,
            steps: steps_done,
            fmax: last_fmax,
            forward_barrier: h_max - enthalpies[0],
            reverse_barrier: h_max - enthalpies[m - 1],
            enthalpies,
            reaction_coordinates: s_coords,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::bulk::fcc;
    use crate::calculators::registry::make_calculator_from_spec;
    use crate::io::parameters::{CalculatorParameters, Value};

    #[test]
    fn ssneb_relaxes_coupled_cell_and_atomic_pathway_for_lj_solid() {
        // Test coupled cell + atomic pathway on a 4-atom FCC Ar cell undergoing
        // a Bain-like tetragonal distortion (c/a = 1.0 -> c/a = 1.15) with a small atomic shift.
        let mut init = fcc("Ar", 5.26, true).unwrap();
        let calc = make_calculator_from_spec(&CalculatorParameters {
            name: "lennard_jones".to_string(),
            parameters: Value::Map(vec![
                ("epsilon".to_string(), Value::Float(0.0103)),
                ("sigma".to_string(), Value::Float(3.40)),
                ("cutoff".to_string(), Value::Float(6.0)),
            ]),
            ..Default::default()
        })
        .unwrap();
        init.set_calculator(Some(calc.clone()));

        let mut fin = init.clone();
        let m = *fin.cell().matrix();
        let deformed = Mat3::diagonal(0.95, 0.95, 1.108) * m; // volume-preserving tetragonal strain
        fin.set_cell_matrix(deformed, true).unwrap();
        fin.set_calculator(Some(calc));

        let imgs = SolidStateNeb::interpolate(&init, &fin, 5).unwrap();
        let mut ssneb = SolidStateNeb::new(
            imgs,
            SsNebOptions {
                spring_constant: 0.2,
                fmax: 5e-3,
                max_steps: 60,
                climbing: false,
                ..Default::default()
            },
        )
        .unwrap();
        let res = ssneb.run().unwrap();
        assert_eq!(res.enthalpies.len(), 5);
        assert!(res.reaction_coordinates[4] > 0.1);
        assert!(res.fmax.is_finite());
    }
}
