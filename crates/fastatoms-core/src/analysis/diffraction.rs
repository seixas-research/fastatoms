//! Powder X-ray diffraction (`XRD`) simulation and Steinhardt bond-orientational
//! order parameters (`q_4`, `q_6`).

use std::f64::consts::PI;

use num_complex::Complex64;

use crate::core::atoms::Atoms;
use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};

/// Default Cu Kα X-ray wavelength in Å.
pub const CU_KA_WAVELENGTH_A: f64 = 1.5406;

/// Simulated powder X-ray diffraction pattern.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XrdPattern {
    pub wavelength_a: f64,
    pub two_theta_deg: Vec<f64>,
    /// Intensities normalized so the strongest peak equals `100.0`.
    pub intensities: Vec<f64>,
    pub hkls: Vec<[i32; 3]>,
    pub d_spacings_a: Vec<f64>,
}

/// Compute a simulated powder XRD pattern for a periodic `Atoms` structure
/// using atomic-number (`Z`) form-factor weighting and the standard
/// Lorentz–polarization factor.
pub fn powder_xrd(
    atoms: &Atoms,
    wavelength_a: f64,
    two_theta_max_deg: f64,
    merge_tol_deg: f64,
) -> Result<XrdPattern> {
    if !atoms.cell().is_invertible() {
        return Err(FastAtomsError::analysis(
            "powder_xrd: requires a periodic 3D cell",
        ));
    }
    if !(wavelength_a > 0.0) || !wavelength_a.is_finite() {
        return Err(FastAtomsError::analysis(
            "powder_xrd: wavelength must be positive and finite",
        ));
    }
    let theta_max_rad = (two_theta_max_deg.clamp(1.0, 179.0) * 0.5).to_radians();
    let g_max = 2.0 * theta_max_rad.sin() / wavelength_a; // in 1/Å (without 2π)

    let cell = atoms.cell();
    let recip = cell.reciprocal(); // rows are b0, b1, b2 in 1/Å (without 2π)
    let b0 = recip.row(0);
    let b1 = recip.row(1);
    let b2 = recip.row(2);

    let lengths = cell.lengths();
    let h_max = ((g_max * lengths[0]).ceil() as i32).max(1);
    let k_max = ((g_max * lengths[1]).ceil() as i32).max(1);
    let l_max = ((g_max * lengths[2]).ceil() as i32).max(1);

    let nat = atoms.size();
    let pos = atoms.positions();
    let numbers = atoms.numbers();

    let mut raw: Vec<(f64, f64, [i32; 3], f64)> = Vec::new();
    for h in -h_max..=h_max {
        for k in -k_max..=k_max {
            for l in -l_max..=l_max {
                if h == 0 && k == 0 && l == 0 {
                    continue;
                }
                let g = b0 * (h as f64) + b1 * (k as f64) + b2 * (l as f64);
                let g_norm = g.norm();
                if g_norm > g_max || g_norm < 1e-12 {
                    continue;
                }
                let sin_theta = 0.5 * wavelength_a * g_norm;
                if sin_theta >= 1.0 {
                    continue;
                }
                let theta = sin_theta.asin();
                let two_theta_deg = (2.0 * theta).to_degrees();
                if two_theta_deg > two_theta_max_deg {
                    continue;
                }

                // Structure factor F_hkl = Σ_j Z_j exp(2π i G · r_j)
                let mut f_hkl = Complex64::new(0.0, 0.0);
                for j in 0..nat {
                    let r = Vec3::new(pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]);
                    let phase = 2.0 * PI * g.dot(r);
                    f_hkl += Complex64::new(phase.cos(), phase.sin()) * (numbers[j] as f64);
                }
                let cos_t = theta.cos();
                let cos_2t = (2.0 * theta).cos();
                let lp = if sin_theta > 1e-6 && cos_t > 1e-6 {
                    (1.0 + cos_2t * cos_2t) / (sin_theta * sin_theta * cos_t)
                } else {
                    0.0
                };
                let intensity = f_hkl.norm_sqr() * lp;
                if intensity > 1e-10 {
                    raw.push((two_theta_deg, intensity, [h, k, l], 1.0 / g_norm));
                }
            }
        }
    }

    raw.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut two_theta_deg: Vec<f64> = Vec::new();
    let mut intensities: Vec<f64> = Vec::new();
    let mut hkls = Vec::new();
    let mut d_spacings_a = Vec::new();

    for (tt, inten, hkl, d) in raw {
        if let Some(last_tt) = two_theta_deg.last().copied() {
            if (tt - last_tt).abs() <= merge_tol_deg {
                if let Some(last_i) = intensities.last_mut() {
                    *last_i += inten;
                }
                continue;
            }
        }
        two_theta_deg.push(tt);
        intensities.push(inten);
        hkls.push(hkl);
        d_spacings_a.push(d);
    }

    let max_i = intensities.iter().copied().fold(0.0f64, f64::max);
    if max_i > 0.0 {
        for v in &mut intensities {
            *v = (*v / max_i) * 100.0;
        }
    }

    Ok(XrdPattern {
        wavelength_a,
        two_theta_deg,
        intensities,
        hkls,
        d_spacings_a,
    })
}

fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |acc, k| acc * k as f64)
}

/// Associated Legendre polynomial `P_l^m(x)` for `0 <= m <= l` (with
/// Condon–Shortley phase).
fn assoc_legendre(l: usize, m: usize, x: f64) -> f64 {
    let mut pmm = 1.0;
    if m > 0 {
        let somx2 = ((1.0 - x) * (1.0 + x)).max(0.0).sqrt();
        let mut fact = 1.0;
        for _ in 1..=m {
            pmm *= -fact * somx2;
            fact += 2.0;
        }
    }
    if l == m {
        return pmm;
    }
    let mut pmmp1 = x * (2 * m + 1) as f64 * pmm;
    if l == m + 1 {
        return pmmp1;
    }
    let mut pll = 0.0;
    for ll in (m + 2)..=l {
        pll = ((2 * ll - 1) as f64 * x * pmmp1 - (ll + m - 1) as f64 * pmm) / (ll - m) as f64;
        pmm = pmmp1;
        pmmp1 = pll;
    }
    pll
}

/// Spherical harmonic `Y_l^m(θ, φ)` for `m >= 0`.
fn sph_harm_pos_m(l: usize, m: usize, cos_theta: f64, phi: f64) -> Complex64 {
    let norm = ((2 * l + 1) as f64 / (4.0 * PI) * factorial(l - m) / factorial(l + m)).sqrt();
    let plm = assoc_legendre(l, m, cos_theta.clamp(-1.0, 1.0));
    let mp = m as f64 * phi;
    Complex64::new(mp.cos(), mp.sin()) * (norm * plm)
}

/// Compute per-atom Steinhardt bond-orientational order parameter `q_l(i)` for
/// every atom in `atoms` using minimum-image neighbors within `cutoff`.
///
/// Reference values for ideal 12-coordinated environments:
/// - FCC: `q_4 ≈ 0.1909`, `q_6 ≈ 0.5745`
/// - HCP: `q_4 ≈ 0.0972`, `q_6 ≈ 0.4848`
/// - Simple cubic (6 neighbors): `q_4 ≈ 0.7638`, `q_6 ≈ 0.3536`
pub fn steinhardt_ql(atoms: &Atoms, l: usize, cutoff: f64) -> Result<Vec<f64>> {
    if l == 0 || l > 12 {
        return Err(FastAtomsError::analysis(
            "steinhardt_ql: angular momentum l must be in 1..=12",
        ));
    }
    if !(cutoff > 0.0) || !cutoff.is_finite() {
        return Err(FastAtomsError::analysis(
            "steinhardt_ql: cutoff must be positive and finite",
        ));
    }
    let nat = atoms.size();
    let pos = atoms.positions();
    let cell = atoms.cell();
    let has_cell = cell.is_invertible();
    let c2 = cutoff * cutoff;
    let pref = 4.0 * PI / (2 * l + 1) as f64;

    let mut out = vec![0.0f64; nat];
    for i in 0..nat {
        let ri = Vec3::new(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
        let mut qlm = vec![Complex64::new(0.0, 0.0); l + 1];
        let mut count = 0usize;

        for j in 0..nat {
            if i == j {
                continue;
            }
            let rj = Vec3::new(pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]);
            let d = if has_cell {
                cell.minimum_image(rj - ri)
            } else {
                rj - ri
            };
            let d2 = d.norm2();
            if d2 > 1e-12 && d2 <= c2 {
                let r = d2.sqrt();
                let cos_t = d.z / r;
                let phi = d.y.atan2(d.x);
                for (m, slot) in qlm.iter_mut().enumerate() {
                    *slot += sph_harm_pos_m(l, m, cos_t, phi);
                }
                count += 1;
            }
        }

        if count > 0 {
            let inv_n = 1.0 / count as f64;
            let mut sum_sq = (qlm[0] * inv_n).norm_sqr();
            for item in &qlm[1..] {
                // |Y_l^{-m}|^2 == |Y_l^m|^2
                sum_sq += 2.0 * (*item * inv_n).norm_sqr();
            }
            out[i] = (pref * sum_sq).sqrt();
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;
    use approx::assert_abs_diff_eq;

    #[test]
    fn powder_xrd_simple_cubic_matches_bragg_law() {
        let a = 4.0;
        let sc = Atoms::from_symbols(&["Po".into()], vec![0.0, 0.0, 0.0], Cell::cubic(a)).unwrap();
        let pat = powder_xrd(&sc, CU_KA_WAVELENGTH_A, 60.0, 0.1).unwrap();
        assert!(!pat.two_theta_deg.is_empty());
        // First peak is (100): 2θ = 2 * arcsin(λ / (2a)).
        let expected = (2.0 * (CU_KA_WAVELENGTH_A / (2.0 * a)).asin()).to_degrees();
        assert_abs_diff_eq!(pat.two_theta_deg[0], expected, epsilon = 0.05);
        assert_abs_diff_eq!(pat.d_spacings_a[0], a, epsilon = 1e-6);
    }

    #[test]
    fn steinhardt_q4_and_q6_match_ideal_fcc_and_sc() {
        // Ideal simple cubic 6-neighbor shell around origin.
        let mut sc_pos = vec![0.0, 0.0, 0.0];
        for (x, y, z) in [
            (1.0, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ] {
            sc_pos.extend_from_slice(&[x, y, z]);
        }
        let sc = Atoms::new(vec![1; 7], sc_pos, Cell::default()).unwrap();
        let q4_sc = steinhardt_ql(&sc, 4, 1.2).unwrap();
        let q6_sc = steinhardt_ql(&sc, 6, 1.2).unwrap();
        assert_abs_diff_eq!(q4_sc[0], 0.76376, epsilon = 1e-3);
        assert_abs_diff_eq!(q6_sc[0], 0.35355, epsilon = 1e-3);

        // Ideal FCC 12-neighbor shell around origin.
        let mut fcc_pos = vec![0.0, 0.0, 0.0];
        let s = 1.0 / 2.0f64.sqrt();
        for a in [-s, s] {
            for b in [-s, s] {
                fcc_pos.extend_from_slice(&[a, b, 0.0]);
                fcc_pos.extend_from_slice(&[a, 0.0, b]);
                fcc_pos.extend_from_slice(&[0.0, a, b]);
            }
        }
        let fcc = Atoms::new(vec![1; 13], fcc_pos, Cell::default()).unwrap();
        let q4_fcc = steinhardt_ql(&fcc, 4, 1.2).unwrap();
        let q6_fcc = steinhardt_ql(&fcc, 6, 1.2).unwrap();
        assert_abs_diff_eq!(q4_fcc[0], 0.19094, epsilon = 1e-3);
        assert_abs_diff_eq!(q6_fcc[0], 0.57452, epsilon = 1e-3);
    }
}
