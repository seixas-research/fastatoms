//! Powder X-ray diffraction (`XRD`) simulation and Steinhardt bond-orientational
//! order parameters (`q_4`, `q_6`).

use std::f64::consts::PI;

use num_complex::Complex64;

use crate::core::atoms::Atoms;
use crate::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};

/// Cromer–Mann (1968) X-ray atomic form factor `f_Z(s)` where
/// `s = sin(θ) / λ = |G| / 2` in `Å⁻¹`:
/// `f(s) = Σ_{k=1}^4 a_k exp(-b_k s²) + c`.
///
/// Exact tabulated ITC Vol. C coefficients for common elements, with a smooth
/// Thomas–Fermi–Dirac fallback matching `f(0) = Z` for all other elements.
pub fn cromer_mann_form_factor(z: i32, s_inv_a: f64) -> f64 {
    // (a1, b1, a2, b2, a3, b3, a4, b4, c) from International Tables for Crystallography Vol. C
    let coeff: Option<[f64; 9]> = match z {
        1 => Some([0.489918, 20.6593, 0.262003, 7.74039, 0.196767, 49.5519, 0.049879, 2.20159, 0.001305]),
        3 => Some([1.1282, 3.9546, 0.7508, 1.0524, 0.6175, 85.3905, 0.4653, 168.261, 0.0377]),
        5 => Some([2.0545, 23.2185, 1.3326, 1.0210, 1.0979, 60.3498, 0.7068, 140.312, -0.1932]),
        6 => Some([2.3100, 20.8439, 1.0200, 10.2075, 1.5886, 0.5687, 0.8650, 51.6512, 0.2156]),
        7 => Some([12.2126, 0.00570, 3.13220, 9.89330, 2.01250, 28.9975, 1.16630, 0.58260, -11.529]),
        8 => Some([3.0485, 13.2771, 2.2868, 5.7011, 1.5463, 0.3239, 0.8670, 32.9089, 0.2508]),
        9 => Some([3.5392, 10.2825, 2.6412, 4.2944, 1.5170, 0.2615, 1.0243, 26.1476, 0.2776]),
        11 => Some([4.7626, 3.2850, 3.1736, 8.8422, 1.2674, 0.3136, 1.1128, 129.424, 0.6760]),
        12 => Some([5.4204, 2.8275, 2.1735, 79.2611, 1.2269, 0.3808, 2.3073, 7.1937, 0.8584]),
        13 => Some([6.4202, 3.0387, 1.9002, 0.7426, 1.5936, 31.5472, 1.9646, 85.0886, 1.1151]),
        14 => Some([6.2915, 2.4386, 3.0353, 32.3337, 1.9891, 0.6785, 1.5410, 81.6937, 1.1407]),
        15 => Some([6.4345, 1.9067, 4.1791, 27.1570, 1.7800, 0.5260, 1.4908, 68.1645, 1.1149]),
        16 => Some([6.9053, 1.4679, 5.2034, 22.2151, 1.4379, 0.2536, 1.5863, 56.1720, 0.8669]),
        17 => Some([11.4604, 0.0104, 7.1964, 1.1662, 6.2556, 18.5194, 1.6455, 47.7784, -9.5574]),
        18 => Some([7.4845, 0.9072, 6.7723, 14.8407, 0.6539, 43.8983, 1.6442, 33.3929, 1.4445]),
        19 => Some([8.2186, 12.7949, 7.4398, 0.7748, 1.0519, 213.187, 0.8659, 41.6841, 1.4228]),
        20 => Some([8.6266, 10.4421, 7.3873, 0.6599, 1.5899, 85.7484, 1.0211, 178.437, 1.3751]),
        22 => Some([9.7595, 7.8508, 7.3558, 0.5000, 1.6991, 35.6338, 1.9021, 116.105, 1.2807]),
        26 => Some([11.7695, 4.7611, 7.3573, 0.3072, 3.5222, 15.3535, 2.3045, 76.8805, 1.0369]),
        27 => Some([12.2841, 4.2791, 7.3409, 0.2784, 4.0034, 13.5359, 2.3488, 71.1692, 1.0118]),
        28 => Some([12.8376, 3.8785, 7.2920, 0.2565, 4.4438, 12.1763, 2.3800, 66.3421, 1.0341]),
        29 => Some([13.3380, 3.5828, 7.1676, 0.2470, 5.6158, 11.3966, 1.6735, 64.8126, 1.1910]),
        30 => Some([14.0743, 3.2655, 7.0318, 0.2333, 5.1652, 10.3163, 2.4100, 58.7097, 1.3041]),
        31 => Some([15.2354, 3.0669, 6.7006, 0.2412, 4.3591, 10.7805, 2.9623, 61.4135, 1.7189]),
        32 => Some([16.0816, 2.8509, 6.3747, 0.2516, 3.7068, 11.4468, 3.6830, 54.7625, 2.1313]),
        33 => Some([16.6723, 2.6345, 6.0701, 0.2647, 3.4313, 12.9479, 4.2779, 47.7972, 2.5310]),
        47 => Some([19.2808, 0.6446, 16.6885, 7.4726, 4.8045, 24.6605, 1.0463, 99.8156, 5.1790]),
        50 => Some([19.1889, 5.8303, 19.1005, 0.5031, 4.4585, 26.8909, 2.4663, 83.9571, 4.7821]),
        78 => Some([27.0059, 1.51293, 17.7639, 8.81174, 15.7131, 0.424593, 5.7837, 38.6103, 11.6883]),
        79 => Some([16.8819, 0.4611, 18.5913, 8.6216, 25.5582, 1.4826, 5.8600, 36.3956, 12.0658]),
        82 => Some([31.0617, 0.6902, 13.0637, 2.3576, 18.4420, 8.6180, 5.9696, 47.2579, 13.4118]),
        _ => None,
    };
    let s2 = s_inv_a * s_inv_a;
    if let Some(c) = coeff {
        (c[0] * (-c[1] * s2).exp()
            + c[2] * (-c[3] * s2).exp()
            + c[4] * (-c[5] * s2).exp()
            + c[6] * (-c[7] * s2).exp()
            + c[8])
            .max(0.0)
    } else {
        let zf = (z.max(1)) as f64;
        let q_scale = 2.5 * s_inv_a / zf.cbrt();
        zf / (1.0 + q_scale * q_scale)
    }
}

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

                // Structure factor F_hkl = Σ_j f_j(sin θ / λ) exp(2π i G · r_j)
                let s_inv_a = 0.5 * g_norm;
                let mut f_hkl = Complex64::new(0.0, 0.0);
                for j in 0..nat {
                    let r = Vec3::new(pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]);
                    let phase = 2.0 * PI * g.dot(r);
                    let fj = cromer_mann_form_factor(numbers[j], s_inv_a);
                    f_hkl += Complex64::new(phase.cos(), phase.sin()) * fj;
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

/// Simulated powder neutron diffraction pattern separating nuclear and magnetic
/// Bragg scattering intensities (including pure magnetic Type IV AFM peaks!).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NeutronPattern {
    pub wavelength_a: f64,
    pub two_theta_deg: Vec<f64>,
    pub nuclear_intensities: Vec<f64>,
    pub magnetic_intensities: Vec<f64>,
    pub total_intensities: Vec<f64>,
    pub hkls: Vec<[i32; 3]>,
    pub d_spacings_a: Vec<f64>,
}

/// Coherent bound neutron scattering length `b_c` (in fm) for common elements
/// (NIST / Sears 1992), with a smooth `~ 1.25 * A^{1/3}` fallback.
fn neutron_scattering_length_fm(z: i32) -> f64 {
    match z {
        1 => -3.739,
        6 => 6.646,
        7 => 9.36,
        8 => 5.803,
        14 => 4.149,
        22 => -3.438,
        23 => -0.382,
        24 => 3.635,
        25 => -3.73,
        26 => 9.45,
        27 => 2.49,
        28 => 10.3,
        29 => 7.718,
        44 => 7.03,
        52 => 5.80,
        _ => 1.5 * ((2 * z.max(1)) as f64).cbrt(),
    }
}

/// Dipole magnetic form factor `<j_0(s)>` (`s = sin θ / λ` in `Å⁻¹`), using
/// a smooth 3d transition-metal Brown (ITC Vol. C) approximation normalized to `1.0` at `s = 0`.
fn magnetic_form_factor(s_inv_a: f64) -> f64 {
    let s2 = s_inv_a * s_inv_a;
    // Representative 3d transition-metal <j0> decay (Fe/Mn/Cr/Ni)
    (0.4220 * (-17.30 * s2).exp() + 0.5948 * (-6.08 * s2).exp() - 0.0168).max(0.0)
}

/// Compute simulated powder neutron diffraction (nuclear + magnetic) using:
/// - Nuclear structure factor `F_N(G) = Σ_j b_j exp(2π i G · r_j)`
/// - Magnetic interaction vector `F_M(G) = p * Σ_j f_j^{mag}(s) [m_j - (q̂ · m_j) q̂] exp(2π i G · r_j)`
///   where `p = γ r_0 / 2 = 2.695 fm / μ_B` (standard neutron magnetometry prefactor).
/// - Unpolarized total intensity `I_tot = (|F_N|² + |F_M|²) * L(θ)` (Lorentz factor `1 / (sin²θ cosθ)`).
pub fn magnetic_neutron_diffraction(
    atoms: &Atoms,
    wavelength_a: f64,
    two_theta_max_deg: f64,
    merge_tol_deg: f64,
) -> Result<NeutronPattern> {
    if !atoms.cell().is_invertible() {
        return Err(FastAtomsError::analysis(
            "magnetic_neutron_diffraction: requires a periodic 3D cell",
        ));
    }
    if !(wavelength_a > 0.0) || !wavelength_a.is_finite() {
        return Err(FastAtomsError::analysis(
            "magnetic_neutron_diffraction: wavelength must be positive and finite",
        ));
    }
    const P_FM_PER_MUB: f64 = 2.695;

    let theta_max_rad = (two_theta_max_deg.clamp(1.0, 179.0) * 0.5).to_radians();
    let g_max = 2.0 * theta_max_rad.sin() / wavelength_a;

    let cell = atoms.cell();
    let recip = cell.reciprocal();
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
    let mag_vecs = atoms.magmoms().as_vectors(nat);

    // (2theta, I_nuc, I_mag, hkl, d)
    let mut raw: Vec<(f64, f64, f64, [i32; 3], f64)> = Vec::new();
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
                let q_hat = g / g_norm;
                let f_mag_form = magnetic_form_factor(0.5 * g_norm);

                let mut f_nuc = Complex64::new(0.0, 0.0);
                let mut f_mag = [Complex64::new(0.0, 0.0); 3];
                for j in 0..nat {
                    let r = Vec3::new(pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]);
                    let phase = 2.0 * PI * g.dot(r);
                    let exp_i = Complex64::new(phase.cos(), phase.sin());
                    f_nuc += exp_i * neutron_scattering_length_fm(numbers[j]);

                    let m = mag_vecs[j];
                    if m.norm2() > 0.0 {
                        let m_perp = m - q_hat * m.dot(q_hat);
                        let pref = exp_i * (P_FM_PER_MUB * f_mag_form);
                        f_mag[0] += pref * m_perp.x;
                        f_mag[1] += pref * m_perp.y;
                        f_mag[2] += pref * m_perp.z;
                    }
                }
                let cos_t = theta.cos();
                let lorentz = if sin_theta > 1e-6 && cos_t > 1e-6 {
                    1.0 / (sin_theta * sin_theta * cos_t)
                } else {
                    0.0
                };
                let i_nuc = f_nuc.norm_sqr() * lorentz;
                let i_mag = (f_mag[0].norm_sqr() + f_mag[1].norm_sqr() + f_mag[2].norm_sqr()) * lorentz;
                if i_nuc + i_mag > 1e-10 {
                    raw.push((two_theta_deg, i_nuc, i_mag, [h, k, l], 1.0 / g_norm));
                }
            }
        }
    }

    raw.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut two_theta_deg: Vec<f64> = Vec::new();
    let mut nuclear_intensities: Vec<f64> = Vec::new();
    let mut magnetic_intensities: Vec<f64> = Vec::new();
    let mut total_intensities: Vec<f64> = Vec::new();
    let mut hkls = Vec::new();
    let mut d_spacings_a = Vec::new();

    for (tt, inuc, imag, hkl, d) in raw {
        if let Some(last_tt) = two_theta_deg.last().copied() {
            if (tt - last_tt).abs() <= merge_tol_deg {
                *nuclear_intensities.last_mut().unwrap() += inuc;
                *magnetic_intensities.last_mut().unwrap() += imag;
                *total_intensities.last_mut().unwrap() += inuc + imag;
                continue;
            }
        }
        two_theta_deg.push(tt);
        nuclear_intensities.push(inuc);
        magnetic_intensities.push(imag);
        total_intensities.push(inuc + imag);
        hkls.push(hkl);
        d_spacings_a.push(d);
    }

    let max_tot = total_intensities.iter().copied().fold(0.0f64, f64::max);
    if max_tot > 0.0 {
        let s = 100.0 / max_tot;
        for v in &mut nuclear_intensities { *v *= s; }
        for v in &mut magnetic_intensities { *v *= s; }
        for v in &mut total_intensities { *v *= s; }
    }

    Ok(NeutronPattern {
        wavelength_a,
        two_theta_deg,
        nuclear_intensities,
        magnetic_intensities,
        total_intensities,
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
    let has_cell = cell.is_invertible() && cell.any_pbc();
    let pref = 4.0 * PI / (2 * l + 1) as f64;

    let mut qlms = vec![vec![Complex64::new(0.0, 0.0); l + 1]; nat];
    let mut counts = vec![0usize; nat];

    if has_cell {
        // O(N) cell-linked neighbor list: handles multi-image periodic neighbors
        // accurately even on small primitive/conventional unit cells (e.g. 4-atom FCC).
        let nl = build_neighbor_list(
            atoms,
            &NeighborListOptions {
                cutoff,
                full: true,
                store_vectors: true,
                store_distances: true,
                ..NeighborListOptions::default()
            },
        )?;
        for p in 0..nl.size() {
            let r = nl.distances[p];
            if r <= 1e-6 {
                continue;
            }
            let i = nl.i[p] as usize;
            let dx = nl.vectors[3 * p];
            let dy = nl.vectors[3 * p + 1];
            let dz = nl.vectors[3 * p + 2];
            let cos_t = dz / r;
            let phi = dy.atan2(dx);
            for (m, slot) in qlms[i].iter_mut().enumerate() {
                *slot += sph_harm_pos_m(l, m, cos_t, phi);
            }
            counts[i] += 1;
        }
    } else {
        let c2 = cutoff * cutoff;
        for i in 0..nat {
            let ri = Vec3::new(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
            for j in 0..nat {
                if i == j {
                    continue;
                }
                let rj = Vec3::new(pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]);
                let d = rj - ri;
                let d2 = d.norm2();
                if d2 > 1e-12 && d2 <= c2 {
                    let r = d2.sqrt();
                    let cos_t = d.z / r;
                    let phi = d.y.atan2(d.x);
                    for (m, slot) in qlms[i].iter_mut().enumerate() {
                        *slot += sph_harm_pos_m(l, m, cos_t, phi);
                    }
                    counts[i] += 1;
                }
            }
        }
    }

    let mut out = vec![0.0f64; nat];
    for i in 0..nat {
        if counts[i] > 0 {
            let inv_n = 1.0 / counts[i] as f64;
            let mut sum_sq = (qlms[i][0] * inv_n).norm_sqr();
            for item in &qlms[i][1..] {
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
