//! Phonon scattering channels: 3-phonon anharmonic self-energy (Gaussian
//! smearing), Tamura isotope mass-variance scattering, and Casimir boundary
//! scattering.

use std::f64::consts::{PI, SQRT_2, TAU};

use num_complex::Complex64;

use crate::core::vec3::Vec3;
use crate::phonon::anharmonic::fc3::SparseFC3;
use crate::phonon::phonons::PhononMesh;

/// Configuration for phonon linewidth / lifetime calculations.
#[derive(Clone, Debug, PartialEq)]
pub struct ScatteringConfig {
    /// Gaussian smearing width `σ` in THz for energy conservation.
    pub smearing_thz: f64,
    /// Use parameter-free Blöchl linear tetrahedron integration for 3-phonon
    /// energy conservation instead of Gaussian smearing.
    pub use_tetrahedron: bool,
    /// Optional Tamura mass-variance parameters `g2` per primitive-cell atom.
    pub isotope_g2: Option<Vec<f64>>,
    /// Optional Casimir boundary scattering length `L` in meters.
    pub boundary_length_m: Option<f64>,
    /// Modes below this frequency (THz) are skipped as acoustic zeros / imaginary.
    pub cutoff_thz: f64,
}

impl Default for ScatteringConfig {
    fn default() -> Self {
        Self {
            smearing_thz: 0.1,
            use_tetrahedron: false,
            isotope_g2: None,
            boundary_length_m: None,
            cutoff_thz: 1e-3,
        }
    }
}

#[inline]
pub fn gaussian_delta(delta: f64, sigma: f64) -> f64 {
    let x = delta / sigma;
    (-0.5 * x * x).exp() / (sigma * SQRT_2 * PI.sqrt())
}

/// Parameter-free Blöchl linear tetrahedron delta weight `δ(ω - ω(k))` for a
/// single tetrahedron with corner energies `corners` (normalized so that
/// `∫ δ(ω) dω = 1.0`).
pub fn tetrahedron_energy_delta(omega: f64, mut corners: [f64; 4]) -> f64 {
    corners.sort_by(|a, b| a.total_cmp(b));
    let [e0, e1, e2, e3] = corners;
    if omega <= e0 || omega >= e3 {
        return 0.0;
    }
    if omega < e1 {
        let d = (e1 - e0) * (e2 - e0) * (e3 - e0);
        if d <= 0.0 {
            0.0
        } else {
            let x = omega - e0;
            3.0 * x * x / d
        }
    } else if omega < e2 {
        let d21 = e2 - e1;
        let d31 = e3 - e1;
        let d20 = e2 - e0;
        let d30 = e3 - e0;
        let denom = d21 * d31 * d20 * d30;
        if denom <= 0.0 {
            0.0
        } else {
            let x = omega - e1;
            let term1 = 3.0 * (e1 - e0) / (d20 * d30);
            let term2 = 6.0 * x / (d20 * d30);
            let term3 = -3.0 * (d20 + d31) * x * x / (d21 * d31 * d20 * d30);
            (term1 + term2 + term3).max(0.0)
        }
    } else {
        let d = (e3 - e0) * (e3 - e1) * (e3 - e2);
        if d <= 0.0 {
            0.0
        } else {
            let x = e3 - omega;
            3.0 * x * x / d
        }
    }
}

/// Bose-Einstein occupation number `n(ν, T)` for `ν` in THz and `T` in K.
#[inline]
pub fn bose_einstein(freq_thz: f64, temperature_k: f64) -> f64 {
    if temperature_k <= 0.0 || freq_thz <= 0.0 {
        return 0.0;
    }
    const H_THZ_TO_EV: f64 = 4.135_667_696e-3;
    const KB_EV_PER_K: f64 = 8.617_333_262_145e-5;
    let x = (freq_thz * H_THZ_TO_EV) / (KB_EV_PER_K * temperature_k);
    if x > 40.0 {
        0.0
    } else {
        1.0 / ((x.exp() - 1.0).max(1e-300))
    }
}

/// Casimir boundary scattering rate `Γ_bd = |v| / (2 L)` converted to THz
/// (`v` in `Å·THz` -> `m/s` via `* 100`, `L` in meters, rate in `THz = 1e12 s^-1`).
#[inline]
pub fn casimir_scattering_rate(v_ang_thz: Vec3, boundary_length_m: f64) -> f64 {
    if !(boundary_length_m > 0.0) {
        return 0.0;
    }
    let v_m_s = v_ang_thz.norm() * 100.0;
    (v_m_s / (2.0 * boundary_length_m)) * 1e-12
}

/// Tamura isotope mass-variance scattering rate `Γ_iso` in THz.
pub fn tamura_isotope_rate(
    omega_thz: f64,
    band: usize,
    q_idx: usize,
    mesh: &PhononMesh,
    g2: &[f64],
    sigma_thz: f64,
) -> f64 {
    let Some(ref all_eigs) = mesh.eigenvectors else {
        return 0.0;
    };
    if omega_thz <= 0.0 || g2.len() != mesh.unit_cell_size {
        return 0.0;
    }
    let total_weight: f64 = mesh.weights.iter().map(|&w| w as f64).sum();
    if !(total_weight > 0.0) {
        return 0.0;
    }
    let nat = mesh.unit_cell_size;
    let eig_q = &all_eigs[q_idx];
    let dim = eig_q.size();
    let eq_data = eig_q.data();

    let mut sum = 0.0;
    for (qp, freqs) in mesh.frequencies.iter().enumerate() {
        let wq = mesh.weights[qp] as f64;
        let eig_qp = &all_eigs[qp];
        let eqp_data = eig_qp.data();
        for (bp, &wp) in freqs.iter().enumerate() {
            if wp <= 0.0 {
                continue;
            }
            let d = gaussian_delta(omega_thz - wp, sigma_thz);
            if d < 1e-14 {
                continue;
            }
            let mut atom_term = 0.0;
            for a in 0..nat {
                let mut dot = Complex64::new(0.0, 0.0);
                for alpha in 0..3 {
                    dot += eq_data[(3 * a + alpha) * dim + band].conj()
                        * eqp_data[(3 * a + alpha) * dim + bp];
                }
                atom_term += g2[a] * dot.norm_sqr();
            }
            sum += wq * d * atom_term;
        }
    }
    // Angular HWHM Γ_iso [rad/ps] = (π / 4N) ω² δ(ω) = (π² / 2N) ν² δ(ν).
    (PI * PI * omega_thz * omega_thz / (2.0 * total_weight)) * sum
}

/// Evaluate the real-space → reciprocal-space 3-phonon matrix element
/// `Φ(λ, λ', λ'')` (without the `1/√(N ω ω' ω'')` prefactor) using
/// Wigner–Seitz minimum-image shortest vectors.
#[allow(clippy::too_many_arguments)]
pub fn three_phonon_vertex(
    fc3: &SparseFC3,
    unit_cell_index: &[usize],
    shortest_vectors: &[Vec<([i32; 3], f64)>],
    total_supercell: usize,
    masses: &[f64],
    eigs_q: &[Complex64],
    eigs_q1: &[Complex64],
    eigs_q2: &[Complex64],
    band: usize,
    band1: usize,
    band2: usize,
    q1: Vec3,
    q2: Vec3,
) -> Complex64 {
    let dim = 3 * fc3.np_atoms;
    let mut acc = Complex64::new(0.0, 0.0);
    for blk in &fc3.blocks {
        let a = blk.a as usize;
        let j = blk.j as usize;
        let k = blk.k as usize;
        let b = unit_cell_index[j];
        let c = unit_cell_index[k];
        let inv_m = 1.0 / (masses[a] * masses[b] * masses[c]).sqrt();

        let mut phase1 = Complex64::new(0.0, 0.0);
        for &(lj, wj) in &shortest_vectors[a * total_supercell + j] {
            let angle1 = TAU * (q1.x * lj[0] as f64 + q1.y * lj[1] as f64 + q1.z * lj[2] as f64);
            phase1 += wj * Complex64::new(angle1.cos(), angle1.sin());
        }
        let mut phase2 = Complex64::new(0.0, 0.0);
        for &(lk, wk) in &shortest_vectors[a * total_supercell + k] {
            let angle2 = TAU * (q2.x * lk[0] as f64 + q2.y * lk[1] as f64 + q2.z * lk[2] as f64);
            phase2 += wk * Complex64::new(angle2.cos(), angle2.sin());
        }
        let phase = phase1 * phase2 * inv_m;

        let mut inner = Complex64::new(0.0, 0.0);
        for alpha in 0..3 {
            let ea = eigs_q[(3 * a + alpha) * dim + band];
            for beta in 0..3 {
                let eb = eigs_q1[(3 * b + beta) * dim + band1];
                let eab = ea * eb;
                for gamma in 0..3 {
                    let phi = blk.tensor[alpha][beta][gamma];
                    if phi != 0.0 {
                        let ec = eigs_q2[(3 * c + gamma) * dim + band2];
                        inner += phi * eab * ec;
                    }
                }
            }
        }
        acc += phase * inner;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tetrahedron_energy_delta_integrates_to_one() {
        let corners = [1.0, 2.0, 3.5, 5.0];
        let n = 4000usize;
        let lo = 0.5;
        let hi = 5.5;
        let dw = (hi - lo) / n as f64;
        let mut integral = 0.0;
        for i in 0..n {
            let w = lo + (i as f64 + 0.5) * dw;
            integral += tetrahedron_energy_delta(w, corners) * dw;
        }
        assert!(
            (integral - 1.0).abs() < 1e-3,
            "expected tetrahedron delta integral ≈ 1.0, got {}",
            integral
        );
    }
}
