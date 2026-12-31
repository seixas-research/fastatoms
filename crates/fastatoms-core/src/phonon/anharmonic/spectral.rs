//! Cumulative and spectral lattice thermal conductivity:
//! - Mean-free-path (MFP) accumulation `κ_cum(Λ)` where `Λ_λ = |v_{g,λ}| τ_λ` (in `nm`).
//! - Frequency-resolved spectral conductivity `κ(ω)` (`W/(m·K·THz)`) and its
//!   cumulative integral `κ_cum(ω)` (`W/(m·K)`).

use std::f64::consts::PI;

use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};
use crate::phonon::anharmonic::bte::mode_heat_capacity_j_per_k;
use crate::phonon::phonons::PhononMesh;

/// Accumulation axis for [`compute_cumulative_kappa`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CumulativeAxis {
    /// Accumulate by scalar phonon mean free path `Λ = |v_g| τ` in `nm`.
    Mfp,
    /// Accumulate by phonon frequency `ω` in `THz`.
    Frequency,
}

/// Output of cumulative / spectral thermal conductivity analysis.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpectralKappaResult {
    /// Grid coordinates: `Λ` in `nm` (MFP) or `ω` in `THz` (frequency).
    pub grid: Vec<f64>,
    /// Differential density `dκ/dΛ` (`W/(m·K·nm)`) or `κ(ω)` (`W/(m·K·THz)`).
    pub differential: Vec<f64>,
    /// Cumulative conductivity `κ_cum(Λ)` or `κ_cum(ω)` in `W/(m·K)`.
    pub cumulative: Vec<f64>,
    /// Optional coherent Wigner cumulative contribution `κ_c,cum(ω)` in `W/(m·K)`.
    pub cumulative_c: Option<Vec<f64>>,
}

/// Collect `(freq_thz, mfp_nm, delta_kappa_avg)` for every active mode on `mesh`.
fn collect_mode_contributions(
    mesh: &PhononMesh,
    velocities: &[Vec<Vec3>],
    volume_a3: f64,
    lifetimes_ps: &[Vec<f64>],
    temperature_k: f64,
    cutoff_thz: f64,
) -> Result<Vec<(f64, f64, f64)>> {
    if !(volume_a3 > 0.0) || !volume_a3.is_finite() {
        return Err(FastAtomsError::phonon(
            "spectral: unit-cell volume must be positive and finite",
        ));
    }
    let nq = mesh.qpoints.len();
    if nq == 0 || velocities.len() != nq || lifetimes_ps.len() != nq {
        return Err(FastAtomsError::phonon(
            "spectral: mismatched array dimensions",
        ));
    }

    let total_weight: f64 = mesh.weights.iter().map(|&w| w as f64).sum();
    let v0_m3 = volume_a3 * 1e-30;
    let inv_nv = 1.0 / (total_weight * v0_m3);

    let mut out = Vec::new();
    for qi in 0..nq {
        let wq = mesh.weights[qi] as f64;
        for b in 0..mesh.frequencies[qi].len() {
            let nu = mesh.frequencies[qi][b];
            let tau_ps = lifetimes_ps[qi][b];
            if nu <= cutoff_thz || !(tau_ps > 0.0) || !tau_ps.is_finite() {
                continue;
            }
            let c_mode = mode_heat_capacity_j_per_k(nu, temperature_k);
            let v_a_thz = velocities[qi][b];
            let v_ms = v_a_thz * 100.0; // Å·THz -> m/s
            let tau_s = tau_ps * 1e-12;
            let dk = wq * c_mode * (v_ms.norm2() / 3.0) * tau_s * inv_nv;
            // 1 Å·THz · ps = 100 m/s · 1e-12 s = 1e-10 m = 0.1 nm
            let mfp_nm = v_a_thz.norm() * tau_ps * 0.1;
            out.push((nu, mfp_nm, dk));
        }
    }
    Ok(out)
}

/// Build a log-spaced grid `[lo, hi]` with `n` points.
fn log_space(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let n = n.max(2);
    let log_lo = lo.max(1e-6).ln();
    let log_hi = hi.max(lo * 1.01).ln();
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            (log_lo + t * (log_hi - log_lo)).exp()
        })
        .collect()
}

/// Compute cumulative thermal conductivity `κ_cum(Λ)` as a function of scalar
/// phonon mean free path `Λ = |v_g| τ` (in `nm`).
///
/// If `mfp_grid_nm` is empty, a 200-point log-spaced grid spanning the active
/// mode MFP range is generated automatically.
pub fn compute_cumulative_kappa_mfp(
    mesh: &PhononMesh,
    velocities: &[Vec<Vec3>],
    volume_a3: f64,
    lifetimes_ps: &[Vec<f64>],
    temperature_k: f64,
    cutoff_thz: f64,
    mfp_grid_nm: &[f64],
) -> Result<SpectralKappaResult> {
    let mut modes = collect_mode_contributions(
        mesh,
        velocities,
        volume_a3,
        lifetimes_ps,
        temperature_k,
        cutoff_thz,
    )?;
    modes.sort_by(|a, b| a.1.total_cmp(&b.1));

    let grid = if !mfp_grid_nm.is_empty() {
        mfp_grid_nm.to_vec()
    } else if let (Some(first), Some(last)) = (modes.first(), modes.last()) {
        log_space((first.1 * 0.5).max(1e-4), last.1 * 1.2, 200)
    } else {
        vec![0.1, 1.0, 10.0]
    };

    let mut cumulative = Vec::with_capacity(grid.len());
    let mut running = 0.0;
    let mut cursor = 0usize;
    for &lam in &grid {
        while cursor < modes.len() && modes[cursor].1 <= lam {
            running += modes[cursor].2;
            cursor += 1;
        }
        cumulative.push(running);
    }

    let mut differential = vec![0.0; grid.len()];
    for i in 1..grid.len() {
        let dl = grid[i] - grid[i - 1];
        if dl > 0.0 {
            differential[i] = (cumulative[i] - cumulative[i - 1]) / dl;
        }
    }

    Ok(SpectralKappaResult {
        grid,
        differential,
        cumulative,
        cumulative_c: None,
    })
}

/// Compute Gaussian-smeared spectral thermal conductivity `κ(ω)`
/// (`W/(m·K·THz)`) and its trapezoidal cumulative integral `κ_cum(ω)`
/// (`W/(m·K)`).
///
/// If `freq_grid_thz` is empty, a 250-point uniform grid from `0` to
/// `ω_max + 4σ` is generated automatically.
#[allow(clippy::too_many_arguments)]
pub fn compute_spectral_kappa_frequency(
    mesh: &PhononMesh,
    velocities: &[Vec<Vec3>],
    volume_a3: f64,
    lifetimes_ps: &[Vec<f64>],
    temperature_k: f64,
    cutoff_thz: f64,
    freq_grid_thz: &[f64],
    smearing_thz: f64,
) -> Result<SpectralKappaResult> {
    if !(smearing_thz > 0.0) || !smearing_thz.is_finite() {
        return Err(FastAtomsError::phonon(
            "spectral: frequency smearing must be positive and finite",
        ));
    }

    let modes = collect_mode_contributions(
        mesh,
        velocities,
        volume_a3,
        lifetimes_ps,
        temperature_k,
        cutoff_thz,
    )?;

    let grid = if !freq_grid_thz.is_empty() {
        freq_grid_thz.to_vec()
    } else {
        let max_f = modes.iter().map(|m| m.0).fold(0.0f64, f64::max);
        let hi = (max_f + 4.0 * smearing_thz).max(smearing_thz * 4.0);
        let n = 250usize;
        (0..n).map(|i| hi * (i as f64 / (n - 1) as f64)).collect()
    };

    let inv_norm = 1.0 / ((2.0 * PI).sqrt() * smearing_thz);
    let inv_2s2 = 0.5 / (smearing_thz * smearing_thz);
    let mut differential = vec![0.0; grid.len()];
    for (gi, &w) in grid.iter().enumerate() {
        let mut acc = 0.0;
        for &(nu, _, dk) in &modes {
            let d = w - nu;
            acc += dk * (-d * d * inv_2s2).exp();
        }
        differential[gi] = acc * inv_norm;
    }

    let mut cumulative = vec![0.0; grid.len()];
    for i in 1..grid.len() {
        let dw = grid[i] - grid[i - 1];
        cumulative[i] = cumulative[i - 1] + 0.5 * (differential[i - 1] + differential[i]) * dw;
    }

    Ok(SpectralKappaResult {
        grid,
        differential,
        cumulative,
        cumulative_c: None,
    })
}

/// Unified entry point dispatching on [`CumulativeAxis`].
#[allow(clippy::too_many_arguments)]
pub fn compute_cumulative_kappa(
    mesh: &PhononMesh,
    velocities: &[Vec<Vec3>],
    volume_a3: f64,
    lifetimes_ps: &[Vec<f64>],
    temperature_k: f64,
    cutoff_thz: f64,
    axis: CumulativeAxis,
    grid: &[f64],
    smearing_thz: f64,
) -> Result<SpectralKappaResult> {
    match axis {
        CumulativeAxis::Mfp => compute_cumulative_kappa_mfp(
            mesh,
            velocities,
            volume_a3,
            lifetimes_ps,
            temperature_k,
            cutoff_thz,
            grid,
        ),
        CumulativeAxis::Frequency => compute_spectral_kappa_frequency(
            mesh,
            velocities,
            volume_a3,
            lifetimes_ps,
            temperature_k,
            cutoff_thz,
            grid,
            smearing_thz,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phonon::anharmonic::bte::compute_rta_from_rates;
    use approx::assert_abs_diff_eq;

    #[test]
    fn cumulative_mfp_is_monotonic_and_converges_to_rta_kappa() {
        let mesh = PhononMesh {
            mesh: [2, 1, 1],
            unit_cell_size: 1,
            qpoints: vec![Vec3::new(0.25, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0)],
            weights: vec![1, 1],
            frequencies: vec![vec![1.5, 3.0], vec![2.5, 4.0]],
            eigenvectors: None,
        };
        let velocities = vec![
            vec![Vec3::new(8.0, 0.0, 0.0), Vec3::new(4.0, 0.0, 0.0)],
            vec![Vec3::new(6.0, 0.0, 0.0), Vec3::new(2.0, 0.0, 0.0)],
        ];
        let rates = vec![vec![vec![0.05, 0.1], vec![0.08, 0.2]]];
        let rta =
            compute_rta_from_rates(&mesh, &velocities, 40.0, rates, &[300.0], 0.0).unwrap();

        let mfp = compute_cumulative_kappa_mfp(
            &mesh,
            &velocities,
            40.0,
            &rta.lifetimes_ps[0],
            300.0,
            0.0,
            &[],
        )
        .unwrap();

        // Strictly non-decreasing across the entire MFP grid.
        for i in 1..mfp.cumulative.len() {
            assert!(mfp.cumulative[i] + 1e-15 >= mfp.cumulative[i - 1]);
        }
        // Converges identically to isotropic RTA κ at Λ_max.
        assert_abs_diff_eq!(
            *mfp.cumulative.last().unwrap(),
            rta.kappa_avg[0],
            epsilon = 1e-12
        );
    }

    #[test]
    fn spectral_frequency_integral_matches_rta_kappa() {
        let mesh = PhononMesh {
            mesh: [1, 1, 1],
            unit_cell_size: 1,
            qpoints: vec![Vec3::new(0.25, 0.0, 0.0)],
            weights: vec![1],
            frequencies: vec![vec![2.0, 4.0]],
            eigenvectors: None,
        };
        let velocities = vec![vec![Vec3::new(10.0, 0.0, 0.0), Vec3::new(5.0, 0.0, 0.0)]];
        let rates = vec![vec![vec![0.1, 0.2]]];
        let rta =
            compute_rta_from_rates(&mesh, &velocities, 40.0, rates, &[300.0], 0.0).unwrap();

        let spec = compute_spectral_kappa_frequency(
            &mesh,
            &velocities,
            40.0,
            &rta.lifetimes_ps[0],
            300.0,
            0.0,
            &[],
            0.15,
        )
        .unwrap();

        assert!(spec.differential.iter().all(|&v| v >= 0.0));
        let rel = (*spec.cumulative.last().unwrap() - rta.kappa_avg[0]).abs() / rta.kappa_avg[0];
        assert!(rel < 1e-3, "spectral integral rel_err={}", rel);
    }
}
