//! Constant-relaxation-time electronic Boltzmann transport (`σ`, `S`, `κ_e`,
//! power factor `S²σ`, and thermoelectric figure of merit `ZT`).
//!
//! Uses exact SI Onsager transport integrals over a user-provided transport
//! distribution function (TDF) `Σ(E)` or discrete band energies/velocities:
//!
//! ```text
//! L^(n)(T, μ) = ∫ Σ(E) (E - μ)^n (-∂f/∂E) dE
//! σ = e² L^(0)
//! S = -(1 / (e T)) L^(1) / L^(0)
//! κ_e = (1 / T) [ L^(2) - (L^(1))² / L^(0) ]
//! ZT = S² σ T / (κ_e + κ_L)
//! ```

use crate::error::{FastAtomsError, Result};

const E_CHARGE: f64 = 1.602_176_634e-19; // C
const KB_EV_PER_K: f64 = 8.617_333_262_145e-5; // eV / K

/// Thermoelectric transport coefficients at a grid of chemical potentials `μ`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ElectronicTransportResult {
    pub temperature_k: f64,
    pub chemical_potentials_ev: Vec<f64>,
    /// Electrical conductivity `σ(μ)` in `S / m`.
    pub conductivity_s_m: Vec<f64>,
    /// Seebeck coefficient `S(μ)` in `V / K`.
    pub seebeck_v_k: Vec<f64>,
    /// Electronic thermal conductivity `κ_e(μ)` in `W / (m · K)`.
    pub kappa_e_w_m_k: Vec<f64>,
    /// Thermoelectric power factor `S²σ` in `W / (m · K²)`.
    pub power_factor_w_m_k2: Vec<f64>,
    /// Figure of merit `ZT = S²σ T / (κ_e + κ_L)` when `κ_L` is provided.
    pub zt: Option<Vec<f64>>,
}

/// Negative derivative of the Fermi–Dirac distribution `-∂f/∂E` in `1 / eV`.
#[inline]
pub fn neg_fermi_dirac_derivative(energy_ev: f64, mu_ev: f64, temperature_k: f64) -> f64 {
    let kbt = KB_EV_PER_K * temperature_k;
    if !(kbt > 0.0) {
        return 0.0;
    }
    let x = (energy_ev - mu_ev) / kbt;
    if x.abs() > 40.0 {
        return 0.0;
    }
    let ex = x.exp();
    let denom = ex + 1.0;
    ex / (kbt * denom * denom)
}

/// Compute thermoelectric coefficients `(σ, S, κ_e, S²σ, ZT)` from a discrete
/// transport distribution function `tdf_s_m` (in `S / m`, corresponding to
/// `e² Σ(E)`) evaluated on `energies_ev`.
///
/// The trapezoidal integral `∫ tdf(E) (-∂f/∂E) dE` gives `σ` directly in `S/m`.
/// With `E - μ` in `eV`, exact SI units for `S`, `κ_e`, and `ZT` follow
/// automatically (`e` cancels identically).
pub fn compute_electronic_transport(
    energies_ev: &[f64],
    tdf_s_m: &[f64],
    chemical_potentials_ev: &[f64],
    temperature_k: f64,
    kappa_lattice_w_m_k: Option<f64>,
) -> Result<ElectronicTransportResult> {
    let n = energies_ev.len();
    if n < 2 || tdf_s_m.len() != n {
        return Err(FastAtomsError::input(
            "electronic_transport: energies_ev and tdf_s_m must have equal length >= 2",
        ));
    }
    if !(temperature_k > 0.0) || !temperature_k.is_finite() {
        return Err(FastAtomsError::input(
            "electronic_transport: temperature_k must be positive and finite",
        ));
    }

    let mut conductivity_s_m = Vec::with_capacity(chemical_potentials_ev.len());
    let mut seebeck_v_k = Vec::with_capacity(chemical_potentials_ev.len());
    let mut kappa_e_w_m_k = Vec::with_capacity(chemical_potentials_ev.len());
    let mut power_factor_w_m_k2 = Vec::with_capacity(chemical_potentials_ev.len());
    let mut zt_vals = kappa_lattice_w_m_k.map(|_| Vec::with_capacity(chemical_potentials_ev.len()));

    for &mu in chemical_potentials_ev {
        let mut l0 = 0.0;
        let mut l1 = 0.0;
        let mut l2 = 0.0;

        for i in 0..(n - 1) {
            let e_a = energies_ev[i];
            let e_b = energies_ev[i + 1];
            let de = e_b - e_a;
            let da = e_a - mu;
            let db = e_b - mu;
            let wa = tdf_s_m[i] * neg_fermi_dirac_derivative(e_a, mu, temperature_k);
            let wb = tdf_s_m[i + 1] * neg_fermi_dirac_derivative(e_b, mu, temperature_k);

            l0 += 0.5 * (wa + wb) * de;
            l1 += 0.5 * (wa * da + wb * db) * de;
            l2 += 0.5 * (wa * da * da + wb * db * db) * de;
        }

        let sigma = l0;
        let seebeck = if l0.abs() > 1e-30 {
            -(l1 / l0) / temperature_k // (eV / e) / K = V / K
        } else {
            0.0
        };
        let kappa_e = if l0.abs() > 1e-30 {
            ((l2 - l1 * l1 / l0) / temperature_k).max(0.0) // (S/m) * V² / K = W/(m·K)
        } else {
            0.0
        };
        let pf = seebeck * seebeck * sigma;

        conductivity_s_m.push(sigma);
        seebeck_v_k.push(seebeck);
        kappa_e_w_m_k.push(kappa_e);
        power_factor_w_m_k2.push(pf);
        if let (Some(kl), Some(ref mut zv)) = (kappa_lattice_w_m_k, &mut zt_vals) {
            let denom = kappa_e + kl;
            zv.push(if denom > 0.0 {
                pf * temperature_k / denom
            } else {
                0.0
            });
        }
    }

    let _ = E_CHARGE; // documents SI normalization convention

    Ok(ElectronicTransportResult {
        temperature_k,
        chemical_potentials_ev: chemical_potentials_ev.to_vec(),
        conductivity_s_m,
        seebeck_v_k,
        kappa_e_w_m_k,
        power_factor_w_m_k2,
        zt: zt_vals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn constant_tdf_recovers_exact_wiedemann_franz_law() {
        // For a constant TDF Σ(E) = σ0, σ = σ0, S = 0, and κ_e / (σ T) = L_0 = π² k_B² / (3 e²).
        let n = 2001usize;
        let lo = -2.0;
        let hi = 2.0;
        let energies: Vec<f64> = (0..n)
            .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
            .collect();
        let sigma0 = 1.0e5;
        let tdf = vec![sigma0; n];
        let temp = 300.0;

        let res = compute_electronic_transport(&energies, &tdf, &[0.0], temp, Some(1.0)).unwrap();
        let lorenz_exact = (std::f64::consts::PI * std::f64::consts::PI / 3.0)
            * KB_EV_PER_K
            * KB_EV_PER_K; // W·Ω/K²

        assert_abs_diff_eq!(res.conductivity_s_m[0], sigma0, epsilon = 1.0);
        assert_abs_diff_eq!(res.seebeck_v_k[0], 0.0, epsilon = 1e-12);
        let lorenz_calc = res.kappa_e_w_m_k[0] / (res.conductivity_s_m[0] * temp);
        assert!((lorenz_calc - lorenz_exact).abs() / lorenz_exact < 1e-4);
        assert_abs_diff_eq!(res.zt.as_ref().unwrap()[0], 0.0, epsilon = 1e-12);
    }
}
