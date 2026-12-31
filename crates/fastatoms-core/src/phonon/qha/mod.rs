//! Quasi-Harmonic Approximation (QHA) and thermomechanical properties.

pub mod eos;

pub use eos::*;

use crate::error::{FastAtomsError, Result};
use crate::phonon::thermal::ThermalProperties;

/// Conversion from `kJ/mol` to `eV/cell`.
const KJ_MOL_TO_EV: f64 = 1.0 / 96.485_332_123_310_02;
/// Conversion from `eV/Å³` to `J/(mol·Å³)` (`N_A * e`).
const EV_TO_J_MOL: f64 = 96_485.332_123_310_02;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct QhaResult {
    pub temperatures_k: Vec<f64>,
    pub equilibrium_volumes: Vec<f64>,
    pub gibbs_free_energy_ev: Vec<f64>,
    pub thermal_expansion_vol: Vec<f64>,
    pub thermal_expansion_lin: Vec<f64>,
    pub bulk_modulus_t_gpa: Vec<f64>,
    pub bulk_modulus_s_gpa: Vec<f64>,
    pub heat_capacity_v_j_mol_k: Vec<f64>,
    pub heat_capacity_p_j_mol_k: Vec<f64>,
    pub gruneisen_macro: Vec<f64>,
}

/// Compute QHA thermomechanical properties by fitting `G(V, T, P) = E_el(V) + F_vib(V, T) + P·V`
/// at every temperature in `vib_properties[0].temperatures_k`.
pub fn compute_qha(
    volumes: &[f64],
    electronic_energies_ev: &[f64],
    vib_properties: &[ThermalProperties],
    pressure_gpa: f64,
    model: EosModel,
) -> Result<QhaResult> {
    let nvol = volumes.len();
    if nvol < 4 {
        return Err(FastAtomsError::phonon(
            "qha: at least 4 volumes are required for EOS fitting",
        ));
    }
    if electronic_energies_ev.len() != nvol || vib_properties.len() != nvol {
        return Err(FastAtomsError::phonon(
            "qha: volumes, electronic_energies_ev, and vib_properties must have matching length",
        ));
    }
    let nt = vib_properties[0].temperatures_k.len();
    if nt == 0 {
        return Err(FastAtomsError::phonon("qha: temperature grid is empty"));
    }
    for vp in vib_properties {
        if vp.temperatures_k.len() != nt {
            return Err(FastAtomsError::phonon(
                "qha: all ThermalProperties entries must share the same temperature grid",
            ));
        }
    }

    let p_ev_a3 = pressure_gpa / EV_A3_TO_GPA;
    let temperatures_k = vib_properties[0].temperatures_k.clone();
    let mut equilibrium_volumes = Vec::with_capacity(nt);
    let mut gibbs_free_energy_ev = Vec::with_capacity(nt);
    let mut bulk_modulus_t_gpa = Vec::with_capacity(nt);
    let mut heat_capacity_v_j_mol_k = Vec::with_capacity(nt);

    let mut free_at_t = vec![0.0; nvol];
    for ti in 0..nt {
        for vi in 0..nvol {
            let f_vib_ev = vib_properties[vi].free_energy_kj_mol[ti] * KJ_MOL_TO_EV;
            free_at_t[vi] = electronic_energies_ev[vi] + f_vib_ev + p_ev_a3 * volumes[vi];
        }
        let fit = fit_eos(volumes, &free_at_t, model)?;
        equilibrium_volumes.push(fit.v0);
        gibbs_free_energy_ev.push(fit.e0);
        bulk_modulus_t_gpa.push(fit.b0_gpa());

        // Interpolate C_v at equilibrium volume V_0(T) via linear interpolation.
        let cv_vals: Vec<f64> = vib_properties
            .iter()
            .map(|vp| vp.heat_capacity_j_mol_k[ti])
            .collect();
        let cv_interp = interpolate_linear(volumes, &cv_vals, fit.v0);
        heat_capacity_v_j_mol_k.push(cv_interp);
    }

    // Volumetric thermal expansion α_V(T) = (1/V) dV/dT using finite differences.
    let mut thermal_expansion_vol = vec![0.0; nt];
    if nt >= 2 {
        for ti in 0..nt {
            let dvdt = if ti == 0 {
                (equilibrium_volumes[1] - equilibrium_volumes[0])
                    / (temperatures_k[1] - temperatures_k[0])
            } else if ti + 1 == nt {
                (equilibrium_volumes[nt - 1] - equilibrium_volumes[nt - 2])
                    / (temperatures_k[nt - 1] - temperatures_k[nt - 2])
            } else {
                (equilibrium_volumes[ti + 1] - equilibrium_volumes[ti - 1])
                    / (temperatures_k[ti + 1] - temperatures_k[ti - 1])
            };
            thermal_expansion_vol[ti] = dvdt / equilibrium_volumes[ti];
        }
    }
    let thermal_expansion_lin: Vec<f64> =
        thermal_expansion_vol.iter().map(|&a| a / 3.0).collect();

    let mut heat_capacity_p_j_mol_k = Vec::with_capacity(nt);
    let mut bulk_modulus_s_gpa = Vec::with_capacity(nt);
    let mut gruneisen_macro = Vec::with_capacity(nt);

    for ti in 0..nt {
        let t = temperatures_k[ti];
        let v0 = equilibrium_volumes[ti];
        let bt_ev_a3 = bulk_modulus_t_gpa[ti] / EV_A3_TO_GPA;
        let alpha = thermal_expansion_vol[ti];
        let cv = heat_capacity_v_j_mol_k[ti];

        // C_p - C_v = V_0 * T * B_T * alpha_V^2 (converted to J/(mol·K)).
        let cp_diff = v0 * t * bt_ev_a3 * alpha * alpha * EV_TO_J_MOL;
        let cp = cv + cp_diff;
        let bs = if cv > 1e-12 {
            bulk_modulus_t_gpa[ti] * (cp / cv)
        } else {
            bulk_modulus_t_gpa[ti]
        };
        let gamma = if cv > 1e-12 {
            (alpha * bt_ev_a3 * v0 * EV_TO_J_MOL) / cv
        } else {
            0.0
        };
        heat_capacity_p_j_mol_k.push(cp);
        bulk_modulus_s_gpa.push(bs);
        gruneisen_macro.push(gamma);
    }

    Ok(QhaResult {
        temperatures_k,
        equilibrium_volumes,
        gibbs_free_energy_ev,
        thermal_expansion_vol,
        thermal_expansion_lin,
        bulk_modulus_t_gpa,
        bulk_modulus_s_gpa,
        heat_capacity_v_j_mol_k,
        heat_capacity_p_j_mol_k,
        gruneisen_macro,
    })
}

/// Compute mode Grüneisen parameters `γ_{qν} = -(V/ω) ∂ω/∂V` via central
/// finite differences across three volumes `v_minus < v_zero < v_plus`.
pub fn compute_mode_gruneisen(
    freqs_minus: &[f64],
    freqs_zero: &[f64],
    freqs_plus: &[f64],
    v_minus: f64,
    v_zero: f64,
    v_plus: f64,
) -> Result<Vec<f64>> {
    if freqs_minus.len() != freqs_zero.len() || freqs_plus.len() != freqs_zero.len() {
        return Err(FastAtomsError::phonon(
            "gruneisen: frequency arrays must have equal length",
        ));
    }
    let dv = v_plus - v_minus;
    if !(dv > 0.0) || !(v_zero > 0.0) {
        return Err(FastAtomsError::phonon(
            "gruneisen: invalid volumes (require v_plus > v_minus and v_zero > 0)",
        ));
    }
    Ok(freqs_zero
        .iter()
        .enumerate()
        .map(|(i, &w0)| {
            if w0.abs() < 1e-6 {
                0.0
            } else {
                -(v_zero / w0) * (freqs_plus[i] - freqs_minus[i]) / dv
            }
        })
        .collect())
}

/// Eigenvector-tracked mode Grüneisen parameters `γ_{qν} = -(V/ω) ∂ω/∂V` that
/// match modes across `v_minus < v_zero < v_plus` by maximizing squared
/// eigenvector overlap `|<e_zero(ν) | e_±(ν')>|²`, preventing spurious spikes
/// at phonon band crossings.
///
/// Each eigenvector matrix is a flat column-major `nb × nb` slice of
/// `num_complex::Complex64` (matching `PhononMesh::eigenvectors[qi]`).
pub fn compute_mode_gruneisen_tracked(
    freqs_minus: &[f64],
    eigs_minus: &[num_complex::Complex64],
    freqs_zero: &[f64],
    eigs_zero: &[num_complex::Complex64],
    freqs_plus: &[f64],
    eigs_plus: &[num_complex::Complex64],
    v_minus: f64,
    v_zero: f64,
    v_plus: f64,
) -> Result<Vec<f64>> {
    let nb = freqs_zero.len();
    if freqs_minus.len() != nb
        || freqs_plus.len() != nb
        || eigs_minus.len() != nb * nb
        || eigs_zero.len() != nb * nb
        || eigs_plus.len() != nb * nb
    {
        return Err(FastAtomsError::phonon(
            "gruneisen_tracked: mismatched frequency or eigenvector dimensions",
        ));
    }
    let dv = v_plus - v_minus;
    if !(dv > 0.0) || !(v_zero > 0.0) {
        return Err(FastAtomsError::phonon(
            "gruneisen_tracked: invalid volumes",
        ));
    }

    let match_modes = |e_ref: &[num_complex::Complex64], e_other: &[num_complex::Complex64]| -> Vec<usize> {
        let mut pairs: Vec<(f64, usize, usize)> = Vec::with_capacity(nb * nb);
        for a in 0..nb {
            for b in 0..nb {
                let mut dot = num_complex::Complex64::new(0.0, 0.0);
                for r in 0..nb {
                    dot += e_ref[a * nb + r].conj() * e_other[b * nb + r];
                }
                pairs.push((dot.norm_sqr(), a, b));
            }
        }
        pairs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut mapping = vec![usize::MAX; nb];
        let mut used_b = vec![false; nb];
        for &(_ov, a, b) in &pairs {
            if mapping[a] == usize::MAX && !used_b[b] {
                mapping[a] = b;
                used_b[b] = true;
            }
        }
        for a in 0..nb {
            if mapping[a] == usize::MAX {
                mapping[a] = a;
            }
        }
        mapping
    };

    let map_minus = match_modes(eigs_zero, eigs_minus);
    let map_plus = match_modes(eigs_zero, eigs_plus);
    Ok((0..nb)
        .map(|i| {
            let w0 = freqs_zero[i];
            if w0.abs() < 1e-6 {
                0.0
            } else {
                -(v_zero / w0) * (freqs_plus[map_plus[i]] - freqs_minus[map_minus[i]]) / dv
            }
        })
        .collect())
}

fn interpolate_linear(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let mut pairs: Vec<(f64, f64)> = xs.iter().copied().zip(ys.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if x <= pairs[0].0 {
        return pairs[0].1;
    }
    if x >= pairs[pairs.len() - 1].0 {
        return pairs[pairs.len() - 1].1;
    }
    for i in 1..pairs.len() {
        if x <= pairs[i].0 {
            let t = (x - pairs[i - 1].0) / (pairs[i].0 - pairs[i - 1].0);
            return pairs[i - 1].1 + t * (pairs[i].1 - pairs[i - 1].1);
        }
    }
    pairs[pairs.len() - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::vec3::Vec3;
    use crate::phonon::phonons::PhononMesh;
    use crate::phonon::thermal::compute_thermal_properties;
    use approx::assert_abs_diff_eq;

    #[test]
    fn qha_recovers_thermal_expansion_and_thermodynamic_inequalities() {
        let v0 = 40.0;
        let truth = EosParams {
            model: EosModel::BirchMurnaghan3,
            e0: -10.0,
            v0,
            b0: 0.5,
            b0_prime: 4.0,
        };
        let volumes: Vec<f64> = (0..7).map(|i| 37.0 + i as f64 * 1.0).collect();
        let e_el: Vec<f64> = volumes.iter().map(|&v| truth.energy(v)).collect();
        let temps = vec![0.0, 100.0, 200.0, 300.0, 400.0];

        // Volume-dependent Einstein frequencies with positive Grüneisen γ = 1.8.
        let gamma_ref = 1.8;
        let vib: Vec<ThermalProperties> = volumes
            .iter()
            .map(|&v| {
                let w = 5.0 * (v / v0).powf(-gamma_ref);
                let mesh = PhononMesh {
                    mesh: [1, 1, 1],
                    unit_cell_size: 1,
                    qpoints: vec![Vec3::default()],
                    weights: vec![1],
                    frequencies: vec![vec![w, w, w]],
                    eigenvectors: None,
                };
                compute_thermal_properties(&mesh, &temps, 0.0).unwrap()
            })
            .collect();

        let qha = compute_qha(&volumes, &e_el, &vib, 0.0, EosModel::BirchMurnaghan3).unwrap();
        assert!(qha.equilibrium_volumes[4] > qha.equilibrium_volumes[0]);
        assert!(qha.thermal_expansion_vol[3] > 0.0);
        assert!(qha.heat_capacity_p_j_mol_k[3] > qha.heat_capacity_v_j_mol_k[3]);
        assert!(qha.bulk_modulus_s_gpa[3] > qha.bulk_modulus_t_gpa[3]);
        assert_abs_diff_eq!(qha.gruneisen_macro[3], gamma_ref, epsilon = 0.25);

        // Mode Grüneisen finite difference check.
        let dv = 0.1;
        let f_m = [5.0 * ((v0 - dv) / v0).powf(-gamma_ref)];
        let f_0 = [5.0];
        let f_p = [5.0 * ((v0 + dv) / v0).powf(-gamma_ref)];
        let gm = compute_mode_gruneisen(&f_m, &f_0, &f_p, v0 - dv, v0, v0 + dv).unwrap();
        assert_abs_diff_eq!(gm[0], gamma_ref, epsilon = 1e-4);
    }
}
