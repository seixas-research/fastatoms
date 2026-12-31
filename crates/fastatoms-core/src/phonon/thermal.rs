//! Harmonic phonon thermal properties via Bose-Einstein statistics.
//!
//! Units match Phonopy conventions:
//! - Free energy `F(T)` and ZPE in `kJ/mol`
//! - Entropy `S(T)` and heat capacity `C_v(T)` in `J/(mol·K)`

use crate::error::{FastAtomsError, Result};
use crate::phonon::phonons::PhononMesh;

/// Planck constant times `1 THz` in eV (`h * 1e12 Hz / e`).
const H_THZ_TO_EV: f64 = 4.135667696e-3;
/// Boltzmann constant in eV/K.
const KB_EV_PER_K: f64 = 8.617333262145e-5;
/// Molar gas constant `R` in J/(mol·K).
const R_J_MOL_K: f64 = 8.31446261815324;
/// Conversion from eV/cell to kJ/mol.
const EV_TO_KJ_MOL: f64 = 96.48533212331002;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThermalProperties {
    pub temperatures_k: Vec<f64>,
    pub free_energy_kj_mol: Vec<f64>,
    pub entropy_j_mol_k: Vec<f64>,
    pub heat_capacity_j_mol_k: Vec<f64>,
    pub zero_point_energy_kj_mol: f64,
}

/// Compute harmonic thermal properties `F(T)`, `S(T)`, `C_v(T)`, and ZPE from
/// a [`PhononMesh`]. Modes with `freq <= cutoff_thz` (e.g., imaginary or zero
/// acoustic modes at `Γ`) are excluded.
pub fn compute_thermal_properties(
    mesh: &PhononMesh,
    temperatures_k: &[f64],
    cutoff_thz: f64,
) -> Result<ThermalProperties> {
    if mesh.qpoints.is_empty() {
        return Err(FastAtomsError::phonon(
            "thermal: mesh contains no q-points",
        ));
    }
    let total_weight: f64 = mesh.weights.iter().map(|&w| w as f64).sum();
    if !(total_weight > 0.0) {
        return Err(FastAtomsError::phonon(
            "thermal: total mesh weight must be positive",
        ));
    }
    let inv_w = 1.0 / total_weight;

    // Zero-point energy is temperature independent.
    let mut zpe_ev = 0.0;
    for (qi, freqs) in mesh.frequencies.iter().enumerate() {
        let wq = mesh.weights[qi] as f64 * inv_w;
        for &nu in freqs {
            if nu > cutoff_thz {
                zpe_ev += wq * 0.5 * nu * H_THZ_TO_EV;
            }
        }
    }
    let zero_point_energy_kj_mol = zpe_ev * EV_TO_KJ_MOL;

    let mut free_energy_kj_mol = Vec::with_capacity(temperatures_k.len());
    let mut entropy_j_mol_k = Vec::with_capacity(temperatures_k.len());
    let mut heat_capacity_j_mol_k = Vec::with_capacity(temperatures_k.len());

    for &t in temperatures_k {
        if t < 0.0 || !t.is_finite() {
            return Err(FastAtomsError::phonon(format!(
                "thermal: temperature must be non-negative and finite, got {}",
                t
            )));
        }
        if t == 0.0 {
            free_energy_kj_mol.push(zero_point_energy_kj_mol);
            entropy_j_mol_k.push(0.0);
            heat_capacity_j_mol_k.push(0.0);
            continue;
        }

        let kbt_ev = KB_EV_PER_K * t;
        let mut f_ev = 0.0;
        let mut s_dimless = 0.0;
        let mut cv_dimless = 0.0;

        for (qi, freqs) in mesh.frequencies.iter().enumerate() {
            let wq = mesh.weights[qi] as f64 * inv_w;
            for &nu in freqs {
                if nu <= cutoff_thz {
                    continue;
                }
                let hw = nu * H_THZ_TO_EV;
                let x = hw / kbt_ev;
                if x > 40.0 {
                    // Exponentially suppressed occupation; avoid overflow.
                    f_ev += wq * 0.5 * hw;
                    continue;
                }
                let exp_mx = (-x).exp();
                let one_minus = (1.0 - exp_mx).max(1e-300);
                let ln_term = one_minus.ln();
                let exp_x = x.exp();
                let denom = (exp_x - 1.0).max(1e-300);
                let n_be = 1.0 / denom;

                f_ev += wq * (0.5 * hw + kbt_ev * ln_term);
                s_dimless += wq * (x * n_be - ln_term);
                cv_dimless += wq * (x * x * exp_x) / (denom * denom);
            }
        }

        free_energy_kj_mol.push(f_ev * EV_TO_KJ_MOL);
        entropy_j_mol_k.push(s_dimless * R_J_MOL_K);
        heat_capacity_j_mol_k.push(cv_dimless * R_J_MOL_K);
    }

    Ok(ThermalProperties {
        temperatures_k: temperatures_k.to_vec(),
        free_energy_kj_mol,
        entropy_j_mol_k,
        heat_capacity_j_mol_k,
        zero_point_energy_kj_mol,
    })
}

/// Anisotropic Atomic Displacement Parameters (ADPs / Debye–Waller thermal
/// ellipsoids `U_{αβ}(κ, T)` in `Å²`) computed from phonon eigenvectors on a
/// Brillouin-zone mesh.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThermalDisplacements {
    pub temperatures_k: Vec<f64>,
    /// Symmetric Cartesian 3×3 `U` tensor (in `Å²`), indexed `[t][atom]`.
    pub u_cart: Vec<Vec<crate::core::vec3::Mat3>>,
    /// Isotropic equivalent displacement `U_iso = (1/3) Tr(U)` (in `Å²`), `[t][atom]`.
    pub u_iso: Vec<Vec<f64>>,
}

/// Compute anisotropic thermal displacement tensors (ADPs) in `Å²`:
/// `U_{αβ}(κ, T) = (ħ / (2 N_q m_κ)) Σ_{qν} [(1 + 2 n_B(ω, T)) / ω] Re[e_{κα} e_{κβ}^*]`.
pub fn compute_thermal_displacements(
    mesh: &PhononMesh,
    masses_amu: &[f64],
    temperatures_k: &[f64],
    cutoff_thz: f64,
) -> Result<ThermalDisplacements> {
    let eigs = mesh.eigenvectors.as_ref().ok_or_else(|| {
        FastAtomsError::phonon(
            "thermal_displacements: PhononMesh must be computed with eigenvectors=true",
        )
    })?;
    let nat = mesh.unit_cell_size;
    if masses_amu.len() != nat || nat == 0 {
        return Err(FastAtomsError::phonon(
            "thermal_displacements: masses_amu length must equal unit_cell_size",
        ));
    }
    let total_weight: f64 = mesh.weights.iter().map(|&w| w as f64).sum();
    if !(total_weight > 0.0) {
        return Err(FastAtomsError::phonon(
            "thermal_displacements: total mesh weight must be positive",
        ));
    }
    // Prefactor ħ / (2 * m_amu * (2π * 1e12 Hz)) converted from m² to Å² (× 1e20):
    // ħ = 1.054571817e-34 J·s, amu = 1.6605390666e-27 kg
    const HBAR_SI: f64 = 1.054_571_817e-34;
    const AMU_KG: f64 = 1.660_539_066_60e-27;
    const TWO_PI_THZ: f64 = 2.0 * std::f64::consts::PI * 1e12;
    let unit_pref_a2 = (HBAR_SI / (2.0 * AMU_KG * TWO_PI_THZ)) * 1e20;
    let inv_w = 1.0 / total_weight;

    let mut u_cart = Vec::with_capacity(temperatures_k.len());
    let mut u_iso = Vec::with_capacity(temperatures_k.len());

    for &t in temperatures_k {
        if t < 0.0 || !t.is_finite() {
            return Err(FastAtomsError::phonon(
                "thermal_displacements: temperatures must be non-negative and finite",
            ));
        }
        let mut mats = vec![crate::core::vec3::Mat3::default(); nat];
        for (qi, freqs) in mesh.frequencies.iter().enumerate() {
            let wq = mesh.weights[qi] as f64 * inv_w;
            let eig = &eigs[qi];
            for (b, &nu) in freqs.iter().enumerate() {
                if nu <= cutoff_thz {
                    continue;
                }
                let occ_factor = if t == 0.0 {
                    1.0
                } else {
                    let x = (nu * H_THZ_TO_EV) / (KB_EV_PER_K * t);
                    if x > 50.0 {
                        1.0
                    } else {
                        1.0 + 2.0 / (x.exp() - 1.0).max(1e-300)
                    }
                };
                let scale = wq * unit_pref_a2 * occ_factor / nu;
                for kappa in 0..nat {
                    let m_inv = scale / masses_amu[kappa].max(1e-12);
                    for a in 0..3 {
                        let ea = eig[(3 * kappa + a, b)];
                        for c in 0..3 {
                            let ec = eig[(3 * kappa + c, b)];
                            mats[kappa][(a, c)] += m_inv * (ea * ec.conj()).re;
                        }
                    }
                }
            }
        }
        let iso: Vec<f64> = mats
            .iter()
            .map(|m| (m[(0, 0)] + m[(1, 1)] + m[(2, 2)]) / 3.0)
            .collect();
        u_cart.push(mats);
        u_iso.push(iso);
    }

    Ok(ThermalDisplacements {
        temperatures_k: temperatures_k.to_vec(),
        u_cart,
        u_iso,
    })
}

/// Format CIF `_atom_site_aniso_U_*` loop block (Cartesian orthogonalized `U_ij`
/// in `Å²`) ready for embedding in CIF files for VESTA / Mercury ORTEP rendering.
pub fn format_cif_aniso_u(
    atoms: &crate::core::atoms::Atoms,
    u_tensors: &[crate::core::vec3::Mat3],
) -> Result<String> {
    if atoms.size() != u_tensors.len() {
        return Err(FastAtomsError::phonon(
            "format_cif_aniso_u: u_tensors length must match atoms count",
        ));
    }
    let mut out = String::from(
        "loop_\n_atom_site_aniso_label\n_atom_site_aniso_U_11\n_atom_site_aniso_U_22\n_atom_site_aniso_U_33\n_atom_site_aniso_U_12\n_atom_site_aniso_U_13\n_atom_site_aniso_U_23\n",
    );
    for (i, u) in u_tensors.iter().enumerate() {
        let sym = atoms.symbol(i)?;
        out.push_str(&format!(
            "{}{} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n",
            sym,
            i + 1,
            u[(0, 0)],
            u[(1, 1)],
            u[(2, 2)],
            u[(0, 1)],
            u[(0, 2)],
            u[(1, 2)]
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::vec3::Vec3;
    use approx::assert_abs_diff_eq;

    #[test]
    fn thermal_properties_match_zero_t_and_dulong_petit() {
        let mesh = PhononMesh {
            mesh: [1, 1, 1],
            unit_cell_size: 1,
            qpoints: vec![Vec3::default()],
            weights: vec![1],
            frequencies: vec![vec![2.0, 4.0, 6.0]],
            eigenvectors: None,
        };
        let props = compute_thermal_properties(&mesh, &[0.0, 300.0, 50_000.0], 0.0).unwrap();

        // T = 0 K limits.
        assert_abs_diff_eq!(
            props.free_energy_kj_mol[0],
            props.zero_point_energy_kj_mol,
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(props.entropy_j_mol_k[0], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(props.heat_capacity_j_mol_k[0], 0.0, epsilon = 1e-12);

        // Entropy strictly positive and free energy decreases with T.
        assert!(props.entropy_j_mol_k[1] > 0.0);
        assert!(props.free_energy_kj_mol[1] < props.free_energy_kj_mol[0]);

        // High-T Dulong-Petit limit: C_v -> 3 * N * R.
        assert_abs_diff_eq!(
            props.heat_capacity_j_mol_k[2],
            3.0 * R_J_MOL_K,
            epsilon = 1e-2
        );
    }
}
