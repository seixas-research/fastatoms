//! Phonon mode irreducible representation (irrep) analysis and exact
//! group-theoretic IR & Raman activity classification.
//!
//! Uses the crystal little group `G_q = {g = (W, t) : W q ≡ q (mod G)}` to
//! compute the exact mode-space representation characters `χ_ν(g)` across each
//! degenerate multiplet, then applies Schur orthogonality against:
//! - Polar vector representation `Γ_vec` (`χ_vec(g) = Tr(R_g)`) → **IR activity**
//! - Symmetric rank-2 tensor `Γ_sym²` (`χ_sym²(g) = ½[(Tr R_g)² + Tr(R_g²)]`) → **Raman activity**
//! - Degeneracy, inversion parity (`g`/`u`), principal rotation & mirror characters → **Mulliken irrep label**

use std::f64::consts::TAU;

use num_complex::Complex64;

use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::phonon::phonons::Phonons;
use crate::symmetry::pointgroup::{classify_rotation, identify_point_group, RotationType};
use crate::symmetry::search::{find_symmetry, SymmetryOperation};

/// Group-theoretic classification for one degenerate phonon multiplet at `q`.
#[derive(Clone, Debug)]
pub struct ModeIrrep {
    /// Band indices belonging to this degenerate multiplet.
    pub band_indices: Vec<usize>,
    /// Mean frequency of the multiplet in THz.
    pub frequency_thz: f64,
    /// Frequency in cm⁻¹.
    pub frequency_cm1: f64,
    /// Degeneracy (dimension of the irrep).
    pub degeneracy: usize,
    /// Mulliken-style irreducible representation label (e.g. `T1u`, `T2g`, `A1g`, `Eg`).
    pub label: String,
    /// True if infrared-active (`⟨χ, χ_vec⟩ ≥ 1` at `q = Γ`).
    pub ir_active: bool,
    /// True if first-order Raman-active (`⟨χ, χ_sym²⟩ ≥ 1` at `q = Γ`).
    pub raman_active: bool,
    /// Complex characters `χ(g)` for every little-group operation `g`.
    pub characters: Vec<Complex64>,
}

/// Complete irrep analysis result at a single wavevector `q`.
#[derive(Clone, Debug)]
pub struct IrrepAnalysis {
    pub q_frac: Vec3,
    pub point_group: String,
    pub little_group_order: usize,
    pub modes: Vec<ModeIrrep>,
}

fn trace_mat3(m: &Mat3) -> f64 {
    m[(0, 0)] + m[(1, 1)] + m[(2, 2)]
}

fn vec3_dot_complex(a: [Complex64; 3], b: [Complex64; 3]) -> Complex64 {
    a[0].conj() * b[0] + a[1].conj() * b[1] + a[2].conj() * b[2]
}

fn apply_rot_complex(r: &Mat3, v: [Complex64; 3]) -> [Complex64; 3] {
    // Matches `v_row * R` (row-vector convention used throughout FastAtoms).
    // Wait: check coordinate transform! For fractional `f' = f * W + t`,
    // Cartesian displacement transforms as `u' = u * R_cart`, so:
    [
        v[0] * r[(0, 0)] + v[1] * r[(1, 0)] + v[2] * r[(2, 0)],
        v[0] * r[(0, 1)] + v[1] * r[(1, 1)] + v[2] * r[(2, 1)],
        v[0] * r[(0, 2)] + v[1] * r[(1, 2)] + v[2] * r[(2, 2)],
    ]
}

fn mulliken_label(
    degeneracy: usize,
    ops: &[SymmetryOperation],
    chars: &[Complex64],
    pg_symbol: &str,
) -> String {
    let base = match degeneracy {
        1 => {
            // Distinguish A vs B using principal proper rotation (highest order ≥ 2)
            let mut max_order = 1;
            let mut principal_chi = 1.0f64;
            for (op, ch) in ops.iter().zip(chars.iter()) {
                if let Ok(rt) = classify_rotation(&op.cartesian_rotation) {
                    let ord = match rt {
                        RotationType::Six => 6,
                        RotationType::Four => 4,
                        RotationType::Three => 3,
                        RotationType::Two => 2,
                        _ => 1,
                    };
                    if ord > max_order {
                        max_order = ord;
                        principal_chi = ch.re;
                    }
                }
            }
            if max_order >= 2 && principal_chi < -0.5 {
                "B"
            } else {
                "A"
            }
        }
        2 => "E",
        3 => "T",
        4 => "G",
        5 => "H",
        _ => "X",
    };

    // Inversion parity (g / u) if inversion exists in little group
    let mut parity = "";
    for (op, ch) in ops.iter().zip(chars.iter()) {
        if let Ok(RotationType::Inversion) = classify_rotation(&op.cartesian_rotation) {
            let ratio = ch.re / (degeneracy as f64);
            if ratio > 0.5 {
                parity = "g";
            } else if ratio < -0.5 {
                parity = "u";
            }
            break;
        }
    }

    // Subscript 1 / 2 for cubic T1/T2 or C2'/σ_v differentiation
    let mut sub = "";
    if degeneracy == 3 && (pg_symbol == "m-3m" || pg_symbol == "432" || pg_symbol == "-43m") {
        // In Oh / O / Td: C4 (or S4) has character +1 for T1g/T1u and -1 for T2g/T2u
        for (op, ch) in ops.iter().zip(chars.iter()) {
            if let Ok(rt) = classify_rotation(&op.cartesian_rotation) {
                if rt == RotationType::Four {
                    sub = if ch.re > 0.0 { "1" } else { "2" };
                    break;
                } else if rt == RotationType::BarFour && sub.is_empty() {
                    // For Td: T1 has χ(S4)=+1, T2 has χ(S4)=-1
                    sub = if ch.re > 0.0 { "1" } else { "2" };
                }
            }
        }
    } else if degeneracy == 1 && (base == "A" || base == "B") {
        // Check mirror or perpendicular C2 character for 1/2 subscript in higher point groups
        let has_mirror = ops
            .iter()
            .any(|o| matches!(classify_rotation(&o.cartesian_rotation), Ok(RotationType::Mirror)));
        if has_mirror && ops.len() >= 4 {
            let mut sum_m = 0.0;
            let mut cnt = 0;
            for (op, ch) in ops.iter().zip(chars.iter()) {
                if matches!(classify_rotation(&op.cartesian_rotation), Ok(RotationType::Mirror)) {
                    sum_m += ch.re;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let avg = sum_m / (cnt as f64);
                if avg > 0.5 {
                    sub = "1";
                } else if avg < -0.5 {
                    sub = "2";
                }
            }
        }
    }

    format!("{}{}{}", base, sub, parity)
}

/// Analyze phonon mode irreducible representations and IR / Raman activities at `q_frac`.
pub fn analyze_phonon_irreps(
    phonons: &Phonons,
    q_frac: Vec3,
    sym_tol: f64,
    deg_tol_thz: f64,
) -> Result<IrrepAnalysis> {
    let uc = phonons.unit_cell();
    let nat = uc.size();
    let ds = find_symmetry(uc, sym_tol)?;
    let solved = phonons.modes(&q_frac)?;
    let nb = solved.frequencies.len();
    let scaled_flat = uc.scaled_positions(false)?;
    let scaled: Vec<Vec3> = scaled_flat
        .chunks_exact(3)
        .map(|c| Vec3::new(c[0], c[1], c[2]))
        .collect();

    // Filter unit-cell symmetry operations to the little group G_q: W q ≡ q (mod Z³).
    // Remember FastAtoms row convention: f' = f * W + t => q' = W * q (column vector)
    // Wait: f' · q' = (f * W) · q' = f · (W * q'), so q' = W * q maps exp(i 2π q'·f) to exp(i 2π q·f').
    let mut little_ops = Vec::new();
    for op in &ds.operations {
        let wq = op.rotation * q_frac;
        let diff = wq - q_frac;
        let is_int = (diff.x - diff.x.round()).abs() < 1e-4
            && (diff.y - diff.y.round()).abs() < 1e-4
            && (diff.z - diff.z.round()).abs() < 1e-4;
        if is_int {
            little_ops.push(op.clone());
        }
    }
    if little_ops.is_empty() {
        return Err(FastAtomsError::phonon(
            "analyze_phonon_irreps: little group is empty",
        ));
    }

    let rots: Vec<Mat3> = little_ops.iter().map(|o| o.cartesian_rotation).collect();
    let pg = identify_point_group(&rots)
        .map(|g| g.symbol)
        .unwrap_or_else(|_| "1".to_string());
    let is_gamma = q_frac.norm() < 1e-6;

    // Group degenerate bands within deg_tol_thz.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut b = 0;
    while b < nb {
        let f0 = solved.frequencies[b];
        let mut grp = vec![b];
        let mut j = b + 1;
        while j < nb && (solved.frequencies[j] - f0).abs() <= deg_tol_thz {
            grp.push(j);
            j += 1;
        }
        groups.push(grp);
        b = j;
    }

    let order = little_ops.len() as f64;
    let mut modes = Vec::with_capacity(groups.len());

    for grp in groups {
        let deg = grp.len();
        let mean_thz = grp.iter().map(|&idx| solved.frequencies[idx]).sum::<f64>() / (deg as f64);
        let mut characters = Vec::with_capacity(little_ops.len());

        for op in &little_ops {
            let mut tr = Complex64::new(0.0, 0.0);
            for &band in &grp {
                for kappa in 0..nat {
                    let target = op.atom_map[kappa];
                    let mapped_frac = scaled[kappa] * op.rotation + op.translation;
                    let r_shift = mapped_frac - scaled[target];
                    let phase_ang = TAU * q_frac.dot(r_shift);
                    let phase = Complex64::new(phase_ang.cos(), phase_ang.sin());

                    let e_k = [
                        solved.eigenvectors[(3 * kappa, band)],
                        solved.eigenvectors[(3 * kappa + 1, band)],
                        solved.eigenvectors[(3 * kappa + 2, band)],
                    ];
                    let e_t = [
                        solved.eigenvectors[(3 * target, band)],
                        solved.eigenvectors[(3 * target + 1, band)],
                        solved.eigenvectors[(3 * target + 2, band)],
                    ];
                    let rot_ek = apply_rot_complex(&op.cartesian_rotation, e_k);
                    tr += vec3_dot_complex(e_t, rot_ek) * phase;
                }
            }
            characters.push(tr);
        }

        // Exact Schur orthogonality projections for IR & Raman at Γ:
        let mut n_ir = 0.0;
        let mut n_raman = 0.0;
        if is_gamma {
            for (op, ch) in little_ops.iter().zip(characters.iter()) {
                let r = op.cartesian_rotation;
                let tr_r = trace_mat3(&r);
                let tr_r2 = trace_mat3(&(r * r));
                let chi_vec = tr_r;
                let chi_raman = 0.5 * (tr_r * tr_r + tr_r2);
                n_ir += ch.re * chi_vec;
                n_raman += ch.re * chi_raman;
            }
            n_ir /= order;
            n_raman /= order;
        }

        let label = mulliken_label(deg, &little_ops, &characters, &pg);
        modes.push(ModeIrrep {
            band_indices: grp,
            frequency_thz: mean_thz,
            frequency_cm1: mean_thz * Phonons::K_THZ_TO_WAVENUMBER,
            degeneracy: deg,
            label,
            ir_active: is_gamma && n_ir > 0.5,
            raman_active: is_gamma && n_raman > 0.5,
            characters,
        });
    }

    Ok(IrrepAnalysis {
        q_frac,
        point_group: pg,
        little_group_order: little_ops.len(),
        modes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::bulk::diamond;
    use crate::core::vec3::Vec3;
    use crate::io::parameters::Value;
    use crate::phonon::force_constants::ForceConstants;

    #[test]
    fn diamond_gamma_phonons_have_t1u_acoustic_and_t2g_raman_optical() {
        // Primitive diamond cell (2 atoms, Oh point group).
        let uc = diamond("Si", 5.43, false).unwrap();
        let params = Value::Map(vec![(
            "supercell".to_string(),
            Value::List(vec![Value::Int(1), Value::Int(1), Value::Int(1)]),
        )]);
        let mut ph = Phonons::new(uc, params).unwrap();
        // Harmonic spring between atom 0 and atom 1:
        // Phi(0,0) = +k I, Phi(1,1) = +k I, Phi(0,1) = Phi(1,0) = -k I.
        let k = 15.0;
        let mut fc = ForceConstants::new(2, 2);
        *fc.block_mut(0, 0) = Mat3::diagonal(k, k, k);
        *fc.block_mut(1, 1) = Mat3::diagonal(k, k, k);
        *fc.block_mut(0, 1) = Mat3::diagonal(-k, -k, -k);
        *fc.block_mut(1, 0) = Mat3::diagonal(-k, -k, -k);
        ph.set_force_constants(fc).unwrap();

        let analysis = analyze_phonon_irreps(&ph, Vec3::default(), 1e-3, 1e-2).unwrap();
        assert_eq!(analysis.point_group, "m-3m");
        assert_eq!(analysis.modes.len(), 2);

        // Acoustic triplet: T1u (IR-active symmetry, Raman-inactive)
        assert_eq!(analysis.modes[0].degeneracy, 3);
        assert_eq!(analysis.modes[0].label, "T1u");
        assert!(analysis.modes[0].ir_active);
        assert!(!analysis.modes[0].raman_active);

        // Optical triplet: T2g (Raman-active, IR-inactive) — classic diamond Raman mode!
        assert_eq!(analysis.modes[1].degeneracy, 3);
        assert_eq!(analysis.modes[1].label, "T2g");
        assert!(!analysis.modes[1].ir_active);
        assert!(analysis.modes[1].raman_active);
    }

    #[test]
    fn rocksalt_optical_mode_is_ir_active_t1u_and_raman_inactive() {
        let uc = crate::build::bulk::rocksalt("Na", "Cl", 5.64, false).unwrap();
        let params = Value::Map(vec![(
            "supercell".to_string(),
            Value::List(vec![Value::Int(1), Value::Int(1), Value::Int(1)]),
        )]);
        let mut ph = Phonons::new(uc, params).unwrap();
        let k = 8.0;
        let mut fc = ForceConstants::new(2, 2);
        *fc.block_mut(0, 0) = Mat3::diagonal(k, k, k);
        *fc.block_mut(1, 1) = Mat3::diagonal(k, k, k);
        *fc.block_mut(0, 1) = Mat3::diagonal(-k, -k, -k);
        *fc.block_mut(1, 0) = Mat3::diagonal(-k, -k, -k);
        ph.set_force_constants(fc).unwrap();

        let analysis = analyze_phonon_irreps(&ph, Vec3::default(), 1e-3, 1e-2).unwrap();
        // In rocksalt (NaCl), both acoustic and optical modes are T1u (IR active, Raman forbidden).
        assert_eq!(analysis.modes.len(), 2);
        assert_eq!(analysis.modes[1].label, "T1u");
        assert!(analysis.modes[1].ir_active);
        assert!(!analysis.modes[1].raman_active);
    }
}
