//! Shared irreducible Brillouin zone (IBZ) k/q-point mesh generator for both
//! `electronic` and `phonon` workflows, using isometric reciprocal rotations
//! `q' = W * q` and optional time-reversal symmetry (`q ~ -q`).

use std::collections::BTreeMap;

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::symmetry::search::find_symmetry;

/// Symmetry-reduced reciprocal-space mesh with exact integer multiplicity weights.
#[derive(Clone, Debug, PartialEq)]
pub struct IbzMesh {
    pub grid: [usize; 3],
    pub shift: [f64; 3],
    pub kpoints: Vec<Vec3>,
    pub weights: Vec<usize>,
    pub full_to_ibz: Vec<usize>,
    pub time_reversal: bool,
}

impl IbzMesh {
    pub fn total_weight(&self) -> usize {
        self.weights.iter().sum()
    }
}

/// Generate a symmetry-reduced IBZ mesh for `atoms` on an `n1 × n2 × n3` grid
/// with fractional Monkhorst-Pack `shift` (e.g. `[0.0, 0.0, 0.0]` for Γ-centered
/// or `[0.5, 0.5, 0.5]` for shifted).
///
/// Set `time_reversal = false` for magnetic crystals without $\mathcal{T}$ symmetry.
pub fn generate_ibz_mesh(
    atoms: &Atoms,
    grid: [usize; 3],
    shift: [f64; 3],
    tolerance: f64,
    time_reversal: bool,
) -> Result<IbzMesh> {
    let [n1, n2, n3] = grid;
    if n1 == 0 || n2 == 0 || n3 == 0 {
        return Err(FastAtomsError::symmetry(
            "ibz_mesh: grid dimensions must all be >= 1",
        ));
    }
    let ops = find_symmetry(atoms, tolerance)
        .map(|ds| ds.operations)
        .unwrap_or_default();

    let fold_checked = |q: Vec3| -> Option<[i64; 3]> {
        let wrap = |x: f64, s: f64, n: usize| -> Option<i64> {
            let scaled = x * (n as f64) - s;
            let rounded = scaled.round();
            if (scaled - rounded).abs() > 1e-5 {
                return None;
            }
            let m = n as i64;
            Some(((rounded as i64 % m) + m) % m)
        };
        Some([
            wrap(q.x, shift[0], n1)?,
            wrap(q.y, shift[1], n2)?,
            wrap(q.z, shift[2], n3)?,
        ])
    };

    // Keep only point-group rotations W that preserve the shifted grid under `q' = W * q`.
    let test_pts = [
        Vec3::new(shift[0] / n1 as f64, shift[1] / n2 as f64, shift[2] / n3 as f64),
        Vec3::new((1.0 + shift[0]) / n1 as f64, shift[1] / n2 as f64, shift[2] / n3 as f64),
        Vec3::new(shift[0] / n1 as f64, (1.0 + shift[1]) / n2 as f64, shift[2] / n3 as f64),
        Vec3::new(shift[0] / n1 as f64, shift[1] / n2 as f64, (1.0 + shift[2]) / n3 as f64),
    ];
    let valid_rots: Vec<Mat3> = ops
        .iter()
        .map(|op| op.rotation)
        .filter(|rot| test_pts.iter().all(|&p| fold_checked(*rot * p).is_some()))
        .collect();

    let signs: &[f64] = if time_reversal { &[1.0, -1.0] } else { &[1.0] };
    let nq = n1 * n2 * n3;
    let mut rep_to_ibz: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut kpoints = Vec::new();
    let mut weights = Vec::new();
    let mut full_to_ibz = vec![0usize; nq];

    for i in 0..n1 {
        for j in 0..n2 {
            for k in 0..n3 {
                let q = Vec3::new(
                    (i as f64 + shift[0]) / n1 as f64,
                    (j as f64 + shift[1]) / n2 as f64,
                    (k as f64 + shift[2]) / n3 as f64,
                );
                let mut rep = [i as i64, j as i64, k as i64];
                for &sign in signs {
                    let qs = q * sign;
                    if let Some(key_s) = fold_checked(qs) {
                        if key_s < rep {
                            rep = key_s;
                        }
                    }
                    for rot in &valid_rots {
                        if let Some(key) = fold_checked(*rot * qs) {
                            if key < rep {
                                rep = key;
                            }
                        }
                    }
                }
                let ibz_idx = if let Some(&existing) = rep_to_ibz.get(&rep) {
                    weights[existing] += 1;
                    existing
                } else {
                    let idx = kpoints.len();
                    rep_to_ibz.insert(rep, idx);
                    kpoints.push(Vec3::new(
                        (rep[0] as f64 + shift[0]) / n1 as f64,
                        (rep[1] as f64 + shift[1]) / n2 as f64,
                        (rep[2] as f64 + shift[2]) / n3 as f64,
                    ));
                    weights.push(1);
                    idx
                };
                full_to_ibz[(i * n2 + j) * n3 + k] = ibz_idx;
            }
        }
    }

    Ok(IbzMesh {
        grid,
        shift,
        kpoints,
        weights,
        full_to_ibz,
        time_reversal,
    })
}

/// Generate a magnetic irreducible Brillouin zone (MIBZ) k/q-point mesh using
/// the crystal's relativistic [`crate::symmetry::magnetic::MagneticSpaceGroup`].
///
/// Each magnetic operation `{R | t | θ}` transforms reciprocal wavevectors as
/// `q' = θ * (W * q)` (`θ = +1` for unitary operations, `θ = -1` for anti-unitary
/// primed operations). Consequently, `q ~ -q` is ONLY applied when an anti-unitary
/// operation or spatial inversion is actually present in the magnetic space group,
/// faithfully preserving non-reciprocal dispersions (`ω(q) != ω(-q)`) in chiral
/// or non-centrosymmetric magnets.
pub fn generate_magnetic_ibz_mesh(
    atoms: &Atoms,
    grid: [usize; 3],
    shift: [f64; 3],
    symprec: f64,
    mag_tol: f64,
    collinear_spin_only: bool,
) -> Result<IbzMesh> {
    let [n1, n2, n3] = grid;
    if n1 == 0 || n2 == 0 || n3 == 0 {
        return Err(FastAtomsError::symmetry(
            "magnetic_ibz_mesh: grid dimensions must all be >= 1",
        ));
    }
    let msg = crate::symmetry::magnetic::find_magnetic_symmetry(
        atoms,
        symprec,
        mag_tol,
        collinear_spin_only,
    )?;

    let fold_checked = |q: Vec3| -> Option<[i64; 3]> {
        let wrap = |x: f64, s: f64, n: usize| -> Option<i64> {
            let scaled = x * (n as f64) - s;
            let rounded = scaled.round();
            if (scaled - rounded).abs() > 1e-5 {
                return None;
            }
            let m = n as i64;
            Some(((rounded as i64 % m) + m) % m)
        };
        Some([
            wrap(q.x, shift[0], n1)?,
            wrap(q.y, shift[1], n2)?,
            wrap(q.z, shift[2], n3)?,
        ])
    };

    let test_pts = [
        Vec3::new(shift[0] / n1 as f64, shift[1] / n2 as f64, shift[2] / n3 as f64),
        Vec3::new((1.0 + shift[0]) / n1 as f64, shift[1] / n2 as f64, shift[2] / n3 as f64),
        Vec3::new(shift[0] / n1 as f64, (1.0 + shift[1]) / n2 as f64, shift[2] / n3 as f64),
        Vec3::new(shift[0] / n1 as f64, shift[1] / n2 as f64, (1.0 + shift[2]) / n3 as f64),
    ];

    // Effective reciprocal matrices `M = θ * W` that preserve the shifted mesh
    let mut recip_ops: Vec<Mat3> = Vec::new();
    for op in &msg.operations {
        let eff = op.rotation * op.theta();
        if !test_pts.iter().all(|&p| fold_checked(eff * p).is_some()) {
            continue;
        }
        let dup = recip_ops
            .iter()
            .any(|e| (0..9).all(|k| (e.m[k] - eff.m[k]).abs() < 1e-4));
        if !dup {
            recip_ops.push(eff);
        }
    }
    if recip_ops.is_empty() {
        recip_ops.push(Mat3::identity());
    }

    let nq = n1 * n2 * n3;
    let mut rep_to_ibz: BTreeMap<[i64; 3], usize> = BTreeMap::new();
    let mut kpoints = Vec::new();
    let mut weights = Vec::new();
    let mut full_to_ibz = vec![0usize; nq];

    for i in 0..n1 {
        for j in 0..n2 {
            for k in 0..n3 {
                let q = Vec3::new(
                    (i as f64 + shift[0]) / n1 as f64,
                    (j as f64 + shift[1]) / n2 as f64,
                    (k as f64 + shift[2]) / n3 as f64,
                );
                let mut rep = [i as i64, j as i64, k as i64];
                for m in &recip_ops {
                    if let Some(key) = fold_checked(*m * q) {
                        if key < rep {
                            rep = key;
                        }
                    }
                }
                let ibz_idx = if let Some(&existing) = rep_to_ibz.get(&rep) {
                    weights[existing] += 1;
                    existing
                } else {
                    let idx = kpoints.len();
                    rep_to_ibz.insert(rep, idx);
                    kpoints.push(Vec3::new(
                        (rep[0] as f64 + shift[0]) / n1 as f64,
                        (rep[1] as f64 + shift[1]) / n2 as f64,
                        (rep[2] as f64 + shift[2]) / n3 as f64,
                    ));
                    weights.push(1);
                    idx
                };
                full_to_ibz[(i * n2 + j) * n3 + k] = ibz_idx;
            }
        }
    }

    Ok(IbzMesh {
        grid,
        shift,
        kpoints,
        weights,
        full_to_ibz,
        time_reversal: msg.point_group.has_time_reversal,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;

    #[test]
    fn cubic_and_graphene_slab_ibz_meshes_reduce_properly() {
        let sc = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], Cell::cubic(4.0)).unwrap();
        let ibz = generate_ibz_mesh(&sc, [4, 4, 4], [0.0, 0.0, 0.0], 1e-4, true).unwrap();
        assert_eq!(ibz.total_weight(), 64);
        assert_eq!(ibz.kpoints.len(), 10); // Exact 4x4x4 cubic IBZ count!

        // Graphene monolayer with 30 Å vacuum (c/a > 12!) must succeed without crashing!
        let a = 2.46;
        let cell = Cell::new(
            Mat3::new(a, 0.0, 0.0, -0.5 * a, 0.5 * 3.0f64.sqrt() * a, 0.0, 0.0, 0.0, 30.0),
            [true, true, false],
        );
        let c2 = Atoms::from_symbols(
            &["C".into(), "C".into()],
            vec![0.0, 0.0, 15.0, 0.0, a / 3.0f64.sqrt(), 15.0],
            cell,
        )
        .unwrap();
        let ibz_g = generate_ibz_mesh(&c2, [6, 6, 1], [0.0, 0.0, 0.0], 1e-4, true).unwrap();
        assert_eq!(ibz_g.total_weight(), 36);
        assert_eq!(ibz_g.kpoints.len(), 7); // Exact 6x6x1 hexagonal IBZ count!
    }
}
