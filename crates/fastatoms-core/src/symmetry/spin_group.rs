//! Spin Space Groups (SSGs) for weak spin-orbit coupling magnets and automatic
//! altermagnet classification (Šmejkal, Sinova & Jungwirth 2022; Chen et al. 2024).
//!
//! Unlike relativistic Magnetic Space Groups (where spin rotations are locked to
//! lattice rotations), Spin Space Groups decouple spin transformations `U ∈ O(3)`
//! from spatial transformations `{R | t}`: operations take the form `{U || R | t}`.

use std::fmt;

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::symmetry::search::find_symmetry;

/// Dimensionality of the magnetic moment configuration in spin space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpinOrder {
    NonMagnetic,
    Collinear,
    Coplanar,
    NonCoplanar,
}

impl SpinOrder {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NonMagnetic => "non_magnetic",
            Self::Collinear => "collinear",
            Self::Coplanar => "coplanar",
            Self::NonCoplanar => "non_coplanar",
        }
    }
}

/// High-level spin-symmetry classification of a magnetic crystal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MagneticClass {
    Paramagnetic,
    Ferromagnetic,
    Ferrimagnetic,
    /// Conventional compensated AFM with `PT` spin-flip symmetry (spin-degenerate bands everywhere).
    ConventionalAfmPt,
    /// Conventional compensated AFM with `Tτ` anti-translation symmetry (spin-degenerate bands everywhere).
    ConventionalAfmTtau,
    /// Compensated collinear magnet with broken `PT` and `Tτ` whose opposite-spin
    /// sublattices are connected by a crystallographic rotation/mirror `{C_2⊥ || R | t}`
    /// (`R != ±I`), producing momentum-dependent `d`/`g`/`i`-wave spin splitting!
    Altermagnet,
    /// Compensated or uncompensated non-collinear (coplanar / 3D) magnetic order.
    NonCollinearMagnet,
}

impl MagneticClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Paramagnetic => "paramagnetic",
            Self::Ferromagnetic => "ferromagnetic",
            Self::Ferrimagnetic => "ferrimagnetic",
            Self::ConventionalAfmPt => "conventional_afm_pt",
            Self::ConventionalAfmTtau => "conventional_afm_ttau",
            Self::Altermagnet => "altermagnet",
            Self::NonCollinearMagnet => "non_collinear_magnet",
        }
    }
}

impl fmt::Display for MagneticClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One Spin Space Group operation `{U || R | t}` where `U ∈ O(3)` acts on spin
/// vectors (`m_{π(i)} = m_i * U` in row-vector convention) and `{R | t}` acts on
/// atomic positions.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinOperation {
    /// 3×3 orthogonal spin-space transformation `U` (`m' = m * U`).
    pub spin_rotation: Mat3,
    /// Integer fractional spatial rotation `W`.
    pub spatial_rotation: Mat3,
    /// Orthogonal Cartesian spatial rotation `R`.
    pub cartesian_rotation: Mat3,
    /// Fractional translation `t`.
    pub translation: Vec3,
    /// Atom permutation `i -> π(i)`.
    pub atom_map: Vec<usize>,
    /// `true` if `U` reverses the Néel vector (collinear spin-flip) or is non-identity.
    pub is_spin_flip: bool,
}

/// Full Spin Space Group analysis result.
#[derive(Clone, Debug)]
pub struct SpinSpaceGroup {
    pub spin_order: SpinOrder,
    pub magnetic_class: MagneticClass,
    /// Spin-only subgroup symbol: `"SO(2) x| Z2"` (collinear), `"Z2"` (coplanar),
    /// `"1"` (non-coplanar), or `"O(3)"` (paramagnetic).
    pub spin_only_group: String,
    /// For altermagnets, the leading planar/bulk spin-splitting harmonic (`"d-wave"`, `"g-wave"`, `"i-wave"`).
    pub altermagnet_wave: Option<String>,
    pub net_moment: Vec3,
    pub has_pt_symmetry: bool,
    pub has_t_tau_symmetry: bool,
    pub opposite_sublattice_ops: usize,
    pub operations: Vec<SpinOperation>,
}

impl SpinSpaceGroup {
    pub fn order(&self) -> usize {
        self.operations.len()
    }

    pub fn is_altermagnet(&self) -> bool {
        self.magnetic_class == MagneticClass::Altermagnet
    }

    pub fn to_string_repr(&self) -> String {
        if let Some(ref wave) = self.altermagnet_wave {
            format!(
                "SpinSpaceGroup({}, {}, spin_only={}, order={})",
                self.magnetic_class.as_str(),
                wave,
                self.spin_only_group,
                self.order()
            )
        } else {
            format!(
                "SpinSpaceGroup({}, spin_order={}, spin_only={}, order={})",
                self.magnetic_class.as_str(),
                self.spin_order.as_str(),
                self.spin_only_group,
                self.order()
            )
        }
    }
}

impl fmt::Display for SpinSpaceGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_repr())
    }
}

fn is_identity_mat(m: &Mat3, tol: f64) -> bool {
    let id = Mat3::identity();
    (0..9).all(|k| (m.m[k] - id.m[k]).abs() < tol)
}

fn is_inversion_mat(m: &Mat3, tol: f64) -> bool {
    let inv = Mat3::diagonal(-1.0, -1.0, -1.0);
    (0..9).all(|k| (m.m[k] - inv.m[k]).abs() < tol)
}

fn is_zero_mod1(t: Vec3, tol: f64) -> bool {
    (t.x - t.x.round()).abs() < tol
        && (t.y - t.y.round()).abs() < tol
        && (t.z - t.z.round()).abs() < tol
}

fn rotation_order_3d(r: &Mat3) -> usize {
    let mut p = *r;
    for k in 1..=6 {
        if is_identity_mat(&p, 1e-3) {
            return k;
        }
        p = p * (*r);
    }
    1
}

/// Solve orthogonal Procrustes `min_{U ∈ O(3)} Σ_i || m_i * U - target_i ||^2`
/// via 3×3 SVD (`H = M^T T = V Σ W^T => U = V W^T`).
fn procrustes_3d(src: &[Vec3], dst: &[Vec3]) -> Option<Mat3> {
    let mut h = nalgebra::Matrix3::<f64>::zeros();
    for (a, b) in src.iter().zip(dst.iter()) {
        let va = nalgebra::Vector3::new(a.x, a.y, a.z);
        let vb = nalgebra::Vector3::new(b.x, b.y, b.z);
        h += va * vb.transpose();
    }
    let svd = h.svd(true, true);
    let u_mat = svd.u?;
    let v_t = svd.v_t?;
    let rot = u_mat * v_t;
    Some(Mat3::new(
        rot[(0, 0)], rot[(0, 1)], rot[(0, 2)],
        rot[(1, 0)], rot[(1, 1)], rot[(1, 2)],
        rot[(2, 0)], rot[(2, 1)], rot[(2, 2)],
    ))
}

/// Compute the Spin Space Group (`{U || R | t}`) and automatically classify the
/// magnetic phase (Paramagnetic, Ferromagnetic, Ferrimagnetic, Conventional
/// `PT`/`Tτ` AFM, **Altermagnet**, or Non-Collinear Magnet).
pub fn find_spin_space_group(
    atoms: &Atoms,
    symprec: f64,
    mag_tol: f64,
) -> Result<SpinSpaceGroup> {
    if atoms.empty() || !atoms.cell().is_invertible() {
        return Err(FastAtomsError::symmetry(
            "find_spin_space_group: requires atoms and an invertible 3D cell",
        ));
    }
    let nat = atoms.size();
    let mag_vecs = atoms.magmoms().as_vectors(nat);
    let net_moment = mag_vecs.iter().copied().fold(Vec3::default(), |a, b| a + b);

    // 1. Classify spin dimensionality via 3×3 Gram matrix M^T M eigenvalues
    let mut gram = nalgebra::Matrix3::<f64>::zeros();
    let mut max_m = 0.0_f64;
    for &m in &mag_vecs {
        max_m = max_m.max(m.norm());
        let v = nalgebra::Vector3::new(m.x, m.y, m.z);
        gram += v * v.transpose();
    }
    let eig = gram.symmetric_eigen();
    let mut evals: Vec<(f64, Vec3)> = (0..3)
        .map(|k| {
            let c = eig.eigenvectors.column(k);
            (eig.eigenvalues[k].max(0.0), Vec3::new(c[0], c[1], c[2]).normalized())
        })
        .collect();
    evals.sort_by(|a, b| b.0.total_cmp(&a.0));

    let rank_tol = (mag_tol * mag_tol).max(1e-8 * evals[0].0);
    let spin_order = if max_m <= mag_tol {
        SpinOrder::NonMagnetic
    } else if evals[1].0 <= rank_tol {
        SpinOrder::Collinear
    } else if evals[2].0 <= rank_tol {
        SpinOrder::Coplanar
    } else {
        SpinOrder::NonCoplanar
    };

    let spin_only_group = match spin_order {
        SpinOrder::NonMagnetic => "O(3)".to_string(),
        SpinOrder::Collinear => "SO(2) x| Z2".to_string(),
        SpinOrder::Coplanar => "Z2".to_string(),
        SpinOrder::NonCoplanar => "1".to_string(),
    };

    let parent_ds = find_symmetry(atoms, symprec)?;
    let mut operations: Vec<SpinOperation> = Vec::new();
    let mut has_pt_symmetry = false;
    let mut has_t_tau_symmetry = false;
    let mut opposite_sublattice_ops = 0usize;
    let mut flip_rot_orders: Vec<usize> = Vec::new();

    match spin_order {
        SpinOrder::NonMagnetic => {
            for op in &parent_ds.operations {
                operations.push(SpinOperation {
                    spin_rotation: Mat3::identity(),
                    spatial_rotation: op.rotation,
                    cartesian_rotation: op.cartesian_rotation,
                    translation: op.translation,
                    atom_map: op.atom_map.clone(),
                    is_spin_flip: false,
                });
            }
        }
        SpinOrder::Collinear => {
            let axis = evals[0].1;
            let proj: Vec<f64> = mag_vecs.iter().map(|&m| m.dot(axis)).collect();
            // 180-degree spin-flip rotation C_{2⊥} about an axis perpendicular to `axis`
            let perp = if axis.x.abs() < 0.9 {
                axis.cross(Vec3::new(1.0, 0.0, 0.0)).normalized()
            } else {
                axis.cross(Vec3::new(0.0, 1.0, 0.0)).normalized()
            };
            // C_2(perp) = 2 perp perp^T - I (flips `axis` -> `-axis` with det = +1!)
            let c2_flip = Mat3::new(
                2.0 * perp.x * perp.x - 1.0, 2.0 * perp.x * perp.y, 2.0 * perp.x * perp.z,
                2.0 * perp.y * perp.x, 2.0 * perp.y * perp.y - 1.0, 2.0 * perp.y * perp.z,
                2.0 * perp.z * perp.x, 2.0 * perp.z * perp.y, 2.0 * perp.z * perp.z - 1.0,
            );

            for op in &parent_ds.operations {
                let same = (0..nat).all(|i| (proj[i] - proj[op.atom_map[i]]).abs() <= mag_tol);
                let flipped = (0..nat).all(|i| (proj[i] + proj[op.atom_map[i]]).abs() <= mag_tol);
                if same {
                    operations.push(SpinOperation {
                        spin_rotation: Mat3::identity(),
                        spatial_rotation: op.rotation,
                        cartesian_rotation: op.cartesian_rotation,
                        translation: op.translation,
                        atom_map: op.atom_map.clone(),
                        is_spin_flip: false,
                    });
                } else if flipped {
                    opposite_sublattice_ops += 1;
                    if is_inversion_mat(&op.cartesian_rotation, 1e-4) {
                        has_pt_symmetry = true;
                    }
                    if is_identity_mat(&op.rotation, 1e-4) && !is_zero_mod1(op.translation, 1e-4) {
                        has_t_tau_symmetry = true;
                    }
                    // Track spatial rotation order for d/g/i-wave altermagnet harmonic
                    let mut proper_r = op.cartesian_rotation;
                    if proper_r.determinant() < 0.0 {
                        for k in 0..9 {
                            proper_r.m[k] = -proper_r.m[k];
                        }
                    }
                    let ord = rotation_order_3d(&proper_r);
                    if ord >= 2 {
                        flip_rot_orders.push(ord);
                    }
                    operations.push(SpinOperation {
                        spin_rotation: c2_flip,
                        spatial_rotation: op.rotation,
                        cartesian_rotation: op.cartesian_rotation,
                        translation: op.translation,
                        atom_map: op.atom_map.clone(),
                        is_spin_flip: true,
                    });
                }
            }
        }
        SpinOrder::Coplanar | SpinOrder::NonCoplanar => {
            // For coplanar spins, construct a 3rd orthonormal axis so Procrustes is well-posed
            let n_plane = evals[2].1;
            for op in &parent_ds.operations {
                let target: Vec<Vec3> = (0..nat).map(|i| mag_vecs[op.atom_map[i]]).collect();
                let u_cand = if spin_order == SpinOrder::NonCoplanar {
                    procrustes_3d(&mag_vecs, &target)
                } else {
                    // Add a dummy normal vector (+n_plane -> ±n_plane) to fix the 3rd axis
                    let mut s_aug = mag_vecs.clone();
                    let mut d_aug = target.clone();
                    s_aug.push(n_plane);
                    d_aug.push(n_plane);
                    let u1 = procrustes_3d(&s_aug, &d_aug);
                    let ok1 = u1.map(|u| {
                        (0..nat).all(|i| (mag_vecs[i] * u - target[i]).norm() <= mag_tol)
                    }).unwrap_or(false);
                    if ok1 {
                        u1
                    } else {
                        d_aug.pop();
                        d_aug.push(-n_plane);
                        procrustes_3d(&s_aug, &d_aug)
                    }
                };

                if let Some(u) = u_cand {
                    let residual_ok =
                        (0..nat).all(|i| (mag_vecs[i] * u - target[i]).norm() <= mag_tol);
                    if residual_ok {
                        let is_flip = !is_identity_mat(&u, 1e-3);
                        if is_flip {
                            opposite_sublattice_ops += 1;
                            if is_inversion_mat(&op.cartesian_rotation, 1e-4)
                                && is_inversion_mat(&u, 1e-3)
                            {
                                has_pt_symmetry = true;
                            }
                            if is_identity_mat(&op.rotation, 1e-4)
                                && !is_zero_mod1(op.translation, 1e-4)
                            {
                                has_t_tau_symmetry = true;
                            }
                        }
                        operations.push(SpinOperation {
                            spin_rotation: u,
                            spatial_rotation: op.rotation,
                            cartesian_rotation: op.cartesian_rotation,
                            translation: op.translation,
                            atom_map: op.atom_map.clone(),
                            is_spin_flip: is_flip,
                        });
                    }
                }
            }
        }
    }

    // 2. Classify MagneticClass and altermagnet harmonic wave
    let mut altermagnet_wave: Option<String> = None;
    let magnetic_class = match spin_order {
        SpinOrder::NonMagnetic => MagneticClass::Paramagnetic,
        SpinOrder::Collinear => {
            if net_moment.norm() > mag_tol {
                let axis = evals[0].1;
                let has_pos = mag_vecs.iter().any(|m| m.dot(axis) > mag_tol);
                let has_neg = mag_vecs.iter().any(|m| m.dot(axis) < -mag_tol);
                if has_pos && has_neg {
                    MagneticClass::Ferrimagnetic
                } else {
                    MagneticClass::Ferromagnetic
                }
            } else if has_t_tau_symmetry {
                MagneticClass::ConventionalAfmTtau
            } else if has_pt_symmetry {
                MagneticClass::ConventionalAfmPt
            } else if opposite_sublattice_ops > 0 {
                let max_ord = flip_rot_orders.iter().copied().max().unwrap_or(2);
                let wave = match max_ord {
                    6 => "i-wave",
                    3 | 4 if flip_rot_orders.contains(&6) => "i-wave",
                    3 => "g-wave",
                    _ => "d-wave",
                };
                altermagnet_wave = Some(wave.to_string());
                MagneticClass::Altermagnet
            } else {
                MagneticClass::ConventionalAfmPt
            }
        }
        SpinOrder::Coplanar | SpinOrder::NonCoplanar => {
            if net_moment.norm() > mag_tol {
                MagneticClass::Ferrimagnetic
            } else {
                MagneticClass::NonCollinearMagnet
            }
        }
    };

    Ok(SpinSpaceGroup {
        spin_order,
        magnetic_class,
        spin_only_group,
        altermagnet_wave,
        net_moment,
        has_pt_symmetry,
        has_t_tau_symmetry,
        opposite_sublattice_ops,
        operations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;

    #[test]
    fn rutile_ruo2_is_classified_as_d_wave_altermagnet() {
        // Rutile RuO2 (P4_2/mnm, #136):
        // Ru1 at (0,0,0) with +m, Ru2 at (1/2,1/2,1/2) with -m
        // O at ±(u,u,0) and ±(1/2+u, 1/2-u, 1/2), u = 0.305
        // Opposite-spin Ru octahedra are rotated by 90 deg (C_4z + translation),
        // breaking BOTH PT and T*tau -> canonical d-wave altermagnet!
        let a = 4.49;
        let c = 3.11;
        let u = 0.305;
        let cell = Cell::orthorhombic(a, a, c);
        let frac = [
            (44, Vec3::new(0.0, 0.0, 0.0), 1.2),
            (44, Vec3::new(0.5, 0.5, 0.5), -1.2),
            (8, Vec3::new(u, u, 0.0), 0.0),
            (8, Vec3::new(1.0 - u, 1.0 - u, 0.0), 0.0),
            (8, Vec3::new(0.5 + u, 0.5 - u, 0.5), 0.0),
            (8, Vec3::new(0.5 - u, 0.5 + u, 0.5), 0.0),
        ];
        let mut numbers = Vec::new();
        let mut positions = Vec::new();
        let mut magmoms = Vec::new();
        let m = *cell.matrix();
        for (z, f, mag) in frac {
            let p = f * m;
            numbers.push(z);
            positions.extend_from_slice(&[p.x, p.y, p.z]);
            magmoms.push(mag);
        }
        let mut ruo2 = Atoms::new(numbers, positions, cell).unwrap();
        ruo2.set_collinear_magmoms(magmoms).unwrap();

        let ssg = find_spin_space_group(&ruo2, 1e-3, 1e-3).unwrap();
        assert_eq!(ssg.spin_order, SpinOrder::Collinear);
        assert_eq!(ssg.magnetic_class, MagneticClass::Altermagnet);
        assert!(ssg.is_altermagnet());
        assert_eq!(ssg.altermagnet_wave.as_deref(), Some("d-wave"));
        assert!(!ssg.has_pt_symmetry);
        assert!(!ssg.has_t_tau_symmetry);
        assert!(ssg.opposite_sublattice_ops >= 8);
    }

    #[test]
    fn conventional_ttau_afm_is_not_altermagnet() {
        let cell = Cell::orthorhombic(4.0, 4.0, 8.0);
        let mut afm = Atoms::new(
            vec![25, 25],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
            cell,
        )
        .unwrap();
        afm.set_collinear_magmoms(vec![4.0, -4.0]).unwrap();
        let ssg = find_spin_space_group(&afm, 1e-4, 1e-3).unwrap();
        assert_eq!(ssg.magnetic_class, MagneticClass::ConventionalAfmTtau);
        assert!(ssg.has_t_tau_symmetry);
        assert!(!ssg.is_altermagnet());
    }

    #[test]
    fn noncollinear_120_degree_kagome_coplanar_ssg_succeeds() {
        // 3-atom equilateral triangle with 120-degree coplanar spin texture
        let a = 5.0_f64;
        let cell = Cell::new(
            Mat3::from_rows(
                Vec3::new(a, 0.0, 0.0),
                Vec3::new(0.5 * a, 0.5 * 3.0_f64.sqrt() * a, 0.0),
                Vec3::new(0.0, 0.0, 10.0),
            ),
            [true, true, true],
        );
        let m = *cell.matrix();
        let f = [
            Vec3::new(0.5, 0.0, 0.5),
            Vec3::new(0.0, 0.5, 0.5),
            Vec3::new(0.5, 0.5, 0.5),
        ];
        let mut pos = Vec::new();
        for v in f {
            let p = v * m;
            pos.extend_from_slice(&[p.x, p.y, p.z]);
        }
        let mut kagome = Atoms::new(vec![25, 25, 25], pos, cell).unwrap();
        let s3 = 0.5 * 3.0_f64.sqrt();
        kagome
            .set_noncollinear_magmoms(vec![
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(-0.5, s3, 0.0),
                Vec3::new(-0.5, -s3, 0.0),
            ])
            .unwrap();
        let ssg = find_spin_space_group(&kagome, 1e-3, 1e-2).unwrap();
        assert_eq!(ssg.spin_order, SpinOrder::Coplanar);
        assert_eq!(ssg.magnetic_class, MagneticClass::NonCollinearMagnet);
        assert_eq!(ssg.spin_only_group, "Z2");
        assert!(ssg.order() >= 12);
    }
}
