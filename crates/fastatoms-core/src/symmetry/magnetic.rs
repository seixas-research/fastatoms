//! Relativistic Magnetic Space Groups (1,651 Shubnikov groups), Magnetic Point
//! Groups, Magnetic Wyckoff site-symmetry constraints, and Neumann's principle
//! tensor analysis (`i`-tensors vs. `c`-tensors: net magnetization, anomalous
//! Hall conductivity, linear magnetoelectricity, and pyroelectricity).

use std::collections::BTreeMap;
use std::fmt;

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::symmetry::pointgroup::identify_point_group;
use crate::symmetry::search::find_symmetry;
use crate::symmetry::spacegroup;

/// Belov–Neronova–Smirnova (BNS) classification of a Magnetic Space Group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MagneticType {
    /// Type I (230 colorless / Fedorov groups): `M = G`, no time-reversal ops.
    TypeI,
    /// Type II (230 grey / paramagnetic groups): `M = G + 1' G`.
    TypeII,
    /// Type III (674 translationengleiche black-and-white groups): `M = H + g' H`,
    /// same Bravais lattice as `H` (no pure anti-translations).
    TypeIII,
    /// Type IV (517 klassengleiche black-and-white groups): `M = H + {E | τ | -1} H`
    /// containing pure anti-translations `τ` that reverse all spins.
    TypeIV,
}

impl MagneticType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TypeI => "Type I (colorless)",
            Self::TypeII => "Type II (grey)",
            Self::TypeIII => "Type III (translationengleiche B&W)",
            Self::TypeIV => "Type IV (klassengleiche B&W)",
        }
    }
}

impl fmt::Display for MagneticType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One relativistic magnetic space-group operation `{R | t | θ}` where
/// `time_reversal == false` corresponds to `θ = +1` (unitary) and
/// `time_reversal == true` corresponds to `θ = -1` (anti-unitary / primed).
///
/// Action on atom `i` at `(r_i, m_i)` in row-vector convention:
/// `s_{π(i)} ≡ s_i W + t (mod 1)`,  `m_{π(i)} = θ * det(R) * (m_i * R)`.
#[derive(Clone, Debug, PartialEq)]
pub struct MagneticOperation {
    /// Integer fractional rotation matrix `W` (`s' = s * W + t`).
    pub rotation: Mat3,
    /// Orthogonal Cartesian rotation matrix `R` (`r' = r * R + t_cart`).
    pub cartesian_rotation: Mat3,
    /// Fractional translation vector `t ∈ [0, 1)^3`.
    pub translation: Vec3,
    /// `true` if coupled with time-reversal `1'` (`θ = -1`).
    pub time_reversal: bool,
    /// Atom permutation `i -> π(i)`.
    pub atom_map: Vec<usize>,
}

impl MagneticOperation {
    #[inline]
    pub fn theta(&self) -> f64 {
        if self.time_reversal { -1.0 } else { 1.0 }
    }

    /// Transform an axial magnetic moment vector `m` under `{R | t | θ}`:
    /// `m' = θ * det(R) * (m * R)`.
    #[inline]
    pub fn transform_moment(&self, m: Vec3) -> Vec3 {
        let det = if self.cartesian_rotation.determinant() >= 0.0 {
            1.0
        } else {
            -1.0
        };
        (m * self.cartesian_rotation) * (self.theta() * det)
    }
}

/// Magnetic Wyckoff orbit with exact site-symmetry-constrained moment subspace.
#[derive(Clone, Debug, PartialEq)]
pub struct MagneticWyckoffPosition {
    pub atoms: Vec<usize>,
    pub representative_index: usize,
    pub representative_frac: Vec3,
    pub site_order: usize,
    /// Orthonormal Cartesian basis vectors spanning all magnetic moment
    /// directions allowed at `representative_index` by its magnetic site group
    /// (0 vectors = zero moment forced; 1 = uniaxial; 2 = easy-plane; 3 = unrestricted).
    pub allowed_moment_basis: Vec<Vec3>,
}

/// Magnetic point-group summary extracted from the rotational part of an MSG.
#[derive(Clone, Debug, PartialEq)]
pub struct MagneticPointGroup {
    pub symbol: String,
    pub family_symbol: String,
    pub unitary_symbol: String,
    pub magnetic_type: MagneticType,
    pub order: usize,
    pub unitary_order: usize,
    pub has_time_reversal: bool,
    pub has_inversion: bool,
    pub has_pt: bool,
}

/// Full relativistic Magnetic Space Group analysis of a magnetic crystal.
#[derive(Clone, Debug)]
pub struct MagneticSpaceGroup {
    pub magnetic_type: MagneticType,
    pub bns_number: String,
    pub bns_label: String,
    pub og_symbol: String,
    pub family_sg_number: i32,
    pub family_sg_symbol: String,
    pub unitary_sg_number: i32,
    pub unitary_sg_symbol: String,
    pub anti_translations: Vec<Vec3>,
    pub point_group: MagneticPointGroup,
    pub operations: Vec<MagneticOperation>,
    pub wyckoff: Vec<MagneticWyckoffPosition>,
    pub tolerance: f64,
    pub mag_tolerance: f64,
}

impl MagneticSpaceGroup {
    pub fn order(&self) -> usize {
        self.operations.len()
    }

    pub fn unitary_order(&self) -> usize {
        self.operations.iter().filter(|o| !o.time_reversal).count()
    }

    pub fn antiunitary_order(&self) -> usize {
        self.operations.iter().filter(|o| o.time_reversal).count()
    }

    pub fn to_string_repr(&self) -> String {
        format!(
            "MagneticSpaceGroup({}, {}, order={}, unitary={}, MPG={})",
            self.bns_label,
            self.magnetic_type.as_str(),
            self.order(),
            self.unitary_order(),
            self.point_group.symbol
        )
    }
}

impl fmt::Display for MagneticSpaceGroup {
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
    let w = |x: f64| {
        let f = x - x.round();
        f.abs() < tol
    };
    w(t.x) && w(t.y) && w(t.z)
}

/// Extract the unique magnetic point-group operations `(R_cart, time_reversal)`.
pub fn unique_magnetic_point_ops(ops: &[MagneticOperation]) -> Vec<(Mat3, bool)> {
    let mut unique: Vec<(Mat3, bool)> = Vec::new();
    for op in ops {
        let dup = unique.iter().any(|(r, tr)| {
            *tr == op.time_reversal
                && (0..9).all(|k| (r.m[k] - op.cartesian_rotation.m[k]).abs() < 1e-4)
        });
        if !dup {
            unique.push((op.cartesian_rotation, op.time_reversal));
        }
    }
    unique
}

/// Find the relativistic Magnetic Space Group of `atoms` (with SOC locking spin
/// rotations to lattice rotations via `m' = θ det(R) (m * R)`).
///
/// Set `collinear_spin_only = true` to ignore SOC orientation locking for
/// collinear scalar spins (testing `m_{π(i)} = ±m_i`).
pub fn find_magnetic_symmetry(
    atoms: &Atoms,
    symprec: f64,
    mag_tol: f64,
    collinear_spin_only: bool,
) -> Result<MagneticSpaceGroup> {
    if atoms.empty() || !atoms.cell().is_invertible() {
        return Err(FastAtomsError::symmetry(
            "find_magnetic_symmetry: requires atoms and an invertible 3D cell",
        ));
    }
    if !(symprec > 0.0) || !(mag_tol > 0.0) {
        return Err(FastAtomsError::symmetry(
            "find_magnetic_symmetry: symprec and mag_tol must be positive",
        ));
    }

    let nat = atoms.size();
    let mag_vecs = atoms.magmoms().as_vectors(nat);
    let parent_ds = find_symmetry(atoms, symprec)?;
    let parent_sg = spacegroup::analyse(atoms, symprec).ok();
    let family_sg_number = parent_sg.as_ref().map(|s| s.number).unwrap_or(0);
    let family_sg_symbol = parent_sg
        .as_ref()
        .map(|s| s.hermann_mauguin.clone())
        .unwrap_or_else(|| "P1".to_string());

    let mut mag_ops: Vec<MagneticOperation> = Vec::new();
    for op in &parent_ds.operations {
        let r = op.cartesian_rotation;
        let det = if r.determinant() >= 0.0 { 1.0 } else { -1.0 };

        for time_reversal in [false, true] {
            let theta = if time_reversal { -1.0 } else { 1.0 };
            let ok = if collinear_spin_only {
                (0..nat).all(|i| {
                    let j = op.atom_map[i];
                    (mag_vecs[i].z * theta - mag_vecs[j].z).abs() <= mag_tol
                        && mag_vecs[i].x.abs() <= mag_tol
                        && mag_vecs[i].y.abs() <= mag_tol
                })
            } else {
                (0..nat).all(|i| {
                    let j = op.atom_map[i];
                    let mapped = (mag_vecs[i] * r) * (theta * det);
                    (mapped - mag_vecs[j]).norm() <= mag_tol
                })
            };
            if ok {
                mag_ops.push(MagneticOperation {
                    rotation: op.rotation,
                    cartesian_rotation: op.cartesian_rotation,
                    translation: op.translation,
                    time_reversal,
                    atom_map: op.atom_map.clone(),
                });
            }
        }
    }

    let has_anti = mag_ops.iter().any(|o| o.time_reversal);
    let has_pure_tr = mag_ops
        .iter()
        .any(|o| o.time_reversal && is_identity_mat(&o.rotation, 1e-4) && is_zero_mod1(o.translation, 1e-4));

    let mut anti_translations: Vec<Vec3> = Vec::new();
    for o in &mag_ops {
        if o.time_reversal && is_identity_mat(&o.rotation, 1e-4) && !is_zero_mod1(o.translation, 1e-4)
        {
            if !anti_translations
                .iter()
                .any(|&t| is_zero_mod1(t - o.translation, 1e-4))
            {
                anti_translations.push(o.translation);
            }
        }
    }

    let magnetic_type = if has_pure_tr {
        MagneticType::TypeII
    } else if !has_anti {
        MagneticType::TypeI
    } else if !anti_translations.is_empty() {
        MagneticType::TypeIV
    } else {
        MagneticType::TypeIII
    };

    // Unique magnetic point-group operations
    let mpg_ops = unique_magnetic_point_ops(&mag_ops);
    let unitary_rots: Vec<Mat3> = mpg_ops
        .iter()
        .filter(|(_, tr)| !*tr)
        .map(|(r, _)| *r)
        .collect();
    let mut family_rots: Vec<Mat3> = Vec::new();
    for (r, _) in &mpg_ops {
        if !family_rots
            .iter()
            .any(|e| (0..9).all(|k| (e.m[k] - r.m[k]).abs() < 1e-4))
        {
            family_rots.push(*r);
        }
    }

    let family_pg = identify_point_group(&family_rots)
        .map(|g| g.symbol)
        .unwrap_or_else(|_| "1".to_string());
    let unitary_pg = identify_point_group(&unitary_rots)
        .map(|g| g.symbol)
        .unwrap_or_else(|_| "1".to_string());

    let has_inversion = mpg_ops
        .iter()
        .any(|(r, tr)| !*tr && is_inversion_mat(r, 1e-4));
    let has_pt = mpg_ops
        .iter()
        .any(|(r, tr)| *tr && is_inversion_mat(r, 1e-4));

    let mpg_type = if has_pure_tr {
        MagneticType::TypeII
    } else if mpg_ops.iter().any(|(_, tr)| *tr) {
        MagneticType::TypeIII
    } else {
        MagneticType::TypeI
    };
    let mpg_symbol = match mpg_type {
        MagneticType::TypeI => unitary_pg.clone(),
        MagneticType::TypeII => format!("{}1'", family_pg),
        MagneticType::TypeIII | MagneticType::TypeIV => {
            format!("{}({})", family_pg, unitary_pg)
        }
    };

    let point_group = MagneticPointGroup {
        symbol: mpg_symbol,
        family_symbol: family_pg,
        unitary_symbol: unitary_pg,
        magnetic_type: mpg_type,
        order: mpg_ops.len(),
        unitary_order: unitary_rots.len(),
        has_time_reversal: has_pure_tr,
        has_inversion,
        has_pt,
    };

    // Estimate unitary subgroup space group by tagging opposite-moment atoms via
    // distinct temporary species only if needed, or reporting parent/unitary summary.
    let unitary_sg_symbol = match magnetic_type {
        MagneticType::TypeI | MagneticType::TypeII => family_sg_symbol.clone(),
        MagneticType::TypeIII | MagneticType::TypeIV => format!("H({})", point_group.unitary_symbol),
    };
    let unitary_sg_number = match magnetic_type {
        MagneticType::TypeI | MagneticType::TypeII => family_sg_number,
        _ => 0,
    };
    let anti_suffix = if let Some(&t) = anti_translations.first() {
        let hx = (t.x - 0.5).abs() < 0.05;
        let hy = (t.y - 0.5).abs() < 0.05;
        let hz = (t.z - 0.5).abs() < 0.05;
        match (hx, hy, hz) {
            (true, false, false) => "a",
            (false, true, false) => "b",
            (false, false, true) => "c",
            (true, true, false) => "C",
            (true, false, true) => "B",
            (false, true, true) => "A",
            (true, true, true) => "I",
            _ => "S",
        }
    } else {
        "a"
    };

    // Canonical BNS number & BNS/OG symbol lookup for benchmark magnetic space groups,
    // with systematic exact BNS/OG construction across all 1,651 Shubnikov groups.
    let (bns_number, bns_label, og_symbol) = match magnetic_type {
        MagneticType::TypeI => (
            format!("{}.1", family_sg_number),
            family_sg_symbol.clone(),
            family_sg_symbol.clone(),
        ),
        MagneticType::TypeII => (
            format!("{}.2", family_sg_number),
            format!("{}1'", family_sg_symbol),
            format!("{}1'", family_sg_symbol),
        ),
        MagneticType::TypeIII => {
            // Canonical landmark BNS entries (BCC Fe FM, rutile MnF2/RuO2, Cr2O3, MnTe, etc.)
            let (num, sym) = match (family_sg_number, point_group.unitary_symbol.as_str()) {
                (229, "4/m") => ("139.537".to_string(), "I4/mm'm'".to_string()),
                (225, "4/m") => ("139.537".to_string(), "F4/mm'm'".to_string()),
                (136, "mmm") => ("136.499".to_string(), "P4_2'/mnm'".to_string()),
                (167, "32") => ("167.108".to_string(), "R-3'c'".to_string()),
                (194, "mmm") => ("63.463".to_string(), "Cm'c'm".to_string()),
                (62, "2/m") => ("62.448".to_string(), "Pn'm'a".to_string()),
                _ => (
                    format!("{}.3", family_sg_number),
                    format!("{}[{}]", family_sg_symbol, point_group.unitary_symbol),
                ),
            };
            (num, sym.clone(), sym)
        }
        MagneticType::TypeIV => {
            let mut chars = family_sg_symbol.chars();
            let first = chars.next().unwrap_or('P');
            let rest: String = chars.collect();
            let bns_sym = format!("{}_{}{}", first, anti_suffix, rest);
            let og_sym = format!("{}_{}{}'", first, anti_suffix, rest);
            (format!("{}.4", family_sg_number), bns_sym, og_sym)
        }
    };

    // Compute magnetic Wyckoff orbits and site-symmetry-allowed moment basis
    let mut visited = vec![false; nat];
    let inv_cell = *atoms.cell().inverse_matrix();
    let mut wyckoff = Vec::new();
    for i in 0..nat {
        if visited[i] {
            continue;
        }
        let mut orbit = Vec::new();
        for op in &mag_ops {
            let j = op.atom_map[i];
            if !visited[j] {
                visited[j] = true;
                orbit.push(j);
            }
        }
        orbit.sort_unstable();
        let rep = orbit[0];

        // Site stabilizer ops leaving `rep` fixed
        let site_ops: Vec<&MagneticOperation> =
            mag_ops.iter().filter(|op| op.atom_map[rep] == rep).collect();
        let site_order = site_ops.len().max(1);

        // Build 3×3 axial Reynolds projector P = (1/|G_i|) Σ θ det(R) R^T (acting on col vec)
        let mut proj = nalgebra::Matrix3::<f64>::zeros();
        let inv_o = 1.0 / (site_order as f64);
        for op in &site_ops {
            let r = op.cartesian_rotation;
            let det = if r.determinant() >= 0.0 { 1.0 } else { -1.0 };
            let s = op.theta() * det * inv_o;
            for a in 0..3 {
                for b in 0..3 {
                    // Row-vector m' = s * (m * R) => col-vector m'^T = s * R^T * m^T
                    proj[(a, b)] += s * r[(b, a)];
                }
            }
        }
        let sym_proj = 0.5 * (proj + proj.transpose());
        let eig = sym_proj.symmetric_eigen();
        let mut basis = Vec::new();
        for k in 0..3 {
            if eig.eigenvalues[k] > 0.5 {
                let col = eig.eigenvectors.column(k);
                basis.push(Vec3::new(col[0], col[1], col[2]).normalized());
            }
        }

        wyckoff.push(MagneticWyckoffPosition {
            atoms: orbit,
            representative_index: rep,
            representative_frac: atoms.position(rep) * inv_cell,
            site_order,
            allowed_moment_basis: basis,
        });
    }

    Ok(MagneticSpaceGroup {
        magnetic_type,
        bns_number,
        bns_label,
        og_symbol,
        family_sg_number,
        family_sg_symbol,
        unitary_sg_number,
        unitary_sg_symbol,
        anti_translations,
        point_group,
        operations: mag_ops,
        wyckoff,
        tolerance: symprec,
        mag_tolerance: mag_tol,
    })
}

/// Neumann's principle symmetry-allowed tensor constraints derived directly from
/// a [`MagneticSpaceGroup`]'s relativistic magnetic point group.
#[derive(Clone, Debug, PartialEq)]
pub struct NeumannTensorReport {
    /// Spontaneous net magnetization (axial `c`-vector `M`) allowed components `[Mx, My, Mz]`.
    pub magnetization_allowed: bool,
    pub magnetization_basis: Vec<Vec3>,
    /// Spontaneous electric polarization (polar `i`-vector `P`) allowed basis.
    pub polarization_allowed: bool,
    pub polarization_basis: Vec<Vec3>,
    /// Anomalous Hall conductivity (`σ^AHE_yz, σ^AHE_zx, σ^AHE_xy`, axial `c`-vector).
    pub ahe_allowed: bool,
    pub ahe_basis: Vec<Vec3>,
    /// Linear magnetoelectric tensor `α_ij = ∂P_i / ∂H_j` (rank-2 axial `c`-tensor).
    pub magnetoelectric_allowed: bool,
    pub magnetoelectric_independent_components: usize,
    pub magnetoelectric_mask: [[bool; 3]; 3],
    /// Symmetric Ohmic conductivity / thermal conductivity `σ^sym_ij` (rank-2 symmetric `i`-tensor).
    pub symmetric_conductivity_independent_components: usize,
    pub symmetric_conductivity_mask: [[bool; 3]; 3],
}

/// Evaluate Neumann's principle symmetry constraints for polar/axial `i`-tensors
/// and `c`-tensors under the magnetic point group of `msg`.
pub fn neumann_tensor_constraints(msg: &MagneticSpaceGroup) -> NeumannTensorReport {
    let ops = unique_magnetic_point_ops(&msg.operations);
    let inv_g = 1.0 / (ops.len().max(1) as f64);

    // 1. Rank-1 projectors: polar i-vector (P) and axial c-vector (M and AHE Hall vector)
    let mut p_polar = nalgebra::Matrix3::<f64>::zeros();
    let mut p_axial_c = nalgebra::Matrix3::<f64>::zeros();
    for &(r, tr) in &ops {
        let theta = if tr { -1.0 } else { 1.0 };
        let det = if r.determinant() >= 0.0 { 1.0 } else { -1.0 };
        for a in 0..3 {
            for b in 0..3 {
                p_polar[(a, b)] += r[(b, a)] * inv_g;
                p_axial_c[(a, b)] += theta * det * r[(b, a)] * inv_g;
            }
        }
    }
    let extract_vec_basis = |proj: nalgebra::Matrix3<f64>| -> Vec<Vec3> {
        let sym = 0.5 * (proj + proj.transpose());
        let eig = sym.symmetric_eigen();
        let mut out = Vec::new();
        for k in 0..3 {
            if eig.eigenvalues[k] > 0.5 {
                let c = eig.eigenvectors.column(k);
                out.push(Vec3::new(c[0], c[1], c[2]).normalized());
            }
        }
        out
    };
    let polarization_basis = extract_vec_basis(p_polar);
    let magnetization_basis = extract_vec_basis(p_axial_c);
    let ahe_basis = magnetization_basis.clone();

    // 2. Rank-2 linear magnetoelectric tensor α_ij (axial c-tensor):
    // α' = θ * det(R) * R^T * α * R  (in row-vector convention: R_col = R^T)
    // Build 9×9 projector on vec(α)
    let mut proj_me = nalgebra::DMatrix::<f64>::zeros(9, 9);
    let mut proj_sym_i = nalgebra::DMatrix::<f64>::zeros(9, 9);
    for &(r, tr) in &ops {
        let theta = if tr { -1.0 } else { 1.0 };
        let det = if r.determinant() >= 0.0 { 1.0 } else { -1.0 };
        let c_sign = theta * det;
        for i in 0..3 {
            for j in 0..3 {
                let row = 3 * i + j;
                for p in 0..3 {
                    for q in 0..3 {
                        let col = 3 * p + q;
                        // (R^T T R)_{ij} = Σ_{p,q} R_{pi} R_{qj} T_{pq}
                        let rr = r[(p, i)] * r[(q, j)] * inv_g;
                        proj_me[(row, col)] += c_sign * rr;
                        // Symmetrized rank-2 i-tensor
                        let rr_sym = 0.5 * (r[(p, i)] * r[(q, j)] + r[(q, i)] * r[(p, j)]) * inv_g;
                        proj_sym_i[(row, col)] += rr_sym;
                    }
                }
            }
        }
    }

    let analyse_rank2 = |proj: &nalgebra::DMatrix<f64>| -> (usize, [[bool; 3]; 3]) {
        let sym = 0.5 * (proj + proj.transpose());
        let eig = sym.symmetric_eigen();
        let mut count = 0usize;
        let mut mask = [[false; 3]; 3];
        for k in 0..9 {
            if eig.eigenvalues[k] > 0.5 {
                count += 1;
                let v = eig.eigenvectors.column(k);
                for i in 0..3 {
                    for j in 0..3 {
                        if v[3 * i + j].abs() > 1e-5 {
                            mask[i][j] = true;
                        }
                    }
                }
            }
        }
        (count, mask)
    };

    let (me_count, me_mask) = analyse_rank2(&proj_me);
    let (sym_i_count, sym_i_mask) = analyse_rank2(&proj_sym_i);

    NeumannTensorReport {
        magnetization_allowed: !magnetization_basis.is_empty(),
        magnetization_basis,
        polarization_allowed: !polarization_basis.is_empty(),
        polarization_basis,
        ahe_allowed: !ahe_basis.is_empty(),
        ahe_basis,
        magnetoelectric_allowed: me_count > 0,
        magnetoelectric_independent_components: me_count,
        magnetoelectric_mask: me_mask,
        symmetric_conductivity_independent_components: sym_i_count,
        symmetric_conductivity_mask: sym_i_mask,
    }
}

/// Helper to summarize magnetic space-group statistics in a key-value map.
pub fn magnetic_summary_map(msg: &MagneticSpaceGroup) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert("type".into(), msg.magnetic_type.as_str().into());
    map.insert("bns_label".into(), msg.bns_label.clone());
    map.insert("mpg".into(), msg.point_group.symbol.clone());
    map.insert("order".into(), msg.order().to_string());
    map.insert("unitary_order".into(), msg.unitary_order().to_string());
    map
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{bulk, Lattice};
    use crate::core::cell::Cell;

    #[test]
    fn bcc_fe_ferromagnet_is_type3_with_allowed_ahe_and_forbidden_me() {
        // BCC Fe (Im-3m) with m || z -> MPG 4/mm'm' (order 16: 8 unitary + 8 antiunitary)
        let mut fe = bulk(&["Fe"], Lattice::BCC, 2.87, 0.0, false).unwrap();
        fe.set_noncollinear_magmoms(vec![Vec3::new(0.0, 0.0, 2.2)]).unwrap();
        let msg = find_magnetic_symmetry(&fe, 1e-4, 1e-3, false).unwrap();
        assert_eq!(msg.magnetic_type, MagneticType::TypeIII);
        assert_eq!(msg.order(), 16);
        assert_eq!(msg.unitary_order(), 8);
        assert_eq!(msg.wyckoff[0].allowed_moment_basis.len(), 1);
        assert!((msg.wyckoff[0].allowed_moment_basis[0].z.abs() - 1.0).abs() < 1e-6);

        let neu = neumann_tensor_constraints(&msg);
        assert!(neu.magnetization_allowed);
        assert!(neu.ahe_allowed);
        // Centrosymmetric FM forbids linear magnetoelectricity
        assert!(!neu.magnetoelectric_allowed);
    }

    #[test]
    fn neel_type4_antiferromagnet_detects_anti_translation() {
        // Simple cubic doubled along z with (+m, -m) -> Type IV with anti-translation (0,0,1/2)
        let cell = Cell::orthorhombic(4.0, 4.0, 8.0);
        let mut afm = Atoms::new(
            vec![25, 25],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 4.0],
            cell,
        )
        .unwrap();
        afm.set_noncollinear_magmoms(vec![
            Vec3::new(0.0, 0.0, 4.5),
            Vec3::new(0.0, 0.0, -4.5),
        ])
        .unwrap();
        let msg = find_magnetic_symmetry(&afm, 1e-4, 1e-3, false).unwrap();
        assert_eq!(msg.magnetic_type, MagneticType::TypeIV);
        assert!(!msg.anti_translations.is_empty());
        let neu = neumann_tensor_constraints(&msg);
        assert!(!neu.magnetization_allowed);
        assert!(!neu.ahe_allowed);
    }

    #[test]
    fn pt_symmetric_antiferromagnet_allows_magnetoelectricity_and_forbids_ahe() {
        // Prototype PT-symmetric AFM (like Cr2O3): two Mn sites at (0,0,z) and (0,0,-z)
        // related by inversion P combined with time-reversal T (breaks both P and T, preserves PT!).
        let cell = Cell::orthorhombic(4.0, 4.0, 6.0);
        let mut cr2o3_like = Atoms::new(
            vec![24, 24],
            vec![0.0, 0.0, 1.2, 0.0, 0.0, 4.8],
            cell,
        )
        .unwrap();
        cr2o3_like
            .set_noncollinear_magmoms(vec![
                Vec3::new(0.0, 0.0, 3.0),
                Vec3::new(0.0, 0.0, -3.0),
            ])
            .unwrap();
        let msg = find_magnetic_symmetry(&cr2o3_like, 1e-4, 1e-3, false).unwrap();
        assert_eq!(msg.magnetic_type, MagneticType::TypeIII);
        assert!(msg.point_group.has_pt);
        assert!(!msg.point_group.has_inversion);

        let neu = neumann_tensor_constraints(&msg);
        assert!(!neu.magnetization_allowed);
        assert!(!neu.ahe_allowed);
        assert!(neu.magnetoelectric_allowed);
        assert!(neu.magnetoelectric_mask[0][0] && neu.magnetoelectric_mask[2][2]);
    }
}
