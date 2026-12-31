use std::collections::BTreeMap;
use std::fmt;

use crate::core::atoms::Atoms;
use crate::core::cell::Cell;
use crate::core::vec3::{dot, Mat3, Vec3};
use crate::error::{FastAtomsError, Result};

fn wrap01(value: f64) -> f64 {
    let mut folded = value - value.floor();
    if folded > 1.0 - 1e-9 {
        folded = 0.0;
    }
    folded
}

fn wrap_vec3(v: Vec3) -> Vec3 {
    Vec3::new(wrap01(v.x), wrap01(v.y), wrap01(v.z))
}

struct PositionIndex<'a> {
    scaled: &'a [Vec3],
    species: &'a [i32],
    cell: &'a Cell,
    tolerance: f64,
    bins: [i32; 3],
    buckets: Vec<Vec<usize>>,
}

impl<'a> PositionIndex<'a> {
    fn new(scaled: &'a [Vec3], species: &'a [i32], cell: &'a Cell, tolerance: f64) -> Self {
        let target = ((scaled.len() as f64).cbrt() as i32 * 2).max(1);
        let heights = cell.heights();
        let mut bins = [1i32; 3];
        for k in 0..3 {
            let max_safe = ((heights[k] / (10.0 * tolerance.max(1e-9))).floor() as i32).max(1);
            bins[k] = target.min(max_safe).clamp(1, 64);
        }
        let total = (bins[0] as usize) * (bins[1] as usize) * (bins[2] as usize);
        let mut index = Self {
            scaled,
            species,
            cell,
            tolerance,
            bins,
            buckets: vec![Vec::new(); total],
        };
        for (i, s) in scaled.iter().enumerate() {
            let b = index.bucket_of(*s);
            index.buckets[b].push(i);
        }
        index
    }

    fn coordinate(&self, value: f64, axis: usize) -> i32 {
        let b = self.bins[axis];
        ((value * (b as f64)) as i32).clamp(0, b - 1)
    }

    fn fold_bin(&self, value: i32, axis: usize) -> i32 {
        value.rem_euclid(self.bins[axis])
    }

    fn index_of(&self, x: i32, y: i32, z: i32) -> usize {
        ((x * self.bins[1] + y) * self.bins[2] + z) as usize
    }

    fn bucket_of(&self, v: Vec3) -> usize {
        self.index_of(
            self.coordinate(v.x, 0),
            self.coordinate(v.y, 1),
            self.coordinate(v.z, 2),
        )
    }

    fn find(&self, position: Vec3, species: i32) -> Option<usize> {
        let folded = wrap_vec3(position);
        let bx = self.coordinate(folded.x, 0);
        let by = self.coordinate(folded.y, 1);
        let bz = self.coordinate(folded.z, 2);

        let rx = if self.bins[0] <= 2 { 0..self.bins[0] } else { -1..2 };
        let ry = if self.bins[1] <= 2 { 0..self.bins[1] } else { -1..2 };
        let rz = if self.bins[2] <= 2 { 0..self.bins[2] } else { -1..2 };

        for dx in rx {
            let ix = if self.bins[0] <= 2 { dx } else { self.fold_bin(bx + dx, 0) };
            for dy in ry.clone() {
                let iy = if self.bins[1] <= 2 { dy } else { self.fold_bin(by + dy, 1) };
                for dz in rz.clone() {
                    let iz = if self.bins[2] <= 2 { dz } else { self.fold_bin(bz + dz, 2) };
                    let bucket = self.index_of(ix, iy, iz);
                    for &candidate in &self.buckets[bucket] {
                        if self.species[candidate] != species {
                            continue;
                        }
                        let difference = folded - self.scaled[candidate];
                        let cartesian =
                            self.cell.minimum_image(self.cell.cartesian(difference));
                        if cartesian.norm() <= self.tolerance {
                            return Some(candidate);
                        }
                    }
                }
            }
        }
        None
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SymmetryOperation {
    pub rotation: Mat3,
    pub translation: Vec3,
    pub cartesian_rotation: Mat3,
    pub atom_map: Vec<usize>,
}

impl SymmetryOperation {
    pub fn is_pure_translation(&self, tolerance: f64) -> bool {
        let identity = Mat3::identity();
        for k in 0..9 {
            if (self.rotation.m[k] - identity.m[k]).abs() > tolerance {
                return false;
            }
        }
        true
    }

    pub fn to_string_repr(&self) -> String {
        let mut out = String::from("SymmetryOperation(rotation=[");
        for r in 0..3 {
            if r > 0 {
                out.push_str(", [");
            } else {
                out.push('[');
            }
            out.push_str(&format!(
                "{} {} {}]",
                self.rotation[(r, 0)].round_ties_even() as i32,
                self.rotation[(r, 1)].round_ties_even() as i32,
                self.rotation[(r, 2)].round_ties_even() as i32
            ));
        }
        out.push_str(&format!(
            "], translation=[{:.4}, {:.4}, {:.4}])",
            self.translation.x, self.translation.y, self.translation.z
        ));
        out
    }
}

impl fmt::Display for SymmetryOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_repr())
    }
}

#[derive(Clone, Debug)]
pub struct SymmetryDataset {
    pub operations: Vec<SymmetryOperation>,
    pub point_group: Vec<Mat3>,
    pub equivalent_atoms: Vec<usize>,
    pub independent_atoms: Vec<usize>,
    pub tolerance: f64,
}

impl SymmetryDataset {
    pub fn order(&self) -> usize {
        self.operations.len()
    }

    pub fn summary(&self) -> String {
        format!(
            "{} operations, point group of order {}, {} symmetrically independent atom{} of {}",
            self.operations.len(),
            self.point_group.len(),
            self.independent_atoms.len(),
            if self.independent_atoms.len() == 1 { "" } else { "s" },
            self.equivalent_atoms.len()
        )
    }
}

/// Unimodular LLL/Gauss lattice basis reduction returning `(reduced_matrix, U)`
/// where `reduced_matrix = U * matrix` and `|det(U)| = 1`.
fn unimodular_reduce_lattice(matrix: Mat3) -> (Mat3, Mat3) {
    let mut m = matrix;
    let mut u = Mat3::identity();
    for _ in 0..200 {
        let mut changed = false;
        // Sort rows by squared length
        for (p, q) in [(0, 1), (1, 2), (0, 1)] {
            if m.row(p).norm2() > m.row(q).norm2() + 1e-12 {
                for col in 0..3 {
                    let tmp = m[(p, col)];
                    m[(p, col)] = m[(q, col)];
                    m[(q, col)] = tmp;
                    let tu = u[(p, col)];
                    u[(p, col)] = u[(q, col)];
                    u[(q, col)] = tu;
                }
                changed = true;
            }
        }
        // Size-reduce longer rows against shorter rows
        for target in 1..3 {
            for src in 0..target {
                let s = m.row(src);
                let s2 = s.norm2();
                if s2 < 1e-15 {
                    continue;
                }
                let mu = (dot(m.row(target), s) / s2).round();
                if mu.abs() >= 0.5 {
                    for col in 0..3 {
                        m[(target, col)] -= mu * m[(src, col)];
                        u[(target, col)] -= mu * u[(src, col)];
                    }
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (m, u)
}

pub fn lattice_point_group(cell: &Cell, tolerance: f64) -> Result<Vec<Mat3>> {
    if !cell.is_invertible() {
        return Err(FastAtomsError::phonon(
            "the lattice point group needs a cell that spans three dimensions",
        ));
    }

    // Reduce the basis first so arbitrarily skewed cells and high-aspect-ratio
    // 2D slabs/nanowires have small integer bounds on the two shortest axes,
    // and solve the longest axis analytically in O(1) via orthogonality.
    let (red_mat, u_mat) = unimodular_reduce_lattice(*cell.matrix());
    let u_inv = u_mat.inverse();
    let red_cell = Cell::new(red_mat, cell.pbc());
    let metric = red_mat * red_mat.transposed();
    let inv_red = *red_cell.inverse_matrix();

    // Order axes by ascending length: search rows order[0] and order[1],
    // then solve row order[2] analytically (eliminates c/a vacuum crash!).
    let lens = [red_mat.row(0).norm(), red_mat.row(1).norm(), red_mat.row(2).norm()];
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| lens[a].total_cmp(&lens[b]));
    let (i0, i1, i2) = (order[0], order[1], order[2]);

    let recip_norms = [
        inv_red.col(0).norm(),
        inv_red.col(1).norm(),
        inv_red.col(2).norm(),
    ];

    // Dimensionally consistent metric tolerance (Å²): Δ(a·b) ~ 2 * tol * max_len.
    let max_len = lens[i2].max(1.0);
    let metric_tol = (2.0 * tolerance * max_len).max(tolerance * (metric[(0, 0)] + metric[(1, 1)] + metric[(2, 2)]) * 1e-2).max(1e-7);

    let mut candidates: [Vec<Vec3>; 2] = [Vec::new(), Vec::new()];
    for (slot, &row_idx) in [i0, i1].iter().enumerate() {
        let row_len = lens[row_idx];
        let b0 = ((row_len * recip_norms[0] + 1e-6).ceil() as i32).clamp(1, 24);
        let b1 = ((row_len * recip_norms[1] + 1e-6).ceil() as i32).clamp(1, 24);
        let b2 = ((row_len * recip_norms[2] + 1e-6).ceil() as i32).clamp(1, 24);
        let row_tol = (2.0 * tolerance * row_len.max(1.0)).max(metric_tol);
        for a in -b0..=b0 {
            for b in -b1..=b1 {
                for c in -b2..=b2 {
                    if a == 0 && b == 0 && c == 0 {
                        continue;
                    }
                    let w = Vec3::new(a as f64, b as f64, c as f64);
                    let length2 = dot(w * metric, w);
                    if (length2 - metric[(row_idx, row_idx)]).abs() <= row_tol {
                        candidates[slot].push(w);
                    }
                }
            }
        }
    }

    // Build orthonormal frame (e1, e2, e3) from the two shortest basis vectors a_{i0}, a_{i1}
    // and extract invariant coordinates (c1, c2, c3) of the third basis vector a_{i2}.
    let a0 = red_mat.row(i0);
    let a1 = red_mat.row(i1);
    let a2 = red_mat.row(i2);
    let e1 = a0.normalized();
    let e2 = (a1 - e1 * dot(a1, e1)).normalized();
    let e3 = e1.cross(e2);
    let c1 = dot(a2, e1);
    let c2 = dot(a2, e2);
    let c3 = dot(a2, e3);

    let mut group_red: Vec<Mat3> = Vec::new();
    let mut seen_keys: std::collections::HashSet<[i32; 9]> = std::collections::HashSet::new();

    for &w0 in &candidates[0] {
        let g0 = w0 * metric;
        let v0 = w0 * red_mat;
        let u1 = v0.normalized();
        for &w1 in &candidates[1] {
            if (dot(g0, w1) - metric[(i0, i1)]).abs() > metric_tol {
                continue;
            }
            let v1 = w1 * red_mat;
            let u2_raw = v1 - u1 * dot(v1, u1);
            if u2_raw.norm2() < 1e-12 {
                continue;
            }
            let u2 = u2_raw.normalized();
            let u3 = u1.cross(u2);

            // Solve the third rotated basis vector in closed form (+c3 proper, -c3 improper).
            for sign in [1.0f64, -1.0f64] {
                let v2 = u1 * c1 + u2 * c2 + u3 * (sign * c3);
                let w2_real = v2 * inv_red;
                let w2 = Vec3::new(
                    w2_real.x.round_ties_even(),
                    w2_real.y.round_ties_even(),
                    w2_real.z.round_ties_even(),
                );
                let v2_int = w2 * red_mat;
                if (v2_int - v2).norm() > (2.0 * tolerance).max(1e-5) {
                    continue;
                }
                let mut rows = [Vec3::default(); 3];
                rows[i0] = w0;
                rows[i1] = w1;
                rows[i2] = w2;
                let w_red = Mat3::from_rows(rows[0], rows[1], rows[2]);
                if (w_red.determinant().abs() - 1.0).abs() > 1e-3 {
                    continue;
                }
                let check_m = w_red * metric * w_red.transposed();
                let mut ok = true;
                for k in 0..9 {
                    if (check_m.m[k] - metric.m[k]).abs() > metric_tol {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                // Transform back to caller's basis: W_orig = U^{-1} * W_red * U.
                let w_orig_raw = u_inv * w_red * u_mat;
                let mut key = [0i32; 9];
                let mut w_orig = Mat3::default();
                let mut integral = true;
                for k in 0..9 {
                    let r = w_orig_raw.m[k].round_ties_even();
                    if (w_orig_raw.m[k] - r).abs() > 1e-4 {
                        integral = false;
                        break;
                    }
                    key[k] = r as i32;
                    w_orig.m[k] = r;
                }
                if integral && seen_keys.insert(key) {
                    group_red.push(w_orig);
                }
            }
        }
    }
    Ok(group_red)
}

pub fn find_symmetry(atoms: &Atoms, tolerance: f64) -> Result<SymmetryDataset> {
    if atoms.empty() {
        return Err(FastAtomsError::phonon(
            "cannot find the symmetry of an empty structure",
        ));
    }
    if !atoms.cell().is_invertible() {
        return Err(FastAtomsError::phonon(
            "finding the symmetry needs a cell that spans three dimensions",
        ));
    }

    let cell = atoms.cell();
    let matrix = *cell.matrix();
    let inverse = *cell.inverse_matrix();
    let count = atoms.size();

    let mut scaled = Vec::with_capacity(count);
    let mut species = Vec::with_capacity(count);
    for i in 0..count {
        scaled.push(wrap_vec3(cell.scaled(atoms.position(i))));
        species.push(atoms.number(i));
    }
    let index = PositionIndex::new(&scaled, &species, cell, tolerance);

    let mut by_species: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (i, &z) in species.iter().enumerate() {
        by_species.entry(z).or_default().push(i);
    }
    let rarest = by_species
        .values()
        .min_by_key(|members| members.len())
        .expect("atoms is non-empty");
    let reference = rarest[0];

    let mut operations = Vec::new();
    let mut rotated = vec![Vec3::default(); count];
    for rotation in lattice_point_group(cell, tolerance)? {
        for i in 0..count {
            rotated[i] = scaled[i] * rotation;
        }
        for &target in rarest {
            let translation = wrap_vec3(scaled[target] - rotated[reference]);
            let mut map = vec![0usize; count];
            let mut seen = vec![false; count];
            let mut matches = true;
            for i in 0..count {
                if let Some(image) = index.find(rotated[i] + translation, species[i]) {
                    if seen[image] {
                        matches = false;
                        break;
                    }
                    seen[image] = true;
                    map[i] = image;
                } else {
                    matches = false;
                    break;
                }
            }
            if !matches {
                continue;
            }
            operations.push(SymmetryOperation {
                rotation,
                translation,
                cartesian_rotation: inverse * rotation * matrix,
                atom_map: map,
            });
        }
    }

    if operations.is_empty() {
        return Err(FastAtomsError::phonon(
            "no symmetry operations found, not even the identity; the structure and its cell are inconsistent at the requested tolerance",
        ));
    }

    let mut point_group: Vec<Mat3> = Vec::new();
    for op in &operations {
        if !point_group.iter().any(|known| *known == op.rotation) {
            point_group.push(op.rotation);
        }
    }

    let mut parent: Vec<usize> = (0..count).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for op in &operations {
        for i in 0..count {
            let a = root(&mut parent, i);
            let b = root(&mut parent, op.atom_map[i]);
            if a != b {
                parent[a.max(b)] = a.min(b);
            }
        }
    }

    let mut equivalent_atoms = Vec::with_capacity(count);
    for i in 0..count {
        equivalent_atoms.push(root(&mut parent, i));
    }
    let mut independent_atoms = Vec::new();
    for (i, &rep) in equivalent_atoms.iter().enumerate() {
        if rep == i {
            independent_atoms.push(i);
        }
    }

    Ok(SymmetryDataset {
        operations,
        point_group,
        equivalent_atoms,
        independent_atoms,
        tolerance,
    })
}

pub fn site_symmetry(symmetry: &SymmetryDataset, atom: usize) -> Vec<SymmetryOperation> {
    symmetry
        .operations
        .iter()
        .filter(|op| atom < op.atom_map.len() && op.atom_map[atom] == atom)
        .cloned()
        .collect()
}

pub fn mapping_operation<'a>(
    symmetry: &'a SymmetryDataset,
    from: usize,
    to: usize,
) -> Option<&'a SymmetryOperation> {
    symmetry
        .operations
        .iter()
        .find(|op| from < op.atom_map.len() && op.atom_map[from] == to)
}
