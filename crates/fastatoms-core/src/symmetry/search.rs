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
    bins: i32,
    buckets: Vec<Vec<usize>>,
}

impl<'a> PositionIndex<'a> {
    fn new(scaled: &'a [Vec3], species: &'a [i32], cell: &'a Cell, tolerance: f64) -> Self {
        let mut bins = ((scaled.len() as f64).cbrt() as i32 * 2).max(1);
        let heights = cell.heights();
        for k in 0..3 {
            let width = heights[k] / (bins as f64);
            if width < 10.0 * tolerance {
                bins = ((heights[k] / (10.0 * tolerance)) as i32).max(1);
            }
        }
        let total = (bins as usize) * (bins as usize) * (bins as usize);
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

    fn coordinate(&self, value: f64) -> i32 {
        ((value * (self.bins as f64)) as i32).clamp(0, self.bins - 1)
    }

    fn fold_bin(&self, value: i32) -> i32 {
        value.rem_euclid(self.bins)
    }

    fn index_of(&self, x: i32, y: i32, z: i32) -> usize {
        ((x * self.bins + y) * self.bins + z) as usize
    }

    fn bucket_of(&self, v: Vec3) -> usize {
        self.index_of(
            self.coordinate(v.x),
            self.coordinate(v.y),
            self.coordinate(v.z),
        )
    }

    fn find(&self, position: Vec3, species: i32) -> Option<usize> {
        let folded = wrap_vec3(position);
        let bx = self.coordinate(folded.x);
        let by = self.coordinate(folded.y);
        let bz = self.coordinate(folded.z);

        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let bucket = self.index_of(
                        self.fold_bin(bx + dx),
                        self.fold_bin(by + dy),
                        self.fold_bin(bz + dz),
                    );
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

pub fn lattice_point_group(cell: &Cell, tolerance: f64) -> Result<Vec<Mat3>> {
    if !cell.is_invertible() {
        return Err(FastAtomsError::phonon(
            "the lattice point group needs a cell that spans three dimensions",
        ));
    }

    let matrix = *cell.matrix();
    let metric = matrix * matrix.transposed();
    let inverse = *cell.inverse_matrix();

    let lengths = cell.lengths();
    let longest = lengths.x.max(lengths.y).max(lengths.z);
    let mut bound = [0i32; 3];
    for k in 0..3 {
        let reciprocal = inverse.col(k).norm();
        bound[k] = ((longest * reciprocal + 1e-9).ceil() as i32).max(1);
        if bound[k] > 12 {
            return Err(FastAtomsError::phonon(format!(
                "the cell is too skewed for a symmetry search; reduce it first (the search bound came out as {})",
                bound[k]
            )));
        }
    }

    let scale = (metric[(0, 0)] + metric[(1, 1)] + metric[(2, 2)]).max(1.0);
    let metric_tolerance = tolerance * scale;

    let mut candidates: [Vec<Vec3>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for i in 0..3 {
        for a in -bound[0]..=bound[0] {
            for b in -bound[1]..=bound[1] {
                for c in -bound[2]..=bound[2] {
                    let w = Vec3::new(a as f64, b as f64, c as f64);
                    let length2 = dot(w * metric, w);
                    if (length2 - metric[(i, i)]).abs() <= metric_tolerance {
                        candidates[i].push(w);
                    }
                }
            }
        }
    }

    let mut group = Vec::new();
    for &w0 in &candidates[0] {
        let g0 = w0 * metric;
        for &w1 in &candidates[1] {
            if (dot(g0, w1) - metric[(0, 1)]).abs() > metric_tolerance {
                continue;
            }
            let g1 = w1 * metric;
            for &w2 in &candidates[2] {
                if (dot(g0, w2) - metric[(0, 2)]).abs() > metric_tolerance
                    || (dot(g1, w2) - metric[(1, 2)]).abs() > metric_tolerance
                {
                    continue;
                }
                group.push(Mat3::from_rows(w0, w1, w2));
            }
        }
    }
    Ok(group)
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
            let mut matches = true;
            for i in 0..count {
                if let Some(image) = index.find(rotated[i] + translation, species[i]) {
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
