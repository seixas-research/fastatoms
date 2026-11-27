pub mod supercell {
    use std::collections::BTreeMap;
    use std::fmt;

    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::vec3::{Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};

    fn require_integer(value: f64, what: &str) -> Result<i32> {
        let rounded = value.round_ties_even();
        if (value - rounded).abs() > 1e-8 {
            return Err(FastAtomsError::phonon(format!(
                "{} must be integer valued, got {}",
                what, value
            )));
        }
        Ok(rounded as i32)
    }

    fn wrap01(value: f64) -> f64 {
        let mut folded = value - value.floor();
        if folded > 1.0 - 1e-9 {
            folded = 0.0;
        }
        folded
    }

    #[derive(Clone, Debug)]
    pub struct SupercellMap {
        pub atoms: Atoms,
        pub transformation: Mat3,
        pub unit_cell_size: usize,
        pub cell_count: usize,
        pub unit_cell_index: Vec<usize>,
        pub lattice_point: Vec<[i32; 3]>,
        pub lattice_translation: Vec<Vec3>,
    }

    impl SupercellMap {
        pub fn size(&self) -> usize {
            self.atoms.size()
        }

        pub fn to_string_repr(&self) -> String {
            format!(
                "SupercellMap({} atoms, {} cells of {})",
                self.atoms.size(),
                self.cell_count,
                self.unit_cell_size
            )
        }
    }

    impl fmt::Display for SupercellMap {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    pub fn make_supercell(unit_cell: &Atoms, transformation: &Mat3) -> Result<SupercellMap> {
        if unit_cell.empty() {
            return Err(FastAtomsError::phonon(
                "cannot build a supercell of an empty structure",
            ));
        }
        if !unit_cell.cell().is_invertible() {
            return Err(FastAtomsError::phonon(
                "a supercell needs a unit cell that spans three dimensions",
            ));
        }

        let mut p = [[0i32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                p[i][j] = require_integer(transformation[(i, j)], "the supercell matrix")?;
            }
        }

        let determinant = transformation.determinant();
        let cells = require_integer(determinant, "the supercell determinant")?;
        if cells <= 0 {
            return Err(FastAtomsError::phonon(format!(
                "the supercell matrix must have a positive determinant, got {}",
                cells
            )));
        }

        let unit_cell_size = unit_cell.size();
        let cell_count = cells as usize;
        let unit_matrix = *unit_cell.cell().matrix();
        let super_matrix = *transformation * unit_matrix;
        let inverse_transformation = transformation.inverse();

        let mut bound = 1i32;
        for i in 0..3 {
            let mut row_sum = 0i32;
            for j in 0..3 {
                row_sum += p[j][i].abs();
            }
            bound = bound.max(row_sum);
        }

        let mut found: BTreeMap<[i64; 3], [i32; 3]> = BTreeMap::new();
        for i in -bound..=bound {
            for j in -bound..=bound {
                for k in -bound..=bound {
                    let n = Vec3::new(i as f64, j as f64, k as f64);
                    let s = n * inverse_transformation;
                    let folded = Vec3::new(wrap01(s.x), wrap01(s.y), wrap01(s.z));
                    let key = [
                        (folded.x * 1e7).round() as i64,
                        (folded.y * 1e7).round() as i64,
                        (folded.z * 1e7).round() as i64,
                    ];
                    let triple = [i, j, k];
                    found
                        .entry(key)
                        .and_modify(|current| {
                            let existing =
                                current[0] * current[0] + current[1] * current[1] + current[2] * current[2];
                            let candidate = i * i + j * j + k * k;
                            if candidate < existing {
                                *current = triple;
                            }
                        })
                        .or_insert(triple);
                }
            }
        }

        if found.len() != cell_count {
            return Err(FastAtomsError::phonon(format!(
                "found {} lattice points but the supercell matrix has determinant {}; the matrix is probably not a valid sublattice",
                found.len(),
                cells
            )));
        }

        let mut translations = Vec::with_capacity(cell_count);
        translations.push([0, 0, 0]);
        for triple in found.values() {
            if triple[0] != 0 || triple[1] != 0 || triple[2] != 0 {
                translations.push(*triple);
            }
        }
        if translations.len() != cell_count {
            return Err(FastAtomsError::phonon(
                "the zero translation was not among the supercell lattice points",
            ));
        }

        let total = cell_count * unit_cell_size;
        let mut numbers = Vec::with_capacity(total);
        let mut positions = Vec::with_capacity(3 * total);
        let mut unit_cell_index = Vec::with_capacity(total);
        let mut lattice_point = Vec::with_capacity(total);
        let mut lattice_translation = Vec::with_capacity(total);

        for n in translations {
            let shift = unit_matrix.row(0) * (n[0] as f64)
                + unit_matrix.row(1) * (n[1] as f64)
                + unit_matrix.row(2) * (n[2] as f64);
            for atom in 0..unit_cell_size {
                let position = unit_cell.position(atom) + shift;
                numbers.push(unit_cell.number(atom));
                positions.push(position.x);
                positions.push(position.y);
                positions.push(position.z);
                unit_cell_index.push(atom);
                lattice_point.push(n);
                lattice_translation.push(shift);
            }
        }

        let cell = Cell::new(super_matrix, unit_cell.cell().pbc());
        let mut atoms = Atoms::new(numbers, positions, cell)?;
        if unit_cell.has_masses() {
            let unit_masses = unit_cell.masses();
            let masses: Vec<f64> = unit_cell_index.iter().map(|&idx| unit_masses[idx]).collect();
            atoms.set_masses(&masses)?;
        }

        Ok(SupercellMap {
            atoms,
            transformation: *transformation,
            unit_cell_size,
            cell_count,
            unit_cell_index,
            lattice_point,
            lattice_translation,
        })
    }

    pub fn make_supercell_diagonal(
        unit_cell: &Atoms,
        n1: i32,
        n2: i32,
        n3: i32,
    ) -> Result<SupercellMap> {
        if n1 < 1 || n2 < 1 || n3 < 1 {
            return Err(FastAtomsError::phonon(
                "supercell repetitions must all be at least 1",
            ));
        }
        make_supercell(unit_cell, &Mat3::diagonal(n1 as f64, n2 as f64, n3 as f64))
    }
}

pub mod symmetry {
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
}

pub mod eigen {
    use std::fmt;
    use std::ops::{Index, IndexMut};

    use num_complex::Complex64;

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct ComplexMatrix {
        n: usize,
        data: Vec<Complex64>,
    }

    impl ComplexMatrix {
        pub fn new(n: usize) -> Self {
            Self {
                n,
                data: vec![Complex64::new(0.0, 0.0); n * n],
            }
        }

        pub fn identity(n: usize) -> Self {
            let mut out = Self::new(n);
            for k in 0..n {
                out[(k, k)] = Complex64::new(1.0, 0.0);
            }
            out
        }

        pub fn size(&self) -> usize {
            self.n
        }

        pub fn empty(&self) -> bool {
            self.n == 0
        }

        pub fn data(&self) -> &[Complex64] {
            &self.data
        }

        pub fn data_mut(&mut self) -> &mut [Complex64] {
            &mut self.data
        }

        pub fn hermitize(&mut self) {
            let n = self.n;
            for i in 0..n {
                self.data[i * n + i] = Complex64::new(self.data[i * n + i].re, 0.0);
                for j in (i + 1)..n {
                    let average =
                        0.5 * (self.data[i * n + j] + self.data[j * n + i].conj());
                    self.data[i * n + j] = average;
                    self.data[j * n + i] = average.conj();
                }
            }
        }

        pub fn hermiticity_error(&self) -> f64 {
            let n = self.n;
            let mut largest = 0.0f64;
            for i in 0..n {
                largest = largest.max(self.data[i * n + i].im.abs());
                for j in (i + 1)..n {
                    let diff = (self.data[i * n + j] - self.data[j * n + i].conj()).norm();
                    largest = largest.max(diff);
                }
            }
            largest
        }

        pub fn to_string_repr(&self) -> String {
            format!("ComplexMatrix({}x{})", self.n, self.n)
        }
    }

    impl fmt::Display for ComplexMatrix {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    impl Index<(usize, usize)> for ComplexMatrix {
        type Output = Complex64;
        #[inline(always)]
        fn index(&self, (i, j): (usize, usize)) -> &Self::Output {
            &self.data[i * self.n + j]
        }
    }

    impl IndexMut<(usize, usize)> for ComplexMatrix {
        #[inline(always)]
        fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut Self::Output {
            &mut self.data[i * self.n + j]
        }
    }

    #[derive(Clone, Debug)]
    pub struct HermitianEigen {
        pub values: Vec<f64>,
        pub vectors: ComplexMatrix,
        pub sweeps: i32,
        pub converged: bool,
    }

    pub fn hermitian_eigen(
        matrix: &ComplexMatrix,
        tolerance: f64,
        max_sweeps: i32,
    ) -> HermitianEigen {
        let n = matrix.size();
        let mut result = HermitianEigen {
            values: vec![0.0; n],
            vectors: ComplexMatrix::identity(n),
            sweeps: 0,
            converged: false,
        };
        if n == 0 {
            result.converged = true;
            return result;
        }

        let mut a = matrix.clone();
        a.hermitize();

        let mut scale = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                scale = scale.max(a[(i, j)].norm());
            }
        }
        if scale == 0.0 {
            result.converged = true;
            return result;
        }
        let threshold = tolerance * scale;

        for sweep in 1..=max_sweeps {
            result.sweeps = sweep;

            let mut off_diagonal = 0.0f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    off_diagonal = off_diagonal.max(a[(p, q)].norm());
                }
            }
            if off_diagonal <= threshold {
                result.converged = true;
                break;
            }

            for p in 0..n {
                for q in (p + 1)..n {
                    let z = a[(p, q)];
                    let magnitude = z.norm();
                    if magnitude <= threshold * 1e-3 {
                        continue;
                    }

                    let phase = z / magnitude;
                    let app = a[(p, p)].re;
                    let aqq = a[(q, q)].re;

                    let tau = 0.5 * (app - aqq) / magnitude;
                    let t = (if tau >= 0.0 { 1.0 } else { -1.0 })
                        / (tau.abs() + (1.0 + tau * tau).sqrt());
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    for k in 0..n {
                        if k == p || k == q {
                            continue;
                        }
                        let akp = a[(k, p)];
                        let akq = a[(k, q)];
                        let new_kp = c * akp + s * phase.conj() * akq;
                        let new_kq = -s * phase * akp + c * akq;
                        a[(k, p)] = new_kp;
                        a[(p, k)] = new_kp.conj();
                        a[(k, q)] = new_kq;
                        a[(q, k)] = new_kq.conj();
                    }

                    a[(p, p)] = Complex64::new(app + t * magnitude, 0.0);
                    a[(q, q)] = Complex64::new(aqq - t * magnitude, 0.0);
                    a[(p, q)] = Complex64::new(0.0, 0.0);
                    a[(q, p)] = Complex64::new(0.0, 0.0);

                    for k in 0..n {
                        let vkp = result.vectors[(k, p)];
                        let vkq = result.vectors[(k, q)];
                        result.vectors[(k, p)] = c * vkp + s * phase.conj() * vkq;
                        result.vectors[(k, q)] = -s * phase * vkp + c * vkq;
                    }
                }
            }
        }

        for k in 0..n {
            result.values[k] = a[(k, k)].re;
        }

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| result.values[i].total_cmp(&result.values[j]));

        let mut sorted_values = vec![0.0; n];
        let mut sorted_vectors = ComplexMatrix::new(n);
        for k in 0..n {
            sorted_values[k] = result.values[order[k]];
            for row in 0..n {
                sorted_vectors[(row, k)] = result.vectors[(row, order[k])];
            }
        }
        result.values = sorted_values;
        result.vectors = sorted_vectors;
        result
    }

    pub fn hermitian_eigen_default(matrix: &ComplexMatrix) -> HermitianEigen {
        hermitian_eigen(matrix, 1e-12, 60)
    }
}

pub mod force_constants {
    use std::fmt;

    use crate::core::vec3::Mat3;

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct ForceConstants {
        rows: usize,
        columns: usize,
        blocks: Vec<Mat3>,
    }

    impl ForceConstants {
        pub fn new(rows: usize, columns: usize) -> Self {
            Self {
                rows,
                columns,
                blocks: vec![Mat3::default(); rows * columns],
            }
        }

        pub fn rows(&self) -> usize {
            self.rows
        }

        pub fn columns(&self) -> usize {
            self.columns
        }

        pub fn empty(&self) -> bool {
            self.blocks.is_empty()
        }

        pub fn block(&self, i: usize, j: usize) -> &Mat3 {
            &self.blocks[i * self.columns + j]
        }

        pub fn block_mut(&mut self, i: usize, j: usize) -> &mut Mat3 {
            &mut self.blocks[i * self.columns + j]
        }

        pub fn blocks(&self) -> &[Mat3] {
            &self.blocks
        }

        pub fn get(&self, i: usize, a: usize, j: usize, b: usize) -> f64 {
            self.block(i, j)[(a, b)]
        }

        pub fn set(&mut self, i: usize, a: usize, j: usize, b: usize, value: f64) {
            self.block_mut(i, j)[(a, b)] = value;
        }

        pub fn apply_acoustic_sum_rule(&mut self) {
            for i in 0..self.rows {
                let mut sum = Mat3::default();
                for j in 0..self.columns {
                    let blk = self.block(i, j);
                    for k in 0..9 {
                        sum.m[k] += blk.m[k];
                    }
                }
                let diag = self.block_mut(i, i);
                for k in 0..9 {
                    diag.m[k] -= sum.m[k];
                }
            }
        }

        pub fn acoustic_sum_violation(&self) -> f64 {
            let mut largest = 0.0f64;
            for i in 0..self.rows {
                let mut sum = Mat3::default();
                for j in 0..self.columns {
                    let blk = self.block(i, j);
                    for k in 0..9 {
                        sum.m[k] += blk.m[k];
                    }
                }
                for value in sum.m {
                    largest = largest.max(value.abs());
                }
            }
            largest
        }

        pub fn to_array(&self) -> Vec<f64> {
            let mut out = vec![0.0; 9 * self.rows * self.columns];
            let stride = 3 * self.columns;
            for i in 0..self.rows {
                for j in 0..self.columns {
                    let value = self.block(i, j);
                    for a in 0..3 {
                        for b in 0..3 {
                            out[(3 * i + a) * stride + 3 * j + b] = value[(a, b)];
                        }
                    }
                }
            }
            out
        }

        pub fn to_string_repr(&self) -> String {
            format!("ForceConstants({}x{})", 3 * self.rows, 3 * self.columns)
        }
    }

    impl fmt::Display for ForceConstants {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }
}

pub mod phonons;

pub use eigen::*;
pub use force_constants::*;
pub use phonons::*;
pub use supercell::*;
pub use symmetry::*;
