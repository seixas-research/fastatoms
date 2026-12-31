pub mod ibz;
pub mod ita_table;
pub mod magnetic;
pub mod molecular;
pub mod search;
pub mod spin_group;
pub mod subperiodic;
pub use ibz::*;
pub use ita_table::*;
pub use molecular::*;
pub use search::*;
pub use subperiodic::*;

pub mod pointgroup {
    use std::fmt;

    use once_cell::sync::Lazy;

    use crate::core::vec3::Mat3;
    use crate::error::{FastAtomsError, Result};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum CrystalSystem {
        Triclinic,
        Monoclinic,
        Orthorhombic,
        Tetragonal,
        Trigonal,
        Hexagonal,
        Cubic,
    }

    pub fn crystal_system_name(system: CrystalSystem) -> &'static str {
        match system {
            CrystalSystem::Triclinic => "triclinic",
            CrystalSystem::Monoclinic => "monoclinic",
            CrystalSystem::Orthorhombic => "orthorhombic",
            CrystalSystem::Tetragonal => "tetragonal",
            CrystalSystem::Trigonal => "trigonal",
            CrystalSystem::Hexagonal => "hexagonal",
            CrystalSystem::Cubic => "cubic",
        }
    }

    #[repr(usize)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum RotationType {
        Identity = 0,
        Two = 1,
        Three = 2,
        Four = 3,
        Six = 4,
        Inversion = 5,
        Mirror = 6,
        BarThree = 7,
        BarFour = 8,
        BarSix = 9,
    }

    pub type RotationCounts = [i32; 10];

    fn determinant_and_trace(rotation: &Mat3) -> (i32, i32) {
        let determinant = rotation.determinant();
        let trace = rotation[(0, 0)] + rotation[(1, 1)] + rotation[(2, 2)];
        (
            determinant.round_ties_even() as i32,
            trace.round_ties_even() as i32,
        )
    }

    pub fn classify_rotation(rotation: &Mat3) -> Result<RotationType> {
        let (determinant, trace) = determinant_and_trace(rotation);
        match (determinant, trace) {
            (1, 3) => Ok(RotationType::Identity),
            (1, -1) => Ok(RotationType::Two),
            (1, 0) => Ok(RotationType::Three),
            (1, 1) => Ok(RotationType::Four),
            (1, 2) => Ok(RotationType::Six),
            (-1, -3) => Ok(RotationType::Inversion),
            (-1, 1) => Ok(RotationType::Mirror),
            (-1, 0) => Ok(RotationType::BarThree),
            (-1, -1) => Ok(RotationType::BarFour),
            (-1, -2) => Ok(RotationType::BarSix),
            _ => Err(FastAtomsError::symmetry(format!(
                "a matrix with determinant {} and trace {} is not a crystallographic rotation",
                determinant, trace
            ))),
        }
    }

    pub fn rotation_order(rtype: RotationType) -> i32 {
        match rtype {
            RotationType::Identity => 1,
            RotationType::Two => 2,
            RotationType::Three => 3,
            RotationType::Four => 4,
            RotationType::Six => 6,
            RotationType::Inversion => -1,
            RotationType::Mirror => -2,
            RotationType::BarThree => -3,
            RotationType::BarFour => -4,
            RotationType::BarSix => -6,
        }
    }

    pub fn rotation_type_name(rtype: RotationType) -> &'static str {
        match rtype {
            RotationType::Identity => "1",
            RotationType::Two => "2",
            RotationType::Three => "3",
            RotationType::Four => "4",
            RotationType::Six => "6",
            RotationType::Inversion => "-1",
            RotationType::Mirror => "m",
            RotationType::BarThree => "-3",
            RotationType::BarFour => "-4",
            RotationType::BarSix => "-6",
        }
    }

    struct Entry {
        symbol: &'static str,
        schoenflies: &'static str,
        system: CrystalSystem,
        counts: RotationCounts,
    }

    const TABLE: [Entry; 32] = [
        // triclinic
        Entry { symbol: "1",     schoenflies: "C1",  system: CrystalSystem::Triclinic,    counts: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
        Entry { symbol: "-1",    schoenflies: "Ci",  system: CrystalSystem::Triclinic,    counts: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0] },
        // monoclinic
        Entry { symbol: "2",     schoenflies: "C2",  system: CrystalSystem::Monoclinic,   counts: [1, 1, 0, 0, 0, 0, 0, 0, 0, 0] },
        Entry { symbol: "m",     schoenflies: "Cs",  system: CrystalSystem::Monoclinic,   counts: [1, 0, 0, 0, 0, 0, 1, 0, 0, 0] },
        Entry { symbol: "2/m",   schoenflies: "C2h", system: CrystalSystem::Monoclinic,   counts: [1, 1, 0, 0, 0, 1, 1, 0, 0, 0] },
        // orthorhombic
        Entry { symbol: "222",   schoenflies: "D2",  system: CrystalSystem::Orthorhombic, counts: [1, 3, 0, 0, 0, 0, 0, 0, 0, 0] },
        Entry { symbol: "mm2",   schoenflies: "C2v", system: CrystalSystem::Orthorhombic, counts: [1, 1, 0, 0, 0, 0, 2, 0, 0, 0] },
        Entry { symbol: "mmm",   schoenflies: "D2h", system: CrystalSystem::Orthorhombic, counts: [1, 3, 0, 0, 0, 1, 3, 0, 0, 0] },
        // tetragonal
        Entry { symbol: "4",     schoenflies: "C4",  system: CrystalSystem::Tetragonal,   counts: [1, 1, 0, 2, 0, 0, 0, 0, 0, 0] },
        Entry { symbol: "-4",    schoenflies: "S4",  system: CrystalSystem::Tetragonal,   counts: [1, 1, 0, 0, 0, 0, 0, 0, 2, 0] },
        Entry { symbol: "4/m",   schoenflies: "C4h", system: CrystalSystem::Tetragonal,   counts: [1, 1, 0, 2, 0, 1, 1, 0, 2, 0] },
        Entry { symbol: "422",   schoenflies: "D4",  system: CrystalSystem::Tetragonal,   counts: [1, 5, 0, 2, 0, 0, 0, 0, 0, 0] },
        Entry { symbol: "4mm",   schoenflies: "C4v", system: CrystalSystem::Tetragonal,   counts: [1, 1, 0, 2, 0, 0, 4, 0, 0, 0] },
        Entry { symbol: "-42m",  schoenflies: "D2d", system: CrystalSystem::Tetragonal,   counts: [1, 3, 0, 0, 0, 0, 2, 0, 2, 0] },
        Entry { symbol: "4/mmm", schoenflies: "D4h", system: CrystalSystem::Tetragonal,   counts: [1, 5, 0, 2, 0, 1, 5, 0, 2, 0] },
        // trigonal
        Entry { symbol: "3",     schoenflies: "C3",  system: CrystalSystem::Trigonal,     counts: [1, 0, 2, 0, 0, 0, 0, 0, 0, 0] },
        Entry { symbol: "-3",    schoenflies: "C3i", system: CrystalSystem::Trigonal,     counts: [1, 0, 2, 0, 0, 1, 0, 2, 0, 0] },
        Entry { symbol: "32",    schoenflies: "D3",  system: CrystalSystem::Trigonal,     counts: [1, 3, 2, 0, 0, 0, 0, 0, 0, 0] },
        Entry { symbol: "3m",    schoenflies: "C3v", system: CrystalSystem::Trigonal,     counts: [1, 0, 2, 0, 0, 0, 3, 0, 0, 0] },
        Entry { symbol: "-3m",   schoenflies: "D3d", system: CrystalSystem::Trigonal,     counts: [1, 3, 2, 0, 0, 1, 3, 2, 0, 0] },
        // hexagonal
        Entry { symbol: "6",     schoenflies: "C6",  system: CrystalSystem::Hexagonal,    counts: [1, 1, 2, 0, 2, 0, 0, 0, 0, 0] },
        Entry { symbol: "-6",    schoenflies: "C3h", system: CrystalSystem::Hexagonal,    counts: [1, 0, 2, 0, 0, 0, 1, 0, 0, 2] },
        Entry { symbol: "6/m",   schoenflies: "C6h", system: CrystalSystem::Hexagonal,    counts: [1, 1, 2, 0, 2, 1, 1, 2, 0, 2] },
        Entry { symbol: "622",   schoenflies: "D6",  system: CrystalSystem::Hexagonal,    counts: [1, 7, 2, 0, 2, 0, 0, 0, 0, 0] },
        Entry { symbol: "6mm",   schoenflies: "C6v", system: CrystalSystem::Hexagonal,    counts: [1, 1, 2, 0, 2, 0, 6, 0, 0, 0] },
        Entry { symbol: "-6m2",  schoenflies: "D3h", system: CrystalSystem::Hexagonal,    counts: [1, 3, 2, 0, 0, 0, 4, 0, 0, 2] },
        Entry { symbol: "6/mmm", schoenflies: "D6h", system: CrystalSystem::Hexagonal,    counts: [1, 7, 2, 0, 2, 1, 7, 2, 0, 2] },
        // cubic
        Entry { symbol: "23",    schoenflies: "T",   system: CrystalSystem::Cubic,        counts: [1, 3, 8, 0, 0, 0, 0, 0, 0, 0] },
        Entry { symbol: "m-3",   schoenflies: "Th",  system: CrystalSystem::Cubic,        counts: [1, 3, 8, 0, 0, 1, 3, 8, 0, 0] },
        Entry { symbol: "432",   schoenflies: "O",   system: CrystalSystem::Cubic,        counts: [1, 9, 8, 6, 0, 0, 0, 0, 0, 0] },
        Entry { symbol: "-43m",  schoenflies: "Td",  system: CrystalSystem::Cubic,        counts: [1, 3, 8, 0, 0, 0, 6, 0, 6, 0] },
        Entry { symbol: "m-3m",  schoenflies: "Oh",  system: CrystalSystem::Cubic,        counts: [1, 9, 8, 6, 0, 1, 9, 8, 6, 0] },
    ];

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct PointGroup {
        pub symbol: String,
        pub schoenflies: String,
        pub order: i32,
        pub system: CrystalSystem,
        pub centrosymmetric: bool,
        pub enantiomorphic: bool,
    }

    impl PointGroup {
        pub fn to_string_repr(&self) -> String {
            format!(
                "{} ({}, {}, order {})",
                self.symbol,
                self.schoenflies,
                crystal_system_name(self.system),
                self.order
            )
        }
    }

    impl fmt::Display for PointGroup {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    fn from_entry(entry: &Entry) -> PointGroup {
        let order: i32 = entry.counts.iter().sum();
        let centrosymmetric = entry.counts[RotationType::Inversion as usize] > 0;
        let enantiomorphic = entry.counts[5..10].iter().all(|&c| c == 0);
        PointGroup {
            symbol: entry.symbol.to_string(),
            schoenflies: entry.schoenflies.to_string(),
            order,
            system: entry.system,
            centrosymmetric,
            enantiomorphic,
        }
    }

    fn matrix_key(m: &Mat3) -> [i64; 9] {
        let mut key = [0i64; 9];
        for k in 0..9 {
            key[k] = (m.m[k] * 1e6).round() as i64;
        }
        key
    }

    pub fn count_rotations(rotations: &[Mat3]) -> Result<RotationCounts> {
        let mut counts = [0i32; 10];
        let mut seen: Vec<[i64; 9]> = Vec::new();
        for r in rotations {
            let key = matrix_key(r);
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            let rtype = classify_rotation(r)?;
            counts[rtype as usize] += 1;
        }
        Ok(counts)
    }

    pub fn identify_point_group(rotations: &[Mat3]) -> Result<PointGroup> {
        if rotations.is_empty() {
            return Err(FastAtomsError::symmetry(
                "a point group needs at least the identity",
            ));
        }
        let counts = count_rotations(rotations)?;
        for entry in &TABLE {
            if entry.counts == counts {
                return Ok(from_entry(entry));
            }
        }
        let order: i32 = counts.iter().sum();
        Err(FastAtomsError::symmetry(format!(
            "these {} rotations are not one of the thirty-two crystallographic point groups; the tolerance may be admitting operations that are not really there",
            order
        )))
    }

    static GROUPS: Lazy<Vec<PointGroup>> =
        Lazy::new(|| TABLE.iter().map(from_entry).collect());

    pub fn crystallographic_point_groups() -> &'static [PointGroup] {
        &GROUPS
    }
}

pub mod standardize {
    use std::f64::consts::PI;
    use std::fmt;

    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::vec3::{cross, dot, Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};
    use crate::symmetry::search::{find_symmetry, SymmetryDataset};
    use crate::symmetry::pointgroup::{
        classify_rotation, crystal_system_name, identify_point_group, rotation_order,
        CrystalSystem, PointGroup, RotationType,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Centring {
        P,
        A,
        B,
        C,
        I,
        F,
        R,
    }

    pub fn centring_letter(centring: Centring) -> char {
        match centring {
            Centring::P => 'P',
            Centring::A => 'A',
            Centring::B => 'B',
            Centring::C => 'C',
            Centring::I => 'I',
            Centring::F => 'F',
            Centring::R => 'R',
        }
    }

    pub fn centring_multiplicity(centring: Centring) -> i32 {
        match centring {
            Centring::P => 1,
            Centring::A | Centring::B | Centring::C | Centring::I => 2,
            Centring::R => 3,
            Centring::F => 4,
        }
    }

    pub fn centring_vectors(centring: Centring) -> Vec<Vec3> {
        match centring {
            Centring::P => Vec::new(),
            Centring::A => vec![Vec3::new(0.0, 0.5, 0.5)],
            Centring::B => vec![Vec3::new(0.5, 0.0, 0.5)],
            Centring::C => vec![Vec3::new(0.5, 0.5, 0.0)],
            Centring::I => vec![Vec3::new(0.5, 0.5, 0.5)],
            Centring::F => vec![
                Vec3::new(0.0, 0.5, 0.5),
                Vec3::new(0.5, 0.0, 0.5),
                Vec3::new(0.5, 0.5, 0.0),
            ],
            Centring::R => vec![
                Vec3::new(2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                Vec3::new(1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0),
            ],
        }
    }

    #[derive(Clone, Debug)]
    pub struct CellAnalysis {
        pub point_group: PointGroup,
        pub system: CrystalSystem,
        pub centring: Centring,
        pub primitive_atoms: usize,
        pub conventional_atoms: usize,
        pub input_multiplicity: i32,
        pub to_primitive: Mat3,
        pub to_conventional: Mat3,
        pub conventional_cell: Mat3,
        pub tolerance: f64,
    }

    impl CellAnalysis {
        pub fn to_string_repr(&self) -> String {
            format!(
                "CellAnalysis({}, {}, {}-centred, {} atoms primitive, {} conventional)",
                self.point_group.symbol,
                crystal_system_name(self.system),
                centring_letter(self.centring),
                self.primitive_atoms,
                self.conventional_atoms
            )
        }
    }

    impl fmt::Display for CellAnalysis {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    fn wrap_tol(mut value: f64, eps: f64) -> f64 {
        value -= value.floor();
        if value > 1.0 - eps || value < eps {
            0.0
        } else {
            value
        }
    }

    fn wrap_vec_tol(v: Vec3, eps: f64) -> Vec3 {
        Vec3::new(
            wrap_tol(v.x, eps),
            wrap_tol(v.y, eps),
            wrap_tol(v.z, eps),
        )
    }

    fn hermite_normal_form(mut rows: Vec<[i64; 3]>) -> Result<Mat3> {
        let mut basis = [[0i64; 3]; 3];
        let mut placed = 0usize;

        for column in 0..3 {
            if placed >= 3 {
                break;
            }
            loop {
                let mut pivot = rows.len();
                for (k, row) in rows.iter().enumerate() {
                    if row[column] != 0
                        && (pivot == rows.len() || row[column].abs() < rows[pivot][column].abs())
                    {
                        pivot = k;
                    }
                }
                if pivot == rows.len() {
                    break;
                }
                let mut reduced = false;
                let pivot_row = rows[pivot];
                for k in 0..rows.len() {
                    if k == pivot || rows[k][column] == 0 {
                        continue;
                    }
                    let factor = rows[k][column] / pivot_row[column];
                    for c in 0..3 {
                        rows[k][c] -= factor * pivot_row[c];
                    }
                    if rows[k][column] != 0 {
                        reduced = true;
                    }
                }
                if !reduced {
                    let mut p = pivot_row;
                    if p[column] < 0 {
                        for c in 0..3 {
                            p[c] = -p[c];
                        }
                    }
                    // Reduce entries above pivot in this column into [0, p[column]).
                    for prev in 0..placed {
                        let q = basis[prev][column].div_euclid(p[column]);
                        if q != 0 {
                            for c in 0..3 {
                                basis[prev][c] -= q * p[c];
                            }
                        }
                    }
                    basis[placed] = p;
                    placed += 1;
                    rows.remove(pivot);
                    break;
                }
            }
        }
        if placed != 3 {
            return Err(FastAtomsError::symmetry(
                "the translations do not span three dimensions",
            ));
        }

        let mut out = Mat3::default();
        for r in 0..3 {
            for c in 0..3 {
                out[(r, c)] = basis[r][c] as f64;
            }
        }
        Ok(out)
    }

    pub(crate) fn translation_basis(dataset: &SymmetryDataset) -> Result<Mat3> {
        let mut pure = vec![Vec3::new(0.0, 0.0, 0.0)];
        for op in &dataset.operations {
            if op.is_pure_translation(1e-8) {
                let t = wrap_vec_tol(op.translation, 1e-8);
                if t.norm() > 1e-8 {
                    pure.push(t);
                }
            }
        }
        let n = pure.len() as i64;
        let nf = n as f64;

        let mut rows = Vec::with_capacity(pure.len() + 3);
        for t in pure {
            rows.push([
                (t.x * nf).round() as i64,
                (t.y * nf).round() as i64,
                (t.z * nf).round() as i64,
            ]);
        }
        rows.push([n, 0, 0]);
        rows.push([0, n, 0]);
        rows.push([0, 0, n]);

        let mut basis = hermite_normal_form(rows)?;
        for v in &mut basis.m {
            *v /= nf;
        }
        Ok(basis)
    }

    fn lattice_points(cell: Mat3, radius: f64) -> Vec<Vec3> {
        let wrapper = Cell::new(cell, [true, true, true]);
        let widths = wrapper.heights();
        let nx = (radius / widths.x).ceil() as i32 + 1;
        let ny = (radius / widths.y).ceil() as i32 + 1;
        let nz = (radius / widths.z).ceil() as i32 + 1;

        let mut out = Vec::new();
        for i in -nx..=nx {
            for j in -ny..=ny {
                for k in -nz..=nz {
                    if i == 0 && j == 0 && k == 0 {
                        continue;
                    }
                    let p = Vec3::new(i as f64, j as f64, k as f64) * cell;
                    if p.norm() <= radius {
                        out.push(p);
                    }
                }
            }
        }
        out.sort_by(|a, b| a.norm().total_cmp(&b.norm()));
        out
    }

    fn shortest_along(points: &[Vec3], direction: Vec3, tolerance: f64) -> Vec3 {
        let length = direction.norm();
        if !(length > 0.0) {
            return Vec3::default();
        }
        let unit = direction / length;
        for &p in points {
            let along = p.x * unit.x + p.y * unit.y + p.z * unit.z;
            let perp = p - unit * along;
            if perp.norm() < tolerance && along > 0.0 {
                return p;
            }
        }
        Vec3::default()
    }

    fn rotation_axis(rotation: Mat3, order: i32) -> Vec3 {
        let mut proper = rotation;
        if order < 0 {
            for v in &mut proper.m {
                *v = -*v;
            }
        }
        let turns = order.abs();

        let mut projector = Mat3::identity();
        let mut power = Mat3::identity();
        for _ in 1..turns {
            power = power * proper;
            for c in 0..9 {
                projector.m[c] += power.m[c];
            }
        }
        let mut best = Vec3::default();
        for c in 0..3 {
            let column = projector.col(c);
            if column.norm() > best.norm() {
                best = column;
            }
        }
        let length = best.norm();
        if length > 1e-9 {
            best / length
        } else {
            best
        }
    }

    fn rebuild(atoms: &Atoms, basis: Mat3, tolerance: f64) -> Result<Atoms> {
        let new_matrix = basis * *atoms.cell().matrix();
        let new_cell = Cell::new(new_matrix, [true, true, true]);
        let inverse = *new_cell.inverse_matrix();

        let ratio = (new_matrix.determinant() / atoms.cell().volume()).abs();
        let reach = (ratio.max(1.0).cbrt().ceil() as i32) + 1;

        let mut symbols = Vec::new();
        let mut scaled = Vec::new();
        let mut kept: Vec<Vec3> = Vec::new();

        let already_there = |kept: &[Vec3], fractional: Vec3| -> bool {
            kept.iter().any(|&other| {
                let mut diff = fractional - other;
                diff = Vec3::new(
                    diff.x - diff.x.round(),
                    diff.y - diff.y.round(),
                    diff.z - diff.z.round(),
                );
                (diff * new_matrix).norm() < tolerance
            })
        };

        let old_matrix = *atoms.cell().matrix();
        for i in 0..atoms.size() {
            let pos_i = atoms.position(i);
            let sym_i = atoms.symbol(i)?;
            for ix in -reach..=reach {
                for iy in -reach..=reach {
                    for iz in -reach..=reach {
                        let shift = Vec3::new(ix as f64, iy as f64, iz as f64) * old_matrix;
                        let position = pos_i + shift;
                        let fractional = wrap_vec_tol(position * inverse, 1e-6);
                        if already_there(&kept, fractional) {
                            continue;
                        }
                        kept.push(fractional);
                        symbols.push(sym_i.clone());
                        scaled.push(fractional.x);
                        scaled.push(fractional.y);
                        scaled.push(fractional.z);
                    }
                }
            }
        }

        let mut out = Atoms::from_symbols(&symbols, vec![0.0; 3 * symbols.len()], new_cell)?;
        out.set_scaled_positions(&scaled)?;
        out.set_pbc([true, true, true]);
        Ok(out)
    }

    fn axes_of_order(cartesian: &[Mat3], order: i32) -> Result<Vec<Vec3>> {
        let mut axes: Vec<Vec3> = Vec::new();
        for r in cartesian {
            let rtype = classify_rotation(r)?;
            if rotation_order(rtype) != order {
                continue;
            }
            let axis = rotation_axis(*r, order);
            if axis.norm() < 0.5 {
                continue;
            }
            let known = axes
                .iter()
                .any(|&other| (dot(axis, other).abs() - 1.0).abs() < 1e-6);
            if !known {
                axes.push(axis);
            }
        }
        Ok(axes)
    }

    fn mirror_normals(cartesian: &[Mat3]) -> Result<Vec<Vec3>> {
        let mut normals: Vec<Vec3> = Vec::new();
        for r in cartesian {
            if classify_rotation(r)? != RotationType::Mirror {
                continue;
            }
            let mut negated = *r;
            for v in &mut negated.m {
                *v = -*v;
            }
            let axis = rotation_axis(negated, 2);
            let known = normals
                .iter()
                .any(|&other| (dot(axis, other).abs() - 1.0).abs() < 1e-6);
            if !known && axis.norm() > 0.5 {
                normals.push(axis);
            }
        }
        Ok(normals)
    }

    pub fn niggli_reduce(atoms: &Atoms, tolerance: f64) -> Result<Atoms> {
        if !atoms.cell().is_invertible() {
            return Err(FastAtomsError::symmetry(
                "Niggli reduction needs a cell that spans three dimensions",
            ));
        }

        let mut cell = *atoms.cell().matrix();
        let mut transform = Mat3::identity();

        let scale = cell.determinant().abs().cbrt();
        let eps = 1e-9 * scale * scale;

        let apply = |cell: &mut Mat3, transform: &mut Mat3, op: Mat3| {
            *cell = op * *cell;
            *transform = op * *transform;
        };
        let swap_rows = |cell: &mut Mat3, transform: &mut Mat3, i: usize, j: usize| {
            let mut op = Mat3::default();
            let other = 3 - i - j;
            op[(i, j)] = 1.0;
            op[(j, i)] = 1.0;
            op[(other, other)] = -1.0;
            apply(cell, transform, op);
        };

        let mut changed = true;
        for _ in 0..1000 {
            if !changed {
                break;
            }
            changed = false;
            let a = cell.row(0);
            let b = cell.row(1);
            let c = cell.row(2);
            let cap_a = dot(a, a);
            let cap_b = dot(b, b);
            let cap_c = dot(c, c);
            let xi = 2.0 * dot(b, c);
            let eta = 2.0 * dot(a, c);
            let zeta = 2.0 * dot(a, b);

            if cap_a > cap_b + eps {
                swap_rows(&mut cell, &mut transform, 0, 1);
                changed = true;
                continue;
            }
            if cap_b > cap_c + eps {
                swap_rows(&mut cell, &mut transform, 1, 2);
                changed = true;
                continue;
            }

            let negatives =
                (if xi < -eps { 1 } else { 0 })
                    + (if eta < -eps { 1 } else { 0 })
                    + (if zeta < -eps { 1 } else { 0 });
            let zeros = (if xi.abs() <= eps { 1 } else { 0 })
                + (if eta.abs() <= eps { 1 } else { 0 })
                + (if zeta.abs() <= eps { 1 } else { 0 });
            let want_positive = zeros == 0 && negatives % 2 == 0;
            // Krivy–Gruber Steps 3 & 4: Type I requires all 3 > 0; Type II (including
            // any zero dot product) requires all 3 <= 0.
            let wrong = if want_positive {
                negatives > 0
            } else {
                xi > eps || eta > eps || zeta > eps
            };
            if wrong {
                let mut s = [1.0f64; 3];
                if want_positive {
                    if eta < -eps && zeta < -eps {
                        s[0] = -1.0;
                    }
                    if xi < -eps && zeta < -eps {
                        s[1] = -1.0;
                    }
                    if xi < -eps && eta < -eps {
                        s[2] = -1.0;
                    }
                } else {
                    // Type II: flip signs to make xi, eta, zeta all <= 0 while keeping det = +1.
                    let mut p = [1i32; 3];
                    let mut zero_idx = None;
                    if xi > eps {
                        p[0] = -1;
                    } else if xi.abs() <= eps {
                        zero_idx = Some(0);
                    }
                    if eta > eps {
                        p[1] = -1;
                    } else if eta.abs() <= eps {
                        zero_idx = Some(1);
                    }
                    if zeta > eps {
                        p[2] = -1;
                    } else if zeta.abs() <= eps {
                        zero_idx = Some(2);
                    }
                    if p[0] * p[1] * p[2] < 0 {
                        if let Some(zi) = zero_idx {
                            p[zi] = -1;
                        }
                    }
                    // For row signs (sx, sy, sz): xi' = sy*sz*xi, eta' = sx*sz*eta, zeta' = sx*sy*zeta.
                    // Setting sx = p[1]*p[2], sy = p[0]*p[2], sz = p[0]*p[1] achieves sx*sy*sz = 1
                    // and transforms (xi, eta, zeta) by (p[0], p[1], p[2]) when p[0]*p[1]*p[2] == 1!
                    if p[0] * p[1] * p[2] == 1 {
                        s[0] = (p[1] * p[2]) as f64;
                        s[1] = (p[0] * p[2]) as f64;
                        s[2] = (p[0] * p[1]) as f64;
                    }
                }
                let flip = Mat3::diagonal(s[0], s[1], s[2]);
                if (flip.determinant() - 1.0).abs() < 1e-9
                    && (s[0] < 0.0 || s[1] < 0.0 || s[2] < 0.0)
                {
                    apply(&mut cell, &mut transform, flip);
                    changed = true;
                    continue;
                }
            }

            let shorten = |cell: &mut Mat3,
                           transform: &mut Mat3,
                           target: usize,
                           source: usize,
                           numerator: f64,
                           denominator: f64|
             -> bool {
                let factor = (numerator / denominator).round();
                if factor.abs() < 0.5 {
                    return false;
                }
                let mut op = Mat3::identity();
                op[(target, source)] = -factor;
                apply(cell, transform, op);
                true
            };
            if xi.abs() > cap_b + eps
                && shorten(&mut cell, &mut transform, 2, 1, xi, 2.0 * cap_b)
            {
                changed = true;
                continue;
            }
            if eta.abs() > cap_a + eps
                && shorten(&mut cell, &mut transform, 2, 0, eta, 2.0 * cap_a)
            {
                changed = true;
                continue;
            }
            if zeta.abs() > cap_a + eps
                && shorten(&mut cell, &mut transform, 1, 0, zeta, 2.0 * cap_a)
            {
                changed = true;
                continue;
            }

            if xi + eta + zeta + cap_a + cap_b < -eps {
                let mut op = Mat3::identity();
                op[(2, 0)] = 1.0;
                op[(2, 1)] = 1.0;
                apply(&mut cell, &mut transform, op);
                changed = true;
                continue;
            }
        }

        if transform.determinant() < 0.0 {
            apply(&mut cell, &mut transform, Mat3::diagonal(-1.0, -1.0, -1.0));
        }
        rebuild(atoms, transform, tolerance)
    }

    fn conventional_axes(
        lattice: Mat3,
        cartesian: &[Mat3],
        system: CrystalSystem,
        tolerance: f64,
    ) -> Result<Mat3> {
        let scale = lattice.determinant().abs().cbrt();
        let max_len = (0..3)
            .map(|r| lattice.row(r).norm())
            .fold(0.0f64, f64::max);
        let radius = (6.0 * scale).max(1.5 * max_len);
        let points = lattice_points(lattice, radius);
        let straight = tolerance + 1e-6 * scale;

        let shortest = |direction: Vec3| -> Result<Vec3> {
            let found = shortest_along(&points, direction, straight);
            if found.norm() < 1e-9 {
                return Err(FastAtomsError::symmetry(
                    "no lattice vector lies along a required symmetry direction; the tolerance may be too loose for this cell",
                ));
            }
            Ok(found)
        };
        let shortest_perpendicular = |axis: Vec3| -> Result<Vec3> {
            for &p in &points {
                if dot(p, axis).abs() < straight {
                    return Ok(p);
                }
            }
            Err(FastAtomsError::symmetry(
                "no lattice vector lies perpendicular to the principal axis",
            ))
        };

        match system {
            CrystalSystem::Cubic => {
                let mut axes = axes_of_order(cartesian, 4)?;
                if axes.len() < 3 {
                    axes = axes_of_order(cartesian, 2)?;
                }
                if axes.len() < 3 {
                    return Err(FastAtomsError::symmetry(
                        "a cubic point group must have three principal axes",
                    ));
                }
                Ok(Mat3::from_rows(
                    shortest(axes[0])?,
                    shortest(axes[1])?,
                    shortest(axes[2])?,
                ))
            }
            CrystalSystem::Tetragonal => {
                let mut principal = axes_of_order(cartesian, 4)?;
                if principal.is_empty() {
                    principal = axes_of_order(cartesian, -4)?;
                }
                if principal.is_empty() {
                    return Err(FastAtomsError::symmetry(
                        "a tetragonal point group must have a four-fold axis",
                    ));
                }
                let c = shortest(principal[0])?;
                let a = shortest_perpendicular(principal[0])?;
                let unit_c = c / c.norm();
                let b = cross(unit_c, a);
                Ok(Mat3::from_rows(a, b, c))
            }
            CrystalSystem::Hexagonal | CrystalSystem::Trigonal => {
                let mut principal = axes_of_order(cartesian, 6)?;
                if principal.is_empty() {
                    principal = axes_of_order(cartesian, -6)?;
                }
                if principal.is_empty() {
                    principal = axes_of_order(cartesian, 3)?;
                }
                if principal.is_empty() {
                    principal = axes_of_order(cartesian, -3)?;
                }
                if principal.is_empty() {
                    return Err(FastAtomsError::symmetry(
                        "a hexagonal or trigonal point group must have a three- or six-fold axis",
                    ));
                }
                let c = shortest(principal[0])?;
                let a = shortest_perpendicular(principal[0])?;
                let unit_c = c / c.norm();
                let angle = 2.0 * PI / 3.0;
                let perp = cross(unit_c, a);
                let b = a * angle.cos() + perp * angle.sin();
                Ok(Mat3::from_rows(a, b, c))
            }
            CrystalSystem::Orthorhombic => {
                let mut axes = axes_of_order(cartesian, 2)?;
                if axes.len() < 3 {
                    for normal in mirror_normals(cartesian)? {
                        let known = axes
                            .iter()
                            .any(|&other| (dot(normal, other).abs() - 1.0).abs() < 1e-6);
                        if !known {
                            axes.push(normal);
                        }
                    }
                }
                if axes.len() < 3 {
                    return Err(FastAtomsError::symmetry(
                        "an orthorhombic point group must have three axes",
                    ));
                }
                Ok(Mat3::from_rows(
                    shortest(axes[0])?,
                    shortest(axes[1])?,
                    shortest(axes[2])?,
                ))
            }
            CrystalSystem::Monoclinic => {
                let mut unique = axes_of_order(cartesian, 2)?;
                if unique.is_empty() {
                    unique = mirror_normals(cartesian)?;
                }
                if unique.is_empty() {
                    return Err(FastAtomsError::symmetry(
                        "a monoclinic point group must have a unique axis",
                    ));
                }
                let b = shortest(unique[0])?;
                let mut plane: Vec<Vec3> = Vec::new();
                for &p in &points {
                    if dot(p, unique[0]).abs() > straight {
                        continue;
                    }
                    let parallel = plane
                        .iter()
                        .any(|&other| cross(p, other).norm() < straight);
                    if !parallel {
                        plane.push(p);
                    }
                    if plane.len() == 2 {
                        break;
                    }
                }
                if plane.len() < 2 {
                    return Err(FastAtomsError::symmetry(
                        "the plane perpendicular to the unique axis is not spanned",
                    ));
                }
                Ok(Mat3::from_rows(plane[0], b, plane[1]))
            }
            CrystalSystem::Triclinic => Ok(lattice),
        }
    }

    pub fn analyse_cell(atoms: &Atoms, tolerance: f64) -> Result<CellAnalysis> {
        if atoms.empty() || !atoms.cell().is_invertible() {
            return Err(FastAtomsError::symmetry(
                "analysing a cell needs atoms and a cell that spans three dimensions",
            ));
        }
        let given = find_symmetry(atoms, tolerance)?;
        let primitive_basis = translation_basis(&given)?;
        let input_multiplicity = (1.0 / primitive_basis.determinant().abs()).round() as i32;

        let primitive = rebuild(atoms, primitive_basis, tolerance)?;
        let primitive_atoms = primitive.size();

        let dataset = if input_multiplicity == 1 {
            given
        } else {
            find_symmetry(&primitive, tolerance)?
        };
        let point_group = identify_point_group(&dataset.point_group)?;
        let system = point_group.system;

        let cartesian: Vec<Mat3> = dataset
            .operations
            .iter()
            .map(|op| op.cartesian_rotation)
            .collect();

        let mut conventional = if system == CrystalSystem::Triclinic {
            *niggli_reduce(&primitive, tolerance)?.cell().matrix()
        } else {
            conventional_axes(*primitive.cell().matrix(), &cartesian, system, tolerance)?
        };
        if conventional.determinant() < 0.0 {
            for k in 6..9 {
                conventional.m[k] = -conventional.m[k];
            }
        }
        let to_conventional = conventional * *atoms.cell().inverse_matrix();

        let multiplicity =
            (conventional.determinant().abs() / primitive.cell().volume().abs()).round() as i32;
        let conventional_atoms = primitive.size() * (multiplicity as usize);

        let is_lattice_vector = |fractional: Vec3| -> bool {
            let cartesian_vector = fractional * conventional;
            let in_primitive = cartesian_vector * *primitive.cell().inverse_matrix();
            let rounded = Vec3::new(
                in_primitive.x - in_primitive.x.round(),
                in_primitive.y - in_primitive.y.round(),
                in_primitive.z - in_primitive.z.round(),
            );
            (rounded * *primitive.cell().matrix()).norm() < tolerance
        };

        let mut centring = Centring::P;
        for candidate in [
            Centring::F,
            Centring::R,
            Centring::I,
            Centring::C,
            Centring::A,
            Centring::B,
        ] {
            if centring_multiplicity(candidate) != multiplicity {
                continue;
            }
            if centring_vectors(candidate)
                .into_iter()
                .all(is_lattice_vector)
            {
                centring = candidate;
                break;
            }
            // Handle reverse rhombohedral setting ((1/3,2/3,1/3), (2/3,1/3,2/3)):
            // flip a -> -a, b -> -b (det = +1) to canonicalize to obverse R.
            if candidate == Centring::R {
                let reverse_vecs = [
                    Vec3::new(1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0),
                    Vec3::new(2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0),
                ];
                if reverse_vecs.into_iter().all(is_lattice_vector) {
                    for k in 0..6 {
                        conventional.m[k] = -conventional.m[k];
                    }
                    centring = Centring::R;
                    break;
                }
            }
        }

        Ok(CellAnalysis {
            point_group,
            system,
            centring,
            primitive_atoms,
            conventional_atoms,
            input_multiplicity,
            to_primitive: primitive_basis,
            to_conventional,
            conventional_cell: conventional,
            tolerance,
        })
    }

    pub fn primitive_cell(atoms: &Atoms, tolerance: f64) -> Result<Atoms> {
        if atoms.empty() || !atoms.cell().is_invertible() {
            return Err(FastAtomsError::symmetry(
                "reducing a cell needs atoms and a cell that spans three dimensions",
            ));
        }
        let dataset = find_symmetry(atoms, tolerance)?;
        rebuild(atoms, translation_basis(&dataset)?, tolerance)
    }

    pub fn conventional_cell(atoms: &Atoms, tolerance: f64) -> Result<Atoms> {
        let analysis = analyse_cell(atoms, tolerance)?;
        rebuild(atoms, analysis.to_conventional, tolerance)
    }
}

pub mod spacegroup {
    use std::collections::BTreeMap;
    use std::fmt;

    use once_cell::sync::Lazy;

    use crate::core::atoms::Atoms;
    use crate::core::vec3::{cross, dot, Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};
    use crate::symmetry::search::site_symmetry;
    use crate::symmetry::pointgroup::{
        classify_rotation, crystal_system_name, identify_point_group, rotation_order,
        CrystalSystem, PointGroup, RotationType,
    };
    use crate::symmetry::standardize::{
        analyse_cell, centring_letter, centring_vectors, primitive_cell, Centring,
    };

    pub use crate::symmetry::search::{
        find_symmetry, lattice_point_group, SymmetryDataset, SymmetryOperation,
    };

    const SYMBOLS: [&str; 230] = [
        "P1", "P-1", "P2", "P2_1",
        "C2", "Pm", "Pc", "Cm",
        "Cc", "P2/m", "P2_1/m", "C2/m",
        "P2/c", "P2_1/c", "C2/c", "P222",
        "P222_1", "P2_12_12", "P2_12_12_1", "C222_1",
        "C222", "F222", "I222", "I2_12_12_1",
        "Pmm2", "Pmc2_1", "Pcc2", "Pma2",
        "Pca2_1", "Pnc2", "Pmn2_1", "Pba2",
        "Pna2_1", "Pnn2", "Cmm2", "Cmc2_1",
        "Ccc2", "Amm2", "Aem2", "Ama2",
        "Aea2", "Fmm2", "Fdd2", "Imm2",
        "Iba2", "Ima2", "Pmmm", "Pnnn",
        "Pccm", "Pban", "Pmma", "Pnna",
        "Pmna", "Pcca", "Pbam", "Pccn",
        "Pbcm", "Pnnm", "Pmmn", "Pbcn",
        "Pbca", "Pnma", "Cmcm", "Cmce",
        "Cmmm", "Cccm", "Cmme", "Ccce",
        "Fmmm", "Fddd", "Immm", "Ibam",
        "Ibca", "Imma", "P4", "P4_1",
        "P4_2", "P4_3", "I4", "I4_1",
        "P-4", "I-4", "P4/m", "P4_2/m",
        "P4/n", "P4_2/n", "I4/m", "I4_1/a",
        "P422", "P42_12", "P4_122", "P4_12_12",
        "P4_222", "P4_22_12", "P4_322", "P4_32_12",
        "I422", "I4_122", "P4mm", "P4bm",
        "P4_2cm", "P4_2nm", "P4cc", "P4nc",
        "P4_2mc", "P4_2bc", "I4mm", "I4cm",
        "I4_1md", "I4_1cd", "P-42m", "P-42c",
        "P-42_1m", "P-42_1c", "P-4m2", "P-4c2",
        "P-4b2", "P-4n2", "I-4m2", "I-4c2",
        "I-42m", "I-42d", "P4/mmm", "P4/mcc",
        "P4/nbm", "P4/nnc", "P4/mbm", "P4/mnc",
        "P4/nmm", "P4/ncc", "P4_2/mmc", "P4_2/mcm",
        "P4_2/nbc", "P4_2/nnm", "P4_2/mbc", "P4_2/mnm",
        "P4_2/nmc", "P4_2/ncm", "I4/mmm", "I4/mcm",
        "I4_1/amd", "I4_1/acd", "P3", "P3_1",
        "P3_2", "R3", "P-3", "R-3",
        "P312", "P321", "P3_112", "P3_121",
        "P3_212", "P3_221", "R32", "P3m1",
        "P31m", "P3c1", "P31c", "R3m",
        "R3c", "P-31m", "P-31c", "P-3m1",
        "P-3c1", "R-3m", "R-3c", "P6",
        "P6_1", "P6_5", "P6_2", "P6_4",
        "P6_3", "P-6", "P6/m", "P6_3/m",
        "P622", "P6_122", "P6_522", "P6_222",
        "P6_422", "P6_322", "P6mm", "P6cc",
        "P6_3cm", "P6_3mc", "P-6m2", "P-6c2",
        "P-62m", "P-62c", "P6/mmm", "P6/mcc",
        "P6_3/mcm", "P6_3/mmc", "P23", "F23",
        "I23", "P2_13", "I2_13", "Pm-3",
        "Pn-3", "Fm-3", "Fd-3", "Im-3",
        "Pa-3", "Ia-3", "P432", "P4_232",
        "F432", "F4_132", "I432", "P4_332",
        "P4_132", "I4_132", "P-43m", "F-43m",
        "I-43m", "P-43n", "F-43c", "I-43d",
        "Pm-3m", "Pn-3n", "Pm-3n", "Pn-3m",
        "Fm-3m", "Fm-3c", "Fd-3m", "Fd-3c",
        "Im-3m", "Ia-3d",
    ];

    static SG_TABLE: Lazy<Vec<(i32, String)>> = Lazy::new(|| {
        SYMBOLS
            .iter()
            .enumerate()
            .map(|(k, &s)| (k as i32 + 1, s.to_string()))
            .collect()
    });

    pub fn space_group_table() -> &'static [(i32, String)] {
        &SG_TABLE
    }

    pub fn space_group_number(hermann_mauguin: &str) -> i32 {
        for (k, &sym) in SYMBOLS.iter().enumerate() {
            if hermann_mauguin == sym {
                return k as i32 + 1;
            }
        }
        0
    }

    pub fn space_group_symbol(number: i32) -> Result<String> {
        if !(1..=230).contains(&number) {
            return Err(FastAtomsError::symmetry(format!(
                "space group numbers run from 1 to 230, not {}",
                number
            )));
        }
        Ok(SYMBOLS[(number - 1) as usize].to_string())
    }

    #[derive(Clone, Debug)]
    pub struct WyckoffPosition {
        pub letter: char,
        pub multiplicity: i32,
        pub site_symmetry: String,
        pub atoms: Vec<usize>,
        pub representative: Vec3,
    }

    impl WyckoffPosition {
        pub fn to_string_repr(&self) -> String {
            format!("{}{} ({})", self.multiplicity, self.letter, self.site_symmetry)
        }
    }

    impl fmt::Display for WyckoffPosition {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    #[derive(Clone, Debug)]
    pub struct SpaceGroup {
        pub number: i32,
        pub hermann_mauguin: String,
        pub hermann_mauguin_full: String,
        pub schoenflies: String,
        pub point_group: PointGroup,
        pub system: CrystalSystem,
        pub centring: Centring,
        pub primitive: Atoms,
        pub operations: Vec<SymmetryOperation>,
        pub wyckoff: Vec<WyckoffPosition>,
        pub primitive_atoms: usize,
        pub conventional_atoms: usize,
        pub tolerance: f64,
    }

    impl SpaceGroup {
        pub fn order(&self) -> usize {
            self.operations.len()
        }

        pub fn to_string_repr(&self) -> String {
            let mut out = format!("SpaceGroup({}", self.hermann_mauguin);
            if self.number > 0 {
                out.push_str(&format!(", No. {}", self.number));
            }
            out.push_str(&format!(
                ", {}, {} operations)",
                self.point_group.symbol,
                self.operations.len()
            ));
            out
        }

        pub fn summary(&self) -> String {
            let mut out = format!("space group : {}", self.hermann_mauguin);
            if self.number > 0 {
                out.push_str(&format!("  (No. {})", self.number));
            }
            out.push_str(&format!(
                "\nfull symbol : {}\nSchoenflies : {}\npoint group : {} ({})\nsystem      : {}, {}-centred\noperations  : {}\natoms       : {} primitive, {} conventional",
                self.hermann_mauguin_full,
                self.schoenflies,
                self.point_group.symbol,
                self.point_group.schoenflies,
                crystal_system_name(self.system),
                centring_letter(self.centring),
                self.operations.len(),
                self.primitive_atoms,
                self.conventional_atoms
            ));
            if !self.wyckoff.is_empty() {
                out.push_str("\nWyckoff     :");
                for pos in &self.wyckoff {
                    out.push(' ');
                    out.push_str(&pos.to_string_repr());
                }
            }
            out
        }
    }

    impl fmt::Display for SpaceGroup {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    fn wrap01(mut value: f64) -> f64 {
        value -= value.floor();
        if value > 1.0 - 1e-9 || value < 1e-9 {
            0.0
        } else {
            value
        }
    }

    fn intrinsic_translation(rotation: Mat3, translation: Vec3) -> Vec3 {
        let mut order = 1;
        let mut power = rotation;
        while order < 6 {
            let mut identity = true;
            for k in 0..9 {
                let expected = if k % 4 == 0 { 1.0 } else { 0.0 };
                if (power.m[k] - expected).abs() > 1e-6 {
                    identity = false;
                }
            }
            if identity {
                break;
            }
            power = power * rotation;
            order += 1;
        }
        let mut sum = translation;
        let mut carried = translation;
        for _ in 1..order {
            carried = carried * rotation;
            sum = sum + carried;
        }
        sum / (order as f64)
    }

    fn axis_direction(rotation: Mat3, rtype: RotationType) -> Vec3 {
        let mut proper = rotation;
        let order = rotation_order(rtype);
        if order < 0 {
            for v in &mut proper.m {
                *v = -*v;
            }
        }
        let turns = if order.abs() == 1 { 1 } else { order.abs() };
        let mut projector = Mat3::identity();
        let mut power = Mat3::identity();
        for _ in 1..turns {
            power = power * proper;
            for c in 0..9 {
                projector.m[c] += power.m[c];
            }
        }
        let mut best = Vec3::default();
        for r in 0..3 {
            let row = projector.row(r);
            if row.norm() > best.norm() {
                best = row;
            }
        }
        best
    }

    fn cyclic_order(order: i32) -> i32 {
        let mag = order.abs();
        if order > 0 {
            mag
        } else if mag % 2 == 0 {
            mag
        } else {
            2 * mag
        }
    }

    fn parallel(a: Vec3, b: Vec3) -> bool {
        let na = a.norm();
        let nb = b.norm();
        if na < 1e-9 || nb < 1e-9 {
            return false;
        }
        cross(a, b).norm() < 1e-6 * na * nb
    }

    struct Directions {
        primary: Vec<Vec3>,
        secondary: Vec<Vec3>,
        tertiary: Vec<Vec3>,
    }

    fn directions_for(system: CrystalSystem) -> Directions {
        match system {
            CrystalSystem::Triclinic => Directions {
                primary: vec![],
                secondary: vec![],
                tertiary: vec![],
            },
            CrystalSystem::Monoclinic => Directions {
                primary: vec![Vec3::new(0.0, 1.0, 0.0)],
                secondary: vec![],
                tertiary: vec![],
            },
            CrystalSystem::Orthorhombic => Directions {
                primary: vec![Vec3::new(1.0, 0.0, 0.0)],
                secondary: vec![Vec3::new(0.0, 1.0, 0.0)],
                tertiary: vec![Vec3::new(0.0, 0.0, 1.0)],
            },
            CrystalSystem::Tetragonal => Directions {
                primary: vec![Vec3::new(0.0, 0.0, 1.0)],
                secondary: vec![Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0)],
                tertiary: vec![Vec3::new(1.0, 1.0, 0.0), Vec3::new(1.0, -1.0, 0.0)],
            },
            CrystalSystem::Trigonal | CrystalSystem::Hexagonal => Directions {
                primary: vec![Vec3::new(0.0, 0.0, 1.0)],
                secondary: vec![
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::new(-1.0, -1.0, 0.0),
                ],
                tertiary: vec![
                    Vec3::new(1.0, -1.0, 0.0),
                    Vec3::new(1.0, 2.0, 0.0),
                    Vec3::new(-2.0, -1.0, 0.0),
                ],
            },
            CrystalSystem::Cubic => Directions {
                primary: vec![
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::new(0.0, 0.0, 1.0),
                ],
                secondary: vec![
                    Vec3::new(1.0, 1.0, 1.0),
                    Vec3::new(1.0, -1.0, -1.0),
                    Vec3::new(-1.0, 1.0, -1.0),
                    Vec3::new(-1.0, -1.0, 1.0),
                ],
                tertiary: vec![
                    Vec3::new(1.0, 1.0, 0.0),
                    Vec3::new(1.0, -1.0, 0.0),
                    Vec3::new(0.0, 1.0, 1.0),
                    Vec3::new(0.0, 1.0, -1.0),
                    Vec3::new(1.0, 0.0, 1.0),
                    Vec3::new(-1.0, 0.0, 1.0),
                ],
            },
        }
    }

    #[derive(Default)]
    struct DirectionSymbols {
        axis: String,
        plane: String,
        axis_order: i32,
    }

    fn screw_index(intrinsic: Vec3, direction: Vec3, order: i32) -> i32 {
        let along = dot(intrinsic, direction) / dot(direction, direction);
        let index = (along * (order as f64)).round() as i32;
        index.rem_euclid(order)
    }

    fn glide_letter(intrinsic: Vec3) -> &'static str {
        let x = intrinsic.x - intrinsic.x.round();
        let y = intrinsic.y - intrinsic.y.round();
        let z = intrinsic.z - intrinsic.z.round();
        let t = Vec3::new(x, y, z);
        if t.norm() < 1e-4 {
            return "m";
        }
        let is_quarter = |v: f64| (v.abs() - 0.25).abs() < 1e-4;
        let quarters =
            (is_quarter(x) as i32) + (is_quarter(y) as i32) + (is_quarter(z) as i32);
        if quarters >= 2 {
            return "d";
        }
        let is_half = |v: f64| (v.abs() - 0.5).abs() < 1e-4;
        let halves = (is_half(x) as i32) + (is_half(y) as i32) + (is_half(z) as i32);
        if halves == 1 {
            if is_half(x) {
                return "a";
            }
            if is_half(y) {
                return "b";
            }
            return "c";
        }
        if halves >= 2 {
            return "n";
        }
        "g"
    }

    fn glide_rank(letter: &str) -> i32 {
        match letter {
            "m" => 0,
            "e" => 1,
            "a" | "b" | "c" => 2,
            "n" => 3,
            "d" => 4,
            _ => 5,
        }
    }

    /// Check whether proper rotation `r_cart` (row-vector convention `v' = v * R`)
    /// is a positive (right-handed counter-clockwise) rotation of `+2π/order`
    /// around `axis_cart` (distinguishes all 11 enantiomorphic space-group pairs!).
    fn is_positive_handed_rotation(r_cart: &Mat3, axis_cart: Vec3, order: i32) -> bool {
        if order <= 2 {
            return true;
        }
        let u = axis_cart.normalized();
        let ref_v = if u.x.abs() < 0.8 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let perp = u.cross(ref_v).normalized();
        let rotated = perp * *r_cart;
        u.dot(perp.cross(rotated)) > 0.0
    }

    fn analyse_direction(
        operations: &[SymmetryOperation],
        family: &[Vec3],
        conventional_cell: &Mat3,
    ) -> Result<DirectionSymbols> {
        let mut out = DirectionSymbols::default();
        let mut best_order = 0i32;
        let mut best_screw = 0i32;
        let mut glides: Vec<&'static str> = Vec::new();

        for &direction in family {
            let dir_cart = direction * *conventional_cell;
            for op in operations {
                let rtype = classify_rotation(&op.rotation)?;
                if rtype == RotationType::Identity || rtype == RotationType::Inversion {
                    continue;
                }
                let axis = axis_direction(op.rotation, rtype);
                if !parallel(axis, direction) {
                    continue;
                }
                let intrinsic = intrinsic_translation(op.rotation, op.translation);
                if rtype == RotationType::Mirror {
                    glides.push(glide_letter(intrinsic));
                    continue;
                }
                let order = rotation_order(rtype);
                if order > 2 && !is_positive_handed_rotation(&op.cartesian_rotation, dir_cart, order) {
                    continue;
                }
                let magnitude = order.abs();
                let screw = if order > 0 {
                    screw_index(intrinsic, direction, magnitude)
                } else {
                    0
                };
                let better = best_order == 0
                    || cyclic_order(order) > cyclic_order(best_order)
                    || (cyclic_order(order) == cyclic_order(best_order) && order > best_order)
                    || (order == best_order && screw < best_screw);
                if better {
                    best_order = order;
                    best_screw = screw;
                }
            }
        }

        if best_order != 0 {
            out.axis_order = best_order;
            if best_order < 0 {
                out.axis = format!("-{}", -best_order);
            } else if best_screw == 0 {
                out.axis = best_order.to_string();
            } else {
                out.axis = format!("{}_{}", best_order, best_screw);
            }
        }
        if !glides.is_empty() {
            glides.sort_unstable();
            glides.dedup();
            let double_glide = glides
                .iter()
                .filter(|&&g| g == "a" || g == "b" || g == "c")
                .count()
                >= 2;
            if double_glide && !glides.contains(&"m") {
                out.plane = "e".to_string();
            } else if let Some(&best) = glides.iter().min_by_key(|&&g| glide_rank(g)) {
                out.plane = best.to_string();
            }
        }
        Ok(out)
    }

    fn combines(symbols: &DirectionSymbols) -> bool {
        symbols.axis_order > 0 && !symbols.axis.is_empty() && !symbols.plane.is_empty()
    }

    fn short_entry(symbols: &DirectionSymbols, keep_both: bool) -> String {
        if symbols.axis.is_empty() && symbols.plane.is_empty() {
            return "1".to_string();
        }
        if keep_both && combines(symbols) {
            return format!("{}/{}", symbols.axis, symbols.plane);
        }
        if symbols.axis_order < 0 {
            return symbols.axis.clone();
        }
        if symbols.plane.is_empty() {
            symbols.axis.clone()
        } else {
            symbols.plane.clone()
        }
    }

    fn full_entry(symbols: &DirectionSymbols) -> String {
        if symbols.axis.is_empty() && symbols.plane.is_empty() {
            return "1".to_string();
        }
        if combines(symbols) {
            return format!("{}/{}", symbols.axis, symbols.plane);
        }
        if symbols.axis_order < 0 {
            return symbols.axis.clone();
        }
        if symbols.plane.is_empty() {
            symbols.axis.clone()
        } else {
            symbols.plane.clone()
        }
    }

    fn point_group_of_symbol(symbol: &str) -> String {
        let bytes = symbol.as_bytes();
        let mut out = String::new();
        let mut k = 1usize;
        while k < bytes.len() {
            let c = bytes[k] as char;
            if c == '_' {
                k += 2;
                continue;
            }
            if matches!(c, 'a' | 'b' | 'c' | 'd' | 'e' | 'n') {
                out.push('m');
            } else {
                out.push(c);
            }
            k += 1;
        }
        // Canonicalize orientation-variant Hermann–Mauguin point group symbols
        // so Schoenflies indexing counts across both settings (e.g. D2d, D3, C3v, D3d, D3h).
        match out.as_str() {
            "-4m2" => "-42m".to_string(),
            "321" => "312".to_string(),
            "31m" => "3m1".to_string(),
            "-3m1" => "-31m".to_string(),
            "-62m" => "-6m2".to_string(),
            _ => out,
        }
    }

    fn build_symbol_for_ops(
        ops: &[SymmetryOperation],
        system: CrystalSystem,
        centring: Centring,
        centrosymmetric: bool,
        conv_cell: &Mat3,
    ) -> Result<(String, String)> {
        let directions = directions_for(system);
        let primary = analyse_direction(ops, &directions.primary, conv_cell)?;
        let secondary = analyse_direction(ops, &directions.secondary, conv_cell)?;
        let tertiary = analyse_direction(ops, &directions.tertiary, conv_cell)?;

        let keep_both = matches!(
            system,
            CrystalSystem::Tetragonal
                | CrystalSystem::Trigonal
                | CrystalSystem::Hexagonal
                | CrystalSystem::Monoclinic
        );

        let mut symbol = centring_letter(centring).to_string();
        let mut full = symbol.clone();

        if system == CrystalSystem::Triclinic {
            symbol.push_str(if centrosymmetric { "-1" } else { "1" });
            full = symbol.clone();
        } else {
            let one = short_entry(&primary, keep_both);
            let mut two = short_entry(&secondary, false);
            let mut three = short_entry(&tertiary, false);

            if two == "1" && three == "1" {
                two.clear();
                three.clear();
            }
            if centring == Centring::R {
                three.clear();
            }
            if system == CrystalSystem::Cubic && three == "1" {
                three.clear();
            }
            symbol.push_str(&one);
            symbol.push_str(&two);
            symbol.push_str(&three);
            full.push(' ');
            full.push_str(&full_entry(&primary));
            full.push(' ');
            full.push_str(&full_entry(&secondary));
            full.push(' ');
            full.push_str(&full_entry(&tertiary));
        }
        Ok((symbol, full))
    }

    fn transform_centring(centring: Centring, perm: &Mat3) -> Centring {
        match centring {
            Centring::P | Centring::I | Centring::F | Centring::R => centring,
            Centring::A | Centring::B | Centring::C => {
                let v = match centring {
                    Centring::A => Vec3::new(0.0, 0.5, 0.5),
                    Centring::B => Vec3::new(0.5, 0.0, 0.5),
                    Centring::C => Vec3::new(0.5, 0.5, 0.0),
                    _ => unreachable!(),
                };
                let tv = v * perm.inverse();
                let hx = (tv.x - tv.x.round()).abs() > 0.25;
                let hy = (tv.y - tv.y.round()).abs() > 0.25;
                let hz = (tv.z - tv.z.round()).abs() > 0.25;
                match (hx, hy, hz) {
                    (false, true, true) => Centring::A,
                    (true, false, true) => Centring::B,
                    (true, true, false) => Centring::C,
                    _ => centring,
                }
            }
        }
    }

    pub fn analyse(atoms: &Atoms, tolerance: f64) -> Result<SpaceGroup> {
        if atoms.empty() || !atoms.cell().is_invertible() {
            return Err(FastAtomsError::symmetry(
                "determining a space group needs atoms and a cell that spans three dimensions",
            ));
        }

        let cell = analyse_cell(atoms, tolerance)?;
        let point_group = cell.point_group.clone();
        let system = cell.system;
        let centring = cell.centring;
        let primitive_atoms = cell.primitive_atoms;
        let conventional_atoms = cell.conventional_atoms;

        let primitive = if cell.input_multiplicity == 1 {
            atoms.clone()
        } else {
            primitive_cell(atoms, tolerance)?
        };
        let dataset = find_symmetry(&primitive, tolerance)?;
        let operations = dataset.operations.clone();

        let p = cell.conventional_cell * *primitive.cell().inverse_matrix();
        let p_inverse = p.inverse();
        let mut cvecs = vec![Vec3::new(0.0, 0.0, 0.0)];
        cvecs.extend(centring_vectors(centring));
        let mut conventional = Vec::with_capacity(operations.len() * cvecs.len());
        for op in &operations {
            let rot = p * op.rotation * p_inverse;
            let t_base = op.translation * p_inverse;
            for &cv in &cvecs {
                let t = Vec3::new(
                    wrap01(t_base.x + cv.x),
                    wrap01(t_base.y + cv.y),
                    wrap01(t_base.z + cv.z),
                );
                let duplicate = conventional.iter().any(|existing: &SymmetryOperation| {
                    (0..9).all(|k| (existing.rotation.m[k] - rot.m[k]).abs() < 1e-4)
                        && (existing.translation - t).norm() < 1e-4
                });
                if !duplicate {
                    let mut moved = op.clone();
                    moved.rotation = rot;
                    moved.translation = t;
                    conventional.push(moved);
                }
            }
        }

        let (mut symbol, mut full) = build_symbol_for_ops(
            &conventional,
            system,
            centring,
            point_group.centrosymmetric,
            &cell.conventional_cell,
        )?;
        let mut number = space_group_number(&symbol);

        // Canonicalize non-standard orthorhombic / monoclinic settings (e.g. Pbnm -> Pnma,
        // P2_1/n -> P2_1/c) by testing standard right-handed basis transformations.
        if number == 0 && matches!(system, CrystalSystem::Orthorhombic | CrystalSystem::Monoclinic) {
            let candidates: Vec<Mat3> = if system == CrystalSystem::Orthorhombic {
                vec![
                    Mat3::new(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0), // b, c, a
                    Mat3::new(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0), // c, a, b
                    Mat3::new(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0), // b, a, -c
                    Mat3::new(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0), // a, c, -b
                    Mat3::new(0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0), // c, b, -a
                ]
            } else {
                // Monoclinic unique-b cell choices (a,b,c) -> (-c,b,a), (a,b,a+c), (a+c,b,-a)
                vec![
                    Mat3::new(0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0),
                    Mat3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
                    Mat3::new(1.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0),
                ]
            };
            for perm in candidates {
                let perm_inv = perm.inverse();
                let new_cell = perm * cell.conventional_cell;
                let new_centring = transform_centring(centring, &perm);
                let new_ops: Vec<SymmetryOperation> = conventional
                    .iter()
                    .map(|op| {
                        let mut m = op.clone();
                        m.rotation = perm * op.rotation * perm_inv;
                        let t = op.translation * perm_inv;
                        m.translation = Vec3::new(wrap01(t.x), wrap01(t.y), wrap01(t.z));
                        m
                    })
                    .collect();
                if let Ok((cand_sym, cand_full)) = build_symbol_for_ops(
                    &new_ops,
                    system,
                    new_centring,
                    point_group.centrosymmetric,
                    &new_cell,
                ) {
                    let cand_num = space_group_number(&cand_sym);
                    if cand_num > 0 {
                        symbol = cand_sym;
                        full = cand_full;
                        number = cand_num;
                        break;
                    }
                }
            }
        }
        let schoenflies = if number > 0 {
            let mut index = 0i32;
            let target_pg = point_group_of_symbol(&symbol);
            for (n, entry) in space_group_table() {
                if point_group_of_symbol(entry) == target_pg {
                    index += 1;
                    if *n == number {
                        break;
                    }
                }
            }
            format!("{}-{}", point_group.schoenflies, index)
        } else {
            point_group.schoenflies.clone()
        };

        let mut orbits: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &rep) in dataset.equivalent_atoms.iter().enumerate() {
            orbits.entry(rep).or_default().push(i);
        }
        let scale = if primitive.empty() {
            1
        } else {
            (conventional_atoms / primitive.size()) as i32
        };

        let mut wyckoff = Vec::with_capacity(orbits.len());
        for (rep, members) in orbits {
            let multiplicity = (members.len() as i32) * scale.max(1);
            let representative =
                primitive.position(rep) * *primitive.cell().inverse_matrix();
            let site: Vec<Mat3> = site_symmetry(&dataset, rep)
                .into_iter()
                .map(|op| op.cartesian_rotation)
                .collect();
            let site_sym = identify_point_group(&site)
                .map(|g| g.symbol)
                .unwrap_or_else(|_| "?".to_string());
            wyckoff.push(WyckoffPosition {
                letter: 'a',
                multiplicity,
                site_symmetry: site_sym,
                atoms: members,
                representative,
            });
        }

        wyckoff.sort_by(|a, b| {
            a.multiplicity
                .cmp(&b.multiplicity)
                .then_with(|| a.atoms[0].cmp(&b.atoms[0]))
        });
        let mut letter = b'a';
        for pos in &mut wyckoff {
            pos.letter = letter as char;
            if letter < b'z' {
                letter += 1;
            }
        }

        Ok(SpaceGroup {
            number,
            hermann_mauguin: symbol,
            hermann_mauguin_full: full,
            schoenflies,
            point_group,
            system,
            centring,
            primitive,
            operations,
            wyckoff,
            primitive_atoms,
            conventional_atoms,
            tolerance,
        })
    }
}

pub use pointgroup::*;
pub use spacegroup::*;
pub use standardize::*;

#[cfg(test)]
mod phase2_symmetry_tests {
    use super::*;
    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::vec3::{Mat3, Vec3};

    fn atoms_from_frac(cell_mat: Mat3, z_num: i32, frac: &[Vec3]) -> Atoms {
        let cell = Cell::new(cell_mat, [true, true, true]);
        let mut numbers = Vec::with_capacity(frac.len());
        let mut positions = Vec::with_capacity(frac.len() * 3);
        for &f in frac {
            let p = f * cell_mat;
            numbers.push(z_num);
            positions.push(p.x);
            positions.push(p.y);
            positions.push(p.z);
        }
        Atoms::new(numbers, positions, cell).unwrap()
    }

    #[test]
    fn enantiomorphic_p41_and_p43_are_distinguished() {
        let cell_mat = Mat3::from_rows(
            Vec3::new(5.0, 0.0, 0.0),
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::new(0.0, 0.0, 7.0),
        );
        let (x, y, z) = (0.17, 0.29, 0.11);
        let frac_41 = [
            Vec3::new(x, y, z),
            Vec3::new(-y + 1.0, x, z + 0.25),
            Vec3::new(-x + 1.0, -y + 1.0, z + 0.50),
            Vec3::new(y, -x + 1.0, z + 0.75),
        ];
        let frac_43 = [
            Vec3::new(x, y, z),
            Vec3::new(-y + 1.0, x, z + 0.75),
            Vec3::new(-x + 1.0, -y + 1.0, z + 0.50),
            Vec3::new(y, -x + 1.0, z + 0.25),
        ];
        let sg_41 = spacegroup::analyse(&atoms_from_frac(cell_mat, 14, &frac_41), 1e-3).unwrap();
        let sg_43 = spacegroup::analyse(&atoms_from_frac(cell_mat, 14, &frac_43), 1e-3).unwrap();
        assert_eq!(sg_41.number, 76, "expected P4_1 (#76), got {} ({})", sg_41.number, sg_41.hermann_mauguin);
        assert_eq!(sg_43.number, 78, "expected P4_3 (#78), got {} ({})", sg_43.number, sg_43.hermann_mauguin);
    }

    #[test]
    fn nonstandard_pbnm_canonicalizes_to_pnma() {
        let cell_mat = Mat3::from_rows(
            Vec3::new(5.4, 0.0, 0.0),
            Vec3::new(0.0, 5.6, 0.0),
            Vec3::new(0.0, 0.0, 7.8),
        );
        let (x, y, z): (f64, f64, f64) = (0.13, 0.21, 0.07);
        let pts = [
            (x, y, z),
            (0.5 - x, 0.5 + y, 0.5 - z),
            (-x, -y, 0.5 + z),
            (0.5 + x, 0.5 - y, -z),
            (-x, -y, -z),
            (0.5 + x, 0.5 - y, 0.5 + z),
            (x, y, 0.5 - z),
            (0.5 - x, 0.5 + y, z),
        ];
        let frac: Vec<Vec3> = pts
            .iter()
            .map(|&(fx, fy, fz)| Vec3::new(fx.rem_euclid(1.0), fy.rem_euclid(1.0), fz.rem_euclid(1.0)))
            .collect();
        let sg = spacegroup::analyse(&atoms_from_frac(cell_mat, 26, &frac), 1e-3).unwrap();
        assert_eq!(sg.number, 62, "expected Pnma (#62), got {} ({})", sg.number, sg.hermann_mauguin);
    }

    #[test]
    fn double_glide_cmce_identified_via_centred_cosets() {
        let cell_mat = Mat3::from_rows(
            Vec3::new(5.1, 0.0, 0.0),
            Vec3::new(0.0, 6.3, 0.0),
            Vec3::new(0.0, 0.0, 7.5),
        );
        let (x, y, z): (f64, f64, f64) = (0.14, 0.19, 0.11);
        let base = [
            (x, y, z),
            (-x, -y + 0.5, z + 0.5),
            (-x, y + 0.5, -z + 0.5),
            (x, -y, -z),
            (-x, -y, -z),
            (x, y + 0.5, -z + 0.5),
            (x, -y + 0.5, z + 0.5),
            (-x, y, z),
        ];
        let mut frac = Vec::with_capacity(16);
        for &(cx, cy, cz) in &[(0.0, 0.0, 0.0), (0.5, 0.5, 0.0)] {
            for &(fx, fy, fz) in &base {
                frac.push(Vec3::new(
                    (fx + cx).rem_euclid(1.0),
                    (fy + cy).rem_euclid(1.0),
                    (fz + cz).rem_euclid(1.0),
                ));
            }
        }
        let sg = spacegroup::analyse(&atoms_from_frac(cell_mat, 14, &frac), 1e-3).unwrap();
        assert_eq!(sg.number, 64, "expected Cmce (#64), got {} ({})", sg.number, sg.hermann_mauguin);
    }

    #[test]
    fn graphene_slab_with_large_vacuum_succeeds() {
        let a = 2.46_f64;
        let cell_mat = Mat3::from_rows(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(0.5 * a, 0.5 * 3.0_f64.sqrt() * a, 0.0),
            Vec3::new(0.0, 0.0, 30.0),
        );
        let atoms = atoms_from_frac(
            cell_mat,
            6,
            &[
                Vec3::new(1.0 / 3.0, 1.0 / 3.0, 0.5),
                Vec3::new(2.0 / 3.0, 2.0 / 3.0, 0.5),
            ],
        );
        let ds = find_symmetry(&atoms, 1e-3).unwrap();
        assert_eq!(ds.operations.len(), 24);
        let sg = spacegroup::analyse(&atoms, 1e-3).unwrap();
        assert_eq!(sg.number, 191, "expected P6/mmm (#191), got {} ({})", sg.number, sg.hermann_mauguin);
    }

    #[test]
    fn niggli_monoclinic_type2_normalizes_obtuse_beta() {
        let cell_mat = Mat3::from_rows(
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 5.0, 0.0),
            Vec3::new(3.0, 0.0, 3.0 * 3.0_f64.sqrt()),
        );
        let atoms = atoms_from_frac(cell_mat, 14, &[Vec3::new(0.0, 0.0, 0.0)]);
        let reduced = niggli_reduce(&atoms, 1e-6).unwrap();
        let m = *reduced.cell().matrix();
        let a = m.row(0);
        let b = m.row(1);
        let c = m.row(2);
        assert!(crate::core::vec3::dot(b, c) <= 1e-6);
        assert!(crate::core::vec3::dot(a, c) <= 1e-6);
        assert!(crate::core::vec3::dot(a, b) <= 1e-6);
    }
}
