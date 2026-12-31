pub mod atoms;
pub mod checkpoint;
pub mod neighbor_list;
pub mod supercell;

pub mod vec3 {
    use std::ops::{
        Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign,
    };

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct Vec3 {
        pub x: f64,
        pub y: f64,
        pub z: f64,
    }

    impl Vec3 {
        #[inline(always)]
        pub const fn new(x: f64, y: f64, z: f64) -> Self {
            Self { x, y, z }
        }

        #[inline(always)]
        pub fn load(slice: &[f64]) -> Self {
            Self {
                x: slice[0],
                y: slice[1],
                z: slice[2],
            }
        }

        #[inline(always)]
        pub fn store(&self, slice: &mut [f64]) {
            slice[0] = self.x;
            slice[1] = self.y;
            slice[2] = self.z;
        }

        #[inline(always)]
        pub fn norm2(&self) -> f64 {
            self.x * self.x + self.y * self.y + self.z * self.z
        }

        #[inline(always)]
        pub fn norm(&self) -> f64 {
            self.norm2().sqrt()
        }

        #[inline(always)]
        pub fn normalized(&self) -> Self {
            let n = self.norm();
            if n > 0.0 {
                Self::new(self.x / n, self.y / n, self.z / n)
            } else {
                Self::default()
            }
        }

        #[inline(always)]
        pub fn dot(self, other: Self) -> f64 {
            self.x * other.x + self.y * other.y + self.z * other.z
        }

        #[inline(always)]
        pub fn cross(self, other: Self) -> Self {
            Self::new(
                self.y * other.z - self.z * other.y,
                self.z * other.x - self.x * other.z,
                self.x * other.y - self.y * other.x,
            )
        }
    }

    #[inline(always)]
    pub fn dot(a: Vec3, b: Vec3) -> f64 {
        a.dot(b)
    }

    #[inline(always)]
    pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
        a.cross(b)
    }

    #[inline(always)]
    pub fn distance(a: Vec3, b: Vec3) -> f64 {
        (a - b).norm()
    }

    impl From<[f64; 3]> for Vec3 {
        fn from(v: [f64; 3]) -> Self {
            Self::new(v[0], v[1], v[2])
        }
    }

    impl From<Vec3> for [f64; 3] {
        fn from(v: Vec3) -> Self {
            [v.x, v.y, v.z]
        }
    }

    impl From<nalgebra::Vector3<f64>> for Vec3 {
        fn from(v: nalgebra::Vector3<f64>) -> Self {
            Self::new(v.x, v.y, v.z)
        }
    }

    impl From<Vec3> for nalgebra::Vector3<f64> {
        fn from(v: Vec3) -> Self {
            nalgebra::Vector3::new(v.x, v.y, v.z)
        }
    }

    impl Index<usize> for Vec3 {
        type Output = f64;
        #[inline(always)]
        fn index(&self, index: usize) -> &Self::Output {
            match index {
                0 => &self.x,
                1 => &self.y,
                _ => &self.z,
            }
        }
    }

    impl IndexMut<usize> for Vec3 {
        #[inline(always)]
        fn index_mut(&mut self, index: usize) -> &mut Self::Output {
            match index {
                0 => &mut self.x,
                1 => &mut self.y,
                _ => &mut self.z,
            }
        }
    }

    impl Neg for Vec3 {
        type Output = Self;
        #[inline(always)]
        fn neg(self) -> Self::Output {
            Self::new(-self.x, -self.y, -self.z)
        }
    }

    impl Add for Vec3 {
        type Output = Self;
        #[inline(always)]
        fn add(self, rhs: Self) -> Self::Output {
            Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
        }
    }

    impl AddAssign for Vec3 {
        #[inline(always)]
        fn add_assign(&mut self, rhs: Self) {
            self.x += rhs.x;
            self.y += rhs.y;
            self.z += rhs.z;
        }
    }

    impl Sub for Vec3 {
        type Output = Self;
        #[inline(always)]
        fn sub(self, rhs: Self) -> Self::Output {
            Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
        }
    }

    impl SubAssign for Vec3 {
        #[inline(always)]
        fn sub_assign(&mut self, rhs: Self) {
            self.x -= rhs.x;
            self.y -= rhs.y;
            self.z -= rhs.z;
        }
    }

    impl Mul<f64> for Vec3 {
        type Output = Self;
        #[inline(always)]
        fn mul(self, rhs: f64) -> Self::Output {
            Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
        }
    }

    impl Mul<Vec3> for f64 {
        type Output = Vec3;
        #[inline(always)]
        fn mul(self, rhs: Vec3) -> Self::Output {
            rhs * self
        }
    }

    impl MulAssign<f64> for Vec3 {
        #[inline(always)]
        fn mul_assign(&mut self, rhs: f64) {
            self.x *= rhs;
            self.y *= rhs;
            self.z *= rhs;
        }
    }

    impl Div<f64> for Vec3 {
        type Output = Self;
        #[inline(always)]
        fn div(self, rhs: f64) -> Self::Output {
            self * (1.0 / rhs)
        }
    }

    impl DivAssign<f64> for Vec3 {
        #[inline(always)]
        fn div_assign(&mut self, rhs: f64) {
            *self *= 1.0 / rhs;
        }
    }

    /// A row-major 3x3 matrix where the rows are the lattice vectors.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct Mat3 {
        pub m: [f64; 9],
    }

    impl Mat3 {
        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        pub const fn new(
            m00: f64,
            m01: f64,
            m02: f64,
            m10: f64,
            m11: f64,
            m12: f64,
            m20: f64,
            m21: f64,
            m22: f64,
        ) -> Self {
            Self {
                m: [m00, m01, m02, m10, m11, m12, m20, m21, m22],
            }
        }

        #[inline(always)]
        pub const fn from_rows(a: Vec3, b: Vec3, c: Vec3) -> Self {
            Self::new(a.x, a.y, a.z, b.x, b.y, b.z, c.x, c.y, c.z)
        }

        #[inline(always)]
        pub const fn identity() -> Self {
            Self::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        }

        #[inline(always)]
        pub const fn diagonal(a: f64, b: f64, c: f64) -> Self {
            Self::new(a, 0.0, 0.0, 0.0, b, 0.0, 0.0, 0.0, c)
        }

        #[inline(always)]
        pub fn get(&self, r: usize, c: usize) -> f64 {
            self.m[3 * r + c]
        }

        #[inline(always)]
        pub fn set(&mut self, r: usize, c: usize, val: f64) {
            self.m[3 * r + c] = val;
        }

        #[inline(always)]
        pub fn row(&self, r: usize) -> Vec3 {
            Vec3::new(self.m[3 * r], self.m[3 * r + 1], self.m[3 * r + 2])
        }

        #[inline(always)]
        pub fn col(&self, c: usize) -> Vec3 {
            Vec3::new(self.m[c], self.m[3 + c], self.m[6 + c])
        }

        #[inline(always)]
        pub fn set_row(&mut self, r: usize, v: Vec3) {
            self.m[3 * r] = v.x;
            self.m[3 * r + 1] = v.y;
            self.m[3 * r + 2] = v.z;
        }

        #[inline(always)]
        pub fn determinant(&self) -> f64 {
            let m = &self.m;
            m[0] * (m[4] * m[8] - m[5] * m[7])
                - m[1] * (m[3] * m[8] - m[5] * m[6])
                + m[2] * (m[3] * m[7] - m[4] * m[6])
        }

        #[inline(always)]
        pub fn transposed(&self) -> Self {
            let m = &self.m;
            Self::new(m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8])
        }

        pub fn inverse(&self) -> Self {
            let det = self.determinant();
            if det == 0.0 {
                return Self::default();
            }
            let inv_det = 1.0 / det;
            let m = &self.m;
            Self::new(
                (m[4] * m[8] - m[5] * m[7]) * inv_det,
                (m[2] * m[7] - m[1] * m[8]) * inv_det,
                (m[1] * m[5] - m[2] * m[4]) * inv_det,
                (m[5] * m[6] - m[3] * m[8]) * inv_det,
                (m[0] * m[8] - m[2] * m[6]) * inv_det,
                (m[2] * m[3] - m[0] * m[5]) * inv_det,
                (m[3] * m[7] - m[4] * m[6]) * inv_det,
                (m[1] * m[6] - m[0] * m[7]) * inv_det,
                (m[0] * m[4] - m[1] * m[3]) * inv_det,
            )
        }

        pub fn is_zero(&self) -> bool {
            self.m.iter().all(|&v| v == 0.0)
        }
    }

    impl Index<(usize, usize)> for Mat3 {
        type Output = f64;
        #[inline(always)]
        fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
            &self.m[3 * r + c]
        }
    }

    impl IndexMut<(usize, usize)> for Mat3 {
        #[inline(always)]
        fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
            &mut self.m[3 * r + c]
        }
    }

    /// Row-vector times matrix: `v * M`.
    impl Mul<Mat3> for Vec3 {
        type Output = Vec3;
        #[inline(always)]
        fn mul(self, m: Mat3) -> Self::Output {
            Vec3::new(
                self.x * m.m[0] + self.y * m.m[3] + self.z * m.m[6],
                self.x * m.m[1] + self.y * m.m[4] + self.z * m.m[7],
                self.x * m.m[2] + self.y * m.m[5] + self.z * m.m[8],
            )
        }
    }

    /// Matrix times column-vector: `M * v`.
    impl Mul<Vec3> for Mat3 {
        type Output = Vec3;
        #[inline(always)]
        fn mul(self, v: Vec3) -> Self::Output {
            Vec3::new(
                self.m[0] * v.x + self.m[1] * v.y + self.m[2] * v.z,
                self.m[3] * v.x + self.m[4] * v.y + self.m[5] * v.z,
                self.m[6] * v.x + self.m[7] * v.y + self.m[8] * v.z,
            )
        }
    }

    impl Mul<Mat3> for Mat3 {
        type Output = Mat3;
        fn mul(self, rhs: Mat3) -> Self::Output {
            let mut r = Mat3::default();
            for i in 0..3 {
                for j in 0..3 {
                    r.m[3 * i + j] = self.m[3 * i] * rhs.m[j]
                        + self.m[3 * i + 1] * rhs.m[3 + j]
                        + self.m[3 * i + 2] * rhs.m[6 + j];
                }
            }
            r
        }
    }

    impl Mul<f64> for Mat3 {
        type Output = Mat3;
        fn mul(self, s: f64) -> Self::Output {
            let mut out = self;
            for v in &mut out.m {
                *v *= s;
            }
            out
        }
    }

    impl Mul<Mat3> for f64 {
        type Output = Mat3;
        fn mul(self, m: Mat3) -> Self::Output {
            m * self
        }
    }

    /// Rotation matrix acting on row vectors (`v * R`) via Rodrigues' formula.
    pub fn rotation_matrix(axis: Vec3, angle: f64) -> Mat3 {
        let u = axis.normalized();
        let c = angle.cos();
        let s = angle.sin();
        let t = 1.0 - c;
        Mat3::new(
            t * u.x * u.x + c,
            t * u.x * u.y + s * u.z,
            t * u.x * u.z - s * u.y,
            t * u.x * u.y - s * u.z,
            t * u.y * u.y + c,
            t * u.y * u.z + s * u.x,
            t * u.x * u.z + s * u.y,
            t * u.y * u.z - s * u.x,
            t * u.z * u.z + c,
        )
    }
}

#[allow(non_upper_case_globals)]
pub mod units {
    pub const kB: f64 = 8.617333262145e-5;
    pub const KB: f64 = kB;

    pub const fs: f64 = 9.822694788464063e-2;
    pub const FS: f64 = fs;

    pub const ps: f64 = 1.0e3 * fs;
    pub const PS: f64 = ps;

    pub const second: f64 = 1.0e15 * fs;
    pub const SECOND: f64 = second;

    pub const hbar: f64 = 0.6582119569509066 * fs;
    pub const HBAR: f64 = hbar;

    pub const Bohr: f64 = 0.529177210903;
    pub const BOHR: f64 = Bohr;

    pub const Hartree: f64 = 27.211386245988;
    pub const HARTREE: f64 = Hartree;

    pub const Rydberg: f64 = 0.5 * Hartree;
    pub const RYDBERG: f64 = Rydberg;

    pub const kcal_per_mol: f64 = 4.336410390059322e-2;
    pub const KCAL_PER_MOL: f64 = kcal_per_mol;

    pub const kJ_per_mol: f64 = 1.0364269656262173e-2;
    pub const KJ_PER_MOL: f64 = kJ_per_mol;

    pub const GPa: f64 = 1.0 / 160.21766208;
    pub const GPA: f64 = GPa;

    pub const coulomb: f64 = 14.399645470586200;
    pub const COULOMB: f64 = coulomb;
}

pub mod constraint {
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct DistanceConstraint {
        pub i: usize,
        pub j: usize,
        pub length: f64,
    }
}

pub mod elements {
    use std::collections::HashMap;
    use once_cell::sync::Lazy;

    use crate::error::{FastAtomsError, Result};

    pub const MAX_ATOMIC_NUMBER: usize = 118;
    pub const DUMMY_ATOMIC_NUMBER: usize = 0;

    #[derive(Clone, Copy, Debug, PartialEq)]
    struct ElementRecord {
        symbol: &'static str,
        mass: f64,
        radius: f64,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct ReferenceState {
        pub symmetry: &'static str,
        pub a: f64,
        pub covera: f64,
        pub alpha: f64,
        pub bovera: f64,
    }

    const fn ref_state(
        symmetry: &'static str,
        a: f64,
        covera: f64,
        alpha: f64,
        bovera: f64,
    ) -> ReferenceState {
        ReferenceState {
            symmetry,
            a,
            covera,
            alpha,
            bovera,
        }
    }

    #[rustfmt::skip]
    static ELEMENTS: [ElementRecord; MAX_ATOMIC_NUMBER + 1] = [
        ElementRecord { symbol: "X",  mass: 0.0,          radius: 0.00 },
        ElementRecord { symbol: "H",  mass: 1.008,        radius: 0.31 }, ElementRecord { symbol: "He", mass: 4.002602,     radius: 0.28 },
        ElementRecord { symbol: "Li", mass: 6.94,         radius: 1.28 }, ElementRecord { symbol: "Be", mass: 9.0121831,    radius: 0.96 },
        ElementRecord { symbol: "B",  mass: 10.81,        radius: 0.84 }, ElementRecord { symbol: "C",  mass: 12.011,       radius: 0.76 },
        ElementRecord { symbol: "N",  mass: 14.007,       radius: 0.71 }, ElementRecord { symbol: "O",  mass: 15.999,       radius: 0.66 },
        ElementRecord { symbol: "F",  mass: 18.998403163, radius: 0.57 }, ElementRecord { symbol: "Ne", mass: 20.1797,      radius: 0.58 },
        ElementRecord { symbol: "Na", mass: 22.98976928,  radius: 1.66 }, ElementRecord { symbol: "Mg", mass: 24.305,       radius: 1.41 },
        ElementRecord { symbol: "Al", mass: 26.9815385,   radius: 1.21 }, ElementRecord { symbol: "Si", mass: 28.085,       radius: 1.11 },
        ElementRecord { symbol: "P",  mass: 30.973761998, radius: 1.07 }, ElementRecord { symbol: "S",  mass: 32.06,        radius: 1.05 },
        ElementRecord { symbol: "Cl", mass: 35.45,        radius: 1.02 }, ElementRecord { symbol: "Ar", mass: 39.948,       radius: 1.06 },
        ElementRecord { symbol: "K",  mass: 39.0983,      radius: 2.03 }, ElementRecord { symbol: "Ca", mass: 40.078,       radius: 1.76 },
        ElementRecord { symbol: "Sc", mass: 44.955908,    radius: 1.70 }, ElementRecord { symbol: "Ti", mass: 47.867,       radius: 1.60 },
        ElementRecord { symbol: "V",  mass: 50.9415,      radius: 1.53 }, ElementRecord { symbol: "Cr", mass: 51.9961,      radius: 1.39 },
        ElementRecord { symbol: "Mn", mass: 54.938044,    radius: 1.61 }, ElementRecord { symbol: "Fe", mass: 55.845,       radius: 1.52 },
        ElementRecord { symbol: "Co", mass: 58.933194,    radius: 1.50 }, ElementRecord { symbol: "Ni", mass: 58.6934,      radius: 1.24 },
        ElementRecord { symbol: "Cu", mass: 63.546,       radius: 1.32 }, ElementRecord { symbol: "Zn", mass: 65.38,        radius: 1.22 },
        ElementRecord { symbol: "Ga", mass: 69.723,       radius: 1.22 }, ElementRecord { symbol: "Ge", mass: 72.630,       radius: 1.20 },
        ElementRecord { symbol: "As", mass: 74.921595,    radius: 1.19 }, ElementRecord { symbol: "Se", mass: 78.971,       radius: 1.20 },
        ElementRecord { symbol: "Br", mass: 79.904,       radius: 1.20 }, ElementRecord { symbol: "Kr", mass: 83.798,       radius: 1.16 },
        ElementRecord { symbol: "Rb", mass: 85.4678,      radius: 2.20 }, ElementRecord { symbol: "Sr", mass: 87.62,        radius: 1.95 },
        ElementRecord { symbol: "Y",  mass: 88.90584,     radius: 1.90 }, ElementRecord { symbol: "Zr", mass: 91.224,       radius: 1.75 },
        ElementRecord { symbol: "Nb", mass: 92.90637,     radius: 1.64 }, ElementRecord { symbol: "Mo", mass: 95.95,        radius: 1.54 },
        ElementRecord { symbol: "Tc", mass: 97.90721,     radius: 1.47 }, ElementRecord { symbol: "Ru", mass: 101.07,       radius: 1.46 },
        ElementRecord { symbol: "Rh", mass: 102.90550,    radius: 1.42 }, ElementRecord { symbol: "Pd", mass: 106.42,       radius: 1.39 },
        ElementRecord { symbol: "Ag", mass: 107.8682,     radius: 1.45 }, ElementRecord { symbol: "Cd", mass: 112.414,      radius: 1.44 },
        ElementRecord { symbol: "In", mass: 114.818,      radius: 1.42 }, ElementRecord { symbol: "Sn", mass: 118.710,      radius: 1.39 },
        ElementRecord { symbol: "Sb", mass: 121.760,      radius: 1.39 }, ElementRecord { symbol: "Te", mass: 127.60,       radius: 1.38 },
        ElementRecord { symbol: "I",  mass: 126.90447,    radius: 1.39 }, ElementRecord { symbol: "Xe", mass: 131.293,      radius: 1.40 },
        ElementRecord { symbol: "Cs", mass: 132.90545196, radius: 2.44 }, ElementRecord { symbol: "Ba", mass: 137.327,      radius: 2.15 },
        ElementRecord { symbol: "La", mass: 138.90547,    radius: 2.07 }, ElementRecord { symbol: "Ce", mass: 140.116,      radius: 2.04 },
        ElementRecord { symbol: "Pr", mass: 140.90766,    radius: 2.03 }, ElementRecord { symbol: "Nd", mass: 144.242,      radius: 2.01 },
        ElementRecord { symbol: "Pm", mass: 144.91276,    radius: 1.99 }, ElementRecord { symbol: "Sm", mass: 150.36,       radius: 1.98 },
        ElementRecord { symbol: "Eu", mass: 151.964,      radius: 1.98 }, ElementRecord { symbol: "Gd", mass: 157.25,       radius: 1.96 },
        ElementRecord { symbol: "Tb", mass: 158.92535,    radius: 1.94 }, ElementRecord { symbol: "Dy", mass: 162.500,      radius: 1.92 },
        ElementRecord { symbol: "Ho", mass: 164.93033,    radius: 1.92 }, ElementRecord { symbol: "Er", mass: 167.259,      radius: 1.89 },
        ElementRecord { symbol: "Tm", mass: 168.93422,    radius: 1.90 }, ElementRecord { symbol: "Yb", mass: 173.045,      radius: 1.87 },
        ElementRecord { symbol: "Lu", mass: 174.9668,     radius: 1.87 }, ElementRecord { symbol: "Hf", mass: 178.49,       radius: 1.75 },
        ElementRecord { symbol: "Ta", mass: 180.94788,    radius: 1.70 }, ElementRecord { symbol: "W",  mass: 183.84,       radius: 1.62 },
        ElementRecord { symbol: "Re", mass: 186.207,      radius: 1.51 }, ElementRecord { symbol: "Os", mass: 190.23,       radius: 1.44 },
        ElementRecord { symbol: "Ir", mass: 192.217,      radius: 1.41 }, ElementRecord { symbol: "Pt", mass: 195.084,      radius: 1.36 },
        ElementRecord { symbol: "Au", mass: 196.966569,   radius: 1.36 }, ElementRecord { symbol: "Hg", mass: 200.592,      radius: 1.32 },
        ElementRecord { symbol: "Tl", mass: 204.38,       radius: 1.45 }, ElementRecord { symbol: "Pb", mass: 207.2,        radius: 1.46 },
        ElementRecord { symbol: "Bi", mass: 208.98040,    radius: 1.48 }, ElementRecord { symbol: "Po", mass: 208.98243,    radius: 1.40 },
        ElementRecord { symbol: "At", mass: 209.98715,    radius: 1.50 }, ElementRecord { symbol: "Rn", mass: 222.01758,    radius: 1.50 },
        ElementRecord { symbol: "Fr", mass: 223.01974,    radius: 2.60 }, ElementRecord { symbol: "Ra", mass: 226.02541,    radius: 2.21 },
        ElementRecord { symbol: "Ac", mass: 227.02775,    radius: 2.15 }, ElementRecord { symbol: "Th", mass: 232.0377,     radius: 2.06 },
        ElementRecord { symbol: "Pa", mass: 231.03588,    radius: 2.00 }, ElementRecord { symbol: "U",  mass: 238.02891,    radius: 1.96 },
        ElementRecord { symbol: "Np", mass: 237.04817,    radius: 1.90 }, ElementRecord { symbol: "Pu", mass: 244.06421,    radius: 1.87 },
        ElementRecord { symbol: "Am", mass: 243.06138,    radius: 1.80 }, ElementRecord { symbol: "Cm", mass: 247.07035,    radius: 1.69 },
        ElementRecord { symbol: "Bk", mass: 247.07031,    radius: 0.00 }, ElementRecord { symbol: "Cf", mass: 251.07959,    radius: 0.00 },
        ElementRecord { symbol: "Es", mass: 252.0830,     radius: 0.00 }, ElementRecord { symbol: "Fm", mass: 257.09511,    radius: 0.00 },
        ElementRecord { symbol: "Md", mass: 258.09843,    radius: 0.00 }, ElementRecord { symbol: "No", mass: 259.1010,     radius: 0.00 },
        ElementRecord { symbol: "Lr", mass: 262.110,      radius: 0.00 }, ElementRecord { symbol: "Rf", mass: 267.122,      radius: 0.00 },
        ElementRecord { symbol: "Db", mass: 268.126,      radius: 0.00 }, ElementRecord { symbol: "Sg", mass: 271.134,      radius: 0.00 },
        ElementRecord { symbol: "Bh", mass: 270.133,      radius: 0.00 }, ElementRecord { symbol: "Hs", mass: 269.1338,     radius: 0.00 },
        ElementRecord { symbol: "Mt", mass: 278.156,      radius: 0.00 }, ElementRecord { symbol: "Ds", mass: 281.165,      radius: 0.00 },
        ElementRecord { symbol: "Rg", mass: 281.166,      radius: 0.00 }, ElementRecord { symbol: "Cn", mass: 285.177,      radius: 0.00 },
        ElementRecord { symbol: "Nh", mass: 286.182,      radius: 0.00 }, ElementRecord { symbol: "Fl", mass: 289.190,      radius: 0.00 },
        ElementRecord { symbol: "Mc", mass: 289.194,      radius: 0.00 }, ElementRecord { symbol: "Lv", mass: 293.204,      radius: 0.00 },
        ElementRecord { symbol: "Ts", mass: 293.208,      radius: 0.00 }, ElementRecord { symbol: "Og", mass: 294.214,      radius: 0.00 },
    ];

    #[rustfmt::skip]
    static REFERENCE_STATES: [ReferenceState; MAX_ATOMIC_NUMBER + 1] = [
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("diatomic", 0.74, 0.0, 0.0, 0.0),
        ref_state("hcp", 3.57, 1.633, 0.0, 0.0),
        ref_state("bcc", 3.49, 0.0, 0.0, 0.0),
        ref_state("hcp", 2.29, 1.567, 0.0, 0.0),
        ref_state("rhombohedral", 5.05, 0.0, 58.06, 0.0),
        ref_state("diamond", 3.57, 0.0, 0.0, 0.0),
        ref_state("diatomic", 1.1, 0.0, 0.0, 0.0),
        ref_state("diatomic", 1.21, 0.0, 0.0, 0.0),
        ref_state("diatomic", 1.42, 0.0, 0.0, 0.0),
        ref_state("fcc", 4.43, 0.0, 0.0, 0.0),
        ref_state("bcc", 4.23, 0.0, 0.0, 0.0),
        ref_state("hcp", 3.21, 1.624, 0.0, 0.0),
        ref_state("fcc", 4.05, 0.0, 0.0, 0.0),
        ref_state("diamond", 5.43, 0.0, 0.0, 0.0),
        ref_state("cubic", 7.17, 0.0, 0.0, 0.0),
        ref_state("orthorhombic", 10.47, 0.0, 0.0, 1.229),
        ref_state("diatomic", 1.99, 0.0, 0.0, 0.0),
        ref_state("fcc", 5.26, 0.0, 0.0, 0.0),
        ref_state("bcc", 5.23, 0.0, 0.0, 0.0),
        ref_state("fcc", 5.58, 0.0, 0.0, 0.0),
        ref_state("hcp", 3.31, 1.594, 0.0, 0.0),
        ref_state("hcp", 2.95, 1.588, 0.0, 0.0),
        ref_state("bcc", 3.02, 0.0, 0.0, 0.0),
        ref_state("bcc", 2.88, 0.0, 0.0, 0.0),
        ref_state("cubic", 8.89, 0.0, 0.0, 0.0),
        ref_state("bcc", 2.87, 0.0, 0.0, 0.0),
        ref_state("hcp", 2.51, 1.622, 0.0, 0.0),
        ref_state("fcc", 3.52, 0.0, 0.0, 0.0),
        ref_state("fcc", 3.61, 0.0, 0.0, 0.0),
        ref_state("hcp", 2.66, 1.856, 0.0, 0.0),
        ref_state("orthorhombic", 4.51, 0.0, 0.0, 1.001),
        ref_state("diamond", 5.66, 0.0, 0.0, 0.0),
        ref_state("rhombohedral", 4.13, 0.0, 54.16, 0.0),
        ref_state("hexagonal", 4.36, 1.136, 0.0, 0.0),
        ref_state("diatomic", 2.28, 0.0, 0.0, 0.0),
        ref_state("fcc", 5.72, 0.0, 0.0, 0.0),
        ref_state("bcc", 5.59, 0.0, 0.0, 0.0),
        ref_state("fcc", 6.08, 0.0, 0.0, 0.0),
        ref_state("hcp", 3.65, 1.571, 0.0, 0.0),
        ref_state("hcp", 3.23, 1.593, 0.0, 0.0),
        ref_state("bcc", 3.3, 0.0, 0.0, 0.0),
        ref_state("bcc", 3.15, 0.0, 0.0, 0.0),
        ref_state("hcp", 2.74, 1.604, 0.0, 0.0),
        ref_state("hcp", 2.7, 1.584, 0.0, 0.0),
        ref_state("fcc", 3.8, 0.0, 0.0, 0.0),
        ref_state("fcc", 3.89, 0.0, 0.0, 0.0),
        ref_state("fcc", 4.09, 0.0, 0.0, 0.0),
        ref_state("hcp", 2.98, 1.886, 0.0, 0.0),
        ref_state("tetragonal", 3.25, 1.518, 0.0, 0.0),
        ref_state("tetragonal", 5.83, 0.546, 0.0, 0.0),
        ref_state("rhombohedral", 4.51, 0.0, 57.6, 0.0),
        ref_state("hexagonal", 4.45, 1.33, 0.0, 0.0),
        ref_state("orthorhombic", 7.27, 0.0, 0.0, 1.347),
        ref_state("fcc", 6.2, 0.0, 0.0, 0.0),
        ref_state("bcc", 6.05, 0.0, 0.0, 0.0),
        ref_state("bcc", 5.02, 0.0, 0.0, 0.0),
        ref_state("hexagonal", 3.75, 3.22, 0.0, 0.0),
        ref_state("fcc", 5.16, 0.0, 0.0, 0.0),
        ref_state("hexagonal", 3.67, 3.22, 0.0, 0.0),
        ref_state("hexagonal", 3.66, 3.22, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("rhombohedral", 9.0, 0.0, 23.13, 0.0),
        ref_state("bcc", 4.61, 0.0, 0.0, 0.0),
        ref_state("hcp", 3.64, 1.588, 0.0, 0.0),
        ref_state("hcp", 3.6, 1.581, 0.0, 0.0),
        ref_state("hcp", 3.59, 1.573, 0.0, 0.0),
        ref_state("hcp", 3.58, 1.57, 0.0, 0.0),
        ref_state("hcp", 3.56, 1.57, 0.0, 0.0),
        ref_state("hcp", 3.54, 1.57, 0.0, 0.0),
        ref_state("fcc", 5.49, 0.0, 0.0, 0.0),
        ref_state("hcp", 3.51, 1.585, 0.0, 0.0),
        ref_state("hcp", 3.19, 1.582, 0.0, 0.0),
        ref_state("bcc", 3.31, 0.0, 0.0, 0.0),
        ref_state("bcc", 3.16, 0.0, 0.0, 0.0),
        ref_state("hcp", 2.76, 1.615, 0.0, 0.0),
        ref_state("hcp", 2.74, 1.579, 0.0, 0.0),
        ref_state("fcc", 3.84, 0.0, 0.0, 0.0),
        ref_state("fcc", 3.92, 0.0, 0.0, 0.0),
        ref_state("fcc", 4.08, 0.0, 0.0, 0.0),
        ref_state("rhombohedral", 2.99, 0.0, 70.75, 0.0),
        ref_state("hcp", 3.46, 1.599, 0.0, 0.0),
        ref_state("fcc", 4.95, 0.0, 0.0, 0.0),
        ref_state("rhombohedral", 4.75, 0.0, 57.23, 0.0),
        ref_state("sc", 3.35, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("fcc", 5.9, 0.0, 0.0, 0.0),
        ref_state("bcc", 6.15, 0.0, 0.0, 0.0),
        ref_state("bcc", 5.15, 0.0, 0.0, 0.0),
        ref_state("fcc", 5.31, 0.0, 0.0, 0.0),
        ref_state("fcc", 5.08, 0.0, 0.0, 0.0),
        ref_state("tetragonal", 3.93, 0.825, 0.0, 0.0),
        ref_state("orthorhombic", 2.85, 0.0, 0.0, 2.056),
        ref_state("orthorhombic", 4.72, 0.0, 0.0, 1.001),
        ref_state("monoclinic", 6.18, 0.0, 0.0, 0.0),
        ref_state("hexagonal", 3.47, 3.208, 0.0, 0.0),
        ref_state("hexagonal", 3.5, 3.199, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
        ref_state("", 0.0, 0.0, 0.0, 0.0),
    ];

    static SYMBOL_TABLE: Lazy<HashMap<&'static str, i32>> = Lazy::new(|| {
        let mut map = HashMap::with_capacity(ELEMENTS.len() * 2);
        for (z, rec) in ELEMENTS.iter().enumerate() {
            map.insert(rec.symbol, z as i32);
        }
        map
    });

    fn check_range(z: i32) -> Result<usize> {
        if z < 0 || z > MAX_ATOMIC_NUMBER as i32 {
            Err(FastAtomsError::out_of_range(format!(
                "atomic number {} is outside [0, {}]",
                z, MAX_ATOMIC_NUMBER
            )))
        } else {
            Ok(z as usize)
        }
    }

    fn canonicalize(symbol: &str) -> String {
        if symbol.is_empty() || symbol.len() > 2 || !symbol.is_ascii() {
            return symbol.to_string();
        }
        let bytes = symbol.as_bytes();
        let mut out = String::with_capacity(bytes.len());
        out.push((bytes[0] as char).to_ascii_uppercase());
        if bytes.len() == 2 {
            out.push((bytes[1] as char).to_ascii_lowercase());
        }
        out
    }

    pub fn symbol_from_number(z: i32) -> Result<&'static str> {
        let idx = check_range(z)?;
        Ok(ELEMENTS[idx].symbol)
    }

    pub fn try_number_from_symbol(symbol: &str) -> i32 {
        if let Some(&z) = SYMBOL_TABLE.get(symbol) {
            return z;
        }
        let canon = canonicalize(symbol);
        if let Some(&z) = SYMBOL_TABLE.get(canon.as_str()) {
            return z;
        }
        -1
    }

    pub fn number_from_symbol(symbol: &str) -> Result<i32> {
        let z = try_number_from_symbol(symbol);
        if z < 0 {
            Err(FastAtomsError::invalid_argument(format!(
                "unknown chemical symbol '{}'",
                symbol
            )))
        } else {
            Ok(z)
        }
    }

    pub fn atomic_mass(z: i32) -> Result<f64> {
        let idx = check_range(z)?;
        Ok(ELEMENTS[idx].mass)
    }

    pub fn covalent_radius(z: i32) -> Result<f64> {
        let idx = check_range(z)?;
        Ok(ELEMENTS[idx].radius)
    }

    pub fn reference_state(z: i32) -> Result<&'static ReferenceState> {
        let idx = check_range(z)?;
        Ok(&REFERENCE_STATES[idx])
    }

    pub fn natural_cutoffs(numbers: &[i32], mult: f64, fallback: f64) -> Result<Vec<f64>> {
        let mut cutoffs = Vec::with_capacity(numbers.len());
        for &z in numbers {
            let r = covalent_radius(z)?;
            cutoffs.push(mult * if r > 0.0 { r } else { fallback });
        }
        Ok(cutoffs)
    }
}

pub mod cell {
    use std::f64::consts::PI;

    use crate::core::vec3::{dot, Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};
    use crate::util::text::format_general;

    const DEG_TO_RAD: f64 = PI / 180.0;
    const RAD_TO_DEG: f64 = 180.0 / PI;
    const SINGULAR_VOLUME: f64 = 1e-12;

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Cell {
        matrix: Mat3,
        inverse: Mat3,
        pbc: [bool; 3],
        determinant: f64,
        singular: bool,
    }

    impl Default for Cell {
        fn default() -> Self {
            Self {
                matrix: Mat3::default(),
                inverse: Mat3::default(),
                pbc: [false, false, false],
                determinant: 0.0,
                singular: true,
            }
        }
    }

    impl Cell {
        pub fn new(matrix: Mat3, pbc: [bool; 3]) -> Self {
            let mut cell = Self {
                matrix,
                inverse: Mat3::default(),
                pbc,
                determinant: 0.0,
                singular: true,
            };
            cell.refresh();
            cell
        }

        pub fn from_vectors(a1: Vec3, a2: Vec3, a3: Vec3, pbc: [bool; 3]) -> Self {
            Self::new(Mat3::from_rows(a1, a2, a3), pbc)
        }

        pub fn cubic(a: f64) -> Self {
            Self::new(Mat3::diagonal(a, a, a), [true, true, true])
        }

        pub fn orthorhombic(a: f64, b: f64, c: f64) -> Self {
            Self::new(Mat3::diagonal(a, b, c), [true, true, true])
        }

        pub fn from_parameters(
            a: f64,
            b: f64,
            c: f64,
            alpha: f64,
            beta: f64,
            gamma: f64,
            pbc: [bool; 3],
        ) -> Result<Self> {
            if a <= 0.0 || b <= 0.0 || c <= 0.0 {
                return Err(FastAtomsError::invalid_argument(
                    "Cell::from_parameters: lengths must be positive",
                ));
            }
            let ca = (alpha * DEG_TO_RAD).cos();
            let cb = (beta * DEG_TO_RAD).cos();
            let cg = (gamma * DEG_TO_RAD).cos();
            let sg = (gamma * DEG_TO_RAD).sin();
            if sg.abs() < 1e-14 {
                return Err(FastAtomsError::invalid_argument(
                    "Cell::from_parameters: gamma must not be 0 or 180 degrees",
                ));
            }

            let cx = cb;
            let cy = (ca - cb * cg) / sg;
            let cz2 = 1.0 - cx * cx - cy * cy;
            if cz2 <= 0.0 {
                return Err(FastAtomsError::invalid_argument(
                    "Cell::from_parameters: the given angles do not describe a valid cell",
                ));
            }

            let a1 = Vec3::new(a, 0.0, 0.0);
            let a2 = Vec3::new(b * cg, b * sg, 0.0);
            let a3 = Vec3::new(c * cx, c * cy, c * cz2.sqrt());
            Ok(Self::from_vectors(a1, a2, a3, pbc))
        }

        fn refresh(&mut self) {
            self.determinant = self.matrix.determinant();
            self.singular = self.determinant.abs() < SINGULAR_VOLUME;
            self.inverse = if self.singular {
                Mat3::default()
            } else {
                self.matrix.inverse()
            };
        }

        #[inline(always)]
        pub fn matrix(&self) -> &Mat3 {
            &self.matrix
        }

        #[inline(always)]
        pub fn inverse_matrix(&self) -> &Mat3 {
            &self.inverse
        }

        pub fn set_matrix(&mut self, matrix: Mat3) {
            self.matrix = matrix;
            self.refresh();
        }

        #[inline(always)]
        pub fn vector(&self, i: usize) -> Vec3 {
            self.matrix.row(i)
        }

        pub fn set_vector(&mut self, i: usize, v: Vec3) {
            self.matrix.set_row(i, v);
            self.refresh();
        }

        #[inline(always)]
        pub fn pbc(&self) -> [bool; 3] {
            self.pbc
        }

        #[inline(always)]
        pub fn set_pbc(&mut self, pbc: [bool; 3]) {
            self.pbc = pbc;
        }

        #[inline(always)]
        pub fn set_pbc_all(&mut self, pbc: bool) {
            self.pbc = [pbc, pbc, pbc];
        }

        #[inline(always)]
        pub fn any_pbc(&self) -> bool {
            self.pbc[0] || self.pbc[1] || self.pbc[2]
        }

        #[inline(always)]
        pub fn all_pbc(&self) -> bool {
            self.pbc[0] && self.pbc[1] && self.pbc[2]
        }

        #[inline(always)]
        pub fn is_zero(&self) -> bool {
            self.matrix.is_zero()
        }

        #[inline(always)]
        pub fn is_invertible(&self) -> bool {
            !self.singular
        }

        #[inline(always)]
        pub fn signed_volume(&self) -> f64 {
            self.determinant
        }

        #[inline(always)]
        pub fn volume(&self) -> f64 {
            self.determinant.abs()
        }

        pub fn lengths(&self) -> Vec3 {
            Vec3::new(
                self.matrix.row(0).norm(),
                self.matrix.row(1).norm(),
                self.matrix.row(2).norm(),
            )
        }

        pub fn angles(&self) -> Vec3 {
            let a = self.matrix.row(0);
            let b = self.matrix.row(1);
            let c = self.matrix.row(2);
            let la = a.norm();
            let lb = b.norm();
            let lc = c.norm();

            let angle = |u: Vec3, v: Vec3, lu: f64, lv: f64| -> f64 {
                if lu == 0.0 || lv == 0.0 {
                    return 90.0;
                }
                let x = (dot(u, v) / (lu * lv)).clamp(-1.0, 1.0);
                x.acos() * RAD_TO_DEG
            };
            Vec3::new(
                angle(b, c, lb, lc),
                angle(a, c, la, lc),
                angle(a, b, la, lb),
            )
        }

        pub fn heights(&self) -> Vec3 {
            if self.singular {
                return Vec3::default();
            }
            let mut h = Vec3::default();
            for k in 0..3 {
                let n = self.inverse.col(k).norm();
                h[k] = if n > 0.0 { 1.0 / n } else { 0.0 };
            }
            h
        }

        #[inline(always)]
        pub fn reciprocal(&self) -> Mat3 {
            self.inverse.transposed()
        }

        pub fn is_orthorhombic(&self, tol: f64) -> bool {
            let a = self.matrix.row(0);
            let b = self.matrix.row(1);
            let c = self.matrix.row(2);
            dot(a, b).abs() <= tol && dot(a, c).abs() <= tol && dot(b, c).abs() <= tol
        }

        #[inline(always)]
        pub fn scaled(&self, cartesian: Vec3) -> Vec3 {
            if self.singular {
                cartesian
            } else {
                cartesian * self.inverse
            }
        }

        #[inline(always)]
        pub fn cartesian(&self, scaled: Vec3) -> Vec3 {
            scaled * self.matrix
        }

        #[inline(always)]
        pub fn wrap_scaled(&self, mut s: Vec3, eps: f64) -> Vec3 {
            for k in 0..3 {
                if self.pbc[k] {
                    let mut v = s[k] + eps;
                    v -= v.floor();
                    s[k] = v - eps;
                }
            }
            s
        }

        pub fn wrap(&self, position: Vec3, eps: f64) -> Vec3 {
            if !self.any_pbc() || self.singular {
                return position;
            }
            self.cartesian(self.wrap_scaled(self.scaled(position), eps))
        }

        pub fn minimum_image(&self, dr: Vec3) -> Vec3 {
            self.minimum_image_with_offset(dr).0
        }

        pub fn minimum_image_with_offset(&self, dr: Vec3) -> (Vec3, [i32; 3]) {
            if self.singular || !self.any_pbc() {
                return (dr, [0, 0, 0]);
            }

            let mut s = self.scaled(dr);
            let mut base = [0i32; 3];
            for k in 0..3 {
                if self.pbc[k] {
                    base[k] = -(s[k].round_ties_even() as i32);
                    s[k] += base[k] as f64;
                }
            }

            let (lo0, hi0) = if self.pbc[0] { (-1, 1) } else { (0, 0) };
            let (lo1, hi1) = if self.pbc[1] { (-1, 1) } else { (0, 0) };
            let (lo2, hi2) = if self.pbc[2] { (-1, 1) } else { (0, 0) };

            let mut best = self.cartesian(s);
            let mut best2 = best.norm2();
            let mut best_shift = [0i32; 3];

            for d0 in lo0..=hi0 {
                for d1 in lo1..=hi1 {
                    for d2 in lo2..=hi2 {
                        if d0 == 0 && d1 == 0 && d2 == 0 {
                            continue;
                        }
                        let candidate = self.cartesian(Vec3::new(
                            s.x + d0 as f64,
                            s.y + d1 as f64,
                            s.z + d2 as f64,
                        ));
                        let n2 = candidate.norm2();
                        if n2 < best2 {
                            best2 = n2;
                            best = candidate;
                            best_shift = [d0, d1, d2];
                        }
                    }
                }
            }

            let offset = [
                base[0] + best_shift[0],
                base[1] + best_shift[1],
                base[2] + best_shift[2],
            ];
            (best, offset)
        }

        pub fn maximum_unique_cutoff(&self) -> f64 {
            if !self.any_pbc() {
                return f64::INFINITY;
            }
            if self.singular {
                return 0.0;
            }
            let h = self.heights();
            let mut best = f64::INFINITY;
            for k in 0..3 {
                if self.pbc[k] {
                    best = best.min(0.5 * h[k]);
                }
            }
            best
        }

        pub fn to_string(&self) -> String {
            let mut out = String::from("Cell([");
            for r in 0..3 {
                let v = self.matrix.row(r);
                if r > 0 {
                    out.push_str(", [");
                } else {
                    out.push('[');
                }
                out.push_str(&format_general(v.x, 6));
                out.push_str(", ");
                out.push_str(&format_general(v.y, 6));
                out.push_str(", ");
                out.push_str(&format_general(v.z, 6));
                out.push(']');
            }
            out.push_str("], pbc=[");
            for (k, &flag) in self.pbc.iter().enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                out.push_str(if flag { "True" } else { "False" });
            }
            out.push_str("])");
            out
        }
    }
}

pub mod constraints {
    use std::any::Any;
    use std::sync::Arc;

    use crate::core::vec3::Vec3;
    use crate::error::{FastAtomsError, Result};
    use crate::util::text::format_general;

    fn tidy(mut indices: Vec<usize>) -> Vec<usize> {
        indices.sort_unstable();
        indices.dedup();
        indices
    }

    fn unit(v: Vec3, what: &str) -> Result<Vec3> {
        let length = v.norm();
        if !(length > 0.0) {
            return Err(FastAtomsError::constraint(format!(
                "{} must have a direction, and this one has zero length",
                what
            )));
        }
        Ok(Vec3::new(v.x / length, v.y / length, v.z / length))
    }

    fn project_onto(indices: &[usize], axis: Vec3, rows: &mut [f64]) {
        for &i in indices {
            let o = 3 * i;
            if o + 2 >= rows.len() {
                continue;
            }
            let along = rows[o] * axis.x + rows[o + 1] * axis.y + rows[o + 2] * axis.z;
            rows[o] = along * axis.x;
            rows[o + 1] = along * axis.y;
            rows[o + 2] = along * axis.z;
        }
    }

    fn project_out(indices: &[usize], axis: Vec3, rows: &mut [f64]) {
        for &i in indices {
            let o = 3 * i;
            if o + 2 >= rows.len() {
                continue;
            }
            let along = rows[o] * axis.x + rows[o + 1] * axis.y + rows[o + 2] * axis.z;
            rows[o] -= along * axis.x;
            rows[o + 1] -= along * axis.y;
            rows[o + 2] -= along * axis.z;
        }
    }

    fn adjust_displacement<F>(indices: &[usize], reference: &[f64], positions: &mut [f64], project: F)
    where
        F: Fn(&mut [f64]),
    {
        if reference.len() != positions.len() {
            return;
        }
        let mut delta: Vec<f64> = positions
            .iter()
            .zip(reference.iter())
            .map(|(p, r)| p - r)
            .collect();
        project(&mut delta);
        for &i in indices {
            let o = 3 * i;
            if o + 2 >= positions.len() {
                continue;
            }
            positions[o] = reference[o] + delta[o];
            positions[o + 1] = reference[o + 1] + delta[o + 1];
            positions[o + 2] = reference[o + 2] + delta[o + 2];
        }
    }

    pub trait Constraint: Send + Sync + std::fmt::Debug {
        fn name(&self) -> &'static str;
        fn adjust_forces(&self, natoms: usize, forces: &mut [f64]) -> Result<()>;
        fn adjust_positions(
            &self,
            natoms: usize,
            reference: &[f64],
            positions: &mut [f64],
        ) -> Result<()>;
        fn adjust_momenta(&self, natoms: usize, momenta: &mut [f64]) -> Result<()>;
        fn removed_degrees_of_freedom(&self, natoms: usize) -> i32;
        fn indices(&self) -> &[usize];
        fn clone_box(&self) -> Arc<dyn Constraint>;
        fn to_string(&self) -> String {
            format!("{}({} atoms)", self.name(), self.indices().len())
        }
        fn as_any(&self) -> &dyn Any;

        fn extent(&self) -> usize {
            self.indices().iter().copied().max().map_or(0, |m| m + 1)
        }

        fn require_fits(&self, natoms: usize) -> Result<()> {
            let ext = self.extent();
            if ext > natoms {
                Err(FastAtomsError::constraint(format!(
                    "{} names atom {}, but the structure has {} atoms",
                    self.name(),
                    ext - 1,
                    natoms
                )))
            } else {
                Ok(())
            }
        }
    }

    pub type ConstraintList = Vec<Arc<dyn Constraint>>;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct FixAtoms {
        indices: Vec<usize>,
    }

    impl FixAtoms {
        pub fn new(indices: Vec<usize>) -> Self {
            Self {
                indices: tidy(indices),
            }
        }
    }

    impl Constraint for FixAtoms {
        fn name(&self) -> &'static str {
            "FixAtoms"
        }

        fn adjust_forces(&self, natoms: usize, forces: &mut [f64]) -> Result<()> {
            self.require_fits(natoms)?;
            for &i in &self.indices {
                let o = 3 * i;
                if o + 2 < forces.len() {
                    forces[o] = 0.0;
                    forces[o + 1] = 0.0;
                    forces[o + 2] = 0.0;
                }
            }
            Ok(())
        }

        fn adjust_positions(
            &self,
            natoms: usize,
            reference: &[f64],
            positions: &mut [f64],
        ) -> Result<()> {
            self.require_fits(natoms)?;
            if reference.len() != positions.len() {
                return Ok(());
            }
            for &i in &self.indices {
                let o = 3 * i;
                if o + 2 < positions.len() {
                    positions[o] = reference[o];
                    positions[o + 1] = reference[o + 1];
                    positions[o + 2] = reference[o + 2];
                }
            }
            Ok(())
        }

        fn adjust_momenta(&self, natoms: usize, momenta: &mut [f64]) -> Result<()> {
            self.adjust_forces(natoms, momenta)
        }

        fn removed_degrees_of_freedom(&self, _natoms: usize) -> i32 {
            3 * self.indices.len() as i32
        }

        fn indices(&self) -> &[usize] {
            &self.indices
        }

        fn clone_box(&self) -> Arc<dyn Constraint> {
            Arc::new(self.clone())
        }

        fn to_string(&self) -> String {
            format!("FixAtoms({} atoms)", self.indices.len())
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct FixLine {
        indices: Vec<usize>,
        direction: Vec3,
    }

    impl FixLine {
        pub fn new(indices: Vec<usize>, direction: Vec3) -> Result<Self> {
            Ok(Self {
                indices: tidy(indices),
                direction: unit(direction, "FixLine's direction")?,
            })
        }

        pub fn direction(&self) -> Vec3 {
            self.direction
        }
    }

    impl Constraint for FixLine {
        fn name(&self) -> &'static str {
            "FixLine"
        }

        fn adjust_forces(&self, natoms: usize, forces: &mut [f64]) -> Result<()> {
            self.require_fits(natoms)?;
            project_onto(&self.indices, self.direction, forces);
            Ok(())
        }

        fn adjust_positions(
            &self,
            natoms: usize,
            reference: &[f64],
            positions: &mut [f64],
        ) -> Result<()> {
            self.require_fits(natoms)?;
            adjust_displacement(&self.indices, reference, positions, |delta| {
                project_onto(&self.indices, self.direction, delta);
            });
            Ok(())
        }

        fn adjust_momenta(&self, natoms: usize, momenta: &mut [f64]) -> Result<()> {
            self.require_fits(natoms)?;
            project_onto(&self.indices, self.direction, momenta);
            Ok(())
        }

        fn removed_degrees_of_freedom(&self, _natoms: usize) -> i32 {
            2 * self.indices.len() as i32
        }

        fn indices(&self) -> &[usize] {
            &self.indices
        }

        fn clone_box(&self) -> Arc<dyn Constraint> {
            Arc::new(self.clone())
        }

        fn to_string(&self) -> String {
            format!(
                "FixLine({} atoms, along [{}, {}, {}])",
                self.indices.len(),
                format_general(self.direction.x, 6),
                format_general(self.direction.y, 6),
                format_general(self.direction.z, 6)
            )
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct FixPlane {
        indices: Vec<usize>,
        normal: Vec3,
    }

    impl FixPlane {
        pub fn new(indices: Vec<usize>, normal: Vec3) -> Result<Self> {
            Ok(Self {
                indices: tidy(indices),
                normal: unit(normal, "FixPlane's normal")?,
            })
        }

        pub fn normal(&self) -> Vec3 {
            self.normal
        }
    }

    impl Constraint for FixPlane {
        fn name(&self) -> &'static str {
            "FixPlane"
        }

        fn adjust_forces(&self, natoms: usize, forces: &mut [f64]) -> Result<()> {
            self.require_fits(natoms)?;
            project_out(&self.indices, self.normal, forces);
            Ok(())
        }

        fn adjust_positions(
            &self,
            natoms: usize,
            reference: &[f64],
            positions: &mut [f64],
        ) -> Result<()> {
            self.require_fits(natoms)?;
            adjust_displacement(&self.indices, reference, positions, |delta| {
                project_out(&self.indices, self.normal, delta);
            });
            Ok(())
        }

        fn adjust_momenta(&self, natoms: usize, momenta: &mut [f64]) -> Result<()> {
            self.require_fits(natoms)?;
            project_out(&self.indices, self.normal, momenta);
            Ok(())
        }

        fn removed_degrees_of_freedom(&self, _natoms: usize) -> i32 {
            self.indices.len() as i32
        }

        fn indices(&self) -> &[usize] {
            &self.indices
        }

        fn clone_box(&self) -> Arc<dyn Constraint> {
            Arc::new(self.clone())
        }

        fn to_string(&self) -> String {
            format!(
                "FixPlane({} atoms, normal [{}, {}, {}])",
                self.indices.len(),
                format_general(self.normal.x, 6),
                format_general(self.normal.y, 6),
                format_general(self.normal.z, 6)
            )
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    pub fn adjust_forces(
        constraints: &ConstraintList,
        natoms: usize,
        forces: &mut [f64],
    ) -> Result<()> {
        for constraint in constraints {
            constraint.adjust_forces(natoms, forces)?;
        }
        Ok(())
    }

    pub fn adjust_positions(
        constraints: &ConstraintList,
        natoms: usize,
        reference: &[f64],
        positions: &mut [f64],
    ) -> Result<()> {
        for constraint in constraints {
            constraint.adjust_positions(natoms, reference, positions)?;
        }
        Ok(())
    }

    pub fn adjust_momenta(
        constraints: &ConstraintList,
        natoms: usize,
        momenta: &mut [f64],
    ) -> Result<()> {
        for constraint in constraints {
            constraint.adjust_momenta(natoms, momenta)?;
        }
        Ok(())
    }

    pub fn removed_degrees_of_freedom(constraints: &ConstraintList, natoms: usize) -> Result<i32> {
        if constraints.is_empty() {
            return Ok(0);
        }
        let mut probe = [
            vec![0.0; 3 * natoms],
            vec![0.0; 3 * natoms],
            vec![0.0; 3 * natoms],
        ];
        for (axis, buf) in probe.iter_mut().enumerate() {
            for i in 0..natoms {
                buf[3 * i + axis] = 1.0;
            }
            adjust_momenta(constraints, natoms, buf)?;
        }

        let mut removed = 0i32;
        for i in 0..natoms {
            let rows = [
                Vec3::new(probe[0][3 * i], probe[0][3 * i + 1], probe[0][3 * i + 2]),
                Vec3::new(probe[1][3 * i], probe[1][3 * i + 1], probe[1][3 * i + 2]),
                Vec3::new(probe[2][3 * i], probe[2][3 * i + 1], probe[2][3 * i + 2]),
            ];
            let mut basis: Vec<Vec3> = Vec::with_capacity(3);
            for mut row in rows {
                for b in &basis {
                    let along = row.x * b.x + row.y * b.y + row.z * b.z;
                    row = Vec3::new(row.x - along * b.x, row.y - along * b.y, row.z - along * b.z);
                }
                let length = row.norm();
                if length > 1e-9 {
                    basis.push(Vec3::new(row.x / length, row.y / length, row.z / length));
                }
            }
            removed += 3 - basis.len() as i32;
        }
        Ok(removed)
    }

    pub fn free_translations(constraints: &ConstraintList, natoms: usize) -> Result<i32> {
        if constraints.is_empty() {
            return Ok(3);
        }
        let mut surviving = 0i32;
        for axis in 0..3 {
            let mut shift = vec![0.0; 3 * natoms];
            for i in 0..natoms {
                shift[3 * i + axis] = 1.0;
            }
            adjust_momenta(constraints, natoms, &mut shift)?;
            let kept: f64 = shift.iter().map(|v| v * v).sum();
            if kept > (natoms as f64) - 1e-9 {
                surviving += 1;
            }
        }
        Ok(surviving)
    }
}

pub use atoms::*;
pub use cell::*;
pub use constraint::*;
pub use constraints::*;
pub use elements::*;
pub use neighbor_list::*;
pub use vec3::*;
