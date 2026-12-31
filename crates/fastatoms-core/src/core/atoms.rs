use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use crate::calculators::Calculator;
use crate::core::cell::Cell;
use crate::core::constraints::{
    adjust_forces, adjust_momenta, adjust_positions, free_translations, removed_degrees_of_freedom,
    Constraint, ConstraintList,
};
use crate::core::elements::{atomic_mass, number_from_symbol, symbol_from_number, MAX_ATOMIC_NUMBER};
use crate::core::units;
use crate::core::vec3::{rotation_matrix, Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtraArray {
    pub data: Vec<f64>,
    pub ncols: usize,
}

/// First-class atomic magnetic moment representation in Bohr magnetons (`μ_B`).
///
/// Under any spatial orthogonal transformation `R ∈ O(3)` (in row-vector
/// convention `r' = r * R`), non-collinear magnetic moments transform as
/// **axial vectors (pseudovectors)**: `m' = det(R) * (m * R)`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum MagneticMoments {
    #[default]
    None,
    /// Collinear scalar magnetic moments `m_z` per atom (in `μ_B`).
    Collinear(Vec<f64>),
    /// 3D non-collinear axial vector magnetic moments `(m_x, m_y, m_z)` per atom (in `μ_B`).
    NonCollinear(Vec<Vec3>),
}

impl MagneticMoments {
    #[inline]
    pub fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    pub fn is_collinear(&self) -> bool {
        matches!(self, Self::Collinear(_))
    }

    #[inline]
    pub fn is_noncollinear(&self) -> bool {
        matches!(self, Self::NonCollinear(_))
    }

    pub fn len(&self) -> usize {
        match self {
            Self::None => 0,
            Self::Collinear(v) => v.len(),
            Self::NonCollinear(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return all moments as 3D Cartesian vectors (promoting collinear scalars
    /// to `(0, 0, m_z)` and `None` to zero vectors of length `natoms`).
    pub fn as_vectors(&self, natoms: usize) -> Vec<Vec3> {
        match self {
            Self::None => vec![Vec3::default(); natoms],
            Self::Collinear(v) => v.iter().map(|&mz| Vec3::new(0.0, 0.0, mz)).collect(),
            Self::NonCollinear(v) => v.clone(),
        }
    }

    /// Total net magnetic moment vector `Σ_i m_i` in `μ_B`.
    pub fn total_moment(&self) -> Vec3 {
        match self {
            Self::None => Vec3::default(),
            Self::Collinear(v) => Vec3::new(0.0, 0.0, v.iter().copied().sum()),
            Self::NonCollinear(v) => v.iter().copied().fold(Vec3::default(), |a, b| a + b),
        }
    }

    /// Maximum single-atom moment norm `max_i |m_i|` in `μ_B`.
    pub fn max_norm(&self) -> f64 {
        match self {
            Self::None => 0.0,
            Self::Collinear(v) => v.iter().map(|x| x.abs()).fold(0.0, f64::max),
            Self::NonCollinear(v) => v.iter().map(|m| m.norm()).fold(0.0, f64::max),
        }
    }

    /// Transform non-collinear moments as axial vectors `m' = det(R) * (m * R)`
    /// (row-vector convention matching `Atoms::rotate_around`).
    pub fn rotate_axial(&mut self, rot: Mat3) {
        if let Self::NonCollinear(vecs) = self {
            let det = if rot.determinant() >= 0.0 { 1.0 } else { -1.0 };
            for m in vecs.iter_mut() {
                *m = (*m * rot) * det;
            }
        }
    }

    pub fn subset(&self, indices: &[usize]) -> Self {
        match self {
            Self::None => Self::None,
            Self::Collinear(v) => Self::Collinear(indices.iter().map(|&i| v[i]).collect()),
            Self::NonCollinear(v) => Self::NonCollinear(indices.iter().map(|&i| v[i]).collect()),
        }
    }

    pub fn tile(&self, copies: usize) -> Self {
        match self {
            Self::None => Self::None,
            Self::Collinear(v) => {
                let mut out = Vec::with_capacity(v.len() * copies);
                for _ in 0..copies {
                    out.extend_from_slice(v);
                }
                Self::Collinear(out)
            }
            Self::NonCollinear(v) => {
                let mut out = Vec::with_capacity(v.len() * copies);
                for _ in 0..copies {
                    out.extend_from_slice(v);
                }
                Self::NonCollinear(out)
            }
        }
    }

    pub fn resize(&mut self, n: usize) {
        match self {
            Self::None => {}
            Self::Collinear(v) => v.resize(n, 0.0),
            Self::NonCollinear(v) => v.resize(n, Vec3::default()),
        }
    }

    pub fn extend_with(&mut self, other: &Self, n_this: usize, n_other: usize) {
        if self.is_none() && other.is_none() {
            return;
        }
        if self.is_noncollinear() || other.is_noncollinear() {
            let mut merged = self.as_vectors(n_this);
            merged.extend_from_slice(&other.as_vectors(n_other));
            *self = Self::NonCollinear(merged);
        } else {
            let mut merged = match self {
                Self::Collinear(v) => v.clone(),
                _ => vec![0.0; n_this],
            };
            match other {
                Self::Collinear(v) => merged.extend_from_slice(v),
                _ => merged.resize(n_this + n_other, 0.0),
            }
            *self = Self::Collinear(merged);
        }
    }
}

fn is_reserved_array_name(name: &str) -> bool {
    matches!(
        name,
        "positions"
            | "numbers"
            | "masses"
            | "momenta"
            | "charges"
            | "tags"
            | "symbols"
            | "cell"
            | "pbc"
            | "velocities"
    )
}

fn require_length(what: &str, got: usize, expected: usize) -> Result<()> {
    if got != expected {
        Err(FastAtomsError::invalid_argument(format!(
            "{}: expected {} values, got {}",
            what, expected, got
        )))
    } else {
        Ok(())
    }
}

fn gather<T: Copy + Default>(src: &[T], ncols: usize, indices: &[usize]) -> Vec<T> {
    if src.is_empty() {
        return Vec::new();
    }
    let mut out = vec![T::default(); indices.len() * ncols];
    for (n, &idx) in indices.iter().enumerate() {
        out[n * ncols..(n + 1) * ncols].copy_from_slice(&src[idx * ncols..(idx + 1) * ncols]);
    }
    out
}

fn merge_optional<T: Copy>(
    dst: &mut Vec<T>,
    src: &[T],
    dst_atoms: usize,
    src_atoms: usize,
    ncols: usize,
    fill: T,
) {
    if dst.is_empty() && src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.resize(dst_atoms * ncols, fill);
    }
    if src.is_empty() {
        dst.resize(dst.len() + src_atoms * ncols, fill);
    } else {
        dst.extend_from_slice(src);
    }
}

#[derive(Clone)]
pub struct Atoms {
    numbers: Vec<i32>,
    positions: Vec<f64>,
    masses: Vec<f64>,
    momenta: Vec<f64>,
    charges: Vec<f64>,
    magmoms: MagneticMoments,
    info: Value,
    tags: Vec<i32>,
    extra: BTreeMap<String, ExtraArray>,
    cell: Cell,
    calculator: Option<Arc<Mutex<dyn Calculator>>>,
    constraints: ConstraintList,
    generation: u64,
}

impl std::fmt::Debug for Atoms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Atoms")
            .field("numbers", &self.numbers)
            .field("cell", &self.cell)
            .field("has_calculator", &self.calculator.is_some())
            .field("constraints", &self.constraints.len())
            .finish()
    }
}

impl Default for Atoms {
    fn default() -> Self {
        Self {
            numbers: Vec::new(),
            positions: Vec::new(),
            masses: Vec::new(),
            momenta: Vec::new(),
            charges: Vec::new(),
            magmoms: MagneticMoments::None,
            info: Value::empty_map(),
            tags: Vec::new(),
            extra: BTreeMap::new(),
            cell: Cell::default(),
            calculator: None,
            constraints: Vec::new(),
            generation: 0,
        }
    }
}

impl Atoms {
    /// Monotonic counter incremented on mutations that may reallocate core
    /// buffers (`positions`, `numbers`), enabling safe view validation in
    /// external bindings (e.g., PyO3 / NumPy).
    #[inline(always)]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    #[inline(always)]
    fn bump_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }
    pub fn new(numbers: Vec<i32>, positions: Vec<f64>, cell: Cell) -> Result<Self> {
        require_length("Atoms: positions", positions.len(), 3 * numbers.len())?;
        for &z in &numbers {
            if z < 0 || z > MAX_ATOMIC_NUMBER as i32 {
                return Err(FastAtomsError::invalid_argument(format!(
                    "Atoms: atomic number {} is out of range",
                    z
                )));
            }
        }
        Ok(Self {
            numbers,
            positions,
            cell,
            ..Self::default()
        })
    }

    pub fn from_symbols(symbols: &[String], positions: Vec<f64>, cell: Cell) -> Result<Self> {
        let mut numbers = Vec::with_capacity(symbols.len());
        for s in symbols {
            numbers.push(number_from_symbol(s)?);
        }
        Self::new(numbers, positions, cell)
    }

    #[inline(always)]
    pub fn size(&self) -> usize {
        self.numbers.len()
    }

    #[inline(always)]
    pub fn empty(&self) -> bool {
        self.numbers.is_empty()
    }

    pub fn reserve(&mut self, n: usize) {
        self.numbers.reserve(n);
        self.positions.reserve(3 * n);
        self.bump_generation();
    }

    pub fn clear(&mut self) {
        self.numbers.clear();
        self.positions.clear();
        self.masses.clear();
        self.momenta.clear();
        self.charges.clear();
        self.tags.clear();
        self.extra.clear();
        self.bump_generation();
    }

    fn check_index(&self, i: usize) -> Result<()> {
        if i >= self.size() {
            Err(FastAtomsError::out_of_range(format!(
                "atom index {} is out of range for {} atoms",
                i,
                self.size()
            )))
        } else {
            Ok(())
        }
    }

    fn resize_optional(&mut self, n: usize) {
        if !self.masses.is_empty() {
            self.masses.resize(n, 0.0);
        }
        if !self.momenta.is_empty() {
            self.momenta.resize(3 * n, 0.0);
        }
        if !self.charges.is_empty() {
            self.charges.resize(n, 0.0);
        }
        if !self.tags.is_empty() {
            self.tags.resize(n, 0);
        }
        self.magmoms.resize(n);
        for array in self.extra.values_mut() {
            array.data.resize(n * array.ncols, 0.0);
        }
    }

    // ---- Positions ----

    #[inline(always)]
    pub fn positions(&self) -> &[f64] {
        &self.positions
    }

    #[inline(always)]
    pub fn positions_mut(&mut self) -> &mut [f64] {
        &mut self.positions
    }

    pub fn positions_vec_mut(&mut self) -> &mut Vec<f64> {
        self.bump_generation();
        &mut self.positions
    }

    pub fn set_positions(&mut self, positions: &[f64]) -> Result<()> {
        require_length("set_positions", positions.len(), 3 * self.size())?;
        self.positions.clear();
        self.positions.extend_from_slice(positions);
        Ok(())
    }

    #[inline(always)]
    pub fn position(&self, i: usize) -> Vec3 {
        Vec3::load(&self.positions[3 * i..3 * i + 3])
    }

    #[inline(always)]
    pub fn set_position(&mut self, i: usize, r: Vec3) {
        r.store(&mut self.positions[3 * i..3 * i + 3]);
    }

    // ---- Species ----

    #[inline(always)]
    pub fn numbers(&self) -> &[i32] {
        &self.numbers
    }

    #[inline(always)]
    pub fn numbers_mut(&mut self) -> &mut [i32] {
        &mut self.numbers
    }

    pub fn set_numbers(&mut self, numbers: &[i32]) -> Result<()> {
        require_length("set_numbers", numbers.len(), self.size())?;
        for &z in numbers {
            if z < 0 || z > MAX_ATOMIC_NUMBER as i32 {
                return Err(FastAtomsError::invalid_argument(format!(
                    "set_numbers: atomic number {} is out of range",
                    z
                )));
            }
        }
        self.numbers.clear();
        self.numbers.extend_from_slice(numbers);
        Ok(())
    }

    #[inline(always)]
    pub fn number(&self, i: usize) -> i32 {
        self.numbers[i]
    }

    pub fn set_number(&mut self, i: usize, z: i32) -> Result<()> {
        self.check_index(i)?;
        if z < 0 || z > MAX_ATOMIC_NUMBER as i32 {
            return Err(FastAtomsError::invalid_argument(format!(
                "set_number: atomic number {} is out of range",
                z
            )));
        }
        self.numbers[i] = z;
        Ok(())
    }

    pub fn symbols(&self) -> Vec<String> {
        self.numbers
            .iter()
            .map(|&z| symbol_from_number(z).unwrap_or("X").to_string())
            .collect()
    }

    pub fn symbol(&self, i: usize) -> Result<String> {
        self.check_index(i)?;
        Ok(symbol_from_number(self.numbers[i])?.to_string())
    }

    pub fn set_symbols(&mut self, symbols: &[String]) -> Result<()> {
        require_length("set_symbols", symbols.len(), self.size())?;
        let mut numbers = Vec::with_capacity(symbols.len());
        for s in symbols {
            numbers.push(number_from_symbol(s)?);
        }
        self.numbers.clear();
        self.numbers.extend_from_slice(&numbers);
        Ok(())
    }

    pub fn formula(&self) -> String {
        let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        for &z in &self.numbers {
            let sym = symbol_from_number(z).unwrap_or("X");
            *counts.entry(sym).or_insert(0) += 1;
        }
        let mut order: Vec<&'static str> = Vec::with_capacity(counts.len());
        let organic = counts.contains_key("C");
        if organic {
            order.push("C");
            if counts.contains_key("H") {
                order.push("H");
            }
        }
        for &sym in counts.keys() {
            if organic && (sym == "C" || sym == "H") {
                continue;
            }
            order.push(sym);
        }
        let mut out = String::new();
        for sym in order {
            out.push_str(sym);
            let n = counts[sym];
            if n > 1 {
                out.push_str(&n.to_string());
            }
        }
        out
    }

    // ---- Cell and boundary conditions ----

    #[inline(always)]
    pub fn cell(&self) -> &Cell {
        &self.cell
    }

    #[inline(always)]
    pub fn cell_mut(&mut self) -> &mut Cell {
        &mut self.cell
    }

    pub fn set_cell_matrix(&mut self, matrix: Mat3, scale_atoms: bool) -> Result<()> {
        let mut updated = self.cell;
        updated.set_matrix(matrix);
        self.set_cell(updated, scale_atoms)
    }

    pub fn set_cell(&mut self, cell: Cell, scale_atoms: bool) -> Result<()> {
        if scale_atoms {
            if !self.cell.is_invertible() {
                return Err(FastAtomsError::invalid_argument(
                    "set_cell(scale_atoms=true): the current cell is not invertible",
                ));
            }
            let scaled = self.scaled_positions(false)?;
            self.cell = cell;
            self.set_scaled_positions(&scaled)?;
        } else {
            self.cell = cell;
        }
        Ok(())
    }

    #[inline(always)]
    pub fn pbc(&self) -> [bool; 3] {
        self.cell.pbc()
    }

    #[inline(always)]
    pub fn set_pbc(&mut self, pbc: [bool; 3]) {
        self.cell.set_pbc(pbc);
    }

    #[inline(always)]
    pub fn set_pbc_all(&mut self, pbc: bool) {
        self.cell.set_pbc_all(pbc);
    }

    #[inline(always)]
    pub fn volume(&self) -> f64 {
        self.cell.volume()
    }

    // ---- Fractional coordinates ----

    pub fn scaled_positions(&self, wrapped: bool) -> Result<Vec<f64>> {
        if !self.cell.is_invertible() {
            return Err(FastAtomsError::invalid_argument(
                "scaled_positions: the cell is not invertible (it spans fewer than three dimensions)",
            ));
        }
        let n = self.size();
        let mut out = vec![0.0; 3 * n];
        for i in 0..n {
            let mut s = self.cell.scaled(self.position(i));
            if wrapped {
                s = self.cell.wrap_scaled(s, 1e-7);
            }
            s.store(&mut out[3 * i..3 * i + 3]);
        }
        Ok(out)
    }

    pub fn set_scaled_positions(&mut self, scaled: &[f64]) -> Result<()> {
        require_length("set_scaled_positions", scaled.len(), 3 * self.size())?;
        for i in 0..self.size() {
            let s = Vec3::load(&scaled[3 * i..3 * i + 3]);
            self.set_position(i, self.cell.cartesian(s));
        }
        Ok(())
    }

    pub fn wrap(&mut self, eps: f64) {
        if !self.cell.any_pbc() || !self.cell.is_invertible() {
            return;
        }
        for i in 0..self.size() {
            let s = self.cell.wrap_scaled(self.cell.scaled(self.position(i)), eps);
            self.set_position(i, self.cell.cartesian(s));
        }
    }

    // ---- Optional per-atom arrays ----

    pub fn has_masses(&self) -> bool {
        !self.masses.is_empty()
    }

    pub fn masses(&self) -> Vec<f64> {
        if !self.masses.is_empty() {
            return self.masses.clone();
        }
        self.numbers
            .iter()
            .map(|&z| atomic_mass(z).unwrap_or(0.0))
            .collect()
    }

    pub fn set_masses(&mut self, masses: &[f64]) -> Result<()> {
        if masses.is_empty() {
            self.masses.clear();
            return Ok(());
        }
        require_length("set_masses", masses.len(), self.size())?;
        self.masses = masses.to_vec();
        Ok(())
    }

    pub fn mass(&self, i: usize) -> Result<f64> {
        self.check_index(i)?;
        if self.masses.is_empty() {
            atomic_mass(self.numbers[i])
        } else {
            Ok(self.masses[i])
        }
    }

    #[inline(always)]
    pub fn mass_unchecked(&self, i: usize) -> f64 {
        if self.masses.is_empty() {
            atomic_mass(self.numbers[i]).unwrap_or(0.0)
        } else {
            self.masses[i]
        }
    }

    pub fn has_momenta(&self) -> bool {
        !self.momenta.is_empty()
    }

    pub fn momenta(&self) -> Vec<f64> {
        if self.momenta.is_empty() {
            vec![0.0; 3 * self.size()]
        } else {
            self.momenta.clone()
        }
    }

    pub fn set_momenta(&mut self, momenta: &[f64]) -> Result<()> {
        if momenta.is_empty() {
            self.momenta.clear();
            return Ok(());
        }
        require_length("set_momenta", momenta.len(), 3 * self.size())?;
        self.momenta = momenta.to_vec();
        adjust_momenta(&self.constraints, self.size(), &mut self.momenta)
    }

    pub fn velocities(&self) -> Vec<f64> {
        let n = self.size();
        let mut out = vec![0.0; 3 * n];
        if self.momenta.is_empty() {
            return out;
        }
        for i in 0..n {
            let m = self.mass_unchecked(i);
            let inv = if m > 0.0 { 1.0 / m } else { 0.0 };
            for k in 0..3 {
                out[3 * i + k] = self.momenta[3 * i + k] * inv;
            }
        }
        out
    }

    pub fn set_velocities(&mut self, velocities: &[f64]) -> Result<()> {
        if velocities.is_empty() {
            self.momenta.clear();
            return Ok(());
        }
        let n = self.size();
        require_length("set_velocities", velocities.len(), 3 * n)?;
        self.momenta.resize(3 * n, 0.0);
        for i in 0..n {
            let m = self.mass_unchecked(i);
            for k in 0..3 {
                self.momenta[3 * i + k] = velocities[3 * i + k] * m;
            }
        }
        adjust_momenta(&self.constraints, n, &mut self.momenta)
    }

    pub fn has_tags(&self) -> bool {
        !self.tags.is_empty()
    }

    pub fn tags(&self) -> Vec<i32> {
        if self.tags.is_empty() {
            vec![0; self.size()]
        } else {
            self.tags.clone()
        }
    }

    pub fn set_tags(&mut self, tags: &[i32]) -> Result<()> {
        if tags.is_empty() {
            self.tags.clear();
            return Ok(());
        }
        require_length("set_tags", tags.len(), self.size())?;
        self.tags = tags.to_vec();
        Ok(())
    }

    pub fn has_charges(&self) -> bool {
        !self.charges.is_empty()
    }

    pub fn charges(&self) -> Vec<f64> {
        if self.charges.is_empty() {
            vec![0.0; self.size()]
        } else {
            self.charges.clone()
        }
    }

    pub fn set_charges(&mut self, charges: &[f64]) -> Result<()> {
        if charges.is_empty() {
            self.charges.clear();
            return Ok(());
        }
        require_length("set_charges", charges.len(), self.size())?;
        self.charges = charges.to_vec();
        Ok(())
    }

    pub fn has_magmoms(&self) -> bool {
        !self.magmoms.is_none()
    }

    pub fn magmoms(&self) -> &MagneticMoments {
        &self.magmoms
    }

    pub fn clear_magmoms(&mut self) {
        self.magmoms = MagneticMoments::None;
    }

    pub fn set_magmoms(&mut self, magmoms: MagneticMoments) -> Result<()> {
        match &magmoms {
            MagneticMoments::None => {
                self.magmoms = MagneticMoments::None;
                Ok(())
            }
            MagneticMoments::Collinear(v) => {
                require_length("set_magmoms(collinear)", v.len(), self.size())?;
                self.magmoms = magmoms;
                Ok(())
            }
            MagneticMoments::NonCollinear(v) => {
                require_length("set_magmoms(noncollinear)", v.len(), self.size())?;
                self.magmoms = magmoms;
                Ok(())
            }
        }
    }

    pub fn set_collinear_magmoms(&mut self, moments: Vec<f64>) -> Result<()> {
        if moments.is_empty() {
            self.magmoms = MagneticMoments::None;
            return Ok(());
        }
        require_length("set_collinear_magmoms", moments.len(), self.size())?;
        self.magmoms = MagneticMoments::Collinear(moments);
        Ok(())
    }

    pub fn set_noncollinear_magmoms(&mut self, moments: Vec<Vec3>) -> Result<()> {
        if moments.is_empty() {
            self.magmoms = MagneticMoments::None;
            return Ok(());
        }
        require_length("set_noncollinear_magmoms", moments.len(), self.size())?;
        self.magmoms = MagneticMoments::NonCollinear(moments);
        Ok(())
    }

    pub fn set_array(&mut self, name: &str, data: Vec<f64>, ncols: usize) -> Result<()> {
        if is_reserved_array_name(name) {
            return Err(FastAtomsError::invalid_argument(format!(
                "set_array: '{}' is a built-in array; use its dedicated setter",
                name
            )));
        }
        if ncols == 0 {
            return Err(FastAtomsError::invalid_argument(
                "set_array: ncols must be at least 1",
            ));
        }
        let what = format!("set_array('{}')", name);
        require_length(&what, data.len(), self.size() * ncols)?;
        self.extra
            .insert(name.to_string(), ExtraArray { data, ncols });
        Ok(())
    }

    pub fn has_array(&self, name: &str) -> bool {
        self.extra.contains_key(name)
    }

    pub fn array(&self, name: &str) -> Result<&ExtraArray> {
        self.extra.get(name).ok_or_else(|| {
            FastAtomsError::out_of_range(format!("no per-atom array named '{}'", name))
        })
    }

    pub fn remove_array(&mut self, name: &str) {
        self.extra.remove(name);
    }

    pub fn array_names(&self) -> Vec<String> {
        self.extra.keys().cloned().collect()
    }

    // ---- Frame info ----

    pub fn info(&self) -> &Value {
        &self.info
    }

    pub fn info_mut(&mut self) -> &mut Value {
        &mut self.info
    }

    pub fn set_info(&mut self, info: Value) -> Result<()> {
        if !info.is_null() && !info.is_map() {
            return Err(FastAtomsError::invalid_argument(
                "Atoms::set_info: info must be a mapping",
            ));
        }
        self.info = if info.is_null() {
            Value::empty_map()
        } else {
            info
        };
        Ok(())
    }

    // ---- Geometry ----

    pub fn distance_vector(&self, i: usize, j: usize, mic: bool) -> Result<Vec3> {
        self.check_index(i)?;
        self.check_index(j)?;
        let dr = self.position(j) - self.position(i);
        Ok(if mic {
            self.cell.minimum_image(dr)
        } else {
            dr
        })
    }

    pub fn distance(&self, i: usize, j: usize, mic: bool) -> Result<f64> {
        Ok(self.distance_vector(i, j, mic)?.norm())
    }

    pub fn distances_from(&self, i: usize, mic: bool) -> Result<Vec<f64>> {
        self.check_index(i)?;
        let n = self.size();
        let ri = self.position(i);
        let mut out = Vec::with_capacity(n);
        for j in 0..n {
            let dr = self.position(j) - ri;
            let v = if mic {
                self.cell.minimum_image(dr)
            } else {
                dr
            };
            out.push(v.norm());
        }
        Ok(out)
    }

    pub fn all_distances(&self, mic: bool) -> Vec<f64> {
        let n = self.size();
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            let ri = self.position(i);
            for j in (i + 1)..n {
                let dr = self.position(j) - ri;
                let d = if mic {
                    self.cell.minimum_image(dr)
                } else {
                    dr
                }
                .norm();
                out[i * n + j] = d;
                out[j * n + i] = d;
            }
        }
        out
    }

    pub fn center_of_mass(&self) -> Vec3 {
        let mut sum = Vec3::default();
        let mut total = 0.0;
        for i in 0..self.size() {
            let m = self.mass_unchecked(i);
            sum += self.position(i) * m;
            total += m;
        }
        if total <= 0.0 {
            self.center_of_geometry()
        } else {
            sum / total
        }
    }

    pub fn center_of_geometry(&self) -> Vec3 {
        if self.empty() {
            return Vec3::default();
        }
        let mut sum = Vec3::default();
        for i in 0..self.size() {
            sum += self.position(i);
        }
        sum / (self.size() as f64)
    }

    pub fn moments_of_inertia_tensor(&self) -> Mat3 {
        let com = self.center_of_mass();
        let mut inertia = Mat3::default();
        for i in 0..self.size() {
            let r = self.position(i) - com;
            let m = self.mass_unchecked(i);
            inertia[(0, 0)] += m * (r.y * r.y + r.z * r.z);
            inertia[(1, 1)] += m * (r.x * r.x + r.z * r.z);
            inertia[(2, 2)] += m * (r.x * r.x + r.y * r.y);
            inertia[(0, 1)] -= m * r.x * r.y;
            inertia[(0, 2)] -= m * r.x * r.z;
            inertia[(1, 2)] -= m * r.y * r.z;
        }
        inertia[(1, 0)] = inertia[(0, 1)];
        inertia[(2, 0)] = inertia[(0, 2)];
        inertia[(2, 1)] = inertia[(1, 2)];
        inertia
    }

    pub fn translate(&mut self, shift: Vec3) {
        for i in 0..self.size() {
            self.positions[3 * i] += shift.x;
            self.positions[3 * i + 1] += shift.y;
            self.positions[3 * i + 2] += shift.z;
        }
    }

    pub fn translate_by(&mut self, shifts: &[f64]) -> Result<()> {
        require_length("translate", shifts.len(), 3 * self.size())?;
        for (p, &s) in self.positions.iter_mut().zip(shifts.iter()) {
            *p += s;
        }
        Ok(())
    }

    pub fn rotate_around(&mut self, angle: f64, axis: Vec3, center: Vec3) -> Result<()> {
        if axis.norm2() == 0.0 {
            return Err(FastAtomsError::invalid_argument(
                "rotate: the rotation axis must be non-zero",
            ));
        }
        let rot = rotation_matrix(axis, angle);
        for i in 0..self.size() {
            let r = (self.position(i) - center) * rot + center;
            self.set_position(i, r);
        }
        if !self.momenta.is_empty() {
            for i in 0..self.size() {
                let p = Vec3::load(&self.momenta[3 * i..3 * i + 3]) * rot;
                p.store(&mut self.momenta[3 * i..3 * i + 3]);
            }
        }
        self.magmoms.rotate_axial(rot);
        Ok(())
    }

    pub fn rotate(&mut self, angle: f64, axis: Vec3) -> Result<()> {
        let com = self.center_of_mass();
        self.rotate_around(angle, axis, com)
    }

    pub fn center(&mut self, vacuum: f64, axes: [bool; 3]) {
        if self.empty() {
            return;
        }
        if self.cell.is_invertible() {
            let mut matrix = *self.cell.matrix();
            if vacuum >= 0.0 {
                let scaled = self.scaled_positions(false).unwrap_or_default();
                let heights = self.cell.heights();
                for k in 0..3 {
                    if !axes[k] {
                        continue;
                    }
                    let mut lo = f64::MAX;
                    let mut hi = f64::MIN;
                    for i in 0..self.size() {
                        lo = lo.min(scaled[3 * i + k]);
                        hi = hi.max(scaled[3 * i + k]);
                    }
                    let extent = (hi - lo) * heights[k];
                    let target = extent + 2.0 * vacuum;
                    if heights[k] > 0.0 && target > 0.0 {
                        matrix.set_row(k, matrix.row(k) * (target / heights[k]));
                    }
                }
                self.cell.set_matrix(matrix);
            }
            let scaled = self.scaled_positions(false).unwrap_or_default();
            let mut shift = Vec3::default();
            for k in 0..3 {
                if !axes[k] {
                    continue;
                }
                let mut lo = f64::MAX;
                let mut hi = f64::MIN;
                for i in 0..self.size() {
                    lo = lo.min(scaled[3 * i + k]);
                    hi = hi.max(scaled[3 * i + k]);
                }
                shift += self.cell.matrix().row(k) * (0.5 - 0.5 * (lo + hi));
            }
            self.translate(shift);
            return;
        }

        let mut matrix = *self.cell.matrix();
        let mut lo = Vec3::new(f64::MAX, f64::MAX, f64::MAX);
        let mut hi = Vec3::new(f64::MIN, f64::MIN, f64::MIN);
        for i in 0..self.size() {
            let r = self.position(i);
            for k in 0..3 {
                lo[k] = lo[k].min(r[k]);
                hi[k] = hi[k].max(r[k]);
            }
        }
        let mut shift = Vec3::default();
        for k in 0..3 {
            if !axes[k] {
                continue;
            }
            let mut length = matrix.row(k).norm();
            if vacuum >= 0.0 {
                length = (hi[k] - lo[k]) + 2.0 * vacuum;
                let mut row = Vec3::default();
                row[k] = length;
                matrix.set_row(k, row);
            }
            shift[k] = 0.5 * length - 0.5 * (lo[k] + hi[k]);
        }
        self.cell.set_matrix(matrix);
        self.translate(shift);
    }

    // ---- Dynamics helpers ----

    pub fn kinetic_energy(&self) -> f64 {
        if self.momenta.is_empty() {
            return 0.0;
        }
        let mut total = 0.0;
        for i in 0..self.size() {
            let m = self.mass_unchecked(i);
            if m <= 0.0 {
                continue;
            }
            let p = Vec3::load(&self.momenta[3 * i..3 * i + 3]);
            total += p.norm2() / m;
        }
        0.5 * total
    }

    pub fn temperature(&self, dof: Option<i32>) -> f64 {
        let ndof = dof.unwrap_or_else(|| 3 * self.size() as i32);
        if ndof <= 0 {
            return 0.0;
        }
        2.0 * self.kinetic_energy() / ((ndof as f64) * units::kB)
    }

    pub fn total_momentum(&self) -> Vec3 {
        let mut total = Vec3::default();
        if self.momenta.is_empty() {
            return total;
        }
        for i in 0..self.size() {
            total += Vec3::load(&self.momenta[3 * i..3 * i + 3]);
        }
        total
    }

    pub fn zero_center_of_mass_momentum(&mut self) {
        if self.momenta.is_empty() || self.empty() {
            return;
        }
        let total_mass: f64 = (0..self.size()).map(|i| self.mass_unchecked(i)).sum();
        if total_mass <= 0.0 {
            return;
        }
        let v_cm = self.total_momentum() / total_mass;
        for i in 0..self.size() {
            let m = self.mass_unchecked(i);
            let p = Vec3::load(&self.momenta[3 * i..3 * i + 3]) - v_cm * m;
            p.store(&mut self.momenta[3 * i..3 * i + 3]);
        }
    }

    // ---- Composition ----

    pub fn append(&mut self, number: i32, position: Vec3) -> Result<()> {
        if number < 0 || number > MAX_ATOMIC_NUMBER as i32 {
            return Err(FastAtomsError::invalid_argument(format!(
                "append: atomic number {} is out of range",
                number
            )));
        }
        self.numbers.push(number);
        self.positions.push(position.x);
        self.positions.push(position.y);
        self.positions.push(position.z);
        self.resize_optional(self.numbers.len());
        self.bump_generation();
        Ok(())
    }

    pub fn append_symbol(&mut self, symbol: &str, position: Vec3) -> Result<()> {
        let z = number_from_symbol(symbol)?;
        self.append(z, position)
    }

    pub fn extend(&mut self, other: &Atoms) {
        let n_this = self.size();
        let n_other = other.size();
        if n_other == 0 {
            return;
        }

        self.numbers.extend_from_slice(&other.numbers);
        self.positions.extend_from_slice(&other.positions);

        if !self.masses.is_empty() || !other.masses.is_empty() {
            let mut mine = self.masses();
            mine.extend_from_slice(&other.masses());
            self.masses = mine;
        }
        merge_optional(&mut self.momenta, &other.momenta, n_this, n_other, 3, 0.0);
        merge_optional(&mut self.charges, &other.charges, n_this, n_other, 1, 0.0);
        merge_optional(&mut self.tags, &other.tags, n_this, n_other, 1, 0);
        self.magmoms.extend_with(&other.magmoms, n_this, n_other);

        for (name, array) in &mut self.extra {
            if let Some(other_arr) = other.extra.get(name) {
                if other_arr.ncols == array.ncols {
                    array.data.extend_from_slice(&other_arr.data);
                    continue;
                }
            }
            array
                .data
                .resize(array.data.len() + n_other * array.ncols, 0.0);
        }
        for (name, array) in &other.extra {
            if self.extra.contains_key(name) {
                continue;
            }
            let mut data = vec![0.0; n_this * array.ncols];
            data.extend_from_slice(&array.data);
            self.extra.insert(
                name.clone(),
                ExtraArray {
                    data,
                    ncols: array.ncols,
                },
            );
        }
        self.bump_generation();
    }

    pub fn subset(&self, indices: &[usize]) -> Result<Atoms> {
        for &i in indices {
            self.check_index(i)?;
        }
        let mut out = Atoms::default();
        out.numbers = gather(&self.numbers, 1, indices);
        out.positions = gather(&self.positions, 3, indices);
        out.masses = gather(&self.masses, 1, indices);
        out.momenta = gather(&self.momenta, 3, indices);
        out.charges = gather(&self.charges, 1, indices);
        out.tags = gather(&self.tags, 1, indices);
        out.magmoms = self.magmoms.subset(indices);
        for (name, array) in &self.extra {
            out.extra.insert(
                name.clone(),
                ExtraArray {
                    data: gather(&array.data, array.ncols, indices),
                    ncols: array.ncols,
                },
            );
        }
        out.cell = self.cell;
        Ok(out)
    }

    pub fn remove(&mut self, mut indices: Vec<usize>) -> Result<()> {
        indices.sort_unstable();
        indices.dedup();
        if let Some(&last) = indices.last() {
            self.check_index(last)?;
        }
        let mut keep = Vec::with_capacity(self.size() - indices.len());
        let mut next = 0usize;
        for i in 0..self.size() {
            if next < indices.len() && indices[next] == i {
                next += 1;
                continue;
            }
            keep.push(i);
        }
        let next_gen = self.generation.wrapping_add(1);
        let saved_info = self.info.clone();
        let saved_calc = self.calculator.clone();
        *self = self.subset(&keep)?;
        self.info = saved_info;
        self.calculator = saved_calc;
        self.generation = next_gen;
        Ok(())
    }

    pub fn repeat(&self, nx: usize, ny: usize, nz: usize) -> Result<Atoms> {
        if nx < 1 || ny < 1 || nz < 1 {
            return Err(FastAtomsError::invalid_argument(
                "repeat: all repetition counts must be at least 1",
            ));
        }
        let n = self.size();
        let images = nx * ny * nz;
        let mut out = Atoms::default();
        out.numbers.reserve(n * images);
        out.positions.reserve(3 * n * images);

        let m = *self.cell.matrix();
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let shift =
                        m.row(0) * (ix as f64) + m.row(1) * (iy as f64) + m.row(2) * (iz as f64);
                    for i in 0..n {
                        out.numbers.push(self.numbers[i]);
                        let r = self.position(i) + shift;
                        out.positions.push(r.x);
                        out.positions.push(r.y);
                        out.positions.push(r.z);
                    }
                }
            }
        }

        fn tile<T: Copy>(src: &[T], images: usize) -> Vec<T> {
            if src.is_empty() {
                return Vec::new();
            }
            let mut out = Vec::with_capacity(src.len() * images);
            for _ in 0..images {
                out.extend_from_slice(src);
            }
            out
        }

        out.masses = tile(&self.masses, images);
        out.momenta = tile(&self.momenta, images);
        out.charges = tile(&self.charges, images);
        out.tags = tile(&self.tags, images);
        out.magmoms = self.magmoms.tile(images);
        for (name, array) in &self.extra {
            out.extra.insert(
                name.clone(),
                ExtraArray {
                    data: tile(&array.data, images),
                    ncols: array.ncols,
                },
            );
        }

        out.cell = self.cell;
        out.cell.set_matrix(Mat3::from_rows(
            m.row(0) * (nx as f64),
            m.row(1) * (ny as f64),
            m.row(2) * (nz as f64),
        ));
        out.info = self.info.clone();
        Ok(out)
    }

    // ---- Calculator ----

    pub fn set_calculator(&mut self, calculator: Option<Arc<Mutex<dyn Calculator>>>) {
        self.calculator = calculator;
    }

    pub fn calculator(&self) -> Option<&Arc<Mutex<dyn Calculator>>> {
        self.calculator.as_ref()
    }

    pub fn has_calculator(&self) -> bool {
        self.calculator.is_some()
    }

    fn clone_calculator(&self) -> Result<Arc<Mutex<dyn Calculator>>> {
        self.calculator.clone().ok_or_else(|| {
            FastAtomsError::calculator(
                "no calculator is attached to this Atoms object; assign one with set_calculator() (Python: atoms.calc = ...)",
            )
        })
    }

    pub fn get_potential_energy(&mut self, force_consistent: bool) -> Result<f64> {
        let calc = self.clone_calculator()?;
        let mut guard = calc
            .lock()
            .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
        guard.get_potential_energy(self, force_consistent)
    }

    pub fn get_forces(&mut self) -> Result<Vec<f64>> {
        let calc = self.clone_calculator()?;
        let mut forces = {
            let mut guard = calc
                .lock()
                .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
            guard.get_forces(self)?
        };
        self.adjust_forces(&mut forces)?;
        Ok(forces)
    }

    pub fn get_stress(&mut self) -> Result<[f64; 6]> {
        let calc = self.clone_calculator()?;
        let mut guard = calc
            .lock()
            .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
        guard.get_stress(self)
    }

    // ---- Constraints ----

    pub fn set_constraints(&mut self, constraints: ConstraintList) -> Result<()> {
        let n = self.size();
        for constraint in &constraints {
            constraint.require_fits(n)?;
        }
        self.constraints = constraints;
        Ok(())
    }

    pub fn add_constraint(&mut self, constraint: Arc<dyn Constraint>) -> Result<()> {
        constraint.require_fits(self.size())?;
        self.constraints.push(constraint);
        Ok(())
    }

    pub fn clear_constraints(&mut self) {
        self.constraints.clear();
    }

    pub fn constraints(&self) -> &ConstraintList {
        &self.constraints
    }

    pub fn has_constraints(&self) -> bool {
        !self.constraints.is_empty()
    }

    pub fn adjust_forces(&self, forces: &mut [f64]) -> Result<()> {
        adjust_forces(&self.constraints, self.size(), forces)
    }

    pub fn adjust_positions(&self, reference: &[f64], positions: &mut [f64]) -> Result<()> {
        adjust_positions(&self.constraints, self.size(), reference, positions)
    }

    pub fn adjust_momenta(&self, momenta: &mut [f64]) -> Result<()> {
        adjust_momenta(&self.constraints, self.size(), momenta)
    }

    pub fn constrained_degrees_of_freedom(&self) -> Result<i32> {
        removed_degrees_of_freedom(&self.constraints, self.size())
    }

    pub fn free_translations(&self) -> Result<i32> {
        free_translations(&self.constraints, self.size())
    }

    pub fn move_to(&mut self, positions: &[f64]) -> Result<()> {
        if self.constraints.is_empty() {
            return self.set_positions(positions);
        }
        let mut allowed = positions.to_vec();
        self.adjust_positions(&self.positions, &mut allowed)?;
        self.set_positions(&allowed)
    }

    pub fn copy_without_calculator(&self) -> Self {
        let mut out = self.clone();
        out.set_calculator(None);
        out
    }

    /// Copy fields from `other` into `self` while preserving `numbers` and `positions`
    /// buffer allocations when the atom count is unchanged.
    pub fn sync_from(&mut self, other: Atoms) {
        let mut reallocated = false;
        if self.numbers.len() == other.numbers.len() {
            self.numbers.clear();
            self.numbers.extend_from_slice(&other.numbers);
        } else {
            self.numbers = other.numbers;
            reallocated = true;
        }
        if self.positions.len() == other.positions.len() {
            self.positions.clear();
            self.positions.extend_from_slice(&other.positions);
        } else {
            self.positions = other.positions;
            reallocated = true;
        }
        self.masses = other.masses;
        self.momenta = other.momenta;
        self.charges = other.charges;
        self.magmoms = other.magmoms;
        self.info = other.info;
        self.tags = other.tags;
        self.extra = other.extra;
        self.cell = other.cell;
        self.calculator = other.calculator;
        self.constraints = other.constraints;
        if reallocated {
            self.bump_generation();
        }
    }

    pub fn builder() -> AtomsBuilder {
        AtomsBuilder::default()
    }

    pub fn to_string(&self) -> String {
        let mut out = format!("Atoms({}, n={}", self.formula(), self.size());
        if !self.cell.is_zero() {
            let l = self.cell.lengths();
            out.push_str(&format!(", cell=[{:.4}, {:.4}, {:.4}]", l.x, l.y, l.z));
        }
        let p = self.cell.pbc();
        out.push_str(&format!(
            ", pbc=[{}, {}, {}])",
            if p[0] { "True" } else { "False" },
            if p[1] { "True" } else { "False" },
            if p[2] { "True" } else { "False" }
        ));
        out
    }
}

/// Fluent builder for [`Atoms`].
#[derive(Default)]
pub struct AtomsBuilder {
    numbers: Option<Vec<i32>>,
    symbols: Option<Vec<String>>,
    positions: Vec<f64>,
    cell: Cell,
    pbc: Option<[bool; 3]>,
    masses: Option<Vec<f64>>,
    charges: Option<Vec<f64>>,
    tags: Option<Vec<i32>>,
    constraints: ConstraintList,
}

impl AtomsBuilder {
    pub fn numbers(mut self, numbers: Vec<i32>) -> Self {
        self.numbers = Some(numbers);
        self.symbols = None;
        self
    }

    pub fn symbols(mut self, symbols: &[&str]) -> Self {
        self.symbols = Some(symbols.iter().map(|s| (*s).to_string()).collect());
        self.numbers = None;
        self
    }

    pub fn positions(mut self, positions: Vec<f64>) -> Self {
        self.positions = positions;
        self
    }

    pub fn cell(mut self, cell: Cell) -> Self {
        self.cell = cell;
        self
    }

    pub fn pbc(mut self, pbc: [bool; 3]) -> Self {
        self.pbc = Some(pbc);
        self
    }

    pub fn masses(mut self, masses: Vec<f64>) -> Self {
        self.masses = Some(masses);
        self
    }

    pub fn charges(mut self, charges: Vec<f64>) -> Self {
        self.charges = Some(charges);
        self
    }

    pub fn tags(mut self, tags: Vec<i32>) -> Self {
        self.tags = Some(tags);
        self
    }

    pub fn constraint(mut self, constraint: Arc<dyn Constraint>) -> Self {
        self.constraints.push(constraint);
        self
    }

    pub fn build(mut self) -> Result<Atoms> {
        if let Some(pbc) = self.pbc {
            self.cell.set_pbc(pbc);
        }
        let mut atoms = if let Some(symbols) = self.symbols {
            Atoms::from_symbols(&symbols, self.positions, self.cell)?
        } else if let Some(numbers) = self.numbers {
            Atoms::new(numbers, self.positions, self.cell)?
        } else {
            return Err(FastAtomsError::invalid_argument(
                "AtomsBuilder: specify either symbols or numbers",
            ));
        };
        if let Some(masses) = self.masses {
            atoms.set_masses(&masses)?;
        }
        if let Some(charges) = self.charges {
            atoms.set_charges(&charges)?;
        }
        if let Some(tags) = self.tags {
            atoms.set_tags(&tags)?;
        }
        if !self.constraints.is_empty() {
            atoms.set_constraints(self.constraints)?;
        }
        Ok(atoms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::constraints::FixAtoms;

    #[test]
    fn atoms_builder_constructs_configured_structure() {
        let atoms = Atoms::builder()
            .symbols(&["O", "H", "H"])
            .positions(vec![0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0])
            .cell(Cell::cubic(10.0))
            .pbc([true, true, true])
            .charges(vec![-0.8, 0.4, 0.4])
            .tags(vec![1, 2, 2])
            .constraint(Arc::new(FixAtoms::new(vec![0])))
            .build()
            .unwrap();

        assert_eq!(atoms.size(), 3);
        assert_eq!(atoms.formula(), "H2O");
        assert!(atoms.has_charges());
        assert!(atoms.has_tags());
        assert!(atoms.has_constraints());
    }

    #[test]
    fn atoms_generation_bumps_on_structural_mutations() {
        let mut atoms = Atoms::default();
        let g0 = atoms.generation();
        atoms.reserve(4);
        assert!(atoms.generation() > g0);
        let g1 = atoms.generation();
        atoms.append(14, Vec3::default()).unwrap();
        assert!(atoms.generation() > g1);
        let g2 = atoms.generation();
        let other = Atoms::from_symbols(&["Si".into()], vec![1.0, 1.0, 1.0], Cell::default()).unwrap();
        atoms.extend(&other);
        assert!(atoms.generation() > g2);
        let g3 = atoms.generation();
        atoms.remove(vec![0]).unwrap();
        assert!(atoms.generation() > g3);
        let g4 = atoms.generation();
        atoms.clear();
        assert!(atoms.generation() > g4);
    }
}
