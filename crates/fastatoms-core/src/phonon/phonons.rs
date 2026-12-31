use std::f64::consts::TAU;
use std::fmt;
use std::sync::{Arc, Mutex};

use num_complex::Complex64;
use rayon::prelude::*;

use crate::calculators::Calculator;
use crate::core::atoms::Atoms;
use crate::core::units;
use crate::core::vec3::{dot, Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::{PhononParameters, SimulationParameters, Value};
use crate::phonon::eigen::{hermitian_eigen_default, ComplexMatrix};
use crate::phonon::force_constants::ForceConstants;
use crate::phonon::supercell::{make_supercell, SupercellMap};
use crate::phonon::symmetry::{find_symmetry, mapping_operation, site_symmetry, SymmetryDataset};

#[inline]
fn frequency_to_terahertz() -> f64 {
    units::fs * 1000.0 / TAU
}

fn outer(a: Vec3, b: Vec3) -> Mat3 {
    Mat3::new(
        a.x * b.x,
        a.x * b.y,
        a.x * b.z,
        a.y * b.x,
        a.y * b.y,
        a.y * b.z,
        a.z * b.x,
        a.z * b.y,
        a.z * b.z,
    )
}

fn span_rank(vectors: &[Vec3], tolerance: f64) -> usize {
    let mut basis: Vec<Vec3> = Vec::with_capacity(3);
    for &mut_v in vectors {
        let mut v = mut_v;
        for &b in &basis {
            v -= b * dot(v, b);
        }
        let length = v.norm();
        if length > tolerance {
            basis.push(v / length);
        }
        if basis.len() == 3 {
            break;
        }
    }
    basis.len()
}

/// One displaced configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Displacement {
    pub atom: usize,
    pub vector: Vec3,
}

/// Frequencies and polarisation vectors at one q-point.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhononModes {
    pub frequencies: Vec<f64>,
    pub squared_frequencies: Vec<f64>,
    pub eigenvectors: ComplexMatrix,
}

/// Phonon dispersion evaluated along a high-symmetry reciprocal-space path.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BandStructureResult {
    pub qpoints: Vec<Vec3>,
    pub distances: Vec<f64>,
    pub special_distances: Vec<f64>,
    pub special_labels: Vec<String>,
    pub path: String,
    pub frequencies: Vec<Vec<f64>>,
}

/// Phonon frequencies (and optional eigenvectors) on a uniform q-mesh.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhononMesh {
    pub mesh: [usize; 3],
    pub unit_cell_size: usize,
    pub qpoints: Vec<Vec3>,
    pub weights: Vec<usize>,
    pub frequencies: Vec<Vec<f64>>,
    pub eigenvectors: Option<Vec<ComplexMatrix>>,
}

#[derive(Clone, Copy, Debug)]
struct DisplacementGroup {
    atom: usize,
    direction: Vec3,
    plus: usize,
    minus: isize,
}

#[derive(Clone, Debug)]
pub struct Phonons {
    unit_cell: Atoms,
    parameters: Value,
    supercell: SupercellMap,
    symmetry: SymmetryDataset,
    displacements: Vec<Displacement>,
    groups: Vec<DisplacementGroup>,
    force_constants: ForceConstants,
    equilibrium_forces: Vec<f64>,
    shortest_vectors: Vec<Vec<([i32; 3], f64)>>,
    nac: Option<crate::phonon::nac::NacParameters>,
}

impl Phonons {
    pub const K_THZ_TO_WAVENUMBER: f64 = 33.35641;
    pub const K_THZ_TO_MILLI_ELECTRON_VOLT: f64 = 4.135667696;

    pub fn new(unit_cell: Atoms, parameters: Value) -> Result<Self> {
        let params = if parameters.is_null() {
            Value::empty_map()
        } else if parameters.is_map() {
            parameters
        } else {
            return Err(FastAtomsError::phonon(format!(
                "phonon parameters must be a mapping, got {}",
                parameters.type_name()
            )));
        };

        if unit_cell.empty() {
            return Err(FastAtomsError::phonon(
                "phonons: cannot compute phonons for an empty structure",
            ));
        }
        if !unit_cell.cell().is_invertible() || !unit_cell.cell().any_pbc() {
            return Err(FastAtomsError::phonon(
                "phonons: phonons need a periodic structure with a full 3x3 cell",
            ));
        }

        let sc_mat = supercell_matrix_from(&params)?;
        let sym_tol = symmetry_tolerance_from(&params)?;
        let supercell = make_supercell(&unit_cell, &sc_mat)?;
        let symmetry = if supercell.atoms.has_magmoms() {
            // Preserve magnetic order: retain only spatial operations that leave
            // the magnetic configuration invariant (unitary or anti-unitary).
            let msg = crate::symmetry::magnetic::find_magnetic_symmetry(
                &supercell.atoms,
                sym_tol,
                1e-3,
                false,
            )?;
            let mut ops = Vec::new();
            for mop in msg.operations {
                let dup = ops.iter().any(|e: &crate::symmetry::SymmetryOperation| {
                    e.atom_map == mop.atom_map
                        && (0..9).all(|k| (e.rotation.m[k] - mop.rotation.m[k]).abs() < 1e-4)
                        && (e.translation - mop.translation).norm() < 1e-4
                });
                if !dup {
                    ops.push(crate::symmetry::SymmetryOperation {
                        rotation: mop.rotation,
                        cartesian_rotation: mop.cartesian_rotation,
                        translation: mop.translation,
                        atom_map: mop.atom_map,
                    });
                }
            }
            let mut point_group: Vec<Mat3> = Vec::new();
            for op in &ops {
                if !point_group.iter().any(|k| *k == op.rotation) {
                    point_group.push(op.rotation);
                }
            }
            let count = supercell.atoms.size();
            let mut parent: Vec<usize> = (0..count).collect();
            let root = |p: &mut [usize], mut i: usize| {
                while p[i] != i {
                    p[i] = p[p[i]];
                    i = p[i];
                }
                i
            };
            for op in &ops {
                for i in 0..count {
                    let a = root(&mut parent, i);
                    let b = root(&mut parent, op.atom_map[i]);
                    if a != b {
                        parent[a.max(b)] = a.min(b);
                    }
                }
            }
            let equivalent_atoms: Vec<usize> = (0..count).map(|i| root(&mut parent, i)).collect();
            let independent_atoms: Vec<usize> = equivalent_atoms
                .iter()
                .enumerate()
                .filter_map(|(i, &r)| if r == i { Some(i) } else { None })
                .collect();
            SymmetryDataset {
                operations: ops,
                point_group,
                equivalent_atoms,
                independent_atoms,
                tolerance: sym_tol,
            }
        } else {
            find_symmetry(&supercell.atoms, sym_tol)?
        };

        let mut out = Self {
            unit_cell,
            parameters: params,
            supercell,
            symmetry,
            displacements: Vec::new(),
            groups: Vec::new(),
            force_constants: ForceConstants::default(),
            equilibrium_forces: Vec::new(),
            shortest_vectors: Vec::new(),
            nac: None,
        };
        out.build_displacements()?;
        out.build_shortest_vectors();
        Ok(out)
    }

    fn parameter<'a>(&'a self, key: &str) -> &'a Value {
        self.parameters.find(key).unwrap_or_else(|| Value::null())
    }

    fn fail(&self, message: &str) -> FastAtomsError {
        FastAtomsError::phonon(format!("phonons: {}", message))
    }

    pub fn unit_cell(&self) -> &Atoms {
        &self.unit_cell
    }

    pub fn supercell(&self) -> &SupercellMap {
        &self.supercell
    }

    pub fn symmetry(&self) -> &SymmetryDataset {
        &self.symmetry
    }

    /// Attach Born effective charges and dielectric tensor for LO-TO splitting.
    pub fn set_nac(&mut self, nac: Option<crate::phonon::nac::NacParameters>) {
        self.nac = nac;
    }

    pub fn nac(&self) -> Option<&crate::phonon::nac::NacParameters> {
        self.nac.as_ref()
    }

    pub fn supercell_matrix(&self) -> Result<Mat3> {
        supercell_matrix_from(&self.parameters)
    }

    pub fn displacement_distance(&self) -> Result<f64> {
        let value = self.parameter("displacement").value_or_f64(0.01)?;
        if !(value > 0.0) {
            return Err(self.fail("'displacement' must be positive"));
        }
        Ok(value)
    }

    pub fn symmetry_tolerance(&self) -> Result<f64> {
        symmetry_tolerance_from(&self.parameters)
    }

    pub fn use_symmetry(&self) -> bool {
        self.parameter("symmetry").value_or_bool(true).unwrap_or(true)
    }

    pub fn central_differences(&self) -> bool {
        self.parameter("central").value_or_bool(true).unwrap_or(true)
    }

    pub fn acoustic_sum_rule(&self) -> bool {
        self.parameter("acoustic_sum_rule")
            .value_or_bool(true)
            .unwrap_or(true)
    }

    pub fn displacements(&self) -> &[Displacement] {
        &self.displacements
    }

    pub fn displaced_supercells(&self) -> Vec<Atoms> {
        let mut configurations = Vec::with_capacity(self.displacements.len());
        for d in &self.displacements {
            let mut moved = self.supercell.atoms.clone();
            moved.set_calculator(None);
            let pos = moved.position(d.atom) + d.vector;
            moved.set_position(d.atom, pos);
            configurations.push(moved);
        }
        configurations
    }

    pub fn calculation_count(&self) -> usize {
        self.displacements.len()
    }

    pub fn calculation_count_without_symmetry(&self) -> usize {
        let per_direction = if self.central_differences() { 2 } else { 1 };
        3 * self.supercell.unit_cell_size * per_direction
    }

    fn build_displacements(&mut self) -> Result<()> {
        self.displacements.clear();
        self.groups.clear();

        let distance = self.displacement_distance()?;
        let central = self.central_differences();
        let use_sym = self.parameter("symmetry").value_or_bool(true)?;
        let axes = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ];

        let mut atoms_to_displace = Vec::new();
        for atom in 0..self.supercell.unit_cell_size {
            if !use_sym || self.symmetry.equivalent_atoms[atom] == atom {
                atoms_to_displace.push(atom);
            }
        }

        for atom in atoms_to_displace {
            let mut directions = Vec::new();
            if use_sym {
                let site = site_symmetry(&self.symmetry, atom);
                let mut spanned: Vec<Vec3> = Vec::new();
                for &axis in &axes {
                    if span_rank(&spanned, 1e-6) == 3 {
                        break;
                    }
                    let mut extended = spanned.clone();
                    for op in &site {
                        extended.push(axis * op.cartesian_rotation);
                    }
                    if span_rank(&extended, 1e-6) > span_rank(&spanned, 1e-6) {
                        directions.push(axis);
                        spanned = extended;
                    }
                }
                if span_rank(&spanned, 1e-6) < 3 {
                    directions = axes.to_vec();
                }
            } else {
                directions = axes.to_vec();
            }

            for direction in directions {
                let plus = self.displacements.len();
                self.displacements.push(Displacement {
                    atom,
                    vector: direction * distance,
                });
                let minus = if central {
                    let idx = self.displacements.len() as isize;
                    self.displacements.push(Displacement {
                        atom,
                        vector: direction * (-distance),
                    });
                    idx
                } else {
                    -1
                };
                self.groups.push(DisplacementGroup {
                    atom,
                    direction,
                    plus,
                    minus,
                });
            }
        }
        Ok(())
    }

    pub fn run(&mut self, calculator: Option<Arc<Mutex<dyn Calculator>>>) -> Result<()> {
        let calc = match calculator {
            Some(c) => c,
            None => self.unit_cell.calculator().cloned().ok_or_else(|| {
                self.fail("no calculator: attach one to the structure or pass it to run()")
            })?,
        };
        let mut batch = crate::calculators::batch::ParallelBatchCalculator::new(calc);
        self.run_batch(&mut batch)
    }

    /// Evaluate all symmetry-reduced finite displacements using a
    /// [`BatchCalculator`] (parallel `rayon`, isolated DFT subdirectories, or
    /// batched MLIP evaluation).
    pub fn run_batch(
        &mut self,
        batch: &mut dyn crate::calculators::batch::BatchCalculator,
    ) -> Result<()> {
        let props = crate::calculators::batch::PropertySet::FORCES;
        if !self.central_differences() {
            let mut ref_batch = vec![self.supercell.atoms.clone()];
            let res = batch.calculate_batch(&mut ref_batch, props)?;
            self.equilibrium_forces = res[0].forces.clone();
        } else {
            // Central differences cancel F(0) identically; no redundant equilibrium call needed.
            self.equilibrium_forces = vec![0.0; 3 * self.supercell.size()];
        }

        let mut structures: Vec<Atoms> = self
            .displacements
            .iter()
            .map(|d| {
                let mut moved = self.supercell.atoms.clone();
                let pos = moved.position(d.atom) + d.vector;
                moved.set_position(d.atom, pos);
                moved
            })
            .collect();

        let results = batch.calculate_batch(&mut structures, props)?;
        let forces: Vec<Vec<f64>> = results.into_iter().map(|r| r.forces).collect();
        self.solve_force_constants(&forces)
    }

    /// Import precomputed harmonic force constants directly (either compact
    /// `unit_cell_size × supercell_size` or full `supercell_size × supercell_size`),
    /// enabling analysis/bands/DOS/BTE from saved `.fa_fc2` or Phonopy files
    /// without re-running displacements.
    pub fn set_force_constants(&mut self, force_constants: ForceConstants) -> Result<()> {
        let np = self.supercell.unit_cell_size;
        let ns = self.supercell.size();
        let mut compact = if force_constants.rows() == np && force_constants.columns() == ns {
            force_constants
        } else if force_constants.rows() == ns && force_constants.columns() == ns {
            let mut out = ForceConstants::new(np, ns);
            for a in 0..np {
                for j in 0..ns {
                    *out.block_mut(a, j) = *force_constants.block(a, j);
                }
            }
            out
        } else {
            return Err(self.fail(&format!(
                "set_force_constants: expected ({}x{}) or ({}x{}), got ({}x{})",
                np,
                ns,
                ns,
                ns,
                force_constants.rows(),
                force_constants.columns()
            )));
        };
        if self.acoustic_sum_rule() {
            compact.apply_acoustic_sum_rule();
        }
        self.force_constants = compact;
        Ok(())
    }

    pub fn set_forces(
        &mut self,
        forces: &[Vec<f64>],
        equilibrium_forces: &[f64],
    ) -> Result<()> {
        if forces.len() != self.displacements.len() {
            return Err(self.fail(&format!(
                "expected {} force sets, got {}",
                self.displacements.len(),
                forces.len()
            )));
        }
        if !equilibrium_forces.is_empty() {
            if equilibrium_forces.len() != 3 * self.supercell.size() {
                return Err(self.fail("the equilibrium forces have the wrong length"));
            }
            self.equilibrium_forces = equilibrium_forces.to_vec();
        } else if self.equilibrium_forces.is_empty() {
            if !self.central_differences() {
                return Err(self.fail("one-sided differences need the equilibrium forces as well"));
            }
            self.equilibrium_forces = vec![0.0; 3 * self.supercell.size()];
        }
        self.solve_force_constants(forces)
    }

    pub fn has_force_constants(&self) -> bool {
        !self.force_constants.empty()
    }

    pub fn force_constants(&self) -> Result<&ForceConstants> {
        if self.force_constants.empty() {
            return Err(self.fail("no force constants yet; call run() or set_forces() first"));
        }
        Ok(&self.force_constants)
    }

    pub fn equilibrium_forces(&self) -> &[f64] {
        &self.equilibrium_forces
    }

    pub fn residual_force(&self) -> f64 {
        let mut largest = 0.0f64;
        for chunk in self.equilibrium_forces.chunks_exact(3) {
            largest = largest.max(Vec3::load(chunk).norm());
        }
        largest
    }

    /// Borrow the precomputed Wigner-Seitz shortest-vector table for use by
    /// downstream modules (e.g., analytical group velocities).
    pub(crate) fn shortest_vectors_ref(&self) -> &[Vec<([i32; 3], f64)>] {
        &self.shortest_vectors
    }

    fn solve_force_constants(&mut self, forces: &[Vec<f64>]) -> Result<()> {
        let total = self.supercell.size();
        for set in forces {
            if set.len() != 3 * total {
                return Err(self.fail(&format!(
                    "a force set has the wrong length: expected {}",
                    3 * total
                )));
            }
        }
        if self.equilibrium_forces.len() != 3 * total {
            self.equilibrium_forces = vec![0.0; 3 * total];
        }

        self.force_constants = ForceConstants::new(self.supercell.unit_cell_size, total);
        let mut solved = vec![false; self.supercell.unit_cell_size];

        let mut displaced_atoms = Vec::new();
        for group in &self.groups {
            if !displaced_atoms.contains(&group.atom) {
                displaced_atoms.push(group.atom);
            }
        }

        let distance = self.displacement_distance()?;
        let use_sym = self.use_symmetry();

        for atom in displaced_atoms {
            let site = if use_sym {
                site_symmetry(&self.symmetry, atom)
            } else {
                Vec::new()
            };

            let mut normal = Mat3::default();
            let mut right = vec![Mat3::default(); total];

            let mut add_measurement = |d: Vec3, response: &[f64], permutation: &[usize]| {
                let contribution = outer(d, d);
                for k in 0..9 {
                    normal.m[k] += contribution.m[k];
                }
                for j in 0..total {
                    let force = Vec3::load(&response[3 * j..3 * j + 3]);
                    let term = outer(d, force);
                    let dst = if permutation.is_empty() {
                        j
                    } else {
                        permutation[j]
                    };
                    for k in 0..9 {
                        right[dst].m[k] -= term.m[k];
                    }
                }
            };

            for group in &self.groups {
                if group.atom != atom {
                    continue;
                }
                let mut response = vec![0.0; 3 * total];
                let plus = &forces[group.plus];
                if group.minus >= 0 {
                    let minus = &forces[group.minus as usize];
                    for k in 0..response.len() {
                        response[k] = 0.5 * (plus[k] - minus[k]);
                    }
                } else {
                    for k in 0..response.len() {
                        response[k] = plus[k] - self.equilibrium_forces[k];
                    }
                }

                let vector = group.direction * distance;
                add_measurement(vector, &response, &[]);

                for op in &site {
                    if op.is_pure_translation(1e-8) {
                        continue;
                    }
                    let rotation = op.cartesian_rotation;
                    let mut rotated = vec![0.0; 3 * total];
                    for j in 0..total {
                        let force = Vec3::load(&response[3 * j..3 * j + 3]);
                        (force * rotation).store(&mut rotated[3 * j..3 * j + 3]);
                    }
                    add_measurement(vector * rotation, &rotated, &op.atom_map);
                }
            }

            if normal.determinant().abs() < 1e-20 {
                return Err(self.fail(&format!(
                    "the displacements for atom {} do not span three dimensions; try symmetry: false",
                    atom
                )));
            }
            let inverse_normal = normal.inverse();
            for j in 0..total {
                *self.force_constants.block_mut(atom, j) = inverse_normal * right[j];
            }
            solved[atom] = true;
        }

        for atom in 0..self.supercell.unit_cell_size {
            if solved[atom] {
                continue;
            }
            let representative = self.symmetry.equivalent_atoms[atom];
            if !solved[representative] {
                return Err(self.fail(&format!(
                    "atom {} has no solved representative",
                    atom
                )));
            }
            let op = mapping_operation(&self.symmetry, representative, atom).ok_or_else(|| {
                self.fail(&format!(
                    "no symmetry operation maps atom {} onto atom {}",
                    representative, atom
                ))
            })?;

            let mut inverse_map = vec![0usize; total];
            for j in 0..total {
                inverse_map[op.atom_map[j]] = j;
            }
            let rotation = op.cartesian_rotation;
            let transposed = rotation.transposed();
            for j in 0..total {
                let rep_block = *self.force_constants.block(representative, inverse_map[j]);
                *self.force_constants.block_mut(atom, j) = transposed * rep_block * rotation;
            }
            solved[atom] = true;
        }

        if self.acoustic_sum_rule() {
            self.force_constants.apply_acoustic_sum_rule();
        }
        Ok(())
    }

    fn build_shortest_vectors(&mut self) {
        let rows = self.supercell.unit_cell_size;
        let total = self.supercell.size();
        self.shortest_vectors = vec![Vec::new(); rows * total];

        let super_matrix = *self.supercell.atoms.cell().matrix();
        let transformation = self.supercell.transformation;

        for a in 0..rows {
            let origin = self.supercell.atoms.position(a);
            for j in 0..total {
                let offset = self.supercell.atoms.position(j) - origin;
                let mut shortest = f64::MAX;
                let mut best: Vec<[i32; 3]> = Vec::new();
                for m0 in -1..=1 {
                    for m1 in -1..=1 {
                        for m2 in -1..=1 {
                            let shift = super_matrix.row(0) * (m0 as f64)
                                + super_matrix.row(1) * (m1 as f64)
                                + super_matrix.row(2) * (m2 as f64);
                            let length = (offset + shift).norm();
                            if length < shortest - 1e-6 {
                                shortest = length;
                                best.clear();
                            }
                            if length < shortest + 1e-6 {
                                let m = Vec3::new(m0 as f64, m1 as f64, m2 as f64);
                                let in_unit_cell = m * transformation;
                                let base = self.supercell.lattice_point[j];
                                best.push([
                                    base[0] + in_unit_cell.x.round_ties_even() as i32,
                                    base[1] + in_unit_cell.y.round_ties_even() as i32,
                                    base[2] + in_unit_cell.z.round_ties_even() as i32,
                                ]);
                            }
                        }
                    }
                }
                let weight = 1.0 / (best.len() as f64);
                let entry = &mut self.shortest_vectors[a * total + j];
                entry.reserve(best.len());
                for lattice in best {
                    entry.push((lattice, weight));
                }
            }
        }
    }

    pub fn dynamical_matrix(&self, q: &Vec3) -> Result<ComplexMatrix> {
        self.dynamical_matrix_with_direction(q, None)
    }

    /// Construct `D(q)` with optional Cartesian direction `q_dir` for the
    /// non-analytical LO-TO correction at `q -> 0`.
    pub fn dynamical_matrix_with_direction(
        &self,
        q: &Vec3,
        q_dir: Option<Vec3>,
    ) -> Result<ComplexMatrix> {
        let constants = self.force_constants()?;
        let natoms = self.supercell.unit_cell_size;
        let total = self.supercell.size();
        let masses = self.unit_cell.masses();

        let mut matrix = ComplexMatrix::new(3 * natoms);
        for a in 0..natoms {
            for j in 0..total {
                let b = self.supercell.unit_cell_index[j];
                let mut phase = Complex64::new(0.0, 0.0);
                for &(lattice, weight) in &self.shortest_vectors[a * total + j] {
                    let angle = TAU
                        * (q.x * (lattice[0] as f64)
                            + q.y * (lattice[1] as f64)
                            + q.z * (lattice[2] as f64));
                    phase += weight * Complex64::new(angle.cos(), angle.sin());
                }

                let mass_factor = 1.0 / (masses[a] * masses[b]).sqrt();
                let block = constants.block(a, j);
                for alpha in 0..3 {
                    for beta in 0..3 {
                        matrix[(3 * a + alpha, 3 * b + beta)] +=
                            block[(alpha, beta)] * mass_factor * phase;
                    }
                }
            }
        }

        if let Some(ref nac) = self.nac {
            let recip = self.unit_cell.cell().reciprocal();
            // `Cell::reciprocal()` is A^{-T} (cycles/Å); convert to rad/Å via `TAU`.
            let q_cart = q_dir.unwrap_or_else(|| (*q * recip) * TAU);
            if q_cart.norm() > 1e-12 {
                let corr = nac.correction(&masses, self.unit_cell.volume(), q_cart)?;
                let dst = matrix.data_mut();
                let src = corr.data();
                match nac.mode {
                    crate::phonon::nac::NacMode::Bulk3D => {
                        // Wang et al. (2010) supercell-weighted NAC interpolation:
                        // equals exact D^NA(q_hat) as q -> 0 and vanishes at
                        // commensurate nonzero supercell wavevectors.
                        let inv_nsc = 1.0 / (self.supercell.cell_count.max(1) as f64);
                        for a in 0..natoms {
                            let mut phase_sum = vec![Complex64::new(0.0, 0.0); natoms];
                            for j in 0..total {
                                let b = self.supercell.unit_cell_index[j];
                                let mut phase = Complex64::new(0.0, 0.0);
                                for &(lattice, weight) in &self.shortest_vectors[a * total + j] {
                                    let angle = TAU
                                        * (q.x * (lattice[0] as f64)
                                            + q.y * (lattice[1] as f64)
                                            + q.z * (lattice[2] as f64));
                                    phase += weight * Complex64::new(angle.cos(), angle.sin());
                                }
                                phase_sum[b] += phase;
                            }
                            for b in 0..natoms {
                                let w = phase_sum[b] * inv_nsc;
                                for alpha in 0..3 {
                                    for beta in 0..3 {
                                        let idx = (3 * a + alpha) * (3 * natoms) + (3 * b + beta);
                                        dst[idx] += src[idx] * w;
                                    }
                                }
                            }
                        }
                    }
                    crate::phonon::nac::NacMode::Slab2D { .. } => {
                        for (d, s) in dst.iter_mut().zip(src.iter()) {
                            *d += *s;
                        }
                    }
                }
            }
        }

        matrix.hermitize();
        Ok(matrix)
    }

    pub fn modes(&self, q: &Vec3) -> Result<PhononModes> {
        self.modes_with_direction(q, None)
    }

    /// Evaluate phonon frequencies and eigenvectors at `q` with an optional
    /// Cartesian approach direction `q_dir` for LO-TO splitting at `Γ`.
    pub fn modes_with_direction(&self, q: &Vec3, q_dir: Option<Vec3>) -> Result<PhononModes> {
        let dynmat = self.dynamical_matrix_with_direction(q, q_dir)?;
        let decomposition = hermitian_eigen_default(&dynmat);
        let to_thz = frequency_to_terahertz();
        let frequencies = decomposition
            .values
            .iter()
            .map(|&squared| {
                let mag = squared.abs().sqrt() * to_thz;
                if squared < 0.0 {
                    -mag
                } else {
                    mag
                }
            })
            .collect();
        Ok(PhononModes {
            frequencies,
            squared_frequencies: decomposition.values,
            eigenvectors: decomposition.vectors,
        })
    }

    pub fn frequencies(&self, q: &Vec3) -> Result<Vec<f64>> {
        Ok(self.modes(q)?.frequencies)
    }

    pub fn band_structure(&self, path: &[Vec3]) -> Result<Vec<Vec<f64>>> {
        let _ = self.force_constants()?;
        let recip = self.unit_cell.cell().reciprocal();
        let has_nac = self.nac.is_some();
        (0..path.len())
            .into_par_iter()
            .map(|idx| {
                let q = &path[idx];
                let q_dir = if has_nac && q.norm() < 1e-12 {
                    // Infer Γ approach direction from an adjacent non-Γ path point.
                    let neighbor = if idx + 1 < path.len() && path[idx + 1].norm() > 1e-12 {
                        Some(path[idx + 1])
                    } else if idx > 0 && path[idx - 1].norm() > 1e-12 {
                        Some(path[idx - 1])
                    } else {
                        None
                    };
                    neighbor.map(|qn| (qn * recip) * TAU)
                } else {
                    None
                };
                Ok(self.modes_with_direction(q, q_dir)?.frequencies)
            })
            .collect()
    }

    /// Compute phonon dispersion along an automatic (or explicit) high-symmetry
    /// path generated by `electronic::bandpath`, parallelized over q-points.
    pub fn auto_band_structure(
        &self,
        path: Option<&str>,
        points: i32,
    ) -> Result<BandStructureResult> {
        let _ = self.force_constants()?;
        let tol = self.symmetry_tolerance()?;
        let chosen = match path {
            Some(p) if !p.is_empty() => p.to_string(),
            _ => crate::electronic::bandpath::default_path(self.unit_cell.cell(), tol)?,
        };
        let bp = crate::electronic::bandpath::bandpath(self.unit_cell.cell(), &chosen, points, tol)?;
        let frequencies = self.band_structure(&bp.kpoints)?;
        Ok(BandStructureResult {
            qpoints: bp.kpoints,
            distances: bp.distances,
            special_distances: bp.special_distances,
            special_labels: bp.special_labels,
            path: bp.path,
            frequencies,
        })
    }

    pub fn mesh_frequencies(&self, n1: i32, n2: i32, n3: i32) -> Result<Vec<f64>> {
        if n1 < 1 || n2 < 1 || n3 < 1 {
            return Err(self.fail("the mesh must have at least one point along each direction"));
        }
        let _ = self.force_constants()?;
        let nq = (n1 as usize) * (n2 as usize) * (n3 as usize);
        let qpoints: Vec<Vec3> = (0..nq)
            .map(|idx| {
                let k = (idx % n3 as usize) as f64;
                let j = ((idx / n3 as usize) % n2 as usize) as f64;
                let i = (idx / (n2 as usize * n3 as usize)) as f64;
                Vec3::new(i / n1 as f64, j / n2 as f64, k / n3 as f64)
            })
            .collect();

        let per_q: Result<Vec<Vec<f64>>> = qpoints.par_iter().map(|q| self.frequencies(q)).collect();
        let mut all = Vec::with_capacity(nq * 3 * self.supercell.unit_cell_size);
        for freqs in per_q? {
            all.extend(freqs);
        }
        Ok(all)
    }

    /// Evaluate phonon frequencies (and optionally eigenvectors) on an
    /// `n1 x n2 x n3` uniform Gamma-centred q-mesh in parallel with `rayon`.
    pub fn compute_mesh(
        &self,
        n1: usize,
        n2: usize,
        n3: usize,
        with_eigenvectors: bool,
    ) -> Result<PhononMesh> {
        if n1 == 0 || n2 == 0 || n3 == 0 {
            return Err(self.fail("the mesh must have at least one point along each direction"));
        }
        let _ = self.force_constants()?;
        let nq = n1 * n2 * n3;
        let qpoints: Vec<Vec3> = (0..nq)
            .map(|idx| {
                let k = (idx % n3) as f64;
                let j = ((idx / n3) % n2) as f64;
                let i = (idx / (n2 * n3)) as f64;
                Vec3::new(i / n1 as f64, j / n2 as f64, k / n3 as f64)
            })
            .collect();

        let solved: Result<Vec<PhononModes>> =
            qpoints.par_iter().map(|q| self.modes(q)).collect();
        let solved = solved?;
        let mut frequencies = Vec::with_capacity(nq);
        let mut eigenvectors = if with_eigenvectors {
            Some(Vec::with_capacity(nq))
        } else {
            None
        };
        for m in solved {
            frequencies.push(m.frequencies);
            if let Some(ref mut vecs) = eigenvectors {
                vecs.push(m.eigenvectors);
            }
        }
        Ok(PhononMesh {
            mesh: [n1, n2, n3],
            unit_cell_size: self.supercell.unit_cell_size,
            qpoints,
            weights: vec![1; nq],
            frequencies,
            eigenvectors,
        })
    }

    /// Evaluate a symmetry-reduced irreducible Brillouin zone (IBZ) q-mesh
    /// using the crystal point-group rotations plus time-reversal symmetry
    /// (`q ~ -q`), returning exact integer multiplicity weights.
    pub fn compute_ibz_mesh(
        &self,
        n1: usize,
        n2: usize,
        n3: usize,
        with_eigenvectors: bool,
    ) -> Result<PhononMesh> {
        if n1 == 0 || n2 == 0 || n3 == 0 {
            return Err(self.fail("the mesh must have at least one point along each direction"));
        }
        let _ = self.force_constants()?;
        let tol = self.symmetry_tolerance()?;
        if self.unit_cell.has_magmoms() {
            let mibz = crate::symmetry::ibz::generate_magnetic_ibz_mesh(
                &self.unit_cell,
                [n1, n2, n3],
                [0.0, 0.0, 0.0],
                tol,
                1e-3,
                false,
            )?;
            let mut frequencies = Vec::with_capacity(mibz.kpoints.len());
            let mut eigenvectors = if with_eigenvectors {
                Some(Vec::with_capacity(mibz.kpoints.len()))
            } else {
                None
            };
            for &q in &mibz.kpoints {
                let modes = self.modes(&q)?;
                frequencies.push(modes.frequencies);
                if let Some(ref mut eigs) = eigenvectors {
                    eigs.push(modes.eigenvectors);
                }
            }
            return Ok(PhononMesh {
                mesh: [n1, n2, n3],
                unit_cell_size: self.unit_cell.size(),
                qpoints: mibz.kpoints,
                weights: mibz.weights,
                frequencies,
                eigenvectors,
            });
        }
        let ops = crate::phonon::symmetry::find_symmetry(&self.unit_cell, tol)
            .map(|ds| ds.operations)
            .unwrap_or_default();

        let fold_checked = |q: Vec3| -> Option<[i64; 3]> {
            let wrap = |x: f64, n: usize| -> Option<i64> {
                let scaled = x * n as f64;
                let rounded = scaled.round();
                if (scaled - rounded).abs() > 1e-5 {
                    return None;
                }
                let m = n as i64;
                let idx = ((rounded as i64 % m) + m) % m;
                Some(idx)
            };
            Some([wrap(q.x, n1)?, wrap(q.y, n2)?, wrap(q.z, n3)?])
        };

        // Keep only point-group rotations that map the [n1, n2, n3] mesh onto itself.
        // Because `phonon::symmetry` uses row-vector real-space rotations `s' = s * W`
        // (`W G W^T = G`), reciprocal-space column vectors transform isometrically as
        // `q' = W * q` (since `W^T G^{-1} W = G^{-1}`).
        let basis_q = [
            Vec3::new(1.0 / n1 as f64, 0.0, 0.0),
            Vec3::new(0.0, 1.0 / n2 as f64, 0.0),
            Vec3::new(0.0, 0.0, 1.0 / n3 as f64),
        ];
        let valid_rots: Vec<Mat3> = ops
            .iter()
            .map(|op| op.rotation)
            .filter(|rot| basis_q.iter().all(|&bq| fold_checked(*rot * bq).is_some()))
            .collect();

        let mut orbits: std::collections::BTreeMap<[i64; 3], usize> =
            std::collections::BTreeMap::new();
        for i in 0..n1 {
            for j in 0..n2 {
                for k in 0..n3 {
                    let q = Vec3::new(i as f64 / n1 as f64, j as f64 / n2 as f64, k as f64 / n3 as f64);
                    let mut rep = [i as i64, j as i64, k as i64];
                    for sign in [1.0f64, -1.0f64] {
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
                    *orbits.entry(rep).or_insert(0) += 1;
                }
            }
        }

        let mut qpoints = Vec::with_capacity(orbits.len());
        let mut weights = Vec::with_capacity(orbits.len());
        for (key, w) in orbits {
            qpoints.push(Vec3::new(
                key[0] as f64 / n1 as f64,
                key[1] as f64 / n2 as f64,
                key[2] as f64 / n3 as f64,
            ));
            weights.push(w);
        }

        let solved: Result<Vec<PhononModes>> =
            qpoints.par_iter().map(|q| self.modes(q)).collect();
        let solved = solved?;
        let mut frequencies = Vec::with_capacity(qpoints.len());
        let mut eigenvectors = if with_eigenvectors {
            Some(Vec::with_capacity(qpoints.len()))
        } else {
            None
        };
        for m in solved {
            frequencies.push(m.frequencies);
            if let Some(ref mut vecs) = eigenvectors {
                vecs.push(m.eigenvectors);
            }
        }

        Ok(PhononMesh {
            mesh: [n1, n2, n3],
            unit_cell_size: self.supercell.unit_cell_size,
            qpoints,
            weights,
            frequencies,
            eigenvectors,
        })
    }

    pub fn to_string_repr(&self) -> String {
        let mut out = format!(
            "Phonons({}, supercell {} cells / {} atoms, {} displacements",
            self.unit_cell.formula(),
            self.supercell.cell_count,
            self.supercell.size(),
            self.displacements.len()
        );
        if self.use_symmetry() {
            out.push_str(&format!(" of {}", self.calculation_count_without_symmetry()));
        }
        out.push_str(&format!(", {})", self.symmetry.summary()));
        out
    }

    /// Enforce translational ASR, Born–Huang rotational invariance, and Huang
    /// conditions on this phonon object's internal `FC2` using its Wigner–Seitz
    /// shortest-vector periodic images.
    pub fn enforce_rotational_invariance(
        &mut self,
        method: crate::phonon::rotational::RotationalMethod,
    ) -> Result<crate::phonon::rotational::RotationalReport> {
        if !self.has_force_constants() {
            return Err(self.fail("no force constants computed yet"));
        }
        let rel = crate::phonon::rotational::RelativeVectors::from_shortest_vectors(
            self.force_constants.rows(),
            self.force_constants.columns(),
            self.unit_cell.positions(),
            &self.supercell.unit_cell_index,
            self.unit_cell.cell().matrix(),
            &self.shortest_vectors,
        )?;
        crate::phonon::rotational::enforce_rotational_invariance(
            &mut self.force_constants,
            &rel,
            method,
        )
    }
}

impl fmt::Display for Phonons {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_repr())
    }
}

fn supercell_matrix_from(parameters: &Value) -> Result<Mat3> {
    let value = parameters.find("supercell").unwrap_or_else(|| Value::null());
    if value.is_null() {
        return Ok(Mat3::diagonal(2.0, 2.0, 2.0));
    }
    if value.is_number() {
        let n = value.as_double()?;
        return Ok(Mat3::diagonal(n, n, n));
    }
    let entries = value.as_doubles()?;
    if entries.len() == 3 {
        return Ok(Mat3::diagonal(entries[0], entries[1], entries[2]));
    }
    if entries.len() == 9 {
        return Ok(Mat3::new(
            entries[0], entries[1], entries[2], entries[3], entries[4], entries[5], entries[6],
            entries[7], entries[8],
        ));
    }
    Err(FastAtomsError::phonon(
        "phonons: 'supercell' must be one integer, three of them, or a full 3x3 matrix",
    ))
}

fn symmetry_tolerance_from(parameters: &Value) -> Result<f64> {
    let value = parameters
        .find("symmetry_tolerance")
        .unwrap_or_else(|| Value::null())
        .value_or_f64(1e-5)?;
    if !(value > 0.0) {
        return Err(FastAtomsError::phonon(
            "phonons: 'symmetry_tolerance' must be positive",
        ));
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

fn fill(target: &mut Value, key: &str, value: Value) {
    if !target.contains(key) {
        let _ = target.insert(key.to_string(), value);
    }
}

pub fn make_phonons(unit_cell: &Atoms, parameters: Value) -> Result<Phonons> {
    Phonons::new(unit_cell.clone(), parameters)
}

pub fn make_phonons_from_spec(unit_cell: &Atoms, spec: &PhononParameters) -> Result<Phonons> {
    let mut parameters = if spec.parameters.is_map() {
        spec.parameters.clone()
    } else {
        Value::empty_map()
    };

    let supercell: Vec<Value> = spec
        .supercell
        .iter()
        .map(|&n| Value::Int(n as i64))
        .collect();
    fill(&mut parameters, "supercell", Value::List(supercell));
    fill(
        &mut parameters,
        "displacement",
        Value::Float(spec.displacement),
    );
    fill(&mut parameters, "symmetry", Value::Bool(spec.symmetry));
    fill(
        &mut parameters,
        "symmetry_tolerance",
        Value::Float(spec.symmetry_tolerance),
    );

    make_phonons(unit_cell, parameters)
}

pub fn make_phonons_from_simulation(
    unit_cell: &Atoms,
    simulation: &SimulationParameters,
) -> Result<Phonons> {
    make_phonons_from_spec(unit_cell, &simulation.phonon)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculators::LennardJonesCalculator;
    use crate::core::cell::Cell;
    use approx::assert_abs_diff_eq;

    #[test]
    fn symmetrized_asr_enforces_translation_and_transpose_symmetry() {
        let mut fc = ForceConstants::new(3, 3);
        fc.set(0, 0, 1, 0, -1.2);
        fc.set(1, 0, 0, 0, -1.0); // asymmetric noise
        fc.set(0, 1, 2, 2, 0.35);
        fc.set(2, 2, 0, 1, 0.25);
        fc.set(1, 1, 2, 1, -0.7);
        fc.set(2, 1, 1, 1, -0.9);

        assert!(fc.symmetry_violation() > 0.05);
        assert!(fc.acoustic_sum_violation() > 0.5);

        let iters = fc.apply_symmetrized_acoustic_sum_rule(20, 1e-12);
        assert!(iters >= 1 && iters <= 20);
        assert!(fc.acoustic_sum_violation() < 1e-12);
        assert!(fc.symmetry_violation() < 1e-12);
    }

    #[test]
    fn parallel_band_structure_auto_path_and_mesh_work() {
        let ar = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], Cell::cubic(5.26))
            .unwrap();
        let mut params = Value::empty_map();
        params
            .insert(
                "supercell".to_string(),
                Value::List(vec![Value::Int(2), Value::Int(2), Value::Int(2)]),
            )
            .unwrap();
        params
            .insert("displacement".to_string(), Value::Float(0.01))
            .unwrap();
        let mut ph = Phonons::new(ar, params).unwrap();

        let mut lj_params = Value::empty_map();
        lj_params
            .insert("epsilon".to_string(), Value::Float(0.0103))
            .unwrap();
        lj_params
            .insert("sigma".to_string(), Value::Float(3.40))
            .unwrap();
        lj_params
            .insert("cutoff".to_string(), Value::Float(8.0))
            .unwrap();
        let calc: Arc<Mutex<dyn Calculator>> =
            Arc::new(Mutex::new(LennardJonesCalculator::new(lj_params).unwrap()));
        ph.run(Some(calc)).unwrap();

        let path = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.5, 0.5, 0.0),
        ];
        let bands = ph.band_structure(&path).unwrap();
        assert_eq!(bands.len(), 3);
        for (q, b) in path.iter().zip(bands.iter()) {
            let single = ph.frequencies(q).unwrap();
            for (x, y) in b.iter().zip(single.iter()) {
                assert_abs_diff_eq!(*x, *y, epsilon = 1e-12);
            }
        }

        let auto = ph.auto_band_structure(Some("GXM"), 15).unwrap();
        assert_eq!(auto.qpoints.len(), auto.frequencies.len());
        assert_eq!(auto.distances.len(), auto.qpoints.len());
        assert!(!auto.special_labels.is_empty());
        for &w in &auto.frequencies[0] {
            assert_abs_diff_eq!(w, 0.0, epsilon = 1e-5);
        }

        let mesh = ph.mesh_frequencies(2, 2, 2).unwrap();
        assert_eq!(mesh.len(), 8 * 3);

        let full_mesh = ph.compute_mesh(4, 4, 4, false).unwrap();
        let ibz = ph.compute_ibz_mesh(4, 4, 4, false).unwrap();
        assert!(ibz.qpoints.len() < full_mesh.qpoints.len());
        assert_eq!(ibz.weights.iter().sum::<usize>(), 64);

        let tet = crate::phonon::dos::compute_dos_tetrahedron(&full_mesh, None, None, 201).unwrap();
        assert!(tet.integral() > 2.8 && tet.integral() < 3.2);
    }

    #[test]
    fn hexagonal_ibz_mesh_preserves_phonon_frequencies_and_total_weight() {
        // 2D/3D hexagonal lattice (gamma = 120°) where W^T != W^{-1} in fractional coordinates.
        let a = 3.5;
        let c = 6.0;
        let cell = Cell::new(
            Mat3::new(a, 0.0, 0.0, -0.5 * a, 0.5 * 3.0f64.sqrt() * a, 0.0, 0.0, 0.0, c),
            [true, true, true],
        );
        let atoms = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], cell).unwrap();
        let mut params = Value::empty_map();
        params
            .insert(
                "supercell".to_string(),
                Value::List(vec![Value::Int(2), Value::Int(2), Value::Int(2)]),
            )
            .unwrap();
        params
            .insert("displacement".to_string(), Value::Float(0.01))
            .unwrap();
        let mut ph = Phonons::new(atoms, params).unwrap();
        let mut lj_params = Value::empty_map();
        lj_params.insert("epsilon".to_string(), Value::Float(0.0103)).unwrap();
        lj_params.insert("sigma".to_string(), Value::Float(3.40)).unwrap();
        lj_params.insert("cutoff".to_string(), Value::Float(8.0)).unwrap();
        let calc: Arc<Mutex<dyn Calculator>> =
            Arc::new(Mutex::new(LennardJonesCalculator::new(lj_params).unwrap()));
        ph.run(Some(calc)).unwrap();

        let full = ph.compute_mesh(6, 6, 2, false).unwrap();
        let ibz = ph.compute_ibz_mesh(6, 6, 2, false).unwrap();
        assert_eq!(ibz.weights.iter().sum::<usize>(), 72);
        assert!(ibz.qpoints.len() < full.qpoints.len());

        // Weighted average of sum(omega^2) over IBZ must match full mesh to machine precision.
        let full_sum: f64 = full
            .frequencies
            .iter()
            .flat_map(|fs| fs.iter())
            .map(|&f| f * f)
            .sum();
        let ibz_sum: f64 = ibz
            .frequencies
            .iter()
            .zip(ibz.weights.iter())
            .map(|(fs, &w)| (w as f64) * fs.iter().map(|&f| f * f).sum::<f64>())
            .sum();
        assert_abs_diff_eq!(ibz_sum, full_sum, epsilon = 1e-8);
    }

    #[test]
    fn wang_3d_nac_splits_at_gamma_and_vanishes_at_commensurate_zone_boundary() {
        let a = 5.64;
        let cell = Cell::new(
            Mat3::new(0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0, 0.5 * a, 0.5 * a, 0.5 * a, 0.0),
            [true, true, true],
        );
        let atoms = Atoms::from_symbols(
            &["Na".into(), "Cl".into()],
            vec![0.0, 0.0, 0.0, 0.5 * a, 0.5 * a, 0.5 * a],
            cell,
        )
        .unwrap();
        let mut params = Value::empty_map();
        params
            .insert(
                "supercell".to_string(),
                Value::List(vec![Value::Int(2), Value::Int(2), Value::Int(2)]),
            )
            .unwrap();
        let mut ph = Phonons::new(atoms, params).unwrap();
        let mut lj_params = Value::empty_map();
        lj_params.insert("epsilon".to_string(), Value::Float(0.01)).unwrap();
        lj_params.insert("sigma".to_string(), Value::Float(2.8)).unwrap();
        lj_params.insert("cutoff".to_string(), Value::Float(7.5)).unwrap();
        let calc: Arc<Mutex<dyn Calculator>> =
            Arc::new(Mutex::new(LennardJonesCalculator::new(lj_params).unwrap()));
        ph.run(Some(calc)).unwrap();

        let gamma_no_nac = ph.frequencies(&Vec3::new(0.0, 0.0, 0.0)).unwrap();
        let x_pt = Vec3::new(0.5, 0.0, 0.5);
        let x_no_nac = ph.frequencies(&x_pt).unwrap();

        let nac = crate::phonon::nac::NacParameters::new(
            vec![Mat3::diagonal(1.08, 1.08, 1.08), Mat3::diagonal(-1.08, -1.08, -1.08)],
            Mat3::diagonal(2.33, 2.33, 2.33),
        );
        ph.set_nac(Some(nac));

        // Along a band path starting at Gamma, LO-TO splitting must activate at Gamma.
        let path = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.1, 0.0, 0.1), x_pt];
        let bands = ph.band_structure(&path).unwrap();
        assert!(
            bands[0][5] > gamma_no_nac[5] + 0.5,
            "expected LO-TO splitting at Gamma: with NAC {} vs without {}",
            bands[0][5],
            gamma_no_nac[5]
        );
        // At commensurate zone boundary X = (0.5, 0, 0.5) of a 2x2x2 supercell,
        // the Wang 1/N_sc phase sum vanishes identically so NAC does not corrupt X.
        for (a_f, b_f) in bands[2].iter().zip(x_no_nac.iter()) {
            assert_abs_diff_eq!(*a_f, *b_f, epsilon = 1e-8);
        }
    }
}
