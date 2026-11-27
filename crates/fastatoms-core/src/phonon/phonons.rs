use std::f64::consts::TAU;
use std::fmt;
use std::sync::{Arc, Mutex};

use num_complex::Complex64;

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
        let symmetry = find_symmetry(&supercell.atoms, sym_tol)?;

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

        let mut reference = self.supercell.atoms.clone();
        reference.set_calculator(Some(calc.clone()));
        self.equilibrium_forces = reference.get_forces()?;

        let mut forces = Vec::with_capacity(self.displacements.len());
        for d in &self.displacements {
            let mut moved = self.supercell.atoms.clone();
            moved.set_calculator(Some(calc.clone()));
            let pos = moved.position(d.atom) + d.vector;
            moved.set_position(d.atom, pos);
            forces.push(moved.get_forces()?);
        }

        self.solve_force_constants(&forces)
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

        matrix.hermitize();
        Ok(matrix)
    }

    pub fn modes(&self, q: &Vec3) -> Result<PhononModes> {
        let dynmat = self.dynamical_matrix(q)?;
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
        let mut bands = Vec::with_capacity(path.len());
        for q in path {
            bands.push(self.frequencies(q)?);
        }
        Ok(bands)
    }

    pub fn mesh_frequencies(&self, n1: i32, n2: i32, n3: i32) -> Result<Vec<f64>> {
        if n1 < 1 || n2 < 1 || n3 < 1 {
            return Err(self.fail("the mesh must have at least one point along each direction"));
        }
        let mut all =
            Vec::with_capacity((n1 as usize) * (n2 as usize) * (n3 as usize) * 3 * self.supercell.unit_cell_size);
        for i in 0..n1 {
            for j in 0..n2 {
                for k in 0..n3 {
                    let q = Vec3::new(
                        (i as f64) / (n1 as f64),
                        (j as f64) / (n2 as f64),
                        (k as f64) / (n3 as f64),
                    );
                    all.extend(self.frequencies(&q)?);
                }
            }
        }
        Ok(all)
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
