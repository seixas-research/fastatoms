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
    if unit_cell.has_charges() {
        let unit_charges = unit_cell.charges();
        let charges: Vec<f64> = unit_cell_index.iter().map(|&idx| unit_charges[idx]).collect();
        atoms.set_charges(&charges)?;
    }
    if unit_cell.has_tags() {
        let unit_tags = unit_cell.tags();
        let tags: Vec<i32> = unit_cell_index.iter().map(|&idx| unit_tags[idx]).collect();
        atoms.set_tags(&tags)?;
    }
    if unit_cell.has_magmoms() {
        atoms.set_magmoms(unit_cell.magmoms().subset(&unit_cell_index))?;
    }
    for name in unit_cell.array_names() {
        let src = unit_cell.array(&name)?;
        let ncols = src.ncols;
        let mut tiled = Vec::with_capacity(unit_cell_index.len() * ncols);
        for &idx in &unit_cell_index {
            tiled.extend_from_slice(&src.data[idx * ncols..(idx + 1) * ncols]);
        }
        atoms.set_array(&name, tiled, ncols)?;
    }
    *atoms.info_mut() = unit_cell.info().clone();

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
