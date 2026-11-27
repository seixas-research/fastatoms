use std::fmt;

use crate::core::atoms::Atoms;
use crate::core::constraint::DistanceConstraint;
use crate::core::vec3::{dot, Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::util::text::format_general;

/// What one constraint solve did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintReport {
    pub iterations: i32,
    pub residual: f64,
    pub converged: bool,
}

impl Default for ConstraintReport {
    fn default() -> Self {
        Self {
            iterations: 0,
            residual: 0.0,
            converged: true,
        }
    }
}

impl ConstraintReport {
    pub fn to_string_repr(&self) -> String {
        format!(
            "ConstraintReport({} iterations, residual {}{})",
            self.iterations,
            format_general(self.residual, 6),
            if self.converged {
                ", converged)"
            } else {
                ", NOT converged)"
            }
        )
    }
}

impl fmt::Display for ConstraintReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_repr())
    }
}

#[inline]
fn cell_info(atoms: &Atoms) -> (bool, Mat3, Mat3) {
    let periodic = atoms.cell().any_pbc() && atoms.cell().is_invertible();
    if periodic {
        (true, *atoms.cell().matrix(), *atoms.cell().inverse_matrix())
    } else {
        (false, Mat3::default(), Mat3::default())
    }
}

#[inline]
fn displacement(
    positions: &[f64],
    i: usize,
    j: usize,
    periodic: bool,
    cell: &Mat3,
    inverse_cell: &Mat3,
) -> Vec3 {
    let d = Vec3::new(
        positions[3 * j] - positions[3 * i],
        positions[3 * j + 1] - positions[3 * i + 1],
        positions[3 * j + 2] - positions[3 * i + 2],
    );
    if !periodic {
        return d;
    }
    let mut fractional = d * *inverse_cell;
    fractional.x -= fractional.x.round();
    fractional.y -= fractional.y.round();
    fractional.z -= fractional.z.round();
    fractional * *cell
}

/// A set of distance constraints and the machinery to enforce them (SHAKE & RATTLE).
#[derive(Clone, Debug, PartialEq)]
pub struct Constraints {
    bonds: Vec<DistanceConstraint>,
    tolerance: f64,
    max_iterations: i32,
}

impl Default for Constraints {
    fn default() -> Self {
        Self {
            bonds: Vec::new(),
            tolerance: 1.0e-10,
            max_iterations: 500,
        }
    }
}

impl Constraints {
    pub fn new(
        bonds: Vec<DistanceConstraint>,
        tolerance: f64,
        max_iterations: i32,
    ) -> Result<Self> {
        let mut out = Self {
            bonds,
            tolerance: 1.0e-10,
            max_iterations: 500,
        };
        out.set_tolerance(tolerance)?;
        out.set_max_iterations(max_iterations)?;
        for bond in &out.bonds {
            if bond.i == bond.j {
                return Err(FastAtomsError::dynamics(
                    "constraints: a constraint needs two different atoms",
                ));
            }
            if !(bond.length > 0.0) {
                return Err(FastAtomsError::dynamics(
                    "constraints: a constrained distance must be positive",
                ));
            }
        }
        Ok(out)
    }

    pub fn with_bonds(bonds: Vec<DistanceConstraint>) -> Result<Self> {
        Self::new(bonds, 1.0e-10, 500)
    }

    pub fn size(&self) -> usize {
        self.bonds.len()
    }

    pub fn empty(&self) -> bool {
        self.bonds.is_empty()
    }

    pub fn bonds(&self) -> &[DistanceConstraint] {
        &self.bonds
    }

    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    pub fn set_tolerance(&mut self, tolerance: f64) -> Result<()> {
        if !(tolerance > 0.0) {
            return Err(FastAtomsError::dynamics(
                "constraints: the tolerance must be positive",
            ));
        }
        self.tolerance = tolerance;
        Ok(())
    }

    pub fn max_iterations(&self) -> i32 {
        self.max_iterations
    }

    pub fn set_max_iterations(&mut self, iterations: i32) -> Result<()> {
        if iterations < 1 {
            return Err(FastAtomsError::dynamics(
                "constraints: at least one iteration is needed",
            ));
        }
        self.max_iterations = iterations;
        Ok(())
    }

    pub fn removed_degrees_of_freedom(&self) -> i32 {
        self.bonds.len() as i32
    }

    pub fn shake(
        &self,
        atoms: &mut Atoms,
        reference: &[f64],
        mut velocities: Option<&mut [f64]>,
        dt: f64,
    ) -> Result<ConstraintReport> {
        let mut report = ConstraintReport::default();
        if self.bonds.is_empty() {
            return Ok(report);
        }
        if reference.len() != 3 * atoms.size() {
            return Err(FastAtomsError::dynamics(
                "shake: the reference positions do not match the structure",
            ));
        }
        let (periodic, cell, inverse_cell) = cell_info(atoms);

        let masses = atoms.masses();
        let mut inverse_mass = Vec::with_capacity(masses.len());
        for (k, &m) in masses.iter().enumerate() {
            if !(m > 0.0) {
                return Err(FastAtomsError::dynamics(format!(
                    "shake: atom {} has a non-positive mass",
                    k
                )));
            }
            inverse_mass.push(1.0 / m);
        }

        let reference_bonds: Vec<Vec3> = self
            .bonds
            .iter()
            .map(|bond| displacement(reference, bond.i, bond.j, periodic, &cell, &inverse_cell))
            .collect();

        let track_velocities = velocities.is_some() && dt != 0.0;
        let inverse_dt = if track_velocities { 1.0 / dt } else { 0.0 };

        let positions = atoms.positions_mut();
        let mut residual = 0.0f64;
        let mut iteration = 0i32;

        while iteration < self.max_iterations {
            residual = 0.0;
            for (c, bond) in self.bonds.iter().enumerate() {
                let target = bond.length * bond.length;
                let current =
                    displacement(positions, bond.i, bond.j, periodic, &cell, &inverse_cell);
                let error = current.norm2() - target;
                residual = residual.max(error.abs() / target);
                if error.abs() <= self.tolerance * target {
                    continue;
                }

                let original = reference_bonds[c];
                let projection = dot(current, original);
                let sum_inverse_mass = inverse_mass[bond.i] + inverse_mass[bond.j];
                let denominator = 2.0 * sum_inverse_mass * projection;
                if denominator.abs() < 1.0e-14 {
                    return Err(FastAtomsError::dynamics(format!(
                        "shake: the constraint between atoms {} and {} cannot be solved; the bond rotated too far in one step, which means the timestep is too large or the structure is already broken",
                        bond.i, bond.j
                    )));
                }

                let lambda = error / denominator;
                let correction = original * lambda;
                positions[3 * bond.i] += correction.x * inverse_mass[bond.i];
                positions[3 * bond.i + 1] += correction.y * inverse_mass[bond.i];
                positions[3 * bond.i + 2] += correction.z * inverse_mass[bond.i];
                positions[3 * bond.j] -= correction.x * inverse_mass[bond.j];
                positions[3 * bond.j + 1] -= correction.y * inverse_mass[bond.j];
                positions[3 * bond.j + 2] -= correction.z * inverse_mass[bond.j];

                if track_velocities {
                    if let Some(ref mut v) = velocities {
                        let scale_i = inverse_mass[bond.i] * inverse_dt;
                        let scale_j = inverse_mass[bond.j] * inverse_dt;
                        v[3 * bond.i] += correction.x * scale_i;
                        v[3 * bond.i + 1] += correction.y * scale_i;
                        v[3 * bond.i + 2] += correction.z * scale_i;
                        v[3 * bond.j] -= correction.x * scale_j;
                        v[3 * bond.j + 1] -= correction.y * scale_j;
                        v[3 * bond.j + 2] -= correction.z * scale_j;
                    }
                }
            }
            if residual <= self.tolerance {
                break;
            }
            iteration += 1;
        }

        report.iterations = iteration + 1;
        report.residual = residual;
        report.converged = residual <= self.tolerance;
        if !report.converged {
            return Err(FastAtomsError::dynamics(format!(
                "shake: did not converge in {} iterations (largest relative error {}); the timestep is probably too large",
                self.max_iterations,
                format_general(residual, 6)
            )));
        }
        Ok(report)
    }

    pub fn rattle(&self, atoms: &Atoms, velocities: &mut [f64]) -> Result<ConstraintReport> {
        let mut report = ConstraintReport::default();
        if self.bonds.is_empty() {
            return Ok(report);
        }
        if velocities.len() != 3 * atoms.size() {
            return Err(FastAtomsError::dynamics(
                "rattle: the velocities do not match the structure",
            ));
        }
        let (periodic, cell, inverse_cell) = cell_info(atoms);

        let masses = atoms.masses();
        let mut inverse_mass = Vec::with_capacity(masses.len());
        for (k, &m) in masses.iter().enumerate() {
            if !(m > 0.0) {
                return Err(FastAtomsError::dynamics(format!(
                    "rattle: atom {} has a non-positive mass",
                    k
                )));
            }
            inverse_mass.push(1.0 / m);
        }

        let positions = atoms.positions();
        let directions: Vec<Vec3> = self
            .bonds
            .iter()
            .map(|bond| displacement(positions, bond.i, bond.j, periodic, &cell, &inverse_cell))
            .collect();

        let mut residual = 0.0f64;
        let mut iteration = 0i32;

        while iteration < self.max_iterations {
            residual = 0.0;
            for (c, bond) in self.bonds.iter().enumerate() {
                let r = directions[c];
                let relative = Vec3::new(
                    velocities[3 * bond.j] - velocities[3 * bond.i],
                    velocities[3 * bond.j + 1] - velocities[3 * bond.i + 1],
                    velocities[3 * bond.j + 2] - velocities[3 * bond.i + 2],
                );
                let projection = dot(r, relative);
                let target = bond.length * bond.length;
                residual = residual.max(projection.abs() / target);
                if projection.abs() <= self.tolerance * target {
                    continue;
                }

                let sum_inverse_mass = inverse_mass[bond.i] + inverse_mass[bond.j];
                let lambda = projection / (sum_inverse_mass * r.norm2());
                let correction = r * lambda;
                velocities[3 * bond.i] += correction.x * inverse_mass[bond.i];
                velocities[3 * bond.i + 1] += correction.y * inverse_mass[bond.i];
                velocities[3 * bond.i + 2] += correction.z * inverse_mass[bond.i];
                velocities[3 * bond.j] -= correction.x * inverse_mass[bond.j];
                velocities[3 * bond.j + 1] -= correction.y * inverse_mass[bond.j];
                velocities[3 * bond.j + 2] -= correction.z * inverse_mass[bond.j];
            }
            if residual <= self.tolerance {
                break;
            }
            iteration += 1;
        }

        report.iterations = iteration + 1;
        report.residual = residual;
        report.converged = residual <= self.tolerance;
        if !report.converged {
            return Err(FastAtomsError::dynamics(format!(
                "rattle: the velocity projection did not converge in {} iterations",
                self.max_iterations
            )));
        }
        Ok(report)
    }

    pub fn enforce(&self, atoms: &mut Atoms) -> Result<ConstraintReport> {
        let reference = atoms.positions().to_vec();
        self.shake(atoms, &reference, None, 0.0)
    }

    pub fn max_deviation(&self, atoms: &Atoms) -> f64 {
        if self.bonds.is_empty() {
            return 0.0;
        }
        let (periodic, cell, inverse_cell) = cell_info(atoms);
        let positions = atoms.positions();
        let mut worst = 0.0f64;
        for bond in &self.bonds {
            let length = displacement(positions, bond.i, bond.j, periodic, &cell, &inverse_cell).norm();
            worst = worst.max((length - bond.length).abs() / bond.length);
        }
        worst
    }

    pub fn max_velocity_deviation(&self, atoms: &Atoms, velocities: &[f64]) -> Result<f64> {
        if self.bonds.is_empty() {
            return Ok(0.0);
        }
        if velocities.len() != 3 * atoms.size() {
            return Err(FastAtomsError::dynamics(
                "constraints: the velocities do not match the structure",
            ));
        }
        let (periodic, cell, inverse_cell) = cell_info(atoms);
        let positions = atoms.positions();
        let mut worst = 0.0f64;
        for bond in &self.bonds {
            let r = displacement(positions, bond.i, bond.j, periodic, &cell, &inverse_cell);
            let relative = Vec3::new(
                velocities[3 * bond.j] - velocities[3 * bond.i],
                velocities[3 * bond.j + 1] - velocities[3 * bond.i + 1],
                velocities[3 * bond.j + 2] - velocities[3 * bond.i + 2],
            );
            let length = r.norm();
            if length > 0.0 {
                worst = worst.max(dot(r, relative).abs() / length);
            }
        }
        Ok(worst)
    }

    pub fn to_string_repr(&self) -> String {
        format!(
            "Constraints({} distances, tolerance {})",
            self.bonds.len(),
            format_general(self.tolerance, 6)
        )
    }
}

impl fmt::Display for Constraints {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_repr())
    }
}
