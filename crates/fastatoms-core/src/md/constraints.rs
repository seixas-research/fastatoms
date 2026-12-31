use std::fmt;
use std::sync::Mutex;

use crate::core::atoms::Atoms;
use crate::core::constraint::DistanceConstraint;
use crate::core::vec3::{dot, Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::util::text::format_general;

/// What one constraint solve did, including the exact constraint virial tensor
/// `W = -1/dt² Σ r_orig ⊗ Δr_corr` (in eV) for NPT pressure correction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstraintReport {
    pub iterations: i32,
    pub residual: f64,
    pub converged: bool,
    pub virial: Mat3,
}

impl Default for ConstraintReport {
    fn default() -> Self {
        Self {
            iterations: 0,
            residual: 0.0,
            converged: true,
            virial: Mat3::default(),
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
fn cell_info(atoms: &Atoms) -> ([bool; 3], Mat3, Mat3) {
    let pbc = atoms.cell().pbc();
    let periodic = (pbc[0] || pbc[1] || pbc[2]) && atoms.cell().is_invertible();
    if periodic {
        (pbc, *atoms.cell().matrix(), *atoms.cell().inverse_matrix())
    } else {
        ([false, false, false], Mat3::default(), Mat3::default())
    }
}

#[inline]
fn displacement(
    positions: &[f64],
    i: usize,
    j: usize,
    pbc: [bool; 3],
    cell: &Mat3,
    inverse_cell: &Mat3,
) -> Vec3 {
    let d = Vec3::new(
        positions[3 * j] - positions[3 * i],
        positions[3 * j + 1] - positions[3 * i + 1],
        positions[3 * j + 2] - positions[3 * i + 2],
    );
    if !(pbc[0] || pbc[1] || pbc[2]) {
        return d;
    }
    let mut fractional = d * *inverse_cell;
    if pbc[0] {
        fractional.x -= fractional.x.round();
    }
    if pbc[1] {
        fractional.y -= fractional.y.round();
    }
    if pbc[2] {
        fractional.z -= fractional.z.round();
    }
    fractional * *cell
}

/// A set of distance constraints and the machinery to enforce them (SHAKE & RATTLE).
#[derive(Debug)]
pub struct Constraints {
    bonds: Vec<DistanceConstraint>,
    tolerance: f64,
    max_iterations: i32,
    last_virial: Mutex<Mat3>,
}

impl Clone for Constraints {
    fn clone(&self) -> Self {
        Self {
            bonds: self.bonds.clone(),
            tolerance: self.tolerance,
            max_iterations: self.max_iterations,
            last_virial: Mutex::new(self.last_virial()),
        }
    }
}

impl PartialEq for Constraints {
    fn eq(&self, other: &Self) -> bool {
        self.bonds == other.bonds
            && self.tolerance == other.tolerance
            && self.max_iterations == other.max_iterations
    }
}

impl Default for Constraints {
    fn default() -> Self {
        Self {
            bonds: Vec::new(),
            tolerance: 1.0e-10,
            max_iterations: 500,
            last_virial: Mutex::new(Mat3::default()),
        }
    }
}

impl Constraints {
    /// Return the constraint virial tensor `W` (eV) from the most recent `shake` step.
    pub fn last_virial(&self) -> Mat3 {
        self.last_virial
            .lock()
            .map(|g| *g)
            .unwrap_or_else(|_| Mat3::default())
    }

    /// Return the constraint stress contribution `σ_constr = -W / V` (eV/Å³)
    /// from the most recent `shake` step, for NPT barostat pressure correction.
    pub fn constraint_stress(&self, volume: f64) -> Mat3 {
        if !(volume > 0.0) {
            return Mat3::default();
        }
        let mut s = self.last_virial();
        let scale = -1.0 / volume;
        for v in &mut s.m {
            *v *= scale;
        }
        s
    }

    pub fn new(
        bonds: Vec<DistanceConstraint>,
        tolerance: f64,
        max_iterations: i32,
    ) -> Result<Self> {
        let mut out = Self {
            bonds,
            tolerance: 1.0e-10,
            max_iterations: 500,
            last_virial: Mutex::new(Mat3::default()),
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
        let nat = atoms.size();
        for bond in &self.bonds {
            if bond.i >= nat || bond.j >= nat {
                return Err(FastAtomsError::dynamics(format!(
                    "shake: bond ({}, {}) out of range for {} atoms",
                    bond.i, bond.j, nat
                )));
            }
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
        let mut virial_accum = Mat3::default();
        let inv_dt2 = if dt != 0.0 { 1.0 / (dt * dt) } else { 0.0 };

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
                // Accumulate exact constraint virial W = -Σ r_orig ⊗ (correction / dt²)
                if inv_dt2 > 0.0 {
                    for a in 0..3 {
                        for b in 0..3 {
                            virial_accum[(a, b)] -= original[a] * correction[b] * inv_dt2;
                        }
                    }
                }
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
        report.virial = virial_accum;
        if let Ok(mut g) = self.last_virial.lock() {
            *g = virial_accum;
        }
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
        let nat = atoms.size();
        for bond in &self.bonds {
            if bond.i >= nat || bond.j >= nat {
                return Err(FastAtomsError::dynamics(format!(
                    "rattle: bond ({}, {}) out of range for {} atoms",
                    bond.i, bond.j, nat
                )));
            }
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
                let r2 = r.norm2();
                if r2 < 1.0e-14 {
                    return Err(FastAtomsError::dynamics(format!(
                        "rattle: zero bond length between atoms {} and {}",
                        bond.i, bond.j
                    )));
                }
                let lambda = projection / (sum_inverse_mass * r2);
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

// ---------------------------------------------------------------------------
// Analytic SETTLE (Miyamoto & Kollman 1992) for 3-atom rigid triangles
// ---------------------------------------------------------------------------

/// Definition of a rigid isosceles 3-atom triangle (such as water O–H1–H2)
/// solved analytically by Miyamoto–Kollman SETTLE in 0 iterations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SettleTriangle {
    /// Apex atom index (e.g. O).
    pub a: usize,
    /// First base atom index (e.g. H1), with `mass[b] == mass[c]`.
    pub b: usize,
    /// Second base atom index (e.g. H2), with `mass[b] == mass[c]`.
    pub c: usize,
    /// Constrained `a-b` and `a-c` bond length in Å (e.g. `r_OH = 1.0 Å`).
    pub d_ab: f64,
    /// Constrained `b-c` distance in Å (e.g. `r_HH = 1.63298 Å`).
    pub d_bc: f64,
}

/// Apply analytic SETTLE position constraints to a list of rigid triangles
/// (e.g. SPC/E or TIP3P water molecules). Optionally updates `velocities` by
/// `(r_new - r_trial) / dt` when `velocities.is_some() && dt != 0.0`.
pub fn settle_positions(
    atoms: &mut Atoms,
    triangles: &[SettleTriangle],
    reference: &[f64],
    mut velocities: Option<&mut [f64]>,
    dt: f64,
) -> Result<()> {
    if triangles.is_empty() {
        return Ok(());
    }
    let nat = atoms.size();
    if reference.len() != 3 * nat {
        return Err(FastAtomsError::dynamics(
            "settle: reference positions do not match structure size",
        ));
    }
    let (pbc, cell, inv_cell) = cell_info(atoms);
    let masses = atoms.masses().to_vec();
    let track_v = velocities.is_some() && dt != 0.0;
    let inv_dt = if track_v { 1.0 / dt } else { 0.0 };
    let pos = atoms.positions_mut();

    for tri in triangles {
        if tri.a >= nat || tri.b >= nat || tri.c >= nat
            || tri.a == tri.b
            || tri.a == tri.c
            || tri.b == tri.c
        {
            return Err(FastAtomsError::dynamics(
                "settle: triangle atom indices are invalid or duplicated",
            ));
        }
        let ma = masses[tri.a];
        let mb = masses[tri.b];
        let mc = masses[tri.c];
        if !(ma > 0.0) || !(mb > 0.0) || !(mc > 0.0) {
            return Err(FastAtomsError::dynamics(
                "settle: triangle atom masses must be positive",
            ));
        }
        if (mb - mc).abs() > 1e-6 * mb.max(mc) {
            return Err(FastAtomsError::dynamics(
                "settle: requires equal masses for base atoms b and c",
            ));
        }
        let rc = 0.5 * tri.d_bc;
        let h2 = tri.d_ab * tri.d_ab - rc * rc;
        if !(h2 > 0.0) {
            return Err(FastAtomsError::dynamics(
                "settle: invalid triangle geometry (2 * d_ab must exceed d_bc)",
            ));
        }
        let h = h2.sqrt();
        let m_tot = ma + mb + mc;
        let ra = h * (mb + mc) / m_tot;
        let rb = h * ma / m_tot;

        // Unwrap old and trial positions relative to apex a using per-axis MIC
        let ra0 = Vec3::load(&reference[3 * tri.a..3 * tri.a + 3]);
        let b0 = displacement(reference, tri.a, tri.b, pbc, &cell, &inv_cell);
        let c0 = displacement(reference, tri.a, tri.c, pbc, &cell, &inv_cell);

        let ra1_raw = Vec3::load(&pos[3 * tri.a..3 * tri.a + 3]);
        let rb1_raw = Vec3::load(&pos[3 * tri.b..3 * tri.b + 3]);
        let rc1_raw = Vec3::load(&pos[3 * tri.c..3 * tri.c + 3]);
        let da1 = {
            let mut d = ra1_raw - ra0;
            if pbc[0] || pbc[1] || pbc[2] {
                let mut f = d * inv_cell;
                if pbc[0] { f.x -= f.x.round(); }
                if pbc[1] { f.y -= f.y.round(); }
                if pbc[2] { f.z -= f.z.round(); }
                d = f * cell;
            }
            d
        };
        let r_a1 = ra0 + da1;
        let r_b1 = r_a1 + displacement(pos, tri.a, tri.b, pbc, &cell, &inv_cell);
        let r_c1 = r_a1 + displacement(pos, tri.a, tri.c, pbc, &cell, &inv_cell);

        let com = (r_a1 * ma + r_b1 * mb + r_c1 * mc) / m_tot;
        let a1 = r_a1 - com;
        let b1 = r_b1 - com;
        let c1 = r_c1 - com;

        // Orthonormal frame (ex, ey, ez) anchored to old triangle normal ez
        let ez_raw = b0.cross(c0);
        let ez_n = ez_raw.norm();
        if ez_n < 1e-12 {
            return Err(FastAtomsError::dynamics(
                "settle: degenerate collinear reference triangle",
            ));
        }
        let ez = ez_raw / ez_n;
        let ex_raw = a1.cross(ez);
        let ex = if ex_raw.norm() > 1e-12 {
            ex_raw.normalized()
        } else {
            (b0 - ez * dot(b0, ez)).normalized()
        };
        let ey = ez.cross(ex);

        let to_local = |v: Vec3| Vec3::new(dot(v, ex), dot(v, ey), dot(v, ez));
        let b0l = to_local(b0);
        let c0l = to_local(c0);
        let a1l = to_local(a1);
        let b1l = to_local(b1);
        let c1l = to_local(c1);

        let sin_phi = (a1l.z / ra).clamp(-1.0, 1.0);
        let cos_phi = (1.0 - sin_phi * sin_phi).max(0.0).sqrt();
        if cos_phi < 1e-10 {
            return Err(FastAtomsError::dynamics(
                "settle: triangle rotated by 90 degrees in a single step",
            ));
        }
        let sin_psi = ((b1l.z - c1l.z) / (2.0 * rc * cos_phi)).clamp(-1.0, 1.0);
        let cos_psi = (1.0 - sin_psi * sin_psi).max(0.0).sqrt();

        // Intermediate vertices after (phi, psi)
        let ya2 = ra * cos_phi;
        let xb2 = -rc * cos_psi;
        let yb2 = -rb * cos_phi - rc * sin_psi * sin_phi;
        let xc2 = rc * cos_psi;
        let yc2 = -rb * cos_phi + rc * sin_psi * sin_phi;

        // Solve alpha * sin(theta) + beta * cos(theta) = gamma
        let alpha = xb2 * (b0l.x - c0l.x) + yb2 * b0l.y + yc2 * c0l.y;
        let beta = xb2 * (c0l.y - b0l.y) + yb2 * b0l.x + yc2 * c0l.x;
        let gamma = b0l.x * b1l.y - b0l.y * b1l.x + c0l.x * c1l.y - c0l.y * c1l.x;

        let r2 = alpha * alpha + beta * beta;
        let r = r2.sqrt();
        if r < 1e-14 {
            return Err(FastAtomsError::dynamics(
                "settle: singular in-plane torque equation",
            ));
        }
        let sin_td = (gamma / r).clamp(-1.0, 1.0);
        let cos_td_abs = (1.0 - sin_td * sin_td).max(0.0).sqrt();
        let cos_d = alpha / r;
        let sin_d = beta / r;

        // Pick branch with larger cos(theta) (smallest in-plane rotation |theta|)
        let cos_t_pos = cos_td_abs * cos_d + sin_td * sin_d;
        let sin_t_pos = sin_td * cos_d - cos_td_abs * sin_d;
        let cos_t_neg = -cos_td_abs * cos_d + sin_td * sin_d;
        let sin_t_neg = sin_td * cos_d + cos_td_abs * sin_d;
        let (sin_t, cos_t) = if cos_t_pos >= cos_t_neg {
            (sin_t_pos, cos_t_pos)
        } else {
            (sin_t_neg, cos_t_neg)
        };

        let xa3 = -ya2 * sin_t;
        let ya3 = ya2 * cos_t;
        let xb3 = xb2 * cos_t - yb2 * sin_t;
        let yb3 = xb2 * sin_t + yb2 * cos_t;
        let xc3 = xc2 * cos_t - yc2 * sin_t;
        let yc3 = xc2 * sin_t + yc2 * cos_t;

        let to_world = |x: f64, y: f64, z: f64| ex * x + ey * y + ez * z;
        let a3 = to_world(xa3, ya3, a1l.z);
        let b3 = to_world(xb3, yb3, b1l.z);
        let c3 = to_world(xc3, yc3, c1l.z);

        let corr_a = a3 - a1;
        let corr_b = b3 - b1;
        let corr_c = c3 - c1;

        (ra1_raw + corr_a).store(&mut pos[3 * tri.a..3 * tri.a + 3]);
        (rb1_raw + corr_b).store(&mut pos[3 * tri.b..3 * tri.b + 3]);
        (rc1_raw + corr_c).store(&mut pos[3 * tri.c..3 * tri.c + 3]);

        if track_v {
            if let Some(ref mut v) = velocities {
                for (idx, corr) in [(tri.a, corr_a), (tri.b, corr_b), (tri.c, corr_c)] {
                    v[3 * idx] += corr.x * inv_dt;
                    v[3 * idx + 1] += corr.y * inv_dt;
                    v[3 * idx + 2] += corr.z * inv_dt;
                }
            }
        }
    }
    Ok(())
}

/// Apply analytic SETTLE velocity constraints (exact closed-form 3×3 solve) to
/// rigid triangles so `r_ij · (v_j - v_i) = 0` to machine precision.
pub fn settle_velocities(
    atoms: &Atoms,
    triangles: &[SettleTriangle],
    velocities: &mut [f64],
) -> Result<()> {
    if triangles.is_empty() {
        return Ok(());
    }
    let nat = atoms.size();
    if velocities.len() != 3 * nat {
        return Err(FastAtomsError::dynamics(
            "settle_velocities: velocities length mismatch",
        ));
    }
    let (pbc, cell, inv_cell) = cell_info(atoms);
    let pos = atoms.positions();
    let masses = atoms.masses();

    for tri in triangles {
        let ima = 1.0 / masses[tri.a];
        let imb = 1.0 / masses[tri.b];
        let imc = 1.0 / masses[tri.c];

        // Bond unit vectors: e_ab (a->b), e_bc (b->c), e_ca (c->a)
        let e_ab = displacement(pos, tri.a, tri.b, pbc, &cell, &inv_cell).normalized();
        let e_bc = displacement(pos, tri.b, tri.c, pbc, &cell, &inv_cell).normalized();
        let e_ca = displacement(pos, tri.c, tri.a, pbc, &cell, &inv_cell).normalized();

        let va = Vec3::load(&velocities[3 * tri.a..3 * tri.a + 3]);
        let vb = Vec3::load(&velocities[3 * tri.b..3 * tri.b + 3]);
        let vc = Vec3::load(&velocities[3 * tri.c..3 * tri.c + 3]);

        // Relative radial velocities along the 3 bonds
        let rhs = Vec3::new(
            dot(e_ab, vb - va),
            dot(e_bc, vc - vb),
            dot(e_ca, va - vc),
        );

        // Velocity update:
        // va' = va + ima * (l0 * e_ab - l2 * e_ca)
        // vb' = vb + imb * (l1 * e_bc - l0 * e_ab)
        // vc' = vc + imc * (l2 * e_ca - l1 * e_bc)
        // Enforcing e_ab·(vb'-va') = 0, e_bc·(vc'-vb') = 0, e_ca·(va'-vc') = 0:
        let cab_bc = dot(e_ab, e_bc);
        let cbc_ca = dot(e_bc, e_ca);
        let cca_ab = dot(e_ca, e_ab);

        let mat = Mat3::new(
            ima + imb,        -imb * cab_bc,   -ima * cca_ab,
            -imb * cab_bc,    imb + imc,       -imc * cbc_ca,
            -ima * cca_ab,    -imc * cbc_ca,   imc + ima,
        );
        if mat.determinant().abs() < 1e-14 {
            return Err(FastAtomsError::dynamics(
                "settle_velocities: singular constraint matrix",
            ));
        }
        // Row-vector Vec3 * Mat3^T = Mat3 * col_vec (mat is symmetric!)
        let lam = rhs * mat.inverse();

        let va_new = va + (e_ab * lam.x - e_ca * lam.z) * ima;
        let vb_new = vb + (e_bc * lam.y - e_ab * lam.x) * imb;
        let vc_new = vc + (e_ca * lam.z - e_bc * lam.y) * imc;
        va_new.store(&mut velocities[3 * tri.a..3 * tri.a + 3]);
        vb_new.store(&mut velocities[3 * tri.b..3 * tri.b + 3]);
        vc_new.store(&mut velocities[3 * tri.c..3 * tri.c + 3]);
    }
    Ok(())
}

#[cfg(test)]
mod settle_tests {
    use super::*;
    use crate::core::cell::Cell;

    #[test]
    fn analytic_settle_enforces_water_geometry_and_velocities_to_machine_precision() {
        let r_oh = 1.0_f64;
        let theta = 109.47_f64.to_radians();
        let r_hh = 2.0 * r_oh * (0.5 * theta).sin();
        let y_h = r_oh * (0.5 * theta).cos();
        let x_h = 0.5 * r_hh;
        let init_pos = vec![
            0.0, 0.0, 0.0,
            x_h, y_h, 0.0,
            -x_h, y_h, 0.0,
        ];
        let mut atoms = Atoms::from_symbols(
            &["O".into(), "H".into(), "H".into()],
            init_pos.clone(),
            Cell::cubic(15.0),
        )
        .unwrap();
        let tri = SettleTriangle { a: 0, b: 1, c: 2, d_ab: r_oh, d_bc: r_hh };

        // Perturb trial positions in all 3 dimensions
        let mut vel = vec![0.02, -0.01, 0.03, -0.04, 0.05, -0.02, 0.03, -0.02, 0.01];
        let dt = 0.1;
        for k in 0..9 {
            atoms.positions_mut()[k] += vel[k] * dt;
        }
        settle_positions(&mut atoms, &[tri], &init_pos, Some(&mut vel), dt).unwrap();
        let d01 = (atoms.position(1) - atoms.position(0)).norm();
        let d02 = (atoms.position(2) - atoms.position(0)).norm();
        let d12 = (atoms.position(2) - atoms.position(1)).norm();
        assert!((d01 - r_oh).abs() < 1e-12, "d_OH1 = {}", d01);
        assert!((d02 - r_oh).abs() < 1e-12, "d_OH2 = {}", d02);
        assert!((d12 - r_hh).abs() < 1e-12, "d_HH = {}", d12);

        settle_velocities(&atoms, &[tri], &mut vel).unwrap();
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let r = atoms.position(j) - atoms.position(i);
            let dv = Vec3::new(
                vel[3 * j] - vel[3 * i],
                vel[3 * j + 1] - vel[3 * i + 1],
                vel[3 * j + 2] - vel[3 * i + 2],
            );
            assert!(dot(r, dv).abs() < 1e-13, "radial velocity residual = {}", dot(r, dv));
        }
    }
}
