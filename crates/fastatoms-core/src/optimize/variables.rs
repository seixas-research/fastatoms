use crate::calculators::results::{voigt_to_matrix, Property};
use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::optimize::types_math::vector_math::{max_row_norm, max_row_norm_range, scaled};
use crate::optimize::types_math::Evaluation;

fn evaluate_calculator(
    atoms: &mut Atoms,
    properties: &[Property],
) -> Result<(f64, Vec<f64>, Option<[f64; 6]>)> {
    let calc_arc = atoms
        .calculator()
        .ok_or_else(|| {
            FastAtomsError::optimizer(
                "the structure has no calculator; attach one before relaxing it (Python: atoms.calc = ...)",
            )
        })?
        .clone();

    let mut guard = calc_arc
        .lock()
        .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
    guard.calculate(atoms, properties)?;
    let res = guard.results();
    let energy = res.energy.ok_or_else(|| {
        FastAtomsError::optimizer("calculator produced no potential energy")
    })?;
    let forces = res.forces.clone();
    let stress = res.stress;
    Ok((energy, forces, stress))
}

pub trait Variables {
    fn name(&self) -> &str;
    fn size(&self) -> usize;
    fn atom_rows(&self) -> usize;
    fn pack(&self, atoms: &Atoms) -> Result<Vec<f64>>;
    fn unpack(&self, x: &[f64], atoms: &mut Atoms) -> Result<()>;
    fn evaluate(&self, atoms: &mut Atoms) -> Result<Evaluation>;

    fn fmax(&self, gradient: &[f64]) -> Result<f64> {
        max_row_norm(gradient)
    }

    fn atomic_fmax(&self, gradient: &[f64]) -> f64 {
        max_row_norm_range(gradient, 0, self.atom_rows())
    }
}

#[derive(Clone, Debug)]
pub struct AtomicVariables {
    natoms: usize,
}

impl AtomicVariables {
    pub fn new(natoms: usize) -> Self {
        Self { natoms }
    }
}

impl Variables for AtomicVariables {
    fn name(&self) -> &str {
        "positions"
    }

    fn size(&self) -> usize {
        3 * self.natoms
    }

    fn atom_rows(&self) -> usize {
        self.natoms
    }

    fn pack(&self, atoms: &Atoms) -> Result<Vec<f64>> {
        if atoms.size() != self.natoms {
            return Err(FastAtomsError::optimizer(
                "the structure changed size during the relaxation",
            ));
        }
        Ok(atoms.positions().to_vec())
    }

    fn unpack(&self, x: &[f64], atoms: &mut Atoms) -> Result<()> {
        atoms.move_to(x)
    }

    fn evaluate(&self, atoms: &mut Atoms) -> Result<Evaluation> {
        let (energy, mut forces, _) =
            evaluate_calculator(atoms, &[Property::Energy, Property::Forces])?;
        atoms.adjust_forces(&mut forces)?;
        Ok(Evaluation {
            energy,
            gradient: scaled(-1.0, forces),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellVariablesOptions {
    pub cell_factor: f64,
    pub pressure: f64,
    pub mask: [f64; 6],
}

impl Default for CellVariablesOptions {
    fn default() -> Self {
        Self {
            cell_factor: 0.0,
            pressure: 0.0,
            mask: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        }
    }
}

#[derive(Clone, Debug)]
pub struct CellVariables {
    natoms: usize,
    reference_cell: Mat3,
    reference_inverse: Mat3,
    cell_factor: f64,
    pressure: f64,
    mask: Mat3,
}

impl CellVariables {
    pub fn new(atoms: &Atoms, options: CellVariablesOptions) -> Result<Self> {
        if !atoms.cell().is_invertible() {
            return Err(FastAtomsError::optimizer(
                "relaxing the cell needs a structure with a full 3x3 cell; give it one first",
            ));
        }
        if !atoms.cell().any_pbc() {
            return Err(FastAtomsError::optimizer(
                "relaxing the cell needs periodic boundary conditions; set atoms.pbc = True",
            ));
        }
        for &value in &options.mask {
            if !(0.0..=1.0).contains(&value) {
                return Err(FastAtomsError::optimizer(
                    "the cell mask entries must be between 0 and 1",
                ));
            }
        }
        let natoms = atoms.size();
        let reference_cell = *atoms.cell().matrix();
        let reference_inverse = reference_cell.inverse();
        let cell_factor = if options.cell_factor > 0.0 {
            options.cell_factor
        } else {
            natoms.max(1) as f64
        };
        let mask = voigt_to_matrix(&options.mask);

        Ok(Self {
            natoms,
            reference_cell,
            reference_inverse,
            cell_factor,
            pressure: options.pressure,
            mask,
        })
    }

    pub fn deformation(&self, atoms: &Atoms) -> Mat3 {
        self.reference_inverse * *atoms.cell().matrix()
    }

    pub fn reference_cell(&self) -> &Mat3 {
        &self.reference_cell
    }

    pub fn cell_factor(&self) -> f64 {
        self.cell_factor
    }
}

impl Variables for CellVariables {
    fn name(&self) -> &str {
        "positions+cell"
    }

    fn size(&self) -> usize {
        3 * self.natoms + 9
    }

    fn atom_rows(&self) -> usize {
        self.natoms
    }

    fn pack(&self, atoms: &Atoms) -> Result<Vec<f64>> {
        if atoms.size() != self.natoms {
            return Err(FastAtomsError::optimizer(
                "the structure changed size during the relaxation",
            ));
        }
        let s = self.deformation(atoms);
        let inv_s = s.inverse();
        let mut x = vec![0.0; self.size()];
        for i in 0..self.natoms {
            (atoms.position(i) * inv_s).store(&mut x[3 * i..3 * i + 3]);
        }
        for a in 0..3 {
            for b in 0..3 {
                let id = if a == b { 1.0 } else { 0.0 };
                x[3 * self.natoms + 3 * a + b] = (s[(a, b)] - id) * self.cell_factor;
            }
        }
        Ok(x)
    }

    fn unpack(&self, x: &[f64], atoms: &mut Atoms) -> Result<()> {
        if x.len() != self.size() {
            return Err(FastAtomsError::optimizer(
                "unpack: the coordinate vector has the wrong length",
            ));
        }
        let mut s = Mat3::default();
        for a in 0..3 {
            for b in 0..3 {
                let id = if a == b { 1.0 } else { 0.0 };
                s[(a, b)] = id + x[3 * self.natoms + 3 * a + b] / self.cell_factor;
            }
        }
        atoms.set_cell_matrix(self.reference_cell * s, false)?;

        let mut positions = vec![0.0; 3 * self.natoms];
        for i in 0..self.natoms {
            (Vec3::load(&x[3 * i..3 * i + 3]) * s).store(&mut positions[3 * i..3 * i + 3]);
        }
        atoms.move_to(&positions)
    }

    fn evaluate(&self, atoms: &mut Atoms) -> Result<Evaluation> {
        let (energy, mut forces, stress_opt) =
            evaluate_calculator(atoms, &[Property::Energy, Property::Forces, Property::Stress])?;
        let stress_voigt = stress_opt.ok_or_else(|| {
            FastAtomsError::optimizer("calculator produced no stress tensor")
        })?;
        atoms.adjust_forces(&mut forces)?;

        let s = self.deformation(atoms);
        let volume = atoms.volume();
        let mut out = Evaluation {
            energy: energy + self.pressure * volume,
            gradient: vec![0.0; self.size()],
        };

        let transposed = s.transposed();
        for i in 0..self.natoms {
            let f = Vec3::load(&forces[3 * i..3 * i + 3]);
            ((-f) * transposed).store(&mut out.gradient[3 * i..3 * i + 3]);
        }

        let mut stress = voigt_to_matrix(&stress_voigt);
        for k in 0..3 {
            stress[(k, k)] += self.pressure;
        }
        let cell_gradient = s.inverse().transposed() * stress;
        for a in 0..3 {
            for b in 0..3 {
                out.gradient[3 * self.natoms + 3 * a + b] =
                    cell_gradient[(a, b)] * volume / self.cell_factor * self.mask[(a, b)];
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// ExpCellVariables (FrechetCellFilter: 6-DOF symmetric exp(E) parameterization)
// ---------------------------------------------------------------------------

const SQRT2: f64 = std::f64::consts::SQRT_2;
const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Symmetric 3×3 matrix from orthonormal 6-vector `[xx, yy, zz, √2 yz, √2 xz, √2 xy]`.
fn voigt6_to_sym_nalgebra(v: &[f64]) -> nalgebra::Matrix3<f64> {
    let yz = v[3] * INV_SQRT2;
    let xz = v[4] * INV_SQRT2;
    let xy = v[5] * INV_SQRT2;
    nalgebra::Matrix3::new(
        v[0], xy, xz,
        xy, v[1], yz,
        xz, yz, v[2],
    )
}

/// Orthonormal 6-vector `[xx, yy, zz, √2 yz, √2 xz, √2 xy]` from symmetric 3×3 matrix.
fn sym_nalgebra_to_voigt6(m: &nalgebra::Matrix3<f64>) -> [f64; 6] {
    [
        m[(0, 0)],
        m[(1, 1)],
        m[(2, 2)],
        SQRT2 * 0.5 * (m[(1, 2)] + m[(2, 1)]),
        SQRT2 * 0.5 * (m[(0, 2)] + m[(2, 0)]),
        SQRT2 * 0.5 * (m[(0, 1)] + m[(1, 0)]),
    ]
}

fn mat3_to_na(m: &Mat3) -> nalgebra::Matrix3<f64> {
    nalgebra::Matrix3::new(
        m[(0, 0)], m[(0, 1)], m[(0, 2)],
        m[(1, 0)], m[(1, 1)], m[(1, 2)],
        m[(2, 0)], m[(2, 1)], m[(2, 2)],
    )
}

fn na_to_mat3(m: &nalgebra::Matrix3<f64>) -> Mat3 {
    Mat3::new(
        m[(0, 0)], m[(0, 1)], m[(0, 2)],
        m[(1, 0)], m[(1, 1)], m[(1, 2)],
        m[(2, 0)], m[(2, 1)], m[(2, 2)],
    )
}

/// 6-DOF rotation-free exponential cell parameterization (`FrechetCellFilter`):
/// `H(E) = H_0 * exp(E)` where `E = E^T` is symmetric logarithmic strain.
///
/// Advantages over 9-DOF linear `CellVariables`:
/// - Strictly positive cell volume `det(exp(E)) = exp(tr(E)) > 0` for all `E`.
/// - Eliminates the 3 redundant rotational degrees of freedom of the cell.
/// - Exact Daleckii–Krein Fréchet derivative of `exp(E)` for superlinear
///   BFGS/L-BFGS convergence even at large strains.
#[derive(Clone, Debug)]
pub struct ExpCellVariables {
    natoms: usize,
    reference_cell: Mat3,
    reference_inverse: Mat3,
    cell_factor: f64,
    pressure: f64,
    mask: [f64; 6],
}

impl ExpCellVariables {
    pub fn new(atoms: &Atoms, options: CellVariablesOptions) -> Result<Self> {
        if !atoms.cell().is_invertible() {
            return Err(FastAtomsError::optimizer(
                "relaxing the cell needs a structure with a full 3x3 cell; give it one first",
            ));
        }
        if !atoms.cell().any_pbc() {
            return Err(FastAtomsError::optimizer(
                "relaxing the cell needs periodic boundary conditions; set atoms.pbc = True",
            ));
        }
        for &value in &options.mask {
            if !(0.0..=1.0).contains(&value) {
                return Err(FastAtomsError::optimizer(
                    "the cell mask entries must be between 0 and 1",
                ));
            }
        }
        let natoms = atoms.size();
        let reference_cell = *atoms.cell().matrix();
        let reference_inverse = reference_cell.inverse();
        let cell_factor = if options.cell_factor > 0.0 {
            options.cell_factor
        } else {
            let v0 = atoms.volume().abs().max(1.0);
            (natoms.max(1) as f64).sqrt() * v0.cbrt()
        };
        Ok(Self {
            natoms,
            reference_cell,
            reference_inverse,
            cell_factor,
            pressure: options.pressure,
            mask: options.mask,
        })
    }

    /// Symmetric logarithmic strain `E = 0.5 * ln(S^T S)` where `S = H_0^{-1} H`.
    pub fn log_strain(&self, atoms: &Atoms) -> nalgebra::Matrix3<f64> {
        let s = mat3_to_na(&(self.reference_inverse * *atoms.cell().matrix()));
        // Right stretch tensor U = sqrt(S^T S) -> E = ln(U) = 0.5 ln(S^T S)
        let c = s.transpose() * s;
        let eig = c.symmetric_eigen();
        let mut diag = nalgebra::Matrix3::zeros();
        for k in 0..3 {
            diag[(k, k)] = 0.5 * eig.eigenvalues[k].max(1e-30).ln();
        }
        eig.eigenvectors * diag * eig.eigenvectors.transpose()
    }

    /// Symmetric exponential deformation `S = exp(E)`.
    fn exp_sym(e: &nalgebra::Matrix3<f64>) -> (Mat3, nalgebra::SymmetricEigen<f64, nalgebra::U3>) {
        let eig = e.symmetric_eigen();
        let mut diag = nalgebra::Matrix3::zeros();
        for k in 0..3 {
            diag[(k, k)] = eig.eigenvalues[k].exp();
        }
        let s_na = eig.eigenvectors * diag * eig.eigenvectors.transpose();
        (na_to_mat3(&s_na), eig)
    }
}

impl Variables for ExpCellVariables {
    fn name(&self) -> &str {
        "positions+exp_cell"
    }

    fn size(&self) -> usize {
        3 * self.natoms + 6
    }

    fn atom_rows(&self) -> usize {
        self.natoms
    }

    fn pack(&self, atoms: &Atoms) -> Result<Vec<f64>> {
        if atoms.size() != self.natoms {
            return Err(FastAtomsError::optimizer(
                "the structure changed size during the relaxation",
            ));
        }
        let s = self.reference_inverse * *atoms.cell().matrix();
        let inv_s = s.inverse();
        let mut x = vec![0.0; self.size()];
        for i in 0..self.natoms {
            (atoms.position(i) * inv_s).store(&mut x[3 * i..3 * i + 3]);
        }
        let e = self.log_strain(atoms);
        let v6 = sym_nalgebra_to_voigt6(&e);
        for k in 0..6 {
            x[3 * self.natoms + k] = v6[k] * self.cell_factor;
        }
        Ok(x)
    }

    fn unpack(&self, x: &[f64], atoms: &mut Atoms) -> Result<()> {
        if x.len() != self.size() {
            return Err(FastAtomsError::optimizer(
                "unpack: the coordinate vector has the wrong length",
            ));
        }
        let mut e_voigt = [0.0; 6];
        for k in 0..6 {
            e_voigt[k] = x[3 * self.natoms + k] / self.cell_factor;
        }
        let e = voigt6_to_sym_nalgebra(&e_voigt);
        let (s, _) = Self::exp_sym(&e);
        atoms.set_cell_matrix(self.reference_cell * s, false)?;

        let mut positions = vec![0.0; 3 * self.natoms];
        for i in 0..self.natoms {
            (Vec3::load(&x[3 * i..3 * i + 3]) * s).store(&mut positions[3 * i..3 * i + 3]);
        }
        atoms.move_to(&positions)
    }

    fn evaluate(&self, atoms: &mut Atoms) -> Result<Evaluation> {
        let (energy, mut forces, stress_opt) =
            evaluate_calculator(atoms, &[Property::Energy, Property::Forces, Property::Stress])?;
        let stress_voigt = stress_opt.ok_or_else(|| {
            FastAtomsError::optimizer("calculator produced no stress tensor")
        })?;
        atoms.adjust_forces(&mut forces)?;

        let e = self.log_strain(atoms);
        let (s, eig) = Self::exp_sym(&e);
        let volume = atoms.volume();
        let mut out = Evaluation {
            energy: energy + self.pressure * volume,
            gradient: vec![0.0; self.size()],
        };

        let transposed = s.transposed();
        for i in 0..self.natoms {
            let f = Vec3::load(&forces[3 * i..3 * i + 3]);
            ((-f) * transposed).store(&mut out.gradient[3 * i..3 * i + 3]);
        }

        // Gradient wrt S: G_S = V * S^{-T} * (σ + P I)
        let mut stress = voigt_to_matrix(&stress_voigt);
        for k in 0..3 {
            stress[(k, k)] += self.pressure;
        }
        let g_s = mat3_to_na(&(s.inverse().transposed() * stress)) * volume;
        let g_s_sym = 0.5 * (g_s + g_s.transpose());

        // Exact Daleckii–Krein Fréchet pullback: ∂H/∂E = Q [ (Q^T G_S Q) ⊙ Φ(λ) ] Q^T
        let q = eig.eigenvectors;
        let lam = eig.eigenvalues;
        let g_hat = q.transpose() * g_s_sym * q;
        let mut prod = nalgebra::Matrix3::zeros();
        for i in 0..3 {
            for j in 0..3 {
                let d = lam[i] - lam[j];
                let phi = if d.abs() < 1e-8 {
                    (0.5 * (lam[i] + lam[j])).exp()
                } else {
                    (lam[i].exp() - lam[j].exp()) / d
                };
                prod[(i, j)] = g_hat[(i, j)] * phi;
            }
        }
        let g_e = q * prod * q.transpose();
        let g_voigt = sym_nalgebra_to_voigt6(&g_e);
        for k in 0..6 {
            out.gradient[3 * self.natoms + k] = g_voigt[k] / self.cell_factor * self.mask[k];
        }
        Ok(out)
    }
}

#[cfg(test)]
mod exp_cell_tests {
    use super::*;
    use crate::build::{bulk, Lattice};
    use crate::calculators::LennardJonesCalculator;
    use std::sync::{Arc, Mutex};

    #[test]
    fn exp_cell_frechet_gradient_matches_central_finite_difference() {
        let mut ar = bulk(&["Ar"], Lattice::FCC, 5.1, 0.0, true).unwrap();
        // Apply anisotropic strain + shear to test non-commuting off-diagonal Fréchet terms
        let strain = Mat3::new(1.04, 0.03, -0.02, 0.03, 0.97, 0.025, -0.02, 0.025, 1.02);
        let new_cell = *ar.cell().matrix() * strain;
        ar.set_cell_matrix(new_cell, true).unwrap();
        ar.positions_mut()[0] += 0.07;
        ar.set_calculator(Some(Arc::new(Mutex::new(LennardJonesCalculator::default()))));

        let opts = CellVariablesOptions {
            cell_factor: 4.0,
            pressure: 0.002,
            mask: [1.0; 6],
        };
        let vars = ExpCellVariables::new(&ar, opts).unwrap();
        let x0 = vars.pack(&ar).unwrap();
        assert_eq!(x0.len(), 3 * ar.size() + 6);
        let eval0 = vars.evaluate(&mut ar).unwrap();

        let h = 1e-6;
        for k in 0..x0.len() {
            let mut xp = x0.clone();
            let mut xm = x0.clone();
            xp[k] += h;
            xm[k] -= h;
            vars.unpack(&xp, &mut ar).unwrap();
            let ep = vars.evaluate(&mut ar).unwrap().energy;
            vars.unpack(&xm, &mut ar).unwrap();
            let em = vars.evaluate(&mut ar).unwrap().energy;
            let fd = (ep - em) / (2.0 * h);
            assert!(
                (eval0.gradient[k] - fd).abs() < 1e-6,
                "component {} mismatch: analytic={} fd={}",
                k,
                eval0.gradient[k],
                fd
            );
        }
    }
}
