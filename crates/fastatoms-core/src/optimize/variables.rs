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
