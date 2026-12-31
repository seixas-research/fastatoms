//! Composable [`CoordinateFilter`] abstraction unifying atomic coordinates,
//! cell-relaxation parameterizations, constraints, and symmetry projectors
//! across `Optimizer` and `NEB`.

use crate::core::atoms::Atoms;
use crate::error::Result;
use crate::optimize::types_math::Evaluation;
use crate::optimize::variables::{AtomicVariables, CellVariables, CellVariablesOptions, Variables};

/// Maps an [`Atoms`] structure into an unconstrained or projected optimization
/// coordinate vector `x` and transforms forces/stresses into gradients `∇E(x)`.
pub trait CoordinateFilter: Variables + Send + Sync {
    /// Project Cartesian forces in-place onto the filter's allowed subspace.
    fn project_forces(&self, atoms: &Atoms, forces: &mut [f64]) -> Result<()> {
        atoms.adjust_forces(forces)
    }

    /// Number of degrees of freedom removed by this filter.
    fn removed_dof(&self, atoms: &Atoms) -> usize {
        atoms
            .constrained_degrees_of_freedom()
            .unwrap_or(0)
            .max(0) as usize
    }
}

/// Standard Cartesian atomic-position filter (respects `atoms.constraints()`).
#[derive(Clone, Debug)]
pub struct AtomicFilter(pub AtomicVariables);

impl AtomicFilter {
    pub fn new(natoms: usize) -> Self {
        Self(AtomicVariables::new(natoms))
    }
}

impl Variables for AtomicFilter {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn size(&self) -> usize {
        self.0.size()
    }
    fn atom_rows(&self) -> usize {
        self.0.atom_rows()
    }
    fn pack(&self, atoms: &Atoms) -> Result<Vec<f64>> {
        self.0.pack(atoms)
    }
    fn unpack(&self, x: &[f64], atoms: &mut Atoms) -> Result<()> {
        self.0.unpack(x, atoms)
    }
    fn evaluate(&self, atoms: &mut Atoms) -> Result<Evaluation> {
        self.0.evaluate(atoms)
    }
}

impl CoordinateFilter for AtomicFilter {}

/// Coupled atomic-position and unit-cell filter wrapping [`CellVariables`].
#[derive(Clone, Debug)]
pub struct CellFilter(pub CellVariables);

impl CellFilter {
    pub fn new(atoms: &Atoms, options: CellVariablesOptions) -> Result<Self> {
        Ok(Self(CellVariables::new(atoms, options)?))
    }
}

impl Variables for CellFilter {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn size(&self) -> usize {
        self.0.size()
    }
    fn atom_rows(&self) -> usize {
        self.0.atom_rows()
    }
    fn pack(&self, atoms: &Atoms) -> Result<Vec<f64>> {
        self.0.pack(atoms)
    }
    fn unpack(&self, x: &[f64], atoms: &mut Atoms) -> Result<()> {
        self.0.unpack(x, atoms)
    }
    fn evaluate(&self, atoms: &mut Atoms) -> Result<Evaluation> {
        self.0.evaluate(atoms)
    }
}

impl CoordinateFilter for CellFilter {}
