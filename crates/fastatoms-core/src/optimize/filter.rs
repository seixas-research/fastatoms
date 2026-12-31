//! Composable [`CoordinateFilter`] abstraction unifying atomic coordinates,
//! cell-relaxation parameterizations, constraints, and symmetry projectors
//! across `Optimizer` and `NEB`.

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::optimize::types_math::Evaluation;
use crate::optimize::variables::{AtomicVariables, CellVariables, CellVariablesOptions, Variables};
use crate::symmetry::{find_symmetry, SymmetryDataset};

/// Project Cartesian atomic forces `F` (`3*N` flat slice) onto the space-group
/// invariant subspace defined by `dataset`.
///
/// In FastAtoms' row-vector convention (`r_{g(i)} = r_i R_g + t_g`), a
/// symmetry-preserving force field satisfies `F_{g(i)} = F_i R_g`, so the
/// orthogonal Reynolds projector is
/// `F_i^{sym} = (1 / |G|) Σ_{g ∈ G} F_{g(i)} R_g^T`.
pub fn symmetrize_forces(
    atoms: &Atoms,
    dataset: &SymmetryDataset,
    forces: &[f64],
) -> Result<Vec<f64>> {
    let n = atoms.size();
    if forces.len() != 3 * n {
        return Err(FastAtomsError::invalid_argument(format!(
            "symmetrize_forces: expected {} force components, got {}",
            3 * n,
            forces.len()
        )));
    }
    if dataset.operations.is_empty() || n == 0 {
        return Ok(forces.to_vec());
    }
    let inv_g = 1.0 / (dataset.operations.len() as f64);
    let mut out = vec![0.0f64; 3 * n];
    for op in &dataset.operations {
        if op.atom_map.len() != n {
            return Err(FastAtomsError::symmetry(
                "symmetrize_forces: symmetry atom_map size does not match atoms",
            ));
        }
        let rt = op.cartesian_rotation.transposed();
        for (i, &j) in op.atom_map.iter().enumerate() {
            let fj = Vec3::new(forces[3 * j], forces[3 * j + 1], forces[3 * j + 2]);
            let rotated = fj * rt;
            out[3 * i] += rotated.x;
            out[3 * i + 1] += rotated.y;
            out[3 * i + 2] += rotated.z;
        }
    }
    for v in &mut out {
        *v *= inv_g;
    }
    Ok(out)
}

/// Project a symmetric Cartesian 3×3 stress (or strain) tensor onto the
/// point-group invariant subspace of `dataset`.
///
/// Accepts 6 Voigt components `[xx, yy, zz, yz, xz, xy]` and returns the
/// symmetrized Voigt 6-vector.
pub fn symmetrize_stress(dataset: &SymmetryDataset, voigt: [f64; 6]) -> [f64; 6] {
    if dataset.operations.is_empty() {
        return voigt;
    }
    let sigma = Mat3::new(
        voigt[0], voigt[5], voigt[4],
        voigt[5], voigt[1], voigt[3],
        voigt[4], voigt[3], voigt[2],
    );
    let mut acc = Mat3::default();
    for op in &dataset.operations {
        let r = op.cartesian_rotation;
        let rot = r.transposed() * sigma * r;
        for k in 0..9 {
            acc.m[k] += rot.m[k];
        }
    }
    let inv_g = 1.0 / (dataset.operations.len() as f64);
    for k in 0..9 {
        acc.m[k] *= inv_g;
    }
    [
        acc[(0, 0)],
        acc[(1, 1)],
        acc[(2, 2)],
        0.5 * (acc[(1, 2)] + acc[(2, 1)]),
        0.5 * (acc[(0, 2)] + acc[(2, 0)]),
        0.5 * (acc[(0, 1)] + acc[(1, 0)]),
    ]
}

/// Project a 3×3 tensor (e.g. cell gradient) onto the point-group invariant
/// subspace of `dataset`.
pub fn symmetrize_tensor3(dataset: &SymmetryDataset, tensor: Mat3) -> Mat3 {
    if dataset.operations.is_empty() {
        return tensor;
    }
    let mut acc = Mat3::default();
    for op in &dataset.operations {
        let r = op.cartesian_rotation;
        let rot = r.transposed() * tensor * r;
        for k in 0..9 {
            acc.m[k] += rot.m[k];
        }
    }
    let inv_g = 1.0 / (dataset.operations.len() as f64);
    for k in 0..9 {
        acc.m[k] *= inv_g;
    }
    acc
}

/// Project atomic magnetic moments onto the axial-vector invariant subspace of
/// a relativistic [`crate::symmetry::magnetic::MagneticSpaceGroup`]:
/// `m_i^{sym} = (1 / |M|) Σ_{g ∈ M} θ_g det(R_g) (m_{g(i)} * R_g^T)`.
pub fn symmetrize_magmoms(
    msg: &crate::symmetry::magnetic::MagneticSpaceGroup,
    magmoms: &crate::core::atoms::MagneticMoments,
) -> Result<crate::core::atoms::MagneticMoments> {
    use crate::core::atoms::MagneticMoments;
    if magmoms.is_none() || msg.operations.is_empty() {
        return Ok(magmoms.clone());
    }
    let nat = magmoms.len();
    let vecs = magmoms.as_vectors(nat);
    let mut out = vec![Vec3::default(); nat];
    let inv_g = 1.0 / (msg.operations.len() as f64);

    for op in &msg.operations {
        if op.atom_map.len() != nat {
            return Err(FastAtomsError::symmetry(
                "symmetrize_magmoms: MSG atom_map length does not match magmoms length",
            ));
        }
        let rt = op.cartesian_rotation.transposed();
        let det = if op.cartesian_rotation.determinant() >= 0.0 {
            1.0
        } else {
            -1.0
        };
        let sign = op.theta() * det;
        for (i, &j) in op.atom_map.iter().enumerate() {
            out[i] += (vecs[j] * rt) * sign;
        }
    }
    for v in &mut out {
        *v *= inv_g;
    }
    match magmoms {
        MagneticMoments::Collinear(_) => {
            Ok(MagneticMoments::Collinear(out.iter().map(|v| v.z).collect()))
        }
        MagneticMoments::NonCollinear(_) => Ok(MagneticMoments::NonCollinear(out)),
        MagneticMoments::None => Ok(MagneticMoments::None),
    }
}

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

/// Space-group-preserving coordinate filter (`FixSymmetry`) that projects
/// atomic gradients (and cell deformation gradients when wrapping a cell
/// filter) onto the invariant subspace of the initial crystal symmetry group.
pub struct FixSymmetryFilter {
    inner: Box<dyn CoordinateFilter>,
    dataset: SymmetryDataset,
    natoms: usize,
    ref_positions: Vec<f64>,
}

impl FixSymmetryFilter {
    /// Wrap any [`CoordinateFilter`] using a precomputed [`SymmetryDataset`].
    pub fn new(
        inner: Box<dyn CoordinateFilter>,
        atoms: &Atoms,
        dataset: SymmetryDataset,
    ) -> Self {
        Self {
            inner,
            dataset,
            natoms: atoms.size(),
            ref_positions: atoms.positions().to_vec(),
        }
    }

    /// Detect crystal symmetry of `atoms` within `tolerance` (Å) and wrap an
    /// [`AtomicFilter`] to preserve that space group during relaxation.
    pub fn atomic(atoms: &Atoms, tolerance: f64) -> Result<Self> {
        let dataset = find_symmetry(atoms, tolerance)?;
        Ok(Self::new(
            Box::new(AtomicFilter::new(atoms.size())),
            atoms,
            dataset,
        ))
    }

    /// Detect crystal symmetry of `atoms` within `tolerance` (Å) and wrap a
    /// [`CellFilter`] to preserve that space group during variable-cell
    /// relaxation.
    pub fn cell(
        atoms: &Atoms,
        options: CellVariablesOptions,
        tolerance: f64,
    ) -> Result<Self> {
        let dataset = find_symmetry(atoms, tolerance)?;
        Ok(Self::new(
            Box::new(CellFilter::new(atoms, options)?),
            atoms,
            dataset,
        ))
    }

    pub fn dataset(&self) -> &SymmetryDataset {
        &self.dataset
    }
}

impl Variables for FixSymmetryFilter {
    fn name(&self) -> &str {
        "FixSymmetryFilter"
    }

    fn size(&self) -> usize {
        self.inner.size()
    }

    fn atom_rows(&self) -> usize {
        self.inner.atom_rows()
    }

    fn pack(&self, atoms: &Atoms) -> Result<Vec<f64>> {
        self.inner.pack(atoms)
    }

    fn unpack(&self, x: &[f64], atoms: &mut Atoms) -> Result<()> {
        let mut x_proj = x.to_vec();
        let n3 = 3 * self.natoms;
        if x_proj.len() >= n3 && self.ref_positions.len() == n3 {
            // Project atomic displacement (x - ref) onto symmetry-invariant subspace
            // when working in Cartesian coordinates (AtomicFilter).
            if self.inner.size() == n3 {
                let mut disp = vec![0.0; n3];
                for k in 0..n3 {
                    disp[k] = x_proj[k] - self.ref_positions[k];
                }
                let sym_disp = symmetrize_forces(atoms, &self.dataset, &disp)?;
                for k in 0..n3 {
                    x_proj[k] = self.ref_positions[k] + sym_disp[k];
                }
            }
        }
        self.inner.unpack(&x_proj, atoms)
    }

    fn evaluate(&self, atoms: &mut Atoms) -> Result<Evaluation> {
        let mut eval = self.inner.evaluate(atoms)?;
        let n3 = 3 * self.natoms;
        if eval.gradient.len() >= n3 {
            let sym_atom_grad = symmetrize_forces(atoms, &self.dataset, &eval.gradient[..n3])?;
            eval.gradient[..n3].copy_from_slice(&sym_atom_grad);
        }
        // If wrapping a 9-component cell gradient block, symmetrize it as a 3×3 tensor.
        if eval.gradient.len() == n3 + 9 {
            let g = &eval.gradient[n3..n3 + 9];
            let mat = Mat3::new(g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8]);
            let sym_mat = symmetrize_tensor3(&self.dataset, mat);
            eval.gradient[n3..n3 + 9].copy_from_slice(&sym_mat.m);
        } else if eval.gradient.len() == n3 + 6 {
            let voigt = [
                eval.gradient[n3],
                eval.gradient[n3 + 1],
                eval.gradient[n3 + 2],
                eval.gradient[n3 + 3],
                eval.gradient[n3 + 4],
                eval.gradient[n3 + 5],
            ];
            let sym_v = symmetrize_stress(&self.dataset, voigt);
            eval.gradient[n3..n3 + 6].copy_from_slice(&sym_v);
        }
        Ok(eval)
    }
}

impl CoordinateFilter for FixSymmetryFilter {
    fn project_forces(&self, atoms: &Atoms, forces: &mut [f64]) -> Result<()> {
        self.inner.project_forces(atoms, forces)?;
        let sym = symmetrize_forces(atoms, &self.dataset, forces)?;
        forces.copy_from_slice(&sym);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{bulk, Lattice};
    use crate::core::cell::Cell;

    #[test]
    fn symmetrize_forces_and_stress_are_strictly_group_invariant() {
        // Diamond Si (Fd-3m, 48 ops in conventional cell -> 8 atoms, 192 ops)
        let si = bulk(&["Si"], Lattice::Diamond, 5.43, 0.0, true).unwrap();
        let ds = find_symmetry(&si, 1e-3).unwrap();
        assert!(ds.operations.len() >= 48);

        // Construct arbitrary non-symmetric forces and stress
        let mut forces = vec![0.0; 3 * si.size()];
        for (k, v) in forces.iter_mut().enumerate() {
            *v = ((k as f64) * 1.37 + 0.5).sin();
        }
        let sym_f = symmetrize_forces(&si, &ds, &forces).unwrap();
        // In diamond Si every site has Td site symmetry -> invariant force must be 0!
        for &v in &sym_f {
            assert!(v.abs() < 1e-12, "diamond Si symmetry-allowed force should be 0, got {}", v);
        }

        // Now test a structure with free internal Wyckoff parameter (wurtzite / rutile-like:
        // tetragonal P4/mmm with two atoms at (0,0,z) and (0,0,-z))
        let cell = Cell::orthorhombic(4.0, 4.0, 6.0);
        let mut atoms = Atoms::new(
            vec![14, 14],
            vec![0.0, 0.0, 1.2, 0.0, 0.0, 4.8],
            cell,
        )
        .unwrap();
        let ds2 = find_symmetry(&atoms, 1e-3).unwrap();
        let raw_f = vec![0.3, -0.7, 1.5, -0.2, 0.4, -0.5];
        let sym_f2 = symmetrize_forces(&atoms, &ds2, &raw_f).unwrap();
        // x, y must vanish by C4v site symmetry; z components must be equal and opposite: (1.5 - (-0.5))/2 = 1.0
        assert!(sym_f2[0].abs() < 1e-12 && sym_f2[1].abs() < 1e-12);
        assert!((sym_f2[2] - 1.0).abs() < 1e-12);
        assert!(sym_f2[3].abs() < 1e-12 && sym_f2[4].abs() < 1e-12);
        assert!((sym_f2[5] + 1.0).abs() < 1e-12);

        // Verify strict invariance under every group op
        for op in &ds2.operations {
            for i in 0..atoms.size() {
                let j = op.atom_map[i];
                let fi = Vec3::new(sym_f2[3 * i], sym_f2[3 * i + 1], sym_f2[3 * i + 2]);
                let fj = Vec3::new(sym_f2[3 * j], sym_f2[3 * j + 1], sym_f2[3 * j + 2]);
                let expected = fi * op.cartesian_rotation;
                assert!((fj - expected).norm() < 1e-12);
            }
        }

        // Stress symmetrization in tetragonal P4/mmm: xx == yy, shears == 0, zz independent
        let raw_s = [1.0, 3.0, 5.0, 0.4, -0.7, 0.9];
        let sym_s = symmetrize_stress(&ds2, raw_s);
        assert!((sym_s[0] - 2.0).abs() < 1e-12);
        assert!((sym_s[1] - 2.0).abs() < 1e-12);
        assert!((sym_s[2] - 5.0).abs() < 1e-12);
        assert!(sym_s[3].abs() < 1e-12 && sym_s[4].abs() < 1e-12 && sym_s[5].abs() < 1e-12);

        // FixSymmetryFilter::atomic project_forces works cleanly
        let filter = FixSymmetryFilter::atomic(&atoms, 1e-3).unwrap();
        let mut f_mut = raw_f.clone();
        filter.project_forces(&atoms, &mut f_mut).unwrap();
        assert!((f_mut[2] - 1.0).abs() < 1e-12 && (f_mut[5] + 1.0).abs() < 1e-12);
        let _ = &mut atoms;
    }
}
