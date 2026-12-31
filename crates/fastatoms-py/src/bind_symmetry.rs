use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

use fastatoms_core::symmetry::{
    analyse as core_analyse, analyse_cell as core_analyse_cell,
    classify_rotation as core_classify_rotation, conventional_cell as core_conventional_cell,
    crystal_system_name, crystallographic_point_groups,
    identify_point_group as core_identify_point_group, niggli_reduce as core_niggli_reduce,
    primitive_cell as core_primitive_cell, rotation_type_name,
    space_group_number as core_space_group_number, space_group_symbol as core_space_group_symbol,
    space_group_table as core_space_group_table, CellAnalysis, Centring, CrystalSystem, PointGroup,
    RotationType, SpaceGroup, WyckoffPosition,
};

use crate::bind_atoms::PyAtoms;
use crate::bind_phonon::PySymmetryOperation;
use crate::helpers::{extract_mat3, mat3_to_array, to_py_err, vec3_to_array};

#[pyclass(name = "CrystalSystem", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyCrystalSystem {
    #[pyo3(name = "triclinic")]
    Triclinic = 0,
    #[pyo3(name = "monoclinic")]
    Monoclinic = 1,
    #[pyo3(name = "orthorhombic")]
    Orthorhombic = 2,
    #[pyo3(name = "tetragonal")]
    Tetragonal = 3,
    #[pyo3(name = "trigonal")]
    Trigonal = 4,
    #[pyo3(name = "hexagonal")]
    Hexagonal = 5,
    #[pyo3(name = "cubic")]
    Cubic = 6,
}

impl From<CrystalSystem> for PyCrystalSystem {
    fn from(s: CrystalSystem) -> Self {
        match s {
            CrystalSystem::Triclinic => Self::Triclinic,
            CrystalSystem::Monoclinic => Self::Monoclinic,
            CrystalSystem::Orthorhombic => Self::Orthorhombic,
            CrystalSystem::Tetragonal => Self::Tetragonal,
            CrystalSystem::Trigonal => Self::Trigonal,
            CrystalSystem::Hexagonal => Self::Hexagonal,
            CrystalSystem::Cubic => Self::Cubic,
        }
    }
}

#[pyclass(name = "RotationType", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyRotationType {
    #[pyo3(name = "identity")]
    Identity = 0,
    #[pyo3(name = "two")]
    Two = 1,
    #[pyo3(name = "three")]
    Three = 2,
    #[pyo3(name = "four")]
    Four = 3,
    #[pyo3(name = "six")]
    Six = 4,
    #[pyo3(name = "inversion")]
    Inversion = 5,
    #[pyo3(name = "mirror")]
    Mirror = 6,
    #[pyo3(name = "bar_three")]
    BarThree = 7,
    #[pyo3(name = "bar_four")]
    BarFour = 8,
    #[pyo3(name = "bar_six")]
    BarSix = 9,
}

impl From<RotationType> for PyRotationType {
    fn from(r: RotationType) -> Self {
        match r {
            RotationType::Identity => Self::Identity,
            RotationType::Two => Self::Two,
            RotationType::Three => Self::Three,
            RotationType::Four => Self::Four,
            RotationType::Six => Self::Six,
            RotationType::Inversion => Self::Inversion,
            RotationType::Mirror => Self::Mirror,
            RotationType::BarThree => Self::BarThree,
            RotationType::BarFour => Self::BarFour,
            RotationType::BarSix => Self::BarSix,
        }
    }
}

#[pyclass(name = "Centring", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyCentring {
    #[pyo3(name = "P")]
    P = 0,
    #[pyo3(name = "A")]
    A = 1,
    #[pyo3(name = "B")]
    B = 2,
    #[pyo3(name = "C")]
    C = 3,
    #[pyo3(name = "I")]
    I = 4,
    #[pyo3(name = "F")]
    F = 5,
    #[pyo3(name = "R")]
    R = 6,
}

impl From<Centring> for PyCentring {
    fn from(c: Centring) -> Self {
        match c {
            Centring::P => Self::P,
            Centring::A => Self::A,
            Centring::B => Self::B,
            Centring::C => Self::C,
            Centring::I => Self::I,
            Centring::F => Self::F,
            Centring::R => Self::R,
        }
    }
}

#[pyclass(name = "PointGroup", from_py_object)]
#[derive(Clone)]
pub struct PyPointGroup {
    pub inner: PointGroup,
}

#[pymethods]
impl PyPointGroup {
    #[getter]
    fn symbol(&self) -> &str {
        &self.inner.symbol
    }
    #[getter]
    fn schoenflies(&self) -> &str {
        &self.inner.schoenflies
    }
    #[getter]
    fn order(&self) -> i32 {
        self.inner.order
    }
    #[getter]
    fn system(&self) -> PyCrystalSystem {
        self.inner.system.into()
    }
    #[getter]
    fn system_name(&self) -> &'static str {
        crystal_system_name(self.inner.system)
    }
    #[getter]
    fn centrosymmetric(&self) -> bool {
        self.inner.centrosymmetric
    }
    #[getter]
    fn enantiomorphic(&self) -> bool {
        self.inner.enantiomorphic
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "CellAnalysis", from_py_object)]
#[derive(Clone)]
pub struct PyCellAnalysis {
    pub inner: CellAnalysis,
}

#[pymethods]
impl PyCellAnalysis {
    #[getter]
    fn point_group(&self) -> PyPointGroup {
        PyPointGroup {
            inner: self.inner.point_group.clone(),
        }
    }
    #[getter]
    fn system(&self) -> PyCrystalSystem {
        self.inner.system.into()
    }
    #[getter]
    fn centring(&self) -> PyCentring {
        self.inner.centring.into()
    }
    #[getter]
    fn primitive_atoms(&self) -> usize {
        self.inner.primitive_atoms
    }
    #[getter]
    fn conventional_atoms(&self) -> usize {
        self.inner.conventional_atoms
    }
    #[getter]
    fn input_multiplicity(&self) -> i32 {
        self.inner.input_multiplicity
    }
    #[getter]
    fn to_primitive<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.to_primitive)
    }
    #[getter]
    fn to_conventional<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.to_conventional)
    }
    #[getter]
    fn conventional_cell<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.conventional_cell)
    }
    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "WyckoffPosition", from_py_object)]
#[derive(Clone)]
pub struct PyWyckoffPosition {
    pub inner: WyckoffPosition,
}

#[pymethods]
impl PyWyckoffPosition {
    #[getter]
    fn letter(&self) -> String {
        self.inner.letter.to_string()
    }
    #[getter]
    fn multiplicity(&self) -> i32 {
        self.inner.multiplicity
    }
    #[getter]
    fn site_symmetry(&self) -> &str {
        &self.inner.site_symmetry
    }
    #[getter]
    fn atoms(&self) -> Vec<usize> {
        self.inner.atoms.clone()
    }
    #[getter]
    fn representative<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_array(py, self.inner.representative)
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "SpaceGroup", from_py_object)]
#[derive(Clone)]
pub struct PySpaceGroup {
    pub inner: SpaceGroup,
}

#[pymethods]
impl PySpaceGroup {
    #[getter]
    fn number(&self) -> i32 {
        self.inner.number
    }
    #[getter]
    fn hermann_mauguin(&self) -> &str {
        &self.inner.hermann_mauguin
    }
    #[getter]
    fn hermann_mauguin_full(&self) -> &str {
        &self.inner.hermann_mauguin_full
    }
    #[getter]
    fn schoenflies(&self) -> &str {
        &self.inner.schoenflies
    }
    #[getter]
    fn point_group(&self) -> PyPointGroup {
        PyPointGroup {
            inner: self.inner.point_group.clone(),
        }
    }
    #[getter]
    fn system(&self) -> PyCrystalSystem {
        self.inner.system.into()
    }
    #[getter]
    fn centring(&self) -> PyCentring {
        self.inner.centring.into()
    }
    #[getter]
    fn primitive(&self) -> PyAtoms {
        PyAtoms::from_core(self.inner.primitive.clone())
    }
    #[getter]
    fn operations(&self) -> Vec<PySymmetryOperation> {
        self.inner
            .operations
            .iter()
            .cloned()
            .map(|inner| PySymmetryOperation { inner })
            .collect()
    }
    #[getter]
    fn wyckoff(&self) -> Vec<PyWyckoffPosition> {
        self.inner
            .wyckoff
            .iter()
            .cloned()
            .map(|inner| PyWyckoffPosition { inner })
            .collect()
    }
    #[getter]
    fn primitive_atoms(&self) -> usize {
        self.inner.primitive_atoms
    }
    #[getter]
    fn conventional_atoms(&self) -> usize {
        self.inner.conventional_atoms
    }
    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance
    }
    #[getter]
    fn order(&self) -> usize {
        self.inner.order()
    }
    fn summary(&self) -> String {
        self.inner.summary()
    }
    fn __len__(&self) -> usize {
        self.inner.order()
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-5))]
pub fn analyse(atoms: &PyAtoms, tolerance: f64) -> PyResult<PySpaceGroup> {
    let core = atoms.to_core_cloned()?;
    let sg = core_analyse(&core, tolerance).map_err(to_py_err)?;
    Ok(PySpaceGroup { inner: sg })
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-5))]
fn analyse_cell(atoms: &PyAtoms, tolerance: f64) -> PyResult<PyCellAnalysis> {
    let core = atoms.to_core_cloned()?;
    let ca = core_analyse_cell(&core, tolerance).map_err(to_py_err)?;
    Ok(PyCellAnalysis { inner: ca })
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-5))]
fn niggli_reduce(atoms: &PyAtoms, tolerance: f64) -> PyResult<PyAtoms> {
    let core = atoms.to_core_cloned()?;
    let reduced = core_niggli_reduce(&core, tolerance).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(reduced))
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-5))]
pub fn primitive_cell(atoms: &PyAtoms, tolerance: f64) -> PyResult<PyAtoms> {
    let core = atoms.to_core_cloned()?;
    let prim = core_primitive_cell(&core, tolerance).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(prim))
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-5))]
pub fn conventional_cell(atoms: &PyAtoms, tolerance: f64) -> PyResult<PyAtoms> {
    let core = atoms.to_core_cloned()?;
    let conv = core_conventional_cell(&core, tolerance).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(conv))
}

#[pyfunction]
#[pyo3(signature = (source, tolerance=1e-5))]
fn point_group(source: &Bound<'_, PyAny>, tolerance: f64) -> PyResult<PyPointGroup> {
    if let Ok(atoms_ref) = source.extract::<PyRef<'_, PyAtoms>>() {
        let core = atoms_ref.to_core_cloned()?;
        let ca = core_analyse_cell(&core, tolerance).map_err(to_py_err)?;
        return Ok(PyPointGroup {
            inner: ca.point_group,
        });
    }
    let mut rots = Vec::new();
    for item in source.try_iter()? {
        rots.push(extract_mat3(&item?)?);
    }
    let pg = core_identify_point_group(&rots).map_err(to_py_err)?;
    Ok(PyPointGroup { inner: pg })
}

#[pyfunction]
fn identify_point_group(rotations: &Bound<'_, PyAny>) -> PyResult<PyPointGroup> {
    let mut rots = Vec::new();
    for item in rotations.try_iter()? {
        rots.push(extract_mat3(&item?)?);
    }
    let pg = core_identify_point_group(&rots).map_err(to_py_err)?;
    Ok(PyPointGroup { inner: pg })
}

#[pyfunction]
fn point_groups() -> Vec<PyPointGroup> {
    crystallographic_point_groups()
        .iter()
        .cloned()
        .map(|inner| PyPointGroup { inner })
        .collect()
}

#[pyfunction]
fn classify_rotation(rotation: &Bound<'_, PyAny>) -> PyResult<(&'static str, PyRotationType)> {
    let mat = extract_mat3(rotation)?;
    let r = core_classify_rotation(&mat).map_err(to_py_err)?;
    Ok((rotation_type_name(r), r.into()))
}

#[pyfunction]
fn space_group_table() -> Vec<(i32, String)> {
    core_space_group_table().to_vec()
}

#[pyfunction]
fn space_group_number(hermann_mauguin: &str) -> i32 {
    core_space_group_number(hermann_mauguin)
}

#[pyfunction]
fn space_group_symbol(number: i32) -> PyResult<String> {
    core_space_group_symbol(number).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-2))]
fn molecular_point_group<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    tolerance: f64,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let pg = fastatoms_core::symmetry::molecular::identify_molecular_point_group(&core, tolerance)
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("symbol", pg.symbol)?;
    dict.set_item("order", pg.order)?;
    let rotor = match pg.rotor_type {
        fastatoms_core::symmetry::molecular::RotorType::Atom => "atom",
        fastatoms_core::symmetry::molecular::RotorType::Linear => "linear",
        fastatoms_core::symmetry::molecular::RotorType::SphericalTop => "spherical_top",
        fastatoms_core::symmetry::molecular::RotorType::SymmetricTop => "symmetric_top",
        fastatoms_core::symmetry::molecular::RotorType::AsymmetricTop => "asymmetric_top",
    };
    dict.set_item("rotor_type", rotor)?;
    dict.set_item("centrosymmetric", pg.has_inversion)?;
    dict.set_item("has_inversion", pg.has_inversion)?;
    dict.set_item("principal_order", pg.principal_order)?;
    let is_chiral = pg.operations.iter().all(|m| m.determinant() > 0.0);
    dict.set_item("is_chiral", is_chiral)?;
    dict.set_item("principal_moments", vec3_to_array(py, pg.moments_of_inertia))?;
    dict.set_item("principal_axes", mat3_to_array(py, &pg.principal_axes))?;
    dict.set_item("center_of_mass", vec3_to_array(py, pg.center_of_mass))?;
    let ops: Vec<Bound<'py, PyArray2<f64>>> = pg
        .operations
        .iter()
        .map(|m| mat3_to_array(py, m))
        .collect();
    dict.set_item("operations", ops)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-2))]
fn symmetrize_molecule(atoms: &PyAtoms, tolerance: f64) -> PyResult<PyAtoms> {
    let core = atoms.to_core_cloned()?;
    let (out, _rmsd) = fastatoms_core::symmetry::molecular::symmetrize_molecule(&core, tolerance)
        .map_err(to_py_err)?;
    Ok(PyAtoms::from_core(out))
}

#[pyfunction]
#[pyo3(signature = (atoms, mesh, shift=[0.0, 0.0, 0.0], time_reversal=true, tolerance=1e-4))]
fn generate_ibz_mesh<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    mesh: [usize; 3],
    shift: [f64; 3],
    time_reversal: bool,
    tolerance: f64,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let ibz = fastatoms_core::symmetry::ibz::generate_ibz_mesh(
        &core,
        mesh,
        shift,
        tolerance,
        time_reversal,
    )
    .map_err(to_py_err)?;
    let nq = ibz.kpoints.len();
    let mut flat_q = Vec::with_capacity(3 * nq);
    for q in &ibz.kpoints {
        flat_q.push(q.x);
        flat_q.push(q.y);
        flat_q.push(q.z);
    }
    let total_points = ibz.grid[0] * ibz.grid[1] * ibz.grid[2];
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("mesh", ibz.grid)?;
    dict.set_item("shift", ibz.shift)?;
    dict.set_item("qpoints", crate::helpers::vec_to_array2(py, flat_q, nq, 3)?)?;
    dict.set_item(
        "weights",
        crate::helpers::vec_to_array1(py, ibz.weights.iter().map(|&w| w as f64).collect()),
    )?;
    dict.set_item("full_to_ibz", ibz.full_to_ibz)?;
    dict.set_item("total_points", total_points)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, forces, tolerance=1e-4))]
fn symmetrize_forces<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    forces: &Bound<'_, PyAny>,
    tolerance: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let core = atoms.to_core_cloned()?;
    let n = core.size();
    let flat = crate::helpers::as_flat_doubles(forces, n, 3, "forces")?;
    let ds = fastatoms_core::symmetry::find_symmetry(&core, tolerance).map_err(to_py_err)?;
    let sym = fastatoms_core::optimize::filter::symmetrize_forces(&core, &ds, &flat)
        .map_err(to_py_err)?;
    crate::helpers::vec_to_array2(py, sym, n, 3)
}

#[pyfunction]
#[pyo3(signature = (atoms, stress, tolerance=1e-4))]
fn symmetrize_stress<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    stress: &Bound<'_, PyAny>,
    tolerance: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let core = atoms.to_core_cloned()?;
    let v = crate::helpers::as_doubles_vec(stress, "stress")?;
    if v.len() != 6 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "symmetrize_stress: expected 6 Voigt stress components",
        ));
    }
    let ds = fastatoms_core::symmetry::find_symmetry(&core, tolerance).map_err(to_py_err)?;
    let sym = fastatoms_core::optimize::filter::symmetrize_stress(
        &ds,
        [v[0], v[1], v[2], v[3], v[4], v[5]],
    );
    Ok(crate::helpers::vec_to_array1(py, sym.to_vec()))
}

#[pyfunction]
#[pyo3(signature = (atoms, symprec=1e-4, mag_tol=1e-3, collinear_spin_only=false))]
fn find_magnetic_symmetry<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    symprec: f64,
    mag_tol: f64,
    collinear_spin_only: bool,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let msg = fastatoms_core::symmetry::magnetic::find_magnetic_symmetry(
        &core,
        symprec,
        mag_tol,
        collinear_spin_only,
    )
    .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("magnetic_type", msg.magnetic_type.as_str())?;
    dict.set_item("bns_number", msg.bns_number.clone())?;
    dict.set_item("bns_label", msg.bns_label.clone())?;
    dict.set_item("og_symbol", msg.og_symbol.clone())?;
    dict.set_item("family_sg_number", msg.family_sg_number)?;
    dict.set_item("family_sg_symbol", msg.family_sg_symbol.clone())?;
    dict.set_item("unitary_sg_symbol", msg.unitary_sg_symbol.clone())?;
    dict.set_item("order", msg.order())?;
    dict.set_item("unitary_order", msg.unitary_order())?;
    dict.set_item("antiunitary_order", msg.antiunitary_order())?;
    dict.set_item("mpg", msg.point_group.symbol.clone())?;
    dict.set_item("has_time_reversal", msg.point_group.has_time_reversal)?;
    dict.set_item("has_inversion", msg.point_group.has_inversion)?;
    dict.set_item("has_pt", msg.point_group.has_pt)?;
    let anti_t: Vec<Bound<'py, PyArray1<f64>>> = msg
        .anti_translations
        .iter()
        .map(|&v| vec3_to_array(py, v))
        .collect();
    dict.set_item("anti_translations", anti_t)?;
    let mut wyckoff_list = Vec::with_capacity(msg.wyckoff.len());
    for w in &msg.wyckoff {
        let wd = pyo3::types::PyDict::new(py);
        wd.set_item("atoms", w.atoms.clone())?;
        wd.set_item("representative_index", w.representative_index)?;
        wd.set_item("representative_frac", vec3_to_array(py, w.representative_frac))?;
        wd.set_item("site_order", w.site_order)?;
        let basis: Vec<Bound<'py, PyArray1<f64>>> = w
            .allowed_moment_basis
            .iter()
            .map(|&v| vec3_to_array(py, v))
            .collect();
        wd.set_item("allowed_moment_basis", basis)?;
        wyckoff_list.push(wd);
    }
    dict.set_item("wyckoff", wyckoff_list)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, symprec=1e-4, mag_tol=1e-3, collinear_spin_only=false))]
fn neumann_tensor_constraints<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    symprec: f64,
    mag_tol: f64,
    collinear_spin_only: bool,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let msg = fastatoms_core::symmetry::magnetic::find_magnetic_symmetry(
        &core,
        symprec,
        mag_tol,
        collinear_spin_only,
    )
    .map_err(to_py_err)?;
    let rep = fastatoms_core::symmetry::magnetic::neumann_tensor_constraints(&msg);
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("magnetization_allowed", rep.magnetization_allowed)?;
    dict.set_item(
        "magnetization_basis",
        rep.magnetization_basis
            .iter()
            .map(|&v| vec3_to_array(py, v))
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("polarization_allowed", rep.polarization_allowed)?;
    dict.set_item(
        "polarization_basis",
        rep.polarization_basis
            .iter()
            .map(|&v| vec3_to_array(py, v))
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("ahe_allowed", rep.ahe_allowed)?;
    dict.set_item(
        "ahe_basis",
        rep.ahe_basis
            .iter()
            .map(|&v| vec3_to_array(py, v))
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("magnetoelectric_allowed", rep.magnetoelectric_allowed)?;
    dict.set_item(
        "magnetoelectric_independent_components",
        rep.magnetoelectric_independent_components,
    )?;
    dict.set_item("magnetoelectric_mask", rep.magnetoelectric_mask)?;
    dict.set_item(
        "symmetric_conductivity_independent_components",
        rep.symmetric_conductivity_independent_components,
    )?;
    dict.set_item(
        "symmetric_conductivity_mask",
        rep.symmetric_conductivity_mask,
    )?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, symprec=1e-4, mag_tol=1e-3))]
fn find_spin_space_group<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    symprec: f64,
    mag_tol: f64,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let ssg = fastatoms_core::symmetry::spin_group::find_spin_space_group(&core, symprec, mag_tol)
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("spin_order", ssg.spin_order.as_str())?;
    dict.set_item("magnetic_class", ssg.magnetic_class.as_str())?;
    dict.set_item("is_altermagnet", ssg.is_altermagnet())?;
    dict.set_item("altermagnet_wave", ssg.altermagnet_wave.clone())?;
    dict.set_item("spin_only_group", ssg.spin_only_group.clone())?;
    dict.set_item("net_moment", vec3_to_array(py, ssg.net_moment))?;
    dict.set_item("has_pt_symmetry", ssg.has_pt_symmetry)?;
    dict.set_item("has_t_tau_symmetry", ssg.has_t_tau_symmetry)?;
    dict.set_item("opposite_sublattice_ops", ssg.opposite_sublattice_ops)?;
    dict.set_item("order", ssg.order())?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, mesh, shift=[0.0, 0.0, 0.0], symprec=1e-4, mag_tol=1e-3, collinear_spin_only=false))]
fn generate_magnetic_ibz_mesh<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    mesh: [usize; 3],
    shift: [f64; 3],
    symprec: f64,
    mag_tol: f64,
    collinear_spin_only: bool,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let ibz = fastatoms_core::symmetry::ibz::generate_magnetic_ibz_mesh(
        &core,
        mesh,
        shift,
        symprec,
        mag_tol,
        collinear_spin_only,
    )
    .map_err(to_py_err)?;
    let nq = ibz.kpoints.len();
    let mut flat_q = Vec::with_capacity(3 * nq);
    for q in &ibz.kpoints {
        flat_q.push(q.x);
        flat_q.push(q.y);
        flat_q.push(q.z);
    }
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("mesh", ibz.grid)?;
    dict.set_item("shift", ibz.shift)?;
    dict.set_item("qpoints", crate::helpers::vec_to_array2(py, flat_q, nq, 3)?)?;
    dict.set_item(
        "weights",
        crate::helpers::vec_to_array1(py, ibz.weights.iter().map(|&w| w as f64).collect()),
    )?;
    dict.set_item("full_to_ibz", ibz.full_to_ibz)?;
    dict.set_item("total_points", ibz.grid[0] * ibz.grid[1] * ibz.grid[2])?;
    dict.set_item("time_reversal", ibz.time_reversal)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, magmoms, symprec=1e-4, mag_tol=1e-3))]
fn symmetrize_magmoms<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    magmoms: &Bound<'_, PyAny>,
    symprec: f64,
    mag_tol: f64,
) -> PyResult<Py<PyAny>> {
    let core = atoms.to_core_cloned()?;
    let n = core.size();
    let msg = fastatoms_core::symmetry::magnetic::find_magnetic_symmetry(&core, symprec, mag_tol, false)
        .map_err(to_py_err)?;
    if let Ok(flat3) = crate::helpers::as_flat_doubles(magmoms, n, 3, "magmoms") {
        let vecs: Vec<_> = flat3
            .chunks_exact(3)
            .map(|c| fastatoms_core::core::vec3::Vec3::new(c[0], c[1], c[2]))
            .collect();
        let sym = fastatoms_core::optimize::filter::symmetrize_magmoms(
            &msg,
            &fastatoms_core::core::atoms::MagneticMoments::NonCollinear(vecs),
        )
        .map_err(to_py_err)?;
        let out_vecs = sym.as_vectors(n);
        let mut flat = Vec::with_capacity(3 * n);
        for v in out_vecs {
            flat.push(v.x);
            flat.push(v.y);
            flat.push(v.z);
        }
        return Ok(crate::helpers::vec_to_array2(py, flat, n, 3)?.into_any().unbind());
    }
    let flat1 = crate::helpers::as_flat_doubles(magmoms, n, 1, "magmoms")?;
    let sym = fastatoms_core::optimize::filter::symmetrize_magmoms(
        &msg,
        &fastatoms_core::core::atoms::MagneticMoments::Collinear(flat1),
    )
    .map_err(to_py_err)?;
    match sym {
        fastatoms_core::core::atoms::MagneticMoments::Collinear(v) => {
            Ok(crate::helpers::vec_to_array1(py, v).into_any().unbind())
        }
        _ => Ok(py.None()),
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-3))]
fn find_layer_group<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    tolerance: f64,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let lg = fastatoms_core::symmetry::subperiodic::find_layer_group(&core, tolerance)
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("number", lg.number)?;
    dict.set_item("symbol", lg.symbol)?;
    dict.set_item("point_group", lg.point_group)?;
    dict.set_item("crystal_system", lg.crystal_system)?;
    dict.set_item("normal_axis", lg.normal_axis)?;
    dict.set_item("order", lg.operations.len())?;
    dict.set_item("has_horizontal_mirror", lg.has_horizontal_mirror)?;
    dict.set_item("has_inversion", lg.has_inversion)?;
    dict.set_item("is_centered", lg.is_centered)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-3))]
fn find_rod_group<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    tolerance: f64,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let rg = fastatoms_core::symmetry::subperiodic::find_rod_group(&core, tolerance)
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("number", rg.number)?;
    dict.set_item("symbol", rg.symbol)?;
    dict.set_item("point_group", rg.point_group)?;
    dict.set_item("crystal_system", rg.crystal_system)?;
    dict.set_item("periodic_axis", rg.periodic_axis)?;
    dict.set_item("order", rg.operations.len())?;
    dict.set_item("has_screw", rg.has_screw)?;
    dict.set_item("has_glide", rg.has_glide)?;
    Ok(dict.unbind())
}

#[pyfunction]
fn ita_space_group_info<'py>(py: Python<'py>, number: i32) -> PyResult<Py<pyo3::types::PyDict>> {
    let info = fastatoms_core::symmetry::ita_table::ita_space_group_info(number)
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("number", info.number)?;
    dict.set_item("symbol", info.symbol)?;
    dict.set_item("hall_symbol", info.hall_symbol)?;
    dict.set_item(
        "crystal_system",
        fastatoms_core::symmetry::pointgroup::crystal_system_name(info.crystal_system),
    )?;
    dict.set_item("centring", format!("{:?}", info.centring))?;
    dict.set_item("point_group", info.point_group)?;
    dict.set_item("centrosymmetric", info.centrosymmetric)?;
    dict.set_item("general_multiplicity", info.general_multiplicity)?;
    dict.set_item("general_wyckoff_letter", info.general_wyckoff_letter.to_string())?;
    Ok(dict.unbind())
}

pub fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "symmetry")?;
    sub.add_class::<PyCrystalSystem>()?;
    sub.add_class::<PyRotationType>()?;
    sub.add_class::<PyCentring>()?;
    sub.add_class::<PyPointGroup>()?;
    sub.add_class::<PyCellAnalysis>()?;
    sub.add_class::<PyWyckoffPosition>()?;
    sub.add_class::<PySpaceGroup>()?;

    sub.add_function(wrap_pyfunction!(analyse, &sub)?)?;
    sub.add("analyze", sub.getattr("analyse")?)?;
    sub.add_function(wrap_pyfunction!(analyse_cell, &sub)?)?;
    sub.add("analyze_cell", sub.getattr("analyse_cell")?)?;
    sub.add_function(wrap_pyfunction!(niggli_reduce, &sub)?)?;
    sub.add_function(wrap_pyfunction!(primitive_cell, &sub)?)?;
    sub.add_function(wrap_pyfunction!(conventional_cell, &sub)?)?;
    sub.add_function(wrap_pyfunction!(point_group, &sub)?)?;
    sub.add_function(wrap_pyfunction!(identify_point_group, &sub)?)?;
    sub.add_function(wrap_pyfunction!(point_groups, &sub)?)?;
    sub.add("crystallographic_point_groups", sub.getattr("point_groups")?)?;
    sub.add_function(wrap_pyfunction!(classify_rotation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(space_group_table, &sub)?)?;
    sub.add_function(wrap_pyfunction!(space_group_number, &sub)?)?;
    sub.add_function(wrap_pyfunction!(space_group_symbol, &sub)?)?;
    sub.add_function(wrap_pyfunction!(molecular_point_group, &sub)?)?;
    sub.add_function(wrap_pyfunction!(symmetrize_molecule, &sub)?)?;
    sub.add_function(wrap_pyfunction!(generate_ibz_mesh, &sub)?)?;
    sub.add_function(wrap_pyfunction!(symmetrize_forces, &sub)?)?;
    sub.add_function(wrap_pyfunction!(symmetrize_stress, &sub)?)?;
    sub.add_function(wrap_pyfunction!(find_magnetic_symmetry, &sub)?)?;
    sub.add_function(wrap_pyfunction!(neumann_tensor_constraints, &sub)?)?;
    sub.add_function(wrap_pyfunction!(find_spin_space_group, &sub)?)?;
    sub.add_function(wrap_pyfunction!(generate_magnetic_ibz_mesh, &sub)?)?;
    sub.add_function(wrap_pyfunction!(symmetrize_magmoms, &sub)?)?;
    sub.add_function(wrap_pyfunction!(find_layer_group, &sub)?)?;
    sub.add_function(wrap_pyfunction!(find_rod_group, &sub)?)?;
    sub.add_function(wrap_pyfunction!(ita_space_group_info, &sub)?)?;

    // Re-export core symmetry search functions inside `fastatoms.symmetry`.
    for name in [
        "find_symmetry",
        "lattice_point_group",
        "site_symmetry",
        "SymmetryDataset",
        "SymmetryOperation",
    ] {
        if let Ok(obj) = parent.getattr(name) {
            sub.add(name, obj)?;
        }
    }

    parent.add_submodule(&sub)?;
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    modules.set_item("fastatoms._core.symmetry", &sub)?;
    Ok(())
}
