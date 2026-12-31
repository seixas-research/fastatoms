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
