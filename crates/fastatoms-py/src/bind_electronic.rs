use std::collections::BTreeMap;

use numpy::{PyArray1, PyArray2, PyArray3, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use fastatoms_core::core::cell::Cell;
use fastatoms_core::core::vec3::{Mat3, Vec3};
use fastatoms_core::electronic::{
    bandpath as core_bandpath, bandpath_from_points as core_bandpath_from_points,
    bravais_name, default_path as core_default_path,
    density_of_states as core_density_of_states,
    density_of_states_tetrahedron as core_density_of_states_tetrahedron,
    identify_bravais as core_identify_bravais, monkhorst_pack as core_monkhorst_pack,
    smearing_delta as core_smearing_delta, smearing_from_string,
    smearing_occupation as core_smearing_occupation, special_points as core_special_points,
    tabulated_lattices as core_tabulated_lattices, BandGap, BandPath, BandStructure,
    BravaisLattice, DOSOptions, DensityOfStates, Smearing,
};

use crate::bind_atoms::PyAtoms;
use crate::bind_cell::cell_from_object;
use crate::helpers::{
    as_doubles_vec, as_flat_doubles, as_flat_ints, extract_mat3, make_view_1d, make_view_2d,
    make_view_3d, to_py_err, vec3_to_array, vec_to_array1, vec_to_array2,
};

fn coerce_cell(source: &Bound<'_, PyAny>) -> PyResult<Cell> {
    if let Ok(atoms_ref) = source.extract::<PyRef<'_, PyAtoms>>() {
        return atoms_ref.with_atoms(|a| *a.cell());
    }
    cell_from_object(source)
}

fn extract_vec3_list(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<Vec3>> {
    if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() == 2 && untyped.shape()[1] == 3 {
            let rows = untyped.shape()[0];
            let flat = as_flat_doubles(obj, rows, 3, what)?;
            return Ok((0..rows)
                .map(|r| Vec3::new(flat[3 * r], flat[3 * r + 1], flat[3 * r + 2]))
                .collect());
        }
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let v = as_flat_doubles(&item?, 3, 1, what)?;
        out.push(Vec3::new(v[0], v[1], v[2]));
    }
    Ok(out)
}

#[pyclass(name = "BandGap", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyBandGap {
    pub inner: BandGap,
}

#[pymethods]
impl PyBandGap {
    #[getter]
    fn gap(&self) -> f64 {
        self.inner.gap
    }
    #[getter]
    fn direct_gap(&self) -> f64 {
        self.inner.direct_gap
    }
    #[getter]
    fn metallic(&self) -> bool {
        self.inner.metallic
    }
    #[getter]
    fn direct(&self) -> bool {
        self.inner.direct
    }
    #[getter]
    fn valence_maximum(&self) -> f64 {
        self.inner.valence_maximum
    }
    #[getter]
    fn conduction_minimum(&self) -> f64 {
        self.inner.conduction_minimum
    }
    #[getter]
    fn valence_kpoint(&self) -> usize {
        self.inner.valence_kpoint
    }
    #[getter]
    fn conduction_kpoint(&self) -> usize {
        self.inner.conduction_kpoint
    }
    #[getter]
    fn direct_kpoint(&self) -> usize {
        self.inner.direct_kpoint
    }
    #[getter]
    fn valence_band(&self) -> usize {
        self.inner.valence_band
    }
    #[getter]
    fn conduction_band(&self) -> usize {
        self.inner.conduction_band
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "BandStructure", from_py_object)]
#[derive(Clone)]
pub struct PyBandStructure {
    pub inner: BandStructure,
}

#[pymethods]
impl PyBandStructure {
    #[new]
    #[pyo3(signature = (kpoints, energies, bands, spins=1, fermi_level=0.0, weights=None))]
    fn new(
        kpoints: &Bound<'_, PyAny>,
        energies: &Bound<'_, PyAny>,
        bands: usize,
        spins: usize,
        fermi_level: f64,
        weights: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let kp = extract_vec3_list(kpoints, "kpoints")?;
        let en = as_doubles_vec(energies, "energies")?;
        let wt = match weights.filter(|o| !o.is_none()) {
            Some(w) => as_doubles_vec(w, "weights")?,
            None => Vec::new(),
        };
        let bs = BandStructure::new(kp, en, bands, spins, fermi_level, wt).map_err(to_py_err)?;
        Ok(Self { inner: bs })
    }

    #[staticmethod]
    fn from_calculator(py: Python<'_>, atoms: &PyAtoms) -> PyResult<Self> {
        let mut working = atoms.to_core_cloned()?;
        let res = py.detach(|| BandStructure::from_calculator(&mut working));
        atoms.write_back(working)?;
        Ok(Self {
            inner: res.map_err(to_py_err)?,
        })
    }

    #[getter]
    fn nkpoints(&self) -> usize {
        self.inner.nkpoints()
    }
    #[getter]
    fn nbands(&self) -> usize {
        self.inner.nbands()
    }
    #[getter]
    fn nspins(&self) -> usize {
        self.inner.nspins()
    }
    #[getter]
    fn kpoints<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray2<f64>> {
        let borrow = slf.borrow();
        let kp = borrow.inner.kpoints();
        let ptr = kp.as_ptr() as *const f64;
        let rows = kp.len();
        drop(borrow);
        unsafe { make_view_2d(ptr, rows, 3, slf.into_any(), false) }
    }
    #[getter]
    fn energies<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray3<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.energies().as_ptr();
        let d0 = borrow.inner.nspins();
        let d1 = borrow.inner.nkpoints();
        let d2 = borrow.inner.nbands();
        drop(borrow);
        unsafe { make_view_3d(ptr, d0, d1, d2, slf.into_any(), false) }
    }
    #[getter]
    fn weights<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let w = borrow.inner.weights();
        let ptr = w.as_ptr();
        let len = w.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn fermi_level(&self) -> f64 {
        self.inner.fermi_level()
    }
    #[setter]
    fn set_fermi_level(&mut self, value: f64) {
        self.inner.set_fermi_level(value);
    }

    fn energy(&self, spin: usize, kpoint: usize, band: usize) -> PyResult<f64> {
        self.inner.energy(spin, kpoint, band).map_err(to_py_err)
    }

    fn band<'py>(
        &self,
        py: Python<'py>,
        spin: usize,
        index: usize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values = self.inner.band(spin, index).map_err(to_py_err)?;
        Ok(vec_to_array1(py, values))
    }

    fn minimum(&self) -> PyResult<f64> {
        self.inner.minimum().map_err(to_py_err)
    }
    fn maximum(&self) -> PyResult<f64> {
        self.inner.maximum().map_err(to_py_err)
    }
    #[pyo3(signature = (tolerance=1e-6))]
    fn is_metal(&self, tolerance: f64) -> bool {
        self.inner.is_metal(tolerance)
    }
    fn band_gap(&self) -> PyResult<PyBandGap> {
        Ok(PyBandGap {
            inner: self.inner.band_gap().map_err(to_py_err)?,
        })
    }
    fn shifted(&self) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.shifted().map_err(to_py_err)?,
        })
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "Smearing", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PySmearing {
    #[pyo3(name = "gaussian")]
    Gaussian = 0,
    #[pyo3(name = "methfessel_paxton")]
    MethfesselPaxton = 1,
    #[pyo3(name = "fermi_dirac")]
    FermiDirac = 2,
}

impl From<PySmearing> for Smearing {
    fn from(s: PySmearing) -> Self {
        match s {
            PySmearing::Gaussian => Smearing::Gaussian,
            PySmearing::MethfesselPaxton => Smearing::MethfesselPaxton,
            PySmearing::FermiDirac => Smearing::FermiDirac,
        }
    }
}

fn parse_smearing(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Smearing> {
    let Some(val) = obj.filter(|o| !o.is_none()) else {
        return Ok(Smearing::Gaussian);
    };
    if let Ok(s) = val.extract::<PySmearing>() {
        return Ok(s.into());
    }
    if let Ok(name) = val.extract::<String>() {
        return smearing_from_string(&name).map_err(to_py_err);
    }
    Err(PyTypeError::new_err(
        "smearing must be a Smearing value or string ('gaussian', 'methfessel-paxton', 'fermi-dirac')",
    ))
}

#[pyclass(name = "DensityOfStates", from_py_object)]
#[derive(Clone)]
pub struct PyDensityOfStates {
    pub inner: DensityOfStates,
}

#[pymethods]
impl PyDensityOfStates {
    #[getter]
    fn energy<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.energy.as_ptr();
        let len = borrow.inner.energy.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn dos<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.dos.as_ptr();
        let len = borrow.inner.dos.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn integrated<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.integrated.as_ptr();
        let len = borrow.inner.integrated.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn spin_dos<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray2<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.spin_dos.as_ptr();
        let (rows, cols) = if borrow.inner.spin_dos.is_empty() {
            (0, 0)
        } else {
            (borrow.inner.spins, borrow.inner.size())
        };
        drop(borrow);
        unsafe { make_view_2d(ptr, rows, cols, slf.into_any(), false) }
    }
    #[getter]
    fn fermi_level(&self) -> f64 {
        self.inner.fermi_level
    }
    #[getter]
    fn spins(&self) -> usize {
        self.inner.spins
    }
    #[getter]
    fn method(&self) -> &str {
        &self.inner.method
    }
    fn at_fermi(&self) -> f64 {
        self.inner.at_fermi()
    }
    fn __len__(&self) -> usize {
        self.inner.size()
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyfunction]
#[pyo3(signature = (x, smearing=None, order=1))]
fn smearing_delta(x: f64, smearing: Option<&Bound<'_, PyAny>>, order: i32) -> PyResult<f64> {
    let kind = parse_smearing(smearing)?;
    core_smearing_delta(x, kind, order).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (x, smearing=None, order=1))]
fn smearing_occupation(x: f64, smearing: Option<&Bound<'_, PyAny>>, order: i32) -> PyResult<f64> {
    let kind = parse_smearing(smearing)?;
    core_smearing_occupation(x, kind, order).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (n1, n2, n3, gamma_centred=true))]
fn monkhorst_pack<'py>(
    py: Python<'py>,
    n1: i32,
    n2: i32,
    n3: i32,
    gamma_centred: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let pts = core_monkhorst_pack(n1, n2, n3, gamma_centred).map_err(to_py_err)?;
    let n = pts.len();
    let mut flat = Vec::with_capacity(3 * n);
    for v in pts {
        flat.push(v.x);
        flat.push(v.y);
        flat.push(v.z);
    }
    vec_to_array2(py, flat, n, 3)
}

#[pyfunction]
#[pyo3(signature = (bands, emin=0.0, emax=0.0, points=600, width=0.1, smearing=None, order=1, spin_degeneracy=0))]
#[allow(clippy::too_many_arguments)]
fn density_of_states(
    bands: &PyBandStructure,
    emin: f64,
    emax: f64,
    points: i32,
    width: f64,
    smearing: Option<&Bound<'_, PyAny>>,
    order: i32,
    spin_degeneracy: i32,
) -> PyResult<PyDensityOfStates> {
    let opts = DOSOptions {
        emin,
        emax,
        points,
        width,
        smearing: parse_smearing(smearing)?,
        order,
        spin_degeneracy,
    };
    let dos = core_density_of_states(&bands.inner, opts).map_err(to_py_err)?;
    Ok(PyDensityOfStates { inner: dos })
}

#[pyfunction]
#[pyo3(signature = (bands, grid, emin=0.0, emax=0.0, points=600, spin_degeneracy=0, reciprocal=None))]
#[allow(clippy::too_many_arguments)]
fn density_of_states_tetrahedron(
    bands: &PyBandStructure,
    grid: &Bound<'_, PyAny>,
    emin: f64,
    emax: f64,
    points: i32,
    spin_degeneracy: i32,
    reciprocal: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyDensityOfStates> {
    let g = as_flat_ints(grid, 3, "grid")?;
    let recip = match reciprocal.filter(|o| !o.is_none()) {
        None => Mat3::identity(),
        Some(obj) => {
            if let Ok(atoms_ref) = obj.extract::<PyRef<'_, PyAtoms>>() {
                atoms_ref.with_atoms(|a| a.cell().reciprocal())?
            } else {
                extract_mat3(obj)?
            }
        }
    };
    let opts = DOSOptions {
        emin,
        emax,
        points,
        width: 0.1,
        smearing: Smearing::Gaussian,
        order: 1,
        spin_degeneracy,
    };
    let dos =
        core_density_of_states_tetrahedron(&bands.inner, [g[0], g[1], g[2]], opts, recip)
            .map_err(to_py_err)?;
    Ok(PyDensityOfStates { inner: dos })
}

#[pyclass(name = "BravaisLattice", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyBravaisLattice {
    CUB = 0,
    FCC = 1,
    BCC = 2,
    TET = 3,
    BCT = 4,
    ORC = 5,
    ORCF = 6,
    ORCI = 7,
    ORCC = 8,
    HEX = 9,
    RHL = 10,
    MCL = 11,
    MCLC = 12,
    TRI = 13,
}

impl From<BravaisLattice> for PyBravaisLattice {
    fn from(b: BravaisLattice) -> Self {
        match b {
            BravaisLattice::CUB => Self::CUB,
            BravaisLattice::FCC => Self::FCC,
            BravaisLattice::BCC => Self::BCC,
            BravaisLattice::TET => Self::TET,
            BravaisLattice::BCT => Self::BCT,
            BravaisLattice::ORC => Self::ORC,
            BravaisLattice::ORCF => Self::ORCF,
            BravaisLattice::ORCI => Self::ORCI,
            BravaisLattice::ORCC => Self::ORCC,
            BravaisLattice::HEX => Self::HEX,
            BravaisLattice::RHL => Self::RHL,
            BravaisLattice::MCL => Self::MCL,
            BravaisLattice::MCLC => Self::MCLC,
            BravaisLattice::TRI => Self::TRI,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (cell, tolerance=1e-5))]
fn identify_bravais(cell: &Bound<'_, PyAny>, tolerance: f64) -> PyResult<PyBravaisLattice> {
    let c = coerce_cell(cell)?;
    let b = core_identify_bravais(&c, tolerance).map_err(to_py_err)?;
    Ok(b.into())
}

#[pyfunction]
fn tabulated_lattices() -> Vec<PyBravaisLattice> {
    core_tabulated_lattices()
        .into_iter()
        .map(Into::into)
        .collect()
}

#[pyfunction]
#[pyo3(signature = (cell, tolerance=1e-5))]
fn special_points<'py>(
    py: Python<'py>,
    cell: &Bound<'_, PyAny>,
    tolerance: f64,
) -> PyResult<BTreeMap<String, Bound<'py, PyArray1<f64>>>> {
    let c = coerce_cell(cell)?;
    let pts = core_special_points(&c, tolerance).map_err(to_py_err)?;
    let mut out = BTreeMap::new();
    for (k, v) in pts {
        out.insert(k, vec3_to_array(py, v));
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (cell, tolerance=1e-5))]
fn default_path(cell: &Bound<'_, PyAny>, tolerance: f64) -> PyResult<String> {
    let c = coerce_cell(cell)?;
    core_default_path(&c, tolerance).map_err(to_py_err)
}

#[pyclass(name = "BandPath", from_py_object)]
#[derive(Clone)]
pub struct PyBandPath {
    pub inner: BandPath,
}

#[pymethods]
impl PyBandPath {
    #[getter]
    fn kpoints<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray2<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.kpoints.as_ptr() as *const f64;
        let rows = borrow.inner.kpoints.len();
        drop(borrow);
        unsafe { make_view_2d(ptr, rows, 3, slf.into_any(), false) }
    }
    #[getter]
    fn distances<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.distances.as_ptr();
        let len = borrow.inner.distances.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn labels(&self) -> Vec<String> {
        self.inner.labels.clone()
    }
    #[getter]
    fn special_distances<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.special_distances.as_ptr();
        let len = borrow.inner.special_distances.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn special_labels(&self) -> Vec<String> {
        self.inner.special_labels.clone()
    }
    #[getter]
    fn path(&self) -> &str {
        &self.inner.path
    }
    #[getter]
    fn lattice(&self) -> PyBravaisLattice {
        self.inner.lattice.into()
    }
    #[getter]
    fn lattice_name(&self) -> &'static str {
        bravais_name(self.inner.lattice)
    }
    fn __len__(&self) -> usize {
        self.inner.size()
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyfunction]
#[pyo3(signature = (cell, path="", points=100, tolerance=1e-5))]
fn bandpath(
    cell: &Bound<'_, PyAny>,
    path: &str,
    points: i32,
    tolerance: f64,
) -> PyResult<PyBandPath> {
    let c = coerce_cell(cell)?;
    let bp = core_bandpath(&c, path, points, tolerance).map_err(to_py_err)?;
    Ok(PyBandPath { inner: bp })
}

#[pyfunction]
#[pyo3(signature = (cell, corners, labels=None, points=100))]
fn bandpath_from_points(
    cell: &Bound<'_, PyAny>,
    corners: &Bound<'_, PyAny>,
    labels: Option<Vec<String>>,
    points: i32,
) -> PyResult<PyBandPath> {
    let c = coerce_cell(cell)?;
    let pts = extract_vec3_list(corners, "corners")?;
    let lbls = labels.unwrap_or_default();
    let bp = core_bandpath_from_points(&c, &pts, &lbls, points).map_err(to_py_err)?;
    Ok(PyBandPath { inner: bp })
}

#[pyfunction]
#[pyo3(signature = (energies_ev, tdf_s_m, chemical_potentials_ev, temperature_k, kappa_lattice_w_m_k=None))]
fn compute_electronic_transport<'py>(
    py: Python<'py>,
    energies_ev: Vec<f64>,
    tdf_s_m: Vec<f64>,
    chemical_potentials_ev: Vec<f64>,
    temperature_k: f64,
    kappa_lattice_w_m_k: Option<f64>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let res = fastatoms_core::electronic::transport::compute_electronic_transport(
        &energies_ev,
        &tdf_s_m,
        &chemical_potentials_ev,
        temperature_k,
        kappa_lattice_w_m_k,
    )
    .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("temperature_k", res.temperature_k)?;
    dict.set_item("chemical_potentials_ev", vec_to_array1(py, res.chemical_potentials_ev))?;
    dict.set_item("conductivity_s_m", vec_to_array1(py, res.conductivity_s_m))?;
    dict.set_item("seebeck_v_k", vec_to_array1(py, res.seebeck_v_k))?;
    dict.set_item("kappa_e_w_m_k", vec_to_array1(py, res.kappa_e_w_m_k))?;
    dict.set_item("power_factor_w_m_k2", vec_to_array1(py, res.power_factor_w_m_k2))?;
    if let Some(zt) = res.zt {
        dict.set_item("zt", vec_to_array1(py, zt))?;
    } else {
        dict.set_item("zt", py.None())?;
    }
    Ok(dict.unbind())
}

pub fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "electronic")?;

    sub.add_class::<PyBandGap>()?;
    sub.add_class::<PyBandStructure>()?;

    sub.add_class::<PySmearing>()?;
    sub.add_class::<PyDensityOfStates>()?;
    sub.add_function(wrap_pyfunction!(smearing_delta, &sub)?)?;
    sub.add_function(wrap_pyfunction!(smearing_occupation, &sub)?)?;
    sub.add_function(wrap_pyfunction!(monkhorst_pack, &sub)?)?;
    sub.add_function(wrap_pyfunction!(density_of_states, &sub)?)?;
    sub.add("dos", sub.getattr("density_of_states")?)?;
    sub.add_function(wrap_pyfunction!(density_of_states_tetrahedron, &sub)?)?;
    sub.add("dos_tetrahedron", sub.getattr("density_of_states_tetrahedron")?)?;

    sub.add_class::<PyBravaisLattice>()?;
    sub.add_class::<PyBandPath>()?;
    sub.add_function(wrap_pyfunction!(identify_bravais, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tabulated_lattices, &sub)?)?;
    sub.add_function(wrap_pyfunction!(special_points, &sub)?)?;
    sub.add_function(wrap_pyfunction!(default_path, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bandpath, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bandpath_from_points, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compute_electronic_transport, &sub)?)?;

    parent.add_submodule(&sub)?;
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    modules.set_item("fastatoms._core.electronic", &sub)?;
    let _ = PyValueError::new_err("");
    Ok(())
}
