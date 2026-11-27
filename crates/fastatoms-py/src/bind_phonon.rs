use std::sync::{Arc, Mutex};

use numpy::{
    AllowTypeChange, Complex64, PyArray1, PyArray2, PyArrayLikeDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt};

use fastatoms_core::calculators::Calculator;
use fastatoms_core::core::vec3::Vec3;
use fastatoms_core::error::FastAtomsError;
use fastatoms_core::io::parameters::PhononParameters;
use fastatoms_core::phonon::{
    find_symmetry as core_find_symmetry, lattice_point_group as core_lattice_point_group,
    make_phonons as core_make_phonons, make_phonons_from_simulation, make_phonons_from_spec,
    make_supercell as core_make_supercell, make_supercell_diagonal,
    site_symmetry as core_site_symmetry, Displacement, ForceConstants, PhononModes, Phonons,
    SupercellMap, SymmetryDataset, SymmetryOperation,
};

use crate::bind_atoms::{coerce_calculator, PyAtoms};
use crate::bind_cell::{cell_from_object, PyCell};
use crate::bind_io::{PyPhononParameters, PySimulationParameters};
use crate::bind_optimize::merge_value_kwargs;
use crate::helpers::{
    as_doubles_vec, as_flat_doubles, extract_mat3, kwargs_to_value, mat3_to_array, py_to_value,
    take_stashed_py_err, to_py_err, vec3_to_array, vec_to_array1, vec_to_array2,
};

fn to_qpoint(value: &Bound<'_, PyAny>) -> PyResult<Vec3> {
    let entries = as_flat_doubles(value, 3, 1, "q must have three fractional components")?;
    Ok(Vec3::new(entries[0], entries[1], entries[2]))
}

#[pyclass(name = "SupercellMap", from_py_object)]
#[derive(Clone)]
pub struct PySupercellMap {
    pub inner: SupercellMap,
}

#[pymethods]
impl PySupercellMap {
    #[getter]
    fn atoms(&self) -> PyAtoms {
        PyAtoms::from_core(self.inner.atoms.clone())
    }
    #[getter]
    fn transformation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.transformation)
    }
    #[getter]
    fn unit_cell_size(&self) -> usize {
        self.inner.unit_cell_size
    }
    #[getter]
    fn cell_count(&self) -> usize {
        self.inner.cell_count
    }
    #[getter]
    fn unit_cell_index<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let v: Vec<i64> = self
            .inner
            .unit_cell_index
            .iter()
            .map(|&x| x as i64)
            .collect();
        vec_to_array1(py, v)
    }
    #[getter]
    fn lattice_points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let n = self.inner.lattice_point.len();
        let mut flat = Vec::with_capacity(3 * n);
        for p in &self.inner.lattice_point {
            flat.push(p[0] as i64);
            flat.push(p[1] as i64);
            flat.push(p[2] as i64);
        }
        vec_to_array2(py, flat, n, 3)
    }
    fn __len__(&self) -> usize {
        self.inner.size()
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, transformation))]
fn make_supercell(atoms: &PyAtoms, transformation: &Bound<'_, PyAny>) -> PyResult<PySupercellMap> {
    let core = atoms.to_core_cloned()?;
    if !transformation.is_instance_of::<PyBool>() && transformation.is_instance_of::<PyInt>() {
        let n: i32 = transformation.extract()?;
        let map = make_supercell_diagonal(&core, n, n, n).map_err(to_py_err)?;
        return Ok(PySupercellMap { inner: map });
    }
    if let Ok(arr) = transformation.extract::<PyArrayLikeDyn<'_, f64, AllowTypeChange>>() {
        let view = arr.as_array();
        if view.len() == 3 && view.ndim() == 1 {
            let vals: Vec<f64> = view.iter().copied().collect();
            let map = make_supercell_diagonal(&core, vals[0] as i32, vals[1] as i32, vals[2] as i32)
                .map_err(to_py_err)?;
            return Ok(PySupercellMap { inner: map });
        }
    }
    let mat = extract_mat3(transformation)?;
    let map = core_make_supercell(&core, &mat).map_err(to_py_err)?;
    Ok(PySupercellMap { inner: map })
}

#[pyclass(name = "SymmetryOperation", from_py_object)]
#[derive(Clone)]
pub struct PySymmetryOperation {
    pub inner: SymmetryOperation,
}

#[pymethods]
impl PySymmetryOperation {
    #[getter]
    fn rotation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.rotation)
    }
    #[getter]
    fn translation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_array(py, self.inner.translation)
    }
    #[getter]
    fn cartesian_rotation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.cartesian_rotation)
    }
    #[getter]
    fn atom_map<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let v: Vec<i64> = self.inner.atom_map.iter().map(|&x| x as i64).collect();
        vec_to_array1(py, v)
    }
    #[pyo3(signature = (tolerance=1e-8))]
    fn is_pure_translation(&self, tolerance: f64) -> bool {
        self.inner.is_pure_translation(tolerance)
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "SymmetryDataset", from_py_object)]
#[derive(Clone)]
pub struct PySymmetryDataset {
    pub inner: SymmetryDataset,
}

#[pymethods]
impl PySymmetryDataset {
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
    fn point_group<'py>(&self, py: Python<'py>) -> Vec<Bound<'py, PyArray2<f64>>> {
        self.inner
            .point_group
            .iter()
            .map(|m| mat3_to_array(py, m))
            .collect()
    }
    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance
    }
    #[getter]
    fn equivalent_atoms<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let v: Vec<i64> = self
            .inner
            .equivalent_atoms
            .iter()
            .map(|&x| x as i64)
            .collect();
        vec_to_array1(py, v)
    }
    #[getter]
    fn independent_atoms<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let v: Vec<i64> = self
            .inner
            .independent_atoms
            .iter()
            .map(|&x| x as i64)
            .collect();
        vec_to_array1(py, v)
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
        format!("SymmetryDataset({})", self.inner.summary())
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, tolerance=1e-5))]
fn find_symmetry(atoms: &PyAtoms, tolerance: f64) -> PyResult<PySymmetryDataset> {
    let core = atoms.to_core_cloned()?;
    let ds = core_find_symmetry(&core, tolerance).map_err(to_py_err)?;
    Ok(PySymmetryDataset { inner: ds })
}

#[pyfunction]
#[pyo3(signature = (cell, tolerance=1e-5))]
fn lattice_point_group<'py>(
    py: Python<'py>,
    cell: &Bound<'_, PyAny>,
    tolerance: f64,
) -> PyResult<Vec<Bound<'py, PyArray2<f64>>>> {
    let c = if let Ok(py_cell) = cell.extract::<PyRef<'_, PyCell>>() {
        py_cell.to_core()?
    } else {
        cell_from_object(cell)?
    };
    let ops = core_lattice_point_group(&c, tolerance).map_err(to_py_err)?;
    Ok(ops.iter().map(|m| mat3_to_array(py, m)).collect())
}

#[pyfunction]
fn site_symmetry(symmetry: &PySymmetryDataset, atom: usize) -> Vec<PySymmetryOperation> {
    core_site_symmetry(&symmetry.inner, atom)
        .into_iter()
        .map(|inner| PySymmetryOperation { inner })
        .collect()
}

#[pyclass(name = "ForceConstants", from_py_object)]
#[derive(Clone)]
pub struct PyForceConstants {
    pub inner: ForceConstants,
}

#[pymethods]
impl PyForceConstants {
    #[getter]
    fn rows(&self) -> usize {
        self.inner.rows()
    }
    #[getter]
    fn columns(&self) -> usize {
        self.inner.columns()
    }
    #[getter]
    fn array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_to_array2(
            py,
            self.inner.to_array(),
            3 * self.inner.rows(),
            3 * self.inner.columns(),
        )
    }
    fn block<'py>(&self, py: Python<'py>, i: usize, j: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if i >= self.inner.rows() || j >= self.inner.columns() {
            return Err(PyIndexError::new_err(format!(
                "force-constant block ({}, {}) out of bounds for {}x{} matrix",
                i,
                j,
                self.inner.rows(),
                self.inner.columns()
            )));
        }
        Ok(mat3_to_array(py, self.inner.block(i, j)))
    }
    fn acoustic_sum_violation(&self) -> f64 {
        self.inner.acoustic_sum_violation()
    }
    fn apply_acoustic_sum_rule(&mut self) {
        self.inner.apply_acoustic_sum_rule();
    }
    fn __repr__(&self) -> String {
        format!(
            "ForceConstants({}x{} atom blocks)",
            self.inner.rows(),
            self.inner.columns()
        )
    }
}

#[pyclass(name = "Displacement", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyDisplacement {
    pub inner: Displacement,
}

#[pymethods]
impl PyDisplacement {
    #[getter]
    fn atom(&self) -> usize {
        self.inner.atom
    }
    #[getter]
    fn vector<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_array(py, self.inner.vector)
    }
    fn __repr__(&self) -> String {
        format!(
            "Displacement(atom={}, vector=[{}, {}, {}])",
            self.inner.atom, self.inner.vector.x, self.inner.vector.y, self.inner.vector.z
        )
    }
}

#[pyclass(name = "PhononModes", from_py_object)]
#[derive(Clone)]
pub struct PyPhononModes {
    pub inner: PhononModes,
}

#[pymethods]
impl PyPhononModes {
    #[getter]
    fn frequencies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_to_array1(py, self.inner.frequencies.clone())
    }
    #[getter]
    fn squared_frequencies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_to_array1(py, self.inner.squared_frequencies.clone())
    }
    #[getter]
    fn eigenvectors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
        let n = self.inner.eigenvectors.size();
        vec_to_array2(py, self.inner.eigenvectors.data().to_vec(), n, n)
    }
    #[getter]
    fn wavenumbers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let v: Vec<f64> = self
            .inner
            .frequencies
            .iter()
            .map(|&f| f * Phonons::K_THZ_TO_WAVENUMBER)
            .collect();
        vec_to_array1(py, v)
    }
    #[getter]
    fn energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let v: Vec<f64> = self
            .inner
            .frequencies
            .iter()
            .map(|&f| f * Phonons::K_THZ_TO_MILLI_ELECTRON_VOLT)
            .collect();
        vec_to_array1(py, v)
    }
    fn __repr__(&self) -> String {
        format!("PhononModes({} modes)", self.inner.frequencies.len())
    }
}

#[pyclass(name = "Phonons", from_py_object)]
#[derive(Clone)]
pub struct PyPhonons {
    pub inner: Arc<Mutex<Phonons>>,
}

impl PyPhonons {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, Phonons>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("phonons mutex poisoned"))
    }
}

#[pymethods]
impl PyPhonons {
    #[classattr]
    const THZ_TO_WAVENUMBER: f64 = Phonons::K_THZ_TO_WAVENUMBER;
    #[classattr]
    const THZ_TO_MEV: f64 = Phonons::K_THZ_TO_MILLI_ELECTRON_VOLT;

    #[new]
    #[pyo3(signature = (atoms, **kwargs))]
    fn new(atoms: &PyAtoms, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let core = atoms.to_core_cloned()?;
        let params = kwargs_to_value(kwargs)?;
        let ph = Phonons::new(core, params).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(ph)),
        })
    }

    #[getter]
    fn unit_cell(&self) -> PyResult<PyAtoms> {
        Ok(PyAtoms::from_core(self.lock()?.unit_cell().clone()))
    }
    #[getter]
    fn supercell(&self) -> PyResult<PySupercellMap> {
        Ok(PySupercellMap {
            inner: self.lock()?.supercell().clone(),
        })
    }
    #[getter]
    fn symmetry(&self) -> PyResult<PySymmetryDataset> {
        Ok(PySymmetryDataset {
            inner: self.lock()?.symmetry().clone(),
        })
    }
    #[getter]
    fn supercell_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.lock()?.supercell_matrix().map_err(to_py_err)?;
        Ok(mat3_to_array(py, &m))
    }
    #[getter]
    fn displacement_distance(&self) -> PyResult<f64> {
        self.lock()?.displacement_distance().map_err(to_py_err)
    }
    #[getter]
    fn symmetry_tolerance(&self) -> PyResult<f64> {
        self.lock()?.symmetry_tolerance().map_err(to_py_err)
    }
    #[getter]
    fn use_symmetry(&self) -> PyResult<bool> {
        Ok(self.lock()?.use_symmetry())
    }
    #[getter(uses_symmetry)]
    fn uses_symmetry(&self) -> PyResult<bool> {
        Ok(self.lock()?.use_symmetry())
    }
    #[getter]
    fn central_differences(&self) -> PyResult<bool> {
        Ok(self.lock()?.central_differences())
    }
    #[getter]
    fn acoustic_sum_rule(&self) -> PyResult<bool> {
        Ok(self.lock()?.acoustic_sum_rule())
    }
    #[getter]
    fn displacements(&self) -> PyResult<Vec<PyDisplacement>> {
        Ok(self
            .lock()?
            .displacements()
            .iter()
            .copied()
            .map(|inner| PyDisplacement { inner })
            .collect())
    }
    fn displaced_supercells(&self) -> PyResult<Vec<PyAtoms>> {
        Ok(self
            .lock()?
            .displaced_supercells()
            .into_iter()
            .map(PyAtoms::from_core)
            .collect())
    }
    #[getter]
    fn calculation_count(&self) -> PyResult<usize> {
        Ok(self.lock()?.calculation_count())
    }
    #[getter]
    fn calculation_count_without_symmetry(&self) -> PyResult<usize> {
        Ok(self.lock()?.calculation_count_without_symmetry())
    }
    #[getter]
    fn has_force_constants(&self) -> PyResult<bool> {
        Ok(self.lock()?.has_force_constants())
    }
    #[getter]
    fn force_constants(&self) -> PyResult<PyForceConstants> {
        let fc = self.lock()?.force_constants().map_err(to_py_err)?.clone();
        Ok(PyForceConstants { inner: fc })
    }
    #[getter]
    fn residual_force(&self) -> PyResult<f64> {
        Ok(self.lock()?.residual_force())
    }

    #[pyo3(signature = (calculator=None))]
    fn run(&self, py: Python<'_>, calculator: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let calc: Option<Arc<Mutex<dyn Calculator>>> = match calculator {
            Some(obj) if !obj.is_none() => coerce_calculator(py, obj)?,
            _ => None,
        };
        let ph_arc = Arc::clone(&self.inner);
        let res = py.detach(|| {
            let mut guard = ph_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("phonons mutex poisoned"))?;
            guard.run(calc)
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        res.map_err(to_py_err)
    }

    #[pyo3(signature = (forces, equilibrium_forces=None))]
    fn set_forces(
        &self,
        forces: &Bound<'_, PyAny>,
        equilibrium_forces: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let natoms = self.lock()?.supercell().size();
        let mut converted: Vec<Vec<f64>> = Vec::new();
        for item in forces.try_iter()? {
            let item = item?;
            converted.push(as_flat_doubles(&item, natoms, 3, "forces")?);
        }
        let eq = match equilibrium_forces.filter(|o| !o.is_none()) {
            Some(e) => as_flat_doubles(e, natoms, 3, "equilibrium_forces")?,
            None => Vec::new(),
        };
        self.lock()?
            .set_forces(&converted, &eq)
            .map_err(to_py_err)
    }

    fn dynamical_matrix<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<Complex64>>> {
        let qpt = to_qpoint(q)?;
        let mat = self.lock()?.dynamical_matrix(&qpt).map_err(to_py_err)?;
        let n = mat.size();
        vec_to_array2(py, mat.data().to_vec(), n, n)
    }

    fn modes(&self, q: &Bound<'_, PyAny>) -> PyResult<PyPhononModes> {
        let qpt = to_qpoint(q)?;
        let m = self.lock()?.modes(&qpt).map_err(to_py_err)?;
        Ok(PyPhononModes { inner: m })
    }

    fn frequencies<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let qpt = to_qpoint(q)?;
        let f = self.lock()?.frequencies(&qpt).map_err(to_py_err)?;
        Ok(vec_to_array1(py, f))
    }

    fn band_structure<'py>(
        &self,
        py: Python<'py>,
        qpoints: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut points: Vec<Vec3> = Vec::new();
        if let Ok(untyped) = qpoints.cast::<PyUntypedArray>() {
            if untyped.ndim() == 2 && untyped.shape()[1] == 3 {
                let rows = untyped.shape()[0];
                let flat = as_flat_doubles(qpoints, rows, 3, "qpoints")?;
                for r in 0..rows {
                    points.push(Vec3::new(flat[3 * r], flat[3 * r + 1], flat[3 * r + 2]));
                }
            } else {
                return Err(PyValueError::new_err("qpoints array must have shape (N, 3)"));
            }
        } else {
            for item in qpoints.try_iter()? {
                points.push(to_qpoint(&item?)?);
            }
        }
        let bands = self.lock()?.band_structure(&points).map_err(to_py_err)?;
        let nq = bands.len();
        let nmodes = bands.first().map(|b| b.len()).unwrap_or(0);
        let mut flat = Vec::with_capacity(nq * nmodes);
        for row in bands {
            flat.extend_from_slice(&row);
        }
        vec_to_array2(py, flat, nq, nmodes)
    }

    #[pyo3(signature = (nx, ny=None, nz=None))]
    fn mesh_frequencies<'py>(
        &self,
        py: Python<'py>,
        nx: &Bound<'_, PyAny>,
        ny: Option<i32>,
        nz: Option<i32>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (n1, n2, n3) = match (ny, nz) {
            (Some(y), Some(z)) => {
                let x: i32 = nx.extract()?;
                (x, y, z)
            }
            (Some(_), None) | (None, Some(_)) => {
                return Err(PyValueError::new_err(
                    "mesh_frequencies expects 1 sequence/int or 3 integer counts (nx, ny, nz)",
                ));
            }
            (None, None) => {
                if !nx.is_instance_of::<PyBool>() && nx.is_instance_of::<PyInt>() {
                    let n: i32 = nx.extract()?;
                    (n, n, n)
                } else {
                    let v = as_doubles_vec(nx, "mesh")?;
                    if v.len() != 3 {
                        return Err(PyValueError::new_err(
                            "mesh must be one integer or three integers",
                        ));
                    }
                    (v[0] as i32, v[1] as i32, v[2] as i32)
                }
            }
        };
        let flat = self
            .lock()?
            .mesh_frequencies(n1, n2, n3)
            .map_err(to_py_err)?;
        Ok(vec_to_array1(py, flat))
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(self.lock()?.to_string_repr())
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, source=None, **kwargs))]
fn make_phonons(
    atoms: &PyAtoms,
    source: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyPhonons> {
    let unit_cell = atoms.to_core_cloned()?;
    let settings = kwargs_to_value(kwargs)?;
    if let Some(src) = source.filter(|o| !o.is_none()) {
        if let Ok(ph_spec) = src.extract::<PyRef<'_, PyPhononParameters>>() {
            let mut spec: PhononParameters = ph_spec.inner.clone();
            spec.parameters = merge_value_kwargs(spec.parameters, kwargs)?;
            let ph = make_phonons_from_spec(&unit_cell, &spec).map_err(to_py_err)?;
            return Ok(PyPhonons {
                inner: Arc::new(Mutex::new(ph)),
            });
        }
        if let Ok(sim_spec) = src.extract::<PyRef<'_, PySimulationParameters>>() {
            let ph = make_phonons_from_simulation(&unit_cell, &sim_spec.inner).map_err(to_py_err)?;
            return Ok(PyPhonons {
                inner: Arc::new(Mutex::new(ph)),
            });
        }
        let base = py_to_value(src)?;
        let merged = merge_value_kwargs(base, kwargs)?;
        let ph = core_make_phonons(&unit_cell, merged).map_err(to_py_err)?;
        return Ok(PyPhonons {
            inner: Arc::new(Mutex::new(ph)),
        });
    }
    let ph = core_make_phonons(&unit_cell, settings).map_err(to_py_err)?;
    Ok(PyPhonons {
        inner: Arc::new(Mutex::new(ph)),
    })
}

pub fn run_deck_make_phonons(
    default_atoms: &fastatoms_core::core::atoms::Atoms,
    spec_orig: &PhononParameters,
    atoms: Option<&PyAtoms>,
    overrides: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyPhonons> {
    let mut spec = spec_orig.clone();
    spec.parameters = merge_value_kwargs(spec.parameters, overrides)?;
    let unit_cell = match atoms {
        Some(a) => a.to_core_cloned()?,
        None => default_atoms.clone(),
    };
    let ph = make_phonons_from_spec(&unit_cell, &spec).map_err(to_py_err)?;
    Ok(PyPhonons {
        inner: Arc::new(Mutex::new(ph)),
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySupercellMap>()?;
    m.add_function(wrap_pyfunction!(make_supercell, m)?)?;

    m.add_class::<PySymmetryOperation>()?;
    m.add_class::<PySymmetryDataset>()?;
    m.add_function(wrap_pyfunction!(find_symmetry, m)?)?;
    m.add_function(wrap_pyfunction!(lattice_point_group, m)?)?;
    m.add_function(wrap_pyfunction!(site_symmetry, m)?)?;

    m.add_class::<PyForceConstants>()?;
    m.add_class::<PyDisplacement>()?;
    m.add_class::<PyPhononModes>()?;
    m.add_class::<PyPhonons>()?;
    m.add_function(wrap_pyfunction!(make_phonons, m)?)?;
    Ok(())
}
