use std::sync::{Arc, Mutex};

use numpy::{
    AllowTypeChange, Complex64, PyArray1, PyArray2, PyArrayLikeDyn, PyArrayMethods, PyUntypedArray,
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
    amplitude_sweep as core_amplitude_sweep, build_fc3_from_calculator, compute_cumulative_kappa,
    compute_dos, compute_dos_tetrahedron, compute_group_velocities, compute_kappa_rta,
    compute_kappa_wigner, compute_mode_gruneisen, compute_rta_from_rates,
    compute_thermal_properties, compute_velocity_matrix, compute_wigner_from_rates,
    enforce_rotational_invariance as core_enforce_rotational,
    find_symmetry as core_find_symmetry, fit_eos,
    lattice_point_group as core_lattice_point_group, make_phonons as core_make_phonons,
    make_phonons_from_simulation, make_phonons_from_spec, make_supercell as core_make_supercell,
    make_supercell_diagonal, modulate_mode as core_modulate_mode,
    site_symmetry as core_site_symmetry, write_force_constants, write_force_constants_binary,
    CumulativeAxis, Displacement, EosModel, ForceConstants, ModulationMode, PhononDosOptions,
    PhononMesh, PhononModes, PhononSmearing, Phonons, RelativeVectors, RotationalMethod,
    ScatteringConfig, SparseFC3, SupercellMap, SymmetryDataset, SymmetryOperation,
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
    #[pyo3(signature = (positions, method="cls", max_iters=200, tolerance=1e-10))]
    fn enforce_rotational_invariance<'py>(
        &mut self,
        py: Python<'py>,
        positions: &Bound<'_, PyAny>,
        method: &str,
        max_iters: usize,
        tolerance: f64,
    ) -> PyResult<Py<PyDict>> {
        let flat = as_doubles_vec(positions, "positions")?;
        let rel = RelativeVectors::from_positions(self.inner.rows(), self.inner.columns(), &flat)
            .map_err(to_py_err)?;
        let kind = match method.to_ascii_lowercase().as_str() {
            "iterative" => RotationalMethod::Iterative {
                max_iters,
                tolerance,
            },
            _ => RotationalMethod::ConstrainedLeastSquares {
                max_iters,
                tolerance,
            },
        };
        let rep = core_enforce_rotational(&mut self.inner, &rel, kind).map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("initial_translational", rep.initial_translational)?;
        dict.set_item("initial_rotational", rep.initial_rotational)?;
        dict.set_item("initial_huang", rep.initial_huang)?;
        dict.set_item("final_translational", rep.final_translational)?;
        dict.set_item("final_rotational", rep.final_rotational)?;
        dict.set_item("final_huang", rep.final_huang)?;
        dict.set_item("iterations", rep.iterations)?;
        dict.set_item("converged", rep.converged)?;
        Ok(dict.unbind())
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
        let arc = self.inner.clone();
        let flat = py
            .detach(move || {
                let guard = arc
                    .lock()
                    .map_err(|_| fastatoms_core::error::FastAtomsError::runtime("phonons mutex poisoned"))?;
                guard.mesh_frequencies(n1, n2, n3)
            })
            .map_err(to_py_err)?;
        Ok(vec_to_array1(py, flat))
    }

    #[pyo3(signature = (n1, n2, n3, with_eigenvectors=false))]
    fn compute_ibz_mesh(
        &self,
        py: Python<'_>,
        n1: usize,
        n2: usize,
        n3: usize,
        with_eigenvectors: bool,
    ) -> PyResult<PyPhononMesh> {
        let arc = self.inner.clone();
        let mesh = py
            .detach(move || {
                let guard = arc
                    .lock()
                    .map_err(|_| fastatoms_core::error::FastAtomsError::runtime("phonons mutex poisoned"))?;
                guard.compute_ibz_mesh(n1, n2, n3, with_eigenvectors)
            })
            .map_err(to_py_err)?;
        Ok(PyPhononMesh { inner: mesh })
    }

    #[pyo3(signature = (n1, n2, n3, with_eigenvectors=false))]
    fn compute_mesh(
        &self,
        py: Python<'_>,
        n1: usize,
        n2: usize,
        n3: usize,
        with_eigenvectors: bool,
    ) -> PyResult<PyPhononMesh> {
        let arc = self.inner.clone();
        let mesh = py
            .detach(move || {
                let guard = arc
                    .lock()
                    .map_err(|_| fastatoms_core::error::FastAtomsError::runtime("phonons mutex poisoned"))?;
                guard.compute_mesh(n1, n2, n3, with_eigenvectors)
            })
            .map_err(to_py_err)?;
        Ok(PyPhononMesh { inner: mesh })
    }

    #[pyo3(signature = (path=None, points=100))]
    fn auto_band_structure<'py>(
        &self,
        py: Python<'py>,
        path: Option<&str>,
        points: i32,
    ) -> PyResult<Py<PyDict>> {
        let res = self
            .lock()?
            .auto_band_structure(path, points)
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        let nq = res.qpoints.len();
        let nb = if nq > 0 { res.frequencies[0].len() } else { 0 };
        let mut qflat = Vec::with_capacity(3 * nq);
        for q in res.qpoints {
            qflat.push(q.x);
            qflat.push(q.y);
            qflat.push(q.z);
        }
        let mut fflat = Vec::with_capacity(nq * nb);
        for row in res.frequencies {
            fflat.extend(row);
        }
        dict.set_item("qpoints", vec_to_array2(py, qflat, nq, 3)?)?;
        dict.set_item("distances", vec_to_array1(py, res.distances))?;
        dict.set_item("special_distances", vec_to_array1(py, res.special_distances))?;
        dict.set_item("special_labels", res.special_labels)?;
        dict.set_item("path", res.path)?;
        dict.set_item("frequencies", vec_to_array2(py, fflat, nq, nb)?)?;
        Ok(dict.unbind())
    }

    fn group_velocities<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let q_vec = to_qpoint(q)?;
        let vg = compute_group_velocities(&*self.lock()?, &q_vec).map_err(to_py_err)?;
        let n = vg.len();
        let mut flat = Vec::with_capacity(3 * n);
        for v in vg {
            flat.push(v.x);
            flat.push(v.y);
            flat.push(v.z);
        }
        vec_to_array2(py, flat, n, 3)
    }

    fn velocity_matrix<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyDict>> {
        let q_vec = to_qpoint(q)?;
        let vmat = compute_velocity_matrix(&*self.lock()?, &q_vec).map_err(to_py_err)?;
        let n = vmat.dim();
        let dict = PyDict::new(py);
        for (gamma, key) in ["vx", "vy", "vz"].iter().enumerate() {
            let mut flat = Vec::with_capacity(n * n);
            for r in 0..n {
                for c in 0..n {
                    let v = vmat.get(gamma, r, c);
                    flat.push(Complex64::new(v.re, v.im));
                }
            }
            let arr = PyArray1::from_vec(py, flat)
                .reshape((n, n))
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            dict.set_item(*key, arr)?;
        }
        Ok(dict.unbind())
    }

    #[pyo3(signature = (q, band_index, amplitude, supercell, phase=0.0))]
    fn modulate_mode(
        &self,
        q: &Bound<'_, PyAny>,
        band_index: usize,
        amplitude: f64,
        supercell: &Bound<'_, PyAny>,
        phase: f64,
    ) -> PyResult<PyAtoms> {
        let q_vec = to_qpoint(q)?;
        let sc_mat = if let Ok(arr) = supercell.extract::<PyArrayLikeDyn<'_, f64, AllowTypeChange>>() {
            let view = arr.as_array();
            if view.ndim() == 1 && view.len() == 3 {
                let vals: Vec<f64> = view.iter().copied().collect();
                fastatoms_core::core::vec3::Mat3::diagonal(vals[0], vals[1], vals[2])
            } else {
                extract_mat3(supercell)?
            }
        } else {
            extract_mat3(supercell)?
        };
        let mode = ModulationMode::new(q_vec, band_index, amplitude).with_phase(phase);
        let atoms = core_modulate_mode(&*self.lock()?, &sc_mat, &mode).map_err(to_py_err)?;
        Ok(PyAtoms::from_core(atoms))
    }

    #[pyo3(signature = (q, band_index, amplitudes, supercell, phase=0.0))]
    fn amplitude_sweep(
        &self,
        q: &Bound<'_, PyAny>,
        band_index: usize,
        amplitudes: Vec<f64>,
        supercell: &Bound<'_, PyAny>,
        phase: f64,
    ) -> PyResult<Vec<(f64, PyAtoms)>> {
        let q_vec = to_qpoint(q)?;
        let sc_mat = if let Ok(arr) = supercell.extract::<PyArrayLikeDyn<'_, f64, AllowTypeChange>>() {
            let view = arr.as_array();
            if view.ndim() == 1 && view.len() == 3 {
                let vals: Vec<f64> = view.iter().copied().collect();
                fastatoms_core::core::vec3::Mat3::diagonal(vals[0], vals[1], vals[2])
            } else {
                extract_mat3(supercell)?
            }
        } else {
            extract_mat3(supercell)?
        };
        let mode = ModulationMode::new(q_vec, band_index, 1.0).with_phase(phase);
        let sweep = core_amplitude_sweep(&*self.lock()?, &sc_mat, &mode, &amplitudes)
            .map_err(to_py_err)?;
        Ok(sweep
            .into_iter()
            .map(|(a, atoms)| (a, PyAtoms::from_core(atoms)))
            .collect())
    }

    #[pyo3(signature = (method="cls", max_iters=200, tolerance=1e-10))]
    fn enforce_rotational_invariance<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        max_iters: usize,
        tolerance: f64,
    ) -> PyResult<Py<PyDict>> {
        let kind = match method.to_ascii_lowercase().as_str() {
            "iterative" => RotationalMethod::Iterative {
                max_iters,
                tolerance,
            },
            _ => RotationalMethod::ConstrainedLeastSquares {
                max_iters,
                tolerance,
            },
        };
        let rep = self
            .lock()?
            .enforce_rotational_invariance(kind)
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("initial_translational", rep.initial_translational)?;
        dict.set_item("initial_rotational", rep.initial_rotational)?;
        dict.set_item("initial_huang", rep.initial_huang)?;
        dict.set_item("final_translational", rep.final_translational)?;
        dict.set_item("final_rotational", rep.final_rotational)?;
        dict.set_item("final_huang", rep.final_huang)?;
        dict.set_item("iterations", rep.iterations)?;
        dict.set_item("converged", rep.converged)?;
        Ok(dict.unbind())
    }

    #[pyo3(signature = (mesh, scattering_rates_thz, temperatures_k, cutoff_thz=0.0))]
    fn rta_kappa_from_rates<'py>(
        &self,
        py: Python<'py>,
        mesh: &PyPhononMesh,
        scattering_rates_thz: Vec<Vec<Vec<f64>>>,
        temperatures_k: Vec<f64>,
        cutoff_thz: f64,
    ) -> PyResult<Py<PyDict>> {
        let guard = self.lock()?;
        let velocities: Result<Vec<Vec<Vec3>>, _> = mesh
            .inner
            .qpoints
            .iter()
            .map(|q| compute_group_velocities(&guard, q))
            .collect();
        let velocities = velocities.map_err(to_py_err)?;
        let res = compute_rta_from_rates(
            &mesh.inner,
            &velocities,
            guard.unit_cell().volume(),
            scattering_rates_thz,
            &temperatures_k,
            cutoff_thz,
        )
        .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("temperatures_k", vec_to_array1(py, res.temperatures_k))?;
        dict.set_item("kappa_avg", vec_to_array1(py, res.kappa_avg))?;
        let tensors: Vec<Bound<'py, PyArray2<f64>>> = res
            .kappa_tensor
            .iter()
            .map(|m| mat3_to_array(py, m))
            .collect();
        dict.set_item("kappa_tensor", tensors)?;
        dict.set_item("lifetimes_ps", res.lifetimes_ps)?;
        Ok(dict.unbind())
    }

    #[pyo3(signature = (mesh, scattering_rates_thz, temperatures_k, cutoff_thz=0.0))]
    fn wigner_kappa_from_rates<'py>(
        &self,
        py: Python<'py>,
        mesh: &PyPhononMesh,
        scattering_rates_thz: Vec<Vec<Vec<f64>>>,
        temperatures_k: Vec<f64>,
        cutoff_thz: f64,
    ) -> PyResult<Py<PyDict>> {
        let guard = self.lock()?;
        let vms: Result<Vec<_>, _> = mesh
            .inner
            .qpoints
            .iter()
            .map(|q| compute_velocity_matrix(&guard, q))
            .collect();
        let vms = vms.map_err(to_py_err)?;
        let res = compute_wigner_from_rates(
            &mesh.inner,
            &vms,
            guard.unit_cell().volume(),
            scattering_rates_thz,
            &temperatures_k,
            cutoff_thz,
        )
        .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("temperatures_k", vec_to_array1(py, res.temperatures_k))?;
        dict.set_item("kappa_p_avg", vec_to_array1(py, res.kappa_p_avg))?;
        dict.set_item("kappa_c_avg", vec_to_array1(py, res.kappa_c_avg))?;
        dict.set_item("kappa_total_avg", vec_to_array1(py, res.kappa_total_avg))?;
        dict.set_item(
            "kappa_p",
            res.kappa_p
                .iter()
                .map(|m| mat3_to_array(py, m))
                .collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "kappa_c",
            res.kappa_c
                .iter()
                .map(|m| mat3_to_array(py, m))
                .collect::<Vec<_>>(),
        )?;
        dict.set_item(
            "kappa_total",
            res.kappa_total
                .iter()
                .map(|m| mat3_to_array(py, m))
                .collect::<Vec<_>>(),
        )?;
        Ok(dict.unbind())
    }

    #[pyo3(signature = (mesh, lifetimes_ps, temperature_k, by="mfp", cutoff_thz=0.0, smearing_thz=0.1, grid=None))]
    #[allow(clippy::too_many_arguments)]
    fn cumulative_kappa<'py>(
        &self,
        py: Python<'py>,
        mesh: &PyPhononMesh,
        lifetimes_ps: Vec<Vec<f64>>,
        temperature_k: f64,
        by: &str,
        cutoff_thz: f64,
        smearing_thz: f64,
        grid: Option<Vec<f64>>,
    ) -> PyResult<Py<PyDict>> {
        let guard = self.lock()?;
        let velocities: Result<Vec<Vec<Vec3>>, _> = mesh
            .inner
            .qpoints
            .iter()
            .map(|q| compute_group_velocities(&guard, q))
            .collect();
        let velocities = velocities.map_err(to_py_err)?;
        let axis = match by.to_ascii_lowercase().as_str() {
            "frequency" | "freq" | "omega" => CumulativeAxis::Frequency,
            _ => CumulativeAxis::Mfp,
        };
        let grid_vec = grid.unwrap_or_default();
        let res = compute_cumulative_kappa(
            &mesh.inner,
            &velocities,
            guard.unit_cell().volume(),
            &lifetimes_ps,
            temperature_k,
            cutoff_thz,
            axis,
            &grid_vec,
            smearing_thz,
        )
        .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("grid", vec_to_array1(py, res.grid))?;
        dict.set_item("differential", vec_to_array1(py, res.differential))?;
        dict.set_item("cumulative", vec_to_array1(py, res.cumulative))?;
        Ok(dict.unbind())
    }

    #[pyo3(signature = (calculator, mesh, temperatures_k, method="rta", displacement=0.01, cutoff=None, smearing_thz=0.1, tetrahedron=false, cutoff_thz=1e-3, boundary_length_m=None))]
    #[allow(clippy::too_many_arguments)]
    fn compute_thermal_conductivity<'py>(
        &self,
        py: Python<'py>,
        calculator: &Bound<'_, PyAny>,
        mesh: [usize; 3],
        temperatures_k: Vec<f64>,
        method: &str,
        displacement: f64,
        cutoff: Option<f64>,
        smearing_thz: f64,
        tetrahedron: bool,
        cutoff_thz: f64,
        boundary_length_m: Option<f64>,
    ) -> PyResult<Py<PyDict>> {
        let calc_opt = coerce_calculator(py, calculator)?;
        let calc_arc = calc_opt.ok_or_else(|| {
            PyValueError::new_err("compute_thermal_conductivity requires a calculator")
        })?;
        let ph_arc = self.inner.clone();
        let cutoff_val = cutoff.unwrap_or(5.0);
        let cfg = ScatteringConfig {
            smearing_thz,
            use_tetrahedron: tetrahedron,
            isotope_g2: None,
            boundary_length_m,
            cutoff_thz,
        };
        let is_wigner = method.eq_ignore_ascii_case("wigner");
        let temps = temperatures_k.clone();

        enum KappaOut {
            Wigner(usize, fastatoms_core::phonon::anharmonic::WignerConductivityResult),
            Rta(usize, fastatoms_core::phonon::anharmonic::ThermalConductivityResult),
        }

        let computed: fastatoms_core::error::Result<KappaOut> = py.detach(move || {
            let mut calc_guard = calc_arc.lock().map_err(|_| {
                fastatoms_core::error::FastAtomsError::runtime("calculator mutex poisoned")
            })?;
            let guard = ph_arc.lock().map_err(|_| {
                fastatoms_core::error::FastAtomsError::runtime("phonons mutex poisoned")
            })?;
            let mut fc3: SparseFC3 =
                build_fc3_from_calculator(guard.supercell(), &mut *calc_guard, displacement, cutoff_val)?;
            fc3.symmetrize_permutations();
            fc3.apply_acoustic_sum_rule();
            let nblocks = fc3.len();
            if is_wigner {
                let res = compute_kappa_wigner(&guard, &fc3, mesh, &temps, &cfg)?;
                Ok(KappaOut::Wigner(nblocks, res))
            } else {
                let res = compute_kappa_rta(&guard, &fc3, mesh, &temps, &cfg)?;
                Ok(KappaOut::Rta(nblocks, res))
            }
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        let dict = PyDict::new(py);
        match computed.map_err(to_py_err)? {
            KappaOut::Wigner(nblocks, res) => {
                dict.set_item("fc3_blocks", nblocks)?;
                dict.set_item("temperatures_k", vec_to_array1(py, res.temperatures_k))?;
                dict.set_item("kappa_p_avg", vec_to_array1(py, res.kappa_p_avg))?;
                dict.set_item("kappa_c_avg", vec_to_array1(py, res.kappa_c_avg))?;
                dict.set_item("kappa_total_avg", vec_to_array1(py, res.kappa_total_avg))?;
                dict.set_item(
                    "kappa_p",
                    res.kappa_p
                        .iter()
                        .map(|m| mat3_to_array(py, m))
                        .collect::<Vec<_>>(),
                )?;
                dict.set_item(
                    "kappa_c",
                    res.kappa_c
                        .iter()
                        .map(|m| mat3_to_array(py, m))
                        .collect::<Vec<_>>(),
                )?;
                dict.set_item(
                    "kappa_total",
                    res.kappa_total
                        .iter()
                        .map(|m| mat3_to_array(py, m))
                        .collect::<Vec<_>>(),
                )?;
                return Ok(dict.unbind());
            }
            KappaOut::Rta(nblocks, res) => {
                dict.set_item("fc3_blocks", nblocks)?;
                dict.set_item("temperatures_k", vec_to_array1(py, res.temperatures_k))?;
                dict.set_item("kappa_avg", vec_to_array1(py, res.kappa_avg))?;
                dict.set_item(
                    "kappa_tensor",
                    res.kappa_tensor
                        .iter()
                        .map(|m| mat3_to_array(py, m))
                        .collect::<Vec<_>>(),
                )?;
                dict.set_item("lifetimes_ps", res.lifetimes_ps)?;
                return Ok(dict.unbind());
            }
        }
    }

    fn write_fc2(&self, path: &str) -> PyResult<()> {
        let guard = self.lock()?;
        let fc = guard.force_constants().map_err(to_py_err)?;
        write_force_constants(std::path::Path::new(path), fc).map_err(to_py_err)
    }

    fn write_fc2_binary(&self, path: &str) -> PyResult<()> {
        let guard = self.lock()?;
        let fc = guard.force_constants().map_err(to_py_err)?;
        write_force_constants_binary(std::path::Path::new(path), fc).map_err(to_py_err)
    }

    fn set_force_constants(&self, fc: &PyForceConstants) -> PyResult<()> {
        self.lock()?
            .set_force_constants(fc.inner.clone())
            .map_err(to_py_err)
    }

    fn set_nac(&self, nac: Option<&PyNacParameters>) -> PyResult<()> {
        self.lock()?.set_nac(nac.map(|n| n.inner.clone()));
        Ok(())
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(self.lock()?.to_string_repr())
    }
}

#[pyclass(name = "PhononMesh")]
pub struct PyPhononMesh {
    pub inner: PhononMesh,
}

#[pymethods]
impl PyPhononMesh {
    #[getter]
    fn frequencies<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let nq = self.inner.frequencies.len();
        let nb = if nq > 0 {
            self.inner.frequencies[0].len()
        } else {
            0
        };
        let mut flat = Vec::with_capacity(nq * nb);
        for row in &self.inner.frequencies {
            flat.extend_from_slice(row);
        }
        vec_to_array2(py, flat, nq, nb)
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        vec_to_array1(py, self.inner.weights.iter().map(|&w| w as i64).collect())
    }

    #[getter]
    fn qpoints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let nq = self.inner.qpoints.len();
        let mut flat = Vec::with_capacity(3 * nq);
        for q in &self.inner.qpoints {
            flat.extend_from_slice(&[q.x, q.y, q.z]);
        }
        vec_to_array2(py, flat, nq, 3)
    }

    #[getter]
    fn mesh(&self) -> (usize, usize, usize) {
        (self.inner.mesh[0], self.inner.mesh[1], self.inner.mesh[2])
    }

    #[getter]
    fn unit_cell_size(&self) -> usize {
        self.inner.unit_cell_size
    }

    #[pyo3(signature = (freq_min=None, freq_max=None, npts=201, sigma=0.1, smearing="gaussian"))]
    fn dos<'py>(
        &self,
        py: Python<'py>,
        freq_min: Option<f64>,
        freq_max: Option<f64>,
        npts: usize,
        sigma: f64,
        smearing: &str,
    ) -> PyResult<Py<PyDict>> {
        let kind = match smearing.to_ascii_lowercase().as_str() {
            "lorentzian" => PhononSmearing::Lorentzian,
            _ => PhononSmearing::Gaussian,
        };
        let opts = PhononDosOptions {
            freq_min,
            freq_max,
            npts,
            sigma,
            smearing: kind,
        };
        let res = compute_dos(&self.inner, &opts).map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("frequencies", vec_to_array1(py, res.frequencies))?;
        dict.set_item("total_dos", vec_to_array1(py, res.total_dos))?;
        if let Some(pdos) = res.pdos {
            let nat = pdos.len();
            let nf = if nat > 0 { pdos[0].len() } else { 0 };
            let mut flat = Vec::with_capacity(nat * nf);
            for row in pdos {
                flat.extend(row);
            }
            dict.set_item("pdos", vec_to_array2(py, flat, nat, nf)?)?;
        }
        Ok(dict.unbind())
    }

    #[pyo3(signature = (freq_min=None, freq_max=None, npts=201))]
    fn dos_tetrahedron<'py>(
        &self,
        py: Python<'py>,
        freq_min: Option<f64>,
        freq_max: Option<f64>,
        npts: usize,
    ) -> PyResult<Py<PyDict>> {
        let res = compute_dos_tetrahedron(&self.inner, freq_min, freq_max, npts)
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("frequencies", vec_to_array1(py, res.frequencies))?;
        dict.set_item("total_dos", vec_to_array1(py, res.total_dos))?;
        Ok(dict.unbind())
    }

    #[pyo3(signature = (temperatures, cutoff_thz=0.0))]
    fn thermal_properties<'py>(
        &self,
        py: Python<'py>,
        temperatures: Vec<f64>,
        cutoff_thz: f64,
    ) -> PyResult<Py<PyDict>> {
        let res = compute_thermal_properties(&self.inner, &temperatures, cutoff_thz)
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("temperatures_k", vec_to_array1(py, res.temperatures_k))?;
        dict.set_item(
            "free_energy_kj_mol",
            vec_to_array1(py, res.free_energy_kj_mol),
        )?;
        dict.set_item("entropy_j_mol_k", vec_to_array1(py, res.entropy_j_mol_k))?;
        dict.set_item(
            "heat_capacity_j_mol_k",
            vec_to_array1(py, res.heat_capacity_j_mol_k),
        )?;
        dict.set_item("zero_point_energy_kj_mol", res.zero_point_energy_kj_mol)?;
        Ok(dict.unbind())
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

#[pyfunction(name = "fit_eos")]
#[pyo3(signature = (volumes, energies, model="birch_murnaghan"))]
fn py_fit_eos<'py>(
    py: Python<'py>,
    volumes: Vec<f64>,
    energies: Vec<f64>,
    model: &str,
) -> PyResult<Py<PyDict>> {
    let kind = match model.to_ascii_lowercase().as_str() {
        "vinet" => EosModel::Vinet,
        "murnaghan" => EosModel::Murnaghan,
        _ => EosModel::BirchMurnaghan3,
    };
    let params = fit_eos(&volumes, &energies, kind).map_err(to_py_err)?;
    let dict = PyDict::new(py);
    dict.set_item("e0", params.e0)?;
    dict.set_item("v0", params.v0)?;
    dict.set_item("b0", params.b0)?;
    dict.set_item("b0_gpa", params.b0_gpa())?;
    dict.set_item("b0_prime", params.b0_prime)?;
    Ok(dict.unbind())
}

#[pyfunction(name = "mode_gruneisen")]
fn py_mode_gruneisen<'py>(
    py: Python<'py>,
    freqs_minus: Vec<f64>,
    freqs_zero: Vec<f64>,
    freqs_plus: Vec<f64>,
    v_minus: f64,
    v_zero: f64,
    v_plus: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let g = compute_mode_gruneisen(&freqs_minus, &freqs_zero, &freqs_plus, v_minus, v_zero, v_plus)
        .map_err(to_py_err)?;
    Ok(vec_to_array1(py, g))
}

#[pyclass(name = "NacParameters", from_py_object)]
#[derive(Clone)]
pub struct PyNacParameters {
    inner: fastatoms_core::phonon::nac::NacParameters,
}

#[pymethods]
impl PyNacParameters {
    #[new]
    #[pyo3(signature = (born, dielectric, *, mode="bulk_3d", thickness_a=None, factor=None))]
    fn new(
        born: &Bound<'_, PyAny>,
        dielectric: &Bound<'_, PyAny>,
        mode: &str,
        thickness_a: Option<f64>,
        factor: Option<f64>,
    ) -> PyResult<Self> {
        let mut born_mats = Vec::new();
        for item in born.try_iter()? {
            born_mats.push(extract_mat3(&item?)?);
        }
        let eps = extract_mat3(dielectric)?;
        let mut nac = fastatoms_core::phonon::nac::NacParameters::new(born_mats, eps);
        if let Some(f) = factor {
            nac = nac.with_factor(f);
        }
        if mode.eq_ignore_ascii_case("slab_2d") {
            let t = thickness_a.ok_or_else(|| {
                PyValueError::new_err("NacParameters: slab_2d mode requires thickness_a > 0")
            })?;
            nac = nac.with_mode(fastatoms_core::phonon::nac::NacMode::Slab2D {
                thickness_a: t,
                polarizability_2d: None,
            });
        }
        Ok(Self { inner: nac })
    }

    #[getter]
    fn factor(&self) -> f64 {
        self.inner.factor
    }
}

#[pyfunction(name = "read_force_constants")]
fn py_read_force_constants(path: &str) -> PyResult<PyForceConstants> {
    let fc = fastatoms_core::phonon::io::read_force_constants(std::path::Path::new(path))
        .map_err(to_py_err)?;
    Ok(PyForceConstants { inner: fc })
}

#[pyfunction(name = "read_force_constants_binary")]
fn py_read_force_constants_binary(path: &str) -> PyResult<PyForceConstants> {
    let fc = fastatoms_core::phonon::io::read_force_constants_binary(std::path::Path::new(path))
        .map_err(to_py_err)?;
    Ok(PyForceConstants { inner: fc })
}

#[pyfunction(name = "compute_qha")]
#[pyo3(signature = (volumes, electronic_energies_ev, free_energies_kj_mol, heat_capacities_j_mol_k, temperatures_k, pressure_gpa=0.0, model="birch_murnaghan"))]
#[allow(clippy::too_many_arguments)]
fn py_compute_qha<'py>(
    py: Python<'py>,
    volumes: Vec<f64>,
    electronic_energies_ev: Vec<f64>,
    free_energies_kj_mol: Vec<Vec<f64>>,
    heat_capacities_j_mol_k: Vec<Vec<f64>>,
    temperatures_k: Vec<f64>,
    pressure_gpa: f64,
    model: &str,
) -> PyResult<Py<PyDict>> {
    if free_energies_kj_mol.len() != volumes.len()
        || heat_capacities_j_mol_k.len() != volumes.len()
    {
        return Err(PyValueError::new_err(
            "compute_qha: free_energies_kj_mol and heat_capacities_j_mol_k must match volumes length",
        ));
    }
    let vib: Vec<fastatoms_core::phonon::thermal::ThermalProperties> = free_energies_kj_mol
        .into_iter()
        .zip(heat_capacities_j_mol_k)
        .map(|(f, cv)| fastatoms_core::phonon::thermal::ThermalProperties {
            temperatures_k: temperatures_k.clone(),
            free_energy_kj_mol: f,
            entropy_j_mol_k: vec![0.0; temperatures_k.len()],
            heat_capacity_j_mol_k: cv,
            zero_point_energy_kj_mol: 0.0,
        })
        .collect();
    let kind = match model.to_ascii_lowercase().as_str() {
        "vinet" => EosModel::Vinet,
        "murnaghan" => EosModel::Murnaghan,
        _ => EosModel::BirchMurnaghan3,
    };
    let res = fastatoms_core::phonon::qha::compute_qha(
        &volumes,
        &electronic_energies_ev,
        &vib,
        pressure_gpa,
        kind,
    )
    .map_err(to_py_err)?;
    let dict = PyDict::new(py);
    dict.set_item("temperatures_k", vec_to_array1(py, res.temperatures_k))?;
    dict.set_item(
        "equilibrium_volumes",
        vec_to_array1(py, res.equilibrium_volumes),
    )?;
    dict.set_item(
        "gibbs_free_energy_ev",
        vec_to_array1(py, res.gibbs_free_energy_ev),
    )?;
    dict.set_item(
        "thermal_expansion_vol",
        vec_to_array1(py, res.thermal_expansion_vol),
    )?;
    dict.set_item(
        "thermal_expansion_lin",
        vec_to_array1(py, res.thermal_expansion_lin),
    )?;
    dict.set_item("bulk_modulus_t_gpa", vec_to_array1(py, res.bulk_modulus_t_gpa))?;
    dict.set_item("bulk_modulus_s_gpa", vec_to_array1(py, res.bulk_modulus_s_gpa))?;
    dict.set_item(
        "heat_capacity_v_j_mol_k",
        vec_to_array1(py, res.heat_capacity_v_j_mol_k),
    )?;
    dict.set_item(
        "heat_capacity_p_j_mol_k",
        vec_to_array1(py, res.heat_capacity_p_j_mol_k),
    )?;
    dict.set_item("gruneisen_macro", vec_to_array1(py, res.gruneisen_macro))?;
    Ok(dict.unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_fit_eos, m)?)?;
    m.add_function(wrap_pyfunction!(py_mode_gruneisen, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_qha, m)?)?;
    m.add_function(wrap_pyfunction!(py_read_force_constants, m)?)?;
    m.add_function(wrap_pyfunction!(py_read_force_constants_binary, m)?)?;
    m.add_class::<PyNacParameters>()?;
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
    m.add_class::<PyPhononMesh>()?;
    m.add_class::<PyPhonons>()?;
    m.add_function(wrap_pyfunction!(make_phonons, m)?)?;
    Ok(())
}
