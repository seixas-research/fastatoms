use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use fastatoms_core::calculators::mlip::{
    build_graph, conda_python as core_conda_python, default_environment_for as core_default_env,
    torch_available as core_torch_available, torch_version as core_torch_version,
    worker_script_path, Backend, CHGNetCalculator, Graph, MACECalculator, MLIPCalculator,
    MatterSimCalculator, ModelInfo, NequIPCalculator, Prediction,
};
use fastatoms_core::error::{FastAtomsError, Result};

use crate::bind_atoms::PyAtoms;
use crate::bind_calculators::{CalculatorStorage, PyCalculator};
use crate::helpers::{
    as_flat_doubles, kwargs_to_value, mat3_to_array, pbc_to_array, stash_py_err, to_py_err,
    vec_to_array1, vec_to_array2, MLIPError,
};

#[pyclass(name = "MLIPModelInfo", from_py_object)]
#[derive(Clone)]
pub struct PyMLIPModelInfo {
    pub inner: ModelInfo,
}

#[pymethods]
impl PyMLIPModelInfo {
    #[getter]
    fn family(&self) -> &str {
        &self.inner.family
    }
    #[getter]
    fn path(&self) -> &str {
        &self.inner.path
    }
    #[getter]
    fn backend(&self) -> &str {
        &self.inner.backend
    }
    #[getter]
    fn device(&self) -> &str {
        &self.inner.device
    }
    #[getter]
    fn dtype(&self) -> &str {
        &self.inner.dtype
    }
    #[getter]
    fn version(&self) -> &str {
        &self.inner.version
    }
    #[getter]
    fn cutoff(&self) -> f64 {
        self.inner.cutoff
    }
    #[getter]
    fn species(&self) -> Vec<i32> {
        self.inner.species.clone()
    }
    #[getter]
    fn provides_forces(&self) -> bool {
        self.inner.provides_forces
    }
    #[getter]
    fn provides_stress(&self) -> bool {
        self.inner.provides_stress
    }

    fn supports(&self, atomic_number: i32) -> bool {
        self.inner.supports(atomic_number)
    }

    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyclass(name = "MLIPGraph", from_py_object)]
#[derive(Clone)]
pub struct PyMLIPGraph {
    pub inner: Graph,
}

#[pymethods]
impl PyMLIPGraph {
    #[getter]
    fn natoms(&self) -> usize {
        self.inner.natoms
    }
    #[getter]
    fn cell<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.cell)
    }
    #[getter]
    fn cutoff(&self) -> f64 {
        self.inner.cutoff
    }
    #[getter]
    fn nedges(&self) -> usize {
        self.inner.nedges()
    }
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_to_array2(py, self.inner.positions.clone(), self.inner.natoms, 3)
    }
    #[getter]
    fn atomic_numbers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        vec_to_array1(py, self.inner.numbers.clone())
    }
    #[getter]
    fn pbc<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        pbc_to_array(py, self.inner.pbc)
    }
    #[getter]
    fn edge_index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        vec_to_array2(py, self.inner.edge_index.clone(), 2, self.inner.nedges())
    }
    #[getter]
    fn unit_shifts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        vec_to_array2(py, self.inner.unit_shifts.clone(), self.inner.nedges(), 3)
    }

    fn __len__(&self) -> usize {
        self.inner.natoms
    }

    fn __repr__(&self) -> String {
        format!(
            "MLIPGraph({} atoms, {} edges, cutoff {} A)",
            self.inner.natoms,
            self.inner.nedges(),
            self.inner.cutoff
        )
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, cutoff, edges=true))]
fn mlip_graph(atoms: &PyAtoms, cutoff: f64, edges: bool) -> PyResult<PyMLIPGraph> {
    let snapshot = atoms.to_core_cloned()?;
    let g = build_graph(&snapshot, cutoff, edges).map_err(to_py_err)?;
    Ok(PyMLIPGraph { inner: g })
}

struct PythonMLIPBackend {
    implementation: Py<PyAny>,
    info: ModelInfo,
}

unsafe impl Send for PythonMLIPBackend {}
unsafe impl Sync for PythonMLIPBackend {}

impl Backend for PythonMLIPBackend {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn needs_edges(&self) -> bool {
        Python::attach(|py| {
            let obj = self.implementation.bind(py);
            match obj.getattr("needs_edges") {
                Ok(v) => v.extract::<bool>().unwrap_or(true),
                Err(_) => true,
            }
        })
    }

    fn evaluate(
        &mut self,
        graph: &Graph,
        need_forces: bool,
        need_stress: bool,
    ) -> Result<Prediction> {
        let res = Python::attach(|py| -> PyResult<Prediction> {
            let py_graph = Bound::new(py, PyMLIPGraph { inner: graph.clone() })?;
            let answer = self
                .implementation
                .bind(py)
                .call_method1("evaluate", (py_graph, need_forces, need_stress))?;
            let Ok(mapping) = answer.cast::<PyDict>() else {
                return Err(MLIPError::new_err(
                    "mlip: a Python backend must return a dict with an 'energy' key",
                ));
            };
            let mut pred = Prediction::default();
            let energy_obj = mapping.get_item("energy")?.ok_or_else(|| {
                MLIPError::new_err("mlip: a Python backend must return a dict with an 'energy' key")
            })?;
            pred.energy = energy_obj.extract()?;
            if let Some(f_obj) = mapping.get_item("forces")? {
                if !f_obj.is_none() {
                    pred.forces = as_flat_doubles(&f_obj, graph.natoms, 3, "forces")?;
                    pred.has_forces = true;
                }
            }
            if let Some(s_obj) = mapping.get_item("stress")? {
                if !s_obj.is_none() {
                    let voigt = as_flat_doubles(&s_obj, 6, 1, "stress")?;
                    pred.stress.copy_from_slice(&voigt);
                    pred.has_stress = true;
                }
            }
            Ok(pred)
        });
        res.map_err(|py_err| {
            let msg = py_err.to_string();
            stash_py_err(py_err);
            FastAtomsError::mlip(msg)
        })
    }
}

fn with_mlip<R>(
    slf: &Bound<'_, PyMLIP>,
    f: impl FnOnce(&MLIPCalculator) -> R,
) -> PyResult<R> {
    let base = slf.cast::<PyCalculator>()?;
    let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
        return Err(PyRuntimeError::new_err("expected builtin MLIP calculator"));
    };
    let guard = arc
        .lock()
        .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
    let any = guard.as_any().expect("MLIP implements as_any");
    if let Some(m) = any.downcast_ref::<MLIPCalculator>() {
        Ok(f(m))
    } else if let Some(m) = any.downcast_ref::<MACECalculator>() {
        Ok(f(m))
    } else if let Some(m) = any.downcast_ref::<MatterSimCalculator>() {
        Ok(f(m))
    } else if let Some(m) = any.downcast_ref::<CHGNetCalculator>() {
        Ok(f(m))
    } else if let Some(m) = any.downcast_ref::<NequIPCalculator>() {
        Ok(f(m))
    } else {
        Err(PyRuntimeError::new_err("not an MLIP calculator"))
    }
}

fn with_mlip_mut<R: Send>(
    slf: &Bound<'_, PyMLIP>,
    f: impl FnOnce(&mut MLIPCalculator) -> Result<R> + Send,
) -> PyResult<R> {
    let py = slf.py();
    let base = slf.cast::<PyCalculator>()?;
    let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
        return Err(PyRuntimeError::new_err("expected builtin MLIP calculator"));
    };
    let arc = Arc::clone(arc);
    let res = py.detach(|| {
        let mut guard = arc
            .lock()
            .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
        let any = guard
            .as_any_mut()
            .expect("MLIP implements as_any_mut");
        if any.is::<MLIPCalculator>() {
            f(any.downcast_mut::<MLIPCalculator>().unwrap())
        } else if any.is::<MACECalculator>() {
            f(any.downcast_mut::<MACECalculator>().unwrap())
        } else if any.is::<MatterSimCalculator>() {
            f(any.downcast_mut::<MatterSimCalculator>().unwrap())
        } else if any.is::<CHGNetCalculator>() {
            f(any.downcast_mut::<CHGNetCalculator>().unwrap())
        } else if any.is::<NequIPCalculator>() {
            f(any.downcast_mut::<NequIPCalculator>().unwrap())
        } else {
            Err(FastAtomsError::runtime("not an MLIP calculator"))
        }
    });
    res.map_err(to_py_err)
}

#[pyclass(name = "MLIP", extends = PyCalculator, subclass)]
pub struct PyMLIP;

#[pymethods]
impl PyMLIP {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let calc = MLIPCalculator::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc)).add_subclass(Self))
    }

    fn load(slf: Bound<'_, Self>) -> PyResult<()> {
        with_mlip_mut(&slf, |m| m.load())
    }

    fn unload(slf: Bound<'_, Self>) -> PyResult<()> {
        with_mlip_mut(&slf, |m| {
            m.unload();
            Ok(())
        })
    }

    #[getter]
    fn loaded(slf: Bound<'_, Self>) -> PyResult<bool> {
        with_mlip(&slf, |m| m.loaded())
    }

    #[getter]
    fn model(slf: Bound<'_, Self>) -> PyResult<PyMLIPModelInfo> {
        let info = with_mlip_mut(&slf, |m| m.model())?;
        Ok(PyMLIPModelInfo { inner: info })
    }

    #[getter]
    fn cutoff(slf: Bound<'_, Self>) -> PyResult<f64> {
        with_mlip_mut(&slf, |m| m.cutoff())
    }

    #[getter]
    fn family(slf: Bound<'_, Self>) -> PyResult<String> {
        with_mlip(&slf, |m| m.family().to_string())
    }

    fn graph(slf: Bound<'_, Self>, atoms: &PyAtoms) -> PyResult<PyMLIPGraph> {
        let snapshot = atoms.to_core_cloned()?;
        let g = with_mlip_mut(&slf, |m| m.graph(&snapshot))?;
        Ok(PyMLIPGraph { inner: g })
    }

    fn set_backend(slf: Bound<'_, Self>, backend: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let Some(obj) = backend.filter(|o| !o.is_none()) else {
            return with_mlip_mut(&slf, |m| {
                m.set_backend(None);
                Ok(())
            });
        };
        let family = Self::family(slf.clone())?;
        let mut info = ModelInfo {
            family,
            backend: "python".to_string(),
            path: "<python>".to_string(),
            ..ModelInfo::default()
        };
        if let Ok(described) = obj.getattr("info") {
            if let Ok(mi) = described.extract::<PyMLIPModelInfo>() {
                info = mi.inner;
            }
        }
        let backend_impl: Arc<Mutex<dyn Backend>> = Arc::new(Mutex::new(PythonMLIPBackend {
            implementation: obj.clone().unbind(),
            info,
        }));
        with_mlip_mut(&slf, |m| {
            m.set_backend(Some(backend_impl));
            Ok(())
        })
    }
}

#[pyclass(name = "MACE", extends = PyMLIP)]
pub struct PyMACE;

#[pymethods]
impl PyMACE {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let calc = MACECalculator::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc))
            .add_subclass(PyMLIP)
            .add_subclass(Self))
    }
}

#[pyclass(name = "MatterSim", extends = PyMLIP)]
pub struct PyMatterSim;

#[pymethods]
impl PyMatterSim {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let calc = MatterSimCalculator::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc))
            .add_subclass(PyMLIP)
            .add_subclass(Self))
    }
}

#[pyclass(name = "CHGNet", extends = PyMLIP)]
pub struct PyCHGNet;

#[pymethods]
impl PyCHGNet {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let calc = CHGNetCalculator::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc))
            .add_subclass(PyMLIP)
            .add_subclass(Self))
    }
}

#[pyclass(name = "NequIP", extends = PyMLIP)]
pub struct PyNequIP;

#[pymethods]
impl PyNequIP {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let allegro = params
            .find("allegro")
            .and_then(|v| v.as_bool().ok())
            .unwrap_or(false);
        let calc = NequIPCalculator::new(params, allegro).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc))
            .add_subclass(PyMLIP)
            .add_subclass(Self))
    }
}

#[pyfunction]
#[pyo3(signature = (**kwargs))]
fn allegro<'py>(
    py: Python<'py>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyNequIP>> {
    let params = kwargs_to_value(kwargs)?;
    let calc = NequIPCalculator::new(params, true).map_err(to_py_err)?;
    Bound::new(
        py,
        PyClassInitializer::from(PyCalculator::from_builtin(calc))
            .add_subclass(PyMLIP)
            .add_subclass(PyNequIP),
    )
}

#[pyfunction]
fn torch_available() -> bool {
    core_torch_available()
}

#[pyfunction]
fn torch_version() -> String {
    core_torch_version()
}

#[pyfunction]
fn mlip_worker_script() -> String {
    worker_script_path().to_string_lossy().into_owned()
}

#[pyfunction]
fn conda_python(environment: &str) -> String {
    core_conda_python(environment).to_string_lossy().into_owned()
}

#[pyfunction]
fn mlip_environment_for(family: &str) -> String {
    core_default_env(family)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMLIPModelInfo>()?;
    m.add_class::<PyMLIPGraph>()?;
    m.add_function(wrap_pyfunction!(mlip_graph, m)?)?;
    m.add_class::<PyMLIP>()?;
    m.add_class::<PyMACE>()?;
    m.add_class::<PyMatterSim>()?;
    m.add_class::<PyCHGNet>()?;
    m.add_class::<PyNequIP>()?;
    m.add("Allegro", wrap_pyfunction!(allegro, m)?)?;
    m.add_function(wrap_pyfunction!(torch_available, m)?)?;
    m.add_function(wrap_pyfunction!(torch_version, m)?)?;
    m.add_function(wrap_pyfunction!(mlip_worker_script, m)?)?;
    m.add_function(wrap_pyfunction!(conda_python, m)?)?;
    m.add_function(wrap_pyfunction!(mlip_environment_for, m)?)?;
    Ok(())
}
