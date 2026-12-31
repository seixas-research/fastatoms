use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyString, PyTuple};

use fastatoms_core::error::{FastAtomsError, Result};
use fastatoms_core::io::parameters::Value;
use fastatoms_core::optimize::{
    cg_variant_name, line_search_name, make_optimizer as core_make_optimizer,
    make_optimizer_from_spec, register_optimizer as core_register_optimizer,
    registered_optimizers as core_registered_optimizers, unregister_optimizer,
    ConjugateGradient, Evaluation, Fire, OptimizationResult, OptimizationStep, Optimizer,
    SteepestDescent, StopReason, BFGS, LBFGS,
};

use crate::bind_atoms::PyAtoms;
use crate::bind_io::PyOptimizerParameters;
use crate::helpers::{
    as_doubles_vec, kwargs_to_value, py_to_value, stash_py_err, take_stashed_py_err, to_py_err,
    value_to_py, vec_to_array1, vec_to_array2, OptimizerError,
};

#[pyclass(name = "StopReason", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyStopReason {
    #[pyo3(name = "converged")]
    Converged = 0,
    #[pyo3(name = "max_steps")]
    MaxSteps = 1,
    #[pyo3(name = "line_search_failed")]
    LineSearchFailed = 2,
    #[pyo3(name = "no_progress")]
    NoProgress = 3,
    #[pyo3(name = "interrupted")]
    Interrupted = 4,
}

impl From<StopReason> for PyStopReason {
    fn from(r: StopReason) -> Self {
        match r {
            StopReason::Converged => Self::Converged,
            StopReason::MaxSteps => Self::MaxSteps,
            StopReason::LineSearchFailed => Self::LineSearchFailed,
            StopReason::NoProgress => Self::NoProgress,
            StopReason::Interrupted => Self::Interrupted,
        }
    }
}

#[pyclass(name = "OptimizationStep", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyOptimizationStep {
    pub inner: OptimizationStep,
}

#[pymethods]
impl PyOptimizationStep {
    #[getter]
    fn step(&self) -> i32 {
        self.inner.step
    }
    #[getter]
    fn evaluations(&self) -> i32 {
        self.inner.evaluations
    }
    #[getter]
    fn energy(&self) -> f64 {
        self.inner.energy
    }
    #[getter]
    fn fmax(&self) -> f64 {
        self.inner.fmax
    }
    #[getter]
    fn atomic_fmax(&self) -> f64 {
        self.inner.atomic_fmax
    }
    #[getter]
    fn energy_change(&self) -> f64 {
        self.inner.energy_change
    }
    #[getter]
    fn max_displacement(&self) -> f64 {
        self.inner.max_displacement
    }
    #[getter]
    fn step_length(&self) -> f64 {
        self.inner.step_length
    }

    fn __repr__(&self) -> String {
        format!(
            "OptimizationStep(step={}, E={:.6}, fmax={:.6}, dE={:.3e})",
            self.inner.step, self.inner.energy, self.inner.fmax, self.inner.energy_change
        )
    }
}

#[pyclass(name = "OptimizationResult", from_py_object)]
#[derive(Clone)]
pub struct PyOptimizationResult {
    pub inner: OptimizationResult,
}

#[pymethods]
impl PyOptimizationResult {
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }
    #[getter]
    fn reason(&self) -> PyStopReason {
        self.inner.reason.into()
    }
    #[getter]
    fn steps(&self) -> i32 {
        self.inner.steps
    }
    #[getter]
    fn evaluations(&self) -> i32 {
        self.inner.evaluations
    }
    #[getter]
    fn energy(&self) -> f64 {
        self.inner.energy
    }
    #[getter]
    fn fmax(&self) -> f64 {
        self.inner.fmax
    }
    #[getter]
    fn message(&self) -> &str {
        &self.inner.message
    }
    #[getter]
    fn history(&self) -> Vec<PyOptimizationStep> {
        self.inner
            .history
            .iter()
            .copied()
            .map(|inner| PyOptimizationStep { inner })
            .collect()
    }

    fn __bool__(&self) -> bool {
        self.inner.converged
    }

    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyclass(name = "Optimizer", subclass, from_py_object)]
#[derive(Clone)]
pub struct PyOptimizer {
    pub inner: Arc<Mutex<dyn Optimizer>>,
}

impl PyOptimizer {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, dyn Optimizer + 'static>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("optimizer mutex poisoned"))
    }
}

pub fn optimizer_arc_to_py(py: Python<'_>, opt: Arc<Mutex<dyn Optimizer>>) -> PyResult<Py<PyAny>> {
    enum Kind {
        SD,
        CG,
        Bfgs,
        Lbfgs,
        Fire,
        Base,
    }
    let kind = {
        let guard = opt
            .lock()
            .map_err(|_| PyRuntimeError::new_err("optimizer mutex poisoned"))?;
        if let Some(any) = guard.as_any() {
            if any.is::<SteepestDescent>() {
                Kind::SD
            } else if any.is::<ConjugateGradient>() {
                Kind::CG
            } else if any.is::<BFGS>() {
                Kind::Bfgs
            } else if any.is::<LBFGS>() {
                Kind::Lbfgs
            } else if any.is::<Fire>() {
                Kind::Fire
            } else {
                Kind::Base
            }
        } else {
            Kind::Base
        }
    };
    let base = PyOptimizer { inner: opt };
    match kind {
        Kind::SD => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PySteepestDescent))?
                .into_any()
                .unbind(),
        ),
        Kind::CG => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyConjugateGradient))?
                .into_any()
                .unbind(),
        ),
        Kind::Bfgs => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyBFGS))?
                .into_any()
                .unbind(),
        ),
        Kind::Lbfgs => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyLBFGS))?
                .into_any()
                .unbind(),
        ),
        Kind::Fire => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyFire))?
                .into_any()
                .unbind(),
        ),
        Kind::Base => Ok(Bound::new(py, base)?.into_any().unbind()),
    }
}

#[pymethods]
impl PyOptimizer {
    #[getter]
    fn name(&self) -> PyResult<String> {
        Ok(self.lock()?.name().to_string())
    }

    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let params = self.lock()?.parameters().clone();
        value_to_py(py, &params)
    }

    #[setter]
    fn set_parameters(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = py_to_value(value)?;
        self.lock()?.set_parameters(v).map_err(to_py_err)
    }

    fn set(&self, key: String, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = py_to_value(value)?;
        self.lock()?.set_parameter(key, v).map_err(to_py_err)
    }

    #[pyo3(signature = (key, default=None))]
    fn get(&self, py: Python<'_>, key: &str, default: Option<Py<PyAny>>) -> PyResult<Py<PyAny>> {
        let guard = self.lock()?;
        let val = guard.parameter(key);
        if val.is_null() {
            Ok(default.unwrap_or_else(|| py.None()))
        } else {
            value_to_py(py, val)
        }
    }

    #[getter]
    fn fmax(&self) -> PyResult<f64> {
        self.lock()?.fmax().map_err(to_py_err)
    }

    #[setter]
    fn set_fmax(&self, value: f64) -> PyResult<()> {
        let mut guard = self.lock()?;
        guard
            .set_parameter("fmax".to_string(), Value::Float(value))
            .map_err(to_py_err)?;
        let _ = guard.fmax().map_err(to_py_err)?;
        Ok(())
    }

    #[getter]
    fn max_steps(&self) -> PyResult<i32> {
        self.lock()?.max_steps().map_err(to_py_err)
    }

    #[setter]
    fn set_max_steps(&self, value: i32) -> PyResult<()> {
        let mut guard = self.lock()?;
        guard
            .set_parameter("max_steps".to_string(), Value::Int(value as i64))
            .map_err(to_py_err)?;
        let _ = guard.max_steps().map_err(to_py_err)?;
        Ok(())
    }

    #[getter]
    fn max_step(&self) -> PyResult<f64> {
        self.lock()?.max_step().map_err(to_py_err)
    }

    #[setter]
    fn set_max_step(&self, value: f64) -> PyResult<()> {
        let mut guard = self.lock()?;
        guard
            .set_parameter("max_step".to_string(), Value::Float(value))
            .map_err(to_py_err)?;
        let _ = guard.max_step().map_err(to_py_err)?;
        Ok(())
    }

    #[getter]
    fn alpha(&self) -> PyResult<f64> {
        self.lock()?.alpha().map_err(to_py_err)
    }

    #[setter]
    fn set_alpha(&self, value: f64) -> PyResult<()> {
        let mut guard = self.lock()?;
        guard
            .set_parameter("alpha".to_string(), Value::Float(value))
            .map_err(to_py_err)?;
        let _ = guard.alpha().map_err(to_py_err)?;
        Ok(())
    }

    #[getter]
    fn line_search(&self) -> PyResult<&'static str> {
        let kind = self.lock()?.line_search_kind().map_err(to_py_err)?;
        Ok(line_search_name(kind))
    }

    #[setter]
    fn set_line_search(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let val = if value.is_instance_of::<PyBool>() {
            Value::Bool(value.extract()?)
        } else if value.is_instance_of::<PyString>() {
            Value::String(value.extract()?)
        } else {
            return Err(PyTypeError::new_err(
                "line_search must be a bool or a string ('none', 'backtracking', 'strong_wolfe')",
            ));
        };
        let mut guard = self.lock()?;
        guard
            .set_parameter("line_search".to_string(), val)
            .map_err(to_py_err)?;
        let _ = guard.line_search_kind().map_err(to_py_err)?;
        Ok(())
    }

    pub fn run(&self, py: Python<'_>, atoms: &PyAtoms) -> PyResult<PyOptimizationResult> {
        let opt_arc = Arc::clone(&self.inner);
        let mut working = atoms.to_core_cloned()?;
        let res = py.detach(|| {
            let mut guard = opt_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
            guard.run(&mut working)
        });
        atoms.write_back(working)?;
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        Ok(PyOptimizationResult {
            inner: res.map_err(to_py_err)?,
        })
    }

    fn minimize<'py>(
        &self,
        py: Python<'py>,
        objective: Py<PyAny>,
        x0: &Bound<'py, PyAny>,
    ) -> PyResult<(PyOptimizationResult, Bound<'py, PyArray1<f64>>)> {
        let mut x = as_doubles_vec(x0, "x0")?;
        let opt_arc = Arc::clone(&self.inner);
        let res = py.detach(|| -> Result<OptimizationResult> {
            let mut guard = opt_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
            let mut obj = |trial: &[f64]| -> Result<Evaluation> {
                Python::attach(|py| -> Result<Evaluation> {
                    let x_arr = vec_to_array1(py, trial.to_vec());
                    let returned = objective.bind(py).call1((x_arr,)).map_err(|e| {
                        let msg = e.to_string();
                        stash_py_err(e.into());
                        FastAtomsError::optimizer(msg)
                    })?;
                    if returned.is_instance_of::<PyString>()
                        || returned.is_instance_of::<pyo3::types::PyBytes>()
                    {
                        let msg = "objective must return (energy, gradient)".to_string();
                        stash_py_err(PyTypeError::new_err(msg.clone()));
                        return Err(FastAtomsError::optimizer(msg));
                    }
                    let iter = returned.try_iter().map_err(|_| {
                        let msg = "objective must return an (energy, gradient) pair".to_string();
                        stash_py_err(PyTypeError::new_err(msg.clone()));
                        FastAtomsError::optimizer(msg)
                    })?;
                    let mut items = Vec::with_capacity(2);
                    for item in iter {
                        items.push(item.map_err(|e| {
                            let msg = e.to_string();
                            stash_py_err(e);
                            FastAtomsError::optimizer(msg)
                        })?);
                    }
                    if items.len() != 2 {
                        let msg = format!(
                            "objective must return an (energy, gradient) pair with exactly 2 items, got {}",
                            items.len()
                        );
                        stash_py_err(PyValueError::new_err(msg.clone()));
                        return Err(FastAtomsError::optimizer(msg));
                    }
                    let _ = PyTuple::empty(py);
                    let energy: f64 = items[0].extract().map_err(|e: PyErr| {
                        let msg = e.to_string();
                        stash_py_err(e);
                        FastAtomsError::optimizer(msg)
                    })?;
                    let gradient = as_doubles_vec(&items[1], "gradient").map_err(|e| {
                        let msg = e.to_string();
                        stash_py_err(e);
                        FastAtomsError::optimizer(msg)
                    })?;
                    if gradient.len() != trial.len() {
                        let msg = format!(
                            "objective gradient has length {}, expected {}",
                            gradient.len(),
                            trial.len()
                        );
                        stash_py_err(OptimizerError::new_err(msg.clone()));
                        return Err(FastAtomsError::optimizer(msg));
                    }
                    Ok(Evaluation { energy, gradient })
                })
            };
            guard.minimize(&mut obj, &mut x)
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        let result = res.map_err(to_py_err)?;
        Ok((PyOptimizationResult { inner: result }, vec_to_array1(py, x)))
    }

    fn attach(&self, callback: Py<PyAny>) -> PyResult<()> {
        self.lock()?.attach(Box::new(move |step: &OptimizationStep| {
            Python::attach(|py| {
                match callback.bind(py).call1((PyOptimizationStep { inner: *step },)) {
                    Ok(ret) => {
                        if ret.is_none() {
                            true
                        } else {
                            match ret.extract::<bool>() {
                                Ok(flag) => flag,
                                Err(e) => {
                                    stash_py_err(e.into());
                                    false
                                }
                            }
                        }
                    }
                    Err(e) => {
                        stash_py_err(e.into());
                        false
                    }
                }
            })
        }));
        Ok(())
    }

    fn clear_callbacks(&self) -> PyResult<()> {
        self.lock()?.clear_callbacks();
        Ok(())
    }

    fn restart(&self) -> PyResult<()> {
        self.lock()?.restart().map_err(to_py_err)
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(self.lock()?.to_string())
    }
}

#[pyclass(name = "SteepestDescent", extends = PyOptimizer)]
pub struct PySteepestDescent;

#[pymethods]
impl PySteepestDescent {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let opt = SteepestDescent::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyOptimizer {
            inner: Arc::new(Mutex::new(opt)),
        })
        .add_subclass(Self))
    }
}

#[pyclass(name = "ConjugateGradient", extends = PyOptimizer)]
pub struct PyConjugateGradient;

#[pymethods]
impl PyConjugateGradient {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let opt = ConjugateGradient::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyOptimizer {
            inner: Arc::new(Mutex::new(opt)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn variant(slf: PyRef<'_, Self>) -> PyResult<&'static str> {
        let guard = slf.as_super().lock()?;
        let cg = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<ConjugateGradient>())
            .ok_or_else(|| PyRuntimeError::new_err("not a ConjugateGradient"))?;
        let v = cg.variant().map_err(to_py_err)?;
        Ok(cg_variant_name(v))
    }

    #[getter]
    fn restart_period(slf: PyRef<'_, Self>) -> PyResult<i32> {
        let guard = slf.as_super().lock()?;
        let cg = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<ConjugateGradient>())
            .ok_or_else(|| PyRuntimeError::new_err("not a ConjugateGradient"))?;
        cg.restart_period().map_err(to_py_err)
    }
}

#[pyclass(name = "BFGS", extends = PyOptimizer)]
pub struct PyBFGS;

#[pymethods]
impl PyBFGS {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let opt = BFGS::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyOptimizer {
            inner: Arc::new(Mutex::new(opt)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn inverse_hessian<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let guard = slf.as_super().lock()?;
        let b = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<BFGS>())
            .ok_or_else(|| PyRuntimeError::new_err("not a BFGS"))?;
        let h = b.inverse_hessian();
        let n = h.size();
        let mut flat = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                flat.push(h.get(i, j));
            }
        }
        vec_to_array2(py, flat, n, n)
    }

    #[getter]
    fn skipped_updates(slf: PyRef<'_, Self>) -> PyResult<i32> {
        let guard = slf.as_super().lock()?;
        let b = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<BFGS>())
            .ok_or_else(|| PyRuntimeError::new_err("not a BFGS"))?;
        Ok(b.skipped_updates())
    }
}

#[pyclass(name = "LBFGS", extends = PyOptimizer)]
pub struct PyLBFGS;

#[pymethods]
impl PyLBFGS {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let opt = LBFGS::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyOptimizer {
            inner: Arc::new(Mutex::new(opt)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn memory(slf: PyRef<'_, Self>) -> PyResult<usize> {
        let guard = slf.as_super().lock()?;
        let l = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<LBFGS>())
            .ok_or_else(|| PyRuntimeError::new_err("not an LBFGS"))?;
        l.memory().map_err(to_py_err)
    }

    #[getter]
    fn history_size(slf: PyRef<'_, Self>) -> PyResult<usize> {
        let guard = slf.as_super().lock()?;
        let l = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<LBFGS>())
            .ok_or_else(|| PyRuntimeError::new_err("not an LBFGS"))?;
        Ok(l.history_size())
    }

    #[getter]
    fn skipped_updates(slf: PyRef<'_, Self>) -> PyResult<i32> {
        let guard = slf.as_super().lock()?;
        let l = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<LBFGS>())
            .ok_or_else(|| PyRuntimeError::new_err("not an LBFGS"))?;
        Ok(l.skipped_updates())
    }
}

#[pyclass(name = "Fire", extends = PyOptimizer)]
pub struct PyFire;

#[pymethods]
impl PyFire {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let opt = Fire::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyOptimizer {
            inner: Arc::new(Mutex::new(opt)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn timestep(slf: PyRef<'_, Self>) -> PyResult<f64> {
        let guard = slf.as_super().lock()?;
        let f = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<Fire>())
            .ok_or_else(|| PyRuntimeError::new_err("not a Fire"))?;
        Ok(f.timestep())
    }

    #[getter]
    fn mixing(slf: PyRef<'_, Self>) -> PyResult<f64> {
        let guard = slf.as_super().lock()?;
        let f = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<Fire>())
            .ok_or_else(|| PyRuntimeError::new_err("not a Fire"))?;
        Ok(f.mixing())
    }

    #[getter]
    fn downhill_steps(slf: PyRef<'_, Self>) -> PyResult<i32> {
        let guard = slf.as_super().lock()?;
        let f = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<Fire>())
            .ok_or_else(|| PyRuntimeError::new_err("not a Fire"))?;
        Ok(f.downhill_steps())
    }
}

static PYTHON_REGISTERED_OPTIMIZERS: Mutex<Vec<String>> = Mutex::new(Vec::new());

#[pyclass]
struct OptimizerRegistryCleanup;

impl Drop for OptimizerRegistryCleanup {
    fn drop(&mut self) {
        if let Ok(mut names) = PYTHON_REGISTERED_OPTIMIZERS.lock() {
            for name in names.drain(..) {
                unregister_optimizer(&name);
            }
        }
    }
}

pub fn merge_value_kwargs(base: Value, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Value> {
    let Some(dict) = kwargs else {
        return Ok(base);
    };
    if dict.is_empty() {
        return Ok(base);
    }
    let mut merged = if base.is_map() {
        base
    } else {
        Value::empty_map()
    };
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        merged.insert(key, py_to_value(&v)?).map_err(to_py_err)?;
    }
    Ok(merged)
}

#[pyfunction]
#[pyo3(signature = (name_or_spec, parameters=None, **kwargs))]
fn make_optimizer(
    py: Python<'_>,
    name_or_spec: &Bound<'_, PyAny>,
    parameters: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let base = match parameters.filter(|o| !o.is_none()) {
        Some(p) => py_to_value(p)?,
        None => Value::empty_map(),
    };
    let settings = merge_value_kwargs(base, kwargs)?;

    if let Ok(spec_ref) = name_or_spec.extract::<PyRef<'_, PyOptimizerParameters>>() {
        let mut spec = spec_ref.inner.clone();
        spec.parameters = if spec.parameters.is_map() {
            let mut merged = spec.parameters.clone();
            if let Ok(entries) = settings.as_map() {
                for (k, v) in entries {
                    merged.insert(k.clone(), v.clone()).map_err(to_py_err)?;
                }
            }
            merged
        } else {
            settings
        };
        let opt = make_optimizer_from_spec(&spec).map_err(to_py_err)?;
        return optimizer_arc_to_py(py, opt);
    }

    let name: String = name_or_spec.extract()?;
    let opt = core_make_optimizer(&name, &settings).map_err(to_py_err)?;
    optimizer_arc_to_py(py, opt)
}

#[pyfunction]
fn registered_optimizers() -> Vec<String> {
    core_registered_optimizers()
}

#[pyfunction]
#[pyo3(signature = (name, factory, overwrite=false))]
fn register_optimizer(name: String, factory: Py<PyAny>, overwrite: bool) -> PyResult<()> {
    if overwrite {
        unregister_optimizer(&name);
    }
    let reg_name = name.clone();
    core_register_optimizer(
        &name,
        Arc::new(move |params: &Value| {
            Python::attach(|py| -> Result<Arc<Mutex<dyn Optimizer>>> {
                let py_params = value_to_py(py, params).map_err(|e| {
                    let msg = e.to_string();
                    stash_py_err(e.into());
                    FastAtomsError::optimizer(msg)
                })?;
                let built = factory.bind(py).call1((py_params,)).map_err(|e| {
                    let msg = e.to_string();
                    stash_py_err(e.into());
                    FastAtomsError::optimizer(msg)
                })?;
                let py_opt = built.extract::<PyRef<'_, PyOptimizer>>().map_err(|e| {
                    let msg = e.to_string();
                    stash_py_err(e.into());
                    FastAtomsError::optimizer(msg)
                })?;
                Ok(Arc::clone(&py_opt.inner))
            })
        }),
    )
    .map_err(to_py_err)?;
    if let Ok(mut names) = PYTHON_REGISTERED_OPTIMIZERS.lock() {
        if !names.contains(&reg_name) {
            names.push(reg_name);
        }
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature = (atoms, algorithm="bfgs", **kwargs))]
pub fn optimize(
    py: Python<'_>,
    atoms: &PyAtoms,
    algorithm: &str,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyOptimizationResult> {
    let params = kwargs_to_value(kwargs)?;
    let opt = core_make_optimizer(algorithm, &params).map_err(to_py_err)?;
    let mut working = atoms.to_core_cloned()?;
    let res = py.detach(|| {
        let mut guard = opt
            .lock()
            .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
        guard.run(&mut working)
    });
    atoms.write_back(working)?;
    if let Some(err) = take_stashed_py_err() {
        return Err(err);
    }
    Ok(PyOptimizationResult {
        inner: res.map_err(to_py_err)?,
    })
}

pub fn run_atoms_optimize(
    py: Python<'_>,
    atoms: &PyAtoms,
    algorithm: &str,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyOptimizationResult> {
    optimize(py, atoms, algorithm, kwargs)
}

pub fn run_deck_make_optimizer(
    py: Python<'_>,
    spec_orig: &fastatoms_core::io::parameters::OptimizerParameters,
    overrides: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mut spec = spec_orig.clone();
    let merged = merge_value_kwargs(spec.parameters.clone(), overrides)?;
    spec.parameters = merged;
    let opt = make_optimizer_from_spec(&spec).map_err(to_py_err)?;
    optimizer_arc_to_py(py, opt)
}

#[pyfunction]
#[pyo3(signature = (atoms, initial_mode=None, fmax=1e-2, max_steps=200, dimer_separation=0.005, max_step=0.15, seed=42))]
#[allow(clippy::too_many_arguments)]
fn run_dimer<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    initial_mode: Option<&Bound<'_, PyAny>>,
    fmax: f64,
    max_steps: usize,
    dimer_separation: f64,
    max_step: f64,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    let mut working = atoms.to_core_cloned()?;
    let n = working.size();
    let mode_vec = match initial_mode.filter(|o| !o.is_none()) {
        Some(obj) => Some(crate::helpers::as_flat_doubles(obj, n, 3, "initial_mode")?),
        None => None,
    };
    let opts = fastatoms_core::optimize::dimer::DimerOptions {
        dimer_separation,
        fmax,
        max_steps,
        max_step,
        seed,
        ..Default::default()
    };
    let dimer = fastatoms_core::optimize::dimer::Dimer::new(opts);
    let res = py.detach(|| dimer.run(&mut working, mode_vec.as_deref()));
    if let Some(err) = take_stashed_py_err() {
        return Err(err);
    }
    let out = res.map_err(to_py_err)?;
    atoms.write_back(working)?;
    let dict = PyDict::new(py);
    dict.set_item("converged", out.converged)?;
    dict.set_item("steps", out.steps)?;
    dict.set_item("force_calls", out.force_calls)?;
    dict.set_item("energy", out.energy)?;
    dict.set_item("fmax", out.fmax)?;
    dict.set_item("curvature", out.curvature)?;
    dict.set_item("mode", crate::helpers::vec_to_array2(py, out.mode, n, 3)?)?;
    Ok(dict.unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStopReason>()?;
    m.add_class::<PyOptimizationStep>()?;
    m.add_class::<PyOptimizationResult>()?;
    m.add_class::<PyOptimizer>()?;
    m.add_class::<PySteepestDescent>()?;
    m.add_class::<PyConjugateGradient>()?;
    m.add_class::<PyBFGS>()?;
    m.add_class::<PyLBFGS>()?;
    m.add_class::<PyFire>()?;
    m.add("SD", m.getattr("SteepestDescent")?)?;
    m.add("CG", m.getattr("ConjugateGradient")?)?;

    m.add_function(wrap_pyfunction!(make_optimizer, m)?)?;
    m.add_function(wrap_pyfunction!(registered_optimizers, m)?)?;
    m.add_function(wrap_pyfunction!(register_optimizer, m)?)?;
    m.add_function(wrap_pyfunction!(optimize, m)?)?;
    m.add_function(wrap_pyfunction!(run_dimer, m)?)?;
    m.add("_optimizer_registry_cleanup", OptimizerRegistryCleanup)?;
    Ok(())
}
