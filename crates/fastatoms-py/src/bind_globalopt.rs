use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;

use fastatoms_core::error::FastAtomsError;
use fastatoms_core::globalopt::{
    move_from_string, BasinHopping, BasinHoppingOptions, BasinHoppingResult, BasinHoppingStep, Move,
};

use crate::bind_atoms::PyAtoms;
use crate::helpers::{stash_py_err, take_stashed_py_err, to_py_err};

#[pyclass(name = "Move", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyMove {
    #[pyo3(name = "cartesian")]
    Cartesian = 0,
    #[pyo3(name = "single")]
    Single = 1,
    #[pyo3(name = "twist")]
    Twist = 2,
    #[pyo3(name = "exchange")]
    Exchange = 3,
    #[pyo3(name = "mixed")]
    Mixed = 4,
}

impl From<Move> for PyMove {
    fn from(m: Move) -> Self {
        match m {
            Move::Cartesian => Self::Cartesian,
            Move::Single => Self::Single,
            Move::Twist => Self::Twist,
            Move::Exchange => Self::Exchange,
            Move::Mixed => Self::Mixed,
        }
    }
}

impl From<PyMove> for Move {
    fn from(m: PyMove) -> Self {
        match m {
            PyMove::Cartesian => Move::Cartesian,
            PyMove::Single => Move::Single,
            PyMove::Twist => Move::Twist,
            PyMove::Exchange => Move::Exchange,
            PyMove::Mixed => Move::Mixed,
        }
    }
}

fn parse_move(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Move> {
    let Some(val) = obj.filter(|o| !o.is_none()) else {
        return Ok(Move::Cartesian);
    };
    if let Ok(m) = val.extract::<PyMove>() {
        return Ok(m.into());
    }
    if let Ok(s) = val.extract::<String>() {
        return move_from_string(&s).map_err(to_py_err);
    }
    Err(PyTypeError::new_err(
        "move must be a Move enum value or string ('cartesian', 'single', 'twist', 'exchange', 'mixed')",
    ))
}

#[pyclass(name = "BasinHoppingStep", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyBasinHoppingStep {
    pub inner: BasinHoppingStep,
}

#[pymethods]
impl PyBasinHoppingStep {
    #[getter]
    fn step(&self) -> i32 {
        self.inner.step
    }
    #[getter]
    fn energy(&self) -> f64 {
        self.inner.energy
    }
    #[getter]
    fn current_energy(&self) -> f64 {
        self.inner.current_energy
    }
    #[getter]
    fn best_energy(&self) -> f64 {
        self.inner.best_energy
    }
    #[getter]
    fn accepted(&self) -> bool {
        self.inner.accepted
    }
    #[getter]
    fn improved(&self) -> bool {
        self.inner.improved
    }
    #[getter]
    fn step_size(&self) -> f64 {
        self.inner.step_size
    }
    #[getter]
    fn evaluations(&self) -> i32 {
        self.inner.evaluations
    }

    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyclass(name = "BasinHoppingResult", from_py_object)]
#[derive(Clone)]
pub struct PyBasinHoppingResult {
    pub inner: BasinHoppingResult,
}

#[pymethods]
impl PyBasinHoppingResult {
    #[getter]
    fn best(&self) -> PyAtoms {
        PyAtoms::from_core(self.inner.best.clone())
    }
    #[getter]
    fn best_energy(&self) -> f64 {
        self.inner.best_energy
    }
    #[getter]
    fn initial_energy(&self) -> f64 {
        self.inner.initial_energy
    }
    #[getter]
    fn steps(&self) -> i32 {
        self.inner.steps
    }
    #[getter]
    fn accepted(&self) -> i32 {
        self.inner.accepted
    }
    #[getter]
    fn improved(&self) -> i32 {
        self.inner.improved
    }
    #[getter]
    fn evaluations(&self) -> i32 {
        self.inner.evaluations
    }
    #[getter]
    fn acceptance_ratio(&self) -> f64 {
        self.inner.acceptance_ratio
    }
    #[getter]
    fn best_step(&self) -> i32 {
        self.inner.best_step
    }
    #[getter]
    fn history(&self) -> Vec<PyBasinHoppingStep> {
        self.inner
            .history
            .iter()
            .copied()
            .map(|inner| PyBasinHoppingStep { inner })
            .collect()
    }
    #[getter]
    fn message(&self) -> &str {
        &self.inner.message
    }

    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyclass(name = "BasinHopping")]
pub struct PyBasinHopping {
    pub inner: Arc<Mutex<BasinHopping>>,
}

#[pymethods]
impl PyBasinHopping {
    #[new]
    #[pyo3(signature = (
        steps=100,
        temperature=100.0,
        step_size=0.4,
        r#move=None,
        seed=0,
        adapt_step=true,
        target_acceptance=0.5,
        adapt_factor=0.9,
        adapt_interval=25,
        optimizer="lbfgs".to_string(),
        fmax=0.05,
        max_steps=200,
        stall_limit=0,
        improvement_tolerance=1e-9,
        minimum_distance=0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        steps: i32,
        temperature: f64,
        step_size: f64,
        r#move: Option<&Bound<'_, PyAny>>,
        seed: u64,
        adapt_step: bool,
        target_acceptance: f64,
        adapt_factor: f64,
        adapt_interval: i32,
        optimizer: String,
        fmax: f64,
        max_steps: i32,
        stall_limit: i32,
        improvement_tolerance: f64,
        minimum_distance: f64,
    ) -> PyResult<Self> {
        let move_kind = parse_move(r#move)?;
        let options = BasinHoppingOptions {
            steps,
            temperature,
            step_size,
            move_kind,
            seed,
            adapt_step,
            target_acceptance,
            adapt_factor,
            adapt_interval,
            optimizer,
            fmax,
            max_steps,
            stall_limit,
            improvement_tolerance,
            minimum_distance,
        };
        let bh = BasinHopping::new(options).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(bh)),
        })
    }

    fn run(&self, py: Python<'_>, atoms: &PyAtoms) -> PyResult<PyBasinHoppingResult> {
        let bh_arc = Arc::clone(&self.inner);
        let mut working = atoms.to_core_cloned()?;
        let res = py.detach(|| {
            let mut guard = bh_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("basin hopping mutex poisoned"))?;
            guard.run(&mut working)
        });
        atoms.write_back(working)?;
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        Ok(PyBasinHoppingResult {
            inner: res.map_err(to_py_err)?,
        })
    }

    #[pyo3(signature = (atoms, seed=1))]
    fn perturb(&self, atoms: &PyAtoms, seed: u64) -> PyResult<()> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("basin hopping mutex poisoned"))?;
        atoms.with_atoms_mut(|a| guard.perturb(a, seed).map_err(to_py_err))?
    }

    fn attach(&self, callback: Py<PyAny>) -> PyResult<()> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("basin hopping mutex poisoned"))?;
        guard.attach(Box::new(move |step: &BasinHoppingStep| {
            Python::attach(|py| {
                match callback.bind(py).call1((PyBasinHoppingStep { inner: *step },)) {
                    Ok(ret) => {
                        if ret.is_none() {
                            true
                        } else {
                            match ret.extract::<bool>() {
                                Ok(flag) => flag,
                                Err(e) => {
                                    stash_py_err(e);
                                    false
                                }
                            }
                        }
                    }
                    Err(e) => {
                        stash_py_err(e);
                        false
                    }
                }
            })
        }));
        Ok(())
    }

    #[getter]
    fn steps(&self) -> PyResult<i32> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("basin hopping mutex poisoned"))?;
        Ok(guard.options().steps)
    }

    #[getter]
    fn temperature(&self) -> PyResult<f64> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("basin hopping mutex poisoned"))?;
        Ok(guard.options().temperature)
    }

    #[getter]
    fn step_size(&self) -> PyResult<f64> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("basin hopping mutex poisoned"))?;
        Ok(guard.options().step_size)
    }

    fn __repr__(&self) -> PyResult<String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("basin hopping mutex poisoned"))?;
        let o = guard.options();
        Ok(format!(
            "BasinHopping(steps={}, temperature={}, step_size={}, optimizer='{}')",
            o.steps, o.temperature, o.step_size, o.optimizer
        ))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMove>()?;
    m.add_class::<PyBasinHoppingStep>()?;
    m.add_class::<PyBasinHoppingResult>()?;
    m.add_class::<PyBasinHopping>()?;
    Ok(())
}
