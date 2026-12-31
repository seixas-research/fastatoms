use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::error::FastAtomsError;
use fastatoms_core::io::parameters::{MolecularDynamicsParameters, SimulationParameters, Value};
use fastatoms_core::md::{
    barostat_names as core_barostat_names, instantaneous_pressure as core_instantaneous_pressure,
    integrator_names as core_integrator_names, kinetic_stress as core_kinetic_stress,
    make_barostat as core_make_barostat, make_dynamics as core_make_dynamics,
    make_dynamics_from_simulation, make_dynamics_from_spec,
    make_integrator as core_make_integrator, make_thermostat as core_make_thermostat,
    momentum_degrees_of_freedom as core_momentum_degrees_of_freedom,
    rescale_to_temperature as core_rescale_to_temperature, set_maxwell_boltzmann_velocities,
    thermostat_names as core_thermostat_names, total_stress as core_total_stress, Barostat,
    BerendsenBarostat, BerendsenThermostat, CRescaleBarostat, Constraints, CsvrThermostat,
    Dynamics, DynamicsResult, DynamicsStep, DynamicsStopReason, EulerIntegrator, Integrator,
    LangevinThermostat, LeapfrogIntegrator, NoseHooverThermostat, NoseThermostat,
    ParrinelloRahmanBarostat, Thermostat, TrajectoryOptions, TrajectoryWriter,
    VelocityVerletIntegrator,
};

use crate::bind_atoms::PyAtoms;
use crate::bind_forcefield::PyConstraints;
use crate::bind_io::{PyMolecularDynamicsParameters, PySimulationParameters};
use crate::bind_optimize::merge_value_kwargs;
use crate::helpers::{
    kwargs_to_value, mat3_to_array, py_to_value, stash_py_err, take_stashed_py_err, to_py_err,
    value_to_py, vec_to_array1,
};

#[pyclass(name = "DynamicsStopReason", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyDynamicsStopReason {
    #[pyo3(name = "completed")]
    Completed = 0,
    #[pyo3(name = "interrupted")]
    Interrupted = 1,
    #[pyo3(name = "unstable")]
    Unstable = 2,
}

impl From<DynamicsStopReason> for PyDynamicsStopReason {
    fn from(r: DynamicsStopReason) -> Self {
        match r {
            DynamicsStopReason::Completed => Self::Completed,
            DynamicsStopReason::Interrupted => Self::Interrupted,
            DynamicsStopReason::Unstable => Self::Unstable,
        }
    }
}

#[pyclass(name = "DynamicsStep", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyDynamicsStep {
    pub inner: DynamicsStep,
}

#[pymethods]
impl PyDynamicsStep {
    #[getter]
    fn step(&self) -> i32 {
        self.inner.step
    }
    #[getter]
    fn time(&self) -> f64 {
        self.inner.time
    }
    #[getter]
    fn potential_energy(&self) -> f64 {
        self.inner.potential_energy
    }
    #[getter]
    fn kinetic_energy(&self) -> f64 {
        self.inner.kinetic_energy
    }
    #[getter]
    fn total_energy(&self) -> f64 {
        self.inner.total_energy
    }
    #[getter]
    fn conserved_energy(&self) -> f64 {
        self.inner.conserved_energy
    }
    #[getter]
    fn temperature(&self) -> f64 {
        self.inner.temperature
    }
    #[getter]
    fn pressure(&self) -> f64 {
        self.inner.pressure
    }
    #[getter]
    fn volume(&self) -> f64 {
        self.inner.volume
    }

    fn __repr__(&self) -> String {
        format!(
            "DynamicsStep(step={}, time={:.1} fs, T={:.1} K, E={:.6} eV)",
            self.inner.step, self.inner.time, self.inner.temperature, self.inner.total_energy
        )
    }
}

#[pyclass(name = "DynamicsResult", from_py_object)]
#[derive(Clone)]
pub struct PyDynamicsResult {
    pub inner: DynamicsResult,
}

#[pymethods]
impl PyDynamicsResult {
    #[getter]
    fn reason(&self) -> PyDynamicsStopReason {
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
    fn time(&self) -> f64 {
        self.inner.time
    }
    #[getter]
    fn message(&self) -> &str {
        &self.inner.message
    }
    #[getter]
    fn history(&self) -> Vec<PyDynamicsStep> {
        self.inner
            .history
            .iter()
            .copied()
            .map(|inner| PyDynamicsStep { inner })
            .collect()
    }
    #[getter]
    fn completed(&self) -> bool {
        self.inner.reason == DynamicsStopReason::Completed
    }

    fn energy_drift_per_atom(&self, natoms: usize) -> f64 {
        self.inner.energy_drift_per_atom(natoms)
    }

    fn __bool__(&self) -> bool {
        self.inner.reason == DynamicsStopReason::Completed
    }

    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

// ---------------------------------------------------------------------------
// Integrators
// ---------------------------------------------------------------------------

#[pyclass(name = "Integrator", subclass, from_py_object)]
#[derive(Clone)]
pub struct PyIntegrator {
    pub inner: Arc<Mutex<dyn Integrator>>,
}

impl PyIntegrator {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, dyn Integrator + 'static>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("integrator mutex poisoned"))
    }
}

pub fn integrator_arc_to_py(
    py: Python<'_>,
    int: Arc<Mutex<dyn Integrator>>,
) -> PyResult<Py<PyAny>> {
    enum Kind {
        Euler,
        Verlet,
        Leapfrog,
        Base,
    }
    let kind = {
        let guard = int
            .lock()
            .map_err(|_| PyRuntimeError::new_err("integrator mutex poisoned"))?;
        let any = guard.as_any();
        if any.is::<EulerIntegrator>() {
            Kind::Euler
        } else if any.is::<VelocityVerletIntegrator>() {
            Kind::Verlet
        } else if any.is::<LeapfrogIntegrator>() {
            Kind::Leapfrog
        } else {
            Kind::Base
        }
    };
    let base = PyIntegrator { inner: int };
    match kind {
        Kind::Euler => Ok(Bound::new(py, PyClassInitializer::from(base).add_subclass(PyEuler))?
            .into_any()
            .unbind()),
        Kind::Verlet => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyVelocityVerlet))?
                .into_any()
                .unbind(),
        ),
        Kind::Leapfrog => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyLeapfrog))?
                .into_any()
                .unbind(),
        ),
        Kind::Base => Ok(Bound::new(py, base)?.into_any().unbind()),
    }
}

#[pymethods]
impl PyIntegrator {
    #[getter]
    fn name(&self) -> PyResult<String> {
        Ok(self.lock()?.name().to_string())
    }
    #[getter]
    fn is_symplectic(&self) -> PyResult<bool> {
        Ok(self.lock()?.is_symplectic())
    }
    fn __repr__(&self) -> PyResult<String> {
        Ok(self.lock()?.to_string_repr())
    }
}

#[pyclass(name = "Euler", extends = PyIntegrator)]
pub struct PyEuler;

#[pymethods]
impl PyEuler {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyIntegrator {
            inner: Arc::new(Mutex::new(EulerIntegrator)),
        })
        .add_subclass(Self)
    }
}

#[pyclass(name = "VelocityVerlet", extends = PyIntegrator)]
pub struct PyVelocityVerlet;

#[pymethods]
impl PyVelocityVerlet {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyIntegrator {
            inner: Arc::new(Mutex::new(VelocityVerletIntegrator)),
        })
        .add_subclass(Self)
    }
}

#[pyclass(name = "Leapfrog", extends = PyIntegrator)]
pub struct PyLeapfrog;

#[pymethods]
impl PyLeapfrog {
    #[new]
    fn new() -> PyClassInitializer<Self> {
        PyClassInitializer::from(PyIntegrator {
            inner: Arc::new(Mutex::new(LeapfrogIntegrator::default())),
        })
        .add_subclass(Self)
    }
}

#[pyfunction]
fn make_integrator(py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
    let int = core_make_integrator(name).map_err(to_py_err)?;
    integrator_arc_to_py(py, int)
}

#[pyfunction]
fn integrator_names() -> Vec<String> {
    core_integrator_names()
}

// ---------------------------------------------------------------------------
// Thermostats
// ---------------------------------------------------------------------------

#[pyclass(name = "Thermostat", subclass, from_py_object)]
#[derive(Clone)]
pub struct PyThermostat {
    pub inner: Arc<Mutex<dyn Thermostat>>,
}

impl PyThermostat {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, dyn Thermostat + 'static>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("thermostat mutex poisoned"))
    }
}

pub fn thermostat_arc_to_py(py: Python<'_>, th: Arc<Mutex<dyn Thermostat>>) -> PyResult<Py<PyAny>> {
    enum Kind {
        Berendsen,
        Csvr,
        Langevin,
        Nose,
        NoseHoover,
        Base,
    }
    let kind = {
        let guard = th
            .lock()
            .map_err(|_| PyRuntimeError::new_err("thermostat mutex poisoned"))?;
        let any = guard.as_any();
        if any.is::<BerendsenThermostat>() {
            Kind::Berendsen
        } else if any.is::<CsvrThermostat>() {
            Kind::Csvr
        } else if any.is::<LangevinThermostat>() {
            Kind::Langevin
        } else if any.is::<NoseThermostat>() {
            Kind::Nose
        } else if any.is::<NoseHooverThermostat>() {
            Kind::NoseHoover
        } else {
            Kind::Base
        }
    };
    let base = PyThermostat { inner: th };
    match kind {
        Kind::Berendsen => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyBerendsenThermostat))?
                .into_any()
                .unbind(),
        ),
        Kind::Csvr => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyCSVR))?
                .into_any()
                .unbind(),
        ),
        Kind::Langevin => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyLangevin))?
                .into_any()
                .unbind(),
        ),
        Kind::Nose => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyNose))?
                .into_any()
                .unbind(),
        ),
        Kind::NoseHoover => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyNoseHoover))?
                .into_any()
                .unbind(),
        ),
        Kind::Base => Ok(Bound::new(py, base)?.into_any().unbind()),
    }
}

#[pymethods]
impl PyThermostat {
    #[getter]
    fn name(&self) -> PyResult<String> {
        Ok(self.lock()?.name().to_string())
    }
    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let p = self.lock()?.parameters().clone();
        value_to_py(py, &p)
    }
    #[getter]
    fn time_constant(&self) -> PyResult<f64> {
        self.lock()?.time_constant_fs().map_err(to_py_err)
    }
    #[getter]
    fn samples_canonical(&self) -> PyResult<bool> {
        Ok(self.lock()?.samples_canonical())
    }
    fn __repr__(&self) -> PyResult<String> {
        Ok(self.lock()?.to_string_repr())
    }
}

#[pyclass(name = "BerendsenThermostat", extends = PyThermostat)]
pub struct PyBerendsenThermostat;

#[pymethods]
impl PyBerendsenThermostat {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let th = BerendsenThermostat::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyThermostat {
            inner: Arc::new(Mutex::new(th)),
        })
        .add_subclass(Self))
    }
}

#[pyclass(name = "CSVR", extends = PyThermostat)]
pub struct PyCSVR;

#[pymethods]
impl PyCSVR {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let th = CsvrThermostat::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyThermostat {
            inner: Arc::new(Mutex::new(th)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn heat(slf: PyRef<'_, Self>) -> PyResult<f64> {
        let guard = slf.as_super().lock()?;
        let c = guard
            .as_any()
            .downcast_ref::<CsvrThermostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a CsvrThermostat"))?;
        Ok(c.heat())
    }
}

#[pyclass(name = "Langevin", extends = PyThermostat)]
pub struct PyLangevin;

#[pymethods]
impl PyLangevin {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let th = LangevinThermostat::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyThermostat {
            inner: Arc::new(Mutex::new(th)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn friction(slf: PyRef<'_, Self>) -> PyResult<f64> {
        let guard = slf.as_super().lock()?;
        let l = guard
            .as_any()
            .downcast_ref::<LangevinThermostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a LangevinThermostat"))?;
        l.friction().map_err(to_py_err)
    }

    #[getter]
    fn heat(slf: PyRef<'_, Self>) -> PyResult<f64> {
        let guard = slf.as_super().lock()?;
        let l = guard
            .as_any()
            .downcast_ref::<LangevinThermostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a LangevinThermostat"))?;
        Ok(l.heat())
    }
}

#[pyclass(name = "Nose", extends = PyThermostat)]
pub struct PyNose;

#[pymethods]
impl PyNose {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let th = NoseThermostat::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyThermostat {
            inner: Arc::new(Mutex::new(th)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn s(slf: PyRef<'_, Self>) -> PyResult<f64> {
        let guard = slf.as_super().lock()?;
        let n = guard
            .as_any()
            .downcast_ref::<NoseThermostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a NoseThermostat"))?;
        Ok(n.s())
    }

    #[getter]
    fn friction(slf: PyRef<'_, Self>) -> PyResult<f64> {
        let guard = slf.as_super().lock()?;
        let n = guard
            .as_any()
            .downcast_ref::<NoseThermostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a NoseThermostat"))?;
        Ok(n.friction())
    }
}

#[pyclass(name = "NoseHoover", extends = PyThermostat)]
pub struct PyNoseHoover;

#[pymethods]
impl PyNoseHoover {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let th = NoseHooverThermostat::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyThermostat {
            inner: Arc::new(Mutex::new(th)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn chain_length(slf: PyRef<'_, Self>) -> PyResult<usize> {
        let guard = slf.as_super().lock()?;
        let nh = guard
            .as_any()
            .downcast_ref::<NoseHooverThermostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a NoseHooverThermostat"))?;
        nh.chain_length().map_err(to_py_err)
    }

    #[getter]
    fn friction<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let guard = slf.as_super().lock()?;
        let nh = guard
            .as_any()
            .downcast_ref::<NoseHooverThermostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a NoseHooverThermostat"))?;
        Ok(vec_to_array1(py, nh.friction().to_vec()))
    }
}

#[pyfunction]
#[pyo3(signature = (name, parameters=None))]
fn make_thermostat(
    py: Python<'_>,
    name: &str,
    parameters: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let params = match parameters.filter(|o| !o.is_none()) {
        Some(p) => py_to_value(p)?,
        None => Value::default(),
    };
    match core_make_thermostat(name, params).map_err(to_py_err)? {
        Some(th) => thermostat_arc_to_py(py, th),
        None => Ok(py.None()),
    }
}

#[pyfunction]
fn thermostat_names() -> Vec<String> {
    core_thermostat_names()
}

// ---------------------------------------------------------------------------
// Barostats
// ---------------------------------------------------------------------------

#[pyclass(name = "Barostat", subclass, from_py_object)]
#[derive(Clone)]
pub struct PyBarostat {
    pub inner: Arc<Mutex<dyn Barostat>>,
}

impl PyBarostat {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, dyn Barostat + 'static>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("barostat mutex poisoned"))
    }
}

pub fn barostat_arc_to_py(py: Python<'_>, bar: Arc<Mutex<dyn Barostat>>) -> PyResult<Py<PyAny>> {
    enum Kind {
        Berendsen,
        CRescale,
        ParrinelloRahman,
        Base,
    }
    let kind = {
        let guard = bar
            .lock()
            .map_err(|_| PyRuntimeError::new_err("barostat mutex poisoned"))?;
        let any = guard.as_any();
        if any.is::<BerendsenBarostat>() {
            Kind::Berendsen
        } else if any.is::<CRescaleBarostat>() {
            Kind::CRescale
        } else if any.is::<ParrinelloRahmanBarostat>() {
            Kind::ParrinelloRahman
        } else {
            Kind::Base
        }
    };
    let base = PyBarostat { inner: bar };
    match kind {
        Kind::Berendsen => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyBerendsenBarostat))?
                .into_any()
                .unbind(),
        ),
        Kind::CRescale => Ok(
            Bound::new(py, PyClassInitializer::from(base).add_subclass(PyCRescale))?
                .into_any()
                .unbind(),
        ),
        Kind::ParrinelloRahman => Ok(Bound::new(
            py,
            PyClassInitializer::from(base).add_subclass(PyParrinelloRahman),
        )?
        .into_any()
        .unbind()),
        Kind::Base => Ok(Bound::new(py, base)?.into_any().unbind()),
    }
}

#[pymethods]
impl PyBarostat {
    #[getter]
    fn name(&self) -> PyResult<String> {
        Ok(self.lock()?.name().to_string())
    }
    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let p = self.lock()?.parameters().clone();
        value_to_py(py, &p)
    }
    #[getter]
    fn time_constant(&self) -> PyResult<f64> {
        self.lock()?.time_constant_fs().map_err(to_py_err)
    }
    #[getter]
    fn is_isotropic(&self) -> PyResult<bool> {
        self.lock()?.is_isotropic().map_err(to_py_err)
    }
    #[getter]
    fn samples_isobaric(&self) -> PyResult<bool> {
        Ok(self.lock()?.samples_isobaric())
    }
    fn __repr__(&self) -> PyResult<String> {
        Ok(self.lock()?.to_string_repr())
    }
}

#[pyclass(name = "BerendsenBarostat", extends = PyBarostat)]
pub struct PyBerendsenBarostat;

#[pymethods]
impl PyBerendsenBarostat {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let b = BerendsenBarostat::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyBarostat {
            inner: Arc::new(Mutex::new(b)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn compressibility(slf: PyRef<'_, Self>) -> PyResult<f64> {
        let guard = slf.as_super().lock()?;
        let b = guard
            .as_any()
            .downcast_ref::<BerendsenBarostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a BerendsenBarostat"))?;
        b.compressibility().map_err(to_py_err)
    }
}

#[pyclass(name = "CRescale", extends = PyBarostat)]
pub struct PyCRescale;

#[pymethods]
impl PyCRescale {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let b = CRescaleBarostat::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyBarostat {
            inner: Arc::new(Mutex::new(b)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn compressibility(slf: PyRef<'_, Self>) -> PyResult<f64> {
        let guard = slf.as_super().lock()?;
        let b = guard
            .as_any()
            .downcast_ref::<CRescaleBarostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a CRescaleBarostat"))?;
        b.compressibility().map_err(to_py_err)
    }
}

#[pyclass(name = "ParrinelloRahman", extends = PyBarostat)]
pub struct PyParrinelloRahman;

#[pymethods]
impl PyParrinelloRahman {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let b = ParrinelloRahmanBarostat::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyBarostat {
            inner: Arc::new(Mutex::new(b)),
        })
        .add_subclass(Self))
    }

    #[getter]
    fn strain_rate<'py>(
        slf: PyRef<'_, Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let guard = slf.as_super().lock()?;
        let pr = guard
            .as_any()
            .downcast_ref::<ParrinelloRahmanBarostat>()
            .ok_or_else(|| PyRuntimeError::new_err("not a ParrinelloRahmanBarostat"))?;
        Ok(mat3_to_array(py, pr.strain_rate()))
    }
}

#[pyfunction]
#[pyo3(signature = (name, parameters=None))]
fn make_barostat(
    py: Python<'_>,
    name: &str,
    parameters: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let params = match parameters.filter(|o| !o.is_none()) {
        Some(p) => py_to_value(p)?,
        None => Value::default(),
    };
    match core_make_barostat(name, params).map_err(to_py_err)? {
        Some(bar) => barostat_arc_to_py(py, bar),
        None => Ok(py.None()),
    }
}

#[pyfunction]
fn barostat_names() -> Vec<String> {
    core_barostat_names()
}

// ---------------------------------------------------------------------------
// Dynamics loop
// ---------------------------------------------------------------------------

#[pyclass(name = "Dynamics", from_py_object)]
#[derive(Clone)]
pub struct PyDynamics {
    pub inner: Arc<Mutex<Dynamics>>,
}

impl PyDynamics {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, Dynamics>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("dynamics mutex poisoned"))
    }
}

#[pymethods]
impl PyDynamics {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let params = kwargs_to_value(kwargs)?;
        let dyn_ = Dynamics::new(params).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(dyn_)),
        })
    }

    #[pyo3(signature = (atoms, steps=-1))]
    fn run(&self, py: Python<'_>, atoms: &PyAtoms, steps: i32) -> PyResult<PyDynamicsResult> {
        let dyn_arc = Arc::clone(&self.inner);
        let mut working = atoms.to_core_cloned()?;
        let res = py.detach(|| {
            let mut guard = dyn_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("dynamics mutex poisoned"))?;
            guard.run(&mut working, steps)
        });
        atoms.write_back(working)?;
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        Ok(PyDynamicsResult {
            inner: res.map_err(to_py_err)?,
        })
    }

    fn step(&self, py: Python<'_>, atoms: &PyAtoms) -> PyResult<()> {
        let dyn_arc = Arc::clone(&self.inner);
        let mut working = atoms.to_core_cloned()?;
        let res = py.detach(|| {
            let mut guard = dyn_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("dynamics mutex poisoned"))?;
            guard.step(&mut working)
        });
        atoms.write_back(working)?;
        res.map_err(to_py_err)
    }

    fn prepare(&self, py: Python<'_>, atoms: &PyAtoms) -> PyResult<()> {
        let dyn_arc = Arc::clone(&self.inner);
        let mut working = atoms.to_core_cloned()?;
        let res = py.detach(|| {
            let mut guard = dyn_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("dynamics mutex poisoned"))?;
            guard.prepare(&mut working)
        });
        atoms.write_back(working)?;
        res.map_err(to_py_err)
    }

    fn sample(&self, py: Python<'_>, atoms: &PyAtoms) -> PyResult<PyDynamicsStep> {
        let dyn_arc = Arc::clone(&self.inner);
        let mut working = atoms.to_core_cloned()?;
        let res = py.detach(|| {
            let guard = dyn_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("dynamics mutex poisoned"))?;
            guard.sample(&mut working)
        });
        atoms.write_back(working)?;
        Ok(PyDynamicsStep {
            inner: res.map_err(to_py_err)?,
        })
    }

    #[getter]
    fn integrator(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let opt = self.lock()?.integrator().cloned();
        match opt {
            Some(arc) => integrator_arc_to_py(py, arc),
            None => Ok(py.None()),
        }
    }

    #[setter]
    fn set_integrator(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let next = if value.is_none() {
            None
        } else if value.is_instance_of::<PyString>() {
            let name: String = value.extract()?;
            Some(core_make_integrator(&name).map_err(to_py_err)?)
        } else {
            let py_int: PyRef<'_, PyIntegrator> = value.extract()?;
            Some(Arc::clone(&py_int.inner))
        };
        self.lock()?.set_integrator(next);
        Ok(())
    }

    #[getter]
    fn thermostat(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let opt = self.lock()?.thermostat().cloned();
        match opt {
            Some(arc) => thermostat_arc_to_py(py, arc),
            None => Ok(py.None()),
        }
    }

    #[setter]
    fn set_thermostat(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let next = if value.is_none() {
            None
        } else if value.is_instance_of::<PyString>() {
            let name: String = value.extract()?;
            core_make_thermostat(&name, Value::default()).map_err(to_py_err)?
        } else {
            let py_th: PyRef<'_, PyThermostat> = value.extract()?;
            Some(Arc::clone(&py_th.inner))
        };
        self.lock()?.set_thermostat(next);
        Ok(())
    }

    #[getter]
    fn constraints(&self) -> PyResult<Option<PyConstraints>> {
        let opt = self.lock()?.constraints().cloned();
        Ok(opt.map(|arc| PyConstraints {
            inner: (*arc).clone(),
        }))
    }

    #[setter]
    fn set_constraints(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let next: Option<Arc<Constraints>> = if value.is_none() {
            None
        } else {
            let py_c: PyRef<'_, PyConstraints> = value.extract()?;
            Some(Arc::new(py_c.inner.clone()))
        };
        self.lock()?.set_constraints(next);
        Ok(())
    }

    #[getter]
    fn barostat(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let opt = self.lock()?.barostat().cloned();
        match opt {
            Some(arc) => barostat_arc_to_py(py, arc),
            None => Ok(py.None()),
        }
    }

    #[setter]
    fn set_barostat(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let next = if value.is_none() {
            None
        } else if value.is_instance_of::<PyString>() {
            let name: String = value.extract()?;
            core_make_barostat(&name, Value::default()).map_err(to_py_err)?
        } else {
            let py_b: PyRef<'_, PyBarostat> = value.extract()?;
            Some(Arc::clone(&py_b.inner))
        };
        self.lock()?.set_barostat(next);
        Ok(())
    }

    #[getter]
    fn ensemble(&self) -> PyResult<&'static str> {
        Ok(self.lock()?.ensemble())
    }

    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let p = self.lock()?.parameters().clone();
        value_to_py(py, &p)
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

    #[getter]
    fn timestep(&self) -> PyResult<f64> {
        self.lock()?.timestep_fs().map_err(to_py_err)
    }
    #[getter]
    fn temperature(&self) -> PyResult<f64> {
        self.lock()?.temperature().map_err(to_py_err)
    }
    #[getter]
    fn pressure(&self) -> PyResult<f64> {
        self.lock()?.pressure().map_err(to_py_err)
    }
    #[getter]
    fn time(&self) -> PyResult<f64> {
        Ok(self.lock()?.time_fs())
    }

    #[pyo3(signature = (callback, interval=1))]
    fn attach(&self, callback: Py<PyAny>, interval: i32) -> PyResult<()> {
        self.lock()?
            .attach(
                Box::new(move |atoms: &Atoms, step: &DynamicsStep| {
                    Python::attach(|py| {
                        let py_atoms = PyAtoms::from_core(atoms.clone());
                        let py_step = PyDynamicsStep { inner: *step };
                        match callback.bind(py).call1((py_atoms, py_step)) {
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
                }),
                interval,
            )
            .map_err(to_py_err)
    }

    fn clear_callbacks(&self) -> PyResult<()> {
        self.lock()?.clear_callbacks();
        Ok(())
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(self.lock()?.to_string_repr())
    }
}

#[pyfunction]
#[pyo3(signature = (source=None, **kwargs))]
fn make_dynamics(
    source: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyDynamics> {
    let settings = kwargs_to_value(kwargs)?;
    if let Some(src) = source.filter(|o| !o.is_none()) {
        if let Ok(md_spec) = src.extract::<PyRef<'_, PyMolecularDynamicsParameters>>() {
            let mut spec: MolecularDynamicsParameters = md_spec.inner.clone();
            spec.parameters = merge_value_kwargs(spec.parameters, kwargs)?;
            let dyn_ = make_dynamics_from_spec(&spec).map_err(to_py_err)?;
            return Ok(PyDynamics {
                inner: Arc::new(Mutex::new(dyn_)),
            });
        }
        if let Ok(sim_spec) = src.extract::<PyRef<'_, PySimulationParameters>>() {
            let mut sim: SimulationParameters = sim_spec.inner.clone();
            sim.md.parameters = merge_value_kwargs(sim.md.parameters, kwargs)?;
            let dyn_ = make_dynamics_from_simulation(&sim).map_err(to_py_err)?;
            return Ok(PyDynamics {
                inner: Arc::new(Mutex::new(dyn_)),
            });
        }
        let base = py_to_value(src)?;
        let merged = merge_value_kwargs(base, kwargs)?;
        let dyn_ = core_make_dynamics(merged).map_err(to_py_err)?;
        return Ok(PyDynamics {
            inner: Arc::new(Mutex::new(dyn_)),
        });
    }
    let dyn_ = core_make_dynamics(settings).map_err(to_py_err)?;
    Ok(PyDynamics {
        inner: Arc::new(Mutex::new(dyn_)),
    })
}

#[pyfunction]
#[pyo3(signature = (atoms, steps, **kwargs))]
pub fn run_md(
    py: Python<'_>,
    atoms: &PyAtoms,
    steps: i32,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyDynamicsResult> {
    let params = kwargs_to_value(kwargs)?;
    let mut dyn_ = Dynamics::new(params).map_err(to_py_err)?;
    let mut working = atoms.to_core_cloned()?;
    let res = py.detach(|| dyn_.run(&mut working, steps));
    atoms.write_back(working)?;
    if let Some(err) = take_stashed_py_err() {
        return Err(err);
    }
    Ok(PyDynamicsResult {
        inner: res.map_err(to_py_err)?,
    })
}

// ---------------------------------------------------------------------------
// Velocities & observables
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (atoms, temperature, seed=0, remove_center_of_mass=true, exact=true))]
fn maxwell_boltzmann(
    atoms: &PyAtoms,
    temperature: f64,
    seed: i64,
    remove_center_of_mass: bool,
    exact: bool,
) -> PyResult<()> {
    atoms.with_atoms_mut(|a| {
        set_maxwell_boltzmann_velocities(a, temperature, seed, remove_center_of_mass, exact)
            .map_err(to_py_err)
    })?
}

#[pyfunction]
fn rescale_to_temperature(
    atoms: &PyAtoms,
    temperature: f64,
    degrees_of_freedom: i32,
) -> PyResult<()> {
    atoms.with_atoms_mut(|a| core_rescale_to_temperature(a, temperature, degrees_of_freedom))
}

#[pyfunction]
#[pyo3(signature = (atoms, remove_center_of_mass=true))]
fn momentum_degrees_of_freedom(atoms: &PyAtoms, remove_center_of_mass: bool) -> PyResult<i32> {
    atoms.with_atoms(|a| core_momentum_degrees_of_freedom(a, remove_center_of_mass))
}

#[pyfunction]
fn kinetic_stress<'py>(py: Python<'py>, atoms: &PyAtoms) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let m = atoms.with_atoms(core_kinetic_stress)?;
    Ok(mat3_to_array(py, &m))
}

#[pyfunction]
fn total_stress<'py>(py: Python<'py>, atoms: &PyAtoms) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut working = atoms.to_core_cloned()?;
    let res = py.detach(|| core_total_stress(&mut working));
    atoms.write_back(working)?;
    let m = res.map_err(to_py_err)?;
    Ok(mat3_to_array(py, &m))
}

#[pyfunction]
fn instantaneous_pressure(py: Python<'_>, atoms: &PyAtoms) -> PyResult<f64> {
    let mut working = atoms.to_core_cloned()?;
    let res = py.detach(|| core_instantaneous_pressure(&mut working));
    atoms.write_back(working)?;
    res.map_err(to_py_err)
}

// ---------------------------------------------------------------------------
// TrajectoryWriter
// ---------------------------------------------------------------------------

#[pyclass(name = "TrajectoryWriter")]
pub struct PyTrajectoryWriter {
    pub inner: Mutex<TrajectoryWriter>,
}

#[pymethods]
impl PyTrajectoryWriter {
    #[new]
    #[pyo3(signature = (path, interval=1, velocities=true, forces=true, append=false))]
    fn new(
        path: String,
        interval: i32,
        velocities: bool,
        forces: bool,
        append: bool,
    ) -> PyResult<Self> {
        let options = TrajectoryOptions {
            interval,
            positions: true,
            velocities,
            forces,
            append,
        };
        let writer = TrajectoryWriter::new(path, options).map_err(to_py_err)?;
        Ok(Self {
            inner: Mutex::new(writer),
        })
    }

    fn write(&self, atoms: &PyAtoms, step: &PyDynamicsStep) -> PyResult<()> {
        let snapshot = atoms.to_core_cloned()?;
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("trajectory writer mutex poisoned"))?;
        guard.write(&snapshot, &step.inner).map_err(to_py_err)
    }

    #[getter]
    fn frames_written(&self) -> PyResult<i32> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("trajectory writer mutex poisoned"))?;
        Ok(guard.frames_written())
    }

    #[getter]
    fn path(&self) -> PyResult<String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("trajectory writer mutex poisoned"))?;
        Ok(guard.path().to_string_lossy().into_owned())
    }
}

pub fn run_atoms_md(
    py: Python<'_>,
    atoms: &PyAtoms,
    steps: i32,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyDynamicsResult> {
    run_md(py, atoms, steps, kwargs)
}

pub fn run_deck_make_dynamics(
    sim_orig: &SimulationParameters,
    overrides: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyDynamics> {
    let mut sim = sim_orig.clone();
    sim.md.parameters = merge_value_kwargs(sim.md.parameters, overrides)?;
    let dyn_ = make_dynamics_from_simulation(&sim).map_err(to_py_err)?;
    Ok(PyDynamics {
        inner: Arc::new(Mutex::new(dyn_)),
    })
}

// ---------------------------------------------------------------------------
// Enhanced Sampling & BiasCalculator bindings
// ---------------------------------------------------------------------------

#[pyclass(name = "CollectiveVariable", from_py_object)]
#[derive(Clone)]
pub struct PyCollectiveVariable {
    inner: fastatoms_core::md::enhanced::CollectiveVariable,
}

#[pymethods]
impl PyCollectiveVariable {
    #[staticmethod]
    fn distance(i: usize, j: usize) -> Self {
        Self {
            inner: fastatoms_core::md::enhanced::CollectiveVariable::Distance { i, j },
        }
    }

    #[staticmethod]
    fn bond_angle(i: usize, j: usize, k: usize) -> Self {
        Self {
            inner: fastatoms_core::md::enhanced::CollectiveVariable::BondAngle { i, j, k },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (i, targets, r0, n=6, m=12))]
    fn coordination(i: usize, targets: Vec<usize>, r0: f64, n: u32, m: u32) -> Self {
        Self {
            inner: fastatoms_core::md::enhanced::CollectiveVariable::Coordination {
                i,
                targets,
                r0,
                n,
                m,
            },
        }
    }

    fn evaluate<'py>(&self, py: Python<'py>, atoms: &PyAtoms) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
        let snap = atoms.to_core_cloned()?;
        let (val, grads) = self.inner.evaluate(&snap).map_err(to_py_err)?;
        let mut flat = vec![0.0; 3 * snap.size()];
        for (idx, g) in grads {
            flat[3 * idx] += g.x;
            flat[3 * idx + 1] += g.y;
            flat[3 * idx + 2] += g.z;
        }
        Ok((val, crate::helpers::vec_to_array2(py, flat, snap.size(), 3)?))
    }
}

#[pyclass(name = "UmbrellaBias", from_py_object)]
#[derive(Clone)]
pub struct PyUmbrellaBias {
    inner: Arc<Mutex<fastatoms_core::md::enhanced::UmbrellaBias>>,
}

#[pymethods]
impl PyUmbrellaBias {
    #[new]
    fn new(cv: &PyCollectiveVariable, target: f64, spring_k: f64) -> Self {
        Self {
            inner: Arc::new(Mutex::new(fastatoms_core::md::enhanced::UmbrellaBias::new(
                cv.inner.clone(),
                target,
                spring_k,
            ))),
        }
    }

    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        atoms: &PyAtoms,
    ) -> PyResult<(f64, f64, Bound<'py, PyArray2<f64>>)> {
        let snap = atoms.to_core_cloned()?;
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("umbrella mutex poisoned"))?;
        let (s, e, f) = guard.evaluate(&snap).map_err(to_py_err)?;
        Ok((s, e, crate::helpers::vec_to_array2(py, f, snap.size(), 3)?))
    }
}

#[pyclass(name = "MetadynamicsBias", from_py_object)]
#[derive(Clone)]
pub struct PyMetadynamicsBias {
    inner: Arc<Mutex<fastatoms_core::md::enhanced::MetadynamicsBias>>,
}

#[pymethods]
impl PyMetadynamicsBias {
    #[new]
    #[pyo3(signature = (cv, hill_height_ev, hill_width, stride=1, temperature_k=300.0, bias_factor=None))]
    fn new(
        cv: &PyCollectiveVariable,
        hill_height_ev: f64,
        hill_width: f64,
        stride: usize,
        temperature_k: f64,
        bias_factor: Option<f64>,
    ) -> PyResult<Self> {
        let mut meta = fastatoms_core::md::enhanced::MetadynamicsBias::new(
            cv.inner.clone(),
            hill_height_ev,
            hill_width,
            stride,
            temperature_k,
        );
        if let Some(gamma) = bias_factor {
            meta = meta.well_tempered(gamma).map_err(to_py_err)?;
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(meta)),
        })
    }

    fn deposit(&self, s: f64) -> PyResult<(f64, f64, f64)> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("metadynamics mutex poisoned"))?;
        let h = guard.deposit(s);
        Ok((h.center, h.height_ev, h.width))
    }

    fn potential_and_deriv(&self, s: f64) -> PyResult<(f64, f64)> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("metadynamics mutex poisoned"))?;
        Ok(guard.potential_and_deriv(s))
    }

    #[getter]
    fn hill_count(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("metadynamics mutex poisoned"))?;
        Ok(guard.hills.len())
    }
}

#[pyfunction]
#[pyo3(signature = (windows, temperature_k, bins, s_min, s_max, max_iters=500, tolerance=1e-6))]
fn wham_1d<'py>(
    py: Python<'py>,
    windows: Vec<(PyRef<'py, PyUmbrellaBias>, Vec<f64>)>,
    temperature_k: f64,
    bins: usize,
    s_min: f64,
    s_max: f64,
    max_iters: usize,
    tolerance: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let mut owned: Vec<(fastatoms_core::md::enhanced::UmbrellaBias, Vec<f64>)> =
        Vec::with_capacity(windows.len());
    for (bias, samples) in windows {
        let guard = bias
            .inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("umbrella mutex poisoned"))?;
        owned.push((guard.clone(), samples));
    }
    let refs: Vec<(fastatoms_core::md::enhanced::UmbrellaBias, &[f64])> = owned
        .iter()
        .map(|(b, s)| (b.clone(), s.as_slice()))
        .collect();
    let (centers, fes) = fastatoms_core::md::enhanced::wham_1d(
        &refs,
        temperature_k,
        bins,
        s_min,
        s_max,
        max_iters,
        tolerance,
    )
    .map_err(to_py_err)?;
    Ok((vec_to_array1(py, centers), vec_to_array1(py, fes)))
}

#[pyclass(name = "BiasCalculator", extends = crate::bind_calculators::PyCalculator)]
pub struct PyBiasCalculator;

#[pymethods]
impl PyBiasCalculator {
    #[new]
    fn new(
        py: Python<'_>,
        base: &Bound<'_, PyAny>,
        biases: &Bound<'_, PyAny>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let base_arc = crate::bind_calculators::calculator_from_py(py, base)?;
        let mut bias_arcs: Vec<Arc<Mutex<dyn fastatoms_core::calculators::bias::BiasPotential>>> =
            Vec::new();
        for item in biases.try_iter()? {
            let obj = item?;
            if let Ok(u) = obj.extract::<PyRef<'_, PyUmbrellaBias>>() {
                bias_arcs.push(u.inner.clone());
            } else if let Ok(m) = obj.extract::<PyRef<'_, PyMetadynamicsBias>>() {
                bias_arcs.push(m.inner.clone());
            } else {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "BiasCalculator: biases must be UmbrellaBias or MetadynamicsBias instances",
                ));
            }
        }
        let calc = fastatoms_core::calculators::bias::BiasCalculator::new(base_arc, bias_arcs);
        Ok(
            PyClassInitializer::from(crate::bind_calculators::PyCalculator::from_builtin(calc))
                .add_subclass(Self),
        )
    }
}

#[pyclass(name = "SpinHamiltonian")]
pub struct PySpinHamiltonian {
    inner: fastatoms_core::md::spin::SpinHamiltonian,
}

#[pymethods]
impl PySpinHamiltonian {
    #[new]
    #[pyo3(signature = (moments_mub, anisotropy_ev=None, anisotropy_axis=None, external_field_t=None))]
    fn new(
        moments_mub: Vec<f64>,
        anisotropy_ev: Option<Vec<f64>>,
        anisotropy_axis: Option<[f64; 3]>,
        external_field_t: Option<[f64; 3]>,
    ) -> PyResult<Self> {
        let n = moments_mub.len();
        let mut ham = fastatoms_core::md::spin::SpinHamiltonian::new(n, moments_mub)
            .map_err(to_py_err)?;
        if let Some(k) = anisotropy_ev {
            if k.len() != n {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "anisotropy_ev length must equal number of spins",
                ));
            }
            ham.anisotropy_ev = k;
        }
        if let Some(ax) = anisotropy_axis {
            ham.anisotropy_axis = fastatoms_core::core::vec3::Vec3::new(ax[0], ax[1], ax[2]);
        }
        if let Some(b) = external_field_t {
            ham.external_field_t = fastatoms_core::core::vec3::Vec3::new(b[0], b[1], b[2]);
        }
        Ok(Self { inner: ham })
    }

    #[pyo3(signature = (i, j, j_ev, dmi_ev=None))]
    fn add_pair(&mut self, i: usize, j: usize, j_ev: f64, dmi_ev: Option<[f64; 3]>) {
        let dmi = dmi_ev
            .map(|d| fastatoms_core::core::vec3::Vec3::new(d[0], d[1], d[2]))
            .unwrap_or_default();
        self.inner.pairs.push(fastatoms_core::md::spin::ExchangePair {
            i,
            j,
            j_ev,
            dmi_ev: dmi,
        });
    }

    fn energy_and_fields<'py>(
        &self,
        py: Python<'py>,
        spins: &Bound<'_, PyAny>,
    ) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
        let n = self.inner.n_spins;
        let flat = crate::helpers::as_flat_doubles(spins, n, 3, "spins")?;
        let vecs: Vec<_> = flat
            .chunks_exact(3)
            .map(|c| fastatoms_core::core::vec3::Vec3::new(c[0], c[1], c[2]))
            .collect();
        let (e, h) = self.inner.energy_and_fields(&vecs).map_err(to_py_err)?;
        let mut h_flat = Vec::with_capacity(3 * n);
        for v in h {
            h_flat.push(v.x);
            h_flat.push(v.y);
            h_flat.push(v.z);
        }
        Ok((e, crate::helpers::vec_to_array2(py, h_flat, n, 3)?))
    }

    #[pyo3(signature = (spins, dt_fs, steps=1, gilbert_alpha=0.05))]
    fn run_llg<'py>(
        &self,
        py: Python<'py>,
        spins: &Bound<'_, PyAny>,
        dt_fs: f64,
        steps: usize,
        gilbert_alpha: f64,
    ) -> PyResult<(f64, Bound<'py, PyArray2<f64>>)> {
        let n = self.inner.n_spins;
        let flat = crate::helpers::as_flat_doubles(spins, n, 3, "spins")?;
        let mut vecs: Vec<_> = flat
            .chunks_exact(3)
            .map(|c| fastatoms_core::core::vec3::Vec3::new(c[0], c[1], c[2]).normalized())
            .collect();
        let ham = self.inner.clone();
        let (energy, final_vecs) = py
            .detach(move || {
                let mut e = ham.energy_and_fields(&vecs)?.0;
                for _ in 0..steps {
                    e = fastatoms_core::md::spin::step_llg(&ham, &mut vecs, dt_fs, gilbert_alpha)?;
                }
                Ok::<_, fastatoms_core::error::FastAtomsError>((e, vecs))
            })
            .map_err(to_py_err)?;
        let mut out_flat = Vec::with_capacity(3 * n);
        for v in final_vecs {
            out_flat.push(v.x);
            out_flat.push(v.y);
            out_flat.push(v.z);
        }
        Ok((energy, crate::helpers::vec_to_array2(py, out_flat, n, 3)?))
    }

    #[pyo3(signature = (initial, final_spins, n_images=7, spring_ev=0.1, climbing=true, fmax_ev=1e-5, max_steps=1000))]
    fn run_gneb<'py>(
        &self,
        py: Python<'py>,
        initial: &Bound<'_, PyAny>,
        final_spins: &Bound<'_, PyAny>,
        n_images: usize,
        spring_ev: f64,
        climbing: bool,
        fmax_ev: f64,
        max_steps: usize,
    ) -> PyResult<Py<PyDict>> {
        let n = self.inner.n_spins;
        let f0 = crate::helpers::as_flat_doubles(initial, n, 3, "initial")?;
        let f1 = crate::helpers::as_flat_doubles(final_spins, n, 3, "final_spins")?;
        let s0: Vec<_> = f0
            .chunks_exact(3)
            .map(|c| fastatoms_core::core::vec3::Vec3::new(c[0], c[1], c[2]).normalized())
            .collect();
        let s1: Vec<_> = f1
            .chunks_exact(3)
            .map(|c| fastatoms_core::core::vec3::Vec3::new(c[0], c[1], c[2]).normalized())
            .collect();
        let ham = self.inner.clone();
        let res = py
            .detach(move || {
                fastatoms_core::md::spin::run_gneb(
                    &ham, &s0, &s1, n_images, spring_ev, climbing, fmax_ev, max_steps,
                )
            })
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("energies_ev", vec_to_array1(py, res.energies_ev))?;
        dict.set_item("reaction_coords", vec_to_array1(py, res.reaction_coords))?;
        dict.set_item("forward_barrier_ev", res.forward_barrier_ev)?;
        dict.set_item("reverse_barrier_ev", res.reverse_barrier_ev)?;
        dict.set_item("max_force_ev", res.max_force_ev)?;
        dict.set_item("steps", res.steps)?;
        dict.set_item("converged", res.converged)?;
        let imgs: PyResult<Vec<Bound<'py, PyArray2<f64>>>> = res
            .images
            .into_iter()
            .map(|frame| {
                let mut flat = Vec::with_capacity(3 * n);
                for v in frame {
                    flat.push(v.x);
                    flat.push(v.y);
                    flat.push(v.z);
                }
                crate::helpers::vec_to_array2(py, flat, n, 3)
            })
            .collect();
        dict.set_item("images", imgs?)?;
        Ok(dict.unbind())
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, bonds, timestep_fs=0.5, steps=100, gilbert_damping=0.0, spin_substeps=4, external_field_t=[0.0, 0.0, 0.0]))]
#[allow(clippy::too_many_arguments)]
fn run_coupled_spin_lattice_dynamics<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    bonds: Vec<(usize, usize, f64, f64, f64)>,
    timestep_fs: f64,
    steps: usize,
    gilbert_damping: f64,
    spin_substeps: usize,
    external_field_t: [f64; 3],
) -> PyResult<Py<PyDict>> {
    let mut working = atoms.to_core_cloned()?;
    let n = working.size();
    let bond_list: Vec<fastatoms_core::md::spin::SpinLatticeBond> = bonds
        .into_iter()
        .map(|(i, j, j0_ev, alpha_inv_a, r0_a)| fastatoms_core::md::spin::SpinLatticeBond {
            i,
            j,
            j0_ev,
            alpha_inv_a,
            r0_a,
        })
        .collect();
    let cfg = fastatoms_core::md::spin::SldConfig {
        timestep_fs,
        steps,
        gilbert_damping,
        spin_substeps,
        external_field_t: fastatoms_core::core::vec3::Vec3::new(
            external_field_t[0],
            external_field_t[1],
            external_field_t[2],
        ),
        ..Default::default()
    };
    let res = py.detach(|| {
        fastatoms_core::md::spin::run_coupled_spin_lattice_dynamics(&mut working, &bond_list, &cfg)
    });
    if let Some(err) = take_stashed_py_err() {
        return Err(err);
    }
    let out = res.map_err(to_py_err)?;
    atoms.write_back(working)?;
    let mut spins_flat = Vec::with_capacity(3 * n);
    for s in out.final_spins {
        spins_flat.extend_from_slice(&[s.x, s.y, s.z]);
    }
    let dict = PyDict::new(py);
    dict.set_item("steps", out.steps)?;
    dict.set_item("times_fs", vec_to_array1(py, out.times_fs))?;
    dict.set_item("lattice_potential_ev", vec_to_array1(py, out.lattice_potential_ev))?;
    dict.set_item("lattice_kinetic_ev", vec_to_array1(py, out.lattice_kinetic_ev))?;
    dict.set_item("spin_energy_ev", vec_to_array1(py, out.spin_energy_ev))?;
    dict.set_item("total_energy_ev", vec_to_array1(py, out.total_energy_ev))?;
    dict.set_item("final_spins", crate::helpers::vec_to_array2(py, spins_flat, n, 3)?)?;
    Ok(dict.unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDynamicsStopReason>()?;
    m.add_class::<PyDynamicsStep>()?;
    m.add_class::<PyDynamicsResult>()?;
    m.add_class::<PyIntegrator>()?;
    m.add_class::<PyEuler>()?;
    m.add_class::<PyVelocityVerlet>()?;
    m.add_class::<PyLeapfrog>()?;
    m.add_function(wrap_pyfunction!(make_integrator, m)?)?;
    m.add_function(wrap_pyfunction!(integrator_names, m)?)?;

    m.add_class::<PyThermostat>()?;
    m.add_class::<PyBerendsenThermostat>()?;
    m.add_class::<PyCSVR>()?;
    m.add_class::<PyLangevin>()?;
    m.add_class::<PyNose>()?;
    m.add_class::<PyNoseHoover>()?;
    m.add_function(wrap_pyfunction!(make_thermostat, m)?)?;
    m.add_function(wrap_pyfunction!(thermostat_names, m)?)?;

    m.add_class::<PyBarostat>()?;
    m.add_class::<PyBerendsenBarostat>()?;
    m.add_class::<PyCRescale>()?;
    m.add_class::<PyParrinelloRahman>()?;
    m.add_function(wrap_pyfunction!(make_barostat, m)?)?;
    m.add_function(wrap_pyfunction!(barostat_names, m)?)?;

    m.add_class::<PyDynamics>()?;
    m.add_function(wrap_pyfunction!(make_dynamics, m)?)?;
    m.add_function(wrap_pyfunction!(run_md, m)?)?;

    m.add_class::<PyCollectiveVariable>()?;
    m.add_class::<PyUmbrellaBias>()?;
    m.add_class::<PyMetadynamicsBias>()?;
    m.add_class::<PyBiasCalculator>()?;
    m.add_function(wrap_pyfunction!(wham_1d, m)?)?;

    m.add_function(wrap_pyfunction!(maxwell_boltzmann, m)?)?;
    m.add_function(wrap_pyfunction!(rescale_to_temperature, m)?)?;
    m.add_function(wrap_pyfunction!(momentum_degrees_of_freedom, m)?)?;
    m.add_function(wrap_pyfunction!(kinetic_stress, m)?)?;
    m.add_function(wrap_pyfunction!(total_stress, m)?)?;
    m.add_function(wrap_pyfunction!(instantaneous_pressure, m)?)?;

    m.add_class::<PyTrajectoryWriter>()?;
    m.add_class::<PySpinHamiltonian>()?;
    m.add_function(wrap_pyfunction!(run_coupled_spin_lattice_dynamics, m)?)?;
    Ok(())
}
