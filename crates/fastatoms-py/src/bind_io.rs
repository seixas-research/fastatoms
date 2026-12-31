use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice, PySliceMethods, PyString};

use fastatoms_core::calculators::registry::make_calculator_from_spec;
use fastatoms_core::calculators::single_point::attach_stored_results;
use fastatoms_core::io::extxyz::{
    extxyz_string, parse_extxyz as core_parse_extxyz,
    parse_extxyz_frames as core_parse_extxyz_frames, read_extxyz as core_read_extxyz,
    read_extxyz_frames as core_read_extxyz_frames, ExtxyzOptions,
};
use fastatoms_core::io::formats::{
    append as core_append, read as core_read, read_frames as core_read_frames, write as core_write,
    write_frames as core_write_frames,
};
use fastatoms_core::io::parameters::{
    BandParameters, CalculatorParameters, MolecularDynamicsParameters, OptimizerParameters,
    OutputParameters, PhononParameters, SimulationParameters, Task, Value,
};
use fastatoms_core::io::yaml_input::{
    atoms_from_value, parse_yaml_file as core_parse_yaml_file,
    parse_yaml_string as core_parse_yaml_string, read_yaml_file, read_yaml_string,
    simulation_from_value as core_simulation_from_value, write_yaml_file, write_yaml_string,
    InputDeck,
};

use crate::bind_atoms::PyAtoms;
use crate::bind_calculators::calculator_arc_to_py;
use crate::helpers::{py_to_value, to_py_err, value_to_py};

#[pyclass(name = "Task", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyTask {
    #[pyo3(name = "single_point")]
    SinglePoint = 0,
    #[pyo3(name = "md")]
    MolecularDynamics = 1,
    #[pyo3(name = "optimize")]
    Optimization = 2,
    #[pyo3(name = "phonon")]
    Phonon = 3,
    #[pyo3(name = "neb")]
    NEB = 4,
    #[pyo3(name = "custom")]
    Custom = 5,
}

impl From<Task> for PyTask {
    fn from(t: Task) -> Self {
        match t {
            Task::SinglePoint => Self::SinglePoint,
            Task::MolecularDynamics => Self::MolecularDynamics,
            Task::Optimization => Self::Optimization,
            Task::Phonon => Self::Phonon,
            Task::NEB => Self::NEB,
            Task::Custom => Self::Custom,
        }
    }
}

impl From<PyTask> for Task {
    fn from(t: PyTask) -> Self {
        match t {
            PyTask::SinglePoint => Task::SinglePoint,
            PyTask::MolecularDynamics => Task::MolecularDynamics,
            PyTask::Optimization => Task::Optimization,
            PyTask::Phonon => Task::Phonon,
            PyTask::NEB => Task::NEB,
            PyTask::Custom => Task::Custom,
        }
    }
}

#[pyclass(name = "CalculatorParameters", from_py_object)]
#[derive(Clone, Default)]
pub struct PyCalculatorParameters {
    pub inner: CalculatorParameters,
}

#[pymethods]
impl PyCalculatorParameters {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[setter]
    fn set_name(&mut self, value: String) {
        self.inner.name = value;
    }

    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_py(py, &self.inner.parameters)
    }

    #[setter]
    fn set_parameters(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.parameters = py_to_value(value)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("CalculatorParameters(name='{}')", self.inner.name)
    }
}

#[pyclass(name = "MolecularDynamicsParameters", from_py_object)]
#[derive(Clone, Default)]
pub struct PyMolecularDynamicsParameters {
    pub inner: MolecularDynamicsParameters,
}

#[pymethods]
impl PyMolecularDynamicsParameters {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[getter]
    fn ensemble(&self) -> &str {
        &self.inner.ensemble
    }
    #[setter]
    fn set_ensemble(&mut self, value: String) {
        self.inner.ensemble = value;
    }

    #[getter]
    fn timestep_fs(&self) -> f64 {
        self.inner.timestep_fs
    }
    #[setter]
    fn set_timestep_fs(&mut self, value: f64) {
        self.inner.timestep_fs = value;
    }

    #[getter]
    fn steps(&self) -> i64 {
        self.inner.steps
    }
    #[setter]
    fn set_steps(&mut self, value: i64) {
        self.inner.steps = value;
    }

    #[getter(temperature_K)]
    fn temperature_k(&self) -> f64 {
        self.inner.temperature_k
    }
    #[setter(temperature_K)]
    fn set_temperature_k(&mut self, value: f64) {
        self.inner.temperature_k = value;
    }

    #[getter(pressure_GPa)]
    fn pressure_gpa(&self) -> f64 {
        self.inner.pressure_gpa
    }
    #[setter(pressure_GPa)]
    fn set_pressure_gpa(&mut self, value: f64) {
        self.inner.pressure_gpa = value;
    }

    #[getter]
    fn thermostat(&self) -> &str {
        &self.inner.thermostat
    }
    #[setter]
    fn set_thermostat(&mut self, value: String) {
        self.inner.thermostat = value;
    }

    #[getter]
    fn friction(&self) -> f64 {
        self.inner.friction
    }
    #[setter]
    fn set_friction(&mut self, value: f64) {
        self.inner.friction = value;
    }

    #[getter]
    fn seed(&self) -> i64 {
        self.inner.seed
    }
    #[setter]
    fn set_seed(&mut self, value: i64) {
        self.inner.seed = value;
    }

    #[getter]
    fn initialize_velocities(&self) -> bool {
        self.inner.initialize_velocities
    }
    #[setter]
    fn set_initialize_velocities(&mut self, value: bool) {
        self.inner.initialize_velocities = value;
    }

    #[getter]
    fn timestep(&self) -> f64 {
        self.inner.timestep_internal()
    }

    fn __repr__(&self) -> String {
        format!(
            "MolecularDynamicsParameters(ensemble='{}', timestep_fs={}, steps={})",
            self.inner.ensemble, self.inner.timestep_fs, self.inner.steps
        )
    }
}

#[pyclass(name = "OptimizerParameters", from_py_object)]
#[derive(Clone, Default)]
pub struct PyOptimizerParameters {
    pub inner: OptimizerParameters,
}

#[pymethods]
impl PyOptimizerParameters {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[getter]
    fn algorithm(&self) -> &str {
        &self.inner.algorithm
    }
    #[setter]
    fn set_algorithm(&mut self, value: String) {
        self.inner.algorithm = value;
    }

    #[getter]
    fn fmax(&self) -> f64 {
        self.inner.fmax
    }
    #[setter]
    fn set_fmax(&mut self, value: f64) {
        self.inner.fmax = value;
    }

    #[getter]
    fn max_steps(&self) -> i64 {
        self.inner.max_steps
    }
    #[setter]
    fn set_max_steps(&mut self, value: i64) {
        self.inner.max_steps = value;
    }

    #[getter]
    fn relax_cell(&self) -> bool {
        self.inner.relax_cell
    }
    #[setter]
    fn set_relax_cell(&mut self, value: bool) {
        self.inner.relax_cell = value;
    }

    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_py(py, &self.inner.parameters)
    }
    #[setter]
    fn set_parameters(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.parameters = py_to_value(value)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "OptimizerParameters(algorithm='{}', fmax={})",
            self.inner.algorithm, self.inner.fmax
        )
    }
}

#[pyclass(name = "PhononParameters", from_py_object)]
#[derive(Clone, Default)]
pub struct PyPhononParameters {
    pub inner: PhononParameters,
}

#[pymethods]
impl PyPhononParameters {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[getter]
    fn supercell(&self) -> Vec<f64> {
        self.inner.supercell.clone()
    }
    #[setter]
    fn set_supercell(&mut self, value: Vec<f64>) {
        self.inner.supercell = value;
    }

    #[getter]
    fn displacement(&self) -> f64 {
        self.inner.displacement
    }
    #[setter]
    fn set_displacement(&mut self, value: f64) {
        self.inner.displacement = value;
    }

    #[getter]
    fn symmetry(&self) -> bool {
        self.inner.symmetry
    }
    #[setter]
    fn set_symmetry(&mut self, value: bool) {
        self.inner.symmetry = value;
    }

    #[getter]
    fn symmetry_tolerance(&self) -> f64 {
        self.inner.symmetry_tolerance
    }
    #[setter]
    fn set_symmetry_tolerance(&mut self, value: f64) {
        self.inner.symmetry_tolerance = value;
    }

    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_py(py, &self.inner.parameters)
    }
    #[setter]
    fn set_parameters(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.parameters = py_to_value(value)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        let sc: Vec<String> = self
            .inner
            .supercell
            .iter()
            .map(|&v| format!("{}", v as i64))
            .collect();
        format!(
            "PhononParameters(supercell=[{}], displacement={})",
            sc.join(", "),
            self.inner.displacement
        )
    }
}

#[pyclass(name = "BandParameters", from_py_object)]
#[derive(Clone, Default)]
pub struct PyBandParameters {
    pub inner: BandParameters,
}

#[pymethods]
impl PyBandParameters {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[getter]
    fn initial(&self) -> &str {
        &self.inner.initial
    }
    #[setter]
    fn set_initial(&mut self, value: String) {
        self.inner.initial = value;
    }

    #[getter]
    #[pyo3(name = "final")]
    fn final_path(&self) -> &str {
        &self.inner.final_path
    }
    #[setter]
    #[pyo3(name = "final")]
    fn set_final_path(&mut self, value: String) {
        self.inner.final_path = value;
    }

    #[getter]
    fn band(&self) -> &str {
        &self.inner.band
    }
    #[setter]
    fn set_band(&mut self, value: String) {
        self.inner.band = value;
    }

    #[getter]
    fn initial_structure(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_py(py, &self.inner.initial_structure)
    }
    #[setter]
    fn set_initial_structure(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.initial_structure = py_to_value(value)?;
        Ok(())
    }

    #[getter]
    fn final_structure(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_py(py, &self.inner.final_structure)
    }
    #[setter]
    fn set_final_structure(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.final_structure = py_to_value(value)?;
        Ok(())
    }

    #[getter]
    fn images(&self) -> i64 {
        self.inner.images
    }
    #[setter]
    fn set_images(&mut self, value: i64) {
        self.inner.images = value;
    }

    #[getter]
    fn spring_constant(&self) -> f64 {
        self.inner.spring_constant
    }
    #[setter]
    fn set_spring_constant(&mut self, value: f64) {
        self.inner.spring_constant = value;
    }

    #[getter]
    fn climbing(&self) -> bool {
        self.inner.climbing
    }
    #[setter]
    fn set_climbing(&mut self, value: bool) {
        self.inner.climbing = value;
    }

    #[getter]
    fn climb_threshold(&self) -> f64 {
        self.inner.climb_threshold
    }
    #[setter]
    fn set_climb_threshold(&mut self, value: f64) {
        self.inner.climb_threshold = value;
    }

    #[getter]
    fn tangent(&self) -> &str {
        &self.inner.tangent
    }
    #[setter]
    fn set_tangent(&mut self, value: String) {
        self.inner.tangent = value;
    }

    #[getter]
    fn variable_springs(&self) -> bool {
        self.inner.variable_springs
    }
    #[setter]
    fn set_variable_springs(&mut self, value: bool) {
        self.inner.variable_springs = value;
    }

    #[getter]
    fn spring_softening(&self) -> f64 {
        self.inner.spring_softening
    }
    #[setter]
    fn set_spring_softening(&mut self, value: f64) {
        self.inner.spring_softening = value;
    }

    #[getter]
    fn minimum_image(&self) -> bool {
        self.inner.minimum_image
    }
    #[setter]
    fn set_minimum_image(&mut self, value: bool) {
        self.inner.minimum_image = value;
    }

    #[getter]
    fn fixed_atoms(&self) -> Vec<i64> {
        self.inner.fixed_atoms.clone()
    }
    #[setter]
    fn set_fixed_atoms(&mut self, value: Vec<i64>) {
        self.inner.fixed_atoms = value;
    }

    #[getter]
    fn automatic(&self) -> bool {
        self.inner.automatic
    }
    #[setter]
    fn set_automatic(&mut self, value: bool) {
        self.inner.automatic = value;
    }

    #[getter]
    fn max_images(&self) -> i64 {
        self.inner.max_images
    }
    #[setter]
    fn set_max_images(&mut self, value: i64) {
        self.inner.max_images = value;
    }

    #[getter]
    fn coarse_fmax(&self) -> f64 {
        self.inner.coarse_fmax
    }
    #[setter]
    fn set_coarse_fmax(&mut self, value: f64) {
        self.inner.coarse_fmax = value;
    }

    #[getter]
    fn insert(&self) -> &str {
        &self.inner.insert
    }
    #[setter]
    fn set_insert(&mut self, value: String) {
        self.inner.insert = value;
    }

    #[getter]
    fn prune(&self) -> bool {
        self.inner.prune
    }
    #[setter]
    fn set_prune(&mut self, value: bool) {
        self.inner.prune = value;
    }

    #[getter]
    fn prune_tolerance(&self) -> f64 {
        self.inner.prune_tolerance
    }
    #[setter]
    fn set_prune_tolerance(&mut self, value: f64) {
        self.inner.prune_tolerance = value;
    }

    #[getter]
    fn redistribute(&self) -> bool {
        self.inner.redistribute
    }
    #[setter]
    fn set_redistribute(&mut self, value: bool) {
        self.inner.redistribute = value;
    }

    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_py(py, &self.inner.parameters)
    }
    #[setter]
    fn set_parameters(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.parameters = py_to_value(value)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "BandParameters(images={}, climbing={})",
            self.inner.images,
            if self.inner.climbing { "True" } else { "False" }
        )
    }
}

#[pyclass(name = "OutputParameters", from_py_object)]
#[derive(Clone, Default)]
pub struct PyOutputParameters {
    pub inner: OutputParameters,
}

#[pymethods]
impl PyOutputParameters {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[getter]
    fn trajectory(&self) -> &str {
        &self.inner.trajectory
    }
    #[setter]
    fn set_trajectory(&mut self, value: String) {
        self.inner.trajectory = value;
    }

    #[getter]
    fn log(&self) -> &str {
        &self.inner.log
    }
    #[setter]
    fn set_log(&mut self, value: String) {
        self.inner.log = value;
    }

    #[getter]
    fn interval(&self) -> i64 {
        self.inner.interval
    }
    #[setter]
    fn set_interval(&mut self, value: i64) {
        self.inner.interval = value;
    }

    fn __repr__(&self) -> String {
        format!(
            "OutputParameters(trajectory='{}', interval={})",
            self.inner.trajectory, self.inner.interval
        )
    }
}

#[pyclass(name = "SimulationParameters", from_py_object)]
#[derive(Clone, Default)]
pub struct PySimulationParameters {
    pub inner: SimulationParameters,
}

#[pymethods]
impl PySimulationParameters {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    #[getter]
    fn task(&self) -> PyTask {
        self.inner.task.into()
    }
    #[setter]
    fn set_task(&mut self, value: PyTask) {
        self.inner.task = value.into();
    }

    #[getter]
    fn task_name(&self) -> &str {
        &self.inner.task_name
    }
    #[setter]
    fn set_task_name(&mut self, value: String) {
        self.inner.task_name = value;
    }

    #[getter]
    fn calculator(&self) -> PyCalculatorParameters {
        PyCalculatorParameters {
            inner: self.inner.calculator.clone(),
        }
    }
    #[setter]
    fn set_calculator(&mut self, value: PyCalculatorParameters) {
        self.inner.calculator = value.inner;
    }

    #[getter]
    fn md(&self) -> PyMolecularDynamicsParameters {
        PyMolecularDynamicsParameters {
            inner: self.inner.md.clone(),
        }
    }
    #[setter]
    fn set_md(&mut self, value: PyMolecularDynamicsParameters) {
        self.inner.md = value.inner;
    }

    #[getter]
    fn optimizer(&self) -> PyOptimizerParameters {
        PyOptimizerParameters {
            inner: self.inner.optimizer.clone(),
        }
    }
    #[setter]
    fn set_optimizer(&mut self, value: PyOptimizerParameters) {
        self.inner.optimizer = value.inner;
    }

    #[getter]
    fn phonon(&self) -> PyPhononParameters {
        PyPhononParameters {
            inner: self.inner.phonon.clone(),
        }
    }
    #[setter]
    fn set_phonon(&mut self, value: PyPhononParameters) {
        self.inner.phonon = value.inner;
    }

    #[getter]
    fn neb(&self) -> PyBandParameters {
        PyBandParameters {
            inner: self.inner.neb.clone(),
        }
    }
    #[setter]
    fn set_neb(&mut self, value: PyBandParameters) {
        self.inner.neb = value.inner;
    }

    #[getter]
    fn output(&self) -> PyOutputParameters {
        PyOutputParameters {
            inner: self.inner.output.clone(),
        }
    }
    #[setter]
    fn set_output(&mut self, value: PyOutputParameters) {
        self.inner.output = value.inner;
    }

    #[getter]
    fn raw(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_py(py, &self.inner.raw)
    }
    #[setter]
    fn set_raw(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.raw = py_to_value(value)?;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "SimulationParameters(task='{}', calculator='{}')",
            self.inner.task_name, self.inner.calculator.name
        )
    }
}

#[pyclass(name = "InputDeck")]
pub struct PyInputDeck {
    pub inner: InputDeck,
}

#[pymethods]
impl PyInputDeck {
    #[new]
    fn new() -> Self {
        Self {
            inner: InputDeck::default(),
        }
    }

    #[getter]
    fn atoms(&self) -> PyAtoms {
        PyAtoms::from_core(self.inner.atoms.clone())
    }
    #[setter]
    fn set_atoms(&mut self, value: &PyAtoms) -> PyResult<()> {
        self.inner.atoms = value.to_core_cloned()?;
        Ok(())
    }

    #[getter]
    fn simulation(&self) -> PySimulationParameters {
        PySimulationParameters {
            inner: self.inner.simulation.clone(),
        }
    }
    #[setter]
    fn set_simulation(&mut self, value: PySimulationParameters) {
        self.inner.simulation = value.inner;
    }

    #[getter]
    fn document(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_py(py, &self.inner.document)
    }
    #[setter]
    fn set_document(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.document = py_to_value(value)?;
        Ok(())
    }

    #[pyo3(signature = (**kwargs))]
    fn make_calculator(
        &self,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        let mut spec = self.inner.simulation.calculator.clone();
        if let Some(dict) = kwargs {
            if !dict.is_empty() {
                let mut merged = if spec.parameters.is_map() {
                    spec.parameters.clone()
                } else {
                    Value::empty_map()
                };
                for (k, v) in dict.iter() {
                    let key: String = k.extract()?;
                    let val = py_to_value(&v)?;
                    merged.insert(key, val).map_err(to_py_err)?;
                }
                spec.parameters = merged;
            }
        }
        let calc = make_calculator_from_spec(&spec).map_err(to_py_err)?;
        calculator_arc_to_py(py, calc)
    }

    #[pyo3(signature = (**overrides))]
    fn make_optimizer(
        &self,
        py: Python<'_>,
        overrides: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        crate::bind_optimize::run_deck_make_optimizer(
            py,
            &self.inner.simulation.optimizer,
            overrides,
        )
    }

    #[pyo3(signature = (**overrides))]
    fn make_dynamics(
        &self,
        overrides: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::bind_md::PyDynamics> {
        crate::bind_md::run_deck_make_dynamics(&self.inner.simulation, overrides)
    }

    #[pyo3(signature = (atoms=None, **overrides))]
    fn make_phonons(
        &self,
        atoms: Option<&PyAtoms>,
        overrides: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::bind_phonon::PyPhonons> {
        crate::bind_phonon::run_deck_make_phonons(
            &self.inner.atoms,
            &self.inner.simulation.phonon,
            atoms,
            overrides,
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "InputDeck({}, {})",
            self.inner.atoms.to_string(),
            self.inner.simulation.task_name
        )
    }
}

fn parse_slice_string<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PySlice>> {
    if !text.contains(':') {
        return Err(PyValueError::new_err(format!(
            "read(): index='{}' is not a slice; write ':' for every frame, '-10:' for the last ten, or pass a number",
            text
        )));
    }
    let builtins = PyModule::import(py, "builtins")?;
    let slice_fn = builtins.getattr("slice")?;
    let parts: Vec<&str> = text.split(':').collect();
    if parts.len() > 3 {
        return Err(PyValueError::new_err(format!(
            "read(): invalid slice '{}'",
            text
        )));
    }
    let parse_opt = |s: &str| -> PyResult<Py<PyAny>> {
        let t = s.trim();
        if t.is_empty() {
            Ok(py.None())
        } else {
            let v: isize = t
                .parse()
                .map_err(|_| PyValueError::new_err(format!("read(): invalid slice '{}'", text)))?;
            Ok(v.into_pyobject(py)?.into_any().unbind())
        }
    };
    let start = parse_opt(parts[0])?;
    let stop = if parts.len() >= 2 {
        parse_opt(parts[1])?
    } else {
        py.None()
    };
    let step = if parts.len() == 3 {
        parse_opt(parts[2])?
    } else {
        py.None()
    };
    let obj = slice_fn.call1((start, stop, step))?;
    Ok(obj.cast_into::<PySlice>()?)
}

fn parse_extxyz_options(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<ExtxyzOptions> {
    let mut options = ExtxyzOptions::default();
    let Some(dict) = kwargs else {
        return Ok(options);
    };
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        match key.as_str() {
            "append" => options.append = v.extract()?,
            "velocities" => options.velocities = v.extract()?,
            "forces" => options.forces = v.extract()?,
            "masses" => options.masses = v.extract()?,
            "charges" => options.charges = v.extract()?,
            "precision" => options.precision = v.extract()?,
            "arrays" => options.arrays = v.extract()?,
            "info" => options.info = py_to_value(&v)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "write: unknown option '{}'",
                    key
                )));
            }
        }
    }
    Ok(options)
}

#[pyfunction]
#[pyo3(signature = (path, index=None, *, results=true))]
fn read<'py>(
    py: Python<'py>,
    path: &str,
    index: Option<&Bound<'py, PyAny>>,
    results: bool,
) -> PyResult<Py<PyAny>> {
    let slice: Option<Bound<'py, PySlice>> = match index {
        Some(idx) if idx.is_instance_of::<PySlice>() => Some(idx.cast::<PySlice>()?.clone()),
        Some(idx) if idx.is_instance_of::<PyString>() => {
            let text: String = idx.extract()?;
            Some(parse_slice_string(py, &text)?)
        }
        _ => None,
    };

    if let Some(s) = slice {
        let mut frames = py.detach(|| core_read_frames(path)).map_err(to_py_err)?;
        let idx = s.indices(frames.len() as isize)?;
        let out = pyo3::types::PyList::empty(py);
        for k in 0..idx.slicelength {
            let frame_idx = (idx.start + (k as isize) * idx.step) as usize;
            let mut frame = frames[frame_idx].clone();
            if results {
                attach_stored_results(&mut frame);
            }
            out.append(Bound::new(py, PyAtoms::from_core(frame))?)?;
        }
        let _ = &mut frames;
        return Ok(out.into_any().unbind());
    }

    let frame_index: isize = match index {
        Some(idx) if !idx.is_none() => idx.extract()?,
        _ => -1,
    };
    let mut atoms = py
        .detach(|| core_read(path, frame_index))
        .map_err(to_py_err)?;
    if results {
        attach_stored_results(&mut atoms);
    }
    Ok(Bound::new(py, PyAtoms::from_core(atoms))?.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (path, *, results=true))]
fn read_frames(py: Python<'_>, path: &str, results: bool) -> PyResult<Vec<PyAtoms>> {
    let mut frames = py.detach(|| core_read_frames(path)).map_err(to_py_err)?;
    if results {
        for frame in &mut frames {
            attach_stored_results(frame);
        }
    }
    Ok(frames.into_iter().map(PyAtoms::from_core).collect())
}

#[pyfunction]
fn read_input(path: &str) -> PyResult<PyInputDeck> {
    let deck = read_yaml_file(path).map_err(to_py_err)?;
    Ok(PyInputDeck { inner: deck })
}

#[pyfunction]
fn read_input_string(text: &str) -> PyResult<PyInputDeck> {
    let deck = read_yaml_string(text).map_err(to_py_err)?;
    Ok(PyInputDeck { inner: deck })
}

#[pyfunction]
#[pyo3(signature = (path, index=-1))]
fn read_extxyz(path: &str, index: isize) -> PyResult<PyAtoms> {
    let atoms = core_read_extxyz(path, index).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

#[pyfunction]
fn read_extxyz_frames(path: &str) -> PyResult<Vec<PyAtoms>> {
    let frames = core_read_extxyz_frames(path).map_err(to_py_err)?;
    Ok(frames.into_iter().map(PyAtoms::from_core).collect())
}

#[pyfunction]
#[pyo3(signature = (text, index=-1))]
fn parse_extxyz(text: &str, index: isize) -> PyResult<PyAtoms> {
    let atoms = core_parse_extxyz(text, index).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

#[pyfunction]
fn parse_extxyz_frames(text: &str) -> PyResult<Vec<PyAtoms>> {
    let frames = core_parse_extxyz_frames(text).map_err(to_py_err)?;
    Ok(frames.into_iter().map(PyAtoms::from_core).collect())
}

#[pyfunction]
fn read_atoms(path: &str) -> PyResult<PyAtoms> {
    let atoms = core_read(path, -1).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

#[pyfunction]
fn parse_yaml(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    let val = core_parse_yaml_string(text).map_err(to_py_err)?;
    value_to_py(py, &val)
}

#[pyfunction]
fn parse_yaml_file(py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
    let val = core_parse_yaml_file(path).map_err(to_py_err)?;
    value_to_py(py, &val)
}

#[pyfunction]
#[pyo3(signature = (path, atoms, **kwargs))]
fn write(
    path: &str,
    atoms: &Bound<'_, PyAny>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let options = parse_extxyz_options(kwargs)?;
    if let Ok(one) = atoms.extract::<PyRef<'_, PyAtoms>>() {
        let snapshot = one.to_core_cloned()?;
        return core_write(path, &snapshot, options).map_err(to_py_err);
    }
    let mut frames = Vec::new();
    for item in atoms.try_iter()? {
        let item = item?;
        let frame_ref = item.extract::<PyRef<'_, PyAtoms>>()?;
        frames.push(frame_ref.to_core_cloned()?);
    }
    core_write_frames(path, &frames, options).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (path, atoms, **kwargs))]
fn append(
    path: &str,
    atoms: &PyAtoms,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let options = parse_extxyz_options(kwargs)?;
    let snapshot = atoms.to_core_cloned()?;
    core_append(path, &snapshot, options).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (atoms, **kwargs))]
fn to_extxyz(atoms: &PyAtoms, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<String> {
    let options = parse_extxyz_options(kwargs)?;
    let snapshot = atoms.to_core_cloned()?;
    Ok(extxyz_string(&snapshot, options))
}

#[pyfunction]
#[pyo3(signature = (path, atoms, scaled=false))]
fn write_yaml(path: &str, atoms: &PyAtoms, scaled: bool) -> PyResult<()> {
    let snapshot = atoms.to_core_cloned()?;
    write_yaml_file(path, &snapshot, scaled).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (atoms, scaled=false))]
fn to_yaml(atoms: &PyAtoms, scaled: bool) -> PyResult<String> {
    let snapshot = atoms.to_core_cloned()?;
    write_yaml_string(&snapshot, scaled).map_err(to_py_err)
}

#[pyfunction]
fn atoms_from_dict(structure: &Bound<'_, PyAny>) -> PyResult<PyAtoms> {
    let val = py_to_value(structure)?;
    let atoms = atoms_from_value(&val).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

#[pyfunction]
fn simulation_from_dict(simulation: &Bound<'_, PyAny>) -> PyResult<PySimulationParameters> {
    let val = py_to_value(simulation)?;
    let sim = core_simulation_from_value(&val).map_err(to_py_err)?;
    Ok(PySimulationParameters { inner: sim })
}

#[pyclass(name = "ExtxyzReader")]
pub struct PyExtxyzReader {
    inner: fastatoms_core::io::extxyz::ExtxyzReader,
}

#[pymethods]
impl PyExtxyzReader {
    #[new]
    fn new(path: &str) -> PyResult<Self> {
        let inner = fastatoms_core::io::extxyz::ExtxyzReader::open(path).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn size(&mut self) -> PyResult<usize> {
        self.inner.size().map_err(to_py_err)
    }

    fn __len__(&mut self) -> PyResult<usize> {
        self.size()
    }

    fn rewind(&mut self) {
        self.inner.rewind();
    }

    fn next_frame(&mut self) -> PyResult<Option<PyAtoms>> {
        let opt = self.inner.next_frame().map_err(to_py_err)?;
        Ok(opt.map(PyAtoms::from_core))
    }

    fn at(&mut self, index: isize) -> PyResult<PyAtoms> {
        let atoms = self.inner.at(index).map_err(to_py_err)?;
        Ok(PyAtoms::from_core(atoms))
    }

    fn __getitem__(&mut self, index: isize) -> PyResult<PyAtoms> {
        self.at(index)
    }

    fn __iter__(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.inner.rewind();
        slf
    }

    fn __next__(&mut self) -> PyResult<Option<PyAtoms>> {
        self.next_frame()
    }
}

#[pyclass(name = "ExtxyzWriter")]
pub struct PyExtxyzWriter {
    inner: fastatoms_core::io::extxyz::ExtxyzWriter,
}

#[pymethods]
impl PyExtxyzWriter {
    #[new]
    #[pyo3(signature = (path, *, precision=0, append=false))]
    fn new(path: &str, precision: i32, append: bool) -> PyResult<Self> {
        let opts = ExtxyzOptions {
            precision,
            append,
            ..Default::default()
        };
        let inner =
            fastatoms_core::io::extxyz::ExtxyzWriter::open(path, opts).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn write(&mut self, atoms: &PyAtoms) -> PyResult<()> {
        let snap = atoms.to_core_cloned()?;
        self.inner
            .write(&snap, &Value::empty_map())
            .map_err(to_py_err)
    }

    fn flush(&mut self) -> PyResult<()> {
        self.inner.flush().map_err(to_py_err)
    }

    #[getter]
    fn frames_written(&self) -> usize {
        self.inner.frames_written()
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.flush()?;
        Ok(false)
    }
}

#[pyclass(name = "SlurmConfig", from_py_object)]
#[derive(Clone)]
pub struct PySlurmConfig {
    inner: fastatoms_core::calculators::execution::SlurmConfig,
}

#[pymethods]
impl PySlurmConfig {
    #[new]
    #[pyo3(signature = (*, job_name="fastatoms-job", partition=None, account=None, nodes=1, ntasks_per_node=16, cpus_per_task=1, walltime="04:00:00", modules=None, extra_directives=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        job_name: &str,
        partition: Option<String>,
        account: Option<String>,
        nodes: usize,
        ntasks_per_node: usize,
        cpus_per_task: usize,
        walltime: &str,
        modules: Option<Vec<String>>,
        extra_directives: Option<Vec<String>>,
    ) -> Self {
        Self {
            inner: fastatoms_core::calculators::execution::SlurmConfig {
                job_name: job_name.to_string(),
                partition,
                account,
                nodes,
                ntasks_per_node,
                cpus_per_task,
                walltime: walltime.to_string(),
                modules: modules.unwrap_or_default(),
                extra_directives: extra_directives.unwrap_or_default(),
            },
        }
    }

    #[pyo3(signature = (command, label="fastatoms"))]
    fn render_script(&self, command: &str, label: &str) -> String {
        self.inner.render_script(command, label)
    }
}

#[pyfunction]
fn validate_workflow_yaml(text: &str) -> PyResult<String> {
    let schema =
        fastatoms_core::io::schema::WorkflowSchema::from_yaml_str(text).map_err(to_py_err)?;
    schema.to_yaml_string().map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (path, atoms, vectors=None, vector_name="vectors"))]
fn write_vtu(
    path: &str,
    atoms: &PyAtoms,
    vectors: Option<&Bound<'_, PyAny>>,
    vector_name: &str,
) -> PyResult<()> {
    let core = atoms.to_core_cloned()?;
    let n = core.size();
    let vec_buf: Vec<fastatoms_core::core::vec3::Vec3> = if let Some(v_obj) = vectors.filter(|o| !o.is_none()) {
        let flat = crate::helpers::as_flat_doubles(v_obj, n, 3, "vectors")?;
        flat.chunks_exact(3)
            .map(|c| fastatoms_core::core::vec3::Vec3::new(c[0], c[1], c[2]))
            .collect()
    } else {
        Vec::new()
    };
    let extra: Vec<(&str, &[fastatoms_core::core::vec3::Vec3])> = if !vec_buf.is_empty() {
        vec![(vector_name, vec_buf.as_slice())]
    } else {
        Vec::new()
    };
    fastatoms_core::io::viz_export::write_structure_vtu(std::path::Path::new(path), &core, &extra)
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (path, atoms, values, grid_shape, origin=[0.0, 0.0, 0.0], comment="FastAtoms volumetric grid"))]
fn write_cube(
    path: &str,
    atoms: &PyAtoms,
    values: &Bound<'_, PyAny>,
    grid_shape: [usize; 3],
    origin: [f64; 3],
    comment: &str,
) -> PyResult<()> {
    let core = atoms.to_core_cloned()?;
    let flat = crate::helpers::as_doubles_vec(values, "values")?;
    let orig = fastatoms_core::core::vec3::Vec3::new(origin[0], origin[1], origin[2]);
    fastatoms_core::io::viz_export::write_cube(
        std::path::Path::new(path),
        &core,
        &flat,
        grid_shape,
        orig,
        comment,
    )
    .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (path, bands, cell, grid, spin=0))]
fn write_bxsf(
    path: &str,
    bands: &crate::bind_electronic::PyBandStructure,
    cell: &Bound<'_, PyAny>,
    grid: [usize; 3],
    spin: usize,
) -> PyResult<()> {
    let c = crate::bind_cell::cell_from_object(cell)?;
    fastatoms_core::io::viz_export::write_bxsf(
        std::path::Path::new(path),
        &bands.inner,
        &c,
        grid,
        spin,
    )
    .map_err(to_py_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTask>()?;
    m.add_class::<PyCalculatorParameters>()?;
    m.add_class::<PyMolecularDynamicsParameters>()?;
    m.add_class::<PyOptimizerParameters>()?;
    m.add_class::<PyPhononParameters>()?;
    m.add_class::<PyBandParameters>()?;
    m.add_class::<PyOutputParameters>()?;
    m.add_class::<PySimulationParameters>()?;
    m.add_class::<PyInputDeck>()?;
    m.add_class::<PyExtxyzReader>()?;
    m.add_class::<PyExtxyzWriter>()?;
    m.add_class::<PySlurmConfig>()?;

    m.add_function(wrap_pyfunction!(read, m)?)?;
    m.add_function(wrap_pyfunction!(read_frames, m)?)?;
    m.add_function(wrap_pyfunction!(read_input, m)?)?;
    m.add_function(wrap_pyfunction!(read_input_string, m)?)?;
    m.add_function(wrap_pyfunction!(read_extxyz, m)?)?;
    m.add_function(wrap_pyfunction!(read_extxyz_frames, m)?)?;
    m.add_function(wrap_pyfunction!(parse_extxyz, m)?)?;
    m.add_function(wrap_pyfunction!(parse_extxyz_frames, m)?)?;
    m.add_function(wrap_pyfunction!(read_atoms, m)?)?;
    m.add_function(wrap_pyfunction!(parse_yaml, m)?)?;
    m.add_function(wrap_pyfunction!(parse_yaml_file, m)?)?;
    m.add_function(wrap_pyfunction!(write, m)?)?;
    m.add_function(wrap_pyfunction!(append, m)?)?;
    m.add_function(wrap_pyfunction!(to_extxyz, m)?)?;
    m.add_function(wrap_pyfunction!(write_yaml, m)?)?;
    m.add_function(wrap_pyfunction!(to_yaml, m)?)?;
    m.add_function(wrap_pyfunction!(atoms_from_dict, m)?)?;
    m.add_function(wrap_pyfunction!(simulation_from_dict, m)?)?;
    m.add_function(wrap_pyfunction!(validate_workflow_yaml, m)?)?;
    m.add_function(wrap_pyfunction!(write_vtu, m)?)?;
    m.add_function(wrap_pyfunction!(write_cube, m)?)?;
    m.add_function(wrap_pyfunction!(write_bxsf, m)?)?;
    Ok(())
}
