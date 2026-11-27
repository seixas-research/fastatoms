use std::any::Any;
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyFrozenSet, PyFunction, PyList, PySet, PyString, PyTuple};

use fastatoms_core::calculators::calculator::{Calculator, CalculatorState};
use fastatoms_core::calculators::file_io_calculator::FileIOBackend;
use fastatoms_core::calculators::lennard_jones::LennardJonesCalculator;
use fastatoms_core::calculators::mlip::{
    CHGNetCalculator, MACECalculator, MLIPCalculator, MatterSimCalculator, NequIPCalculator,
};
use fastatoms_core::calculators::quantum_espresso::QuantumEspressoCalculator;
use fastatoms_core::calculators::registry::{
    make_calculator as core_make_calculator, make_calculator_from_spec,
    register_calculator as core_register_calculator,
    registered_calculators as core_registered_calculators, unregister_calculator,
};
use fastatoms_core::calculators::results::{
    default_properties, matrix_to_voigt as core_matrix_to_voigt,
    pressure_from_stress as core_pressure_from_stress, property_from_string, property_name,
    voigt_to_matrix as core_voigt_to_matrix, Property, Results,
};
use fastatoms_core::calculators::siesta::SiestaCalculator;
use fastatoms_core::calculators::single_point::{
    attach_stored_results as core_attach_stored_results, SinglePointCalculator,
};
use fastatoms_core::calculators::vasp::{
    vasp_species_layout as core_vasp_species_layout, VaspCalculator,
};
use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::error::{FastAtomsError, Result};
use fastatoms_core::forcefield::forcefield::ForcefieldCalculator;
use fastatoms_core::io::parameters::Value;

use crate::bind_atoms::PyAtoms;
use crate::bind_forcefield::PyForcefield;
use crate::bind_io::PyCalculatorParameters;
use crate::bind_mlip::{PyCHGNet, PyMACE, PyMatterSim, PyNequIP, PyMLIP};
use crate::helpers::{
    as_doubles_vec, as_flat_doubles, clear_stashed_py_err, extract_mat3, kwargs_to_value,
    mat3_to_array, py_to_value, stash_py_err, to_py_err, type_name_of, value_to_py,
    vec_to_array1, vec_to_array2, CalculatorError,
};

#[pyclass(name = "Property", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyProperty {
    #[pyo3(name = "energy")]
    Energy = 0,
    #[pyo3(name = "free_energy")]
    FreeEnergy = 1,
    #[pyo3(name = "forces")]
    Forces = 2,
    #[pyo3(name = "stress")]
    Stress = 3,
    #[pyo3(name = "charges")]
    Charges = 4,
    #[pyo3(name = "magmom")]
    Magmom = 5,
}

impl From<Property> for PyProperty {
    fn from(p: Property) -> Self {
        match p {
            Property::Energy => Self::Energy,
            Property::FreeEnergy => Self::FreeEnergy,
            Property::Forces => Self::Forces,
            Property::Stress => Self::Stress,
            Property::Charges => Self::Charges,
            Property::Magmom => Self::Magmom,
        }
    }
}

impl From<PyProperty> for Property {
    fn from(p: PyProperty) -> Self {
        match p {
            PyProperty::Energy => Property::Energy,
            PyProperty::FreeEnergy => Property::FreeEnergy,
            PyProperty::Forces => Property::Forces,
            PyProperty::Stress => Property::Stress,
            PyProperty::Charges => Property::Charges,
            PyProperty::Magmom => Property::Magmom,
        }
    }
}

pub fn parse_properties(value: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<Property>> {
    let Some(obj) = value.filter(|o| !o.is_none()) else {
        return Ok(default_properties());
    };
    let one = |item: &Bound<'_, PyAny>| -> PyResult<Property> {
        if let Ok(p) = item.extract::<PyProperty>() {
            return Ok(p.into());
        }
        let s: String = item.extract()?;
        property_from_string(&s).map_err(to_py_err)
    };
    if obj.is_instance_of::<PyString>() || obj.extract::<PyProperty>().is_ok() {
        return Ok(vec![one(obj)?]);
    }
    let mut props = Vec::new();
    for item in obj.try_iter()? {
        props.push(one(&item?)?);
    }
    if props.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "properties must name at least one quantity",
        ));
    }
    Ok(props)
}

#[pyclass(name = "Results", from_py_object)]
#[derive(Clone)]
pub struct PyResults {
    pub inner: Results,
}

#[pymethods]
impl PyResults {
    #[getter]
    fn energy(&self) -> Option<f64> {
        self.inner.energy
    }

    #[getter]
    fn free_energy(&self) -> Option<f64> {
        self.inner.free_energy
    }

    #[getter]
    fn forces<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        if self.inner.forces.is_empty() {
            return Ok(py.None());
        }
        let n = self.inner.forces.len() / 3;
        Ok(vec_to_array2(py, self.inner.forces.clone(), n, 3)?
            .into_any()
            .unbind())
    }

    #[getter]
    fn stress<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        match self.inner.stress {
            None => py.None(),
            Some(s) => vec_to_array1(py, s.to_vec()).into_any().unbind(),
        }
    }

    #[getter]
    fn stress_matrix<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        match self.inner.stress {
            None => py.None(),
            Some(s) => mat3_to_array(py, &core_voigt_to_matrix(&s))
                .into_any()
                .unbind(),
        }
    }

    #[getter]
    fn pressure(&self) -> Option<f64> {
        self.inner.stress.map(|s| core_pressure_from_stress(&s))
    }

    #[getter]
    fn charges<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        if self.inner.charges.is_empty() {
            py.None()
        } else {
            vec_to_array1(py, self.inner.charges.clone())
                .into_any()
                .unbind()
        }
    }

    #[getter]
    fn magmom(&self) -> Option<f64> {
        self.inner.magmom
    }

    #[getter]
    fn extra(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        value_to_py(py, &self.inner.extra)
    }

    fn __repr__(&self) -> String {
        let e = match self.inner.energy {
            Some(v) => format!("energy={}", v),
            None => "energy=None".to_string(),
        };
        let f = if self.inner.forces.is_empty() {
            ", forces=None".to_string()
        } else {
            format!(", forces=({}, 3)", self.inner.forces.len() / 3)
        };
        let s = if self.inner.stress.is_some() {
            ", stress=(6,)"
        } else {
            ", stress=None"
        };
        format!("Results({}{}{})", e, f, s)
    }
}

#[pyfunction]
fn voigt_to_matrix<'py>(
    py: Python<'py>,
    voigt: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let vals = as_flat_doubles(voigt, 6, 1, "voigt")?;
    let arr: [f64; 6] = vals.try_into().expect("length 6");
    Ok(mat3_to_array(py, &core_voigt_to_matrix(&arr)))
}

#[pyfunction]
fn matrix_to_voigt<'py>(
    py: Python<'py>,
    matrix: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mat = extract_mat3(matrix)?;
    let voigt = core_matrix_to_voigt(&mat);
    Ok(vec_to_array1(py, voigt.to_vec()))
}

#[pyfunction]
fn pressure_from_stress(stress: &Bound<'_, PyAny>) -> PyResult<f64> {
    let vals = as_flat_doubles(stress, 6, 1, "stress")?;
    let arr: [f64; 6] = vals.try_into().expect("length 6");
    Ok(core_pressure_from_stress(&arr))
}

fn results_from_dict(dict: &Bound<'_, PyDict>, natoms: Option<usize>) -> PyResult<Results> {
    let mut out = Results::default();
    if let Some(e) = dict.get_item("energy")? {
        if !e.is_none() {
            out.energy = Some(e.extract()?);
        }
    }
    if let Some(fe) = dict.get_item("free_energy")? {
        if !fe.is_none() {
            out.free_energy = Some(fe.extract()?);
        }
    } else if out.energy.is_some() {
        out.free_energy = out.energy;
    }
    if let Some(f) = dict.get_item("forces")? {
        if !f.is_none() {
            out.forces = match natoms {
                Some(n) => as_flat_doubles(&f, n, 3, "forces")?,
                None => as_doubles_vec(&f, "forces")?,
            };
            if out.forces.len() % 3 != 0 {
                return Err(CalculatorError::new_err(format!(
                    "forces come three to an atom, so the count must be a multiple of three, not {}",
                    out.forces.len()
                )));
            }
        }
    }
    if let Some(s) = dict.get_item("stress")? {
        if !s.is_none() {
            let flat = as_doubles_vec(&s, "stress")?;
            if flat.len() == 6 {
                let mut voigt = [0.0; 6];
                voigt.copy_from_slice(&flat);
                out.stress = Some(voigt);
            } else if flat.len() == 9 {
                let mat = fastatoms_core::core::vec3::Mat3::new(
                    flat[0], flat[1], flat[2], flat[3], flat[4], flat[5], flat[6], flat[7],
                    flat[8],
                );
                out.stress = Some(core_matrix_to_voigt(&mat));
            } else {
                return Err(CalculatorError::new_err(format!(
                    "a stress is six numbers in Voigt order or nine in a 3x3, not {}",
                    flat.len()
                )));
            }
        }
    }
    if let Some(q) = dict.get_item("charges")? {
        if !q.is_none() {
            out.charges = as_doubles_vec(&q, "charges")?;
        }
    }
    if let Some(m) = dict.get_item("magmom")? {
        if !m.is_none() {
            out.magmom = Some(m.extract()?);
        }
    }
    if let Some(extra) = dict.get_item("extra")? {
        if !extra.is_none() {
            out.extra = py_to_value(&extra)?;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Python Calculator subclass bridge
// ---------------------------------------------------------------------------

pub struct PythonCalculatorShared {
    pub state: CalculatorState,
    pub results_override: Option<Results>,
    pub attached: Option<Weak<Mutex<dyn Calculator>>>,
}

#[derive(Clone)]
pub enum CalculatorStorage {
    Builtin(Arc<Mutex<dyn Calculator>>),
    Python(Arc<Mutex<PythonCalculatorShared>>),
}

pub struct PythonCalculatorBridge {
    pub py_self: Py<PyAny>,
    pub shared: Arc<Mutex<PythonCalculatorShared>>,
    pub cached_name: String,
    pub state: CalculatorState,
}

unsafe impl Send for PythonCalculatorBridge {}
unsafe impl Sync for PythonCalculatorBridge {}

impl PythonCalculatorBridge {
    pub fn new(py: Python<'_>, py_self: Py<PyAny>, shared: Arc<Mutex<PythonCalculatorShared>>) -> PyResult<Self> {
        let initial_state = {
            let guard = shared
                .lock()
                .map_err(|_| PyRuntimeError::new_err("calculator state mutex poisoned"))?;
            guard.state.clone()
        };
        let cached_name = {
            let obj = py_self.bind(py);
            let py_type = obj.get_type();
            if let Ok(declared) = py_type.getattr("name") {
                if declared.is_instance_of::<PyString>() {
                    declared.extract::<String>()?
                } else {
                    py_type.name()?.to_string()
                }
            } else {
                py_type.name()?.to_string()
            }
        };
        Ok(Self {
            py_self,
            shared,
            cached_name,
            state: initial_state,
        })
    }

    fn query_implemented_properties(&self) -> Result<Vec<Property>> {
        Python::attach(|py| {
            let obj = self.py_self.bind(py);
            let py_type = obj.get_type();
            let declared = match py_type.getattr("implemented_properties") {
                Ok(v) => v,
                Err(_) => return Ok(default_properties()),
            };
            let listing = if declared.is_instance_of::<PyList>()
                || declared.is_instance_of::<PyTuple>()
                || declared.is_instance_of::<PySet>()
                || declared.is_instance_of::<PyFrozenSet>()
            {
                declared
            } else if !declared.is_none() && declared.is_instance_of::<PyFunction>() {
                declared.call1((obj,))?
            } else {
                return Ok(default_properties());
            };
            let mut out = Vec::new();
            for item in listing.try_iter()? {
                let s: String = item?.extract()?;
                out.push(property_from_string(&s).map_err(|e| PyRuntimeError::new_err(e.to_string()))?);
            }
            Ok(out)
        })
        .map_err(|e: PyErr| {
            let msg = e.to_string();
            stash_py_err(e);
            FastAtomsError::calculator(msg)
        })
    }

    fn sync_shared_state(&self) {
        if let Ok(mut guard) = self.shared.lock() {
            guard.state = self.state.clone();
        }
    }
}

impl Calculator for PythonCalculatorBridge {
    fn name(&self) -> &str {
        &self.cached_name
    }

    fn implemented_properties(&self) -> Vec<Property> {
        self.query_implemented_properties().unwrap_or_else(|_| default_properties())
    }

    fn state(&self) -> &CalculatorState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut CalculatorState {
        &mut self.state
    }

    fn to_string(&self) -> String {
        format!("{}()", self.cached_name)
    }

    fn set_parameters(&mut self, parameters: Value) -> Result<()> {
        let params = if parameters.is_null() {
            Value::empty_map()
        } else if parameters.is_map() {
            parameters
        } else {
            return Err(FastAtomsError::calculator(format!(
                "calculator parameters must be a mapping, got {}",
                parameters.type_name()
            )));
        };
        self.state.parameters = params;
        self.state.reset();
        self.sync_shared_state();
        Ok(())
    }

    fn set_parameter(&mut self, key: String, value: Value) -> Result<()> {
        self.state.parameters.insert(key, value)?;
        self.state.reset();
        self.sync_shared_state();
        Ok(())
    }

    fn reset(&mut self) {
        self.state.reset();
        self.sync_shared_state();
    }

    fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
        let res = Python::attach(|py| -> PyResult<()> {
            clear_stashed_py_err();
            let obj = self.py_self.bind(py);
            let compute_fn = match obj.getattr("compute") {
                Ok(f) if f.is_callable() => f,
                _ => {
                    return Err(CalculatorError::new_err(format!(
                        "{}: this calculator defines no compute(); a Python subclass of fastatoms.Calculator has to say how to work out the energy",
                        self.cached_name
                    )));
                }
            };

            let names = PyList::empty(py);
            for &prop in properties {
                names.append(property_name(prop))?;
            }
            let py_atoms = Bound::new(py, PyAtoms::from_core(atoms.clone()))?;

            self.state.results.clear();
            if let Ok(mut guard) = self.shared.lock() {
                guard.results_override = None;
            }

            let returned = compute_fn.call1((py_atoms, names))?;
            if let Ok(dict) = returned.cast::<PyDict>() {
                self.state.results = results_from_dict(dict, Some(atoms.size()))?;
            } else if returned.is_none() {
                if let Ok(mut guard) = self.shared.lock() {
                    if let Some(res) = guard.results_override.take() {
                        self.state.results = res;
                    }
                }
            } else {
                let tname = type_name_of(&returned);
                return Err(CalculatorError::new_err(format!(
                    "{}: compute() returned a {}; it should return a dict of results, or assign one to self.results and return nothing",
                    self.cached_name, tname
                )));
            }

            let r = &self.state.results;
            if r.energy.is_none()
                && r.forces.is_empty()
                && r.stress.is_none()
                && r.charges.is_empty()
                && r.magmom.is_none()
            {
                return Err(CalculatorError::new_err(format!(
                    "{}: compute() produced no results; return a dict such as {{'energy': ..., 'forces': ...}} or assign one to self.results",
                    self.cached_name
                )));
            }
            Ok(())
        });

        match res {
            Ok(()) => {
                self.sync_shared_state();
                Ok(())
            }
            Err(py_err) => {
                let msg = py_err.to_string();
                stash_py_err(py_err);
                Err(FastAtomsError::calculator(msg))
            }
        }
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn Any> {
        Some(self)
    }
}

pub fn calculator_from_py(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Arc<Mutex<dyn Calculator>>> {
    let py_calc: PyRef<'_, PyCalculator> = obj.extract()?;
    match &py_calc.storage {
        CalculatorStorage::Builtin(arc) => Ok(Arc::clone(arc)),
        CalculatorStorage::Python(shared) => {
            let shared_arc = Arc::clone(shared);
            drop(py_calc);
            if let Some(existing) = {
                let guard = shared_arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator state mutex poisoned"))?;
                guard.attached.as_ref().and_then(|w| w.upgrade())
            } {
                return Ok(existing);
            }
            let bridge = PythonCalculatorBridge::new(py, obj.clone().unbind(), Arc::clone(&shared_arc))?;
            let arc: Arc<Mutex<dyn Calculator>> = Arc::new(Mutex::new(bridge));
            if let Ok(mut guard) = shared_arc.lock() {
                guard.attached = Some(Arc::downgrade(&arc));
            }
            Ok(arc)
        }
    }
}

pub fn calculator_arc_to_py(
    py: Python<'_>,
    calc: Arc<Mutex<dyn Calculator>>,
) -> PyResult<Py<PyAny>> {
    enum Kind {
        Python(Py<PyAny>),
        Vasp,
        Espresso,
        Siesta,
        SinglePoint,
        LennardJones,
        Mlip,
        Mace,
        MatterSim,
        Chgnet,
        Nequip,
        Forcefield,
        Other,
    }
    let kind = {
        let guard = calc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        if let Some(any) = guard.as_any() {
            if let Some(bridge) = any.downcast_ref::<PythonCalculatorBridge>() {
                Kind::Python(bridge.py_self.clone_ref(py))
            } else if any.is::<VaspCalculator>() {
                Kind::Vasp
            } else if any.is::<QuantumEspressoCalculator>() {
                Kind::Espresso
            } else if any.is::<SiestaCalculator>() {
                Kind::Siesta
            } else if any.is::<SinglePointCalculator>() {
                Kind::SinglePoint
            } else if any.is::<LennardJonesCalculator>() {
                Kind::LennardJones
            } else if any.is::<MACECalculator>() {
                Kind::Mace
            } else if any.is::<MatterSimCalculator>() {
                Kind::MatterSim
            } else if any.is::<CHGNetCalculator>() {
                Kind::Chgnet
            } else if any.is::<NequIPCalculator>() {
                Kind::Nequip
            } else if any.is::<MLIPCalculator>() {
                Kind::Mlip
            } else if any.is::<ForcefieldCalculator>() {
                Kind::Forcefield
            } else {
                Kind::Other
            }
        } else {
            Kind::Other
        }
    };
    let storage = CalculatorStorage::Builtin(calc);
    match kind {
        Kind::Python(obj) => Ok(obj),
        Kind::Vasp => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage })
                .add_subclass(PyFileIOCalculator)
                .add_subclass(PyVASP),
        )?
        .into_any()
        .unbind()),
        Kind::Espresso => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage })
                .add_subclass(PyFileIOCalculator)
                .add_subclass(PyQuantumEspresso),
        )?
        .into_any()
        .unbind()),
        Kind::Siesta => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage })
                .add_subclass(PyFileIOCalculator)
                .add_subclass(PySIESTA),
        )?
        .into_any()
        .unbind()),
        Kind::SinglePoint => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage })
                .add_subclass(PySinglePointCalculator),
        )?
        .into_any()
        .unbind()),
        Kind::LennardJones => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage }).add_subclass(PyLennardJones),
        )?
        .into_any()
        .unbind()),
        Kind::Mlip => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage }).add_subclass(PyMLIP),
        )?
        .into_any()
        .unbind()),
        Kind::Mace => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage })
                .add_subclass(PyMLIP)
                .add_subclass(PyMACE),
        )?
        .into_any()
        .unbind()),
        Kind::MatterSim => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage })
                .add_subclass(PyMLIP)
                .add_subclass(PyMatterSim),
        )?
        .into_any()
        .unbind()),
        Kind::Chgnet => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage })
                .add_subclass(PyMLIP)
                .add_subclass(PyCHGNet),
        )?
        .into_any()
        .unbind()),
        Kind::Nequip => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage })
                .add_subclass(PyMLIP)
                .add_subclass(PyNequIP),
        )?
        .into_any()
        .unbind()),
        Kind::Forcefield => Ok(Bound::new(
            py,
            PyClassInitializer::from(PyCalculator { storage }).add_subclass(PyForcefield),
        )?
        .into_any()
        .unbind()),
        Kind::Other => Ok(Bound::new(py, PyCalculator { storage })?.into_any().unbind()),
    }
}

// ---------------------------------------------------------------------------
// PyCalculator & FileIOCalculator
// ---------------------------------------------------------------------------

#[pyclass(name = "Calculator", subclass)]
pub struct PyCalculator {
    pub storage: CalculatorStorage,
}

impl PyCalculator {
    pub fn from_builtin<C: Calculator + 'static>(calc: C) -> Self {
        Self {
            storage: CalculatorStorage::Builtin(Arc::new(Mutex::new(calc))),
        }
    }

    fn with_builtin_or_attached<R>(
        &self,
        on_calc: impl FnOnce(&dyn Calculator) -> PyResult<R>,
        on_shared: impl FnOnce(&PythonCalculatorShared) -> PyResult<R>,
    ) -> PyResult<R> {
        match &self.storage {
            CalculatorStorage::Builtin(arc) => {
                let guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                on_calc(&*guard)
            }
            CalculatorStorage::Python(shared) => {
                let attached = {
                    let guard = shared
                        .lock()
                        .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                    guard.attached.as_ref().and_then(|w| w.upgrade())
                };
                if let Some(arc) = attached {
                    if let Ok(guard) = arc.try_lock() {
                        return on_calc(&*guard);
                    }
                }
                let guard = shared
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                on_shared(&guard)
            }
        }
    }

    fn with_calc_op<R: Send>(
        slf: &Bound<'_, Self>,
        op: impl FnOnce(&mut dyn Calculator) -> Result<R> + Send,
    ) -> PyResult<R> {
        let py = slf.py();
        let storage = slf.borrow().storage.clone();
        match storage {
            CalculatorStorage::Builtin(arc) => {
                let res = py.detach(|| {
                    let mut guard = arc
                        .lock()
                        .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
                    op(&mut *guard)
                });
                res.map_err(to_py_err)
            }
            CalculatorStorage::Python(shared) => {
                let attached = {
                    let guard = shared
                        .lock()
                        .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                    guard.attached.as_ref().and_then(|w| w.upgrade())
                };
                if let Some(arc) = attached {
                    let res = py.detach(|| {
                        let mut guard = arc
                            .lock()
                            .map_err(|_| FastAtomsError::runtime("calculator mutex poisoned"))?;
                        let r = op(&mut *guard);
                        if let Ok(mut sh) = shared.lock() {
                            sh.state = guard.state().clone();
                        }
                        r
                    });
                    return res.map_err(to_py_err);
                }
                let mut bridge = PythonCalculatorBridge::new(
                    py,
                    slf.clone().into_any().unbind(),
                    Arc::clone(&shared),
                )?;
                let res = py.detach(|| {
                    let r = op(&mut bridge);
                    if let Ok(mut sh) = shared.lock() {
                        sh.state = bridge.state.clone();
                    }
                    r
                });
                res.map_err(to_py_err)
            }
        }
    }
}

#[pymethods]
impl PyCalculator {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let params = kwargs_to_value(kwargs)?;
        let state = CalculatorState::new(params).map_err(to_py_err)?;
        Ok(Self {
            storage: CalculatorStorage::Python(Arc::new(Mutex::new(PythonCalculatorShared {
                state,
                results_override: None,
                attached: None,
            }))),
        })
    }

    #[getter]
    fn name(slf: Bound<'_, Self>) -> PyResult<String> {
        let storage = slf.borrow().storage.clone();
        match storage {
            CalculatorStorage::Builtin(arc) => {
                let guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                Ok(guard.name().to_string())
            }
            CalculatorStorage::Python(_) => {
                let py_type = slf.get_type();
                if let Ok(declared) = py_type.getattr("name") {
                    if declared.is_instance_of::<PyString>() {
                        return declared.extract();
                    }
                }
                Ok(py_type.name()?.to_string())
            }
        }
    }

    #[getter]
    fn implemented_properties<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        let storage = slf.borrow().storage.clone();
        let props: Vec<Property> = match storage {
            CalculatorStorage::Builtin(arc) => {
                let guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                guard.implemented_properties()
            }
            CalculatorStorage::Python(_) => {
                let py_type = slf.get_type();
                if let Ok(declared) = py_type.getattr("implemented_properties") {
                    if declared.is_instance_of::<PyList>()
                        || declared.is_instance_of::<PyTuple>()
                        || declared.is_instance_of::<PySet>()
                        || declared.is_instance_of::<PyFrozenSet>()
                    {
                        let mut out = Vec::new();
                        for item in declared.try_iter()? {
                            let s: String = item?.extract()?;
                            out.push(property_from_string(&s).map_err(to_py_err)?);
                        }
                        out
                    } else if !declared.is_none() && declared.is_instance_of::<PyFunction>() {
                        let listing = declared.call1((&slf,))?;
                        let mut out = Vec::new();
                        for item in listing.try_iter()? {
                            let s: String = item?.extract()?;
                            out.push(property_from_string(&s).map_err(to_py_err)?);
                        }
                        out
                    } else {
                        default_properties()
                    }
                } else {
                    default_properties()
                }
            }
        };
        let list = PyList::empty(py);
        for prop in props {
            list.append(property_name(prop))?;
        }
        Ok(list)
    }

    #[getter]
    fn parameters(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.with_builtin_or_attached(
            |c| value_to_py(py, c.parameters()),
            |s| value_to_py(py, &s.state.parameters),
        )
    }

    #[setter]
    fn set_parameters(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let val = py_to_value(value)?;
        match &self.storage {
            CalculatorStorage::Builtin(arc) => {
                let mut guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                guard.set_parameters(val).map_err(to_py_err)
            }
            CalculatorStorage::Python(shared) => {
                let mut guard = shared
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                if let Some(arc) = guard.attached.as_ref().and_then(|w| w.upgrade()) {
                    if let Ok(mut calc_guard) = arc.try_lock() {
                        calc_guard.set_parameters(val.clone()).map_err(to_py_err)?;
                        guard.state = calc_guard.state().clone();
                        return Ok(());
                    }
                }
                let updated = CalculatorState::new(val).map_err(to_py_err)?;
                guard.state.parameters = updated.parameters;
                guard.state.reset();
                Ok(())
            }
        }
    }

    fn set(&self, key: String, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let val = py_to_value(value)?;
        match &self.storage {
            CalculatorStorage::Builtin(arc) => {
                let mut guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                guard.set_parameter(key, val).map_err(to_py_err)
            }
            CalculatorStorage::Python(shared) => {
                let mut guard = shared
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                if let Some(arc) = guard.attached.as_ref().and_then(|w| w.upgrade()) {
                    if let Ok(mut calc_guard) = arc.try_lock() {
                        calc_guard
                            .set_parameter(key.clone(), val.clone())
                            .map_err(to_py_err)?;
                        guard.state = calc_guard.state().clone();
                        return Ok(());
                    }
                }
                guard.state.parameters.insert(key, val).map_err(to_py_err)?;
                guard.state.reset();
                Ok(())
            }
        }
    }

    #[getter]
    fn results(&self) -> PyResult<PyResults> {
        self.with_builtin_or_attached(
            |c| {
                Ok(PyResults {
                    inner: c.results().clone(),
                })
            },
            |s| {
                Ok(PyResults {
                    inner: s
                        .results_override
                        .clone()
                        .unwrap_or_else(|| s.state.results.clone()),
                })
            },
        )
    }

    #[setter]
    fn set_results(&self, values: &Bound<'_, PyDict>) -> PyResult<()> {
        let res = results_from_dict(values, None)?;
        match &self.storage {
            CalculatorStorage::Builtin(arc) => {
                let mut guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                guard.set_results(res);
                Ok(())
            }
            CalculatorStorage::Python(shared) => {
                let mut guard = shared
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                if let Some(arc) = guard.attached.as_ref().and_then(|w| w.upgrade()) {
                    if let Ok(mut calc_guard) = arc.try_lock() {
                        calc_guard.set_results(res.clone());
                        guard.state.results = res;
                        return Ok(());
                    }
                }
                guard.results_override = Some(res.clone());
                guard.state.results = res;
                Ok(())
            }
        }
    }

    #[getter]
    fn call_count(&self) -> PyResult<usize> {
        self.with_builtin_or_attached(|c| Ok(c.call_count()), |s| Ok(s.state.call_count))
    }

    fn reset(&self) -> PyResult<()> {
        match &self.storage {
            CalculatorStorage::Builtin(arc) => {
                let mut guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                guard.reset();
                Ok(())
            }
            CalculatorStorage::Python(shared) => {
                let mut guard = shared
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                if let Some(arc) = guard.attached.as_ref().and_then(|w| w.upgrade()) {
                    if let Ok(mut calc_guard) = arc.try_lock() {
                        calc_guard.reset();
                    }
                }
                guard.results_override = None;
                guard.state.reset();
                Ok(())
            }
        }
    }

    #[pyo3(signature = (atoms, force_consistent=false))]
    fn get_potential_energy(
        slf: Bound<'_, Self>,
        atoms: &PyAtoms,
        force_consistent: bool,
    ) -> PyResult<f64> {
        atoms.run_unlocked(|working| {
            Self::with_calc_op(&slf, |calc| calc.get_potential_energy(working, force_consistent))
                .map_err(|e| {
                    stash_py_err(e);
                    FastAtomsError::calculator("python error")
                })
        })
    }

    fn get_forces<'py>(
        slf: Bound<'py, Self>,
        atoms: &PyAtoms,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let py = slf.py();
        let n = atoms.with_atoms(|a| a.size())?;
        let forces = atoms.run_unlocked(|working| {
            Self::with_calc_op(&slf, |calc| calc.get_forces(working)).map_err(|e| {
                stash_py_err(e);
                FastAtomsError::calculator("python error")
            })
        })?;
        vec_to_array2(py, forces, n, 3)
    }

    fn get_stress<'py>(
        slf: Bound<'py, Self>,
        atoms: &PyAtoms,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let py = slf.py();
        let stress = atoms.run_unlocked(|working| {
            Self::with_calc_op(&slf, |calc| calc.get_stress(working)).map_err(|e| {
                stash_py_err(e);
                FastAtomsError::calculator("python error")
            })
        })?;
        Ok(vec_to_array1(py, stress.to_vec()))
    }

    #[pyo3(signature = (atoms, properties=None))]
    fn calculate(
        slf: Bound<'_, Self>,
        atoms: &PyAtoms,
        properties: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let props = parse_properties(properties)?;
        atoms.run_unlocked(|working| {
            Self::with_calc_op(&slf, |calc| calc.calculate(working, &props)).map_err(|e| {
                stash_py_err(e);
                FastAtomsError::calculator("python error")
            })
        })
    }

    #[pyo3(signature = (atoms, properties=None))]
    fn needs_calculation(
        &self,
        atoms: &PyAtoms,
        properties: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let props = parse_properties(properties)?;
        let snapshot = atoms.to_core_cloned()?;
        self.with_builtin_or_attached(
            |c| Ok(c.needs_calculation(&snapshot, &props)),
            |s| {
                Ok(!s.state.system.matches(&snapshot)
                    || props.iter().any(|&p| !s.state.results.has(p)))
            },
        )
    }

    fn __repr__(slf: Bound<'_, Self>) -> PyResult<String> {
        let storage = slf.borrow().storage.clone();
        match storage {
            CalculatorStorage::Builtin(arc) => {
                let guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
                Ok(guard.to_string())
            }
            CalculatorStorage::Python(_) => {
                let name = Self::name(slf)?;
                Ok(format!("{}()", name))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FileIOCalculator, VASP, QuantumEspresso, SIESTA
// ---------------------------------------------------------------------------

fn as_file_io(calc: &dyn Calculator) -> &dyn FileIOBackend {
    let any = calc.as_any().expect("FileIOCalculator always implements as_any");
    if let Some(v) = any.downcast_ref::<VaspCalculator>() {
        v
    } else if let Some(q) = any.downcast_ref::<QuantumEspressoCalculator>() {
        q
    } else if let Some(s) = any.downcast_ref::<SiestaCalculator>() {
        s
    } else {
        unreachable!("unknown FileIOBackend concrete type")
    }
}

fn as_file_io_mut(calc: &mut dyn Calculator) -> &mut dyn FileIOBackend {
    let any = calc.as_any_mut().expect("FileIOCalculator always implements as_any_mut");
    if any.is::<VaspCalculator>() {
        any.downcast_mut::<VaspCalculator>().unwrap()
    } else if any.is::<QuantumEspressoCalculator>() {
        any.downcast_mut::<QuantumEspressoCalculator>().unwrap()
    } else if any.is::<SiestaCalculator>() {
        any.downcast_mut::<SiestaCalculator>().unwrap()
    } else {
        unreachable!("unknown FileIOBackend concrete type")
    }
}

#[pyclass(name = "FileIOCalculator", extends = PyCalculator, subclass)]
pub struct PyFileIOCalculator;

impl PyFileIOCalculator {
    fn with_backend<R>(
        slf: PyRef<'_, Self>,
        f: impl FnOnce(&dyn FileIOBackend) -> R,
    ) -> PyResult<R> {
        let CalculatorStorage::Builtin(ref arc) = slf.as_super().storage else {
            return Err(PyRuntimeError::new_err("expected builtin FileIOCalculator"));
        };
        let guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        Ok(f(as_file_io(&*guard)))
    }

    fn with_backend_mut<R>(
        slf: PyRef<'_, Self>,
        f: impl FnOnce(&mut dyn FileIOBackend) -> Result<R>,
    ) -> PyResult<R> {
        let CalculatorStorage::Builtin(ref arc) = slf.as_super().storage else {
            return Err(PyRuntimeError::new_err("expected builtin FileIOCalculator"));
        };
        let mut guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        f(as_file_io_mut(&mut *guard)).map_err(to_py_err)
    }
}

#[pymethods]
impl PyFileIOCalculator {
    #[getter]
    fn directory(slf: PyRef<'_, Self>) -> PyResult<String> {
        Self::with_backend(slf, |b| b.directory().to_string_lossy().into_owned())
    }

    #[setter]
    fn set_directory(slf: PyRef<'_, Self>, value: &str) -> PyResult<()> {
        Self::with_backend_mut(slf, |b| b.set_directory(Path::new(value)))
    }

    #[getter]
    fn command(slf: PyRef<'_, Self>) -> PyResult<String> {
        Self::with_backend(slf, |b| b.command())
    }

    #[setter]
    fn set_command(slf: PyRef<'_, Self>, value: String) -> PyResult<()> {
        Self::with_backend_mut(slf, |b| b.set_command(value))
    }

    #[pyo3(signature = (atoms, directory=None, properties=None))]
    fn write_inputs(
        slf: PyRef<'_, Self>,
        atoms: &PyAtoms,
        directory: Option<&str>,
        properties: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let props = parse_properties(properties)?;
        let snapshot = atoms.to_core_cloned()?;
        let target = Path::new(directory.unwrap_or(""));
        Self::with_backend_mut(slf, |b| b.write_inputs(&snapshot, target, &props))
    }

    #[pyo3(signature = (directory=None))]
    fn read_results(slf: PyRef<'_, Self>, directory: Option<&str>) -> PyResult<()> {
        let source = Path::new(directory.unwrap_or(""));
        Self::with_backend_mut(slf, |b| b.read_results(source))
    }

    #[getter]
    fn last_process<'py>(slf: PyRef<'_, Self>, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        Self::with_backend(slf, |b| {
            let p = b.last_process();
            let out = PyDict::new(py);
            out.set_item("exit_code", p.exit_code)?;
            out.set_item("timed_out", p.timed_out)?;
            out.set_item("signalled", p.signalled)?;
            out.set_item("ok", p.ok())?;
            out.set_item("log_path", p.log_path.to_string_lossy().as_ref())?;
            out.set_item("log_tail", &p.log_tail)?;
            Ok(out)
        })?
    }
}

#[pyclass(name = "VASP", extends = PyFileIOCalculator)]
pub struct PyVASP;

#[pymethods]
impl PyVASP {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let calc = VaspCalculator::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc))
            .add_subclass(PyFileIOCalculator)
            .add_subclass(Self))
    }

    fn poscar_string(slf: Bound<'_, Self>, atoms: &PyAtoms) -> PyResult<String> {
        let snapshot = atoms.to_core_cloned()?;
        let layout = core_vasp_species_layout(&snapshot).map_err(to_py_err)?;
        let base = slf.cast::<PyCalculator>()?;
        let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
            return Err(PyRuntimeError::new_err("expected builtin VASP calculator"));
        };
        let guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        let vasp = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<VaspCalculator>())
            .ok_or_else(|| PyRuntimeError::new_err("not a VaspCalculator"))?;
        vasp.poscar_string(&snapshot, &layout).map_err(to_py_err)
    }

    #[pyo3(signature = (properties=None))]
    fn incar_string(slf: Bound<'_, Self>, properties: Option<&Bound<'_, PyAny>>) -> PyResult<String> {
        let props = parse_properties(properties)?;
        let base = slf.cast::<PyCalculator>()?;
        let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
            return Err(PyRuntimeError::new_err("expected builtin VASP calculator"));
        };
        let guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        let vasp = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<VaspCalculator>())
            .ok_or_else(|| PyRuntimeError::new_err("not a VaspCalculator"))?;
        vasp.incar_string(&props).map_err(to_py_err)
    }

    fn kpoints_string(slf: Bound<'_, Self>) -> PyResult<String> {
        let base = slf.cast::<PyCalculator>()?;
        let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
            return Err(PyRuntimeError::new_err("expected builtin VASP calculator"));
        };
        let guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        let vasp = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<VaspCalculator>())
            .ok_or_else(|| PyRuntimeError::new_err("not a VaspCalculator"))?;
        vasp.kpoints_string().map_err(to_py_err)
    }

    #[staticmethod]
    fn parse_outcar(text: &str) -> PyResult<PyResults> {
        let res = VaspCalculator::parse_outcar(text).map_err(to_py_err)?;
        Ok(PyResults { inner: res })
    }
}

#[pyfunction]
fn vasp_species_layout<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
) -> PyResult<Bound<'py, PyDict>> {
    let snapshot = atoms.to_core_cloned()?;
    let layout = core_vasp_species_layout(&snapshot).map_err(to_py_err)?;
    let out = PyDict::new(py);
    out.set_item("symbols", layout.symbols)?;
    out.set_item("counts", layout.counts)?;
    out.set_item("order", layout.order)?;
    Ok(out)
}

#[pyclass(name = "QuantumEspresso", extends = PyFileIOCalculator)]
pub struct PyQuantumEspresso;

#[pymethods]
impl PyQuantumEspresso {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let calc = QuantumEspressoCalculator::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc))
            .add_subclass(PyFileIOCalculator)
            .add_subclass(Self))
    }

    #[pyo3(signature = (atoms, properties=None))]
    fn input_string(
        slf: Bound<'_, Self>,
        atoms: &PyAtoms,
        properties: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<String> {
        let props = parse_properties(properties)?;
        let snapshot = atoms.to_core_cloned()?;
        let base = slf.cast::<PyCalculator>()?;
        let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
            return Err(PyRuntimeError::new_err(
                "expected builtin QuantumEspresso calculator",
            ));
        };
        let guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        let qe = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<QuantumEspressoCalculator>())
            .ok_or_else(|| PyRuntimeError::new_err("not a QuantumEspressoCalculator"))?;
        qe.input_string(&snapshot, &props).map_err(to_py_err)
    }

    #[staticmethod]
    fn parse_output_text(text: &str) -> PyResult<PyResults> {
        let res = QuantumEspressoCalculator::parse_output_text(text).map_err(to_py_err)?;
        Ok(PyResults { inner: res })
    }

    #[staticmethod]
    fn namelist_for(keyword: &str) -> &'static str {
        QuantumEspressoCalculator::namelist_for(keyword)
    }
}

#[pyclass(name = "SIESTA", extends = PyFileIOCalculator)]
pub struct PySIESTA;

#[pymethods]
impl PySIESTA {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let calc = SiestaCalculator::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc))
            .add_subclass(PyFileIOCalculator)
            .add_subclass(Self))
    }

    fn fdf_string(slf: Bound<'_, Self>, atoms: &PyAtoms) -> PyResult<String> {
        let snapshot = atoms.to_core_cloned()?;
        let base = slf.cast::<PyCalculator>()?;
        let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
            return Err(PyRuntimeError::new_err("expected builtin SIESTA calculator"));
        };
        let guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        let siesta = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<SiestaCalculator>())
            .ok_or_else(|| PyRuntimeError::new_err("not a SiestaCalculator"))?;
        siesta.fdf_string(&snapshot).map_err(to_py_err)
    }

    #[staticmethod]
    fn parse_output_text(text: &str) -> PyResult<PyResults> {
        let res = SiestaCalculator::parse_output_text(text).map_err(to_py_err)?;
        Ok(PyResults { inner: res })
    }
}

// ---------------------------------------------------------------------------
// SinglePointCalculator & LennardJones
// ---------------------------------------------------------------------------

#[pyclass(name = "SinglePointCalculator", extends = PyCalculator)]
pub struct PySinglePointCalculator;

#[pymethods]
impl PySinglePointCalculator {
    #[new]
    #[pyo3(signature = (atoms, **kwargs))]
    fn new(
        atoms: &PyAtoms,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let snapshot = atoms.to_core_cloned()?;
        let res = match kwargs {
            Some(dict) => results_from_dict(dict, Some(snapshot.size()))?,
            None => Results::default(),
        };
        let calc = SinglePointCalculator::new(&snapshot, res);
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc)).add_subclass(Self))
    }

    #[getter]
    fn stored(slf: Bound<'_, Self>) -> PyResult<PyResults> {
        let base = slf.cast::<PyCalculator>()?;
        let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
            return Err(PyRuntimeError::new_err(
                "expected builtin SinglePointCalculator",
            ));
        };
        let guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        let sp = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<SinglePointCalculator>())
            .ok_or_else(|| PyRuntimeError::new_err("not a SinglePointCalculator"))?;
        Ok(PyResults {
            inner: sp.stored().clone(),
        })
    }
}

#[pyfunction]
fn attach_stored_results(atoms: &PyAtoms) -> PyResult<bool> {
    atoms.with_atoms_mut(|a| core_attach_stored_results(a))
}

#[pyclass(name = "LennardJones", extends = PyCalculator)]
pub struct PyLennardJones;

#[pymethods]
impl PyLennardJones {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let calc = LennardJonesCalculator::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc)).add_subclass(Self))
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

static PYTHON_REGISTERED_CALCULATORS: Mutex<Vec<String>> = Mutex::new(Vec::new());

#[pyclass]
struct CalculatorRegistryCleanup;

impl Drop for CalculatorRegistryCleanup {
    fn drop(&mut self) {
        if let Ok(mut names) = PYTHON_REGISTERED_CALCULATORS.lock() {
            for name in names.drain(..) {
                unregister_calculator(&name);
            }
        }
    }
}

#[pyfunction]
#[pyo3(signature = (name_or_spec, parameters=None, **kwargs))]
fn make_calculator(
    py: Python<'_>,
    name_or_spec: &Bound<'_, PyAny>,
    parameters: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let mut settings = match parameters.filter(|o| !o.is_none()) {
        Some(p) => py_to_value(p)?,
        None => Value::empty_map(),
    };
    if let Some(dict) = kwargs {
        if !dict.is_empty() && !settings.is_map() {
            settings = Value::empty_map();
        }
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            settings
                .insert(key, py_to_value(&v)?)
                .map_err(to_py_err)?;
        }
    }

    if let Ok(spec_ref) = name_or_spec.extract::<PyRef<'_, PyCalculatorParameters>>() {
        let mut spec = spec_ref.inner.clone();
        if settings.size() != 0 {
            let mut merged = if spec.parameters.is_map() {
                spec.parameters.clone()
            } else {
                Value::empty_map()
            };
            if let Ok(entries) = settings.as_map() {
                for (k, v) in entries {
                    merged
                        .insert(k.clone(), v.clone())
                        .map_err(to_py_err)?;
                }
            }
            spec.parameters = merged;
        }
        let calc = make_calculator_from_spec(&spec).map_err(to_py_err)?;
        return calculator_arc_to_py(py, calc);
    }

    let name: String = name_or_spec.extract()?;
    let calc = core_make_calculator(&name, &settings).map_err(to_py_err)?;
    calculator_arc_to_py(py, calc)
}

#[pyfunction]
fn registered_calculators() -> Vec<String> {
    core_registered_calculators()
}

#[pyfunction]
fn register_calculator(name: String, factory: Py<PyAny>) -> PyResult<()> {
    let reg_name = name.clone();
    core_register_calculator(
        &name,
        Arc::new(move |params: &Value| {
            Python::attach(|py| -> Result<Arc<Mutex<dyn Calculator>>> {
                let py_params = value_to_py(py, params).map_err(|e| {
                    let msg = e.to_string();
                    stash_py_err(e);
                    FastAtomsError::calculator(msg)
                })?;
                let built = factory.bind(py).call1((py_params,)).map_err(|e| {
                    let msg = e.to_string();
                    stash_py_err(e);
                    FastAtomsError::calculator(msg)
                })?;
                calculator_from_py(py, &built).map_err(|e| {
                    let msg = e.to_string();
                    stash_py_err(e);
                    FastAtomsError::calculator(msg)
                })
            })
        }),
    )
    .map_err(to_py_err)?;
    if let Ok(mut names) = PYTHON_REGISTERED_CALCULATORS.lock() {
        names.push(reg_name);
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProperty>()?;
    m.add_class::<PyResults>()?;
    m.add_function(wrap_pyfunction!(voigt_to_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(matrix_to_voigt, m)?)?;
    m.add_function(wrap_pyfunction!(pressure_from_stress, m)?)?;

    m.add_class::<PyCalculator>()?;
    m.add_class::<PyFileIOCalculator>()?;
    m.add_class::<PyVASP>()?;
    m.add_function(wrap_pyfunction!(vasp_species_layout, m)?)?;
    m.add_class::<PyQuantumEspresso>()?;
    m.add_class::<PySIESTA>()?;
    m.add_class::<PySinglePointCalculator>()?;
    m.add_function(wrap_pyfunction!(attach_stored_results, m)?)?;
    m.add_class::<PyLennardJones>()?;

    m.add_function(wrap_pyfunction!(make_calculator, m)?)?;
    m.add_function(wrap_pyfunction!(registered_calculators, m)?)?;
    m.add_function(wrap_pyfunction!(register_calculator, m)?)?;
    m.add("_calculator_registry_cleanup", CalculatorRegistryCleanup)?;
    Ok(())
}
