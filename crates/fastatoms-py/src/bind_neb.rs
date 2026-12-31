use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::error::FastAtomsError;
use fastatoms_core::neb::{
    closest_approach as core_closest_approach, idpp_interpolate as core_idpp_interpolate,
    insertion_from_string, make_autoneb as core_make_autoneb, make_band as core_make_band,
    tangent_from_string, tangent_name, AutoNEB, AutoNEBParameters, AutoNEBResult, BandProfile,
    IDPPOptions, NEBParameters, NEB,
};
use fastatoms_core::optimize::make_optimizer as core_make_optimizer;

use crate::bind_atoms::PyAtoms;
use crate::bind_io::PySimulationParameters;
use crate::bind_optimize::{PyOptimizationResult, PyOptimizer};
use crate::helpers::{kwargs_to_value, take_stashed_py_err, to_py_err, vec_to_array1, vec_to_array2};

fn band_parameters_from_kwargs(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<NEBParameters> {
    let mut parameters = NEBParameters::default();
    let Some(dict) = kwargs else {
        return Ok(parameters);
    };
    for (k, v) in dict.iter() {
        let key: String = k.extract()?;
        match key.as_str() {
            "k" | "spring_constant" => parameters.spring_constant = v.extract()?,
            "climb" | "climbing" => parameters.climbing = v.extract()?,
            "climb_threshold" => parameters.climb_threshold = v.extract()?,
            "tangent" => {
                let name: String = v.extract()?;
                parameters.tangent = tangent_from_string(&name).map_err(to_py_err)?;
            }
            "variable_springs" => parameters.variable_springs = v.extract()?,
            "spring_softening" => parameters.spring_softening = v.extract()?,
            "minimum_image" => parameters.minimum_image = v.extract()?,
            "fix" | "fixed_atoms" => parameters.fixed_atoms = v.extract()?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "neb: unknown option '{}'",
                    key
                )));
            }
        }
    }
    Ok(parameters)
}

#[pyclass(name = "BandProfile", from_py_object)]
#[derive(Clone)]
pub struct PyBandProfile {
    pub inner: BandProfile,
}

#[pymethods]
impl PyBandProfile {
    #[getter]
    fn energies<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_to_array1(py, self.inner.energies.clone())
    }
    #[getter]
    fn distances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_to_array1(py, self.inner.distances.clone())
    }
    #[getter]
    fn image_fmax<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_to_array1(py, self.inner.image_fmax.clone())
    }
    #[getter]
    fn tangent_forces<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_to_array1(py, self.inner.tangent_forces.clone())
    }
    #[pyo3(signature = (samples=101))]
    fn hermite_spline<'py>(
        &self,
        py: Python<'py>,
        samples: usize,
    ) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let pts = self.inner.hermite_spline(samples);
        let s: Vec<f64> = pts.iter().map(|&(sv, _)| sv).collect();
        let e: Vec<f64> = pts.iter().map(|&(_, ev)| ev).collect();
        (vec_to_array1(py, s), vec_to_array1(py, e))
    }
    fn hermite_saddle(&self) -> (f64, f64) {
        self.inner.hermite_saddle()
    }
    #[getter]
    fn highest(&self) -> usize {
        self.inner.highest
    }
    #[getter]
    fn forward_barrier(&self) -> f64 {
        self.inner.forward_barrier
    }
    #[getter]
    fn reverse_barrier(&self) -> f64 {
        self.inner.reverse_barrier
    }
    #[getter]
    fn reaction_energy(&self) -> f64 {
        self.inner.reaction_energy
    }
    #[getter]
    fn climbing(&self) -> bool {
        self.inner.climbing
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "NEB", from_py_object)]
#[derive(Clone)]
pub struct PyNEB {
    pub inner: Arc<Mutex<NEB>>,
}

impl PyNEB {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, NEB>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("neb mutex poisoned"))
    }
}

#[pymethods]
impl PyNEB {
    #[new]
    #[pyo3(signature = (first, r#final=None, images=5, **kwargs))]
    fn new(
        first: &Bound<'_, PyAny>,
        r#final: Option<&Bound<'_, PyAny>>,
        images: usize,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let params = band_parameters_from_kwargs(kwargs)?;
        if let Some(final_obj) = r#final.filter(|o| !o.is_none()) {
            if images < 3 {
                return Err(crate::helpers::NEBError::new_err(format!(
                    "neb: a band needs at least three images - two endpoints and something between them - but was given {}",
                    images
                )));
            }
            let init_ref = first.extract::<PyRef<'_, PyAtoms>>()?;
            let final_ref = final_obj.extract::<PyRef<'_, PyAtoms>>()?;
            let init_core = init_ref.to_core_cloned()?;
            let final_core = final_ref.to_core_cloned()?;
            let neb = NEB::from_endpoints(&init_core, &final_core, images - 2, params)
                .map_err(to_py_err)?;
            return Ok(Self {
                inner: Arc::new(Mutex::new(neb)),
            });
        }
        let mut frames = Vec::new();
        for item in first.try_iter()? {
            let item = item?;
            let atom_ref = item.extract::<PyRef<'_, PyAtoms>>()?;
            frames.push(atom_ref.to_core_cloned()?);
        }
        let neb = NEB::new(frames, params).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(neb)),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (initial, r#final, images=5, *, minimum_image=true))]
    fn interpolate(
        initial: &PyAtoms,
        r#final: &PyAtoms,
        images: usize,
        minimum_image: bool,
    ) -> PyResult<Vec<PyAtoms>> {
        if images < 3 {
            return Err(crate::helpers::NEBError::new_err(format!(
                "neb: a band needs at least three images - two endpoints and something between them - but was given {}",
                images
            )));
        }
        let a = initial.to_core_cloned()?;
        let b = r#final.to_core_cloned()?;
        let list = NEB::interpolate(&a, &b, images - 2, minimum_image).map_err(to_py_err)?;
        Ok(list.into_iter().map(PyAtoms::from_core).collect())
    }

    #[pyo3(signature = (optimizer=None, **kwargs))]
    fn run(
        &self,
        py: Python<'_>,
        optimizer: Option<&Bound<'_, PyAny>>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyOptimizationResult> {
        let opt_arc = match optimizer.filter(|o| !o.is_none()) {
            None => {
                let mut params = kwargs_to_value(kwargs)?;
                if !params.contains("line_search") {
                    params
                        .insert(
                            "line_search".to_string(),
                            fastatoms_core::io::parameters::Value::String("none".to_string()),
                        )
                        .map_err(to_py_err)?;
                }
                core_make_optimizer("fire", &params).map_err(to_py_err)?
            }
            Some(obj) if obj.is_instance_of::<PyString>() => {
                let alg: String = obj.extract()?;
                let mut params = kwargs_to_value(kwargs)?;
                if !params.contains("line_search") {
                    params
                        .insert(
                            "line_search".to_string(),
                            fastatoms_core::io::parameters::Value::String("none".to_string()),
                        )
                        .map_err(to_py_err)?;
                }
                core_make_optimizer(&alg, &params).map_err(to_py_err)?
            }
            Some(obj) => {
                let opt_ref = obj.extract::<PyRef<'_, PyOptimizer>>().map_err(|_| {
                    PyTypeError::new_err(
                        "optimizer must be an Optimizer instance or algorithm name string",
                    )
                })?;
                Arc::clone(&opt_ref.inner)
            }
        };
        let neb_arc = Arc::clone(&self.inner);
        let res = py.detach(|| {
            let mut neb_guard = neb_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("neb mutex poisoned"))?;
            let mut opt_guard = opt_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("optimizer mutex poisoned"))?;
            neb_guard.run(&mut *opt_guard)
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        Ok(PyOptimizationResult {
            inner: res.map_err(to_py_err)?,
        })
    }

    fn profile(&self, py: Python<'_>) -> PyResult<PyBandProfile> {
        let neb_arc = Arc::clone(&self.inner);
        let res = py.detach(|| {
            let mut guard = neb_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("neb mutex poisoned"))?;
            guard.profile()
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        Ok(PyBandProfile {
            inner: res.map_err(to_py_err)?,
        })
    }

    #[getter]
    fn images(&self) -> PyResult<Vec<PyAtoms>> {
        let count = self.lock()?.size();
        Ok((0..count)
            .map(|idx| PyAtoms::from_neb_image(Arc::clone(&self.inner), idx))
            .collect())
    }

    fn image(&self, index: isize) -> PyResult<PyAtoms> {
        let count = self.lock()?.size() as isize;
        let idx = if index < 0 { index + count } else { index };
        if idx < 0 || idx >= count {
            return Err(PyIndexError::new_err(format!(
                "neb image index {} out of range for {} images",
                index, count
            )));
        }
        Ok(PyAtoms::from_neb_image(
            Arc::clone(&self.inner),
            idx as usize,
        ))
    }

    #[getter]
    fn size(&self) -> PyResult<usize> {
        Ok(self.lock()?.size())
    }
    #[getter]
    fn movable(&self) -> PyResult<usize> {
        Ok(self.lock()?.movable())
    }
    #[getter]
    fn natoms(&self) -> PyResult<usize> {
        Ok(self.lock()?.natoms())
    }
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let guard = self.lock()?;
        let rows = guard.movable() * guard.natoms();
        let flat = guard.positions();
        vec_to_array2(py, flat, rows, 3)
    }
    #[setter]
    fn set_positions(&self, positions: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut guard = self.lock()?;
        let rows = guard.movable() * guard.natoms();
        let flat = crate::helpers::as_flat_doubles(positions, rows, 3, "positions")?;
        guard.set_positions(&flat).map_err(to_py_err)
    }
    #[getter]
    fn is_climbing(&self) -> PyResult<bool> {
        Ok(self.lock()?.is_climbing())
    }

    #[getter]
    fn fmax(&self, py: Python<'_>) -> PyResult<f64> {
        let neb_arc = Arc::clone(&self.inner);
        let res = py.detach(|| {
            let mut guard = neb_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("neb mutex poisoned"))?;
            guard.fmax()
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        res.map_err(to_py_err)
    }

    #[getter]
    fn highest_image(&self, py: Python<'_>) -> PyResult<usize> {
        let neb_arc = Arc::clone(&self.inner);
        let res = py.detach(|| {
            let mut guard = neb_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("neb mutex poisoned"))?;
            guard.highest_image()
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        res.map_err(to_py_err)
    }

    #[getter]
    fn forces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let neb_arc = Arc::clone(&self.inner);
        let (rows, flat) = py
            .detach(|| -> fastatoms_core::error::Result<(usize, Vec<f64>)> {
                let mut guard = neb_arc
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("neb mutex poisoned"))?;
                let rows = guard.movable() * guard.natoms();
                let f = guard.forces()?;
                Ok((rows, f))
            })
            .map_err(|e| take_stashed_py_err().unwrap_or_else(|| to_py_err(e)))?;
        vec_to_array2(py, flat, rows, 3)
    }

    #[getter]
    fn true_forces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let neb_arc = Arc::clone(&self.inner);
        let (rows, flat) = py
            .detach(|| -> fastatoms_core::error::Result<(usize, Vec<f64>)> {
                let mut guard = neb_arc
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("neb mutex poisoned"))?;
                let rows = guard.size() * guard.natoms();
                let f = guard.true_forces()?;
                Ok((rows, f))
            })
            .map_err(|e| take_stashed_py_err().unwrap_or_else(|| to_py_err(e)))?;
        vec_to_array2(py, flat, rows, 3)
    }

    fn tangent<'py>(
        &self,
        py: Python<'py>,
        index: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let neb_arc = Arc::clone(&self.inner);
        let (rows, flat) = py
            .detach(|| -> fastatoms_core::error::Result<(usize, Vec<f64>)> {
                let mut guard = neb_arc
                    .lock()
                    .map_err(|_| FastAtomsError::runtime("neb mutex poisoned"))?;
                let rows = guard.natoms();
                let t = guard.tangent(index)?;
                Ok((rows, t))
            })
            .map_err(|e| take_stashed_py_err().unwrap_or_else(|| to_py_err(e)))?;
        vec_to_array2(py, flat, rows, 3)
    }

    #[getter]
    fn spring_constant(&self) -> PyResult<f64> {
        Ok(self.lock()?.parameters().spring_constant)
    }
    #[setter]
    fn set_spring_constant(&self, v: f64) -> PyResult<()> {
        let mut guard = self.lock()?;
        let mut p = guard.parameters().clone();
        p.spring_constant = v;
        guard.set_parameters(p);
        Ok(())
    }

    #[getter]
    fn climbing(&self) -> PyResult<bool> {
        Ok(self.lock()?.is_climbing())
    }
    #[getter]
    fn climbing_enabled(&self) -> PyResult<bool> {
        Ok(self.lock()?.parameters().climbing)
    }
    #[setter]
    fn set_climbing(&self, v: bool) -> PyResult<()> {
        let mut guard = self.lock()?;
        let mut p = guard.parameters().clone();
        p.climbing = v;
        guard.set_parameters(p);
        Ok(())
    }

    #[getter]
    fn climb_threshold(&self) -> PyResult<f64> {
        Ok(self.lock()?.parameters().climb_threshold)
    }
    #[setter]
    fn set_climb_threshold(&self, v: f64) -> PyResult<()> {
        let mut guard = self.lock()?;
        let mut p = guard.parameters().clone();
        p.climb_threshold = v;
        guard.set_parameters(p);
        Ok(())
    }

    #[getter]
    fn tangent_method(&self) -> PyResult<&'static str> {
        Ok(tangent_name(self.lock()?.parameters().tangent))
    }
    #[setter]
    fn set_tangent_method(&self, v: &str) -> PyResult<()> {
        let t = tangent_from_string(v).map_err(to_py_err)?;
        let mut guard = self.lock()?;
        let mut p = guard.parameters().clone();
        p.tangent = t;
        guard.set_parameters(p);
        Ok(())
    }

    #[getter]
    fn variable_springs(&self) -> PyResult<bool> {
        Ok(self.lock()?.parameters().variable_springs)
    }
    #[setter]
    fn set_variable_springs(&self, v: bool) -> PyResult<()> {
        let mut guard = self.lock()?;
        let mut p = guard.parameters().clone();
        p.variable_springs = v;
        guard.set_parameters(p);
        Ok(())
    }

    #[getter]
    fn minimum_image(&self) -> PyResult<bool> {
        Ok(self.lock()?.parameters().minimum_image)
    }
    #[setter]
    fn set_minimum_image(&self, v: bool) -> PyResult<()> {
        let mut guard = self.lock()?;
        let mut p = guard.parameters().clone();
        p.minimum_image = v;
        guard.set_parameters(p);
        Ok(())
    }

    fn __len__(&self) -> PyResult<usize> {
        Ok(self.lock()?.size())
    }

    fn __getitem__(&self, index: isize) -> PyResult<PyAtoms> {
        self.image(index)
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(self.lock()?.to_string_repr())
    }
}

#[pyclass(name = "AutoNEBResult", from_py_object)]
#[derive(Clone)]
pub struct PyAutoNEBResult {
    pub inner: AutoNEBResult,
}

#[pymethods]
impl PyAutoNEBResult {
    #[getter]
    fn profile(&self) -> PyBandProfile {
        PyBandProfile {
            inner: self.inner.profile.clone(),
        }
    }
    #[getter]
    fn stages(&self) -> i32 {
        self.inner.stages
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
    fn converged(&self) -> bool {
        self.inner.converged
    }
    #[getter]
    fn history(&self) -> Vec<usize> {
        self.inner.history.clone()
    }
    fn __bool__(&self) -> bool {
        self.inner.converged
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "AutoNEB", from_py_object)]
#[derive(Clone)]
pub struct PyAutoNEB {
    pub inner: Arc<Mutex<AutoNEB>>,
}

impl PyAutoNEB {
    fn lock(&self) -> PyResult<std::sync::MutexGuard<'_, AutoNEB>> {
        self.inner
            .lock()
            .map_err(|_| PyRuntimeError::new_err("autoneb mutex poisoned"))
    }
}

#[pymethods]
impl PyAutoNEB {
    #[new]
    #[pyo3(signature = (initial, r#final, **kwargs))]
    fn new(
        py: Python<'_>,
        initial: &PyAtoms,
        r#final: &PyAtoms,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut parameters = AutoNEBParameters::default();
        let remaining = PyDict::new(py);
        if let Some(dict) = kwargs {
            for (k, v) in dict.iter() {
                let key: String = k.extract()?;
                match key.as_str() {
                    "initial_images" | "images" => parameters.initial_images = v.extract()?,
                    "max_images" => parameters.max_images = v.extract()?,
                    "fmax" => parameters.fmax = v.extract()?,
                    "coarse_fmax" => parameters.coarse_fmax = v.extract()?,
                    "max_steps" => parameters.max_steps = v.extract()?,
                    "insert" => {
                        let s: String = v.extract()?;
                        parameters.insert = insertion_from_string(&s).map_err(to_py_err)?;
                    }
                    "climb" => parameters.climb = v.extract()?,
                    "prune" => parameters.prune = v.extract()?,
                    "prune_tolerance" => parameters.prune_tolerance = v.extract()?,
                    "redistribute" => parameters.redistribute = v.extract()?,
                    _ => remaining.set_item(k, v)?,
                }
            }
        }
        let band_params = band_parameters_from_kwargs(Some(&remaining))?;
        let init_core = initial.to_core_cloned()?;
        let final_core = r#final.to_core_cloned()?;
        let autoneb = AutoNEB::new(init_core, final_core, parameters, band_params).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(autoneb)),
        })
    }

    #[pyo3(signature = (optimizer="fire", **kwargs))]
    fn run(
        &self,
        py: Python<'_>,
        optimizer: &str,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyAutoNEBResult> {
        let params = kwargs_to_value(kwargs)?;
        let alg = optimizer.to_string();
        let auto_arc = Arc::clone(&self.inner);
        let res = py.detach(|| {
            let mut guard = auto_arc
                .lock()
                .map_err(|_| FastAtomsError::runtime("autoneb mutex poisoned"))?;
            guard.run(&alg, params)
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        Ok(PyAutoNEBResult {
            inner: res.map_err(to_py_err)?,
        })
    }

    #[getter]
    fn band(&self) -> PyResult<PyNEB> {
        let b = self.lock()?.band().clone();
        Ok(PyNEB {
            inner: Arc::new(Mutex::new(b)),
        })
    }

    fn insert_image(&self, py: Python<'_>) -> PyResult<usize> {
        let arc = self.inner.clone();
        let res = py.detach(move || {
            let mut guard = arc
                .lock()
                .map_err(|_| fastatoms_core::error::FastAtomsError::runtime("autoneb mutex poisoned"))?;
            guard.insert_image()
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        res.map_err(to_py_err)
    }
    fn prune_image(&self, py: Python<'_>) -> PyResult<usize> {
        let arc = self.inner.clone();
        let res = py.detach(move || {
            let mut guard = arc
                .lock()
                .map_err(|_| fastatoms_core::error::FastAtomsError::runtime("autoneb mutex poisoned"))?;
            guard.prune_image()
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        res.map_err(to_py_err)
    }
    fn redistribute(&self, py: Python<'_>) -> PyResult<()> {
        let arc = self.inner.clone();
        let res = py.detach(move || {
            let mut guard = arc
                .lock()
                .map_err(|_| fastatoms_core::error::FastAtomsError::runtime("autoneb mutex poisoned"))?;
            guard.redistribute()
        });
        if let Some(err) = take_stashed_py_err() {
            return Err(err);
        }
        res.map_err(to_py_err)
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!("AutoNEB({} images)", self.lock()?.band().size()))
    }
}

#[pyfunction]
#[pyo3(signature = (initial, r#final, images=7, *, fmax=0.1, max_steps=200, spring_constant=1.0, minimum_image=true))]
fn idpp_interpolate(
    py: Python<'_>,
    initial: &PyAtoms,
    r#final: &PyAtoms,
    images: usize,
    fmax: f64,
    max_steps: i32,
    spring_constant: f64,
    minimum_image: bool,
) -> PyResult<Vec<PyAtoms>> {
    let a: Atoms = initial.to_core_cloned()?;
    let b: Atoms = r#final.to_core_cloned()?;
    let options = IDPPOptions {
        fmax,
        max_steps,
        spring_constant,
        minimum_image,
    };
    let frames = py
        .detach(|| core_idpp_interpolate(&a, &b, images, &options))
        .map_err(to_py_err)?;
    Ok(frames.into_iter().map(PyAtoms::from_core).collect())
}

#[pyfunction]
#[pyo3(signature = (atoms, *, minimum_image=true))]
fn closest_approach(atoms: &PyAtoms, minimum_image: bool) -> PyResult<f64> {
    atoms.with_atoms(|a| core_closest_approach(a, minimum_image))
}

#[pyfunction]
fn make_band(structure: &PyAtoms, simulation: &PySimulationParameters) -> PyResult<PyNEB> {
    let s = structure.to_core_cloned()?;
    let band = core_make_band(&s, &simulation.inner).map_err(to_py_err)?;
    Ok(PyNEB {
        inner: Arc::new(Mutex::new(band)),
    })
}

#[pyfunction]
fn make_autoneb(
    structure: &PyAtoms,
    simulation: &PySimulationParameters,
) -> PyResult<PyAutoNEB> {
    let s = structure.to_core_cloned()?;
    let auto = core_make_autoneb(&s, &simulation.inner).map_err(to_py_err)?;
    Ok(PyAutoNEB {
        inner: Arc::new(Mutex::new(auto)),
    })
}

#[pyfunction]
#[pyo3(signature = (initial, final_atoms, images=5, spring_constant=0.5, pressure_ev_a3=0.0, climbing=true, fmax=0.02, max_steps=200))]
#[allow(clippy::too_many_arguments)]
fn run_ssneb<'py>(
    py: Python<'py>,
    initial: &PyAtoms,
    final_atoms: &PyAtoms,
    images: usize,
    spring_constant: f64,
    pressure_ev_a3: f64,
    climbing: bool,
    fmax: f64,
    max_steps: usize,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let a = initial.to_core_cloned()?;
    let b = final_atoms.to_core_cloned()?;
    let opts = fastatoms_core::neb::ssneb::SsNebOptions {
        spring_constant,
        pressure_ev_a3,
        climbing,
        fmax,
        max_steps,
        ..Default::default()
    };
    let (res, final_imgs) = py
        .detach(move || -> fastatoms_core::error::Result<_> {
            let band = fastatoms_core::neb::ssneb::SolidStateNeb::interpolate(&a, &b, images)?;
            let mut ss = fastatoms_core::neb::ssneb::SolidStateNeb::new(band, opts)?;
            let r = ss.run()?;
            Ok((r, ss.images))
        })
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("converged", res.converged)?;
    dict.set_item("steps", res.steps)?;
    dict.set_item("fmax", res.fmax)?;
    dict.set_item("enthalpies", crate::helpers::vec_to_array1(py, res.enthalpies))?;
    dict.set_item(
        "reaction_coordinates",
        crate::helpers::vec_to_array1(py, res.reaction_coordinates),
    )?;
    dict.set_item("forward_barrier", res.forward_barrier)?;
    dict.set_item("reverse_barrier", res.reverse_barrier)?;
    dict.set_item(
        "images",
        final_imgs.into_iter().map(PyAtoms::from_core).collect::<Vec<_>>(),
    )?;
    Ok(dict.unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBandProfile>()?;
    m.add_class::<PyNEB>()?;
    m.add_class::<PyAutoNEBResult>()?;
    m.add_class::<PyAutoNEB>()?;
    m.add_function(wrap_pyfunction!(idpp_interpolate, m)?)?;
    m.add_function(wrap_pyfunction!(closest_approach, m)?)?;
    m.add_function(wrap_pyfunction!(make_band, m)?)?;
    m.add_function(wrap_pyfunction!(make_autoneb, m)?)?;
    m.add_function(wrap_pyfunction!(run_ssneb, m)?)?;
    Ok(())
}
