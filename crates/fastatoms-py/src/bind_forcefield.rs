use numpy::PyArray1;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use fastatoms_core::core::constraint::DistanceConstraint;
use fastatoms_core::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
use fastatoms_core::forcefield::ewald::{Ewald, EwaldEnergy, EwaldParameters};
use fastatoms_core::forcefield::forcefield::{EnergyBreakdown, ForcefieldCalculator};
use fastatoms_core::forcefield::topology::{
    detect_molecules as core_detect_molecules, LennardJonesSite, Molecule, Topology,
};
use fastatoms_core::forcefield::water::{
    water_box as core_water_box, water_model as core_water_model,
    water_model_names as core_water_model_names, water_molecule as core_water_molecule,
    water_topology as core_water_topology, WaterModel,
};
use fastatoms_core::md::constraints::{ConstraintReport, Constraints};

use crate::bind_atoms::PyAtoms;
use crate::bind_calculators::{CalculatorStorage, PyCalculator};
use crate::helpers::{as_flat_doubles, kwargs_to_value, to_py_err, vec_to_array1, vec_to_array2};

#[pyclass(name = "DistanceConstraint", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyDistanceConstraint {
    pub inner: DistanceConstraint,
}

#[pymethods]
impl PyDistanceConstraint {
    #[new]
    fn new(i: usize, j: usize, length: f64) -> Self {
        Self {
            inner: DistanceConstraint { i, j, length },
        }
    }

    #[getter]
    fn i(&self) -> usize {
        self.inner.i
    }
    #[setter]
    fn set_i(&mut self, v: usize) {
        self.inner.i = v;
    }

    #[getter]
    fn j(&self) -> usize {
        self.inner.j
    }
    #[setter]
    fn set_j(&mut self, v: usize) {
        self.inner.j = v;
    }

    #[getter]
    fn length(&self) -> f64 {
        self.inner.length
    }
    #[setter]
    fn set_length(&mut self, v: f64) {
        self.inner.length = v;
    }

    fn __repr__(&self) -> String {
        format!(
            "DistanceConstraint({}, {}, {})",
            self.inner.i, self.inner.j, self.inner.length
        )
    }
}

#[pyclass(name = "ConstraintReport", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyConstraintReport {
    pub inner: ConstraintReport,
}

#[pymethods]
impl PyConstraintReport {
    #[getter]
    fn iterations(&self) -> i32 {
        self.inner.iterations
    }
    #[getter]
    fn residual(&self) -> f64 {
        self.inner.residual
    }
    #[getter]
    fn converged(&self) -> bool {
        self.inner.converged
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "Constraints", from_py_object)]
#[derive(Clone)]
pub struct PyConstraints {
    pub inner: Constraints,
}

#[pymethods]
impl PyConstraints {
    #[new]
    #[pyo3(signature = (bonds, tolerance=1.0e-10, max_iterations=500))]
    fn new(bonds: Vec<PyDistanceConstraint>, tolerance: f64, max_iterations: i32) -> PyResult<Self> {
        let raw: Vec<DistanceConstraint> = bonds.into_iter().map(|b| b.inner).collect();
        let c = Constraints::new(raw, tolerance, max_iterations).map_err(to_py_err)?;
        Ok(Self { inner: c })
    }

    #[getter]
    fn bonds(&self) -> Vec<PyDistanceConstraint> {
        self.inner
            .bonds()
            .iter()
            .copied()
            .map(|inner| PyDistanceConstraint { inner })
            .collect()
    }

    #[getter]
    fn tolerance(&self) -> f64 {
        self.inner.tolerance()
    }
    #[setter]
    fn set_tolerance(&mut self, value: f64) -> PyResult<()> {
        self.inner.set_tolerance(value).map_err(to_py_err)
    }

    #[getter]
    fn max_iterations(&self) -> i32 {
        self.inner.max_iterations()
    }
    #[setter]
    fn set_max_iterations(&mut self, value: i32) -> PyResult<()> {
        self.inner.set_max_iterations(value).map_err(to_py_err)
    }

    #[getter]
    fn removed_degrees_of_freedom(&self) -> i32 {
        self.inner.removed_degrees_of_freedom()
    }

    fn enforce(&self, atoms: &PyAtoms) -> PyResult<PyConstraintReport> {
        let report = atoms.with_atoms_mut(|a| self.inner.enforce(a).map_err(to_py_err))??;
        Ok(PyConstraintReport { inner: report })
    }

    fn max_deviation(&self, atoms: &PyAtoms) -> PyResult<f64> {
        atoms.with_atoms(|a| self.inner.max_deviation(a))
    }

    fn max_velocity_deviation(
        &self,
        atoms: &PyAtoms,
        velocities: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        let snapshot = atoms.to_core_cloned()?;
        let values = as_flat_doubles(velocities, snapshot.size(), 3, "velocities")?;
        self.inner
            .max_velocity_deviation(&snapshot, &values)
            .map_err(to_py_err)
    }

    fn __len__(&self) -> usize {
        self.inner.size()
    }

    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "Molecule", from_py_object)]
#[derive(Clone)]
pub struct PyMolecule {
    pub inner: Molecule,
}

#[pymethods]
impl PyMolecule {
    #[getter]
    fn atoms(&self) -> Vec<usize> {
        self.inner.atoms.clone()
    }
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
    fn __len__(&self) -> usize {
        self.inner.atoms.len()
    }
    fn __repr__(&self) -> String {
        format!("Molecule('{}', {} atoms)", self.inner.name, self.inner.atoms.len())
    }
}

#[pyclass(name = "Topology", from_py_object)]
#[derive(Clone)]
pub struct PyTopology {
    pub inner: Topology,
}

#[pymethods]
impl PyTopology {
    #[new]
    fn new(natoms: usize) -> Self {
        Self {
            inner: Topology::new(natoms),
        }
    }

    #[getter]
    fn charges<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_to_array1(py, self.inner.charges().to_vec())
    }
    #[getter]
    fn epsilons<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_to_array1(py, self.inner.epsilons().to_vec())
    }
    #[getter]
    fn sigmas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec_to_array1(py, self.inner.sigmas().to_vec())
    }
    #[getter]
    fn molecules(&self) -> Vec<PyMolecule> {
        self.inner
            .molecules()
            .iter()
            .cloned()
            .map(|inner| PyMolecule { inner })
            .collect()
    }
    #[getter]
    fn constraints(&self) -> Vec<PyDistanceConstraint> {
        self.inner
            .constraints()
            .iter()
            .copied()
            .map(|inner| PyDistanceConstraint { inner })
            .collect()
    }
    #[getter]
    fn net_charge(&self) -> f64 {
        self.inner.net_charge()
    }

    fn set_charge(&mut self, atom: usize, charge: f64) -> PyResult<()> {
        self.inner.set_charge(atom, charge).map_err(to_py_err)
    }

    fn set_lennard_jones(&mut self, atom: usize, epsilon: f64, sigma: f64) -> PyResult<()> {
        self.inner
            .set_lennard_jones(atom, LennardJonesSite::new(epsilon, sigma))
            .map_err(to_py_err)
    }

    fn exclude(&mut self, i: usize, j: usize) -> PyResult<()> {
        self.inner.exclude_pair(i, j).map_err(to_py_err)
    }

    fn excluded(&self, i: usize, j: usize) -> bool {
        self.inner.excluded(i, j)
    }

    fn exclude_within_molecules(&mut self) {
        self.inner.exclude_within_molecules();
    }

    fn excluded_pairs(&self) -> Vec<(usize, usize)> {
        self.inner.excluded_pairs().to_vec()
    }

    fn add_constraint(&mut self, i: usize, j: usize, length: f64) -> PyResult<()> {
        self.inner
            .add_constraint(i, j, length)
            .map_err(to_py_err)
    }

    fn __len__(&self) -> usize {
        self.inner.size()
    }

    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, scale=1.2))]
fn detect_molecules(atoms: &PyAtoms, scale: f64) -> PyResult<Vec<PyMolecule>> {
    let snapshot = atoms.to_core_cloned()?;
    let mols = core_detect_molecules(&snapshot, scale).map_err(to_py_err)?;
    Ok(mols.into_iter().map(|inner| PyMolecule { inner }).collect())
}

#[pyclass(name = "WaterModel", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyWaterModel {
    pub inner: &'static WaterModel,
}

#[pymethods]
impl PyWaterModel {
    #[getter]
    fn name(&self) -> &str {
        self.inner.name
    }
    #[getter]
    fn q_oxygen(&self) -> f64 {
        self.inner.q_oxygen
    }
    #[getter]
    fn q_hydrogen(&self) -> f64 {
        self.inner.q_hydrogen
    }
    #[getter]
    fn epsilon_oxygen(&self) -> f64 {
        self.inner.epsilon_oxygen
    }
    #[getter]
    fn sigma_oxygen(&self) -> f64 {
        self.inner.sigma_oxygen
    }
    #[getter]
    fn bond_length(&self) -> f64 {
        self.inner.bond_length
    }
    #[getter]
    fn angle(&self) -> f64 {
        self.inner.angle
    }
    #[getter]
    fn self_energy(&self) -> f64 {
        self.inner.self_energy
    }
    #[getter]
    fn reference(&self) -> &str {
        self.inner.reference
    }
    #[getter]
    fn hydrogen_distance(&self) -> f64 {
        self.inner.hydrogen_distance()
    }
    #[getter]
    fn dipole_moment(&self) -> f64 {
        self.inner.dipole_moment()
    }
    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

fn resolve_water_model(model: Option<&Bound<'_, PyAny>>) -> PyResult<&'static WaterModel> {
    let Some(obj) = model.filter(|o| !o.is_none()) else {
        return core_water_model("spce").map_err(to_py_err);
    };
    if let Ok(m) = obj.extract::<PyWaterModel>() {
        return Ok(m.inner);
    }
    let name: String = obj.extract()?;
    core_water_model(&name).map_err(to_py_err)
}

#[pyfunction]
fn water_model(name: &str) -> PyResult<PyWaterModel> {
    Ok(PyWaterModel {
        inner: core_water_model(name).map_err(to_py_err)?,
    })
}

#[pyfunction]
fn water_model_names() -> Vec<String> {
    core_water_model_names()
}

#[pyfunction]
#[pyo3(signature = (model=None, r#box=20.0))]
#[pyo3(name = "water_molecule")]
fn water_molecule_py(model: Option<&Bound<'_, PyAny>>, r#box: f64) -> PyResult<PyAtoms> {
    let m = resolve_water_model(model)?;
    let atoms = core_water_molecule(m, r#box).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

#[pyfunction]
#[pyo3(signature = (model=None, molecules=32, density=0.997, seed=0))]
fn water_box(
    model: Option<&Bound<'_, PyAny>>,
    molecules: i32,
    density: f64,
    seed: u64,
) -> PyResult<PyAtoms> {
    let m = resolve_water_model(model)?;
    let atoms = core_water_box(m, molecules, density, seed).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

#[pyfunction]
#[pyo3(signature = (atoms, model=None))]
fn water_topology(atoms: &PyAtoms, model: Option<&Bound<'_, PyAny>>) -> PyResult<PyTopology> {
    let m = resolve_water_model(model)?;
    let snapshot = atoms.to_core_cloned()?;
    let topo = core_water_topology(&snapshot, m).map_err(to_py_err)?;
    Ok(PyTopology { inner: topo })
}

#[pyclass(name = "EwaldEnergy", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyEwaldEnergy {
    pub inner: EwaldEnergy,
}

#[pymethods]
impl PyEwaldEnergy {
    #[getter]
    fn real(&self) -> f64 {
        self.inner.real
    }
    #[getter]
    fn reciprocal(&self) -> f64 {
        self.inner.reciprocal
    }
    #[getter]
    #[pyo3(name = "self")]
    fn self_term(&self) -> f64 {
        self.inner.self_term
    }
    #[getter]
    fn excluded(&self) -> f64 {
        self.inner.excluded
    }
    #[getter]
    fn total(&self) -> f64 {
        self.inner.total()
    }
    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyclass(name = "Ewald", from_py_object)]
#[derive(Clone)]
pub struct PyEwald {
    pub inner: Ewald,
}

#[pymethods]
impl PyEwald {
    #[new]
    #[pyo3(signature = (accuracy=1.0e-6, cutoff=0.0, alpha=0.0, kcutoff=0.0))]
    fn new(accuracy: f64, cutoff: f64, alpha: f64, kcutoff: f64) -> PyResult<Self> {
        let params = EwaldParameters {
            accuracy,
            real_cutoff: cutoff,
            alpha,
            kcutoff,
        };
        let ew = Ewald::new(params).map_err(to_py_err)?;
        Ok(Self { inner: ew })
    }

    fn prepare(&mut self, atoms: &PyAtoms) -> PyResult<()> {
        let snapshot = atoms.to_core_cloned()?;
        self.inner.prepare(&snapshot).map_err(to_py_err)
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha()
    }
    #[getter]
    fn cutoff(&self) -> f64 {
        self.inner.real_cutoff()
    }
    #[getter]
    fn kcutoff(&self) -> f64 {
        self.inner.kcutoff()
    }
    #[getter]
    fn kvector_count(&self) -> usize {
        self.inner.kvector_count()
    }
    #[getter]
    fn prepared(&self) -> bool {
        self.inner.prepared()
    }

    fn estimated_error(&self, topology: &PyTopology, volume: f64) -> f64 {
        self.inner.estimated_error(&topology.inner, volume)
    }

    fn compute<'py>(
        &mut self,
        py: Python<'py>,
        atoms: &PyAtoms,
        topology: &PyTopology,
    ) -> PyResult<Bound<'py, PyDict>> {
        let snapshot = atoms.to_core_cloned()?;
        let n = snapshot.size();
        self.inner.prepare(&snapshot).map_err(to_py_err)?;
        let nl = build_neighbor_list(
            &snapshot,
            &NeighborListOptions {
                cutoff: self.inner.real_cutoff(),
                full: true,
                store_vectors: false,
                store_distances: false,
                ..NeighborListOptions::default()
            },
        )
        .map_err(to_py_err)?;
        let result = self
            .inner
            .compute(&snapshot, &topology.inner, &nl, true, true)
            .map_err(to_py_err)?;
        let out = PyDict::new(py);
        out.set_item("energy", PyEwaldEnergy { inner: result.energy })?;
        out.set_item("forces", vec_to_array2(py, result.forces, n, 3)?)?;
        out.set_item("stress", vec_to_array1(py, result.stress.to_vec()))?;
        Ok(out)
    }

    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyclass(name = "EnergyBreakdown", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyEnergyBreakdown {
    pub inner: EnergyBreakdown,
}

#[pymethods]
impl PyEnergyBreakdown {
    #[getter]
    fn lennard_jones(&self) -> f64 {
        self.inner.lennard_jones
    }
    #[getter]
    fn lennard_jones_tail(&self) -> f64 {
        self.inner.lennard_jones_tail
    }
    #[getter]
    fn coulomb(&self) -> PyEwaldEnergy {
        PyEwaldEnergy {
            inner: self.inner.coulomb,
        }
    }
    #[getter]
    #[pyo3(name = "self")]
    fn self_term(&self) -> f64 {
        self.inner.self_term
    }
    #[getter]
    fn total(&self) -> f64 {
        self.inner.total()
    }
    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyclass(name = "Forcefield", extends = PyCalculator)]
pub struct PyForcefield;

impl PyForcefield {
    fn with_ff<R>(
        slf: &Bound<'_, Self>,
        f: impl FnOnce(&ForcefieldCalculator) -> fastatoms_core::error::Result<R>,
    ) -> PyResult<R> {
        let base = slf.cast::<PyCalculator>()?;
        let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
            return Err(PyRuntimeError::new_err("expected builtin Forcefield"));
        };
        let guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        let ff = guard
            .as_any()
            .and_then(|a| a.downcast_ref::<ForcefieldCalculator>())
            .ok_or_else(|| PyRuntimeError::new_err("not a ForcefieldCalculator"))?;
        f(ff).map_err(to_py_err)
    }

    fn with_ff_mut<R>(
        slf: &Bound<'_, Self>,
        f: impl FnOnce(&mut ForcefieldCalculator) -> fastatoms_core::error::Result<R>,
    ) -> PyResult<R> {
        let base = slf.cast::<PyCalculator>()?;
        let CalculatorStorage::Builtin(ref arc) = base.borrow().storage else {
            return Err(PyRuntimeError::new_err("expected builtin Forcefield"));
        };
        let mut guard = arc
            .lock()
            .map_err(|_| PyRuntimeError::new_err("calculator mutex poisoned"))?;
        let ff = guard
            .as_any_mut()
            .and_then(|a| a.downcast_mut::<ForcefieldCalculator>())
            .ok_or_else(|| PyRuntimeError::new_err("not a ForcefieldCalculator"))?;
        f(ff).map_err(to_py_err)
    }
}

#[pymethods]
impl PyForcefield {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyClassInitializer<Self>> {
        let params = kwargs_to_value(kwargs)?;
        let calc = ForcefieldCalculator::new(params).map_err(to_py_err)?;
        Ok(PyClassInitializer::from(PyCalculator::from_builtin(calc)).add_subclass(Self))
    }

    fn prepare(slf: Bound<'_, Self>, atoms: &PyAtoms) -> PyResult<()> {
        let snapshot = atoms.to_core_cloned()?;
        Self::with_ff_mut(&slf, |ff| ff.prepare(&snapshot))
    }

    #[getter]
    fn topology(slf: Bound<'_, Self>) -> PyResult<PyTopology> {
        Self::with_ff(&slf, |ff| Ok(PyTopology { inner: ff.topology()?.clone() }))
    }

    fn set_topology(slf: Bound<'_, Self>, topology: &PyTopology) -> PyResult<()> {
        let topo = topology.inner.clone();
        Self::with_ff_mut(&slf, |ff| {
            ff.set_topology(topo);
            Ok(())
        })
    }

    #[getter]
    fn model(slf: Bound<'_, Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Self::with_ff(&slf, |ff| Ok(ff.model()))?.map_or_else(
            || Ok(py.None()),
            |m| Ok(Bound::new(py, PyWaterModel { inner: m })?.into_any().unbind()),
        )
    }

    #[getter]
    fn ewald(slf: Bound<'_, Self>) -> PyResult<PyEwald> {
        Self::with_ff(&slf, |ff| Ok(PyEwald { inner: ff.ewald().clone() }))
    }

    #[getter]
    fn breakdown(slf: Bound<'_, Self>) -> PyResult<PyEnergyBreakdown> {
        Self::with_ff(&slf, |ff| Ok(PyEnergyBreakdown { inner: *ff.breakdown() }))
    }

    #[getter]
    fn cutoff(slf: Bound<'_, Self>) -> PyResult<f64> {
        Self::with_ff(&slf, |ff| Ok(ff.cutoff()))
    }

    #[getter]
    fn constraints(slf: Bound<'_, Self>) -> PyResult<Vec<PyDistanceConstraint>> {
        Self::with_ff(&slf, |ff| {
            Ok(ff
                .constraints()?
                .iter()
                .copied()
                .map(|inner| PyDistanceConstraint { inner })
                .collect())
        })
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, charges, cutoff=5.5, alpha=None, grid=None, spline_order=4))]
fn spme_evaluate<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    charges: Vec<f64>,
    cutoff: f64,
    alpha: Option<f64>,
    grid: Option<[usize; 3]>,
    spline_order: usize,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let n = core.size();
    let spme = match (alpha, grid) {
        (Some(a), Some(g)) => {
            fastatoms_core::forcefield::spme::Spme::new(cutoff, a, g, spline_order)
                .map_err(to_py_err)?
        }
        _ => {
            let mut auto =
                fastatoms_core::forcefield::spme::Spme::auto(&core, cutoff, 0.5).map_err(to_py_err)?;
            if let Some(a) = alpha {
                auto.alpha = a;
            }
            if let Some(g) = grid {
                auto.grid = [
                    g[0].max(8).next_power_of_two(),
                    g[1].max(8).next_power_of_two(),
                    g[2].max(8).next_power_of_two(),
                ];
            }
            auto.spline_order = spline_order;
            auto
        }
    };
    let res = py.detach(|| spme.evaluate(&core, &charges)).map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("total_energy", res.total_energy)?;
    dict.set_item("real_energy", res.real_energy)?;
    dict.set_item("reciprocal_energy", res.reciprocal_energy)?;
    dict.set_item("self_energy", res.self_energy)?;
    dict.set_item("background_energy", res.background_energy)?;
    dict.set_item("forces", crate::helpers::vec_to_array2(py, res.forces, n, 3)?)?;
    dict.set_item("grid", res.grid)?;
    dict.set_item("alpha", res.alpha)?;
    Ok(dict.unbind())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDistanceConstraint>()?;
    m.add_class::<PyConstraintReport>()?;
    m.add_class::<PyConstraints>()?;
    m.add_class::<PyMolecule>()?;
    m.add_class::<PyTopology>()?;
    m.add_function(wrap_pyfunction!(detect_molecules, m)?)?;
    m.add_class::<PyWaterModel>()?;
    m.add_function(wrap_pyfunction!(water_model, m)?)?;
    m.add_function(wrap_pyfunction!(water_model_names, m)?)?;
    m.add_function(wrap_pyfunction!(water_molecule_py, m)?)?;
    m.add_function(wrap_pyfunction!(water_box, m)?)?;
    m.add_function(wrap_pyfunction!(water_topology, m)?)?;
    m.add_class::<PyEwaldEnergy>()?;
    m.add_class::<PyEwald>()?;
    m.add_class::<PyEnergyBreakdown>()?;
    m.add_class::<PyForcefield>()?;
    m.add_function(wrap_pyfunction!(spme_evaluate, m)?)?;
    Ok(())
}
