use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;

use fastatoms_core::adsorption::{
    known_molecules as core_known_molecules, molecule as core_molecule,
    site_type_from_string, site_type_name, AdsorptionFinder, AdsorptionSite, SiteOptions,
    SiteType,
};
use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::cell::Cell;

use crate::bind_atoms::PyAtoms;
use crate::helpers::{to_py_err, vec3_to_array};

#[pyclass(name = "SiteType", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PySiteType {
    #[pyo3(name = "atop")]
    Atop = 0,
    #[pyo3(name = "bridge")]
    Bridge = 1,
    #[pyo3(name = "hollow")]
    Hollow = 2,
    #[pyo3(name = "four_fold")]
    FourFold = 3,
}

impl From<SiteType> for PySiteType {
    fn from(s: SiteType) -> Self {
        match s {
            SiteType::Atop => Self::Atop,
            SiteType::Bridge => Self::Bridge,
            SiteType::Hollow => Self::Hollow,
            SiteType::FourFold => Self::FourFold,
        }
    }
}

impl From<PySiteType> for SiteType {
    fn from(s: PySiteType) -> Self {
        match s {
            PySiteType::Atop => SiteType::Atop,
            PySiteType::Bridge => SiteType::Bridge,
            PySiteType::Hollow => SiteType::Hollow,
            PySiteType::FourFold => SiteType::FourFold,
        }
    }
}

fn parse_site_type(obj: &Bound<'_, PyAny>) -> PyResult<SiteType> {
    if let Ok(st) = obj.extract::<PySiteType>() {
        return Ok(st.into());
    }
    if let Ok(s) = obj.extract::<String>() {
        return site_type_from_string(&s).map_err(to_py_err);
    }
    Err(PyTypeError::new_err(
        "site type must be a SiteType value or string ('atop', 'bridge', 'hollow', 'four_fold')",
    ))
}

fn coerce_adsorbate(obj: &Bound<'_, PyAny>) -> PyResult<Atoms> {
    if let Ok(a_ref) = obj.extract::<PyRef<'_, PyAtoms>>() {
        return a_ref.to_core_cloned();
    }
    if let Ok(s) = obj.extract::<String>() {
        if let Ok(mol) = core_molecule(&s) {
            return Ok(mol);
        }
        return Atoms::from_symbols(&[s], vec![0.0, 0.0, 0.0], Cell::default()).map_err(to_py_err);
    }
    Err(PyTypeError::new_err(
        "adsorbate must be an Atoms object or known molecule/element symbol",
    ))
}

#[pyclass(name = "AdsorptionSite", from_py_object)]
#[derive(Clone)]
pub struct PyAdsorptionSite {
    pub inner: AdsorptionSite,
}

#[pymethods]
impl PyAdsorptionSite {
    #[getter]
    #[pyo3(name = "type")]
    fn rtype(&self) -> PySiteType {
        self.inner.rtype.into()
    }
    #[getter]
    fn name(&self) -> &'static str {
        site_type_name(self.inner.rtype)
    }
    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_array(py, self.inner.position)
    }
    #[getter]
    fn normal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_array(py, self.inner.normal)
    }
    #[getter]
    fn centre<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_array(py, self.inner.centre)
    }
    #[getter]
    fn atoms(&self) -> Vec<usize> {
        self.inner.atoms.clone()
    }
    #[getter]
    fn unique(&self) -> usize {
        self.inner.unique
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "AdsorptionFinder")]
pub struct PyAdsorptionFinder {
    pub inner: AdsorptionFinder,
}

#[pymethods]
impl PyAdsorptionFinder {
    #[new]
    #[pyo3(signature = (
        surface,
        height=2.0,
        bond_scale=1.25,
        surface_coordination=0,
        atop=true,
        bridge=true,
        hollow=true,
        four_fold=true,
        clearance=0.75,
        tolerance=0.05
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        surface: &PyAtoms,
        height: f64,
        bond_scale: f64,
        surface_coordination: i32,
        atop: bool,
        bridge: bool,
        hollow: bool,
        four_fold: bool,
        clearance: f64,
        tolerance: f64,
    ) -> PyResult<Self> {
        let core = surface.to_core_cloned()?;
        let options = SiteOptions {
            height,
            bond_scale,
            surface_coordination,
            atop,
            bridge,
            hollow,
            four_fold,
            clearance,
            tolerance,
        };
        let finder = AdsorptionFinder::new(core, options).map_err(to_py_err)?;
        Ok(Self { inner: finder })
    }

    #[getter]
    fn surface(&self) -> PyAtoms {
        PyAtoms::from_core(self.inner.surface().clone())
    }
    #[getter]
    fn sites(&self) -> Vec<PyAdsorptionSite> {
        self.inner
            .sites()
            .iter()
            .cloned()
            .map(|inner| PyAdsorptionSite { inner })
            .collect()
    }
    #[getter]
    fn surface_atoms(&self) -> Vec<usize> {
        self.inner.surface_atoms().to_vec()
    }
    #[getter]
    fn unique_sites(&self) -> Vec<usize> {
        self.inner.unique_sites().to_vec()
    }
    fn equivalent_sites(&self, unique: usize) -> PyResult<Vec<usize>> {
        Ok(self
            .inner
            .equivalent_sites(unique)
            .map_err(to_py_err)?
            .to_vec())
    }

    #[pyo3(signature = (stype, unique_only=false))]
    fn sites_of_type(&self, stype: &Bound<'_, PyAny>, unique_only: bool) -> PyResult<Vec<usize>> {
        let parsed = parse_site_type(stype)?;
        Ok(self.inner.sites_of_type(parsed, unique_only))
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    fn place_atom(&self, symbol: &str, site: usize) -> PyResult<PyAtoms> {
        Ok(PyAtoms::from_core(
            self.inner.place_atom(symbol, site).map_err(to_py_err)?,
        ))
    }

    #[pyo3(signature = (adsorbate, site, binding_atom=0, anchor=-1))]
    fn place(
        &self,
        adsorbate: &Bound<'_, PyAny>,
        site: usize,
        binding_atom: usize,
        anchor: isize,
    ) -> PyResult<PyAtoms> {
        let ads = coerce_adsorbate(adsorbate)?;
        Ok(PyAtoms::from_core(
            self.inner
                .place(&ads, site, binding_atom, anchor)
                .map_err(to_py_err)?,
        ))
    }

    #[pyo3(signature = (adsorbate, sites, binding_atom=0, anchor=-1))]
    fn place_many(
        &self,
        adsorbate: &Bound<'_, PyAny>,
        sites: Vec<usize>,
        binding_atom: usize,
        anchor: isize,
    ) -> PyResult<PyAtoms> {
        let ads = coerce_adsorbate(adsorbate)?;
        Ok(PyAtoms::from_core(
            self.inner
                .place_many(&ads, &sites, binding_atom, anchor)
                .map_err(to_py_err)?,
        ))
    }

    #[pyo3(signature = (adsorbate, unique_only=true, binding_atom=0, anchor=-1))]
    fn trajectory(
        &self,
        adsorbate: &Bound<'_, PyAny>,
        unique_only: bool,
        binding_atom: usize,
        anchor: isize,
    ) -> PyResult<Vec<PyAtoms>> {
        if let Ok(sym) = adsorbate.extract::<String>() {
            if let Ok(mol) = core_molecule(&sym) {
                let frames = self
                    .inner
                    .trajectory(&mol, unique_only, binding_atom, anchor)
                    .map_err(to_py_err)?;
                return Ok(frames.into_iter().map(PyAtoms::from_core).collect());
            }
            let frames = self
                .inner
                .trajectory_atom(&sym, unique_only)
                .map_err(to_py_err)?;
            return Ok(frames.into_iter().map(PyAtoms::from_core).collect());
        }
        let ads = coerce_adsorbate(adsorbate)?;
        let frames = self
            .inner
            .trajectory(&ads, unique_only, binding_atom, anchor)
            .map_err(to_py_err)?;
        Ok(frames.into_iter().map(PyAtoms::from_core).collect())
    }

    #[pyo3(signature = (adsorbate, candidates=None, steps=0, binding_atom=0, anchor=-1))]
    fn coverage_series(
        &self,
        adsorbate: &Bound<'_, PyAny>,
        candidates: Option<Vec<usize>>,
        steps: i32,
        binding_atom: usize,
        anchor: isize,
    ) -> PyResult<Vec<PyAtoms>> {
        let ads = coerce_adsorbate(adsorbate)?;
        let sites = candidates.unwrap_or_else(|| self.inner.unique_sites().to_vec());
        let frames = self
            .inner
            .coverage_series(&ads, &sites, steps, binding_atom, anchor)
            .map_err(to_py_err)?;
        Ok(frames.into_iter().map(PyAtoms::from_core).collect())
    }

    #[pyo3(signature = (candidates=None, steps=0))]
    fn coverage_fractions(
        &self,
        candidates: Option<Vec<usize>>,
        steps: i32,
    ) -> PyResult<Vec<f64>> {
        let sites = candidates.unwrap_or_else(|| self.inner.unique_sites().to_vec());
        self.inner
            .coverage_fractions(&sites, steps)
            .map_err(to_py_err)
    }

    fn __len__(&self) -> usize {
        self.inner.sites().len()
    }
    fn __repr__(&self) -> String {
        format!(
            "AdsorptionFinder({} sites, {} unique)",
            self.inner.sites().len(),
            self.inner.unique_sites().len()
        )
    }
}

#[pyfunction]
#[pyo3(signature = (
    surface,
    height=2.0,
    bond_scale=1.25,
    surface_coordination=0,
    atop=true,
    bridge=true,
    hollow=true,
    four_fold=true,
    clearance=0.75,
    tolerance=0.05
))]
#[allow(clippy::too_many_arguments)]
fn find_sites(
    surface: &PyAtoms,
    height: f64,
    bond_scale: f64,
    surface_coordination: i32,
    atop: bool,
    bridge: bool,
    hollow: bool,
    four_fold: bool,
    clearance: f64,
    tolerance: f64,
) -> PyResult<PyAdsorptionFinder> {
    PyAdsorptionFinder::new(
        surface,
        height,
        bond_scale,
        surface_coordination,
        atop,
        bridge,
        hollow,
        four_fold,
        clearance,
        tolerance,
    )
}

#[pyfunction]
fn molecule(name: &str) -> PyResult<PyAtoms> {
    core_molecule(name)
        .map(PyAtoms::from_core)
        .map_err(to_py_err)
}

#[pyfunction]
fn known_molecules() -> Vec<String> {
    core_known_molecules()
}

pub fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "adsorption")?;
    sub.add_class::<PySiteType>()?;
    sub.add_class::<PyAdsorptionSite>()?;
    sub.add_class::<PyAdsorptionFinder>()?;
    sub.add_function(wrap_pyfunction!(find_sites, &sub)?)?;
    sub.add_function(wrap_pyfunction!(molecule, &sub)?)?;
    sub.add_function(wrap_pyfunction!(known_molecules, &sub)?)?;

    parent.add_submodule(&sub)?;
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    modules.set_item("fastatoms._core.adsorption", &sub)?;
    let _ = PyRuntimeError::new_err("");
    Ok(())
}
