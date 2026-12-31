use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyString;

use fastatoms_core::analysis::{
    pressure_tensor as core_pressure_tensor, radial_distribution as core_radial_distribution,
    radial_distribution_frames, structure_factor_debye as core_structure_factor_debye,
    structure_factor_from_rdf as core_structure_factor_from_rdf,
    structure_factor_reciprocal as core_structure_factor_reciprocal,
    surface_tension as core_surface_tension,
    surface_tension_from_pressures as core_surface_tension_from_pressures, RDFOptions,
    RadialDistribution, RadialDistributionAccumulator, StructureFactor, StructureFactorOptions,
    SurfaceTension, MILLI_NEWTON_PER_METRE,
};
use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::vec3::Mat3;
use fastatoms_core::util::text::canonical_key;

use crate::bind_atoms::PyAtoms;
use crate::helpers::{
    as_doubles_vec, extract_mat3, make_view_1d, mat3_to_array, to_py_err, AnalysisError,
};

fn parse_species_selection(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let Some(val) = obj.filter(|o| !o.is_none()) else {
        return Ok(Vec::new());
    };
    if val.is_instance_of::<PyString>() {
        let s: String = val.extract()?;
        return Ok(if s.is_empty() { Vec::new() } else { vec![s] });
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        out.push(item?.extract::<String>()?);
    }
    Ok(out)
}

fn extract_frames(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Atoms>> {
    let mut frames = Vec::new();
    for item in obj.try_iter()? {
        let atom_ref = item?.extract::<PyRef<'_, PyAtoms>>()?;
        frames.push(atom_ref.to_core_cloned()?);
    }
    Ok(frames)
}

#[pyclass(name = "RadialDistribution", from_py_object)]
#[derive(Clone)]
pub struct PyRadialDistribution {
    pub inner: RadialDistribution,
}

#[pymethods]
impl PyRadialDistribution {
    #[getter]
    fn r<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.r.as_ptr();
        let len = borrow.inner.r.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn g<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.g.as_ptr();
        let len = borrow.inner.g.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn counts<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.counts.as_ptr();
        let len = borrow.inner.counts.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn coordination<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.coordination.as_ptr();
        let len = borrow.inner.coordination.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn rmax(&self) -> f64 {
        self.inner.rmax
    }
    #[getter]
    fn bin_width(&self) -> f64 {
        self.inner.bin_width
    }
    #[getter]
    fn frames(&self) -> i32 {
        self.inner.frames
    }
    #[getter]
    fn first_atoms(&self) -> f64 {
        self.inner.first_atoms
    }
    #[getter]
    fn second_atoms(&self) -> f64 {
        self.inner.second_atoms
    }
    #[getter]
    fn density(&self) -> f64 {
        self.inner.density
    }
    #[getter]
    fn volume(&self) -> f64 {
        self.inner.volume
    }
    #[getter]
    fn reliable_rmax(&self) -> f64 {
        self.inner.reliable_rmax
    }
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }
    fn __len__(&self) -> usize {
        self.inner.size()
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyclass(name = "RadialDistributionAccumulator")]
pub struct PyRadialDistributionAccumulator {
    pub inner: RadialDistributionAccumulator,
}

#[pymethods]
impl PyRadialDistributionAccumulator {
    #[new]
    #[pyo3(signature = (rmax=10.0, bins=200, first=None, second=None))]
    fn new(
        rmax: f64,
        bins: i32,
        first: Option<&Bound<'_, PyAny>>,
        second: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let options = RDFOptions {
            rmax,
            bins,
            first: parse_species_selection(first)?,
            second: parse_species_selection(second)?,
        };
        let acc = RadialDistributionAccumulator::new(options).map_err(to_py_err)?;
        Ok(Self { inner: acc })
    }

    #[getter]
    fn frames(&self) -> i32 {
        self.inner.frames()
    }

    fn add(&mut self, atoms: &PyAtoms) -> PyResult<()> {
        let core = atoms.to_core_cloned()?;
        self.inner.add(&core).map_err(to_py_err)
    }

    fn result(&self) -> PyResult<PyRadialDistribution> {
        Ok(PyRadialDistribution {
            inner: self.inner.result().map_err(to_py_err)?,
        })
    }
}

#[pyfunction]
#[pyo3(signature = (atoms_or_frames, rmax=10.0, bins=200, first=None, second=None))]
fn radial_distribution(
    py: Python<'_>,
    atoms_or_frames: &Bound<'_, PyAny>,
    rmax: f64,
    bins: i32,
    first: Option<&Bound<'_, PyAny>>,
    second: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyRadialDistribution> {
    let options = RDFOptions {
        rmax,
        bins,
        first: parse_species_selection(first)?,
        second: parse_species_selection(second)?,
    };
    if let Ok(atoms_ref) = atoms_or_frames.extract::<PyRef<'_, PyAtoms>>() {
        let core = atoms_ref.to_core_cloned()?;
        let rdf = py
            .detach(|| core_radial_distribution(&core, options))
            .map_err(to_py_err)?;
        return Ok(PyRadialDistribution { inner: rdf });
    }
    let frames = extract_frames(atoms_or_frames)?;
    let rdf = py
        .detach(|| radial_distribution_frames(&frames, options))
        .map_err(to_py_err)?;
    Ok(PyRadialDistribution { inner: rdf })
}

#[pyclass(name = "StructureFactor", from_py_object)]
#[derive(Clone)]
pub struct PyStructureFactor {
    pub inner: StructureFactor,
}

#[pymethods]
impl PyStructureFactor {
    #[getter]
    fn q<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.q.as_ptr();
        let len = borrow.inner.q.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn s<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.s.as_ptr();
        let len = borrow.inner.s.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn weight<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.weight.as_ptr();
        let len = borrow.inner.weight.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn frames(&self) -> i32 {
        self.inner.frames
    }
    #[getter]
    fn method(&self) -> &str {
        &self.inner.method
    }
    fn __len__(&self) -> usize {
        self.inner.size()
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyfunction]
#[pyo3(signature = (frames, qmin=0.5, qmax=15.0, points=300, lorch=true, rmax=0.0))]
fn structure_factor_debye(
    py: Python<'_>,
    frames: &Bound<'_, PyAny>,
    qmin: f64,
    qmax: f64,
    points: i32,
    lorch: bool,
    rmax: f64,
) -> PyResult<PyStructureFactor> {
    let list = if let Ok(one) = frames.extract::<PyRef<'_, PyAtoms>>() {
        vec![one.to_core_cloned()?]
    } else {
        extract_frames(frames)?
    };
    let options = StructureFactorOptions {
        qmin,
        qmax,
        points,
        lorch,
        rmax,
    };
    let sf = py
        .detach(|| core_structure_factor_debye(&list, options))
        .map_err(to_py_err)?;
    Ok(PyStructureFactor { inner: sf })
}

#[pyfunction]
#[pyo3(signature = (rdf, qmin=0.5, qmax=15.0, points=300, lorch=true, rmax=0.0))]
fn structure_factor_from_rdf(
    py: Python<'_>,
    rdf: &PyRadialDistribution,
    qmin: f64,
    qmax: f64,
    points: i32,
    lorch: bool,
    rmax: f64,
) -> PyResult<PyStructureFactor> {
    let options = StructureFactorOptions {
        qmin,
        qmax,
        points,
        lorch,
        rmax,
    };
    let rdf_clone = rdf.inner.clone();
    let sf = py
        .detach(|| core_structure_factor_from_rdf(&rdf_clone, options))
        .map_err(to_py_err)?;
    Ok(PyStructureFactor { inner: sf })
}

#[pyfunction]
#[pyo3(signature = (frames, qmax=15.0, bins=300))]
fn structure_factor_reciprocal(
    py: Python<'_>,
    frames: &Bound<'_, PyAny>,
    qmax: f64,
    bins: i32,
) -> PyResult<PyStructureFactor> {
    let list = if let Ok(one) = frames.extract::<PyRef<'_, PyAtoms>>() {
        vec![one.to_core_cloned()?]
    } else {
        extract_frames(frames)?
    };
    let sf = py
        .detach(|| core_structure_factor_reciprocal(&list, qmax, bins))
        .map_err(to_py_err)?;
    Ok(PyStructureFactor { inner: sf })
}

#[pyfunction]
#[pyo3(signature = (source, method="debye", qmin=0.5, qmax=15.0, points=300, lorch=true, rmax=0.0))]
fn structure_factor(
    py: Python<'_>,
    source: &Bound<'_, PyAny>,
    method: &str,
    qmin: f64,
    qmax: f64,
    points: i32,
    lorch: bool,
    rmax: f64,
) -> PyResult<PyStructureFactor> {
    let options = StructureFactorOptions {
        qmin,
        qmax,
        points,
        lorch,
        rmax,
    };
    match canonical_key(method).as_str() {
        "debye" => {
            let list = if let Ok(one) = source.extract::<PyRef<'_, PyAtoms>>() {
                vec![one.to_core_cloned()?]
            } else {
                extract_frames(source)?
            };
            let sf = py
                .detach(|| core_structure_factor_debye(&list, options))
                .map_err(to_py_err)?;
            Ok(PyStructureFactor { inner: sf })
        }
        "reciprocal" => {
            let list = if let Ok(one) = source.extract::<PyRef<'_, PyAtoms>>() {
                vec![one.to_core_cloned()?]
            } else {
                extract_frames(source)?
            };
            let sf = py
                .detach(|| core_structure_factor_reciprocal(&list, qmax, points))
                .map_err(to_py_err)?;
            Ok(PyStructureFactor { inner: sf })
        }
        "rdf" => {
            if let Ok(rdf_ref) = source.extract::<PyRef<'_, PyRadialDistribution>>() {
                let rdf_clone = rdf_ref.inner.clone();
                let sf = py
                    .detach(|| core_structure_factor_from_rdf(&rdf_clone, options))
                    .map_err(to_py_err)?;
                return Ok(PyStructureFactor { inner: sf });
            }
            Err(PyTypeError::new_err(
                "structure_factor(method='rdf') expects a RadialDistribution object",
            ))
        }
        _ => Err(AnalysisError::new_err(format!(
            "'{}' is not a method for structure_factor; use 'debye', 'reciprocal' or 'rdf'",
            method
        ))),
    }
}

#[pyclass(name = "SurfaceTension", from_py_object)]
#[derive(Clone)]
pub struct PySurfaceTension {
    pub inner: SurfaceTension,
}

#[pymethods]
impl PySurfaceTension {
    #[getter]
    fn gamma(&self) -> f64 {
        self.inner.gamma
    }
    #[getter(gamma_mN_per_m)]
    fn gamma_mn_per_m(&self) -> f64 {
        self.inner.gamma_m_n_per_m
    }
    #[getter]
    fn standard_error(&self) -> f64 {
        self.inner.standard_error
    }
    #[getter(standard_error_mN_per_m)]
    fn standard_error_mn_per_m(&self) -> f64 {
        self.inner.standard_error_m_n_per_m
    }
    #[getter]
    fn per_frame<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.per_frame.as_ptr();
        let len = borrow.inner.per_frame.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }
    #[getter]
    fn mean_pressure<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat3_to_array(py, &self.inner.mean_pressure)
    }
    #[getter]
    fn normal(&self) -> i32 {
        self.inner.normal
    }
    #[getter]
    fn frames(&self) -> i32 {
        self.inner.frames
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyfunction]
fn pressure_tensor<'py>(py: Python<'py>, atoms: &PyAtoms) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut working = atoms.to_core_cloned()?;
    let res = py.detach(|| core_pressure_tensor(&mut working));
    atoms.write_back(working)?;
    let mat = res.map_err(to_py_err)?;
    Ok(mat3_to_array(py, &mat))
}

#[pyfunction]
#[pyo3(signature = (pressures, lengths, normal=2))]
fn surface_tension_from_pressures(
    pressures: &Bound<'_, PyAny>,
    lengths: &Bound<'_, PyAny>,
    normal: i32,
) -> PyResult<PySurfaceTension> {
    let mut mats: Vec<Mat3> = Vec::new();
    for item in pressures.try_iter()? {
        mats.push(extract_mat3(&item?)?);
    }
    let lens = as_doubles_vec(lengths, "lengths")?;
    let st = core_surface_tension_from_pressures(&mats, &lens, normal).map_err(to_py_err)?;
    Ok(PySurfaceTension { inner: st })
}

#[pyfunction]
#[pyo3(signature = (frames, normal=2))]
fn surface_tension(
    py: Python<'_>,
    frames: &Bound<'_, PyAny>,
    normal: i32,
) -> PyResult<PySurfaceTension> {
    let mut list = if let Ok(one) = frames.extract::<PyRef<'_, PyAtoms>>() {
        vec![one.to_core_cloned()?]
    } else {
        extract_frames(frames)?
    };
    let st = py
        .detach(|| core_surface_tension(&mut list, normal))
        .map_err(to_py_err)?;
    Ok(PySurfaceTension { inner: st })
}

#[pyfunction]
#[pyo3(signature = (atoms, wavelength_a=1.5406, two_theta_max_deg=90.0, merge_tol_deg=0.05))]
fn powder_xrd<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    wavelength_a: f64,
    two_theta_max_deg: f64,
    merge_tol_deg: f64,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let snap = atoms.to_core_cloned()?;
    let pat = py
        .detach(|| {
            fastatoms_core::analysis::diffraction::powder_xrd(
                &snap,
                wavelength_a,
                two_theta_max_deg,
                merge_tol_deg,
            )
        })
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("wavelength_a", pat.wavelength_a)?;
    dict.set_item(
        "two_theta_deg",
        crate::helpers::vec_to_array1(py, pat.two_theta_deg),
    )?;
    dict.set_item(
        "intensities",
        crate::helpers::vec_to_array1(py, pat.intensities),
    )?;
    dict.set_item(
        "d_spacings_a",
        crate::helpers::vec_to_array1(py, pat.d_spacings_a),
    )?;
    let hkls: Vec<(i32, i32, i32)> = pat.hkls.into_iter().map(|h| (h[0], h[1], h[2])).collect();
    dict.set_item("hkls", hkls)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, wavelength_a=1.5406, two_theta_max_deg=90.0, merge_tol_deg=0.05))]
fn magnetic_neutron_diffraction<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    wavelength_a: f64,
    two_theta_max_deg: f64,
    merge_tol_deg: f64,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let snap = atoms.to_core_cloned()?;
    let pat = py
        .detach(|| {
            fastatoms_core::analysis::diffraction::magnetic_neutron_diffraction(
                &snap,
                wavelength_a,
                two_theta_max_deg,
                merge_tol_deg,
            )
        })
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("wavelength_a", pat.wavelength_a)?;
    dict.set_item(
        "two_theta_deg",
        crate::helpers::vec_to_array1(py, pat.two_theta_deg),
    )?;
    dict.set_item(
        "nuclear_intensities",
        crate::helpers::vec_to_array1(py, pat.nuclear_intensities),
    )?;
    dict.set_item(
        "magnetic_intensities",
        crate::helpers::vec_to_array1(py, pat.magnetic_intensities),
    )?;
    dict.set_item(
        "total_intensities",
        crate::helpers::vec_to_array1(py, pat.total_intensities),
    )?;
    dict.set_item(
        "d_spacings_a",
        crate::helpers::vec_to_array1(py, pat.d_spacings_a),
    )?;
    let hkls: Vec<(i32, i32, i32)> = pat.hkls.into_iter().map(|h| (h[0], h[1], h[2])).collect();
    dict.set_item("hkls", hkls)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, l=6, cutoff=4.0))]
fn steinhardt_ql<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    l: usize,
    cutoff: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let snap = atoms.to_core_cloned()?;
    let vals = py
        .detach(|| fastatoms_core::analysis::diffraction::steinhardt_ql(&snap, l, cutoff))
        .map_err(to_py_err)?;
    Ok(crate::helpers::vec_to_array1(py, vals))
}

#[pyfunction]
#[pyo3(signature = (frames, timestep_fs=1.0, species=None, max_lag=None))]
fn msd<'py>(
    py: Python<'py>,
    frames: &Bound<'_, PyAny>,
    timestep_fs: f64,
    species: Option<i32>,
    max_lag: Option<usize>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let list = extract_frames(frames)?;
    let res = py
        .detach(|| {
            fastatoms_core::analysis::trajectory_analysis::mean_square_displacement(
                &list,
                timestep_fs,
                species,
                max_lag,
            )
        })
        .map_err(to_py_err)?;
    let nlags = res.msd_xyz_a2.len();
    let mut flat_xyz = Vec::with_capacity(3 * nlags);
    for row in &res.msd_xyz_a2 {
        flat_xyz.extend_from_slice(row);
    }
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("times_fs", crate::helpers::vec_to_array1(py, res.times_fs))?;
    dict.set_item("msd_a2", crate::helpers::vec_to_array1(py, res.msd_a2))?;
    dict.set_item(
        "msd_xyz_a2",
        crate::helpers::vec_to_array2(py, flat_xyz, nlags, 3)?,
    )?;
    dict.set_item("diffusion_a2_per_fs", res.diffusion_a2_per_fs)?;
    dict.set_item("diffusion_cm2_per_s", res.diffusion_cm2_per_s)?;
    dict.set_item("natoms", res.natoms)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (frames, timestep_fs=1.0, species=None, max_lag=None))]
fn vacf_vdos<'py>(
    py: Python<'py>,
    frames: &Bound<'_, PyAny>,
    timestep_fs: f64,
    species: Option<i32>,
    max_lag: Option<usize>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let list = extract_frames(frames)?;
    let res = py
        .detach(|| {
            fastatoms_core::analysis::trajectory_analysis::vacf_vdos(
                &list,
                timestep_fs,
                species,
                max_lag,
            )
        })
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("times_fs", crate::helpers::vec_to_array1(py, res.times_fs))?;
    dict.set_item("vacf", crate::helpers::vec_to_array1(py, res.vacf))?;
    dict.set_item(
        "raw_vacf_a2_per_fs2",
        crate::helpers::vec_to_array1(py, res.raw_vacf_a2_per_fs2),
    )?;
    dict.set_item(
        "frequencies_thz",
        crate::helpers::vec_to_array1(py, res.frequencies_thz),
    )?;
    dict.set_item("vdos", crate::helpers::vec_to_array1(py, res.vdos))?;
    dict.set_item("green_kubo_cm2_per_s", res.green_kubo_cm2_per_s)?;
    Ok(dict.unbind())
}

#[pyfunction]
fn common_neighbor_analysis<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    cutoff: f64,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let res = fastatoms_core::analysis::cna::common_neighbor_analysis(&core, cutoff)
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    let names: Vec<&str> = res.structures.iter().map(|s| s.name()).collect();
    dict.set_item("structures", names)?;
    dict.set_item("counts", res.counts)?;
    dict.set_item("fractions", res.fractions)?;
    Ok(dict.unbind())
}

#[pyfunction]
#[pyo3(signature = (atoms, search_cutoff=None))]
fn adaptive_cna<'py>(
    py: Python<'py>,
    atoms: &PyAtoms,
    search_cutoff: Option<f64>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    let core = atoms.to_core_cloned()?;
    let res = fastatoms_core::analysis::cna::adaptive_cna(&core, search_cutoff)
        .map_err(to_py_err)?;
    let dict = pyo3::types::PyDict::new(py);
    let names: Vec<&str> = res.structures.iter().map(|s| s.name()).collect();
    dict.set_item("structures", names)?;
    dict.set_item("counts", res.counts)?;
    dict.set_item("fractions", res.fractions)?;
    Ok(dict.unbind())
}

pub fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "analysis")?;
    sub.add("mN_per_m", MILLI_NEWTON_PER_METRE)?;
    sub.add(
        "CU_KA_WAVELENGTH_A",
        fastatoms_core::analysis::diffraction::CU_KA_WAVELENGTH_A,
    )?;

    sub.add_class::<PyRadialDistribution>()?;
    sub.add_class::<PyRadialDistributionAccumulator>()?;
    sub.add_function(wrap_pyfunction!(radial_distribution, &sub)?)?;
    sub.add("rdf", sub.getattr("radial_distribution")?)?;

    sub.add_class::<PyStructureFactor>()?;
    sub.add_function(wrap_pyfunction!(structure_factor_debye, &sub)?)?;
    sub.add_function(wrap_pyfunction!(structure_factor_from_rdf, &sub)?)?;
    sub.add_function(wrap_pyfunction!(structure_factor_reciprocal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(structure_factor, &sub)?)?;
    sub.add("sq", sub.getattr("structure_factor")?)?;

    sub.add_class::<PySurfaceTension>()?;
    sub.add_function(wrap_pyfunction!(pressure_tensor, &sub)?)?;
    sub.add_function(wrap_pyfunction!(surface_tension_from_pressures, &sub)?)?;
    sub.add_function(wrap_pyfunction!(surface_tension, &sub)?)?;
    sub.add_function(wrap_pyfunction!(powder_xrd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(magnetic_neutron_diffraction, &sub)?)?;
    sub.add_function(wrap_pyfunction!(steinhardt_ql, &sub)?)?;
    sub.add_function(wrap_pyfunction!(msd, &sub)?)?;
    sub.add("mean_square_displacement", sub.getattr("msd")?)?;
    sub.add_function(wrap_pyfunction!(vacf_vdos, &sub)?)?;
    sub.add_function(wrap_pyfunction!(common_neighbor_analysis, &sub)?)?;
    sub.add("cna", sub.getattr("common_neighbor_analysis")?)?;
    sub.add_function(wrap_pyfunction!(adaptive_cna, &sub)?)?;

    // Re-export stress/pressure helpers inside `fastatoms.analysis` as well.
    for name in ["kinetic_stress", "total_stress", "instantaneous_pressure"] {
        if let Ok(obj) = parent.getattr(name) {
            sub.add(name, obj)?;
        }
    }

    parent.add_submodule(&sub)?;
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    modules.set_item("fastatoms._core.analysis", &sub)?;
    Ok(())
}
