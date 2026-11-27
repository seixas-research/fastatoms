use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2};
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::cell::Cell;
use fastatoms_core::neb::NEB;

use crate::helpers::{
    extract_mat3, extract_vec3, mat3_to_array, parse_pbc, pbc_to_array, to_py_err, vec3_to_array,
};

#[derive(Clone)]
pub enum CellStorage {
    Owned(Cell),
    AtomsRef(Arc<Mutex<Atoms>>),
    NebImage { neb: Arc<Mutex<NEB>>, index: usize },
}

#[pyclass(name = "Cell", from_py_object)]
#[derive(Clone)]
pub struct PyCell {
    pub storage: CellStorage,
}

impl PyCell {
    pub fn from_core(cell: Cell) -> Self {
        Self {
            storage: CellStorage::Owned(cell),
        }
    }

    pub fn from_atoms_arc(atoms: Arc<Mutex<Atoms>>) -> Self {
        Self {
            storage: CellStorage::AtomsRef(atoms),
        }
    }

    pub fn from_neb_image(neb: Arc<Mutex<NEB>>, index: usize) -> Self {
        Self {
            storage: CellStorage::NebImage { neb, index },
        }
    }

    pub fn with_cell<R>(&self, f: impl FnOnce(&Cell) -> R) -> PyResult<R> {
        match &self.storage {
            CellStorage::Owned(c) => Ok(f(c)),
            CellStorage::AtomsRef(arc) => {
                let guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("atoms mutex poisoned"))?;
                Ok(f(guard.cell()))
            }
            CellStorage::NebImage { neb, index } => {
                let guard = neb
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("neb mutex poisoned"))?;
                let atoms = guard.image(*index).map_err(to_py_err)?;
                Ok(f(atoms.cell()))
            }
        }
    }

    pub fn with_cell_mut<R>(&mut self, f: impl FnOnce(&mut Cell) -> R) -> PyResult<R> {
        match &mut self.storage {
            CellStorage::Owned(c) => Ok(f(c)),
            CellStorage::AtomsRef(arc) => {
                let mut guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("atoms mutex poisoned"))?;
                Ok(f(guard.cell_mut()))
            }
            CellStorage::NebImage { neb, index } => {
                let mut guard = neb
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("neb mutex poisoned"))?;
                let atoms = guard.image_mut(*index).map_err(to_py_err)?;
                Ok(f(atoms.cell_mut()))
            }
        }
    }

    pub fn to_core(&self) -> PyResult<Cell> {
        self.with_cell(|c| *c)
    }
}

pub fn cell_from_object(source: &Bound<'_, PyAny>) -> PyResult<Cell> {
    if source.is_none() {
        return Ok(Cell::default());
    }
    if let Ok(cell) = source.extract::<PyRef<'_, PyCell>>() {
        return cell.to_core();
    }
    if !source.is_instance_of::<pyo3::types::PyBool>()
        && (source.is_instance_of::<pyo3::types::PyFloat>()
            || source.is_instance_of::<pyo3::types::PyInt>())
    {
        let a: f64 = source.extract()?;
        return Ok(Cell::cubic(a));
    }
    // Check numpy scalar int/float
    let tname = source.get_type().name().map(|s| s.to_string()).unwrap_or_default();
    if (tname.starts_with("int") || tname.starts_with("float")) && source.hasattr("item")? {
        if let Ok(a) = source.call_method0("item").and_then(|v| v.extract::<f64>()) {
            return Ok(Cell::cubic(a));
        }
    }
    let mat = extract_mat3(source)?;
    Ok(Cell::new(mat, [true, true, true]))
}

#[pymethods]
impl PyCell {
    #[new]
    #[pyo3(signature = (matrix=None, pbc=None))]
    fn new(matrix: Option<&Bound<'_, PyAny>>, pbc: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let Some(mat_obj) = matrix else {
            if let Some(pbc_obj) = pbc {
                if !pbc_obj.is_none() {
                    return Ok(Self::from_core(Cell::new(
                        fastatoms_core::core::vec3::Mat3::default(),
                        parse_pbc(pbc_obj)?,
                    )));
                }
            }
            return Ok(Self::from_core(Cell::default()));
        };
        let mat = extract_mat3(mat_obj)?;
        let flags = match pbc {
            Some(obj) if !obj.is_none() => parse_pbc(obj)?,
            _ => [true, true, true],
        };
        Ok(Self::from_core(Cell::new(mat, flags)))
    }

    #[staticmethod]
    fn cubic(a: f64) -> Self {
        Self::from_core(Cell::cubic(a))
    }

    #[staticmethod]
    fn orthorhombic(a: f64, b: f64, c: f64) -> Self {
        Self::from_core(Cell::orthorhombic(a, b, c))
    }

    #[staticmethod]
    #[pyo3(signature = (a, b, c, alpha=90.0, beta=90.0, gamma=90.0, pbc=None))]
    fn from_parameters(
        a: f64,
        b: f64,
        c: f64,
        alpha: f64,
        beta: f64,
        gamma: f64,
        pbc: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let flags = match pbc {
            Some(obj) if !obj.is_none() => parse_pbc(obj)?,
            _ => [true, true, true],
        };
        let cell = Cell::from_parameters(a, b, c, alpha, beta, gamma, flags).map_err(to_py_err)?;
        Ok(Self::from_core(cell))
    }

    #[getter]
    fn array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.with_cell(|c| mat3_to_array(py, c.matrix()))
    }

    #[setter]
    fn set_array(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let mat = extract_mat3(value)?;
        self.with_cell_mut(|c| c.set_matrix(mat))
    }

    #[getter]
    fn pbc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        self.with_cell(|c| pbc_to_array(py, c.pbc()))
    }

    #[setter]
    fn set_pbc(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let flags = parse_pbc(value)?;
        self.with_cell_mut(|c| c.set_pbc(flags))
    }

    #[getter]
    fn volume(&self) -> PyResult<f64> {
        self.with_cell(|c| c.volume())
    }

    #[getter]
    fn lengths<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.with_cell(|c| vec3_to_array(py, c.lengths()))
    }

    #[getter]
    fn angles<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.with_cell(|c| vec3_to_array(py, c.angles()))
    }

    #[getter]
    fn heights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.with_cell(|c| vec3_to_array(py, c.heights()))
    }

    #[getter]
    fn reciprocal<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.with_cell(|c| mat3_to_array(py, &c.reciprocal()))
    }

    #[getter]
    fn is_invertible(&self) -> PyResult<bool> {
        self.with_cell(|c| c.is_invertible())
    }

    #[pyo3(signature = (tol=1e-10))]
    fn is_orthorhombic(&self, tol: f64) -> PyResult<bool> {
        self.with_cell(|c| c.is_orthorhombic(tol))
    }

    fn scaled<'py>(
        &self,
        py: Python<'py>,
        position: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let r = extract_vec3(position)?;
        self.with_cell(|c| vec3_to_array(py, c.scaled(r)))
    }

    fn cartesian<'py>(
        &self,
        py: Python<'py>,
        scaled: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let s = extract_vec3(scaled)?;
        self.with_cell(|c| vec3_to_array(py, c.cartesian(s)))
    }

    #[pyo3(signature = (position, eps=1e-7))]
    fn wrap<'py>(
        &self,
        py: Python<'py>,
        position: &Bound<'_, PyAny>,
        eps: f64,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let r = extract_vec3(position)?;
        self.with_cell(|c| vec3_to_array(py, c.wrap(r, eps)))
    }

    #[pyo3(signature = (dr, return_offset=false))]
    fn minimum_image<'py>(
        &self,
        py: Python<'py>,
        dr: &Bound<'_, PyAny>,
        return_offset: bool,
    ) -> PyResult<Py<PyAny>> {
        let v = extract_vec3(dr)?;
        self.with_cell(|c| {
            let (image, offset) = c.minimum_image_with_offset(v);
            let arr = vec3_to_array(py, image);
            if !return_offset {
                Ok(arr.into_any().unbind())
            } else {
                let tup = (arr, offset.to_vec()).into_pyobject(py)?;
                Ok(tup.into_any().unbind())
            }
        })?
    }

    fn maximum_unique_cutoff(&self) -> PyResult<f64> {
        self.with_cell(|c| c.maximum_unique_cutoff())
    }

    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let arr = self.with_cell(|c| mat3_to_array(py, c.matrix()))?;
        let mut out = arr.into_any();
        if let Some(dt) = dtype {
            if !dt.is_none() {
                out = out.call_method1("astype", (dt,))?;
            }
        }
        if let Some(cp) = copy {
            if let Ok(false) = cp.extract::<bool>() {
                return Ok(out);
            }
        }
        Ok(out)
    }

    fn __repr__(&self) -> PyResult<String> {
        self.with_cell(|c| c.to_string())
    }

    fn __copy__(&self) -> PyResult<Self> {
        Ok(Self::from_core(self.to_core()?))
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> PyResult<Self> {
        let _ = _memo;
        Ok(Self::from_core(self.to_core()?))
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> PyResult<bool> {
        match op {
            CompareOp::Eq => {
                if let Ok(rhs) = other.extract::<PyRef<'_, PyCell>>() {
                    let a = self.to_core()?;
                    let b = rhs.to_core()?;
                    Ok(*a.matrix() == *b.matrix() && a.pbc() == b.pbc())
                } else {
                    Ok(false)
                }
            }
            CompareOp::Ne => {
                if let Ok(rhs) = other.extract::<PyRef<'_, PyCell>>() {
                    let a = self.to_core()?;
                    let b = rhs.to_core()?;
                    Ok(!(*a.matrix() == *b.matrix() && a.pbc() == b.pbc()))
                } else {
                    Ok(true)
                }
            }
            _ => Err(PyValueError::new_err("Cell does not support ordering comparisons")),
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCell>()?;
    Ok(())
}
