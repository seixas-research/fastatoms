use std::cell::RefCell;

use numpy::ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3};
use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayLikeDyn, PyArrayMethods,
    PyReadonlyArray, PyReadwriteArray, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyDict, PyFloat, PyInt, PyList, PySequence, PySlice, PyString, PyTuple,
};

use fastatoms_core::core::vec3::{Mat3, Vec3};
use fastatoms_core::error::FastAtomsError;
use fastatoms_core::io::parameters::Value;

// ---------------------------------------------------------------------------
// Custom Python exceptions (exact hierarchy from python/bindings/module.cpp)
// ---------------------------------------------------------------------------

pyo3::create_exception!(
    _core,
    InputError,
    PyValueError,
    "Bad or malformed simulation input."
);
pyo3::create_exception!(
    _core,
    CalculatorError,
    PyRuntimeError,
    "Calculator failure or missing attachment."
);
pyo3::create_exception!(
    _core,
    PropertyNotImplementedError,
    CalculatorError,
    "Requested property is not implemented by this calculator."
);
pyo3::create_exception!(
    _core,
    MLIPError,
    CalculatorError,
    "Machine-learning potential error."
);
pyo3::create_exception!(
    _core,
    ExtxyzError,
    PyValueError,
    "Extended XYZ or structure I/O error."
);
pyo3::create_exception!(
    _core,
    OptimizerError,
    PyRuntimeError,
    "Geometry optimizer error."
);
pyo3::create_exception!(
    _core,
    DynamicsError,
    PyRuntimeError,
    "Molecular dynamics error."
);
pyo3::create_exception!(
    _core,
    PhononError,
    PyRuntimeError,
    "Phonon calculation error."
);
pyo3::create_exception!(
    _core,
    NEBError,
    PyRuntimeError,
    "Nudged elastic band error."
);
pyo3::create_exception!(
    _core,
    ConstraintError,
    PyValueError,
    "Motion constraint error."
);
pyo3::create_exception!(
    _core,
    BuildError,
    PyValueError,
    "Structure builder error."
);
pyo3::create_exception!(
    _core,
    SymmetryError,
    PyRuntimeError,
    "Crystallographic symmetry error."
);
pyo3::create_exception!(
    _core,
    AnalysisError,
    PyValueError,
    "Trajectory analysis error."
);
pyo3::create_exception!(
    _core,
    ElectronicError,
    PyValueError,
    "Electronic structure analysis error."
);
pyo3::create_exception!(
    _core,
    AdsorptionError,
    PyValueError,
    "Adsorption site analysis error."
);
pyo3::create_exception!(
    _core,
    GlobalOptimizationError,
    PyRuntimeError,
    "Global optimization error."
);

pub fn register_exceptions(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("InputError", py.get_type::<InputError>())?;
    m.add("CalculatorError", py.get_type::<CalculatorError>())?;
    m.add(
        "PropertyNotImplementedError",
        py.get_type::<PropertyNotImplementedError>(),
    )?;
    m.add("MLIPError", py.get_type::<MLIPError>())?;
    m.add("ExtxyzError", py.get_type::<ExtxyzError>())?;
    m.add("OptimizerError", py.get_type::<OptimizerError>())?;
    m.add("DynamicsError", py.get_type::<DynamicsError>())?;
    m.add("PhononError", py.get_type::<PhononError>())?;
    m.add("NEBError", py.get_type::<NEBError>())?;
    m.add("ConstraintError", py.get_type::<ConstraintError>())?;
    m.add("BuildError", py.get_type::<BuildError>())?;
    m.add("SymmetryError", py.get_type::<SymmetryError>())?;
    m.add("AnalysisError", py.get_type::<AnalysisError>())?;
    m.add("ElectronicError", py.get_type::<ElectronicError>())?;
    m.add("AdsorptionError", py.get_type::<AdsorptionError>())?;
    m.add(
        "GlobalOptimizationError",
        py.get_type::<GlobalOptimizationError>(),
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Thread-local stash so Python exceptions raised in callbacks keep their type
// ---------------------------------------------------------------------------

thread_local! {
    static STASHED_PY_ERR: RefCell<Option<PyErr>> = const { RefCell::new(None) };
}

pub fn stash_py_err(err: PyErr) {
    STASHED_PY_ERR.with(|slot| {
        *slot.borrow_mut() = Some(err);
    });
}

pub fn take_stashed_py_err() -> Option<PyErr> {
    STASHED_PY_ERR.with(|slot| slot.borrow_mut().take())
}

pub fn clear_stashed_py_err() {
    STASHED_PY_ERR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

pub fn to_py_err(err: FastAtomsError) -> PyErr {
    if let Some(py_err) = take_stashed_py_err() {
        return py_err;
    }
    match err {
        FastAtomsError::InputError(m) => InputError::new_err(m),
        FastAtomsError::CalculatorError(m) => CalculatorError::new_err(m),
        FastAtomsError::PropertyNotImplementedError(m) => PropertyNotImplementedError::new_err(m),
        FastAtomsError::MLIPError(m) => MLIPError::new_err(m),
        FastAtomsError::ForcefieldError(m) => CalculatorError::new_err(m),
        FastAtomsError::ExtxyzError(m) => ExtxyzError::new_err(m),
        FastAtomsError::OptimizerError(m) => OptimizerError::new_err(m),
        FastAtomsError::DynamicsError(m) => DynamicsError::new_err(m),
        FastAtomsError::PhononError(m) => PhononError::new_err(m),
        FastAtomsError::NEBError(m) => NEBError::new_err(m),
        FastAtomsError::ConstraintError(m) => ConstraintError::new_err(m),
        FastAtomsError::BuildError(m) => BuildError::new_err(m),
        FastAtomsError::SymmetryError(m) => SymmetryError::new_err(m),
        FastAtomsError::AnalysisError(m) => AnalysisError::new_err(m),
        FastAtomsError::ElectronicError(m) => ElectronicError::new_err(m),
        FastAtomsError::AdsorptionError(m) => AdsorptionError::new_err(m),
        FastAtomsError::GlobalOptimizationError(m) => GlobalOptimizationError::new_err(m),
        FastAtomsError::InvalidArgument(m) => PyValueError::new_err(m),
        FastAtomsError::OutOfRange(m) => PyIndexError::new_err(m),
        FastAtomsError::Runtime(m) => PyRuntimeError::new_err(m),
    }
}

// ---------------------------------------------------------------------------
// Zero-copy views and owned NumPy arrays
// ---------------------------------------------------------------------------

/// # Safety
/// Caller must ensure `ptr` points to `len` valid elements owned by `owner`
/// and that the backing buffer is not reallocated while the view is used.
pub unsafe fn make_view_1d<'py, T: numpy::Element>(
    ptr: *const T,
    len: usize,
    owner: Bound<'py, PyAny>,
    writable: bool,
) -> Bound<'py, PyArray1<T>> {
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    };
    let view = ArrayView1::from_shape(len, slice).expect("valid 1d view shape");
    let arr = PyArray1::borrow_from_array(&view, owner);
    if !writable {
        let _readonly: PyReadonlyArray<'py, T, numpy::Ix1> = arr.readwrite().make_nonwriteable();
    }
    arr
}

/// # Safety
/// Caller must ensure `ptr` points to `rows * cols` valid elements owned by `owner`.
pub unsafe fn make_view_2d<'py, T: numpy::Element>(
    ptr: *const T,
    rows: usize,
    cols: usize,
    owner: Bound<'py, PyAny>,
    writable: bool,
) -> Bound<'py, PyArray2<T>> {
    let len = rows * cols;
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    };
    let view = ArrayView2::from_shape((rows, cols), slice).expect("valid 2d view shape");
    let arr = PyArray2::borrow_from_array(&view, owner);
    if !writable {
        let _readonly: PyReadonlyArray<'py, T, numpy::Ix2> = arr.readwrite().make_nonwriteable();
    }
    arr
}

/// # Safety
/// Caller must ensure `ptr` points to `d0 * d1 * d2` valid elements owned by `owner`.
pub unsafe fn make_view_3d<'py, T: numpy::Element>(
    ptr: *const T,
    d0: usize,
    d1: usize,
    d2: usize,
    owner: Bound<'py, PyAny>,
    writable: bool,
) -> Bound<'py, PyArray3<T>> {
    let len = d0 * d1 * d2;
    let slice = if len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(ptr, len)
    };
    let view = ArrayView3::from_shape((d0, d1, d2), slice).expect("valid 3d view shape");
    let arr = PyArray3::borrow_from_array(&view, owner);
    if !writable {
        let _readonly: PyReadonlyArray<'py, T, numpy::Ix3> = arr.readwrite().make_nonwriteable();
    }
    arr
}

pub fn vec_to_array1<'py, T: numpy::Element>(py: Python<'py>, data: Vec<T>) -> Bound<'py, PyArray1<T>> {
    Array1::from(data).into_pyarray(py)
}

pub fn vec_to_array2<'py, T: numpy::Element>(
    py: Python<'py>,
    data: Vec<T>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let arr = Array2::from_shape_vec((rows, cols), data)
        .map_err(|e| PyValueError::new_err(format!("shape error: {}", e)))?;
    Ok(arr.into_pyarray(py))
}

pub fn vec_to_array3<'py, T: numpy::Element>(
    py: Python<'py>,
    data: Vec<T>,
    d0: usize,
    d1: usize,
    d2: usize,
) -> PyResult<Bound<'py, PyArray3<T>>> {
    let arr = Array3::from_shape_vec((d0, d1, d2), data)
        .map_err(|e| PyValueError::new_err(format!("shape error: {}", e)))?;
    Ok(arr.into_pyarray(py))
}

pub fn vec3_to_array<'py>(py: Python<'py>, v: Vec3) -> Bound<'py, PyArray1<f64>> {
    Array1::from(vec![v.x, v.y, v.z]).into_pyarray(py)
}

pub fn mat3_to_array<'py>(py: Python<'py>, m: &Mat3) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_vec((3, 3), m.m.to_vec())
        .expect("3x3 shape")
        .into_pyarray(py)
}

pub fn pbc_to_array<'py>(py: Python<'py>, pbc: [bool; 3]) -> Bound<'py, PyArray1<bool>> {
    Array1::from(vec![pbc[0], pbc[1], pbc[2]]).into_pyarray(py)
}

pub fn make_readonly<'py, T: numpy::Element, D: numpy::ndarray::Dimension>(
    arr: &Bound<'py, numpy::PyArray<T, D>>,
) {
    let rw: PyReadwriteArray<'py, T, D> = arr.readwrite();
    let _ro = rw.make_nonwriteable();
}

// ---------------------------------------------------------------------------
// Array & geometric input parsers (matching helpers.cpp & bindings.hpp)
// ---------------------------------------------------------------------------

fn extract_double_array_checked<'py>(
    obj: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<PyArrayLikeDyn<'py, f64, AllowTypeChange>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<pyo3::types::PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{}: expected an array of floats",
            what
        )));
    }
    obj.extract::<PyArrayLikeDyn<'py, f64, AllowTypeChange>>()
        .map_err(|_| PyTypeError::new_err(format!("{}: expected an array of floats", what)))
}

fn extract_int_array_checked<'py>(
    obj: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<PyArrayLikeDyn<'py, i32, AllowTypeChange>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<pyo3::types::PyBytes>() {
        return Err(PyTypeError::new_err(format!(
            "{}: expected an array of integers",
            what
        )));
    }
    // numpy integer coercion: extract f64? No, PyArray_FromAny with i32 rejects non-numeric strings/objects
    // Reject float arrays when ints are expected? Actually numpy forcecast accepts numeric arrays just like py::array_t<int, forcecast>.
    obj.extract::<PyArrayLikeDyn<'py, i32, AllowTypeChange>>()
        .map_err(|_| PyTypeError::new_err(format!("{}: expected an array of integers", what)))
}

pub fn as_doubles_vec(obj: &Bound<'_, PyAny>, what: &str) -> PyResult<Vec<f64>> {
    let arr = extract_double_array_checked(obj, what)?;
    Ok(arr.as_array().iter().copied().collect())
}

pub fn as_flat_doubles(
    obj: &Bound<'_, PyAny>,
    rows: usize,
    cols: usize,
    what: &str,
) -> PyResult<Vec<f64>> {
    let arr = extract_double_array_checked(obj, what)?;
    let view = arr.as_array();
    let expected = rows * cols;
    if view.len() != expected {
        return Err(PyValueError::new_err(format!(
            "{}: expected {} values (shape ({}, {})), got {}",
            what,
            expected,
            rows,
            cols,
            view.len()
        )));
    }
    Ok(view.iter().copied().collect())
}

pub fn as_flat_ints(obj: &Bound<'_, PyAny>, rows: usize, what: &str) -> PyResult<Vec<i32>> {
    let arr = extract_int_array_checked(obj, what)?;
    let view = arr.as_array();
    if view.len() != rows {
        return Err(PyValueError::new_err(format!(
            "{}: expected {} values, got {}",
            what,
            rows,
            view.len()
        )));
    }
    Ok(view.iter().copied().collect())
}

pub fn extract_vec3(obj: &Bound<'_, PyAny>) -> PyResult<Vec3> {
    let arr = extract_double_array_checked(obj, "Vec3")?;
    let view = arr.as_array();
    if view.ndim() != 1 || view.shape()[0] != 3 {
        return Err(PyValueError::new_err(format!(
            "expected a 3-vector, got shape {:?}",
            view.shape()
        )));
    }
    let vals: Vec<f64> = view.iter().copied().collect();
    Ok(Vec3::new(vals[0], vals[1], vals[2]))
}

pub fn extract_mat3(obj: &Bound<'_, PyAny>) -> PyResult<Mat3> {
    let arr = extract_double_array_checked(obj, "Mat3")?;
    let view = arr.as_array();
    let ndim = view.ndim();
    let shape = view.shape();
    if ndim == 2 && shape[0] == 3 && shape[1] == 3 {
        let vals: Vec<f64> = view.iter().copied().collect();
        return Ok(Mat3::new(
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[8],
        ));
    }
    if ndim == 1 && shape[0] == 9 {
        let vals: Vec<f64> = view.iter().copied().collect();
        return Ok(Mat3::new(
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7], vals[8],
        ));
    }
    if ndim == 1 && shape[0] == 3 {
        let vals: Vec<f64> = view.iter().copied().collect();
        return Ok(Mat3::diagonal(vals[0], vals[1], vals[2]));
    }
    Err(PyValueError::new_err(format!(
        "expected a 3x3 matrix, 9 numbers, or 3 edge lengths, got shape {:?}",
        shape
    )))
}

pub fn parse_pbc(obj: &Bound<'_, PyAny>) -> PyResult<[bool; 3]> {
    if obj.is_instance_of::<PyBool>() {
        let v: bool = obj.extract()?;
        return Ok([v, v, v]);
    }
    if obj.is_instance_of::<PyString>() {
        let text: String = obj.extract()?;
        let mut pbc = [false, false, false];
        for c in text.chars() {
            match c {
                'x' | 'X' => pbc[0] = true,
                'y' | 'Y' => pbc[1] = true,
                'z' | 'Z' => pbc[2] = true,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "pbc: expected some combination of 'x', 'y' and 'z', got '{}'",
                        text
                    )));
                }
            }
        }
        return Ok(pbc);
    }
    let seq = obj.cast::<PySequence>().map_err(|_| {
        PyTypeError::new_err("pbc: expected a bool, a string such as 'xy', or a sequence of 3")
    })?;
    let len = seq.len()?;
    if len != 3 {
        return Err(PyValueError::new_err(format!(
            "pbc: expected 3 values, got {}",
            len
        )));
    }
    Ok([
        seq.get_item(0)?.is_truthy()?,
        seq.get_item(1)?.is_truthy()?,
        seq.get_item(2)?.is_truthy()?,
    ])
}

pub fn resolve_indices(key: &Bound<'_, PyAny>, n: usize) -> PyResult<Vec<usize>> {
    let size = n as isize;
    if let Ok(slice) = key.cast::<PySlice>() {
        let idx = slice.indices(size)?;
        let mut out = Vec::with_capacity(idx.slicelength);
        for k in 0..idx.slicelength {
            out.push((idx.start + (k as isize) * idx.step) as usize);
        }
        return Ok(out);
    }

    // Boolean 1D numpy mask
    if let Ok(untyped) = key.cast::<PyUntypedArray>() {
        if untyped.ndim() == 1 {
            if let Ok(mask) = key.extract::<PyReadonlyArray<'_, bool, numpy::Ix1>>() {
                let slice = mask.as_array();
                if slice.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "boolean mask has {} entries but there are {} atoms",
                        slice.len(),
                        n
                    )));
                }
                let mut out = Vec::new();
                for (k, &flag) in slice.iter().enumerate() {
                    if flag {
                        out.push(k);
                    }
                }
                return Ok(out);
            }
        }
    }

    if !key.is_instance_of::<PyBool>() && key.is_instance_of::<PyInt>() {
        let mut index: isize = key.extract()?;
        if index < 0 {
            index += size;
        }
        if index < 0 || index >= size {
            return Err(PyIndexError::new_err("atom index out of range"));
        }
        return Ok(vec![index as usize]);
    }

    if key.is_instance_of::<PyString>() || key.is_instance_of::<pyo3::types::PyBytes>() {
        return Err(PyTypeError::new_err(
            "indices must be an int, a slice, a boolean mask, or a sequence of ints",
        ));
    }

    let seq = key.cast::<PySequence>().map_err(|_| {
        PyTypeError::new_err(
            "indices must be an int, a slice, a boolean mask, or a sequence of ints",
        )
    })?;
    let mut out = Vec::with_capacity(seq.len()?);
    for item in key.try_iter()? {
        let item = item?;
        let mut index: isize = item.extract()?;
        if index < 0 {
            index += size;
        }
        if index < 0 || index >= size {
            return Err(PyIndexError::new_err("atom index out of range"));
        }
        out.push(index as usize);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// fastatoms_core::io::parameters::Value <-> Python conversion
// ---------------------------------------------------------------------------

pub fn py_to_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if obj.is_instance_of::<PyBool>() {
        return Ok(Value::Bool(obj.extract()?));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(Value::Int(obj.extract()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(Value::Float(obj.extract()?));
    }
    if obj.is_instance_of::<PyString>() {
        return Ok(Value::String(obj.extract()?));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut items = Vec::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let key: String = k.str()?.extract()?;
            items.push((key, py_to_value(&v)?));
        }
        return Ok(Value::Map(items));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let mut items = Vec::with_capacity(obj.len()?);
        for item in obj.try_iter()? {
            items.push(py_to_value(&item?)?);
        }
        return Ok(Value::List(items));
    }
    if obj.cast::<PyUntypedArray>().is_ok() {
        let py_list = obj.call_method0("tolist")?;
        return py_to_value(&py_list);
    }
    // Check numpy scalar (np.floating / np.integer / np.bool_) or Path-like -> fall back to str
    let type_name = obj.get_type().name()?.to_string();
    if type_name.starts_with("bool") && obj.hasattr("item")? {
        if let Ok(b) = obj.call_method0("item")?.extract::<bool>() {
            return Ok(Value::Bool(b));
        }
    }
    if type_name.starts_with("int") || type_name.starts_with("uint") {
        if let Ok(i) = obj.call_method0("item").and_then(|v| v.extract::<i64>()) {
            return Ok(Value::Int(i));
        }
    }
    if type_name.starts_with("float") {
        if let Ok(f) = obj.call_method0("item").and_then(|v| v.extract::<f64>()) {
            return Ok(Value::Float(f));
        }
    }
    Ok(Value::String(obj.str()?.extract()?))
}

pub fn value_to_py<'py>(py: Python<'py>, value: &Value) -> PyResult<Py<PyAny>> {
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(PyBool::new(py, *b).to_owned().into_any().unbind()),
        Value::Int(i) => Ok(i.into_pyobject(py)?.into_any().unbind()),
        Value::Float(f) => Ok(f.into_pyobject(py)?.into_any().unbind()),
        Value::String(s) => Ok(PyString::new(py, s).into_any().unbind()),
        Value::List(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(value_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Map(entries) => {
            let dict = PyDict::new(py);
            for (k, v) in entries {
                dict.set_item(k, value_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

pub fn kwargs_to_value(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Value> {
    let Some(dict) = kwargs else {
        return Ok(Value::empty_map());
    };
    py_to_value(dict.as_any())
}

pub fn type_name_of(obj: &Bound<'_, PyAny>) -> String {
    obj.get_type()
        .name()
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "<unknown>".to_string())
}
