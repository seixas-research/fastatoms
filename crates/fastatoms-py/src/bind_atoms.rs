use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{
    PyBufferError, PyIndexError, PyKeyError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyIterator, PyList, PyString};

use fastatoms_core::calculators::registry::make_calculator;
use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::elements::number_from_symbol;
use fastatoms_core::io::parameters::Value;
use fastatoms_core::neb::NEB;

use crate::bind_calculators::{calculator_arc_to_py, calculator_from_py};
use crate::bind_cell::{cell_from_object, PyCell};
use crate::bind_constraints::{constraint_to_py, set_constraints_on_atoms, PyConstraint};
use crate::helpers::{
    as_doubles_vec, as_flat_doubles, as_flat_ints, extract_vec3, make_view_1d, make_view_2d,
    mat3_to_array, parse_pbc, pbc_to_array, py_to_value, resolve_indices, to_py_err, value_to_py,
    vec3_to_array, vec_to_array1, vec_to_array2,
};

pub fn parse_formula(formula: &str) -> PyResult<Vec<i32>> {
    let bytes = formula.as_bytes();
    let mut numbers = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if !bytes[i].is_ascii_uppercase() {
            return Err(PyValueError::new_err(format!(
                "could not parse chemical formula '{}': expected an element symbol at position {}",
                formula, i
            )));
        }
        let mut end = i + 1;
        while end < bytes.len() && bytes[end].is_ascii_lowercase() {
            end += 1;
        }
        let symbol = &formula[i..end];
        i = end;

        let mut count: usize = 0;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            count = count * 10 + (bytes[i] - b'0') as usize;
            i += 1;
        }
        if count == 0 {
            count = 1;
        }
        let z = number_from_symbol(symbol).map_err(to_py_err)?;
        numbers.extend(std::iter::repeat_n(z, count));
    }
    if numbers.is_empty() {
        return Err(PyValueError::new_err(format!(
            "could not parse chemical formula '{}'",
            formula
        )));
    }
    Ok(numbers)
}

pub fn species_to_numbers(source: &Bound<'_, PyAny>) -> PyResult<Vec<i32>> {
    if source.is_instance_of::<PyString>() {
        let s: String = source.extract()?;
        return parse_formula(&s);
    }
    let mut numbers = Vec::new();
    for item in source.try_iter()? {
        let item = item?;
        if item.is_instance_of::<PyString>() {
            let s: String = item.extract()?;
            numbers.push(number_from_symbol(&s).map_err(to_py_err)?);
        } else {
            let z: i32 = item.extract()?;
            numbers.push(z);
        }
    }
    Ok(numbers)
}

#[derive(Clone)]
pub enum AtomsStorage {
    Owned(Arc<Mutex<Atoms>>),
    NebImage { neb: Arc<Mutex<NEB>>, index: usize },
}

/// RAII guard attached as the NumPy `base` object for zero-copy views into
/// `Atoms` buffers. Keeps `owner` alive and pins the backing buffer against
/// structural reallocation (`append`, `extend`, `del`) until the view is freed.
#[pyclass]
struct BufferPinGuard {
    counter: Arc<AtomicUsize>,
    _owner: Py<PyAny>,
}

impl BufferPinGuard {
    fn new(counter: Arc<AtomicUsize>, owner: Py<PyAny>) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self {
            counter,
            _owner: owner,
        }
    }
}

impl Drop for BufferPinGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

#[pyclass(name = "Atoms", from_py_object)]
#[derive(Clone)]
pub struct PyAtoms {
    pub storage: AtomsStorage,
    active_views: Arc<AtomicUsize>,
}

impl PyAtoms {
    pub fn from_core(atoms: Atoms) -> Self {
        Self {
            storage: AtomsStorage::Owned(Arc::new(Mutex::new(atoms))),
            active_views: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn from_neb_image(neb: Arc<Mutex<NEB>>, index: usize) -> Self {
        Self {
            storage: AtomsStorage::NebImage { neb, index },
            active_views: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn ensure_not_pinned(&self) -> PyResult<()> {
        if self.active_views.load(Ordering::Acquire) > 0 {
            return Err(PyBufferError::new_err(
                "cannot resize Atoms while live zero-copy NumPy views exist; delete the view or use get_positions()",
            ));
        }
        Ok(())
    }

    pub fn with_atoms<R>(&self, f: impl FnOnce(&Atoms) -> R) -> PyResult<R> {
        match &self.storage {
            AtomsStorage::Owned(arc) => {
                let guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("atoms mutex poisoned"))?;
                Ok(f(&guard))
            }
            AtomsStorage::NebImage { neb, index } => {
                let guard = neb
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("neb mutex poisoned"))?;
                let atoms = guard.image(*index).map_err(to_py_err)?;
                Ok(f(atoms))
            }
        }
    }

    pub fn with_atoms_mut<R>(&self, f: impl FnOnce(&mut Atoms) -> R) -> PyResult<R> {
        match &self.storage {
            AtomsStorage::Owned(arc) => {
                let mut guard = arc
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("atoms mutex poisoned"))?;
                Ok(f(&mut guard))
            }
            AtomsStorage::NebImage { neb, index } => {
                let mut guard = neb
                    .lock()
                    .map_err(|_| PyRuntimeError::new_err("neb mutex poisoned"))?;
                let atoms = guard.image_mut(*index).map_err(to_py_err)?;
                Ok(f(atoms))
            }
        }
    }

    pub fn to_core_cloned(&self) -> PyResult<Atoms> {
        self.with_atoms(|a| a.clone())
    }

    pub fn write_back(&self, updated: Atoms) -> PyResult<()> {
        self.with_atoms_mut(|dst| dst.sync_from(updated))
    }

    pub fn run_unlocked<R>(&self, f: impl FnOnce(&mut Atoms) -> fastatoms_core::error::Result<R>) -> PyResult<R> {
        let mut working = self.to_core_cloned()?;
        let res = f(&mut working);
        self.write_back(working)?;
        res.map_err(to_py_err)
    }
}

#[pyclass(name = "Atom")]
pub struct PyAtomProxy {
    pub owner: Py<PyAtoms>,
    pub index: usize,
}

#[pymethods]
impl PyAtomProxy {
    #[getter]
    fn index(&self) -> usize {
        self.index
    }

    #[getter]
    fn atoms(&self, py: Python<'_>) -> Py<PyAtoms> {
        self.owner.clone_ref(py)
    }

    #[getter]
    fn symbol(&self, py: Python<'_>) -> PyResult<String> {
        self.owner
            .borrow(py)
            .with_atoms(|a| a.symbol(self.index).map_err(to_py_err))?
    }

    #[setter]
    fn set_symbol(&self, py: Python<'_>, symbol: &str) -> PyResult<()> {
        let z = number_from_symbol(symbol).map_err(to_py_err)?;
        self.owner
            .borrow(py)
            .with_atoms_mut(|a| a.set_number(self.index, z).map_err(to_py_err))?
    }

    #[getter]
    fn number(&self, py: Python<'_>) -> PyResult<i32> {
        self.owner
            .borrow(py)
            .with_atoms(|a| a.number(self.index))
    }

    #[setter]
    fn set_number(&self, py: Python<'_>, z: i32) -> PyResult<()> {
        self.owner
            .borrow(py)
            .with_atoms_mut(|a| a.set_number(self.index, z).map_err(to_py_err))?
    }

    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let owner_ref = self.owner.borrow(py);
        let ptr = owner_ref.with_atoms(|a| {
            if self.index >= a.size() {
                return Err(PyIndexError::new_err("atom index out of range"));
            }
            Ok(unsafe { a.positions().as_ptr().add(3 * self.index) })
        })??;
        let guard = BufferPinGuard::new(
            owner_ref.active_views.clone(),
            self.owner.bind(py).clone().into_any().unbind(),
        );
        drop(owner_ref);
        let guard_any = Bound::new(py, guard)?.into_any();
        Ok(unsafe { make_view_1d(ptr, 3, guard_any, true) })
    }

    #[setter]
    fn set_position(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let r = extract_vec3(value)?;
        self.owner.borrow(py).with_atoms_mut(|a| {
            if self.index >= a.size() {
                return Err(PyIndexError::new_err("atom index out of range"));
            }
            a.set_position(self.index, r);
            Ok(())
        })?
    }

    #[getter]
    fn mass(&self, py: Python<'_>) -> PyResult<f64> {
        self.owner
            .borrow(py)
            .with_atoms(|a| a.mass(self.index).map_err(to_py_err))?
    }

    #[setter]
    fn set_mass(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.owner.borrow(py).with_atoms_mut(|a| {
            let mut masses = a.masses();
            if self.index >= masses.len() {
                return Err(PyIndexError::new_err("atom index out of range"));
            }
            masses[self.index] = value;
            a.set_masses(&masses).map_err(to_py_err)
        })?
    }

    #[getter]
    fn charge(&self, py: Python<'_>) -> PyResult<f64> {
        self.owner.borrow(py).with_atoms(|a| {
            let q = a.charges();
            if self.index >= q.len() {
                return Err(PyIndexError::new_err("atom index out of range"));
            }
            Ok(q[self.index])
        })?
    }

    #[setter]
    fn set_charge(&self, py: Python<'_>, value: f64) -> PyResult<()> {
        self.owner.borrow(py).with_atoms_mut(|a| {
            let mut charges = a.charges();
            if self.index >= charges.len() {
                return Err(PyIndexError::new_err("atom index out of range"));
            }
            charges[self.index] = value;
            a.set_charges(&charges).map_err(to_py_err)
        })?
    }

    #[getter]
    fn tag(&self, py: Python<'_>) -> PyResult<i32> {
        self.owner.borrow(py).with_atoms(|a| {
            let t = a.tags();
            if self.index >= t.len() {
                return Err(PyIndexError::new_err("atom index out of range"));
            }
            Ok(t[self.index])
        })?
    }

    #[setter]
    fn set_tag(&self, py: Python<'_>, value: i32) -> PyResult<()> {
        self.owner.borrow(py).with_atoms_mut(|a| {
            let mut tags = a.tags();
            if self.index >= tags.len() {
                return Err(PyIndexError::new_err("atom index out of range"));
            }
            tags[self.index] = value;
            a.set_tags(&tags).map_err(to_py_err)
        })?
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.owner.borrow(py).with_atoms(|a| {
            let sym = a.symbol(self.index).map_err(to_py_err)?;
            let r = a.position(self.index);
            Ok(format!(
                "Atom('{}', [{:.6}, {:.6}, {:.6}], index={})",
                sym, r.x, r.y, r.z, self.index
            ))
        })?
    }
}

#[pyclass(name = "AtomsInfo")]
pub struct PyInfoProxy {
    pub owner: Py<PyAtoms>,
}

fn ensure_info_map(atoms: &mut Atoms) {
    if !atoms.info().is_map() {
        let _ = atoms.set_info(Value::empty_map());
    }
}

#[pymethods]
impl PyInfoProxy {
    fn __getitem__(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> {
        let found = self.owner.borrow(py).with_atoms_mut(|a| {
            ensure_info_map(a);
            a.info().find(key).cloned()
        })?;
        match found {
            Some(v) => value_to_py(py, &v),
            None => Err(PyKeyError::new_err(key.to_string())),
        }
    }

    fn __setitem__(&self, py: Python<'_>, key: String, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let val = py_to_value(value)?;
        self.owner.borrow(py).with_atoms_mut(|a| {
            ensure_info_map(a);
            a.info_mut().insert(key, val).map_err(to_py_err)
        })?
    }

    fn __delitem__(&self, py: Python<'_>, key: &str) -> PyResult<()> {
        self.owner.borrow(py).with_atoms_mut(|a| {
            ensure_info_map(a);
            let entries = a.info().as_map().unwrap_or(&[]);
            let mut remaining = Vec::with_capacity(entries.len());
            let mut removed = false;
            for (name, val) in entries {
                if name == key {
                    removed = true;
                } else {
                    remaining.push((name.clone(), val.clone()));
                }
            }
            if !removed {
                return Err(PyKeyError::new_err(key.to_string()));
            }
            a.set_info(Value::Map(remaining)).map_err(to_py_err)
        })?
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        self.owner.borrow(py).with_atoms_mut(|a| {
            ensure_info_map(a);
            a.info().contains(key)
        })
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.owner.borrow(py).with_atoms_mut(|a| {
            ensure_info_map(a);
            a.info().as_map().map(|m| m.len()).unwrap_or(0)
        })
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        let keys = self.keys(py)?;
        let list = PyList::new(py, keys)?;
        list.try_iter()
    }

    fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.owner.borrow(py).with_atoms_mut(|a| {
            ensure_info_map(a);
            a.info()
                .as_map()
                .unwrap_or(&[])
                .iter()
                .map(|(k, _)| k.clone())
                .collect()
        })
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let entries = self.owner.borrow(py).with_atoms_mut(|a| {
            ensure_info_map(a);
            a.info().as_map().unwrap_or(&[]).to_vec()
        })?;
        let out = PyList::empty(py);
        for (k, v) in entries {
            let py_v = value_to_py(py, &v)?;
            out.append((k, py_v))?;
        }
        Ok(out)
    }

    #[pyo3(signature = (key, default=None))]
    fn get(
        &self,
        py: Python<'_>,
        key: &str,
        default: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let found = self.owner.borrow(py).with_atoms_mut(|a| {
            ensure_info_map(a);
            a.info().find(key).cloned()
        })?;
        match found {
            Some(v) => value_to_py(py, &v),
            None => Ok(match default {
                Some(d) => d.clone().unbind(),
                None => py.None(),
            }),
        }
    }

    fn update(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<()> {
        let val = py_to_value(other)?;
        if let Ok(entries) = val.as_map() {
            let items = entries.to_vec();
            self.owner.borrow(py).with_atoms_mut(|a| {
                ensure_info_map(a);
                for (k, v) in items {
                    a.info_mut().insert(k, v).map_err(to_py_err)?;
                }
                Ok(())
            })?
        } else {
            Ok(())
        }
    }

    fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.owner
            .borrow(py)
            .with_atoms_mut(|a| a.set_info(Value::empty_map()).map_err(to_py_err))?
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        self.owner.borrow(py).with_atoms_mut(|a| {
            ensure_info_map(a);
            format!("AtomsInfo({})", a.info().to_string())
        })
    }
}

#[pymethods]
impl PyAtoms {
    #[new]
    #[pyo3(signature = (
        symbols=None,
        positions=None,
        *,
        numbers=None,
        cell=None,
        pbc=None,
        masses=None,
        charges=None,
        tags=None,
        momenta=None,
        velocities=None,
        scaled_positions=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        symbols: Option<&Bound<'_, PyAny>>,
        positions: Option<&Bound<'_, PyAny>>,
        numbers: Option<&Bound<'_, PyAny>>,
        cell: Option<&Bound<'_, PyAny>>,
        pbc: Option<&Bound<'_, PyAny>>,
        masses: Option<&Bound<'_, PyAny>>,
        charges: Option<&Bound<'_, PyAny>>,
        tags: Option<&Bound<'_, PyAny>>,
        momenta: Option<&Bound<'_, PyAny>>,
        velocities: Option<&Bound<'_, PyAny>>,
        scaled_positions: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut z: Vec<i32> = Vec::new();
        if let Some(num_obj) = numbers.filter(|o| !o.is_none()) {
            z = num_obj.extract::<Vec<i32>>()?;
        } else if let Some(sym_obj) = symbols.filter(|o| !o.is_none()) {
            z = species_to_numbers(sym_obj)?;
        }

        let coords_opt = scaled_positions
            .filter(|o| !o.is_none())
            .or_else(|| positions.filter(|o| !o.is_none()));

        let mut natoms = z.len();
        if z.is_empty() {
            if let Some(coords) = coords_opt {
                let flat = as_doubles_vec(coords, "positions").map_err(|_| {
                    PyValueError::new_err("positions must have shape (N, 3)")
                })?;
                if flat.len() % 3 != 0 {
                    return Err(PyValueError::new_err("positions must have shape (N, 3)"));
                }
                natoms = flat.len() / 3;
                z.resize(natoms, 0);
            }
        }

        let r = if let Some(coords) = coords_opt {
            as_flat_doubles(coords, natoms, 3, "positions")?
        } else {
            vec![0.0; 3 * natoms]
        };

        let mut c = match cell {
            Some(obj) => cell_from_object(obj)?,
            None => fastatoms_core::core::cell::Cell::default(),
        };
        if let Some(pbc_obj) = pbc.filter(|o| !o.is_none()) {
            c.set_pbc(parse_pbc(pbc_obj)?);
        } else if c.is_zero() {
            c.set_pbc_all(false);
        }

        let mut atoms = Atoms::new(z, r, c).map_err(to_py_err)?;
        if scaled_positions.is_some_and(|o| !o.is_none()) {
            let frac = atoms.positions().to_vec();
            atoms.set_scaled_positions(&frac).map_err(to_py_err)?;
        }
        if let Some(m) = masses.filter(|o| !o.is_none()) {
            atoms
                .set_masses(&as_flat_doubles(m, natoms, 1, "masses")?)
                .map_err(to_py_err)?;
        }
        if let Some(q) = charges.filter(|o| !o.is_none()) {
            atoms
                .set_charges(&as_flat_doubles(q, natoms, 1, "charges")?)
                .map_err(to_py_err)?;
        }
        if let Some(t) = tags.filter(|o| !o.is_none()) {
            atoms
                .set_tags(&as_flat_ints(t, natoms, "tags")?)
                .map_err(to_py_err)?;
        }
        if let Some(p) = momenta.filter(|o| !o.is_none()) {
            atoms
                .set_momenta(&as_flat_doubles(p, natoms, 3, "momenta")?)
                .map_err(to_py_err)?;
        } else if let Some(v) = velocities.filter(|o| !o.is_none()) {
            atoms
                .set_velocities(&as_flat_doubles(v, natoms, 3, "velocities")?)
                .map_err(to_py_err)?;
        }

        Ok(Self::from_core(atoms))
    }

    fn __len__(&self) -> PyResult<usize> {
        self.with_atoms(|a| a.size())
    }

    fn __repr__(&self) -> PyResult<String> {
        self.with_atoms(|a| a.to_string())
    }

    fn copy(&self) -> PyResult<Self> {
        self.with_atoms(|a| Self::from_core(a.copy_without_calculator()))
    }

    fn __copy__(&self) -> PyResult<Self> {
        self.copy()
    }

    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.copy()
    }

    // ---- Positions ----

    #[getter(positions)]
    fn get_positions_prop<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let py = slf.py();
        let (ptr, natoms, counter) = {
            let borrowed = slf.borrow();
            let (p, n) = borrowed.with_atoms(|a| (a.positions().as_ptr(), a.size()))?;
            (p, n, borrowed.active_views.clone())
        };
        let guard = BufferPinGuard::new(counter, slf.into_any().unbind());
        let guard_any = Bound::new(py, guard)?.into_any();
        Ok(unsafe { make_view_2d(ptr, natoms, 3, guard_any, true) })
    }

    #[getter]
    fn generation(&self) -> PyResult<u64> {
        self.with_atoms(|a| a.generation())
    }

    #[setter(positions)]
    fn set_positions_prop(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let natoms = self.with_atoms(|a| a.size())?;
        let flat = as_flat_doubles(value, natoms, 3, "positions")?;
        self.with_atoms_mut(|a| a.set_positions(&flat).map_err(to_py_err))?
    }

    fn get_positions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (vals, natoms) = self.with_atoms(|a| (a.positions().to_vec(), a.size()))?;
        vec_to_array2(py, vals, natoms, 3)
    }

    fn set_positions(&self, positions: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_positions_prop(positions)
    }

    // ---- Species ----

    #[getter(numbers)]
    fn get_numbers_prop<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let py = slf.py();
        let (ptr, natoms, counter) = {
            let borrowed = slf.borrow();
            let (p, n) = borrowed.with_atoms(|a| (a.numbers().as_ptr(), a.size()))?;
            (p, n, borrowed.active_views.clone())
        };
        let guard = BufferPinGuard::new(counter, slf.into_any().unbind());
        let guard_any = Bound::new(py, guard)?.into_any();
        Ok(unsafe { make_view_1d(ptr, natoms, guard_any, true) })
    }

    #[setter(numbers)]
    fn set_numbers_prop(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let natoms = self.with_atoms(|a| a.size())?;
        let flat = as_flat_ints(value, natoms, "numbers")?;
        self.with_atoms_mut(|a| a.set_numbers(&flat).map_err(to_py_err))?
    }

    fn get_atomic_numbers(&self) -> PyResult<Vec<i32>> {
        self.with_atoms(|a| a.numbers().to_vec())
    }

    fn set_atomic_numbers(&self, numbers: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_numbers_prop(numbers)
    }

    #[getter(symbols)]
    fn get_symbols_prop(&self) -> PyResult<Vec<String>> {
        self.with_atoms(|a| a.symbols())
    }

    #[setter(symbols)]
    fn set_symbols_prop(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let nums = species_to_numbers(value)?;
        self.with_atoms_mut(|a| a.set_numbers(&nums).map_err(to_py_err))?
    }

    fn get_chemical_symbols(&self) -> PyResult<Vec<String>> {
        self.with_atoms(|a| a.symbols())
    }

    fn set_chemical_symbols(&self, symbols: Vec<String>) -> PyResult<()> {
        self.with_atoms_mut(|a| a.set_symbols(&symbols).map_err(to_py_err))?
    }

    fn get_chemical_formula(&self) -> PyResult<String> {
        self.with_atoms(|a| a.formula())
    }

    // ---- Cell and boundary conditions ----

    #[getter(cell)]
    fn get_cell_prop(&self) -> PyCell {
        match &self.storage {
            AtomsStorage::Owned(arc) => PyCell::from_atoms_arc(Arc::clone(arc)),
            AtomsStorage::NebImage { neb, index } => PyCell::from_neb_image(Arc::clone(neb), *index),
        }
    }

    #[setter(cell)]
    fn set_cell_prop(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let c = cell_from_object(value)?;
        self.with_atoms_mut(|a| a.set_cell(c, false).map_err(to_py_err))?
    }

    fn get_cell(&self) -> PyResult<PyCell> {
        self.with_atoms(|a| PyCell::from_core(*a.cell()))
    }

    #[pyo3(signature = (cell, scale_atoms=false))]
    fn set_cell(&self, cell: &Bound<'_, PyAny>, scale_atoms: bool) -> PyResult<()> {
        let c = cell_from_object(cell)?;
        self.with_atoms_mut(|a| a.set_cell(c, scale_atoms).map_err(to_py_err))?
    }

    #[getter(pbc)]
    fn get_pbc_prop<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        self.with_atoms(|a| pbc_to_array(py, a.pbc()))
    }

    #[setter(pbc)]
    fn set_pbc_prop(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let flags = parse_pbc(value)?;
        self.with_atoms_mut(|a| a.set_pbc(flags))
    }

    fn get_pbc<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<bool>>> {
        self.get_pbc_prop(py)
    }

    fn set_pbc(&self, pbc: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_pbc_prop(pbc)
    }

    fn get_volume(&self) -> PyResult<f64> {
        self.with_atoms(|a| a.volume())
    }

    // ---- Fractional coordinates ----

    #[pyo3(signature = (wrap=true))]
    fn get_scaled_positions<'py>(
        &self,
        py: Python<'py>,
        wrap: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (vals, n) = self.with_atoms(|a| Ok::<_, PyErr>((a.scaled_positions(wrap).map_err(to_py_err)?, a.size())))??;
        vec_to_array2(py, vals, n, 3)
    }

    fn set_scaled_positions(&self, scaled_positions: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.with_atoms(|a| a.size())?;
        let flat = as_flat_doubles(scaled_positions, n, 3, "scaled_positions")?;
        self.with_atoms_mut(|a| a.set_scaled_positions(&flat).map_err(to_py_err))?
    }

    #[pyo3(signature = (eps=1e-7))]
    fn wrap(&self, eps: f64) -> PyResult<()> {
        self.with_atoms_mut(|a| a.wrap(eps))
    }

    // ---- Optional arrays ----

    fn get_masses<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let vals = self.with_atoms(|a| a.masses())?;
        Ok(vec_to_array1(py, vals))
    }

    fn set_masses(&self, masses: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let Some(obj) = masses.filter(|o| !o.is_none()) else {
            return self.with_atoms_mut(|a| a.set_masses(&[]).map_err(to_py_err))?;
        };
        let n = self.with_atoms(|a| a.size())?;
        let flat = as_flat_doubles(obj, n, 1, "masses")?;
        self.with_atoms_mut(|a| a.set_masses(&flat).map_err(to_py_err))?
    }

    #[getter(masses)]
    fn get_masses_prop<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        self.get_masses(py)
    }

    #[setter(masses)]
    fn set_masses_prop(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_masses(Some(value))
    }

    #[getter]
    fn has_magmoms(&self) -> PyResult<bool> {
        self.with_atoms(|a| a.has_magmoms())
    }

    fn get_magmoms<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let mm = self.with_atoms(|a| a.magmoms().clone())?;
        match mm {
            fastatoms_core::core::atoms::MagneticMoments::None => Ok(py.None()),
            fastatoms_core::core::atoms::MagneticMoments::Collinear(v) => {
                Ok(vec_to_array1(py, v).into_any().unbind())
            }
            fastatoms_core::core::atoms::MagneticMoments::NonCollinear(vecs) => {
                let n = vecs.len();
                let mut flat = Vec::with_capacity(3 * n);
                for v in vecs {
                    flat.push(v.x);
                    flat.push(v.y);
                    flat.push(v.z);
                }
                Ok(vec_to_array2(py, flat, n, 3)?.into_any().unbind())
            }
        }
    }

    fn get_initial_magnetic_moments<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let (mm, n) = self.with_atoms(|a| (a.magmoms().clone(), a.size()))?;
        match mm {
            fastatoms_core::core::atoms::MagneticMoments::None => {
                Ok(vec_to_array1(py, vec![0.0; n]).into_any().unbind())
            }
            fastatoms_core::core::atoms::MagneticMoments::Collinear(v) => {
                Ok(vec_to_array1(py, v).into_any().unbind())
            }
            fastatoms_core::core::atoms::MagneticMoments::NonCollinear(vecs) => {
                let mut flat = Vec::with_capacity(3 * n);
                for v in vecs {
                    flat.push(v.x);
                    flat.push(v.y);
                    flat.push(v.z);
                }
                Ok(vec_to_array2(py, flat, n, 3)?.into_any().unbind())
            }
        }
    }

    #[pyo3(signature = (magmoms=None))]
    fn set_magmoms(&self, magmoms: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let Some(obj) = magmoms.filter(|o| !o.is_none()) else {
            return self.with_atoms_mut(|a| a.clear_magmoms());
        };
        let n = self.with_atoms(|a| a.size())?;
        // Detect 2D (N, 3) non-collinear vs 1D (N,) collinear
        if let Ok(flat3) = as_flat_doubles(obj, n, 3, "magmoms") {
            let mut vecs = Vec::with_capacity(n);
            for c in flat3.chunks_exact(3) {
                vecs.push(fastatoms_core::core::vec3::Vec3::new(c[0], c[1], c[2]));
            }
            return self.with_atoms_mut(|a| a.set_noncollinear_magmoms(vecs).map_err(to_py_err))?;
        }
        let flat1 = as_flat_doubles(obj, n, 1, "magmoms")?;
        self.with_atoms_mut(|a| a.set_collinear_magmoms(flat1).map_err(to_py_err))?
    }

    #[pyo3(signature = (magmoms=None))]
    fn set_initial_magnetic_moments(&self, magmoms: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.set_magmoms(magmoms)
    }

    #[getter(magmoms)]
    fn get_magmoms_prop<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        self.get_magmoms(py)
    }

    #[setter(magmoms)]
    fn set_magmoms_prop(&self, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        self.set_magmoms(value)
    }

    fn get_momenta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (vals, n) = self.with_atoms(|a| (a.momenta(), a.size()))?;
        vec_to_array2(py, vals, n, 3)
    }

    fn set_momenta(&self, momenta: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let Some(obj) = momenta.filter(|o| !o.is_none()) else {
            return self.with_atoms_mut(|a| a.set_momenta(&[]).map_err(to_py_err))?;
        };
        let n = self.with_atoms(|a| a.size())?;
        let flat = as_flat_doubles(obj, n, 3, "momenta")?;
        self.with_atoms_mut(|a| a.set_momenta(&flat).map_err(to_py_err))?
    }

    fn get_velocities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (vals, n) = self.with_atoms(|a| (a.velocities(), a.size()))?;
        vec_to_array2(py, vals, n, 3)
    }

    fn set_velocities(&self, velocities: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let Some(obj) = velocities.filter(|o| !o.is_none()) else {
            return self.with_atoms_mut(|a| a.set_momenta(&[]).map_err(to_py_err))?;
        };
        let n = self.with_atoms(|a| a.size())?;
        let flat = as_flat_doubles(obj, n, 3, "velocities")?;
        self.with_atoms_mut(|a| a.set_velocities(&flat).map_err(to_py_err))?
    }

    fn get_charges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let vals = self.with_atoms(|a| a.charges())?;
        Ok(vec_to_array1(py, vals))
    }

    fn set_charges(&self, charges: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let Some(obj) = charges.filter(|o| !o.is_none()) else {
            return self.with_atoms_mut(|a| a.set_charges(&[]).map_err(to_py_err))?;
        };
        let n = self.with_atoms(|a| a.size())?;
        let flat = as_flat_doubles(obj, n, 1, "charges")?;
        self.with_atoms_mut(|a| a.set_charges(&flat).map_err(to_py_err))?
    }

    fn get_tags<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<i32>>> {
        let vals = self.with_atoms(|a| a.tags())?;
        Ok(vec_to_array1(py, vals))
    }

    fn set_tags(&self, tags: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let Some(obj) = tags.filter(|o| !o.is_none()) else {
            return self.with_atoms_mut(|a| a.set_tags(&[]).map_err(to_py_err))?;
        };
        let n = self.with_atoms(|a| a.size())?;
        let flat = as_flat_ints(obj, n, "tags")?;
        self.with_atoms_mut(|a| a.set_tags(&flat).map_err(to_py_err))?
    }

    fn set_array(&self, name: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.with_atoms(|a| a.size())?;
        let flat = as_doubles_vec(data, "set_array")?;
        if n == 0 || flat.len() % n != 0 {
            return Err(PyValueError::new_err(format!(
                "set_array: {} values do not divide evenly among {} atoms",
                flat.len(),
                n
            )));
        }
        let ncols = flat.len() / n;
        self.with_atoms_mut(|a| a.set_array(name, flat, ncols).map_err(to_py_err))?
    }

    fn get_array<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Py<PyAny>> {
        let (data, ncols, n) = self.with_atoms(|a| {
            let arr = a.array(name).map_err(to_py_err)?;
            Ok::<_, PyErr>((arr.data.clone(), arr.ncols, a.size()))
        })??;
        if ncols == 1 {
            Ok(vec_to_array1(py, data).into_any().unbind())
        } else {
            Ok(vec_to_array2(py, data, n, ncols)?.into_any().unbind())
        }
    }

    fn has_array(&self, name: &str) -> PyResult<bool> {
        self.with_atoms(|a| a.has_array(name))
    }

    fn remove_array(&self, name: &str) -> PyResult<()> {
        self.with_atoms_mut(|a| a.remove_array(name))
    }

    fn array_names(&self) -> PyResult<Vec<String>> {
        self.with_atoms(|a| a.array_names())
    }

    // ---- Geometry ----

    #[pyo3(signature = (a, b, mic=false))]
    fn get_distance(&self, a: usize, b: usize, mic: bool) -> PyResult<f64> {
        self.with_atoms(|atoms| atoms.distance(a, b, mic).map_err(to_py_err))?
    }

    #[pyo3(signature = (a, indices=None, mic=false))]
    fn get_distances<'py>(
        &self,
        py: Python<'py>,
        a: usize,
        indices: Option<&Bound<'_, PyAny>>,
        mic: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (all, n) = self.with_atoms(|atoms| {
            Ok::<_, PyErr>((atoms.distances_from(a, mic).map_err(to_py_err)?, atoms.size()))
        })??;
        let Some(idx_obj) = indices.filter(|o| !o.is_none()) else {
            return Ok(vec_to_array1(py, all));
        };
        let chosen = resolve_indices(idx_obj, n)?;
        let mut out = Vec::with_capacity(chosen.len());
        for i in chosen {
            out.push(all[i]);
        }
        Ok(vec_to_array1(py, out))
    }

    #[pyo3(signature = (mic=false))]
    fn get_all_distances<'py>(&self, py: Python<'py>, mic: bool) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (d, n) = self.with_atoms(|atoms| (atoms.all_distances(mic), atoms.size()))?;
        vec_to_array2(py, d, n, n)
    }

    #[pyo3(signature = (a, b, mic=false))]
    fn get_distance_vector<'py>(
        &self,
        py: Python<'py>,
        a: usize,
        b: usize,
        mic: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = self.with_atoms(|atoms| atoms.distance_vector(a, b, mic).map_err(to_py_err))??;
        Ok(vec3_to_array(py, v))
    }

    fn get_center_of_mass<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = self.with_atoms(|a| a.center_of_mass())?;
        Ok(vec3_to_array(py, v))
    }

    fn get_center_of_geometry<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = self.with_atoms(|a| a.center_of_geometry())?;
        Ok(vec3_to_array(py, v))
    }

    fn get_moments_of_inertia_tensor<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let m = self.with_atoms(|a| a.moments_of_inertia_tensor())?;
        Ok(mat3_to_array(py, &m))
    }

    fn translate(&self, displacement: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.with_atoms(|a| a.size())?;
        if let Ok(vals) = as_doubles_vec(displacement, "displacement") {
            if vals.len() == 3 * n && n != 1 {
                return self.with_atoms_mut(|a| a.translate_by(&vals).map_err(to_py_err))?;
            }
        }
        let v = extract_vec3(displacement)?;
        self.with_atoms_mut(|a| a.translate(v))
    }

    #[pyo3(signature = (angle, axis, center=None, degrees=true))]
    fn rotate(
        &self,
        angle: f64,
        axis: &Bound<'_, PyAny>,
        center: Option<&Bound<'_, PyAny>>,
        degrees: bool,
    ) -> PyResult<()> {
        let radians = if degrees { angle * PI / 180.0 } else { angle };
        let ax = extract_vec3(axis)?;
        match center.filter(|o| !o.is_none()) {
            None => self.with_atoms_mut(|a| a.rotate(radians, ax).map_err(to_py_err))?,
            Some(c_obj) => {
                let ctr = extract_vec3(c_obj)?;
                self.with_atoms_mut(|a| a.rotate_around(radians, ax, ctr).map_err(to_py_err))?
            }
        }
    }

    #[pyo3(signature = (vacuum=None, axis=None))]
    fn center(&self, vacuum: Option<f64>, axis: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let mut axes = [true, true, true];
        if let Some(ax_obj) = axis.filter(|o| !o.is_none()) {
            axes = [false, false, false];
            if !ax_obj.is_instance_of::<PyBool>() && ax_obj.is_instance_of::<PyInt>() {
                let idx: usize = ax_obj.extract()?;
                if idx >= 3 {
                    return Err(PyIndexError::new_err("axis index must be 0, 1, or 2"));
                }
                axes[idx] = true;
            } else {
                for item in ax_obj.try_iter()? {
                    let idx: usize = item?.extract()?;
                    if idx >= 3 {
                        return Err(PyIndexError::new_err("axis index must be 0, 1, or 2"));
                    }
                    axes[idx] = true;
                }
            }
        }
        let vac = vacuum.unwrap_or(-1.0);
        self.with_atoms_mut(|a| a.center(vac, axes))
    }

    // ---- Dynamics helpers ----

    fn get_kinetic_energy(&self) -> PyResult<f64> {
        self.with_atoms(|a| a.kinetic_energy())
    }

    #[pyo3(signature = (dof=None))]
    fn get_temperature(&self, dof: Option<i32>) -> PyResult<f64> {
        self.with_atoms(|a| a.temperature(dof))
    }

    fn get_total_momentum<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let p = self.with_atoms(|a| a.total_momentum())?;
        Ok(vec3_to_array(py, p))
    }

    fn zero_center_of_mass_momentum(&self) -> PyResult<()> {
        self.with_atoms_mut(|a| a.zero_center_of_mass_momentum())
    }

    // ---- Composition ----

    fn append(&self, symbol_or_number: &Bound<'_, PyAny>, position: &Bound<'_, PyAny>) -> PyResult<()> {
        self.ensure_not_pinned()?;
        let r = extract_vec3(position)?;
        if symbol_or_number.is_instance_of::<PyString>() {
            let sym: String = symbol_or_number.extract()?;
            self.with_atoms_mut(|a| a.append_symbol(&sym, r).map_err(to_py_err))?
        } else {
            let z: i32 = symbol_or_number.extract()?;
            self.with_atoms_mut(|a| a.append(z, r).map_err(to_py_err))?
        }
    }

    fn extend(&self, other: &PyAtoms) -> PyResult<()> {
        self.ensure_not_pinned()?;
        let other_snapshot = other.to_core_cloned()?;
        self.with_atoms_mut(|a| a.extend(&other_snapshot))
    }

    fn repeat(&self, nx: usize, ny: usize, nz: usize) -> PyResult<Self> {
        let out = self.with_atoms(|a| a.repeat(nx, ny, nz).map_err(to_py_err))??;
        Ok(Self::from_core(out))
    }

    fn __mul__(&self, repetitions: &Bound<'_, PyAny>) -> PyResult<Self> {
        if !repetitions.is_instance_of::<PyBool>() && repetitions.is_instance_of::<PyInt>() {
            let n: isize = repetitions.extract()?;
            if n < 1 {
                return Err(PyValueError::new_err(
                    "repeat: all repetition counts must be at least 1",
                ));
            }
            return self.repeat(n as usize, n as usize, n as usize);
        }
        let r: Vec<isize> = repetitions.extract()?;
        if r.len() != 3 {
            return Err(PyValueError::new_err(
                "repetitions must be an int or a sequence of 3 ints",
            ));
        }
        if r[0] < 1 || r[1] < 1 || r[2] < 1 {
            return Err(PyValueError::new_err(
                "repeat: all repetition counts must be at least 1",
            ));
        }
        self.repeat(r[0] as usize, r[1] as usize, r[2] as usize)
    }

    fn __rmul__(&self, repetitions: &Bound<'_, PyAny>) -> PyResult<Self> {
        self.__mul__(repetitions)
    }

    fn __add__(&self, other: &PyAtoms) -> PyResult<Self> {
        let mut out = self.with_atoms(|a| a.clone())?;
        let rhs = other.to_core_cloned()?;
        out.extend(&rhs);
        Ok(Self::from_core(out))
    }

    fn __iadd__(&self, other: &PyAtoms) -> PyResult<()> {
        self.ensure_not_pinned()?;
        let rhs = other.to_core_cloned()?;
        self.with_atoms_mut(|a| a.extend(&rhs))
    }

    fn __getitem__<'py>(slf: Bound<'py, Self>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let n = slf.borrow().with_atoms(|a| a.size())?;
        if !key.is_instance_of::<PyBool>() && key.is_instance_of::<PyInt>() {
            let mut idx: isize = key.extract()?;
            if idx < 0 {
                idx += n as isize;
            }
            if idx < 0 || idx >= n as isize {
                return Err(PyIndexError::new_err("atom index out of range"));
            }
            let proxy = PyAtomProxy {
                owner: slf.clone().unbind(),
                index: idx as usize,
            };
            return Ok(Bound::new(py, proxy)?.into_any().unbind());
        }
        let indices = resolve_indices(key, n)?;
        let sub = slf
            .borrow()
            .with_atoms(|a| a.subset(&indices).map_err(to_py_err))??;
        Ok(Bound::new(py, PyAtoms::from_core(sub))?.into_any().unbind())
    }

    fn __delitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<()> {
        self.ensure_not_pinned()?;
        let n = self.with_atoms(|a| a.size())?;
        let indices = resolve_indices(key, n)?;
        self.with_atoms_mut(|a| a.remove(indices).map_err(to_py_err))?
    }

    fn __iter__<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyIterator>> {
        let py = slf.py();
        let n = slf.borrow().with_atoms(|a| a.size())?;
        let items = PyList::empty(py);
        let owner = slf.clone().unbind();
        for index in 0..n {
            let proxy = PyAtomProxy {
                owner: owner.clone_ref(py),
                index,
            };
            items.append(Bound::new(py, proxy)?)?;
        }
        items.try_iter()
    }

    fn subset(&self, indices: Vec<usize>) -> PyResult<Self> {
        let sub = self.with_atoms(|a| a.subset(&indices).map_err(to_py_err))??;
        Ok(Self::from_core(sub))
    }

    #[getter]
    fn info(slf: Bound<'_, Self>) -> PyInfoProxy {
        PyInfoProxy {
            owner: slf.unbind(),
        }
    }

    #[setter]
    fn set_info(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let val = py_to_value(value)?;
        self.with_atoms_mut(|a| a.set_info(val).map_err(to_py_err))?
    }

    #[getter]
    fn arrays<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        let out = PyDict::new(py);
        out.set_item("positions", slf.getattr("positions")?)?;
        out.set_item("numbers", slf.getattr("numbers")?)?;
        let names = slf.borrow().with_atoms(|a| a.array_names())?;
        for name in names {
            out.set_item(&name, slf.call_method1("get_array", (name.as_str(),))?)?;
        }
        Ok(out)
    }

    // ---- Constraints (bind_constraints.cpp Atoms methods) ----

    #[getter]
    fn constraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = self.with_atoms(|a| a.constraints().clone())?;
        let out = PyList::empty(py);
        for c in &list {
            out.append(constraint_to_py(py, c)?)?;
        }
        Ok(out)
    }

    #[setter(constraints)]
    fn set_constraints_prop(&self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.with_atoms_mut(|a| set_constraints_on_atoms(a, value))?
    }

    fn add_constraint(&self, constraint: PyRef<'_, PyConstraint>) -> PyResult<()> {
        let c = Arc::clone(&constraint.inner);
        self.with_atoms_mut(|a| a.add_constraint(c).map_err(to_py_err))?
    }

    fn clear_constraints(&self) -> PyResult<()> {
        self.with_atoms_mut(|a| a.clear_constraints())
    }

    fn constrained_degrees_of_freedom(&self) -> PyResult<i32> {
        self.with_atoms(|a| a.constrained_degrees_of_freedom().map_err(to_py_err))?
    }

    fn move_to(&self, positions: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.with_atoms(|a| a.size())?;
        let flat = as_flat_doubles(positions, n, 3, "move_to")?;
        self.with_atoms_mut(|a| a.move_to(&flat).map_err(to_py_err))?
    }

    // ---- Calculator (bind_calculators.cpp Atoms methods) ----

    #[getter]
    fn calc(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let calc = self.with_atoms(|a| a.calculator().cloned())?;
        match calc {
            Some(c) => calculator_arc_to_py(py, c),
            None => Ok(py.None()),
        }
    }

    #[setter]
    fn set_calc(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let calc = coerce_calculator(py, value)?;
        self.with_atoms_mut(|a| a.set_calculator(calc))
    }

    #[getter(calculator)]
    fn get_calculator_prop(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.calc(py)
    }

    #[setter(calculator)]
    fn set_calculator_prop(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_calc(py, value)
    }

    fn set_calculator(&self, py: Python<'_>, calculator: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set_calc(py, calculator)
    }

    fn get_calculator(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.calc(py)
    }

    #[pyo3(signature = (force_consistent=false))]
    fn get_potential_energy(&self, py: Python<'_>, force_consistent: bool) -> PyResult<f64> {
        let mut working = self.to_core_cloned()?;
        let res = py.detach(|| working.get_potential_energy(force_consistent));
        self.write_back(working)?;
        res.map_err(to_py_err)
    }

    fn get_forces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut working = self.to_core_cloned()?;
        let n = working.size();
        let res = py.detach(|| working.get_forces());
        self.write_back(working)?;
        let forces = res.map_err(to_py_err)?;
        vec_to_array2(py, forces, n, 3)
    }

    fn get_stress<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut working = self.to_core_cloned()?;
        let res = py.detach(|| working.get_stress());
        self.write_back(working)?;
        let stress = res.map_err(to_py_err)?;
        Ok(vec_to_array1(py, stress.to_vec()))
    }

    // ---- M12 shortcuts (optimize, md, symmetry) ----

    #[pyo3(signature = (algorithm="bfgs", **kwargs))]
    fn optimize(
        &self,
        py: Python<'_>,
        algorithm: &str,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::bind_optimize::PyOptimizationResult> {
        crate::bind_optimize::run_atoms_optimize(py, self, algorithm, kwargs)
    }

    #[pyo3(signature = (steps, **kwargs))]
    fn run_md(
        &self,
        py: Python<'_>,
        steps: i32,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<crate::bind_md::PyDynamicsResult> {
        crate::bind_md::run_atoms_md(py, self, steps, kwargs)
    }

    #[pyo3(signature = (tolerance=1e-5))]
    fn get_space_group(&self, tolerance: f64) -> PyResult<crate::bind_symmetry::PySpaceGroup> {
        crate::bind_symmetry::analyse(self, tolerance)
    }

    #[pyo3(signature = (tolerance=1e-5))]
    fn get_primitive_cell(&self, tolerance: f64) -> PyResult<PyAtoms> {
        crate::bind_symmetry::primitive_cell(self, tolerance)
    }

    #[pyo3(signature = (tolerance=1e-5))]
    fn get_conventional_cell(&self, tolerance: f64) -> PyResult<PyAtoms> {
        crate::bind_symmetry::conventional_cell(self, tolerance)
    }
}

pub fn coerce_calculator(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<Arc<Mutex<dyn fastatoms_core::calculators::Calculator>>>> {
    if value.is_none() {
        return Ok(None);
    }
    if value.is_instance_of::<crate::bind_calculators::PyCalculator>() {
        return Ok(Some(calculator_from_py(py, value)?));
    }
    if value.is_instance_of::<PyString>() {
        let name: String = value.extract()?;
        let built = make_calculator(&name, &Value::empty_map()).map_err(to_py_err)?;
        return Ok(Some(built));
    }
    let tname = value.get_type().name().map(|s| s.to_string()).unwrap_or_default();
    Err(PyTypeError::new_err(format!(
        "expected a Calculator, a calculator name, or None, got {}",
        tname
    )))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAtomProxy>()?;
    m.add_class::<PyInfoProxy>()?;
    m.add_class::<PyAtoms>()?;
    Ok(())
}
