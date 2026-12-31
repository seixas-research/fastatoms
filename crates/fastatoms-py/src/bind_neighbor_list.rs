use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;

use fastatoms_core::core::neighbor_list::{build_neighbor_list, NeighborList, NeighborListOptions};

use crate::bind_atoms::PyAtoms;
use crate::helpers::{as_flat_doubles, make_view_1d, make_view_2d, to_py_err, vec_to_array1};

#[pyclass(name = "NeighborList")]
pub struct PyNeighborList {
    pub inner: NeighborList,
}

#[pymethods]
impl PyNeighborList {
    #[getter]
    fn i<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<i32>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.i.as_ptr();
        let len = borrow.inner.i.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }

    #[getter]
    fn j<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<i32>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.j.as_ptr();
        let len = borrow.inner.j.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }

    #[getter]
    fn shifts<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray2<i32>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.shifts.as_ptr();
        let rows = borrow.inner.size();
        drop(borrow);
        unsafe { make_view_2d(ptr, rows, 3, slf.into_any(), false) }
    }

    #[getter]
    fn vectors<'py>(slf: Bound<'py, Self>, py: Python<'py>) -> Py<PyAny> {
        let borrow = slf.borrow();
        if borrow.inner.vectors.is_empty() {
            return py.None();
        }
        let ptr = borrow.inner.vectors.as_ptr();
        let rows = borrow.inner.size();
        drop(borrow);
        unsafe { make_view_2d(ptr, rows, 3, slf.into_any(), false).into_any().unbind() }
    }

    #[getter]
    fn distances<'py>(slf: Bound<'py, Self>, py: Python<'py>) -> Py<PyAny> {
        let borrow = slf.borrow();
        if borrow.inner.distances.is_empty() {
            return py.None();
        }
        let ptr = borrow.inner.distances.as_ptr();
        let len = borrow.inner.distances.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false).into_any().unbind() }
    }

    #[getter]
    fn first<'py>(slf: Bound<'py, Self>) -> Bound<'py, PyArray1<usize>> {
        let borrow = slf.borrow();
        let ptr = borrow.inner.first.as_ptr();
        let len = borrow.inner.first.len();
        drop(borrow);
        unsafe { make_view_1d(ptr, len, slf.into_any(), false) }
    }

    #[getter]
    fn cutoff(&self) -> f64 {
        self.inner.cutoff
    }

    #[getter]
    fn full(&self) -> bool {
        self.inner.full
    }

    fn __len__(&self) -> usize {
        self.inner.size()
    }

    #[pyo3(signature = (index))]
    fn get_neighbors<'py>(
        slf: Bound<'py, Self>,
        index: usize,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray2<i32>>)> {
        let (begin, count, j_ptr, s_ptr) = {
            let borrow = slf.borrow();
            if index >= borrow.inner.natoms() {
                return Err(PyIndexError::new_err("atom index out of range"));
            }
            let b = borrow.inner.first[index] as usize;
            let cnt = borrow.inner.count(index);
            let jp = unsafe { borrow.inner.j.as_ptr().add(b) };
            let sp = unsafe { borrow.inner.shifts.as_ptr().add(3 * b) };
            (b, cnt, jp, sp)
        };
        let _ = begin;
        let owner_a = slf.clone().into_any();
        let owner_b = slf.into_any();
        let neighbors = unsafe { make_view_1d(j_ptr, count, owner_a, false) };
        let offsets = unsafe { make_view_2d(s_ptr, count, 3, owner_b, false) };
        Ok((neighbors, offsets))
    }

    fn coordination_numbers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i32>> {
        vec_to_array1(py, self.inner.coordination_numbers())
    }

    fn __repr__(&self) -> String {
        format!(
            "NeighborList(npairs={}, natoms={}, cutoff={}, {})",
            self.inner.size(),
            self.inner.natoms(),
            self.inner.cutoff,
            if self.inner.full { "full" } else { "half" }
        )
    }
}

#[pyfunction]
#[pyo3(signature = (atoms, cutoff=None, *, per_atom_cutoffs=None, full=true, self_interaction=false, store_vectors=true, store_distances=true))]
fn neighbor_list(
    py: Python<'_>,
    atoms: &PyAtoms,
    cutoff: Option<f64>,
    per_atom_cutoffs: Option<&Bound<'_, PyAny>>,
    full: bool,
    self_interaction: bool,
    store_vectors: bool,
    store_distances: bool,
) -> PyResult<PyNeighborList> {
    let snapshot = atoms.to_core_cloned()?;
    let mut options = NeighborListOptions::default();
    if let Some(pac) = per_atom_cutoffs {
        if !pac.is_none() {
            options.per_atom_cutoffs = as_flat_doubles(pac, snapshot.size(), 1, "per_atom_cutoffs")?;
        } else if let Some(rc) = cutoff {
            options.cutoff = rc;
        } else {
            return Err(PyValueError::new_err(
                "neighbor_list: pass either cutoff or per_atom_cutoffs",
            ));
        }
    } else if let Some(rc) = cutoff {
        options.cutoff = rc;
    } else {
        return Err(PyValueError::new_err(
            "neighbor_list: pass either cutoff or per_atom_cutoffs",
        ));
    }
    options.full = full;
    options.self_interaction = self_interaction;
    options.store_vectors = store_vectors;
    options.store_distances = store_distances;

    let nl = py
        .detach(|| build_neighbor_list(&snapshot, &options))
        .map_err(to_py_err)?;
    Ok(PyNeighborList { inner: nl })
}

#[pyclass(name = "NeighborListCache")]
pub struct PyNeighborListCache {
    inner: fastatoms_core::core::neighbor_list::NeighborListCache,
}

#[pymethods]
impl PyNeighborListCache {
    #[new]
    #[pyo3(signature = (skin=0.5))]
    fn new(skin: f64) -> Self {
        Self {
            inner: fastatoms_core::core::neighbor_list::NeighborListCache::new(skin),
        }
    }

    #[getter]
    fn skin(&self) -> f64 {
        self.inner.skin()
    }

    #[setter]
    fn set_skin(&mut self, skin: f64) {
        self.inner.set_skin(skin);
    }

    #[getter]
    fn rebuild_count(&self) -> usize {
        self.inner.rebuild_count()
    }

    fn invalidate(&mut self) {
        self.inner.invalidate();
    }

    #[pyo3(signature = (atoms, cutoff, *, full=true, self_interaction=false, store_vectors=true, store_distances=true))]
    fn get_or_update(
        &mut self,
        atoms: &PyAtoms,
        cutoff: f64,
        full: bool,
        self_interaction: bool,
        store_vectors: bool,
        store_distances: bool,
    ) -> PyResult<(PyNeighborList, bool)> {
        let snapshot = atoms.to_core_cloned()?;
        let opts = NeighborListOptions {
            cutoff,
            full,
            self_interaction,
            store_vectors,
            store_distances,
            ..Default::default()
        };
        let (nl, rebuilt) = self.inner.get_or_update(&snapshot, &opts).map_err(to_py_err)?;
        Ok((PyNeighborList { inner: nl.clone() }, rebuilt))
    }

    fn __repr__(&self) -> String {
        format!(
            "NeighborListCache(skin={}, rebuilds={})",
            self.inner.skin(),
            self.inner.rebuild_count()
        )
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNeighborList>()?;
    m.add_class::<PyNeighborListCache>()?;
    m.add_function(wrap_pyfunction!(neighbor_list, m)?)?;
    Ok(())
}
