use std::sync::Arc;

use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyString;

use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::constraints::{Constraint, ConstraintList, FixAtoms, FixLine, FixPlane};
use fastatoms_core::core::vec3::Vec3;

use crate::bind_atoms::PyAtoms;
use crate::helpers::{
    as_doubles_vec, extract_vec3, to_py_err, vec3_to_array, vec_to_array2, ConstraintError,
};

fn index_set(
    indices: Option<&Bound<'_, PyAny>>,
    mask: Option<&Bound<'_, PyAny>>,
    what: &str,
) -> PyResult<Vec<usize>> {
    let has_indices = indices.is_some_and(|o| !o.is_none());
    let has_mask = mask.is_some_and(|o| !o.is_none());
    if has_indices == has_mask {
        return Err(ConstraintError::new_err(format!(
            "{}: give either indices or mask=, and not both",
            what
        )));
    }
    if let Some(idx_obj) = indices.filter(|o| !o.is_none()) {
        if let Ok(vec) = idx_obj.extract::<Vec<usize>>() {
            return Ok(vec);
        }
        let mut out = Vec::new();
        for item in idx_obj.try_iter()? {
            out.push(item?.extract::<usize>()?);
        }
        return Ok(out);
    }
    let mask_obj = mask.unwrap();
    let mut out = Vec::new();
    for (pos, item) in mask_obj.try_iter()?.enumerate() {
        if item?.is_truthy()? {
            out.push(pos);
        }
    }
    Ok(out)
}

fn parse_axis(value: Option<&Bound<'_, PyAny>>, what: &str) -> PyResult<Vec3> {
    let Some(obj) = value.filter(|o| !o.is_none()) else {
        return Err(ConstraintError::new_err(format!(
            "{}: an axis/direction must be specified",
            what
        )));
    };
    if obj.is_instance_of::<PyString>() {
        let name: String = obj.extract()?;
        return match name.as_str() {
            "x" => Ok(Vec3::new(1.0, 0.0, 0.0)),
            "y" => Ok(Vec3::new(0.0, 1.0, 0.0)),
            "z" => Ok(Vec3::new(0.0, 0.0, 1.0)),
            _ => Err(ConstraintError::new_err(format!(
                "{}: '{}' is not an axis; use 'x', 'y', 'z' or a vector",
                what, name
            ))),
        };
    }
    extract_vec3(obj)
}

#[pyclass(name = "Constraint", subclass)]
pub struct PyConstraint {
    pub inner: Arc<dyn Constraint>,
}

#[pymethods]
impl PyConstraint {
    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    #[getter]
    fn indices(&self) -> Vec<usize> {
        self.inner.indices().to_vec()
    }

    fn removed_degrees_of_freedom(&self, atoms: &PyAtoms) -> PyResult<i32> {
        atoms.with_atoms(|a| self.inner.removed_degrees_of_freedom(a.size()))
    }

    fn adjust_forces<'py>(
        &self,
        py: Python<'py>,
        atoms: &PyAtoms,
        forces: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let natoms = atoms.with_atoms(|a| a.size())?;
        let mut values = as_doubles_vec(forces, "forces")?;
        self.inner.adjust_forces(natoms, &mut values).map_err(to_py_err)?;
        vec_to_array2(py, values, natoms, 3)
    }

    fn adjust_momenta<'py>(
        &self,
        py: Python<'py>,
        atoms: &PyAtoms,
        momenta: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let natoms = atoms.with_atoms(|a| a.size())?;
        let mut values = as_doubles_vec(momenta, "momenta")?;
        self.inner.adjust_momenta(natoms, &mut values).map_err(to_py_err)?;
        vec_to_array2(py, values, natoms, 3)
    }

    fn __repr__(&self) -> String {
        self.inner.to_string()
    }
}

#[pyclass(name = "FixAtoms", extends = PyConstraint)]
pub struct PyFixAtoms;

#[pymethods]
impl PyFixAtoms {
    #[new]
    #[pyo3(signature = (indices=None, *, mask=None))]
    fn new(
        indices: Option<&Bound<'_, PyAny>>,
        mask: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let idx = index_set(indices, mask, "FixAtoms")?;
        let constraint = FixAtoms::new(idx);
        Ok(PyClassInitializer::from(PyConstraint {
            inner: Arc::new(constraint),
        })
        .add_subclass(PyFixAtoms))
    }
}

#[pyclass(name = "FixLine", extends = PyConstraint)]
pub struct PyFixLine {
    direction: Vec3,
}

#[pymethods]
impl PyFixLine {
    #[new]
    #[pyo3(signature = (indices=None, direction=None, *, mask=None))]
    fn new(
        indices: Option<&Bound<'_, PyAny>>,
        direction: Option<&Bound<'_, PyAny>>,
        mask: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let idx = index_set(indices, mask, "FixLine")?;
        let dir = parse_axis(direction, "FixLine")?;
        let constraint = FixLine::new(idx, dir).map_err(to_py_err)?;
        let unit_dir = constraint.direction();
        Ok(PyClassInitializer::from(PyConstraint {
            inner: Arc::new(constraint),
        })
        .add_subclass(PyFixLine {
            direction: unit_dir,
        }))
    }

    #[getter]
    fn direction<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_array(py, self.direction)
    }
}

#[pyclass(name = "FixPlane", extends = PyConstraint)]
pub struct PyFixPlane {
    normal: Vec3,
}

#[pymethods]
impl PyFixPlane {
    #[new]
    #[pyo3(signature = (indices=None, normal=None, *, mask=None))]
    fn new(
        indices: Option<&Bound<'_, PyAny>>,
        normal: Option<&Bound<'_, PyAny>>,
        mask: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        let idx = index_set(indices, mask, "FixPlane")?;
        let norm = parse_axis(normal, "FixPlane")?;
        let constraint = FixPlane::new(idx, norm).map_err(to_py_err)?;
        let unit_norm = constraint.normal();
        Ok(PyClassInitializer::from(PyConstraint {
            inner: Arc::new(constraint),
        })
        .add_subclass(PyFixPlane { normal: unit_norm }))
    }

    #[getter]
    fn normal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        vec3_to_array(py, self.normal)
    }
}

pub fn constraint_to_py<'py>(py: Python<'py>, c: &Arc<dyn Constraint>) -> PyResult<Py<PyAny>> {
    let any = c.as_any();
    if any.is::<FixAtoms>() {
        Ok(Bound::new(
            py,
            PyClassInitializer::from(PyConstraint { inner: Arc::clone(c) }).add_subclass(PyFixAtoms),
        )?
        .into_any()
        .unbind())
    } else if let Some(line) = any.downcast_ref::<FixLine>() {
        Ok(Bound::new(
            py,
            PyClassInitializer::from(PyConstraint { inner: Arc::clone(c) }).add_subclass(PyFixLine {
                direction: line.direction(),
            }),
        )?
        .into_any()
        .unbind())
    } else if let Some(plane) = any.downcast_ref::<FixPlane>() {
        Ok(Bound::new(
            py,
            PyClassInitializer::from(PyConstraint { inner: Arc::clone(c) }).add_subclass(PyFixPlane {
                normal: plane.normal(),
            }),
        )?
        .into_any()
        .unbind())
    } else {
        Ok(Bound::new(py, PyConstraint { inner: Arc::clone(c) })?
            .into_any()
            .unbind())
    }
}

pub fn constraints_from_py(value: &Bound<'_, PyAny>) -> PyResult<ConstraintList> {
    if let Ok(one) = value.extract::<PyRef<'_, PyConstraint>>() {
        return Ok(vec![Arc::clone(&one.inner)]);
    }
    let mut out = ConstraintList::new();
    for item in value.try_iter()? {
        let c = item?.extract::<PyRef<'_, PyConstraint>>()?;
        out.push(Arc::clone(&c.inner));
    }
    Ok(out)
}

pub fn set_constraints_on_atoms(atoms: &mut Atoms, value: &Bound<'_, PyAny>) -> PyResult<()> {
    if value.is_none() {
        atoms.clear_constraints();
        return Ok(());
    }
    let list = constraints_from_py(value)?;
    atoms.set_constraints(list).map_err(to_py_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyConstraint>()?;
    m.add_class::<PyFixAtoms>()?;
    m.add_class::<PyFixLine>()?;
    m.add_class::<PyFixPlane>()?;
    Ok(())
}
