use numpy::PyArray1;
use pyo3::prelude::*;

use fastatoms_core::core::elements::{
    atomic_mass as core_atomic_mass, covalent_radius as core_covalent_radius,
    natural_cutoffs as core_natural_cutoffs, number_from_symbol as core_number_from_symbol,
    symbol_from_number as core_symbol_from_number, MAX_ATOMIC_NUMBER,
};
use fastatoms_core::core::units;

use crate::bind_atoms::PyAtoms;
use crate::helpers::{to_py_err, vec_to_array1};

#[pyfunction]
fn symbol_from_number(number: i32) -> PyResult<String> {
    core_symbol_from_number(number)
        .map(str::to_string)
        .map_err(to_py_err)
}

#[pyfunction]
fn number_from_symbol(symbol: &str) -> PyResult<i32> {
    core_number_from_symbol(symbol).map_err(to_py_err)
}

#[pyfunction]
fn atomic_mass(number: i32) -> PyResult<f64> {
    core_atomic_mass(number).map_err(to_py_err)
}

#[pyfunction]
fn covalent_radius(number: i32) -> PyResult<f64> {
    core_covalent_radius(number).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (atoms_or_numbers, mult=1.0, fallback=0.2))]
fn natural_cutoffs<'py>(
    py: Python<'py>,
    atoms_or_numbers: &Bound<'_, PyAny>,
    mult: f64,
    fallback: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let numbers: Vec<i32> = if let Ok(atoms_ref) = atoms_or_numbers.extract::<PyRef<'_, PyAtoms>>() {
        atoms_ref.with_atoms(|a| a.numbers().to_vec())?
    } else {
        atoms_or_numbers.extract::<Vec<i32>>()?
    };
    let cutoffs = core_natural_cutoffs(&numbers, mult, fallback).map_err(to_py_err)?;
    Ok(vec_to_array1(py, cutoffs))
}

pub fn register(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MAX_ATOMIC_NUMBER", MAX_ATOMIC_NUMBER)?;
    m.add_function(wrap_pyfunction!(symbol_from_number, m)?)?;
    m.add_function(wrap_pyfunction!(number_from_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(atomic_mass, m)?)?;
    m.add_function(wrap_pyfunction!(covalent_radius, m)?)?;
    m.add_function(wrap_pyfunction!(natural_cutoffs, m)?)?;

    let units_mod = PyModule::new(py, "units")?;
    units_mod.add("__doc__", "Physical constants in the ASE unit system.")?;
    units_mod.add("kB", units::kB)?;
    units_mod.add("fs", units::fs)?;
    units_mod.add("ps", units::ps)?;
    units_mod.add("second", units::second)?;
    units_mod.add("hbar", units::hbar)?;
    units_mod.add("Bohr", units::Bohr)?;
    units_mod.add("Hartree", units::Hartree)?;
    units_mod.add("Rydberg", units::Rydberg)?;
    units_mod.add("kcal_per_mol", units::kcal_per_mol)?;
    units_mod.add("coulomb", units::coulomb)?;
    units_mod.add("kJ_per_mol", units::kJ_per_mol)?;
    units_mod.add("GPa", units::GPa)?;
    m.add_submodule(&units_mod)?;
    Ok(())
}
