use pyo3::prelude::*;

pub mod bind_adsorption;
pub mod bind_analysis;
pub mod bind_atoms;
pub mod bind_build;
pub mod bind_calculators;
pub mod bind_cell;
pub mod bind_constraints;
pub mod bind_electronic;
pub mod bind_elements;
pub mod bind_forcefield;
pub mod bind_globalopt;
pub mod bind_io;
pub mod bind_md;
pub mod bind_mlip;
pub mod bind_neb;
pub mod bind_neighbor_list;
pub mod bind_optimize;
pub mod bind_phonon;
pub mod bind_symmetry;
pub mod helpers;

#[pymodule]
fn _core(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "__doc__",
        "FastAtoms - a high-performance Rust core for atomistic simulations.",
    )?;
    m.add("__version__", fastatoms_core::version())?;

    helpers::register_exceptions(py, m)?;
    bind_cell::register(m)?;
    bind_atoms::register(m)?;
    bind_neighbor_list::register(m)?;
    bind_constraints::register(m)?;
    bind_elements::register(py, m)?;
    bind_io::register(m)?;
    bind_calculators::register(m)?;
    bind_mlip::register(m)?;
    bind_forcefield::register(m)?;

    bind_optimize::register(m)?;
    bind_globalopt::register(m)?;
    bind_md::register(m)?;
    bind_phonon::register(m)?;
    bind_neb::register(m)?;

    bind_build::register(py, m)?;
    bind_symmetry::register(py, m)?;
    bind_analysis::register(py, m)?;
    bind_electronic::register(py, m)?;
    bind_adsorption::register(py, m)?;
    Ok(())
}
