use numpy::PyArray1;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use fastatoms_core::adsorption::molecule as core_molecule;
use fastatoms_core::build::{
    add_adsorbate_site, add_adsorbate_xy, add_vacuum as core_add_vacuum, bcc as core_bcc,
    bcc100 as core_bcc100, bcc110 as core_bcc110, bcc111 as core_bcc111, bulk as core_bulk,
    bulk_element, cscl as core_cscl, cuboctahedron as core_cuboctahedron,
    decahedron as core_decahedron, diamond as core_diamond, diamond100 as core_diamond100,
    diamond111 as core_diamond111, equivalent_directions as core_equivalent_directions,
    fcc as core_fcc, fcc100 as core_fcc100, fcc110 as core_fcc110, fcc111 as core_fcc111,
    fcc211 as core_fcc211, fluorite as core_fluorite, graphene as core_graphene,
    graphene_rectangular as core_graphene_rectangular, hcp as core_hcp, hcp0001 as core_hcp0001,
    hexagonal as core_hexagonal, honeycomb as core_honeycomb, icosahedron as core_icosahedron,
    known_tmds as core_known_tmds, lattice_from_string, lattice_name, nanotube as core_nanotube,
    orthorhombic as core_orthorhombic, phase_from_string,
    rhombohedral as core_rhombohedral, rocksalt as core_rocksalt, roll as core_roll,
    sc as core_sc, set_vacuum as core_set_vacuum, site_from_string, surface as core_surface,
    tetragonal as core_tetragonal, tmd as core_tmd, tmd_parameters as core_tmd_parameters,
    tube_geometry as core_tube_geometry, wulff as core_wulff, wurtzite as core_wurtzite,
    zincblende as core_zincblende, Lattice, Phase, Site, SurfaceEnergy, TubeGeometry,
};
use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::cell::Cell;

use crate::bind_atoms::PyAtoms;
use crate::helpers::{as_flat_doubles, as_flat_ints, to_py_err, vec3_to_array, BuildError};

#[pyclass(name = "Lattice", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyLattice {
    #[pyo3(name = "sc")]
    SC = 0,
    #[pyo3(name = "fcc")]
    FCC = 1,
    #[pyo3(name = "bcc")]
    BCC = 2,
    #[pyo3(name = "hcp")]
    HCP = 3,
    #[pyo3(name = "diamond")]
    Diamond = 4,
    #[pyo3(name = "rocksalt")]
    RockSalt = 5,
    #[pyo3(name = "zincblende")]
    ZincBlende = 6,
    #[pyo3(name = "cscl")]
    CsCl = 7,
    #[pyo3(name = "fluorite")]
    Fluorite = 8,
    #[pyo3(name = "wurtzite")]
    Wurtzite = 9,
    #[pyo3(name = "hexagonal")]
    Hexagonal = 10,
    #[pyo3(name = "tetragonal")]
    Tetragonal = 11,
    #[pyo3(name = "orthorhombic")]
    Orthorhombic = 12,
    #[pyo3(name = "rhombohedral")]
    Rhombohedral = 13,
}

impl From<PyLattice> for Lattice {
    fn from(l: PyLattice) -> Self {
        match l {
            PyLattice::SC => Lattice::SC,
            PyLattice::FCC => Lattice::FCC,
            PyLattice::BCC => Lattice::BCC,
            PyLattice::HCP => Lattice::HCP,
            PyLattice::Diamond => Lattice::Diamond,
            PyLattice::RockSalt => Lattice::RockSalt,
            PyLattice::ZincBlende => Lattice::ZincBlende,
            PyLattice::CsCl => Lattice::CsCl,
            PyLattice::Fluorite => Lattice::Fluorite,
            PyLattice::Wurtzite => Lattice::Wurtzite,
            PyLattice::Hexagonal => Lattice::Hexagonal,
            PyLattice::Tetragonal => Lattice::Tetragonal,
            PyLattice::Orthorhombic => Lattice::Orthorhombic,
            PyLattice::Rhombohedral => Lattice::Rhombohedral,
        }
    }
}

fn parse_lattice(obj: &Bound<'_, PyAny>) -> PyResult<Lattice> {
    if let Ok(l) = obj.extract::<PyLattice>() {
        return Ok(l.into());
    }
    if let Ok(s) = obj.extract::<String>() {
        return lattice_from_string(&s).map_err(to_py_err);
    }
    Err(PyTypeError::new_err(
        "crystalstructure must be a Lattice value or string",
    ))
}

#[pyclass(name = "Site", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PySite {
    #[pyo3(name = "ontop")]
    Ontop = 0,
    #[pyo3(name = "bridge")]
    Bridge = 1,
    #[pyo3(name = "hollow")]
    Hollow = 2,
    #[pyo3(name = "fcc")]
    FCC = 3,
    #[pyo3(name = "hcp")]
    HCP = 4,
}

impl From<PySite> for Site {
    fn from(s: PySite) -> Self {
        match s {
            PySite::Ontop => Site::Ontop,
            PySite::Bridge => Site::Bridge,
            PySite::Hollow => Site::Hollow,
            PySite::FCC => Site::FCC,
            PySite::HCP => Site::HCP,
        }
    }
}

#[pyclass(name = "Phase", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyPhase {
    #[pyo3(name = "H")]
    H = 0,
    #[pyo3(name = "T")]
    T = 1,
}

impl From<PyPhase> for Phase {
    fn from(p: PyPhase) -> Self {
        match p {
            PyPhase::H => Phase::H,
            PyPhase::T => Phase::T,
        }
    }
}

fn parse_phase(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Phase> {
    let Some(val) = obj.filter(|o| !o.is_none()) else {
        return Ok(Phase::H);
    };
    if let Ok(p) = val.extract::<PyPhase>() {
        return Ok(p.into());
    }
    if let Ok(s) = val.extract::<String>() {
        return phase_from_string(&s).map_err(to_py_err);
    }
    Err(PyTypeError::new_err(
        "phase must be a Phase enum value or string ('1H' or '1T')",
    ))
}

fn parse_size3(obj: &Bound<'_, PyAny>) -> PyResult<[i32; 3]> {
    let v = as_flat_ints(obj, 3, "size")?;
    Ok([v[0], v[1], v[2]])
}

#[pyfunction]
#[pyo3(signature = (name, crystalstructure=None, a=0.0, c=0.0, cubic=false, orthorhombic=false))]
fn bulk(
    name: &Bound<'_, PyAny>,
    crystalstructure: Option<&Bound<'_, PyAny>>,
    a: f64,
    c: f64,
    cubic: bool,
    orthorhombic: bool,
) -> PyResult<PyAtoms> {
    if name.is_instance_of::<PyString>() {
        let sym: String = name.extract()?;
        let cs = match crystalstructure.filter(|o| !o.is_none()) {
            None => String::new(),
            Some(obj) => {
                if let Ok(lat) = obj.extract::<PyLattice>() {
                    lattice_name(lat.into()).to_string()
                } else {
                    obj.extract::<String>()?
                }
            }
        };
        let atoms = bulk_element(&sym, &cs, a, c, cubic, orthorhombic).map_err(to_py_err)?;
        return Ok(PyAtoms::from_core(atoms));
    }

    let mut symbols: Vec<String> = Vec::new();
    for item in name.try_iter()? {
        symbols.push(item?.extract::<String>()?);
    }
    let refs: Vec<&str> = symbols.iter().map(|s| s.as_str()).collect();
    let lat_obj = crystalstructure.filter(|o| !o.is_none()).ok_or_else(|| {
        BuildError::new_err("bulk() with multiple symbols requires 'crystalstructure'")
    })?;
    let lat = parse_lattice(lat_obj)?;
    let atoms = core_bulk(&refs, lat, a, c, cubic).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

#[pyfunction]
fn sc(symbol: &str, a: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(core_sc(symbol, a).map_err(to_py_err)?))
}

#[pyfunction]
#[pyo3(signature = (symbol, a, cubic=false))]
fn fcc(symbol: &str, a: f64, cubic: bool) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(core_fcc(symbol, a, cubic).map_err(to_py_err)?))
}

#[pyfunction]
#[pyo3(signature = (symbol, a, cubic=false))]
fn bcc(symbol: &str, a: f64, cubic: bool) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(core_bcc(symbol, a, cubic).map_err(to_py_err)?))
}

#[pyfunction]
#[pyo3(signature = (symbol, a, c=0.0))]
fn hcp(symbol: &str, a: f64, c: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(core_hcp(symbol, a, c).map_err(to_py_err)?))
}

#[pyfunction]
#[pyo3(signature = (symbol, a, cubic=false))]
fn diamond(symbol: &str, a: f64, cubic: bool) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_diamond(symbol, a, cubic).map_err(to_py_err)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (first, second, a, cubic=false))]
fn rocksalt(first: &str, second: &str, a: f64, cubic: bool) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_rocksalt(first, second, a, cubic).map_err(to_py_err)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (first, second, a, cubic=false))]
fn zincblende(first: &str, second: &str, a: f64, cubic: bool) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_zincblende(first, second, a, cubic).map_err(to_py_err)?,
    ))
}

#[pyfunction]
fn cscl(first: &str, second: &str, a: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_cscl(first, second, a).map_err(to_py_err)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (first, second, a, cubic=false))]
fn fluorite(first: &str, second: &str, a: f64, cubic: bool) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_fluorite(first, second, a, cubic).map_err(to_py_err)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (first, second, a, c=0.0, u=0.0))]
fn wurtzite(first: &str, second: &str, a: f64, c: f64, u: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_wurtzite(first, second, a, c, u).map_err(to_py_err)?,
    ))
}

#[pyfunction]
fn hexagonal(symbol: &str, a: f64, c: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_hexagonal(symbol, a, c).map_err(to_py_err)?,
    ))
}

#[pyfunction]
fn tetragonal(symbol: &str, a: f64, c: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_tetragonal(symbol, a, c).map_err(to_py_err)?,
    ))
}

#[pyfunction]
fn orthorhombic(symbol: &str, a: f64, b: f64, c: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_orthorhombic(symbol, a, b, c).map_err(to_py_err)?,
    ))
}

#[pyfunction]
fn rhombohedral(symbol: &str, a: f64, alpha: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_rhombohedral(symbol, a, alpha).map_err(to_py_err)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (lattice, indices, layers, vacuum=0.0, periodic=false))]
fn surface(
    lattice: &PyAtoms,
    indices: &Bound<'_, PyAny>,
    layers: i32,
    vacuum: f64,
    periodic: bool,
) -> PyResult<PyAtoms> {
    let crystal = lattice.to_core_cloned()?;
    let hkl = parse_size3(indices)?;
    let slab = core_surface(&crystal, hkl, layers, vacuum, periodic).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(slab))
}

macro_rules! named_slab_fn {
    ($py_name:ident, $core_fn:ident) => {
        #[pyfunction]
        #[pyo3(signature = (symbol, size, a=0.0, vacuum=0.0, orthogonal=false))]
        fn $py_name(
            symbol: &str,
            size: &Bound<'_, PyAny>,
            a: f64,
            vacuum: f64,
            orthogonal: bool,
        ) -> PyResult<PyAtoms> {
            let sz = parse_size3(size)?;
            let slab = $core_fn(symbol, sz, a, vacuum, orthogonal).map_err(to_py_err)?;
            Ok(PyAtoms::from_core(slab))
        }
    };
}

named_slab_fn!(fcc100, core_fcc100);
named_slab_fn!(fcc110, core_fcc110);
named_slab_fn!(fcc111, core_fcc111);
named_slab_fn!(fcc211, core_fcc211);
named_slab_fn!(bcc100, core_bcc100);
named_slab_fn!(bcc110, core_bcc110);
named_slab_fn!(bcc111, core_bcc111);

#[pyfunction]
#[pyo3(signature = (symbol, size, a=0.0, c=0.0, vacuum=0.0, orthogonal=false))]
fn hcp0001(
    symbol: &str,
    size: &Bound<'_, PyAny>,
    a: f64,
    c: f64,
    vacuum: f64,
    orthogonal: bool,
) -> PyResult<PyAtoms> {
    let sz = parse_size3(size)?;
    let slab = core_hcp0001(symbol, sz, a, c, vacuum, orthogonal).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(slab))
}

#[pyfunction]
#[pyo3(signature = (symbol, size, a=0.0, vacuum=0.0))]
fn diamond100(
    symbol: &str,
    size: &Bound<'_, PyAny>,
    a: f64,
    vacuum: f64,
) -> PyResult<PyAtoms> {
    let sz = parse_size3(size)?;
    let slab = core_diamond100(symbol, sz, a, vacuum).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(slab))
}

#[pyfunction]
#[pyo3(signature = (symbol, size, a=0.0, vacuum=0.0))]
fn diamond111(
    symbol: &str,
    size: &Bound<'_, PyAny>,
    a: f64,
    vacuum: f64,
) -> PyResult<PyAtoms> {
    let sz = parse_size3(size)?;
    let slab = core_diamond111(symbol, sz, a, vacuum).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(slab))
}

#[pyfunction]
fn add_vacuum(atoms: &PyAtoms, vacuum: f64) -> PyResult<()> {
    atoms.with_atoms_mut(|a| core_add_vacuum(a, vacuum).map_err(to_py_err))?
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
        "adsorbate must be an Atoms object or chemical/molecule symbol",
    ))
}

#[pyfunction]
#[pyo3(signature = (slab, adsorbate, height, position=None, offset=None, mol_index=0))]
fn add_adsorbate(
    slab: &PyAtoms,
    adsorbate: &Bound<'_, PyAny>,
    height: f64,
    position: Option<&Bound<'_, PyAny>>,
    offset: Option<&Bound<'_, PyAny>>,
    mol_index: usize,
) -> PyResult<()> {
    let ads = coerce_adsorbate(adsorbate)?;
    let off = match offset.filter(|o| !o.is_none()) {
        Some(obj) => {
            let v = as_flat_doubles(obj, 2, 1, "offset")?;
            [v[0], v[1]]
        }
        None => [0.0, 0.0],
    };
    let pos = position.filter(|o| !o.is_none());
    match pos {
        None => slab.with_atoms_mut(|s| {
            add_adsorbate_site(s, &ads, height, Site::Ontop, off, mol_index).map_err(to_py_err)
        })?,
        Some(obj) if obj.is_instance_of::<PyString>() || obj.extract::<PySite>().is_ok() => {
            let site = if let Ok(st) = obj.extract::<PySite>() {
                st.into()
            } else {
                let name: String = obj.extract()?;
                site_from_string(&name).map_err(to_py_err)?
            };
            slab.with_atoms_mut(|s| {
                add_adsorbate_site(s, &ads, height, site, off, mol_index).map_err(to_py_err)
            })?
        }
        Some(obj) => {
            let xy = as_flat_doubles(obj, 2, 1, "position")?;
            slab.with_atoms_mut(|s| {
                add_adsorbate_xy(s, &ads, height, [xy[0], xy[1]], mol_index).map_err(to_py_err)
            })?
        }
    }
}

#[pyfunction]
#[pyo3(signature = (symbols, a=2.46, vacuum=15.0, buckling=0.0))]
fn honeycomb(
    symbols: &Bound<'_, PyAny>,
    a: f64,
    vacuum: f64,
    buckling: f64,
) -> PyResult<PyAtoms> {
    let list: Vec<String> = if symbols.is_instance_of::<PyString>() {
        vec![symbols.extract::<String>()?]
    } else {
        let mut out = Vec::new();
        for item in symbols.try_iter()? {
            out.push(item?.extract::<String>()?);
        }
        out
    };
    let refs: Vec<&str> = list.iter().map(|s| s.as_str()).collect();
    let atoms = core_honeycomb(&refs, a, vacuum, buckling).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

#[pyfunction]
#[pyo3(signature = (a=2.46, vacuum=15.0, nx=1, ny=1))]
fn graphene(a: f64, vacuum: f64, nx: i32, ny: i32) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_graphene(a, vacuum, nx, ny).map_err(to_py_err)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (a=2.46, vacuum=15.0, nx=1, ny=1))]
fn graphene_rectangular(a: f64, vacuum: f64, nx: i32, ny: i32) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_graphene_rectangular(a, vacuum, nx, ny).map_err(to_py_err)?,
    ))
}

#[pyfunction]
fn tmd_parameters(metal: &str, chalcogen: &str) -> PyResult<(f64, f64)> {
    core_tmd_parameters(metal, chalcogen).map_err(to_py_err)
}

#[pyfunction]
fn known_tmds() -> Vec<String> {
    core_known_tmds()
}

#[pyfunction]
#[pyo3(signature = (metal, chalcogen, phase=None, a=0.0, thickness=0.0, vacuum=15.0))]
fn tmd(
    metal: &str,
    chalcogen: &str,
    phase: Option<&Bound<'_, PyAny>>,
    a: f64,
    thickness: f64,
    vacuum: f64,
) -> PyResult<PyAtoms> {
    let ph = parse_phase(phase)?;
    let atoms = core_tmd(metal, chalcogen, ph, a, thickness, vacuum).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

#[pyfunction]
fn set_vacuum(atoms: &PyAtoms, vacuum: f64) -> PyResult<()> {
    atoms.with_atoms_mut(|a| core_set_vacuum(a, vacuum).map_err(to_py_err))?
}

#[pyclass(name = "TubeGeometry", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyTubeGeometry {
    pub inner: TubeGeometry,
}

#[pymethods]
impl PyTubeGeometry {
    #[getter]
    fn radius(&self) -> f64 {
        self.inner.radius
    }
    #[getter]
    fn circumference(&self) -> f64 {
        self.inner.circumference
    }
    #[getter]
    fn period(&self) -> f64 {
        self.inner.period
    }
    #[getter]
    fn chiral_angle(&self) -> f64 {
        self.inner.chiral_angle
    }
    #[getter]
    fn cells(&self) -> i32 {
        self.inner.cells
    }
    fn __repr__(&self) -> String {
        self.inner.to_string_repr()
    }
}

#[pyfunction]
#[pyo3(signature = (n, m, a=2.46))]
fn tube_geometry(n: i32, m: i32, a: f64) -> PyResult<PyTubeGeometry> {
    Ok(PyTubeGeometry {
        inner: core_tube_geometry(n, m, a).map_err(to_py_err)?,
    })
}

#[pyfunction]
#[pyo3(signature = (sheet, n, m, length=1, vacuum=15.0))]
fn roll(sheet: &PyAtoms, n: i32, m: i32, length: i32, vacuum: f64) -> PyResult<PyAtoms> {
    let core = sheet.to_core_cloned()?;
    let tube = core_roll(&core, n, m, length, vacuum).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(tube))
}

#[pyfunction]
#[pyo3(signature = (n, m, length=1, a=2.46, symbol="C", vacuum=15.0))]
fn nanotube(
    n: i32,
    m: i32,
    length: i32,
    a: f64,
    symbol: &str,
    vacuum: f64,
) -> PyResult<PyAtoms> {
    let tube = core_nanotube(n, m, length, a, symbol, vacuum).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(tube))
}

#[pyclass(name = "SurfaceEnergy", from_py_object)]
#[derive(Clone, Copy)]
pub struct PySurfaceEnergy {
    pub inner: SurfaceEnergy,
}

#[pymethods]
impl PySurfaceEnergy {
    #[new]
    #[pyo3(signature = (h=1, k=0, l=0, energy=1.0))]
    fn new(h: i32, k: i32, l: i32, energy: f64) -> Self {
        Self {
            inner: SurfaceEnergy { h, k, l, energy },
        }
    }
    #[getter]
    fn h(&self) -> i32 {
        self.inner.h
    }
    #[getter]
    fn k(&self) -> i32 {
        self.inner.k
    }
    #[getter]
    fn l(&self) -> i32 {
        self.inner.l
    }
    #[getter]
    fn energy(&self) -> f64 {
        self.inner.energy
    }
    fn __repr__(&self) -> String {
        format!(
            "SurfaceEnergy(({}, {}, {}), energy={})",
            self.inner.h, self.inner.k, self.inner.l, self.inner.energy
        )
    }
}

fn parse_miller_key(key: &str) -> PyResult<[i32; 3]> {
    let trimmed = key.trim();
    if trimmed.contains(|c: char| c.is_whitespace() || c == ',' || c == ';') {
        let parts: Vec<&str> = trimmed
            .split(|c: char| c.is_whitespace() || c == ',' || c == ';')
            .filter(|p| !p.is_empty())
            .collect();
        if parts.len() == 3 {
            let h: i32 = parts[0]
                .parse()
                .map_err(|_| PyValueError::new_err(format!("invalid Miller index '{}'", key)))?;
            let k: i32 = parts[1]
                .parse()
                .map_err(|_| PyValueError::new_err(format!("invalid Miller index '{}'", key)))?;
            let l: i32 = parts[2]
                .parse()
                .map_err(|_| PyValueError::new_err(format!("invalid Miller index '{}'", key)))?;
            return Ok([h, k, l]);
        }
    }
    let mut vals = Vec::with_capacity(3);
    let chars: Vec<char> = trimmed.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let sign = if chars[i] == '-' {
            i += 1;
            -1
        } else {
            1
        };
        if i >= chars.len() || !chars[i].is_ascii_digit() {
            return Err(PyValueError::new_err(format!(
                "invalid Miller index '{}'",
                key
            )));
        }
        vals.push(sign * ((chars[i] as i32) - ('0' as i32)));
        i += 1;
    }
    if vals.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "expected three Miller indices, got '{}'",
            key
        )));
    }
    Ok([vals[0], vals[1], vals[2]])
}

fn parse_surface_energies(obj: &Bound<'_, PyAny>) -> PyResult<Vec<SurfaceEnergy>> {
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            let [h, k_idx, l] = parse_miller_key(&key)?;
            let energy: f64 = v.extract()?;
            out.push(SurfaceEnergy {
                h,
                k: k_idx,
                l,
                energy,
            });
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        if let Ok(se) = item.extract::<PySurfaceEnergy>() {
            out.push(se.inner);
            continue;
        }
        if let Ok((h, k, l, energy)) = item.extract::<(i32, i32, i32, f64)>() {
            out.push(SurfaceEnergy { h, k, l, energy });
            continue;
        }
        if let Ok((hkl, energy)) = item.extract::<([i32; 3], f64)>() {
            out.push(SurfaceEnergy {
                h: hkl[0],
                k: hkl[1],
                l: hkl[2],
                energy,
            });
            continue;
        }
        if let Ok(iter) = item.try_iter() {
            let elems: Vec<Bound<'_, PyAny>> = iter.collect::<PyResult<Vec<_>>>()?;
            if elems.len() == 4 {
                out.push(SurfaceEnergy {
                    h: elems[0].extract()?,
                    k: elems[1].extract()?,
                    l: elems[2].extract()?,
                    energy: elems[3].extract()?,
                });
                continue;
            }
            if elems.len() == 2 {
                let hkl = parse_size3(&elems[0])?;
                let energy: f64 = elems[1].extract()?;
                out.push(SurfaceEnergy {
                    h: hkl[0],
                    k: hkl[1],
                    l: hkl[2],
                    energy,
                });
                continue;
            }
        }
        return Err(PyTypeError::new_err(
            "surface energies must be a {hkl: energy} dict or sequence of [h, k, l, energy]",
        ));
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (symbol, shells, d, vacuum=10.0))]
fn icosahedron(symbol: &str, shells: i32, d: f64, vacuum: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_icosahedron(symbol, shells, d, vacuum).map_err(to_py_err)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (symbol, shells, a, vacuum=10.0))]
fn cuboctahedron(symbol: &str, shells: i32, a: f64, vacuum: f64) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_cuboctahedron(symbol, shells, a, vacuum).map_err(to_py_err)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (symbol, p, q, r=0, a=0.0, vacuum=10.0))]
fn decahedron(
    symbol: &str,
    p: i32,
    q: i32,
    r: i32,
    a: f64,
    vacuum: f64,
) -> PyResult<PyAtoms> {
    Ok(PyAtoms::from_core(
        core_decahedron(symbol, p, q, r, a, vacuum).map_err(to_py_err)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (symbol, lattice, a, energies, atoms=100, vacuum=10.0))]
fn wulff(
    symbol: &str,
    lattice: &Bound<'_, PyAny>,
    a: f64,
    energies: &Bound<'_, PyAny>,
    atoms: i32,
    vacuum: f64,
) -> PyResult<PyAtoms> {
    let lat = parse_lattice(lattice)?;
    let parsed_energies = parse_surface_energies(energies)?;
    let built = core_wulff(symbol, lat, a, &parsed_energies, atoms, vacuum).map_err(to_py_err)?;
    Ok(PyAtoms::from_core(built))
}

#[pyfunction]
fn equivalent_directions<'py>(
    py: Python<'py>,
    h: i32,
    k: i32,
    l: i32,
) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
    let dirs = core_equivalent_directions(h, k, l).map_err(to_py_err)?;
    Ok(dirs.into_iter().map(|v| vec3_to_array(py, v)).collect())
}

#[pyfunction]
fn reference_state<'py>(py: Python<'py>, symbol: &str) -> PyResult<Bound<'py, PyDict>> {
    let z = fastatoms_core::core::elements::number_from_symbol(symbol)
        .map_err(|e| BuildError::new_err(e.to_string()))?;
    let state = fastatoms_core::core::elements::reference_state(z)
        .map_err(|e| BuildError::new_err(e.to_string()))?;
    let out = PyDict::new(py);
    out.set_item("symmetry", state.symmetry)?;
    out.set_item("a", state.a)?;
    out.set_item("covera", state.covera)?;
    out.set_item("alpha", state.alpha)?;
    out.set_item("bovera", state.bovera)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (space_group, species_counts, seed=42, volume=None, min_distance_factor=0.75, max_attempts=200))]
fn random_crystal(
    space_group: i32,
    species_counts: Vec<(String, usize)>,
    seed: u64,
    volume: Option<f64>,
    min_distance_factor: f64,
    max_attempts: usize,
) -> PyResult<PyAtoms> {
    let refs: Vec<(&str, usize)> = species_counts
        .iter()
        .map(|(s, c)| (s.as_str(), *c))
        .collect();
    let opts = fastatoms_core::build::random_crystal::RandomCrystalOptions {
        seed,
        volume_a3: volume,
        min_distance_factor,
        max_attempts,
        ..Default::default()
    };
    let atoms = fastatoms_core::build::random_crystal::random_crystal(space_group, &refs, &opts)
        .map_err(to_py_err)?;
    Ok(PyAtoms::from_core(atoms))
}

pub fn register(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "build")?;
    sub.add_class::<PyLattice>()?;
    sub.add_class::<PySite>()?;
    sub.add_class::<PyPhase>()?;
    sub.add_class::<PyTubeGeometry>()?;
    sub.add_class::<PySurfaceEnergy>()?;

    sub.add_function(wrap_pyfunction!(reference_state, &sub)?)?;

    sub.add_function(wrap_pyfunction!(bulk, &sub)?)?;
    sub.add_function(wrap_pyfunction!(sc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fcc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bcc, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hcp, &sub)?)?;
    sub.add_function(wrap_pyfunction!(diamond, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rocksalt, &sub)?)?;
    sub.add_function(wrap_pyfunction!(zincblende, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cscl, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fluorite, &sub)?)?;
    sub.add_function(wrap_pyfunction!(wurtzite, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hexagonal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tetragonal, &sub)?)?;
    sub.add_function(wrap_pyfunction!(orthorhombic, &sub)?)?;
    sub.add_function(wrap_pyfunction!(rhombohedral, &sub)?)?;

    sub.add_function(wrap_pyfunction!(surface, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fcc100, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fcc110, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fcc111, &sub)?)?;
    sub.add_function(wrap_pyfunction!(fcc211, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bcc100, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bcc110, &sub)?)?;
    sub.add_function(wrap_pyfunction!(bcc111, &sub)?)?;
    sub.add_function(wrap_pyfunction!(hcp0001, &sub)?)?;
    sub.add_function(wrap_pyfunction!(diamond100, &sub)?)?;
    sub.add_function(wrap_pyfunction!(diamond111, &sub)?)?;
    sub.add_function(wrap_pyfunction!(add_vacuum, &sub)?)?;
    sub.add_function(wrap_pyfunction!(add_adsorbate, &sub)?)?;

    sub.add_function(wrap_pyfunction!(honeycomb, &sub)?)?;
    sub.add_function(wrap_pyfunction!(graphene, &sub)?)?;
    sub.add_function(wrap_pyfunction!(graphene_rectangular, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tmd_parameters, &sub)?)?;
    sub.add_function(wrap_pyfunction!(known_tmds, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tmd, &sub)?)?;
    sub.add_function(wrap_pyfunction!(set_vacuum, &sub)?)?;

    sub.add_function(wrap_pyfunction!(tube_geometry, &sub)?)?;
    sub.add_function(wrap_pyfunction!(roll, &sub)?)?;
    sub.add_function(wrap_pyfunction!(nanotube, &sub)?)?;

    sub.add_function(wrap_pyfunction!(icosahedron, &sub)?)?;
    sub.add_function(wrap_pyfunction!(cuboctahedron, &sub)?)?;
    sub.add_function(wrap_pyfunction!(decahedron, &sub)?)?;
    sub.add_function(wrap_pyfunction!(wulff, &sub)?)?;
    sub.add_function(wrap_pyfunction!(equivalent_directions, &sub)?)?;
    sub.add_function(wrap_pyfunction!(random_crystal, &sub)?)?;

    parent.add_submodule(&sub)?;
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    modules.set_item("fastatoms._core.build", &sub)?;
    Ok(())
}
