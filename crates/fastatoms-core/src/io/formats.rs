use crate::core::atoms::Atoms;
use crate::error::{FastAtomsError, Result};
use crate::io::cif::{read_cif_frames, write_cif, CifOptions};
use crate::io::extxyz::{
    read_extxyz, read_extxyz_frames, write_extxyz, write_extxyz_frames, ExtxyzOptions,
};
use crate::io::lammps::{read_lammps_data, write_lammps_data};
use crate::io::mcif::{read_mcif, write_mcif};
use crate::io::pdb::{read_pdb, write_pdb};
use crate::io::xsf::{read_xsf, write_xsf};
use crate::io::vasp::{
    read_outcar, read_poscar, read_xdatcar, write_poscar, PoscarOptions,
};
use crate::io::yaml_input::{read_yaml_file, write_yaml_file};
use crate::util::text::lowercase;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Extxyz,
    Yaml,
    Poscar,
    Xdatcar,
    Outcar,
    Cif,
    Mcif,
    LammpsData,
    Pdb,
    SiestaXv,
    Xsf,
    QeIn,
}

pub fn format_name(format: Format) -> &'static str {
    match format {
        Format::Yaml => "yaml",
        Format::Poscar => "poscar",
        Format::Xdatcar => "xdatcar",
        Format::Outcar => "outcar",
        Format::Cif => "cif",
        Format::Mcif => "mcif",
        Format::LammpsData => "lammps",
        Format::Pdb => "pdb",
        Format::SiestaXv => "xv",
        Format::Xsf => "xsf",
        Format::QeIn => "pwi",
        Format::Extxyz => "extxyz",
    }
}

fn extension_of(path: &str) -> String {
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match name.rfind('.') {
        Some(dot) if dot + 1 < name.len() => lowercase(&name[dot + 1..]),
        _ => String::new(),
    }
}

pub fn unsupported_format_name(path: &str) -> &'static str {
    const KNOWN: [(&str, &str); 14] = [
        ("traj", "ASE trajectory"),
        ("json", "JSON"),
        ("cube", "Gaussian cube"),
        ("gro", "GROMACS"),
        ("mol", "MDL molfile"),
        ("sdf", "MDL SDF"),
        ("cml", "Chemical Markup"),
        ("pwo", "Quantum ESPRESSO output"),
        ("fdf", "SIESTA"),
        ("res", "SHELX"),
        ("cfg", "AtomEye"),
        ("gen", "DFTB+"),
        ("nc", "NetCDF"),
        ("db", "ASE database"),
    ];
    let ext = extension_of(path);
    for (suffix, name) in KNOWN {
        if ext == suffix {
            return name;
        }
    }
    let base = path.rsplit(['/', '\\']).next().unwrap_or(path);
    for (stem, name) in [
        ("CHGCAR", "VASP CHGCAR"),
        ("LOCPOT", "VASP LOCPOT"),
        ("WAVECAR", "VASP WAVECAR"),
        ("PROCAR", "VASP PROCAR"),
    ] {
        if base == stem {
            return name;
        }
    }
    ""
}

pub fn format_from_path(path: &str) -> Format {
    let ext = extension_of(path);
    if ext == "yaml" || ext == "yml" {
        return Format::Yaml;
    }
    if ext == "vasp" || ext == "poscar" || ext == "contcar" {
        return Format::Poscar;
    }
    if ext == "cif" {
        return Format::Cif;
    }
    if ext == "lmp" || ext == "data" {
        return Format::LammpsData;
    }
    if ext == "mcif" {
        return Format::Mcif;
    }
    if ext == "pdb" {
        return Format::Pdb;
    }
    if ext == "xv" {
        return Format::SiestaXv;
    }
    if ext == "xsf" {
        return Format::Xsf;
    }
    if ext == "pwi" {
        return Format::QeIn;
    }
    let base = path.rsplit(['/', '\\']).next().unwrap_or(path);
    if base.starts_with("data.") {
        return Format::LammpsData;
    }
    if base.starts_with("POSCAR") || base.starts_with("CONTCAR") {
        return Format::Poscar;
    }
    if base.starts_with("XDATCAR") {
        return Format::Xdatcar;
    }
    if base.starts_with("OUTCAR") {
        return Format::Outcar;
    }
    Format::Extxyz
}

pub fn format_from_name(name: &str) -> Result<Format> {
    match lowercase(name).as_str() {
        "extxyz" | "xyz" => Ok(Format::Extxyz),
        "yaml" | "yml" => Ok(Format::Yaml),
        "poscar" | "contcar" | "vasp" => Ok(Format::Poscar),
        "xdatcar" => Ok(Format::Xdatcar),
        "outcar" => Ok(Format::Outcar),
        "cif" => Ok(Format::Cif),
        "mcif" => Ok(Format::Mcif),
        "lammps" | "lmp" | "lammps-data" => Ok(Format::LammpsData),
        "pdb" => Ok(Format::Pdb),
        "xv" | "siesta-xv" => Ok(Format::SiestaXv),
        "xsf" => Ok(Format::Xsf),
        "pwi" | "espresso-in" => Ok(Format::QeIn),
        _ => Err(FastAtomsError::invalid_argument(format!(
            "unknown format '{}'; expected extxyz, yaml, poscar, xdatcar, outcar, cif, lammps, pdb, xv, xsf or pwi",
            name
        ))),
    }
}

fn pick(mut frames: Vec<Atoms>, frame: isize, path: &str) -> Result<Atoms> {
    let count = frames.len() as isize;
    let index = if frame < 0 { count + frame } else { frame };
    if index < 0 || index >= count {
        return Err(FastAtomsError::extxyz(format!(
            "io: '{}' has {} frames, so there is no frame {}",
            path, count, frame
        )));
    }
    Ok(frames.swap_remove(index as usize))
}

pub fn read(path: &str, frame: isize) -> Result<Atoms> {
    match format_from_path(path) {
        Format::Yaml => Ok(read_yaml_file(path)?.atoms),
        Format::Poscar => read_poscar(path),
        Format::Xdatcar => pick(read_xdatcar(path)?, frame, path),
        Format::Outcar => pick(read_outcar(path)?, frame, path),
        Format::Cif => pick(read_cif_frames(path, 1e-4)?, frame, path),
        Format::Mcif => read_mcif(std::path::Path::new(path)),
        Format::LammpsData => read_lammps_data(path),
        Format::Pdb => read_pdb(path),
        Format::SiestaXv => {
            let text = crate::util::text::read_text_file(std::path::Path::new(path))?;
            crate::calculators::siesta::SiestaCalculator::parse_xv_text(&text)
        }
        Format::Xsf => read_xsf(path),
        Format::QeIn => {
            let text = crate::util::text::read_text_file(std::path::Path::new(path))?;
            crate::calculators::quantum_espresso::QuantumEspressoCalculator::parse_structure_input(&text)
        }
        Format::Extxyz => read_extxyz(path, frame),
    }
}

pub fn read_frames(path: &str) -> Result<Vec<Atoms>> {
    match format_from_path(path) {
        Format::Yaml => Ok(vec![read_yaml_file(path)?.atoms]),
        Format::Poscar => Ok(vec![read_poscar(path)?]),
        Format::Xdatcar => read_xdatcar(path),
        Format::Outcar => read_outcar(path),
        Format::Cif => read_cif_frames(path, 1e-4),
        Format::Mcif => Ok(vec![read_mcif(std::path::Path::new(path))?]),
        Format::LammpsData => Ok(vec![read_lammps_data(path)?]),
        Format::Pdb => Ok(vec![read_pdb(path)?]),
        Format::SiestaXv => {
            let text = crate::util::text::read_text_file(std::path::Path::new(path))?;
            Ok(vec![crate::calculators::siesta::SiestaCalculator::parse_xv_text(&text)?])
        }
        Format::Xsf => Ok(vec![read_xsf(path)?]),
        Format::QeIn => {
            let text = crate::util::text::read_text_file(std::path::Path::new(path))?;
            Ok(vec![crate::calculators::quantum_espresso::QuantumEspressoCalculator::parse_structure_input(&text)?])
        }
        Format::Extxyz => read_extxyz_frames(path),
    }
}

fn refuse_foreign_format(path: &str) -> Result<()> {
    let name = unsupported_format_name(path);
    if !name.is_empty() {
        return Err(FastAtomsError::extxyz(format!(
            "io: '{}' names a {} file, which this build cannot write. Writing extended XYZ under that name would produce a file nothing can read as what it claims to be. Use .extxyz or .xyz, or give the file a name that does not promise a format.",
            path, name
        )));
    }
    Ok(())
}

pub fn write(path: &str, atoms: &Atoms, options: ExtxyzOptions) -> Result<()> {
    refuse_foreign_format(path)?;
    match format_from_path(path) {
        Format::Yaml => write_yaml_file(path, atoms, false),
        Format::Poscar => write_poscar(path, atoms, PoscarOptions::default()),
        Format::Cif => write_cif(path, atoms, CifOptions::default()),
        Format::Mcif => write_mcif(std::path::Path::new(path), atoms),
        Format::LammpsData => write_lammps_data(path, atoms),
        Format::Pdb => write_pdb(path, atoms),
        Format::SiestaXv => {
            let text = crate::calculators::siesta::SiestaCalculator::xv_string(atoms)?;
            crate::util::text::write_text_file(std::path::Path::new(path), &text)
        }
        Format::Xsf => write_xsf(path, atoms),
        Format::QeIn => Err(FastAtomsError::extxyz(
            "io: writing Quantum ESPRESSO .pwi files requires pseudopotentials; use QuantumEspressoCalculator",
        )),
        Format::Xdatcar | Format::Outcar => Err(FastAtomsError::extxyz(format!(
            "io: {} is output from a VASP run, not input to one; write a POSCAR, or an .extxyz trajectory",
            format_name(format_from_path(path))
        ))),
        Format::Extxyz => write_extxyz(path, atoms, options),
    }
}

pub fn write_frames(path: &str, frames: &[Atoms], options: ExtxyzOptions) -> Result<()> {
    refuse_foreign_format(path)?;
    match format_from_path(path) {
        Format::Extxyz => write_extxyz_frames(path, frames, options),
        Format::Yaml => Err(FastAtomsError::extxyz(format!(
            "io: YAML holds one structure, so a {}-frame trajectory cannot be written to '{}'. Use an .extxyz file, which is what the format is for.",
            frames.len(),
            path
        ))),
        fmt => {
            if frames.len() != 1 {
                return Err(FastAtomsError::extxyz(format!(
                    "io: {} holds a single structure, so a {}-frame trajectory cannot be written to '{}'; use .extxyz",
                    format_name(fmt),
                    frames.len(),
                    path
                )));
            }
            write(path, &frames[0], options)
        }
    }
}

pub fn append(path: &str, atoms: &Atoms, mut options: ExtxyzOptions) -> Result<()> {
    refuse_foreign_format(path)?;
    let fmt = format_from_path(path);
    if fmt != Format::Extxyz {
        return Err(FastAtomsError::extxyz(format!(
            "io: {} does not support frame appending; use .extxyz",
            format_name(fmt)
        )));
    }
    options.append = true;
    write_extxyz(path, atoms, options)
}
