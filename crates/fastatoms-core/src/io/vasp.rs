use std::fs;
use std::sync::{Arc, Mutex};

use crate::calculators::{Results, SinglePointCalculator};
use crate::core::atoms::Atoms;
use crate::core::constraints::FixAtoms;
use crate::core::elements::try_number_from_symbol;
use crate::core::units;
use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};

#[derive(Clone, Debug)]
pub struct PoscarOptions {
    pub direct: bool,
    pub comment: String,
    pub selective_dynamics: bool,
    pub precision: usize,
}

impl Default for PoscarOptions {
    fn default() -> Self {
        Self {
            direct: true,
            comment: String::new(),
            selective_dynamics: true,
            precision: 16,
        }
    }
}

fn split(line: &str) -> Vec<&str> {
    line.split_whitespace().collect()
}

fn require_line<'a>(lines: &mut std::iter::Peekable<std::str::Lines<'a>>, origin: &str, what: &str) -> Result<&'a str> {
    lines.next().ok_or_else(|| {
        FastAtomsError::extxyz(format!(
            "vasp: '{}' ends where the {} should be",
            origin, what
        ))
    })
}

fn to_double(text: &str, origin: &str, what: &str) -> Result<f64> {
    text.parse::<f64>().map_err(|_| {
        FastAtomsError::extxyz(format!(
            "vasp: '{}': the {} should be a number, not '{}'",
            origin, what, text
        ))
    })
}

fn to_long(text: &str, origin: &str, what: &str) -> Result<i64> {
    text.parse::<i64>().map_err(|_| {
        FastAtomsError::extxyz(format!(
            "vasp: '{}': the {} should be a whole number, not '{}'",
            origin, what, text
        ))
    })
}

fn all_are_symbols(fields: &[&str]) -> bool {
    !fields.is_empty() && fields.iter().all(|f| try_number_from_symbol(f) > 0)
}

fn read_cell<'a>(
    lines: &mut std::iter::Peekable<std::str::Lines<'a>>,
    origin: &str,
    scale: f64,
) -> Result<Mat3> {
    let mut cell = Mat3::default();
    for row in 0..3 {
        let fields = split(require_line(lines, origin, "cell")?);
        if fields.len() < 3 {
            return Err(FastAtomsError::extxyz(format!(
                "vasp: '{}': a cell vector is three numbers, not {}",
                origin,
                fields.len()
            )));
        }
        for col in 0..3 {
            cell.m[3 * row + col] = scale * to_double(fields[col], origin, "cell vector")?;
        }
    }
    Ok(cell)
}

fn expand_species(names: &[&str], counts: &[&str], origin: &str) -> Result<Vec<String>> {
    if names.len() != counts.len() {
        return Err(FastAtomsError::extxyz(format!(
            "vasp: '{}': {} species but {} counts; they have to line up",
            origin,
            names.len(),
            counts.len()
        )));
    }
    let mut symbols = Vec::new();
    for (&name, &count_str) in names.iter().zip(counts.iter()) {
        let count = to_long(count_str, origin, "atom count")?;
        if count < 0 {
            return Err(FastAtomsError::extxyz(format!(
                "vasp: '{}': a negative atom count",
                origin
            )));
        }
        for _ in 0..count {
            symbols.push(name.to_string());
        }
    }
    Ok(symbols)
}

pub fn parse_poscar(text: &str, origin: &str) -> Result<Atoms> {
    let mut lines = text.lines().peekable();
    let comment = require_line(&mut lines, origin, "comment line")?;

    let scale_fields = split(require_line(&mut lines, origin, "scale factor")?);
    if scale_fields.is_empty() {
        return Err(FastAtomsError::extxyz(format!(
            "vasp: '{}': no scale factor on line 2",
            origin
        )));
    }
    let mut scale = to_double(scale_fields[0], origin, "scale factor")?;

    let mut cell = read_cell(&mut lines, origin, 1.0)?;
    if scale < 0.0 {
        let volume = cell.determinant().abs();
        scale = (-scale / volume).cbrt();
    }
    for elem in &mut cell.m {
        *elem *= scale;
    }

    let first = split(require_line(&mut lines, origin, "species or counts")?);
    let (names, counts) = if all_are_symbols(&first) {
        let counts = split(require_line(&mut lines, origin, "atom counts")?);
        (first, counts)
    } else {
        let from_comment = split(comment);
        if !all_are_symbols(&from_comment) {
            return Err(FastAtomsError::extxyz(format!(
                "vasp: '{}' has no species line, and its comment line does not name the elements either. This is a VASP 4 file whose species only exist in its POTCAR; add a species line (VASP 5 style) above the counts.",
                origin
            )));
        }
        (from_comment, first)
    };

    let symbols = expand_species(&names, &counts, origin)?;
    let count = symbols.len();

    let mut mode = require_line(&mut lines, origin, "coordinate mode")?;
    let mut selective = false;
    if mode.starts_with('S') || mode.starts_with('s') {
        selective = true;
        mode = require_line(&mut lines, origin, "coordinate mode")?;
    }
    let direct =
        mode.is_empty() || mode.starts_with('D') || mode.starts_with('d') || mode.starts_with('\r');

    let mut coordinates = vec![0.0; 3 * count];
    let mut fixed = Vec::new();
    for atom in 0..count {
        let fields = split(require_line(&mut lines, origin, "position")?);
        if fields.len() < 3 {
            return Err(FastAtomsError::extxyz(format!(
                "vasp: '{}': position {} has {} numbers, not three",
                origin,
                atom + 1,
                fields.len()
            )));
        }
        for axis in 0..3 {
            coordinates[3 * atom + axis] = to_double(fields[axis], origin, "position")?;
        }
        if selective && fields.len() >= 6 {
            let fx = fields[3].starts_with('T') || fields[3].starts_with('t');
            let fy = fields[4].starts_with('T') || fields[4].starts_with('t');
            let fz = fields[5].starts_with('T') || fields[5].starts_with('t');
            if !(fx && fy && fz) {
                fixed.push(atom);
            }
        }
    }

    let mut atoms = Atoms::from_symbols(&symbols, vec![0.0; 3 * count], Default::default())?;
    atoms.set_cell_matrix(cell, false)?;
    atoms.set_pbc_all(true);
    if direct {
        atoms.set_scaled_positions(&coordinates)?;
    } else {
        for v in &mut coordinates {
            *v *= scale;
        }
        atoms.set_positions(&coordinates)?;
    }
    if !fixed.is_empty() {
        atoms.add_constraint(Arc::new(FixAtoms::new(fixed)))?;
    }
    Ok(atoms)
}

pub fn read_poscar(path: &str) -> Result<Atoms> {
    let text = fs::read_to_string(path)
        .map_err(|_| FastAtomsError::extxyz(format!("vasp: cannot open '{}'", path)))?;
    parse_poscar(&text, path)
}

pub fn poscar_to_string(atoms: &Atoms, options: PoscarOptions) -> Result<String> {
    let count = atoms.size();
    if count == 0 {
        return Err(FastAtomsError::extxyz(
            "vasp: a POSCAR needs at least one atom",
        ));
    }
    if atoms.cell().matrix().determinant().abs() < 1e-12 {
        return Err(FastAtomsError::extxyz(
            "vasp: a POSCAR needs a cell; this structure has none",
        ));
    }

    let mut order: Vec<String> = Vec::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let symbols = atoms.symbols();
    for (atom, sym) in symbols.iter().enumerate() {
        if let Some(pos) = order.iter().position(|s| s == sym) {
            groups[pos].push(atom);
        } else {
            order.push(sym.clone());
            groups.push(vec![atom]);
        }
    }

    let mut comment = options.comment;
    if comment.is_empty() {
        let parts: Vec<String> = order
            .iter()
            .zip(groups.iter())
            .map(|(s, g)| format!("{}{}", s, g.len()))
            .collect();
        comment = parts.join(" ");
    }

    let mut out = format!("{}\n1.0\n", comment);
    let cell = atoms.cell().matrix();
    for row in 0..3 {
        for col in 0..3 {
            out.push_str(&format!(
                "  {:.*}",
                options.precision,
                cell.m[3 * row + col]
            ));
        }
        out.push('\n');
    }
    out.push_str(&order.join(" "));
    out.push('\n');
    let counts_line: Vec<String> = groups.iter().map(|g| g.len().to_string()).collect();
    out.push_str(&counts_line.join(" "));
    out.push('\n');

    let mut fixed = vec![false; count];
    let mut any_fixed = false;
    if options.selective_dynamics {
        for c in atoms.constraints() {
            for &idx in c.indices() {
                if idx < count {
                    fixed[idx] = true;
                    any_fixed = true;
                }
            }
        }
    }
    if any_fixed {
        out.push_str("Selective dynamics\n");
    }
    out.push_str(if options.direct {
        "Direct\n"
    } else {
        "Cartesian\n"
    });

    let coordinates = if options.direct {
        atoms.scaled_positions(false)?
    } else {
        atoms.positions().to_vec()
    };
    for group in &groups {
        for &atom in group {
            for axis in 0..3 {
                out.push_str(&format!(
                    "  {:.*}",
                    options.precision,
                    coordinates[3 * atom + axis]
                ));
            }
            if any_fixed {
                out.push_str(if fixed[atom] {
                    "   F   F   F"
                } else {
                    "   T   T   T"
                });
            }
            out.push('\n');
        }
    }
    Ok(out)
}

pub fn write_poscar(path: &str, atoms: &Atoms, options: PoscarOptions) -> Result<()> {
    let text = poscar_to_string(atoms, options)?;
    fs::write(path, text.as_bytes())
        .map_err(|_| FastAtomsError::extxyz(format!("vasp: writing '{}' failed", path)))
}

pub fn read_xdatcar(path: &str) -> Result<Vec<Atoms>> {
    let text = fs::read_to_string(path)
        .map_err(|_| FastAtomsError::extxyz(format!("vasp: cannot open '{}'", path)))?;
    let mut lines = text.lines().peekable();
    let mut frames = Vec::new();
    let mut cell = Mat3::default();
    let mut symbols: Vec<String> = Vec::new();
    let mut have_header = false;

    while let Some(line) = lines.next() {
        let fields = split(line);
        if fields.is_empty() {
            continue;
        }
        let is_marker =
            line.contains("configuration=") || (fields[0] == "Direct" && fields.len() <= 2);
        if !is_marker {
            let scale_fields = split(require_line(&mut lines, path, "scale factor")?);
            if scale_fields.is_empty() {
                return Err(FastAtomsError::extxyz(format!(
                    "vasp: '{}': no scale factor after the comment",
                    path
                )));
            }
            let scale = to_double(scale_fields[0], path, "scale factor")?;
            cell = read_cell(&mut lines, path, scale)?;
            let names = split(require_line(&mut lines, path, "species")?);
            if !all_are_symbols(&names) {
                return Err(FastAtomsError::extxyz(format!(
                    "vasp: '{}' does not name its species; an XDATCAR without a species line cannot be read on its own",
                    path
                )));
            }
            let counts = split(require_line(&mut lines, path, "atom counts")?);
            symbols = expand_species(&names, &counts, path)?;
            have_header = true;
            continue;
        }

        if !have_header {
            return Err(FastAtomsError::extxyz(format!(
                "vasp: '{}' starts with a frame marker but no header",
                path
            )));
        }

        let mut scaled = vec![0.0; 3 * symbols.len()];
        for atom in 0..symbols.len() {
            let pos = split(require_line(&mut lines, path, "position")?);
            if pos.len() < 3 {
                return Err(FastAtomsError::extxyz(format!(
                    "vasp: '{}': frame {} is short of positions",
                    path,
                    frames.len() + 1
                )));
            }
            for axis in 0..3 {
                scaled[3 * atom + axis] = to_double(pos[axis], path, "position")?;
            }
        }

        let mut frame = Atoms::from_symbols(&symbols, vec![0.0; 3 * symbols.len()], Default::default())?;
        frame.set_cell_matrix(cell, false)?;
        frame.set_pbc_all(true);
        frame.set_scaled_positions(&scaled)?;
        frames.push(frame);
    }

    if frames.is_empty() {
        return Err(FastAtomsError::extxyz(format!(
            "vasp: '{}' holds no frames",
            path
        )));
    }
    Ok(frames)
}

fn flush_outcar_frame(
    symbols: &[String],
    have_cell: bool,
    cell: Mat3,
    frames: &mut Vec<Atoms>,
    positions: &mut Vec<f64>,
    forces: &mut Vec<f64>,
    stress: &mut Option<[f64; 6]>,
    energy: &mut Option<f64>,
    free_energy: &mut Option<f64>,
) -> Result<()> {
    if positions.is_empty() || symbols.is_empty() {
        return Ok(());
    }
    let mut atoms = Atoms::from_symbols(symbols, positions.clone(), Default::default())?;
    if have_cell {
        atoms.set_cell_matrix(cell, false)?;
        atoms.set_pbc_all(true);
    }
    let mut res = Results {
        energy: *energy,
        free_energy: free_energy.or(*energy),
        stress: *stress,
        ..Results::default()
    };
    if forces.len() == positions.len() {
        res.forces = forces.clone();
    }
    if res.energy.is_some() || !res.forces.is_empty() {
        let calc = Arc::new(Mutex::new(SinglePointCalculator::new(&atoms, res)));
        atoms.set_calculator(Some(calc));
    }
    frames.push(atoms);
    positions.clear();
    forces.clear();
    *stress = None;
    *energy = None;
    *free_energy = None;
    Ok(())
}

pub fn read_outcar(path: &str) -> Result<Vec<Atoms>> {
    let text = fs::read_to_string(path)
        .map_err(|_| FastAtomsError::extxyz(format!("vasp: cannot open '{}'", path)))?;
    let mut lines = text.lines().peekable();

    let mut species: Vec<String> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut symbols: Vec<String> = Vec::new();
    let mut cell = Mat3::default();
    let mut have_cell = false;

    let mut frames: Vec<Atoms> = Vec::new();
    let mut positions: Vec<f64> = Vec::new();
    let mut forces: Vec<f64> = Vec::new();
    let mut stress: Option<[f64; 6]> = None;
    let mut energy: Option<f64> = None;
    let mut free_energy: Option<f64> = None;

    while let Some(line) = lines.next() {
        if line.contains("VRHFIN") {
            if let Some(eq) = line.find('=') {
                let mut sym = String::new();
                for c in line[eq + 1..].chars() {
                    if c.is_ascii_alphabetic() {
                        sym.push(c);
                    } else if !sym.is_empty() {
                        break;
                    }
                }
                if try_number_from_symbol(&sym) > 0 {
                    species.push(sym);
                }
            }
            continue;
        }
        if line.contains("ions per type") {
            if let Some(eq) = line.find('=') {
                counts.clear();
                for f in split(&line[eq + 1..]) {
                    counts.push(to_long(f, path, "ion count")? as usize);
                }
                if species.len() == counts.len() {
                    symbols.clear();
                    for (sp, &c) in species.iter().zip(counts.iter()) {
                        for _ in 0..c {
                            symbols.push(sp.clone());
                        }
                    }
                }
            }
            continue;
        }
        if line.contains("direct lattice vectors") {
            for row in 0..3 {
                let fields = split(require_line(&mut lines, path, "lattice vector")?);
                if fields.len() < 3 {
                    break;
                }
                for col in 0..3 {
                    cell.m[3 * row + col] = to_double(fields[col], path, "lattice vector")?;
                }
                have_cell = true;
            }
            continue;
        }
        if line.contains("in kB") {
            let fields = split(line);
            if fields.len() >= 8 {
                let kbar_to_ev_per_a3 = 0.1 * units::GPa;
                let xx = to_double(fields[2], path, "stress")?;
                let yy = to_double(fields[3], path, "stress")?;
                let zz = to_double(fields[4], path, "stress")?;
                let xy = to_double(fields[5], path, "stress")?;
                let yz = to_double(fields[6], path, "stress")?;
                let zx = to_double(fields[7], path, "stress")?;
                let mut voigt = [xx, yy, zz, yz, zx, xy];
                for v in &mut voigt {
                    *v *= -kbar_to_ev_per_a3;
                }
                stress = Some(voigt);
            }
            continue;
        }
        if line.contains("TOTAL-FORCE") {
            require_line(&mut lines, path, "force table rule")?;
            positions.clear();
            forces.clear();
            while let Some(row_line) = lines.next() {
                let fields = split(row_line);
                if fields.len() < 6 {
                    break;
                }
                for axis in 0..3 {
                    positions.push(to_double(fields[axis], path, "position")?);
                    forces.push(to_double(fields[axis + 3], path, "force")?);
                }
            }
            continue;
        }
        if line.contains("free  energy   TOTEN") {
            let fields = split(line);
            if fields.len() >= 5 {
                free_energy = Some(to_double(fields[4], path, "free energy")?);
            }
            continue;
        }
        if line.contains("energy(sigma->0)") {
            if let Some(marker) = line.rfind('=') {
                let fields = split(&line[marker + 1..]);
                if !fields.is_empty() {
                    energy = Some(to_double(fields[0], path, "energy")?);
                }
            }
            flush_outcar_frame(
                &symbols,
                have_cell,
                cell,
                &mut frames,
                &mut positions,
                &mut forces,
                &mut stress,
                &mut energy,
                &mut free_energy,
            )?;
            continue;
        }
    }
    flush_outcar_frame(
        &symbols,
        have_cell,
        cell,
        &mut frames,
        &mut positions,
        &mut forces,
        &mut stress,
        &mut energy,
        &mut free_energy,
    )?;

    if frames.is_empty() {
        return Err(FastAtomsError::extxyz(format!(
            "vasp: '{}' holds no completed ionic steps",
            path
        )));
    }
    Ok(frames)
}
