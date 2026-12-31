//! Reader and writer for LAMMPS data files (`.lmp`, `.data`).
//!
//! Supports orthogonal and triclinic boxes (`xlo xhi`, `ylo yhi`, `zlo zhi`,
//! optional `xy xz yz`), `Masses` section (matching elements by nearest atomic
//! mass), and `Atoms` in `atomic`, `charge`, or `full` style.

use std::collections::BTreeMap;

use crate::core::atoms::Atoms;
use crate::core::cell::Cell;
use crate::core::elements::{atomic_mass, MAX_ATOMIC_NUMBER};
use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};
use crate::util::text::{read_text_file, write_text_file};

fn nearest_atomic_number(mass: f64) -> i32 {
    let mut best_z = 1i32;
    let mut best_diff = f64::MAX;
    for z in 1..=(MAX_ATOMIC_NUMBER as i32) {
        if let Ok(m) = atomic_mass(z) {
            let diff = (m - mass).abs();
            if diff < best_diff {
                best_diff = diff;
                best_z = z;
            }
        }
    }
    best_z
}

fn strip_comment(line: &str) -> &str {
    line.split('#').next().unwrap_or("").trim()
}

/// Parse a LAMMPS data file from text into [`Atoms`].
pub fn parse_lammps_data(text: &str, origin: &str) -> Result<Atoms> {
    let mut natoms: usize = 0;
    let mut ntypes: usize = 0;
    let mut xlo = 0.0f64;
    let mut xhi = 0.0f64;
    let mut ylo = 0.0f64;
    let mut yhi = 0.0f64;
    let mut zlo = 0.0f64;
    let mut zhi = 0.0f64;
    let mut xy = 0.0f64;
    let mut xz = 0.0f64;
    let mut yz = 0.0f64;

    let mut masses: BTreeMap<usize, f64> = BTreeMap::new();
    let mut atom_style = String::new();
    let mut section = String::new();

    struct RawAtom {
        id: usize,
        atype: usize,
        charge: Option<f64>,
        pos: [f64; 3],
    }
    let mut raw_atoms: Vec<RawAtom> = Vec::new();

    for raw in text.lines() {
        let line = strip_comment(raw);
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower == "masses" {
            section = "masses".to_string();
            continue;
        }
        if lower == "atoms" {
            section = "atoms".to_string();
            if let Some(comment) = raw.split('#').nth(1) {
                atom_style = comment.trim().to_ascii_lowercase();
            }
            continue;
        }
        if lower.starts_with("velocities")
            || lower.starts_with("bonds")
            || lower.starts_with("angles")
            || lower.starts_with("dihedrals")
            || lower.starts_with("impropers")
            || lower.starts_with("pair coeffs")
        {
            section = "other".to_string();
            continue;
        }

        let toks: Vec<&str> = line.split_whitespace().collect();
        match section.as_str() {
            "" => {
                if toks.len() >= 2 && toks[1] == "atoms" {
                    natoms = toks[0].parse().map_err(|_| {
                        FastAtomsError::extxyz(format!("lammps '{}': invalid atom count", origin))
                    })?;
                } else if toks.len() >= 3 && toks[1] == "atom" && toks[2] == "types" {
                    ntypes = toks[0].parse().unwrap_or(0);
                } else if toks.len() >= 4 && toks[2] == "xlo" && toks[3] == "xhi" {
                    xlo = toks[0].parse().unwrap_or(0.0);
                    xhi = toks[1].parse().unwrap_or(0.0);
                } else if toks.len() >= 4 && toks[2] == "ylo" && toks[3] == "yhi" {
                    ylo = toks[0].parse().unwrap_or(0.0);
                    yhi = toks[1].parse().unwrap_or(0.0);
                } else if toks.len() >= 4 && toks[2] == "zlo" && toks[3] == "zhi" {
                    zlo = toks[0].parse().unwrap_or(0.0);
                    zhi = toks[1].parse().unwrap_or(0.0);
                } else if toks.len() >= 6 && toks[3] == "xy" && toks[4] == "xz" && toks[5] == "yz" {
                    xy = toks[0].parse().unwrap_or(0.0);
                    xz = toks[1].parse().unwrap_or(0.0);
                    yz = toks[2].parse().unwrap_or(0.0);
                }
            }
            "masses" => {
                if toks.len() >= 2 {
                    if let (Ok(t), Ok(m)) = (toks[0].parse::<usize>(), toks[1].parse::<f64>()) {
                        masses.insert(t, m);
                    }
                }
            }
            "atoms" => {
                if toks.len() < 5 {
                    continue;
                }
                let id: usize = toks[0].parse().map_err(|_| {
                    FastAtomsError::extxyz(format!("lammps '{}': invalid atom id '{}'", origin, toks[0]))
                })?;
                let atype: usize = toks[1].parse().map_err(|_| {
                    FastAtomsError::extxyz(format!("lammps '{}': invalid atom type '{}'", origin, toks[1]))
                })?;
                let (charge, x, y, z) = if atom_style == "full" || (atom_style.is_empty() && toks.len() >= 7) {
                    let q = toks[3].parse::<f64>().unwrap_or(0.0);
                    (
                        Some(q),
                        toks[4].parse::<f64>().unwrap_or(0.0),
                        toks[5].parse::<f64>().unwrap_or(0.0),
                        toks[6].parse::<f64>().unwrap_or(0.0),
                    )
                } else if atom_style == "charge" || (atom_style.is_empty() && toks.len() == 6) {
                    let q = toks[2].parse::<f64>().unwrap_or(0.0);
                    (
                        Some(q),
                        toks[3].parse::<f64>().unwrap_or(0.0),
                        toks[4].parse::<f64>().unwrap_or(0.0),
                        toks[5].parse::<f64>().unwrap_or(0.0),
                    )
                } else {
                    (
                        None,
                        toks[2].parse::<f64>().unwrap_or(0.0),
                        toks[3].parse::<f64>().unwrap_or(0.0),
                        toks[4].parse::<f64>().unwrap_or(0.0),
                    )
                };
                raw_atoms.push(RawAtom {
                    id,
                    atype,
                    charge,
                    pos: [x - xlo, y - ylo, z - zlo],
                });
            }
            _ => {}
        }
    }

    if natoms > 0 && raw_atoms.len() != natoms {
        return Err(FastAtomsError::extxyz(format!(
            "lammps '{}': header declared {} atoms but parsed {}",
            origin,
            natoms,
            raw_atoms.len()
        )));
    }
    let _ = ntypes;
    raw_atoms.sort_by_key(|a| a.id);

    let mut numbers = Vec::with_capacity(raw_atoms.len());
    let mut positions = Vec::with_capacity(raw_atoms.len() * 3);
    let mut atom_masses = Vec::with_capacity(raw_atoms.len());
    let mut charges = Vec::with_capacity(raw_atoms.len());
    let mut any_charge = false;

    for a in raw_atoms {
        let m = masses.get(&a.atype).copied().unwrap_or(1.008);
        let z = if masses.contains_key(&a.atype) {
            nearest_atomic_number(m)
        } else {
            a.atype as i32
        };
        numbers.push(z);
        atom_masses.push(m);
        positions.extend_from_slice(&a.pos);
        if let Some(q) = a.charge {
            if q != 0.0 {
                any_charge = true;
            }
            charges.push(q);
        } else {
            charges.push(0.0);
        }
    }

    let matrix = Mat3::new(xhi - xlo, 0.0, 0.0, xy, yhi - ylo, 0.0, xz, yz, zhi - zlo);
    let mut cell = Cell::default();
    cell.set_matrix(matrix);
    cell.set_pbc([true, true, true]);

    let mut atoms = Atoms::new(numbers, positions, cell)?;
    if !masses.is_empty() {
        atoms.set_masses(&atom_masses)?;
    }
    if any_charge {
        atoms.set_charges(&charges)?;
    }
    Ok(atoms)
}

/// Read a LAMMPS data file from disk.
pub fn read_lammps_data(path: &str) -> Result<Atoms> {
    let text = read_text_file(std::path::Path::new(path))?;
    parse_lammps_data(&text, path)
}

/// Rotate a 3×3 row-vector cell matrix into LAMMPS lower-triangular form
/// `M_lt = M * Q` (`Q ∈ SO(3)`), returning `(M_lt, Q)`.
fn to_lammps_lower_triangular(m: &Mat3) -> (Mat3, Mat3) {
    let a = m.row(0);
    let b = m.row(1);
    let c = m.row(2);
    let ax = a.norm();
    if ax < 1e-12 {
        return (*m, Mat3::identity());
    }
    // Check if already lower-triangular with positive diagonal.
    if m[(0, 1)].abs() <= 1e-12
        && m[(0, 2)].abs() <= 1e-12
        && m[(1, 2)].abs() <= 1e-12
        && m[(0, 0)] > 0.0
        && m[(1, 1)] > 0.0
        && m[(2, 2)] > 0.0
    {
        return (*m, Mat3::identity());
    }
    let e1 = a / ax;
    let b_perp = b - e1 * b.dot(e1);
    let by = b_perp.norm();
    if by < 1e-12 {
        return (*m, Mat3::identity());
    }
    let e2 = b_perp / by;
    let mut e3 = e1.cross(e2);
    if c.dot(e3) < 0.0 {
        e3 = -e3;
    }
    // Columns of Q are e1, e2, e3 so row-vector v' = v * Q has components (v·e1, v·e2, v·e3).
    let q = Mat3::new(
        e1.x, e2.x, e3.x,
        e1.y, e2.y, e3.y,
        e1.z, e2.z, e3.z,
    );
    let mut lt = *m * q;
    // Clean numerical noise in strictly-zero upper triangle.
    lt[(0, 1)] = 0.0;
    lt[(0, 2)] = 0.0;
    lt[(1, 2)] = 0.0;
    (lt, q)
}

/// Serialize [`Atoms`] to a LAMMPS data file (`atomic` style, or `charge` if charges exist).
pub fn lammps_data_to_string(atoms: &Atoms) -> Result<String> {
    let mut species: Vec<i32> = Vec::new();
    for &z in atoms.numbers() {
        if !species.contains(&z) {
            species.push(z);
        }
    }
    let has_charges = atoms.has_charges();

    let (m, rot_q) = to_lammps_lower_triangular(atoms.cell().matrix());
    let mut out = String::from("# LAMMPS data file written by FastAtoms\n\n");
    out.push_str(&format!("{} atoms\n", atoms.size()));
    out.push_str(&format!("{} atom types\n\n", species.len()));
    out.push_str(&format!("0.0 {:18.12} xlo xhi\n", m[(0, 0)]));
    out.push_str(&format!("0.0 {:18.12} ylo yhi\n", m[(1, 1)]));
    out.push_str(&format!("0.0 {:18.12} zlo zhi\n", m[(2, 2)]));
    if m[(1, 0)].abs() > 1e-12 || m[(2, 0)].abs() > 1e-12 || m[(2, 1)].abs() > 1e-12 {
        out.push_str(&format!(
            "{:18.12} {:18.12} {:18.12} xy xz yz\n",
            m[(1, 0)],
            m[(2, 0)],
            m[(2, 1)]
        ));
    }

    out.push_str("\nMasses\n\n");
    for (idx, &z) in species.iter().enumerate() {
        let mass = atomic_mass(z).unwrap_or(0.0);
        out.push_str(&format!("{} {:.6}\n", idx + 1, mass));
    }

    out.push_str(if has_charges {
        "\nAtoms # charge\n\n"
    } else {
        "\nAtoms # atomic\n\n"
    });
    let charges = if has_charges {
        atoms.charges()
    } else {
        Vec::new()
    };
    for i in 0..atoms.size() {
        let z = atoms.number(i);
        let atype = species.iter().position(|&s| s == z).unwrap_or(0) + 1;
        let p = atoms.position(i) * rot_q;
        if has_charges {
            out.push_str(&format!(
                "{} {} {:12.6} {:18.12} {:18.12} {:18.12}\n",
                i + 1,
                atype,
                charges[i],
                p.x,
                p.y,
                p.z
            ));
        } else {
            out.push_str(&format!(
                "{} {} {:18.12} {:18.12} {:18.12}\n",
                i + 1,
                atype,
                p.x,
                p.y,
                p.z
            ));
        }
    }
    Ok(out)
}

/// Write [`Atoms`] to a LAMMPS data file on disk.
pub fn write_lammps_data(path: &str, atoms: &Atoms) -> Result<()> {
    let text = lammps_data_to_string(atoms)?;
    write_text_file(std::path::Path::new(path), &text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn lammps_data_round_trip_atomic_and_charge() {
        let mut atoms = Atoms::from_symbols(
            &["Na".into(), "Cl".into()],
            vec![0.0, 0.0, 0.0, 2.82, 2.82, 2.82],
            Cell::cubic(5.64),
        )
        .unwrap();
        atoms.set_charges(&[1.0, -1.0]).unwrap();

        let text = lammps_data_to_string(&atoms).unwrap();
        assert!(text.contains("2 atoms"));
        assert!(text.contains("2 atom types"));
        assert!(text.contains("Atoms # charge"));

        let back = parse_lammps_data(&text, "memory").unwrap();
        assert_eq!(back.size(), 2);
        assert_eq!(back.number(0), 11);
        assert_eq!(back.number(1), 17);
        assert_abs_diff_eq!(back.cell().lengths().x, 5.64, epsilon = 1e-10);
        assert_abs_diff_eq!(back.position(1).x, 2.82, epsilon = 1e-10);
        assert_abs_diff_eq!(back.charges()[0], 1.0, epsilon = 1e-6);
        assert_abs_diff_eq!(back.charges()[1], -1.0, epsilon = 1e-6);
    }

    #[test]
    fn lammps_rotates_upper_triangular_cell_preserving_volume_and_distances() {
        let a = 5.43;
        let half = 0.5 * a;
        // Primitive FCC cell has non-zero upper-triangular components (0, half, half).
        let cell = Cell::new(
            Mat3::new(0.0, half, half, half, 0.0, half, half, half, 0.0),
            [true, true, true],
        );
        let atoms = Atoms::from_symbols(
            &["Si".into(), "Si".into()],
            vec![0.0, 0.0, 0.0, 0.25 * a, 0.25 * a, 0.25 * a],
            cell,
        )
        .unwrap();

        let text = lammps_data_to_string(&atoms).unwrap();
        let back = parse_lammps_data(&text, "memory").unwrap();
        assert_abs_diff_eq!(back.volume(), atoms.volume(), epsilon = 1e-8);
        assert_abs_diff_eq!(
            back.distance(0, 1, true).unwrap(),
            atoms.distance(0, 1, true).unwrap(),
            epsilon = 1e-8
        );
    }
}
