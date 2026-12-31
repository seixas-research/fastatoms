//! Reader and writer for XCrySDen Structure Format (`.xsf`) crystal files.
//!
//! Supports `CRYSTAL`, `PRIMVEC`, and `PRIMCOORD` blocks (Ångström).

use crate::core::atoms::Atoms;
use crate::core::cell::Cell;
use crate::core::elements::{number_from_symbol, symbol_from_number};
use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};
use crate::util::text::{read_text_file, scan_numbers, write_text_file};

/// Parse a crystal structure from XCrySDen `.xsf` text.
pub fn parse_xsf(text: &str, origin: &str) -> Result<Atoms> {
    let lines: Vec<&str> = text.lines().collect();
    let mut cell = Cell::default();
    let mut has_primvec = false;
    let mut numbers = Vec::new();
    let mut positions = Vec::new();

    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed == "PRIMVEC" || trimmed == "CONVVEC" {
            if i + 3 >= lines.len() {
                return Err(FastAtomsError::extxyz(format!(
                    "xsf '{}': truncated {} block",
                    origin, trimmed
                )));
            }
            // Do not let CONVVEC overwrite an already-parsed PRIMVEC block.
            if trimmed == "CONVVEC" && has_primvec {
                i += 4;
                continue;
            }
            let mut m = Mat3::default();
            for row in 0..3 {
                let vals = scan_numbers(lines[i + 1 + row]);
                if vals.len() < 3 {
                    return Err(FastAtomsError::extxyz(format!(
                        "xsf '{}': invalid lattice row in {}",
                        origin, trimmed
                    )));
                }
                m[(row, 0)] = vals[0];
                m[(row, 1)] = vals[1];
                m[(row, 2)] = vals[2];
            }
            cell.set_matrix(m);
            cell.set_pbc([true, true, true]);
            if trimmed == "PRIMVEC" {
                has_primvec = true;
            }
            i += 4;
            continue;
        } else if trimmed == "ATOMS" {
            i += 1;
            numbers.clear();
            positions.clear();
            while i < lines.len() {
                let line = lines[i].trim();
                if line.is_empty() || line.starts_with('#') {
                    i += 1;
                    continue;
                }
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.len() < 4 {
                    break;
                }
                let z = if let Ok(num) = toks[0].parse::<i32>() {
                    num
                } else if let Ok(num) = number_from_symbol(toks[0]) {
                    num
                } else {
                    break;
                };
                let (Ok(x), Ok(y), Ok(z_coord)) = (
                    toks[1].parse::<f64>(),
                    toks[2].parse::<f64>(),
                    toks[3].parse::<f64>(),
                ) else {
                    break;
                };
                numbers.push(z);
                positions.extend_from_slice(&[x, y, z_coord]);
                i += 1;
            }
            continue;
        } else if trimmed == "PRIMCOORD" || trimmed == "CONVCOORD" {
            if i + 1 >= lines.len() {
                return Err(FastAtomsError::extxyz(format!(
                    "xsf '{}': truncated {} block",
                    origin, trimmed
                )));
            }
            let header = scan_numbers(lines[i + 1]);
            if header.is_empty() {
                return Err(FastAtomsError::extxyz(format!(
                    "xsf '{}': missing atom count in {}",
                    origin, trimmed
                )));
            }
            let natoms = header[0] as usize;
            numbers.clear();
            positions.clear();
            for k in 0..natoms {
                let line = lines.get(i + 2 + k).ok_or_else(|| {
                    FastAtomsError::extxyz(format!(
                        "xsf '{}': unexpected EOF reading atom {}",
                        origin, k
                    ))
                })?;
                let toks: Vec<&str> = line.split_whitespace().collect();
                if toks.len() < 4 {
                    return Err(FastAtomsError::extxyz(format!(
                        "xsf '{}': invalid atom line '{}'",
                        origin, line
                    )));
                }
                let z = if let Ok(num) = toks[0].parse::<i32>() {
                    num
                } else {
                    number_from_symbol(toks[0])?
                };
                let x: f64 = toks[1].parse().map_err(|_| {
                    FastAtomsError::extxyz(format!("xsf '{}': invalid x coordinate", origin))
                })?;
                let y: f64 = toks[2].parse().map_err(|_| {
                    FastAtomsError::extxyz(format!("xsf '{}': invalid y coordinate", origin))
                })?;
                let z_coord: f64 = toks[3].parse().map_err(|_| {
                    FastAtomsError::extxyz(format!("xsf '{}': invalid z coordinate", origin))
                })?;
                numbers.push(z);
                positions.extend_from_slice(&[x, y, z_coord]);
            }
            i += 2 + natoms;
            continue;
        }
        i += 1;
    }

    if numbers.is_empty() {
        return Err(FastAtomsError::extxyz(format!(
            "xsf '{}': no atoms found in PRIMCOORD/CONVCOORD",
            origin
        )));
    }
    Atoms::new(numbers, positions, cell)
}

/// Read an `.xsf` file from disk.
pub fn read_xsf(path: &str) -> Result<Atoms> {
    parse_xsf(&read_text_file(std::path::Path::new(path))?, path)
}

/// Serialize [`Atoms`] to XCrySDen `.xsf` format.
pub fn xsf_to_string(atoms: &Atoms) -> Result<String> {
    let mut out = String::new();
    if atoms.cell().any_pbc() && atoms.cell().is_invertible() {
        out.push_str("CRYSTAL\nPRIMVEC\n");
        let m = atoms.cell().matrix();
        for row in 0..3 {
            let v = m.row(row);
            out.push_str(&format!("  {:18.10} {:18.10} {:18.10}\n", v.x, v.y, v.z));
        }
        out.push_str("PRIMCOORD\n");
        out.push_str(&format!("{} 1\n", atoms.size()));
    } else {
        out.push_str("ATOMS\n");
    }
    for i in 0..atoms.size() {
        let sym = symbol_from_number(atoms.number(i)).unwrap_or("X");
        let p = atoms.position(i);
        out.push_str(&format!(
            "  {:<3} {:18.10} {:18.10} {:18.10}\n",
            sym, p.x, p.y, p.z
        ));
    }
    Ok(out)
}

/// Write [`Atoms`] to an `.xsf` file on disk.
pub fn write_xsf(path: &str, atoms: &Atoms) -> Result<()> {
    write_text_file(std::path::Path::new(path), &xsf_to_string(atoms)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn xsf_round_trip_preserves_cell_species_and_positions() {
        let atoms = Atoms::from_symbols(
            &["Si".into(), "Si".into()],
            vec![0.0, 0.0, 0.0, 1.3575, 1.3575, 1.3575],
            Cell::cubic(5.43),
        )
        .unwrap();

        let text = xsf_to_string(&atoms).unwrap();
        assert!(text.contains("CRYSTAL"));
        assert!(text.contains("PRIMVEC"));
        assert!(text.contains("PRIMCOORD"));
        let back = parse_xsf(&text, "memory").unwrap();
        assert_eq!(back.size(), 2);
        assert_eq!(back.formula(), "Si2");
        assert_abs_diff_eq!(back.cell().lengths().x, 5.43, epsilon = 1e-9);
        assert_abs_diff_eq!(back.position(1).y, 1.3575, epsilon = 1e-9);
    }

    #[test]
    fn xsf_preserves_primvec_over_convvec_and_handles_nonperiodic_molecules() {
        let xsf = concat!(
            "CRYSTAL\n",
            "PRIMVEC\n",
            "  2.715 2.715 0.0\n",
            "  0.0   2.715 2.715\n",
            "  2.715 0.0   2.715\n",
            "CONVVEC\n",
            "  5.43  0.0   0.0\n",
            "  0.0   5.43  0.0\n",
            "  0.0   0.0   5.43\n",
            "PRIMCOORD\n",
            "1 1\n",
            "Si 0.0 0.0 0.0\n"
        );
        let crystal = parse_xsf(xsf, "memory").unwrap();
        assert_abs_diff_eq!(crystal.volume(), 5.43f64.powi(3) / 4.0, epsilon = 1e-5);

        let mol = Atoms::from_symbols(
            &["O".into(), "H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0],
            Cell::default(),
        )
        .unwrap();
        let text = xsf_to_string(&mol).unwrap();
        assert!(text.starts_with("ATOMS\n"));
        assert!(!text.contains("PRIMCOORD"));
        let mol_back = parse_xsf(&text, "memory").unwrap();
        assert_eq!(mol_back.size(), 3);
        assert_eq!(mol_back.formula(), "H2O");
    }
}
