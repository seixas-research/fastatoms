//! Reader and writer for Protein Data Bank (`.pdb`) files.
//!
//! Supports `CRYST1` unit cells, `ATOM`/`HETATM` records with standard
//! fixed-width columns, and element inference from columns 77–78 (with fallback
//! to the atom name in columns 13–16).

use crate::core::atoms::Atoms;
use crate::core::cell::Cell;
use crate::core::elements::{number_from_symbol, symbol_from_number};
use crate::error::{FastAtomsError, Result};
use crate::util::text::{read_text_file, write_text_file};

fn infer_element(line: &str) -> Result<i32> {
    if line.len() >= 78 {
        let elem = line[76..78].trim();
        if !elem.is_empty() {
            if let Ok(z) = number_from_symbol(elem) {
                return Ok(z);
            }
        }
    }
    if line.len() >= 16 {
        let raw_field = &line[12..16];
        let trimmed = raw_field.trim();
        let is_atom_record = line.starts_with("ATOM  ");
        let letters: String = trimmed.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        if !letters.is_empty() {
            // In standard PDB ATOM records, 1-letter elements (C, N, O, S, P, H) are
            // right-justified in cols 13-14 (leading space in col 13, e.g. " CA " = alpha-carbon),
            // whereas 2-letter elements (Ca, Fe, Mg, Zn) start in col 13 ("CA  ", "FE  ").
            let leading_space = raw_field.starts_with(' ');
            let try_one_first = leading_space
                || (is_atom_record
                    && matches!(
                        letters.as_bytes()[0].to_ascii_uppercase(),
                        b'C' | b'H' | b'N' | b'O' | b'P' | b'S'
                    ));
            if try_one_first {
                if let Ok(z) = number_from_symbol(&letters[..1]) {
                    return Ok(z);
                }
                if letters.len() >= 2 {
                    if let Ok(z) = number_from_symbol(&letters[..2]) {
                        return Ok(z);
                    }
                }
            } else {
                if letters.len() >= 2 {
                    if let Ok(z) = number_from_symbol(&letters[..2]) {
                        return Ok(z);
                    }
                }
                if let Ok(z) = number_from_symbol(&letters[..1]) {
                    return Ok(z);
                }
            }
        }
    }
    Err(FastAtomsError::extxyz(format!(
        "pdb: cannot determine element from record '{}'",
        line.trim()
    )))
}

/// Parse a PDB file from text into [`Atoms`].
pub fn parse_pdb(text: &str, origin: &str) -> Result<Atoms> {
    let mut cell = Cell::default();
    let mut numbers = Vec::new();
    let mut positions = Vec::new();

    for raw in text.lines() {
        if raw.starts_with("CRYST1") && raw.len() >= 54 {
            let a = raw[6..15].trim().parse::<f64>().unwrap_or(0.0);
            let b = raw[15..24].trim().parse::<f64>().unwrap_or(0.0);
            let c = raw[24..33].trim().parse::<f64>().unwrap_or(0.0);
            let alpha = raw[33..40].trim().parse::<f64>().unwrap_or(90.0);
            let beta = raw[40..47].trim().parse::<f64>().unwrap_or(90.0);
            let gamma = raw[47..54].trim().parse::<f64>().unwrap_or(90.0);
            if a > 0.0 && b > 0.0 && c > 0.0 {
                cell = Cell::from_parameters(a, b, c, alpha, beta, gamma, [true, true, true])?;
            }
        } else if raw.starts_with("ATOM  ") || raw.starts_with("HETATM") {
            if raw.len() < 54 {
                return Err(FastAtomsError::extxyz(format!(
                    "pdb '{}': ATOM/HETATM line too short",
                    origin
                )));
            }
            let x: f64 = raw[30..38].trim().parse().map_err(|_| {
                FastAtomsError::extxyz(format!("pdb '{}': invalid x coordinate", origin))
            })?;
            let y: f64 = raw[38..46].trim().parse().map_err(|_| {
                FastAtomsError::extxyz(format!("pdb '{}': invalid y coordinate", origin))
            })?;
            let z_coord: f64 = raw[46..54].trim().parse().map_err(|_| {
                FastAtomsError::extxyz(format!("pdb '{}': invalid z coordinate", origin))
            })?;
            let z_num = infer_element(raw)?;
            numbers.push(z_num);
            positions.extend_from_slice(&[x, y, z_coord]);
        }
    }

    Atoms::new(numbers, positions, cell)
}

/// Read a PDB file from disk.
pub fn read_pdb(path: &str) -> Result<Atoms> {
    parse_pdb(&read_text_file(std::path::Path::new(path))?, path)
}

/// Serialize [`Atoms`] to PDB format.
pub fn pdb_to_string(atoms: &Atoms) -> Result<String> {
    let mut out = String::from("HEADER    Written by FastAtoms\n");
    if atoms.cell().is_invertible() {
        let l = atoms.cell().lengths();
        let a = atoms.cell().angles();
        out.push_str(&format!(
            "CRYST1{:9.3}{:9.3}{:9.3}{:7.2}{:7.2}{:7.2} P 1           1\n",
            l.x, l.y, l.z, a.x, a.y, a.z
        ));
    }
    for i in 0..atoms.size() {
        let sym = symbol_from_number(atoms.number(i)).unwrap_or("X");
        let p = atoms.position(i);
        let serial = (i + 1) % 100_000;
        out.push_str(&format!(
            "ATOM  {:5} {:>2}   MOL A   1    {:8.3}{:8.3}{:8.3}  1.00  0.00          {:>2}\n",
            serial, sym, p.x, p.y, p.z, sym
        ));
    }
    out.push_str("END\n");
    Ok(out)
}

/// Write [`Atoms`] to a PDB file on disk.
pub fn write_pdb(path: &str, atoms: &Atoms) -> Result<()> {
    write_text_file(std::path::Path::new(path), &pdb_to_string(atoms)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn pdb_round_trip_preserves_cell_species_and_positions() {
        let atoms = Atoms::from_symbols(
            &["O".into(), "H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0],
            Cell::cubic(10.0),
        )
        .unwrap();

        let text = pdb_to_string(&atoms).unwrap();
        assert!(text.contains("CRYST1"));
        let back = parse_pdb(&text, "memory").unwrap();
        assert_eq!(back.size(), 3);
        assert_eq!(back.formula(), "H2O");
        assert_abs_diff_eq!(back.cell().lengths().x, 10.0, epsilon = 1e-3);
        assert_abs_diff_eq!(back.position(1).x, 0.96, epsilon = 1e-3);
        assert_abs_diff_eq!(back.position(2).y, 0.93, epsilon = 1e-3);
    }

    #[test]
    fn pdb_distinguishes_alpha_carbon_ca_from_calcium_ion() {
        let pdb = concat!(
            "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00\n",
            "HETATM    2 CA    CA A   2       4.000   5.000   6.000  1.00  0.00\n",
            "END\n"
        );
        let atoms = parse_pdb(pdb, "memory").unwrap();
        assert_eq!(atoms.size(), 2);
        assert_eq!(atoms.number(0), 6, "protein alpha-carbon ' CA ' must be Carbon (Z=6)");
        assert_eq!(atoms.number(1), 20, "HETATM 'CA  ' ion must be Calcium (Z=20)");
    }
}
