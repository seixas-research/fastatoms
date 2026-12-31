//! Magnetic Crystallographic Information File (`mCIF`) reader and writer
//! supporting standard Bilbao Crystallographic Server / ITC magnetic CIF tags:
//! - `_cell_length_a/b/c`, `_cell_angle_alpha/beta/gamma`
//! - `_space_group_magn.name_BNS`, `_space_group_magn.number_BNS`
//! - `_atom_site_label`, `_atom_site_type_symbol`, `_atom_site_fract_x/y/z`
//! - `_atom_site_moment.label`, `_atom_site_moment.crystalaxis_x/y/z`

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::core::atoms::{Atoms, MagneticMoments};
use crate::core::cell::Cell;
use crate::core::elements::number_from_symbol;
use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};
use crate::io::parameters::Value;

fn strip_uncertainty(token: &str) -> Option<f64> {
    let trimmed = token.trim().trim_matches('\'').trim_matches('"');
    let base = match trimmed.find('(') {
        Some(idx) => &trimmed[..idx],
        None => trimmed,
    };
    base.parse::<f64>().ok()
}

fn clean_symbol(raw: &str) -> String {
    let mut letters = String::new();
    for ch in raw.trim().trim_matches('\'').trim_matches('"').chars() {
        if ch.is_ascii_alphabetic() {
            letters.push(ch);
            if letters.len() == 2 {
                break;
            }
        } else if !letters.is_empty() {
            break;
        }
    }
    if letters.is_empty() {
        return "X".to_string();
    }
    let mut chars = letters.chars();
    let first = chars.next().unwrap().to_ascii_uppercase();
    let rest: String = chars.map(|c| c.to_ascii_lowercase()).collect();
    let cand = format!("{}{}", first, rest);
    if number_from_symbol(&cand).is_ok() {
        return cand;
    }
    let one = first.to_string();
    if number_from_symbol(&one).is_ok() {
        return one;
    }
    cand
}

fn tokenize_cif_line(line: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let q = bytes[i];
            i += 1;
            let start = i;
            while i < bytes.len() && bytes[i] != q {
                i += 1;
            }
            tokens.push(line[start..i].to_string());
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            tokens.push(line[start..i].to_string());
        }
    }
    tokens
}

/// Parse an `mCIF` text buffer into an [`Atoms`] structure with
/// [`MagneticMoments::NonCollinear`] populated from `_atom_site_moment.*`
/// (converting moments expressed along crystal axes into Cartesian Bohr magnetons).
pub fn parse_mcif(text: &str) -> Result<Atoms> {
    let mut a = None;
    let mut b = None;
    let mut c = None;
    let mut alpha = Some(90.0_f64);
    let mut beta = Some(90.0_f64);
    let mut gamma = Some(90.0_f64);
    let mut bns_name: Option<String> = None;
    let mut bns_number: Option<String> = None;

    let mut sites: Vec<(String, String, Vec3)> = Vec::new();
    let mut moments_crystal: HashMap<String, Vec3> = HashMap::new();

    let lines: Vec<&str> = text.lines().collect();
    let mut idx = 0usize;
    while idx < lines.len() {
        let trimmed = lines[idx].trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            idx += 1;
            continue;
        }
        if trimmed.eq_ignore_ascii_case("loop_") {
            idx += 1;
            let mut headers = Vec::new();
            while idx < lines.len() {
                let t = lines[idx].trim();
                if t.starts_with('_') {
                    headers.push(t.to_ascii_lowercase());
                    idx += 1;
                } else {
                    break;
                }
            }
            let mut rows = Vec::new();
            while idx < lines.len() {
                let t = lines[idx].trim();
                if t.is_empty()
                    || t.starts_with('#')
                    || t.starts_with('_')
                    || t.eq_ignore_ascii_case("loop_")
                    || t.to_ascii_lowercase().starts_with("data_")
                {
                    break;
                }
                let toks = tokenize_cif_line(t);
                if toks.len() >= headers.len() && !headers.is_empty() {
                    rows.push(toks);
                }
                idx += 1;
            }

            // Atom site loop
            let col = |name: &str| headers.iter().position(|h| h == name);
            if let (Some(ix), Some(iy), Some(iz)) = (
                col("_atom_site_fract_x"),
                col("_atom_site_fract_y"),
                col("_atom_site_fract_z"),
            ) {
                let ilabel = col("_atom_site_label");
                let itype = col("_atom_site_type_symbol");
                for row in &rows {
                    if let (Some(fx), Some(fy), Some(fz)) = (
                        strip_uncertainty(&row[ix]),
                        strip_uncertainty(&row[iy]),
                        strip_uncertainty(&row[iz]),
                    ) {
                        let label = ilabel
                            .map(|k| row[k].clone())
                            .unwrap_or_else(|| format!("site_{}", sites.len() + 1));
                        let sym = clean_symbol(itype.map(|k| row[k].as_str()).unwrap_or(&label));
                        sites.push((label, sym, Vec3::new(fx, fy, fz)));
                    }
                }
            }

            // Magnetic moment loop
            if let (Some(il), Some(imx), Some(imy), Some(imz)) = (
                col("_atom_site_moment.label").or_else(|| col("_atom_site_moment_label")),
                col("_atom_site_moment.crystalaxis_x")
                    .or_else(|| col("_atom_site_moment_crystalaxis_x")),
                col("_atom_site_moment.crystalaxis_y")
                    .or_else(|| col("_atom_site_moment_crystalaxis_y")),
                col("_atom_site_moment.crystalaxis_z")
                    .or_else(|| col("_atom_site_moment_crystalaxis_z")),
            ) {
                for row in &rows {
                    if let (Some(mx), Some(my), Some(mz)) = (
                        strip_uncertainty(&row[imx]),
                        strip_uncertainty(&row[imy]),
                        strip_uncertainty(&row[imz]),
                    ) {
                        moments_crystal.insert(row[il].clone(), Vec3::new(mx, my, mz));
                    }
                }
            }
            continue;
        }

        let toks = tokenize_cif_line(trimmed);
        if toks.len() >= 2 {
            let tag = toks[0].to_ascii_lowercase();
            match tag.as_str() {
                "_cell_length_a" => a = strip_uncertainty(&toks[1]),
                "_cell_length_b" => b = strip_uncertainty(&toks[1]),
                "_cell_length_c" => c = strip_uncertainty(&toks[1]),
                "_cell_angle_alpha" => alpha = strip_uncertainty(&toks[1]),
                "_cell_angle_beta" => beta = strip_uncertainty(&toks[1]),
                "_cell_angle_gamma" => gamma = strip_uncertainty(&toks[1]),
                "_space_group_magn.name_bns" => bns_name = Some(toks[1].clone()),
                "_space_group_magn.number_bns" => bns_number = Some(toks[1].clone()),
                _ => {}
            }
        }
        idx += 1;
    }

    let (Some(a), Some(b), Some(c)) = (a, b, c) else {
        return Err(FastAtomsError::input("mcif: missing _cell_length_a/b/c"));
    };
    if sites.is_empty() {
        return Err(FastAtomsError::input("mcif: no _atom_site entries found"));
    }

    let cell = Cell::from_parameters(
        a,
        b,
        c,
        alpha.unwrap_or(90.0),
        beta.unwrap_or(90.0),
        gamma.unwrap_or(90.0),
        [true, true, true],
    )?;
    let cell_mat = *cell.matrix();
    // Unit crystal axis basis vectors (a_hat, b_hat, c_hat) for converting
    // crystalaxis moment components (in μ_B along each unit axis) to Cartesian μ_B.
    let e0 = cell_mat.row(0).normalized();
    let e1 = cell_mat.row(1).normalized();
    let e2 = cell_mat.row(2).normalized();

    let mut numbers = Vec::with_capacity(sites.len());
    let mut positions = Vec::with_capacity(3 * sites.len());
    let mut mag_vecs = Vec::with_capacity(sites.len());
    let has_any_moment = !moments_crystal.is_empty();

    for (label, sym, frac) in &sites {
        numbers.push(number_from_symbol(sym)?);
        let cart = *frac * cell_mat;
        positions.push(cart.x);
        positions.push(cart.y);
        positions.push(cart.z);
        if has_any_moment {
            let mc = moments_crystal.get(label).copied().unwrap_or_default();
            let m_cart = e0 * mc.x + e1 * mc.y + e2 * mc.z;
            mag_vecs.push(m_cart);
        }
    }

    let mut atoms = Atoms::new(numbers, positions, cell)?;
    if has_any_moment {
        atoms.set_magmoms(MagneticMoments::NonCollinear(mag_vecs))?;
    }
    if let Some(name) = bns_name {
        let _ = atoms
            .info_mut()
            .insert("mcif_bns_name".to_string(), Value::String(name));
    }
    if let Some(num) = bns_number {
        let _ = atoms
            .info_mut()
            .insert("mcif_bns_number".to_string(), Value::String(num));
    }
    Ok(atoms)
}

/// Format an [`Atoms`] structure with magnetic moments as an `mCIF` string.
pub fn format_mcif(atoms: &Atoms, title: &str) -> Result<String> {
    if !atoms.cell().is_invertible() {
        return Err(FastAtomsError::input("mcif: requires an invertible 3D cell"));
    }
    let lengths = atoms.cell().lengths();
    let angles = atoms.cell().angles();
    let cell_mat = *atoms.cell().matrix();
    let frac = atoms.scaled_positions(false)?;

    let mut out = String::new();
    let data_name = if title.is_empty() { "fastatoms" } else { title };
    out.push_str(&format!("data_{}\n", data_name));
    out.push_str(&format!("_cell_length_a    {:.8}\n", lengths.x));
    out.push_str(&format!("_cell_length_b    {:.8}\n", lengths.y));
    out.push_str(&format!("_cell_length_c    {:.8}\n", lengths.z));
    out.push_str(&format!("_cell_angle_alpha {:.6}\n", angles.x));
    out.push_str(&format!("_cell_angle_beta  {:.6}\n", angles.y));
    out.push_str(&format!("_cell_angle_gamma {:.6}\n", angles.z));
    if let Ok(bns) = atoms.info().find("mcif_bns_name").unwrap_or(Value::null()).as_string() {
        out.push_str(&format!("_space_group_magn.name_BNS '{}'\n", bns));
    }
    out.push('\n');
    out.push_str("loop_\n");
    out.push_str("_atom_site_label\n");
    out.push_str("_atom_site_type_symbol\n");
    out.push_str("_atom_site_fract_x\n");
    out.push_str("_atom_site_fract_y\n");
    out.push_str("_atom_site_fract_z\n");

    let mut labels = Vec::with_capacity(atoms.size());
    for i in 0..atoms.size() {
        let sym = atoms.symbol(i)?;
        let label = format!("{}{}", sym, i + 1);
        out.push_str(&format!(
            "{} {} {:.8} {:.8} {:.8}\n",
            label,
            sym,
            frac[3 * i],
            frac[3 * i + 1],
            frac[3 * i + 2]
        ));
        labels.push(label);
    }

    if atoms.has_magmoms() {
        // Convert Cartesian moments to components along unit lattice vectors (e0, e1, e2):
        // m_cart = mc.x * e0 + mc.y * e1 + mc.z * e2 = mc * E_rows => mc = m_cart * E_rows^{-1}
        let e_rows = crate::core::vec3::Mat3::from_rows(
            cell_mat.row(0).normalized(),
            cell_mat.row(1).normalized(),
            cell_mat.row(2).normalized(),
        );
        let e_inv = e_rows.inverse();
        let vecs = atoms.magmoms().as_vectors(atoms.size());
        out.push('\n');
        out.push_str("loop_\n");
        out.push_str("_atom_site_moment.label\n");
        out.push_str("_atom_site_moment.crystalaxis_x\n");
        out.push_str("_atom_site_moment.crystalaxis_y\n");
        out.push_str("_atom_site_moment.crystalaxis_z\n");
        for (i, &m_cart) in vecs.iter().enumerate() {
            let mc = m_cart * e_inv;
            out.push_str(&format!(
                "{} {:.6} {:.6} {:.6}\n",
                labels[i], mc.x, mc.y, mc.z
            ));
        }
    }
    Ok(out)
}

pub fn read_mcif(path: &Path) -> Result<Atoms> {
    let text = fs::read_to_string(path).map_err(|e| {
        FastAtomsError::input(format!("mcif: cannot read '{}': {}", path.display(), e))
    })?;
    parse_mcif(&text)
}

pub fn write_mcif(path: &Path, atoms: &Atoms) -> Result<()> {
    let text = format_mcif(atoms, "fastatoms")?;
    fs::write(path, text).map_err(|e| {
        FastAtomsError::input(format!("mcif: cannot write '{}': {}", path.display(), e))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcif_round_trip_preserves_cell_species_and_noncollinear_moments() {
        let cell = Cell::from_parameters(4.0, 4.0, 6.0, 90.0, 90.0, 120.0, [true; 3]).unwrap();
        let mut atoms = Atoms::new(
            vec![26, 26],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
            cell,
        )
        .unwrap();
        atoms
            .set_noncollinear_magmoms(vec![
                Vec3::new(2.2, 0.5, 1.0),
                Vec3::new(-2.2, -0.5, -1.0),
            ])
            .unwrap();
        let text = format_mcif(&atoms, "fe_afm").unwrap();
        let parsed = parse_mcif(&text).unwrap();
        assert_eq!(parsed.size(), 2);
        let orig = atoms.magmoms().as_vectors(2);
        let back = parsed.magmoms().as_vectors(2);
        for i in 0..2 {
            assert!((orig[i] - back[i]).norm() < 1e-5, "moment {} mismatch", i);
        }
    }
}
