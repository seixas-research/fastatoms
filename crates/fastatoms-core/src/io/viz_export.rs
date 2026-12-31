//! Scientific 3D visualization file exporters in pure Rust (zero GUI dependencies):
//! - **VTK XML `.vtu`** (ParaView-ready 3D unstructured point clouds with atomic
//!   numbers, magnetic moments `magmoms`, forces, and vibrational mode vectors).
//! - **Gaussian `.cube`** (volumetric 3D scalar fields: charge density, spin
//!   density, local electrostatic potential).
//! - **XCrySDen `.bxsf`** (3D Band-XSF Fermi surface grids from `BandStructure`).

use std::fs;
use std::path::Path;

use crate::core::atoms::Atoms;
use crate::core::cell::Cell;
use crate::core::vec3::Vec3;
use crate::electronic::BandStructure;
use crate::error::{FastAtomsError, Result};

const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;

/// Format an [`Atoms`] structure (plus optional per-atom 3D vector fields such as
/// vibrational `mode_vec`, `forces`, or `magmoms`) as a ParaView-ready VTK XML
/// UnstructuredGrid (`.vtu`).
pub fn format_structure_vtu(
    atoms: &Atoms,
    extra_vectors: &[(&str, &[Vec3])],
) -> Result<String> {
    let n = atoms.size();
    for &(name, vecs) in extra_vectors {
        if vecs.len() != n {
            return Err(FastAtomsError::input(format!(
                "vtu: vector field '{}' length {} does not match atom count {}",
                name,
                vecs.len(),
                n
            )));
        }
    }

    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\"?>\n");
    out.push_str("<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    out.push_str("  <UnstructuredGrid>\n");
    out.push_str(&format!(
        "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">\n",
        n, n
    ));

    // PointData: atomic_number + optional magmoms + custom 3D vector fields
    out.push_str("      <PointData Scalars=\"atomic_number\">\n");
    out.push_str("        <DataArray type=\"Int32\" Name=\"atomic_number\" format=\"ascii\">\n          ");
    for i in 0..n {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&atoms.number(i).to_string());
    }
    out.push_str("\n        </DataArray>\n");

    if atoms.has_magmoms() {
        let mvecs = atoms.magmoms().as_vectors(n);
        out.push_str("        <DataArray type=\"Float64\" Name=\"magmoms\" NumberOfComponents=\"3\" format=\"ascii\">\n");
        for m in mvecs {
            out.push_str(&format!("          {:.6} {:.6} {:.6}\n", m.x, m.y, m.z));
        }
        out.push_str("        </DataArray>\n");
    }

    for &(name, vecs) in extra_vectors {
        out.push_str(&format!(
            "        <DataArray type=\"Float64\" Name=\"{}\" NumberOfComponents=\"3\" format=\"ascii\">\n",
            name
        ));
        for v in vecs {
            out.push_str(&format!("          {:.6} {:.6} {:.6}\n", v.x, v.y, v.z));
        }
        out.push_str("        </DataArray>\n");
    }
    out.push_str("      </PointData>\n");

    // Points (Cartesian Å)
    out.push_str("      <Points>\n");
    out.push_str("        <DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n");
    for i in 0..n {
        let p = atoms.position(i);
        out.push_str(&format!("          {:.8} {:.8} {:.8}\n", p.x, p.y, p.z));
    }
    out.push_str("        </DataArray>\n");
    out.push_str("      </Points>\n");

    // Vertex cells (VTK_VERTEX = 1)
    out.push_str("      <Cells>\n");
    out.push_str("        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n          ");
    for i in 0..n {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&i.to_string());
    }
    out.push_str("\n        </DataArray>\n");
    out.push_str("        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n          ");
    for i in 1..=n {
        if i > 1 {
            out.push(' ');
        }
        out.push_str(&i.to_string());
    }
    out.push_str("\n        </DataArray>\n");
    out.push_str("        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n          ");
    for i in 0..n {
        if i > 0 {
            out.push(' ');
        }
        out.push('1');
    }
    out.push_str("\n        </DataArray>\n");
    out.push_str("      </Cells>\n");

    out.push_str("    </Piece>\n");
    out.push_str("  </UnstructuredGrid>\n");
    out.push_str("</VTKFile>\n");
    Ok(out)
}

pub fn write_structure_vtu(
    path: &Path,
    atoms: &Atoms,
    extra_vectors: &[(&str, &[Vec3])],
) -> Result<()> {
    let text = format_structure_vtu(atoms, extra_vectors)?;
    fs::write(path, text).map_err(|e| {
        FastAtomsError::input(format!("vtu: cannot write '{}': {}", path.display(), e))
    })
}

/// Format a 3D volumetric scalar field (`grid_shape = [nx, ny, nz]`, C-order
/// flat slice `values` of length `nx * ny * nz`) in **Gaussian `.cube`** format
/// (positions & voxel vectors converted to Bohr per Gaussian specification).
pub fn format_cube(
    atoms: &Atoms,
    values: &[f64],
    grid_shape: [usize; 3],
    origin_a: Vec3,
    comment: &str,
) -> Result<String> {
    let [nx, ny, nz] = grid_shape;
    if nx == 0 || ny == 0 || nz == 0 || values.len() != nx * ny * nz {
        return Err(FastAtomsError::input(format!(
            "cube: values length {} does not match grid {}x{}x{}",
            values.len(),
            nx,
            ny,
            nz
        )));
    }
    if !atoms.cell().is_invertible() {
        return Err(FastAtomsError::input(
            "cube: requires an invertible 3D cell to define voxel vectors",
        ));
    }
    let m = *atoms.cell().matrix();
    let orig_bohr = origin_a * ANGSTROM_TO_BOHR;
    let dx = (m.row(0) / (nx as f64)) * ANGSTROM_TO_BOHR;
    let dy = (m.row(1) / (ny as f64)) * ANGSTROM_TO_BOHR;
    let dz = (m.row(2) / (nz as f64)) * ANGSTROM_TO_BOHR;

    let mut out = String::new();
    out.push_str(&format!("{}\n", if comment.is_empty() { "FastAtoms volumetric grid" } else { comment }));
    out.push_str("Generated by FastAtoms (units: Bohr)\n");
    out.push_str(&format!(
        "{:5} {:12.6} {:12.6} {:12.6}\n",
        atoms.size(),
        orig_bohr.x,
        orig_bohr.y,
        orig_bohr.z
    ));
    out.push_str(&format!("{:5} {:12.6} {:12.6} {:12.6}\n", nx, dx.x, dx.y, dx.z));
    out.push_str(&format!("{:5} {:12.6} {:12.6} {:12.6}\n", ny, dy.x, dy.y, dy.z));
    out.push_str(&format!("{:5} {:12.6} {:12.6} {:12.6}\n", nz, dz.x, dz.y, dz.z));

    for i in 0..atoms.size() {
        let z = atoms.number(i);
        let p = atoms.position(i) * ANGSTROM_TO_BOHR;
        out.push_str(&format!(
            "{:5} {:12.6} {:12.6} {:12.6} {:12.6}\n",
            z, z as f64, p.x, p.y, p.z
        ));
    }

    for ix in 0..nx {
        for iy in 0..ny {
            for iz in 0..nz {
                let v = values[(ix * ny + iy) * nz + iz];
                out.push_str(&format!(" {:13.5E}", v));
                if iz % 6 == 5 || iz + 1 == nz {
                    out.push('\n');
                }
            }
        }
    }
    Ok(out)
}

pub fn write_cube(
    path: &Path,
    atoms: &Atoms,
    values: &[f64],
    grid_shape: [usize; 3],
    origin_a: Vec3,
    comment: &str,
) -> Result<()> {
    let text = format_cube(atoms, values, grid_shape, origin_a, comment)?;
    fs::write(path, text).map_err(|e| {
        FastAtomsError::input(format!("cube: cannot write '{}': {}", path.display(), e))
    })
}

/// Format an electronic [`BandStructure`] sampled on a periodic general `n1 × n2 × n3`
/// k-grid as an **XCrySDen `.bxsf`** Fermi-surface file (including periodic endpoint
/// wrapping to `(n1+1) × (n2+1) × (n3+1)` as required by the BXSF spec).
pub fn format_bxsf(
    bands: &BandStructure,
    cell: &Cell,
    grid: [usize; 3],
    spin: usize,
) -> Result<String> {
    let [n1, n2, n3] = grid;
    if n1 == 0 || n2 == 0 || n3 == 0 || bands.nkpoints() != n1 * n2 * n3 {
        return Err(FastAtomsError::electronic(format!(
            "bxsf: expected {} k-points for {}x{}x{} grid, got {}",
            n1 * n2 * n3,
            n1,
            n2,
            n3,
            bands.nkpoints()
        )));
    }
    if spin >= bands.nspins() {
        return Err(FastAtomsError::electronic(format!(
            "bxsf: spin index {} out of range for {} spin(s)",
            spin,
            bands.nspins()
        )));
    }
    if !cell.is_invertible() {
        return Err(FastAtomsError::electronic(
            "bxsf: requires an invertible 3D cell",
        ));
    }

    let recip = cell.reciprocal();
    let b0 = recip.row(0);
    let b1 = recip.row(1);
    let b2 = recip.row(2);
    let nb = bands.nbands();

    let mut out = String::new();
    out.push_str("BEGIN_INFO\n");
    out.push_str("  # Generated by FastAtoms\n");
    out.push_str(&format!("  Fermi Energy: {:.8}\n", bands.fermi_level()));
    out.push_str("END_INFO\n\n");
    out.push_str("BEGIN_BLOCK_BANDGRID_3D\n");
    out.push_str("  fastatoms_fermi_surface\n");
    out.push_str("  BEGIN_BANDGRID_3D_fastatoms\n");
    out.push_str(&format!("    {}\n", nb));
    out.push_str(&format!("    {} {} {}\n", n1 + 1, n2 + 1, n3 + 1));
    out.push_str("    0.000000 0.000000 0.000000\n");
    out.push_str(&format!("    {:12.6} {:12.6} {:12.6}\n", b0.x, b0.y, b0.z));
    out.push_str(&format!("    {:12.6} {:12.6} {:12.6}\n", b1.x, b1.y, b1.z));
    out.push_str(&format!("    {:12.6} {:12.6} {:12.6}\n", b2.x, b2.y, b2.z));

    for b in 0..nb {
        out.push_str(&format!("  BAND: {}\n", b + 1));
        for i in 0..=n1 {
            let ii = i % n1;
            for j in 0..=n2 {
                let jj = j % n2;
                for k in 0..=n3 {
                    let kk = k % n3;
                    let q_idx = (ii * n2 + jj) * n3 + kk;
                    let e = bands.energy(spin, q_idx, b)?;
                    out.push_str(&format!(" {:12.6}", e));
                    if k % 6 == 5 || k == n3 {
                        out.push('\n');
                    }
                }
            }
        }
    }
    out.push_str("  END_BANDGRID_3D\n");
    out.push_str("END_BLOCK_BANDGRID_3D\n");
    Ok(out)
}

pub fn write_bxsf(
    path: &Path,
    bands: &BandStructure,
    cell: &Cell,
    grid: [usize; 3],
    spin: usize,
) -> Result<()> {
    let text = format_bxsf(bands, cell, grid, spin)?;
    fs::write(path, text).map_err(|e| {
        FastAtomsError::electronic(format!("bxsf: cannot write '{}': {}", path.display(), e))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vtu_cube_and_bxsf_exporters_produce_valid_scientific_formats() {
        let mut fe = Atoms::from_symbols(
            &["Fe".into(), "Fe".into()],
            vec![0.0, 0.0, 0.0, 1.43, 1.43, 1.43],
            Cell::cubic(2.87),
        )
        .unwrap();
        fe.set_noncollinear_magmoms(vec![
            Vec3::new(0.0, 0.0, 2.2),
            Vec3::new(0.0, 0.0, -2.2),
        ])
        .unwrap();
        let vecs = [Vec3::new(0.1, 0.0, 0.0), Vec3::new(-0.1, 0.0, 0.0)];
        let vtu = format_structure_vtu(&fe, &[("mode_vec", &vecs)]).unwrap();
        assert!(vtu.contains("<VTKFile type=\"UnstructuredGrid\""));
        assert!(vtu.contains("Name=\"magmoms\""));
        assert!(vtu.contains("Name=\"mode_vec\""));

        let cube = format_cube(&fe, &[0.1; 8], [2, 2, 2], Vec3::default(), "rho").unwrap();
        assert!(cube.contains("rho") && cube.contains("   26"));

        let kpts = vec![Vec3::default(); 8];
        let bs = BandStructure::new(kpts, vec![-0.5, 0.5].repeat(8), 2, 1, 0.0, Vec::new()).unwrap();
        let bxsf = format_bxsf(&bs, fe.cell(), [2, 2, 2], 0).unwrap();
        assert!(bxsf.contains("BEGIN_BLOCK_BANDGRID_3D") && bxsf.contains("BAND: 2"));
    }
}
