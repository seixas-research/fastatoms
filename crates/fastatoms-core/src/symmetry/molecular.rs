//! Molecular (non-crystallographic) point-group identification and coordinate
//! symmetrization for finite molecules and nanoparticles (`Ih`, `I`, `Oh`, `O`,
//! `Td`, `Th`, `T`, `Dnh`, `Dnd`, `Dn`, `Cnv`, `Cnh`, `Cn`, `S2n`, `D_inf_h`,
//! `C_inf_v`, `Cs`, `Ci`, `C1`).

use std::f64::consts::TAU;

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};

/// Rotational inertia classification of a finite molecule or cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RotorType {
    Atom,
    Linear,
    SphericalTop,
    SymmetricTop,
    AsymmetricTop,
}

/// Identified molecular point group and symmetry operations (centered at COM).
#[derive(Clone, Debug)]
pub struct MolecularPointGroup {
    /// Schoenflies symbol (e.g., `"Ih"`, `"Oh"`, `"Td"`, `"D5h"`, `"C2v"`, `"D_inf_h"`).
    pub symbol: String,
    pub rotor_type: RotorType,
    pub order: usize,
    pub has_inversion: bool,
    pub principal_order: usize,
    pub center_of_mass: Vec3,
    pub moments_of_inertia: Vec3,
    pub principal_axes: Mat3,
    /// Orthogonal 3×3 Cartesian rotation/improper-rotation matrices in row-vector convention.
    pub operations: Vec<Mat3>,
}

fn rodrigues(axis: Vec3, angle: f64) -> Mat3 {
    let u = axis.normalized();
    let (s, c) = angle.sin_cos();
    let t = 1.0 - c;
    // Column-vector Rodrigues transposed into row-vector convention r' = r * R.
    Mat3::new(
        t * u.x * u.x + c,
        t * u.x * u.y + s * u.z,
        t * u.x * u.z - s * u.y,
        t * u.x * u.y - s * u.z,
        t * u.y * u.y + c,
        t * u.y * u.z + s * u.x,
        t * u.x * u.z + s * u.y,
        t * u.y * u.z - s * u.x,
        t * u.z * u.z + c,
    )
}

fn reflection(normal: Vec3) -> Mat3 {
    let n = normal.normalized();
    Mat3::new(
        1.0 - 2.0 * n.x * n.x,
        -2.0 * n.x * n.y,
        -2.0 * n.x * n.z,
        -2.0 * n.y * n.x,
        1.0 - 2.0 * n.y * n.y,
        -2.0 * n.y * n.z,
        -2.0 * n.z * n.x,
        -2.0 * n.z * n.y,
        1.0 - 2.0 * n.z * n.z,
    )
}

fn check_operation(
    coords: &[Vec3],
    numbers: &[i32],
    op: &Mat3,
    tol: f64,
) -> Option<Vec<usize>> {
    let n = coords.len();
    let tol2 = tol * tol;
    let mut map = vec![usize::MAX; n];
    let mut used = vec![false; n];
    for i in 0..n {
        let target = coords[i] * *op;
        let z = numbers[i];
        let mut best_j = usize::MAX;
        let mut best_d2 = tol2;
        for j in 0..n {
            if used[j] || numbers[j] != z {
                continue;
            }
            let d2 = (coords[j] - target).norm2();
            if d2 <= best_d2 {
                best_d2 = d2;
                best_j = j;
            }
        }
        if best_j == usize::MAX {
            return None;
        }
        map[i] = best_j;
        used[best_j] = true;
    }
    Some(map)
}

fn mat_close(a: &Mat3, b: &Mat3, tol: f64) -> bool {
    (0..9).all(|k| (a.m[k] - b.m[k]).abs() <= tol)
}

fn generate_group_closure(
    generators: &[Mat3],
    coords: &[Vec3],
    numbers: &[i32],
    tol: f64,
) -> Vec<Mat3> {
    let mut group = vec![Mat3::identity()];
    let mut queue = Vec::new();
    for g in generators {
        if check_operation(coords, numbers, g, tol).is_some()
            && !group.iter().any(|e| mat_close(e, g, 1e-3))
        {
            group.push(*g);
            queue.push(*g);
        }
    }
    let mut head = 0;
    while head < queue.len() && group.len() < 256 {
        let a = queue[head];
        head += 1;
        let cur_len = group.len();
        for idx in 0..cur_len {
            let b = group[idx];
            for prod in [a * b, b * a] {
                if !group.iter().any(|e| mat_close(e, &prod, 1e-3))
                    && check_operation(coords, numbers, &prod, tol).is_some()
                {
                    group.push(prod);
                    queue.push(prod);
                    if group.len() >= 256 {
                        break;
                    }
                }
            }
        }
    }
    group
}

fn inertia_tensor(coords: &[Vec3], masses: &[f64]) -> nalgebra::Matrix3<f64> {
    let mut mat = nalgebra::Matrix3::<f64>::zeros();
    for (r, &m) in coords.iter().zip(masses.iter()) {
        let r2 = r.norm2();
        mat[(0, 0)] += m * (r2 - r.x * r.x);
        mat[(1, 1)] += m * (r2 - r.y * r.y);
        mat[(2, 2)] += m * (r2 - r.z * r.z);
        mat[(0, 1)] -= m * r.x * r.y;
        mat[(0, 2)] -= m * r.x * r.z;
        mat[(1, 2)] -= m * r.y * r.z;
    }
    mat[(1, 0)] = mat[(0, 1)];
    mat[(2, 0)] = mat[(0, 2)];
    mat[(2, 1)] = mat[(1, 2)];
    mat
}

fn perp_unit(axis: Vec3) -> Vec3 {
    let ref_v = if axis.x.abs() < 0.8 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    axis.cross(ref_v).normalized()
}

fn find_highest_rotation_order(
    axis: Vec3,
    coords: &[Vec3],
    numbers: &[i32],
    tol: f64,
) -> usize {
    for n in (2..=12).rev() {
        let r = rodrigues(axis, TAU / n as f64);
        if check_operation(coords, numbers, &r, tol).is_some() {
            return n;
        }
    }
    1
}

fn find_perp_c2_axes(
    principal: Vec3,
    coords: &[Vec3],
    numbers: &[i32],
    tol: f64,
) -> Vec<Vec3> {
    let mut candidates = Vec::new();
    // Candidate axes perpendicular to principal axis: projections of atoms and pair midpoints.
    for i in 0..coords.len() {
        let p = coords[i] - principal * coords[i].dot(principal);
        if p.norm() > tol {
            candidates.push(p.normalized());
        }
        for j in (i + 1)..coords.len() {
            if numbers[i] != numbers[j] {
                continue;
            }
            let mid = (coords[i] + coords[j]) * 0.5;
            let pm = mid - principal * mid.dot(principal);
            if pm.norm() > tol {
                candidates.push(pm.normalized());
            }
            let diff = coords[j] - coords[i];
            let cr = diff.cross(principal);
            if cr.norm() > tol {
                candidates.push(cr.normalized());
            }
        }
    }
    let mut axes: Vec<Vec3> = Vec::new();
    for c in candidates {
        if axes.iter().any(|a| a.cross(c).norm() < 1e-2) {
            continue;
        }
        let r2 = rodrigues(c, std::f64::consts::PI);
        if check_operation(coords, numbers, &r2, tol).is_some() {
            axes.push(c);
        }
    }
    axes
}

fn find_vertical_mirrors(
    principal: Vec3,
    coords: &[Vec3],
    numbers: &[i32],
    tol: f64,
) -> Vec<Vec3> {
    let mut normals = Vec::new();
    for i in 0..coords.len() {
        let p = coords[i] - principal * coords[i].dot(principal);
        if p.norm() > tol {
            let n = principal.cross(p).normalized();
            normals.push(n);
        }
        for j in (i + 1)..coords.len() {
            if numbers[i] != numbers[j] {
                continue;
            }
            let diff = coords[j] - coords[i];
            let d_perp = diff - principal * diff.dot(principal);
            if d_perp.norm() > tol {
                normals.push(d_perp.normalized());
            }
        }
    }
    let mut verified: Vec<Vec3> = Vec::new();
    for n in normals {
        if verified.iter().any(|v| v.cross(n).norm() < 1e-2) {
            continue;
        }
        let m = reflection(n);
        if check_operation(coords, numbers, &m, tol).is_some() {
            verified.push(n);
        }
    }
    verified
}

/// Identify the exact molecular point group (including non-crystallographic
/// groups such as `Ih`, `I`, `D5h`, `D5d`, `C5v`, `D_inf_h`, `C_inf_v`) using
/// principal-axis inertia classification and explicit group-closure verification.
pub fn identify_molecular_point_group(
    atoms: &Atoms,
    tolerance: f64,
) -> Result<MolecularPointGroup> {
    let n = atoms.size();
    if n == 0 {
        return Err(FastAtomsError::symmetry(
            "molecular_point_group: structure has no atoms",
        ));
    }
    let masses = atoms.masses();
    let total_mass: f64 = masses.iter().sum();
    let mut com = Vec3::default();
    for i in 0..n {
        com += atoms.position(i) * (masses[i] / total_mass.max(1e-30));
    }
    let coords: Vec<Vec3> = (0..n).map(|i| atoms.position(i) - com).collect();
    let numbers: Vec<i32> = atoms.numbers().to_vec();

    if n == 1 {
        return Ok(MolecularPointGroup {
            symbol: "Kh".to_string(),
            rotor_type: RotorType::Atom,
            order: 1,
            has_inversion: true,
            principal_order: 0,
            center_of_mass: com,
            moments_of_inertia: Vec3::default(),
            principal_axes: Mat3::identity(),
            operations: vec![Mat3::identity(), Mat3::diagonal(-1.0, -1.0, -1.0)],
        });
    }

    let inertia = inertia_tensor(&coords, &masses);
    let eig = inertia.symmetric_eigen();
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));

    let ia = eig.eigenvalues[idx[0]].max(0.0);
    let ib = eig.eigenvalues[idx[1]].max(0.0);
    let ic = eig.eigenvalues[idx[2]].max(0.0);
    let mut axes = [Vec3::default(); 3];
    for (slot, &col) in idx.iter().enumerate() {
        let v = eig.eigenvectors.column(col);
        axes[slot] = Vec3::new(v[0], v[1], v[2]).normalized();
    }
    let principal_axes = Mat3::from_rows(axes[0], axes[1], axes[2]);
    let moments = Vec3::new(ia, ib, ic);
    let inv_mat = Mat3::diagonal(-1.0, -1.0, -1.0);
    let has_inv = check_operation(&coords, &numbers, &inv_mat, tolerance).is_some();

    let eig_tol = (tolerance * 0.25).max(1e-3);
    let rel_eq = |x: f64, y: f64| -> bool {
        let scale = x.abs().max(y.abs()).max(1e-9);
        (x - y).abs() <= eig_tol * scale
    };

    // 1. Linear rotor (I_a ≈ 0, I_b ≈ I_c)
    if ia <= eig_tol * ic.max(1e-9) && rel_eq(ib, ic) {
        let axis = axes[0];
        let mut gens = vec![rodrigues(axis, TAU / 8.0), reflection(perp_unit(axis))];
        if has_inv {
            gens.push(inv_mat);
        }
        let ops = generate_group_closure(&gens, &coords, &numbers, tolerance);
        return Ok(MolecularPointGroup {
            symbol: if has_inv { "D_inf_h" } else { "C_inf_v" }.to_string(),
            rotor_type: RotorType::Linear,
            order: ops.len(),
            has_inversion: has_inv,
            principal_order: 0,
            center_of_mass: com,
            moments_of_inertia: moments,
            principal_axes,
            operations: ops,
        });
    }

    // 2. Spherical top (I_a ≈ I_b ≈ I_c): T, Td, Th, O, Oh, I, Ih
    if rel_eq(ia, ib) && rel_eq(ib, ic) {
        // Pick smallest non-zero radius shell of atoms to generate candidate axes efficiently.
        let mut shells: Vec<(i32, f64, Vec<usize>)> = Vec::new();
        for i in 0..n {
            let r = coords[i].norm();
            if r < tolerance {
                continue;
            }
            if let Some(sh) = shells
                .iter_mut()
                .find(|(z, rad, _)| *z == numbers[i] && (*rad - r).abs() <= tolerance)
            {
                sh.2.push(i);
            } else {
                shells.push((numbers[i], r, vec![i]));
            }
        }
        shells.sort_by_key(|sh| sh.2.len());

        let mut cand_axes: Vec<Vec3> = Vec::new();
        let add_axis = |axes_list: &mut Vec<Vec3>, v: Vec3| {
            if v.norm() < 1e-6 {
                return;
            }
            let u = v.normalized();
            if !axes_list.iter().any(|a| a.cross(u).norm() < 1e-2) {
                axes_list.push(u);
            }
        };

        for sh in shells.iter().take(2) {
            let members = &sh.2;
            let limit = members.len().min(60);
            for a in 0..limit {
                let ra = coords[members[a]];
                add_axis(&mut cand_axes, ra);
                for b in (a + 1)..limit {
                    let rb = coords[members[b]];
                    add_axis(&mut cand_axes, ra + rb);
                    // Also check triangles of nearest neighbors on the shell for C3/C5 face normals.
                    let d_ab = (rb - ra).norm();
                    if d_ab < 1.35 * sh.1 {
                        for c in (b + 1)..limit {
                            let rc = coords[members[c]];
                            if (rc - ra).norm() < 1.35 * sh.1 && (rc - rb).norm() < 1.35 * sh.1 {
                                add_axis(&mut cand_axes, ra + rb + rc);
                            }
                        }
                    }
                }
            }
        }

        let mut gens = Vec::new();
        let mut has_c5 = false;
        let mut has_c4 = false;
        let mut has_c3 = false;
        let mut has_mirror = false;

        for ax in &cand_axes {
            let r5 = rodrigues(*ax, TAU / 5.0);
            if check_operation(&coords, &numbers, &r5, tolerance).is_some() {
                has_c5 = true;
                gens.push(r5);
                continue;
            }
            let r4 = rodrigues(*ax, TAU / 4.0);
            if check_operation(&coords, &numbers, &r4, tolerance).is_some() {
                has_c4 = true;
                gens.push(r4);
                continue;
            }
            let r3 = rodrigues(*ax, TAU / 3.0);
            if check_operation(&coords, &numbers, &r3, tolerance).is_some() {
                has_c3 = true;
                gens.push(r3);
            }
            let r2 = rodrigues(*ax, std::f64::consts::PI);
            if check_operation(&coords, &numbers, &r2, tolerance).is_some() {
                gens.push(r2);
            }
            let m = reflection(*ax);
            if check_operation(&coords, &numbers, &m, tolerance).is_some() {
                has_mirror = true;
                gens.push(m);
            }
        }
        // Check pair-difference mirror planes (needed for Td like CH4!).
        if !has_mirror {
            for sh in shells.iter().take(2) {
                let limit = sh.2.len().min(30);
                'outer: for a in 0..limit {
                    for b in (a + 1)..limit {
                        let d = coords[sh.2[b]] - coords[sh.2[a]];
                        if d.norm() > tolerance {
                            let m = reflection(d);
                            if check_operation(&coords, &numbers, &m, tolerance).is_some() {
                                has_mirror = true;
                                gens.push(m);
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        if has_inv {
            gens.push(inv_mat);
        }

        let ops = generate_group_closure(&gens, &coords, &numbers, tolerance);
        let (symbol, p_order) = if has_c5 {
            (if has_inv { "Ih" } else { "I" }.to_string(), 5)
        } else if has_c4 {
            (if has_inv { "Oh" } else { "O" }.to_string(), 4)
        } else if has_c3 {
            let sym = if has_inv {
                "Th"
            } else if has_mirror {
                "Td"
            } else {
                "T"
            };
            (sym.to_string(), 3)
        } else {
            // Accidental spherical top: fall through to symmetric/asymmetric handling below.
            ("C1".to_string(), 1)
        };
        if symbol != "C1" {
            return Ok(MolecularPointGroup {
                symbol,
                rotor_type: RotorType::SphericalTop,
                order: ops.len(),
                has_inversion: has_inv,
                principal_order: p_order,
                center_of_mass: com,
                moments_of_inertia: moments,
                principal_axes,
                operations: ops,
            });
        }
    }

    // 3. Symmetric top (I_a ≈ I_b != I_c  OR  I_b ≈ I_c != I_a)
    let is_sym_top = rel_eq(ia, ib) || rel_eq(ib, ic);
    if is_sym_top {
        let principal = if rel_eq(ia, ib) { axes[2] } else { axes[0] };
        let order_n = find_highest_rotation_order(principal, &coords, &numbers, tolerance);
        if order_n >= 2 {
            let mut gens = vec![rodrigues(principal, TAU / order_n as f64)];
            let perp_c2 = find_perp_c2_axes(principal, &coords, &numbers, tolerance);
            let has_sigma_h =
                check_operation(&coords, &numbers, &reflection(principal), tolerance).is_some();
            if has_sigma_h {
                gens.push(reflection(principal));
            }
            let sigma_v = find_vertical_mirrors(principal, &coords, &numbers, tolerance);
            for c2 in &perp_c2 {
                gens.push(rodrigues(*c2, std::f64::consts::PI));
            }
            for sv in &sigma_v {
                gens.push(reflection(*sv));
            }
            let s2n = rodrigues(principal, TAU / (2 * order_n) as f64) * reflection(principal);
            let has_s2n = check_operation(&coords, &numbers, &s2n, tolerance).is_some();
            if has_s2n {
                gens.push(s2n);
            }
            if has_inv {
                gens.push(inv_mat);
            }

            let ops = generate_group_closure(&gens, &coords, &numbers, tolerance);
            let symbol = if !perp_c2.is_empty() {
                if has_sigma_h {
                    format!("D{}h", order_n)
                } else if !sigma_v.is_empty() {
                    format!("D{}d", order_n)
                } else {
                    format!("D{}", order_n)
                }
            } else if has_sigma_h {
                format!("C{}h", order_n)
            } else if !sigma_v.is_empty() {
                format!("C{}v", order_n)
            } else if has_s2n {
                format!("S{}", 2 * order_n)
            } else {
                format!("C{}", order_n)
            };

            return Ok(MolecularPointGroup {
                symbol,
                rotor_type: RotorType::SymmetricTop,
                order: ops.len(),
                has_inversion: has_inv,
                principal_order: order_n,
                center_of_mass: com,
                moments_of_inertia: moments,
                principal_axes,
                operations: ops,
            });
        }
    }

    // 4. Asymmetric top (or accidental symmetric top with no Cn >= 3): test C2 along principal axes
    // and mirrors normal to principal axes (plus pair-difference planes for C1/Cs/C2v).
    let mut c2_axes = Vec::new();
    let mut mirror_normals = Vec::new();
    let mut gens = Vec::new();
    for ax in &axes {
        let r2 = rodrigues(*ax, std::f64::consts::PI);
        if check_operation(&coords, &numbers, &r2, tolerance).is_some() {
            c2_axes.push(*ax);
            gens.push(r2);
        }
        let m = reflection(*ax);
        if check_operation(&coords, &numbers, &m, tolerance).is_some() {
            mirror_normals.push(*ax);
            gens.push(m);
        }
    }
    if has_inv {
        gens.push(inv_mat);
    }
    let ops = generate_group_closure(&gens, &coords, &numbers, tolerance);
    let (symbol, p_order) = if c2_axes.len() >= 3 {
        if has_inv {
            ("D2h".to_string(), 2)
        } else {
            ("D2".to_string(), 2)
        }
    } else if c2_axes.len() == 1 {
        let c2 = c2_axes[0];
        let has_h = mirror_normals.iter().any(|n| n.cross(c2).norm() < 1e-2);
        let has_v = mirror_normals.iter().any(|n| n.dot(c2).abs() < 1e-2);
        if has_h {
            ("C2h".to_string(), 2)
        } else if has_v {
            ("C2v".to_string(), 2)
        } else {
            ("C2".to_string(), 2)
        }
    } else if !mirror_normals.is_empty() {
        ("Cs".to_string(), 1)
    } else if has_inv {
        ("Ci".to_string(), 1)
    } else {
        ("C1".to_string(), 1)
    };

    Ok(MolecularPointGroup {
        symbol,
        rotor_type: RotorType::AsymmetricTop,
        order: ops.len(),
        has_inversion: has_inv,
        principal_order: p_order,
        center_of_mass: com,
        moments_of_inertia: moments,
        principal_axes,
        operations: ops,
    })
}

/// Symmetrize a finite molecule onto its exact molecular point-group orbits:
/// `r_i^sym = (1/|G|) Σ_{g ∈ G} r_{g(i)} · R_g^{-1}`.
///
/// Returns `(symmetrized_atoms, rmsd_displacement_angstrom)` where `rmsd` serves
/// as a continuous symmetry measure (CSM).
pub fn symmetrize_molecule(atoms: &Atoms, tolerance: f64) -> Result<(Atoms, f64)> {
    let pg = identify_molecular_point_group(atoms, tolerance)?;
    let n = atoms.size();
    let com = pg.center_of_mass;
    let coords: Vec<Vec3> = (0..n).map(|i| atoms.position(i) - com).collect();
    let numbers = atoms.numbers();

    let mut acc = vec![Vec3::default(); n];
    let mut valid_ops = 0usize;
    for op in &pg.operations {
        if let Some(map) = check_operation(&coords, numbers, op, tolerance) {
            let op_inv = op.transposed(); // orthogonal: R^{-1} = R^T
            for i in 0..n {
                acc[i] += coords[map[i]] * op_inv;
            }
            valid_ops += 1;
        }
    }
    let mut out = atoms.clone();
    let mut sum_sq = 0.0;
    if valid_ops > 0 {
        let inv_n = 1.0 / (valid_ops as f64);
        for i in 0..n {
            let new_rel = acc[i] * inv_n;
            sum_sq += (new_rel - coords[i]).norm2();
            out.set_position(i, new_rel + com);
        }
    }
    let rmsd = (sum_sq / (n.max(1) as f64)).sqrt();
    Ok((out, rmsd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;

    #[test]
    fn identifies_linear_c2v_td_oh_d5h_and_ih_molecules() {
        // CO2 -> D_inf_h
        let co2 = Atoms::from_symbols(
            &["O".into(), "C".into(), "O".into()],
            vec![-1.16, 0.0, 0.0, 0.0, 0.0, 0.0, 1.16, 0.0, 0.0],
            Cell::default(),
        )
        .unwrap();
        assert_eq!(identify_molecular_point_group(&co2, 0.05).unwrap().symbol, "D_inf_h");

        // CO -> C_inf_v
        let co = Atoms::from_symbols(
            &["C".into(), "O".into()],
            vec![0.0, 0.0, 0.0, 1.13, 0.0, 0.0],
            Cell::default(),
        )
        .unwrap();
        assert_eq!(identify_molecular_point_group(&co, 0.05).unwrap().symbol, "C_inf_v");

        // H2O -> C2v
        let h2o = Atoms::from_symbols(
            &["O".into(), "H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 0.757, 0.586, 0.0, -0.757, 0.586, 0.0],
            Cell::default(),
        )
        .unwrap();
        assert_eq!(identify_molecular_point_group(&h2o, 0.05).unwrap().symbol, "C2v");

        // CH4 -> Td (order 24)
        let d = 0.63;
        let ch4 = Atoms::from_symbols(
            &["C".into(), "H".into(), "H".into(), "H".into(), "H".into()],
            vec![
                0.0, 0.0, 0.0, d, d, d, d, -d, -d, -d, d, -d, -d, -d, d,
            ],
            Cell::default(),
        )
        .unwrap();
        let pg_ch4 = identify_molecular_point_group(&ch4, 0.05).unwrap();
        assert_eq!(pg_ch4.symbol, "Td");
        assert_eq!(pg_ch4.order, 24);

        // Regular pentagon (cyclopentadienyl-like C5) -> D5h (order 20)
        let mut pos_c5 = Vec::new();
        for k in 0..5 {
            let theta = TAU * (k as f64) / 5.0;
            pos_c5.extend_from_slice(&[1.4 * theta.cos(), 1.4 * theta.sin(), 0.0]);
        }
        let c5 = Atoms::from_symbols(&vec!["C".into(); 5], pos_c5, Cell::default()).unwrap();
        let pg_c5 = identify_molecular_point_group(&c5, 0.05).unwrap();
        assert_eq!(pg_c5.symbol, "D5h");
        assert_eq!(pg_c5.order, 20);

        // 12-vertex icosahedron -> Ih (order 120!)
        let phi = 0.5 * (1.0 + 5.0f64.sqrt());
        let mut pos_ico = Vec::new();
        for &s1 in &[-1.0, 1.0] {
            for &s2 in &[-1.0, 1.0] {
                pos_ico.extend_from_slice(&[0.0, s1, s2 * phi]);
                pos_ico.extend_from_slice(&[s1, s2 * phi, 0.0]);
                pos_ico.extend_from_slice(&[s2 * phi, 0.0, s1]);
            }
        }
        let ico = Atoms::from_symbols(&vec!["Pt".into(); 12], pos_ico, Cell::default()).unwrap();
        let pg_ico = identify_molecular_point_group(&ico, 0.05).unwrap();
        assert_eq!(pg_ico.symbol, "Ih");
        assert_eq!(pg_ico.order, 120);

        // Symmetrizing a slightly perturbed water molecule reduces its RMSD and preserves C2v.
        let mut noisy = h2o.clone();
        noisy.set_position(1, Vec3::new(0.77, 0.58, 0.01));
        let (clean, rmsd) = symmetrize_molecule(&noisy, 0.1).unwrap();
        assert!(rmsd > 0.0 && rmsd < 0.05);
        assert_eq!(identify_molecular_point_group(&clean, 1e-6).unwrap().symbol, "C2v");
    }
}
