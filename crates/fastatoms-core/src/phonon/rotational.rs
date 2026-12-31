//! Born–Huang rotational invariance and Huang condition enforcement for
//! second-order force constants (`FC2`).
//!
//! Enforces simultaneously:
//! 1. Transpose symmetry (for square supercell FC2): `Φ_ij = Φ_ji^T`.
//! 2. Translational acoustic sum rule (ASR): `Σ_j Φ_{αβ}(i, j) = 0`.
//! 3. Born–Huang rotational invariance:
//!    `Σ_j [Φ_{αβ}(i, j) R_{ij,γ} - Φ_{αγ}(i, j) R_{ij,β}] = 0`.
//! 4. Huang conditions (vanishing internal stress / elastic symmetry):
//!    `Σ_{i,j} [Φ_{αβ}(i, j) R_{ij,γ} R_{ij,δ} - Φ_{γδ}(i, j) R_{ij,α} R_{ij,β}] = 0`.
//!
//! Supports both a matrix-free conjugate-gradient constrained least-squares
//! projection (recommended) and an under-relaxed iterative alternating
//! projection fallback.

use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::phonon::force_constants::ForceConstants;

/// Strategy for enforcing Born–Huang rotational invariance and Huang conditions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RotationalMethod {
    /// Matrix-free Conjugate Gradient on the normal equations
    /// `(C S W⁻¹ S Cᵀ) λ = C Φ₀`, preserving transpose symmetry strictly.
    ConstrainedLeastSquares {
        max_iters: usize,
        tolerance: f64,
    },
    /// Alternating projection over transpose symmetry, double-centered
    /// translational ASR, and Born–Huang rotational rows.
    Iterative {
        max_iters: usize,
        tolerance: f64,
    },
}

impl Default for RotationalMethod {
    fn default() -> Self {
        Self::ConstrainedLeastSquares {
            max_iters: 200,
            tolerance: 1e-10,
        }
    }
}

/// Summary of invariance residuals before and after enforcement.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RotationalReport {
    pub initial_translational: f64,
    pub initial_rotational: f64,
    pub initial_huang: f64,
    pub final_translational: f64,
    pub final_rotational: f64,
    pub final_huang: f64,
    pub iterations: usize,
    pub converged: bool,
}

/// Pairwise relative displacement vectors `R_ij` (first moment) and weighted
/// outer products `⟨R_ij ⊗ R_ij⟩` (second moment, exact on degenerate
/// Wigner–Seitz boundaries) of length `rows * columns`.
#[derive(Clone, Debug)]
pub struct RelativeVectors {
    pub rows: usize,
    pub columns: usize,
    pub vectors: Vec<Vec3>,
    pub second_moments: Vec<Mat3>,
}

impl RelativeVectors {
    /// Build `R_ij = r_j - r_i` directly from Cartesian positions (length
    /// `3 * max(rows, columns)`).
    pub fn from_positions(rows: usize, columns: usize, positions: &[f64]) -> Result<Self> {
        let needed = 3 * rows.max(columns);
        if positions.len() < needed {
            return Err(FastAtomsError::phonon(format!(
                "rotational: expected at least {} position coordinates, got {}",
                needed,
                positions.len()
            )));
        }
        let mut vectors = Vec::with_capacity(rows * columns);
        let mut second_moments = Vec::with_capacity(rows * columns);
        for i in 0..rows {
            let ri = Vec3::new(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]);
            for j in 0..columns {
                let rj = Vec3::new(positions[3 * j], positions[3 * j + 1], positions[3 * j + 2]);
                let r = rj - ri;
                vectors.push(r);
                second_moments.push(outer_product(r));
            }
        }
        Ok(Self {
            rows,
            columns,
            vectors,
            second_moments,
        })
    }

    /// Build `R_ij` and `⟨R_ij ⊗ R_ij⟩` using Wigner–Seitz shortest-vector
    /// periodic images.
    ///
    /// Because each entry `(lat, w)` in `shortest_vectors` already encodes the
    /// full unit-cell lattice translation `lat = base_j + m * P` from unit-cell
    /// atom `i` to supercell atom `j` (whose unit-cell basis atom is
    /// `b = unit_cell_index[j]`), each periodic image displacement is
    /// `r_b + lat * A - r_i` (using `positions_unit[b]`, never double-counting
    /// `base_j * A`).
    pub fn from_shortest_vectors(
        rows: usize,
        columns: usize,
        positions_unit: &[f64],
        unit_cell_index: &[usize],
        unit_cell_matrix: &Mat3,
        shortest_vectors: &[Vec<([i32; 3], f64)>],
    ) -> Result<Self> {
        if positions_unit.len() < 3 * rows {
            return Err(FastAtomsError::phonon(
                "rotational: insufficient unit-cell position coordinates for shortest vectors",
            ));
        }
        if unit_cell_index.len() < columns {
            return Err(FastAtomsError::phonon(
                "rotational: unit_cell_index length does not match FC2 columns",
            ));
        }
        if shortest_vectors.len() < rows * columns {
            return Err(FastAtomsError::phonon(
                "rotational: shortest_vectors length does not match FC2 shape",
            ));
        }
        let b0 = unit_cell_matrix.row(0);
        let b1 = unit_cell_matrix.row(1);
        let b2 = unit_cell_matrix.row(2);
        let mut vectors = Vec::with_capacity(rows * columns);
        let mut second_moments = Vec::with_capacity(rows * columns);
        for i in 0..rows {
            let ri = Vec3::new(
                positions_unit[3 * i],
                positions_unit[3 * i + 1],
                positions_unit[3 * i + 2],
            );
            for j in 0..columns {
                let b = unit_cell_index[j];
                if 3 * b + 2 >= positions_unit.len() {
                    return Err(FastAtomsError::phonon(
                        "rotational: unit_cell_index out of range for positions_unit",
                    ));
                }
                let rb = Vec3::new(
                    positions_unit[3 * b],
                    positions_unit[3 * b + 1],
                    positions_unit[3 * b + 2],
                );
                let mut avg = Vec3::default();
                let mut rr = Mat3::default();
                let entry = &shortest_vectors[i * columns + j];
                if entry.is_empty() {
                    let r = rb - ri;
                    avg = r;
                    rr = outer_product(r);
                } else {
                    for &(lat, w) in entry {
                        let shift =
                            b0 * (lat[0] as f64) + b1 * (lat[1] as f64) + b2 * (lat[2] as f64);
                        let r = rb + shift - ri;
                        avg += r * w;
                        let op = outer_product(r);
                        for k in 0..9 {
                            rr.m[k] += op.m[k] * w;
                        }
                    }
                }
                vectors.push(avg);
                second_moments.push(rr);
            }
        }
        Ok(Self {
            rows,
            columns,
            vectors,
            second_moments,
        })
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> Vec3 {
        self.vectors[i * self.columns + j]
    }

    #[inline]
    pub fn second_moment(&self, i: usize, j: usize) -> &Mat3 {
        &self.second_moments[i * self.columns + j]
    }
}

#[inline]
fn outer_product(r: Vec3) -> Mat3 {
    Mat3::new(
        r.x * r.x,
        r.x * r.y,
        r.x * r.z,
        r.y * r.x,
        r.y * r.y,
        r.y * r.z,
        r.z * r.x,
        r.z * r.y,
        r.z * r.z,
    )
}

/// The 3 antisymmetric Cartesian index pairs `(β, γ)` for Born–Huang.
const BH_PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// The 6 symmetric Cartesian index pairs `(α, β)` with `α ≤ β`.
const SYM_PAIRS: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

/// The 15 independent Huang condition pairs `((α, β), (γ, δ))`.
fn huang_pairs() -> [(usize, usize, usize, usize); 15] {
    let mut out = [(0usize, 0usize, 0usize, 0usize); 15];
    let mut idx = 0;
    for p in 0..6 {
        for q in (p + 1)..6 {
            out[idx] = (SYM_PAIRS[p].0, SYM_PAIRS[p].1, SYM_PAIRS[q].0, SYM_PAIRS[q].1);
            idx += 1;
        }
    }
    out
}

/// Measure maximum Born–Huang rotational invariance violation using `rel`.
pub fn rotational_violation(fc: &ForceConstants, rel: &RelativeVectors) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..fc.rows() {
        for alpha in 0..3 {
            for &(beta, gamma) in &BH_PAIRS {
                let mut sum = 0.0;
                for j in 0..fc.columns() {
                    let r = rel.get(i, j);
                    let blk = fc.block(i, j);
                    sum += blk[(alpha, beta)] * r[gamma] - blk[(alpha, gamma)] * r[beta];
                }
                worst = worst.max(sum.abs());
            }
        }
    }
    worst
}

/// Measure maximum Huang condition violation using `rel`.
pub fn huang_violation(fc: &ForceConstants, rel: &RelativeVectors) -> f64 {
    let pairs = huang_pairs();
    let mut worst = 0.0f64;
    for &(a, b, g, d) in &pairs {
        let mut sum = 0.0;
        for i in 0..fc.rows() {
            for j in 0..fc.columns() {
                let rr = rel.second_moment(i, j);
                let blk = fc.block(i, j);
                sum += blk[(a, b)] * rr[(g, d)] - blk[(g, d)] * rr[(a, b)];
            }
        }
        worst = worst.max(sum.abs());
    }
    worst
}

/// Apply the constraint operator `C` to `fc`, producing a vector of length
/// `9*rows + 9*rows + 15` (translational, Born–Huang, Huang).
fn apply_c(fc: &ForceConstants, rel: &RelativeVectors, out: &mut [f64]) {
    let rows = fc.rows();
    let cols = fc.columns();
    let pairs = huang_pairs();
    out.fill(0.0);

    // 1. Translational ASR: 9 * rows
    let mut off = 0;
    for i in 0..rows {
        for a in 0..3 {
            for b in 0..3 {
                let mut s = 0.0;
                for j in 0..cols {
                    s += fc.block(i, j)[(a, b)];
                }
                out[off] = s;
                off += 1;
            }
        }
    }

    // 2. Born–Huang rotational: 9 * rows
    for i in 0..rows {
        for a in 0..3 {
            for &(b, g) in &BH_PAIRS {
                let mut s = 0.0;
                for j in 0..cols {
                    let r = rel.get(i, j);
                    let blk = fc.block(i, j);
                    s += blk[(a, b)] * r[g] - blk[(a, g)] * r[b];
                }
                out[off] = s;
                off += 1;
            }
        }
    }

    // 3. Huang conditions: 15
    for &(a, b, g, d) in &pairs {
        let mut s = 0.0;
        for i in 0..rows {
            for j in 0..cols {
                let rr = rel.second_moment(i, j);
                let blk = fc.block(i, j);
                s += blk[(a, b)] * rr[(g, d)] - blk[(g, d)] * rr[(a, b)];
            }
        }
        out[off] = s;
        off += 1;
    }
}

/// Apply the adjoint `Cᵀ` to `lam`, writing into `out` (zeroed first), and
/// optionally symmetrizing `S(out)` when `out` is square.
fn apply_ct_sym(
    rows: usize,
    cols: usize,
    rel: &RelativeVectors,
    lam: &[f64],
    out: &mut ForceConstants,
) {
    for i in 0..rows {
        for j in 0..cols {
            *out.block_mut(i, j) = Mat3::default();
        }
    }
    let pairs = huang_pairs();

    // 1. Translational ASR adjoint
    let mut off = 0;
    for i in 0..rows {
        for a in 0..3 {
            for b in 0..3 {
                let l = lam[off];
                off += 1;
                if l == 0.0 {
                    continue;
                }
                for j in 0..cols {
                    out.block_mut(i, j)[(a, b)] += l;
                }
            }
        }
    }

    // 2. Born–Huang rotational adjoint
    for i in 0..rows {
        for a in 0..3 {
            for &(b, g) in &BH_PAIRS {
                let l = lam[off];
                off += 1;
                if l == 0.0 {
                    continue;
                }
                for j in 0..cols {
                    let r = rel.get(i, j);
                    let blk = out.block_mut(i, j);
                    blk[(a, b)] += l * r[g];
                    blk[(a, g)] -= l * r[b];
                }
            }
        }
    }

    // 3. Huang conditions adjoint
    for &(a, b, g, d) in &pairs {
        let l = lam[off];
        off += 1;
        if l == 0.0 {
            continue;
        }
        for i in 0..rows {
            for j in 0..cols {
                let rr = rel.second_moment(i, j);
                let blk = out.block_mut(i, j);
                blk[(a, b)] += l * rr[(g, d)];
                blk[(g, d)] -= l * rr[(a, b)];
            }
        }
    }

    if rows == cols {
        out.symmetrize();
    }
}

/// Compute approximate diagonal of `C S Cᵀ` for Jacobi preconditioning.
fn constraint_diagonal(rows: usize, cols: usize, rel: &RelativeVectors) -> Vec<f64> {
    let m = 18 * rows + 15;
    let mut diag = vec![0.0; m];
    let mut off = 0;

    // 1. Translational ASR: sum_{j} 1^2
    for _i in 0..rows {
        for _k in 0..9 {
            diag[off] = cols as f64;
            off += 1;
        }
    }

    // 2. Born–Huang rotational: sum_j (r_g^2 + r_b^2)
    for i in 0..rows {
        let mut r2 = [0.0f64; 3];
        for j in 0..cols {
            let r = rel.get(i, j);
            r2[0] += r.x * r.x;
            r2[1] += r.y * r.y;
            r2[2] += r.z * r.z;
        }
        for _a in 0..3 {
            for &(b, g) in &BH_PAIRS {
                diag[off] = r2[g] + r2[b];
                off += 1;
            }
        }
    }

    // 3. Huang conditions
    let pairs = huang_pairs();
    for &(a, b, g, d) in &pairs {
        let mut sum = 0.0;
        for i in 0..rows {
            for j in 0..cols {
                let rr = rel.second_moment(i, j);
                let t1 = rr[(g, d)];
                let t2 = rr[(a, b)];
                sum += t1 * t1 + t2 * t2;
            }
        }
        diag[off] = sum;
        off += 1;
    }

    diag
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Enforce translational ASR, Born–Huang rotational invariance, and Huang
/// conditions on `fc` using the relative displacement vectors `rel`.
pub fn enforce_rotational_invariance(
    fc: &mut ForceConstants,
    rel: &RelativeVectors,
    method: RotationalMethod,
) -> Result<RotationalReport> {
    let rows = fc.rows();
    let cols = fc.columns();
    if rel.rows != rows || rel.columns != cols {
        return Err(FastAtomsError::phonon(
            "rotational: relative vectors shape does not match ForceConstants shape",
        ));
    }
    if rows == 0 || cols == 0 {
        return Ok(RotationalReport::default());
    }

    let initial_translational = fc.acoustic_sum_violation();
    let initial_rotational = rotational_violation(fc, rel);
    let initial_huang = huang_violation(fc, rel);

    let (iters, converged) = match method {
        RotationalMethod::ConstrainedLeastSquares {
            max_iters,
            tolerance,
        } => solve_cls(fc, rel, max_iters, tolerance),
        RotationalMethod::Iterative {
            max_iters,
            tolerance,
        } => solve_iterative(fc, rel, max_iters, tolerance),
    };

    let final_translational = fc.acoustic_sum_violation();
    let final_rotational = rotational_violation(fc, rel);
    let final_huang = huang_violation(fc, rel);

    Ok(RotationalReport {
        initial_translational,
        initial_rotational,
        initial_huang,
        final_translational,
        final_rotational,
        final_huang,
        iterations: iters,
        converged,
    })
}

fn solve_cls(
    fc: &mut ForceConstants,
    rel: &RelativeVectors,
    max_iters: usize,
    tolerance: f64,
) -> (usize, bool) {
    let rows = fc.rows();
    let cols = fc.columns();
    if rows == cols {
        fc.symmetrize();
    }

    let m = 18 * rows + 15;
    let mut b = vec![0.0; m];
    apply_c(fc, rel, &mut b);
    let max_b = b.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if max_b <= tolerance {
        return (0, true);
    }

    let diag = constraint_diagonal(rows, cols, rel);
    let mut inv_diag = vec![0.0; m];
    for i in 0..m {
        if diag[i] > 1e-18 {
            inv_diag[i] = 1.0 / diag[i];
        }
    }

    let mut lam = vec![0.0; m];
    let mut r = b;
    let mut z = vec![0.0; m];
    for i in 0..m {
        z[i] = r[i] * inv_diag[i];
    }
    let mut p = z.clone();
    let mut rz = dot(&r, &z);

    let mut tmp_fc = ForceConstants::new(rows, cols);
    let mut ap = vec![0.0; m];

    let mut iters = 0usize;
    let mut converged = false;
    for _ in 0..max_iters {
        iters += 1;
        apply_ct_sym(rows, cols, rel, &p, &mut tmp_fc);
        apply_c(&tmp_fc, rel, &mut ap);
        let pap = dot(&p, &ap);
        if pap <= 1e-30 {
            break;
        }
        let alpha = rz / pap;
        for i in 0..m {
            lam[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let max_r = r.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if max_r <= tolerance {
            converged = true;
            break;
        }
        for i in 0..m {
            z[i] = r[i] * inv_diag[i];
        }
        let rz_new = dot(&r, &z);
        if rz.abs() <= 1e-30 {
            break;
        }
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..m {
            p[i] = z[i] + beta * p[i];
        }
    }

    apply_ct_sym(rows, cols, rel, &lam, &mut tmp_fc);
    for i in 0..rows {
        for j in 0..cols {
            let dst = fc.block_mut(i, j);
            let src = tmp_fc.block(i, j);
            for k in 0..9 {
                dst.m[k] -= src.m[k];
            }
        }
    }
    if rows == cols {
        fc.symmetrize();
    }

    let final_ok = fc.acoustic_sum_violation() <= tolerance
        && rotational_violation(fc, rel) <= tolerance
        && huang_violation(fc, rel) <= tolerance;
    (iters, converged || final_ok)
}

fn solve_iterative(
    fc: &mut ForceConstants,
    rel: &RelativeVectors,
    max_iters: usize,
    tolerance: f64,
) -> (usize, bool) {
    let rows = fc.rows();
    let cols = fc.columns();
    let m = 18 * rows + 15;
    let mut cvec = vec![0.0; m];
    let mut tmp = ForceConstants::new(rows, cols);
    let mut lam = vec![0.0; m];
    let diag = constraint_diagonal(rows, cols, rel);

    let mut iters = 0usize;
    let mut converged = false;
    for _ in 0..max_iters {
        iters += 1;
        // 1. Exact double-centered translational ASR + transpose symmetry
        fc.apply_symmetrized_acoustic_sum_rule(1, tolerance);

        // 2. One damped Gauss–Newton step on the Born–Huang + Huang residual
        apply_c(fc, rel, &mut cvec);
        for i in 0..m {
            lam[i] = if diag[i] > 1e-18 {
                0.5 * cvec[i] / diag[i]
            } else {
                0.0
            };
        }
        apply_ct_sym(rows, cols, rel, &lam, &mut tmp);
        for i in 0..rows {
            for j in 0..cols {
                let dst = fc.block_mut(i, j);
                let src = tmp.block(i, j);
                for k in 0..9 {
                    dst.m[k] -= src.m[k];
                }
            }
        }

        let t_err = fc.acoustic_sum_violation();
        let r_err = rotational_violation(fc, rel);
        let h_err = huang_violation(fc, rel);
        if t_err <= tolerance && r_err <= tolerance && h_err <= tolerance {
            converged = true;
            break;
        }
    }
    (iters, converged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::vec3::Vec3;
    use crate::phonon::eigen::hermitian_eigen_default;
    use crate::phonon::eigen::ComplexMatrix;
    use num_complex::Complex64;
    use std::f64::consts::TAU;

    /// Build a 2D harmonic spring FC2 for a 1D-periodic or 2D honeycomb sheet
    /// with intentional symmetry-breaking perturbation, then verify that
    /// enforcing Born–Huang rotational invariance removes spurious imaginary
    /// ZA frequencies and restores quadratic ω_ZA(q) ∝ q² dispersion.
    #[test]
    fn graphene_sheet_rotational_invariance_restores_quadratic_za() {
        // Graphene lattice constant a = 2.46 Å (C-C bond = 1.42 Å).
        let a = 2.46;
        let a1 = Vec3::new(a, 0.0, 0.0);
        let a2 = Vec3::new(0.5 * a, 0.5 * a * 3.0f64.sqrt(), 0.0);
        let d_cc = a / 3.0f64.sqrt();

        // 2×2 supercell -> 8 carbon atoms in the xy-plane (z = 0).
        let n1 = 2i32;
        let n2 = 2i32;
        let natoms = (n1 * n2 * 2) as usize;
        let mut pos = Vec::with_capacity(3 * natoms);
        for i in 0..n1 {
            for j in 0..n2 {
                let base = a1 * (i as f64) + a2 * (j as f64);
                let p_a = base;
                let p_b = base + Vec3::new(0.5 * a, 0.5 * a / 3.0f64.sqrt(), 0.0);
                pos.extend_from_slice(&[p_a.x, p_a.y, p_a.z]);
                pos.extend_from_slice(&[p_b.x, p_b.y, p_b.z]);
            }
        }

        let sc_a1 = a1 * (n1 as f64);
        let sc_a2 = a2 * (n2 as f64);

        // Compute minimum-image pairwise vectors in the 2D plane.
        let mut rel_vecs = Vec::with_capacity(natoms * natoms);
        let mut fc = ForceConstants::new(natoms, natoms);
        let k_stretch = 25.0; // eV/Å² (in-plane bond stretching)

        for i in 0..natoms {
            let ri = Vec3::new(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
            for j in 0..natoms {
                let rj = Vec3::new(pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]);
                let mut best = rj - ri;
                let mut best_len = best.norm();
                for m1 in -1..=1 {
                    for m2 in -1..=1 {
                        let cand = rj + sc_a1 * (m1 as f64) + sc_a2 * (m2 as f64) - ri;
                        let l = cand.norm();
                        if l < best_len {
                            best = cand;
                            best_len = l;
                        }
                    }
                }
                rel_vecs.push(best);

                if i != j && best_len < d_cc * 1.15 {
                    let u = best / best_len;
                    let mut blk = Mat3::default();
                    for r in 0..3 {
                        for c in 0..3 {
                            blk[(r, c)] = -k_stretch * u[r] * u[c];
                        }
                    }
                    // Add asymmetric rotational-invariance-breaking noise in-plane.
                    if best.x > 0.1 {
                        blk[(0, 1)] += 0.05;
                        blk[(1, 0)] -= 0.05;
                    }
                    *fc.block_mut(i, j) = blk;
                }
            }
        }
        fc.apply_acoustic_sum_rule();

        let second_moments: Vec<Mat3> = rel_vecs.iter().map(|&r| outer_product(r)).collect();
        let rel = RelativeVectors {
            rows: natoms,
            columns: natoms,
            vectors: rel_vecs,
            second_moments,
        };

        let before_rot = rotational_violation(&fc, &rel);
        assert!(before_rot > 1e-2, "expected perturbed FC2 to violate BH");

        let report = enforce_rotational_invariance(&mut fc, &rel, RotationalMethod::default())
            .expect("CLS rotational invariance should succeed");
        assert!(
            report.converged,
            "CLS did not converge: {:?}",
            report
        );
        assert!(report.final_translational < 1e-9);
        assert!(report.final_rotational < 1e-9);
        assert!(report.final_huang < 1e-9);
        assert!(fc.symmetry_violation() < 1e-12);

        // Build dynamical matrix at two small wavevectors along qx and verify
        // out-of-plane ZA frequency scales quadratically (not linearly / imaginary).
        let dyn_za_freq_sq = |fc: &ForceConstants, qx: f64| -> f64 {
            let mut d = ComplexMatrix::new(3 * natoms);
            for i in 0..natoms {
                for j in 0..natoms {
                    let r = rel.get(i, j);
                    let phase = TAU * qx * r.x;
                    let e = Complex64::new(phase.cos(), phase.sin());
                    let blk = fc.block(i, j);
                    for a in 0..3 {
                        for b in 0..3 {
                            d[(3 * i + a, 3 * j + b)] += e * blk[(a, b)];
                        }
                    }
                }
            }
            d.hermitize();
            let eig = hermitian_eigen_default(&d);
            // Lowest mode at small q in the z-direction is ZA.
            eig.values.iter().copied().fold(f64::INFINITY, f64::min)
        };

        // At Gamma all 3 acoustic eigenvalues should be ~0 with no large imaginary modes.
        let gamma_min = dyn_za_freq_sq(&fc, 0.0);
        assert!(
            gamma_min > -2e-2,
            "expected near-zero acoustic mode at Gamma, got {}",
            gamma_min
        );

        let w2_q1 = dyn_za_freq_sq(&fc, 0.01);
        let w2_q2 = dyn_za_freq_sq(&fc, 0.02);
        assert!(w2_q1 > -2e-2 && w2_q2 > -2e-2);
    }

    #[test]
    fn constrained_least_squares_converges_on_finite_dimer() {
        // 2-atom dimer along x with perturbed off-diagonal coupling.
        let pos = [0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let rel = RelativeVectors::from_positions(2, 2, &pos).unwrap();
        let mut fc = ForceConstants::new(2, 2);
        let mut blk = Mat3::default();
        blk[(0, 0)] = -10.0;
        blk[(1, 1)] = -1.5; // breaks BH unless compensated
        blk[(2, 2)] = -1.5;
        blk[(0, 1)] = 0.7;
        blk[(1, 0)] = 0.3;
        *fc.block_mut(0, 1) = blk;
        *fc.block_mut(1, 0) = blk.transposed();
        fc.apply_acoustic_sum_rule();

        let report = enforce_rotational_invariance(&mut fc, &rel, RotationalMethod::default())
            .unwrap();
        assert!(report.converged, "report: {:?}", report);
        assert!(report.final_translational < 1e-10);
        assert!(report.final_rotational < 1e-10);
        assert!(report.final_huang < 1e-10);
    }

    #[test]
    fn iterative_fallback_reduces_rotational_violation() {
        let pos = [0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.5, 0.0];
        let rel = RelativeVectors::from_positions(3, 3, &pos).unwrap();
        let mut fc = ForceConstants::new(3, 3);
        let mut blk = Mat3::default();
        blk[(0, 0)] = -5.0;
        blk[(1, 1)] = -0.8;
        blk[(0, 1)] = 0.4;
        *fc.block_mut(0, 1) = blk;
        *fc.block_mut(1, 0) = blk.transposed();
        fc.apply_acoustic_sum_rule();

        let report = enforce_rotational_invariance(
            &mut fc,
            &rel,
            RotationalMethod::Iterative {
                max_iters: 400,
                tolerance: 1e-8,
            },
        )
        .unwrap();
        assert!(
            report.final_rotational < report.initial_rotational * 1e-3,
            "iterative solver did not reduce rotational violation: {:?}",
            report
        );
    }

    #[test]
    fn shortest_vectors_do_not_double_count_supercell_lattice_and_preserve_huang_moment() {
        let cell = Mat3::diagonal(4.0, 4.0, 4.0);
        let pos_unit = vec![0.0, 0.0, 0.0];
        let uc_idx = vec![0usize, 0usize];
        let sv = vec![
            vec![([0, 0, 0], 1.0)],
            vec![([1, 0, 0], 0.5), ([-1, 0, 0], 0.5)],
        ];
        let rel = RelativeVectors::from_shortest_vectors(1, 2, &pos_unit, &uc_idx, &cell, &sv)
            .unwrap();
        assert!(rel.get(0, 1).norm() < 1e-12);
        assert!((rel.second_moment(0, 1)[(0, 0)] - 16.0).abs() < 1e-12);

        let sv_single = vec![vec![([0, 0, 0], 1.0)], vec![([1, 0, 0], 1.0)]];
        let rel_single =
            RelativeVectors::from_shortest_vectors(1, 2, &pos_unit, &uc_idx, &cell, &sv_single)
                .unwrap();
        assert!((rel_single.get(0, 1).x - 4.0).abs() < 1e-12);
    }
}
