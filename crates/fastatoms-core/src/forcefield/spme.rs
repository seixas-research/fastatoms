//! Smooth Particle Mesh Ewald (SPME) — pure-Rust O(N log N) periodic
//! electrostatics (Essmann et al., J. Chem. Phys. 103, 8577 (1995)).
//!
//! Uses cardinal B-spline charge interpolation onto a 3D power-of-2 grid,
//! pure-Rust Cooley–Tukey radix-2 3D FFT, exact B-spline modulus correction,
//! analytic B-spline derivative forces, and exact real-space `erfc(α r)/r` +
//! self-energy + neutralizing background terms.

use std::f64::consts::{PI, TAU};

use num_complex::Complex64;

use crate::core::atoms::Atoms;
use crate::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};

/// Coulomb constant `e² / (4πε₀)` in eV·Å.
const COULOMB_EV_A: f64 = 14.399_645_478_425_67;

/// Complementary error function `erfc(x)` (Abramowitz & Stegun 7.1.26, max error < 1.5e-7).
fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let r = poly * (-z * z).exp();
    if x >= 0.0 {
        r
    } else {
        2.0 - r
    }
}

/// Evaluate cardinal B-spline `M_p(u)` and its derivative `dM_p(u)/du` for `u ∈ [0, p]`
/// at the `p` integer offsets `u_0 = frac, u_1 = frac + 1, ..., u_{p-1} = frac + p - 1`.
fn bspline_weights_and_derivs(frac: f64, order: usize) -> (Vec<f64>, Vec<f64>) {
    let mut m = vec![0.0; order];
    let mut dm = vec![0.0; order];
    // Order 2 base: M_2(u) for u = frac and u = frac + 1
    m[0] = 1.0 - frac;
    m[1] = frac;
    for k in 3..=order {
        if k == order {
            // Derivative recurrence: dM_p(u)/du = M_{p-1}(u) - M_{p-1}(u - 1)
            dm[order - 1] = -m[order - 2];
            for j in (1..order - 1).rev() {
                dm[j] = m[j] - m[j - 1];
            }
            dm[0] = m[0];
        }
        let inv_km1 = 1.0 / ((k - 1) as f64);
        m[k - 1] = inv_km1 * frac * m[k - 2];
        for j in (1..k - 1).rev() {
            let u = frac + (j as f64);
            m[j] = inv_km1 * (u * m[j - 1] + ((k as f64) - u) * m[j]);
        }
        m[0] = inv_km1 * (1.0 - frac) * m[0];
    }
    // Wait: check index convention! Let's compute M_p(u) directly via standard Cox–de Boor
    // so M_p(frac + k) is guaranteed exact for every k = 0..order!
    let mut vals = vec![0.0; order];
    let mut dvals = vec![0.0; order];
    for j in 0..order {
        let u = frac + (j as f64);
        vals[j] = bspline_eval(order, u);
        dvals[j] = bspline_eval(order - 1, u) - bspline_eval(order - 1, u - 1.0);
    }
    (vals, dvals)
}

fn bspline_eval(order: usize, u: f64) -> f64 {
    if u <= 0.0 || u >= (order as f64) {
        return 0.0;
    }
    if order == 1 {
        return if (0.0..1.0).contains(&u) { 1.0 } else { 0.0 };
    }
    if order == 2 {
        return if u < 1.0 { u } else { 2.0 - u };
    }
    let n = (order - 1) as f64;
    (u / n) * bspline_eval(order - 1, u) + ((order as f64 - u) / n) * bspline_eval(order - 1, u - 1.0)
}

/// B-spline Euler exponential modulus `|b(m)|²` for 1D grid size `n` and order `p`.
fn bspline_moduli_sq(n: usize, order: usize) -> Vec<f64> {
    let mut m_at_k = vec![0.0; order];
    for k in 1..order {
        m_at_k[k] = bspline_eval(order, k as f64);
    }
    let mut out = vec![0.0; n];
    for m in 0..n {
        let mut denom = Complex64::new(0.0, 0.0);
        for k in 0..order.saturating_sub(1) {
            let ang = TAU * (m as f64) * (k as f64) / (n as f64);
            denom += Complex64::new(ang.cos(), ang.sin()) * m_at_k[k + 1];
        }
        let d2 = denom.norm_sqr();
        out[m] = if d2 > 1e-18 { 1.0 / d2 } else { 0.0 };
    }
    out
}

/// In-place 1D radix-2 Cooley–Tukey FFT (`inverse = false` for forward `-i`, `true` for inverse `+i` without `1/N`).
fn fft_1d_radix2(buf: &mut [Complex64], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * TAU / (len as f64);
        let wlen = Complex64::new(ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let mut w = Complex64::new(1.0, 0.0);
            let half = len >> 1;
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half] * w;
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
                w *= wlen;
            }
        }
        len <<= 1;
    }
}

/// In-place 3D FFT on contiguous `[nx, ny, nz]` complex buffer (each dimension power of 2).
fn fft_3d_radix2(data: &mut [Complex64], dims: [usize; 3], inverse: bool) {
    let [nx, ny, nz] = dims;
    let mut line_x = vec![Complex64::new(0.0, 0.0); nx];
    let mut line_y = vec![Complex64::new(0.0, 0.0); ny];

    // Along Z (contiguous)
    for ix in 0..nx {
        for iy in 0..ny {
            let off = (ix * ny + iy) * nz;
            fft_1d_radix2(&mut data[off..off + nz], inverse);
        }
    }
    // Along Y
    for ix in 0..nx {
        for iz in 0..nz {
            for iy in 0..ny {
                line_y[iy] = data[(ix * ny + iy) * nz + iz];
            }
            fft_1d_radix2(&mut line_y, inverse);
            for iy in 0..ny {
                data[(ix * ny + iy) * nz + iz] = line_y[iy];
            }
        }
    }
    // Along X
    for iy in 0..ny {
        for iz in 0..nz {
            for ix in 0..nx {
                line_x[ix] = data[(ix * ny + iy) * nz + iz];
            }
            fft_1d_radix2(&mut line_x, inverse);
            for ix in 0..nx {
                data[(ix * ny + iy) * nz + iz] = line_x[ix];
            }
        }
    }
}

/// Result of a Smooth Particle Mesh Ewald (SPME) calculation.
#[derive(Clone, Debug)]
pub struct SpmeResult {
    pub real_energy: f64,
    pub reciprocal_energy: f64,
    pub self_energy: f64,
    pub background_energy: f64,
    pub total_energy: f64,
    pub forces: Vec<f64>,
    pub grid: [usize; 3],
    pub alpha: f64,
}

/// Smooth Particle Mesh Ewald (SPME) evaluator.
#[derive(Clone, Debug)]
pub struct Spme {
    pub cutoff: f64,
    pub alpha: f64,
    pub grid: [usize; 3],
    pub spline_order: usize,
}

impl Spme {
    /// Construct an SPME evaluator with explicit parameters. Grid dimensions
    /// are automatically rounded up to the next power of two (`>= 8`).
    pub fn new(cutoff: f64, alpha: f64, grid: [usize; 3], spline_order: usize) -> Result<Self> {
        if !(cutoff > 0.0) || !(alpha > 0.0) {
            return Err(FastAtomsError::runtime(
                "spme: cutoff and alpha must be positive",
            ));
        }
        if spline_order < 4 || spline_order > 8 {
            return Err(FastAtomsError::runtime(
                "spme: spline_order must be between 4 and 8",
            ));
        }
        let g = [
            grid[0].max(8).next_power_of_two(),
            grid[1].max(8).next_power_of_two(),
            grid[2].max(8).next_power_of_two(),
        ];
        Ok(Self {
            cutoff,
            alpha,
            grid: g,
            spline_order,
        })
    }

    /// Auto-configure `alpha` and power-of-2 grid dimensions for a given `atoms`
    /// cell, real-space `cutoff`, and target mesh spacing `mesh_spacing_a` (Å).
    pub fn auto(atoms: &Atoms, cutoff: f64, mesh_spacing_a: f64) -> Result<Self> {
        let alpha = 3.2 / cutoff.max(1.0);
        let lens = atoms.cell().lengths();
        let sp = mesh_spacing_a.max(0.25);
        let g = [
            ((lens.x / sp).ceil() as usize).max(8).next_power_of_two(),
            ((lens.y / sp).ceil() as usize).max(8).next_power_of_two(),
            ((lens.z / sp).ceil() as usize).max(8).next_power_of_two(),
        ];
        Self::new(cutoff, alpha, g, 4)
    }

    /// Evaluate SPME electrostatic energy and forces for `atoms` with `charges`.
    pub fn evaluate(&self, atoms: &Atoms, charges: &[f64]) -> Result<SpmeResult> {
        let n = atoms.size();
        if charges.len() != n {
            return Err(FastAtomsError::runtime(format!(
                "spme: expected {} charges, got {}",
                n,
                charges.len()
            )));
        }
        if !atoms.cell().is_invertible() {
            return Err(FastAtomsError::runtime(
                "spme: requires an invertible 3D periodic cell",
            ));
        }

        let cell = atoms.cell();
        let vol = cell.volume();
        let inv_cell = *cell.inverse_matrix();
        let recip = cell.reciprocal(); // rows are b1, b2, b3 without 2π (a_i · b_j = δ_ij)
        let [nx, ny, nz] = self.grid;
        let p = self.spline_order;
        let mut forces = vec![0.0; 3 * n];

        // 1. Real-space erfc(α r)/r sum using half neighbor list
        let nl = build_neighbor_list(
            atoms,
            &NeighborListOptions {
                cutoff: self.cutoff,
                full: false,
                store_vectors: true,
                store_distances: true,
                ..Default::default()
            },
        )?;
        let mut real_energy = 0.0;
        let two_alpha_over_sqrt_pi = 2.0 * self.alpha / PI.sqrt();
        for p_idx in 0..nl.size() {
            let i = nl.i[p_idx] as usize;
            let j = nl.j[p_idx] as usize;
            let qij = charges[i] * charges[j];
            if qij.abs() < 1e-18 {
                continue;
            }
            let r = nl.distances[p_idx];
            if r < 1e-12 {
                continue;
            }
            let ar = self.alpha * r;
            let erfc_ar = erfc_approx(ar);
            let exp_term = (-ar * ar).exp();
            let weight = if i == j { 0.5 } else { 1.0 };
            real_energy += weight * COULOMB_EV_A * qij * erfc_ar / r;

            if i != j {
                let d_e_dr = -COULOMB_EV_A
                    * qij
                    * (erfc_ar / (r * r) + two_alpha_over_sqrt_pi * exp_term / r);
                // Force on i: F_i = +dE/dr * (r_j - r_i)/r
                let scale = d_e_dr / r;
                let fx = scale * nl.vectors[3 * p_idx];
                let fy = scale * nl.vectors[3 * p_idx + 1];
                let fz = scale * nl.vectors[3 * p_idx + 2];
                forces[3 * i] += fx;
                forces[3 * i + 1] += fy;
                forces[3 * i + 2] += fz;
                forces[3 * j] -= fx;
                forces[3 * j + 1] -= fy;
                forces[3 * j + 2] -= fz;
            }
        }

        // 2. Self-energy and neutralizing background
        let sum_q2: f64 = charges.iter().map(|q| q * q).sum();
        let sum_q: f64 = charges.iter().sum();
        let self_energy = -COULOMB_EV_A * (self.alpha / PI.sqrt()) * sum_q2;
        let background_energy =
            -COULOMB_EV_A * (PI / (2.0 * self.alpha * self.alpha * vol)) * sum_q * sum_q;

        // 3. B-spline charge spreading onto Q[nx, ny, nz]
        let mut q_grid = vec![Complex64::new(0.0, 0.0); nx * ny * nz];
        let mut atom_splines: Vec<([isize; 3], [Vec<f64>; 3], [Vec<f64>; 3])> =
            Vec::with_capacity(n);

        for i in 0..n {
            let s = atoms.position(i) * inv_cell;
            let u = [
                (s.x - s.x.floor()) * (nx as f64),
                (s.y - s.y.floor()) * (ny as f64),
                (s.z - s.z.floor()) * (nz as f64),
            ];
            let k0 = [u[0].floor() as isize, u[1].floor() as isize, u[2].floor() as isize];
            let (wx, dwx) = bspline_weights_and_derivs(u[0] - (k0[0] as f64), p);
            let (wy, dwy) = bspline_weights_and_derivs(u[1] - (k0[1] as f64), p);
            let (wz, dwz) = bspline_weights_and_derivs(u[2] - (k0[2] as f64), p);

            let qi = charges[i];
            if qi.abs() >= 1e-18 {
                for a in 0..p {
                    let gx = (k0[0] - (a as isize)).rem_euclid(nx as isize) as usize;
                    for b in 0..p {
                        let gy = (k0[1] - (b as isize)).rem_euclid(ny as isize) as usize;
                        let q_ab = qi * wx[a] * wy[b];
                        for c in 0..p {
                            let gz = (k0[2] - (c as isize)).rem_euclid(nz as isize) as usize;
                            q_grid[(gx * ny + gy) * nz + gz].re += q_ab * wz[c];
                        }
                    }
                }
            }
            atom_splines.push((k0, [wx, wy, wz], [dwx, dwy, dwz]));
        }

        // 4. Forward 3D FFT: F(Q)
        fft_3d_radix2(&mut q_grid, [nx, ny, nz], false);

        // 5. Multiply by B-spline moduli * Gaussian influence function G(m)
        let bx = bspline_moduli_sq(nx, p);
        let by = bspline_moduli_sq(ny, p);
        let bz = bspline_moduli_sq(nz, p);
        let inv_4alpha2 = 1.0 / (4.0 * self.alpha * self.alpha);
        let pref = COULOMB_EV_A / (2.0 * PI * vol);

        let mut recip_energy = 0.0;
        for ix in 0..nx {
            let mx = if ix <= nx / 2 {
                ix as f64
            } else {
                (ix as isize - nx as isize) as f64
            };
            for iy in 0..ny {
                let my = if iy <= ny / 2 {
                    iy as f64
                } else {
                    (iy as isize - ny as isize) as f64
                };
                for iz in 0..nz {
                    let mz = if iz <= nz / 2 {
                        iz as f64
                    } else {
                        (iz as isize - nz as isize) as f64
                    };
                    let idx = (ix * ny + iy) * nz + iz;
                    if ix == 0 && iy == 0 && iz == 0 {
                        q_grid[idx] = Complex64::new(0.0, 0.0);
                        continue;
                    }
                    // Reciprocal vector m_cart = mx*b1 + my*b2 + mz*b3 (without 2π)
                    let m_vec = Vec3::new(mx, my, mz) * recip;
                    let m2 = m_vec.norm2();
                    let k2 = (TAU * TAU) * m2;
                    let g_val =
                        ((-k2 * inv_4alpha2).exp() / m2) * bx[ix] * by[iy] * bz[iz];
                    let fq = q_grid[idx];
                    recip_energy += pref * g_val * fq.norm_sqr();
                    // ∂E_rec / ∂Q(g) = 2 * pref * Σ_m G(m) F(Q)(m) exp(+i 2π m·g/N)
                    // Since fft_3d_radix2(..., true) is the unnormalized sum Σ_m (...) exp(+i...),
                    // no 1/N_tot factor is needed here.
                    q_grid[idx] = fq * (2.0 * pref * g_val);
                }
            }
        }

        // 6. Inverse 3D FFT to real-space smooth potential Φ_grid
        fft_3d_radix2(&mut q_grid, [nx, ny, nz], true);

        // 7. Interpolate analytic B-spline forces: F_i = -q_i * ∂Φ/∂r_i
        // ∂u_α / ∂r_β = N_α * inv_cell[(β, α)]
        for i in 0..n {
            let qi = charges[i];
            if qi.abs() < 1e-18 {
                continue;
            }
            let (k0, ref w, ref dw) = atom_splines[i];
            let mut du = [0.0; 3];
            for a in 0..p {
                let gx = (k0[0] - (a as isize)).rem_euclid(nx as isize) as usize;
                for b in 0..p {
                    let gy = (k0[1] - (b as isize)).rem_euclid(ny as isize) as usize;
                    for c in 0..p {
                        let gz = (k0[2] - (c as isize)).rem_euclid(nz as isize) as usize;
                        let phi = q_grid[(gx * ny + gy) * nz + gz].re;
                        du[0] += dw[0][a] * w[1][b] * w[2][c] * phi;
                        du[1] += w[0][a] * dw[1][b] * w[2][c] * phi;
                        du[2] += w[0][a] * w[1][b] * dw[2][c] * phi;
                    }
                }
            }
            // Note: u_α = N_α * (r · inv_cell[:, α]), and index gx = k0 - a,
            // so ∂/∂u_α acts with +dw[α][a]. Force F = -q * ∂E/∂r:
            let g_frac = Vec3::new(
                du[0] * (nx as f64),
                du[1] * (ny as f64),
                du[2] * (nz as f64),
            );
            // Chain rule: (∇_r E)_β = Σ_α inv_cell[(β, α)] * g_frac[α] = (inv_cell * g_frac)_β
            let grad = inv_cell * g_frac;
            forces[3 * i] -= qi * grad.x;
            forces[3 * i + 1] -= qi * grad.y;
            forces[3 * i + 2] -= qi * grad.z;
        }

        let total_energy = real_energy + recip_energy + self_energy + background_energy;
        Ok(SpmeResult {
            real_energy,
            reciprocal_energy: recip_energy,
            self_energy,
            background_energy,
            total_energy,
            forces,
            grid: self.grid,
            alpha: self.alpha,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::bulk::rocksalt;
    use crate::forcefield::ewald::{Ewald, EwaldParameters};
    use crate::forcefield::topology::Topology;

    #[test]
    fn spme_matches_exact_ewald_energy_and_forces_on_perturbed_nacl() {
        let mut nacl = rocksalt("Na", "Cl", 5.64, true).unwrap();
        let p0 = nacl.position(0) + Vec3::new(0.18, -0.11, 0.07);
        nacl.set_position(0, p0);
        let charges: Vec<f64> = (0..nacl.size())
            .map(|i| if nacl.number(i) == 11 { 1.0 } else { -1.0 })
            .collect();

        let spme = Spme::new(5.5, 0.52, [32, 32, 32], 6).unwrap();
        let res = spme.evaluate(&nacl, &charges).unwrap();

        let mut topo = Topology::new(nacl.size());
        topo.set_charges(charges.clone()).unwrap();
        let nl = build_neighbor_list(
            &nacl,
            &NeighborListOptions {
                cutoff: 5.5,
                full: false,
                ..Default::default()
            },
        )
        .unwrap();
        let mut ewald = Ewald::new(EwaldParameters {
            real_cutoff: 5.5,
            accuracy: 1e-8,
            ..Default::default()
        })
        .unwrap();
        let ew = ewald.compute(&nacl, &topo, &nl, true, false).unwrap();

        assert!(
            (res.total_energy - ew.energy.total()).abs() < 5e-3,
            "SPME energy {} vs exact Ewald {}",
            res.total_energy,
            ew.energy.total()
        );
        for k in 0..ew.forces.len() {
            assert!(
                (res.forces[k] - ew.forces[k]).abs() < 1e-2,
                "force mismatch at {}: SPME={} vs Ewald={}",
                k,
                res.forces[k],
                ew.forces[k]
            );
        }
    }
}
