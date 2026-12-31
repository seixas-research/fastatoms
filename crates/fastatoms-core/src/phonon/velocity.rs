//! Analytical phonon group velocities via Hellmann-Feynman differentiation of
//! the dynamical matrix `D(q)`.

use std::f64::consts::TAU;

use num_complex::Complex64;

use crate::core::units;
use crate::core::vec3::Vec3;
use crate::error::Result;
use crate::phonon::eigen::ComplexMatrix;
use crate::phonon::phonons::Phonons;

#[inline]
fn internal_to_thz() -> f64 {
    units::fs * 1000.0 / TAU
}

/// Compute the analytical gradient `∂D(q)/∂q_γ` (in `eV / (Å · amu)` with
/// `q` in fractional reciprocal coordinates converted via the cell lattice
/// vectors) for `γ ∈ {x, y, z}` in Cartesian coordinates.
///
/// The resulting group velocities from [`compute_group_velocities`] are in
/// `Å · THz` (multiply by `100.0` for `m/s`).
pub fn dynamical_matrix_gradient(phonons: &Phonons, q_frac: &Vec3) -> Result<[ComplexMatrix; 3]> {
    let constants = phonons.force_constants()?;
    let supercell = phonons.supercell();
    let natoms = supercell.unit_cell_size;
    let total = supercell.size();
    let masses = phonons.unit_cell().masses();
    let cell_mat = *phonons.unit_cell().cell().matrix();
    let b0 = cell_mat.row(0);
    let b1 = cell_mat.row(1);
    let b2 = cell_mat.row(2);
    let shortest = phonons.shortest_vectors_ref();

    let mut grads = [
        ComplexMatrix::new(3 * natoms),
        ComplexMatrix::new(3 * natoms),
        ComplexMatrix::new(3 * natoms),
    ];

    for a in 0..natoms {
        for j in 0..total {
            let b = supercell.unit_cell_index[j];
            let mass_factor = 1.0 / (masses[a] * masses[b]).sqrt();
            let block = constants.block(a, j);

            let mut dphase = [
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
            ];
            for &(lattice, weight) in &shortest[a * total + j] {
                let angle = TAU
                    * (q_frac.x * lattice[0] as f64
                        + q_frac.y * lattice[1] as f64
                        + q_frac.z * lattice[2] as f64);
                let i_exp = Complex64::new(-angle.sin(), angle.cos()); // i * exp(i * angle)
                let r_vec =
                    b0 * (lattice[0] as f64) + b1 * (lattice[1] as f64) + b2 * (lattice[2] as f64);
                dphase[0] += weight * r_vec.x * i_exp;
                dphase[1] += weight * r_vec.y * i_exp;
                dphase[2] += weight * r_vec.z * i_exp;
            }

            for alpha in 0..3 {
                for beta in 0..3 {
                    let val = block[(alpha, beta)] * mass_factor;
                    for gamma in 0..3 {
                        grads[gamma][(3 * a + alpha, 3 * b + beta)] += val * dphase[gamma];
                    }
                }
            }
        }
    }

    for g in &mut grads {
        g.hermitize();
    }
    Ok(grads)
}

/// Full Hermitian phonon velocity operator matrix `V_γ(q, ν, ν')` in
/// `Å · THz` (multiply by `100.0` for `m/s`) for Cartesian directions
/// `γ ∈ {x, y, z}`.
#[derive(Clone, Debug)]
pub struct VelocityMatrix {
    pub data: [ComplexMatrix; 3],
}

impl VelocityMatrix {
    #[inline]
    pub fn dim(&self) -> usize {
        self.data[0].size()
    }

    #[inline]
    pub fn get(&self, gamma: usize, nu: usize, nu_prime: usize) -> Complex64 {
        self.data[gamma][(nu, nu_prime)]
    }

    /// Extract the diagonal group velocities `v_g(q, ν) = Re[V(q, ν, ν)]`.
    pub fn diagonal(&self) -> Vec<Vec3> {
        let n = self.dim();
        let mut out = vec![Vec3::default(); n];
        for band in 0..n {
            out[band] = Vec3::new(
                self.data[0][(band, band)].re,
                self.data[1][(band, band)].re,
                self.data[2][(band, band)].re,
            );
        }
        out
    }

    /// Check that all three Cartesian velocity operator matrices are Hermitian
    /// within `tol`.
    pub fn is_hermitian(&self, tol: f64) -> bool {
        let n = self.dim();
        for g in 0..3 {
            for r in 0..n {
                for c in r..n {
                    let diff = (self.data[g][(r, c)] - self.data[g][(c, r)].conj()).norm();
                    if diff > tol {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// Compute the full Hermitian phonon velocity operator matrix `V_γ(q, ν, ν')`
/// in `Å · THz` (multiply by `100.0` for `m/s`).
///
/// The diagonal entries `V_γ(q, ν, ν)` recover the standard Hellmann–Feynman
/// group velocities `v_{g,γ}(q, ν)`. Off-diagonal entries (`ν ≠ ν'`) drive
/// Wigner inter-band coherent heat transport `κ_c`.
///
/// Any pair involving a mode with `|freq| < 1e-4` THz (e.g., acoustic modes at
/// `Γ`) is zeroed to avoid division by zero.
pub fn compute_velocity_matrix(phonons: &Phonons, q_frac: &Vec3) -> Result<VelocityMatrix> {
    let modes = phonons.modes(q_frac)?;
    let grads = dynamical_matrix_gradient(phonons, q_frac)?;
    let n = modes.frequencies.len();
    let eigs = modes.eigenvectors.data();
    let conv2 = internal_to_thz() * internal_to_thz();

    let mut out = [
        ComplexMatrix::new(n),
        ComplexMatrix::new(n),
        ComplexMatrix::new(n),
    ];
    let mut tmp = vec![Complex64::new(0.0, 0.0); n * n];

    for gamma in 0..3 {
        let gmat = grads[gamma].data();
        // tmp = gmat * E  (O(n^3))
        for row in 0..n {
            for col in 0..n {
                let mut acc = Complex64::new(0.0, 0.0);
                for k in 0..n {
                    acc += gmat[row * n + k] * eigs[k * n + col];
                }
                tmp[row * n + col] = acc;
            }
        }
        // Gauge-consistent D-type Wigner velocity operator (Simoncelli, Marzari, Mauri 2022):
        //   ⟨ν|∂D^D/∂k_γ|ν'⟩ = ⟨ν|∂D^C/∂k_γ|ν'⟩ + i (λ_ν - λ_{ν'}) ⟨ν|τ̂_γ|ν'⟩
        // On the diagonal (ν = ν'), λ_ν - λ_ν = 0, so diagonal group velocities are unchanged;
        // off-diagonal elements become strictly invariant under lattice-vector basis shifts.
        let uc = phonons.unit_cell();
        let nat = uc.size();
        for nu in 0..n {
            let f_nu = modes.frequencies[nu];
            if f_nu.abs() < 1e-4 {
                continue;
            }
            let lam_nu = modes.squared_frequencies[nu];
            for nup in 0..n {
                let f_nup = modes.frequencies[nup];
                if f_nup.abs() < 1e-4 {
                    continue;
                }
                let f_sum = f_nu + f_nup;
                if f_sum.abs() < 1e-4 {
                    continue;
                }
                let mut acc = Complex64::new(0.0, 0.0);
                for row in 0..n {
                    acc += eigs[row * n + nu].conj() * tmp[row * n + nup];
                }
                if nu != nup {
                    let lam_nup = modes.squared_frequencies[nup];
                    let mut tau_elem = Complex64::new(0.0, 0.0);
                    for kappa in 0..nat {
                        let tau_g = uc.position(kappa)[gamma];
                        for alpha in 0..3 {
                            let idx = 3 * kappa + alpha;
                            tau_elem += eigs[idx * n + nu].conj() * eigs[idx * n + nup] * tau_g;
                        }
                    }
                    // +i * (λ_ν - λ_{ν'}) * ⟨ν|τ̂_γ|ν'⟩
                    let corr = Complex64::new(0.0, lam_nu - lam_nup) * tau_elem;
                    acc += corr;
                }
                out[gamma][(nu, nup)] = acc * (TAU * conv2 / f_sum);
            }
        }
        out[gamma].hermitize();
    }

    Ok(VelocityMatrix { data: out })
}

/// Compute phonon group velocities `v_g(q, ν) = ∇_q ω(q, ν) / (2π)` in
/// `Å · THz` (multiply by `100.0` to obtain `m/s`).
///
/// Modes with `|freq| < 1e-4` THz return a zero vector to avoid division by
/// zero at the `Γ` acoustic modes.
pub fn compute_group_velocities(phonons: &Phonons, q_frac: &Vec3) -> Result<Vec<Vec3>> {
    Ok(compute_velocity_matrix(phonons, q_frac)?.diagonal())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculators::{Calculator, LennardJonesCalculator};
    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::vec3::Mat3;
    use crate::io::parameters::Value;
    use std::sync::{Arc, Mutex};

    #[test]
    fn analytical_group_velocity_matches_finite_difference() {
        // Primitive FCC Ar (a = 5.26 Å, nearest-neighbor distance ~3.72 Å < cutoff 8.5 Å)
        // so that forces, frequencies, and group velocities are strictly non-zero.
        let a = 5.26;
        let half = 0.5 * a;
        let fcc_cell = Cell::new(
            Mat3::new(0.0, half, half, half, 0.0, half, half, half, 0.0),
            [true, true, true],
        );
        let ar = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], fcc_cell).unwrap();
        let mut params = Value::empty_map();
        params
            .insert(
                "supercell".to_string(),
                Value::List(vec![Value::Int(2), Value::Int(2), Value::Int(2)]),
            )
            .unwrap();
        params
            .insert("displacement".to_string(), Value::Float(0.01))
            .unwrap();
        let mut ph = Phonons::new(ar, params).unwrap();

        let mut lj_params = Value::empty_map();
        lj_params
            .insert("epsilon".to_string(), Value::Float(0.0103))
            .unwrap();
        lj_params
            .insert("sigma".to_string(), Value::Float(3.40))
            .unwrap();
        lj_params
            .insert("cutoff".to_string(), Value::Float(8.5))
            .unwrap();
        let calc: Arc<Mutex<dyn Calculator>> =
            Arc::new(Mutex::new(LennardJonesCalculator::new(lj_params).unwrap()));
        ph.run(Some(calc)).unwrap();

        // q along [100] in Cartesian space corresponds to fractional (0.0, 0.25, 0.25) in primitive FCC.
        let q = Vec3::new(0.0, 0.25, 0.25);
        let vg = compute_group_velocities(&ph, &q).unwrap();
        assert_eq!(vg.len(), 3);

        // Non-vacuous check: longitudinal mode at q must have positive frequency & group velocity.
        let f0 = ph.frequencies(&q).unwrap();
        assert!(
            f0[2] > 0.5,
            "expected non-zero phonon frequency, got {} THz",
            f0[2]
        );
        assert!(
            vg[2].x.abs() > 1.0,
            "expected non-zero group velocity, got {} Å·THz",
            vg[2].x
        );

        // Central finite difference of ω(k) = 2π ν(k) w.r.t. Cartesian k_x [rad/Å]:
        // δk_x in rad/Å corresponds to δq_frac = (δk_x / 2π) * cell_row_x = δk_frac along b^{-1}.
        let dk_cart = 1e-5; // rad/Å
        let dq_frac = Vec3::new(dk_cart / TAU, 0.0, 0.0) * *ph.unit_cell().cell().matrix();
        let fp = ph.frequencies(&(q + dq_frac)).unwrap();
        let fm = ph.frequencies(&(q - dq_frac)).unwrap();
        let fd_x = TAU * (fp[2] - fm[2]) / (2.0 * dk_cart);
        let rel_err = (vg[2].x - fd_x).abs() / fd_x.abs();
        assert!(
            rel_err < 1e-6,
            "analytic vg_x={} vs finite-diff={} (rel_err={})",
            vg[2].x,
            fd_x,
            rel_err
        );

        let vmat = compute_velocity_matrix(&ph, &q).unwrap();
        assert!(vmat.is_hermitian(1e-12));
        let diag = vmat.diagonal();
        for b in 0..3 {
            assert!((diag[b] - vg[b]).norm() < 1e-12);
        }
    }
}
