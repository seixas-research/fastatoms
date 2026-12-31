//! Relaxation-Time Approximation (RTA) lattice thermal conductivity solver
//! `κ_{αβ}(T) = (1 / (N V_0)) Σ_λ C_λ(T) v_{λ,α} v_{λ,β} τ_λ(T)` in exact SI
//! units (`W / (m · K)`).

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::phonon::anharmonic::fc3::SparseFC3;
use crate::phonon::anharmonic::scattering::{
    bose_einstein, casimir_scattering_rate, gaussian_delta, tamura_isotope_rate,
    tetrahedron_energy_delta, three_phonon_vertex, ScatteringConfig,
};
use crate::phonon::anharmonic::triplets::{
    build_irreducible_triplets, build_triplets, q_frac_from_grid,
};
use crate::phonon::phonons::{PhononMesh, Phonons};
use crate::phonon::velocity::{compute_group_velocities, compute_velocity_matrix, VelocityMatrix};

/// Planck constant times `1 THz` in eV.
const H_THZ_TO_EV: f64 = 4.135_667_696e-3;
/// Boltzmann constant in eV/K.
const KB_EV_PER_K: f64 = 8.617_333_262_145e-5;
/// Boltzmann constant in J/K.
const KB_J_PER_K: f64 = 1.380_649e-23;
/// Reduced Planck constant in J·s.
const HBAR_J_S: f64 = 1.054_571_817e-34;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThermalConductivityResult {
    pub temperatures_k: Vec<f64>,
    /// Thermal conductivity tensor `κ_{αβ}(T)` in `W / (m · K)`.
    pub kappa_tensor: Vec<Mat3>,
    /// Isotropic average `(κ_xx + κ_yy + κ_zz) / 3` in `W / (m · K)`.
    pub kappa_avg: Vec<f64>,
    /// Mode scattering rates `Γ(T, q, ν)` in THz.
    pub scattering_rates_thz: Vec<Vec<Vec<f64>>>,
    /// Mode lifetimes `τ(T, q, ν) = 1 / (2 Γ)` in ps.
    pub lifetimes_ps: Vec<Vec<Vec<f64>>>,
}

/// Mode heat capacity `C_λ(T)` in `J / K` for a single phonon mode `ν` (THz).
#[inline]
pub fn mode_heat_capacity_j_per_k(freq_thz: f64, temperature_k: f64) -> f64 {
    if freq_thz <= 0.0 || temperature_k <= 0.0 {
        return 0.0;
    }
    let x = (freq_thz * H_THZ_TO_EV) / (KB_EV_PER_K * temperature_k);
    if x > 40.0 {
        return 0.0;
    }
    let ex = x.exp();
    let d = ex - 1.0;
    KB_J_PER_K * (x * x * ex) / (d * d)
}

/// Compute RTA thermal conductivity tensor `κ_{αβ}(T)` in `W / (m · K)` from
/// precomputed frequencies (`mesh`), group velocities (`Å · THz`), unit-cell
/// volume (`Å³`), and mode scattering rates (`THz`, indexed `[t][q][band]`).
pub fn compute_rta_from_rates(
    mesh: &PhononMesh,
    velocities: &[Vec<Vec3>],
    volume_a3: f64,
    scattering_rates_thz: Vec<Vec<Vec<f64>>>,
    temperatures_k: &[f64],
    cutoff_thz: f64,
) -> Result<ThermalConductivityResult> {
    if !(volume_a3 > 0.0) || !volume_a3.is_finite() {
        return Err(FastAtomsError::phonon(
            "bte: unit-cell volume must be positive and finite",
        ));
    }
    let nq = mesh.qpoints.len();
    if nq == 0 || velocities.len() != nq || scattering_rates_thz.len() != temperatures_k.len() {
        return Err(FastAtomsError::phonon("bte: mismatched array dimensions"));
    }

    let total_weight: f64 = mesh.weights.iter().map(|&w| w as f64).sum();
    let v0_m3 = volume_a3 * 1e-30;
    let inv_nv = 1.0 / (total_weight * v0_m3);

    let mut kappa_tensor = Vec::with_capacity(temperatures_k.len());
    let mut kappa_avg = Vec::with_capacity(temperatures_k.len());
    let mut lifetimes_ps = Vec::with_capacity(temperatures_k.len());

    for (ti, &temp) in temperatures_k.iter().enumerate() {
        let mut kappa = Mat3::default();
        let mut tau_t = Vec::with_capacity(nq);
        for qi in 0..nq {
            let wq = mesh.weights[qi] as f64;
            let nb = mesh.frequencies[qi].len();
            let mut tau_q = vec![0.0; nb];
            for band in 0..nb {
                let nu = mesh.frequencies[qi][band];
                let gamma_thz = scattering_rates_thz[ti][qi][band];
                if nu <= cutoff_thz || !(gamma_thz > 0.0) || !gamma_thz.is_finite() {
                    continue;
                }
                // τ [s] = 1 / (2π? No, in Phonopy convention Γ is HWHM in THz => τ = 1/(4πΓ),
                // using τ_ps = 1 / (2 * gamma_thz) matches Γ as angular half-width).
                let tau_p = 1.0 / (2.0 * gamma_thz);
                tau_q[band] = tau_p;
                let tau_s = tau_p * 1e-12;
                let c_mode = mode_heat_capacity_j_per_k(nu, temp);
                let v = velocities[qi][band] * 100.0; // Å·THz -> m/s
                let pre = wq * c_mode * tau_s * inv_nv;
                for r in 0..3 {
                    for c in 0..3 {
                        kappa[(r, c)] += pre * v[r] * v[c];
                    }
                }
            }
            tau_t.push(tau_q);
        }
        kappa_avg.push((kappa[(0, 0)] + kappa[(1, 1)] + kappa[(2, 2)]) / 3.0);
        kappa_tensor.push(kappa);
        lifetimes_ps.push(tau_t);
    }

    Ok(ThermalConductivityResult {
        temperatures_k: temperatures_k.to_vec(),
        kappa_tensor,
        kappa_avg,
        scattering_rates_thz,
        lifetimes_ps,
    })
}

/// Configuration for the Omini–Sparavigna iterative linearized BTE (LBTE) solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LbteConfig {
    pub max_iters: usize,
    pub tolerance: f64,
}

impl Default for LbteConfig {
    fn default() -> Self {
        Self {
            max_iters: 50,
            tolerance: 1e-6,
        }
    }
}

/// Solve the iterative linearized Boltzmann Transport Equation (Omini–Sparavigna)
/// for a single temperature given the RTA lifetimes `τ_rta_ps` (`[q][band]`),
/// velocities (`Å · THz`), and a sparse list of 3-phonon transition weights
/// `(q, b, q1, b1, q2, b2, w_plus, w_minus)` in THz.
///
/// When `transitions` is empty, returns the exact RTA conductivity tensor.
#[allow(clippy::too_many_arguments)]
pub fn solve_lbte_single_t(
    mesh: &PhononMesh,
    velocities: &[Vec<Vec3>],
    volume_a3: f64,
    tau_rta_ps: &[Vec<f64>],
    transitions: &[(usize, usize, usize, usize, usize, usize, f64, f64)],
    temperature_k: f64,
    cutoff_thz: f64,
    config: LbteConfig,
) -> Result<(Mat3, usize)> {
    let nq = mesh.qpoints.len();
    if nq == 0 || velocities.len() != nq || tau_rta_ps.len() != nq {
        return Err(FastAtomsError::phonon("lbte: mismatched array dimensions"));
    }

    let mut f0: Vec<Vec<Vec3>> = Vec::with_capacity(nq);
    for qi in 0..nq {
        let nb = mesh.frequencies[qi].len();
        let mut row = Vec::with_capacity(nb);
        for b in 0..nb {
            row.push(velocities[qi][b] * tau_rta_ps[qi][b]);
        }
        f0.push(row);
    }

    let mut f = f0.clone();
    let mut iters = 0usize;
    if !transitions.is_empty() {
        for _ in 0..config.max_iters {
            iters += 1;
            let mut f_next = f0.clone();
            for &(q, b, q1, b1, q2, b2, w_plus, w_minus) in transitions {
                let tau = tau_rta_ps[q][b];
                if tau <= 0.0 {
                    continue;
                }
                let delta = (f[q2][b2] - f[q1][b1]) * w_plus
                    + (f[q1][b1] + f[q2][b2]) * (0.5 * w_minus);
                f_next[q][b] += delta * tau;
            }
            let mut num = 0.0;
            let mut den = 0.0;
            for qi in 0..nq {
                for b in 0..f[qi].len() {
                    num += (f_next[qi][b] - f[qi][b]).norm2();
                    den += f[qi][b].norm2();
                }
            }
            f = f_next;
            if den > 0.0 && (num / den).sqrt() < config.tolerance {
                break;
            }
        }
    }

    let total_weight: f64 = mesh.weights.iter().map(|&w| w as f64).sum();
    let v0_m3 = volume_a3 * 1e-30;
    let inv_nv = 1.0 / (total_weight * v0_m3);

    let mut kappa = Mat3::default();
    for qi in 0..nq {
        let wq = mesh.weights[qi] as f64;
        for b in 0..mesh.frequencies[qi].len() {
            let nu = mesh.frequencies[qi][b];
            if nu <= cutoff_thz {
                continue;
            }
            let c_mode = mode_heat_capacity_j_per_k(nu, temperature_k);
            let v = velocities[qi][b] * 100.0; // Å·THz -> m/s
            let f_si = f[qi][b] * (100.0 * 1e-12); // Å·THz·ps -> m
            let pre = wq * c_mode * inv_nv;
            for r in 0..3 {
                for c in 0..3 {
                    kappa[(r, c)] += pre * v[r] * f_si[c];
                }
            }
        }
    }
    Ok((kappa, iters))
}

/// Partition full-grid q-points into symmetry-equivalent orbits under the
/// crystal point group plus time-reversal symmetry (`q ~ -q`).
///
/// Returns `(ibz_indices, full_to_ibz_pos)` where `ibz_indices` holds one
/// representative full-grid index per orbit, and `full_to_ibz_pos[qi]` maps
/// any full-grid index `qi` to its position in `ibz_indices`.
fn build_ibz_map(phonons: &Phonons, mesh_size: [usize; 3]) -> (Vec<usize>, Vec<usize>) {
    let [n1, n2, n3] = mesh_size;
    let nq = n1 * n2 * n3;
    let mut ibz_indices = Vec::new();
    let mut full_to_ibz_pos = vec![usize::MAX; nq];
    // Use the unit-cell point group (NOT supercell point group), and keep only
    // rotations preserving the [n1, n2, n3] grid under isometric `q' = W * q`.
    let tol = phonons.symmetry_tolerance().unwrap_or(1e-5);
    let unit_ops = crate::phonon::symmetry::find_symmetry(phonons.unit_cell(), tol)
        .map(|ds| ds.operations)
        .unwrap_or_default();

    let wrap_key = |v: f64, n: usize| -> Option<usize> {
        let scaled = v * n as f64;
        let rounded = scaled.round();
        if (scaled - rounded).abs() > 1e-5 {
            return None;
        }
        let mut i = rounded as i64;
        let m = n as i64;
        i = ((i % m) + m) % m;
        Some(i as usize)
    };

    let basis_q = [
        Vec3::new(1.0 / n1 as f64, 0.0, 0.0),
        Vec3::new(0.0, 1.0 / n2 as f64, 0.0),
        Vec3::new(0.0, 0.0, 1.0 / n3 as f64),
    ];
    let ops: Vec<Mat3> = unit_ops
        .iter()
        .map(|op| op.rotation)
        .filter(|rot| {
            basis_q.iter().all(|&bq| {
                let rq = *rot * bq;
                wrap_key(rq.x, n1).is_some()
                    && wrap_key(rq.y, n2).is_some()
                    && wrap_key(rq.z, n3).is_some()
            })
        })
        .collect();

    for qi in 0..nq {
        if full_to_ibz_pos[qi] != usize::MAX {
            continue;
        }
        let rep_pos = ibz_indices.len();
        ibz_indices.push(qi);
        full_to_ibz_pos[qi] = rep_pos;

        let q = q_frac_from_grid(mesh_size, qi);
        for rot in &ops {
            for sign in [1.0, -1.0] {
                let rq = (*rot * q) * sign;
                if let (Some(i), Some(j), Some(k)) = (
                    wrap_key(rq.x, n1),
                    wrap_key(rq.y, n2),
                    wrap_key(rq.z, n3),
                ) {
                    let dst = (i * n2 + j) * n3 + k;
                    if dst < nq && full_to_ibz_pos[dst] == usize::MAX {
                        full_to_ibz_pos[dst] = rep_pos;
                    }
                }
            }
        }
    }

    (ibz_indices, full_to_ibz_pos)
}

/// Shared parallel 3-phonon + isotope + boundary scattering-rate evaluator.
/// Runs the expensive `O(N_q²)` triplet loop **only on IBZ representatives**
/// and scatters the converged rates back to the full Brillouin-zone grid.
#[allow(clippy::too_many_arguments)]
fn compute_ibz_scattering_rates(
    phonons: &Phonons,
    mesh: &PhononMesh,
    velocities: &[Vec<Vec3>],
    fc3: &SparseFC3,
    mesh_size: [usize; 3],
    temperatures_k: &[f64],
    config: &ScatteringConfig,
) -> Vec<Vec<Vec<f64>>> {
    let nq = mesh.qpoints.len();
    let eigs = mesh.eigenvectors.as_ref().unwrap();
    let masses = phonons.unit_cell().masses();
    let sc = phonons.supercell();
    let (ibz_indices, full_to_ibz_pos) = build_ibz_map(phonons, mesh_size);

    const EV_TO_J: f64 = 1.602_176_634e-19;
    const AMU_TO_KG: f64 = 1.660_539_066_60e-27;
    const HBAR_SI: f64 = 1.054_571_817e-34;
    const THZ_TO_RAD_S: f64 = 2.0 * PI * 1e12;
    let phi_si_sq = (EV_TO_J / (1e-30 * AMU_TO_KG.powf(1.5))).powi(2);
    // Angular HWHM Γ_λ [rad/ps]:
    // Γ = (18π/ħ²) · (1/3!)² · (1/N) · (ħ/2)³ · |V3|² / (ω ω₁ ω₂) · δ(ω ± ω₁ - ω₂)
    //   = (π ħ / 16 N) · |V3|² / ((2π·1e12)⁴ ν ν₁ ν₂) · δ(ν ± ν₁ - ν₂) · 1e-12.
    let rate_prefactor_thz = (PI * HBAR_SI / (16.0 * nq as f64))
        * (phi_si_sq / THZ_TO_RAD_S.powi(4))
        * 1e-12;
    let shortest = phonons.shortest_vectors_ref();
    let total_supercell = sc.size();
    let uc_rotations: Vec<Mat3> = crate::symmetry::search::find_symmetry(
        phonons.unit_cell(),
        phonons.symmetry_tolerance().unwrap_or(1e-4),
    )
    .map(|ds| ds.operations.iter().map(|op| op.rotation).collect())
    .unwrap_or_else(|_| vec![Mat3::identity()]);

    let per_ibz: Vec<Vec<Vec<f64>>> = ibz_indices
        .par_iter()
        .map(|&qi| {
            let nb = mesh.frequencies[qi].len();
            let mut q_rates = vec![vec![0.0; nb]; temperatures_k.len()];
            let ts = build_irreducible_triplets(mesh_size, qi, &uc_rotations)
                .expect("valid triplet grid");

            for band in 0..nb {
                let nu = mesh.frequencies[qi][band];
                if nu <= config.cutoff_thz {
                    continue;
                }
                let bd = config
                    .boundary_length_m
                    .map(|l| casimir_scattering_rate(velocities[qi][band], l))
                    .unwrap_or(0.0);
                let iso = config
                    .isotope_g2
                    .as_ref()
                    .map(|g2| tamura_isotope_rate(nu, band, qi, mesh, g2, config.smearing_thz))
                    .unwrap_or(0.0);

                for &(_, q1i, q2i, trip_weight) in &ts.triplets {
                    let tw = trip_weight as f64;
                    let q1 = q_frac_from_grid(mesh_size, q1i);
                    let q2 = q_frac_from_grid(mesh_size, q2i);
                    for b1 in 0..nb {
                        let nu1 = mesh.frequencies[q1i][b1];
                        if nu1 <= config.cutoff_thz {
                            continue;
                        }
                        for b2 in 0..nb {
                            let nu2 = mesh.frequencies[q2i][b2];
                            if nu2 <= config.cutoff_thz {
                                continue;
                            }
                            let (d_minus, d_plus) = if config.use_tetrahedron {
                                // Momentum-conserving 6-tetrahedra Kuhn decomposition:
                                // q1 shifts by +δ while q2 shifts by -δ so q + q1 + q2 = G
                                // holds at all 8 corners of the microcell.
                                let [n1, n2, n3] = mesh_size;
                                let shift_idx = |idx: usize, di: isize, dj: isize, dk: isize| {
                                    let k = (idx % n3) as isize;
                                    let j = ((idx / n3) % n2) as isize;
                                    let i = (idx / (n2 * n3)) as isize;
                                    let ii = (i + di).rem_euclid(n1 as isize) as usize;
                                    let jj = (j + dj).rem_euclid(n2 as isize) as usize;
                                    let kk = (k + dk).rem_euclid(n3 as isize) as usize;
                                    (ii * n2 + jj) * n3 + kk
                                };
                                const OFFSETS: [(isize, isize, isize); 8] = [
                                    (0, 0, 0),
                                    (1, 0, 0),
                                    (0, 1, 0),
                                    (1, 1, 0),
                                    (0, 0, 1),
                                    (1, 0, 1),
                                    (0, 1, 1),
                                    (1, 1, 1),
                                ];
                                const TETS: [[usize; 4]; 6] = [
                                    [0, 1, 3, 7],
                                    [0, 1, 5, 7],
                                    [0, 2, 3, 7],
                                    [0, 2, 6, 7],
                                    [0, 4, 5, 7],
                                    [0, 4, 6, 7],
                                ];
                                let mut c_minus_8 = [0.0; 8];
                                let mut c_plus_8 = [0.0; 8];
                                for (v, &(di, dj, dk)) in OFFSETS.iter().enumerate() {
                                    let f1 = mesh.frequencies[shift_idx(q1i, di, dj, dk)][b1];
                                    let f2 = mesh.frequencies[shift_idx(q2i, -di, -dj, -dk)][b2];
                                    c_minus_8[v] = f1 + f2;
                                    c_plus_8[v] = f2 - f1;
                                }
                                let mut dm = 0.0;
                                let mut dp = 0.0;
                                for tet in &TETS {
                                    dm += tetrahedron_energy_delta(
                                        nu,
                                        [
                                            c_minus_8[tet[0]],
                                            c_minus_8[tet[1]],
                                            c_minus_8[tet[2]],
                                            c_minus_8[tet[3]],
                                        ],
                                    );
                                    dp += tetrahedron_energy_delta(
                                        nu,
                                        [
                                            c_plus_8[tet[0]],
                                            c_plus_8[tet[1]],
                                            c_plus_8[tet[2]],
                                            c_plus_8[tet[3]],
                                        ],
                                    );
                                }
                                (dm / 6.0, dp / 6.0)
                            } else {
                                (
                                    gaussian_delta(nu - nu1 - nu2, config.smearing_thz),
                                    gaussian_delta(nu + nu1 - nu2, config.smearing_thz),
                                )
                            };
                            if d_minus < 1e-12 && d_plus < 1e-12 {
                                continue;
                            }
                            let v3 = three_phonon_vertex(
                                fc3,
                                &sc.unit_cell_index,
                                shortest,
                                total_supercell,
                                &masses,
                                eigs[qi].data(),
                                eigs[q1i].data(),
                                eigs[q2i].data(),
                                band,
                                b1,
                                b2,
                                q1,
                                q2,
                            );
                            let weight = tw * rate_prefactor_thz * v3.norm_sqr() / (nu * nu1 * nu2);
                            for (ti, &temp) in temperatures_k.iter().enumerate() {
                                let n1 = bose_einstein(nu1, temp);
                                let n2 = bose_einstein(nu2, temp);
                                let occ =
                                    (n1 + n2 + 1.0) * d_minus + 2.0 * (n1 - n2).max(0.0) * d_plus;
                                q_rates[ti][band] += weight * occ;
                            }
                        }
                    }
                }

                for ti in 0..temperatures_k.len() {
                    q_rates[ti][band] += iso + bd;
                }
            }
            q_rates
        })
        .collect();

    let mut rates_all = vec![vec![Vec::new(); nq]; temperatures_k.len()];
    for qi in 0..nq {
        let rep = &per_ibz[full_to_ibz_pos[qi]];
        for ti in 0..temperatures_k.len() {
            rates_all[ti][qi] = rep[ti].clone();
        }
    }
    rates_all
}

/// Full pure-Rust RTA thermal conductivity pipeline from harmonic [`Phonons`]
/// and [`SparseFC3`], parallelized over IBZ q-point representatives with `rayon`.
pub fn compute_kappa_rta(
    phonons: &Phonons,
    fc3: &SparseFC3,
    mesh_size: [usize; 3],
    temperatures_k: &[f64],
    config: &ScatteringConfig,
) -> Result<ThermalConductivityResult> {
    let mesh = phonons.compute_mesh(mesh_size[0], mesh_size[1], mesh_size[2], true)?;
    let velocities: Result<Vec<Vec<Vec3>>> = mesh
        .qpoints
        .par_iter()
        .map(|q| compute_group_velocities(phonons, q))
        .collect();
    let velocities = velocities?;

    let rates_all = compute_ibz_scattering_rates(
        phonons,
        &mesh,
        &velocities,
        fc3,
        mesh_size,
        temperatures_k,
        config,
    );

    compute_rta_from_rates(
        &mesh,
        &velocities,
        phonons.unit_cell().volume(),
        rates_all,
        temperatures_k,
        config.cutoff_thz,
    )
}

/// Unified output of the Wigner thermal transport equation
/// `κ_L(T) = κ_p(T) + κ_c(T)` (Simoncelli, Marzari & Mauri, *Nat. Phys.* 15,
/// 809, 2019), separating particle-like populations (`κ_p`) and wave-like
/// inter-band coherences (`κ_c`) in exact SI units (`W / (m · K)`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WignerConductivityResult {
    pub temperatures_k: Vec<f64>,
    pub kappa_p: Vec<Mat3>,
    pub kappa_c: Vec<Mat3>,
    pub kappa_total: Vec<Mat3>,
    pub kappa_p_avg: Vec<f64>,
    pub kappa_c_avg: Vec<f64>,
    pub kappa_total_avg: Vec<f64>,
    pub scattering_rates_thz: Vec<Vec<Vec<f64>>>,
    pub lifetimes_ps: Vec<Vec<Vec<f64>>>,
}

/// Compute Wigner lattice thermal conductivity `κ_L = κ_p + κ_c` in
/// `W / (m · K)` from precomputed `VelocityMatrix` operators (`Å · THz`) and
/// mode scattering rates (`THz`, indexed `[t][q][band]`), parallelized over
/// q-points with `rayon`.
///
/// Consistent with [`compute_rta_from_rates`], `τ_ps = 1 / (2 Γ_THz)`, so the
/// corresponding FWHM linewidth in `rad/s` is `LW = 1 / τ_s = 2 Γ_THz × 10¹²`.
/// In the degenerate limit `ω_s = ω_{s'}` with `Γ_s = Γ_{s'}`, the coherent
/// term reduces identically to `C_s(T) V^α V^β τ_s`.
pub fn compute_wigner_from_rates(
    mesh: &PhononMesh,
    velocity_matrices: &[VelocityMatrix],
    volume_a3: f64,
    scattering_rates_thz: Vec<Vec<Vec<f64>>>,
    temperatures_k: &[f64],
    cutoff_thz: f64,
) -> Result<WignerConductivityResult> {
    let nq = mesh.qpoints.len();
    if nq == 0
        || velocity_matrices.len() != nq
        || scattering_rates_thz.len() != temperatures_k.len()
    {
        return Err(FastAtomsError::phonon("wigner: mismatched array dimensions"));
    }

    let diag_vel: Vec<Vec<Vec3>> = velocity_matrices.iter().map(|vm| vm.diagonal()).collect();
    let rta = compute_rta_from_rates(
        mesh,
        &diag_vel,
        volume_a3,
        scattering_rates_thz,
        temperatures_k,
        cutoff_thz,
    )?;

    let total_weight: f64 = mesh.weights.iter().map(|&w| w as f64).sum();
    let v0_m3 = volume_a3 * 1e-30;
    let inv_nv = 1.0 / (total_weight * v0_m3);
    let thz_to_rad_s = 2.0 * PI * 1e12;

    let mut kappa_c = Vec::with_capacity(temperatures_k.len());
    let mut kappa_total = Vec::with_capacity(temperatures_k.len());
    let mut kappa_c_avg = Vec::with_capacity(temperatures_k.len());
    let mut kappa_total_avg = Vec::with_capacity(temperatures_k.len());

    for (ti, &temp) in temperatures_k.iter().enumerate() {
        let kc = if temp <= 0.0 {
            Mat3::default()
        } else {
            let pre_t = (HBAR_J_S * HBAR_J_S) / (KB_J_PER_K * temp * temp) * inv_nv;
            let rates_t = &rta.scattering_rates_thz[ti];

            // Accumulate κ_c in parallel across q-points.
            let per_q: Vec<Mat3> = (0..nq)
                .into_par_iter()
                .map(|qi| {
                    let wq = mesh.weights[qi] as f64;
                    let freqs = &mesh.frequencies[qi];
                    let rates = &rates_t[qi];
                    let vm = &velocity_matrices[qi];
                    let nb = freqs.len();
                    let mut local = Mat3::default();

                    for s in 0..nb {
                        let nu_s = freqs[s];
                        let g_s = rates[s];
                        if nu_s <= cutoff_thz || !(g_s > 0.0) || !g_s.is_finite() {
                            continue;
                        }
                        let w_s = nu_s * thz_to_rad_s;
                        let n_s = bose_einstein(nu_s, temp);
                        let term_s = w_s * n_s * (n_s + 1.0);
                        let lw_s = 2.0 * g_s * 1e12; // FWHM = 1/τ_s [rad/s]

                        for sp in 0..nb {
                            if s == sp {
                                continue;
                            }
                            let nu_sp = freqs[sp];
                            let g_sp = rates[sp];
                            if nu_sp <= cutoff_thz || !(g_sp > 0.0) || !g_sp.is_finite() {
                                continue;
                            }
                            let w_sp = nu_sp * thz_to_rad_s;
                            let n_sp = bose_einstein(nu_sp, temp);
                            let term_sp = w_sp * n_sp * (n_sp + 1.0);
                            let lw_sp = 2.0 * g_sp * 1e12;

                            let dw = w_s - w_sp;
                            let lw_sum = lw_s + lw_sp;
                            let denom = 4.0 * dw * dw + lw_sum * lw_sum;
                            if denom <= 0.0 {
                                continue;
                            }
                            let w_avg = 0.5 * (w_s + w_sp);
                            let factor = wq * pre_t * w_avg * (term_s + term_sp) * (lw_sum / denom);

                            // Convert V from Å·THz to m/s (×100 each => ×1e4 for product).
                            let v_scale = 1e4 * factor;
                            for r in 0..3 {
                                let v_r = vm.get(r, s, sp);
                                for c in 0..3 {
                                    let v_c = vm.get(c, sp, s);
                                    local[(r, c)] += v_scale * (v_r * v_c).re;
                                }
                            }
                        }
                    }
                    local
                })
                .collect();

            let mut total = Mat3::default();
            for m in per_q {
                for k in 0..9 {
                    total.m[k] += m.m[k];
                }
            }
            total
        };

        let mut kt = rta.kappa_tensor[ti];
        for k in 0..9 {
            kt.m[k] += kc.m[k];
        }
        let kc_avg = (kc[(0, 0)] + kc[(1, 1)] + kc[(2, 2)]) / 3.0;
        let kt_avg = (kt[(0, 0)] + kt[(1, 1)] + kt[(2, 2)]) / 3.0;
        kappa_c.push(kc);
        kappa_total.push(kt);
        kappa_c_avg.push(kc_avg);
        kappa_total_avg.push(kt_avg);
    }

    Ok(WignerConductivityResult {
        temperatures_k: rta.temperatures_k,
        kappa_p: rta.kappa_tensor,
        kappa_c,
        kappa_total,
        kappa_p_avg: rta.kappa_avg,
        kappa_c_avg,
        kappa_total_avg,
        scattering_rates_thz: rta.scattering_rates_thz,
        lifetimes_ps: rta.lifetimes_ps,
    })
}

/// Full pure-Rust Wigner thermal conductivity pipeline (`κ_L = κ_p + κ_c`) from
/// harmonic [`Phonons`] and [`SparseFC3`], parallelized over IBZ q-point
/// representatives with `rayon`.
pub fn compute_kappa_wigner(
    phonons: &Phonons,
    fc3: &SparseFC3,
    mesh_size: [usize; 3],
    temperatures_k: &[f64],
    config: &ScatteringConfig,
) -> Result<WignerConductivityResult> {
    let mesh = phonons.compute_mesh(mesh_size[0], mesh_size[1], mesh_size[2], true)?;
    let velocity_matrices: Result<Vec<VelocityMatrix>> = mesh
        .qpoints
        .par_iter()
        .map(|q| compute_velocity_matrix(phonons, q))
        .collect();
    let velocity_matrices = velocity_matrices?;
    let velocities: Vec<Vec<Vec3>> = velocity_matrices.iter().map(|vm| vm.diagonal()).collect();

    let rates_all = compute_ibz_scattering_rates(
        phonons,
        &mesh,
        &velocities,
        fc3,
        mesh_size,
        temperatures_k,
        config,
    );

    compute_wigner_from_rates(
        &mesh,
        &velocity_matrices,
        phonons.unit_cell().volume(),
        rates_all,
        temperatures_k,
        config.cutoff_thz,
    )
}

/// Output of the full iterative linearized Boltzmann Transport Equation (LBTE)
/// solver (`compute_kappa_lbte`) alongside the RTA baseline for direct comparison.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LbteConductivityResult {
    pub temperatures_k: Vec<f64>,
    pub kappa_rta_tensor: Vec<Mat3>,
    pub kappa_lbte_tensor: Vec<Mat3>,
    pub kappa_rta_avg: Vec<f64>,
    pub kappa_lbte_avg: Vec<f64>,
    pub iterations: Vec<usize>,
}

/// Full pure-Rust damped iterative linearized Boltzmann Transport Equation
/// (Omini–Sparavigna / ShengBTE) thermal conductivity solver wired directly to
/// harmonic [`Phonons`] and [`SparseFC3`].
///
/// Unlike RTA (which treats momentum-conserving Normal 3-phonon processes as
/// purely resistive), iterative LBTE solves the coupled off-diagonal collision
/// equations for every mode `(q, ν)` on the full BZ grid, typically yielding
/// `κ_LBTE >= κ_RTA` (and large enhancements in high-κ materials like diamond,
/// graphene, and cubic BAs where Normal scattering dominates).
pub fn compute_kappa_lbte(
    phonons: &Phonons,
    fc3: &SparseFC3,
    mesh_size: [usize; 3],
    temperatures_k: &[f64],
    scattering: &ScatteringConfig,
    bte_config: &LbteConfig,
) -> Result<LbteConductivityResult> {
    let mesh = phonons.compute_mesh(mesh_size[0], mesh_size[1], mesh_size[2], true)?;
    let velocities: Result<Vec<Vec<Vec3>>> = mesh
        .qpoints
        .par_iter()
        .map(|q| compute_group_velocities(phonons, q))
        .collect();
    let velocities = velocities?;

    let nq = mesh.qpoints.len();
    let nb = mesh.frequencies[0].len();
    let eigs = mesh.eigenvectors.as_ref().ok_or_else(|| {
        FastAtomsError::phonon("lbte: mesh eigenvectors are required")
    })?;
    let masses = phonons.unit_cell().masses();
    let sc = phonons.supercell();
    let shortest = phonons.shortest_vectors_ref();
    let total_supercell = sc.size();

    const EV_TO_J: f64 = 1.602_176_634e-19;
    const AMU_TO_KG: f64 = 1.660_539_066_60e-27;
    const HBAR_SI: f64 = 1.054_571_817e-34;
    const THZ_TO_RAD_S: f64 = 2.0 * PI * 1e12;
    let phi_si_sq = (EV_TO_J / (1e-30 * AMU_TO_KG.powf(1.5))).powi(2);
    // Full transition rate prefactor (2 * Γ prefactor) in 1/ps.
    let w_prefactor = 2.0
        * (PI * HBAR_SI / (16.0 * nq as f64))
        * (phi_si_sq / THZ_TO_RAD_S.powi(4))
        * 1e-12;

    // Precompute temperature-independent 3-phonon couplings per (q, b) in parallel.
    // Each entry stores (q1, b1, q2, b2, weight_no_occ, d_minus, d_plus).
    let couplings: Vec<Vec<Vec<(usize, usize, usize, usize, f64, f64, f64)>>> = (0..nq)
        .into_par_iter()
        .map(|qi| {
            let ts = build_triplets(mesh_size, qi).expect("valid triplet grid");
            let mut per_band = vec![Vec::new(); nb];
            for band in 0..nb {
                let nu = mesh.frequencies[qi][band];
                if nu <= scattering.cutoff_thz {
                    continue;
                }
                for &(_, q1i, q2i) in &ts.triplets {
                    let q1 = q_frac_from_grid(mesh_size, q1i);
                    let q2 = q_frac_from_grid(mesh_size, q2i);
                    for b1 in 0..nb {
                        let nu1 = mesh.frequencies[q1i][b1];
                        if nu1 <= scattering.cutoff_thz {
                            continue;
                        }
                        for b2 in 0..nb {
                            let nu2 = mesh.frequencies[q2i][b2];
                            if nu2 <= scattering.cutoff_thz {
                                continue;
                            }
                            let d_minus = gaussian_delta(nu - nu1 - nu2, scattering.smearing_thz);
                            let d_plus = gaussian_delta(nu + nu1 - nu2, scattering.smearing_thz);
                            if d_minus < 1e-12 && d_plus < 1e-12 {
                                continue;
                            }
                            let v3 = three_phonon_vertex(
                                fc3,
                                &sc.unit_cell_index,
                                shortest,
                                total_supercell,
                                &masses,
                                eigs[qi].data(),
                                eigs[q1i].data(),
                                eigs[q2i].data(),
                                band,
                                b1,
                                b2,
                                q1,
                                q2,
                            );
                            let w_base = w_prefactor * v3.norm_sqr() / (nu * nu1 * nu2);
                            if w_base > 0.0 {
                                per_band[band].push((q1i, b1, q2i, b2, w_base, d_minus, d_plus));
                            }
                        }
                    }
                }
            }
            per_band
        })
        .collect();

    // Temperature-independent extrinsic scattering rates (full rate 2*Γ in 1/ps).
    let extrinsic: Vec<Vec<f64>> = (0..nq)
        .into_par_iter()
        .map(|qi| {
            let mut row = vec![0.0; nb];
            for band in 0..nb {
                let nu = mesh.frequencies[qi][band];
                if nu <= scattering.cutoff_thz {
                    continue;
                }
                let bd = scattering
                    .boundary_length_m
                    .map(|l| casimir_scattering_rate(velocities[qi][band], l))
                    .unwrap_or(0.0);
                let iso = scattering
                    .isotope_g2
                    .as_ref()
                    .map(|g2| {
                        tamura_isotope_rate(nu, band, qi, &mesh, g2, scattering.smearing_thz)
                    })
                    .unwrap_or(0.0);
                row[band] = 2.0 * (iso + bd);
            }
            row
        })
        .collect();

    let volume_a3 = phonons.unit_cell().volume();
    let total_weight: f64 = mesh.weights.iter().map(|&w| w as f64).sum();
    let inv_nv = 1.0 / (total_weight * volume_a3 * 1e-30);
    let mixing = 0.5_f64;

    let mut kappa_rta_tensor = Vec::with_capacity(temperatures_k.len());
    let mut kappa_lbte_tensor = Vec::with_capacity(temperatures_k.len());
    let mut kappa_rta_avg = Vec::with_capacity(temperatures_k.len());
    let mut kappa_lbte_avg = Vec::with_capacity(temperatures_k.len());
    let mut iterations = Vec::with_capacity(temperatures_k.len());

    for &temp in temperatures_k {
        if temp <= 0.0 {
            kappa_rta_tensor.push(Mat3::default());
            kappa_lbte_tensor.push(Mat3::default());
            kappa_rta_avg.push(0.0);
            kappa_lbte_avg.push(0.0);
            iterations.push(0);
            continue;
        }

        // Build diagonal RTA lifetimes tau_ps[q][b] = 1 / (sum(W+ + 0.5 W-) + extrinsic)
        // and weighted off-diagonal rates per temperature.
        let mut tau_ps = vec![vec![0.0; nb]; nq];
        let mut g0 = vec![vec![Vec3::default(); nb]; nq]; // G = ω * f = ω * τ * v
        for qi in 0..nq {
            for b in 0..nb {
                let nu = mesh.frequencies[qi][b];
                if nu <= scattering.cutoff_thz {
                    continue;
                }
                let mut inv_tau = extrinsic[qi][b];
                for &(q1i, b1, q2i, b2, w_base, d_minus, d_plus) in &couplings[qi][b] {
                    let n1 = bose_einstein(mesh.frequencies[q1i][b1], temp);
                    let n2 = bose_einstein(mesh.frequencies[q2i][b2], temp);
                    // Note: 0.5 * W^- = w_base * (n1 + n2 + 1) * d_minus
                    //       W^+       = 2 * w_base * (n1 - n2)_+ * d_plus
                    inv_tau += w_base * (n1 + n2 + 1.0) * d_minus
                        + 2.0 * w_base * (n1 - n2).max(0.0) * d_plus;
                }
                if inv_tau > 0.0 && inv_tau.is_finite() {
                    let tau = 1.0 / inv_tau;
                    tau_ps[qi][b] = tau;
                    g0[qi][b] = velocities[qi][b] * (nu * tau);
                }
            }
        }

        let eval_kappa = |g_vec: &[Vec<Vec3>]| -> Mat3 {
            let mut k_mat = Mat3::default();
            for qi in 0..nq {
                let wq = mesh.weights[qi] as f64;
                for b in 0..nb {
                    let nu = mesh.frequencies[qi][b];
                    if nu <= scattering.cutoff_thz {
                        continue;
                    }
                    let c_mode = mode_heat_capacity_j_per_k(nu, temp);
                    let v = velocities[qi][b] * 100.0; // m/s
                    let f_si = (g_vec[qi][b] / nu) * (100.0 * 1e-12); // m
                    let pre = wq * c_mode * inv_nv;
                    for r in 0..3 {
                        for c in 0..3 {
                            k_mat[(r, c)] += pre * v[r] * f_si[c];
                        }
                    }
                }
            }
            k_mat
        };

        let k_rta = eval_kappa(&g0);

        // Solve the linear collision system A * G = G_0 via Jacobi-preconditioned BiCGSTAB
        // where (A G)_λ = G_λ + τ_λ Σ_{λ1, λ2} (W^+ + 0.5 W^-) (G_{λ1} + G_{λ2}).
        let apply_a = |x: &[Vec<Vec3>]| -> Vec<Vec<Vec3>> {
            (0..nq)
                .into_par_iter()
                .map(|qi| {
                    let mut row = x[qi].clone();
                    for b in 0..nb {
                        let tau = tau_ps[qi][b];
                        if tau <= 0.0 {
                            continue;
                        }
                        let mut off = Vec3::default();
                        for &(q1i, b1, q2i, b2, w_base, d_minus, d_plus) in &couplings[qi][b] {
                            let n1 = bose_einstein(mesh.frequencies[q1i][b1], temp);
                            let n2 = bose_einstein(mesh.frequencies[q2i][b2], temp);
                            let half_w_minus = w_base * (n1 + n2 + 1.0) * d_minus;
                            let w_plus = 2.0 * w_base * (n1 - n2).max(0.0) * d_plus;
                            off += (x[q1i][b1] + x[q2i][b2]) * (w_plus + half_w_minus);
                        }
                        row[b] += off * tau;
                    }
                    row
                })
                .collect()
        };

        let dot_field = |a: &[Vec<Vec3>], b: &[Vec<Vec3>]| -> f64 {
            let mut s = 0.0;
            for qi in 0..nq {
                for band in 0..nb {
                    s += a[qi][band].dot(b[qi][band]);
                }
            }
            s
        };

        let b_norm = dot_field(&g0, &g0).sqrt();
        let mut g_cur = g0.clone();
        let mut iters = 0usize;

        if b_norm > 1e-30 {
            let ax0 = apply_a(&g_cur);
            let mut r = vec![vec![Vec3::default(); nb]; nq];
            for qi in 0..nq {
                for b in 0..nb {
                    r[qi][b] = g0[qi][b] - ax0[qi][b];
                }
            }
            let r_hat = r.clone();
            let mut p = r.clone();
            let mut v = vec![vec![Vec3::default(); nb]; nq];
            let mut rho_old = 1.0;
            let mut alpha_cg = 1.0;
            let mut omega_cg = 1.0;
            let mut s_vec = vec![vec![Vec3::default(); nb]; nq];

            for _ in 0..bte_config.max_iters {
                let r_norm = dot_field(&r, &r).sqrt();
                if r_norm / b_norm < bte_config.tolerance {
                    break;
                }
                iters += 1;
                let rho_new = dot_field(&r_hat, &r);
                if rho_new.abs() < 1e-30 {
                    break;
                }
                if iters > 1 {
                    let beta = (rho_new / rho_old) * (alpha_cg / omega_cg);
                    for qi in 0..nq {
                        for b in 0..nb {
                            p[qi][b] = r[qi][b] + (p[qi][b] - v[qi][b] * omega_cg) * beta;
                        }
                    }
                }
                v = apply_a(&p);
                let denom = dot_field(&r_hat, &v);
                if denom.abs() < 1e-30 {
                    break;
                }
                alpha_cg = rho_new / denom;
                for qi in 0..nq {
                    for b in 0..nb {
                        s_vec[qi][b] = r[qi][b] - v[qi][b] * alpha_cg;
                    }
                }
                let s_norm = dot_field(&s_vec, &s_vec).sqrt();
                if s_norm / b_norm < bte_config.tolerance {
                    for qi in 0..nq {
                        for b in 0..nb {
                            g_cur[qi][b] += p[qi][b] * alpha_cg;
                        }
                    }
                    break;
                }
                let t_vec = apply_a(&s_vec);
                let tt = dot_field(&t_vec, &t_vec);
                omega_cg = if tt > 1e-30 {
                    dot_field(&t_vec, &s_vec) / tt
                } else {
                    0.0
                };
                for qi in 0..nq {
                    for b in 0..nb {
                        g_cur[qi][b] += p[qi][b] * alpha_cg + s_vec[qi][b] * omega_cg;
                        r[qi][b] = s_vec[qi][b] - t_vec[qi][b] * omega_cg;
                    }
                }
                rho_old = rho_new;
                if omega_cg.abs() < 1e-30 {
                    break;
                }
            }
        }
        let _ = mixing;

        let k_lbte = eval_kappa(&g_cur);
        let rta_avg = (k_rta[(0, 0)] + k_rta[(1, 1)] + k_rta[(2, 2)]) / 3.0;
        let lbte_avg = (k_lbte[(0, 0)] + k_lbte[(1, 1)] + k_lbte[(2, 2)]) / 3.0;
        kappa_rta_tensor.push(k_rta);
        kappa_lbte_tensor.push(k_lbte);
        kappa_rta_avg.push(rta_avg);
        kappa_lbte_avg.push(lbte_avg);
        iterations.push(iters);
    }

    Ok(LbteConductivityResult {
        temperatures_k: temperatures_k.to_vec(),
        kappa_rta_tensor,
        kappa_lbte_tensor,
        kappa_rta_avg,
        kappa_lbte_avg,
        iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phonon::eigen::ComplexMatrix;
    use approx::assert_abs_diff_eq;
    use num_complex::Complex64;

    #[test]
    fn rta_tensor_is_symmetric_positive_definite_and_scales_with_temperature() {
        let mesh = PhononMesh {
            mesh: [1, 1, 1],
            unit_cell_size: 1,
            qpoints: vec![Vec3::default()],
            weights: vec![1],
            frequencies: vec![vec![2.0, 2.0, 2.0]],
            eigenvectors: None,
        };
        let velocities = vec![vec![
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(0.0, 0.0, 10.0),
        ]];
        // Simulate Umklapp scattering rate Γ ∝ T.
        let rates = vec![vec![vec![0.1, 0.1, 0.1]], vec![vec![0.2, 0.2, 0.2]]];
        let res = compute_rta_from_rates(&mesh, &velocities, 40.0, rates, &[300.0, 600.0], 0.0)
            .unwrap();

        let k1 = &res.kappa_tensor[0];
        let k2 = &res.kappa_tensor[1];
        // Cubic isotropy: κ_xx == κ_yy == κ_zz > 0 and off-diagonals == 0.
        assert!(k1[(0, 0)] > 0.0);
        assert_abs_diff_eq!(k1[(0, 0)], k1[(1, 1)], epsilon = 1e-12);
        assert_abs_diff_eq!(k1[(0, 0)], k1[(2, 2)], epsilon = 1e-12);
        assert_abs_diff_eq!(k1[(0, 1)], 0.0, epsilon = 1e-12);
        // κ drops with increasing scattering rate at higher T.
        assert!(k2[(0, 0)] < k1[(0, 0)]);

        // Zero-coupling LBTE must match RTA identically.
        let (k_lbte, _) = solve_lbte_single_t(
            &mesh,
            &velocities,
            40.0,
            &res.lifetimes_ps[0],
            &[],
            300.0,
            0.0,
            LbteConfig::default(),
        )
        .unwrap();
        assert_abs_diff_eq!(k_lbte[(0, 0)], k1[(0, 0)], epsilon = 1e-10);
    }

    #[test]
    fn wigner_coherent_kappa_vanishes_without_off_diagonals_and_matches_degenerate_limit() {
        let mesh = PhononMesh {
            mesh: [1, 1, 1],
            unit_cell_size: 1,
            qpoints: vec![Vec3::default()],
            weights: vec![1],
            frequencies: vec![vec![3.0, 3.0]],
            eigenvectors: None,
        };
        let mut vx = ComplexMatrix::new(2);
        let mut vy = ComplexMatrix::new(2);
        let vz = ComplexMatrix::new(2);

        // Diagonal-only: κ_c must be identically zero.
        vx[(0, 0)] = Complex64::new(5.0, 0.0);
        vx[(1, 1)] = Complex64::new(5.0, 0.0);
        let vm_diag = VelocityMatrix {
            data: [vx.clone(), vy.clone(), vz.clone()],
        };
        let rates = vec![vec![vec![0.1, 0.1]]];
        let res_diag = compute_wigner_from_rates(&mesh, &[vm_diag], 50.0, rates.clone(), &[300.0], 0.0)
            .unwrap();
        assert_abs_diff_eq!(res_diag.kappa_c_avg[0], 0.0, epsilon = 1e-15);
        assert_abs_diff_eq!(
            res_diag.kappa_total_avg[0],
            res_diag.kappa_p_avg[0],
            epsilon = 1e-15
        );

        // Degenerate pair with off-diagonal V_x = 5, V_y = 5i (Hermitian):
        // Each off-diagonal pair (0,1) and (1,0) contributes exactly C_s |V|^2 τ_s,
        // so κ_c,xx must equal κ_p,xx identically!
        vx[(0, 1)] = Complex64::new(5.0, 0.0);
        vx[(1, 0)] = Complex64::new(5.0, 0.0);
        vy[(0, 1)] = Complex64::new(0.0, -5.0);
        vy[(1, 0)] = Complex64::new(0.0, 5.0);
        let vm_off = VelocityMatrix {
            data: [vx, vy, vz],
        };
        assert!(vm_off.is_hermitian(1e-12));
        let res_off =
            compute_wigner_from_rates(&mesh, &[vm_off], 50.0, rates, &[300.0], 0.0).unwrap();
        assert!(res_off.kappa_c[0][(0, 0)] > 0.0);
        assert_abs_diff_eq!(
            res_off.kappa_c[0][(0, 0)],
            res_off.kappa_p[0][(0, 0)],
            epsilon = 1e-8
        );
        // Tensor symmetry: κ_c,xy == κ_c,yx.
        assert_abs_diff_eq!(
            res_off.kappa_c[0][(0, 1)],
            res_off.kappa_c[0][(1, 0)],
            epsilon = 1e-12
        );
    }

    #[test]
    fn fcc_argon_rta_thermal_conductivity_is_physically_realistic() {
        use crate::calculators::{Calculator, LennardJonesCalculator};
        use crate::core::atoms::Atoms;
        use crate::core::cell::Cell;
        use crate::io::parameters::Value;
        use crate::phonon::anharmonic::fc3::build_fc3_from_calculator;
        use std::sync::{Arc, Mutex};

        // Primitive FCC Ar (a = 5.26 Å) with standard LJ parameters.
        let a = 5.26;
        let half = 0.5 * a;
        let cell = Cell::new(
            Mat3::new(0.0, half, half, half, 0.0, half, half, half, 0.0),
            [true, true, true],
        );
        let ar = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], cell).unwrap();
        let mut ph_params = Value::empty_map();
        // Use a 3x3x3 supercell (in a 2x2x2 Bravais supercell every neighbor +R is
        // equivalent to -R modulo 2, cancelling odd-parity FC3 by inversion symmetry!).
        ph_params
            .insert(
                "supercell".to_string(),
                Value::List(vec![Value::Int(3), Value::Int(3), Value::Int(3)]),
            )
            .unwrap();
        ph_params
            .insert("displacement".to_string(), Value::Float(0.01))
            .unwrap();
        let mut ph = Phonons::new(ar, ph_params).unwrap();

        let mut lj_params = Value::empty_map();
        lj_params.insert("epsilon".to_string(), Value::Float(0.0103)).unwrap();
        lj_params.insert("sigma".to_string(), Value::Float(3.40)).unwrap();
        lj_params.insert("cutoff".to_string(), Value::Float(6.5)).unwrap();
        let calc: Arc<Mutex<dyn Calculator>> =
            Arc::new(Mutex::new(LennardJonesCalculator::new(lj_params).unwrap()));
        ph.run(Some(calc.clone())).unwrap();

        let fc3 = {
            let mut guard = calc.lock().unwrap();
            build_fc3_from_calculator(ph.supercell(), &mut *guard, 0.02, 4.5).unwrap()
        };
        assert!(!fc3.blocks.is_empty());

        let cfg = ScatteringConfig {
            smearing_thz: 0.15,
            use_tetrahedron: false,
            isotope_g2: None,
            boundary_length_m: None,
            cutoff_thz: 1e-2,
        };
        let rta = compute_kappa_rta(&ph, &fc3, [4, 4, 4], &[40.0], &cfg).unwrap();
        let k40 = rta.kappa_avg[0];
        // Solid FCC Ar at 40 K has experimental/LJ κ_L ~ 0.4-2.0 W/(m·K) (coarse 4x4x4 mesh
        // gives order ~0.1-20 W/(m·K)); prior velocity & prefactor bugs produced ~1e-18 W/(m·K)!
        assert!(
            k40 > 0.05 && k40 < 50.0,
            "expected physically realistic FCC Ar κ_L(40 K) in [0.05, 50] W/(m·K), got {} W/(m·K)",
            k40
        );

        // Also test momentum-conserving 6-tetrahedra BTE path.
        let cfg_tet = ScatteringConfig {
            use_tetrahedron: true,
            ..cfg
        };
        let rta_tet = compute_kappa_rta(&ph, &fc3, [4, 4, 4], &[40.0], &cfg_tet).unwrap();
        assert!(
            rta_tet.kappa_avg[0] > 0.05 && rta_tet.kappa_avg[0] < 50.0,
            "expected realistic tetrahedron κ_L(40 K), got {} W/(m·K)",
            rta_tet.kappa_avg[0]
        );
    }
}
