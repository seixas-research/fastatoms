//! Hardware-accelerated compute backends for FastAtoms:
//! - Multi-threaded CPU (`rayon`) reference kernels (always available).
//! - Apple Silicon **Metal** GPU compute backend (`--features metal` on macOS)
//!   using unified `StorageModeShared` buffers and inline MSL shaders.
//! - **CUDA** GPU kernel module (`--features cuda` on NVIDIA hosts) exposing
//!   matching kernel sources and host dispatch interface.

pub mod cuda_backend;
#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal_backend;

use rayon::prelude::*;

use crate::core::cell::Cell;
use crate::error::{FastAtomsError, Result};

/// Available compute backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBackendKind {
    CpuRayon,
    Metal,
    Cuda,
}

/// Hardware description reported by a compute backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDeviceInfo {
    pub backend: GpuBackendKind,
    pub name: String,
    pub max_threads_per_group: usize,
    pub unified_memory: bool,
}

/// Output of a pairwise Lennard-Jones energy + forces evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuPairResult {
    pub energy: f64,
    /// Flat force array of length `3 * natoms` in `eV / Å`.
    pub forces: Vec<f64>,
    pub backend_used: GpuBackendKind,
}

/// List all compiled and runtime-available compute backends on this host.
pub fn available_backends() -> Vec<GpuDeviceInfo> {
    let mut out = vec![GpuDeviceInfo {
        backend: GpuBackendKind::CpuRayon,
        name: format!("CPU rayon ({} threads)", rayon::current_num_threads()),
        max_threads_per_group: 256,
        unified_memory: true,
    }];
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if let Some(info) = metal_backend::probe_device() {
        out.push(info);
    }
    if let Some(info) = cuda_backend::probe_device() {
        out.push(info);
    }
    out
}

/// Select the fastest available backend (Metal > CUDA > CPU rayon).
pub fn best_backend() -> GpuBackendKind {
    #[cfg(all(target_os = "macos", feature = "metal"))]
    if metal_backend::probe_device().is_some() {
        return GpuBackendKind::Metal;
    }
    if cuda_backend::probe_device().is_some() {
        return GpuBackendKind::Cuda;
    }
    GpuBackendKind::CpuRayon
}

/// Multi-threaded CPU (`rayon`) Lennard-Jones energy and forces (orthorhombic
/// periodic cell or non-periodic) matching the Metal/CUDA GPU kernel formula
/// identically (shifted potential when `shifted == true`).
pub fn lj_energy_forces_cpu_par(
    positions: &[f64],
    cell: &Cell,
    epsilon: f64,
    sigma: f64,
    cutoff: f64,
    shifted: bool,
) -> Result<GpuPairResult> {
    let nat = positions.len() / 3;
    if positions.len() != 3 * nat {
        return Err(FastAtomsError::input("gpu: positions length must be 3*N"));
    }
    let rc2 = cutoff * cutoff;
    let sig2 = sigma * sigma;
    let inv_rc2 = sig2 / rc2;
    let inv_rc6 = inv_rc2 * inv_rc2 * inv_rc2;
    let v_shift = if shifted {
        4.0 * epsilon * (inv_rc6 * inv_rc6 - inv_rc6)
    } else {
        0.0
    };
    let periodic = cell.is_invertible() && cell.pbc().iter().any(|&b| b);
    let lx = if periodic { cell.lengths()[0] } else { 0.0 };
    let ly = if periodic { cell.lengths()[1] } else { 0.0 };
    let lz = if periodic { cell.lengths()[2] } else { 0.0 };

    let per_atom: Vec<(f64, f64, f64, f64)> = (0..nat)
        .into_par_iter()
        .map(|i| {
            let xi = positions[3 * i];
            let yi = positions[3 * i + 1];
            let zi = positions[3 * i + 2];
            let mut e_acc = 0.0;
            let mut fx = 0.0;
            let mut fy = 0.0;
            let mut fz = 0.0;
            for j in 0..nat {
                if i == j {
                    continue;
                }
                let mut dx = positions[3 * j] - xi;
                let mut dy = positions[3 * j + 1] - yi;
                let mut dz = positions[3 * j + 2] - zi;
                if periodic {
                    dx -= lx * (dx / lx).round();
                    dy -= ly * (dy / ly).round();
                    dz -= lz * (dz / lz).round();
                }
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > 1e-12 && r2 < rc2 {
                    let sr2 = sig2 / r2;
                    let sr6 = sr2 * sr2 * sr2;
                    let sr12 = sr6 * sr6;
                    e_acc += 0.5 * (4.0 * epsilon * (sr12 - sr6) - v_shift);
                    let f_mag = 24.0 * epsilon * (2.0 * sr12 - sr6) / r2;
                    fx -= f_mag * dx;
                    fy -= f_mag * dy;
                    fz -= f_mag * dz;
                }
            }
            (e_acc, fx, fy, fz)
        })
        .collect();

    let mut energy = 0.0;
    let mut forces = Vec::with_capacity(3 * nat);
    for (e, fx, fy, fz) in per_atom {
        energy += e;
        forces.push(fx);
        forces.push(fy);
        forces.push(fz);
    }

    Ok(GpuPairResult {
        energy,
        forces,
        backend_used: GpuBackendKind::CpuRayon,
    })
}

/// Dispatch Lennard-Jones energy & forces to the requested compute backend.
pub fn lj_energy_forces(
    positions: &[f64],
    cell: &Cell,
    epsilon: f64,
    sigma: f64,
    cutoff: f64,
    shifted: bool,
    backend: GpuBackendKind,
) -> Result<GpuPairResult> {
    match backend {
        GpuBackendKind::CpuRayon => {
            lj_energy_forces_cpu_par(positions, cell, epsilon, sigma, cutoff, shifted)
        }
        GpuBackendKind::Metal => {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                metal_backend::lj_energy_forces(positions, cell, epsilon, sigma, cutoff, shifted)
            }
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            {
                Err(FastAtomsError::runtime(
                    "Metal backend not enabled (build on macOS with --features metal)",
                ))
            }
        }
        GpuBackendKind::Cuda => {
            cuda_backend::lj_energy_forces(positions, cell, epsilon, sigma, cutoff, shifted)
        }
    }
}

/// Compute a minimum-image pair-distance histogram on the requested backend
/// (used for ultra-fast radial distribution functions `g(r)`).
pub fn pair_distance_hist(
    positions: &[f64],
    cell: &Cell,
    r_max: f64,
    nbins: usize,
    backend: GpuBackendKind,
) -> Result<Vec<u32>> {
    if nbins == 0 || !(r_max > 0.0) {
        return Err(FastAtomsError::input("gpu: require nbins > 0 and r_max > 0"));
    }
    match backend {
        GpuBackendKind::CpuRayon => {
            let nat = positions.len() / 3;
            let periodic = cell.is_invertible() && cell.pbc().iter().any(|&b| b);
            let lx = if periodic { cell.lengths()[0] } else { 0.0 };
            let ly = if periodic { cell.lengths()[1] } else { 0.0 };
            let lz = if periodic { cell.lengths()[2] } else { 0.0 };
            let r_max2 = r_max * r_max;
            let inv_dr = nbins as f64 / r_max;

            let partials: Vec<Vec<u32>> = (0..nat)
                .into_par_iter()
                .map(|i| {
                    let mut h = vec![0u32; nbins];
                    let xi = positions[3 * i];
                    let yi = positions[3 * i + 1];
                    let zi = positions[3 * i + 2];
                    for j in (i + 1)..nat {
                        let mut dx = positions[3 * j] - xi;
                        let mut dy = positions[3 * j + 1] - yi;
                        let mut dz = positions[3 * j + 2] - zi;
                        if periodic {
                            dx -= lx * (dx / lx).round();
                            dy -= ly * (dy / ly).round();
                            dz -= lz * (dz / lz).round();
                        }
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 > 1e-12 && r2 < r_max2 {
                            let b = ((r2.sqrt() * inv_dr).floor() as usize).min(nbins - 1);
                            h[b] += 1;
                        }
                    }
                    h
                })
                .collect();

            let mut hist = vec![0u32; nbins];
            for p in partials {
                for (dst, src) in hist.iter_mut().zip(p.iter()) {
                    *dst += *src;
                }
            }
            Ok(hist)
        }
        GpuBackendKind::Metal => {
            #[cfg(all(target_os = "macos", feature = "metal"))]
            {
                metal_backend::pair_distance_hist(positions, cell, r_max, nbins)
            }
            #[cfg(not(all(target_os = "macos", feature = "metal")))]
            {
                Err(FastAtomsError::runtime(
                    "Metal backend not enabled (build on macOS with --features metal)",
                ))
            }
        }
        GpuBackendKind::Cuda => cuda_backend::pair_distance_hist(positions, cell, r_max, nbins),
    }
}
