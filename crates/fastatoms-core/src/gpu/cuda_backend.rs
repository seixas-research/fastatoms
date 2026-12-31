//! CUDA GPU backend interface and reference CUDA C++ kernels matching the
//! Apple Silicon Metal kernels (`lj_energy_forces` and `pair_distance_hist`).
//!
//! Compile on Linux/Windows hosts with an NVIDIA toolkit and `--features cuda`
//! once `cudarc` is enabled in `Cargo.toml`.

use crate::core::cell::Cell;
use crate::error::{FastAtomsError, Result};
use crate::gpu::{GpuDeviceInfo, GpuPairResult};

/// Embedded CUDA C++ source implementing the exact same Lennard-Jones and
/// minimum-image pair-distance histogram kernels as `metal_backend.rs`.
pub const CUDA_KERNEL_SOURCE: &str = r#"
extern "C" __global__ void lj_energy_forces(
    const double* __restrict__ pos,
    double* __restrict__ forces,
    double* __restrict__ energies,
    int natoms,
    int periodic,
    double lx, double ly, double lz,
    double epsilon, double sigma2, double rc2, double v_shift)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= natoms) return;

    double xi = pos[3 * i + 0];
    double yi = pos[3 * i + 1];
    double zi = pos[3 * i + 2];
    double e_acc = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;

    for (int j = 0; j < natoms; ++j) {
        if (i == j) continue;
        double dx = pos[3 * j + 0] - xi;
        double dy = pos[3 * j + 1] - yi;
        double dz = pos[3 * j + 2] - zi;
        if (periodic) {
            dx -= lx * rint(dx / lx);
            dy -= ly * rint(dy / ly);
            dz -= lz * rint(dz / lz);
        }
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 1e-12 && r2 < rc2) {
            double sr2 = sigma2 / r2;
            double sr6 = sr2 * sr2 * sr2;
            double sr12 = sr6 * sr6;
            e_acc += 0.5 * (4.0 * epsilon * (sr12 - sr6) - v_shift);
            double f_mag = 24.0 * epsilon * (2.0 * sr12 - sr6) / r2;
            fx -= f_mag * dx;
            fy -= f_mag * dy;
            fz -= f_mag * dz;
        }
    }
    energies[i] = e_acc;
    forces[3 * i + 0] = fx;
    forces[3 * i + 1] = fy;
    forces[3 * i + 2] = fz;
}

extern "C" __global__ void pair_distance_hist(
    const double* __restrict__ pos,
    unsigned int* __restrict__ hist,
    int natoms,
    int periodic,
    int nbins,
    double lx, double ly, double lz,
    double r_max2, double inv_dr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= natoms) return;

    double xi = pos[3 * i + 0];
    double yi = pos[3 * i + 1];
    double zi = pos[3 * i + 2];

    for (int j = i + 1; j < natoms; ++j) {
        double dx = pos[3 * j + 0] - xi;
        double dy = pos[3 * j + 1] - yi;
        double dz = pos[3 * j + 2] - zi;
        if (periodic) {
            dx -= lx * rint(dx / lx);
            dy -= ly * rint(dy / ly);
            dz -= lz * rint(dz / lz);
        }
        double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 1e-12 && r2 < r_max2) {
            int bin = (int)(sqrt(r2) * inv_dr);
            if (bin >= nbins) bin = nbins - 1;
            atomicAdd(&hist[bin], 1u);
        }
    }
}
"#;

pub fn probe_device() -> Option<GpuDeviceInfo> {
    None
}

pub fn lj_energy_forces(
    _positions: &[f64],
    _cell: &Cell,
    _epsilon: f64,
    _sigma: f64,
    _cutoff: f64,
    _shifted: bool,
) -> Result<GpuPairResult> {
    Err(FastAtomsError::runtime(
        "cuda backend requires an NVIDIA GPU host with CUDA toolkit and --features cuda",
    ))
}

pub fn pair_distance_hist(
    _positions: &[f64],
    _cell: &Cell,
    _r_max: f64,
    _nbins: usize,
) -> Result<Vec<u32>> {
    Err(FastAtomsError::runtime(
        "cuda backend requires an NVIDIA GPU host with CUDA toolkit and --features cuda",
    ))
}
