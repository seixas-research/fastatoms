//! Apple Silicon **Metal** GPU compute backend (`--features metal` on macOS).
//!
//! Compiles inline Metal Shading Language (MSL) kernels at runtime and uses
//! `MTLResourceOptions::StorageModeShared` unified-memory buffers for zero-copy
//! CPU/GPU sharing on Apple M-series chips.

use std::mem;

use metal::{CompileOptions, Device, MTLResourceOptions, MTLSize};

use crate::core::cell::Cell;
use crate::error::{FastAtomsError, Result};
use crate::gpu::{GpuBackendKind, GpuDeviceInfo, GpuPairResult};

const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct LjParams {
    uint natoms;
    uint periodic;
    float lx;
    float ly;
    float lz;
    float epsilon;
    float sigma2;
    float rc2;
    float v_shift;
};

struct HistParams {
    uint natoms;
    uint periodic;
    uint nbins;
    float lx;
    float ly;
    float lz;
    float r_max2;
    float inv_dr;
};

kernel void lj_energy_forces(
    device const float* pos       [[buffer(0)]],
    device float* forces          [[buffer(1)]],
    device float* energies        [[buffer(2)]],
    constant LjParams& p          [[buffer(3)]],
    uint i                        [[thread_position_in_grid]])
{
    if (i >= p.natoms) return;

    float xi = pos[3 * i + 0];
    float yi = pos[3 * i + 1];
    float zi = pos[3 * i + 2];

    float e_acc = 0.0f;
    float fx = 0.0f;
    float fy = 0.0f;
    float fz = 0.0f;

    float inv_lx = p.periodic ? (1.0f / p.lx) : 0.0f;
    float inv_ly = p.periodic ? (1.0f / p.ly) : 0.0f;
    float inv_lz = p.periodic ? (1.0f / p.lz) : 0.0f;

    for (uint j = 0; j < p.natoms; ++j) {
        if (i == j) continue;
        float dx = pos[3 * j + 0] - xi;
        float dy = pos[3 * j + 1] - yi;
        float dz = pos[3 * j + 2] - zi;
        if (p.periodic) {
            dx -= p.lx * rint(dx * inv_lx);
            dy -= p.ly * rint(dy * inv_ly);
            dz -= p.lz * rint(dz * inv_lz);
        }
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 1e-10f && r2 < p.rc2) {
            float sr2 = p.sigma2 / r2;
            float sr6 = sr2 * sr2 * sr2;
            float sr12 = sr6 * sr6;
            e_acc += 0.5f * (4.0f * p.epsilon * (sr12 - sr6) - p.v_shift);
            float f_mag = 24.0f * p.epsilon * (2.0f * sr12 - sr6) / r2;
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

kernel void pair_distance_hist(
    device const float* pos       [[buffer(0)]],
    device atomic_uint* hist      [[buffer(1)]],
    constant HistParams& p        [[buffer(2)]],
    uint i                        [[thread_position_in_grid]])
{
    if (i >= p.natoms) return;

    float xi = pos[3 * i + 0];
    float yi = pos[3 * i + 1];
    float zi = pos[3 * i + 2];

    float inv_lx = p.periodic ? (1.0f / p.lx) : 0.0f;
    float inv_ly = p.periodic ? (1.0f / p.ly) : 0.0f;
    float inv_lz = p.periodic ? (1.0f / p.lz) : 0.0f;

    for (uint j = i + 1; j < p.natoms; ++j) {
        float dx = pos[3 * j + 0] - xi;
        float dy = pos[3 * j + 1] - yi;
        float dz = pos[3 * j + 2] - zi;
        if (p.periodic) {
            dx -= p.lx * rint(dx * inv_lx);
            dy -= p.ly * rint(dy * inv_ly);
            dz -= p.lz * rint(dz * inv_lz);
        }
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > 1e-10f && r2 < p.r_max2) {
            uint bin = min(uint(sqrt(r2) * p.inv_dr), p.nbins - 1);
            atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct LjParams {
    natoms: u32,
    periodic: u32,
    lx: f32,
    ly: f32,
    lz: f32,
    epsilon: f32,
    sigma2: f32,
    rc2: f32,
    v_shift: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HistParams {
    natoms: u32,
    periodic: u32,
    nbins: u32,
    lx: f32,
    ly: f32,
    lz: f32,
    r_max2: f32,
    inv_dr: f32,
}

pub fn probe_device() -> Option<GpuDeviceInfo> {
    let device = Device::system_default()?;
    Some(GpuDeviceInfo {
        backend: GpuBackendKind::Metal,
        name: device.name().to_string(),
        max_threads_per_group: 256,
        unified_memory: device.has_unified_memory(),
    })
}

/// Evaluate Lennard-Jones energy & forces on the Apple Silicon Metal GPU.
pub fn lj_energy_forces(
    positions: &[f64],
    cell: &Cell,
    epsilon: f64,
    sigma: f64,
    cutoff: f64,
    shifted: bool,
) -> Result<GpuPairResult> {
    let nat = positions.len() / 3;
    if positions.len() != 3 * nat {
        return Err(FastAtomsError::input("metal: positions length must be 3*N"));
    }
    let device = Device::system_default()
        .ok_or_else(|| FastAtomsError::runtime("metal: no Metal GPU device available"))?;
    let opts = CompileOptions::new();
    let lib = device
        .new_library_with_source(MSL_SOURCE, &opts)
        .map_err(|e| FastAtomsError::runtime(format!("metal: shader compile failed: {}", e)))?;
    let func = lib
        .get_function("lj_energy_forces", None)
        .map_err(|e| FastAtomsError::runtime(format!("metal: missing kernel: {}", e)))?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| FastAtomsError::runtime(format!("metal: pipeline failed: {}", e)))?;

    let pos_f32: Vec<f32> = positions.iter().map(|&v| v as f32).collect();
    let periodic = cell.is_invertible() && cell.pbc().iter().any(|&b| b);
    let (lx, ly, lz) = if periodic {
        let l = cell.lengths();
        (l[0] as f32, l[1] as f32, l[2] as f32)
    } else {
        (0.0, 0.0, 0.0)
    };
    let rc2 = cutoff * cutoff;
    let sig2 = sigma * sigma;
    let inv_rc2 = sig2 / rc2;
    let inv_rc6 = inv_rc2 * inv_rc2 * inv_rc2;
    let v_shift = if shifted {
        4.0 * epsilon * (inv_rc6 * inv_rc6 - inv_rc6)
    } else {
        0.0
    };
    let params = LjParams {
        natoms: nat as u32,
        periodic: u32::from(periodic),
        lx,
        ly,
        lz,
        epsilon: epsilon as f32,
        sigma2: sig2 as f32,
        rc2: rc2 as f32,
        v_shift: v_shift as f32,
    };

    let shared = MTLResourceOptions::StorageModeShared;
    let pos_buf = device.new_buffer_with_data(
        pos_f32.as_ptr() as *const _,
        (pos_f32.len() * mem::size_of::<f32>()) as u64,
        shared,
    );
    let force_buf =
        device.new_buffer((3 * nat * mem::size_of::<f32>()) as u64, shared);
    let energy_buf = device.new_buffer((nat * mem::size_of::<f32>()) as u64, shared);
    let param_buf = device.new_buffer_with_data(
        &params as *const LjParams as *const _,
        mem::size_of::<LjParams>() as u64,
        shared,
    );

    let queue = device.new_command_queue();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(0, Some(&pos_buf), 0);
    enc.set_buffer(1, Some(&force_buf), 0);
    enc.set_buffer(2, Some(&energy_buf), 0);
    enc.set_buffer(3, Some(&param_buf), 0);

    let tpg = pipeline.max_total_threads_per_threadgroup().min(256).max(1);
    let groups = ((nat as u64) + tpg - 1) / tpg;
    enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg, 1, 1));
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let e_slice = unsafe { std::slice::from_raw_parts(energy_buf.contents() as *const f32, nat) };
    let f_slice =
        unsafe { std::slice::from_raw_parts(force_buf.contents() as *const f32, 3 * nat) };
    // Reduce per-atom energies in f64 on host for full summation accuracy.
    let energy: f64 = e_slice.iter().map(|&v| v as f64).sum();
    let forces: Vec<f64> = f_slice.iter().map(|&v| v as f64).collect();

    Ok(GpuPairResult {
        energy,
        forces,
        backend_used: GpuBackendKind::Metal,
    })
}

/// Compute a minimum-image pair-distance histogram on the Apple Silicon Metal GPU.
pub fn pair_distance_hist(
    positions: &[f64],
    cell: &Cell,
    r_max: f64,
    nbins: usize,
) -> Result<Vec<u32>> {
    let nat = positions.len() / 3;
    let device = Device::system_default()
        .ok_or_else(|| FastAtomsError::runtime("metal: no Metal GPU device available"))?;
    let opts = CompileOptions::new();
    let lib = device
        .new_library_with_source(MSL_SOURCE, &opts)
        .map_err(|e| FastAtomsError::runtime(format!("metal: shader compile failed: {}", e)))?;
    let func = lib
        .get_function("pair_distance_hist", None)
        .map_err(|e| FastAtomsError::runtime(format!("metal: missing kernel: {}", e)))?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&func)
        .map_err(|e| FastAtomsError::runtime(format!("metal: pipeline failed: {}", e)))?;

    let pos_f32: Vec<f32> = positions.iter().map(|&v| v as f32).collect();
    let periodic = cell.is_invertible() && cell.pbc().iter().any(|&b| b);
    let (lx, ly, lz) = if periodic {
        let l = cell.lengths();
        (l[0] as f32, l[1] as f32, l[2] as f32)
    } else {
        (0.0, 0.0, 0.0)
    };
    let params = HistParams {
        natoms: nat as u32,
        periodic: u32::from(periodic),
        nbins: nbins as u32,
        lx,
        ly,
        lz,
        r_max2: (r_max * r_max) as f32,
        inv_dr: (nbins as f64 / r_max) as f32,
    };
    let zeros = vec![0u32; nbins];
    let shared = MTLResourceOptions::StorageModeShared;
    let pos_buf = device.new_buffer_with_data(
        pos_f32.as_ptr() as *const _,
        (pos_f32.len() * mem::size_of::<f32>()) as u64,
        shared,
    );
    let hist_buf = device.new_buffer_with_data(
        zeros.as_ptr() as *const _,
        (nbins * mem::size_of::<u32>()) as u64,
        shared,
    );
    let param_buf = device.new_buffer_with_data(
        &params as *const HistParams as *const _,
        mem::size_of::<HistParams>() as u64,
        shared,
    );

    let queue = device.new_command_queue();
    let cmd = queue.new_command_buffer();
    let enc = cmd.new_compute_command_encoder();
    enc.set_compute_pipeline_state(&pipeline);
    enc.set_buffer(0, Some(&pos_buf), 0);
    enc.set_buffer(1, Some(&hist_buf), 0);
    enc.set_buffer(2, Some(&param_buf), 0);

    let tpg = pipeline.max_total_threads_per_threadgroup().min(256).max(1);
    let groups = ((nat as u64) + tpg - 1) / tpg;
    enc.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(tpg, 1, 1));
    enc.end_encoding();
    cmd.commit();
    cmd.wait_until_completed();

    let slice = unsafe { std::slice::from_raw_parts(hist_buf.contents() as *const u32, nbins) };
    Ok(slice.to_vec())
}
