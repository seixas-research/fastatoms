//! Live benchmark & parity check: CPU rayon (8 cores) vs. Apple M3 Metal GPU.
//!
//! Run with:
//!   cargo run --release -p fastatoms-core --features metal --example bench_gpu

use std::time::Instant;

use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::cell::Cell;
use fastatoms_core::gpu::{available_backends, lj_energy_forces, pair_distance_hist, GpuBackendKind};
use fastatoms_core::phonon::supercell::make_supercell_diagonal;

fn main() {
    println!("Available compute backends:");
    for b in available_backends() {
        println!(
            "  - {:?}: {} (unified_memory={}, max_tpg={})",
            b.backend, b.name, b.unified_memory, b.max_threads_per_group
        );
    }

    let ar = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], Cell::cubic(5.26)).unwrap();
    let eps = 0.0103;
    let sig = 3.40;
    let rc = 8.0;

    println!("\n=== Lennard-Jones E+F Scaling (CPU rayon vs. Metal GPU) ===");
    for n in [10, 14, 18, 22] {
        let sc = make_supercell_diagonal(&ar, n, n, n).unwrap().atoms;
        let nat = sc.size();
        let pos = sc.positions();
        let cell = sc.cell();

        let t0 = Instant::now();
        let cpu = lj_energy_forces(pos, cell, eps, sig, rc, true, GpuBackendKind::CpuRayon).unwrap();
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            // Warm up shader compile once
            let _ = lj_energy_forces(pos, cell, eps, sig, rc, true, GpuBackendKind::Metal).unwrap();
            let t1 = Instant::now();
            let gpu =
                lj_energy_forces(pos, cell, eps, sig, rc, true, GpuBackendKind::Metal).unwrap();
            let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;
            let rel_de = (cpu.energy - gpu.energy).abs() / cpu.energy.abs().max(1.0);
            let max_df = cpu
                .forces
                .iter()
                .zip(gpu.forces.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            println!(
                "  N={:5} | CPU rayon: {:8.2} ms | Metal GPU: {:8.2} ms | speedup: {:5.2}x | rel |dE|={:.2e} max |dF|={:.2e}",
                nat,
                cpu_ms,
                gpu_ms,
                cpu_ms / gpu_ms,
                rel_de,
                max_df
            );

            // Also benchmark pair-distance histogram for g(r)
            let t2 = Instant::now();
            let h_cpu = pair_distance_hist(pos, cell, 10.0, 200, GpuBackendKind::CpuRayon).unwrap();
            let hc_ms = t2.elapsed().as_secs_f64() * 1000.0;
            let t3 = Instant::now();
            let h_gpu = pair_distance_hist(pos, cell, 10.0, 200, GpuBackendKind::Metal).unwrap();
            let hg_ms = t3.elapsed().as_secs_f64() * 1000.0;
            let diff: u64 = h_cpu
                .iter()
                .zip(h_gpu.iter())
                .map(|(&a, &b)| a.abs_diff(b) as u64)
                .sum();
            println!(
                "          | hist CPU : {:8.2} ms | hist GPU : {:8.2} ms | speedup: {:5.2}x | bin diff={}",
                hc_ms,
                hg_ms,
                hc_ms / hg_ms,
                diff
            );
        }
        #[cfg(not(all(target_os = "macos", feature = "metal")))]
        {
            println!(
                "  N={:5} | CPU rayon: {:8.2} ms (build with --features metal for GPU)",
                nat, cpu_ms
            );
        }
    }
}
