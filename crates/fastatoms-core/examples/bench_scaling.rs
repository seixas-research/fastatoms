//! Scaling benchmark for `fastatoms-core` neighbor lists and Lennard-Jones.
//!
//! Run in release mode:
//!     cargo run --release -p fastatoms-core --example bench_scaling

use std::time::Instant;

use fastatoms_core::calculators::{Calculator, LennardJonesCalculator, Property};
use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::cell::Cell;
use fastatoms_core::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
use fastatoms_core::io::parameters::Value;

fn make_fcc_argon(repeat: usize) -> Atoms {
    let a = 5.30;
    let basis = [
        0.0, 0.0, 0.0,
        0.0, 0.5 * a, 0.5 * a,
        0.5 * a, 0.0, 0.5 * a,
        0.5 * a, 0.5 * a, 0.0,
    ];
    let unit = Atoms::from_symbols(
        &["Ar".into(), "Ar".into(), "Ar".into(), "Ar".into()],
        basis.to_vec(),
        Cell::cubic(a),
    )
    .unwrap();
    unit.repeat(repeat, repeat, repeat).unwrap()
}

fn main() {
    let cutoff = 8.5;
    println!(
        "{:>8} {:>10} {:>14} {:>14} {:>14}",
        "repeat", "atoms", "nl_build [ms]", "lj_cold [ms]", "lj_cached [ms]"
    );
    println!("{}", "-".repeat(66));

    for repeat in [4usize, 6, 8, 10, 14] {
        let mut atoms = make_fcc_argon(repeat);
        let n = atoms.size();

        let opts = NeighborListOptions::new(cutoff).half().without_vectors().without_distances();
        let t0 = Instant::now();
        let _nl = build_neighbor_list(&atoms, &opts).unwrap();
        let nl_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut params = Value::empty_map();
        params.insert("cutoff".to_string(), Value::Float(cutoff)).unwrap();
        params.insert("skin".to_string(), Value::Float(1.0)).unwrap();
        let mut lj = LennardJonesCalculator::new(params).unwrap();

        let t1 = Instant::now();
        lj.compute(&atoms, &[Property::Energy, Property::Forces, Property::Stress])
            .unwrap();
        let lj_cold_ms = t1.elapsed().as_secs_f64() * 1e3;

        // Move one atom within 0.5 * skin to measure cached Verlet-list step.
        let mut p = atoms.position(0);
        p.x += 0.05;
        atoms.set_position(0, p);
        let t2 = Instant::now();
        lj.compute(&atoms, &[Property::Energy, Property::Forces, Property::Stress])
            .unwrap();
        let lj_cached_ms = t2.elapsed().as_secs_f64() * 1e3;

        println!(
            "{:>8} {:>10} {:>14.3} {:>14.3} {:>14.3}",
            repeat, n, nl_ms, lj_cold_ms, lj_cached_ms
        );
    }
}
