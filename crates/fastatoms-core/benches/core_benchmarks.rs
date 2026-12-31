use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

use fastatoms_core::calculators::{Calculator, LennardJonesCalculator, Property};
use fastatoms_core::core::atoms::Atoms;
use fastatoms_core::core::cell::Cell;
use fastatoms_core::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
use fastatoms_core::core::vec3::Vec3;
use fastatoms_core::io::parameters::Value;

fn make_fcc_argon(repeat: usize) -> Atoms {
    let a = 5.30;
    let basis = [
        0.0, 0.0, 0.0,
        0.0, 0.5 * a, 0.5 * a,
        0.5 * a, 0.0, 0.5 * a,
        0.5 * a, 0.5 * a, 0.0,
    ];
    Atoms::from_symbols(
        &["Ar".into(), "Ar".into(), "Ar".into(), "Ar".into()],
        basis.to_vec(),
        Cell::cubic(a),
    )
    .unwrap()
    .repeat(repeat, repeat, repeat)
    .unwrap()
}

fn bench_minimum_image(c: &mut Criterion) {
    let cell = Cell::from_parameters(8.0, 9.0, 10.0, 72.0, 84.0, 108.0, [true; 3]).unwrap();
    let dr = Vec3::new(7.5, -6.2, 8.9);
    c.bench_function("cell_minimum_image_triclinic", |b| {
        b.iter(|| std::hint::black_box(cell.minimum_image_with_offset(dr)))
    });
}

fn bench_neighbor_list(c: &mut Criterion) {
    let mut group = c.benchmark_group("neighbor_list_build");
    let opts = NeighborListOptions::new(8.5)
        .half()
        .without_vectors()
        .without_distances();
    for repeat in [4usize, 6, 8] {
        let atoms = make_fcc_argon(repeat);
        group.bench_with_input(BenchmarkId::from_parameter(atoms.size()), &atoms, |b, a| {
            b.iter(|| std::hint::black_box(build_neighbor_list(a, &opts).unwrap()))
        });
    }
    group.finish();
}

fn bench_lennard_jones_cached(c: &mut Criterion) {
    let mut group = c.benchmark_group("lennard_jones_cached");
    for repeat in [4usize, 8] {
        let atoms = make_fcc_argon(repeat);
        let mut params = Value::empty_map();
        params.insert("cutoff".to_string(), Value::Float(8.5)).unwrap();
        params.insert("skin".to_string(), Value::Float(1.0)).unwrap();
        let mut lj = LennardJonesCalculator::new(params).unwrap();
        lj.compute(&atoms, &[Property::Energy, Property::Forces, Property::Stress])
            .unwrap();
        group.bench_with_input(BenchmarkId::from_parameter(atoms.size()), &atoms, |b, a| {
            b.iter(|| {
                lj.compute(a, &[Property::Energy, Property::Forces, Property::Stress])
                    .unwrap();
                std::hint::black_box(lj.results().energy)
            })
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_minimum_image,
    bench_neighbor_list,
    bench_lennard_jones_cached
);
criterion_main!(benches);
