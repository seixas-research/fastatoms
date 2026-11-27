pub mod adsorption;
pub mod analysis;
pub mod build;
pub mod calculators;
pub mod core;
pub mod electronic;
pub mod error;
pub mod forcefield;
pub mod globalopt;
pub mod io;
pub mod md;
pub mod neb;
pub mod optimize;
pub mod phonon;
pub mod symmetry;
pub mod util;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn version() -> &'static str {
    VERSION
}

pub use calculators::*;
pub use core::*;
pub use error::*;
pub use forcefield::*;
pub use io::parameters::*;

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    use approx::assert_abs_diff_eq;
    use rand::Rng;
    use rand_mt::Mt64;

    use super::*;
    use crate::io::{self, Format};

    fn water() -> Atoms {
        Atoms::from_symbols(
            &["O".into(), "H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0],
            Cell::default(),
        )
        .unwrap()
    }

    // =========================================================================
    // M1: Cell & Mat3 tests (from tests/cpp/test_cell.cpp)
    // =========================================================================

    #[test]
    fn mat3_inverse_round_trips() {
        let m = Mat3::new(2.0, 0.5, 0.0, -1.0, 3.0, 0.25, 0.0, 1.5, 4.0);
        let identity = m * m.inverse();
        for r in 0..3 {
            for c in 0..3 {
                assert_abs_diff_eq!(
                    identity[(r, c)],
                    if r == c { 1.0 } else { 0.0 },
                    epsilon = 1e-12
                );
            }
        }
        assert!(Mat3::default().inverse().is_zero());
    }

    #[test]
    fn cell_from_parameters_reproduces_them() {
        let cell = Cell::from_parameters(4.0, 5.0, 6.0, 70.0, 80.0, 95.0, [true; 3]).unwrap();
        let lengths = cell.lengths();
        let angles = cell.angles();
        assert_abs_diff_eq!(lengths.x, 4.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lengths.y, 5.0, epsilon = 1e-12);
        assert_abs_diff_eq!(lengths.z, 6.0, epsilon = 1e-12);
        assert_abs_diff_eq!(angles.x, 70.0, epsilon = 1e-12);
        assert_abs_diff_eq!(angles.y, 80.0, epsilon = 1e-12);
        assert_abs_diff_eq!(angles.z, 95.0, epsilon = 1e-12);

        assert!(matches!(
            Cell::from_parameters(-1.0, 5.0, 6.0, 90.0, 90.0, 90.0, [true; 3]),
            Err(FastAtomsError::InvalidArgument(_))
        ));
        assert!(matches!(
            Cell::from_parameters(4.0, 5.0, 6.0, 10.0, 10.0, 170.0, [true; 3]),
            Err(FastAtomsError::InvalidArgument(_))
        ));
    }

    #[test]
    fn cubic_cell_geometry() {
        let cell = Cell::cubic(3.0);
        assert_abs_diff_eq!(cell.volume(), 27.0, epsilon = 1e-12);
        assert!(cell.is_orthorhombic(1e-10));
        assert!(cell.is_invertible());
        let heights = cell.heights();
        assert_abs_diff_eq!(heights.x, 3.0, epsilon = 1e-12);
        assert_abs_diff_eq!(heights.z, 3.0, epsilon = 1e-12);
        assert_abs_diff_eq!(cell.maximum_unique_cutoff(), 1.5, epsilon = 1e-12);
    }

    #[test]
    fn heights_are_perpendicular_widths() {
        let cell = Cell::from_vectors(
            Vec3::new(4.0, 0.0, 0.0),
            Vec3::new(0.0, 4.0, 0.0),
            Vec3::new(2.0, 2.0, 2.0),
            [true; 3],
        );
        assert_abs_diff_eq!(cell.volume(), 32.0, epsilon = 1e-12);
        assert_abs_diff_eq!(cell.heights().z, 2.0, epsilon = 1e-12);
        assert!(!cell.is_orthorhombic(1e-10));
    }

    #[test]
    fn scaled_and_cartesian_are_inverses() {
        let cell = Cell::from_parameters(3.0, 4.0, 5.0, 80.0, 100.0, 110.0, [true; 3]).unwrap();
        let r = Vec3::new(1.3, -0.7, 2.2);
        let back = cell.cartesian(cell.scaled(r));
        assert_abs_diff_eq!(back.x, r.x, epsilon = 1e-12);
        assert_abs_diff_eq!(back.y, r.y, epsilon = 1e-12);
        assert_abs_diff_eq!(back.z, r.z, epsilon = 1e-12);
    }

    #[test]
    fn wrap_folds_into_the_cell() {
        let mut cell = Cell::cubic(10.0);
        let wrapped = cell.wrap(Vec3::new(12.5, -3.0, 25.0), 1e-7);
        assert_abs_diff_eq!(wrapped.x, 2.5, epsilon = 1e-9);
        assert_abs_diff_eq!(wrapped.y, 7.0, epsilon = 1e-9);
        assert_abs_diff_eq!(wrapped.z, 5.0, epsilon = 1e-9);

        cell.set_pbc([true, false, false]);
        let partial = cell.wrap(Vec3::new(12.5, -3.0, 25.0), 1e-7);
        assert_abs_diff_eq!(partial.x, 2.5, epsilon = 1e-9);
        assert_abs_diff_eq!(partial.y, -3.0, epsilon = 1e-9);
    }

    #[test]
    fn minimum_image_picks_the_nearest_copy() {
        let cell = Cell::cubic(10.0);
        let (dr, offset) = cell.minimum_image_with_offset(Vec3::new(9.0, 0.0, 0.0));
        assert_abs_diff_eq!(dr.x, -1.0, epsilon = 1e-12);
        assert_eq!(offset[0], -1);
        assert_abs_diff_eq!(
            cell.minimum_image(Vec3::new(5.0, 0.0, 0.0)).norm(),
            5.0,
            epsilon = 1e-12
        );

        let sheared = Cell::from_vectors(
            Vec3::new(10.0, 0.0, 0.0),
            Vec3::new(9.0, 4.0, 0.0),
            Vec3::new(0.0, 0.0, 10.0),
            [true; 3],
        );
        assert_abs_diff_eq!(
            sheared.minimum_image(Vec3::new(9.0, 4.0, 0.0)).norm(),
            0.0,
            epsilon = 1e-12
        );
    }

    #[test]
    fn minimum_image_agrees_with_a_brute_force_search() {
        let cells = [
            Cell::from_vectors(
                Vec3::new(10.0, 0.0, 0.0),
                Vec3::new(9.0, 4.0, 0.0),
                Vec3::new(0.0, 0.0, 10.0),
                [true; 3],
            ),
            Cell::from_parameters(6.0, 7.0, 8.0, 65.0, 72.0, 115.0, [true; 3]).unwrap(),
            Cell::from_parameters(5.0, 5.0, 5.0, 60.0, 60.0, 60.0, [true; 3]).unwrap(),
        ];

        let mut rng = Mt64::new(1234);
        for cell in &cells {
            for _ in 0..400 {
                let dr = Vec3::new(
                    rng.gen_range(-12.0..12.0),
                    rng.gen_range(-12.0..12.0),
                    rng.gen_range(-12.0..12.0),
                );
                let s = cell.scaled(dr);
                let centre = [
                    -(s.x.round() as i32),
                    -(s.y.round() as i32),
                    -(s.z.round() as i32),
                ];
                let mut best = f64::MAX;
                for a in (centre[0] - 3)..=(centre[0] + 3) {
                    for b in (centre[1] - 3)..=(centre[1] + 3) {
                        for c in (centre[2] - 3)..=(centre[2] + 3) {
                            let offset = cell.vector(0) * a as f64
                                + cell.vector(1) * b as f64
                                + cell.vector(2) * c as f64;
                            best = best.min((dr + offset).norm2());
                        }
                    }
                }
                let (image, offset) = cell.minimum_image_with_offset(dr);
                assert_abs_diff_eq!(image.norm2(), best, epsilon = 1e-9);
                let rebuilt = dr
                    + cell.vector(0) * offset[0] as f64
                    + cell.vector(1) * offset[1] as f64
                    + cell.vector(2) * offset[2] as f64;
                assert_abs_diff_eq!((rebuilt - image).norm(), 0.0, epsilon = 1e-9);
            }
        }
    }

    #[test]
    fn non_periodic_cells_do_not_wrap_or_image() {
        let mut cell = Cell::cubic(10.0);
        cell.set_pbc_all(false);
        let dr = cell.minimum_image(Vec3::new(9.0, 0.0, 0.0));
        assert_abs_diff_eq!(dr.x, 9.0, epsilon = 1e-12);
        assert!(cell.maximum_unique_cutoff() > 1e300);
    }

    // =========================================================================
    // M1: Constraints & Util tests (from tests/cpp/test_constraints.cpp)
    // =========================================================================

    #[test]
    fn constraint_projections_and_dof() {
        let mut atoms = Atoms::from_symbols(
            &["Ar".into(), "Ar".into(), "Ar".into(), "Ar".into()],
            vec![0.0, 0.0, 0.0, 3.6, 0.0, 0.0, 0.0, 3.6, 0.0, 1.8, 1.8, 2.6],
            Cell::default(),
        )
        .unwrap();

        // Validation
        assert!(matches!(
            FixLine::new(vec![0], Vec3::default()),
            Err(FastAtomsError::ConstraintError(_))
        ));
        assert!(matches!(
            FixPlane::new(vec![0], Vec3::default()),
            Err(FastAtomsError::ConstraintError(_))
        ));
        assert!(matches!(
            atoms.set_constraints(vec![Arc::new(FixAtoms::new(vec![0, 9]))]),
            Err(FastAtomsError::ConstraintError(_))
        ));
        assert!(!atoms.has_constraints());

        // Duplicate collapse
        atoms
            .set_constraints(vec![Arc::new(FixAtoms::new(vec![1, 1, 1, 0]))])
            .unwrap();
        assert_eq!(atoms.constraints()[0].indices().len(), 2);
        assert_eq!(atoms.constrained_degrees_of_freedom().unwrap(), 6);

        // FixLine & FixPlane DOF and overlap
        atoms
            .set_constraints(vec![
                Arc::new(FixAtoms::new(vec![0])),
                Arc::new(FixPlane::new(vec![0], Vec3::new(0.0, 0.0, 1.0)).unwrap()),
            ])
            .unwrap();
        assert_eq!(atoms.constrained_degrees_of_freedom().unwrap(), 3);

        atoms
            .set_constraints(vec![
                Arc::new(FixPlane::new(vec![0], Vec3::new(0.0, 0.0, 1.0)).unwrap()),
                Arc::new(FixPlane::new(vec![0], Vec3::new(1.0, 0.0, 0.0)).unwrap()),
            ])
            .unwrap();
        assert_eq!(atoms.constrained_degrees_of_freedom().unwrap(), 2);

        atoms
            .set_constraints(vec![
                Arc::new(FixPlane::new(vec![0], Vec3::new(0.0, 0.0, 1.0)).unwrap()),
                Arc::new(FixPlane::new(vec![0], Vec3::new(0.0, 0.0, 1.0)).unwrap()),
            ])
            .unwrap();
        assert_eq!(atoms.constrained_degrees_of_freedom().unwrap(), 1);

        atoms
            .set_constraints(vec![
                Arc::new(FixPlane::new(vec![0], Vec3::new(0.0, 0.0, 1.0)).unwrap()),
                Arc::new(FixLine::new(vec![0], Vec3::new(1.0, 0.0, 0.0)).unwrap()),
            ])
            .unwrap();
        assert_eq!(atoms.constrained_degrees_of_freedom().unwrap(), 2);

        // Free translations
        atoms.clear_constraints();
        assert_eq!(atoms.free_translations().unwrap(), 3);
        atoms
            .set_constraints(vec![Arc::new(FixAtoms::new(vec![0]))])
            .unwrap();
        assert_eq!(atoms.free_translations().unwrap(), 0);
        atoms
            .set_constraints(vec![Arc::new(
                FixPlane::new(vec![0], Vec3::new(0.0, 0.0, 1.0)).unwrap(),
            )])
            .unwrap();
        assert_eq!(atoms.free_translations().unwrap(), 2);
        atoms
            .set_constraints(vec![Arc::new(
                FixLine::new(vec![0], Vec3::new(0.0, 0.0, 1.0)).unwrap(),
            )])
            .unwrap();
        assert_eq!(atoms.free_translations().unwrap(), 1);

        // Displacement projection keeps atom on its initial plane
        let start = atoms.positions().to_vec();
        atoms
            .set_constraints(vec![Arc::new(
                FixPlane::new(vec![3], Vec3::new(0.0, 0.0, 1.0)).unwrap(),
            )])
            .unwrap();
        let mut moved = start.clone();
        moved[9] += 0.5;
        moved[11] += 0.5;
        atoms.move_to(&moved).unwrap();
        assert_abs_diff_eq!(atoms.position(3).x, start[9] + 0.5, epsilon = 1e-15);
        assert_abs_diff_eq!(atoms.position(3).z, start[11], epsilon = 1e-15);

        // Force projection
        let mut f = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        atoms.adjust_forces(&mut f).unwrap();
        assert_abs_diff_eq!(f[11], 0.0, epsilon = 1e-15);
        assert_abs_diff_eq!(f[9], 10.0, epsilon = 1e-15);
    }

    #[test]
    fn util_text_and_process_work() {
        assert_eq!(util::scan_numbers("-1234.5-6789.0  +1.5e-2"), vec![-1234.5, -6789.0, 0.015]);
        let res = util::run_command("echo hello_fastatoms", &util::ProcessOptions::default()).unwrap();
        assert!(res.ok());
        assert!(res.log_tail.contains("hello_fastatoms"));
    }

    // =========================================================================
    // M2: Atoms tests (from tests/cpp/test_atoms.cpp)
    // =========================================================================

    #[test]
    fn construction_and_species() {
        let atoms = water();
        assert_eq!(atoms.size(), 3);
        assert_eq!(atoms.number(0), 8);
        assert_eq!(atoms.symbol(1).unwrap(), "H");
        assert_eq!(atoms.formula(), "H2O");
        assert_abs_diff_eq!(atoms.mass(0).unwrap(), 15.999, epsilon = 1e-9);

        assert!(Atoms::new(vec![1, 1], vec![0.0, 0.0, 0.0], Cell::default()).is_err());
        assert!(Atoms::from_symbols(&["Xx".into()], vec![0.0, 0.0, 0.0], Cell::default()).is_err());
    }

    #[test]
    fn hill_formula_ordering() {
        let ethanol = Atoms::from_symbols(
            &["O".into(), "H".into(), "C".into(), "H".into(), "C".into(), "H".into()],
            vec![0.0; 18],
            Cell::default(),
        )
        .unwrap();
        assert_eq!(ethanol.formula(), "C2H3O");

        let salt = Atoms::from_symbols(&["Na".into(), "Cl".into()], vec![0.0; 6], Cell::default())
            .unwrap();
        assert_eq!(salt.formula(), "ClNa");
    }

    #[test]
    fn scaled_positions_and_wrap() {
        let mut atoms = Atoms::from_symbols(
            &["Si".into(), "Si".into()],
            vec![0.0, 0.0, 0.0, 1.3575, 1.3575, 1.3575],
            Cell::cubic(5.43),
        )
        .unwrap();
        let scaled = atoms.scaled_positions(false).unwrap();
        assert_abs_diff_eq!(scaled[3], 0.25, epsilon = 1e-12);
        atoms.set_scaled_positions(&scaled).unwrap();
        assert_abs_diff_eq!(atoms.position(1).x, 1.3575, epsilon = 1e-12);
        assert!(water().scaled_positions(false).is_err());

        let mut h = Atoms::from_symbols(
            &["H".into()],
            vec![11.0, -1.0, 5.0],
            Cell::cubic(10.0),
        )
        .unwrap();
        h.wrap(1e-7);
        assert_abs_diff_eq!(h.position(0).x, 1.0, epsilon = 1e-9);
        assert_abs_diff_eq!(h.position(0).y, 9.0, epsilon = 1e-9);
    }

    #[test]
    fn distances_com_rotate_center_repeat_subset_extend_remove() {
        let h2 = Atoms::from_symbols(
            &["H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 9.0, 0.0, 0.0],
            Cell::cubic(10.0),
        )
        .unwrap();
        assert_abs_diff_eq!(h2.distance(0, 1, false).unwrap(), 9.0, epsilon = 1e-12);
        assert_abs_diff_eq!(h2.distance(0, 1, true).unwrap(), 1.0, epsilon = 1e-12);
        let matrix = h2.all_distances(true);
        assert_abs_diff_eq!(matrix[1], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(matrix[0], 0.0, epsilon = 1e-12);
        assert!(h2.distance(0, 5, false).is_err());

        let mut com_atoms = Atoms::from_symbols(
            &["H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            Cell::default(),
        )
        .unwrap();
        assert_abs_diff_eq!(com_atoms.center_of_mass().x, 1.0, epsilon = 1e-12);
        com_atoms.set_number(1, 8).unwrap();
        assert!(com_atoms.center_of_mass().x > 1.5);
        assert_abs_diff_eq!(com_atoms.center_of_geometry().x, 1.0, epsilon = 1e-12);

        let mut pair = Atoms::from_symbols(
            &["H".into(), "H".into()],
            vec![1.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            Cell::default(),
        )
        .unwrap();
        pair.rotate_around(
            std::f64::consts::FRAC_PI_2,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::default(),
        )
        .unwrap();
        assert_abs_diff_eq!(pair.position(0).x, 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(pair.position(0).y, 1.0, epsilon = 1e-12);

        let mut vac = Atoms::from_symbols(
            &["H".into(), "H".into()],
            vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            Cell::default(),
        )
        .unwrap();
        vac.center(5.0, [true, true, true]);
        assert_abs_diff_eq!(vac.cell().lengths().x, 12.0, epsilon = 1e-9);
        assert_abs_diff_eq!(vac.position(0).x, 5.0, epsilon = 1e-9);
        assert_abs_diff_eq!(vac.position(1).x, 7.0, epsilon = 1e-9);

        let mut si = Atoms::from_symbols(&["Si".into()], vec![0.0, 0.0, 0.0], Cell::cubic(5.0))
            .unwrap();
        si.set_tags(&[7]).unwrap();
        let sup = si.repeat(2, 3, 4).unwrap();
        assert_eq!(sup.size(), 24);
        assert_abs_diff_eq!(sup.cell().lengths().x, 10.0, epsilon = 1e-12);
        assert_abs_diff_eq!(sup.cell().lengths().z, 20.0, epsilon = 1e-12);
        assert_abs_diff_eq!(sup.volume(), 125.0 * 24.0, epsilon = 1e-9);
        assert_eq!(sup.tags()[23], 7);
        assert!(si.repeat(0, 1, 1).is_err());

        let mut w = water();
        w.set_charges(&[-0.8, 0.4, 0.4]).unwrap();
        w.set_array("forces", vec![1.5; 9], 3).unwrap();
        let hydrogens = w.subset(&[1, 2]).unwrap();
        assert_eq!(hydrogens.size(), 2);
        assert_eq!(hydrogens.formula(), "H2");
        assert_abs_diff_eq!(hydrogens.charges()[0], 0.4, epsilon = 1e-12);
        assert_eq!(hydrogens.array("forces").unwrap().data.len(), 6);

        let mut combined = w.clone();
        combined.extend(&hydrogens);
        assert_eq!(combined.size(), 5);
        assert_eq!(combined.charges().len(), 5);
        assert_eq!(combined.array("forces").unwrap().data.len(), 15);
        combined.remove(vec![0, 0, 4]).unwrap();
        assert_eq!(combined.size(), 3);
        assert_eq!(combined.formula(), "H3");
    }

    #[test]
    fn velocities_momenta_temperature_and_set_cell_scale() {
        let mut h = Atoms::from_symbols(&["H".into()], vec![0.0, 0.0, 0.0], Cell::default())
            .unwrap();
        assert_abs_diff_eq!(h.kinetic_energy(), 0.0, epsilon = 1e-12);
        h.set_velocities(&[1.0, 0.0, 0.0]).unwrap();
        let m = h.mass(0).unwrap();
        assert_abs_diff_eq!(h.momenta()[0], m, epsilon = 1e-12);
        assert_abs_diff_eq!(h.kinetic_energy(), 0.5 * m, epsilon = 1e-12);
        assert_abs_diff_eq!(
            h.temperature(None),
            2.0 * 0.5 * m / (3.0 * units::kB),
            epsilon = 1e-9
        );
        h.zero_center_of_mass_momentum();
        assert_abs_diff_eq!(h.total_momentum().norm(), 0.0, epsilon = 1e-12);

        let mut si = Atoms::from_symbols(&["Si".into()], vec![1.0, 1.0, 1.0], Cell::cubic(4.0))
            .unwrap();
        si.set_cell_matrix(Mat3::diagonal(8.0, 8.0, 8.0), true)
            .unwrap();
        assert_abs_diff_eq!(si.position(0).x, 2.0, epsilon = 1e-12);
        si.set_cell_matrix(Mat3::diagonal(4.0, 4.0, 4.0), false)
            .unwrap();
        assert_abs_diff_eq!(si.position(0).x, 2.0, epsilon = 1e-12);

        let mut w = water();
        assert!(w.set_array("positions", vec![0.0; 9], 3).is_err());
        assert!(w.set_array("forces", vec![0.0; 8], 3).is_err());
        w.set_array("forces", vec![0.0; 9], 3).unwrap();
        assert!(w.has_array("forces"));
        w.remove_array("forces");
        assert!(!w.has_array("forces"));
    }

    // =========================================================================
    // M2: NeighborList tests (from tests/cpp/test_neighbor_list.cpp)
    // =========================================================================

    type Pair = (i32, i32, i32, i32, i32);

    fn brute_force(atoms: &Atoms, cutoff: f64, self_interaction: bool) -> BTreeSet<Pair> {
        let mut pairs = BTreeSet::new();
        let cell = atoms.cell();
        let m = cell.matrix();
        let mut reach = [0i32; 3];
        if cell.any_pbc() {
            let heights = cell.heights();
            for k in 0..3 {
                if cell.pbc()[k] {
                    reach[k] = (cutoff / heights[k]).ceil() as i32 + 1;
                }
            }
        }
        let cutoff2 = cutoff * cutoff;
        for i in 0..atoms.size() {
            for j in 0..atoms.size() {
                for sx in -reach[0]..=reach[0] {
                    for sy in -reach[1]..=reach[1] {
                        for sz in -reach[2]..=reach[2] {
                            if i == j && sx == 0 && sy == 0 && sz == 0 && !self_interaction {
                                continue;
                            }
                            let offset = m.row(0) * sx as f64
                                + m.row(1) * sy as f64
                                + m.row(2) * sz as f64;
                            let dr = atoms.position(j) + offset - atoms.position(i);
                            if dr.norm2() < cutoff2 {
                                pairs.insert((i as i32, j as i32, sx, sy, sz));
                            }
                        }
                    }
                }
            }
        }
        pairs
    }

    fn to_set(list: &NeighborList) -> BTreeSet<Pair> {
        (0..list.size())
            .map(|k| {
                (
                    list.i[k],
                    list.j[k],
                    list.shifts[3 * k],
                    list.shifts[3 * k + 1],
                    list.shifts[3 * k + 2],
                )
            })
            .collect()
    }

    fn random_structure(nx: usize, cell: Cell, seed: u64, jitter: f64) -> Atoms {
        let mut rng = Mt64::new(seed);
        let mut numbers = Vec::new();
        let mut positions = Vec::new();
        for a in 0..nx {
            for b in 0..nx {
                for c in 0..nx {
                    let s = Vec3::new(
                        (a as f64 + 0.5) / nx as f64,
                        (b as f64 + 0.5) / nx as f64,
                        (c as f64 + 0.5) / nx as f64,
                    );
                    let r = cell.cartesian(s)
                        + Vec3::new(
                            rng.gen_range(-jitter..jitter),
                            rng.gen_range(-jitter..jitter),
                            rng.gen_range(-jitter..jitter),
                        );
                    numbers.push(14);
                    positions.extend_from_slice(&[r.x, r.y, r.z]);
                }
            }
        }
        Atoms::new(numbers, positions, cell).unwrap()
    }

    #[test]
    fn neighbor_list_matches_brute_force_all_geometries() {
        let cu = Atoms::from_symbols(&["Cu".into()], vec![0.0, 0.0, 0.0], Cell::cubic(3.0))
            .unwrap();
        let crystal = cu.repeat(4, 4, 4).unwrap();
        let list = build_neighbor_list_simple(&crystal, 3.1, true).unwrap();
        assert_eq!(list.size(), 6 * crystal.size());
        for a in 0..crystal.size() {
            assert_eq!(list.count(a), 6);
        }
        let wider =
            build_neighbor_list_simple(&crystal, 3.0 * 2.0f64.sqrt() + 0.1, true).unwrap();
        assert_eq!(wider.size(), 18 * crystal.size());

        let cubic = random_structure(3, Cell::cubic(9.0), 11, 0.3);
        assert_eq!(
            to_set(&build_neighbor_list_simple(&cubic, 3.7, true).unwrap()),
            brute_force(&cubic, 3.7, false)
        );

        let triclinic = random_structure(
            3,
            Cell::from_parameters(9.0, 10.0, 11.0, 71.0, 84.0, 105.0, [true; 3]).unwrap(),
            23,
            0.3,
        );
        assert_eq!(
            to_set(&build_neighbor_list_simple(&triclinic, 4.0, true).unwrap()),
            brute_force(&triclinic, 4.0, false)
        );

        let large_cut = random_structure(2, Cell::cubic(4.0), 31, 0.2);
        assert_eq!(
            to_set(&build_neighbor_list_simple(&large_cut, 6.5, true).unwrap()),
            brute_force(&large_cut, 6.5, false)
        );

        let mut slab_cell = Cell::orthorhombic(8.0, 8.0, 30.0);
        slab_cell.set_pbc([true, true, false]);
        let slab = random_structure(3, slab_cell, 47, 0.3);
        assert_eq!(
            to_set(&build_neighbor_list_simple(&slab, 4.5, true).unwrap()),
            brute_force(&slab, 4.5, false)
        );

        let mut cluster = random_structure(3, Cell::cubic(10.0), 53, 0.3);
        cluster.set_pbc_all(false);
        assert_eq!(
            to_set(&build_neighbor_list_simple(&cluster, 4.0, true).unwrap()),
            brute_force(&cluster, 4.0, false)
        );
        let free_cluster =
            Atoms::new(cluster.numbers().to_vec(), cluster.positions().to_vec(), Cell::default())
                .unwrap();
        assert_eq!(
            to_set(&build_neighbor_list_simple(&free_cluster, 4.0, true).unwrap()),
            brute_force(&free_cluster, 4.0, false)
        );
    }

    #[test]
    fn neighbor_list_half_self_per_atom_and_edge_cases() {
        let crystal = random_structure(3, Cell::cubic(9.0), 61, 0.3);
        let full = build_neighbor_list_simple(&crystal, 3.6, true).unwrap();
        let half = build_neighbor_list_simple(&crystal, 3.6, false).unwrap();
        assert_eq!(half.size() * 2, full.size());
        let mut mirrored = BTreeSet::new();
        for k in 0..half.size() {
            let (i, j) = (half.i[k], half.j[k]);
            let (sx, sy, sz) = (
                half.shifts[3 * k],
                half.shifts[3 * k + 1],
                half.shifts[3 * k + 2],
            );
            mirrored.insert((i, j, sx, sy, sz));
            mirrored.insert((j, i, -sx, -sy, -sz));
        }
        assert_eq!(mirrored, to_set(&full));
        assert_eq!(half.coordination_numbers(), full.coordination_numbers());

        let self_cryst = random_structure(2, Cell::cubic(8.0), 67, 0.3);
        let self_nl = build_neighbor_list(
            &self_cryst,
            &NeighborListOptions {
                cutoff: 3.0,
                self_interaction: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(to_set(&self_nl), brute_force(&self_cryst, 3.0, true));

        let mol = water();
        let cutoffs = natural_cutoffs(mol.numbers(), 1.2, 0.2).unwrap();
        let bonds = build_neighbor_list(
            &mol,
            &NeighborListOptions {
                per_atom_cutoffs: cutoffs.clone(),
                full: false,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(bonds.size(), 2);
        let full_bonds = build_neighbor_list(
            &mol,
            &NeighborListOptions {
                per_atom_cutoffs: cutoffs,
                full: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(full_bonds.coordination_numbers(), vec![2, 1, 1]);

        let dimer = Atoms::from_symbols(
            &["Ar".into(), "Ar".into()],
            vec![0.0, 0.0, 0.0, 4.2, 0.0, 0.0],
            Cell::default(),
        )
        .unwrap();
        let pairs = build_neighbor_list_simple(&dimer, 20.0, true).unwrap();
        assert_eq!(pairs.size(), 2);
        assert_abs_diff_eq!(pairs.distances[0], 4.2, epsilon = 1e-12);

        assert!(build_neighbor_list_simple(&crystal, 0.0, true).is_err());
        assert!(build_neighbor_list_simple(&Atoms::default(), 2.0, true)
            .unwrap()
            .empty());
    }

    // =========================================================================
    // M3: Extxyz, Formats, VASP & CIF tests (from tests/cpp/test_extxyz.cpp)
    // =========================================================================

    #[test]
    fn extxyz_comment_properties_and_round_trip() {
        let info = io::parse_comment_line(
            "Lattice=\"1.0 0 0 0 2.0 0 0 0 3.0\" Properties=species:S:1:pos:R:3 pbc=\"T T F\" energy=-1.25 step=7 name=\"a frame\" flag",
        );
        assert_eq!(
            info.at_key("Lattice").unwrap().as_string().unwrap(),
            "1.0 0 0 0 2.0 0 0 0 3.0"
        );
        assert!(info.at_key("energy").unwrap().is_float());
        assert_abs_diff_eq!(
            info.at_key("energy").unwrap().as_double().unwrap(),
            -1.25,
            epsilon = 1e-15
        );
        assert_eq!(info.at_key("step").unwrap().as_int().unwrap(), 7);
        assert_eq!(
            info.at_key("name").unwrap().as_string().unwrap(),
            "a frame"
        );
        assert!(info.at_key("flag").unwrap().as_bool().unwrap());

        let cols = io::parse_properties("species:S:1:pos:R:3:forces:R:3:tags:I:1").unwrap();
        assert_eq!(cols.len(), 4);
        assert_eq!(
            io::format_properties(&cols),
            "species:S:1:pos:R:3:forces:R:3:tags:I:1"
        );
        assert!(io::parse_properties("species:S").is_err());
        assert!(io::parse_properties("species:X:1").is_err());
        assert!(io::parse_properties("species:S:0").is_err());

        for z in 1..=118 {
            let sym = symbol_from_number(z).unwrap();
            let atoms = io::parse_extxyz(
                &format!("1\nProperties=species:S:1:pos:R:3\n{} 0 0 0\n", sym),
                -1,
            )
            .unwrap();
            assert_eq!(atoms.number(0), z);
        }

        let mut atoms = Atoms::default();
        atoms.append(8, Vec3::new(0.0, 0.0, 0.0)).unwrap();
        atoms.append(1, Vec3::new(0.958, 0.0, 0.0)).unwrap();
        atoms.append(1, Vec3::new(-0.24, 0.927, 0.0)).unwrap();
        atoms
            .set_cell_matrix(Mat3::diagonal(10.0, 11.0, 12.0), false)
            .unwrap();
        atoms.set_pbc([true, true, true]);
        atoms
            .set_array(
                "forces",
                vec![0.1, -0.2, 0.3, 0.0, 0.0, 0.0, 1e-17, 2.5e8, -0.5],
                3,
            )
            .unwrap();
        atoms
            .info_mut()
            .insert("energy".to_string(), Value::Float(-1.2345678901234567))
            .unwrap();

        let txt = io::extxyz_string(&atoms, io::ExtxyzOptions::default());
        let back = io::parse_extxyz(&txt, -1).unwrap();
        assert_eq!(back.positions(), atoms.positions());
        assert_eq!(
            back.array("forces").unwrap().data,
            atoms.array("forces").unwrap().data
        );
        assert_eq!(
            back.info().at_key("energy").unwrap().as_double().unwrap(),
            atoms.info().at_key("energy").unwrap().as_double().unwrap()
        );
        assert_eq!(back.cell().matrix(), atoms.cell().matrix());
    }

    #[test]
    fn extxyz_writer_reader_and_formats() {
        let dir = std::env::temp_dir().join(format!("fastatoms-rs-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("traj.extxyz");
        let path_str = path.to_string_lossy().into_owned();

        {
            let mut writer = io::ExtxyzWriter::open(&path_str, io::ExtxyzOptions::default()).unwrap();
            for step in 0..3 {
                let mut info = Value::empty_map();
                info.insert("step".to_string(), Value::Int(step)).unwrap();
                writer.write(&water(), &info).unwrap();
            }
        }
        {
            let mut opts = io::ExtxyzOptions::default();
            opts.append = true;
            let mut writer = io::ExtxyzWriter::open(&path_str, opts).unwrap();
            for step in 3..5 {
                let mut info = Value::empty_map();
                info.insert("step".to_string(), Value::Int(step)).unwrap();
                writer.write(&water(), &info).unwrap();
            }
        }

        let mut reader = io::ExtxyzReader::open(&path_str).unwrap();
        assert_eq!(reader.size().unwrap(), 5);
        assert_eq!(
            reader.at(-1).unwrap().info().at_key("step").unwrap().as_int().unwrap(),
            4
        );
        assert_eq!(
            io::read_extxyz(&path_str, -1)
                .unwrap()
                .info()
                .at_key("step")
                .unwrap()
                .as_int()
                .unwrap(),
            4
        );
        assert!(reader.at(5).is_err());
        assert!(reader.at(-6).is_err());

        assert_eq!(io::format_from_path("a.extxyz"), Format::Extxyz);
        assert_eq!(io::format_from_path("/tmp/a.yaml"), Format::Yaml);
        assert_eq!(io::format_from_path("dump"), Format::Extxyz);
        assert_eq!(io::format_from_name("XYZ").unwrap(), Format::Extxyz);
        assert!(io::format_from_name("pdb").is_err());

        let yaml_path = dir.join("s.yaml");
        let yaml_str = yaml_path.to_string_lossy().into_owned();
        let mut w = water();
        w.set_cell_matrix(Mat3::diagonal(10.0, 10.0, 10.0), false)
            .unwrap();
        io::write(&yaml_str, &w, io::ExtxyzOptions::default()).unwrap();
        assert_eq!(io::read(&yaml_str, -1).unwrap().size(), 3);

        let poscar_txt = io::poscar_to_string(&w, io::PoscarOptions::default()).unwrap();
        let poscar_back = io::parse_poscar(&poscar_txt, "<poscar>").unwrap();
        assert_eq!(poscar_back.size(), 3);

        let cif_txt = io::cif_to_string(&w, io::CifOptions::default()).unwrap();
        let cif_back = io::parse_cif(&cif_txt, "<cif>", 1e-4).unwrap();
        assert_eq!(cif_back.size(), 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    // =========================================================================
    // M9: YAML Input & Examples tests (from tests/cpp/test_yaml.cpp)
    // =========================================================================

    #[test]
    fn yaml_reads_documented_layout_and_round_trips() {
        let text = r#"
structure:
  cell: [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
  pbc: [true, true, false]
  atoms:
    - {symbol: O, position: [0.0, 0.0, 0.0], charge: -0.8}
    - {symbol: H, position: [0.96, 0.0, 0.0], charge: 0.4}
    - {symbol: H, position: [-0.24, 0.93, 0.0], charge: 0.4}

simulation:
  task: md
  calculator:
    name: lennard_jones
    parameters: {epsilon: 0.0103, sigma: 3.4, cutoff: 10.0}
  md:
    ensemble: nvt
    timestep: 0.5
    steps: 1000
    temperature: 300.0
    thermostat: langevin
  output: {trajectory: traj.yaml, interval: 10}
"#;
        let deck = io::read_yaml_string(text).unwrap();
        assert_eq!(deck.atoms.size(), 3);
        assert_eq!(deck.atoms.formula(), "H2O");
        assert_abs_diff_eq!(deck.atoms.volume(), 1000.0, epsilon = 1e-9);
        assert!(deck.atoms.pbc()[0] && !deck.atoms.pbc()[2]);
        assert!(deck.atoms.has_charges());
        assert_abs_diff_eq!(deck.atoms.charges()[0], -0.8, epsilon = 1e-12);

        assert_eq!(deck.simulation.task, Task::MolecularDynamics);
        assert_eq!(deck.simulation.calculator.name, "lennard_jones");
        assert_abs_diff_eq!(
            deck.simulation
                .calculator
                .parameters
                .get_path("sigma")
                .as_double()
                .unwrap(),
            3.4,
            epsilon = 1e-12
        );
        assert_eq!(deck.simulation.md.ensemble, "nvt");
        assert_abs_diff_eq!(deck.simulation.md.timestep_fs, 0.5, epsilon = 1e-12);
        assert_eq!(deck.simulation.md.steps, 1000);
        assert_eq!(
            deck.document
                .get_path("simulation.md.thermostat")
                .as_string()
                .unwrap(),
            "langevin"
        );
    }

    #[test]
    fn yaml_shorthand_constraints_and_errors() {
        let slab = io::read_yaml_string(
            "structure: {cell: [4.0, 4.0, 20.0], pbc: xy, symbols: [Al], positions: [[0, 0, 0]]}",
        )
        .unwrap()
        .atoms;
        assert!(slab.pbc()[0] && slab.pbc()[1] && !slab.pbc()[2]);

        let bare = io::read_yaml_string("symbols: [He]\npositions: [[1.0, 2.0, 3.0]]")
            .unwrap()
            .atoms;
        assert_eq!(bare.size(), 1);
        assert_abs_diff_eq!(bare.position(0).z, 3.0, epsilon = 1e-12);

        let with_constraints = io::read_yaml_string(
            r#"
structure:
  cell: [[15.2, 0, 0], [0, 15.2, 0], [0, 0, 24.0]]
  pbc: xy
  atoms:
    - [Ar, 0.0, 0.0, 0.0]
    - [Ar, 3.8, 0.0, 0.0]
    - [Ar, 0.0, 3.8, 0.0]
    - [Ar, 1.9, 1.9, 2.7]
  constraints:
    - {type: fix_atoms, indices: ["0-1"]}
    - {type: fix_line, indices: [3], direction: z}
    - {type: fix_plane, indices: [2], normal: [0, 0, 1]}
"#,
        )
        .unwrap();
        assert_eq!(with_constraints.atoms.constraints().len(), 3);
        assert_eq!(
            with_constraints.atoms.constrained_degrees_of_freedom().unwrap(),
            9
        );

        let rt = io::read_yaml_string(
            &io::write_yaml_string(&with_constraints.atoms, false).unwrap(),
        )
        .unwrap();
        for k in 0..3 {
            assert_eq!(
                rt.atoms.constraints()[k].to_string(),
                with_constraints.atoms.constraints()[k].to_string()
            );
        }

        assert!(matches!(
            io::read_yaml_string("structure: {symbols: [Zz], positions: [[0,0,0]]}"),
            Err(FastAtomsError::InputError(_))
        ));
        assert!(matches!(
            io::read_yaml_string("structure: {atoms: [{symbol: H}]}"),
            Err(FastAtomsError::InputError(_))
        ));
        assert!(matches!(
            io::read_yaml_file("/nonexistent/path/to/input.yaml"),
            Err(FastAtomsError::InputError(_))
        ));
    }

    #[test]
    fn all_eleven_example_yaml_decks_parse() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples");
        let expected = [
            "argon.yaml",
            "dft_silicon.yaml",
            "md_argon.yaml",
            "mlip_water.yaml",
            "neb_argon.yaml",
            "phonons_argon.yaml",
            "relax_argon.yaml",
            "silicon.yaml",
            "slab.yaml",
            "water_spce.yaml",
            "water.yaml",
        ];
        for name in expected {
            let p = root.join(name);
            let deck = io::read_yaml_file(p.to_str().unwrap())
                .unwrap_or_else(|e| panic!("failed to parse {}: {}", name, e));
            assert!(!deck.atoms.empty(), "{} produced empty atoms", name);
        }
    }

    // =========================================================================
    // M4: Phonon setup tests (from tests/cpp/test_phonon_setup.cpp)
    // =========================================================================

    fn ph_simple_cubic(a: f64) -> Atoms {
        Atoms::new(vec![18], vec![0.0, 0.0, 0.0], Cell::cubic(a)).unwrap()
    }

    fn ph_diamond_silicon(a: f64) -> Atoms {
        let cell = Cell::from_vectors(
            Vec3::new(0.0, 0.5 * a, 0.5 * a),
            Vec3::new(0.5 * a, 0.0, 0.5 * a),
            Vec3::new(0.5 * a, 0.5 * a, 0.0),
            [true, true, true],
        );
        let mut atoms = Atoms::new(vec![14, 14], vec![0.0; 6], cell).unwrap();
        atoms
            .set_scaled_positions(&[0.0, 0.0, 0.0, 0.25, 0.25, 0.25])
            .unwrap();
        atoms
    }

    fn ph_fcc_primitive(a: f64) -> Atoms {
        let cell = Cell::from_vectors(
            Vec3::new(0.0, 0.5 * a, 0.5 * a),
            Vec3::new(0.5 * a, 0.0, 0.5 * a),
            Vec3::new(0.5 * a, 0.5 * a, 0.0),
            [true, true, true],
        );
        Atoms::new(vec![18], vec![0.0, 0.0, 0.0], cell).unwrap()
    }

    #[test]
    fn phonon_setup_hermitian_eigensolver() {
        use num_complex::Complex64;
        use phonon::{hermitian_eigen_default, ComplexMatrix};

        // Real symmetric 2x2
        let mut m = ComplexMatrix::new(2);
        m[(0, 0)] = Complex64::new(2.0, 0.0);
        m[(1, 1)] = Complex64::new(2.0, 0.0);
        m[(0, 1)] = Complex64::new(1.0, 0.0);
        m[(1, 0)] = Complex64::new(1.0, 0.0);
        let res = hermitian_eigen_default(&m);
        assert!(res.converged);
        assert_abs_diff_eq!(res.values[0], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(res.values[1], 3.0, epsilon = 1e-12);

        // Complex Hermitian 2x2
        let mut c = ComplexMatrix::new(2);
        c[(0, 0)] = Complex64::new(1.0, 0.0);
        c[(1, 1)] = Complex64::new(1.0, 0.0);
        c[(0, 1)] = Complex64::new(0.0, 1.0);
        c[(1, 0)] = Complex64::new(0.0, -1.0);
        let res_c = hermitian_eigen_default(&c);
        assert_abs_diff_eq!(res_c.values[0], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(res_c.values[1], 2.0, epsilon = 1e-12);

        // 9x9 Hermitian unitary diagonalisation & trace preservation
        let n = 9;
        let mut a = ComplexMatrix::new(n);
        for i in 0..n {
            a[(i, i)] = Complex64::new(0.5 * (i as f64) - 1.0, 0.0);
            for j in (i + 1)..n {
                let re = (1.7 * ((i + 1) * (j + 2)) as f64).sin();
                let im = (2.3 * ((i + 3) * (j + 1)) as f64).cos();
                a[(i, j)] = Complex64::new(re, im);
                a[(j, i)] = a[(i, j)].conj();
            }
        }
        let eig = hermitian_eigen_default(&a);
        assert!(eig.converged);
        for p in 0..n {
            for q in 0..n {
                let mut val = Complex64::new(0.0, 0.0);
                let mut overlap = Complex64::new(0.0, 0.0);
                for i in 0..n {
                    overlap += eig.vectors[(i, p)].conj() * eig.vectors[(i, q)];
                    for j in 0..n {
                        val += eig.vectors[(i, p)].conj() * a[(i, j)] * eig.vectors[(j, q)];
                    }
                }
                assert_abs_diff_eq!(
                    val.re,
                    if p == q { eig.values[p] } else { 0.0 },
                    epsilon = 1e-9
                );
                assert_abs_diff_eq!(val.im, 0.0, epsilon = 1e-9);
                assert_abs_diff_eq!(overlap.re, if p == q { 1.0 } else { 0.0 }, epsilon = 1e-10);
                assert_abs_diff_eq!(overlap.im, 0.0, epsilon = 1e-10);
            }
        }
        for k in 0..(n - 1) {
            assert!(eig.values[k] <= eig.values[k + 1]);
        }
        let trace: f64 = eig.values.iter().sum();
        let orig_trace: f64 = (0..n).map(|k| a[(k, k)].re).sum();
        assert_abs_diff_eq!(trace, orig_trace, epsilon = 1e-10);

        let id = hermitian_eigen_default(&ComplexMatrix::identity(4));
        for v in id.values {
            assert_abs_diff_eq!(v, 1.0, epsilon = 1e-12);
        }
        assert!(hermitian_eigen_default(&ComplexMatrix::new(0))
            .values
            .is_empty());
        assert_eq!(hermitian_eigen_default(&ComplexMatrix::new(3)).values.len(), 3);
    }

    #[test]
    fn phonon_setup_supercell_and_symmetry() {
        use phonon::{
            find_symmetry, lattice_point_group, make_supercell, make_supercell_diagonal,
            mapping_operation, site_symmetry,
        };

        let unit = ph_diamond_silicon(5.43);
        let map = make_supercell_diagonal(&unit, 2, 2, 2).unwrap();
        assert_eq!(map.cell_count, 8);
        assert_eq!(map.unit_cell_size, 2);
        assert_eq!(map.size(), 16);
        assert_abs_diff_eq!(map.atoms.volume(), 8.0 * unit.volume(), epsilon = 1e-9);
        for k in 0..unit.size() {
            assert_eq!(map.unit_cell_index[k], k);
            assert_eq!(map.lattice_point[k], [0, 0, 0]);
            assert_abs_diff_eq!(
                (map.atoms.position(k) - unit.position(k)).norm(),
                0.0,
                epsilon = 1e-12
            );
        }
        for k in 0..map.size() {
            let expected = unit.position(map.unit_cell_index[k]) + map.lattice_translation[k];
            assert_abs_diff_eq!(
                (map.atoms.position(k) - expected).norm(),
                0.0,
                epsilon = 1e-12
            );
            assert_eq!(
                map.atoms.number(k),
                unit.number(map.unit_cell_index[k])
            );
        }

        let prim = ph_fcc_primitive(5.26);
        let conv = make_supercell(&prim, &Mat3::new(-1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0))
            .unwrap();
        assert_eq!(conv.cell_count, 4);
        assert_eq!(conv.size(), 4);
        assert_abs_diff_eq!(conv.atoms.volume(), 4.0 * prim.volume(), epsilon = 1e-9);
        assert!(conv.atoms.cell().is_orthorhombic(1e-9));
        assert_abs_diff_eq!(conv.atoms.cell().lengths().x, 5.26, epsilon = 1e-9);

        let sc = ph_simple_cubic(3.0);
        assert!(make_supercell(&sc, &Mat3::diagonal(1.5, 1.0, 1.0)).is_err());
        assert!(make_supercell(&sc, &Mat3::diagonal(0.0, 1.0, 1.0)).is_err());
        assert!(make_supercell(&sc, &Mat3::diagonal(-2.0, 1.0, 1.0)).is_err());
        assert!(make_supercell_diagonal(&sc, 0, 1, 1).is_err());

        // Lattice point group orders
        assert_eq!(lattice_point_group(&Cell::cubic(4.0), 1e-5).unwrap().len(), 48);
        assert_eq!(
            lattice_point_group(ph_fcc_primitive(5.26).cell(), 1e-5)
                .unwrap()
                .len(),
            48
        );
        assert_eq!(
            lattice_point_group(&Cell::orthorhombic(4.0, 4.0, 6.0), 1e-5)
                .unwrap()
                .len(),
            16
        );
        assert_eq!(
            lattice_point_group(&Cell::orthorhombic(3.0, 4.0, 5.0), 1e-5)
                .unwrap()
                .len(),
            8
        );
        assert_eq!(
            lattice_point_group(
                &Cell::from_parameters(3.0, 3.0, 5.0, 90.0, 90.0, 120.0, [true; 3]).unwrap(),
                1e-5
            )
            .unwrap()
            .len(),
            24
        );
        assert_eq!(
            lattice_point_group(
                &Cell::from_parameters(3.0, 4.0, 5.0, 71.0, 83.0, 97.0, [true; 3]).unwrap(),
                1e-5
            )
            .unwrap()
            .len(),
            2
        );

        let cubic_sym = find_symmetry(&sc, 1e-5).unwrap();
        assert_eq!(cubic_sym.order(), 48);
        assert_eq!(cubic_sym.independent_atoms.len(), 1);

        let si_sym = find_symmetry(&unit, 1e-5).unwrap();
        assert_eq!(si_sym.order(), 48);
        assert_eq!(si_sym.independent_atoms.len(), 1);
        assert_eq!(si_sym.equivalent_atoms[0], si_sym.equivalent_atoms[1]);
        assert_eq!(site_symmetry(&si_sym, 0).len(), 24);
        assert!(mapping_operation(&si_sym, 0, 1).is_some());

        let sc_sup = make_supercell_diagonal(&sc, 2, 2, 2).unwrap();
        let sym_sup = find_symmetry(&sc_sup.atoms, 1e-5).unwrap();
        assert_eq!(sym_sup.order(), 48 * 8);
        assert_eq!(sym_sup.point_group.len(), 48);
        assert_eq!(
            sym_sup
                .operations
                .iter()
                .filter(|op| op.is_pure_translation(1e-8))
                .count(),
            8
        );

        let mut distorted = ph_diamond_silicon(5.43);
        distorted.positions_mut()[0] += 0.3;
        let dist_sym = find_symmetry(&distorted, 1e-5).unwrap();
        assert!(dist_sym.order() < 48 && dist_sym.order() >= 1);
        assert_eq!(dist_sym.independent_atoms.len(), 1);

        let mut alloy = ph_diamond_silicon(5.43);
        alloy.set_number(1, 32).unwrap();
        let mixed = find_symmetry(&alloy, 1e-5).unwrap();
        assert_eq!(mixed.independent_atoms.len(), 2);
        assert!(mapping_operation(&mixed, 0, 1).is_none());
        assert_eq!(mixed.order(), 24);
    }

    // =========================================================================
    // M4: Crystallographic symmetry tests (from tests/cpp/test_symmetry.cpp)
    // =========================================================================

    #[test]
    fn symmetry_thirty_two_point_groups_and_classification() {
        use std::collections::BTreeSet;
        use symmetry::*;

        let groups = crystallographic_point_groups();
        assert_eq!(groups.len(), 32);

        let mut symbols = BTreeSet::new();
        let mut schoenflies = BTreeSet::new();
        let mut counts = BTreeMap::new();
        for g in groups {
            assert!(symbols.insert(g.symbol.clone()));
            assert!(schoenflies.insert(g.schoenflies.clone()));
            *counts.entry(g.system).or_insert(0) += 1;
        }
        assert_eq!(counts[&CrystalSystem::Triclinic], 2);
        assert_eq!(counts[&CrystalSystem::Monoclinic], 3);
        assert_eq!(counts[&CrystalSystem::Orthorhombic], 3);
        assert_eq!(counts[&CrystalSystem::Tetragonal], 7);
        assert_eq!(counts[&CrystalSystem::Trigonal], 5);
        assert_eq!(counts[&CrystalSystem::Hexagonal], 7);
        assert_eq!(counts[&CrystalSystem::Cubic], 5);

        assert_eq!(
            classify_rotation(&Mat3::identity()).unwrap(),
            RotationType::Identity
        );
        assert_eq!(
            classify_rotation(&Mat3::diagonal(-1.0, -1.0, -1.0)).unwrap(),
            RotationType::Inversion
        );
        assert_eq!(
            classify_rotation(&Mat3::diagonal(1.0, 1.0, -1.0)).unwrap(),
            RotationType::Mirror
        );
        assert_eq!(
            classify_rotation(&Mat3::diagonal(1.0, -1.0, -1.0)).unwrap(),
            RotationType::Two
        );
        assert!(classify_rotation(&Mat3::diagonal(2.0, 1.0, 1.0)).is_err());

        let cases = [
            ("m-3m", build::sc("Po", 3.35).unwrap()),
            ("m-3m", build::fcc("Al", 4.05, false).unwrap()),
            ("m-3m", build::bcc("Fe", 2.87, false).unwrap()),
            ("m-3m", build::fcc("Al", 4.05, true).unwrap()),
            ("m-3m", build::diamond("Si", 5.43, false).unwrap()),
            ("m-3m", build::rocksalt("Na", "Cl", 5.64, false).unwrap()),
            ("m-3m", build::cscl("Cs", "Cl", 4.12).unwrap()),
            ("-43m", build::zincblende("Ga", "As", 5.65, false).unwrap()),
            ("6/mmm", build::hcp("Mg", 3.21, 0.0).unwrap()),
            ("6/mmm", build::graphene(2.46, 15.0, 1, 1).unwrap()),
            ("6/mmm", build::honeycomb(&["C"], 2.46, 15.0, 0.0).unwrap()),
            ("-6m2", build::honeycomb(&["B", "N"], 2.51, 15.0, 0.0).unwrap()),
            (
                "-6m2",
                build::tmd("Mo", "S", build::Phase::H, 0.0, 0.0, 15.0).unwrap(),
            ),
            (
                "-3m",
                build::tmd("Mo", "S", build::Phase::T, 0.0, 0.0, 15.0).unwrap(),
            ),
        ];
        for (expected, atoms) in cases {
            let pg = identify_point_group(&find_symmetry(&atoms, 1e-5).unwrap().point_group)
                .unwrap();
            assert_eq!(pg.symbol, expected);
        }
        assert!(identify_point_group(&[]).is_err());
    }

    #[test]
    fn symmetry_standardization_and_230_space_groups() {
        use std::collections::BTreeSet;
        use symmetry::*;

        // Primitive & conventional round trips
        for (atoms, prim_n, conv_n, centring) in [
            (build::fcc("Al", 4.05, true).unwrap(), 1usize, 4usize, Centring::F),
            (build::bcc("Fe", 2.87, true).unwrap(), 1, 2, Centring::I),
            (build::diamond("Si", 5.43, true).unwrap(), 2, 8, Centring::F),
            (build::rocksalt("Na", "Cl", 5.64, true).unwrap(), 2, 8, Centring::F),
            (build::sc("Po", 3.35).unwrap(), 1, 1, Centring::P),
        ] {
            let prim = primitive_cell(&atoms, 1e-5).unwrap();
            assert_eq!(prim.size(), prim_n);
            assert_abs_diff_eq!(
                prim.size() as f64 / prim.volume(),
                atoms.size() as f64 / atoms.volume(),
                epsilon = 1e-9
            );
            let conv = conventional_cell(&prim, 1e-5).unwrap();
            assert_eq!(conv.size(), conv_n);
            let analysis = analyse_cell(&prim, 1e-5).unwrap();
            assert_eq!(analysis.centring, centring);
            let back = primitive_cell(&conv, 1e-5).unwrap();
            assert_eq!(back.size(), prim_n);
            assert_abs_diff_eq!(back.volume(), prim.volume(), epsilon = 1e-8);
        }

        // Niggli reduction
        let mut skewed = build::sc("Po", 3.0).unwrap();
        let mut skew = Mat3::identity();
        skew[(1, 0)] = 3.0;
        skew[(2, 0)] = -5.0;
        skew[(2, 1)] = 4.0;
        skewed
            .set_cell_matrix(skew * *skewed.cell().matrix(), false)
            .unwrap();
        let niggli = niggli_reduce(&skewed, 1e-5).unwrap();
        let lengths = niggli.cell().lengths();
        assert_abs_diff_eq!(lengths.x, 3.0, epsilon = 1e-8);
        assert_abs_diff_eq!(lengths.y, 3.0, epsilon = 1e-8);
        assert_abs_diff_eq!(lengths.z, 3.0, epsilon = 1e-8);
        assert_abs_diff_eq!(niggli.volume(), 27.0, epsilon = 1e-8);

        // 230 space group table
        let table = space_group_table();
        assert_eq!(table.len(), 230);
        let mut seen = BTreeSet::new();
        for (k, (num, sym)) in table.iter().enumerate() {
            assert_eq!(*num, (k + 1) as i32);
            assert!(seen.insert(sym.clone()));
            assert_eq!(space_group_number(sym), (k + 1) as i32);
            assert_eq!(space_group_symbol((k + 1) as i32).unwrap(), *sym);
        }
        assert_eq!(space_group_symbol(2).unwrap(), "P-1");
        assert_eq!(space_group_symbol(15).unwrap(), "C2/c");
        assert_eq!(space_group_symbol(74).unwrap(), "Imma");
        assert_eq!(space_group_symbol(142).unwrap(), "I4_1/acd");
        assert_eq!(space_group_symbol(167).unwrap(), "R-3c");
        assert_eq!(space_group_symbol(194).unwrap(), "P6_3/mmc");
        assert_eq!(space_group_symbol(230).unwrap(), "Ia-3d");
        assert!(space_group_symbol(0).is_err());
        assert!(space_group_symbol(231).is_err());

        // Famous structures
        let famous = [
            ("Pm-3m", 221, build::sc("Po", 3.35).unwrap()),
            ("Fm-3m", 225, build::fcc("Cu", 3.61, false).unwrap()),
            ("Im-3m", 229, build::bcc("Fe", 2.87, false).unwrap()),
            ("Fd-3m", 227, build::diamond("Si", 5.43, false).unwrap()),
            ("Fm-3m", 225, build::rocksalt("Na", "Cl", 5.64, false).unwrap()),
            ("F-43m", 216, build::zincblende("Ga", "As", 5.65, false).unwrap()),
            ("Pm-3m", 221, build::cscl("Cs", "Cl", 4.12).unwrap()),
            ("P6_3/mmc", 194, build::hcp("Mg", 3.21, 0.0).unwrap()),
            ("P6/mmm", 191, build::graphene(2.46, 15.0, 1, 1).unwrap()),
            (
                "P-6m2",
                187,
                build::tmd("Mo", "S", build::Phase::H, 0.0, 0.0, 15.0).unwrap(),
            ),
            (
                "P-3m1",
                164,
                build::tmd("Mo", "S", build::Phase::T, 0.0, 0.0, 15.0).unwrap(),
            ),
        ];
        for (sym, num, atoms) in famous {
            let sg = analyse(&atoms, 1e-5).unwrap();
            assert_eq!(sg.hermann_mauguin, sym);
            assert_eq!(sg.number, num);
        }

        // Supercell invariance & Wyckoff orbits
        let si_prim = build::diamond("Si", 5.43, false).unwrap();
        for desc in [
            si_prim.clone(),
            build::diamond("Si", 5.43, true).unwrap(),
            si_prim.repeat(2, 1, 1).unwrap(),
            si_prim.repeat(2, 2, 2).unwrap(),
        ] {
            let sg = analyse(&desc, 1e-5).unwrap();
            assert_eq!(sg.number, 227);
            assert_eq!(sg.hermann_mauguin, "Fd-3m");
            assert_eq!(sg.primitive_atoms, 2);
            assert_eq!(sg.conventional_atoms, 8);
        }

        let cu_sg = analyse(&build::fcc("Cu", 3.61, false).unwrap(), 1e-5).unwrap();
        assert_eq!(cu_sg.order(), 48);
        assert_eq!(cu_sg.schoenflies, "Oh-5");

        let salt_sg = analyse(&build::rocksalt("Na", "Cl", 5.64, true).unwrap(), 1e-5).unwrap();
        assert_eq!(salt_sg.wyckoff.len(), 2);
        for w in &salt_sg.wyckoff {
            assert_eq!(w.multiplicity, 4);
            assert_eq!(w.site_symmetry, "m-3m");
        }
        let si_conv_sg = analyse(&build::diamond("Si", 5.43, true).unwrap(), 1e-5).unwrap();
        assert_eq!(si_conv_sg.wyckoff.len(), 1);
        assert_eq!(si_conv_sg.wyckoff[0].multiplicity, 8);
        assert_eq!(si_conv_sg.wyckoff[0].site_symmetry, "-43m");
    }

    // =========================================================================
    // M4: Structure builder tests (from tests/cpp/test_build.cpp)
    // =========================================================================

    fn nearest_neighbour_mic(atoms: &Atoms) -> f64 {
        let mut best = f64::INFINITY;
        for i in 0..atoms.size() {
            for j in (i + 1)..atoms.size() {
                best = best.min(atoms.distance(i, j, true).unwrap());
            }
        }
        best
    }

    fn shortest_bond_cluster(atoms: &Atoms) -> f64 {
        let mut best = f64::INFINITY;
        for i in 0..atoms.size() {
            for j in (i + 1)..atoms.size() {
                best = best.min((atoms.position(i) - atoms.position(j)).norm());
            }
        }
        best
    }

    #[test]
    fn build_bulk_surfaces_2d_tubes_and_clusters() {
        use build::*;
        let a = 4.05;
        assert_eq!(sc("Al", a).unwrap().size(), 1);
        assert_eq!(fcc("Al", a, false).unwrap().size(), 1);
        assert_eq!(fcc("Al", a, true).unwrap().size(), 4);
        assert_eq!(bcc("Al", a, false).unwrap().size(), 1);
        assert_eq!(bcc("Al", a, true).unwrap().size(), 2);
        assert_eq!(diamond("Si", a, false).unwrap().size(), 2);
        assert_eq!(diamond("Si", a, true).unwrap().size(), 8);

        assert_abs_diff_eq!(
            nearest_neighbour_mic(&sc("Al", a).unwrap().repeat(2, 2, 2).unwrap()),
            a,
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            nearest_neighbour_mic(&fcc("Al", a, false).unwrap().repeat(2, 2, 2).unwrap()),
            a / 2.0f64.sqrt(),
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            nearest_neighbour_mic(&bcc("Al", a, false).unwrap().repeat(2, 2, 2).unwrap()),
            a * 3.0f64.sqrt() / 2.0,
            epsilon = 1e-12
        );
        assert_abs_diff_eq!(
            nearest_neighbour_mic(&diamond("Si", a, false).unwrap().repeat(2, 2, 2).unwrap()),
            a * 3.0f64.sqrt() / 4.0,
            epsilon = 1e-12
        );

        assert_eq!(
            build_neighbor_list_simple(&fcc("Al", a, false).unwrap().repeat(3, 3, 3).unwrap(), a * 0.78, true)
                .unwrap()
                .coordination_numbers()[0],
            12
        );
        assert_eq!(
            build_neighbor_list_simple(&hcp("Mg", 3.21, 0.0).unwrap().repeat(3, 3, 3).unwrap(), 3.21 * 1.1, true)
                .unwrap()
                .coordination_numbers()[0],
            12
        );
        assert!(bulk(&["Na"], Lattice::RockSalt, 5.64, 0.0, false).is_err());
        assert!(bulk_element("Cu", "", 0.0, 0.0, false, false).is_ok());

        // Surfaces & adsorbates
        let mut slab = fcc111("Pt", [2, 2, 4], 0.0, 12.0, false).unwrap();
        assert_eq!(slab.size(), 16);
        add_adsorbate_site(&mut slab, &adsorption::molecule("CO").unwrap(), 1.8, Site::FCC, [0.0, 0.0], 0)
            .unwrap();
        assert_eq!(slab.size(), 18);

        // 2D sheets
        let gr = graphene(2.46, 15.0, 1, 1).unwrap();
        assert_eq!(gr.size(), 2);
        assert_abs_diff_eq!(nearest_neighbour_mic(&gr), 2.46 / 3.0f64.sqrt(), epsilon = 1e-12);
        let gr_rect = graphene_rectangular(2.46, 15.0, 1, 1).unwrap();
        assert_eq!(gr_rect.size(), 4);
        assert_abs_diff_eq!(gr_rect.cell().lengths().x, 2.46 * 3.0f64.sqrt(), epsilon = 1e-12);
        let mut mos2 = tmd("Mo", "S", Phase::H, 0.0, 0.0, 15.0).unwrap();
        assert_eq!(mos2.size(), 3);
        set_vacuum(&mut mos2, 20.0).unwrap();
        let zs: Vec<f64> = (0..mos2.size()).map(|i| mos2.position(i).z).collect();
        let span = zs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - zs.iter().copied().fold(f64::INFINITY, f64::min);
        assert_abs_diff_eq!(mos2.cell().lengths().z - span, 20.0, epsilon = 1e-12);

        // Nanotubes
        for (n, m, count, diam) in [(5, 5, 20, 6.78), (10, 0, 40, 7.83), (6, 3, 84, 6.21)] {
            let geom = tube_geometry(n, m, 2.46).unwrap();
            let tube = nanotube(n, m, 1, 2.46, "C", 15.0).unwrap();
            assert_eq!(tube.size(), count);
            assert!(
                (2.0 * geom.radius - diam).abs()
                    <= 5e-3 * (1.0 + (2.0 * geom.radius).abs() + diam.abs())
            );
        }
        let mos2_sheet = tmd("Mo", "S", Phase::H, 0.0, 0.0, 1.0).unwrap();
        let mos2_tube = roll(&mos2_sheet, 10, 0, 1, 15.0).unwrap();
        let axis = mos2_tube.center_of_mass();
        let mut s_radii = Vec::new();
        for i in 0..mos2_tube.size() {
            let p = mos2_tube.position(i) - axis;
            if mos2_tube.symbol(i).unwrap() == "S" {
                s_radii.push((p.x * p.x + p.y * p.y).sqrt());
            }
        }
        let inner = s_radii.iter().copied().fold(f64::INFINITY, f64::min);
        let outer = s_radii.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_abs_diff_eq!(outer - inner, 3.130, epsilon = 1e-9);

        // Magic clusters & Wulff
        let magic = [13usize, 55, 147, 309, 561];
        for (shells, &count) in magic.iter().enumerate() {
            assert_eq!(
                icosahedron("Ag", (shells + 1) as i32, 2.89, 10.0)
                    .unwrap()
                    .size(),
                count
            );
            assert_eq!(
                cuboctahedron("Ag", (shells + 1) as i32, 4.09, 10.0)
                    .unwrap()
                    .size(),
                count
            );
        }
        let deca = decahedron("Ag", 2, 3, 0, 4.09, 10.0).unwrap();
        assert!(deca.size() > 0);
        assert!(
            decahedron("Ag", 3, 4, 1, 4.09, 10.0).unwrap().size()
                < decahedron("Ag", 3, 4, 0, 4.09, 10.0).unwrap().size()
        );
        assert_eq!(equivalent_directions(1, 0, 0).unwrap().len(), 6);
        assert_eq!(equivalent_directions(1, 1, 1).unwrap().len(), 8);
        assert_eq!(equivalent_directions(1, 1, 0).unwrap().len(), 12);
        assert_eq!(equivalent_directions(2, 1, 0).unwrap().len(), 24);
        let cube = wulff(
            "Ag",
            Lattice::FCC,
            4.09,
            &[SurfaceEnergy {
                h: 1,
                k: 0,
                l: 0,
                energy: 1.0,
            }],
            200,
            10.0,
        )
        .unwrap();
        assert_abs_diff_eq!(cube.cell().lengths().x, cube.cell().lengths().y, epsilon = 1e-9);
        assert_abs_diff_eq!(
            shortest_bond_cluster(&cube),
            4.09 / 2.0f64.sqrt(),
            epsilon = 1e-9
        );
    }

    // =========================================================================
    // M6: Electronic, Analysis & Adsorption tests
    // =========================================================================

    fn free_electrons(n: i32) -> electronic::BandStructure {
        let kpoints = electronic::monkhorst_pack(n, n, n, true).unwrap();
        let fold = |x: f64| x - x.round();
        let energies: Vec<f64> = kpoints
            .iter()
            .map(|&k| {
                let f = Vec3::new(fold(k.x), fold(k.y), fold(k.z));
                dot(f, f)
            })
            .collect();
        electronic::BandStructure::new(kpoints, energies, 1, 1, 0.0, Vec::new()).unwrap()
    }

    #[test]
    fn electronic_bands_dos_and_bandpath() {
        use electronic::*;

        // Indirect vs direct gap & shifting
        let kpoints = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.25, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
        ];
        let bands = BandStructure::new(
            kpoints,
            vec![0.0, 3.0, -0.5, 2.5, -1.0, 1.5],
            2,
            1,
            0.5,
            Vec::new(),
        )
        .unwrap();
        let gap = bands.band_gap().unwrap();
        assert!(!gap.metallic && !gap.direct);
        assert_abs_diff_eq!(gap.gap, 1.5, epsilon = 1e-12);
        assert_abs_diff_eq!(gap.direct_gap, 2.5, epsilon = 1e-12);
        assert_abs_diff_eq!(
            bands.shifted().unwrap().band_gap().unwrap().gap,
            gap.gap,
            epsilon = 1e-12
        );

        // Smearing delta normalization & occupation
        let step = 0.002;
        for sm in [
            Smearing::Gaussian,
            Smearing::MethfesselPaxton,
            Smearing::FermiDirac,
        ] {
            let mut area = 0.0;
            let mut x = -40.0;
            while x < 40.0 {
                area += smearing_delta(x + 0.5 * step, sm, 1).unwrap() * step;
                x += step;
            }
            assert_abs_diff_eq!(area, 1.0, epsilon = 1e-5);
            assert_abs_diff_eq!(smearing_occupation(-30.0, sm, 1).unwrap(), 1.0, epsilon = 1e-9);
            assert_abs_diff_eq!(smearing_occupation(30.0, sm, 1).unwrap(), 0.0, epsilon = 1e-9);
            assert_abs_diff_eq!(smearing_occupation(0.0, sm, 1).unwrap(), 0.5, epsilon = 1e-9);
        }
        assert!((0..600).any(|i| {
            smearing_delta((i as f64) * 0.01, Smearing::MethfesselPaxton, 1).unwrap() < -1e-6
        }));

        // Tetrahedron DOS vs free electron sqrt(E)
        let fe = free_electrons(24);
        let opts = DOSOptions {
            emin: 0.0,
            emax: 0.2,
            points: 400,
            width: 0.02,
            ..DOSOptions::default()
        };
        let dos = density_of_states_tetrahedron(&fe, [24, 24, 24], opts, Mat3::identity()).unwrap();
        let mut worst = 0.0f64;
        for (k, &e) in dos.energy.iter().enumerate() {
            if e < 0.03 || e > 0.15 {
                continue;
            }
            let expected = 4.0 * std::f64::consts::PI * e.sqrt();
            worst = worst.max((dos.dos[k] - expected).abs() / expected);
        }
        assert!(worst < 0.05);

        // Sum rule
        let fe12 = free_electrons(12);
        let smeared = density_of_states(
            &fe12,
            DOSOptions {
                points: 2000,
                width: 0.02,
                ..DOSOptions::default()
            },
        )
        .unwrap();
        assert_abs_diff_eq!(*smeared.integrated.last().unwrap(), 2.0, epsilon = 1e-3);

        // Bravais identification and bandpath
        let al = build::fcc("Al", 4.05, false).unwrap();
        assert_eq!(identify_bravais(al.cell(), 1e-5).unwrap(), BravaisLattice::FCC);
        assert_eq!(
            default_path(al.cell(), 1e-5).unwrap(),
            "GXWKGLUWLK,UX"
        );
        let path = bandpath(al.cell(), "GXWK", 60, 1e-5).unwrap();
        assert_eq!(path.special_labels, vec!["G", "X", "W", "K"]);
        assert!(path.size() > 50 && path.size() <= 70);
    }

    #[test]
    fn analysis_rdf_sq_and_surface_tension() {
        use analysis::*;

        let a = 4.05;
        let crystal = build::fcc("Al", a, true).unwrap().repeat(4, 4, 4).unwrap();
        let rdf = radial_distribution(
            &crystal,
            RDFOptions {
                rmax: 7.0,
                bins: 700,
                ..RDFOptions::default()
            },
        )
        .unwrap();
        let mut peaks = Vec::new();
        for k in 1..(rdf.size() - 1) {
            if rdf.g[k] > 1.5 && rdf.g[k] >= rdf.g[k - 1] && rdf.g[k] > rdf.g[k + 1] {
                peaks.push(rdf.r[k]);
            }
        }
        assert_abs_diff_eq!(peaks[0], a / 2.0f64.sqrt(), epsilon = 0.02);
        assert_abs_diff_eq!(peaks[1], a, epsilon = 0.02);

        // Ideal gas flat g(r) & S(q)
        let mut frames = Vec::new();
        for seed in 1..=20 {
            let mut rng = Mt64::new(seed);
            let pos: Vec<f64> = (0..3 * 400).map(|_| rng.gen_range(0.0..25.0)).collect();
            let mut at = Atoms::from_symbols(
                &vec!["Ar".to_string(); 400],
                pos,
                Cell::cubic(25.0),
            )
            .unwrap();
            at.set_pbc([true, true, true]);
            frames.push(at);
        }
        let gas_rdf = radial_distribution_frames(
            &frames,
            RDFOptions {
                rmax: 8.0,
                bins: 40,
                ..RDFOptions::default()
            },
        )
        .unwrap();
        for k in 0..gas_rdf.size() {
            if gas_rdf.r[k] > 2.5 {
                assert!((gas_rdf.g[k] - 1.0).abs() < 0.08);
            }
        }

        // Reciprocal Bragg peaks of FCC
        let sq = structure_factor_reciprocal(&[build::fcc("Al", a, true).unwrap()], 5.0, 500)
            .unwrap();
        let at_q = |target: f64| -> f64 {
            let idx = (0..sq.size())
                .min_by(|&i, &j| (sq.q[i] - target).abs().total_cmp(&(sq.q[j] - target).abs()))
                .unwrap();
            sq.s[idx]
        };
        let two_pi = 2.0 * std::f64::consts::PI;
        assert_abs_diff_eq!(at_q(two_pi * 3.0f64.sqrt() / a), 4.0, epsilon = 1e-6);
        assert_abs_diff_eq!(at_q(two_pi / a), 0.0, epsilon = 1e-9);

        // Debye S(q) and RDF transform agreement on finite frames
        let debye = structure_factor_debye(
            &frames[..5],
            StructureFactorOptions {
                qmin: 1.5,
                qmax: 8.0,
                points: 20,
                ..StructureFactorOptions::default()
            },
        )
        .unwrap();
        assert_eq!(debye.method, "debye");
        assert!(debye.s.iter().all(|&v| (v - 1.0).abs() < 0.25));

        // Surface tension with Lennard-Jones
        let st_formula = surface_tension_from_pressures(
            &[Mat3::diagonal(1.0, 3.0, 10.0)],
            &[20.0],
            2,
        )
        .unwrap();
        assert_abs_diff_eq!(st_formula.gamma, 80.0, epsilon = 1e-12);

        let mut lj_cryst = build::fcc("Ar", 5.26, true).unwrap().repeat(3, 3, 3).unwrap();
        let lj_params = Value::Map(vec![
            ("epsilon".into(), Value::Float(0.0103)),
            ("sigma".into(), Value::Float(3.40)),
            ("cutoff".into(), Value::Float(8.0)),
        ]);
        lj_cryst.set_calculator(Some(Arc::new(Mutex::new(
            LennardJonesCalculator::new(lj_params).unwrap(),
        ))));
        let bulk_st = surface_tension(&mut [lj_cryst.clone()], 2).unwrap();
        assert!(bulk_st.gamma_m_n_per_m.abs() < 1e-6);

        let mut stretched = *lj_cryst.cell().matrix();
        stretched[(2, 2)] *= 1.06;
        lj_cryst.set_cell_matrix(stretched, true).unwrap();
        let stretched_st = surface_tension(&mut [lj_cryst], 2).unwrap();
        assert!(stretched_st.gamma < 0.0);
    }

    #[test]
    fn adsorption_euler_symmetry_orientation_and_coverage() {
        use adsorption::*;

        let opts = SiteOptions {
            height: 1.9,
            ..SiteOptions::default()
        };
        for particle in [
            build::icosahedron("Pt", 2, 2.77, 10.0).unwrap(),
            build::icosahedron("Pt", 3, 2.77, 10.0).unwrap(),
            build::cuboctahedron("Pt", 2, 3.92, 10.0).unwrap(),
            build::cuboctahedron("Pt", 3, 3.92, 10.0).unwrap(),
        ] {
            let finder = AdsorptionFinder::new(particle, opts).unwrap();
            let v = finder.surface_atoms().len() as i32;
            let e = finder.sites_of_type(SiteType::Bridge, false).len() as i32;
            let f = (finder.sites_of_type(SiteType::Hollow, false).len()
                + finder.sites_of_type(SiteType::FourFold, false).len()) as i32;
            assert_eq!(v - e + f, 2);
            assert_eq!(
                finder.sites_of_type(SiteType::Atop, false).len() as i32,
                v
            );
        }

        let ico = AdsorptionFinder::new(build::icosahedron("Pt", 2, 2.77, 10.0).unwrap(), opts)
            .unwrap();
        assert!(ico.sites_of_type(SiteType::FourFold, false).is_empty());
        assert_eq!(ico.sites_of_type(SiteType::Atop, true).len(), 2);

        let cubo =
            AdsorptionFinder::new(build::cuboctahedron("Pt", 2, 3.92, 10.0).unwrap(), opts)
                .unwrap();
        assert_eq!(cubo.sites_of_type(SiteType::FourFold, false).len(), 24);

        // OH orientation along site normal
        let oh = molecule("OH").unwrap();
        let n = ico.surface().size();
        for &site in ico.unique_sites() {
            let dec = ico.place(&oh, site, 0, -1).unwrap();
            let bond = dec.position(n + 1) - dec.position(n);
            let unit = bond / bond.norm();
            assert_abs_diff_eq!(dot(unit, ico.sites()[site].normal), 1.0, epsilon = 1e-9);
            assert_abs_diff_eq!(bond.norm(), 0.97, epsilon = 1e-9);
        }

        // Coverage series spreads out
        let hollows = ico.sites_of_type(SiteType::Hollow, false);
        let series = ico.coverage_series(&molecule("H").unwrap(), &hollows, 8, 0, -1).unwrap();
        assert_eq!(series.len(), 8);
        assert_eq!(series[5].size(), n + 6);
        let sixth = &series[5];
        let mut closest = f64::INFINITY;
        for a in n..sixth.size() {
            for b in (a + 1)..sixth.size() {
                closest = closest.min((sixth.position(a) - sixth.position(b)).norm());
            }
        }
        assert!(closest > 4.0);
    }

    // =========================================================================
    // M5: Forcefields, DFT Calculators (VASP, QE, SIESTA), MLIP & Registry
    // =========================================================================

    struct ScratchDir {
        path: PathBuf,
    }

    impl ScratchDir {
        fn new(stem: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fastatoms-rust-{}-{}-{}",
                stem,
                std::process::id(),
                n
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
        fn path(&self) -> &std::path::Path {
            &self.path
        }
    }

    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn val_map(entries: &[(&str, Value)]) -> Value {
        let mut map = Value::empty_map();
        for (k, v) in entries {
            map.insert((*k).to_string(), v.clone()).unwrap();
        }
        map
    }

    fn fa_close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs() + b.abs())
    }

    static REGISTRY_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn m5_registry_and_custom_calculators() {
        let _guard = REGISTRY_TEST_LOCK.lock().unwrap();
        let empty = Value::empty_map();

        assert_eq!(make_calculator("vasp", &empty).unwrap().lock().unwrap().name(), "vasp");
        assert_eq!(make_calculator("siesta", &empty).unwrap().lock().unwrap().name(), "siesta");
        assert_eq!(make_calculator("espresso", &empty).unwrap().lock().unwrap().name(), "espresso");
        assert_eq!(
            make_calculator("lennard_jones", &empty)
                .unwrap()
                .lock()
                .unwrap()
                .name(),
            "lennard_jones"
        );
        assert_eq!(
            make_calculator("Quantum-Espresso", &empty)
                .unwrap()
                .lock()
                .unwrap()
                .name(),
            "espresso"
        );
        assert_eq!(make_calculator("QE", &empty).unwrap().lock().unwrap().name(), "espresso");
        assert_eq!(make_calculator("pw", &empty).unwrap().lock().unwrap().name(), "espresso");
        assert_eq!(make_calculator("LJ", &empty).unwrap().lock().unwrap().name(), "lennard_jones");
        assert_eq!(make_calculator("VASP", &empty).unwrap().lock().unwrap().name(), "vasp");
        assert_eq!(make_calculator("mace", &empty).unwrap().lock().unwrap().name(), "mace");
        assert_eq!(make_calculator("MatterSim", &empty).unwrap().lock().unwrap().name(), "mattersim");
        assert_eq!(make_calculator("matter-sim", &empty).unwrap().lock().unwrap().name(), "mattersim");
        assert_eq!(make_calculator("mace_mp", &empty).unwrap().lock().unwrap().name(), "mace");
        assert_eq!(make_calculator("allegro", &empty).unwrap().lock().unwrap().name(), "allegro");
        assert_eq!(make_calculator("nequip", &empty).unwrap().lock().unwrap().name(), "nequip");

        assert!(matches!(
            make_calculator("gaussian", &empty),
            Err(FastAtomsError::CalculatorError(_))
        ));

        let names = registered_calculators();
        for expected in [
            "vasp",
            "espresso",
            "siesta",
            "lennard_jones",
            "forcefield",
            "mace",
            "mattersim",
            "chgnet",
            "nequip",
            "allegro",
            "mlip",
        ] {
            assert!(names.iter().any(|n| n == expected), "missing {}", expected);
        }
        assert_eq!(names.len(), 11);

        // Pass parameters through
        let lj = make_calculator("lj", &val_map(&[("epsilon", Value::Float(0.5))])).unwrap();
        assert_abs_diff_eq!(
            lj.lock().unwrap().parameter("epsilon").as_double().unwrap(),
            0.5,
            epsilon = 1e-15
        );

        let spec = crate::io::parameters::CalculatorParameters {
            name: "lennard_jones".to_string(),
            parameters: val_map(&[("sigma", Value::Float(4.0))]),
        };
        let from_spec = make_calculator_from_spec(&spec).unwrap();
        assert_abs_diff_eq!(
            from_spec
                .lock()
                .unwrap()
                .parameter("sigma")
                .as_double()
                .unwrap(),
            4.0,
            epsilon = 1e-15
        );
        assert!(matches!(
            make_calculator_from_spec(&crate::io::parameters::CalculatorParameters::default()),
            Err(FastAtomsError::CalculatorError(_))
        ));

        // Custom registration + cleanup
        register_calculator(
            "test_dummy",
            Arc::new(|p| Ok(Arc::new(Mutex::new(LennardJonesCalculator::new(p.clone())?)))),
        )
        .unwrap();
        assert_eq!(
            make_calculator("test_dummy", &empty)
                .unwrap()
                .lock()
                .unwrap()
                .name(),
            "lennard_jones"
        );
        assert!(make_calculator("Test-Dummy", &empty).is_ok());
        unregister_calculator("test_dummy");
    }

    #[test]
    fn m5_dft_vasp_qe_siesta() {
        const OUTCAR_FIXTURE: &str = r#"
 vasp.6.3.2 18Mar2022 (build Apr 01 2022 12:00:00) complex
 POSCAR found :  1 types and       2 ions

--------------------------------------- Iteration      1(   9)  ---------------

 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.00000        -0.012345      0.023456     -0.034567
      1.35750      1.35750      1.35750         0.012345     -0.023456      0.034567
 -----------------------------------------------------------------------------------
    total drift:                               -0.000000     -0.000000      0.000000

  FORCE on cell =-STRESS in cart. coord.  units (eV):
  Direction    XX          YY          ZZ          XY          YZ          ZX
  ---------------------------------------------------------------------------
  Total      -1.97382    -3.75026    -5.52670     0.19738     0.37503     0.55267
  in kB     -12.34567   -23.45678   -34.56789     1.23456     2.34567     3.45678
  external pressure =      -23.46 kB  Pullay stress =        0.00 kB

  free  energy   TOTEN  =       -10.84567890 eV

  energy  without entropy=      -10.83456789  energy(sigma->0) =      -10.84012340

 E-fermi :   5.67890     XC(G=0):  -9.12340     alpha+bet : -0.56780
 number of electron       8.0000000 magnetization       0.0000000

 reached required accuracy - stopping structural energy minimisation
"#;

        const PW_OUTPUT_FIXTURE: &str = r#"
     Program PWSCF v.7.1 starts on 29Aug2026 at 23:00:00

     number of k points=    10

     the Fermi energy is     6.2345678 ev

!    total energy              =     -22.79981270 Ry
     estimated scf accuracy    <          1.2E-09 Ry
     smearing contrib. (-TS)   =      -0.00123000 Ry
     internal energy E=F+TS    =     -22.79858270 Ry

     convergence has been achieved in   8 iterations

     Forces acting on atoms (cartesian axes, Ry/au):

     atom    1 type  1   force =     0.00100000    0.00200000    0.00300000
     atom    2 type  1   force =    -0.00100000   -0.00200000   -0.00300000

     Total force =     0.005292     Total SCF correction =     0.000001

          total   stress  (Ry/bohr**3)                   (kbar)     P=      -12.34
   0.00010000   0.00002000   0.00003000           14.71        2.94        4.41
   0.00002000   0.00020000   0.00004000            2.94       29.42        5.88
   0.00003000   0.00004000   0.00030000            4.41        5.88       44.13

     JOB DONE.
"#;

        const SIESTA_OUTPUT_FIXTURE: &str = r#"
                           ***********************
                           *  WELCOME TO SIESTA  *
                           ***********************

siesta: E_KS(eV) =             -215.2400

siesta: Atomic forces (eV/Ang):
     1    0.010000    0.020000    0.030000
     2   -0.010000   -0.020000   -0.030000
----------------------------------------
   Tot    0.000000    0.000000    0.000000

siesta: Stress tensor (static) (eV/Ang**3):
        -0.001000     0.000100     0.000200
         0.000100    -0.002000     0.000300
         0.000200     0.000300    -0.003000

siesta: Pressure (static):        320.12345678  kBar

siesta: Program's energy decomposition (eV):
siesta: Ebs     =      -137.393352
siesta: Etot    =      -215.245972
siesta: FreeEng =      -215.246500

siesta: Final energy (eV):
siesta:       Band Struct. =    -137.393352
siesta:         Total =      -215.245972
siesta:         Fermi =        -3.123456

siesta: Job completed
"#;

        const FORCE_STRESS_FIXTURE: &str = r#"   -215.245972
     -0.00003400      0.00000340      0.00000680
      0.00000340     -0.00006800      0.00001020
      0.00000680      0.00001020     -0.00010200
     2
    1   14    0.00036749    0.00073498    0.00110247
    2   14   -0.00036749   -0.00073498   -0.00110247
"#;

        let ry_ev = 13.605693122994;
        let bohr_a = 0.529177210903;
        let kbar_ev_a3 = 0.1 / 160.21766208;

        let si_dimer = || {
            Atoms::from_symbols(
                &["Si".into(), "Si".into()],
                vec![0.0, 0.0, 0.0, 1.3575, 1.3575, 1.3575],
                Cell::cubic(5.43),
            )
            .unwrap()
        };

        // --- VASP ---
        let interleaved = Atoms::from_symbols(
            &["O".into(), "H".into(), "O".into(), "H".into(), "H".into()],
            vec![0.0; 15],
            Cell::cubic(10.0),
        )
        .unwrap();
        let layout = vasp_species_layout(&interleaved).unwrap();
        assert_eq!(layout.symbols, vec!["O", "H"]);
        assert_eq!(layout.counts, vec![2, 3]);
        assert_eq!(layout.order, vec![0, 2, 1, 3, 4]);

        let vasp_default = VaspCalculator::default();
        let poscar = vasp_default
            .poscar_string(&si_dimer(), &vasp_species_layout(&si_dimer()).unwrap())
            .unwrap();
        let poscar_lines = util::split_lines(&poscar);
        assert_eq!(poscar_lines.len(), 10);
        assert_abs_diff_eq!(util::scan_numbers(&poscar_lines[1])[0], 1.0, epsilon = 1e-12);
        assert_abs_diff_eq!(util::scan_numbers(&poscar_lines[2])[0], 5.43, epsilon = 1e-12);
        assert!(poscar_lines[5].contains("Si"));
        assert_abs_diff_eq!(util::scan_numbers(&poscar_lines[6])[0], 2.0, epsilon = 1e-12);
        assert_eq!(util::trim(&poscar_lines[7]), "Direct");

        let ordered_atoms = Atoms::from_symbols(
            &["H".into(), "O".into(), "H".into()],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            Cell::cubic(10.0),
        )
        .unwrap();
        let ordered_poscar_lines = util::split_lines(
            &vasp_default
                .poscar_string(&ordered_atoms, &vasp_species_layout(&ordered_atoms).unwrap())
                .unwrap(),
        );
        assert!(ordered_poscar_lines[5].contains('H'));
        assert_abs_diff_eq!(util::scan_numbers(&ordered_poscar_lines[8])[0], 0.1, epsilon = 1e-12);
        assert_abs_diff_eq!(util::scan_numbers(&ordered_poscar_lines[9])[0], 0.2, epsilon = 1e-12);
        assert_abs_diff_eq!(util::scan_numbers(&ordered_poscar_lines[10])[0], 0.0, epsilon = 1e-12);

        let vasp_cfg = VaspCalculator::new(val_map(&[
            ("xc", Value::String("pbe".into())),
            ("encut", Value::Float(420.0)),
            ("ismear", Value::Int(0)),
            ("sigma", Value::Float(0.05)),
            ("lwave", Value::Bool(false)),
            ("kpts", Value::List(vec![Value::Int(4), Value::Int(4), Value::Int(2)])),
            ("gamma", Value::Bool(false)),
        ]))
        .unwrap();
        let incar = vasp_cfg.incar_string(&default_properties()).unwrap();
        assert!(incar.contains("GGA = PE"));
        assert!(incar.contains("ENCUT = 420"));
        assert!(incar.contains("ISMEAR = 0"));
        assert!(incar.contains("SIGMA = 0.05"));
        assert!(incar.contains("LWAVE = .FALSE."));
        assert!(incar.contains("ISIF = 2"));
        assert!(!incar.contains("KPTS"));
        assert!(!incar.contains("XC"));

        let kpts = vasp_cfg.kpoints_string().unwrap();
        assert!(kpts.contains("Monkhorst-Pack"));
        let kpts_lines = util::split_lines(&kpts);
        let grid = util::scan_numbers(&kpts_lines[3]);
        assert_eq!(grid.len(), 3);
        assert_abs_diff_eq!(grid[0], 4.0, epsilon = 1e-12);
        assert_abs_diff_eq!(grid[2], 2.0, epsilon = 1e-12);

        let ksp = VaspCalculator::new(val_map(&[("kspacing", Value::Float(0.25))])).unwrap();
        assert!(ksp.kpoints_string().unwrap().is_empty());
        assert!(ksp.incar_string(&[]).unwrap().contains("KSPACING = 0.25"));
        assert!(vasp_default.kpoints_string().unwrap().contains("Gamma"));

        let bad_xc =
            VaspCalculator::new(val_map(&[("xc", Value::String("not-a-functional".into()))]))
                .unwrap();
        assert!(matches!(bad_xc.incar_string(&[]), Err(FastAtomsError::CalculatorError(_))));

        let parsed_outcar = VaspCalculator::parse_outcar(OUTCAR_FIXTURE).unwrap();
        assert_abs_diff_eq!(parsed_outcar.energy.unwrap(), -10.84012340, epsilon = 1e-10);
        assert_abs_diff_eq!(parsed_outcar.free_energy.unwrap(), -10.84567890, epsilon = 1e-10);
        assert_eq!(parsed_outcar.forces.len(), 6);
        assert_abs_diff_eq!(parsed_outcar.forces[0], -0.012345, epsilon = 1e-12);
        assert_abs_diff_eq!(parsed_outcar.forces[2], -0.034567, epsilon = 1e-12);
        let vs = parsed_outcar.stress.unwrap();
        assert_abs_diff_eq!(vs[0], 12.34567 * kbar_ev_a3, epsilon = 1e-10);
        assert_abs_diff_eq!(vs[3], -2.34567 * kbar_ev_a3, epsilon = 1e-10);
        assert_abs_diff_eq!(vs[5], -1.23456 * kbar_ev_a3, epsilon = 1e-10);
        assert_abs_diff_eq!(parsed_outcar.magmom.unwrap(), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(
            parsed_outcar.extra.find("fermi_energy").unwrap().as_double().unwrap(),
            5.67890,
            epsilon = 1e-10
        );
        assert!(parsed_outcar.extra.find("converged").unwrap().as_bool().unwrap());
        assert_eq!(parsed_outcar.extra.find("ionic_steps").unwrap().as_int().unwrap(), 1);
        assert_eq!(parsed_outcar.extra.find("electronic_steps").unwrap().as_int().unwrap(), 9);

        // Stub end-to-end VASP run + force reordering + POTCAR library
        {
            let scratch = ScratchDir::new("vasp-run");
            util::write_text_file(&scratch.path().join("OUTCAR.reference"), OUTCAR_FIXTURE).unwrap();
            util::write_text_file(
                &scratch.path().join("stub_vasp.sh"),
                "#!/bin/sh\necho \"stub\"\ncp OUTCAR.reference OUTCAR\n",
            )
            .unwrap();
            let mut atoms = si_dimer();
            let calc = Arc::new(Mutex::new(
                VaspCalculator::new(val_map(&[
                    ("directory", Value::String(scratch.path().to_string_lossy().into_owned())),
                    ("command", Value::String("sh stub_vasp.sh".into())),
                    ("write_potcar", Value::Bool(false)),
                    ("encut", Value::Float(300.0)),
                    ("kpts", Value::Int(4)),
                ]))
                .unwrap(),
            ));
            atoms.set_calculator(Some(calc.clone()));
            assert_abs_diff_eq!(atoms.get_potential_energy(false).unwrap(), -10.84012340, epsilon = 1e-10);
            assert!(scratch.path().join("POSCAR").is_file());
            assert!(scratch.path().join("INCAR").is_file());
            assert!(scratch.path().join("KPOINTS").is_file());
            assert!(scratch.path().join("vasp.log").is_file());
            assert_eq!(atoms.get_forces().unwrap().len(), 6);
            assert_eq!(calc.lock().unwrap().call_count(), 1);
        }

        {
            let scratch = ScratchDir::new("vasp-order");
            let outcar = r#"
 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.0  0.0  0.0        1.0   0.0   0.0
      0.0  0.0  0.0        2.0   0.0   0.0
      0.0  0.0  0.0        3.0   0.0   0.0
 -----------------------------------------------------------------------------------
  free  energy   TOTEN  =       -1.00000000 eV
  energy  without entropy=      -1.0  energy(sigma->0) =      -1.00000000
"#;
            util::write_text_file(&scratch.path().join("OUTCAR.reference"), outcar).unwrap();
            util::write_text_file(
                &scratch.path().join("stub_vasp.sh"),
                "#!/bin/sh\ncp OUTCAR.reference OUTCAR\n",
            )
            .unwrap();
            let mut atoms = Atoms::from_symbols(
                &["H".into(), "O".into(), "H".into()],
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
                Cell::cubic(10.0),
            )
            .unwrap();
            let calc = Arc::new(Mutex::new(
                VaspCalculator::new(val_map(&[
                    ("directory", Value::String(scratch.path().to_string_lossy().into_owned())),
                    ("command", Value::String("sh stub_vasp.sh".into())),
                    ("write_potcar", Value::Bool(false)),
                ]))
                .unwrap(),
            ));
            atoms.set_calculator(Some(calc));
            let forces = atoms.get_forces().unwrap();
            assert_abs_diff_eq!(forces[0], 1.0, epsilon = 1e-12);
            assert_abs_diff_eq!(forces[3], 3.0, epsilon = 1e-12);
            assert_abs_diff_eq!(forces[6], 2.0, epsilon = 1e-12);
        }

        {
            let scratch = ScratchDir::new("vasp-pp");
            let library = scratch.path().join("pp");
            util::write_text_file(
                &library.join("potpaw_PBE").join("Si").join("POTCAR"),
                "PAW_PBE Si 05Jan2001\n",
            )
            .unwrap();
            util::write_text_file(
                &library.join("potpaw_PBE").join("O_s").join("POTCAR"),
                "PAW_PBE O_s 07Sep2000\n",
            )
            .unwrap();
            let atoms =
                Atoms::from_symbols(&["Si".into(), "O".into()], vec![0.0; 6], Cell::cubic(10.0))
                    .unwrap();
            let mut calc = VaspCalculator::new(val_map(&[
                ("directory", Value::String(scratch.path().to_string_lossy().into_owned())),
                ("pp_path", Value::String(library.to_string_lossy().into_owned())),
                ("setups", val_map(&[("O", Value::String("_s".into()))])),
            ]))
            .unwrap();
            calc.write_inputs(&atoms, std::path::Path::new(""), &default_properties())
                .unwrap();
            let potcar = util::read_text_file(&scratch.path().join("POTCAR")).unwrap();
            let si_pos = potcar.find("PAW_PBE Si").unwrap();
            let o_pos = potcar.find("PAW_PBE O_s").unwrap();
            assert!(si_pos < o_pos);
        }

        // --- Quantum ESPRESSO ---
        assert_eq!(QuantumEspressoCalculator::namelist_for("calculation"), "control");
        assert_eq!(QuantumEspressoCalculator::namelist_for("ecutwfc"), "system");
        assert_eq!(QuantumEspressoCalculator::namelist_for("conv_thr"), "electrons");
        assert_eq!(QuantumEspressoCalculator::namelist_for("ion_dynamics"), "ions");
        assert_eq!(QuantumEspressoCalculator::namelist_for("press"), "cell");
        assert_eq!(QuantumEspressoCalculator::namelist_for("ECUTRHO"), "system");
        assert_eq!(QuantumEspressoCalculator::namelist_for("some_new_flag"), "system");

        let qe = QuantumEspressoCalculator::new(val_map(&[
            (
                "pseudopotentials",
                val_map(&[("Si", Value::String("Si.pbe-n-kjpaw_psl.1.0.0.UPF".into()))]),
            ),
            ("pseudo_dir", Value::String("/opt/pseudos".into())),
            ("ecutwfc", Value::Float(40.0)),
            ("conv_thr", Value::Float(1.0e-8)),
            ("occupations", Value::String("smearing".into())),
            ("kpts", Value::List(vec![Value::Int(4), Value::Int(4), Value::Int(4)])),
            ("kpts_shift", Value::List(vec![Value::Int(1), Value::Int(1), Value::Int(1)])),
        ]))
        .unwrap();
        let qe_in = qe.input_string(&si_dimer(), &default_properties()).unwrap();
        assert!(qe_in.contains("&CONTROL"));
        assert!(qe_in.contains("calculation          = 'scf'"));
        assert!(qe_in.contains("pseudo_dir           = '/opt/pseudos'"));
        assert!(qe_in.contains("tprnfor              = .true."));
        assert!(qe_in.contains("tstress              = .true."));
        assert!(qe_in.contains("&SYSTEM"));
        assert!(qe_in.contains("ibrav                = 0"));
        assert!(qe_in.contains("ecutwfc              = 40"));
        assert!(qe_in.contains("&ELECTRONS"));
        assert!(qe_in.contains("conv_thr             = 1e-08"));
        assert!(qe_in.contains("K_POINTS automatic"));
        assert!(qe_in.contains("4 4 4 1 1 1"));

        let parsed_pw = QuantumEspressoCalculator::parse_output_text(PW_OUTPUT_FIXTURE).unwrap();
        assert_abs_diff_eq!(parsed_pw.energy.unwrap(), -22.79981270 * ry_ev, epsilon = 1e-8);
        let fscale = ry_ev / bohr_a;
        assert_abs_diff_eq!(parsed_pw.forces[0], 0.001 * fscale, epsilon = 1e-10);
        let sscale = -ry_ev / (bohr_a * bohr_a * bohr_a);
        let pws = parsed_pw.stress.unwrap();
        assert_abs_diff_eq!(pws[0], 0.0001 * sscale, epsilon = 1e-10);
        assert_abs_diff_eq!(pws[3], 0.00004 * sscale, epsilon = 1e-10);
        assert_abs_diff_eq!(pws[5], 0.00002 * sscale, epsilon = 1e-10);
        assert!(parsed_pw.extra.find("job_done").unwrap().as_bool().unwrap());

        // --- SIESTA ---
        let si_o_si = Atoms::from_symbols(
            &["Si".into(), "O".into(), "Si".into()],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
            Cell::cubic(10.0),
        )
        .unwrap();
        let siesta = SiestaCalculator::new(val_map(&[
            ("label", Value::String("quartz".into())),
            ("xc", Value::String("pbe".into())),
            ("mesh_cutoff", Value::Float(250.0)),
            ("kpts", Value::List(vec![Value::Int(2), Value::Int(2), Value::Int(3)])),
            ("dm_tolerance", Value::Float(1.0e-4)),
            ("max_scf_iterations", Value::Int(200)),
        ]))
        .unwrap();
        let fdf = siesta.fdf_string(&si_o_si).unwrap();
        assert!(fdf.contains("SystemLabel     quartz"));
        assert!(fdf.contains("1  14  Si"));
        assert!(fdf.contains("2  8  O"));
        assert!(fdf.contains("XC.functional  GGA"));
        assert!(fdf.contains("MeshCutoff     250.0 Ry"));
        assert!(fdf.contains("dm.tolerance  0.0001"));
        assert!(fdf.contains("max.scf.iterations  200"));

        let mut parsed_siesta = SiestaCalculator::parse_output_text(SIESTA_OUTPUT_FIXTURE).unwrap();
        assert_abs_diff_eq!(parsed_siesta.energy.unwrap(), -215.245972, epsilon = 1e-9);
        assert_abs_diff_eq!(parsed_siesta.free_energy.unwrap(), -215.246500, epsilon = 1e-9);
        assert!(parsed_siesta.extra.find("job_completed").unwrap().as_bool().unwrap());
        SiestaCalculator::parse_force_stress(FORCE_STRESS_FIXTURE, &mut parsed_siesta);
        assert_abs_diff_eq!(parsed_siesta.forces[0], 0.00036749 * fscale, epsilon = 1e-9);

        // Command resolution
        assert_eq!(vasp_default.command(), "vasp_std");
        assert_eq!(siesta.command(), "siesta < quartz.fdf > quartz.out");
    }

    #[test]
    fn m5_ewald_water_and_forcefield() {
        let rocksalt = |a: f64| {
            let mut at = Atoms::default();
            let cation = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]];
            let anion = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5], [0.5, 0.5, 0.5]];
            for s in cation {
                at.append(11, Vec3::new(s[0] * a, s[1] * a, s[2] * a)).unwrap();
            }
            for s in anion {
                at.append(17, Vec3::new(s[0] * a, s[1] * a, s[2] * a)).unwrap();
            }
            at.set_cell(Cell::cubic(a), false).unwrap();
            at
        };
        let rocksalt_top = |at: &Atoms| {
            let mut top = Topology::new(at.size());
            for i in 0..at.size() {
                top.set_charge(i, if at.number(i) == 11 { 1.0 } else { -1.0 })
                    .unwrap();
            }
            top
        };
        let ewald_e = |at: &Atoms, top: &Topology, alpha: f64, cutoff: f64| -> f64 {
            let mut solver = Ewald::new(EwaldParameters {
                accuracy: 1.0e-10,
                alpha,
                real_cutoff: cutoff,
                kcutoff: 0.0,
            })
            .unwrap();
            solver.prepare(at).unwrap();
            let pairs = build_neighbor_list(
                at,
                &NeighborListOptions {
                    cutoff: solver.real_cutoff(),
                    full: true,
                    store_vectors: false,
                    store_distances: false,
                    ..NeighborListOptions::default()
                },
            )
            .unwrap();
            solver
                .compute(at, top, &pairs, false, false)
                .unwrap()
                .energy
                .total()
        };

        // 1. NaCl Madelung constant
        let a = 5.64;
        let rs = rocksalt(a);
        let rs_top = rocksalt_top(&rs);
        let nearest = 0.5 * a;
        let expected = -4.0 * 1.7475645946331821 * units::coulomb / nearest;
        let e_nacl = ewald_e(&rs, &rs_top, 0.0, 0.0);
        assert!(fa_close(e_nacl, expected, 1e-9));
        let madelung = -e_nacl * nearest / (4.0 * units::coulomb);
        assert!(fa_close(madelung, 1.7475645946331821, 1e-9));

        // 2. Independence of splitting alpha
        let tol_alpha = (-(2.0e-12f64).ln()).sqrt();
        for alpha in [0.8, 1.0, 1.2, 1.5, 2.0] {
            let e = ewald_e(&rs, &rs_top, alpha, tol_alpha / alpha);
            assert!(fa_close(e, expected, 1e-8));
        }

        // 3. Ewald forces & stress vs finite differences
        let mut jittered = rocksalt(a);
        jittered.set_position(0, jittered.position(0) + Vec3::new(0.21, -0.13, 0.07));
        jittered.set_position(5, jittered.position(5) + Vec3::new(-0.11, 0.09, 0.15));
        let mut solver = Ewald::new(EwaldParameters {
            accuracy: 1.0e-12,
            real_cutoff: 8.0,
            ..EwaldParameters::default()
        })
        .unwrap();
        solver.prepare(&jittered).unwrap();
        let pairs = build_neighbor_list(
            &jittered,
            &NeighborListOptions {
                cutoff: 8.0,
                full: true,
                store_vectors: false,
                store_distances: false,
                ..NeighborListOptions::default()
            },
        )
        .unwrap();
        let res = solver.compute(&jittered, &rs_top, &pairs, true, true).unwrap();
        let h = 1.0e-6;
        for atom in [0usize, 3, 5] {
            for axis in 0..3 {
                let mut plus = jittered.clone();
                let mut minus = jittered.clone();
                let mut dv = Vec3::default();
                dv[axis] = h;
                plus.set_position(atom, plus.position(atom) + dv);
                minus.set_position(atom, minus.position(atom) - dv);
                let num = -(ewald_e(&plus, &rs_top, 0.0, 8.0) - ewald_e(&minus, &rs_top, 0.0, 8.0))
                    / (2.0 * h);
                assert!(fa_close(res.forces[3 * atom + axis], num, 1e-6));
            }
        }
        let vol = jittered.cell().matrix().determinant().abs();
        let voigt = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];
        for (comp, (ax, bx)) in voigt.into_iter().enumerate() {
            let strained = |amt: f64| {
                let mut def = Mat3::identity();
                def[(ax, bx)] += 0.5 * amt;
                def[(bx, ax)] += 0.5 * amt;
                let mut copy = jittered.clone();
                copy.set_cell_matrix(*jittered.cell().matrix() * def, false)
                    .unwrap();
                for i in 0..copy.size() {
                    copy.set_position(i, jittered.position(i) * def);
                }
                ewald_e(&copy, &rs_top, 0.0, 8.0)
            };
            let num = (strained(h) - strained(-h)) / (2.0 * h) / vol;
            assert!(fa_close(res.stress[comp], num, 2e-6));
        }

        // 4. Water models & topology
        let spc = water_model("spc").unwrap();
        let spce = water_model("spc/e").unwrap();
        let tip3p = water_model("tip3p").unwrap();
        assert_eq!(spce.name, "spce");
        assert!(fa_close(spc.dipole_moment(), 2.27, 2e-3));
        assert!(fa_close(spce.dipole_moment(), 2.35, 2e-3));
        assert!(fa_close(tip3p.dipole_moment(), 2.35, 5e-3));
        assert!(matches!(water_model("mercury"), Err(FastAtomsError::ForcefieldError(_))));
        assert!(water_model_names().len() >= 3);

        let wbox = water_box(spce, 32, 0.997, 42).unwrap();
        assert_eq!(wbox.size(), 96);
        let wtop = water_topology(&wbox, spce).unwrap();
        assert_eq!(wtop.molecules().len(), 32);
        assert_eq!(wtop.constraints().len(), 96);
        assert_eq!(wtop.excluded_pairs().len(), 96);
        assert_abs_diff_eq!(wtop.net_charge(), 0.0, epsilon = 1e-12);

        // 5. ForcefieldCalculator forces, terms, isolated molecule & dimer
        let mut box_ff = water_box(spce, 32, 0.997, 7).unwrap();
        box_ff.set_position(0, box_ff.position(0) + Vec3::new(0.13, -0.07, 0.05));
        box_ff.set_position(4, box_ff.position(4) + Vec3::new(-0.09, 0.11, -0.06));
        let ff_params = val_map(&[
            ("model", Value::String("spce".into())),
            ("accuracy", Value::Float(1.0e-12)),
            ("cutoff", Value::Float(4.5)),
        ]);
        box_ff.set_calculator(Some(Arc::new(Mutex::new(
            ForcefieldCalculator::new(ff_params.clone()).unwrap(),
        ))));
        let forces = box_ff.get_forces().unwrap();
        for atom in [0usize, 1, 4] {
            for axis in 0..3 {
                let mut plus = box_ff.clone();
                let mut minus = box_ff.clone();
                let mut dv = Vec3::default();
                dv[axis] = h;
                plus.set_position(atom, plus.position(atom) + dv);
                minus.set_position(atom, minus.position(atom) - dv);
                plus.set_calculator(Some(Arc::new(Mutex::new(
                    ForcefieldCalculator::new(ff_params.clone()).unwrap(),
                ))));
                minus.set_calculator(Some(Arc::new(Mutex::new(
                    ForcefieldCalculator::new(ff_params.clone()).unwrap(),
                ))));
                let num = -(plus.get_potential_energy(false).unwrap()
                    - minus.get_potential_energy(false).unwrap())
                    / (2.0 * h);
                assert!(fa_close(forces[3 * atom + axis], num, 1e-5));
            }
        }

        // Isolated molecule exclusion check
        let mut prev_coul = 0.0;
        for bx in [15.0, 30.0] {
            let mut mol = water_molecule(spce, bx).unwrap();
            let calc = Arc::new(Mutex::new(
                ForcefieldCalculator::new(val_map(&[
                    ("model", Value::String("spce".into())),
                    ("accuracy", Value::Float(1.0e-10)),
                ]))
                .unwrap(),
            ));
            mol.set_calculator(Some(calc.clone()));
            let _ = mol.get_potential_energy(false).unwrap();
            let coul = calc.lock().unwrap().breakdown().coulomb.total().abs();
            assert!(coul < 1.0e-2);
            if prev_coul > 0.0 {
                assert!(fa_close(prev_coul / coul, 8.0, 0.15));
            }
            prev_coul = coul;
        }
    }

    #[test]
    fn m5_mlip_graph_stub_and_config() {
        struct StubBackend {
            info: ModelInfo,
            epsilon: f64,
            sigma: f64,
            evaluations: usize,
        }
        impl Backend for StubBackend {
            fn info(&self) -> &ModelInfo {
                &self.info
            }
            fn evaluate(
                &mut self,
                graph: &Graph,
                need_forces: bool,
                need_stress: bool,
            ) -> Result<Prediction> {
                self.evaluations += 1;
                let mut pred = Prediction {
                    forces: vec![0.0; 3 * graph.natoms],
                    ..Prediction::default()
                };
                let rc = self.info.cutoff;
                let sr6_c = (self.sigma / rc).powi(6);
                let shift = 4.0 * self.epsilon * (sr6_c * sr6_c - sr6_c);
                let mut virial = [0.0f64; 9];
                let m = graph.nedges();
                let rec = graph.receivers();
                let snd = graph.senders();
                for e in 0..m {
                    let i = rec[e] as usize;
                    let j = snd[e] as usize;
                    let mut d = [0.0f64; 3];
                    for axis in 0..3 {
                        let mut sh = 0.0;
                        for k in 0..3 {
                            sh += graph.unit_shifts[3 * e + k] * graph.cell.m[3 * k + axis];
                        }
                        d[axis] = graph.positions[3 * j + axis] + sh - graph.positions[3 * i + axis];
                    }
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if r2 >= rc * rc || r2 == 0.0 {
                        continue;
                    }
                    let inv2 = self.sigma * self.sigma / r2;
                    let inv6 = inv2 * inv2 * inv2;
                    pred.energy += 0.5 * (4.0 * self.epsilon * (inv6 * inv6 - inv6) - shift);
                    let mag = 24.0 * self.epsilon * (2.0 * inv6 * inv6 - inv6) / r2;
                    for a in 0..3 {
                        pred.forces[3 * i + a] -= mag * d[a];
                        for b in 0..3 {
                            virial[3 * a + b] += 0.5 * mag * d[a] * d[b];
                        }
                    }
                }
                let vol = graph.cell.determinant().abs();
                if need_stress && vol > 0.0 {
                    pred.stress = [
                        -virial[0] / vol,
                        -virial[4] / vol,
                        -virial[8] / vol,
                        -0.5 * (virial[5] + virial[7]) / vol,
                        -0.5 * (virial[2] + virial[6]) / vol,
                        -0.5 * (virial[1] + virial[3]) / vol,
                    ];
                    pred.has_stress = true;
                }
                pred.has_forces = need_forces;
                Ok(pred)
            }
        }
        let make_stub = || {
            Arc::new(Mutex::new(StubBackend {
                info: ModelInfo {
                    family: "stub".into(),
                    path: "analytic".into(),
                    backend: "stub".into(),
                    cutoff: 8.5,
                    species: vec![18, 1, 8],
                    provides_forces: true,
                    provides_stress: true,
                    ..ModelInfo::default()
                },
                epsilon: 0.0103,
                sigma: 3.40,
                evaluations: 0,
            }))
        };

        let ar_crystal = |a: f64, repeat: usize| {
            let mut at = Atoms::default();
            for s in [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]] {
                at.append(18, Vec3::new(s[0] * a, s[1] * a, s[2] * a)).unwrap();
            }
            at.set_cell(Cell::cubic(a), false).unwrap();
            if repeat > 1 {
                at.repeat(repeat, repeat, repeat).unwrap()
            } else {
                at
            }
        };

        let mut atoms = ar_crystal(5.30, 1);
        let g = build_graph(&atoms, 6.0, true).unwrap();
        assert_eq!(g.natoms, atoms.size());
        assert!(g.nedges() > 0);
        let rec = g.receivers();
        let snd = g.senders();
        for e in 0..g.nedges() {
            let i = rec[e] as usize;
            let j = snd[e] as usize;
            let mut d = [0.0f64; 3];
            for ax in 0..3 {
                let mut off = 0.0;
                for k in 0..3 {
                    off += g.unit_shifts[3 * e + k] * g.cell.m[3 * k + ax];
                }
                d[ax] = g.positions[3 * j + ax] + off - g.positions[3 * i + ax];
            }
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            assert!(r > 1e-8 && r < 6.0 + 1e-9);
        }
        assert_eq!(build_graph(&atoms, 0.0, false).unwrap().nedges(), 0);
        assert!(matches!(
            build_graph(&Atoms::default(), 5.0, true),
            Err(FastAtomsError::MLIPError(_))
        ));

        atoms.set_position(0, atoms.position(0) + Vec3::new(0.13, -0.07, 0.05));
        let mut mlip = MLIPCalculator::default();
        let stub = make_stub();
        mlip.set_backend(Some(stub.clone()));
        assert!(mlip.loaded());
        assert_eq!(mlip.model().unwrap().backend, "stub");
        assert_abs_diff_eq!(mlip.cutoff().unwrap(), 8.5, epsilon = 1e-12);

        let forces = mlip.get_forces(&mut atoms).unwrap();
        let _ = mlip.get_potential_energy(&mut atoms, false).unwrap();
        let _ = mlip.get_stress(&mut atoms).unwrap();
        assert_eq!(stub.lock().unwrap().evaluations, 1);

        let h = 1e-5;
        for atom in 0..atoms.size() {
            for axis in 0..3 {
                let mut plus = atoms.clone();
                let mut minus = atoms.clone();
                let mut dv = Vec3::default();
                dv[axis] = h;
                plus.set_position(atom, plus.position(atom) + dv);
                minus.set_position(atom, minus.position(atom) - dv);
                let mut p = MLIPCalculator::default();
                p.set_backend(Some(make_stub()));
                let ep = p.get_potential_energy(&mut plus, false).unwrap();
                p.set_backend(Some(make_stub()));
                let em = p.get_potential_energy(&mut minus, false).unwrap();
                assert!(fa_close(forces[3 * atom + axis], -(ep - em) / (2.0 * h), 1e-5));
            }
        }

        // Reject unsupported species
        let mut u2 = Atoms::default();
        u2.append(92, Vec3::new(0.0, 0.0, 0.0)).unwrap();
        u2.append(92, Vec3::new(2.0, 0.0, 0.0)).unwrap();
        u2.set_cell(Cell::cubic(10.0), false).unwrap();
        assert!(mlip.get_potential_energy(&mut u2, false).is_err());

        // Backend config & conda/worker path discovery
        assert!(matches!(
            make_backend("mace", "model.pt", &val_map(&[("backend", Value::String("magic".into()))])),
            Err(FastAtomsError::MLIPError(_))
        ));
        assert!(!torch_available());
        assert!(torch_version().is_empty());
        assert!(conda_python("").as_os_str().is_empty());
        assert!(conda_python("an-environment-that-does-not-exist-42").as_os_str().is_empty());
        assert!(!worker_script_path().as_os_str().is_empty());
        assert!(matches!(
            make_backend(
                "mace",
                "whatever",
                &val_map(&[
                    ("backend", Value::String("worker".into())),
                    ("conda_env", Value::String("no-such-environment-42".into()))
                ])
            ),
            Err(FastAtomsError::MLIPError(_))
        ));
        let mace = MACECalculator::default();
        assert_eq!(mace.name(), "mace");
        assert!(!default_environment_for("mace").is_empty());
    }

    // =========================================================================
    // M7: Geometry Optimizers & Global Optimization (Basin Hopping)
    // =========================================================================

    #[test]
    fn m7_optimizers_numerics_and_registry() {
        use optimize::vector_math::*;
        use optimize::*;

        // Vector helpers
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        assert_abs_diff_eq!(dot(&a, &b).unwrap(), 32.0, epsilon = 1e-15);
        assert_abs_diff_eq!(norm(&[3.0, 4.0]).unwrap(), 5.0, epsilon = 1e-15);
        assert_eq!(subtract(&b, &a).unwrap(), vec![3.0, 3.0, 3.0]);
        let mut y = a.clone();
        axpy(2.0, &b, &mut y).unwrap();
        assert_eq!(y, vec![9.0, 12.0, 15.0]);
        assert_abs_diff_eq!(max_row_norm(&[3.0, 4.0, 0.0, 1.0, 0.0, 0.0]).unwrap(), 5.0, epsilon = 1e-15);
        assert_abs_diff_eq!(max_row_norm_range(&[3.0, 4.0, 0.0, 9.0, 0.0, 0.0], 0, 1), 5.0, epsilon = 1e-15);
        assert!(matches!(max_row_norm(&[1.0, 2.0]), Err(FastAtomsError::InvalidArgument(_))));

        let mut sym = SymmetricMatrix::new(3, 2.0);
        sym.add_symmetric_updates(1.0, &[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0], 2.0);
        assert_abs_diff_eq!(sym.get(0, 0), 4.0, epsilon = 1e-15);
        assert_abs_diff_eq!(sym.get(0, 1), 1.0, epsilon = 1e-15);

        let quad = |curv: Vec<f64>, ctr: Vec<f64>| {
            move |x: &[f64]| -> Result<Evaluation> {
                let mut e = 0.0;
                let mut g = vec![0.0; x.len()];
                for k in 0..x.len() {
                    let d = x[k] - ctr[k];
                    e += 0.5 * curv[k] * d * d;
                    g[k] = curv[k] * d;
                }
                Ok(Evaluation {
                    energy: e,
                    gradient: g,
                })
            }
        };

        let rosenbrock = |x: &[f64]| -> Result<Evaluation> {
            let mut e = 0.0;
            let mut g = vec![0.0; x.len()];
            for k in (0..x.len()).step_by(2) {
                let a = x[k];
                let b = x[k + 1];
                let t = b - a * a;
                e += 100.0 * t * t + (1.0 - a) * (1.0 - a);
                g[k] += -400.0 * a * t - 2.0 * (1.0 - a);
                g[k + 1] += 200.0 * t;
            }
            Ok(Evaluation {
                energy: e,
                gradient: g,
            })
        };

        // BFGS secant equation & LBFGS two-loop
        let mut bfgs = BFGS::new(val_map(&[("alpha", Value::Float(2.0))])).unwrap();
        bfgs.begin(6).unwrap();
        let s = vec![0.1, -0.2, 0.3, 0.05, -0.15, 0.25];
        let yv = vec![1.0, 0.5, -0.25, 2.0, -1.5, 0.75];
        bfgs.accept(&s, &yv).unwrap();
        let rec = bfgs.inverse_hessian().apply(&yv).unwrap();
        for k in 0..s.len() {
            assert_abs_diff_eq!(rec[k], s[k], epsilon = 1e-12);
        }

        let mut lbfgs = LBFGS::new(val_map(&[("memory", Value::Int(3))])).unwrap();
        lbfgs.begin(6).unwrap();
        lbfgs.accept(&s, &yv).unwrap();
        let d = lbfgs.direction(&[], &yv).unwrap();
        for k in 0..s.len() {
            assert_abs_diff_eq!(d[k], -s[k], epsilon = 1e-12);
        }

        // Quadratic convergence + stiff problem comparison + quadratic termination + Rosenbrock
        for alg in ["sd", "cg", "bfgs", "lbfgs", "fire"] {
            let mut params = val_map(&[
                ("fmax", Value::Float(1e-6)),
                ("max_steps", Value::Int(4000)),
                ("max_step", Value::Float(10.0)),
            ]);
            if alg == "fire" {
                params.insert("dt".to_string(), Value::Float(0.1)).unwrap();
                params.insert("dt_max".to_string(), Value::Float(0.5)).unwrap();
            } else {
                params.insert("alpha".to_string(), Value::Float(20.0)).unwrap();
            }
            let opt = make_optimizer(alg, &params).unwrap();
            let mut x = vec![5.0; 6];
            let mut f = quad(vec![1.0, 3.0, 7.0, 12.0, 20.0, 35.0], vec![0.5, -1.0, 2.0, 0.0, -0.5, 1.5]);
            let res = opt.lock().unwrap().minimize(&mut f, &mut x).unwrap();
            assert!(res.converged, "alg {} did not converge", alg);
            assert_abs_diff_eq!(res.energy, 0.0, epsilon = 1e-8);
        }

        for alg in ["cg", "bfgs", "lbfgs"] {
            let opt = make_optimizer(
                alg,
                &val_map(&[
                    ("fmax", Value::Float(1e-5)),
                    ("max_steps", Value::Int(3000)),
                    ("alpha", Value::Float(1.0)),
                    ("max_step", Value::Float(1.0)),
                    ("line_search", Value::String("wolfe".into())),
                ]),
            )
            .unwrap();
            let mut x = vec![-1.2, 1.0, -1.2, 1.0, -1.2, 1.0];
            let mut rb = rosenbrock;
            let res = opt.lock().unwrap().minimize(&mut rb, &mut x).unwrap();
            assert!(res.converged);
            for v in &x {
                assert_abs_diff_eq!(*v, 1.0, epsilon = 1e-3);
            }
        }

        // Conjugate gradient variants
        for var in ["polak_ribiere", "fletcher_reeves", "hestenes_stiefel"] {
            let mut cg = ConjugateGradient::new(val_map(&[
                ("variant", Value::String(var.into())),
                ("fmax", Value::Float(1e-6)),
                ("max_steps", Value::Int(2000)),
                ("alpha", Value::Float(100.0)),
                ("max_step", Value::Float(10.0)),
            ]))
            .unwrap();
            let mut x = vec![2.0; 6];
            let mut f = quad(vec![1.0, 5.0, 25.0, 50.0, 100.0, 200.0], vec![0.0; 6]);
            let res = cg.minimize(&mut f, &mut x).unwrap();
            assert!(res.converged);
            assert_abs_diff_eq!(res.energy, 0.0, epsilon = 1e-9);
        }

        // Registry aliases and OptimizerParameters
        assert_eq!(make_optimizer("Steepest-Descent", &Value::empty_map()).unwrap().lock().unwrap().name(), "sd");
        assert_eq!(make_optimizer("conjugate_gradient", &Value::empty_map()).unwrap().lock().unwrap().name(), "cg");
        assert_eq!(make_optimizer("L-BFGS", &Value::empty_map()).unwrap().lock().unwrap().name(), "lbfgs");
        assert_eq!(make_optimizer("FIRE", &Value::empty_map()).unwrap().lock().unwrap().name(), "fire");
        assert_eq!(registered_optimizers().len(), 5);
        assert!(matches!(make_optimizer("newton", &Value::empty_map()), Err(FastAtomsError::OptimizerError(_))));
    }

    #[test]
    fn m7_relaxation_atomic_and_cell() {
        use optimize::*;

        let fcc_argon = |a: f64, repeat: usize, jitter: f64, seed: u64| {
            let basis = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]];
            let mut at = Atoms::new(vec![18; 4], vec![0.0; 12], Cell::cubic(a)).unwrap();
            let mut scaled = Vec::with_capacity(12);
            for s in basis {
                scaled.extend_from_slice(&s);
            }
            at.set_scaled_positions(&scaled).unwrap();
            if repeat > 1 {
                at = at.repeat(repeat, repeat, repeat).unwrap();
            }
            if jitter > 0.0 {
                let mut rng = Mt64::new(seed);
                let mut pos = at.positions().to_vec();
                for v in &mut pos {
                    *v += rng.gen_range(-jitter..jitter);
                }
                at.set_positions(&pos).unwrap();
            }
            at
        };

        let lj = |rc: f64| {
            Arc::new(Mutex::new(
                LennardJonesCalculator::new(val_map(&[
                    ("epsilon", Value::Float(0.0103)),
                    ("sigma", Value::Float(3.40)),
                    ("cutoff", Value::Float(rc)),
                ]))
                .unwrap(),
            ))
        };

        // CellVariables finite-difference gradient check
        let mut cell_at = fcc_argon(5.1, 1, 0.2, 11);
        cell_at.set_calculator(Some(lj(7.0)));
        let vars = CellVariables::new(&cell_at, CellVariablesOptions::default()).unwrap();
        let mut x = vars.pack(&cell_at).unwrap();
        vars.unpack(&x, &mut cell_at).unwrap();
        let analytic = vars.evaluate(&mut cell_at).unwrap();
        let h = 1e-6;
        for k in 0..x.len() {
            let orig = x[k];
            x[k] = orig + h;
            vars.unpack(&x, &mut cell_at).unwrap();
            let ep = vars.evaluate(&mut cell_at).unwrap().energy;
            x[k] = orig - h;
            vars.unpack(&x, &mut cell_at).unwrap();
            let em = vars.evaluate(&mut cell_at).unwrap().energy;
            x[k] = orig;
            assert!(fa_close(analytic.gradient[k], (ep - em) / (2.0 * h), 2e-5));
        }

        // Analytic LJ dimer relaxation
        let expected_d = 2.0f64.powf(1.0 / 6.0) * 3.40;
        for alg in ["sd", "cg", "bfgs", "lbfgs"] {
            let mut dimer = Atoms::from_symbols(
                &["Ar".into(), "Ar".into()],
                vec![0.0, 0.0, 0.0, 4.2, 0.0, 0.0],
                Cell::default(),
            )
            .unwrap();
            dimer.set_calculator(Some(Arc::new(Mutex::new(
                LennardJonesCalculator::new(val_map(&[
                    ("epsilon", Value::Float(0.0103)),
                    ("sigma", Value::Float(3.40)),
                    ("cutoff", Value::Float(20.0)),
                    ("shift", Value::Bool(false)),
                ]))
                .unwrap(),
            ))));
            let opt = make_optimizer(
                alg,
                &val_map(&[("fmax", Value::Float(1e-6)), ("max_steps", Value::Int(500))]),
            )
            .unwrap();
            let res = opt.lock().unwrap().run(&mut dimer).unwrap();
            assert!(res.converged);
            assert!(fa_close(dimer.distance(0, 1, true).unwrap(), expected_d, 1e-5));
            assert!(fa_close(res.energy, -0.0103, 1e-8));
        }

        // Cell relaxation drives stress to zero & concave start converges
        let mut stretched = fcc_argon(5.6, 1, 0.02, 23);
        stretched.set_calculator(Some(lj(8.5)));
        let v0 = stretched.volume();
        let lbfgs = make_optimizer(
            "lbfgs",
            &val_map(&[
                ("fmax", Value::Float(1e-4)),
                ("max_steps", Value::Int(500)),
                ("relax_cell", Value::Bool(true)),
            ]),
        )
        .unwrap();
        let cres = lbfgs.lock().unwrap().run(&mut stretched).unwrap();
        assert!(cres.converged);
        assert!(stretched.volume() < v0);
        for s in stretched.get_stress().unwrap() {
            assert!(s.abs() < 1e-5);
        }

        // External pressure compresses cell & mask freezes c
        let mut slab = fcc_argon(5.6, 1, 0.0, 1);
        let c0 = slab.cell().lengths().z;
        slab.set_calculator(Some(lj(8.5)));
        let mask_opt = make_optimizer(
            "lbfgs",
            &val_map(&[
                ("fmax", Value::Float(1e-4)),
                ("max_steps", Value::Int(500)),
                ("relax_cell", Value::Bool(true)),
                (
                    "mask",
                    Value::List(vec![
                        Value::Int(1),
                        Value::Int(1),
                        Value::Int(0),
                        Value::Int(0),
                        Value::Int(0),
                        Value::Int(0),
                    ]),
                ),
            ]),
        )
        .unwrap();
        let _ = mask_opt.lock().unwrap().run(&mut slab).unwrap();
        assert_abs_diff_eq!(slab.cell().lengths().z, c0, epsilon = 1e-9);
        assert!(slab.cell().lengths().x < c0);
    }

    #[test]
    fn m7_basin_hopping_lj_clusters() {
        use globalopt::*;

        let reduced_lj = || {
            Arc::new(Mutex::new(
                LennardJonesCalculator::new(val_map(&[
                    ("epsilon", Value::Float(1.0)),
                    ("sigma", Value::Float(1.0)),
                    ("cutoff", Value::Float(100.0)),
                    ("shift", Value::Bool(false)),
                ]))
                .unwrap(),
            ))
        };

        let random_cluster = |n: usize, seed: u64| {
            let mut rng = Mt64::new(seed);
            let half = 0.6 * (n as f64).cbrt();
            let mut pos = Vec::with_capacity(3 * n);
            for _ in 0..3 * n {
                pos.push(rng.gen_range(-half..half));
            }
            let mut at = Atoms::new(vec![18; n], pos, Cell::default()).unwrap();
            at.set_calculator(Some(reduced_lj()));
            at
        };

        let searching = |steps: i32, seed: u64| BasinHoppingOptions {
            steps,
            temperature: 8000.0,
            step_size: 0.45,
            seed,
            fmax: 1e-4,
            max_steps: 500,
            minimum_distance: 0.6,
            ..BasinHoppingOptions::default()
        };

        // LJ7 global minimum = -16.505384
        let mut lj7 = random_cluster(7, 7);
        let res7 = BasinHopping::new(searching(120, 12345))
            .unwrap()
            .run(&mut lj7)
            .unwrap();
        assert!(fa_close(res7.best_energy, -16.505384, 1e-4));
        assert!(fa_close(lj7.get_potential_energy(false).unwrap(), -16.505384, 1e-4));

        // LJ13 global minimum = -44.326801
        let mut lj13 = random_cluster(13, 7);
        let res13 = BasinHopping::new(searching(400, 12345))
            .unwrap()
            .run(&mut lj13)
            .unwrap();
        assert!(res13.initial_energy > -44.0);
        assert!(fa_close(res13.best_energy, -44.326801, 1e-4));

        // Reproducibility with same seed
        let mut c1 = random_cluster(7, 3);
        let mut c2 = random_cluster(7, 3);
        let a = BasinHopping::new(searching(40, 999)).unwrap().run(&mut c1).unwrap();
        let b = BasinHopping::new(searching(40, 999)).unwrap().run(&mut c2).unwrap();
        assert_abs_diff_eq!(a.best_energy, b.best_energy, epsilon = 1e-15);
        assert_eq!(a.accepted, b.accepted);
        assert_eq!(a.best_step, b.best_step);

        // Move round-trips & validation
        for m in [Move::Cartesian, Move::Single, Move::Twist, Move::Exchange, Move::Mixed] {
            assert_eq!(move_from_string(move_name(m)).unwrap(), m);
        }
        assert!(matches!(
            move_from_string("teleport"),
            Err(FastAtomsError::GlobalOptimizationError(_))
        ));
    }

    // =========================================================================
    // M8: Molecular Dynamics, Phonon Driver, and NEB / IDPP / AutoNEB
    // =========================================================================

    fn md_fcc_argon(a: f64, repeat: usize) -> Atoms {
        let basis = [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ];
        let mut cell = Atoms::new(vec![18; 4], vec![0.0; 12], Cell::cubic(a)).unwrap();
        let mut scaled = Vec::with_capacity(12);
        for site in basis {
            scaled.extend_from_slice(&site);
        }
        cell.set_scaled_positions(&scaled).unwrap();
        let mut atoms = if repeat > 1 {
            cell.repeat(repeat, repeat, repeat).unwrap()
        } else {
            cell
        };
        atoms.set_calculator(Some(Arc::new(Mutex::new(
            LennardJonesCalculator::new(val_map(&[
                ("epsilon", Value::Float(0.0103)),
                ("sigma", Value::Float(3.40)),
                ("cutoff", Value::Float(8.5)),
            ]))
            .unwrap(),
        ))));
        atoms
    }

    struct HarmonicCalc {
        state: calculator::CalculatorState,
        stiffness: f64,
        centres: Vec<f64>,
    }

    impl HarmonicCalc {
        fn new(stiffness: f64, centres: Vec<f64>) -> Self {
            Self {
                state: calculator::CalculatorState::new(Value::empty_map()).unwrap(),
                stiffness,
                centres,
            }
        }
    }

    impl Calculator for HarmonicCalc {
        fn name(&self) -> &str {
            "harmonic"
        }
        fn implemented_properties(&self) -> Vec<Property> {
            vec![Property::Energy, Property::FreeEnergy, Property::Forces]
        }
        fn state(&self) -> &calculator::CalculatorState {
            &self.state
        }
        fn state_mut(&mut self) -> &mut calculator::CalculatorState {
            &mut self.state
        }
        fn compute(&mut self, atoms: &Atoms, _properties: &[Property]) -> Result<()> {
            let pos = atoms.positions();
            let mut energy = 0.0;
            let mut forces = vec![0.0; pos.len()];
            for k in 0..pos.len() {
                let d = pos[k] - self.centres[k];
                energy += 0.5 * self.stiffness * d * d;
                forces[k] = -self.stiffness * d;
            }
            self.state.results.energy = Some(energy);
            self.state.results.free_energy = Some(energy);
            self.state.results.forces = forces;
            Ok(())
        }
    }

    struct FreeCalc {
        state: calculator::CalculatorState,
    }

    impl FreeCalc {
        fn new() -> Self {
            Self {
                state: calculator::CalculatorState::new(Value::empty_map()).unwrap(),
            }
        }
    }

    impl Calculator for FreeCalc {
        fn name(&self) -> &str {
            "free"
        }
        fn implemented_properties(&self) -> Vec<Property> {
            vec![Property::Energy, Property::FreeEnergy, Property::Forces]
        }
        fn state(&self) -> &calculator::CalculatorState {
            &self.state
        }
        fn state_mut(&mut self) -> &mut calculator::CalculatorState {
            &mut self.state
        }
        fn compute(&mut self, atoms: &Atoms, _properties: &[Property]) -> Result<()> {
            self.state.results.energy = Some(0.0);
            self.state.results.free_energy = Some(0.0);
            self.state.results.forces = vec![0.0; 3 * atoms.size()];
            Ok(())
        }
    }

    #[test]
    fn m8_md_velocity_and_integrators() {
        use md::*;

        // maxwell_boltzmann_hits_the_requested_temperature
        let mut atoms = md_fcc_argon(5.30, 2);
        let dof = momentum_degrees_of_freedom(&atoms, true);
        assert_eq!(dof, 3 * (atoms.size() as i32) - 3);
        set_maxwell_boltzmann_velocities(&mut atoms, 300.0, 1234, true, true).unwrap();
        assert!(fa_close(atoms.temperature(Some(dof)), 300.0, 1e-10));
        assert!(fa_close(atoms.total_momentum().norm(), 0.0, 1e-10));

        let mut again = md_fcc_argon(5.30, 2);
        set_maxwell_boltzmann_velocities(&mut again, 300.0, 1234, true, true).unwrap();
        assert_eq!(again.momenta(), atoms.momenta());

        let mut other = md_fcc_argon(5.30, 2);
        set_maxwell_boltzmann_velocities(&mut other, 300.0, 4321, true, true).unwrap();
        assert_ne!(other.momenta(), atoms.momenta());

        // velocity_setup_edge_cases
        let mut edge = md_fcc_argon(5.30, 2);
        set_maxwell_boltzmann_velocities(&mut edge, 0.0, 1, true, true).unwrap();
        assert!(fa_close(edge.kinetic_energy(), 0.0, 1e-15));
        assert!(matches!(
            set_maxwell_boltzmann_velocities(&mut edge, -1.0, 1, true, true),
            Err(FastAtomsError::DynamicsError(_))
        ));

        let mut sampled = md_fcc_argon(5.30, 2);
        set_maxwell_boltzmann_velocities(&mut sampled, 300.0, 99, true, false).unwrap();
        let sdof = momentum_degrees_of_freedom(&sampled, true);
        let t = sampled.temperature(Some(sdof));
        assert!(t > 150.0 && t < 500.0);
        let mut rescaled = sampled.clone();
        rescale_to_temperature(&mut rescaled, 300.0, sdof);
        assert!(fa_close(rescaled.temperature(Some(sdof)), 300.0, 1e-10));

        // a_free_particle_moves_in_a_straight_line
        for scheme in ["euler", "velocity_verlet", "leapfrog"] {
            let mut free = Atoms::from_symbols(
                &["H".into()],
                vec![0.0, 0.0, 0.0],
                Cell::default(),
            )
            .unwrap();
            free.set_calculator(Some(Arc::new(Mutex::new(FreeCalc::new()))));
            free.set_velocities(&[0.1, -0.2, 0.05]).unwrap();

            let mut dyn_obj = Dynamics::new(val_map(&[
                ("timestep", Value::Float(1.0)),
                ("integrator", Value::String(scheme.into())),
                ("fix_center_of_mass", Value::Bool(false)),
            ]))
            .unwrap();
            let res = dyn_obj.run(&mut free, 100).unwrap();
            assert_eq!(res.steps, 100);
            let elapsed = 100.0 * units::fs;
            assert!(fa_close(free.position(0).x, 0.1 * elapsed, 1e-12));
            assert!(fa_close(free.position(0).y, -0.2 * elapsed, 1e-12));
            assert!(fa_close(free.velocities()[0], 0.1, 1e-12));
        }

        // velocity_verlet_tracks_a_harmonic_oscillator
        let stiffness = 1.0;
        let amplitude = 0.3;
        let mut osc = Atoms::new(vec![1], vec![amplitude, 0.0, 0.0], Cell::default()).unwrap();
        osc.set_masses(&[1.0]).unwrap();
        osc.set_calculator(Some(Arc::new(Mutex::new(HarmonicCalc::new(
            stiffness,
            vec![0.0, 0.0, 0.0],
        )))));
        osc.set_velocities(&[0.0, 0.0, 0.0]).unwrap();
        let omega = stiffness.sqrt();
        let timestep_fs = 0.2;
        let steps = 400;
        let mut osc_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(timestep_fs)),
            ("integrator", Value::String("velocity_verlet".into())),
            ("fix_center_of_mass", Value::Bool(false)),
        ]))
        .unwrap();
        let osc_res = osc_dyn.run(&mut osc, steps).unwrap();
        let elapsed = (steps as f64) * timestep_fs * units::fs;
        assert!(fa_close(
            osc.position(0).x,
            amplitude * (omega * elapsed).cos(),
            2e-3
        ));
        assert!(fa_close(
            osc.velocities()[0],
            -amplitude * omega * (omega * elapsed).sin(),
            2e-3
        ));
        let expected_e = 0.5 * stiffness * amplitude * amplitude;
        for frame in &osc_res.history {
            assert!(fa_close(frame.total_energy, expected_e, 1e-3));
        }

        // leapfrog_and_velocity_verlet_generate_the_same_positions
        let traj_positions = |scheme: &str| {
            let mut at = md_fcc_argon(5.30, 2);
            set_maxwell_boltzmann_velocities(&mut at, 60.0, 77, true, true).unwrap();
            let mut d = Dynamics::new(val_map(&[
                ("timestep", Value::Float(4.0)),
                ("integrator", Value::String(scheme.into())),
            ]))
            .unwrap();
            let _ = d.run(&mut at, 60).unwrap();
            at.positions().to_vec()
        };
        let verlet_pos = traj_positions("velocity_verlet");
        let leapfrog_pos = traj_positions("leapfrog");
        assert_eq!(verlet_pos.len(), leapfrog_pos.len());
        for k in 0..verlet_pos.len() {
            assert!(fa_close(leapfrog_pos[k], verlet_pos[k], 1e-10));
        }

        // euler_drifts_where_verlet_does_not
        let drift_of = |scheme: &str, dt: f64| {
            let mut at = md_fcc_argon(5.30, 2);
            set_maxwell_boltzmann_velocities(&mut at, 40.0, 2024, true, true).unwrap();
            let mut d = Dynamics::new(val_map(&[
                ("timestep", Value::Float(dt)),
                ("integrator", Value::String(scheme.into())),
            ]))
            .unwrap();
            let res = d.run(&mut at, 400).unwrap();
            assert_eq!(res.reason, DynamicsStopReason::Completed);
            res.energy_drift_per_atom(at.size()).abs()
        };
        let euler_drift = drift_of("euler", 2.0);
        let verlet_drift = drift_of("velocity_verlet", 2.0);
        let leapfrog_drift = drift_of("leapfrog", 2.0);
        assert!(verlet_drift < 1e-5);
        assert!(leapfrog_drift < 1e-5);
        assert!(euler_drift > 50.0 * verlet_drift);

        // verlet_conserves_energy_and_momentum
        let mut cons_at = md_fcc_argon(5.30, 2);
        set_maxwell_boltzmann_velocities(&mut cons_at, 50.0, 31337, true, true).unwrap();
        let mut cons_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(5.0)),
            ("interval", Value::Int(10)),
        ]))
        .unwrap();
        let cons_res = cons_dyn.run(&mut cons_at, 500).unwrap();
        assert_eq!(cons_res.reason, DynamicsStopReason::Completed);
        assert_eq!(cons_dyn.ensemble(), "nve");
        assert!(fa_close(
            cons_res.history[0].conserved_energy,
            cons_res.history[0].total_energy,
            1e-12
        ));
        assert!(cons_res.energy_drift_per_atom(cons_at.size()).abs() < 1e-5);
        assert!(fa_close(cons_at.total_momentum().norm(), 0.0, 1e-9));
        assert_eq!(cons_res.evaluations, 501);

        // a_reckless_timestep_is_caught
        let mut reckless = Atoms::new(vec![1], vec![0.3, 0.0, 0.0], Cell::default()).unwrap();
        reckless.set_masses(&[1.0]).unwrap();
        reckless.set_calculator(Some(Arc::new(Mutex::new(HarmonicCalc::new(
            1.0,
            vec![0.0, 0.0, 0.0],
        )))));
        reckless.set_velocities(&[0.0, 0.0, 0.0]).unwrap();
        let mut rec_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(500.0)),
            ("fix_center_of_mass", Value::Bool(false)),
            ("interval", Value::Int(1000)),
        ]))
        .unwrap();
        let rec_res = rec_dyn.run(&mut reckless, 400).unwrap();
        assert_eq!(rec_res.reason, DynamicsStopReason::Unstable);
        assert!(rec_res.message.contains("timestep"));
        assert!(rec_res.steps < 400);

        // integrator_names_and_errors
        assert_eq!(make_integrator("").unwrap().lock().unwrap().name(), "velocity_verlet");
        assert_eq!(make_integrator("VV").unwrap().lock().unwrap().name(), "velocity_verlet");
        assert_eq!(
            make_integrator("Velocity-Verlet").unwrap().lock().unwrap().name(),
            "velocity_verlet"
        );
        assert_eq!(make_integrator("euler").unwrap().lock().unwrap().name(), "euler");
        assert_eq!(make_integrator("leapfrog").unwrap().lock().unwrap().name(), "leapfrog");
        assert!(!make_integrator("euler").unwrap().lock().unwrap().is_symplectic());
        assert!(make_integrator("leapfrog").unwrap().lock().unwrap().is_symplectic());
        assert!(matches!(
            make_integrator("runge_kutta"),
            Err(FastAtomsError::DynamicsError(_))
        ));
        assert_eq!(integrator_names().len(), 3);

        // dynamics_reports_useful_failures
        let mut no_calc = md_fcc_argon(5.30, 1);
        no_calc.set_calculator(None);
        assert!(matches!(
            Dynamics::default().run(&mut no_calc, 1),
            Err(FastAtomsError::DynamicsError(_))
        ));

        let mut empty = Atoms::default();
        empty.set_calculator(Some(Arc::new(Mutex::new(FreeCalc::new()))));
        assert!(matches!(
            Dynamics::default().run(&mut empty, 1),
            Err(FastAtomsError::DynamicsError(_))
        ));

        let mut good = md_fcc_argon(5.30, 1);
        assert!(matches!(
            Dynamics::new(val_map(&[("timestep", Value::Float(-1.0))]))
                .unwrap()
                .run(&mut good, 1),
            Err(FastAtomsError::DynamicsError(_))
        ));
        assert!(matches!(
            Dynamics::new(val_map(&[("thermostat", Value::String("nose_hoover".into()))]))
                .unwrap()
                .run(&mut good, 1),
            Err(FastAtomsError::DynamicsError(_))
        ));
    }

    #[test]
    fn m8_md_thermostats() {
        use md::*;

        let late_avg = |history: &[DynamicsStep], field: fn(&DynamicsStep) -> f64| -> f64 {
            let start = history.len() / 2;
            let sum: f64 = history[start..].iter().map(field).sum();
            sum / ((history.len() - start) as f64)
        };

        // every_thermostat_reaches_the_target_temperature
        for name in ["berendsen", "langevin", "nose", "nose_hoover"] {
            let mut at = md_fcc_argon(5.30, 2);
            set_maxwell_boltzmann_velocities(&mut at, 10.0, 4242, true, true).unwrap();
            let mut dyn_obj = Dynamics::new(val_map(&[
                ("timestep", Value::Float(5.0)),
                ("temperature", Value::Float(80.0)),
                ("thermostat", Value::String(name.into())),
                ("tau", Value::Float(100.0)),
                ("seed", Value::Int(7)),
                ("initialize_velocities", Value::Bool(false)),
                ("interval", Value::Int(5)),
            ]))
            .unwrap();
            let res = dyn_obj.run(&mut at, 1500).unwrap();
            assert_eq!(dyn_obj.ensemble(), "nvt");
            assert_eq!(res.reason, DynamicsStopReason::Completed);
            let mean = late_avg(&res.history, |s| s.temperature);
            assert!((mean - 80.0).abs() < 20.0, "thermostat {} mean T={}", name, mean);
            assert_eq!(res.evaluations, 1501);
        }

        // nose_hoover_conserves_its_extended_energy
        let mut nh_at = md_fcc_argon(5.30, 2);
        let mut nh_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(4.0)),
            ("temperature", Value::Float(60.0)),
            ("thermostat", Value::String("nose_hoover".into())),
            ("tau", Value::Float(100.0)),
            ("seed", Value::Int(11)),
            ("interval", Value::Int(10)),
        ]))
        .unwrap();
        let nh_res = nh_dyn.run(&mut nh_at, 1000).unwrap();
        let nh_range = {
            let mut lo = nh_res.history[0].total_energy;
            let mut hi = lo;
            for f in &nh_res.history {
                lo = lo.min(f.total_energy);
                hi = hi.max(f.total_energy);
            }
            hi - lo
        };
        assert!(nh_range > 1e-4);
        assert!(nh_res.energy_drift_per_atom(nh_at.size()).abs() < 1e-4);

        // nose_conserves_its_own_hamiltonian
        let mut nose_at = md_fcc_argon(5.30, 2);
        let mut nose_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(4.0)),
            ("temperature", Value::Float(60.0)),
            ("thermostat", Value::String("nose".into())),
            ("tau", Value::Float(100.0)),
            ("seed", Value::Int(13)),
            ("interval", Value::Int(10)),
        ]))
        .unwrap();
        let nose_res = nose_dyn.run(&mut nose_at, 1000).unwrap();
        assert!(nose_res.energy_drift_per_atom(nose_at.size()).abs() < 1e-4);

        let nose_t = make_thermostat("nose", Value::Null).unwrap().unwrap();
        let hoover_t = make_thermostat("nose_hoover", Value::Null).unwrap().unwrap();
        let ctx = DynamicsContext {
            degrees_of_freedom: 30,
            temperature: 100.0,
            timestep: 1.0,
            ..DynamicsContext::default()
        };
        let nose_mass = nose_t
            .lock()
            .unwrap()
            .as_any()
            .downcast_ref::<NoseThermostat>()
            .unwrap()
            .mass(&ctx)
            .unwrap();
        let hoover_mass = hoover_t
            .lock()
            .unwrap()
            .as_any()
            .downcast_ref::<NoseHooverThermostat>()
            .unwrap()
            .masses(&ctx)
            .unwrap()[0];
        assert!(fa_close(nose_mass / hoover_mass, 31.0 / 30.0, 1e-12));

        // nose_hoover_chains_are_supported
        let mut chain_at = md_fcc_argon(5.30, 2);
        let mut chain_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(4.0)),
            ("temperature", Value::Float(60.0)),
            (
                "thermostat",
                val_map(&[
                    ("name", Value::String("nose_hoover".into())),
                    ("tau", Value::Float(80.0)),
                    ("chain_length", Value::Int(4)),
                ]),
            ),
            ("seed", Value::Int(17)),
            ("interval", Value::Int(10)),
        ]))
        .unwrap();
        let chain_res = chain_dyn.run(&mut chain_at, 800).unwrap();
        {
            let guard = chain_dyn.thermostat().unwrap().lock().unwrap();
            let chain = guard.as_any().downcast_ref::<NoseHooverThermostat>().unwrap();
            assert_eq!(chain.chain_length().unwrap(), 4);
            assert_eq!(chain.friction().len(), 4);
        }
        assert!(chain_res.energy_drift_per_atom(chain_at.size()).abs() < 1e-4);
        assert!((late_avg(&chain_res.history, |s| s.temperature) - 60.0).abs() < 25.0);

        // a_thermostat_keeps_leapfrog_in_step
        let mut lf_at = md_fcc_argon(5.30, 2);
        let mut lf_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(5.0)),
            ("temperature", Value::Float(100.0)),
            ("thermostat", Value::String("berendsen".into())),
            ("integrator", Value::String("leapfrog".into())),
            ("tau", Value::Float(50.0)),
            ("seed", Value::Int(3)),
            ("initialize_velocities", Value::Bool(true)),
            ("interval", Value::Int(10)),
        ]))
        .unwrap();
        set_maxwell_boltzmann_velocities(&mut lf_at, 100.0, 3, true, true).unwrap();
        let lf_res = lf_dyn.run(&mut lf_at, 800).unwrap();
        assert!((late_avg(&lf_res.history, |s| s.temperature) - 100.0).abs() < 20.0);

        // langevin_samples_the_canonical_distribution
        let ref_at = md_fcc_argon(5.30, 2);
        let ldof = momentum_degrees_of_freedom(&ref_at, true);
        let target = 80.0;
        let expected_width = target * (2.0 / (ldof as f64)).sqrt();
        let width_for = |name: &str| {
            let mut probe = md_fcc_argon(5.30, 2);
            let mut d = Dynamics::new(val_map(&[
                ("timestep", Value::Float(5.0)),
                ("temperature", Value::Float(target)),
                ("thermostat", Value::String(name.into())),
                ("tau", Value::Float(100.0)),
                ("seed", Value::Int(4242)),
                ("interval", Value::Int(5)),
            ]))
            .unwrap();
            let res = d.run(&mut probe, 3000).unwrap();
            let start = res.history.len() / 2;
            let mut sum = 0.0;
            let mut sum_sq = 0.0;
            let count = (res.history.len() - start) as f64;
            for frame in &res.history[start..] {
                sum += frame.temperature;
                sum_sq += frame.temperature * frame.temperature;
            }
            let mean = sum / count;
            (sum_sq / count - mean * mean).sqrt()
        };
        let langevin_w = width_for("langevin");
        let berendsen_w = width_for("berendsen");
        assert!((langevin_w - expected_width).abs() < 0.35 * expected_width);
        assert!(berendsen_w < 0.75 * expected_width);

        // langevin_accounts_for_the_heat_it_moves
        let mut lh_at = md_fcc_argon(5.30, 2);
        let mut lh_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(4.0)),
            ("temperature", Value::Float(60.0)),
            ("thermostat", Value::String("langevin".into())),
            ("friction", Value::Float(0.01)),
            ("seed", Value::Int(11)),
            ("interval", Value::Int(10)),
        ]))
        .unwrap();
        let lh_res = lh_dyn.run(&mut lh_at, 1500).unwrap();
        {
            let guard = lh_dyn.thermostat().unwrap().lock().unwrap();
            let lang = guard.as_any().downcast_ref::<LangevinThermostat>().unwrap();
            assert!(fa_close(lang.friction().unwrap(), 0.01, 1e-12));
            assert!(lang.heat() < 0.0);
        }
        let lh_range = {
            let mut lo = lh_res.history[0].total_energy;
            let mut hi = lo;
            for f in &lh_res.history {
                lo = lo.min(f.total_energy);
                hi = hi.max(f.total_energy);
            }
            hi - lo
        };
        assert!(lh_range > 1e-3);
        assert!(lh_res.energy_drift_per_atom(lh_at.size()).abs() < 1e-4);

        // langevin_noise_is_reproducible
        let ltraj = |seed: i64| {
            let mut at = md_fcc_argon(5.30, 1);
            let mut d = Dynamics::new(val_map(&[
                ("timestep", Value::Float(4.0)),
                ("temperature", Value::Float(100.0)),
                ("thermostat", Value::String("langevin".into())),
                ("friction", Value::Float(0.02)),
                ("seed", Value::Int(seed)),
            ]))
            .unwrap();
            let _ = d.run(&mut at, 50).unwrap();
            at.positions().to_vec()
        };
        assert_eq!(ltraj(1234), ltraj(1234));
        assert_ne!(ltraj(1234), ltraj(4321));

        // langevin_reaches_leapfrog_half_step_velocities
        let mut lfl_at = md_fcc_argon(5.30, 2);
        set_maxwell_boltzmann_velocities(&mut lfl_at, 10.0, 3, true, true).unwrap();
        let mut lfl_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(5.0)),
            ("temperature", Value::Float(100.0)),
            ("thermostat", Value::String("langevin".into())),
            ("integrator", Value::String("leapfrog".into())),
            ("friction", Value::Float(0.01)),
            ("seed", Value::Int(5)),
            ("initialize_velocities", Value::Bool(false)),
            ("interval", Value::Int(10)),
        ]))
        .unwrap();
        let lfl_res = lfl_dyn.run(&mut lfl_at, 1500).unwrap();
        assert!((late_avg(&lfl_res.history, |s| s.temperature) - 100.0).abs() < 20.0);

        // thermostat_names_and_errors
        assert!(make_thermostat("", Value::Null).unwrap().is_none());
        assert!(make_thermostat("none", Value::Null).unwrap().is_none());
        assert_eq!(
            make_thermostat("Nose-Hoover", Value::Null).unwrap().unwrap().lock().unwrap().name(),
            "nose_hoover"
        );
        assert_eq!(
            make_thermostat("NHC", Value::Null).unwrap().unwrap().lock().unwrap().name(),
            "nose_hoover"
        );
        assert!(make_thermostat("langevin", Value::Null).unwrap().unwrap().lock().unwrap().samples_canonical());
        assert!(!make_thermostat("berendsen", Value::Null).unwrap().unwrap().lock().unwrap().samples_canonical());
        assert!(matches!(
            make_thermostat("andersen", Value::Null),
            Err(FastAtomsError::DynamicsError(_))
        ));
        assert_eq!(thermostat_names().len(), 4);
    }

    #[test]
    fn m8_md_barostats_and_io_registry() {
        use md::*;

        let late_avg = |history: &[DynamicsStep], field: fn(&DynamicsStep) -> f64| -> f64 {
            let start = history.len() / 2;
            let sum: f64 = history[start..].iter().map(field).sum();
            sum / ((history.len() - start) as f64)
        };

        // every_barostat_reaches_the_target_pressure
        for name in ["berendsen", "parrinello_rahman"] {
            let mut at = md_fcc_argon(5.00, 2);
            let mut dyn_obj = Dynamics::new(val_map(&[
                ("timestep", Value::Float(5.0)),
                ("temperature", Value::Float(30.0)),
                ("thermostat", Value::String("nose_hoover".into())),
                ("barostat", Value::String(name.into())),
                ("pressure", Value::Float(0.0)),
                ("tau", Value::Float(100.0)),
                ("seed", Value::Int(7)),
                ("interval", Value::Int(20)),
            ]))
            .unwrap();
            let res = dyn_obj.run(&mut at, 2000).unwrap();
            assert_eq!(dyn_obj.ensemble(), "npt");
            assert_eq!(res.reason, DynamicsStopReason::Completed);
            assert!(at.volume() > 4.0 * 5.0 * 5.0 * 5.0);
            let mean = late_avg(&res.history, |s| s.pressure);
            assert!(mean.abs() < 5.0e-4, "barostat {} mean P={}", name, mean);
            assert_eq!(res.evaluations, 2 * 2000 + 1);
        }

        // a_barostat_holds_a_finite_target_pressure
        let relaxed_volume = |pressure_gpa: f64| {
            let mut at = md_fcc_argon(5.30, 2);
            let mut d = Dynamics::new(val_map(&[
                ("timestep", Value::Float(5.0)),
                ("temperature", Value::Float(30.0)),
                ("thermostat", Value::String("nose_hoover".into())),
                ("barostat", Value::String("berendsen".into())),
                ("pressure", Value::Float(pressure_gpa)),
                ("compressibility", Value::Float(1.0)),
                ("tau", Value::Float(200.0)),
                ("seed", Value::Int(19)),
                ("interval", Value::Int(50)),
            ]))
            .unwrap();
            let res = d.run(&mut at, 2000).unwrap();
            (at.volume(), late_avg(&res.history, |s| s.pressure))
        };
        let (free_v, free_p) = relaxed_volume(0.0);
        let (sq_v, sq_p) = relaxed_volume(1.0);
        assert!(sq_v < free_v);
        assert!(free_p.abs() < 5e-4);
        assert!((sq_p - units::GPa).abs() < 2.0 * units::GPa);

        // an_isotropic_barostat_keeps_the_cell_cubic
        let mut iso_at = md_fcc_argon(5.00, 2);
        let mut iso_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(5.0)),
            ("temperature", Value::Float(30.0)),
            ("thermostat", Value::String("nose_hoover".into())),
            (
                "barostat",
                val_map(&[
                    ("name", Value::String("parrinello_rahman".into())),
                    ("tau", Value::Float(500.0)),
                    ("isotropic", Value::Bool(true)),
                ]),
            ),
            ("seed", Value::Int(23)),
            ("interval", Value::Int(50)),
        ]))
        .unwrap();
        let _ = iso_dyn.run(&mut iso_at, 600).unwrap();
        let lengths = iso_at.cell().lengths();
        assert!(fa_close(lengths.x, lengths.y, 1e-9));
        assert!(fa_close(lengths.y, lengths.z, 1e-9));
        assert!(iso_at.cell().is_orthorhombic(1e-9));
        {
            let guard = iso_dyn.barostat().unwrap().lock().unwrap();
            let pr = guard
                .as_any()
                .downcast_ref::<ParrinelloRahmanBarostat>()
                .unwrap();
            let rate = pr.strain_rate();
            assert!(fa_close(rate[(0, 1)], 0.0, 1e-15));
            assert!(fa_close(rate[(0, 0)], rate[(2, 2)], 1e-12));
        }

        // barostat_names_and_errors
        assert!(make_barostat("", Value::Null).unwrap().is_none());
        assert_eq!(
            make_barostat("Parrinello-Rahman", Value::Null).unwrap().unwrap().lock().unwrap().name(),
            "parrinello_rahman"
        );
        assert_eq!(
            make_barostat("PR", Value::Null).unwrap().unwrap().lock().unwrap().name(),
            "parrinello_rahman"
        );
        assert_eq!(barostat_names().len(), 2);
        assert!(!make_barostat("berendsen", Value::Null).unwrap().unwrap().lock().unwrap().samples_isobaric());
        assert!(matches!(
            make_barostat("andersen", Value::Null),
            Err(FastAtomsError::DynamicsError(_))
        ));

        let mut mol = Atoms::from_symbols(
            &["Ar".into(), "Ar".into()],
            vec![0.0, 0.0, 0.0, 4.0, 0.0, 0.0],
            Cell::default(),
        )
        .unwrap();
        mol.set_calculator(Some(Arc::new(Mutex::new(
            LennardJonesCalculator::new(Value::empty_map()).unwrap(),
        ))));
        let mut mol_dyn = Dynamics::new(val_map(&[
            ("temperature", Value::Float(50.0)),
            ("thermostat", Value::String("nose_hoover".into())),
            ("barostat", Value::String("berendsen".into())),
        ]))
        .unwrap();
        assert!(matches!(
            mol_dyn.run(&mut mol, 1),
            Err(FastAtomsError::DynamicsError(_))
        ));

        // sampling_happens_at_the_requested_interval
        let mut samp_at = md_fcc_argon(5.30, 1);
        let mut samp_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(2.0)),
            ("interval", Value::Int(10)),
        ]))
        .unwrap();
        let samp_res = samp_dyn.run(&mut samp_at, 100).unwrap();
        assert_eq!(samp_res.history.len(), 11);
        assert_eq!(samp_res.history[0].step, 0);
        assert_eq!(samp_res.history.last().unwrap().step, 100);
        assert!(fa_close(samp_res.history.last().unwrap().time, 200.0, 1e-9));
        assert!(fa_close(samp_res.time, 200.0, 1e-9));

        // observers_see_every_frame_and_can_stop_the_run
        let mut obs_at = md_fcc_argon(5.30, 1);
        let mut obs_dyn =
            Dynamics::new(val_map(&[("timestep", Value::Float(2.0))])).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_c = seen.clone();
        obs_dyn
            .attach(
                Box::new(move |_, frame| {
                    seen_c.lock().unwrap().push(frame.step);
                    frame.step < 5
                }),
                1,
            )
            .unwrap();
        let obs_res = obs_dyn.run(&mut obs_at, 100).unwrap();
        assert_eq!(obs_res.reason, DynamicsStopReason::Interrupted);
        assert_eq!(obs_res.steps, 5);
        assert_eq!(*seen.lock().unwrap(), vec![0, 1, 2, 3, 4, 5]);

        // a_trajectory_lands_on_disk_in_extended_xyz + a_log_file_records_the_scalars
        let scratch = ScratchDir::new("md-traj-log");
        let traj_path = scratch.path().join("run.xyz");
        let log_path = scratch.path().join("run.log");
        let mut io_at = md_fcc_argon(5.30, 1);
        let mut io_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(2.0)),
            ("temperature", Value::Float(50.0)),
            ("thermostat", Value::String("nose_hoover".into())),
            ("seed", Value::Int(5)),
            ("trajectory", Value::String(traj_path.to_string_lossy().into())),
            ("trajectory_interval", Value::Int(10)),
            ("log", Value::String(log_path.to_string_lossy().into())),
            ("log_interval", Value::Int(25)),
        ]))
        .unwrap();
        let io_res = io_dyn.run(&mut io_at, 50).unwrap();
        assert_eq!(io_res.steps, 50);

        let lines = util::text::split_lines(&util::text::read_text_file(&traj_path).unwrap());
        let frame_lines = 2 + io_at.size();
        assert_eq!(lines.len(), 6 * frame_lines);
        assert_eq!(util::text::trim(&lines[0]), "4");
        assert!(lines[1].contains("Lattice=\""));
        assert!(lines[1].contains("Properties=species:S:1:pos:R:3:velo:R:3:forces:R:3"));
        assert!(lines[1].contains("pbc=\"T T T\""));
        assert!(lines[1].contains("temperature="));
        assert!(lines[1].contains("conserved_energy="));
        let last_nums = util::text::scan_numbers(&lines[5 * frame_lines + 2]);
        assert!(fa_close(last_nums[0], io_at.position(0).x, 1e-6));

        let log_lines = util::text::split_lines(&util::text::read_text_file(&log_path).unwrap());
        assert_eq!(log_lines.len(), 4); // header + steps 0, 25, 50
        assert!(log_lines[0].contains("E_cons[eV]"));
        assert_eq!(util::text::scan_numbers(&log_lines[1]).len(), 9);

        // velocities_are_only_drawn_when_they_are_wanted
        let mut fresh = md_fcc_argon(5.30, 1);
        assert!(!fresh.has_momenta());
        let mut warm = Dynamics::new(val_map(&[
            ("temperature", Value::Float(120.0)),
            ("thermostat", Value::String("nose_hoover".into())),
            ("seed", Value::Int(2)),
        ]))
        .unwrap();
        let _ = warm.run(&mut fresh, 0).unwrap();
        assert!(fresh.has_momenta());
        assert!(fa_close(
            fresh.temperature(Some(warm.context().degrees_of_freedom)),
            120.0,
            1e-6
        ));

        // a_run_can_be_built_from_the_input_file + the_output_section_feeds_the_writers
        let spec = MolecularDynamicsParameters {
            ensemble: "nvt".into(),
            timestep_fs: 2.5,
            steps: 42,
            temperature_k: 250.0,
            thermostat: "nose_hoover".into(),
            friction: 0.02,
            seed: 99,
            ..MolecularDynamicsParameters::default()
        };
        let mut spec_dyn = make_dynamics_from_spec(&spec).unwrap();
        let mut spec_at = md_fcc_argon(5.30, 1);
        let spec_res = spec_dyn.run(&mut spec_at, -1).unwrap();
        assert_eq!(spec_res.steps, 42);
        assert_eq!(spec_dyn.ensemble(), "nvt");
        assert!(fa_close(
            spec_dyn.thermostat().unwrap().lock().unwrap().time_constant_fs().unwrap(),
            50.0,
            1e-12
        ));

        let mut sim = SimulationParameters::default();
        sim.md.temperature_k = 100.0;
        sim.md.timestep_fs = 2.0;
        sim.md.steps = 20;
        sim.md.thermostat = "berendsen".into();
        sim.output.trajectory = scratch.path().join("traj.xyz").to_string_lossy().into();
        sim.output.log = scratch.path().join("deck.log").to_string_lossy().into();
        sim.output.interval = 5;
        let mut sim_dyn = make_dynamics_from_simulation(&sim).unwrap();
        let mut sim_at = md_fcc_argon(5.30, 1);
        let sim_res = sim_dyn.run(&mut sim_at, -1).unwrap();
        assert_eq!(sim_res.steps, 20);
        assert!(scratch.path().join("traj.xyz").is_file());
        assert!(scratch.path().join("deck.log").is_file());
        assert_eq!(sim_res.history.len(), 5);

        // the_pieces_are_resolved_before_the_first_run & ensemble shorthand
        let mut pre = Dynamics::new(val_map(&[
            ("timestep", Value::Float(5.0)),
            ("temperature", Value::Float(60.0)),
            ("thermostat", Value::String("nose_hoover".into())),
        ]))
        .unwrap();
        assert_eq!(pre.ensemble(), "nvt");
        assert!(pre.to_string_repr().contains("nvt"));
        pre.set_thermostat(None);
        assert_eq!(pre.ensemble(), "nve");
        let mut pre_at = md_fcc_argon(5.30, 1);
        set_maxwell_boltzmann_velocities(&mut pre_at, 50.0, 1, true, true).unwrap();
        let _ = pre.run(&mut pre_at, 2).unwrap();
        assert_eq!(pre.ensemble(), "nve");
        assert!(pre.thermostat().is_none());
        assert!(matches!(
            Dynamics::new(val_map(&[("thermostat", Value::String("andersen".into()))])),
            Err(FastAtomsError::DynamicsError(_))
        ));

        let mut npt_at = md_fcc_argon(5.30, 1);
        let mut npt_dyn = Dynamics::new(val_map(&[
            ("ensemble", Value::String("npt".into())),
            ("temperature", Value::Float(50.0)),
        ]))
        .unwrap();
        let _ = npt_dyn.run(&mut npt_at, 1).unwrap();
        assert_eq!(npt_dyn.ensemble(), "npt");
        assert_eq!(
            npt_dyn.barostat().unwrap().lock().unwrap().name(),
            "parrinello_rahman"
        );
    }

    #[test]
    fn m8_forcefield_shake_rattle_and_rigid_water() {
        use crate::forcefield::*;
        use crate::md::*;

        let model = water_model("spce").unwrap();

        // shake_restores_the_geometry
        let mut atoms = water_box(model, 32, 0.997, 5).unwrap();
        let topology = water_topology(&atoms, model).unwrap();
        let constraints = Constraints::with_bonds(topology.constraints().to_vec()).unwrap();
        let reference = atoms.positions().to_vec();
        for i in 0..atoms.size() {
            let phase = 0.37 * (i as f64);
            let p = atoms.position(i)
                + Vec3::new(
                    0.01 * phase.sin(),
                    0.01 * phase.cos(),
                    0.01 * (2.0 * phase).sin(),
                );
            atoms.set_position(i, p);
        }
        assert!(constraints.max_deviation(&atoms) > 1e-4);
        let report = constraints.shake(&mut atoms, &reference, None, 0.0).unwrap();
        assert!(report.converged);
        assert!(constraints.max_deviation(&atoms) < 1e-9);

        // rattle_removes_velocity_along_the_bonds
        let mut r_atoms = water_box(model, 32, 0.997, 9).unwrap();
        let r_top = water_topology(&r_atoms, model).unwrap();
        let r_cons = Constraints::with_bonds(r_top.constraints().to_vec()).unwrap();
        set_maxwell_boltzmann_velocities(&mut r_atoms, 300.0, 1234, true, true).unwrap();
        let mut vel = r_atoms.velocities();
        assert!(r_cons.max_velocity_deviation(&r_atoms, &vel).unwrap() > 1e-4);
        let r_rep = r_cons.rattle(&r_atoms, &mut vel).unwrap();
        assert!(r_rep.converged);
        assert!(r_cons.max_velocity_deviation(&r_atoms, &vel).unwrap() < 1e-9);
        let masses = r_atoms.masses();
        let mut mom = [0.0; 3];
        for i in 0..r_atoms.size() {
            for a in 0..3 {
                mom[a] += masses[i] * vel[3 * i + a];
            }
        }
        for c in mom {
            assert!(fa_close(c, 0.0, 1e-9));
        }

        // constraints_reject_nonsense
        assert!(matches!(
            Constraints::with_bonds(vec![DistanceConstraint { i: 0, j: 0, length: 1.0 }]),
            Err(FastAtomsError::DynamicsError(_))
        ));
        assert!(matches!(
            Constraints::with_bonds(vec![DistanceConstraint { i: 0, j: 1, length: -1.0 }]),
            Err(FastAtomsError::DynamicsError(_))
        ));
        let empty = Constraints::default();
        assert!(empty.empty());
        assert_eq!(empty.removed_degrees_of_freedom(), 0);

        // rigid_water_stays_rigid_and_conserves_energy
        let calc_params = val_map(&[("model", Value::String("spce".into()))]);
        let mut rw_atoms = water_box(model, 32, 0.997, 2024).unwrap();
        rw_atoms.set_calculator(Some(Arc::new(Mutex::new(
            ForcefieldCalculator::new(calc_params.clone()).unwrap(),
        ))));
        let settings = val_map(&[
            ("timestep", Value::Float(2.0)),
            ("temperature", Value::Float(300.0)),
            ("initialize_velocities", Value::Bool(true)),
            ("seed", Value::Int(7)),
        ]);
        let mut dyn_obj = Dynamics::new(settings.clone()).unwrap();
        dyn_obj.prepare(&mut rw_atoms).unwrap();
        assert!(dyn_obj.constraints().is_some());
        assert_eq!(dyn_obj.constraints().unwrap().size(), 96);
        assert!(dyn_obj.constraints().unwrap().max_deviation(&rw_atoms) < 1e-9);
        let res = dyn_obj.run(&mut rw_atoms, 100).unwrap();
        assert_eq!(res.reason, DynamicsStopReason::Completed);
        assert!(dyn_obj.constraints().unwrap().max_deviation(&rw_atoms) < 1e-8);
        assert!(
            dyn_obj
                .constraints()
                .unwrap()
                .max_velocity_deviation(&rw_atoms, &rw_atoms.velocities())
                .unwrap()
                < 1e-8
        );
        let coarse = res.energy_drift_per_atom(rw_atoms.size()).abs();
        assert!(coarse < 1e-3);

        let mut fine_atoms = water_box(model, 32, 0.997, 2024).unwrap();
        fine_atoms.set_calculator(Some(Arc::new(Mutex::new(
            ForcefieldCalculator::new(calc_params.clone()).unwrap(),
        ))));
        let mut fine_settings = settings.clone();
        fine_settings.insert("timestep".to_string(), Value::Float(1.0)).unwrap();
        let mut fine = Dynamics::new(fine_settings).unwrap();
        let refined = fine
            .run(&mut fine_atoms, 200)
            .unwrap()
            .energy_drift_per_atom(fine_atoms.size())
            .abs();
        assert!(refined < coarse);
        assert!(coarse / refined > 2.5);
        assert!(coarse / refined < 6.0);

        // constraints_are_counted_in_the_temperature & every_integrator_keeps_the_molecules_rigid
        let mut c_atoms = water_box(model, 32, 0.997, 13).unwrap();
        c_atoms.set_calculator(Some(Arc::new(Mutex::new(
            ForcefieldCalculator::new(calc_params.clone()).unwrap(),
        ))));
        let mut c_dyn = Dynamics::new(val_map(&[
            ("timestep", Value::Float(1.0)),
            ("temperature", Value::Float(300.0)),
            ("initialize_velocities", Value::Bool(true)),
            ("seed", Value::Int(3)),
        ]))
        .unwrap();
        c_dyn.prepare(&mut c_atoms).unwrap();
        assert_eq!(c_dyn.constraints().unwrap().removed_degrees_of_freedom(), 96);

        let mut flex = water_box(model, 32, 0.997, 13).unwrap();
        flex.set_calculator(Some(Arc::new(Mutex::new(
            ForcefieldCalculator::new(calc_params.clone()).unwrap(),
        ))));
        let mut loose = Dynamics::new(val_map(&[
            ("timestep", Value::Float(1.0)),
            ("temperature", Value::Float(300.0)),
            ("constraints", Value::Bool(false)),
        ]))
        .unwrap();
        loose.prepare(&mut flex).unwrap();
        assert!(loose.constraints().is_none());

        for scheme in ["velocity_verlet", "leapfrog", "euler"] {
            let mut at = water_box(model, 32, 0.997, 17).unwrap();
            at.set_calculator(Some(Arc::new(Mutex::new(
                ForcefieldCalculator::new(calc_params.clone()).unwrap(),
            ))));
            let mut d = Dynamics::new(val_map(&[
                ("timestep", Value::Float(1.0)),
                ("temperature", Value::Float(250.0)),
                ("integrator", Value::String(scheme.into())),
                ("initialize_velocities", Value::Bool(true)),
                ("seed", Value::Int(5)),
            ]))
            .unwrap();
            let _ = d.run(&mut at, 20).unwrap();
            assert!(d.constraints().unwrap().max_deviation(&at) < 1e-8);
        }
    }

    #[test]
    fn m8_phonons_analytic_symmetry_and_physics() {
        use phonon::*;
        const TWO_PI: f64 = 6.283185307179586;
        const TO_THZ: f64 = 0.09822694788464063 * 1000.0 / TWO_PI;

        struct EinsteinCalc {
            state: calculator::CalculatorState,
            stiffness: f64,
            centres: Vec<f64>,
        }
        impl Calculator for EinsteinCalc {
            fn name(&self) -> &str { "einstein" }
            fn implemented_properties(&self) -> Vec<Property> {
                vec![Property::Energy, Property::FreeEnergy, Property::Forces]
            }
            fn state(&self) -> &calculator::CalculatorState { &self.state }
            fn state_mut(&mut self) -> &mut calculator::CalculatorState { &mut self.state }
            fn compute(&mut self, atoms: &Atoms, _props: &[Property]) -> Result<()> {
                let pos = atoms.positions();
                let mut e = 0.0;
                let mut f = vec![0.0; pos.len()];
                for k in 0..pos.len() {
                    let d = pos[k] - self.centres[k];
                    e += 0.5 * self.stiffness * d * d;
                    f[k] = -self.stiffness * d;
                }
                self.state.results.energy = Some(e);
                self.state.results.free_energy = Some(e);
                self.state.results.forces = f;
                Ok(())
            }
        }

        struct SpringCalc {
            state: calculator::CalculatorState,
            stiffness: f64,
            rest: f64,
            cutoff: f64,
        }
        impl Calculator for SpringCalc {
            fn name(&self) -> &str { "springs" }
            fn implemented_properties(&self) -> Vec<Property> {
                vec![Property::Energy, Property::FreeEnergy, Property::Forces]
            }
            fn state(&self) -> &calculator::CalculatorState { &self.state }
            fn state_mut(&mut self) -> &mut calculator::CalculatorState { &mut self.state }
            fn compute(&mut self, atoms: &Atoms, _props: &[Property]) -> Result<()> {
                let pairs = neighbor_list::build_neighbor_list(
                    atoms,
                    &neighbor_list::NeighborListOptions {
                        cutoff: self.cutoff,
                        full: false,
                        ..neighbor_list::NeighborListOptions::default()
                    },
                )?;
                let mut energy = 0.0;
                let mut forces = vec![0.0; 3 * atoms.size()];
                for k in 0..pairs.size() {
                    let dr = Vec3::load(&pairs.vectors[3 * k..3 * k + 3]);
                    let r = dr.norm();
                    if r <= 0.0 {
                        continue;
                    }
                    let stretch = r - self.rest;
                    energy += 0.5 * self.stiffness * stretch * stretch;
                    let force = dr * (self.stiffness * stretch / r);
                    let i = pairs.i[k] as usize;
                    let j = pairs.j[k] as usize;
                    for a in 0..3 {
                        forces[3 * i + a] += force[a];
                        forces[3 * j + a] -= force[a];
                    }
                }
                self.state.results.energy = Some(energy);
                self.state.results.free_energy = Some(energy);
                self.state.results.forces = forces;
                Ok(())
            }
        }

        let simple_cubic = |a: f64, mass: f64| {
            let mut at = Atoms::new(vec![18], vec![0.0, 0.0, 0.0], Cell::cubic(a)).unwrap();
            at.set_masses(&[mass]).unwrap();
            at
        };

        let fcc_ar_prim = |a: f64| {
            let a1 = Vec3::new(0.0, 0.5 * a, 0.5 * a);
            let a2 = Vec3::new(0.5 * a, 0.0, 0.5 * a);
            let a3 = Vec3::new(0.5 * a, 0.5 * a, 0.0);
            let mut at = Atoms::new(
                vec![18],
                vec![0.0, 0.0, 0.0],
                Cell::from_vectors(a1, a2, a3, [true; 3]),
            )
            .unwrap();
            at.set_calculator(Some(Arc::new(Mutex::new(
                LennardJonesCalculator::new(val_map(&[
                    ("epsilon", Value::Float(0.0103)),
                    ("sigma", Value::Float(3.40)),
                    ("cutoff", Value::Float(8.0)),
                ]))
                .unwrap(),
            ))));
            at
        };

        let diamond_si = |a: f64| {
            let a1 = Vec3::new(0.0, 0.5 * a, 0.5 * a);
            let a2 = Vec3::new(0.5 * a, 0.0, 0.5 * a);
            let a3 = Vec3::new(0.5 * a, 0.5 * a, 0.0);
            let mut at = Atoms::new(
                vec![14, 14],
                vec![0.0; 6],
                Cell::from_vectors(a1, a2, a3, [true; 3]),
            )
            .unwrap();
            at.set_scaled_positions(&[0.0, 0.0, 0.0, 0.25, 0.25, 0.25])
                .unwrap();
            at
        };

        // einstein_solid_has_the_analytic_frequency_everywhere
        let stiffness = 2.0;
        let mass = 8.0;
        let mut einstein = Phonons::new(
            simple_cubic(4.0, mass),
            val_map(&[
                ("supercell", Value::Int(2)),
                ("displacement", Value::Float(0.01)),
                ("acoustic_sum_rule", Value::Bool(false)),
            ]),
        )
        .unwrap();
        let centres = einstein.supercell().atoms.positions().to_vec();
        einstein
            .run(Some(Arc::new(Mutex::new(EinsteinCalc {
                state: calculator::CalculatorState::new(Value::empty_map()).unwrap(),
                stiffness,
                centres,
            }))))
            .unwrap();
        let fc = einstein.force_constants().unwrap();
        for j in 0..fc.columns() {
            let blk = fc.block(0, j);
            for a in 0..3 {
                for b in 0..3 {
                    let expected = if j == 0 && a == b { stiffness } else { 0.0 };
                    assert!(fa_close(blk[(a, b)], expected, 1e-9));
                }
            }
        }
        let expected_w = (stiffness / mass).sqrt() * TO_THZ;
        for q in [
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.25, 0.5, 0.125),
            Vec3::new(0.5, 0.5, 0.5),
        ] {
            let freqs = einstein.frequencies(&q).unwrap();
            assert_eq!(freqs.len(), 3);
            for v in freqs {
                assert!(fa_close(v, expected_w, 1e-6));
            }
        }

        // a_spring_lattice_reproduces_its_analytic_dispersion
        let a = 3.0;
        let sp_k = 1.5;
        let sp_m = 4.0;
        let springs = Arc::new(Mutex::new(SpringCalc {
            state: calculator::CalculatorState::new(Value::empty_map()).unwrap(),
            stiffness: sp_k,
            rest: a,
            cutoff: 1.2 * a,
        }));
        let mut sp_ph = Phonons::new(
            simple_cubic(a, sp_m),
            val_map(&[
                ("supercell", Value::Int(4)),
                ("displacement", Value::Float(0.002)),
            ]),
        )
        .unwrap();
        sp_ph.run(Some(springs)).unwrap();
        let d_val = 0.002;
        for q in [0.0, 0.125, 0.25, 0.375, 0.5] {
            let freqs = sp_ph.frequencies(&Vec3::new(q, 0.0, 0.0)).unwrap();
            let squared = (2.0 * sp_k / sp_m) * (1.0 - (TWO_PI * q).cos());
            let longitudinal = squared.sqrt() * TO_THZ;
            let artifact = longitudinal * d_val / (a * 2.0f64.sqrt());
            assert!(fa_close(freqs[0], artifact, 1e-4));
            assert!(fa_close(freqs[1], artifact, 1e-4));
            assert!(fa_close(freqs[2], longitudinal, 2e-4));
        }

        // symmetry_reduction_reproduces_the_full_calculation & reduction counts
        let si_springs = Arc::new(Mutex::new(SpringCalc {
            state: calculator::CalculatorState::new(Value::empty_map()).unwrap(),
            stiffness: 1.2,
            rest: 5.43 * 3.0f64.sqrt() / 4.0,
            cutoff: 3.0,
        }));
        let mut reduced = Phonons::new(
            diamond_si(5.43),
            val_map(&[("supercell", Value::Int(2)), ("symmetry", Value::Bool(true))]),
        )
        .unwrap();
        let mut full = Phonons::new(
            diamond_si(5.43),
            val_map(&[("supercell", Value::Int(2)), ("symmetry", Value::Bool(false))]),
        )
        .unwrap();
        assert!(reduced.calculation_count() < full.calculation_count());
        assert_eq!(full.calculation_count(), full.calculation_count_without_symmetry());
        assert_eq!(reduced.displacements().len(), 2);
        assert_eq!(reduced.calculation_count_without_symmetry(), 12);
        assert_eq!(reduced.symmetry().independent_atoms.len(), 1);
        assert_eq!(full.displacements().len(), 12);
        reduced.run(Some(si_springs.clone())).unwrap();
        full.run(Some(si_springs.clone())).unwrap();
        let fc_r = reduced.force_constants().unwrap();
        let fc_f = full.force_constants().unwrap();
        let mut largest_diff = 0.0f64;
        for i in 0..fc_r.rows() {
            for j in 0..fc_r.columns() {
                for k in 0..9 {
                    largest_diff =
                        largest_diff.max((fc_r.block(i, j).m[k] - fc_f.block(i, j).m[k]).abs());
                }
            }
        }
        assert!(largest_diff < 1e-8);

        // zincblende lowers symmetry
        let mut zb = diamond_si(5.43);
        zb.set_number(1, 32).unwrap();
        let zb_ph = Phonons::new(zb, val_map(&[("supercell", Value::Int(2))])).unwrap();
        assert_eq!(zb_ph.symmetry().independent_atoms.len(), 2);
        assert_eq!(zb_ph.displacements().len(), 4);

        // acoustic_modes_vanish_at_the_zone_centre, hermiticity, periodicity, unstable, offline & errors
        let mut ar_ph = Phonons::new(
            fcc_ar_prim(5.26),
            val_map(&[
                ("supercell", Value::Int(2)),
                ("displacement", Value::Float(0.01)),
            ]),
        )
        .unwrap();
        ar_ph.run(None).unwrap();
        assert!(fa_close(
            ar_ph.force_constants().unwrap().acoustic_sum_violation(),
            0.0,
            1e-12
        ));
        let gamma = ar_ph.frequencies(&Vec3::new(0.0, 0.0, 0.0)).unwrap();
        for v in gamma {
            assert!(v.abs() < 1e-6);
        }
        let boundary = ar_ph.frequencies(&Vec3::new(0.5, 0.0, 0.0)).unwrap();
        assert!(boundary[2] > 0.1);

        let q_test = Vec3::new(0.13, -0.4, 0.22);
        let dynmat = ar_ph.dynamical_matrix(&q_test).unwrap();
        assert!(dynmat.hermiticity_error() < 1e-12);
        for (a, b) in ar_ph
            .frequencies(&q_test)
            .unwrap()
            .into_iter()
            .zip(ar_ph.frequencies(&(q_test * -1.0)).unwrap())
        {
            assert!(fa_close(a, b, 1e-9));
        }

        // periodic in reciprocal lattice
        let h_here = reduced.frequencies(&Vec3::new(0.3, 0.1, -0.2)).unwrap();
        let h_shift = reduced.frequencies(&Vec3::new(1.3, -1.9, 2.8)).unwrap();
        for (a, b) in h_here.into_iter().zip(h_shift) {
            assert!(fa_close(a, b, 1e-8));
        }

        // unstable stretched argon vs equilibrium
        let mut stretched = Phonons::new(
            fcc_ar_prim(7.0),
            val_map(&[("supercell", Value::Int(2))]),
        )
        .unwrap();
        stretched.run(None).unwrap();
        assert!([
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.5, 0.5, 0.0),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(0.25, 0.25, 0.0),
        ]
        .iter()
        .any(|q| stretched.frequencies(q).unwrap()[0] < -1e-3));

        // band_structure, mesh_frequencies & offline set_forces
        let bands = ar_ph
            .band_structure(&[
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(0.25, 0.0, 0.0),
                Vec3::new(0.5, 0.0, 0.0),
            ])
            .unwrap();
        assert_eq!(bands.len(), 3);
        assert!(bands[0][2] < bands[2][2]);
        assert_eq!(ar_ph.mesh_frequencies(4, 4, 4).unwrap().len(), 64 * 3);
        assert!(matches!(
            ar_ph.mesh_frequencies(0, 1, 1),
            Err(FastAtomsError::PhononError(_))
        ));

        let unit = fcc_ar_prim(5.26);
        let calc = unit.calculator().unwrap().clone();
        let mut offline = Phonons::new(unit, val_map(&[("supercell", Value::Int(2))])).unwrap();
        let mut ext_forces = Vec::new();
        for mut cfg in offline.displaced_supercells() {
            cfg.set_calculator(Some(calc.clone()));
            ext_forces.push(cfg.get_forces().unwrap());
        }
        offline.set_forces(&ext_forces, &[]).unwrap();
        for (a, b) in offline
            .frequencies(&Vec3::new(0.5, 0.25, 0.0))
            .unwrap()
            .into_iter()
            .zip(ar_ph.frequencies(&Vec3::new(0.5, 0.25, 0.0)).unwrap())
        {
            assert!(fa_close(a, b, 1e-9));
        }

        // phonon error checks
        let mol = Atoms::new(vec![18, 18], vec![0.0, 0.0, 0.0, 3.0, 0.0, 0.0], Cell::default()).unwrap();
        assert!(matches!(Phonons::new(mol, Value::Null), Err(FastAtomsError::PhononError(_))));
        assert!(matches!(
            Phonons::new(
                fcc_ar_prim(5.26),
                val_map(&[("displacement", Value::Float(0.0))])
            ),
            Err(FastAtomsError::PhononError(_))
        ));
    }

    #[test]
    fn m8_neb_autoneb_idpp_and_deck() {
        use crate::neb::*;
        use crate::optimize::*;

        const TILT: f64 = 0.30;
        struct TiltedWell {
            state: calculator::CalculatorState,
            tilt: f64,
        }
        impl TiltedWell {
            fn new(tilt: f64) -> Self {
                Self {
                    state: calculator::CalculatorState::new(Value::empty_map()).unwrap(),
                    tilt,
                }
            }
            fn energy_at(x: f64, tilt: f64) -> f64 {
                (x * x - 1.0) * (x * x - 1.0) + tilt * x
            }
            fn stationary_point(guess: f64, tilt: f64) -> f64 {
                let mut x = guess;
                for _ in 0..200 {
                    let slope = 4.0 * x * x * x - 4.0 * x + tilt;
                    let curvature = 12.0 * x * x - 4.0;
                    x -= slope / curvature;
                }
                x
            }
        }
        impl Calculator for TiltedWell {
            fn name(&self) -> &str { "tilted_well" }
            fn implemented_properties(&self) -> Vec<Property> {
                vec![Property::Energy, Property::FreeEnergy, Property::Forces]
            }
            fn state(&self) -> &calculator::CalculatorState { &self.state }
            fn state_mut(&mut self) -> &mut calculator::CalculatorState { &mut self.state }
            fn compute(&mut self, atoms: &Atoms, _props: &[Property]) -> Result<()> {
                let x = atoms.position(0).x;
                let y = atoms.position(0).y;
                let e = Self::energy_at(x, self.tilt);
                self.state.results.clear();
                self.state.results.energy = Some(e);
                self.state.results.free_energy = Some(e);
                self.state.results.forces =
                    vec![-(4.0 * x * (x * x - 1.0) + self.tilt), -2.0 * y, 0.0];
                Ok(())
            }
        }
        let particle = |x: f64, y: f64, tilt: f64| {
            let mut at = Atoms::default();
            at.append(1, Vec3::new(x, y, 0.0)).unwrap();
            at.set_calculator(Some(Arc::new(Mutex::new(TiltedWell::new(tilt)))));
            at
        };
        let band_opt = |fmax: f64, steps: i64| {
            make_optimizer(
                "fire",
                &val_map(&[
                    ("fmax", Value::Float(fmax)),
                    ("max_steps", Value::Int(steps)),
                    ("line_search", Value::String("none".into())),
                ]),
            )
            .unwrap()
        };

        // interpolation, validation & coordinates
        let interp =
            NEB::interpolate(&particle(-1.0, 0.0, TILT), &particle(1.0, 0.0, TILT), 3, true)
                .unwrap();
        assert_eq!(interp.len(), 5);
        for (k, img) in interp.iter().enumerate() {
            assert!(fa_close(img.position(0).x, -1.0 + 2.0 * (k as f64) / 4.0, 1e-12));
        }

        let mut bare = Atoms::default();
        bare.append(1, Vec3::default()).unwrap();
        assert!(matches!(
            NEB::new(vec![particle(-1.0, 0.0, TILT), particle(1.0, 0.0, TILT)], NEBParameters::default()),
            Err(FastAtomsError::NEBError(_))
        ));
        assert!(matches!(
            NEB::new(vec![particle(-1.0, 0.0, TILT), bare, particle(1.0, 0.0, TILT)], NEBParameters::default()),
            Err(FastAtomsError::NEBError(_))
        ));

        let mut coord_band = NEB::from_endpoints(
            &particle(-1.0, 0.0, TILT),
            &particle(1.0, 0.0, TILT),
            3,
            NEBParameters::default(),
        )
        .unwrap();
        assert_eq!(coord_band.size(), 5);
        assert_eq!(coord_band.movable(), 3);
        assert_eq!(coord_band.ndof(), 9);
        let mut x = coord_band.positions();
        x[0] = 0.5;
        coord_band.set_positions(&x).unwrap();
        assert!(fa_close(coord_band.image(1).unwrap().position(0).x, 0.5, 1e-12));
        assert!(fa_close(coord_band.image(0).unwrap().position(0).x, -1.0, 1e-12));
        assert!(matches!(coord_band.tangent(0), Err(FastAtomsError::NEBError(_))));

        // tangent & projection & climbing image
        let mut proj_band = NEB::from_endpoints(
            &particle(-1.0, 0.4, TILT),
            &particle(1.0, -0.3, TILT),
            7,
            NEBParameters {
                spring_constant: 1.0,
                ..NEBParameters::default()
            },
        )
        .unwrap();
        let pf = proj_band.forces().unwrap();
        for k in 1..(proj_band.size() - 1) {
            let tau = proj_band.tangent(k).unwrap();
            let par: f64 = tau
                .iter()
                .enumerate()
                .map(|(c, &t)| pf[(k - 1) * tau.len() + c] * t)
                .sum();
            assert!(fa_close(par, 0.0, 1e-12));
        }

        let mut ci_band = NEB::from_endpoints(
            &particle(-1.0, 0.4, TILT),
            &particle(1.0, -0.3, TILT),
            7,
            NEBParameters {
                spring_constant: 1.0,
                climbing: true,
                ..NEBParameters::default()
            },
        )
        .unwrap();
        let cif = ci_band.forces().unwrap();
        let top = ci_band.highest_image().unwrap();
        let mut with_parallel = 0;
        for k in 1..(ci_band.size() - 1) {
            let tau = ci_band.tangent(k).unwrap();
            let par: f64 = tau
                .iter()
                .enumerate()
                .map(|(c, &t)| cif[(k - 1) * tau.len() + c] * t)
                .sum();
            if par.abs() > 1e-10 {
                with_parallel += 1;
                assert_eq!(k, top);
            }
        }
        assert_eq!(with_parallel, 1);

        // tilted well saddle: plain vs climbing
        let saddle_x = TiltedWell::stationary_point(0.0, TILT);
        let minimum_x = TiltedWell::stationary_point(-1.0, TILT);
        let final_x = TiltedWell::stationary_point(1.0, TILT);
        let exact = TiltedWell::energy_at(saddle_x, TILT) - TiltedWell::energy_at(minimum_x, TILT);
        let mut plain_err = 0.0;
        let mut climb_err = 0.0;
        for climbing in [false, true] {
            let mut b = NEB::from_endpoints(
                &particle(minimum_x, 0.0, TILT),
                &particle(final_x, 0.0, TILT),
                5,
                NEBParameters {
                    spring_constant: 1.0,
                    climbing,
                    ..NEBParameters::default()
                },
            )
            .unwrap();
            let o = band_opt(1e-8, 5000);
            assert!(b.run(&mut *o.lock().unwrap()).unwrap().converged);
            let prof = b.profile().unwrap();
            let err = (prof.forward_barrier - exact).abs();
            if climbing {
                climb_err = err;
                assert!(fa_close(b.image(prof.highest).unwrap().position(0).x, saddle_x, 1e-6));
                assert!(err < 1e-9);
            } else {
                plain_err = err;
            }
        }
        assert!(plain_err > 1e-3 && climb_err < plain_err);

        // climb_threshold, line_search refusal, and fire/lbfgs/sd driving
        let mut gated = NEB::from_endpoints(
            &particle(-1.0, 0.0, TILT),
            &particle(1.0, 0.0, TILT),
            5,
            NEBParameters {
                spring_constant: 1.0,
                climbing: true,
                climb_threshold: 0.1,
                ..NEBParameters::default()
            },
        )
        .unwrap();
        for k in 1..(gated.size() - 1) {
            let p = gated.image(k).unwrap().position(0) + Vec3::new(0.0, 1.5, 0.0);
            gated.image_mut(k).unwrap().set_position(0, p);
        }
        let _ = gated.forces().unwrap();
        assert!(!gated.is_climbing());
        assert!(gated.run(&mut *band_opt(1e-8, 5000).lock().unwrap()).unwrap().converged);
        assert!(gated.is_climbing());

        let mut wolfe = LBFGS::new(val_map(&[("line_search", Value::String("wolfe".into()))])).unwrap();
        assert!(matches!(
            NEB::from_endpoints(&particle(-1.0, 0.0, TILT), &particle(1.0, 0.0, TILT), 3, NEBParameters::default())
                .unwrap()
                .run(&mut wolfe),
            Err(FastAtomsError::NEBError(_))
        ));

        for alg in ["fire", "lbfgs", "sd"] {
            let mut b = NEB::from_endpoints(
                &particle(minimum_x, 0.0, TILT),
                &particle(final_x, 0.0, TILT),
                5,
                NEBParameters {
                    spring_constant: 1.0,
                    climbing: true,
                    ..NEBParameters::default()
                },
            )
            .unwrap();
            let o = make_optimizer(
                alg,
                &val_map(&[
                    ("fmax", Value::Float(1e-6)),
                    ("max_steps", Value::Int(20000)),
                    ("line_search", Value::String("none".into())),
                ]),
            )
            .unwrap();
            let res = b.run(&mut *o.lock().unwrap()).unwrap();
            assert!(res.converged);
            assert!(fa_close(b.profile().unwrap().forward_barrier, exact, 1e-5));
        }

        // AutoNEB
        let mut auto = AutoNEB::new(
            particle(minimum_x, 0.0, TILT),
            particle(final_x, 0.0, TILT),
            AutoNEBParameters {
                initial_images: 3,
                max_images: 9,
                fmax: 1e-8,
                coarse_fmax: 1e-2,
                max_steps: 5000,
                ..AutoNEBParameters::default()
            },
            NEBParameters {
                spring_constant: 1.0,
                ..NEBParameters::default()
            },
        )
        .unwrap();
        let ares = auto.run("fire", Value::empty_map()).unwrap();
        assert!(ares.converged);
        assert_eq!(auto.band().size(), 9);
        assert_eq!(ares.history[0], 3);
        assert_eq!(*ares.history.last().unwrap(), 9);
        assert!(fa_close(ares.profile.forward_barrier, exact, 1e-8));
        assert!(fa_close(
            auto.band().image(ares.profile.highest).unwrap().position(0).x,
            saddle_x,
            1e-6
        ));

        let mut prune_auto = AutoNEB::new(
            particle(-1.0, 0.0, TILT),
            particle(1.0, 0.0, TILT),
            AutoNEBParameters {
                initial_images: 7,
                max_images: 7,
                prune_tolerance: 1.0,
                ..AutoNEBParameters::default()
            },
            NEBParameters::default(),
        )
        .unwrap();
        let removed = prune_auto.prune_image().unwrap();
        assert!(removed > 0 && removed < 7);
        assert_eq!(prune_auto.band().size(), 6);
        prune_auto.redistribute().unwrap();
        let rp = prune_auto.band_mut().profile().unwrap();
        let last_d = *rp.distances.last().unwrap();
        let spacing = last_d / ((rp.distances.len() - 1) as f64);
        for k in 1..rp.distances.len() {
            assert!(fa_close(rp.distances[k] - rp.distances[k - 1], spacing, 1e-6));
        }

        // IDPP
        let syms = vec!["Ar".into(), "Ar".into(), "Ar".into()];
        let mut ex_i = Atoms::from_symbols(
            &syms,
            vec![0.0, 0.0, 0.0, 3.8, 0.0, 0.0, 1.9, 3.6, 0.0],
            Cell::new(Mat3::diagonal(20.0, 20.0, 20.0), [false; 3]),
        )
        .unwrap();
        let mut ex_f = Atoms::from_symbols(
            &syms,
            vec![3.8, 0.0, 0.0, 0.0, 0.0, 0.0, 1.9, 3.6, 0.0],
            Cell::new(Mat3::diagonal(20.0, 20.0, 20.0), [false; 3]),
        )
        .unwrap();
        ex_i.set_pbc([false; 3]);
        ex_f.set_pbc([false; 3]);
        let worst_approach = |band: &[Atoms]| {
            band.iter()
                .map(|im| closest_approach(im, false))
                .fold(f64::INFINITY, f64::min)
        };
        let lin_band = NEB::interpolate(&ex_i, &ex_f, 5, false).unwrap();
        assert!(fa_close(worst_approach(&lin_band), 0.0, 1e-12));
        let idpp_band1 = idpp_interpolate(&ex_i, &ex_f, 7, &IDPPOptions::default()).unwrap();
        let idpp_band2 = idpp_interpolate(&ex_i, &ex_f, 7, &IDPPOptions::default()).unwrap();
        assert!(worst_approach(&idpp_band1) > 3.0);
        assert_eq!(idpp_band1.len(), 7);
        for k in 0..7 {
            for a in 0..ex_i.size() {
                assert!(fa_close(
                    (idpp_band1[k].position(a) - idpp_band2[k].position(a)).norm(),
                    0.0,
                    1e-15
                ));
            }
        }
        assert!(matches!(
            idpp_interpolate(&ex_i, &ex_f, 2, &IDPPOptions::default()),
            Err(FastAtomsError::NEBError(_))
        ));

        // IDPP gradient check against finite differences
        let mut fd_img = NEB::interpolate(&ex_i, &ex_f, 3, false).unwrap().swap_remove(2);
        let n_idpp = fd_img.size();
        let mut targets = vec![0.0; n_idpp * n_idpp];
        for i in 0..n_idpp {
            for j in 0..n_idpp {
                targets[i * n_idpp + j] = if i == j { 0.0 } else { 2.5 + 0.3 * ((i + j) as f64) };
            }
        }
        fd_img.set_calculator(Some(Arc::new(Mutex::new(IDPPCalculator::new(
            targets, n_idpp, false,
        )))));
        fd_img.set_position(0, Vec3::new(0.31, -0.22, 0.14));
        let analytic_f = fd_img.get_forces().unwrap();
        let h = 1e-6;
        for c in 0..(3 * n_idpp) {
            let mut pos = fd_img.positions().to_vec();
            pos[c] += h;
            fd_img.set_positions(&pos).unwrap();
            let plus = fd_img.get_potential_energy(false).unwrap();
            pos[c] -= 2.0 * h;
            fd_img.set_positions(&pos).unwrap();
            let minus = fd_img.get_potential_energy(false).unwrap();
            pos[c] += h;
            fd_img.set_positions(&pos).unwrap();
            assert!(fa_close(analytic_f[c], -(plus - minus) / (2.0 * h), 1e-7));
        }

        // NEB input deck parsing & building
        let deck_yaml = r#"
structure:
  cell: [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]
  atoms:
    - [Ar, 0.0, 0.0, 0.0]
    - [Ar, 3.8, 0.0, 0.0]

simulation:
  task: neb
  calculator:
    name: lennard_jones
    parameters: {epsilon: 0.0103, sigma: 3.40, cutoff: 9.0}
  neb:
    final:
      cell: [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]
      atoms:
        - [Ar, 0.0, 0.0, 0.0]
        - [Ar, 7.6, 0.0, 0.0]
    images: 5
    spring_constant: 0.5
    climb: true
    tangent: bisect
    fix: [0]
  optimizer: {algorithm: fire, fmax: 0.01, max_steps: 100}
"#;
        let deck = io::yaml_input::read_yaml_string(deck_yaml).unwrap();
        assert_eq!(deck.simulation.task, Task::NEB);
        let mut deck_at = deck.atoms.clone();
        deck_at.set_calculator(Some(
            make_calculator_from_spec(&deck.simulation.calculator).unwrap(),
        ));
        let built_band = make_band(&deck_at, &deck.simulation).unwrap();
        assert_eq!(built_band.size(), 5);
        assert_eq!(built_band.natoms(), 2);
        assert_eq!(built_band.parameters().tangent, Tangent::Bisect);
        assert!(built_band.parameters().climbing);
        assert_eq!(built_band.parameters().fixed_atoms, vec![0]);
        assert!(fa_close(built_band.image(0).unwrap().position(1).x, 3.8, 1e-12));
        assert!(fa_close(built_band.image(4).unwrap().position(1).x, 7.6, 1e-12));
        assert!(built_band.image(2).unwrap().has_calculator());
    }
}
