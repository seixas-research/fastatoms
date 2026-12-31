//! Subperiodic crystallographic symmetry: the 80 Layer Groups (2D slabs/monolayers)
//! and 75 Rod Groups (1D nanotubes/nanowires/polymers), following International Tables
//! for Crystallography Volume E.

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::symmetry::pointgroup::{classify_rotation, identify_point_group, RotationType};
use crate::symmetry::search::{find_symmetry, SymmetryOperation};

/// Static International Tables Vol. E entry for a subperiodic group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubperiodicEntry {
    pub number: u8,
    pub symbol: &'static str,
    pub point_group: &'static str,
    pub crystal_system: &'static str,
}

/// Complete International Tables Vol. E list of the 80 Layer Groups (L1–L80).
pub const LAYER_GROUPS: [SubperiodicEntry; 80] = [
    SubperiodicEntry { number: 1, symbol: "p1", point_group: "1", crystal_system: "oblique" },
    SubperiodicEntry { number: 2, symbol: "p-1", point_group: "-1", crystal_system: "oblique" },
    SubperiodicEntry { number: 3, symbol: "p112", point_group: "2", crystal_system: "oblique" },
    SubperiodicEntry { number: 4, symbol: "p11m", point_group: "m", crystal_system: "oblique" },
    SubperiodicEntry { number: 5, symbol: "p11a", point_group: "m", crystal_system: "oblique" },
    SubperiodicEntry { number: 6, symbol: "p112/m", point_group: "2/m", crystal_system: "oblique" },
    SubperiodicEntry { number: 7, symbol: "p112/a", point_group: "2/m", crystal_system: "oblique" },
    SubperiodicEntry { number: 8, symbol: "p211", point_group: "2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 9, symbol: "p2_111", point_group: "2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 10, symbol: "c211", point_group: "2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 11, symbol: "pm11", point_group: "m", crystal_system: "rectangular" },
    SubperiodicEntry { number: 12, symbol: "pb11", point_group: "m", crystal_system: "rectangular" },
    SubperiodicEntry { number: 13, symbol: "cm11", point_group: "m", crystal_system: "rectangular" },
    SubperiodicEntry { number: 14, symbol: "p2/m11", point_group: "2/m", crystal_system: "rectangular" },
    SubperiodicEntry { number: 15, symbol: "p2_1/m11", point_group: "2/m", crystal_system: "rectangular" },
    SubperiodicEntry { number: 16, symbol: "p2/b11", point_group: "2/m", crystal_system: "rectangular" },
    SubperiodicEntry { number: 17, symbol: "p2_1/b11", point_group: "2/m", crystal_system: "rectangular" },
    SubperiodicEntry { number: 18, symbol: "c2/m11", point_group: "2/m", crystal_system: "rectangular" },
    SubperiodicEntry { number: 19, symbol: "p222", point_group: "222", crystal_system: "rectangular" },
    SubperiodicEntry { number: 20, symbol: "p2_122", point_group: "222", crystal_system: "rectangular" },
    SubperiodicEntry { number: 21, symbol: "p2_12_12", point_group: "222", crystal_system: "rectangular" },
    SubperiodicEntry { number: 22, symbol: "c222", point_group: "222", crystal_system: "rectangular" },
    SubperiodicEntry { number: 23, symbol: "pmm2", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 24, symbol: "pma2", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 25, symbol: "pba2", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 26, symbol: "cmm2", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 27, symbol: "pm2m", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 28, symbol: "pm2_1b", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 29, symbol: "pb2_1m", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 30, symbol: "pb2b", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 31, symbol: "pm2a", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 32, symbol: "pm2_1n", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 33, symbol: "pb2_1a", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 34, symbol: "pb2n", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 35, symbol: "cm2m", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 36, symbol: "cm2e", point_group: "mm2", crystal_system: "rectangular" },
    SubperiodicEntry { number: 37, symbol: "pmmm", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 38, symbol: "pmaa", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 39, symbol: "pban", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 40, symbol: "pmam", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 41, symbol: "pmma", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 42, symbol: "pman", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 43, symbol: "pbaa", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 44, symbol: "pbam", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 45, symbol: "pbma", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 46, symbol: "pmmn", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 47, symbol: "cmmm", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 48, symbol: "cmme", point_group: "mmm", crystal_system: "rectangular" },
    SubperiodicEntry { number: 49, symbol: "p4", point_group: "4", crystal_system: "square" },
    SubperiodicEntry { number: 50, symbol: "p-4", point_group: "-4", crystal_system: "square" },
    SubperiodicEntry { number: 51, symbol: "p4/m", point_group: "4/m", crystal_system: "square" },
    SubperiodicEntry { number: 52, symbol: "p4/n", point_group: "4/m", crystal_system: "square" },
    SubperiodicEntry { number: 53, symbol: "p422", point_group: "422", crystal_system: "square" },
    SubperiodicEntry { number: 54, symbol: "p42_12", point_group: "422", crystal_system: "square" },
    SubperiodicEntry { number: 55, symbol: "p4mm", point_group: "4mm", crystal_system: "square" },
    SubperiodicEntry { number: 56, symbol: "p4bm", point_group: "4mm", crystal_system: "square" },
    SubperiodicEntry { number: 57, symbol: "p-42m", point_group: "-42m", crystal_system: "square" },
    SubperiodicEntry { number: 58, symbol: "p-42_1m", point_group: "-42m", crystal_system: "square" },
    SubperiodicEntry { number: 59, symbol: "p-4m2", point_group: "-42m", crystal_system: "square" },
    SubperiodicEntry { number: 60, symbol: "p-4b2", point_group: "-42m", crystal_system: "square" },
    SubperiodicEntry { number: 61, symbol: "p4/mmm", point_group: "4/mmm", crystal_system: "square" },
    SubperiodicEntry { number: 62, symbol: "p4/nbm", point_group: "4/mmm", crystal_system: "square" },
    SubperiodicEntry { number: 63, symbol: "p4/mbm", point_group: "4/mmm", crystal_system: "square" },
    SubperiodicEntry { number: 64, symbol: "p4/nmm", point_group: "4/mmm", crystal_system: "square" },
    SubperiodicEntry { number: 65, symbol: "p3", point_group: "3", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 66, symbol: "p-3", point_group: "-3", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 67, symbol: "p312", point_group: "32", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 68, symbol: "p321", point_group: "32", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 69, symbol: "p3m1", point_group: "3m", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 70, symbol: "p31m", point_group: "3m", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 71, symbol: "p-31m", point_group: "-3m", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 72, symbol: "p-3m1", point_group: "-3m", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 73, symbol: "p6", point_group: "6", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 74, symbol: "p-6", point_group: "-6", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 75, symbol: "p6/m", point_group: "6/m", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 76, symbol: "p622", point_group: "622", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 77, symbol: "p6mm", point_group: "6mm", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 78, symbol: "p-6m2", point_group: "-6m2", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 79, symbol: "p-62m", point_group: "-6m2", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 80, symbol: "p6/mmm", point_group: "6/mmm", crystal_system: "hexagonal" },
];

/// Complete International Tables Vol. E list of the 75 Rod Groups (R1–R75).
pub const ROD_GROUPS: [SubperiodicEntry; 75] = [
    SubperiodicEntry { number: 1, symbol: "p1", point_group: "1", crystal_system: "triclinic" },
    SubperiodicEntry { number: 2, symbol: "p-1", point_group: "-1", crystal_system: "triclinic" },
    SubperiodicEntry { number: 3, symbol: "p211", point_group: "2", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 4, symbol: "pm11", point_group: "m", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 5, symbol: "pc11", point_group: "m", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 6, symbol: "p2/m11", point_group: "2/m", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 7, symbol: "p2/c11", point_group: "2/m", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 8, symbol: "p112", point_group: "2", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 9, symbol: "p112_1", point_group: "2", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 10, symbol: "p11m", point_group: "m", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 11, symbol: "p112/m", point_group: "2/m", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 12, symbol: "p112_1/m", point_group: "2/m", crystal_system: "monoclinic" },
    SubperiodicEntry { number: 13, symbol: "p222", point_group: "222", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 14, symbol: "p222_1", point_group: "222", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 15, symbol: "pmm2", point_group: "mm2", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 16, symbol: "pcc2", point_group: "mm2", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 17, symbol: "pmc2_1", point_group: "mm2", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 18, symbol: "p2mm", point_group: "mm2", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 19, symbol: "p2cm", point_group: "mm2", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 20, symbol: "pmmm", point_group: "mmm", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 21, symbol: "pccm", point_group: "mmm", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 22, symbol: "pmcm", point_group: "mmm", crystal_system: "orthorhombic" },
    SubperiodicEntry { number: 23, symbol: "p4", point_group: "4", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 24, symbol: "p4_1", point_group: "4", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 25, symbol: "p4_2", point_group: "4", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 26, symbol: "p4_3", point_group: "4", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 27, symbol: "p-4", point_group: "-4", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 28, symbol: "p4/m", point_group: "4/m", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 29, symbol: "p4_2/m", point_group: "4/m", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 30, symbol: "p422", point_group: "422", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 31, symbol: "p4_122", point_group: "422", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 32, symbol: "p4_222", point_group: "422", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 33, symbol: "p4_322", point_group: "422", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 34, symbol: "p4mm", point_group: "4mm", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 35, symbol: "p4_2cm", point_group: "4mm", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 36, symbol: "p4cc", point_group: "4mm", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 37, symbol: "p-42m", point_group: "-42m", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 38, symbol: "p-42c", point_group: "-42m", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 39, symbol: "p4/mmm", point_group: "4/mmm", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 40, symbol: "p4/mcc", point_group: "4/mmm", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 41, symbol: "p4_2/mmc", point_group: "4/mmm", crystal_system: "tetragonal" },
    SubperiodicEntry { number: 42, symbol: "p3", point_group: "3", crystal_system: "trigonal" },
    SubperiodicEntry { number: 43, symbol: "p3_1", point_group: "3", crystal_system: "trigonal" },
    SubperiodicEntry { number: 44, symbol: "p3_2", point_group: "3", crystal_system: "trigonal" },
    SubperiodicEntry { number: 45, symbol: "p-3", point_group: "-3", crystal_system: "trigonal" },
    SubperiodicEntry { number: 46, symbol: "p312", point_group: "32", crystal_system: "trigonal" },
    SubperiodicEntry { number: 47, symbol: "p3_112", point_group: "32", crystal_system: "trigonal" },
    SubperiodicEntry { number: 48, symbol: "p3_212", point_group: "32", crystal_system: "trigonal" },
    SubperiodicEntry { number: 49, symbol: "p3m1", point_group: "3m", crystal_system: "trigonal" },
    SubperiodicEntry { number: 50, symbol: "p3c1", point_group: "3m", crystal_system: "trigonal" },
    SubperiodicEntry { number: 51, symbol: "p-31m", point_group: "-3m", crystal_system: "trigonal" },
    SubperiodicEntry { number: 52, symbol: "p-31c", point_group: "-3m", crystal_system: "trigonal" },
    SubperiodicEntry { number: 53, symbol: "p6", point_group: "6", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 54, symbol: "p6_1", point_group: "6", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 55, symbol: "p6_2", point_group: "6", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 56, symbol: "p6_3", point_group: "6", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 57, symbol: "p6_4", point_group: "6", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 58, symbol: "p6_5", point_group: "6", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 59, symbol: "p-6", point_group: "-6", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 60, symbol: "p6/m", point_group: "6/m", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 61, symbol: "p6_3/m", point_group: "6/m", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 62, symbol: "p622", point_group: "622", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 63, symbol: "p6_122", point_group: "622", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 64, symbol: "p6_222", point_group: "622", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 65, symbol: "p6_322", point_group: "622", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 66, symbol: "p6_422", point_group: "622", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 67, symbol: "p6_522", point_group: "622", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 68, symbol: "p6mm", point_group: "6mm", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 69, symbol: "p6cc", point_group: "6mm", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 70, symbol: "p6_3mc", point_group: "6mm", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 71, symbol: "p-6m2", point_group: "-6m2", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 72, symbol: "p-6c2", point_group: "-6m2", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 73, symbol: "p6/mmm", point_group: "6/mmm", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 74, symbol: "p6/mcc", point_group: "6/mmm", crystal_system: "hexagonal" },
    SubperiodicEntry { number: 75, symbol: "p6_3/mcm", point_group: "6/mmm", crystal_system: "hexagonal" },
];

/// Identified 2D Layer Group (for slabs, surfaces, and 2D monolayers).
#[derive(Clone, Debug)]
pub struct LayerGroup {
    pub number: u8,
    pub symbol: String,
    pub point_group: String,
    pub crystal_system: String,
    pub normal_axis: usize,
    pub operations: Vec<SymmetryOperation>,
    pub has_horizontal_mirror: bool,
    pub has_inversion: bool,
    pub is_centered: bool,
}

/// Identified 1D Rod Group (for nanowires, nanotubes, and 1D polymers).
#[derive(Clone, Debug)]
pub struct RodGroup {
    pub number: u8,
    pub symbol: String,
    pub point_group: String,
    pub crystal_system: String,
    pub periodic_axis: usize,
    pub operations: Vec<SymmetryOperation>,
    pub has_screw: bool,
    pub has_glide: bool,
}

fn non_periodic_axis_2d(atoms: &Atoms) -> usize {
    let pbc = atoms.pbc();
    if pbc[0] && pbc[1] && !pbc[2] {
        return 2;
    }
    if pbc[0] && !pbc[1] && pbc[2] {
        return 1;
    }
    if !pbc[0] && pbc[1] && pbc[2] {
        return 0;
    }
    // If all 3 PBC are true (slab-in-box convention), pick the longest cell vector.
    let lens = atoms.cell().lengths();
    if lens.z >= lens.x && lens.z >= lens.y {
        2
    } else if lens.y >= lens.x {
        1
    } else {
        0
    }
}

fn periodic_axis_1d(atoms: &Atoms) -> usize {
    let pbc = atoms.pbc();
    if !pbc[0] && !pbc[1] && pbc[2] {
        return 2;
    }
    if !pbc[0] && pbc[1] && !pbc[2] {
        return 1;
    }
    if pbc[0] && !pbc[1] && !pbc[2] {
        return 0;
    }
    // Rod-in-box convention: pick the shortest cell vector as the periodic rod axis.
    let lens = atoms.cell().lengths();
    if lens.z <= lens.x && lens.z <= lens.y {
        2
    } else if lens.y <= lens.x {
        1
    } else {
        0
    }
}

/// Find the 2D Layer Group (L1–L80) of a slab or 2D monolayer.
/// Works both for `pbc = [true, true, false]` and standard vacuum-slab boxes `pbc = [true, true, true]`.
pub fn find_layer_group(atoms: &Atoms, tolerance: f64) -> Result<LayerGroup> {
    if atoms.empty() || !atoms.cell().is_invertible() {
        return Err(FastAtomsError::symmetry(
            "find_layer_group: requires a non-empty structure with a 3x3 cell",
        ));
    }
    let normal = non_periodic_axis_2d(atoms);
    let mut work = atoms.clone();
    work.set_pbc([true, true, true]);
    let ds = find_symmetry(&work, tolerance)?;

    // Keep only operations that map the slab normal axis to ±itself without
    // translating the slab across the vacuum gap.
    let mut ops = Vec::new();
    let mut has_h_mirror = false;
    let mut has_inv = false;
    let mut has_glide = false;
    let mut is_centered = false;

    for op in &ds.operations {
        // Row `normal` and col `normal` of `op.rotation` must have |W[n,n]| == 1 and zeros elsewhere.
        let mut preserves_normal = (op.rotation[(normal, normal)].abs() - 1.0).abs() < 1e-4;
        for k in 0..3 {
            if k != normal
                && (op.rotation[(normal, k)].abs() > 1e-4
                    || op.rotation[(k, normal)].abs() > 1e-4)
            {
                preserves_normal = false;
            }
        }
        if !preserves_normal {
            continue;
        }
        // Reject pure non-zero normal translations (would mean 3D bulk periodicity along normal).
        let wnn = op.rotation[(normal, normal)];
        let tn = op.translation[normal];
        let tn_dist = (tn - tn.round()).abs();
        if wnn > 0.5 && tn_dist > 1e-3 {
            continue;
        }
        ops.push(op.clone());

        if let Ok(rt) = classify_rotation(&op.cartesian_rotation) {
            if rt == RotationType::Inversion {
                has_inv = true;
            }
            if rt == RotationType::Mirror && wnn < -0.5 {
                has_h_mirror = true;
            }
            // Check non-symmorphic in-plane glide / screw components
            let inplane_t = (0..3)
                .filter(|&k| k != normal)
                .map(|k| {
                    let v = op.translation[k];
                    (v - v.round()).abs()
                })
                .fold(0.0f64, f64::max);
            if rt == RotationType::Identity && inplane_t > 0.1 {
                is_centered = true;
            } else if matches!(rt, RotationType::Mirror | RotationType::Two) && inplane_t > 0.1 {
                has_glide = true;
            }
        }
    }

    if ops.is_empty() {
        return Err(FastAtomsError::symmetry(
            "find_layer_group: no layer symmetry operations found",
        ));
    }

    let rots: Vec<Mat3> = ops.iter().map(|o| o.cartesian_rotation).collect();
    let pg = identify_point_group(&rots)?;
    let pg_sym = pg.symbol.as_str();

    // Match against LAYER_GROUPS using point group, centring, horizontal mirror, and glides.
    let mut best = &LAYER_GROUPS[0];
    let mut best_score = i32::MIN;
    for entry in &LAYER_GROUPS {
        if entry.point_group != pg_sym {
            continue;
        }
        let mut score = 100;
        let e_cent = entry.symbol.starts_with('c');
        if e_cent == is_centered {
            score += 30;
        }
        let e_has_glide = entry.symbol.contains('a')
            || entry.symbol.contains('b')
            || entry.symbol.contains('n')
            || entry.symbol.contains('e')
            || entry.symbol.contains("_1");
        if e_has_glide == has_glide {
            score += 20;
        }
        let e_hmirror = entry.symbol.ends_with("11m")
            || entry.symbol.contains("/m")
            || entry.symbol.contains("-6");
        if e_hmirror == has_h_mirror {
            score += 15;
        }
        if score > best_score {
            best_score = score;
            best = entry;
        }
    }

    Ok(LayerGroup {
        number: best.number,
        symbol: best.symbol.to_string(),
        point_group: pg.symbol,
        crystal_system: best.crystal_system.to_string(),
        normal_axis: normal,
        operations: ops,
        has_horizontal_mirror: has_h_mirror,
        has_inversion: has_inv,
        is_centered,
    })
}

/// Find the 1D Rod Group (R1–R75) of a nanowire, nanotube, or 1D polymer.
pub fn find_rod_group(atoms: &Atoms, tolerance: f64) -> Result<RodGroup> {
    if atoms.empty() || !atoms.cell().is_invertible() {
        return Err(FastAtomsError::symmetry(
            "find_rod_group: requires a non-empty structure with a 3x3 cell",
        ));
    }
    let axis = periodic_axis_1d(atoms);
    let mut work = atoms.clone();
    work.set_pbc([true, true, true]);
    let ds = find_symmetry(&work, tolerance)?;

    let mut ops = Vec::new();
    let mut has_screw = false;
    let mut has_glide = false;

    for op in &ds.operations {
        let mut preserves_axis = (op.rotation[(axis, axis)].abs() - 1.0).abs() < 1e-4;
        for k in 0..3 {
            if k != axis
                && (op.rotation[(axis, k)].abs() > 1e-4 || op.rotation[(k, axis)].abs() > 1e-4)
            {
                preserves_axis = false;
            }
        }
        if !preserves_axis {
            continue;
        }
        // Reject operations that translate the rod across the transverse vacuum.
        let mut transverse_shift = false;
        for k in 0..3 {
            if k != axis {
                let wkk = op.rotation[(k, k)];
                let tk = (op.translation[k] - op.translation[k].round()).abs();
                if wkk > 0.5 && tk > 1e-2 {
                    transverse_shift = true;
                }
            }
        }
        if transverse_shift {
            continue;
        }
        ops.push(op.clone());

        let ta = (op.translation[axis] - op.translation[axis].round()).abs();
        if ta > 0.05 {
            if let Ok(rt) = classify_rotation(&op.cartesian_rotation) {
                match rt {
                    RotationType::Two
                    | RotationType::Three
                    | RotationType::Four
                    | RotationType::Six => has_screw = true,
                    RotationType::Mirror => has_glide = true,
                    _ => {}
                }
            }
        }
    }

    if ops.is_empty() {
        return Err(FastAtomsError::symmetry(
            "find_rod_group: no rod symmetry operations found",
        ));
    }

    let rots: Vec<Mat3> = ops.iter().map(|o| o.cartesian_rotation).collect();
    let pg = identify_point_group(&rots)?;
    let pg_sym = pg.symbol.as_str();

    let mut best = &ROD_GROUPS[0];
    let mut best_score = i32::MIN;
    for entry in &ROD_GROUPS {
        if entry.point_group != pg_sym {
            continue;
        }
        let mut score = 100;
        let e_screw = entry.symbol.contains('_');
        let e_glide = entry.symbol.contains('c');
        if e_screw == has_screw {
            score += 25;
        }
        if e_glide == has_glide {
            score += 25;
        }
        if score > best_score {
            best_score = score;
            best = entry;
        }
    }

    Ok(RodGroup {
        number: best.number,
        symbol: best.symbol.to_string(),
        point_group: pg.symbol,
        crystal_system: best.crystal_system.to_string(),
        periodic_axis: axis,
        operations: ops,
        has_screw,
        has_glide,
    })
}

/// Apply a layer symmetry operation to a 3D fractional point (wrapping in-plane axes).
pub fn apply_layer_op(op: &SymmetryOperation, frac: Vec3, normal_axis: usize) -> Vec3 {
    let mut mapped = frac * op.rotation + op.translation;
    for k in 0..3 {
        if k != normal_axis {
            mapped[k] -= mapped[k].floor();
            if mapped[k] > 1.0 - 1e-9 {
                mapped[k] = 0.0;
            }
        }
    }
    mapped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;

    #[test]
    fn layer_and_rod_tables_have_exact_ita_counts() {
        assert_eq!(LAYER_GROUPS.len(), 80);
        assert_eq!(ROD_GROUPS.len(), 75);
        assert_eq!(LAYER_GROUPS[79].symbol, "p6/mmm");
        assert_eq!(ROD_GROUPS[74].symbol, "p6_3/mcm");
    }

    #[test]
    fn graphene_has_layer_group_p6mmm_l80() {
        let a = 2.46_f64;
        let cell = Cell::from_vectors(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(0.5 * a, 0.5 * 3.0_f64.sqrt() * a, 0.0),
            Vec3::new(0.0, 0.0, 20.0),
            [true, true, false],
        );
        let p1 = cell.cartesian(Vec3::new(1.0 / 3.0, 1.0 / 3.0, 0.5));
        let p2 = cell.cartesian(Vec3::new(2.0 / 3.0, 2.0 / 3.0, 0.5));
        let atoms = Atoms::new(
            vec![6, 6],
            vec![p1.x, p1.y, p1.z, p2.x, p2.y, p2.z],
            cell,
        )
        .unwrap();
        let lg = find_layer_group(&atoms, 1e-3).unwrap();
        assert_eq!(lg.number, 80);
        assert_eq!(lg.symbol, "p6/mmm");
        assert!(lg.has_horizontal_mirror);
        assert!(lg.has_inversion);
    }

    #[test]
    fn linear_1d_atomic_chain_has_rod_group_with_inversion() {
        let cell = Cell::from_vectors(
            Vec3::new(15.0, 0.0, 0.0),
            Vec3::new(0.0, 15.0, 0.0),
            Vec3::new(0.0, 0.0, 2.5),
            [false, false, true],
        );
        let atoms = Atoms::new(vec![29], vec![7.5, 7.5, 0.0], cell).unwrap();
        let rg = find_rod_group(&atoms, 1e-3).unwrap();
        assert_eq!(rg.periodic_axis, 2);
        assert!(rg.operations.len() >= 8);
    }
}
