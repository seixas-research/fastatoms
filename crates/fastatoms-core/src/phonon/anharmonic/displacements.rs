//! Cutoff-aware pair displacement generation for 3rd-order force constants (FC3).

use crate::core::atoms::Atoms;
use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};
use crate::phonon::supercell::SupercellMap;

/// One pair of atomic displacements used to evaluate a 3×3×3 block of FC3 via
/// 4-point central finite differences `(++, +-, -+, --)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fc3Displacement {
    /// Supercell index of the first displaced atom (in `0..unit_cell_size`).
    pub atom1: usize,
    /// Supercell index of the second displaced atom.
    pub atom2: usize,
    /// Displacement vector for `atom1` in Å.
    pub d1: Vec3,
    /// Displacement vector for `atom2` in Å.
    pub d2: Vec3,
}

/// Generate Cartesian pair displacements for all `(a, j)` with `a < unit_cell_size`
/// and minimum-image distance `|r_j - r_a| <= cutoff` (when `cutoff` is `Some`).
pub fn generate_fc3_pair_displacements(
    supercell: &SupercellMap,
    distance: f64,
    cutoff: Option<f64>,
) -> Result<Vec<Fc3Displacement>> {
    if !(distance > 0.0) || !distance.is_finite() {
        return Err(FastAtomsError::phonon(
            "fc3: displacement distance must be positive and finite",
        ));
    }
    if let Some(rc) = cutoff {
        if !(rc > 0.0) || !rc.is_finite() {
            return Err(FastAtomsError::phonon(
                "fc3: pair cutoff radius must be positive and finite",
            ));
        }
    }

    let np = supercell.unit_cell_size;
    let ns = supercell.size();
    let axes = [
        Vec3::new(distance, 0.0, 0.0),
        Vec3::new(0.0, distance, 0.0),
        Vec3::new(0.0, 0.0, distance),
    ];

    let mut out = Vec::new();
    for a in 0..np {
        for j in 0..ns {
            if let Some(rc) = cutoff {
                let d = supercell.atoms.distance(a, j, true)?;
                if d > rc {
                    continue;
                }
            }
            for &d1 in &axes {
                for &d2 in &axes {
                    out.push(Fc3Displacement {
                        atom1: a,
                        atom2: j,
                        d1,
                        d2,
                    });
                }
            }
        }
    }
    Ok(out)
}

/// Construct a supercell with `atom1` shifted by `s1 * d1` and `atom2` shifted
/// by `s2 * d2` (handles `atom1 == atom2` correctly by summing both shifts).
pub fn displaced_supercell(atoms: &Atoms, disp: &Fc3Displacement, s1: f64, s2: f64) -> Atoms {
    let mut moved = atoms.clone();
    let p1 = moved.position(disp.atom1) + disp.d1 * s1;
    moved.set_position(disp.atom1, p1);
    let p2 = moved.position(disp.atom2) + disp.d2 * s2;
    moved.set_position(disp.atom2, p2);
    moved
}
