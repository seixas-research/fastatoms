//! Momentum-conserving q-point triplet generation (`q + q' + q'' = G`).

use std::collections::BTreeMap;

use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};

/// Index-based triplet set for a fixed `q` point on a uniform `n1 × n2 × n3` grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TripletSet {
    pub grid: [usize; 3],
    pub q_index: usize,
    /// `(q_idx, q1_idx, q2_idx)` satisfying `q + q1 + q2 ≡ 0 (mod grid)`.
    pub triplets: Vec<(usize, usize, usize)>,
}

/// Little-group symmetry-reduced triplet set `(q_idx, q1_idx, q2_idx, weight)`
/// where `Σ weight == n1 * n2 * n3`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrreducibleTripletSet {
    pub grid: [usize; 3],
    pub q_index: usize,
    pub triplets: Vec<(usize, usize, usize, usize)>,
}

/// Apply integer fractional rotation `W` (in reciprocal space `q' = W * q`) to
/// a grid index on `grid`, returning `None` if the rotated point does not land
/// on the grid (e.g. non-commensurate anisotropic mesh).
fn rotate_grid_index(grid: [usize; 3], idx: usize, w: &Mat3) -> Option<usize> {
    let q = q_frac_from_grid(grid, idx);
    let qr = *w * q;
    let mut out = [0usize; 3];
    for a in 0..3 {
        let scaled = qr[a] * (grid[a] as f64);
        let rounded = scaled.round();
        if (scaled - rounded).abs() > 1e-4 {
            return None;
        }
        out[a] = (rounded as isize).rem_euclid(grid[a] as isize) as usize;
    }
    Some(grid_index(grid, out))
}

/// Reduce momentum-conserving triplets `(q, q', q'')` using the little group of
/// `q` (`G_q = {W ∈ G : W q ≡ q (mod G)}`) plus permutation symmetry `(q', q'') ↔ (q'', q')`.
pub fn build_irreducible_triplets(
    grid: [usize; 3],
    q_index: usize,
    rotations: &[Mat3],
) -> Result<IrreducibleTripletSet> {
    let full = build_triplets(grid, q_index)?;
    // Filter rotations to the little group of q_index on this mesh
    let mut little: Vec<Mat3> = Vec::new();
    for w in rotations {
        if rotate_grid_index(grid, q_index, w) == Some(q_index) {
            little.push(*w);
        }
    }
    if little.is_empty() {
        little.push(Mat3::identity());
    }

    let mut buckets: BTreeMap<(usize, usize), (usize, usize, usize)> = BTreeMap::new();
    for &(_q, q1, q2) in &full.triplets {
        let mut canon = (q1, q2);
        for w in &little {
            if let (Some(r1), Some(r2)) = (
                rotate_grid_index(grid, q1, w),
                rotate_grid_index(grid, q2, w),
            ) {
                let pair = (r1, r2);
                if pair < canon {
                    canon = pair;
                }
            }
        }
        buckets
            .entry(canon)
            .and_modify(|e| e.2 += 1)
            .or_insert((q1, q2, 1));
    }

    let triplets = buckets
        .into_values()
        .map(|(q1, q2, weight)| (q_index, q1, q2, weight))
        .collect();

    Ok(IrreducibleTripletSet {
        grid,
        q_index,
        triplets,
    })
}

#[inline]
pub fn grid_coords(grid: [usize; 3], idx: usize) -> [usize; 3] {
    let k = idx % grid[2];
    let j = (idx / grid[2]) % grid[1];
    let i = idx / (grid[1] * grid[2]);
    [i, j, k]
}

#[inline]
pub fn grid_index(grid: [usize; 3], coords: [usize; 3]) -> usize {
    (coords[0] * grid[1] + coords[1]) * grid[2] + coords[2]
}

#[inline]
pub fn q_frac_from_grid(grid: [usize; 3], idx: usize) -> Vec3 {
    let [i, j, k] = grid_coords(grid, idx);
    Vec3::new(
        i as f64 / grid[0] as f64,
        j as f64 / grid[1] as f64,
        k as f64 / grid[2] as f64,
    )
}

/// Enumerate all momentum-conserving triplets `(q, q', q'')` for a given `q_index`.
pub fn build_triplets(grid: [usize; 3], q_index: usize) -> Result<TripletSet> {
    let nq = grid[0] * grid[1] * grid[2];
    if nq == 0 {
        return Err(FastAtomsError::phonon("triplets: grid dimensions must be >= 1"));
    }
    if q_index >= nq {
        return Err(FastAtomsError::phonon(format!(
            "triplets: q_index {} out of bounds for {} grid points",
            q_index, nq
        )));
    }
    let [qi, qj, qk] = grid_coords(grid, q_index);
    let mut triplets = Vec::with_capacity(nq);
    for q1 in 0..nq {
        let [i1, j1, k1] = grid_coords(grid, q1);
        let i2 = (grid[0] * 2 - qi - i1) % grid[0];
        let j2 = (grid[1] * 2 - qj - j1) % grid[1];
        let k2 = (grid[2] * 2 - qk - k1) % grid[2];
        let q2 = grid_index(grid, [i2, j2, k2]);
        triplets.push((q_index, q1, q2));
    }
    Ok(TripletSet {
        grid,
        q_index,
        triplets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triplets_conserve_crystal_momentum() {
        let grid = [4, 4, 4];
        let ts = build_triplets(grid, 13).unwrap();
        assert_eq!(ts.triplets.len(), 64);
        for (q, q1, q2) in ts.triplets {
            let [a, b, c] = grid_coords(grid, q);
            let [a1, b1, c1] = grid_coords(grid, q1);
            let [a2, b2, c2] = grid_coords(grid, q2);
            assert_eq!((a + a1 + a2) % grid[0], 0);
            assert_eq!((b + b1 + b2) % grid[1], 0);
            assert_eq!((c + c1 + c2) % grid[2], 0);
        }
    }
}
