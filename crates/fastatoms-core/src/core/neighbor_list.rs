use rayon::prelude::*;

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};

#[derive(Clone, Debug)]
pub struct NeighborListOptions {
    pub cutoff: f64,
    pub per_atom_cutoffs: Vec<f64>,
    pub full: bool,
    pub self_interaction: bool,
    pub store_vectors: bool,
    pub store_distances: bool,
}

impl Default for NeighborListOptions {
    fn default() -> Self {
        Self {
            cutoff: 0.0,
            per_atom_cutoffs: Vec::new(),
            full: true,
            self_interaction: false,
            store_vectors: true,
            store_distances: true,
        }
    }
}

impl NeighborListOptions {
    pub fn new(cutoff: f64) -> Self {
        Self {
            cutoff,
            ..Self::default()
        }
    }

    pub fn half(mut self) -> Self {
        self.full = false;
        self
    }

    pub fn full(mut self) -> Self {
        self.full = true;
        self
    }

    pub fn self_interaction(mut self, enabled: bool) -> Self {
        self.self_interaction = enabled;
        self
    }

    pub fn without_vectors(mut self) -> Self {
        self.store_vectors = false;
        self
    }

    pub fn without_distances(mut self) -> Self {
        self.store_distances = false;
        self
    }
}

#[derive(Clone, Debug, Default)]
pub struct NeighborList {
    pub i: Vec<i32>,
    pub j: Vec<i32>,
    pub shifts: Vec<i32>,
    pub vectors: Vec<f64>,
    pub distances: Vec<f64>,
    pub first: Vec<usize>,
    pub cutoff: f64,
    pub full: bool,
}

impl NeighborList {
    pub fn size(&self) -> usize {
        self.i.len()
    }

    pub fn empty(&self) -> bool {
        self.i.is_empty()
    }

    pub fn natoms(&self) -> usize {
        if self.first.is_empty() {
            0
        } else {
            self.first.len() - 1
        }
    }

    pub fn count(&self, a: usize) -> usize {
        self.first[a + 1] - self.first[a]
    }

    pub fn neighbors_of(&self, a: usize) -> &[i32] {
        &self.j[self.first[a]..self.first[a + 1]]
    }

    pub fn coordination_numbers(&self) -> Vec<i32> {
        let mut counts: Vec<i32> = (0..self.natoms()).map(|a| self.count(a) as i32).collect();
        if !self.full {
            for p in 0..self.size() {
                if self.i[p] != self.j[p] {
                    counts[self.j[p] as usize] += 1;
                }
            }
        }
        counts
    }
}

#[inline(always)]
fn floor_div(a: i32, b: i32) -> i32 {
    let mut q = a / b;
    if (a % b != 0) && ((a < 0) != (b < 0)) {
        q -= 1;
    }
    q
}

struct BinGrid {
    basis: Mat3,
    inverse: Mat3,
    pbc: [bool; 3],
    nbins: [i32; 3],
    search: [i32; 3],
    origin: Vec3,
    inv_width: Vec3,
}

impl Default for BinGrid {
    fn default() -> Self {
        Self {
            basis: Mat3::identity(),
            inverse: Mat3::identity(),
            pbc: [false, false, false],
            nbins: [1, 1, 1],
            search: [1, 1, 1],
            origin: Vec3::default(),
            inv_width: Vec3::default(),
        }
    }
}

fn limit_total_bins(nbins: &mut [i32; 3], natoms: usize) {
    let cap = 64usize.max(8 * natoms);
    let total = |b: &[i32; 3]| (b[0] as usize) * (b[1] as usize) * (b[2] as usize);
    while total(nbins) > cap {
        let largest = if nbins[0] >= nbins[1] && nbins[0] >= nbins[2] {
            0
        } else if nbins[1] >= nbins[2] {
            1
        } else {
            2
        };
        if nbins[largest] <= 1 {
            break;
        }
        nbins[largest] = 1.max(nbins[largest] / 2);
    }
}

#[derive(Default)]
struct ChunkBuffer {
    i: Vec<i32>,
    j: Vec<i32>,
    shifts: Vec<i32>,
    vectors: Vec<f64>,
    distances: Vec<f64>,
}

pub fn build_neighbor_list_simple(atoms: &Atoms, cutoff: f64, full: bool) -> Result<NeighborList> {
    build_neighbor_list(
        atoms,
        &NeighborListOptions {
            cutoff,
            full,
            ..NeighborListOptions::default()
        },
    )
}

pub fn build_neighbor_list(atoms: &Atoms, options: &NeighborListOptions) -> Result<NeighborList> {
    let natoms = atoms.size();
    let cell = atoms.cell();

    let per_atom = !options.per_atom_cutoffs.is_empty();
    if per_atom && options.per_atom_cutoffs.len() != natoms {
        return Err(FastAtomsError::invalid_argument(format!(
            "build_neighbor_list: per_atom_cutoffs has {} entries but there are {} atoms",
            options.per_atom_cutoffs.len(),
            natoms
        )));
    }

    let rc = if per_atom {
        let rmax = options
            .per_atom_cutoffs
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        2.0 * rmax
    } else {
        options.cutoff
    };

    if !(rc > 0.0) || !rc.is_finite() {
        return Err(FastAtomsError::invalid_argument(
            "build_neighbor_list: the cutoff must be positive and finite",
        ));
    }

    let mut result = NeighborList {
        cutoff: if per_atom { rc } else { options.cutoff },
        full: options.full,
        first: vec![0; natoms + 1],
        ..NeighborList::default()
    };
    if natoms == 0 {
        return Ok(result);
    }

    let mut grid = BinGrid::default();
    let periodic = cell.any_pbc();
    if periodic {
        if !cell.is_invertible() {
            return Err(FastAtomsError::invalid_argument(
                "build_neighbor_list: periodic boundary conditions require an invertible cell",
            ));
        }
        grid.pbc = cell.pbc();
        grid.basis = *cell.matrix();
        grid.inverse = *cell.inverse_matrix();
    }

    let mut scaled = vec![0.0; 3 * natoms];
    let mut wrapped = vec![0.0; 3 * natoms];
    let mut wrap_offset = vec![[0i32; 3]; natoms];
    for i in 0..natoms {
        let mut s = atoms.position(i) * grid.inverse;
        for k in 0..3 {
            if grid.pbc[k] {
                let w = s[k].floor();
                wrap_offset[i][k] = w as i32;
                s[k] -= w;
                if s[k] >= 1.0 {
                    s[k] = 0.0;
                    wrap_offset[i][k] += 1;
                }
            }
        }
        s.store(&mut scaled[3 * i..3 * i + 3]);
        (s * grid.basis).store(&mut wrapped[3 * i..3 * i + 3]);
    }

    let heights = if periodic {
        cell.heights()
    } else {
        Vec3::new(1.0, 1.0, 1.0)
    };
    let mut span = Vec3::new(1.0, 1.0, 1.0);
    for k in 0..3 {
        let mut lo = 0.0;
        let mut hi = 1.0;
        if !grid.pbc[k] {
            lo = f64::MAX;
            hi = f64::MIN;
            for i in 0..natoms {
                lo = lo.min(scaled[3 * i + k]);
                hi = hi.max(scaled[3 * i + k]);
            }
        }
        grid.origin[k] = lo;
        span[k] = (hi - lo).max(1e-12);
        let extent = span[k] * if heights[k] > 0.0 { heights[k] } else { 1.0 };
        grid.nbins[k] = 1.max((extent / rc).floor() as i32);
    }
    limit_total_bins(&mut grid.nbins, natoms);

    for k in 0..3 {
        grid.inv_width[k] = (grid.nbins[k] as f64) / span[k];
        let h = if heights[k] > 0.0 { heights[k] } else { 1.0 };
        let mut reach = rc * (grid.nbins[k] as f64) / (h * span[k]);
        if !grid.pbc[k] {
            reach = reach.min(grid.nbins[k] as f64);
        } else if !(reach < 1e6) {
            return Err(FastAtomsError::invalid_argument(format!(
                "build_neighbor_list: a cutoff of {} would need more than a million periodic images along lattice direction {}; check the cutoff and the cell",
                rc, k
            )));
        }
        grid.search[k] = 1.max(reach.ceil() as i32);
    }

    let nb0 = grid.nbins[0];
    let nb1 = grid.nbins[1];
    let nb2 = grid.nbins[2];
    let total_bins = (nb0 as usize) * (nb1 as usize) * (nb2 as usize);

    let mut bin_of_atom = vec![0i32; natoms];
    let mut bin_start = vec![0usize; total_bins + 1];
    for i in 0..natoms {
        let mut b = [0i32; 3];
        for k in 0..3 {
            let t = (scaled[3 * i + k] - grid.origin[k]) * grid.inv_width[k];
            b[k] = (t.floor() as i32).clamp(0, grid.nbins[k] - 1);
        }
        let index = (b[0] * nb1 + b[1]) * nb2 + b[2];
        bin_of_atom[i] = index;
        bin_start[(index as usize) + 1] += 1;
    }
    for idx in 1..bin_start.len() {
        bin_start[idx] += bin_start[idx - 1];
    }

    let mut atoms_in_bin = vec![0i32; natoms];
    {
        let mut fill = bin_start[..total_bins].to_vec();
        for (i, &bin) in bin_of_atom.iter().enumerate() {
            let b = bin as usize;
            atoms_in_bin[fill[b]] = i as i32;
            fill[b] += 1;
        }
    }

    let nthreads = rayon::current_num_threads().max(1).min(natoms);
    let chunk = natoms.div_ceil(nthreads);
    let rc2 = rc * rc;
    let radii = &options.per_atom_cutoffs;
    let store_vectors = options.store_vectors;
    let store_distances = options.store_distances;
    let want_full = options.full;
    let self_interaction = options.self_interaction;

    let buffers: Vec<ChunkBuffer> = (0..nthreads)
        .into_par_iter()
        .map(|tid| {
            let begin = natoms.min(tid * chunk);
            let end = natoms.min(begin + chunk);
            let est = (end - begin) * 16;
            let mut buf = ChunkBuffer {
                i: Vec::with_capacity(est),
                j: Vec::with_capacity(est),
                shifts: Vec::with_capacity(est * 3),
                vectors: if store_vectors {
                    Vec::with_capacity(est * 3)
                } else {
                    Vec::new()
                },
                distances: if store_distances {
                    Vec::with_capacity(est)
                } else {
                    Vec::new()
                },
            };

            for i in begin..end {
                let ri = Vec3::load(&wrapped[3 * i..3 * i + 3]);
                let rc_i = if per_atom { radii[i] } else { 0.0 };
                let base = bin_of_atom[i];
                let b2 = base % nb2;
                let b1 = (base / nb2) % nb1;
                let b0 = base / (nb2 * nb1);

                for d0 in -grid.search[0]..=grid.search[0] {
                    let mut c0 = b0 + d0;
                    let mut image0 = 0;
                    if grid.pbc[0] {
                        image0 = floor_div(c0, nb0);
                        c0 -= image0 * nb0;
                    } else if c0 < 0 || c0 >= nb0 {
                        continue;
                    }
                    for d1 in -grid.search[1]..=grid.search[1] {
                        let mut c1 = b1 + d1;
                        let mut image1 = 0;
                        if grid.pbc[1] {
                            image1 = floor_div(c1, nb1);
                            c1 -= image1 * nb1;
                        } else if c1 < 0 || c1 >= nb1 {
                            continue;
                        }
                        for d2 in -grid.search[2]..=grid.search[2] {
                            let mut c2 = b2 + d2;
                            let mut image2 = 0;
                            if grid.pbc[2] {
                                image2 = floor_div(c2, nb2);
                                c2 -= image2 * nb2;
                            } else if c2 < 0 || c2 >= nb2 {
                                continue;
                            }

                            let offset = grid.basis.row(0) * (image0 as f64)
                                + grid.basis.row(1) * (image1 as f64)
                                + grid.basis.row(2) * (image2 as f64);
                            let bin = ((c0 * nb1 + c1) * nb2 + c2) as usize;

                            for &jj in &atoms_in_bin[bin_start[bin]..bin_start[bin + 1]] {
                                let j = jj as usize;
                                let sx = image0 - wrap_offset[j][0] + wrap_offset[i][0];
                                let sy = image1 - wrap_offset[j][1] + wrap_offset[i][1];
                                let sz = image2 - wrap_offset[j][2] + wrap_offset[i][2];

                                let same_site = j == i && sx == 0 && sy == 0 && sz == 0;
                                if same_site && !self_interaction {
                                    continue;
                                }
                                if !want_full && !same_site {
                                    let keep = sx > 0
                                        || (sx == 0 && sy > 0)
                                        || (sx == 0 && sy == 0 && sz > 0)
                                        || (sx == 0 && sy == 0 && sz == 0 && j > i);
                                    if !keep {
                                        continue;
                                    }
                                }

                                let dr = Vec3::load(&wrapped[3 * j..3 * j + 3]) + offset - ri;
                                let d2r = dr.norm2();
                                let limit2 = if per_atom {
                                    let sum = rc_i + radii[j];
                                    sum * sum
                                } else {
                                    rc2
                                };
                                if d2r >= limit2 {
                                    continue;
                                }

                                buf.i.push(i as i32);
                                buf.j.push(jj);
                                buf.shifts.push(sx);
                                buf.shifts.push(sy);
                                buf.shifts.push(sz);
                                if store_vectors {
                                    buf.vectors.push(dr.x);
                                    buf.vectors.push(dr.y);
                                    buf.vectors.push(dr.z);
                                }
                                if store_distances {
                                    buf.distances.push(d2r.sqrt());
                                }
                            }
                        }
                    }
                }
            }
            buf
        })
        .collect();

    let npairs: usize = buffers.iter().map(|b| b.i.len()).sum();
    result.i.reserve(npairs);
    result.j.reserve(npairs);
    result.shifts.reserve(3 * npairs);
    if store_vectors {
        result.vectors.reserve(3 * npairs);
    }
    if store_distances {
        result.distances.reserve(npairs);
    }
    for buf in buffers {
        result.i.extend_from_slice(&buf.i);
        result.j.extend_from_slice(&buf.j);
        result.shifts.extend_from_slice(&buf.shifts);
        result.vectors.extend_from_slice(&buf.vectors);
        result.distances.extend_from_slice(&buf.distances);
    }

    for &owner in &result.i {
        result.first[(owner as usize) + 1] += 1;
    }
    for idx in 1..result.first.len() {
        result.first[idx] += result.first[idx - 1];
    }

    Ok(result)
}

/// Structure-of-Arrays (SoA) coordinate layout for SIMD-friendly kernels.
#[derive(Clone, Debug, Default)]
pub struct PositionSoA {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
}

impl PositionSoA {
    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Populate (or overwrite in place, reusing allocations) from interleaved
    /// AoS `[x0, y0, z0, x1, y1, z1, ...]` coordinates.
    pub fn load_from_aos(&mut self, aos: &[f64]) {
        let n = aos.len() / 3;
        self.x.clear();
        self.y.clear();
        self.z.clear();
        self.x.reserve(n);
        self.y.reserve(n);
        self.z.reserve(n);
        for i in 0..n {
            self.x.push(aos[3 * i]);
            self.y.push(aos[3 * i + 1]);
            self.z.push(aos[3 * i + 2]);
        }
    }

    pub fn from_aos(aos: &[f64]) -> Self {
        let mut out = Self::default();
        out.load_from_aos(aos);
        out
    }
}

/// Verlet / skin-list cache wrapping [`build_neighbor_list`].
///
/// Builds a neighbor list with cutoff `rc + skin` and reuses it across steps
/// until any atom moves more than `0.5 * skin` from its reference position, or
/// until the atom count, cell matrix, PBC flags, cutoff, or `full` flag change.
#[derive(Clone, Debug, Default)]
pub struct NeighborListCache {
    list: NeighborList,
    ref_positions: Vec<f64>,
    ref_cell: Mat3,
    ref_pbc: [bool; 3],
    base_cutoff: f64,
    skin: f64,
    full: bool,
    self_interaction: bool,
    store_vectors: bool,
    store_distances: bool,
    valid: bool,
    rebuilds: usize,
}

impl NeighborListCache {
    pub fn new(skin: f64) -> Self {
        Self {
            skin: skin.max(0.0),
            ..Self::default()
        }
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    pub fn rebuild_count(&self) -> usize {
        self.rebuilds
    }

    pub fn skin(&self) -> f64 {
        self.skin
    }

    pub fn set_skin(&mut self, skin: f64) {
        let clamped = skin.max(0.0);
        if (clamped - self.skin).abs() > 0.0 {
            self.skin = clamped;
            self.valid = false;
        }
    }

    fn needs_rebuild(&self, atoms: &Atoms, options: &NeighborListOptions) -> bool {
        if !self.valid || self.skin <= 0.0 || !options.per_atom_cutoffs.is_empty() {
            return true;
        }
        let natoms = atoms.size();
        if self.ref_positions.len() != 3 * natoms
            || self.ref_cell != *atoms.cell().matrix()
            || self.ref_pbc != atoms.pbc()
            || (self.base_cutoff - options.cutoff).abs() > 1e-15
            || self.full != options.full
            || self.self_interaction != options.self_interaction
            || (options.store_vectors && !self.store_vectors)
            || (options.store_distances && !self.store_distances)
        {
            return true;
        }
        let half_skin = 0.5 * self.skin;
        let max_disp2 = half_skin * half_skin;
        let pos = atoms.positions();
        let cell = atoms.cell();
        let use_mic = cell.any_pbc() && cell.is_invertible();
        for i in 0..natoms {
            let raw = Vec3::new(
                pos[3 * i] - self.ref_positions[3 * i],
                pos[3 * i + 1] - self.ref_positions[3 * i + 1],
                pos[3 * i + 2] - self.ref_positions[3 * i + 2],
            );
            let d = if use_mic { cell.minimum_image(raw) } else { raw };
            if d.norm2() > max_disp2 {
                return true;
            }
        }
        false
    }

    fn refresh_pair_geometry(&mut self, atoms: &Atoms, want_vectors: bool, want_distances: bool) {
        if !want_vectors && !want_distances {
            return;
        }
        let npairs = self.list.size();
        let pos = atoms.positions();
        let m = atoms.cell().matrix();
        if want_vectors {
            self.list.vectors.resize(3 * npairs, 0.0);
        }
        if want_distances {
            self.list.distances.resize(npairs, 0.0);
        }
        for p in 0..npairs {
            let a = self.list.i[p] as usize;
            let b = self.list.j[p] as usize;
            let s0 = self.list.shifts[3 * p] as f64;
            let s1 = self.list.shifts[3 * p + 1] as f64;
            let s2 = self.list.shifts[3 * p + 2] as f64;
            let sx = s0 * m.m[0] + s1 * m.m[3] + s2 * m.m[6];
            let sy = s0 * m.m[1] + s1 * m.m[4] + s2 * m.m[7];
            let sz = s0 * m.m[2] + s1 * m.m[5] + s2 * m.m[8];
            let dx = pos[3 * b] + sx - pos[3 * a];
            let dy = pos[3 * b + 1] + sy - pos[3 * a + 1];
            let dz = pos[3 * b + 2] + sz - pos[3 * a + 2];
            if want_vectors {
                self.list.vectors[3 * p] = dx;
                self.list.vectors[3 * p + 1] = dy;
                self.list.vectors[3 * p + 2] = dz;
            }
            if want_distances {
                self.list.distances[p] = (dx * dx + dy * dy + dz * dz).sqrt();
            }
        }
    }

    /// Return the cached (or freshly rebuilt) neighbor list covering at least
    /// `options.cutoff + skin`, together with a flag indicating whether a
    /// rebuild occurred.
    pub fn get_or_update(
        &mut self,
        atoms: &Atoms,
        options: &NeighborListOptions,
    ) -> Result<(&NeighborList, bool)> {
        if !self.needs_rebuild(atoms, options) {
            self.refresh_pair_geometry(atoms, options.store_vectors, options.store_distances);
            return Ok((&self.list, false));
        }

        let mut build_opts = options.clone();
        if self.skin > 0.0 && build_opts.per_atom_cutoffs.is_empty() {
            build_opts.cutoff += self.skin;
        }
        self.list = build_neighbor_list(atoms, &build_opts)?;
        self.ref_positions.clear();
        self.ref_positions.extend_from_slice(atoms.positions());
        self.ref_cell = *atoms.cell().matrix();
        self.ref_pbc = atoms.pbc();
        self.base_cutoff = options.cutoff;
        self.full = options.full;
        self.self_interaction = options.self_interaction;
        self.store_vectors = options.store_vectors;
        self.store_distances = options.store_distances;
        self.valid = true;
        self.rebuilds += 1;
        Ok((&self.list, true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculators::{Calculator, LennardJonesCalculator, Property};
    use crate::core::cell::Cell;
    use crate::io::parameters::Value;
    use approx::assert_abs_diff_eq;

    #[test]
    fn position_soa_reuses_allocation() {
        let mut soa = PositionSoA::from_aos(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(soa.len(), 2);
        assert_eq!(soa.x, vec![1.0, 4.0]);
        assert_eq!(soa.y, vec![2.0, 5.0]);
        assert_eq!(soa.z, vec![3.0, 6.0]);
        let cap = soa.x.capacity();
        soa.load_from_aos(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        assert_eq!(soa.x.capacity(), cap);
        assert_eq!(soa.z, vec![9.0, 12.0]);
    }

    #[test]
    fn neighbor_list_cache_reuses_and_invalidates() {
        let ar = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], Cell::cubic(5.3))
            .unwrap();
        let mut atoms = ar.repeat(3, 3, 3).unwrap();
        let opts = NeighborListOptions {
            cutoff: 6.0,
            full: false,
            store_vectors: false,
            store_distances: false,
            ..Default::default()
        };

        let mut cache = NeighborListCache::new(1.0);
        let (_, rebuilt1) = cache.get_or_update(&atoms, &opts).unwrap();
        assert!(rebuilt1);
        assert_eq!(cache.rebuild_count(), 1);

        // Small displacement (< 0.5 * skin = 0.5 A) must reuse the cached list.
        let mut p = atoms.position(0);
        p.x += 0.2;
        atoms.set_position(0, p);
        let (_, rebuilt2) = cache.get_or_update(&atoms, &opts).unwrap();
        assert!(!rebuilt2);
        assert_eq!(cache.rebuild_count(), 1);

        // Large displacement (> 0.5 * skin = 0.5 A) must trigger a rebuild.
        p.x += 0.4;
        atoms.set_position(0, p);
        let (_, rebuilt3) = cache.get_or_update(&atoms, &opts).unwrap();
        assert!(rebuilt3);
        assert_eq!(cache.rebuild_count(), 2);

        // Cell change must trigger a rebuild.
        let mut bigger = *atoms.cell();
        bigger.set_matrix(Mat3::diagonal(16.2, 16.2, 16.2));
        atoms.set_cell(bigger, false).unwrap();
        let (_, rebuilt4) = cache.get_or_update(&atoms, &opts).unwrap();
        assert!(rebuilt4);
        assert_eq!(cache.rebuild_count(), 3);
    }

    #[test]
    fn lennard_jones_skin_matches_exact_rebuild() {
        let ar = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], Cell::cubic(5.3))
            .unwrap();
        let mut atoms = ar.repeat(3, 3, 3).unwrap();

        let mut params_cached = Value::empty_map();
        params_cached.insert("cutoff".to_string(), Value::Float(8.0)).unwrap();
        params_cached.insert("skin".to_string(), Value::Float(1.0)).unwrap();
        let mut lj_cached = LennardJonesCalculator::new(params_cached).unwrap();

        let mut params_exact = Value::empty_map();
        params_exact.insert("cutoff".to_string(), Value::Float(8.0)).unwrap();
        params_exact.insert("skin".to_string(), Value::Float(0.0)).unwrap();
        let mut lj_exact = LennardJonesCalculator::new(params_exact).unwrap();

        // Step 1: initial build.
        lj_cached.compute(&atoms, &[Property::Energy, Property::Forces, Property::Stress]).unwrap();
        lj_exact.compute(&atoms, &[Property::Energy, Property::Forces, Property::Stress]).unwrap();
        assert_eq!(lj_cached.neighbor_list_rebuilds(), 1);
        assert_abs_diff_eq!(
            lj_cached.results().energy.unwrap(),
            lj_exact.results().energy.unwrap(),
            epsilon = 1e-12
        );

        // Step 2: move an atom within half-skin; cached list is reused and results match exactly.
        let mut p = atoms.position(0);
        p.x += 0.25;
        p.y -= 0.15;
        atoms.set_position(0, p);
        lj_cached.compute(&atoms, &[Property::Energy, Property::Forces, Property::Stress]).unwrap();
        lj_exact.compute(&atoms, &[Property::Energy, Property::Forces, Property::Stress]).unwrap();
        assert_eq!(lj_cached.neighbor_list_rebuilds(), 1);
        assert_abs_diff_eq!(
            lj_cached.results().energy.unwrap(),
            lj_exact.results().energy.unwrap(),
            epsilon = 1e-12
        );
        for (a, b) in lj_cached.results().forces.iter().zip(lj_exact.results().forces.iter()) {
            assert_abs_diff_eq!(*a, *b, epsilon = 1e-12);
        }
        for (a, b) in lj_cached.results().stress.unwrap().iter().zip(lj_exact.results().stress.unwrap().iter()) {
            assert_abs_diff_eq!(*a, *b, epsilon = 1e-12);
        }
    }

    #[test]
    fn neighbor_list_cache_refreshes_vectors_and_respects_options() {
        let mut atoms = Atoms::from_symbols(
            &["Ar".into(), "Ar".into()],
            vec![0.0, 0.0, 0.0, 3.5, 0.0, 0.0],
            Cell::cubic(12.0),
        )
        .unwrap();
        let mut cache = NeighborListCache::new(1.0);
        let opts = NeighborListOptions {
            cutoff: 4.5,
            full: false,
            self_interaction: false,
            store_vectors: true,
            store_distances: true,
            ..Default::default()
        };
        let (nl1, rebuilt1) = cache.get_or_update(&atoms, &opts).unwrap();
        assert!(rebuilt1);
        assert_abs_diff_eq!(nl1.distances[0], 3.5, epsilon = 1e-12);

        // Move within half-skin: cache hit must refresh stored vectors and distances!
        atoms.set_position(1, Vec3::new(3.7, 0.0, 0.0));
        let (nl2, rebuilt2) = cache.get_or_update(&atoms, &opts).unwrap();
        assert!(!rebuilt2);
        assert_abs_diff_eq!(nl2.distances[0], 3.7, epsilon = 1e-12);
        assert_abs_diff_eq!(nl2.vectors[0], 3.7, epsilon = 1e-12);

        // Changing self_interaction must trigger a rebuild, and coordination_numbers
        // must not double-count self pairs.
        let opts_self = NeighborListOptions {
            self_interaction: true,
            ..opts
        };
        let (nl3, rebuilt3) = cache.get_or_update(&atoms, &opts_self).unwrap();
        assert!(rebuilt3);
        assert_eq!(nl3.coordination_numbers(), vec![2, 2]);
    }
}
