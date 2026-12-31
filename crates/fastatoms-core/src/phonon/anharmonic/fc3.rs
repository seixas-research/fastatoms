//! Compact sparse third-order force constants (`SparseFC3`) with permutation
//! symmetrization, 3rd-order translational ASR, and binary `.fa_fc3` I/O.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::calculators::Calculator;
use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};
use crate::phonon::anharmonic::displacements::displaced_supercell;
use crate::phonon::supercell::SupercellMap;

const FC3_MAGIC: &[u8; 4] = b"FAF3";
const FC3_VERSION: u32 = 1;

/// One 3×3×3 block `Φ_{αβγ}(a, j, k)` where `a` is a primitive-cell index and
/// `j, k` are supercell atom indices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fc3Block {
    pub a: u32,
    pub j: u32,
    pub k: u32,
    pub tensor: [[[f64; 3]; 3]; 3],
}

/// Memory-efficient sparse FC3 tensor storing only primitive-cell first index
/// `a ∈ [0, np_atoms)` and non-zero triplets within `cutoff`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseFC3 {
    pub np_atoms: usize,
    pub ns_atoms: usize,
    pub cutoff: f64,
    pub blocks: Vec<Fc3Block>,
}

impl SparseFC3 {
    pub fn from_blocks(
        np_atoms: usize,
        ns_atoms: usize,
        cutoff: f64,
        mut blocks: Vec<Fc3Block>,
    ) -> Self {
        blocks.sort_by_key(|b| (b.a, b.j, b.k));
        Self {
            np_atoms,
            ns_atoms,
            cutoff,
            blocks,
        }
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Look up `Φ(a, j, k)` in `O(log N_blocks)`.
    pub fn get(&self, a: usize, j: usize, k: usize) -> Option<&[[[f64; 3]; 3]; 3]> {
        let key = (a as u32, j as u32, k as u32);
        self.blocks
            .binary_search_by_key(&key, |b| (b.a, b.j, b.k))
            .ok()
            .map(|idx| &self.blocks[idx].tensor)
    }

    /// Measure the maximum 3rd-order translational ASR violation
    /// `max_{a,j,α,β,γ} |Σ_k Φ_{αβγ}(a, j, k)|`.
    pub fn acoustic_sum_violation(&self) -> f64 {
        let mut sums: BTreeMap<(u32, u32), [[[f64; 3]; 3]; 3]> = BTreeMap::new();
        for b in &self.blocks {
            let entry = sums.entry((b.a, b.j)).or_insert([[[0.0; 3]; 3]; 3]);
            for x in 0..3 {
                for y in 0..3 {
                    for z in 0..3 {
                        entry[x][y][z] += b.tensor[x][y][z];
                    }
                }
            }
        }
        let mut worst = 0.0f64;
        for t in sums.values() {
            for x in 0..3 {
                for y in 0..3 {
                    for z in 0..3 {
                        worst = worst.max(t[x][y][z].abs());
                    }
                }
            }
        }
        worst
    }

    /// Enforce 3rd-order translational ASR `Σ_k Φ_{αβγ}(a, j, k) = 0` for every
    /// `(a, j)` group present in the sparse table.
    pub fn apply_acoustic_sum_rule(&mut self) {
        let mut groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        for (idx, b) in self.blocks.iter().enumerate() {
            groups.entry((b.a, b.j)).or_default().push(idx);
        }
        for indices in groups.values() {
            let inv_len = 1.0 / (indices.len() as f64);
            let mut sum = [[[0.0; 3]; 3]; 3];
            for &idx in indices {
                let t = &self.blocks[idx].tensor;
                for x in 0..3 {
                    for y in 0..3 {
                        for z in 0..3 {
                            sum[x][y][z] += t[x][y][z];
                        }
                    }
                }
            }
            for &idx in indices {
                let t = &mut self.blocks[idx].tensor;
                for x in 0..3 {
                    for y in 0..3 {
                        for z in 0..3 {
                            t[x][y][z] -= sum[x][y][z] * inv_len;
                        }
                    }
                }
            }
        }
    }

    /// Symmetrize `Φ_{αβγ}(a, j, k)` over the available permutations of
    /// `(a, j, k)` inside the sparse table.
    pub fn symmetrize_permutations(&mut self) {
        let index: BTreeMap<(u32, u32, u32), usize> = self
            .blocks
            .iter()
            .enumerate()
            .map(|(idx, b)| ((b.a, b.j, b.k), idx))
            .collect();

        let mut updated = self.blocks.clone();
        for (idx, b) in self.blocks.iter().enumerate() {
            let perms = [
                (b.a, b.j, b.k, [0usize, 1, 2]),
                (b.a, b.k, b.j, [0, 2, 1]),
                (b.j, b.a, b.k, [1, 0, 2]),
                (b.j, b.k, b.a, [1, 2, 0]),
                (b.k, b.a, b.j, [2, 0, 1]),
                (b.k, b.j, b.a, [2, 1, 0]),
            ];
            let mut acc = [[[0.0; 3]; 3]; 3];
            let mut count = 0usize;
            for (pa, pb, pc, order) in perms {
                if let Some(&pidx) = index.get(&(pa, pb, pc)) {
                    let t = &self.blocks[pidx].tensor;
                    for i0 in 0..3 {
                        for i1 in 0..3 {
                            for i2 in 0..3 {
                                let src = [i0, i1, i2];
                                acc[i0][i1][i2] += t[src[order[0]]][src[order[1]]][src[order[2]]];
                            }
                        }
                    }
                    count += 1;
                }
            }
            if count > 0 {
                let inv = 1.0 / (count as f64);
                for i0 in 0..3 {
                    for i1 in 0..3 {
                        for i2 in 0..3 {
                            updated[idx].tensor[i0][i1][i2] = acc[i0][i1][i2] * inv;
                        }
                    }
                }
            }
        }
        self.blocks = updated;
    }

    /// Write compact little-endian binary `.fa_fc3` file.
    pub fn write_binary(&self, path: &Path) -> Result<()> {
        let mut bytes = Vec::with_capacity(40 + self.blocks.len() * (12 + 216));
        bytes.extend_from_slice(FC3_MAGIC);
        bytes.extend_from_slice(&FC3_VERSION.to_le_bytes());
        bytes.extend_from_slice(&(self.np_atoms as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.ns_atoms as u64).to_le_bytes());
        bytes.extend_from_slice(&self.cutoff.to_le_bytes());
        bytes.extend_from_slice(&(self.blocks.len() as u64).to_le_bytes());
        for b in &self.blocks {
            bytes.extend_from_slice(&b.a.to_le_bytes());
            bytes.extend_from_slice(&b.j.to_le_bytes());
            bytes.extend_from_slice(&b.k.to_le_bytes());
            for x in 0..3 {
                for y in 0..3 {
                    for z in 0..3 {
                        bytes.extend_from_slice(&b.tensor[x][y][z].to_le_bytes());
                    }
                }
            }
        }
        fs::write(path, bytes).map_err(|e| {
            FastAtomsError::phonon(format!("fc3: cannot write '{}': {}", path.display(), e))
        })
    }

    /// Read compact little-endian binary `.fa_fc3` file.
    pub fn read_binary(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| {
            FastAtomsError::phonon(format!("fc3: cannot read '{}': {}", path.display(), e))
        })?;
        if bytes.len() < 40 || &bytes[0..4] != FC3_MAGIC {
            return Err(FastAtomsError::phonon(
                "fc3: invalid binary header (expected 'FAF3')",
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version != FC3_VERSION {
            return Err(FastAtomsError::phonon(format!(
                "fc3: unsupported binary version {}",
                version
            )));
        }
        let np_atoms = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let ns_atoms = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
        let cutoff = f64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let nblocks = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
        let expected = 40 + nblocks * 228;
        if bytes.len() != expected {
            return Err(FastAtomsError::phonon(format!(
                "fc3: expected {} bytes for {} blocks, got {}",
                expected,
                nblocks,
                bytes.len()
            )));
        }

        let mut blocks = Vec::with_capacity(nblocks);
        for chunk in bytes[40..].chunks_exact(228) {
            let a = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let j = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let k = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
            let mut tensor = [[[0.0; 3]; 3]; 3];
            let mut off = 12;
            for x in 0..3 {
                for y in 0..3 {
                    for z in 0..3 {
                        tensor[x][y][z] =
                            f64::from_le_bytes(chunk[off..off + 8].try_into().unwrap());
                        off += 8;
                    }
                }
            }
            blocks.push(Fc3Block { a, j, k, tensor });
        }
        Ok(Self::from_blocks(np_atoms, ns_atoms, cutoff, blocks))
    }
}

/// Compute [`SparseFC3`] directly by evaluating 4-point central finite
/// differences `(++, +-, -+, --)` on any FastAtoms [`Calculator`].
pub fn build_fc3_from_calculator(
    supercell: &SupercellMap,
    calc: &mut dyn Calculator,
    distance: f64,
    cutoff: f64,
) -> Result<SparseFC3> {
    if !(distance > 0.0) || !(cutoff > 0.0) {
        return Err(FastAtomsError::phonon(
            "fc3: distance and cutoff must be positive",
        ));
    }
    let np = supercell.unit_cell_size;
    let ns = supercell.size();
    let inv_4d2 = -1.0 / (4.0 * distance * distance);
    let axes = [
        Vec3::new(distance, 0.0, 0.0),
        Vec3::new(0.0, distance, 0.0),
        Vec3::new(0.0, 0.0, distance),
    ];

    let mut map: BTreeMap<(u32, u32, u32), [[[f64; 3]; 3]; 3]> = BTreeMap::new();
    for a in 0..np {
        for j in 0..ns {
            if supercell.atoms.distance(a, j, true)? > cutoff {
                continue;
            }
            let mut k_candidates = Vec::new();
            for k in 0..ns {
                if supercell.atoms.distance(a, k, true)? <= cutoff
                    || supercell.atoms.distance(j, k, true)? <= cutoff
                {
                    k_candidates.push(k);
                }
            }
            for alpha in 0..3 {
                let beta_start = if a == j { alpha } else { 0 };
                for beta in beta_start..3 {
                    let disp = crate::phonon::anharmonic::displacements::Fc3Displacement {
                        atom1: a,
                        atom2: j,
                        d1: axes[alpha],
                        d2: axes[beta],
                    };
                    let mut m_pp = displaced_supercell(&supercell.atoms, &disp, 1.0, 1.0);
                    let mut m_pm = displaced_supercell(&supercell.atoms, &disp, 1.0, -1.0);
                    let mut m_mp = displaced_supercell(&supercell.atoms, &disp, -1.0, 1.0);
                    let mut m_mm = displaced_supercell(&supercell.atoms, &disp, -1.0, -1.0);
                    let f_pp = calc.get_forces(&mut m_pp)?;
                    let f_pm = calc.get_forces(&mut m_pm)?;
                    let f_mp = calc.get_forces(&mut m_mp)?;
                    let f_mm = calc.get_forces(&mut m_mm)?;

                    for &k in &k_candidates {
                        let entry = map
                            .entry((a as u32, j as u32, k as u32))
                            .or_insert([[[0.0; 3]; 3]; 3]);
                        for gamma in 0..3 {
                            let idx = 3 * k + gamma;
                            let val =
                                (f_pp[idx] - f_pm[idx] - f_mp[idx] + f_mm[idx]) * inv_4d2;
                            entry[alpha][beta][gamma] = val;
                            if a == j && alpha != beta {
                                entry[beta][alpha][gamma] = val;
                            }
                        }
                    }
                }
            }
        }
    }

    let blocks: Vec<Fc3Block> = map
        .into_iter()
        .map(|((a, j, k), tensor)| Fc3Block { a, j, k, tensor })
        .collect();
    let mut fc3 = SparseFC3::from_blocks(np, ns, cutoff, blocks);
    fc3.symmetrize_permutations();
    fc3.apply_acoustic_sum_rule();
    Ok(fc3)
}

/// Symmetry-reduced [`SparseFC3`] builder: evaluates 4-point central finite
/// differences ONLY on symmetry-irreducible `(a, j)` pairs under the
/// supercell's space group and rotates the resulting 3rd-order tensor blocks
/// `Φ_{α'β'γ'}(g(a), g(j), g(k)) = Σ R_{αα'} R_{ββ'} R_{γγ'} Φ_{αβγ}(a, j, k)`
/// across every orbit member.
pub fn build_fc3_from_calculator_symmetric(
    supercell: &SupercellMap,
    calc: &mut dyn Calculator,
    distance: f64,
    cutoff: f64,
    tolerance: f64,
) -> Result<SparseFC3> {
    if !(distance > 0.0) || !(cutoff > 0.0) {
        return Err(FastAtomsError::phonon(
            "fc3: distance and cutoff must be positive",
        ));
    }
    let (dataset, pairs) = crate::phonon::anharmonic::displacements::irreducible_fc3_pairs(
        supercell,
        Some(cutoff),
        tolerance,
    )?;
    let np = supercell.unit_cell_size;
    let ns = supercell.size();
    let inv_4d2 = -1.0 / (4.0 * distance * distance);
    let axes = [
        Vec3::new(distance, 0.0, 0.0),
        Vec3::new(0.0, distance, 0.0),
        Vec3::new(0.0, 0.0, distance),
    ];

    let mut map: BTreeMap<(u32, u32, u32), [[[f64; 3]; 3]; 3]> = BTreeMap::new();
    for pair in &pairs {
        let a = pair.atom1;
        let j = pair.atom2;
        let mut k_candidates = Vec::new();
        for k in 0..ns {
            if supercell.atoms.distance(a, k, true)? <= cutoff
                || supercell.atoms.distance(j, k, true)? <= cutoff
            {
                k_candidates.push(k);
            }
        }
        let mut rep_blocks: Vec<(usize, [[[f64; 3]; 3]; 3])> =
            k_candidates.iter().map(|&k| (k, [[[0.0; 3]; 3]; 3])).collect();

        for alpha in 0..3 {
            let beta_start = if a == j { alpha } else { 0 };
            for beta in beta_start..3 {
                let disp = crate::phonon::anharmonic::displacements::Fc3Displacement {
                    atom1: a,
                    atom2: j,
                    d1: axes[alpha],
                    d2: axes[beta],
                };
                let mut m_pp = displaced_supercell(&supercell.atoms, &disp, 1.0, 1.0);
                let mut m_pm = displaced_supercell(&supercell.atoms, &disp, 1.0, -1.0);
                let mut m_mp = displaced_supercell(&supercell.atoms, &disp, -1.0, 1.0);
                let mut m_mm = displaced_supercell(&supercell.atoms, &disp, -1.0, -1.0);
                let f_pp = calc.get_forces(&mut m_pp)?;
                let f_pm = calc.get_forces(&mut m_pm)?;
                let f_mp = calc.get_forces(&mut m_mp)?;
                let f_mm = calc.get_forces(&mut m_mm)?;

                for (k, tensor) in &mut rep_blocks {
                    for gamma in 0..3 {
                        let idx = 3 * (*k) + gamma;
                        let val = (f_pp[idx] - f_pm[idx] - f_mp[idx] + f_mm[idx]) * inv_4d2;
                        tensor[alpha][beta][gamma] = val;
                        if a == j && alpha != beta {
                            tensor[beta][alpha][gamma] = val;
                        }
                    }
                }
            }
        }

        // Rotate representative blocks to every orbit member (a', j', k') = (g(a), g(j), g(k)).
        // Row-vector convention: u_{g(i)} = u_i R_g => Φ'_{a'b'c'} = Σ R_{aa'} R_{bb'} R_{cc'} Φ_{abc}.
        for &(a2, j2, op_idx) in &pair.orbit {
            let r = dataset.operations[op_idx].cartesian_rotation;
            let amap = &dataset.operations[op_idx].atom_map;
            for &(k, ref src) in &rep_blocks {
                let k2 = amap[k];
                let mut dst = [[[0.0; 3]; 3]; 3];
                for x2 in 0..3 {
                    for y2 in 0..3 {
                        for z2 in 0..3 {
                            let mut s = 0.0;
                            for x in 0..3 {
                                let rx = r[(x, x2)];
                                if rx == 0.0 {
                                    continue;
                                }
                                for y in 0..3 {
                                    let rxy = rx * r[(y, y2)];
                                    if rxy == 0.0 {
                                        continue;
                                    }
                                    for z in 0..3 {
                                        s += rxy * r[(z, z2)] * src[x][y][z];
                                    }
                                }
                            }
                            dst[x2][y2][z2] = s;
                        }
                    }
                }
                map.insert((a2 as u32, j2 as u32, k2 as u32), dst);
            }
        }
    }

    let blocks: Vec<Fc3Block> = map
        .into_iter()
        .map(|((a, j, k), tensor)| Fc3Block { a, j, k, tensor })
        .collect();
    let mut fc3 = SparseFC3::from_blocks(np, ns, cutoff, blocks);
    fc3.symmetrize_permutations();
    fc3.apply_acoustic_sum_rule();
    Ok(fc3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phonon::anharmonic::displacements::generate_fc3_pair_displacements;
    use crate::phonon::supercell::make_supercell_diagonal;
    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;

    #[test]
    fn pair_displacements_cutoff_reduces_count() {
        let ar = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], Cell::cubic(5.26))
            .unwrap();
        let sc = make_supercell_diagonal(&ar, 3, 3, 3).unwrap();
        let full = generate_fc3_pair_displacements(&sc, 0.01, None).unwrap();
        let cut = generate_fc3_pair_displacements(&sc, 0.01, Some(5.5)).unwrap();
        assert!(cut.len() < full.len());
        assert!(!cut.is_empty());
    }

    #[test]
    fn sparse_fc3_symmetry_asr_and_binary_round_trip() {
        let mut t1 = [[[0.0; 3]; 3]; 3];
        t1[0][1][2] = 1.5;
        let mut t2 = [[[0.0; 3]; 3]; 3];
        t2[0][2][1] = 1.1;
        let mut fc3 = SparseFC3::from_blocks(
            1,
            2,
            5.0,
            vec![
                Fc3Block { a: 0, j: 0, k: 0, tensor: [[[0.2; 3]; 3]; 3] },
                Fc3Block { a: 0, j: 0, k: 1, tensor: t1 },
                Fc3Block { a: 0, j: 1, k: 0, tensor: t2 },
            ],
        );
        fc3.symmetrize_permutations();
        fc3.apply_acoustic_sum_rule();
        assert!(fc3.acoustic_sum_violation() < 1e-12);

        let path = std::env::temp_dir().join("fastatoms_fc3_test.fa_fc3");
        fc3.write_binary(&path).unwrap();
        let back = SparseFC3::read_binary(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(back, fc3);
    }

    #[test]
    fn symmetric_fc3_matches_full_fc3_with_fewer_pairs() {
        use crate::calculators::LennardJonesCalculator;
        use crate::phonon::anharmonic::displacements::generate_fc3_pair_displacements_symmetric;
        let ar = crate::build::bulk(&["Ar"], crate::build::Lattice::FCC, 5.26, 0.0, false).unwrap();
        let sc = make_supercell_diagonal(&ar, 2, 2, 2).unwrap();
        let full_d = generate_fc3_pair_displacements(&sc, 0.01, Some(4.0)).unwrap();
        let sym_d = generate_fc3_pair_displacements_symmetric(&sc, 0.01, Some(4.0), 1e-4).unwrap();
        assert!(sym_d.len() < full_d.len(), "expected symmetry reduction: {} vs {}", sym_d.len(), full_d.len());

        let mut lj1 = LennardJonesCalculator::default();
        let mut lj2 = LennardJonesCalculator::default();
        let fc3_full = build_fc3_from_calculator(&sc, &mut lj1, 0.01, 4.0).unwrap();
        let fc3_sym = build_fc3_from_calculator_symmetric(&sc, &mut lj2, 0.01, 4.0, 1e-4).unwrap();
        assert_eq!(fc3_full.len(), fc3_sym.len());
        let mut max_diff = 0.0_f64;
        for b in &fc3_full.blocks {
            let t2 = fc3_sym.get(b.a as usize, b.j as usize, b.k as usize).unwrap();
            for x in 0..3 {
                for y in 0..3 {
                    for z in 0..3 {
                        max_diff = max_diff.max((b.tensor[x][y][z] - t2[x][y][z]).abs());
                    }
                }
            }
        }
        assert!(max_diff < 1e-8, "symmetric FC3 differed from full FC3 by {}", max_diff);
    }
}
