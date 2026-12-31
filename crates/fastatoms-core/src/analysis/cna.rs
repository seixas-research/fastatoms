//! Common Neighbor Analysis (CNA) and Adaptive CNA (a-CNA) for local crystal
//! structure classification (`FCC`, `HCP`, `BCC`, `Icosahedral`, `Other`),
//! following Honeycutt & Andersen (1987) and Stukowski (2012).
//!
//! Uses relative neighbor displacement vectors (`|v_a - v_b| <= r_c`) so the
//! common-neighbor bond graph is immune to small-supercell periodic wraparound.

use std::collections::BTreeMap;

use crate::core::atoms::Atoms;
use crate::core::neighbor_list::{build_neighbor_list, NeighborListOptions};
use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};

/// Local crystalline phase classification assigned by CNA / a-CNA.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CnaStructure {
    Other = 0,
    Fcc = 1,
    Hcp = 2,
    Bcc = 3,
    Icosahedral = 4,
}

impl CnaStructure {
    pub fn name(self) -> &'static str {
        match self {
            Self::Other => "Other",
            Self::Fcc => "FCC",
            Self::Hcp => "HCP",
            Self::Bcc => "BCC",
            Self::Icosahedral => "ICO",
        }
    }
}

/// Output of a Common Neighbor Analysis run.
#[derive(Clone, Debug)]
pub struct CnaResult {
    pub structures: Vec<CnaStructure>,
    pub counts: BTreeMap<String, usize>,
    pub fractions: BTreeMap<String, f64>,
}

/// Compute the Honeycutt–Andersen `(n_cn, n_b, n_lcb)` signature for bond `(0, j)`
/// among local neighbor displacement vectors `vecs` within cutoff `rc`.
fn vector_cna_signature(vecs: &[Vec3], j: usize, rc2: f64) -> (usize, usize, usize) {
    let vj = vecs[j];
    let mut common: Vec<usize> = Vec::new();
    for (k, &vk) in vecs.iter().enumerate() {
        if k != j && (vk - vj).norm2() <= rc2 {
            common.push(k);
        }
    }
    let n_cn = common.len();
    if n_cn == 0 {
        return (0, 0, 0);
    }
    let mut sub_adj: Vec<Vec<usize>> = vec![Vec::new(); n_cn];
    let mut n_b = 0usize;
    for a in 0..n_cn {
        let va = vecs[common[a]];
        for b in (a + 1)..n_cn {
            if (va - vecs[common[b]]).norm2() <= rc2 {
                sub_adj[a].push(b);
                sub_adj[b].push(a);
                n_b += 1;
            }
        }
    }
    fn dfs_longest(
        node: usize,
        start: usize,
        depth: usize,
        sub_adj: &[Vec<usize>],
        visited: &mut [bool],
    ) -> usize {
        visited[node] = true;
        let mut best = depth;
        for &nxt in &sub_adj[node] {
            if nxt == start && depth >= 2 {
                best = best.max(depth + 1);
            } else if !visited[nxt] {
                best = best.max(dfs_longest(nxt, start, depth + 1, sub_adj, visited));
            }
        }
        visited[node] = false;
        best
    }
    let mut n_lcb = 0usize;
    let mut visited = vec![false; n_cn];
    for start in 0..n_cn {
        if !sub_adj[start].is_empty() {
            n_lcb = n_lcb.max(dfs_longest(start, start, 0, &sub_adj, &mut visited));
        }
    }
    (n_cn, n_b, n_lcb)
}

fn classify_from_vectors(vecs: &[Vec3], rc: f64) -> CnaStructure {
    let n = vecs.len();
    if n != 12 && n != 14 {
        return CnaStructure::Other;
    }
    let rc2 = rc * rc;
    let mut c421 = 0usize;
    let mut c422 = 0usize;
    let mut c555 = 0usize;
    let mut c666 = 0usize;
    let mut c444 = 0usize;
    for j in 0..n {
        match vector_cna_signature(vecs, j, rc2) {
            (4, 2, 1) => c421 += 1,
            (4, 2, 2) => c422 += 1,
            (5, 5, 5) => c555 += 1,
            (6, 6, 6) => c666 += 1,
            (4, 4, 4) => c444 += 1,
            _ => {}
        }
    }
    if n == 12 && c421 == 12 {
        CnaStructure::Fcc
    } else if n == 12 && c421 == 6 && c422 == 6 {
        CnaStructure::Hcp
    } else if n == 12 && c555 == 12 {
        CnaStructure::Icosahedral
    } else if n == 14 && c666 == 8 && c444 == 6 {
        CnaStructure::Bcc
    } else {
        CnaStructure::Other
    }
}

fn summarize(structures: Vec<CnaStructure>) -> CnaResult {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for s in [
        CnaStructure::Fcc,
        CnaStructure::Hcp,
        CnaStructure::Bcc,
        CnaStructure::Icosahedral,
        CnaStructure::Other,
    ] {
        counts.insert(s.name().to_string(), 0);
    }
    for &s in &structures {
        *counts.entry(s.name().to_string()).or_insert(0) += 1;
    }
    let denom = structures.len().max(1) as f64;
    let fractions: BTreeMap<String, f64> = counts
        .iter()
        .map(|(k, &v)| (k.clone(), (v as f64) / denom))
        .collect();
    CnaResult {
        structures,
        counts,
        fractions,
    }
}

/// Fixed-cutoff Common Neighbor Analysis (CNA).
pub fn common_neighbor_analysis(atoms: &Atoms, cutoff: f64) -> Result<CnaResult> {
    if !(cutoff > 0.0) {
        return Err(FastAtomsError::analysis("cna: cutoff must be positive"));
    }
    let n = atoms.size();
    let nl = build_neighbor_list(
        atoms,
        &NeighborListOptions {
            cutoff,
            full: true,
            self_interaction: false,
            store_vectors: true,
            store_distances: true,
            ..Default::default()
        },
    )?;
    let mut vecs: Vec<Vec<Vec3>> = vec![Vec::new(); n];
    for p in 0..nl.size() {
        let r = nl.distances[p];
        if r > 1e-12 {
            vecs[nl.i[p] as usize].push(Vec3::new(
                nl.vectors[3 * p],
                nl.vectors[3 * p + 1],
                nl.vectors[3 * p + 2],
            ));
        }
    }
    let out: Vec<CnaStructure> = (0..n)
        .map(|i| classify_from_vectors(&vecs[i], cutoff))
        .collect();
    Ok(summarize(out))
}

/// Adaptive Common Neighbor Analysis (a-CNA, Stukowski 2012): automatically
/// determines the optimal local cutoff per atom to classify FCC, HCP, BCC, and
/// icosahedral environments without requiring a manual cutoff parameter.
pub fn adaptive_cna(atoms: &Atoms, search_cutoff: Option<f64>) -> Result<CnaResult> {
    let n = atoms.size();
    if n == 0 {
        return Ok(summarize(Vec::new()));
    }
    let r_search = search_cutoff.unwrap_or_else(|| {
        if atoms.cell().is_invertible() {
            let rho = (n as f64) / atoms.volume().max(1.0);
            let r_ws = (3.0 / (4.0 * std::f64::consts::PI * rho)).cbrt();
            (3.4 * r_ws).clamp(4.0, 8.5)
        } else {
            6.0
        }
    });

    let nl = build_neighbor_list(
        atoms,
        &NeighborListOptions {
            cutoff: r_search,
            full: true,
            self_interaction: false,
            store_vectors: true,
            store_distances: true,
            ..Default::default()
        },
    )?;
    let mut neigh: Vec<Vec<(f64, Vec3)>> = vec![Vec::new(); n];
    for p in 0..nl.size() {
        let r = nl.distances[p];
        if r > 1e-12 {
            neigh[nl.i[p] as usize].push((
                r,
                Vec3::new(
                    nl.vectors[3 * p],
                    nl.vectors[3 * p + 1],
                    nl.vectors[3 * p + 2],
                ),
            ));
        }
    }
    for row in &mut neigh {
        row.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    let mut out = vec![CnaStructure::Other; n];
    for i in 0..n {
        if neigh[i].len() < 12 {
            continue;
        }
        // Test 12-neighbor close-packed (FCC/HCP/ICO) local cutoff
        let sum12: f64 = neigh[i][..12].iter().map(|x| x.0).sum();
        let rc_fcc = (1.0 + 2.0_f64.sqrt()) / 2.0 * (sum12 / 12.0);
        let local_12: Vec<Vec3> = neigh[i]
            .iter()
            .take_while(|x| x.0 <= rc_fcc)
            .map(|x| x.1)
            .collect();
        if local_12.len() == 12 {
            let cls = classify_from_vectors(&local_12, rc_fcc);
            if cls != CnaStructure::Other {
                out[i] = cls;
                continue;
            }
        }

        // Test 14-neighbor BCC local cutoff
        if neigh[i].len() >= 14 {
            let sum8: f64 = neigh[i][..8].iter().map(|x| x.0).sum();
            let sum6: f64 = neigh[i][8..14].iter().map(|x| x.0).sum();
            let rc_bcc = 1.207 * (sum8 / (8.0 * 3.0_f64.sqrt() / 2.0) + sum6 / 6.0) * 0.5;
            let local_14: Vec<Vec3> = neigh[i]
                .iter()
                .take_while(|x| x.0 <= rc_bcc)
                .map(|x| x.1)
                .collect();
            if local_14.len() == 14 {
                out[i] = classify_from_vectors(&local_14, rc_bcc);
            }
        }
    }
    Ok(summarize(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::bulk::{bcc, fcc, hcp};

    #[test]
    fn adaptive_cna_identifies_ideal_fcc_bcc_and_hcp() {
        let cu = fcc("Cu", 3.61, true).unwrap().repeat(2, 2, 2).unwrap();
        let r_fcc = adaptive_cna(&cu, None).unwrap();
        assert_eq!(r_fcc.counts["FCC"], cu.size());

        let fe = bcc("Fe", 2.86, true).unwrap().repeat(2, 2, 2).unwrap();
        let r_bcc = adaptive_cna(&fe, None).unwrap();
        assert_eq!(r_bcc.counts["BCC"], fe.size());

        let mg = hcp("Mg", 3.21, 5.21).unwrap().repeat(2, 2, 2).unwrap();
        let r_hcp = adaptive_cna(&mg, None).unwrap();
        assert_eq!(r_hcp.counts["HCP"], mg.size());
    }
}
