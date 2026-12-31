//! Phonon total density of states (DOS) and atom-projected DOS (PDOS).

use std::f64::consts::{PI, SQRT_2};

use rayon::prelude::*;

use crate::error::{FastAtomsError, Result};
use crate::phonon::phonons::PhononMesh;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhononSmearing {
    #[default]
    Gaussian,
    Lorentzian,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhononDosOptions {
    pub freq_min: Option<f64>,
    pub freq_max: Option<f64>,
    pub npts: usize,
    pub sigma: f64,
    pub smearing: PhononSmearing,
}

impl Default for PhononDosOptions {
    fn default() -> Self {
        Self {
            freq_min: None,
            freq_max: None,
            npts: 201,
            sigma: 0.1,
            smearing: PhononSmearing::Gaussian,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhononDos {
    pub frequencies: Vec<f64>,
    pub total_dos: Vec<f64>,
    pub pdos: Option<Vec<Vec<f64>>>,
}

impl PhononDos {
    /// Trapezoidal integral `∫ total_dos(ω) dω` (should approach `3 * N_atoms`).
    pub fn integral(&self) -> f64 {
        if self.frequencies.len() < 2 {
            return 0.0;
        }
        let mut sum = 0.0;
        for i in 1..self.frequencies.len() {
            let df = self.frequencies[i] - self.frequencies[i - 1];
            sum += 0.5 * (self.total_dos[i - 1] + self.total_dos[i]) * df;
        }
        sum
    }
}

#[inline]
fn kernel(delta: f64, sigma: f64, smearing: PhononSmearing) -> f64 {
    match smearing {
        PhononSmearing::Gaussian => {
            let inv = 1.0 / (sigma * SQRT_2 * PI.sqrt());
            let x = delta / sigma;
            inv * (-0.5 * x * x).exp()
        }
        PhononSmearing::Lorentzian => {
            let g2 = sigma * sigma;
            (sigma / PI) / (delta * delta + g2)
        }
    }
}

/// Compute total phonon DOS (and atom-projected PDOS when eigenvectors are
/// present on `mesh`) in parallel over frequency grid points.
pub fn compute_dos(mesh: &PhononMesh, options: &PhononDosOptions) -> Result<PhononDos> {
    if mesh.qpoints.is_empty() {
        return Err(FastAtomsError::phonon("dos: mesh contains no q-points"));
    }
    if options.npts < 2 {
        return Err(FastAtomsError::phonon("dos: npts must be at least 2"));
    }
    if !(options.sigma > 0.0) || !options.sigma.is_finite() {
        return Err(FastAtomsError::phonon(
            "dos: smearing width sigma must be positive and finite",
        ));
    }

    let mut fmin_data = f64::INFINITY;
    let mut fmax_data = f64::NEG_INFINITY;
    for freqs in &mesh.frequencies {
        for &w in freqs {
            fmin_data = fmin_data.min(w);
            fmax_data = fmax_data.max(w);
        }
    }
    let margin = 4.0 * options.sigma;
    let fmin = options.freq_min.unwrap_or(fmin_data - margin);
    let fmax = options.freq_max.unwrap_or(fmax_data + margin);
    if !(fmax > fmin) {
        return Err(FastAtomsError::phonon(
            "dos: freq_max must be strictly greater than freq_min",
        ));
    }

    let step = (fmax - fmin) / ((options.npts - 1) as f64);
    let frequencies: Vec<f64> = (0..options.npts)
        .map(|i| fmin + (i as f64) * step)
        .collect();

    let total_weight: f64 = mesh.weights.iter().map(|&w| w as f64).sum();
    if !(total_weight > 0.0) {
        return Err(FastAtomsError::phonon(
            "dos: total mesh weight must be positive",
        ));
    }
    let inv_w = 1.0 / total_weight;
    let natoms = mesh.unit_cell_size;
    let has_pdos = mesh
        .eigenvectors
        .as_ref()
        .map(|v| v.len() == mesh.qpoints.len() && natoms > 0)
        .unwrap_or(false);

    let per_freq: Vec<(f64, Vec<f64>)> = frequencies
        .par_iter()
        .map(|&omega| {
            let mut total = 0.0;
            let mut atom_contrib = if has_pdos {
                vec![0.0; natoms]
            } else {
                Vec::new()
            };
            for (qi, freqs) in mesh.frequencies.iter().enumerate() {
                let wq = mesh.weights[qi] as f64 * inv_w;
                for (band, &w) in freqs.iter().enumerate() {
                    let k = kernel(omega - w, options.sigma, options.smearing) * wq;
                    total += k;
                    if has_pdos {
                        let eig = &mesh.eigenvectors.as_ref().unwrap()[qi];
                        let stride = eig.size();
                        let data = eig.data();
                        for a in 0..natoms {
                            let mut norm2 = 0.0;
                            for alpha in 0..3 {
                                let c = data[(3 * a + alpha) * stride + band];
                                norm2 += c.norm_sqr();
                            }
                            atom_contrib[a] += k * norm2;
                        }
                    }
                }
            }
            (total, atom_contrib)
        })
        .collect();

    let mut total_dos = Vec::with_capacity(options.npts);
    let mut pdos = if has_pdos {
        Some(vec![Vec::with_capacity(options.npts); natoms])
    } else {
        None
    };
    for (t, contrib) in per_freq {
        total_dos.push(t);
        if let Some(ref mut p) = pdos {
            for a in 0..natoms {
                p[a].push(contrib[a]);
            }
        }
    }

    Ok(PhononDos {
        frequencies,
        total_dos,
        pdos,
    })
}

/// Evaluate linear-tetrahedron density of states contribution at energy `e`
/// for a single tetrahedron with sorted corner frequencies `v[0] <= v[1] <= v[2] <= v[3]`.
#[inline]
fn tetrahedron_dos(v: [f64; 4], e: f64) -> f64 {
    if e <= v[0] || e >= v[3] {
        return 0.0;
    }
    let e0 = e - v[0];
    let e1 = e - v[1];
    let e3 = v[3] - e;
    let d10 = v[1] - v[0];
    let d20 = v[2] - v[0];
    let d30 = v[3] - v[0];
    let d21 = v[2] - v[1];
    let d31 = v[3] - v[1];
    let d32 = v[3] - v[2];

    if e < v[1] {
        let denom = d10 * d20 * d30;
        if denom > 0.0 {
            3.0 * e0 * e0 / denom
        } else {
            0.0
        }
    } else if e < v[2] {
        let denom20 = d20 * d30;
        let denom21_31 = d21 * d31;
        if denom20 > 0.0 && denom21_31 > 0.0 {
            let num = 3.0 * d10 + 6.0 * e1 - 3.0 * (d20 + d31) * e1 * e1 / denom21_31;
            (num / denom20).max(0.0)
        } else {
            0.0
        }
    } else {
        let denom = d30 * d31 * d32;
        if denom > 0.0 {
            3.0 * e3 * e3 / denom
        } else {
            0.0
        }
    }
}

/// Compute total phonon DOS using the linear tetrahedron method on a full
/// uniform `n1 × n2 × n3` [`PhononMesh`] (6 tetrahedra per microcell).
pub fn compute_dos_tetrahedron(
    mesh: &PhononMesh,
    freq_min: Option<f64>,
    freq_max: Option<f64>,
    npts: usize,
) -> Result<PhononDos> {
    let [n1, n2, n3] = mesh.mesh;
    if n1 == 0 || n2 == 0 || n3 == 0 {
        return Err(FastAtomsError::phonon("dos_tetrahedron: invalid mesh dimensions"));
    }
    if mesh.frequencies.len() != n1 * n2 * n3 {
        return Err(FastAtomsError::phonon(
            "dos_tetrahedron: requires a full (non-reduced) n1*n2*n3 mesh",
        ));
    }
    if npts < 2 {
        return Err(FastAtomsError::phonon("dos_tetrahedron: npts must be at least 2"));
    }

    let mut fmin_data = f64::INFINITY;
    let mut fmax_data = f64::NEG_INFINITY;
    for row in &mesh.frequencies {
        for &w in row {
            fmin_data = fmin_data.min(w);
            fmax_data = fmax_data.max(w);
        }
    }
    let fmin = freq_min.unwrap_or(fmin_data);
    let fmax = freq_max.unwrap_or(fmax_data);
    if !(fmax > fmin) {
        return Err(FastAtomsError::phonon(
            "dos_tetrahedron: freq_max must exceed freq_min",
        ));
    }

    let step = (fmax - fmin) / ((npts - 1) as f64);
    let frequencies: Vec<f64> = (0..npts).map(|i| fmin + i as f64 * step).collect();
    let nbands = mesh.frequencies[0].len();
    let idx = |i: usize, j: usize, k: usize| ((i % n1) * n2 + (j % n2)) * n3 + (k % n3);

    // 6-tetrahedra decomposition of each unit cube along main diagonal (0 -> 7).
    const TETS: [[usize; 4]; 6] = [
        [0, 1, 3, 7],
        [0, 1, 5, 7],
        [0, 2, 3, 7],
        [0, 2, 6, 7],
        [0, 4, 5, 7],
        [0, 4, 6, 7],
    ];
    let weight = 1.0 / ((6 * n1 * n2 * n3) as f64);
    let ncells = n1 * n2 * n3;

    // Inverted loop: sort each tetrahedron ONCE and scatter only into frequency
    // bins inside (v[0], v[3]) via binary search (10-50x faster than scanning all
    // tetrahedra for every frequency point).
    let mut total_dos = (0..ncells)
        .into_par_iter()
        .fold(
            || vec![0.0_f64; npts],
            |mut local, cell_idx| {
                let i = cell_idx / (n2 * n3);
                let rem = cell_idx % (n2 * n3);
                let j = rem / n3;
                let k = rem % n3;
                let corners = [
                    idx(i, j, k),
                    idx(i + 1, j, k),
                    idx(i, j + 1, k),
                    idx(i + 1, j + 1, k),
                    idx(i, j, k + 1),
                    idx(i + 1, j, k + 1),
                    idx(i, j + 1, k + 1),
                    idx(i + 1, j + 1, k + 1),
                ];
                for band in 0..nbands {
                    for tet in &TETS {
                        let mut v = [
                            mesh.frequencies[corners[tet[0]]][band],
                            mesh.frequencies[corners[tet[1]]][band],
                            mesh.frequencies[corners[tet[2]]][band],
                            mesh.frequencies[corners[tet[3]]][band],
                        ];
                        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                        if v[3] <= fmin || v[0] >= fmax || v[3] <= v[0] {
                            continue;
                        }
                        let lo = frequencies.partition_point(|&e| e <= v[0]);
                        let hi = frequencies.partition_point(|&e| e < v[3]);
                        for fi in lo..hi {
                            local[fi] += tetrahedron_dos(v, frequencies[fi]);
                        }
                    }
                }
                local
            },
        )
        .reduce(
            || vec![0.0_f64; npts],
            |mut a, b| {
                for (dst, src) in a.iter_mut().zip(b.iter()) {
                    *dst += *src;
                }
                a
            },
        );
    for val in &mut total_dos {
        *val *= weight;
    }

    Ok(PhononDos {
        frequencies,
        total_dos,
        pdos: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phonon::eigen::ComplexMatrix;
    use approx::assert_abs_diff_eq;
    use num_complex::Complex64;

    #[test]
    fn dos_and_pdos_satisfy_sum_rules() {
        // Synthetic 1-atom crystal with 3 modes at 2.0, 4.0, 6.0 THz.
        let mut eig = ComplexMatrix::new(3);
        for i in 0..3 {
            eig.data_mut()[i * 3 + i] = Complex64::new(1.0, 0.0);
        }
        let mesh = PhononMesh {
            mesh: [1, 1, 1],
            unit_cell_size: 1,
            qpoints: vec![crate::core::vec3::Vec3::default()],
            weights: vec![1],
            frequencies: vec![vec![2.0, 4.0, 6.0]],
            eigenvectors: Some(vec![eig]),
        };
        let opts = PhononDosOptions {
            freq_min: Some(0.0),
            freq_max: Some(8.0),
            npts: 801,
            sigma: 0.15,
            smearing: PhononSmearing::Gaussian,
        };
        let dos = compute_dos(&mesh, &opts).unwrap();
        assert_abs_diff_eq!(dos.integral(), 3.0, epsilon = 1e-3);
        let pdos = dos.pdos.as_ref().unwrap();
        assert_eq!(pdos.len(), 1);
        for (t, p) in dos.total_dos.iter().zip(pdos[0].iter()) {
            assert_abs_diff_eq!(*t, *p, epsilon = 1e-12);
        }
    }
}
