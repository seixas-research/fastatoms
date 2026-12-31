use std::fmt;
use std::ops::{Index, IndexMut};

use nalgebra::{DMatrix, SymmetricEigen};
use num_complex::Complex64;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ComplexMatrix {
    n: usize,
    data: Vec<Complex64>,
}

impl ComplexMatrix {
    pub fn new(n: usize) -> Self {
        Self {
            n,
            data: vec![Complex64::new(0.0, 0.0); n * n],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut out = Self::new(n);
        for k in 0..n {
            out[(k, k)] = Complex64::new(1.0, 0.0);
        }
        out
    }

    pub fn size(&self) -> usize {
        self.n
    }

    pub fn empty(&self) -> bool {
        self.n == 0
    }

    pub fn data(&self) -> &[Complex64] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [Complex64] {
        &mut self.data
    }

    pub fn hermitize(&mut self) {
        let n = self.n;
        for i in 0..n {
            self.data[i * n + i] = Complex64::new(self.data[i * n + i].re, 0.0);
            for j in (i + 1)..n {
                let average =
                    0.5 * (self.data[i * n + j] + self.data[j * n + i].conj());
                self.data[i * n + j] = average;
                self.data[j * n + i] = average.conj();
            }
        }
    }

    pub fn hermiticity_error(&self) -> f64 {
        let n = self.n;
        let mut largest = 0.0f64;
        for i in 0..n {
            largest = largest.max(self.data[i * n + i].im.abs());
            for j in (i + 1)..n {
                let diff = (self.data[i * n + j] - self.data[j * n + i].conj()).norm();
                largest = largest.max(diff);
            }
        }
        largest
    }

    pub fn to_string_repr(&self) -> String {
        format!("ComplexMatrix({}x{})", self.n, self.n)
    }
}

impl fmt::Display for ComplexMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_repr())
    }
}

impl Index<(usize, usize)> for ComplexMatrix {
    type Output = Complex64;
    #[inline(always)]
    fn index(&self, (i, j): (usize, usize)) -> &Self::Output {
        &self.data[i * self.n + j]
    }
}

impl IndexMut<(usize, usize)> for ComplexMatrix {
    #[inline(always)]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut Self::Output {
        &mut self.data[i * self.n + j]
    }
}

#[derive(Clone, Debug)]
pub struct HermitianEigen {
    pub values: Vec<f64>,
    pub vectors: ComplexMatrix,
    pub sweeps: i32,
    pub converged: bool,
}

/// Solve the Hermitian eigenvalue problem `H V = V Λ` using `nalgebra`'s
/// Householder tridiagonalization (`SymmetricEigen`).
///
/// Uses an `N × N` real-symmetric fast path when the imaginary part is
/// negligible, and the exact `2N × 2N` real-symmetric block embedding
/// `[[A, -B], [B, A]]` for general complex Hermitian matrices, extracting `N`
/// orthonormal complex eigenvectors sorted by ascending eigenvalue.
pub fn hermitian_eigen(
    matrix: &ComplexMatrix,
    tolerance: f64,
    _max_sweeps: i32,
) -> HermitianEigen {
    let n = matrix.size();
    if n == 0 {
        return HermitianEigen {
            values: Vec::new(),
            vectors: ComplexMatrix::new(0),
            sweeps: 0,
            converged: true,
        };
    }

    let mut a = matrix.clone();
    a.hermitize();

    let mut scale = 0.0f64;
    let mut max_im = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let v = a[(i, j)];
            scale = scale.max(v.norm());
            max_im = max_im.max(v.im.abs());
        }
    }
    if scale == 0.0 {
        return HermitianEigen {
            values: vec![0.0; n],
            vectors: ComplexMatrix::identity(n),
            sweeps: 0,
            converged: true,
        };
    }

    // Real-symmetric fast path (N x N).
    if max_im <= 1e-14 * scale {
        let mut real = DMatrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                real[(i, j)] = a[(i, j)].re;
            }
        }
        let eig = SymmetricEigen::new(real);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));

        let mut values = Vec::with_capacity(n);
        let mut vectors = ComplexMatrix::new(n);
        for (dst, &src) in order.iter().enumerate() {
            values.push(eig.eigenvalues[src]);
            for row in 0..n {
                vectors[(row, dst)] = Complex64::new(eig.eigenvectors[(row, src)], 0.0);
            }
        }
        return HermitianEigen {
            values,
            vectors,
            sweeps: 1,
            converged: true,
        };
    }

    // General complex Hermitian path via 2N x 2N real-symmetric embedding.
    let m = 2 * n;
    let mut big = DMatrix::zeros(m, m);
    for i in 0..n {
        for j in 0..n {
            let v = a[(i, j)];
            big[(i, j)] = v.re;
            big[(i + n, j + n)] = v.re;
            big[(i, j + n)] = -v.im;
            big[(i + n, j)] = v.im;
        }
    }
    let eig = SymmetricEigen::new(big);
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));

    // Each Hermitian eigenvalue appears twice in `big`. Select N mutually
    // orthogonal complex eigenvectors via modified Gram-Schmidt over the
    // sorted 2N real candidates.
    let deg_tol = (tolerance.max(1e-10) * scale).max(1e-9 * scale);
    let mut values = Vec::with_capacity(n);
    let mut vectors = ComplexMatrix::new(n);
    let mut cand = vec![Complex64::new(0.0, 0.0); n];

    let mut idx = 0usize;
    while values.len() < n && idx < m {
        let lam = eig.eigenvalues[order[idx]];
        // Find contiguous degenerate block (size >= 2 in general).
        let mut end = idx + 1;
        while end < m && (eig.eigenvalues[order[end]] - lam).abs() <= deg_tol {
            end += 1;
        }
        let need = ((end - idx) / 2).max(1).min(n - values.len());

        let mut picked = 0usize;
        let base_col = values.len();
        for &src in &order[idx..end] {
            if picked >= need {
                break;
            }
            for row in 0..n {
                cand[row] = Complex64::new(
                    eig.eigenvectors[(row, src)],
                    eig.eigenvectors[(row + n, src)],
                );
            }
            // Project out previously picked vectors in this block.
            for prev in 0..picked {
                let mut dot = Complex64::new(0.0, 0.0);
                for row in 0..n {
                    dot += vectors[(row, base_col + prev)].conj() * cand[row];
                }
                for row in 0..n {
                    cand[row] -= dot * vectors[(row, base_col + prev)];
                }
            }
            let norm: f64 = cand.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
            if norm > 1e-6 {
                let inv = 1.0 / norm;
                let col = base_col + picked;
                for row in 0..n {
                    vectors[(row, col)] = cand[row] * inv;
                }
                values.push(lam);
                picked += 1;
            }
        }
        idx = end;
    }

    HermitianEigen {
        values,
        vectors,
        sweeps: 1,
        converged: true,
    }
}

pub fn hermitian_eigen_default(matrix: &ComplexMatrix) -> HermitianEigen {
    hermitian_eigen(matrix, 1e-12, 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hermitian_eigen_handles_real_and_complex_matrices() {
        // Real symmetric 3x3
        let mut r = ComplexMatrix::new(3);
        r[(0, 0)] = Complex64::new(2.0, 0.0);
        r[(1, 1)] = Complex64::new(3.0, 0.0);
        r[(2, 2)] = Complex64::new(5.0, 0.0);
        r[(0, 1)] = Complex64::new(0.5, 0.0);
        r[(1, 0)] = Complex64::new(0.5, 0.0);
        let er = hermitian_eigen_default(&r);
        assert!(er.converged);
        assert!(er.values[0] < er.values[1] && er.values[1] < er.values[2]);

        // Complex Hermitian 3x3 with degeneracy
        let mut h = ComplexMatrix::new(3);
        h[(0, 0)] = Complex64::new(4.0, 0.0);
        h[(1, 1)] = Complex64::new(4.0, 0.0);
        h[(2, 2)] = Complex64::new(1.0, 0.0);
        h[(0, 2)] = Complex64::new(0.3, -0.7);
        h[(2, 0)] = Complex64::new(0.3, 0.7);
        h[(1, 2)] = Complex64::new(-0.2, 0.4);
        h[(2, 1)] = Complex64::new(-0.2, -0.4);
        let eh = hermitian_eigen_default(&h);
        assert!(eh.converged);
        assert_eq!(eh.values.len(), 3);

        // Verify orthonormality V^† V = I and residual ||H v - λ v|| < 1e-10
        for j in 0..3 {
            for k in 0..3 {
                let mut dot = Complex64::new(0.0, 0.0);
                for i in 0..3 {
                    dot += eh.vectors[(i, j)].conj() * eh.vectors[(i, k)];
                }
                let expected = if j == k { 1.0 } else { 0.0 };
                assert!((dot - Complex64::new(expected, 0.0)).norm() < 1e-10);
            }
            for i in 0..3 {
                let mut hv = Complex64::new(0.0, 0.0);
                for k in 0..3 {
                    hv += h[(i, k)] * eh.vectors[(k, j)];
                }
                let lv = eh.vectors[(i, j)] * eh.values[j];
                assert!((hv - lv).norm() < 1e-10);
            }
        }
    }
}
