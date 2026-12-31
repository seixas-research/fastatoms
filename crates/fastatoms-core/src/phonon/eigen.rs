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

    // Native N x N complex Householder tridiagonalization (no 2N x 2N embedding):
    // 1. Reduce Hermitian A to complex Hermitian tridiagonal: Q^H A Q = T_c
    // 2. Apply diagonal unitary phase D so T_r = D^H T_c D is real symmetric tridiagonal
    // 3. Solve N x N real symmetric tridiagonal T_r via nalgebra::SymmetricEigen
    // 4. Back-transform complex eigenvectors V = Q * D * V_real
    let mut h = a;
    let mut q = ComplexMatrix::identity(n);
    let mut u = vec![Complex64::new(0.0, 0.0); n];
    let mut p = vec![Complex64::new(0.0, 0.0); n];

    for k in 0..n.saturating_sub(2) {
        let mut norm2 = 0.0;
        for i in (k + 1)..n {
            norm2 += h[(i, k)].norm_sqr();
        }
        let sigma = norm2.sqrt();
        if sigma <= 1e-30 * scale {
            continue;
        }
        let x0 = h[(k + 1, k)];
        let phase = if x0.norm() > 1e-30 {
            x0 / x0.norm()
        } else {
            Complex64::new(1.0, 0.0)
        };
        let mut v_norm2 = 0.0;
        for i in (k + 1)..n {
            u[i] = h[(i, k)];
        }
        u[k + 1] += phase * sigma;
        for i in (k + 1)..n {
            v_norm2 += u[i].norm_sqr();
        }
        if v_norm2 <= 1e-30 * scale * scale {
            continue;
        }
        let inv_vn = 1.0 / v_norm2.sqrt();
        for i in (k + 1)..n {
            u[i] *= inv_vn;
        }
        // Now P = I - 2 u u^H is unitary Hermitian.
        // Compute p = 2 * H_sub * u
        for i in (k + 1)..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for j in (k + 1)..n {
                acc += h[(i, j)] * u[j];
            }
            p[i] = acc * 2.0;
        }
        // alpha = u^H * p (real for Hermitian H)
        let mut alpha = Complex64::new(0.0, 0.0);
        for i in (k + 1)..n {
            alpha += u[i].conj() * p[i];
        }
        // w = p - alpha * u (stored back in p)
        for i in (k + 1)..n {
            p[i] -= alpha * u[i];
        }
        // Rank-2 Hermitian update: H_sub <- H_sub - u * w^H - w * u^H
        for i in (k + 1)..n {
            for j in (k + 1)..n {
                h[(i, j)] -= u[i] * p[j].conj() + p[i] * u[j].conj();
            }
        }
        // Update column/row k explicitly to exact tridiagonal form
        h[(k + 1, k)] = -phase * sigma;
        h[(k, k + 1)] = h[(k + 1, k)].conj();
        for i in (k + 2)..n {
            h[(i, k)] = Complex64::new(0.0, 0.0);
            h[(k, i)] = Complex64::new(0.0, 0.0);
        }
        // Accumulate Q <- Q * (I - 2 u u^H) = Q - 2 (Q u) u^H
        for row in 0..n {
            let mut qu = Complex64::new(0.0, 0.0);
            for j in (k + 1)..n {
                qu += q[(row, j)] * u[j];
            }
            let two_qu = qu * 2.0;
            for j in (k + 1)..n {
                q[(row, j)] -= two_qu * u[j].conj();
            }
        }
    }

    // Diagonal unitary phase transform D so T_r = D^H * T_c * D is real symmetric tridiagonal
    let mut diag_phase = vec![Complex64::new(1.0, 0.0); n];
    let mut tridiag = DMatrix::zeros(n, n);
    for i in 0..n {
        tridiag[(i, i)] = h[(i, i)].re;
    }
    for k in 0..n.saturating_sub(1) {
        // Transformed subdiagonal (k+1, k) is conj(D[k+1]) * h[(k+1, k)] * D[k].
        // Choose D[k+1] = D[k] * h[(k+1, k)] / |h[(k+1, k)]| so the subdiagonal is +|h[(k+1, k)]|.
        let sub = h[(k + 1, k)];
        let mag = sub.norm();
        if mag > 1e-30 {
            diag_phase[k + 1] = diag_phase[k] * (sub / mag);
        } else {
            diag_phase[k + 1] = diag_phase[k];
        }
        tridiag[(k + 1, k)] = mag;
        tridiag[(k, k + 1)] = mag;
    }

    let eig = SymmetricEigen::new(tridiag);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| eig.eigenvalues[i].total_cmp(&eig.eigenvalues[j]));

    // Absorb D into Q: QD[row, col] = Q[row, col] * diag_phase[col]
    for row in 0..n {
        for col in 0..n {
            q[(row, col)] *= diag_phase[col];
        }
    }

    let mut values = Vec::with_capacity(n);
    let mut vectors = ComplexMatrix::new(n);
    for (dst, &src) in order.iter().enumerate() {
        values.push(eig.eigenvalues[src]);
        for row in 0..n {
            let mut acc = Complex64::new(0.0, 0.0);
            for k in 0..n {
                acc += q[(row, k)] * eig.eigenvectors[(k, src)];
            }
            vectors[(row, dst)] = acc;
        }
    }

    let _ = tolerance;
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
