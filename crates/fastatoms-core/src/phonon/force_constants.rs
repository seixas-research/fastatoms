use std::fmt;

use crate::core::vec3::Mat3;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForceConstants {
    rows: usize,
    columns: usize,
    blocks: Vec<Mat3>,
}

impl ForceConstants {
    pub fn new(rows: usize, columns: usize) -> Self {
        Self {
            rows,
            columns,
            blocks: vec![Mat3::default(); rows * columns],
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn block(&self, i: usize, j: usize) -> &Mat3 {
        &self.blocks[i * self.columns + j]
    }

    pub fn block_mut(&mut self, i: usize, j: usize) -> &mut Mat3 {
        &mut self.blocks[i * self.columns + j]
    }

    pub fn blocks(&self) -> &[Mat3] {
        &self.blocks
    }

    pub fn get(&self, i: usize, a: usize, j: usize, b: usize) -> f64 {
        self.block(i, j)[(a, b)]
    }

    pub fn set(&mut self, i: usize, a: usize, j: usize, b: usize, value: f64) {
        self.block_mut(i, j)[(a, b)] = value;
    }

    pub fn apply_acoustic_sum_rule(&mut self) {
        for i in 0..self.rows {
            let mut sum = Mat3::default();
            for j in 0..self.columns {
                let blk = self.block(i, j);
                for k in 0..9 {
                    sum.m[k] += blk.m[k];
                }
            }
            let diag = self.block_mut(i, i);
            for k in 0..9 {
                diag.m[k] -= sum.m[k];
            }
        }
    }

    /// Symmetrize `Φ_ij = Φ_ji^T` (when square) and measure the maximum
    /// transpose-symmetry violation.
    pub fn symmetry_violation(&self) -> f64 {
        if self.rows != self.columns {
            return 0.0;
        }
        let mut worst = 0.0f64;
        for i in 0..self.rows {
            for j in i..self.columns {
                let a = self.block(i, j);
                let b = self.block(j, i);
                for r in 0..3 {
                    for c in 0..3 {
                        worst = worst.max((a[(r, c)] - b[(c, r)]).abs());
                    }
                }
            }
        }
        worst
    }

    /// Symmetrize `Φ_ij <- 0.5 * (Φ_ij + Φ_ji^T)` (for square FC2 tensors).
    pub fn symmetrize(&mut self) {
        if self.rows != self.columns {
            return;
        }
        for i in 0..self.rows {
            for j in i..self.columns {
                let a = *self.block(i, j);
                let b = *self.block(j, i);
                let mut sym = Mat3::default();
                for r in 0..3 {
                    for c in 0..3 {
                        sym[(r, c)] = 0.5 * (a[(r, c)] + b[(c, r)]);
                    }
                }
                *self.block_mut(i, j) = sym;
                *self.block_mut(j, i) = sym.transposed();
            }
        }
    }

    /// Enforce both translational ASR and transpose symmetry
    /// (`Φ_ij = Φ_ji^T` when square) using closed-form symmetric
    /// double-centering (`M'_ij = M_ij - r_i - r_j^T + g`), which satisfies
    /// both constraints simultaneously to machine precision.
    pub fn apply_symmetrized_acoustic_sum_rule(
        &mut self,
        max_iters: usize,
        tolerance: f64,
    ) -> usize {
        if self.rows != self.columns {
            self.apply_acoustic_sum_rule();
            return 1;
        }
        let n = self.rows;
        if n == 0 {
            return 0;
        }
        let inv_n = 1.0 / (n as f64);
        let mut iter = 0;
        while iter < max_iters {
            iter += 1;
            self.symmetrize();
            let mut row_mean = vec![Mat3::default(); n];
            let mut grand_mean = Mat3::default();
            for i in 0..n {
                for j in 0..n {
                    let blk = self.block(i, j);
                    for k in 0..9 {
                        row_mean[i].m[k] += blk.m[k];
                    }
                }
                for k in 0..9 {
                    row_mean[i].m[k] *= inv_n;
                    grand_mean.m[k] += row_mean[i].m[k];
                }
            }
            for k in 0..9 {
                grand_mean.m[k] *= inv_n;
            }
            for i in 0..n {
                for j in 0..n {
                    let rt = row_mean[j].transposed();
                    let blk = self.block_mut(i, j);
                    for k in 0..9 {
                        blk.m[k] = blk.m[k] - row_mean[i].m[k] - rt.m[k] + grand_mean.m[k];
                    }
                }
            }
            if self.acoustic_sum_violation() <= tolerance
                && self.symmetry_violation() <= tolerance
            {
                break;
            }
        }
        iter
    }

    /// Measure the maximum Born–Huang rotational invariance violation
    /// `max_{i,α,β,γ} |Σ_j (Φ_{iα,jβ} r_{jγ} - Φ_{iα,jγ} r_{jβ})|`.
    pub fn rotational_sum_violation(&self, positions: &[f64]) -> f64 {
        let mut worst = 0.0f64;
        if positions.len() < 3 * self.columns {
            return 0.0;
        }
        for i in 0..self.rows {
            for alpha in 0..3 {
                for beta in 0..3 {
                    for gamma in 0..3 {
                        let mut sum = 0.0;
                        for j in 0..self.columns {
                            let blk = self.block(i, j);
                            sum += blk[(alpha, beta)] * positions[3 * j + gamma]
                                - blk[(alpha, gamma)] * positions[3 * j + beta];
                        }
                        worst = worst.max(sum.abs());
                    }
                }
            }
        }
        worst
    }

    pub fn acoustic_sum_violation(&self) -> f64 {
        let mut largest = 0.0f64;
        for i in 0..self.rows {
            let mut sum = Mat3::default();
            for j in 0..self.columns {
                let blk = self.block(i, j);
                for k in 0..9 {
                    sum.m[k] += blk.m[k];
                }
            }
            for value in sum.m {
                largest = largest.max(value.abs());
            }
        }
        largest
    }

    pub fn to_array(&self) -> Vec<f64> {
        let mut out = vec![0.0; 9 * self.rows * self.columns];
        let stride = 3 * self.columns;
        for i in 0..self.rows {
            for j in 0..self.columns {
                let value = self.block(i, j);
                for a in 0..3 {
                    for b in 0..3 {
                        out[(3 * i + a) * stride + 3 * j + b] = value[(a, b)];
                    }
                }
            }
        }
        out
    }

    pub fn to_string_repr(&self) -> String {
        format!("ForceConstants({}x{})", 3 * self.rows, 3 * self.columns)
    }
}

impl fmt::Display for ForceConstants {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_repr())
    }
}
