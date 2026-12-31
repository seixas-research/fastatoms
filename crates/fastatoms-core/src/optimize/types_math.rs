use crate::error::{FastAtomsError, Result};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Evaluation {
    pub energy: f64,
    pub gradient: Vec<f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OptimizationStep {
    pub step: i32,
    pub evaluations: i32,
    pub energy: f64,
    pub fmax: f64,
    pub atomic_fmax: f64,
    pub energy_change: f64,
    pub max_displacement: f64,
    pub step_length: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    Converged,
    MaxSteps,
    LineSearchFailed,
    NoProgress,
    Interrupted,
}

pub fn stop_reason_name(reason: StopReason) -> &'static str {
    match reason {
        StopReason::Converged => "converged",
        StopReason::MaxSteps => "max_steps",
        StopReason::LineSearchFailed => "line_search_failed",
        StopReason::NoProgress => "no_progress",
        StopReason::Interrupted => "interrupted",
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OptimizationResult {
    pub converged: bool,
    pub reason: StopReason,
    pub steps: i32,
    pub evaluations: i32,
    pub energy: f64,
    pub fmax: f64,
    pub message: String,
    pub history: Vec<OptimizationStep>,
}

impl Default for OptimizationResult {
    fn default() -> Self {
        Self {
            converged: false,
            reason: StopReason::MaxSteps,
            steps: 0,
            evaluations: 0,
            energy: 0.0,
            fmax: 0.0,
            message: String::new(),
            history: Vec::new(),
        }
    }
}

impl OptimizationResult {
    pub fn to_string(&self) -> String {
        format!(
            "OptimizationResult({}, reason={}, steps={}, evaluations={}, energy={:.6}, fmax={:.6})",
            if self.converged {
                "converged"
            } else {
                "not converged"
            },
            stop_reason_name(self.reason),
            self.steps,
            self.evaluations,
            self.energy,
            self.fmax
        )
    }
}

pub type StepCallback = Box<dyn FnMut(&OptimizationStep) -> bool + Send + Sync>;

pub mod vector_math {
    use super::*;

    pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
        if a.len() != b.len() {
            return Err(FastAtomsError::invalid_argument(
                "dot: vectors have different lengths",
            ));
        }
        Ok(a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum())
    }

    pub fn norm(a: &[f64]) -> Result<f64> {
        Ok(dot(a, a)?.sqrt())
    }

    pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) -> Result<()> {
        if x.len() != y.len() {
            return Err(FastAtomsError::invalid_argument(
                "axpy: vectors have different lengths",
            ));
        }
        for (dst, &src) in y.iter_mut().zip(x.iter()) {
            *dst += alpha * src;
        }
        Ok(())
    }

    pub fn scale(alpha: f64, x: &mut [f64]) {
        for v in x {
            *v *= alpha;
        }
    }

    pub fn scaled(alpha: f64, mut x: Vec<f64>) -> Vec<f64> {
        scale(alpha, &mut x);
        x
    }

    pub fn subtract(a: &[f64], b: &[f64]) -> Result<Vec<f64>> {
        if a.len() != b.len() {
            return Err(FastAtomsError::invalid_argument(
                "subtract: vectors have different lengths",
            ));
        }
        Ok(a.iter().zip(b.iter()).map(|(&x, &y)| x - y).collect())
    }

    pub fn max_row_norm(v: &[f64]) -> Result<f64> {
        if v.len() % 3 != 0 {
            return Err(FastAtomsError::invalid_argument(
                "max_row_norm: length must be a multiple of three",
            ));
        }
        let mut largest = 0.0f64;
        for chunk in v.chunks_exact(3) {
            let n = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
            largest = largest.max(n);
        }
        Ok(largest)
    }

    /// Row-norm for 3D chunks plus Euclidean norm of any trailing scalar DOFs,
    /// enabling `Optimizer::minimize()` on arbitrary N-D vectors while matching
    /// `max_row_norm` identically when `v.len() % 3 == 0`.
    pub fn max_general_norm(v: &[f64]) -> f64 {
        let mut largest = 0.0f64;
        let chunks = v.chunks_exact(3);
        let rem = chunks.remainder();
        for chunk in chunks {
            let n = (chunk[0] * chunk[0] + chunk[1] * chunk[1] + chunk[2] * chunk[2]).sqrt();
            largest = largest.max(n);
        }
        if !rem.is_empty() {
            let r = rem.iter().map(|&x| x * x).sum::<f64>().sqrt();
            largest = largest.max(r);
        }
        largest
    }

    pub fn max_row_norm_range(v: &[f64], begin: usize, end: usize) -> f64 {
        let mut largest = 0.0f64;
        for row in begin..end {
            let base = 3 * row;
            if base + 2 >= v.len() {
                break;
            }
            let n =
                (v[base] * v[base] + v[base + 1] * v[base + 1] + v[base + 2] * v[base + 2]).sqrt();
            largest = largest.max(n);
        }
        largest
    }

    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct SymmetricMatrix {
        n: usize,
        data: Vec<f64>,
    }

    impl SymmetricMatrix {
        pub fn new(n: usize, diagonal: f64) -> Self {
            let mut m = Self::default();
            m.reset(n, diagonal);
            m
        }

        pub fn size(&self) -> usize {
            self.n
        }

        pub fn get(&self, i: usize, j: usize) -> f64 {
            self.data[i * self.n + j]
        }

        pub fn set(&mut self, i: usize, j: usize, value: f64) {
            self.data[i * self.n + j] = value;
        }

        pub fn reset(&mut self, n: usize, diagonal: f64) {
            self.n = n;
            self.data.fill(0.0);
            self.data.resize(n * n, 0.0);
            for k in 0..n {
                self.data[k * n + k] = diagonal;
            }
        }

        pub fn apply(&self, v: &[f64]) -> Result<Vec<f64>> {
            if v.len() != self.n {
                return Err(FastAtomsError::invalid_argument(
                    "SymmetricMatrix::apply: wrong vector length",
                ));
            }
            let mut out = vec![0.0; self.n];
            for (i, dst) in out.iter_mut().enumerate() {
                let row = &self.data[i * self.n..(i + 1) * self.n];
                *dst = row.iter().zip(v.iter()).map(|(&r, &x)| r * x).sum();
            }
            Ok(out)
        }

        pub fn add_symmetric_updates(&mut self, c1: f64, a: &[f64], b: &[f64], c2: f64) {
            for i in 0..self.n {
                let row = &mut self.data[i * self.n..(i + 1) * self.n];
                let ai = a[i];
                let bi = b[i];
                for j in 0..self.n {
                    row[j] += c1 * (ai * b[j] + bi * a[j]) + c2 * ai * a[j];
                }
            }
        }
    }
}
