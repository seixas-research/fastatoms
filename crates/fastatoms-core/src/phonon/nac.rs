//! Non-Analytical Term Correction (NAC) for LO-TO splitting in polar crystals
//! (Wang et al., *J. Phys.: Condens. Matter* 22, 202201, 2010).

use std::f64::consts::PI;

use num_complex::Complex64;

use crate::core::units;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::phonon::eigen::ComplexMatrix;

/// Default Coulomb prefactor `4π e² / (4πε₀)` in `eV·Å`.
pub fn default_nac_factor() -> f64 {
    4.0 * PI * units::coulomb
}

/// Dimensionality mode for the Non-Analytical Term Correction (NAC).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NacMode {
    /// Standard 3D macroscopic dipole–dipole correction (Wang et al., 2010).
    Bulk3D,
    /// 2D Coulomb-truncated NAC for monolayers in the xy-plane
    /// (Sohier et al., *Phys. Rev. B* 96, 075448, 2017).
    Slab2D {
        /// Effective slab thickness / vacuum spacing `c` in `Å`.
        thickness_a: f64,
        /// Optional in-plane 2D polarizability tensor `α_2D` in `Å`.
        /// When `None`, derived from `(ε^∞ - I) * c / (4π)`.
        polarizability_2d: Option<[[f64; 2]; 2]>,
    },
}

impl Default for NacMode {
    fn default() -> Self {
        Self::Bulk3D
    }
}

/// Born effective charges `Z*` and high-frequency dielectric tensor `ε^∞`.
#[derive(Clone, Debug, PartialEq)]
pub struct NacParameters {
    /// One 3×3 Born effective charge tensor per primitive-cell atom.
    pub born: Vec<Mat3>,
    /// High-frequency (electronic) 3×3 dielectric tensor `ε^∞`.
    pub dielectric: Mat3,
    /// Electrostatic prefactor (`4π e² / (4πε₀)` in `eV·Å`).
    pub factor: f64,
    /// Bulk 3D or 2D Coulomb-truncated monolayer mode.
    pub mode: NacMode,
}

impl NacParameters {
    pub fn new(born: Vec<Mat3>, dielectric: Mat3) -> Self {
        Self {
            born,
            dielectric,
            factor: default_nac_factor(),
            mode: NacMode::Bulk3D,
        }
    }

    pub fn with_factor(mut self, factor: f64) -> Self {
        self.factor = factor;
        self
    }

    pub fn with_mode(mut self, mode: NacMode) -> Self {
        self.mode = mode;
        self
    }

    /// Convenience constructor for a 2D monolayer in the `xy`-plane with
    /// effective vacuum thickness `thickness_a` (Å).
    pub fn new_2d(born: Vec<Mat3>, dielectric: Mat3, thickness_a: f64) -> Self {
        Self::new(born, dielectric).with_mode(NacMode::Slab2D {
            thickness_a,
            polarizability_2d: None,
        })
    }

    /// Compute the macroscopic non-analytical dynamical-matrix correction
    /// `D^NA(q)` (mass-weighted, internal units `eV / (Å²·amu)`) for wavevector
    /// `q_cart` (in `rad / Å`).
    ///
    /// For [`NacMode::Bulk3D`], depends only on the direction `q_cart / |q_cart|`.
    /// For [`NacMode::Slab2D`], scales linearly as `O(|q_parallel|)` near `Γ`
    /// with no jump discontinuity.
    ///
    /// Returns a zero matrix when `q_cart` has negligible norm.
    pub fn correction(
        &self,
        masses: &[f64],
        volume: f64,
        q_cart: Vec3,
    ) -> Result<ComplexMatrix> {
        match self.mode {
            NacMode::Bulk3D => self.correction_3d(masses, volume, q_cart),
            NacMode::Slab2D {
                thickness_a,
                polarizability_2d,
            } => self.correction_2d(masses, volume, q_cart, thickness_a, polarizability_2d),
        }
    }

    fn correction_3d(
        &self,
        masses: &[f64],
        volume: f64,
        q_cart: Vec3,
    ) -> Result<ComplexMatrix> {
        let natoms = masses.len();
        if self.born.len() != natoms {
            return Err(FastAtomsError::phonon(format!(
                "nac: expected {} Born charge tensors for {} atoms, got {}",
                natoms,
                natoms,
                self.born.len()
            )));
        }
        if !(volume > 0.0) || !volume.is_finite() {
            return Err(FastAtomsError::phonon(
                "nac: unit-cell volume must be positive and finite",
            ));
        }

        let mut matrix = ComplexMatrix::new(3 * natoms);
        let q_norm = q_cart.norm();
        if q_norm < 1e-12 {
            return Ok(matrix);
        }
        let q_hat = q_cart / q_norm;

        // Denominator: q_hat^T * ε^∞ * q_hat
        let eq = self.dielectric * q_hat;
        let denom = q_hat.dot(eq);
        if !(denom > 0.0) || !denom.is_finite() {
            return Err(FastAtomsError::phonon(
                "nac: dielectric tensor quadratic form q^T ε q must be positive",
            ));
        }

        let prefactor = self.factor / (volume * denom);

        // q_hat^T * Z*_a for each atom a.
        let mut qz = vec![Vec3::default(); natoms];
        for (a, z) in self.born.iter().enumerate() {
            qz[a] = q_hat * (*z);
        }

        for a in 0..natoms {
            for b in 0..natoms {
                let mass_factor = 1.0 / (masses[a] * masses[b]).sqrt();
                let coeff = prefactor * mass_factor;
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let val = coeff * qz[a][alpha] * qz[b][beta];
                        matrix[(3 * a + alpha, 3 * b + beta)] = Complex64::new(val, 0.0);
                    }
                }
            }
        }
        matrix.hermitize();
        Ok(matrix)
    }

    fn correction_2d(
        &self,
        masses: &[f64],
        volume: f64,
        q_cart: Vec3,
        thickness_a: f64,
        polarizability_2d: Option<[[f64; 2]; 2]>,
    ) -> Result<ComplexMatrix> {
        let natoms = masses.len();
        if self.born.len() != natoms {
            return Err(FastAtomsError::phonon(format!(
                "nac: expected {} Born charge tensors for {} atoms, got {}",
                natoms,
                natoms,
                self.born.len()
            )));
        }
        if !(volume > 0.0) || !volume.is_finite() {
            return Err(FastAtomsError::phonon(
                "nac: unit-cell volume must be positive and finite",
            ));
        }
        if !(thickness_a > 0.0) || !thickness_a.is_finite() {
            return Err(FastAtomsError::phonon(
                "nac: 2D slab thickness must be positive and finite",
            ));
        }

        let mut matrix = ComplexMatrix::new(3 * natoms);
        let q_par = (q_cart.x * q_cart.x + q_cart.y * q_cart.y).sqrt();
        if q_par < 1e-12 {
            return Ok(matrix);
        }

        let area = volume / thickness_a;
        let q_hat = Vec3::new(q_cart.x / q_par, q_cart.y / q_par, 0.0);

        let alpha = polarizability_2d.unwrap_or_else(|| {
            let scale = thickness_a / (4.0 * PI);
            [
                [(self.dielectric[(0, 0)] - 1.0) * scale, self.dielectric[(0, 1)] * scale],
                [self.dielectric[(1, 0)] * scale, (self.dielectric[(1, 1)] - 1.0) * scale],
            ]
        });

        let qaq = q_hat.x * (alpha[0][0] * q_hat.x + alpha[0][1] * q_hat.y)
            + q_hat.y * (alpha[1][0] * q_hat.x + alpha[1][1] * q_hat.y);
        let screening = 1.0 + 2.0 * PI * q_par * qaq;
        if !(screening > 0.0) || !screening.is_finite() {
            return Err(FastAtomsError::phonon(
                "nac: 2D screening factor (1 + 2π q α_2D) must be positive",
            ));
        }

        // self.factor = 4π e² / (4πε₀), so 2π e² / (4πε₀ A) = factor / (2 A).
        // With q_hat already normalized, the remaining factor of q_par gives the O(q) scaling.
        let prefactor = (0.5 * self.factor / area) * (q_par / screening);

        let mut qz = vec![Vec3::default(); natoms];
        for (a, z) in self.born.iter().enumerate() {
            qz[a] = q_hat * (*z);
        }

        for a in 0..natoms {
            for b in 0..natoms {
                let mass_factor = 1.0 / (masses[a] * masses[b]).sqrt();
                let coeff = prefactor * mass_factor;
                for alpha_idx in 0..3 {
                    for beta_idx in 0..3 {
                        let val = coeff * qz[a][alpha_idx] * qz[b][beta_idx];
                        matrix[(3 * a + alpha_idx, 3 * b + beta_idx)] = Complex64::new(val, 0.0);
                    }
                }
            }
        }
        matrix.hermitize();
        Ok(matrix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phonon::eigen::hermitian_eigen_default;
    use approx::assert_abs_diff_eq;

    #[test]
    fn nac_splits_lo_from_to_in_polar_nacl() {
        // NaCl primitive cell parameters (approximate literature values).
        let z_na = Mat3::diagonal(1.08, 1.08, 1.08);
        let z_cl = Mat3::diagonal(-1.08, -1.08, -1.08);
        let eps = Mat3::diagonal(2.33, 2.33, 2.33);
        let nac = NacParameters::new(vec![z_na, z_cl], eps);

        let masses = [22.989769, 35.453];
        let volume = 44.8; // A^3 (primitive cell of a = 5.64 A)
        let corr = nac
            .correction(&masses, volume, Vec3::new(1.0, 0.0, 0.0))
            .unwrap();
        let eig = hermitian_eigen_default(&corr);

        // Exactly one longitudinal mode gets a positive LO-TO shift; the other
        // 5 modes (2 TO + 3 acoustic) are strictly unshifted.
        let mut sorted = eig.values.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for &v in &sorted[..5] {
            assert_abs_diff_eq!(v, 0.0, epsilon = 1e-12);
        }
        assert!(sorted[5] > 0.01);
    }

    #[test]
    fn nac_2d_scales_linearly_near_gamma_without_jump() {
        // Polar 2D monolayer (e.g., h-BN-like Born charges).
        let z_b = Mat3::diagonal(2.7, 2.7, 0.2);
        let z_n = Mat3::diagonal(-2.7, -2.7, -0.2);
        let eps = Mat3::diagonal(2.5, 2.5, 1.2);
        let c = 15.0;
        let area = 5.24; // Å²
        let volume = area * c;
        let masses = [10.81, 14.007];
        let nac = NacParameters::new_2d(vec![z_b, z_n], eps, c);

        // At q = 0 there is strictly no LO-TO jump.
        let corr_0 = nac
            .correction(&masses, volume, Vec3::new(0.0, 0.0, 0.0))
            .unwrap();
        let max_0 = corr_0.data().iter().fold(0.0f64, |a, v| a.max(v.norm()));
        assert_abs_diff_eq!(max_0, 0.0, epsilon = 1e-15);

        // At small q, D^NA_2D(2q) / D^NA_2D(q) -> 2 (linear in q).
        let q1 = Vec3::new(1e-4, 0.0, 0.0);
        let q2 = Vec3::new(2e-4, 0.0, 0.0);
        let eig1 = hermitian_eigen_default(&nac.correction(&masses, volume, q1).unwrap());
        let eig2 = hermitian_eigen_default(&nac.correction(&masses, volume, q2).unwrap());
        let max1 = eig1.values.iter().copied().fold(0.0f64, f64::max);
        let max2 = eig2.values.iter().copied().fold(0.0f64, f64::max);
        assert!(max1 > 0.0);
        let ratio = max2 / max1;
        assert_abs_diff_eq!(ratio, 2.0, epsilon = 1e-2);
    }
}
