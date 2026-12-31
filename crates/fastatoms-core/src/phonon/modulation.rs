//! Mode modulation (frozen phonons) for potential energy surface (PES) mapping
//! and structural instability analysis.
//!
//! Generates supercell `Atoms` structures displaced along one or more phonon
//! eigenmodes `(q, ν)`:
//!
//! ```text
//! Δu_{lκ} = (1 / sqrt(N * m_κ)) * Re[ Σ_m A_m * e_κ(q_m, ν_m) * exp(i (2π q_m · n_l + φ_m)) ]
//! ```
//!
//! where `A_m` is the mode amplitude (in `Å · amu^{1/2}`), `φ_m` is the phase
//! factor (in radians), `N` is the number of primitive cells in the supercell,
//! `m_κ` is the mass of primitive-cell atom `κ` (in `amu`), and `n_l` is the
//! integer lattice point of supercell cell `l`.

use std::f64::consts::TAU;

use num_complex::Complex64;

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::phonon::phonons::Phonons;
use crate::phonon::supercell::{make_supercell, SupercellMap};

/// Specification for a single phonon mode displacement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModulationMode {
    /// Fractional wavevector `q` in the primitive reciprocal lattice.
    pub q_frac: Vec3,
    /// Zero-based phonon band index `ν` (sorted by ascending frequency).
    pub band_index: usize,
    /// Mode amplitude `A` in `Å · amu^{1/2}`.
    pub amplitude: f64,
    /// Phase factor `φ` in radians (default `0.0`).
    pub phase_rad: f64,
}

impl ModulationMode {
    pub fn new(q_frac: Vec3, band_index: usize, amplitude: f64) -> Self {
        Self {
            q_frac,
            band_index,
            amplitude,
            phase_rad: 0.0,
        }
    }

    pub fn with_phase(mut self, phase_rad: f64) -> Self {
        self.phase_rad = phase_rad;
        self
    }
}

/// Check whether `q_frac` is commensurate with `supercell_matrix`
/// (i.e. `P * q_frac ∈ ℤ³` within `tol`).
pub fn is_commensurate(supercell_matrix: &Mat3, q_frac: &Vec3, tol: f64) -> bool {
    let pq = *supercell_matrix * *q_frac;
    (pq.x - pq.x.round()).abs() <= tol
        && (pq.y - pq.y.round()).abs() <= tol
        && (pq.z - pq.z.round()).abs() <= tol
}

fn require_commensurate(supercell_matrix: &Mat3, q_frac: &Vec3) -> Result<()> {
    if !is_commensurate(supercell_matrix, q_frac, 1e-6) {
        let pq = *supercell_matrix * *q_frac;
        return Err(FastAtomsError::phonon(format!(
            "modulation: q-point ({:.6}, {:.6}, {:.6}) is not commensurate with supercell matrix (P*q = [{:.6}, {:.6}, {:.6}])",
            q_frac.x, q_frac.y, q_frac.z, pq.x, pq.y, pq.z
        )));
    }
    Ok(())
}

/// Compute the real-space unit-amplitude displacement vector (length
/// `3 * supercell.size()`, in `Å / (Å · amu^{1/2}) = amu^{-1/2}`) for a single
/// phonon mode.
fn unit_mode_displacement(
    phonons: &Phonons,
    supercell: &SupercellMap,
    q_frac: &Vec3,
    band_index: usize,
    phase_rad: f64,
) -> Result<Vec<f64>> {
    let solved = phonons.modes(q_frac)?;
    let nbands = solved.frequencies.len();
    if band_index >= nbands {
        return Err(FastAtomsError::phonon(format!(
            "modulation: band_index {} out of range for {} bands",
            band_index, nbands
        )));
    }

    let masses = phonons.unit_cell().masses();
    let n_cells = supercell.cell_count as f64;
    let total = supercell.size();
    let mut disp = vec![0.0f64; 3 * total];

    for idx in 0..total {
        let kappa = supercell.unit_cell_index[idx];
        let lat = supercell.lattice_point[idx];
        let m_kappa = masses[kappa];
        if !(m_kappa > 0.0) || !m_kappa.is_finite() {
            return Err(FastAtomsError::phonon(format!(
                "modulation: atomic mass for atom {} must be positive and finite",
                kappa
            )));
        }
        let prefactor = 1.0 / (n_cells * m_kappa).sqrt();
        let angle = TAU
            * (q_frac.x * lat[0] as f64 + q_frac.y * lat[1] as f64 + q_frac.z * lat[2] as f64)
            + phase_rad;
        let phase = Complex64::new(angle.cos(), angle.sin());
        for alpha in 0..3 {
            let eig = solved.eigenvectors[(3 * kappa + alpha, band_index)];
            disp[3 * idx + alpha] = prefactor * (eig * phase).re;
        }
    }

    Ok(disp)
}

/// Generate a modulated supercell `Atoms` by superposing one or more phonon
/// modes `(q, ν, A, φ)`.
pub fn modulate_supercell(
    phonons: &Phonons,
    supercell_matrix: &Mat3,
    modes: &[ModulationMode],
) -> Result<Atoms> {
    let supercell = make_supercell(phonons.unit_cell(), supercell_matrix)?;
    let total = supercell.size();
    let mut total_disp = vec![0.0f64; 3 * total];

    for mode in modes {
        require_commensurate(supercell_matrix, &mode.q_frac)?;
        let unit = unit_mode_displacement(
            phonons,
            &supercell,
            &mode.q_frac,
            mode.band_index,
            mode.phase_rad,
        )?;
        for k in 0..total_disp.len() {
            total_disp[k] += mode.amplitude * unit[k];
        }
    }

    let mut atoms = supercell.atoms;
    let pos = atoms.positions_mut();
    for k in 0..pos.len() {
        pos[k] += total_disp[k];
    }
    Ok(atoms)
}

/// Convenience wrapper for modulating a single phonon mode.
pub fn modulate_mode(
    phonons: &Phonons,
    supercell_matrix: &Mat3,
    mode: &ModulationMode,
) -> Result<Atoms> {
    modulate_supercell(phonons, supercell_matrix, std::slice::from_ref(mode))
}

/// Generate an amplitude sweep of modulated supercells for PES / double-well
/// mapping, solving the dynamical matrix and building the supercell only once.
pub fn amplitude_sweep(
    phonons: &Phonons,
    supercell_matrix: &Mat3,
    mode: &ModulationMode,
    amplitudes: &[f64],
) -> Result<Vec<(f64, Atoms)>> {
    require_commensurate(supercell_matrix, &mode.q_frac)?;
    let supercell = make_supercell(phonons.unit_cell(), supercell_matrix)?;
    let unit = unit_mode_displacement(
        phonons,
        &supercell,
        &mode.q_frac,
        mode.band_index,
        mode.phase_rad,
    )?;

    let mut out = Vec::with_capacity(amplitudes.len());
    for &amp in amplitudes {
        let mut atoms = supercell.atoms.clone();
        let pos = atoms.positions_mut();
        for k in 0..pos.len() {
            pos[k] += amp * unit[k];
        }
        out.push((amp, atoms));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculators::{Calculator, LennardJonesCalculator};
    use crate::core::cell::Cell;
    use crate::io::parameters::Value;
    use approx::assert_abs_diff_eq;
    use std::f64::consts::PI;
    use std::sync::{Arc, Mutex};

    fn make_ar_phonons() -> Phonons {
        let ar = Atoms::from_symbols(&["Ar".into()], vec![0.0, 0.0, 0.0], Cell::cubic(5.26))
            .unwrap();
        let mut params = Value::empty_map();
        params
            .insert(
                "supercell".to_string(),
                Value::List(vec![Value::Int(2), Value::Int(2), Value::Int(2)]),
            )
            .unwrap();
        params
            .insert("displacement".to_string(), Value::Float(0.01))
            .unwrap();
        let mut ph = Phonons::new(ar, params).unwrap();

        let mut lj_params = Value::empty_map();
        lj_params
            .insert("epsilon".to_string(), Value::Float(0.0103))
            .unwrap();
        lj_params
            .insert("sigma".to_string(), Value::Float(3.40))
            .unwrap();
        lj_params
            .insert("cutoff".to_string(), Value::Float(8.0))
            .unwrap();
        let calc: Arc<Mutex<dyn Calculator>> =
            Arc::new(Mutex::new(LennardJonesCalculator::new(lj_params).unwrap()));
        ph.run(Some(calc)).unwrap();
        ph
    }

    fn mass_weighted_norm(base: &Atoms, displaced: &Atoms) -> f64 {
        let m = base.masses();
        let p0 = base.positions();
        let p1 = displaced.positions();
        let mut sum = 0.0;
        for i in 0..m.len() {
            let mut dr2 = 0.0;
            for a in 0..3 {
                let d = p1[3 * i + a] - p0[3 * i + a];
                dr2 += d * d;
            }
            sum += m[i] * dr2;
        }
        sum.sqrt()
    }

    #[test]
    fn modulation_norm_and_phase_flip_at_zone_boundary() {
        let ph = make_ar_phonons();
        let sc_mat = Mat3::diagonal(2.0, 2.0, 2.0);
        let base = make_supercell(ph.unit_cell(), &sc_mat).unwrap().atoms;
        let q = Vec3::new(0.5, 0.0, 0.0); // commensurate with 2x2x2
        let amp = 0.25;

        let m0 = ModulationMode::new(q, 2, amp);
        let mpi = ModulationMode::new(q, 2, amp).with_phase(PI);

        let a0 = modulate_mode(&ph, &sc_mat, &m0).unwrap();
        let api = modulate_mode(&ph, &sc_mat, &mpi).unwrap();

        // At a TRIM point (q = G/2), eigenvectors can be chosen real so the
        // mass-weighted norm equals |A| (or <= |A| for an arbitrary complex phase).
        let norm0 = mass_weighted_norm(&base, &a0);
        assert!(norm0 > 0.0 && norm0 <= amp + 1e-12);

        // Phase shift by π strictly negates every atomic displacement.
        let p0 = base.positions();
        let pa = a0.positions();
        let pb = api.positions();
        for k in 0..p0.len() {
            let da = pa[k] - p0[k];
            let db = pb[k] - p0[k];
            assert_abs_diff_eq!(da + db, 0.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn modulation_rejects_incommensurate_qpoint() {
        let ph = make_ar_phonons();
        let sc_mat = Mat3::diagonal(2.0, 2.0, 2.0);
        let mode = ModulationMode::new(Vec3::new(0.25, 0.0, 0.0), 0, 0.1);
        let err = modulate_mode(&ph, &sc_mat, &mode).unwrap_err();
        assert!(err.to_string().contains("commensurate"));
    }

    #[test]
    fn amplitude_sweep_scales_linearly() {
        let ph = make_ar_phonons();
        let sc_mat = Mat3::diagonal(2.0, 2.0, 2.0);
        let base = make_supercell(ph.unit_cell(), &sc_mat).unwrap().atoms;
        let mode = ModulationMode::new(Vec3::new(0.5, 0.0, 0.0), 2, 1.0);
        let amps = [-0.2, 0.0, 0.2, 0.4];
        let sweep = amplitude_sweep(&ph, &sc_mat, &mode, &amps).unwrap();
        assert_eq!(sweep.len(), 4);

        let n_pos = mass_weighted_norm(&base, &sweep[2].1);
        let n_neg = mass_weighted_norm(&base, &sweep[0].1);
        let n_zero = mass_weighted_norm(&base, &sweep[1].1);
        let n_dbl = mass_weighted_norm(&base, &sweep[3].1);
        assert_abs_diff_eq!(n_zero, 0.0, epsilon = 1e-15);
        assert_abs_diff_eq!(n_neg, n_pos, epsilon = 1e-12);
        assert_abs_diff_eq!(n_dbl, 2.0 * n_pos, epsilon = 1e-12);
    }
}
