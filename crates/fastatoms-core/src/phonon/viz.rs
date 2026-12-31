//! Pure-Rust vibrational mode visualization generators, band-projected
//! character analysis ("fat bands"), phonon chirality (angular momentum),
//! and standard format exporters (`.axsf`, OVITO `.extxyz`, `.molden`,
//! V_SIM `.ascii`, ParaView `.vtu`, and Phonon-Website JSON).

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::fs;
use std::path::Path;

use num_complex::Complex64;

use crate::core::atoms::Atoms;
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::io::extxyz::{write_extxyz_frames, ExtxyzOptions};
use crate::phonon::phonons::Phonons;
use crate::phonon::supercell::{make_supercell, SupercellMap};

/// Complex displacement field for a single phonon eigenmode `(q, ν)` expanded
/// onto a supercell, together with frequency conversions and phonon chirality.
#[derive(Clone, Debug)]
pub struct ModeVectors {
    pub supercell: Atoms,
    pub q_frac: Vec3,
    pub band_index: usize,
    pub frequency_thz: f64,
    pub frequency_cm1: f64,
    pub frequency_mev: f64,
    /// Real part of the supercell displacement vector per atom (in Å).
    pub re_vectors: Vec<Vec3>,
    /// Imaginary part of the supercell displacement vector per atom (in Å),
    /// encoding the exact traveling-wave phase for finite `q` and chiral modes.
    pub im_vectors: Vec<Vec3>,
    /// Phonon angular momentum / chirality `L_{qν} = Σ_κ Im(e_κ* × e_κ)` (in units of `ħ`).
    pub chirality_hbar: Vec3,
}

impl ModeVectors {
    /// Instantaneous atomic displacement at phase `φ ∈ [0, 2π)`:
    /// `Δu_i(φ) = Re[(re_i + i * im_i) * exp(-i φ)] = re_i cos(φ) + im_i sin(φ)`.
    pub fn displacement_at_phase(&self, phase_rad: f64) -> Vec<Vec3> {
        let (sn, cs) = phase_rad.sin_cos();
        self.re_vectors
            .iter()
            .zip(self.im_vectors.iter())
            .map(|(&re, &im)| re * cs + im * sn)
            .collect()
    }

    /// Generate a single displaced supercell `Atoms` at phase `phase_rad`, with
    /// the instantaneous arrow vector stored in the `"mode_vec"` per-atom array.
    pub fn frame_at_phase(&self, phase_rad: f64) -> Result<Atoms> {
        let mut frame = self.supercell.clone();
        let disp = self.displacement_at_phase(phase_rad);
        let n = frame.size();
        let mut flat_vec = Vec::with_capacity(3 * n);
        for (i, d) in disp.iter().enumerate() {
            let p = frame.position(i) + *d;
            frame.set_position(i, p);
            flat_vec.push(d.x);
            flat_vec.push(d.y);
            flat_vec.push(d.z);
        }
        frame.set_array("mode_vec", flat_vec, 3)?;
        Ok(frame)
    }
}

/// Phase-swept vibrational animation across `n_frames` uniformly spaced phases
/// `φ_k = 2π k / n_frames` for `k = 0..n_frames`.
#[derive(Clone, Debug)]
pub struct ModeAnimation {
    pub vectors: ModeVectors,
    pub frames: Vec<Atoms>,
    pub phases_rad: Vec<f64>,
}

/// Compute phonon angular momentum / chirality `L = Σ_κ Im(e_κ* × e_κ)` (in units
/// of `ħ`) from one column `band` of the `3N × 3N` eigenvector matrix.
pub fn mode_chirality(eigenvectors: &crate::phonon::eigen::ComplexMatrix, band: usize) -> Vec3 {
    let dim = eigenvectors.size();
    let nat = dim / 3;
    let mut l = Vec3::default();
    for kappa in 0..nat {
        let ex = eigenvectors[(3 * kappa, band)];
        let ey = eigenvectors[(3 * kappa + 1, band)];
        let ez = eigenvectors[(3 * kappa + 2, band)];
        l.x += (ey.conj() * ez - ez.conj() * ey).im;
        l.y += (ez.conj() * ex - ex.conj() * ez).im;
        l.z += (ex.conj() * ey - ey.conj() * ex).im;
    }
    l
}

/// Compute normalized real-space supercell displacement vectors [`ModeVectors`]
/// for phonon mode `(q_frac, band_index)` scaled so the largest atomic
/// displacement amplitude equals `amplitude_a` Å.
pub fn compute_mode_vectors(
    phonons: &Phonons,
    q_frac: Vec3,
    band_index: usize,
    supercell_repeat: [usize; 3],
    amplitude_a: f64,
) -> Result<ModeVectors> {
    if supercell_repeat.iter().any(|&n| n == 0) {
        return Err(FastAtomsError::phonon(
            "viz: supercell repeat counts must all be >= 1",
        ));
    }
    if !(amplitude_a > 0.0) || !amplitude_a.is_finite() {
        return Err(FastAtomsError::phonon(
            "viz: amplitude_a must be positive and finite",
        ));
    }

    let solved = phonons.modes(&q_frac)?;
    let nb = solved.frequencies.len();
    if band_index >= nb {
        return Err(FastAtomsError::phonon(format!(
            "viz: band_index {} out of range for {} bands",
            band_index, nb
        )));
    }
    let sc_mat = Mat3::diagonal(
        supercell_repeat[0] as f64,
        supercell_repeat[1] as f64,
        supercell_repeat[2] as f64,
    );
    let sc: SupercellMap = make_supercell(phonons.unit_cell(), &sc_mat)?;
    let masses = phonons.unit_cell().masses();
    let total = sc.size();

    let mut re_vecs = Vec::with_capacity(total);
    let mut im_vecs = Vec::with_capacity(total);
    let mut max_amp = 0.0_f64;

    for idx in 0..total {
        let kappa = sc.unit_cell_index[idx];
        let lat = sc.lattice_point[idx];
        let inv_sqrt_m = 1.0 / masses[kappa].max(1e-12).sqrt();
        let angle = TAU
            * (q_frac.x * lat[0] as f64 + q_frac.y * lat[1] as f64 + q_frac.z * lat[2] as f64);
        let phase = Complex64::new(angle.cos(), angle.sin());
        let mut re = Vec3::default();
        let mut im = Vec3::default();
        for a in 0..3 {
            let z = solved.eigenvectors[(3 * kappa + a, band_index)] * phase * inv_sqrt_m;
            re[a] = z.re;
            im[a] = z.im;
        }
        let amp = (re.norm2() + im.norm2()).sqrt();
        max_amp = max_amp.max(amp);
        re_vecs.push(re);
        im_vecs.push(im);
    }

    if max_amp > 1e-15 {
        let scale = amplitude_a / max_amp;
        for (r, i) in re_vecs.iter_mut().zip(im_vecs.iter_mut()) {
            *r *= scale;
            *i *= scale;
        }
    }

    let freq_thz = solved.frequencies[band_index];
    let chirality_hbar = mode_chirality(&solved.eigenvectors, band_index);

    Ok(ModeVectors {
        supercell: sc.atoms,
        q_frac,
        band_index,
        frequency_thz: freq_thz,
        frequency_cm1: freq_thz * Phonons::K_THZ_TO_WAVENUMBER,
        frequency_mev: freq_thz * Phonons::K_THZ_TO_MILLI_ELECTRON_VOLT,
        re_vectors: re_vecs,
        im_vectors: im_vecs,
        chirality_hbar,
    })
}

/// Build a full phase-swept [`ModeAnimation`] (`n_frames` frames over `[0, 2π)`).
pub fn build_mode_animation(
    phonons: &Phonons,
    q_frac: Vec3,
    band_index: usize,
    supercell_repeat: [usize; 3],
    amplitude_a: f64,
    n_frames: usize,
) -> Result<ModeAnimation> {
    if n_frames < 2 {
        return Err(FastAtomsError::phonon(
            "viz: mode animation requires at least 2 frames",
        ));
    }
    let vectors = compute_mode_vectors(phonons, q_frac, band_index, supercell_repeat, amplitude_a)?;
    let mut frames = Vec::with_capacity(n_frames);
    let mut phases_rad = Vec::with_capacity(n_frames);
    for k in 0..n_frames {
        let phi = TAU * (k as f64) / (n_frames as f64);
        phases_rad.push(phi);
        frames.push(vectors.frame_at_phase(phi)?);
    }
    Ok(ModeAnimation {
        vectors,
        frames,
        phases_rad,
    })
}

/// Format an animated XCrySDen `.axsf` file containing `n_frames` periodic (or
/// molecular) frames with instantaneous displacement arrows (`fx fy fz`).
pub fn format_axsf(anim: &ModeAnimation) -> Result<String> {
    let nframes = anim.frames.len();
    let periodic = anim.vectors.supercell.cell().is_invertible()
        && anim.vectors.supercell.cell().any_pbc();
    let mut out = String::new();
    out.push_str(&format!(
        "# FastAtoms phonon mode q=({:.4}, {:.4}, {:.4}) band={} nu={:.4} THz ({:.2} cm-1)\n",
        anim.vectors.q_frac.x,
        anim.vectors.q_frac.y,
        anim.vectors.q_frac.z,
        anim.vectors.band_index,
        anim.vectors.frequency_thz,
        anim.vectors.frequency_cm1
    ));
    out.push_str(&format!("ANIMSTEPS {}\n", nframes));
    if periodic {
        out.push_str("CRYSTAL\n");
        out.push_str("PRIMVEC\n");
        let m = *anim.vectors.supercell.cell().matrix();
        for r in 0..3 {
            let v = m.row(r);
            out.push_str(&format!("  {:14.8} {:14.8} {:14.8}\n", v.x, v.y, v.z));
        }
    }

    for (fi, frame) in anim.frames.iter().enumerate() {
        let step = fi + 1;
        let n = frame.size();
        let disp = anim.vectors.displacement_at_phase(anim.phases_rad[fi]);
        if periodic {
            out.push_str(&format!("PRIMCOORD {}\n", step));
            out.push_str(&format!("{} 1\n", n));
        } else {
            out.push_str(&format!("ATOMS {}\n", step));
        }
        for i in 0..n {
            let p = frame.position(i);
            let d = disp[i];
            out.push_str(&format!(
                "{:3} {:14.8} {:14.8} {:14.8} {:12.6} {:12.6} {:12.6}\n",
                frame.number(i),
                p.x,
                p.y,
                p.z,
                d.x,
                d.y,
                d.z
            ));
        }
    }
    Ok(out)
}

pub fn write_axsf(path: &Path, anim: &ModeAnimation) -> Result<()> {
    let text = format_axsf(anim)?;
    fs::write(path, text).map_err(|e| {
        FastAtomsError::phonon(format!("viz: cannot write '{}': {}", path.display(), e))
    })
}

/// Write an OVITO-ready multi-frame `.extxyz` vibrational animation carrying
/// `Properties=species:S:1:pos:R:3:mode_vec:R:3`.
pub fn write_mode_extxyz(path: &Path, anim: &ModeAnimation) -> Result<()> {
    let mut opts = ExtxyzOptions::default();
    opts.arrays = vec!["mode_vec".to_string()];
    write_extxyz_frames(path.to_str().unwrap_or("mode.extxyz"), &anim.frames, opts)
}

/// Format all vibrational normal modes at `q_frac` (typically `Γ = [0, 0, 0]`)
/// in standard **Molden** format (`[Molden Format]`, `[FREQ]`, `[FR-COORD]`,
/// `[FR-NORM-COORD]`) readable by Jmol, Molden, Avogadro, and VMD.
pub fn format_molden(phonons: &Phonons, q_frac: Vec3) -> Result<String> {
    const ANGSTROM_TO_BOHR: f64 = 1.889_726_124_625_770_2;
    let solved = phonons.modes(&q_frac)?;
    let uc = phonons.unit_cell();
    let nat = uc.size();
    let masses = uc.masses();
    let nb = solved.frequencies.len();

    let mut out = String::from("[Molden Format]\n[FREQ]\n");
    for &nu in &solved.frequencies {
        out.push_str(&format!("{:14.6}\n", nu * Phonons::K_THZ_TO_WAVENUMBER));
    }
    out.push_str("[FR-COORD]\n");
    for i in 0..nat {
        let sym = uc.symbol(i)?;
        let p = uc.position(i) * ANGSTROM_TO_BOHR;
        out.push_str(&format!(
            "{:<4} {:14.8} {:14.8} {:14.8}\n",
            sym, p.x, p.y, p.z
        ));
    }
    out.push_str("[FR-NORM-COORD]\n");
    for b in 0..nb {
        out.push_str(&format!("vibration {}\n", b + 1));
        for i in 0..nat {
            let inv_sm = 1.0 / masses[i].max(1e-12).sqrt();
            let dx = solved.eigenvectors[(3 * i, b)].re * inv_sm;
            let dy = solved.eigenvectors[(3 * i + 1, b)].re * inv_sm;
            let dz = solved.eigenvectors[(3 * i + 2, b)].re * inv_sm;
            out.push_str(&format!("  {:14.8} {:14.8} {:14.8}\n", dx, dy, dz));
        }
    }
    Ok(out)
}

pub fn write_molden(path: &Path, phonons: &Phonons, q_frac: Vec3) -> Result<()> {
    let text = format_molden(phonons, q_frac)?;
    fs::write(path, text).map_err(|e| {
        FastAtomsError::phonon(format!("viz: cannot write '{}': {}", path.display(), e))
    })
}

/// Format all modes at `q_frac` in **V_SIM `.ascii`** format (`#metaData: qpt=...`).
pub fn format_vsim_ascii(phonons: &Phonons, q_frac: Vec3) -> Result<String> {
    let solved = phonons.modes(&q_frac)?;
    let uc = phonons.unit_cell();
    let nat = uc.size();
    let masses = uc.masses();
    let m = *uc.cell().matrix();
    // V_SIM cell representation: dxx, dyx dyy, dzx dzy dzz (lower-triangularized lengths)
    let a = m.row(0);
    let b = m.row(1);
    let c = m.row(2);
    let dxx = a.norm();
    let ea = a / dxx.max(1e-12);
    let dyx = b.dot(ea);
    let b_perp = b - ea * dyx;
    let dyy = b_perp.norm();
    let eb = b_perp / dyy.max(1e-12);
    let ec = ea.cross(eb);
    let dzx = c.dot(ea);
    let dzy = c.dot(eb);
    let dzz = c.dot(ec);

    let mut out = String::new();
    out.push_str("# FastAtoms V_SIM phonon ascii\n");
    out.push_str(&format!("{:14.8} {:14.8} {:14.8}\n", dxx, dyx, dyy));
    out.push_str(&format!("{:14.8} {:14.8} {:14.8}\n", dzx, dzy, dzz));
    for i in 0..nat {
        let p = uc.position(i);
        let sym = uc.symbol(i)?;
        out.push_str(&format!(
            "{:14.8} {:14.8} {:14.8} {}\n",
            p.dot(ea),
            p.dot(eb),
            p.dot(ec),
            sym
        ));
    }
    for (b_idx, &nu) in solved.frequencies.iter().enumerate() {
        out.push_str(&format!(
            "#metaData: qpt=[{:.6};{:.6};{:.6};{:.6} \\\n",
            q_frac.x,
            q_frac.y,
            q_frac.z,
            nu * Phonons::K_THZ_TO_WAVENUMBER
        ));
        for i in 0..nat {
            let inv_sm = 1.0 / masses[i].max(1e-12).sqrt();
            let ex = solved.eigenvectors[(3 * i, b_idx)] * inv_sm;
            let ey = solved.eigenvectors[(3 * i + 1, b_idx)] * inv_sm;
            let ez = solved.eigenvectors[(3 * i + 2, b_idx)] * inv_sm;
            let tail = if i + 1 == nat { "]" } else { " \\" };
            out.push_str(&format!(
                "#; {:.6}; {:.6}; {:.6}; {:.6}; {:.6}; {:.6}{}\n",
                ex.re, ey.re, ez.re, ex.im, ey.im, ez.im, tail
            ));
        }
    }
    Ok(out)
}

pub fn write_vsim_ascii(path: &Path, phonons: &Phonons, q_frac: Vec3) -> Result<()> {
    let text = format_vsim_ascii(phonons, q_frac)?;
    fs::write(path, text).map_err(|e| {
        FastAtomsError::phonon(format!("viz: cannot write '{}': {}", path.display(), e))
    })
}

/// Band-projected character weights ("fat bands") and phonon chirality along a
/// reciprocal-space k-path.
#[derive(Clone, Debug)]
pub struct FatBandResult {
    pub qpoints: Vec<Vec3>,
    pub distances: Vec<f64>,
    pub labels: Vec<String>,
    /// Frequencies in THz, shape `[nq][nbands]`.
    pub frequencies_thz: Vec<Vec<f64>>,
    /// Per-atom squared eigenvector weights `w_κ(q, ν) = ||e_κ||²`, shape `[nq][nbands][natoms]`.
    pub atom_weights: Vec<Vec<Vec<f64>>>,
    /// Per-species summed weights, map `symbol -> [nq][nbands]`.
    pub species_weights: BTreeMap<String, Vec<Vec<f64>>>,
    /// Cartesian polarization weights `[|e_x|², |e_y|², |e_z|²]`, shape `[nq][nbands]`.
    pub cartesian_weights: Vec<Vec<[f64; 3]>>,
    /// Longitudinal character `|q̂ · e|² ∈ [0, 1]`, shape `[nq][nbands]`.
    pub longitudinal_weight: Vec<Vec<f64>>,
    /// Phonon angular momentum / chirality `L(q, ν)` in units of `ħ`, shape `[nq][nbands]`.
    pub chirality_hbar: Vec<Vec<Vec3>>,
}

/// Compute band-projected characters ("fat bands") and chirality along `qpoints`.
pub fn compute_fat_bands(
    phonons: &Phonons,
    qpoints: &[Vec3],
    distances: Option<&[f64]>,
    labels: Option<&[String]>,
) -> Result<FatBandResult> {
    if qpoints.is_empty() {
        return Err(FastAtomsError::phonon(
            "fat_bands: qpoints cannot be empty",
        ));
    }
    let uc = phonons.unit_cell();
    let nat = uc.size();
    let nb = 3 * nat;
    let symbols: Vec<String> = uc.symbols();
    let recip = uc.cell().reciprocal();

    let dists: Vec<f64> = if let Some(d) = distances {
        if d.len() != qpoints.len() {
            return Err(FastAtomsError::phonon(
                "fat_bands: distances length must match qpoints length",
            ));
        }
        d.to_vec()
    } else {
        let mut out = vec![0.0; qpoints.len()];
        for i in 1..qpoints.len() {
            let dq = (qpoints[i] - qpoints[i - 1]) * recip;
            out[i] = out[i - 1] + TAU * dq.norm();
        }
        out
    };

    let lbls: Vec<String> = labels
        .map(|l| l.to_vec())
        .unwrap_or_else(|| vec![String::new(); qpoints.len()]);

    let mut frequencies_thz = Vec::with_capacity(qpoints.len());
    let mut atom_weights = Vec::with_capacity(qpoints.len());
    let mut cartesian_weights = Vec::with_capacity(qpoints.len());
    let mut longitudinal_weight = Vec::with_capacity(qpoints.len());
    let mut chirality_hbar = Vec::with_capacity(qpoints.len());
    let mut species_weights: BTreeMap<String, Vec<Vec<f64>>> = BTreeMap::new();
    for s in &symbols {
        species_weights
            .entry(s.clone())
            .or_insert_with(|| Vec::with_capacity(qpoints.len()));
    }

    for &q in qpoints {
        let solved = phonons.modes(&q)?;
        let q_cart = q * recip;
        let q_norm = q_cart.norm();
        let q_hat = if q_norm > 1e-12 {
            q_cart / q_norm
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };

        let mut aw_q = vec![vec![0.0; nat]; nb];
        let mut cw_q = vec![[0.0; 3]; nb];
        let mut lw_q = vec![0.0; nb];
        let mut ch_q = Vec::with_capacity(nb);
        let mut sp_q: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        for s in &symbols {
            sp_q.entry(s.as_str()).or_insert_with(|| vec![0.0; nb]);
        }

        for b in 0..nb {
            let mut long_acc = 0.0;
            for kappa in 0..nat {
                let ex = solved.eigenvectors[(3 * kappa, b)];
                let ey = solved.eigenvectors[(3 * kappa + 1, b)];
                let ez = solved.eigenvectors[(3 * kappa + 2, b)];
                let w_atom = ex.norm_sqr() + ey.norm_sqr() + ez.norm_sqr();
                aw_q[b][kappa] = w_atom;
                cw_q[b][0] += ex.norm_sqr();
                cw_q[b][1] += ey.norm_sqr();
                cw_q[b][2] += ez.norm_sqr();
                *sp_q.get_mut(symbols[kappa].as_str()).unwrap().get_mut(b).unwrap() += w_atom;
                let dot_q = ex * q_hat.x + ey * q_hat.y + ez * q_hat.z;
                long_acc += dot_q.norm_sqr();
            }
            lw_q[b] = long_acc.clamp(0.0, 1.0);
            ch_q.push(mode_chirality(&solved.eigenvectors, b));
        }

        frequencies_thz.push(solved.frequencies);
        atom_weights.push(aw_q);
        cartesian_weights.push(cw_q);
        longitudinal_weight.push(lw_q);
        chirality_hbar.push(ch_q);
        for (sym, row) in sp_q {
            species_weights.get_mut(sym).unwrap().push(row);
        }
    }

    Ok(FatBandResult {
        qpoints: qpoints.to_vec(),
        distances: dists,
        labels: lbls,
        frequencies_thz,
        atom_weights,
        species_weights,
        cartesian_weights,
        longitudinal_weight,
        chirality_hbar,
    })
}

/// Export a compact **Phonon Website** compatible JSON payload (`name`,
/// `natoms`, `lattice`, `atom_types`, `atom_numbers`, `atom_pos_car`,
/// `atom_pos_red`, `qpoints`, `distances`, `highsym_qpts`, `eigenvalues`,
/// `vectors` `[nq][nb][nat][3][2]` as `[re, im]`, plus `chirality`).
pub fn to_phononwebsite_json(
    phonons: &Phonons,
    qpoints: &[Vec3],
    labels: Option<&[String]>,
    name: &str,
) -> Result<String> {
    if qpoints.is_empty() {
        return Err(FastAtomsError::phonon(
            "to_phononwebsite_json: qpoints cannot be empty",
        ));
    }
    let uc = phonons.unit_cell();
    let nat = uc.size();
    let nb = 3 * nat;
    let m = *uc.cell().matrix();
    let recip = uc.cell().reciprocal();
    let scaled = uc.scaled_positions(false)?;
    let symbols = uc.symbols();
    let masses = uc.masses();

    let mut distances = vec![0.0; qpoints.len()];
    for i in 1..qpoints.len() {
        distances[i] = distances[i - 1] + TAU * ((qpoints[i] - qpoints[i - 1]) * recip).norm();
    }

    let mut highsym: Vec<(usize, String)> = Vec::new();
    if let Some(lbls) = labels {
        for (idx, l) in lbls.iter().enumerate() {
            if !l.is_empty() {
                highsym.push((idx, l.clone()));
            }
        }
    }

    let mut eigenvalues_cm1 = Vec::with_capacity(qpoints.len());
    let mut eigenvalues_thz = Vec::with_capacity(qpoints.len());
    let mut vectors_all = Vec::with_capacity(qpoints.len());
    let mut chirality_all = Vec::with_capacity(qpoints.len());

    for &q in qpoints {
        let solved = phonons.modes(&q)?;
        let mut cm1 = Vec::with_capacity(nb);
        let mut thz = Vec::with_capacity(nb);
        let mut vecs_q = Vec::with_capacity(nb);
        let mut ch_q = Vec::with_capacity(nb);
        for b in 0..nb {
            let nu = solved.frequencies[b];
            thz.push(nu);
            cm1.push(nu * Phonons::K_THZ_TO_WAVENUMBER);
            ch_q.push(mode_chirality(&solved.eigenvectors, b));
            let mut vecs_b = Vec::with_capacity(nat);
            for kappa in 0..nat {
                let inv_sm = 1.0 / masses[kappa].max(1e-12).sqrt();
                let mut atom_v = [[0.0_f64; 2]; 3];
                for a in 0..3 {
                    let c = solved.eigenvectors[(3 * kappa + a, b)] * inv_sm;
                    atom_v[a] = [c.re, c.im];
                }
                vecs_b.push(atom_v);
            }
            vecs_q.push(vecs_b);
        }
        eigenvalues_cm1.push(cm1);
        eigenvalues_thz.push(thz);
        vectors_all.push(vecs_q);
        chirality_all.push(ch_q);
    }

    let payload = serde_json::json!({
        "name": name,
        "natoms": nat,
        "lattice": [
            [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
            [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
            [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
        ],
        "atom_types": symbols,
        "atom_numbers": uc.numbers(),
        "atom_pos_car": (0..nat).map(|i| {
            let p = uc.position(i);
            [p.x, p.y, p.z]
        }).collect::<Vec<_>>(),
        "atom_pos_red": (0..nat).map(|i| [scaled[3 * i], scaled[3 * i + 1], scaled[3 * i + 2]]).collect::<Vec<_>>(),
        "qpoints": qpoints.iter().map(|q| [q.x, q.y, q.z]).collect::<Vec<_>>(),
        "distances": distances,
        "highsym_qpts": highsym,
        "eigenvalues": eigenvalues_cm1,
        "frequencies_thz": eigenvalues_thz,
        "vectors": vectors_all,
        "chirality": chirality_all.iter().map(|row| row.iter().map(|v| [v.x, v.y, v.z]).collect::<Vec<_>>()).collect::<Vec<_>>(),
    });
    serde_json::to_string(&payload).map_err(|e| {
        FastAtomsError::phonon(format!("to_phononwebsite_json: serialization failed: {}", e))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{bulk, Lattice};
    use crate::calculators::LennardJonesCalculator;
    use std::sync::{Arc, Mutex};

    #[test]
    fn phonon_viz_exporters_fat_bands_and_json_work_on_fcc_ar() {
        let mut ar = bulk(&["Ar"], Lattice::FCC, 5.26, 0.0, false).unwrap();
        ar.set_calculator(Some(Arc::new(Mutex::new(LennardJonesCalculator::default()))));
        let mut ph = Phonons::new(
            ar,
            crate::io::parameters::Value::Map(vec![(
                "supercell".to_string(),
                crate::io::parameters::Value::List(vec![
                    crate::io::parameters::Value::Int(2),
                    crate::io::parameters::Value::Int(2),
                    crate::io::parameters::Value::Int(2),
                ]),
            )]),
        )
        .unwrap();
        ph.run(None).unwrap();

        let anim = build_mode_animation(&ph, Vec3::new(0.5, 0.0, 0.5), 2, [2, 2, 2], 0.3, 8).unwrap();
        assert_eq!(anim.frames.len(), 8);
        let axsf = format_axsf(&anim).unwrap();
        assert!(axsf.contains("ANIMSTEPS 8") && axsf.contains("PRIMCOORD 1"));
        let molden = format_molden(&ph, Vec3::default()).unwrap();
        assert!(molden.contains("[Molden Format]") && molden.contains("[FR-NORM-COORD]"));
        let ascii = format_vsim_ascii(&ph, Vec3::new(0.5, 0.0, 0.5)).unwrap();
        assert!(ascii.contains("#metaData: qpt="));

        let qpts = [Vec3::default(), Vec3::new(0.25, 0.0, 0.25), Vec3::new(0.5, 0.0, 0.5)];
        let fat = compute_fat_bands(&ph, &qpts, None, None).unwrap();
        assert_eq!(fat.frequencies_thz.len(), 3);
        // Sum of atom weights == 1.0 for every normalized eigenmode
        for row in &fat.atom_weights {
            for aw in row {
                let s: f64 = aw.iter().sum();
                assert!((s - 1.0).abs() < 1e-10);
            }
        }
        let json = to_phononwebsite_json(&ph, &qpts, None, "Ar").unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["natoms"], 1);
        assert_eq!(parsed["qpoints"].as_array().unwrap().len(), 3);
    }
}
