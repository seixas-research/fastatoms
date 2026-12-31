//! Spin-Lattice Dynamics (Landau–Lifshitz–Gilbert) and Geodesic Nudged Elastic
//! Band (`GeodesicNEB`) on the unit-spin manifold `(S^2)^N`.
//!
//! Units:
//! - Energies in `eV` (`J_ij`, `D_ij`, `K` in `eV`).
//! - Magnetic moments `mu_i` in Bohr magnetons `μ_B` (`1 μ_B = 5.788381806e-5 eV/T`).
//! - Effective magnetic field `B_eff` in Tesla (`T`), gyromagnetic ratio
//!   `γ_e = 1.76085963023e-4 rad / (T · fs)`.

use crate::core::vec3::{dot, Vec3};
use crate::error::{FastAtomsError, Result};

/// Bohr magneton in `eV / T`.
pub const MU_B_EV_PER_T: f64 = 5.788_381_806_0e-5;
/// Electron gyromagnetic ratio `γ_e` in `rad / (T · fs)`.
pub const GAMMA_E_RAD_PER_T_FS: f64 = 1.760_859_630_23e-4;

/// Pairwise spin interaction: isotropic Heisenberg exchange `-J_{ij} (s_i · s_j)`
/// (`J > 0` ferromagnetic, `J < 0` antiferromagnetic) plus antisymmetric
/// Dzyaloshinskii–Moriya interaction `+ D_{ij} · (s_i × s_j)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExchangePair {
    pub i: usize,
    pub j: usize,
    /// Heisenberg exchange constant in eV (`> 0` favors parallel alignment).
    pub j_ev: f64,
    /// Dzyaloshinskii–Moriya vector `D_{ij}` in eV.
    pub dmi_ev: Vec3,
}

/// Classical atomistic spin Hamiltonian on `(S^2)^N`:
/// `E({s}) = -Σ_{(i,j)} J_{ij} (s_i · s_j) + Σ_{(i,j)} D_{ij} · (s_i × s_j)
///           -Σ_i K_i (s_i · n̂_i)² - Σ_i μ_i μ_B (B_ext · s_i)`.
#[derive(Clone, Debug)]
pub struct SpinHamiltonian {
    pub n_spins: usize,
    /// Magnetic moment magnitudes `μ_i` in Bohr magnetons (`μ_B`).
    pub moments_mub: Vec<f64>,
    pub pairs: Vec<ExchangePair>,
    /// Uniaxial anisotropy constant `K` in eV (`K > 0` easy axis along `anisotropy_axis`).
    pub anisotropy_ev: Vec<f64>,
    pub anisotropy_axis: Vec3,
    /// External magnetic field in Tesla.
    pub external_field_t: Vec3,
}

impl SpinHamiltonian {
    pub fn new(n_spins: usize, moments_mub: Vec<f64>) -> Result<Self> {
        if n_spins == 0 || moments_mub.len() != n_spins {
            return Err(FastAtomsError::dynamics(
                "spin: moments_mub length must equal n_spins (>= 1)",
            ));
        }
        Ok(Self {
            n_spins,
            moments_mub,
            pairs: Vec::new(),
            anisotropy_ev: vec![0.0; n_spins],
            anisotropy_axis: Vec3::new(0.0, 0.0, 1.0),
            external_field_t: Vec3::default(),
        })
    }

    /// Evaluate total spin energy in `eV` and negative energy gradient
    /// `H_i = -∂E/∂s_i` in `eV` (so `B_eff,i = H_i / (μ_i μ_B)` in Tesla).
    pub fn energy_and_fields(&self, spins: &[Vec3]) -> Result<(f64, Vec<Vec3>)> {
        if spins.len() != self.n_spins {
            return Err(FastAtomsError::dynamics(
                "spin: spins length does not match Hamiltonian size",
            ));
        }
        let mut energy = 0.0;
        let mut h_ev = vec![Vec3::default(); self.n_spins];
        let n_hat = self.anisotropy_axis.normalized();

        for p in &self.pairs {
            let si = spins[p.i];
            let sj = spins[p.j];
            energy += -p.j_ev * dot(si, sj) + dot(p.dmi_ev, si.cross(sj));
            // -∂(-J s_i·s_j)/∂s_i = +J s_j
            // -∂(D·(s_i × s_j))/∂s_i = -∂(s_i · (s_j × D))/∂s_i = D × s_j
            h_ev[p.i] += sj * p.j_ev + p.dmi_ev.cross(sj);
            h_ev[p.j] += si * p.j_ev - p.dmi_ev.cross(si);
        }

        for i in 0..self.n_spins {
            let si = spins[i];
            let k_i = self.anisotropy_ev[i];
            if k_i != 0.0 {
                let proj = dot(si, n_hat);
                energy += -k_i * proj * proj;
                h_ev[i] += n_hat * (2.0 * k_i * proj);
            }
            let zeeman = self.external_field_t * (self.moments_mub[i] * MU_B_EV_PER_T);
            energy += -dot(zeeman, si);
            h_ev[i] += zeeman;
        }
        Ok((energy, h_ev))
    }

    /// Effective magnetic field `B_eff,i` in Tesla.
    pub fn effective_fields_t(&self, spins: &[Vec3]) -> Result<(f64, Vec<Vec3>)> {
        let (e, h_ev) = self.energy_and_fields(spins)?;
        let b_t: Vec<Vec3> = h_ev
            .into_iter()
            .enumerate()
            .map(|(i, h)| {
                let denom = self.moments_mub[i] * MU_B_EV_PER_T;
                if denom > 0.0 { h / denom } else { Vec3::default() }
            })
            .collect();
        Ok((e, b_t))
    }
}

/// Rotate unit vector `s` about axis-angle vector `omega` (`|omega|` radians)
/// using exact Rodrigues formula — preserves `|s| == 1` to machine precision!
#[inline]
fn rodrigues_rotate_vec(s: Vec3, omega: Vec3) -> Vec3 {
    let theta = omega.norm();
    if theta < 1e-14 {
        return (s + omega.cross(s)).normalized();
    }
    let u = omega / theta;
    let (sn, cs) = theta.sin_cos();
    (s * cs + u.cross(s) * sn + u * (dot(u, s) * (1.0 - cs))).normalized()
}

/// Advance unit spins `spins` by one step `dt_fs` using the norm-preserving
/// semi-implicit midpoint (Depondt–Mertens 2009) Landau–Lifshitz–Gilbert (LLG)
/// integrator:
/// `ds_i/dt = -(γ / (1 + α²)) [s_i × B_eff + α s_i × (s_i × B_eff)]`.
pub fn step_llg(
    ham: &SpinHamiltonian,
    spins: &mut [Vec3],
    dt_fs: f64,
    gilbert_alpha: f64,
) -> Result<f64> {
    if !(dt_fs > 0.0) || gilbert_alpha < 0.0 {
        return Err(FastAtomsError::dynamics(
            "llg: require dt_fs > 0 and gilbert_alpha >= 0",
        ));
    }
    let pre = GAMMA_E_RAD_PER_T_FS / (1.0 + gilbert_alpha * gilbert_alpha);

    // Predictor half-step
    let (_, b0) = ham.effective_fields_t(spins)?;
    let mut mid = Vec::with_capacity(spins.len());
    for i in 0..spins.len() {
        // ds/dt = -pre * [s × B + α s × (s × B)] = omega × s  with  omega = +pre * (B + α (s × B))
        let omega = (b0[i] + spins[i].cross(b0[i]) * gilbert_alpha) * pre;
        mid.push(rodrigues_rotate_vec(spins[i], omega * (0.5 * dt_fs)));
    }

    // Corrector full-step using midpoint effective field (2nd-order symplectic for α=0)
    let (energy, b_mid) = ham.effective_fields_t(&mid)?;
    for i in 0..spins.len() {
        let omega = (b_mid[i] + mid[i].cross(b_mid[i]) * gilbert_alpha) * pre;
        spins[i] = rodrigues_rotate_vec(spins[i], omega * dt_fs);
    }
    Ok(energy)
}

// ---------------------------------------------------------------------------
// Geodesic Nudged Elastic Band (GNEB) on (S^2)^N (Bessarab et al. 2015)
// ---------------------------------------------------------------------------

/// Geodesic great-circle distance `arccos(s1 · s2)` on `S^2`, summed in
/// Euclidean norm over all `N` spins: `L = sqrt(Σ_i θ_i^2)`.
pub fn geodesic_distance(a: &[Vec3], b: &[Vec3]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&u, &v)| {
            let theta = dot(u.normalized(), v.normalized()).clamp(-1.0, 1.0).acos();
            theta * theta
        })
        .sum::<f64>()
        .sqrt()
}

/// Great-circle SLERP interpolation between two unit-spin configurations.
pub fn geodesic_interpolate(initial: &[Vec3], final_spins: &[Vec3], n_images: usize) -> Result<Vec<Vec<Vec3>>> {
    if n_images < 3 || initial.len() != final_spins.len() || initial.is_empty() {
        return Err(FastAtomsError::neb(
            "gneb: need n_images >= 3 and matching non-empty spin configurations",
        ));
    }
    let mut band = Vec::with_capacity(n_images);
    for img in 0..n_images {
        let t = (img as f64) / ((n_images - 1) as f64);
        let mut frame = Vec::with_capacity(initial.len());
        for (&s0, &s1) in initial.iter().zip(final_spins.iter()) {
            let u = s0.normalized();
            let v = s1.normalized();
            let cos_th = dot(u, v).clamp(-1.0, 1.0);
            let th = cos_th.acos();
            let s = if th < 1e-8 {
                (u * (1.0 - t) + v * t).normalized()
            } else if (std::f64::consts::PI - th).abs() < 1e-6 {
                // Antipodal spins: pick deterministic orthogonal great-circle axis
                let perp = if u.x.abs() < 0.9 {
                    u.cross(Vec3::new(1.0, 0.0, 0.0)).normalized()
                } else {
                    u.cross(Vec3::new(0.0, 1.0, 0.0)).normalized()
                };
                rodrigues_rotate_vec(u, perp * (t * std::f64::consts::PI))
            } else {
                let sin_th = th.sin();
                (u * (((1.0 - t) * th).sin() / sin_th) + v * ((t * th).sin() / sin_th))
                    .normalized()
            };
            frame.push(s);
        }
        band.push(frame);
    }
    Ok(band)
}

/// Geodesic NEB result on the spin manifold `(S^2)^N`.
#[derive(Clone, Debug)]
pub struct GnebResult {
    pub images: Vec<Vec<Vec3>>,
    pub energies_ev: Vec<f64>,
    pub reaction_coords: Vec<f64>,
    pub forward_barrier_ev: f64,
    pub reverse_barrier_ev: f64,
    pub max_force_ev: f64,
    pub steps: usize,
    pub converged: bool,
}

/// Run Geodesic Nudged Elastic Band (Bessarab et al. 2015) on `(S^2)^N` using
/// tangent-space projection and climbing-image velocity-damped dynamics.
pub fn run_gneb(
    ham: &SpinHamiltonian,
    initial: &[Vec3],
    final_spins: &[Vec3],
    n_images: usize,
    spring_ev: f64,
    climbing: bool,
    fmax_ev: f64,
    max_steps: usize,
) -> Result<GnebResult> {
    let mut images = geodesic_interpolate(initial, final_spins, n_images)?;
    let n = initial.len();
    let step_size = 0.05;
    let mut steps_done = 0usize;
    let mut max_f = f64::INFINITY;
    let mut energies = vec![0.0; n_images];

    // Tangent vector from spin `s` along great circle toward `target`
    let geo_tan = |s: Vec3, target: Vec3| -> Vec3 {
        let proj = target - s * dot(s, target);
        let pn = proj.norm();
        if pn < 1e-12 {
            Vec3::default()
        } else {
            let th = dot(s, target).clamp(-1.0, 1.0).acos();
            (proj / pn) * th
        }
    };

    for step in 0..max_steps {
        steps_done = step + 1;
        let mut h_all = Vec::with_capacity(n_images);
        for k in 0..n_images {
            let (e, h) = ham.energy_and_fields(&images[k])?;
            energies[k] = e;
            h_all.push(h);
        }
        let highest = (1..n_images - 1)
            .max_by(|&a, &b| energies[a].total_cmp(&energies[b]))
            .unwrap_or(1);

        max_f = 0.0;
        let mut updates = vec![vec![Vec3::default(); n]; n_images];

        for k in 1..(n_images - 1) {
            // Compute local path tangent in the tangent space T_{images[k]} (S^2)^N
            let mut tau = vec![Vec3::default(); n];
            let mut tau_norm2 = 0.0;
            for i in 0..n {
                let fwd = geo_tan(images[k][i], images[k + 1][i]);
                let bwd = -geo_tan(images[k][i], images[k - 1][i]);
                let t_i = if energies[k + 1] > energies[k] && energies[k] > energies[k - 1] {
                    fwd
                } else if energies[k + 1] < energies[k] && energies[k] < energies[k - 1] {
                    bwd
                } else {
                    fwd + bwd
                };
                // Project strictly onto tangent plane perpendicular to s_i
                let t_perp = t_i - images[k][i] * dot(images[k][i], t_i);
                tau_norm2 += t_perp.norm2();
                tau[i] = t_perp;
            }
            let tau_norm = tau_norm2.sqrt();
            if tau_norm > 1e-14 {
                for t in &mut tau {
                    *t /= tau_norm;
                }
            }

            // Tangent-plane physical force F_i = H_i - (H_i · s_i) s_i
            let mut f_tan = vec![Vec3::default(); n];
            let mut f_dot_tau = 0.0;
            for i in 0..n {
                let h = h_all[k][i];
                let s = images[k][i];
                f_tan[i] = h - s * dot(h, s);
                f_dot_tau += dot(f_tan[i], tau[i]);
            }

            let d_fwd = geodesic_distance(&images[k], &images[k + 1]);
            let d_bwd = geodesic_distance(&images[k - 1], &images[k]);
            let f_spring = spring_ev * (d_fwd - d_bwd);

            for i in 0..n {
                let f_eff = if climbing && k == highest {
                    f_tan[i] - tau[i] * (2.0 * f_dot_tau)
                } else {
                    f_tan[i] + tau[i] * (f_spring - f_dot_tau)
                };
                max_f = max_f.max(f_eff.norm());
                updates[k][i] = f_eff;
            }
        }

        if max_f <= fmax_ev {
            break;
        }

        // Exponential-map retraction on S^2: rotate s_i along tangent vector step * F_eff
        for k in 1..(n_images - 1) {
            for i in 0..n {
                let f = updates[k][i];
                let fnm = f.norm();
                if fnm > 1e-15 {
                    let angle = (step_size * fnm).min(0.15);
                    let axis = images[k][i].cross(f / fnm);
                    images[k][i] = rodrigues_rotate_vec(images[k][i], axis * angle);
                }
            }
        }
    }

    for k in 0..n_images {
        energies[k] = ham.energy_and_fields(&images[k])?.0;
    }
    let mut rc = vec![0.0; n_images];
    for k in 1..n_images {
        rc[k] = rc[k - 1] + geodesic_distance(&images[k - 1], &images[k]);
    }
    let e_max = energies.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Ok(GnebResult {
        forward_barrier_ev: e_max - energies[0],
        reverse_barrier_ev: e_max - *energies.last().unwrap(),
        images,
        energies_ev: energies,
        reaction_coords: rc,
        max_force_ev: max_f,
        steps: steps_done,
        converged: max_f <= fmax_ev,
    })
}

// ---------------------------------------------------------------------------
// Coupled Spin-Lattice Dynamics (SLD) — Suzuki–Trotter Velocity Verlet + LLG
// ---------------------------------------------------------------------------

/// Distance-dependent Heisenberg exchange bond `J(r) = J_0 * exp(-alpha * (r - r_0))`
/// contributing `E_spin = -J(r_ij) (s_i · s_j)` and spin-lattice coupling force
/// `F_i^spin = -∇_{r_i} E_spin = -J'(r_ij) (s_i · s_j) r̂_ij = +alpha * J(r_ij) (s_i · s_j) r̂_ij`
/// (Wait: with `r_ij = r_j - r_i`, `∂r/∂r_i = -r̂_ij`, so `-∂(-J(r) s_i·s_j)/∂r_i = -J'(r) (s_i·s_j) r̂_ij`,
/// which for ferromagnetic `J>0, s_i·s_j>0, J'<0` pulls `i` toward `j`!).
#[derive(Clone, Copy, Debug)]
pub struct SpinLatticeBond {
    pub i: usize,
    pub j: usize,
    pub j0_ev: f64,
    pub alpha_inv_a: f64,
    pub r0_a: f64,
}

/// Configuration for coupled Spin-Lattice Dynamics (SLD).
#[derive(Clone, Debug)]
pub struct SldConfig {
    pub timestep_fs: f64,
    pub steps: usize,
    pub gilbert_damping: f64,
    pub spin_substeps: usize,
    pub external_field_t: Vec3,
    pub anisotropy_axis: Vec3,
    pub anisotropy_ev: Vec<f64>,
}

impl Default for SldConfig {
    fn default() -> Self {
        Self {
            timestep_fs: 0.5,
            steps: 100,
            gilbert_damping: 0.0,
            spin_substeps: 4,
            external_field_t: Vec3::default(),
            anisotropy_axis: Vec3::new(0.0, 0.0, 1.0),
            anisotropy_ev: Vec::new(),
        }
    }
}

/// Trajectory summary of a coupled Spin-Lattice Dynamics run.
#[derive(Clone, Debug)]
pub struct SldResult {
    pub steps: usize,
    pub times_fs: Vec<f64>,
    pub lattice_potential_ev: Vec<f64>,
    pub lattice_kinetic_ev: Vec<f64>,
    pub spin_energy_ev: Vec<f64>,
    pub total_energy_ev: Vec<f64>,
    pub final_spins: Vec<Vec3>,
}

/// Evaluate distance-dependent spin Hamiltonian, spin energy, and atomic spin-lattice forces.
fn build_spin_ham_and_forces(
    atoms: &crate::core::atoms::Atoms,
    spins: &[Vec3],
    moments_mu_b: &[f64],
    bonds: &[SpinLatticeBond],
    cfg: &SldConfig,
) -> Result<(SpinHamiltonian, f64, Vec<f64>)> {
    let n = atoms.size();
    let mut ham = SpinHamiltonian::new(n, moments_mu_b.to_vec())?;
    ham.external_field_t = cfg.external_field_t;
    ham.anisotropy_axis = cfg.anisotropy_axis;
    if cfg.anisotropy_ev.len() == n {
        ham.anisotropy_ev = cfg.anisotropy_ev.clone();
    }

    let pbc = atoms.pbc();
    let periodic = (pbc[0] || pbc[1] || pbc[2]) && atoms.cell().is_invertible();
    let mut spin_forces = vec![0.0; 3 * n];

    for b in bonds {
        let mut rij = atoms.position(b.j) - atoms.position(b.i);
        if periodic {
            rij = atoms.cell().minimum_image(rij);
        }
        let r = rij.norm();
        if r < 1e-12 {
            continue;
        }
        let j_r = b.j0_ev * (-b.alpha_inv_a * (r - b.r0_a)).exp();
        let dj_dr = -b.alpha_inv_a * j_r;
        ham.pairs.push(ExchangePair {
            i: b.i,
            j: b.j,
            j_ev: j_r,
            dmi_ev: Vec3::default(),
        });

        // E_pair = -J(r) (s_i · s_j).
        // F_i = -∂E/∂r_i = +J'(r) (s_i · s_j) ∂r/∂r_i = -J'(r) (s_i · s_j) (r_j - r_i) / r.
        let sdot = dot(spins[b.i], spins[b.j]);
        let coeff = -dj_dr * sdot / r;
        let fx = coeff * rij.x;
        let fy = coeff * rij.y;
        let fz = coeff * rij.z;
        spin_forces[3 * b.i] += fx;
        spin_forces[3 * b.i + 1] += fy;
        spin_forces[3 * b.i + 2] += fz;
        spin_forces[3 * b.j] -= fx;
        spin_forces[3 * b.j + 1] -= fy;
        spin_forces[3 * b.j + 2] -= fz;
    }

    let (e_spin, _) = ham.energy_and_fields(spins)?;
    Ok((ham, e_spin, spin_forces))
}

/// Run symplectic Suzuki–Trotter coupled **Spin-Lattice Dynamics (SLD)**:
///   `S(dt/2) -> Kick(dt/2) -> Drift(dt) -> Kick(dt/2) -> S(dt/2)`
/// updating atomic positions, velocities, and `atoms.magmoms` simultaneously.
pub fn run_coupled_spin_lattice_dynamics(
    atoms: &mut crate::core::atoms::Atoms,
    bonds: &[SpinLatticeBond],
    cfg: &SldConfig,
) -> Result<SldResult> {
    if !atoms.has_calculator() {
        return Err(FastAtomsError::dynamics(
            "sld: atoms must have an attached calculator for lattice forces",
        ));
    }
    let n = atoms.size();
    let masses = atoms.masses().to_vec();
    let dt = cfg.timestep_fs * crate::core::units::fs;
    let half_dt = 0.5 * dt;
    let sub = cfg.spin_substeps.max(1);
    let sub_dt_fs = (0.5 * cfg.timestep_fs) / (sub as f64);

    // Extract initial spin magnitudes and unit directions from atoms.magmoms
    let mut moments_mu_b = vec![1.0; n];
    let mut spins = vec![Vec3::new(0.0, 0.0, 1.0); n];
    match atoms.magmoms() {
        crate::core::atoms::MagneticMoments::None => {}
        crate::core::atoms::MagneticMoments::Collinear(m) => {
            for i in 0..n {
                moments_mu_b[i] = m[i].abs().max(1e-6);
                spins[i] = Vec3::new(0.0, 0.0, if m[i] >= 0.0 { 1.0 } else { -1.0 });
            }
        }
        crate::core::atoms::MagneticMoments::NonCollinear(v) => {
            for i in 0..n {
                let mag = v[i].norm();
                if mag > 1e-8 {
                    moments_mu_b[i] = mag;
                    spins[i] = v[i] / mag;
                }
            }
        }
    }

    let mut times_fs = Vec::with_capacity(cfg.steps + 1);
    let mut e_lat_pot = Vec::with_capacity(cfg.steps + 1);
    let mut e_lat_kin = Vec::with_capacity(cfg.steps + 1);
    let mut e_spin_hist = Vec::with_capacity(cfg.steps + 1);
    let mut e_tot_hist = Vec::with_capacity(cfg.steps + 1);

    let mut f_lat = atoms.get_forces()?;
    let mut epot = atoms.get_potential_energy(false)?;
    let (mut ham, mut espin, _) =
        build_spin_ham_and_forces(atoms, &spins, &moments_mu_b, bonds, cfg)?;
    let ekin0 = atoms.kinetic_energy();
    times_fs.push(0.0);
    e_lat_pot.push(epot);
    e_lat_kin.push(ekin0);
    e_spin_hist.push(espin);
    e_tot_hist.push(epot + ekin0 + espin);

    for step in 1..=cfg.steps {
        // 1. Half spin precession S(dt/2)
        for _ in 0..sub {
            step_llg(&ham, &mut spins, sub_dt_fs, cfg.gilbert_damping)?;
        }
        // Recompute spin-lattice forces at updated spins before velocity kick
        let (_, _, f_spin) =
            build_spin_ham_and_forces(atoms, &spins, &moments_mu_b, bonds, cfg)?;

        // 2. Half velocity kick with total force F_lat + F_spin
        let mut vel = atoms.velocities();
        for i in 0..n {
            let inv_m = 1.0 / masses[i];
            for a in 0..3 {
                vel[3 * i + a] += half_dt * (f_lat[3 * i + a] + f_spin[3 * i + a]) * inv_m;
            }
        }

        // 3. Full position drift r(t + dt)
        let mut pos = atoms.positions().to_vec();
        for k in 0..3 * n {
            pos[k] += dt * vel[k];
        }
        atoms.set_positions(&pos)?;

        // 4. Re-evaluate lattice forces & distance-dependent spin forces at r(t + dt)
        epot = atoms.get_potential_energy(false)?;
        f_lat = atoms.get_forces()?;
        let (ham_new, _, f_spin_new) =
            build_spin_ham_and_forces(atoms, &spins, &moments_mu_b, bonds, cfg)?;
        ham = ham_new;

        // 5. Second half velocity kick
        for i in 0..n {
            let inv_m = 1.0 / masses[i];
            for a in 0..3 {
                vel[3 * i + a] += half_dt * (f_lat[3 * i + a] + f_spin_new[3 * i + a]) * inv_m;
            }
        }
        atoms.set_velocities(&vel)?;

        // 6. Second half spin precession S(dt/2)
        for _ in 0..sub {
            step_llg(&ham, &mut spins, sub_dt_fs, cfg.gilbert_damping)?;
        }
        espin = ham.energy_and_fields(&spins)?.0;
        let ekin = atoms.kinetic_energy();

        times_fs.push((step as f64) * cfg.timestep_fs);
        e_lat_pot.push(epot);
        e_lat_kin.push(ekin);
        e_spin_hist.push(espin);
        e_tot_hist.push(epot + ekin + espin);
    }

    // Write evolved magnetic moments back onto atoms
    let final_m: Vec<Vec3> = spins
        .iter()
        .zip(moments_mu_b.iter())
        .map(|(&s, &m)| s * m)
        .collect();
    atoms.set_magmoms(crate::core::atoms::MagneticMoments::NonCollinear(final_m))?;

    Ok(SldResult {
        steps: cfg.steps,
        times_fs,
        lattice_potential_ev: e_lat_pot,
        lattice_kinetic_ev: e_lat_kin,
        spin_energy_ev: e_spin_hist,
        total_energy_ev: e_tot_hist,
        final_spins: spins,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coupled_sld_conserves_total_spin_plus_lattice_energy_at_zero_damping() {
        use crate::calculators::registry::make_calculator_from_spec;
        use crate::core::atoms::{Atoms, MagneticMoments};
        use crate::core::cell::Cell;
        use crate::io::parameters::{CalculatorParameters, Value};

        let mut atoms = Atoms::from_symbols(
            &["Fe".into(), "Fe".into()],
            vec![0.0, 0.0, 0.0, 2.7, 0.0, 0.0],
            Cell::cubic(15.0),
        )
        .unwrap();
        atoms.set_pbc([true, true, true]);
        atoms
            .set_magmoms(MagneticMoments::NonCollinear(vec![
                Vec3::new(0.6, 0.0, 0.8) * 2.2,
                Vec3::new(-0.4, 0.5, 0.76811457) * 2.2,
            ]))
            .unwrap();
        let calc = make_calculator_from_spec(&CalculatorParameters {
            name: "lennard_jones".to_string(),
            parameters: Value::Map(vec![
                ("epsilon".to_string(), Value::Float(0.1)),
                ("sigma".to_string(), Value::Float(2.3)),
                ("cutoff".to_string(), Value::Float(6.0)),
            ]),
            ..Default::default()
        })
        .unwrap();
        atoms.set_calculator(Some(calc));

        let bonds = vec![SpinLatticeBond {
            i: 0,
            j: 1,
            j0_ev: 0.08,
            alpha_inv_a: 1.5,
            r0_a: 2.6,
        }];
        let cfg = SldConfig {
            timestep_fs: 0.5,
            steps: 120,
            gilbert_damping: 0.0,
            spin_substeps: 8,
            external_field_t: Vec3::new(0.0, 0.0, 5.0),
            ..Default::default()
        };
        let res = run_coupled_spin_lattice_dynamics(&mut atoms, &bonds, &cfg).unwrap();
        let e0 = res.total_energy_ev[0];
        let max_drift = res
            .total_energy_ev
            .iter()
            .map(|&e| (e - e0).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_drift < 5e-4,
            "coupled SLD energy drift too large: max_drift={} eV (e0={})",
            max_drift,
            e0
        );
        // Verify spins actually precessed and lattice actually moved
        assert!(res.lattice_kinetic_ev.iter().copied().fold(0.0f64, f64::max) > 1e-4);
    }

    #[test]
    fn llg_preserves_spin_norm_energy_at_zero_damping_and_relaxes_with_damping() {
        let mut ham = SpinHamiltonian::new(1, vec![2.0]).unwrap();
        ham.external_field_t = Vec3::new(0.0, 0.0, 10.0);

        // Undamped Larmor precession (alpha = 0): energy & |s| conserved!
        let mut spins = vec![Vec3::new(1.0, 0.0, 1.0).normalized()];
        let e0 = ham.energy_and_fields(&spins).unwrap().0;
        for _ in 0..200 {
            step_llg(&ham, &mut spins, 5.0, 0.0).unwrap();
        }
        let e1 = ham.energy_and_fields(&spins).unwrap().0;
        assert!((spins[0].norm() - 1.0).abs() < 1e-13);
        assert!((e1 - e0).abs() < 1e-11, "undamped LLG energy drifted: {} vs {}", e0, e1);

        // Damped relaxation (alpha = 0.5): aligns parallel to +z external field
        for _ in 0..2000 {
            step_llg(&ham, &mut spins, 5.0, 0.5).unwrap();
        }
        assert!((spins[0].norm() - 1.0).abs() < 1e-13);
        assert!(spins[0].z > 0.99, "damped LLG did not align with +z: {:?}", spins[0]);
    }

    #[test]
    fn gneb_recovers_exact_stoner_wohlfarth_anisotropy_barrier() {
        // Single macrospin reversing from +z to -z with uniaxial anisotropy K = 0.05 eV:
        // exact saddle is in the xy-plane (theta = pi/2) with barrier ΔE = K = 0.05 eV!
        let k_ev = 0.05;
        let mut ham = SpinHamiltonian::new(1, vec![2.0]).unwrap();
        ham.anisotropy_ev = vec![k_ev];
        ham.anisotropy_axis = Vec3::new(0.0, 0.0, 1.0);

        let init = vec![Vec3::new(0.0, 0.0, 1.0)];
        let fin = vec![Vec3::new(0.0, 0.0, -1.0)];
        let res = run_gneb(&ham, &init, &fin, 7, 0.1, true, 1e-5, 1000).unwrap();
        assert!(res.converged, "GNEB did not converge: max_f={}", res.max_force_ev);
        assert!(
            (res.forward_barrier_ev - k_ev).abs() < 1e-6,
            "expected Stoner-Wohlfarth barrier {}, got {}",
            k_ev,
            res.forward_barrier_ev
        );
    }
}
