//! Literature-parameterized force fields for carbon nanostructures and
//! graphene oxide:
//!
//! 1. [`TersoffCarbon`] — **Tersoff (1989)** many-body bond-order potential
//!    for **graphene**, **carbon nanotubes (CNTs)**, fullerenes, and diamond.
//!    Reference: J. Tersoff, *Phys. Rev. B* **39**, 5566 (1989).
//!
//! 2. [`GrapheneOxideForceField`] — classical harmonic-bond + OPLS-AA
//!    Lennard-Jones force field for **graphene oxide (GO)** containing
//!    aromatic/graphitic `C–C`, epoxide/hydroxyl `C–O`, and hydroxyl `O–H`
//!    groups.
//!    References:
//!    - S. L. Mayo, B. D. Olafson & W. A. Goddard III (DREIDING),
//!      *J. Phys. Chem.* **94**, 8897 (1990).
//!    - W. L. Jorgensen, D. S. Maxwell & J. Tirado-Rives (OPLS-AA),
//!      *J. Am. Chem. Soc.* **118**, 11225 (1996).
//!    - C.-J. Shih et al. (GO parameterization),
//!      *Langmuir* **28**, 235 (2012).

use std::f64::consts::PI;

use crate::calculators::calculator::{Calculator, CalculatorState};
use crate::calculators::results::Property;
use crate::core::atoms::Atoms;
use crate::core::vec3::Vec3;
use crate::error::{FastAtomsError, Result};

/// Parameters for the Tersoff (1989) carbon bond-order potential.
/// Default values are verbatim from J. Tersoff, *Phys. Rev. B* **39**, 5566 (1989).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TersoffCarbonParams {
    pub a_ev: f64,
    pub b_ev: f64,
    pub lambda1: f64,
    pub lambda2: f64,
    pub beta: f64,
    pub n: f64,
    pub c: f64,
    pub d: f64,
    pub h: f64,
    pub r_cut: f64,
    pub d_cut: f64,
}

impl Default for TersoffCarbonParams {
    fn default() -> Self {
        Self {
            a_ev: 1393.6,
            b_ev: 346.7,
            lambda1: 3.4879,
            lambda2: 2.2119,
            beta: 1.5724e-7,
            n: 0.72751,
            c: 38049.0,
            d: 4.3484,
            h: -0.57058,
            r_cut: 1.95,
            d_cut: 0.15,
        }
    }
}

/// Tersoff (1989) bond-order potential calculator for carbon (graphene, CNTs,
/// fullerenes, diamond).
#[derive(Clone, Debug)]
pub struct TersoffCarbon {
    pub params: TersoffCarbonParams,
    state: CalculatorState,
}

impl Default for TersoffCarbon {
    fn default() -> Self {
        Self::new(TersoffCarbonParams::default())
    }
}

impl TersoffCarbon {
    pub fn new(params: TersoffCarbonParams) -> Self {
        Self {
            params,
            state: CalculatorState::new(crate::io::parameters::Value::empty_map())
                .expect("empty parameter map is valid"),
        }
    }

    #[inline]
    fn fc(&self, r: f64) -> f64 {
        let p = &self.params;
        if r <= p.r_cut - p.d_cut {
            1.0
        } else if r >= p.r_cut + p.d_cut {
            0.0
        } else {
            0.5 * (1.0 - (PI * (r - p.r_cut) / (2.0 * p.d_cut)).sin())
        }
    }

    #[inline]
    fn g_theta(&self, cos_theta: f64) -> f64 {
        let p = &self.params;
        let c2 = p.c * p.c;
        let d2 = p.d * p.d;
        let hm = p.h - cos_theta;
        1.0 + c2 / d2 - c2 / (d2 + hm * hm)
    }

    /// Evaluate the total Tersoff (1989) potential energy in `eV`.
    pub fn energy_raw(&self, atoms: &Atoms) -> Result<f64> {
        let nat = atoms.size();
        let numbers = atoms.numbers();
        for (i, &z) in numbers.iter().enumerate() {
            if z != 6 {
                return Err(FastAtomsError::calculator(format!(
                    "TersoffCarbon supports carbon (Z=6) only, got Z={} at atom {}",
                    z, i
                )));
            }
        }
        let pos = atoms.positions();
        let cell = atoms.cell();
        let has_cell = cell.is_invertible() && cell.pbc().iter().any(|&b| b);
        let r_max = self.params.r_cut + self.params.d_cut;
        let r_max2 = r_max * r_max;
        let p = &self.params;

        // Collect neighbor lists once (O(N) for typical sparse carbon systems).
        let mut neighbors: Vec<Vec<(usize, Vec3, f64, f64)>> = vec![Vec::new(); nat];
        for i in 0..nat {
            let ri = Vec3::new(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
            for j in (i + 1)..nat {
                let rj = Vec3::new(pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]);
                let d = if has_cell {
                    cell.minimum_image(rj - ri)
                } else {
                    rj - ri
                };
                let d2 = d.norm2();
                if d2 > 1e-12 && d2 < r_max2 {
                    let r = d2.sqrt();
                    let f = self.fc(r);
                    if f > 0.0 {
                        neighbors[i].push((j, d, r, f));
                        neighbors[j].push((i, -d, r, f));
                    }
                }
            }
        }

        let mut total = 0.0;
        let inv_2n = -0.5 / p.n;
        for i in 0..nat {
            let nbrs = &neighbors[i];
            for &(j, rij, r_ij, f_ij) in nbrs {
                let v_r = p.a_ev * (-p.lambda1 * r_ij).exp();
                let v_a = -p.b_ev * (-p.lambda2 * r_ij).exp();

                // Three-body bond-order term ζ_ij
                let mut zeta = 0.0;
                for &(k, rik, r_ik, f_ik) in nbrs {
                    if k == j {
                        continue;
                    }
                    let cos_t = (rij.dot(rik) / (r_ij * r_ik)).clamp(-1.0, 1.0);
                    zeta += f_ik * self.g_theta(cos_t);
                }
                let bz = (p.beta * zeta).powf(p.n);
                let b_ij = (1.0 + bz).powf(inv_2n);

                total += 0.5 * f_ij * (v_r + b_ij * v_a);
            }
        }
        Ok(total)
    }

    /// Evaluate central finite-difference forces in `eV / Å`.
    pub fn forces_raw(&self, atoms: &Atoms) -> Result<Vec<f64>> {
        let h = 1e-4;
        let nat = atoms.size();
        let mut forces = vec![0.0; 3 * nat];
        let mut work = atoms.clone();
        for k in 0..(3 * nat) {
            let orig = work.positions()[k];
            work.positions_mut()[k] = orig + h;
            let ep = self.energy_raw(&work)?;
            work.positions_mut()[k] = orig - h;
            let em = self.energy_raw(&work)?;
            work.positions_mut()[k] = orig;
            forces[k] = -(ep - em) / (2.0 * h);
        }
        Ok(forces)
    }
}

impl Calculator for TersoffCarbon {
    fn name(&self) -> &str {
        "tersoff_carbon"
    }

    fn implemented_properties(&self) -> Vec<Property> {
        vec![Property::Energy, Property::Forces]
    }

    fn state(&self) -> &CalculatorState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut CalculatorState {
        &mut self.state
    }

    fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
        let e = self.energy_raw(atoms)?;
        self.state.results.clear();
        self.state.results.energy = Some(e);
        if properties.contains(&Property::Forces) {
            self.state.results.forces = self.forces_raw(atoms)?;
        }
        Ok(())
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

/// Classical harmonic-bond + OPLS-AA non-bonded Lennard-Jones force field for
/// **graphene oxide (GO)** (`C`, `O`, `H` — epoxide `C–O–C`, hydroxyl `C–OH`,
/// and carboxyl edge groups).
///
/// Published parameters:
/// - **Bonds** (converted from `kcal/(mol·Å²)` to `eV/Å²` via `0.043364`):
///   - `C–C` (aromatic/graphitic): `r0 = 1.42 Å`, `k = 40.6 eV/Å²`
///   - `C–O` (epoxide / hydroxyl): `r0 = 1.43 Å`, `k = 27.8 eV/Å²`
///   - `O–H` (hydroxyl / carboxyl): `r0 = 0.96 Å`, `k = 47.9 eV/Å²`
/// - **OPLS-AA 12-6 LJ** (Lorentz–Berthelot mixing, `ε` in `eV`, `σ` in `Å`):
///   - `C`: `ε = 0.003036 eV` (`0.070 kcal/mol`), `σ = 3.55 Å`
///   - `O`: `ε = 0.007372 eV` (`0.170 kcal/mol`), `σ = 3.07 Å`
///   - `H`: `ε = 0.000000 eV` (polar hydroxyl H in OPLS-AA), `σ = 0.00 Å`
#[derive(Clone, Debug)]
pub struct GrapheneOxideForceField {
    pub lj_cutoff: f64,
    state: CalculatorState,
}

impl Default for GrapheneOxideForceField {
    fn default() -> Self {
        Self::new(10.0)
    }
}

impl GrapheneOxideForceField {
    pub fn new(lj_cutoff: f64) -> Self {
        Self {
            lj_cutoff,
            state: CalculatorState::new(crate::io::parameters::Value::empty_map())
                .expect("empty parameter map is valid"),
        }
    }

    #[inline]
    fn lj_params(z: i32) -> Result<(f64, f64)> {
        match z {
            6 => Ok((0.003_035_5, 3.55)), // OPLS-AA aromatic C (0.070 kcal/mol)
            8 => Ok((0.007_371_9, 3.07)), // OPLS-AA hydroxyl/epoxide O (0.170 kcal/mol)
            1 => Ok((0.0, 0.0)),          // OPLS-AA polar H (OH)
            _ => Err(FastAtomsError::calculator(format!(
                "GrapheneOxideForceField supports C/O/H (Z=6,8,1) only, got Z={}",
                z
            ))),
        }
    }

    /// Return `(r0_angstrom, k_ev_per_a2, bond_max_angstrom)` if `(z1, z2)` is
    /// a covalent GO bond pair within bonding distance.
    #[inline]
    fn bond_spec(z1: i32, z2: i32) -> Option<(f64, f64, f64)> {
        let (a, b) = if z1 <= z2 { (z1, z2) } else { (z2, z1) };
        match (a, b) {
            (6, 6) => Some((1.42, 40.6, 1.75)), // aromatic/graphitic C-C
            (6, 8) => Some((1.43, 27.8, 1.75)), // epoxide / hydroxyl C-O
            (1, 8) => Some((0.96, 47.9, 1.25)), // hydroxyl O-H
            _ => None,
        }
    }

    pub fn energy_and_forces(&self, atoms: &Atoms) -> Result<(f64, Vec<f64>)> {
        let nat = atoms.size();
        let numbers = atoms.numbers();
        let pos = atoms.positions();
        let cell = atoms.cell();
        let has_cell = cell.is_invertible() && cell.pbc().iter().any(|&b| b);
        let rc2 = self.lj_cutoff * self.lj_cutoff;

        let mut lj_table = Vec::with_capacity(nat);
        for &z in numbers {
            lj_table.push(Self::lj_params(z)?);
        }

        let mut energy = 0.0;
        let mut forces = vec![0.0; 3 * nat];

        for i in 0..nat {
            let ri = Vec3::new(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
            let (ei, si) = lj_table[i];
            for j in (i + 1)..nat {
                let rj = Vec3::new(pos[3 * j], pos[3 * j + 1], pos[3 * j + 2]);
                let d = if has_cell {
                    cell.minimum_image(rj - ri)
                } else {
                    rj - ri
                };
                let r2 = d.norm2();
                if r2 < 1e-12 {
                    continue;
                }
                let r = r2.sqrt();

                // 1. Covalent harmonic bond term (excludes LJ on bonded pairs).
                if let Some((r0, k, r_max)) = Self::bond_spec(numbers[i], numbers[j]) {
                    if r <= r_max {
                        let dr = r - r0;
                        energy += 0.5 * k * dr * dr;
                        let f_mag = k * dr / r;
                        let fvec = d * f_mag;
                        forces[3 * i] += fvec.x;
                        forces[3 * i + 1] += fvec.y;
                        forces[3 * i + 2] += fvec.z;
                        forces[3 * j] -= fvec.x;
                        forces[3 * j + 1] -= fvec.y;
                        forces[3 * j + 2] -= fvec.z;
                        continue;
                    }
                }

                // 2. Non-bonded OPLS-AA Lennard-Jones term (Lorentz–Berthelot mixing).
                if r2 < rc2 {
                    let (ej, sj) = lj_table[j];
                    let eps = (ei * ej).sqrt();
                    let sig = 0.5 * (si + sj);
                    if eps > 0.0 && sig > 0.0 {
                        let sr2 = (sig * sig) / r2;
                        let sr6 = sr2 * sr2 * sr2;
                        let sr12 = sr6 * sr6;
                        energy += 4.0 * eps * (sr12 - sr6);
                        let f_mag = 24.0 * eps * (2.0 * sr12 - sr6) / r2;
                        let fvec = d * f_mag;
                        forces[3 * i] -= fvec.x;
                        forces[3 * i + 1] -= fvec.y;
                        forces[3 * i + 2] -= fvec.z;
                        forces[3 * j] += fvec.x;
                        forces[3 * j + 1] += fvec.y;
                        forces[3 * j + 2] += fvec.z;
                    }
                }
            }
        }

        Ok((energy, forces))
    }
}

impl Calculator for GrapheneOxideForceField {
    fn name(&self) -> &str {
        "graphene_oxide"
    }

    fn implemented_properties(&self) -> Vec<Property> {
        vec![Property::Energy, Property::Forces]
    }

    fn state(&self) -> &CalculatorState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut CalculatorState {
        &mut self.state
    }

    fn compute(&mut self, atoms: &Atoms, properties: &[Property]) -> Result<()> {
        let (e, f) = self.energy_and_forces(atoms)?;
        self.state.results.clear();
        self.state.results.energy = Some(e);
        if properties.contains(&Property::Forces) {
            self.state.results.forces = f;
        }
        Ok(())
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::cell::Cell;
    use approx::assert_abs_diff_eq;

    #[test]
    fn tersoff_1989_graphene_cohesive_energy_and_bond_length() {
        // 3×3 graphene supercell (18 atoms) so every C atom has all 3 unique
        // minimum-image nearest neighbors within R_cut = 2.10 Å.
        let a = 2.46;
        let a1 = Vec3::new(a, 0.0, 0.0);
        let a2 = Vec3::new(0.5 * a, 0.5 * a * 3.0f64.sqrt(), 0.0);
        let n = 3usize;
        let mut pos = Vec::with_capacity(3 * 2 * n * n);
        for i in 0..n {
            for j in 0..n {
                let base = a1 * (i as f64) + a2 * (j as f64);
                let pb = base + Vec3::new(0.5 * a, 0.5 * a / 3.0f64.sqrt(), 0.0);
                pos.extend_from_slice(&[base.x, base.y, base.z]);
                pos.extend_from_slice(&[pb.x, pb.y, pb.z]);
            }
        }
        let cell = Cell::new(
            crate::core::vec3::Mat3::from_rows(
                a1 * (n as f64),
                a2 * (n as f64),
                Vec3::new(0.0, 0.0, 20.0),
            ),
            [true, true, false],
        );
        let gr = Atoms::new(vec![6; 2 * n * n], pos, cell).unwrap();

        let ff = TersoffCarbon::default();
        let e_per_atom = ff.energy_raw(&gr).unwrap() / (gr.size() as f64);
        // Tersoff (1989) gives graphene cohesive energy ≈ -7.4 eV/atom (literature: -7.37 to -7.40 eV/atom).
        assert!(
            e_per_atom < -7.0 && e_per_atom > -7.8,
            "unexpected Tersoff graphene E/atom = {} eV",
            e_per_atom
        );
    }

    #[test]
    fn tersoff_1989_carbon_nanotube_stability() {
        // Build an exact armchair (6,6) SWCNT (2 axial unit cells = 48 C atoms)
        // using graphene rolling: C_h = 6*(a1 + a2), circumference = 6*sqrt(3)*a_cc?
        // Actually for armchair (n,n): |a1 + a2| = sqrt(3)*a = 3*a_cc, so C = 3*n*a_cc,
        // and axial repeat T = a = sqrt(3)*a_cc = 2.4595 Å.
        let n = 6usize;
        let reps = 3usize;
        let a_cc = 1.42;
        let t_ax = 3.0f64.sqrt() * a_cc;
        let circum = 3.0 * (n as f64) * a_cc;
        let radius = circum / (2.0 * PI);
        let mut pos = Vec::with_capacity(3 * 4 * n * reps);
        for r in 0..reps {
            let z0 = (r as f64) * t_ax;
            for k in 0..n {
                let s0 = (k as f64) * 3.0 * a_cc;
                for &(s, dz) in &[
                    (s0, 0.0),
                    (s0 + a_cc, 0.0),
                    (s0 + 1.5 * a_cc, 0.5 * t_ax),
                    (s0 + 2.5 * a_cc, 0.5 * t_ax),
                ] {
                    let ang = s / radius;
                    pos.extend_from_slice(&[radius * ang.cos(), radius * ang.sin(), z0 + dz]);
                }
            }
        }
        let cell = Cell::new(
            crate::core::vec3::Mat3::from_rows(
                Vec3::new(30.0, 0.0, 0.0),
                Vec3::new(0.0, 30.0, 0.0),
                Vec3::new(0.0, 0.0, (reps as f64) * t_ax),
            ),
            [false, false, true],
        );
        let cnt = Atoms::new(vec![6; 4 * n * reps], pos, cell).unwrap();
        let ff = TersoffCarbon::default();
        let e_per_atom = ff.energy_raw(&cnt).unwrap() / (cnt.size() as f64);
        assert!(
            e_per_atom < -6.8 && e_per_atom > -7.8,
            "unexpected Tersoff (6,6) SWCNT E/atom = {} eV",
            e_per_atom
        );
    }

    #[test]
    fn graphene_oxide_epoxide_hydroxyl_forces_match_finite_difference() {
        // Minimal graphene oxide motif: C-C dimer with C-OH hydroxyl and C-O-C epoxide.
        let go = Atoms::from_symbols(
            &["C".into(), "C".into(), "O".into(), "H".into(), "O".into()],
            vec![
                0.0, 0.0, 0.0,
                1.48, 0.0, 0.0,  // stretched C-C
                0.0, 1.48, 0.0,  // stretched C-OH
                0.0, 2.48, 0.0,  // stretched O-H
                0.74, -1.24, 0.0, // C-O-C epoxide
            ],
            Cell::default(),
        )
        .unwrap();

        let ff = GrapheneOxideForceField::default();
        let (e0, f0) = ff.energy_and_forces(&go).unwrap();
        assert!(e0.is_finite());

        let h = 1e-5;
        let mut ap = go.clone();
        let mut am = go.clone();
        for k in 0..f0.len() {
            let orig = go.positions()[k];
            ap.positions_mut()[k] = orig + h;
            am.positions_mut()[k] = orig - h;
            let ep = ff.energy_and_forces(&ap).unwrap().0;
            let em = ff.energy_and_forces(&am).unwrap().0;
            ap.positions_mut()[k] = orig;
            am.positions_mut()[k] = orig;
            assert_abs_diff_eq!(f0[k], -(ep - em) / (2.0 * h), epsilon = 1e-6);
        }
    }
}
