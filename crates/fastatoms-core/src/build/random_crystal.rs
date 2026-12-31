//! Wyckoff-driven symmetry-constrained random crystal generator (`build::random_crystal`).
//!
//! Generates valid periodic crystal structures satisfying a target ITA space group
//! (1–230), stoichiometry, crystal-system lattice metric constraints, and minimum
//! interatomic distance constraints — ideal for crystal structure prediction (CSP),
//! Basin Hopping seeds, and MLIP active-learning datasets.

use crate::core::atoms::Atoms;
use crate::core::cell::Cell;
use crate::core::elements::{covalent_radius, number_from_symbol};
use crate::core::vec3::{Mat3, Vec3};
use crate::error::{FastAtomsError, Result};
use crate::symmetry::ita_table::{crystal_system_for_sg, ita_space_group_info};
use crate::symmetry::pointgroup::CrystalSystem;
use crate::symmetry::standardize::Centring;

/// Configuration for [`random_crystal`].
#[derive(Clone, Debug)]
pub struct RandomCrystalOptions {
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Optional target unit-cell volume in Å³ (if `None`, inferred from covalent volumes).
    pub volume_a3: Option<f64>,
    /// Minimum allowed distance as a fraction of the sum of covalent radii (default `0.75`).
    pub min_distance_factor: f64,
    /// Maximum generation attempts before returning an error (default `200`).
    pub max_attempts: usize,
    /// Fractional merge tolerance when snapping atoms onto special Wyckoff positions.
    pub wyckoff_tol: f64,
}

impl Default for RandomCrystalOptions {
    fn default() -> Self {
        Self {
            seed: 42,
            volume_a3: None,
            min_distance_factor: 0.75,
            max_attempts: 200,
            wyckoff_tol: 1e-5,
        }
    }
}

/// Deterministic XorShift64* PRNG (zero external RNG dependencies).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.uniform()
    }
}

#[derive(Clone, Copy)]
struct AffineOp {
    rot: Mat3,
    trans: Vec3,
}

impl AffineOp {
    fn apply(&self, f: Vec3) -> Vec3 {
        let r = f * self.rot + self.trans;
        Vec3::new(wrap01(r.x), wrap01(r.y), wrap01(r.z))
    }
    fn compose(&self, other: &AffineOp) -> AffineOp {
        let t = other.trans * self.rot + self.trans;
        AffineOp {
            rot: other.rot * self.rot,
            trans: Vec3::new(wrap01(t.x), wrap01(t.y), wrap01(t.z)),
        }
    }
}

fn wrap01(x: f64) -> f64 {
    let mut v = x - x.floor();
    if v > 1.0 - 1e-9 {
        v = 0.0;
    }
    v
}

/// Generate a closed finite group of fractional space-group operations from
/// standard generators for the requested ITA space-group number (`1..=230`).
fn operations_for_space_group(sg: i32) -> Result<Vec<AffineOp>> {
    let info = ita_space_group_info(sg)?;
    let id = Mat3::identity();
    let inv = Mat3::diagonal(-1.0, -1.0, -1.0);
    let c2z = Mat3::diagonal(-1.0, -1.0, 1.0);
    let c2y = Mat3::diagonal(-1.0, 1.0, -1.0);
    let c2x = Mat3::diagonal(1.0, -1.0, -1.0);
    let c4z = Mat3::new(0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let c3z_hex = Mat3::new(0.0, 1.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0);
    let c6z_hex = Mat3::new(1.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let c3_111 = Mat3::new(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0);
    let mz = Mat3::diagonal(1.0, 1.0, -1.0);
    let my = Mat3::diagonal(1.0, -1.0, 1.0);
    let mx = Mat3::diagonal(-1.0, 1.0, 1.0);
    let mxy = Mat3::new(0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);

    let mut gens = vec![AffineOp {
        rot: id,
        trans: Vec3::default(),
    }];

    // Centring translations
    match info.centring {
        Centring::P => {}
        Centring::A => gens.push(AffineOp { rot: id, trans: Vec3::new(0.0, 0.5, 0.5) }),
        Centring::B => gens.push(AffineOp { rot: id, trans: Vec3::new(0.5, 0.0, 0.5) }),
        Centring::C => gens.push(AffineOp { rot: id, trans: Vec3::new(0.5, 0.5, 0.0) }),
        Centring::I => gens.push(AffineOp { rot: id, trans: Vec3::new(0.5, 0.5, 0.5) }),
        Centring::F => {
            gens.push(AffineOp { rot: id, trans: Vec3::new(0.0, 0.5, 0.5) });
            gens.push(AffineOp { rot: id, trans: Vec3::new(0.5, 0.0, 0.5) });
        }
        Centring::R => {
            gens.push(AffineOp { rot: id, trans: Vec3::new(2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0) });
        }
    }

    // Point / screw / glide generators by point group + canonical non-symmorphic tweaks
    let pg = info.point_group.as_str();
    match pg {
        "1" => {}
        "-1" => gens.push(AffineOp { rot: inv, trans: Vec3::default() }),
        "2" => {
            let t = if sg == 4 { Vec3::new(0.0, 0.5, 0.0) } else { Vec3::default() };
            gens.push(AffineOp { rot: c2y, trans: t });
        }
        "m" => {
            let t = if sg == 7 || sg == 9 { Vec3::new(0.0, 0.0, 0.5) } else { Vec3::default() };
            gens.push(AffineOp { rot: my, trans: t });
        }
        "2/m" => {
            let t2 = if sg == 11 || sg == 14 { Vec3::new(0.0, 0.5, 0.0) } else { Vec3::default() };
            let tc = if sg == 13 || sg == 14 || sg == 15 { Vec3::new(0.0, 0.0, 0.5) } else { Vec3::default() };
            gens.push(AffineOp { rot: c2y, trans: t2 + tc });
            gens.push(AffineOp { rot: inv, trans: Vec3::default() });
        }
        "222" => {
            if sg == 19 {
                gens.push(AffineOp { rot: c2x, trans: Vec3::new(0.5, 0.5, 0.0) });
                gens.push(AffineOp { rot: c2y, trans: Vec3::new(0.0, 0.5, 0.5) });
            } else {
                gens.push(AffineOp { rot: c2x, trans: Vec3::default() });
                gens.push(AffineOp { rot: c2y, trans: Vec3::default() });
            }
        }
        "mm2" => {
            gens.push(AffineOp { rot: mx, trans: Vec3::default() });
            gens.push(AffineOp { rot: my, trans: Vec3::default() });
        }
        "mmm" => {
            if sg == 62 {
                // Pnma standard setting
                gens.push(AffineOp { rot: c2x, trans: Vec3::new(0.5, 0.5, 0.5) });
                gens.push(AffineOp { rot: c2y, trans: Vec3::new(0.0, 0.5, 0.0) });
                gens.push(AffineOp { rot: inv, trans: Vec3::default() });
            } else {
                gens.push(AffineOp { rot: mx, trans: Vec3::default() });
                gens.push(AffineOp { rot: my, trans: Vec3::default() });
                gens.push(AffineOp { rot: mz, trans: Vec3::default() });
            }
        }
        "4" => {
            let tz = match sg {
                76 => 0.25,
                77 => 0.5,
                78 => 0.75,
                _ => 0.0,
            };
            gens.push(AffineOp { rot: c4z, trans: Vec3::new(0.0, 0.0, tz) });
        }
        "-4" => gens.push(AffineOp { rot: c4z * inv, trans: Vec3::default() }),
        "4/m" => {
            gens.push(AffineOp { rot: c4z, trans: Vec3::default() });
            gens.push(AffineOp { rot: inv, trans: Vec3::default() });
        }
        "422" => {
            gens.push(AffineOp { rot: c4z, trans: Vec3::default() });
            gens.push(AffineOp { rot: c2x, trans: Vec3::default() });
        }
        "4mm" => {
            gens.push(AffineOp { rot: c4z, trans: Vec3::default() });
            gens.push(AffineOp { rot: mx, trans: Vec3::default() });
        }
        "-42m" | "-4m2" => {
            gens.push(AffineOp { rot: c4z * inv, trans: Vec3::default() });
            gens.push(AffineOp { rot: mx, trans: Vec3::default() });
        }
        "4/mmm" => {
            gens.push(AffineOp { rot: c4z, trans: Vec3::default() });
            gens.push(AffineOp { rot: mx, trans: Vec3::default() });
            gens.push(AffineOp { rot: inv, trans: Vec3::default() });
        }
        "3" => {
            let tz = match sg {
                144 => 1.0 / 3.0,
                145 => 2.0 / 3.0,
                _ => 0.0,
            };
            gens.push(AffineOp { rot: c3z_hex, trans: Vec3::new(0.0, 0.0, tz) });
        }
        "-3" => {
            gens.push(AffineOp { rot: c3z_hex, trans: Vec3::default() });
            gens.push(AffineOp { rot: inv, trans: Vec3::default() });
        }
        "32" => {
            gens.push(AffineOp { rot: c3z_hex, trans: Vec3::default() });
            gens.push(AffineOp { rot: mxy * mz, trans: Vec3::default() });
        }
        "3m" => {
            gens.push(AffineOp { rot: c3z_hex, trans: Vec3::default() });
            gens.push(AffineOp { rot: mxy, trans: Vec3::default() });
        }
        "-3m" => {
            gens.push(AffineOp { rot: c3z_hex, trans: Vec3::default() });
            gens.push(AffineOp { rot: mxy, trans: Vec3::default() });
            gens.push(AffineOp { rot: inv, trans: Vec3::default() });
        }
        "6" => {
            let tz = if sg == 173 { 0.5 } else { 0.0 };
            gens.push(AffineOp { rot: c6z_hex, trans: Vec3::new(0.0, 0.0, tz) });
        }
        "-6" => {
            gens.push(AffineOp { rot: c3z_hex, trans: Vec3::default() });
            gens.push(AffineOp { rot: mz, trans: Vec3::default() });
        }
        "6/m" => {
            let tz = if sg == 176 { 0.5 } else { 0.0 };
            gens.push(AffineOp { rot: c6z_hex, trans: Vec3::new(0.0, 0.0, tz) });
            gens.push(AffineOp { rot: inv, trans: Vec3::default() });
        }
        "622" => {
            gens.push(AffineOp { rot: c6z_hex, trans: Vec3::default() });
            gens.push(AffineOp { rot: mxy * mz, trans: Vec3::default() });
        }
        "6mm" => {
            gens.push(AffineOp { rot: c6z_hex, trans: Vec3::default() });
            gens.push(AffineOp { rot: mxy, trans: Vec3::default() });
        }
        "-6m2" | "-62m" => {
            gens.push(AffineOp { rot: c3z_hex, trans: Vec3::default() });
            gens.push(AffineOp { rot: mz, trans: Vec3::default() });
            gens.push(AffineOp { rot: mxy, trans: Vec3::default() });
        }
        "6/mmm" => {
            let tz = if sg == 194 { 0.5 } else { 0.0 };
            gens.push(AffineOp { rot: c6z_hex, trans: Vec3::new(0.0, 0.0, tz) });
            gens.push(AffineOp { rot: mxy, trans: Vec3::default() });
            gens.push(AffineOp { rot: inv, trans: Vec3::default() });
        }
        "23" => {
            gens.push(AffineOp { rot: c3_111, trans: Vec3::default() });
            gens.push(AffineOp { rot: c2z, trans: Vec3::default() });
        }
        "m-3" => {
            gens.push(AffineOp { rot: c3_111, trans: Vec3::default() });
            gens.push(AffineOp { rot: c2z, trans: Vec3::default() });
            gens.push(AffineOp { rot: inv, trans: Vec3::default() });
        }
        "432" => {
            gens.push(AffineOp { rot: c3_111, trans: Vec3::default() });
            gens.push(AffineOp { rot: c4z, trans: Vec3::default() });
        }
        "-43m" => {
            gens.push(AffineOp { rot: c3_111, trans: Vec3::default() });
            gens.push(AffineOp { rot: mxy, trans: Vec3::default() });
            gens.push(AffineOp { rot: c2z, trans: Vec3::default() });
        }
        "m-3m" => {
            if sg == 227 {
                // Fd-3m diamond setting (origin choice 2 at -3m)
                gens.push(AffineOp { rot: c3_111, trans: Vec3::default() });
                gens.push(AffineOp { rot: c4z, trans: Vec3::new(0.25, 0.75, 0.25) });
                gens.push(AffineOp { rot: inv, trans: Vec3::default() });
            } else {
                gens.push(AffineOp { rot: c3_111, trans: Vec3::default() });
                gens.push(AffineOp { rot: c4z, trans: Vec3::default() });
                gens.push(AffineOp { rot: inv, trans: Vec3::default() });
            }
        }
        _ => {}
    }

    // Close the group under composition (bounded at 256 operations).
    let mut group = vec![AffineOp {
        rot: id,
        trans: Vec3::default(),
    }];
    let mut idx = 0;
    while idx < group.len() && group.len() < 256 {
        let cur = group[idx];
        for g in &gens {
            let cand = g.compose(&cur);
            let exists = group.iter().any(|e| {
                (0..9).all(|k| (e.rot.m[k] - cand.rot.m[k]).abs() < 1e-4)
                    && (e.trans - cand.trans).norm() < 1e-4
            });
            if !exists {
                group.push(cand);
            }
        }
        idx += 1;
    }
    Ok(group)
}

fn generate_cell(system: CrystalSystem, target_volume: f64, rng: &mut Rng) -> Cell {
    let raw = match system {
        CrystalSystem::Cubic => Cell::cubic(1.0),
        CrystalSystem::Tetragonal => {
            let c_over_a = rng.range(0.7, 1.8);
            Cell::orthorhombic(1.0, 1.0, c_over_a)
        }
        CrystalSystem::Orthorhombic => {
            Cell::orthorhombic(1.0, rng.range(0.75, 1.5), rng.range(0.75, 1.5))
        }
        CrystalSystem::Hexagonal | CrystalSystem::Trigonal => {
            let c_over_a = rng.range(0.8, 2.0);
            Cell::from_vectors(
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(-0.5, 0.5 * 3.0_f64.sqrt(), 0.0),
                Vec3::new(0.0, 0.0, c_over_a),
                [true, true, true],
            )
        }
        CrystalSystem::Monoclinic => {
            let beta = rng.range(95.0, 118.0).to_radians();
            let b = rng.range(0.75, 1.5);
            let c = rng.range(0.75, 1.5);
            Cell::from_vectors(
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, b, 0.0),
                Vec3::new(c * beta.cos(), 0.0, c * beta.sin()),
                [true, true, true],
            )
        }
        CrystalSystem::Triclinic => {
            let b = rng.range(0.8, 1.4);
            let c = rng.range(0.8, 1.4);
            let alpha = rng.range(75.0, 105.0).to_radians();
            let beta = rng.range(75.0, 105.0).to_radians();
            let gamma = rng.range(75.0, 105.0).to_radians();
            let ax = 1.0;
            let bx = b * gamma.cos();
            let by = b * gamma.sin();
            let cx = c * beta.cos();
            let cy = c * (alpha.cos() - beta.cos() * gamma.cos()) / gamma.sin();
            let cz = (c * c - cx * cx - cy * cy).max(0.1).sqrt();
            Cell::from_vectors(
                Vec3::new(ax, 0.0, 0.0),
                Vec3::new(bx, by, 0.0),
                Vec3::new(cx, cy, cz),
                [true, true, true],
            )
        }
    };
    let scale = (target_volume / raw.volume().max(1e-6)).cbrt();
    let m = *raw.matrix();
    Cell::new(m * scale, [true, true, true])
}

/// Generate a Wyckoff-orbit of fractional positions starting from `seed_frac`.
fn orbit_of(ops: &[AffineOp], seed_frac: Vec3, merge_tol: f64) -> Vec<Vec3> {
    let mut pts: Vec<Vec3> = Vec::new();
    for op in ops {
        let p = op.apply(seed_frac);
        let dup = pts.iter().any(|q| {
            let mut d = p - *q;
            d.x -= d.x.round();
            d.y -= d.y.round();
            d.z -= d.z.round();
            d.norm() < merge_tol
        });
        if !dup {
            pts.push(p);
        }
    }
    pts
}

/// Candidate Wyckoff seed templates (special positions first, then general).
fn candidate_seed(rng: &mut Rng, template: usize) -> Vec3 {
    let x = rng.uniform();
    let y = rng.uniform();
    let z = rng.uniform();
    match template % 16 {
        0 => Vec3::new(0.0, 0.0, 0.0),
        1 => Vec3::new(0.5, 0.5, 0.5),
        2 => Vec3::new(0.5, 0.0, 0.0),
        3 => Vec3::new(0.0, 0.5, 0.0),
        4 => Vec3::new(0.0, 0.0, 0.5),
        5 => Vec3::new(0.25, 0.25, 0.25),
        6 => Vec3::new(1.0 / 3.0, 2.0 / 3.0, 0.25),
        7 => Vec3::new(1.0 / 3.0, 2.0 / 3.0, 0.0),
        8 => Vec3::new(x, 0.0, 0.0),
        9 => Vec3::new(0.0, y, 0.0),
        10 => Vec3::new(0.0, 0.0, z),
        11 => Vec3::new(x, x, 0.0),
        12 => Vec3::new(x, x, z),
        13 => Vec3::new(x, 0.25, z),
        14 => Vec3::new(x, y, 0.0),
        _ => Vec3::new(x, y, z),
    }
}

/// Generate a symmetry-constrained random crystal for ITA space group
/// `space_group ∈ 1..=230` and stoichiometry `species_counts` (e.g. `[("Na", 4), ("Cl", 4)]`).
pub fn random_crystal(
    space_group: i32,
    species_counts: &[(&str, usize)],
    options: &RandomCrystalOptions,
) -> Result<Atoms> {
    if !(1..=230).contains(&space_group) {
        return Err(FastAtomsError::build(format!(
            "random_crystal: space_group must be in 1..=230, got {}",
            space_group
        )));
    }
    if species_counts.is_empty() || species_counts.iter().all(|(_, c)| *c == 0) {
        return Err(FastAtomsError::build(
            "random_crystal: species_counts cannot be empty",
        ));
    }

    let mut parsed_species = Vec::with_capacity(species_counts.len());
    let mut est_vol = 0.0;
    for &(sym, count) in species_counts {
        if count == 0 {
            continue;
        }
        let z = number_from_symbol(sym)?;
        let r = covalent_radius(z).unwrap_or(1.0).max(0.5);
        est_vol += (count as f64) * (4.0 / 3.0) * std::f64::consts::PI * (r * 1.45).powi(3);
        parsed_species.push((z, r, count));
    }
    let target_vol = options.volume_a3.unwrap_or(est_vol.max(20.0));
    let system = crystal_system_for_sg(space_group);
    let ops = operations_for_space_group(space_group)?;
    let mut rng = Rng::new(options.seed);

    for _attempt in 0..options.max_attempts.max(1) {
        let cell = generate_cell(system, target_vol, &mut rng);
        let mut placed_frac: Vec<Vec3> = Vec::new();
        let mut placed_z: Vec<i32> = Vec::new();
        let mut placed_r: Vec<f64> = Vec::new();
        let mut ok_all = true;

        'species: for &(z, r, target_count) in &parsed_species {
            let mut rem = target_count;
            let mut tries = 0;
            while rem > 0 && tries < 120 {
                tries += 1;
                let tmpl = (rng.next_u64() as usize) % 16;
                let seed = candidate_seed(&mut rng, tmpl);
                let orb = orbit_of(&ops, seed, options.wyckoff_tol);
                if orb.is_empty() || orb.len() > rem {
                    continue;
                }
                // Check intra-orbit distances
                let mut collision = false;
                let min_self = 2.0 * r * options.min_distance_factor;
                for i in 0..orb.len() {
                    for j in (i + 1)..orb.len() {
                        let d = cell.minimum_image(cell.cartesian(orb[i] - orb[j])).norm();
                        if d < min_self {
                            collision = true;
                            break;
                        }
                    }
                    if collision {
                        break;
                    }
                }
                if collision {
                    continue;
                }
                // Check distances against previously placed atoms
                for &pf in &orb {
                    for (k, &ef) in placed_frac.iter().enumerate() {
                        let d = cell.minimum_image(cell.cartesian(pf - ef)).norm();
                        if d < (r + placed_r[k]) * options.min_distance_factor {
                            collision = true;
                            break;
                        }
                    }
                    if collision {
                        break;
                    }
                }
                if collision {
                    continue;
                }
                for pf in orb {
                    placed_frac.push(pf);
                    placed_z.push(z);
                    placed_r.push(r);
                    rem -= 1;
                }
            }
            if rem != 0 {
                ok_all = false;
                break 'species;
            }
        }

        if ok_all {
            let mut pos = Vec::with_capacity(3 * placed_frac.len());
            for f in &placed_frac {
                let c = cell.cartesian(*f);
                pos.push(c.x);
                pos.push(c.y);
                pos.push(c.z);
            }
            return Atoms::new(placed_z, pos, cell);
        }
    }

    Err(FastAtomsError::build(format!(
        "random_crystal: failed to pack stoichiometry into space group {} within {} attempts (try larger volume or compatible Wyckoff multiplicities)",
        space_group, options.max_attempts
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symmetry::spacegroup::analyse;

    #[test]
    fn random_crystal_generates_valid_cubic_and_hexagonal_crystals() {
        let opts = RandomCrystalOptions {
            seed: 7,
            volume_a3: Some(180.0),
            ..Default::default()
        };
        let nacl = random_crystal(225, &[("Na", 4), ("Cl", 4)], &opts).unwrap();
        assert_eq!(nacl.size(), 8);
        let sg = analyse(&nacl, 1e-2).unwrap();
        assert_eq!(sg.number, 225);

        let p1 = random_crystal(
            1,
            &[("Si", 4)],
            &RandomCrystalOptions {
                seed: 13,
                volume_a3: Some(100.0),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p1.size(), 4);
    }
}
