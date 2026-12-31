pub mod random_crystal;
pub use random_crystal::*;

pub mod bulk {
    use std::f64::consts::PI;

    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::elements::{reference_state, try_number_from_symbol};
    use crate::core::vec3::{Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};
    use crate::core::supercell::make_supercell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Lattice {
        SC,
        FCC,
        BCC,
        HCP,
        Diamond,
        RockSalt,
        ZincBlende,
        CsCl,
        Fluorite,
        Wurtzite,
        Hexagonal,
        Tetragonal,
        Orthorhombic,
        Rhombohedral,
    }

    pub fn lattice_name(lattice: Lattice) -> &'static str {
        match lattice {
            Lattice::SC => "sc",
            Lattice::FCC => "fcc",
            Lattice::BCC => "bcc",
            Lattice::HCP => "hcp",
            Lattice::Diamond => "diamond",
            Lattice::RockSalt => "rocksalt",
            Lattice::ZincBlende => "zincblende",
            Lattice::CsCl => "cscl",
            Lattice::Fluorite => "fluorite",
            Lattice::Wurtzite => "wurtzite",
            Lattice::Hexagonal => "hexagonal",
            Lattice::Tetragonal => "tetragonal",
            Lattice::Orthorhombic => "orthorhombic",
            Lattice::Rhombohedral => "rhombohedral",
        }
    }

    pub fn lattice_from_string(name: &str) -> Result<Lattice> {
        let key: String = name
            .chars()
            .filter(|c| *c != '_' && *c != '-' && *c != ' ')
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match key.as_str() {
            "sc" | "simplecubic" | "cubic" => Ok(Lattice::SC),
            "fcc" | "facecentredcubic" => Ok(Lattice::FCC),
            "bcc" | "bodycentredcubic" => Ok(Lattice::BCC),
            "hcp" => Ok(Lattice::HCP),
            "hexagonal" | "hex" => Ok(Lattice::Hexagonal),
            "diamond" | "diamondcubic" => Ok(Lattice::Diamond),
            "rocksalt" | "nacl" | "b1" => Ok(Lattice::RockSalt),
            "zincblende" | "zns" | "b3" => Ok(Lattice::ZincBlende),
            "cscl" | "b2" => Ok(Lattice::CsCl),
            "fluorite" | "caf2" | "c1" => Ok(Lattice::Fluorite),
            "wurtzite" | "b4" => Ok(Lattice::Wurtzite),
            "tetragonal" | "bct" => Ok(Lattice::Tetragonal),
            "orthorhombic" | "ortho" => Ok(Lattice::Orthorhombic),
            "rhombohedral" | "rhomb" | "trigonal" => Ok(Lattice::Rhombohedral),
            _ => Err(FastAtomsError::build(format!(
                "'{}' is not a lattice this builder knows",
                name
            ))),
        }
    }

    pub(crate) fn from_scaled(symbols: &[&str], scaled: &[f64], cell: Cell) -> Result<Atoms> {
        let syms: Vec<String> = symbols.iter().map(|s| (*s).to_string()).collect();
        let mut atoms = Atoms::from_symbols(&syms, vec![0.0; 3 * syms.len()], cell)?;
        atoms.set_scaled_positions(scaled)?;
        atoms.set_pbc([true, true, true]);
        Ok(atoms)
    }

    fn require_positive(value: f64, what: &str) -> Result<()> {
        if !(value > 0.0) {
            return Err(FastAtomsError::build(format!("{} must be positive", what)));
        }
        Ok(())
    }

    const FCC_SITES: [f64; 12] = [
        0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5, 0.0,
    ];

    pub fn sc(symbol: &str, a: f64) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        from_scaled(&[symbol], &[0.0, 0.0, 0.0], Cell::cubic(a))
    }

    pub fn fcc(symbol: &str, a: f64, cubic: bool) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if cubic {
            return from_scaled(&[symbol; 4], &FCC_SITES, Cell::cubic(a));
        }
        let cell = Cell::from_vectors(
            Vec3::new(0.0, a / 2.0, a / 2.0),
            Vec3::new(a / 2.0, 0.0, a / 2.0),
            Vec3::new(a / 2.0, a / 2.0, 0.0),
            [true, true, true],
        );
        from_scaled(&[symbol], &[0.0, 0.0, 0.0], cell)
    }

    pub fn bcc(symbol: &str, a: f64, cubic: bool) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if cubic {
            return from_scaled(
                &[symbol; 2],
                &[0.0, 0.0, 0.0, 0.5, 0.5, 0.5],
                Cell::cubic(a),
            );
        }
        let cell = Cell::from_vectors(
            Vec3::new(-a / 2.0, a / 2.0, a / 2.0),
            Vec3::new(a / 2.0, -a / 2.0, a / 2.0),
            Vec3::new(a / 2.0, a / 2.0, -a / 2.0),
            [true, true, true],
        );
        from_scaled(&[symbol], &[0.0, 0.0, 0.0], cell)
    }

    pub fn hcp(symbol: &str, a: f64, mut c: f64) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if c == 0.0 {
            c = a * (8.0f64 / 3.0).sqrt();
        }
        require_positive(c, "the c axis")?;
        let cell = Cell::from_vectors(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(-a / 2.0, a * 3.0f64.sqrt() / 2.0, 0.0),
            Vec3::new(0.0, 0.0, c),
            [true, true, true],
        );
        from_scaled(
            &[symbol, symbol],
            &[0.0, 0.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 0.5],
            cell,
        )
    }

    pub fn diamond(symbol: &str, a: f64, cubic: bool) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if cubic {
            let mut scaled = FCC_SITES.to_vec();
            for v in FCC_SITES {
                scaled.push(v + 0.25);
            }
            return from_scaled(&[symbol; 8], &scaled, Cell::cubic(a));
        }
        let cell = Cell::from_vectors(
            Vec3::new(0.0, a / 2.0, a / 2.0),
            Vec3::new(a / 2.0, 0.0, a / 2.0),
            Vec3::new(a / 2.0, a / 2.0, 0.0),
            [true, true, true],
        );
        from_scaled(&[symbol, symbol], &[0.0, 0.0, 0.0, 0.25, 0.25, 0.25], cell)
    }

    pub fn rocksalt(first: &str, second: &str, a: f64, cubic: bool) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if cubic {
            let mut scaled = Vec::with_capacity(24);
            let mut symbols = Vec::with_capacity(8);
            for k in 0..4 {
                scaled.extend_from_slice(&FCC_SITES[3 * k..3 * k + 3]);
                symbols.push(first);
            }
            for k in 0..4 {
                scaled.push(FCC_SITES[3 * k] + 0.5);
                scaled.push(FCC_SITES[3 * k + 1]);
                scaled.push(FCC_SITES[3 * k + 2]);
                symbols.push(second);
            }
            return from_scaled(&symbols, &scaled, Cell::cubic(a));
        }
        let cell = Cell::from_vectors(
            Vec3::new(0.0, a / 2.0, a / 2.0),
            Vec3::new(a / 2.0, 0.0, a / 2.0),
            Vec3::new(a / 2.0, a / 2.0, 0.0),
            [true, true, true],
        );
        from_scaled(&[first, second], &[0.0, 0.0, 0.0, 0.5, 0.5, 0.5], cell)
    }

    pub fn zincblende(first: &str, second: &str, a: f64, cubic: bool) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if cubic {
            let mut scaled = Vec::with_capacity(24);
            let mut symbols = Vec::with_capacity(8);
            for k in 0..4 {
                scaled.extend_from_slice(&FCC_SITES[3 * k..3 * k + 3]);
                symbols.push(first);
            }
            for v in FCC_SITES {
                scaled.push(v + 0.25);
            }
            for _ in 0..4 {
                symbols.push(second);
            }
            return from_scaled(&symbols, &scaled, Cell::cubic(a));
        }
        let cell = Cell::from_vectors(
            Vec3::new(0.0, a / 2.0, a / 2.0),
            Vec3::new(a / 2.0, 0.0, a / 2.0),
            Vec3::new(a / 2.0, a / 2.0, 0.0),
            [true, true, true],
        );
        from_scaled(&[first, second], &[0.0, 0.0, 0.0, 0.25, 0.25, 0.25], cell)
    }

    pub fn cscl(first: &str, second: &str, a: f64) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        from_scaled(
            &[first, second],
            &[0.0, 0.0, 0.0, 0.5, 0.5, 0.5],
            Cell::cubic(a),
        )
    }

    pub fn fluorite(first: &str, second: &str, a: f64, cubic: bool) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if cubic {
            let fcc_sites = [
                [0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5],
                [0.5, 0.0, 0.5],
                [0.5, 0.5, 0.0],
            ];
            let mut symbols = Vec::with_capacity(12);
            let mut scaled = Vec::with_capacity(36);
            for site in fcc_sites {
                symbols.push(first);
                scaled.extend_from_slice(&site);
            }
            for site in fcc_sites {
                for offset in [0.25, 0.75] {
                    symbols.push(second);
                    scaled.extend_from_slice(&[
                        site[0] + offset,
                        site[1] + offset,
                        site[2] + offset,
                    ]);
                }
            }
            return from_scaled(&symbols, &scaled, Cell::cubic(a));
        }
        let cell = Cell::from_vectors(
            Vec3::new(0.0, a / 2.0, a / 2.0),
            Vec3::new(a / 2.0, 0.0, a / 2.0),
            Vec3::new(a / 2.0, a / 2.0, 0.0),
            [true, true, true],
        );
        from_scaled(
            &[first, second, second],
            &[0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.75, 0.75, 0.75],
            cell,
        )
    }

    pub fn wurtzite(
        first: &str,
        second: &str,
        a: f64,
        mut c: f64,
        mut u: f64,
    ) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if c == 0.0 {
            c = a * (8.0f64 / 3.0).sqrt();
        }
        require_positive(c, "the c axis")?;
        if u == 0.0 {
            u = 3.0 / 8.0;
        }
        let cell = Cell::from_vectors(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(-a / 2.0, a * 3.0f64.sqrt() / 2.0, 0.0),
            Vec3::new(0.0, 0.0, c),
            [true, true, true],
        );
        from_scaled(
            &[first, first, second, second],
            &[
                0.0,
                0.0,
                0.0,
                1.0 / 3.0,
                2.0 / 3.0,
                0.5,
                0.0,
                0.0,
                u,
                1.0 / 3.0,
                2.0 / 3.0,
                0.5 + u,
            ],
            cell,
        )
    }

    pub fn hexagonal(symbol: &str, a: f64, c: f64) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        require_positive(c, "the c axis")?;
        let cell = Cell::from_vectors(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(-a / 2.0, a * 3.0f64.sqrt() / 2.0, 0.0),
            Vec3::new(0.0, 0.0, c),
            [true, true, true],
        );
        from_scaled(&[symbol], &[0.0, 0.0, 0.0], cell)
    }

    pub fn tetragonal(symbol: &str, a: f64, c: f64) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        require_positive(c, "the c axis")?;
        from_scaled(
            &[symbol],
            &[0.0, 0.0, 0.0],
            Cell::orthorhombic(a, a, c),
        )
    }

    pub fn orthorhombic(symbol: &str, a: f64, b: f64, c: f64) -> Result<Atoms> {
        require_positive(a, "the a axis")?;
        require_positive(b, "the b axis")?;
        require_positive(c, "the c axis")?;
        from_scaled(&[symbol], &[0.0, 0.0, 0.0], Cell::orthorhombic(a, b, c))
    }

    pub fn rhombohedral(symbol: &str, a: f64, alpha: f64) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if alpha <= 0.0 || alpha >= 180.0 {
            return Err(FastAtomsError::build(format!(
                "the rhombohedral angle is between 0 and 180 degrees, not {}",
                alpha
            )));
        }
        let radians = alpha * PI / 180.0;
        let cosine = radians.cos();
        let tx = ((1.0 - cosine) / 2.0).sqrt();
        let ty = ((1.0 - cosine) / 6.0).sqrt();
        let tz = ((1.0 + 2.0 * cosine) / 3.0).sqrt();
        let cell = Cell::from_vectors(
            Vec3::new(a * tx, -a * ty, a * tz),
            Vec3::new(0.0, 2.0 * a * ty, a * tz),
            Vec3::new(-a * tx, -a * ty, a * tz),
            [true, true, true],
        );
        from_scaled(&[symbol], &[0.0, 0.0, 0.0], cell)
    }

    pub fn bulk(
        symbols: &[&str],
        lattice: Lattice,
        a: f64,
        c: f64,
        cubic: bool,
    ) -> Result<Atoms> {
        let binary = matches!(
            lattice,
            Lattice::RockSalt
                | Lattice::ZincBlende
                | Lattice::CsCl
                | Lattice::Fluorite
                | Lattice::Wurtzite
        );
        if symbols.is_empty() {
            return Err(FastAtomsError::build(
                "a structure needs at least one chemical symbol",
            ));
        }
        if binary && symbols.len() != 2 {
            return Err(FastAtomsError::build(format!(
                "{} needs exactly two symbols, got {}",
                lattice_name(lattice),
                symbols.len()
            )));
        }
        if !binary && symbols.len() != 1 {
            return Err(FastAtomsError::build(format!(
                "{} needs exactly one symbol, got {}",
                lattice_name(lattice),
                symbols.len()
            )));
        }

        match lattice {
            Lattice::SC => sc(symbols[0], a),
            Lattice::FCC => fcc(symbols[0], a, cubic),
            Lattice::BCC => bcc(symbols[0], a, cubic),
            Lattice::HCP => hcp(symbols[0], a, c),
            Lattice::Diamond => diamond(symbols[0], a, cubic),
            Lattice::RockSalt => rocksalt(symbols[0], symbols[1], a, cubic),
            Lattice::ZincBlende => zincblende(symbols[0], symbols[1], a, cubic),
            Lattice::CsCl => cscl(symbols[0], symbols[1], a),
            Lattice::Fluorite => fluorite(symbols[0], symbols[1], a, cubic),
            Lattice::Wurtzite => wurtzite(symbols[0], symbols[1], a, c, 0.0),
            Lattice::Hexagonal => hexagonal(symbols[0], a, c),
            Lattice::Tetragonal => tetragonal(symbols[0], a, c),
            Lattice::Orthorhombic => orthorhombic(symbols[0], a, a, c),
            Lattice::Rhombohedral => rhombohedral(symbols[0], a, c),
        }
    }

    fn orthorhombic_of(hexagonal_cell: &Atoms) -> Result<Atoms> {
        let transformation = Mat3::new(1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0);
        Ok(make_supercell(hexagonal_cell, &transformation)?.atoms)
    }

    pub fn bulk_element(
        symbol: &str,
        structure: &str,
        mut a: f64,
        mut c: f64,
        cubic: bool,
        orthorhombic_cell: bool,
    ) -> Result<Atoms> {
        let z = try_number_from_symbol(symbol);
        if z <= 0 {
            return Err(FastAtomsError::build(format!(
                "'{}' is not a chemical symbol",
                symbol
            )));
        }
        let state = reference_state(z)?;

        let wanted = if structure.is_empty() {
            if state.symmetry.is_empty() {
                return Err(FastAtomsError::build(format!(
                    "no ambient crystal structure is tabulated for {}; name one, as in bulk(\"{}\", \"fcc\", 4.0)",
                    symbol, symbol
                )));
            }
            state.symmetry
        } else {
            structure
        };

        if wanted == "diatomic" {
            return Err(FastAtomsError::build(format!(
                "{} is a molecular solid at ambient conditions, not a lattice this builds. Use build::molecule(\"{}2\") for the molecule, or name a structure to build a hypothetical crystal.",
                symbol, symbol
            )));
        }
        if wanted == "cubic" || wanted == "monoclinic" {
            return Err(FastAtomsError::build(format!(
                "{} crystallises as a complex {} cell whose basis is not derivable from the lattice constant. Name a simpler structure to build an approximation of it.",
                symbol, wanted
            )));
        }

        let lattice = lattice_from_string(wanted)?;
        let from_table = structure.is_empty() || wanted == state.symmetry;

        if a == 0.0 {
            a = if from_table { state.a } else { 0.0 };
            if a == 0.0 {
                return Err(FastAtomsError::build(format!(
                    "no lattice constant is tabulated for {} as {}; pass one",
                    symbol, wanted
                )));
            }
        }
        if c == 0.0 && from_table && state.covera > 0.0 {
            c = a * state.covera;
        }

        if lattice == Lattice::Rhombohedral {
            let alpha = if c > 0.0 {
                c
            } else if from_table {
                state.alpha
            } else {
                0.0
            };
            if alpha == 0.0 {
                return Err(FastAtomsError::build(
                    "a rhombohedral cell needs its angle; pass it as `c`",
                ));
            }
            return rhombohedral(symbol, a, alpha);
        }
        if lattice == Lattice::Orthorhombic {
            let b = if from_table && state.bovera > 0.0 {
                a * state.bovera
            } else {
                a
            };
            return orthorhombic(symbol, a, b, if c > 0.0 { c } else { a });
        }

        if orthorhombic_cell {
            if lattice != Lattice::HCP && lattice != Lattice::Hexagonal {
                return Err(FastAtomsError::build(format!(
                    "orthorhombic=True applies to hexagonal lattices; {} already has right angles",
                    wanted
                )));
            }
            let atoms = if lattice == Lattice::HCP {
                hcp(symbol, a, c)?
            } else {
                hexagonal(symbol, a, c)?
            };
            return orthorhombic_of(&atoms);
        }

        bulk(&[symbol], lattice, a, c, cubic)
    }
}

pub mod surface {
    use crate::build::bulk::{bcc, diamond, fcc, hcp};
    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::elements::{number_from_symbol, reference_state};
    use crate::core::vec3::{cross, dot, Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};
    use crate::io::parameters::Value;
    use crate::core::supercell::make_supercell;

    fn gcd_i32(mut a: i32, mut b: i32) -> i32 {
        a = a.abs();
        b = b.abs();
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    fn extended_gcd(a: i32, b: i32) -> (i32, i32) {
        if b == 0 {
            return (1, 0);
        }
        if a % b == 0 {
            return (0, 1);
        }
        let (x, y) = extended_gcd(b, a % b);
        (y, x - y * (a / b))
    }

    fn build_slab(
        crystal: &Atoms,
        basis: Mat3,
        layers: i32,
        periodic: bool,
    ) -> Result<Atoms> {
        let tol = 1e-10;
        let inverse = basis.inverse();
        let mut scaled = crystal.scaled_positions(false)?;
        for atom in 0..crystal.size() {
            let old = Vec3::new(
                scaled[3 * atom],
                scaled[3 * atom + 1],
                scaled[3 * atom + 2],
            );
            for axis in 0..3 {
                let mut value =
                    old.x * inverse.m[axis] + old.y * inverse.m[3 + axis] + old.z * inverse.m[6 + axis];
                value -= (value + tol).floor();
                scaled[3 * atom + axis] = value;
            }
        }

        let mut slab = crystal.clone();
        let cell = *crystal.cell().matrix();
        let mut new_cell = Mat3::default();
        for r in 0..3 {
            for c in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += basis[(r, k)] * cell[(k, c)];
                }
                new_cell[(r, c)] = sum;
            }
        }
        slab.set_cell_matrix(new_cell, false)?;
        slab.set_scaled_positions(&scaled)?;

        slab = slab.repeat(1, 1, layers as usize)?;

        let a1 = slab.cell().matrix().row(0);
        let a2 = slab.cell().matrix().row(1);
        let a3 = slab.cell().matrix().row(2);
        let normal = cross(a1, a2);
        let normal_squared = dot(normal, normal);
        slab.set_cell_matrix(
            Mat3::from_rows(a1, a2, normal * (dot(a3, normal) / normal_squared)),
            false,
        )?;

        {
            let mut b1 = slab.cell().matrix().row(0);
            let mut b2 = slab.cell().matrix().row(1);
            let c = slab.cell().matrix().row(2);
            for _ in 0..100 {
                if dot(b1, b1) > dot(b2, b2) {
                    std::mem::swap(&mut b1, &mut b2);
                }
                let steps = (dot(b1, b2) / dot(b1, b1)).round() as i64;
                if steps == 0 {
                    break;
                }
                b2 -= b1 * (steps as f64);
            }
            if dot(b1, b1) > dot(b2, b2) {
                std::mem::swap(&mut b1, &mut b2);
            }
            if dot(cross(b1, b2), c) < 0.0 {
                b2 = -b2;
            }
            slab.set_cell_matrix(Mat3::from_rows(b1, b2, c), false)?;
        }

        let a1 = slab.cell().matrix().row(0);
        let a2 = slab.cell().matrix().row(1);
        let a3 = slab.cell().matrix().row(2);
        let length1 = a1.norm();
        let projection = dot(a1, a2) / length1;
        let height = (dot(a2, a2) - projection * projection).max(0.0).sqrt();
        slab.set_cell_matrix(
            Mat3::from_rows(
                Vec3::new(length1, 0.0, 0.0),
                Vec3::new(projection, height, 0.0),
                Vec3::new(0.0, 0.0, a3.norm()),
            ),
            true,
        )?;

        slab.set_pbc([true, true, periodic]);

        let mut final_scaled = slab.scaled_positions(false)?;
        for atom in 0..slab.size() {
            for axis in 0..2 {
                let value = &mut final_scaled[3 * atom + axis];
                *value -= value.floor();
            }
        }
        slab.set_scaled_positions(&final_scaled)?;
        Ok(slab)
    }

    pub fn surface(
        crystal: &Atoms,
        indices: [i32; 3],
        layers: i32,
        vacuum: f64,
        periodic: bool,
    ) -> Result<Atoms> {
        if layers < 1 {
            return Err(FastAtomsError::build("a slab needs at least one layer"));
        }
        if indices == [0, 0, 0] {
            return Err(FastAtomsError::build("(0 0 0) does not name a plane"));
        }
        if crystal.cell().matrix().determinant().abs() < 1e-12 {
            return Err(FastAtomsError::build(
                "surface(): the crystal has no cell to cut",
            ));
        }

        let [h, k, l] = indices;
        let h0 = h == 0;
        let k0 = k == 0;
        let l0 = l == 0;

        let basis = if (h0 && k0) || (h0 && l0) || (k0 && l0) {
            if !h0 {
                Mat3::new(0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
            } else if !k0 {
                Mat3::new(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
            } else {
                Mat3::identity()
            }
        } else {
            let (mut p, mut q) = extended_gcd(k, l);
            let cell = *crystal.cell().matrix();
            let a1 = cell.row(0);
            let a2 = cell.row(1);
            let a3 = cell.row(2);
            let reference = a2 * (l as f64) - a3 * (k as f64);
            let k1 = dot(
                (a1 * (k as f64) - a2 * (h as f64)) * (p as f64)
                    + (a1 * (l as f64) - a3 * (h as f64)) * (q as f64),
                reference,
            );
            let k2 = dot(
                (a1 * (k as f64) - a2 * (h as f64)) * (l as f64)
                    - (a1 * (l as f64) - a3 * (h as f64)) * (k as f64),
                reference,
            );
            if k2.abs() > 1e-10 {
                let shift = -((k1 / k2).round() as i32);
                p += shift * l;
                q -= shift * k;
            }
            let (alpha, beta) = extended_gcd(p * k + q * l, h);
            let divisor = gcd_i32(l, k);
            Mat3::new(
                (p * k + q * l) as f64,
                (-p * h) as f64,
                (-q * h) as f64,
                0.0,
                (l / divisor) as f64,
                (-k / divisor) as f64,
                beta as f64,
                (alpha * p) as f64,
                (alpha * q) as f64,
            )
        };

        let mut slab = build_slab(crystal, basis, layers, periodic)?;
        if vacuum > 0.0 {
            slab.center(vacuum, [false, false, true]);
        }
        Ok(slab)
    }

    fn lattice_constant(symbol: &str, structure: &str, given: f64) -> Result<f64> {
        if given > 0.0 {
            return Ok(given);
        }
        let state = reference_state(number_from_symbol(symbol)?)?;
        if state.symmetry != structure {
            return Err(FastAtomsError::build(format!(
                "{} is {} at ambient conditions, not {}. Pass `a` to build the {} phase anyway, which is a real question about a phase this element is not in.",
                symbol,
                if state.symmetry.is_empty() {
                    "not tabulated"
                } else {
                    state.symmetry
                },
                structure,
                structure
            )));
        }
        if state.a <= 0.0 {
            return Err(FastAtomsError::build(format!(
                "no lattice constant is tabulated for {}; pass one",
                symbol
            )));
        }
        Ok(state.a)
    }

    fn require_size(size: [i32; 3]) -> Result<()> {
        for value in size {
            if value < 1 {
                return Err(FastAtomsError::build(
                    "a slab size is three positive numbers: (nx, ny, layers)",
                ));
            }
        }
        Ok(())
    }

    fn finish(
        mut slab: Atoms,
        size: [i32; 3],
        vacuum: f64,
        sites: &[(&str, [f64; 2])],
    ) -> Result<Atoms> {
        slab = slab.repeat(size[0] as usize, size[1] as usize, 1)?;
        if vacuum > 0.0 {
            slab.center(vacuum, [false, false, true]);
        }

        let mut map_entries = Vec::with_capacity(sites.len());
        for (name, pos) in sites {
            map_entries.push((
                (*name).to_string(),
                Value::List(vec![
                    Value::Float(pos[0] / (size[0] as f64)),
                    Value::Float(pos[1] / (size[1] as f64)),
                ]),
            ));
        }
        let mut info = if slab.info().is_map() {
            slab.info().clone()
        } else {
            Value::empty_map()
        };
        info.insert("adsorbate_sites".to_string(), Value::Map(map_entries))?;
        slab.set_info(info)?;
        Ok(slab)
    }

    fn miller_in_cell(conventional: Mat3, indices: [i32; 3], target: Mat3) -> Result<[i32; 3]> {
        let reciprocal = conventional.inverse().transposed();
        let mut g = Vec3::default();
        for k in 0..3 {
            g += reciprocal.row(k) * (indices[k] as f64);
        }
        let mut exact = [0.0; 3];
        for k in 0..3 {
            exact[k] = dot(g, target.row(k));
        }
        for scale in [1, 2, 3, 4, 6] {
            let mut candidate = [0i32; 3];
            let mut integral = true;
            for k in 0..3 {
                let scaled = exact[k] * (scale as f64);
                candidate[k] = scaled.round() as i32;
                if (scaled - candidate[k] as f64).abs() > 1e-8 {
                    integral = false;
                    break;
                }
            }
            if !integral {
                continue;
            }
            let divisor = gcd_i32(gcd_i32(candidate[0], candidate[1]), candidate[2]);
            if divisor > 1 {
                for v in &mut candidate {
                    *v /= divisor;
                }
            }
            return Ok(candidate);
        }
        Err(FastAtomsError::build(
            "surface(): these Miller indices do not name a plane of that lattice",
        ))
    }

    fn layer_heights(slab: &Atoms, tolerance: f64) -> Vec<f64> {
        let mut heights: Vec<f64> = Vec::new();
        for atom in 0..slab.size() {
            let z = slab.positions()[3 * atom + 2];
            if !heights.iter().any(|&existing| (existing - z).abs() < tolerance) {
                heights.push(z);
            }
        }
        heights.sort_by(|a, b| a.total_cmp(b));
        heights
    }

    fn named_face(
        crystal: &Atoms,
        conventional_indices: [i32; 3],
        size: [i32; 3],
        vacuum: f64,
        sites: &[(&str, [f64; 2])],
        conventional: Mat3,
    ) -> Result<Atoms> {
        require_size(size)?;
        let indices = miller_in_cell(conventional, conventional_indices, *crystal.cell().matrix())?;
        let single = surface(crystal, indices, 1, 0.0, false)?;
        let per_repeat = layer_heights(&single, 0.1).len().max(1);
        let repeats = (size[2] as usize).div_ceil(per_repeat) as i32;

        let mut slab = surface(crystal, indices, repeats, 0.0, false)?;
        let heights = layer_heights(&slab, 0.1);
        if heights.len() > size[2] as usize {
            let cut = heights[heights.len() - size[2] as usize] - 0.1;
            let keep: Vec<usize> = (0..slab.size())
                .filter(|&atom| slab.positions()[3 * atom + 2] >= cut)
                .collect();
            slab = slab.subset(&keep)?;
        }
        finish(slab, size, vacuum, sites)
    }

    const SQUARE_SITES: [(&str, [f64; 2]); 3] = [
        ("ontop", [0.0, 0.0]),
        ("bridge", [0.5, 0.0]),
        ("hollow", [0.5, 0.5]),
    ];

    const HEXAGONAL_SITES: [(&str, [f64; 2]); 5] = [
        ("ontop", [0.0, 0.0]),
        ("bridge", [0.5, 0.0]),
        ("fcc", [1.0 / 3.0, 1.0 / 3.0]),
        ("hcp", [2.0 / 3.0, 2.0 / 3.0]),
        ("hollow", [1.0 / 3.0, 1.0 / 3.0]),
    ];

    fn maybe_orthogonal(slab: Atoms, orthogonal: bool) -> Result<Atoms> {
        if !orthogonal {
            return Ok(slab);
        }
        let a1 = slab.cell().matrix().row(0);
        let a2 = slab.cell().matrix().row(1);
        let ratio = dot(a1, a2) / dot(a1, a1);
        if ratio.abs() < 1e-10 {
            return Ok(slab);
        }
        let doubled = 2.0 * ratio;
        let rounded = doubled.round() as i64;
        if (doubled - rounded as f64).abs() > 1e-8 {
            return Err(FastAtomsError::build(
                "orthogonal=True: this surface cell cannot be made rectangular by repeating it; use the natural cell, or cut the face with surface()",
            ));
        }
        let transformation = Mat3::new(1.0, 0.0, 0.0, (-rounded) as f64, 2.0, 0.0, 0.0, 0.0, 1.0);
        let mut squared = make_supercell(&slab, &transformation)?.atoms;
        squared.set_pbc(slab.cell().pbc());
        squared.set_info(slab.info().clone())?;
        Ok(squared)
    }

    pub fn fcc100(
        symbol: &str,
        size: [i32; 3],
        a: f64,
        vacuum: f64,
        orthogonal: bool,
    ) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "fcc", a)?;
        let crystal = fcc(symbol, edge, false)?;
        let slab = named_face(
            &crystal,
            [1, 0, 0],
            size,
            vacuum,
            &SQUARE_SITES,
            *Cell::cubic(edge).matrix(),
        )?;
        maybe_orthogonal(slab, orthogonal)
    }

    pub fn fcc110(
        symbol: &str,
        size: [i32; 3],
        a: f64,
        vacuum: f64,
        orthogonal: bool,
    ) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "fcc", a)?;
        let crystal = fcc(symbol, edge, false)?;
        let slab = named_face(
            &crystal,
            [1, 1, 0],
            size,
            vacuum,
            &SQUARE_SITES,
            *Cell::cubic(edge).matrix(),
        )?;
        maybe_orthogonal(slab, orthogonal)
    }

    pub fn fcc111(
        symbol: &str,
        size: [i32; 3],
        a: f64,
        vacuum: f64,
        orthogonal: bool,
    ) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "fcc", a)?;
        let crystal = fcc(symbol, edge, false)?;
        let slab = named_face(
            &crystal,
            [1, 1, 1],
            size,
            vacuum,
            &HEXAGONAL_SITES,
            *Cell::cubic(edge).matrix(),
        )?;
        maybe_orthogonal(slab, orthogonal)
    }

    pub fn fcc211(
        symbol: &str,
        size: [i32; 3],
        a: f64,
        vacuum: f64,
        orthogonal: bool,
    ) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "fcc", a)?;
        let crystal = fcc(symbol, edge, false)?;
        let slab = named_face(
            &crystal,
            [2, 1, 1],
            size,
            vacuum,
            &SQUARE_SITES,
            *Cell::cubic(edge).matrix(),
        )?;
        maybe_orthogonal(slab, orthogonal)
    }

    pub fn bcc100(
        symbol: &str,
        size: [i32; 3],
        a: f64,
        vacuum: f64,
        orthogonal: bool,
    ) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "bcc", a)?;
        let crystal = bcc(symbol, edge, false)?;
        let slab = named_face(
            &crystal,
            [1, 0, 0],
            size,
            vacuum,
            &SQUARE_SITES,
            *Cell::cubic(edge).matrix(),
        )?;
        maybe_orthogonal(slab, orthogonal)
    }

    pub fn bcc110(
        symbol: &str,
        size: [i32; 3],
        a: f64,
        vacuum: f64,
        orthogonal: bool,
    ) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "bcc", a)?;
        let crystal = bcc(symbol, edge, false)?;
        let slab = named_face(
            &crystal,
            [1, 1, 0],
            size,
            vacuum,
            &SQUARE_SITES,
            *Cell::cubic(edge).matrix(),
        )?;
        maybe_orthogonal(slab, orthogonal)
    }

    pub fn bcc111(
        symbol: &str,
        size: [i32; 3],
        a: f64,
        vacuum: f64,
        orthogonal: bool,
    ) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "bcc", a)?;
        let crystal = bcc(symbol, edge, false)?;
        let slab = named_face(
            &crystal,
            [1, 1, 1],
            size,
            vacuum,
            &HEXAGONAL_SITES,
            *Cell::cubic(edge).matrix(),
        )?;
        maybe_orthogonal(slab, orthogonal)
    }

    pub fn hcp0001(
        symbol: &str,
        size: [i32; 3],
        a: f64,
        mut c: f64,
        vacuum: f64,
        orthogonal: bool,
    ) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "hcp", a)?;
        if c <= 0.0 {
            let state = reference_state(number_from_symbol(symbol)?)?;
            c = if state.covera > 0.0 {
                edge * state.covera
            } else {
                edge * (8.0f64 / 3.0).sqrt()
            };
        }
        let crystal = hcp(symbol, edge, c)?;
        let conv = *crystal.cell().matrix();
        let slab = named_face(&crystal, [0, 0, 1], size, vacuum, &HEXAGONAL_SITES, conv)?;
        maybe_orthogonal(slab, orthogonal)
    }

    pub fn diamond100(symbol: &str, size: [i32; 3], a: f64, vacuum: f64) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "diamond", a)?;
        let crystal = diamond(symbol, edge, false)?;
        named_face(
            &crystal,
            [1, 0, 0],
            size,
            vacuum,
            &SQUARE_SITES,
            *Cell::cubic(edge).matrix(),
        )
    }

    pub fn diamond111(symbol: &str, size: [i32; 3], a: f64, vacuum: f64) -> Result<Atoms> {
        let edge = lattice_constant(symbol, "diamond", a)?;
        let crystal = diamond(symbol, edge, false)?;
        named_face(
            &crystal,
            [1, 1, 1],
            size,
            vacuum,
            &HEXAGONAL_SITES,
            *Cell::cubic(edge).matrix(),
        )
    }

    pub fn add_vacuum(atoms: &mut Atoms, vacuum: f64) -> Result<()> {
        if vacuum < 0.0 {
            return Err(FastAtomsError::build(
                "vacuum is a distance, so it cannot be negative",
            ));
        }
        let mut cell = *atoms.cell().matrix();
        let c = cell.row(2);
        let length = c.norm();
        if length < 1e-12 {
            return Err(FastAtomsError::build(
                "add_vacuum(): the cell has no third vector to extend",
            ));
        }
        let stretched = c * ((length + vacuum) / length);
        cell.set_row(2, stretched);
        atoms.set_cell_matrix(cell, false)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Site {
        Ontop,
        Bridge,
        Hollow,
        FCC,
        HCP,
    }

    pub fn site_name(site: Site) -> &'static str {
        match site {
            Site::Ontop => "ontop",
            Site::Bridge => "bridge",
            Site::Hollow => "hollow",
            Site::FCC => "fcc",
            Site::HCP => "hcp",
        }
    }

    pub fn site_from_string(name: &str) -> Result<Site> {
        match name.to_ascii_lowercase().as_str() {
            "ontop" | "top" => Ok(Site::Ontop),
            "bridge" => Ok(Site::Bridge),
            "hollow" => Ok(Site::Hollow),
            "fcc" => Ok(Site::FCC),
            "hcp" => Ok(Site::HCP),
            _ => Err(FastAtomsError::build(format!(
                "'{}' is not an adsorption site; try ontop, bridge, hollow, fcc or hcp",
                name
            ))),
        }
    }

    fn place(
        slab: &mut Atoms,
        adsorbate: &Atoms,
        height: f64,
        x: f64,
        y: f64,
        mol_index: usize,
    ) -> Result<()> {
        if adsorbate.size() == 0 {
            return Err(FastAtomsError::build(
                "add_adsorbate(): the adsorbate has no atoms",
            ));
        }
        if mol_index >= adsorbate.size() {
            return Err(FastAtomsError::build(format!(
                "add_adsorbate(): atom {} of an adsorbate with {} atoms does not exist",
                mol_index,
                adsorbate.size()
            )));
        }
        if slab.size() == 0 {
            return Err(FastAtomsError::build(
                "add_adsorbate(): the slab has no atoms",
            ));
        }

        let top = if slab.info().is_map() && slab.info().get_path("surface_height").is_number() {
            slab.info().get_path("surface_height").as_double()?
        } else {
            let mut max_z = slab.positions()[2];
            for atom in 1..slab.size() {
                max_z = max_z.max(slab.positions()[3 * atom + 2]);
            }
            let mut info = if slab.info().is_map() {
                slab.info().clone()
            } else {
                Value::empty_map()
            };
            info.insert("surface_height".to_string(), Value::Float(max_z))?;
            slab.set_info(info)?;
            max_z
        };

        let mut placed = adsorbate.clone();
        let source = adsorbate.positions();
        let anchor = Vec3::new(
            source[3 * mol_index],
            source[3 * mol_index + 1],
            source[3 * mol_index + 2],
        );
        let mut moved = source.to_vec();
        for atom in 0..placed.size() {
            moved[3 * atom] += x - anchor.x;
            moved[3 * atom + 1] += y - anchor.y;
            moved[3 * atom + 2] += top + height - anchor.z;
        }
        placed.set_positions(&moved)?;
        slab.extend(&placed);
        Ok(())
    }

    pub fn add_adsorbate_site(
        slab: &mut Atoms,
        adsorbate: &Atoms,
        height: f64,
        site: Site,
        offset: [f64; 2],
        mol_index: usize,
    ) -> Result<()> {
        let sites = if slab.info().is_map() {
            slab.info().get_path("adsorbate_sites")
        } else {
            Value::null()
        };
        if !sites.is_map() {
            return Err(FastAtomsError::build(
                "add_adsorbate(): this slab does not know where its sites are. The named face builders (fcc111 and friends) record them; a slab from surface() or read from a file does not, so give an explicit (x, y) instead - or use AdsorptionFinder, which works out the sites of any structure.",
            ));
        }
        let name = site_name(site);
        let entry = sites.get_path(name);
        if !entry.is_list() {
            return Err(FastAtomsError::build(format!(
                "add_adsorbate(): this face has no '{}' site",
                name
            )));
        }
        let fraction = entry.as_doubles()?;
        let cell = slab.cell().matrix();
        let u = fraction[0] + offset[0];
        let v = fraction[1] + offset[1];
        let x = u * cell.m[0] + v * cell.m[3];
        let y = u * cell.m[1] + v * cell.m[4];
        place(slab, adsorbate, height, x, y, mol_index)
    }

    pub fn add_adsorbate_xy(
        slab: &mut Atoms,
        adsorbate: &Atoms,
        height: f64,
        position: [f64; 2],
        mol_index: usize,
    ) -> Result<()> {
        place(slab, adsorbate, height, position[0], position[1], mol_index)
    }
}

pub mod twod {
    use once_cell::sync::Lazy;
    use std::collections::BTreeMap;

    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::vec3::{Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum Phase {
        H,
        T,
    }

    pub fn phase_name(phase: Phase) -> &'static str {
        match phase {
            Phase::H => "1H",
            Phase::T => "1T",
        }
    }

    pub fn phase_from_string(name: &str) -> Result<Phase> {
        match name.to_ascii_lowercase().as_str() {
            "h" | "1h" | "2h" | "trigonal_prismatic" => Ok(Phase::H),
            "t" | "1t" | "octahedral" => Ok(Phase::T),
            _ => Err(FastAtomsError::build(format!(
                "'{}' is not a phase; use 1H or 1T",
                name
            ))),
        }
    }

    fn hexagonal_cell(a: f64, height: f64) -> Cell {
        Cell::from_vectors(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(-a / 2.0, a * 3.0f64.sqrt() / 2.0, 0.0),
            Vec3::new(0.0, 0.0, height),
            [true, true, true],
        )
    }

    fn require_positive(value: f64, what: &str) -> Result<()> {
        if !(value > 0.0) {
            return Err(FastAtomsError::build(format!("{} must be positive", what)));
        }
        Ok(())
    }

    static TMD_TABLE: Lazy<BTreeMap<&'static str, (f64, f64)>> = Lazy::new(|| {
        [
            ("MoS2", (3.160, 3.130)),
            ("MoSe2", (3.288, 3.338)),
            ("MoTe2", (3.519, 3.604)),
            ("WS2", (3.153, 3.143)),
            ("WSe2", (3.282, 3.349)),
            ("WTe2", (3.550, 3.620)),
            ("NbS2", (3.310, 3.150)),
            ("NbSe2", (3.442, 3.350)),
            ("TaS2", (3.315, 3.140)),
            ("TaSe2", (3.436, 3.340)),
            ("TiS2", (3.407, 2.860)),
            ("ZrS2", (3.662, 2.910)),
            ("HfS2", (3.635, 2.900)),
            ("PtS2", (3.542, 2.600)),
            ("PdS2", (3.540, 2.630)),
            ("SnS2", (3.648, 2.900)),
        ]
        .into_iter()
        .collect()
    });

    pub fn honeycomb(symbols: &[&str], a: f64, vacuum: f64, buckling: f64) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if symbols.len() != 1 && symbols.len() != 2 {
            return Err(FastAtomsError::build(format!(
                "a honeycomb sheet needs one or two symbols, got {}",
                symbols.len()
            )));
        }
        if vacuum < 0.0 {
            return Err(FastAtomsError::build(
                "the vacuum gap must not be negative",
            ));
        }

        let thickness = buckling.abs();
        let height = thickness + vacuum;
        if !(height > 0.0) {
            return Err(FastAtomsError::build(
                "a sheet needs either a buckling or a vacuum gap to have a cell",
            ));
        }

        let z_low = (height - thickness) / 2.0;
        let z_high = z_low + thickness;
        let pair = [symbols[0].to_string(), symbols[symbols.len() - 1].to_string()];
        let scaled = [
            1.0 / 3.0,
            2.0 / 3.0,
            z_low / height,
            2.0 / 3.0,
            1.0 / 3.0,
            z_high / height,
        ];
        let mut atoms = Atoms::from_symbols(&pair, vec![0.0; 6], hexagonal_cell(a, height))?;
        atoms.set_scaled_positions(&scaled)?;
        atoms.set_pbc([true, true, true]);
        Ok(atoms)
    }

    pub fn graphene(a: f64, vacuum: f64, nx: i32, ny: i32) -> Result<Atoms> {
        if nx < 1 || ny < 1 {
            return Err(FastAtomsError::build(
                "a sheet needs at least one cell in each direction",
            ));
        }
        let cell = honeycomb(&["C"], a, vacuum, 0.0)?;
        if nx == 1 && ny == 1 {
            Ok(cell)
        } else {
            cell.repeat(nx as usize, ny as usize, 1)
        }
    }

    pub fn graphene_rectangular(a: f64, vacuum: f64, nx: i32, ny: i32) -> Result<Atoms> {
        require_positive(a, "the lattice constant")?;
        if nx < 1 || ny < 1 {
            return Err(FastAtomsError::build(
                "a sheet needs at least one cell in each direction",
            ));
        }
        if vacuum <= 0.0 {
            return Err(FastAtomsError::build(
                "a flat sheet needs a positive vacuum gap",
            ));
        }
        let bond = a / 3.0f64.sqrt();
        let x = a * 3.0f64.sqrt();
        let y = a;
        let positions = vec![
            0.0,
            0.0,
            vacuum / 2.0,
            bond,
            0.0,
            vacuum / 2.0,
            1.5 * bond,
            y / 2.0,
            vacuum / 2.0,
            2.5 * bond,
            y / 2.0,
            vacuum / 2.0,
        ];
        let mut atoms = Atoms::from_symbols(
            &["C".into(), "C".into(), "C".into(), "C".into()],
            positions,
            Cell::new(Mat3::diagonal(x, y, vacuum), [true, true, true]),
        )?;
        atoms.set_pbc([true, true, true]);
        if nx == 1 && ny == 1 {
            Ok(atoms)
        } else {
            atoms.repeat(nx as usize, ny as usize, 1)
        }
    }

    pub fn tmd_parameters(metal: &str, chalcogen: &str) -> Result<(f64, f64)> {
        let formula = format!("{}{}2", metal, chalcogen);
        TMD_TABLE.get(formula.as_str()).copied().ok_or_else(|| {
            FastAtomsError::build(format!(
                "{} is not in the table of measured dichalcogenides; give the lattice constant and thickness explicitly",
                formula
            ))
        })
    }

    pub fn known_tmds() -> Vec<String> {
        TMD_TABLE.keys().map(|k| (*k).to_string()).collect()
    }

    pub fn tmd(
        metal: &str,
        chalcogen: &str,
        phase: Phase,
        mut a: f64,
        mut thickness: f64,
        vacuum: f64,
    ) -> Result<Atoms> {
        if a == 0.0 || thickness == 0.0 {
            let (table_a, table_thickness) = tmd_parameters(metal, chalcogen)?;
            if a == 0.0 {
                a = table_a;
            }
            if thickness == 0.0 {
                thickness = table_thickness;
            }
        }
        require_positive(a, "the lattice constant")?;
        require_positive(thickness, "the layer thickness")?;
        if vacuum < 0.0 {
            return Err(FastAtomsError::build(
                "the vacuum gap must not be negative",
            ));
        }

        let height = thickness + vacuum;
        let z_metal = height / 2.0;
        let z_low = z_metal - thickness / 2.0;
        let z_high = z_metal + thickness / 2.0;

        let (mx, my) = (1.0 / 3.0, 2.0 / 3.0);
        let (ux, uy) = (2.0 / 3.0, 1.0 / 3.0);
        let (lx, ly) = if phase == Phase::H { (ux, uy) } else { (0.0, 0.0) };

        let scaled = [
            mx,
            my,
            z_metal / height,
            ux,
            uy,
            z_high / height,
            lx,
            ly,
            z_low / height,
        ];
        let mut atoms = Atoms::from_symbols(
            &[metal.into(), chalcogen.into(), chalcogen.into()],
            vec![0.0; 9],
            hexagonal_cell(a, height),
        )?;
        atoms.set_scaled_positions(&scaled)?;
        atoms.set_pbc([true, true, true]);
        Ok(atoms)
    }

    pub fn set_vacuum(atoms: &mut Atoms, vacuum: f64) -> Result<()> {
        if atoms.empty() {
            return Err(FastAtomsError::build(
                "an empty structure has nothing to pad",
            ));
        }
        if vacuum < 0.0 {
            return Err(FastAtomsError::build(
                "the vacuum gap must not be negative",
            ));
        }
        let mut lowest = atoms.position(0).z;
        let mut highest = lowest;
        for i in 1..atoms.size() {
            let z = atoms.position(i).z;
            lowest = lowest.min(z);
            highest = highest.max(z);
        }
        let thickness = highest - lowest;
        let height = thickness + vacuum;

        let mut matrix = *atoms.cell().matrix();
        matrix[(2, 0)] = 0.0;
        matrix[(2, 1)] = 0.0;
        matrix[(2, 2)] = height;
        let pbc = atoms.pbc();
        atoms.set_cell(Cell::new(matrix, pbc), false)?;

        let shift = (height - thickness) / 2.0 - lowest;
        for i in 0..atoms.size() {
            let mut p = atoms.position(i);
            p.z += shift;
            atoms.set_position(i, p);
        }
        Ok(())
    }
}

pub mod nanotube {
    use std::f64::consts::PI;
    use std::fmt;

    use crate::build::twod::honeycomb;
    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::vec3::{Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};

    fn gcd_i32(mut a: i32, mut b: i32) -> i32 {
        a = a.abs();
        b = b.abs();
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    }

    fn wrap_fraction(mut value: f64, eps: f64) -> f64 {
        value -= value.floor();
        if value > 1.0 - eps || value < eps {
            0.0
        } else {
            value
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct TubeGeometry {
        pub radius: f64,
        pub circumference: f64,
        pub period: f64,
        pub chiral_angle: f64,
        pub cells: i32,
        pub t1: i32,
        pub t2: i32,
    }

    impl TubeGeometry {
        pub fn to_string_repr(&self) -> String {
            format!(
                "TubeGeometry(radius={} A, period={} A, chiral angle={} deg, {} cells)",
                self.radius, self.period, self.chiral_angle, self.cells
            )
        }
    }

    impl fmt::Display for TubeGeometry {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.to_string_repr())
        }
    }

    pub fn tube_geometry(n: i32, m: i32, a: f64) -> Result<TubeGeometry> {
        if n < 0 || m < 0 {
            return Err(FastAtomsError::build(
                "the chiral indices must not be negative",
            ));
        }
        if n == 0 && m == 0 {
            return Err(FastAtomsError::build("(0, 0) is not a tube"));
        }
        if !(a > 0.0) {
            return Err(FastAtomsError::build(
                "the lattice constant must be positive",
            ));
        }
        let squared = n * n + n * m + m * m;
        let circumference = a * (squared as f64).sqrt();
        let radius = circumference / (2.0 * PI);
        let d_r = gcd_i32(2 * n + m, 2 * m + n);
        let t1 = (2 * m + n) / d_r;
        let t2 = -(2 * n + m) / d_r;
        let period = 3.0f64.sqrt() * circumference / (d_r as f64);
        let cells = 2 * squared / d_r;
        let chiral_angle = (3.0f64.sqrt() * (m as f64)).atan2((2 * n + m) as f64) * 180.0 / PI;
        Ok(TubeGeometry {
            radius,
            circumference,
            period,
            chiral_angle,
            cells,
            t1,
            t2,
        })
    }

    pub fn roll(sheet: &Atoms, n: i32, m: i32, length: i32, vacuum: f64) -> Result<Atoms> {
        if sheet.empty() {
            return Err(FastAtomsError::build("there is nothing to roll"));
        }
        if length < 1 {
            return Err(FastAtomsError::build(
                "a tube needs at least one repeat along its axis",
            ));
        }
        if vacuum < 0.0 {
            return Err(FastAtomsError::build(
                "the vacuum gap must not be negative",
            ));
        }

        let matrix = *sheet.cell().matrix();
        let a1 = matrix.row(0);
        let a2 = matrix.row(1);
        if a1.z.abs() > 1e-9 || a2.z.abs() > 1e-9 {
            return Err(FastAtomsError::build(
                "the sheet's in-plane vectors must lie in the xy plane",
            ));
        }
        let a = a1.norm();
        let cosine = (a1.x * a2.x + a1.y * a2.y) / (a * a);
        if (cosine.abs() - 0.5).abs() > 1e-6 || (a2.norm() - a).abs() > 1e-6 * a {
            return Err(FastAtomsError::build(
                "rolling needs a hexagonal sheet with equal-length lattice vectors",
            ));
        }

        let b1 = a1;
        let b2 = if cosine < 0.0 {
            Vec3::new(a1.x + a2.x, a1.y + a2.y, 0.0)
        } else {
            a2
        };

        let geometry = tube_geometry(n, m, a)?;
        let t1 = geometry.t1;
        let t2 = geometry.t2;

        let c_vector = Vec3::new(
            (n as f64) * b1.x + (m as f64) * b2.x,
            (n as f64) * b1.y + (m as f64) * b2.y,
            0.0,
        );
        let t_vector = Vec3::new(
            (t1 as f64) * b1.x + (t2 as f64) * b2.x,
            (t1 as f64) * b1.y + (t2 as f64) * b2.y,
            0.0,
        );
        let c_squared = c_vector.x * c_vector.x + c_vector.y * c_vector.y;
        let t_squared = t_vector.x * t_vector.x + t_vector.y * t_vector.y;

        let mut lowest = sheet.position(0).z;
        let mut highest = lowest;
        for i in 1..sheet.size() {
            let z = sheet.position(i).z;
            lowest = lowest.min(z);
            highest = highest.max(z);
        }
        let mid = (lowest + highest) / 2.0;

        let reach = n.abs() + m.abs() + t1.abs() + t2.abs() + 2;

        let mut symbols = Vec::new();
        let mut positions = Vec::new();
        let mut seen: Vec<(usize, f64, f64)> = Vec::new();

        for i in -reach..=reach {
            for j in -reach..=reach {
                for k in 0..sheet.size() {
                    let p = sheet.position(k);
                    let x = p.x + (i as f64) * b1.x + (j as f64) * b2.x;
                    let y = p.y + (i as f64) * b1.y + (j as f64) * b2.y;

                    let u = wrap_fraction((x * c_vector.x + y * c_vector.y) / c_squared, 1e-9);
                    let v = wrap_fraction((x * t_vector.x + y * t_vector.y) / t_squared, 1e-9);
                    if u >= 1.0 || v >= 1.0 {
                        continue;
                    }
                    let duplicate = seen.iter().any(|&(sk, su, sv)| {
                        sk == k && (su - u).abs() < 1e-7 && (sv - v).abs() < 1e-7
                    });
                    if duplicate {
                        continue;
                    }
                    seen.push((k, u, v));

                    let sym = sheet.symbol(k)?;
                    for repeat in 0..length {
                        let angle = 2.0 * PI * u;
                        let radius = geometry.radius + (p.z - mid);
                        symbols.push(sym.clone());
                        positions.push(radius * angle.cos());
                        positions.push(radius * angle.sin());
                        positions.push((v + (repeat as f64)) * geometry.period);
                    }
                }
            }
        }

        let expected = (geometry.cells as usize) * (length as usize) * sheet.size();
        if symbols.len() != expected {
            return Err(FastAtomsError::build(format!(
                "rolling produced {} atoms where the (n, m) indices call for {}",
                symbols.len(),
                expected
            )));
        }

        let width = 2.0 * (geometry.radius + (highest - lowest) / 2.0) + vacuum;
        let mut tube = Atoms::from_symbols(
            &symbols,
            positions,
            Cell::new(
                Mat3::diagonal(width, width, geometry.period * (length as f64)),
                [false, false, true],
            ),
        )?;
        tube.set_pbc([false, false, true]);
        tube.center(-1.0, [true, true, true]);
        Ok(tube)
    }

    pub fn nanotube(
        n: i32,
        m: i32,
        length: i32,
        a: f64,
        symbol: &str,
        vacuum: f64,
    ) -> Result<Atoms> {
        let sheet = honeycomb(&[symbol], a, 1.0, 0.0)?;
        roll(&sheet, n, m, length, vacuum)
    }
}

pub mod cluster {
    use std::collections::BTreeSet;
    use std::f64::consts::PI;

    use once_cell::sync::Lazy;

    use crate::build::bulk::{bulk, Lattice};
    use crate::core::atoms::Atoms;
    use crate::core::cell::Cell;
    use crate::core::vec3::{Mat3, Vec3};
    use crate::error::{FastAtomsError, Result};

    struct PointSet {
        tolerance: f64,
        keys: BTreeSet<[i64; 3]>,
        points: Vec<Vec3>,
    }

    impl PointSet {
        fn new(tolerance: f64) -> Self {
            Self {
                tolerance,
                keys: BTreeSet::new(),
                points: Vec::new(),
            }
        }

        fn quantise(&self, value: f64) -> i64 {
            (value / self.tolerance).round() as i64
        }

        fn add(&mut self, p: Vec3) -> bool {
            let key = [self.quantise(p.x), self.quantise(p.y), self.quantise(p.z)];
            if !self.keys.insert(key) {
                return false;
            }
            self.points.push(p);
            true
        }
    }

    fn finish(symbol: &str, points: &[Vec3], vacuum: f64) -> Result<Atoms> {
        if points.is_empty() {
            return Err(FastAtomsError::build(
                "that construction produced no atoms; ask for a larger one",
            ));
        }
        let mut positions = Vec::with_capacity(3 * points.len());
        let mut low = points[0];
        let mut high = points[0];
        for &p in points {
            positions.push(p.x);
            positions.push(p.y);
            positions.push(p.z);
            low = Vec3::new(low.x.min(p.x), low.y.min(p.y), low.z.min(p.z));
            high = Vec3::new(high.x.max(p.x), high.y.max(p.y), high.z.max(p.z));
        }
        let syms = vec![symbol.to_string(); points.len()];
        let cell = Cell::new(
            Mat3::diagonal(
                high.x - low.x + vacuum,
                high.y - low.y + vacuum,
                high.z - low.z + vacuum,
            ),
            [false, false, false],
        );
        let mut atoms = Atoms::from_symbols(&syms, positions, cell)?;
        atoms.set_pbc([false, false, false]);
        atoms.center(-1.0, [true, true, true]);
        Ok(atoms)
    }

    struct Icosahedron {
        vertices: Vec<Vec3>,
        faces: Vec<[usize; 3]>,
        edge: f64,
    }

    static UNIT_ICOSAHEDRON: Lazy<Icosahedron> = Lazy::new(|| {
        let phi = (1.0 + 5.0f64.sqrt()) / 2.0;
        let norm = (1.0 + phi * phi).sqrt();
        let mut vertices = Vec::with_capacity(12);
        for s1 in [-1.0, 1.0] {
            for s2 in [-1.0, 1.0] {
                vertices.push(Vec3::new(0.0, s1 / norm, s2 * phi / norm));
                vertices.push(Vec3::new(s1 / norm, s2 * phi / norm, 0.0));
                vertices.push(Vec3::new(s1 * phi / norm, 0.0, s2 / norm));
            }
        }
        let mut edge = f64::INFINITY;
        for i in 0..vertices.len() {
            for j in (i + 1)..vertices.len() {
                edge = edge.min((vertices[i] - vertices[j]).norm());
            }
        }
        let adjacent = |i: usize, j: usize| ((vertices[i] - vertices[j]).norm() - edge).abs() < 1e-9;
        let mut faces = Vec::with_capacity(20);
        for i in 0..vertices.len() {
            for j in (i + 1)..vertices.len() {
                for k in (j + 1)..vertices.len() {
                    if adjacent(i, j) && adjacent(j, k) && adjacent(i, k) {
                        faces.push([i, j, k]);
                    }
                }
            }
        }
        Icosahedron {
            vertices,
            faces,
            edge,
        }
    });

    fn fcc_points(a: f64, radius: f64) -> Vec<Vec3> {
        let mut out = Vec::new();
        let reach = (2.0 * radius / a).ceil() as i32 + 1;
        for i in -reach..=reach {
            for j in -reach..=reach {
                for k in -reach..=reach {
                    if (i + j + k).rem_euclid(2) != 0 {
                        continue;
                    }
                    let p = Vec3::new((i as f64) * a / 2.0, (j as f64) * a / 2.0, (k as f64) * a / 2.0);
                    if p.norm() <= radius {
                        out.push(p);
                    }
                }
            }
        }
        out
    }

    pub fn icosahedron(symbol: &str, shells: i32, d: f64, vacuum: f64) -> Result<Atoms> {
        if shells < 1 {
            return Err(FastAtomsError::build(
                "an icosahedron needs at least one shell",
            ));
        }
        if !(d > 0.0) {
            return Err(FastAtomsError::build(
                "the nearest-neighbour distance must be positive",
            ));
        }
        let shape = &*UNIT_ICOSAHEDRON;
        let scale = d / shape.edge;

        let mut points = PointSet::new(d * 1e-4);
        points.add(Vec3::default());
        for shell in 1..=shells {
            for face in &shape.faces {
                let va = shape.vertices[face[0]];
                let vb = shape.vertices[face[1]];
                let vc = shape.vertices[face[2]];
                for i in 0..=shell {
                    for j in 0..=(shell - i) {
                        let rest = shell - i - j;
                        let p = (va * (rest as f64) + vb * (i as f64) + vc * (j as f64)) * scale;
                        points.add(p);
                    }
                }
            }
        }
        finish(symbol, &points.points, vacuum)
    }

    pub fn cuboctahedron(symbol: &str, shells: i32, a: f64, vacuum: f64) -> Result<Atoms> {
        if shells < 1 {
            return Err(FastAtomsError::build(
                "a cuboctahedron needs at least one shell",
            ));
        }
        if !(a > 0.0) {
            return Err(FastAtomsError::build(
                "the lattice constant must be positive",
            ));
        }
        let cube = (shells as f64) * a / 2.0;
        let octahedron = (shells as f64) * a;

        let mut points = PointSet::new(a * 1e-4);
        for p in fcc_points(a, octahedron * 1.1) {
            let max_coord = p.x.abs().max(p.y.abs()).max(p.z.abs());
            if max_coord <= cube + 1e-9 && p.x.abs() + p.y.abs() + p.z.abs() <= octahedron + 1e-9
            {
                points.add(p);
            }
        }
        finish(symbol, &points.points, vacuum)
    }

    pub fn decahedron(
        symbol: &str,
        p: i32,
        q: i32,
        r: i32,
        a: f64,
        vacuum: f64,
    ) -> Result<Atoms> {
        if p < 1 || q < 1 {
            return Err(FastAtomsError::build(
                "a decahedron needs p and q of at least one",
            ));
        }
        if r < 0 {
            return Err(FastAtomsError::build(
                "the Marks re-entrance depth must not be negative",
            ));
        }
        if !(a > 0.0) {
            return Err(FastAtomsError::build(
                "the lattice constant must be positive",
            ));
        }
        let d = a / 2.0f64.sqrt();
        let inv_sqrt2 = 1.0 / 2.0f64.sqrt();
        let e3 = Vec3::new(inv_sqrt2, inv_sqrt2, 0.0);
        let e1 = Vec3::new(inv_sqrt2, -inv_sqrt2, 0.0);
        let e2 = Vec3::new(0.0, 0.0, -1.0);

        let wedge = (-1.0f64 / 3.0).acos();
        let half_opening = (PI - wedge) / 2.0;
        let strain = (PI / 5.0) / half_opening;

        let axis_half = ((q - 1) as f64) * d / 2.0;
        let side = (p as f64) * d;
        let reach = (axis_half * axis_half + side * side).sqrt() + 2.0 * d;

        struct WedgePoint {
            radius: f64,
            angle: f64,
            height: f64,
        }
        let mut wedge_points = Vec::new();
        let mut wedge_seen = PointSet::new(d * 1e-3);

        for lattice in fcc_points(a, reach) {
            let u = lattice.x * e1.x + lattice.y * e1.y + lattice.z * e1.z;
            let v = lattice.x * e2.x + lattice.y * e2.y + lattice.z * e2.z;
            let w = lattice.x * e3.x + lattice.y * e3.y + lattice.z * e3.z;

            if w.abs() > axis_half + 1e-9 {
                continue;
            }
            let radius = (u * u + v * v).sqrt();
            if radius > side + 1e-9 {
                continue;
            }
            let angle = if radius < 1e-9 { 0.0 } else { u.atan2(v) };
            if radius > 1e-9 && (angle < -half_opening - 1e-9 || angle >= half_opening - 1e-9) {
                continue;
            }
            if r > 0 && radius > side - (r as f64) * d + 1e-9 && w.abs() < (r as f64) * d {
                continue;
            }
            if !wedge_seen.add(Vec3::new(u, v, w)) {
                continue;
            }
            wedge_points.push(WedgePoint {
                radius,
                angle: angle * strain,
                height: w,
            });
        }

        let mut points = PointSet::new(d * 1e-4);
        for point in wedge_points {
            if point.radius < 1e-9 {
                points.add(Vec3::new(0.0, 0.0, point.height));
                continue;
            }
            for copy in 0..5 {
                let turned = point.angle + (copy as f64) * 2.0 * PI / 5.0;
                points.add(Vec3::new(
                    point.radius * turned.sin(),
                    point.radius * turned.cos(),
                    point.height,
                ));
            }
        }
        finish(symbol, &points.points, vacuum)
    }

    pub fn equivalent_directions(h: i32, k: i32, l: i32) -> Result<Vec<Vec3>> {
        if h == 0 && k == 0 && l == 0 {
            return Err(FastAtomsError::build("(0, 0, 0) is not a direction"));
        }
        let base = [h, k, l];
        let perms = [
            [0usize, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let mut unique: BTreeSet<[i32; 3]> = BTreeSet::new();
        for p in perms {
            for s0 in [-1, 1] {
                for s1 in [-1, 1] {
                    for s2 in [-1, 1] {
                        unique.insert([s0 * base[p[0]], s1 * base[p[1]], s2 * base[p[2]]]);
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(unique.len());
        for v in unique {
            let norm = ((v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) as f64).sqrt();
            out.push(Vec3::new(
                (v[0] as f64) / norm,
                (v[1] as f64) / norm,
                (v[2] as f64) / norm,
            ));
        }
        Ok(out)
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct SurfaceEnergy {
        pub h: i32,
        pub k: i32,
        pub l: i32,
        pub energy: f64,
    }

    impl Default for SurfaceEnergy {
        fn default() -> Self {
            Self {
                h: 1,
                k: 0,
                l: 0,
                energy: 1.0,
            }
        }
    }

    pub fn wulff(
        symbol: &str,
        lattice: Lattice,
        a: f64,
        energies: &[SurfaceEnergy],
        atom_count: i32,
        vacuum: f64,
    ) -> Result<Atoms> {
        if energies.is_empty() {
            return Err(FastAtomsError::build(
                "the Wulff construction needs at least one surface energy",
            ));
        }
        if atom_count < 1 {
            return Err(FastAtomsError::build("ask for at least one atom"));
        }
        if !(a > 0.0) {
            return Err(FastAtomsError::build(
                "the lattice constant must be positive",
            ));
        }
        let mut smallest = f64::INFINITY;
        for facet in energies {
            if !(facet.energy > 0.0) {
                return Err(FastAtomsError::build(
                    "surface energies must be positive",
                ));
            }
            smallest = smallest.min(facet.energy);
        }

        struct Plane {
            normal: Vec3,
            distance: f64,
        }
        let cell = bulk(&[symbol], lattice, a, 0.0, true)?;
        let cell_mat = *cell.cell().matrix();
        let recip_rows = cell.cell().inverse_matrix().transposed();
        let pg_ops = crate::symmetry::lattice_point_group(cell.cell(), 1e-4)?;

        let mut planes = Vec::new();
        for facet in energies {
            if facet.h == 0 && facet.k == 0 && facet.l == 0 {
                return Err(FastAtomsError::build(
                    "surface normal (0, 0, 0) is not a valid Miller index",
                ));
            }
            // Miller normal in Cartesian coordinates: n = h b1 + k b2 + l b3
            let n0 = (Vec3::new(facet.h as f64, facet.k as f64, facet.l as f64) * recip_rows)
                .normalized();
            let mut family: Vec<Vec3> = Vec::new();
            for op in &pg_ops {
                let r_cart = *cell.cell().inverse_matrix() * (*op) * cell_mat;
                let dir = (n0 * r_cart).normalized();
                if !family.iter().any(|u: &Vec3| (*u - dir).norm() < 1e-6) {
                    family.push(dir);
                }
            }
            for direction in family {
                planes.push(Plane {
                    normal: direction,
                    distance: facet.energy / smallest,
                });
            }
        }

        let max_dist = planes
            .iter()
            .map(|p| p.distance)
            .fold(1.0_f64, f64::max);
        let heights = cell.cell().heights();
        let grow = |scale: f64| -> Vec<Vec3> {
            let mut points = PointSet::new(a * 1e-4);
            let max_r = max_dist * scale * a;
            let reach = [
                (max_r / heights[0].max(1e-6)).ceil() as i32 + 2,
                (max_r / heights[1].max(1e-6)).ceil() as i32 + 2,
                (max_r / heights[2].max(1e-6)).ceil() as i32 + 2,
            ];
            let a0 = cell_mat.row(0);
            let a1 = cell_mat.row(1);
            let a2 = cell_mat.row(2);
            for i in -reach[0]..=reach[0] {
                for j in -reach[1]..=reach[1] {
                    for k in -reach[2]..=reach[2] {
                        let shift = a0 * (i as f64) + a1 * (j as f64) + a2 * (k as f64);
                        for s in 0..cell.size() {
                            let p = cell.position(s) + shift;
                            let inside = planes.iter().all(|plane| {
                                let along = p.x * plane.normal.x
                                    + p.y * plane.normal.y
                                    + p.z * plane.normal.z;
                                along <= plane.distance * scale * a + 1e-9
                            });
                            if inside {
                                points.add(p);
                            }
                        }
                    }
                }
            }
            points.points
        };

        let mut low = 0.1f64;
        let mut high = 1.0f64;
        let target = atom_count as usize;
        while grow(high).len() < target && high < 200.0 {
            high *= 1.6;
        }

        let mut best = Vec::new();
        let mut best_distance = usize::MAX;
        let mut consider = |candidate: Vec<Vec3>| {
            let count = candidate.len();
            let distance = count.abs_diff(target);
            if count > 0 && distance < best_distance {
                best_distance = distance;
                best = candidate;
            }
        };

        consider(grow(high));
        for _ in 0..40 {
            let middle = (low + high) / 2.0;
            let candidate = grow(middle);
            let count = candidate.len();
            consider(candidate);
            if count >= target {
                high = middle;
            } else {
                low = middle;
            }
        }

        finish(symbol, &best, vacuum)
    }
}

pub use bulk::*;
pub use cluster::*;
pub use nanotube::*;
pub use surface::*;
pub use twod::*;

#[cfg(test)]
mod phase2_wulff_tests {
    use super::*;

    #[test]
    fn hcp_wulff_uses_hexagonal_point_group_and_lattice_vectors() {
        let energies = [
            SurfaceEnergy { h: 0, k: 0, l: 1, energy: 1.0 },
            SurfaceEnergy { h: 1, k: 0, l: 0, energy: 1.1 },
        ];
        let np = wulff("Mg", Lattice::HCP, 3.21, &energies, 55, 8.0).unwrap();
        assert!(np.size() >= 25 && np.size() <= 90, "unexpected Mg Wulff size {}", np.size());
        // Check nearest-neighbor distance equals HCP a = 3.21 A (within 1e-3 A)
        let mut min_d = f64::INFINITY;
        for i in 0..np.size() {
            for j in (i + 1)..np.size() {
                let d = (np.position(j) - np.position(i)).norm();
                if d < min_d {
                    min_d = d;
                }
            }
        }
        assert!((min_d - 3.21).abs() < 1e-2, "expected HCP NN ~3.21 A, got {}", min_d);
    }
}
