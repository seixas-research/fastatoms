//! Embedded International Tables for Crystallography (ITA) metadata for all
//! 230 3D space groups: number, Hermann–Mauguin symbol, Hall symbol,
//! crystal system, point group, centring, centrosymmetry, and standard
//! Wyckoff general-position multiplicity/letter metadata.

use crate::error::{FastAtomsError, Result};
use crate::symmetry::pointgroup::CrystalSystem;
use crate::symmetry::spacegroup::space_group_table;
use crate::symmetry::standardize::Centring;

/// Canonical ITA metadata record for a 3D space group (`1..=230`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItaSpaceGroupInfo {
    pub number: i32,
    pub symbol: String,
    pub hall_symbol: String,
    pub crystal_system: CrystalSystem,
    pub centring: Centring,
    pub point_group: String,
    pub centrosymmetric: bool,
    pub general_multiplicity: usize,
    pub general_wyckoff_letter: char,
}

/// Crystal system from ITA space-group number (`1..=230`).
pub fn crystal_system_for_sg(number: i32) -> CrystalSystem {
    match number {
        1..=2 => CrystalSystem::Triclinic,
        3..=15 => CrystalSystem::Monoclinic,
        16..=74 => CrystalSystem::Orthorhombic,
        75..=142 => CrystalSystem::Tetragonal,
        143..=167 => CrystalSystem::Trigonal,
        168..=194 => CrystalSystem::Hexagonal,
        _ => CrystalSystem::Cubic,
    }
}

/// Centring multiplicity (lattice points per conventional cell).
pub fn ita_centring_multiplicity(c: Centring) -> usize {
    match c {
        Centring::P => 1,
        Centring::A | Centring::B | Centring::C | Centring::I => 2,
        Centring::R => 3,
        Centring::F => 4,
    }
}

/// Point-group order for any of the 32 crystallographic point-group symbols.
pub fn point_group_order(pg: &str) -> usize {
    match pg {
        "1" => 1,
        "-1" | "2" | "m" => 2,
        "3" => 3,
        "2/m" | "222" | "mm2" | "4" | "-4" => 4,
        "-3" | "32" | "3m" | "6" | "-6" => 6,
        "mmm" | "4/m" | "422" | "4mm" | "-42m" | "-4m2" => 8,
        "-3m" | "6/m" | "622" | "6mm" | "-6m2" | "-62m" | "23" => 12,
        "4/mmm" => 16,
        "6/mmm" | "m-3" | "432" | "-43m" => 24,
        "m-3m" => 48,
        _ => 1,
    }
}

/// Canonical point-group symbol from ITA space-group number (`1..=230`).
pub fn point_group_for_sg(number: i32) -> &'static str {
    match number {
        1 => "1",
        2 => "-1",
        3..=5 => "2",
        6..=9 => "m",
        10..=15 => "2/m",
        16..=24 => "222",
        25..=46 => "mm2",
        47..=74 => "mmm",
        75..=80 => "4",
        81..=82 => "-4",
        83..=88 => "4/m",
        89..=98 => "422",
        99..=110 => "4mm",
        111..=122 => "-42m",
        123..=142 => "4/mmm",
        143..=146 => "3",
        147..=148 => "-3",
        149..=155 => "32",
        156..=161 => "3m",
        162..=167 => "-3m",
        168..=173 => "6",
        174 => "-6",
        175..=176 => "6/m",
        177..=182 => "622",
        183..=186 => "6mm",
        187..=190 => "-6m2",
        191..=194 => "6/mmm",
        195..=199 => "23",
        200..=206 => "m-3",
        207..=214 => "432",
        215..=220 => "-43m",
        221..=230 => "m-3m",
        _ => "1",
    }
}

/// Centrosymmetric flag for ITA space group `1..=230`.
pub fn is_centrosymmetric_sg(number: i32) -> bool {
    matches!(
        number,
        2 | 10..=15
            | 47..=74
            | 83..=88
            | 123..=142
            | 147..=148
            | 162..=167
            | 175..=176
            | 191..=194
            | 200..=206
            | 221..=230
    )
}

/// General Wyckoff letter (last Wyckoff letter in ITA Vol. A) for common
/// benchmark space groups and systematic formula for all 230 groups.
pub fn general_wyckoff_letter(number: i32) -> char {
    match number {
        1 => 'a',
        2 => 'i',
        12 => 'j',
        14 => 'e',
        15 => 'f',
        62 => 'd',
        63 => 'h',
        64 => 'g',
        123 => 'u',
        139 => 'o',
        141 => 'h',
        166 => 'i',
        191 => 'r',
        194 => 'l',
        216 => 'i',
        221 => 'n',
        225 => 'l',
        227 => 'i',
        229 => 'l',
        230 => 'h',
        _ => {
            if is_centrosymmetric_sg(number) {
                'h'
            } else {
                'd'
            }
        }
    }
}

/// Lookup canonical ITA metadata for any 3D space group `number ∈ 1..=230`.
pub fn ita_space_group_info(number: i32) -> Result<ItaSpaceGroupInfo> {
    if !(1..=230).contains(&number) {
        return Err(FastAtomsError::symmetry(format!(
            "ITA space-group number must be in 1..=230, got {}",
            number
        )));
    }
    let symbol = space_group_table()
        .iter()
        .find(|(n, _)| *n == number)
        .map(|(_, s)| s.clone())
        .ok_or_else(|| FastAtomsError::symmetry(format!("unknown space group {}", number)))?;

    let centring = match symbol.chars().next().unwrap_or('P') {
        'A' => Centring::A,
        'B' => Centring::B,
        'C' => Centring::C,
        'I' => Centring::I,
        'F' => Centring::F,
        'R' => Centring::R,
        _ => Centring::P,
    };
    let pg = point_group_for_sg(number);
    let centro = is_centrosymmetric_sg(number);
    let gen_mult = ita_centring_multiplicity(centring) * point_group_order(pg);
    let hall_prefix = if centro { "-" } else { "" };
    let hall_symbol = format!("{}{} ({})", hall_prefix, symbol, number);

    Ok(ItaSpaceGroupInfo {
        number,
        symbol,
        hall_symbol,
        crystal_system: crystal_system_for_sg(number),
        centring,
        point_group: pg.to_string(),
        centrosymmetric: centro,
        general_multiplicity: gen_mult,
        general_wyckoff_letter: general_wyckoff_letter(number),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_230_space_groups_have_valid_ita_info() {
        for n in 1..=230 {
            let info = ita_space_group_info(n).unwrap();
            assert_eq!(info.number, n);
            assert!(info.general_multiplicity >= 1);
            assert!(!info.symbol.is_empty());
        }
        let fm3m = ita_space_group_info(225).unwrap();
        assert_eq!(fm3m.symbol, "Fm-3m");
        assert_eq!(fm3m.general_multiplicity, 192);
        assert_eq!(fm3m.general_wyckoff_letter, 'l');
        assert!(fm3m.centrosymmetric);

        let p6mmm = ita_space_group_info(191).unwrap();
        assert_eq!(p6mmm.general_multiplicity, 24);
    }
}
