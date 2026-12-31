//! Pure-Rust serialization for second-order force constants (FC2):
//! - Phonopy-compatible `FORCE_CONSTANTS` text format
//! - Compact little-endian binary `.fa_fc2` format (`bytemuck`)

use std::fs;
use std::path::Path;

use crate::core::vec3::Mat3;
use crate::error::{FastAtomsError, Result};
use crate::phonon::force_constants::ForceConstants;
use crate::util::text::{read_text_file, scan_numbers, write_text_file};

const BINARY_MAGIC: &[u8; 4] = b"FAFC";
const BINARY_VERSION: u32 = 1;

/// Serialize [`ForceConstants`] to Phonopy-compatible `FORCE_CONSTANTS` text.
pub fn format_force_constants_text(fc: &ForceConstants) -> String {
    let rows = fc.rows();
    let cols = fc.columns();
    let mut out = String::new();
    out.push_str(&format!("{} {}\n", rows, cols));
    for i in 0..rows {
        for j in 0..cols {
            out.push_str(&format!("{} {}\n", i + 1, j + 1));
            let b = fc.block(i, j);
            for r in 0..3 {
                out.push_str(&format!(
                    "  {:22.15} {:22.15} {:22.15}\n",
                    b[(r, 0)],
                    b[(r, 1)],
                    b[(r, 2)]
                ));
            }
        }
    }
    out
}

/// Parse Phonopy-compatible `FORCE_CONSTANTS` text into [`ForceConstants`].
pub fn parse_force_constants_text(text: &str) -> Result<ForceConstants> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines
        .next()
        .ok_or_else(|| FastAtomsError::phonon("fc2: empty FORCE_CONSTANTS file"))?;
    let header = scan_numbers(header_line);
    if header.is_empty() {
        return Err(FastAtomsError::phonon(
            "fc2: missing dimensions on first line of FORCE_CONSTANTS",
        ));
    }
    let rows = header[0] as usize;
    let cols = if header.len() >= 2 {
        header[1] as usize
    } else {
        rows
    };
    let mut fc = ForceConstants::new(rows, cols);

    while let Some(pair_line) = lines.next() {
        let pair = scan_numbers(pair_line);
        if pair.len() < 2 {
            return Err(FastAtomsError::phonon(format!(
                "fc2: expected '(i, j)' index line, got '{}'",
                pair_line
            )));
        }
        let i = (pair[0] as usize)
            .checked_sub(1)
            .ok_or_else(|| FastAtomsError::phonon("fc2: 1-based index i must be >= 1"))?;
        let j = (pair[1] as usize)
            .checked_sub(1)
            .ok_or_else(|| FastAtomsError::phonon("fc2: 1-based index j must be >= 1"))?;
        if i >= rows || j >= cols {
            return Err(FastAtomsError::phonon(format!(
                "fc2: block index ({}, {}) out of bounds for {}x{}",
                i + 1,
                j + 1,
                rows,
                cols
            )));
        }
        let mut block = Mat3::default();
        for r in 0..3 {
            let row_line = lines.next().ok_or_else(|| {
                FastAtomsError::phonon("fc2: unexpected EOF inside 3x3 force-constant block")
            })?;
            let vals = scan_numbers(row_line);
            if vals.len() < 3 {
                return Err(FastAtomsError::phonon(format!(
                    "fc2: expected 3 numbers in block row, got '{}'",
                    row_line
                )));
            }
            block[(r, 0)] = vals[0];
            block[(r, 1)] = vals[1];
            block[(r, 2)] = vals[2];
        }
        *fc.block_mut(i, j) = block;
    }

    Ok(fc)
}

pub fn write_force_constants(path: &Path, fc: &ForceConstants) -> Result<()> {
    write_text_file(path, &format_force_constants_text(fc))
}

pub fn read_force_constants(path: &Path) -> Result<ForceConstants> {
    parse_force_constants_text(&read_text_file(path)?)
}

/// Write [`ForceConstants`] to a compact little-endian binary `.fa_fc2` file.
pub fn write_force_constants_binary(path: &Path, fc: &ForceConstants) -> Result<()> {
    let mut bytes = Vec::with_capacity(24 + fc.rows() * fc.columns() * 72);
    bytes.extend_from_slice(BINARY_MAGIC);
    bytes.extend_from_slice(&BINARY_VERSION.to_le_bytes());
    bytes.extend_from_slice(&(fc.rows() as u64).to_le_bytes());
    bytes.extend_from_slice(&(fc.columns() as u64).to_le_bytes());
    for block in fc.blocks() {
        bytes.extend_from_slice(bytemuck::cast_slice(&block.m));
    }
    fs::write(path, bytes).map_err(|e| {
        FastAtomsError::phonon(format!("fc2: cannot write '{}': {}", path.display(), e))
    })
}

/// Read [`ForceConstants`] from a binary `.fa_fc2` file.
pub fn read_force_constants_binary(path: &Path) -> Result<ForceConstants> {
    let bytes = fs::read(path).map_err(|e| {
        FastAtomsError::phonon(format!("fc2: cannot read '{}': {}", path.display(), e))
    })?;
    if bytes.len() < 24 || &bytes[0..4] != BINARY_MAGIC {
        return Err(FastAtomsError::phonon(
            "fc2: invalid binary header (expected 'FAFC')",
        ));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != BINARY_VERSION {
        return Err(FastAtomsError::phonon(format!(
            "fc2: unsupported binary version {}",
            version
        )));
    }
    let rows = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
    let cols = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
    let expected = 24 + rows * cols * 9 * 8;
    if bytes.len() != expected {
        return Err(FastAtomsError::phonon(format!(
            "fc2: expected {} bytes for {}x{}, got {}",
            expected,
            rows,
            cols,
            bytes.len()
        )));
    }
    let mut fc = ForceConstants::new(rows, cols);
    let payload = &bytes[24..];
    for (idx, chunk) in payload.chunks_exact(72).enumerate() {
        let i = idx / cols;
        let j = idx % cols;
        let blk = fc.block_mut(i, j);
        for k in 0..9 {
            blk.m[k] = f64::from_le_bytes(chunk[8 * k..8 * (k + 1)].try_into().unwrap());
        }
    }
    Ok(fc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn fc2_text_and_binary_round_trip() {
        let mut fc = ForceConstants::new(2, 3);
        fc.set(0, 0, 1, 2, -1.234567890123);
        fc.set(1, 2, 2, 0, 4.567890123456);

        let txt = format_force_constants_text(&fc);
        let back_txt = parse_force_constants_text(&txt).unwrap();
        assert_eq!(back_txt.rows(), 2);
        assert_eq!(back_txt.columns(), 3);
        assert_abs_diff_eq!(back_txt.get(0, 0, 1, 2), -1.234567890123, epsilon = 1e-12);
        assert_abs_diff_eq!(back_txt.get(1, 2, 2, 0), 4.567890123456, epsilon = 1e-12);

        let path = std::env::temp_dir().join("fastatoms_fc2_test.fa_fc2");
        write_force_constants_binary(&path, &fc).unwrap();
        let back_bin = read_force_constants_binary(&path).unwrap();
        let _ = fs::remove_file(&path);
        assert_eq!(back_bin.rows(), 2);
        assert_eq!(back_bin.columns(), 3);
        assert_eq!(back_bin.get(0, 0, 1, 2), -1.234567890123);
        assert_eq!(back_bin.get(1, 2, 2, 0), 4.567890123456);
    }
}
