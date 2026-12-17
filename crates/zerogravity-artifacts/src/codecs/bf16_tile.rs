//! Lossless BF16 tiles for prepared layouts, not a model source format.
use crate::{Error, Result};

pub const TILE_BYTES: usize = 128;
pub const MAX_PACKED_BYTES: usize = 1 + TILE_BYTES;
const WORDS: usize = TILE_BYTES / 2;
const HEADER: usize = 2;
const PLANES: usize = WORDS + WORDS / 2;
const PACKED: usize = HEADER + PLANES;
const DELTA_END: u8 = 15;
// Packed: exponent base, escape count, sign/mantissas, delta nibbles, escaped exponents.
// Raw: sentinel followed by the unchanged little-endian words.
const RAW: u8 = 255;

#[inline]
fn exponent([lo, hi]: [u8; 2]) -> u8 {
    (hi << 1) | (lo >> 7)
}

/// Encodes 64 little-endian BF16 words, preserving all 16 bits per word.
/// The returned length excludes unused destination bytes.
pub fn pack(raw: &[u8; TILE_BYTES], dst: &mut [u8; MAX_PACKED_BYTES]) -> usize {
    let words = raw.as_chunks::<2>().0;
    let base = words
        .iter()
        .copied()
        .map(exponent)
        .max()
        .unwrap_or(0)
        .saturating_sub(DELTA_END - 1);
    let mut end = PACKED;
    for (i, &[lo, hi]) in words.iter().enumerate() {
        let exp = exponent([lo, hi]);
        let delta = if let Some(delta) = exp.checked_sub(base) {
            delta
        } else {
            if end + 1 == MAX_PACKED_BYTES {
                dst[0] = RAW;
                dst[1..].copy_from_slice(raw);
                return MAX_PACKED_BYTES;
            }
            dst[end] = exp;
            end += 1;
            DELTA_END
        };
        dst[HEADER + i] = (hi & 0x80) | (lo & 0x7f);
        let nibble = &mut dst[HEADER + WORDS + i / 2];
        if i.is_multiple_of(2) {
            *nibble = delta;
        } else {
            *nibble |= delta << 4;
        }
    }
    dst[0] = base;
    dst[1] = (end - PACKED) as u8;
    end
}

/// Decodes one tile from a byte stream, returning its consumed extent.
/// `dst` is unspecified on error.
pub fn unpack(src: &[u8], dst: &mut [u8; TILE_BYTES]) -> Result<usize> {
    let malformed = || Error::Malformed("lossless BF16 tile".into());
    let &base = src.first().ok_or_else(malformed)?;
    if base == RAW {
        dst.copy_from_slice(src.get(1..MAX_PACKED_BYTES).ok_or_else(malformed)?);
        return Ok(MAX_PACKED_BYTES);
    }
    let count = usize::from(*src.get(1).ok_or_else(malformed)?);
    let end = PACKED + count;
    if base > u8::MAX - (DELTA_END - 1) || end >= MAX_PACKED_BYTES {
        return Err(malformed());
    }
    let data = src.get(HEADER..end).ok_or_else(malformed)?;
    let (sign_mantissa, tail) = data.split_at(WORDS);
    let (deltas, mut exceptions) = tail.split_at(WORDS / 2);
    for (i, (&bits, word)) in sign_mantissa
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
        .enumerate()
    {
        let delta = (deltas[i / 2] >> ((i % 2) * 4)) & 15;
        let exp = if delta == DELTA_END {
            let (&exp, rest) = exceptions.split_first().ok_or_else(malformed)?;
            exceptions = rest;
            exp
        } else {
            base + delta
        };
        *word = [(bits & 0x7f) | (exp << 7), (bits & 0x80) | (exp >> 1)];
    }
    if !exceptions.is_empty() {
        return Err(malformed());
    }
    Ok(end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_all_bf16_words_and_checks_tile_extents() {
        let mut packed = [0; MAX_PACKED_BYTES];
        let mut decoded = [0; TILE_BYTES];
        for start in (0..=u16::MAX).step_by(WORDS) {
            let original = std::array::from_fn(|i| (start + (i / 2) as u16).to_le_bytes()[i % 2]);
            let len = pack(&original, &mut packed);
            assert_eq!(len, PACKED);
            assert_eq!(unpack(&packed[..len], &mut decoded).unwrap(), len);
            assert_eq!(decoded, original);
        }
        let mut mixed = std::array::from_fn(|i| 0x3f80u16.to_le_bytes()[i % 2]);
        mixed[..2].copy_from_slice(&0x8000u16.to_le_bytes());
        for (last, expected) in [(0x3f80u16, PACKED + 1), (0x7fc0, MAX_PACKED_BYTES)] {
            mixed[TILE_BYTES - 2..].copy_from_slice(&last.to_le_bytes());
            let len = pack(&mixed, &mut packed);
            assert_eq!(len, expected);
            assert!(unpack(&packed[..len - 1], &mut decoded).is_err());
            assert_eq!(unpack(&packed[..len], &mut decoded).unwrap(), len);
            assert_eq!(decoded, mixed);
        }
    }
}
