//! Exact scalar Q4_0, Q4_1 and affine Q4_K/Q5_K source decoding.

use super::f16_to_f32;
use crate::{Error, Result};

pub(super) fn decode_q4_0(data: &[u8], out: &mut Vec<f32>) -> Result<()> {
    for b in data.chunks_exact(18) {
        let scale = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        if !scale.is_finite() {
            return Err(Error::Malformed("nonfinite Q4_0 scale".into()));
        }
        for v in &b[2..] {
            out.push(f32::from(v & 0x0f) * scale - 8.0 * scale);
        }
        for v in &b[2..] {
            out.push(f32::from(v >> 4) * scale - 8.0 * scale);
        }
    }
    Ok(())
}

pub(super) fn decode_q4_1(data: &[u8], out: &mut Vec<f32>) -> Result<()> {
    for b in data.chunks_exact(20) {
        let scale = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let min = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        if !scale.is_finite() || !min.is_finite() {
            return Err(Error::Malformed("nonfinite Q4_1 scale/offset".into()));
        }
        for v in &b[4..] {
            out.push(f32::from(v & 15).mul_add(scale, min));
        }
        for v in &b[4..] {
            out.push(f32::from(v >> 4).mul_add(scale, min));
        }
    }
    Ok(())
}

/// Shared Q4_K/Q5_K layout. Each group of 32 has a six-bit scale
/// and minimum. Q5_K adds a bit plane, one bit per group in each byte.
#[derive(Clone, Copy)]
pub struct AffineKBlock<'a> {
    pub bases: [u8; 4],
    pub scales: [u8; 8],
    pub mins: [u8; 8],
    pub low: &'a [u8; 128],
    pub high: Option<&'a [u8; 32]>,
}

impl<'a> AffineKBlock<'a> {
    #[inline]
    pub fn q4(bytes: &'a [u8; 144]) -> Self {
        Self::unpack(
            bytes.first_chunk().unwrap(),
            bytes.last_chunk().unwrap(),
            None,
        )
    }

    #[inline]
    pub fn q5(bytes: &'a [u8; 176]) -> Self {
        Self::unpack(
            bytes.first_chunk().unwrap(),
            bytes.last_chunk().unwrap(),
            Some(bytes[16..48].try_into().unwrap()),
        )
    }

    #[inline]
    fn unpack(header: &[u8; 16], low: &'a [u8; 128], high: Option<&'a [u8; 32]>) -> Self {
        let word = |i| header[i..i + 4].try_into().unwrap();
        let [bases, s, m, tail] = [0, 4, 8, 12].map(word);
        // Four groups at once. The upper two bits of groups 0..4
        // complete the nibbles for groups 4..8.
        let expand = |first, last| {
            let word = u32::from_le_bytes(first);
            let upper = (last & 0x0f0f_0f0f) | ((word >> 2) & 0x3030_3030);
            (u64::from(word & 0x3f3f_3f3f) | (u64::from(upper) << 32)).to_le_bytes()
        };
        let tail = u32::from_le_bytes(tail);
        Self {
            bases,
            scales: expand(s, tail),
            mins: expand(m, tail >> 4),
            low,
            high,
        }
    }

    #[inline]
    pub fn code(&self, group: usize, lane: usize) -> u8 {
        let byte = self.low[group / 2 * 32 + lane];
        let lo = if group.is_multiple_of(2) {
            byte & 15
        } else {
            byte >> 4
        };
        lo | self.high.map_or(0, |h| ((h[lane] >> group) & 1) << 4)
    }

    #[inline]
    pub fn factors(&self) -> (f32, f32) {
        let [a, b, c, d] = self.bases;
        (
            f16_to_f32(u16::from_le_bytes([a, b])),
            f16_to_f32(u16::from_le_bytes([c, d])),
        )
    }

    pub fn values(self) -> impl Iterator<Item = f32> {
        let (d, dm) = self.factors();
        (0..8).flat_map(move |group| {
            let scale = d * f32::from(self.scales[group]);
            let min = dm * f32::from(self.mins[group]);
            (0..32).map(move |i| scale * f32::from(self.code(group, i)) - min)
        })
    }
}

pub(super) fn decode_affine_k<'a>(
    blocks: impl Iterator<Item = AffineKBlock<'a>>,
    out: &mut Vec<f32>,
) -> Result<()> {
    for block in blocks {
        let (d, dm) = block.factors();
        if !d.is_finite() || !dm.is_finite() {
            return Err(Error::Malformed("nonfinite K scale/min".into()));
        }
        out.extend(block.values());
    }
    Ok(())
}
