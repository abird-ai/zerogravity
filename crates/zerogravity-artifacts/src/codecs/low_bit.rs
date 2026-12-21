//! Original GGML low-bit blocks, before activation coding or reduction.
//! Callers validate row extents before passing complete blocks here.
use super::f16_to_f32;

pub(super) fn decode_finite(
    out: &mut Vec<f32>,
    values: impl Iterator<Item = f32>,
) -> crate::Result<()> {
    for value in values {
        if !value.is_finite() {
            return Err(crate::Error::Malformed(
                "nonfinite low-bit scale or minimum".into(),
            ));
        }
        out.push(value);
    }
    Ok(())
}

#[inline]
pub fn q1_code(byte: u8, i: usize) -> i8 {
    (((byte >> (i % 8)) & 1) as i8) * 2 - 1
}

#[inline]
pub fn q2_code(byte: u8, i: usize) -> i8 {
    ((byte >> (2 * (i % 4))) & 3) as i8 - 1
}

pub fn q1_0(data: &[[u8; 18]]) -> impl Iterator<Item = f32> {
    data.iter().flat_map(|w| {
        let d = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
        (0..128).map(move |i| d * f32::from(q1_code(w[2 + i / 8], i)))
    })
}

pub fn q2_0(data: &[[u8; 18]]) -> impl Iterator<Item = f32> {
    data.iter().flat_map(|w| {
        let d = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
        (0..64).map(move |i| d * f32::from(q2_code(w[2 + i / 4], i)))
    })
}

/// Both K formats use two low-bit planes per code and 16-value subscales.
/// Q2_K subtracts scaled minima; Q3_K subtracts four for a clear high bit.
pub struct LowKBlock<'a> {
    pub d: u16,
    pub scales: [i8; 16],
    pub low: &'a [u8; 64],
    pub extra: LowKExtra<'a>,
}

pub enum LowKExtra<'a> {
    Minima { d: u16, mins: [u8; 16] },
    High(&'a [u8; 32]),
}

impl<'a> LowKBlock<'a> {
    #[inline]
    pub fn q2(w: &'a [u8; 84]) -> Self {
        let packed = w.first_chunk::<16>().unwrap();
        Self {
            d: u16::from_le_bytes([w[80], w[81]]),
            scales: packed.map(|s| (s & 15) as i8),
            low: w[16..80].try_into().unwrap(),
            extra: LowKExtra::Minima {
                d: u16::from_le_bytes([w[82], w[83]]),
                mins: packed.map(|s| s >> 4),
            },
        }
    }

    #[inline]
    pub fn q3(w: &'a [u8; 110]) -> Self {
        // The high bits are interleaved across four groups of four scales.
        let word = |i| u32::from_le_bytes(w[i..i + 4].try_into().unwrap());
        let low = [word(96), word(100)];
        let high = word(104);
        let mut scales = [0; 16];
        for (g, group) in scales.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let lo = (low[g % 2] >> (4 * (g / 2))) & 0x0f0f_0f0f;
            let hi = (high >> (2 * g)) & 0x0303_0303;
            *group = (lo | (hi << 4)).to_le_bytes().map(|v| v as i8 - 32);
        }
        Self {
            d: u16::from_le_bytes([w[108], w[109]]),
            scales,
            low: w[32..96].try_into().unwrap(),
            extra: LowKExtra::High(w.first_chunk().unwrap()),
        }
    }

    #[inline]
    pub fn code(&self, i: usize) -> i8 {
        let byte = self.low[32 * (i / 128) + i % 32];
        let lo = ((byte >> (2 * ((i / 32) % 4))) & 3) as i8;
        match self.extra {
            LowKExtra::High(bits) if bits[i % 32] & (1 << (i / 32)) == 0 => lo - 4,
            _ => lo,
        }
    }

    pub fn values(self) -> impl Iterator<Item = f32> {
        let d = f16_to_f32(self.d);
        (0..256).map(move |i| {
            let val = d * f32::from(self.scales[i / 16]) * f32::from(self.code(i));
            match &self.extra {
                LowKExtra::Minima { d, mins } => val - f16_to_f32(*d) * f32::from(mins[i / 16]),
                LowKExtra::High(_) => val,
            }
        })
    }
}

pub fn q2_k(data: &[[u8; 84]]) -> impl Iterator<Item = f32> {
    data.iter().map(LowKBlock::q2).flat_map(LowKBlock::values)
}

pub fn q3_k(data: &[[u8; 110]]) -> impl Iterator<Item = f32> {
    data.iter().map(LowKBlock::q3).flat_map(LowKBlock::values)
}

/// Nonlinear reconstruction levels shared by IQ4_NL and IQ4_XS.
pub const IQ4_LEVELS: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
pub fn lookup4(group: &[u8; 16], i: usize, levels: &[i8; 16]) -> i8 {
    let key = (group[i % 16] >> (4 * (i / 16))) & 15;
    levels[usize::from(key)]
}

#[inline]
pub fn iq4_scale(w: &[u8; 136], g: usize) -> i8 {
    let lo = (w[4 + g / 2] >> (4 * (g % 2))) & 15;
    let hi = (w[2 + g / 4] >> (2 * (g % 4))) & 3;
    (lo | (hi << 4)) as i8 - 32
}

fn iq4_values(d: f32, qs: &[u8; 16]) -> impl Iterator<Item = f32> {
    (0..32).map(move |i| d * f32::from(lookup4(qs, i, &IQ4_LEVELS)))
}

pub fn iq4_nl(data: &[[u8; 18]]) -> impl Iterator<Item = f32> {
    data.iter().flat_map(|w| {
        let d = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
        iq4_values(d, w.last_chunk().unwrap())
    })
}

pub fn iq4_xs(data: &[[u8; 136]]) -> impl Iterator<Item = f32> {
    data.iter().flat_map(|w| {
        let d = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
        w[8..]
            .as_chunks()
            .0
            .iter()
            .enumerate()
            .flat_map(move |(g, qs)| iq4_values(d * f32::from(iq4_scale(w, g)), qs))
    })
}

/// Unsigned trits before the common -1 correction. Five digits per
/// byte in two stripes, then four digits per byte in the final stripe.
#[inline]
pub fn tq1_code(w: &[u8; 54], i: usize) -> u8 {
    let (byte, digit) = match i {
        0..160 => (w[i % 32], i / 32),
        160..240 => (w[32 + i % 16], (i - 160) / 16),
        _ => (w[48 + i % 4], (i - 240) / 4),
    };
    let shifted = byte.wrapping_mul([1, 3, 9, 27, 81][digit]);
    ((u16::from(shifted) * 3) >> 8) as u8
}

#[inline]
pub fn tq2_code(w: &[u8; 66], i: usize) -> u8 {
    (w[32 * (i / 128) + i % 32] >> (2 * ((i / 32) % 4))) & 3
}

pub fn tq1_0(data: &[[u8; 54]]) -> impl Iterator<Item = f32> {
    data.iter().flat_map(|w| {
        let d = f16_to_f32(u16::from_le_bytes([w[52], w[53]]));
        (0..256).map(move |i| d * (f32::from(tq1_code(w, i)) - 1.))
    })
}

pub fn tq2_0(data: &[[u8; 66]]) -> impl Iterator<Item = f32> {
    data.iter().flat_map(|w| {
        let d = f16_to_f32(u16::from_le_bytes([w[64], w[65]]));
        (0..256).map(move |i| d * (f32::from(tq2_code(w, i)) - 1.))
    })
}

// The high plane precedes the nibbles. Q5_0 has a -16 bias; Q5_1
// carries a separate FP16 minimum instead.
#[inline]
pub fn q5_code<const N: usize>(w: &[u8; N], i: usize) -> i8 {
    let lo = (w[N - 16 + i % 16] >> (4 * (i / 16))) & 15;
    let hi = (w[N - 20 + i / 8] >> (i % 8)) & 1;
    (lo | (hi << 4)) as i8 - if N == 22 { 16 } else { 0 }
}

pub fn q5<const N: usize>(blocks: &[[u8; N]]) -> impl Iterator<Item = f32> {
    const { assert!(N == 22 || N == 24) };
    blocks.iter().flat_map(|w| {
        let d = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
        let m = if N == 24 {
            f16_to_f32(u16::from_le_bytes([w[2], w[3]]))
        } else {
            0.
        };
        (0..32).map(move |i| {
            let v = d * f32::from(q5_code(w, i));
            if N == 24 { v + m } else { v }
        })
    })
}

// Twice the E2M1 levels; fold the half into the block scale.
pub const FP4_LEVELS: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline]
pub fn mx_scale(e: u8) -> f32 {
    match e {
        0 | 1 => f32::from_bits(0x0020_0000 << e),
        255 => f32::NAN,
        _ => f32::from_bits(u32::from(e - 1) << 23),
    }
}

/// Half the unsigned E4M3 scale for the doubled FP4 levels. Source
/// admission rejects the sign bit and the reserved magnitude 127.
#[inline]
pub fn nv_scale(code: u8) -> f32 {
    super::e4m3fn_to_f32(code) * 0.5
}

#[inline]
pub fn nv_code(group: &[u8; 8], i: usize) -> i8 {
    FP4_LEVELS[usize::from((group[i % 8] >> (4 * (i / 8))) & 15)]
}

pub fn mxfp4(blocks: &[[u8; 17]]) -> impl Iterator<Item = f32> {
    blocks.iter().flat_map(|w| {
        let d = mx_scale(w[0]);
        (0..32).map(move |i| d * f32::from(lookup4(w.last_chunk().unwrap(), i, &FP4_LEVELS)))
    })
}
