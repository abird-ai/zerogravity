//! GGML importance grids. Each group covers 32 weights in source order.
//! Keep grid values, odd multipliers and signed eighths separate for
//! integer projection; scalar reconstruction alone combines them here.
mod grids;

use super::f16_to_f32;
use grids::*;
use zerogravity_core::encoding::QuantScheme;

/// Source-order signed bytes for packed kernel lookups. Four bytes per
/// IQ3 index, eight per IQ1/IQ2 index, before per-group signs and shifts.
pub fn codebook(scheme: QuantScheme) -> Option<&'static [i8]> {
    use QuantScheme::*;
    Some(match scheme {
        Iq1S | Iq1M => IQ1S.as_flattened(),
        Iq2Xxs => IQ2XXS.as_flattened(),
        Iq2Xs => IQ2XS.as_flattened(),
        Iq2S => IQ2S.as_flattened(),
        Iq3Xxs => IQ3XXS.as_flattened(),
        Iq3S => IQ3S.as_flattened(),
        _ => return None,
    })
}

pub struct Group {
    pub codes: [[i8; 8]; 4],
    pub scales: [i16; 2],
    pub shifts: [i8; 4],
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Correction {
    None,
    PerBlock,
    PerLane,
}

pub trait Grid<const N: usize>: Copy {
    const FACTOR: f32 = 1.;
    const CORRECTION: Correction = Correction::None;

    fn scale(w: &[u8; N]) -> u16 {
        u16::from_le_bytes([w[0], w[1]])
    }

    /// Codebook entries and the four sign masks, still packed. IQ1
    /// already has signed entries and supplies zero masks.
    fn packed_group(w: &[u8; N], g: usize) -> (Group, [u8; 4]);

    #[inline]
    fn group(w: &[u8; N], g: usize) -> Group {
        let (mut group, masks) = Self::packed_group(w, g);
        for (codes, mask) in group.codes.iter_mut().zip(masks) {
            *codes = signed(*codes, mask);
        }
        group
    }

    fn values(self, blocks: &[[u8; N]]) -> impl Iterator<Item = f32> {
        blocks.iter().flat_map(|w| {
            let d = f16_to_f32(Self::scale(w)) * Self::FACTOR;
            (0..8).flat_map(move |g| {
                let group = Self::group(w, g);
                (0..32).map(move |i| {
                    let value = f32::from(group.codes[i / 8][i % 8]);
                    let shift = f32::from(group.shifts[i / 8]) * 0.125;
                    d * f32::from(group.scales[i / 16]) * (value + shift)
                })
            })
        })
    }
}

#[derive(Clone, Copy)]
pub struct Iq1S;
#[derive(Clone, Copy)]
pub struct Iq1M;
#[derive(Clone, Copy)]
pub struct Iq2Xxs;
#[derive(Clone, Copy)]
pub struct Iq2Xs;
#[derive(Clone, Copy)]
pub struct Iq2S;
#[derive(Clone, Copy)]
pub struct Iq3Xxs;
#[derive(Clone, Copy)]
pub struct Iq3S;

fn odd(v: u8) -> i16 {
    1 + 2 * i16::from(v)
}
fn scales(v: u8) -> [i16; 2] {
    [odd(v & 15), odd(v >> 4)]
}
fn shift(negative: bool) -> i8 {
    if negative { -1 } else { 1 }
}
fn word(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

/// Keep the four 11-bit indices together for backends with native gathers.
pub trait Ternary<const N: usize>: Grid<N> {
    fn lookup(
        w: &[u8; N],
        g: usize,
        gather: impl FnOnce(&[[i8; 8]; 2048], [u32; 4]) -> [[i8; 8]; 4],
    ) -> Group;
}

#[inline]
fn entries(table: &[[i8; 8]; 2048], indices: [u32; 4]) -> [[i8; 8]; 4] {
    indices.map(|i| table[i as usize])
}

#[inline]
fn indices<const STEP: usize>(low: &[u8], meta: u16) -> [u32; 4] {
    std::array::from_fn(|j| {
        let hi = (u32::from(meta) >> (STEP * j)) & 7;
        u32::from(low[j]) | (hi << 8)
    })
}

impl Grid<50> for Iq1S {
    const CORRECTION: Correction = Correction::PerBlock;
    #[inline]
    fn packed_group(w: &[u8; 50], g: usize) -> (Group, [u8; 4]) {
        (Self::lookup(w, g, entries), [0; 4])
    }
}

impl Iq1S {
    /// Low index bytes and one little-endian control word per group.
    #[inline]
    pub fn parts(w: &[u8; 50]) -> (&[u8; 32], &[u8; 16]) {
        (w[2..].first_chunk().unwrap(), w.last_chunk().unwrap())
    }
}

impl Ternary<50> for Iq1S {
    #[inline(always)]
    fn lookup(
        w: &[u8; 50],
        g: usize,
        gather: impl FnOnce(&[[i8; 8]; 2048], [u32; 4]) -> [[i8; 8]; 4],
    ) -> Group {
        let (low, controls) = Self::parts(w);
        let meta = word(controls, 2 * g);
        Group {
            codes: gather(&IQ1S, indices::<3>(&low[4 * g..], meta)),
            scales: [odd(((meta >> 12) & 7) as u8); 2],
            shifts: [shift(meta & 0x8000 != 0); 4],
        }
    }
}

impl Iq1M {
    /// Low indices, high indices with shift flags, and packed scale words.
    #[inline]
    pub fn parts(w: &[u8; 56]) -> (&[u8; 32], &[u8; 16], &[u8; 8]) {
        (
            w.first_chunk().unwrap(),
            w[32..].first_chunk().unwrap(),
            w.last_chunk().unwrap(),
        )
    }
}

impl Grid<56> for Iq1M {
    const CORRECTION: Correction = Correction::PerLane;
    fn scale(w: &[u8; 56]) -> u16 {
        // The high four bits of each scale word form one FP16 base.
        (word(w, 48) >> 12)
            | ((word(w, 50) >> 8) & 0xf0)
            | ((word(w, 52) >> 4) & 0xf00)
            | (word(w, 54) & 0xf000)
    }
    #[inline]
    fn packed_group(w: &[u8; 56], g: usize) -> (Group, [u8; 4]) {
        (Self::lookup(w, g, entries), [0; 4])
    }
}

impl Ternary<56> for Iq1M {
    #[inline(always)]
    fn lookup(
        w: &[u8; 56],
        g: usize,
        gather: impl FnOnce(&[[i8; 8]; 2048], [u32; 4]) -> [[i8; 8]; 4],
    ) -> Group {
        let (low, controls, scales) = Self::parts(w);
        let bits = word(scales, 2 * (g / 2)) >> (6 * (g % 2));
        let meta = word(controls, 2 * g);
        Group {
            codes: gather(&IQ1S, indices::<4>(&low[4 * g..], meta)),
            scales: [odd((bits & 7) as u8), odd(((bits >> 3) & 7) as u8)],
            shifts: std::array::from_fn(|j| shift(meta & (8 << (4 * j)) != 0)),
        }
    }
}

// Seven stored signs plus the parity bit make an even number of negatives.
#[inline]
fn even_signs(v: u8) -> u8 {
    let low = v & 127;
    low | (((low.count_ones() & 1) as u8) << 7)
}

#[inline]
fn signed(values: [i8; 8], signs: u8) -> [i8; 8] {
    std::array::from_fn(|i| {
        if signs & (1 << i) != 0 {
            -values[i]
        } else {
            values[i]
        }
    })
}

fn pair(a: [i8; 4], b: [i8; 4]) -> [i8; 8] {
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// Four sign bytes and the common odd scale of an XXS group.
#[inline]
fn xxs_control(bits: u32) -> ([u8; 4], i16) {
    // Expand four seven-bit masks in parallel. Only bit zero of each
    // byte is used after the parity fold, so adjacent bytes cannot mix.
    let low = (bits & 0x7f)
        | ((bits << 1) & 0x7f00)
        | ((bits << 2) & 0x7f0000)
        | ((bits << 3) & 0x7f000000);
    let p = low ^ (low >> 4);
    let p = p ^ (p >> 2);
    let signs = (low | (((p ^ (p >> 1)) & 0x01010101) << 7)).to_le_bytes();
    (signs, odd((bits >> 28) as u8))
}

#[inline]
fn xxs(meta: &[u8], grid: impl Fn(usize) -> [i8; 8]) -> (Group, [u8; 4]) {
    let (signs, scale) = xxs_control(u32::from_le_bytes(*meta.first_chunk().unwrap()));
    (
        Group {
            codes: std::array::from_fn(grid),
            scales: [scale; 2],
            shifts: [0; 4],
        },
        signs,
    )
}

impl Grid<66> for Iq2Xxs {
    const FACTOR: f32 = 0.125;
    #[inline]
    fn packed_group(w: &[u8; 66], g: usize) -> (Group, [u8; 4]) {
        let b = &w[2 + 8 * g..];
        xxs(&b[4..], |j| IQ2XXS[usize::from(b[j])])
    }
}

impl Grid<74> for Iq2Xs {
    const FACTOR: f32 = 0.125;
    #[inline]
    fn packed_group(w: &[u8; 74], g: usize) -> (Group, [u8; 4]) {
        let words = std::array::from_fn(|j| word(w, 2 + 8 * g + 2 * j));
        let signs = words.map(|v| even_signs((v >> 9) as u8));
        (
            Group {
                codes: words.map(|v| IQ2XS[usize::from(v & 511)]),
                scales: scales(w[66 + g]),
                shifts: [0; 4],
            },
            signs,
        )
    }
}

impl Grid<82> for Iq2S {
    const FACTOR: f32 = 0.125;
    #[inline]
    fn packed_group(w: &[u8; 82], g: usize) -> (Group, [u8; 4]) {
        let codes = std::array::from_fn(|j| {
            let i = 4 * g + j;
            let hi = usize::from((w[66 + g] >> (2 * j)) & 3);
            IQ2S[usize::from(w[2 + i]) | (hi << 8)]
        });
        let signs = std::array::from_fn(|j| w[34 + 4 * g + j]);
        (
            Group {
                codes,
                scales: scales(w[74 + g]),
                shifts: [0; 4],
            },
            signs,
        )
    }
}

impl Grid<98> for Iq3Xxs {
    const FACTOR: f32 = 0.25;
    #[inline]
    fn packed_group(w: &[u8; 98], g: usize) -> (Group, [u8; 4]) {
        let grid = |i| IQ3XXS[usize::from(w[2 + 8 * g + i])];
        xxs(&w[66 + 4 * g..], |j| pair(grid(2 * j), grid(2 * j + 1)))
    }
}

impl Grid<110> for Iq3S {
    #[inline]
    fn packed_group(w: &[u8; 110], g: usize) -> (Group, [u8; 4]) {
        let grid = |i: usize| {
            let hi = usize::from((w[66 + g] >> i) & 1);
            IQ3S[usize::from(w[2 + 8 * g + i]) | (hi << 8)]
        };
        let codes = std::array::from_fn(|j| pair(grid(2 * j), grid(2 * j + 1)));
        let signs = std::array::from_fn(|j| w[74 + 4 * g + j]);
        let scale = odd((w[106 + g / 2] >> (4 * (g % 2))) & 15);
        (
            Group {
                codes,
                scales: [scale; 2],
                shifts: [0; 4],
            },
            signs,
        )
    }
}
