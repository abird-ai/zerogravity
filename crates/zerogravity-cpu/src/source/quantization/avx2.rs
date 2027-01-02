//! Direct GGUF blocks. Same integer groups and floating reduction as the
//! portable source dots; no weight repack or widened weight cache.
mod float;
mod matrix;
pub(in crate::source) use matrix::{PanelCache, PanelSlot, matrix_panel};
mod paired_low;
mod small;
pub(super) use small::dot_q1_single;
// GGML 4×2 retained for comparison; eight-column stripes won on L5.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) mod q8;

use super::{
    AffineKBlock, GgmlBatch, LowKBlock, LowKExtra, Q8KBlock, Q8SmallBlock, QuantizedActivation,
    iq::{self, Correction, Grid},
    low_bit,
};
use crate::avx2::{peak, sum4, sum8, transpose8};
use std::arch::x86_64::*;
use zerogravity_core::encoding::{
    QuantScheme::*,
    ScalarDType,
    StoredTensorEncoding::{self, Quantized, Scalar},
};

pub(super) fn available() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

// Upper bound per borrowed scalar for the native pack and its striped copy.
// Direct float readers borrow their inputs without either allocation.
pub(in crate::source) const PAIR_BYTES: usize = 3;
const _: () = {
    assert!(size_of::<Q8KBlock>() * 8 + size_of::<Q6Slab8>() <= PAIR_BYTES * 256 * 8);
    assert!(size_of::<Q8SmallBlock>() * 8 + size_of::<small::Slab>() <= PAIR_BYTES * 32 * 8);
};

pub(in crate::source) fn vnni() -> bool {
    available() && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vnni")
}

// GGML quantize_row_q8_0: the two saturating packs operate independently
// in each 128-bit half. Restore the original groups of four signed bytes.
#[target_feature(enable = "avx2")]
pub(super) fn pack_q8<const N: usize, const K: bool>(input: &[f32; N]) -> (f32, [i8; N]) {
    const {
        assert!(N.is_multiple_of(32));
    }
    let (d, inv) = super::q8_scales::<K>(peak::<N, K>(input));
    if !inv.is_finite() {
        // A subnormal maximum can overflow the inverse. Preserve scalar casts.
        return (d, super::q8_codes(input, inv));
    }
    let mut out = [0; N];
    let scale = _mm256_set1_ps(inv);
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (src, dst) in input
        .as_chunks::<32>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<32>().0)
    {
        let [a, b, c, d] = std::array::from_fn(|i| {
            // SAFETY: four consecutive eight-float loads from this block.
            let x = unsafe { _mm256_loadu_ps(src.as_ptr().add(i * 8)) };
            _mm256_cvtps_epi32(_mm256_mul_ps(x, scale))
        });
        let bytes = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
        let bytes = _mm256_permutevar8x32_epi32(bytes, order);
        // SAFETY: exactly 32 output bytes, no alignment requirement.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), bytes) };
    }
    (d, out)
}

// GGML quantize_row_q8_1: the scaled sum uses d before rounding.
// Round both metadata words together, including subnormal scales.
#[target_feature(enable = "avx2,f16c")]
pub(super) fn pack_small(input: &[[f32; 32]]) -> Vec<Q8SmallBlock> {
    let mut out = Vec::with_capacity(input.len());
    for block in input {
        let (d, qs) = pack_q8::<32, false>(block);
        // SAFETY: one complete unaligned group of signed codes.
        let codes = unsafe { _mm256_loadu_si256(qs.as_ptr().cast()) };
        let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), codes);
        let sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
        let total = sum_i32(sums);
        let meta = _mm_setr_ps(d, total as f32 * d, 0., 0.);
        let rounded = _mm_cvtph_ps(_mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(meta));
        out.push(Q8SmallBlock {
            d: _mm_cvtss_f32(rounded),
            s: _mm_cvtss_f32(_mm_movehdup_ps(rounded)),
            qs,
        });
    }
    out
}

// Reduce eight 32-code vectors down to one sum per 16-code half.
// hadd keeps the two 128-bit lanes separate until the final interleave.
#[target_feature(enable = "avx2")]
pub(super) fn q8_k_sums(qs: &[i8; 256]) -> [i16; 16] {
    let [a, b, c, d, e, f, g, h] = std::array::from_fn(|i| {
        let x = &qs.as_chunks::<32>().0[i];
        let codes = load_input(x);
        _mm256_maddubs_epi16(_mm256_set1_epi8(1), codes)
    });
    let add = |a, b| _mm256_hadd_epi16(a, b);
    let v = add(add(add(a, b), add(c, d)), add(add(e, f), add(g, h)));
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let ordered = _mm256_set_m128i(_mm_unpackhi_epi16(lo, hi), _mm_unpacklo_epi16(lo, hi));
    // SAFETY: sixteen i16 lanes in original group order.
    unsafe { std::mem::transmute::<__m256i, [i16; 16]>(ordered) }
}

// PSIGNB cannot negate -128. Check once per activation, never per weight row.
pub(super) fn can_sign(blocks: &[Q8SmallBlock]) -> bool {
    !blocks.iter().any(|b| b.qs.contains(&i8::MIN))
}

#[target_feature(enable = "f16c")]
fn half(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn clear_bits(bytes: [u8; 4]) -> __m256i {
    let indices = _mm256_set_epi64x(
        0x0303030303030303,
        0x0202020202020202,
        0x0101010101010101,
        0,
    );
    let bits = _mm256_set1_epi64x(i64::from_le_bytes([1, 2, 4, 8, 16, 32, 64, 128]));
    let packed = _mm256_set1_epi32(i32::from_le_bytes(bytes));
    let repeated = _mm256_shuffle_epi8(packed, indices);
    _mm256_cmpeq_epi8(_mm256_and_si256(repeated, bits), _mm256_setzero_si256())
}

// One bit per code, set for +1. IQ grids store the inverse polarity.
#[target_feature(enable = "avx2,fma,f16c")]
fn packed_signs(positive: [u8; 4]) -> __m256i {
    _mm256_or_si256(clear_bits(positive), _mm256_set1_epi8(1))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn q1_0<const C: usize>(row: &[u8], blocks: [&[Q8SmallBlock]; C]) -> [f32; C] {
    let mut lanes = [_mm256_setzero_ps(); C];
    for (b, w) in row.as_chunks::<18>().0.iter().enumerate() {
        let inputs = blocks.map(|col| &col.as_chunks::<4>().0[b]);
        let d = _mm256_set1_ps(half(u16::from_le_bytes([w[0], w[1]])));
        // Combine all four Q8_0 groups before applying the weight scale.
        let mut sub = [_mm256_setzero_ps(); C];
        for (g, &bytes) in w[2..].as_chunks::<4>().0.iter().enumerate() {
            let signs = packed_signs(bytes);
            for j in 0..C {
                let a = &inputs[j][g];
                // GGML signs the activation here, including wrapping -128.
                let signed = _mm256_sign_epi8(load_input(&a.qs), signs);
                let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), signed);
                let dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                sub[j] = add_scaled(sub[j], a.d, dot);
            }
        }
        for j in 0..C {
            lanes[j] = _mm256_fmadd_ps(d, sub[j], lanes[j]);
        }
    }
    lanes.map(|v| sum8(v))
}

// GGML keeps independent even/odd FMA chains. Pass only complete
// pairs for formats whose last block follows the horizontal reduction.
#[target_feature(enable = "avx2,fma,f16c")]
fn alternating<const C: usize, const N: usize>(
    weights: &[[u8; N]],
    mut add: impl FnMut(&mut [__m256; C], usize, &[u8; N]),
) -> [f32; C] {
    let mut even = [_mm256_setzero_ps(); C];
    let mut odd = [_mm256_setzero_ps(); C];
    let (pairs, tail) = weights.as_chunks::<2>();
    for (i, [a, b]) in pairs.iter().enumerate() {
        add(&mut even, 2 * i, a);
        add(&mut odd, 2 * i + 1, b);
    }
    if let [last] = tail {
        add(&mut even, 2 * pairs.len(), last);
    }
    std::array::from_fn(|j| sum8(_mm256_add_ps(even[j], odd[j])))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn q2_0<const C: usize>(row: &[u8], blocks: [&[Q8SmallBlock]; C]) -> [f32; C] {
    alternating(row.as_chunks::<18>().0, |acc, b, w| {
        let inputs = blocks.map(|col| &col.as_chunks::<2>().0[b]);
        let d = half(u16::from_le_bytes([w[0], w[1]]));
        for (g, &bytes) in w[2..].as_chunks::<8>().0.iter().enumerate() {
            // Spread each byte's four consecutive codes into an i32 lane.
            let v = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(bytes)));
            let v = _mm256_or_si256(v, _mm256_slli_epi32::<12>(v));
            let v = _mm256_or_si256(v, _mm256_slli_epi32::<6>(v));
            let codes = _mm256_and_si256(v, _mm256_set1_epi8(3));
            // Center once, not once per activation. Keep -128 on the
            // unsigned side of the product, just like the lookup formats.
            let weights = _mm256_sub_epi8(codes, _mm256_set1_epi8(1));
            for j in 0..C {
                let a = &inputs[j][g];
                acc[j] = add_scaled(acc[j], d * a.d, signed_dot(weights, a));
            }
        }
    })
}

// Four token rows share each unpacked block. Keep the caller's GGML
// dot tree (including the Q4_0 span rule) without repacking weights.
pub(in crate::source) fn four_dot<'a>(
    kind: StoredTensorEncoding,
    rows: usize,
    inputs: [&'a [f32]; 4],
    packs: &'a [QuantizedActivation],
    batch: GgmlBatch,
) -> Option<impl Fn(&[u8]) -> [f32; 4] + 'a> {
    let tiled_k = batch == GgmlBatch::Tiled;
    use QuantizedActivation::{Big, Direct, Small};
    enum Columns<'a> {
        Short([&'a [Q8SmallBlock]; 4]),
        Long([&'a [Q8KBlock]; 4]),
        Float(ScalarDType, [&'a [f32]; 4]),
    }
    let columns = match (kind, packs) {
        (Scalar(dtype), [Direct, Direct, Direct, Direct])
            if float::supports(inputs[0].len(), batch) =>
        {
            Columns::Float(dtype, inputs)
        }
        // Validated packs select the same formats as a single row.
        (Quantized(_), [Small(a), Small(b), Small(c), Small(d)]) => Columns::Short([a, b, c, d]),
        (Quantized(_), [Big(a), Big(b), Big(c), Big(d)]) => Columns::Long([a, b, c, d]),
        _ => return None,
    };
    if !available() {
        return None;
    }
    if let Columns::Short(xs) = columns
        && kind == Quantized(Q8_0)
        && !xs.iter().all(|x| can_sign(x))
    {
        return None;
    }
    // SAFETY: checked all three features before handing out the closure.
    Some(move |row: &[u8]| unsafe {
        match columns {
            Columns::Short(xs) => dot_small(kind, batch, rows, row, xs, true),
            Columns::Long(xs) => dot_k(kind, row, xs, tiled_k),
            Columns::Float(dtype, xs) if batch == GgmlBatch::Matrix => {
                float::columns(dtype, row, xs, batch)
            }
            Columns::Float(dtype, [a, b, c, d]) => {
                // Two inputs keep the four vector-dot banks in registers.
                let [a, b] = float::columns(dtype, row, [a, b], batch);
                let [c, d] = float::columns(dtype, row, [c, d], batch);
                [a, b, c, d]
            }
        }
    })
}

// Only epilogue metadata, once per activation slab, not per weight row.
// Four vectors of paired 32-code sums let madd compute one offset per column.
// 224 bytes per 2,048 input elements on x86-64; <=56 KiB per projection tile.
struct AffineSlab8<'a> {
    columns: [&'a Q8KBlock; 8],
    meta: AffineMeta8,
}

struct AffineMeta8 {
    scales: [f32; 8],
    pairs: [[i16; 16]; 4],
}

impl<'a> AffineSlab8<'a> {
    fn new(columns: [&'a Q8KBlock; 8]) -> Self {
        let pairs =
            std::array::from_fn(|p| std::array::from_fn(|i| columns[i / 2].sums32[2 * p + i % 2]));
        Self {
            columns,
            meta: AffineMeta8 {
                scales: columns.map(|col| col.d),
                pairs,
            },
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn accumulate(&self, d: f32, dm: f32, mins: [u8; 8], dot: &[__m256i], acc: __m256) -> __m256 {
        self.meta
            .accumulate_columns(dm, mins, scale_k8(d, dot), acc)
    }
}

impl AffineMeta8 {
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn accumulate_columns(&self, dm: f32, mins: [u8; 8], dot: __m256, acc: __m256) -> __m256 {
        let mut offsets = _mm256_setzero_si256();
        for (sums, &[a, b]) in self.pairs.iter().zip(mins.as_chunks::<2>().0) {
            let m = _mm256_set1_epi32(i32::from_le_bytes([a, 0, b, 0]));
            // SAFETY: one complete vector of contiguous i16 sums.
            let sums = unsafe { _mm256_loadu_si256(sums.as_ptr().cast()) };
            offsets = _mm256_add_epi32(offsets, _mm256_madd_epi16(sums, m));
        }
        let block = _mm256_fnmadd_ps(_mm256_set1_ps(dm), _mm256_cvtepi32_ps(offsets), dot);
        // SAFETY: eight contiguous scales, unaligned.
        let scales = unsafe { _mm256_loadu_ps(self.scales.as_ptr()) };
        _mm256_fmadd_ps(scales, block, acc)
    }
}

// Stage only Q8_K activation bytes, once per dense projection tile.
// At most 512 KiB of codes plus 40 KiB of metadata for a 2 MiB F32 plane.
// Each bank holds four tokens: 0,1,4,5 or 2,3,6,7. The weight
// permutation and the activation layout must agree.
struct StripedSlab8<const PAIRS: bool, const XOR: bool> {
    meta: AffineMeta8,
    codes: [[[__m256i; 4]; 2]; 8],
}

#[target_feature(enable = "avx2")]
fn stripe<const PAIRS: bool, const XOR: bool>(slab: AffineSlab8<'_>) -> StripedSlab8<PAIRS, XOR> {
    let AffineSlab8 { columns, meta } = slab;
    let codes = std::array::from_fn(|g| {
        std::array::from_fn(|part| {
            let [a, b, c, d] =
                [0, 1, 4, 5].map(|i| load_input(&columns[2 * part + i].qs.as_chunks::<32>().0[g]));
            if PAIRS {
                // Pair tokens four apart. The first vector matches the
                // original weights; the second swaps 128-bit halves.
                return [
                    _mm256_blend_epi32::<0xf0>(a, c),
                    _mm256_permute2x128_si256::<0x21>(a, c),
                    _mm256_blend_epi32::<0xf0>(b, d),
                    _mm256_permute2x128_si256::<0x21>(b, d),
                ];
            }
            if !XOR {
                let lo = _mm256_unpacklo_epi64(a, b);
                let hi = _mm256_unpackhi_epi64(a, b);
                let lo2 = _mm256_unpacklo_epi64(c, d);
                let hi2 = _mm256_unpackhi_epi64(c, d);
                return [
                    _mm256_permute2x128_si256::<0x20>(lo, lo2),
                    _mm256_permute2x128_si256::<0x20>(hi, hi2),
                    _mm256_permute2x128_si256::<0x31>(lo, lo2),
                    _mm256_permute2x128_si256::<0x31>(hi, hi2),
                ];
            }
            // Match the four XOR permutations of the weight lanes. The
            // first uses the original codes without a broadcast.
            let ab = _mm256_blend_epi32::<0xcc>(a, b);
            let ba = _mm256_blend_epi32::<0xcc>(b, a);
            let cd = _mm256_blend_epi32::<0xcc>(c, d);
            let dc = _mm256_blend_epi32::<0xcc>(d, c);
            [
                _mm256_blend_epi32::<0xf0>(ab, cd),
                _mm256_shuffle_epi32::<0x4e>(_mm256_blend_epi32::<0xf0>(ba, dc)),
                _mm256_permute2x128_si256::<0x21>(ab, cd),
                _mm256_shuffle_epi32::<0x4e>(_mm256_permute2x128_si256::<0x21>(ba, dc)),
            ]
        })
    });
    StripedSlab8 { meta, codes }
}

// At most four products per i16 lane, including Q6_K: 4 * 63 * 128 < 32768.
#[inline]
#[target_feature(enable = "avx2")]
fn accumulate_pairs(
    sums: &mut [__m256i; 4],
    pairs: &[[__m256i; 2]],
    codes: __m256i,
    swapped: __m256i,
    scale: __m256i,
) {
    for (sum, [lo, hi]) in sums.iter_mut().zip(pairs) {
        let a = _mm256_maddubs_epi16(codes, *lo);
        let b = _mm256_maddubs_epi16(swapped, *hi);
        let p = _mm256_madd_epi16(_mm256_add_epi16(a, b), scale);
        *sum = _mm256_add_epi32(*sum, p);
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn striped_row<const N: usize, const PAIRS: bool, const XOR: bool>(
    kind: StoredTensorEncoding,
    row: &[u8],
    slabs: &[[StripedSlab8<PAIRS, XOR>; N]],
    acc: [[f32; 8]; N],
) -> [[f32; 8]; N] {
    match kind {
        Quantized(Q4K) => striped_dot(
            row.as_chunks::<144>().0.iter().map(AffineKBlock::q4),
            slabs,
            acc,
        ),
        Quantized(Q5K) => striped_dot(
            row.as_chunks::<176>().0.iter().map(AffineKBlock::q5),
            slabs,
            acc,
        ),
        _ => unreachable!("validated affine K scheme"),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn striped_dot<'a, const N: usize, const PAIRS: bool, const XOR: bool>(
    weights: impl Iterator<Item = AffineKBlock<'a>>,
    slabs: &[[StripedSlab8<PAIRS, XOR>; N]],
    acc: [[f32; 8]; N],
) -> [[f32; 8]; N] {
    let mut acc = acc.map(|v| {
        // SAFETY: a full eight-lane accumulator.
        unsafe { _mm256_loadu_ps(v.as_ptr()) }
    });
    for (w, bands) in weights.zip(slabs) {
        // One accumulator per token pair or quartet. Both layouts sum
        // at most eight products per i16 lane: 8 * 128 * 31 < 32768.
        let mut dots = [[_mm256_setzero_si256(); 4]; N];
        for_affine_groups(&w, |group, codes, scale| {
            if PAIRS {
                let swapped = _mm256_permute4x64_epi64::<0x4e>(codes);
                for (sums, slab) in dots.iter_mut().zip(bands) {
                    let pairs = slab.codes[group].as_flattened().as_chunks::<2>().0;
                    accumulate_pairs(sums, pairs, codes, swapped, scale);
                }
                return;
            }
            let codes = if XOR {
                [
                    codes,
                    _mm256_permute4x64_epi64::<0xb1>(codes),
                    _mm256_permute4x64_epi64::<0x4e>(codes),
                    _mm256_permute4x64_epi64::<0x1b>(codes),
                ]
            } else {
                [
                    _mm256_permute4x64_epi64::<0x00>(codes),
                    _mm256_permute4x64_epi64::<0x55>(codes),
                    _mm256_permute4x64_epi64::<0xaa>(codes),
                    _mm256_permute4x64_epi64::<0xff>(codes),
                ]
            };
            for (sums, slab) in dots.iter_mut().zip(bands) {
                for (sum, x) in sums.iter_mut().zip(&slab.codes[group]) {
                    let p = |i: usize| _mm256_maddubs_epi16(codes[i], x[i]);
                    let pairs = _mm256_add_epi16(
                        _mm256_add_epi16(p(0), p(1)),
                        _mm256_add_epi16(p(2), p(3)),
                    );
                    *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, scale));
                }
            }
        });
        let dots = dots.map(|sums| {
            let mut dot = _mm256_hadd_epi32(sums[0], sums[1]);
            if PAIRS {
                dot = _mm256_hadd_epi32(dot, _mm256_hadd_epi32(sums[2], sums[3]));
            }
            dot
        });
        acc = accumulate_stripes(&w, bands, dots, acc);
    }
    acc.map(|v| finish_k8(v))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn accumulate_stripes<const N: usize, const PAIRS: bool, const XOR: bool>(
    w: &AffineKBlock<'_>,
    bands: &[StripedSlab8<PAIRS, XOR>; N],
    dots: [__m256i; N],
    acc: [__m256; N],
) -> [__m256; N] {
    let bases = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(w.bases)));
    let d = _mm256_set1_ps(_mm_cvtss_f32(bases));
    let dm = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(bases, bases));
    std::array::from_fn(|i| {
        bands[i].meta.accumulate_columns(
            dm,
            w.mins,
            _mm256_mul_ps(d, _mm256_cvtepi32_ps(dots[i])),
            acc[i],
        )
    })
}

pub(in crate::source) fn is_grid(kind: StoredTensorEncoding) -> bool {
    matches!(
        kind,
        Quantized(Iq1S | Iq1M | Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S)
    )
}

// GGML's eight-column integer contraction over original weight blocks.
pub(in crate::source) fn eight_dot<'a, const STRIPED: bool>(
    kind: StoredTensorEncoding,
    packs: &'a [QuantizedActivation; 8],
    batch: GgmlBatch,
) -> Option<impl Fn(&[u8]) -> [f32; 8] + 'a> {
    if !available() {
        return None;
    }
    enum Slabs<'a> {
        Small(Vec<small::Slab>),
        Borrowed([&'a [Q8KBlock]; 8], Vec<AffineSlab8<'a>>),
        Affine(Vec<StripedSlab8<true, false>>),
        Six(Vec<Q6Slab8>),
    }
    // Small blocks use the vector reduction even in dense prefill.
    // Reference Q4_0 has its own row-count-dependent reduction.
    let slabs = if STRIPED && batch == GgmlBatch::Vector {
        // SAFETY: AVX2 checked above.
        Slabs::Small(unsafe { small::prepare(kind, packs)? })
    } else {
        if batch != GgmlBatch::Tiled
            || !(matches!(kind, Quantized(Q4K | Q5K | Q6K)) || is_grid(kind))
        {
            return None;
        }
        let [a, b, c, d, e, f, g, h] = packs.each_ref().map(|pack| match pack {
            QuantizedActivation::Big(blocks) => Some(blocks.as_slice()),
            _ => None,
        });
        let columns = [a?, b?, c?, d?, e?, f?, g?, h?];
        let blocks = (0..columns[0].len()).map(|b| columns.map(|col| &col[b]));
        // SAFETY: AVX2 checked above. Only striped projections stage codes.
        match kind {
            Quantized(Q6K) if STRIPED => {
                Slabs::Six(blocks.map(|x| unsafe { stripe_q6(x) }).collect())
            }
            Quantized(Q4K | Q5K) if STRIPED => Slabs::Affine(
                blocks
                    .map(|x| unsafe { stripe(AffineSlab8::new(x)) })
                    .collect(),
            ),
            Quantized(Q4K | Q5K) => {
                Slabs::Borrowed(columns, blocks.map(AffineSlab8::new).collect())
            }
            _ => Slabs::Borrowed(columns, Vec::new()),
        }
    };
    // SAFETY: checked AVX2, FMA and F16C; each column has validated geometry.
    Some(move |row: &[u8]| unsafe {
        match &slabs {
            Slabs::Affine(striped) => {
                striped_row(kind, row, striped.as_chunks::<1>().0, [[0.; 8]])[0]
            }
            Slabs::Six(six) => striped_q6_dot(row, six),
            Slabs::Small(slabs) => small::dot(kind, row, slabs),
            Slabs::Borrowed(columns, plain) => k_columns::<8, true>(kind, row, *columns, plain),
        }
    })
}

// Exact slab path retained without a selector: L5 timings were mixed.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) mod affine_slabs;

#[inline]
#[target_feature(enable = "avx512f")]
fn join(lo: __m256i, hi: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

type Bands<'a> = [[&'a Q8KBlock; 8]; 2];

#[inline]
#[target_feature(enable = "avx512f")]
fn band_scales(bands: Bands<'_>) -> __m512 {
    let scales = bands.map(|band| band.map(|a| a.d));
    // SAFETY: two contiguous bands of eight FP32 scales.
    unsafe { _mm512_loadu_ps(scales.as_flattened().as_ptr()) }
}

#[inline]
#[target_feature(enable = "avx2,avx512f")]
fn band_sums(bands: Bands<'_>) -> [__m512i; 8] {
    // One signed sum pair per reader, in adjacent 16-code order.
    let [lo, hi] = bands.map(|band| transpose8(band.map(|a| sums(a))));
    std::array::from_fn(|g| join(lo[g], hi[g]))
}

fn paired_k_blocks(packs: &[QuantizedActivation; 16]) -> Option<impl Iterator<Item = Bands<'_>>> {
    let mut columns: [&[Q8KBlock]; 16] = [&[]; 16];
    for (dst, pack) in columns.iter_mut().zip(packs) {
        let QuantizedActivation::Big(blocks) = pack else {
            return None;
        };
        *dst = blocks;
    }
    Some((0..columns[0].len()).map(move |b| {
        std::array::from_fn(|band| std::array::from_fn(|j| &columns[8 * band + j][b]))
    }))
}

pub(in crate::source) fn grid32_dot(
    kind: StoredTensorEncoding,
    packs: &[QuantizedActivation; 32],
    batch: GgmlBatch,
) -> Option<impl Fn(&[u8]) -> [f32; 32]> {
    if batch != GgmlBatch::Tiled || !is_grid(kind) || !vnni() {
        return None;
    }
    let bands = packs.as_chunks::<16>().0.first_chunk::<2>().unwrap();
    // SAFETY: VNNI, AVX-512F, AVX2, FMA and F16C checked above.
    let tile = unsafe { paired_low::Grids::prepare(kind, bands)? };
    Some(move |row: &[u8]| {
        // SAFETY: same feature set as preparation.
        let out = unsafe { tile.dot(row) };
        *out.as_flattened().first_chunk().unwrap()
    })
}

pub(in crate::source) fn sixteen_dot(
    kind: StoredTensorEncoding,
    packs: &[QuantizedActivation; 16],
    batch: GgmlBatch,
) -> Option<impl Fn(&[u8]) -> [f32; 16] + '_> {
    use paired_low::Readers;
    enum Tile<A> {
        Affine(A),
        Q8(Vec<small::Q8Slab16<true>>),
        Q1(Vec<small::Q8Slab16<false>>),
        Q6(Vec<Readers>),
        Iq4Xs(Vec<Readers>),
        Grid(paired_low::Grids<1>),
        Low(Vec<paired_low::WithSums>),
    }
    let tile = if matches!(kind, Quantized(Q4K | Q5K)) {
        Tile::Affine(paired_affine::sixteen_dot(kind, packs, batch)?)
    } else {
        if !vnni() {
            return None;
        }
        // SAFETY: AVX2 and AVX-512F checked above.
        unsafe {
            let signed = || paired_low::prepare_signed(packs);
            match (kind, batch) {
                (Quantized(Q8_0), GgmlBatch::Vector) => Tile::Q8(small::prepare_q8(packs)?),
                (Quantized(Q1_0), GgmlBatch::Vector) if is_x86_feature_detected!("avx512bw") => {
                    Tile::Q1(small::prepare_q8(packs)?)
                }
                (Quantized(Q6K), GgmlBatch::Tiled) => Tile::Q6(signed()?),
                (Quantized(Iq4Xs), GgmlBatch::Tiled) => Tile::Iq4Xs(signed()?),
                (_, GgmlBatch::Tiled) if is_grid(kind) => Tile::Grid(paired_low::Grids::prepare(
                    kind,
                    std::array::from_ref(packs),
                )?),
                (Quantized(Q2K), GgmlBatch::Tiled) => Tile::Low(paired_low::prepare_low(packs)?),
                _ => return None,
            }
        }
    };
    // SAFETY: non-affine tiles require AVX2/FMA/F16C and AVX-512F/VNNI;
    // Q1 also requires AVX-512BW, checked above.
    Some(move |row: &[u8]| unsafe {
        match &tile {
            Tile::Affine(dot) => dot(row),
            Tile::Q8(slabs) => small::dot_q8(row, slabs),
            Tile::Q1(slabs) => small::dot_q1(row, slabs),
            Tile::Q6(slabs) => paired_low::q6_k(row, slabs),
            Tile::Iq4Xs(slabs) => paired_low::iq4_xs(row, slabs),
            Tile::Grid(slabs) => slabs.dot(row)[0],
            Tile::Low(slabs) => paired_low::q2_k(row, slabs),
        }
    })
}

// The original borrowed layout remains available without a selector.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) mod paired_affine;

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot_small<const N: usize>(
    kind: StoredTensorEncoding,
    batch: GgmlBatch,
    rows: usize,
    row: &[u8],
    xs: [&[Q8SmallBlock]; N],
    sign_q8: bool,
) -> [f32; N] {
    match kind {
        Quantized(Q1_0) => q1_0(row, xs),
        Quantized(Q2_0) => q2_0(row, xs),
        // tinyBLAS runs a single chain, not the vector dot's alternating pair.
        Quantized(Iq4Nl) if batch == GgmlBatch::Matrix => small_tile::<18, false, true, N>(row, xs),
        Quantized(Iq4Nl) => lookup4::<18, N>(row, xs, &low_bit::IQ4_LEVELS),
        Quantized(MxFp4) => lookup4::<17, N>(row, xs, &low_bit::FP4_LEVELS),
        Quantized(NvFp4) => nvfp4(row, xs),
        Quantized(Q5_0) => small_tile::<22, false, false, N>(row, xs),
        Quantized(Q5_1) => small_tile::<24, false, false, N>(row, xs),
        Quantized(Q4_0) if batch == GgmlBatch::Reference && rows.is_multiple_of(8) => {
            small_tile::<18, true, false, N>(row, xs)
        }
        Quantized(Q4_0) => small_tile::<18, false, false, N>(row, xs),
        Quantized(Q4_1) => small_tile::<20, false, false, N>(row, xs),
        Quantized(Q8_0) if !sign_q8 => small_tile::<34, false, false, N>(row, xs),
        Quantized(Q8_0) => small_tile::<34, false, true, N>(row, xs),
        _ => unreachable!("validated small-block columns"),
    }
}

// A column is one independent input. Decode each block once for the
// whole tile; one column uses the same kernel for GEMV and short tails.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot_k<const C: usize>(
    kind: StoredTensorEncoding,
    row: &[u8],
    blocks: [&[Q8KBlock]; C],
    tiled: bool,
) -> [f32; C] {
    match kind {
        Quantized(Iq4Xs) => iq4_xs(row, blocks, tiled),
        Quantized(Tq1_0) => ternary::<54, C>(row, blocks),
        Quantized(Tq2_0) => ternary::<66, C>(row, blocks),
        Quantized(Q2K) => low_k(
            row.as_chunks::<84>().0.iter().map(LowKBlock::q2),
            blocks,
            tiled,
        ),
        Quantized(Q3K) => low_k(
            row.as_chunks::<110>().0.iter().map(LowKBlock::q3),
            blocks,
            tiled,
        ),
        _ if tiled => k_columns::<C, true>(kind, row, blocks, &[]),
        _ => k_columns::<C, false>(kind, row, blocks, &[]),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn k_columns<const N: usize, const TILED: bool>(
    kind: StoredTensorEncoding,
    row: &[u8],
    xs: [&[Q8KBlock]; N],
    slabs: &[AffineSlab8<'_>],
) -> [f32; N] {
    match kind {
        Quantized(Q4K) => affine_k::<N, TILED>(
            row.as_chunks::<144>().0.iter().map(AffineKBlock::q4),
            xs,
            slabs,
        ),
        Quantized(Q5K) => affine_k::<N, TILED>(
            row.as_chunks::<176>().0.iter().map(AffineKBlock::q5),
            xs,
            slabs,
        ),
        Quantized(Q6K) => q6_k::<N, TILED>(row, xs),
        Quantized(Iq1S) => grid(iq::Iq1S, row, xs, TILED),
        Quantized(Iq1M) => grid(iq::Iq1M, row, xs, TILED),
        Quantized(Iq2Xxs) => grid(iq::Iq2Xxs, row, xs, TILED),
        Quantized(Iq2Xs) => grid(iq::Iq2Xs, row, xs, TILED),
        Quantized(Iq2S) => grid(iq::Iq2S, row, xs, TILED),
        Quantized(Iq3Xxs) => grid(iq::Iq3Xxs, row, xs, TILED),
        Quantized(Iq3S) => grid(iq::Iq3S, row, xs, TILED),
        _ => unreachable!("validated K-block columns"),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn small_codes<const BYTES: usize>(w: &[u8; BYTES]) -> (__m256i, __m256i) {
    let packed = w.last_chunk::<16>().unwrap();
    // SAFETY: exactly 16 bytes, unaligned.
    let v = unsafe { _mm_loadu_si128(packed.as_ptr().cast()) };
    let both = _mm256_set_m128i(_mm_srli_epi16::<4>(v), v);
    let bias = if matches!(BYTES, 20 | 24) {
        0
    } else if BYTES == 22 {
        16
    } else {
        8
    };
    let mut codes = _mm256_and_si256(both, _mm256_set1_epi8(15));
    if matches!(BYTES, 22 | 24) {
        let high = clear_bits(w[BYTES - 20..BYTES - 16].try_into().unwrap());
        codes = _mm256_or_si256(codes, _mm256_andnot_si256(high, _mm256_set1_epi8(16)));
    }
    (codes, _mm256_set1_epi8(bias))
}

// One weight block, N independent columns. The N=1 specialization is GEMV.
#[target_feature(enable = "avx2,fma,f16c")]
fn small_tile<const BYTES: usize, const SINGLE: bool, const SIGN_INPUT: bool, const N: usize>(
    row: &[u8],
    blocks: [&[Q8SmallBlock]; N],
) -> [f32; N] {
    let mut lanes = [_mm256_setzero_ps(); N];
    let mut sum = [0.0f32; N];
    let mut offset = [0.0f32; N];
    let ones = _mm256_set1_epi16(1);
    for (b, w) in row.as_chunks::<BYTES>().0.iter().enumerate() {
        // Q4_1 and Q5_1 have two half words. Never convert packed codes as FP16.
        let header = if matches!(BYTES, 20 | 24) {
            i32::from_le_bytes(w[..4].try_into().unwrap())
        } else {
            i32::from(u16::from_le_bytes([w[0], w[1]]))
        };
        let scales = _mm_cvtph_ps(_mm_cvtsi32_si128(header));
        let (codes, bias) = if SIGN_INPUT {
            let w = if BYTES == 34 {
                load(w.last_chunk::<32>().unwrap())
            } else {
                lookup_codes::<false>(w.last_chunk().unwrap(), &low_bit::IQ4_LEVELS)
            };
            (_mm256_abs_epi8(w), w)
        } else if BYTES == 34 {
            // Signed w = (w & 127) - (w & 128). Both unsigned parts
            // times signed pairs fit i16, even for -128 * -128. Widen
            // before subtracting, as the corrected pair may not fit.
            let v = load(w.last_chunk::<32>().unwrap());
            let sign = _mm256_set1_epi8(i8::MIN);
            (_mm256_andnot_si256(sign, v), _mm256_and_si256(sign, v))
        } else {
            small_codes(w)
        };
        for j in 0..N {
            let a = &blocks[j][b];
            let scale = _mm_cvtss_f32(scales) * a.d;
            if matches!(BYTES, 20 | 24) {
                offset[j] += _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(scales, scales)) * a.s;
            }
            let x = load_input(&a.qs);
            let dot = if SIGN_INPUT {
                // Q8_0 excludes -128 activations here. IQ4_NL weights
                // have magnitude <= 127. Both pairs fit signed words.
                let signed = _mm256_sign_epi8(x, bias);
                _mm256_madd_epi16(_mm256_maddubs_epi16(codes, signed), ones)
            } else {
                let products = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, x), ones);
                let correction = _mm256_madd_epi16(_mm256_maddubs_epi16(bias, x), ones);
                _mm256_sub_epi32(products, correction)
            };
            if SINGLE {
                let halves = _mm_add_epi32(
                    _mm256_castsi256_si128(dot),
                    _mm256_extracti128_si256::<1>(dot),
                );
                let pairs = _mm_add_epi32(halves, _mm_srli_si128::<8>(halves));
                let total = _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_srli_si128::<4>(pairs)));
                sum[j] = (total as f32).mul_add(scale, sum[j]);
            } else {
                lanes[j] =
                    _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(scale), lanes[j]);
            }
        }
    }
    if SINGLE {
        return sum;
    }
    for j in 0..N {
        sum[j] = sum8(lanes[j]);
        if matches!(BYTES, 20 | 24) {
            sum[j] += offset[j];
        }
    }
    sum
}

#[target_feature(enable = "avx2,fma")]
fn add_scaled(lanes: __m256, d: f32, dot: __m256i) -> __m256 {
    _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot), lanes)
}

#[target_feature(enable = "avx2")]
fn load(bytes: &[u8; 32]) -> __m256i {
    // SAFETY: one complete vector, no alignment requirement.
    unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
fn sums(a: &Q8KBlock) -> __m256i {
    // SAFETY: exactly sixteen i16 sums.
    unsafe { _mm256_loadu_si256(a.sums.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
fn sums32(a: &Q8KBlock) -> __m128i {
    // SAFETY: eight consecutive signed sums, no alignment requirement.
    unsafe { _mm_loadu_si128(a.sums32.as_ptr().cast()) }
}

// Q2_K, Q3_K and Q6_K: duplicate each half for lane-local shuffles.
#[target_feature(enable = "avx2")]
fn scale_banks(scales: __m256i) -> [__m256i; 2] {
    [
        _mm256_permute4x64_epi64::<0x44>(scales),
        _mm256_permute4x64_epi64::<0xee>(scales),
    ]
}

// One signed word per 128-bit lane, repeated for eight product pairs.
#[target_feature(enable = "avx2")]
fn scale_words(scales: __m256i, lo: usize, hi: usize) -> __m256i {
    let repeat = |i: usize| {
        let byte = 2 * i as u8;
        _mm_set1_epi16(i16::from_le_bytes([byte, byte + 1]))
    };
    _mm256_shuffle_epi8(scales, _mm256_set_m128i(repeat(hi), repeat(lo)))
}

#[target_feature(enable = "avx2")]
fn load_input(x: &[i8; 32]) -> __m256i {
    // SAFETY: one complete 32-byte activation group, unaligned.
    unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
fn products(codes: __m256i, x: &[i8; 32], scale: __m256i) -> __m256i {
    // Two 6-bit codes times signed bytes fit i16 before scaling and widening.
    _mm256_madd_epi16(_mm256_maddubs_epi16(codes, load_input(x)), scale)
}

#[target_feature(enable = "avx2")]
fn lookup_codes<const GROUP16: bool>(qs: &[u8; 16], levels: &[i8; 16]) -> __m256i {
    // SAFETY: fixed-size groups, all loads unaligned.
    let (packed, table) = unsafe {
        (
            _mm_loadu_si128(qs.as_ptr().cast()),
            _mm_loadu_si128(levels.as_ptr().cast()),
        )
    };
    let both = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
    let codes = _mm256_and_si256(both, _mm256_set1_epi8(15));
    // NVFP4 interleaves low/high nibbles per eight bytes, not sixteen.
    let codes = if GROUP16 {
        _mm256_permute4x64_epi64::<0xd8>(codes)
    } else {
        codes
    };
    _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table), codes)
}

#[target_feature(enable = "avx2")]
fn signed_pairs(w: __m256i, input: __m256i) -> __m256i {
    // Put the sign on the weight (never -128). Pairs fit i16.
    _mm256_maddubs_epi16(_mm256_abs_epi8(input), _mm256_sign_epi8(w, input))
}

#[target_feature(enable = "avx2")]
fn signed_dot(weights: __m256i, a: &Q8SmallBlock) -> __m256i {
    _mm256_madd_epi16(
        signed_pairs(weights, load_input(&a.qs)),
        _mm256_set1_epi16(1),
    )
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn float_dot(kind: ScalarDType, row: &[u8], input: &[f32], batch: GgmlBatch) -> f32 {
    if float::supports(input.len(), batch) {
        float::columns(kind, row, [input], batch)[0]
    } else {
        super::float::dot(kind, row, input, batch)
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn f8_e4m3(row: &[u8], input: &[f32]) -> f32 {
    super::dot_f8_e4m3(row, input)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn nvfp4<const C: usize>(row: &[u8], blocks: [&[Q8SmallBlock]; C]) -> [f32; C] {
    let mut lanes = [_mm256_setzero_ps(); C];
    for (b, w) in row.as_chunks::<36>().0.iter().enumerate() {
        let inputs = blocks.map(|col| &col.as_chunks::<2>().0[b]);
        for (g, qs) in w[4..].as_chunks::<16>().0.iter().enumerate() {
            let weights = lookup_codes::<true>(qs, &low_bit::FP4_LEVELS);
            let scales = _mm256_set_m128(
                _mm_set1_ps(low_bit::nv_scale(w[2 * g + 1])),
                _mm_set1_ps(low_bit::nv_scale(w[2 * g])),
            );
            for j in 0..C {
                let a = &inputs[j][g];
                let scale = _mm256_mul_ps(scales, _mm256_set1_ps(a.d));
                let dot = signed_dot(weights, a);
                lanes[j] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(dot), lanes[j]);
            }
        }
    }
    lanes.map(|v| sum8(v))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn lookup4<const N: usize, const C: usize>(
    row: &[u8],
    blocks: [&[Q8SmallBlock]; C],
    levels: &[i8; 16],
) -> [f32; C] {
    let weights = row.as_chunks::<N>().0;
    let even = weights.len() & !1;
    let decode = |w: &[u8; N]| {
        let d = if N == 17 {
            low_bit::mx_scale(w[0])
        } else {
            half(u16::from_le_bytes([w[0], w[1]]))
        };
        (d, lookup_codes::<false>(w.last_chunk().unwrap(), levels))
    };
    let mut sum = alternating(&weights[..even], |acc, b, w| {
        let (d, codes) = decode(w);
        for j in 0..C {
            let a = &blocks[j][b];
            acc[j] = add_scaled(acc[j], a.d * d, signed_dot(codes, a));
        }
    });
    if let Some(last) = weights.get(even) {
        let (d, codes) = decode(last);
        for j in 0..C {
            let a = &blocks[j][even];
            let dot = sum_i32(signed_dot(codes, a));
            sum[j] = (a.d * d).mul_add(dot as f32, sum[j]);
        }
    }
    sum
}

// IQ4_XS packs eight signed six-bit scales as four nibble pairs
// and one word of two-bit fields. Expand all eight in parallel.
#[target_feature(enable = "avx2")]
fn iq4_scales(w: &[u8; 136]) -> __m256i {
    let nibbles = _mm_cvtsi32_si128(i32::from_le_bytes(w[4..8].try_into().unwrap()));
    let pairs = _mm_cvtepu8_epi16(nibbles);
    let lo = _mm_or_si128(pairs, _mm_slli_epi16::<4>(pairs));
    let lo = _mm_cvtepu8_epi16(_mm_and_si128(lo, _mm_set1_epi8(15)));

    // Shift each field to bits 14..15, then down to bits 4..5.
    let high = _mm_set1_epi16(i16::from_le_bytes([w[2], w[3]]));
    let shifts = _mm_setr_epi16(1 << 14, 1 << 12, 1 << 10, 1 << 8, 64, 16, 4, 1);
    let hi = _mm_srli_epi16::<10>(_mm_mullo_epi16(high, shifts));
    let raw = _mm_or_si128(lo, _mm_and_si128(hi, _mm_set1_epi16(0x30)));
    _mm256_broadcastsi128_si256(_mm_sub_epi16(raw, _mm_set1_epi16(32)))
}

#[target_feature(enable = "avx2,fma,f16c")]
fn iq4_xs<const C: usize>(row: &[u8], blocks: [&[Q8KBlock]; C], tiled: bool) -> [f32; C] {
    let mut out = [0.; C];
    let mut lanes = [_mm256_setzero_ps(); C];
    for (b, w) in row.as_chunks::<136>().0.iter().enumerate() {
        let inputs = blocks.map(|x| &x[b]);
        let scales = iq4_scales(w);
        let mut dot = [_mm256_setzero_si256(); C];
        for (g, qs) in w[8..].as_chunks().0.iter().enumerate() {
            let weights = lookup_codes::<false>(qs, &low_bit::IQ4_LEVELS);
            let factors = scale_words(scales, g, g);
            for j in 0..C {
                let input = load_input(&inputs[j].qs.as_chunks::<32>().0[g]);
                let pairs = signed_pairs(weights, input);
                dot[j] = _mm256_add_epi32(dot[j], _mm256_madd_epi16(pairs, factors));
            }
        }
        let d = half(u16::from_le_bytes([w[0], w[1]]));
        for j in 0..C {
            let a = inputs[j];
            if tiled {
                out[j] = (d * sum_i32(dot[j]) as f32).mul_add(a.d, out[j]);
            } else {
                lanes[j] = add_scaled(lanes[j], a.d * d, dot[j]);
            }
        }
    }
    if tiled { out } else { lanes.map(|v| sum8(v)) }
}

#[target_feature(enable = "avx2")]
fn grid_shifts(shifts: [i8; 4]) -> __m256i {
    // Sign-extend each ±1 and set the low bit in all eight bytes.
    let signs = _mm256_cvtepi8_epi64(_mm_cvtsi32_si128(i32::from_le_bytes(
        shifts.map(|v| v as u8),
    )));
    _mm256_or_si256(signs, _mm256_set1_epi8(1))
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn grid_weights(group: &iq::Group, negative: [u8; 4], fold: bool) -> __m256i {
    // SAFETY: four 8-byte grid entries, shared across input columns.
    let entries = unsafe { _mm256_loadu_si256(group.codes.as_ptr().cast()) };
    if fold {
        // IQ1 tiled dots reduce 8*dot + shift before rounding. Fold
        // each ternary entry once for all columns (magnitude ≤ 9).
        let eighths = _mm256_sign_epi8(_mm256_set1_epi8(8), entries);
        _mm256_add_epi8(eighths, grid_shifts(group.shifts))
    } else {
        _mm256_sign_epi8(entries, packed_signs(negative.map(|x| !x)))
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
fn grid<const N: usize, G: Grid<N>, const C: usize>(
    _: G,
    row: &[u8],
    blocks: [&[Q8KBlock]; C],
    tiled: bool,
) -> [f32; C] {
    let fold = tiled && G::CORRECTION != Correction::None;
    let mut tile = _mm256_setzero_ps();
    let mut lanes = [_mm256_setzero_ps(); C];
    let mut delta = [_mm256_setzero_ps(); C];
    let mut scalar = [0.; C];
    for (b, w) in row.as_chunks::<N>().0.iter().enumerate() {
        let inputs = blocks.map(|x| &x[b]);
        let mut dot = [_mm256_setzero_si256(); C];
        let mut shifts = [_mm256_setzero_si256(); C];
        let mut shift = [0i32; C];
        for g in 0..8 {
            let (group, negative) = G::packed_group(w, g);
            let factors = _mm256_set_m128i(
                _mm_set1_epi16(group.scales[1]),
                _mm_set1_epi16(group.scales[0]),
            );
            let weights = grid_weights(&group, negative, fold);
            for j in 0..C {
                let input = load_input(&inputs[j].qs.as_chunks::<32>().0[g]);
                let pairs = signed_pairs(weights, input);
                dot[j] = _mm256_add_epi32(dot[j], _mm256_madd_epi16(pairs, factors));
                if tiled {
                    continue;
                }
                match G::CORRECTION {
                    Correction::None => {}
                    Correction::PerBlock => {
                        let sum = i32::from(inputs[j].sums32[g]);
                        shift[j] += sum * i32::from(group.scales[0]) * i32::from(group.shifts[0]);
                    }
                    Correction::PerLane => {
                        let signed = _mm256_sign_epi8(input, grid_shifts(group.shifts));
                        let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), signed);
                        shifts[j] = _mm256_add_epi32(shifts[j], _mm256_madd_epi16(pairs, factors));
                    }
                }
            }
        }
        let scale = half(G::scale(w));
        if tiled {
            let d = scale * if fold { 0.125 } else { G::FACTOR };
            if C == 8 {
                tile = _mm256_fmadd_ps(scale_k8(d, &dot), scales_k8(&inputs), tile);
            } else {
                for j in 0..C {
                    let block = d * sum_i32(dot[j]) as f32;
                    scalar[j] = block.mul_add(inputs[j].d, scalar[j]);
                }
            }
            continue;
        }
        for j in 0..C {
            let a = inputs[j];
            let d = a.d * scale;
            lanes[j] = add_scaled(lanes[j], d, dot[j]);
            match G::CORRECTION {
                Correction::None => {}
                Correction::PerBlock => scalar[j] = d.mul_add(shift[j] as f32, scalar[j]),
                Correction::PerLane => delta[j] = add_scaled(delta[j], d, shifts[j]),
            }
        }
    }
    if tiled {
        return if C == 8 { finish_k8(tile) } else { scalar };
    }
    std::array::from_fn(|j| match G::CORRECTION {
        Correction::None => sum8(lanes[j]) * G::FACTOR,
        Correction::PerBlock => sum8(lanes[j]) + 0.125 * scalar[j],
        Correction::PerLane => sum8(lanes[j]) + 0.125 * sum8(delta[j]),
    })
}

#[target_feature(enable = "avx2")]
fn trits(v: __m256i) -> __m256i {
    // floor(3*v/256) via unsigned thresholds 86, 171.
    let signed = _mm256_xor_si256(v, _mm256_set1_epi8(i8::MIN));
    let first = _mm256_cmpgt_epi8(signed, _mm256_set1_epi8(-43));
    let second = _mm256_cmpgt_epi8(signed, _mm256_set1_epi8(42));
    _mm256_sub_epi8(_mm256_setzero_si256(), _mm256_add_epi8(first, second))
}

#[target_feature(enable = "avx2")]
fn tq1_groups(w: &[u8]) -> [__m256i; 8] {
    let mut v = load(w.first_chunk().unwrap());
    let mut groups = [_mm256_setzero_si256(); 8];
    for g in &mut groups[..5] {
        *g = trits(v);
        v = _mm256_add_epi8(v, _mm256_add_epi8(v, v));
    }
    let tail = w[32..].first_chunk::<16>().unwrap();
    // SAFETY: one complete 16-byte stripe, unaligned.
    let mut lo = unsafe { _mm_loadu_si128(tail.as_ptr().cast()) };
    for g in &mut groups[5..7] {
        let hi = _mm_add_epi8(lo, _mm_add_epi8(lo, lo));
        *g = trits(_mm256_set_m128i(hi, lo));
        lo = _mm_add_epi8(hi, _mm_add_epi8(hi, hi));
    }
    let last = i32::from_le_bytes(w[48..52].try_into().unwrap());
    let repeated = _mm256_cvtepu8_epi16(_mm_set1_epi32(last));
    let powers = _mm256_setr_epi16(1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27);
    let digits = _mm256_and_si256(_mm256_mullo_epi16(repeated, powers), _mm256_set1_epi16(255));
    let hi = _mm_packus_epi16(
        _mm256_castsi256_si128(digits),
        _mm256_extracti128_si256::<1>(digits),
    );
    groups[7] = trits(_mm256_set_m128i(hi, lo));
    groups
}

#[target_feature(enable = "avx2,fma,f16c")]
fn ternary<const N: usize, const C: usize>(row: &[u8], blocks: [&[Q8KBlock]; C]) -> [f32; C] {
    let mut lanes = [_mm256_setzero_ps(); C];
    let ones = _mm256_set1_epi16(1);
    for (b, w) in row.as_chunks::<N>().0.iter().enumerate() {
        let inputs = blocks.map(|x| &x[b]);
        // A trit is stored as value + 1. Each correction lane pairs two
        // neighboring 16-code sums, already available in the activation.
        let mut dot = inputs
            .map(|a| _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_cvtepi16_epi32(sums32(a))));
        let groups = if N == 54 {
            tq1_groups(w)
        } else {
            two_bit_groups(w.first_chunk().unwrap())
        };
        for (g, codes) in groups.into_iter().enumerate() {
            for j in 0..C {
                let x = &inputs[j].qs.as_chunks::<32>().0[g];
                dot[j] = _mm256_add_epi32(dot[j], products(codes, x, ones));
            }
        }
        let d = half(u16::from_le_bytes(*w.last_chunk().unwrap()));
        for j in 0..C {
            let scale = inputs[j].d * d;
            lanes[j] = add_scaled(lanes[j], scale, dot[j]);
        }
    }
    lanes.map(|v| sum8(v))
}

// TQ2_0 and the low planes of Q2_K and Q3_K use the same two stripes.
#[target_feature(enable = "avx2")]
fn two_bit_groups(bytes: &[u8; 64]) -> [__m256i; 8] {
    let mut groups = [_mm256_setzero_si256(); 8];
    for (stripe, out) in bytes.as_chunks().0.iter().zip(groups.chunks_exact_mut(4)) {
        let mut packed = load(stripe);
        for codes in out {
            *codes = _mm256_and_si256(packed, _mm256_set1_epi8(3));
            packed = _mm256_srli_epi16::<2>(packed);
        }
    }
    groups
}

#[inline]
#[target_feature(enable = "avx2")]
fn for_low_groups(w: &LowKBlock<'_>, mut visit: impl FnMut(usize, __m256i, __m256i)) {
    // SAFETY: sixteen signed subscales, one per 16 codes.
    let sub = unsafe { _mm_loadu_si128(w.scales.as_ptr().cast()) };
    let banks = scale_banks(_mm256_cvtepi8_epi16(sub));
    for (g, codes) in two_bit_groups(w.low).into_iter().enumerate() {
        let i = 2 * (g % 4);
        visit(g, codes, scale_words(banks[g / 4], i, i + 1));
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn low_k<'a, const C: usize>(
    weights: impl Iterator<Item = LowKBlock<'a>>,
    blocks: [&[Q8KBlock]; C],
    tiled: bool,
) -> [f32; C] {
    let mut out = [0.; C];
    let mut lanes = [_mm256_setzero_ps(); C];
    for (b, w) in weights.enumerate() {
        let inputs = blocks.map(|x| &x[b]);
        let mut minimum = None;
        let mut high = match w.extra {
            LowKExtra::Minima { d, mins } => {
                // SAFETY: sixteen one-byte minimum factors, unaligned.
                let m = unsafe { _mm_loadu_si128(mins.as_ptr().cast()) };
                let factors = _mm256_cvtepu8_epi16(m);
                let offsets = inputs.map(|a| _mm256_madd_epi16(sums(a), factors));
                let dm = half(d);
                if tiled {
                    minimum = Some((dm, offsets.map(|v| sum_i32(v))));
                } else {
                    for j in 0..C {
                        lanes[j] = add_scaled(lanes[j], -inputs[j].d * dm, offsets[j]);
                    }
                }
                None
            }
            LowKExtra::High(bits) => Some(load(bits)),
        };
        let mut dot = [_mm256_setzero_si256(); C];
        for_low_groups(&w, |g, codes, factors| {
            let bias = high.as_mut().map(|bits| {
                let clear = _mm256_andnot_si256(*bits, _mm256_set1_epi8(1));
                *bits = _mm256_srli_epi16::<1>(*bits);
                _mm256_slli_epi16::<2>(clear)
            });
            for j in 0..C {
                let x = load_input(&inputs[j].qs.as_chunks::<32>().0[g]);
                let mut pairs = _mm256_maddubs_epi16(codes, x);
                if let Some(bias) = bias {
                    // Q3_K: subtract four for each clear high bit before scaling.
                    pairs = _mm256_sub_epi16(pairs, _mm256_maddubs_epi16(bias, x));
                }
                dot[j] = _mm256_add_epi32(dot[j], _mm256_madd_epi16(pairs, factors));
            }
        });
        let d = half(w.d);
        for j in 0..C {
            let a = inputs[j];
            if tiled {
                let mut block = d * sum_i32(dot[j]) as f32;
                if let Some((dm, offsets)) = minimum {
                    block = (-dm).mul_add(offsets[j] as f32, block);
                }
                out[j] = block.mul_add(a.d, out[j]);
            } else {
                lanes[j] = add_scaled(lanes[j], a.d * d, dot[j]);
            }
        }
    }
    if tiled { out } else { lanes.map(|v| sum8(v)) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn for_affine_groups(w: &AffineKBlock<'_>, mut visit: impl FnMut(usize, __m256i, __m256i)) {
    let mask = _mm256_set1_epi8(15);
    let scales = _mm256_set1_epi64x(i64::from_le_bytes(w.scales));
    let mut high = w.high.map_or(_mm256_setzero_si256(), |h| load(h));
    for (pair, bytes) in w.low.as_chunks::<32>().0.iter().enumerate() {
        let v = load(bytes);
        for (half, bits) in [v, _mm256_srli_epi16::<4>(v)].into_iter().enumerate() {
            let group = 2 * pair + half;
            let mut codes = _mm256_and_si256(bits, mask);
            if w.high.is_some() {
                let bit = _mm256_and_si256(high, _mm256_set1_epi8(1));
                codes = _mm256_or_si256(codes, _mm256_slli_epi16::<4>(bit));
                high = _mm256_srli_epi16::<1>(high);
            }
            // VPSHUFB selects the scale byte and zeros each word's high byte.
            let index = _mm256_set1_epi16(i16::from_le_bytes([group as u8, 0x80]));
            visit(group, codes, _mm256_shuffle_epi8(scales, index));
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn affine_k<'a, const N: usize, const TILED: bool>(
    weights: impl Iterator<Item = AffineKBlock<'a>>,
    blocks: [&[Q8KBlock]; N],
    slabs: &[AffineSlab8<'_>],
) -> [f32; N] {
    let mut lanes = [_mm256_setzero_ps(); N];
    let mut mins = [_mm_setzero_ps(); N];
    let mut out = [0.; N];
    let mut tile = _mm256_setzero_ps();
    for (b, w) in weights.enumerate() {
        let slab = if TILED && N == 8 {
            Some(&slabs[b])
        } else {
            None
        };
        let inputs = if let Some(slab) = slab {
            std::array::from_fn(|j| slab.columns[j])
        } else {
            blocks.map(|column| &column[b])
        };
        let mut dot = [_mm256_setzero_si256(); N];
        for_affine_groups(&w, |group, codes, scale| {
            for j in 0..N {
                let x = &inputs[j].qs.as_chunks::<32>().0[group];
                dot[j] = _mm256_add_epi32(dot[j], products(codes, x, scale));
            }
        });
        let bases = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(w.bases)));
        let d = _mm_cvtss_f32(bases);
        let dm = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(bases, bases));
        if let Some(slab) = slab {
            tile = slab.accumulate(d, dm, w.mins, &dot, tile);
            continue;
        }
        let m = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(w.mins)));
        let correction = |a: &Q8KBlock| _mm_madd_epi16(sums32(a), m);
        for j in 0..N {
            let a = inputs[j];
            let correction = correction(a);
            if TILED {
                let scaled = d * sum_i32(dot[j]) as f32;
                let block = (-dm).mul_add(sum_i32x4(correction) as f32, scaled);
                out[j] = block.mul_add(a.d, out[j]);
                continue;
            }
            lanes[j] = add_scaled(lanes[j], a.d * d, dot[j]);
            let dm = -a.d * dm;
            if w.high.is_some() {
                let total = _mm_cvtsi32_si128(sum_i32x4(correction));
                mins[j] = _mm_fmadd_ss(_mm_set_ss(dm), _mm_cvtepi32_ps(total), mins[j]);
            } else {
                mins[j] = _mm_fmadd_ps(_mm_set1_ps(dm), _mm_cvtepi32_ps(correction), mins[j]);
            }
        }
    }
    if TILED {
        return if N == 8 { finish_k8(tile) } else { out };
    }
    for j in 0..N {
        out[j] = sum8(lanes[j]) + sum4(mins[j]);
    }
    out
}

#[target_feature(enable = "avx2")]
fn sum_i32x4(x: __m128i) -> i32 {
    let pairs = _mm_add_epi32(x, _mm_srli_si128::<8>(x));
    _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_srli_si128::<4>(pairs)))
}

#[target_feature(enable = "avx2")]
fn sum_i32(x: __m256i) -> i32 {
    sum_i32x4(_mm_add_epi32(
        _mm256_castsi256_si128(x),
        _mm256_extracti128_si256::<1>(x),
    ))
}

// Horizontal integer sums in column order, as in GGML's AVX2 microtile.
#[target_feature(enable = "avx2")]
#[inline]
fn scale_k8(d: f32, dot: &[__m256i]) -> __m256 {
    let &[a, b, c, d0, e, f, g, h] = dot else {
        unreachable!("eight contracted columns")
    };
    let lo = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d0));
    let hi = _mm256_hadd_epi32(_mm256_hadd_epi32(e, f), _mm256_hadd_epi32(g, h));
    scale_halves(d, lo, hi)
}

#[target_feature(enable = "avx2")]
#[inline]
fn scale_halves(d: f32, lo: __m256i, hi: __m256i) -> __m256 {
    let sums = _mm256_add_epi32(
        _mm256_permute2x128_si256::<0x20>(lo, hi),
        _mm256_permute2x128_si256::<0x31>(lo, hi),
    );
    _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sums))
}

#[target_feature(enable = "avx2")]
#[inline]
fn scales_k8(inputs: &[&Q8KBlock]) -> __m256 {
    let &[a, b, c, d, e, f, g, h] = inputs else {
        unreachable!("eight activation scales")
    };
    _mm256_setr_ps(a.d, b.d, c.d, d.d, e.d, f.d, g.d, h.d)
}

#[target_feature(enable = "avx2")]
#[inline]
fn finish_k8<const N: usize>(tile: __m256) -> [f32; N] {
    let mut out = [0.; N];
    let dst = out.first_chunk_mut::<8>().expect("eight result columns");
    // SAFETY: one complete unaligned vector.
    unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), tile) };
    out
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn q6_scales(w: &[u8; 210]) -> (f32, __m256i) {
    let d = i32::from(u16::from_le_bytes([w[208], w[209]]));
    let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d)));
    let scales: &[u8; 16] = w[192..208].try_into().unwrap();
    // SAFETY: sixteen signed subscales, one per 16 codes.
    let sub = unsafe { _mm_loadu_si128(scales.as_ptr().cast()) };
    (d, _mm256_cvtepi8_epi16(sub))
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn for_q6_groups(w: &[u8; 210], mut visit: impl FnMut(usize, __m256i, __m256i)) -> (f32, __m256i) {
    let (d, sub16) = q6_scales(w);
    let planes = w.as_chunks::<32>().0;
    for (half, scales) in scale_banks(sub16).into_iter().enumerate() {
        let mut high = load(&planes[4 + half]);
        let x = load(&planes[2 * half]);
        let y = load(&planes[2 * half + 1]);
        for (j, v) in [x, y, _mm256_srli_epi16::<4>(x), _mm256_srli_epi16::<4>(y)]
            .into_iter()
            .enumerate()
        {
            let lo = _mm256_and_si256(v, _mm256_set1_epi8(15));
            let hi = _mm256_and_si256(high, _mm256_set1_epi8(3));
            high = _mm256_srli_epi16::<2>(high);
            let codes = _mm256_or_si256(lo, _mm256_slli_epi16::<4>(hi));
            visit(4 * half + j, codes, scale_words(scales, 2 * j, 2 * j + 1));
        }
    }
    (d, sub16)
}

// Two adjacent groups per vector. Fold their integer lanes before the
// original 16-code zero-point correction and eight independent FP32 FMAs.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vnni")]
pub(super) fn q6_vector(row: &[u8], blocks: &[Q8KBlock]) -> f32 {
    let mut lanes = _mm256_setzero_ps();
    // One index per 128-bit lane: eight product pairs share a subscale.
    const S: i64 = 0x0001_0001_0001_0001;
    let indices = _mm512_setr_epi64(0, 0, S, S, 2 * S, 2 * S, 3 * S, 3 * S);
    for (w, a) in row.as_chunks::<210>().0.iter().zip(blocks) {
        let (d, sub) = q6_scales(w);
        let mut dot = _mm512_setzero_si512();
        let planes = w.as_chunks::<32>().0;
        for half in 0..2 {
            let h = _mm512_broadcast_i64x4(load(&planes[4 + half]));
            let high = _mm512_mask_srli_epi16::<2>(h, 0xffff0000, h);
            // SAFETY: a full 64-byte low plane, unaligned.
            let low = unsafe { _mm512_loadu_si512(w.as_chunks::<64>().0[half].as_ptr().cast()) };
            for (j, (l, h)) in [
                (low, high),
                (_mm512_srli_epi16::<4>(low), _mm512_srli_epi16::<4>(high)),
            ]
            .into_iter()
            .enumerate()
            {
                let g = 2 * half + j;
                let lo = _mm512_and_si512(l, _mm512_set1_epi8(15));
                let hi = _mm512_and_si512(h, _mm512_set1_epi8(3));
                let codes = _mm512_or_si512(lo, _mm512_slli_epi16::<4>(hi));
                let index = _mm512_add_epi16(indices, _mm512_set1_epi16(4 * g as i16));
                let scales = _mm512_permutexvar_epi16(index, _mm512_castsi256_si512(sub));
                // SAFETY: one full 64-code group. Two products fit a signed word.
                let x = unsafe { _mm512_loadu_si512(a.qs.as_chunks::<64>().0[g].as_ptr().cast()) };
                dot = _mm512_dpwssd_epi32(dot, _mm512_maddubs_epi16(codes, x), scales);
            }
        }
        let total = _mm256_add_epi32(
            _mm512_castsi512_si256(dot),
            _mm512_extracti64x4_epi64::<1>(dot),
        );
        let correction = _mm256_slli_epi32::<5>(_mm256_madd_epi16(sums(a), sub));
        lanes = add_scaled(lanes, a.d * d, _mm256_sub_epi32(total, correction));
    }
    sum8(lanes)
}

// Q6_K scales change at 16 codes. Pair two tokens inside each
// 128-bit half so both products feeding madd use the same subscale.
struct Q6Slab8 {
    sums: [__m256i; 8],
    scales: __m256,
    codes: [[[__m256i; 2]; 4]; 8],
}

#[target_feature(enable = "avx2")]
fn stripe_q6(columns: [&Q8KBlock; 8]) -> Q6Slab8 {
    let codes = std::array::from_fn(|g| {
        std::array::from_fn(|i| {
            let [a, b] =
                [2 * i, 2 * i + 1].map(|j| load_input(&columns[j].qs.as_chunks::<32>().0[g]));
            [
                _mm256_blend_epi32::<0xcc>(a, b),
                _mm256_shuffle_epi32::<0x4e>(_mm256_blend_epi32::<0xcc>(b, a)),
            ]
        })
    });
    Q6Slab8 {
        sums: columns.map(|x| sums(x)),
        scales: scales_k8(&columns),
        codes,
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn striped_q6_dot(row: &[u8], slabs: &[Q6Slab8]) -> [f32; 8] {
    let mut acc = _mm256_setzero_ps();
    for (w, slab) in row.as_chunks::<210>().0.iter().zip(slabs) {
        let mut dot = [_mm256_setzero_si256(); 4];
        let (d, sub) = for_q6_groups(w, |g, codes, scale| {
            let swap = _mm256_shuffle_epi32::<0x4e>(codes);
            accumulate_pairs(&mut dot, &slab.codes[g], codes, swap, scale);
        });
        // Add the -32 zero point in the same two-token lane order.
        for (s, [a, b]) in dot.iter_mut().zip(slab.sums.as_chunks::<2>().0) {
            let correction =
                _mm256_hadd_epi32(_mm256_madd_epi16(*a, sub), _mm256_madd_epi16(*b, sub));
            *s = _mm256_sub_epi32(*s, _mm256_slli_epi32::<5>(correction));
        }
        let lo = _mm256_hadd_epi32(dot[0], dot[1]);
        let hi = _mm256_hadd_epi32(dot[2], dot[3]);
        let scaled = scale_halves(d, lo, hi);
        acc = _mm256_fmadd_ps(slab.scales, scaled, acc);
    }
    finish_k8(acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn q6_k<const N: usize, const TILED: bool>(row: &[u8], blocks: [&[Q8KBlock]; N]) -> [f32; N] {
    let mut out = [0.; N];
    let mut tile = _mm256_setzero_ps();
    let mut lanes = [_mm256_setzero_ps(); N];
    for (b, w) in row.as_chunks::<210>().0.iter().enumerate() {
        let inputs = blocks.map(|column| &column[b]);
        let mut dot = [_mm256_setzero_si256(); N];
        let (d, sub16) = for_q6_groups(w, |g, codes, subscales| {
            for col in 0..N {
                let x = &inputs[col].qs.as_chunks::<32>().0[g];
                dot[col] = _mm256_add_epi32(dot[col], products(codes, x, subscales));
            }
        });
        let correct = |sum, a: &Q8KBlock| {
            let offsets = _mm256_madd_epi16(sums(a), sub16);
            _mm256_sub_epi32(sum, _mm256_slli_epi32::<5>(offsets))
        };
        if TILED && N == 8 {
            let corrected: [_; N] = std::array::from_fn(|j| correct(dot[j], inputs[j]));
            tile = _mm256_fmadd_ps(scales_k8(&inputs), scale_k8(d, &corrected), tile);
            continue;
        }
        for j in 0..N {
            let corrected = correct(dot[j], inputs[j]);
            if TILED {
                let block = d * sum_i32(corrected) as f32;
                out[j] = block.mul_add(inputs[j].d, out[j]);
                continue;
            }
            lanes[j] = add_scaled(lanes[j], inputs[j].d * d, corrected);
        }
    }
    if TILED {
        return if N == 8 { finish_k8(tile) } else { out };
    }
    for j in 0..N {
        out[j] = sum8(lanes[j]);
    }
    out
}
