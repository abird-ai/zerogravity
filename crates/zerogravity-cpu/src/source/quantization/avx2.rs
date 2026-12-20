//! Direct GGUF blocks. Same integer groups and floating reduction as the
//! portable source dots; no weight repack or widened weight cache.
mod float;
mod small;
// GGML 4×2 retained for comparison; eight-column stripes won on L5.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) mod q8;

use super::{
    AffineKBlock, GgmlBatch, LowKBlock, LowKExtra, Q8KBlock, Q8SmallBlock, QuantizedActivation,
    iq::{self, Correction, Grid},
    low_bit,
};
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

// GGML quantize_row_q8_0, extended to preserve Q8_K's first-sign rule.
// Inputs are finite. Find the first matching lane only for signed scales.
#[target_feature(enable = "avx2")]
#[inline]
fn peak<const N: usize, const SIGNED: bool>(input: &[f32; N]) -> f32 {
    let chunks = input.as_chunks::<8>().0;
    let abs = |x: &[f32; 8]| {
        // SAFETY: one complete unaligned vector.
        _mm256_andnot_ps(_mm256_set1_ps(-0.), unsafe { _mm256_loadu_ps(x.as_ptr()) })
    };
    const {
        assert!(N.is_multiple_of(32));
    }
    let mut peaks = [_mm256_setzero_ps(); 4];
    for block in chunks.as_chunks::<4>().0 {
        for (peak, x) in peaks.iter_mut().zip(block) {
            *peak = _mm256_max_ps(*peak, abs(x));
        }
    }
    let [a, b, c, d] = peaks;
    let max = _mm256_max_ps(_mm256_max_ps(a, b), _mm256_max_ps(c, d));
    let halves = _mm_max_ps(_mm256_castps256_ps128(max), _mm256_extractf128_ps::<1>(max));
    let pairs = _mm_max_ps(halves, _mm_movehl_ps(halves, halves));
    let peak = _mm_cvtss_f32(_mm_max_ss(pairs, _mm_movehdup_ps(pairs)));
    if SIGNED && peak != 0. {
        let target = _mm256_set1_ps(peak);
        for chunk in chunks {
            let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(abs(chunk), target));
            if mask != 0 {
                return chunk[mask.trailing_zeros() as usize];
            }
        }
    }
    peak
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
        // SAFETY: 32 consecutive signed codes.
        let codes = unsafe { _mm256_loadu_si256(x.as_ptr().cast()) };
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

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot(
    kind: StoredTensorEncoding,
    repacked: bool,
    row: &[u8],
    blocks: &[Q8SmallBlock],
    sign_q8: bool,
) -> f32 {
    match kind {
        Quantized(Iq4Nl) => lookup4::<18>(row, blocks, &low_bit::IQ4_LEVELS),
        Quantized(MxFp4) => lookup4::<17>(row, blocks, &low_bit::FP4_LEVELS),
        Quantized(NvFp4) => nvfp4(row, blocks),
        Quantized(Q1_0) => q1_0(row, blocks),
        Quantized(Q2_0) => q2_0(row, blocks),
        Quantized(Q8_0) if !sign_q8 => small_tile::<34, false, false, 1>(row, [blocks])[0],
        Quantized(Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0) => {
            small_columns(kind, repacked, row, [blocks])[0]
        }
        _ => unreachable!("validated small-block activation"),
    }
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

#[target_feature(enable = "avx2,fma,f16c")]
fn q1_0(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let ones = _mm256_set1_epi8(1);
    let mut lanes = _mm256_setzero_ps();
    for (w, group) in row
        .as_chunks::<18>()
        .0
        .iter()
        .zip(blocks.as_chunks::<4>().0)
    {
        let d = half(u16::from_le_bytes([w[0], w[1]]));
        let mut sub = _mm256_setzero_ps();
        for (&bytes, a) in w[2..].as_chunks::<4>().0.iter().zip(group) {
            let neg = clear_bits(bytes);
            // SAFETY: one complete unaligned 32-byte activation group.
            let input = unsafe { _mm256_loadu_si256(a.qs.as_ptr().cast()) };
            let signed = _mm256_sign_epi8(input, _mm256_or_si256(neg, ones));
            let dot = _mm256_madd_epi16(_mm256_maddubs_epi16(ones, signed), _mm256_set1_epi16(1));
            sub = _mm256_fmadd_ps(_mm256_set1_ps(a.d), _mm256_cvtepi32_ps(dot), sub);
        }
        lanes = _mm256_fmadd_ps(_mm256_set1_ps(d), sub, lanes);
    }
    sum8(lanes)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn q2_0(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let mut acc = [_mm256_setzero_ps(); 2];
    for (b, (w, group)) in row
        .as_chunks::<18>()
        .0
        .iter()
        .zip(blocks.as_chunks::<2>().0)
        .enumerate()
    {
        let d = half(u16::from_le_bytes([w[0], w[1]]));
        for (&bytes, a) in w[2..].as_chunks::<8>().0.iter().zip(group) {
            // Spread each byte's four consecutive codes into an i32 lane.
            let v = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(bytes)));
            let v = _mm256_or_si256(v, _mm256_slli_epi32::<12>(v));
            let v = _mm256_or_si256(v, _mm256_slli_epi32::<6>(v));
            let codes = _mm256_and_si256(v, _mm256_set1_epi8(3));
            // SAFETY: one complete unaligned 32-byte activation group.
            let input = unsafe { _mm256_loadu_si256(a.qs.as_ptr().cast()) };
            let pairs = _mm256_sub_epi16(
                _mm256_maddubs_epi16(codes, input),
                _mm256_maddubs_epi16(_mm256_set1_epi8(1), input),
            );
            let dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            acc[b % 2] =
                _mm256_fmadd_ps(_mm256_set1_ps(d * a.d), _mm256_cvtepi32_ps(dot), acc[b % 2]);
        }
    }
    sum8(_mm256_add_ps(acc[0], acc[1]))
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
        (Quantized(Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0), [Small(a), Small(b), Small(c), Small(d)]) => {
            Columns::Short([a, b, c, d])
        }
        (Quantized(Q4K | Q5K | Q6K), [Big(a), Big(b), Big(c), Big(d)]) => {
            Columns::Long([a, b, c, d])
        }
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
    let repacked = batch == GgmlBatch::Reference && rows.is_multiple_of(8);
    // SAFETY: checked all three features before handing out the closure.
    Some(move |row: &[u8]| unsafe {
        match columns {
            Columns::Short(xs) => small_columns(kind, repacked, row, xs),
            Columns::Long(xs) => k_tile(kind, row, xs, tiled_k),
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
        let pairs = std::array::from_fn(|p| {
            std::array::from_fn(|i| {
                let sums = &columns[i / 2].sums;
                let g = p * 4 + (i % 2) * 2;
                sums[g] + sums[g + 1]
            })
        });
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
            let [a, b, c, d] = [0, 1, 4, 5].map(|i| {
                let x = &columns[2 * part + i].qs.as_chunks::<32>().0[g];
                // SAFETY: complete 32-byte activation group.
                unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
            });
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
        let bases = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(w.bases)));
        let d = _mm256_set1_ps(_mm_cvtss_f32(bases));
        let dm = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(bases, bases));
        acc = std::array::from_fn(|i| {
            let sums = dots[i];
            let mut dot = _mm256_hadd_epi32(sums[0], sums[1]);
            if PAIRS {
                dot = _mm256_hadd_epi32(dot, _mm256_hadd_epi32(sums[2], sums[3]));
            }
            bands[i].meta.accumulate_columns(
                dm,
                w.mins,
                _mm256_mul_ps(d, _mm256_cvtepi32_ps(dot)),
                acc[i],
            )
        });
    }
    acc.map(|v| finish_k8(v))
}

// Transpose eight 32-byte activation rows in four-code groups.
#[target_feature(enable = "avx2")]
#[inline]
fn transpose8(x: [__m256i; 8]) -> [__m256i; 8] {
    let a = std::array::from_fn::<_, 8, _>(|i| {
        let j = i / 2 * 2;
        if i % 2 == 0 {
            _mm256_unpacklo_epi32(x[j], x[j + 1])
        } else {
            _mm256_unpackhi_epi32(x[j], x[j + 1])
        }
    });
    let b = std::array::from_fn::<_, 8, _>(|i| {
        let j = i / 4 * 4 + (i / 2 % 2);
        if i % 2 == 0 {
            _mm256_unpacklo_epi64(a[j], a[j + 2])
        } else {
            _mm256_unpackhi_epi64(a[j], a[j + 2])
        }
    });
    std::array::from_fn(|i| {
        let j = i % 4;
        if i < 4 {
            _mm256_permute2x128_si256::<0x20>(b[j], b[j + 4])
        } else {
            _mm256_permute2x128_si256::<0x31>(b[j], b[j + 4])
        }
    })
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
        if batch != GgmlBatch::Tiled || !matches!(kind, Quantized(Q4K | Q5K | Q6K)) {
            return None;
        }
        let [a, b, c, d, e, f, g, h] = packs.each_ref().map(|pack| match pack {
            QuantizedActivation::Big(blocks) => Some(blocks.as_slice()),
            _ => None,
        });
        let columns = [a?, b?, c?, d?, e?, f?, g?, h?];
        let blocks = (0..columns[0].len()).map(|b| columns.map(|col| &col[b]));
        // SAFETY: AVX2 checked above. Only direct projections stage codes.
        match kind {
            Quantized(Q6K) if STRIPED => {
                Slabs::Six(blocks.map(|x| unsafe { stripe_q6(x) }).collect())
            }
            Quantized(Q6K) => Slabs::Borrowed(columns, Vec::new()),
            _ if STRIPED => Slabs::Affine(
                blocks
                    .map(|x| unsafe { stripe(AffineSlab8::new(x)) })
                    .collect(),
            ),
            _ => Slabs::Borrowed(columns, blocks.map(AffineSlab8::new).collect()),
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

pub(in crate::source) use paired_affine::sixteen_dot;

// The original borrowed layout remains available without a selector.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) mod paired_affine;

#[target_feature(enable = "avx2,fma,f16c")]
fn small_columns<const N: usize>(
    kind: StoredTensorEncoding,
    repacked: bool,
    row: &[u8],
    xs: [&[Q8SmallBlock]; N],
) -> [f32; N] {
    match kind {
        Quantized(Q5_0) => small_tile::<22, false, false, N>(row, xs),
        Quantized(Q5_1) => small_tile::<24, false, false, N>(row, xs),
        Quantized(Q4_0) if repacked => small_tile::<18, true, false, N>(row, xs),
        Quantized(Q4_0) => small_tile::<18, false, false, N>(row, xs),
        Quantized(Q4_1) => small_tile::<20, false, false, N>(row, xs),
        Quantized(Q8_0) => small_tile::<34, false, true, N>(row, xs),
        _ => unreachable!("validated small-block columns"),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn k_tile<const N: usize>(
    kind: StoredTensorEncoding,
    row: &[u8],
    xs: [&[Q8KBlock]; N],
    tiled: bool,
) -> [f32; N] {
    if tiled {
        k_columns::<N, true>(kind, row, xs, &[])
    } else {
        k_columns::<N, false>(kind, row, xs, &[])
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
fn small_tile<const BYTES: usize, const SINGLE: bool, const SIGN_Q8: bool, const N: usize>(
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
        let (codes, bias) = if SIGN_Q8 {
            let w = load(w.last_chunk::<32>().unwrap());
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
            // SAFETY: exactly 32 activation bytes; loads tolerate any alignment.
            let x = unsafe { _mm256_loadu_si256(a.qs.as_ptr().cast()) };
            let dot = if SIGN_Q8 {
                // Selection excluded -128 activations. Even
                // two weights of magnitude 128 give at most 2*128*127.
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

#[target_feature(enable = "avx2")]
fn sum8(lanes: __m256) -> f32 {
    let halves = _mm_add_ps(
        _mm256_castps256_ps128(lanes),
        _mm256_extractf128_ps::<1>(lanes),
    );
    sum4(halves)
}

fn sum4(lanes: __m128) -> f32 {
    // SAFETY: SSE2 is baseline on x86-64.
    unsafe {
        let pairs = _mm_add_ps(lanes, _mm_movehl_ps(lanes, lanes));
        _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps::<0x55>(pairs, pairs)))
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot_k(
    kind: StoredTensorEncoding,
    row: &[u8],
    blocks: &[Q8KBlock],
    tiled: bool,
) -> f32 {
    match kind {
        Quantized(Iq2Xxs) => grid(iq::Iq2Xxs, row, blocks, tiled),
        Quantized(Iq2Xs) => grid(iq::Iq2Xs, row, blocks, tiled),
        Quantized(Iq3Xxs) => grid(iq::Iq3Xxs, row, blocks, tiled),
        Quantized(Iq1S) => grid(iq::Iq1S, row, blocks, tiled),
        Quantized(Iq3S) => grid(iq::Iq3S, row, blocks, tiled),
        Quantized(Iq2S) => grid(iq::Iq2S, row, blocks, tiled),
        Quantized(Iq1M) => grid(iq::Iq1M, row, blocks, tiled),
        Quantized(Iq4Xs) => iq4_xs(row, blocks, tiled),
        Quantized(Tq1_0) => ternary::<54>(row, blocks),
        Quantized(Tq2_0) => ternary::<66>(row, blocks),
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
        Quantized(Q4K | Q5K | Q6K) => k_tile(kind, row, [blocks], tiled)[0],
        _ => unreachable!("validated Q8_K activation"),
    }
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
fn products(codes: __m256i, x: &[i8; 32], scale: __m256i) -> __m256i {
    // SAFETY: one complete group. Two 6-bit codes times signed bytes
    // fit i16 before multiplying by the subscale and widening to i32.
    let q = unsafe { _mm256_loadu_si256(x.as_ptr().cast()) };
    _mm256_madd_epi16(_mm256_maddubs_epi16(codes, q), scale)
}

#[target_feature(enable = "avx2")]
fn lookup_pairs<const GROUP16: bool>(qs: &[u8; 16], x: &[i8; 32], levels: &[i8; 16]) -> __m256i {
    // SAFETY: fixed-size groups, all loads unaligned.
    let (packed, table, input) = unsafe {
        (
            _mm_loadu_si128(qs.as_ptr().cast()),
            _mm_loadu_si128(levels.as_ptr().cast()),
            _mm256_loadu_si256(x.as_ptr().cast()),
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
    let w = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(table), codes);
    // Put the sign on the weight (never -128). Pairs fit i16.
    _mm256_maddubs_epi16(_mm256_abs_epi8(input), _mm256_sign_epi8(w, input))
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
fn nvfp4(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let mut lanes = _mm256_setzero_ps();
    for (w, pair) in row
        .as_chunks::<36>()
        .0
        .iter()
        .zip(blocks.as_chunks::<2>().0)
    {
        for (i, (qs, a)) in w[4..].as_chunks::<16>().0.iter().zip(pair).enumerate() {
            let pairs = lookup_pairs::<true>(qs, &a.qs, &low_bit::FP4_LEVELS);
            let dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            let scales = _mm256_set_m128(
                _mm_set1_ps(low_bit::nv_scale(w[2 * i + 1]) * a.d),
                _mm_set1_ps(low_bit::nv_scale(w[2 * i]) * a.d),
            );
            lanes = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(dot), lanes);
        }
    }
    sum8(lanes)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn lookup4<const N: usize>(row: &[u8], blocks: &[Q8SmallBlock], levels: &[i8; 16]) -> f32 {
    let weights = row.as_chunks::<N>().0;
    let even = blocks.len() & !1;
    let mut acc = [_mm256_setzero_ps(); 2];
    for (b, (w, a)) in weights.iter().zip(blocks).take(even).enumerate() {
        let scale = a.d
            * if N == 17 {
                low_bit::mx_scale(w[0])
            } else {
                half(u16::from_le_bytes([w[0], w[1]]))
            };
        let pairs = lookup_pairs::<false>(w.last_chunk().unwrap(), &a.qs, levels);
        let dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
        acc[b % 2] = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(dot), acc[b % 2]);
    }
    let sum = sum8(_mm256_add_ps(acc[0], acc[1]));
    if even == blocks.len() {
        sum
    } else {
        super::lookup_tail(sum, &weights[even], &blocks[even], levels)
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn iq4_xs(row: &[u8], blocks: &[Q8KBlock], tiled: bool) -> f32 {
    let mut out = 0.;
    let mut lanes = _mm256_setzero_ps();
    for (w, a) in row.as_chunks::<136>().0.iter().zip(blocks) {
        let mut dot = _mm256_setzero_si256();
        for (g, (qs, input)) in w[8..]
            .as_chunks()
            .0
            .iter()
            .zip(a.qs.as_chunks().0)
            .enumerate()
        {
            let factors = _mm256_set1_epi16(i16::from(low_bit::iq4_scale(w, g)));
            dot = _mm256_add_epi32(
                dot,
                _mm256_madd_epi16(
                    lookup_pairs::<false>(qs, input, &low_bit::IQ4_LEVELS),
                    factors,
                ),
            );
        }
        let d = half(u16::from_le_bytes([w[0], w[1]]));
        if tiled {
            out = (d * sum_i32(dot) as f32).mul_add(a.d, out);
        } else {
            lanes = _mm256_fmadd_ps(_mm256_set1_ps(a.d * d), _mm256_cvtepi32_ps(dot), lanes);
        }
    }
    if tiled { out } else { sum8(lanes) }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn grid<const N: usize, G: Grid<N>>(_: G, row: &[u8], blocks: &[Q8KBlock], tiled: bool) -> f32 {
    let mut lanes = _mm256_setzero_ps();
    let mut delta = _mm256_setzero_ps();
    let mut scalar = 0.;
    for (w, a) in row.as_chunks::<N>().0.iter().zip(blocks) {
        let mut dot = _mm256_setzero_si256();
        let mut shifts = _mm256_setzero_si256();
        let mut shift = 0i32;
        for (g, x) in a.qs.as_chunks::<32>().0.iter().enumerate() {
            let group = G::group(w, g);
            let factors = _mm256_set_m128i(
                _mm_set1_epi16(group.scales[1]),
                _mm_set1_epi16(group.scales[0]),
            );
            // SAFETY: complete 32-byte input and four 8-byte grid entries.
            let (input, weights) = unsafe {
                (
                    _mm256_loadu_si256(x.as_ptr().cast()),
                    _mm256_loadu_si256(group.codes.as_ptr().cast()),
                )
            };
            let pairs =
                _mm256_maddubs_epi16(_mm256_abs_epi8(input), _mm256_sign_epi8(weights, input));
            dot = _mm256_add_epi32(dot, _mm256_madd_epi16(pairs, factors));
            match G::CORRECTION {
                Correction::None => {}
                Correction::PerBlock => {
                    let sum = i32::from(a.sums[2 * g] + a.sums[2 * g + 1]);
                    shift += sum * i32::from(group.scales[0]) * i32::from(group.shifts[0]);
                }
                Correction::PerLane => {
                    let signs = _mm256_cvtepi8_epi64(_mm_cvtsi32_si128(i32::from_le_bytes(
                        group.shifts.map(|v| v as u8),
                    )));
                    let signed =
                        _mm256_sign_epi8(input, _mm256_or_si256(signs, _mm256_set1_epi8(1)));
                    let pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), signed);
                    shifts = _mm256_add_epi32(shifts, _mm256_madd_epi16(pairs, factors));
                }
            }
        }
        let scale = half(G::scale(w));
        if tiled {
            let block = super::grid_block::<N, G>(scale, sum_i32(dot), shift + sum_i32(shifts));
            scalar = block.mul_add(a.d, scalar);
            continue;
        }
        let d = a.d * scale;
        lanes = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(dot), lanes);
        match G::CORRECTION {
            Correction::None => {}
            Correction::PerBlock => scalar = d.mul_add(shift as f32, scalar),
            Correction::PerLane => {
                delta = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(shifts), delta)
            }
        }
    }
    if tiled {
        return scalar;
    }
    match G::CORRECTION {
        Correction::None => sum8(lanes) * G::FACTOR,
        Correction::PerBlock => sum8(lanes) + 0.125 * scalar,
        Correction::PerLane => sum8(lanes) + 0.125 * sum8(delta),
    }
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
fn ternary<const N: usize>(row: &[u8], blocks: &[Q8KBlock]) -> f32 {
    let mut lanes = _mm256_setzero_ps();
    let ones = _mm256_set1_epi16(1);
    for (w, a) in row.as_chunks::<N>().0.iter().zip(blocks) {
        let mut dot = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_madd_epi16(sums(a), ones));
        let inputs = a.qs.as_chunks::<32>().0;
        if N == 54 {
            for (codes, x) in tq1_groups(w).into_iter().zip(inputs) {
                dot = _mm256_add_epi32(dot, products(codes, x, ones));
            }
        } else {
            for (stripe, groups) in w[..64].as_chunks().0.iter().zip(inputs.chunks_exact(4)) {
                let mut v = load(stripe);
                for x in groups {
                    let codes = _mm256_and_si256(v, _mm256_set1_epi8(3));
                    dot = _mm256_add_epi32(dot, products(codes, x, ones));
                    v = _mm256_srli_epi16::<2>(v);
                }
            }
        }
        let scale = a.d * half(u16::from_le_bytes(*w.last_chunk().unwrap()));
        lanes = _mm256_fmadd_ps(_mm256_set1_ps(scale), _mm256_cvtepi32_ps(dot), lanes);
    }
    sum8(lanes)
}

#[target_feature(enable = "avx2,fma,f16c")]
fn low_k<'a>(
    weights: impl Iterator<Item = LowKBlock<'a>>,
    blocks: &[Q8KBlock],
    tiled: bool,
) -> f32 {
    let mut out = 0.;
    let mut lanes = _mm256_setzero_ps();
    for (w, a) in weights.zip(blocks) {
        let mut minimum = None;
        let mut high = match w.extra {
            LowKExtra::Minima { d, mins } => {
                // SAFETY: sixteen one-byte minimum factors, unaligned.
                let m = unsafe { _mm_loadu_si128(mins.as_ptr().cast()) };
                let offsets = _mm256_madd_epi16(sums(a), _mm256_cvtepu8_epi16(m));
                if tiled {
                    minimum = Some((half(d), sum_i32(offsets)));
                } else {
                    lanes = _mm256_fmadd_ps(
                        _mm256_set1_ps(-a.d * half(d)),
                        _mm256_cvtepi32_ps(offsets),
                        lanes,
                    );
                }
                None
            }
            LowKExtra::High(bits) => Some(load(bits)),
        };
        let mut dot = _mm256_setzero_si256();
        let inputs = a.qs.as_chunks::<32>().0;
        for (part, bytes) in w.low.as_chunks::<32>().0.iter().enumerate() {
            let mut packed = load(bytes);
            for j in 0..4 {
                let g = part * 4 + j;
                let codes = _mm256_and_si256(packed, _mm256_set1_epi8(3));
                packed = _mm256_srli_epi16::<2>(packed);
                let factors = _mm256_set_m128i(
                    _mm_set1_epi16(i16::from(w.scales[2 * g + 1])),
                    _mm_set1_epi16(i16::from(w.scales[2 * g])),
                );
                // SAFETY: one complete 32-byte group. Products and the
                // Q3_K high-bit correction both fit before widening.
                let x = unsafe { _mm256_loadu_si256(inputs[g].as_ptr().cast()) };
                let mut pairs = _mm256_maddubs_epi16(codes, x);
                if let Some(bits) = &mut high {
                    let clear = _mm256_andnot_si256(*bits, _mm256_set1_epi8(1));
                    *bits = _mm256_srli_epi16::<1>(*bits);
                    let bias = _mm256_slli_epi16::<2>(clear);
                    pairs = _mm256_sub_epi16(pairs, _mm256_maddubs_epi16(bias, x));
                }
                dot = _mm256_add_epi32(dot, _mm256_madd_epi16(pairs, factors));
            }
        }
        let d = half(w.d);
        if tiled {
            let mut block = d * sum_i32(dot) as f32;
            if let Some((dm, offsets)) = minimum {
                block = (-dm).mul_add(offsets as f32, block);
            }
            out = block.mul_add(a.d, out);
        } else {
            lanes = _mm256_fmadd_ps(_mm256_set1_ps(a.d * d), _mm256_cvtepi32_ps(dot), lanes);
        }
    }
    if tiled { out } else { sum8(lanes) }
}

#[target_feature(enable = "avx2")]
#[inline]
fn for_affine_groups(w: &AffineKBlock<'_>, mut visit: impl FnMut(usize, __m256i, __m256i)) {
    let mask = _mm256_set1_epi8(15);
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
            visit(group, codes, _mm256_set1_epi16(i16::from(w.scales[group])));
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
        let correction = |a: &Q8KBlock| {
            let s = sums(a);
            let pair = _mm_hadd_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
            _mm_madd_epi16(pair, m)
        };
        for j in 0..N {
            let a = inputs[j];
            let correction = correction(a);
            if TILED {
                let scaled = d * sum_i32(dot[j]) as f32;
                let block = (-dm).mul_add(sum_i32x4(correction) as f32, scaled);
                out[j] = block.mul_add(a.d, out[j]);
                continue;
            }
            lanes[j] = _mm256_fmadd_ps(
                _mm256_set1_ps(a.d * d),
                _mm256_cvtepi32_ps(dot[j]),
                lanes[j],
            );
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
fn for_q6_groups(w: &[u8; 210], mut visit: impl FnMut(usize, __m256i, __m256i)) -> (f32, __m256i) {
    let d = i32::from(u16::from_le_bytes([w[208], w[209]]));
    let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(d)));
    let scales: &[u8; 16] = w[192..208].try_into().unwrap();
    // SAFETY: sixteen signed subscales, one per 16 codes.
    let sub = unsafe { _mm_loadu_si128(scales.as_ptr().cast()) };
    let sub16 = _mm256_cvtepi8_epi16(sub);
    let planes = w.as_chunks::<32>().0;
    for half in 0..2 {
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
            let g = 4 * half + j;
            // Two signed scales per 32 codes, eight i16 products each.
            let repeat = |i| i64::from_le_bytes([i; 8]);
            let index = _mm_set_epi64x(repeat((2 * g + 1) as u8), repeat((2 * g) as u8));
            let subscales = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(sub, index));
            visit(g, codes, subscales);
        }
    }
    (d, sub16)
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
            let [a, b] = [2 * i, 2 * i + 1].map(|j| {
                let x = &columns[j].qs.as_chunks::<32>().0[g];
                // SAFETY: a complete group of 32 activation codes.
                unsafe { _mm256_loadu_si256(x.as_ptr().cast()) }
            });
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
            lanes[j] = _mm256_fmadd_ps(
                _mm256_set1_ps(inputs[j].d * d),
                _mm256_cvtepi32_ps(corrected),
                lanes[j],
            );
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
