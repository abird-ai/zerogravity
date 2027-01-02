//! Source-exact GGUF activation coding and integer-dot reduction schedules.
//! Source validation and the dequantized diagnostic stay at the boundary.

// NVFP4, F8_E4M3, AVX2 activation packing and dots: llama.cpp 1.1.1,
// ggml/src/ggml-cpu/{arch/x86/quants.c,arch/x86/repack.cpp,quants.c,
// tiled/tiled.cpp,tiled/tiled-kernel.cpp,llamafile/sgemm.cpp}.
/*
MIT License

Copyright (c) 2023-2026 The ggml authors
Copyright 2024 Mozilla Foundation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
pub(super) use avx2::{
    PAIR_BYTES, PanelCache, PanelSlot, eight_dot, four_dot, grid32_dot, is_grid, matrix_panel,
    sixteen_dot, vnni,
};

/// Prefer complete SIMD reader groups on repeated tiles. This is a scheduling
/// hint, not a batch limit: the final partial tile keeps the logical reduction.
pub fn projection_reader_rows(limit: usize) -> usize {
    #[cfg(target_arch = "x86_64")]
    if avx2::available() {
        let group = if limit >= 16 && avx2::vnni() { 16 } else { 8 };
        if limit >= group {
            return limit - limit % group;
        }
    }
    limit
}

mod float;
use super::dot_row;
use crate::codecs::{
    AffineKBlock, f16_to_f32, f32_to_f16_rne,
    iq::{self, Correction, Grid},
    low_bit::{self, LowKBlock, LowKExtra, q1_code, q2_code},
};
use crate::ops::GgmlBatch;
use crate::{Error, Result};
use zerogravity_core::encoding::StoredTensorEncoding;
use zerogravity_core::numerics::ActivationEncoding;

/// Ephemeral source GGUF activation encoding, independent of model family.
/// Dynamic scales are recomputed for every GEMV input; not a weight codec.
#[derive(Clone)]
pub(super) struct Q8SmallBlock {
    d: f32, // f16-roundtripped GGUF Q8_0/Q8_1 scale
    s: f32, // f16-roundtripped sum(q_i)*unrounded_scale, Q8_1 only
    qs: [i8; 32],
}

// Keep every AVX2 activation group within one cache line. Internal pack,
// not the serialized GGML block layout.
#[cfg_attr(target_arch = "x86_64", repr(C, align(32)))]
#[derive(Clone)]
pub(super) struct Q8KBlock {
    qs: [i8; 256],
    sums: [i16; 16], // one signed sum per 16, shared by all rows
    // Pair sums in the aligned tail padding for affine K, IQ1_S and ternary.
    #[cfg(target_arch = "x86_64")]
    sums32: [i16; 8],
    d: f32, // GGUF Q8_K signed dynamic f32 scale
}

pub(super) enum QuantizedActivation {
    Direct,
    Small(Vec<Q8SmallBlock>),
    Big(Vec<Q8KBlock>),
}

// GGML Q8_K uses the first signed absolute maximum. Q8_0 and Q8_1
// use its magnitude. Neither inverse comes from a half-rounded scale.
#[inline]
fn q8_scales<const K: bool>(peak: f32) -> (f32, f32) {
    if peak == 0. {
        (0., 0.)
    } else if K {
        let inv = -127. / peak;
        (1. / inv, inv)
    } else {
        (peak.abs() / 127., 127. / peak.abs())
    }
}

fn q8_packer<const N: usize, const K: bool>() -> impl Fn(&[f32; N]) -> (f32, [i8; N]) {
    #[cfg(target_arch = "x86_64")]
    let simd = avx2::available() && zerogravity_core::numerics::source_f32_environment();
    move |input| {
        #[cfg(target_arch = "x86_64")]
        if simd {
            // SAFETY: AVX2 and nearest-even checked once for this input.
            return unsafe { avx2::pack_q8::<N, K>(input) };
        }
        let mut peak = 0.0f32;
        for &x in input {
            if x.abs() > peak.abs() {
                peak = x;
            }
        }
        let (d, inv) = q8_scales::<K>(peak);
        (d, q8_codes(input, inv))
    }
}

fn q8_codes<const N: usize>(input: &[f32; N], inv: f32) -> [i8; N] {
    std::array::from_fn(|i| (input[i] * inv).round_ties_even().clamp(-128.0, 127.0) as i8)
}

fn q8_k_sums(qs: &[i8; 256]) -> [i16; 16] {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: checked AVX2; integer additions, at most 16 signed bytes.
        return unsafe { avx2::q8_k_sums(qs) };
    }
    let mut sums = [0; 16];
    for (sum, group) in sums.iter_mut().zip(qs.chunks_exact(16)) {
        *sum = group.iter().map(|&q| i16::from(q)).sum();
    }
    sums
}

impl QuantizedActivation {
    /// Squared residual from the exact small-block input consumed by GGML.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub(super) fn small_residual_squared(&self, input: &[f32]) -> Option<f64> {
        let Self::Small(blocks) = self else {
            return None;
        };
        let chunks = input.as_chunks::<32>().0;
        debug_assert_eq!(chunks.len(), blocks.len());
        let mut squared = 0.0;
        for (block, values) in blocks.iter().zip(chunks) {
            if !block.d.is_finite() {
                return None;
            }
            for (&value, &code) in values.iter().zip(&block.qs) {
                let residual = f64::from(value) - f64::from(block.d) * f64::from(code);
                squared += residual * residual;
            }
        }
        Some(squared)
    }

    pub(super) fn prepare(encoding: ActivationEncoding, input: &[f32]) -> Result<Self> {
        if !zerogravity_core::numerics::all_finite_f32(input) {
            return Err(Error::Malformed("nonfinite GEMV input".into()));
        }
        let row = encoding.row(input.len())?;
        match encoding {
            ActivationEncoding::GgmlQ8_0 | ActivationEncoding::GgmlQ8_1 => {
                #[cfg(target_arch = "x86_64")]
                if avx2::available() && zerogravity_core::numerics::source_f32_environment() {
                    // SAFETY: checked AVX2, F16C and FP controls for this row.
                    return Ok(Self::Small(unsafe {
                        avx2::pack_small(input.as_chunks().0)
                    }));
                }
                let pack_q8 = q8_packer::<32, false>();
                let mut out = Vec::with_capacity(row.blocks());
                for block in input.as_chunks::<32>().0 {
                    let (d, qs) = pack_q8(block);
                    let sum = qs.iter().map(|&v| i32::from(v)).sum::<i32>();
                    let d_half = f16_to_f32(f32_to_f16_rne(d));
                    let s_half = f16_to_f32(f32_to_f16_rne(sum as f32 * d));
                    out.push(Q8SmallBlock {
                        d: d_half,
                        s: s_half,
                        qs,
                    });
                }
                Ok(Self::Small(out))
            }
            ActivationEncoding::GgmlQ8K => {
                let pack_q8 = q8_packer::<256, true>();
                let mut out = Vec::with_capacity(row.blocks());
                for block in input.as_chunks::<256>().0 {
                    let (d, qs) = pack_q8(block);
                    let sums = q8_k_sums(&qs);
                    out.push(Q8KBlock {
                        d,
                        qs,
                        sums,
                        #[cfg(target_arch = "x86_64")]
                        sums32: std::array::from_fn(|i| sums[2 * i] + sums[2 * i + 1]),
                    });
                }
                Ok(Self::Big(out))
            }
            ActivationEncoding::Scalar(_) => Ok(Self::Direct),
        }
    }
}

/// Select once per projection, before splitting rows across workers.
pub(super) fn row_dot<'a>(
    kind: StoredTensorEncoding,
    rows: usize,
    input: &'a [f32],
    activation: &'a QuantizedActivation,
    batch: GgmlBatch,
) -> impl Fn(&[u8]) -> f32 + 'a {
    let repacked = batch == GgmlBatch::Reference && rows.is_multiple_of(8);
    let float = match kind {
        StoredTensorEncoding::Scalar(dtype) if batch != GgmlBatch::Reference => Some(dtype),
        _ => None,
    };
    #[cfg(target_arch = "x86_64")]
    let simd = (!matches!(activation, QuantizedActivation::Direct)
        || kind == StoredTensorEncoding::F8E4M3
        || float.is_some())
        && avx2::available();
    #[cfg(target_arch = "x86_64")]
    let wide = {
        use zerogravity_core::encoding::QuantScheme::{Q1_0, Q6K};
        batch == GgmlBatch::Vector
            && matches!(kind, StoredTensorEncoding::Quantized(Q1_0 | Q6K))
            && avx2::vnni()
            && is_x86_feature_detected!("avx512bw")
    };
    #[cfg(target_arch = "x86_64")]
    let sign_q8 = simd
        && kind == StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q8_0)
        && matches!(activation, QuantizedActivation::Small(xs) if avx2::can_sign(xs));
    move |row| {
        #[cfg(target_arch = "x86_64")]
        if simd {
            // SAFETY: the matrix dispatch checked every required feature.
            return unsafe {
                match activation {
                    QuantizedActivation::Big(blocks) if wide => avx2::q6_vector(row, blocks),
                    QuantizedActivation::Small(blocks) if wide => avx2::dot_q1_single(row, blocks),
                    QuantizedActivation::Small(blocks) => {
                        avx2::dot_small(kind, batch, rows, row, [blocks], sign_q8)[0]
                    }
                    QuantizedActivation::Big(blocks) => {
                        avx2::dot_k(kind, row, [blocks], batch == GgmlBatch::Tiled)[0]
                    }
                    QuantizedActivation::Direct => match float {
                        Some(dtype) => avx2::float_dot(dtype, row, input, batch),
                        None => avx2::f8_e4m3(row, input),
                    },
                }
            };
        }
        if let Some(dtype) = float {
            return float::dot(dtype, row, input, batch);
        }
        if let QuantizedActivation::Small(blocks) = activation
            && repacked
            && kind
                == StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0)
        {
            return dot_q4_0_repacked_8x8_source_row(row, blocks);
        }
        portable_dot(kind, row, input, activation, batch)
    }
}

/// Matches the x86 GGML Q4_0_8x8 versus Q8_0 GEMV numerical contract,
/// while reading original (unrepacked) GGUF row bytes directly.
///
/// The source optimized kernel pre-repacks eight weight rows for efficient
/// memory access, sums all 32 signed integer products into ONE i32 per
/// quantization block, then performs ONE fused f32 multiply-add per block.
/// The single-row GGML vec_dot kernel instead keeps eight partial f32
/// accumulators and horizontally reduces at the end. Both are valid
/// quantized dot implementations but they round DIFFERENTLY in f32.
/// Replication of the 8x8 reduction order does not require weight repacking
/// because each row has independent integer sums and f32 accumulators.
pub(super) fn dot_q4_0_repacked_8x8_source_row(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let mut accumulator = 0.0f32;
    for (weights, activation) in row.chunks_exact(18).zip(blocks) {
        let packed = &weights[2..18];
        let mut integer_sum = 0i32;
        for (i, &nibbles) in packed.iter().enumerate() {
            let lo = i32::from(nibbles & 15) - 8;
            let hi = i32::from(nibbles >> 4) - 8;
            integer_sum += lo * i32::from(activation.qs[i]);
            integer_sum += hi * i32::from(activation.qs[i + 16]);
        }
        let scale = f16_to_f32(u16::from_le_bytes([weights[0], weights[1]])) * activation.d;
        accumulator = (integer_sum as f32).mul_add(scale, accumulator);
    }
    accumulator
}

/// Physical source-paired GGUF block integer-dot reference. This is Rust math
/// and never calls a foreign inference or quantization library. Keeping it
/// separate from pure dequantized FP32 matvec allows explicit source semantics
/// versus idealized FP32 diagnostic reference comparisons.
#[cfg(test)]
pub(super) fn dot_row_with_activation(
    kind: StoredTensorEncoding,
    row: &[u8],
    original: &[f32],
    activation: &QuantizedActivation,
) -> f32 {
    portable_dot(kind, row, original, activation, GgmlBatch::Reference)
}

fn portable_dot(
    kind: StoredTensorEncoding,
    row: &[u8],
    original: &[f32],
    activation: &QuantizedActivation,
    batch: GgmlBatch,
) -> f32 {
    let tiled_k = batch == GgmlBatch::Tiled;
    use zerogravity_core::encoding::{QuantScheme::*, StoredTensorEncoding::Quantized};
    match (kind, activation) {
        (StoredTensorEncoding::F8E4M3, QuantizedActivation::Direct) => dot_f8_e4m3(row, original),
        (Quantized(NvFp4), QuantizedActivation::Small(blocks)) => dot_nvfp4(row, blocks),
        (Quantized(Iq4Nl), QuantizedActivation::Small(blocks)) => dot_lookup4::<18>(
            row,
            blocks,
            &low_bit::IQ4_LEVELS,
            batch == GgmlBatch::Matrix,
        ),
        (Quantized(MxFp4), QuantizedActivation::Small(blocks)) => {
            dot_lookup4::<17>(row, blocks, &low_bit::FP4_LEVELS, false)
        }
        (Quantized(Q5_0), QuantizedActivation::Small(blocks)) => dot_q5::<22>(row, blocks),
        (Quantized(Q5_1), QuantizedActivation::Small(blocks)) => dot_q5::<24>(row, blocks),
        (Quantized(Iq2Xxs), QuantizedActivation::Big(blocks)) => {
            dot_grid(iq::Iq2Xxs, row, blocks, tiled_k)
        }
        (Quantized(Iq2Xs), QuantizedActivation::Big(blocks)) => {
            dot_grid(iq::Iq2Xs, row, blocks, tiled_k)
        }
        (Quantized(Iq3Xxs), QuantizedActivation::Big(blocks)) => {
            dot_grid(iq::Iq3Xxs, row, blocks, tiled_k)
        }
        (Quantized(Iq1S), QuantizedActivation::Big(blocks)) => {
            dot_grid(iq::Iq1S, row, blocks, tiled_k)
        }
        (Quantized(Iq3S), QuantizedActivation::Big(blocks)) => {
            dot_grid(iq::Iq3S, row, blocks, tiled_k)
        }
        (Quantized(Iq2S), QuantizedActivation::Big(blocks)) => {
            dot_grid(iq::Iq2S, row, blocks, tiled_k)
        }
        (Quantized(Iq1M), QuantizedActivation::Big(blocks)) => {
            dot_grid(iq::Iq1M, row, blocks, tiled_k)
        }
        (Quantized(Iq4Xs), QuantizedActivation::Big(blocks)) => dot_iq4_xs(row, blocks, tiled_k),
        (Quantized(Tq1_0), QuantizedActivation::Big(blocks)) => {
            dot_ternary(row, blocks, low_bit::tq1_code)
        }
        (Quantized(Tq2_0), QuantizedActivation::Big(blocks)) => {
            dot_ternary(row, blocks, low_bit::tq2_code)
        }
        (Quantized(Q1_0), QuantizedActivation::Small(blocks)) => dot_q1_0(row, blocks),
        (Quantized(Q2_0), QuantizedActivation::Small(blocks)) => dot_q2_0(row, blocks),
        (Quantized(Q2K), QuantizedActivation::Big(blocks)) => dot_low_k(
            row.as_chunks::<84>().0.iter().map(LowKBlock::q2),
            blocks,
            tiled_k,
        ),
        (Quantized(Q3K), QuantizedActivation::Big(blocks)) => dot_low_k(
            row.as_chunks::<110>().0.iter().map(LowKBlock::q3),
            blocks,
            tiled_k,
        ),
        (Quantized(Q4_0), QuantizedActivation::Small(blocks)) => {
            // Source x86 GGML AVX2/FMA reduction topology, expressed as
            // portable Rust scalar lanes: 8 dot accumulators (four i8 pairs
            // each), fused scale*integer accumulation per 32-element block,
            // then a source-ordered horizontal sum. No ISA-specific SIMD is
            // required; this is a numerical specialization, not a throughput
            // optimization. Other architectures can supply their own
            // legally qualified kernel.
            let mut lanes = [0.0f32; 8];
            for (weight, quant) in row.chunks_exact(18).zip(blocks) {
                let d = f16_to_f32(u16::from_le_bytes([weight[0], weight[1]])) * quant.d;
                let packed = &weight[2..18];
                for (lane, accumulator) in lanes.iter_mut().enumerate() {
                    let mut dot = 0i32;
                    for j in lane * 4..lane * 4 + 4 {
                        let quantized = if j < 16 {
                            i32::from(packed[j] & 15) - 8
                        } else {
                            i32::from(packed[j - 16] >> 4) - 8
                        };
                        dot += quantized * i32::from(quant.qs[j]);
                    }
                    *accumulator = d.mul_add(dot as f32, *accumulator);
                }
            }
            sum8(lanes)
        }
        (Quantized(Q8_0), QuantizedActivation::Small(blocks)) => {
            // Source GGML Haswell nonrepacked Q8_0 x Q8_0 uses one f32
            // FMA accumulator per 4-element integer lane, then an ordered
            // 8-lane horizontal sum. A single int32 block sum accumulated in
            // f32 across blocks is algebraically equivalent but rounds
            // differently and can flip later Q8 quantization boundaries.
            let mut lanes = [0.0f32; 8];
            for (weight, quant) in row.chunks_exact(34).zip(blocks) {
                let scale = f16_to_f32(u16::from_le_bytes([weight[0], weight[1]])) * quant.d;
                for (lane, acc) in lanes.iter_mut().enumerate() {
                    let mut pair_dot = 0i32;
                    for i in lane * 4..lane * 4 + 4 {
                        pair_dot += i32::from(weight[2 + i] as i8) * i32::from(quant.qs[i]);
                    }
                    *acc = (pair_dot as f32).mul_add(scale, *acc);
                }
            }
            sum8(lanes)
        }
        (Quantized(Q4_1), QuantizedActivation::Small(blocks)) => {
            // Source Haswell Q4_1 x Q8_1 uses a floating zero-point
            // correction accumulated separately across blocks. The 8 SIMD
            // integer partial dot sums (four values per lane) are combined
            // with FMA into 8 f32 lanes; one final ordered horizontal sum
            // is added to the cumulative zero-point correction.
            let mut lanes = [0.0f32; 8];
            let mut summs = 0.0f32;
            for (weight, quant) in row.chunks_exact(20).zip(blocks) {
                let d0 = f16_to_f32(u16::from_le_bytes([weight[0], weight[1]]));
                let m = f16_to_f32(u16::from_le_bytes([weight[2], weight[3]]));
                summs += m * quant.s;
                let scale = d0 * quant.d;
                let packed = &weight[4..20];
                for (lane, acc) in lanes.iter_mut().enumerate() {
                    let mut partial = 0i32;
                    for i in lane * 4..lane * 4 + 4 {
                        let w = if i < 16 {
                            i32::from(packed[i] & 15)
                        } else {
                            i32::from(packed[i - 16] >> 4)
                        };
                        partial += w * i32::from(quant.qs[i]);
                    }
                    *acc = (partial as f32).mul_add(scale, *acc);
                }
            }
            sum8(lanes) + summs
        }
        (Quantized(Q6K), QuantizedActivation::Big(blocks)) => {
            // Source Haswell GGML Q6_K × Q8_K: one signed integer
            // accumulator per 32 consecutive activation positions (8 lanes
            // per 256-value superblock), then FMA each lane with its f32
            // dynamic Q8_K × f16 Q6_K scale and horizontally reduce once.
            // The tiled kernel instead completes each integer block first.
            let mut lanes = [0.0f32; 8];
            for (weight, quant) in row.chunks_exact(210).zip(blocks) {
                let d = f16_to_f32(u16::from_le_bytes([weight[208], weight[209]]));
                let mut int_acc = [0i32; 8];
                for half in 0..2 {
                    let low = &weight[half * 64..half * 64 + 64];
                    let high = &weight[128 + half * 32..128 + half * 32 + 32];
                    let scales = &weight[192 + half * 8..192 + half * 8 + 8];
                    for lane in 0..32 {
                        let hi = high[lane];
                        for group in 0..4 {
                            let nibble = if group < 2 {
                                low[lane + group * 32] & 15
                            } else {
                                low[lane + (group - 2) * 32] >> 4
                            };
                            let code = i32::from(nibble | (((hi >> (2 * group)) & 3) << 4));
                            let subscale = i32::from(scales[group * 2 + lane / 16] as i8);
                            let at = half * 128 + group * 32 + lane;
                            // SSE2/AVX2 pairwise madd maps four consecutive
                            // elements into each 32-bit SIMD lane, then adds
                            // the corresponding positions from all eight
                            // 32-value groups. Offset correction below uses
                            // the original eight contiguous 32-value groups,
                            // a DISTINCT lane layout. The final integer sum
                            // is equal but FMA per-lane reduction is not.
                            int_acc[(at % 32) / 4] += code * subscale * i32::from(quant.qs[at]);
                        }
                    }
                }
                let scales = &weight[192..208];
                for (lane, acc) in int_acc.iter_mut().enumerate() {
                    let mut offset = 0i32;
                    for sub in 0..2 {
                        let group16 = lane * 2 + sub;
                        let q8sum = i32::from(quant.sums[group16]);
                        offset += q8sum * i32::from(scales[group16] as i8);
                    }
                    *acc -= 32 * offset;
                }
                if tiled_k {
                    let block = d * int_acc.iter().sum::<i32>() as f32;
                    lanes[0] = block.mul_add(quant.d, lanes[0]);
                    continue;
                }
                let scale = quant.d * d;
                for (acc, &code) in lanes.iter_mut().zip(&int_acc) {
                    *acc = (code as f32).mul_add(scale, *acc);
                }
            }
            if tiled_k { lanes[0] } else { sum8(lanes) }
        }
        (Quantized(Q4K), QuantizedActivation::Big(blocks)) => dot_affine_k(
            row.as_chunks::<144>().0.iter().map(AffineKBlock::q4),
            blocks,
            tiled_k,
        ),
        (Quantized(Q5K), QuantizedActivation::Big(blocks)) => dot_affine_k(
            row.as_chunks::<176>().0.iter().map(AffineKBlock::q5),
            blocks,
            tiled_k,
        ),
        (
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32)
            | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16)
            | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            QuantizedActivation::Direct,
        ) => dot_row(kind, row, original),
        _ => unreachable!("shape/codec validated before GEMV dispatch"),
    }
}

fn sum8([a, b, c, d, e, f, g, h]: [f32; 8]) -> f32 {
    ((a + e) + (c + g)) + ((b + f) + (d + h))
}

fn dot_q5<const N: usize>(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let mut lanes = [0.; 8];
    let mut offset = 0.;
    for (w, a) in row.as_chunks::<N>().0.iter().zip(blocks) {
        let scale = f16_to_f32(u16::from_le_bytes([w[0], w[1]])) * a.d;
        if N == 24 {
            offset += f16_to_f32(u16::from_le_bytes([w[2], w[3]])) * a.s;
        }
        for (lane, acc) in lanes.iter_mut().enumerate() {
            let mut value = 0;
            for i in 4 * lane..4 * lane + 4 {
                value += i32::from(low_bit::q5_code(w, i)) * i32::from(a.qs[i]);
            }
            *acc = scale.mul_add(value as f32, *acc);
        }
    }
    if N == 24 {
        sum8(lanes) + offset
    } else {
        sum8(lanes)
    }
}

// The grid format is a zero-sized marker. Only IQ1 has shifts: one
// scalar chain for S vs eight independent lanes for M.
// GGML folds the IQ1 grid shift into the integer before applying
// the block factor. Other grids include their own power-of-two scale.
#[inline]
fn grid_block<const N: usize, G: Grid<N>>(d: f32, dot: i32, shift: i32) -> f32 {
    if G::CORRECTION == Correction::None {
        (d * G::FACTOR) * dot as f32
    } else {
        (d * 0.125) * (8 * dot + shift) as f32
    }
}

fn dot_grid<const N: usize, G: Grid<N>>(_: G, row: &[u8], blocks: &[Q8KBlock], tiled: bool) -> f32 {
    let mut lanes = [0.; 8];
    let mut delta = [0.; 8];
    for (w, a) in row.as_chunks::<N>().0.iter().zip(blocks) {
        let mut dot = [0; 8];
        let mut shifts = [0; 8];
        for (g, x) in a.qs.as_chunks::<32>().0.iter().enumerate() {
            let group = G::group(w, g);
            for (i, &v) in x.iter().enumerate() {
                let value = i32::from(v) * i32::from(group.scales[i / 16]);
                dot[i / 4] += value * i32::from(group.codes[i / 8][i % 8]);
                match G::CORRECTION {
                    Correction::None => {}
                    Correction::PerBlock => shifts[0] += value * i32::from(group.shifts[0]),
                    Correction::PerLane => shifts[i / 4] += value * i32::from(group.shifts[i / 8]),
                }
            }
        }
        let scale = f16_to_f32(G::scale(w));
        if tiled {
            let block = grid_block::<N, G>(scale, dot.iter().sum(), shifts.iter().sum());
            lanes[0] = block.mul_add(a.d, lanes[0]);
            continue;
        }
        let d = a.d * scale;
        for i in 0..8 {
            lanes[i] = d.mul_add(dot[i] as f32, lanes[i]);
            if G::CORRECTION == Correction::PerLane
                || (i == 0 && G::CORRECTION == Correction::PerBlock)
            {
                delta[i] = d.mul_add(shifts[i] as f32, delta[i]);
            }
        }
    }
    if tiled {
        return lanes[0];
    }
    match G::CORRECTION {
        Correction::None => sum8(lanes) * G::FACTOR,
        Correction::PerBlock => sum8(lanes) + 0.125 * delta[0],
        Correction::PerLane => sum8(lanes) + 0.125 * sum8(delta),
    }
}

#[inline(always)]
fn dot_f8_e4m3(row: &[u8], input: &[f32]) -> f32 {
    super::dot_f32_source_reduction(input, |i| crate::codecs::e4m3fn_to_f32(row[i]))
}

fn dot_nvfp4(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let mut lanes = [0f32; 8];
    for (w, pair) in row
        .as_chunks::<36>()
        .0
        .iter()
        .zip(blocks.as_chunks::<2>().0)
    {
        for (g, codes) in w[4..].as_chunks::<8>().0.iter().enumerate() {
            let a = &pair[g / 2];
            let scale = low_bit::nv_scale(w[g]) * a.d;
            let base = (g % 2) * 16;
            for j in 0..4 {
                let mut dot = 0i32;
                for i in j * 4..j * 4 + 4 {
                    dot += i32::from(low_bit::nv_code(codes, i)) * i32::from(a.qs[base + i]);
                }
                let lane = &mut lanes[base / 4 + j];
                *lane = scale.mul_add(dot as f32, *lane);
            }
        }
    }
    sum8(lanes)
}

fn lookup_products(
    qs: &[u8; 16],
    input: &[i8; 32],
    levels: &[i8; 16],
    sign_input: bool,
) -> [i32; 8] {
    let mut sums = [0; 8];
    for (i, &x) in input.iter().enumerate() {
        let w = low_bit::lookup4(qs, i, levels);
        sums[i / 4] += if sign_input {
            i32::from(w.abs()) * i32::from(x.wrapping_mul(w.signum()))
        } else {
            i32::from(w) * i32::from(x)
        };
    }
    sums
}

// IQ4_NL and MXFP4 reduce pairs of blocks first. The odd tail contributes a
// single scaled integer sum after the horizontal reduction.
fn lookup_scale<const N: usize>(w: &[u8; N]) -> f32 {
    if N == 17 {
        low_bit::mx_scale(w[0])
    } else {
        f16_to_f32(u16::from_le_bytes([w[0], w[1]]))
    }
}

fn lookup_tail<const N: usize>(sum: f32, w: &[u8; N], a: &Q8SmallBlock, levels: &[i8; 16]) -> f32 {
    let scale = a.d * lookup_scale(w);
    let dot: i32 = lookup_products(w.last_chunk().unwrap(), &a.qs, levels, false)
        .iter()
        .sum();
    scale.mul_add(dot as f32, sum)
}

fn dot_lookup4<const N: usize>(
    row: &[u8],
    blocks: &[Q8SmallBlock],
    levels: &[i8; 16],
    matrix: bool,
) -> f32 {
    let weights = row.as_chunks::<N>().0;
    // Dense IQ4_NL tinyBLAS uses one chain, including any odd last block.
    let count = if matrix {
        blocks.len()
    } else {
        blocks.len() & !1
    };
    let mut acc = [[0.; 8]; 2];
    for (b, (w, a)) in weights.iter().zip(blocks).take(count).enumerate() {
        let scale = a.d * lookup_scale(w);
        let dot = lookup_products(w.last_chunk().unwrap(), &a.qs, levels, matrix);
        let bank = if matrix { 0 } else { b % 2 };
        for (lane, v) in acc[bank].iter_mut().zip(dot) {
            *lane = scale.mul_add(v as f32, *lane);
        }
    }
    if matrix {
        return sum8(acc[0]);
    }
    let sum = sum8(std::array::from_fn(|i| acc[0][i] + acc[1][i]));
    if count == blocks.len() {
        sum
    } else {
        lookup_tail(sum, &weights[count], &blocks[count], levels)
    }
}

fn dot_iq4_xs(row: &[u8], blocks: &[Q8KBlock], tiled: bool) -> f32 {
    let mut lanes = [0.; 8];
    for (w, a) in row.as_chunks::<136>().0.iter().zip(blocks) {
        let mut dot = [0; 8];
        for (g, (qs, input)) in w[8..]
            .as_chunks()
            .0
            .iter()
            .zip(a.qs.as_chunks().0)
            .enumerate()
        {
            let scale = i32::from(low_bit::iq4_scale(w, g));
            for (lane, prod) in
                dot.iter_mut()
                    .zip(lookup_products(qs, input, &low_bit::IQ4_LEVELS, false))
            {
                *lane += prod * scale;
            }
        }
        let scale = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
        if tiled {
            let block = scale * dot.iter().sum::<i32>() as f32;
            lanes[0] = block.mul_add(a.d, lanes[0]);
            continue;
        }
        let d = a.d * scale;
        for (lane, v) in lanes.iter_mut().zip(dot) {
            *lane = d.mul_add(v as f32, *lane);
        }
    }
    if tiled { lanes[0] } else { sum8(lanes) }
}

fn dot_ternary<const N: usize>(
    row: &[u8],
    blocks: &[Q8KBlock],
    code: impl Fn(&[u8; N], usize) -> u8,
) -> f32 {
    let mut lanes = [0.; 8];
    for (w, a) in row.as_chunks::<N>().0.iter().zip(blocks) {
        let mut dot = [0; 8];
        for (i, &x) in a.qs.iter().enumerate() {
            dot[(i / 4) % 8] += i32::from(code(w, i)) * i32::from(x);
        }
        let scale = a.d * f16_to_f32(u16::from_le_bytes(*w.last_chunk().unwrap()));
        // GGML distributes the -1 correction by adjacent 16-value
        // activation sums, not by the code product lanes.
        for (i, lane) in lanes.iter_mut().enumerate() {
            let v = dot[i] - i32::from(a.sums[2 * i] + a.sums[2 * i + 1]);
            *lane = scale.mul_add(v as f32, *lane);
        }
    }
    sum8(lanes)
}

// Q1_0 combines four Q8_0 groups before applying the weight scale.
fn dot_q1_0(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let mut lanes = [0.; 8];
    for (w, group) in row
        .as_chunks::<18>()
        .0
        .iter()
        .zip(blocks.as_chunks::<4>().0)
    {
        let d = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
        let mut sub = [0.; 8];
        for (bytes, a) in w[2..].chunks_exact(4).zip(group) {
            for (j, lane) in sub.iter_mut().enumerate() {
                let mut sum = 0i32;
                for i in 4 * j..4 * j + 4 {
                    sum += i32::from(a.qs[i].wrapping_mul(q1_code(bytes[i / 8], i)));
                }
                *lane = a.d.mul_add(sum as f32, *lane);
            }
        }
        for (lane, value) in lanes.iter_mut().zip(sub) {
            *lane = d.mul_add(value, *lane);
        }
    }
    sum8(lanes)
}

// Q2_0 instead folds the weight scale into each of two Q8_0 groups,
// alternating even/odd weight blocks between independent FMA chains.
fn dot_q2_0(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let mut acc = [[0.; 8]; 2];
    for (b, (w, group)) in row
        .as_chunks::<18>()
        .0
        .iter()
        .zip(blocks.as_chunks::<2>().0)
        .enumerate()
    {
        let d = f16_to_f32(u16::from_le_bytes([w[0], w[1]]));
        for (codes, a) in w[2..].chunks_exact(8).zip(group) {
            for (j, lane) in acc[b % 2].iter_mut().enumerate() {
                let mut sum = 0i32;
                for i in 0..4 {
                    sum += i32::from(q2_code(codes[j], i)) * i32::from(a.qs[4 * j + i]);
                }
                *lane = (d * a.d).mul_add(sum as f32, *lane);
            }
        }
    }
    sum8(std::array::from_fn(|i| acc[0][i] + acc[1][i]))
}

fn dot_low_k<'a>(
    weights: impl Iterator<Item = LowKBlock<'a>>,
    blocks: &[Q8KBlock],
    tiled: bool,
) -> f32 {
    let mut lanes = [0.; 8];
    for (w, a) in weights.zip(blocks) {
        let mut minimum = None;
        // Q2_K: paired subblock minima enter the same eight lanes first.
        if let LowKExtra::Minima { d, mins } = &w.extra {
            let dm = f16_to_f32(*d);
            let mut offsets = 0;
            for (i, lane) in lanes.iter_mut().enumerate() {
                let j = 2 * i;
                let offset = i32::from(mins[j]) * i32::from(a.sums[j])
                    + i32::from(mins[j + 1]) * i32::from(a.sums[j + 1]);
                if tiled {
                    offsets += offset;
                } else {
                    *lane = (-a.d * dm).mul_add(offset as f32, *lane);
                }
            }
            minimum = Some((dm, offsets));
        }
        let mut products = [0i32; 8];
        for (i, &q) in a.qs.iter().enumerate() {
            products[(i / 4) % 8] +=
                i32::from(w.scales[i / 16]) * i32::from(w.code(i)) * i32::from(q);
        }
        let d = f16_to_f32(w.d);
        if tiled {
            let mut block = d * products.iter().sum::<i32>() as f32;
            if let Some((dm, offsets)) = minimum {
                block = (-dm).mul_add(offsets as f32, block);
            }
            lanes[0] = block.mul_add(a.d, lanes[0]);
            continue;
        }
        let scale = a.d * d;
        for (lane, sum) in lanes.iter_mut().zip(products) {
            *lane = scale.mul_add(sum as f32, *lane);
        }
    }
    if tiled { lanes[0] } else { sum8(lanes) }
}

fn dot_affine_k<'a>(
    weights: impl Iterator<Item = AffineKBlock<'a>>,
    blocks: &[Q8KBlock],
    tiled_k: bool,
) -> f32 {
    let mut lanes = [0f32; 8];
    let mut mins = [0f32; 4];
    for (w, a) in weights.zip(blocks) {
        let (d, dm) = w.factors();
        let mut products = [0i32; 8];
        let mut offsets = [0i32; 4];
        for group in 0..8 {
            let sum = a.sums[2 * group] + a.sums[2 * group + 1];
            offsets[group / 2] += i32::from(w.mins[group]) * i32::from(sum);
            for i in 0..32 {
                products[i / 4] += i32::from(w.scales[group])
                    * i32::from(w.code(group, i))
                    * i32::from(a.qs[32 * group + i]);
            }
        }
        if tiled_k {
            let scaled = d * products.iter().sum::<i32>() as f32;
            let block = (-dm).mul_add(offsets.iter().sum::<i32>() as f32, scaled);
            lanes[0] = block.mul_add(a.d, lanes[0]);
            continue;
        }
        for (lane, value) in lanes.iter_mut().zip(products) {
            *lane = (a.d * d).mul_add(value as f32, *lane);
        }
        // Q5_K combines the integer correction before FMA; Q4_K
        // accumulates four float lanes and reduces them only at the end.
        if w.high.is_some() {
            mins[0] = (-a.d * dm).mul_add(offsets.iter().sum::<i32>() as f32, mins[0]);
        } else {
            for (lane, value) in mins.iter_mut().zip(offsets) {
                *lane = (-a.d * dm).mul_add(value as f32, *lane);
            }
        }
    }
    if tiled_k {
        return lanes[0];
    }
    sum8(lanes) + ((mins[0] + mins[2]) + (mins[1] + mins[3]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zerogravity_core::encoding::QuantScheme;

    #[test]
    fn packed_rows_preserve_source_dot_bits() {
        // Cross lane boundaries, half subnormals, signed extremes, offset
        // cancellation and the distinct eight-row Q4_0 reduction.
        let blocks: Vec<_> = (0..33)
            .map(|i| Q8SmallBlock {
                d: (i + 1) as f32 / 512.0,
                s: (i as f32 - 13.0) * 0.125,
                qs: std::array::from_fn(|j| {
                    if i == 0 {
                        -128
                    } else {
                        (73 * j + i * 37) as i8
                    }
                }),
            })
            .collect();
        for scheme in [
            QuantScheme::Q1_0,
            QuantScheme::Q2_0,
            QuantScheme::Iq4Nl,
            QuantScheme::MxFp4,
            QuantScheme::NvFp4,
            QuantScheme::Q4_0,
            QuantScheme::Q4_1,
            QuantScheme::Q5_0,
            QuantScheme::Q5_1,
            QuantScheme::Q8_0,
        ] {
            let kind = StoredTensorEncoding::Quantized(scheme);
            let (width, bytes) = kind.block();
            let group = width as usize / 32;
            let count = blocks.len() / group;
            let activation = QuantizedActivation::Small(blocks[..count * group].to_vec());
            let QuantizedActivation::Small(blocks) = &activation else {
                unreachable!()
            };
            let bytes = bytes as usize;
            let mut row = vec![0u8; count * bytes];
            for (i, w) in row.chunks_exact_mut(bytes).enumerate() {
                for (j, b) in w.iter_mut().enumerate() {
                    *b = if i == 0 { 128 } else { (53 * i + 29 * j) as u8 };
                }
                match scheme {
                    QuantScheme::NvFp4 => w[..4].copy_from_slice(&[0x38, 0x40, 0x44, 0x48]),
                    QuantScheme::MxFp4 => w[0] = 120 + (i % 7) as u8,
                    _ => {
                        w[..2].copy_from_slice(&[0x3801u16, 1, 0xbba1, 0x2111][i % 4].to_le_bytes())
                    }
                }
                if matches!(scheme, QuantScheme::Q4_1 | QuantScheme::Q5_1) {
                    w[2..4].copy_from_slice(&0xbc01u16.to_le_bytes());
                }
            }
            let expected = dot_row_with_activation(kind, &row, &[], &activation);
            let single = if scheme == QuantScheme::Q4_0 {
                dot_q4_0_repacked_8x8_source_row(&row, blocks)
            } else {
                expected
            };
            #[cfg(target_arch = "x86_64")]
            if matches!(scheme, QuantScheme::Q8_0 | QuantScheme::Q1_0) && avx2::available() {
                // Column zero keeps four (-128) * (-128) products per Q8 lane
                // or wrapping byte negation of -128 in Q1.
                // Rotate whole blocks to distinguish both halves and their scales.
                let packs = std::array::from_fn(|j| {
                    let mut col = blocks.clone();
                    col.rotate_left(j);
                    QuantizedActivation::Small(col)
                });
                let dot = sixteen_dot(kind, &packs, GgmlBatch::Vector);
                if is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512vnni")
                    && (scheme == QuantScheme::Q8_0 || is_x86_feature_detected!("avx512bw"))
                {
                    assert_eq!(
                        row_dot(kind, 1, &[], &activation, GgmlBatch::Vector)(&row).to_bits(),
                        expected.to_bits()
                    );
                    assert_eq!(
                        dot.unwrap()(&row).map(f32::to_bits),
                        packs
                            .each_ref()
                            .map(|p| dot_row_with_activation(kind, &row, &[], p).to_bits())
                    );
                } else {
                    assert!(dot.is_none());
                }
            }
            for (rows, reference) in [(7, expected), (8, single)] {
                assert_eq!(
                    row_dot(kind, rows, &[], &activation, GgmlBatch::Reference)(&row).to_bits(),
                    reference.to_bits(),
                    "{scheme:?}/{rows}"
                );
                #[cfg(target_arch = "x86_64")]
                if avx2::available() {
                    let packs = std::array::from_fn(|_| QuantizedActivation::Small(blocks.clone()));
                    if matches!(
                        scheme,
                        QuantScheme::Q4_0 | QuantScheme::Q5_0 | QuantScheme::Q8_0
                    ) {
                        assert!(eight_dot::<true>(kind, &packs, GgmlBatch::Vector).is_none());
                    }
                    let tile = four_dot(kind, rows, [&[]; 4], &packs[..4], GgmlBatch::Reference);
                    if scheme == QuantScheme::Q8_0 {
                        // Signing a -128 activation in a byte would overflow.
                        assert!(tile.is_none());
                        assert!(avx2::q8::pairs(packs.first_chunk().unwrap()).is_none());
                    } else {
                        assert_eq!(
                            tile.unwrap()(&row).map(f32::to_bits),
                            [reference.to_bits(); 4]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn float_rows_match_ggml_haswell() {
        use zerogravity_core::encoding::ScalarDType::*;
        // Two-token dense vs MUL_MAT_ID / single-output fallback.
        for (dtype, width, vector, matrix) in [
            (F32, 2048, 0xc02f2868, 0xc02f2888),
            (F16, 2048, 0xc02f0768, 0xc02f0764),
            (Bf16, 2048, 0xc02f63b8, 0xc02f63b8),
            (F32, 35, 0x4011fe07, 0x4011fe06),
            (F16, 35, 0x4011ff7e, 0x4011ff7e),
            (Bf16, 35, 0x401241f0, 0x401241f0),
        ] {
            let kind = StoredTensorEncoding::Scalar(dtype);
            let mut row = Vec::new();
            let mut x = Vec::new();
            for i in 0..width {
                let w = (((i * 31 + 7) % 127) as f32 - 63.) / 41.;
                x.push(((i * 37 % 113) as f32 - 56.) / 57.);
                match dtype {
                    F32 => row.extend(w.to_le_bytes()),
                    F16 => row.extend(f32_to_f16_rne(w).to_le_bytes()),
                    Bf16 => row.extend(
                        (((w.to_bits() + 0x7fff + ((w.to_bits() >> 16) & 1)) >> 16) as u16)
                            .to_le_bytes(),
                    ),
                }
            }
            for (n, outputs, routed, expected) in [
                (1, 256, false, vector),
                (2, 256, false, matrix),
                (8, 256, true, vector),
                (8, 1, false, vector),
            ] {
                let batch = GgmlBatch::for_rows(n).projection(kind, outputs, routed);
                let dot = row_dot(kind, 1, &x, &QuantizedActivation::Direct, batch);
                assert_eq!(dot(&row).to_bits(), expected, "{dtype:?}/{width}/{batch:?}");
                assert_eq!(float::dot(dtype, &row, &x, batch).to_bits(), expected);
            }
            #[cfg(target_arch = "x86_64")]
            if avx2::available() {
                let columns: [_; 4] = std::array::from_fn(|i| {
                    let mut col = x.clone();
                    col.rotate_left(i * 7);
                    col[i] = f32::from_bits(0x3f80_8000 + ((i as u32) << 16));
                    col
                });
                let inputs = columns.each_ref().map(Vec::as_slice);
                let packs = [const { QuantizedActivation::Direct }; 4];
                for batch in [GgmlBatch::Vector, GgmlBatch::Matrix] {
                    let tile = four_dot(kind, 256, inputs, &packs, batch);
                    if width == 35 {
                        assert!(tile.is_none());
                    } else {
                        assert_eq!(
                            tile.unwrap()(&row).map(f32::to_bits),
                            inputs.map(|x| float::dot(dtype, &row, x, batch).to_bits()),
                            "{dtype:?}/{batch:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_dense_retries_matrix_after_activation_rounding() {
        use zerogravity_core::encoding::ScalarDType::Bf16;
        // Haswell MUL_MAT: one vector register vs four, with 1.001 rounded to 1.
        let kind = StoredTensorEncoding::Scalar(Bf16);
        let row = [0x80, 0x3f].repeat(32);
        let mut x = [0.; 32];
        x[0] = 16_777_216.;
        x[8] = -x[0];
        x[16] = 1.001;
        x[24] = 1.001;
        for (n, outputs, routed, expected) in [
            (1, 4, false, 1.),
            (2, 4, false, 2.),
            (8, 4, false, 2.),
            (5, 1, false, 1.),
            (5, 4, true, 1.),
        ] {
            let batch = GgmlBatch::for_rows(n).projection(kind, outputs, routed);
            let dot = row_dot(kind, 1, &x, &QuantizedActivation::Direct, batch);
            assert_eq!(dot(&row), expected);
        }
    }

    #[test]
    fn packed_rows_match_ggml_haswell() {
        // llama.cpp v1.1.1 quantize_row_q8_* + ggml_vec_dot_*.
        // Nonuniform scales, high planes and cancellation across 11 blocks.
        for (scheme, expected) in [
            (QuantScheme::Q1_0, 0x420d_a7f6),
            (QuantScheme::Q2_0, 0x416d_2f70),
            (QuantScheme::Q4_0, 0x4211_eafa),
            (QuantScheme::Q4_1, 0xc0ec_756d),
            (QuantScheme::Q8_0, 0xc50d_5e2a),
            (QuantScheme::Q2K, 0x43bb_7864),
            (QuantScheme::Q3K, 0xc434_9bb0),
            (QuantScheme::Iq4Nl, 0x443f_e8e3),
            (QuantScheme::Iq4Xs, 0xc7b7_0035),
            (QuantScheme::Tq1_0, 0x4263_bb41),
            (QuantScheme::Tq2_0, 0x4322_54ac),
            (QuantScheme::Q5_0, 0xc2dd_2250),
            (QuantScheme::Q5_1, 0xc301_aba0),
            (QuantScheme::Iq2Xxs, 0xc523_6a52),
            (QuantScheme::Iq2Xs, 0xc555_66fd),
            (QuantScheme::Iq3Xxs, 0xc6b1_9d04),
            (QuantScheme::Iq1S, 0xc2a4_af9c),
            (QuantScheme::Iq3S, 0x4605_7d49),
            (QuantScheme::Iq2S, 0x4524_8f00),
            (QuantScheme::Iq1M, 0x43a0_a59d),
            (QuantScheme::MxFp4, 0x4161_9cae),
            (QuantScheme::Q4K, 0xc5d9_d056),
            (QuantScheme::Q5K, 0xc718_51e7),
            (QuantScheme::Q6K, 0xc7a5_978a),
        ] {
            let kind = StoredTensorEncoding::Quantized(scheme);
            let (width, bytes) = kind.block();
            let bytes = bytes as usize;
            let input: Vec<_> = (0..width * 11)
                .map(|i| (((83 * i + i / 13) % 311) as f32 - 155.) / 32.)
                .collect();
            let activation = QuantizedActivation::prepare(
                zerogravity_core::numerics::ProjectionContract::Source
                    .activation(kind)
                    .unwrap(),
                &input,
            )
            .unwrap();
            let mut row = vec![0; bytes * 11];
            for (i, w) in row.chunks_exact_mut(bytes).enumerate() {
                for (j, b) in w.iter_mut().enumerate() {
                    *b = (29 * j + 53 * i) as u8;
                }
                let at = match scheme {
                    QuantScheme::Q2K => 80,
                    QuantScheme::Q3K => 108,
                    QuantScheme::Tq1_0 => 52,
                    QuantScheme::Tq2_0 => 64,
                    QuantScheme::Q6K => 208,
                    _ => 0,
                };
                if matches!(
                    scheme,
                    QuantScheme::Q2K
                        | QuantScheme::Q4K
                        | QuantScheme::Q5K
                        | QuantScheme::Q4_1
                        | QuantScheme::Q5_1
                ) {
                    w[at + 2..at + 4].copy_from_slice(&(0x3041 + i as u16).to_le_bytes());
                }
                let d = [0x3801u16, 1, 0xbba1, 0x2111][i % 4];
                match scheme {
                    QuantScheme::Iq1M => {
                        for j in 0..4 {
                            let byte = &mut w[49 + 2 * j];
                            *byte = (*byte & 15) | ((((d >> (4 * j)) & 15) as u8) << 4);
                        }
                    }
                    QuantScheme::MxFp4 => w[0] = 120 + (i % 7) as u8,
                    _ => w[at..at + 2].copy_from_slice(&d.to_le_bytes()),
                }
            }
            let portable = dot_row_with_activation(kind, &row, &input, &activation);
            let selected = row_dot(kind, 1, &input, &activation, GgmlBatch::Reference)(&row);
            assert_eq!(portable.to_bits(), expected, "portable {scheme:?}");
            assert_eq!(selected.to_bits(), expected, "selected {scheme:?}");
            #[cfg(target_arch = "x86_64")]
            if avx2::available()
                && matches!(
                    scheme,
                    QuantScheme::Q4_0
                        | QuantScheme::Q4_1
                        | QuantScheme::Q5_0
                        | QuantScheme::Q5_1
                        | QuantScheme::Q8_0
                )
            {
                // First column is the Haswell fixture. Rotate the rest to catch
                // crossed four-code groups, scales and affine corrections.
                let encoding = zerogravity_core::numerics::ProjectionContract::Source
                    .activation(kind)
                    .unwrap();
                let packs = std::array::from_fn(|i| {
                    let mut col = input.clone();
                    col.rotate_left(i * 11);
                    QuantizedActivation::prepare(encoding, &col).unwrap()
                });
                let tile = eight_dot::<true>(kind, &packs, GgmlBatch::Vector).unwrap()(&row);
                assert_eq!(tile[0].to_bits(), expected, "striped {scheme:?}");
                if scheme == QuantScheme::Q8_0 {
                    // Distinct scales and signed codes on both axes of gemm4xN.
                    let weights: [_; 4] = std::array::from_fn(|i| {
                        let mut w = row.clone();
                        w.rotate_left(i * bytes);
                        w
                    });
                    let rows = weights.each_ref().map(Vec::as_slice);
                    let pair = packs.first_chunk().unwrap();
                    let dots = avx2::q8::pairs(pair).unwrap()(rows);
                    assert_eq!(dots[0][0].to_bits(), expected);
                    for (values, input) in dots.iter().zip(pair) {
                        assert_eq!(
                            values.map(f32::to_bits),
                            rows.map(|row| dot_row_with_activation(kind, row, &[], input).to_bits())
                        );
                    }
                }
                assert_eq!(
                    tile.map(f32::to_bits),
                    packs
                        .each_ref()
                        .map(|p| dot_row_with_activation(kind, &row, &[], p).to_bits())
                );
            }
            // Same bytes in GGML mul_mat and mul_mat_id with eight rows.
            let block = match scheme {
                QuantScheme::Q3K => 0xc434_9bae,
                QuantScheme::Q4K => 0xc5d9_d054,
                QuantScheme::Q5K => 0xc718_51e6,
                QuantScheme::Q6K => 0xc7a5_9788,
                QuantScheme::Iq4Xs => 0xc7b7_0034,
                QuantScheme::Iq2Xxs => 0xc523_6a4e,
                QuantScheme::Iq1S => 0xc2a4_af9a,
                QuantScheme::Iq3S => 0x4605_7d48,
                QuantScheme::Iq2S => 0x4524_8efe,
                QuantScheme::Iq1M => 0x43a0_a5a0,
                _ => expected,
            };
            let batch = GgmlBatch::Tiled.projection(kind, 16, true);
            let tail = row_dot(kind, 16, &input, &activation, batch)(&row);
            assert_eq!(tail.to_bits(), block, "block {scheme:?}");
            if batch == GgmlBatch::Tiled {
                assert_eq!(
                    portable_dot(kind, &row, &input, &activation, batch).to_bits(),
                    block
                );
            }
            // Dense IQ4_NL uses tinyBLAS at two inputs, even for one
            // output. MUL_MAT_ID above still has the vector reduction.
            let dense = GgmlBatch::for_rows(2).projection(kind, 1, false);
            let dense_bits = if scheme == QuantScheme::Iq4Nl {
                0x443f_e8e0
            } else {
                expected
            };
            assert_eq!(
                row_dot(kind, 1, &input, &activation, dense)(&row).to_bits(),
                dense_bits,
                "dense {scheme:?}"
            );
            assert_eq!(
                portable_dot(kind, &row, &input, &activation, dense).to_bits(),
                dense_bits
            );
            #[cfg(target_arch = "x86_64")]
            if avx2::available() {
                let encoding = zerogravity_core::numerics::ProjectionContract::Source
                    .activation(kind)
                    .unwrap();
                // Preserve the Haswell first column; cross signs, scales and
                // group boundaries in the others, including vector-only TQ.
                let columns: [_; 32] = std::array::from_fn(|c| {
                    let mut col = input.clone();
                    col.rotate_left(11 * c);
                    if c % 2 != 0 {
                        col.iter_mut().for_each(|x| *x *= -0.5);
                    }
                    col
                });
                let packs = columns
                    .each_ref()
                    .map(|col| QuantizedActivation::prepare(encoding, col).unwrap());
                for (mode, bits) in [
                    (GgmlBatch::Reference, expected),
                    (batch, block),
                    (dense, dense_bits),
                ] {
                    let tile = four_dot(
                        kind,
                        1,
                        std::array::from_fn(|c| columns[c].as_slice()),
                        &packs[..4],
                        mode,
                    )
                    .unwrap()(&row);
                    assert_eq!(tile[0].to_bits(), bits);
                    assert_eq!(
                        tile.map(f32::to_bits),
                        std::array::from_fn(|c| portable_dot(
                            kind,
                            &row,
                            &columns[c],
                            &packs[c],
                            mode
                        )
                        .to_bits()),
                        "four-column tile {scheme:?} {mode:?}"
                    );
                }
                // Reuse these rows through the window scheduler. A ragged
                // band shares the same stripe with eight, four and one reader.
                if batch.uses_block_dot(kind) {
                    use crate::source::{
                        MatVecRegion, SourceIdentity,
                        batch::{BatchInputs, StripeBudget},
                    };
                    let inputs = columns.each_ref().map(Vec::as_slice);
                    let mut weights = row.repeat(17);
                    weights[row.len()..2 * row.len()].rotate_left(bytes);
                    let window = MatVecRegion {
                        source_identity: SourceIdentity::unbound(),
                        tensor_name: "packed.weight",
                        kind,
                        columns: input.len(),
                        rows: 17,
                        packed_weights: &weights,
                        activation: &input,
                    };
                    for n in [29, 32] {
                        let mut outputs = vec![f32::NAN; n * 18];
                        let mut tile = BatchInputs::new(&inputs[..n]);
                        tile.prepare::<true>(encoding, input.len(), 18, 0, Some((kind, batch, 32)))
                            .unwrap()
                            .project_window::<true>(
                                window,
                                None,
                                &mut outputs[1..],
                                batch,
                                StripeBudget::Prompt(32),
                                &false.into(),
                            )
                            .unwrap();
                        for (out, pack) in outputs.chunks_exact(18).zip(&packs) {
                            assert!(out[0].is_nan());
                            for (value, w) in out[1..].iter().zip(weights.chunks_exact(row.len())) {
                                assert_eq!(
                                    value.to_bits(),
                                    portable_dot(kind, w, &[], pack, batch).to_bits(),
                                    "{scheme:?} panel {n}"
                                );
                            }
                        }
                    }
                }
                let grid = iq::codebook(scheme).is_some();
                if grid
                    || matches!(
                        scheme,
                        QuantScheme::Q2K | QuantScheme::Q6K | QuantScheme::Iq4Xs
                    )
                {
                    let paired = packs.first_chunk().unwrap();
                    let dot = sixteen_dot(kind, paired, batch);
                    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vnni")
                    {
                        let actual = dot.unwrap()(&row).map(f32::to_bits);
                        assert_eq!(actual[0], block);
                        assert_eq!(
                            actual,
                            paired
                                .each_ref()
                                .map(|p| portable_dot(kind, &row, &[], p, batch).to_bits()),
                            "paired low-bit tile {scheme:?}"
                        );
                        if grid {
                            let all = grid32_dot(kind, &packs, batch).unwrap()(&row);
                            assert_eq!(
                                all.map(f32::to_bits),
                                packs
                                    .each_ref()
                                    .map(|p| portable_dot(kind, &row, &[], p, batch).to_bits()),
                                "two-band grid {scheme:?}"
                            );
                        }
                    } else {
                        assert!(dot.is_none());
                    }
                }
                if grid
                    || matches!(
                        scheme,
                        QuantScheme::Q4K | QuantScheme::Q5K | QuantScheme::Q6K
                    )
                {
                    let expected = std::array::from_fn::<_, 8, _>(|c| {
                        portable_dot(kind, &row, &columns[c], &packs[c], batch).to_bits()
                    });
                    assert_eq!(
                        avx2::eight_dot::<false>(
                            kind,
                            packs.first_chunk().unwrap(),
                            GgmlBatch::Tiled
                        )
                        .unwrap()(&row)
                        .map(f32::to_bits),
                        expected,
                        "eight-column block tile {scheme:?}"
                    );
                    assert_eq!(
                        avx2::eight_dot::<true>(
                            kind,
                            packs.first_chunk().unwrap(),
                            GgmlBatch::Tiled
                        )
                        .unwrap()(&row)
                        .map(f32::to_bits),
                        expected,
                        "striped K tile {scheme:?}"
                    );
                    if matches!(scheme, QuantScheme::Q4K | QuantScheme::Q5K) {
                        let paired = packs[..16].try_into().unwrap();
                        let expected = std::array::from_fn(|c| {
                            portable_dot(kind, &row, &columns[c], &packs[c], batch).to_bits()
                        });
                        for actual in [
                            avx2::paired_affine::dot(kind, paired, GgmlBatch::Tiled).unwrap()(&row),
                            avx2::sixteen_dot(kind, paired, GgmlBatch::Tiled).unwrap()(&row),
                        ] {
                            assert_eq!(
                                actual.map(f32::to_bits),
                                expected,
                                "paired affine tile {scheme:?}"
                            );
                        }

                        // One complete output band and a tail, with distinct rows.
                        let mut weights = row.repeat(17);
                        for (i, row) in weights.chunks_exact_mut(row.len()).enumerate() {
                            *row.last_mut().unwrap() ^= i as u8;
                        }
                        let mut panel = [[f32::NAN; 16]; 17];
                        avx2::paired_affine::striped_panel::<4>(kind, paired, GgmlBatch::Tiled)
                            .unwrap()(&weights, &mut panel);
                        for n in [16, 24, 32] {
                            let slabs = avx2::affine_slabs::AffineSlabs::prepare(
                                kind,
                                &packs[..n],
                                GgmlBatch::Tiled,
                            )
                            .unwrap();
                            let mut original = [[f32::NAN; 17]; 32];
                            let mut interleaved = original;
                            slabs.project::<false>(
                                &mut original.each_mut().map(|r| &mut r[..]),
                                &weights,
                                row.len(),
                            );
                            slabs.project::<true>(
                                &mut interleaved.each_mut().map(|r| &mut r[..]),
                                &weights,
                                row.len(),
                            );
                            for c in 0..n {
                                for (r, row) in weights.chunks_exact(row.len()).enumerate() {
                                    let expected =
                                        portable_dot(kind, row, &columns[c], &packs[c], batch);
                                    if n == 16 {
                                        assert_eq!(panel[r][c].to_bits(), expected.to_bits());
                                    }
                                    assert_eq!(
                                        original[c][r].to_bits(),
                                        expected.to_bits(),
                                        "{scheme:?} {n} columns"
                                    );
                                    assert_eq!(
                                        interleaved[c][r].to_bits(),
                                        expected.to_bits(),
                                        "interleaved {scheme:?} {n} columns"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn paired_stripes_keep_extreme_signed_products() {
        if !avx2::available() {
            return;
        }
        let packs = std::array::from_fn(|col| {
            let x = (17 * col as i16 - 128) as i8;
            QuantizedActivation::Big(vec![Q8KBlock {
                qs: [x; 256],
                sums: [16 * i16::from(x); 16],
                sums32: [32 * i16::from(x); 8],
                d: 1.,
            }])
        });
        let check = |scheme, row: &[u8]| {
            let kind = StoredTensorEncoding::Quantized(scheme);
            let batch = GgmlBatch::Tiled;
            let actual = sixteen_dot(kind, &packs, batch).unwrap()(row);
            let expected = packs
                .each_ref()
                .map(|p| portable_dot(kind, row, &[], p, batch).to_bits());
            assert_eq!(actual.map(f32::to_bits), expected, "{scheme:?}");
            if let Some(panel) = matrix_panel(kind, &packs, batch) {
                let mut out = [[0.; 4]; 16];
                panel.project(
                    kind,
                    &mut out.each_mut().map(|x| &mut x[..]),
                    &row.repeat(4),
                    row.len(),
                    0,
                );
                assert_eq!(
                    out.map(|col| col.map(f32::to_bits)),
                    expected.map(|v| [v; 4]),
                    "{scheme:?} panel"
                );
            }
        };
        let mut row = [0xff; 176]; // maximum codes, scales and minima
        row[..4].copy_from_slice(&[0, 0x3c, 0, 0x38]);
        check(QuantScheme::Q5K, &row);
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vnni") {
            let mut affine = [0xff; 84];
            affine[80..].copy_from_slice(&row[..4]);
            check(QuantScheme::Q2K, &affine);
            let mut six = [0; 210]; // centered -32, most negative subscale
            six[192..208].fill(0x80);
            six[208..].copy_from_slice(&row[..2]);
            check(QuantScheme::Q6K, &six);
            let mut grid = [0xff; 66]; // all negative signs, including against -128
            grid[..2].copy_from_slice(&row[..2]);
            check(QuantScheme::Iq2Xxs, &grid);
            let mut shifted = [0x87; 56]; // opposite shifts within each 16-code group
            shifted[48..].copy_from_slice(&[7, 0, 7, 0, 7, 0xc0, 7, 0x30]);
            check(QuantScheme::Iq1M, &shifted);
            // Extreme folded weights (-135, +135) with a nonzero block sum.
            let mut ternary = [0xff; 50];
            ternary[..2].copy_from_slice(&row[..2]);
            ternary[2..6].fill(0);
            for meta in ternary[34..].chunks_exact_mut(2) {
                meta.copy_from_slice(&0x7fffu16.to_le_bytes());
            }
            ternary[34..36].copy_from_slice(&0xf000u16.to_le_bytes());
            check(QuantScheme::Iq1S, &ternary);
        }
    }

    #[test]
    fn small_activation_keeps_ties_even_half_scales_and_zero() {
        for scheme in [QuantScheme::Q4_0, QuantScheme::Q4_1, QuantScheme::Q8_0] {
            let kind = StoredTensorEncoding::Quantized(scheme);
            let mut input = [0.0; 32];
            input[..7].copy_from_slice(&[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5]);
            let QuantizedActivation::Small(blocks) = QuantizedActivation::prepare(
                zerogravity_core::numerics::ProjectionContract::Source
                    .activation(kind)
                    .unwrap(),
                &input,
            )
            .unwrap() else {
                panic!("expected small activation");
            };
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0].d.to_bits(), 1.0f32.to_bits());
            assert_eq!(blocks[0].s.to_bits(), 127.0f32.to_bits());
            assert_eq!(&blocks[0].qs[..7], &[127, 0, 2, 2, 0, -2, -2]);
            assert!(blocks[0].qs[7..].iter().all(|&q| q == 0));
            let QuantizedActivation::Small(blocks) = QuantizedActivation::prepare(
                zerogravity_core::numerics::ProjectionContract::Source
                    .activation(kind)
                    .unwrap(),
                &[1.0; 32],
            )
            .unwrap() else {
                panic!("expected small activation");
            };
            assert_eq!(blocks[0].d.to_bits(), 0x3c01_0000); // f16 RNE of 1/127
            assert_eq!(blocks[0].s.to_bits(), 32.0f32.to_bits());
            assert_eq!(blocks[0].qs, [127; 32]);
            for zero in [0.0, -0.0] {
                let QuantizedActivation::Small(blocks) = QuantizedActivation::prepare(
                    zerogravity_core::numerics::ProjectionContract::Source
                        .activation(kind)
                        .unwrap(),
                    &[zero; 32],
                )
                .unwrap() else {
                    panic!("expected small activation");
                };
                assert_eq!(blocks[0].d.to_bits(), 0);
                assert_eq!(blocks[0].s.to_bits(), 0);
                assert_eq!(blocks[0].qs, [0; 32]);
            }
        }
    }

    #[test]
    fn small_activation_rounds_scale_and_sum_independently() {
        // Signed cancellation, half subnormal and overflow, inverse overflow.
        let input = [0.03125, 0.00001, 16384., f32::from_bits(1)]
            .map(|peak| std::array::from_fn::<_, 32, _>(|j| if j < 12 { -peak } else { peak }));
        let QuantizedActivation::Small(blocks) =
            QuantizedActivation::prepare(ActivationEncoding::GgmlQ8_1, input.as_flattened())
                .unwrap()
        else {
            unreachable!()
        };
        for (block, x) in blocks.iter().zip(input) {
            let (d, inv) = q8_scales::<false>(x[31]);
            let codes = q8_codes(&x, inv);
            let sum = codes.iter().map(|&q| i32::from(q)).sum::<i32>();
            let half = |v| f16_to_f32(f32_to_f16_rne(v)).to_bits();
            assert_eq!(block.qs, codes);
            assert_eq!(block.d.to_bits(), half(d));
            assert_eq!(block.s.to_bits(), half(sum as f32 * d));
        }
    }

    #[test]
    fn q8_k_keeps_first_signed_maximum_and_zero() {
        // Check byte order across both 128-bit halves and every 32-code pack.
        let input = std::array::from_fn::<_, 256, _>(|i| i as f32 - 127.5);
        let inv = 127. / 127.5;
        let QuantizedActivation::Big(blocks) =
            QuantizedActivation::prepare(ActivationEncoding::GgmlQ8K, &input).unwrap()
        else {
            panic!("expected Q8_K activation");
        };
        let expected = input.map(|x| (x * inv).round_ties_even() as i8);
        assert_eq!(blocks[0].qs, expected);
        #[cfg(target_arch = "x86_64")]
        for (group, sum) in expected.chunks_exact(32).zip(blocks[0].sums32) {
            assert_eq!(sum, group.iter().map(|&x| i16::from(x)).sum::<i16>());
        }
        // The first maximum is in a later vector and a higher lane than the tie.
        let mut tied = [0.; 256];
        tied[119] = -127.;
        tied[120] = 127.;
        assert_eq!(q8_packer::<256, true>()(&tied).0, 1.);
        let mut tiny = [0.; 32];
        tiny[7] = -f32::from_bits(1);
        assert_eq!(q8_packer::<32, false>()(&tiny).1[7], i8::MIN);
        let kind = StoredTensorEncoding::Quantized(QuantScheme::Q6K);
        for (first, scale, code) in [(127.0, -1.0f32, -2), (-127.0, 1.0, 2)] {
            let mut input = [0.0; 256];
            input[..4].copy_from_slice(&[first, -first, 0.5, 1.5]);
            let QuantizedActivation::Big(blocks) = QuantizedActivation::prepare(
                zerogravity_core::numerics::ProjectionContract::Source
                    .activation(kind)
                    .unwrap(),
                &input,
            )
            .unwrap() else {
                panic!("expected Q8_K activation");
            };
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0].d.to_bits(), scale.to_bits());
            assert_eq!(&blocks[0].qs[..4], &[-127, 127, 0, code]);
            assert!(blocks[0].qs[4..].iter().all(|&q| q == 0));
        }
        for zero in [0.0, -0.0] {
            let QuantizedActivation::Big(blocks) = QuantizedActivation::prepare(
                zerogravity_core::numerics::ProjectionContract::Source
                    .activation(kind)
                    .unwrap(),
                &[zero; 256],
            )
            .unwrap() else {
                panic!("expected Q8_K activation");
            };
            assert_eq!(blocks[0].d.to_bits(), 0);
            assert_eq!(blocks[0].qs, [0; 256]);
        }
    }

    #[test]
    fn activation_rejects_misaligned_or_nonfinite_inputs() {
        for scheme in [
            QuantScheme::Q4_0,
            QuantScheme::Q4_1,
            QuantScheme::Q8_0,
            QuantScheme::Q6K,
        ] {
            let kind = StoredTensorEncoding::Quantized(scheme);
            let width = kind.block().0 as usize;
            assert!(matches!(
                QuantizedActivation::prepare(
                    zerogravity_core::numerics::ProjectionContract::Source
                        .activation(kind)
                        .unwrap(),
                    &vec![0.0; width - 1]
                ),
                Err(Error::Malformed(_))
            ));
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(matches!(
                    QuantizedActivation::prepare(
                        zerogravity_core::numerics::ProjectionContract::Source
                            .activation(kind)
                            .unwrap(),
                        &vec![value; width]
                    ),
                    Err(Error::Malformed(_))
                ));
            }
        }
    }

    #[test]
    fn source_exact_blocks_match_hand_computed_integer_fixtures() {
        // Exact small fixtures, not a dequantized-f32 comparison or general GEMV qualification.
        for (scheme, expected) in [
            (QuantScheme::Q4_0, 6096.0f32),
            (QuantScheme::Q4_1, 1016.0),
            (QuantScheme::Q8_0, -1016.0),
            (QuantScheme::Q6K, -24384.0),
        ] {
            let kind = StoredTensorEncoding::Quantized(scheme);
            let (width, bytes) = kind.block();
            let input = vec![127.0; width as usize];
            let activation = QuantizedActivation::prepare(
                zerogravity_core::numerics::ProjectionContract::Source
                    .activation(kind)
                    .unwrap(),
                &input,
            )
            .unwrap();
            let mut row = vec![0u8; bytes as usize];
            match scheme {
                QuantScheme::Q4_0 => {
                    row[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                    row[2..].fill(0xa9); // 16 ones + 16 twos
                }
                QuantScheme::Q4_1 => {
                    row[..2].copy_from_slice(&0x3800u16.to_le_bytes());
                    row[2..4].copy_from_slice(&0xbc00u16.to_le_bytes());
                    row[4..].fill(0x32); // d=1/2, m=-1: 16 zeros + 16 halves
                }
                QuantScheme::Q8_0 => {
                    row[..2].copy_from_slice(&0x3800u16.to_le_bytes());
                    for pair in row[2..].chunks_exact_mut(2) {
                        pair.copy_from_slice(&[(-3i8) as u8, 2]);
                    }
                }
                QuantScheme::Q6K => {
                    row[..128].fill(0x21);
                    row[128..192].fill(0xaa); // codes 33/34, before -32 correction
                    row[192..208].fill(255); // signed local scales = -1
                    row[208..].copy_from_slice(&0x3800u16.to_le_bytes());
                }
                _ => unreachable!(),
            }
            assert_eq!(
                dot_row_with_activation(kind, &row, &input, &activation).to_bits(),
                expected.to_bits(),
                "{scheme:?}"
            );
            if scheme == QuantScheme::Q4_0 {
                let QuantizedActivation::Small(blocks) = &activation else {
                    panic!("expected small activation");
                };
                assert_eq!(
                    dot_q4_0_repacked_8x8_source_row(&row, blocks).to_bits(),
                    expected.to_bits()
                );
            }
        }
    }

    #[test]
    fn q4_0_repacked_block_order_stays_distinct_from_eight_lane_reduction() {
        let kind = StoredTensorEncoding::Quantized(QuantScheme::Q4_0);
        let mut input = [0.0; 96];
        for block in input.chunks_exact_mut(32) {
            block[31] = 127.0; // d=1; this position's weight is zero
        }
        input[0] = -64.0;
        input[36] = 1.0;
        input[64] = 64.0;
        let activation = QuantizedActivation::prepare(
            zerogravity_core::numerics::ProjectionContract::Source
                .activation(kind)
                .unwrap(),
            &input,
        )
        .unwrap();
        let QuantizedActivation::Small(blocks) = &activation else {
            panic!("expected small activation");
        };
        let mut row = [0x88u8; 54];
        for block in row.chunks_exact_mut(18) {
            block[..2].copy_from_slice(&0x7800u16.to_le_bytes()); // 32768
            block[2] = 0x80; // first weight = -8
        }
        row[18..20].copy_from_slice(&0x3c00u16.to_le_bytes());
        row[20] = 0x88;
        row[24] = 0x89; // second block's lane 1 contributes +1
        // Block sums: 2^24, 1, -2^24. Serial block FMA loses the 1;
        // lane 0 cancels before lane 1 is added in the nonrepacked schedule.
        assert_eq!(dot_q4_0_repacked_8x8_source_row(&row, blocks).to_bits(), 0);
        assert_eq!(
            dot_row_with_activation(kind, &row, &input, &activation).to_bits(),
            1.0f32.to_bits()
        );
    }
}
