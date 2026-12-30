//! Direct GGML small-block products. Stage activations, not weights.
//! Preserve all eight FP32 chains per input until the final reduction.
use super::*;

fn columns<const N: usize>(packs: &[QuantizedActivation; N]) -> Option<[&[Q8SmallBlock]; N]> {
    let mut cols: [&[Q8SmallBlock]; N] = [&[]; N];
    for (dst, pack) in cols.iter_mut().zip(packs) {
        let QuantizedActivation::Small(blocks) = pack else {
            return None;
        };
        *dst = blocks;
    }
    Some(cols)
}

// Two whole input blocks per vector, tokens j and j+8. No Q8_1 sums:
// 576 bytes per 16 inputs, within the two 320-byte eight-input slabs.
// Q8_0 weights need unsigned inputs; Q1_0 signs the original bytes.
pub(super) struct Q8Slab16<const BIASED: bool> {
    pairs: [__m512i; 8],
    scales: __m512,
}

#[inline]
#[target_feature(enable = "avx2,avx512f")]
fn input_pair(a: &Q8SmallBlock, b: &Q8SmallBlock) -> __m512i {
    join(load_input(&a.qs), load_input(&b.qs))
}

#[target_feature(enable = "avx2,avx512f")]
pub(super) fn prepare_q8<const BIASED: bool>(
    packs: &[QuantizedActivation; 16],
) -> Option<Vec<Q8Slab16<BIASED>>> {
    let cols = columns(packs)?;
    let bias = _mm512_set1_epi32(i32::from_le_bytes([128; 4]));
    let mut slabs = Vec::with_capacity(cols[0].len());
    for b in 0..cols[0].len() {
        let inputs = cols.map(|col| &col[b]);
        let pairs = std::array::from_fn(|j| {
            let pair = input_pair(inputs[j], inputs[j + 8]);
            if BIASED {
                _mm512_xor_si512(pair, bias)
            } else {
                pair
            }
        });
        let scales = inputs.map(|x| x.d);
        // SAFETY: one complete vector of sixteen activation scales.
        let scales = unsafe { _mm512_loadu_ps(scales.as_ptr()) };
        slabs.push(Q8Slab16 { pairs, scales });
    }
    Some(slabs)
}

#[inline]
#[target_feature(enable = "avx512f")]
fn scale_indices() -> [__m512i; 8] {
    std::array::from_fn(|j| {
        let lo = _mm512_set1_epi32(j as i32);
        let hi = _mm512_set1_epi32((j + 8) as i32);
        _mm512_mask_blend_epi32(0xff00, lo, hi)
    })
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni")]
pub(super) fn dot_q8(row: &[u8], slabs: &[Q8Slab16<true>]) -> [f32; 16] {
    let mut lanes = [_mm512_setzero_ps(); 8];
    let bias = _mm512_set1_epi32(i32::from_le_bytes([128; 4]));
    let indices = scale_indices();
    for (w, slab) in row.as_chunks::<34>().0.iter().zip(slabs) {
        let d = half(u16::from_le_bytes([w[0], w[1]]));
        let scales = _mm512_mul_ps(_mm512_set1_ps(d), slab.scales);
        let weights = _mm512_broadcast_i64x4(load(w.last_chunk().unwrap()));
        // (x + 128) * w - 128 * w, per four signed weights. No byte
        // negation or saturating pair, even for four (-128) * (-128).
        let zero = _mm512_setzero_si512();
        let correction = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias, weights));
        for j in 0..8 {
            let dot = _mm512_dpbusd_epi32(correction, slab.pairs[j], weights);
            let scale = _mm512_permutexvar_ps(indices[j], scales);
            lanes[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), scale, lanes[j]);
        }
    }
    finish16(lanes)
}

// A set Q1_0 bit means +1. Negate clear bits in bytes, so -128 wraps
// to itself just as in GGML's PSIGNB, then sum four signed codes per lane.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn q1_pair(x: __m512i, positive: u64) -> __m512 {
    let zero = _mm512_setzero_si512();
    let signed = _mm512_mask_sub_epi8(x, !positive, zero, x);
    _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, _mm512_set1_epi8(1), signed))
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vnni")]
pub(super) fn dot_q1(row: &[u8], slabs: &[Q8Slab16<false>]) -> [f32; 16] {
    let mut lanes = [_mm512_setzero_ps(); 8];
    let indices = scale_indices();
    let groups = slabs.as_chunks::<4>().0;
    for (w, group) in row.as_chunks::<18>().0.iter().zip(groups) {
        let mut sub = [_mm512_setzero_ps(); 8];
        for (&bytes, slab) in w[2..].as_chunks::<4>().0.iter().zip(group) {
            let bits = u64::from(u32::from_le_bytes(bytes));
            let positive = bits | (bits << 32);
            for j in 0..8 {
                let dot = q1_pair(slab.pairs[j], positive);
                let scale = _mm512_permutexvar_ps(indices[j], slab.scales);
                sub[j] = _mm512_fmadd_ps(scale, dot, sub[j]);
            }
        }
        let d = _mm512_set1_ps(half(u16::from_le_bytes([w[0], w[1]])));
        for j in 0..8 {
            lanes[j] = _mm512_fmadd_ps(d, sub[j], lanes[j]);
        }
    }
    finish16(lanes)
}

// Pair consecutive groups instead of readers. Only the integer dots are
// independent: fold both halves in order before applying the weight scale.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vnni")]
pub(in crate::source::quantization) fn dot_q1_single(row: &[u8], blocks: &[Q8SmallBlock]) -> f32 {
    let mut lanes = _mm256_setzero_ps();
    let groups = blocks.as_chunks::<4>().0;
    for (w, group) in row.as_chunks::<18>().0.iter().zip(groups) {
        let mut sub = _mm256_setzero_ps();
        let pairs = group.as_chunks::<2>().0;
        for (&bytes, [a, b]) in w[2..].as_chunks::<8>().0.iter().zip(pairs) {
            let dot = q1_pair(input_pair(a, b), u64::from_le_bytes(bytes));
            sub = _mm256_fmadd_ps(_mm256_set1_ps(a.d), _mm512_castps512_ps256(dot), sub);
            sub = _mm256_fmadd_ps(_mm256_set1_ps(b.d), high_half(dot), sub);
        }
        let d = _mm256_set1_ps(half(u16::from_le_bytes([w[0], w[1]])));
        lanes = _mm256_fmadd_ps(d, sub, lanes);
    }
    sum8(lanes)
}

#[inline]
#[target_feature(enable = "avx2,avx512f")]
fn high_half(v: __m512) -> __m256 {
    _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v)))
}

#[inline]
#[target_feature(enable = "avx2,avx512f")]
fn finish16(lanes: [__m512; 8]) -> [f32; 16] {
    let lo = lanes.map(|v| _mm512_castps512_ps256(v));
    let hi = lanes.map(|v| high_half(v));
    let values = [lo, hi].map(|rows| crate::avx2::sum8_rows(rows));
    *values.as_flattened().first_chunk().unwrap()
}

#[repr(C, align(32))]
pub(super) struct Slab {
    groups: [__m256i; 8],
    scales: [f32; 8],
    sums: [f32; 8],
}

#[target_feature(enable = "avx2")]
pub(super) fn prepare(
    kind: StoredTensorEncoding,
    packs: &[QuantizedActivation; 8],
) -> Option<Vec<Slab>> {
    let signed = match kind {
        Quantized(Q4_0 | Q5_0 | Q8_0) => true,
        Quantized(Q4_1 | Q5_1) => false,
        _ => return None,
    };
    let cols = columns(packs)?;
    let mut slabs = Vec::with_capacity(cols[0].len());
    let mut min = _mm256_setzero_si256();
    for b in 0..cols[0].len() {
        let inputs = cols.map(|col| &col[b]);
        let x = inputs.map(|x| {
            // SAFETY: one complete unaligned code vector.
            unsafe { _mm256_loadu_si256(x.qs.as_ptr().cast()) }
        });
        if signed {
            for v in x {
                min = _mm256_min_epi8(min, v);
            }
        }
        slabs.push(Slab {
            groups: transpose8(x),
            scales: inputs.map(|x| x.d),
            sums: inputs.map(|x| x.s),
        });
    }
    // PSIGNB cannot negate -128. Keep the four-column/row fallback.
    let extreme = _mm256_cmpeq_epi8(min, _mm256_set1_epi8(i8::MIN));
    (_mm256_movemask_epi8(extreme) == 0).then_some(slabs)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn dot(kind: StoredTensorEncoding, row: &[u8], slabs: &[Slab]) -> [f32; 8] {
    match kind {
        Quantized(Q4_0) => tile::<18>(row, slabs),
        Quantized(Q4_1) => tile::<20>(row, slabs),
        Quantized(Q5_0) => tile::<22>(row, slabs),
        Quantized(Q5_1) => tile::<24>(row, slabs),
        Quantized(Q8_0) => tile::<34>(row, slabs),
        _ => unreachable!("validated small-block columns"),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
fn tile<const BYTES: usize>(row: &[u8], slabs: &[Slab]) -> [f32; 8] {
    let mut lanes = [_mm256_setzero_ps(); 8];
    let mut offset = _mm256_setzero_ps();
    for (w, slab) in row.as_chunks::<BYTES>().0.iter().zip(slabs) {
        let d = half(u16::from_le_bytes([w[0], w[1]]));
        // SAFETY: eight complete F32 words in each field.
        let scales = _mm256_mul_ps(_mm256_set1_ps(d), unsafe {
            _mm256_loadu_ps(slab.scales.as_ptr())
        });
        if matches!(BYTES, 20 | 24) {
            let m = half(u16::from_le_bytes([w[2], w[3]]));
            // SAFETY: eight complete F32 words.
            let sums = unsafe { _mm256_loadu_ps(slab.sums.as_ptr()) };
            offset = _mm256_add_ps(offset, _mm256_mul_ps(_mm256_set1_ps(m), sums));
        }
        let codes = if BYTES == 34 {
            *w.last_chunk::<32>().unwrap()
        } else {
            let (low, bias) = small_codes(w);
            // SAFETY: all 32 bytes initialized. The centered codes fit i8.
            unsafe { std::mem::transmute::<__m256i, [u8; 32]>(_mm256_sub_epi8(low, bias)) }
        };
        for (i, lane) in lanes.iter_mut().enumerate() {
            let weights = _mm256_set1_epi32(i32::from_le_bytes(codes.as_chunks::<4>().0[i]));
            // The largest signed pair is 2 * 128 * 127; unsigned codes are at most 31.
            let x = slab.groups[i];
            let pair = if matches!(BYTES, 20 | 24) {
                _mm256_maddubs_epi16(weights, x)
            } else {
                _mm256_maddubs_epi16(_mm256_abs_epi8(weights), _mm256_sign_epi8(x, weights))
            };
            let dot = _mm256_madd_epi16(pair, _mm256_set1_epi16(1));
            *lane = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), scales, *lane);
        }
    }
    // Same horizontal tree as sum8, across vectors instead of lanes.
    let [a, b, c, d, e, f, g, h] = lanes;
    let even = _mm256_add_ps(_mm256_add_ps(a, e), _mm256_add_ps(c, g));
    let odd = _mm256_add_ps(_mm256_add_ps(b, f), _mm256_add_ps(d, h));
    let sum = _mm256_add_ps(even, odd);
    finish_k8(if matches!(BYTES, 20 | 24) {
        _mm256_add_ps(sum, offset)
    } else {
        sum
    })
}
