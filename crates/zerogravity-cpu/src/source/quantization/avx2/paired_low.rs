//! Direct tiled Q8_K readers. Two 32-code inputs per VNNI operation.
use super::*;

// 4,160 bytes per block, or 4,672 with minima: at most two Q6Slab8s.
pub(super) struct Readers {
    groups: [[__m512i; 8]; 8],
    scales: __m512,
}

pub(super) struct WithSums {
    readers: Readers,
    sums: [__m512i; 8],
}

#[inline]
#[target_feature(enable = "avx512f")]
fn bias() -> __m512i {
    _mm512_set1_epi32(i32::from_le_bytes([128; 4]))
}

#[inline]
#[target_feature(enable = "avx2,avx512f")]
fn readers(bands: Bands<'_>, unsigned: bool) -> Readers {
    let groups = std::array::from_fn(|g| {
        std::array::from_fn(|j| {
            // Pair i and i+4 within each band for the final reduction.
            let x = |i: usize| load_input(&bands[j / 4][i].qs.as_chunks::<32>().0[g]);
            let pair = join(x(j % 4), x(j % 4 + 4));
            if unsigned {
                _mm512_xor_si512(pair, bias())
            } else {
                pair
            }
        })
    });
    let scales = bands.map(|band| band.map(|a| a.d));
    // SAFETY: two contiguous bands of eight FP32 scales.
    let scales = unsafe { _mm512_loadu_ps(scales.as_flattened().as_ptr()) };
    Readers { groups, scales }
}

#[target_feature(enable = "avx2,avx512f")]
pub(super) fn prepare_signed(packs: &[QuantizedActivation; 16]) -> Option<Vec<Readers>> {
    Some(
        paired_k_blocks(packs)?
            .map(|bands| readers(bands, true))
            .collect(),
    )
}

#[target_feature(enable = "avx2,avx512f")]
pub(super) fn prepare_low(packs: &[QuantizedActivation; 16]) -> Option<Vec<WithSums>> {
    Some(
        paired_k_blocks(packs)?
            .map(|bands| {
                // One signed sum pair per reader, in adjacent 16-code order.
                let [lo, hi] = bands.map(|band| transpose8(band.map(|a| sums(a))));
                WithSums {
                    readers: readers(bands, false),
                    sums: std::array::from_fn(|g| join(lo[g], hi[g])),
                }
            })
            .collect(),
    )
}

// Sum eight i32 lanes per reader before the first FP32 rounding.
// Merging the bands puts readers i, i+4, i+8, i+12 in successive quarters.
#[inline]
#[target_feature(enable = "avx512f")]
fn scaled(d: f32, dots: [__m512i; 8]) -> __m512 {
    let quarters = std::array::from_fn::<_, 4, _>(|i| {
        let (a, b) = (dots[i], dots[i + 4]);
        _mm512_add_epi32(
            _mm512_shuffle_i32x4::<0x88>(a, b),
            _mm512_shuffle_i32x4::<0xdd>(a, b),
        )
    });
    let [a, b] = std::array::from_fn(|i| {
        let (a, b) = (quarters[2 * i], quarters[2 * i + 1]);
        _mm512_add_epi32(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b))
    });
    let totals = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
    _mm512_mul_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(totals))
}

#[inline]
#[target_feature(enable = "avx512f")]
fn finish(acc: __m512) -> [f32; 16] {
    let mut out = [0.; 16];
    // SAFETY: one complete unaligned vector.
    unsafe { _mm512_storeu_ps(out.as_mut_ptr(), acc) };
    out
}

// (x + 128)*w - 128*w. Four corrected products fit one signed word
// (4*128*62 at most). The scale's high word must be zero so the sign
// extension of the dot contributes nothing to the word multiply-add.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512vnni")]
fn signed_group(dots: &mut [__m512i; 8], pairs: &[__m512i; 8], weights: __m256i, scale: __m512i) {
    let zero = _mm512_setzero_si512();
    let codes = _mm512_broadcast_i64x4(weights);
    let correction = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias(), codes));
    for (dot, &x) in dots.iter_mut().zip(pairs) {
        let p = _mm512_dpbusd_epi32(correction, x, codes);
        *dot = _mm512_dpwssd_epi32(*dot, p, scale);
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni")]
pub(super) fn grid<const N: usize, G: Grid<N>>(_: G, row: &[u8], slabs: &[Readers]) -> [f32; 16] {
    // Tiled IQ1 folds the signed eighths before the block's first rounding.
    let fold = G::CORRECTION != Correction::None;
    let factor = if fold { 0.125 } else { G::FACTOR };
    let zero = _mm512_setzero_si512();
    let mut acc = _mm512_setzero_ps();
    for (w, slab) in row.as_chunks::<N>().0.iter().zip(slabs) {
        let mut dots = [zero; 8];
        for (g, pairs) in slab.groups.iter().enumerate() {
            let (group, negative) = G::packed_group(w, g);
            let codes = grid_weights(&group, negative, fold);
            // Two 16-code halves per reader, with independent positive scales.
            let [lo, hi] = group.scales.map(|s| _mm512_set1_epi32(i32::from(s)));
            let scale = _mm512_mask_blend_epi32(0xf0f0, lo, hi);
            signed_group(&mut dots, pairs, codes, scale);
        }
        let d = half(G::scale(w)) * factor;
        acc = _mm512_fmadd_ps(scaled(d, dots), slab.scales, acc);
    }
    finish(acc)
}

// Tiled Q6_K completes the integer block before rounding, so center the
// codes once for all readers instead of correcting each reader's sums.
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni")]
pub(super) fn q6_k(row: &[u8], slabs: &[Readers]) -> [f32; 16] {
    let mut acc = _mm512_setzero_ps();
    for (w, slab) in row.as_chunks::<210>().0.iter().zip(slabs) {
        let mut dots = [_mm512_setzero_si512(); 8];
        let (d, _) = for_q6_groups(w, |g, codes, factors| {
            let weights = _mm256_sub_epi8(codes, _mm256_set1_epi8(32));
            let scale = _mm256_and_si256(factors, _mm256_set1_epi32(0xffff));
            let scale = _mm512_broadcast_i64x4(scale);
            signed_group(&mut dots, &slab.groups[g], weights, scale);
        });
        acc = _mm512_fmadd_ps(scaled(d, dots), slab.scales, acc);
    }
    finish(acc)
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni")]
pub(super) fn q2_k(row: &[u8], slabs: &[WithSums]) -> [f32; 16] {
    let mut acc = _mm512_setzero_ps();
    for (bytes, slab) in row.as_chunks::<84>().0.iter().zip(slabs) {
        let w = LowKBlock::q2(bytes);
        let LowKExtra::Minima { d: dm, mins } = w.extra else {
            unreachable!()
        };
        let mut offsets = _mm512_setzero_si512();
        for (&sums, &[a, b]) in slab.sums.iter().zip(mins.as_chunks::<2>().0) {
            let m = _mm512_set1_epi32(i32::from_le_bytes([a, 0, b, 0]));
            offsets = _mm512_dpwssd_epi32(offsets, sums, m);
        }
        let mut dots = [_mm512_setzero_si512(); 8];
        for_low_groups(&w, |g, codes, factors| {
            // Scale both bytes with one word multiply: 3*15 cannot carry.
            let codes = _mm512_broadcast_i64x4(_mm256_mullo_epi16(codes, factors));
            for (dot, &x) in dots.iter_mut().zip(&slab.readers.groups[g]) {
                *dot = _mm512_dpbusd_epi32(*dot, codes, x);
            }
        });
        let block = _mm512_fnmadd_ps(
            _mm512_set1_ps(half(dm)),
            _mm512_cvtepi32_ps(offsets),
            scaled(half(w.d), dots),
        );
        acc = _mm512_fmadd_ps(block, slab.readers.scales, acc);
    }
    finish(acc)
}
