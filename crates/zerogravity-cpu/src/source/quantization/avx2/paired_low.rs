//! Direct tiled Q8_K readers. Two 32-code inputs per VNNI operation.
use super::*;

// 4,160 bytes per block, plus up to eight sums: at most two Q6Slab8s.
pub(super) struct Readers {
    groups: [[__m512i; 8]; 8],
    scales: __m512,
}

pub(super) struct WithSums<const N: usize = 8> {
    readers: Readers,
    sums: [__m512i; N],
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
    Readers {
        groups,
        scales: band_scales(bands),
    }
}

#[target_feature(enable = "avx2,avx512f")]
pub(super) fn prepare_signed(packs: &[QuantizedActivation; 16]) -> Option<Vec<Readers>> {
    Some(
        paired_k_blocks(packs)?
            .map(|bands| readers(bands, true))
            .collect(),
    )
}

// (8*ternary + shift) * odd scale is odd and in [-135, 135].
// Map to [0, 135] and undo the translation once per 256-code block.
pub(super) const IQ1_BIAS: i32 = 9 * 15;

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn iq1_correction(bands: Bands<'_>) -> __m512i {
    let correction =
        bands.map(|band| band.map(|x| x.sums32.map(i32::from).iter().sum::<i32>() * IQ1_BIAS));
    // SAFETY: one complete vector in output order.
    unsafe { _mm512_loadu_si512(correction.as_flattened().as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx512f")]
pub(super) fn iq1_dot(sum: __m512i, correction: __m512i) -> __m512i {
    _mm512_sub_epi32(_mm512_add_epi32(sum, sum), correction)
}

#[target_feature(enable = "avx2,avx512f")]
pub(super) fn prepare_iq1(packs: &[QuantizedActivation; 16]) -> Option<Vec<WithSums<1>>> {
    Some(
        paired_k_blocks(packs)?
            .map(|bands| WithSums {
                readers: readers(bands, false),
                sums: [iq1_correction(bands)],
            })
            .collect(),
    )
}

#[target_feature(enable = "avx2,avx512f")]
pub(super) fn prepare_low(packs: &[QuantizedActivation; 16]) -> Option<Vec<WithSums>> {
    Some(
        paired_k_blocks(packs)?
            .map(|bands| WithSums {
                readers: readers(bands, false),
                sums: band_sums(bands),
            })
            .collect(),
    )
}

// Sum eight i32 lanes per reader before the first FP32 rounding.
// Merging the bands puts readers i, i+4, i+8, i+12 in successive quarters.
#[inline]
#[target_feature(enable = "avx512f")]
fn totals(dots: [__m512i; 8]) -> __m512i {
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
    _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b))
}

#[inline]
#[target_feature(enable = "avx512f")]
fn scaled(d: f32, dots: [__m512i; 8]) -> __m512 {
    _mm512_mul_ps(_mm512_set1_ps(d), _mm512_cvtepi32_ps(totals(dots)))
}

#[inline]
#[target_feature(enable = "avx512f")]
fn finish(acc: __m512) -> [f32; 16] {
    let mut out = [0.; 16];
    // SAFETY: one complete unaligned vector.
    unsafe { _mm512_storeu_ps(out.as_mut_ptr(), acc) };
    out
}

// (x + 128)*w - 128*w. Subtract the bias once per weight group.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512vnni")]
fn signed_products(pairs: &[__m512i; 8], weights: __m256i) -> [__m512i; 8] {
    let zero = _mm512_setzero_si512();
    let codes = _mm512_broadcast_i64x4(weights);
    let correction = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias(), codes));
    pairs.map(|x| _mm512_dpbusd_epi32(correction, x, codes))
}

// Four corrected products fit one signed word (4*128*62 at most).
// Scale high words are zero, ignoring the dot's sign extension.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512vnni")]
fn signed_group(dots: &mut [__m512i; 8], pairs: &[__m512i; 8], weights: __m256i, scale: __m512i) {
    for (dot, p) in dots.iter_mut().zip(signed_products(pairs, weights)) {
        *dot = _mm512_dpwssd_epi32(*dot, p, scale);
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni")]
pub(super) fn iq4_xs(row: &[u8], slabs: &[Readers]) -> [f32; 16] {
    let mut acc = _mm512_setzero_ps();
    for (w, slab) in row.as_chunks::<136>().0.iter().zip(slabs) {
        let scales = iq4_scales(w);
        let mut dots = [_mm512_setzero_si512(); 8];
        for (g, qs) in w[8..].as_chunks().0.iter().enumerate() {
            let weights = lookup_codes::<false>(qs, &low_bit::IQ4_LEVELS);
            let words = _mm512_broadcast_i64x4(scale_words(scales, g, g));
            let scale = _mm512_srai_epi32::<16>(words);
            // Full-range IQ4 codes can exceed i16 after four products.
            let products = signed_products(&slab.groups[g], weights);
            for (dot, p) in dots.iter_mut().zip(products) {
                *dot = _mm512_add_epi32(*dot, _mm512_mullo_epi32(p, scale));
            }
        }
        let d = half(u16::from_le_bytes([w[0], w[1]]));
        acc = _mm512_fmadd_ps(scaled(d, dots), slab.scales, acc);
    }
    finish(acc)
}

// Independent 16-reader bands can share the weight decode, never the
// activation pack, integer correction or floating-point reduction.
pub(super) enum Grids<const B: usize> {
    Iq1M([Vec<WithSums<1>>; B]),
    Iq1S([Vec<WithSums<1>>; B]),
    Iq2Xxs([Vec<Readers>; B]),
    Iq2Xs([Vec<Readers>; B]),
    Iq2S([Vec<Readers>; B]),
    Iq3Xxs([Vec<Readers>; B]),
    Iq3S([Vec<Readers>; B]),
}

impl<const B: usize> Grids<B> {
    #[target_feature(enable = "avx2,avx512f")]
    pub(super) fn prepare(
        kind: StoredTensorEncoding,
        packs: &[[QuantizedActivation; 16]; B],
    ) -> Option<Self> {
        fn prepare<T, const B: usize>(
            packs: &[[QuantizedActivation; 16]; B],
            f: impl Fn(&[QuantizedActivation; 16]) -> Option<T>,
        ) -> Option<[T; B]> {
            let mut out = [const { None }; B];
            for (dst, band) in out.iter_mut().zip(packs) {
                *dst = Some(f(band)?);
            }
            Some(out.map(Option::unwrap))
        }
        let signed = || prepare(packs, |p| prepare_signed(p));
        let ternary = || prepare(packs, |p| prepare_iq1(p));
        Some(match kind {
            Quantized(Iq1M) => Self::Iq1M(ternary()?),
            Quantized(Iq1S) => Self::Iq1S(ternary()?),
            Quantized(Iq2Xxs) => Self::Iq2Xxs(signed()?),
            Quantized(Iq2Xs) => Self::Iq2Xs(signed()?),
            Quantized(Iq2S) => Self::Iq2S(signed()?),
            Quantized(Iq3Xxs) => Self::Iq3Xxs(signed()?),
            Quantized(Iq3S) => Self::Iq3S(signed()?),
            _ => return None,
        })
    }

    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni")]
    pub(super) fn dot(&self, row: &[u8]) -> [[f32; 16]; B] {
        match self {
            Self::Iq1M(s) => iq1(iq::Iq1M, row, s),
            Self::Iq1S(s) => iq1(iq::Iq1S, row, s),
            Self::Iq2Xxs(s) => grid(iq::Iq2Xxs, row, s),
            Self::Iq2Xs(s) => grid(iq::Iq2Xs, row, s),
            Self::Iq2S(s) => grid(iq::Iq2S, row, s),
            Self::Iq3Xxs(s) => grid(iq::Iq3Xxs, row, s),
            Self::Iq3S(s) => grid(iq::Iq3S, row, s),
        }
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn ternary_codes<const N: usize, G: iq::Ternary<N>>(w: &[u8; N], g: usize) -> __m256i {
    let group = G::lookup(w, g, |table, indices| {
        // SAFETY: four words; masking bounds every unaligned 8-byte
        // read even if an external grid supplies invalid indices.
        unsafe {
            let i = _mm_loadu_si128(indices.as_ptr().cast());
            let i = _mm_and_si128(i, _mm_set1_epi32(2047));
            let codes = _mm256_i32gather_epi64::<8>(table.as_ptr().cast(), i);
            std::mem::transmute::<__m256i, [[i8; 8]; 4]>(codes)
        }
    });
    let [lo, hi] = group.scales.map(|s| _mm_set1_epi8(s as i8));
    let scale = _mm256_set_m128i(hi, lo);
    // (135 + shift*s)/2 + 4*s*ternary. Average two unsigned
    // bytes with an even sum; no rounding or saturation.
    let shift = _mm256_sign_epi8(scale, grid_shifts(group.shifts));
    let offset = _mm256_avg_epu8(
        _mm256_add_epi8(_mm256_set1_epi8(15), shift),
        _mm256_set1_epi8((IQ1_BIAS - 15) as i8),
    );
    // SAFETY: four signed eight-byte ternary entries.
    let codes = unsafe { _mm256_loadu_si256(group.codes.as_ptr().cast()) };
    let term = _mm256_sign_epi8(_mm256_slli_epi16::<2>(scale), codes);
    _mm256_add_epi8(term, offset)
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni")]
fn iq1<const N: usize, G: iq::Ternary<N>, const B: usize>(
    _: G,
    row: &[u8],
    slabs: &[Vec<WithSums<1>>; B],
) -> [[f32; 16]; B] {
    let mut acc = [_mm512_setzero_ps(); B];
    for (i, w) in row.as_chunks::<N>().0.iter().enumerate() {
        let blocks = slabs.each_ref().map(|s| &s[i]);
        let mut dots = [[_mm512_setzero_si512(); 8]; B];
        for g in 0..8 {
            let weights = _mm512_broadcast_i64x4(ternary_codes::<N, G>(w, g));
            for (band, block) in dots.iter_mut().zip(blocks) {
                for (dot, &x) in band.iter_mut().zip(&block.readers.groups[g]) {
                    *dot = _mm512_dpbusd_epi32(*dot, weights, x);
                }
            }
        }
        let d = _mm512_set1_ps(half(G::scale(w)) * 0.125);
        for ((acc, dots), slab) in acc.iter_mut().zip(dots).zip(blocks) {
            let sum = totals(dots);
            let corrected = iq1_dot(sum, slab.sums[0]);
            let block = _mm512_mul_ps(d, _mm512_cvtepi32_ps(corrected));
            *acc = _mm512_fmadd_ps(block, slab.readers.scales, *acc);
        }
    }
    acc.map(|x| finish(x))
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni")]
fn grid<const N: usize, G: Grid<N>, const B: usize>(
    _: G,
    row: &[u8],
    slabs: &[Vec<Readers>; B],
) -> [[f32; 16]; B] {
    let mut acc = [_mm512_setzero_ps(); B];
    for (i, w) in row.as_chunks::<N>().0.iter().enumerate() {
        let blocks = slabs.each_ref().map(|s| &s[i]);
        let mut dots = [[_mm512_setzero_si512(); 8]; B];
        for g in 0..8 {
            let (group, negative) = G::packed_group(w, g);
            let codes = grid_weights(&group, negative, false);
            // Two 16-code halves per reader, with independent positive scales.
            let [lo, hi] = group.scales.map(|s| _mm512_set1_epi32(i32::from(s)));
            let scale = _mm512_mask_blend_epi32(0xf0f0, lo, hi);
            for (band, block) in dots.iter_mut().zip(blocks) {
                signed_group(band, &block.groups[g], codes, scale);
            }
        }
        let d = half(G::scale(w)) * G::FACTOR;
        for ((acc, dots), slab) in acc.iter_mut().zip(dots).zip(blocks) {
            *acc = _mm512_fmadd_ps(scaled(d, dots), slab.scales, *acc);
        }
    }
    acc.map(|x| finish(x))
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
