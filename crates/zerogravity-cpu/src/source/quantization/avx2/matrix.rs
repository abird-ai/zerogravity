//! Tiled GGML blocks: one VNNI lane per input. A decoded block feeds one or
//! two bands, each activation feeds four outputs. Only the 256-code integer
//! reduction changes shape; block rounding and the outer FMA stay ordered.
use super::*;

// A signed word per 16 codes, in the input order used by VPDPWSSD.
fn pair([a, b]: [i16; 2]) -> i32 {
    i32::from(a as u16) | (i32::from(b) << 16)
}

struct Slab {
    words: [[__m512i; 8]; 8],
    sums: [__m512i; 8],
    scales: __m512,
}

const _: () = assert!(size_of::<Slab>() <= 2 * size_of::<Q6Slab8>());

#[target_feature(enable = "avx2,avx512f")]
fn stripe(bands: Bands<'_>, ternary: bool) -> Slab {
    let words = std::array::from_fn(|g| {
        let [lo, hi] =
            bands.map(|band| transpose8(band.map(|a| load_input(&a.qs.as_chunks::<32>().0[g]))));
        std::array::from_fn(|k| join(lo[k], hi[k]))
    });
    let sums = if ternary {
        let mut sums = [_mm512_setzero_si512(); 8];
        sums[0] = paired_low::iq1_correction(bands);
        sums
    } else {
        band_sums(bands)
    };
    Slab {
        words,
        sums,
        scales: band_scales(bands),
    }
}

// One block in registers / per-worker stack storage. Signed grids move
// their zero point to 128; the matching activation sums undo it exactly.
#[derive(Clone, Copy, Default)]
#[repr(align(64))]
struct Block {
    words: [[i32; 8]; 8],
    scales: [i32; 8],
    // Packed minimum multipliers (affine), or negative zero-point
    // times each signed scale. No product is narrowed to a word.
    correction: [i32; 8],
    d: f32,
    dm: f32,
}

#[inline]
fn words(codes: __m256i) -> [i32; 8] {
    // SAFETY: bitcast all 32 code bytes, in little-endian lane order.
    unsafe { std::mem::transmute(codes) }
}

#[inline]
#[target_feature(enable = "avx512f")]
fn group_lanes() -> __m512i {
    _mm512_set_epi64(
        0x7000700070007,
        0x6000600060006,
        0x5000500050005,
        0x4000400040004,
        0x3000300030003,
        0x2000200020002,
        0x1000100010001,
        0,
    )
}

// All 32 codebook indices, factors and signed corrections in source order.
// Both ternary codecs use the same eight-byte entries. Only the placement
// of the index high bits, shift flag and odd scale differs.
#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,f16c")]
fn ternary(low: &[u8; 32], controls: &[u8; 16], scales: Option<&[u8; 8]>, d: u16) -> Block {
    let table = iq::codebook(Iq1S).unwrap().first_chunk::<16384>().unwrap();
    // SAFETY: eight complete control words and 32 consecutive low bytes.
    let meta = unsafe { _mm_loadu_si128(controls.as_ptr().cast()) };
    let group = group_lanes();
    let spread = _mm512_permutexvar_epi16(group, _mm512_castsi128_si512(meta));
    let shifts = if scales.is_some() {
        0x000c000800040000
    } else {
        0x0009000600030000
    };
    let hi = _mm512_srlv_epi16(spread, _mm512_set1_epi64(shifts));
    let indices = _mm512_or_si512(
        _mm512_cvtepu8_epi16(load(low)),
        _mm512_and_si512(_mm512_slli_epi16::<8>(hi), _mm512_set1_epi16(0x700)),
    );
    let (bits, negative) = if let Some(scales) = scales {
        // SAFETY: four scale words, one per 64 weights. Each word
        // contains four three-bit factors, each covering 16 weights.
        let s = unsafe { _mm_loadl_epi64(scales.as_ptr().cast()) };
        let s = _mm512_permutexvar_epi16(_mm512_srli_epi16::<1>(group), _mm512_castsi128_si512(s));
        let shifts = _mm512_broadcast_i32x4(_mm_set_epi32(0x90009, 0x60006, 0x30003, 0));
        (
            _mm512_srlv_epi16(s, shifts),
            _mm512_test_epi16_mask(hi, _mm512_set1_epi16(8)),
        )
    } else {
        (
            _mm512_srli_epi16::<12>(spread),
            _mm512_movepi16_mask(spread),
        )
    };
    let scale = _mm512_or_si512(
        _mm512_and_si512(_mm512_slli_epi16::<1>(bits), _mm512_set1_epi16(14)),
        _mm512_set1_epi16(1),
    );
    let shift = _mm512_mask_sub_epi16(scale, negative, _mm512_setzero_si512(), scale);
    let step = _mm512_slli_epi16::<2>(scale);
    let bias = _mm512_set1_epi16(paired_low::IQ1_BIAS as i16);
    let base = _mm512_sub_epi16(_mm512_srli_epi16::<1>(_mm512_add_epi16(bias, shift)), step);
    let params = _mm512_or_si512(step, _mm512_slli_epi16::<8>(base));
    // SAFETY: four groups of eight u16 indices, each in 0..2048.
    let indices = unsafe { std::mem::transmute::<__m512i, [__m128i; 4]>(indices) };
    let mut groups = [[0; 8]; 8];
    for (i, dst) in groups.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let index = _mm256_cvtepu16_epi32(indices[i]);
        // SAFETY: each index selects eight bytes inside the table.
        let codes = unsafe { _mm512_i32gather_epi64::<8>(index, table.as_ptr().cast()) };
        let lanes = _mm512_add_epi16(group, _mm512_set1_epi16((8 * i) as i16));
        let p = _mm512_permutexvar_epi16(lanes, params);
        let step = _mm512_and_si512(p, _mm512_set1_epi16(255));
        let base = _mm512_mullo_epi16(_mm512_srli_epi16::<8>(p), _mm512_set1_epi16(257));
        // (code+1) * 4s fits a byte, so the low product cannot carry.
        let delta = _mm512_mullo_epi16(_mm512_add_epi8(codes, _mm512_set1_epi8(1)), step);
        // SAFETY: two complete groups of 32 unsigned codes.
        *dst =
            unsafe { std::mem::transmute::<__m512i, [[i32; 8]; 2]>(_mm512_add_epi8(delta, base)) };
    }
    Block {
        words: groups,
        scales: [1; 8],
        correction: [0; 8],
        d: half(d) * 0.125,
        dm: 0.,
    }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,f16c")]
fn iq2_xxs(w: &[u8; 66]) -> Block {
    let table = iq::codebook(Iq2Xxs).unwrap().first_chunk::<2048>().unwrap();
    // SAFETY: eight pairs of an index word and an XXS sign/scale word.
    let packed = unsafe { _mm512_loadu_si512(w[2..].as_ptr().cast()) };
    let pairs = _mm512_permutexvar_epi32(
        _mm512_set_epi32(15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0),
        packed,
    );
    let ids = _mm512_castsi512_si256(pairs);
    let meta = _mm512_extracti64x4_epi64::<1>(pairs);
    // SAFETY: four adjacent pairs of groups, each with eight grid entries.
    let indices = unsafe { std::mem::transmute::<__m256i, [u64; 4]>(ids) };
    let codes = indices.map(|idx| {
        let index = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(idx as i64));
        // SAFETY: each u8 selects an eight-byte entry in the 256-entry grid.
        unsafe { _mm512_i32gather_epi64::<8>(index, table.as_ptr().cast()) }
    });
    xxs(codes, meta, half(iq::Iq2Xxs::scale(w)) * iq::Iq2Xxs::FACTOR)
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,f16c")]
fn iq3_xxs(w: &[u8; 98]) -> Block {
    let table = iq::codebook(Iq3Xxs).unwrap().first_chunk::<1024>().unwrap();
    // Eight XXS control words follow the 64 indices.
    let meta = load(w.last_chunk().unwrap());
    let codes = w[2..66]
        .as_chunks::<16>()
        .0
        .first_chunk::<4>()
        .unwrap()
        .each_ref()
        .map(|ids| {
            // SAFETY: 16 consecutive u8 indices into the 256-entry grid.
            unsafe {
                let index = _mm512_cvtepu8_epi32(_mm_loadu_si128(ids.as_ptr().cast()));
                _mm512_i32gather_epi32::<4>(index, table.as_ptr().cast())
            }
        });
    xxs(codes, meta, half(iq::Iq3Xxs::scale(w)) * iq::Iq3Xxs::FACTOR)
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw")]
fn xxs(codes: [__m512i; 4], meta: __m256i, d: f32) -> Block {
    let odd = _mm256_or_si256(
        _mm256_and_si256(_mm256_srli_epi32::<27>(meta), _mm256_set1_epi32(30)),
        _mm256_set1_epi32(1),
    );
    // Same parity fold as the codec, on all 32 sign bytes at once.
    let masks = _mm256_or_si256(
        _mm256_or_si256(
            _mm256_and_si256(meta, _mm256_set1_epi32(0x7f)),
            _mm256_and_si256(_mm256_slli_epi32::<1>(meta), _mm256_set1_epi32(0x7f00)),
        ),
        _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi32::<2>(meta), _mm256_set1_epi32(0x7f0000)),
            _mm256_and_si256(_mm256_slli_epi32::<3>(meta), _mm256_set1_epi32(0x7f000000)),
        ),
    );
    signed_grid(codes, even_signs(masks), words(odd), d)
}

#[inline]
#[target_feature(enable = "avx2")]
fn even_signs(masks: __m256i) -> __m256i {
    let p = _mm256_xor_si256(masks, _mm256_srli_epi32::<4>(masks));
    let p = _mm256_xor_si256(p, _mm256_srli_epi32::<2>(p));
    let p = _mm256_xor_si256(p, _mm256_srli_epi32::<1>(p));
    _mm256_or_si256(
        masks,
        _mm256_slli_epi32::<7>(_mm256_and_si256(p, _mm256_set1_epi8(1))),
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn signed_words(codes: [__m512i; 4], signs: __m256i) -> [[i32; 8]; 8] {
    // SAFETY: one mask per 64-byte vector of magnitudes.
    let masks = unsafe { std::mem::transmute::<__m256i, [u64; 4]>(signs) };
    let mut groups = [[0; 8]; 8];
    for (i, pair) in groups.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let codes = codes[i];
        let signed = _mm512_mask_sub_epi8(codes, masks[i], _mm512_setzero_si512(), codes);
        // SAFETY: two 32-code groups, biased into the unsigned operand.
        *pair = unsafe {
            std::mem::transmute::<__m512i, [[i32; 8]; 2]>(_mm512_xor_si512(
                signed,
                _mm512_set1_epi8(-128),
            ))
        };
    }
    groups
}

fn centered(scales: [i32; 8]) -> [i32; 8] {
    scales.map(|s| pair([-128 * s as i16; 2]))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn signed_grid(codes: [__m512i; 4], signs: __m256i, scales: [i32; 8], d: f32) -> Block {
    Block {
        words: signed_words(codes, signs),
        scales,
        correction: centered(scales),
        d,
        dm: 0.,
    }
}

fn split(words: [[i32; 8]; 8], scales: [[i16; 2]; 8], zero: i16, d: f32) -> Block {
    Block {
        words,
        scales: scales.map(pair),
        correction: scales.map(|s| pair(s.map(|v| -zero * v))),
        d,
        dm: 0.,
    }
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw")]
fn iq2<const ENTRIES: usize>(
    table: &[i8; ENTRIES],
    indices: __m512i,
    signs: __m256i,
    factors: &[u8; 8],
    d: f32,
) -> Block {
    // SAFETY: 32 u16 indices, in four contiguous groups of eight.
    let indices = unsafe { std::mem::transmute::<__m512i, [__m128i; 4]>(indices) };
    let codes = indices.map(|idx| {
        const {
            assert!(matches!(ENTRIES, 4096 | 8192));
        }
        let idx = _mm_and_si128(idx, _mm_set1_epi16((ENTRIES / 8 - 1) as i16));
        // SAFETY: masked to a complete eight-byte entry in this codebook.
        unsafe { _mm512_i32gather_epi64::<8>(_mm256_cvtepu16_epi32(idx), table.as_ptr().cast()) }
    });
    let scales = factors.map(|v| [v & 15, v >> 4].map(|s| 2 * i16::from(s) + 1));
    split(signed_words(codes, signs), scales, 128, d)
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,f16c")]
fn iq2_xs(w: &[u8; 74]) -> Block {
    let table = iq::codebook(Iq2Xs).unwrap().first_chunk::<4096>().unwrap();
    // SAFETY: 32 packed index/sign words between the scale and factors.
    let indices = unsafe { _mm512_loadu_si512(w[2..].as_ptr().cast()) };
    let signs = even_signs(_mm512_cvtepi16_epi8(_mm512_srli_epi16::<9>(indices)));
    iq2(
        table,
        indices,
        signs,
        w.last_chunk().unwrap(),
        half(iq::Iq2Xs::scale(w)) * iq::Iq2Xs::FACTOR,
    )
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,f16c")]
fn iq2_s(w: &[u8; 82]) -> Block {
    let table = iq::codebook(Iq2S).unwrap().first_chunk::<8192>().unwrap();
    let low = _mm512_cvtepu8_epi16(load(w[2..34].first_chunk().unwrap()));
    // SAFETY: one high byte for each group of four indices.
    let high = unsafe { _mm_loadl_epi64(w[66..74].as_ptr().cast()) };
    let high = _mm512_permutexvar_epi16(
        group_lanes(),
        _mm512_castsi128_si512(_mm_cvtepu8_epi16(high)),
    );
    let high = _mm512_srlv_epi16(high, _mm512_set1_epi64(0x0006000400020000));
    let indices = _mm512_or_si512(low, _mm512_slli_epi16::<8>(high));
    iq2(
        table,
        indices,
        load(w[34..66].first_chunk().unwrap()),
        w.last_chunk().unwrap(),
        half(iq::Iq2S::scale(w)) * iq::Iq2S::FACTOR,
    )
}

#[inline]
#[target_feature(enable = "avx2,avx512f,avx512bw,f16c")]
fn iq3_s(w: &[u8; 110]) -> Block {
    let table = iq::codebook(Iq3S).unwrap().first_chunk::<2048>().unwrap();
    let codes = std::array::from_fn(|i| {
        let bits = u16::from_le_bytes([w[66 + 2 * i], w[67 + 2 * i]]);
        // SAFETY: each of four 16-byte groups expands to indices in 0..512.
        unsafe {
            let lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(w[2 + 16 * i..].as_ptr().cast()));
            let index = _mm512_mask_add_epi32(lo, bits, lo, _mm512_set1_epi32(256));
            _mm512_i32gather_epi32::<4>(index, table.as_ptr().cast())
        }
    });
    let scales = std::array::from_fn(|g| 2 * i32::from((w[106 + g / 2] >> (4 * (g % 2))) & 15) + 1);
    signed_grid(
        codes,
        load(w[74..106].first_chunk().unwrap()),
        scales,
        half(iq::Iq3S::scale(w)),
    )
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn q6(w: &[u8; 210]) -> Block {
    let mut groups = [[0; 8]; 8];
    let (d, sub) = for_q6_groups(w, |g, codes, _| groups[g] = words(codes));
    // SAFETY: 16 signed subscales, two per group.
    let scales = unsafe { std::mem::transmute::<__m256i, [[i16; 2]; 8]>(sub) };
    split(groups, scales, 32, d)
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn low(w: LowKBlock<'_>) -> Block {
    let mut groups = [[0; 8]; 8];
    let mut high = match w.extra {
        LowKExtra::High(bits) => Some(load(bits)),
        _ => None,
    };
    for_low_groups(&w, |g, mut codes, _| {
        if let Some(h) = &mut high {
            let bit = _mm256_and_si256(*h, _mm256_set1_epi8(1));
            codes = _mm256_or_si256(codes, _mm256_slli_epi16::<2>(bit));
            *h = _mm256_srli_epi16::<1>(*h);
        }
        groups[g] = words(codes);
    });
    let pairs =
        |s: [i8; 16]| std::array::from_fn(|i| [i16::from(s[2 * i]), i16::from(s[2 * i + 1])]);
    let mut block = split(groups, pairs(w.scales), 4, half(w.d));
    if let LowKExtra::Minima { d, mins } = w.extra {
        block.dm = half(d);
        block.correction = pairs(mins.map(|s| s as i8)).map(pair);
    }
    block
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn iq4(w: &[u8; 136]) -> Block {
    let s = _mm256_castsi256_si128(iq4_scales(w));
    // SAFETY: eight signed group factors in source order.
    let scales = unsafe { std::mem::transmute::<__m128i, [i16; 8]>(s) }.map(i32::from);
    let words = w[8..]
        .as_chunks::<16>()
        .0
        .first_chunk::<8>()
        .unwrap()
        .each_ref()
        .map(|qs| {
            let codes = lookup_codes::<false>(qs, &low_bit::IQ4_LEVELS);
            words(_mm256_xor_si256(codes, _mm256_set1_epi8(-128)))
        });
    Block {
        words,
        scales,
        d: half(u16::from_le_bytes([w[0], w[1]])),
        correction: centered(scales),
        dm: 0.,
    }
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
fn affine(w: AffineKBlock<'_>) -> Block {
    let mut groups = [[0; 8]; 8];
    for_affine_groups(&w, |g, codes, _| groups[g] = words(codes));
    let [a, b, c, d] = w.bases;
    Block {
        words: groups,
        scales: w.scales.map(i32::from),
        correction: w.mins.map(|m| pair([i16::from(m); 2])),
        d: half(u16::from_le_bytes([a, b])),
        dm: half(u16::from_le_bytes([c, d])),
    }
}

// Keep the eight dot chains of a full tile independent. A broadcast is
// shared by both input bands, an activation load by every output row.
#[inline]
#[target_feature(enable = "avx512f,avx512vnni")]
fn accumulate<const B: usize, const R: usize>(
    dst: &mut [[__m512i; B]; R],
    xs: [&Slab; B],
    weights: &[Block; R],
    g: usize,
    range: std::ops::Range<usize>,
) {
    for k in range {
        let x = xs.map(|s| s.words[g][k]);
        for (row, w) in dst.iter_mut().zip(weights) {
            let codes = _mm512_set1_epi32(w.words[g][k]);
            for (sum, v) in row.iter_mut().zip(x) {
                *sum = _mm512_dpbusd_epi32(*sum, codes, v);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni,avx512bw")]
fn project<
    const B: usize,
    const R: usize,
    const W: usize,
    const N: usize,
    const GROUP: usize,
    const AFFINE: bool,
>(
    slabs: &[Vec<Slab>; B],
    rows: &[u8],
    mut emit: impl FnMut(&[[__m512; B]; W]),
    decode: impl Fn(&[u8; N]) -> Block,
) {
    const { assert!(W > 0 && W.is_multiple_of(R)) };
    let blocks = slabs[0].len();
    let rows = rows.as_chunks::<N>().0;
    debug_assert!(rows.len().is_multiple_of(W * blocks));
    let mut weights = [Block::default(); R];
    for rows in rows.chunks_exact(W * blocks) {
        let mut output = [[_mm512_setzero_ps(); B]; W];
        for i in 0..blocks {
            let xs = slabs.each_ref().map(|v| &v[i]);
            // W == R keeps one register tile across K. Larger windows reuse
            // the activation slab across multiple tiles before advancing K.
            for (panel, result) in output.as_chunks_mut::<R>().0.iter_mut().enumerate() {
                for (r, weight) in weights.iter_mut().enumerate() {
                    *weight = decode(&rows[(panel * R + r) * blocks + i]);
                }
                let zero = [[_mm512_setzero_si512(); B]; R];
                let mut dots = zero;
                let mut secondary = zero;
                // Short tiles lack independent chains. Split only the bounded
                // integer sum; never split the outer floating-point recurrence.
                let split = GROUP == 256 && B * R < 8;
                for g in 0..8 {
                    if GROUP == 256 {
                        if split {
                            accumulate(&mut dots, xs, &weights, g, 0..4);
                            accumulate(&mut secondary, xs, &weights, g, 4..8);
                        } else {
                            accumulate(&mut dots, xs, &weights, g, 0..8);
                        }
                        continue;
                    }
                    for side in 0..32 / GROUP {
                        let mut group = zero;
                        let start = side * (GROUP / 4);
                        accumulate(&mut group, xs, &weights, g, start..start + GROUP / 4);
                        for r in 0..R {
                            let scale = weights[r].scales[g];
                            let factor = if GROUP == 16 {
                                i32::from((scale >> (16 * side)) as i16)
                            } else {
                                scale
                            };
                            let factor = _mm512_set1_epi32(factor);
                            for b in 0..B {
                                dots[r][b] = _mm512_add_epi32(
                                    dots[r][b],
                                    _mm512_mullo_epi32(group[r][b], factor),
                                );
                            }
                        }
                    }
                }
                // Keep correction accumulators out of the byte-dot register set.
                // Signed word pairs are exact even for -128 codes and scales.
                if GROUP != 256 {
                    let dst = if AFFINE { &mut secondary } else { &mut dots };
                    for g in 0..8 {
                        for (row, w) in dst.iter_mut().zip(&weights) {
                            let factor = _mm512_set1_epi32(w.correction[g]);
                            for (acc, x) in row.iter_mut().zip(xs) {
                                *acc = _mm512_dpwssd_epi32(*acc, x.sums[g], factor);
                            }
                        }
                    }
                }
                for r in 0..R {
                    let d = _mm512_set1_ps(weights[r].d);
                    for (b, x) in xs.iter().enumerate() {
                        let mut dot = dots[r][b];
                        if GROUP == 256 {
                            if split {
                                dot = _mm512_add_epi32(dot, secondary[r][b]);
                            }
                            dot = paired_low::iq1_dot(dot, x.sums[0]);
                        }
                        let mut block = _mm512_mul_ps(d, _mm512_cvtepi32_ps(dot));
                        if AFFINE {
                            block = _mm512_fnmadd_ps(
                                _mm512_set1_ps(weights[r].dm),
                                _mm512_cvtepi32_ps(secondary[r][b]),
                                block,
                            );
                        }
                        result[r][b] = _mm512_fmadd_ps(block, x.scales, result[r][b]);
                    }
                }
            }
        }
        emit(&output);
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni,avx512bw")]
fn run<const B: usize, const R: usize, const W: usize>(
    kind: StoredTensorEncoding,
    slabs: &[Vec<Slab>; B],
    columns: &mut [&mut [f32]],
    rows: &[u8],
    start: usize,
) {
    // Select the decoder once per weight stripe, not per register tile.
    let mut pos = start;
    let emit = |out: &[[__m512; B]; W]| {
        for (band, cols) in columns.chunks_exact_mut(16).enumerate() {
            // SAFETY: each vector holds 16 contiguous results in input order.
            let rows = out
                .each_ref()
                .map(|row| unsafe { std::mem::transmute::<__m512, [f32; 16]>(row[band]) });
            for (j, col) in cols.iter_mut().enumerate() {
                col[pos..pos + W].copy_from_slice(&rows.map(|row| row[j]));
            }
        }
        pos += W;
    };
    match kind {
        Quantized(Iq1S) => project::<_, R, W, 50, 256, false>(slabs, rows, emit, |w| {
            let (low, meta) = iq::Iq1S::parts(w);
            ternary(low, meta, None, iq::Iq1S::scale(w))
        }),
        Quantized(Iq1M) => project::<_, R, W, 56, 256, false>(slabs, rows, emit, |w| {
            let (low, meta, scales) = iq::Iq1M::parts(w);
            ternary(low, meta, Some(scales), iq::Iq1M::scale(w))
        }),
        Quantized(Iq2Xxs) => project::<_, R, W, 66, 32, false>(slabs, rows, emit, |w| iq2_xxs(w)),
        Quantized(Iq2Xs) => project::<_, R, W, 74, 16, false>(slabs, rows, emit, |w| iq2_xs(w)),
        Quantized(Iq2S) => project::<_, R, W, 82, 16, false>(slabs, rows, emit, |w| iq2_s(w)),
        Quantized(Iq3S) => project::<_, R, W, 110, 32, false>(slabs, rows, emit, |w| iq3_s(w)),
        Quantized(Q6K) => project::<_, R, W, 210, 16, false>(slabs, rows, emit, |w| q6(w)),
        Quantized(Q2K) => {
            project::<_, R, W, 84, 16, true>(slabs, rows, emit, |w| low(LowKBlock::q2(w)))
        }
        Quantized(Q3K) => {
            project::<_, R, W, 110, 16, false>(slabs, rows, emit, |w| low(LowKBlock::q3(w)))
        }
        Quantized(Iq3Xxs) => project::<_, R, W, 98, 32, false>(slabs, rows, emit, |w| iq3_xxs(w)),
        Quantized(Iq4Xs) => project::<_, R, W, 136, 32, false>(slabs, rows, emit, |w| iq4(w)),
        Quantized(Q4K) => {
            project::<_, R, W, 144, 32, true>(slabs, rows, emit, |w| affine(AffineKBlock::q4(w)))
        }
        Quantized(Q5K) => {
            project::<_, R, W, 176, 32, true>(slabs, rows, emit, |w| affine(AffineKBlock::q5(w)))
        }
        _ => unreachable!("selected matrix panel"),
    }
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni,avx512bw")]
fn stripe_rows<const B: usize>(
    kind: StoredTensorEncoding,
    slabs: &[Vec<Slab>; B],
    columns: &mut [&mut [f32]],
    rows: &[u8],
    row_bytes: usize,
    start: usize,
) {
    let full = (rows.len() / row_bytes) & !3;
    let (body, tail) = rows.split_at(full * row_bytes);
    run::<B, 4, 4>(kind, slabs, columns, body, start);
    if !tail.is_empty() {
        run::<B, 1, 1>(kind, slabs, columns, tail, start + full);
    }
}

pub(in crate::source) type PanelSlot = std::sync::OnceLock<Option<MatrixPanel>>;

// Immutable suffix and reader boundaries fix the input identity. The
// only format-dependent part of the transpose is the IQ1 block sum.
#[derive(Default)]
pub(in crate::source) struct PanelCache {
    key: Option<(usize, usize, bool)>,
    slots: Vec<PanelSlot>,
}

impl PanelCache {
    pub(in crate::source) fn select(
        &mut self,
        inputs: usize,
        selection: Option<(StoredTensorEncoding, GgmlBatch, usize)>,
    ) -> &[PanelSlot] {
        let key = selection.and_then(|(kind, batch, rows)| {
            let width = rows.min(inputs);
            layout(kind, batch, width).map(|ternary| (inputs, width, ternary))
        });
        if self.key != key {
            self.slots.clear();
            self.key = key;
            if let Some((_, width, _)) = key {
                self.slots
                    .resize_with(inputs.div_ceil(width), PanelSlot::new);
            }
        }
        &self.slots
    }
}

fn layout(kind: StoredTensorEncoding, batch: GgmlBatch, width: usize) -> Option<bool> {
    (batch.uses_block_dot(kind)
        && (16..=32).contains(&width)
        && vnni()
        && is_x86_feature_detected!("avx512bw"))
    .then_some(matches!(kind, Quantized(Iq1M | Iq1S)))
}

pub(in crate::source) struct MatrixPanel {
    slabs: [Vec<Slab>; 2],
}

impl MatrixPanel {
    pub(in crate::source) fn inputs(&self) -> usize {
        if self.slabs[1].is_empty() { 16 } else { 32 }
    }

    pub(in crate::source) fn project(
        &self,
        kind: StoredTensorEncoding,
        cols: &mut [&mut [f32]],
        rows: &[u8],
        row_bytes: usize,
        start: usize,
    ) {
        debug_assert_eq!(cols.len(), self.inputs());
        // SAFETY: layout selected VNNI, BW, AVX2, FMA and F16C together.
        unsafe {
            if self.slabs[1].is_empty() {
                stripe_rows(
                    kind,
                    std::array::from_ref(&self.slabs[0]),
                    cols,
                    rows,
                    row_bytes,
                    start,
                )
            } else {
                stripe_rows(kind, &self.slabs, cols, rows, row_bytes, start)
            }
        }
    }
}

pub(in crate::source) fn matrix_panel(
    kind: StoredTensorEncoding,
    packs: &[QuantizedActivation],
    batch: GgmlBatch,
) -> Option<MatrixPanel> {
    let ternary = layout(kind, batch, packs.len())?;
    let prepare = |p| {
        Some(
            paired_k_blocks(p)?
                .map(|bands| {
                    // SAFETY: VNNI selector includes AVX2 and AVX-512F.
                    unsafe { stripe(bands, ternary) }
                })
                .collect::<Vec<_>>(),
        )
    };
    let mut bands = packs.as_chunks::<16>().0.iter();
    let first = prepare(bands.next()?)?;
    let second = if let Some(p) = bands.next() {
        prepare(p)?
    } else {
        Vec::new()
    };
    Some(MatrixPanel {
        slabs: [first, second],
    })
}
