//! Shared affine Q4_K/Q5_K block decode across two AVX2 bands.
use super::*;

fn prepare<'a, T>(
    kind: StoredTensorEncoding,
    packs: &'a [QuantizedActivation; 16],
    batch: GgmlBatch,
    layout: impl Fn(AffineSlab8<'a>) -> T,
) -> Option<Vec<[T; 2]>> {
    if batch != GgmlBatch::Tiled || !matches!(kind, Quantized(Q4K | Q5K)) || !available() {
        return None;
    }
    let mut columns: [&[Q8KBlock]; 16] = [&[]; 16];
    for (dst, pack) in columns.iter_mut().zip(packs) {
        let QuantizedActivation::Big(blocks) = pack else {
            return None;
        };
        *dst = blocks;
    }
    Some(
        (0..columns[0].len())
            .map(|b| {
                std::array::from_fn(|band| {
                    layout(AffineSlab8::new(std::array::from_fn(|j| {
                        &columns[8 * band + j][b]
                    })))
                })
            })
            .collect(),
    )
}

fn stripes(
    kind: StoredTensorEncoding,
    packs: &[QuantizedActivation; 16],
    batch: GgmlBatch,
) -> Option<Vec<[StripedSlab8<false, true>; 2]>> {
    prepare(kind, packs, batch, |slab| {
        // SAFETY: prepare checks AVX2 before constructing the slabs.
        unsafe { stripe::<false, true>(slab) }
    })
}

pub(in crate::source) fn sixteen_dot(
    kind: StoredTensorEncoding,
    packs: &[QuantizedActivation; 16],
    batch: GgmlBatch,
) -> Option<impl Fn(&[u8]) -> [f32; 16] + '_> {
    // Four tokens per vector leave two accumulators per band. Decode
    // the codes and scales only once for all sixteen columns.
    let slabs = stripes(kind, packs, batch)?;
    let vnni = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vnni");
    // SAFETY: prepare checked AVX2/FMA/F16C and the layout. Check VNNI once per tile.
    Some(move |row: &[u8]| unsafe {
        let values = match kind {
            Quantized(Q4K) if vnni => vnni_dot(
                row.as_chunks::<144>().0.iter().map(AffineKBlock::q4),
                &slabs,
            ),
            Quantized(Q5K) if vnni => vnni_dot(
                row.as_chunks::<176>().0.iter().map(AffineKBlock::q5),
                &slabs,
            ),
            _ => striped_row(kind, row, &slabs, [[0.; 8]; 2]),
        };
        *values.as_flattened().first_chunk().unwrap()
    })
}

#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vnni")]
fn vnni_dot<'a>(
    weights: impl Iterator<Item = AffineKBlock<'a>>,
    slabs: &[[StripedSlab8<false, true>; 2]],
) -> [[f32; 8]; 2] {
    let mut acc = [_mm256_setzero_ps(); 2];
    for (w, bands) in weights.zip(slabs) {
        let mut dots = [[_mm512_setzero_si512(); 2]; 2];
        for_affine_groups(&w, |group, codes, _| {
            // Pair adjacent XOR permutations. Only select the four defined qwords.
            let codes = _mm512_castsi256_si512(codes);
            let w01 = _mm512_permutexvar_epi64(_mm512_set_epi64(2, 3, 0, 1, 3, 2, 1, 0), codes);
            let w23 = _mm512_permutexvar_epi64(_mm512_set_epi64(0, 1, 2, 3, 1, 0, 3, 2), codes);
            // Eight products fit a signed word (8 * 31 * 128). Multiply its
            // sign extension by zero, not by a second copy of the scale.
            let scale = _mm512_set1_epi32(i32::from(w.scales[group]));
            for (sums, slab) in dots.iter_mut().zip(bands) {
                for (sum, x) in sums.iter_mut().zip(&slab.codes[group]) {
                    // SAFETY: four contiguous YMM vectors, two per unaligned load.
                    let lo = unsafe { _mm512_loadu_si512(x.as_ptr().cast()) };
                    let hi = unsafe { _mm512_loadu_si512(x.as_ptr().add(2).cast()) };
                    let p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w01, lo);
                    let p = _mm512_dpbusd_epi32(p, w23, hi);
                    *sum = _mm512_dpwssd_epi32(*sum, p, scale);
                }
            }
        });
        let dots = dots.map(|sums| {
            let [a, b] = sums.map(|s| {
                _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64::<1>(s))
            });
            _mm256_hadd_epi32(a, b)
        });
        acc = accumulate_stripes(&w, bands, dots, acc);
    }
    acc.map(|v| finish_k8(v))
}

// Optional K blocking for larger rows. Revisit the same activation
// panel across adjacent weight rows without regrouping the FP32 sum.
pub(in crate::source) fn striped_panel<const BLOCKS: usize>(
    kind: StoredTensorEncoding,
    packs: &[QuantizedActivation; 16],
    batch: GgmlBatch,
) -> Option<impl Fn(&[u8], &mut [[f32; 16]])> {
    const {
        assert!(BLOCKS > 0);
    }
    let slabs = stripes(kind, packs, batch)?;
    let bytes = kind.block().1 as usize;
    let row_bytes = bytes * slabs.len();
    if row_bytes == 0 {
        return None;
    }
    Some(move |weights: &[u8], out: &mut [[f32; 16]]| {
        assert_eq!(weights.len(), out.len() * row_bytes);
        out.fill([0.; 16]);
        for (i, panel) in slabs.chunks(BLOCKS).enumerate() {
            let start = i * BLOCKS * bytes;
            let end = start + panel.len() * bytes;
            for (dst, row) in out.iter_mut().zip(weights.chunks_exact(row_bytes)) {
                let acc = *dst.as_chunks::<8>().0.first_chunk().unwrap();
                // SAFETY: prepare checked AVX2/FMA/F16C and the activation layout.
                let values = unsafe { striped_row(kind, &row[start..end], panel, acc) };
                *dst = *values.as_flattened().first_chunk().unwrap();
            }
        }
    })
}

/// Same two bands without a striped activation copy.
pub(in crate::source::quantization) fn dot<'a>(
    kind: StoredTensorEncoding,
    packs: &'a [QuantizedActivation; 16],
    batch: GgmlBatch,
) -> Option<impl Fn(&[u8]) -> [f32; 16] + 'a> {
    let slabs = prepare(kind, packs, batch, std::convert::identity)?;
    // SAFETY: checked AVX2, FMA and F16C; each column has validated geometry.
    Some(move |row: &[u8]| unsafe {
        match kind {
            Quantized(Q4K) => affine16(
                row.as_chunks::<144>().0.iter().map(AffineKBlock::q4),
                &slabs,
            ),
            Quantized(Q5K) => affine16(
                row.as_chunks::<176>().0.iter().map(AffineKBlock::q5),
                &slabs,
            ),
            _ => unreachable!(),
        }
    })
}

#[target_feature(enable = "avx2,fma,f16c")]
fn affine16<'a>(
    weights: impl Iterator<Item = AffineKBlock<'a>>,
    slabs: &[[AffineSlab8<'_>; 2]],
) -> [f32; 16] {
    let mut out = [_mm256_setzero_ps(); 2];
    for (w, bands) in weights.zip(slabs) {
        let mut codes = [_mm256_setzero_si256(); 8];
        for_affine_groups(&w, |g, packed, _| codes[g] = packed);
        let bases = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(w.bases)));
        let d = _mm_cvtss_f32(bases);
        let dm = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(bases, bases));
        for (acc, band) in out.iter_mut().zip(bands) {
            let mut dot = [_mm256_setzero_si256(); 8];
            for (g, packed) in codes.iter().enumerate() {
                let scale = _mm256_set1_epi16(i16::from(w.scales[g]));
                dot = std::array::from_fn(|j| {
                    let x = &band.columns[j].qs.as_chunks::<32>().0[g];
                    _mm256_add_epi32(dot[j], products(*packed, x, scale))
                });
            }
            *acc = band.accumulate(d, dm, w.mins, &dot, *acc);
        }
    }
    let mut result = [0.; 16];
    for (dst, values) in result.as_chunks_mut::<8>().0.iter_mut().zip(out) {
        *dst = finish_k8(values);
    }
    result
}
