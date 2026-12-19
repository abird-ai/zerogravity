//! GGML-style slab-major affine Q4_K/Q5_K projection with exact FP32 block order.
use super::*;

const ROW_BAND: usize = 16;

pub(in crate::source) struct AffineSlabs<'a> {
    slabs: Vec<AffineSlab8<'a>>,
    bands: usize,
    kind: StoredTensorEncoding,
}

impl<'a> AffineSlabs<'a> {
    pub(in crate::source) fn prepare(
        kind: StoredTensorEncoding,
        packs: &'a [QuantizedActivation],
        batch: GgmlBatch,
    ) -> Option<Self> {
        if batch != GgmlBatch::Tiled
            || !matches!(kind, Quantized(Q4K | Q5K))
            || !matches!(packs.len(), 16 | 24 | 32)
            || !available()
        {
            return None;
        }
        let mut columns: [&[Q8KBlock]; 32] = [&[]; 32];
        for (dst, pack) in columns.iter_mut().zip(packs) {
            let QuantizedActivation::Big(blocks) = pack else {
                return None;
            };
            *dst = blocks;
        }
        let groups = columns[..packs.len()].as_chunks::<8>().0;
        let mut slabs = Vec::with_capacity(columns[0].len() * groups.len());
        for b in 0..columns[0].len() {
            slabs.extend(
                groups
                    .iter()
                    .map(|g| AffineSlab8::new(g.map(|col| &col[b]))),
            );
        }
        Some(Self {
            slabs,
            bands: groups.len(),
            kind,
        })
    }

    pub(in crate::source) fn project<const INTERLEAVE: bool>(
        &self,
        cols: &mut [&mut [f32]],
        weights: &[u8],
        row_bytes: usize,
    ) {
        // SAFETY: preparation checked AVX2/FMA/F16C. The caller checked row
        // and activation geometry; cols and weights cover the same rows.
        unsafe {
            match (self.kind, self.bands) {
                (Quantized(Q4K), 2) => self.project_rows::<144, 2, INTERLEAVE>(
                    cols,
                    weights,
                    row_bytes,
                    AffineKBlock::q4,
                ),
                (Quantized(Q4K), 3) => self.project_rows::<144, 3, INTERLEAVE>(
                    cols,
                    weights,
                    row_bytes,
                    AffineKBlock::q4,
                ),
                (Quantized(Q4K), 4) => self.project_rows::<144, 4, INTERLEAVE>(
                    cols,
                    weights,
                    row_bytes,
                    AffineKBlock::q4,
                ),
                (Quantized(Q5K), 2) => self.project_rows::<176, 2, INTERLEAVE>(
                    cols,
                    weights,
                    row_bytes,
                    AffineKBlock::q5,
                ),
                (Quantized(Q5K), 3) => self.project_rows::<176, 3, INTERLEAVE>(
                    cols,
                    weights,
                    row_bytes,
                    AffineKBlock::q5,
                ),
                (Quantized(Q5K), 4) => self.project_rows::<176, 4, INTERLEAVE>(
                    cols,
                    weights,
                    row_bytes,
                    AffineKBlock::q5,
                ),
                _ => unreachable!(),
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    fn project_rows<'w, const BYTES: usize, const N: usize, const INTERLEAVE: bool>(
        &self,
        cols: &mut [&mut [f32]],
        weights: &'w [u8],
        row_bytes: usize,
        unpack: impl Fn(&'w [u8; BYTES]) -> AffineKBlock<'w>,
    ) {
        let slabs = self.slabs.as_chunks::<N>().0;
        let cols = cols[..8 * N].as_chunks_mut::<8>().0;
        for (i, rows) in weights.chunks(ROW_BAND * row_bytes).enumerate() {
            let mut sums = [[_mm256_setzero_ps(); N]; ROW_BAND];
            let count = rows.len() / row_bytes;
            // Revisit a small panel of output rows while this activation K
            // slab is hot. Each cell still consumes K blocks in source order.
            for (b, bands) in slabs.iter().enumerate() {
                if INTERLEAVE {
                    let input = bands.each_ref().map(|band| interleave(band));
                    for (sums, row) in sums.iter_mut().zip(rows.chunks_exact(row_bytes)) {
                        contract_interleaved::<BYTES, N>(
                            &unpack(&row.as_chunks::<BYTES>().0[b]),
                            bands,
                            &input,
                            sums,
                        );
                    }
                } else {
                    for (sums, row) in sums.iter_mut().zip(rows.chunks_exact(row_bytes)) {
                        contract(&unpack(&row.as_chunks::<BYTES>().0[b]), bands, sums);
                    }
                }
            }
            for (r, sums) in sums.into_iter().take(count).enumerate() {
                for (col, sum) in cols.iter_mut().zip(sums) {
                    for (y, v) in col.iter_mut().zip(finish_k8::<8>(sum)) {
                        y[i * ROW_BAND + r] = v;
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn contract<const N: usize>(
    w: &AffineKBlock<'_>,
    bands: &[AffineSlab8<'_>; N],
    out: &mut [__m256; N],
) {
    let mut codes = [_mm256_setzero_si256(); 8];
    for_affine_groups(w, |g, packed, _| codes[g] = packed);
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

// Transpose eight 32-byte rows in four-byte units. Each YMM lane now
// carries one token; the packed codes live only for this worker's K slab.
#[target_feature(enable = "avx2")]
#[inline]
fn interleave(band: &AffineSlab8<'_>) -> [[__m256i; 8]; 8] {
    std::array::from_fn(|g| {
        let x = band.columns.map(|x| {
            // SAFETY: 32 bytes remain in this fixed-size activation group.
            unsafe { _mm256_loadu_si256(x.qs.as_chunks::<32>().0[g].as_ptr().cast()) }
        });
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
    })
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
fn contract_interleaved<const BYTES: usize, const N: usize>(
    w: &AffineKBlock<'_>,
    bands: &[AffineSlab8<'_>; N],
    input: &[[[__m256i; 8]; 8]; N],
    out: &mut [__m256; N],
) {
    let mut dots = [_mm256_setzero_si256(); N];
    for_affine_groups(w, |g, packed, scale| {
        // SAFETY: eight 32-bit groups in the vector, x86 byte order.
        let weights: [i32; 8] = unsafe { std::mem::transmute(packed) };
        let weights = weights.map(|v| _mm256_set1_epi32(v));
        for (dot, x) in dots.iter_mut().zip(input) {
            let low = sum_pairs(&weights[..4], &x[g][..4]);
            let high = sum_pairs(&weights[4..], &x[g][4..]);
            // Each i16 lane sums at most 16 products for Q4_K, 8 for Q5_K.
            // 16*15*128 and 8*31*128 both fit before widening with the scale.
            let group = if BYTES == 144 {
                _mm256_madd_epi16(_mm256_add_epi16(low, high), scale)
            } else {
                _mm256_add_epi32(
                    _mm256_madd_epi16(low, scale),
                    _mm256_madd_epi16(high, scale),
                )
            };
            *dot = _mm256_add_epi32(*dot, group);
        }
    });
    let bases = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(w.bases)));
    let d = _mm256_set1_ps(_mm_cvtss_f32(bases));
    let dm = _mm_cvtss_f32(_mm_shuffle_ps::<0x55>(bases, bases));
    for ((acc, band), dot) in out.iter_mut().zip(bands).zip(dots) {
        let scaled = _mm256_mul_ps(d, _mm256_cvtepi32_ps(dot));
        *acc = band.meta.accumulate_columns(dm, w.mins, scaled, *acc);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn sum_pairs(weights: &[__m256i], input: &[__m256i]) -> __m256i {
    weights
        .iter()
        .zip(input)
        .fold(_mm256_setzero_si256(), |acc, (&w, &x)| {
            _mm256_add_epi16(acc, _mm256_maddubs_epi16(w, x))
        })
}
