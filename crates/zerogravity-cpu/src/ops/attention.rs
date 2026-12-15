//! GGML-order FP32 attention on immutable value slabs (provenance in source_f32).

use super::source_f32;
use crate::{Result, accelerator::AttentionValueRegion};

/// Multiply each query head's probabilities by its grouped value head.
/// Slabs and probabilities must be in the same order, dense or selected.
pub fn source_attention_value(region: AttentionValueRegion<'_>) -> Result<Vec<f32>> {
    region.validate()?;
    #[cfg(target_arch = "x86_64")]
    if region.head_width >= 16 && source_f32::avx2_available() {
        // SAFETY: checked AVX2, FMA and the thread's FP controls.
        return unsafe { values_avx2(region) };
    }
    values(region, scalar)
}

#[inline]
fn scalar(sum: &mut [f32; 1], value: &[f32; 1], probability: f32) {
    sum[0] = value[0].mul_add(probability, sum[0]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn values_avx2(region: AttentionValueRegion<'_>) -> Result<Vec<f32>> {
    use std::arch::x86_64::*;
    // Two contiguous vectors per slab. LLVM otherwise emits scalar FMAs.
    values::<16>(region, |sums, row, probability| {
        let weight = _mm256_set1_ps(probability);
        for i in [0, 8] {
            // SAFETY: both arrays contain 16 words and the loads/stores are unaligned.
            unsafe {
                let dst = sums.as_mut_ptr().add(i);
                let x = _mm256_loadu_ps(row.as_ptr().add(i));
                let y = _mm256_fmadd_ps(x, weight, _mm256_loadu_ps(dst));
                _mm256_storeu_ps(dst, y);
            }
        }
    })
}

#[inline(always)]
fn values<const C: usize>(
    r: AttentionValueRegion<'_>,
    update: impl Fn(&mut [f32; C], &[f32; C], f32),
) -> Result<Vec<f32>> {
    let mut output = vec![0.0; r.query_heads * r.head_width];
    let group = r.query_heads / r.kv_heads;
    let weights = r.probabilities.chunks_exact(r.values.len());
    for (h, (out, probabilities)) in output
        .chunks_exact_mut(r.head_width)
        .zip(weights)
        .enumerate()
    {
        let mut start = (h / group) * r.head_width;
        let (tiles, tail) = out.as_chunks_mut::<C>();
        for tile in tiles {
            *tile = value_tile(r, probabilities, start, &update);
            start += C;
        }
        for value in tail {
            *value = value_tile(r, probabilities, start, scalar)[0];
            start += 1;
        }
    }
    r.validate_completed(&output)?;
    Ok(output)
}

// Vectorize across contiguous channels, not across the token reduction.
#[inline(always)]
fn value_tile<const C: usize>(
    r: AttentionValueRegion<'_>,
    probabilities: &[f32],
    start: usize,
    update: impl Fn(&mut [f32; C], &[f32; C], f32),
) -> [f32; C] {
    let mut sums = [[0.0; C]; 32];
    for (p, (slab, &probability)) in r.values.iter().zip(probabilities).enumerate() {
        let row = slab[start..].first_chunk::<C>().expect("validated KV slab");
        update(&mut sums[p % 32], row, probability);
    }
    // Canonical +0 × +0 changes a -0 accumulator. Padding is not stored KV.
    for p in r.values.len()..r.padded_tokens {
        update(&mut sums[p % 32], &[0.0; C], 0.0);
    }
    source_f32::reduce(&mut sums)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accelerator::SourceIdentity;
    use std::sync::Arc;

    #[test]
    fn grouped_values_match_scalar_across_channel_and_padding_tails() {
        // Two KV heads, two queries each. Include a scalar channel after 256.
        const WIDTH: usize = 257;
        let slabs: Vec<Arc<[f32]>> = (0..257)
            .map(|t| {
                let mut row: Vec<_> = (0..2 * WIDTH)
                    .map(|j| ((t * 37 + j * 13) % 199) as f32 / 97. - 1.)
                    .collect();
                row[0] = -f32::from_bits(1);
                row.into()
            })
            .collect();
        for (tokens, padded) in [(32, 32), (32, 256), (257, 288)] {
            let probabilities: Vec<_> = (0..4 * tokens)
                .map(|i| (1 + i % 11) as f32 / (tokens * 6) as f32)
                .collect();
            let r = AttentionValueRegion {
                source_identity: SourceIdentity::unbound(),
                operation: "grouped PV",
                probabilities: &probabilities,
                values: &slabs[..tokens],
                head_width: WIDTH,
                query_heads: 4,
                kv_heads: 2,
                padded_tokens: padded,
            };
            let actual = source_attention_value(r).unwrap();
            let expected = values(r, scalar).unwrap();
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            if tokens == 32 {
                assert_eq!(
                    actual[0].to_bits(),
                    if padded == 32 { (-0.0f32).to_bits() } else { 0 }
                );
            }
        }
    }
}
