//! GGML-order FP32 attention on immutable KV slabs (provenance in source_f32).

use super::source_f32;
use crate::{
    Result,
    accelerator::{
        AttentionQkCompleted, AttentionQkRegion, AttentionSoftmaxCompleted, AttentionSoftmaxRegion,
        AttentionValueRegion, KvSlabs,
    },
};

/// Source dot tree and separately rounded scale, in head-major order.
pub fn source_attention_qk(
    region: AttentionQkRegion<'_, impl AsRef<[f32]>>,
) -> Result<AttentionQkCompleted> {
    region.compute(qk_dispatch)
}

/// Same QK kernel over the exact finite rows retained by the caller.
pub fn source_attention_qk_retained(
    region: AttentionQkRegion<'_>,
    keys: &KvSlabs,
) -> Result<AttentionQkCompleted> {
    region.compute_retained(keys, qk_dispatch)
}

fn qk_dispatch(r: AttentionQkRegion<'_, impl AsRef<[f32]>>) -> AttentionQkCompleted {
    #[cfg(target_arch = "x86_64")]
    if r.head_width >= 32 && source_f32::avx2_available() {
        // SAFETY: checked AVX2, FMA and this thread's FP controls once.
        return unsafe { qk_avx2(r) };
    }
    qk(r, source_f32::dot)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn qk_avx2(r: AttentionQkRegion<'_, impl AsRef<[f32]>>) -> AttentionQkCompleted {
    qk(r, |q, k| source_f32::dot_avx2(q, k))
}

#[inline(always)]
fn qk(
    r: AttentionQkRegion<'_, impl AsRef<[f32]>>,
    dot: impl Fn(&[f32], &[f32]) -> f32,
) -> AttentionQkCompleted {
    let mut dots = vec![0.; r.query_heads * r.keys.len()];
    let group = r.query_heads / r.kv_heads;
    // Like GGML mul_mat: reuse a short block of weight rows across columns.
    // Here the rows are the visible keys, the columns their sibling queries.
    for (head, queries) in r.query.chunks_exact(group * r.head_width).enumerate() {
        let start = head * r.head_width;
        let output = &mut dots[head * group * r.keys.len()..];
        for (block, keys) in r.keys.chunks(16).enumerate() {
            for (q, out) in queries
                .chunks_exact(r.head_width)
                .zip(output.chunks_exact_mut(r.keys.len()))
            {
                for (dst, key) in out[block * 16..].iter_mut().zip(keys) {
                    *dst = dot(q, &key.as_ref()[start..start + r.head_width]);
                }
            }
        }
    }
    let scores = dots.iter().map(|x| x * r.scale).collect();
    AttentionQkCompleted { dots, scores }
}

/// Original source padded softmax, returning complete auditable intermediates.
pub fn source_attention_softmax(
    r: AttentionSoftmaxRegion<'_>,
) -> Result<AttentionSoftmaxCompleted> {
    softmax(r, super::ggml_source_exp_sum::<true>)
}

/// Missing scores contribute zero in their original eight-lane group.
/// Do not shift later scores or allocate for the full history.
pub fn source_attention_softmax_at(
    r: AttentionSoftmaxRegion<'_>,
    positions: &[usize],
) -> Result<AttentionSoftmaxCompleted> {
    check_positions(positions, r.width)?;
    softmax(r, |row, out| {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.;
        let mut scores = row.iter();
        for group in positions.chunk_by(|a, b| a / 8 == b / 8) {
            let mut lanes = [0.; 8];
            for &p in group {
                let e =
                    super::ggml_source_exp(*scores.next().expect("validated score count") - max);
                lanes[p % 8] = e;
                out.push(e);
            }
            sum += super::exp_sum8(lanes);
        }
        sum
    })
}

fn check_positions(positions: &[usize], width: usize) -> Result<()> {
    super::check(
        positions.len() == width && positions.windows(2).all(|p| p[0] < p[1]),
        "attention positions must be strictly increasing and match selected columns",
    )
}

fn softmax(
    r: AttentionSoftmaxRegion<'_>,
    exp_sum: impl Fn(&[f32], &mut Vec<f32>) -> f64,
) -> Result<AttentionSoftmaxCompleted> {
    r.validate()?;
    let mut ready = AttentionSoftmaxCompleted {
        exponentials: Vec::with_capacity(r.scores.len()),
        probabilities: Vec::with_capacity(r.scores.len()),
        sums: Vec::with_capacity(r.heads),
        reciprocals: Vec::with_capacity(r.heads),
        inverse: Vec::with_capacity(r.heads),
    };
    for row in r.scores.chunks_exact(r.width) {
        let begin = ready.exponentials.len();
        let sum = exp_sum(row, &mut ready.exponentials);
        let reciprocal = 1.0f64 / sum;
        let inv = reciprocal as f32;
        ready.sums.push(sum);
        ready.reciprocals.push(reciprocal);
        ready.inverse.push(inv);
        ready
            .probabilities
            .extend(ready.exponentials[begin..].iter().map(|e| e * inv));
    }
    ready.validate(r)?;
    Ok(ready)
}

/// Multiply each query head's probabilities by its grouped value head.
/// Slabs and probabilities must be in the same order, dense or selected.
pub fn source_attention_value(
    region: AttentionValueRegion<'_, impl AsRef<[f32]>>,
) -> Result<Vec<f32>> {
    super::GgmlBatch::Vector.attention_value(region)
}

impl super::GgmlBatch {
    /// llamafile SGEMM uses one FMA register per result; vec_dot uses four.
    pub fn attention_value(
        self,
        region: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    ) -> Result<Vec<f32>> {
        region.compute(|r| self.value_dispatch(r, None))
    }

    /// Same dense kernel over the exact finite rows retained by the caller.
    pub fn attention_value_retained(
        self,
        region: AttentionValueRegion<'_>,
        values: &KvSlabs,
    ) -> Result<Vec<f32>> {
        region.compute_retained(values, |r| self.value_dispatch(r, None))
    }

    /// Preserve dense-mask lanes while borrowing only selected KV slabs.
    pub fn attention_value_at(
        self,
        region: AttentionValueRegion<'_, impl AsRef<[f32]>>,
        positions: &[usize],
    ) -> Result<Vec<f32>> {
        check_positions(positions, region.values.len())?;
        super::check(
            positions.last().is_some_and(|&p| p < region.padded_tokens),
            "selected KV outside attention extent",
        )?;
        region.compute(|r| self.value_dispatch(r, Some(positions)))
    }

    fn value_dispatch(
        self,
        region: AttentionValueRegion<'_, impl AsRef<[f32]>>,
        positions: Option<&[usize]>,
    ) -> Vec<f32> {
        match self {
            Self::Reference | Self::Vector => attention_value::<32>(region, positions),
            Self::Matrix | Self::Tiled => attention_value::<8>(region, positions),
        }
    }
}

fn attention_value<const LANES: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: Option<&[usize]>,
) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if r.head_width >= 16 && source_f32::avx2_available() {
        // SAFETY: checked AVX2, FMA and the thread's FP controls.
        // Read more of each slab per visit, keeping the sums in L1.
        return unsafe {
            if LANES == 8
                && positions.is_none()
                && r.values.len() >= 512
                && r.head_width.is_multiple_of(64)
                && (r.query_heads / r.kv_heads).is_multiple_of(2)
            {
                values_paired_avx2(r)
            } else if r.head_width >= 64 && r.head_width % 64 < 16 {
                values_avx2::<64, LANES>(r, positions)
            } else {
                values_avx2::<16, LANES>(r, positions)
            }
        };
    }
    values::<1, LANES>(r, positions, scalar)
}

#[inline]
fn scalar(sum: &mut [f32; 1], value: &[f32; 1], probability: f32) {
    sum[0] = value[0].mul_add(probability, sum[0]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn values_avx2<const C: usize, const LANES: usize>(
    region: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: Option<&[usize]>,
) -> Vec<f32> {
    values::<C, LANES>(region, positions, |sums, row, probability| {
        accumulate_avx2([sums], row, [probability]);
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn accumulate_avx2<const C: usize, const HEADS: usize>(
    mut sums: [&mut [f32; C]; HEADS],
    row: &[f32; C],
    probabilities: [f32; HEADS],
) {
    use std::arch::x86_64::*;
    let weights = probabilities.map(|p| _mm256_set1_ps(p));
    for (i, x) in row.as_chunks::<8>().0.iter().enumerate() {
        // SAFETY: each tile and each accumulator has C contiguous words.
        unsafe {
            let x = _mm256_loadu_ps(x.as_ptr());
            for (sum, weight) in sums.iter_mut().zip(weights) {
                let dst = sum.as_mut_ptr().add(i * 8);
                _mm256_storeu_ps(dst, _mm256_fmadd_ps(x, weight, _mm256_loadu_ps(dst)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn values_paired_avx2(r: AttentionValueRegion<'_, impl AsRef<[f32]>>) -> Vec<f32> {
    let width = r.head_width;
    let group = r.query_heads / r.kv_heads;
    let tokens = r.values.len();
    let mut output = vec![0.0; r.query_heads * width];
    let weights = r.probabilities.chunks_exact(2 * tokens);
    // Pair sibling query heads. Share each value vector, not its FMA lane.
    for (pair, (out, weights)) in output.chunks_exact_mut(2 * width).zip(weights).enumerate() {
        let base = (2 * pair / group) * width;
        let (left, right) = out.split_at_mut(width);
        let (a, b) = weights.split_at(tokens);
        for (tile, (left, right)) in left
            .as_chunks_mut::<64>()
            .0
            .iter_mut()
            .zip(right.as_chunks_mut::<64>().0)
            .enumerate()
        {
            [*left, *right] = value_tile::<64, 8, 2>(
                r,
                None,
                [a, b],
                base + tile * 64,
                |sums, row, probabilities| accumulate_avx2(sums, row, probabilities),
            );
        }
    }
    output
}

#[inline(always)]
fn values<const C: usize, const LANES: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: Option<&[usize]>,
    update: impl Fn(&mut [f32; C], &[f32; C], f32),
) -> Vec<f32> {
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
            [*tile] = value_tile::<C, LANES, 1>(
                r,
                positions,
                [probabilities],
                start,
                |[sum], row, [p]| update(sum, row, p),
            );
            start += C;
        }
        for value in tail {
            [[*value]] = value_tile::<1, LANES, 1>(
                r,
                positions,
                [probabilities],
                start,
                |[sum], row, [p]| scalar(sum, row, p),
            );
            start += 1;
        }
    }
    output
}

// Independent output heads and channels, with the same token reduction.
#[inline(always)]
fn value_tile<const C: usize, const LANES: usize, const HEADS: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: Option<&[usize]>,
    probabilities: [&[f32]; HEADS],
    start: usize,
    update: impl Fn([&mut [f32; C]; HEADS], &[f32; C], [f32; HEADS]),
) -> [[f32; C]; HEADS] {
    let mut sums = [[[0.0; C]; LANES]; HEADS];
    for (p, slab) in r.values.iter().enumerate() {
        let row = slab.as_ref()[start..]
            .first_chunk::<C>()
            .expect("validated KV slab");
        let lane = positions.map_or(p, |indices| indices[p]) % LANES;
        update(
            sums.each_mut().map(|h| &mut h[lane]),
            row,
            probabilities.map(|h| h[p]),
        );
    }
    // Canonical +0 × +0 changes a -0 accumulator. One round suffices.
    let end = positions.map_or(r.values.len(), |p| p[p.len() - 1] + 1);
    for p in end..r.padded_tokens.min(end.saturating_add(LANES)) {
        update(
            sums.each_mut().map(|h| &mut h[p % LANES]),
            &[0.0; C],
            [0.0; HEADS],
        );
    }
    sums.each_mut().map(source_f32::reduce)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accelerator::SourceIdentity;
    use std::sync::Arc;

    #[test]
    fn selected_attention_retains_masked_ggml_lanes() {
        use crate::ops::GgmlBatch;
        // GGML Haswell soft_max_ext and mul_mat on 64 cells, all other
        // cells masked with -inf. One query vs two identical queries.
        let positions: Vec<usize> = (0..4).chain(8..16).chain(36..45).collect();
        let scores: Vec<_> = positions
            .iter()
            .map(|&p| ((p * 31 % 43) as f32 - 21.) / 17.)
            .collect();
        let values: Vec<Arc<[f32]>> = positions
            .iter()
            .map(|&p| {
                (0..16)
                    .map(|j| ((p * 17 + j * 27) % 113) as f32 - 56.)
                    .map(|x| x / 57.)
                    .collect()
            })
            .collect();
        let softmax = AttentionSoftmaxRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "masked scores",
            scores: &scores,
            heads: 1,
            width: scores.len(),
        };
        let weights = source_attention_softmax_at(softmax, &positions).unwrap();
        assert_eq!(weights.probabilities[0].to_bits(), 0x3c2f0e97);
        let pv = AttentionValueRegion {
            source_identity: softmax.source_identity,
            operation: "masked PV",
            probabilities: &weights.probabilities,
            values: &values,
            head_width: 16,
            query_heads: 1,
            kv_heads: 1,
            padded_tokens: 64,
        };
        for (batch, first, last) in [
            (GgmlBatch::Vector, 0xbe2e4c91, 0xbd6fc574),
            (GgmlBatch::Matrix, 0xbe2e4c90, 0xbd6fc573),
        ] {
            let y = batch.attention_value_at(pv, &positions).unwrap();
            assert_eq!((y[0].to_bits(), y[15].to_bits()), (first, last));
        }
        assert!(source_attention_softmax_at(softmax, &positions[1..]).is_err());
        assert!(
            GgmlBatch::Vector
                .attention_value_at(
                    AttentionValueRegion {
                        padded_tokens: 32,
                        ..pv
                    },
                    &positions
                )
                .is_err()
        );
    }

    #[test]
    fn grouped_attention_matches_scalar_across_block_and_padding_tails() {
        // Two KV heads, two queries each. Include a scalar channel after 256.
        const WIDTH: usize = 257;
        let slabs: Vec<Arc<[f32]>> = (0..513)
            .map(|t| {
                let mut row: Vec<_> = (0..2 * WIDTH)
                    .map(|j| ((t * 37 + j * 13) % 199) as f32 / 97. - 1.)
                    .collect();
                row[0] = -f32::from_bits(1);
                row.into()
            })
            .collect();
        let query = [slabs[0].as_ref(), slabs[1].as_ref()].concat();
        let qk = source_attention_qk(AttentionQkRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "grouped QK",
            query: &query,
            keys: &slabs,
            head_width: WIDTH,
            query_heads: 4,
            kv_heads: 2,
            scale: 0.125,
        })
        .unwrap();
        for (h, q) in query.chunks_exact(WIDTH).enumerate() {
            let start = h / 2 * WIDTH;
            for (t, key) in slabs.iter().enumerate() {
                let expected = source_f32::dot(q, &key[start..start + WIDTH]);
                assert_eq!(qk.dots[h * slabs.len() + t].to_bits(), expected.to_bits());
            }
        }
        for (tokens, padded) in [(32, 32), (32, 256), (257, 288), (513, 544)] {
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
            let expected = values::<1, 32>(r, None, scalar);
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let matrix = crate::ops::GgmlBatch::Matrix.attention_value(r).unwrap();
            assert_eq!(matrix, values::<1, 8>(r, None, scalar));
            if tokens == 513 {
                // Two sibling query heads share a slab on the dense path.
                let rows: Vec<_> = slabs.iter().map(|row| &row[..2 * 256]).collect();
                let pair = AttentionValueRegion {
                    source_identity: r.source_identity,
                    operation: r.operation,
                    probabilities: r.probabilities,
                    values: &rows,
                    head_width: 256,
                    query_heads: r.query_heads,
                    kv_heads: r.kv_heads,
                    padded_tokens: r.padded_tokens,
                };
                let paired = crate::ops::GgmlBatch::Matrix.attention_value(pair).unwrap();
                let scalar = values::<1, 8>(pair, None, scalar);
                assert!(
                    paired
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(scalar.iter().map(|x| x.to_bits()))
                );
            }
            assert_ne!(matrix, actual);
            if tokens == 32 {
                assert_eq!(
                    actual[0].to_bits(),
                    if padded == 32 { (-0.0f32).to_bits() } else { 0 }
                );
            }
        }
    }
}
