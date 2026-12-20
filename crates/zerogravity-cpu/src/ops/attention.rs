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

/// Tile the visible key axis across workers. Within each tile all queries
/// share the key loads without sharing any reduction or causal tail.
pub fn source_attention_qk_batch_retained(
    rows: &[AttentionQkRegion<'_>],
    keys: &KvSlabs,
) -> Result<Vec<AttentionQkCompleted>> {
    AttentionQkRegion::compute_retained_batch(rows, keys, |rows| {
        use rayon::prelude::*;
        const BLOCK: usize = 16;
        let Some(&r) = rows.first() else {
            return Ok(Vec::new());
        };
        let heads = r.query_heads;
        let tokens = rows.iter().map(|q| q.keys.len()).max().unwrap();
        if !rows.iter().all(|q| {
            q.head_width == r.head_width && q.query_heads == heads && q.kv_heads == r.kv_heads
        }) {
            return Err(crate::Error::Malformed(
                "inconsistent QK batch geometry".into(),
            ));
        }
        let tile = rows
            .len()
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(BLOCK))
            .ok_or_else(|| crate::Error::Limit("QK batch size overflow".into()))?;
        let size = tile
            .checked_mul(tokens.div_ceil(BLOCK))
            .ok_or_else(|| crate::Error::Limit("QK batch size overflow".into()))?;
        let mut blocks = vec![0.; size];
        crate::runtime::record_generic_rayon();
        blocks
            .par_chunks_mut(tile)
            .enumerate()
            .for_each(|(b, dst)| {
                let start = b * BLOCK;
                for (q, out) in rows.iter().zip(dst.chunks_exact_mut(heads * BLOCK)) {
                    if q.keys.len() <= start {
                        continue;
                    }
                    let last = q.keys.len().min(start + BLOCK);
                    qk_block(
                        AttentionQkRegion {
                            keys: &q.keys[start..last],
                            ..*q
                        },
                        out,
                        BLOCK,
                    );
                }
            });
        Ok(rows
            .par_iter()
            .enumerate()
            .map(|(i, q)| {
                let n = q.keys.len();
                let mut dots = vec![0.; n * heads];
                for (b, block) in blocks
                    .chunks_exact(tile)
                    .take(n.div_ceil(BLOCK))
                    .enumerate()
                {
                    let part = &block[i * heads * BLOCK..];
                    let start = b * BLOCK;
                    let len = BLOCK.min(n - start);
                    for (out, src) in dots.chunks_exact_mut(n).zip(part.chunks_exact(BLOCK)) {
                        out[start..start + len].copy_from_slice(&src[..len]);
                    }
                }
                let scores = dots.iter().map(|x| x * q.scale).collect();
                AttentionQkCompleted { dots, scores }
            })
            .collect())
    })
}

fn qk_dispatch(r: AttentionQkRegion<'_, impl AsRef<[f32]>>) -> AttentionQkCompleted {
    let mut dots = vec![0.; r.query_heads * r.keys.len()];
    qk_block(r, &mut dots, r.keys.len());
    let scores = dots.iter().map(|x| x * r.scale).collect();
    AttentionQkCompleted { dots, scores }
}

fn qk_block(r: AttentionQkRegion<'_, impl AsRef<[f32]>>, dots: &mut [f32], stride: usize) {
    #[cfg(target_arch = "x86_64")]
    if r.head_width >= 32 && source_f32::avx2_available() {
        // SAFETY: checked AVX2, FMA and this thread's FP controls once.
        return unsafe { qk_avx2(r, dots, stride) };
    }
    qk(r, dots, stride, |[q], k| [source_f32::dot(q, k)])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn qk_avx2(r: AttentionQkRegion<'_, impl AsRef<[f32]>>, dots: &mut [f32], stride: usize) {
    if (r.query_heads / r.kv_heads).is_multiple_of(2) && r.head_width == 256 {
        qk(r, dots, stride, |[a, b], k| {
            source_f32::dots_avx2([&a[..256], &b[..256]], &k[..256])
        })
    } else {
        qk(r, dots, stride, |[q], k| [source_f32::dot_avx2(q, k)])
    }
}

#[inline(always)]
fn qk<const N: usize>(
    r: AttentionQkRegion<'_, impl AsRef<[f32]>>,
    dots: &mut [f32],
    stride: usize,
    dot: impl Fn([&[f32]; N], &[f32]) -> [f32; N],
) {
    let group = r.query_heads / r.kv_heads;
    // Like GGML mul_mat: reuse a short block of weight rows across columns.
    // Here the rows are the visible keys, the columns their sibling queries.
    for (block, keys) in r.keys.chunks(16).enumerate() {
        for (head, queries) in r.query.chunks_exact(group * r.head_width).enumerate() {
            let start = head * r.head_width;
            let output = &mut dots[head * group * stride..];
            for (q, out) in queries
                .chunks_exact(N * r.head_width)
                .zip(output.chunks_exact_mut(N * stride))
            {
                let qs = std::array::from_fn(|i| &q[i * r.head_width..(i + 1) * r.head_width]);
                for (j, key) in keys.iter().enumerate() {
                    let dots = dot(qs, &key.as_ref()[start..start + r.head_width]);
                    for (row, x) in out.chunks_exact_mut(stride).zip(dots) {
                        row[block * 16 + j] = x;
                    }
                }
            }
        }
    }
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

    /// Share the common causal prefix, never a later row's probability or tail.
    pub fn attention_value_pair_retained(
        self,
        pair: [AttentionValueRegion<'_>; 2],
        values: &KvSlabs,
    ) -> Result<[Vec<f32>; 2]> {
        AttentionValueRegion::compute_retained_batch(pair, values, |rows| {
            #[cfg(target_arch = "x86_64")]
            {
                let [a, b] = rows;
                if matches!(self, Self::Matrix | Self::Tiled)
                    && a.head_width == b.head_width
                    && a.query_heads == b.query_heads
                    && a.kv_heads == b.kv_heads
                    && a.padded_tokens == b.padded_tokens
                    && a.values.len() + 1 == b.values.len()
                    && paired_heads(a)
                    && source_f32::avx2_available()
                {
                    // SAFETY: AVX2/FMA and two validated prefixes of the same slabs.
                    return unsafe {
                        if (a.query_heads / a.kv_heads).is_multiple_of(4) {
                            values_grouped_avx2::<2, 8>(rows)
                        } else {
                            values_grouped_avx2::<2, 4>(rows)
                        }
                    };
                }
            }
            rows.map(|r| self.value_dispatch(r, None))
        })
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
            if LANES == 8 && positions.is_none() && paired_heads(r) {
                let [out] = if (r.query_heads / r.kv_heads).is_multiple_of(4) {
                    values_grouped_avx2::<1, 4>([r])
                } else {
                    values_grouped_avx2::<1, 2>([r])
                };
                out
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
fn paired_heads(r: AttentionValueRegion<'_, impl AsRef<[f32]>>) -> bool {
    r.values.len() >= 512
        && r.head_width.is_multiple_of(64)
        && (r.query_heads / r.kv_heads).is_multiple_of(2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn values_grouped_avx2<const ROWS: usize, const HEADS: usize>(
    rows: [AttentionValueRegion<'_, impl AsRef<[f32]>>; ROWS],
) -> [Vec<f32>; ROWS] {
    if ROWS == 1 && rows[0].head_width == 256 {
        grouped_tiles::<ROWS, HEADS, 256>(rows)
    } else {
        grouped_tiles::<ROWS, HEADS, 64>(rows)
    }
}

// Read a wide value row in one pass. Keep the paired reader's
// accumulator bank small: eight FP32 reduction lanes per channel.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn grouped_tiles<const ROWS: usize, const HEADS: usize, const C: usize>(
    rows: [AttentionValueRegion<'_, impl AsRef<[f32]>>; ROWS],
) -> [Vec<f32>; ROWS] {
    const { assert!(HEADS.is_multiple_of(ROWS)) };
    let siblings = HEADS / ROWS;
    let r = rows[ROWS - 1];
    let width = r.head_width;
    let group = r.query_heads / r.kv_heads;
    let mut outputs = rows.map(|_| vec![0.0; r.query_heads * width]);
    for h in (0..r.query_heads).step_by(siblings) {
        let weights = std::array::from_fn(|j| {
            let row = rows[j / siblings];
            let n = row.values.len();
            let start = (h + j % siblings) * n;
            &row.probabilities[start..start + n]
        });
        for c in (0..width).step_by(C) {
            let tiles = dense_tile::<HEADS, C>(r, weights, (h / group) * width + c);
            for (j, tile) in tiles.iter().enumerate() {
                let start = (h + j % siblings) * width + c;
                outputs[j / siblings][start..start + C].copy_from_slice(tile);
            }
        }
    }
    outputs
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn panel_lane<const HEADS: usize, const TOKENS: usize, const C: usize>(
    sums: &mut [&mut [f32; C]; HEADS],
    x: &[&[f32; C]; TOKENS],
    w: &[&[f32; TOKENS]; HEADS],
    lane: usize,
) {
    // Fetch the next strided lane while this one still fits in L1.
    if C == 256 && lane + 1 < 8 {
        use std::arch::x86_64::*;
        for t in (lane + 1..TOKENS).step_by(8) {
            for block in x[t].as_chunks::<16>().0 {
                _mm_prefetch(block.as_ptr().cast(), _MM_HINT_T0);
            }
        }
    }
    for c in 0..C / 16 {
        let mut partial = sums.each_ref().map(|h| h.as_chunks::<16>().0[c]);
        for t in (lane..TOKENS).step_by(8) {
            accumulate_avx2(
                partial.each_mut(),
                &x[t].as_chunks::<16>().0[c],
                w.map(|weights| weights[t]),
            );
        }
        for (h, block) in sums.iter_mut().zip(partial) {
            h.as_chunks_mut::<16>().0[c] = block;
        }
    }
}

// Traverse short token panels one reduction lane at a time. A pair of
// channel vectors for each sibling fits alongside the shared values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dense_tile<const HEADS: usize, const C: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    probabilities: [&[f32]; HEADS],
    start: usize,
) -> [[f32; C]; HEADS] {
    const PANEL: usize = 64;
    let mut sums = [[[0.; C]; 8]; HEADS];
    let common = probabilities[0].len();
    let (panels, tail) = r.values[..common].as_chunks::<PANEL>();
    for (p, rows) in panels.iter().enumerate() {
        let x = rows
            .each_ref()
            .map(|row| row.as_ref()[start..].first_chunk::<C>().unwrap());
        let w = probabilities.map(|h| &h.as_chunks::<PANEL>().0[p]);
        for lane in 0..8 {
            let mut lane_sums = sums.each_mut().map(|h| &mut h[lane]);
            if HEADS == 8 {
                // Two queries share the panel, but not the register bank.
                for (hs, ps) in lane_sums
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(w.as_chunks::<4>().0)
                {
                    panel_lane(hs, &x, ps, lane);
                }
            } else {
                panel_lane(&mut lane_sums, &x, &w, lane);
            }
        }
    }
    for (j, slab) in tail.iter().enumerate() {
        let p = common - tail.len() + j;
        let row = slab.as_ref()[start..].first_chunk::<C>().unwrap();
        accumulate_avx2(
            sums.each_mut().map(|h| &mut h[p % 8]),
            row,
            probabilities.map(|h| h[p]),
        );
    }
    finish_tile(r, None, probabilities, start, &mut sums)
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
    let common = probabilities[0].len();
    for (p, slab) in r.values[..common].iter().enumerate() {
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
    finish_tile(r, positions, probabilities, start, &mut sums)
}

#[inline(always)]
fn finish_tile<const C: usize, const LANES: usize, const HEADS: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: Option<&[usize]>,
    probabilities: [&[f32]; HEADS],
    start: usize,
    sums: &mut [[[f32; C]; LANES]; HEADS],
) -> [[f32; C]; HEADS] {
    let common = probabilities[0].len();
    for (sum, weights) in sums.iter_mut().zip(probabilities) {
        // Only the later query sees the new slab.
        for (p, &weight) in weights.iter().enumerate().skip(common) {
            let row = &r.values[p].as_ref()[start..start + C];
            for (s, x) in sum[p % LANES].iter_mut().zip(row) {
                *s = x.mul_add(weight, *s);
            }
        }
        // Canonical +0 × +0 changes a -0 accumulator. One round suffices.
        let end = positions.map_or(weights.len(), |p| p[p.len() - 1] + 1);
        for p in end..r.padded_tokens.min(end.saturating_add(LANES)) {
            for s in &mut sum[p % LANES] {
                *s += 0.0;
            }
        }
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
                // Both adjacent readers and four sibling heads use the same
                // retained rows. The earlier query must not see the last slab.
                let rows = KvSlabs::try_from_rows(
                    slabs.iter().map(|row| Arc::from(&row[..256])).collect(),
                )
                .unwrap();
                let q = AttentionQkRegion {
                    source_identity: SourceIdentity::unbound(),
                    operation: "grouped QK",
                    keys: &rows[..512],
                    query: &query[..1024],
                    head_width: 256,
                    query_heads: 4,
                    kv_heads: 1,
                    scale: 0.0625,
                };
                let qs = [
                    q,
                    AttentionQkRegion {
                        keys: &rows,
                        query: &query[4..],
                        ..q
                    },
                ];
                let dots = source_attention_qk_batch_retained(&qs, &rows).unwrap();
                for (region, got) in qs.into_iter().zip(dots) {
                    let expected = source_attention_qk_retained(region, &rows).unwrap();
                    assert!(
                        got.scores
                            .iter()
                            .zip(expected.scores)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
                let shifted = AttentionQkRegion {
                    keys: &rows[1..],
                    ..q
                };
                assert!(source_attention_qk_batch_retained(&[q, shifted], &rows).is_err());

                let later = AttentionValueRegion {
                    values: &rows,
                    head_width: 256,
                    kv_heads: 1,
                    ..r
                };
                let earlier = AttentionValueRegion {
                    values: &rows[..512],
                    probabilities: &probabilities[..4 * 512],
                    ..later
                };
                let batch = crate::ops::GgmlBatch::Tiled;
                let pair = batch
                    .attention_value_pair_retained([earlier, later], &rows)
                    .unwrap();
                for (region, paired) in [earlier, later].into_iter().zip(pair) {
                    let expected = values::<1, 8>(region, None, scalar);
                    for actual in [paired, batch.attention_value(region).unwrap()] {
                        assert!(
                            actual
                                .iter()
                                .map(|x| x.to_bits())
                                .eq(expected.iter().map(|x| x.to_bits()))
                        );
                    }
                }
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
