//! Deterministic CPU reference operations used to validate compiled regions.
//!
//! These are mathematical building blocks, NOT full Qwen GDN or Gemma MoE layer
//! implementations. Model recipes will register exact higher-level semantics.

mod attention;
pub mod audio;
pub mod encoder;
mod experts;
mod gdn;
mod source_f32;
pub use attention::{
    AttentionScores, source_attention_qk, source_attention_qk_batch_retained,
    source_attention_qk_retained, source_attention_softmax, source_attention_softmax_at,
    source_attention_value,
};
pub use experts::{
    ExpertGroup, PARALLEL_EXPERTS, grouped_expert_dispatch_bytes, grouped_experts,
    grouped_experts_tiled, ranked_expert_batches, ranked_expert_rows, try_grouped_experts_tiled,
    try_parallel_experts,
};
pub use gdn::{
    GdnRecurrentHeads, GdnRow, gdn_conv_propose, gdn_conv_sequence, gdn_conv_step,
    gdn_conv_step as causal_conv4_step, gdn_sequence, gdn_sequence_tiled, ggml_f16_conv4_step,
    source_gdn_recurrent_step,
};
pub use source_f32::{
    source_dot_f32, source_grouped_rms_normalize, source_rms_inverse, source_rms_normalize,
    source_silu,
};

use crate::{Error, Result};

/// Haswell GGML reduction schedule for one logical operation. Physical
/// token tiles, projection windows and worker partitions do not select it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlBatch {
    /// Fixed source/provider arithmetic, including the legacy Q4_0 span rule.
    Reference,
    /// GGML without weight repacking.
    Vector,
    Matrix,
    Tiled,
}

impl GgmlBatch {
    /// Default logical extent used by llama.cpp, not a worker tile size.
    pub const MICROBATCH_ROWS: usize = 512;

    /// Reduction and remaining rows of the logical prompt microbatch.
    /// Starting a new scheduler slice or physical tile must not reset either.
    pub fn prompt_at(offset: usize, total: usize) -> Result<(Self, usize)> {
        if offset >= total {
            return Err(Error::Malformed("GGML prompt offset outside input".into()));
        }
        let within = offset % Self::MICROBATCH_ROWS;
        let rows = (total - (offset - within)).min(Self::MICROBATCH_ROWS);
        Ok((Self::for_rows(rows), rows - within))
    }

    pub fn is_vector(self) -> bool {
        matches!(self, Self::Reference | Self::Vector)
    }

    /// Crop a logical operation to its sole requested output.
    pub fn single(self) -> Self {
        if self == Self::Reference {
            self
        } else {
            Self::Vector
        }
    }

    pub fn for_rows(rows: usize) -> Self {
        match rows {
            0 | 1 => Self::Vector,
            2..=7 => Self::Matrix,
            _ => Self::Tiled,
        }
    }
}

fn check(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::Malformed(message.into()))
    }
}

/// Reference row-major matrix vector product, using diagnostic f64 accumulation.
pub fn matvec(matrix: &[f32], rows: usize, cols: usize, input: &[f32]) -> Result<Vec<f32>> {
    check(
        rows.checked_mul(cols) == Some(matrix.len()),
        "matvec matrix shape",
    )?;
    check(input.len() == cols, "matvec input size")?;
    check(rows <= 16_000_000, "matvec output too large")?;
    let mut out = Vec::new();
    out.try_reserve_exact(rows)
        .map_err(|_| Error::Limit("matvec output allocation failed".into()))?;
    for row in matrix.chunks_exact(cols.max(1)).take(rows) {
        let acc = row
            .iter()
            .zip(input)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>();
        out.push(acc as f32);
    }
    if cols == 0 {
        out.resize(rows, 0.0);
    }
    Ok(out)
}

/// RMS norm reference, without residual addition or model-specific postscaling.
pub fn rms_norm(values: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>> {
    check(
        values.len() == weight.len() && !values.is_empty(),
        "rms norm shape",
    )?;
    check(epsilon.is_finite() && epsilon > 0.0, "rms norm epsilon")?;
    let sum: f64 = values.iter().map(|v| f64::from(*v).powi(2)).sum();
    let inv = (sum / values.len() as f64 + f64::from(epsilon))
        .sqrt()
        .recip();
    Ok(values
        .iter()
        .zip(weight)
        .map(|(x, w)| (*x as f64 * inv * f64::from(*w)) as f32)
        .collect())
}

/// Stable probability normalization. Reject NaN and infinities instead of masking
/// an unknown model's attention or router semantics.
pub fn softmax(values: &[f32]) -> Result<Vec<f32>> {
    check(!values.is_empty(), "softmax empty")?;
    check(
        values.iter().all(|x| x.is_finite()),
        "softmax requires finite logits",
    )?;
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = values.iter().map(|v| f64::from(*v - max).exp()).collect();
    let sum: f64 = weights.iter().sum();
    check(sum > 0.0 && sum.is_finite(), "softmax unstable")?;
    Ok(weights.into_iter().map(|v| (v / sum) as f32).collect())
}

/// Router top-k selection is separated from model-specific scoring,
/// renormalization, and shared-expert accumulation rules.
pub fn top_k(logits: &[f32], k: usize) -> Result<Vec<usize>> {
    GgmlBatch::Reference.argsort_top_k(logits, k)
}

fn descending(logits: &[f32]) -> impl Fn(&usize, &usize) -> std::cmp::Ordering + '_ {
    |&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b))
}

/// Write the top k indices in original order into `rank[..k]`, using the
/// same lower-index tiebreak as `top_k`. Report a tie across the cutoff.
pub fn top_k_mask(logits: &[f32], k: usize, rank: &mut [usize]) -> Result<bool> {
    check(
        k > 0 && k <= logits.len() && rank.len() == logits.len(),
        "top-k mask shape",
    )?;
    check(
        logits.iter().all(|x| x.is_finite()),
        "nonfinite top-k mask scores",
    )?;
    for (i, index) in rank.iter_mut().enumerate() {
        *index = i;
    }
    let (_, last, rest) = rank.select_nth_unstable_by(k - 1, descending(logits));
    let tied = rest
        .iter()
        .any(|&i| logits[i].total_cmp(&logits[*last]).is_eq());
    rank[..k].sort_unstable();
    Ok(tied)
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub fn gelu_tanh(x: f32) -> f32 {
    let a = (2.0 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (a * (x + 0.044715 * x * x * x)).tanh())
}

/// One causal attention query over keys/values at positions 0..T.
/// `window=None` is full attention; `window=Some(n)` keeps the last n
/// positions inclusive of query position. This is diagnostic CPU math.
pub fn attention_one(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    query_position: usize,
    window: Option<usize>,
) -> Result<Vec<f32>> {
    let d = query.len();
    check(
        d > 0 && keys.len() == values.len() && keys.len().is_multiple_of(d),
        "attention head geometry",
    )?;
    let tokens = keys.len() / d;
    check(
        tokens > 0 && query_position < tokens,
        "attention query position",
    )?;
    if let Some(n) = window {
        check(n > 0, "sliding attention window")?;
    }
    let start = window.map_or(0, |n| (query_position + 1).saturating_sub(n));
    let scale = 1.0 / (d as f64).sqrt();
    let mut scores = Vec::new();
    for t in start..=query_position {
        let v = keys[t * d..(t + 1) * d]
            .iter()
            .zip(query)
            .map(|(&k, &q)| f64::from(k) * f64::from(q))
            .sum::<f64>();
        scores.push((v * scale) as f32);
    }
    let probs = softmax(&scores)?;
    let mut out = vec![0.0; d];
    for (i, p) in probs.iter().enumerate() {
        let v = &values[(start + i) * d..(start + i + 1) * d];
        for (dst, &x) in out.iter_mut().zip(v) {
            *dst += x * p;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_batch_uses_the_logical_microbatch_even_on_a_single_row_tail() {
        use GgmlBatch::{Matrix, Tiled, Vector};
        assert_eq!(GgmlBatch::prompt_at(32, 33).unwrap(), (Tiled, 1));
        assert_eq!(GgmlBatch::prompt_at(511, 513).unwrap(), (Tiled, 1));
        assert_eq!(GgmlBatch::prompt_at(512, 513).unwrap(), (Vector, 1));
        assert_eq!(GgmlBatch::prompt_at(513, 514).unwrap(), (Matrix, 1));
        assert_eq!(GgmlBatch::prompt_at(512, 519).unwrap(), (Matrix, 7));
        assert_eq!(GgmlBatch::prompt_at(512, 520).unwrap(), (Tiled, 8));
        assert!(GgmlBatch::prompt_at(520, 520).is_err());
    }

    #[test]
    fn matvec_and_norm() {
        assert_eq!(
            matvec(&[1., 2., 3., 4.], 2, 2, &[5., 6.]).unwrap(),
            [17., 39.]
        );
        assert!(matvec(&[1., 2.], 2, 2, &[1., 2.]).is_err());
        assert_eq!(matvec(&[], 3, 0, &[]).unwrap(), [0., 0., 0.]);
        let norm = rms_norm(&[3., 4.], &[1., 1.], 1e-6).unwrap();
        assert!((norm[0] - 0.848528).abs() < 1e-5);
        assert!((norm[1] - 1.131_37).abs() < 1e-5);
    }

    #[test]
    fn source_exp_preserves_masked_and_scalar_tails() {
        fn compare<const PADDED: bool>(row: &[f32]) {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut expected = vec![1.];
            let mut sum = 0.;
            let end = if PADDED { row.len() } else { row.len() / 8 * 8 };
            for group in row[..end].chunks(8) {
                let mut lanes = [0.; 8];
                for (lane, &x) in lanes.iter_mut().zip(group) {
                    *lane = ggml_source_exp(x - max);
                    expected.push(*lane);
                }
                sum += exp_sum8(lanes);
            }
            for &x in &row[end..] {
                let e = (x - max).exp();
                expected.push(e);
                sum += f64::from(e);
            }
            let mut actual = vec![1.];
            assert_eq!(
                ggml_source_exp_sum::<PADDED>(row, &mut actual).to_bits(),
                sum.to_bits()
            );
            assert!(
                actual
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected.iter().map(|x| x.to_bits()))
            );
        }
        let row = [
            -0., -3., -2.25, -0.5, -0.3, -0.1, -1., 0., -90., -100., -0.31, -81., -1., -2., -3.,
            -4., 0.2, -0.55,
        ];
        for n in [7, 8, 15, 16, 18] {
            compare::<true>(&row[..n]);
            compare::<false>(&row[..n]);
        }
    }

    #[test]
    fn stable_softmax_and_tie_routing() {
        let probs = softmax(&[1000., 1000., 999.]).unwrap();
        assert!((probs.iter().sum::<f32>() - 1.).abs() < 1e-6);
        assert_eq!(top_k(&[3., 4., 4., 3.], 2).unwrap(), [1, 2]);
        assert!(top_k(&[f32::NAN, 1.], 1).is_err());
        assert!(softmax(&[f32::NEG_INFINITY]).is_err());
        assert!((silu(0.0)).abs() < 1e-9);
        assert!((gelu_tanh(0.0)).abs() < 1e-9);
    }

    #[test]
    fn sliding_vs_global_attention_and_future_mask() {
        let q = [1.];
        let k = [0., 0., 0., 0.];
        let v = [1., 2., 3., 100.];
        let global = attention_one(&q, &k, &v, 2, None).unwrap();
        let sliding = attention_one(&q, &k, &v, 2, Some(2)).unwrap();
        assert!((global[0] - 2.0).abs() < 1e-6);
        assert!((sliding[0] - 2.5).abs() < 1e-6);
        assert!(attention_one(&q, &k, &v, 1, Some(0)).is_err());
    }
}

/// Deterministic unfiltered logits/log-probability audit. These are produced
/// *before* temperature, penalties, truncation or grammar; a sampler's
/// post-filter probabilities are not an equivalent numerical oracle.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LogitRank {
    pub id: u32,
    pub delta: f32,
    pub logprob: f64,
}

pub fn top_logit_ranks(logits: &[f32], n: usize) -> Result<Vec<LogitRank>> {
    if logits.is_empty() || n == 0 || n > 128 || logits.len() > u32::MAX as usize {
        return Err(Error::Malformed("invalid logits audit width/rank".into()));
    }
    if !logits.iter().all(|x| x.is_finite()) {
        return Err(Error::Malformed("nonfinite logits in audit".into()));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum = logits
        .iter()
        .map(|x| f64::from(*x - max).exp())
        .sum::<f64>();
    let ln_sum = sum.ln();
    if !ln_sum.is_finite() {
        return Err(Error::Malformed("nonfinite logits normalization".into()));
    }
    let mut indices: Vec<_> = (0..logits.len()).collect();
    indices.sort_unstable_by(|&i, &j| logits[j].total_cmp(&logits[i]).then_with(|| i.cmp(&j)));
    Ok(indices
        .into_iter()
        .take(n)
        .map(|id| {
            let delta = logits[id] - max;
            LogitRank {
                id: id as u32,
                delta,
                logprob: f64::from(delta) - ln_sum,
            }
        })
        .collect())
}

#[cfg(test)]
mod logit_audit_tests {
    use super::*;
    #[test]
    fn test_raw_log_probs_pre_sampler() {
        let ranks = top_logit_ranks(&[2.0, 4.0, 4.0, 1.0], 3).unwrap();
        assert_eq!(ranks.iter().map(|r| r.id).collect::<Vec<_>>(), [1, 2, 0]);
        assert_eq!(ranks[0].delta, 0.0);
        assert_eq!(ranks[2].delta, -2.0);
        assert!(
            (ranks.iter().map(|r| r.logprob.exp()).sum::<f64>()
                + top_logit_ranks(&[2.0, 4.0, 4.0, 1.0], 4).unwrap()[3]
                    .logprob
                    .exp()
                - 1.0)
                .abs()
                < 1e-10
        );
        assert!(top_logit_ranks(&[0.0, f32::NAN], 2).is_err());
    }
}

#[cfg(test)]
mod long_context_reference_tests {
    use super::*;

    #[test]
    fn thirty_two_thousand_causal_attention_positions_vs_independent_double_oracle() {
        const CONTEXT: usize = 32_768;
        const WIDTH: usize = 4;
        let query = [0.4, -0.7, 0.2, 0.1];
        let keys = (0..=CONTEXT)
            .flat_map(|t| (0..WIDTH).map(move |i| (((t * 7 + i * 37) % 113) as f32 - 56.0) / 97.0))
            .collect::<Vec<_>>();
        let mut values = (0..=CONTEXT)
            .flat_map(|t| {
                (0..WIDTH).map(move |i| (((t * 13 + i * 17) % 199) as f32 - 99.0) / 201.0)
            })
            .collect::<Vec<_>>();
        // Future token must never contribute; sentinel catches mask bugs.
        values[CONTEXT * WIDTH..].fill(1_000_000.0);
        let actual = attention_one(&query, &keys, &values, CONTEXT - 1, None).unwrap();
        let window = attention_one(&query, &keys, &values, CONTEXT - 1, Some(1024)).unwrap();
        let independently_evaluate = |start: usize| {
            let mut scores = Vec::new();
            for t in start..CONTEXT {
                let score = query
                    .iter()
                    .enumerate()
                    .map(|(i, &q)| f64::from(q) * f64::from(keys[t * WIDTH + i]))
                    .sum::<f64>()
                    / (WIDTH as f64).sqrt();
                scores.push(score);
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights = scores.iter().map(|s| (s - max).exp()).collect::<Vec<_>>();
            let sum = weights.iter().sum::<f64>();
            std::array::from_fn::<_, WIDTH, _>(|i| {
                (weights
                    .iter()
                    .enumerate()
                    .map(|(j, w)| w * f64::from(values[(start + j) * WIDTH + i]))
                    .sum::<f64>()
                    / sum) as f32
            })
        };
        let global_oracle = independently_evaluate(0);
        let sliding_oracle = independently_evaluate(CONTEXT - 1024);
        for i in 0..WIDTH {
            assert!(
                (actual[i] - global_oracle[i]).abs() < 2e-6,
                "full attention reference mismatch in channel {i}"
            );
            assert!(
                (window[i] - sliding_oracle[i]).abs() < 2e-6,
                "sliding attention reference mismatch in channel {i}"
            );
        }
    }
}

/// GGML Haswell/AVX2 scalar-equivalent approximate exponential used in the
/// source execution mode's SIMD SiLU implementation. This is *not* the
/// mathematical exp reference: its FMA polynomial and float-bit exponent
/// construction are part of the requested source-numerical specialization.
///
/// The common finite model gate range is handled by the exact polynomial
/// branch. For other finite ranges, follow the original SIMD scaling branches;
/// NaN/Inf values are rejected by the model state boundary before this stage.
pub fn ggml_source_exp(x: f32) -> f32 {
    source_exp::<false>(x)
}

// Same GGML polynomial for the scalar oracle and the normal-range SIMD lanes.
#[inline(always)]
fn source_exp<const NORMAL: bool>(x: f32) -> f32 {
    if !NORMAL && !x.is_finite() {
        return x.exp();
    }
    let r = f32::from_bits(0x4b40_0000);
    let z = x.mul_add(f32::from_bits(0x3fb8_aa3b), r);
    let n = z - r;
    let b = (-n).mul_add(
        f32::from_bits(0x35bf_be8e),
        (-n).mul_add(f32::from_bits(0x3f31_7200), x),
    );
    let e = z.to_bits().wrapping_shl(23);
    let k = f32::from_bits(e.wrapping_add(0x3f80_0000));
    let u = b * b;
    let j = f32::from_bits(0x3c07_2010)
        .mul_add(b, f32::from_bits(0x3d2b_9f17))
        .mul_add(
            u,
            f32::from_bits(0x3e2a_af33).mul_add(b, f32::from_bits(0x3eff_fedb)),
        )
        .mul_add(u, f32::from_bits(0x3f7f_fff6) * b);
    if NORMAL || n.abs() <= 126.0 {
        return j.mul_add(k, k);
    }
    let g = if n <= 0.0 { 0x8200_0000u32 } else { 0 };
    let s1 = f32::from_bits(g.wrapping_add(0x7f00_0000));
    let s2 = f32::from_bits(e.wrapping_sub(g));
    if n.abs() > 192.0 {
        s1 * s1
    } else {
        s2.mul_add(j, s2) * s1
    }
}

fn exp_sum8(e: [f32; 8]) -> f64 {
    f64::from(((e[0] + e[4]) + (e[2] + e[6])) + ((e[1] + e[5]) + (e[3] + e[7])))
}

/// Append exp(row - max) and return its GGML Haswell softmax denominator.
/// The caller validates the input row. Mask-padded attention completes
/// the final vector with zeros; an unpadded router has a scalar expf tail.
pub fn ggml_source_exp_sum<const PADDED: bool>(row: &[f32], out: &mut Vec<f32>) -> f64 {
    let (blocks, tail) = row.as_chunks::<8>();
    out.reserve(row.len());
    let append = |e: &[f32]| out.extend_from_slice(e);
    #[cfg(target_arch = "x86_64")]
    if !blocks.is_empty() && source_f32::avx2_available() {
        // SAFETY: AVX2/FMA and the source FP controls checked for this row.
        return unsafe { source_f32::exp_sum_avx2::<PADDED>(blocks, tail, append) };
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    exp_sum::<PADDED>(blocks, tail, append, max, |x| x.map(ggml_source_exp))
}

#[inline(always)]
fn exp_sum<const PADDED: bool>(
    blocks: &[[f32; 8]],
    tail: &[f32],
    mut emit: impl FnMut(&[f32]),
    max: f32,
    exp: impl Fn([f32; 8]) -> [f32; 8],
) -> f64 {
    let mut sum = 0.;
    for block in blocks {
        let e = exp(block.map(|v| v - max));
        sum += exp_sum8(e);
        emit(&e);
    }
    if !tail.is_empty() {
        let mut e = [0.; 8];
        for (dst, &x) in e.iter_mut().zip(tail) {
            if PADDED {
                *dst = ggml_source_exp(x - max);
            } else {
                *dst = (x - max).exp();
                sum += f64::from(*dst);
            }
        }
        if PADDED {
            sum += exp_sum8(e);
        }
        emit(&e[..tail.len()]);
    }
    sum
}

/// Opt-in, model-recipe-specific source-compatible SiLU on f32. This matches
/// GGML's vector approximation, rather than silently redefining generic SiLU.
pub fn ggml_source_silu(x: f32) -> f32 {
    x / (1.0 + ggml_source_exp(0.0 - x))
}

/// GGML source SiLU over independent channels, including an exact scalar tail.
pub fn ggml_source_silu_in_place(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    let values = if values.len() >= 8 && source_f32::avx2_available() {
        let (blocks, tail) = values.as_chunks_mut::<8>();
        // SAFETY: AVX2/FMA and source FP controls checked on this thread.
        unsafe { source_f32::silu_avx2(blocks) };
        tail
    } else {
        values
    };
    for x in values {
        *x = ggml_source_silu(*x);
    }
}

#[cfg(test)]
mod ggml_source_silu_tests {
    use super::*;
    #[test]
    fn source_approx_is_bounded_and_retains_general_silu_behavior() {
        for integer in -100..=100 {
            let x = integer as f32 / 10.0;
            let y = ggml_source_silu(x);
            assert!(y.is_finite());
            assert!(
                (y - silu(x)).abs() <= 1e-5,
                "GGML source approximation unexpectedly divergent at {x}"
            );
        }
        assert_eq!(ggml_source_silu(0.0), 0.0);
    }

    #[test]
    fn source_silu_rows_match_separately_rounded_scalar_bits() {
        use crate::accelerator::{SiluRegion, SourceIdentity};

        // Normal vector, exceptional scaling branches, signed zero and tail.
        let input = [
            -0., 0., 0.5, -0.5, 1., 2., 7., -9., -100., 91., 135., -140., 80., -81., 87., -87.,
            -0.375,
        ];
        let mut x = input;
        let expected = x.map(ggml_source_silu).map(f32::to_bits);
        ggml_source_silu_in_place(&mut x);
        assert_eq!(x.map(f32::to_bits), expected);

        let factors = [
            -1., -1., 0.7, -2.7, -0., 0., 1.3, -3.1, 1., 1.75, 0.25, -2., 1., -0., 0.1, 0.3, -3.7,
        ];
        for input in [&input[..], &input[..7]] {
            for multiplier in [None, Some(&factors[..input.len()])] {
                let output = source_silu(SiluRegion {
                    source_identity: SourceIdentity::unbound(),
                    operation: "silu",
                    input,
                    multiplier,
                })
                .unwrap();
                let expected = input.iter().enumerate().map(|(i, &x)| {
                    let y = ggml_source_silu(x);
                    multiplier.map_or(y, |m| y * m[i]).to_bits()
                });
                assert!(output.into_iter().map(f32::to_bits).eq(expected));
            }
        }
    }
}
