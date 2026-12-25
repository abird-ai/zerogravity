//! Causal attention over already rotated BF16 source rows. Full calls
//! retain masked columns; cached steps retain their own contraction lengths.
//! Caller owns KV append, admission and publication.
use super::{check, rounded, vector};
use crate::{Error, Result, accelerator::SourceIdentity};
use rayon::prelude::*;
use std::sync::atomic::AtomicBool;
use zerogravity_core::numerics::ActivationPrecision;

pub struct Inputs<'a, T = f32> {
    pub source: SourceIdentity,
    /// Token-major `[row,query_head,width]`.
    pub query: &'a [f32],
    /// Complete time-major KV, including every current-call row.
    pub keys: &'a [T],
    pub values: &'a [T],
    pub rows: usize,
    pub prior_tokens: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub width: usize,
}

pub struct Completed {
    /// Head-major `[query_head,row,full_call_contraction]`.
    pub dots: Vec<f32>,
    pub scores: Vec<f32>,
    pub probabilities: Vec<f32>,
    /// Token-major `[row,query_head,width]`.
    pub context: Vec<f32>,
}

pub fn causal_bf16(input: Inputs<'_>, cancelled: Option<&AtomicBool>) -> Result<Completed> {
    causal::<false, _, _>(
        input,
        || check(cancelled),
        |data, tokens, stride, _| {
            if data.len() != tokens * stride {
                return Err(Error::Malformed("source attention KV extent".into()));
            }
            ActivationPrecision::Bf16WidenedF32.validate_values(data)?;
            Ok(move |t: usize| &data[t * stride..(t + 1) * stride])
        },
    )
}

/// Same contraction over immutable token slabs, without repacking the prefix.
pub fn causal_bf16_slabs<Row: AsRef<[f32]> + Sync>(
    input: Inputs<'_, Row>,
    cancelled: Option<&AtomicBool>,
) -> Result<Completed> {
    Bf16Prefix::default().causal_slabs(input, cancelled)
}

/// Immutable [token, K | V] words checked while staging a private successor.
/// The borrow certifies only the original words, never the writable copy.
#[derive(Clone, Copy, Default)]
pub struct Bf16Prefix<'a>(&'a [f32]);

impl<'a> Bf16Prefix<'a> {
    /// Reuse validation only for the immutable prefix from the same allocation.
    pub fn checked(prefix: zerogravity_core::state::HostPrefix<'a>) -> Result<Self> {
        prefix
            .validate(ActivationPrecision::Bf16WidenedF32)
            .map(Self)
    }

    pub fn stage(words: &'a [f32], dst: &mut Vec<u8>) -> Result<Self> {
        crate::numerics::append_validated_le(dst, words, ActivationPrecision::Bf16WidenedF32)?;
        Ok(Self(words))
    }

    /// `prior_tokens` includes this prefix; the supplied slabs follow it.
    pub fn causal_slabs<Row: AsRef<[f32]> + Sync>(
        self,
        input: Inputs<'a, Row>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Completed> {
        self.slabs::<false, _>(input, || check(cancelled))
    }

    /// Token-major context for consecutive, independent one-token calls.
    /// Unlike a masked full call, no future column enters either reduction.
    pub fn cached_context<Row: AsRef<[f32]> + Sync>(
        self,
        input: Inputs<'a, Row>,
        check_cancelled: impl Fn() -> Result<()> + Sync,
    ) -> Result<Vec<f32>> {
        if !matches!(input.rows, 2 | 4 | 8) {
            return Err(Error::Unsupported("cached attention tile width".into()));
        }
        Ok(self.slabs::<true, _>(input, check_cancelled)?.context)
    }

    fn slabs<const CACHED: bool, Row: AsRef<[f32]> + Sync>(
        self,
        input: Inputs<'a, Row>,
        check_cancelled: impl Fn() -> Result<()> + Sync,
    ) -> Result<Completed> {
        let prior = input.prior_tokens;
        causal::<CACHED, _, _>(input, check_cancelled, |data, tokens, stride, offset| {
            let prefix = self.0.len() / (2 * stride);
            if prefix > prior
                || self.0.len() != prefix * 2 * stride
                || data.len() != tokens - prefix
                || data.iter().any(|row| row.as_ref().len() != stride)
            {
                return Err(Error::Malformed("source attention KV slab extent".into()));
            }
            let validate =
                |row: &Row| ActivationPrecision::Bf16WidenedF32.validate_values(row.as_ref());
            if data.len() >= 256 && crate::runtime::current_workers() > 1 {
                crate::runtime::check_rows(data, |_, row| validate(row))?;
            } else {
                data.iter().try_for_each(validate)?;
            }
            Ok(move |t: usize| {
                if t < prefix {
                    let start = t * 2 * stride + offset;
                    &self.0[start..start + stride]
                } else {
                    data[t - prefix].as_ref()
                }
            })
        })
    }
}

fn causal<'a, const CACHED: bool, T, View: Fn(usize) -> &'a [f32] + Sync>(
    input: Inputs<'a, T>,
    check_cancelled: impl Fn() -> Result<()> + Sync,
    view: impl Fn(&'a [T], usize, usize, usize) -> Result<View>,
) -> Result<Completed> {
    check_cancelled()?;
    let Inputs {
        source,
        query,
        keys,
        values,
        rows,
        prior_tokens,
        query_heads,
        kv_heads,
        width,
    } = input;
    let tokens = prior_tokens
        .checked_add(rows)
        .filter(|n| *n <= 32_768)
        .ok_or_else(|| Error::Limit("source attention complete contraction".into()))?;
    if !source.is_bound()
        || !(1..=64).contains(&rows)
        || !(1..=24).contains(&query_heads)
        || !(1..=4).contains(&kv_heads)
        || !query_heads.is_multiple_of(kv_heads)
        || width != 256
        || query.len() != rows * query_heads * width
    {
        return Err(Error::Malformed(
            "source attention complete row/head/KV geometry".into(),
        ));
    }
    ActivationPrecision::Bf16WidenedF32.validate_values(query)?;
    let stride = kv_heads * width;
    let keys = view(keys, tokens, stride, 0)?;
    let values = view(values, tokens, stride, stride)?;
    let score_count = query_heads * rows * tokens;
    let plane = || -> Result<_> {
        let mut v = vector(score_count)?;
        v.resize(score_count, 0.0);
        Ok(v)
    };
    let mut dots = if CACHED { Vec::new() } else { plane()? };
    let mut scores = plane()?;
    let mut probabilities = plane()?;
    let mut context = vector(query.len())?;
    context.resize(query.len(), 0.0);

    // Keep the checked head width visible through native dot dispatch.
    let queries = query.as_chunks::<256>().0;
    // Each head owns disjoint output slices. Preserve both token reductions
    // and write softmax straight into its admitted probability row.
    let attend = |head: usize,
                  row: usize,
                  dots: &mut [f32],
                  scores: &mut [f32],
                  p: &mut [f32],
                  out: &mut [f32]| {
        check_cancelled()?;
        let begin = head / (query_heads / kv_heads) * width;
        let offset = row * query_heads + head;
        // Either neighboring query heads of one KV head, or consecutive
        // rows of one query head. The latter have increasing prefix lengths.
        let group = out.len() / width;
        let step = if CACHED { query_heads } else { 1 };
        let length = |i: usize| if CACHED { prior_tokens + i + 1 } else { tokens };
        for token in 0..tokens {
            if CACHED && token.is_multiple_of(128) {
                check_cancelled()?;
            }
            // Interleaved KV can put consecutive heads a page apart.
            #[cfg(target_arch = "x86_64")]
            if CACHED && token + 4 < prior_tokens {
                crate::avx2::prefetch_row::<256>(keys(token + 4), begin);
            }
            let key = &keys(token)[begin..begin + width];
            for h in 0..group {
                if token >= length(h) {
                    continue;
                }
                let q = &queries[offset + h * step];
                let i = h * tokens + token;
                let dot = rounded(super::super::projection::dot_widened_bf16(key, q))?;
                if !CACHED {
                    dots[i] = dot;
                }
                scores[i] = if CACHED || token <= prior_tokens + row {
                    rounded(dot * 0.0625)?
                } else {
                    f32::NEG_INFINITY
                };
            }
        }
        for (i, (s, prob)) in scores
            .chunks_exact(tokens)
            .zip(p.chunks_exact_mut(tokens))
            .enumerate()
        {
            let n = length(i);
            super::super::transcendentals::softmax_row_into(source, &s[..n], &mut prob[..n])?;
            for value in &mut prob[..n] {
                *value = rounded(*value)?;
            }
        }
        let geometry = |i| super::super::pv::Bf16PvGeometry {
            query_rows: if CACHED { 1 } else { rows },
            contraction: length(i),
            output_width: width,
        };
        let value = |t: usize| {
            if t.is_multiple_of(128) {
                check_cancelled()?;
            }
            Ok(&values(t)[begin..begin + width])
        };
        let prob = |i: usize| &p[i * tokens..i * tokens + length(i)];
        use super::super::pv::{bf16_pv_f32_head, bf16_pv_f32_heads};
        match group {
            1 => bf16_pv_f32_head(source, p, geometry(0), out, value)?,
            2 => bf16_pv_f32_heads(
                source,
                std::array::from_fn::<_, 2, _>(prob),
                std::array::from_fn(geometry),
                out,
                value,
            )?,
            4 => bf16_pv_f32_heads(
                source,
                std::array::from_fn::<_, 4, _>(prob),
                std::array::from_fn(geometry),
                out,
                value,
            )?,
            8 => bf16_pv_f32_heads(
                source,
                std::array::from_fn::<_, 8, _>(prob),
                std::array::from_fn(geometry),
                out,
                value,
            )?,
            _ => unreachable!("checked attention group"),
        }
        for v in out {
            *v = rounded(*v)?;
        }
        Ok::<_, Error>(())
    };
    let workers = crate::runtime::current_workers();
    if CACHED {
        (
            scores.par_chunks_mut(tokens * rows),
            probabilities.par_chunks_mut(tokens * rows),
            context.par_chunks_mut(width * rows),
        )
            .into_par_iter()
            .enumerate()
            .try_for_each(|(i, (s, p, out))| attend(i, 0, &mut [], s, p, out))?;
        let mut ordered = vector(query.len())?;
        for row in 0..rows {
            for head in context.chunks_exact(rows * width) {
                ordered.extend_from_slice(&head[row * width..(row + 1) * width]);
            }
        }
        context = ordered;
    } else if rows == 1 && tokens >= 256 && workers > 1 {
        let group = if (query_heads / kv_heads).is_multiple_of(2) && query_heads / 2 >= workers {
            2
        } else {
            1
        };
        (
            dots.par_chunks_mut(tokens * group),
            scores.par_chunks_mut(tokens * group),
            probabilities.par_chunks_mut(tokens * group),
            context.par_chunks_mut(width * group),
        )
            .into_par_iter()
            .enumerate()
            .try_for_each(|(i, (d, s, p, out))| attend(i * group, 0, d, s, p, out))?;
    } else {
        for head in 0..query_heads {
            for row in 0..rows {
                let start = (head * rows + row) * tokens;
                let range = start..start + tokens;
                let offset = (row * query_heads + head) * width;
                attend(
                    head,
                    row,
                    &mut dots[range.clone()],
                    &mut scores[range.clone()],
                    &mut probabilities[range],
                    &mut context[offset..offset + width],
                )?;
            }
        }
    }
    check_cancelled()?;
    Ok(Completed {
        dots,
        scores,
        probabilities,
        context,
    })
}
