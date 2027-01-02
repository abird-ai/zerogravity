//! GGML-order FP32 attention on immutable KV slabs (provenance in source_f32).

#[cfg(target_arch = "x86_64")]
#[cfg_attr(not(test), allow(dead_code))]
mod packed;

use super::source_f32;
#[cfg(target_arch = "x86_64")]
use crate::avx2::prefetch_row;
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
    // A long single reader can use the same KV-head × key stripes as
    // prefill. Keep short reads local, without a work list.
    if region.keys.len() >= 512 && region.head_width >= 64 {
        let mut out = source_attention_qk_batch_retained(&[region], keys)?;
        return Ok(out.pop().expect("one validated QK output"));
    }
    region.compute_retained(keys, qk_dispatch)
}

/// Tile the visible key axis across workers. Within each tile all queries
/// share the key loads without sharing any reduction or causal tail.
pub fn source_attention_qk_batch_retained(
    rows: &[AttentionQkRegion<'_>],
    keys: &KvSlabs,
) -> Result<Vec<AttentionQkCompleted>> {
    AttentionQkRegion::compute_retained_batch(rows, keys, |rows| {
        let mut dots = AttentionScores::default();
        qk_rows(rows, 0, rows.first().map_or(0, |r| r.kv_heads), &mut dots)?;
        Ok(dots
            .rows
            .into_iter()
            .zip(rows)
            .map(|(dots, q)| {
                let scores = dots.iter().map(|x| x * q.scale).collect();
                AttentionQkCompleted { dots, scores }
            })
            .collect())
    })
}

#[cfg(target_arch = "x86_64")]
#[repr(align(64))]
struct Aligned<T>(T);

const QK_BLOCK: usize = 16;
const STAGED_COLUMNS: usize = 16;
// Split the key axis coarsely for scheduling, then keep one KV head's
// short block hot across every reader. Columns point into the final dots.
const KEY_STRIPE: usize = 256;

#[derive(Default)]
struct Column<'a> {
    query: &'a [f32],
    dots: &'a mut [f32],
}

/// Score storage for one dense attention plan. Only the allocation is
/// shared between batches; each reader gets its own exact causal prefix.
#[derive(Default)]
pub struct AttentionScores {
    tokens: usize,
    rows: Vec<Vec<f32>>,
}

impl AttentionScores {
    /// Reserve for the longest prefix from `GgmlBatch::attention_batches`.
    /// The default reserves only the visible prefix of each reader.
    pub fn new(tokens: usize) -> Self {
        Self {
            tokens,
            rows: Vec::new(),
        }
    }
}

// Both callers validate the exact retained prefixes before sharing loads.
fn qk_rows(
    rows: &[AttentionQkRegion<'_>],
    first_kv: usize,
    kv_heads: usize,
    dots: &mut AttentionScores,
) -> Result<()> {
    use rayon::prelude::*;
    let Some(&r) = rows.iter().max_by_key(|q| q.keys.len()) else {
        return Ok(());
    };
    if !rows.iter().all(|q| {
        q.head_width == r.head_width && q.query_heads == r.query_heads && q.kv_heads == r.kv_heads
    }) {
        return Err(crate::Error::Malformed(
            "inconsistent QK batch geometry".into(),
        ));
    }
    let group = r.query_heads / r.kv_heads;
    let heads = kv_heads * group;
    let stripes = r.keys.len().div_ceil(KEY_STRIPE);
    // Share adjacent halves of the same indirect key row once there
    // are enough stripes to feed the pool without splitting those heads.
    let span = if cfg!(target_arch = "x86_64")
        && rows.len() == 1
        && r.head_width == 256
        && group.is_multiple_of(2)
        && group < STAGED_COLUMNS
        && kv_heads.is_multiple_of(2)
        && stripes >= 2 * rayon::current_num_threads()
    {
        2
    } else {
        1
    };
    let mut work: Vec<_> = (0..kv_heads / span * stripes)
        .map(|_| Vec::with_capacity(span * group * rows.len()))
        .collect();
    dots.rows.resize_with(rows.len(), Vec::new);
    for (q, out) in rows.iter().zip(&mut dots.rows) {
        // Reserve once at the planned width. Geometric growth across
        // successive prefixes could otherwise exceed the score budget.
        let capacity = heads
            .checked_mul(dots.tokens.max(q.keys.len()))
            .ok_or_else(|| crate::Error::Limit("attention score extent overflow".into()))?;
        if capacity > out.capacity() {
            out.try_reserve_exact(capacity - out.len())
                .map_err(|_| crate::Error::Limit("attention score allocation failed".into()))?;
        }
        // Every stripe overwrites its entire visible prefix. The next KV
        // group can reuse the same allocation without clearing it.
        out.resize(heads * q.keys.len(), 0.);
        for (h, (query, dst)) in q
            .query
            .chunks_exact(r.head_width)
            .skip(first_kv * group)
            .zip(out.chunks_exact_mut(q.keys.len()))
            .enumerate()
        {
            let first = h / (span * group) * stripes;
            for (strip, dots) in work[first..].iter_mut().zip(dst.chunks_mut(KEY_STRIPE)) {
                strip.push(Column { query, dots });
            }
        }
    }
    crate::runtime::record_generic_rayon();
    // Short prefixes can have fewer KV stripes than workers. Split only
    // whole readers, keeping enough columns to amortize staging each key.
    let bands = if rows.len() > 1 {
        rayon::current_num_threads().div_ceil(work.len())
    } else {
        1
    };
    work.into_par_iter()
        .enumerate()
        .for_each(|(i, mut columns)| {
            let begin = (i % stripes) * KEY_STRIPE;
            let keys = &r.keys[begin..r.keys.len().min(begin + KEY_STRIPE)];
            let start = (first_kv + i / stripes * span) * r.head_width;
            if bands > 1 && columns.len() >= 2 * STAGED_COLUMNS {
                let readers = columns.len() / group;
                let chunk = readers.div_ceil(bands).max(STAGED_COLUMNS.div_ceil(group));
                columns.par_chunks_mut(chunk * group).for_each(|cols| {
                    let n = cols
                        .iter()
                        .step_by(group)
                        .map(|c| c.dots.len())
                        .max()
                        .unwrap();
                    qk_group(&keys[..n], start, group, span, cols);
                });
            } else {
                qk_group(keys, start, group, span, &mut columns);
            }
        });
    Ok(())
}

fn qk_dispatch(r: AttentionQkRegion<'_, impl AsRef<[f32]>>) -> AttentionQkCompleted {
    let mut dots = vec![0.; r.query_heads * r.keys.len()];
    let group = r.query_heads / r.kv_heads;
    let mut columns = r
        .query
        .chunks_exact(r.head_width)
        .zip(dots.chunks_exact_mut(r.keys.len()))
        .map(|(query, dots)| Column { query, dots });
    for h in 0..r.kv_heads {
        let mut siblings = columns.by_ref().take(group);
        while siblings.len() != 0 {
            let n = siblings.len().min(8);
            let mut tile: [_; 8] = std::array::from_fn(|_| siblings.next().unwrap_or_default());
            qk_group(r.keys, h * r.head_width, n, 1, &mut tile[..n]);
        }
    }
    let scores = dots.iter().map(|x| x * r.scale).collect();
    AttentionQkCompleted { dots, scores }
}

fn qk_group(
    keys: &[impl AsRef<[f32]>],
    start: usize,
    group: usize,
    span: usize,
    columns: &mut [Column<'_>],
) {
    debug_assert!(columns.len().is_multiple_of(group * span));
    #[cfg(target_arch = "x86_64")]
    if columns[0].query.len() >= 32 && source_f32::avx2_available() {
        // SAFETY: checked AVX2, FMA and this thread's FP controls once.
        return unsafe { qk_avx2(keys, start, group, span, columns) };
    }
    let width = columns[0].query.len();
    for (h, cols) in columns.chunks_mut(columns.len() / span).enumerate() {
        qk(keys, start + h * width, cols, |[q], k| {
            [source_f32::dot(q, k)]
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn qk_avx2(
    keys: &[impl AsRef<[f32]>],
    start: usize,
    group: usize,
    span: usize,
    columns: &mut [Column<'_>],
) {
    if !group.is_multiple_of(2) || columns[0].query.len() != 256 {
        return qk(keys, start, columns, |[q], k| [source_f32::dot_avx2(q, k)]);
    }
    let paired =
        |[a, b]: [&[f32]; 2], k: &[f32]| source_f32::dots_avx2([&a[..256], &b[..256]], &k[..256]);
    if columns.len() == group * span && group < STAGED_COLUMNS {
        // One reader: finish all sibling pairs while the key is hot.
        let mut next = keys.iter().skip(8);
        for (i, key) in keys.iter().enumerate() {
            if let Some(upcoming) = next.next() {
                use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                let row = upcoming.as_ref();
                for h in 0..span {
                    prefetch_row::<256>(row, start + h * 256);
                }
                // A misaligned span ends one cache line beyond the fixed-stride hints.
                let last = &row[start + span * 256 - 1];
                _mm_prefetch(std::ptr::from_ref(last).cast(), _MM_HINT_T0);
            }
            for (h, cols) in columns.chunks_exact_mut(group).enumerate() {
                qk_block(std::slice::from_ref(key), start + h * 256, i, cols, &paired);
            }
        }
        return;
    }
    if columns.len() < STAGED_COLUMNS {
        return qk(keys, start, columns, paired);
    }
    // Amortize the gather over at least eight pairs. Reuse one 16 KiB
    // block per worker stripe, copying cache lines rather than calling
    // memcpy for each head. No change to the retained KV layout.
    let wide = is_x86_feature_detected!("avx512f");
    let mut panel = Aligned([[0.; 256]; QK_BLOCK]);
    for (block, keys) in keys.chunks(QK_BLOCK).enumerate() {
        for (x, k) in panel.0.iter_mut().zip(keys) {
            let k = &k.as_ref()[start..start + 256];
            for (dst, src) in x
                .as_chunks_mut::<16>()
                .0
                .iter_mut()
                .zip(k.as_chunks::<16>().0)
            {
                *dst = *src;
            }
        }
        let staged = &panel.0[..keys.len()];
        let first = block * QK_BLOCK;
        if wide {
            // SAFETY: AVX-512F checked above; each pair shares a causal extent.
            unsafe { qk_panel(staged, first, columns, &paired) };
        } else {
            qk_block(staged, 0, first, columns, &paired);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
fn qk_panel(
    keys: &[[f32; 256]],
    first: usize,
    columns: &mut [Column<'_>],
    paired: &impl Fn([&[f32]; 2], &[f32]) -> [f32; 2],
) {
    let (quads, rest) = columns.as_chunks_mut::<4>();
    let visible = |c: &Column<'_>| c.dots.len().saturating_sub(first).min(keys.len());
    for cols in quads {
        // A quartet can straddle two readers. Share full panels, but
        // return to independent pairs wherever their causal tails differ.
        let n = visible(&cols[0]);
        if n != visible(&cols[2]) {
            qk_block(keys, 0, first, cols, paired);
            continue;
        }
        if n == 0 {
            continue;
        }
        let queries = cols.each_ref().map(|c| c.query.first_chunk().unwrap());
        let mut dst = cols
            .each_mut()
            .map(|c| c.dots[first..first + n].as_chunks_mut::<2>());
        let (pairs, tail) = keys[..n].as_chunks::<2>();
        for (j, pair) in pairs.iter().enumerate() {
            let dots = source_f32::wide::dots(queries, pair);
            for ((pairs, _), dot) in dst.iter_mut().zip(dots) {
                pairs[j] = dot;
            }
        }
        if let Some(last) = tail.first() {
            let dots = source_f32::wide::dots(queries, std::array::from_ref(last));
            for ((_, tail), [dot]) in dst.into_iter().zip(dots) {
                tail[0] = dot;
            }
        }
    }
    if !rest.is_empty() {
        qk_block(keys, 0, first, rest, paired);
    }
}

#[inline(always)]
fn qk<const N: usize>(
    keys: &[impl AsRef<[f32]>],
    start: usize,
    columns: &mut [Column<'_>],
    dot: impl Fn([&[f32]; N], &[f32]) -> [f32; N],
) {
    for (block, keys) in keys.chunks(QK_BLOCK).enumerate() {
        qk_block(keys, start, block * QK_BLOCK, columns, &dot);
    }
}

#[inline(always)]
fn qk_block<const N: usize>(
    keys: &[impl AsRef<[f32]>],
    start: usize,
    first: usize,
    columns: &mut [Column<'_>],
    dot: &impl Fn([&[f32]; N], &[f32]) -> [f32; N],
) {
    let width = columns[0].query.len();
    // Only siblings from the same reader are paired, so their causal extents agree.
    for cols in columns.as_chunks_mut::<N>().0 {
        let queries = cols.each_ref().map(|c| c.query);
        let n = cols[0].dots.len().saturating_sub(first).min(keys.len());
        for (j, key) in keys[..n].iter().enumerate() {
            let dots = dot(queries, &key.as_ref()[start..start + width]);
            for (c, x) in cols.iter_mut().zip(dots) {
                c.dots[first + j] = x;
            }
        }
    }
}

/// Original source padded softmax, returning complete auditable intermediates.
pub fn source_attention_softmax(
    r: AttentionSoftmaxRegion<'_>,
) -> Result<AttentionSoftmaxCompleted> {
    attention_softmax(r, None)
}

/// Missing scores contribute zero in their original eight-lane group.
/// Do not shift later scores or allocate for the full history.
pub fn source_attention_softmax_at(
    r: AttentionSoftmaxRegion<'_>,
    positions: &[usize],
) -> Result<AttentionSoftmaxCompleted> {
    check_positions(positions, r.width)?;
    attention_softmax(r, Some(positions))
}

fn attention_softmax(
    r: AttentionSoftmaxRegion<'_>,
    positions: Option<&[usize]>,
) -> Result<AttentionSoftmaxCompleted> {
    #[cfg(target_arch = "x86_64")]
    if r.scores.len() >= 32 * 1024
        && r.heads > 1
        && crate::runtime::current_workers() > 1
        && source_f32::avx2_available()
    {
        r.validate()?;
        if let Some(ready) = softmax_heads(r, positions) {
            ready.validate(r)?;
            return Ok(ready);
        }
    }
    softmax(r, |row, out| {
        let begin = out.len();
        let sum = super::ggml_source_exp_sum::<true>(row, out);
        positions.map_or(sum, |p| masked_sum(&out[begin..], p))
    })
}

// Max and exponentiation are independent of the mask. Only the denominator
// needs the original column numbers, grouped before the FP64 accumulation.
fn masked_sum(exp: &[f32], positions: &[usize]) -> f64 {
    let mut sum = 0.;
    let mut first = 0;
    for group in positions.chunk_by(|a, b| a / 8 == b / 8) {
        let mut lanes = [0.; 8];
        for (&p, &e) in group.iter().zip(&exp[first..]) {
            lanes[p % 8] = e;
        }
        sum += super::exp_sum8(lanes);
        first += group.len();
    }
    sum
}

// Split complete rows only. A worker with unsuitable FP controls leaves
// the private planes unpublished; the caller retries the serial path.
#[cfg(target_arch = "x86_64")]
fn softmax_heads(
    r: AttentionSoftmaxRegion<'_>,
    positions: Option<&[usize]>,
) -> Option<AttentionSoftmaxCompleted> {
    use rayon::prelude::*;
    let n = r.scores.len();
    let mut ready = AttentionSoftmaxCompleted {
        exponentials: Vec::with_capacity(n),
        probabilities: Vec::with_capacity(n),
        sums: vec![0.; r.heads],
        reciprocals: vec![0.; r.heads],
        inverse: vec![0.; r.heads],
    };
    let heads = (
        r.scores.par_chunks(r.width),
        ready.exponentials.spare_capacity_mut()[..n].par_chunks_mut(r.width),
        ready.probabilities.spare_capacity_mut()[..n].par_chunks_mut(r.width),
        &mut ready.sums,
        &mut ready.reciprocals,
        &mut ready.inverse,
    )
        .into_par_iter();
    assert_eq!(heads.len(), n.div_ceil(r.width));
    heads.try_for_each(|(row, exp, prob, sum, reciprocal, inv)| {
        if !source_f32::avx2_available() {
            return None;
        }
        let (blocks, tail) = row.as_chunks::<8>();
        let mut written = 0;
        let emit = |values: &[f32]| {
            let end = written + values.len();
            exp[written..end].write_copy_of_slice(values);
            written = end;
        };
        // SAFETY: AVX2/FMA and FP controls checked on this worker.
        let compact = unsafe { source_f32::exp_sum_avx2::<true>(blocks, tail, emit) };
        assert_eq!(written, exp.len());
        assert_eq!(prob.len(), exp.len());
        // SAFETY: emit initialized the full row, in order.
        let exp = unsafe { exp.assume_init_ref() };
        *sum = positions.map_or(compact, |p| masked_sum(exp, p));
        (*reciprocal, *inv) = normalizer(*sum).ok()?;
        for (dst, &e) in prob.iter_mut().zip(exp) {
            dst.write(e * *inv);
        }
        Some(())
    })?;
    // SAFETY: the iterator covered both n-element planes. Every worker
    // initialized its complete exponential and probability rows.
    unsafe {
        ready.exponentials.set_len(n);
        ready.probabilities.set_len(n);
    }
    Some(ready)
}

fn check_positions(positions: &[usize], width: usize) -> Result<()> {
    super::check(
        positions.len() == width && positions.windows(2).all(|p| p[0] < p[1]),
        "attention positions must be strictly increasing and match selected columns",
    )
}

fn check_value_positions(
    region: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: &[usize],
) -> Result<()> {
    check_positions(positions, region.values.len())?;
    super::check(
        positions.last().is_some_and(|&p| p < region.padded_tokens),
        "selected KV outside attention extent",
    )
}

fn normalizer(sum: f64) -> Result<(f64, f32)> {
    let reciprocal = 1.0f64 / sum;
    let inv = reciprocal as f32;
    if !sum.is_finite() || sum < 1. || inv <= 0. {
        return Err(crate::Error::State(
            "invalid source softmax normalizer".into(),
        ));
    }
    Ok((reciprocal, inv))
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
        let (reciprocal, inv) = normalizer(sum)?;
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

// This private path needs only probabilities. Reuse each complete head
// for scores and then weights, preserving the source reduction and mask.
fn normalize_for_value<'a>(
    q: AttentionQkRegion<'a>,
    scores: &'a mut [f32],
    values: &'a KvSlabs,
    pad_to: usize,
    kv_heads: usize,
    exp: &mut Vec<f32>,
) -> Result<AttentionValueRegion<'a>> {
    let n = q.keys.len();
    let heads = q.query_heads / q.kv_heads * kv_heads;
    for x in &mut *scores {
        *x *= q.scale;
    }
    // A positive finite scale cannot hide a nonfinite dot.
    AttentionSoftmaxRegion {
        source_identity: q.source_identity,
        operation: q.operation,
        scores,
        heads,
        width: n,
    }
    .validate()?;
    for head in scores.chunks_exact_mut(n) {
        exp.clear();
        let sum = super::ggml_source_exp_sum::<true>(head, exp);
        let (_, inv) = normalizer(sum)?;
        for (dst, &e) in head.iter_mut().zip(exp.iter()) {
            *dst = e * inv;
        }
    }
    Ok(AttentionValueRegion {
        source_identity: q.source_identity,
        operation: q.operation,
        probabilities: scores,
        values: values
            .get(..n)
            .ok_or_else(|| crate::Error::State("missing causal values".into()))?,
        head_width: q.head_width,
        query_heads: heads,
        kv_heads,
        padded_tokens: n
            .checked_next_multiple_of(pad_to)
            .ok_or_else(|| crate::Error::Limit("attention padding overflow".into()))?,
    })
}

/// Multiply each query head's probabilities by its grouped value head.
/// Slabs and probabilities must be in the same order, dense or selected.
pub fn source_attention_value(
    region: AttentionValueRegion<'_, impl AsRef<[f32]> + Sync>,
) -> Result<Vec<f32>> {
    super::GgmlBatch::Vector.attention_value(region)
}

// Distribute pairs over the fewest passes. Give each pass the same number
// of full worker waves, then fill as few partial waves as the cap allows.
fn reader_batches(rows: usize, capacity: usize, workers: usize) -> impl Iterator<Item = usize> {
    let pairs = rows.div_ceil(2);
    let batches = pairs.div_ceil(capacity);
    let small = pairs / batches;
    // With less than one wave per pass, balance the pairs themselves.
    let wave = if workers <= small { workers } else { 1 };
    let base = small / wave * wave;
    let extra = pairs - base * batches;
    let step = wave.min(capacity - base);
    (0..batches).map(move |i| {
        let count = base + extra.saturating_sub(i * step).min(step);
        let odd_tail = i + 1 == batches && !rows.is_multiple_of(2);
        2 * count - usize::from(odd_tail)
    })
}

impl super::GgmlBatch {
    /// llamafile SGEMM uses one FMA register per result; vec_dot uses four.
    pub fn attention_value(
        self,
        region: AttentionValueRegion<'_, impl AsRef<[f32]> + Sync>,
    ) -> Result<Vec<f32>> {
        region.compute(|r| self.whole_value(r, None))
    }

    /// Same dense kernel over the exact finite rows retained by the caller.
    pub fn attention_value_retained(
        self,
        region: AttentionValueRegion<'_>,
        values: &KvSlabs,
    ) -> Result<Vec<f32>> {
        region.compute_retained(values, |r| self.whole_value(r, None))
    }

    fn whole_value(
        self,
        r: AttentionValueRegion<'_, impl AsRef<[f32]> + Sync>,
        positions: Option<&[usize]>,
    ) -> Vec<f32> {
        #[cfg(target_arch = "x86_64")]
        if (self.is_vector() || crate::runtime::current_workers() > 1)
            && let Some(out) = parallel_groups(r, positions, self.is_vector())
        {
            return out;
        }
        self.value_dispatch(r, positions, 0)
    }

    /// (Readers, KV heads per pass) for each balanced causal batch.
    /// QK views die before softmax, which shares one head of scratch per pair.
    /// Budget both against the longest prefix. None if a pair cannot fit.
    pub fn attention_batches(
        heads: usize,
        kv_heads: usize,
        tokens: usize,
        rows: usize,
        limit: usize,
        bytes: usize,
    ) -> Option<impl Iterator<Item = (usize, usize)>> {
        if heads == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) || tokens == 0 || rows < 2
        {
            return None;
        }
        let head = tokens.checked_mul(size_of::<f32>())?;
        let capacity = |heads: usize| {
            let columns = heads.checked_mul(2)?;
            let views = tokens
                .div_ceil(KEY_STRIPE)
                .checked_mul(columns)?
                .checked_mul(size_of::<Column>() + size_of::<Vec<Column>>())?;
            let pair = head.checked_mul(columns)?.checked_add(views.max(head))?;
            Some((bytes / pair).min(limit / 2))
        };
        let pairs = rows.div_ceil(2);
        let full = capacity(heads)?;
        let single = capacity(heads / kv_heads)?;
        // Split the score plane only when it lets more readers share keys.
        let (capacity, kv_tile) = if single > full && full < pairs {
            (single, 1)
        } else {
            (full, kv_heads)
        };
        if capacity == 0 {
            return None;
        }

        // Multiple KV groups already split work.
        let workers = if kv_tile == 1 {
            crate::runtime::current_workers()
        } else {
            1
        };
        Some(reader_batches(rows, capacity, workers).map(move |n| (n, kv_tile)))
    }

    /// Dense causal attention over a shared immutable history. The caller
    /// bounds live queries and supplies the source's masked reduction extent.
    pub fn attention_batch_retained(
        self,
        rows: &[AttentionQkRegion<'_>],
        keys: &KvSlabs,
        values: &KvSlabs,
        pad_to: usize,
        kv_tile: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let mut scores = AttentionScores::default();
        self.attention_batch_retained_in(rows, keys, values, pad_to, kv_tile, &mut scores)
    }

    /// As `attention_batch_retained`, reusing score rows across the plan.
    pub fn attention_batch_retained_in(
        self,
        rows: &[AttentionQkRegion<'_>],
        keys: &KvSlabs,
        values: &KvSlabs,
        pad_to: usize,
        kv_tile: usize,
        scores: &mut AttentionScores,
    ) -> Result<Vec<Vec<f32>>> {
        use rayon::prelude::*;
        super::check(
            pad_to != 0 && pad_to.is_multiple_of(32),
            "invalid attention padding",
        )?;
        for row in rows {
            row.validate_retained(keys)?;
        }
        let Some(r) = rows.first() else {
            return Ok(Vec::new());
        };
        super::check(
            kv_tile != 0 && r.kv_heads.is_multiple_of(kv_tile),
            "invalid attention KV tile",
        )?;
        let width = rows.iter().map(|q| q.keys.len()).max().unwrap_or(0);
        // A single KV group leaves no group axis to split across workers.
        // Four readers share each panel and can split the channel axis.
        let readers = if matches!(self, Self::Matrix | Self::Tiled)
            && kv_tile == 1
            && r.query_heads / r.kv_heads == 4
            && r.head_width == 256
            && width >= 512
            && cfg!(target_arch = "x86_64")
        {
            4
        } else {
            2
        };
        let mut out = vec![Vec::new(); rows.len()];
        for first_kv in (0..r.kv_heads).step_by(kv_tile) {
            qk_rows(rows, first_kv, kv_tile, scores)?;
            let window = (kv_tile != r.kv_heads).then_some((first_kv, r.kv_heads));
            // With one group per worker the second strip usually waits
            // for the first. Otherwise leave strips available to steal.
            #[cfg(target_arch = "x86_64")]
            let whole =
                readers == 4 && rows.len().div_ceil(readers) == rayon::current_num_threads();
            // Consume the score plane before staging the next group.
            (
                rows.par_chunks(readers),
                scores.rows.par_chunks_mut(readers),
                out.par_chunks_mut(readers),
            )
                .into_par_iter()
                .try_for_each_init(
                    || Vec::with_capacity(width),
                    |exp, (queries, dots, dst)| -> Result<()> {
                        let mut regions = queries.iter().zip(dots).map(|(&q, scores)| {
                            normalize_for_value(q, scores, values, pad_to, kv_tile, exp)
                        });
                        let mut outputs = dst.iter_mut();
                        let mut append = |part: Vec<f32>| {
                            let dst = outputs.next().unwrap();
                            if window.is_none() {
                                *dst = part;
                            } else {
                                if first_kv == 0 {
                                    dst.reserve_exact(r.query.len());
                                }
                                dst.extend_from_slice(&part);
                            }
                        };
                        #[cfg(target_arch = "x86_64")]
                        if regions.len() == 4 {
                            let [a, b, c, d] = std::array::from_fn(|_| regions.next().unwrap());
                            let parts = AttentionValueRegion::compute_retained_window(
                                [a?, b?, c?, d?],
                                values,
                                window,
                                |rows| {
                                    shared_channels(rows, first_kv, whole).unwrap_or_else(|| {
                                        rows.map(|r| self.value_dispatch(r, None, first_kv))
                                    })
                                },
                            )?;
                            parts.into_iter().for_each(append);
                            return Ok(());
                        }
                        while let Some(first) = regions.next() {
                            if let Some(second) = regions.next() {
                                let pair = self.value_pair([first?, second?], values, window)?;
                                pair.into_iter().for_each(&mut append);
                            } else {
                                let [a] = AttentionValueRegion::compute_retained_window(
                                    [first?],
                                    values,
                                    window,
                                    |[a]| [self.value_dispatch(a, None, first_kv)],
                                )?;
                                append(a);
                            }
                        }
                        Ok(())
                    },
                )?;
        }
        Ok(out)
    }

    /// Share the common causal prefix, never a later row's probability or tail.
    pub fn attention_value_pair_retained(
        self,
        pair: [AttentionValueRegion<'_>; 2],
        values: &KvSlabs,
    ) -> Result<[Vec<f32>; 2]> {
        self.value_pair(pair, values, None)
    }

    fn value_pair(
        self,
        pair: [AttentionValueRegion<'_>; 2],
        values: &KvSlabs,
        window: Option<(usize, usize)>,
    ) -> Result<[Vec<f32>; 2]> {
        let first = window.map_or(0, |w| w.0);
        AttentionValueRegion::compute_retained_window(pair, values, window, |rows| {
            #[cfg(target_arch = "x86_64")]
            {
                let [a, b] = rows;
                if matches!(self, Self::Matrix | Self::Tiled)
                    && a.head_width == b.head_width
                    && a.query_heads == b.query_heads
                    && a.kv_heads == b.kv_heads
                    && a.padded_tokens == b.padded_tokens
                    && a.values.len() + 1 == b.values.len()
                    && grouped_shape(a, 2, 64)
                    && source_f32::avx2_available()
                {
                    let group = a.query_heads / a.kv_heads;
                    let paired = if group.is_multiple_of(4) {
                        paired_groups::<8>(rows, first)
                    } else if group.is_multiple_of(3) && is_x86_feature_detected!("avx512f") {
                        // Two scans per six siblings instead of three.
                        paired_groups::<6>(rows, first)
                    } else {
                        paired_groups::<4>(rows, first)
                    };
                    if let Some(out) = paired {
                        return out;
                    }
                }
            }
            rows.map(|r| self.value_dispatch(r, None, first))
        })
    }

    /// Preserve dense-mask lanes while borrowing only selected KV slabs.
    pub fn attention_value_at(
        self,
        region: AttentionValueRegion<'_, impl AsRef<[f32]>>,
        positions: &[usize],
    ) -> Result<Vec<f32>> {
        check_value_positions(region, positions)?;
        region.compute(|r| self.value_dispatch(r, Some(positions), 0))
    }

    /// As above, using the exact immutable selection rather than raw rows.
    pub fn attention_value_at_retained(
        self,
        region: AttentionValueRegion<'_>,
        values: &KvSlabs,
        positions: &[usize],
    ) -> Result<Vec<f32>> {
        check_value_positions(region, positions)?;
        region.compute_retained(values, |r| self.whole_value(r, Some(positions)))
    }

    fn value_dispatch(
        self,
        region: AttentionValueRegion<'_, impl AsRef<[f32]>>,
        positions: Option<&[usize]>,
        first_kv: usize,
    ) -> Vec<f32> {
        match self {
            Self::Reference | Self::Vector => attention_value::<32>(region, positions, first_kv),
            Self::Matrix | Self::Tiled => attention_value::<8>(region, positions, first_kv),
        }
    }
}

fn attention_value<const LANES: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: Option<&[usize]>,
    first_kv: usize,
) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if r.head_width >= 16 && source_f32::avx2_available() {
        // SAFETY: checked AVX2, FMA and the thread's FP controls.
        // Read more of each slab per visit, keeping the sums in L1.
        return unsafe {
            if LANES == 8 && positions.is_none() && grouped_shape(r, 2, 64) {
                if (r.query_heads / r.kv_heads).is_multiple_of(4) {
                    values_grouped_avx2::<4>(r, first_kv)
                } else {
                    values_grouped_avx2::<2>(r, first_kv)
                }
            } else if r.head_width >= 64 && r.head_width % 64 < 16 {
                values_avx2::<64, LANES>(r, positions, first_kv)
            } else {
                values_avx2::<16, LANES>(r, positions, first_kv)
            }
        };
    }
    values::<1, LANES>(r, positions, first_kv, scalar)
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
    first_kv: usize,
) -> Vec<f32> {
    values::<C, LANES>(region, positions, first_kv, |sums, row, probability| {
        accumulate_avx2([sums], row, [probability]);
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn accumulate_avx2<const C: usize, const HEADS: usize>(
    sums: [&mut [f32; C]; HEADS],
    row: &[f32; C],
    probabilities: [f32; HEADS],
) {
    accumulate_rows_avx2(sums, [row], [probabilities]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
fn accumulate_rows_avx2<const C: usize, const HEADS: usize, const ROWS: usize>(
    mut sums: [&mut [f32; C]; HEADS],
    rows: [&[f32; C]; ROWS],
    probabilities: [[f32; HEADS]; ROWS],
) {
    use std::arch::x86_64::*;
    let weights = probabilities.map(|ps| ps.map(|p| _mm256_set1_ps(p)));
    for i in 0..C / 8 {
        // SAFETY: each tile and each accumulator has C contiguous words.
        unsafe {
            let values = rows.map(|x| _mm256_loadu_ps(x.as_ptr().add(i * 8)));
            for (h, sum) in sums.iter_mut().enumerate() {
                let dst = sum.as_mut_ptr().add(i * 8);
                let mut acc = _mm256_loadu_ps(dst);
                for (x, w) in values.into_iter().zip(weights) {
                    acc = _mm256_fmadd_ps(x, w[h], acc);
                }
                _mm256_storeu_ps(dst, acc);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn grouped_shape(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    heads: usize,
    channels: usize,
) -> bool {
    r.values.len() >= 512
        && r.head_width.is_multiple_of(channels)
        && (r.query_heads / r.kv_heads).is_multiple_of(heads)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn values_grouped_avx2<const HEADS: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    first_kv: usize,
) -> Vec<f32> {
    let mut out = vec![0.; r.query_heads * r.head_width];
    for (i, dst) in out.chunks_exact_mut(HEADS * r.head_width).enumerate() {
        grouped_head::<1, HEADS>([r], first_kv, i * HEADS, [dst]);
    }
    out
}

// One reader, four siblings. Split channels, never the token reduction:
// each task owns all reduction lanes and shares every value load.
#[cfg(target_arch = "x86_64")]
fn parallel_groups(
    r: AttentionValueRegion<'_, impl AsRef<[f32]> + Sync>,
    positions: Option<&[usize]>,
    vector: bool,
) -> Option<Vec<f32>> {
    use rayon::prelude::*;
    const CHANNELS: usize = 128;
    if !grouped_shape(r, 4, CHANNELS) || !source_f32::avx2_available() {
        return None;
    }
    let mut out = vec![0.; r.query_heads * r.head_width];
    let group = r.query_heads / r.kv_heads;
    crate::runtime::record_generic_rayon();
    out.par_chunks_exact_mut(4 * r.head_width)
        .enumerate()
        .try_for_each(|(i, dst)| {
            let weights = group_weights::<1, 4>([r], 4 * i);
            let start = (4 * i / group) * r.head_width;
            let mut heads = dst.chunks_exact_mut(r.head_width);
            let [a, b, c, d] =
                std::array::from_fn(|_| heads.next().unwrap().par_chunks_exact_mut(CHANNELS));
            (a, b, c, d)
                .into_par_iter()
                .enumerate()
                .try_for_each(|(j, (a, b, c, d))| {
                    if !source_f32::avx2_available() {
                        return None;
                    }
                    // SAFETY: checked AVX2, FMA and FP controls on this worker.
                    let at = start + j * CHANNELS;
                    let tile = unsafe {
                        match (positions, vector) {
                            (None, true) => vector_tile::<CHANNELS>(r, weights, at),
                            (None, false) => dense_tile::<4, CHANNELS>(r, weights, at),
                            (Some(p), true) => selected_tile::<CHANNELS, 32>(r, p, weights, at),
                            (Some(p), false) => selected_tile::<CHANNELS, 8>(r, p, weights, at),
                        }
                    };
                    for (dst, src) in [a, b, c, d].into_iter().zip(&tile) {
                        dst.copy_from_slice(src);
                    }
                    Some(())
                })
        })?;
    Some(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn selected_tile<const C: usize, const LANES: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: &[usize],
    weights: [&[f32]; 4],
    start: usize,
) -> [[f32; C]; 4] {
    value_tile::<C, LANES, 4>(r, Some(positions), weights, start, |sums, row, ps| {
        accumulate_avx2(sums, row, ps);
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn vector_tile<const C: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    weights: [&[f32]; 4],
    start: usize,
) -> [[f32; C]; 4] {
    // Two successive visits to each lane share one accumulator load and store.
    // Independent lanes may interleave; each lane keeps its original FMA order.
    const LANES: usize = 32;
    let mut storage = Aligned([[[0.; C]; LANES]; 4]);
    let sums = &mut storage.0;
    let (pairs, tail) = r.values.as_chunks::<{ 2 * LANES }>();
    for (i, rows) in pairs.iter().enumerate() {
        let weights = weights.map(|h| &h.as_chunks::<{ 2 * LANES }>().0[i]);
        for lane in 0..LANES {
            let tokens = [lane, lane + LANES];
            let values = tokens.map(|p| rows[p].as_ref()[start..].first_chunk::<C>().unwrap());
            if lane + 4 < LANES {
                prefetch_row::<C>(rows[lane + 4].as_ref(), start);
                prefetch_row::<C>(rows[lane + LANES + 4].as_ref(), start);
            }
            accumulate_rows_avx2(
                sums.each_mut().map(|h| &mut h[lane]),
                values,
                tokens.map(|p| weights.map(|h| h[p])),
            );
        }
    }
    finish_dense_tile(r, weights, start, tail.len(), sums)
}

// Four adjacent queries, four siblings each. The 128 KiB of accumulators
// stay on one worker or split into independent 64 KiB channel strips.
#[cfg(target_arch = "x86_64")]
fn shared_channels(
    rows: [AttentionValueRegion<'_>; 4],
    first_kv: usize,
    whole: bool,
) -> Option<[Vec<f32>; 4]> {
    let last = rows[3];
    if !rows.iter().enumerate().all(|(i, r)| {
        r.values.len() == rows[0].values.len() + i && r.padded_tokens == last.padded_tokens
    }) {
        return None;
    }
    if whole {
        if !source_f32::avx2_available() {
            return None;
        }
        let mut out = rows.map(|r| vec![0.; r.query_heads * r.head_width]);
        // SAFETY: checked AVX2, FMA and FP controls on this worker.
        unsafe {
            grouped_head::<4, 16>(rows, first_kv, 0, out.each_mut().map(Vec::as_mut_slice));
        }
        return Some(out);
    }
    let weights = group_weights::<4, 16>(rows, 0);
    let half = |c| {
        if !source_f32::avx2_available() {
            return None;
        }
        // SAFETY: checked AVX2, FMA and FP controls on this worker.
        Some(unsafe { dense_tile::<16, 128>(last, weights, first_kv * last.head_width + c) })
    };
    let (lo, hi) = rayon::join(|| half(0), || half(128));
    let (lo, hi) = (lo?, hi?);
    Some(std::array::from_fn(|i| {
        let mut out = Vec::with_capacity(4 * last.head_width);
        for h in i * 4..i * 4 + 4 {
            out.extend_from_slice(&lo[h]);
            out.extend_from_slice(&hi[h]);
        }
        out
    }))
}

// Split independent KV groups too: pairing readers need not halve concurrency.
#[cfg(target_arch = "x86_64")]
fn paired_groups<const HEADS: usize>(
    rows: [AttentionValueRegion<'_>; 2],
    first_kv: usize,
) -> Option<[Vec<f32>; 2]> {
    use rayon::prelude::*;
    let r = rows[0];
    let siblings = HEADS / 2;
    let n = siblings * r.head_width;
    let [mut a, mut b] = rows.map(|_| vec![0.; r.query_heads * r.head_width]);
    crate::runtime::record_generic_rayon();
    a.par_chunks_exact_mut(n)
        .zip(b.par_chunks_exact_mut(n))
        .enumerate()
        .try_for_each(|(i, (x, y))| {
            if !source_f32::avx2_available() {
                return None;
            }
            // SAFETY: this worker supports AVX2 and FMA, both prefixes validated.
            unsafe {
                grouped_head::<2, HEADS>(rows, first_kv, i * siblings, [x, y]);
            }
            Some(())
        })?;
    Some([a, b])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn grouped_head<const ROWS: usize, const HEADS: usize>(
    rows: [AttentionValueRegion<'_, impl AsRef<[f32]>>; ROWS],
    first_kv: usize,
    h: usize,
    outputs: [&mut [f32]; ROWS],
) {
    const { assert!(HEADS.is_multiple_of(ROWS)) };
    if rows[0].head_width.is_multiple_of(256) {
        grouped_tiles::<ROWS, HEADS, 256>(rows, first_kv, h, outputs);
    } else {
        grouped_tiles::<ROWS, HEADS, 64>(rows, first_kv, h, outputs);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn grouped_tiles<const ROWS: usize, const HEADS: usize, const C: usize>(
    rows: [AttentionValueRegion<'_, impl AsRef<[f32]>>; ROWS],
    first_kv: usize,
    h: usize,
    outputs: [&mut [f32]; ROWS],
) {
    let siblings = HEADS / ROWS;
    let r = rows[ROWS - 1];
    let width = r.head_width;
    let group = r.query_heads / r.kv_heads;
    let weights = group_weights::<ROWS, HEADS>(rows, h);
    for c in (0..width).step_by(C) {
        let tiles = dense_tile::<HEADS, C>(r, weights, (first_kv + h / group) * width + c);
        for (j, tile) in tiles.iter().enumerate() {
            let start = (j % siblings) * width + c;
            outputs[j / siblings][start..start + C].copy_from_slice(tile);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn group_weights<'a, const ROWS: usize, const HEADS: usize>(
    rows: [AttentionValueRegion<'a, impl AsRef<[f32]>>; ROWS],
    h: usize,
) -> [&'a [f32]; HEADS] {
    let siblings = HEADS / ROWS;
    std::array::from_fn(|j| {
        let row = rows[j / siblings];
        let n = row.values.len();
        let start = (h + j % siblings) * n;
        &row.probabilities[start..start + n]
    })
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

// Share each value pair over a register bank without changing the eight token lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
fn panel_lane_wide<const HEADS: usize, const TOKENS: usize, const C: usize>(
    sums: &mut [&mut [f32; C]; HEADS],
    x: &[&[f32; C]; TOKENS],
    w: &[&[f32; TOKENS]; HEADS],
    lane: usize,
) {
    use source_f32::wide::{load, store};
    use std::arch::x86_64::{_mm512_fmadd_ps, _mm512_set1_ps};
    const { assert!(C.is_multiple_of(32)) };
    for c in (0..C / 16).step_by(2) {
        let mut partial = sums.each_ref().map(|h| {
            let row = h.as_chunks::<16>().0;
            [load(&row[c]), load(&row[c + 1])]
        });
        for t in (lane..TOKENS).step_by(8) {
            let row = x[t].as_chunks::<16>().0;
            let a = load(&row[c]);
            let b = load(&row[c + 1]);
            for ([lo, hi], weights) in partial.iter_mut().zip(w) {
                let p = _mm512_set1_ps(weights[t]);
                *lo = _mm512_fmadd_ps(a, p, *lo);
                *hi = _mm512_fmadd_ps(b, p, *hi);
            }
        }
        for (h, [lo, hi]) in sums.iter_mut().zip(partial) {
            let row = h.as_chunks_mut::<16>().0;
            store(&mut row[c], lo);
            store(&mut row[c + 1], hi);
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
    let mut storage = Aligned([[[0.; C]; 8]; HEADS]);
    let sums = &mut storage.0;
    let common = probabilities[0].len();
    let (panels, tail) = r.values[..common].as_chunks::<PANEL>();
    let wide = (HEADS == 6 || HEADS.is_multiple_of(8)) && is_x86_feature_detected!("avx512f");
    for (p, rows) in panels.iter().enumerate() {
        let x = rows
            .each_ref()
            .map(|row| row.as_ref()[start..].first_chunk::<C>().unwrap());
        let w = probabilities.map(|h| &h.as_chunks::<PANEL>().0[p]);
        for lane in 0..8 {
            // Fetch the next strided lane while this one still fits in L1.
            if C >= 128 && lane + 1 < 8 {
                for t in (lane + 1..PANEL).step_by(8) {
                    prefetch_row::<C>(x[t], 0);
                }
            }
            let mut lane_sums = sums.each_mut().map(|h| &mut h[lane]);
            if wide && HEADS == 6 {
                // SAFETY: checked AVX-512F on this worker.
                unsafe { panel_lane_wide(&mut lane_sums, &x, &w, lane) };
            } else if wide {
                for (hs, ps) in lane_sums
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(w.as_chunks::<8>().0)
                {
                    // SAFETY: checked AVX-512F on this worker.
                    unsafe { panel_lane_wide(hs, &x, ps, lane) };
                }
            } else if HEADS >= 8 {
                // Queries share the panel, not the register bank.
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
    finish_dense_tile(r, probabilities, start, tail.len(), sums)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
fn finish_dense_tile<const C: usize, const LANES: usize, const HEADS: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    probabilities: [&[f32]; HEADS],
    start: usize,
    tail: usize,
    sums: &mut [[[f32; C]; LANES]; HEADS],
) -> [[f32; C]; HEADS] {
    let common = probabilities[0].len();
    for p in common - tail..common {
        let row = r.values[p].as_ref()[start..].first_chunk::<C>().unwrap();
        accumulate_avx2(
            sums.each_mut().map(|h| &mut h[p % LANES]),
            row,
            probabilities.map(|h| h[p]),
        );
    }
    finish_tile(r, None, probabilities, start, common, sums)
}

#[inline(always)]
fn values<const C: usize, const LANES: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: Option<&[usize]>,
    first_kv: usize,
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
        let mut start = (first_kv + h / group) * r.head_width;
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
    mut update: impl FnMut([&mut [f32; C]; HEADS], &[f32; C], [f32; HEADS]),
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
    finish_tile(r, positions, probabilities, start, common, &mut sums)
}

#[inline(always)]
fn finish_tile<const C: usize, const LANES: usize, const HEADS: usize>(
    r: AttentionValueRegion<'_, impl AsRef<[f32]>>,
    positions: Option<&[usize]>,
    probabilities: [&[f32]; HEADS],
    start: usize,
    common: usize,
    sums: &mut [[[f32; C]; LANES]; HEADS],
) -> [[f32; C]; HEADS] {
    for (sum, weights) in sums.iter_mut().zip(probabilities) {
        // Each later query sees only its own remaining suffix.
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
    fn dense_softmax_preserves_each_head_and_padded_tail() {
        // Uneven worker split, partial last vector and mixed exp ranges.
        let (heads, width) = (5, 8199);
        let scores: Vec<_> = (0..heads * width)
            .map(|i| match i % 127 {
                0 => -f32::MAX,
                1 => -91.,
                _ => ((i * 31 % 251) as f32 - 125.) / 17.,
            })
            .collect();
        let r = AttentionSoftmaxRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "dense softmax",
            scores: &scores,
            heads,
            width,
        };
        let serial = source_attention_softmax(r).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let parallel = pool.install(|| source_attention_softmax(r)).unwrap();
        macro_rules! same_bits {
            ($field:ident) => {
                assert!(
                    parallel
                        .$field
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(serial.$field.iter().map(|x| x.to_bits()))
                );
            };
        }
        same_bits!(exponentials);
        same_bits!(sums);
        same_bits!(reciprocals);
        same_bits!(inverse);
        same_bits!(probabilities);
    }

    #[test]
    fn selected_softmax_preserves_absolute_lanes_across_heads() {
        let (heads, width) = (8, 4099);
        let positions: Vec<_> = (0..width).map(|i| i + 4 * (i / 12) + i / 173).collect();
        let extent = positions[width - 1] + 1;
        let mut dense = vec![-f32::MAX; heads * extent];
        let mut scores = Vec::new();
        for h in 0..heads {
            for &p in &positions {
                let x = ((p * 31 + h) % 251) as f32 / 17.;
                dense[h * extent + p] = x;
                scores.push(x);
            }
        }
        let r = AttentionSoftmaxRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "masked scores",
            scores: &scores,
            heads,
            width,
        };
        let expected = source_attention_softmax(AttentionSoftmaxRegion {
            scores: &dense,
            width: extent,
            ..r
        })
        .unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        for actual in [
            source_attention_softmax_at(r, &positions),
            pool.install(|| source_attention_softmax_at(r, &positions)),
        ] {
            let actual = actual.unwrap();
            assert_eq!(actual.sums, expected.sums);
            for (a, e) in [
                (&actual.exponentials, &expected.exponentials),
                (&actual.probabilities, &expected.probabilities),
            ] {
                assert!(
                    a.iter().map(|x| x.to_bits()).eq(e
                        .chunks_exact(extent)
                        .flat_map(|row| positions.iter().map(|&p| row[p].to_bits())))
                );
            }
        }
    }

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
        let values = KvSlabs::try_from_rows(values).unwrap();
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
            assert_eq!(
                batch
                    .attention_value_at_retained(pv, &values, &positions)
                    .unwrap(),
                y
            );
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
    fn dense_batches_balance_pairs_within_the_score_budget() {
        use crate::ops::GgmlBatch;
        let batches = |tokens, rows, limit, bytes| {
            GgmlBatch::attention_batches(8, 1, tokens, rows, limit, bytes)
                .map(|sizes| sizes.map(|(n, _)| n).collect::<Vec<_>>())
        };
        let bytes = 4 * 1024 * 1024;
        assert_eq!(
            reader_batches(127, 14, 4).collect::<Vec<_>>(),
            [28, 28, 24, 24, 23]
        );
        assert_eq!(batches(6144, 20, 32, bytes).unwrap(), [20]);
        assert_eq!(batches(16384, 11, 32, bytes).unwrap(), [6, 5]);
        assert_eq!(batches(8192, 11, 5, bytes).unwrap(), [4, 4, 3]);

        let tiles = |tokens| {
            GgmlBatch::attention_batches(8, 2, tokens, 128, 32, bytes)
                .unwrap()
                .collect::<Vec<_>>()
        };
        assert_eq!(tiles(2048), [(32, 2); 4]);
        // Outside a worker, sizing stays independent of the global pool.
        assert_eq!(tiles(8192), [(26, 1), (26, 1), (26, 1), (26, 1), (24, 1)]);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            assert_eq!(tiles(8192), [(28, 1), (28, 1), (24, 1), (24, 1), (24, 1)]);
            let long = tiles(16384);
            assert_eq!(long[..8], [(14, 1); 8]);
            assert_eq!(long[8..], [(8, 1); 2]);
        });

        // Stripe views dominate at one key, softmax dominates at 8K.
        let views = 16 * (size_of::<Column>() + size_of::<Vec<Column>>());
        assert!(batches(1, 2, 2, 16 * 4 + views - 1).is_none());
        assert_eq!(batches(1, 2, 2, 16 * 4 + views).unwrap(), [2]);
        assert!(batches(8192, 2, 2, 17 * 8192 * 4 - 1).is_none());
        assert!(batches(usize::MAX, 128, 32, usize::MAX).is_none());
    }

    #[test]
    fn dense_batch_preserves_each_prefix_across_kv_heads_and_an_odd_tail() {
        for width in [65, 128] {
            check_dense_batch(width, 4);
        }
        // Three key stripes suffice to pair KV heads on one worker.
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| check_dense_batch(256, 4));
        // Split short stripes into reader bands. With six siblings a
        // quartet spans readers and odd bands leave a final pair.
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| check_dense_batch(256, 6));
    }

    fn check_dense_batch(width: usize, siblings: usize) {
        use crate::ops::GgmlBatch;
        let mut rows = KvSlabs::default();
        for t in 0..577 {
            let mut row: Vec<_> = (0..2 * width)
                .map(|i| ((t * 7 + i * 13) % 47) as f32 / 23. - 1.)
                .collect();
            // Negative underflow distinguishes padded and unpadded lanes.
            row[0] = -f32::from_bits(1);
            rows.append(&row).unwrap();
        }
        let queries: Vec<_> = rows
            .iter()
            .take(siblings + 2)
            .flat_map(|x| x.iter().copied())
            .collect();
        // Four readers straddle a panel, then a pair crosses a padding
        // boundary. Later stripes exclude the short reader entirely.
        let regions = [574, 575, 576, 577, 512, 513, 255].map(|n| AttentionQkRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "dense attention",
            keys: &rows[..n],
            query: &queries[n % 256..][..2 * siblings * width],
            head_width: width,
            query_heads: 2 * siblings,
            kv_heads: 2,
            scale: 0.125,
        });
        let batch = GgmlBatch::Tiled;
        // Reuse the long readers' scores for a shorter, odd final batch.
        let mut scores = AttentionScores::new(rows.len());
        let got: Vec<_> = regions
            .chunks(siblings)
            .flat_map(|chunk| {
                batch
                    .attention_batch_retained_in(chunk, &rows, &rows, 256, 1, &mut scores)
                    .unwrap()
            })
            .collect();
        assert_eq!(got.len(), regions.len());
        let full = batch
            .attention_batch_retained(&regions, &rows, &rows, 256, 2)
            .unwrap();
        assert!(
            got.iter()
                .flatten()
                .map(|x| x.to_bits())
                .eq(full.iter().flatten().map(|x| x.to_bits()))
        );
        #[cfg(target_arch = "x86_64")]
        if width == 256 && siblings == 4 && source_f32::avx2_available() {
            let mut dots = AttentionScores::default();
            qk_rows(&regions[..4], 1, 1, &mut dots).unwrap();
            let mut exp = Vec::new();
            let mut readers = regions.iter().zip(&mut dots.rows).map(|(&r, scores)| {
                normalize_for_value(r, scores, &rows, 256, 1, &mut exp).unwrap()
            });
            let group = std::array::from_fn(|_| readers.next().unwrap());
            for whole in [false, true] {
                let parts = shared_channels(group, 1, whole).unwrap();
                for (part, expected) in parts.iter().zip(&full) {
                    assert!(
                        part.iter()
                            .map(|x| x.to_bits())
                            .eq(expected[4 * width..].iter().map(|x| x.to_bits()))
                    );
                }
            }
            let weights = group_weights::<4, 16>(group, 0);
            // SAFETY: checked AVX2 and FMA above.
            let strip = unsafe { packed::tile::<16, 64>(group[3], weights, width) };
            for (i, part) in strip.iter().enumerate() {
                let start = (4 + i % 4) * width;
                assert!(
                    part.iter()
                        .map(|x| x.to_bits())
                        .eq(full[i / 4][start..start + 64].iter().map(|x| x.to_bits()))
                );
            }
        }
        let shared = source_attention_qk_batch_retained(&regions, &rows).unwrap();
        for ((r, out), shared) in regions.into_iter().zip(got).zip(shared) {
            let qk = source_attention_qk(r).unwrap();
            let retained = source_attention_qk_retained(r, &rows).unwrap();
            if width == 256 && r.keys.len() == 513 {
                for (h, query) in r.query.chunks_exact(width).enumerate() {
                    let start = h / siblings * width;
                    for (j, key) in r.keys.iter().enumerate() {
                        let dot = source_f32::dot(query, &key[start..start + width]);
                        let i = h * r.keys.len() + j;
                        assert_eq!(retained.dots[i].to_bits(), dot.to_bits());
                        assert_eq!(retained.scores[i].to_bits(), (dot * r.scale).to_bits());
                    }
                }
            }
            for actual in [retained, shared] {
                assert!(
                    actual
                        .dots
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(qk.dots.iter().map(|x| x.to_bits()))
                );
            }
            let probabilities = source_attention_softmax(AttentionSoftmaxRegion {
                source_identity: r.source_identity,
                operation: r.operation,
                scores: &qk.scores,
                heads: r.query_heads,
                width: r.keys.len(),
            })
            .unwrap()
            .probabilities;
            let pv = AttentionValueRegion {
                source_identity: r.source_identity,
                operation: r.operation,
                probabilities: &probabilities,
                values: r.keys,
                head_width: r.head_width,
                query_heads: r.query_heads,
                kv_heads: r.kv_heads,
                padded_tokens: r.keys.len().next_multiple_of(256),
            };
            if width == 256 && siblings == 4 && r.keys.len() == 513 {
                let positions: Vec<_> = (0..513).map(|p| p + (p / 8) * 3).collect();
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap();
                for schedule in [batch, GgmlBatch::Vector] {
                    let serial = schedule.attention_value_at(pv, &positions).unwrap();
                    let grouped = pool
                        .install(|| schedule.attention_value_at_retained(pv, &rows, &positions))
                        .unwrap();
                    assert!(
                        serial
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(grouped.iter().map(|x| x.to_bits()))
                    );
                }
            }
            // The same retained slabs use a different reduction at decode.
            let decoded = GgmlBatch::Vector
                .attention_value_retained(pv, &rows)
                .unwrap();
            let views: Vec<&[f32]> = r.keys.iter().map(AsRef::as_ref).collect();
            let borrowed = source_attention_value(AttentionValueRegion {
                source_identity: pv.source_identity,
                operation: pv.operation,
                probabilities: pv.probabilities,
                values: &views,
                head_width: pv.head_width,
                query_heads: pv.query_heads,
                kv_heads: pv.kv_heads,
                padded_tokens: pv.padded_tokens,
            })
            .unwrap();
            assert!(
                borrowed
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(decoded.iter().map(|x| x.to_bits()))
            );
            for (actual, expected) in [
                (out, values::<1, 8>(pv, None, 0, scalar)),
                (decoded, values::<1, 32>(pv, None, 0, scalar)),
            ] {
                assert!(
                    actual
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(expected.iter().map(|x| x.to_bits()))
                );
            }
        }
        // The active head fits, but the full retained geometry does not.
        let mut narrow = KvSlabs::default();
        for row in rows.iter() {
            narrow.append(&row[..width]).unwrap();
        }
        for invalid in [&narrow, &KvSlabs::default()] {
            assert!(
                batch
                    .attention_batch_retained(&regions, &rows, invalid, 256, 1)
                    .is_err()
            );
        }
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
            let expected = values::<1, 32>(r, None, 0, scalar);
            assert!(
                actual
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let matrix = crate::ops::GgmlBatch::Matrix.attention_value(r).unwrap();
            assert_eq!(matrix, values::<1, 8>(r, None, 0, scalar));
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
                    let expected = source_attention_qk(region).unwrap();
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
                    let expected = values::<1, 8>(region, None, 0, scalar);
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
