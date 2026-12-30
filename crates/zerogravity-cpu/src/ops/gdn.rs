//! Source-order FP32 GDN; the caller owns tentative state.
use super::source_f32;
use crate::{
    Error, Result,
    accelerator::{
        GdnCoefficients, GdnConvCompleted, GdnRecurrentCompleted, validate_gdn_recurrent_heads,
        validate_gdn_recurrent_row, validate_gdn_state_values,
    },
};
use rayon::prelude::*;
use zerogravity_core::numerics::all_finite_f32;

/// Four-tap causal convolution and three-frame history update.
/// Multiplication and left-to-right addition order are part of the contract.
// Previous model helper: source_gdn_conv_step.
pub fn gdn_conv_step(
    activation: &[f32],
    weights: &[f32],
    history: &mut [f32],
    raw_output: &mut [f32],
) -> Result<()> {
    conv4_step(activation, weights, history, raw_output, sum4)
}

/// Compute a private, source-order four-tap step without copying the
/// three-frame history first. Only the shifted history and raw row escape.
pub fn gdn_conv_propose(
    activation: &[f32],
    weights: &[f32],
    history: &[f32],
) -> Result<GdnConvCompleted> {
    validate_conv4(activation, weights, history, activation.len())?;
    // The exact-size iterator lets unzip reserve both planes up front.
    let (raw, next): (Vec<_>, Vec<_>) = activation
        .iter()
        .zip(history.as_chunks::<3>().0)
        .zip(weights.as_chunks::<4>().0)
        .map(|((&v, c), taps)| (sum4(products(c, v, taps)), [c[1], c[2], v]))
        .unzip();
    validate_conv4_output(&raw)?;
    Ok(GdnConvCompleted {
        raw,
        history: next.into_flattened(),
    })
}

fn products(c: &[f32; 3], x: f32, w: &[f32; 4]) -> [f32; 4] {
    [c[0] * w[0], c[1] * w[1], c[2] * w[2], x * w[3]]
}

fn sum4(p: [f32; 4]) -> f32 {
    p[0] + p[1] + p[2] + p[3]
}

/// Four-tap convolution over a private proposal. After three steps all
/// history comes from the immutable input rows. Finish each row on its
/// worker; discard the proposal on error, as for recurrent heads.
pub fn gdn_conv_sequence<T: Send>(
    frames: &[&[f32]],
    weights: &[f32],
    history: &mut [f32],
    finish: impl Fn(usize, Vec<f32>) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let Some(&first) = frames.first() else {
        return Err(Error::Malformed("empty GDN convolution sequence".into()));
    };
    let width = first.len();
    if frames
        .iter()
        .any(|x| x.len() != width || !all_finite_f32(x))
    {
        return Err(Error::Malformed("invalid GDN convolution frame".into()));
    }
    // The first step also validates history, weights and geometry.
    let mut prefix = Vec::with_capacity(3);
    for frame in frames.iter().take(3) {
        let mut raw = vec![0.; width];
        gdn_conv_step(frame, weights, history, &mut raw)?;
        prefix.push(raw);
    }
    crate::runtime::record_generic_rayon();
    let outputs = prefix
        .into_par_iter()
        .map(Ok)
        .chain(frames.par_windows(4).map(|window| {
            let [a, b, c, x] = window else { unreachable!() };
            let mut raw = Vec::with_capacity(width);
            for (j, w) in weights.as_chunks::<4>().0.iter().enumerate() {
                raw.push(sum4([a[j] * w[0], b[j] * w[1], c[j] * w[2], x[j] * w[3]]));
            }
            if !all_finite_f32(&raw) {
                return Err(Error::Malformed(
                    "nonfinite GDN convolution source output".into(),
                ));
            }
            Ok(raw)
        }))
        .enumerate()
        .map(|(r, raw)| finish(r, raw?))
        .collect::<Result<Vec<_>>>()?;
    if frames.len() > 3 {
        let [a, b, c] = frames.last_chunk::<3>().unwrap();
        for (j, h) in history.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *h = [a[j], b[j], c[j]];
        }
    }
    Ok(outputs)
}

/// GGML im2col + single-output MUL_MAT with widened F16 taps.
/// The four scalar products round to F32 before the F64 tail sum.
pub fn ggml_f16_conv4_step(
    activation: &[f32],
    weights: &[f32],
    history: &mut [f32],
    raw_output: &mut [f32],
) -> Result<()> {
    conv4_step(activation, weights, history, raw_output, |p| {
        p.into_iter().map(f64::from).sum::<f64>() as f32
    })
}

fn validate_conv4(
    activation: &[f32],
    weights: &[f32],
    history: &[f32],
    output_len: usize,
) -> Result<()> {
    let channels = activation.len();
    if channels == 0
        || channels.checked_mul(3) != Some(history.len())
        || channels.checked_mul(4) != Some(weights.len())
        || output_len != channels
        || !all_finite_f32(activation)
        || !all_finite_f32(weights)
        || !all_finite_f32(history)
    {
        return Err(Error::Malformed(
            "GDN causal convolution source geometry/nonfinite input".into(),
        ));
    }
    Ok(())
}

fn conv4_step(
    activation: &[f32],
    weights: &[f32],
    history: &mut [f32],
    raw_output: &mut [f32],
    sum: impl Fn([f32; 4]) -> f32,
) -> Result<()> {
    validate_conv4(activation, weights, history, raw_output.len())?;
    for (((&x, w), c), out) in activation
        .iter()
        .zip(weights.as_chunks::<4>().0)
        .zip(history.as_chunks_mut::<3>().0)
        .zip(raw_output.iter_mut())
    {
        *out = sum(products(c, x, w));
        *c = [c[1], c[2], x];
    }
    validate_conv4_output(raw_output)
}

fn validate_conv4_output(raw_output: &[f32]) -> Result<()> {
    if !all_finite_f32(raw_output) {
        return Err(Error::Malformed(
            "nonfinite GDN convolution source output".into(),
        ));
    }
    Ok(())
}

/// Single-token source recurrence for one head. Each value column is a
/// contiguous key vector. The caller owns the private proposal and must
/// discard it on arithmetic failure.
pub fn source_gdn_recurrent_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    coeff: GdnCoefficients,
    output: &mut [f32],
) -> Result<()> {
    GdnRecurrentHeads::new(q.len(), q, k, v, &[coeff], state)?.step(output)
}

/// Borrowed, token-major inputs to one ordered GDN recurrence.
pub struct GdnRow<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub coefficients: &'a [GdnCoefficients],
}

/// Split a private bank by head once. Each head owns the same matrix for
/// every step; no worker barrier or new state scan between tokens. Output
/// is head-major, then token, then channel. Discard on arithmetic failure.
pub fn gdn_sequence(
    width: usize,
    rows: &[GdnRow<'_>],
    state: &mut [f32],
    output: &mut [f32],
) -> Result<()> {
    gdn_sequence_tiled(width, rows, state, output, width)
}

/// As `gdn_sequence`, limiting the working set per head to `columns` columns.
pub fn gdn_sequence_tiled(
    width: usize,
    rows: &[GdnRow<'_>],
    state: &mut [f32],
    output: &mut [f32],
    columns: usize,
) -> Result<()> {
    let (first, rest) = rows
        .split_first()
        .ok_or_else(|| Error::Malformed("empty GDN sequence".into()))?;
    validate_gdn_recurrent_heads(width, first.q, first.k, first.v, first.coefficients, state)?;
    if columns == 0 || first.v.len().checked_mul(rows.len()) != Some(output.len()) {
        return Err(Error::Malformed("GDN sequence output geometry".into()));
    }
    let columns = columns.min(width);
    for row in rest {
        validate_gdn_recurrent_row(width, row.q, row.k, row.v, row.coefficients, state.len())?;
    }
    crate::runtime::record_generic_rayon();
    state
        .par_chunks_exact_mut(width * width)
        .zip(output.par_chunks_exact_mut(width * rows.len()))
        .enumerate()
        .try_for_each(|(h, (matrix, out))| {
            // Keep independent columns hot across time. Each still sees
            // every step in order and the full Q/K dot.
            for (block, tile) in matrix.chunks_mut(columns * width).enumerate() {
                let first = block * columns;
                let last = first + tile.len() / width;
                let value = h * width;
                for (row, dst) in rows.iter().zip(out.chunks_exact_mut(width)) {
                    let key = value % row.q.len();
                    step_head::<true>(
                        tile,
                        &row.q[key..key + width],
                        &row.k[key..key + width],
                        &row.v[value + first..value + last],
                        row.coefficients[h],
                        &mut dst[first..last],
                    )?;
                }
            }
            check_recurrence(matrix)
        })
}

/// One token's independent value heads over a private state bank. The
/// exclusive borrow keeps the validated read set intact until execution.
pub struct GdnRecurrentHeads<'a> {
    width: usize,
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    coefficients: &'a [GdnCoefficients],
    state: &'a mut [f32],
}

#[derive(Clone, Copy)]
enum HeadOrder {
    Tiled,
    Grouped { values_per_key: usize },
}

impl<'a> GdnRecurrentHeads<'a> {
    /// By default value head h uses Q/K head h modulo the number of Q/K heads.
    pub fn new(
        width: usize,
        q: &'a [f32],
        k: &'a [f32],
        v: &'a [f32],
        coefficients: &'a [GdnCoefficients],
        state: &'a mut [f32],
    ) -> Result<Self> {
        validate_gdn_recurrent_heads(width, q, k, v, coefficients, state)?;
        Ok(Self {
            width,
            q,
            k,
            v,
            coefficients,
            state,
        })
    }

    /// Update in head order. Discard the private proposal on arithmetic failure.
    pub fn step(self, output: &mut [f32]) -> Result<()> {
        self.run::<false>(output, HeadOrder::Tiled)
    }

    /// As `step`, but each Q/K head serves a contiguous group of value heads.
    pub fn step_grouped(self, output: &mut [f32]) -> Result<()> {
        let values_per_key = self.v.len() / self.q.len();
        self.run::<false>(output, HeadOrder::Grouped { values_per_key })
    }

    /// Split independent matrices across Rayon workers. Opt in only when
    /// per-token scheduling pays off. The same discard rule applies as for step.
    pub fn par_step(self, output: &mut [f32]) -> Result<()> {
        self.run::<true>(output, HeadOrder::Tiled)
    }

    /// Decay the immutable prior straight into each worker's private
    /// matrix. Neither result escapes until every head succeeds.
    pub fn par_propose(
        width: usize,
        row: GdnRow<'_>,
        prior: &[f32],
    ) -> Result<GdnRecurrentCompleted> {
        Self::par_propose_with_prior_scan::<false>(width, row, prior)
    }

    /// Opt into splitting large input scans independently of the head updates.
    pub fn par_propose_with_prior_scan<const PARALLEL_PRIOR: bool>(
        width: usize,
        row: GdnRow<'_>,
        prior: &[f32],
    ) -> Result<GdnRecurrentCompleted> {
        validate_gdn_recurrent_row(width, row.q, row.k, row.v, row.coefficients, prior.len())?;
        // Finish the whole read check before allocating or writing the proposal.
        const CHUNK: usize = 32 * 1024; // 128 KiB
        if PARALLEL_PRIOR && prior.len() >= 2 * CHUNK && crate::runtime::current_workers() > 1 {
            prior
                .par_chunks(CHUNK)
                .try_for_each(validate_gdn_state_values)?;
        } else {
            validate_gdn_state_values(prior)?;
        }
        let plane = width * width;
        let mut state = Vec::with_capacity(prior.len());
        let mut output = vec![0.; row.v.len()];
        crate::runtime::record_generic_rayon();
        state.spare_capacity_mut()[..prior.len()]
            .par_chunks_mut(plane)
            .zip_eq(prior.par_chunks(plane))
            .zip_eq(output.par_chunks_mut(width))
            .enumerate()
            .try_for_each(|(h, ((dst, src), out))| {
                assert_eq!(dst.len(), src.len());
                #[cfg(target_arch = "x86_64")]
                if width == 128 && source_f32::avx2_available() {
                    // SAFETY: AVX2, FMA and FP controls checked on this worker.
                    return unsafe { row.propose_avx2(h, src, dst, out) };
                }
                let gain = row.coefficients[h].gain;
                for (slot, &x) in dst.iter_mut().zip(src) {
                    slot.write(x * gain);
                }
                // SAFETY: equal lengths; every slot was just initialized.
                let matrix = unsafe { dst.assume_init_mut() };
                row.update_head::<false>(h, matrix, out, HeadOrder::Tiled)
            })?;
        // SAFETY: zip_eq covered every spare slot in the requested prefix.
        // Each worker initialized its entire chunk before returning success.
        unsafe { state.set_len(prior.len()) };
        Ok(GdnRecurrentCompleted { state, output })
    }

    fn run<const PARALLEL: bool>(self, output: &mut [f32], order: HeadOrder) -> Result<()> {
        let Self {
            width,
            q,
            k,
            v,
            coefficients,
            state,
        } = self;
        if output.len() != v.len() {
            return Err(Error::Malformed("GDN recurrent output geometry".into()));
        }
        let row = GdnRow {
            q,
            k,
            v,
            coefficients,
        };
        let head = |(h, (matrix, out)): (usize, (&mut [f32], &mut [f32]))| {
            row.update_head::<true>(h, matrix, out, order)
        };
        let plane = width * width;
        if PARALLEL && coefficients.len() > 1 {
            crate::runtime::record_generic_rayon();
            state
                .par_chunks_exact_mut(plane)
                .zip(output.par_chunks_exact_mut(width))
                .enumerate()
                .try_for_each(head)
        } else {
            state
                .chunks_exact_mut(plane)
                .zip(output.chunks_exact_mut(width))
                .enumerate()
                .try_for_each(head)
        }
    }
}

impl GdnRow<'_> {
    fn head(&self, h: usize, width: usize, order: HeadOrder) -> (&[f32], &[f32], &[f32]) {
        let value = h * width;
        let key = match order {
            HeadOrder::Tiled => value % self.q.len(),
            HeadOrder::Grouped { values_per_key } => h / values_per_key * width,
        };
        (
            &self.q[key..key + width],
            &self.k[key..key + width],
            &self.v[value..value + width],
        )
    }

    // Keep one column local through both dots. Only the finished column
    // reaches the proposal, with no readback of the decayed head.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn propose_avx2(
        &self,
        h: usize,
        src: &[f32],
        dst: &mut [std::mem::MaybeUninit<f32>],
        out: &mut [f32],
    ) -> Result<()> {
        const WIDTH: usize = 128;
        let (q, k, v) = self.head(h, WIDTH, HeadOrder::Tiled);
        let coeff = self.coefficients[h];
        assert_eq!(dst.len(), WIDTH * WIDTH);
        assert_eq!(out.len(), WIDTH);
        let (prior, _) = src.as_chunks::<WIDTH>();
        for (j, slot) in dst.chunks_exact_mut(WIDTH).enumerate() {
            let mut col = prior[j];
            out[j] = column_avx2::<true>(&mut col, q, k, v[j], coeff);
            slot.write_copy_of_slice(&col);
        }
        check_recurrence(out)?;
        // SAFETY: exactly WIDTH full columns, all copied above.
        check_recurrence(unsafe { dst.assume_init_ref() })
    }

    fn update_head<const DECAY: bool>(
        &self,
        h: usize,
        matrix: &mut [f32],
        out: &mut [f32],
        order: HeadOrder,
    ) -> Result<()> {
        let (q, k, v) = self.head(h, out.len(), order);
        step_head::<DECAY>(matrix, q, k, v, self.coefficients[h], out)?;
        check_recurrence(matrix)
    }
}

fn step_head<const DECAY: bool>(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    coeff: GdnCoefficients,
    output: &mut [f32],
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if q.len() >= 32 && source_f32::avx2_available() {
        // SAFETY: AVX2, FMA and FP controls checked on the executing thread.
        return unsafe { step_avx2::<DECAY>(state, q, k, v, coeff, output) };
    }
    step::<DECAY>(state, q, k, v, coeff, output, source_f32::dot)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn step_avx2<const DECAY: bool>(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    coeff: GdnCoefficients,
    output: &mut [f32],
) -> Result<()> {
    if !q.len().is_multiple_of(32) {
        return step::<DECAY>(state, q, k, v, coeff, output, |a, b| {
            source_f32::dot_avx2(a, b)
        });
    }
    let update = |col: &mut [f32], value| column_avx2::<DECAY>(col, q, k, value, coeff);
    // Expose the full four-chunk column to the optimizer without changing
    // the recurrence or reduction tree for other widths.
    if q.len() == 128 && k.len() == 128 {
        if DECAY && is_x86_feature_detected!("avx512f") {
            // SAFETY: checked AVX2, FMA, AVX-512F and this worker's FP controls.
            return unsafe {
                step_wide(
                    state,
                    q.first_chunk().unwrap(),
                    k.first_chunk().unwrap(),
                    v,
                    coeff,
                    output,
                )
            };
        }
        step_columns(state, 128, v, output, update)
    } else {
        step_columns(state, q.len(), v, output, update)
    }
}

// A full column fits in eight registers. Keep the rounded decay live
// through prediction, then store only the final rank-one update.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,avx512f")]
fn step_wide(
    state: &mut [f32],
    q: &[f32; 128],
    k: &[f32; 128],
    v: &[f32],
    coeff: GdnCoefficients,
    output: &mut [f32],
) -> Result<()> {
    use source_f32::wide::{load, reduce, store};
    use std::arch::x86_64::*;
    let q = q.as_chunks::<16>().0;
    let k = k.as_chunks::<16>().0;
    let gain = _mm512_set1_ps(coeff.gain);
    step_columns(state, 128, v, output, |col, value| {
        let chunks = col.as_chunks_mut::<16>().0;
        let mut prediction = [_mm512_setzero_ps(); 2];
        let prior: [_; 8] = std::array::from_fn(|i| {
            let x = _mm512_mul_ps(load(&chunks[i]), gain);
            prediction[i % 2] = _mm512_fmadd_ps(x, load(&k[i]), prediction[i % 2]);
            x
        });
        let delta = _mm512_set1_ps((value - (reduce(prediction) + 0.0)) * coeff.beta);
        let mut sums = [_mm512_setzero_ps(); 2];
        for (i, x) in prior.into_iter().enumerate() {
            let updated = _mm512_fmadd_ps(load(&k[i]), delta, x);
            sums[i % 2] = _mm512_fmadd_ps(updated, load(&q[i]), sums[i % 2]);
            store(&mut chunks[i], updated);
        }
        (reduce(sums) + 0.0) * coeff.scale
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn column_avx2<const DECAY: bool>(
    col: &mut [f32],
    q: &[f32],
    k: &[f32],
    value: f32,
    coeff: GdnCoefficients,
) -> f32 {
    let prediction = if DECAY {
        update_dot_avx2::<true>(col, k, k, coeff.gain)
    } else {
        source_f32::dot_avx2(col, k) + 0.0
    };
    let delta = (value - prediction) * coeff.beta;
    update_dot_avx2::<false>(col, k, q, delta) * coeff.scale
}

// Consume each updated vector in the original four-register dot before
// storing it. Decay still rounds before the K dot, and rank-one update
// still rounds once before the Q dot.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
fn update_dot_avx2<const DECAY: bool>(col: &mut [f32], k: &[f32], rhs: &[f32], factor: f32) -> f32 {
    use std::arch::x86_64::*;
    debug_assert_eq!(col.len(), k.len());
    debug_assert_eq!(col.len(), rhs.len());
    debug_assert!(col.len().is_multiple_of(32));
    let factor = _mm256_set1_ps(factor);
    let mut sums = [_mm256_setzero_ps(); 4];
    for ((x, k), rhs) in col
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(k.as_chunks::<32>().0)
        .zip(rhs.as_chunks::<32>().0)
    {
        for (i, sum) in sums.iter_mut().enumerate() {
            // SAFETY: each 32-word chunk contains four unaligned vectors.
            unsafe {
                let offset = i * 8;
                let dst = x.as_mut_ptr().add(offset);
                let prior = _mm256_loadu_ps(dst);
                let updated = if DECAY {
                    _mm256_mul_ps(prior, factor)
                } else {
                    _mm256_fmadd_ps(_mm256_loadu_ps(k.as_ptr().add(offset)), factor, prior)
                };
                *sum = _mm256_fmadd_ps(updated, _mm256_loadu_ps(rhs.as_ptr().add(offset)), *sum);
                _mm256_storeu_ps(dst, updated);
            }
        }
    }
    // Preserve the empty scalar tail's +0 addition.
    source_f32::reduce_dot_avx2(sums) + 0.0
}

// GGML gated_delta_net (see source_f32 for provenance). Columns are
// independent: finish each in place, without a delta scratch vector.
#[inline(always)]
fn step<const DECAY: bool>(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    coeff: GdnCoefficients,
    output: &mut [f32],
    dot: impl Fn(&[f32], &[f32]) -> f32,
) -> Result<()> {
    // GDN adds an empty +0 tail. The generic dot's empty iterator sums to -0.
    let dot = |a: &[f32], b: &[f32]| {
        let sum = dot(a, b);
        if a.len().is_multiple_of(32) {
            sum + 0.0
        } else {
            sum
        }
    };
    step_columns(state, q.len(), v, output, |col, value| {
        if DECAY {
            for s in col.iter_mut() {
                *s *= coeff.gain;
            }
        }
        let delta = (value - dot(col, k)) * coeff.beta;
        for (s, &ki) in col.iter_mut().zip(k) {
            *s = ki.mul_add(delta, *s);
        }
        dot(col, q) * coeff.scale
    })
}

#[inline(always)]
fn step_columns(
    state: &mut [f32],
    width: usize,
    v: &[f32],
    output: &mut [f32],
    update: impl Fn(&mut [f32], f32) -> f32,
) -> Result<()> {
    for ((col, &value), out) in state.chunks_exact_mut(width).zip(v).zip(output.iter_mut()) {
        *out = update(col, value);
    }
    // The Q dot consumes every updated element, even at zero Q.
    // A nonfinite cell poisons that output. Check each step here and
    // scan the completed state once per head, not once per token.
    check_recurrence(output)
}

fn check_recurrence(values: &[f32]) -> Result<()> {
    if !all_finite_f32(values) {
        return Err(Error::Malformed(
            "nonfinite Gated DeltaNet recurrence".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurrence_keeps_single_rounding_and_the_scalar_tail() {
        check_rounding::<35>();
        check_rounding::<128>();
    }

    fn check_rounding<const D: usize>() {
        // The first column cancels the K dot, exposing a double round.
        // For width 35 the next would lose 1 with an FP32 tail sum.
        let [a, b, c] = [0xbbbcfe87, 0xbc11ad28, 0xbe674e13].map(f32::from_bits);
        let mut state = vec![0.; D * D];
        state[..2].fill(c);
        state[2 * D - 3..2 * D].copy_from_slice(&[16777216., 1., -16777216.]);
        let mut q = [0.; D];
        q[0] = 1.;
        q[32..].fill(1.);
        let mut k = [0.; D];
        k[..2].copy_from_slice(&[a, -a]);
        let mut v = [0.; D];
        v[0] = b;
        let coeff = GdnCoefficients {
            gain: 1.,
            beta: 1.,
            scale: 0.125,
        };
        let mut output = [0.; D];
        let mut prior = state.clone();
        v[D - 1] = f32::NAN;
        assert!(source_gdn_recurrent_step(&mut state, &q, &k, &v, coeff, &mut output).is_err());
        assert_eq!(state, prior);

        v[D - 1] = 0.;
        let proposal = GdnRecurrentHeads::par_propose(
            D,
            GdnRow {
                q: &q,
                k: &k,
                v: &v,
                coefficients: &[coeff],
            },
            &state,
        )
        .unwrap();
        let mut expected = [0.; D];
        step::<true>(
            &mut prior,
            &q,
            &k,
            &v,
            coeff,
            &mut expected,
            source_f32::dot,
        )
        .unwrap();
        source_gdn_recurrent_step(&mut state, &q, &k, &v, coeff, &mut output).unwrap();
        assert!(
            state
                .iter()
                .map(|x| x.to_bits())
                .eq(prior.iter().map(|x| x.to_bits()))
        );
        assert_eq!(output.map(f32::to_bits), expected.map(f32::to_bits));
        assert!(
            proposal
                .state
                .iter()
                .chain(&proposal.output)
                .map(|x| x.to_bits())
                .eq(state.iter().chain(&output).map(|x| x.to_bits()))
        );
        assert_eq!(state[0].to_bits(), 0xbe6740a1);
        if D == 35 {
            assert_eq!(output[1], 0.125);
            assert_eq!(
                source_f32::source_dot_f32(&state[D..2 * D], &q).unwrap(),
                1.
            );
        }
    }

    #[test]
    fn empty_gdn_dot_tail_adds_positive_zero() {
        let tiny = [f32::MIN_POSITIVE; 128];
        let v = [-0.; 128];
        let coeff = GdnCoefficients {
            gain: 1.,
            beta: 1.,
            scale: 1.,
        };
        let mut state = vec![-f32::MIN_POSITIVE; 128 * 128];
        state[0] = -0.;
        let mut scalar = state.clone();
        let mut output = [0.; 128];
        let mut expected = [0.; 128];
        step::<true>(
            &mut scalar,
            &tiny,
            &tiny,
            &v,
            coeff,
            &mut expected,
            source_f32::dot,
        )
        .unwrap();
        source_gdn_recurrent_step(&mut state, &tiny, &tiny, &v, coeff, &mut output).unwrap();
        // Prediction +0 leaves delta -0; the readout underflows to -0 before its tail.
        assert_eq!(scalar[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(expected.map(f32::to_bits), [0; 128]);
        assert_eq!(state[0].to_bits(), scalar[0].to_bits());
        assert_eq!(output.map(f32::to_bits), expected.map(f32::to_bits));
    }

    #[test]
    fn grouped_proposal_matches_in_place_with_distinct_decays() {
        let width = 128;
        let values = |len: usize, period: usize| {
            (0..len)
                .map(|i| (i % period) as f32 / period as f32 - 0.5)
                .collect::<Vec<_>>()
        };
        let q = values(2 * width, 17);
        let k = values(2 * width, 19);
        let v = values(4 * width, 13);
        let coefficients = [0.0, 0.83, 0.97, 1.0].map(|gain| GdnCoefficients {
            gain,
            beta: 0.41,
            scale: 0.125,
        });
        let row = GdnRow {
            q: &q,
            k: &k,
            v: &v,
            coefficients: &coefficients,
        };
        let mut state = values(v.len() * width, 23);
        let proposal = GdnRecurrentHeads::par_propose(width, row, &state).unwrap();
        let mut output = vec![0.; v.len()];
        GdnRecurrentHeads::new(width, &q, &k, &v, &coefficients, &mut state)
            .unwrap()
            .par_step(&mut output)
            .unwrap();
        assert!(
            proposal
                .state
                .iter()
                .chain(&proposal.output)
                .map(|x| x.to_bits())
                .eq(state.iter().chain(&output).map(|x| x.to_bits()))
        );
    }

    #[test]
    fn parallel_proposal_rejects_a_nonfinite_final_chunk_before_arithmetic() {
        let width = 128;
        let mut prior = vec![0.; 5 * width * width];
        *prior.last_mut().unwrap() = f32::INFINITY;
        let mut v = vec![0.; 5 * width];
        v[0] = f32::MAX;
        let row = || GdnRow {
            q: &[0.; 128],
            k: &[2.; 128],
            v: &v,
            coefficients: &[GdnCoefficients {
                gain: 1.,
                beta: 1.,
                scale: 1.,
            }; 5],
        };
        // The first head would overflow. The prior error takes precedence.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let result = pool.install(|| {
            GdnRecurrentHeads::par_propose_with_prior_scan::<true>(width, row(), &prior)
        });
        assert!(
            matches!(result, Err(Error::Malformed(msg)) if msg == "nonfinite source GDN state")
        );

        // With a valid prior, the zero query must not hide the failed update.
        *prior.last_mut().unwrap() = 0.;
        let result = pool.install(|| GdnRecurrentHeads::par_propose(width, row(), &prior));
        assert!(
            matches!(result, Err(Error::Malformed(msg)) if msg == "nonfinite Gated DeltaNet recurrence")
        );
    }

    #[test]
    fn tiled_heads_validate_the_last_matrix_before_writing_the_first() {
        let q = [1., 2.];
        let k = [2., -1.];
        let v = [1., 2., 3., 4.];
        let coefficients = [GdnCoefficients {
            gain: 0.75,
            beta: 1.,
            scale: 1.,
        }; 4];
        let mut state = [0., 0., 0., f32::INFINITY];
        let prior = state;
        assert!(GdnRecurrentHeads::new(1, &q, &k, &v, &coefficients, &mut state).is_err());
        assert_eq!(state, prior);

        state[3] = 0.;
        let mut output = [0.; 4];
        GdnRecurrentHeads::new(1, &q, &k, &v, &coefficients, &mut state)
            .unwrap()
            .par_step(&mut output)
            .unwrap();
        assert_eq!(state, [2., -2., 6., -4.]);
        assert_eq!(output, [2., -4., 6., -8.]);

        // Same value order, but Q/K indices [0, 0, 1, 1] instead of [0, 1, 0, 1].
        let mut grouped = [0.; 4];
        let mut grouped_output = [0.; 4];
        GdnRecurrentHeads::new(1, &q, &k, &v, &coefficients, &mut grouped)
            .unwrap()
            .step_grouped(&mut grouped_output)
            .unwrap();
        assert_eq!(grouped, [2., 4., -3., -4.]);
        assert_eq!(grouped_output, [2., 4., -6., -8.]);

        let row = |v| GdnRow {
            q: &q,
            k: &k,
            v,
            coefficients: &coefficients,
        };
        assert!(GdnRecurrentHeads::par_propose(1, row(&v), &prior).is_err());
        let proposal = GdnRecurrentHeads::par_propose(1, row(&v), &state).unwrap();
        let mut bank = [0.; 4];
        let mut sequence = [0.; 8];
        let bad = [0., 0., 0., f32::NAN];
        assert!(gdn_sequence(1, &[row(&v), row(&bad)], &mut bank, &mut sequence).is_err());
        assert_eq!(bank, [0.; 4]);
        gdn_sequence(1, &[row(&v), row(&v)], &mut bank, &mut sequence).unwrap();
        let mut second = [0.; 4];
        GdnRecurrentHeads::new(1, &q, &k, &v, &coefficients, &mut state)
            .unwrap()
            .step(&mut second)
            .unwrap();
        assert_eq!(bank, state);
        assert_eq!(proposal.state, state);
        assert_eq!(proposal.output, second);
        for (h, pair) in sequence.chunks_exact(2).enumerate() {
            assert_eq!(pair, [output[h], second[h]]);
        }

        // A zero query must not hide a state overflow or let the next step run.
        let overflow = || GdnRow {
            q: &[0.],
            k: &[2.],
            v: &[f32::MAX],
            coefficients: &coefficients[..1],
        };
        assert!(GdnRecurrentHeads::par_propose(1, overflow(), &[0.]).is_err());
        let mut out = [0.; 2];
        assert!(gdn_sequence(1, &[overflow(), overflow()], &mut [0.], &mut out).is_err());
        assert!(out[0].is_nan());
        assert_eq!(out[1], 0.);
    }

    #[test]
    fn half_tap_matmul_retains_the_third_delayed_term() {
        let mut history = [0., 16_777_216., 1.];
        let mut out = [0.];
        ggml_f16_conv4_step(&[-16_777_216.], &[1.; 4], &mut history, &mut out).unwrap();
        assert_eq!(out, [1.]);
        assert_eq!(history, [16_777_216., 1., -16_777_216.]);
        gdn_conv_step(&[0.], &[1.; 4], &mut history, &mut out).unwrap();
        assert_eq!(out, [0.]);
    }

    #[test]
    fn gdn_conv_source_updates_three_frame_history_only_after_valid_inputs() {
        let channels = 35usize;
        let mut qkv = (0..channels)
            .map(|i| ((i * 13) as f32 - 199.0) / 117.0)
            .collect::<Vec<_>>();
        let mut coefficients = (0..channels * 4)
            .map(|i| ((i * 37 % 71) as f32 - 35.0) / 509.0)
            .collect::<Vec<_>>();
        let mut history = (0..channels * 3)
            .map(|i| ((i * 19 % 83) as f32 - 41.0) / 239.0)
            .collect::<Vec<_>>();
        // Signed zero in the tail must survive both the dot and the history shift.
        qkv[channels - 1] = -0.;
        coefficients[(channels - 1) * 4..].fill(1.);
        history[(channels - 1) * 3..].fill(-0.);
        let original = history.clone();
        let mut raw = vec![0f32; channels];
        gdn_conv_step(&qkv, &coefficients, &mut history, &mut raw).unwrap();
        for channel in 0..channels {
            let old = &original[channel * 3..channel * 3 + 3];
            let w = &coefficients[channel * 4..channel * 4 + 4];
            let expected = old[0] * w[0] + old[1] * w[1] + old[2] * w[2] + qkv[channel] * w[3];
            assert_eq!(raw[channel].to_bits(), expected.to_bits());
            assert_eq!(
                &history[channel * 3..channel * 3 + 3],
                &[old[1], old[2], qkv[channel]]
            );
        }
        let ready = gdn_conv_propose(&qkv, &coefficients, &original).unwrap();
        for (actual, expected) in [(&ready.raw, &raw), (&ready.history, &history)] {
            assert!(
                actual
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected.iter().map(|x| x.to_bits()))
            );
        }
        assert!(gdn_conv_propose(&[f32::MAX], &[2.; 4], &[0.; 3]).is_err());
        assert!(gdn_conv_propose(&qkv, &coefficients, &history[1..]).is_err());

        // Cross the three carried frames, then finish with a short tail.
        let mut tiled = history.clone();
        let frames = (0..9)
            .map(|r| {
                let mut x = qkv.clone();
                x.rotate_left(r);
                x
            })
            .collect::<Vec<_>>();
        for tile in frames.chunks(7) {
            let rows: Vec<_> = tile.iter().map(Vec::as_slice).collect();
            let outputs =
                gdn_conv_sequence(&rows, &coefficients, &mut tiled, |r, x| Ok((r, x))).unwrap();
            assert_eq!(outputs.len(), rows.len());
            for (r, (index, out)) in outputs.into_iter().enumerate() {
                gdn_conv_step(rows[r], &coefficients, &mut history, &mut raw).unwrap();
                assert_eq!(index, r);
                assert_eq!(out, raw);
            }
            assert_eq!(tiled, history);
        }
        let good = history.clone();
        let mut broken = vec![1.0f32; channels];
        let mut nan = qkv.clone();
        nan[0] = f32::NAN;
        assert!(
            gdn_conv_sequence(&[&qkv, &nan], &coefficients, &mut history, |_, _| Ok(())).is_err()
        );
        assert_eq!(history, good);
        assert!(gdn_conv_step(&nan, &coefficients, &mut history, &mut broken).is_err());
        assert_eq!(good, history, "invalid input mutated private GDN state");
        assert_eq!(broken, vec![1.0f32; channels]);
        assert!(gdn_conv_step(&qkv, &coefficients[..4], &mut history, &mut broken).is_err());
        assert!(gdn_conv_step(&qkv, &coefficients, &mut history[..7], &mut broken).is_err());
    }
}
