//! Source-order FP32 GDN; the caller owns tentative state.
use super::source_f32;
use crate::{Error, Result, accelerator::GdnCoefficients};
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
    let channels = activation.len();
    if channels == 0
        || channels.checked_mul(3) != Some(history.len())
        || channels.checked_mul(4) != Some(weights.len())
        || raw_output.len() != channels
        || !activation
            .iter()
            .chain(weights)
            .chain(history.iter())
            .all(|v| v.is_finite())
    {
        return Err(Error::Malformed(
            "GDN causal convolution source geometry/nonfinite input".into(),
        ));
    }
    for channel in 0..channels {
        let c = &mut history[channel * 3..channel * 3 + 3];
        let w = &weights[channel * 4..channel * 4 + 4];
        // Preserve original scalar FP32 multiplication and sum order.
        let raw = c[0] * w[0] + c[1] * w[1] + c[2] * w[2] + activation[channel] * w[3];
        raw_output[channel] = raw;
        c[0] = c[1];
        c[1] = c[2];
        c[2] = activation[channel];
    }
    if !raw_output.iter().all(|v| v.is_finite()) {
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
    let d = q.len();
    if d == 0
        || k.len() != d
        || v.len() != d
        || output.len() != d
        || d.checked_mul(d) != Some(state.len())
        || !coeff.gain.is_finite()
        || !coeff.beta.is_finite()
        || !coeff.scale.is_finite()
        || !all_finite_f32(q)
        || !all_finite_f32(k)
        || !all_finite_f32(v)
        || !all_finite_f32(state)
    {
        return Err(Error::Malformed(
            "invalid scalar GDN recurrence geometry".into(),
        ));
    }

    #[cfg(target_arch = "x86_64")]
    if d >= 32 && source_f32::avx2_available() {
        // SAFETY: AVX2 and FMA checked once for the whole head.
        return unsafe { step_avx2(state, q, k, v, coeff, output) };
    }
    step(state, q, k, v, coeff, output, source_f32::dot)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn step_avx2(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    coeff: GdnCoefficients,
    output: &mut [f32],
) -> Result<()> {
    step(state, q, k, v, coeff, output, |a, b| {
        source_f32::dot_avx2(a, b)
    })
}

// GGML gated_delta_net (see source_f32 for provenance). Columns are
// independent: finish each in place, without a delta scratch vector.
#[inline(always)]
fn step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    coeff: GdnCoefficients,
    output: &mut [f32],
    dot: impl Fn(&[f32], &[f32]) -> f32,
) -> Result<()> {
    for ((col, &value), out) in state
        .chunks_exact_mut(q.len())
        .zip(v)
        .zip(output.iter_mut())
    {
        for s in col.iter_mut() {
            *s *= coeff.gain;
        }
        let delta = (value - dot(col, k)) * coeff.beta;
        for (s, &ki) in col.iter_mut().zip(k) {
            *s = ki.mul_add(delta, *s);
        }
        *out = dot(col, q) * coeff.scale;
    }
    if !all_finite_f32(state) || !all_finite_f32(output) {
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
        // The first column cancels the K dot, exposing the Q8_0 Standard
        // double-rounding case. The next loses 1 with an FP32 tail sum.
        const D: usize = 35;
        let [a, b, c] = [0xbbbcfe87, 0xbc11ad28, 0xbe674e13].map(f32::from_bits);
        let mut state = [0.; D * D];
        state[..2].fill(c);
        state[D + 32..2 * D].copy_from_slice(&[16777216., 1., -16777216.]);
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
        let mut prior = state;
        v[D - 1] = f32::NAN;
        assert!(source_gdn_recurrent_step(&mut state, &q, &k, &v, coeff, &mut output).is_err());
        assert_eq!(state, prior);

        v[D - 1] = 0.;
        let mut expected = [0.; D];
        step(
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
        assert_eq!(state.map(f32::to_bits), prior.map(f32::to_bits));
        assert_eq!(output.map(f32::to_bits), expected.map(f32::to_bits));
        assert_eq!(state[0].to_bits(), 0xbe6740a1);
        assert_eq!(output[1], 0.125);
        assert_eq!(
            source_f32::source_dot_f32(&state[D..2 * D], &q).unwrap(),
            1.
        );
    }

    #[test]
    fn gdn_conv_source_updates_three_frame_history_only_after_valid_inputs() {
        let channels = 32usize;
        let qkv = (0..channels)
            .map(|i| ((i * 13) as f32 - 199.0) / 117.0)
            .collect::<Vec<_>>();
        let coefficients = (0..channels * 4)
            .map(|i| ((i * 37 % 71) as f32 - 35.0) / 509.0)
            .collect::<Vec<_>>();
        let mut history = (0..channels * 3)
            .map(|i| ((i * 19 % 83) as f32 - 41.0) / 239.0)
            .collect::<Vec<_>>();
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
        let good = history.clone();
        let mut broken = vec![1.0f32; channels];
        let mut nan = qkv.clone();
        nan[0] = f32::NAN;
        assert!(gdn_conv_step(&nan, &coefficients, &mut history, &mut broken).is_err());
        assert_eq!(good, history, "invalid input mutated private GDN state");
        assert_eq!(broken, vec![1.0f32; channels]);
        assert!(gdn_conv_step(&qkv, &coefficients[..4], &mut history, &mut broken).is_err());
        assert!(gdn_conv_step(&qkv, &coefficients, &mut history[..7], &mut broken).is_err());
    }
}
