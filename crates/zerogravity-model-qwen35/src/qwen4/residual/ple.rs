//! PLE gates a shared value separately for each stream. Convolution history
//! contains normalized gated values, not the raw embeddings or GDN inputs.
use super::{Error, Result, Rows, TextConfig, VerifiedProjection, finite, normalize};
use zerogravity_core::encoding::{ScalarDType, StoredTensorEncoding};
use zerogravity_cpu::ops::{
    GgmlBatch, causal_conv4_step, ggml_f16_conv4_step, ggml_source_silu_in_place,
};

pub(super) struct Ple {
    key: VerifiedProjection,
    value: VerifiedProjection,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
    conv_norm: Vec<f32>,
    taps: Vec<f32>,
    f16_taps: bool,
}

impl Ple {
    pub(super) fn bind(rows: &Rows<'_, '_>, layer: usize) -> Result<Self> {
        let role = |name: &str| format!("blk.{layer}.ple_{name}");
        let taps = format!("{}.weight", role("conv1d"));
        Ok(Self {
            key: rows.matrix(&role("key"))?,
            value: rows.matrix(&role("value"))?,
            key_norm: rows.parameter(&role("norm_key"))?,
            query_norm: rows.parameter(&role("norm_query"))?,
            conv_norm: rows.parameter(&role("norm_conv"))?,
            taps: rows.dense(&taps)?,
            f16_taps: rows.source.tensor_info(&taps)?.kind
                == StoredTensorEncoding::Scalar(ScalarDType::F16),
        })
    }

    pub(super) fn apply(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        residual: &mut [f32],
        embedding: &[f32],
        position: u64,
        history: &mut [f32],
    ) -> Result<()> {
        let width = c.hidden_size as usize;
        let wide = self.key_norm.len();
        let convolve = if self.f16_taps && rows.batch != GgmlBatch::Reference {
            ggml_f16_conv4_step
        } else {
            causal_conv4_step
        };
        let (mut key, value) = rows.with_input(embedding, width, |input| {
            Ok((input.project(&self.key)?, input.project(&self.value)?))
        })?;
        let scale = (width as f32).sqrt().recip();
        let mut query = vec![0.; wide];
        let mut normalized = vec![0.; wide];
        for (i, ((residual, gated), value)) in residual
            .chunks_exact_mut(wide)
            .zip(key.chunks_exact_mut(wide))
            .zip(value.chunks_exact(width))
            .enumerate()
        {
            super::check_cancelled(rows.cancelled)?;
            query.copy_from_slice(residual);
            normalize(c, gated, &self.key_norm)?;
            normalize(c, &mut query, &self.query_norm)?;
            for (k, q) in gated.chunks_exact_mut(width).zip(query.chunks_exact(width)) {
                // GGML mul then sum_rows: rounded products, double accumulator.
                let score = k
                    .iter()
                    .zip(q)
                    .map(|(&x, &y)| f64::from(x * y))
                    .sum::<f64>() as f32
                    * scale;
                if !score.is_finite() {
                    return Err(Error::Malformed("Qwen4 PLE gate overflow".into()));
                }
                // sign(0) is zero here, unlike Rust's signum.
                let signed = if score == 0. {
                    0.
                } else {
                    score.abs().max(1e-6).sqrt().copysign(score)
                };
                let gate = crate::sigmoid(signed);
                for (v, &x) in k.iter_mut().zip(value) {
                    *v = gate * x;
                }
            }
            normalized.copy_from_slice(gated);
            normalize(c, &mut normalized, &self.conv_norm)?;
            // Independent causal lanes implement dilation without shifting all
            // history each step. EOS affects the ID hash, not the delay banks.
            let stride = history.len() / c.ngram_size as usize;
            let start = ((position + i as u64) % c.ngram_size) as usize * stride;
            let conv = &mut query;
            convolve(
                &normalized,
                &self.taps,
                &mut history[start..start + stride],
                conv,
            )?;
            ggml_source_silu_in_place(conv);
            for ((x, &v), &y) in residual.iter_mut().zip(gated.iter()).zip(conv.iter()) {
                *x += v + y;
            }
        }
        finite(residual)
    }
}
