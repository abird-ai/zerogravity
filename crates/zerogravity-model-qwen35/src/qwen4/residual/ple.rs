//! PLE gates a shared value separately for each stream. Convolution history
//! contains normalized gated values, not the raw embeddings or GDN inputs.
use super::{Error, Result, Rows, TextConfig, VerifiedProjection, finite, normalize};
use zerogravity_cpu::ops::{causal_conv4_step, ggml_source_silu_in_place};

pub(super) struct Ple {
    key: VerifiedProjection,
    value: VerifiedProjection,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
    conv_norm: Vec<f32>,
    taps: Vec<f32>,
}

impl Ple {
    pub(super) fn bind(rows: &Rows<'_, '_>, layer: usize) -> Result<Self> {
        let role = |name: &str| format!("blk.{layer}.ple_{name}");
        Ok(Self {
            key: rows.matrix(&role("key"))?,
            value: rows.matrix(&role("value"))?,
            key_norm: rows.parameter(&role("norm_key"))?,
            query_norm: rows.parameter(&role("norm_query"))?,
            conv_norm: rows.parameter(&role("norm_conv"))?,
            taps: rows.parameter(&role("conv1d"))?,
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
        let mut input = rows.input(embedding);
        let mut key = input.project(&self.key)?;
        let value = input.project(&self.value)?;
        drop(input);
        let mut query = residual.to_vec();
        normalize(c, &mut key, &self.key_norm)?;
        normalize(c, &mut query, &self.query_norm)?;
        let width = value.len();
        let scale = (width as f32).sqrt().recip();
        for (k, q) in key.chunks_exact_mut(width).zip(query.chunks_exact(width)) {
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
            for (v, &x) in k.iter_mut().zip(&value) {
                *v = gate * x;
            }
        }
        let gated = key;
        let mut normalized = gated.clone();
        normalize(c, &mut normalized, &self.conv_norm)?;
        // Independent causal lanes implement dilation without shifting all
        // history each step. EOS affects the ID hash, not the delay banks.
        let stride = history.len() / c.ngram_size as usize;
        let start = (position % c.ngram_size) as usize * stride;
        let mut conv = query;
        causal_conv4_step(
            &normalized,
            &self.taps,
            &mut history[start..start + stride],
            &mut conv,
        )?;
        ggml_source_silu_in_place(&mut conv);
        for ((x, v), y) in residual.iter_mut().zip(gated).zip(conv) {
            *x += v + y;
        }
        finite(residual)
    }
}
