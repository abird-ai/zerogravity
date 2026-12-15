//! GGML Qwen4 GDN. conversion/qwen.py reorders all V-indexed operands
//! from grouped to tiled heads, including the columns of the output matrix.
use super::{
    Error, Result, Rows, TextConfig, VerifiedProjection, WindowWorkspace,
    state::{StateReservation, extent, zeros},
};
use crate::accelerator::GdnCoefficientRegion;
use zerogravity_cpu::{
    ops::{gdn_conv_step, ggml_source_silu_in_place},
    source::GgufInput,
};

struct Pair {
    first: VerifiedProjection,
    second: Option<VerifiedProjection>,
    split: usize,
}

impl Pair {
    fn bind(rows: &Rows<'_, '_>, i: usize, names: [&str; 3], split: usize) -> Result<Self> {
        let [merged, first, second] = names.map(|name| format!("blk.{i}.{name}"));
        let (first, second) = if rows.source.tensor_info(&format!("{merged}.weight")).is_ok() {
            (rows.matrix(&merged)?, None)
        } else {
            (rows.matrix(&first)?, Some(rows.matrix(&second)?))
        };
        Ok(Self {
            first,
            second,
            split,
        })
    }

    fn project(&self, input: &mut GgufInput<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut first = input.project(&self.first)?;
        let second = match &self.second {
            Some(weight) => input.project(weight)?,
            None => first.split_off(self.split),
        };
        Ok((first, second))
    }
}

pub(super) struct Gdn {
    qkv_gate: Pair,
    beta_alpha: Pair,
    taps: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    gamma: Vec<f32>,
    output: VerifiedProjection,
    active: Vec<f32>,
    draft: Vec<f32>,
    _workspace: WindowWorkspace,
}

impl Gdn {
    pub(super) fn bind(
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        i: usize,
        state: &StateReservation,
    ) -> Result<Self> {
        let d = u128::from(c.linear_key_head_dim);
        let heads = u128::from(c.linear_num_value_heads);
        let (channels, inner) = c.linear_widths();
        let (channels, inner) = (u128::from(channels), u128::from(inner));
        // Four taps, scales and largest live projection/recurrence row.
        let words = 4 * channels
            + 2 * heads
            + d
            + 5 * channels
            + 5 * inner
            + 12 * heads
            + 2 * u128::from(c.hidden_size);
        let workspace = rows.source.reserve_workspace(extent(words * 4)?)?;
        let a = rows.dense(&format!("blk.{i}.ssm_a"))?;
        if a.iter().any(|&x| x >= 0.) {
            return Err(Error::Malformed("Qwen4 SSM requires negative decay".into()));
        }
        Ok(Self {
            qkv_gate: Pair::bind(
                rows,
                i,
                ["attn_qkv_gate", "attn_qkv", "attn_gate"],
                channels as usize,
            )?,
            beta_alpha: Pair::bind(
                rows,
                i,
                ["ssm_beta_alpha", "ssm_beta", "ssm_alpha"],
                heads as usize,
            )?,
            taps: rows.parameter(&format!("blk.{i}.ssm_conv1d"))?,
            dt: rows.dense(&format!("blk.{i}.ssm_dt.bias"))?,
            a,
            gamma: rows.parameter(&format!("blk.{i}.ssm_norm"))?,
            output: rows.matrix(&format!("blk.{i}.ssm_out"))?,
            active: zeros(state.gdn_words)?,
            draft: zeros(state.gdn_words)?,
            _workspace: workspace,
        })
    }

    pub(super) fn begin(&mut self) {
        self.draft.copy_from_slice(&self.active);
    }

    pub(super) fn publish(&mut self) {
        std::mem::swap(&mut self.active, &mut self.draft);
    }

    pub(super) fn step(
        &mut self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        let d = self.gamma.len();
        let keys = c.linear_num_key_heads as usize;
        let heads = self.a.len();
        let mut hidden = rows.input(input);
        let (raw, z) = self.qkv_gate.project(&mut hidden)?;
        let (history, state) = self.draft.split_at_mut(3 * raw.len());
        let mut mixed = vec![0.; raw.len()];
        gdn_conv_step(&raw, &self.taps, history, &mut mixed)?;
        ggml_source_silu_in_place(&mut mixed);
        let (qk, v) = mixed.split_at(2 * d * keys);
        let scale = (d as f32).sqrt().recip();
        let qk = crate::source_grouped_rms_normalize(
            qk,
            &vec![scale; d],
            keys * 2,
            c.rms_norm_eps / d as f32,
        )?;
        let (q, k) = qk.split_at(d * keys);
        let (beta, alpha) = self.beta_alpha.project(&mut hidden)?;
        drop(hidden);
        // The GGML softplus schedule is explicit here; do not change
        // Qwen3.5 ReferenceV1 or its checkpoint arithmetic.
        let coeff = crate::gdn_coefficients(
            GdnCoefficientRegion {
                source_identity: rows.source.source_identity(),
                operation: "gdn_coefficients",
                alpha: &alpha,
                beta: &beta,
                dt: &self.dt,
                a: &self.a,
                scale,
            },
            crate::log1p_softplus,
        )?;
        let mut core = vec![0.; v.len()];
        for (h, matrix) in state.chunks_exact_mut(d * d).enumerate() {
            let key = h % keys * d;
            let value = h * d;
            crate::source_gdn_recurrent_step(
                matrix,
                &q[key..key + d],
                &k[key..key + d],
                &v[value..value + d],
                coeff.coefficients[h],
                &mut core[value..value + d],
            )?;
        }
        let mut output =
            crate::source_grouped_rms_normalize(&core, &self.gamma, heads, c.rms_norm_eps)?;
        // Qwen4 uses sigmoid after RMS; SiLU belongs to the convolution.
        for (y, gate) in output.iter_mut().zip(z) {
            *y *= crate::sigmoid(gate);
        }
        rows.project(&self.output, &output)
    }
}
