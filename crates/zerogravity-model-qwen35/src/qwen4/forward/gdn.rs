//! Qwen4 GDN keeps all V operands and output columns in source order:
//! grouped in the original, tiled by conversion/qwen.py in GGUF.
use super::super::rows::{Input, Projection};
use super::{
    Error, Result, Rows, TextConfig, WindowWorkspace,
    state::{StateReservation, extent, zeros},
};
use crate::accelerator::GdnCoefficientRegion;
use zerogravity_cpu::ops::{GdnRecurrentHeads, gdn_conv_step};

struct Pair {
    first: Projection,
    second: Option<Projection>,
    split: usize,
}

impl Pair {
    fn bind(rows: &Rows<'_, '_>, i: usize, names: [&str; 3], split: usize) -> Result<Self> {
        let [merged, first, second] = names.map(|name| format!("blk.{i}.{name}"));
        let (first, second) = if rows.source.gguf_architecture().is_some()
            && rows.source.tensor_info(&format!("{merged}.weight")).is_ok()
        {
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

    fn project(&self, input: &mut Input<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
        input.project_pair(&self.first, self.second.as_ref(), self.split)
    }
}

pub(super) struct Gdn {
    qkv_gate: Pair,
    beta_alpha: Pair,
    taps: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    gamma: Vec<f32>,
    output: Projection,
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
        let mut a = rows.raw(&format!("blk.{i}.ssm_a"))?;
        if rows.source.gguf_architecture().is_none() {
            // Original A_log; GGUF already holds the negative decay.
            for x in &mut a {
                *x = -x.exp();
            }
        }
        if a.iter().any(|&x| !x.is_finite() || x >= 0.) {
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
            dt: rows.raw(&format!("blk.{i}.ssm_dt.bias"))?,
            a,
            // Gated RMS uses raw gamma, not a zero-centered weight.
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
        first_output: usize,
    ) -> Result<Vec<f32>> {
        let d = self.gamma.len();
        let keys = c.linear_num_key_heads as usize;
        let heads = self.a.len();
        let ((raw, mut z), (beta, alpha)) =
            rows.with_input(input, c.hidden_size as usize, |hidden| {
                Ok((
                    self.qkv_gate.project(hidden)?,
                    self.beta_alpha.project(hidden)?,
                ))
            })?;
        let (channels, inner) = c.linear_widths();
        let channels = channels as usize;
        let (history, state) = self.draft.split_at_mut(3 * channels);
        let mut mixed = vec![0.; channels];
        let original = rows.source.gguf_architecture().is_none();
        // Original Q/K L2 uses a fixed epsilon, independent of gated RMS.
        let l2_eps = if original { 1e-6 } else { c.rms_norm_eps };
        let scale = (d as f32).sqrt().recip();
        let qk_gamma = vec![scale; d];
        let mut core = vec![0.; inner as usize];
        for (i, (((raw, gate), beta), alpha)) in raw
            .chunks_exact(channels)
            .zip(z.chunks_exact_mut(inner as usize))
            .zip(beta.chunks_exact(heads))
            .zip(alpha.chunks_exact(heads))
            .enumerate()
        {
            super::check_cancelled(rows.cancelled)?;
            gdn_conv_step(raw, &self.taps, history, &mut mixed)?;
            rows.silu_in_place(&mut mixed);
            let (qk, v) = mixed.split_at(2 * d * keys);
            let qk =
                crate::source_grouped_rms_normalize(qk, &qk_gamma, keys * 2, l2_eps / d as f32)?;
            let (q, k) = qk.split_at(d * keys);
            let region = GdnCoefficientRegion {
                source_identity: rows.source.source_identity(),
                operation: "gdn_coefficients",
                alpha,
                beta,
                dt: &self.dt,
                a: &self.a,
                scale,
            };
            let coeff = crate::gdn_coefficients(region, crate::log1p_softplus)?;
            let recurrent = GdnRecurrentHeads::new(d, q, k, v, &coeff.coefficients, state)?;
            if original {
                recurrent.step_grouped(&mut core)?;
            } else {
                recurrent.step(&mut core)?;
            }
            if i < first_output {
                continue;
            }
            let output =
                crate::source_grouped_rms_normalize(&core, &self.gamma, heads, c.rms_norm_eps)?;
            // Reuse Z for the gated row. SiLU belongs to the convolution.
            for (g, y) in gate.iter_mut().zip(output) {
                *g = y * crate::sigmoid(*g);
            }
        }
        let live = &z[first_output * inner as usize..];
        if live.is_empty() {
            Ok(Vec::new())
        } else {
            rows.project(&self.output, live)
        }
    }
}
