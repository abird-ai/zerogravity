//! Append the current KV row before consuming the mask. Omissions affect this query
//! only; future queries can recover entire previously omitted groups.
use super::{
    Error, IndexAttempt, Result, Rows, TextConfig, VerifiedProjection, WindowWorkspace,
    state::{StateReservation, extent, slots},
};
use crate::accelerator::{
    AttentionQkRegion, AttentionSoftmaxRegion, AttentionValueRegion, RopeKvRegion,
};
use std::sync::Arc;

pub(super) struct Attention {
    preserve_mask_lanes: bool,
    q: VerifiedProjection,
    k: VerifiedProjection,
    v: VerifiedProjection,
    output: VerifiedProjection,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    keys: Vec<Arc<[f32]>>,
    values: Vec<Arc<[f32]>>,
    _workspace: WindowWorkspace,
}

impl Attention {
    pub(super) fn bind(
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        i: usize,
        state: &StateReservation,
        preserve_mask_lanes: bool,
    ) -> Result<Self> {
        let d = u128::from(c.head_dim);
        let heads = u128::from(c.num_attention_heads);
        let selected = (state.capacity as u128)
            .min(u128::from(c.indexer_budget + c.indexer_compress_ratio - 1));
        // Selected views and transient Q/gate, rotary, score, normalization
        // and projection rows. The session already owns the full KV capacity.
        let handle = size_of::<Arc<[f32]>>() as u128;
        let scratch = 12 * heads * d + 2 * u128::from(c.hidden_size) + (4 * selected + 6) * heads;
        let positions = if preserve_mask_lanes {
            selected * size_of::<usize>() as u128
        } else {
            0
        };
        let workspace = rows.source.reserve_workspace(extent(
            2 * selected * handle + positions + 4 * (scratch + 2 * d),
        )?)?;
        Ok(Self {
            preserve_mask_lanes,
            q: rows.matrix(&format!("blk.{i}.attn_q"))?,
            k: rows.matrix(&format!("blk.{i}.attn_k"))?,
            v: rows.matrix(&format!("blk.{i}.attn_v"))?,
            output: rows.matrix(&format!("blk.{i}.attn_output"))?,
            q_norm: rows.parameter(&format!("blk.{i}.attn_q_norm"))?,
            k_norm: rows.parameter(&format!("blk.{i}.attn_k_norm"))?,
            keys: slots(state.capacity)?,
            values: slots(state.capacity)?,
            _workspace: workspace,
        })
    }

    pub(super) fn begin(&mut self, base: usize) -> Result<()> {
        if self.keys.len() < base || self.values.len() < base {
            return Err(Error::State("Qwen4 incomplete KV prefix".into()));
        }
        // Drop any unpublished suffix from the last attempt.
        self.keys.truncate(base);
        self.values.truncate(base);
        Ok(())
    }

    pub(super) fn complete(&self, end: usize) -> bool {
        self.keys.len() == end && self.values.len() == end
    }

    pub(super) fn step(
        &mut self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        index: &mut IndexAttempt<'_>,
        input: &[f32],
        first_output: usize,
    ) -> Result<Vec<f32>> {
        let source_identity = rows.source.source_identity();
        let query_heads = c.num_attention_heads as usize;
        let kv_heads = c.num_key_value_heads as usize;
        let head_width = c.head_dim as usize;
        let (rotate, theta_scale) = c.rotary();
        // The state-only path does not pass through RopeKvRegion::validate.
        if !(first_output == 0 || 0.0 < theta_scale && theta_scale <= 1.0) {
            return Err(Error::Malformed("invalid source RoPE scale".into()));
        }
        let (mut projected, q, k, v) =
            rows.with_input(input, c.hidden_size as usize, |hidden| {
                let projected = index.project(hidden, first_output)?;
                let k = hidden.project(&self.k)?;
                let v = hidden.project(&self.v)?;
                let q = if first_output == hidden.row_count() {
                    Vec::new()
                } else {
                    hidden.project_suffix(&self.q, first_output)?
                };
                Ok((projected, q, k, v))
            })?;
        let mut attended = Vec::with_capacity(q.len() / 2);
        let norm =
            |x: &[f32], w: &[f32], n| crate::source_grouped_rms_normalize(x, w, n, c.rms_norm_eps);
        for (i, (k, v)) in k
            .chunks_exact(self.k.rows())
            .zip(v.chunks_exact(self.v.rows()))
            .enumerate()
        {
            let selection = index.append(&mut projected, i)?;
            let mut key = norm(k, &self.k_norm, kv_heads)?;
            let position = self.keys.len();
            if i < first_output {
                // K and V persist even when no later layer consumes this row.
                if position > i32::MAX as usize {
                    return Err(Error::Malformed("invalid source RoPE position".into()));
                }
                for head in key.chunks_exact_mut(head_width) {
                    crate::source_rope_head(head, position, rotate, theta_scale);
                }
                super::super::residual::finite(&key)?;
                super::super::residual::finite(v)?;
                self.keys.push(key.into());
                self.values.push(Arc::from(v));
                continue;
            }
            let selection = selection.expect("requested QSA selection");
            let q = &q[(i - first_output) * self.q.rows()..][..self.q.rows()];
            let (query, gate) = crate::split_interleaved_query_gate(q, query_heads, head_width)?;
            let kv = crate::source_rope_kv(RopeKvRegion {
                source_identity,
                operation: "attn_rope",
                query: &norm(&query, &self.q_norm, query_heads)?,
                key: &key,
                value: v,
                query_heads,
                kv_heads,
                head_width,
                rotate,
                theta_scale,
                position,
            })?;
            self.keys.push(kv.key.into());
            self.values.push(kv.value.into());

            // Dense prefixes borrow the original slabs without a second list.
            let width = selection.len();
            let mut keys = Vec::new();
            let mut values = Vec::new();
            let mut positions = Vec::new();
            let (keys, values) = if width == self.keys.len() {
                (&self.keys, &self.values)
            } else {
                keys.reserve_exact(width);
                values.reserve_exact(width);
                if self.preserve_mask_lanes {
                    positions.reserve_exact(width);
                }
                for p in selection.positions() {
                    if self.preserve_mask_lanes {
                        positions.push(p);
                    }
                    keys.push(Arc::clone(&self.keys[p]));
                    values.push(Arc::clone(&self.values[p]));
                }
                (&keys, &values)
            };
            let scores = crate::source_attention_qk(AttentionQkRegion {
                source_identity,
                operation: "attn_qk",
                query: &kv.query,
                keys,
                head_width,
                query_heads,
                kv_heads,
                scale: (head_width as f32).sqrt().recip(),
            })?
            .scores;
            let softmax = AttentionSoftmaxRegion {
                source_identity,
                operation: "attn_softmax",
                scores: &scores,
                heads: query_heads,
                width,
            };
            let (weights, extent) = if positions.is_empty() {
                (crate::source_attention_softmax(softmax)?, width)
            } else {
                (
                    zerogravity_cpu::ops::source_attention_softmax_at(softmax, &positions)?,
                    self.keys.len(),
                )
            };
            let pv = AttentionValueRegion {
                source_identity,
                operation: "attn_value",
                probabilities: &weights.probabilities,
                values,
                head_width,
                query_heads,
                kv_heads,
                padded_tokens: extent.next_multiple_of(32),
            };
            let mut output = if positions.is_empty() {
                rows.batch.attention_value(pv)?
            } else {
                rows.batch.attention_value_at(pv, &positions)?
            };
            for (x, g) in output.iter_mut().zip(gate) {
                *x *= crate::sigmoid(g);
            }
            attended.extend_from_slice(&output);
        }
        if attended.is_empty() {
            Ok(attended)
        } else {
            rows.project(&self.output, &attended)
        }
    }
}
