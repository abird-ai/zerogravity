//! Append the current KV row before consuming the mask. Omissions affect this query
//! only; future queries can recover entire previously omitted groups.
use super::{
    Error, IndexAttempt, Result, Rows, TextConfig, VerifiedMatrix, WindowWorkspace, bytes,
};
use crate::accelerator::{
    AttentionQkRegion, AttentionSoftmaxRegion, AttentionValueRegion, RopeKvRegion,
};
use std::sync::Arc;

pub(super) struct Attention {
    q: VerifiedMatrix,
    k: VerifiedMatrix,
    v: VerifiedMatrix,
    output: VerifiedMatrix,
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
        capacity: usize,
    ) -> Result<Self> {
        let d = u128::from(c.head_dim);
        let heads = u128::from(c.num_attention_heads);
        let kv = u128::from(c.num_key_value_heads) * d;
        let selected =
            (capacity as u128).min(u128::from(c.indexer_budget + c.indexer_compress_ratio - 1));
        // Charge all slabs, Arc counts and handles, the selected views and
        // transient Q/gate, rotary, score, normalization and projection rows.
        let handle = size_of::<Arc<[f32]>>() as u128;
        let slab = kv * 4 + handle + 2 * size_of::<usize>() as u128;
        let scratch = 12 * heads * d + 2 * u128::from(c.hidden_size) + (4 * selected + 6) * heads;
        let workspace = rows.source.reserve_workspace(bytes(
            2 * capacity as u128 * slab + 2 * selected * handle + 4 * (scratch + 2 * d),
        )?)?;
        Ok(Self {
            q: rows.matrix(&format!("blk.{i}.attn_q"))?,
            k: rows.matrix(&format!("blk.{i}.attn_k"))?,
            v: rows.matrix(&format!("blk.{i}.attn_v"))?,
            output: rows.matrix(&format!("blk.{i}.attn_output"))?,
            q_norm: rows.parameter(&format!("blk.{i}.attn_q_norm"))?,
            k_norm: rows.parameter(&format!("blk.{i}.attn_k_norm"))?,
            keys: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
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
    ) -> Result<Vec<f32>> {
        let selection = index.push(input)?;
        let source_identity = rows.source.source_identity();
        let query_heads = c.num_attention_heads as usize;
        let kv_heads = c.num_key_value_heads as usize;
        let head_width = c.head_dim as usize;
        let (rotate, theta_scale) = c.rotary();
        let (query, gate) = crate::split_interleaved_query_gate(
            &rows.project(&self.q, input)?,
            query_heads,
            head_width,
        )?;
        let norm =
            |x: &[f32], w: &[f32], n| crate::source_grouped_rms_normalize(x, w, n, c.rms_norm_eps);
        let kv = crate::source_rope_kv(RopeKvRegion {
            source_identity,
            operation: "attn_rope",
            query: &norm(&query, &self.q_norm, query_heads)?,
            key: &norm(&rows.project(&self.k, input)?, &self.k_norm, kv_heads)?,
            value: &rows.project(&self.v, input)?,
            query_heads,
            kv_heads,
            head_width,
            rotate,
            theta_scale,
            position: self.keys.len(),
        })?;
        self.keys.push(kv.key.into());
        self.values.push(kv.value.into());

        // Dense prefixes borrow the original slabs without a second list.
        let width = selection.len();
        let mut keys = Vec::new();
        let mut values = Vec::new();
        let (keys, values) = if width == self.keys.len() {
            (&self.keys, &self.values)
        } else {
            keys.reserve_exact(width);
            values.reserve_exact(width);
            for p in selection.positions() {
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
        let probabilities = crate::source_attention_softmax(AttentionSoftmaxRegion {
            source_identity,
            operation: "attn_softmax",
            scores: &scores,
            heads: query_heads,
            width,
        })?
        .probabilities;
        let mut output = crate::source_attention_value(AttentionValueRegion {
            source_identity,
            operation: "attn_value",
            probabilities: &probabilities,
            values,
            head_width,
            query_heads,
            kv_heads,
            padded_tokens: width.next_multiple_of(32),
        })?;
        for (x, g) in output.iter_mut().zip(gate) {
            *x *= crate::sigmoid(g);
        }
        rows.project(&self.output, &output)
    }
}
