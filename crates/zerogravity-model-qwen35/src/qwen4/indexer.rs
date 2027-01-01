//! Causal text QSA, following llama.cpp models/qwen4exp.cpp and GGML's
//! lightning indexer. A single contiguous, unpadded sequence per layer.
//! Selected groups restrict this query only; later queries can select them again.
use super::{
    Binding, Error, LayerType, Result, TextSource, VerifiedTensorSource, check_cancelled,
    rows::{Input, Projection, Rows},
    state::{Scope, StateReservation, extent, slots},
};
use crate::session_root::{RootBinding, SessionAuthority};
use std::ops::Range;
use std::sync::{Arc, atomic::AtomicBool};
use zerogravity_artifacts::source_weights::WindowWorkspace;
use zerogravity_core::accelerator::{PoolBank, PoolGeometry, PoolRow};
use zerogravity_cpu::ops::{GgmlBatch, source_dot_f32, top_k_mask};

/// Compressed keys are append-only. The unfinished group has two sums:
/// the accepted prefix and the current private attempt.
pub struct Indexer {
    layer: usize,
    qk: Projection,
    k: Option<Projection>,
    groups: Groups,
    position: usize,
    partial: Vec<f32>,
    workspace: WindowWorkspace,
    state: Arc<StateReservation>,
}

// Only session layers can borrow a projector and advance a device bank.
pub(super) struct LayerIndex<'m> {
    index: Indexer,
    bank: Option<Box<dyn PoolBank + 'm>>,
}

pub struct IndexAttempt<'a> {
    index: &'a mut Indexer,
    bank: Option<&'a mut dyn PoolBank>,
    cancelled: &'a AtomicBool,
    next: usize,
    failed: bool,
}

/// A borrowed mask, not a score-ordered permutation of the KV cache.
pub struct IndexSelection<'a> {
    groups: &'a [usize],
    ratio: usize,
    tail: Range<usize>,
    tied: bool,
}

impl IndexSelection<'_> {
    pub(super) fn len(&self) -> usize {
        self.groups.len() * self.ratio + self.tail.len()
    }

    /// Absolute KV positions, ascending and unique. The dense case is one range.
    pub fn positions(&self) -> impl Iterator<Item = usize> + '_ {
        self.groups
            .iter()
            .flat_map(|&group| {
                let first = group * self.ratio;
                first..first + self.ratio
            })
            .chain(self.tail.clone())
    }

    /// Exact ties prefer earlier groups. Other runtimes need not agree.
    pub fn cutoff_tied(&self) -> bool {
        self.tied
    }
}

struct Geometry {
    width: usize,
    heads: usize,
    ratio: usize,
    limit: usize,
    eps: f32,
    rotate: usize,
    theta_scale: f32,
}

struct Groups {
    shape: Geometry,
    query_gamma: Vec<f32>,
    key_gamma: Vec<f32>,
    sum: Vec<f32>,
    keys: Vec<f32>,
    scores: Vec<f32>,
    order: Vec<usize>,
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
impl<'m> LayerIndex<'m> {
    pub(super) fn project_import(
        &mut self,
        projector: &'m dyn zerogravity_artifacts::source_weights::WindowStateImport,
        base: RootBinding,
        state: Arc<StateReservation>,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let index = &mut self.index;
        if self.bank.is_some()
            || index.position as u64 != base.frontier()
            || index.state.capacity != state.capacity
        {
            return Err(Error::State("Qwen4 host indexer import extent".into()));
        }
        check_cancelled(cancelled)?;
        let bank = projector.import_pool_bank(
            base,
            index.pool_geometry(),
            index.committed_pool()?,
            cancelled,
        )?;
        check_cancelled(cancelled)?;
        if bank.frontier() != index.position {
            return Err(Error::State("Qwen4 imported pool frontier".into()));
        }
        // The admitted CPU order buffer already covers any sparse selection.
        index.groups.scores = Vec::new();
        index.groups.keys = Vec::new();
        index.groups.sum = Vec::new();
        index.partial = Vec::new();
        index.state = state;
        self.bank = Some(bank);
        Ok(())
    }

    pub(super) fn write_prefix(
        &self,
        base: RootBinding,
        writer: &mut crate::qwen4::checkpoint::Writer<'_>,
    ) -> Result<()> {
        let complete = self.with_committed(base, |keys, partial| {
            writer.words(keys)?;
            writer.words(partial)?;
            Ok(true)
        })?;
        if !complete {
            return Err(Error::State("Qwen4 indexer frontier".into()));
        }
        Ok(())
    }

    pub(super) fn read_prefix(
        &mut self,
        end: usize,
        reader: &mut crate::qwen4::checkpoint::Reader<'_>,
    ) -> Result<()> {
        let index = &mut self.index;
        if self.bank.is_some() || index.position != 0 || !index.groups.keys.is_empty() {
            return Err(Error::State("Qwen4 expected fresh host indexer".into()));
        }
        let g = &index.groups.shape;
        let words = extent((end / g.ratio) as u128 * g.width as u128)?;
        index.groups.keys.resize(words, 0.);
        reader.words(&mut index.groups.keys)?;
        // Always present, including at group boundaries. begin() seeds the draft sum.
        reader.words(&mut index.partial)?;
        index.position = end;
        Ok(())
    }

    pub(super) fn same_state(
        &self,
        other: &LayerIndex<'_>,
        base: RootBinding,
        other_base: RootBinding,
    ) -> Result<bool> {
        self.with_committed(base, |keys, partial| {
            other.with_committed(other_base, |other_keys, other_partial| {
                Ok(
                    super::same_words(keys, other_keys)
                        && super::same_words(partial, other_partial),
                )
            })
        })
    }

    // Borrow CPU words or admit one layer's published prefix and unfinished sum.
    // A dropped attempt may have left the physical cursor beyond this root.
    fn with_committed(
        &self,
        base: RootBinding,
        consume: impl FnOnce(&[f32], &[f32]) -> Result<bool>,
    ) -> Result<bool> {
        let index = &self.index;
        if index.position as u64 != base.frontier() {
            return Ok(false);
        }
        let g = &index.groups.shape;
        let end = extent((index.position / g.ratio) as u128 * g.width as u128)?;
        let Some(bank) = &self.bank else {
            let (keys, partial) = index.committed_pool()?;
            return consume(keys, partial);
        };
        let words = end as u128 + g.width as u128;
        let _lease = index.source().reserve_workspace(extent(4 * words)?)?;
        let mut buffer = super::state::zeros(extent(words)?)?;
        let (keys, partial) = buffer.split_at_mut(end);
        bank.readback(base, keys, partial)?;
        consume(keys, partial)
    }
}

impl TextSource {
    /// Bind one full-attention trunk layer, not a draft or recurrent layer.
    /// Admission covers state, scratch and projections. Authenticated staging
    /// is additionally charged by the same issuer on each read.
    pub fn indexer(
        &self,
        layer: usize,
        capacity: usize,
        cancelled: &AtomicBool,
    ) -> Result<Indexer> {
        check_cancelled(cancelled)?;
        if self.config().layer_types.get(layer) != Some(&LayerType::FullAttention) {
            return Err(Error::Unsupported("Qwen4 layer has no text indexer".into()));
        }
        Binding::Borrowed(self).bind_indexer(
            layer,
            StateReservation::admit(self, Scope::Indexer(capacity))?,
            cancelled,
        )
    }
}

impl<'m> Binding<'m> {
    pub(super) fn bind_layer_index(
        &self,
        layer: usize,
        state: Arc<StateReservation>,
        base: RootBinding,
        cancelled: &AtomicBool,
    ) -> Result<LayerIndex<'m>> {
        let index = self.bind_indexer(layer, state, cancelled)?;
        let bank = if let Some(projector) = self.projector() {
            Some(projector.pool_bank(base, index.pool_geometry(), cancelled)?)
        } else {
            None
        };
        Ok(LayerIndex { index, bank })
    }

    fn bind_indexer(
        &self,
        layer: usize,
        state: Arc<StateReservation>,
        cancelled: &AtomicBool,
    ) -> Result<Indexer> {
        check_cancelled(cancelled)?;
        let c = self.model().config();
        let (rotate, theta_scale) = c.rotary();
        let shape = Geometry {
            width: c.indexer_head_dim as usize,
            heads: c.indexer_n_heads as usize,
            ratio: c.indexer_compress_ratio as usize,
            limit: (c.indexer_budget / c.indexer_compress_ratio) as usize,
            eps: c.rms_norm_eps,
            rotate,
            theta_scale,
        };
        let role = |name: &str| format!("blk.{layer}.indexer.{name}");
        let rows = self.rows(GgmlBatch::Reference, cancelled);
        let (qk, k) = if rows.source.gguf_architecture().is_some() {
            (
                rows.matrix(&role("q_proj"))?,
                Some(rows.matrix(&role("k_proj"))?),
            )
        } else {
            let qk = rows.matrix(&role("qk_proj"))?;
            if qk.rows() as u64 != (c.indexer_n_heads + 1) * c.indexer_head_dim
                || qk.columns() as u64 != c.hidden_size
            {
                return Err(Error::Malformed("Qwen4 indexer QK geometry".into()));
            }
            (qk, None)
        };
        // Two gammas, K and the activation. Q retains the full projection
        // allocation even after splitting off K on original sources.
        let count = state.capacity / shape.ratio;
        let projected = self.projector().is_some();
        // Device ranking returns only selected IDs, never a score plane.
        let (scores, order) = if projected {
            (0, if count > shape.limit { shape.limit } else { 0 })
        } else {
            (count, count)
        };
        let words = 3 * c.indexer_head_dim + qk.rows() as u64 + c.hidden_size;
        let workspace = rows.source.reserve_workspace(extent(
            4 * (u128::from(words) + scores as u128) + order as u128 * size_of::<usize>() as u128,
        )?)?;
        let query_gamma = rows.parameter(&role("q_norm"))?;
        let key_gamma = rows.parameter(&role("k_norm"))?;
        let (groups, partial) = if projected {
            (
                Groups::with_order(shape, order, query_gamma, key_gamma),
                Vec::new(),
            )
        } else {
            let partial = vec![0.; shape.width];
            (
                Groups::new(shape, state.capacity, query_gamma, key_gamma)?,
                partial,
            )
        };
        check_cancelled(cancelled)?;
        Ok(Indexer {
            layer,
            qk,
            k,
            groups,
            position: 0,
            partial,
            workspace,
            state,
        })
    }
}

impl LayerIndex<'_> {
    pub(super) fn begin<'a>(
        &'a mut self,
        authority: &SessionAuthority,
        cancelled: &'a AtomicBool,
    ) -> Result<IndexAttempt<'a>> {
        if self.index.position() as u64 != authority.binding().frontier() {
            return Err(Error::State("Qwen4 indexer frontier".into()));
        }
        let mut attempt = self.index.begin(cancelled);
        if let Some(bank) = &mut self.bank {
            bank.begin(authority)?;
            if bank.frontier() != attempt.next {
                return Err(Error::State("Qwen4 pool frontier".into()));
            }
            attempt.bank = Some(&mut **bank);
        }
        Ok(attempt)
    }
}

impl Indexer {
    fn pool_geometry(&self) -> PoolGeometry {
        let g = &self.groups.shape;
        PoolGeometry {
            capacity: self.state.capacity,
            width: g.width,
            heads: g.heads,
            ratio: g.ratio,
            rotate: g.rotate,
            theta_scale: g.theta_scale,
            eps: g.eps,
            scale: (g.width as f32).sqrt().recip(),
        }
    }

    /// Committed host state only. Draft keys past the frontier are private.
    #[cfg(feature = "diagnostic-cpu-checkpoint")]
    pub fn committed_pool(&self) -> Result<(&[f32], &[f32])> {
        let shape = &self.groups.shape;
        let words = extent((self.position / shape.ratio) as u128 * shape.width as u128)?;
        let keys = self
            .groups
            .keys
            .get(..words)
            .filter(|_| self.partial.len() == shape.width)
            .ok_or_else(|| Error::State("missing committed Qwen4 pool".into()))?;
        Ok((keys, &self.partial))
    }
    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn source(&self) -> &VerifiedTensorSource {
        self.workspace.source()
    }

    /// Dropping a proposal leaves both the frontier and partial group intact.
    pub fn begin<'a>(&'a mut self, cancelled: &'a AtomicBool) -> IndexAttempt<'a> {
        let next = self.position;
        self.groups.sum.copy_from_slice(&self.partial);
        IndexAttempt {
            index: self,
            bank: None,
            cancelled,
            next,
            failed: false,
        }
    }
}

pub(super) struct Projected {
    start: usize,
    pooled: usize,
    keys: Vec<f32>,
    queries: Vec<f32>,
    first_selection: usize,
    first_sparse: usize,
    // Row zero of the query buffer: the sparse suffix on GGUF, the full tile on native.
    first_query: usize,
}

impl Projected {
    /// First requested sparse row in this tile, or the row count if none.
    pub(super) fn first_sparse(&self) -> usize {
        self.first_sparse
    }
}

impl IndexAttempt<'_> {
    /// Consume the same mixed hidden row used by the main Q/K/V projections.
    /// A failed row invalidates the entire proposal, including earlier rows.
    pub fn push(&mut self, hidden: &[f32]) -> Result<IndexSelection<'_>> {
        let width = self.index.qk.columns();
        if hidden.len() != width || hidden.iter().any(|x| !x.is_finite()) {
            self.failed = true;
            return Err(Error::Malformed("indexer hidden row".into()));
        }
        let source = self.index.source().clone();
        let rows = Rows {
            source: &source,
            projector: None,
            placement: None,
            cancelled: self.cancelled,
            batch: GgmlBatch::Reference,
        };
        let mut projected = rows.with_input(hidden, width, |input| self.project(input, 0))?;
        Ok(self
            .append(&mut projected, 0)?
            .expect("requested QSA selection"))
    }

    // Only GGUF can skip reading Q for a dense prefix.
    pub(super) fn project(
        &mut self,
        input: &mut Input<'_>,
        first_selection: usize,
    ) -> Result<Projected> {
        if self.failed {
            return Err(Error::State("failed indexer proposal".into()));
        }
        self.failed = true;
        check_cancelled(self.cancelled)?;
        let index = &*self.index;
        let count = input.row_count();
        if count > index.state.capacity - self.next {
            return Err(Error::Limit("indexer capacity".into()));
        }
        // State-only rows need no selection. Dense rows need no scores.
        let first_sparse = (first_selection..count)
            .find(|&i| index.groups.sparse(self.next + i + 1))
            .unwrap_or(count);
        let (keys, queries, first_query) = if let Some(k) = &index.k {
            let keys = input.project(k)?;
            let queries = if first_sparse == count {
                Vec::new()
            } else {
                input.project_suffix(&index.qk, first_sparse)?
            };
            (keys, queries, first_sparse)
        } else {
            let g = &index.groups.shape;
            let (queries, keys) = input.project_pair(&index.qk, None, g.heads * g.width)?;
            (keys, queries, 0)
        };
        self.failed = false;
        Ok(Projected {
            start: self.next,
            pooled: 0,
            keys,
            queries,
            first_selection,
            first_sparse,
            first_query,
        })
    }

    pub(super) fn append(
        &mut self,
        projected: &mut Projected,
        row: usize,
    ) -> Result<Option<IndexSelection<'_>>> {
        if self.failed || projected.start.checked_add(row) != Some(self.next) {
            self.failed = true;
            return Err(Error::State("out-of-order indexer proposal".into()));
        }
        self.failed = true;
        check_cancelled(self.cancelled)?;
        let index = &mut *self.index;
        let k = index.groups.shape.width;
        let q = index.groups.shape.heads * k;
        // Submit after the caller's other projections release their staging.
        // The logical cursor still consumes every row. validate() rejects a
        // partially consumed run even if its device flight already completed.
        let prefix = projected.first_sparse;
        if row == 0
            && prefix > 1
            && let Some(bank) = self.bank.as_deref_mut()
        {
            if bank.frontier() != self.next {
                return Err(Error::State("Qwen4 pool frontier".into()));
            }
            if bank.try_append_keys(
                &projected.keys[..prefix * k],
                &index.groups.key_gamma,
                self.cancelled,
            )? {
                projected.pooled = prefix;
            }
            if bank.frontier() != self.next + projected.pooled {
                return Err(Error::State("Qwen4 pooled key extent".into()));
            }
        }
        let key = &projected.keys[row * k..][..k];
        let query = if row < projected.first_selection {
            None
        } else if row < projected.first_sparse {
            Some(&mut [][..])
        } else {
            Some(&mut projected.queries[(row - projected.first_query) * q..][..q])
        };
        let selection = if row < projected.pooled {
            query.map(|_| index.groups.selection(self.next + 1, false))
        } else if let Some(bank) = self.bank.as_deref_mut() {
            index
                .groups
                .append_projected(bank, self.next, key, query.as_deref(), self.cancelled)?
        } else {
            index.groups.append(self.next, key, query)?
        };
        check_cancelled(self.cancelled)?;
        self.next += 1;
        self.failed = false;
        Ok(selection)
    }

    /// Advance this private layer only. No session or StateRoot publication.
    pub fn commit(self) -> Result<()> {
        self.validate()?;
        self.publish();
        Ok(())
    }

    pub(super) fn validate(&self) -> Result<usize> {
        check_cancelled(self.cancelled)?;
        if self.failed
            || self.next == self.index.position
            || self
                .bank
                .as_ref()
                .is_some_and(|b| b.frontier() != self.next)
        {
            return Err(Error::State("invalid indexer proposal".into()));
        }
        Ok(self.next)
    }

    pub(super) fn publish(self) {
        self.index.position = self.next;
        // The logical root alone publishes a device draft.
        if self.bank.is_none() {
            std::mem::swap(&mut self.index.partial, &mut self.index.groups.sum);
        }
    }
}

impl Geometry {
    fn prepare(&self, head: &mut [f32], gamma: &[f32], position: usize) -> Result<()> {
        let inv = crate::source_rms_inverse(head, gamma, self.eps)?;
        if inv == 0.0 {
            return Err(Error::Malformed("QSA RMS overflow".into()));
        }
        for (v, &w) in head.iter_mut().zip(gamma) {
            *v = (*v * inv) * w;
        }
        crate::source_rope_head(head, position, self.rotate, self.theta_scale);
        if head.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed("nonfinite QSA rotary output".into()));
        }
        Ok(())
    }
}

impl Groups {
    fn with_order(
        shape: Geometry,
        order: usize,
        query_gamma: Vec<f32>,
        key_gamma: Vec<f32>,
    ) -> Self {
        Self {
            shape,
            query_gamma,
            key_gamma,
            sum: Vec::new(),
            keys: Vec::new(),
            scores: Vec::new(),
            order: vec![0; order],
        }
    }

    fn new(
        shape: Geometry,
        capacity: usize,
        query_gamma: Vec<f32>,
        key_gamma: Vec<f32>,
    ) -> Result<Self> {
        let count = capacity / shape.ratio;
        Ok(Self {
            sum: vec![0.; shape.width],
            keys: slots(count * shape.width)?,
            scores: vec![0.; count],
            ..Self::with_order(shape, count, query_gamma, key_gamma)
        })
    }

    fn sparse(&self, visible: usize) -> bool {
        visible / self.shape.ratio > self.shape.limit
    }

    fn selection(&self, visible: usize, tied: bool) -> IndexSelection<'_> {
        let g = &self.shape;
        let (count, first) = if self.sparse(visible) {
            (g.limit, visible / g.ratio * g.ratio)
        } else {
            (0, 0)
        };
        IndexSelection {
            groups: &self.order[..count],
            ratio: g.ratio,
            tail: first..visible,
            tied,
        }
    }

    fn append_projected(
        &mut self,
        bank: &mut dyn PoolBank,
        position: usize,
        key: &[f32],
        query: Option<&[f32]>,
        cancelled: &AtomicBool,
    ) -> Result<Option<IndexSelection<'_>>> {
        let visible = position + 1;
        let complete = visible / self.shape.ratio;
        let (raw, count) = match query {
            Some(raw) if self.sparse(visible) => (raw, self.shape.limit),
            _ => (&[][..], 0),
        };
        let selected = &mut self.order[..count];
        // An unwritten ID must not silently reuse the preceding row's mask.
        selected.fill(usize::MAX);
        let tied = bank.append(
            PoolRow {
                key,
                key_gamma: &self.key_gamma,
                query: raw,
                query_gamma: &self.query_gamma,
                selected,
            },
            cancelled,
        )?;
        if (count == 0 && tied)
            || selected.last().is_some_and(|&id| id >= complete)
            || !selected.is_sorted_by(|a, b| a < b)
        {
            return Err(Error::State("invalid Qwen4 pool selection".into()));
        }
        Ok(query.map(|_| self.selection(visible, tied)))
    }

    fn append(
        &mut self,
        position: usize,
        key: &[f32],
        query: Option<&mut [f32]>,
    ) -> Result<Option<IndexSelection<'_>>> {
        let g = &self.shape;
        let visible = position + 1;
        let complete = visible / g.ratio;
        let end = complete * g.width;
        if position.is_multiple_of(g.ratio) {
            self.sum.copy_from_slice(key);
        } else {
            for (sum, &value) in self.sum.iter_mut().zip(key) {
                *sum += value;
                if !sum.is_finite() {
                    return Err(Error::Malformed("QSA group sum overflow".into()));
                }
            }
        }
        if visible.is_multiple_of(g.ratio) {
            // Initialize only reached groups; discard any unpublished suffix.
            self.keys.truncate(end - g.width);
            let scale = (g.ratio as f32).recip();
            self.keys.extend(self.sum.iter().map(|&sum| sum * scale));
            let pool = &mut self.keys[end - g.width..end];
            // Average raw projections first. RoPE belongs to the first
            // position of the group, not the token that completed it.
            g.prepare(pool, &self.key_gamma, visible - g.ratio)?;
            self.sum.fill(0.);
        }
        let Some(query) = query else {
            return Ok(None);
        };
        if !self.sparse(visible) {
            return Ok(Some(self.selection(visible, false)));
        }
        debug_assert_eq!(query.len(), g.width * g.heads);
        for head in query.chunks_exact_mut(g.width) {
            g.prepare(head, &self.query_gamma, position)?;
        }
        let scores = &mut self.scores[..complete];
        let scale = (g.width as f32).sqrt().recip();
        for (score, k) in scores
            .iter_mut()
            .zip(self.keys[..end].chunks_exact(g.width))
        {
            // GGML Haswell: ReLU then one FMA per head, not a
            // rescale of the final sum (or separate mul and add).
            *score = 0.;
            for head in query.chunks_exact(g.width) {
                let dot = source_dot_f32(head, k)?;
                if !dot.is_finite() {
                    return Err(Error::Malformed("nonfinite QSA dot".into()));
                }
                *score = dot.max(0.).mul_add(scale, *score);
            }
        }
        let tied = top_k_mask(scores, g.limit, &mut self.order[..complete])?;
        Ok(Some(self.selection(visible, tied)))
    }
}

#[cfg(test)]
mod tests;
