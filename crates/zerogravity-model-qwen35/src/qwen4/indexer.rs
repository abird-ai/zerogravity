//! Causal text QSA, following llama.cpp models/qwen4exp.cpp and GGML's
//! lightning indexer. A single contiguous, unpadded sequence per layer.
//! Selected groups restrict this query only; later queries can select them again.
use super::{
    Binding, Error, LayerType, Result, TextSource, VerifiedTensorSource, check_cancelled,
    rows::{Input, Projection, Rows},
    state::{Scope, StateReservation, extent, slots},
};
use std::ops::Range;
use std::sync::{Arc, atomic::AtomicBool};
use zerogravity_artifacts::source_weights::WindowWorkspace;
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

pub struct IndexAttempt<'a> {
    index: &'a mut Indexer,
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
impl Indexer {
    pub(super) fn same_state(&self, other: &Self) -> bool {
        let shape = &self.groups.shape;
        let end = self.position / shape.ratio * shape.width;
        self.position == other.position
            && super::same_words(&self.partial, &other.partial)
            && self.groups.keys.len() >= end
            && other.groups.keys.len() >= end
            && super::same_words(&self.groups.keys[..end], &other.groups.keys[..end])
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

impl Binding<'_> {
    pub(super) fn bind_indexer(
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
        // Scores and ranking remain scratch, not compressed history.
        // Two gammas, K and the activation. Q retains the full projection
        // allocation even after splitting off K on original sources.
        let count = state.capacity / shape.ratio;
        let words = 3 * c.indexer_head_dim + qk.rows() as u64 + c.hidden_size;
        let workspace = rows.source.reserve_workspace(extent(
            u128::from(words) * 4 + count as u128 * (4 + size_of::<usize>() as u128),
        )?)?;
        let partial = vec![0.; shape.width];
        let groups = Groups::new(
            shape,
            state.capacity,
            rows.parameter(&role("q_norm"))?,
            rows.parameter(&role("k_norm"))?,
        )?;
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

impl Indexer {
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
            cancelled,
            next,
            failed: false,
        }
    }
}

pub(super) struct Projected {
    keys: Vec<f32>,
    queries: Vec<f32>,
    first_selection: usize,
    first_sparse: usize,
    // Row zero of the query buffer: the sparse suffix on GGUF, the full tile on native.
    first_query: usize,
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
        self.failed = true;
        check_cancelled(self.cancelled)?;
        let index = &mut *self.index;
        let k = index.groups.shape.width;
        let q = index.groups.shape.heads * k;
        let key = &projected.keys[row * k..][..k];
        let query = if row < projected.first_selection {
            None
        } else if row < projected.first_sparse {
            Some(&mut [][..])
        } else {
            Some(&mut projected.queries[(row - projected.first_query) * q..][..q])
        };
        let selection = index.groups.append(self.next, key, query)?;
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
        if self.failed || self.next == self.index.position {
            return Err(Error::State("invalid indexer proposal".into()));
        }
        Ok(self.next)
    }

    pub(super) fn publish(self) {
        self.index.position = self.next;
        std::mem::swap(&mut self.index.partial, &mut self.index.groups.sum);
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
            order: vec![0; count],
            shape,
            query_gamma,
            key_gamma,
        })
    }
    fn sparse(&self, visible: usize) -> bool {
        visible / self.shape.ratio > self.shape.limit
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
            return Ok(Some(IndexSelection {
                groups: &[],
                ratio: g.ratio,
                tail: 0..visible,
                tied: false,
            }));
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
        Ok(Some(IndexSelection {
            groups: &self.order[..g.limit],
            ratio: g.ratio,
            tail: complete * g.ratio..visible,
            tied,
        }))
    }
}

#[cfg(test)]
mod tests;
