//! Causal text QSA, following llama.cpp models/qwen4exp.cpp and GGML's
//! lightning indexer. A single contiguous, unpadded sequence per layer.
//! Selected groups restrict this query only; later queries can select them again.
use super::{Error, LayerType, Result, TextSource, VerifiedTensorSource};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use zerogravity_artifacts::{
    codecs::dequantize,
    source_weights::{VerifiedMatrix, WindowWorkspace},
};
use zerogravity_core::accelerator::program::MatrixAxes;
use zerogravity_cpu::{ops::top_k_mask, source::project_gguf_window};

/// Compressed keys are append-only. The unfinished group has two sums:
/// the accepted prefix and the current private attempt.
pub struct Indexer {
    layer: usize,
    q: VerifiedMatrix,
    k: VerifiedMatrix,
    groups: Groups,
    position: usize,
    partial: Vec<f32>,
    capacity: usize,
    workspace: WindowWorkspace,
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
        let c = self.config();
        if c.layer_types.get(layer) != Some(&LayerType::FullAttention) {
            return Err(Error::Unsupported("Qwen4 layer has no text indexer".into()));
        }
        if capacity == 0
            || capacity as u64 > c.max_position_embeddings
            || capacity - 1 > i32::MAX as usize
        {
            return Err(Error::Limit("Qwen4 indexer context".into()));
        }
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
        let name = |role: &str| format!("blk.{layer}.indexer.{role}.weight");
        let source = self.source();
        let q = source.matrix(&name("q_proj"), MatrixAxes::InputOutput)?;
        let k = source.matrix(&name("k_proj"), MatrixAxes::InputOutput)?;
        let n = (capacity / shape.ratio) as u64;
        // Pooled rows, two sums, two gamma vectors, q/k results and a
        // conservative F32-width allowance for the transient Q8 activation.
        let words = (n + 5 + c.indexer_n_heads) * c.indexer_head_dim + c.hidden_size;
        let bytes = words * 4 + n * (4 + size_of::<usize>() as u64);
        let workspace = source.reserve_workspace(
            usize::try_from(bytes).map_err(|_| Error::Limit("indexer workspace size".into()))?,
        )?;
        let norm = |role: &str| -> Result<Vec<f32>> {
            let gamma = source.parameter(&name(role))?;
            let w = source.read_parameter_cancellable(&gamma, 0..gamma.elements(), cancelled)?;
            let values = dequantize(gamma.tensor().kind, w.as_slice(), gamma.elements())?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(Error::Malformed("nonfinite QSA norm".into()));
            }
            Ok(values)
        };
        let partial = vec![0.; shape.width];
        let groups = Groups::new(shape, capacity, norm("q_norm")?, norm("k_norm")?);
        check_cancelled(cancelled)?;
        Ok(Indexer {
            layer,
            q,
            k,
            groups,
            position: 0,
            partial,
            capacity,
            workspace,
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

impl IndexAttempt<'_> {
    /// Consume the same mixed hidden row used by the main Q/K/V projections.
    /// A failed row invalidates the entire proposal, including earlier rows.
    pub fn push(&mut self, hidden: &[f32]) -> Result<IndexSelection<'_>> {
        if self.failed {
            return Err(Error::State("failed indexer proposal".into()));
        }
        self.failed = true;
        check_cancelled(self.cancelled)?;
        let index = &mut *self.index;
        if self.next >= index.capacity {
            return Err(Error::Limit("indexer capacity".into()));
        }
        if hidden.len() != index.k.columns() || hidden.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed("indexer hidden row".into()));
        }
        let project = |matrix: &VerifiedMatrix| {
            let window =
                index
                    .source()
                    .read_rows_cancellable(matrix, 0..matrix.rows(), self.cancelled)?;
            project_gguf_window(&window, hidden)
        };
        let key = project(&index.k)?;
        // No ranking can change a fully visible prefix. Keys are still
        // retained because a future query may be the first sparse one.
        let mut query = if index.groups.sparse(self.next + 1) {
            project(&index.q)?
        } else {
            Vec::new()
        };
        let selection = index.groups.append(self.next, &key, &mut query)?;
        check_cancelled(self.cancelled)?;
        self.next += 1;
        self.failed = false;
        Ok(selection)
    }

    /// Advance this private layer only. No session or StateRoot publication.
    pub fn commit(self) -> Result<()> {
        check_cancelled(self.cancelled)?;
        if self.failed || self.next == self.index.position {
            return Err(Error::State("invalid indexer proposal".into()));
        }
        self.index.position = self.next;
        std::mem::swap(&mut self.index.partial, &mut self.index.groups.sum);
        Ok(())
    }
}

fn check_cancelled(flag: &AtomicBool) -> Result<()> {
    if flag.load(Ordering::Acquire) {
        Err(Error::State("Qwen4 indexer cancelled".into()))
    } else {
        Ok(())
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
    fn new(shape: Geometry, capacity: usize, query_gamma: Vec<f32>, key_gamma: Vec<f32>) -> Self {
        let count = capacity / shape.ratio;
        Self {
            sum: vec![0.; shape.width],
            keys: vec![0.; count * shape.width],
            scores: vec![0.; count],
            order: vec![0; count],
            shape,
            query_gamma,
            key_gamma,
        }
    }
    fn sparse(&self, visible: usize) -> bool {
        visible / self.shape.ratio > self.shape.limit
    }

    fn append(
        &mut self,
        position: usize,
        key: &[f32],
        query: &mut [f32],
    ) -> Result<IndexSelection<'_>> {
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
            let pool = &mut self.keys[end - g.width..end];
            let scale = (g.ratio as f32).recip();
            for (v, &sum) in pool.iter_mut().zip(&self.sum) {
                *v = sum * scale;
            }
            // Average raw projections first. RoPE belongs to the first
            // position of the group, not the token that completed it.
            g.prepare(pool, &self.key_gamma, visible - g.ratio)?;
            self.sum.fill(0.);
        }
        if !self.sparse(visible) {
            return Ok(IndexSelection {
                groups: &[],
                ratio: g.ratio,
                tail: 0..visible,
                tied: false,
            });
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
                let dot = crate::source_dot_f32(head, k);
                if !dot.is_finite() {
                    return Err(Error::Malformed("nonfinite QSA dot".into()));
                }
                *score = dot.max(0.).mul_add(scale, *score);
            }
        }
        let tied = top_k_mask(scores, g.limit, &mut self.order[..complete])?;
        Ok(IndexSelection {
            groups: &self.order[..g.limit],
            ratio: g.ratio,
            tail: complete * g.ratio..visible,
            tied,
        })
    }
}

#[cfg(test)]
mod tests;
