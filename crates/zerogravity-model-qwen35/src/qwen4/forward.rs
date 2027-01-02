//! A single contiguous, unpadded text sequence. All layers advance under
//! one SessionAuthority. Scratch beyond a committed frontier is invisible.
mod attention;
#[cfg(feature = "diagnostic-cpu-checkpoint")]
pub(super) mod checkpoint;
mod gdn;

use super::{
    Binding, Error, IndexAttempt, LayerType, LookupHistory, ResidualStack, Result, TextConfig,
    TextSource, WindowProjector, check_cancelled,
    indexer::LayerIndex,
    residual::PromptTiles,
    rows::{Projection, Rows},
    state::{self, Scope, StateReservation, extent},
};
use crate::session_root::{RootAttempt, RootBinding, SessionAuthority};
use attention::Attention;
use gdn::Gdn;
use std::sync::{Arc, atomic::AtomicBool};
use zerogravity_artifacts::source_weights::WindowWorkspace;
use zerogravity_core::resource_arbiter::ResourceArbiter;
use zerogravity_cpu::{ops::GgmlBatch, source::projection_batch_rows};

pub struct TextSession<'m> {
    binding: Binding<'m>,
    authority: SessionAuthority,
    ggml: bool,
    #[cfg(test)]
    pub(super) tile_limit: usize,
    residuals: ResidualStack<'m>,
    layers: Vec<Layer<'m>>,
    _workspace: WindowWorkspace,
    state: Arc<StateReservation>,
}

enum Layer<'m> {
    Linear(Gdn<'m>),
    Full(Attention<'m>, Box<LayerIndex<'m>>),
}

enum Pending<'a, 'm> {
    Linear(gdn::GdnAttempt<'a, 'm>),
    Full(&'a mut Attention<'m>, IndexAttempt<'a>),
}

/// Borrows the only publisher. Drop to roll back, including after readout.
#[must_use]
pub struct TextAttempt<'a, 'm> {
    authority: &'a mut SessionAuthority,
    root: RootAttempt,
    residuals: &'a mut ResidualStack<'m>,
    history: LookupHistory,
    layers: Vec<Pending<'a, 'm>>,
    logits: Option<Vec<f32>>,
    projector: Option<&'m dyn WindowProjector>,
    cancelled: &'a AtomicBool,
}

impl TextSource {
    /// Opt in before serving repeated readouts. All sessions share the
    /// admitted packed output tiles until the source model is dropped.
    pub fn retain_readout(&self, cancelled: &AtomicBool) -> Result<()> {
        self.output
            .retain_tiles(self.source(), &self.placement, cancelled)
    }

    // One lease for the traversal. Only CPU GGML groups complete logical
    // batches; reference and projected sessions retain bounded tiles.
    pub(super) fn prompt_tiles(
        &self,
        limit: usize,
        grouped: bool,
    ) -> Result<(PromptTiles, Option<WindowWorkspace>)> {
        self.traversal_tiles(limit, grouped, 1)
    }

    fn traversal_tiles(
        &self,
        limit: usize,
        grouped: bool,
        resident: usize,
    ) -> Result<(PromptTiles, Option<WindowWorkspace>)> {
        if limit <= 1 && !grouped {
            return Ok((PromptTiles::SINGLE, None));
        }
        let c = self.config();
        let (channels, inner) = c.linear_widths();
        let h = c.hidden_size;
        // Ranked outputs plus a dispatch record (two indices and a weight).
        let routes = c.num_experts_per_tok * (h + 8);
        let expert_width = h
            .max(2 * c.moe_intermediate_size)
            .max(c.shared_expert_intermediate_size);
        let width = (h * c.hc_count)
            .max(c.hc_lowrank + c.hc_count)
            .max(channels + inner)
            .max(2 * c.num_attention_heads * c.head_dim)
            .max(c.indexer_n_heads * c.indexer_head_dim)
            .max(c.num_experts)
            .max(expert_width)
            .max(routes.div_ceil(4))
            .max(256);
        let width = extent(width.into())?;
        let limit = limit.min(GgmlBatch::MICROBATCH_ROWS);
        let span = limit.min(projection_batch_rows(width));
        if span < 2 && !grouped {
            return Ok((PromptTiles::SINGLE, None));
        }
        // Even a single physical row of a larger routed batch uses the
        // grouped dispatch buffers, not the decode-only workspace.
        if span == 0 {
            return Err(Error::Limit("Qwen4 projection tile width".into()));
        }
        let striped = grouped && self.source().gguf_architecture().is_some();
        let wide = if striped {
            limit
        } else {
            // Bound the largest resident row plane as well as the row count.
            limit.min(resident).min((2 << 20) / width)
        };
        if wide > span {
            for parallel in [true, false].into_iter().filter(|p| !*p || striped) {
                match self.wide_prompt(wide, width, parallel) {
                    Ok((tiles, scratch)) => return Ok((tiles, Some(scratch))),
                    Err(Error::Resource(_) | Error::Limit(_)) => {}
                    Err(e) => return Err(e),
                }
            }
        }
        // At most 12 live planes (residual, mixer or trunk, packs and
        // row metadata) plus four planes for ranked MoE. Each <= 2 MiB.
        let routes = routes as usize;
        let words = 12 * width + routes;
        let bytes = span * 4 * words;
        // Reserve six expert planes while projecting. The sparse dispatcher
        // fits its result, live ranked rows and metadata into the remainder.
        let tiles = PromptTiles {
            projection: span,
            parallel_experts: false,
            expert_workspace: bytes - span * 4 * 6 * expert_width as usize,
        };
        // As in wide_prompt, admit a striped activation copy outside the
        // ranked backlog even when a routed group fits a single reader tile.
        let stripe = if striped { span * width * 4 } else { 0 };
        Ok((
            tiles,
            Some(self.source().reserve_workspace(bytes + stripe)?),
        ))
    }

    fn wide_prompt(
        &self,
        rows: usize,
        width: usize,
        parallel: bool,
    ) -> Result<(PromptTiles, WindowWorkspace)> {
        let source = self.source();
        let c = self.config();
        let mut tiles = PromptTiles::wide(c, rows)?;
        tiles.parallel_experts = parallel;
        // Concurrent reader stripes share one aggregate tile of selected rows.
        let readers = if parallel {
            rows
        } else {
            rows.min(projection_batch_rows(1))
        };
        let planes = (12 * rows + readers) as u128 * width as u128 * 4;
        let bytes = extent(planes + tiles.expert_workspace as u128)?;
        let scratch = source.reserve_backend_workspace(bytes)?;

        // Probe both live gather outputs, one decoded row and the larger
        // (ngram) permutation. Actual gathers and cold weight/scale windows
        // still admit their own leases, including on later microbatches.
        let row = 4 * c.hidden_size as usize;
        let order = 2 * u128::from(c.heads_per_ngram) * size_of::<[usize; 2]>() as u128;
        let gather = rows as u128 * (2 * row as u128 + order) + row as u128;
        let _gather = source.reserve_backend_workspace(extent(gather)?)?;
        let tile = source.projection_tile_bytes();
        let window = tile.max(4 * width).max(source.staging_chunk_bytes() + row);
        let readers = if parallel {
            zerogravity_cpu::ops::PARALLEL_EXPERTS
        } else {
            1
        };
        source.reserve_window_staging(std::iter::repeat_n([window, tile], readers).flatten())?;
        Ok((tiles, scratch))
    }

    /// Raw IDs, fixed vector reductions. Retains the serial replay control.
    pub fn session(&self, capacity: usize, cancelled: &AtomicBool) -> Result<TextSession<'_>> {
        Binding::Borrowed(self).bind_session(capacity, false, cancelled)
    }

    /// Reference arithmetic with borrowed projections and resident recurrent
    /// and attention state. The session owns the sole publication authority.
    pub fn projected_session<'m>(
        &'m self,
        capacity: usize,
        projector: &'m dyn WindowProjector,
        cancelled: &AtomicBool,
    ) -> Result<TextSession<'m>> {
        if !projector.source().same_issuer(self.source()) {
            return Err(Error::State("Qwen4 projector source mismatch".into()));
        }
        Binding::Projected(self, projector).bind_session(capacity, false, cancelled)
    }

    /// GGUF only: logical GGML reductions for single-output generation.
    /// Each call supplies complete microbatches: expert counts are not
    /// known until routing the entire microbatch at each layer.
    pub fn ggml_session(&self, capacity: usize, cancelled: &AtomicBool) -> Result<TextSession<'_>> {
        Binding::Borrowed(self).bind_session(capacity, true, cancelled)
    }
}

impl<'m> Binding<'m> {
    pub(super) fn bind_session(
        &self,
        capacity: usize,
        ggml: bool,
        cancelled: &AtomicBool,
    ) -> Result<TextSession<'m>> {
        check_cancelled(cancelled)?;
        let model = self.model();
        let source = model.source();
        let projector = self.projector();
        if ggml && projector.is_some() {
            return Err(Error::Unsupported(
                "Qwen4 projected sessions require reference math".into(),
            ));
        }
        if ggml && source.gguf_architecture().is_none() {
            return Err(Error::Unsupported(
                "Qwen4 GGML sessions require a GGUF source".into(),
            ));
        }
        let c = model.config();
        let authority = SessionAuthority::new(source.source_identity())?;
        let scope = if projector.is_some() {
            Scope::Projected(capacity)
        } else {
            Scope::Session(capacity)
        };
        let state = StateReservation::admit(model, scope)?;
        let rows = self.rows(GgmlBatch::Reference, cancelled);
        let count = c.layer_types.len();
        let workspace = source.reserve_operator_buffers(
            extent(4 * u128::from(c.vocab_size))?,
            count * (size_of::<Layer>() + size_of::<Pending>())
                + state.attention_layers * size_of::<LayerIndex>()
                + 4 * c.hidden_size as usize,
        )?;
        let residuals =
            self.bind_residuals(Arc::clone(&state), cancelled, Some(authority.binding()))?;
        let mut layers = Vec::with_capacity(count);
        for (i, kind) in c.layer_types.iter().enumerate() {
            check_cancelled(cancelled)?;
            layers.push(match kind {
                LayerType::LinearAttention => Layer::Linear(Gdn::bind(
                    &rows,
                    c,
                    i,
                    &state,
                    projector,
                    authority.binding(),
                )?),
                LayerType::FullAttention => Layer::Full(
                    Attention::bind(
                        &rows,
                        c,
                        i,
                        &state,
                        ggml || source.gguf_architecture().is_none(),
                        projector,
                        authority.binding(),
                    )?,
                    Box::new(self.bind_layer_index(
                        i,
                        Arc::clone(&state),
                        authority.binding(),
                        cancelled,
                    )?),
                ),
            });
        }
        check_cancelled(cancelled)?;
        Ok(TextSession {
            binding: self.clone(),
            authority,
            ggml,
            #[cfg(test)]
            tile_limit: usize::MAX,
            state,
            residuals,
            layers,
            _workspace: workspace,
        })
    }
}

impl<'m> TextSession<'m> {
    #[cfg(test)]
    pub(super) fn limit_gather_span(&mut self, tokens: usize) {
        assert!((1..=self.residuals.gather_span).contains(&tokens));
        self.residuals.gather_span = tokens;
    }

    pub fn binding(&self) -> RootBinding {
        self.authority.binding()
    }

    /// Bitwise comparison of the committed payload, excluding session IDs,
    /// capacity, drafts and unpublished KV or compressed-key suffixes.
    #[cfg(feature = "diagnostic-cpu-checkpoint")]
    pub fn same_committed_state(&self, other: &TextSession<'_>) -> Result<bool> {
        let end = self.binding().frontier();
        let source = self.binding.model().source();
        if !source.same_issuer(other.binding.model().source())
            || end != other.binding().frontier()
            || !self
                .residuals
                .same_state(&other.residuals, self.binding(), other.binding())?
            || self.layers.len() != other.layers.len()
        {
            return Ok(false);
        }
        let mut left = gdn::Readback::new(self)?;
        let mut right = gdn::Readback::new(other)?;
        for (a, b) in self.layers.iter().zip(&other.layers) {
            let same = match (a, b) {
                (Layer::Linear(a), Layer::Linear(b)) => {
                    super::same_words(left.committed(a)?, right.committed(b)?)
                }
                (Layer::Full(a, i), Layer::Full(b, j)) => {
                    a.same_prefix(b, self.binding(), other.binding())?
                        && i.same_state(j, self.binding(), other.binding())?
                }
                _ => false,
            };
            if !same {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Project the last token only, after the entire proposed prefix.
    pub fn prepare<'a>(
        &'a mut self,
        tokens: &[u32],
        cancelled: &'a AtomicBool,
    ) -> Result<TextAttempt<'a, 'm>> {
        self.advance(tokens, true, cancelled)
    }

    /// Intermediate chunks still validate and publish all state domains.
    pub fn prefill_without_logits(
        &mut self,
        tokens: &[u32],
        cancelled: &AtomicBool,
    ) -> Result<RootBinding> {
        self.advance(tokens, false, cancelled)?.commit()
    }

    pub(super) fn advance<'a>(
        &'a mut self,
        tokens: &[u32],
        readout: bool,
        cancelled: &'a AtomicBool,
    ) -> Result<TextAttempt<'a, 'm>> {
        check_cancelled(cancelled)?;
        let root = self.authority.begin_advance(tokens.len() as u64)?;
        if root.frontier() > self.state.capacity as u64 {
            return Err(Error::Limit("Qwen4 context exhausted".into()));
        }
        let base = root.base().frontier();
        if self.residuals.position() != base {
            return Err(Error::State("Qwen4 residual frontier".into()));
        }
        let gather = if self.ggml {
            tokens.len().min(GgmlBatch::MICROBATCH_ROWS)
        } else {
            self.residuals.gather_span
        };
        let limit = tokens.len().min(gather);
        #[cfg(test)]
        let limit = limit.min(self.tile_limit);
        let model = self.binding.model();
        let mut residuals =
            self.residuals
                .begin_windowed(tokens, gather, cancelled, Some(root.base()))?;
        // Release temporary gather storage before admission. No layer has run.
        let resident = self
            .binding
            .projector()
            .map_or(1, WindowProjector::prompt_rows);
        let (tiles, scratch) =
            model.traversal_tiles(limit, self.ggml && tokens.len() > 1, resident)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &mut self.layers {
            check_cancelled(cancelled)?;
            layers.push(match layer {
                Layer::Linear(gdn) => Pending::Linear(gdn.begin(root.base())),
                Layer::Full(attention, index) => {
                    let index = index.begin(&self.authority, cancelled)?;
                    attention.begin(&self.authority)?;
                    Pending::Full(attention, index)
                }
            });
        }
        let c = model.config();
        let mut remaining = tokens.len();
        let hidden = loop {
            let (batch, logical) = if self.ggml {
                GgmlBatch::prompt_at(tokens.len() - remaining, tokens.len())?
            } else {
                (GgmlBatch::Reference, tiles.projection)
            };
            let (count, last) = residuals.step_rows(
                logical,
                tiles,
                batch,
                readout && remaining <= logical,
                |i, rows, input, first| match &mut layers[i] {
                    Pending::Linear(gdn) => gdn.step(rows, c, input, first),
                    Pending::Full(attention, index) => attention.step(rows, c, index, input, first),
                },
            )?;
            remaining -= count;
            if remaining == 0 {
                break last;
            }
        };
        drop(scratch);
        let batch = if self.ggml {
            GgmlBatch::Vector
        } else {
            GgmlBatch::Reference
        };
        let rows = self.binding.rows(batch, cancelled);
        let logits = hidden
            .map(|hidden| rows.project(&model.output, hidden))
            .transpose()?;
        let history = residuals.validate()?;
        drop(residuals);
        Ok(TextAttempt {
            authority: &mut self.authority,
            root,
            residuals: &mut self.residuals,
            history,
            layers,
            logits,
            projector: self.binding.projector(),
            cancelled,
        })
    }
}

impl TextAttempt<'_, '_> {
    pub fn logits(&self) -> Option<&[f32]> {
        self.logits.as_deref()
    }

    pub fn commit(mut self) -> Result<RootBinding> {
        let end = self.root.frontier();
        if self.history.position() != end {
            return Err(Error::State("Qwen4 incomplete residual stack".into()));
        }
        for layer in &self.layers {
            let complete = match layer {
                Pending::Linear(gdn) => gdn.complete(&self.root),
                Pending::Full(attention, index) => {
                    index.validate()? as u64 == end && attention.complete(end as usize)
                }
            };
            if !complete {
                return Err(Error::State("Qwen4 incomplete attention history".into()));
            }
        }
        let key = self
            .projector
            .map(WindowProjector::physical_key)
            .transpose()?;
        check_cancelled(self.cancelled)?;
        let transition = self.authority.prepare_publish(self.root)?;
        // Only selectors, history swaps and publication after the final check.
        // Drain borrowed entries; banks and allocations survive the unlock.
        let publish = || {
            if let Some(projector) = self.projector {
                projector.check_publication()?;
            }
            check_cancelled(self.cancelled)?;
            self.residuals.publish(self.history);
            for layer in self.layers.drain(..) {
                match layer {
                    Pending::Linear(gdn) => gdn.publish(),
                    Pending::Full(_, index) => index.publish(),
                }
            }
            Ok(transition.commit())
        };
        match key {
            Some(key) => ResourceArbiter::process_shared().with_unfenced(&key, publish),
            None => publish(),
        }
    }
}
