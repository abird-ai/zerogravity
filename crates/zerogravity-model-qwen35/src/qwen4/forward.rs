//! A single contiguous, unpadded text sequence. All layers advance under
//! one SessionAuthority. Scratch beyond a committed frontier is invisible.
mod attention;
mod gdn;

use super::{
    Binding, Error, IndexAttempt, Indexer, LayerType, LookupHistory, ResidualStack, Result,
    TextConfig, TextSource, check_cancelled,
    residual::PromptTiles,
    rows::Rows,
    state::{self, Scope, StateReservation, extent},
};
use crate::session_root::{RootAttempt, RootBinding, SessionAuthority};
use attention::Attention;
use gdn::Gdn;
use std::sync::{Arc, atomic::AtomicBool};
use zerogravity_artifacts::source_weights::{VerifiedProjection, WindowWorkspace};
use zerogravity_cpu::ops::GgmlBatch;

pub struct TextSession<'m> {
    binding: Binding<'m>,
    authority: SessionAuthority,
    ggml: bool,
    #[cfg(test)]
    pub(super) tile_limit: usize,
    residuals: ResidualStack<'m>,
    layers: Vec<Layer>,
    _workspace: WindowWorkspace,
    state: Arc<StateReservation>,
}

enum Layer {
    Linear(Gdn),
    Full(Attention, Box<Indexer>),
}

enum Pending<'a> {
    Linear(&'a mut Gdn),
    Full(&'a mut Attention, IndexAttempt<'a>),
}

/// Borrows the only publisher. Drop to roll back, including after readout.
#[must_use]
pub struct TextAttempt<'a, 'm> {
    authority: &'a mut SessionAuthority,
    root: RootAttempt,
    residuals: &'a mut ResidualStack<'m>,
    history: LookupHistory,
    layers: Vec<Pending<'a>>,
    logits: Option<Vec<f32>>,
    cancelled: &'a AtomicBool,
}

impl TextSource {
    /// Opt in before serving repeated readouts. All sessions share the
    /// admitted packed output tiles until the source model is dropped.
    pub fn retain_readout(&self, cancelled: &AtomicBool) -> Result<()> {
        self.output.retain_tiles(self.source(), cancelled)
    }

    // One temporary tile for the entire traversal. The session already
    // admits the scalar recurrence, attention scores, and output row.
    fn prompt_tiles(
        &self,
        limit: usize,
        grouped: bool,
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
        let span = limit.min(zerogravity_cpu::source::projection_batch_rows(width));
        if span < 2 && !grouped {
            return Ok((PromptTiles::SINGLE, None));
        }
        // Even a single physical row of a larger routed batch uses the
        // grouped dispatch buffers, not the decode-only workspace.
        if span == 0 {
            return Err(Error::Limit("Qwen4 projection tile width".into()));
        }
        // At most 12 live planes (residual, mixer or trunk, packs and
        // row metadata) plus four planes for ranked MoE. Each <= 2 MiB.
        let routes = routes as usize;
        let words = 12 * width + routes;
        let bytes = span * 4 * words;
        // Ranked rows overlap one expert tile, not the widest trunk tile.
        // Reserve six expert planes and the selected row references while
        // projecting. During reduction only the ranked rows and output overlap.
        let refs = size_of::<&[f32]>() / size_of::<f32>();
        let dispatch_words = span * (words - refs);
        let projecting = (dispatch_words - span * 6 * expert_width as usize) / routes;
        let reducing = dispatch_words / (routes + h as usize);
        let tiles = PromptTiles {
            projection: span,
            dispatch: projecting.min(reducing),
        };
        Ok((tiles, Some(self.source().reserve_workspace(bytes)?)))
    }

    /// Raw IDs, fixed vector reductions. Retains the serial replay control.
    pub fn session(&self, capacity: usize, cancelled: &AtomicBool) -> Result<TextSession<'_>> {
        Binding::Borrowed(self).bind_session(capacity, false, cancelled)
    }

    /// Logical GGML reductions for ordinary single-output generation.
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
        let c = model.config();
        let state = StateReservation::admit(model, Scope::Session(capacity))?;
        let source = model.source();
        let rows = Rows {
            source,
            cancelled,
            batch: GgmlBatch::Vector,
        };
        let count = c.layer_types.len();
        let workspace = source.reserve_operator_buffers(
            extent(4 * u128::from(c.vocab_size))?,
            count * (size_of::<Layer>() + size_of::<Pending>())
                + state.attention_layers * size_of::<Indexer>()
                + 4 * c.hidden_size as usize,
        )?;
        let residuals = self.bind_residuals(Arc::clone(&state), cancelled)?;
        let mut layers = Vec::with_capacity(count);
        for (i, kind) in c.layer_types.iter().enumerate() {
            check_cancelled(cancelled)?;
            layers.push(match kind {
                LayerType::LinearAttention => Layer::Linear(Gdn::bind(&rows, c, i, &state)?),
                LayerType::FullAttention => Layer::Full(
                    Attention::bind(&rows, c, i, &state, ggml)?,
                    Box::new(model.bind_indexer(i, Arc::clone(&state), cancelled)?),
                ),
            });
        }
        check_cancelled(cancelled)?;
        Ok(TextSession {
            binding: self.clone(),
            authority: SessionAuthority::new(source.source_identity())?,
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

    fn advance<'a>(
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
        let mut residuals = self.residuals.begin_windowed(tokens, gather, cancelled)?;
        let limit = tokens.len().min(gather);
        #[cfg(test)]
        let limit = limit.min(self.tile_limit);
        let model = self.binding.model();
        let (tiles, scratch) = model.prompt_tiles(limit, self.ggml && tokens.len() > 1)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &mut self.layers {
            check_cancelled(cancelled)?;
            layers.push(match layer {
                Layer::Linear(gdn) => {
                    gdn.begin();
                    Pending::Linear(gdn)
                }
                Layer::Full(attention, index) => {
                    if index.position() as u64 != base {
                        return Err(Error::State("Qwen4 indexer frontier".into()));
                    }
                    attention.begin(index.position())?;
                    Pending::Full(attention, index.begin(cancelled))
                }
            });
        }
        let c = model.config();
        let mut remaining = tokens.len();
        let hidden = loop {
            let logical = if self.ggml {
                remaining.min(gather)
            } else {
                tiles.projection
            };
            let batch = if self.ggml {
                GgmlBatch::for_rows(logical)
            } else {
                GgmlBatch::Reference
            };
            let (count, last) = residuals.step_rows(
                logical,
                tiles,
                batch,
                readout && remaining <= logical,
                |i, rows, input, output| match &mut layers[i] {
                    Pending::Linear(gdn) => gdn.step(rows, c, input),
                    Pending::Full(attention, index) => {
                        attention.step(rows, c, index, input, output)
                    }
                },
            )?;
            remaining -= count;
            if remaining == 0 {
                break last;
            }
        };
        drop(scratch);
        let rows = Rows {
            source: model.source(),
            cancelled,
            batch: if self.ggml {
                GgmlBatch::Vector
            } else {
                GgmlBatch::Reference
            },
        };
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
            cancelled,
        })
    }
}

impl TextAttempt<'_, '_> {
    pub fn logits(&self) -> Option<&[f32]> {
        self.logits.as_deref()
    }

    pub fn commit(self) -> Result<RootBinding> {
        let end = self.root.frontier();
        if self.history.position() != end {
            return Err(Error::State("Qwen4 incomplete residual stack".into()));
        }
        for layer in &self.layers {
            if let Pending::Full(attention, index) = layer
                && (index.validate()? as u64 != end || !attention.complete(end as usize))
            {
                return Err(Error::State("Qwen4 incomplete attention history".into()));
            }
        }
        check_cancelled(self.cancelled)?;
        let transition = self.authority.prepare_publish(self.root)?;
        // No more checks, allocation, cancellation points or failure paths.
        self.residuals.publish(self.history);
        for layer in self.layers {
            match layer {
                Pending::Linear(gdn) => gdn.publish(),
                Pending::Full(_, index) => index.publish(),
            }
        }
        Ok(transition.commit())
    }
}
