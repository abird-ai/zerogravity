//! Qwen4 text residual path, following llama.cpp models/qwen4exp.cpp.
//! The attention/GDN operator is supplied by the traversal. This component
//! advances only its private PLE state, never the session frontier.
mod experts;
mod ple;

use super::{
    Binding, Error, Lookup, LookupHistory, Result, TextConfig, TextSource, check_cancelled,
    rows::{Projection, Rows},
    state::{Scope, StateReservation},
};
use experts::Experts;
use ple::Ple;
use std::sync::{Arc, atomic::AtomicBool};
use zerogravity_artifacts::source_weights::{
    GatheredRows, VerifiedMatrix, WindowMix, WindowWorkspace,
};
use zerogravity_core::{
    accelerator::{WindowTransform, program::MatrixAxes},
    optimization::{CausalTail, OutputRows},
    session_root::RootBinding,
};
use zerogravity_cpu::ops::{GgmlBatch, grouped_expert_dispatch_bytes};

#[derive(Clone, Copy)]
pub(super) struct PromptTiles {
    pub projection: usize,
    pub expert_workspace: usize,
    pub parallel_experts: bool,
}

impl PromptTiles {
    pub const SINGLE: Self = Self {
        projection: 1,
        expert_workspace: 0,
        parallel_experts: false,
    };

    pub fn wide(c: &TextConfig, projection: usize) -> Result<Self> {
        let k = c.num_experts_per_tok as usize;
        let dispatch = grouped_expert_dispatch_bytes(projection, k)?;
        // At most k-1 pending rows and one result per token. Two indices
        // per rank cover both the peak pass and saved/next/free lists.
        let rank = 4 * u128::from(c.hidden_size) + 2 * size_of::<usize>() as u128;
        let bytes = dispatch as u128 + projection as u128 * k as u128 * rank;
        Ok(Self {
            projection,
            expert_workspace: super::state::extent(bytes)?,
            parallel_experts: false,
        })
    }
}

pub struct ResidualStack<'m> {
    binding: Binding<'m>,
    embedding: VerifiedMatrix,
    pub(super) gather_span: usize,
    layers: Vec<Layer>,
    head: Mixer,
    ple: Ple<'m>,
    history: LookupHistory,
    output: Vec<f32>,
    _workspace: WindowWorkspace,
    _state: Arc<StateReservation>,
}

struct Layer {
    attention: Mixer,
    ffn: Mixer,
    experts: Experts,
}

pub struct ResidualAttempt<'a, 'm> {
    stack: &'a mut ResidualStack<'m>,
    cancelled: &'a AtomicBool,
    chunks: std::slice::Chunks<'a, u32>,
    window: Option<(GatheredRows, Lookup)>,
    history: LookupHistory,
    row: usize,
    failed: bool,
}

impl TextSource {
    /// Bind a private, single-sequence stack. Only norms and the short
    /// convolution stay decoded. Routed weights are read by selected plane.
    pub fn residuals(&self, cancelled: &AtomicBool) -> Result<ResidualStack<'_>> {
        check_cancelled(cancelled)?;
        Binding::Borrowed(self).bind_residuals(
            StateReservation::admit(self, Scope::Residuals)?,
            cancelled,
            None,
        )
    }
}

impl<'m> Binding<'m> {
    pub(super) fn bind_residuals(
        &self,
        state: Arc<StateReservation>,
        cancelled: &AtomicBool,
        base: Option<RootBinding>,
    ) -> Result<ResidualStack<'m>> {
        let model = self.model();
        let c = model.config();
        let n = c.layer_types.len() as u64;
        let h = c.hidden_size;
        let wide = h * c.hc_count;
        // Bound dimensions were checked by config::bind. Two norms/layer,
        // head, three PLE norms and taps. Delay banks are recurrent state.
        let resident = (2 * n + 4 + c.ple_conv_kernel_size) * wide;
        // Single-row floor (prompt tiles reserve separately): residual,
        // PLE or mixer temporaries, mixed input,
        // block result, hidden pack and routed intermediates (one expert
        // and its down pack live; each pack fits its F32 input allowance).
        let intermediate = c
            .moe_intermediate_size
            .max(c.shared_expert_intermediate_size);
        let scratch = 6 * wide + 4 * h + 2 * c.hc_lowrank + 4 * intermediate + 4 * c.num_experts;
        let bytes = (resident + scratch) * 4 + n * size_of::<Layer>() as u64;
        let workspace = model.source.reserve_operator_buffers(
            h as usize * 4,
            usize::try_from(bytes).map_err(|_| Error::Limit("Qwen4 residual workspace".into()))?,
        )?;
        let rows = self.rows(GgmlBatch::Reference, cancelled);
        let axes = if rows.source.gguf_architecture().is_some() {
            MatrixAxes::InputOutput
        } else {
            MatrixAxes::OutputInput
        };
        let embedding = rows.source.matrix(&rows.weight("token_embd")?, axes)?;
        let gather_span = embedding
            .max_gather_rows()
            .min(model.lookup.max_gather_tokens());
        if gather_span == 0 {
            return Err(Error::Limit("Qwen4 prompt gather width".into()));
        }
        let mut layers = Vec::with_capacity(n as usize);
        for i in 0..n {
            layers.push(Layer {
                attention: Mixer::bind(&rows, &format!("blk.{i}.hc_attn"), true)?,
                ffn: Mixer::bind(&rows, &format!("blk.{i}.hc_ffn"), true)?,
                experts: Experts::bind(&rows, i)?,
            });
        }
        let head = Mixer::bind(&rows, "output_hc", false)?;
        let ple = Ple::bind(self, &rows, &state, base)?;
        check_cancelled(cancelled)?;
        Ok(ResidualStack {
            binding: self.clone(),
            embedding,
            gather_span,
            layers,
            head,
            ple,
            history: model.initial_history(),
            _state: state,
            output: vec![0.; h as usize],
            _workspace: workspace,
        })
    }
}

impl<'m> ResidualStack<'m> {
    pub fn position(&self) -> u64 {
        self.history.position()
    }

    /// Gather token and n-gram rows from the same issuer and token sequence.
    /// Failed or dropped attempts publish neither token nor convolution history.
    pub fn begin<'a>(
        &'a mut self,
        tokens: &'a [u32],
        cancelled: &'a AtomicBool,
    ) -> Result<ResidualAttempt<'a, 'm>> {
        self.begin_windowed(tokens, self.gather_span, cancelled, None)
    }

    pub(super) fn begin_windowed<'a>(
        &'a mut self,
        tokens: &'a [u32],
        gather: usize,
        cancelled: &'a AtomicBool,
        base: Option<RootBinding>,
    ) -> Result<ResidualAttempt<'a, 'm>> {
        check_cancelled(cancelled)?;
        if gather > self.gather_span {
            return Err(Error::Limit(
                "Qwen4 logical batch exceeds gather capacity".into(),
            ));
        }
        // A single window is already validated in lookup. Reject an invalid
        // suffix of a longer proposal before gathering even its first row.
        if tokens.is_empty() || tokens.len() > gather {
            self.binding.model().lookup_end(self.history, tokens)?;
        }
        self.ple.begin(base)?;
        let mut attempt = ResidualAttempt {
            chunks: tokens.chunks(gather),
            history: self.history,
            stack: self,
            cancelled,
            window: None,
            row: 0,
            failed: false,
        };
        attempt.gather()?;
        Ok(attempt)
    }

    #[cfg(feature = "diagnostic-cpu-checkpoint")]
    pub(super) fn same_state(
        &self,
        other: &Self,
        base: RootBinding,
        other_base: RootBinding,
    ) -> Result<bool> {
        let lanes = self.binding.model().config().ngram_size;
        if self.history != other.history || lanes != other.binding.model().config().ngram_size {
            return Ok(false);
        }
        // Verify untouched initial planes as well as committed writes.
        let mut left = ple::Readback::new(self, base)?;
        let mut right = ple::Readback::new(other, other_base)?;
        for lane in 0..lanes as usize {
            if !super::same_words(left.lane(lane)?, right.lane(lane)?) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn publish(&mut self, history: LookupHistory) {
        self.history = history;
        self.ple.publish();
    }
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
impl<'m> ResidualStack<'m> {
    pub(super) fn project_import(
        &mut self,
        projector: &'m dyn zerogravity_artifacts::source_weights::WindowStateImport,
        base: RootBinding,
        state: Arc<StateReservation>,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let Binding::Borrowed(model) = self.binding else {
            return Err(Error::State("Qwen4 expected borrowed CPU residuals".into()));
        };
        if self.position() != base.frontier() || self._state.capacity != state.capacity {
            return Err(Error::State("Qwen4 residual import extent".into()));
        }
        self.ple.project_import(model, projector, base, cancelled)?;
        self.binding = Binding::Projected(model, projector);
        self._state = state;
        Ok(())
    }

    pub(super) fn prefix_previous(&self) -> [u32; 2] {
        self.history.previous()
    }

    pub(super) fn write_prefix(
        &self,
        base: RootBinding,
        writer: &mut crate::qwen4::checkpoint::Writer<'_>,
    ) -> Result<()> {
        if self.position() != base.frontier() {
            return Err(Error::State("Qwen4 residual frontier".into()));
        }
        let mut readback = ple::Readback::new(self, base)?;
        for lane in 0..self.binding.model().config().ngram_size as usize {
            writer.words(readback.lane(lane)?)?;
        }
        Ok(())
    }

    pub(super) fn read_prefix(
        &mut self,
        history: LookupHistory,
        reader: &mut crate::qwen4::checkpoint::Reader<'_>,
    ) -> Result<()> {
        if self.position() != 0 {
            return Err(Error::State("Qwen4 residual state is not fresh".into()));
        }
        reader.words(self.ple.committed_host_mut()?)?;
        self.history = history;
        Ok(())
    }
}

impl ResidualAttempt<'_, '_> {
    fn gather(&mut self) -> Result<()> {
        let tokens = self
            .chunks
            .next()
            .ok_or_else(|| Error::State("Qwen4 residual row past end".into()))?;
        let model = self.stack.binding.model();
        let projector = self.stack.binding.projector();
        let lookup = model.lookup_with(self.history, tokens, self.cancelled, projector)?;
        let embeddings = model.source.gather_sharded_rows_with(
            std::slice::from_ref(&self.stack.embedding),
            tokens.len(),
            tokens.iter().map(|&t| t as usize),
            self.cancelled,
            projector,
        )?;
        self.window = Some((embeddings, lookup));
        Ok(())
    }

    /// Process the next token. The caller fills one hidden-width attention or
    /// GDN result per layer and owns that operator's separate private state.
    /// Returns the gated head input to the untied output projection.
    pub fn step(
        &mut self,
        mut attention: impl FnMut(usize, &[f32], &mut [f32]) -> Result<()>,
    ) -> Result<&[f32]> {
        self.step_rows(
            1,
            PromptTiles::SINGLE,
            GgmlBatch::Reference,
            true,
            |i, _, input, _| {
                let mut output = vec![f32::NAN; input.len()];
                attention(i, input, &mut output)?;
                Ok(output)
            },
        )
        .map(|(_, hidden)| hidden.expect("requested residual readout"))
    }

    /// One logical batch. Only the residual streams, FFN inputs and
    /// routing plan cross tile boundaries; every projection stays bounded.
    pub(super) fn step_rows(
        &mut self,
        limit: usize,
        tiles: PromptTiles,
        batch: GgmlBatch,
        readout: bool,
        mut attention: impl FnMut(usize, &Rows<'_, '_>, &[f32], usize) -> Result<Vec<f32>>,
    ) -> Result<(usize, Option<&[f32]>)> {
        if self.failed {
            return Err(Error::State("failed Qwen4 residual proposal".into()));
        }
        self.failed = true;
        check_cancelled(self.cancelled)?;
        if self.window.is_none() {
            self.gather()?;
        }
        let (embeddings, lookup) = self.window.as_ref().expect("gathered window");
        let stack = &mut *self.stack;
        let model = stack.binding.model();
        let c = model.config();
        let width = c.hidden_size as usize;
        let count = limit.min(embeddings.values().len() / width - self.row);
        let range = self.row * width..(self.row + count) * width;
        let embedding = &embeddings.values()[range.clone()];
        let rows = stack.binding.rows(batch, self.cancelled);
        let streams = c.hc_count as usize;
        let wide = width * streams;
        // Above one physical tile, retain the residual and a layer's
        // mixed FFN rows, scatter gates, ranked choices and counts.
        let tile = tiles.projection;
        let _carry = if count > tile {
            let bytes = count as u128
                * (4 * (wide + width + streams) as u128
                    + c.num_experts_per_tok as u128 * size_of::<(usize, f32)>() as u128)
                + c.num_experts as u128 * size_of::<usize>() as u128;
            Some(
                rows.source
                    .reserve_workspace(super::state::extent(bytes)?)?,
            )
        } else {
            None
        };
        let mut residual = Vec::with_capacity(embedding.len() * c.hc_count as usize);
        for token in embedding.chunks_exact(width) {
            for _ in 0..c.hc_count {
                residual.extend_from_slice(token);
            }
        }
        let position = self.history.position() + self.row as u64;
        let requested = if readout && batch.is_vector() {
            OutputRows::All
        } else {
            OutputRows::terminal(readout)
        };
        // All blocks advance private KV/index or recurrent state. Only the
        // terminal tile of the last block can supply a single readout.
        let tail = CausalTail::from_layers(&stack.layers, |_, _| true);
        for (i, layer) in stack.layers.iter().enumerate() {
            let demand = tail.after_update(i, requested);
            let parts = residual.chunks_mut(tile * wide);
            let tiles_in_layer = parts.len();
            for (t, part) in parts.enumerate() {
                let first = demand
                    .for_tile(t + 1 == tiles_in_layer)
                    .start(part.len() / wide);
                if i == model.lookup_layer() {
                    let start = range.start + t * tile * width;
                    stack.ple.apply(
                        &rows,
                        c,
                        part,
                        &lookup.values()[start..start + part.len() / streams],
                        position + (t * tile) as u64,
                    )?;
                }
                let (input, scatter) = layer.attention.mix(&rows, c, part)?;
                let block = attention(i, &rows, &input, first)?;
                check_cancelled(self.cancelled)?;
                if !block.is_empty() {
                    combine(
                        &rows,
                        &mut part[first * wide..],
                        &block,
                        &scatter[first * streams..],
                        width,
                    )?;
                }
            }
            if demand == OutputRows::None {
                break;
            }
            // Ordinary GGML generation crops after the last attention.
            // All recurrent and KV updates above still see every token.
            let mut ffn = rows;
            if demand == OutputRows::Last {
                ffn.batch = batch.single();
            }
            let active = &mut residual[demand.start(count) * wide..];
            layer.experts.apply(&ffn, c, &layer.ffn, active, tiles)?;
        }
        if readout {
            let head_rows = Rows {
                batch: batch.single(),
                ..rows
            };
            let (head, _) = stack
                .head
                .mix(&head_rows, c, &residual[residual.len() - wide..])?;
            stack.output.copy_from_slice(&head[head.len() - width..]);
        }
        check_cancelled(self.cancelled)?;
        if position + count as u64 == lookup.next_history().position() {
            // Release both output leases before the next gather or readout.
            self.history = lookup.next_history();
            self.window = None;
            self.row = 0;
        } else {
            self.row += count;
        }
        self.failed = false;
        Ok((count, readout.then_some(&stack.output)))
    }

    /// Accept only a complete chunk. This is not StateRoot publication.
    pub fn commit(self) -> Result<()> {
        let history = self.validate()?;
        self.stack.publish(history);
        Ok(())
    }

    pub(super) fn validate(&self) -> Result<LookupHistory> {
        check_cancelled(self.cancelled)?;
        if self.failed || self.window.is_some() || self.chunks.len() != 0 {
            return Err(Error::State("incomplete Qwen4 residual proposal".into()));
        }
        Ok(self.history)
    }
}

struct Mixer {
    norm: Vec<f32>,
    down: Projection,
    inject: Option<Projection>,
    up: Projection,
}

impl Mixer {
    fn bind(rows: &Rows<'_, '_>, prefix: &str, scatter: bool) -> Result<Self> {
        let merged = format!("{prefix}_down_inject");
        let (down, inject) = if scatter
            && rows.source.gguf_architecture().is_some()
            && rows.source.tensor_info(&rows.weight(&merged)?).is_ok()
        {
            (rows.matrix(&merged)?, None)
        } else {
            (
                rows.matrix(&format!("{prefix}_down"))?,
                scatter
                    .then(|| rows.matrix(&format!("{prefix}_inject")))
                    .transpose()?,
            )
        };
        Ok(Self {
            norm: rows.parameter(&format!("{prefix}_norm"))?,
            down,
            inject,
            up: rows.matrix(&format!("{prefix}_up"))?,
        })
    }

    fn mix(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        residual: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let scale = (c.hc_count as f32).recip();
        let width = c.hidden_size as usize;
        let wide = self.norm.len();
        if let Some(projector) = rows.projector
            && (self.inject.is_some() || self.down.rows() > self.up.columns())
        {
            let op = WindowMix {
                input: residual,
                width,
                gamma: &self.norm,
                eps: c.rms_norm_eps,
                down: self.down.view(),
                scatter: self.inject.as_ref().map(Projection::view),
                up: self.up.view(),
                scale,
                scatter_gain: 2.,
                vector_silu: rows.source.gguf_architecture().is_some(),
            };
            if let Some((mixed, scatter)) = projector.try_mix(op, rows.cancelled)? {
                check_cancelled(rows.cancelled)?;
                if mixed.len() != residual.len() / wide * width
                    || scatter.len() != residual.len() / width
                {
                    return Err(Error::State("invalid Qwen4 stream mix extent".into()));
                }
                finite(&mixed)?;
                finite(&scatter)?;
                return Ok((mixed, scatter));
            }
        }
        let mut x = residual.to_vec();
        normalize(rows, c, &mut x, &self.norm)?;
        let (mut low, mut scatter) = rows.with_input(&x, self.down.columns(), |input| {
            input.project_pair(&self.down, self.inject.as_ref(), c.hc_lowrank as usize)
        })?;
        if let Some(projector) = rows.projector {
            projector.transform(
                WindowTransform::Scale {
                    values: &mut low,
                    scale,
                    sigmoid_gain: None,
                },
                rows.cancelled,
            )?;
            if !scatter.is_empty() {
                projector.transform(
                    WindowTransform::Scale {
                        values: &mut scatter,
                        scale,
                        sigmoid_gain: Some(2.),
                    },
                    rows.cancelled,
                )?;
            }
        } else {
            for v in &mut low {
                *v *= scale;
            }
            for v in &mut scatter {
                *v = 2. * crate::sigmoid(*v * scale);
            }
        }
        rows.silu_in_place(&mut low, None)?;
        let gate = rows.project(&self.up, &low)?;
        let mut mixed = vec![0.; x.len() / wide * width];
        if let Some(projector) = rows.projector {
            projector.transform(
                WindowTransform::Mix {
                    width,
                    streams: c.hc_count as usize,
                    scale,
                    input: &x,
                    gate: &gate,
                    output: &mut mixed,
                },
                rows.cancelled,
            )?;
        } else {
            for ((out, token), gates) in mixed
                .chunks_exact_mut(width)
                .zip(x.chunks_exact(wide))
                .zip(gate.chunks_exact(wide))
            {
                for (stream, weights) in token.chunks_exact(width).zip(gates.chunks_exact(width)) {
                    for ((dst, &v), &w) in out.iter_mut().zip(stream).zip(weights) {
                        *dst += v * crate::sigmoid(w);
                    }
                }
            }
            for v in &mut mixed {
                *v *= scale;
            }
        }
        finite(&mixed)?;
        Ok((mixed, scatter))
    }
}

fn combine(
    rows: &Rows<'_, '_>,
    residual: &mut [f32],
    output: &[f32],
    scatter: &[f32],
    width: usize,
) -> Result<()> {
    debug_assert_eq!(residual.len(), width * scatter.len());
    let streams = residual.len() / output.len();
    if let Some(projector) = rows.projector {
        projector.transform(
            WindowTransform::Inject {
                width,
                streams,
                values: residual,
                scatter,
                value: output,
            },
            rows.cancelled,
        )?;
        return finite(residual);
    }
    for ((token, out), weights) in residual
        .chunks_exact_mut(width * streams)
        .zip(output.chunks_exact(width))
        .zip(scatter.chunks_exact(streams))
    {
        for (stream, &w) in token.chunks_exact_mut(width).zip(weights) {
            for (v, &x) in stream.iter_mut().zip(out) {
                *v += w * x;
            }
        }
    }
    finite(residual)
}

fn normalize(rows: &Rows<'_, '_>, c: &TextConfig, values: &mut [f32], gamma: &[f32]) -> Result<()> {
    let width = c.hidden_size as usize;
    debug_assert!(values.len().is_multiple_of(gamma.len()));
    if let Some(projector) = rows.projector {
        projector.transform(
            WindowTransform::Rms {
                width,
                eps: c.rms_norm_eps,
                gamma,
                values,
            },
            rows.cancelled,
        )?;
        return finite(values);
    }
    for (stream, weights) in values
        .chunks_exact_mut(width)
        .zip(gamma.chunks_exact(width).cycle())
    {
        let inv = crate::source_rms_inverse(stream, weights, c.rms_norm_eps)?;
        if inv == 0. {
            return Err(Error::Malformed("Qwen4 stream RMS overflow".into()));
        }
        for (v, &w) in stream.iter_mut().zip(weights) {
            *v = (*v * inv) * w;
        }
    }
    finite(values)
}

pub(super) fn finite(values: &[f32]) -> Result<()> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::Malformed("nonfinite Qwen4 residual".into()))
    }
}
