//! PLE gates a shared value separately for each stream. Convolution history
//! contains normalized gated values, not the raw embeddings or GDN inputs.
use super::super::state::{next_plane, slots, zeros};
use super::{
    AtomicBool, Binding, Error, Projection, Result, RootBinding, Rows, StateReservation,
    TextConfig, TextSource, WindowWorkspace, check_cancelled, finite, normalize,
};
use zerogravity_core::{
    accelerator::{ConvBank, ConvBankStep, RecurrentPrompt, WindowTransform},
    encoding::{ScalarDType, StoredTensorEncoding},
};
use zerogravity_cpu::ops::{GgmlBatch, causal_conv4_step, ggml_f16_conv4_step};

pub(super) struct Ple<'m> {
    key: Projection,
    value: Projection,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
    conv_norm: Vec<f32>,
    taps: Vec<f32>,
    f16_taps: bool,
    history: History<'m>,
}

enum History<'m> {
    Host {
        committed: Vec<f32>,
        draft: Vec<f32>,
    },
    Device {
        draft_base: RootBinding,
        lanes: Vec<Lane<'m>>,
        _metadata: WindowWorkspace,
    },
}

struct Lane<'m> {
    bank: Box<dyn ConvBank + 'm>,
    committed: usize,
    cursor: usize,
}

fn projected_base(base: Option<RootBinding>) -> Result<RootBinding> {
    base.ok_or_else(|| Error::State("Qwen4 projected PLE requires a session root".into()))
}

impl Lane<'_> {
    // Only the initial even run can use both private slots. A trailing
    // token or a later tile must keep the committed plane untouched.
    fn convolve(
        &mut self,
        base: RootBinding,
        taps: &[f32],
        input: &[f32],
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let width = taps.len() / 4;
        let rows = input.len() / width;
        let span = if self.cursor == self.committed {
            (rows & !1).max(1)
        } else {
            1
        };
        for (x, y) in input
            .chunks(span * width)
            .zip(output.chunks_mut(span * width))
        {
            check_cancelled(cancelled)?;
            let alternate = next_plane(self.committed, self.cursor);
            let next = if x.len() > width {
                next_plane(self.committed, alternate)
            } else {
                alternate
            };
            let step = ConvBankStep {
                base,
                prior: self.cursor,
                next,
                input: x,
                weights: taps,
            };
            if x.len() > width {
                self.bank.prompt(
                    step,
                    RecurrentPrompt {
                        rows: span,
                        alternate,
                    },
                    y,
                    cancelled,
                )?;
            } else {
                self.bank.step(step, y, cancelled)?;
            }
            finite(y)?;
            self.cursor = next;
        }
        Ok(())
    }
}

impl<'m> History<'m> {
    fn device(
        model: &TextSource,
        base: RootBinding,
        cancelled: &AtomicBool,
        open: impl Fn(usize) -> Result<Box<dyn ConvBank + 'm>>,
    ) -> Result<Self> {
        let count = model.config().ngram_size as usize;
        let metadata = model
            .source()
            .reserve_workspace(count * size_of::<Lane>())?;
        let mut lanes = slots(count)?;
        for index in 0..count {
            check_cancelled(cancelled)?;
            lanes.push(Lane {
                bank: open(index)?,
                committed: 0,
                cursor: 0,
            });
        }
        check_cancelled(cancelled)?;
        Ok(Self::Device {
            draft_base: base,
            lanes,
            _metadata: metadata,
        })
    }
}

impl<'m> Ple<'m> {
    pub(super) fn bind(
        binding: &Binding<'m>,
        rows: &Rows<'_, '_>,
        state: &StateReservation,
        base: Option<RootBinding>,
    ) -> Result<Self> {
        let model = binding.model();
        let layer = model.lookup_layer();
        let role = |name: &str| format!("blk.{layer}.ple_{name}");
        let taps = rows.weight(&role("conv1d"))?;
        let key_norm = rows.parameter(&role("norm_key"))?;
        let history = if let Some(projector) = binding.projector() {
            let base = projected_base(base)?;
            History::device(model, base, rows.cancelled, |_| {
                projector.conv_bank(base, key_norm.len(), rows.cancelled)
            })?
        } else {
            History::Host {
                committed: zeros(state.ple_words)?,
                draft: zeros(state.ple_words)?,
            }
        };
        Ok(Self {
            key: rows.matrix(&role("key"))?,
            value: rows.matrix(&role("value"))?,
            key_norm,
            query_norm: rows.parameter(&role("norm_query"))?,
            conv_norm: rows.parameter(&role("norm_conv"))?,
            taps: rows.dense(&taps)?,
            f16_taps: rows.source.tensor_info(&taps)?.kind
                == StoredTensorEncoding::Scalar(ScalarDType::F16),
            history,
        })
    }

    pub(super) fn begin(&mut self, base: Option<RootBinding>) -> Result<()> {
        match &mut self.history {
            History::Host { committed, draft } => draft.copy_from_slice(committed),
            History::Device {
                draft_base, lanes, ..
            } => {
                *draft_base = projected_base(base)?;
                for lane in lanes {
                    lane.cursor = lane.committed;
                }
            }
        }
        Ok(())
    }

    pub(super) fn publish(&mut self) {
        match &mut self.history {
            History::Host { committed, draft } => std::mem::swap(committed, draft),
            History::Device { lanes, .. } => {
                for lane in lanes {
                    lane.committed = lane.cursor;
                }
            }
        }
    }

    pub(super) fn apply(
        &mut self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        residual: &mut [f32],
        embedding: &[f32],
        position: u64,
    ) -> Result<()> {
        let width = c.hidden_size as usize;
        let wide = self.key_norm.len();
        let gguf = rows.source.gguf_architecture().is_some();
        let convolve = if gguf && self.f16_taps && rows.batch != GgmlBatch::Reference {
            ggml_f16_conv4_step
        } else {
            causal_conv4_step
        };
        let (mut key, value) = rows.with_input(embedding, width, |input| {
            Ok((input.project(&self.key)?, input.project(&self.value)?))
        })?;
        let scale = (width as f32).sqrt().recip();
        let floor = 1e-6;
        // Key/query normalization, gating and residual updates are row-local.
        // Only the convolution needs to visit each dilated lane in causal order.
        let mut query = residual.to_vec();
        normalize(rows, c, &mut key, &self.key_norm)?;
        normalize(rows, c, &mut query, &self.query_norm)?;
        if let Some(projector) = rows.projector {
            projector.transform(
                WindowTransform::GatedDot {
                    width,
                    streams: c.hc_count as usize,
                    scale,
                    floor,
                    values: &mut key,
                    query: &query,
                    value: &value,
                },
                rows.cancelled,
            )?;
            finite(&key)?;
        } else {
            for ((gated, query), value) in key
                .chunks_exact_mut(wide)
                .zip(query.chunks_exact(wide))
                .zip(value.chunks_exact(width))
            {
                check_cancelled(rows.cancelled)?;
                for (k, q) in gated.chunks_exact_mut(width).zip(query.chunks_exact(width)) {
                    // Rounded products, double accumulation, one FP32 scale.
                    let score = k
                        .iter()
                        .zip(q)
                        .map(|(&x, &y)| f64::from(x * y))
                        .sum::<f64>() as f32
                        * scale;
                    if !score.is_finite() {
                        return Err(Error::Malformed("Qwen4 PLE gate overflow".into()));
                    }
                    // sign(0) is zero here, unlike Rust's signum.
                    let signed = if score == 0. {
                        0.
                    } else {
                        score.abs().max(floor).sqrt().copysign(score)
                    };
                    let gate = crate::sigmoid(signed);
                    for (v, &x) in k.iter_mut().zip(value) {
                        *v = gate * x;
                    }
                }
            }
        }
        let mut normalized = key.clone();
        normalize(rows, c, &mut normalized, &self.conv_norm)?;
        let conv = &mut query;
        let count = residual.len() / wide;
        let dilation = c.ngram_size as usize;
        let first = (position % c.ngram_size) as usize;
        match &mut self.history {
            History::Host { draft, .. } => {
                let stride = draft.len() / dilation;
                for (i, (x, y)) in normalized
                    .chunks_exact(wide)
                    .zip(conv.chunks_exact_mut(wide))
                    .enumerate()
                {
                    check_cancelled(rows.cancelled)?;
                    let start = ((first + i) % dilation) * stride;
                    convolve(x, &self.taps, &mut draft[start..start + stride], y)?;
                }
            }
            History::Device {
                draft_base, lanes, ..
            } => {
                let mut packed = Vec::new();
                let mut out = Vec::new();
                for start in 0..dilation.min(count) {
                    let lane = &mut lanes[(first + start) % dilation];
                    let at = start * wide;
                    if count - start <= dilation {
                        lane.convolve(
                            *draft_base,
                            &self.taps,
                            &normalized[at..at + wide],
                            &mut conv[at..at + wide],
                            rows.cancelled,
                        )?;
                        continue;
                    }
                    packed.clear();
                    for x in normalized[at..].chunks_exact(wide).step_by(dilation) {
                        packed.extend_from_slice(x);
                    }
                    out.resize(packed.len(), 0.);
                    lane.convolve(*draft_base, &self.taps, &packed, &mut out, rows.cancelled)?;
                    for (y, x) in conv[at..]
                        .chunks_exact_mut(wide)
                        .step_by(dilation)
                        .zip(out.chunks_exact(wide))
                    {
                        y.copy_from_slice(x);
                    }
                }
            }
        }
        if let Some(projector) = rows.projector {
            rows.silu_in_place(conv, None)?;
            projector.transform(
                WindowTransform::Add {
                    values: &mut key,
                    rhs: conv,
                },
                rows.cancelled,
            )?;
            projector.transform(
                WindowTransform::Add {
                    values: residual,
                    rhs: &key,
                },
                rows.cancelled,
            )?;
        } else {
            for part in conv.chunks_exact_mut(wide) {
                rows.silu_in_place(part, None)?;
            }
            for ((x, &v), &y) in residual.iter_mut().zip(&key).zip(conv.iter()) {
                *x += v + y;
            }
        }
        finite(residual)
    }
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
impl<'m> Ple<'m> {
    pub(super) fn project_import(
        &mut self,
        model: &TextSource,
        projector: &'m dyn zerogravity_artifacts::source_weights::WindowStateImport,
        base: RootBinding,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        let committed = self.committed_host()?;
        let channels = self.key_norm.len();
        let stride = 3 * channels;
        if stride.checked_mul(model.config().ngram_size as usize) != Some(committed.len()) {
            return Err(Error::State("Qwen4 PLE prefix extent".into()));
        }
        self.history = History::device(model, base, cancelled, |index| {
            let start = index * stride;
            let seed = &committed[start..start + stride];
            projector.import_conv_bank(base, channels, seed, cancelled)
        })?;
        Ok(())
    }

    // Lane order is fixed, even when the next token resumes mid-cycle.
    pub(super) fn committed_host(&self) -> Result<&[f32]> {
        let History::Host { committed, .. } = &self.history else {
            return Err(Error::Unsupported("Qwen4 PLE prefix requires CPU".into()));
        };
        Ok(committed)
    }

    pub(super) fn committed_host_mut(&mut self) -> Result<&mut [f32]> {
        let History::Host { committed, .. } = &mut self.history else {
            return Err(Error::Unsupported("Qwen4 PLE prefix requires CPU".into()));
        };
        Ok(committed)
    }
}

// Borrow host lanes directly; reuse one admitted lane per projected side.
#[cfg(feature = "diagnostic-cpu-checkpoint")]
pub(super) struct Readback<'a> {
    history: &'a History<'a>,
    base: RootBinding,
    stride: usize,
    buffer: Vec<f32>,
    _workspace: Option<WindowWorkspace>,
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
impl<'a> Readback<'a> {
    pub(super) fn new(stack: &'a super::ResidualStack<'_>, base: RootBinding) -> Result<Self> {
        let history = &stack.ple.history;
        let stride = 3 * stack.ple.key_norm.len();
        let (workspace, buffer) = match history {
            History::Host { .. } => (None, Vec::new()),
            History::Device { .. } => {
                let source = stack.binding.model().source();
                let lease = source.reserve_workspace(stride * size_of::<f32>())?;
                (Some(lease), zeros(stride)?)
            }
        };
        Ok(Self {
            history,
            base,
            stride,
            buffer,
            _workspace: workspace,
        })
    }

    pub(super) fn lane(&mut self, index: usize) -> Result<&[f32]> {
        match self.history {
            History::Host { committed, .. } => {
                let start = index * self.stride;
                Ok(&committed[start..start + self.stride])
            }
            History::Device { lanes, .. } => {
                let lane = &lanes[index];
                lane.bank
                    .readback(self.base, lane.committed, &mut self.buffer)?;
                Ok(&self.buffer)
            }
        }
    }
}
