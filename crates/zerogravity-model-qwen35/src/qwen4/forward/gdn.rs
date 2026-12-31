//! Qwen4 GDN keeps all V operands and output columns in source order:
//! grouped in the original, tiled by conversion/qwen.py in GGUF.
use super::super::rows::{Input, Projection};
use super::{
    Error, Result, RootAttempt, RootBinding, Rows, TextConfig, WindowProjector, WindowWorkspace,
    state::{StateReservation, extent, next_plane, zeros},
};
use crate::accelerator::{
    ConvBank, ConvBankStep, GdnBank, GdnBankCoefficients, GdnBankGeometry, GdnBankStep,
    GdnCoefficientRegion, GdnRmsGate, RecurrentPrompt, WindowTransform,
};
use zerogravity_artifacts::source_weights::VerifiedTensorSource;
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

struct DeviceState<'m> {
    convolution: Box<dyn ConvBank + 'm>,
    matrix: Box<dyn GdnBank + 'm>,
}

pub(super) struct Gdn<'m> {
    qkv_gate: Pair,
    beta_alpha: Pair,
    taps: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    gamma: Vec<f32>,
    output: Projection,
    // CPU only: convolution history followed by the recurrent matrix.
    active: Vec<f32>,
    draft: Vec<f32>,
    bank: Option<DeviceState<'m>>,
    committed: usize,
    _workspace: WindowWorkspace,
}

pub(super) struct GdnAttempt<'a, 'm> {
    layer: &'a mut Gdn<'m>,
    base: RootBinding,
    position: u64,
    cursor: usize,
}

fn geometry(c: &TextConfig, source: &VerifiedTensorSource) -> GdnBankGeometry {
    GdnBankGeometry {
        width: c.linear_key_head_dim as usize,
        key_heads: c.linear_num_key_heads as usize,
        heads: c.linear_num_value_heads as usize,
        grouped: source.gguf_architecture().is_none(),
    }
}

impl<'m> Gdn<'m> {
    #[cfg(feature = "diagnostic-cpu-checkpoint")]
    pub(super) fn project_import(
        &mut self,
        import: &super::checkpoint::Import<'m, '_>,
    ) -> Result<()> {
        let (history, matrix) = super::state::gdn_layout(import.config);
        if self.bank.is_some() || self.active.len() != extent(history + matrix)? {
            return Err(Error::State("Qwen4 expected CPU GDN prefix".into()));
        }
        let (conv, matrix) = self.active.split_at(extent(history)?);
        let channels = import.config.linear_widths().0 as usize;
        self.bank = Some(DeviceState {
            convolution: import.projector.import_conv_bank(
                import.base,
                channels,
                conv,
                import.cancel,
            )?,
            matrix: import.projector.import_gdn_bank(
                import.base,
                geometry(import.config, import.projector.source()),
                matrix,
                import.cancel,
            )?,
        });
        self.active = Vec::new();
        self.draft = Vec::new();
        self.committed = 0;
        Ok(())
    }

    pub(super) fn bind(
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        i: usize,
        state: &StateReservation,
        projector: Option<&'m dyn WindowProjector>,
        base: RootBinding,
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
        let original = rows.source.gguf_architecture().is_none();
        if original {
            // Original A_log; GGUF already holds the negative decay.
            for x in &mut a {
                *x = -x.exp();
            }
        }
        if a.iter().any(|&x| !x.is_finite() || x >= 0.) {
            return Err(Error::Malformed("Qwen4 SSM requires negative decay".into()));
        }
        let bank = if let Some(projector) = projector {
            let geometry = geometry(c, rows.source);
            Some(DeviceState {
                convolution: projector.conv_bank(base, channels as usize, rows.cancelled)?,
                matrix: projector.gdn_bank(base, geometry, rows.cancelled)?,
            })
        } else {
            None
        };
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
            bank,
            committed: 0,
            _workspace: workspace,
        })
    }

    pub(super) fn begin(&mut self, base: RootBinding) -> GdnAttempt<'_, 'm> {
        self.draft.copy_from_slice(&self.active);
        GdnAttempt {
            base,
            position: base.frontier(),
            cursor: self.committed,
            layer: self,
        }
    }
}

// Reuse the consumed convolution input for three token-major planes.
fn pack_prompt(mixed: &[f32], raw: &mut [f32], key_width: usize, inner: usize) {
    let rows = mixed.chunks_exact(2 * key_width + inner);
    let (q, kv) = raw.split_at_mut(rows.len() * key_width);
    let (k, v) = kv.split_at_mut(rows.len() * key_width);
    for (i, row) in rows.enumerate() {
        let (query, rest) = row.split_at(key_width);
        let (key, value) = rest.split_at(key_width);
        q[i * key_width..][..key_width].copy_from_slice(query);
        k[i * key_width..][..key_width].copy_from_slice(key);
        v[i * inner..][..inner].copy_from_slice(value);
    }
}

impl GdnAttempt<'_, '_> {
    pub(super) fn complete(&self, root: &RootAttempt) -> bool {
        self.base == root.base()
            && self.position == root.frontier()
            && (self.layer.bank.is_none() || self.cursor != self.layer.committed)
    }

    pub(super) fn publish(self) {
        self.layer.committed = self.cursor;
        std::mem::swap(&mut self.layer.active, &mut self.layer.draft);
    }

    pub(super) fn step(
        &mut self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        input: &[f32],
        first_output: usize,
    ) -> Result<Vec<f32>> {
        let layer = &mut *self.layer;
        let d = layer.gamma.len();
        let keys = c.linear_num_key_heads as usize;
        let heads = layer.a.len();
        let ((mut raw, mut z), (beta, alpha)) =
            rows.with_input(input, c.hidden_size as usize, |hidden| {
                Ok((
                    layer.qkv_gate.project(hidden)?,
                    layer.beta_alpha.project(hidden)?,
                ))
            })?;
        let (channels, inner) = c.linear_widths();
        let (channels, inner) = (channels as usize, inner as usize);
        let count = raw.len() / channels;
        // Only the first tile can use both private slots. Leave an odd tail scalar.
        let span = if first_output == 0 && layer.bank.is_some() && self.cursor == layer.committed {
            (count & !1).max(1)
        } else {
            1
        };
        let (history, state) = layer.draft.split_at_mut(if layer.bank.is_some() {
            0
        } else {
            3 * channels
        });
        let mut mixed = vec![0.; span * channels];
        let original = rows.source.gguf_architecture().is_none();
        // Original Q/K L2 uses a fixed epsilon, independent of gated RMS.
        let l2_eps = if original { 1e-6 } else { c.rms_norm_eps };
        let scale = (d as f32).sqrt().recip();
        let qk_gamma = vec![scale; d];
        let mut core = vec![0.; span * inner];
        for i in (0..count).step_by(span) {
            super::check_cancelled(rows.cancelled)?;
            let end = (i + span).min(count);
            let n = end - i;
            let raw = &mut raw[i * channels..end * channels];
            let gate = &mut z[i * inner..end * inner];
            let mixed = &mut mixed[..raw.len()];
            let core = &mut core[..gate.len()];
            // An even prompt ends one slot past its penultimate row in both banks.
            let alternate = next_plane(layer.committed, self.cursor);
            let prompt = (n > 1).then_some(RecurrentPrompt { rows: n, alternate });
            let next = if prompt.is_some() {
                next_plane(layer.committed, alternate)
            } else {
                alternate
            };
            if let Some(bank) = &mut layer.bank {
                let step = ConvBankStep {
                    base: self.base,
                    prior: self.cursor,
                    next,
                    input: raw,
                    weights: &layer.taps,
                };
                if let Some(prompt) = prompt {
                    bank.convolution
                        .prompt(step, prompt, mixed, rows.cancelled)?;
                } else {
                    bank.convolution.step(step, mixed, rows.cancelled)?;
                }
            } else {
                gdn_conv_step(raw, &layer.taps, history, mixed)?;
            }
            rows.silu_in_place(mixed, None)?;
            let qkv = if prompt.is_some() {
                pack_prompt(mixed, raw, d * keys, inner);
                raw
            } else {
                mixed
            };
            let (qk, v) = qkv.split_at(2 * d * keys * n);
            let qk = rows.normalize_heads(qk, &qk_gamma, keys * 2 * n, l2_eps / d as f32)?;
            let (q, k) = qk.split_at(d * keys * n);
            let region = GdnCoefficientRegion {
                source_identity: rows.source.source_identity(),
                operation: "gdn_coefficients",
                alpha: &alpha[i * heads..end * heads],
                beta: &beta[i * heads..end * heads],
                dt: &layer.dt,
                a: &layer.a,
                scale,
            };
            let mut gated = false;
            if let Some(bank) = &mut layer.bank {
                let step = GdnBankStep {
                    base: self.base,
                    prior: self.cursor,
                    next,
                    q,
                    k,
                    v,
                    coefficients: GdnBankCoefficients::Log1p(region),
                };
                if i >= first_output {
                    let gate = GdnRmsGate {
                        gamma: &layer.gamma,
                        eps: c.rms_norm_eps,
                        gate,
                    };
                    gated = if let Some(prompt) = prompt {
                        bank.matrix
                            .prompt_gated(step, prompt, gate, core, rows.cancelled)?;
                        true
                    } else {
                        bank.matrix
                            .try_step_gated(step, gate, core, rows.cancelled)?
                    };
                }
                if !gated {
                    bank.matrix.step(step, core, rows.cancelled)?;
                }
                if !crate::all_finite_f32(core) {
                    return Err(Error::State("invalid Qwen4 GDN bank output".into()));
                }
                super::check_cancelled(rows.cancelled)?;
                self.cursor = next;
            } else {
                let coeff = crate::gdn_coefficients(region, crate::log1p_softplus)?;
                let recurrent = GdnRecurrentHeads::new(d, q, k, v, &coeff.coefficients, state)?;
                if original {
                    recurrent.step_grouped(core)?;
                } else {
                    recurrent.step(core)?;
                }
            }
            self.position += n as u64;
            if i < first_output {
                continue;
            }
            if gated {
                gate.copy_from_slice(core);
                continue;
            }
            let output = rows.normalize_heads(core, &layer.gamma, heads, c.rms_norm_eps)?;
            // Reuse Z for the gated row. SiLU belongs to the convolution.
            if let Some(projector) = rows.projector {
                projector.transform(
                    WindowTransform::SigmoidMul {
                        gate,
                        value: &output,
                    },
                    rows.cancelled,
                )?;
            } else {
                for (g, y) in gate.iter_mut().zip(output) {
                    *g = y * crate::sigmoid(*g);
                }
            }
        }
        let live = &z[first_output * inner..];
        if live.is_empty() {
            Ok(Vec::new())
        } else {
            rows.project(&layer.output, live)
        }
    }
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
impl Gdn<'_> {
    fn require_host(&self) -> Result<()> {
        if self.bank.is_some() {
            return Err(Error::Unsupported("Qwen4 GDN prefix requires CPU".into()));
        }
        Ok(())
    }

    pub(super) fn read_prefix(
        &mut self,
        reader: &mut crate::qwen4::checkpoint::Reader<'_>,
    ) -> Result<()> {
        self.require_host()?;
        reader.words(&mut self.active)
    }
}

// Reuse one layer of admitted state for the entire comparison.
#[cfg(feature = "diagnostic-cpu-checkpoint")]
pub(super) struct Readback {
    base: RootBinding,
    history: usize,
    words: Vec<f32>,
    _workspace: Option<WindowWorkspace>,
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
impl Readback {
    pub(super) fn new(session: &super::TextSession<'_>) -> Result<Self> {
        let model = session.binding.model();
        let (history, matrix) = super::state::gdn_layout(model.config());
        let (workspace, words) = if session.binding.projector().is_some() {
            let lease = model
                .source()
                .reserve_workspace(extent(4 * (history + matrix))?)?;
            (Some(lease), zeros(extent(history + matrix)?)?)
        } else {
            (None, Vec::new())
        };
        Ok(Self {
            base: session.binding(),
            history: extent(history)?,
            words,
            _workspace: workspace,
        })
    }

    pub(super) fn committed<'a>(&'a mut self, layer: &'a Gdn<'_>) -> Result<&'a [f32]> {
        if let Some(bank) = &layer.bank {
            let (history, matrix) = self.words.split_at_mut(self.history);
            bank.convolution
                .readback(self.base, layer.committed, history)?;
            bank.matrix.readback(self.base, layer.committed, matrix)?;
            Ok(&self.words)
        } else {
            Ok(&layer.active)
        }
    }
}
