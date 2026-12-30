//! One source-bound CPU state root for the mixed Torch BF16 profile.
use super::*;
use crate::accelerator::program::{ActivationPrecision, StateSlot, TorchCpuGdnContract};
use crate::host_math::{HostMath, HostValue};
use crate::source::binding::{SourceLayerState, SourceStep};
use zerogravity_artifacts::source_weights::ParameterWindow;
use zerogravity_core::session_root::{RootBinding, SessionAuthority};

pub(super) type CpuLayerState = SourceLayerState<HostValue>;

pub struct WindowCpuSession {
    pub(super) source: Arc<OriginalWindowOperators>,
    pub(super) layers: Vec<CpuLayerState>,
    authority: SessionAuthority,
    capacity: usize,
    _metadata: WindowWorkspace,
}

impl OriginalWindowOperators {
    pub(crate) fn require_gdn_contract(&self, c: &TorchCpuGdnContract) -> Result<()> {
        for (i, k) in self.geometry().layers.iter().enumerate() {
            if *k == crate::config::LayerKind::LinearAttention {
                let a = self.gdn_contract(i)?;
                if a.standalone_exp == c.standalone_exp
                    && a.convolution == c.convolution
                    && a.a_log == c.a_log
                    && a.dt_bias == c.dt_bias
                    && a.norm == c.norm
                    && a.key_heads == c.key_heads
                    && a.value_heads == c.value_heads
                {
                    return Ok(());
                }
            }
        }
        Err(Error::State(
            "source-window GDN contract differs from one authentic layer".into(),
        ))
    }
    pub(crate) fn gdn_parameter_windows(
        &self,
        c: &TorchCpuGdnContract,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<ParameterWindow>> {
        self.require_gdn_contract(c)?;
        [&c.convolution, &c.a_log, &c.dt_bias, &c.norm]
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                check_cancel(cancel)?;
                let raw = if i == 0 {
                    self.source().conv4_parameter(&p.name)?
                } else {
                    self.source().parameter(&p.name)?
                };
                raw.validate_source_parameter(p)?;
                let w = match cancel {
                    Some(f) => {
                        self.source()
                            .read_parameter_cancellable(&raw, 0..raw.elements(), f)?
                    }
                    None => self.source().read_parameter(&raw, 0..raw.elements())?,
                };
                if !w.is_complete() {
                    return Err(Error::State(
                        "source-window GDN incomplete source parameter".into(),
                    ));
                }
                Ok(w)
            })
            .collect()
    }

    pub fn validate_cpu_session(&self, capacity: usize) -> Result<()> {
        self.validate_cpu_capacity(capacity, Self::MAX_STEP_POSITIONS)
    }

    pub fn validate_dynamic_cpu_session(&self, capacity: usize) -> Result<()> {
        self.validate_cpu_capacity(capacity, Self::MAX_DYNAMIC_CPU_POSITIONS)
    }

    fn validate_cpu_capacity(&self, capacity: usize, limit: usize) -> Result<()> {
        let config = self.owner().config();
        if config.gdn_output_gate() != crate::source::safetensors::GdnOutputGate::Silu
            || !config.attention_output_gate()
        {
            return Err(Error::Unsupported(
                "source-window CPU requires SiLU GDN and gated attention".into(),
            ));
        }
        let max = self.geometry().max_position_embeddings.min(limit as u64);
        if capacity == 0 || capacity as u64 > max {
            return Err(Error::Limit(format!("source-window CPU capacity 1..{max}")));
        }
        Ok(())
    }

    /// One initial token followed by cached single-token steps, with all
    /// original convolution frames retained for each linear layer.
    pub fn cpu_session(
        self: &Arc<Self>,
        capacity: usize,
        cancel: &AtomicBool,
    ) -> Result<WindowCpuSession> {
        self.open_cpu(capacity, true, Some(cancel))
    }

    /// Same single-token schedule and full convolution cache. Successor KV
    /// is admitted on the source host at each actual frontier, not at capacity.
    pub fn dynamic_cpu_session(
        self: &Arc<Self>,
        capacity: usize,
        cancel: &AtomicBool,
    ) -> Result<WindowCpuSession> {
        check_cancel(Some(cancel))?;
        self.validate_dynamic_cpu_session(capacity)?;
        self.init_cpu(capacity, true, Some(cancel))
    }

    pub(super) fn open_cpu(
        self: &Arc<Self>,
        capacity: usize,
        full_convolution: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<WindowCpuSession> {
        check_cancel(cancel)?;
        self.validate_cpu_session(capacity)?;
        self.init_cpu(capacity, full_convolution, cancel)
    }

    fn init_cpu(
        self: &Arc<Self>,
        capacity: usize,
        full_convolution: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<WindowCpuSession> {
        let metadata = self.source().reserve_workspace(256 * 1024)?;
        let math = HostMath::for_window_operator_slice(self, cancel, None);
        let mut layers = Vec::with_capacity(self.geometry().layers.len());
        for (i, kind) in self.geometry().layers.iter().enumerate() {
            check_cancel(cancel)?;
            layers.push(match kind {
                crate::config::LayerKind::LinearAttention => {
                    let (c, _, s) = self.gdn_contract(i)?.validate(self.source_identity())?;
                    CpuLayerState::Gdn {
                        history: math.window_zeros(c * 3, ActivationPrecision::Bf16WidenedF32)?,
                        full_history: full_convolution
                            .then(|| math.window_zeros(c * 4, ActivationPrecision::Bf16WidenedF32))
                            .transpose()?,
                        state: math.window_zeros(s, ActivationPrecision::F32)?,
                    }
                }
                crate::config::LayerKind::FullAttention => {
                    crate::operator_slice::attention::attention_roles(self.as_ref(), i)?;
                    CpuLayerState::Attention {
                        keys: None,
                        values: None,
                    }
                }
                _ => return Err(Error::Unsupported("source-window sliding state".into())),
            });
        }
        check_cancel(cancel)?;
        Ok(WindowCpuSession {
            source: self.clone(),
            layers,
            authority: SessionAuthority::new(self.source_identity())?,
            capacity,
            _metadata: metadata,
        })
    }
}

impl WindowCpuSession {
    pub const PROMPT_ROWS: usize = 8;

    pub fn binding(&self) -> RootBinding {
        self.authority.binding()
    }
    pub fn domain_count(&self) -> usize {
        self.layers
            .iter()
            .map(|s| {
                if matches!(s, CpuLayerState::Gdn { .. }) {
                    2
                } else {
                    1
                }
            })
            .sum()
    }

    pub(super) fn source_step(&self, layers: usize, logits: bool) -> SourceStep {
        SourceStep {
            position: self.binding().frontier() as usize,
            capacity: self.capacity,
            layers,
            logits,
        }
    }

    /// Consume the final readout before publishing. A failed consumer or
    /// cancellation discards the entire proposal, including populated KV.
    pub fn step<T>(
        &mut self,
        token: u32,
        readout: bool,
        cancel: &AtomicBool,
        consume: impl FnOnce(Option<&[f32]>) -> Result<T>,
    ) -> Result<T> {
        self.prompt(&[token], readout, cancel, consume)
    }

    /// One root transaction for consecutive prompt positions. The source
    /// matrices are shared; recurrence and attention evolve in token order.
    pub fn prompt<T>(
        &mut self,
        tokens: &[u32],
        readout: bool,
        cancel: &AtomicBool,
        consume: impl FnOnce(Option<&[f32]>) -> Result<T>,
    ) -> Result<T> {
        self.advance(tokens, Some(cancel), true, |session, proposed| {
            let source = &session.source;
            let mut math = HostMath::for_window_operator_slice(source, Some(cancel), None);
            let step = session.source_step(source.geometry().layers.len(), readout);
            let output = if let [token] = tokens {
                crate::forward::window_source_token(
                    source,
                    &mut math,
                    proposed,
                    *token as usize,
                    step,
                    (),
                )?
            } else {
                crate::forward::window_source_prompt(source, &mut math, proposed, tokens, step)?
            };
            consume(if readout {
                Some(output.as_slice()?)
            } else {
                None
            })
        })
    }

    pub(super) fn advance<T>(
        &mut self,
        tokens: &[u32],
        cancel: Option<&AtomicBool>,
        publish: bool,
        evaluate: impl FnOnce(&Self, &mut [CpuLayerState]) -> Result<T>,
    ) -> Result<T> {
        check_cancel(cancel)?;
        if !(1..=Self::PROMPT_ROWS).contains(&tokens.len())
            || tokens
                .iter()
                .any(|&id| u64::from(id) >= self.source.geometry().vocab_size)
            || self.binding().frontier() + tokens.len() as u64 > self.capacity as u64
        {
            return Err(Error::Limit("source-window token/capacity".into()));
        }
        let attempt = self.authority.begin_advance(tokens.len() as u64)?;
        // Clone only the handles. Producers replace immutable, charged buffers.
        let mut proposed = self.layers.clone();
        let result = evaluate(self, &mut proposed)?;
        check_cancel(cancel)?;
        if publish {
            let publication = self.authority.prepare_publish(attempt)?;
            self.layers = proposed;
            publication.commit();
        }
        Ok(result)
    }

    #[cfg(feature = "diagnostic-cpu-checkpoint")]
    pub fn state(&self, slot: StateSlot) -> Result<Vec<&[f32]>> {
        read_state(&self.layers, slot)
    }
}

pub(super) fn read_state(layers: &[CpuLayerState], slot: StateSlot) -> Result<Vec<&[f32]>> {
    use crate::accelerator::program::{ConvDomain, KvDomain, RecurrentDomain};
    match slot {
        StateSlot::Conv(ConvDomain(i)) => match layers.get(i) {
            Some(CpuLayerState::Gdn {
                history,
                full_history,
                ..
            }) => Ok(vec![full_history.as_ref().unwrap_or(history).as_slice()?]),
            _ => Err(Error::State("source-window Conv domain".into())),
        },
        StateSlot::Recurrent(RecurrentDomain(i)) => match layers.get(i) {
            Some(CpuLayerState::Gdn { state, .. }) => Ok(vec![state.as_slice()?]),
            _ => Err(Error::State("source-window recurrent domain".into())),
        },
        StateSlot::Kv(KvDomain(i)) => match layers.get(i) {
            Some(CpuLayerState::Attention { keys, values }) => match (keys, values) {
                (None, None) => Ok(vec![&[], &[]]),
                (Some(k), Some(v)) => Ok(vec![k.as_slice()?, v.as_slice()?]),
                _ => Err(Error::State("source-window incomplete KV pair".into())),
            },
            _ => Err(Error::State("source-window KV domain".into())),
        },
    }
}
