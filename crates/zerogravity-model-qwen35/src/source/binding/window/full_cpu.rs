//! Optional observations over the shared source-window CPU traversal.
use super::*;
mod initial;
use super::cpu::{CpuLayerState, read_state};
use crate::accelerator::program::StateSlot;
use crate::host_math::{HostMath, HostValue};
use crate::source::binding::{SourceObserver, SourceOutput};
pub use initial::InitialCoreStage;
pub(crate) use initial::InitialCoreTape;
use std::sync::Arc;
use zerogravity_core::session_root::RootBinding;

pub struct OriginalWindowDiagnosticSession {
    inner: WindowCpuSession,
}
pub struct WindowDiagnosticOutput {
    logits: HostValue,
    binding: RootBinding,
}
pub struct WindowDiagnosticReadback<'a> {
    logits: &'a HostValue,
    layers: &'a [CpuLayerState],
    base: RootBinding,
    prior: &'a [CpuLayerState],
    boundaries: &'a [(WindowDiagnosticBoundary, HostValue)],
    initial_core: Option<&'a InitialCoreTape>,
    prefix: bool,
}
pub(crate) struct WindowDiagnosticTrace<'a, V = HostValue> {
    pub(crate) boundaries: &'a mut Vec<(WindowDiagnosticBoundary, V)>,
    pub(crate) layer9: bool,
    pub(crate) prefix: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowDiagnosticBoundary {
    Embedding,
    Layer(usize),
    FinalNorm,
    Layer9(WindowDiagnosticLayer9Stage),
}
pub use super::traversal::SourceStage as WindowDiagnosticLayer9Stage;

impl<V: Clone> WindowDiagnosticTrace<'_, V> {
    fn record(&mut self, boundary: WindowDiagnosticBoundary, value: &V) {
        self.boundaries.push((boundary, value.clone()));
    }
}
impl<V: Clone> SourceObserver<V> for Option<WindowDiagnosticTrace<'_, V>> {
    fn embedding(&mut self, value: &V) {
        if let Some(trace) = self.as_mut() {
            trace.record(WindowDiagnosticBoundary::Embedding, value);
        }
    }
    fn stage(&mut self, layer: usize, stage: WindowDiagnosticLayer9Stage, value: &V) {
        if layer == 9
            && let Some(trace) = self.as_mut()
            && trace.layer9
        {
            trace.record(WindowDiagnosticBoundary::Layer9(stage), value);
        }
    }
    fn layer(&mut self, layer: usize, value: &V) {
        if let Some(trace) = self.as_mut() {
            trace.record(WindowDiagnosticBoundary::Layer(layer), value);
        }
    }
    fn final_norm(&mut self, value: &V) {
        if let Some(trace) = self.as_mut() {
            trace.record(WindowDiagnosticBoundary::FinalNorm, value);
        }
    }
}

fn diagnostic_token(
    source: &OriginalWindowOperators,
    math: &mut HostMath<'_, '_, '_>,
    states: &mut [CpuLayerState],
    token: u32,
    position: usize,
    trace: Option<WindowDiagnosticTrace<'_>>,
) -> Result<HostValue> {
    let output = if trace.as_ref().is_some_and(|trace| trace.prefix) {
        SourceOutput {
            layers: 10,
            logits: false,
        }
    } else {
        SourceOutput {
            layers: source.geometry().layers.len(),
            logits: true,
        }
    };
    crate::forward::window_source_token(
        source,
        math,
        states,
        token as usize,
        position,
        output,
        trace,
    )
}

impl WindowDiagnosticReadback<'_> {
    pub fn logits(&self) -> Result<&[f32]> {
        if self.prefix {
            return Err(Error::State(
                "prefix has no final RMS or full vocabulary".into(),
            ));
        }
        self.logits.as_slice()
    }
    pub fn completed_prefix_layers(&self) -> Option<usize> {
        if self.prefix { Some(10) } else { None }
    }
    pub fn initial_core(&self, stage: InitialCoreStage) -> Result<&[f32]> {
        self.initial_core
            .ok_or_else(|| Error::State("initial core not observed".into()))?
            .values(stage)
    }
    pub fn base(&self) -> RootBinding {
        self.base
    }
    /// Conv is `[channel,3]` by default; the explicit full-convolution
    /// constructor retains authentic `[channel,4]` state.
    /// Recurrent is original key-major; KV components are token-major K/V.
    pub fn state(&self, slot: StateSlot) -> Result<Vec<&[f32]>> {
        if self.prefix {
            let layer = match slot {
                StateSlot::Conv(crate::accelerator::program::ConvDomain(i))
                | StateSlot::Recurrent(crate::accelerator::program::RecurrentDomain(i))
                | StateSlot::Kv(crate::accelerator::program::KvDomain(i)) => i,
            };
            if layer > 9 {
                return Err(Error::State("unexecuted prefix state domain".into()));
            }
        }
        read_state(self.layers, slot)
    }
    pub fn prior_state(&self, slot: StateSlot) -> Result<Vec<&[f32]>> {
        if self.prefix {
            let layer = match slot {
                StateSlot::Conv(crate::accelerator::program::ConvDomain(i))
                | StateSlot::Recurrent(crate::accelerator::program::RecurrentDomain(i))
                | StateSlot::Kv(crate::accelerator::program::KvDomain(i)) => i,
            };
            if layer > 9 {
                return Err(Error::State("unexecuted prefix prior domain".into()));
            }
        }
        read_state(self.prior, slot)
    }
    /// Borrowed original computed values; tracing never imports expected data.
    pub fn boundary(&self, boundary: WindowDiagnosticBoundary) -> Result<&[f32]> {
        self.boundaries
            .iter()
            .find(|(b, _)| *b == boundary)
            .ok_or_else(|| Error::State("diagnostic boundary absent/not traced".into()))?
            .1
            .as_slice()
    }
}
impl WindowDiagnosticOutput {
    pub fn logits(&self) -> Result<&[f32]> {
        self.logits.as_slice()
    }
    pub fn binding(&self) -> RootBinding {
        self.binding
    }
    pub fn trained_numerical_qualified(&self) -> bool {
        false
    }
}
impl OriginalWindowOperators {
    /// Initial-one/cached-one diagnostic only; never an initial64 retag.
    pub fn diagnostic_session(
        self: &Arc<Self>,
        capacity: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<OriginalWindowDiagnosticSession> {
        self.diagnostic_session_with_convolution(capacity, false, cancel)
    }
    /// Authentic full HF [channel,4] state; same last3 arithmetic input.
    /// Cached MKL-HA exp and trained numerical qualification remain open.
    pub fn diagnostic_full_convolution_session(
        self: &Arc<Self>,
        capacity: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<OriginalWindowDiagnosticSession> {
        self.diagnostic_session_with_convolution(capacity, true, cancel)
    }
    fn diagnostic_session_with_convolution(
        self: &Arc<Self>,
        capacity: usize,
        full_convolution: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<OriginalWindowDiagnosticSession> {
        Ok(OriginalWindowDiagnosticSession {
            inner: self.open_cpu(capacity, full_convolution, cancel)?,
        })
    }
}
impl OriginalWindowDiagnosticSession {
    pub fn binding(&self) -> RootBinding {
        self.inner.binding()
    }
    pub fn domain_count(&self) -> usize {
        self.inner.domain_count()
    }
    pub fn trained_numerical_qualified(&self) -> bool {
        false
    }
    pub fn step(
        &mut self,
        token: u32,
        cancel: Option<&AtomicBool>,
    ) -> Result<WindowDiagnosticOutput> {
        self.step_with(token, cancel, |_| Ok(()))
    }
    /// Validation runs only after synchronous math, before original root commit.
    pub fn step_with(
        &mut self,
        token: u32,
        cancel: Option<&AtomicBool>,
        validate: impl FnOnce(&WindowDiagnosticReadback<'_>) -> Result<()>,
    ) -> Result<WindowDiagnosticOutput> {
        self.step_inner(token, cancel, None, false, validate)
    }
    /// Retain only original computed boundaries until completed validation.
    /// Existing untraced callers retain neither these buffers nor their charge.
    pub fn step_traced_with(
        &mut self,
        token: u32,
        cancel: Option<&AtomicBool>,
        validate: impl FnOnce(&WindowDiagnosticReadback<'_>) -> Result<()>,
    ) -> Result<WindowDiagnosticOutput> {
        self.step_inner(token, cancel, Some(false), false, validate)
    }
    /// Full original traversal with fifteen additional layer9 producers.
    /// Expected-only diagnostics; actual source/geometry and normal publication
    /// rules remain identical to the uninstrumented diagnostic proposal.
    pub fn step_layer9_traced_with(
        &mut self,
        token: u32,
        cancel: Option<&AtomicBool>,
        validate: impl FnOnce(&WindowDiagnosticReadback<'_>) -> Result<()>,
    ) -> Result<WindowDiagnosticOutput> {
        check_cancel(cancel)?;
        if self.inner.layers.len() != 64
            || self.inner.source.geometry().hidden_size != 5120
            || self.inner.source.gdn_contract(9)?.value_heads != 48
            || self.inner.source.gdn_contract(9)?.key_heads != 16
        {
            return Err(Error::Unsupported(
                "layer9 genuine64/H48 diagnostic source".into(),
            ));
        }
        self.step_inner(token, cancel, Some(true), false, validate)
    }
    /// Unpublished original-source prefix. Reuses the same iterator and math;
    /// no final RMS/Head/full-forward/112-domain commit is attempted.
    pub fn observe_initial_core_with(
        &mut self,
        token: u32,
        cancel: Option<&AtomicBool>,
        validate: impl FnOnce(&WindowDiagnosticReadback<'_>) -> Result<()>,
    ) -> Result<()> {
        check_cancel(cancel)?;
        if self.binding().frontier() != 0
            || self.inner.layers.len() != 64
            || self.inner.source.geometry().hidden_size != 5120
            || self.inner.source.gdn_contract(9)?.value_heads != 48
            || self.inner.source.gdn_contract(9)?.key_heads != 16
        {
            return Err(Error::Unsupported(
                "genuine original initial64-object prefix/H48 source".into(),
            ));
        }
        self.step_inner(token, cancel, Some(true), true, validate)
            .map(drop)
    }
    fn step_inner(
        &mut self,
        token: u32,
        cancel: Option<&AtomicBool>,
        trace_layer9: Option<bool>,
        prefix: bool,
        validate: impl FnOnce(&WindowDiagnosticReadback<'_>) -> Result<()>,
    ) -> Result<WindowDiagnosticOutput> {
        let logits = self
            .inner
            .advance(token, cancel, !prefix, |session, proposed| {
                let count = session
                    .layers
                    .len()
                    .checked_add(2 + usize::from(trace_layer9 == Some(true)) * 15)
                    .ok_or_else(|| Error::Limit("diagnostic trace count".into()))?;
                let count = if prefix { 26 } else { count };
                let _trace_metadata = if trace_layer9.is_some() {
                    let bytes = count
                        .checked_mul(std::mem::size_of::<(WindowDiagnosticBoundary, HostValue)>())
                        .ok_or_else(|| Error::Limit("diagnostic trace metadata".into()))?;
                    Some(
                        session
                            .source
                            .source()
                            .reserve_workspace(bytes.max(64 * 1024))?,
                    )
                } else {
                    None
                };
                let mut boundaries = Vec::new();
                if trace_layer9.is_some() {
                    boundaries
                        .try_reserve_exact(count)
                        .map_err(|_| Error::Limit("diagnostic trace allocation".into()))?;
                }
                let mut math = HostMath::for_window_operator_slice(&session.source, cancel, None);
                let inner = if prefix {
                    Some(InitialCoreTape::prepare(&session.source)?)
                } else {
                    None
                };
                math.initial_core_tape = inner.clone();
                let logits = diagnostic_token(
                    &session.source,
                    &mut math,
                    proposed,
                    token,
                    session.binding().frontier() as usize,
                    trace_layer9.map(|layer9| WindowDiagnosticTrace {
                        boundaries: &mut boundaries,
                        layer9,
                        prefix,
                    }),
                )?;
                if trace_layer9.is_some() && boundaries.len() != count {
                    return Err(Error::State(
                        "complete original diagnostic boundary cohort".into(),
                    ));
                }
                drop(math);
                let inner = inner
                    .as_ref()
                    .map(|t| {
                        t.lock()
                            .map_err(|_| Error::State("initial core tape poisoned".into()))
                    })
                    .transpose()?;
                if let Some(t) = inner.as_ref() {
                    t.complete()?;
                }
                validate(&WindowDiagnosticReadback {
                    logits: &logits,
                    layers: proposed,
                    base: session.binding(),
                    prior: &session.layers,
                    boundaries: &boundaries,
                    initial_core: inner.as_deref(),
                    prefix,
                })?;
                Ok(logits)
            })?;
        Ok(WindowDiagnosticOutput {
            logits,
            binding: self.binding(),
        })
    }
    /// Minimal `[channel,3]` by default; the explicit full-convolution
    /// constructor retains all four original frames, including the oldest.
    /// Neither state representation grants trained numerical qualification.
    /// Recurrence is key-major FP32; KV is two token-major components.
    pub fn state(&self, slot: StateSlot) -> Result<Vec<&[f32]>> {
        read_state(&self.inner.layers, slot)
    }
    /// Original cache schema, independently retained in authenticated config.
    /// This metadata is not a claim that all four cache frames were retained.
    pub fn original_convolution_cache_frames(&self) -> usize {
        self.inner.source.binding.gdn_geometry().convolution_kernel
    }
}
