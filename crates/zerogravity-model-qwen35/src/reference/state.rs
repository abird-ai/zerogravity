//! Original Qwen CPU diagnostics published by the existing TaskCoordinator.
//! No independent token loop, trained reference or second StateRoot issuer.
//! State slots use the SAME ForwardPlan StateSlot vocabulary; session bytes
//! are provisional FP32 diagnostics, not a persistent checkpoint format.

use crate::accelerator::program::{ConvDomain, KvDomain, RecurrentDomain, StateSlot};
use crate::config::LayerKind;
use crate::reference::layer::{GdnHistory, KvHistory, LayerMath};
use crate::reference::precision::Precision;
use crate::reference::trace::{MODEL_LAYER, Trace, TraceBinding, TraceRecorder};
use crate::source::safetensors::QwenTextStateBytes;
use crate::{Error, Result};
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use zerogravity_core::numerics::{ActivationPrecision, all_finite_f32};
use zerogravity_core::resource_arbiter::GlobalResourceLease;
use zerogravity_core::session_root::RootAttempt;
use zerogravity_core::state::{
    CommittedOutput, PreparedDomain, StateRoot, TaskCoordinator, TaskDraft,
};
use zerogravity_cpu::numerics::{append_validated_le, torch_cpu::attention::rows::Bf16Prefix};
use zerogravity_cpu::source::greedy::{Bf16GreedyHead, GreedyWinner};

mod mtp;
mod pair;
mod prompt;
mod verification;
pub use pair::PreparedCpuPair;
pub use prompt::PromptWindow;
pub use verification::{GreedyReadout, PreparedGreedy};

// Previous symbols: ORIGINAL_KV_V1, ORIGINAL_CONV_V1, ORIGINAL_RECURRENCE_V1.
pub const KV_V1: u64 = 0x5157_3801;
pub const CONV_V1: u64 = 0x5157_3802;
pub const RECURRENT_V1: u64 = 0x5157_3803;
const APPEND_FROM: u64 = 256;
const MAX_DOMAIN_BYTES: usize = 64 * 1024 * 1024;
// Interleaved FP32 K/V, up to 1,024 lanes each at 32K positions.
const MAX_INDEXED_KV_BYTES: usize = 256 * 1024 * 1024;
const MAX_QUALIFIED_LAYERS: usize = 128;
fn named(slot: StateSlot, dtype: Precision) -> (String, u64) {
    let offset = match dtype {
        Precision::F32 => 0,
        Precision::Bf16Diagnostic => 0x10,
        Precision::Bf16CpuAvx2Diagnostic => 0x20,
        // 0x30 used scalar recurrence and late-rounded rotary/gating.
        Precision::DynamicFp8Diagnostic => 0x40,
    };
    let (name, schema) = match slot {
        StateSlot::Kv(KvDomain(i)) => (format!("qwen.original.kv.{i}"), KV_V1),
        StateSlot::Conv(ConvDomain(i)) => (format!("qwen.original.conv.{i}"), CONV_V1),
        StateSlot::Recurrent(RecurrentDomain(i)) => {
            (format!("qwen.original.recurrent.{i}"), RECURRENT_V1)
        }
    };
    (name, schema + offset)
}

fn encode(values: &[f32]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    append_encoded(&mut out, values)?;
    Ok(out)
}

fn encode_greedy(winner: GreedyWinner) -> Vec<u8> {
    let mut payload = Vec::with_capacity(8);
    payload.extend_from_slice(&winner.token.to_le_bytes());
    payload.extend_from_slice(&winner.value.to_le_bytes());
    payload
}

fn append_encoded(out: &mut Vec<u8>, values: &[f32]) -> Result<()> {
    let bytes = std::mem::size_of_val(values);
    if out
        .len()
        .checked_add(bytes)
        .is_none_or(|size| size > MAX_DOMAIN_BYTES)
    {
        return Err(Error::Limit(
            "Qwen domain exceeds finite diagnostic budget".into(),
        ));
    }
    out.reserve_exact(bytes);
    append_validated_le(out, values, ActivationPrecision::F32)
        .map_err(|_| Error::Limit("Qwen domain exceeds finite diagnostic budget".into()))
}

fn decode(raw: &[u8], count: usize) -> Result<Vec<f32>> {
    if count.checked_mul(4) != Some(raw.len()) {
        return Err(Error::Malformed(
            "Qwen original state domain bytes/length".into(),
        ));
    }
    let result = raw
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().expect("four byte chunks")))
        .collect::<Vec<_>>();
    if !all_finite_f32(&result) {
        return Err(Error::Malformed(
            "nonfinite committed Qwen domain bytes".into(),
        ));
    }
    Ok(result)
}

fn view_state(bytes: &[u8], count: usize) -> Result<Cow<'_, [f32]>> {
    view_domain(bytes, count, MAX_DOMAIN_BYTES)
}

fn view_domain(bytes: &[u8], count: usize, limit: usize) -> Result<Cow<'_, [f32]>> {
    if bytes.len() > limit {
        return Err(Error::Limit("Qwen committed domain exceeds budget".into()));
    }
    if cfg!(target_endian = "little") {
        // SAFETY: every F32 bit pattern is valid and the slice borrows
        // immutable bytes. Consumers validate precision and finiteness.
        let (prefix, values, suffix) = unsafe { bytes.align_to::<f32>() };
        if prefix.is_empty() && suffix.is_empty() && values.len() == count {
            return Ok(Cow::Borrowed(values));
        }
    }
    decode(bytes, count).map(Cow::Owned)
}

/// An unpublished, source-pinned proposal for the existing coordinator.
/// Retaining this borrow prevents its source allocation/host RAM lease from
/// being destroyed before the publication decision.
#[must_use = "dropping a prepared Qwen numerical layer does not publish a root"]
pub struct PreparedLayer<'m, 'b, 's, T = Vec<f32>> {
    math: &'m LayerMath<'b, 's>,
    cancelled: Option<&'m AtomicBool>,
    domains: Vec<PreparedDomain>,
    output: T,
    // Drop numerical buffers before returning their host charge.
    draft: TaskDraft,
}
impl<T> PreparedLayer<'_, '_, '_, T> {
    pub fn base_root(&self) -> u64 {
        self.draft.attempt().base().root()
    }
    pub fn proposed_frontier(&self) -> u64 {
        self.draft.attempt().frontier()
    }
    pub fn required_domains(&self) -> usize {
        self.domains.len()
    }
    fn publish_payload(
        self,
        coordinator: &mut TaskCoordinator,
        payload: Vec<u8>,
    ) -> Result<CommittedOutput> {
        drop(self.output);
        coordinator.publish_source_bound_cancellable(
            self.math.source_identity(),
            self.draft,
            self.domains,
            payload,
            self.cancelled,
        )
    }
}

impl PreparedLayer<'_, '_, '_> {
    pub fn output(&self) -> &[f32] {
        &self.output
    }
    pub fn publish(self, coordinator: &mut TaskCoordinator) -> Result<CommittedOutput> {
        let payload = encode(&self.output)?;
        self.publish_payload(coordinator, payload)
    }

    fn commit_state(self, coordinator: &mut TaskCoordinator) -> Result<()> {
        if !self.output.is_empty() {
            return Err(Error::State(
                "prefill draft has an unexpected readout".into(),
            ));
        }
        coordinator.commit_source_bound_state(
            self.math.source_identity(),
            self.draft,
            self.domains,
            self.cancelled,
        )
    }
}

impl PreparedLayer<'_, '_, '_, GreedyWinner> {
    pub fn evaluated_rows(&self) -> usize {
        self.output.evaluated_rows
    }

    /// One compact packet: little-endian u32 token ID, then original F32 bits.
    pub fn publish(self, coordinator: &mut TaskCoordinator) -> Result<CommittedOutput> {
        let payload = encode_greedy(self.output);
        self.publish_payload(coordinator, payload)
    }
}

/// Complete analytical token candidate: all source-bound original
/// layer state updates and final diagnostic logits are one immutable
/// proposal. The same TaskCoordinator publication path is the ONLY
/// way to commit the whole token, never partial individual layers.
#[must_use = "an original Qwen token proposal is not a published state root"]
pub struct PreparedToken<'m, 'b, 's> {
    step: PreparedLayer<'m, 'b, 's>,
    trace: Option<Trace>,
}
impl PreparedToken<'_, '_, '_> {
    /// Opt-in candidate trace: never exposed or persisted by normal decode.
    pub fn trace(&self) -> Option<&Trace> {
        self.trace.as_ref()
    }
    pub fn logits(&self) -> &[f32] {
        self.step.output()
    }
    pub fn proposed_frontier(&self) -> u64 {
        self.step.proposed_frontier()
    }
    pub fn base_root(&self) -> u64 {
        self.step.base_root()
    }
    pub fn required_domains(&self) -> usize {
        self.step.required_domains()
    }
    pub fn publish(self, coordinator: &mut TaskCoordinator) -> Result<CommittedOutput> {
        self.step.publish(coordinator)
    }
}

struct LayerRequest<'a> {
    keep_output: bool,
    append_kv: Option<&'a TaskCoordinator>,
    earlier: &'a mut [Vec<PreparedDomain>],
}

struct AdmittedRows<'a> {
    draft: TaskDraft,
    _workspace: GlobalResourceLease,
    append_kv: Option<&'a TaskCoordinator>,
    proposal_bytes: u64,
}

#[derive(Clone, Copy)]
enum TokenReadout {
    StateOnly,
    Logits,
    // Private verification always stages complete domains, even on its first step.
    SequenceLogits,
    Trace(Option<usize>),
    Greedy,
}

impl TokenReadout {
    fn has_readout(self) -> bool {
        !matches!(self, Self::StateOnly)
    }
}

/// Pure source-specific domain/codec bridge. It borrows the original
/// already validated Qwen numerics; it does not own TaskCoordinator or
/// implement a separate source/session execution scheduler.
pub struct StateBridge<'m, 'b, 's> {
    math: &'m LayerMath<'b, 's>,
    cancelled: Option<&'m AtomicBool>,
}
impl<'m, 'b, 's> StateBridge<'m, 'b, 's> {
    pub fn new(math: &'m LayerMath<'b, 's>) -> Self {
        Self {
            math,
            cancelled: None,
        }
    }

    /// Use a request-scoped, one-way cancellation flag through publication.
    pub fn with_cancellation(mut self, cancelled: &'m AtomicBool) -> Self {
        self.cancelled = Some(cancelled);
        self
    }

    fn check_cancelled(&self) -> Result<()> {
        if self
            .cancelled
            .is_some_and(|flag| flag.load(Ordering::Acquire))
        {
            return Err(Error::State("original Qwen computation cancelled".into()));
        }
        Ok(())
    }

    pub fn typed_domains(&self, layer: usize) -> Result<Vec<StateSlot>> {
        match self.math.geometry().layers.get(layer) {
            Some(LayerKind::FullAttention) => Ok(vec![StateSlot::Kv(KvDomain(layer))]),
            Some(LayerKind::LinearAttention) => Ok(vec![
                StateSlot::Conv(ConvDomain(layer)),
                StateSlot::Recurrent(RecurrentDomain(layer)),
            ]),
            _ => Err(Error::Unsupported(
                "unregistered Qwen layer for source state bridge".into(),
            )),
        }
    }

    fn model_layers(&self) -> Result<&[LayerKind]> {
        let layers = &self.math.geometry().layers;
        if layers.is_empty() || layers.len() > MAX_QUALIFIED_LAYERS {
            return Err(Error::Limit("original Qwen diagnostic layer budget".into()));
        }
        Ok(layers)
    }

    /// Encoded payload for one complete, nonempty diagnostic root.
    /// Not a reservation for roots, competing drafts, snapshots or scratch.
    pub fn diagnostic_state_bytes(&self, frontier: u64) -> Result<u64> {
        self.state_sizes(frontier, None)?.total()
    }

    fn kv_domain_limit(&self) -> usize {
        if self.math.indexed_bf16_decoder() {
            MAX_INDEXED_KV_BYTES
        } else {
            MAX_DOMAIN_BYTES
        }
    }

    fn state_sizes(&self, frontier: u64, layer: Option<LayerKind>) -> Result<QwenTextStateBytes> {
        let precision = self.math.dtype();
        if !(1..=self.math.context_limit()).contains(&frontier) {
            return Err(Error::Limit("original Qwen diagnostic context".into()));
        }
        let layers = match layer.as_ref() {
            Some(kind) => std::slice::from_ref(kind),
            None => self.model_layers()?,
        };
        let linear = layers
            .iter()
            .filter(|&&k| k == LayerKind::LinearAttention)
            .count() as u64;
        let full = layers.len() as u64 - linear;
        let mut sizes = self
            .math
            .config()
            .state_bytes_for_layers(frontier, linear, full)?;
        // Each layer of a given kind has the same source geometry. MTP
        // checks its separate tap and KV domain in mtp_bytes.
        if sizes.convolution.max(sizes.recurrent) > linear * MAX_DOMAIN_BYTES as u64
            || sizes.kv > full * self.kv_domain_limit() as u64
        {
            return Err(Error::Limit(
                "original Qwen diagnostic domain budget".into(),
            ));
        }
        if layer.is_none() && self.math.mtp_enabled() {
            sizes.kv = sizes
                .kv
                .checked_add(self.mtp_bytes(frontier)?)
                .ok_or_else(|| Error::Limit("original Qwen total KV extent".into()))?;
        }
        let total = sizes.total()?;
        // Encoded root policy only; live roots, drafts and scratch still
        // compete independently on the source host arbiter.
        // Indexed BF16 is bounded by its actual domain shapes, not
        // a fixed sum smaller than a valid model's initial recurrent state.
        let max_bytes = match precision {
            Precision::Bf16CpuAvx2Diagnostic if self.math.index_sha256().is_some() => None,
            Precision::DynamicFp8Diagnostic => Some(256 << 20),
            _ => Some(128 << 20),
        };
        if max_bytes.is_some_and(|limit| total > limit) {
            return Err(Error::Limit(
                "original Qwen total state exceeds diagnostic bound".into(),
            ));
        }
        Ok(sizes)
    }

    fn coordinator(
        &self,
        epoch: u64,
        domains: impl IntoIterator<Item = (String, u64)>,
    ) -> Result<TaskCoordinator> {
        TaskCoordinator::new_host_bound(
            epoch,
            self.math.source_identity(),
            domains,
            self.math.host(),
        )
    }

    /// Charge the private encoded root and readout before any numerical work.
    /// Layer buffers are transient: only the largest sequential scope is live.
    fn admit<const ROWS: usize>(
        &self,
        coordinator: &TaskCoordinator,
        attempt: RootAttempt,
        sizes: QwenTextStateBytes,
        whole_model: bool,
        output_width: u64,
    ) -> Result<(TaskDraft, GlobalResourceLease)> {
        let (output, scratch) =
            self.draft_workspace::<ROWS>(attempt.frontier(), sizes, whole_model, output_width)?;
        coordinator.admit_host_draft(
            self.math.host(),
            attempt,
            sizes.kv,
            sizes.convolution + sizes.recurrent,
            output,
            scratch,
        )
    }

    fn draft_workspace<const ROWS: usize>(
        &self,
        frontier: u64,
        sizes: QwenTextStateBytes,
        whole_model: bool,
        output_width: u64,
    ) -> Result<(u64, u64)> {
        let cfg = self.math.config();
        let g = cfg.geometry();
        let hidden = u128::from(g.hidden_size) * ROWS as u128;
        let extent = |bytes: u128| {
            u64::try_from(bytes).map_err(|_| Error::Limit("Qwen diagnostic host extent".into()))
        };
        let output = extent(4 * u128::from(output_width))?;
        let mut peak = 0;
        if sizes.recurrent != 0 {
            let layer = cfg.state_bytes_for_layers(frontier, 1, 0)?;
            // Keep the full materialized recurrence allowance even when
            // streaming products. Include conv, repeated Q/K, packed QKV,
            // gates, coefficients and gated outputs.
            let projection_rows = 2 * (ROWS as u128 - 1);
            peak = 8 * u128::from(layer.recurrent)
                + (12 + projection_rows) * u128::from(layer.convolution);
        }
        if sizes.kv != 0 {
            let layer = cfg.state_bytes_for_layers(frontier, 0, 1)?;
            let t = u128::from(frontier);
            let heads = u128::from(g.num_attention_heads);
            // Retain the conservative decoded KV + slab allowance even when
            // borrowing. Include Q/K/V, gates, rotations, score planes and PV.
            let slabs = 2 * u128::from(layer.kv) + 8 * t * size_of::<Arc<[f32]>>() as u128;
            // Raw BF16 keeps QK dots/scores, cast scores, softmax
            // exponentials/probabilities and cast probabilities together.
            let planes = if self.math.indexed_bf16_decoder() {
                6
            } else {
                3
            };
            let rows = 20 * heads * u128::from(g.head_dim) + (planes * heads + 4) * t;
            // Both cached FP8 and raw indexed BF16 tiles can hold the
            // independent readers' complete score planes simultaneously.
            let live = if self.math.dtype() == Precision::DynamicFp8Diagnostic
                || (self.math.indexed_bf16_decoder() && matches!(ROWS, 4 | 8))
            {
                ROWS as u128
            } else {
                1
            };
            peak = peak.max(slabs + 4 * rows * live);
        }
        if whole_model {
            // Gate/up/fused, rounded inputs and activation packs; raw head
            // overlaps its separately admitted, rounded numerical readout.
            peak = peak
                .max(4 * 8 * u128::from(cfg.intermediate_size()) * ROWS as u128)
                .max(output.into());
        }
        // Residual, normalization, projection inputs, packs and output rows.
        let scratch = extent(peak + 4 * 16 * hidden)?;
        Ok((output, scratch))
    }

    /// Register ALL GDN convolution/recurrent and full-attention KV state
    /// domains on the existing source-bound TaskCoordinator. This extends
    /// the previous single-layer diagnostic; it never owns another session.
    pub fn coordinator_for_model(&self, epoch: u64) -> Result<TaskCoordinator> {
        let layers = self.model_layers()?;
        let mut domains = Vec::new();
        for layer in 0..layers.len() {
            domains.extend(
                self.typed_domains(layer)?
                    .into_iter()
                    .map(|slot| named(slot, self.math.dtype())),
            );
        }
        if self.math.mtp_enabled() {
            self.require_mtp()?;
            domains.push((mtp::MTP_DOMAIN.0.into(), mtp::MTP_DOMAIN.1));
        }
        self.coordinator(epoch, domains)
    }

    /// Validate the COMPLETE state-domain schema, not a subset. A root
    /// missing a late layer must refuse before computing any next token.
    fn validate_model_owner(&self, coordinator: &TaskCoordinator) -> Result<()> {
        if coordinator.source_identity() != Some(self.math.source_identity())
            || coordinator.root().frontier >= self.math.context_limit()
        {
            return Err(Error::State(
                "foreign model root or exhausted original Qwen context".into(),
            ));
        }
        let roles = self.model_layers()?;
        let mut expected = 0usize;
        for layer in 0..roles.len() {
            for slot in self.typed_domains(layer)? {
                let (name, schema) = named(slot, self.math.dtype());
                if coordinator
                    .root()
                    .domains
                    .get(&name)
                    .is_none_or(|v| v.schema != schema)
                {
                    return Err(Error::State(
                        "missing/mismatched original Qwen full-model domain".into(),
                    ));
                }
                expected = expected
                    .checked_add(1)
                    .ok_or_else(|| Error::Limit("original model state domain count".into()))?;
            }
        }
        if self.math.mtp_enabled() {
            self.require_mtp()?;
            if coordinator
                .root()
                .domains
                .get(mtp::MTP_DOMAIN.0)
                .is_none_or(|entry| entry.schema != mtp::MTP_DOMAIN.1)
            {
                return Err(Error::State(
                    "missing/mismatched original Qwen MTP domain".into(),
                ));
            }
            expected += 1;
        }
        if expected != coordinator.root().domains.len() {
            return Err(Error::State(
                "extra original Qwen model state domain".into(),
            ));
        }
        Ok(())
    }

    /// State-only intermediate prompt ingestion for bound W8A8 math. The
    /// final prompt ID must be passed to the ordinary token readout.
    pub fn prefill_dynamic_fp8(
        &self,
        coordinator: &mut TaskCoordinator,
        tokens: &[u32],
    ) -> Result<()> {
        if self.math.dtype() != Precision::DynamicFp8Diagnostic {
            return Err(Error::Unsupported(
                "FP8 prefill requires bound W8A8 math".into(),
            ));
        }
        self.prefill_state_only(coordinator, tokens, 1)
    }

    /// Ingest only the intermediate prompt IDs on indexed BF16 AVX2 math.
    /// After pressure or cancellation resume from the committed frontier.
    /// The final prompt ID must go through the ordinary token readout.
    pub fn prefill_diagnostic_bf16(
        &self,
        coordinator: &mut TaskCoordinator,
        tokens: &[u32],
    ) -> Result<()> {
        self.require_bf16_prefill()?;
        self.prefill_state_only(coordinator, tokens, 1)
    }

    /// Explicit BF16 diagnostic window. Commit whole pairs (or one tail)
    /// without readouts; a failed pair leaves the last committed root intact.
    pub fn prefill_diagnostic_bf16_paired(
        &self,
        coordinator: &mut TaskCoordinator,
        tokens: &[u32],
    ) -> Result<()> {
        self.require_bf16_prefill()?;
        self.prefill_state_only(coordinator, tokens, 2)
    }

    fn require_bf16_prefill(&self) -> Result<()> {
        if self.math.dtype() != Precision::Bf16CpuAvx2Diagnostic
            || self.math.index_sha256().is_none()
        {
            return Err(Error::Unsupported(
                "BF16 prefill requires indexed BF16 AVX2 diagnostic math".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn prefill_state_only(
        &self,
        coordinator: &mut TaskCoordinator,
        tokens: &[u32],
        width: usize,
    ) -> Result<()> {
        self.check_cancelled()?;
        self.validate_model_owner(coordinator)?;
        if tokens.is_empty() {
            return Ok(());
        }
        let frontier = u64::try_from(tokens.len())
            .ok()
            .and_then(|n| coordinator.root().frontier.checked_add(n))
            .ok_or_else(|| Error::Limit("original Qwen prompt extent".into()))?;
        self.state_sizes(frontier, None)?;
        let vocab = self.math.geometry().vocab_size;
        if tokens.iter().any(|&token| u64::from(token) >= vocab) {
            return Err(Error::Malformed(
                "original Qwen prompt token outside source vocabulary".into(),
            ));
        }
        // Each commit preserves the validated owner and complete domain schema.
        for window in tokens.chunks(width) {
            let root = coordinator.root();
            let attempt = coordinator.begin_advance(window.len() as u64)?;
            let step = match *window {
                [first, second] => {
                    self.prepare_rows_using(
                        coordinator,
                        root,
                        attempt,
                        [first, second],
                        TokenReadout::StateOnly,
                        |_, _| Ok(Vec::new()),
                    )?
                    .0
                }
                [token] => {
                    self.prepare_token_from(
                        coordinator,
                        root,
                        attempt,
                        token,
                        TokenReadout::StateOnly,
                    )?
                    .step
                }
                _ => unreachable!("state-only window is at most a pair"),
            };
            step.commit_state(coordinator)?;
        }
        Ok(())
    }

    /// Analytical FP32-only full-token DIAGNOSTIC. The source math shares
    /// Qwen's single monomorphized layer traversal but is NOT trained BF16
    /// mathematical-backend parity; it cannot enable public run/serve.
    /// Every domain comes from one root and all next domains are staged
    /// before atomic publication by the existing TaskCoordinator.
    pub fn prepare_diagnostic_token_f32(
        &self,
        coordinator: &TaskCoordinator,
        token: u32,
    ) -> Result<PreparedToken<'m, 'b, 's>> {
        if self.math.dtype() != Precision::F32 {
            return Err(Error::Unsupported(
                "FP32 Qwen root requires FP32 source math".into(),
            ));
        }
        self.prepare_token_with_dtype(coordinator, token, TokenReadout::Logits)
    }
    /// BF16 source dtype-boundary experiment, NOT trained-HF parity.
    pub fn prepare_diagnostic_token_bf16(
        &self,
        coordinator: &TaskCoordinator,
        token: u32,
    ) -> Result<PreparedToken<'m, 'b, 's>> {
        if !self.math.dtype().is_bf16() {
            return Err(Error::Unsupported(
                "BF16 diagnostic requires BF16-bound math".into(),
            ));
        }
        self.prepare_token_with_dtype(coordinator, token, TokenReadout::Logits)
    }
    /// Same mathematical/state path as normal diagnostics; exact layer
    /// observations are captured privately and bounded (not streamed).
    pub fn prepare_diagnostic_token_bf16_with_trace(
        &self,
        coordinator: &TaskCoordinator,
        token: u32,
    ) -> Result<PreparedToken<'m, 'b, 's>> {
        if !self.math.dtype().is_bf16() {
            return Err(Error::Unsupported(
                "BF16 trace requires BF16 source math".into(),
            ));
        }
        self.prepare_token_with_dtype(coordinator, token, TokenReadout::Trace(Some(0)))
    }
    pub fn prepare_diagnostic_token_f32_with_trace(
        &self,
        coordinator: &TaskCoordinator,
        token: u32,
    ) -> Result<PreparedToken<'m, 'b, 's>> {
        if self.math.dtype() != Precision::F32 {
            return Err(Error::Unsupported(
                "FP32 trace requires FP32 source math".into(),
            ));
        }
        self.prepare_token_with_dtype(coordinator, token, TokenReadout::Trace(Some(0)))
    }
    /// Capture all bounded operator stages but only the selected GDN
    /// FP32 recurrent state. None omits those large state tensors.
    /// A 27B checkpoint can have dozens of multi-MiB GDN states;
    /// storing all would violate the diagnostic trace budget.
    pub fn prepare_diagnostic_token_bf16_with_selected_trace(
        &self,
        coordinator: &TaskCoordinator,
        token: u32,
        gdn_state_layer: Option<usize>,
    ) -> Result<PreparedToken<'m, 'b, 's>> {
        if !self.math.dtype().is_bf16() {
            return Err(Error::Unsupported(
                "BF16 selected trace requires BF16 source math".into(),
            ));
        }
        if gdn_state_layer.is_some_and(|i| {
            self.math.geometry().layers.get(i) != Some(&LayerKind::LinearAttention)
        }) {
            return Err(Error::Malformed(
                "trace-selected GDN layer is not recurrent".into(),
            ));
        }
        self.prepare_token_with_dtype(coordinator, token, TokenReadout::Trace(gdn_state_layer))
    }
    fn prepare_token_with_dtype(
        &self,
        coordinator: &TaskCoordinator,
        token: u32,
        readout: TokenReadout,
    ) -> Result<PreparedToken<'m, 'b, 's>> {
        self.validate_model_owner(coordinator)?;
        self.prepare_token_from(
            coordinator,
            coordinator.root(),
            coordinator.begin_advance(1)?,
            token,
            readout,
        )
    }

    fn prepare_token_from(
        &self,
        coordinator: &TaskCoordinator,
        root: &StateRoot,
        attempt: RootAttempt,
        token: u32,
        readout: TokenReadout,
    ) -> Result<PreparedToken<'m, 'b, 's>> {
        let (step, trace) = self.prepare_rows_using(
            coordinator,
            root,
            attempt,
            [token],
            readout,
            |[last], recorder| {
                if !readout.has_readout() {
                    return Ok(Vec::new());
                }
                let logits = self.math.final_logits(last)?;
                if let Some(t) = recorder {
                    t.observe(MODEL_LAYER, "final_logits", &logits)?;
                }
                Ok(logits)
            },
        )?;
        Ok(PreparedToken { step, trace })
    }

    /// Private compact greedy readout. The final packet is not available
    /// until the existing coordinator publishes all domains atomically.
    pub fn prepare_diagnostic_greedy_token_bf16(
        &self,
        coordinator: &TaskCoordinator,
        token: u32,
        head: &Bf16GreedyHead<'_>,
    ) -> Result<PreparedLayer<'m, 'b, 's, GreedyWinner>> {
        self.validate_model_owner(coordinator)?;
        self.math.validate_greedy_head(head)?;
        self.prepare_greedy_from(
            coordinator,
            coordinator.root(),
            coordinator.begin_advance(1)?,
            token,
            head,
        )
    }

    fn prepare_greedy_from(
        &self,
        coordinator: &TaskCoordinator,
        root: &StateRoot,
        attempt: RootAttempt,
        token: u32,
        head: &Bf16GreedyHead<'_>,
    ) -> Result<PreparedLayer<'m, 'b, 's, GreedyWinner>> {
        self.prepare_rows_using(
            coordinator,
            root,
            attempt,
            [token],
            TokenReadout::Greedy,
            |[last], _| self.math.greedy_head(head, last),
        )
        .map(|(step, _)| step)
    }

    fn append_sizes(&self, next_frontier: u64, sizes: &mut QwenTextStateBytes) -> Result<usize> {
        let limit = next_frontier
            .next_multiple_of(64)
            .min(self.math.context_limit());
        // Optional slab padding must not reject a valid final partial page.
        // `sizes` already covers the checked logical frontier.
        let (limit, capacity) = match self.state_sizes(limit, None) {
            Ok(padded) => (limit, padded.kv),
            Err(Error::Limit(_)) if limit > next_frontier => (next_frontier, sizes.kv),
            Err(e) => return Err(e),
        };
        let suffix = self.state_sizes(1, None)?.kv;
        sizes.kv = capacity
            .checked_add(suffix)
            .ok_or_else(|| Error::Limit("Qwen KV append allocation".into()))?;
        let layer = self.math.config().state_bytes_for_layers(limit, 0, 1)?;
        usize::try_from(layer.kv).map_err(|_| Error::Limit("Qwen KV append capacity".into()))
    }

    fn bind_appends(&self, draft: &mut TaskDraft, capacity: usize) -> Result<u64> {
        let mut total = 0u64;
        for (layer, kind) in self.math.geometry().layers.iter().enumerate() {
            if *kind == LayerKind::FullAttention {
                let (name, _) = named(StateSlot::Kv(KvDomain(layer)), self.math.dtype());
                draft.append_kv(&name, capacity)?;
                total = total
                    .checked_add(capacity as u64)
                    .ok_or_else(|| Error::Limit("Qwen KV draft extent".into()))?;
            }
        }
        Ok(total)
    }

    fn indexed_append(&self, owner: &TaskCoordinator) -> bool {
        owner.root().frontier >= APPEND_FROM && self.math.indexed_bf16_decoder()
    }

    fn admit_rows<'a, const ROWS: usize>(
        &self,
        owner: &'a TaskCoordinator,
        attempt: RootAttempt,
        mut sizes: QwenTextStateBytes,
        output_width: u64,
        append: bool,
    ) -> Result<AdmittedRows<'a>> {
        debug_assert!(!append || ROWS == 1);
        let capacity = append
            .then(|| self.append_sizes(attempt.frontier(), &mut sizes))
            .transpose()?;
        let mut proposal_bytes = sizes.total()?;
        let (mut draft, workspace) =
            self.admit::<ROWS>(owner, attempt, sizes, true, output_width)?;
        if let Some(capacity) = capacity {
            proposal_bytes = proposal_bytes
                .checked_sub(self.bind_appends(&mut draft, capacity)?)
                .ok_or_else(|| Error::State("Qwen KV capacity exceeds draft".into()))?;
        }
        Ok(AdmittedRows {
            draft,
            _workspace: workspace,
            append_kv: append.then_some(owner),
            proposal_bytes,
        })
    }

    fn embed_rows<const ROWS: usize>(&self, tokens: [u32; ROWS]) -> Result<[Vec<f32>; ROWS]> {
        let mut embedded = [const { Vec::new() }; ROWS];
        let width = self.math.hidden_width()?;
        for (dst, token) in embedded.iter_mut().zip(tokens) {
            *dst = self.math.embed_token(token)?;
            if dst.len() != width {
                return Err(Error::State("original Qwen embedding hidden width".into()));
            }
        }
        Ok(embedded)
    }

    fn validate_proposal(
        root: &StateRoot,
        domains: &[PreparedDomain],
        mut remaining: u64,
    ) -> Result<()> {
        for entry in domains {
            remaining = remaining
                .checked_sub(entry.bytes.len() as u64)
                .ok_or_else(|| Error::State("original Qwen state larger than planned".into()))?;
        }
        if domains.len() != root.domains.len() || remaining != 0 {
            return Err(Error::State(
                "incomplete original Qwen full-model state proposal".into(),
            ));
        }
        Ok(())
    }

    fn forward_rows<const ROWS: usize>(
        &self,
        root: &StateRoot,
        tokens: [u32; ROWS],
        readout: TokenReadout,
        mut recorder: Option<&mut TraceRecorder>,
        append_kv: Option<&TaskCoordinator>,
        earlier: &mut [Vec<PreparedDomain>],
    ) -> Result<([Vec<f32>; ROWS], Vec<PreparedDomain>)> {
        let geometry = self.math.geometry();
        let next_frontier = root.frontier + ROWS as u64;
        let embedded = self.embed_rows(tokens)?;
        if let Some(t) = recorder.as_deref_mut() {
            t.observe(MODEL_LAYER, "embedding", &embedded[0])?;
        }
        let mut domains = Vec::with_capacity(root.domains.len());
        let last =
            crate::run_layer_sequence(&geometry.layers, embedded, |layer, _, mut residual| {
                let state_only = !readout.has_readout()
                    && layer + 1 == geometry.layers.len()
                    && !self.math.mtp_enabled();
                // At Standard the BF16 window did not benefit in the matched run.
                let keep_output =
                    !state_only || self.math.dtype() != Precision::DynamicFp8Diagnostic;
                let (attention, mut proposed) = self.prepare_layer_rows(
                    layer,
                    root,
                    residual.each_ref().map(Vec::as_slice),
                    next_frontier,
                    LayerRequest {
                        keep_output,
                        append_kv,
                        earlier,
                    },
                    recorder.as_deref_mut(),
                )?;
                if let Some(t) = recorder.as_deref_mut() {
                    t.observe(layer, "attention_output", &attention[0])?;
                }
                domains.append(&mut proposed);
                if state_only {
                    return Ok(residual);
                }
                for (r, a) in residual.iter_mut().zip(&attention) {
                    *r = self.math.residual_add(r, a)?;
                }
                if let Some(t) = recorder.as_deref_mut() {
                    t.observe(layer, "post_attention_residual", &residual[0])?;
                }
                let result = self.math.propose_ffn_rows(
                    layer,
                    residual.each_ref().map(Vec::as_slice),
                    recorder.as_deref_mut(),
                )?;
                if let Some(t) = recorder.as_deref_mut() {
                    t.observe(layer, "post_ffn_residual", &result[0])?;
                }
                Ok(result)
            })?;
        Ok((last, domains))
    }

    fn prepare_rows_using<const ROWS: usize, T>(
        &self,
        coordinator: &TaskCoordinator,
        root: &StateRoot,
        attempt: RootAttempt,
        tokens: [u32; ROWS],
        readout: TokenReadout,
        project: impl FnOnce([&[f32]; ROWS], Option<&mut TraceRecorder>) -> Result<T>,
    ) -> Result<(PreparedLayer<'m, 'b, 's, T>, Option<Trace>)> {
        self.check_cancelled()?;
        debug_assert_eq!(attempt.frontier() - root.frontier, ROWS as u64);
        debug_assert!(
            ROWS == 1
                || matches!(
                    readout,
                    TokenReadout::StateOnly | TokenReadout::SequenceLogits
                )
        );
        let selected_gdn_state = match readout {
            TokenReadout::Trace(layer) => Some(layer),
            _ => None,
        };
        let trace_index = selected_gdn_state
            .map(|_| {
                self.math.index_sha256().ok_or_else(|| {
                    Error::Unsupported(
                        "indexed Qwen trace cannot describe single-file weights".into(),
                    )
                })
            })
            .transpose()?;
        let mut recorder = selected_gdn_state
            .map(|layer| TraceRecorder::new(root.frontier as usize, layer))
            .transpose()?;
        let next_frontier = attempt.frontier();
        let sizes = self.state_sizes(next_frontier, None)?;
        let append_fp8 = ROWS == 1
            && !readout.has_readout()
            && self.math.dtype() == Precision::DynamicFp8Diagnostic
            && !self.math.mtp_enabled()
            && root.frontier >= APPEND_FROM;
        let append_bf16 = ROWS == 1
            && matches!(readout, TokenReadout::StateOnly | TokenReadout::Logits)
            && self.indexed_append(coordinator);
        let geometry = self.math.geometry();
        let output_width = match readout {
            TokenReadout::StateOnly => 0,
            TokenReadout::Greedy => 2,
            TokenReadout::Logits | TokenReadout::SequenceLogits | TokenReadout::Trace(_) => {
                geometry
                    .vocab_size
                    .checked_mul(ROWS as u64)
                    .ok_or_else(|| Error::Limit("original Qwen readout extent".into()))?
            }
        };
        let admit = |append| {
            self.admit_rows::<ROWS>(coordinator, attempt.clone(), sizes, output_width, append)
        };
        let AdmittedRows {
            draft,
            _workspace,
            append_kv,
            proposal_bytes,
        } = match admit(append_fp8 || append_bf16) {
            Err(Error::Resource(_)) if append_bf16 => admit(false)?,
            result => result?,
        };
        let (last, mut domains) =
            self.forward_rows(root, tokens, readout, recorder.as_mut(), append_kv, &mut [])?;
        if self.math.mtp_enabled() {
            domains.push(self.advance_mtp(root, next_frontier, tokens, &last)?);
        }
        Self::validate_proposal(root, &domains, proposal_bytes)?;
        self.check_cancelled()?;
        let output = project(last.each_ref().map(Vec::as_slice), recorder.as_mut())?;
        self.check_cancelled()?;
        let attempt = draft.attempt();
        let trace = recorder
            .zip(trace_index)
            .map(|(t, index)| {
                t.finish(TraceBinding {
                    source: attempt.base().source(),
                    coordinator_id: attempt.base().session().get(),
                    root_id: attempt.base().root(),
                    epoch: attempt.base().session_epoch(),
                    token: tokens[0],
                    dtype: self.math.dtype(),
                    config_sha256: self.math.config_sha256().to_owned(),
                    index_sha256: index.to_owned(),
                    bundle_sha256: self.math.bundle_sha256().to_owned(),
                })
            })
            .transpose()?;
        Ok((
            PreparedLayer {
                math: self.math,
                cancelled: self.cancelled,
                draft,
                domains,
                output,
            },
            trace,
        ))
    }

    pub fn coordinator_for_layer(&self, layer: usize, epoch: u64) -> Result<TaskCoordinator> {
        self.coordinator(
            epoch,
            self.typed_domains(layer)?
                .into_iter()
                .map(|slot| named(slot, self.math.dtype())),
        )
    }
    fn validate_owner(&self, layer: usize, c: &TaskCoordinator) -> Result<()> {
        if c.source_identity() != Some(self.math.source_identity())
            || c.root().frontier >= self.math.context_limit()
        {
            return Err(Error::State(
                "foreign Qwen state source or exhausted context".into(),
            ));
        }
        let required = self.typed_domains(layer)?;
        if c.root().domains.len() != required.len() {
            return Err(Error::State("incomplete Qwen state domains".into()));
        }
        for slot in required {
            let (name, schema) = named(slot, self.math.dtype());
            if c.root()
                .domains
                .get(&name)
                .is_none_or(|entry| entry.schema != schema)
            {
                return Err(Error::State(
                    "Qwen original state slot/schema mismatch".into(),
                ));
            }
        }
        Ok(())
    }
    fn existing<'r>(&self, root: &'r StateRoot, slot: StateSlot) -> Result<&'r [u8]> {
        let (name, schema) = named(slot, self.math.dtype());
        let entry = root
            .domains
            .get(&name)
            .ok_or_else(|| Error::State("missing Qwen committed source domain".into()))?;
        if entry.schema != schema {
            return Err(Error::State("different Qwen state schema".into()));
        }
        Ok(entry.bytes.as_ref())
    }
    /// Read each domain once. Stage intermediate rows only for prompt
    /// lookahead; no StateRoot or publication here.
    fn prepare_layer_rows<const ROWS: usize>(
        &self,
        layer: usize,
        root: &StateRoot,
        hidden: [&[f32]; ROWS],
        next_frontier: u64,
        LayerRequest {
            keep_output,
            append_kv,
            earlier,
        }: LayerRequest<'_>,
        mut trace: Option<&mut TraceRecorder>,
    ) -> Result<([Vec<f32>; ROWS], Vec<PreparedDomain>)> {
        self.check_cancelled()?;
        let mut output = [const { Vec::new() }; ROWS];
        let domains = match self.math.geometry().layers[layer] {
            LayerKind::FullAttention => {
                // Preflight the next complete source KV slab BEFORE
                // running projections or collecting the new history.
                let heads = usize::try_from(self.math.geometry().num_key_value_heads)
                    .map_err(|_| Error::Limit("next Qwen KV heads".into()))?;
                let width = usize::try_from(self.math.geometry().head_dim)
                    .map_err(|_| Error::Limit("next Qwen KV width".into()))?;
                let elems = heads
                    .checked_mul(width)
                    .ok_or_else(|| Error::Limit("Qwen KV dimensions overflow".into()))?;
                let next_count = usize::try_from(next_frontier)
                    .ok()
                    .and_then(|t| t.checked_mul(elems))
                    .and_then(|t| t.checked_mul(8))
                    .ok_or_else(|| Error::Limit("next Qwen KV bytes overflow".into()))?;
                let limit = self.kv_domain_limit();
                if next_count > limit {
                    return Err(Error::Limit(
                        "next Qwen KV prefix exceeds bounded state budget".into(),
                    ));
                }
                let bytes = self.existing(root, StateSlot::Kv(KvDomain(layer)))?;
                let count = usize::try_from(root.frontier)
                    .map_err(|_| Error::Limit("Qwen KV frontier overflow".into()))?;
                if count == 0 && !bytes.is_empty() {
                    return Err(Error::State("nonempty initial Qwen KV".into()));
                }
                let total = count
                    .checked_mul(elems)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| Error::Limit("Qwen KV element count overflow".into()))?;
                let history = view_domain(bytes, total, limit)?;
                let (name, schema) = named(StateSlot::Kv(KvDomain(layer)), self.math.dtype());
                // At frontier zero there are no activation words to certify.
                let prefix = append_kv
                    .filter(|_| count != 0)
                    .map(|owner| owner.host_prefix(&name, &history));
                let mut collected = Vec::with_capacity(if !earlier.is_empty() {
                    elems * 8
                } else if prefix.is_some() {
                    next_count
                        .checked_sub(bytes.len())
                        .ok_or_else(|| Error::State("Qwen KV append length".into()))?
                } else {
                    next_count
                });
                let append = |i: usize,
                              key: &[f32],
                              value: &[f32],
                              collected: &mut Vec<u8>,
                              earlier: &mut [Vec<PreparedDomain>]|
                 -> Result<()> {
                    if key.len() != elems || value.len() != elems {
                        return Err(Error::State("Qwen private KV row width".into()));
                    }
                    let dst = if let Some(row) = earlier.get_mut(i) {
                        row.push(PreparedDomain {
                            name: name.clone(),
                            schema,
                            frontier: root.frontier + i as u64 + 1,
                            bytes: Vec::with_capacity(elems * 8),
                        });
                        &mut row.last_mut().unwrap().bytes
                    } else {
                        collected
                    };
                    // Exact admitted full slab or suffix. Never grow it.
                    append_validated_le(dst, key, ActivationPrecision::F32)?;
                    append_validated_le(dst, value, ActivationPrecision::F32)
                };
                if keep_output {
                    let prior = if self.math.dtype() == Precision::DynamicFp8Diagnostic {
                        KvHistory::Torch(match prefix {
                            Some(prefix) => Bf16Prefix::checked(prefix)?,
                            None => Bf16Prefix::stage(&history, &mut collected)?,
                        })
                    } else {
                        // Indexed BF16 borrows the original raw QK/PV history,
                        // never the W8A8 Torch attention layout or reductions.
                        if let Some(prefix) = prefix {
                            prefix.validate(ActivationPrecision::F32)?;
                        } else {
                            collected.extend_from_slice(bytes);
                        }
                        KvHistory::Raw(&history)
                    };
                    let proposed = self.math.propose_full_attention_window(
                        layer,
                        hidden,
                        prior,
                        count,
                        trace.as_deref_mut(),
                        || self.check_cancelled(),
                    )?;
                    for (i, (key, value)) in proposed.appended.into_iter().enumerate() {
                        append(i, &key, &value, &mut collected, earlier)?;
                    }
                    output = proposed.output;
                } else {
                    if let Some(prefix) = prefix {
                        prefix.validate(ActivationPrecision::F32)?;
                    } else {
                        append_validated_le(&mut collected, &history, ActivationPrecision::F32)
                            .map_err(|_| {
                                Error::Malformed("nonfinite committed Qwen domain bytes".into())
                            })?;
                    }
                    for (i, row) in hidden.into_iter().enumerate() {
                        if i != 0 {
                            self.check_cancelled()?;
                        }
                        let (key, value) = self.math.propose_kv_row(layer, row, count + i)?;
                        append(i, &key, &value, &mut collected, earlier)?;
                    }
                }
                vec![PreparedDomain {
                    name,
                    schema,
                    frontier: next_frontier,
                    bytes: collected,
                }]
            }
            LayerKind::LinearAttention => {
                let conv = self.existing(root, StateSlot::Conv(ConvDomain(layer)))?;
                let rec = self.existing(root, StateSlot::Recurrent(RecurrentDomain(layer)))?;
                let (empty, convolution, recurrent);
                let prefix = if root.frontier == 0 {
                    if !conv.is_empty() || !rec.is_empty() {
                        return Err(Error::State("nonempty initial Qwen GDN".into()));
                    }
                    empty = self.math.empty_gdn_prefix(layer)?;
                    empty.history()
                } else {
                    let (conv_len, rec_len) = self.math.gdn_prefix_lengths(layer)?;
                    convolution = view_state(conv, conv_len)?;
                    recurrent = view_state(rec, rec_len)?;
                    GdnHistory {
                        position: usize::try_from(root.frontier)
                            .map_err(|_| Error::Limit("Qwen GDN frontier".into()))?,
                        convolution: &convolution,
                        recurrent: &recurrent,
                    }
                };
                let encode_gdn = |prefix: &crate::reference::layer::GdnPrefix,
                                  next_frontier: u64|
                 -> Result<_> {
                    if prefix.position() as u64 != next_frontier
                        || prefix.source_identity() != self.math.source_identity()
                        || prefix.layer() != layer
                    {
                        return Err(Error::State("Qwen private GDN frontier changed".into()));
                    }
                    let (cn, cs) = named(StateSlot::Conv(ConvDomain(layer)), self.math.dtype());
                    let (rn, rs) = named(
                        StateSlot::Recurrent(RecurrentDomain(layer)),
                        self.math.dtype(),
                    );
                    Ok([
                        PreparedDomain {
                            name: cn,
                            schema: cs,
                            frontier: next_frontier,
                            bytes: encode(prefix.convolution())?,
                        },
                        PreparedDomain {
                            name: rn,
                            schema: rs,
                            frontier: next_frontier,
                            bytes: encode(prefix.recurrent())?,
                        },
                    ])
                };
                let proposed = self.math.propose_gdn_rows(
                    layer,
                    hidden,
                    prefix,
                    trace,
                    || self.check_cancelled(),
                    |i, prefix| {
                        if let Some(domains) = earlier.get_mut(i) {
                            domains.extend(encode_gdn(prefix, root.frontier + i as u64 + 1)?);
                        }
                        Ok(())
                    },
                )?;
                let mut values = proposed.output;
                let width = self.math.hidden_width()?;
                for out in output.iter_mut().skip(1).rev() {
                    *out = values.split_off(values.len() - width);
                }
                output[0] = values;
                Vec::from(encode_gdn(&proposed.next, next_frontier)?)
            }
            LayerKind::SlidingAttention => {
                return Err(Error::Unsupported(
                    "Qwen sliding attention unqualified".into(),
                ));
            }
        };
        let width = self.math.hidden_width()?;
        if keep_output
            && output
                .iter()
                .any(|row| row.len() != width || row.is_empty() || !all_finite_f32(row))
        {
            return Err(Error::Malformed(
                "Qwen layer output width or finite mismatch".into(),
            ));
        }
        self.check_cancelled()?;
        Ok((output, domains))
    }

    pub fn prepare(
        &self,
        layer: usize,
        coordinator: &TaskCoordinator,
        hidden: &[f32],
    ) -> Result<PreparedLayer<'m, 'b, 's>> {
        self.validate_owner(layer, coordinator)?;
        let attempt = coordinator.begin_advance(1)?;
        self.check_cancelled()?;
        let frontier = attempt.frontier();
        let sizes = self.state_sizes(frontier, Some(self.math.geometry().layers[layer]))?;
        let width = self.math.geometry().hidden_size;
        let (draft, _workspace) = self.admit::<1>(coordinator, attempt, sizes, false, width)?;
        let ([output], domains) = self.prepare_layer_rows(
            layer,
            coordinator.root(),
            [hidden],
            frontier,
            LayerRequest {
                keep_output: true,
                append_kv: None,
                earlier: &mut [],
            },
            None,
        )?;
        Ok(PreparedLayer {
            math: self.math,
            cancelled: self.cancelled,
            draft,
            domains,
            output,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn domain_encoding_round_trip_preserves_bit_patterns_and_rejects_nonfinite() {
        for v in [vec![1.0, -0.0, 2.0], vec![3.0, 4.0]] {
            let decoded = decode(&encode(&v).unwrap(), v.len()).unwrap();
            assert_eq!(
                decoded.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                v.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
        // Exercise the large-slice finite scan and its tail on append.
        let mut values = [f32::from_bits(1); 1025];
        values[1024] = -0.0;
        let mut bytes = vec![42];
        append_encoded(&mut bytes, &values).unwrap();
        assert_eq!(bytes[0], 42);
        assert_eq!(&bytes[1..], values.map(f32::to_le_bytes).as_flattened());
        values[1024] = f32::NEG_INFINITY;
        assert!(append_encoded(&mut bytes, &values).is_err());
        assert_eq!(bytes.len(), 1 + std::mem::size_of_val(&values));
        assert!(decode(&[0, 0, 0], 1).is_err());
        assert!(decode(&f32::NAN.to_le_bytes(), 1).is_err());
        assert!(encode(&[f32::INFINITY]).is_err());
        assert!(decode(&[], usize::MAX).is_err());
    }
}
