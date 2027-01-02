//! Shared source-verified Qwen3.5 dense text model and CPU value adapter.
//! The typed forward schedule defines the same math for CPU and resident GPU
//! execution. Physical backends specialize values and kernels; the common
//! session authority remains the sole logical root publisher.

#[cfg(any(feature = "cpu", feature = "diagnostic-cpu-checkpoint"))]
use crate::accelerator::KvSlabs;
#[cfg(feature = "cpu")]
use crate::accelerator::{
    AttentionQkCompleted, AttentionQkExecution, AttentionQkRegion, AttentionSoftmaxCompleted,
    AttentionSoftmaxExecution, AttentionSoftmaxRegion, AttentionValueRegion, BinaryOperation,
    BinaryRegion, GdnCoefficientCompleted, GdnCoefficientExecution, GdnCoefficientRegion,
    GdnCoefficients, GdnConvExecution, GdnConvRegion, GdnRecurrentExecution, GdnRecurrentRegion,
    GroupedRmsNormRegion, MatVecKernel, RegionExecution, RmsNormRegion, RopeKvCompleted,
    RopeKvExecution, RopeKvRegion, SiluRegion,
};
use crate::config::{Family, LayerKind, ModelGeometry};
#[cfg(feature = "cpu")]
use crate::session_root::{RootAttempt, RootBinding, SessionAuthority};
use zerogravity_artifacts::SourceWeights;
pub use zerogravity_artifacts::artifact;
#[cfg(all(
    feature = "cpu",
    feature = "source-binding",
    any(target_os = "linux", target_os = "macos", windows)
))]
use zerogravity_cpu::ops::source_rms_inverse;
#[cfg(feature = "cpu")]
use zerogravity_cpu::ops::{GgmlBatch, gdn_conv_step, source_attention_qk_retained};
#[cfg(feature = "cpu")]
pub use zerogravity_cpu::ops::{
    source_attention_qk, source_attention_softmax, source_attention_value,
    source_gdn_recurrent_step, source_grouped_rms_normalize, source_rms_normalize, source_silu,
};
pub mod config;
#[cfg(all(feature = "source-binding", target_os = "linux"))]
pub mod plan;
#[cfg(all(
    feature = "source-binding",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub mod qwen4;
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
pub mod reference;
pub mod source;
#[cfg(any(feature = "cpu", feature = "diagnostic-cpu-checkpoint"))]
use zerogravity_core::numerics::all_finite_f32;
pub use zerogravity_core::{Error, Result, accelerator, session_root};
pub mod model_catalog;
/// Actual text semantic task support, independent of source encoding/backend.
pub const TEXT_TASKS: &[zerogravity_core::task::TaskKind] =
    &[zerogravity_core::task::TaskKind::Language];
#[cfg(feature = "text")]
pub mod tokenize;
#[cfg(feature = "cpu")]
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;
#[cfg(feature = "cpu")]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(any(
    feature = "diagnostic-cpu-checkpoint",
    all(feature = "cpu", feature = "state-checkpoint")
))]
mod checkpoint;
#[cfg(feature = "diagnostic-cpu-checkpoint")]
pub use checkpoint::QwenCheckpoint;
#[cfg(all(feature = "state-checkpoint", feature = "cpu"))]
pub use checkpoint::{CommittedCheckpointCompatibility, CommittedCheckpointMetadata};
mod forward;
#[cfg(all(feature = "source-binding", target_os = "linux"))]
pub mod hybrid_decoder;
mod model_source;
pub use model_source::QwenModelMetadata;
pub mod operator_slice;
pub use forward::run_layer_sequence;
#[cfg(feature = "cpu")]
mod cpu_append;
#[cfg(feature = "cpu")]
pub use cpu_append::CpuAppendSession;
#[cfg(feature = "cpu")]
mod host_math;

/// Opt-in trained-model numerical observation at one token/region boundary.
/// All values are unrounded f32 CPU outputs, without lossy samples. This is
/// reference evidence to compare to an independent source implementation;
/// producing the observations alone does NOT establish such external parity.
pub use zerogravity_core::accelerator::program::PlanObservation as LayerObservation;

#[cfg(feature = "cpu")]
fn observe(
    trace: &mut Option<&mut Vec<LayerObservation>>,
    position: usize,
    layer: usize,
    stage: &'static str,
    values: &[f32],
) {
    if let Some(records) = trace.as_deref_mut() {
        records.push(LayerObservation {
            position,
            layer,
            stage,
            values: values.to_vec(),
        });
    }
}

#[derive(Clone, Debug)]
#[cfg(any(feature = "cpu", feature = "diagnostic-cpu-checkpoint"))]
enum LayerState {
    Delta {
        // Each conv channel stores 3 oldest->newest prior inputs.
        conv: Arc<Vec<f32>>,
        // 16 x 128 x 128 (values row-major; key index contiguous).
        // Reference root snapshots share memory until first mutation.
        state: Arc<Vec<f32>>,
    },
    Full {
        // Append-only immutable token slabs; cloning a prepared root copies
        // small Arc handles, NOT historical KV matrix bytes.
        keys: KvSlabs,
        values: KvSlabs,
    },
}

#[derive(Clone)]
#[cfg(feature = "cpu")]
pub struct QwenState {
    layers: Vec<LayerState>,
    position: usize,
    binding: RootBinding,
    attempt: Option<RootAttempt>,
    // Imported arrays may be shared by later immutable roots and readers.
    // Default builds carry no additional state field or clone operation.
    #[cfg(feature = "state-checkpoint")]
    imported: Option<Arc<zerogravity_core::resource_arbiter::GlobalResourceLease>>,
}

#[cfg(feature = "cpu")]
impl QwenState {
    pub fn position(&self) -> usize {
        self.position
    }

    /// Explicit diagnostic copy of every numerical state domain. Conv and
    /// recurrence retain native flattened order. A KV domain contains all key
    /// token slabs followed by all value token slabs, each in token-major order.
    /// These values do not alter portable checkpoint encoding or fingerprints.
    pub fn domain_values(&self) -> Vec<(crate::accelerator::program::StateSlot, Vec<f32>)> {
        state_domain_values(&self.layers)
    }

    /// Deterministic bit digest for replay diagnostics, not a secure hash.
    pub fn fingerprint(&self) -> u64 {
        state_fingerprint(self.position, &self.layers)
    }
    pub fn approximate_bytes(&self) -> usize {
        state_bytes(&self.layers)
    }

    fn take_attempt(&mut self) -> Result<RootAttempt> {
        self.attempt
            .take()
            .ok_or_else(|| Error::State("CPU decoder state is not a prepared proposal".into()))
    }
}

#[cfg(any(feature = "cpu", feature = "diagnostic-cpu-checkpoint"))]
fn state_domain_values(
    layers: &[LayerState],
) -> Vec<(crate::accelerator::program::StateSlot, Vec<f32>)> {
    use crate::accelerator::program::{ConvDomain, KvDomain, RecurrentDomain, StateSlot};
    let mut result = Vec::new();
    for (layer, state) in layers.iter().enumerate() {
        match state {
            LayerState::Delta { conv, state } => {
                result.push((StateSlot::Conv(ConvDomain(layer)), conv.as_ref().clone()));
                result.push((
                    StateSlot::Recurrent(RecurrentDomain(layer)),
                    state.as_ref().clone(),
                ));
            }
            LayerState::Full { keys, values } => result.push((
                StateSlot::Kv(KvDomain(layer)),
                keys.iter()
                    .chain(values.iter())
                    .flat_map(|row| row.iter().copied())
                    .collect(),
            )),
        }
    }
    result
}

#[cfg(any(feature = "cpu", feature = "diagnostic-cpu-checkpoint"))]
fn state_fingerprint(position: usize, layers: &[LayerState]) -> u64 {
    fn mix(h: &mut u64, v: u64) {
        *h = (*h ^ v).wrapping_mul(0x100000001b3);
    }
    let mut h = 0xcbf29ce484222325_u64;
    mix(&mut h, position as u64);
    for layer in layers {
        match layer {
            LayerState::Delta { conv, state } => {
                mix(&mut h, 0xdede);
                for &x in conv.iter().chain(state.iter()) {
                    mix(&mut h, u64::from(x.to_bits()));
                }
            }
            LayerState::Full { keys, values } => {
                mix(&mut h, 0xfafa);
                for row in keys.iter().chain(values.iter()) {
                    for &x in row.iter() {
                        mix(&mut h, u64::from(x.to_bits()));
                    }
                }
            }
        }
    }
    h
}

#[cfg(any(feature = "cpu", feature = "diagnostic-cpu-checkpoint"))]
fn state_bytes(layers: &[LayerState]) -> usize {
    layers
        .iter()
        .map(|layer| match layer {
            LayerState::Delta { conv, state } => conv
                .len()
                .saturating_add(state.len())
                .saturating_mul(size_of::<f32>()),
            LayerState::Full { keys, values } => {
                keys.logical_bytes().saturating_add(values.logical_bytes())
            }
        })
        .fold(0, usize::saturating_add)
}

/// One immutable, original-checkpoint-backed model allocation shared by
/// arbitrarily many independent sessions. It owns the original GGUF bytes,
/// parsed tensor directory and small source layer constants ONCE. No task
/// cursor, KV cache, mutable device buffer or session epoch lives here.
/// An explicit original HF metadata binding retains the same source owner but
/// refuses sessions/plans until its numerical operators qualify.
///
/// A physical GPU cache keys its immutable weights to this source identity,
/// so sessions of one loaded model may safely reuse an actual source buffer.
pub struct LoadedQwenModel {
    weights: SourceWeights,
    #[cfg(all(feature = "source-binding", target_os = "linux"))]
    original: Option<source::binding::OriginalQwenBinding>,
    geometry: ModelGeometry,
    layers: Vec<CachedLayer>,
    final_norm: Vec<f32>,
    state_specs: Vec<StateSpec>,
    #[cfg(feature = "cpu")]
    initial_layers: std::sync::OnceLock<Vec<LayerState>>,
    eps: f32,
}

/// Immutable numerical state geometry; contains no session allocations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StateSpec {
    Delta { conv: usize, state: usize },
    Full { kv_width: usize },
}

impl StateSpec {
    /// Shared CPU zero template. KV storage starts empty.
    pub fn initial_bytes(specs: &[Self]) -> u64 {
        specs
            .iter()
            .map(|s| match *s {
                Self::Delta { conv, state } => {
                    (conv as u64).saturating_add(state as u64).saturating_mul(4)
                }
                Self::Full { .. } => 0,
            })
            .fold(0, u64::saturating_add)
    }
}

/// Shared CPU/resident portable state admission bound, unchanged from v1.
pub const MAX_QWEN_STATE_BYTES: usize = 1024 * 1024 * 1024;

/// GGUF CPU GDN rounding, fixed for the session. This is independent
/// of tensor packing; changing it can change the generated tokens.
#[cfg(feature = "cpu")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GgufSoftplus {
    /// Existing source, external kernel and checkpoint contract.
    ReferenceV1,
    /// GGML log1pf(expf(x)) with a linear branch above 20.
    Log1p,
}

/// Session arithmetic, independent of the immutable source and of host tiling.
#[cfg(feature = "cpu")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GgufArithmetic {
    /// Log1p GDN and logical GGML reductions without weight repacking.
    Ggml,
    /// Fixed vector reductions, including the ReferenceV1 checkpoint profile.
    Vector(GgufSoftplus),
}

#[cfg(feature = "cpu")]
impl GgufArithmetic {
    fn batch(self, offset: usize, total: usize) -> Result<(GgmlBatch, usize)> {
        let (logical, available) = GgmlBatch::prompt_at(offset, total)?;
        let batch = match self {
            Self::Ggml => logical,
            Self::Vector(_) => GgmlBatch::Reference,
        };
        Ok((batch, available))
    }
}

/// Only the mutable per-request/session frontier and an optional device region
/// specializer. Cloning an Arc<LoadedQwenModel> never clones GGUF bytes.
#[cfg(feature = "cpu")]
pub struct QwenDenseCpu {
    model: Arc<LoadedQwenModel>,
    kernel: Option<Arc<dyn MatVecKernel>>,
    arithmetic: GgufArithmetic,
    max_state_bytes: usize,
    state: QwenState,
    authority: SessionAuthority,
}

/// An exclusive append can move the KV lists into the draft. Only the
/// suffix changes; snapshots and escaping proposals own independent lists.
#[cfg(feature = "cpu")]
struct AppendDraft<'a> {
    session: &'a mut QwenDenseCpu,
    state: QwenState,
    published: bool,
}

#[cfg(feature = "cpu")]
impl<'a> AppendDraft<'a> {
    fn new(session: &'a mut QwenDenseCpu, attempt: RootAttempt) -> Self {
        let state = QwenState {
            layers: Vec::with_capacity(session.state.layers.len()),
            position: session.state.position,
            binding: session.state.binding,
            attempt: Some(attempt),
            #[cfg(feature = "state-checkpoint")]
            imported: session.state.imported.clone(),
        };
        let mut draft = Self {
            session,
            state,
            published: false,
        };
        for layer in &mut draft.session.state.layers {
            draft.state.layers.push(match layer {
                LayerState::Delta { .. } => layer.clone(),
                LayerState::Full { keys, values } => LayerState::Full {
                    keys: std::mem::take(keys),
                    values: std::mem::take(values),
                },
            });
        }
        draft
    }

    fn publish(mut self, cancelled: Option<&AtomicBool>) -> Result<()> {
        let attempt = self.state.take_attempt()?;
        self.session
            .publish_state_cancellable(&mut self.state, attempt, cancelled)?;
        self.published = true;
        Ok(())
    }
}

#[cfg(feature = "cpu")]
impl Drop for AppendDraft<'_> {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        // Also restore a partial layer on error, cancellation or unwind.
        let prior = &mut self.session.state;
        for (layer, draft) in prior.layers.iter_mut().zip(&mut self.state.layers) {
            if let LayerState::Full { keys, values } = draft {
                keys.truncate(prior.position);
                values.truncate(prior.position);
                std::mem::swap(layer, draft);
            }
        }
    }
}

#[cfg(feature = "cpu")]
impl Deref for QwenDenseCpu {
    type Target = LoadedQwenModel;

    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

#[derive(Debug)]
struct CachedLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gdn: GdnProjections,
    ssm_norm: Option<Vec<f32>>,
    a: Option<Vec<f32>>,
    dt: Option<Vec<f32>>,
    conv_kernel: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    ffn_dim: usize,
}

/// GGUF may concatenate either pair along the output axis. Keep the
/// physical matrix identity; split activations, not source tensors.
#[derive(Debug, Default)]
struct GdnProjections {
    qkv_gate: Option<usize>,
    beta_alpha: Option<usize>,
}

impl GdnProjections {
    fn bind(
        weights: &SourceWeights,
        layer: usize,
        hidden: u64,
        heads: usize,
        channels: usize,
        width: usize,
    ) -> Result<Self> {
        use source::binding::QwenMatrixRole::*;
        let pair = |roles: [source::binding::QwenMatrixRole; 3], left: usize, right: usize| {
            let [joined, first, second] = roles.map(source::binding::QwenMatrixRole::gguf_name);
            if weights.contains(&joined) {
                if weights.contains(&first)
                    || weights.contains(&second)
                    || weights.tensor(&joined)?.shape != [hidden, (left + right) as u64]
                {
                    return Err(Error::Malformed(format!(
                        "ambiguous or malformed GDN projection '{joined}'"
                    )));
                }
                Ok(Some(left))
            } else {
                if weights.tensor(&first)?.shape != [hidden, left as u64]
                    || weights.tensor(&second)?.shape != [hidden, right as u64]
                {
                    return Err(Error::Malformed(format!(
                        "layer {layer} GDN projection mismatch"
                    )));
                }
                Ok(None)
            }
        };
        Ok(Self {
            qkv_gate: pair(
                [GdnQkvGate(layer), GdnQkv(layer), GdnGate(layer)],
                channels,
                width,
            )?,
            beta_alpha: pair(
                [GdnBetaAlpha(layer), GdnBeta(layer), GdnAlpha(layer)],
                heads,
                heads,
            )?,
        })
    }
}

/// Split the Qwen query projection by head, not by two flat halves.
/// Shape is [query_heads, 2 * head_dim] with [Q,gate] per head.
#[cfg(feature = "cpu")]
pub fn split_interleaved_query_gate(
    raw: &[f32],
    query_heads: usize,
    head_dim: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let width = head_dim
        .checked_mul(2)
        .ok_or_else(|| Error::Limit("query+gate width overflow".into()))?;
    if query_heads == 0
        || head_dim == 0
        || query_heads.checked_mul(width) != Some(raw.len())
        || raw.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Malformed(
            "original per-head Q/gate projection geometry".into(),
        ));
    }
    if query_heads * head_dim > 1_048_576 {
        return Err(Error::Limit("original Qwen query/gate stage budget".into()));
    }
    let mut query = Vec::with_capacity(query_heads * head_dim);
    let mut gate = Vec::with_capacity(query_heads * head_dim);
    for head in raw.chunks_exact(width) {
        query.extend_from_slice(&head[..head_dim]);
        gate.extend_from_slice(&head[head_dim..]);
    }
    Ok((query, gate))
}

#[cfg(feature = "cpu")]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[cfg(feature = "cpu")]
fn log1p_softplus(x: f32) -> f32 {
    if x > 20. { x } else { x.exp().ln_1p() }
}
#[cfg(feature = "cpu")]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}
/// Original source libm/FP32 schedule; shared as the physical region oracle.
#[cfg(feature = "cpu")]
pub fn source_gdn_coefficients(
    region: GdnCoefficientRegion<'_>,
) -> Result<GdnCoefficientCompleted> {
    gdn_coefficients(region, softplus)
}

#[cfg(feature = "cpu")]
fn gdn_coefficients(
    region: GdnCoefficientRegion<'_>,
    softplus: impl Fn(f32) -> f32,
) -> Result<GdnCoefficientCompleted> {
    region.validate()?;
    let mut result = GdnCoefficientCompleted {
        coefficients: Vec::with_capacity(region.alpha.len()),
        softplus: Vec::with_capacity(region.alpha.len()),
        gate_raw: Vec::with_capacity(region.alpha.len()),
    };
    for h in 0..region.alpha.len() {
        let biased_alpha = region.alpha[h] + region.dt[h];
        let sp = softplus(biased_alpha);
        let gate_raw = sp * region.a[h];
        result.softplus.push(sp);
        result.gate_raw.push(gate_raw);
        result.coefficients.push(GdnCoefficients {
            gain: gate_raw.exp(),
            beta: sigmoid(region.beta[h]),
            scale: region.scale,
        });
    }
    result.validate(region.alpha.len())?;
    Ok(result)
}

fn layer_tensor(i: usize, name: &str) -> String {
    format!("blk.{i}.{name}")
}

impl LoadedQwenModel {
    /// Read and validate one immutable GGUF/config pair. The resulting model
    /// contains NO session-specific state and can be shared across users.
    pub fn open(gguf: &Path, config_json: &Path) -> Result<Arc<Self>> {
        let g = ModelGeometry::from_file(config_json)?;
        Self::validate_direct_geometry(&g)?;
        Self::from_inspected_gguf(artifact::Artifact::open(gguf)?, g)
    }

    /// Prepare the existing family from one immutable original source owner.
    /// Source construction/identity remains the artifact owner's authority;
    /// this performs exactly the same geometry/tensor checks as path opening.
    pub fn from_source(weights: SourceWeights, config_json: &[u8]) -> Result<Arc<Self>> {
        let geometry = ModelGeometry::from_json(config_json)?;
        Self::validate_direct_geometry(&geometry)?;
        Self::from_checked_source(weights, geometry)
    }

    fn validate_gguf_vocab(
        g: &ModelGeometry,
        embedding: &artifact::TensorInfo,
        output: Option<&artifact::TensorInfo>,
    ) -> Result<()> {
        if embedding.shape != [g.hidden_size, g.vocab_size] {
            return Err(Error::Malformed(
                "model embedding differs from official config".into(),
            ));
        }
        if g.direct.as_ref().and_then(|d| d.tied) == Some(false) && output.is_none() {
            return Err(Error::Malformed("missing untied GGUF output head".into()));
        }
        if output.is_some_and(|head| head.shape != embedding.shape) {
            return Err(Error::Malformed("GGUF output projection geometry".into()));
        }
        Ok(())
    }

    /// Shared cold routing eligibility, not an authenticated model or permit.
    /// Actual role/codec and payload checks still run on the original owner.
    pub fn validate_gguf_info(
        info: &artifact::ArtifactInfo,
        geometry: &ModelGeometry,
    ) -> Result<()> {
        Self::validate_direct_geometry(geometry)?;
        SourceWeights::validate_gguf_info(info)?;
        for tensor in info.tensors.iter().filter(|t| t.uses_gguf_scaling()) {
            if tensor.name.ends_with(".input_scale") {
                return Err(Error::Unsupported("GGUF input scaling".into()));
            }
            let weight = tensor
                .name
                .strip_suffix(".scale")
                .map(|stem| format!("{stem}.weight"));
            source::binding::QwenMatrixRole::validate_scaled_gguf_role(
                &geometry.layers,
                weight.as_deref().unwrap_or(&tensor.name),
            )?;
        }
        if info.architecture.as_deref() != Some("qwen35") {
            return Err(Error::Unsupported(
                "Qwen runner needs qwen35 GGUF tensors".into(),
            ));
        }
        let embedding = info
            .tensors
            .iter()
            .find(|tensor| tensor.name == "token_embd.weight")
            .ok_or_else(|| Error::Malformed("Qwen source embedding absent".into()))?;
        let output = info.tensors.iter().find(|t| t.name == "output.weight");
        Self::validate_gguf_vocab(geometry, embedding, output)
    }

    /// Cold host estimate from the inspected unscaled GGUF directory and config.
    /// Excludes the original file bytes and application/tokenizer allocations.
    pub fn gguf_cpu_working_bytes(
        info: &artifact::ArtifactInfo,
        g: &ModelGeometry,
        context: usize,
    ) -> Result<u64> {
        let overflow = || Error::Limit("source-shaped CPU planning overflow".into());
        let product = |factors: &[u64]| {
            factors
                .iter()
                .copied()
                .try_fold(1u64, u64::checked_mul)
                .ok_or_else(overflow)
        };
        let add = |a: u64, b| a.checked_add(b).ok_or_else(overflow);

        // Directory copies and source lookup maps, not a second backing file.
        let mut bytes = product(&[info.tensors.len() as u64, 1024])?;
        for t in &info.tensors {
            let working = match t.shape.as_slice() {
                [n] => product(&[*n, 4])?,
                [x, y] if t.name.ends_with(".ssm_conv1d.weight") => product(&[*x, *y, 4])?,
                // Large projections borrow packed bytes. Allow wide single
                // rows, intermediates and diagnostic copies; bounded batch
                // planes share the caller's fixed temporary allowance.
                [x, y] => product(&[*x.max(y), 64])?,
                _ => 0,
            };
            bytes = add(bytes, working)?;
        }

        let full_layers = g
            .layers
            .iter()
            .filter(|kind| **kind == LayerKind::FullAttention)
            .count() as u64;
        let context = context as u64;
        let kv = product(&[full_layers, g.num_key_value_heads, g.head_dim, context, 32])?;
        // Dots, scores, exponential scratch and probabilities. Budget every
        // full layer so a diagnostic can retain earlier observations.
        let attention = product(&[full_layers, g.num_attention_heads, context, 16])?;
        bytes = add(add(bytes, kv)?, attention)?;
        for (i, kind) in g.layers.iter().enumerate() {
            if *kind == LayerKind::LinearAttention {
                let name = layer_tensor(i, "ssm_norm.weight");
                let norm = info
                    .tensors
                    .iter()
                    .find(|t| t.name == name && t.shape.len() == 1)
                    .ok_or_else(|| {
                        Error::Malformed("GDN routing needs actual source norm width".into())
                    })?;
                let dim = norm.shape[0];
                let heads = g
                    .recurrent_value_heads
                    .ok_or_else(|| Error::Malformed("GDN routing head count".into()))?;
                bytes = add(bytes, product(&[heads, dim, add(dim, 9)?, 16])?)?;
            }
        }
        Ok(bytes)
    }

    /// Consume the same inspected descriptor; the materializer revalidates its
    /// actual tensor directory before the family's complete source checks.
    pub fn from_inspected_gguf(
        artifact: artifact::Artifact,
        geometry: ModelGeometry,
    ) -> Result<Arc<Self>> {
        Self::validate_gguf_info(&artifact.info, &geometry)?;
        Self::from_checked_source(SourceWeights::from_inspected_artifact(artifact)?, geometry)
    }

    fn from_checked_source(weights: SourceWeights, g: ModelGeometry) -> Result<Arc<Self>> {
        for name in weights.gguf_scaled_weights() {
            source::binding::QwenMatrixRole::validate_scaled_gguf_role(&g.layers, name)?;
            let kind = weights.tensor(name)?.kind;
            if !kind.requires_ggml_scale() {
                crate::accelerator::program::ProjectionContract::Source.activation(kind)?;
            }
        }
        if weights.architecture() != "qwen35" {
            return Err(Error::Unsupported(
                "Qwen runner needs qwen35 GGUF tensors".into(),
            ));
        }
        let direct = g
            .direct
            .as_ref()
            .ok_or_else(|| Error::Unsupported("GGUF layout".into()))?;
        let hidden = g.hidden_size as usize;
        Self::validate_gguf_vocab(
            &g,
            weights.tensor("token_embd.weight")?,
            weights.tensor("output.weight").ok(),
        )?;
        let final_norm = weights.vector("output_norm.weight")?;
        if final_norm.len() != hidden {
            return Err(Error::Malformed("output norm width".into()));
        }
        let mut layers = Vec::with_capacity(g.layers.len());
        let mut state_specs = Vec::with_capacity(g.layers.len());
        for (i, kind) in g.layers.iter().enumerate() {
            let a = weights.vector(&layer_tensor(i, "attn_norm.weight"))?;
            let b = weights.vector(&layer_tensor(i, "post_attention_norm.weight"))?;
            if a.len() != hidden || b.len() != hidden {
                return Err(Error::Malformed(format!(
                    "layer {i} residual norms mismatch"
                )));
            }
            let ff_dim = &weights.tensor(&layer_tensor(i, "ffn_gate.weight"))?.shape;
            if ff_dim.len() != 2
                || ff_dim[0] != g.hidden_size
                || direct.intermediate.is_some_and(|width| width != ff_dim[1])
                || weights.tensor(&layer_tensor(i, "ffn_down.weight"))?.shape
                    != [ff_dim[1], g.hidden_size]
                || weights.tensor(&layer_tensor(i, "ffn_up.weight"))?.shape != *ff_dim
            {
                return Err(Error::Malformed(format!(
                    "layer {i} FFN dimension mismatch"
                )));
            }
            let ffn_dim = ff_dim[1] as usize;
            if *kind == LayerKind::LinearAttention {
                let kernel = weights.vector(&layer_tensor(i, "ssm_conv1d.weight"));
                // Conv is rank 2; read F32 matrix bytes by a dedicated accessor.
                let kernel = match kernel {
                    Ok(_) => {
                        return Err(Error::Malformed("unexpected vector-shaped ssm conv".into()));
                    }
                    Err(_) => weights.matrix_f32(&layer_tensor(i, "ssm_conv1d.weight"))?,
                };
                let ssm_norm = weights.vector(&layer_tensor(i, "ssm_norm.weight"))?;
                let a_vec = weights.vector(&layer_tensor(i, "ssm_a"))?;
                let dt = weights.vector(&layer_tensor(i, "ssm_dt.bias"))?;
                let heads = g.recurrent_value_heads.unwrap_or(0) as usize;
                let keys = g.recurrent_key_heads.unwrap_or(0) as usize;
                let head_dim = ssm_norm.len();
                let channels = (2 * keys + heads) * head_dim;
                if !(1..=256).contains(&head_dim)
                    || direct.linear_width.is_some_and(|d| d != head_dim as u64)
                    || a_vec.len() != heads
                    || dt.len() != heads
                    || weights.tensor(&layer_tensor(i, "ssm_conv1d.weight"))?.shape
                        != [4, channels as u64]
                    || weights.tensor(&layer_tensor(i, "ssm_out.weight"))?.shape
                        != [(heads * head_dim) as u64, g.hidden_size]
                {
                    return Err(Error::Malformed(format!(
                        "layer {i} GDN tensor geometry mismatch"
                    )));
                }
                // Preload only small scalar/norm convolution tensors. Large quantized
                // projections stay in the common source-backed CpuWeights.
                layers.push(CachedLayer {
                    attn_norm: a,
                    ffn_norm: b,
                    gdn: GdnProjections::bind(
                        &weights,
                        i,
                        g.hidden_size,
                        heads,
                        channels,
                        heads * head_dim,
                    )?,
                    ssm_norm: Some(ssm_norm),
                    a: Some(a_vec),
                    dt: Some(dt),
                    conv_kernel: Some(kernel),
                    q_norm: None,
                    k_norm: None,
                    ffn_dim,
                });
                state_specs.push(StateSpec::Delta {
                    conv: 3 * channels,
                    state: heads * head_dim * head_dim,
                });
            } else {
                // Charge prompt planes from this geometry only after validating
                // the actual output extents, including the interleaved gate.
                let q = g.num_attention_heads * g.head_dim;
                let kv = g.num_key_value_heads * g.head_dim;
                for (name, shape) in [
                    ("attn_q.weight", [g.hidden_size, 2 * q]),
                    ("attn_k.weight", [g.hidden_size, kv]),
                    ("attn_v.weight", [g.hidden_size, kv]),
                    ("attn_output.weight", [q, g.hidden_size]),
                ] {
                    if weights.tensor(&layer_tensor(i, name))?.shape != shape {
                        return Err(Error::Malformed(format!(
                            "layer {i} {name} geometry mismatch"
                        )));
                    }
                }
                let qn = weights.vector(&layer_tensor(i, "attn_q_norm.weight"))?;
                let kn = weights.vector(&layer_tensor(i, "attn_k_norm.weight"))?;
                if qn.len() != g.head_dim as usize || kn.len() != qn.len() {
                    return Err(Error::Malformed(format!(
                        "layer {i} full-attention norms mismatch"
                    )));
                }
                layers.push(CachedLayer {
                    attn_norm: a,
                    ffn_norm: b,
                    gdn: GdnProjections::default(),
                    ssm_norm: None,
                    a: None,
                    dt: None,
                    conv_kernel: None,
                    q_norm: Some(qn),
                    k_norm: Some(kn),
                    ffn_dim,
                });
                state_specs.push(StateSpec::Full {
                    kv_width: kv as usize,
                });
            }
        }
        let initial_bytes = StateSpec::initial_bytes(&state_specs);
        if initial_bytes > MAX_QWEN_STATE_BYTES as u64 {
            return Err(Error::Limit(
                "GGUF initial state exceeds session budget".into(),
            ));
        }
        Ok(Arc::new(Self {
            weights,
            #[cfg(all(feature = "source-binding", target_os = "linux"))]
            original: None,
            geometry: g,
            layers,
            final_norm,
            state_specs,
            #[cfg(feature = "cpu")]
            initial_layers: std::sync::OnceLock::new(),
            eps: 1e-6,
        }))
    }

    /// External GGUF scales are restricted to direct CPU execution until the
    /// caller's product or provider path qualifies the paired operation.
    pub fn require_unscaled_gguf(&self) -> Result<()> {
        if self.weights.has_gguf_scales() {
            return Err(Error::Unsupported(
                "scaled GGUF requires direct CPU execution".into(),
            ));
        }
        Ok(())
    }

    /// Start an independent session without disk I/O, tensor decoding or
    /// copying immutable weights. Recurrent zero-state Arcs are copy-on-write
    /// and full-attention KV slabs begin empty for every session. Uses GGML
    /// prompt reductions and Log1p GDN; v1 checkpoints require new_reference_session.
    #[cfg(feature = "cpu")]
    pub fn new_session(self: &Arc<Self>) -> Result<QwenDenseCpu> {
        QwenDenseCpu::from_shared(self.clone())
    }

    // Maximum projection width and live F32 layer words per prompt row.
    #[cfg(feature = "cpu")]
    fn prompt_geometry(&self) -> (usize, usize) {
        let query_gate = (self.geometry.num_attention_heads as usize)
            .saturating_mul(self.geometry.head_dim as usize)
            .saturating_mul(2);
        let hidden = self.geometry.hidden_size as usize;
        let heads = self.geometry.recurrent_value_heads.unwrap_or(0) as usize;
        let mut width = query_gate.max(hidden).max(2 * heads);
        let mut channels = 0;
        for layer in &self.layers {
            let conv = layer.conv_kernel.as_ref().map_or(0, |k| k.len() / 4);
            let merged = if layer.gdn.qkv_gate.is_some() {
                layer.ssm_norm.as_ref().map_or(0, |norm| heads * norm.len())
            } else {
                0
            };
            channels = channels.max(conv);
            width = width.max(layer.ffn_dim).max(conv + merged);
        }
        // Narrow GDN heads can retain alpha/beta, packed and unpacked triples,
        // softplus and raw gate alongside residual, norm, QKV, Z and convolution.
        let gdn = 2 * hidden + 5 * channels + 10 * heads;
        (width, (8 * width).max(gdn))
    }

    // Keep a quarter of scratch for packs, row temporaries and readout.
    #[cfg(feature = "cpu")]
    fn prompt_tiles(&self, arithmetic: GgufArithmetic) -> (usize, usize) {
        let (width, row_words) = self.prompt_geometry();
        use zerogravity_cpu::source::{projection_batch_rows, projection_reader_rows};
        let projection = projection_batch_rows(width).max(1);
        if arithmetic != GgufArithmetic::Ggml {
            return (projection, projection);
        }
        let words = QwenDenseCpu::SCRATCH_BYTES * 3 / 4 / size_of::<f32>();
        let span = (words / row_words).clamp(1, 128);
        (
            projection_reader_rows(span),
            projection_reader_rows(projection),
        )
    }

    /// One live CPU root. The host must also admit the append draft and scratch.
    #[cfg(feature = "cpu")]
    pub fn cpu_root_bytes(&self, context: usize) -> Result<usize> {
        if context == 0 || context as u64 > self.geometry.max_position_embeddings {
            return Err(Error::Limit("invalid CPU session context".into()));
        }
        self.state_specs.iter().try_fold(0usize, |bytes, spec| {
            let words = match *spec {
                StateSpec::Delta { conv, state } => conv.checked_add(state),
                StateSpec::Full { kv_width } => {
                    kv_width.checked_mul(context).and_then(|n| n.checked_mul(2))
                }
            };
            words
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .and_then(|n| bytes.checked_add(n))
                .ok_or_else(|| Error::Limit("CPU session state size overflow".into()))
        })
    }

    /// Live root, private append candidate and activation/logit scratch.
    #[cfg(feature = "cpu")]
    pub fn cpu_session_bytes(&self, context: usize) -> Result<u64> {
        (self.cpu_root_bytes(context)? as u64)
            .checked_mul(2)
            .and_then(|n| n.checked_add(QwenDenseCpu::SCRATCH_BYTES as u64))
            .ok_or_else(|| Error::Limit("CPU session envelope overflow".into()))
    }

    /// The executor retains the matching exclusive charge through session drop.
    /// Standalone sessions and portable checkpoints keep their own limit.
    #[cfg(feature = "cpu")]
    pub fn new_admitted_session(
        self: &Arc<Self>,
        context: usize,
        admission: &zerogravity_core::resource_arbiter::TransferAdmission,
        charge: &zerogravity_core::resource_arbiter::GlobalResourceLease,
    ) -> Result<QwenDenseCpu> {
        let available = charge.bytes_in_domain(&admission.arbiter, &admission.resource)?;
        let required = self.cpu_session_bytes(context)?;
        if available < required {
            return Err(Error::resource("host", "CPU session", required, available));
        }
        let mut session = self.new_session()?;
        session.max_state_bytes = self.cpu_root_bytes(context)?;
        Ok(session)
    }

    /// Explicit vector reductions and ReferenceV1 GDN for providers and v1 checkpoints.
    #[cfg(feature = "cpu")]
    pub fn new_reference_session(self: &Arc<Self>) -> Result<QwenDenseCpu> {
        self.new_session_with_softplus(GgufSoftplus::ReferenceV1)
    }

    /// Vector reductions with the chosen GDN arithmetic. Log1p sessions
    /// support local snapshots, not reference-only checkpoint I/O.
    #[cfg(feature = "cpu")]
    pub fn new_session_with_softplus(
        self: &Arc<Self>,
        softplus: GgufSoftplus,
    ) -> Result<QwenDenseCpu> {
        QwenDenseCpu::with_arithmetic(self.clone(), GgufArithmetic::Vector(softplus))
    }

    pub fn source_identity(&self) -> crate::accelerator::SourceIdentity {
        self.weights.source_identity()
    }
    /// Borrow the source-bound embedding descriptor without decoding a row.
    pub fn embedding_source(&self, token: u32) -> Result<crate::accelerator::EmbeddingRegion<'_>> {
        if self.numerical_profile() != source::binding::QwenNumericalProfile::GgufReferenceV1 {
            let tensor = self.matrix_descriptor(source::binding::QwenMatrixRole::Embedding)?;
            let region = crate::accelerator::EmbeddingRegion {
                source_identity: self.source_identity(),
                tensor_name: "model.language_model.embed_tokens.weight",
                kind: tensor.kind,
                packed_weights: self.tensor_bytes(&tensor.name)?,
                token,
                width: tensor.columns,
                vocabulary: tensor.rows,
            };
            region.validate()?;
            return Ok(region);
        }
        self.weights.embedding_region(token, "token_embd.weight")
    }

    /// Immutable source tensor metadata for a prepared region planner. No
    /// GGUF weights, mutable session state or physical resources are copied.
    pub fn tensor_info(&self, name: &str) -> Result<&crate::artifact::TensorInfo> {
        self.weights.tensor(name)
    }

    /// Borrow immutable original packed tensor bytes for a source-bound
    /// prepared program. The borrow cannot outlive this loaded model owner.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        self.weights.tensor_bytes(name)
    }

    #[cfg(all(feature = "cache", target_os = "linux"))]
    pub fn gguf_windows(
        &self,
    ) -> Option<&zerogravity_artifacts::source_weights::VerifiedTensorSource> {
        self.weights.gguf_windows()
    }

    pub fn geometry(&self) -> &ModelGeometry {
        &self.geometry
    }

    #[cfg(any(feature = "cpu", feature = "diagnostic-cpu-checkpoint"))]
    fn validate_numerical_state(&self, position: usize, layers: &[LayerState]) -> Result<()> {
        self.require_execution_profile()?;
        if position > self.geometry.max_position_embeddings as usize
            || layers.len() != self.layers.len()
        {
            return Err(Error::State("decoder state exceeds maximum context".into()));
        }
        let kv = (self.geometry.num_key_value_heads * self.geometry.head_dim) as usize;
        for (i, (layer, kind)) in layers.iter().zip(&self.geometry.layers).enumerate() {
            match (layer, kind) {
                (LayerState::Delta { conv, state }, LayerKind::LinearAttention) => {
                    if self.state_specs[i]
                        != (StateSpec::Delta {
                            conv: conv.len(),
                            state: state.len(),
                        })
                        || !all_finite_f32(conv)
                        || !all_finite_f32(state)
                    {
                        return Err(Error::State(format!("invalid recurrent layer domain {i}")));
                    }
                }
                (LayerState::Full { keys, values }, LayerKind::FullAttention) => {
                    if keys.len() != position
                        || values.len() != position
                        || (position != 0
                            && (keys.width() != Some(kv) || values.width() != Some(kv)))
                    {
                        return Err(Error::State(format!("invalid attention KV domain {i}")));
                    }
                }
                _ => return Err(Error::State(format!("invalid state layer type {i}"))),
            }
        }
        Ok(())
    }

    /// Cheap direct-runner geometry admission, before allocating original
    /// source bytes. This is a subset eligibility check on parsed geometry,
    /// not full config validation. from_source always reparses bounded config
    /// bytes before tensor/source checks; mutable geometry is never trusted.
    pub fn validate_direct_geometry(g: &ModelGeometry) -> Result<()> {
        let keys = g.recurrent_key_heads.unwrap_or_default();
        let heads = g.recurrent_value_heads.unwrap_or_default();
        if g.family != Family::QwenHybrid
            || g.direct.is_none()
            || !(1..=128).contains(&g.layers.len())
            || !(1..=131072).contains(&g.hidden_size)
            || !(64..=8192).contains(&g.head_dim)
            || g.num_key_value_heads == 0
            || g.num_attention_heads == 0
            || !g.num_attention_heads.is_multiple_of(g.num_key_value_heads)
            || g.num_attention_heads > 4096
            || keys == 0
            || !(1..=4096).contains(&heads)
            || !heads.is_multiple_of(keys)
        {
            return Err(Error::Unsupported("unsupported dense GGUF geometry".into()));
        }
        Ok(())
    }

    pub fn source_bytes(&self) -> usize {
        self.weights.source_len()
    }
}

#[cfg(feature = "cpu")]
impl QwenDenseCpu {
    /// Convenience constructor; prefer LoadedQwenModel::open + new_session
    /// when many requests share the same model.
    pub fn open(gguf: &Path, config_json: &Path) -> Result<Self> {
        LoadedQwenModel::open(gguf, config_json)?.new_session()
    }

    /// Binds only the mutable session frontier. No original GGUF or cached
    /// source-layer bytes are copied when this method is called.
    pub fn from_shared(model: Arc<LoadedQwenModel>) -> Result<Self> {
        Self::with_arithmetic(model, GgufArithmetic::Ggml)
    }

    /// Load the vector reference for external providers and v1 checkpoints.
    pub fn open_reference(gguf: &Path, config_json: &Path) -> Result<Self> {
        LoadedQwenModel::open(gguf, config_json)?.new_reference_session()
    }

    fn with_arithmetic(model: Arc<LoadedQwenModel>, arithmetic: GgufArithmetic) -> Result<Self> {
        model.require_execution_profile()?;
        let authority = SessionAuthority::new(model.source_identity())?;
        let binding = authority.binding();
        let layers = model.initial_layers().to_vec();
        Ok(Self {
            model,
            kernel: None,
            arithmetic,
            max_state_bytes: MAX_QWEN_STATE_BYTES,
            state: QwenState {
                layers,
                position: 0,
                binding,
                attempt: None,
                #[cfg(feature = "state-checkpoint")]
                imported: None,
            },
            authority,
        })
    }

    pub fn loaded_model(&self) -> &Arc<LoadedQwenModel> {
        &self.model
    }

    /// Session-specific rounding, distinct from the shared source/plan profile.
    pub fn arithmetic(&self) -> GgufArithmetic {
        self.arithmetic
    }

    /// Keep the current arithmetic. Only compatible regions go to the provider.
    pub fn with_kernel(mut self, kernel: Arc<dyn MatVecKernel>) -> Self {
        self.kernel = Some(kernel);
        self
    }

    /// ReferenceV1 session with an external accelerator for closed tensor regions.
    /// The same Rust StateRoot remains authoritative; unsupported regions
    /// fall back to the source-verified CPU math, while device errors abort
    /// preparation. No GPU availability is implied by this constructor.
    pub fn open_with_kernel(
        gguf: &Path,
        config_json: &Path,
        kernel: Arc<dyn MatVecKernel>,
    ) -> Result<Self> {
        let model = LoadedQwenModel::open(gguf, config_json)?;
        model.require_unscaled_gguf()?;
        Ok(model.new_reference_session()?.with_kernel(kernel))
    }

    fn native_ggml(&self) -> bool {
        self.arithmetic == GgufArithmetic::Ggml && self.kernel.is_none()
    }

    fn gemv_batch(&self) -> GgmlBatch {
        match self.arithmetic {
            GgufArithmetic::Ggml => GgmlBatch::Vector,
            GgufArithmetic::Vector(_) => GgmlBatch::Reference,
        }
    }

    fn project(
        &self,
        name: &str,
        input: &[f32],
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        Self::check_cancelled(cancelled)?;
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if self.weights.gguf_windows().is_some() {
            if self.kernel.is_some() {
                return Err(Error::Unsupported(
                    "windowed GGUF requires direct CPU execution".into(),
                ));
            }
            return zerogravity_cpu::source::SourceBatch::new(&self.weights, &[input])
                .project_suffix_cancellable(self.gemv_batch(), name, 0, cancelled);
        }
        self.gemv_batch()
            .matvec_with_source(&self.weights, name, input, self.kernel.as_deref())
    }

    /// Source-typed optional norm region. Unsupported is the ONLY legal CPU
    /// fallback; a nonfinite/short real GPU readback aborts the pending root.
    fn normalize_region(&self, name: &str, x: &[f32], weights: &[f32]) -> Result<Vec<f32>> {
        if let Some(kernel) = &self.kernel {
            let region = RmsNormRegion {
                source_identity: self.weights.source_identity(),
                tensor_name: name,
                input: x,
                weights,
                eps: self.eps,
            };
            match kernel.try_rms_norm(region)? {
                RegionExecution::Completed(values) => {
                    if values.len() != x.len() || !values.iter().all(|v| v.is_finite()) {
                        return Err(Error::State(format!(
                            "physical normalization output malformed for {name}"
                        )));
                    }
                    return Ok(values);
                }
                RegionExecution::Unsupported => {}
            }
        }
        source_rms_normalize(x, weights, self.eps)
    }

    /// Source-identical per-head RMS normalization. One optional physical
    /// completed region covers all independent rows sharing immutable gamma;
    /// Unsupported alone selects ordinary native Rust CPU row semantics.
    fn normalize_grouped_region(
        &self,
        name: &str,
        input: &[f32],
        weights: &[f32],
        groups: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let width = weights.len();
        if groups == 0 || width == 0 || width.checked_mul(groups) != Some(input.len()) {
            return Err(Error::Malformed(
                "invalid grouped Qwen RMS head geometry".into(),
            ));
        }
        if let Some(kernel) = &self.kernel {
            let region = GroupedRmsNormRegion {
                source_identity: self.weights.source_identity(),
                tensor_name: name,
                input,
                weights,
                group_width: width,
                groups,
                eps,
            };
            match kernel.try_grouped_rms_norm(region)? {
                RegionExecution::Completed(values) => {
                    if values.len() != input.len() || !values.iter().all(|v| v.is_finite()) {
                        return Err(Error::State(format!(
                            "physical grouped RMS normalization incomplete for {name}"
                        )));
                    }
                    return Ok(values);
                }
                RegionExecution::Unsupported => {}
            }
        }
        source_grouped_rms_normalize(input, weights, groups, eps)
    }

    fn embedding_region(&self, token: u32, _cancelled: Option<&AtomicBool>) -> Result<Vec<f32>> {
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if let Some(source) = self.weights.gguf_windows() {
            if self.kernel.is_some() {
                return Err(Error::Unsupported(
                    "windowed GGUF requires direct CPU execution".into(),
                ));
            }
            let table = source.gguf_lookup("token_embd.weight")?;
            let values = source.gather_lookup(
                &table,
                1,
                std::iter::once(token as usize),
                _cancelled.unwrap_or(&AtomicBool::new(false)),
            )?;
            return Ok(values.values().to_vec());
        }
        let r = self.weights.embedding_region(token, "token_embd.weight")?;
        if let Some(kernel) = &self.kernel {
            match kernel.try_embedding(r)? {
                RegionExecution::Completed(values) => {
                    r.validate_completed(&values)?;
                    return Ok(values);
                }
                RegionExecution::Unsupported => {}
            }
        }
        zerogravity_cpu::source::source_reference_embedding(r)
    }

    fn binary_region(&self, r: BinaryRegion<'_>) -> Result<Vec<f32>> {
        if let Some(kernel) = &self.kernel {
            r.validate()?;
            match kernel.try_binary(r)? {
                RegionExecution::Completed(values) => {
                    r.validate_completed(&values)?;
                    return Ok(values);
                }
                RegionExecution::Unsupported => {}
            }
        }
        source_binary(r)
    }

    fn attention_value_region(
        &self,
        r: AttentionValueRegion<'_>,
        values: &KvSlabs,
        batch: GgmlBatch,
    ) -> Result<Vec<f32>> {
        if batch.is_vector()
            && let Some(kernel) = &self.kernel
        {
            r.validate()?;
            if let RegionExecution::Completed(values) = kernel.try_attention_value(r)? {
                r.validate_completed(&values)?;
                return Ok(values);
            }
        }
        batch.attention_value_retained(r, values)
    }

    fn attention_softmax_region(
        &self,
        r: AttentionSoftmaxRegion<'_>,
    ) -> Result<AttentionSoftmaxCompleted> {
        if let Some(kernel) = &self.kernel {
            r.validate()?;
            if let AttentionSoftmaxExecution::Completed(ready) = kernel.try_attention_softmax(r)? {
                ready.validate(r)?;
                return Ok(ready);
            }
        }
        source_attention_softmax(r)
    }

    fn attention_qk_region(
        &self,
        region: AttentionQkRegion<'_>,
        keys: &KvSlabs,
    ) -> Result<AttentionQkCompleted> {
        if let Some(kernel) = &self.kernel {
            region.validate()?;
            if let AttentionQkExecution::Completed(ready) = kernel.try_attention_qk(region)? {
                ready.validate(region)?;
                return Ok(ready);
            }
        }
        source_attention_qk_retained(region, keys)
    }

    fn rope_kv_region(&self, region: RopeKvRegion<'_>) -> Result<RopeKvCompleted> {
        if let Some(kernel) = &self.kernel {
            region.validate()?;
            if let RopeKvExecution::Completed(values) = kernel.try_rope_kv(region)? {
                values.validate(region)?;
                return Ok(values);
            }
        }
        source_rope_kv(region)
    }

    fn gdn_coefficient_region(
        &self,
        region: GdnCoefficientRegion<'_>,
    ) -> Result<GdnCoefficientCompleted> {
        // External coefficient providers have the reference-v1 contract.
        if self.arithmetic != GgufArithmetic::Vector(GgufSoftplus::ReferenceV1) {
            return gdn_coefficients(region, log1p_softplus);
        }
        region.validate()?;
        let ready = match &self.kernel {
            Some(kernel) => kernel.try_gdn_coefficients(region)?,
            None => GdnCoefficientExecution::Unsupported,
        };
        match ready {
            GdnCoefficientExecution::Completed(values) => {
                values.validate(region.alpha.len())?;
                if values
                    .coefficients
                    .iter()
                    .any(|c| c.scale.to_bits() != region.scale.to_bits())
                {
                    return Err(Error::State(
                        "GDN completion changed immutable head scale".into(),
                    ));
                }
                Ok(values)
            }
            GdnCoefficientExecution::Unsupported => source_gdn_coefficients(region),
        }
    }

    fn silu_region(
        &self,
        name: &str,
        input: &[f32],
        multiplier: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let region = SiluRegion {
            source_identity: self.weights.source_identity(),
            operation: name,
            input,
            multiplier,
        };
        if let Some(kernel) = &self.kernel {
            region.validate()?;
            match kernel.try_silu(region)? {
                RegionExecution::Completed(values) => {
                    if values.len() != input.len() || !values.iter().all(|v| v.is_finite()) {
                        return Err(Error::State(format!(
                            "physical SiLU output malformed for {name}"
                        )));
                    }
                    return Ok(values);
                }
                RegionExecution::Unsupported => {}
            }
        }
        source_silu(region)
    }

    fn gdn_conv_region(
        &self,
        name: &str,
        activation: &[f32],
        weights: &[f32],
        history: &mut [f32],
        raw: &mut [f32],
    ) -> Result<()> {
        if let Some(kernel) = &self.kernel {
            let region = GdnConvRegion {
                source_identity: self.weights.source_identity(),
                tensor_name: name,
                activation,
                weights,
                history,
            };
            match kernel.try_gdn_conv(region)? {
                GdnConvExecution::Completed(ready) => {
                    if ready.raw.len() != activation.len()
                        || ready.history.len() != history.len()
                        || !ready
                            .raw
                            .iter()
                            .chain(ready.history.iter())
                            .all(|v| v.is_finite())
                    {
                        return Err(Error::State(format!(
                            "physical GDN convolution returned incomplete/nonfinite source state for {name}"
                        )));
                    }
                    // Only after real physical completion may the PRIVATE
                    // candidate QwenState receive the proposed new history.
                    raw.copy_from_slice(&ready.raw);
                    history.copy_from_slice(&ready.history);
                    return Ok(());
                }
                GdnConvExecution::Unsupported => {}
            }
        }
        gdn_conv_step(activation, weights, history, raw)
    }

    fn gdn_recurrent_region(
        &self,
        region: GdnRecurrentRegion<'_>,
    ) -> Result<GdnRecurrentExecution> {
        let Some(kernel) = &self.kernel else {
            // Local heads validate the whole bank before mutation.
            return Ok(GdnRecurrentExecution::Unsupported);
        };
        region.validate()?;
        let result = kernel.try_gdn_recurrent(region)?;
        if let GdnRecurrentExecution::Completed(ref ready) = result
            && (ready.output.len() != region.q.len()
                || ready.state.len() != region.state.len()
                || !all_finite_f32(&ready.output)
                || !all_finite_f32(&ready.state))
        {
            return Err(Error::State(format!(
                "incomplete/nonfinite GDN recurrent proposal for {}",
                region.operation
            )));
        }
        Ok(result)
    }

    pub fn position(&self) -> usize {
        self.state.position
    }
    pub fn root_id(&self) -> u64 {
        self.authority.binding().root()
    }
    pub fn snapshot(&self) -> QwenState {
        self.state.clone()
    }
    pub fn state_fingerprint(&self) -> u64 {
        self.state.fingerprint()
    }
    pub fn state_bytes(&self) -> usize {
        self.state.approximate_bytes()
    }

    /// Restoring an earlier published snapshot invalidates all prepared drafts
    /// from the abandoned timeline. A foreign-session snapshot is rejected.
    pub fn restore(&mut self, snapshot: &QwenState) -> Result<()> {
        self.validate_state(snapshot)?;
        // The original direct API also accepts a fully validated same-session
        // prepared state. Preserve that as an explicit timeline replacement,
        // rather than treating its unpublished position as a committed binding.
        let attempt = if snapshot.attempt.is_some() {
            self.authority.begin_validated_replacement(
                u64::try_from(snapshot.position)
                    .map_err(|_| Error::Limit("snapshot position overflow".into()))?,
            )?
        } else {
            self.authority.begin_restore(snapshot.binding)?
        };
        self.publish_state(snapshot.clone(), attempt)
    }

    pub fn reset(&mut self) -> Result<()> {
        let attempt = self.authority.begin_reset()?;
        let mut candidate = self.state.clone();
        for layer in &mut candidate.layers {
            match layer {
                LayerState::Delta { conv, state } => {
                    // Fresh domains preserve all immutable prior snapshots.
                    *conv = Arc::new(vec![0.0; conv.len()]);
                    *state = Arc::new(vec![0.0; state.len()]);
                }
                LayerState::Full { keys, values } => {
                    keys.clear();
                    values.clear();
                }
            }
        }
        candidate.position = 0;
        // All domains are newly owned after reset; only old readers retain
        // the original imported-state charge.
        #[cfg(feature = "state-checkpoint")]
        {
            candidate.imported = None;
        }
        candidate.attempt = Some(attempt.clone());
        self.publish_state(candidate, attempt)
    }

    fn publish_state(&mut self, mut state: QwenState, attempt: RootAttempt) -> Result<()> {
        self.publish_state_cancellable(&mut state, attempt, None)
    }

    /// Complete validation and the cancellation fence precede the root swap.
    fn publish_state_cancellable(
        &mut self,
        state: &mut QwenState,
        attempt: RootAttempt,
        cancelled: Option<&AtomicBool>,
    ) -> Result<()> {
        let current = self.authority.binding();
        if state.binding.source() != current.source()
            || state.binding.session() != current.session()
        {
            return Err(Error::State("foreign state publication payload".into()));
        }
        // Replacement payloads may originate in a historical snapshot. Bind
        // validation to the current attempt without changing numerical values.
        state.binding = attempt.base();
        state.attempt = Some(attempt.clone());
        self.validate_state(state)?;
        Self::check_cancelled(cancelled)?;
        let transition = self.authority.prepare_publish(attempt)?;
        state.attempt = None;
        std::mem::swap(&mut self.state, state);
        self.state.binding = transition.commit();
        Ok(())
    }

    /// Shape/domain coverage and nonfinite-state guard at the CPU publication
    /// boundary. GPU event readiness will be a separate mandatory condition.
    fn validate_state(&self, draft: &QwenState) -> Result<()> {
        let binding = self.authority.binding();
        let expected_frontier = draft
            .attempt
            .as_ref()
            .map_or(draft.binding.frontier(), |attempt| attempt.frontier());
        if draft.binding.source() != binding.source()
            || draft.binding.session() != binding.session()
            || draft
                .attempt
                .as_ref()
                .is_some_and(|attempt| attempt.base() != draft.binding)
            || u64::try_from(draft.position).ok() != Some(expected_frontier)
            || draft.layers.len() != self.layers.len()
        {
            return Err(Error::State(
                "foreign session state or incomplete domains".into(),
            ));
        }
        self.model
            .validate_numerical_state(draft.position, &draft.layers)
    }

    /// A candidate has no visible effect until commit succeeds.
    pub fn next_logits(&self, token: u32) -> Result<(Vec<f32>, QwenState)> {
        self.check_admission(1)?;
        let attempt = self.authority.begin_advance(1)?;
        let mut draft = self.state.clone();
        draft.attempt = Some(attempt);
        let logits = self.run_token(token, &mut draft, None)?;
        self.validate_state(&draft)?;
        Ok((logits, draft))
    }

    // Validate the draft at its first boundary: escape or publication.
    fn run_token(
        &self,
        token: u32,
        draft: &mut QwenState,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        // Keep the dependent CPU projections on the pool for the whole
        // token. Provider callbacks and reference sessions stay on the caller.
        let mut run = || self.forward_token(token, draft, true, None, cancelled);
        let logits = if self.native_ggml() {
            zerogravity_cpu::runtime::in_worker(run)
        } else {
            run()
        }?;
        if !all_finite_f32(&logits) {
            return Err(Error::Malformed("decoder produced nonfinite logits".into()));
        }
        Ok(logits)
    }

    fn check_cancelled(cancelled: Option<&AtomicBool>) -> Result<()> {
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return Err(Error::State("Qwen CPU forward cancelled".into()));
        }
        Ok(())
    }

    /// CPU logical admission, before any candidate memory is
    /// allocated. This does not replace the physical ResourceArbiter.
    fn check_admission(&self, tokens: usize) -> Result<()> {
        if self.kernel.is_some() {
            self.model.require_unscaled_gguf()?;
        }
        if tokens == 0 {
            return Err(Error::Malformed(
                "prefill must contain at least one token".into(),
            ));
        }
        let count = self
            .state
            .position
            .checked_add(tokens)
            .ok_or_else(|| Error::Limit("decoder position overflow".into()))?;
        if count > self.geometry.max_position_embeddings as usize {
            return Err(Error::Limit("model context capacity exhausted".into()));
        }
        let kv_width = (self.geometry.num_key_value_heads * self.geometry.head_dim) as usize;
        let full_layers = self
            .geometry
            .layers
            .iter()
            .filter(|x| **x == LayerKind::FullAttention)
            .count();
        let growth = tokens
            .checked_mul(kv_width)
            .and_then(|n| n.checked_mul(full_layers))
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| Error::Limit("KV byte estimate overflow".into()))?;
        let expected = self
            .state
            .approximate_bytes()
            .checked_add(growth)
            .ok_or_else(|| Error::Limit("session state byte estimate overflow".into()))?;
        if expected > self.max_state_bytes {
            return Err(Error::Limit(
                "CPU session state exceeds its admitted budget".into(),
            ));
        }
        Ok(())
    }

    /// Publish an arbitrary positive, bounded prefill chunk *atomically*:
    /// one immutable logical state root is installed only if every token and
    /// layer succeeds. Prefill doesn't calculate/output logits except for
    /// the final position. This preserves trained model math while avoiding
    /// unnecessary 248K-vocabulary projections at intermediate positions.
    /// Each call describes a logical batch. When splitting one prompt for
    /// scheduling, use [Self::prefill_prompt_chunk] to preserve its arithmetic.
    pub fn prefill_transaction(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        Ok(self
            .prefill_transaction_inner(tokens, 0..tokens.len(), false, true, None)?
            .0)
    }

    /// Source-equivalent transactional prefill for intermediate chunks.
    /// Deliberately does not compute final logits: no token from this chunk
    /// is externally selected, and the next chunk continues from the same
    /// immutable published StateRoot without a needless vocabulary GEMV.
    /// This is a normal runtime primitive, not a diagnostic-only shortcut:
    /// state publication, source tensor math and rollback checks are identical.
    pub fn prefill_chunk_without_logits(&mut self, tokens: &[u32]) -> Result<()> {
        self.prefill_transaction_inner(tokens, 0..tokens.len(), false, false, None)
            .map(|_| ())
    }

    /// Same atomic prefill transaction, but exposes complete non-rounded f32
    /// activations at the LAST input token's layer boundaries for an optional
    /// independently captured mathematical reference. No other position is
    /// copied, and the prior visible StateRoot is unchanged on computation
    /// failure (as in the non-tracing prefill route).
    pub fn prefill_transaction_with_layer_trace(
        &mut self,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<LayerObservation>)> {
        self.prefill_prompt_tail_with_layer_trace(tokens, 0)
    }

    /// Trace the final scheduler slice with the original prompt's reduction.
    pub fn prefill_prompt_tail_with_layer_trace(
        &mut self,
        tokens: &[u32],
        offset: usize,
    ) -> Result<(Vec<f32>, Vec<LayerObservation>)> {
        let total = offset
            .checked_add(tokens.len())
            .ok_or_else(|| Error::Limit("prompt length overflow".into()))?;
        self.prefill_transaction_inner(tokens, offset..total, true, true, None)
    }

    /// Publish a scheduler slice of one logical prompt. Offset is relative
    /// to that prompt, not the session. Only the final slice returns logits.
    pub fn prefill_prompt_chunk(
        &mut self,
        tokens: &[u32],
        offset: usize,
        total: usize,
    ) -> Result<Vec<f32>> {
        self.prefill_prompt_chunk_cancellable(tokens, offset, total, None)
    }

    /// Poll a one-way request flag between CPU tiles and before publication.
    /// Cancellation discards the entire current slice, not earlier commits.
    pub fn prefill_prompt_chunk_cancellable(
        &mut self,
        tokens: &[u32],
        offset: usize,
        total: usize,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        let remaining = offset..total;
        let last = tokens.len() == remaining.len();
        Ok(self
            .prefill_transaction_inner(tokens, remaining, false, last, cancelled)?
            .0)
    }

    /// Per-session activation, program and logit allowance in the CPU host budget.
    pub const SCRATCH_BYTES: usize = 32 << 20;

    fn prefill_transaction_inner(
        &mut self,
        tokens: &[u32],
        remaining: std::ops::Range<usize>,
        last_token_trace: bool,
        compute_logits: bool,
        cancelled: Option<&AtomicBool>,
    ) -> Result<(Vec<f32>, Vec<LayerObservation>)> {
        Self::check_cancelled(cancelled)?;
        if tokens.is_empty() || remaining.start > self.position() || tokens.len() > remaining.len()
        {
            return Err(Error::Malformed("invalid prefill prompt extent".into()));
        }
        self.check_admission(remaining.len())?;
        let attempt = self.authority.begin_advance(
            u64::try_from(tokens.len())
                .map_err(|_| Error::Limit("prefill length overflow".into()))?,
        )?;
        // Fail quickly for invalid token IDs before allocating/copying recurrent
        // and KV state. The embedding still performs authoritative lookup.
        if tokens
            .iter()
            .any(|&id| u64::from(id) >= self.geometry.vocab_size)
        {
            return Err(Error::Malformed(
                "prefill contains out-of-vocabulary token ID".into(),
            ));
        }
        let mut draft = AppendDraft::new(self, attempt);
        let session = &*draft.session;
        let prepared = &mut draft.state;
        let mut logits = Vec::new();
        let mut observations = Vec::new();
        // Preserve the exact order of provider calls and trace observations.
        let (span, projection_rows, _prompt_lease) =
            session.prefill_tiles(tokens.len(), last_token_trace)?;
        let crop_last = session.native_ggml() && !last_token_trace;
        let mut done = 0;
        while done < tokens.len() {
            Self::check_cancelled(cancelled)?;
            let (batch, available) = session
                .arithmetic
                .batch(remaining.start + done, remaining.end)?;
            let count = span.min(available).min(tokens.len() - done);
            let tile = &tokens[done..done + count];
            done += count;
            let last = done == tokens.len();
            let readout = last && compute_logits;
            let trace = (last && last_token_trace).then_some(&mut observations);
            if batch.is_vector()
                && let &[token] = tile
            {
                logits = session.forward_token(token, prepared, readout, trace, cancelled)?;
            } else {
                let rows = host_math::Prompt {
                    position: prepared.position,
                    tokens: tile,
                    projection_rows,
                    cancelled,
                };
                let mut math = host_math::HostMath::new(session, prepared, trace);
                math.batch = batch;
                math.cancelled = cancelled;
                let run = || {
                    forward::forward_rows(
                        session.model.as_ref(),
                        &mut math,
                        rows,
                        readout,
                        crop_last,
                    )
                };
                let result = if crop_last && count >= 8 {
                    zerogravity_cpu::runtime::in_worker(run)
                } else {
                    run()
                };
                if let Some(output) = result? {
                    logits = output.into_vec()?;
                }
            }
        }
        if compute_logits && (logits.is_empty() || !logits.iter().all(|x| x.is_finite())) {
            return Err(Error::Malformed(
                "prefill did not produce valid final logits".into(),
            ));
        }
        draft.publish(cancelled)?;
        Ok((logits, observations))
    }

    /// Diagnostic-only private candidate. Does not publish model state.
    /// Each observation records the complete layer vector, not a fingerprint,
    /// allowing an independently captured oracle to compare precise stages.
    /// Bounds: one token, supported Qwen dense text shape, at most ~2 MiB
    /// trace data per small model. Never enable inside regular generation.
    pub fn next_logits_with_layer_trace(
        &self,
        token: u32,
    ) -> Result<(Vec<f32>, QwenState, Vec<LayerObservation>)> {
        self.check_admission(1)?;
        let attempt = self.authority.begin_advance(1)?;
        let mut draft = self.state.clone();
        draft.attempt = Some(attempt);
        let mut records = Vec::with_capacity(self.layers.len() * 7);
        let logits = self.forward_token(token, &mut draft, true, Some(&mut records), None)?;
        self.validate_state(&draft)?;
        if !logits.iter().all(|v| v.is_finite()) {
            return Err(Error::Malformed("nonfinite traced model logits".into()));
        }
        Ok((logits, draft, records))
    }

    pub fn commit(&mut self, mut state: QwenState) -> Result<()> {
        let attempt = state.take_attempt()?;
        if state.binding != self.authority.binding()
            || attempt.base() != state.binding
            || self.state.position.checked_add(1) != Some(state.position)
        {
            return Err(Error::State(
                "stale/foreign CPU decoder root proposal".into(),
            ));
        }
        self.publish_state(state, attempt)
    }

    pub fn forward(&mut self, token: u32) -> Result<Vec<f32>> {
        self.forward_cancellable(token, None)
    }

    /// Poll between layer operations and fence publication of the new root.
    pub fn forward_cancellable(
        &mut self,
        token: u32,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        Self::check_cancelled(cancelled)?;
        self.check_admission(1)?;
        let attempt = self.authority.begin_advance(1)?;
        let mut draft = AppendDraft::new(self, attempt);
        let logits = draft
            .session
            .run_token(token, &mut draft.state, cancelled)?;
        draft.publish(cancelled)?;
        Ok(logits)
    }

    fn forward_token(
        &self,
        token: u32,
        state: &mut QwenState,
        need_logits: bool,
        trace: Option<&mut Vec<LayerObservation>>,
        cancelled: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        let position = state.position;
        let valid_tokens = position
            .checked_add(1)
            .ok_or_else(|| Error::Limit("decoder position overflow".into()))?;
        let inputs = crate::accelerator::program::ForwardInputs {
            token: token as usize,
            position,
            valid_tokens,
        };
        let mut math = host_math::HostMath::new(self, state, trace);
        math.cancelled = cancelled;
        match forward::forward_rows(
            self.model.as_ref(),
            &mut math,
            host_math::Token(inputs),
            need_logits,
            false,
        )? {
            Some(value) => value.into_vec(),
            None => Ok(Vec::new()),
        }
    }
}

#[cfg(feature = "cpu")]
pub fn source_binary(r: BinaryRegion<'_>) -> Result<Vec<f32>> {
    r.validate()?;
    let values: Vec<f32> = r
        .left
        .iter()
        .zip(r.right)
        .map(|(&a, &b)| match r.kind {
            BinaryOperation::Add => a + b,
            BinaryOperation::SigmoidGate => a * sigmoid(b),
        })
        .collect();
    r.validate_completed(&values)?;
    Ok(values)
}

/// Source-equivalent GGML Haswell softmax of a causal attention score row.
/// CPU KV cache/mask has a padded key dimension. Invalid masked positions
/// contribute 0, but the *eight-wide* FP32 exponential lane reduction and
/// FP64 accumulation of each eight-lane sum are observable numerically.
/// This specialization avoids allocating the padding itself.
#[cfg(test)]
#[cfg(feature = "cpu")]
fn softmax_source_padded(scores: &[f32]) -> Result<Vec<f32>> {
    if scores.is_empty() || !scores.iter().all(|x| x.is_finite()) {
        return Err(Error::Malformed(
            "invalid full attention softmax scores".into(),
        ));
    }
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut result = Vec::with_capacity(scores.len());
    let mut sum = 0f64;
    for block in scores.chunks(8) {
        let mut exponentials = [0.0f32; 8];
        for (i, &value) in block.iter().enumerate() {
            exponentials[i] = zerogravity_cpu::ops::ggml_source_exp(value - max);
        }
        let reduced = [
            exponentials[0] + exponentials[4],
            exponentials[1] + exponentials[5],
            exponentials[2] + exponentials[6],
            exponentials[3] + exponentials[7],
        ];
        let partial = (reduced[0] + reduced[2]) + (reduced[1] + reduced[3]);
        sum += f64::from(partial);
        result.extend_from_slice(&exponentials[..block.len()]);
    }
    if sum == 0.0 || !sum.is_finite() {
        return Err(Error::Malformed(
            "attention softmax normalization invalid".into(),
        ));
    }
    let inv = (1.0f64 / sum) as f32;
    for value in &mut result {
        *value *= inv;
    }
    Ok(result)
}

/// Qwen Gated DeltaNet Q/K L2 normalization uses two GGML source ops:
/// RMSNorm(x, eps / width), then Scale(1 / sqrt(width)). Their independently
/// rounded f32 results differ from the single-operation algebraic shortcut
/// x / sqrt(sum(x^2) + eps), especially as recurrent state accumulates.
/// Retain the source's f32 squared operands and f64 reduction accumulator.
#[cfg(test)]
#[cfg(feature = "cpu")]
fn l2_norm(x: &mut [f32], eps: f32) {
    let n = x.len() as f32;
    let sum = x.iter().map(|v| f64::from(v * v)).sum::<f64>();
    let mean = (sum / x.len() as f64) as f32;
    let inv = 1.0 / (mean + eps / n).sqrt();
    let scale = 1.0 / n.sqrt();
    for v in x.iter_mut() {
        *v = (*v * inv) * scale;
    }
}

/// Source-specialized CPU RoPE for the Qwen3.5 GGML IMROPE kernel.
/// Its frequency uses an iteratively multiplied f32 scale and its sin/cos
/// cache is f32. Higher-precision closed-form phase (rope_text) below is
/// retained as a mathematical diagnostic oracle, not the source-execution
/// representation. The two are mathematically equivalent but not bitwise
/// equivalent; tiny RoPE differences can cross a later Q8 rounding boundary.
#[cfg(test)]
#[cfg(feature = "cpu")]
fn rope_text_source_f32(v: &mut [f32], pos: usize, rotate: usize, theta: f32) -> Result<()> {
    if rotate > v.len() || !rotate.is_multiple_of(2) || pos > i32::MAX as usize {
        return Err(Error::Malformed(
            "source RoPE position or width invalid".into(),
        ));
    }
    let half = rotate / 2;
    let theta_scale = theta.powf(-2.0 / rotate as f32);
    let mut angle = pos as f32;
    for i in 0..half {
        let (sin, cos) = angle.sin_cos();
        let a = v[i];
        let b = v[i + half];
        // GGML source Haswell contracts these two multiply-add expressions;
        // without the FMA rounding point the RoPE output differs by 1 ulp,
        // which can later change Q8 quantization decisions.
        v[i] = a.mul_add(cos, -(b * sin));
        v[i + half] = a.mul_add(sin, b * cos);
        angle *= theta_scale;
    }
    Ok(())
}

/// Source f32 iterative phases and FMA schedule, returning only a new KV slab.
#[cfg(feature = "cpu")]
pub fn source_rope_kv(region: RopeKvRegion<'_>) -> Result<RopeKvCompleted> {
    region.validate()?;
    let mut ready = RopeKvCompleted {
        query: region.query.to_vec(),
        key: region.key.to_vec(),
        value: region.value.to_vec(),
    };
    source_rope_heads(
        &mut ready.query,
        &mut ready.key,
        region.head_width,
        region.position,
        region.rotate,
        region.theta_scale,
    );
    ready.validate(region)?;
    Ok(ready)
}

#[cfg(feature = "cpu")]
fn source_rope_head(head: &mut [f32], position: usize, rotate: usize, theta_scale: f32) {
    source_rope_heads(&mut [], head, head.len(), position, rotate, theta_scale);
}

// Like GGML's per-position RoPE cache, but consume each phase immediately.
#[cfg(feature = "cpu")]
fn source_rope_heads(
    query: &mut [f32],
    key: &mut [f32],
    width: usize,
    position: usize,
    rotate: usize,
    theta_scale: f32,
) {
    let half = rotate / 2;
    let mut angle = position as f32;
    for i in 0..half {
        let (sin, cos) = angle.sin_cos();
        for head in query
            .chunks_exact_mut(width)
            .chain(key.chunks_exact_mut(width))
        {
            let a = head[i];
            let b = head[i + half];
            head[i] = a.mul_add(cos, -(b * sin));
            head[i + half] = a.mul_add(sin, b * cos);
        }
        angle *= theta_scale;
    }
}

/// Plain-text multimodal-RoPE's three axes carry identical token positions.
/// The text-only image/video-free mode rotates only the declared partial head.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "independent high precision RoPE oracle used in tests"
    )
)]
#[cfg(feature = "cpu")]
fn rope_text(v: &mut [f32], pos: usize, rotate: usize, theta: f32) -> Result<()> {
    if rotate > v.len() || !rotate.is_multiple_of(2) {
        return Err(Error::Malformed("partial RoPE width exceeds head".into()));
    }
    // Qwen3.5 text uses GGML IMROPE: rotary pairs are half-rotary-dim
    // apart, NOT consecutive lanes (the latter changes trained position math).
    // Text modality supplies the same position for temporal/height/width axes.
    let half = rotate / 2;
    for i in 0..half {
        // Use f64 for phase calculation to preserve angular precision near
        // large absolute positions. Arithmetic is rounded once to the f32
        // model-state width; no model parameter or RoPE frequency is changed.
        let angle = (pos as f64) / f64::from(theta).powf(2.0 * i as f64 / rotate as f64);
        let (sin, cos) = angle.sin_cos();
        let a = f64::from(v[i]);
        let b = f64::from(v[i + half]);
        v[i] = (a * cos - b * sin) as f32;
        v[i + half] = (a * sin + b * cos) as f32;
    }
    Ok(())
}

#[cfg(all(test, feature = "cpu"))]
mod tests {
    #[test]
    fn diagnostic_state_domains_preserve_native_layout_and_zero_signs() {
        use super::*;
        use crate::accelerator::program::{ConvDomain, KvDomain, RecurrentDomain, StateSlot};
        let authority = SessionAuthority::new(
            crate::accelerator::SourceIdentity::for_new_allocation().unwrap(),
        )
        .unwrap();
        let state = QwenState {
            layers: vec![
                LayerState::Delta {
                    conv: Arc::new(vec![-0.0, 1.0]),
                    state: Arc::new(vec![2.0, -3.0]),
                },
                LayerState::Full {
                    keys: KvSlabs::try_from_rows(vec![
                        Arc::from([4.0, 5.0]),
                        Arc::from([6.0, 7.0]),
                    ])
                    .unwrap(),
                    values: KvSlabs::try_from_rows(vec![
                        Arc::from([8.0, 9.0]),
                        Arc::from([10.0, -0.0]),
                    ])
                    .unwrap(),
                },
            ],
            position: 2,
            binding: authority.binding(),
            attempt: None,
            #[cfg(feature = "state-checkpoint")]
            imported: None,
        };
        let before = state.fingerprint();
        assert_eq!(state.approximate_bytes(), 48);
        let domains = state.domain_values();
        assert_eq!(domains.len(), 3);
        assert_eq!(domains[0].0, StateSlot::Conv(ConvDomain(0)));
        assert_eq!(domains[0].1[0].to_bits(), (-0.0f32).to_bits());
        assert_eq!(
            domains[1],
            (StateSlot::Recurrent(RecurrentDomain(0)), vec![2.0, -3.0])
        );
        assert_eq!(domains[2].0, StateSlot::Kv(KvDomain(1)));
        assert_eq!(domains[2].1, vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, -0.0]);
        assert_eq!(domains[2].1[7].to_bits(), (-0.0f32).to_bits());
        assert_eq!(state.fingerprint(), before);
    }

    #[test]
    #[ignore = "requires both original local Qwen models; common root authority integration"]
    fn common_root_authority_preserves_snapshot_draft_and_rewind_semantics() {
        use super::*;
        for name in ["qwen35-0.8b", "qwen35-2b"] {
            let dir =
                Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/models")).join(name);
            let model =
                LoadedQwenModel::open(&dir.join("model.gguf"), &dir.join("config.json")).unwrap();
            let mut session = model.new_session().unwrap();
            let initial = session.snapshot();
            session.prefill_chunk_without_logits(&[11, 353]).unwrap();
            let future = session.snapshot();
            let (_, draft) = session.next_logits(17).unwrap();
            let draft_hash = draft.fingerprint();
            let stable = session.authority.binding();

            // Drop an incomplete K/V append, then cancel a complete advance
            // at the publication fence. Neither may disturb the live prefix.
            {
                let attempt = session.authority.begin_advance(1).unwrap();
                let mut pending = AppendDraft::new(&mut session, attempt);
                let keys = pending
                    .state
                    .layers
                    .iter_mut()
                    .find_map(|layer| match layer {
                        LayerState::Full { keys, .. } => Some(keys),
                        _ => None,
                    })
                    .unwrap();
                keys.append(&vec![1.; keys.width().unwrap()]).unwrap();
            }
            assert_eq!(session.state_fingerprint(), future.fingerprint());
            let attempt = session.authority.begin_advance(1).unwrap();
            let mut pending = AppendDraft::new(&mut session, attempt);
            pending
                .session
                .run_token(17, &mut pending.state, None)
                .unwrap();
            assert_eq!(pending.state.fingerprint(), draft_hash);
            assert!(matches!(pending.publish(Some(&AtomicBool::new(true))),
                Err(Error::State(msg)) if msg == "Qwen CPU forward cancelled"));
            assert_eq!(session.authority.binding(), stable);
            assert_eq!(session.state_fingerprint(), future.fingerprint());
            assert_eq!(session.state_bytes(), future.approximate_bytes());

            // Report the first invalid layer in model order and publish neither.
            let mut bad = draft.clone();
            for i in [0, 22] {
                let LayerState::Delta { state, .. } = &mut bad.layers[i] else {
                    panic!("expected a recurrent layer");
                };
                *Arc::make_mut(state).last_mut().unwrap() = f32::NAN;
            }
            assert!(matches!(
                session.commit(bad),
                Err(Error::State(msg)) if msg == "invalid recurrent layer domain 0"
            ));
            assert_eq!(session.authority.binding(), stable);
            assert_eq!(session.state_fingerprint(), future.fingerprint());
            assert!(session.prefill_transaction(&[42, u32::MAX]).is_err());
            assert_eq!(session.authority.binding(), stable);
            assert_eq!(session.state_fingerprint(), future.fingerprint());
            session.restore(&initial).unwrap();
            assert_eq!(session.root_id(), 2);
            assert_eq!(session.authority.binding().session_epoch(), 1);
            session.restore(&future).unwrap();
            assert_eq!(session.position(), 2);
            assert_eq!(session.root_id(), 3);
            assert_eq!(session.authority.binding().session_epoch(), 2);
            assert!(session.commit(draft.clone()).is_err());
            // Existing direct CPU restore accepts a valid prepared state even
            // after its old proposal became stale. It starts a new timeline.
            session.restore(&draft).unwrap();
            assert_eq!(session.state_fingerprint(), draft_hash);
            assert_eq!(session.position(), 3);
            assert_eq!(session.root_id(), 4);
            assert_eq!(session.authority.binding().session_epoch(), 3);
            assert_eq!(session.snapshot().domain_values().len(), 42);
            assert!(session.state.attempt.is_none());
            assert_eq!(session.state.binding, session.authority.binding());
            let sibling = model.new_session().unwrap();
            let before = session.authority.binding();
            assert!(session.restore(&sibling.snapshot()).is_err());
            assert_eq!(session.authority.binding(), before);
            session.reset().unwrap();
            assert_eq!(session.root_id(), 5);
            assert_eq!(session.authority.binding().session_epoch(), 4);
            assert_eq!(session.state_fingerprint(), initial.fingerprint());
            assert_eq!(session.authority.binding().frontier(), 0);
            assert_eq!(session.state.binding, session.authority.binding());
        }
    }

    #[test]
    fn binary_regions_preserve_zero_signs_and_validate_proposals() {
        use crate::accelerator::{BinaryOperation, BinaryRegion, SourceIdentity};
        for (a, b, bits) in [
            (-0.0, -0.0, 0x80000000),
            (0.0, -0.0, 0),
            (f32::from_bits(1), -f32::from_bits(1), 0),
        ] {
            let left = [a];
            let right = [b];
            let r = BinaryRegion {
                source_identity: SourceIdentity::unbound(),
                operation: "add",
                kind: BinaryOperation::Add,
                left: &left,
                right: &right,
            };
            assert_eq!(super::source_binary(r).unwrap()[0].to_bits(), bits);
            assert!(r.validate_completed(&[]).is_err());
            assert!(r.validate_completed(&[f32::NAN]).is_err());
        }
        let left = [-f32::from_bits(1), -0.0, 1.0];
        let gate = [-128.0, 0.0, 128.0];
        let r = BinaryRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "gate",
            kind: BinaryOperation::SigmoidGate,
            left: &left,
            right: &gate,
        };
        let out = super::source_binary(r).unwrap();
        assert_eq!(out[0].to_bits(), 0x80000000);
        assert_eq!(out[1].to_bits(), 0x80000000);
        assert_eq!(out[2], 1.0);
        assert!(BinaryRegion { right: &[], ..r }.validate().is_err());
    }

    #[test]
    fn attention_value_padding_preserves_original_zero_sign() {
        use crate::accelerator::{AttentionValueRegion, SourceIdentity};
        use std::sync::Arc;
        for (tokens, expected) in [
            (1usize, 0x80000001u32),
            (31, 0),
            (32, 0),
            (33, 0),
            (255, 0),
            (256, 0x80000000),
            (257, 0),
        ] {
            let values: Vec<Arc<[f32]>> = vec![Arc::from(vec![-f32::from_bits(1)]); tokens];
            let probabilities = vec![1.0 / tokens as f32; tokens];
            let r = AttentionValueRegion {
                source_identity: SourceIdentity::unbound(),
                operation: "fixture",
                probabilities: &probabilities,
                values: &values,
                head_width: 1,
                query_heads: 1,
                kv_heads: 1,
                padded_tokens: tokens.div_ceil(256) * 256,
            };
            let actual = super::source_attention_value(r).unwrap();
            assert_eq!(
                actual[0].to_bits(),
                expected,
                "native padded fixture T={tokens}"
            );
            assert!(r.validate_completed(&[]).is_err());
            assert!(r.validate_completed(&[f32::NAN]).is_err());
            for bad in [
                AttentionValueRegion { values: &[], ..r },
                AttentionValueRegion {
                    padded_tokens: 0,
                    ..r
                },
                AttentionValueRegion {
                    query_heads: usize::MAX,
                    head_width: 2,
                    ..r
                },
                AttentionValueRegion {
                    query_heads: 3,
                    kv_heads: 2,
                    ..r
                },
            ] {
                assert!(bad.validate().is_err());
            }
            assert!(
                AttentionValueRegion {
                    probabilities: &vec![-0.0; tokens],
                    ..r
                }
                .validate()
                .is_err()
            );
        }
    }

    use super::*;
    #[test]
    fn grouped_softmax_matches_original_padded_source_and_rejects_incomplete_normalizers() {
        for width in [1, 7, 8, 9, 31, 32, 33, 255, 256, 257, 4096] {
            let scores: Vec<_> = (0..width * 3)
                .map(|i| match i % 7 {
                    0 => -0.0,
                    1 => -f32::from_bits(1),
                    2 => -f32::MAX,
                    _ => ((i * 37 % 140) as f32) - 104.0,
                })
                .collect();
            let r = AttentionSoftmaxRegion {
                source_identity: crate::accelerator::SourceIdentity::unbound(),
                operation: "softmax",
                scores: &scores,
                heads: 3,
                width,
            };
            let ready = source_attention_softmax(r).unwrap();
            let expected: Vec<_> = scores
                .chunks_exact(width)
                .flat_map(|row| softmax_source_padded(row).unwrap())
                .collect();
            assert!(
                ready
                    .probabilities
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        let r = AttentionSoftmaxRegion {
            source_identity: crate::accelerator::SourceIdentity::unbound(),
            operation: "softmax",
            scores: &[0.0, 0.0],
            heads: 1,
            width: 2,
        };
        for bad in [
            AttentionSoftmaxRegion {
                width: usize::MAX,
                ..r
            },
            AttentionSoftmaxRegion { heads: 0, ..r },
            AttentionSoftmaxRegion {
                scores: &[f32::NAN, 0.0],
                ..r
            },
        ] {
            assert!(bad.validate().is_err());
        }
        let mut ready = source_attention_softmax(r).unwrap();
        ready.inverse[0] = 0.25;
        assert!(ready.validate(r).is_err());
        ready.inverse[0] = 0.5;
        ready.reciprocals[0] = 0.25;
        assert!(ready.validate(r).is_err());
        ready.reciprocals[0] = 0.5;
        ready.probabilities.pop();
        assert!(ready.validate(r).is_err());
    }

    #[test]
    fn grouped_rope_proposal_matches_original_scalar_schedule_and_preserves_tail() {
        for width in [64, 128, 256] {
            for pos in [0, 1, 119, 120, 128, 8192, 16384, 32768] {
                let q: Vec<_> = (0..width * 2)
                    .map(|i| ((i * 17 % 107) as f32 - 53.) / 31.)
                    .collect();
                let k: Vec<_> = q[..width].to_vec();
                let v = vec![-0.0; width];
                let region = RopeKvRegion {
                    source_identity: crate::accelerator::SourceIdentity::unbound(),
                    operation: "rope",
                    query: &q,
                    key: &k,
                    value: &v,
                    head_width: width,
                    query_heads: 2,
                    kv_heads: 1,
                    rotate: 64,
                    position: pos,
                    theta_scale: 10_000_000f32.powf(-2. / 64.),
                };
                let ready = source_rope_kv(region).unwrap();
                let mut expected = q.clone();
                expected.extend(&k);
                for head in expected.chunks_exact_mut(width) {
                    rope_text_source_f32(head, pos, 64, 10_000_000.).unwrap();
                }
                assert!(
                    ready
                        .query
                        .iter()
                        .chain(&ready.key)
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                assert!(
                    ready
                        .value
                        .iter()
                        .all(|x| x.to_bits() == (-0.0f32).to_bits())
                );
            }
        }
    }

    #[test]
    fn grouped_rms_heads_match_independent_source_bits_and_reject_bad_shapes() {
        let coefficients = (0..128)
            .map(|i| 0.25 + (i as f32 / 341.0))
            .collect::<Vec<_>>();
        let mut activations = (0..(128 * 17))
            .map(|i| ((i * 37 % 499) as f32 - 245.0) / 193.0)
            .collect::<Vec<_>>();
        // The first six squares put the FP32 mean at a tie. The remaining
        // squares vanish one at a time in FP64 but would break the tie if pooled.
        activations[0] = 1.;
        activations[1..6].fill(2f32.powi(-12));
        activations[6..128].fill(2f32.powi(-27));
        activations[128 * 16] = -0.;
        let grouped = source_grouped_rms_normalize(&activations, &coefficients, 17, 1e-6).unwrap();
        let original = activations
            .chunks_exact(128)
            .flat_map(|head| source_rms_normalize(head, &coefficients, 1e-6).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(grouped.len(), original.len());
        assert!(
            grouped
                .iter()
                .zip(&original)
                .all(|(g, c)| g.to_bits() == c.to_bits())
        );
        for bad_groups in [0, 1, 16, 18, usize::MAX] {
            assert!(
                source_grouped_rms_normalize(&activations, &coefficients, bad_groups, 1e-6)
                    .is_err()
            );
        }
        assert!(source_grouped_rms_normalize(&[], &[], 1, 1e-6).is_err());
        assert!(source_grouped_rms_normalize(&activations, &coefficients, 17, f32::NAN).is_err());
        let mut contaminated = activations;
        *contaminated.last_mut().unwrap() = f32::INFINITY;
        assert!(source_grouped_rms_normalize(&contaminated, &coefficients, 17, 1e-6).is_err());
    }

    #[test]
    fn grouped_l2_matches_original_two_stage_source_bits() {
        for width in [2, 8, 64, 128, 129, 256] {
            for eps in [1e-6, 1e-4] {
                let input = (0..width * 9)
                    .map(|i| match i % 11 {
                        0 => -0.0,
                        1 => 0.0,
                        _ => ((i * 71 % 201) as f32 - 100.0) / 37.0,
                    })
                    .collect::<Vec<_>>();
                let mut original = input.clone();
                for head in original.chunks_exact_mut(width) {
                    l2_norm(head, eps);
                }
                let scales = vec![1.0 / (width as f32).sqrt(); width];
                let grouped =
                    source_grouped_rms_normalize(&input, &scales, 9, eps / width as f32).unwrap();
                assert!(
                    original
                        .iter()
                        .zip(grouped)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
        }
    }

    #[test]
    fn scalar_gdn_and_rope_math() {
        let mut q = [3., 4.];
        l2_norm(&mut q, 1e-6);
        assert!((q[0] - 0.6).abs() < 1e-5);
        assert!((q[1] - 0.8).abs() < 1e-5);
        let mut r = [1., 0., 2., 0.];
        rope_text(&mut r, 0, 4, 10_000_000.).unwrap();
        assert_eq!(r, [1., 0., 2., 0.]);
        assert!((sigmoid(0.) - 0.5).abs() < 1e-6);
        assert!((softplus(0.) - (2f32).ln()).abs() < 1e-6);
    }

    #[test]
    fn qwen35_interleaved_text_rope_pairs_half_head() {
        // The Qwen IMROPE text-mode pair (0, 2) must rotate; using the
        // conventional adjacent pair (0, 1) caused real-model divergences.
        let mut value = [1.0f32, 0.0, 0.0, 0.0];
        rope_text(&mut value, 1, 4, 10_000_000.0).unwrap();
        let (sin, cos) = 1.0f32.sin_cos();
        assert!((value[0] - cos).abs() < 1.0e-6);
        assert!((value[2] - sin).abs() < 1.0e-6);
        assert_eq!(value[1], 0.0);
        assert_eq!(value[3], 0.0);
    }

    #[test]
    fn recurrence_32768_token_independent_f64_oracle_and_chunk_parity() {
        const DIM: usize = 8;
        const TOKENS: usize = 32_768;
        let coeff = GdnCoefficients {
            gain: 0.965,
            beta: 0.125,
            scale: 0.35355338,
        };
        let mut direct = vec![0.0f32; DIM * DIM];
        let mut segmented = vec![0.0f32; DIM * DIM];
        let mut reference = vec![0.0f64; DIM * DIM];
        for t in 0..TOKENS {
            let key = std::array::from_fn::<_, DIM, _>(|i| {
                (((t * 13 + i * 29) % 73) as f32 - 36.0) / 650.0
            });
            let query = std::array::from_fn::<_, DIM, _>(|i| {
                (((t * 17 + i * 5) % 31) as f32 - 15.0) / 19.0
            });
            let value = std::array::from_fn::<_, DIM, _>(|i| {
                (((t * 19 + i * 11) % 43) as f32 - 21.0) / 97.0
            });
            let mut out = [0.0f32; DIM];
            let mut second = [0.0f32; DIM];
            source_gdn_recurrent_step(&mut direct, &query, &key, &value, coeff, &mut out).unwrap();
            // This alternate segmentation models splitting a prefill stream
            // into 127-token chunks while preserving causal recurrence.
            source_gdn_recurrent_step(&mut segmented, &query, &key, &value, coeff, &mut second)
                .unwrap();
            assert_eq!(direct, segmented, "chunk boundary at {t} changed state");
            assert_eq!(out, second);
            if t.is_multiple_of(127) {
                let checkpoint = segmented.clone();
                assert_eq!(checkpoint, direct);
            }
            for j in 0..DIM {
                let prev: f64 = (0..DIM)
                    .map(|i| reference[j * DIM + i] * f64::from(key[i]))
                    .sum();
                let delta =
                    (f64::from(value[j]) - f64::from(coeff.gain) * prev) * f64::from(coeff.beta);
                for i in 0..DIM {
                    reference[j * DIM + i] =
                        f64::from(coeff.gain) * reference[j * DIM + i] + f64::from(key[i]) * delta;
                }
                let expected: f64 = (0..DIM)
                    .map(|i| reference[j * DIM + i] * f64::from(query[i]))
                    .sum::<f64>()
                    * f64::from(coeff.scale);
                assert!(
                    (f64::from(out[j]) - expected).abs() < 1e-5,
                    "token {t} head output drift"
                );
            }
            if t.is_multiple_of(4096) {
                assert!(direct.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn state_snapshot_is_copy_on_write_and_kv_history_is_shared() {
        // 32K real KV token slabs would require a large model and long test;
        // this tests the actual immutable storage mechanism with a small
        // source-independent slice, not full-model long-context correctness.
        let original = LayerState::Full {
            keys: KvSlabs::try_from_rows(vec![Arc::from([1.0; 1024]), Arc::from([2.0; 1024])])
                .unwrap(),
            values: KvSlabs::try_from_rows(vec![Arc::from([3.0; 1024]), Arc::from([4.0; 1024])])
                .unwrap(),
        };
        let mut proposal = original.clone();
        match (&original, &mut proposal) {
            (
                LayerState::Full {
                    keys: a,
                    values: av,
                },
                LayerState::Full {
                    keys: b,
                    values: bv,
                },
            ) => {
                assert!(Arc::ptr_eq(&a[0], &b[0]));
                assert!(Arc::ptr_eq(&av[1], &bv[1]));
                b.append(&[5.0; 1024]).unwrap();
                bv.append(&[6.0; 1024]).unwrap();
                assert_eq!(a.len(), 2, "prepared KV append mutated published root");
                assert_eq!(b.len(), 3);
                assert_eq!(a[0][0], 1.0);
            }
            _ => panic!("unexpected KV storage"),
        }

        let original = LayerState::Delta {
            conv: Arc::new(vec![2.0, 3.0]),
            state: Arc::new(vec![4.0, 5.0]),
        };
        let mut proposal = original.clone();
        match (&original, &mut proposal) {
            (
                LayerState::Delta { conv: a, state: ar },
                LayerState::Delta { conv: b, state: br },
            ) => {
                assert!(Arc::ptr_eq(a, b));
                assert!(Arc::ptr_eq(ar, br));
                Arc::make_mut(b)[0] = 9.0;
                Arc::make_mut(br)[0] = 8.0;
                assert_eq!(
                    a[0], 2.0,
                    "prepared recurrence mutation leaked to published root"
                );
                assert_eq!(ar[0], 4.0);
                assert!(!Arc::ptr_eq(a, b));
                assert!(!Arc::ptr_eq(ar, br));
            }
            _ => panic!("unexpected recurrence storage"),
        }
    }

    #[test]
    fn immutable_kv_slab_32768_context_root_clone_is_payload_zero_copy() {
        let slabs = 32_768usize;
        let first: Arc<[f32]> = Arc::from(vec![1.0f32; 64]);
        let mut original = LayerState::Full {
            keys: KvSlabs::try_from_rows(vec![first.clone(); slabs]).unwrap(),
            values: KvSlabs::try_from_rows(vec![first.clone(); slabs]).unwrap(),
        };
        let mut proposal = original.clone();
        match (&mut original, &mut proposal) {
            (
                LayerState::Full {
                    keys: old,
                    values: old_v,
                },
                LayerState::Full {
                    keys: new,
                    values: new_v,
                },
            ) => {
                assert_eq!(old.len(), slabs);
                assert!(Arc::ptr_eq(&old[0], &new[0]));
                assert!(Arc::ptr_eq(&old[slabs - 1], &new[slabs - 1]));
                assert!(Arc::ptr_eq(&old_v[17], &new_v[17]));
                new.append(&[2.0; 64]).unwrap();
                new_v.append(&[3.0; 64]).unwrap();
                assert_eq!(old.len(), slabs);
                assert_eq!(new.len(), slabs + 1);
                assert_eq!(old[slabs - 1][0], 1.0);
                assert_eq!(new[slabs][0], 2.0);
                assert_eq!(Arc::strong_count(&first), 4 * slabs + 1);
            }
            _ => panic!("expected long KV regions"),
        }
    }

    #[test]
    fn nonzero_rope_positions_up_to_declared_context_capacity() {
        for pos in [0usize, 1, 1023, 4095, 8191, 16383, 32767, 65535, 262143] {
            let theta = 10_000_000.0f32;
            let mut actual = (0..256)
                .map(|i| ((i * 13 + 3) % 43) as f32 / 19.0 - 1.0)
                .collect::<Vec<_>>();
            let original = actual.clone();
            rope_text(&mut actual, pos, 64, theta).unwrap();
            for i in 0..32 {
                let angle = (pos as f64) / (f64::from(theta)).powf(2.0 * i as f64 / 64.0);
                let (sin, cos) = angle.sin_cos();
                let expected = f64::from(original[i]) * cos - f64::from(original[i + 32]) * sin;
                assert!(
                    (f64::from(actual[i]) - expected).abs() < 2.0e-6,
                    "large-context RoPE position {pos} channel {i}"
                );
            }
            assert_eq!(&actual[64..], &original[64..]);
            assert!(rope_text(&mut actual, 1, 300, theta).is_err());
        }
    }
}

impl zerogravity_core::source::TensorSource for LoadedQwenModel {
    fn source_identity(&self) -> crate::accelerator::SourceIdentity {
        self.source_identity()
    }
    fn tensor(&self, name: &str) -> Result<zerogravity_core::source::SourceTensorRef<'_>> {
        zerogravity_core::source::TensorSource::tensor(&self.weights, name)
    }
    fn gguf_scaled_projection(
        &self,
        name: &str,
    ) -> Result<Option<zerogravity_core::source::GgufScaledProjectionRef<'_>>> {
        zerogravity_core::source::TensorSource::gguf_scaled_projection(&self.weights, name)
    }
}
impl LoadedQwenModel {
    pub fn state_specs(&self) -> &[StateSpec] {
        &self.state_specs
    }
    /// Zero-template storage actually initialized for CPU sessions.
    pub fn initialized_cpu_state_bytes(&self) -> usize {
        #[cfg(feature = "cpu")]
        {
            self.initial_layers
                .get()
                .map_or(0, |layers| state_bytes(layers))
        }
        #[cfg(not(feature = "cpu"))]
        {
            0
        }
    }
    #[cfg(feature = "cpu")]
    fn initial_layers(&self) -> &[LayerState] {
        self.initial_layers.get_or_init(|| {
            self.state_specs
                .iter()
                .map(|spec| match spec {
                    StateSpec::Delta { conv, state } => LayerState::Delta {
                        conv: Arc::new(vec![0.0; *conv]),
                        state: Arc::new(vec![0.0; *state]),
                    },
                    StateSpec::Full { .. } => LayerState::Full {
                        keys: KvSlabs::default(),
                        values: KvSlabs::default(),
                    },
                })
                .collect()
        })
    }
}
