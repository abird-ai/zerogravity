//! Original Qwen3.8 source-bound one-layer CPU *proposals*.
//!
//! This is a thin adapter to the existing Qwen3.5 CPU arithmetic,
//! attention/GDN regions, and verified Safetensors source ownership.
//! It does not create an independent token loop, model loader, mutable
//! Qwen session or StateRoot publication owner. Source framework BF16
//! intermediate rounding and trained full-token parity are NOT qualified.
//!
//! Upstream source-order distinctions: zero-centered RMS gamma,
//! per-head interleaved full-attention [query|gate], GDN 16-key to
//! 48-value head repeat_interleave, negative exp(A_log) decay, and
//! partial RoPE over the original rotary width.

use crate::accelerator::{
    AttentionQkRegion, AttentionSoftmaxRegion, AttentionValueRegion, BinaryOperation, BinaryRegion,
    GdnCoefficientCompleted, GdnCoefficientRegion, RopeKvRegion, SourceIdentity,
};
use crate::config::LayerKind;
use crate::reference::precision::Precision;
use crate::reference::source::CpuSource;
use crate::reference::trace::TraceRecorder;
use crate::source::safetensors::{GdnOutputGate, QwenTextConfig};
use crate::{Error, Result};
use std::sync::Arc;
use zerogravity_core::numerics::all_finite_f32;
use zerogravity_cpu::numerics::torch_cpu::attention::{self, rows::Bf16Prefix};
use zerogravity_cpu::source::greedy::{Bf16GreedyHead, GreedyWinner};

/// Model/layer-labelled immutable tentative GDN state. Only a bound
/// LayerMath can mint the initial source-specific state; no
/// constructor accepts untrusted raw convolution/recurrent arrays.
#[derive(Clone)]
pub struct GdnPrefix {
    pub(crate) source: SourceIdentity,
    pub(crate) layer: usize,
    pub(crate) position: usize,
    pub(crate) convolution: Arc<Vec<f32>>,
    pub(crate) recurrent: Arc<Vec<f32>>,
}
/// Borrow either a published root or a private row without copying its banks.
#[derive(Clone, Copy)]
pub(super) struct GdnHistory<'a> {
    pub position: usize,
    pub convolution: &'a [f32],
    pub recurrent: &'a [f32],
}

impl GdnPrefix {
    pub(super) fn history(&self) -> GdnHistory<'_> {
        GdnHistory {
            position: self.position,
            convolution: self.convolution(),
            recurrent: self.recurrent(),
        }
    }
    pub fn source_identity(&self) -> SourceIdentity {
        self.source
    }
    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn position(&self) -> usize {
        self.position
    }
    pub fn convolution(&self) -> &[f32] {
        &self.convolution
    }
    pub fn recurrent(&self) -> &[f32] {
        &self.recurrent
    }
}

/// One private GDN value+state proposal. The owner must separately admit
/// and commit the accepted state through the existing SessionAuthority.
pub struct GdnProposal {
    pub output: Vec<f32>,
    pub next: GdnPrefix,
    pub key_heads: usize,
    pub value_heads: usize,
}

/// Immutable original-source/layer-labelled tentative causal prefix.
/// The only public constructor is on a bound LayerMath, so
/// raw KV from a different model cannot silently become this model's
/// history. An Arc clone reuses immutable slabs, not source tensors.
#[derive(Clone)]
pub struct AttentionPrefix {
    pub(crate) source: SourceIdentity,
    pub(crate) layer: usize,
    pub(crate) keys: Vec<Arc<[f32]>>,
    pub(crate) values: Vec<Arc<[f32]>>,
}
impl AttentionPrefix {
    pub fn len(&self) -> usize {
        self.keys.len()
    }
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
    pub fn source_identity(&self) -> SourceIdentity {
        self.source
    }
    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn last_key(&self) -> Option<&[f32]> {
        self.keys.last().map(AsRef::as_ref)
    }
    pub fn last_value(&self) -> Option<&[f32]> {
        self.values.last().map(AsRef::as_ref)
    }
}

/// An immutable proposed key/value slab plus candidate output. This is NOT
/// a session root and cannot publish a token. The next prefix remains tied
/// to its exact original source and layer.
pub struct AttentionProposal {
    pub output: Vec<f32>,
    pub prefix: AttentionPrefix,
    pub gates: Vec<f32>,
    pub position: usize,
    pub source: SourceIdentity,
}

#[derive(Clone, Copy)]
struct FullAttentionGeometry {
    query_heads: usize,
    kv_heads: usize,
    width: usize,
    rotary: usize,
    theta: f32,
}

struct AttentionInput {
    position: usize,
    tensor_prefix: String,
    geometry: FullAttentionGeometry,
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    gates: Vec<f32>,
}

pub(super) enum KvHistory<'a> {
    Raw(&'a [f32]),
    Torch(Bf16Prefix<'a>),
}

pub(super) struct AttentionWindow<const ROWS: usize> {
    pub output: [Vec<f32>; ROWS],
    pub appended: [(Vec<f32>, Vec<f32>); ROWS],
}

fn history_views(prior: &[f32], width: usize, capacity: usize) -> (Vec<&[f32]>, Vec<&[f32]>) {
    let mut keys = Vec::with_capacity(capacity);
    let mut values = Vec::with_capacity(capacity);
    for slab in prior.chunks_exact(width * 2) {
        let (key, value) = slab.split_at(width);
        keys.push(key);
        values.push(value);
    }
    (keys, values)
}

impl FullAttentionGeometry {
    fn theta_scale(&self) -> f32 {
        self.theta.powf(-2.0 / self.rotary as f32)
    }
}

pub use crate::split_interleaved_query_gate;

/// Repeat original Q and K per key head into the wider *value* head domain.
/// For real Qwen3.8, 16 original keys map to 48 value heads: 0,0,0,
/// 1,1,1 ... 15,15,15. Never reshape by flat chunk concatenation.
pub fn repeat_qk_to_value_heads(
    keys: &[f32],
    key_heads: usize,
    value_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    if key_heads == 0
        || value_heads == 0
        || head_dim == 0
        || !value_heads.is_multiple_of(key_heads)
        || key_heads.checked_mul(head_dim) != Some(keys.len())
        || value_heads.checked_mul(head_dim).is_none()
        || keys.iter().any(|v| !v.is_finite())
    {
        return Err(Error::Malformed(
            "original grouped GDN key/value head mismatch".into(),
        ));
    }
    let total = value_heads
        .checked_mul(head_dim)
        .ok_or_else(|| Error::Limit("Qwen repeated GDN width".into()))?;
    if total > 1_048_576 {
        return Err(Error::Limit("original Qwen GDN repeat stage budget".into()));
    }
    let ratio = value_heads / key_heads;
    let mut repeated = Vec::with_capacity(total);
    for key in keys.chunks_exact(head_dim) {
        for _ in 0..ratio {
            repeated.extend_from_slice(key);
        }
    }
    Ok(repeated)
}

/// Convert original HF A_log into the preexisting single authoritative
/// source GDN coefficient operation: exp(g) where
/// g = -exp(A_log) * softplus(alpha+dt_bias), beta = sigmoid(b).
/// Source BF16 rounding between projections remains a later gate.
pub fn gdn_coefficients(
    source: SourceIdentity,
    alpha: &[f32],
    beta: &[f32],
    dt_bias: &[f32],
    a_log: &[f32],
    key_dim: usize,
) -> Result<GdnCoefficientCompleted> {
    if !source.is_bound()
        || key_dim == 0
        || key_dim > 8192
        || alpha.is_empty()
        || alpha.len() != beta.len()
        || alpha.len() != dt_bias.len()
        || alpha.len() != a_log.len()
        || alpha.len() > 4096
        || a_log.iter().any(|x| !x.is_finite())
    {
        return Err(Error::Malformed(
            "original source GDN coefficient head/width mismatch".into(),
        ));
    }
    let decay: Vec<f32> = a_log.iter().map(|&a| -a.exp()).collect();
    if decay.iter().any(|x| !x.is_finite()) {
        return Err(Error::Malformed(
            "original source A_log exponential overflow".into(),
        ));
    }
    crate::source_gdn_coefficients(GdnCoefficientRegion {
        source_identity: source,
        operation: "qwen.original.gdn.coefficients",
        alpha,
        beta,
        dt: dt_bias,
        a: &decay,
        scale: 1.0 / (key_dim as f32).sqrt(),
    })
}

/// Borrowed original Qwen source and its shared CPU mathematical operators.
/// All functions work on private values and remain outside SessionAuthority.
pub struct LayerMath<'borrow, 'source> {
    cpu: &'borrow CpuSource<'source>,
    cancelled: Option<&'borrow std::sync::atomic::AtomicBool>,
    dtype: Precision,
}
impl<'borrow, 'source> LayerMath<'borrow, 'source> {
    pub fn new(cpu: &'borrow CpuSource<'source>) -> Self {
        Self {
            cpu,
            cancelled: None,
            dtype: Precision::F32,
        }
    }
    /// Explicit numerical dtype probe; does not qualify trained HF/FLA.
    pub fn bf16_diagnostic(cpu: &'borrow CpuSource<'source>) -> Self {
        Self {
            cpu,
            cancelled: None,
            dtype: Precision::Bf16Diagnostic,
        }
    }
    /// Pinned Torch CPU AVX2 BF16 projection probe; no trained-model permit.
    /// Distinct from the original scalar BF16 diagnostic state/trace profile.
    pub fn bf16_cpu_avx2_diagnostic(cpu: &'borrow CpuSource<'source>) -> Self {
        Self {
            cpu,
            cancelled: None,
            dtype: Precision::Bf16CpuAvx2Diagnostic,
        }
    }
    /// Block-scaled W8A8 is never selected for a scalar source or vice versa.
    pub fn dynamic_fp8_diagnostic(cpu: &'borrow CpuSource<'source>) -> Result<Self> {
        if !cpu.is_dynamic_fp8() {
            return Err(Error::Unsupported(
                "dynamic FP8 requires a bound W8A8 source".into(),
            ));
        }
        // The shared Torch RMS and recurrent operators use these exact source parameters.
        let cfg = cpu.binding().config();
        if cfg.rms_norm_eps() as f32 != 1e-6
            || cfg.linear_key_head_dim() != 128
            || cfg.linear_value_head_dim() != 128
        {
            return Err(Error::Unsupported(
                "dynamic FP8 Torch CPU norm/GDN geometry".into(),
            ));
        }
        Ok(Self {
            cpu,
            cancelled: None,
            dtype: Precision::DynamicFp8Diagnostic,
        })
    }
    pub(super) fn with_cancellation(
        mut self,
        cancelled: &'borrow std::sync::atomic::AtomicBool,
    ) -> Self {
        self.cancelled = Some(cancelled);
        self
    }
    pub(super) fn host(&self) -> &zerogravity_core::resource_arbiter::HostAdmission {
        &self.cpu.host
    }
    pub fn dtype(&self) -> Precision {
        self.dtype
    }
    pub(super) fn indexed_bf16_decoder(&self) -> bool {
        self.dtype == Precision::Bf16CpuAvx2Diagnostic
            && self.cpu.is_indexed_bf16()
            && !self.mtp_enabled()
    }
    pub(super) fn context_limit(&self) -> u64 {
        let g = self.geometry();
        let limit = match self.dtype {
            Precision::DynamicFp8Diagnostic => 9_216,
            // Each causal row casts a complete [heads, visible tokens] plane.
            _ if self.indexed_bf16_decoder() => {
                32_768.min(Precision::MAX_ELEMENTS as u64 / g.num_attention_heads)
            }
            _ => 8_192,
        };
        limit.min(g.max_position_embeddings)
    }
    pub(crate) fn config_sha256(&self) -> &str {
        self.cpu.binding().config_sha256()
    }
    pub(crate) fn index_sha256(&self) -> Option<&str> {
        self.cpu.binding().verified_index_sha256()
    }
    pub(crate) fn bundle_sha256(&self) -> &str {
        self.cpu.binding().source_bundle_sha256()
    }
    fn round(&self, values: &[f32]) -> Result<Vec<f32>> {
        self.dtype.values(values)
    }
    fn project(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        if self.dtype == Precision::DynamicFp8Diagnostic {
            return self.round(&self.cpu.project_dynamic_fp8(name, &self.round(input)?, 1)?);
        }
        if self.cpu.is_dynamic_fp8() {
            return Err(Error::Unsupported(
                "FP8 source requires dynamic FP8 math".into(),
            ));
        }
        if self.dtype == Precision::F32 {
            // Preserve the original FP32 diagnostic fast path exactly,
            // without staging a duplicate activation vector.
            return self.cpu.project(name, input, None);
        }
        let rounded_input = self.round(input)?;
        if self.dtype == Precision::Bf16CpuAvx2Diagnostic
            && let Some(values) = self
                .cpu
                .project_windowed(name, &rounded_input, self.cancelled)?
        {
            return self.round(&values);
        }
        let profile = match self.dtype {
            Precision::Bf16CpuAvx2Diagnostic => {
                zerogravity_core::numerics::ProjectionContract::TorchCpuBf16Avx2
            }
            _ => zerogravity_core::numerics::ProjectionContract::Source,
        };
        self.round(
            &self
                .cpu
                .project_with_profile(name, &rounded_input, None, profile)?,
        )
    }
    /// One authoritative source binary kernel; cast at the result's
    /// original diagnostic dtype, not before the FP32 CPU addition.
    pub fn residual_add(&self, left: &[f32], right: &[f32]) -> Result<Vec<f32>> {
        let added = crate::source_binary(BinaryRegion {
            source_identity: self.source_identity(),
            operation: "qwen.original.attention_residual",
            kind: BinaryOperation::Add,
            left,
            right,
        })?;
        self.round(&added)
    }
    pub fn source_identity(&self) -> SourceIdentity {
        self.cpu.binding().source_identity()
    }
    pub(super) fn config(&self) -> &QwenTextConfig {
        self.cpu.binding().config()
    }
    /// Existing source-qualified original model geometry, never mutable.
    pub fn geometry(&self) -> &crate::config::ModelGeometry {
        self.config().geometry()
    }
    pub fn hidden_width(&self) -> Result<usize> {
        usize::try_from(self.geometry().hidden_size)
            .map_err(|_| Error::Limit("Qwen original hidden width exceeds host".into()))
    }
    /// One verified immutable original embedding, not a generic raw token.
    /// The caller's coordinator/session owns when the token is committed.
    pub fn embed_token(&self, token: u32) -> Result<Vec<f32>> {
        self.round(&self.cpu.embed(token)?)
    }
    fn head_tensor_name(&self) -> &'static str {
        if self.config().tie_word_embeddings() {
            "model.language_model.embed_tokens.weight"
        } else {
            "lm_head.weight"
        }
    }

    pub(super) fn final_normalized(&self, residual: &[f32]) -> Result<Vec<f32>> {
        self.hidden(residual)?;
        self.source_norm(residual, "model.language_model.norm.weight", 1)
    }

    pub fn bind_diagnostic_greedy_head(&self) -> Result<Bf16GreedyHead<'_>> {
        if self.dtype != Precision::Bf16CpuAvx2Diagnostic || self.index_sha256().is_none() {
            return Err(Error::Unsupported(
                "compact greedy readout requires indexed BF16 AVX2 math".into(),
            ));
        }
        Bf16GreedyHead::bind(
            self.cpu.binding().source_weights()?,
            self.head_tensor_name(),
        )
    }

    pub(super) fn validate_greedy_head(&self, head: &Bf16GreedyHead<'_>) -> Result<()> {
        if self.dtype != Precision::Bf16CpuAvx2Diagnostic
            || !head.is_bound_to(
                self.cpu.binding().source_weights()?,
                self.head_tensor_name(),
            )
        {
            return Err(Error::State(
                "foreign compact Qwen head or numerical profile".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn greedy_head(
        &self,
        head: &Bf16GreedyHead<'_>,
        residual: &[f32],
    ) -> Result<GreedyWinner> {
        head.project(&self.final_normalized(residual)?)
    }

    /// Compute final original text head logits with the same FP32 RMS and
    /// source-typed GEMV kernels. This is NOT a trained BF16 reference.
    pub fn final_logits(&self, residual: &[f32]) -> Result<Vec<f32>> {
        self.final_logits_rows([residual])
    }

    pub(super) fn final_logits_rows<const ROWS: usize>(
        &self,
        residual: [&[f32]; ROWS],
    ) -> Result<Vec<f32>> {
        let mut normalized = self.final_normalized(residual[0])?;
        for row in &residual[1..] {
            normalized.extend(self.final_normalized(row)?);
        }
        self.head_logits::<ROWS>(&normalized)
    }

    fn head_logits<const ROWS: usize>(&self, normalized: &[f32]) -> Result<Vec<f32>> {
        let logits = self.project_rows::<ROWS>(self.head_tensor_name(), normalized)?;
        let size = usize::try_from(self.geometry().vocab_size)
            .ok()
            .and_then(|vocab| vocab.checked_mul(ROWS))
            .ok_or_else(|| Error::Limit("original Qwen vocabulary overflow".into()))?;
        if logits.len() != size || logits.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed(
                "original Qwen final head vocabulary/finite mismatch".into(),
            ));
        }
        Ok(logits)
    }
    fn prefix(i: usize) -> String {
        format!("model.language_model.layers.{i}")
    }
    fn layer(&self, i: usize, kind: LayerKind) -> Result<String> {
        if self.cpu.binding().config().geometry().layers.get(i) != Some(&kind) {
            return Err(Error::Unsupported(
                "Qwen source layer role is incompatible with requested operator".into(),
            ));
        }
        Ok(Self::prefix(i))
    }
    fn eps(&self) -> Result<f32> {
        let value = self.cpu.binding().config().rms_norm_eps();
        let eps = value as f32;
        if !eps.is_finite() || eps <= 0.0 {
            return Err(Error::Malformed("original Qwen source RMS epsilon".into()));
        }
        Ok(eps)
    }
    fn hidden(&self, input: &[f32]) -> Result<()> {
        let expected = usize::try_from(self.cpu.binding().config().geometry().hidden_size)
            .map_err(|_| Error::Limit("Qwen original hidden dimension".into()))?;
        if input.len() != expected || input.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed(
                "Qwen original hidden vector length/nonfinite input".into(),
            ));
        }
        Ok(())
    }
    /// Zero-centered source RMSNorm has gamma = (1 + original checkpoint weight),
    /// unlike the separate GDN gated RMSNorm, which stores gamma directly.
    /// Uses the existing Qwen CPU norm arithmetic, not another RMS kernel.
    pub fn zero_centered_norm(&self, input: &[f32], raw_gamma: &[f32]) -> Result<Vec<f32>> {
        self.dtype.zero_centered_rms(input, raw_gamma, self.eps()?)
    }

    fn residual_norm(&self, i: usize, kind: LayerKind, x: &[f32]) -> Result<Vec<f32>> {
        self.hidden(x)?;
        let prefix = self.layer(i, kind)?;
        self.source_norm(x, &format!("{prefix}.input_layernorm.weight"), 1)
    }
    /// Norm and ordinary SwiGLU FFN of one original layer. This is a
    /// single-layer FP32 diagnostic proposal, NOT a multi-layer forward.
    pub fn propose_ffn(&self, layer: usize, post_attention_residual: &[f32]) -> Result<Vec<f32>> {
        self.propose_ffn_traced(layer, post_attention_residual, None)
    }
    pub(crate) fn propose_ffn_traced(
        &self,
        layer: usize,
        post_attention_residual: &[f32],
        trace: Option<&mut TraceRecorder>,
    ) -> Result<Vec<f32>> {
        let [output] = self.propose_ffn_rows(layer, [post_attention_residual], trace)?;
        Ok(output)
    }

    pub(super) fn propose_ffn_rows<const ROWS: usize>(
        &self,
        layer: usize,
        residual: [&[f32]; ROWS],
        trace: Option<&mut TraceRecorder>,
    ) -> Result<[Vec<f32>; ROWS]> {
        if layer >= self.geometry().layers.len() {
            return Err(Error::Malformed(
                "Qwen FFN layer index outside source".into(),
            ));
        }
        self.ffn_at(layer, &Self::prefix(layer), residual, trace)
    }

    fn ffn_at<const ROWS: usize>(
        &self,
        layer: usize,
        prefix: &str,
        residual: [&[f32]; ROWS],
        mut trace: Option<&mut TraceRecorder>,
    ) -> Result<[Vec<f32>; ROWS]> {
        let norm_name = format!("{prefix}.post_attention_layernorm.weight");
        let [first, rest @ ..] = residual.as_slice() else {
            return Err(Error::Malformed("Qwen FFN needs input rows".into()));
        };
        self.hidden(first)?;
        let mut norm = self.source_norm(first, &norm_name, 1)?;
        for row in rest {
            self.hidden(row)?;
            norm.extend(self.source_norm(row, &norm_name, 1)?);
        }
        let project = |role, input: &[f32]| {
            self.project_rows::<ROWS>(&format!("{prefix}.mlp.{role}.weight"), input)
        };
        let gate = project("gate_proj", &norm)?;
        let up = project("up_proj", &norm)?;
        if let Some(t) = trace.as_deref_mut() {
            t.observe(layer, "ffn_gate", &gate)?;
            t.observe(layer, "ffn_up", &up)?;
        }
        if gate.len() != up.len()
            || (self.config().intermediate_size() as usize).checked_mul(ROWS) != Some(gate.len())
        {
            return Err(Error::Malformed("Qwen FFN gate/up geometry".into()));
        }
        // SiLU and multiply each return the activation dtype.
        let fused: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| {
                self.dtype
                    .round(self.dtype.round(zerogravity_cpu::ops::silu(g))? * u)
            })
            .collect::<Result<_>>()?;
        if fused.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed("nonfinite original FFN SwiGLU".into()));
        }
        if let Some(t) = trace.as_deref_mut() {
            t.observe(layer, "ffn_fused", &fused)?;
        }
        let down = project("down_proj", &fused)?;
        if let Some(t) = trace {
            t.observe(layer, "ffn_output", &down)?;
        }
        if first.len().checked_mul(ROWS) != Some(down.len()) {
            return Err(Error::Malformed("Qwen FFN residual width".into()));
        }
        let mut combined = [const { Vec::new() }; ROWS];
        for ((out, residual), down) in combined
            .iter_mut()
            .zip(residual)
            .zip(down.chunks_exact(first.len()))
        {
            *out = self.residual_add(residual, down)?;
            if !all_finite_f32(out) {
                return Err(Error::Malformed("nonfinite original FFN residual".into()));
            }
        }
        Ok(combined)
    }

    fn project_rows<const ROWS: usize>(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        if ROWS == 1 {
            return self.project(name, input);
        }
        if self.dtype == Precision::DynamicFp8Diagnostic {
            return self.round(
                &self
                    .cpu
                    .project_dynamic_fp8(name, &self.round(input)?, ROWS)?,
            );
        }
        if self.dtype != Precision::Bf16CpuAvx2Diagnostic || self.index_sha256().is_none() {
            return Err(Error::Unsupported(
                "Qwen projection rows require indexed BF16 AVX2 math".into(),
            ));
        }
        if let Some(values) = self.cpu.project_windowed(name, input, self.cancelled)? {
            return self.round(&values);
        }
        zerogravity_cpu::numerics::torch_cpu::projection::project_bf16_rows(
            self.source_identity(),
            self.cpu.binding().text_tensor(name)?,
            input,
            ROWS,
        )
    }

    /// Create an empty source- and layer-labelled *private* prefix.
    /// This is a numerical value container, not another SessionAuthority.
    pub fn empty_full_prefix(&self, layer: usize) -> Result<AttentionPrefix> {
        self.layer(layer, LayerKind::FullAttention)?;
        Ok(AttentionPrefix {
            source: self.source_identity(),
            layer,
            keys: Vec::new(),
            values: Vec::new(),
        })
    }

    /// Fully source-bound single-token full-attention proposal using
    /// *immutable* prior KV handles. This invokes the existing Qwen RoPE,
    /// QK, softmax, value and sigmoid gate CPU regions in source order.
    /// It never appends to a caller's session KV, nor publishes StateRoot.
    pub fn propose_full_attention(
        &self,
        layer: usize,
        input: &[f32],
        previous: &AttentionPrefix,
    ) -> Result<AttentionProposal> {
        if previous.source != self.source_identity()
            || previous.layer != layer
            || previous.keys.len() != previous.values.len()
        {
            return Err(Error::State("foreign Qwen original KV source/layer".into()));
        }
        let position = previous.len();
        let mut row = self.full_attention_input(layer, input, position, None)?;
        let mut keys = previous.keys.clone();
        let mut values = previous.values.clone();
        keys.push(Arc::from(std::mem::take(&mut row.key)));
        values.push(Arc::from(std::mem::take(&mut row.value)));
        let output =
            self.full_attention_readout(layer, &row, Bf16Prefix::default(), &keys, &values, None)?;
        Ok(AttentionProposal {
            output,
            prefix: AttentionPrefix {
                source: self.source_identity(),
                layer,
                keys,
                values,
            },
            gates: row.gates,
            position,
            source: self.source_identity(),
        })
    }

    /// Borrow one interleaved K/V history for the whole window. Every readout
    /// includes only its visible prefix and uses the same single-row reduction.
    pub(super) fn propose_full_attention_window<const ROWS: usize>(
        &self,
        layer: usize,
        hidden: [&[f32]; ROWS],
        prior: KvHistory<'_>,
        position: usize,
        mut trace: Option<&mut TraceRecorder>,
        cancelled: impl Fn() -> Result<()> + Sync,
    ) -> Result<AttentionWindow<ROWS>> {
        let geometry = self.full_attention_geometry(position)?;
        let width = geometry
            .kv_heads
            .checked_mul(geometry.width)
            .ok_or_else(|| Error::Limit("Qwen borrowed attention width".into()))?;
        let (prefix, mut keys, mut values) = match prior {
            KvHistory::Torch(prefix) if self.dtype == Precision::DynamicFp8Diagnostic => {
                (prefix, Vec::with_capacity(ROWS), Vec::with_capacity(ROWS))
            }
            KvHistory::Raw(words)
                if width
                    .checked_mul(2)
                    .and_then(|stride| stride.checked_mul(position))
                    == Some(words.len()) =>
            {
                let (keys, values) = history_views(words, width, position + ROWS);
                (Bf16Prefix::default(), keys, values)
            }
            _ => {
                return Err(Error::Malformed(
                    "Qwen borrowed KV prefix extent or precision".into(),
                ));
            }
        };
        let indexed = self.indexed_bf16_decoder() && trace.is_none();
        let tiled =
            matches!(ROWS, 4 | 8) && (indexed || self.dtype == Precision::DynamicFp8Diagnostic);
        let rows = if tiled && trace.is_none() {
            let name = self.layer(layer, LayerKind::FullAttention)?;
            self.full_attention_inputs_at(layer, &name, hidden, position, None, &cancelled)?
        } else {
            let mut rows = [const { None }; ROWS];
            for (i, (row, input)) in rows.iter_mut().zip(hidden).enumerate() {
                cancelled()?;
                *row = Some(self.full_attention_input(
                    layer,
                    input,
                    position + i,
                    trace.as_deref_mut(),
                )?);
            }
            rows.map(Option::unwrap)
        };
        let mut output = [const { Vec::new() }; ROWS];
        if tiled {
            // Share projections, not visible extents or attention reductions.
            let stride = geometry.query_heads * geometry.width;
            let mut gated = Vec::with_capacity(ROWS * stride);
            for row in &rows {
                keys.push(&row.key);
                values.push(&row.value);
            }
            if indexed {
                // Keep the original BF16 casts and 32-lane vector PV for
                // each reader. No use of the dynamic FP8 attention cache.
                let heads = zerogravity_cpu::runtime::try_map_rows(&rows, |i, row| {
                    cancelled()?;
                    let end = position + i + 1;
                    self.attention_heads(layer, row, &keys[..end], &values[..end], None)
                })?;
                for head in heads {
                    gated.extend(head);
                }
                cancelled()?;
            } else {
                let mut query = Vec::with_capacity(ROWS * stride);
                for row in &rows {
                    query.extend_from_slice(&row.query);
                }
                let context = prefix.cached_context(
                    attention::rows::Inputs {
                        source: self.source_identity(),
                        query: &query,
                        keys: &keys,
                        values: &values,
                        rows: ROWS,
                        prior_tokens: position,
                        query_heads: geometry.query_heads,
                        kv_heads: geometry.kv_heads,
                        width: geometry.width,
                    },
                    &cancelled,
                )?;
                for (row, ctx) in rows.iter().zip(context.chunks_exact(stride)) {
                    cancelled()?;
                    gated.extend(attention::sigmoid_gate_bf16(
                        self.source_identity(),
                        ctx,
                        &row.gates,
                    )?);
                }
            }
            let name = format!("{}.o_proj.weight", rows[0].tensor_prefix);
            let projected = self.project_rows::<ROWS>(&name, &gated)?;
            let hidden = self.hidden_width()?;
            if projected.len() != ROWS * hidden {
                return Err(Error::Malformed(
                    "Qwen cached attention output width".into(),
                ));
            }
            for (dst, y) in output.iter_mut().zip(projected.chunks_exact(hidden)) {
                dst.extend_from_slice(y);
            }
        } else {
            for (dst, row) in output.iter_mut().zip(&rows) {
                cancelled()?;
                keys.push(&row.key);
                values.push(&row.value);
                *dst = self.full_attention_readout(
                    layer,
                    row,
                    prefix,
                    &keys,
                    &values,
                    trace.as_deref_mut(),
                )?;
            }
        }
        Ok(AttentionWindow {
            output,
            appended: rows.map(|row| (row.key, row.value)),
        })
    }

    fn full_attention_input(
        &self,
        layer: usize,
        input: &[f32],
        position: usize,
        trace: Option<&mut TraceRecorder>,
    ) -> Result<AttentionInput> {
        let prefix = self.layer(layer, LayerKind::FullAttention)?;
        let [row] =
            self.full_attention_inputs_at(layer, &prefix, [input], position, trace, || Ok(()))?;
        Ok(row)
    }

    fn full_attention_inputs_at<const ROWS: usize>(
        &self,
        layer: usize,
        prefix: &str,
        inputs: [&[f32]; ROWS],
        position: usize,
        mut trace: Option<&mut TraceRecorder>,
        cancelled: impl Fn() -> Result<()>,
    ) -> Result<[AttentionInput; ROWS]> {
        let [first, rest @ ..] = inputs.as_slice() else {
            return Err(Error::Malformed("Qwen attention needs input rows".into()));
        };
        let last = position
            .checked_add(rest.len())
            .ok_or_else(|| Error::Limit("Qwen attention position".into()))?;
        let geometry = self.full_attention_geometry(last)?;
        let FullAttentionGeometry {
            query_heads: qheads,
            kv_heads,
            width: d,
            theta,
            rotary,
        } = geometry;
        let norm = format!("{prefix}.input_layernorm.weight");
        let normalize = |x: &[f32]| {
            cancelled()?;
            self.hidden(x)?;
            self.source_norm(x, &norm, 1)
        };
        let mut normalized = normalize(first)?;
        for input in rest {
            normalized.extend(normalize(input)?);
        }
        if let Some(t) = trace.as_deref_mut() {
            t.observe(layer, "attention_input_norm", &normalized)?;
        }
        let mut p = format!("{prefix}.self_attn");
        // Token-major projection rows are contiguous runs of independent heads.
        let raw_q = self.project_rows::<ROWS>(&format!("{p}.q_proj.weight"), &normalized)?;
        let heads = ROWS * qheads;
        let (query, mut gates) = if self.config().attention_output_gate() {
            split_interleaved_query_gate(&raw_q, heads, d)?
        } else if raw_q.len() == heads * d {
            (raw_q, Vec::new())
        } else {
            return Err(Error::Malformed("Qwen plain query shape".into()));
        };
        let (norm_key, mut value) = self.full_attention_kv::<ROWS>(&p, &normalized, &geometry)?;
        let norm_query = self.source_norm(&query, &format!("{p}.q_norm.weight"), heads)?;
        if let Some(t) = trace {
            t.observe(layer, "attention_q_norm", &norm_query)?;
            t.observe(layer, "attention_k_norm", &norm_key)?;
        }
        let mut rows = [const { None }; ROWS];
        for (i, row) in rows.iter_mut().enumerate() {
            cancelled()?;
            let position = position + i;
            let take_row = |v: &mut Vec<f32>| {
                if ROWS == 1 {
                    std::mem::take(v)
                } else {
                    let n = v.len() / ROWS;
                    v[i * n..(i + 1) * n].to_vec()
                }
            };
            let (query, key, value) = if self.dtype == Precision::DynamicFp8Diagnostic {
                let rotate = |x: &[f32], width: usize| {
                    attention::rotary_bf16(
                        &x[i * width..(i + 1) * width],
                        d,
                        rotary,
                        theta,
                        position,
                        None,
                    )
                };
                (
                    rotate(&norm_query, qheads * d)?,
                    rotate(&norm_key, kv_heads * d)?,
                    take_row(&mut value),
                )
            } else {
                let query = i * qheads * d..(i + 1) * qheads * d;
                let kv = i * kv_heads * d..(i + 1) * kv_heads * d;
                let rotated = crate::source_rope_kv(RopeKvRegion {
                    source_identity: self.source_identity(),
                    operation: "qwen.original.full.rope",
                    query: &norm_query[query],
                    key: &norm_key[kv.clone()],
                    value: &value[kv],
                    head_width: d,
                    query_heads: qheads,
                    kv_heads,
                    rotate: rotary,
                    position,
                    theta_scale: geometry.theta_scale(),
                })?;
                // Return to the input dtype after FP32 trigonometry.
                (
                    self.round(&rotated.query)?,
                    self.round(&rotated.key)?,
                    self.round(&rotated.value)?,
                )
            };
            *row = Some(AttentionInput {
                position,
                tensor_prefix: if position == last {
                    std::mem::take(&mut p)
                } else {
                    p.clone()
                },
                geometry,
                query,
                key,
                value,
                gates: take_row(&mut gates),
            });
        }
        Ok(rows.map(Option::unwrap))
    }

    fn project_attention_output(&self, input: &AttentionInput, gated: &[f32]) -> Result<Vec<f32>> {
        let output = self.project(&format!("{}.o_proj.weight", input.tensor_prefix), gated)?;
        if output.len() != self.hidden_width()? || output.iter().any(|x| !x.is_finite()) {
            return Err(Error::Malformed(
                "Qwen full-attention projected output".into(),
            ));
        }
        Ok(output)
    }

    fn full_attention_readout<Row: AsRef<[f32]> + Sync>(
        &self,
        layer: usize,
        input: &AttentionInput,
        prefix: Bf16Prefix<'_>,
        keys: &[Row],
        values: &[Row],
        trace: Option<&mut TraceRecorder>,
    ) -> Result<Vec<f32>> {
        if self.dtype == Precision::DynamicFp8Diagnostic {
            let FullAttentionGeometry {
                query_heads: qheads,
                kv_heads,
                width: d,
                ..
            } = input.geometry;
            // Torch BF16 BMM, not the GGML QK/PV reduction below.
            let done = prefix.causal_slabs(
                attention::rows::Inputs {
                    source: self.source_identity(),
                    query: &input.query,
                    keys,
                    values,
                    rows: 1,
                    prior_tokens: input.position,
                    query_heads: qheads,
                    kv_heads,
                    width: d,
                },
                None,
            )?;
            let gated =
                attention::sigmoid_gate_bf16(self.source_identity(), &done.context, &input.gates)?;
            return self.project_attention_output(input, &gated);
        }
        let gated = self.attention_heads(layer, input, keys, values, trace)?;
        self.project_attention_output(input, &gated)
    }

    fn attention_heads<Row: AsRef<[f32]> + Sync>(
        &self,
        layer: usize,
        input: &AttentionInput,
        keys: &[Row],
        values: &[Row],
        mut trace: Option<&mut TraceRecorder>,
    ) -> Result<Vec<f32>> {
        let FullAttentionGeometry {
            query_heads: qheads,
            kv_heads,
            width: d,
            ..
        } = input.geometry;
        let qk = crate::source_attention_qk(AttentionQkRegion {
            source_identity: self.source_identity(),
            operation: "qwen.original.full.qk",
            query: &input.query,
            keys,
            head_width: d,
            query_heads: qheads,
            kv_heads,
            scale: 1.0 / (d as f32).sqrt(),
        })?;
        // Original eager attention: matmul returns the query dtype,
        // THEN multiplication by source scale returns the query dtype.
        // Softmax accumulates FP32 and casts probabilities back to
        // query dtype. Do not fuse away the intermediate BF16 matmul
        // boundary; that would change attention decisions.
        let scores = if self.dtype == Precision::F32 {
            qk.scores
        } else {
            let mut scores = self.round(&qk.dots)?;
            let scale = 1.0 / (d as f32).sqrt();
            for score in &mut scores {
                *score = self.dtype.round(*score * scale)?;
            }
            scores
        };
        if let Some(t) = trace.as_deref_mut() {
            t.observe(layer, "attention_scores", &scores)?;
        }
        let prob = crate::source_attention_softmax(AttentionSoftmaxRegion {
            source_identity: self.source_identity(),
            operation: "qwen.original.full.softmax",
            scores: &scores,
            heads: qheads,
            width: keys.len(),
        })?;
        let probabilities = self.round(&prob.probabilities)?;
        if let Some(t) = trace.as_deref_mut() {
            t.observe(layer, "attention_probs", &probabilities)?;
        }
        let padded = keys
            .len()
            .checked_add(31)
            .ok_or_else(|| Error::Limit("Qwen padded KV prefix overflow".into()))?
            / 32
            * 32;
        let attended = crate::source_attention_value(AttentionValueRegion {
            source_identity: self.source_identity(),
            operation: "qwen.original.full.value",
            probabilities: &probabilities,
            values,
            head_width: d,
            query_heads: qheads,
            kv_heads,
            padded_tokens: padded,
        })?;
        let attended = self.round(&attended)?;
        if let Some(t) = trace {
            t.observe(layer, "attention_value", &attended)?;
        }
        let gated = if !input.gates.is_empty() {
            self.round(&crate::source_binary(BinaryRegion {
                source_identity: self.source_identity(),
                operation: "qwen.original.full.gated",
                kind: BinaryOperation::SigmoidGate,
                left: &attended,
                right: &input.gates,
            })?)?
        } else {
            attended
        };
        Ok(gated)
    }

    fn full_attention_geometry(&self, position: usize) -> Result<FullAttentionGeometry> {
        let cfg = self.config();
        let geo = cfg.geometry();
        let query_heads = usize::try_from(geo.num_attention_heads)
            .map_err(|_| Error::Limit("Qwen query head count".into()))?;
        let kv_heads = usize::try_from(geo.num_key_value_heads)
            .map_err(|_| Error::Limit("Qwen KV head count".into()))?;
        let width = usize::try_from(geo.head_dim)
            .map_err(|_| Error::Limit("Qwen source head width".into()))?;
        let theta = cfg.rope_theta() as f32;
        let rotary = cfg.rotary_dimensions() as usize;
        if position >= self.context_limit() as usize
            || query_heads == 0
            || kv_heads == 0
            || !query_heads.is_multiple_of(kv_heads)
            || rotary == 0
            || rotary > width
            || !rotary.is_multiple_of(2)
            || !theta.is_finite()
            || theta <= 0.0
        {
            return Err(Error::Malformed(
                "Qwen original attention/RoPE geometry".into(),
            ));
        }
        Ok(FullAttentionGeometry {
            query_heads,
            kv_heads,
            width,
            rotary,
            theta,
        })
    }

    fn full_attention_kv<const ROWS: usize>(
        &self,
        prefix: &str,
        normalized: &[f32],
        geometry: &FullAttentionGeometry,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let key = self.project_rows::<ROWS>(&format!("{prefix}.k_proj.weight"), normalized)?;
        let value = self.project_rows::<ROWS>(&format!("{prefix}.v_proj.weight"), normalized)?;
        let heads = ROWS * geometry.kv_heads;
        if heads.checked_mul(geometry.width) != Some(key.len()) || key.len() != value.len() {
            return Err(Error::Malformed("Qwen original projected KV width".into()));
        }
        let key = self.source_norm(&key, &format!("{prefix}.k_norm.weight"), heads)?;
        Ok((key, value))
    }

    /// The last layer's causal state depends only on the new K/V slab.
    pub(super) fn propose_kv_row(
        &self,
        layer: usize,
        input: &[f32],
        position: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let prefix = self.layer(layer, LayerKind::FullAttention)?;
        self.kv_row_at(&prefix, input, position)
    }

    fn kv_row_at(
        &self,
        prefix: &str,
        input: &[f32],
        position: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let geometry = self.full_attention_geometry(position)?;
        self.hidden(input)?;
        let normalized = self.source_norm(input, &format!("{prefix}.input_layernorm.weight"), 1)?;
        let (mut key, value) =
            self.full_attention_kv::<1>(&format!("{prefix}.self_attn"), &normalized, &geometry)?;
        if self.dtype == Precision::DynamicFp8Diagnostic {
            let key = attention::rotary_bf16(
                &key,
                geometry.width,
                geometry.rotary,
                geometry.theta,
                position,
                None,
            )?;
            return Ok((key, value));
        }
        let scale = geometry.theta_scale();
        if !scale.is_finite() || scale <= 0.0 || scale > 1.0 {
            return Err(Error::Malformed("Qwen original rotary scale".into()));
        }
        for head in key.chunks_exact_mut(geometry.width) {
            crate::source_rope_head(head, position, geometry.rotary, scale);
        }
        Ok((self.round(&key)?, self.round(&value)?))
    }

    pub(super) fn mtp_enabled(&self) -> bool {
        self.cpu.has_mtp()
    }

    fn mtp_input(&self, tap: &[f32], token: u32) -> Result<Vec<f32>> {
        self.hidden(tap)?;
        let embed = self.embed_token(token)?;
        let mut input = self.source_norm(&embed, "mtp.pre_fc_norm_embedding.weight", 1)?;
        input.extend(self.source_norm(tap, "mtp.pre_fc_norm_hidden.weight", 1)?);
        self.project("mtp.fc.weight", &input)
    }

    pub(super) fn mtp_kv_row(
        &self,
        tap: &[f32],
        token: u32,
        position: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.kv_row_at("mtp.layers.0", &self.mtp_input(tap, token)?, position)
    }

    pub(super) fn mtp_readout(
        &self,
        tap: &[f32],
        token: u32,
        position: usize,
        prior: &[f32],
    ) -> Result<Vec<f32>> {
        let layer = self.geometry().layers.len();
        let prefix = "mtp.layers.0";
        let input = self.mtp_input(tap, token)?;
        let [row] =
            self.full_attention_inputs_at(layer, prefix, [&input], position, None, || Ok(()))?;
        let width = row.key.len();
        if width.checked_mul(2).and_then(|n| n.checked_mul(position)) != Some(prior.len()) {
            return Err(Error::State("Qwen MTP causal prefix extent".into()));
        }
        let (mut keys, mut values) = history_views(prior, width, position + 1);
        keys.push(&row.key);
        values.push(&row.value);
        let attention =
            self.full_attention_readout(layer, &row, Bf16Prefix::default(), &keys, &values, None)?;
        let residual = self.residual_add(&input, &attention)?;
        let [residual] = self.ffn_at(layer, prefix, [&residual], None)?;
        let norm = self.source_norm(&residual, "mtp.norm.weight", 1)?;
        self.head_logits::<1>(&norm)
    }

    fn source_norm(&self, input: &[f32], name: &str, heads: usize) -> Result<Vec<f32>> {
        if self.dtype == Precision::DynamicFp8Diagnostic {
            let weight = self.cpu.binding().text_tensor(name)?;
            let width = input
                .len()
                .checked_div(heads)
                .ok_or_else(|| Error::Malformed("Qwen norm head count".into()))?;
            return Ok(
                zerogravity_cpu::numerics::torch_cpu::norm::zero_centered_rms(
                    self.source_identity(),
                    weight,
                    input,
                    width,
                )?
                .into_output_bf16(),
            );
        }
        let gamma = self.cpu.vector(name)?;
        if heads == 1 {
            self.zero_centered_norm(input, &gamma)
        } else {
            self.dtype
                .zero_centered_head_rms(input, &gamma, heads, self.eps()?)
        }
    }
    pub(super) fn gdn_prefix_lengths(&self, layer: usize) -> Result<(usize, usize)> {
        self.layer(layer, LayerKind::LinearAttention)?;
        let cfg = self.cpu.binding().config();
        let g = cfg.geometry();
        let nk = usize::try_from(g.recurrent_key_heads.unwrap_or(0))
            .map_err(|_| Error::Limit("original GDN key heads".into()))?;
        let nv = usize::try_from(g.recurrent_value_heads.unwrap_or(0))
            .map_err(|_| Error::Limit("original GDN value heads".into()))?;
        let kd = cfg.linear_key_head_dim() as usize;
        let vd = cfg.linear_value_head_dim() as usize;
        if nk == 0
            || nv == 0
            || kd == 0
            || kd != vd
            || !nv.is_multiple_of(nk)
            || cfg.linear_conv_kernel_dim() != 4
        {
            return Err(Error::Unsupported(
                "unsupported original GDN source state shape".into(),
            ));
        }
        let qkv = nk
            .checked_mul(kd)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| nv.checked_mul(vd).and_then(|v| n.checked_add(v)))
            .ok_or_else(|| Error::Limit("original GDN conv capacity".into()))?;
        let recurrent = nv
            .checked_mul(kd)
            .and_then(|n| n.checked_mul(vd))
            .ok_or_else(|| Error::Limit("original GDN recurrent capacity".into()))?;
        if recurrent
            .checked_mul(4)
            .is_none_or(|n| n > 64 * 1024 * 1024)
            || qkv.checked_mul(3).is_none_or(|n| n > 16 * 1024 * 1024)
        {
            return Err(Error::Limit(
                "original GDN diagnostic state capacity".into(),
            ));
        }
        Ok((qkv * 3, recurrent))
    }

    /// Mint an isolated zero-initialized original GDN proposal for one
    /// specific bound model source/layer; NEVER a committed SessionRoot.
    pub fn empty_gdn_prefix(&self, layer: usize) -> Result<GdnPrefix> {
        let (conv, recurrent) = self.gdn_prefix_lengths(layer)?;
        Ok(GdnPrefix {
            source: self.source_identity(),
            layer,
            position: 0,
            convolution: Arc::new(vec![0.0; conv]),
            recurrent: Arc::new(vec![0.0; recurrent]),
        })
    }

    /// GDN preliminary key replication and causal conv are completed
    /// using the same original GGUF Qwen CPU primitives. The separate
    /// recurrent/normalization proposal is returned, never published.
    pub fn propose_gdn(
        &self,
        layer: usize,
        input: &[f32],
        previous: &GdnPrefix,
    ) -> Result<GdnProposal> {
        if previous.source != self.source_identity() || previous.layer != layer {
            return Err(Error::State("foreign original GDN state prefix".into()));
        }
        self.propose_gdn_rows(
            layer,
            [input],
            previous.history(),
            None,
            || Ok(()),
            |_, _| Ok(()),
        )
    }

    /// Share projections around the recurrence, never across its state updates.
    pub(super) fn propose_gdn_rows<const ROWS: usize>(
        &self,
        layer: usize,
        input: [&[f32]; ROWS],
        previous: GdnHistory<'_>,
        mut trace: Option<&mut TraceRecorder>,
        check_cancelled: impl Fn() -> Result<()>,
        mut intermediate: impl FnMut(usize, &GdnPrefix) -> Result<()>,
    ) -> Result<GdnProposal> {
        let prefix = self.layer(layer, LayerKind::LinearAttention)?;
        let [first, rest @ ..] = input.as_slice() else {
            return Err(Error::Malformed("Qwen GDN needs input rows".into()));
        };
        self.hidden(first)?;
        let limit = self.context_limit() as usize;
        if previous
            .position
            .checked_add(ROWS)
            .is_none_or(|end| end > limit)
        {
            return Err(Error::State(
                "foreign or exhausted original GDN state prefix".into(),
            ));
        }
        let cfg = self.cpu.binding().config();
        let g = cfg.geometry();
        let nk = usize::try_from(g.recurrent_key_heads.unwrap_or(0))
            .map_err(|_| Error::Limit("Qwen recurrent key heads".into()))?;
        let nv = usize::try_from(g.recurrent_value_heads.unwrap_or(0))
            .map_err(|_| Error::Limit("Qwen recurrent value heads".into()))?;
        let kd = cfg.linear_key_head_dim() as usize;
        let vd = cfg.linear_value_head_dim() as usize;
        let kernel = cfg.linear_conv_kernel_dim() as usize;
        // The presently qualified original scalar recurrence assumes equal
        // per-head K/V widths and a four-element depthwise source conv.
        // Other source variants must add a qualified specialized operator.
        if nk == 0 || nv == 0 || kd == 0 || !nv.is_multiple_of(nk) || kd != vd || kernel != 4 {
            return Err(Error::Unsupported(
                "Qwen original GDN requires qualified 4-tap equal K/V width".into(),
            ));
        }
        let ktotal = nk
            .checked_mul(kd)
            .ok_or_else(|| Error::Limit("GDN K dim".into()))?;
        let vtotal = nv
            .checked_mul(vd)
            .ok_or_else(|| Error::Limit("GDN V dim".into()))?;
        let qkv = ktotal
            .checked_mul(2)
            .and_then(|x| x.checked_add(vtotal))
            .ok_or_else(|| Error::Limit("GDN projection width".into()))?;
        let expected_conv = qkv
            .checked_mul(3)
            .ok_or_else(|| Error::Limit("GDN conv history".into()))?;
        let expected_recurrent = nv
            .checked_mul(kd)
            .and_then(|x| x.checked_mul(vd))
            .ok_or_else(|| Error::Limit("GDN recurrent count".into()))?;
        let validate_state = |state: GdnHistory<'_>| {
            if expected_recurrent
                .checked_mul(std::mem::size_of::<f32>())
                .is_none_or(|bytes| bytes > 64 * 1024 * 1024)
                || state.convolution.len() != expected_conv
                || state.recurrent.len() != expected_recurrent
                || !all_finite_f32(state.convolution)
                || !all_finite_f32(state.recurrent)
            {
                return Err(Error::Malformed(
                    "GDN private proposed state geometry".into(),
                ));
            }
            Ok(())
        };
        validate_state(previous)?;
        let mut normalized = self.residual_norm(layer, LayerKind::LinearAttention, first)?;
        for row in rest {
            normalized.extend(self.residual_norm(layer, LayerKind::LinearAttention, row)?);
        }
        if let Some(t) = trace.as_deref_mut() {
            t.observe(layer, "attention_input_norm", &normalized)?;
        }
        let p = format!("{prefix}.linear_attn");
        let project =
            |role, input: &[f32]| self.project_rows::<ROWS>(&format!("{p}.{role}.weight"), input);
        let raw = project("in_proj_qkv", &normalized)?;
        let z = project("in_proj_z", &normalized)?;
        let alpha = project("in_proj_a", &normalized)?;
        let beta = project("in_proj_b", &normalized)?;
        drop(normalized);
        if let Some(t) = trace.as_deref_mut() {
            t.observe(layer, "gdn_qkv", &raw)?;
        }
        if qkv.checked_mul(ROWS) != Some(raw.len())
            || vtotal.checked_mul(ROWS) != Some(z.len())
            || nv.checked_mul(ROWS) != Some(alpha.len())
            || alpha.len() != beta.len()
        {
            return Err(Error::Malformed(
                "GDN original source projection width".into(),
            ));
        }
        // Decode immutable parameters once for the whole causal window.
        // Dynamic FP8 takes the original tensors directly instead.
        let params = if self.dtype == Precision::DynamicFp8Diagnostic {
            None
        } else {
            let weights = self
                .cpu
                .binding()
                .text_tensor(&format!("{p}.conv1d.weight"))?;
            let conv_weight_len = qkv
                .checked_mul(kernel)
                .ok_or_else(|| Error::Limit("Qwen GDN conv source size".into()))?;
            Some((
                zerogravity_artifacts::codecs::dequantize(
                    weights.kind,
                    weights.packed_bytes,
                    conv_weight_len,
                )?,
                self.cpu.vector(&format!("{p}.A_log"))?,
                self.cpu.vector(&format!("{p}.dt_bias"))?,
                self.cpu.vector(&format!("{p}.norm.weight"))?,
                vec![1.0 / (kd as f32).sqrt(); kd],
            ))
        };
        let step = |raw: &[f32],
                    z: &[f32],
                    alpha: &[f32],
                    beta: &[f32],
                    advanced: Option<GdnPrefix>,
                    mut trace: Option<&mut TraceRecorder>| {
            let Some((conv_weights, a_log, dt, norm, l2_gamma)) = &params else {
                let previous = advanced.as_ref().map_or(previous, GdnPrefix::history);
                use zerogravity_core::accelerator::program::{
                    StandaloneExpProfile, TorchCpuGdnPhase,
                };
                use zerogravity_cpu::numerics::torch_cpu::gdn::{self, GdnInputs, GdnParameters};
                let name = format!("{p}.conv1d.weight");
                let source = self.cpu.binding();
                let done = gdn::step_observed_with_exp_profile(
                    GdnInputs {
                        source: self.source_identity(),
                        key_heads: nk,
                        value_heads: nv,
                        qkv: raw,
                        gate: z,
                        alpha,
                        beta,
                        history: previous.convolution,
                        state: previous.recurrent,
                        phase: if previous.position == 0 {
                            TorchCpuGdnPhase::InitialOne
                        } else {
                            TorchCpuGdnPhase::CachedOne
                        },
                    },
                    GdnParameters {
                        convolution: source.text_tensor(&name)?,
                        convolution_name: &name,
                        a_log: source.text_tensor(&format!("{p}.A_log"))?,
                        dt_bias: source.text_tensor(&format!("{p}.dt_bias"))?,
                        norm: source.text_tensor(&format!("{p}.norm.weight"))?,
                    },
                    StandaloneExpProfile::MklExHaSse2HaFtzOffNormalV1,
                    None,
                )?;
                return Ok((done.gated, done.history, done.state));
            };
            // Only recycle a private bank after its intermediate root was
            // staged. The published predecessor and retained prefixes stay immutable.
            let (mut next_conv, mut next_state) = match advanced {
                Some(prefix) => (
                    Arc::unwrap_or_clone(prefix.convolution),
                    Arc::unwrap_or_clone(prefix.recurrent),
                ),
                None => (previous.convolution.to_vec(), previous.recurrent.to_vec()),
            };
            let mut raw_conv = vec![0.0; qkv];
            zerogravity_cpu::ops::gdn_conv_step(raw, conv_weights, &mut next_conv, &mut raw_conv)?;
            // Original causal conv and SiLU each produce the input dtype.
            let conv = self.round(&raw_conv)?;
            let mixed: Vec<f32> = conv
                .into_iter()
                .map(|v| self.dtype.round(zerogravity_cpu::ops::silu(v)))
                .collect::<Result<_>>()?;
            if let Some(t) = trace.as_deref_mut() {
                t.observe(layer, "gdn_conv_silu", &mixed)?;
            }
            if mixed.iter().any(|v| !v.is_finite()) {
                return Err(Error::Malformed(
                    "nonfinite original GDN convolution activation".into(),
                ));
            }
            let q = repeat_qk_to_value_heads(&mixed[..ktotal], nk, nv, kd)?;
            let key = repeat_qk_to_value_heads(&mixed[ktotal..2 * ktotal], nk, nv, kd)?;
            let v = &mixed[2 * ktotal..];
            let q = crate::source_grouped_rms_normalize(&q, l2_gamma, nv, 1e-6 / kd as f32)?;
            let key = crate::source_grouped_rms_normalize(&key, l2_gamma, nv, 1e-6 / kd as f32)?;
            let mut ready = gdn_coefficients(self.source_identity(), alpha, beta, dt, a_log, kd)?;
            // Upstream beta=b.sigmoid() retains input BF16 dtype.
            // Decay and softplus remain FP32, recurrent state stays FP32.
            for coefficient in &mut ready.coefficients {
                coefficient.beta = self.dtype.round(coefficient.beta)?;
            }
            let mut core = vec![0.0; vtotal];
            let heads = zerogravity_cpu::ops::GdnRecurrentHeads::new(
                kd,
                &q,
                &key,
                v,
                &ready.coefficients,
                &mut next_state,
            )?;
            if ROWS > 1 {
                heads.par_step(&mut core)?;
            } else {
                heads.step(&mut core)?;
            }
            // FLA recurrent accumulator remains FP32; only its core output
            // returns in the original query dtype. GDN gated RMS then casts
            // norm before raw learned weight, applies SiLU(gate.float()),
            // and returns input dtype. Never cast/rewrite recurrent state.
            if cfg.gdn_output_gate() != GdnOutputGate::Silu {
                return Err(Error::Unsupported(
                    "diagnostic gated RMS requires source-qualified GDN SiLU gate".into(),
                ));
            }
            let core = self.dtype.recurrent_output(&core)?;
            if let Some(t) = trace {
                t.observe(layer, "gdn_recurrent_fp32", &next_state)?;
            }
            let fused =
                self.dtype
                    .gated_rms(self.source_identity(), &core, z, norm, nv, self.eps()?)?;
            Ok::<_, Error>((fused, next_conv, next_state))
        };
        let mut advanced = None;
        let mut projected_input = Vec::new();
        let inputs = raw
            .chunks_exact(qkv)
            .zip(z.chunks_exact(vtotal))
            .zip(alpha.chunks_exact(nv))
            .zip(beta.chunks_exact(nv));
        for (i, (((raw, z), alpha), beta)) in inputs.enumerate() {
            if let Some(prefix) = &advanced {
                check_cancelled()?;
                validate_state(GdnPrefix::history(prefix))?;
                intermediate(i - 1, prefix)?;
            }
            let (fused, convolution, recurrent) =
                step(raw, z, alpha, beta, advanced, trace.as_deref_mut())?;
            if i == 0 {
                projected_input = fused;
            } else {
                projected_input.extend(fused);
            }
            advanced = Some(GdnPrefix {
                source: self.source_identity(),
                layer,
                position: previous.position + i + 1,
                convolution: Arc::new(convolution),
                recurrent: Arc::new(recurrent),
            });
        }
        let output = project("out_proj", &projected_input)?;
        if first.len().checked_mul(ROWS) != Some(output.len()) || !all_finite_f32(&output) {
            return Err(Error::Malformed(
                "invalid Qwen original GDN projection output".into(),
            ));
        }
        Ok(GdnProposal {
            output,
            next: advanced.expect("nonempty GDN rows"),
            key_heads: nk,
            value_heads: nv,
        })
    }
}
