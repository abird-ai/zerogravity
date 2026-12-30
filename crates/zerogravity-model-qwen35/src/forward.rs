//! Single Qwen forward schedule over host values or recorded values.
//! No backend owns a copied Qwen token/layer loop.

use super::{LoadedQwenModel, layer_tensor};
use crate::accelerator::program::{
    AttentionGeometry, ConvDomain, ForwardInputs, ForwardPlan, KvDomain, MathematicalBackend,
    PlanBuilder, RecurrentDomain, RopeGeometry, SourceParameter, SourceVector, StateSlot,
    TensorView, ZeroCenteredRmsContract,
};
use crate::config::LayerKind;
use crate::operator_slice::OperatorSliceSource;
use crate::operator_slice::attention::{AttentionProjectionValues, AttentionRoles};
use crate::source::binding::{QwenMatrixRole, QwenParameterRole};
use crate::{Error, Result};
use zerogravity_core::optimization::{CausalTail, OutputRows};

/// One family-neutral Qwen **layer traversal** shared by the existing
/// GGUF CPU/recorded MathematicalBackend and source-verified original HF
/// analytical execution. Layer mathematics remain profile-specific; this
/// iterator never allocates a session, buffers a model or publishes a root.
pub fn run_layer_sequence<V>(
    layers: &[LayerKind],
    mut residual: V,
    mut evaluate_layer: impl FnMut(usize, LayerKind, V) -> Result<V>,
) -> Result<V> {
    if layers.is_empty() || layers.len() > 4096 {
        return Err(Error::Limit(
            "Qwen layer schedule exceeds qualified bounds".into(),
        ));
    }
    for (index, &kind) in layers.iter().enumerate() {
        residual = evaluate_layer(index, kind, residual)?;
    }
    Ok(residual)
}

fn vector<'a>(model: &LoadedQwenModel, name: &'a str, values: &'a [f32]) -> SourceVector<'a> {
    SourceVector {
        source: model.source_identity(),
        name,
        values,
    }
}
fn project<B: MathematicalBackend>(
    model: &impl OperatorSliceSource,
    math: &mut B,
    role: QwenMatrixRole,
    input: &B::Value,
) -> Result<B::Value> {
    if let Some(projection) = model.scaled_projection_descriptor(role)? {
        return math.project_gguf_scaled(projection, input);
    }
    math.project_profiled(
        model.matrix_descriptor(role)?,
        input,
        model.projection_contract(),
    )
}

#[cfg(all(feature = "source-binding", target_os = "linux"))]
pub(crate) fn pure_projection_slice<B: MathematicalBackend>(
    source: &impl OperatorSliceSource,
    math: &mut B,
    role: QwenMatrixRole,
    input: &B::Value,
) -> Result<B::Value> {
    use crate::accelerator::program::{ActivationPrecision, NumericalProfile};
    let tensor = source.matrix_descriptor(role)?;
    if source.program_numerical_profile() != NumericalProfile::TorchCpuAvx2Bf16MixedV1
        || math.precision(input) != ActivationPrecision::Bf16WidenedF32
        || math.elements(input) != tensor.columns
    {
        return Err(Error::State(
            "pure projection source profile/input geometry".into(),
        ));
    }
    let rows = tensor.rows;
    let output = math.project_profiled(tensor, input, source.projection_contract())?;
    if math.elements(&output) != rows
        || math.precision(&output) != ActivationPrecision::Bf16WidenedF32
    {
        return Err(Error::State("pure projection complete typed output".into()));
    }
    Ok(output)
}

#[cfg(all(feature = "source-binding", target_os = "linux"))]
pub(crate) fn pure_zero_centered_rms_slice<B: MathematicalBackend>(
    source: &impl OperatorSliceSource,
    math: &mut B,
    role: QwenParameterRole,
    input: &B::Value,
) -> Result<B::Value> {
    use crate::accelerator::program::{ActivationPrecision, NumericalProfile};
    if source.program_numerical_profile() != NumericalProfile::TorchCpuAvx2Bf16MixedV1
        || source.rms_epsilon().to_bits() != 1e-6f32.to_bits()
        || math.precision(input) != ActivationPrecision::Bf16WidenedF32
    {
        return Err(Error::State(
            "pure zero-centered RMS source profile/precision".into(),
        ));
    }
    let elements = math.elements(input);
    let hidden = usize::try_from(source.geometry().hidden_size)
        .map_err(|_| Error::Limit("pure zero-centered RMS hidden width".into()))?;
    if elements != hidden {
        return Err(Error::Malformed(
            "pure zero-centered RMS exact hidden input".into(),
        ));
    }
    let output = math.zero_centered_rms_profiled(
        source.parameter_descriptor(role)?,
        input,
        ZeroCenteredRmsContract::TorchCpuBf16Avx2,
    )?;
    if math.elements(&output) != elements
        || math.precision(&output) != ActivationPrecision::Bf16WidenedF32
    {
        return Err(Error::State(
            "pure zero-centered RMS complete typed output".into(),
        ));
    }
    Ok(output)
}

/// Final decoder FFN and complete head on the caller's post-attention value.
/// Same backend/schedule; no layer traversal, state issuer or hidden producer.
#[cfg(all(feature = "source-binding", target_os = "linux"))]
pub(crate) fn output_tail_slice<B: MathematicalBackend>(
    source: &crate::source::binding::OriginalWindowOperators,
    math: &mut B,
    input: &B::Value,
) -> Result<crate::operator_slice::output_tail::OutputTailValues<B::Value>> {
    use crate::operator_slice::output_tail::OutputTailValues;
    let layer = source.output_tail_layer()?;
    let SourceFfnValues {
        normalized_ffn,
        gate,
        up,
        gated,
        branch,
        residual,
    } = source_ffn_layer(source, math, layer, input)?;
    let normalized =
        pure_zero_centered_rms_slice(source, math, QwenParameterRole::FinalNorm, &residual)?;
    let logits = pure_projection_slice(source, math, QwenMatrixRole::Output, &normalized)?;
    Ok(OutputTailValues {
        normalized_ffn,
        gate,
        up,
        gated,
        branch,
        residual,
        normalized,
        logits,
    })
}
#[cfg(all(feature = "source-binding", target_os = "linux"))]
struct SourceFfnValues<V> {
    normalized_ffn: V,
    gate: V,
    up: V,
    gated: V,
    branch: V,
    residual: V,
}
#[cfg(all(feature = "source-binding", target_os = "linux"))]
fn source_ffn_layer<B: MathematicalBackend>(
    source: &crate::source::binding::OriginalWindowOperators,
    math: &mut B,
    layer: usize,
    input: &B::Value,
) -> Result<SourceFfnValues<B::Value>> {
    let normalized_ffn =
        pure_zero_centered_rms_slice(source, math, QwenParameterRole::FfnNorm(layer), input)?;
    let gate = pure_projection_slice(
        source,
        math,
        QwenMatrixRole::FfnGate(layer),
        &normalized_ffn,
    )?;
    let up = pure_projection_slice(source, math, QwenMatrixRole::FfnUp(layer), &normalized_ffn)?;
    let gated = math.torch_cpu_bf16_silu_mul("original.output_tail.silu_mul", &gate, &up)?;
    let branch = pure_projection_slice(source, math, QwenMatrixRole::FfnDown(layer), &gated)?;
    let residual = math.torch_cpu_bf16_add("original.output_tail.residual", input, &branch)?;
    Ok(SourceFfnValues {
        normalized_ffn,
        gate,
        up,
        gated,
        branch,
        residual,
    })
}

#[cfg(all(feature = "source-binding", target_os = "linux", feature = "cpu"))]
mod window_rows;
#[cfg(all(feature = "source-binding", target_os = "linux", feature = "cpu"))]
pub(crate) use window_rows::window_source_prompt;

/// One original family traversal; state producers belong to the backend.
#[cfg(all(feature = "source-binding", target_os = "linux"))]
pub(crate) fn window_source_token<B: MathematicalBackend>(
    source: &crate::source::binding::OriginalWindowOperators,
    math: &mut B,
    states: &mut [crate::source::binding::SourceLayerState<B::Value>],
    token: B::Index,
    step: crate::source::binding::SourceStep,
    observer: impl crate::source::binding::SourceObserver<B::Value>,
) -> Result<B::Value> {
    let (layers, mut adapter) = source_decoder(source, math, states, step, 1, observer)?;
    adapter.token = Some(token);
    crate::hybrid_decoder::compose(layers, &mut adapter)
}

#[cfg(all(feature = "source-binding", target_os = "linux"))]
fn source_decoder<'a, B: MathematicalBackend, O>(
    source: &'a crate::source::binding::OriginalWindowOperators,
    math: &'a mut B,
    states: &'a mut [crate::source::binding::SourceLayerState<B::Value>],
    step: crate::source::binding::SourceStep,
    rows: usize,
    observer: O,
) -> Result<(&'a [LayerKind], SourceDecoder<'a, B, O>)> {
    if rows > step.capacity.saturating_sub(step.position)
        || step.capacity as u64 > source.geometry().max_position_embeddings
        || states.len() != source.geometry().layers.len()
    {
        return Err(Error::State("source actual state/position".into()));
    }
    if step.logits && step.layers != source.geometry().layers.len() {
        return Err(Error::State("source vocabulary requires all layers".into()));
    }
    let layers = source
        .geometry()
        .layers
        .get(..step.layers)
        .filter(|layers| !layers.is_empty())
        .ok_or_else(|| Error::State("source layer extent".into()))?;
    let adapter = SourceDecoder {
        source,
        math,
        states,
        token: None,
        position: step.position,
        observer,
        logits: step.logits,
        evolved: None,
    };
    Ok((layers, adapter))
}

/// One final source-bound attention block followed by the existing output tail.
/// KV is an explicit immutable diagnostic prefix, never an engine StateRoot.
#[cfg(all(feature = "source-binding", target_os = "linux", feature = "cpu"))]
pub(crate) fn attention_output_tail_slice<B: MathematicalBackend>(
    source: &crate::source::binding::OriginalWindowOperators,
    math: &mut B,
    input: &B::Value,
    prior: Option<(&B::Value, &B::Value)>,
    position: usize,
) -> Result<crate::operator_slice::attention_tail::AttentionTailValues<B::Value>> {
    use crate::accelerator::program::TorchCpuAttentionInputs;
    use crate::operator_slice::attention_tail::AttentionTailValues;
    let s = source.attention_tail_spec()?;
    let normalized_input =
        pure_zero_centered_rms_slice(source, math, QwenParameterRole::InputNorm(s.layer), input)?;
    let projections = attention_projection_norm_slice(source, math, s.layer, &normalized_input)?;
    let attention = math.torch_cpu_bf16_attention(
        "original.final_attention",
        TorchCpuAttentionInputs {
            query: &projections.normalized_query,
            key: &projections.normalized_key,
            value: &projections.value_projection,
            gate: &projections.gate,
            prior,
            geometry: s.geometry,
            position,
        },
    )?;
    let branch = pure_projection_slice(
        source,
        math,
        QwenMatrixRole::AttentionOutput(s.layer),
        &attention.gated,
    )?;
    let residual = math.torch_cpu_bf16_add("original.final_attention.residual", input, &branch)?;
    let tail = output_tail_slice(source, math, &residual)?;
    Ok(AttentionTailValues {
        normalized_input,
        projections,
        attention,
        branch,
        residual,
        tail,
    })
}

/// Pure fragment of this same source-role schedule. It never touches state,
/// normalizes a hidden activation or represents a complete Qwen layer/token.
pub(crate) fn embedding_projection_slice<B: MathematicalBackend>(
    model: &impl OperatorSliceSource,
    math: &mut B,
    token: B::Index,
    role: QwenMatrixRole,
) -> Result<(B::Value, B::Value)> {
    let expected = match model.program_numerical_profile() {
        crate::accelerator::program::NumericalProfile::GgufReferenceV1 => {
            crate::accelerator::program::ActivationPrecision::F32
        }
        crate::accelerator::program::NumericalProfile::TorchCpuAvx2Bf16MixedV1 => {
            crate::accelerator::program::ActivationPrecision::Bf16WidenedF32
        }
        crate::accelerator::program::NumericalProfile::CudaSm86Bf16ReferenceV1 => {
            return Err(Error::Unsupported(
                "existing embedding/projection slice has no vLLM CUDA contract".into(),
            ));
        }
        crate::accelerator::program::NumericalProfile::AnalyticF32TextV1 => {
            return Err(Error::Unsupported(
                "Qwen slice has no analytic F32 text contract".into(),
            ));
        }
        crate::accelerator::program::NumericalProfile::HipRocBlasBf16MixedV1
        | crate::accelerator::program::NumericalProfile::HipRocBlasBf16MixedV2 => {
            return Err(Error::Unsupported(
                "Qwen CPU slice has no native HIP GEMM contract".into(),
            ));
        }
        crate::accelerator::program::NumericalProfile::DirectGammaBf16TextCandidateV1 => {
            return Err(Error::Unsupported(
                "Qwen slice has no Gemma BF16 text contract".into(),
            ));
        }
    };
    let embedding = math.embed_profiled(
        model.matrix_descriptor(QwenMatrixRole::Embedding)?,
        token,
        model.embedding_contract(),
    )?;
    let projected = project(model, math, role, &embedding)?;

    if math.precision(&embedding) != expected || math.precision(&projected) != expected {
        return Err(Error::State(
            "source operator slice activation precision".into(),
        ));
    }
    Ok((embedding, projected))
}
/// Pure original layer0 input prefix through this same backend/schedule seam.
/// No layer loop, cache proposal, token advance or full-HF execution admission.
pub(crate) fn embedding_input_norm_projection_slice<B: MathematicalBackend>(
    model: &impl OperatorSliceSource,
    math: &mut B,
    token: B::Index,
) -> Result<(B::Value, B::Value, B::Value)> {
    use crate::accelerator::program::{ActivationPrecision, NumericalProfile};
    if model.program_numerical_profile() != NumericalProfile::TorchCpuAvx2Bf16MixedV1
        || model.rms_epsilon().to_bits() != 1e-6f32.to_bits()
    {
        return Err(Error::Unsupported(
            "original zero-centered RMS slice profile/epsilon".into(),
        ));
    }
    let embedding = math.embed_profiled(
        model.matrix_descriptor(QwenMatrixRole::Embedding)?,
        token,
        model.embedding_contract(),
    )?;
    let normalized = math.zero_centered_rms_profiled(
        model.parameter_descriptor(QwenParameterRole::InputNorm(0))?,
        &embedding,
        ZeroCenteredRmsContract::TorchCpuBf16Avx2,
    )?;
    let projected = project(model, math, QwenMatrixRole::GdnQkv(0), &normalized)?;
    if [&embedding, &normalized, &projected]
        .iter()
        .any(|value| math.precision(value) != ActivationPrecision::Bf16WidenedF32)
    {
        return Err(Error::State(
            "zero-centered RMS slice activation precision".into(),
        ));
    }
    Ok((embedding, normalized, projected))
}

/// Pure prefix of the existing attention role schedule, before rotary/state.
pub(crate) fn attention_projection_norm_slice<B: MathematicalBackend>(
    model: &impl OperatorSliceSource,
    math: &mut B,
    layer: usize,
    input: &B::Value,
) -> Result<crate::operator_slice::attention::AttentionProjectionValues<B::Value>> {
    use crate::accelerator::program::ActivationPrecision;
    let roles = crate::operator_slice::attention::attention_roles(model, layer)?;
    if math.elements(input) != roles.hidden
        || math.precision(input) != ActivationPrecision::Bf16WidenedF32
    {
        return Err(Error::Malformed(
            "attention slice typed full hidden input".into(),
        ));
    }
    let heads = attention_heads(&roles);
    let query_gate_projection =
        math.project_profiled(roles.query, input, model.projection_contract())?;
    let key_projection = math.project_profiled(roles.key, input, model.projection_contract())?;
    let value_projection =
        math.project_profiled(roles.value, input, model.projection_contract())?;
    attention_head_norm(
        math,
        heads,
        [roles.query_norm, roles.key_norm],
        [query_gate_projection, key_projection, value_projection],
    )
}

fn attention_heads(roles: &AttentionRoles) -> AttentionGeometry {
    AttentionGeometry {
        query_heads: roles.query_heads,
        kv_heads: roles.kv_heads,
        width: roles.width,
    }
}

fn attention_head_norm<B: MathematicalBackend>(
    math: &mut B,
    roles: AttentionGeometry,
    [query_norm, key_norm]: [SourceParameter; 2],
    [query_gate_projection, key_projection, value_projection]: [B::Value; 3],
) -> Result<AttentionProjectionValues<B::Value>> {
    use crate::accelerator::program::ActivationPrecision;
    for (value, elements) in [
        (&query_gate_projection, roles.query_heads * roles.width * 2),
        (&key_projection, roles.kv_heads * roles.width),
        (&value_projection, roles.kv_heads * roles.width),
    ] {
        expect_elements(math, value, elements, "attention slice projected geometry")?;
    }
    let query_view = math.view(
        &query_gate_projection,
        TensorView {
            offset: 0,
            rows: roles.query_heads,
            width: roles.width,
            row_stride: roles.width * 2,
        },
    )?;
    let query = math.contiguous(&query_view)?;
    let gate_view = math.view(
        &query_gate_projection,
        TensorView {
            offset: roles.width,
            rows: roles.query_heads,
            width: roles.width,
            row_stride: roles.width * 2,
        },
    )?;
    let gate = math.contiguous(&gate_view)?;
    let normalized_query = math.zero_centered_rms_profiled(
        query_norm,
        &query,
        ZeroCenteredRmsContract::TorchCpuBf16Avx2,
    )?;
    let normalized_key = math.zero_centered_rms_profiled(
        key_norm,
        &key_projection,
        ZeroCenteredRmsContract::TorchCpuBf16Avx2,
    )?;
    if [
        &query_gate_projection,
        &key_projection,
        &value_projection,
        &query,
        &gate,
        &normalized_query,
        &normalized_key,
    ]
    .iter()
    .any(|value| math.precision(value) != ActivationPrecision::Bf16WidenedF32)
    {
        return Err(Error::State("attention slice output precision".into()));
    }
    Ok(AttentionProjectionValues {
        query_gate_projection,
        key_projection,
        value_projection,
        query,
        gate,
        normalized_query,
        normalized_key,
    })
}

fn expect_elements<B: MathematicalBackend>(
    math: &B,
    value: &B::Value,
    expected: usize,
    message: &str,
) -> Result<()> {
    if math.elements(value) != expected {
        return Err(Error::Malformed(message.into()));
    }
    Ok(())
}

// Keep the one-row plan/decoder allocation-free at the batch boundary.
// Physical row groups must preserve each head's recurrence and causal KV view.
pub(super) trait ForwardRows<B: MathematicalBackend> {
    type Values: AsRef<[B::Value]> + std::ops::Index<usize, Output = B::Value>;
    fn map(
        &self,
        f: impl FnMut(usize, ForwardInputs<B::Index>) -> Result<B::Value>,
    ) -> Result<Self::Values>;
    // Token-independent operators over aligned rows. The default preserves
    // program, provider and observation order.
    fn map_inputs<const N: usize>(
        &self,
        math: &mut B,
        inputs: [&[B::Value]; N],
        f: impl Fn(&mut B, [&B::Value; N]) -> Result<B::Value> + Sync + Send,
    ) -> Result<Self::Values> {
        self.map(|r, _| f(math, inputs.map(|x| &x[r])))
    }
    fn project(
        &self,
        model: &LoadedQwenModel,
        math: &mut B,
        role: QwenMatrixRole,
        input: &[B::Value],
    ) -> Result<Self::Values> {
        let [out] = self.project_many(model, math, [role], input)?;
        Ok(out)
    }
    fn project_many<const N: usize>(
        &self,
        model: &LoadedQwenModel,
        math: &mut B,
        roles: [QwenMatrixRole; N],
        input: &[B::Value],
    ) -> Result<[Self::Values; N]> {
        self.project_outputs(
            model,
            math,
            roles.map(|role| (role, OutputRows::All)),
            input,
        )
    }
    // Siblings may select different suffixes of the same immutable inputs.
    // Their weight encodings, activation codecs and reductions stay distinct.
    fn project_outputs<const N: usize>(
        &self,
        model: &LoadedQwenModel,
        math: &mut B,
        roles: [(QwenMatrixRole, OutputRows); N],
        input: &[B::Value],
    ) -> Result<[Self::Values; N]>;
    fn gdn(
        &self,
        model: &LoadedQwenModel,
        math: &mut B,
        i: usize,
        projected: [&Self::Values; 4],
    ) -> Result<Self::Values> {
        self.map(|r, _| gdn_layer(model, math, i, projected.map(|values| &values[r])))
    }
    // K and V cover every input. In cropped prefill, Q covers only
    // the suffix that needs an output (possibly empty).
    fn attention(
        &self,
        model: &LoadedQwenModel,
        math: &mut B,
        i: usize,
        projected: [&Self::Values; 3],
    ) -> Result<Self::Values> {
        self.map(|r, input| {
            let x = attention_input(model, math, i, projected.map(|values| &values[r]), input)?;
            attention_output(math, i, &x)
        })
    }
    fn advance(&self, math: &mut B) -> Result<()>;
    fn tail(&self) -> ForwardInputs<B::Index>;
}

impl super::GdnProjections {
    fn project<B: MathematicalBackend, R: ForwardRows<B>>(
        &self,
        model: &LoadedQwenModel,
        math: &mut B,
        rows: &R,
        i: usize,
        input: &[B::Value],
    ) -> Result<[R::Values; 4]> {
        use QwenMatrixRole::{GdnAlpha, GdnBeta, GdnBetaAlpha, GdnGate, GdnQkv, GdnQkvGate};
        let split = |math: &mut B, values: R::Values, at: usize| -> Result<_> {
            let second = math
                .elements(&values[0])
                .checked_sub(at)
                .ok_or_else(|| Error::State("short GDN projection".into()))?;
            let left = rows.map(|r, _| math.view(&values[r], TensorView::vector(0, at)))?;
            let right = rows.map(|r, _| math.view(&values[r], TensorView::vector(at, second)))?;
            Ok((left, right))
        };
        // The merged coefficient order is beta, alpha; the recurrence takes alpha, beta.
        match (self.qkv_gate, self.beta_alpha) {
            (None, None) => rows.project_many(
                model,
                math,
                [GdnQkv(i), GdnGate(i), GdnAlpha(i), GdnBeta(i)],
                input,
            ),
            (Some(q), Some(b)) => {
                let [qz, ba] =
                    rows.project_many(model, math, [GdnQkvGate(i), GdnBetaAlpha(i)], input)?;
                let (qkv, z) = split(math, qz, q)?;
                let (beta, alpha) = split(math, ba, b)?;
                Ok([qkv, z, alpha, beta])
            }
            (Some(q), None) => {
                let [qz, alpha, beta] = rows.project_many(
                    model,
                    math,
                    [GdnQkvGate(i), GdnAlpha(i), GdnBeta(i)],
                    input,
                )?;
                let (qkv, z) = split(math, qz, q)?;
                Ok([qkv, z, alpha, beta])
            }
            (None, Some(b)) => {
                let [qkv, z, ba] = rows.project_many(
                    model,
                    math,
                    [GdnQkv(i), GdnGate(i), GdnBetaAlpha(i)],
                    input,
                )?;
                let (beta, alpha) = split(math, ba, b)?;
                Ok([qkv, z, alpha, beta])
            }
        }
    }
}

impl<B: MathematicalBackend> ForwardRows<B> for ForwardInputs<B::Index> {
    type Values = [B::Value; 1];
    fn map(
        &self,
        mut f: impl FnMut(usize, ForwardInputs<B::Index>) -> Result<B::Value>,
    ) -> Result<Self::Values> {
        Ok([f(0, *self)?])
    }
    fn project_outputs<const N: usize>(
        &self,
        model: &LoadedQwenModel,
        math: &mut B,
        roles: [(QwenMatrixRole, OutputRows); N],
        input: &[B::Value],
    ) -> Result<[Self::Values; N]> {
        let mut outputs = [const { None }; N];
        for (out, (role, demand)) in outputs.iter_mut().zip(roles) {
            if demand == OutputRows::None {
                return Err(Error::State(
                    "single-row traversal requires a projection".into(),
                ));
            }
            *out = Some([project(model, math, role, &input[0])?]);
        }
        Ok(outputs.map(Option::unwrap))
    }
    fn advance(&self, math: &mut B) -> Result<()> {
        math.advance_frontier()
    }
    fn tail(&self) -> Self {
        *self
    }
}

pub(super) fn forward_token<'a, B: MathematicalBackend>(
    model: impl Into<crate::QwenModelMetadata<'a>>,
    math: &mut B,
    input: ForwardInputs<B::Index>,
    need_logits: bool,
) -> Result<Option<B::Value>> {
    forward_rows(model, math, input, need_logits, false)
}

pub(super) fn forward_rows<'a, B: MathematicalBackend>(
    model: impl Into<crate::QwenModelMetadata<'a>>,
    math: &mut B,
    rows: impl ForwardRows<B>,
    need_logits: bool,
    crop_last: bool,
) -> Result<Option<B::Value>> {
    let source = model.into();
    source.require_execution_profile()?;
    let model = source.legacy_loaded()?;
    let x = rows.map(|_, input| {
        let x = math.embed_profiled(
            model.matrix_descriptor(QwenMatrixRole::Embedding)?,
            input.token,
            model.embedding_contract(),
        )?;
        math.observe(usize::MAX, "embedding", &x)?;
        Ok(x)
    })?;
    let mut readout = None;
    let layers = &source.geometry().layers;
    // Each supported block advances either KV or convolution/recurrent state.
    let tail = if crop_last {
        CausalTail::from_layers(layers, |_, _| true)
    } else {
        CausalTail::FULL
    };
    let x = run_layer_sequence(layers, x, |i, kind, x| {
        let layer = &model.layers[i];
        let name = layer_tensor(i, "attn_norm.weight");
        let normal = rows.map_inputs(math, [x.as_ref()], |math, [x]| {
            let normal = math.rms(&name, x, vector(model, &name, &layer.attn_norm), model.eps)?;
            math.observe(i, "attention_input_norm", &normal)?;
            Ok(normal)
        })?;
        let output = tail.after_update(i, OutputRows::terminal(need_logits));
        let attn = match kind {
            LayerKind::LinearAttention => {
                let [qkv, z, alpha, beta] =
                    layer.gdn.project(model, math, &rows, i, normal.as_ref())?;
                let gated = rows.gdn(model, math, i, [&qkv, &z, &alpha, &beta])?;
                rows.project(model, math, QwenMatrixRole::GdnOutput(i), gated.as_ref())?
            }
            LayerKind::FullAttention => {
                // All K/V rows become state. Only queries with a downstream
                // consumer need the attention branch. Keep the logical batch
                // reduction even for a single selected query or output.
                let input = normal.as_ref();
                use QwenMatrixRole::{Key, Query, Value};
                let [q, k, v] = if output == OutputRows::All {
                    rows.project_many(model, math, [Query(i), Key(i), Value(i)], input)?
                } else {
                    // Only the unobserved prompt path can reorder K/V before Q.
                    let [k, v, q] = rows.project_outputs(
                        model,
                        math,
                        [
                            (Key(i), OutputRows::All),
                            (Value(i), OutputRows::All),
                            (Query(i), output),
                        ],
                        input,
                    )?;
                    [q, k, v]
                };
                let gated = rows.attention(model, math, i, [&q, &k, &v])?;
                rows.project(
                    model,
                    math,
                    QwenMatrixRole::AttentionOutput(i),
                    gated.as_ref(),
                )?
            }
            LayerKind::SlidingAttention => {
                return Err(Error::Unsupported(
                    "Qwen dense forward has no sliding layer".into(),
                ));
            }
        };
        drop(normal);
        let name = layer_tensor(i, "attn_residual");
        let residual = |math: &mut B, [x, attn]: [&B::Value; 2]| {
            expect_elements(
                math,
                attn,
                math.elements(x),
                "attention output hidden width",
            )?;
            math.observe(i, "attention_output", attn)?;
            let x = math.add(&name, x, attn)?;
            math.observe(i, "post_attention_residual", &x)?;
            Ok(x)
        };
        if output != OutputRows::All {
            if output == OutputRows::Last {
                let last = residual(
                    math,
                    [x.as_ref().last().unwrap(), attn.as_ref().last().unwrap()],
                )?;
                let [tail] = ffn_layer(model, math, i, &rows.tail(), &[last])?;
                readout = Some(tail);
            }
            Ok(x)
        } else {
            let residual = rows.map_inputs(math, [x.as_ref(), attn.as_ref()], residual)?;
            drop((x, attn));
            ffn_layer(model, math, i, &rows, residual.as_ref())
        }
    })?;
    rows.advance(math)?;
    if !need_logits {
        return Ok(None);
    }
    let name = "output_norm.weight";
    let tail = readout
        .as_ref()
        .unwrap_or_else(|| x.as_ref().last().unwrap());
    let norm = math.rms(
        name,
        tail,
        vector(model, name, &model.final_norm),
        model.eps,
    )?;
    math.observe(usize::MAX, "final_norm", &norm)?;
    Ok(Some(project(model, math, QwenMatrixRole::Output, &norm)?))
}

fn ffn_layer<B: MathematicalBackend, R: ForwardRows<B>>(
    model: &LoadedQwenModel,
    math: &mut B,
    i: usize,
    rows: &R,
    residual: &[B::Value],
) -> Result<R::Values> {
    let layer = &model.layers[i];
    let name = layer_tensor(i, "post_attention_norm.weight");
    let norm = rows.map_inputs(math, [residual], |math, [residual]| {
        let norm = math.rms(
            &name,
            residual,
            vector(model, &name, &layer.ffn_norm),
            model.eps,
        )?;
        math.observe(i, "ffn_input_norm", &norm)?;
        Ok(norm)
    })?;
    let [gate, up] = rows.project_many(
        model,
        math,
        [QwenMatrixRole::FfnGate(i), QwenMatrixRole::FfnUp(i)],
        norm.as_ref(),
    )?;
    drop(norm);
    let name = layer_tensor(i, "ffn_silu");
    let fused = rows.map_inputs(math, [gate.as_ref(), up.as_ref()], |math, [gate, up]| {
        expect_elements(math, gate, layer.ffn_dim, "FFN projection mismatch")?;
        expect_elements(math, up, layer.ffn_dim, "FFN projection mismatch")?;
        math.silu(&name, gate, Some(up))
    })?;
    drop((gate, up));
    let ff = rows.project(model, math, QwenMatrixRole::FfnDown(i), fused.as_ref())?;
    drop(fused);
    let name = layer_tensor(i, "ffn_residual");
    rows.map_inputs(math, [residual, ff.as_ref()], |math, [residual, ff]| {
        math.observe(i, "ffn_output", ff)?;
        let x = math.add(&name, residual, ff)?;
        math.assert_finite(i, &x)?;
        math.observe(i, "post_ffn_residual", &x)?;
        Ok(x)
    })
}

pub(super) struct GdnInput<V> {
    pub q: V,
    pub k: V,
    pub v: V,
    pub coefficients: crate::accelerator::program::CoefficientValues<V>,
}

pub(super) fn gdn_filter<'a>(
    model: &'a LoadedQwenModel,
    i: usize,
    name: &'a str,
) -> SourceVector<'a> {
    vector(model, name, model.layers[i].conv_kernel.as_ref().unwrap())
}

pub(super) fn gdn_frame<B: MathematicalBackend>(
    model: &LoadedQwenModel,
    math: &mut B,
    i: usize,
    [qkv, z, alpha, beta]: [&B::Value; 4],
) -> Result<()> {
    let layer = &model.layers[i];
    let heads = model.geometry.recurrent_value_heads.unwrap() as usize;
    let d = layer.ssm_norm.as_ref().unwrap().len();
    let width = heads * d;
    let keys = model.geometry.recurrent_key_heads.unwrap() as usize;
    expect_elements(
        math,
        qkv,
        (2 * keys + heads) * d,
        "GDN projected dimensions mismatch",
    )?;
    expect_elements(math, z, width, "GDN projected dimensions mismatch")?;
    expect_elements(math, alpha, heads, "GDN projected dimensions mismatch")?;
    expect_elements(math, beta, heads, "GDN projected dimensions mismatch")?;
    #[cfg(feature = "diagnostic-gdn-trace")]
    {
        math.observe(i, "gdn_qkv_raw", qkv)?;
        math.observe(i, "gdn_z_raw", z)?;
    }
    Ok(())
}

pub(super) fn gdn_input<B: MathematicalBackend>(
    model: &LoadedQwenModel,
    math: &mut B,
    i: usize,
    [_, _, alpha, beta]: [&B::Value; 4],
    raw: B::Value,
) -> Result<GdnInput<B::Value>> {
    let layer = &model.layers[i];
    let heads = model.geometry.recurrent_value_heads.unwrap() as usize;
    let d = layer.ssm_norm.as_ref().unwrap().len();
    let width = heads * d;
    let mixed = math.silu(&layer_tensor(i, "gdn_conv_silu"), &raw, None)?;
    #[cfg(feature = "diagnostic-gdn-trace")]
    {
        math.observe(i, "gdn_conv_raw", &raw)?;
        math.observe(i, "gdn_conv_silu", &mixed)?;
    }
    let dt_name = layer_tensor(i, "ssm_dt.bias");
    let a_name = layer_tensor(i, "ssm_a");
    let coefficients = math.coefficients(
        &layer_tensor(i, "gdn_coefficients"),
        alpha,
        beta,
        vector(model, &dt_name, layer.dt.as_ref().unwrap()),
        vector(model, &a_name, layer.a.as_ref().unwrap()),
        1.0 / (d as f32).sqrt(),
    )?;
    // GGUF stores tiled value heads. The recurrent bank reuses the whole
    // normalized Q/K tile, not adjacent copies of individual heads.
    let keys = model.geometry.recurrent_key_heads.unwrap() as usize;
    let key_width = keys * d;
    let qk = math.view(&mixed, TensorView::vector(0, key_width * 2))?;
    let scale = vec![1.0 / (d as f32).sqrt(); d];
    let name = layer_tensor(i, "gdn_qk_l2");
    let normalized_qk = math.grouped_rms(
        &name,
        &qk,
        vector(model, &name, &scale),
        keys * 2,
        model.eps / d as f32,
    )?;
    let q = math.view(&normalized_qk, TensorView::vector(0, key_width))?;
    let k = math.view(&normalized_qk, TensorView::vector(key_width, key_width))?;
    let v = math.view(&mixed, TensorView::vector(key_width * 2, width))?;
    Ok(GdnInput {
        q,
        k,
        v,
        coefficients,
    })
}

pub(super) fn gdn_layer<B: MathematicalBackend>(
    model: &LoadedQwenModel,
    math: &mut B,
    i: usize,
    projected: [&B::Value; 4],
) -> Result<B::Value> {
    gdn_frame(model, math, i, projected)?;
    let name = layer_tensor(i, "ssm_conv1d.weight");
    let raw = math.conv_step(
        &name,
        ConvDomain(i),
        projected[0],
        gdn_filter(model, i, &name),
    )?;
    let GdnInput {
        q,
        k,
        v,
        coefficients,
    } = gdn_input(model, math, i, projected, raw)?;
    let d = model.layers[i].ssm_norm.as_ref().unwrap().len();
    let core = math.recurrent_step(
        &layer_tensor(i, "gdn_recurrent"),
        RecurrentDomain(i),
        &q,
        &k,
        &v,
        &coefficients.packed,
        d,
    )?;
    let output = gdn_output(model, math, i, projected[1], &core)?;
    #[cfg(feature = "diagnostic-gdn-trace")]
    {
        let heads = model.geometry.recurrent_value_heads.unwrap() as usize;
        let alpha = projected[2];
        if i == 0 {
            math.observe_state(i, "gdn_state", StateSlot::Recurrent(RecurrentDomain(i)))?;
        }
        math.observe(i, "gdn_q_norm", &q)?;
        math.observe(i, "gdn_k_norm", &k)?;
        math.observe(i, "gdn_v", &v)?;
        math.observe(i, "gdn_alpha", alpha)?;
        math.observe(i, "gdn_alpha_softplus", &coefficients.softplus)?;
        math.observe(i, "gdn_gate_raw", &coefficients.gate_raw)?;
        let gain = math.view(
            &coefficients.packed,
            TensorView {
                offset: 0,
                rows: heads,
                width: 1,
                row_stride: 3,
            },
        )?;
        let gain = math.contiguous(&gain)?;
        math.observe(i, "gdn_gain", &gain)?;
        let beta = math.view(
            &coefficients.packed,
            TensorView {
                offset: 1,
                rows: heads,
                width: 1,
                row_stride: 3,
            },
        )?;
        let beta = math.contiguous(&beta)?;
        math.observe(i, "gdn_beta", &beta)?;
        math.observe(i, "gdn_core_output", &core)?;
        math.observe(i, "gdn_gated_output", &output)?;
    }
    Ok(output)
}

pub(super) fn gdn_output<B: MathematicalBackend>(
    model: &LoadedQwenModel,
    math: &mut B,
    i: usize,
    z: &B::Value,
    core: &B::Value,
) -> Result<B::Value> {
    let name = layer_tensor(i, "ssm_norm.weight");
    let normalized = math.grouped_rms(
        &name,
        core,
        vector(model, &name, model.layers[i].ssm_norm.as_ref().unwrap()),
        model.geometry.recurrent_value_heads.unwrap() as usize,
        model.eps,
    )?;
    math.silu(&layer_tensor(i, "gdn_output_gate"), z, Some(&normalized))
}

pub(super) fn attention_key<B: MathematicalBackend>(
    model: &LoadedQwenModel,
    math: &mut B,
    i: usize,
    k_proj: &B::Value,
    v_proj: &B::Value,
    position: B::Index,
) -> Result<(B::Value, RopeGeometry)> {
    let layer = &model.layers[i];
    let n_q = model.geometry.num_attention_heads as usize;
    let n_kv = model.geometry.num_key_value_heads as usize;
    let d = model.geometry.head_dim as usize;
    if n_q == 0 || n_kv == 0 || !n_q.is_multiple_of(n_kv) {
        return Err(Error::Malformed("GQA tensor head count mismatch".into()));
    }
    expect_elements(math, k_proj, n_kv * d, "GQA tensor head count mismatch")?;
    expect_elements(math, v_proj, n_kv * d, "GQA tensor head count mismatch")?;
    let name = layer_tensor(i, "attn_k_norm.weight");
    let norm_k = math.grouped_rms(
        &name,
        k_proj,
        vector(model, &name, layer.k_norm.as_ref().unwrap()),
        n_kv,
        model.eps,
    )?;
    math.validate_kv_prefix(KvDomain(i), position)?;
    Ok((
        norm_k,
        RopeGeometry {
            attention: AttentionGeometry {
                width: d,
                query_heads: n_q,
                kv_heads: n_kv,
            },
            rotate: 64,
            theta_scale: 10_000_000.0f32.powf(-2.0 / 64.0),
        },
    ))
}

pub(super) fn attention_input<B: MathematicalBackend>(
    model: &LoadedQwenModel,
    math: &mut B,
    i: usize,
    [q_proj, k_proj, v_proj]: [&B::Value; 3],
    input: ForwardInputs<B::Index>,
) -> Result<AttentionInput<B::Value, B::Index>> {
    let layer = &model.layers[i];
    let n_q = model.geometry.num_attention_heads as usize;
    let d = model.geometry.head_dim as usize;
    #[cfg(feature = "diagnostic-gdn-trace")]
    {
        math.observe(i, "full_qg_raw", q_proj)?;
        math.observe(i, "full_k_raw", k_proj)?;
        math.observe(i, "full_v_raw", v_proj)?;
    }
    expect_elements(math, q_proj, n_q * d * 2, "GQA tensor head count mismatch")?;
    let q_view = math.view(
        q_proj,
        TensorView {
            offset: 0,
            rows: n_q,
            width: d,
            row_stride: d * 2,
        },
    )?;
    let raw_q = math.contiguous(&q_view)?;
    let g_view = math.view(
        q_proj,
        TensorView {
            offset: d,
            rows: n_q,
            width: d,
            row_stride: d * 2,
        },
    )?;
    let gates = math.contiguous(&g_view)?;
    let name = layer_tensor(i, "attn_q_norm.weight");
    let norm_q = math.grouped_rms(
        &name,
        &raw_q,
        vector(model, &name, layer.q_norm.as_ref().unwrap()),
        n_q,
        model.eps,
    )?;
    let (norm_k, rope) = attention_key(model, math, i, k_proj, v_proj, input.position)?;
    let geometry = rope.attention;
    let rotated = math.rope(
        &layer_tensor(i, "attn_rope_kv"),
        &norm_q,
        &norm_k,
        v_proj,
        input.position,
        rope,
    )?;
    #[cfg(feature = "diagnostic-gdn-trace")]
    {
        math.observe(i, "full_q_norm", &norm_q)?;
        math.observe(i, "full_k_norm", &norm_k)?;
        math.observe(i, "full_q_rope", &rotated.query)?;
        math.observe(i, "full_k_rope", &rotated.key)?;
        math.observe(i, "full_gate_raw", &gates)?;
    }
    math.append_kv(KvDomain(i), &rotated.key, &rotated.value)?;
    Ok(AttentionInput {
        query: rotated.query,
        gates,
        geometry,
        valid_tokens: input.valid_tokens,
    })
}

pub(super) struct AttentionInput<V, I> {
    pub query: V,
    gates: V,
    pub geometry: AttentionGeometry,
    pub valid_tokens: I,
}

impl<V, I> AttentionInput<V, I> {
    pub fn scale(&self) -> f32 {
        1.0 / (self.geometry.width as f32).sqrt()
    }
}

pub(super) fn attention_output<B: MathematicalBackend>(
    math: &mut B,
    i: usize,
    input: &AttentionInput<B::Value, B::Index>,
) -> Result<B::Value> {
    let qk = math.attention_qk(
        &layer_tensor(i, "attn_qk"),
        KvDomain(i),
        &input.query,
        input.valid_tokens,
        input.geometry,
        input.scale(),
    )?;
    let geometry = input.geometry;
    let n_q = geometry.query_heads;
    let probabilities = math.attention_softmax(
        &layer_tensor(i, "attn_softmax"),
        &qk.scores,
        n_q,
        input.valid_tokens,
    )?;
    let result = math.attention_value(
        &layer_tensor(i, "attn_value"),
        KvDomain(i),
        &probabilities,
        input.valid_tokens,
        geometry,
    )?;
    #[cfg(feature = "diagnostic-gdn-trace")]
    {
        math.observe(i, "full_qk_dots", &qk.dots)?;
        math.observe(i, "full_scores", &qk.scores)?;
        math.observe(i, "full_probs", &probabilities)?;
        math.observe(i, "full_pregate", &result)?;
    }
    attention_gate(math, i, input, &result)
}

pub(super) fn attention_gate<B: MathematicalBackend>(
    math: &mut B,
    i: usize,
    input: &AttentionInput<B::Value, B::Index>,
    result: &B::Value,
) -> Result<B::Value> {
    let gated = math.sigmoid_mul(&layer_tensor(i, "attn_gate"), result, &input.gates)?;
    #[cfg(feature = "diagnostic-gdn-trace")]
    math.observe(i, "full_gated", &gated)?;
    Ok(gated)
}

impl zerogravity_core::model::ModelDefinition for LoadedQwenModel {
    fn source(&self) -> zerogravity_core::identity::SourceIdentity {
        self.source_identity()
    }
    fn tasks(&self) -> &[zerogravity_core::task::TaskKind] {
        crate::TEXT_TASKS
    }
    fn program(&self, request: zerogravity_core::model::ProgramRequest) -> Result<ForwardPlan> {
        if !crate::TEXT_TASKS.contains(&request.task) {
            return Err(Error::Unsupported(
                "Qwen model task has no recording implementation".into(),
            ));
        }
        self.forward_plan(request.context, request.logits, request.observations)
    }
}

impl LoadedQwenModel {
    /// Record one bounded symbolic forward. The result contains no live
    /// device/session handles and is not evidence that any backend executed.
    pub fn forward_plan(
        &self,
        prefix_capacity: usize,
        need_logits: bool,
        capture: bool,
    ) -> Result<ForwardPlan> {
        self.require_execution_profile()?;
        if prefix_capacity == 0 || prefix_capacity > self.geometry.max_position_embeddings as usize
        {
            return Err(Error::Limit(
                "forward-plan prefix capacity exceeds model".into(),
            ));
        }
        let mut domains = Vec::new();
        for (layer, kind) in self.geometry.layers.iter().enumerate() {
            match kind {
                LayerKind::LinearAttention => {
                    domains.push(StateSlot::Conv(ConvDomain(layer)));
                    domains.push(StateSlot::Recurrent(RecurrentDomain(layer)));
                }
                LayerKind::FullAttention => domains.push(StateSlot::Kv(KvDomain(layer))),
                LayerKind::SlidingAttention => {
                    return Err(Error::Unsupported("Qwen forward-plan sliding state".into()));
                }
            }
        }
        let mut builder =
            PlanBuilder::new(self.source_identity(), prefix_capacity, domains, capture)?;
        let output = forward_token(self, &mut builder, PlanBuilder::inputs(), need_logits)?;
        builder.finish(output)
    }
}

#[cfg(all(test, feature = "cpu"))]
mod matrix_axes_tests {
    use super::*;
    use crate::accelerator::program::{MatrixAxes, SourceTensor};
    use crate::accelerator::{MatVecRegion, SourceIdentity};
    use zerogravity_core::encoding::StoredTensorEncoding;
    use zerogravity_core::source::{SourceTensorRef, TensorSource};

    struct OriginalRows {
        source: SourceIdentity,
        shape: [u64; 2],
        bytes: Vec<u8>,
    }
    impl TensorSource for OriginalRows {
        fn source_identity(&self) -> SourceIdentity {
            self.source
        }
        fn tensor(&self, _name: &str) -> Result<SourceTensorRef<'_>> {
            Ok(SourceTensorRef {
                kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32),
                shape: &self.shape,
                packed_bytes: &self.bytes,
            })
        }
    }

    #[test]
    fn gguf_and_hf_raw_axes_use_identical_original_cpu_row_math() {
        for (axes, shape) in [
            (MatrixAxes::InputOutput, [3, 2]),
            (MatrixAxes::OutputInput, [2, 3]),
        ] {
            let source = OriginalRows {
                source: SourceIdentity::for_new_allocation().unwrap(),
                shape,
                bytes: [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            };
            let tensor = SourceTensor::from_source(&source, "matrix", axes).unwrap();
            let actual = zerogravity_cpu::source::source_reference_projection(MatVecRegion {
                source_identity: tensor.source,
                tensor_name: &tensor.name,
                kind: tensor.kind,
                columns: tensor.columns,
                rows: tensor.rows,
                packed_weights: source.tensor("matrix").unwrap().packed_bytes,
                activation: &[7.0, 8.0, 9.0],
            })
            .unwrap();
            assert_eq!(actual, [50.0, 122.0]);
            assert_eq!(source.shape, shape);
        }
    }
}

/// Pure original window only; proposed history is not a StateEffect.
pub(crate) fn gdn_convolution_silu_slice<B: MathematicalBackend>(
    source: &impl OperatorSliceSource,
    math: &mut B,
    layer: usize,
    input: &B::Value,
    history: &B::Value,
) -> Result<crate::accelerator::program::CausalConvValues<B::Value>> {
    use crate::accelerator::program::{ActivationPrecision, CausalConvSiluContract};
    let (parameter, channels) = crate::operator_slice::gdn_conv::convolution_role(source, layer)?;
    if math.elements(input) != channels
        || math.elements(history) != channels * 3
        || [input, history]
            .iter()
            .any(|v| math.precision(v) != ActivationPrecision::Bf16WidenedF32)
    {
        return Err(Error::State(
            "original convolution slice geometry/precision".into(),
        ));
    }
    let values = math.causal_conv_silu_profiled(
        parameter,
        input,
        history,
        CausalConvSiluContract::TorchCpuBf16Avx2,
    )?;
    for (value, elements) in [
        (&values.raw, channels),
        (&values.activated, channels),
        (&values.next_history, channels * 3),
    ] {
        if math.elements(value) != elements
            || math.precision(value) != ActivationPrecision::Bf16WidenedF32
        {
            return Err(Error::State(
                "original convolution region result geometry/precision".into(),
            ));
        }
    }
    Ok(values)
}

#[cfg(all(feature = "cpu", target_os = "linux", target_arch = "x86_64"))]
#[path = "forward/bulk_f32.rs"]
mod bulk_f32;
#[cfg(all(feature = "cpu", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use bulk_f32::bulk_f32_slice;

#[cfg(all(feature = "cpu", target_os = "linux", target_arch = "x86_64"))]
#[path = "forward/zen_ssm_out.rs"]
mod zen_ssm_out;
#[cfg(all(feature = "cpu", target_os = "linux", target_arch = "x86_64"))]
pub(crate) use zen_ssm_out::zen_ssm_out_slice;

#[cfg(all(feature = "cpu", target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn gguf_prefix_slice<M: MathematicalBackend>(
    math: &mut M,
    descriptor: &crate::operator_slice::bulk_f32::source_bindings::PrefixBinding,
) -> Result<(M::Value, M::Value)> {
    use crate::operator_slice::bulk_f32::source_bindings::one;
    let embedding = one(math, descriptor.embedding_operator(), &[])?;
    let normalized = one(
        math,
        descriptor.rms_operator(),
        std::slice::from_ref(&embedding),
    )?;
    Ok((embedding, normalized))
}
#[cfg(all(feature = "cpu", target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn gguf_gdn_upstream_slice<M: MathematicalBackend>(
    math: &mut M,
    descriptor: &crate::operator_slice::bulk_f32::source_bindings::GdnUpstreamBinding,
) -> Result<crate::operator_slice::bulk_f32::source_bindings::UpstreamValues<M::Value>> {
    use crate::operator_slice::bulk_f32::source_bindings::{GdnProjection, UpstreamValues, one};
    let input = one(math, descriptor.input_operator(), &[])?;
    let qkv = one(
        math,
        descriptor.projection_operator(GdnProjection::Qkv),
        std::slice::from_ref(&input),
    )?;
    let z = one(
        math,
        descriptor.projection_operator(GdnProjection::Z),
        std::slice::from_ref(&input),
    )?;
    let convolution = one(
        math,
        descriptor.convolution_operator(),
        std::slice::from_ref(&qkv),
    )?;
    let operands = one(
        math,
        descriptor.qk_operator(),
        std::slice::from_ref(&convolution),
    )?;
    Ok(UpstreamValues {
        qkv,
        z,
        convolution,
        operands,
    })
}

#[cfg(all(feature = "source-binding", target_os = "linux"))]
fn source_gdn_inputs<V>(
    layer: usize,
    mut project: impl FnMut(QwenMatrixRole) -> Result<V>,
) -> Result<[V; 4]> {
    use crate::hybrid_decoder::ProjectionGroup;
    let roles = ProjectionGroup::GdnInput.roles(layer);
    let coefficients = ProjectionGroup::GdnCoefficients.roles(layer);
    Ok([
        project(roles[0])?,
        project(roles[1])?,
        project(coefficients[1])?,
        project(coefficients[0])?,
    ])
}

#[cfg(all(feature = "source-binding", target_os = "linux"))]
fn source_attention_output(layer: usize, kind: LayerKind) -> QwenMatrixRole {
    if kind == LayerKind::FullAttention {
        QwenMatrixRole::AttentionOutput(layer)
    } else {
        QwenMatrixRole::GdnOutput(layer)
    }
}

#[cfg(all(feature = "source-binding", target_os = "linux"))]
fn source_ffn_inputs<V>(
    layer: usize,
    mut project: impl FnMut(QwenMatrixRole) -> Result<V>,
) -> Result<[V; 2]> {
    let roles = crate::hybrid_decoder::ProjectionGroup::FfnInput.roles(layer);
    Ok([project(roles[0])?, project(roles[1])?])
}

#[cfg(all(feature = "source-binding", target_os = "linux"))]
struct SourceDecoder<'a, B: MathematicalBackend, O> {
    source: &'a crate::source::binding::OriginalWindowOperators,
    math: &'a mut B,
    states: &'a mut [crate::source::binding::SourceLayerState<B::Value>],
    token: Option<B::Index>,
    position: usize,
    observer: O,
    logits: bool,
    evolved: Option<(usize, crate::source::binding::SourceLayerState<B::Value>)>,
}
#[cfg(all(feature = "source-binding", target_os = "linux"))]
impl<B: MathematicalBackend, O: crate::source::binding::SourceObserver<B::Value>>
    SourceDecoder<'_, B, O>
{
    fn observe(
        &mut self,
        layer: usize,
        stage: crate::source::binding::SourceStage,
        value: &B::Value,
    ) {
        self.observer.stage(layer, stage, value);
    }
    fn checked_attention_roles(&self, layer: usize) -> Result<AttentionRoles> {
        // Reject the wrong frontier before any Q/K/V producer.
        let r = crate::operator_slice::attention::attention_roles(self.source, layer)?;
        let crate::source::binding::SourceLayerState::Attention { keys, values } =
            &self.states[layer]
        else {
            return Err(Error::State(
                "diagnostic source attention state domain mismatch".into(),
            ));
        };
        match (keys.as_ref(), values.as_ref()) {
            (None, None) if self.position == 0 => Ok(r),
            (Some(k), Some(v))
                if self.math.elements(k) == self.position * r.kv_heads * r.width
                    && self.math.elements(v) == self.math.elements(k) =>
            {
                Ok(r)
            }
            _ => Err(Error::State(
                "diagnostic exact source KV producer/frontier".into(),
            )),
        }
    }
    fn install_evolved(&mut self, layer: usize) -> Result<()> {
        let (actual, state) = self
            .evolved
            .take()
            .ok_or_else(|| Error::State("source layer state producer absent".into()))?;
        if actual != layer {
            return Err(Error::State("source layer state producer identity".into()));
        }
        self.states[layer] = state;
        Ok(())
    }
}
#[cfg(all(feature = "source-binding", target_os = "linux"))]
impl<B: MathematicalBackend, O: crate::source::binding::SourceObserver<B::Value>>
    crate::hybrid_decoder::HybridDecoder for SourceDecoder<'_, B, O>
{
    type Value = B::Value;
    type GdnInputs = [B::Value; 4];
    type AttentionInputs = crate::operator_slice::attention::AttentionProjectionValues<B::Value>;
    type FfnInputs = [B::Value; 2];
    fn embedding(&mut self) -> Result<B::Value> {
        let token = self
            .token
            .take()
            .ok_or_else(|| Error::State("source embedding invoked twice".into()))?;
        let x = self.math.embed_profiled(
            self.source.matrix_descriptor(QwenMatrixRole::Embedding)?,
            token,
            self.source.embedding_contract(),
        )?;
        self.math.observe(0, "embedding", &x)?;
        self.observer.embedding(&x);
        Ok(x)
    }
    fn input_norm(
        &mut self,
        layer: usize,
        branch: B::Value,
        residual: Option<B::Value>,
    ) -> Result<(B::Value, B::Value)> {
        if residual.is_some() {
            return Err(Error::State(
                "source Torch residual must materialize at original BF16 boundary".into(),
            ));
        }
        let normal = pure_zero_centered_rms_slice(
            self.source,
            self.math,
            QwenParameterRole::InputNorm(layer),
            &branch,
        )?;
        self.observe(
            layer,
            crate::source::binding::SourceStage::InputNorm,
            &normal,
        );
        Ok((normal, branch))
    }
    fn gdn_inputs(&mut self, layer: usize, normal: &B::Value) -> Result<Self::GdnInputs> {
        use crate::source::binding::SourceStage as S;
        let [qkv, gate, alpha, beta] = source_gdn_inputs(layer, |role| {
            pure_projection_slice(self.source, self.math, role, normal)
        })?;
        self.observe(layer, S::Qkv, &qkv);
        self.observe(layer, S::Z, &gate);
        self.observe(layer, S::B, &beta);
        self.observe(layer, S::A, &alpha);
        Ok([qkv, gate, alpha, beta])
    }
    fn gdn_evolve(
        &mut self,
        layer: usize,
        [qkv, gate, alpha, beta]: Self::GdnInputs,
    ) -> Result<B::Value> {
        use crate::accelerator::program::{TorchCpuGdnInputs, TorchCpuGdnPhase};
        use crate::source::binding::{SourceLayerState, SourceStage as S};
        let SourceLayerState::Gdn {
            history,
            full_history,
            state,
        } = &self.states[layer]
        else {
            return Err(Error::State(
                "diagnostic source GDN state domain mismatch".into(),
            ));
        };
        let proposed_full = full_history
            .as_ref()
            .map(|full| {
                self.math
                    .torch_cpu_full_convolution_cache(full, history, &qkv)
            })
            .transpose()?;
        let core = self.math.torch_cpu_bf16_gdn(
            &self.source.gdn_contract(layer)?,
            TorchCpuGdnInputs {
                qkv: &qkv,
                gate: &gate,
                alpha: &alpha,
                beta: &beta,
                history,
                state,
                phase: if self.position == 0 {
                    TorchCpuGdnPhase::InitialOne
                } else {
                    TorchCpuGdnPhase::CachedOne
                },
            },
        )?;
        self.observe(layer, S::Core, &core.core);
        self.observe(layer, S::NormGate, &gate);
        self.observe(layer, S::Gated, &core.gated);
        self.evolved = Some((
            layer,
            SourceLayerState::Gdn {
                history: core.history,
                full_history: proposed_full,
                state: core.state,
            },
        ));
        Ok(core.gated)
    }
    fn attention_inputs(
        &mut self,
        layer: usize,
        normal: &B::Value,
    ) -> Result<Self::AttentionInputs> {
        self.checked_attention_roles(layer)?;
        attention_projection_norm_slice(self.source, self.math, layer, normal)
    }
    fn attention_evolve(&mut self, layer: usize, p: Self::AttentionInputs) -> Result<B::Value> {
        use crate::accelerator::program::{TorchCpuAttentionGeometry, TorchCpuAttentionInputs};
        use crate::source::binding::SourceLayerState;
        let r = self.checked_attention_roles(layer)?;
        let SourceLayerState::Attention { keys, values } = &self.states[layer] else {
            return Err(Error::State(
                "diagnostic source attention state domain mismatch".into(),
            ));
        };
        let prior = keys.as_ref().zip(values.as_ref());
        let c = self.source.binding().config();
        let a = self.math.torch_cpu_bf16_attention(
            "original.model.attention",
            TorchCpuAttentionInputs {
                query: &p.normalized_query,
                key: &p.normalized_key,
                value: &p.value_projection,
                gate: &p.gate,
                prior,
                position: self.position,
                geometry: TorchCpuAttentionGeometry {
                    query_heads: r.query_heads,
                    kv_heads: r.kv_heads,
                    width: r.width,
                    rotary: c.rotary_dimensions() as usize,
                    theta: c.rope_theta() as f32,
                },
            },
        )?;
        self.evolved = Some((
            layer,
            SourceLayerState::Attention {
                keys: Some(a.keys),
                values: Some(a.values),
            },
        ));
        Ok(a.gated)
    }
    fn attention_output(
        &mut self,
        layer: usize,
        kind: LayerKind,
        value: B::Value,
    ) -> Result<B::Value> {
        let role = source_attention_output(layer, kind);
        let branch = pure_projection_slice(self.source, self.math, role, &value)?;
        if kind == LayerKind::LinearAttention {
            self.observe(layer, crate::source::binding::SourceStage::GdnOut, &branch);
        }
        self.install_evolved(layer)?;
        Ok(branch)
    }
    fn post_attention_norm(
        &mut self,
        layer: usize,
        branch: B::Value,
        carried: B::Value,
    ) -> Result<(B::Value, B::Value)> {
        use crate::source::binding::SourceStage as S;
        let residual =
            self.math
                .torch_cpu_bf16_add("original.model.attention.residual", &carried, &branch)?;
        self.observe(layer, S::PostAttention, &residual);
        let normal = pure_zero_centered_rms_slice(
            self.source,
            self.math,
            QwenParameterRole::FfnNorm(layer),
            &residual,
        )?;
        self.observe(layer, S::PostNorm, &normal);
        Ok((normal, residual))
    }
    fn ffn_inputs(&mut self, layer: usize, normal: &B::Value) -> Result<Self::FfnInputs> {
        use crate::source::binding::SourceStage as S;
        let [gate, up] = source_ffn_inputs(layer, |role| {
            pure_projection_slice(self.source, self.math, role, normal)
        })?;
        self.observe(layer, S::FfnGate, &gate);
        self.observe(layer, S::FfnUp, &up);
        Ok([gate, up])
    }
    fn ffn_activate(&mut self, layer: usize, [gate, up]: Self::FfnInputs) -> Result<B::Value> {
        let gated =
            self.math
                .torch_cpu_bf16_silu_mul("original.output_tail.silu_mul", &gate, &up)?;
        self.observe(layer, crate::source::binding::SourceStage::FfnGated, &gated);
        Ok(gated)
    }
    fn ffn_output(&mut self, layer: usize, value: B::Value) -> Result<B::Value> {
        let branch = pure_projection_slice(
            self.source,
            self.math,
            QwenMatrixRole::FfnDown(layer),
            &value,
        )?;
        self.observe(layer, crate::source::binding::SourceStage::FfnDown, &branch);
        Ok(branch)
    }
    fn finish_layer(
        &mut self,
        layer: usize,
        branch: B::Value,
        carried: B::Value,
    ) -> Result<(B::Value, Option<B::Value>)> {
        let out =
            self.math
                .torch_cpu_bf16_add("original.output_tail.residual", &carried, &branch)?;
        self.math.assert_finite(layer, &out)?;
        self.math.observe(layer, "layer_output", &out)?;
        self.observer.layer(layer, &out);
        Ok((out, None))
    }
    fn finish_model(&mut self, branch: B::Value, residual: Option<B::Value>) -> Result<B::Value> {
        if residual.is_some() || self.evolved.is_some() {
            return Err(Error::State(
                "source decoder has unpublished adapter state".into(),
            ));
        }
        if !self.logits {
            return Ok(branch);
        }
        let normalized = pure_zero_centered_rms_slice(
            self.source,
            self.math,
            QwenParameterRole::FinalNorm,
            &branch,
        )?;
        self.math.observe(
            self.source.geometry().layers.len() - 1,
            "final_norm",
            &normalized,
        )?;
        self.observer.final_norm(&normalized);
        pure_projection_slice(self.source, self.math, QwenMatrixRole::Output, &normalized)
    }
}
