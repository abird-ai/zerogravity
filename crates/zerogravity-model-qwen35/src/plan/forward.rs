//! Call-free forward original-HF Qwen plan metadata.
//! The shared core plan owns math/SSA/state effects only; source authentication
//! and family roles stay with the model, while roots/completion stay external.
use super::*;
mod geometry;
use crate::source::binding::{ForwardSourceSeal, QwenMatrixRole, QwenParameterRole};
pub use geometry::QwenForwardGeometry;
use zerogravity_core::numerics::ProjectionArithmetic;

/// Immutable source plan choices; none grants execution or physical capacity.
#[derive(Clone, Copy, Debug)]
pub struct QwenForwardOptions {
    pub context: usize,
    pub rows: usize,
    pub projection_arithmetic: ProjectionArithmetic,
}
impl QwenForwardOptions {
    pub const fn new(context: usize, rows: usize) -> Self {
        Self {
            context,
            rows,
            projection_arithmetic: ProjectionArithmetic::Auto,
        }
    }
}

#[derive(Debug)]
struct QwenForwardPlanOwner {
    source: ForwardSourceSeal,
    plan: Arc<ForwardPlan>,
}

pub const FORWARD_SOURCE_MAX_CHUNK_ROWS: usize = 64;
/// Larger original HIP V2 region; the ordered recurrent chunk remains 64.
pub const FORWARD_HIP_NATIVE_PREFILL_ROWS: usize = 128;
pub const FORWARD_SOURCE_MIN_CONTEXT: usize = 512;
pub const FORWARD_SOURCE_MAX_CONTEXT: usize =
    zerogravity_core::numerics::HIP_NATIVE_SOURCE_MAX_CONTEXT;
// Existing CUDA callers retain the same bounds and source plan.
pub use FORWARD_SOURCE_MAX_CHUNK_ROWS as FORWARD_CUDA_MAX_CHUNK_ROWS;
pub const FORWARD_CUDA_MAX_CONTEXT: usize = 32_768;
pub use FORWARD_SOURCE_MIN_CONTEXT as FORWARD_CUDA_MIN_CONTEXT;

/// Selected source arithmetic/provider boundary, before any model preparation.
pub fn forward_source_context_limit(numerical: NumericalContract) -> usize {
    if numerical == NumericalContract::HipRocBlasBf16MixedV2 {
        FORWARD_SOURCE_MAX_CONTEXT
    } else {
        FORWARD_CUDA_MAX_CONTEXT
    }
}

#[derive(Clone, Debug)]
pub struct QwenForwardPlan {
    owner: Arc<QwenForwardPlanOwner>,
    profile: QwenForwardGeometry,
    boundaries: Arc<[[ValueId; 2]]>,
    normalized: ValueId,
    logits: ValueId,
}
impl QwenForwardPlan {
    pub fn plan(&self) -> &Arc<ForwardPlan> {
        &self.owner.plan
    }
    /// Reuse the source-bound recording in provider-neutral preparation.
    pub fn model_program(
        &self,
    ) -> Result<
        zerogravity_core::model::ModelProgram<
            zerogravity_artifacts::source_weights::VerifiedTensorSource,
        >,
    > {
        zerogravity_core::model::ModelProgram::from_recorded(
            self.source().clone(),
            self.plan().clone(),
        )
    }
    /// Authenticated source capability retained with the static plan.
    pub fn source_seal(&self) -> &ForwardSourceSeal {
        &self.owner.source
    }
    /// Exact immutable source backing for GPU preparation and validation.
    pub fn source(&self) -> &zerogravity_artifacts::source_weights::VerifiedTensorSource {
        self.owner.source.source()
    }
    pub fn model_profile(&self) -> QwenForwardGeometry {
        self.profile
    }
    pub fn context_capacity_tokens(&self) -> usize {
        self.owner.plan.prefix_capacity()
    }
    pub fn max_chunk_rows(&self) -> usize {
        self.owner
            .plan
            .source_plan_geometry()
            .expect("source geometry")
            .max_rows()
    }
    pub fn boundaries(&self) -> &[[ValueId; 2]] {
        &self.boundaries
    }
    pub fn normalized(&self) -> ValueId {
        self.normalized
    }
    pub fn logits(&self) -> ValueId {
        self.logits
    }
    /// Bind request data without cloning/rebinding the plan or minting a root.
    pub fn bind_invocation(
        &self,
        phase: InvocationPhase,
        base: usize,
        ids: Arc<[u32]>,
        emit_logits: bool,
    ) -> Result<QwenForwardInvocation> {
        require_source_phase(
            self.source_seal().numerical_contract(),
            phase,
            base,
            ids.len(),
        )?;
        let invocation = InvocationInput::new(
            TextCallGeometry::new(
                self.owner.plan.source(),
                self.profile.vocabulary_size(),
                self.context_capacity_tokens(),
            )?,
            base,
            ids,
            emit_logits,
        )?;
        let bound = self.owner.plan.bind_invocation(invocation)?;
        // Phase is explicit; never infer cached decode from row count or base.
        bound.call(phase)?;
        Ok(QwenForwardInvocation {
            bound,
            owner: self.owner.clone(),
            profile: self.profile,
            phase,
        })
    }
}

#[derive(Clone, Debug)]
pub struct QwenForwardInvocation {
    bound: BoundInvocation,
    owner: Arc<QwenForwardPlanOwner>,
    profile: QwenForwardGeometry,
    phase: InvocationPhase,
}
impl QwenForwardInvocation {
    /// Borrow the original core binding; providers materialize it under admission.
    pub fn bound_invocation(&self) -> &BoundInvocation {
        &self.bound
    }
    pub fn plan(&self) -> &Arc<ForwardPlan> {
        self.bound.plan()
    }
    pub fn source_seal(&self) -> &ForwardSourceSeal {
        &self.owner.source
    }
    pub fn source(&self) -> &zerogravity_artifacts::source_weights::VerifiedTensorSource {
        self.owner.source.source()
    }
    pub fn model_profile(&self) -> QwenForwardGeometry {
        self.profile
    }
    pub fn phase(&self) -> InvocationPhase {
        self.phase
    }
    pub fn text_invocation(&self) -> Result<TextInvocation> {
        self.bound.input().text_invocation(self.phase)
    }
    pub fn materialize_plan(&self) -> Result<ForwardPlan> {
        self.bound.materialize(self.phase)
    }
    pub fn base(&self) -> usize {
        self.bound.input().base()
    }
    pub fn ids(&self) -> &[u32] {
        self.bound.input().ids()
    }
    pub fn token_count(&self) -> usize {
        self.bound.input().token_count()
    }
    pub fn frontier(&self) -> usize {
        self.bound.input().frontier()
    }
    pub fn emit_logits(&self) -> bool {
        self.bound.input().emit_logits()
    }
    pub fn active_nodes(&self) -> &[PlanNode] {
        self.bound.active_nodes()
    }
}

fn require_source_phase(
    numerical: NumericalContract,
    phase: InvocationPhase,
    base: usize,
    rows: usize,
) -> Result<()> {
    phase.require_source_profile(numerical.program_profile(), base, rows)
}

fn domains(profile: QwenForwardGeometry) -> Result<Vec<StateSlot>> {
    hybrid_state_domains((0..profile.layer_count()).map(|index| index % 4 == 3))
}

struct RecordedForwardPlan {
    plan: Arc<ForwardPlan>,
    boundaries: Arc<[[ValueId; 2]]>,
    normalized: ValueId,
    logits: ValueId,
}

pub(crate) fn build_forward_plan(
    source: &ForwardSourceSeal,
    options: QwenForwardOptions,
    matrix: impl FnMut(QwenMatrixRole) -> Result<SourceTensor>,
    parameter: impl FnMut(QwenParameterRole) -> Result<SourceParameter>,
) -> Result<QwenForwardPlan> {
    let profile = source.model_profile();
    let recorded = record_forward_plan(
        source.source_identity(),
        profile,
        source.numerical_contract(),
        options,
        matrix,
        parameter,
    )?;
    let plan = recorded.plan;
    let plan = {
        let mut plan = plan;
        Arc::get_mut(&mut plan)
            .ok_or_else(|| Error::State("original recorded semantic template is shared".into()))?
            .declare_checkpoint_revision(source.checkpoint_revision())?;
        plan
    };
    Ok(QwenForwardPlan {
        owner: Arc::new(QwenForwardPlanOwner {
            source: source.clone(),
            plan,
        }),
        profile,
        boundaries: recorded.boundaries,
        normalized: recorded.normalized,
        logits: recorded.logits,
    })
}

fn record_forward_plan(
    identity: SourceIdentity,
    profile: impl Into<QwenForwardGeometry>,
    numerical: NumericalContract,
    options: QwenForwardOptions,
    mut matrix: impl FnMut(QwenMatrixRole) -> Result<SourceTensor>,
    mut parameter: impl FnMut(QwenParameterRole) -> Result<SourceParameter>,
) -> Result<RecordedForwardPlan> {
    let profile = profile.into();
    let QwenForwardOptions {
        context: context_capacity_tokens,
        rows: region_rows,
        projection_arithmetic,
    } = options;
    let max_context =
        forward_source_context_limit(numerical).min(profile.max_position_embeddings());
    if !(FORWARD_SOURCE_MIN_CONTEXT..=max_context).contains(&context_capacity_tokens) {
        return Err(Error::Unsupported(format!(
            "forward source context capacity must be 512..{max_context} for selected contract"
        )));
    }
    // Wider regions are physical capacity, not permission to change the
    // original projection arithmetic. Other geometries retain the 64-row plan.
    if region_rows != FORWARD_SOURCE_MAX_CHUNK_ROWS
        && (numerical != NumericalContract::HipRocBlasBf16MixedV2
            || !profile.supports_hip_prefill_rows(region_rows))
    {
        return Err(Error::Unsupported(
            "Qwen original prefill region geometry".into(),
        ));
    }
    let reference64 = projection_arithmetic == ProjectionArithmetic::Reference64;
    if reference64
        && (numerical != NumericalContract::HipRocBlasBf16MixedV2
            || region_rows != FORWARD_SOURCE_MAX_CHUNK_ROWS
            || QwenModelVariant::try_from(profile).is_err()
            || !profile.supports_hip_paged_cohort(context_capacity_tokens))
    {
        return Err(Error::Unsupported(
            "reference64 requires original small-model native HIP R64 paged cohort geometry".into(),
        ));
    }
    let geometry = SourcePlanGeometry::new(
        identity,
        profile.vocabulary_size(),
        context_capacity_tokens,
        region_rows,
    )?;
    let geometry = if reference64
        || (region_rows > FORWARD_SOURCE_MAX_CHUNK_ROWS
            && (region_rows > FORWARD_HIP_NATIVE_PREFILL_ROWS
                || profile != QwenForwardGeometry::from(QwenModelVariant::Qwen2B)))
    {
        geometry.with_projection_reference_rows(FORWARD_SOURCE_MAX_CHUNK_ROWS)?
    } else {
        geometry
    };
    let mut recorder = ForwardRecorder {
        profile,
        numerical,
        geometry,
        builder: CorePlanBuilder::new_source_template_with_contract(
            geometry,
            domains(profile)?,
            numerical,
        )?,
        matrix: &mut matrix,
        parameter: &mut parameter,
        boundaries: Vec::with_capacity(profile.layer_count()),
        normalized: None,
    };
    // The source seal authenticated this model's complete hybrid schedule.
    let layers = (0..profile.layer_count())
        .map(|index| {
            if index % 4 == 3 {
                crate::config::LayerKind::FullAttention
            } else {
                crate::config::LayerKind::LinearAttention
            }
        })
        .collect::<Vec<_>>();
    let logits = crate::hybrid_decoder::compose(&layers, &mut recorder)?;
    let normalized = recorder
        .normalized
        .ok_or_else(|| Error::State("forward final normalization absent".into()))?;
    if recorder.boundaries.len() != profile.layer_count() {
        return Err(Error::State(
            "forward plan complete source layer boundaries".into(),
        ));
    }
    let plan = recorder.builder.finish_source_template(logits)?;
    if plan.required_domains().len() != profile.state_domains()
        || plan.proposed_domains().len() != profile.state_domains()
        || plan.logits() != Some(logits.id)
        || plan.frontier_delta() != 0
        || plan.text_invocation().is_some()
        || plan
            .nodes()
            .iter()
            .any(|node| !matches!(node.operation, PlanOperation::SourceOperatorTemplate { .. }))
    {
        return Err(Error::State(
            "forward plan static source/state/logits structure".into(),
        ));
    }
    Ok(RecordedForwardPlan {
        plan: Arc::new(plan),
        boundaries: recorder
            .boundaries
            .into_iter()
            .map(|[a, b]| [a.id, b.id])
            .collect(),
        normalized: normalized.id,
        logits: logits.id,
    })
}

type MatrixResolver<'a> = &'a mut dyn FnMut(QwenMatrixRole) -> Result<SourceTensor>;
type ParameterResolver<'a> = &'a mut dyn FnMut(QwenParameterRole) -> Result<SourceParameter>;
struct ForwardRecorder<'a> {
    profile: QwenForwardGeometry,
    numerical: NumericalContract,
    geometry: SourcePlanGeometry,
    builder: CorePlanBuilder,
    matrix: MatrixResolver<'a>,
    parameter: ParameterResolver<'a>,
    boundaries: Vec<[PlanValue; 2]>,
    normalized: Option<PlanValue>,
}
impl ForwardRecorder<'_> {
    fn layer_kind(index: usize) -> bool {
        index % 4 == 3
    }
    fn template(
        &mut self,
        layer: Option<usize>,
        operation: QwenOperation,
    ) -> Result<SourceOperatorTemplate> {
        let (matrix_roles, parameter_roles) = roles(layer, operation);
        let matrices = matrix_roles
            .into_iter()
            .map(&mut self.matrix)
            .collect::<Result<Vec<_>>>()?;
        let parameters = parameter_roles
            .into_iter()
            .map(&mut self.parameter)
            .collect::<Result<Vec<_>>>()?;
        SourceOperatorTemplate::new(
            self.geometry,
            if operation == QwenOperation::Projection(QwenProjection::Head) {
                SourceRowSelection::LastActive
            } else {
                SourceRowSelection::AllActive
            },
            mathematical_kind(
                self.profile,
                self.numerical,
                layer,
                operation,
                self.geometry.max_rows(),
            )?,
            self.numerical,
            matrices,
            parameters,
        )
    }
    fn apply(
        &mut self,
        layer: Option<usize>,
        operation: QwenOperation,
        inputs: &[PlanValue],
    ) -> Result<Vec<PlanValue>> {
        let descriptor = self.template(layer, operation)?;
        self.builder
            .record_source_template("qwen.cuda_forward", &descriptor, inputs)
    }
    fn one(
        &mut self,
        layer: Option<usize>,
        operation: QwenOperation,
        inputs: &[PlanValue],
    ) -> Result<PlanValue> {
        let [value] = self
            .apply(layer, operation, inputs)?
            .try_into()
            .map_err(|_| Error::State("Qwen forward single output".into()))?;
        Ok(value)
    }
    fn two(
        &mut self,
        layer: Option<usize>,
        operation: QwenOperation,
        inputs: &[PlanValue],
    ) -> Result<[PlanValue; 2]> {
        self.apply(layer, operation, inputs)?
            .try_into()
            .map_err(|_| Error::State("Qwen forward dual output".into()))
    }
    fn project(
        &mut self,
        layer: Option<usize>,
        projection: QwenProjection,
        input: PlanValue,
    ) -> Result<PlanValue> {
        self.one(layer, QwenOperation::Projection(projection), &[input])
    }
}

impl crate::hybrid_decoder::HybridDecoder for ForwardRecorder<'_> {
    type Value = PlanValue;
    type GdnInputs = [PlanValue; 2];
    type AttentionInputs = PlanValue;
    type FfnInputs = PlanValue;

    fn embedding(&mut self) -> Result<PlanValue> {
        let descriptor = SourceOperatorTemplate::new(
            self.geometry,
            SourceRowSelection::AllActive,
            SourceOperatorKind::EmbeddingRows,
            self.numerical,
            vec![(self.matrix)(QwenMatrixRole::Embedding)?],
            vec![],
        )?;
        let [value] = self
            .builder
            .record_source_template("qwen.cuda_forward.embedding", &descriptor, &[])?
            .try_into()
            .map_err(|_| Error::State("forward embedding output".into()))?;
        Ok(value)
    }
    fn input_norm(
        &mut self,
        index: usize,
        branch: PlanValue,
        residual: Option<PlanValue>,
    ) -> Result<(PlanValue, PlanValue)> {
        if index == 0 {
            if residual.is_some() {
                return Err(Error::State("forward initial residual".into()));
            }
            Ok((
                self.one(Some(index), QwenOperation::InputRms, &[branch])?,
                branch,
            ))
        } else {
            let residual =
                residual.ok_or_else(|| Error::State("forward residual absent".into()))?;
            let [normal, carried] = self.two(
                Some(index),
                QwenOperation::ResidualRms(QwenRmsSite::Input),
                &[branch, residual],
            )?;
            Ok((normal, carried))
        }
    }
    fn gdn_inputs(&mut self, index: usize, normal: &PlanValue) -> Result<Self::GdnInputs> {
        Ok([
            self.project(Some(index), QwenProjection::Qkvz, *normal)?,
            self.project(Some(index), QwenProjection::Ba, *normal)?,
        ])
    }
    fn gdn_evolve(&mut self, index: usize, [packed, ba]: Self::GdnInputs) -> Result<PlanValue> {
        let [activated, z] = self.two(Some(index), QwenOperation::GdnConv, &[packed, ba])?;
        self.one(
            Some(index),
            QwenOperation::GdnRecurrent,
            &[activated, z, ba],
        )
    }
    fn attention_inputs(&mut self, index: usize, normal: &PlanValue) -> Result<PlanValue> {
        self.project(Some(index), QwenProjection::AttentionQkv, *normal)
    }
    fn attention_evolve(&mut self, index: usize, packed: PlanValue) -> Result<PlanValue> {
        let outputs = self.apply(Some(index), QwenOperation::AttentionQk, &[packed])?;
        let [query, key, gate]: [PlanValue; 3] = outputs
            .try_into()
            .map_err(|_| Error::State("forward attention output arity".into()))?;
        if !self
            .apply(Some(index), QwenOperation::KvAppend, &[key, packed])?
            .is_empty()
        {
            return Err(Error::State("forward KV append output".into()));
        }
        let value = self.one(Some(index), QwenOperation::Attention, &[query])?;
        let gate = self.one(Some(index), QwenOperation::Sigmoid, &[gate])?;
        self.one(Some(index), QwenOperation::Multiply, &[value, gate])
    }
    fn attention_output(
        &mut self,
        index: usize,
        kind: crate::config::LayerKind,
        value: PlanValue,
    ) -> Result<PlanValue> {
        let expected_attention = Self::layer_kind(index);
        if expected_attention != (kind == crate::config::LayerKind::FullAttention) {
            return Err(Error::State("forward layer schedule".into()));
        }
        self.project(
            Some(index),
            if expected_attention {
                QwenProjection::AttentionOut
            } else {
                QwenProjection::GdnOut
            },
            value,
        )
    }
    fn post_attention_norm(
        &mut self,
        index: usize,
        branch: PlanValue,
        carried: PlanValue,
    ) -> Result<(PlanValue, PlanValue)> {
        let [normal, carried] = self.two(
            Some(index),
            QwenOperation::ResidualRms(QwenRmsSite::PostAttention),
            &[branch, carried],
        )?;
        Ok((normal, carried))
    }
    fn ffn_inputs(&mut self, index: usize, normal: &PlanValue) -> Result<Self::FfnInputs> {
        self.project(Some(index), QwenProjection::GateUp, *normal)
    }
    fn ffn_activate(&mut self, index: usize, input: Self::FfnInputs) -> Result<PlanValue> {
        self.one(Some(index), QwenOperation::SiluAndMul, &[input])
    }
    fn ffn_output(&mut self, index: usize, input: PlanValue) -> Result<PlanValue> {
        self.project(Some(index), QwenProjection::Down, input)
    }
    fn finish_layer(
        &mut self,
        _: usize,
        branch: PlanValue,
        carried: PlanValue,
    ) -> Result<(PlanValue, Option<PlanValue>)> {
        self.boundaries.push([branch, carried]);
        Ok((branch, Some(carried)))
    }
    fn finish_model(
        &mut self,
        branch: PlanValue,
        residual: Option<PlanValue>,
    ) -> Result<PlanValue> {
        let residual = residual.ok_or_else(|| Error::State("forward final residual".into()))?;
        let [normalized, _] = self.two(
            None,
            QwenOperation::ResidualRms(QwenRmsSite::Final),
            &[branch, residual],
        )?;
        self.normalized = Some(normalized);
        self.project(None, QwenProjection::Head, normalized)
    }
}

fn mathematical_kind(
    profile: QwenForwardGeometry,
    numerical: NumericalContract,
    layer: Option<usize>,
    operation: QwenOperation,
    region_rows: usize,
) -> Result<SourceOperatorKind> {
    let index = layer.unwrap_or(0);
    let rms = || SourceRmsGeometry {
        width: profile.hidden_size(),
        epsilon: 1e-6,
        gamma: SourceGamma::OnePlus,
    };
    Ok(match operation {
        QwenOperation::InputRms => SourceOperatorKind::Rms(rms()),
        QwenOperation::ResidualRms(_) => SourceOperatorKind::ResidualRms(rms()),
        QwenOperation::Projection(_) => SourceOperatorKind::Projection { selected_row: None },
        QwenOperation::GdnConv => SourceOperatorKind::CausalConvSplit {
            domain: ConvDomain(index),
            geometry: SourceConvGeometry {
                qkv_channels: profile.conv_channels(),
                z_channels: profile.recurrent_width(),
                coefficient_channels: 2 * profile.value_heads(),
                kernel: 4,
            },
        },
        QwenOperation::GdnRecurrent => SourceOperatorKind::GatedDelta {
            domain: RecurrentDomain(index),
            geometry: SourceGdnGeometry {
                key_heads: profile.key_heads(),
                value_heads: profile.value_heads(),
                key_width: 128,
                value_width: 128,
                epsilon: 1e-6,
                contract: GdnContract::for_numerical(numerical),
            },
        },
        QwenOperation::AttentionQk => {
            SourceOperatorKind::QkRmsRotaryGated(SourceQkRotaryGeometry {
                attention: AttentionGeometry {
                    width: 256,
                    query_heads: profile.query_heads(),
                    kv_heads: profile.kv_heads(),
                },
                rotary_dimensions: 64,
                theta: 10_000_000.0,
                epsilon: 1e-6,
            })
        }
        QwenOperation::KvAppend => SourceOperatorKind::KvAppend {
            domain: KvDomain(index),
            key_width: profile.kv_width(),
            packed_value: TensorView {
                offset: 2 * profile.query_width() + profile.kv_width(),
                rows: region_rows,
                width: profile.kv_width(),
                row_stride: 2 * (profile.query_width() + profile.kv_width()),
            },
        },
        QwenOperation::Attention => SourceOperatorKind::Attention {
            domain: KvDomain(index),
            geometry: AttentionGeometry {
                width: 256,
                query_heads: profile.query_heads(),
                kv_heads: profile.kv_heads(),
            },
            scale: 0.0625,
            mask: SourceAttentionMask::Causal,
        },
        QwenOperation::Sigmoid => SourceOperatorKind::Sigmoid {
            width: profile.query_width(),
        },
        QwenOperation::Multiply => SourceOperatorKind::Multiply {
            width: profile.query_width(),
        },
        QwenOperation::SiluAndMul => SourceOperatorKind::SiluAndMul {
            width: profile.intermediate_size(),
        },
    })
}

fn roles(
    layer: Option<usize>,
    operation: QwenOperation,
) -> (Vec<QwenMatrixRole>, Vec<QwenParameterRole>) {
    let index = layer.unwrap_or(0);
    use crate::hybrid_decoder::{ParameterGroup as P, ProjectionGroup as M};
    let matrices = match operation {
        QwenOperation::Projection(projection) => match projection {
            QwenProjection::Qkvz => M::GdnInput.roles(index),
            QwenProjection::Ba => M::GdnCoefficients.roles(index),
            QwenProjection::GdnOut => M::GdnOutput.roles(index),
            QwenProjection::AttentionQkv => M::AttentionInput.roles(index),
            QwenProjection::AttentionOut => M::AttentionOutput.roles(index),
            QwenProjection::GateUp => M::FfnInput.roles(index),
            QwenProjection::Down => M::FfnOutput.roles(index),
            QwenProjection::Head => M::Head.roles(index),
        },
        _ => Vec::new(),
    };
    let parameters = match operation {
        QwenOperation::InputRms | QwenOperation::ResidualRms(QwenRmsSite::Input) => {
            P::InputNorm.roles(index)
        }
        QwenOperation::ResidualRms(QwenRmsSite::PostAttention) => P::FfnNorm.roles(index),
        QwenOperation::ResidualRms(QwenRmsSite::Final) => P::FinalNorm.roles(index),
        QwenOperation::GdnConv => P::GdnConvolution.roles(index),
        QwenOperation::GdnRecurrent => P::GdnRecurrent.roles(index),
        QwenOperation::AttentionQk => P::AttentionNorm.roles(index),
        _ => Vec::new(),
    };
    (matrices, parameters)
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
pub fn diagnostic_forward_plan(
    profile: QwenModelVariant,
    context_capacity_tokens: usize,
) -> Result<Arc<ForwardPlan>> {
    let source = SourceIdentity::for_new_allocation()?;
    let profile = QwenForwardGeometry::from(profile);
    let recorded = record_forward_plan(
        source,
        profile,
        NumericalContract::CudaSm86Bf16ReferenceV1,
        QwenForwardOptions::new(context_capacity_tokens, FORWARD_SOURCE_MAX_CHUNK_ROWS),
        |role| Ok(diagnostic_matrix(source, profile, role)),
        |role| Ok(diagnostic_parameter(source, profile, role)),
    )?;
    Ok(recorded.plan)
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
fn diagnostic_matrix(
    source: SourceIdentity,
    profile: QwenForwardGeometry,
    role: QwenMatrixRole,
) -> SourceTensor {
    let hidden = profile.hidden_size();
    let intermediate = profile.intermediate_size();
    let (name, rows, columns) = match role {
        QwenMatrixRole::Embedding | QwenMatrixRole::Output => (
            "model.language_model.embed_tokens.weight".into(),
            profile.vocabulary_size(),
            hidden,
        ),
        QwenMatrixRole::FfnGate(index) => (format!("layer.{index}.gate"), intermediate, hidden),
        QwenMatrixRole::FfnUp(index) => (format!("layer.{index}.up"), intermediate, hidden),
        QwenMatrixRole::FfnDown(index) => (format!("layer.{index}.down"), hidden, intermediate),
        QwenMatrixRole::GdnQkvGate(index) => (
            format!("layer.{index}.qkvz"),
            profile.conv_channels() + profile.recurrent_width(),
            hidden,
        ),
        QwenMatrixRole::GdnBetaAlpha(index) => (
            format!("layer.{index}.ba"),
            2 * profile.value_heads(),
            hidden,
        ),
        QwenMatrixRole::GdnQkv(index) => (
            format!("layer.{index}.qkv"),
            profile.conv_channels(),
            hidden,
        ),
        QwenMatrixRole::GdnGate(index) => (
            format!("layer.{index}.z"),
            profile.recurrent_width(),
            hidden,
        ),
        QwenMatrixRole::GdnAlpha(index) => {
            (format!("layer.{index}.a"), profile.value_heads(), hidden)
        }
        QwenMatrixRole::GdnBeta(index) => {
            (format!("layer.{index}.b"), profile.value_heads(), hidden)
        }
        QwenMatrixRole::GdnOutput(index) => (
            format!("layer.{index}.gdn_out"),
            hidden,
            profile.recurrent_width(),
        ),
        QwenMatrixRole::Query(index) => (
            format!("layer.{index}.q"),
            2 * profile.query_width(),
            hidden,
        ),
        QwenMatrixRole::Key(index) => (format!("layer.{index}.k"), profile.kv_width(), hidden),
        QwenMatrixRole::Value(index) => (format!("layer.{index}.v"), profile.kv_width(), hidden),
        QwenMatrixRole::AttentionOutput(index) => (
            format!("layer.{index}.attn_out"),
            hidden,
            profile.query_width(),
        ),
    };
    SourceTensor {
        source,
        name,
        kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
        axes: MatrixAxes::OutputInput,
        columns,
        rows,
    }
}

#[cfg(feature = "diagnostic-cpu-checkpoint")]
fn diagnostic_parameter(
    source: SourceIdentity,
    profile: QwenForwardGeometry,
    role: QwenParameterRole,
) -> SourceParameter {
    let hidden = profile.hidden_size();
    let (name, kind, shape) = match role {
        QwenParameterRole::FinalNorm => (
            "final_norm".into(),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![hidden as u64],
        ),
        QwenParameterRole::InputNorm(index) => (
            format!("layer.{index}.input_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![hidden as u64],
        ),
        QwenParameterRole::FfnNorm(index) => (
            format!("layer.{index}.ffn_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![hidden as u64],
        ),
        QwenParameterRole::GdnConvolution(index) => (
            format!("layer.{index}.conv"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![profile.conv_channels() as u64, 1, 4],
        ),
        QwenParameterRole::GdnNorm(index) => (
            format!("layer.{index}.gdn_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32),
            vec![128],
        ),
        QwenParameterRole::GdnA(index) => (
            format!("layer.{index}.A_log"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32),
            vec![profile.value_heads() as u64],
        ),
        QwenParameterRole::GdnDt(index) => (
            format!("layer.{index}.dt"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![profile.value_heads() as u64],
        ),
        QwenParameterRole::QueryNorm(index) => (
            format!("layer.{index}.q_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![256],
        ),
        QwenParameterRole::KeyNorm(index) => (
            format!("layer.{index}.k_norm"),
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            vec![256],
        ),
    };
    let element_bytes =
        if kind == StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16) {
            2
        } else {
            4
        };
    let bytes = shape.iter().map(|n| *n as usize).product::<usize>() * element_bytes;
    SourceParameter {
        source,
        name,
        kind,
        shape,
        bytes,
    }
}

#[cfg(all(test, feature = "cpu"))]
pub(crate) fn build_test_forward_plan(
    source: &ForwardSourceSeal,
    context_capacity_tokens: usize,
) -> Result<QwenForwardPlan> {
    let identity = source.source_identity();
    let profile = source.model_profile();
    build_forward_plan(
        source,
        QwenForwardOptions::new(context_capacity_tokens, FORWARD_SOURCE_MAX_CHUNK_ROWS),
        |role| Ok(tests::matrix(identity, profile, role)),
        |role| Ok(tests::parameter(identity, profile, role)),
    )
}

#[cfg(test)]
#[path = "forward/tests.rs"]
mod tests;
