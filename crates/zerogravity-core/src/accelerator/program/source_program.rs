//! Source-bound mathematical operators; no model recipe, root or native permit.
use super::*;
mod quantized;

impl PlanValue {
    pub fn is_contiguous(self) -> bool {
        self.contiguous
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvocationPhase {
    Prefill,
    Decode,
}

impl InvocationPhase {
    fn require_span(self, base: usize, rows: usize) -> Result<()> {
        if rows == 0 || self == Self::Decode && (base == 0 || rows != 1) {
            return Err(Error::Malformed(
                "decode invocation requires one cached token".into(),
            ));
        }
        Ok(())
    }

    /// Keep original mixed-source recurrence selection explicit. No inference
    /// of phase from row count, no provider-dependent silent rewrite.
    pub fn require_source_profile(
        self,
        profile: NumericalProfile,
        base: usize,
        rows: usize,
    ) -> Result<()> {
        self.require_span(base, rows)?;
        if matches!(
            profile,
            NumericalProfile::TorchCpuAvx2Bf16MixedV1
                | NumericalProfile::HipRocBlasBf16MixedV1
                | NumericalProfile::HipRocBlasBf16MixedV2
        ) && base > 0
            && rows == 1
            && self != Self::Decode
        {
            return Err(Error::Unsupported(
                "original mixed-source cached row requires explicit decode".into(),
            ));
        }
        Ok(())
    }
}

/// Immutable token issuer. Equal IDs in a separately constructed span are distinct.
#[derive(Clone, Debug)]
pub struct TokenSpan(Arc<TokenSpanData>);
#[derive(Debug)]
struct TokenSpanData {
    geometry: TextCallGeometry,
    base: usize,
    ids: Arc<[u32]>,
    teacher: Option<TeacherSpan>,
}
impl PartialEq for TokenSpan {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || match (&self.0.teacher, &other.0.teacher) {
                (Some(a), Some(b)) => a == b && self.0.geometry == other.0.geometry,
                _ => false,
            }
    }
}
impl Eq for TokenSpan {}
impl TokenSpan {
    /// Metadata only; the source owner must authenticate actual bytes and invocation.
    pub fn new(geometry: TextCallGeometry, base: usize, ids: Arc<[u32]>) -> Result<Self> {
        if ids.is_empty()
            || base
                .checked_add(ids.len())
                .is_none_or(|end| end > geometry.capacity())
            || ids.iter().any(|id| *id as usize >= geometry.vocabulary())
        {
            return Err(Error::Malformed("token span extent/IDs".into()));
        }
        Ok(Self(Arc::new(TokenSpanData {
            geometry,
            base,
            ids,
            teacher: None,
        })))
    }
    /// Preserve the existing immutable generic teacher issuer; no reissuance.
    pub fn from_teacher_span(span: TeacherSpan, vocabulary: usize) -> Result<Self> {
        let geometry = TextCallGeometry::new(span.source(), vocabulary, span.capacity())?;
        if span.ids().iter().any(|id| *id as usize >= vocabulary) {
            return Err(Error::State("source teacher vocabulary differs".into()));
        }
        Ok(Self(Arc::new(TokenSpanData {
            geometry,
            base: span.base(),
            ids: Arc::from(span.ids()),
            teacher: Some(span),
        })))
    }
    pub fn source(&self) -> SourceIdentity {
        self.0.geometry.source()
    }
    pub fn base(&self) -> usize {
        self.0.base
    }
    pub fn capacity(&self) -> usize {
        self.0.geometry.capacity()
    }
    pub fn vocabulary(&self) -> usize {
        self.0.geometry.vocabulary()
    }
    pub fn ids(&self) -> &[u32] {
        &self.0.ids
    }
    pub fn len(&self) -> usize {
        self.0.ids.len()
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    pub fn frontier(&self) -> usize {
        self.base() + self.len()
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextInvocation {
    tokens: TokenSpan,
    phase: InvocationPhase,
}
impl TextInvocation {
    pub fn new(tokens: TokenSpan, phase: InvocationPhase) -> Result<Self> {
        phase.require_span(tokens.base(), tokens.len())?;
        Ok(Self { tokens, phase })
    }
    pub fn tokens(&self) -> &TokenSpan {
        &self.tokens
    }
    pub fn require_attempt(
        &self,
        current: crate::session_root::RootBinding,
        attempt: &crate::session_root::RootAttempt,
    ) -> Result<()> {
        attempt.require_advance(
            current,
            self.source(),
            self.tokens().base() as u64,
            self.tokens().frontier() as u64,
        )
    }
    pub fn phase(&self) -> InvocationPhase {
        self.phase
    }
    pub fn source(&self) -> SourceIdentity {
        self.tokens.source()
    }
    fn same_layout(&self, other: &Self) -> bool {
        self.source() == other.source()
            && self.phase == other.phase
            && self.tokens.base() == other.tokens.base()
            && self.tokens.len() == other.tokens.len()
            && self.tokens.capacity() == other.tokens.capacity()
            && self.tokens.vocabulary() == other.tokens.vocabulary()
    }
}

/// Static bounds for one invocation-free plan. Model owners authenticate eligibility;
/// this core value owns no source bytes, state root or execution capability.
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourcePlanGeometry {
    source: SourceIdentity,
    vocabulary: usize,
    context_capacity: usize,
    max_rows: usize,
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    projection_reference_rows: Option<usize>,
}
impl SourcePlanGeometry {
    pub const MAX_ROWS: usize = 1024;

    pub fn new(
        source: SourceIdentity,
        vocabulary: usize,
        context_capacity: usize,
        max_rows: usize,
    ) -> Result<Self> {
        TextCallGeometry::new(source, vocabulary, context_capacity)?;
        if !(1..=Self::MAX_ROWS).contains(&max_rows) || max_rows > context_capacity {
            return Err(Error::Malformed("source plan dynamic row bound".into()));
        }
        Ok(Self {
            source,
            vocabulary,
            context_capacity,
            max_rows,
            projection_reference_rows: None,
        })
    }
    /// Reference partition for physical projection rows. A cohort can flatten
    /// several invocations, so the reference may equal the per-call row bound.
    pub fn with_projection_reference_rows(mut self, rows: usize) -> Result<Self> {
        if rows == 0 || rows > self.max_rows {
            return Err(Error::Malformed(
                "source projection reference row bound".into(),
            ));
        }
        self.projection_reference_rows = Some(rows);
        Ok(self)
    }
    pub fn projection_reference_rows(self) -> Option<usize> {
        self.projection_reference_rows
    }
    pub fn source(self) -> SourceIdentity {
        self.source
    }
    pub fn vocabulary(self) -> usize {
        self.vocabulary
    }
    pub fn context_capacity(self) -> usize {
        self.context_capacity
    }
    pub fn max_rows(self) -> usize {
        self.max_rows
    }
}

/// Invocation data joined after static plan construction. It is not a root,
/// Ready/completion witness, source permit or publication authority.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvocationInput {
    geometry: TextCallGeometry,
    base: usize,
    ids: Arc<[u32]>,
    emit_logits: bool,
}
impl InvocationInput {
    pub fn new(
        geometry: TextCallGeometry,
        base: usize,
        ids: Arc<[u32]>,
        emit_logits: bool,
    ) -> Result<Self> {
        if ids.is_empty()
            || base
                .checked_add(ids.len())
                .is_none_or(|end| end > geometry.capacity())
            || ids.iter().any(|id| *id as usize >= geometry.vocabulary())
        {
            return Err(Error::Malformed(
                "source invocation IDs/base/frontier".into(),
            ));
        }
        Ok(Self {
            geometry,
            base,
            ids,
            emit_logits,
        })
    }
    pub fn geometry(&self) -> TextCallGeometry {
        self.geometry
    }
    pub fn source(&self) -> SourceIdentity {
        self.geometry.source()
    }
    pub fn base(&self) -> usize {
        self.base
    }
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }
    pub fn token_count(&self) -> usize {
        self.ids.len()
    }
    pub fn frontier(&self) -> usize {
        self.base + self.ids.len()
    }
    pub fn emit_logits(&self) -> bool {
        self.emit_logits
    }

    /// Bind the caller-declared execution phase without inferring it from row
    /// count or position. A one-row continuation can be prefill or decode.
    pub fn text_invocation(&self, phase: InvocationPhase) -> Result<TextInvocation> {
        TextInvocation::new(
            TokenSpan::new(self.geometry, self.base, self.ids.clone())?,
            phase,
        )
    }
}

/// One shared static plan plus request-local invocation data. This wrapper has
/// no session/root/completion/publication methods.
#[derive(Clone, Debug)]
pub struct BoundInvocation {
    plan: Arc<ForwardPlan>,
    input: InvocationInput,
}
impl BoundInvocation {
    pub fn plan(&self) -> &Arc<ForwardPlan> {
        &self.plan
    }
    pub fn input(&self) -> &InvocationInput {
        &self.input
    }
    /// Exact static schedule selected by the invocation's output policy.
    pub fn active_nodes(&self) -> &[PlanNode] {
        if self.input.emit_logits() {
            self.plan.nodes()
        } else {
            self.plan.state_nodes()
        }
    }

    /// Borrow the actual bound call with its explicit arithmetic phase.
    /// No token-span allocation or source/plan copy is needed for validation.
    pub fn call(&self, phase: InvocationPhase) -> Result<BoundTextCall<'_>> {
        phase.require_source_profile(
            self.plan.numerical_profile(),
            self.input.base(),
            self.input.token_count(),
        )?;
        Ok(BoundTextCall {
            invocation: self,
            phase,
        })
    }

    pub fn materialize(&self, phase: InvocationPhase) -> Result<ForwardPlan> {
        self.call(phase)?.materialize()
    }

    fn materialize_call(&self, phase: InvocationPhase) -> Result<ForwardPlan> {
        let geometry = self
            .plan
            .source_template
            .ok_or_else(|| Error::State("not an invocation-free source plan".into()))?;
        let invocation = self.input.text_invocation(phase)?;
        if invocation.source() != geometry.source()
            || invocation.tokens().capacity() != geometry.context_capacity()
            || invocation.tokens().vocabulary() != geometry.vocabulary()
            || invocation.tokens().len() > geometry.max_rows()
        {
            return Err(Error::State(
                "source materialization differs from static plan bounds".into(),
            ));
        }

        let mut bound = (*self.plan).clone();
        if bound.text_invocation.is_some()
            || bound.binding_metadata.is_some()
            || bound.source_provenance.len() != bound.values().len()
            || bound.source_provenance.iter().any(Option::is_some)
        {
            return Err(Error::State(
                "source template already carries invocation-local state".into(),
            ));
        }

        for node_index in 0..bound.nodes.len() {
            let node = &bound.nodes[node_index];
            let (template, state) = match &node.operation {
                PlanOperation::SourceOperatorTemplate { descriptor, state } => {
                    ((**descriptor).clone(), *state)
                }
                _ => {
                    return Err(Error::State(
                        "source materialization contains non-template operation".into(),
                    ));
                }
            };
            if template.source() != geometry.source()
                || template.vocabulary() != geometry.vocabulary()
                || template.max_rows() != geometry.max_rows()
            {
                return Err(Error::State(
                    "source materialization template geometry differs".into(),
                ));
            }
            let descriptor = template.bind_runtime_invocation(&invocation)?;
            let input_elements = descriptor.input_elements()?;
            let output_elements = descriptor.output_elements()?;
            if input_elements.len() != node.inputs.len()
                || output_elements.len() != node.outputs.len()
                || node
                    .inputs
                    .iter()
                    .zip(input_elements)
                    .any(|(&id, elements)| {
                        bound
                            .values()
                            .get(id.0 as usize)
                            .and_then(|shape| shape.capacity_elements().ok())
                            .is_none_or(|capacity| elements > capacity)
                    })
                || node
                    .outputs
                    .iter()
                    .zip(output_elements)
                    .any(|(&id, elements)| {
                        bound
                            .values()
                            .get(id.0 as usize)
                            .and_then(|shape| shape.capacity_elements().ok())
                            .is_none_or(|capacity| elements > capacity)
                    })
            {
                return Err(Error::State(
                    "source materialization active extent exceeds static value".into(),
                ));
            }

            let inputs: Arc<[ValueId]> = node.inputs.clone().into();
            let outputs = node.outputs.clone();
            for (output_index, id) in outputs.iter().copied().enumerate() {
                let slot = bound
                    .source_provenance
                    .get_mut(id.0 as usize)
                    .ok_or_else(|| {
                        Error::State("source materialization output slot absent".into())
                    })?;
                if slot.is_some() {
                    return Err(Error::State(
                        "source materialization output producer duplicated".into(),
                    ));
                }
                *slot = Some(SourceValueProvenance {
                    invocation: invocation.clone(),
                    node_index,
                    output_index,
                    inputs: inputs.clone(),
                });
            }
            bound.nodes[node_index].operation = PlanOperation::SourceOperator {
                descriptor: Box::new(descriptor),
                state,
            };
        }

        if bound.source_provenance.iter().any(Option::is_none) {
            return Err(Error::State(
                "source materialization producer coverage incomplete".into(),
            ));
        }
        bound.text_invocation = Some(invocation);
        Ok(bound)
    }
}

/// One borrowed original invocation and declared phase. A copy does not
/// issue another token span, state root or execution permit.
#[derive(Clone, Copy, Debug)]
pub struct BoundTextCall<'a> {
    invocation: &'a BoundInvocation,
    phase: InvocationPhase,
}
impl<'a> BoundTextCall<'a> {
    pub fn invocation(self) -> &'a BoundInvocation {
        self.invocation
    }
    pub fn input(self) -> &'a InvocationInput {
        self.invocation.input()
    }
    pub fn phase(self) -> InvocationPhase {
        self.phase
    }
    pub fn same_call(self, other: Self) -> bool {
        std::ptr::eq(self.invocation, other.invocation) && self.phase == other.phase
    }
    /// Original materialization occurs only under the caller's admission.
    pub fn materialize(self) -> Result<ForwardPlan> {
        self.invocation.materialize_call(self.phase)
    }
}

pub use crate::numerics::NumericalContract;
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum SourceRetainedOrigin {
    Normalized { epsilon_bits: u32 },
    Gated,
}
/// Input teacher-major Q/K/V; output all Q rows, then K rows, then unchanged V rows.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SourceGroupedQkGeometry {
    pub heads: usize,
    pub width: usize,
    pub epsilon: f32,
    pub scale: f32,
}
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum SourceGamma {
    Direct,
    OnePlus,
}
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SourceRmsGeometry {
    pub width: usize,
    pub epsilon: f32,
    pub gamma: SourceGamma,
}
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SourceConvGeometry {
    pub qkv_channels: usize,
    pub z_channels: usize,
    pub coefficient_channels: usize,
    pub kernel: usize,
}
/// L2 Q/K normalization, recurrent FP32 accumulation, source SiLU output gate.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum GdnContract {
    // Prior arithmetic name: Vllm031CudaSm86L2SiluBf16V1.
    ReferenceCudaSm86L2SiluBf16V1,
    TorchCpuAvx2L2SiluBf16V1,
    /// Native batched F32 chunk products; original L2, solve and gate.
    HipRocBlasF32ChunkV1,
    /// Native batched F32 chunk products and unit-lower solve.
    HipRocBlasF32SolveV2,
}
impl GdnContract {
    pub fn for_numerical(numerical: NumericalContract) -> Self {
        match numerical {
            NumericalContract::HipRocBlasBf16MixedV1 => Self::HipRocBlasF32ChunkV1,
            NumericalContract::HipRocBlasBf16MixedV2 => Self::HipRocBlasF32SolveV2,
            contract if contract.uses_torch_mixed_operators() => Self::TorchCpuAvx2L2SiluBf16V1,
            _ => Self::ReferenceCudaSm86L2SiluBf16V1,
        }
    }
}
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SourceGdnGeometry {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_width: usize,
    pub value_width: usize,
    pub epsilon: f32,
    pub contract: GdnContract,
}
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SourceQkRotaryGeometry {
    pub attention: AttentionGeometry,
    pub rotary_dimensions: usize,
    pub theta: f32,
    pub epsilon: f32,
}
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum SourceAttentionMask {
    Causal,
}
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum SourceOperatorKind {
    /// Metadata import only; actual retained backing is authenticated by its owner.
    RetainedRows {
        width: usize,
        origin: SourceRetainedOrigin,
    },
    /// Pure finite window with zero prior history; no persistent state effect.
    CausalConvSiluZero {
        channels: usize,
        kernel: usize,
    },
    GroupedQkNormalize(SourceGroupedQkGeometry),
    EmbeddingRows,
    /// Matrices remain separate, in source concatenation order. Each original
    /// member's rows/axes/codec are explicit; no synthetic packed source name.
    Projection {
        selected_row: Option<usize>,
    },
    Rms(SourceRmsGeometry),
    ResidualRms(SourceRmsGeometry),
    CausalConvSplit {
        domain: ConvDomain,
        geometry: SourceConvGeometry,
    },
    GatedDelta {
        domain: RecurrentDomain,
        geometry: SourceGdnGeometry,
    },
    /// Packed query/gate then key then value; V remains the original strided tail.
    QkRmsRotaryGated(SourceQkRotaryGeometry),
    KvAppend {
        domain: KvDomain,
        key_width: usize,
        packed_value: TensorView,
    },
    /// Semantic attention operation. Physical execution may be provided by a
    /// ZeroGravity builtin kernel, FlashAttention, FlashInfer, AITER or another
    /// qualified backend without changing the model plan.
    Attention {
        domain: KvDomain,
        geometry: AttentionGeometry,
        scale: f32,
        mask: SourceAttentionMask,
    },
    Sigmoid {
        width: usize,
    },
    Multiply {
        width: usize,
    },
    SiluAndMul {
        width: usize,
    },
    StateCarry {
        slot: StateSlot,
    },
}
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum SourceStateAccess {
    None,
    Write(StateSlot),
    Read(StateSlot),
}
#[derive(Clone, Debug, PartialEq)]
pub struct SourceOperator {
    invocation: TextInvocation,
    semantics: Arc<SourceOperatorSemantics>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct SourceOperatorSemantics {
    kind: SourceOperatorKind,
    numerical: NumericalContract,
    matrices: Vec<SourceTensor>,
    parameters: Vec<SourceParameter>,
}

/// Static source operation geometry. It contains no row issuer, token IDs,
/// prompt length, root, node authority or execution permit.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceOperatorTemplate {
    source: SourceIdentity,
    vocabulary: usize,
    max_rows: usize,
    row_selection: SourceRowSelection,
    semantics: Arc<SourceOperatorSemantics>,
}
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum SourceRowSelection {
    AllActive,
    LastActive,
}
impl SourceOperatorTemplate {
    pub fn new(
        geometry: SourcePlanGeometry,
        row_selection: SourceRowSelection,
        kind: SourceOperatorKind,
        numerical: NumericalContract,
        matrices: Vec<SourceTensor>,
        parameters: Vec<SourceParameter>,
    ) -> Result<Self> {
        let source = geometry.source();
        let vocabulary = geometry.vocabulary();
        let max_rows = geometry.max_rows();
        if numerical.is_f32()
            || row_selection == SourceRowSelection::LastActive
                && !matches!(kind, SourceOperatorKind::Projection { selected_row: None })
        {
            return Err(Error::Unsupported(
                "invocation-free source operator template geometry/contract".into(),
            ));
        }
        // Reuse the established operator validator with a cold, disposable
        // shape witness. No invocation or token IDs are retained by this template.
        let rows = TokenSpan::new(
            TextCallGeometry::new(source, vocabulary, max_rows)?,
            0,
            vec![0; max_rows].into(),
        )?;
        let checked = SourceOperator::new(
            TextInvocation::new(rows, InvocationPhase::Prefill)?,
            kind,
            numerical,
            matrices,
            parameters,
        )?;
        Ok(Self {
            source,
            vocabulary,
            max_rows,
            row_selection,
            semantics: checked.semantics,
        })
    }
    pub fn source(&self) -> SourceIdentity {
        self.source
    }
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }
    pub fn row_selection(&self) -> SourceRowSelection {
        self.row_selection
    }
    pub fn kind(&self) -> SourceOperatorKind {
        self.semantics.kind
    }
    pub fn numerical_contract(&self) -> NumericalContract {
        self.semantics.numerical
    }
    pub fn matrices(&self) -> &[SourceTensor] {
        &self.semantics.matrices
    }
    pub fn parameters(&self) -> &[SourceParameter] {
        &self.semantics.parameters
    }
    pub fn state_access(&self) -> SourceStateAccess {
        use SourceOperatorKind::*;
        match self.kind() {
            CausalConvSplit { domain, .. } => SourceStateAccess::Write(StateSlot::Conv(domain)),
            GatedDelta { domain, .. } => SourceStateAccess::Write(StateSlot::Recurrent(domain)),
            KvAppend { domain, .. } => SourceStateAccess::Write(StateSlot::Kv(domain)),
            Attention { domain, .. } => SourceStateAccess::Read(StateSlot::Kv(domain)),
            StateCarry { slot } => SourceStateAccess::Write(slot),
            _ => SourceStateAccess::None,
        }
    }
    pub fn input_elements(&self) -> Result<Vec<usize>> {
        self.shape_witness()?.input_elements()
    }
    pub fn output_elements(&self) -> Result<Vec<usize>> {
        let mut output = self.shape_witness()?.output_elements()?;
        if self.row_selection == SourceRowSelection::LastActive {
            let [elements] = output.as_mut_slice() else {
                return Err(Error::State("last-active source output arity".into()));
            };
            *elements = elements
                .checked_div(self.max_rows)
                .filter(|n| *n > 0)
                .ok_or_else(|| Error::State("last-active source output extent".into()))?;
        }
        Ok(output)
    }
    fn shape_witness(&self) -> Result<SourceOperator> {
        let rows = TokenSpan::new(
            TextCallGeometry::new(self.source, self.vocabulary, self.max_rows)?,
            0,
            vec![0; self.max_rows].into(),
        )?;
        SourceOperator::new(
            TextInvocation::new(rows, InvocationPhase::Prefill)?,
            self.kind(),
            self.numerical_contract(),
            self.matrices().to_vec(),
            self.parameters().to_vec(),
        )
    }

    /// Bind runtime row geometry to this immutable source operator template.
    /// This grants mathematical geometry only, never execution or publication authority.
    pub fn bind_runtime_invocation(&self, invocation: &TextInvocation) -> Result<SourceOperator> {
        if invocation.source() != self.source
            || invocation.tokens().vocabulary() != self.vocabulary
            || invocation.tokens().len() > self.max_rows
        {
            return Err(Error::State(
                "source template invocation/token geometry differs".into(),
            ));
        }
        let kind = match (self.row_selection, self.kind()) {
            (
                SourceRowSelection::LastActive,
                SourceOperatorKind::Projection { selected_row: None },
            ) => SourceOperatorKind::Projection {
                selected_row: Some(
                    invocation
                        .tokens()
                        .len()
                        .checked_sub(1)
                        .ok_or_else(|| Error::State("source last-active row absent".into()))?,
                ),
            },
            (SourceRowSelection::LastActive, _) => {
                return Err(Error::State(
                    "source last-active binding requires projection".into(),
                ));
            }
            (
                SourceRowSelection::AllActive,
                SourceOperatorKind::Projection {
                    selected_row: Some(_),
                },
            ) => {
                return Err(Error::State(
                    "source all-active projection carries selected row".into(),
                ));
            }
            (
                SourceRowSelection::AllActive,
                SourceOperatorKind::KvAppend {
                    domain,
                    key_width,
                    mut packed_value,
                },
            ) => {
                packed_value.rows = invocation.tokens().len();
                SourceOperatorKind::KvAppend {
                    domain,
                    key_width,
                    packed_value,
                }
            }
            (SourceRowSelection::AllActive, kind) => kind,
        };
        SourceOperator::new(
            invocation.clone(),
            kind,
            self.numerical_contract(),
            self.matrices().to_vec(),
            self.parameters().to_vec(),
        )
    }
}

impl SourceOperator {
    pub fn new(
        invocation: TextInvocation,
        kind: SourceOperatorKind,
        numerical: NumericalContract,
        matrices: Vec<SourceTensor>,
        parameters: Vec<SourceParameter>,
    ) -> Result<Self> {
        let value = Self {
            invocation,
            semantics: Arc::new(SourceOperatorSemantics {
                kind,
                numerical,
                matrices,
                parameters,
            }),
        };
        value.validate()?;
        Ok(value)
    }
    pub fn invocation(&self) -> &TextInvocation {
        &self.invocation
    }
    pub fn kind(&self) -> SourceOperatorKind {
        self.semantics.kind
    }
    pub fn numerical_contract(&self) -> NumericalContract {
        self.semantics.numerical
    }
    pub fn matrices(&self) -> &[SourceTensor] {
        &self.semantics.matrices
    }
    pub fn parameters(&self) -> &[SourceParameter] {
        &self.semantics.parameters
    }
    pub fn shares_semantics(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.semantics, &other.semantics)
    }
    pub fn state_access(&self) -> SourceStateAccess {
        use SourceOperatorKind::*;
        match self.kind() {
            CausalConvSplit { domain, .. } => SourceStateAccess::Write(StateSlot::Conv(domain)),
            GatedDelta { domain, .. } => SourceStateAccess::Write(StateSlot::Recurrent(domain)),
            KvAppend { domain, .. } => SourceStateAccess::Write(StateSlot::Kv(domain)),
            Attention { domain, .. } => SourceStateAccess::Read(StateSlot::Kv(domain)),
            StateCarry { slot } => SourceStateAccess::Write(slot),
            _ => SourceStateAccess::None,
        }
    }
    fn product(a: usize, b: usize) -> Result<usize> {
        a.checked_mul(b)
            .filter(|n| *n > 0)
            .ok_or_else(|| Error::Limit("source operator positive product".into()))
    }
    fn sum(a: usize, b: usize) -> Result<usize> {
        a.checked_add(b)
            .ok_or_else(|| Error::Limit("source operator sum".into()))
    }
    fn projection_extent(&self) -> Result<(usize, usize)> {
        let first = self
            .matrices()
            .first()
            .ok_or_else(|| Error::Malformed("source projection members absent".into()))?;
        let mut rows = 0usize;
        for matrix in self.matrices() {
            if matrix.columns != first.columns {
                return Err(Error::Malformed(
                    "source concatenation input columns differ".into(),
                ));
            }
            rows = Self::sum(rows, matrix.rows)?;
        }
        Ok((first.columns, rows))
    }
    fn parameter(
        &self,
        index: usize,
        kinds: &[StoredTensorEncoding],
        shape: &[usize],
    ) -> Result<()> {
        let p = self
            .parameters()
            .get(index)
            .ok_or_else(|| Error::Malformed("source operator parameter absent".into()))?;
        let count = shape
            .iter()
            .try_fold(1usize, |n, width| Self::product(n, *width))?;
        let element_bytes = match p.kind {
            StoredTensorEncoding::Scalar(crate::encoding::ScalarDType::Bf16) => 2,
            StoredTensorEncoding::Scalar(crate::encoding::ScalarDType::F32) => 4,
            _ => {
                return Err(Error::Unsupported(
                    "source operator original parameter codec".into(),
                ));
            }
        };
        if !kinds.contains(&p.kind)
            || p.shape.iter().copied().ne(shape.iter().map(|n| *n as u64))
            || p.bytes != Self::product(count, element_bytes)?
        {
            return Err(Error::Malformed(
                "source parameter exact codec/shape/bytes".into(),
            ));
        }
        Ok(())
    }
    pub fn validate(&self) -> Result<()> {
        use SourceOperatorKind::*;
        if self.numerical_contract().is_f32() {
            return quantized::validate(self);
        }
        if matches!(
            self.kind(),
            RetainedRows { .. } | CausalConvSiluZero { .. } | GroupedQkNormalize(_)
        ) || matches!(self.kind(), Rms(g) | ResidualRms(g) if g.gamma != SourceGamma::OnePlus)
        {
            return Err(Error::Unsupported("BF16 source kind/gamma contract".into()));
        }
        if self.matrices().len() > 3 || self.parameters().len() > 3 {
            return Err(Error::Limit(
                "source operator bounded ordered members".into(),
            ));
        }
        for matrix in self.matrices() {
            if matrix.source != self.invocation.source() {
                return Err(Error::State("source operator matrix owner differs".into()));
            }
            typed::validate_bf16_matrix(matrix)?;
            matrix.packed_bytes()?;
        }
        for parameter in self.parameters() {
            if parameter.source != self.invocation.source() || parameter.name.is_empty() {
                return Err(Error::State(
                    "source operator parameter owner/name differs".into(),
                ));
            }
        }
        let (matrices, parameters) = match self.kind() {
            RetainedRows { .. } | CausalConvSiluZero { .. } | GroupedQkNormalize(_) => {
                unreachable!("separate F32 contract")
            }
            EmbeddingRows => {
                let matrix = self
                    .matrices()
                    .first()
                    .ok_or_else(|| Error::Malformed("source embedding absent".into()))?;
                if matrix.rows != self.invocation.tokens.vocabulary() {
                    return Err(Error::State("source embedding actual vocabulary".into()));
                }
                (1, 0)
            }
            Projection { selected_row } => {
                self.projection_extent()?;
                if selected_row.is_some_and(|row| row >= self.invocation.tokens.len()) {
                    return Err(Error::Malformed(
                        "source projection selected actual row".into(),
                    ));
                }
                (self.matrices().len(), 0)
            }
            Rms(geometry) | ResidualRms(geometry) => {
                if !geometry.epsilon.is_finite() || geometry.epsilon <= 0.0 {
                    return Err(Error::Malformed("source RMS epsilon".into()));
                }
                self.parameter(
                    0,
                    &[
                        StoredTensorEncoding::Scalar(crate::encoding::ScalarDType::Bf16),
                        StoredTensorEncoding::Scalar(crate::encoding::ScalarDType::F32),
                    ],
                    &[geometry.width],
                )?;
                (0, 1)
            }
            CausalConvSplit { geometry, .. } => {
                Self::product(geometry.z_channels, self.invocation.tokens.len())?;
                Self::product(geometry.coefficient_channels, self.invocation.tokens.len())?;
                self.parameter(
                    0,
                    &[StoredTensorEncoding::Scalar(
                        crate::encoding::ScalarDType::Bf16,
                    )],
                    &[geometry.qkv_channels, 1, geometry.kernel],
                )?;
                (0, 1)
            }
            GatedDelta { geometry, .. } => {
                let expected = GdnContract::for_numerical(self.numerical_contract());
                if geometry.contract != expected {
                    return Err(Error::Unsupported(
                        "source GDN arithmetic contract differs".into(),
                    ));
                }
                if geometry.key_heads == 0
                    || geometry.value_heads == 0
                    || !geometry.value_heads.is_multiple_of(geometry.key_heads)
                    || !geometry.epsilon.is_finite()
                    || geometry.epsilon <= 0.0
                {
                    return Err(Error::Malformed("source gated delta geometry".into()));
                }
                Self::product(geometry.key_heads, geometry.key_width)?;
                Self::product(geometry.value_heads, geometry.value_width)?;
                // Preserve actual source storage; backends validate or convert
                // each parameter to their executable ABI without changing this descriptor.
                let scalar_kinds = &[
                    StoredTensorEncoding::Scalar(crate::encoding::ScalarDType::Bf16),
                    StoredTensorEncoding::Scalar(crate::encoding::ScalarDType::F32),
                ];
                self.parameter(0, scalar_kinds, &[geometry.value_heads])?;
                self.parameter(
                    1,
                    &[StoredTensorEncoding::Scalar(
                        crate::encoding::ScalarDType::Bf16,
                    )],
                    &[geometry.value_heads],
                )?;
                self.parameter(2, scalar_kinds, &[geometry.value_width])?;
                (0, 3)
            }
            QkRmsRotaryGated(geometry) => {
                geometry.attention.validate()?;
                if geometry.rotary_dimensions == 0
                    || !geometry.rotary_dimensions.is_multiple_of(2)
                    || geometry.rotary_dimensions > geometry.attention.width
                    || !geometry.theta.is_finite()
                    || geometry.theta <= 1.0
                    || !geometry.epsilon.is_finite()
                    || geometry.epsilon <= 0.0
                {
                    return Err(Error::Malformed("source QK RMS/rotary geometry".into()));
                }
                for index in 0..2 {
                    self.parameter(
                        index,
                        &[StoredTensorEncoding::Scalar(
                            crate::encoding::ScalarDType::Bf16,
                        )],
                        &[geometry.attention.width],
                    )?;
                }
                (0, 2)
            }
            KvAppend {
                key_width,
                packed_value,
                ..
            } => {
                if packed_value.rows != self.invocation.tokens.len()
                    || packed_value.width != key_width
                {
                    return Err(Error::Malformed(
                        "source KV original packed value rows/width".into(),
                    ));
                }
                packed_value.validate(Self::product(
                    self.invocation.tokens.len(),
                    packed_value.row_stride,
                )?)?;
                (0, 0)
            }
            Attention {
                geometry, scale, ..
            } => {
                geometry.validate()?;
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(Error::Malformed("source attention scale".into()));
                }
                (0, 0)
            }
            Sigmoid { width } | Multiply { width } | SiluAndMul { width } => {
                Self::product(self.invocation.tokens.len(), width)?;
                (0, 0)
            }
            StateCarry { .. } => (0, 0),
        };
        if self.matrices().len() != matrices || self.parameters().len() != parameters {
            return Err(Error::Malformed(
                "source operator exact member arity".into(),
            ));
        }
        self.input_elements()?;
        self.output_elements()?;
        Ok(())
    }
    pub fn input_elements(&self) -> Result<Vec<usize>> {
        use SourceOperatorKind::*;
        let n = self.invocation.tokens.len();
        let p = Self::product;
        let values = match self.kind() {
            EmbeddingRows | StateCarry { .. } | RetainedRows { .. } => vec![],
            CausalConvSiluZero { channels, .. } => vec![p(n, channels)?],
            GroupedQkNormalize(g) => vec![p(n, p(3, p(g.heads, g.width)?)?)?],
            Projection { .. } => vec![p(n, self.projection_extent()?.0)?],
            Rms(g) => vec![p(n, g.width)?],
            ResidualRms(g) => vec![p(n, g.width)?; 2],
            CausalConvSplit { geometry: g, .. } => vec![
                p(n, Self::sum(g.qkv_channels, g.z_channels)?)?,
                p(n, g.coefficient_channels)?,
            ],
            GatedDelta { geometry: g, .. } => {
                let key = p(g.key_heads, g.key_width)?;
                let value = p(g.value_heads, g.value_width)?;
                vec![
                    p(n, Self::sum(p(2, key)?, value)?)?,
                    p(n, value)?,
                    p(n, p(2, g.value_heads)?)?,
                ]
            }
            QkRmsRotaryGated(g) => {
                let (query, kv) = g.attention.validate()?;
                vec![p(n, p(2, Self::sum(query, kv)?)?)?]
            }
            KvAppend {
                key_width,
                packed_value,
                ..
            } => vec![p(n, key_width)?, p(n, packed_value.row_stride)?],
            Attention { geometry, .. } => vec![p(n, geometry.validate()?.0)?],
            Sigmoid { width } | SiluAndMul { width } => vec![p(
                n,
                if matches!(self.kind(), SiluAndMul { .. }) {
                    p(2, width)?
                } else {
                    width
                },
            )?],
            Multiply { width } => vec![p(n, width)?; 2],
        };
        Ok(values)
    }
    pub fn output_elements(&self) -> Result<Vec<usize>> {
        use SourceOperatorKind::*;
        let n = self.invocation.tokens.len();
        let p = Self::product;
        let values = match self.kind() {
            RetainedRows { width, .. } => vec![p(n, width)?],
            CausalConvSiluZero { channels, .. } => vec![p(n, channels)?],
            GroupedQkNormalize(g) => vec![p(n, p(3, p(g.heads, g.width)?)?)?],
            EmbeddingRows => vec![p(
                n,
                self.matrices()
                    .first()
                    .ok_or_else(|| Error::Malformed("source embedding absent".into()))?
                    .columns,
            )?],
            Projection { selected_row } => vec![p(
                if selected_row.is_some() { 1 } else { n },
                self.projection_extent()?.1,
            )?],
            Rms(g) => vec![p(n, g.width)?],
            ResidualRms(g) => vec![p(n, g.width)?; 2],
            CausalConvSplit { geometry: g, .. } => vec![p(n, g.qkv_channels)?, p(n, g.z_channels)?],
            GatedDelta { geometry: g, .. } => vec![p(n, p(g.value_heads, g.value_width)?)?],
            QkRmsRotaryGated(g) => {
                let (query, kv) = g.attention.validate()?;
                vec![p(n, query)?, p(n, kv)?, p(n, query)?]
            }
            KvAppend { .. } | StateCarry { .. } => vec![],
            Attention { geometry, .. } => vec![p(n, geometry.validate()?.0)?],
            Sigmoid { width } | Multiply { width } | SiluAndMul { width } => vec![p(n, width)?],
        };
        Ok(values)
    }
}

/// Immutable producer minted by the single builder, independent of family roles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceValueProvenance {
    invocation: TextInvocation,
    node_index: usize,
    output_index: usize,
    inputs: Arc<[ValueId]>,
}
impl SourceValueProvenance {
    pub fn invocation(&self) -> &TextInvocation {
        &self.invocation
    }
    pub fn node_index(&self) -> usize {
        self.node_index
    }
    pub fn output_index(&self) -> usize {
        self.output_index
    }
    pub fn inputs(&self) -> &[ValueId] {
        &self.inputs
    }
}

impl PlanBuilder {
    /// Call-free source arithmetic template. Runtime IDs/base/row count are
    /// bound to the finished shared plan and never copied into its nodes.
    pub fn new_source_template(
        geometry: SourcePlanGeometry,
        required: Vec<StateSlot>,
    ) -> Result<Self> {
        Self::new_source_template_with_contract(
            geometry,
            required,
            NumericalContract::CudaSm86Bf16ReferenceV1,
        )
    }
    /// Same recorder/issuers; selecting arithmetic grants no backend capability.
    pub fn new_source_template_with_contract(
        geometry: SourcePlanGeometry,
        required: Vec<StateSlot>,
        numerical: NumericalContract,
    ) -> Result<Self> {
        if numerical.is_f32()
            || (geometry.projection_reference_rows().is_some()
                && numerical != NumericalContract::HipRocBlasBf16MixedV2)
        {
            return Err(Error::Unsupported(
                "source template BF16 arithmetic contract".into(),
            ));
        }
        let mut builder = Self::new_inner(
            geometry.source(),
            geometry.context_capacity(),
            required,
            false,
            numerical.program_profile(),
            false,
        )?;
        if numerical.uses_torch_mixed_operators() {
            builder.standalone_exp = Some(StandaloneExpProfile::MklExHaSse2HaFtzOffNormalV1);
        }
        builder.source_template = Some(geometry);
        Ok(builder)
    }
    pub fn record_source_template(
        &mut self,
        name: &str,
        descriptor: &SourceOperatorTemplate,
        inputs: &[PlanValue],
    ) -> Result<Vec<PlanValue>> {
        record_template(self, name, descriptor, inputs)
    }
    /// Complete source arithmetic without a frontier/logits publication capability.
    pub fn new_source_program(
        invocation: TextInvocation,
        required: Vec<StateSlot>,
    ) -> Result<Self> {
        Self::new_source_program_with_contract(
            invocation,
            required,
            NumericalContract::CudaSm86Bf16ReferenceV1,
        )
    }
    pub fn new_source_program_with_contract(
        invocation: TextInvocation,
        required: Vec<StateSlot>,
        numerical: NumericalContract,
    ) -> Result<Self> {
        if numerical.is_f32() {
            return Err(Error::Unsupported(
                "source program BF16 arithmetic contract".into(),
            ));
        }
        let mut builder = Self::new_inner(
            invocation.source(),
            invocation.tokens().capacity(),
            required,
            false,
            numerical.program_profile(),
            false,
        )?;
        if numerical.uses_torch_mixed_operators() {
            builder.standalone_exp = Some(StandaloneExpProfile::MklExHaSse2HaFtzOffNormalV1);
        }
        builder.text_invocation = Some(invocation);
        Ok(builder)
    }
    pub fn record_source_operator(
        &mut self,
        name: &str,
        descriptor: &SourceOperator,
        inputs: &[PlanValue],
    ) -> Result<Vec<PlanValue>> {
        record_named(self, name, descriptor, inputs)
    }
    pub fn text_invocation(&self) -> Option<&TextInvocation> {
        self.text_invocation.as_ref()
    }
    pub fn source(&self) -> SourceIdentity {
        self.source
    }
    pub fn numerical_profile(&self) -> NumericalProfile {
        self.profile
    }
    pub fn nodes(&self) -> &[PlanNode] {
        &self.nodes
    }
    pub fn values(&self) -> &[ValueShape] {
        &self.values
    }
    pub fn precisions(&self) -> &[ActivationPrecision] {
        &self.precisions
    }
    pub fn constants(&self) -> &[StaticVector] {
        &self.constants
    }
    pub fn required_domains(&self) -> &BTreeSet<StateSlot> {
        &self.required
    }
    pub fn proposed_domains(&self) -> &BTreeMap<StateSlot, StateVersion> {
        &self.domains
    }
    pub fn has_advanced(&self) -> bool {
        self.advanced.is_some()
    }
    pub fn is_operator_slice(&self) -> bool {
        self.operator_slice
    }
    pub fn current_state(&self, slot: StateSlot) -> Result<StateVersion> {
        self.current(slot)
    }
    pub fn validate_value(&self, value: &PlanValue) -> Result<()> {
        if value.owner != self.owner
            || self.values.get(value.id.0 as usize) != Some(&value.shape)
            || value.elements != value.shape.capacity_elements()?
            || self.precisions.get(value.id.0 as usize) != Some(&value.precision)
        {
            return Err(Error::State(
                "foreign or malformed source program value".into(),
            ));
        }
        Ok(())
    }
    pub fn source_value_provenance(
        &self,
        value: &PlanValue,
    ) -> Result<Option<&SourceValueProvenance>> {
        self.validate_value(value)?;
        self.source_provenance
            .get(value.id.0 as usize)
            .map(Option::as_ref)
            .ok_or_else(|| Error::State("source program producer coverage".into()))
    }
    pub fn finish_source_template(self, logits: PlanValue) -> Result<ForwardPlan> {
        if self.source_template.is_none()
            || self.text_invocation.is_some()
            || self.advanced.is_some()
            || self.operator_slice
            || self.required.len() != self.domains.len()
            || self
                .required
                .iter()
                .any(|slot| self.domains.get(slot).is_none_or(|v| v.ordinal != 1))
            || logits.owner != self.owner
            || self.values.get(logits.id.0 as usize) != Some(&logits.shape)
            || self.precisions.get(logits.id.0 as usize) != Some(&logits.precision)
        {
            return Err(Error::State(
                "incomplete invocation-free source arithmetic proposal".into(),
            ));
        }
        let state_node_count = self.nodes.len().checked_sub(1).ok_or_else(|| {
            Error::State("invocation-free source plan final output node absent".into())
        })?;
        let Some(last) = self.nodes.last() else {
            unreachable!("checked nonempty plan")
        };
        let PlanOperation::SourceOperatorTemplate { descriptor, .. } = &last.operation else {
            return Err(Error::State(
                "invocation-free final output operation".into(),
            ));
        };
        if last.outputs.as_slice() != [logits.id]
            || last.state.is_some()
            || descriptor.row_selection() != SourceRowSelection::LastActive
        {
            return Err(Error::State(
                "invocation-free plan requires one final last-active output".into(),
            ));
        }
        Ok(ForwardPlan {
            binding_metadata: None,
            text_invocation: None,
            source_provenance: self.source_provenance,
            nodes: self.nodes,
            semantics: Arc::new(ForwardPlanSemantics {
                metadata: None,
                checkpoint_revision: None,
                source_template: self.source_template,
                source: self.source,
                profile: self.profile,
                standalone_exp: self.standalone_exp,
                bf16_text: self.bf16_text,
                operator_slice: false,
                precisions: self.precisions,
                prefix_capacity: self.prefix_capacity,
                values: self.values,
                constants: self.constants,
                required_domains: self.required.into_iter().collect(),
                proposed_domains: self.domains.into_values().collect(),
                logits: Some(logits.id),
                frontier_delta: 0,
                state_node_count,
            }),
        })
    }
    pub fn finish_source_program(self) -> Result<ForwardPlan> {
        if self.text_invocation.is_none()
            || self.advanced.is_some()
            || self.operator_slice
            || self.required.len() != self.domains.len()
            || self
                .required
                .iter()
                .any(|slot| self.domains.get(slot).is_none_or(|v| v.ordinal != 1))
        {
            return Err(Error::State(
                "incomplete source arithmetic state proposal".into(),
            ));
        }
        let state_node_count = self.nodes.len();
        Ok(ForwardPlan {
            binding_metadata: None,
            text_invocation: self.text_invocation,
            source_provenance: self.source_provenance,
            nodes: self.nodes,
            semantics: Arc::new(ForwardPlanSemantics {
                metadata: None,
                checkpoint_revision: None,
                source_template: self.source_template,
                source: self.source,
                profile: self.profile,
                standalone_exp: self.standalone_exp,
                bf16_text: self.bf16_text,
                operator_slice: false,
                precisions: self.precisions,
                prefix_capacity: self.prefix_capacity,
                values: self.values,
                constants: self.constants,
                required_domains: self.required.into_iter().collect(),
                proposed_domains: self.domains.into_values().collect(),
                logits: None,
                frontier_delta: 0,
                state_node_count,
            }),
        })
    }
}
impl ForwardPlan {
    pub fn source_plan_geometry(&self) -> Option<SourcePlanGeometry> {
        self.source_template
    }

    /// Source model's explicit stable semantic revision. Not authentication,
    /// a provider permit, a buffer import receipt or a local source identity.
    /// Declare once on the original completed template, before it is shared.
    pub fn declare_checkpoint_revision(
        &mut self,
        revision: crate::identity::ArtifactDigest,
    ) -> Result<()> {
        if self.source_plan_geometry().is_none()
            || self.text_invocation.is_some()
            || self.is_operator_slice()
        {
            return Err(Error::State(
                "checkpoint revision requires original source template".into(),
            ));
        }
        let semantics = Arc::get_mut(&mut self.semantics)
            .ok_or_else(|| Error::State("checkpoint revision must precede sharing".into()))?;
        if semantics.checkpoint_revision.is_some() {
            return Err(Error::State("checkpoint revision already declared".into()));
        }
        semantics.checkpoint_revision = Some(revision);
        Ok(())
    }

    pub fn checkpoint_revision(&self) -> Option<crate::identity::ArtifactDigest> {
        self.checkpoint_revision
    }

    pub fn bind_invocation(self: &Arc<Self>, input: InvocationInput) -> Result<BoundInvocation> {
        let geometry = self
            .source_template
            .ok_or_else(|| Error::State("not an invocation-free source plan".into()))?;
        if self.text_invocation.is_some()
            || self.is_operator_slice()
            || self.frontier_delta() != 0
            || self.logits().is_none()
            || input.source() != geometry.source()
            || input.geometry().vocabulary() != geometry.vocabulary()
            || input.geometry().capacity() != geometry.context_capacity()
            || input.token_count() > geometry.max_rows()
            || input.frontier() > geometry.context_capacity()
        {
            return Err(Error::State(
                "source invocation differs from static plan bounds".into(),
            ));
        }
        Ok(BoundInvocation {
            plan: self.clone(),
            input,
        })
    }
    pub fn text_invocation(&self) -> Option<&TextInvocation> {
        self.text_invocation.as_ref()
    }
    pub fn source_value_provenance(&self, id: ValueId) -> Result<Option<&SourceValueProvenance>> {
        if self.values.get(id.0 as usize).is_none() {
            return Err(Error::State("foreign source program value ID".into()));
        }
        self.source_provenance
            .get(id.0 as usize)
            .map(Option::as_ref)
            .ok_or_else(|| Error::State("source program producer coverage".into()))
    }
    /// Same mathematical layout only. The model owner authenticates its finite
    /// workload/source and actual per-token root before this metadata operation.
    pub fn rebind_text_invocation(&self, invocation: TextInvocation) -> Result<Self> {
        let prior = self
            .text_invocation
            .as_ref()
            .ok_or_else(|| Error::State("not source arithmetic record".into()))?;
        if !prior.same_layout(&invocation) {
            return Err(Error::State("text invocation layout differs".into()));
        }
        let mut bound = self.clone();
        bound.binding_metadata = None;
        for node in &mut bound.nodes {
            let PlanOperation::SourceOperator { descriptor, .. } = &mut node.operation else {
                return Err(Error::State(
                    "source rebind contains foreign operation".into(),
                ));
            };
            if descriptor.invocation != *prior {
                return Err(Error::State("source rebind node issuer differs".into()));
            }
            descriptor.invocation = invocation.clone();
        }
        for tag in &mut bound.source_provenance {
            let tag = tag
                .as_mut()
                .ok_or_else(|| Error::State("source rebind producer absent".into()))?;
            if tag.invocation != *prior {
                return Err(Error::State("source rebind producer issuer differs".into()));
            }
            tag.invocation = invocation.clone();
        }
        bound.text_invocation = Some(invocation);
        Ok(bound)
    }
    pub fn shares_semantics(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.semantics, &other.semantics)
    }
    /// Retain an existing source-owned host charge; this grants no eligibility.
    pub fn retain_prepared_metadata(
        mut self,
        metadata: crate::resource_arbiter::HostWorkspace,
    ) -> Result<Self> {
        if metadata.source_identity() != self.source() || metadata.bytes() == 0 {
            return Err(Error::State(
                "prepared source plan metadata owner/extent".into(),
            ));
        }
        let semantics = Arc::get_mut(&mut self.semantics)
            .ok_or_else(|| Error::State("prepared metadata must precede sharing".into()))?;
        if semantics.metadata.is_some() {
            return Err(Error::State("prepared metadata already retained".into()));
        }
        semantics.metadata = Some(Arc::new(PreparedPlanMetadata(metadata)));
        Ok(self)
    }
    /// Existing source-owned charge, shared with the immutable plan semantics.
    pub fn prepared_metadata_bytes(&self) -> Option<usize> {
        self.semantics
            .metadata
            .as_ref()
            .map(|metadata| metadata.0.bytes())
    }
    /// Charge invocation-local nodes/provenance separately from shared semantics.
    /// Replacement releases only the previous local charge; no eligibility grant.
    pub fn retain_binding_metadata(
        mut self,
        metadata: crate::resource_arbiter::HostWorkspace,
    ) -> Result<Self> {
        if metadata.source_identity() != self.source()
            || metadata.bytes() < self.source_binding_metadata_bytes()?
        {
            return Err(Error::State("source binding metadata owner/extent".into()));
        }
        self.binding_metadata = Some(Arc::new(PreparedPlanMetadata(metadata)));
        Ok(self)
    }
    pub fn source_binding_metadata_bytes(&self) -> Result<usize> {
        let overflow = || Error::Limit("source binding metadata extent".into());
        let boxes = self.nodes.iter().try_fold(0usize, |sum, node| {
            let PlanOperation::SourceOperator { descriptor, .. } = &node.operation else {
                return Err(Error::State("source binding foreign operation".into()));
            };
            sum.checked_add(std::mem::size_of_val(&**descriptor))
                .ok_or_else(overflow)
        })?;
        let nodes = self
            .nodes
            .capacity()
            .checked_mul(std::mem::size_of::<PlanNode>())
            .ok_or_else(overflow)?;
        let tags = self
            .source_provenance
            .capacity()
            .checked_mul(std::mem::size_of::<Option<SourceValueProvenance>>())
            .ok_or_else(overflow)?;
        boxes
            .checked_add(nodes)
            .and_then(|v| v.checked_add(tags))
            .ok_or_else(overflow)
    }
}
fn matches_numerical(builder: &PlanBuilder, numerical: NumericalContract) -> bool {
    builder.profile == numerical.program_profile()
        && (!numerical.uses_torch_mixed_operators()
            || builder.standalone_exp == Some(StandaloneExpProfile::MklExHaSse2HaFtzOffNormalV1))
}

pub(super) fn template_precision(
    builder: &PlanBuilder,
    descriptor: &SourceOperatorTemplate,
    inputs: &[PlanValue],
) -> Result<ActivationPrecision> {
    descriptor.shape_witness()?.validate()?;
    let geometry = builder
        .source_template
        .ok_or_else(|| Error::State("source template builder geometry absent".into()))?;
    if builder.text_invocation.is_some()
        || !matches_numerical(builder, descriptor.numerical_contract())
        || builder.source != descriptor.source()
        || descriptor.source() != geometry.source()
        || descriptor.vocabulary() != geometry.vocabulary()
        || descriptor.max_rows() != geometry.max_rows()
        || inputs.len() != descriptor.input_elements()?.len()
    {
        return Err(Error::Unsupported(
            "source template numerical/source/arity contract".into(),
        ));
    }
    for (input, elements) in inputs.iter().zip(descriptor.input_elements()?) {
        builder.validate_value(input)?;
        if input.precision != ActivationPrecision::Bf16WidenedF32
            || input.shape != ValueShape::Vector(elements)
            || input.elements != elements
        {
            return Err(Error::State("source template dense BF16 producer".into()));
        }
    }
    Ok(ActivationPrecision::Bf16WidenedF32)
}

pub(super) fn precision(
    builder: &PlanBuilder,
    descriptor: &SourceOperator,
    inputs: &[PlanValue],
) -> Result<ActivationPrecision> {
    descriptor.validate()?;
    if descriptor.numerical_contract().is_f32() {
        return quantized::precision(builder, descriptor, inputs);
    }
    if !matches_numerical(builder, descriptor.numerical_contract())
        || !(builder.operator_slice || builder.text_invocation.is_some())
        || builder.source != descriptor.invocation.source()
        || builder
            .text_invocation
            .as_ref()
            .is_some_and(|invocation| *invocation != descriptor.invocation)
        || inputs.len() != descriptor.input_elements()?.len()
    {
        return Err(Error::Unsupported(
            "source operator numerical/invocation/source/arity contract".into(),
        ));
    }
    for (input, elements) in inputs.iter().zip(descriptor.input_elements()?) {
        builder.validate_value(input)?;
        if input.precision != ActivationPrecision::Bf16WidenedF32
            || input.shape != ValueShape::Vector(elements)
            || input.elements != elements
            || builder
                .source_value_provenance(input)?
                .is_none_or(|tag| tag.invocation != descriptor.invocation)
        {
            return Err(Error::State(
                "source operator same-invocation dense BF16 producer".into(),
            ));
        }
    }
    Ok(ActivationPrecision::Bf16WidenedF32)
}
pub(super) fn provenance(
    builder: &PlanBuilder,
    operation: &PlanOperation,
    inputs: &[PlanValue],
    output_index: usize,
) -> Result<Option<SourceValueProvenance>> {
    let PlanOperation::SourceOperator { descriptor, .. } = operation else {
        return Ok(None);
    };
    if output_index >= descriptor.output_elements()?.len() {
        return Err(Error::State("source producer output index".into()));
    }
    Ok(Some(SourceValueProvenance {
        invocation: descriptor.invocation.clone(),
        node_index: builder.nodes.len(),
        output_index,
        inputs: inputs.iter().map(|value| value.id).collect(),
    }))
}
fn record_template(
    builder: &mut PlanBuilder,
    name: &str,
    descriptor: &SourceOperatorTemplate,
    inputs: &[PlanValue],
) -> Result<Vec<PlanValue>> {
    template_precision(builder, descriptor, inputs)?;
    let (effect, state) = match descriptor.state_access() {
        SourceStateAccess::None => (None, None),
        SourceStateAccess::Write(slot) => (Some(builder.effect(slot)?), None),
        SourceStateAccess::Read(slot) => {
            let state = builder.current(slot)?;
            if state.ordinal != 1 {
                return Err(Error::State(
                    "source template attention requires appended KV".into(),
                ));
            }
            (None, Some(state))
        }
    };
    builder.record(
        name,
        PlanOperation::SourceOperatorTemplate {
            descriptor: Box::new(descriptor.clone()),
            state,
        },
        inputs,
        &descriptor
            .output_elements()?
            .into_iter()
            .map(ValueShape::Vector)
            .collect::<Vec<_>>(),
        effect,
    )
}

pub(super) fn record(
    builder: &mut PlanBuilder,
    descriptor: &SourceOperator,
    inputs: &[PlanValue],
) -> Result<Vec<PlanValue>> {
    record_named(builder, "source.operator", descriptor, inputs)
}
fn record_named(
    builder: &mut PlanBuilder,
    name: &str,
    descriptor: &SourceOperator,
    inputs: &[PlanValue],
) -> Result<Vec<PlanValue>> {
    precision(builder, descriptor, inputs)?;
    let (effect, state) = match descriptor.state_access() {
        SourceStateAccess::None => (None, None),
        SourceStateAccess::Write(slot) => (Some(builder.effect(slot)?), None),
        SourceStateAccess::Read(slot) => {
            let state = builder.current(slot)?;
            if state.ordinal != 1 {
                return Err(Error::State(
                    "source attention requires private appended KV version".into(),
                ));
            }
            (None, Some(state))
        }
    };
    builder.record(
        name,
        PlanOperation::SourceOperator {
            descriptor: Box::new(descriptor.clone()),
            state,
        },
        inputs,
        &descriptor
            .output_elements()?
            .into_iter()
            .map(ValueShape::Vector)
            .collect::<Vec<_>>(),
        effect,
    )
}

#[cfg(test)]
mod tests;
