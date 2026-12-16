//! Native projections over retained original plans and canonical regions.
use super::*;
use crate::service::Result;
use zerogravity_core::{
    accelerator::program::{SourceParameter, SourceTensor},
    semantic::{ClosedRegion, ForwardPlan, PlanNode, PlanOperation},
};

impl ProgramQuery {
    pub(crate) fn validate(&self) -> Result<()> {
        if self.limit == 0 || self.limit > MAX_PROGRAM_PAGE {
            return Err(limit("program inspection page limit must be 1..=64"));
        }
        Ok(())
    }
    fn range(&self, count: usize) -> Result<Range<usize>> {
        self.validate()?;
        let start = match self.after {
            Some(after) if after < count => after + 1,
            Some(_) => {
                return Err(crate::Error::State(
                    "program inspection cursor outside original entries".into(),
                )
                .into());
            }
            None => 0,
        };
        Ok(start..start.saturating_add(self.limit).min(count))
    }
}

pub(crate) fn inspect_program(
    revision: RevisionRef,
    plan: &ForwardPlan,
    query: ProgramQuery,
) -> Result<ProgramPage> {
    let mut range = query.range(plan.nodes().len())?;
    let mut budget = Budget(1024);
    // Stop at complete nodes; a first oversized node refuses without copying.
    for index in range.clone() {
        let mut candidate = Budget(budget.0);
        if let Err(error) = preflight_node(&plan.nodes()[index], &mut candidate) {
            if index == range.start {
                return Err(error);
            }
            range.end = index;
            break;
        }
        budget = candidate;
    }
    let mut nodes = Vec::with_capacity(range.len());
    for index in range.clone() {
        let node = &plan.nodes()[index];
        nodes.push(ProgramNode {
            index,
            name: node.name.clone(),
            inputs: node
                .inputs
                .iter()
                .map(|&v| port(plan, v))
                .collect::<Result<_>>()?,
            outputs: node
                .outputs
                .iter()
                .map(|&v| port(plan, v))
                .collect::<Result<_>>()?,
            state_effect: node.state,
            operation: operation(plan, node),
        });
    }
    let page = ProgramPage {
        revision,
        node_count: plan.nodes().len(),
        value_count: plan.values().len(),
        state_node_count: plan.state_nodes().len(),
        numerical_profile: plan.numerical_profile(),
        standalone_exp_profile: plan.standalone_exp_profile(),
        nodes,
        next_after: next_after(&range, plan.nodes().len()),
    };
    check_serialized_size(&page)?;
    Ok(page)
}

pub(crate) fn inspect_region(
    revision: RevisionRef,
    model: RevisionRef,
    region: &ClosedRegion,
    query: ProgramQuery,
) -> Result<ProgramRegionInspection> {
    let counts = [
        region.inputs().len(),
        region.outputs().len(),
        region.state_inputs().len(),
        region.state_outputs().len(),
        region.observation_ports().len(),
    ];
    let count = counts
        .iter()
        .try_fold(0usize, |sum, &n| sum.checked_add(n))
        .ok_or_else(|| limit("region inspection entry count overflow"))?;
    let range = query.range(count)?;
    let mut ports = Vec::with_capacity(range.len());
    for index in range.clone() {
        let mut offset = index;
        let item = if offset < counts[0] {
            RegionPortView::Input(region.inputs()[offset])
        } else {
            offset -= counts[0];
            if offset < counts[1] {
                RegionPortView::Output(region.outputs()[offset])
            } else {
                offset -= counts[1];
                if offset < counts[2] {
                    RegionPortView::StateInput(region.state_inputs()[offset])
                } else {
                    offset -= counts[2];
                    if offset < counts[3] {
                        RegionPortView::StateOutput(region.state_outputs()[offset])
                    } else {
                        offset -= counts[3];
                        let observation = region.observation_ports()[offset];
                        RegionPortView::Observation {
                            node: observation.node,
                            port: observation.port,
                        }
                    }
                }
            }
        };
        ports.push(item);
    }
    let inspection = ProgramRegionInspection {
        revision,
        model,
        nodes: region.range(),
        input_count: counts[0],
        output_count: counts[1],
        state_input_count: counts[2],
        state_output_count: counts[3],
        observation_count: counts[4],
        invocation_ports: region.invocation_ports(),
        max_rows: region.max_rows(),
        numerical_profile: region.program().numerical_profile(),
        standalone_exp_profile: region.program().standalone_exp_profile(),
        ports,
        next_after: next_after(&range, count),
    };
    check_serialized_size(&inspection)?;
    Ok(inspection)
}

fn next_after(range: &Range<usize>, count: usize) -> Option<usize> {
    (range.end < count).then(|| range.end - 1)
}
fn port(plan: &ForwardPlan, value: ValueId) -> Result<ProgramPort> {
    let index = value.0 as usize;
    let shape =
        plan.values().get(index).copied().ok_or_else(|| {
            crate::Error::State("inspection value outside original recording".into())
        })?;
    let precision = plan.precisions().get(index).copied().ok_or_else(|| {
        crate::Error::State("inspection precision outside original recording".into())
    })?;
    Ok(ProgramPort {
        value,
        shape,
        precision,
    })
}
fn operation(plan: &ForwardPlan, node: &PlanNode) -> ProgramOperation {
    use PlanOperation::*;
    if let SourceOperatorTemplate { descriptor, state } = &node.operation {
        return ProgramOperation::SourceTemplate {
            operator: descriptor.kind(),
            numerical_contract: descriptor.numerical_contract(),
            rows: descriptor.row_selection(),
            vocabulary: descriptor.vocabulary(),
            max_rows: descriptor.max_rows(),
            source_matches_program: descriptor.source() == plan.source(),
            matrices: descriptor
                .matrices()
                .iter()
                .enumerate()
                .map(|(ordinal, tensor)| matrix(plan, ordinal, tensor))
                .collect(),
            parameters: descriptor
                .parameters()
                .iter()
                .enumerate()
                .map(|(ordinal, parameter)| parameter_metadata(plan, ordinal, parameter))
                .collect(),
            state_access: descriptor.state_access(),
            state_read: *state,
            invocation_ports: InvocationPorts::for_operator(descriptor.kind()).ok(),
            producer_observation_ports: !node.outputs.is_empty(),
        };
    }
    let (operation, state_read) = match &node.operation {
        SourceOperator { state, .. } => (ProgramOperationKind::SourceOperator, *state),
        TextMoe { .. } => (ProgramOperationKind::TextMoe, None),
        TextElementwise(_) => (ProgramOperationKind::TextElementwise, None),
        TextRotary { .. } => (ProgramOperationKind::TextRotary, None),
        TextWindowQk { state, .. } => (ProgramOperationKind::TextWindowQk, Some(*state)),
        TypedBulkF32Input { .. } => (ProgramOperationKind::TypedBulkF32Input, None),
        TypedBulkF32Matmul { .. } => (ProgramOperationKind::TypedBulkF32Matmul, None),
        TypedEmbed { .. } => (ProgramOperationKind::TypedEmbed, None),
        TypedProject { .. } => (ProgramOperationKind::TypedProject, None),
        TypedSourceStateRead { state, .. } => {
            (ProgramOperationKind::TypedSourceStateRead, Some(*state))
        }
        TypedSourceStateWrite { .. } => (ProgramOperationKind::TypedSourceStateWrite, None),
        TypedTorchGdn { .. } => (ProgramOperationKind::TypedTorchGdn, None),
        TypedTorchFullConvolution => (ProgramOperationKind::TypedTorchFullConvolution, None),
        TypedTorchAttention { .. } => (ProgramOperationKind::TypedTorchAttention, None),
        TypedCausalConvSilu { .. } => (ProgramOperationKind::TypedCausalConvSilu, None),
        TypedZeroCenteredRms { .. } => (ProgramOperationKind::TypedZeroCenteredRms, None),
        Embed { .. } => (ProgramOperationKind::Embed, None),
        Project { .. } => (ProgramOperationKind::Project, None),
        GgufScaledProject { .. } => (ProgramOperationKind::GgufScaledProject, None),
        View(_) => (ProgramOperationKind::View, None),
        Contiguous => (ProgramOperationKind::Contiguous, None),
        Rms { .. } => (ProgramOperationKind::Rms, None),
        Silu { .. } => (ProgramOperationKind::Silu, None),
        Add => (ProgramOperationKind::Add, None),
        SigmoidGate => (ProgramOperationKind::SigmoidGate, None),
        Conv { .. } => (ProgramOperationKind::Conv, None),
        Coefficients { .. } => (ProgramOperationKind::Coefficients, None),
        Recurrent { .. } => (ProgramOperationKind::Recurrent, None),
        KvPrefixGuard { state, .. } => (ProgramOperationKind::KvPrefixGuard, Some(*state)),
        Rope { .. } => (ProgramOperationKind::Rope, None),
        AppendKv => (ProgramOperationKind::AppendKv, None),
        AttentionQk { state, .. } => (ProgramOperationKind::AttentionQk, Some(*state)),
        AttentionSoftmax { .. } => (ProgramOperationKind::AttentionSoftmax, None),
        AttentionValue { state, .. } => (ProgramOperationKind::AttentionValue, Some(*state)),
        CheckFinite { .. } => (ProgramOperationKind::CheckFinite, None),
        Observe { .. } => (ProgramOperationKind::Observe, None),
        ObserveState { state, .. } => (ProgramOperationKind::ObserveState, Some(*state)),
        SourceOperatorTemplate { .. } => unreachable!(),
    };
    ProgramOperation::Other {
        operation,
        details_available: false,
        state_read,
    }
}
fn matrix(plan: &ForwardPlan, ordinal: usize, tensor: &SourceTensor) -> ProgramMatrix {
    ProgramMatrix {
        ordinal,
        name: tensor.name.clone(),
        source_matches_program: tensor.source == plan.source(),
        encoding: tensor.kind,
        axes: tensor.axes,
        columns: tensor.columns,
        rows: tensor.rows,
    }
}
fn parameter_metadata(
    plan: &ForwardPlan,
    ordinal: usize,
    parameter: &SourceParameter,
) -> ProgramParameter {
    ProgramParameter {
        ordinal,
        name: parameter.name.clone(),
        source_matches_program: parameter.source == plan.source(),
        encoding: parameter.kind,
        shape: parameter.shape.clone(),
        bytes: parameter.bytes,
    }
}

fn limit(message: &str) -> crate::control::ControlError {
    crate::Error::Limit(message.into()).into()
}
struct Budget(usize);
impl Budget {
    fn charge(&mut self, bytes: usize) -> Result<()> {
        self.0 = self
            .0
            .checked_add(bytes)
            .filter(|&n| n <= MAX_PROGRAM_METADATA_BYTES)
            .ok_or_else(|| limit("program inspection metadata byte bound"))?;
        Ok(())
    }
    fn name(&mut self, name: &str) -> Result<()> {
        if name.len() > MAX_PROGRAM_NAME_BYTES {
            return Err(limit("program inspection logical name byte bound"));
        }
        // JSON escaping expands one byte by at most six.
        self.charge(name.len() * 6)
    }
}
fn preflight_node(node: &PlanNode, budget: &mut Budget) -> Result<()> {
    if node.inputs.len() > MAX_PROGRAM_PORTS || node.outputs.len() > MAX_PROGRAM_PORTS {
        return Err(limit("program inspection node port bound"));
    }
    budget.charge(2048 + (node.inputs.len() + node.outputs.len()) * 256)?;
    budget.name(&node.name)?;
    if let PlanOperation::SourceOperatorTemplate { descriptor, .. } = &node.operation {
        if descriptor.matrices().len() > MAX_PROGRAM_OPERANDS
            || descriptor.parameters().len() > MAX_PROGRAM_OPERANDS
        {
            return Err(limit("program inspection learned operand count bound"));
        }
        for tensor in descriptor.matrices() {
            budget.charge(1024)?;
            budget.name(&tensor.name)?;
        }
        for parameter in descriptor.parameters() {
            if parameter.shape.len() > MAX_PROGRAM_PARAMETER_RANK {
                return Err(limit("program inspection parameter rank bound"));
            }
            budget.charge(1024 + parameter.shape.len() * 32)?;
            budget.name(&parameter.name)?;
        }
    }
    Ok(())
}
// Count serialized bytes without allocating another response-sized buffer.
fn check_serialized_size(value: &impl Serialize) -> Result<()> {
    struct Counter(usize);
    impl std::io::Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len())
                .filter(|&n| n <= MAX_PROGRAM_METADATA_BYTES)
                .ok_or_else(|| std::io::Error::other("inspection byte bound"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    serde_json::to_writer(Counter(0), value)
        .map_err(|_| limit("program inspection serialized metadata byte bound"))
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
