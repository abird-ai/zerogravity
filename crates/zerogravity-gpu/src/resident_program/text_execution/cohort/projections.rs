//! Closed projection → gated activation → projection edges on a shared flight.
use super::*;
use zerogravity_core::accelerator::program::{
    SourceOperatorTemplate, SourceRowSelection, ValueLifetime, ValueStoragePlan,
};

/// Neither compact intermediate can be read beyond its sole adjacent consumer.
pub(in crate::resident_program::text_execution) fn exclusive_ffn_edges(
    index: usize,
    nodes: &[PlanNode],
    lives: &[ValueLifetime],
) -> bool {
    let [gate, act, down] = nodes else {
        return false;
    };
    if nodes.iter().any(|n| {
        n.state.is_some()
            || matches!(
                &n.operation,
                PlanOperation::SourceOperatorTemplate { state: Some(_), .. }
                    | PlanOperation::SourceOperator { state: Some(_), .. }
            )
            || n.inputs.len() != 1
            || n.outputs.len() != 1
    }) {
        return false;
    }
    [(gate, act), (act, down)]
        .into_iter()
        .enumerate()
        .all(|(i, (a, b))| {
            a.outputs == b.inputs
                && lives.get(a.outputs[0].0 as usize).is_some_and(|life| {
                    life.producer == index + i && life.last_use == index + i + 1
                })
        })
}

/// Source-derived cold metadata within the admitted layout; no new activation or scratch.
pub(in crate::resident_program::text_execution) fn compact_starts(
    plan: &ForwardPlan,
    storage: &ValueStoragePlan<'_>,
) -> Vec<usize> {
    fn template(n: &PlanNode) -> Option<&SourceOperatorTemplate> {
        match &n.operation {
            PlanOperation::SourceOperatorTemplate {
                descriptor,
                state: None,
            } if descriptor.row_selection() == SourceRowSelection::AllActive => Some(descriptor),
            _ => None,
        }
    }
    // A tap is consumed at its producer, not necessarily reflected in last_use.
    // Pinned/escaped values retain a lifetime beyond the adjacent consumer.
    if plan.numerical_profile()
        != zerogravity_core::numerics::NumericalProfile::HipRocBlasBf16MixedV2
        || !storage.taps().is_empty()
    {
        return Vec::new();
    }
    plan.nodes()
        .windows(3)
        .enumerate()
        .filter_map(|(i, nodes)| {
            if i < plan.state_nodes().len() && i + 3 > plan.state_nodes().len()
                || !exclusive_ffn_edges(i, nodes, storage.lifetimes())
            {
                return None;
            }
            let gate = template(&nodes[0])?;
            let act = template(&nodes[1])?;
            let down = template(&nodes[2])?;
            let projection = SourceOperatorKind::Projection { selected_row: None };
            let SourceOperatorKind::SiluAndMul { width } = act.kind() else {
                return None;
            };
            let ([g, u], [d]) = (gate.matrices(), down.matrices()) else {
                return None;
            };
            (gate.kind() == projection
                && down.kind() == projection
                && g.rows == width
                && u.rows == width
                && d.columns == width
                && u.columns == g.columns
                && width.is_multiple_of(2)
                && g.columns.is_multiple_of(2)
                && d.rows.is_multiple_of(2)
                && Some(nodes[2].outputs[0]) != plan.logits())
            .then_some(i)
        })
        .collect()
}

/// Immediate ordered packed edges. The widened result remains materialized;
/// only the next projection may consume this flight's packed scratch prefix.
pub(in crate::resident_program::text_execution) fn packed_starts(plan: &ForwardPlan) -> Vec<usize> {
    if plan.numerical_profile()
        != zerogravity_core::numerics::NumericalProfile::HipRocBlasBf16MixedV2
    {
        return Vec::new();
    }
    plan.nodes()
        .windows(2)
        .enumerate()
        .filter_map(|(index, nodes)| {
            let [producer, consumer] = nodes else {
                return None;
            };
            let PlanOperation::SourceOperatorTemplate { descriptor: p, .. } = &producer.operation
            else {
                return None;
            };
            let PlanOperation::SourceOperatorTemplate {
                descriptor: c,
                state: None,
            } = &consumer.operation
            else {
                return None;
            };
            let width = match p.kind() {
                SourceOperatorKind::Rms(g) | SourceOperatorKind::ResidualRms(g) => g.width,
                SourceOperatorKind::GatedDelta { geometry, .. } => {
                    geometry.value_heads * geometry.value_width
                }
                _ => return None,
            };
            if !matches!(c.kind(), SourceOperatorKind::Projection { .. })
                || producer.outputs.is_empty()
                || consumer.inputs.as_slice() != &producer.outputs[..1]
                || consumer.outputs.len() != 1
                || c.matrices().is_empty()
                || c.matrices().iter().any(|m| m.columns != width)
                || width % 2 != 0
            {
                return None;
            }
            Some(index)
        })
        .collect()
}

impl Cold {
    /// A borrowed packed prefix for the immediately following projection.
    pub(in crate::resident_program::text_execution) fn packed_projection_output(
        &self,
        flight: &Flight<'_>,
        nodes: &[PlanNode],
        index: usize,
        descriptor: &SourceOperator,
        width: usize,
        packed: &ResidentLease,
    ) -> Result<Option<Handle>> {
        if descriptor.invocation().phase() != InvocationPhase::Decode
            || self.rocblas_workspace.is_none()
            || self
                .layout
                .packed_projection_starts
                .binary_search(&index)
                .is_err()
            || nodes.get(index + 1).is_none()
            || (matches!(descriptor.kind(), SourceOperatorKind::GatedDelta { .. })
                && !self.layout.silu_lookup)
        {
            return Ok(None);
        }
        let elements = descriptor.output_elements()?[0] * width;
        flight.require_accesses([(packed, DeviceAccess::Write)])?;
        Ok(Some(view(packed, 0, bytes(elements)? / 2)?))
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::resident_program::text_execution) fn compact_ffn(
        &self,
        flight: &mut Flight<'_>,
        nodes: &[PlanNode],
        [gate, act, down]: [&SourceOperator; 3],
        rows: usize,
        slots: &[ResidentLease],
        [packed, accumulation, flags]: [&ResidentLease; 3],
        pack_input: bool,
    ) -> Result<Option<usize>> {
        let Some(workspace) = &self.rocblas_workspace else {
            return Ok(None);
        };
        let SourceOperatorKind::SiluAndMul { width } = act.kind() else {
            return Ok(None);
        };
        let ([g, u], [d]) = (gate.matrices(), down.matrices()) else {
            return Ok(None);
        };
        if g.rows != width
            || !matches!(
                (gate.kind(), down.kind()),
                (
                    SourceOperatorKind::Projection { selected_row: None },
                    SourceOperatorKind::Projection { selected_row: None }
                )
            )
        {
            return Ok(None);
        }
        let [input_node, _, output_node] = nodes else {
            return Err(Error::State("compact projection node coverage".into()));
        };
        let input = input_node.inputs[0];
        let output = output_node.outputs[0];
        let input_lease = self.value_lease_in(slots, input)?;
        let output_lease = self.value_lease_in(slots, output)?;
        let input = view(input_lease, 0, bytes(g.columns * rows)?)?;
        let output = view(output_lease, 0, bytes(d.rows * rows)?)?;
        let bindings = Bf16ProjectionBindings {
            input: &input,
            input_lease,
            output: &output,
            output_lease,
            packed,
            accumulation,
            flags,
            status: &self.status,
            zero: &self.zero,
        };
        let table = if self.layout.silu_lookup {
            &self.tables[SILU_TABLE_INDEX]
        } else {
            &self.zero
        };
        let weights = [g, u, d].map(|m| self.operands[&m.name].as_ref());
        crate::resident_program::bf16_projection::compact_ffn::enqueue(
            weights,
            flight,
            bindings,
            rows,
            &self.native,
            workspace,
            self.projection_order,
            table,
            self.layout.silu_lookup,
            gate.invocation().phase() == InvocationPhase::Decode,
            pack_input,
        )
    }
}
