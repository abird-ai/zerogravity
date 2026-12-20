//! Transpose a sealed resident F32 step over consecutive positions. Only
//! provider-approved independent nodes widen. Keep each private update and
//! its causal readers together, then size slabs by live span, not node.
//! No handles, reservations, launch decisions or publication authority.
use super::*;

pub(super) enum RowMode {
    Ordered,
    Wide,
    Unsupported,
}

pub(super) struct Span {
    pub(super) nodes: Range<usize>,
    pub(super) wide: bool,
}

pub(super) struct RowSchedule {
    pub(super) plan: Arc<ForwardPlan>,
    pub(super) rows: usize,
    pub(super) spans: Vec<Span>,
    pub(super) offsets: Vec<Option<usize>>,
    pub(super) readout: Vec<usize>,
    pub(super) bytes: usize,
}

impl RowSchedule {
    pub(super) fn build(
        plan: &Arc<ForwardPlan>,
        rows: usize,
        available: usize,
        mut classify: impl FnMut(&PlanNode) -> Result<RowMode>,
    ) -> Result<Option<Self>> {
        ResidentProgram::require_legacy_contract(plan)?;
        if rows == 0 {
            return Err(Error::Malformed("empty resident row schedule".into()));
        }
        let nodes = plan.state_nodes();
        let mut spans: Vec<Span> = Vec::new();
        let mut writes = BTreeMap::new();
        for (i, node) in nodes.iter().enumerate() {
            let wide = match classify(node)? {
                RowMode::Wide => true,
                RowMode::Ordered => false,
                RowMode::Unsupported => return Ok(None),
            };
            // A physical lowering cannot promote a token/position-dependent
            // operator, an observation or a state access to a single wide call.
            if wide
                && !matches!(
                    node.operation,
                    PlanOperation::Project { .. }
                        | PlanOperation::Rms { .. }
                        | PlanOperation::Add
                        | PlanOperation::Silu { .. }
                        | PlanOperation::SigmoidGate
                )
            {
                return Ok(None);
            }
            if !wide
                && let Some(last) = spans.last_mut()
                && !last.wide
            {
                last.nodes.end += 1;
            } else {
                spans.push(Span {
                    nodes: i..i + 1,
                    wide,
                });
            }
            if let Some(effect) = node.state
                && (wide
                    || effect.read.ordinal != 0
                    || effect.write.ordinal != 1
                    || effect.read.slot != effect.write.slot
                    || writes.insert(effect.write.slot, spans.len()).is_some())
            {
                return Ok(None);
            }
            if let PlanOperation::AttentionQk { state, .. }
            | PlanOperation::AttentionValue { state, .. } = &node.operation
                && (state.ordinal != 1 || writes.get(&state.slot) != Some(&spans.len()))
            {
                return Ok(None);
            }
        }
        if writes.len() != plan.proposed_domains().len()
            || plan.nodes()[nodes.len()..]
                .iter()
                .any(|n| n.state.is_some())
        {
            return Ok(None);
        }
        let aliases = contiguous_aliases(plan)?;
        let original = |v: ValueId| aliases[v.0 as usize].unwrap_or(v).0 as usize;
        // A row-local span can keep its temporaries in the ordinary step
        // buffers. Only values crossing spans need a contiguous row slab.
        let mut last = vec![0; plan.values().len()];
        for (index, span) in spans.iter().enumerate() {
            for node in &nodes[span.nodes.clone()] {
                for &id in &node.inputs {
                    last[original(id)] = index;
                }
            }
        }
        let produced: BTreeSet<_> = nodes
            .iter()
            .flat_map(|n| &n.outputs)
            .map(|&v| original(v))
            .collect();
        let readout: BTreeSet<_> = plan.nodes()[nodes.len()..]
            .iter()
            .flat_map(|n| &n.inputs)
            .map(|&v| original(v))
            .filter(|v| produced.contains(v))
            .collect();
        for &id in &readout {
            last[id] = spans.len();
        }
        let mut slots: Vec<(usize, usize)> = Vec::new(); // last span, max bytes
        let mut assignment = vec![None; last.len()];
        for (index, span) in spans.iter().enumerate() {
            for node in &nodes[span.nodes.clone()] {
                for &v in &node.outputs {
                    let id = original(v);
                    if id != v.0 as usize || (!span.wide && last[id] <= index) {
                        continue;
                    }
                    let n = bytes(plan.values()[id].capacity_elements()?, rows)?;
                    let size = bytes(n, 4)?;
                    let slot = slots
                        .iter()
                        .position(|&(end, _)| end < index)
                        .unwrap_or(slots.len());
                    if slot == slots.len() {
                        slots.push((0, 0));
                    }
                    slots[slot] = (last[id].max(index), slots[slot].1.max(size));
                    assignment[id] = Some(slot);
                }
            }
        }
        let mut total = 0;
        for (offset, size) in &mut slots {
            *offset = total;
            total = checked_sum([total, *size])?;
        }
        if total > available {
            return Ok(None);
        }
        let offsets = (0..last.len())
            .map(|i| assignment[original(ValueId(i as u32))].map(|j| slots[j].0))
            .collect();
        Ok(Some(Self {
            plan: plan.clone(),
            rows,
            spans,
            offsets,
            readout: readout.into_iter().collect(),
            bytes: total,
        }))
    }
}
