//! Transpose a sealed resident F32 step over consecutive positions. Only
//! provider-approved independent nodes widen. Keep each private update and
//! its causal readers together, then size slabs by live span, not node.
//! No handles, reservations, launch decisions or publication authority.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum RowMode {
    Ordered,
    Wide,
    Unsupported,
}

impl RowMode {
    /// Common scratch-free add and staged RMS. Other operations stay
    /// serial unless the lowerer explicitly supplies a row implementation.
    pub(super) fn basic(
        node: &PlanNode,
        plan: &ForwardPlan,
        base: &ResidentPreflight,
        rows: usize,
    ) -> Result<Self> {
        let wide = match node.operation {
            PlanOperation::Add => true,
            PlanOperation::Rms { groups, .. } => {
                let input = plan.values()[node.inputs[0].0 as usize].capacity_elements()?;
                input <= base.scratch[0] / 4 / rows && groups <= base.scratch[1] / 8 / rows
            }
            _ => false,
        };
        Ok(if wide { Self::Wide } else { Self::Ordered })
    }
}

pub(super) struct Span {
    pub(super) nodes: Range<usize>,
    pub(super) wide: bool,
    consecutive: bool,
    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    pub(super) attention: Option<Box<Attention>>,
}

/// One private append and its only readers. The three causal planes must
/// die inside this span; only the result may outlive the shared scratch.
#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub(super) struct Attention {
    pub(super) slot: StateSlot,
    pub(super) geometry: zerogravity_core::accelerator::program::AttentionGeometry,
    pub(super) scale: f32,
    pub(super) inputs: [ValueId; 3],
    pub(super) planes: [ValueId; 3],
    pub(super) output: ValueId,
}

#[cfg(all(feature = "hip-source", target_os = "linux"))]
impl Attention {
    pub(super) fn closed(nodes: &[PlanNode], offsets: &[Option<usize>]) -> Option<Self> {
        let [append, qk, softmax, pv] = nodes else {
            return None;
        };
        let PlanOperation::AttentionQk {
            state,
            geometry,
            scale,
            ..
        } = qk.operation
        else {
            return None;
        };
        if !matches!(append.operation, PlanOperation::AppendKv)
            || append.state?.write != state
            || !matches!(softmax.operation, PlanOperation::AttentionSoftmax { heads, .. }
                if heads == geometry.query_heads)
            || !matches!(pv.operation,
                PlanOperation::AttentionValue { state: s, geometry: g, padding: KV_PADDING, .. }
                if s == state && g == geometry)
            || softmax.inputs.as_slice() != &qk.outputs[1..]
            || pv.inputs != softmax.outputs
        {
            return None;
        }
        let inputs = [qk.inputs[0], append.inputs[0], append.inputs[1]];
        let planes = [qk.outputs[0], qk.outputs[1], softmax.outputs[0]];
        let output = pv.outputs[0];
        let slab = |id: ValueId| offsets[id.0 as usize].is_some();
        (inputs.into_iter().all(slab) && slab(output) && !planes.into_iter().any(slab)).then_some(
            Self {
                slot: state.slot,
                geometry,
                scale,
                inputs,
                planes,
                output,
            },
        )
    }
}

impl Span {
    /// One wide call or one complete ordered span per position. Never
    /// interleave two positions inside a state writer/reader chain.
    pub(super) fn calls(&self, active: usize, prompt: bool) -> impl Iterator<Item = Range<usize>> {
        let wide = self.wide && (prompt || !self.consecutive);
        let (calls, width) = if wide { (1, active) } else { (active, 1) };
        (0..calls).map(move |row| row..row + width)
    }
}

/// Descending power-of-two tails, without padding. The caller supplies
/// only positions covered by its prepared widths. The suffix takes the
/// last live row of the final tile, never a row from an earlier tile.
pub(super) fn chunks(
    positions: usize,
    width: usize,
    output: ResidentOutput,
) -> impl Iterator<Item = (Range<usize>, Option<usize>)> {
    debug_assert!(width.is_power_of_two());
    let mut start = 0;
    std::iter::from_fn(move || {
        let remaining = positions - start;
        if remaining == 0 {
            return None;
        }
        let active = if remaining >= width {
            width
        } else {
            1 << remaining.ilog2()
        };
        let range = start..start + active;
        start = range.end;
        let readout =
            (start == positions && output == ResidentOutput::Logits).then_some(active - 1);
        Some((range, readout))
    })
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
        base: &ResidentPreflight,
        rows: usize,
        available: usize,
        mut classify: impl FnMut(&PlanNode) -> Result<RowMode>,
    ) -> Result<Option<Self>> {
        ResidentProgram::require_legacy_contract(plan)?;
        if !rows.is_power_of_two() || rows > plan.prefix_capacity() {
            return Err(Error::Malformed("resident row schedule width".into()));
        }
        if base.source != plan.source() || base.states.len() != plan.proposed_domains().len() {
            return Ok(None);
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
            // Only consecutive prompt positions can share a rotary launch.
            // Independent rows retain each request's own runtime position.
            let consecutive = matches!(node.operation, PlanOperation::Rope { .. });
            if wide
                && !consecutive
                && !matches!(
                    node.operation,
                    PlanOperation::Project { .. }
                        | PlanOperation::View(_)
                        | PlanOperation::CheckFinite { .. }
                        | PlanOperation::Contiguous
                        | PlanOperation::Coefficients { .. }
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
                    consecutive,
                    #[cfg(all(feature = "hip-source", target_os = "linux"))]
                    attention: None,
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
            .flat_map(|n| n.inputs.iter().copied())
            // Logits can themselves be a prefix value with no suffix reader.
            .chain(plan.logits())
            .map(original)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consecutive_span_keeps_independent_positions_separate() {
        let rotary = Span {
            nodes: 1..2,
            wide: true,
            consecutive: true,
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            attention: None,
        };
        assert!(rotary.calls(32, true).eq(std::iter::once(0..32)));
        assert!(rotary.calls(4, true).eq(std::iter::once(0..4)));
        assert!(rotary.calls(4, false).eq([0..1, 1..2, 2..3, 3..4]));
    }

    #[test]
    fn causal_tails_never_pad_or_read_an_intermediate_row() {
        let logits = |n, width| chunks(n, width, ResidentOutput::Logits).collect::<Vec<_>>();
        assert_eq!(logits(32, 32), [(0..32, Some(31))]);
        assert_eq!(logits(32, 16), [(0..16, None), (16..32, Some(15))]);
        assert_eq!(logits(24, 32), [(0..16, None), (16..24, Some(7))]);
        assert_eq!(logits(24, 16), [(0..16, None), (16..24, Some(7))]);
        assert_eq!(logits(16, 8), [(0..8, None), (8..16, Some(7))]);
        assert_eq!(
            logits(15, 8),
            [
                (0..8, None),
                (8..12, None),
                (12..14, None),
                (14..15, Some(0))
            ]
        );
        assert!(chunks(14, 8, ResidentOutput::StateOnly).all(|(_, row)| row.is_none()));
    }
}
