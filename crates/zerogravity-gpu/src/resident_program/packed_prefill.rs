//! Transpose a sealed GGUF step over consecutive positions. Only row-independent
//! operations widen. Between them, run each position through the entire span
//! before reusing either private state bank (in particular, append through AV).
use super::*;
use crate::hip::packed_rows::Dot;

/// Minimum causal group. Admit twice as many positions when they fit.
pub(crate) const ROWS: usize = 8;
pub(crate) const TILE_ROWS: usize = 2 * ROWS;
// Bound live bindings and queued work to one serving quantum. Larger
// direct session calls retain their original step completion boundaries.
pub(crate) const MAX_FLIGHT_ROWS: usize = 4 * ROWS;

pub(crate) struct Position {
    pub parameters: RuntimeParameters,
    pub states: Vec<StateBinding>,
    pub reuse_kv: bool,
}

pub(super) struct Frame<'a> {
    pub values: &'a [DeviceBuffer],
    pub rows: usize,
    pub reuse_kv: bool,
}

struct Span {
    nodes: Range<usize>,
    wide: bool,
}

pub(crate) struct Layout {
    plan: Arc<ForwardPlan>,
    rows: usize,
    spans: Vec<Span>,
    offsets: Vec<Option<usize>>,
    readout: Vec<usize>,
    pub(super) bytes: usize,
}

pub(super) struct Tile {
    pub(super) arena: Handle,
    spans: Vec<Span>,
    rows: Vec<Vec<DeviceBuffer>>,
    readout: Vec<usize>,
    full: Group,
    tail: Option<Group>,
}

pub(super) struct Group {
    wide: Vec<DeviceBuffer>,
    pub(super) projections: Vec<Option<Box<PreparedProjection>>>,
}

pub(crate) fn budget(
    mut base: ResidentPreflight,
    layout: Option<&Layout>,
) -> Result<ResidentPreflight> {
    if let Some(layout) = layout {
        base.workspace_bytes = checked_sum([base.workspace_bytes, layout.bytes])?;
    }
    Ok(base)
}

impl Layout {
    pub(crate) fn select(
        client: &Client,
        plan: &Arc<ForwardPlan>,
        base: &ResidentPreflight,
        available: usize,
    ) -> Result<Option<Self>> {
        if !crate::quantization::is_gfx1151(client) {
            return Ok(None);
        }
        for rows in [TILE_ROWS, ROWS] {
            if let Some(layout) = Self::for_rows(client, plan, base, available, rows)? {
                return Ok(Some(layout));
            }
        }
        Ok(None)
    }

    fn for_rows(
        client: &Client,
        plan: &Arc<ForwardPlan>,
        base: &ResidentPreflight,
        available: usize,
        rows: usize,
    ) -> Result<Option<Self>> {
        let nodes = plan.state_nodes();
        let mut spans: Vec<Span> = Vec::new();
        let mut writes = BTreeMap::new();
        let mut packed = false;
        let fits = |slot: usize, words: usize| words <= base.scratch[slot] / (4 * rows);
        for (i, node) in nodes.iter().enumerate() {
            let input = || plan.values()[node.inputs[0].0 as usize].capacity_elements();
            let wide = match &node.operation {
                PlanOperation::Project { tensor } => {
                    if Dot::select(client, tensor.kind).is_none() {
                        return Ok(None);
                    }
                    let l = ActivationLayout::new(tensor.kind, tensor.columns, tensor.rows)?;
                    // The dot consumes parameters and codes. Composite scratch
                    // is free for block/row flags until the next merged status.
                    if !fits(
                        0,
                        l.blocks * crate::quantization::activation::PARAMETER_WORDS,
                    ) || !fits(1, l.columns)
                        || !fits(2, l.columns)
                        || !fits(3, l.blocks)
                        || !fits(4, l.rows)
                    {
                        return Ok(None);
                    }
                    packed = true;
                    true
                }
                // Packed selection requires Wave32. Native gates use no
                // staged scratch; keep the RMS limit for wider fallbacks.
                PlanOperation::Add | PlanOperation::Silu { .. } | PlanOperation::SigmoidGate => {
                    true
                }
                PlanOperation::Rms { groups, .. } => fits(0, input()?) && fits(1, groups * 2),
                _ => false,
            };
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
        if !packed
            || writes.len() != base.states.len()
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

impl Tile {
    pub(super) fn group(&self, rows: usize) -> &Group {
        if rows == self.rows.len() {
            &self.full
        } else {
            debug_assert_eq!(rows, ROWS);
            self.tail.as_ref().expect("prepared prompt tail")
        }
    }

    pub(super) fn prepare(
        program: &ResidentProgram,
        client: &Client,
        arena: Handle,
        layout: Layout,
    ) -> Result<Self> {
        if !Arc::ptr_eq(&layout.plan, &program.plan) {
            return Err(Error::State("packed prefill plan changed".into()));
        }
        let views = |row, count| {
            program
                .values
                .iter()
                .zip(&layout.offsets)
                .map(|(value, offset)| {
                    let Some(start) = offset else {
                        return Ok(value.clone());
                    };
                    let stride = bytes(value.elements, 4)?;
                    let view =
                        text_execution::subview(&arena, start + row * stride, count * stride)?;
                    Ok(DeviceBuffer::new(view, value.elements * count))
                })
                .collect::<Result<Vec<_>>>()
        };
        let rows = (0..layout.rows)
            .map(|r| views(r, 1))
            .collect::<Result<Vec<_>>>()?;
        // Full and tail groups borrow the same arena. Only active rows
        // participate; no padding through state, attention or readout.
        let group = |count| -> Result<Group> {
            let wide = views(0, count)?;
            let projections = program
                .plan
                .state_nodes()
                .iter()
                .enumerate()
                .map(|(i, node)| match &node.operation {
                    PlanOperation::Project { tensor } => program
                        .projection_binding(client, i, tensor, &wide, count)
                        .map(|p| Some(Box::new(p))),
                    _ => Ok(None),
                })
                .collect::<Result<_>>()?;
            Ok(Group { wide, projections })
        };
        let full = group(layout.rows)?;
        let tail = (layout.rows != ROWS).then(|| group(ROWS)).transpose()?;
        Ok(Self {
            arena,
            spans: layout.spans,
            full,
            tail,
            rows,
            readout: layout.readout,
        })
    }
}

impl ResidentProgram {
    pub(crate) fn has_packed_prefill(&self) -> bool {
        self.legacy().is_ok_and(|legacy| legacy.prefill.is_some())
    }

    pub(crate) fn launch_prompt(
        &mut self,
        client: &Client,
        positions: &[Position],
        output: ResidentOutput,
    ) -> Result<ResidentSubmission> {
        let last = positions
            .last()
            .ok_or_else(|| Error::State("empty packed prompt".into()))?;
        if !positions.len().is_multiple_of(ROWS) || !self.has_packed_prefill() {
            return Err(Error::State("unprepared packed prompt geometry".into()));
        }
        let mut execution = NativeExecution::new(None);
        execution.prompt = Some(positions);
        self.launch_impl(
            client,
            CurrentExecution::Single {
                parameters: last.parameters,
                states: &last.states,
            },
            None,
            output,
            execution,
        )
    }

    pub(super) fn enqueue_prompt(
        &self,
        client: &Client,
        positions: &[Position],
        output: ResidentOutput,
    ) -> Result<usize> {
        let legacy = self.legacy()?;
        let tile = legacy.prefill.as_ref().expect("prepared prompt");
        let mut count = 0;
        for chunk in positions.chunks(tile.rows.len()) {
            let group = tile.group(chunk.len());
            for span in &tile.spans {
                let rows = if span.wide { 1 } else { chunk.len() };
                for (row, position) in chunk.iter().take(rows).enumerate() {
                    let values = if span.wide {
                        &group.wide
                    } else {
                        &tile.rows[row]
                    };
                    let mut execution = NativeExecution::new(None);
                    execution.tile = Some(Frame {
                        values,
                        rows: if span.wide { chunk.len() } else { 1 },
                        reuse_kv: position.reuse_kv,
                    });
                    for i in span.nodes.clone() {
                        let node = &self.plan.state_nodes()[i];
                        if matches!(node.operation, PlanOperation::Embed { .. }) {
                            // SAFETY: original token slot; vocabulary checked before submission.
                            unsafe {
                                crate::resident_bindings::write_token::launch_unchecked(
                                    client,
                                    grid(1),
                                    threads(),
                                    arg(&legacy.token, 1),
                                    position.parameters.token,
                                );
                            }
                            count += 1;
                        }
                        count += self.launch_node(
                            client,
                            i,
                            node,
                            position.parameters,
                            &position.states,
                            &execution,
                        )?;
                        // The fused producer checked every output and proposal word
                        // before bank reuse. Terminal proposal checks still apply.
                        if legacy.certifies_output(i, &node.operation)
                            || matches!(node.operation, PlanOperation::AppendKv)
                        {
                            continue;
                        }
                        if !matches!(node.operation, PlanOperation::View(_)) {
                            for (out, id) in node.outputs.iter().enumerate() {
                                let v = &values[id.0 as usize];
                                if let PlanOperation::AttentionQk { geometry, .. } = &node.operation
                                    && out == 1
                                {
                                    self.certify_causal(
                                        client,
                                        v,
                                        position.parameters.valid_tokens,
                                        geometry.query_heads,
                                    );
                                    count += 1;
                                } else {
                                    count += self.certify(client, &v.handle, v.elements);
                                }
                            }
                        }
                        // Certify before the next position can overwrite this bank.
                        if let Some(effect) = node.state {
                            let state = position
                                .states
                                .iter()
                                .find(|b| b.slot == effect.write.slot)
                                .expect("validated state");
                            for v in state.candidate.buffers() {
                                count += self.certify(client, &v.handle, v.elements);
                            }
                        }
                    }
                }
            }
        }
        if output == ResidentOutput::Logits {
            for &id in &tile.readout {
                let source = &tile.rows[(positions.len() - 1) % tile.rows.len()][id];
                count += self.copy_dense(
                    client,
                    &source.handle,
                    source.elements,
                    0,
                    &self.values[id].handle,
                    source.elements,
                    0,
                    source.elements,
                );
            }
        }
        Ok(count)
    }
}
