//! Transpose a sealed GGUF step over prompt positions or independent requests.
//! Widen independent work. Only a common prompt root permits batching an
//! ordered span; otherwise run it with each position's own private state.
use super::row_schedule::{RowSchedule, Span, chunks};
use super::*;

#[cfg(all(feature = "hip-source", target_os = "linux"))]
mod attention;

/// Fallback arena width. Smaller groups reuse the same allocation.
pub(crate) const ROWS: usize = 8;
// Keep the original long-context reservation even when a wider tile is possible.
#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub(super) const BASE_TILE_ROWS: usize = 2 * ROWS;
// Bound live bindings and queued work to one serving quantum. Larger
// direct session calls retain their original step completion boundaries.
pub(crate) const MAX_FLIGHT_ROWS: usize = 4 * ROWS;

pub(crate) struct Position {
    pub parameters: RuntimeParameters,
    pub states: Vec<StateBinding>,
    pub reuse_kv: bool,
}

impl Position {
    fn binding(&self, slot: StateSlot) -> &StateBinding {
        self.states
            .iter()
            .find(|b| b.slot == slot)
            .expect("validated state")
    }

    fn candidate(&self, slot: StateSlot) -> &StateBuffers {
        &self.binding(slot).candidate
    }
}

pub(super) struct Frame<'a> {
    pub values: &'a [DeviceBuffer],
    pub projections: &'a [Option<Box<PreparedProjection>>],
    pub rows: usize,
    pub reuse_kv: bool,
}

/// Only device selection can turn a host schedule into a binding request.
pub(crate) struct Layout {
    schedule: RowSchedule,
    // Peak of the shared slots, not a sum over producers or active widths.
    scratch: [usize; 5],
    // Word dots need separate flags. Packed dots borrow scratch[3..5].
    word_flags: Option<[usize; 2]>,
}

/// Cold scheduling hint. The locked program rechecks coverage before submission.
#[derive(Clone, Copy)]
pub(crate) struct Widths {
    pub maximum: usize,
    minimum: usize,
}

impl Widths {
    pub(crate) fn prefix(self, positions: usize) -> usize {
        if positions > MAX_FLIGHT_ROWS {
            return 0;
        }
        positions / self.minimum * self.minimum
    }
}

pub(super) struct Tile {
    pub(super) arena: Handle,
    spans: Vec<Span>,
    rows: Vec<Vec<DeviceBuffer>>,
    readout: Vec<usize>,
    groups: Vec<Group>,
    widths: Widths,
    pub(super) flags: Option<[Handle; 2]>,
}

struct Group {
    wide: Vec<DeviceBuffer>,
    projections: Vec<Option<Box<PreparedProjection>>>,
}

pub(crate) fn budget(
    mut base: ResidentPreflight,
    layout: Option<&Layout>,
) -> Result<ResidentPreflight> {
    if let Some(layout) = layout {
        for (slot, need) in base.scratch.iter_mut().zip(layout.scratch) {
            *slot = (*slot).max(need);
        }
        if let Some([block, row]) = layout.word_flags {
            base.status_bytes = checked_sum([base.status_bytes, block, row])?;
        }
        base.workspace_bytes =
            checked_sum(base.scratch.into_iter().chain([layout.schedule.bytes]))?;
    }
    Ok(base)
}

#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub(super) fn packed_scratch(l: ActivationLayout, rows: usize) -> Result<[usize; 5]> {
    let size = |words| bytes(words, 4 * rows);
    let columns = size(l.columns)?;
    Ok([
        size(l.blocks * crate::quantization::activation::PARAMETER_WORDS)?,
        columns,
        columns,
        size(l.blocks)?,
        size(l.rows)?,
    ])
}

impl Layout {
    pub(crate) fn widths(&self) -> Widths {
        Widths {
            maximum: self.schedule.rows,
            minimum: 2,
        }
    }

    #[cfg(feature = "qualification")]
    pub(crate) fn words(
        client: &Client,
        plan: &Arc<ForwardPlan>,
        base: &ResidentPreflight,
        available: usize,
    ) -> Result<Self> {
        if !crate::backend::is_cuda_service(client) {
            return Err(Error::Unsupported("word prompt requires CUDA".into()));
        }
        let word = word_prefill::Layout::select(plan, base, plan.prefix_capacity(), available)?
            .ok_or_else(|| {
                Error::Unsupported("no word prompt tile fits this source and budget".into())
            })?;
        Ok(Self::from_word(word))
    }

    #[cfg(feature = "qualification")]
    pub(super) fn from_word(word: word_prefill::Layout) -> Self {
        let [parameters, scaled, codes, scales, offsets, block, row] = word.bindings;
        Self {
            schedule: word.schedule,
            scratch: [parameters, scaled, codes, scales, offsets],
            word_flags: Some([block, row]),
        }
    }

    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    pub(crate) fn packed(
        client: &Client,
        plan: &Arc<ForwardPlan>,
        base: &ResidentPreflight,
        available: usize,
    ) -> Result<Option<Self>> {
        if !crate::hip::gfx1151_wave32(client, 128) {
            return Ok(None);
        }
        for rows in [MAX_FLIGHT_ROWS, BASE_TILE_ROWS, ROWS] {
            if let Some(layout) = Self::for_rows(client, plan, base, available, rows)? {
                return Ok(Some(layout));
            }
        }
        Ok(None)
    }

    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    fn for_rows(
        client: &Client,
        plan: &Arc<ForwardPlan>,
        base: &ResidentPreflight,
        available: usize,
        rows: usize,
    ) -> Result<Option<Self>> {
        use super::row_schedule::RowMode;
        use crate::hip::packed_rows::Dot;

        let props = client.properties();
        let grid = props.hardware.max_cube_count;
        if rows > grid.1 as usize {
            return Ok(None);
        }
        // Only the wider candidate may grow pack scratch. The original
        // widths keep their preflight fit and optional attention policy.
        let grow = rows > BASE_TILE_ROWS;
        let mut packed = false;
        let mut scratch = [0; 5];
        let arena_limit = available.min(props.memory.max_page_size as usize);
        let schedule = RowSchedule::build(plan, base, rows, arena_limit, |node| {
            Ok(match &node.operation {
                PlanOperation::Project { tensor } => {
                    if Dot::select(client, tensor.kind).is_none() {
                        return Ok(RowMode::Unsupported);
                    }
                    let l = ActivationLayout::new(tensor.kind, tensor.columns, tensor.rows)?;
                    if l.blocks > grid.0 as usize / rows {
                        return Ok(RowMode::Unsupported);
                    }
                    for (i, need) in packed_scratch(l, rows)?.into_iter().enumerate() {
                        if !grow && need > base.scratch[i] {
                            return Ok(RowMode::Unsupported);
                        }
                        scratch[i] = scratch[i].max(need);
                    }
                    packed = true;
                    RowMode::Wide
                }
                PlanOperation::Rope { geometry, .. }
                    if geometry.rotate / 2 <= crate::rope_angles::MAX_HALF =>
                {
                    let angles = bytes(geometry.rotate / 2, rows * 4)?;
                    if !grow && (angles > base.scratch[1] || 2 * angles > base.scratch[2]) {
                        return Ok(RowMode::Ordered);
                    }
                    scratch[1] = scratch[1].max(angles);
                    scratch[2] = scratch[2].max(2 * angles);
                    RowMode::Wide
                }
                PlanOperation::Rms { groups, .. } if grow => {
                    // Only staged RMS needs squares and inverse scratch.
                    let input = plan.values()[node.inputs[0].0 as usize].capacity_elements()?;
                    if *groups > grid.0 as usize / rows {
                        return Ok(RowMode::Unsupported);
                    }
                    if input / groups > crate::hip::ordered_f32::MAX_HEAD_WIDTH {
                        if (input * rows).div_ceil(32) > grid.0 as usize {
                            return Ok(RowMode::Unsupported);
                        }
                        scratch[0] = scratch[0].max(bytes(input, rows * 4)?);
                        scratch[1] = scratch[1].max(bytes(*groups, rows * 8)?);
                    }
                    RowMode::Wide
                }
                // The row copy and Wave32 producers do not use staged scratch.
                PlanOperation::View(view) => {
                    let input = plan.values()[node.inputs[0].0 as usize].capacity_elements()?;
                    if row_view(*view, input, rows).is_some() {
                        RowMode::Wide
                    } else if grow && row_view(*view, input, BASE_TILE_ROWS).is_some() {
                        // Don't turn a wide copy into a serial span at the word limit.
                        RowMode::Unsupported
                    } else {
                        RowMode::Ordered
                    }
                }
                PlanOperation::CheckFinite { .. }
                    if matches!(
                        plan.values()[node.inputs[0].0 as usize],
                        zerogravity_core::accelerator::program::ValueShape::Vector(_)
                    ) =>
                {
                    RowMode::Wide
                }
                PlanOperation::Contiguous
                | PlanOperation::Coefficients { .. }
                | PlanOperation::Silu { .. }
                | PlanOperation::SigmoidGate => RowMode::Wide,
                _ => return RowMode::basic(node, plan, base, rows),
            })
        })?;
        let Some(mut schedule) = schedule.filter(|_| packed) else {
            return Ok(None);
        };
        // The arena and all scratch growth share one incremental allowance.
        // Attention reuses the pack slots, so charge their joint high-water mark.
        let remaining = available - schedule.bytes;
        let fits = |needs: &[usize; 5]| {
            needs
                .iter()
                .zip(base.scratch)
                .try_fold(remaining, |left, (&need, have)| {
                    if need as u64 > props.memory.max_page_size {
                        return None;
                    }
                    left.checked_sub(need.saturating_sub(have))
                })
                .is_some()
        };
        if !fits(&scratch) || !attention::select(client, &mut schedule, &mut scratch, fits) {
            return Ok(None);
        }
        Ok(Some(Self {
            schedule,
            scratch,
            word_flags: None,
        }))
    }
}

impl Tile {
    fn group(&self, rows: usize) -> &Group {
        debug_assert!(
            rows.is_power_of_two() && (self.widths.minimum..=self.widths.maximum).contains(&rows)
        );
        &self.groups[(self.widths.maximum / rows).ilog2() as usize]
    }

    pub(super) fn prepare<F>(
        program: &ResidentProgram,
        client: &Client,
        allocation: &mut ProgramAllocator<'_, F>,
        binding: Layout,
    ) -> Result<Self>
    where
        F: FnMut(ResidentBufferRole, usize, AllocationInit<'_>) -> Result<Handle>,
    {
        let widths = binding.widths();
        let Layout {
            schedule: layout,
            word_flags,
            ..
        } = binding;
        if !Arc::ptr_eq(&layout.plan, &program.plan) {
            return Err(Error::State("prefill plan changed".into()));
        }
        let arena = allocation.empty(ResidentBufferRole::Workspace, layout.bytes)?;
        let flags = if let Some([block, row]) = word_flags {
            Some([
                allocation.empty(ResidentBufferRole::Status, block)?,
                allocation.empty(ResidentBufferRole::Status, row)?,
            ])
        } else {
            None
        };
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
                        physical_layout::subview(&arena, start + row * stride, count * stride)?;
                    Ok(DeviceBuffer::new(view, value.elements * count))
                })
                .collect::<Result<Vec<_>>>()
        };
        let rows = (0..layout.rows)
            .map(|r| views(r, 1))
            .collect::<Result<Vec<_>>>()?;
        #[cfg(feature = "cuda")]
        if flags.is_some() {
            // Ordered gates may consume a per-row slab, not the serial input.
            for values in &rows {
                program.preflight_silu_values(client, 1, program.plan.state_nodes(), values)?;
            }
        }
        // Prepare every active width once. Tail groups borrow the same
        // original arena and scratch, never padded rows or another flight.
        let mut groups = Vec::new();
        let mut count = widths.maximum;
        while count >= widths.minimum {
            let wide = views(0, count)?;
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            let wide = attention::bind(program, &layout, count, wide)?;
            let projections = program.projection_bindings(
                client,
                &wide,
                ProjectionRows::Prompt(count, flags.clone()),
            )?;
            groups.push(Group { wide, projections });
            count /= 2;
        }
        Ok(Self {
            arena,
            spans: layout.spans,
            groups,
            widths,
            flags,
            rows,
            readout: layout.readout,
        })
    }
}

impl ResidentProgram {
    pub(crate) fn prompt_widths(&self) -> Option<Widths> {
        self.legacy().ok()?.prefill.as_ref().map(|tile| tile.widths)
    }

    fn require_prompt_width(&self, count: usize) -> Result<()> {
        if count == 0
            || self
                .prompt_widths()
                .is_none_or(|w| w.prefix(count) != count)
        {
            return Err(Error::State("resident prompt width not prepared".into()));
        }
        Ok(())
    }

    pub(crate) fn validate_prompt(&self, client: &Client, positions: &[Position]) -> Result<()> {
        self.require_prompt_width(positions.len())?;
        // The serial body was checked once and all row views at load.
        // Only position, token and private state bindings change per row.
        for row in positions {
            self.validate_state_runtime(client, row.parameters, &row.states)?;
        }
        Ok(())
    }

    pub(crate) fn launch_prompt(
        &mut self,
        client: &Client,
        positions: &[Position],
        output: ResidentOutput,
    ) -> Result<ResidentSubmission> {
        self.require_prompt_width(positions.len())?;
        if positions
            .windows(2)
            .any(|pair| pair[0].parameters.valid_tokens != pair[1].parameters.position)
        {
            return Err(Error::State("nonconsecutive prompt positions".into()));
        }
        let last = positions.last().expect("nonempty prompt");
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
        let tile = self.legacy()?.prefill.as_ref().expect("prepared prompt");
        let mut count = 0;
        for (range, readout) in chunks(positions.len(), tile.widths.maximum, output) {
            count += self
                .enqueue_tile(client, tile, &positions[range], Some(&positions[0]), None)?
                .0;
            if let Some(row) = readout {
                count += self.copy_readout(client, tile, row);
            }
        }
        Ok(count)
    }

    /// One prepared width. Count wide dots separately from packs, merges and checks.
    fn enqueue_tile(
        &self,
        client: &Client,
        tile: &Tile,
        positions: &[Position],
        _prompt_root: Option<&Position>,
        feedback: Option<&[DeviceBuffer]>,
    ) -> Result<(usize, usize)> {
        let legacy = self.legacy()?;
        let group = tile.group(positions.len());
        let mut count = 0;
        let mut fused = 0;
        for span in &tile.spans {
            // Teacher-forced cohorts have no packet either, but no common root.
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            if let Some(root) = _prompt_root
                && legacy.gfx1151_wave32
                && !span.wide
            {
                if let Some(attention) = &span.attention {
                    count += self.enqueue_prompt_attention(
                        client,
                        attention,
                        root,
                        positions,
                        &group.wide,
                    )?;
                    continue;
                }
                if span.nodes.len() == 1
                    && let Some(launches) = self.enqueue_prompt_state(
                        client,
                        span.nodes.start,
                        root,
                        positions,
                        &group.wide,
                    )?
                {
                    count += launches;
                    continue;
                }
            }
            for call in span.calls(positions.len(), _prompt_root.is_some()) {
                let row = call.start;
                let position = &positions[row];
                let packet = feedback.map(|tokens| &tokens[row]);
                let (values, projections) = if call.len() > 1 {
                    (&group.wide, &group.projections)
                } else {
                    (&tile.rows[row], &legacy.projections)
                };
                let mut execution = NativeExecution::new(None);
                execution.tile = Some(Frame {
                    values,
                    projections,
                    rows: call.len(),
                    reuse_kv: position.reuse_kv,
                });
                for i in span.nodes.clone() {
                    count += self.enqueue_row_node(client, i, position, packet, &execution)?;
                    if call.len() > 1 && group.projections[i].is_some() {
                        fused += 1;
                    }
                }
            }
        }
        Ok((count, fused))
    }

    fn enqueue_row_node(
        &self,
        client: &Client,
        i: usize,
        position: &Position,
        feedback: Option<&DeviceBuffer>,
        execution: &NativeExecution<'_>,
    ) -> Result<usize> {
        let legacy = self.legacy()?;
        let node = &self.plan.nodes()[i];
        let mut count = 0;
        if matches!(node.operation, PlanOperation::Embed { .. }) {
            if let Some(packet) = feedback {
                self.copy::<false>(
                    client,
                    &packet.handle,
                    packet.elements,
                    &legacy.token,
                    1,
                    TensorView::vector(0, 1),
                    0,
                );
            } else {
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
            }
            count += 1;
        }
        count += self.launch_node(
            client,
            i,
            node,
            position.parameters,
            &position.states,
            execution,
        )?;
        // Fused producers and the tile append check all written words.
        // Terminal proposal checks still apply.
        #[cfg(all(feature = "hip-source", target_os = "linux"))]
        if legacy.certifies_output(i, &node.operation) {
            return Ok(count);
        }
        if matches!(node.operation, PlanOperation::AppendKv) {
            return Ok(count);
        }
        if !matches!(node.operation, PlanOperation::View(_)) {
            let values = execution
                .tile
                .as_ref()
                .map_or(self.values.as_slice(), |frame| frame.values);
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
        // Certify before the next prompt position can overwrite this bank.
        if let Some(effect) = node.state {
            for v in position.candidate(effect.write.slot).buffers() {
                count += self.certify(client, &v.handle, v.elements);
            }
        }
        Ok(count)
    }

    fn copy_readout(&self, client: &Client, tile: &Tile, row: usize) -> usize {
        let mut count = 0;
        for &id in &tile.readout {
            let source = &tile.rows[row][id];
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
        count
    }
}

#[cfg(all(feature = "hip-source", target_os = "linux"))]
impl ResidentProgram {
    fn enqueue_prompt_state(
        &self,
        client: &Client,
        index: usize,
        root: &Position,
        positions: &[Position],
        values: &[DeviceBuffer],
    ) -> Result<Option<usize>> {
        use crate::hip::{gdn, ordered_f32::Operation};

        let node = &self.plan.nodes()[index];
        let rows = positions.len();
        let bindings = match node.operation {
            PlanOperation::Conv { .. } => 8,
            PlanOperation::Recurrent { width: 128 } => 10,
            _ => return Ok(None),
        };
        if client.properties().hardware.max_bindings < bindings
            || node.inputs.iter().chain(&node.outputs).any(|id| {
                let i = id.0 as usize;
                values[i].elements != self.values[i].elements * rows
            })
        {
            return Ok(None);
        }
        let slot = node.state.expect("vector state effect").write.slot;
        let initial = root.binding(slot);
        let (
            StateBuffers::Vector(prior),
            StateBuffers::Vector(alternate),
            StateBuffers::Vector(next),
        ) = (
            &initial.prior,
            positions[rows - 2].candidate(slot),
            positions[rows - 1].candidate(slot),
        )
        else {
            return Err(Error::State("invalid prompt vector banks".into()));
        };
        let input = |i: usize| &values[node.inputs[i].0 as usize];
        let output = &values[node.outputs[0].0 as usize].handle;
        let continuation = positions[0].parameters.position != root.parameters.position;
        // SAFETY: execute_inner binds even chunks of one prompt to the
        // immutable root and alternating private banks on the same flight.
        // Each tile finishes in `next`, read in place only on continuation.
        unsafe {
            if let PlanOperation::Conv { weights } = &node.operation {
                let kernel = Operation::ConvRows {
                    rows,
                    continuation,
                    input: &input(0).handle,
                    weights: &self.legacy()?.constants[weights.0 as usize],
                    prior: &prior.handle,
                    alternate: &alternate.handle,
                    next: &next.handle,
                    output,
                };
                return kernel
                    .enqueue(client, input(0).elements, &self.status)
                    .map(Some);
            }
            gdn::enqueue_f32_rows(
                client,
                input(0).elements / rows / 128,
                input(2).elements / rows / 128,
                false,
                [
                    &prior.handle,
                    &input(0).handle,
                    &input(1).handle,
                    &input(2).handle,
                    &input(3).handle,
                    &next.handle,
                    output,
                    &self.status,
                ],
                Some(gdn::Prompt {
                    rows,
                    alternate: &alternate.handle,
                    continuation,
                }),
            )?;
        }
        Ok(Some(1))
    }

    pub(crate) fn packed_status(&self) -> Handle {
        self.status.clone()
    }

    pub(crate) fn validate_packed_cohort(
        &self,
        client: &Client,
        positions: &[Position],
        feedback: Option<&[DeviceBuffer]>,
        logits: &DeviceBuffer,
    ) -> Result<()> {
        use zerogravity_core::accelerator::program::ValueShape;

        let legacy = self.legacy()?;
        let rows = positions.len();
        if !legacy.gfx1151_wave32
            || !matches!(rows, 2 | 4 | 8)
            || legacy
                .prefill
                .as_ref()
                .is_none_or(|tile| tile.flags.is_some() || rows > tile.widths.maximum)
        {
            return Err(Error::Unsupported(
                "packed cohort requires one prepared gfx1151 tile of 2/4/8 rows".into(),
            ));
        }
        if feedback.is_some_and(|tokens| tokens.len() != rows) {
            return Err(Error::Malformed("packed cohort packet count".into()));
        }
        // The loaded token profile binds the embedding and logits to one vocabulary.
        let shape = self
            .plan
            .logits()
            .map(|id| self.plan.values()[id.0 as usize]);
        let Some(ValueShape::Vector(vocab)) = shape else {
            return Err(Error::Unsupported(
                "packed cohort requires vector logits".into(),
            ));
        };
        let elements = vocab
            .checked_mul(rows)
            .ok_or_else(|| Error::Limit("packed cohort logits extent".into()))?;
        self.validate_prompt(client, positions)?;

        // Immutable priors may be shared. No packet, output or private write
        // may alias another row, a committed input or the prepared program.
        let mut bound = OwnedRanges::new(client.service_id());
        for position in positions {
            if position.reuse_kv {
                return Err(Error::State("packed cohort cannot reuse prompt KV".into()));
            }
            if feedback.is_none() && position.parameters.token as usize >= vocab {
                return Err(Error::Malformed("packed cohort token out of range".into()));
            }
            for state in &position.states {
                if state.mode != StateBindingMode::Distinct {
                    return Err(Error::State("packed cohort requires private state".into()));
                }
                for prior in state.prior.buffers() {
                    let range = BufferRange::new(&prior.handle)?;
                    if self.owned_ranges.overlaps(&range) {
                        return Err(Error::State("packed cohort prior aliases program".into()));
                    }
                    bound.insert(range)?;
                }
            }
        }
        let mut reserve = |range: BufferRange| {
            if self.owned_ranges.overlaps(&range) || bound.overlaps(&range) {
                return Err(Error::State("packed cohort binding overlap".into()));
            }
            bound.insert(range)
        };
        reserve(logits.check(client, elements)?)?;
        for token in feedback.unwrap_or_default() {
            reserve(token.check(client, crate::program_kernels::ARGMAX_RECORD_WORDS)?)?;
        }
        for position in positions {
            for state in &position.states {
                for candidate in state.candidate.buffers() {
                    reserve(BufferRange::new(&candidate.handle)?)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn launch_packed_cohort(
        &mut self,
        client: &Client,
        positions: &[Position],
        feedback: Option<&[DeviceBuffer]>,
        logits: &DeviceBuffer,
    ) -> Result<ResidentSubmission> {
        self.validate_packed_cohort(client, positions, feedback, logits)?;
        let tile = self
            .legacy()?
            .prefill
            .as_ref()
            .expect("validated packed tile");
        let output = &self.values[self.plan.logits().expect("validated logits").0 as usize];
        // SAFETY: one original status word for the entire flight, including all heads.
        unsafe {
            crate::program_kernels::clear_step_status::launch_unchecked(
                client,
                grid(1),
                threads(),
                arg(&self.status, 1),
            );
        }
        let (body, fused_dispatches) =
            self.enqueue_tile(client, tile, positions, None, feedback)?;
        let mut dispatches = 1 + body;
        let mut proposals =
            Vec::with_capacity(positions.len() * self.plan.proposed_domains().len());
        let execution = NativeExecution::new(None);
        for (row, position) in positions.iter().enumerate() {
            // Restore the serial inputs and run the original suffix with its own pack.
            dispatches += self.copy_readout(client, tile, row);
            let packet = feedback.map(|tokens| &tokens[row]);
            for i in self.plan.state_nodes().len()..self.plan.nodes().len() {
                dispatches += self.enqueue_row_node(client, i, position, packet, &execution)?;
            }
            // The sealed vector fits one word dispatch. Certify as we export it.
            self.copy::<true>(
                client,
                &output.handle,
                output.elements,
                &logits.handle,
                logits.elements,
                TensorView::vector(0, output.elements),
                row * output.elements,
            );
            dispatches += 1;
            for version in self.plan.proposed_domains() {
                let candidate = position.candidate(version.slot);
                for v in candidate.buffers() {
                    dispatches += self.certify(client, &v.handle, v.elements);
                }
                proposals.push((*version, candidate.clone()));
            }
        }
        Ok(ResidentSubmission {
            logits: Some(logits.clone()),
            proposals,
            #[cfg(all(feature = "cuda-native-qualification", target_os = "linux"))]
            cohort_proposals: None,
            status: self.packed_status(),
            dispatches,
            fused_dispatches,
        })
    }
}
