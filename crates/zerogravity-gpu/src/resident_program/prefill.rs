//! Transpose a sealed GGUF step over consecutive positions. Only row-independent
//! operations widen. Between them, run each position through the entire span
//! before reusing either private state bank (in particular, append through AV).
use super::row_schedule::{RowSchedule, Span, chunks};
use super::*;

/// Minimum packed group. Admit twice as many positions when they fit.
pub(crate) const ROWS: usize = 8;
#[cfg(all(feature = "hip-source", target_os = "linux"))]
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
    pub projections: &'a [Option<Box<PreparedProjection>>],
    pub rows: usize,
    pub reuse_kv: bool,
}

/// Only device selection can turn a host schedule into a binding request.
pub(crate) struct Layout {
    schedule: RowSchedule,
    // Packed dots borrow scratch[3..5] for flags. Word dots need those
    // slots for matrix factors and two separate, reusable flag arrays.
    words: Option<[usize; 7]>,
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
        if let Some(sizes) = layout.words {
            for (slot, need) in base.scratch.iter_mut().zip(&sizes[..5]) {
                *slot = (*slot).max(*need);
            }
            base.status_bytes = checked_sum([base.status_bytes, sizes[5], sizes[6]])?;
        }
        base.workspace_bytes =
            checked_sum(base.scratch.into_iter().chain([layout.schedule.bytes]))?;
    }
    Ok(base)
}

impl Layout {
    pub(super) fn widths(&self) -> Widths {
        Widths {
            maximum: self.schedule.rows,
            minimum: if self.words.is_some() { 2 } else { ROWS },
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
        Self {
            schedule: word.schedule,
            words: Some(word.bindings),
        }
    }

    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    pub(crate) fn packed(
        client: &Client,
        plan: &Arc<ForwardPlan>,
        base: &ResidentPreflight,
        available: usize,
    ) -> Result<Option<Self>> {
        if !crate::backend::is_gfx1151(client) {
            return Ok(None);
        }
        for rows in [TILE_ROWS, ROWS] {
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

        let mut packed = false;
        let fits = |slot: usize, words: usize| words <= base.scratch[slot] / (4 * rows);
        let schedule = RowSchedule::build(plan, base, rows, available, |node| {
            Ok(match &node.operation {
                PlanOperation::Project { tensor } => {
                    if Dot::select(client, tensor.kind).is_none() {
                        return Ok(RowMode::Unsupported);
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
                        return Ok(RowMode::Unsupported);
                    }
                    packed = true;
                    RowMode::Wide
                }
                // Wave32 gates do not use staged scratch.
                PlanOperation::Silu { .. } | PlanOperation::SigmoidGate => RowMode::Wide,
                _ => return RowMode::basic(node, plan, base, rows),
            })
        })?;
        Ok(schedule.filter(|_| packed).map(|schedule| Self {
            schedule,
            words: None,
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
            words,
        } = binding;
        if !Arc::ptr_eq(&layout.plan, &program.plan) {
            return Err(Error::State("prefill plan changed".into()));
        }
        let arena = allocation.empty(ResidentBufferRole::Workspace, layout.bytes)?;
        let flags = if let Some(sizes) = words {
            Some([
                allocation.empty(ResidentBufferRole::Status, sizes[5])?,
                allocation.empty(ResidentBufferRole::Status, sizes[6])?,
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
        let legacy = self.legacy()?;
        let tile = legacy.prefill.as_ref().expect("prepared prompt");
        let mut count = 0;
        for (range, readout) in chunks(positions.len(), tile.widths.maximum, output) {
            let chunk = &positions[range];
            let group = tile.group(chunk.len());
            for span in &tile.spans {
                for call in span.calls(chunk.len()) {
                    let row = call.start;
                    let position = &chunk[row];
                    let values = if span.wide {
                        &group.wide
                    } else {
                        &tile.rows[row]
                    };
                    let mut execution = NativeExecution::new(None);
                    execution.tile = Some(Frame {
                        values,
                        projections: if span.wide {
                            &group.projections
                        } else {
                            &legacy.projections
                        },
                        rows: call.len(),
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
                        #[cfg(all(feature = "hip-source", target_os = "linux"))]
                        if legacy.certifies_output(i, &node.operation) {
                            continue;
                        }
                        if matches!(node.operation, PlanOperation::AppendKv) {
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
            if let Some(row) = readout {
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
            }
        }
        Ok(count)
    }
}
