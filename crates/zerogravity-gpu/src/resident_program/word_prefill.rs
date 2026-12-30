//! Host planning for consecutive GGUF positions. No request cohort,
//! device capability, allocation, or permission to launch a word tile.
use super::row_schedule::{RowMode, RowSchedule, chunks};
use super::*;
use crate::quantization::ProjectionFormat;
use zerogravity_core::encoding::ScalarDType;

/// Incremental storage over a serial program, not a device admission.
/// The committed root and two private state banks stay with the session.
#[derive(Debug)]
pub struct WordPrefill {
    pub tile_rows: usize,
    pub tiles: usize,
    pub scalar_tail: usize,
    pub projections_per_tile: usize,
    pub packs_per_tile: usize,
    pub state_writes: usize,
    /// Zero-based position within this prompt, not a padded tile index.
    pub readout: Option<usize>,
    pub readout_copies: usize,
    pub serial_workspace_bytes: usize,
    pub arena_bytes: usize,
    pub scratch_growth: usize,
    pub status_bytes: usize,
    pub extra_bytes: usize,
}

pub(super) struct Layout {
    pub(super) schedule: RowSchedule,
    // Peak binding extents, not a sum over layers or sibling matrices.
    pub(super) bindings: [usize; 7],
    pub(super) extra_bytes: usize,
}

impl Layout {
    pub(super) fn select(
        plan: &Arc<ForwardPlan>,
        base: &ResidentPreflight,
        positions: usize,
        available: usize,
    ) -> Result<Option<Self>> {
        for rows in [8, 4, 2] {
            if rows <= positions
                && let Some(layout) = Self::for_rows(plan, base, rows, available)?
            {
                return Ok(Some(layout));
            }
        }
        Ok(None)
    }

    pub(super) fn for_rows(
        plan: &Arc<ForwardPlan>,
        base: &ResidentPreflight,
        rows: usize,
        available: usize,
    ) -> Result<Option<Self>> {
        let mut bindings = [0; 7];
        let schedule = RowSchedule::build(plan, base, rows, available, |node| {
            let PlanOperation::Project { tensor } = &node.operation else {
                // No native gate or staged gate scratch assumed.
                return RowMode::basic(node, plan, base, rows);
            };
            if tensor.kind == StoredTensorEncoding::Scalar(ScalarDType::F32) {
                return Ok(RowMode::Ordered);
            }
            if !ProjectionFormat::new(tensor.kind)?.dot.has_word_rows() {
                return Ok(RowMode::Unsupported);
            }
            let l = ActivationLayout::new(tensor.kind, tensor.columns, tensor.rows)?;
            let sizes = match l.binding_bytes(rows) {
                // A narrower tile can still fit the shader index domain.
                Err(Error::Limit(_)) => return Ok(RowMode::Unsupported),
                result => result?,
            };
            for (peak, size) in bindings.iter_mut().zip(sizes) {
                *peak = (*peak).max(size);
            }
            Ok(RowMode::Wide)
        })?;
        let Some(schedule) = schedule else {
            return Ok(None);
        };
        // Grow the five serial slots before allocation. Unlike a packed dot,
        // scales and offsets are live alongside both flag arrays. One separate
        // pair suffices: WordProjection merges them before scratch reuse.
        let growth = bindings[..5]
            .iter()
            .zip(base.scratch)
            .map(|(&need, have)| need.saturating_sub(have));
        let extra_bytes = checked_sum(growth.chain([schedule.bytes, bindings[5], bindings[6]]))?;
        if bindings[0] == 0 || extra_bytes > available {
            return Ok(None);
        }
        Ok(Some(Self {
            schedule,
            bindings,
            extra_bytes,
        }))
    }

    fn describe(self, positions: usize, serial_workspace_bytes: usize) -> Result<WordPrefill> {
        let Self {
            schedule,
            bindings,
            extra_bytes,
        } = self;
        let plan = &schedule.plan;
        let output = if plan.logits().is_some() {
            ResidentOutput::Logits
        } else {
            ResidentOutput::StateOnly
        };
        let mut projections_per_tile = 0;
        let mut packs_per_tile = 0;
        for step in projection::steps(plan.state_nodes(), |_| false) {
            if let Some(step) = step? {
                projections_per_tile += 1;
                packs_per_tile += usize::from(!step.reuse);
            }
        }
        let mut tiles = 0;
        let mut state_writes = 0;
        let mut scalar_tail = 0;
        let mut readout = None;
        let mut readout_copies = 0;
        for (range, terminal) in chunks(positions, schedule.rows, output) {
            if range.len() == 1 {
                // Serial tail uses the original program and needs no handoff.
                scalar_tail += 1;
                state_writes += plan.proposed_domains().len();
            } else {
                tiles += 1;
                for span in &schedule.spans {
                    let writes = plan.state_nodes()[span.nodes.clone()]
                        .iter()
                        .filter(|n| n.state.is_some())
                        .count();
                    state_writes += writes * span.calls(range.len(), true).count();
                }
                if terminal.is_some() {
                    readout_copies = schedule.readout.len();
                    for &id in &schedule.readout {
                        if schedule.offsets[id].is_none() {
                            return Err(Error::State("missing prompt readout slab".into()));
                        }
                    }
                }
            }
            readout = terminal.map(|row| range.start + row);
        }
        let status_bytes = bindings[5] + bindings[6];
        Ok(WordPrefill {
            tile_rows: schedule.rows,
            tiles,
            scalar_tail,
            projections_per_tile,
            packs_per_tile,
            state_writes,
            readout,
            readout_copies,
            serial_workspace_bytes,
            arena_bytes: schedule.bytes,
            scratch_growth: extra_bytes - schedule.bytes - status_bytes,
            status_bytes,
            extra_bytes,
        })
    }
}

/// Largest diagnostic word width that fits the incremental byte limit.
/// No candidate for a single position, missing row kernel or insufficient
/// space. Affine K still requires its own arithmetic and provider checks.
pub fn plan_word_prefill(
    source: &dyn TensorSource,
    plan: &Arc<ForwardPlan>,
    positions: usize,
    available: usize,
) -> Result<Option<WordPrefill>> {
    if positions == 0 || positions > plan.prefix_capacity() {
        return Err(Error::Limit(
            "prompt exceeds resident capacity or is empty".into(),
        ));
    }
    let base = ResidentProgram::preflight(source, plan)?;
    Layout::select(plan, &base, positions, available)?
        .map(|layout| layout.describe(positions, base.workspace_bytes))
        .transpose()
}
