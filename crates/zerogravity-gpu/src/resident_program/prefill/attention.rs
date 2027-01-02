//! Closed dense attention on consecutive packed prompt rows.
use super::super::row_schedule::Attention;
use super::*;
use crate::hip::ordered_attention::F32Layout;

// No projection pack survives the append. Reuse three disjoint scratch
// planes for dots, scores and probabilities across all layers and widths.
const PLANES: Range<usize> = 1..4;
// Keep the existing long-context scratch ceiling even on wider projections.
const STRIPE: usize = 32;

/// Keep the original smaller tiles usable without attention, but don't
/// replace them with a larger tile that drops a closed attention span.
pub(super) fn select(
    client: &Client,
    schedule: &mut RowSchedule,
    scratch: &mut [usize; 5],
    fits: impl Fn(&[usize; 5]) -> bool,
) -> bool {
    let hw = &client.properties().hardware;
    let rows = schedule.rows.min(STRIPE);
    if hw.max_bindings < 10 || hw.max_cube_count.2 < rows as u32 {
        return rows <= BASE_TILE_ROWS;
    }
    let capacity = schedule.plan.prefix_capacity();
    for span in &mut schedule.spans {
        let Some(attention) = Attention::closed(
            &schedule.plan.state_nodes()[span.nodes.clone()],
            &schedule.offsets,
        ) else {
            continue;
        };
        if attention.geometry.width != ORDERED_HEAD_WIDTH {
            continue;
        }
        let plane = rows * attention.geometry.query_heads * capacity * 4;
        let mut peak = *scratch;
        for size in &mut peak[PLANES] {
            *size = (*size).max(plane);
        }
        if fits(&peak) {
            *scratch = peak;
            span.attention = Some(Box::new(attention));
        } else if rows > BASE_TILE_ROWS {
            return false;
        }
    }
    true
}

pub(super) fn bind(
    program: &ResidentProgram,
    schedule: &RowSchedule,
    rows: usize,
    mut wide: Vec<DeviceBuffer>,
) -> Result<Vec<DeviceBuffer>> {
    let scratch = &program.legacy()?.scratch[PLANES];
    for attention in schedule.spans.iter().filter_map(|s| s.attention.as_ref()) {
        for (id, buffer) in attention.planes.into_iter().zip(scratch) {
            let value = &mut wide[id.0 as usize];
            let n = value.elements * rows.min(STRIPE);
            *value = DeviceBuffer::new(physical_layout::subview(buffer, 0, bytes(n, 4)?)?, n);
        }
    }
    Ok(wide)
}

fn bank(state: &StateBuffers) -> Result<[&Handle; 2]> {
    let StateBuffers::Kv { keys, values } = state else {
        return Err(Error::State("invalid prompt KV banks".into()));
    };
    Ok([&keys.handle, &values.handle])
}

impl ResidentProgram {
    pub(super) fn enqueue_prompt_attention(
        &self,
        client: &Client,
        attention: &Attention,
        root: &Position,
        positions: &[Position],
        wide: &[DeviceBuffer],
    ) -> Result<usize> {
        let rows = positions.len();
        let slot = attention.slot;
        let [root_k, root_v] = bank(&root.binding(slot).prior)?;
        let [alt_k, alt_v] = bank(positions[rows - 2].candidate(slot))?;
        let [next_k, next_v] = bank(positions[rows - 1].candidate(slot))?;
        let handle = |id: ValueId| &wide[id.0 as usize].handle;
        let [query, keys, values] = attention.inputs.map(handle);
        let [dots, scores, probabilities] = attention.planes.map(handle);
        let capacity = self.plan.prefix_capacity();
        let valid = positions[0].parameters.valid_tokens;
        let layout = F32Layout::dense(attention.geometry, capacity, valid, rows)?;
        // SAFETY: execute_inner owns the immutable root and alternates two
        // distinct private banks. Each even tile ends in next. The closed span
        // owns all three planes until PV, on the original sticky flight.
        unsafe {
            layout.append(
                client,
                positions[0].parameters.position != root.parameters.position,
                [
                    root_k,
                    root_v,
                    keys,
                    values,
                    alt_k,
                    alt_v,
                    next_k,
                    next_v,
                    &self.status,
                ],
            )?;
            // The entire KV suffix is available, but each query reads only
            // its causal prefix. Recycle the same bounded planes in order.
            let stripe = rows.min(STRIPE);
            let heads = attention.geometry.query_heads;
            let vector_bytes = heads * attention.geometry.width * 4;
            for offset in (0..rows).step_by(stripe) {
                let first = valid + offset;
                let pitch = (first + stripe - 1).next_multiple_of(KV_PADDING);
                let band =
                    F32Layout::dense_pitch(attention.geometry, capacity, first, stripe, pitch)?;
                let vector =
                    |h| physical_layout::subview(h, offset * vector_bytes, stripe * vector_bytes);
                let plane = |h| physical_layout::subview(h, 0, stripe * heads * pitch * 4);
                band.attend(
                    client,
                    attention.scale,
                    [&vector(query)?, next_k, next_v],
                    [
                        &plane(dots)?,
                        &plane(scores)?,
                        &plane(probabilities)?,
                        &vector(handle(attention.output))?,
                    ],
                    &self.status,
                )?;
            }
        }
        Ok(1 + 3 * rows.div_ceil(STRIPE))
    }
}
