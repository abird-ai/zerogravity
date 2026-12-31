//! One source phase sequence per position, shared across heads.
use super::*;
use crate::{
    hip::ordered_f32::Operation,
    resident_program::{
        BufferRange, ResidentOutput, bytes, checked_sum, physical_layout::subview,
        row_schedule::chunks,
    },
    rope_angles::{MAX_HALF, PreparedAngles},
    source_trig::{TRIG_TABLES, sincos_angles},
};
use cubecl::{client::Client, server::Handle};
use futures_lite::future::block_on;
use zerogravity_core::numerics::all_finite_f32;

// PreparedAngles produces one power-of-two tile in a single Wave32.
const ANGLE_ROWS: usize = 32;

/// # Safety
/// For the checked position range, one armed, ordered flight owns disjoint
/// F32 angles for the largest tile, immutable F64 TRIG_TABLES and `2 * pairs`
/// F32 trig words per position. Reuse scratch only after enqueueing its last
/// consumer on the same queue.
pub(super) unsafe fn angles(
    client: &Client,
    positions: Range<usize>,
    theta_scale: f32,
    pairs: usize,
    angles: &Handle,
    tables: &Handle,
    trig: &Handle,
) -> Result<()> {
    let rows = positions.len();
    for (tile, _) in chunks(rows, ANGLE_ROWS, ResidentOutput::StateOnly) {
        let words = tile.len() * pairs;
        let view;
        let target = if tile.len() == rows {
            trig
        } else {
            view = subview(trig, tile.start * pairs * 8, words * 8)?;
            &view
        };
        PreparedAngles::consecutive(
            client,
            angles,
            (positions.start + tile.start) as f32,
            theta_scale,
            pairs,
            tile.len(),
        )?
        .launch(client)?;
        // SAFETY: consume every angle before reusing the tile scratch. Each
        // tile writes its own consecutive interleaved (sin, cos) rows.
        unsafe {
            sincos_angles::launch_unchecked(
                client,
                grid(words),
                threads(),
                arg(angles, words),
                arg(tables, TRIG_TABLES.len()),
                arg(target, 2 * words),
                words,
            );
        }
    }
    Ok(())
}

impl HipWindowProjector {
    pub(super) fn rotate(
        &self,
        width: usize,
        rotate: usize,
        theta_scale: f32,
        positions: Range<usize>,
        values: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        let n = values.len();
        let rows = positions.len();
        let pairs = rotate / 2;
        if !(1..=crate::hip::ordered_f32::MAX_HEAD_WIDTH).contains(&width)
            || n == 0
            || rows == 0
            || !n.is_multiple_of(rows)
            || !(n / rows).is_multiple_of(width)
            || rotate == 0
            || rotate > width
            || !rotate.is_multiple_of(2)
            || positions.end - 1 > i32::MAX as usize
            || !(0. < theta_scale && theta_scale <= 1.)
        {
            return Err(Error::Malformed("HIP rotary geometry or phase".into()));
        }
        if pairs > MAX_HALF {
            return Err(Error::Unsupported("HIP ordered rotary width".into()));
        }
        // Check the entire run before rounding to FP32, including scalar tails.
        if rows > 1 && positions.end - 1 > 1 << 24 {
            return Err(Error::Limit("inexact consecutive RoPE positions".into()));
        }
        let client = self.service.client();
        let limits = client.properties();
        let max = limits.hardware.max_cube_count;
        let value_bytes = bytes(n, 4)?;
        // At least one complete head per row bounds rows * pairs by n / 2.
        let phase_words = pairs * (1 << rows.min(ANGLE_ROWS).ilog2());
        let phase_bytes = bytes(phase_words, 4)?;
        let trig_bytes = bytes(rows * pairs, 8)?;
        let table = f64::as_bytes(&TRIG_TABLES);
        if n > u32::MAX as usize / 16
            || value_bytes.max(table.len()).max(trig_bytes) as u64 > limits.memory.max_page_size
            || (n / rows).div_ceil(128).max(phase_words.div_ceil(32)) > max.0 as usize
            || rows > max.1 as usize
            || max.2 == 0
        {
            return Err(Error::Limit("HIP rotary extent or grid".into()));
        }
        if !all_finite_f32(values) {
            return Err(Error::Malformed("nonfinite HIP rotary input".into()));
        }
        // Only input, table, output and the round-trip status cross the bus.
        let io = checked_sum([value_bytes, table.len(), value_bytes])?;
        let scratch = checked_sum([io, phase_bytes, trig_bytes, 4])?;
        let transfer = checked_sum([io, 8])?;
        let host = self.staging(transfer)?;
        let request = AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: scratch as u64,
        };
        let read = block_on(self.with_slot(&[request], scratch, Some(cancelled), async {
            let mut init = self.initialize(0, &host)?;
            let input = init.upload_bytes(f32::as_bytes(values), BufferRole::Scratch)?;
            let tables = init.upload_bytes(table, BufferRole::Scratch)?;
            let phase = init.allocate_empty(phase_bytes, BufferRole::Scratch)?;
            let trig = init.allocate_empty(trig_bytes, BufferRole::Scratch)?;
            let output = init.allocate_empty(value_bytes, BufferRole::Scratch)?;
            let status = init.upload_zeroed(4, BufferRole::Scratch)?;
            let leases = [&input, &tables, &phase, &trig, &output, &status];
            self.settle(init, leases.into_iter()).await?;
            active(cancelled)?;
            if !self.service.pairwise_disjoint_iter(leases.into_iter())? {
                return Err(Error::State("overlapping HIP rotary leases".into()));
            }
            let back = [output.readback(0, value_bytes)?, status.readback(0, 4)?];
            let accesses = [
                (input, DeviceAccess::Read),
                (tables, DeviceAccess::Read),
                (phase, DeviceAccess::Write),
                (trig, DeviceAccess::Write),
                (output.clone(), DeviceAccess::Write),
                (status, DeviceAccess::Write),
            ];
            let [input, tables, phase, trig, result, status] =
                accesses.each_ref().map(|(lease, _)| lease.handle());
            // enqueue_with preflights input, trig, result and status. Check the
            // two additional CubeCL bindings before arming the same flight.
            for (handle, len, align) in [(&phase, phase_bytes, 4), (&tables, table.len(), 8)] {
                BufferRange::new(handle)?.require_exact_len(len)?;
                if handle.service != client.service_id()
                    || !handle.offset_start.unwrap_or(0).is_multiple_of(align)
                {
                    return Err(Error::State("HIP rotary phase binding".into()));
                }
            }
            let op = Operation::Rotary {
                rows,
                width,
                pairs,
                input: &input,
                trig: &trig,
                output: &result,
            };
            // SAFETY: attach checked WideF64 and wave32. The bounded phases,
            // disjoint full leases and sticky word share one ordered submission.
            let flight = unsafe {
                op.enqueue_with(client, n, &status, || {
                    active(cancelled)?;
                    let flight = self.arm(0, &accesses, &host)?;
                    angles(
                        client,
                        positions,
                        theta_scale,
                        pairs,
                        &phase,
                        &tables,
                        &trig,
                    )?;
                    Ok(flight)
                })?
            };
            physical::finish(flight, &[output], &back, n, cancelled).await
        }))?;
        Readout {
            values: read,
            _host: host,
        }
        .copy_to(values);
        Ok(())
    }
}
