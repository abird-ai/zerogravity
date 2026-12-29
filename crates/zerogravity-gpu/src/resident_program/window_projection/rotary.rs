//! One source phase sequence shared by all heads at the same position.
use super::*;
use crate::{
    hip::ordered_f32::Operation,
    resident_program::{BufferRange, bytes, checked_sum},
    rope_angles::{MAX_HALF, PreparedAngles},
    source_trig::{TRIG_TABLES, sincos_angles},
};
use cubecl::{client::Client, server::Handle};
use futures_lite::future::block_on;
use zerogravity_core::numerics::all_finite_f32;

/// # Safety
/// One armed, ordered flight owns disjoint `pairs` F32 angles, the immutable
/// F64 TRIG_TABLES and `2 * pairs` F32 trig words on this client. Reuse the
/// scratch only after enqueueing its last consumer on the same queue.
pub(super) unsafe fn angles(
    client: &Client,
    position: usize,
    theta_scale: f32,
    pairs: usize,
    angles: &Handle,
    tables: &Handle,
    trig: &Handle,
) -> Result<()> {
    if position > i32::MAX as usize {
        return Err(Error::Malformed("HIP rotary position".into()));
    }
    PreparedAngles::single(client, angles, position as f32, theta_scale, pairs)?.launch(client)?;
    // SAFETY: the ordered producer just wrote every angle; the caller owns
    // the full table and interleaved (sin, cos) destination through completion.
    unsafe {
        sincos_angles::launch_unchecked(
            client,
            grid(pairs),
            threads(),
            arg(angles, pairs),
            arg(tables, TRIG_TABLES.len()),
            arg(trig, 2 * pairs),
            pairs,
        );
    }
    Ok(())
}

impl HipWindowProjector {
    pub(super) fn rotate(
        &self,
        width: usize,
        rotate: usize,
        theta_scale: f32,
        position: usize,
        values: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        let n = values.len();
        let pairs = rotate / 2;
        if !(1..=crate::hip::ordered_f32::MAX_HEAD_WIDTH).contains(&width)
            || n == 0
            || !n.is_multiple_of(width)
            || rotate == 0
            || rotate > width
            || !rotate.is_multiple_of(2)
            || position > i32::MAX as usize
            || !(0. < theta_scale && theta_scale <= 1.)
        {
            return Err(Error::Malformed("HIP rotary geometry or phase".into()));
        }
        if pairs > MAX_HALF {
            return Err(Error::Unsupported("HIP ordered rotary width".into()));
        }
        let client = self.service.client();
        let limits = client.properties();
        let max = limits.hardware.max_cube_count;
        let row = bytes(n, 4)?;
        let table = f64::as_bytes(&TRIG_TABLES);
        if n > u32::MAX as usize / 16
            || row.max(table.len()).max(8 * pairs) as u64 > limits.memory.max_page_size
            || n.div_ceil(128) > max.0 as usize
            || max.1 == 0
            || max.2 == 0
        {
            return Err(Error::Limit("HIP rotary extent or grid".into()));
        }
        if !all_finite_f32(values) {
            return Err(Error::Malformed("nonfinite HIP rotary input".into()));
        }
        // Only input, table, output and the round-trip status cross the bus.
        let io = checked_sum([row, table.len(), row])?;
        let scratch = checked_sum([io, 4 * pairs, 8 * pairs, 4])?;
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
            let phase = init.allocate_empty(4 * pairs, BufferRole::Scratch)?;
            let trig = init.allocate_empty(8 * pairs, BufferRole::Scratch)?;
            let output = init.allocate_empty(row, BufferRole::Scratch)?;
            let status = init.upload_zeroed(4, BufferRole::Scratch)?;
            let leases = [&input, &tables, &phase, &trig, &output, &status];
            self.settle(init, leases.into_iter()).await?;
            active(cancelled)?;
            if !self.service.pairwise_disjoint_iter(leases.into_iter())? {
                return Err(Error::State("overlapping HIP rotary leases".into()));
            }
            let back = [output.readback(0, row)?, status.readback(0, 4)?];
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
            for (handle, len, align) in [(&phase, 4 * pairs, 4), (&tables, table.len(), 8)] {
                BufferRange::new(handle)?.require_exact_len(len)?;
                if handle.service != client.service_id()
                    || !handle.offset_start.unwrap_or(0).is_multiple_of(align)
                {
                    return Err(Error::State("HIP rotary phase binding".into()));
                }
            }
            let op = Operation::Rotary {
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
                    let flight = self.arm(0, &accesses, &host)?;
                    angles(client, position, theta_scale, pairs, &phase, &tables, &trig)?;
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
