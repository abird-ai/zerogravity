//! Keep two ordinary BF16 projection results live through their shared activation.
use super::*;
use crate::program_kernels::NONFINITE_VALUE;
use crate::source_activation::silu_bf16;
use crate::source_arithmetic::{bf16, finite, mul, mul_ieee};

#[cube]
fn product(
    gate: u32,
    up: u32,
    lane: usize,
    status: &[Atomic<u32>],
    table: &[f32],
    #[comptime] lookup: bool,
    #[comptime] ieee: bool,
) -> f32 {
    let x = widen_word(gate, lane, status, NONFINITE_VALUE);
    let y = widen_word(up, lane, status, NONFINITE_VALUE);
    let s = bf16(silu_bf16(x, table, lookup));
    let z = bf16(if comptime!(ieee) {
        if finite(s) & finite(y) {
            mul_ieee(s, y)
        } else {
            mul(s, y)
        }
    } else {
        mul(s, y)
    });
    if !finite(z) {
        status[0].fetch_or(NONFINITE_VALUE);
    }
    z
}

/// One writer per packed destination word. Neither compact plane has padding
/// between token rows. Preserve both BF16 stores and the down pack's sticky bit.
#[cube(launch_unchecked)]
pub(crate) fn silu_mul_pack(
    gate: &[u32],
    up: &[u32],
    output: &mut [u32],
    status: &[Atomic<u32>],
    table: &[f32],
    #[comptime] lookup: bool,
    #[comptime] ieee: bool,
) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        let g = gate[i];
        let u = up[i];
        let low = product(g, u, 0usize, status, table, lookup, ieee);
        let high = product(g, u, 1usize, status, table, lookup, ieee);
        output[i] = pack_word(low, high, status);
    }
}

/// No new backing. Return None only before submission, if the compact layout
/// cannot use these three already-admitted scratch leases.
#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue(
    [gate, up, down]: [&PreparedBf16Projection; 3],
    flight: &mut Flight<'_>,
    b: Bf16ProjectionBindings<'_>,
    rows: usize,
    native: &crate::hip::native::PreparedSourceNative,
    workspace: &ResidentLease,
    projection_order: crate::hip::dense::ProjectionOrder,
    table: &ResidentLease,
    lookup: bool,
    decode: bool,
    pack_input: bool,
) -> Result<Option<usize>> {
    let k = gate.matrix.columns();
    let hidden = gate.matrix.rows();
    let n = down.matrix.rows();
    if up.matrix.columns() != k
        || up.matrix.rows() != hidden
        || down.matrix.columns() != hidden
        || ![k, hidden, n].iter().all(|v| v.is_multiple_of(2))
    {
        return Ok(None);
    }
    let (inputs, outputs) = row_extents(rows, k, n)?;
    let (_, middle) = row_extents(rows, k, hidden)?;
    let service = b.output_lease.service();
    let client = service.client();
    // Original allocation prefixes, never adjacent guessed offsets. Packed
    // kernels bind u32 words; Dense checks its actual BF16 and workspace pointers.
    for (lease, bytes) in [
        (b.packed, inputs.max(middle) * 2),
        (b.accumulation, middle.max(outputs) * 2),
        (b.flags, middle * 2),
    ] {
        if lease.bytes() < bytes
            || !BufferRange::new(&lease.handle())?
                .bytes
                .start
                .is_multiple_of(4)
        {
            return Ok(None);
        }
    }
    let owners = [
        b.input_lease,
        b.output_lease,
        b.packed,
        b.accumulation,
        b.flags,
        b.status,
        workspace,
        table,
    ];
    let contracts = [
        (BufferRole::Activation, DeviceAccess::Read),
        (BufferRole::Activation, DeviceAccess::Write),
        (BufferRole::Scratch, DeviceAccess::Write),
        (BufferRole::Scratch, DeviceAccess::Write),
        (BufferRole::Scratch, DeviceAccess::Write),
        (BufferRole::Scratch, DeviceAccess::Write),
        (BufferRole::Scratch, DeviceAccess::Write),
        (BufferRole::ImmutableWeights, DeviceAccess::Read),
    ];
    flight.require_accesses(owners.into_iter().zip(contracts.map(|(_, access)| access)))?;
    for (i, (&lease, (role, _))) in owners.iter().zip(contracts).enumerate() {
        if lease.role() != role {
            return Err(Error::State("compact projection lease role".into()));
        }
        let range = BufferRange::new(&lease.handle())?;
        for &peer in &owners[..i] {
            // The SSA slot allocator may recycle X for the final widened result.
            // X is last read by the very first command, before any result write.
            if i == 1 && peer.id() == lease.id() {
                continue;
            }
            if peer.id() == lease.id() || range.overlaps(&BufferRange::new(&peer.handle())?) {
                return Err(Error::State("compact projection leases alias".into()));
            }
        }
    }
    require_view(b.input_lease, b.input, inputs * 4)?;
    require_view(b.output_lease, b.output, outputs * 4)?;
    let x = view(b.packed, 0, inputs * 2)?;
    let g = view(b.accumulation, 0, middle * 2)?;
    let u = view(b.flags, 0, middle * 2)?;
    let a = view(b.packed, 0, middle * 2)?;
    let d = view(b.accumulation, 0, outputs * 2)?;
    let status = view(b.status, 0, 4)?;
    let table_words = if lookup {
        zerogravity_core::numerics::sleef::BF16_WORDS
    } else {
        1
    };
    if !table.is_initialized() {
        return Err(Error::State(
            "compact projection activation table not ready".into(),
        ));
    }
    let table = view(table, 0, table_words * 4)?;
    let dense = crate::hip::dense::Dense::new(native, service, workspace, flight)?
        .with_projection_order(projection_order);
    let wg = gate.native_weight(service, flight, &owners)?;
    let wu = up.native_weight(service, flight, &owners)?;
    let wd = down.native_weight(service, flight, &owners)?;
    // SAFETY: exclusive flight accesses and bounded prefixes above. Each GEMM
    // uses its own original weight, pitch and compact C=D. No pointer array.
    unsafe {
        if pack_input {
            pack::launch_unchecked(
                client,
                grid(inputs / 2),
                threads(),
                arg(b.input, inputs),
                arg(&x, inputs / 2),
                arg(&status, 1),
            );
        }
        let projections =
            if let Some(pair) = gate.vector_pair_geometry(up, rows, decode, projection_order) {
                gate.enqueue_vector_pair(
                    client,
                    pair,
                    [&wg, &wu, &x, &status],
                    crate::hip::wmma::PairOutput::Packed([&g, &u]),
                )?;
                1
            } else {
                gate.native_compact(&dense, client, rows, [&x, &wg, &g, &status], decode)?
                    + up.native_compact(&dense, client, rows, [&x, &wu, &u, &status], decode)?
            };
        silu_mul_pack::launch_unchecked(
            client,
            grid(middle / 2),
            threads(),
            arg(&g, middle / 2),
            arg(&u, middle / 2),
            arg(&a, middle / 2),
            arg(&status, 1),
            arg(&table, table_words),
            lookup,
            true,
        );
        if let Some(geometry) = down.full_k_geometry(rows, decode, projection_order) {
            let handles = [&wd, &a, b.output, &status];
            down.native_widened(client, geometry, handles, n, 0)?;
            Ok(Some(2 + usize::from(pack_input) + projections))
        } else {
            let final_projections =
                down.native_compact(&dense, client, rows, [&a, &wd, &d, &status], false)?;
            widen::launch_unchecked(
                client,
                grid(outputs),
                threads(),
                arg(&d, outputs / 2),
                arg(b.output, outputs),
                arg(&status, 1),
                NONFINITE_VALUE,
            );
            Ok(Some(
                2 + usize::from(pack_input) + projections + final_projections,
            ))
        }
    }
}
