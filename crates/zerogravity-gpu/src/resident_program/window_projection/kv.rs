//! Append-only resident KV. Only the session publishes a prefix; a retry
//! discards the private suffix by moving the cursor, never by copying a plane.
use super::*;
use crate::{
    attention_softmax::MAX_WIDTH,
    hip::{ordered_attention::WindowAttention, ordered_f32::Operation},
    program_kernels::{checked_copy_words, copy_strided_words},
    resident_leases::ResidentLease,
    resident_program::checked_sum,
};
use cubecl::server::Handle;
use futures_lite::future::block_on;
use zerogravity_artifacts::source_weights::WindowWorkspace;
use zerogravity_core::{
    accelerator::{KvBank, KvBankGeometry, KvQuery},
    numerics::all_finite_f32,
    session_root::RootBinding,
};

struct Bank<'a> {
    owner: &'a HipWindowProjector,
    base: RootBinding,
    shape: KvBankGeometry,
    planes: [ResidentLease; 2],
    cursor: usize,
    _metadata: WindowWorkspace,
}

pub(super) fn open<'a>(
    owner: &'a HipWindowProjector,
    base: RootBinding,
    shape: KvBankGeometry,
    seed: Option<(&[f32], &[f32])>,
    cancelled: &AtomicBool,
) -> Result<Box<dyn KvBank + 'a>> {
    owner.require_fresh(base, seed.is_some(), cancelled)?;
    if !(1..=MAX_WIDTH).contains(&shape.capacity)
        || shape.width != 256
        || shape.heads == 0
        || shape.kv_heads == 0
        || !shape.heads.is_multiple_of(shape.kv_heads)
    {
        return Err(Error::Unsupported("HIP KV bank geometry".into()));
    }
    let pitch = shape.capacity.next_multiple_of(32);
    let peak = shape
        .heads
        .checked_mul(pitch.max(shape.width))
        .filter(|&n| n <= u32::MAX as usize / 16)
        .ok_or_else(|| Error::Limit("HIP attention row or softmax extent".into()))?;
    let row = shape.kv_heads * shape.width;
    checked_copy_words(1, row, row, row)?;
    let plane = row
        .checked_mul(4 * shape.capacity)
        .filter(|&n| n <= u32::MAX as usize)
        .ok_or_else(|| Error::Limit("HIP KV plane extent".into()))?;
    let props = owner.service.client().properties();
    let max = props.hardware.max_cube_count;
    if plane.max(4 * peak) as u64 > props.memory.max_page_size
        || row.div_ceil(32).max(pitch).max(shape.heads) > max.0 as usize
        || shape.heads > max.1 as usize
        || max.2 == 0
    {
        return Err(Error::Limit("HIP KV page or grid extent".into()));
    }
    if base.frontier() > shape.capacity as u64 {
        return Err(Error::Limit("HIP KV frontier exceeds capacity".into()));
    }
    let cursor = base.frontier() as usize;
    let (keys, values) = seed.unzip();
    let keys = physical::checked_seed(keys, cursor * row)?;
    let values = physical::checked_seed(values, cursor * row)?;
    let total = checked_sum([plane, plane])?;
    let metadata = owner.source.reserve_workspace(size_of::<Bank<'_>>())?;
    let host = owner.plane_staging(total)?;
    let planes = block_on(owner.with_slot(
        &[AllocationRequest {
            kind: AllocationClass::KvCache,
            bytes: total as u64,
        }],
        total,
        Some(cancelled),
        async {
            let mut init = owner.initialize(base.root(), &host)?;
            let planes = [
                physical::initial_plane(&mut init, plane, keys)?,
                physical::initial_plane(&mut init, plane, values)?,
            ];
            owner.settle(init, planes.iter()).await?;
            if !owner.service.pairwise_disjoint(&planes)?
                || !planes.iter().all(ResidentLease::is_initialized)
            {
                return Err(Error::State("invalid HIP KV allocation".into()));
            }
            Ok(planes)
        },
    ))?;
    Ok(Box::new(Bank {
        owner,
        base,
        shape,
        planes,
        cursor,
        _metadata: metadata,
    }))
}

impl Bank<'_> {
    fn observe(&self, base: RootBinding) -> Result<usize> {
        self.owner.service.ensure_usable()?;
        if base.source() != self.base.source()
            || base.session() != self.base.session()
            || base.session_epoch() != self.base.session_epoch()
            || base.root() < self.base.root()
            || base.frontier() > self.cursor as u64
        {
            return Err(Error::State("foreign or incomplete HIP KV prefix".into()));
        }
        Ok(base.frontier() as usize)
    }

    fn handles<const N: usize>(
        &self,
        accesses: &[(ResidentLease, DeviceAccess); N],
    ) -> Result<[Handle; N]> {
        self.owner.check_bank_accesses(accesses)?;
        Ok(accesses.each_ref().map(|(lease, _)| lease.handle()))
    }
}

// Internal holes preserve absolute reduction lanes without a PV operation.
// Trailing omissions, like alignment padding, contribute explicit zeroes.
fn lane_map<'a>(
    view: WindowAttention,
    preserve_lanes: bool,
    positions: impl Fn(usize) -> &'a [usize],
) -> Vec<u32> {
    let mut map = Vec::with_capacity(view.pitch * view.rows);
    for i in 0..view.rows {
        let start = i * view.pitch;
        if view.sparse {
            for &position in positions(i) {
                if preserve_lanes {
                    map.resize(start + position, u32::MAX);
                }
                map.push(position as u32);
            }
        } else {
            map.extend(0..(view.visible + i) as u32);
        }
        map.resize(start + view.pitch, u32::MAX - 1);
    }
    map
}

impl KvBank for Bank<'_> {
    fn begin(
        &mut self,
        authority: &zerogravity_core::session_root::SessionAuthority,
    ) -> Result<()> {
        // An old snapshot binding must never authorize rewinding a live prefix.
        let base = authority.binding();
        self.cursor = self.observe(base)?;
        self.base = base;
        Ok(())
    }

    fn frontier(&self) -> usize {
        self.cursor
    }

    fn append(&mut self, key: &[f32], value: &[f32], cancelled: &AtomicBool) -> Result<()> {
        active(cancelled)?;
        let width = self.shape.kv_heads * self.shape.width;
        let len = key.len();
        let rows = len / width;
        if rows > self.shape.capacity - self.cursor {
            return Err(Error::Limit("HIP KV capacity exhausted".into()));
        }
        if rows == 0
            || !len.is_multiple_of(width)
            || value.len() != len
            || !all_finite_f32(key)
            || !all_finite_f32(value)
        {
            return Err(Error::Malformed("invalid HIP KV rows".into()));
        }
        checked_copy_words(1, len, len, len)?;
        if len.div_ceil(32)
            > self
                .owner
                .service
                .client()
                .properties()
                .hardware
                .max_cube_count
                .0 as usize
        {
            return Err(Error::Limit("HIP KV append grid".into()));
        }
        let offset = self.cursor * width;
        let words = self.shape.capacity * width;
        let owner = self.owner;
        let root = self.base.root();
        let bytes = 4 * (2 * len + 1);
        let host = owner.staging(bytes + 4)?;
        let request = AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: bytes as u64,
        };
        block_on(owner.with_slot(&[request], bytes, Some(cancelled), async {
            let mut init = owner.initialize(root, &host)?;
            let k = init.upload_bytes(f32::as_bytes(key), BufferRole::Scratch)?;
            let v = init.upload_bytes(f32::as_bytes(value), BufferRole::Scratch)?;
            let status = init.upload_zeroed(4, BufferRole::Scratch)?;
            owner.settle(init, [&k, &v, &status].into_iter()).await?;
            active(cancelled)?;
            let back = [status.readback(0, 4)?];
            let accesses = [
                (k, DeviceAccess::Read),
                (v, DeviceAccess::Read),
                (self.planes[0].clone(), DeviceAccess::Write),
                (self.planes[1].clone(), DeviceAccess::Write),
                (status, DeviceAccess::Write),
            ];
            let [k, v, keys, values, status] = self.handles(&accesses)?;
            let flight = owner.arm(root, &accesses, &host)?;
            for (source, destination) in [(&k, &keys), (&v, &values)] {
                // SAFETY: one contiguous, checked range past the prefix, distinct
                // full original leases and a shared, initialized sticky word.
                unsafe {
                    copy_strided_words::launch_unchecked(
                        owner.service.client(),
                        grid(len),
                        threads(),
                        arg(source, len),
                        arg(destination, words),
                        arg(&status, 1),
                        0,
                        offset as u32,
                        len as u32,
                        len as u32,
                        1,
                        len,
                        true,
                    );
                }
            }
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            if owner.interrupt_kv.swap(false, Ordering::AcqRel) {
                return Err(Error::State("interrupted KV append".into()));
            }
            physical::finish_checked(
                flight,
                &self.planes,
                &back,
                cancelled,
                physical::append_status,
            )
            .await
            .map(drop)
        }))?;
        self.cursor += rows;
        Ok(())
    }

    fn attend_suffix(
        &self,
        batch: KvQuery<'_>,
        row_ends: &[usize],
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        let heads = self.shape.heads;
        let width = heads * self.shape.width;
        let rows = batch.query.len() / width;
        let valid_ends = if row_ends.is_empty() {
            rows == 1 || batch.positions.is_empty()
        } else {
            row_ends.len() == rows
                && row_ends.last() == Some(&batch.positions.len())
                && row_ends.is_sorted()
        };
        if self.cursor == 0
            || rows == 0
            || !batch.query.len().is_multiple_of(width)
            || output.len() != batch.query.len()
            || (rows > 1 && rows > self.cursor - self.base.frontier() as usize)
            || !valid_ends
            || !batch.scale.is_finite()
            || batch.scale <= 0.
            || !all_finite_f32(batch.query)
        {
            return Err(Error::Malformed("invalid HIP KV query or selection".into()));
        }
        let positions = |i: usize| {
            if row_ends.is_empty() {
                batch.positions
            } else {
                let start = if i == 0 { 0 } else { row_ends[i - 1] };
                &batch.positions[start..row_ends[i]]
            }
        };
        // Check the whole suffix before dispatch. A token already appended for
        // another query can still be in the future for this one.
        let prefix = self.cursor - rows;
        for i in 0..rows {
            active(cancelled)?;
            let selected = positions(i);
            if selected.len() > prefix + i + 1
                || selected.last().is_some_and(|&p| p > prefix + i)
                || !selected.is_sorted_by(|a, b| a < b)
            {
                return Err(Error::Malformed("invalid HIP KV row selection".into()));
            }
        }
        let layout = |i| {
            let selected = positions(i);
            let sparse = !selected.is_empty();
            let extent = if sparse && !batch.preserve_lanes {
                selected.len()
            } else {
                prefix + i + 1
            };
            (extent.next_multiple_of(32), sparse)
        };
        let limits = self.owner.service.client().properties();
        let grid = limits.hardware.max_cube_count;
        let mut first = 0;
        while first < rows {
            active(cancelled)?;
            // The compact pitch can shrink as well as grow. Never add extra
            // terminal +0 operations to make a group rectangular.
            let (pitch, sparse) = layout(first);
            let per_row = 8 * (width + heads * pitch) + 4 * pitch;
            let page = 4 * heads * pitch.max(self.shape.width);
            let limit = (rows - first)
                .min((HipWindowProjector::TURN_BYTES - 4) / per_row)
                .min(limits.memory.max_page_size as usize / page)
                .min(grid.0 as usize / heads)
                .min(grid.2 as usize)
                .max(1);
            let mut count = 1
                + (first + 1..first + limit)
                    .take_while(|&i| layout(i) == (pitch, sparse))
                    .count();
            if count > 1 {
                let room = self.owner.service.remaining_capacity()?.saturating_sub(4);
                count = count.min((room / per_row).max(1));
            }
            let range = first * width..(first + count) * width;
            first += self.attend_group(
                WindowAttention {
                    heads,
                    kv_heads: self.shape.kv_heads,
                    capacity: self.shape.capacity,
                    rows: count,
                    visible: prefix + first + 1,
                    pitch,
                    sparse,
                },
                KvQuery {
                    query: &batch.query[range.clone()],
                    ..batch
                },
                |i| positions(first + i),
                &mut output[range],
                cancelled,
            )?;
        }
        Ok(())
    }

    fn readback(
        &self,
        base: RootBinding,
        start: usize,
        keys: &mut [f32],
        values: &mut [f32],
    ) -> Result<()> {
        let end = self.observe(base)?;
        let width = self.shape.kv_heads * self.shape.width;
        let len = keys.len();
        if len == 0
            || values.len() != len
            || !len.is_multiple_of(width)
            || start.checked_add(len / width).is_none_or(|n| n > end)
        {
            return Err(Error::State("invalid HIP KV readback range".into()));
        }
        let offset = 4 * start * width;
        let bytes = 4 * len;
        let total = checked_sum([bytes, bytes])?;
        let owner = self.owner;
        let host = owner.staging(total)?;
        let request = AllocationRequest {
            kind: AllocationClass::KvCache,
            bytes: total as u64,
        };
        let read = block_on(owner.with_slot(&[request], 0, None, async {
            let back = [
                self.planes[0].readback(offset, bytes)?,
                self.planes[1].readback(offset, bytes)?,
            ];
            let accesses = self
                .planes
                .each_ref()
                .map(|lease| (lease.clone(), DeviceAccess::Read));
            let flight = owner.arm(base.root(), &accesses, &host)?;
            flight
                .complete_read_only_readback(&back, |read| {
                    for plane in read {
                        physical::validate_readout(std::slice::from_ref(plane), 1, len)?;
                    }
                    Ok(())
                })
                .await
        }))?;
        for (values, output) in read.into_iter().zip([keys, values]) {
            Readout {
                values,
                _host: host.clone(),
            }
            .copy_to(output);
        }
        Ok(())
    }
}

impl Bank<'_> {
    fn attend_group<'a>(
        &self,
        mut attention: WindowAttention,
        row: KvQuery<'_>,
        positions: impl Fn(usize) -> &'a [usize],
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<usize> {
        let pitch = attention.pitch;
        let width = attention.heads * self.shape.width;
        let owner = self.owner;
        let root = self.base.root();
        // Narrow only before submission. Never retry a flight or its status.
        let (_map, host) = loop {
            let map = 4 * pitch * attention.rows;
            let transfer = 8 * width * attention.rows + map + 8;
            let admission = owner
                .source
                .reserve_workspace(map)
                .and_then(|lease| owner.staging(transfer).map(|host| (lease, host)));
            match admission {
                Err(Error::Resource(_) | Error::Limit(_)) if attention.rows > 1 => {
                    attention.rows /= 2;
                }
                result => break result?,
            }
        };
        let len = width * attention.rows;
        let map_len = pitch * attention.rows;
        let n = attention.heads * map_len;
        let bytes = checked_sum([8 * len, 4 * map_len, 8 * n, 4])?;
        let request = AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: bytes as u64,
        };
        let values = block_on(owner.with_slot(&[request], bytes, Some(cancelled), async {
            let map = lane_map(attention, row.preserve_lanes, positions);
            let mut init = owner.initialize(root, &host)?;
            let query = init.upload_bytes(f32::as_bytes(&row.query[..len]), BufferRole::Scratch)?;
            let mapping = init.upload_bytes(u32::as_bytes(&map), BufferRole::Scratch)?;
            let scores = init.allocate_empty(4 * n, BufferRole::Scratch)?;
            let probs = init.allocate_empty(4 * n, BufferRole::Scratch)?;
            let result = init.allocate_empty(4 * len, BufferRole::Scratch)?;
            let status = init.upload_zeroed(4, BufferRole::Scratch)?;
            let scratch = [&query, &mapping, &scores, &probs, &result, &status];
            owner.settle(init, scratch.into_iter()).await?;
            active(cancelled)?;
            let back = [result.readback(0, result.bytes())?, status.readback(0, 4)?];
            let accesses = [
                (query, DeviceAccess::Read),
                (self.planes[0].clone(), DeviceAccess::Read),
                (self.planes[1].clone(), DeviceAccess::Read),
                (mapping, DeviceAccess::Read),
                (scores, DeviceAccess::Write),
                (probs, DeviceAccess::Write),
                (result.clone(), DeviceAccess::Write),
                (status, DeviceAccess::Write),
            ];
            let [query, keys, values, mapping, scores, probs, output, status] =
                self.handles(&accesses)?;
            let client = owner.service.client();
            let flight = owner.arm(root, &accesses, &host)?;
            // SAFETY: one Wave32 flight owns the original full planes, checked
            // prefix map, disjoint padded intermediates and sticky status.
            unsafe {
                attention.scores(
                    client,
                    row.scale,
                    [&query, &keys, &mapping, &scores, &status],
                )?;
                Operation::MaskedSoftmax {
                    capacity: pitch,
                    valid: pitch,
                    scores: &scores,
                    probabilities: &probs,
                }
                .enqueue(client, n, &status)?;
                attention.values(client, [&probs, &values, &mapping, &output, &status])?;
            }
            physical::finish(flight, &[result], &back, len, cancelled).await
        }))?;
        Readout {
            values,
            _host: host,
        }
        .copy_to(&mut output[..len]);
        Ok(attention.rows)
    }
}
