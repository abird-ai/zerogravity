//! Append-only resident KV. Only the session publishes a prefix; a retry
//! discards the private suffix by moving the cursor, never by copying a plane.
use super::*;
use crate::{
    attention_softmax::MAX_WIDTH,
    hip::{ordered_attention::WindowAttention, ordered_f32::Operation},
    program_kernels::{checked_copy_words, copy_strided_words},
    resident_leases::ResidentLease,
    resident_program::{BufferRange, checked_sum},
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
    cancelled: &AtomicBool,
) -> Result<Box<dyn KvBank + 'a>> {
    active(cancelled)?;
    if base.source() != owner.source.source_identity()
        || base.source() != owner.service.source_identity()
        || base.root() != 0
        || base.session_epoch() != 0
        || base.frontier() != 0
    {
        return Err(Error::State("HIP KV requires a fresh bound session".into()));
    }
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
    let total = checked_sum([plane, plane])?;
    let metadata = owner.source.reserve_workspace(size_of::<Bank<'_>>())?;
    let host = Arc::new(owner.source.reserve_transfer_workspace(total)?);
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
                init.allocate_zeroed_root(plane)?,
                init.allocate_zeroed_root(plane)?,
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
        cursor: 0,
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

    fn staging(&self, transfer: usize) -> Result<Arc<WindowWorkspace>> {
        let bytes = transfer
            .checked_mul(4)
            .and_then(|n| n.checked_add(16384))
            .ok_or_else(|| Error::Limit("HIP KV transfer extent".into()))?;
        Ok(Arc::new(
            self.owner.source.reserve_transfer_workspace(bytes)?,
        ))
    }

    fn handles<const N: usize>(
        &self,
        accesses: &[(ResidentLease, DeviceAccess); N],
    ) -> Result<[Handle; N]> {
        let leases = accesses.iter().map(|(lease, _)| lease);
        if !self.owner.service.pairwise_disjoint_iter(leases)? {
            return Err(Error::State("overlapping HIP KV leases".into()));
        }
        let handles = accesses.each_ref().map(|(lease, _)| lease.handle());
        for (handle, (lease, _)) in handles.iter().zip(accesses) {
            BufferRange::new(handle)?.require_exact_len(lease.bytes())?;
        }
        Ok(handles)
    }
}

fn append_status(read: &[Bytes]) -> Result<()> {
    if read.len() != 1 || read[0][..] != [0; 4] {
        return Err(Error::State("HIP KV append status".into()));
    }
    Ok(())
}

// Internal holes preserve absolute reduction lanes without a PV operation.
// Trailing omissions, like alignment padding, contribute explicit zeroes.
fn lane_map(row: &KvQuery<'_>, visible: usize, pitch: usize) -> Vec<u32> {
    let mut map = Vec::with_capacity(pitch);
    if row.positions.is_empty() {
        map.extend(0..visible as u32);
    } else {
        for &position in row.positions {
            if row.preserve_lanes {
                map.resize(position, u32::MAX);
            }
            map.push(position as u32);
        }
    }
    map.resize(pitch, u32::MAX - 1);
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
        if self.cursor >= self.shape.capacity {
            return Err(Error::Limit("HIP KV capacity exhausted".into()));
        }
        if key.len() != width
            || value.len() != width
            || !all_finite_f32(key)
            || !all_finite_f32(value)
        {
            return Err(Error::Malformed("invalid HIP KV row".into()));
        }
        let offset = self.cursor * width;
        let words = self.shape.capacity * width;
        let owner = self.owner;
        let root = self.base.root();
        let bytes = 4 * (2 * width + 1);
        let host = self.staging(bytes + 4)?;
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
                // SAFETY: one checked finite row at cursor < capacity, distinct
                // full original leases and a shared, initialized sticky word.
                unsafe {
                    copy_strided_words::launch_unchecked(
                        owner.service.client(),
                        grid(width),
                        threads(),
                        arg(source, width),
                        arg(destination, words),
                        arg(&status, 1),
                        0,
                        offset as u32,
                        width as u32,
                        width as u32,
                        1,
                        width,
                        true,
                    );
                }
            }
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            if owner.interrupt_kv.swap(false, Ordering::AcqRel) {
                return Err(Error::State("interrupted KV append".into()));
            }
            if cancelled.load(Ordering::Acquire) {
                append_status(&flight.retire_cancelled_with_readback(&back).await?)?;
                return Err(Error::State("cancelled after window dispatch".into()));
            }
            flight
                .complete_with_readback(&self.planes, &back, append_status)
                .await
                .map(drop)
        }))?;
        self.cursor += 1;
        Ok(())
    }

    fn attend(&self, row: KvQuery<'_>, output: &mut [f32], cancelled: &AtomicBool) -> Result<()> {
        active(cancelled)?;
        let visible = self.cursor;
        let heads = self.shape.heads;
        let len = heads * self.shape.width;
        if visible == 0
            || row.query.len() != len
            || output.len() != len
            || !row.scale.is_finite()
            || row.scale <= 0.
            || !all_finite_f32(row.query)
            || row.positions.len() > visible
            || row.positions.last().is_some_and(|&p| p >= visible)
            || !row.positions.is_sorted_by(|a, b| a < b)
        {
            return Err(Error::Malformed("invalid HIP KV query or selection".into()));
        }
        let extent = if row.positions.is_empty() || row.preserve_lanes {
            visible
        } else {
            row.positions.len()
        };
        let pitch = extent.next_multiple_of(32);
        let n = heads * pitch;
        let owner = self.owner;
        let root = self.base.root();
        let bytes = checked_sum([8 * len, 4 * pitch, 8 * n, 4])?;
        let _map = owner.source.reserve_workspace(4 * pitch)?;
        let host = self.staging(8 * len + 4 * pitch + 8)?;
        let request = AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: bytes as u64,
        };
        let values = block_on(owner.with_slot(&[request], bytes, Some(cancelled), async {
            let map = lane_map(&row, visible, pitch);
            let mut init = owner.initialize(root, &host)?;
            let query = init.upload_bytes(f32::as_bytes(row.query), BufferRole::Scratch)?;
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
            let attention = WindowAttention {
                heads,
                kv_heads: self.shape.kv_heads,
                capacity: self.shape.capacity,
                visible,
                pitch,
            };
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
        .copy_to(output);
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
        let host = self.staging(total)?;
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
