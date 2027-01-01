//! Append-only pooled keys. The published partial sum stays untouched while
//! two private slots alternate, even across multiple groups in one attempt.
use super::*;
use crate::{
    hip::ordered_f32::{MAX_HEAD_WIDTH, MAX_POOL_GROUPS, MAX_POOL_ROWS, Operation, pool_selection},
    resident_leases::ResidentLease,
    resident_program::{checked_sum, physical_layout::subview},
    rope_angles::MAX_HALF,
    source_trig::TRIG_TABLES,
};
use cubecl::server::Handle;
use futures_lite::future::block_on;
use zerogravity_artifacts::source_weights::WindowWorkspace;
use zerogravity_core::{
    accelerator::{PoolBank, PoolGeometry, PoolRow},
    numerics::all_finite_f32,
    session_root::{RootBinding, SessionAuthority},
};

impl HipWindowProjector {
    /// Bound both absolute KV lanes and the full final pooled group.
    pub fn pooled_attention_limit(ratio: u64) -> u64 {
        ratio
            .saturating_mul(MAX_POOL_GROUPS as u64)
            .min(crate::attention_softmax::MAX_WIDTH as u64)
    }
}

struct Bank<'a> {
    owner: &'a HipWindowProjector,
    base: RootBinding,
    shape: PoolGeometry,
    keys: ResidentLease,
    sums: [ResidentLease; 3],
    saved: usize,
    working: usize,
    cursor: usize,
    _metadata: WindowWorkspace,
}

pub(super) fn open<'a>(
    owner: &'a HipWindowProjector,
    base: RootBinding,
    shape: PoolGeometry,
    seed: Option<(&[f32], &[f32])>,
    cancelled: &AtomicBool,
) -> Result<Box<dyn PoolBank + 'a>> {
    owner.require_fresh(base, seed.is_some(), cancelled)?;
    let width = shape.width;
    if shape.capacity == 0
        || shape.capacity - 1 > i32::MAX as usize
        || !(1..=MAX_HEAD_WIDTH).contains(&width)
        || !width.is_multiple_of(32)
        || shape.heads == 0
        || !(1..=u32::MAX as usize).contains(&shape.ratio)
        || shape.capacity / shape.ratio > MAX_POOL_GROUPS
        || !shape.rotate.is_multiple_of(2)
        || !(1..=MAX_HALF).contains(&(shape.rotate / 2))
        || shape.rotate > width
        || !shape.theta_scale.is_finite()
        || shape.theta_scale <= 0.
        || shape.theta_scale > 1.
        || !shape.eps.is_finite()
        || shape.eps <= 0.
        || !shape.scale.is_finite()
        || shape.scale <= 0.
    {
        return Err(Error::Unsupported("HIP pool geometry".into()));
    }
    let query = shape
        .heads
        .checked_mul(width)
        .filter(|&n| n <= u32::MAX as usize / 16)
        .ok_or_else(|| Error::Limit("HIP pool query extent".into()))?;
    let row = 4 * width;
    let plane = row * (shape.capacity / shape.ratio).max(1);
    let props = owner.service.client().properties();
    let hw = &props.hardware;
    let grid = width.div_ceil(32).max(shape.heads).max(query.div_ceil(128));
    if plane.max(4 * query).max(size_of_val(&TRIG_TABLES)) as u64 > props.memory.max_page_size
        || grid > hw.max_cube_count.0 as usize
        || shape.heads > u32::MAX as usize / 128
        || hw.max_cube_count.1 == 0
        || hw.max_cube_count.2 == 0
        || hw.max_cube_dim.0 < 128
        || hw.max_cube_dim.1 == 0
        || hw.max_cube_dim.2 == 0
        || hw.max_bindings < 6
        // Admit the largest launch before allocating or appending any keys.
        || hw.max_shared_memory_size < pool_selection(shape.capacity / shape.ratio, false).1
    {
        return Err(Error::Limit("HIP pool page or launch extent".into()));
    }
    if base.frontier() > shape.capacity as u64 {
        return Err(Error::Limit("HIP pool frontier exceeds capacity".into()));
    }
    let cursor = base.frontier() as usize;
    let (keys, partial) = seed.unzip();
    let keys = physical::checked_seed(keys, cursor / shape.ratio * width)?;
    let partial = physical::checked_seed(partial, width)?;
    let requests = [
        AllocationRequest {
            kind: AllocationClass::KvCache,
            bytes: plane as u64,
        },
        AllocationRequest {
            kind: AllocationClass::RecurrentState,
            bytes: (3 * row) as u64,
        },
    ];
    let total = checked_sum([plane, 3 * row])?;
    let metadata = owner.source.reserve_workspace(size_of::<Bank<'_>>())?;
    let host = owner.plane_staging(checked_sum([plane, row])?)?;
    let (keys, sums) = block_on(owner.with_slot(&requests, total, Some(cancelled), async {
        let mut init = owner.initialize(base.root(), &host)?;
        let keys = physical::initial_plane(&mut init, plane, keys)?;
        let sums = [
            physical::initial_plane(&mut init, row, partial)?,
            init.allocate_empty(row, BufferRole::RecurrentState)?,
            init.allocate_empty(row, BufferRole::RecurrentState)?,
        ];
        let leases = std::iter::once(&keys).chain(&sums);
        owner.settle(init, leases.clone()).await?;
        if !owner.service.pairwise_disjoint_iter(leases)?
            || !keys.is_initialized()
            || !sums[0].is_initialized()
        {
            return Err(Error::State("invalid HIP pool allocation".into()));
        }
        Ok((keys, sums))
    }))?;
    Ok(Box::new(Bank {
        owner,
        base,
        shape,
        keys,
        sums,
        saved: 0,
        working: 0,
        cursor,
        _metadata: metadata,
    }))
}

struct Transform {
    gamma: Handle,
    normalized: Handle,
    rotated: Handle,
}

impl Bank<'_> {
    // Publication may already have happened even though begin has not yet
    // observed it. No intermediate draft sum represents a published prefix.
    fn committed_slot(&self, base: RootBinding) -> Result<usize> {
        self.owner.service.ensure_usable()?;
        if base == self.base {
            return Ok(self.saved);
        }
        if base.source() != self.base.source()
            || base.session() != self.base.session()
            || base.session_epoch() != self.base.session_epoch()
            || base.root() <= self.base.root()
            || base.frontier() <= self.base.frontier()
            || base.frontier() != self.cursor as u64
        {
            return Err(Error::State("foreign or incomplete HIP pool prefix".into()));
        }
        Ok(self.working)
    }

    // None declines a multi-row turn before any work. Once initialization
    // starts, every failure belongs to this flight; never replay a suffix.
    fn submit(&mut self, row: PoolRow<'_>, cancelled: &AtomicBool) -> Result<Option<bool>> {
        active(cancelled)?;
        let g = self.shape;
        let rows = row.key.len() / g.width;
        if rows > g.capacity - self.cursor {
            return Err(Error::Limit("HIP pool capacity exhausted".into()));
        }
        let visible = self.cursor + rows;
        let complete = visible / g.ratio;
        let closed = complete - self.cursor / g.ratio;
        let k = row.selected.len();
        if rows == 0
            || !row.key.len().is_multiple_of(g.width)
            || row.key_gamma.len() != g.width
            || (rows == 1 && row.query_gamma.len() != g.width)
            || (k == 0) != row.query.is_empty()
            || (k != 0 && (rows != 1 || row.query.len() != g.heads * g.width || k >= complete))
            || !all_finite_f32(row.key)
            || !all_finite_f32(row.key_gamma)
            || !all_finite_f32(row.query)
            || !all_finite_f32(row.query_gamma)
        {
            return Err(Error::Malformed("invalid HIP pool rows".into()));
        }
        let owner = self.owner;
        let limits = owner.service.client().properties();
        let grid = limits.hardware.max_cube_count;
        let page = limits.memory.max_page_size;
        let key = size_of_val(row.key);
        // The raw upload bounds every multi-row plane, including interleaved trig.
        if rows > 1
            && (rows > MAX_POOL_ROWS
                || key as u64 > page
                || closed > grid.0 as usize
                || (self.cursor % g.ratio + rows).div_ceil(g.ratio) > grid.1 as usize)
        {
            return Ok(None);
        }
        let mut next = (self.working + 1) % 3;
        if next == self.saved {
            next = (next + 1) % 3;
        }
        let width_bytes = 4 * g.width;
        let query = size_of_val(row.query);
        let key_gamma = if closed != 0 { width_bytes } else { 0 };
        let query_gamma = if k != 0 { width_bytes } else { 0 };
        let result = if k != 0 { 4 * (k + 1) } else { 0 };
        let (tables, trig) = if closed != 0 || k != 0 {
            (
                size_of_val(&TRIG_TABLES),
                (4 + 8 * closed.max(1)) * (g.rotate / 2),
            )
        } else {
            (0, 0)
        };
        // One shared angle row. Means and normalized keys stay in scratch;
        // rotation writes the private suffix of the resident plane directly.
        let upload = checked_sum([key, key_gamma, query, query_gamma, tables, 4])?;
        let bytes = checked_sum([
            upload,
            closed.max(1) * width_bytes,
            closed * width_bytes,
            2 * query,
            trig,
            result,
        ])?;
        if rows > 1 && bytes > HipWindowProjector::TURN_BYTES {
            return Ok(None);
        }
        let host = match owner.staging(checked_sum([upload, result, 4])?) {
            Err(Error::Resource(_) | Error::Limit(_)) if rows > 1 => return Ok(None),
            result => result?,
        };
        // Spread long dot sweeps over the grid. Keep the fused selector for
        // small prefixes and whenever a score plane cannot be admitted.
        let mut split = k != 0
            && complete >= 128
            && complete.div_ceil(4) <= grid.0 as usize
            && (4 * complete) as u64 <= page
            && bytes + 4 * complete <= HipWindowProjector::TURN_BYTES;
        let read = loop {
            let fresh = bytes + if split { 4 * complete } else { 0 };
            let request = AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: fresh as u64,
            };
            let mut started = false;
            let result = block_on(owner.with_slot(&[request], fresh, Some(cancelled), async {
                started = true;
                self.dispatch(&row, next, split, &host, cancelled).await
            }));
            match result {
                Err(Error::Resource(_)) if !started && split => split = false,
                Err(Error::Resource(_)) if !started && rows > 1 => return Ok(None),
                result => break result?,
            }
        };
        let mut tied = false;
        if k != 0 {
            let words = read.as_chunks::<4>().0;
            for (id, &word) in row.selected.iter_mut().zip(&words[..k]) {
                *id = f32::from_le_bytes(word) as usize;
            }
            tied = f32::from_le_bytes(words[k]) == 1.;
        }
        self.working = next;
        self.cursor = visible;
        Ok(Some(tied))
    }

    async fn dispatch(
        &self,
        row: &PoolRow<'_>,
        next: usize,
        split: bool,
        host: &Arc<WindowWorkspace>,
        cancelled: &AtomicBool,
    ) -> Result<Bytes> {
        use BufferRole::Scratch;
        use DeviceAccess::{Read, Write};
        let owner = self.owner;
        let client = owner.service.client();
        let root = self.base.root();
        let g = self.shape;
        let width = g.width;
        let pairs = g.rotate / 2;
        let phase = self.cursor % g.ratio;
        let rows = row.key.len() / width;
        let closed = (phase + rows) / g.ratio;
        let closes = closed != 0;
        let complete = (self.cursor + rows) / g.ratio;
        let k = row.selected.len();
        let mut init = owner.initialize(root, host)?;
        let mut accesses = Vec::with_capacity(17);
        let mut bind = |lease: ResidentLease, access| {
            let handle = lease.handle();
            accesses.push((lease, access));
            handle
        };
        let key = bind(init.upload_bytes(f32::as_bytes(row.key), Scratch)?, Read);
        let pooled = bind(
            init.allocate_empty(4 * width * closed.max(1), Scratch)?,
            Write,
        );
        let flags = init.upload_zeroed(4, Scratch)?;
        let status = bind(flags.clone(), Write);
        let mut outputs = Vec::with_capacity(3);
        outputs.push(self.sums[next].clone());
        let mut back = Vec::with_capacity(2);
        let rotation = if closes || k != 0 {
            let angles = bind(init.allocate_empty(4 * pairs, Scratch)?, Write);
            let trig = bind(
                init.allocate_empty(8 * pairs * closed.max(1), Scratch)?,
                Write,
            );
            let tables = bind(
                init.upload_bytes(f64::as_bytes(&TRIG_TABLES), Scratch)?,
                Read,
            );
            let mut transform = |gamma: &[f32], n: usize, target| -> Result<Transform> {
                Ok(Transform {
                    gamma: bind(init.upload_bytes(f32::as_bytes(gamma), Scratch)?, Read),
                    normalized: bind(init.allocate_empty(4 * n, Scratch)?, Write),
                    rotated: match target {
                        Some(view) => view,
                        None => bind(init.allocate_empty(4 * n, Scratch)?, Write),
                    },
                })
            };
            let key_op = if closes {
                let offset = (complete - closed) * width * 4;
                let words = closed * width;
                let target = subview(&self.keys.handle(), offset, 4 * words)?;
                Some(transform(row.key_gamma, words, Some(target))?)
            } else {
                None
            };
            let selection = if k == 0 {
                None
            } else {
                let op = transform(row.query_gamma, row.query.len(), None)?;
                let input = bind(init.upload_bytes(f32::as_bytes(row.query), Scratch)?, Read);
                let scores = if split {
                    Some(bind(init.allocate_empty(4 * complete, Scratch)?, Write))
                } else {
                    None
                };
                let result = init.allocate_empty(4 * (k + 1), Scratch)?;
                back.push(result.readback(0, result.bytes())?);
                outputs.push(result.clone());
                Some((input, op, scores, bind(result, Write)))
            };
            Some((angles, tables, trig, key_op, selection))
        } else {
            None
        };
        back.push(flags.readback(0, 4)?);
        owner.settle(init, accesses.iter().map(|(l, _)| l)).await?;
        active(cancelled)?;
        let prior = &self.sums[self.working];
        let destination = &self.sums[next];
        accesses.push((prior.clone(), Read));
        accesses.push((destination.clone(), Write));
        if closes {
            outputs.push(self.keys.clone());
            accesses.push((self.keys.clone(), Write));
        } else if k != 0 {
            accesses.push((self.keys.clone(), Read));
        }
        owner.check_bank_accesses(&accesses)?;
        if let Some((_, tables, ..)) = &rotation
            && !tables.offset_start.unwrap_or(0).is_multiple_of(8)
        {
            return Err(Error::State("unaligned HIP pool tables".into()));
        }
        // SAFETY: original disjoint leases, initialized prior and sticky status.
        // The full key lease protects the bounded suffix view. One queue
        // orders angle reuse, the resident suffix write and any score reads.
        let flight = unsafe {
            let flight = Operation::PoolSum {
                rows,
                phase,
                ratio: g.ratio,
                key: &key,
                prior: &prior.handle(),
                next: &destination.handle(),
                pooled: &pooled,
            }
            .enqueue_with(client, width, &status, || owner.arm(root, &accesses, host))?;
            if let Some((angles, tables, trig, key_op, selection)) = rotation {
                let prepare = |input: &Handle, op: &Transform, n, count, first| -> Result<()> {
                    Operation::RmsStreams {
                        width,
                        streams: 1,
                        eps: g.eps,
                        input,
                        gamma: &op.gamma,
                        output: &op.normalized,
                    }
                    .enqueue(client, n, &status)?;
                    // Group origins are strided, not consecutive positions.
                    for group in 0..count {
                        let position = first + group * g.ratio;
                        let target = subview(&trig, group * pairs * 8, pairs * 8)?;
                        rotary::angles(
                            client,
                            position..position + 1,
                            g.theta_scale,
                            pairs,
                            &angles,
                            &tables,
                            &target,
                        )?;
                    }
                    Operation::Rotary {
                        rows: count,
                        width,
                        pairs,
                        input: &op.normalized,
                        trig: &trig,
                        output: &op.rotated,
                    }
                    .enqueue(client, n, &status)?;
                    Ok(())
                };
                if let Some(op) = key_op {
                    prepare(&pooled, &op, closed * width, closed, self.cursor - phase)?;
                }
                if let Some((input, op, scores, output)) = selection {
                    prepare(&input, &op, row.query.len(), 1, self.cursor)?;
                    Operation::PoolScores {
                        width,
                        heads: g.heads,
                        capacity: g.capacity / g.ratio,
                        complete,
                        select: (!split).then_some(k),
                        scale: g.scale,
                        query: &op.rotated,
                        keys: &self.keys.handle(),
                        output: scores.as_ref().unwrap_or(&output),
                    }
                    .enqueue(
                        client,
                        if split { complete } else { k + 1 },
                        &status,
                    )?;
                    if let Some(scores) = scores {
                        Operation::PoolRank {
                            complete,
                            k,
                            scores: &scores,
                            output: &output,
                        }
                        .enqueue(client, k + 1, &status)?;
                    }
                }
            }
            flight
        };
        #[cfg(all(test, feature = "hardware-abort-probe"))]
        if closes && self.owner.interrupt_pool.swap(false, Ordering::AcqRel) {
            return Err(Error::State("interrupted pooled append".into()));
        }
        #[cfg(all(test, feature = "hardware-abort-probe"))]
        if closes && self.owner.cancel_pool.swap(false, Ordering::AcqRel) {
            cancelled.store(true, Ordering::Release);
        }
        physical::finish_checked(flight, &outputs, &back, cancelled, |read| {
            validate_append(read, k, complete)
        })
        .await
    }
}

fn validate_append(read: &[Bytes], k: usize, complete: usize) -> Result<()> {
    if k == 0 {
        return physical::append_status(read);
    }
    physical::validate_readout(read, 2, k + 1)?;
    let words = read[0].as_chunks::<4>().0;
    let mut lower = 0;
    for &word in &words[..k] {
        let value = f32::from_le_bytes(word);
        let id = value as usize;
        if id < lower || id >= complete || id as f32 != value {
            return Err(Error::State("invalid HIP pool selection".into()));
        }
        lower = id + 1;
    }
    let tied = f32::from_le_bytes(words[k]);
    if tied != 0. && tied != 1. {
        return Err(Error::State("invalid HIP pool cutoff flag".into()));
    }
    Ok(())
}

impl PoolBank for Bank<'_> {
    fn begin(&mut self, authority: &SessionAuthority) -> Result<()> {
        let base = authority.binding();
        let slot = self.committed_slot(base)?;
        self.base = base;
        self.saved = slot;
        self.working = slot;
        self.cursor = base.frontier() as usize;
        Ok(())
    }

    fn frontier(&self) -> usize {
        self.cursor
    }

    fn try_append_keys(
        &mut self,
        keys: &[f32],
        key_gamma: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<bool> {
        active(cancelled)?;
        self.owner.service.ensure_usable()?;
        if keys.len() == self.shape.width {
            return Ok(false);
        }
        let row = PoolRow {
            key: keys,
            key_gamma,
            query: &[],
            query_gamma: &[],
            selected: &mut [],
        };
        Ok(self.submit(row, cancelled)?.is_some())
    }

    fn append(&mut self, row: PoolRow<'_>, cancelled: &AtomicBool) -> Result<bool> {
        if row.key.len() != self.shape.width {
            return Err(Error::Malformed("invalid HIP pool row".into()));
        }
        self.submit(row, cancelled)?
            .ok_or_else(|| Error::State("declined single HIP pool row".into()))
    }

    fn readback(&self, base: RootBinding, keys: &mut [f32], partial: &mut [f32]) -> Result<()> {
        let sum = &self.sums[self.committed_slot(base)?];
        let width = self.shape.width;
        let len = base.frontier() as usize / self.shape.ratio * width;
        if keys.len() != len || partial.len() != width {
            return Err(Error::State("invalid HIP pool readback extent".into()));
        }
        let total = checked_sum([size_of_val(keys), size_of_val(partial)])?;
        let owner = self.owner;
        let host = owner.staging(total)?;
        let request = AllocationRequest {
            kind: AllocationClass::KvCache,
            bytes: total as u64,
        };
        let read = block_on(owner.with_slot(&[request], 0, None, async {
            let accesses = [
                (sum.clone(), DeviceAccess::Read),
                (self.keys.clone(), DeviceAccess::Read),
            ];
            let mut back = Vec::with_capacity(2);
            back.push(sum.readback(0, sum.bytes())?);
            if len != 0 {
                back.push(self.keys.readback(0, 4 * len)?);
            }
            let flight = owner.arm(base.root(), &accesses[..back.len()], &host)?;
            flight
                .complete_read_only_readback(&back, |read| {
                    for (plane, n) in read.iter().zip([width, len]) {
                        physical::validate_readout(std::slice::from_ref(plane), 1, n)?;
                    }
                    Ok(())
                })
                .await
        }))?;
        for (values, output) in read.into_iter().zip([partial, keys]) {
            Readout {
                values,
                _host: host.clone(),
            }
            .copy_to(output);
        }
        Ok(())
    }
}
