//! Private device-side recurrence. A session owns three disjoint planes per
//! domain: an immutable committed prefix plus two alternating destinations.
use super::*;
use crate::resident_leases::ResidentLease;
use futures_lite::future::block_on;
use zerogravity_artifacts::source_weights::WindowWorkspace;
use zerogravity_core::{
    accelerator::{GdnBank, GdnBankGeometry, GdnBankStep, validate_gdn_recurrent_row},
    session_root::RootBinding,
};

pub(super) struct Bank<'a> {
    owner: &'a HipWindowProjector,
    initial: RootBinding,
    shape: GdnBankGeometry,
    slots: [ResidentLease; 3],
    // A cancelled rewrite can leave an initialized lease without a valid row.
    valid: [bool; 3],
    _metadata: WindowWorkspace,
}

fn unpack(bytes: &Bytes, output: &mut [f32]) {
    for (value, &word) in output.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *value = f32::from_le_bytes(word);
    }
}

impl<'a> Bank<'a> {
    pub(super) fn open(
        owner: &'a HipWindowProjector,
        initial: RootBinding,
        shape: GdnBankGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn GdnBank + 'a>> {
        active(cancelled)?;
        if initial.source() != owner.source.source_identity()
            || initial.frontier() != 0
            || initial.root() != 0
        {
            return Err(Error::State(
                "resident recurrence requires a fresh session on its bound source".into(),
            ));
        }
        if shape.width != 128
            || !(1..=64).contains(&shape.heads)
            || shape.key_heads == 0
            || !shape.heads.is_multiple_of(shape.key_heads)
        {
            return Err(Error::Unsupported("HIP recurrent bank geometry".into()));
        }
        let bytes = shape.width * shape.width * shape.heads * 4;
        let props = owner.service.client().properties();
        if bytes as u64 > props.memory.max_page_size
            || shape.heads * shape.width / 4 > props.hardware.max_cube_count.0 as usize
        {
            return Err(Error::Limit("HIP recurrent plane or grid extent".into()));
        }
        let metadata = owner.source.reserve_workspace(size_of::<Self>())?;
        let host = Arc::new(owner.source.reserve_transfer_workspace(3 * bytes)?);
        let slots = block_on(owner.with_slot(
            &[AllocationRequest {
                kind: AllocationClass::RecurrentState,
                bytes: (3 * bytes) as u64,
            }],
            3 * bytes,
            Some(cancelled),
            async {
                let mut init = owner.initialize(initial.root(), &host)?;
                let slots = [
                    init.allocate_zeroed_root(bytes)?,
                    init.allocate_empty(bytes, BufferRole::RecurrentState)?,
                    init.allocate_empty(bytes, BufferRole::RecurrentState)?,
                ];
                owner.settle(init, slots.iter()).await?;
                if !owner.service.pairwise_disjoint(&slots)? || !slots[0].is_initialized() {
                    return Err(Error::State("invalid HIP recurrent bank allocation".into()));
                }
                Ok(slots)
            },
        ))?;
        Ok(Box::new(Self {
            owner,
            initial,
            shape,
            slots,
            valid: [true, false, false],
            _metadata: metadata,
        }))
    }

    fn plane(&self, root: RootBinding, slot: usize) -> Result<ResidentLease> {
        if root.source() != self.initial.source()
            || root.session() != self.initial.session()
            || root.session_epoch() != self.initial.session_epoch()
        {
            return Err(Error::State("foreign HIP recurrent session".into()));
        }
        self.slots
            .get(slot)
            .cloned()
            .ok_or_else(|| Error::State("invalid HIP recurrent slot".into()))
    }
}

impl GdnBank for Bank<'_> {
    fn step(
        &mut self,
        row: GdnBankStep<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        let shape = self.shape;
        let previous = self.plane(row.base, row.prior)?;
        let next = self.plane(row.base, row.next)?;
        if row.prior == row.next
            || !self.valid[row.prior]
            || !previous.is_initialized()
            || row.q.len() != shape.key_heads * shape.width
            || row.v.len() != shape.heads * shape.width
            || output.len() != row.v.len()
        {
            return Err(Error::State("invalid HIP recurrent transition".into()));
        }
        validate_gdn_recurrent_row(
            shape.width,
            row.q,
            row.k,
            row.v,
            row.coefficients,
            previous.bytes() / 4,
        )?;
        let owner = self.owner;
        let bytes = 4 * (2 * row.q.len() + 2 * row.v.len() + 3 * shape.heads + 1);
        let host = Arc::new(owner.source.reserve_transfer_workspace(4 * bytes)?);
        self.valid[row.next] = false;
        let read = block_on(owner.with_slot(
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: bytes as u64,
            }],
            bytes,
            Some(cancelled),
            async {
                let mut init = owner.initialize(row.base.root(), &host)?;
                let coeff = row
                    .coefficients
                    .iter()
                    .flat_map(|c| [c.gain, c.beta, c.scale])
                    .collect::<Vec<_>>();
                let mut upload =
                    |x: &[f32]| init.upload_bytes(f32::as_bytes(x), BufferRole::Scratch);
                let q = upload(row.q)?;
                let k = upload(row.k)?;
                let v = upload(row.v)?;
                let coeff = upload(&coeff)?;
                let result = init.allocate_empty(size_of_val(output), BufferRole::Scratch)?;
                let status = init.upload_zeroed(4, BufferRole::Scratch)?;
                owner
                    .settle(init, [&q, &k, &v, &coeff, &result, &status].into_iter())
                    .await?;
                active(cancelled)?;
                let back = [result.readback(0, result.bytes())?, status.readback(0, 4)?];
                let accesses = [
                    (previous, DeviceAccess::Read),
                    (q, DeviceAccess::Read),
                    (k, DeviceAccess::Read),
                    (v, DeviceAccess::Read),
                    (coeff, DeviceAccess::Read),
                    (next.clone(), DeviceAccess::Write),
                    (result.clone(), DeviceAccess::Write),
                    (status, DeviceAccess::Write),
                ];
                let handles = accesses.each_ref().map(|(lease, _)| lease.handle());
                let flight = owner.arm(row.base.root(), &accesses, &host)?;
                // SAFETY: checked Wave32, exact extents, disjoint original leases,
                // finite inputs, initialized sticky status, private destination.
                unsafe {
                    crate::hip::gdn::enqueue_f32_heads(
                        owner.service.client(),
                        shape.key_heads,
                        shape.heads,
                        shape.grouped,
                        handles.each_ref(),
                    )?;
                }
                #[cfg(all(test, feature = "hardware-abort-probe"))]
                if owner.interrupt_recurrence.swap(false, Ordering::AcqRel) {
                    return Err(Error::State("interrupted recurrent dispatch".into()));
                }
                #[cfg(all(test, feature = "hardware-abort-probe"))]
                if owner.cancel_recurrence.swap(false, Ordering::AcqRel) {
                    cancelled.store(true, Ordering::Release);
                }
                physical::finish(flight, &[next, result], &back, output.len(), cancelled).await
            },
        ))?;
        unpack(&read, output);
        self.valid[row.next] = true;
        Ok(())
    }

    fn readback(&self, base: RootBinding, slot: usize, output: &mut [f32]) -> Result<()> {
        let state = self.plane(base, slot)?;
        if size_of_val(output) != state.bytes() || !self.valid[slot] || !state.is_initialized() {
            return Err(Error::State("invalid HIP recurrent readback".into()));
        }
        let owner = self.owner;
        let host = Arc::new(owner.source.reserve_transfer_workspace(3 * state.bytes())?);
        let read = block_on(owner.with_slot(
            &[AllocationRequest {
                kind: AllocationClass::RecurrentState,
                bytes: state.bytes() as u64,
            }],
            0,
            None,
            async {
                let back = state.readback(0, state.bytes())?;
                let flight = owner.arm(base.root(), &[(state, DeviceAccess::Read)], &host)?;
                flight
                    .complete_read_only_readback(&[back], |read| {
                        physical::validate_readout(read, 1, output.len())
                    })
                    .await
            },
        ))?;
        unpack(&read[0], output);
        Ok(())
    }
}
