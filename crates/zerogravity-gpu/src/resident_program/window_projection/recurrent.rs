//! Private device-side recurrence. A session owns three disjoint planes per
//! domain: an immutable committed prefix plus two alternating destinations.
use super::*;
use crate::{hip::ordered_f32::Operation, resident_leases::ResidentLease};
use futures_lite::future::block_on;
use zerogravity_artifacts::source_weights::WindowWorkspace;
use zerogravity_core::{
    accelerator::{
        ConvBank, ConvBankStep, GdnBank, GdnBankGeometry, GdnBankStep, validate_gdn_recurrent_row,
    },
    numerics::all_finite_f32,
    session_root::RootBinding,
};

pub(super) struct Bank<'a, Shape> {
    owner: &'a HipWindowProjector,
    initial: RootBinding,
    shape: Shape,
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

impl<'a, Shape> Bank<'a, Shape> {
    fn check_initial(
        owner: &HipWindowProjector,
        initial: RootBinding,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        if initial.source() != owner.source.source_identity()
            || initial.frontier() != 0
            || initial.root() != 0
        {
            return Err(Error::State(
                "resident recurrence requires a fresh session on its bound source".into(),
            ));
        }
        Ok(())
    }

    fn allocate(
        owner: &'a HipWindowProjector,
        initial: RootBinding,
        shape: Shape,
        bytes: usize,
        grid: usize,
        cancelled: &AtomicBool,
    ) -> Result<Self> {
        let props = owner.service.client().properties();
        if bytes as u64 > props.memory.max_page_size
            || grid > props.hardware.max_cube_count.0 as usize
        {
            return Err(Error::Limit("HIP recurrent plane or grid extent".into()));
        }
        let total = bytes
            .checked_mul(3)
            .ok_or_else(|| Error::Limit("HIP recurrent bank extent".into()))?;
        let metadata = owner.source.reserve_workspace(size_of::<Self>())?;
        let host = Arc::new(owner.source.reserve_transfer_workspace(total)?);
        let slots = block_on(owner.with_slot(
            &[AllocationRequest {
                kind: AllocationClass::RecurrentState,
                bytes: total as u64,
            }],
            total,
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
        Ok(Self {
            owner,
            initial,
            shape,
            slots,
            valid: [true, false, false],
            _metadata: metadata,
        })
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

    fn transition(
        &self,
        base: RootBinding,
        prior: usize,
        next: usize,
    ) -> Result<(ResidentLease, ResidentLease)> {
        let previous = self.plane(base, prior)?;
        let destination = self.plane(base, next)?;
        if prior == next || !self.valid[prior] || !previous.is_initialized() {
            return Err(Error::State("invalid HIP recurrent transition".into()));
        }
        Ok((previous, destination))
    }

    fn write_slot(
        &mut self,
        slot: usize,
        bytes: usize,
        output: &mut [f32],
        cancelled: &AtomicBool,
        work: impl AsyncFnOnce(&Arc<WindowWorkspace>, usize) -> Result<Bytes>,
    ) -> Result<()> {
        let staging = bytes
            .checked_mul(4)
            .ok_or_else(|| Error::Limit("HIP recurrent transfer extent".into()))?;
        let host = Arc::new(self.owner.source.reserve_transfer_workspace(staging)?);
        self.valid[slot] = false;
        let read = block_on(self.owner.with_slot(
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: bytes as u64,
            }],
            bytes,
            Some(cancelled),
            work(&host, output.len()),
        ))?;
        unpack(&read, output);
        self.valid[slot] = true;
        Ok(())
    }

    fn read_plane(&self, base: RootBinding, slot: usize, output: &mut [f32]) -> Result<()> {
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

impl<'a> Bank<'a, GdnBankGeometry> {
    pub(super) fn open(
        owner: &'a HipWindowProjector,
        initial: RootBinding,
        shape: GdnBankGeometry,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn GdnBank + 'a>> {
        Self::check_initial(owner, initial, cancelled)?;
        if shape.width != 128
            || !(1..=64).contains(&shape.heads)
            || shape.key_heads == 0
            || !shape.heads.is_multiple_of(shape.key_heads)
        {
            return Err(Error::Unsupported("HIP recurrent bank geometry".into()));
        }
        let bytes = shape.width * shape.width * shape.heads * 4;
        let grid = shape.heads * shape.width / 4;
        Ok(Box::new(Self::allocate(
            owner, initial, shape, bytes, grid, cancelled,
        )?))
    }
}

impl GdnBank for Bank<'_, GdnBankGeometry> {
    fn step(
        &mut self,
        row: GdnBankStep<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        let shape = self.shape;
        let (previous, next) = self.transition(row.base, row.prior, row.next)?;
        if row.q.len() != shape.key_heads * shape.width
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
        self.write_slot(row.next, bytes, output, cancelled, async |host, len| {
            let mut init = owner.initialize(row.base.root(), host)?;
            let coeff = row
                .coefficients
                .iter()
                .flat_map(|c| [c.gain, c.beta, c.scale])
                .collect::<Vec<_>>();
            let mut upload = |x: &[f32]| init.upload_bytes(f32::as_bytes(x), BufferRole::Scratch);
            let q = upload(row.q)?;
            let k = upload(row.k)?;
            let v = upload(row.v)?;
            let coeff = upload(&coeff)?;
            let result = init.allocate_empty(4 * len, BufferRole::Scratch)?;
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
            let flight = owner.arm(row.base.root(), &accesses, host)?;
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
            physical::finish(flight, &[next, result], &back, len, cancelled).await
        })
    }

    fn readback(&self, base: RootBinding, slot: usize, output: &mut [f32]) -> Result<()> {
        self.read_plane(base, slot, output)
    }
}

impl<'a> Bank<'a, usize> {
    pub(super) fn open_conv(
        owner: &'a HipWindowProjector,
        initial: RootBinding,
        channels: usize,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn ConvBank + 'a>> {
        Self::check_initial(owner, initial, cancelled)?;
        // Four FP32 taps per channel are the largest ordered kernel binding.
        if !(1..=u32::MAX as usize / 16).contains(&channels)
            || (16 * channels) as u64 > owner.service.client().properties().memory.max_page_size
        {
            return Err(Error::Limit("HIP convolution channel extent".into()));
        }
        Ok(Box::new(Self::allocate(
            owner,
            initial,
            channels,
            3 * channels * 4,
            channels.div_ceil(128),
            cancelled,
        )?))
    }
}

impl ConvBank for Bank<'_, usize> {
    fn step(
        &mut self,
        row: ConvBankStep<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        let channels = self.shape;
        let (previous, next) = self.transition(row.base, row.prior, row.next)?;
        if row.input.len() != channels
            || row.weights.len() != 4 * channels
            || output.len() != channels
            || !all_finite_f32(row.input)
            || !all_finite_f32(row.weights)
        {
            return Err(Error::Malformed("invalid HIP convolution row".into()));
        }
        let owner = self.owner;
        // Input, four taps, raw output and sticky status. Both histories stay resident.
        let bytes = 4 * (6 * channels + 1);
        self.write_slot(row.next, bytes, output, cancelled, async |host, len| {
            let mut init = owner.initialize(row.base.root(), host)?;
            let input = init.upload_bytes(f32::as_bytes(row.input), BufferRole::Scratch)?;
            let weights = init.upload_bytes(f32::as_bytes(row.weights), BufferRole::Scratch)?;
            let result = init.allocate_empty(4 * len, BufferRole::Scratch)?;
            let status = init.upload_zeroed(4, BufferRole::Scratch)?;
            owner
                .settle(init, [&input, &weights, &result, &status].into_iter())
                .await?;
            active(cancelled)?;
            let back = [result.readback(0, result.bytes())?, status.readback(0, 4)?];
            let accesses = [
                (input, DeviceAccess::Read),
                (weights, DeviceAccess::Read),
                (previous, DeviceAccess::Read),
                (next.clone(), DeviceAccess::Write),
                (result.clone(), DeviceAccess::Write),
                (status, DeviceAccess::Write),
            ];
            let [input, weights, prior, destination, output, status] =
                accesses.each_ref().map(|(lease, _)| lease.handle());
            let flight = owner.arm(row.base.root(), &accesses, host)?;
            // SAFETY: the original Wave32 flight owns all bindings, including
            // disjoint history planes, the full result and initialized status.
            unsafe {
                Operation::Conv {
                    input: &input,
                    weights: &weights,
                    prior: &prior,
                    next: &destination,
                    output: &output,
                }
                .enqueue(owner.service.client(), len, &status)?;
            }
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            if owner.interrupt_convolution.swap(false, Ordering::AcqRel) {
                return Err(Error::State("interrupted convolution dispatch".into()));
            }
            physical::finish(flight, &[next, result], &back, len, cancelled).await
        })
    }

    fn readback(&self, base: RootBinding, slot: usize, output: &mut [f32]) -> Result<()> {
        self.read_plane(base, slot, output)
    }
}
