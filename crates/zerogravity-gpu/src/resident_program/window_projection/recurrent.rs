//! Private device-side recurrence. A session owns three disjoint planes per
//! domain: an immutable committed prefix plus two alternating destinations.
use super::*;
use crate::{
    hip::ordered_f32::Operation,
    resident_leases::{ResidentLease, ResidentReadback, ResidentSubmission},
    resident_program::checked_sum,
    source_transcendentals::TABLES,
};
use futures_lite::future::block_on;
use zerogravity_artifacts::source_weights::WindowWorkspace;
use zerogravity_core::{
    accelerator::{
        ConvBank, ConvBankStep, GdnBank, GdnBankCoefficients, GdnBankGeometry, GdnBankStep,
        GdnRmsGate, RecurrentPrompt,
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

struct Transition {
    prior: ResidentLease,
    next: ResidentLease,
    alternate: Option<ResidentLease>,
    rows: usize,
}

impl Transition {
    fn bind(&self, accesses: &mut Vec<(ResidentLease, DeviceAccess)>) {
        accesses.push((self.prior.clone(), DeviceAccess::Read));
        accesses.push((self.next.clone(), DeviceAccess::Write));
        if let Some(plane) = &self.alternate {
            accesses.push((plane.clone(), DeviceAccess::Write));
        }
    }

    async fn finish(
        self,
        flight: ResidentSubmission<'_>,
        result: ResidentLease,
        back: &[ResidentReadback],
        len: usize,
        cancelled: &AtomicBool,
    ) -> Result<Bytes> {
        if let Some(alternate) = self.alternate {
            physical::finish(
                flight,
                &[self.next, alternate, result],
                back,
                len,
                cancelled,
            )
            .await
        } else {
            physical::finish(flight, &[self.next, result], back, len, cancelled).await
        }
    }
}

fn unpack(bytes: &Bytes, output: &mut [f32]) {
    for (value, &word) in output.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *value = f32::from_le_bytes(word);
    }
}

impl<'a, Shape> Bank<'a, Shape> {
    fn allocate(
        owner: &'a HipWindowProjector,
        initial: RootBinding,
        shape: Shape,
        bytes: usize,
        grid: usize,
        seed: Option<&[f32]>,
        cancelled: &AtomicBool,
    ) -> Result<Self> {
        let props = owner.service.client().properties();
        if bytes as u64 > props.memory.max_page_size
            || grid > props.hardware.max_cube_count.0 as usize
        {
            return Err(Error::Limit("HIP recurrent plane or grid extent".into()));
        }
        let seed = physical::checked_seed(seed, bytes / 4)?;
        let total = bytes
            .checked_mul(3)
            .ok_or_else(|| Error::Limit("HIP recurrent bank extent".into()))?;
        let metadata = owner.source.reserve_workspace(size_of::<Self>())?;
        let host = owner.plane_staging(bytes)?;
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
                    physical::initial_plane(&mut init, bytes, seed)?,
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
        prompt: Option<RecurrentPrompt>,
    ) -> Result<Transition> {
        let previous = self.plane(base, prior)?;
        let destination = self.plane(base, next)?;
        if prior == next || !self.valid[prior] || !previous.is_initialized() {
            return Err(Error::State("invalid HIP recurrent transition".into()));
        }
        let (rows, alternate) = if let Some(p) = prompt {
            if p.rows < 2 || !p.rows.is_multiple_of(2) || [prior, next].contains(&p.alternate) {
                return Err(Error::State("invalid HIP recurrent prompt".into()));
            }
            (p.rows, Some(self.plane(base, p.alternate)?))
        } else {
            (1, None)
        };
        Ok(Transition {
            prior: previous,
            next: destination,
            alternate,
            rows,
        })
    }

    fn write_slots(
        &mut self,
        slots: [Option<usize>; 2],
        io: usize,
        scratch: usize,
        output: &mut [f32],
        cancelled: &AtomicBool,
        work: impl AsyncFnOnce(&Arc<WindowWorkspace>, usize) -> Result<Bytes>,
    ) -> Result<()> {
        // The sticky word occupies one device binding but crosses the bus twice.
        let bytes = checked_sum([io, scratch, 4])?;
        let host = self.owner.staging(checked_sum([io, 8])?)?;
        for slot in slots.into_iter().flatten() {
            self.valid[slot] = false;
        }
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
        for slot in slots.into_iter().flatten() {
            self.valid[slot] = true;
        }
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
                        physical::validate_readout(read, 1, output.len())?;
                        #[cfg(all(test, feature = "hardware-abort-probe"))]
                        if owner.reject_readback.swap(false, Ordering::AcqRel) {
                            return Err(Error::State("rejected recurrent readback".into()));
                        }
                        Ok(())
                    })
                    .await
            },
        ))?;
        unpack(&read[0], output);
        Ok(())
    }
}

const MAX_HEADS: usize = 64;

impl<'a> Bank<'a, GdnBankGeometry> {
    pub(super) fn open(
        owner: &'a HipWindowProjector,
        initial: RootBinding,
        shape: GdnBankGeometry,
        seed: Option<&[f32]>,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn GdnBank + 'a>> {
        owner.require_fresh(initial, seed.is_some(), cancelled)?;
        if shape.width != 128
            || !(1..=MAX_HEADS).contains(&shape.heads)
            || shape.key_heads == 0
            || !shape.heads.is_multiple_of(shape.key_heads)
        {
            return Err(Error::Unsupported("HIP recurrent bank geometry".into()));
        }
        let props = owner.service.client().properties();
        let hw = &props.hardware;
        // This bank also supplies gated prompts: nine buffers plus launch metadata.
        if hw.max_cube_dim.0 < 128
            || hw.max_cube_dim.1 == 0
            || hw.max_cube_dim.2 == 0
            || hw.max_cube_count.1 == 0
            || hw.max_cube_count.2 == 0
            || hw.max_bindings < 10
            || size_of_val(&TABLES) as u64 > props.memory.max_page_size
        {
            return Err(Error::Limit("HIP recurrent launch limits".into()));
        }
        let bytes = shape.width * shape.width * shape.heads * 4;
        let grid = shape.heads * shape.width / 4;
        Ok(Box::new(Self::allocate(
            owner, initial, shape, bytes, grid, seed, cancelled,
        )?))
    }
}

impl Bank<'_, GdnBankGeometry> {
    fn dispatch(
        &mut self,
        row: GdnBankStep<'_>,
        gate: Option<GdnRmsGate<'_>>,
        prompt: Option<RecurrentPrompt>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        use BufferRole::Scratch;
        use DeviceAccess::{Read, Write};
        use GdnBankCoefficients::{Log1p, Prepared};
        active(cancelled)?;
        let shape = self.shape;
        let planes = self.transition(row.base, row.prior, row.next, prompt)?;
        let rows = planes.rows;
        if output.len() != row.v.len() || size_of_val(output) > u32::MAX as usize {
            return Err(Error::State("invalid HIP recurrent transition".into()));
        }
        row.validate_rows(shape, planes.prior.bytes() / 4, rows)?;
        let owner = self.owner;
        let client = owner.service.client();
        let root = row.base.root();
        let head_bytes = 4 * rows * shape.heads;
        let (coeff_io, scratch) = match row.coefficients {
            Prepared(_) => (3 * head_bytes, 0),
            Log1p(_) => {
                // Row-wise alpha/beta, shared dt/A and tables. Packed triples,
                // softplus and raw stay local.
                let inputs = checked_sum([2 * head_bytes, 8 * shape.heads, size_of_val(&TABLES)])?;
                (inputs, 5 * head_bytes)
            }
        };
        let (gate_io, extra) = if let Some(gate) = gate {
            gate.validate_rows(shape, rows)?;
            // Gamma and gate cross once. Core and normalized heads stay local.
            (
                size_of_val(gate.gamma) + size_of_val(gate.gate),
                2 * size_of_val(row.v),
            )
        } else {
            (0, 0)
        };
        let scratch = checked_sum([scratch, extra])?;
        let io = checked_sum([
            2 * size_of_val(row.q),
            2 * size_of_val(row.v),
            coeff_io,
            gate_io,
        ])?;
        self.write_slots(
            [Some(row.next), prompt.map(|p| p.alternate)],
            io,
            scratch,
            output,
            cancelled,
            async |host, len| {
                let mut init = owner.initialize(root, host)?;
                let mut accesses = Vec::with_capacity(
                    15 + 4 * usize::from(gate.is_some()) + usize::from(prompt.is_some()),
                );
                let mut bind = |lease: ResidentLease, access| {
                    let handle = lease.handle();
                    accesses.push((lease, access));
                    handle
                };
                let mut upload = |x: &[f32]| -> Result<_> {
                    Ok(bind(init.upload_bytes(f32::as_bytes(x), Scratch)?, Read))
                };
                let q = upload(row.q)?;
                let k = upload(row.k)?;
                let v = upload(row.v)?;
                let gate = if let Some(g) = gate {
                    Some((upload(g.gamma)?, upload(g.gate)?, g.eps))
                } else {
                    None
                };
                let (packed, producer) = match row.coefficients {
                    Prepared(coefficients) => {
                        let mut words = [[0.; 3]; MAX_HEADS];
                        for (dst, c) in words.iter_mut().zip(coefficients) {
                            *dst = [c.gain, c.beta, c.scale];
                        }
                        (upload(words[..shape.heads].as_flattened())?, None)
                    }
                    Log1p(region) => {
                        let buffers = [
                            upload(region.alpha)?,
                            upload(region.beta)?,
                            upload(region.dt)?,
                            upload(region.a)?,
                            bind(init.upload_bytes(f64::as_bytes(&TABLES), Scratch)?, Read),
                            bind(init.allocate_empty(head_bytes, Scratch)?, Write),
                            bind(init.allocate_empty(head_bytes, Scratch)?, Write),
                        ];
                        let packed = bind(init.allocate_empty(3 * head_bytes, Scratch)?, Write);
                        (packed, Some((region.scale, buffers)))
                    }
                };
                let result = init.allocate_empty(4 * len, Scratch)?;
                let flags = init.upload_zeroed(4, Scratch)?;
                let out = bind(result.clone(), Write);
                let status = bind(flags.clone(), Write);
                let gated = if let Some((gamma, gate, eps)) = gate {
                    let (_, buffers) = producer
                        .as_ref()
                        .ok_or_else(|| Error::State("missing GDN activation tables".into()))?;
                    let core = bind(init.allocate_empty(4 * len, Scratch)?, Write);
                    let norm = bind(init.allocate_empty(4 * len, Scratch)?, Write);
                    Some((core, norm, gamma, gate, eps, &buffers[4]))
                } else {
                    None
                };
                owner.settle(init, accesses.iter().map(|(l, _)| l)).await?;
                let back = [result.readback(0, result.bytes())?, flags.readback(0, 4)?];
                let prior = planes.prior.handle();
                let next = planes.next.handle();
                let alternate = planes.alternate.as_ref().map(ResidentLease::handle);
                planes.bind(&mut accesses);
                owner.check_bank_accesses(&accesses)?;
                let arm = || {
                    active(cancelled)?;
                    owner.arm(root, &accesses, host)
                };
                // SAFETY: disjoint original leases, checked Wave32 extents and one
                // initialized sticky word. The same flight orders the packed write
                // before the recurrence and any RMS and sigmoid consumers.
                let flight = unsafe {
                    let flight = if let Some((scale, buffers)) = &producer {
                        let [alpha, beta, dt, a, tables, softplus, raw] = buffers;
                        Operation::Coefficients {
                            heads: shape.heads,
                            log1p: true,
                            alpha,
                            beta,
                            dt,
                            a,
                            tables,
                            scale: *scale,
                            packed: &packed,
                            softplus,
                            raw,
                        }
                        .enqueue_with(
                            client,
                            rows * shape.heads,
                            &status,
                            arm,
                        )?
                    } else {
                        arm()?
                    };
                    let core = gated.as_ref().map_or(&out, |g| &g.0);
                    crate::hip::gdn::enqueue_f32_rows(
                        client,
                        shape.key_heads,
                        shape.heads,
                        shape.grouped,
                        [&prior, &q, &k, &v, &packed, &next, core, &status],
                        alternate.as_ref().map(|alternate| crate::hip::gdn::Prompt {
                            rows,
                            alternate,
                            continuation: false,
                        }),
                    )?;
                    if let Some((core, norm, gamma, gate, eps, tables)) = gated {
                        Operation::RmsStreams {
                            width: shape.width,
                            streams: 1,
                            eps,
                            input: &core,
                            gamma: &gamma,
                            output: &norm,
                        }
                        .enqueue(client, len, &status)?;
                        Operation::Sigmoid {
                            gate: &gate,
                            value: &norm,
                            tables,
                            output: &out,
                        }
                        .enqueue(client, len, &status)?;
                    }
                    flight
                };
                #[cfg(all(test, feature = "hardware-abort-probe"))]
                if owner.interrupt_recurrence.swap(false, Ordering::AcqRel) {
                    return Err(Error::State("interrupted recurrent dispatch".into()));
                }
                #[cfg(all(test, feature = "hardware-abort-probe"))]
                if owner.cancel_recurrence.swap(false, Ordering::AcqRel) {
                    cancelled.store(true, Ordering::Release);
                }
                planes.finish(flight, result, &back, len, cancelled).await
            },
        )
    }
}

impl GdnBank for Bank<'_, GdnBankGeometry> {
    fn step(
        &mut self,
        row: GdnBankStep<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        self.dispatch(row, None, None, output, cancelled)
    }

    fn try_step_gated(
        &mut self,
        row: GdnBankStep<'_>,
        gate: GdnRmsGate<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<bool> {
        // Reuse the coefficient producer's admitted transcendental tables.
        if !matches!(row.coefficients, GdnBankCoefficients::Log1p(_)) {
            return Ok(false);
        }
        self.dispatch(row, Some(gate), None, output, cancelled)?;
        Ok(true)
    }

    fn prompt_gated(
        &mut self,
        step: GdnBankStep<'_>,
        prompt: RecurrentPrompt,
        gate: GdnRmsGate<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        self.dispatch(step, Some(gate), Some(prompt), output, cancelled)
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
        seed: Option<&[f32]>,
        cancelled: &AtomicBool,
    ) -> Result<Box<dyn ConvBank + 'a>> {
        owner.require_fresh(initial, seed.is_some(), cancelled)?;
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
            seed,
            cancelled,
        )?))
    }
}

impl Bank<'_, usize> {
    fn dispatch_conv(
        &mut self,
        row: ConvBankStep<'_>,
        prompt: Option<RecurrentPrompt>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        let channels = self.shape;
        let planes = self.transition(row.base, row.prior, row.next, prompt)?;
        if channels.checked_mul(planes.rows) != Some(row.input.len())
            || row.weights.len() != 4 * channels
            || output.len() != row.input.len()
            || size_of_val(output) > u32::MAX as usize
            || !all_finite_f32(row.input)
            || !all_finite_f32(row.weights)
        {
            return Err(Error::Malformed("invalid HIP convolution row".into()));
        }
        let owner = self.owner;
        // Input, four taps and raw output. Both histories stay resident.
        let io = checked_sum([
            size_of_val(row.input),
            size_of_val(row.weights),
            size_of_val(output),
        ])?;
        self.write_slots(
            [Some(row.next), prompt.map(|p| p.alternate)],
            io,
            0,
            output,
            cancelled,
            async |host, len| {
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
                let mut accesses = Vec::with_capacity(7);
                accesses.extend([
                    (input.clone(), DeviceAccess::Read),
                    (weights.clone(), DeviceAccess::Read),
                    (result.clone(), DeviceAccess::Write),
                    (status.clone(), DeviceAccess::Write),
                ]);
                planes.bind(&mut accesses);
                owner.check_bank_accesses(&accesses)?;
                let input = &input.handle();
                let weights = &weights.handle();
                let prior = &planes.prior.handle();
                let next = &planes.next.handle();
                let output = &result.handle();
                let alternate = planes.alternate.as_ref().map(ResidentLease::handle);
                let op = match &alternate {
                    Some(alternate) => Operation::ConvRows {
                        rows: planes.rows,
                        continuation: false,
                        input,
                        weights,
                        prior,
                        alternate,
                        next,
                        output,
                    },
                    None => Operation::Conv {
                        input,
                        weights,
                        prior,
                        next,
                        output,
                    },
                };
                // SAFETY: all planes are disjoint. The immutable prefix is the
                // only history read; both prompt destinations are written in full.
                let flight = unsafe {
                    op.enqueue_with(owner.service.client(), len, &status.handle(), || {
                        active(cancelled)?;
                        owner.arm(row.base.root(), &accesses, host)
                    })?
                };
                #[cfg(all(test, feature = "hardware-abort-probe"))]
                if owner.interrupt_convolution.swap(false, Ordering::AcqRel) {
                    return Err(Error::State("interrupted convolution dispatch".into()));
                }
                planes.finish(flight, result, &back, len, cancelled).await
            },
        )
    }
}

impl ConvBank for Bank<'_, usize> {
    fn step(
        &mut self,
        row: ConvBankStep<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        self.dispatch_conv(row, None, output, cancelled)
    }

    fn prompt(
        &mut self,
        step: ConvBankStep<'_>,
        prompt: RecurrentPrompt,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        self.dispatch_conv(step, Some(prompt), output, cancelled)
    }

    fn readback(&self, base: RootBinding, slot: usize, output: &mut [f32]) -> Result<()> {
        self.read_plane(base, slot, output)
    }
}
