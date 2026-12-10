//! Original sealed-plan node order, lowered inside one original resident flight.
use super::{
    cold::{Cold, view},
    math::{arg, dim, grid, subview},
    *,
};
use crate::resident_leases::{ResidentLease, ResidentSubmission as Flight};
use crate::resident_program::{
    DeviceBuffer, ResidentOutput, ResidentSubmission, StateBinding,
    bf16_projection::{Bf16ProjectionBindings, Bf16ProjectionStorage, PreparedBf16Projection},
};
use cubecl::{bytes::Bytes, server::Handle};
use zerogravity_core::{
    accelerator::program::{
        InvocationPhase, PlanNode, SourceOperator, SourceOperatorKind, TextInvocation, ValueId,
    },
    device_events::{BufferRole, DeviceAccess},
};

impl Cold {
    pub(in crate::resident_program) fn launch_greedy(
        &self,
        flight: &Flight<'_>,
        logits: &Handle,
        packets: &[ResidentLease],
    ) -> Result<crate::resident_batch_greedy::GreedySubmission> {
        let workspace = self.greedy.as_ref().ok_or_else(|| {
            Error::Unsupported("HIP source has no prepared greedy workspace".into())
        })?;
        flight.require_accesses(workspace.iter().map(|lease| (lease, DeviceAccess::Write)))?;
        flight.require_accesses(packets.iter().map(|lease| (lease, DeviceAccess::Write)))?;
        let handles = workspace.each_ref().map(ResidentLease::handle);
        let packets = packets
            .iter()
            .map(ResidentLease::handle)
            .collect::<Vec<_>>();
        crate::resident_batch_greedy::launch_widened_bf16(
            self.service.client(),
            logits,
            self.layout.vocabulary,
            packets.len(),
            &handles,
            &packets,
            &self.status_view()?,
        )
    }

    pub(super) async fn enqueue_projection(
        &self,
        flight: &mut Flight<'_>,
        operand: &PreparedBf16Projection,
        bindings: Bf16ProjectionBindings<'_>,
        rows: usize,
        decode: bool,
        pack_input: bool,
    ) -> Result<usize> {
        if let Some(workspace) = &self.rocblas_workspace {
            PreparedBf16Projection::enqueue_native_rows(
                std::iter::once(operand),
                flight,
                bindings,
                rows,
                operand.matrix().rows(),
                &self.native,
                workspace,
                self.projection_order,
                decode,
                pack_input,
            )
        } else {
            operand
                .enqueue_rows(flight, &self.page, bindings, rows, None)
                .await
        }
    }
    /// Only a single source-declared shared-input projection, never adjacent SSA nodes.
    pub(super) fn native_siblings(
        &self,
        flight: &mut Flight<'_>,
        d: &SourceOperator,
        b: Bf16ProjectionBindings<'_>,
        rows: usize,
        stride: usize,
        pack_input: bool,
    ) -> Result<Option<usize>> {
        let Some(workspace) = &self.rocblas_workspace else {
            return Ok(None);
        };
        if d.matrices().len() < 2
            || b.output_lease.role() != BufferRole::Activation
            || b.input_lease.id() == b.output_lease.id()
        {
            return Ok(None);
        }
        let members = d
            .matrices()
            .iter()
            .map(|matrix| self.operands[&matrix.name].as_ref());
        PreparedBf16Projection::enqueue_native_rows(
            members,
            flight,
            b,
            rows,
            stride,
            &self.native,
            workspace,
            self.projection_order,
            d.invocation().phase() == InvocationPhase::Decode,
            pack_input,
        )
        .map(Some)
    }
    pub(super) fn value_lease(&self, id: ValueId) -> Result<&ResidentLease> {
        self.value_lease_in(&self.slots, id)
    }
    pub(super) fn value_lease_in<'a>(
        &self,
        slots: &'a [ResidentLease],
        id: ValueId,
    ) -> Result<&'a ResidentLease> {
        let b = self
            .layout
            .bindings
            .get(id.0 as usize)
            .ok_or_else(|| Error::State("text-execution value binding absent".into()))?;
        slots
            .get(b.slot)
            .ok_or_else(|| Error::State("text-execution value slot absent".into()))
    }
    pub(super) fn value(&self, id: ValueId, elements: usize) -> Result<Handle> {
        let shape = self
            .layout
            .plan
            .values()
            .get(id.0 as usize)
            .ok_or_else(|| Error::State("text-execution logical value absent".into()))?;
        if elements == 0 || elements > shape.capacity_elements()? {
            return Err(Error::State(
                "text-execution actual value exceeds capacity".into(),
            ));
        }
        view(self.value_lease(id)?, 0, elements * 4)
    }
    /// One actual flight retains every indirect table source and page guard.
    /// Check the sum across all submitted domains and members before enqueue.
    pub(in crate::resident_program) fn require_direct_host<'a>(
        &self,
        bindings: impl IntoIterator<Item = &'a StateBinding>,
    ) -> Result<()> {
        let Some(direct) = &self.direct else {
            return Ok(());
        };
        let mut bytes = 0usize;
        for binding in bindings {
            if let Some(append) = binding.candidate.direct_append() {
                if append.direct_table_bytes()? > direct.table.bytes() {
                    return Err(Error::State(
                        "direct paged table exceeds prepared extent".into(),
                    ));
                }
                bytes = bytes
                    .checked_add(append.direct_binding_host_bytes()?)
                    .ok_or_else(|| Error::Limit("direct paged flight host extent".into()))?;
            }
        }
        if bytes == 0 || bytes > direct.host.bytes() {
            return Err(Error::State(
                "direct paged aggregate flight host admission".into(),
            ));
        }
        Ok(())
    }

    pub(in crate::resident_program) fn states<'a>(
        &self,
        call: &TextInvocation,
        states: &'a [StateBinding],
    ) -> Result<BTreeMap<StateSlot, &'a StateBinding>> {
        let mut roots = Vec::new();
        let map = self.collect_states(call, states, &mut roots)?;
        if !self.service.pairwise_disjoint_iter(
            self.accesses
                .iter()
                .map(|(lease, _)| lease)
                .chain(roots.iter().map(|(lease, _)| *lease)),
        )? {
            return Err(Error::State(
                "text-execution independent root/workspace owners overlap".into(),
            ));
        }
        Ok(map)
    }

    /// Validate the original state topology and each live owner. The caller
    /// proves physical disjointness over the complete set before submission.
    pub(super) fn collect_states<'a>(
        &self,
        call: &TextInvocation,
        states: &'a [StateBinding],
        physical: &mut Vec<(&'a ResidentLease, DeviceAccess)>,
    ) -> Result<BTreeMap<StateSlot, &'a StateBinding>> {
        if states.len() != self.layout.preflight.states.len() {
            return Err(Error::State("text-execution root domain count".into()));
        }
        self.require_direct_host(states)?;
        let mut map = BTreeMap::new();
        for (b, expected) in states.iter().zip(&self.layout.preflight.states) {
            if b.slot != expected.slot
                || map.insert(b.slot, b).is_some()
                || b.prior_tokens != call.tokens().base()
                || b.mode != crate::resident_program::StateBindingMode::Distinct
            {
                return Err(Error::State(
                    "text-execution original domain/frontier differs".into(),
                ));
            }
            if let Some(append) = b.candidate.direct_append() {
                if self.direct.is_none() || !matches!(b.prior, super::super::StateBuffers::PagedKv)
                {
                    return Err(Error::State(
                        "text-execution direct paged binding differs".into(),
                    ));
                }
                append.require_direct_requirement(
                    expected,
                    call.tokens().base(),
                    call.tokens().len(),
                )?;
                for (lease, access) in append.direct_accesses()? {
                    if !Arc::ptr_eq(lease.service(), &self.service)
                        || lease.source_identity() != self.source.source_identity()
                        || lease.role() != BufferRole::RecurrentState
                        || lease.service_generation() != self.service.generation()
                        || *access == DeviceAccess::Read && !lease.is_initialized()
                    {
                        return Err(Error::State(
                            "text-execution direct paged lease differs".into(),
                        ));
                    }
                    physical.push((lease, *access));
                }
                continue;
            }
            if self.direct.is_some()
                && matches!(expected.layout, super::super::StateLayout::Kv { .. })
            {
                return Err(Error::State(
                    "text-execution expected direct paged KV".into(),
                ));
            }
            for (buffers, prior) in [(&b.prior, true), (&b.candidate, false)] {
                for lease in buffers.original_leases(expected)? {
                    if !Arc::ptr_eq(lease.service(), &self.service)
                        || lease.source_identity() != self.source.source_identity()
                        || lease.role() != BufferRole::RecurrentState
                        || lease.service_generation() != self.service.generation()
                        || prior && !lease.is_initialized()
                    {
                        return Err(Error::State(
                            "text-execution original root lease differs".into(),
                        ));
                    }
                    physical.push((
                        lease,
                        if prior {
                            DeviceAccess::Read
                        } else {
                            DeviceAccess::Write
                        },
                    ));
                }
            }
        }
        Ok(map)
    }
    pub(in crate::resident_program) async fn execute(
        self: &Arc<Self>,
        flight: &mut Flight<'_>,
        request: &ForwardPlan,
        states: &[StateBinding],
        output: ResidentOutput,
        device_token: Option<&Handle>,
        mut observer: Option<&mut dyn super::super::text_observation::TextObserver>,
    ) -> Result<ResidentSubmission> {
        let call = self.validate_request(request)?;
        let state = self.states(call, states)?;
        flight.require_accesses(self.accesses.iter().map(|(l, a)| (l, *a)))?;
        for b in states {
            if let Some(append) = b.candidate.direct_append() {
                let accesses = append.direct_accesses()?;
                flight.require_accesses(accesses.iter().map(|(lease, access)| (lease, *access)))?;
                continue;
            }
            for v in b.prior.buffers() {
                flight.require_accesses([(v.original_lease()?, DeviceAccess::Read)])?;
            }
            for v in b.candidate.buffers() {
                flight.require_accesses([(v.original_lease()?, DeviceAccess::Write)])?;
            }
        }
        flight.retain_completion_owner(self.clone())?;
        self.native
            .require_live(self.service.client(), self.source.source_identity())?;
        self.service
            .client()
            .write(&self.status_view()?, Bytes::from_bytes_vec(vec![0; 4]));
        if let Some(observer) = &mut observer {
            self.observe_states(flight, call, states, true, &mut **observer)
                .await?;
        }
        let nodes = match output {
            ResidentOutput::StateOnly => request.state_nodes(),
            ResidentOutput::Logits => request.nodes(),
        };
        let mut dispatches = 0usize;
        // A submitted call is not cut short by cancellation. Its original flight
        // must complete (or quarantine); publication decides completed discard.
        let compact_regions = observer.is_none()
            && self.layout.native_row_regions()
            && self.rocblas_workspace.is_some();
        let compact_decode = compact_regions && call.phase() == InvocationPhase::Decode;
        let mut pending = nodes.iter().enumerate();
        let mut packed_at = None;
        // Invocation-local readiness, never retained across flights.
        let mut trig_ready = false;
        while let Some((node_index, node)) = pending.next() {
            let PlanOperation::SourceOperator { descriptor, .. } = &node.operation else {
                unreachable!("validated original materialization")
            };
            let pack_input = packed_at.take() != Some(node_index);
            if compact_regions
                && (compact_decode || call.tokens().len() > 128)
                && self
                    .layout
                    .compact_ffn_starts
                    .binary_search(&node_index)
                    .is_ok()
                && let Some(region) = nodes.get(node_index..node_index + 3)
            {
                let [_, act, down] = region else {
                    unreachable!()
                };
                let PlanOperation::SourceOperator {
                    descriptor: act, ..
                } = &act.operation
                else {
                    unreachable!("validated original materialization")
                };
                let PlanOperation::SourceOperator {
                    descriptor: down, ..
                } = &down.operation
                else {
                    unreachable!("validated original materialization")
                };
                if let Some(count) = self.compact_ffn(
                    flight,
                    region,
                    [descriptor, act, down],
                    call.tokens().len(),
                    &self.slots,
                    [&self.packed, &self.accumulation, &self.flags],
                    pack_input,
                )? {
                    dispatches = dispatches
                        .checked_add(count)
                        .ok_or_else(|| Error::Limit("text-execution dispatch count".into()))?;
                    let _ = pending.nth(1);
                    continue;
                }
            }
            let packed_output = if compact_decode {
                self.packed_projection_output(
                    flight,
                    nodes,
                    node_index,
                    descriptor,
                    1,
                    &self.packed,
                )?
            } else {
                None
            };
            dispatches = dispatches
                .checked_add(
                    self.node(
                        flight,
                        node,
                        descriptor,
                        &state,
                        device_token,
                        pack_input,
                        packed_output.as_ref(),
                        &mut trig_ready,
                    )
                    .await?,
                )
                .ok_or_else(|| Error::Limit("text-execution dispatch count".into()))?;
            if packed_output.is_some() {
                packed_at = Some(node_index + 1);
            }
            if let Some(observer) = &mut observer {
                for port in self.layout.plan.source_observation_ports(node_index)? {
                    let binding = port?.bind(call.tokens().len())?;
                    self.observe(
                        flight,
                        call,
                        super::super::text_observation::TextFrameKind::Value(binding.value),
                        self.value_lease(binding.value)?,
                        binding.layout.elements()?,
                        &mut **observer,
                    )
                    .await?;
                }
            }
        }
        if let Some(observer) = &mut observer {
            self.observe_states(flight, call, states, false, &mut **observer)
                .await?;
        }
        self.page.finish()?;
        let logits = if output == ResidentOutput::Logits {
            let id = request
                .logits()
                .ok_or_else(|| Error::State("text-execution logits absent".into()))?;
            Some(DeviceBuffer::from_lease(
                self.value_lease(id)?.clone(),
                ResidentBufferLayout::new(ResidentPhysicalType::F32, self.layout.vocabulary)?,
                BufferRole::Activation,
                DeviceAccess::Write,
            )?)
        } else {
            None
        };
        let proposals = request
            .proposed_domains()
            .iter()
            .map(|v| {
                Ok((
                    *v,
                    state
                        .get(&v.slot)
                        .ok_or_else(|| Error::State("text-execution proposed root absent".into()))?
                        .candidate
                        .clone(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(ResidentSubmission {
            logits,
            proposals,
            #[cfg(all(feature = "cuda-native-qualification", target_os = "linux"))]
            cohort_proposals: None,
            status: self.status.handle(),
            quant_status: Vec::new(),
            embedding_status: Vec::new(),
            dispatches,
            fused_dispatches: 0,
        })
    }
    #[allow(clippy::too_many_arguments)]
    async fn node(
        &self,
        flight: &mut Flight<'_>,
        node: &PlanNode,
        d: &SourceOperator,
        states: &BTreeMap<StateSlot, &StateBinding>,
        device_token: Option<&Handle>,
        pack_input: bool,
        packed_output: Option<&Handle>,
        trig_ready: &mut bool,
    ) -> Result<usize> {
        let rows = d.invocation().tokens().len();
        let input_lengths = d.input_elements()?;
        let output_lengths = d.output_elements()?;
        if node.inputs.len() != input_lengths.len() || node.outputs.len() != output_lengths.len() {
            return Err(Error::State("text-execution node operand count".into()));
        }
        let inputs = node
            .inputs
            .iter()
            .zip(&input_lengths)
            .map(|(id, n)| self.value(*id, *n))
            .collect::<Result<Vec<_>>>()?;
        let outputs = node
            .outputs
            .iter()
            .zip(&output_lengths)
            .map(|(id, n)| self.value(*id, *n))
            .collect::<Result<Vec<_>>>()?;
        self.node_views(
            flight,
            node,
            d,
            states,
            rows,
            None,
            &self.slots,
            &inputs,
            &outputs,
            device_token,
            pack_input,
            packed_output,
            trig_ready,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)] // Borrowed state, slot and view bindings share the original flight.
    pub(super) async fn node_views(
        &self,
        flight: &mut Flight<'_>,
        node: &PlanNode,
        d: &SourceOperator,
        states: &BTreeMap<StateSlot, &StateBinding>,
        rows: usize,
        ragged_decode: Option<&[&TextInvocation]>,
        slots: &[ResidentLease],
        inputs: &[Handle],
        outputs: &[Handle],
        device_token: Option<&Handle>,
        pack_input: bool,
        packed_output: Option<&Handle>,
        trig_ready: &mut bool,
    ) -> Result<usize> {
        // Private operations bind position and roots from the same member.
        let base = d.invocation().tokens().base();
        let input_lengths = d.input_elements()?;
        let output_lengths = d.output_elements()?;
        let client = self.service.client();
        let status = self.status_view()?;
        use SourceOperatorKind::*;
        if matches!(d.kind(), Rms(_) | ResidualRms(_))
            && let Some(packed) = packed_output
        {
            return self.packed_rms(d, inputs, outputs, packed, rows);
        }
        match d.kind() {
            EmbeddingRows => {
                let tensor = &d.matrices()[0];
                let p = &self.operands[&tensor.name];
                let width = tensor.columns;
                if let Some(token) = device_token {
                    let ids = d.invocation().tokens().ids();
                    if ids.len() != 1
                        || rows != 1
                        || token.size_in_used() != 4
                        || token.service != client.service_id()
                        || self.greedy.is_none()
                    {
                        return Err(Error::State("HIP committed device embedding input".into()));
                    }
                    let resident = p.resident().ok_or_else(|| {
                        Error::State(
                            "HIP device feedback requires original resident embedding".into(),
                        )
                    })?;
                    return resident.with_placed_rows(
                        flight,
                        &self.source,
                        p.matrix(),
                        p.weight_pitch() * 2,
                        0..tensor.rows,
                        &mut |actual| {
                            // The token is selected by the device, but also must agree
                            // with the source-bound invocation and committed receipt.
                            unsafe {
                                super::super::bf16_projection::gather_widened_row::launch_unchecked(
                                    client,
                                    grid(width),
                                    dim(),
                                    arg(actual.handle(), tensor.rows * p.weight_pitch() / 2),
                                    arg(token, 1),
                                    arg(&outputs[0], width),
                                    arg(&status, 1),
                                    ids[0],
                                    tensor.rows,
                                    width,
                                    p.weight_pitch(),
                                );
                            }
                            Ok(1)
                        },
                    );
                }
                if self.layout.native_row_regions()
                    && p.storage() == Bf16ProjectionStorage::Resident
                {
                    return p.gather_rows(
                        flight,
                        d.invocation().tokens().ids(),
                        None,
                        &outputs[0],
                        self.value_lease_in(slots, node.outputs[0])?,
                        &self.packed,
                        &self.status,
                    );
                }
                for (row, &id) in d.invocation().tokens().ids().iter().enumerate() {
                    let target = subview(&outputs[0], row * width * 4, width * 4)?;
                    let range = id as usize..id as usize + 1;
                    let launch = |weights: &Handle| unsafe {
                        super::super::bf16_projection::widen::launch_unchecked(
                            client,
                            grid(width),
                            dim(),
                            arg(weights, width / 2),
                            arg(&target, width),
                            arg(&status, 1),
                            crate::program_kernels::NONFINITE_VALUE,
                        );
                    };
                    match p.storage() {
                        Bf16ProjectionStorage::Resident => {
                            let resident = p.resident().ok_or_else(|| {
                                Error::State("text-execution embedding not Ready".into())
                            })?;
                            resident.with_placed_rows(
                                flight,
                                &self.source,
                                p.matrix(),
                                p.weight_pitch() * 2,
                                range,
                                &mut |actual| {
                                    launch(actual.handle());
                                    Ok(1)
                                },
                            )?;
                        }
                        Bf16ProjectionStorage::Streamed => {
                            self.page
                                .with_rows(flight, p.matrix(), range.clone(), None, |actual| {
                                    if !actual.matrix().same_binding(p.matrix())
                                        || actual.rows() != range
                                        || actual.bytes() != width * 2
                                    {
                                        return Err(Error::State(
                                            "text-execution original embedding row view".into(),
                                        ));
                                    }
                                    launch(actual.handle());
                                    Ok(vec![
                                        self.value_lease_in(slots, node.outputs[0])?.clone(),
                                        self.status.clone(),
                                    ])
                                })
                                .await?;
                        }
                    }
                }
                Ok(rows)
            }
            Projection { selected_row } => {
                let columns = d.matrices()[0].columns;
                let active = if selected_row.is_some() { 1 } else { rows };
                let input = if let Some(row) = selected_row {
                    subview(&inputs[0], row * columns * 4, columns * 4)?
                } else {
                    inputs[0].clone()
                };
                let combined = d.matrices().iter().map(|m| m.rows).sum::<usize>();
                let input_lease = self.value_lease_in(slots, node.inputs[0])?;
                let output_lease = self.value_lease_in(slots, node.outputs[0])?;
                let bindings = Bf16ProjectionBindings {
                    input: &input,
                    input_lease,
                    output: &outputs[0],
                    output_lease,
                    packed: &self.packed,
                    accumulation: &self.accumulation,
                    flags: &self.flags,
                    status: &self.status,
                    zero: &self.zero,
                };
                if let Some(count) =
                    self.native_siblings(flight, d, bindings, active, combined, pack_input)?
                {
                    return Ok(count);
                }
                let direct = active == 1 && input_lease.id() != output_lease.id();
                let mut offset = 0;
                let mut count = 0;
                for m in d.matrices() {
                    let temporary;
                    let (destination, destination_lease) = if direct {
                        (subview(&outputs[0], offset * 4, m.rows * 4)?, output_lease)
                    } else {
                        temporary = self.s(layout::PROJECT, active * m.rows)?;
                        (temporary.clone(), &self.scratch[layout::PROJECT])
                    };
                    count += self
                        .enqueue_projection(
                            flight,
                            &self.operands[&m.name],
                            Bf16ProjectionBindings {
                                output: &destination,
                                output_lease: destination_lease,
                                ..bindings
                            },
                            active,
                            d.invocation().phase() == InvocationPhase::Decode
                                || selected_row.is_some(),
                            pack_input,
                        )
                        .await?;
                    if !direct {
                        unsafe {
                            kernels::columns::launch_unchecked(
                                client,
                                grid(active * m.rows),
                                dim(),
                                arg(&destination, active * m.rows),
                                arg(&outputs[0], active * combined),
                                arg(&status, 1),
                                active as u32,
                                0u32,
                                offset as u32,
                                m.rows,
                                m.rows,
                                combined,
                            );
                        }
                        count += 1;
                    }
                    offset += m.rows;
                }
                Ok(count)
            }
            Rms(g) => {
                let gamma = self.parameter(&d.parameters()[0])?;
                self.rms(
                    &inputs[0],
                    &gamma,
                    &outputs[0],
                    g.width,
                    rows,
                    crate::source_rms::Gamma::OnePlusRaw,
                )
            }
            ResidualRms(g) => {
                let gamma = self.parameter(&d.parameters()[0])?;
                self.residual_rms(
                    &inputs[0],
                    &inputs[1],
                    &outputs[1],
                    &gamma,
                    &outputs[0],
                    g.width,
                    rows,
                    crate::source_rms::Gamma::OnePlusRaw,
                )
            }
            CausalConvSplit {
                domain,
                geometry: g,
            } => {
                let b = states[&StateSlot::Conv(domain)];
                let prior = b.prior.handles();
                let next = b.candidate.handles();
                let weights = self.parameter(&d.parameters()[0])?;
                let temporal = self.layout.native_row_regions()
                    && d.invocation().phase() == InvocationPhase::Prefill;
                let launch = if temporal {
                    kernels::convolution_rows::launch_unchecked
                } else {
                    kernels::convolution::launch_unchecked
                };
                let elements = if temporal {
                    rows.div_ceil(kernels::CONV_TILE_ROWS) * g.qkv_channels
                } else {
                    g.qkv_channels
                };
                unsafe {
                    launch(
                        client,
                        grid(elements),
                        dim(),
                        arg(&inputs[0], input_lengths[0]),
                        arg(&prior[0], g.qkv_channels * 4),
                        arg(&weights, g.qkv_channels * 4),
                        arg(&outputs[0], output_lengths[0]),
                        arg(&outputs[1], output_lengths[1]),
                        arg(&next[0], g.qkv_channels * 4),
                        arg(&status, 1),
                        self.silu_table_arg()?,
                        rows as u32,
                        u32::from(base != 0),
                        g.qkv_channels,
                        g.z_channels,
                        self.layout.silu_lookup,
                    );
                }
                Ok(1)
            }
            GatedDelta { domain, geometry } => {
                let b = states[&StateSlot::Recurrent(domain)];
                self.gdn(
                    flight,
                    &inputs[0],
                    &inputs[1],
                    &inputs[2],
                    &b.prior.handles()[0],
                    &b.candidate.handles()[0],
                    &outputs[0],
                    packed_output,
                    d.parameters(),
                    geometry,
                    rows,
                    d.invocation().phase(),
                )
            }
            QkRmsRotaryGated(g) => {
                let qh = g.attention.query_heads;
                let kh = g.attention.kv_heads;
                let q = qh * 256;
                let k = kh * 256;
                if self.layout.native_row_regions() {
                    let call = d.invocation();
                    let span_rows = call.tokens().len();
                    let spans = ragged_decode.unwrap_or(std::slice::from_ref(&call));
                    if !rows.is_multiple_of(span_rows)
                        || ragged_decode.is_some_and(|s| s.len() != rows || span_rows != 1)
                    {
                        return Err(Error::State("native rotary span coverage".into()));
                    }
                    let trig_rows = if ragged_decode.is_some() {
                        rows
                    } else {
                        span_rows
                    };
                    let trig = self.s(layout::TRIG, trig_rows * 64)?;
                    let gammaq = self.parameter(&d.parameters()[0])?;
                    let gammak = self.parameter(&d.parameters()[1])?;
                    let zero = self.zero_view()?;
                    let prepare_trig = !*trig_ready;
                    // Every node was materialized from the same invocation;
                    // the cohort caller likewise retains one fixed member span.
                    // Only this scratch slot survives unrelated layer kernels.
                    if prepare_trig {
                        let freq = self.table(3, 32 * 4)?;
                        let table = self.trig_table()?;
                        use crate::source_rotary::kernels as rotary;
                        unsafe {
                            if ragged_decode.is_some() && spans.len() > 8 {
                                rotary::decode_trig_members::launch_unchecked(
                                    client,
                                    grid(trig_rows * 32),
                                    dim(),
                                    arg(&freq, 32),
                                    arg(&table, crate::source_trig::cpu::TABLES.len()),
                                    arg(&trig, trig_rows * 64),
                                    arg(&status, 1),
                                    spans
                                        .iter()
                                        .map(|span| span.tokens().base() as u32)
                                        .collect(),
                                    32,
                                );
                            } else if ragged_decode.is_some() {
                                let position = |i: usize| {
                                    spans.get(i).unwrap_or(&spans[0]).tokens().base() as u32
                                };
                                rotary::decode_trig::launch_unchecked(
                                    client,
                                    grid(trig_rows * 32),
                                    dim(),
                                    arg(&freq, 32),
                                    arg(&table, crate::source_trig::cpu::TABLES.len()),
                                    arg(&trig, trig_rows * 64),
                                    arg(&status, 1),
                                    position(0),
                                    position(1),
                                    position(2),
                                    position(3),
                                    position(4),
                                    position(5),
                                    position(6),
                                    position(7),
                                    32,
                                );
                            } else {
                                rotary::prefill_trig::launch_unchecked(
                                    client,
                                    grid(trig_rows * 32),
                                    dim(),
                                    arg(&freq, 32),
                                    arg(&table, crate::source_trig::cpu::TABLES.len()),
                                    arg(&trig, trig_rows * 64),
                                    arg(&status, 1),
                                    call.tokens().base() as u32,
                                    32,
                                );
                            }
                        }
                        *trig_ready = true;
                    }
                    unsafe {
                        crate::hip::ordered_rows::OrderedRows::attention_qk(
                            client,
                            rows,
                            [qh, kh],
                            trig_rows,
                            [&inputs[0], &gammaq, &gammak, &trig, &zero],
                            [&outputs[0], &outputs[1], &outputs[2]],
                            &status,
                        )?;
                    }
                    return Ok(1 + usize::from(prepare_trig));
                }
                let rawq = self.s(layout::QUERY, rows * q)?;
                let rawk = self.s(layout::KEY, rows * k)?;
                let normq = self.s(layout::CORE, rows * q)?;
                let normk = self.s(layout::VALUE, rows * k)?;
                let gammaq = self.parameter(&d.parameters()[0])?;
                let gammak = self.parameter(&d.parameters()[1])?;
                let freq = self.table(3, 32 * 4)?;
                let table = self.trig_table()?;
                unsafe {
                    kernels::split_attention::launch_unchecked(
                        client,
                        grid(rows * q),
                        dim(),
                        arg(&inputs[0], rows * 2 * (q + k)),
                        arg(&rawq, rows * q),
                        arg(&rawk, rows * k),
                        arg(&outputs[2], rows * q),
                        rows as u32,
                        qh,
                        kh,
                    );
                }
                let mut count = 1;
                for (raw, norm, gamma, heads) in
                    [(&rawq, &normq, &gammaq, qh), (&rawk, &normk, &gammak, kh)]
                {
                    count += self.rms(
                        raw,
                        gamma,
                        norm,
                        256,
                        rows * heads,
                        crate::source_rms::Gamma::OnePlusRaw,
                    )?;
                }
                let angles = self.s(layout::ANGLES, 32)?;
                let trig = self.s(layout::TRIG, 64)?;
                let aligned_decode = rows > 1
                    && d.invocation().phase() == InvocationPhase::Decode
                    && d.invocation().tokens().len() == 1;
                if aligned_decode {
                    unsafe {
                        crate::source_rotary::kernels::angles::launch_unchecked(
                            client,
                            grid(32),
                            dim(),
                            arg(&freq, 32),
                            arg(&angles, 32),
                            base as u32,
                            32,
                        );
                        crate::source_trig::cpu::sincos_angles::launch_unchecked(
                            client,
                            grid(32),
                            dim(),
                            arg(&angles, 32),
                            arg(&table, crate::source_trig::cpu::TABLES.len()),
                            arg(&trig, 64),
                            arg(&status, 1),
                            32,
                        );
                    }
                    count += 2;
                    for (norm, target, heads) in
                        [(&normq, &outputs[0], qh), (&normk, &outputs[1], kh)]
                    {
                        let width = heads * 256;
                        unsafe {
                            kernels::columns::launch_unchecked(
                                client,
                                grid(rows * width),
                                dim(),
                                arg(norm, rows * width),
                                arg(target, rows * width),
                                arg(&status, 1),
                                rows as u32,
                                0u32,
                                0u32,
                                width,
                                width,
                                width,
                            );
                            crate::source_rotary::kernels::apply::launch_unchecked(
                                client,
                                grid(rows * heads * 32),
                                dim(),
                                arg(norm, rows * width),
                                arg(&trig, 64),
                                arg(target, rows * width),
                                arg(&status, 1),
                                256,
                                rows * width,
                                64,
                            );
                        }
                        count += 2;
                    }
                    return Ok(count);
                }
                for row in 0..rows {
                    unsafe {
                        crate::source_rotary::kernels::angles::launch_unchecked(
                            client,
                            grid(32),
                            dim(),
                            arg(&freq, 32),
                            arg(&angles, 32),
                            (base + row) as u32,
                            32,
                        );
                        crate::source_trig::cpu::sincos_angles::launch_unchecked(
                            client,
                            grid(32),
                            dim(),
                            arg(&angles, 32),
                            arg(&table, crate::source_trig::cpu::TABLES.len()),
                            arg(&trig, 64),
                            arg(&status, 1),
                            32,
                        );
                    }
                    count += 2;
                    for (norm, target, heads) in
                        [(&normq, &outputs[0], qh), (&normk, &outputs[1], kh)]
                    {
                        let width = heads * 256;
                        let norm = subview(norm, row * width * 4, width * 4)?;
                        let out = subview(target, row * width * 4, width * 4)?;
                        unsafe {
                            kernels::columns::launch_unchecked(
                                client,
                                grid(width),
                                dim(),
                                arg(&norm, width),
                                arg(&out, width),
                                arg(&status, 1),
                                1u32,
                                0u32,
                                0u32,
                                width,
                                width,
                                width,
                            );
                            crate::source_rotary::kernels::apply::launch_unchecked(
                                client,
                                grid(heads * 32),
                                dim(),
                                arg(&norm, width),
                                arg(&trig, 64),
                                arg(&out, width),
                                arg(&status, 1),
                                256,
                                width,
                                64,
                            );
                        }
                        count += 2;
                    }
                }
                Ok(count)
            }
            KvAppend {
                domain,
                key_width,
                packed_value,
            } => {
                let b = states[&StateSlot::Kv(domain)];
                if let Some(append) = b.candidate.direct_append() {
                    return unsafe {
                        append.enqueue_compact_append_hip(
                            flight,
                            &inputs[0],
                            &inputs[1],
                            &status,
                            &self.zero_view()?,
                            packed_value.row_stride,
                            packed_value.offset,
                        )
                    };
                }
                let prior = b.prior.handles();
                let next = b.candidate.handles();
                let cap = d.invocation().tokens().capacity();
                let compact = self.layout.compact_kv();
                let state_width = key_width / if compact { 2 } else { 1 };
                let words = cap * state_width;
                let write_tokens = if compact {
                    b.candidate
                        .compact_kv_write_tokens(cap, key_width, base + rows)?
                } else {
                    cap
                };
                let write_words = write_tokens * state_width;
                let next = [
                    subview(&next[0], 0, write_words * 4)?,
                    subview(&next[1], 0, write_words * 4)?,
                ];
                unsafe {
                    kernels::append_kv::launch_unchecked(
                        client,
                        grid(write_words),
                        dim(),
                        arg(&prior[0], words),
                        arg(&prior[1], words),
                        arg(&inputs[0], rows * key_width),
                        arg(&inputs[1], input_lengths[1]),
                        arg(&next[0], write_words),
                        arg(&next[1], write_words),
                        arg(&status, 1),
                        base as u32,
                        rows as u32,
                        packed_value.offset as u32,
                        key_width,
                        packed_value.row_stride,
                        cap,
                        compact,
                    );
                }
                Ok(1)
            }
            Attention {
                domain,
                geometry: g,
                ..
            } => {
                let b = states[&StateSlot::Kv(domain)];
                let tokens = d.invocation().tokens().frontier();
                let geometry = crate::source_attention::rows::Geometry::new(
                    g.query_heads,
                    g.kv_heads,
                    d.invocation().tokens().capacity(),
                )?
                .with_compact_kv(self.layout.compact_kv());
                if let Some(append) = b.candidate.direct_append() {
                    let direct = self.direct.as_ref().ok_or_else(|| {
                        Error::State("text-execution direct paged workspace absent".into())
                    })?;
                    let packed_query = self
                        .layout
                        .packed_query
                        .filter(|_| rows >= 32 && tokens >= 128)
                        .map(|slot| self.s(slot, geometry.packed_query_words(rows)))
                        .transpose()?;
                    // This call is already authenticated by the original
                    // state/workspace validation and uses the same stream.
                    return unsafe {
                        append.enqueue_attention_hip(
                            flight,
                            self.native.prepared(),
                            &direct.host,
                            &direct.table,
                            g.query_heads,
                            &inputs[0],
                            &outputs[0],
                            &self.s(layout::ATTENTION.start, geometry.active_words())?,
                            &status,
                            &self.zero_view()?,
                            packed_query.as_ref(),
                        )
                    };
                }
                let next = b.candidate.handles();
                let kv = g.kv_heads * geometry.kv_words();
                let keys = subview(&next[0], 0, tokens * kv * 4)?;
                let values = subview(&next[1], 0, tokens * kv * 4)?;
                if self.layout.native_row_regions() {
                    let packed_query = self
                        .layout
                        .packed_query
                        .filter(|_| rows >= 32 && tokens >= 128)
                        .map(|slot| self.s(slot, geometry.packed_query_words(rows)))
                        .transpose()?;
                    return crate::source_attention::rows::launch_active(
                        client,
                        geometry,
                        base,
                        rows,
                        &inputs[0],
                        &keys,
                        &values,
                        &outputs[0],
                        &self.s(layout::ATTENTION.start, geometry.active_words())?,
                        &status,
                        &self.zero_view()?,
                        crate::source_attention::rows::Packing {
                            query: packed_query.as_ref(),
                            ..Default::default()
                        },
                    );
                }
                let scratch = geometry
                    .scratch_words()
                    .into_iter()
                    .enumerate()
                    .map(|(i, n)| self.s(layout::ATTENTION.start + i, n))
                    .collect::<Result<Vec<_>>>()?;
                crate::source_attention::rows::launch(
                    client,
                    geometry,
                    base,
                    rows,
                    &inputs[0],
                    &keys,
                    &values,
                    &outputs[0],
                    std::array::from_fn(|i| &scratch[i]),
                    &status,
                    &self.zero_view()?,
                )
            }
            Sigmoid { width } => self.sigmoid(&inputs[0], &outputs[0], rows * width),
            Multiply { width } => {
                unsafe {
                    kernels::multiply::launch_unchecked(
                        client,
                        grid(rows * width),
                        dim(),
                        arg(&inputs[0], rows * width),
                        arg(&inputs[1], rows * width),
                        arg(&outputs[0], rows * width),
                        arg(&status, 1),
                        (rows * width) as u32,
                    );
                }
                Ok(1)
            }
            SiluAndMul { width } => {
                unsafe {
                    kernels::silu_mul::launch_unchecked(
                        client,
                        grid(rows * width),
                        dim(),
                        arg(&inputs[0], rows * width * 2),
                        arg(&outputs[0], rows * width),
                        arg(&status, 1),
                        self.silu_table_arg()?,
                        rows as u32,
                        width,
                        self.layout.silu_lookup,
                    );
                }
                Ok(1)
            }
            _ => Err(Error::Unsupported(
                "text-execution unimplemented kernel".into(),
            )),
        }
    }
}
