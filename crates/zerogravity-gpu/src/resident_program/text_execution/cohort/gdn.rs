//! Bind GDN to the original cohort flight. Roots stay in member order;
//! only prefill uses a packed temporary state.
use super::*;
use crate::resident_program::StateBuffers;
use cubecl::server::{IoError, ServerError};

// A failed fresh reservation has one claim and no skipped kernel in its chain.
fn allocation_refusal(error: &ServerError) -> bool {
    match error {
        ServerError::Io(
            IoError::OutOfMemory { .. }
            | IoError::BufferTooBig { .. }
            | IoError::PageSizesExhausted { .. },
        ) => true,
        ServerError::Unwritten {
            claimed: 1,
            chain,
            root,
            ..
        } if chain.is_empty() => allocation_refusal(root),
        ServerError::Several { errors, .. } => {
            !errors.is_empty() && errors.iter().all(allocation_refusal)
        }
        _ => false,
    }
}

impl Cold {
    /// Admit a recurrent lane tile without reducing the outer cohort width.
    /// Prefer the largest prepared width fitting the original flight, down
    /// to the caller's minimum power-of-two width.
    pub(super) fn try_gdn_scratch(
        &self,
        plan: layout::PackedGdn,
        rows: usize,
        width: usize,
        minimum_members: usize,
        mandatory: usize,
    ) -> Result<Option<PackedGdnFlight>> {
        if !zerogravity_core::provider::is_cohort_width(minimum_members)
            || !width.is_multiple_of(minimum_members)
        {
            return Err(Error::State("packed GDN minimum tile width".into()));
        }
        let retained = self.retained_gdn.as_ref().and_then(|slot| slot.get());
        for &members in zerogravity_core::provider::cohort_widths(width.min(plan.max_width))
            .iter()
            .take_while(|&&members| members >= minimum_members)
        {
            let available = self
                .service
                .remaining_capacity()?
                .checked_add(retained.map_or(0, ResidentLease::bytes))
                .ok_or_else(|| Error::Limit("retained GDN capacity extent".into()))?;
            let Some(bytes) = plan.flight_bytes(rows, members, mandatory, available)? else {
                continue;
            };
            if let Some(lease) = retained {
                if bytes > lease.bytes() {
                    return Err(Error::State("retained GDN arena extent".into()));
                }
                return Ok(Some(PackedGdnFlight {
                    lease: lease.clone(),
                    members,
                    bytes,
                }));
            }
            if let Some(lease) = self.reserve_gdn_scratch(bytes)? {
                // Retain only the original full arena after its normal physical
                // reservation check. No separate cold allocation or retry.
                if bytes == plan.arena_bytes
                    && let Some(slot) = &self.retained_gdn
                {
                    let _ = slot.set(lease.clone());
                }
                return Ok(Some(PackedGdnFlight {
                    lease,
                    members,
                    bytes,
                }));
            }
        }
        Ok(None)
    }

    fn reserve_gdn_scratch(&self, bytes: usize) -> Result<Option<ResidentLease>> {
        match self
            .service
            .allocate_uninitialized(bytes, BufferRole::Scratch)
        {
            Ok(lease) => {
                // `empty` queues a reservation. Ask the actor about this handle
                // before adding it to the flight; do not synchronize the device.
                let handle = lease.handle();
                match self.service.client().check([&handle]) {
                    Ok(()) => Ok(Some(lease)),
                    Err(e)
                        if !handle.memory.descriptor().is_allocated() && allocation_refusal(&e) =>
                    {
                        Ok(None)
                    }
                    Err(e) => Err(Error::State(format!("packed GDN scratch allocation: {e}"))),
                }
            }
            // A peer may have spent the shared provider quota since the check.
            Err(Error::Resource(limit)) if limit.operation == "resident allocation" => Ok(None),
            Err(error) => Err(error),
        }
    }

    pub(super) fn gdn_cohort_node(
        &self,
        flight: &Flight<'_>,
        node: &PlanNode,
        descriptor: &SourceOperator,
        maps: &[BTreeMap<StateSlot, &StateBinding>],
        buffers: &CohortBuffers<'_>,
        packed: Option<&Handle>,
    ) -> Result<usize> {
        let SourceOperatorKind::GatedDelta { domain, geometry } = descriptor.kind() else {
            unreachable!("validated packed GDN")
        };
        let width = maps.len();
        let call = descriptor.invocation();
        let rows = call.tokens().len();
        let ins = descriptor.input_elements()?;
        let outs = descriptor.output_elements()?;
        let ([a, gate, ba], [o], [a_n, gate_n, ba_n], [o_n]) = (
            node.inputs.as_slice(),
            node.outputs.as_slice(),
            ins.as_slice(),
            outs.as_slice(),
        ) else {
            return Err(Error::State("packed GDN ports".into()));
        };
        let value = |id, words: usize| {
            buffers.value(
                self,
                id,
                words
                    .checked_mul(width)
                    .ok_or_else(|| Error::Limit("packed GDN activation extent".into()))?,
            )
        };
        let mut priors = Vec::with_capacity(width);
        let mut candidates = Vec::with_capacity(width);
        for map in maps {
            let binding = map
                .get(&StateSlot::Recurrent(domain))
                .ok_or_else(|| Error::State("packed GDN private domain absent".into()))?;
            let (StateBuffers::Vector(p), StateBuffers::Vector(c)) =
                (&binding.prior, &binding.candidate)
            else {
                return Err(Error::State("packed GDN private state arity".into()));
            };
            priors.push(p.handle.clone());
            candidates.push(c.handle.clone());
        }
        let (a, gate, ba, out) = (
            value(*a, *a_n)?,
            value(*gate, *gate_n)?,
            value(*ba, *ba_n)?,
            value(*o, *o_n)?,
        );
        if call.phase() == InvocationPhase::Decode {
            let vh = geometry.value_heads;
            let values = vh * 128;
            if rows != 1
                || *a_n != (geometry.key_heads * 2 + vh) * 128
                || *gate_n != values
                || *ba_n != 2 * vh
                || *o_n != values
                || descriptor.parameters().len() != 3
            {
                return Err(Error::State("cached cohort GDN one-row geometry".into()));
            }
            for root in priors.iter().chain(&candidates) {
                crate::resident_program::BufferRange::new(root)?
                    .require_exact_len(vh * 16384 * 4)?;
            }
            return self.gdn_with_scratch(
                flight,
                &a,
                &gate,
                &ba,
                super::super::math::GdnState::Cached {
                    priors: &priors,
                    candidates: &candidates,
                },
                &out,
                packed,
                descriptor.parameters(),
                geometry,
                rows,
                width,
                self.chunk_solve,
                |slot, n| self.s(slot, n),
            );
        }
        let scratch = buffers
            .gdn
            .as_ref()
            .ok_or_else(|| Error::State("packed GDN scratch absent".into()))?;
        let members = scratch.members;
        if !zerogravity_core::provider::is_cohort_width(members) || !width.is_multiple_of(members) {
            return Err(Error::State("packed GDN tile coverage".into()));
        }
        let method = self
            .packed_solves
            .get(&(members * geometry.value_heads))
            .copied()
            .ok_or_else(|| Error::State("packed GDN solve was not prepared".into()))?;
        let arena = view(&scratch.lease, 0, scratch.bytes)?;
        let enqueue = |a: &Handle,
                       gate: &Handle,
                       ba: &Handle,
                       priors: &[Handle],
                       candidates: &[Handle],
                       out: &Handle| {
            self.gdn_prefill_cohort(
                flight,
                a,
                gate,
                ba,
                priors,
                candidates,
                out,
                descriptor.parameters(),
                geometry,
                rows,
                &arena,
                method,
            )
        };
        if members == width {
            return enqueue(&a, &gate, &ba, &priors, &candidates, &out);
        }
        // Existing lane-major activations and independent roots. Reuse one
        // arena in queue order; no extra packing or root publication.
        let slice = |handle: &Handle, first: usize, words: usize| {
            super::super::math::subview(handle, bytes(first * words)?, bytes(members * words)?)
        };
        let mut count = 0usize;
        for first in (0..width).step_by(members) {
            let end = first + members;
            count = count
                .checked_add(enqueue(
                    &slice(&a, first, *a_n)?,
                    &slice(&gate, first, *gate_n)?,
                    &slice(&ba, first, *ba_n)?,
                    &priors[first..end],
                    &candidates[first..end],
                    &slice(&out, first, *o_n)?,
                )?)
                .ok_or_else(|| Error::Limit("packed GDN dispatch count".into()))?;
        }
        Ok(count)
    }
}
