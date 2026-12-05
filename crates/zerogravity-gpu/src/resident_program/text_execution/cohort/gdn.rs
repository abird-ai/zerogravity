//! Bind one packed prefill op to the cohort's original flight. State roots
//! are borrowed in member order; no packed scratch is a publishable output.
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
    pub(super) fn try_gdn_scratch(
        &self,
        plan: layout::PackedGdn,
        rows: usize,
        width: usize,
        mandatory: usize,
    ) -> Result<Option<ResidentLease>> {
        let Some(bytes) =
            plan.flight_bytes(rows, width, mandatory, self.service.remaining_capacity()?)?
        else {
            return Ok(None);
        };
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

    pub(super) fn packed_gdn_node(
        &self,
        flight: &Flight<'_>,
        node: &PlanNode,
        descriptor: &SourceOperator,
        maps: &[BTreeMap<StateSlot, &StateBinding>],
        buffers: &CohortBuffers,
        scratch: &ResidentLease,
    ) -> Result<usize> {
        let SourceOperatorKind::GatedDelta { domain, geometry } = descriptor.kind() else {
            unreachable!("validated packed GDN")
        };
        let width = maps.len();
        let call = descriptor.invocation();
        let rows = call.tokens().len();
        let method = self
            .packed_solves
            .get(&(width * geometry.value_heads))
            .copied()
            .ok_or_else(|| Error::State("packed GDN solve was not prepared".into()))?;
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
        self.gdn_prefill_cohort(
            flight,
            &value(*a, *a_n)?,
            &value(*gate, *gate_n)?,
            &value(*ba, *ba_n)?,
            &priors,
            &candidates,
            &value(*o, *o_n)?,
            descriptor.parameters(),
            geometry,
            rows,
            &scratch.handle(),
            method,
        )
    }
}
