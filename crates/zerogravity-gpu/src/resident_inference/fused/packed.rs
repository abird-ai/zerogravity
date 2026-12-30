//! One independent state binding per active row, on the existing packed tile.
//! Only dense readout and (when requested) the sampler need additional storage.
use super::*;
use crate::resident_program::prefill::Position;

pub(super) struct Layout {
    vocabulary: usize,
    logits_bytes: usize,
    sampler: Option<[usize; 3]>,
}

pub(super) struct Rows {
    pub positions: Vec<Position>,
    pub logits: DeviceBuffer,
    sampler: Option<[Handle; 3]>,
}

impl Rows {
    pub fn sampler(&self) -> Result<&[Handle; 3]> {
        self.sampler
            .as_ref()
            .ok_or_else(|| Error::State("packed sampler absent".into()))
    }
}

impl Layout {
    pub fn new(vocabulary: usize, rows: usize, readout: Readout) -> Result<Self> {
        let logits_bytes = vocabulary
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::Limit("packed cohort readout overflow".into()))?;
        let sampler = matches!(readout, Readout::Greedy)
            .then(|| crate::resident_batch_greedy::workspace_bytes(vocabulary, rows))
            .transpose()?;
        Ok(Self {
            vocabulary,
            logits_bytes,
            sampler,
        })
    }

    pub fn bytes(&self) -> Result<usize> {
        self.sampler
            .into_iter()
            .flatten()
            .try_fold(self.logits_bytes, |bytes, next| {
                bytes
                    .checked_add(next)
                    .ok_or_else(|| Error::Limit("packed cohort workspace overflow".into()))
            })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn bind(
        self,
        service: &Arc<ResidentService>,
        program: &ResidentProgram,
        parameters: &[RuntimeParameters],
        bindings: Vec<Vec<StateBinding>>,
        feedback: Option<&[DeviceBuffer]>,
        packets: &[Handle],
        accesses: &mut Vec<(ResidentLease, DeviceAccess)>,
    ) -> Result<Rows> {
        let mut allocate = |bytes| -> Result<Handle> {
            let lease = service.allocate_uninitialized(bytes, BufferRole::Scratch)?;
            let handle = lease.handle();
            accesses.push((lease, DeviceAccess::Write));
            Ok(handle)
        };
        let logits = DeviceBuffer::new(allocate(self.logits_bytes)?, self.logits_bytes / 4);
        let positions = parameters
            .iter()
            .copied()
            .zip(bindings)
            .map(|(parameters, states)| Position {
                parameters,
                states,
                reuse_kv: false,
            })
            .collect::<Vec<_>>();
        program.validate_packed_cohort(service.client(), &positions, feedback, &logits)?;
        let sampler = if let Some([a, b, c]) = self.sampler {
            let scratch = [allocate(a)?, allocate(b)?, allocate(c)?];
            crate::resident_batch_greedy::validate(
                service.client(),
                &logits.handle,
                self.vocabulary,
                positions.len(),
                &scratch,
                packets,
                &program.packed_status(),
            )?;
            Some(scratch)
        } else {
            None
        };
        Ok(Rows {
            positions,
            logits,
            sampler,
        })
    }
}
