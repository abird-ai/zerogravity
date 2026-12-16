//! Host payload lifetimes for synchronous, source-bound CPU proposals.
use super::*;
use crate::resource_arbiter::{AllocationClass, AllocationRequest, GlobalResourceLease};
use std::sync::Arc;

/// Non-cloneable admission for one attempt, never a publication permit.
pub struct TaskDraft {
    pub(super) attempt: RootAttempt,
    pub(super) memory: Option<DraftMemory>,
}

impl TaskDraft {
    pub fn attempt(&self) -> &RootAttempt {
        &self.attempt
    }
}

impl From<RootAttempt> for TaskDraft {
    fn from(attempt: RootAttempt) -> Self {
        Self {
            attempt,
            memory: None,
        }
    }
}

pub(super) struct DraftMemory {
    state: Arc<GlobalResourceLease>,
    readout: Option<Readout>,
    state_bytes: u64,
}

struct Readout {
    output: GlobalResourceLease,
    // Numerical readout overlaps its serialized output at publication.
    _activations: GlobalResourceLease,
    bytes: u64,
}

struct Backing<L> {
    data: Vec<u8>,
    _lease: L,
}
impl<L> AsRef<[u8]> for Backing<L> {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

impl DraftMemory {
    pub(super) fn domain(&mut self, data: Vec<u8>) -> Result<Bytes> {
        if data.len() != data.capacity() {
            return Err(Error::State("admitted domain has spare capacity".into()));
        }
        self.state_bytes = self
            .state_bytes
            .checked_sub(data.len() as u64)
            .ok_or_else(|| Error::State("domain exceeds admitted state".into()))?;
        Ok(Bytes::from_owner(Backing {
            data,
            _lease: self.state.clone(),
        }))
    }

    pub(super) fn finish(self, data: Option<Vec<u8>>) -> Result<Option<Bytes>> {
        if self.state_bytes != 0 {
            return Err(Error::State("incomplete admitted task state".into()));
        }
        match (self.readout, data) {
            (None, None) => Ok(None),
            (Some(readout), Some(data))
                if data.len() == data.capacity() && readout.bytes == data.len() as u64 =>
            {
                Ok(Some(Bytes::from_owner(Backing {
                    data,
                    _lease: readout.output,
                })))
            }
            _ => Err(Error::State("incomplete admitted task output".into())),
        }
    }
}

impl TaskCoordinator {
    /// Like new_source_bound, but raw (unadmitted) publication is forbidden.
    pub fn new_host_bound(
        epoch: u64,
        source: SourceIdentity,
        required_domains: impl IntoIterator<Item = (String, u64)>,
        host: &HostAdmission,
    ) -> Result<Self> {
        let mut task = Self::new_source_bound(epoch, source, required_domains)?;
        task.host = Some(host.clone());
        Ok(task)
    }

    /// One all-or-nothing fit alongside the live root and every other reader
    /// or proposal. Split lifetimes without releasing and re-admitting bytes.
    /// Zero `output_bytes` admits a state-only publication.
    pub fn admit_host_draft(
        &self,
        source_host: &HostAdmission,
        attempt: RootAttempt,
        kv: u64,
        recurrent: u64,
        output_bytes: u64,
        scratch: u64,
    ) -> Result<(TaskDraft, GlobalResourceLease)> {
        if attempt.base() != self.binding()
            || !self.host.as_ref().is_some_and(|h| h.same_host(source_host))
        {
            return Err(Error::State("foreign task host or attempt".into()));
        }
        let state_bytes = kv
            .checked_add(recurrent)
            .filter(|n| *n != 0)
            .ok_or_else(|| Error::Limit("task state extent".into()))?;
        let host = &source_host.0;
        let request = |kind, bytes| AllocationRequest { kind, bytes };
        let mut requests = Vec::with_capacity(5);
        requests.push(request(AllocationClass::Scratch, scratch));
        if output_bytes != 0 {
            requests.push(request(AllocationClass::Activations, output_bytes));
            requests.push(request(AllocationClass::Output, output_bytes));
        }
        if kv != 0 {
            requests.push(request(AllocationClass::KvCache, kv));
        }
        if recurrent != 0 {
            requests.push(request(AllocationClass::RecurrentState, recurrent));
        }
        let mut state = host
            .arbiter
            .admit(&host.resource, host.owner.clone(), &requests)?;
        let scratch = state.partition_reserved(host.owner.clone(), &requests[..1])?;
        let readout = if output_bytes == 0 {
            None
        } else {
            Some(Readout {
                _activations: state.partition_reserved(host.owner.clone(), &requests[1..2])?,
                output: state.partition_reserved(host.owner.clone(), &requests[2..3])?,
                bytes: output_bytes,
            })
        };
        let memory = DraftMemory {
            state: Arc::new(state),
            readout,
            state_bytes,
        };
        Ok((
            TaskDraft {
                attempt,
                memory: Some(memory),
            },
            scratch,
        ))
    }
}
