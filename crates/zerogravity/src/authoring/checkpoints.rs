//! Immutable checkpoint observations in the original bounded collection.
use super::{
    RECORD_BYTES, Records, Registry, Result, Value, capacity, missing, require_records_open,
    wrong_kind,
};
use crate::client::{CheckpointRef, CheckpointSnapshot};
use zerogravity_model_qwen35::CommittedCheckpointMetadata;

impl Registry {
    pub(crate) fn insert_checkpoint(
        &self,
        facts: CommittedCheckpointMetadata,
    ) -> Result<CheckpointSnapshot> {
        let bytes = RECORD_BYTES
            .checked_add(std::mem::size_of::<CommittedCheckpointMetadata>())
            .and_then(|bytes| bytes.checked_add(facts.compatibility.numerical_profile.capacity()))
            .ok_or_else(capacity)?;
        let value = Value::Checkpoint(Box::new(facts));
        let mut records = self.lock();
        let id = self.insert(&mut records, value, bytes)?;
        let reference = CheckpointRef {
            service_id: self.service_id,
            id,
        };
        Ok(CheckpointSnapshot {
            reference,
            metadata: metadata(&records, reference)?.clone(),
        })
    }

    pub(crate) fn checkpoint(&self, reference: CheckpointRef) -> Result<CheckpointSnapshot> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        Ok(CheckpointSnapshot {
            reference,
            metadata: metadata(&records, reference)?.clone(),
        })
    }

    pub(crate) fn checkpoints(&self) -> Result<Vec<CheckpointSnapshot>> {
        let records = self.lock();
        require_records_open(&records)?;
        let mut snapshots: Vec<_> = records
            .entries
            .iter()
            .filter_map(|entry| {
                let Value::Checkpoint(metadata) = &entry.value else {
                    return None;
                };
                Some(CheckpointSnapshot {
                    reference: CheckpointRef {
                        service_id: self.service_id,
                        id: entry.id,
                    },
                    metadata: (**metadata).clone(),
                })
            })
            .collect();
        snapshots.sort_unstable_by_key(|snapshot| snapshot.reference.id);
        Ok(snapshots)
    }

    pub(crate) fn remove_checkpoint(&self, reference: CheckpointRef) -> Result<()> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        metadata(&records, reference)?;
        let index = records
            .entries
            .iter()
            .position(|entry| entry.id == reference.id)
            .expect("checkpoint checked under the same lock");
        let removed = records.entries.swap_remove(index);
        records.bytes -= removed.bytes;
        drop(records);
        drop(removed);
        Ok(())
    }
}

fn metadata(records: &Records, reference: CheckpointRef) -> Result<&CommittedCheckpointMetadata> {
    require_records_open(records)?;
    let entry = records
        .entries
        .iter()
        .find(|entry| entry.id == reference.id)
        .ok_or_else(|| missing(records, reference.id))?;
    match &entry.value {
        Value::Checkpoint(metadata) => Ok(metadata),
        _ => Err(wrong_kind()),
    }
}
