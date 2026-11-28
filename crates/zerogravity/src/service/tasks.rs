//! Bounded ephemeral retention of original prepared plans, without Client cycles.
use super::Result;
use crate::{
    authoring::AuthoringLimits,
    client::{TaskReference, TaskSnapshot},
    pipelines::PreparedLanguagePipeline,
    runtime::text::ServiceError,
};
use std::{
    mem::size_of,
    sync::{Arc, Mutex},
};

pub(crate) struct PreparedTask {
    pub(crate) plan: PreparedLanguagePipeline,
    pub(crate) snapshot: TaskSnapshot,
}
struct Entry {
    task: Arc<PreparedTask>,
    bytes: usize,
}
struct Records {
    entries: Vec<Entry>,
    bytes: usize,
}
pub(crate) struct PreparedTasks {
    limits: AuthoringLimits,
    records: Mutex<Records>,
}
impl PreparedTasks {
    pub(crate) fn new(limits: AuthoringLimits) -> Self {
        Self {
            limits,
            records: Mutex::new(Records {
                entries: Vec::new(),
                bytes: 0,
            }),
        }
    }
    pub(crate) fn limits(&self) -> AuthoringLimits {
        self.limits
    }
    /// Known snapshot/control bytes only; the original plan retains its own charge.
    pub(crate) fn insert(&self, task: PreparedTask) -> Result<Arc<PreparedTask>> {
        let bytes = size_of::<PreparedTask>()
            .saturating_add(size_of::<Entry>() + 2 * size_of::<usize>())
            .saturating_add(task.snapshot.name.capacity())
            .saturating_add(
                task.snapshot
                    .stages
                    .capacity()
                    .saturating_mul(size_of::<crate::client::TaskStageSnapshot>()),
            )
            .saturating_add(
                task.snapshot
                    .stages
                    .iter()
                    .map(|stage| {
                        stage
                            .id
                            .capacity()
                            .saturating_add(stage.model.alias.capacity())
                    })
                    .sum::<usize>(),
            );
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if records.entries.len() >= self.limits.max_count
            || records.bytes.saturating_add(bytes) > self.limits.max_bytes
        {
            return Err(ServiceError::new(
                429,
                "prepared_task_retention_full",
                "prepared task retention is at capacity",
            )
            .into());
        }
        let task = Arc::new(task);
        records.entries.push(Entry {
            task: Arc::clone(&task),
            bytes,
        });
        records.bytes = records.bytes.saturating_add(bytes);
        Ok(task)
    }
    pub(crate) fn list(&self) -> Vec<TaskSnapshot> {
        self.records
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .entries
            .iter()
            .map(|entry| entry.task.snapshot.clone())
            .collect()
    }
    pub(crate) fn get(&self, reference: TaskReference) -> Result<Arc<PreparedTask>> {
        self.records
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .entries
            .iter()
            .find(|entry| entry.task.snapshot.reference == reference)
            .map(|entry| Arc::clone(&entry.task))
            .ok_or_else(missing)
    }
    pub(crate) fn remove(&self, reference: TaskReference) -> Result<()> {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let index = records
            .entries
            .iter()
            .position(|entry| entry.task.snapshot.reference == reference)
            .ok_or_else(missing)?;
        let entry = records.entries.remove(index);
        records.bytes = records.bytes.saturating_sub(entry.bytes);
        Ok(())
    }
    pub(crate) fn clear(&self) {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        records.entries.clear();
        records.bytes = 0;
    }
}
fn missing() -> crate::control::ControlError {
    ServiceError::new(
        410,
        "prepared_task_unavailable",
        "prepared task is no longer retained by this Service",
    )
    .into()
}
