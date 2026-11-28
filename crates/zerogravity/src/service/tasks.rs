//! Bounded original preparations and future-request bindings, without Client cycles.
use super::{Result, activations::ActivationRef};
use crate::{
    authoring::AuthoringLimits,
    client::{TaskBindingReference, TaskBindingSnapshot, TaskReference, TaskSnapshot},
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
struct Publication {
    reference: ActivationRef,
    snapshot: TaskBindingSnapshot,
    bytes: usize,
}
#[derive(Default)]
struct Records {
    entries: Vec<Entry>,
    bindings: Vec<TaskBindingSnapshot>,
    publications: Vec<Publication>,
    bytes: usize,
}
impl Records {
    fn count(&self) -> usize {
        self.entries
            .len()
            .saturating_add(self.bindings.len())
            .saturating_add(self.publications.len())
    }
    fn binding(&self, name: &str) -> Option<&TaskBindingSnapshot> {
        self.bindings
            .iter()
            .find(|binding| binding.reference.name == name)
    }
    fn require_binding(&self, reference: &TaskBindingReference) -> Result<TaskReference> {
        self.binding(&reference.name)
            .filter(|binding| binding.reference == *reference)
            .and_then(|binding| binding.task)
            .ok_or_else(stale_binding)
    }
    fn publication(&self, reference: ActivationRef) -> Option<&TaskBindingSnapshot> {
        self.publications
            .iter()
            .find(|publication| publication.reference == reference)
            .map(|publication| &publication.snapshot)
    }
    fn publish(
        &mut self,
        limits: AuthoringLimits,
        service_id: u64,
        name: &str,
        task: Option<TaskReference>,
        expected_generation: u64,
        publication: Option<ActivationRef>,
    ) -> Result<TaskBindingSnapshot> {
        validate_binding_name(name)?;
        let generation = expected_generation.checked_add(1).ok_or_else(|| {
            ServiceError::new(
                409,
                "task_binding_generation_exhausted",
                "task binding generation exhausted",
            )
        })?;
        if let Some(prior) = publication.and_then(|reference| self.publication(reference)) {
            if prior.reference.service_id != service_id
                || prior.reference.name != name
                || prior.reference.generation != generation
                || prior.task != task
            {
                return Err(ServiceError::new(
                    409,
                    "activation_publication_conflict",
                    "activation publication identity has another intent",
                )
                .into());
            }
            return Ok(prior.clone());
        }
        let index = self
            .bindings
            .iter()
            .position(|binding| binding.reference.name == name);
        if index.is_some_and(|index| self.bindings[index].reference.service_id != service_id) {
            return Err(ServiceError::new(
                409,
                "wrong_service",
                "task binding belongs to another Service",
            )
            .into());
        }
        let current = index.map_or(0, |index| self.bindings[index].reference.generation);
        if current != expected_generation {
            return Err(stale_binding());
        }
        if index.is_none() && task.is_none() {
            return Err(stale_binding());
        }
        let binding_bytes = if index.is_none() {
            size_of::<TaskBindingSnapshot>()
                .saturating_add(2 * size_of::<usize>())
                .saturating_add(name.len())
        } else {
            0
        };
        let publication_bytes = if publication.is_some() {
            size_of::<Publication>()
                .saturating_add(2 * size_of::<usize>())
                .saturating_add(name.len())
        } else {
            0
        };
        let added = usize::from(index.is_none()).saturating_add(usize::from(publication.is_some()));
        let bytes = binding_bytes.saturating_add(publication_bytes);
        if self.count().saturating_add(added) > limits.max_count
            || self.bytes.saturating_add(bytes) > limits.max_bytes
        {
            return Err(ServiceError::new(
                429,
                "task_binding_retention_full",
                "task binding retention is at capacity",
            )
            .into());
        }
        let snapshot = TaskBindingSnapshot {
            reference: TaskBindingReference {
                service_id,
                name: name.into(),
                generation,
            },
            task,
        };
        // Reserve all retained bookkeeping before changing the binding.
        if index.is_none() {
            self.bindings
                .try_reserve(1)
                .map_err(|_| binding_capacity())?;
        }
        if publication.is_some() {
            self.publications
                .try_reserve(1)
                .map_err(|_| binding_capacity())?;
        }
        let binding_snapshot = snapshot.clone();
        let publication = publication.map(|reference| Publication {
            reference,
            snapshot: snapshot.clone(),
            bytes: publication_bytes,
        });
        // No allocation or callbacks between binding publication and its receipt.
        match index {
            Some(index) => self.bindings[index] = binding_snapshot,
            None => self.bindings.push(binding_snapshot),
        }
        if let Some(publication) = publication {
            self.publications.push(publication);
        }
        self.bytes = self.bytes.saturating_add(bytes);
        Ok(snapshot)
    }
}
pub(crate) struct PreparedTasks {
    limits: AuthoringLimits,
    records: Mutex<Records>,
}
impl PreparedTasks {
    pub(crate) fn new(limits: AuthoringLimits) -> Self {
        Self {
            limits,
            records: Mutex::new(Records::default()),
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
        if records.count() >= self.limits.max_count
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
    pub(crate) fn bindings(&self) -> Vec<TaskBindingSnapshot> {
        self.records
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .bindings
            .clone()
    }
    pub(crate) fn snapshot(&self, service_id: u64, name: &str) -> Result<TaskBindingSnapshot> {
        validate_binding_name(name)?;
        let records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        Ok(records
            .binding(name)
            .cloned()
            .unwrap_or_else(|| TaskBindingSnapshot {
                reference: TaskBindingReference {
                    service_id,
                    name: name.into(),
                    generation: 0,
                },
                task: None,
            }))
    }
    pub(crate) fn bound(&self, reference: &TaskBindingReference) -> Result<Arc<PreparedTask>> {
        let records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let task = records.require_binding(reference)?;
        records
            .entries
            .iter()
            .find(|entry| entry.task.snapshot.reference == task)
            .map(|entry| Arc::clone(&entry.task))
            .ok_or_else(missing)
    }
    /// Lock order: task records → original runtime admission. Publication never
    /// takes runtime locks while holding records. No lock survives submission.
    pub(crate) fn with_binding<T>(
        &self,
        reference: &TaskBindingReference,
        task: TaskReference,
        submit: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if records.require_binding(reference)? != task {
            return Err(stale_binding());
        }
        let result = submit();
        drop(records);
        result
    }
    pub(crate) fn activate(
        &self,
        name: &str,
        task: TaskReference,
        expected_generation: u64,
        publication: Option<ActivationRef>,
    ) -> Result<TaskBindingSnapshot> {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        // Replay is independent of later preparation/model retirement.
        if publication
            .and_then(|reference| records.publication(reference))
            .is_none()
            && !records
                .entries
                .iter()
                .any(|entry| entry.task.snapshot.reference == task)
        {
            return Err(missing());
        }
        records.publish(
            self.limits,
            task.service_id,
            name,
            Some(task),
            expected_generation,
            publication,
        )
    }
    pub(crate) fn deactivate(
        &self,
        reference: TaskBindingReference,
        publication: Option<ActivationRef>,
    ) -> Result<TaskBindingSnapshot> {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        // A tombstone may be deactivated again only by its current exact reference.
        records.publish(
            self.limits,
            reference.service_id,
            &reference.name,
            None,
            reference.generation,
            publication,
        )
    }
    pub(crate) fn publication(&self, reference: ActivationRef) -> Option<TaskBindingSnapshot> {
        self.records
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .publication(reference)
            .cloned()
    }
    pub(crate) fn forget_publication(&self, reference: ActivationRef) {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(index) = records
            .publications
            .iter()
            .position(|entry| entry.reference == reference)
        {
            let publication = records.publications.remove(index);
            records.bytes = records.bytes.saturating_sub(publication.bytes);
        }
    }
    pub(crate) fn remove(&self, reference: TaskReference) -> Result<()> {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if records
            .bindings
            .iter()
            .any(|binding| binding.task == Some(reference))
        {
            return Err(ServiceError::new(
                409,
                "active_task_binding",
                "deactivate or replace task bindings before forgetting their preparation",
            )
            .into());
        }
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
        *self
            .records
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = Records::default();
    }
}
pub(crate) fn validate_binding_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.len() > 256
        || name.trim() != name
        || name.chars().any(char::is_control)
    {
        return Err(ServiceError::new(
            400,
            "invalid_task_binding_name",
            "task binding names require 1–256 bytes without control or surrounding whitespace",
        )
        .into());
    }
    Ok(())
}
fn binding_capacity() -> crate::control::ControlError {
    ServiceError::new(
        429,
        "task_binding_retention_full",
        "task binding retention is at capacity",
    )
    .into()
}
fn stale_binding() -> crate::control::ControlError {
    ServiceError::new(
        409,
        "stale_task_binding",
        "task binding generation is no longer current",
    )
    .into()
}
fn missing() -> crate::control::ControlError {
    ServiceError::new(
        410,
        "prepared_task_unavailable",
        "prepared task is no longer retained by this Service",
    )
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::RevisionRef;

    fn task(id: u64) -> TaskReference {
        TaskReference {
            service_id: 7,
            preparation_id: id,
            revision: RevisionRef { service_id: 7, id },
        }
    }
    fn limits(count: usize) -> AuthoringLimits {
        AuthoringLimits {
            max_count: count,
            max_bytes: 65536,
        }
    }
    #[test]
    fn generation_tombstone_and_failed_publication_preserve_current_binding() {
        let mut records = Records::default();
        let first = records
            .publish(limits(2), 7, "assistant", Some(task(1)), 0, None)
            .unwrap();
        assert_eq!(records.require_binding(&first.reference).unwrap(), task(1));
        let stale = records
            .publish(limits(2), 7, "assistant", Some(task(2)), 0, None)
            .unwrap_err();
        assert_eq!(stale.into_service().code, "stale_task_binding");
        assert_eq!(records.binding("assistant"), Some(&first));
        let removed = records
            .publish(limits(2), 7, "assistant", None, 1, None)
            .unwrap();
        assert_eq!(removed.reference.generation, 2);
        assert!(records.require_binding(&first.reference).is_err());
        assert!(
            records
                .publish(limits(2), 7, "assistant", Some(task(1)), 0, None)
                .is_err()
        );
        let replacement = records
            .publish(limits(2), 7, "assistant", Some(task(2)), 2, None)
            .unwrap();
        assert_eq!(replacement.reference.generation, 3);
        assert_eq!(
            records.require_binding(&replacement.reference).unwrap(),
            task(2)
        );
    }
    #[test]
    fn publication_receipt_is_reserved_before_mutation_and_replays_original_generation() {
        let mut records = Records::default();
        let token = ActivationRef {
            store_id: [3; 16],
            id: 1,
        };
        let first = records
            .publish(limits(1), 7, "assistant", Some(task(1)), 0, None)
            .unwrap();
        let failure = records
            .publish(limits(1), 7, "assistant", Some(task(2)), 1, Some(token))
            .unwrap_err();
        assert_eq!(failure.into_service().code, "task_binding_retention_full");
        assert_eq!(records.binding("assistant"), Some(&first));
        let published = records
            .publish(limits(2), 7, "assistant", Some(task(2)), 1, Some(token))
            .unwrap();
        let latest = records
            .publish(limits(2), 7, "assistant", Some(task(3)), 2, None)
            .unwrap();
        let replay = records
            .publish(limits(2), 7, "assistant", Some(task(2)), 1, Some(token))
            .unwrap();
        assert_eq!(replay, published);
        assert_eq!(records.binding("assistant"), Some(&latest));
        assert!(
            records
                .publish(limits(2), 7, "assistant", Some(task(3)), 1, Some(token))
                .is_err()
        );
    }
    #[test]
    fn binding_bounds_overflow_and_receipt_release() {
        let registry = PreparedTasks::new(limits(2));
        let oversized = "x".repeat(257);
        for name in ["", " leading", "trailing ", "bad\nname", &oversized] {
            assert_eq!(
                registry.snapshot(7, name).unwrap_err().into_service().code,
                "invalid_task_binding_name"
            );
        }
        let empty = registry.snapshot(7, "assistant").unwrap();
        assert_eq!(empty.reference.generation, 0);
        assert_eq!(empty.task, None);
        let token = ActivationRef {
            store_id: [9; 16],
            id: 1,
        };
        {
            let mut records = registry.records.lock().unwrap();
            records
                .publish(limits(2), 7, "assistant", Some(task(1)), 0, Some(token))
                .unwrap();
            let current = records.binding("assistant").cloned();
            assert!(
                records
                    .publish(limits(2), 7, "assistant", Some(task(2)), u64::MAX, None)
                    .is_err()
            );
            assert_eq!(records.binding("assistant"), current.as_ref());
        }
        assert!(registry.publication(token).is_some());
        registry.forget_publication(token);
        let records = registry.records.lock().unwrap();
        assert!(records.publications.is_empty());
        assert_eq!(records.count(), 1);
        assert!(records.bytes < size_of::<Publication>() + size_of::<TaskBindingSnapshot>() + 64);
    }
    #[test]
    fn binding_admission_holds_publication_lock_and_stale_work_never_submits() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        };
        let registry = PreparedTasks::new(limits(1));
        let first = registry
            .records
            .lock()
            .unwrap()
            .publish(limits(1), 7, "assistant", Some(task(1)), 0, None)
            .unwrap();
        let (selected_tx, selected_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let registry = &registry;
            let reference = &first.reference;
            let submission = scope.spawn(move || {
                registry.with_binding(reference, task(1), || {
                    selected_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Ok(())
                })
            });
            selected_rx.recv().unwrap();
            assert!(registry.records.try_lock().is_err());
            release_tx.send(()).unwrap();
            submission.join().unwrap().unwrap();
        });
        registry.deactivate(first.reference.clone(), None).unwrap();
        let submitted = AtomicBool::new(false);
        let refusal = registry
            .with_binding(&first.reference, task(1), || {
                submitted.store(true, Ordering::Relaxed);
                Ok(())
            })
            .unwrap_err();
        assert_eq!(refusal.into_service().code, "stale_task_binding");
        assert!(!submitted.load(Ordering::Relaxed));
    }
    #[cfg(unix)]
    #[test]
    fn reconcile_lost_terminal_preserves_original_receipt_and_superseding_binding() {
        use crate::service::{ActivationIntent, ActivationState, ActivationStatus, Service};
        let path = std::env::temp_dir().join(format!(
            "zg-activation-reconcile-{}-{}",
            std::process::id(),
            crate::operational::now_ms()
        ));
        std::fs::create_dir(&path).unwrap();
        let file = path.join("commands.json");
        let service = Service::builder()
            .recipe_store(file.clone(), Default::default())
            .build_blocking()
            .unwrap();
        let client = service.client();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let epoch = client.shared.id;
            let task = TaskReference {
                service_id: epoch,
                preparation_id: 1,
                revision: RevisionRef {
                    service_id: epoch,
                    id: 1,
                },
            };
            let operation = serde_json::from_value(serde_json::json!({
                "service": epoch, "sequence": 1,
            }))
            .unwrap();
            let store = client.shared.recipes.as_ref().unwrap();
            let (record, _) = store
                .accept_activation(
                    "service",
                    "first",
                    ActivationIntent::Activate {
                        name: "assistant".into(),
                        task,
                        expected_generation: 0,
                    },
                    || Ok((operation, ())),
                )
                .unwrap();
            assert!(store.start_activation(record.reference, operation).unwrap());
            let published = client
                .shared
                .tasks
                .records
                .lock()
                .unwrap()
                .publish(
                    limits(4),
                    epoch,
                    "assistant",
                    Some(task),
                    0,
                    Some(record.reference),
                )
                .unwrap();
            let superseding = client
                .shared
                .tasks
                .deactivate(published.reference.clone(), None)
                .unwrap();
            let hidden = path.join("commands.hidden");
            std::fs::rename(&file, &hidden).unwrap();
            let unavailable = client.reconcile_activation(record.reference).unwrap_err();
            assert_eq!(unavailable.into_service().code, "recipe_store_unavailable");
            assert_eq!(
                client.shared.tasks.publication(record.reference),
                Some(published.clone())
            );
            std::fs::rename(&hidden, &file).unwrap();
            let reconciled = client.reconcile_activation(record.reference).unwrap();
            assert_eq!(
                reconciled.state,
                ActivationStatus::Published(published.clone())
            );
            assert!(reconciled.current_binding.is_none());
            assert_eq!(
                store.activation_get(record.reference).unwrap().state,
                ActivationState::Published(published)
            );
            assert!(client.shared.tasks.publication(record.reference).is_none());
            assert_eq!(client.task_binding("assistant").unwrap(), superseding);
            assert_eq!(
                client.reconcile_activation(record.reference).unwrap(),
                reconciled
            );
            assert!(client.tasks().unwrap().is_empty());
        }));
        service.shutdown_blocking().unwrap();
        std::fs::remove_dir_all(path).unwrap();
        if let Err(panic) = result {
            std::panic::resume_unwind(panic);
        }
    }
}
