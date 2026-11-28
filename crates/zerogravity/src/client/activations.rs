//! Explicit durable publication over the original prepared-task binding registry.
use super::{Client, TaskBindingReference, TaskReference};
use crate::{
    authoring::RecipeStore,
    runtime::text::ServiceError,
    service::{
        ActivationFailure, ActivationIntent, ActivationRef, ActivationSnapshot, ActivationState,
        ActivationStatus, OperationKind, Result, RetainedValue, activations::ActivationRecord,
    },
};
use std::sync::atomic::Ordering;

impl Client {
    pub fn activate_task_keyed(
        &self,
        key: &str,
        name: &str,
        task: TaskReference,
        expected_generation: u64,
    ) -> Result<ActivationSnapshot> {
        self.activate_task_keyed_in("service", key, name, task, expected_generation)
    }
    pub fn activate_task_keyed_in(
        &self,
        scope: &str,
        key: &str,
        name: &str,
        task: TaskReference,
        expected_generation: u64,
    ) -> Result<ActivationSnapshot> {
        self.activation_keyed(
            scope,
            key,
            ActivationIntent::Activate {
                name: name.into(),
                task,
                expected_generation,
            },
        )
    }
    pub fn deactivate_task_keyed(
        &self,
        key: &str,
        reference: TaskBindingReference,
    ) -> Result<ActivationSnapshot> {
        self.deactivate_task_keyed_in("service", key, reference)
    }
    pub fn deactivate_task_keyed_in(
        &self,
        scope: &str,
        key: &str,
        reference: TaskBindingReference,
    ) -> Result<ActivationSnapshot> {
        self.activation_keyed(scope, key, ActivationIntent::Deactivate(reference))
    }
    fn activation_keyed(
        &self,
        scope: &str,
        key: &str,
        intent: ActivationIntent,
    ) -> Result<ActivationSnapshot> {
        let store = self.activation_store()?;
        let (record, pending) = store.accept_activation(scope, key, intent.clone(), || {
            if intent.service_id() != self.shared.id {
                return Err(ServiceError::new(
                    409,
                    "wrong_service",
                    "activation belongs to another Service",
                )
                .into());
            }
            if let ActivationIntent::Activate { task, .. } = &intent {
                self.task(*task)?;
            }
            let kind = match intent {
                ActivationIntent::Activate { .. } => OperationKind::ActivateTask,
                ActivationIntent::Deactivate(_) => OperationKind::DeactivateTask,
            };
            let reservation = self.shared.reserve_recorded(kind)?;
            Ok((reservation.id(), reservation))
        })?;
        if let Some(reservation) = pending {
            let client = self.clone();
            let reference = record.reference;
            let operation = record.operation;
            let dispatched = reservation.submit(move |_runtime, cancel| {
                let store = client.shared.recipes.as_ref().expect("accepted durable store");
                if !store.start_activation(reference, operation)? {
                    return Err(ServiceError::new(409, "activation_interrupted", "activation was interrupted before publication").into());
                }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if cancel.load(Ordering::Acquire) {
                        return Err(ServiceError::new(499, "cancelled", "task activation was cancelled").into());
                    }
                    match intent {
                        ActivationIntent::Activate { name, task, expected_generation } => {
                            client.task(task)?;
                            client.shared.tasks.activate(&name, task, expected_generation, Some(reference))
                        }
                        ActivationIntent::Deactivate(binding) => client.shared.tasks.deactivate(binding, Some(reference)),
                    }
                }));
                let (result, failure) = match result {
                    Ok(result) => {
                        let cancelled = result.as_ref().err().is_some_and(|error: &crate::control::ControlError| matches!(error.original(), crate::control::ControlError::Service(error) if error.status == 499));
                        (result, if cancelled { ActivationFailure::Cancelled } else { ActivationFailure::ActivationRefused })
                    }
                    Err(_) => (Err(ServiceError::new(500, "activation_panicked", "native activation panicked").into()), ActivationFailure::Panicked),
                };
                // The original publication remains authoritative even if later
                // bookkeeping panicked or returned an error.
                let result = client.shared.tasks.publication(reference).map(Ok).unwrap_or(result);
                let terminal = match &result { Ok(snapshot) => ActivationState::Published(snapshot.clone()), Err(_) => ActivationState::Failed(failure) };
                if let Err(publication) = store.finish_activation(reference, operation, terminal) {
                    if result.is_ok() { return Err(publication); }
                    log_publication_failure(&client, operation, &publication);
                } else if result.is_ok() {
                    client.shared.tasks.forget_publication(reference);
                }
                result
            }, |snapshot| RetainedValue::TaskBinding(snapshot.clone()));
            match dispatched {
                Ok(observer) => drop(observer),
                Err(error) => {
                    if let Err(publication) = store.finish_activation(
                        reference,
                        operation,
                        ActivationState::Failed(ActivationFailure::ManagementUnavailable),
                    ) {
                        log_publication_failure(self, operation, &publication);
                    }
                    return Err(error);
                }
            }
        }
        // A retry repairs a lost terminal publication from its original live receipt.
        self.reconcile_activation(record.reference)
    }
    pub fn activations(&self) -> Result<Vec<ActivationSnapshot>> {
        Ok(self
            .activation_store()?
            .activations()?
            .into_iter()
            .map(|record| self.activation_snapshot(record))
            .collect())
    }
    pub fn activation(&self, reference: ActivationRef) -> Result<ActivationSnapshot> {
        let record = self.activation_store()?.activation_get(reference)?;
        Ok(self.activation_snapshot(record))
    }
    pub fn activation_command(&self, key: &str) -> Result<ActivationSnapshot> {
        self.activation_command_in("service", key)
    }
    pub fn activation_command_in(&self, scope: &str, key: &str) -> Result<ActivationSnapshot> {
        let record = self.activation_store()?.activation_lookup(scope, key)?;
        Ok(self.activation_snapshot(record))
    }
    /// Recover only an original current-epoch receipt. Unstarted historical intents
    /// may be interrupted; started historical work never authorizes republication.
    pub fn reconcile_activation(&self, reference: ActivationRef) -> Result<ActivationSnapshot> {
        let store = self.activation_store()?;
        let mut record = store.activation_get(reference)?;
        if matches!(record.state, ActivationState::Published(_))
            && record.operation.service_id() == self.shared.id
        {
            self.shared.tasks.forget_publication(reference);
        }
        if matches!(record.state, ActivationState::Started)
            && record.operation.service_id() == self.shared.id
            && let Some(snapshot) = self.shared.tasks.publication(reference)
        {
            record = store.finish_activation(
                reference,
                record.operation,
                ActivationState::Published(snapshot),
            )?;
            self.shared.tasks.forget_publication(reference);
        } else if matches!(record.state, ActivationState::Accepted) {
            let active = record.operation.service_id() == self.shared.id
                && self
                    .shared
                    .operations
                    .get(record.operation)
                    .ok()
                    .is_some_and(|operation| {
                        matches!(
                            operation.state,
                            crate::service::OperationState::Queued
                                | crate::service::OperationState::Running
                        )
                    });
            if !active {
                record = store.interrupt_activation(reference)?;
            }
        }
        Ok(self.activation_snapshot(record))
    }
    fn activation_store(&self) -> Result<&RecipeStore> {
        self.shared.require_open()?;
        self.shared.recipes.as_ref().ok_or_else(|| {
            ServiceError::new(
                503,
                "recipe_store_unconfigured",
                "no durable recipe store is configured",
            )
            .into()
        })
    }
    fn activation_snapshot(&self, record: ActivationRecord) -> ActivationSnapshot {
        let current = record.operation.service_id() == self.shared.id;
        let live = current
            .then(|| self.shared.operations.get(record.operation).ok())
            .flatten();
        let active = live.as_ref().is_some_and(|operation| {
            matches!(
                operation.state,
                crate::service::OperationState::Queued | crate::service::OperationState::Running
            )
        });
        let current_operation = live.map(|_| record.operation);
        let current_binding = match &record.state {
            ActivationState::Published(snapshot) if current => self
                .shared
                .tasks
                .snapshot(self.shared.id, &snapshot.reference.name)
                .ok()
                .filter(|live| live == snapshot)
                .map(|live| live.reference),
            _ => None,
        };
        let state = match record.state {
            ActivationState::Accepted if active => ActivationStatus::Accepted,
            ActivationState::Started if active => ActivationStatus::Started,
            ActivationState::Accepted | ActivationState::Started => {
                ActivationStatus::CompletionUnknown
            }
            ActivationState::Published(snapshot) => ActivationStatus::Published(snapshot),
            ActivationState::Failed(failure) => ActivationStatus::Failed(failure),
            ActivationState::Interrupted => ActivationStatus::Interrupted,
        };
        ActivationSnapshot {
            reference: record.reference,
            state,
            current_operation,
            current_binding,
        }
    }
}
fn log_publication_failure(
    client: &Client,
    operation: crate::service::OperationId,
    error: &crate::control::ControlError,
) {
    use crate::operational::{Component, Entry, Level};
    let details = match error.original() {
        crate::control::ControlError::Core(error) => {
            crate::runtime::text::FailureDetails::core(error)
        }
        crate::control::ControlError::Service(error) => error.details(),
        crate::control::ControlError::Shared(_) => unreachable!(),
    };
    let mut entry = Entry::new(
        Level::Error,
        Component::Control,
        format!(
            "service {} operation {}",
            operation.service_id(),
            operation.sequence()
        ),
        "durable activation outcome publication failed",
    );
    entry.details = Some(details);
    client.shared.operational.append(entry);
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::{
        authoring::{RecipeStoreLimits, RevisionRef},
        service::Service,
    };
    #[test]
    fn reopened_activation_facts_never_restore_live_owners_or_republish() {
        let path = std::env::temp_dir().join(format!(
            "zg-activation-restart-{}-{}",
            std::process::id(),
            crate::operational::now_ms()
        ));
        std::fs::create_dir(&path).unwrap();
        let file = path.join("commands.json");
        let service = Service::builder()
            .recipe_store(file.clone(), RecipeStoreLimits::default())
            .build_blocking()
            .unwrap();
        let client = service.client();
        let epoch = client.shared.id;
        let intent = ActivationIntent::Activate {
            name: "review".into(),
            task: TaskReference {
                service_id: epoch,
                preparation_id: 1,
                revision: RevisionRef {
                    service_id: epoch,
                    id: 1,
                },
            },
            expected_generation: 0,
        };
        let store = client.shared.recipes.as_ref().unwrap();
        let mut records = Vec::new();
        for (index, key) in ["accepted", "started", "published"].into_iter().enumerate() {
            let operation = serde_json::from_value(
                serde_json::json!({"service": epoch, "sequence": index + 1}),
            )
            .unwrap();
            let (record, _) = store
                .accept_activation("service", key, intent.clone(), || Ok((operation, ())))
                .unwrap();
            if index != 0 {
                assert!(store.start_activation(record.reference, operation).unwrap());
            }
            if index == 2 {
                let ActivationIntent::Activate { task, .. } = &intent else {
                    unreachable!()
                };
                store
                    .finish_activation(
                        record.reference,
                        operation,
                        ActivationState::Published(crate::client::TaskBindingSnapshot {
                            reference: TaskBindingReference {
                                service_id: epoch,
                                name: "review".into(),
                                generation: 1,
                            },
                            task: Some(*task),
                        }),
                    )
                    .unwrap();
            }
            records.push(record.reference);
        }
        service.shutdown_blocking().unwrap();
        let reopened = Service::builder()
            .recipe_store(file, RecipeStoreLimits::default())
            .build_blocking()
            .unwrap();
        let fresh = reopened.client();
        for reference in &records {
            let snapshot = fresh.activation(*reference).unwrap();
            assert!(snapshot.current_operation.is_none());
            assert!(snapshot.current_binding.is_none());
        }
        assert!(matches!(
            fresh.reconcile_activation(records[0]).unwrap().state,
            ActivationStatus::Interrupted
        ));
        assert!(matches!(
            fresh.reconcile_activation(records[1]).unwrap().state,
            ActivationStatus::CompletionUnknown
        ));
        let historical = fresh.reconcile_activation(records[2]).unwrap();
        assert!(matches!(historical.state, ActivationStatus::Published(_)));
        let ActivationIntent::Activate {
            name,
            task,
            expected_generation,
        } = intent
        else {
            unreachable!()
        };
        assert_eq!(
            fresh
                .activate_task_keyed("published", &name, task, expected_generation)
                .unwrap(),
            historical
        );
        assert_eq!(
            fresh.task_binding("review").unwrap().reference.generation,
            0
        );
        assert!(fresh.tasks().unwrap().is_empty());
        reopened.shutdown_blocking().unwrap();
        std::fs::remove_dir_all(path).unwrap();
    }
}
