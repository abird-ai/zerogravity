//! Exact immutable serial tasks over the original pipeline preparation and requests.
use super::{Client, ModelReference, RunBuilder};
use crate::{
    authoring::{DraftRef, RevisionRef, TaskDefinition, TaskEdit, ValidationReport},
    pipelines::LanguageBinding,
    runtime::text::ServiceError,
    service::tasks::PreparedTask,
    service::{Operation, OperationKind, Result, RetainedValue},
};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// Service-owned ephemeral drafts and immutable recipes; no execution authority.
pub struct Drafts<'a> {
    client: &'a Client,
}
impl Drafts<'_> {
    pub fn create(&self, definition: TaskDefinition) -> Result<DraftRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.create(definition)
    }
    pub fn get(&self, reference: DraftRef) -> Result<Arc<TaskDefinition>> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.get_draft(reference)
    }
    pub fn edit(&self, reference: DraftRef, edits: Vec<TaskEdit>) -> Result<DraftRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.edit(reference, edits)
    }
    pub fn validate(&self, reference: DraftRef) -> Result<ValidationReport> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.validate(reference)
    }
    pub fn freeze(&self, reference: DraftRef) -> Result<RevisionRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.freeze(reference)
    }
    pub fn derive(&self, reference: RevisionRef) -> Result<DraftRef> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.derive(reference)
    }
    pub fn revision(&self, reference: RevisionRef) -> Result<Arc<TaskDefinition>> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.revision(reference)
    }
    pub fn remove(&self, reference: DraftRef) -> Result<()> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.remove_draft(reference)
    }
    pub fn remove_revision(&self, reference: RevisionRef) -> Result<()> {
        self.client.shared.require_open()?;
        self.client.shared.authoring.remove_revision(reference)
    }
}

/// Names one live preparation. Copying it does not retain or recreate an owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TaskReference {
    pub service_id: u64,
    pub preparation_id: u64,
    pub revision: RevisionRef,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TaskStageSnapshot {
    pub id: String,
    pub model: ModelReference,
}
/// Bounded public preparation facts, without raw source paths or inputs.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TaskSnapshot {
    pub reference: TaskReference,
    pub name: String,
    pub stages: Vec<TaskStageSnapshot>,
}

/// Original prepared serial plan; registration lifetime remains engine-owned.
#[derive(Clone)]
pub struct TaskHandle {
    pub(crate) client: Client,
    pub(crate) data: Arc<PreparedTask>,
}
impl TaskHandle {
    pub fn reference(&self) -> TaskReference {
        self.data.snapshot.reference
    }
    pub fn inspect(&self) -> Result<TaskSnapshot> {
        self.require_current()?;
        Ok(self.data.snapshot.clone())
    }
    pub fn run(&self, input: impl Into<String>) -> RunBuilder {
        RunBuilder::task(self.clone(), input.into())
    }
    pub(crate) fn require_current(&self) -> Result<()> {
        self.client.shared.require_open()?;
        for stage in &self.data.snapshot.stages {
            self.client.model(stage.model.clone())?;
        }
        Ok(())
    }
}

impl Client {
    pub fn drafts(&self) -> Drafts<'_> {
        Drafts { client: self }
    }
    /// Cached facts for bounded retained preparations; recovery/submission
    /// rechecks registration liveness.
    pub fn tasks(&self) -> Result<Vec<TaskSnapshot>> {
        self.shared.require_open()?;
        Ok(self.shared.tasks.list())
    }
    /// Recover the original retained preparation; never silently reprepare a recipe.
    pub fn task(&self, reference: TaskReference) -> Result<TaskHandle> {
        self.shared.require_open()?;
        if reference.service_id != self.shared.id {
            return Err(
                ServiceError::new(409, "wrong_service", "task belongs to another Service").into(),
            );
        }
        let data = self.shared.tasks.get(reference)?;
        let task = TaskHandle {
            client: self.clone(),
            data,
        };
        task.require_current()?;
        Ok(task)
    }
    /// Release Service retention. Existing native handles and admitted streams keep
    /// their original plan; future lookups cannot reconstruct it.
    pub fn forget_task(&self, reference: TaskReference) -> Result<()> {
        self.shared.require_open()?;
        if reference.service_id != self.shared.id {
            return Err(
                ServiceError::new(409, "wrong_service", "task belongs to another Service").into(),
            );
        }
        self.shared.tasks.remove(reference)
    }
    /// Bind an exact frozen recipe to current original model registrations.
    pub fn prepare_task(&self, revision: RevisionRef) -> Operation<TaskHandle> {
        let client = self.clone();
        self.shared.submit_recorded(
            OperationKind::PrepareTask,
            move |runtime, cancel| {
                if cancel.load(Ordering::Acquire) {
                    return Err(ServiceError::new(
                        499,
                        "cancelled",
                        "task preparation was cancelled",
                    )
                    .into());
                }
                let definition = client.shared.authoring.revision(revision)?;
                definition.validate(client.shared.id)?;
                let chain = definition.graph.language_chain(&definition.pipeline)?;
                let selected: Vec<_> = definition
                    .bindings
                    .iter()
                    .filter(|binding| {
                        chain
                            .iter()
                            .any(|stage| stage.model.as_deref() == Some(binding.model.as_str()))
                    })
                    .collect();
                let mut owners = Vec::with_capacity(selected.len());
                for binding in &selected {
                    client.model(binding.reference.clone())?;
                    owners.push(runtime.models().resolve(&binding.reference.alias)?);
                }
                let bindings: Vec<_> = selected
                    .iter()
                    .zip(&owners)
                    .map(|(binding, owner)| LanguageBinding {
                        model: &binding.model,
                        alias: &binding.reference.alias,
                        owner,
                    })
                    .collect();
                let prepared =
                    runtime.prepare_pipeline(&definition.graph, &definition.pipeline, &bindings)?;
                let mut stages = Vec::with_capacity(prepared.stages().len());
                for stage in prepared.stages() {
                    let declared_model = chain
                        .iter()
                        .find(|node| node.id == stage.id())
                        .and_then(|node| node.model.as_deref());
                    let reference = selected
                        .iter()
                        .find(|binding| {
                            Some(binding.model.as_str()) == declared_model
                                && binding.reference.alias == stage.alias()
                                && binding.reference.registration_id == stage.registration_id()
                        })
                        .map(|binding| binding.reference.clone())
                        .ok_or_else(|| {
                            ServiceError::new(
                                409,
                                "stale_registration",
                                "task model registration changed during preparation",
                            )
                        })?;
                    stages.push(TaskStageSnapshot {
                        id: stage.id().into(),
                        model: reference,
                    });
                }
                if cancel.load(Ordering::Acquire) {
                    return Err(ServiceError::new(
                        499,
                        "cancelled",
                        "task preparation was cancelled",
                    )
                    .into());
                }
                static NEXT_PREPARATION: AtomicU64 = AtomicU64::new(1);
                let preparation_id = NEXT_PREPARATION
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                    .map_err(|_| {
                        ServiceError::new(
                            500,
                            "preparation_id_exhausted",
                            "task preparation identity exhausted",
                        )
                    })?;
                let snapshot = TaskSnapshot {
                    reference: TaskReference {
                        service_id: client.shared.id,
                        preparation_id,
                        revision,
                    },
                    name: prepared.name().into(),
                    stages,
                };
                let data = client.shared.tasks.insert(PreparedTask {
                    plan: prepared,
                    snapshot,
                })?;
                Ok(TaskHandle { client, data })
            },
            |task| RetainedValue::Task(task.data.snapshot.clone()),
        )
    }
}
