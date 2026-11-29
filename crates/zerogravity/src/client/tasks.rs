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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TaskReference {
    pub service_id: u64,
    pub preparation_id: u64,
    pub revision: RevisionRef,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TaskStageSnapshot {
    pub id: String,
    pub model: ModelReference,
}
/// Bounded public preparation facts, without raw source paths or inputs.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TaskSnapshot {
    pub reference: TaskReference,
    pub name: String,
    pub stages: Vec<TaskStageSnapshot>,
}

/// Exact future-request binding generation in one Service.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TaskBindingReference {
    pub service_id: u64,
    pub name: String,
    pub generation: u64,
}
/// Generation zero is an unpublished name. Deactivation retains a tombstone;
/// no binding snapshot grants model or compute admission.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TaskBindingSnapshot {
    pub reference: TaskBindingReference,
    pub task: Option<TaskReference>,
}

/// Original prepared serial plan; registration lifetime remains engine-owned.
#[derive(Clone)]
pub struct TaskHandle {
    pub(crate) client: Client,
    pub(crate) data: Arc<PreparedTask>,
    binding: Option<TaskBindingReference>,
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
    /// Present only for a view selected through an exact live binding.
    pub fn binding_reference(&self) -> Option<&TaskBindingReference> {
        self.binding.as_ref()
    }
    pub(crate) fn require_current(&self) -> Result<()> {
        self.client.shared.require_open()?;
        if let Some(reference) = &self.binding {
            self.client
                .shared
                .tasks
                .with_binding(reference, self.reference(), || Ok(()))?;
        }
        for stage in &self.data.snapshot.stages {
            self.client.model(stage.model.clone())?;
        }
        Ok(())
    }
    pub(crate) fn submit(
        &self,
        input: &str,
        controls: crate::run::TextControls,
    ) -> std::result::Result<Box<dyn crate::run::OutputStream>, ServiceError> {
        self.require_current()
            .map_err(crate::control::ControlError::into_service)?;
        let submit = || {
            self.client
                .shared
                .runtime
                .submit_task(crate::run::TextTask {
                    target: crate::run::TaskTarget::Pipeline(&self.data.plan),
                    input,
                    controls,
                })
                .map_err(crate::control::ControlError::Service)
        };
        // Serialize binding selection with original whole-composition admission.
        // Runtime never calls back into this Service registry while submitting.
        match &self.binding {
            Some(reference) => {
                self.client
                    .shared
                    .tasks
                    .with_binding(reference, self.reference(), submit)
            }
            None => submit(),
        }
        .map_err(crate::control::ControlError::into_service)
    }
}

impl Client {
    /// Bounded live bindings, including deactivated generations.
    pub fn task_bindings(&self) -> Result<Vec<TaskBindingSnapshot>> {
        self.shared.require_open()?;
        Ok(self.shared.tasks.bindings())
    }
    /// Observe a name without creating it. An absent name has generation zero.
    pub fn task_binding(&self, name: &str) -> Result<TaskBindingSnapshot> {
        self.shared.require_open()?;
        self.shared.tasks.snapshot(self.shared.id, name)
    }
    /// Select an exact generation. Its run builder rechecks at original admission.
    pub fn bound_task(&self, reference: TaskBindingReference) -> Result<TaskHandle> {
        self.shared.require_open()?;
        self.require_binding_service(&reference)?;
        let data = self.shared.tasks.bound(&reference)?;
        let task = TaskHandle {
            client: self.clone(),
            data,
            binding: Some(reference),
        };
        task.require_current()?;
        Ok(task)
    }
    /// Publish an existing retained preparation for future requests only.
    /// Prepared plans retain metadata; original per-request admission pins models.
    pub fn activate_task(
        &self,
        name: impl Into<String>,
        task: TaskReference,
        expected_generation: u64,
    ) -> Operation<TaskBindingSnapshot> {
        let name = name.into();
        let client = self.clone();
        self.shared.submit_recorded(
            OperationKind::ActivateTask,
            move |_, cancel| {
                if cancel.load(Ordering::Acquire) {
                    return Err(ServiceError::new(
                        499,
                        "cancelled",
                        "task activation was cancelled",
                    )
                    .into());
                }
                client.task(task)?;
                client
                    .shared
                    .tasks
                    .activate(&name, task, expected_generation, None)
            },
            |snapshot| RetainedValue::TaskBinding(snapshot.clone()),
        )
    }
    /// Retire future binding admission; admitted requests retain their composition.
    pub fn deactivate_task(
        &self,
        reference: TaskBindingReference,
    ) -> Operation<TaskBindingSnapshot> {
        let client = self.clone();
        self.shared.submit_recorded(
            OperationKind::DeactivateTask,
            move |_, cancel| {
                client.require_binding_service(&reference)?;
                if cancel.load(Ordering::Acquire) {
                    return Err(ServiceError::new(
                        499,
                        "cancelled",
                        "task deactivation was cancelled",
                    )
                    .into());
                }
                client.shared.tasks.deactivate(reference, None)
            },
            |snapshot| RetainedValue::TaskBinding(snapshot.clone()),
        )
    }
    pub(crate) fn require_binding_service(&self, reference: &TaskBindingReference) -> Result<()> {
        if reference.service_id != self.shared.id {
            return Err(ServiceError::new(
                409,
                "wrong_service",
                "task binding belongs to another Service",
            )
            .into());
        }
        Ok(())
    }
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
            binding: None,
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
                Ok(TaskHandle {
                    client,
                    data,
                    binding: None,
                })
            },
            |task| RetainedValue::Task(task.data.snapshot.clone()),
        )
    }
}
