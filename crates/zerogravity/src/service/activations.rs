//! Durable activation facts; never restored native task or device owners.
use super::{OperationId, Result};
use crate::{
    authoring::StoreId,
    client::{TaskBindingReference, TaskBindingSnapshot, TaskReference},
    runtime::text::ServiceError,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ActivationRef {
    pub store_id: StoreId,
    pub id: u64,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ActivationIntent {
    Activate {
        name: String,
        task: TaskReference,
        expected_generation: u64,
    },
    Deactivate(TaskBindingReference),
}
impl ActivationIntent {
    pub(crate) fn service_id(&self) -> u64 {
        match self {
            Self::Activate { task, .. } => task.service_id,
            Self::Deactivate(reference) => reference.service_id,
        }
    }
    fn binding(&self) -> (&str, u64, Option<TaskReference>) {
        match self {
            Self::Activate {
                name,
                task,
                expected_generation,
            } => (name, *expected_generation, Some(*task)),
            Self::Deactivate(reference) => (&reference.name, reference.generation, None),
        }
    }
    pub(crate) fn validate(&self) -> Result<()> {
        let (name, generation, task) = self.binding();
        super::tasks::validate_binding_name(name)?;
        let valid = self.service_id() != 0
            && generation.checked_add(1).is_some()
            && task.is_none_or(|task| {
                task.preparation_id != 0
                    && task.revision.service_id == task.service_id
                    && task.revision.id != 0
            });
        if valid { Ok(()) } else { Err(invalid()) }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ActivationFailure {
    Cancelled,
    ActivationRefused,
    PublicationFailed,
    ManagementUnavailable,
    Panicked,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ActivationState {
    Accepted,
    Started,
    Published(TaskBindingSnapshot),
    Failed(ActivationFailure),
    Interrupted,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ActivationRecord {
    pub reference: ActivationRef,
    pub operation: OperationId,
    pub intent: ActivationIntent,
    pub state: ActivationState,
}
impl ActivationRecord {
    pub(crate) fn validate(&self) -> Result<()> {
        self.intent.validate()?;
        let mut valid = self.reference.store_id != [0; 16]
            && self.reference.id != 0
            && self.operation.service_id() == self.intent.service_id()
            && self.operation.sequence() != 0;
        if let ActivationState::Published(snapshot) = &self.state {
            let (name, generation, task) = self.intent.binding();
            valid &= snapshot.reference.service_id == self.operation.service_id()
                && snapshot.reference.name == name
                && Some(snapshot.reference.generation) == generation.checked_add(1)
                && snapshot.task == task;
        }
        if valid { Ok(()) } else { Err(invalid()) }
    }
}
fn invalid() -> crate::control::ControlError {
    ServiceError::new(
        409,
        "invalid_activation_record",
        "durable activation identity is inconsistent",
    )
    .into()
}
/// Historical publication records its original epoch; no current owner is implied.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ActivationStatus {
    Accepted,
    Started,
    Published(TaskBindingSnapshot),
    Failed(ActivationFailure),
    Interrupted,
    CompletionUnknown,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ActivationSnapshot {
    pub reference: ActivationRef,
    pub state: ActivationStatus,
    pub current_operation: Option<OperationId>,
    pub current_binding: Option<TaskBindingReference>,
}
