//! Version 1 task-authoring boundary for authenticated adapters.
//! Trusted embedded code grants a service-wide view; requests cannot elevate it.
//! Only SaveTaskRecipe has durable scoped-key replay; other commands are ephemeral.
use super::observations::{
    MAX_OBSERVATION_PAGE, OBSERVATION_CAPACITY, ObservationCursor, ObservationPage,
};
use super::{Client, OperationId, ResourceObservation, ResourceQuery, TaskReference, TaskSnapshot};
use crate::{
    authoring::{
        DraftRef, RecipeRef, RecipeStoreInfo, RevisionRef, TaskDefinition, TaskEdit, TaskRecipe,
        ValidationReport,
    },
    control::ControlError,
    runtime::text::ServiceError,
    service::{CancelStatus, OperationKind, OperationState, RetainedValue, TerminalState},
};
use serde::{Deserialize, Serialize};

/// Service-wide permissions, fixed when the trusted Client creates a view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grants {
    pub observe: bool,
    pub author: bool,
    pub prepare: bool,
    pub private_details: bool,
}

/// No native Client, runtime or execution handle is exposed by this view.
#[derive(Clone)]
pub struct AdapterClient {
    client: Client,
    grants: Grants,
    command_scope: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Durability {
    Ephemeral,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Capabilities {
    pub version: u32,
    pub service_id: u64,
    pub grants: Grants,
    pub durability: Durability,
    pub command_deduplication: bool,
    /// Existing loaded registrations and serial language pipelines only.
    pub task_definition: String,
    /// Drafts/revisions disappear on deletion or Service destruction.
    pub authoring_max_count: usize,
    pub authoring_max_bytes: usize,
    /// Terminal preparations use the original bounded operation registry.
    pub operation_max_count: usize,
    pub operation_max_bytes: usize,
    pub operation_ttl_millis: u64,
    pub prepared_max_count: usize,
    pub prepared_max_bytes: usize,
    pub recipe_store: Option<RecipeStoreInfo>,
    pub durable_commands: Vec<DurableCommand>,
    pub resource_operations: Vec<ResourceOperation>,
    pub resource_max_page: usize,
    pub observations: ObservationCapabilities,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResourceOperation {
    Inspect,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationStream {
    ControlInvalidations,
}
/// Bounded invalidations only; raw capture, execution traces and a complete
/// activity history are outside this observation contract.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationCapabilities {
    pub stream: ObservationStream,
    pub retained_events: usize,
    pub max_page: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DurableCommand {
    SaveTaskRecipe,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Query {
    ResourceInspection {
        query: ResourceQuery,
    },
    ObservationStart,
    Observations {
        cursor: ObservationCursor,
        limit: usize,
    },
    Capabilities,
    Draft {
        reference: DraftRef,
    },
    Revision {
        reference: RevisionRef,
    },
    ValidateDraft {
        reference: DraftRef,
    },
    ValidateRevision {
        reference: RevisionRef,
    },
    Operation {
        id: OperationId,
    },
    Task {
        reference: TaskReference,
    },
    Tasks,
    SavedRecipes,
    SavedRecipe {
        reference: RecipeRef,
    },
    SavedCommand {
        key: String,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum QueryResult {
    ResourceInspection(Box<ResourceObservation>),
    ObservationStart(ObservationCursor),
    Observations(ObservationPage),
    Capabilities(Capabilities),
    Draft(TaskDefinition),
    Revision(TaskDefinition),
    Validation(ValidationReport),
    Operation(TaskOperation),
    Task(TaskSnapshot),
    Tasks(Vec<TaskSnapshot>),
    SavedRecipes(Vec<RecipeRef>),
    SavedRecipe(TaskRecipe),
    SavedCommand(RecipeRef),
}

/// Every mutation is checked against the immutable view before native dispatch.
/// Only SaveTaskRecipe replays a scoped key; other commands are fresh invocations.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    SaveTaskRecipe {
        key: String,
        recipe: TaskRecipe,
    },
    CreateDraft {
        definition: TaskDefinition,
    },
    EditDraft {
        reference: DraftRef,
        edits: Vec<TaskEdit>,
    },
    FreezeDraft {
        reference: DraftRef,
    },
    DeriveDraft {
        reference: RevisionRef,
    },
    RemoveDraft {
        reference: DraftRef,
    },
    RemoveRevision {
        reference: RevisionRef,
    },
    PrepareTask {
        reference: RevisionRef,
    },
    CancelOperation {
        id: OperationId,
    },
    ForgetTask {
        reference: TaskReference,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum CommandResult {
    SavedRecipe(RecipeRef),
    Draft(DraftRef),
    Revision(RevisionRef),
    Removed,
    Accepted(OperationId),
    Cancellation(Cancellation),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Cancellation {
    Requested,
    AlreadyFinished,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TaskOperation {
    pub id: OperationId,
    pub durability: Durability,
    pub cancellation_requested: bool,
    pub state: TaskOperationState,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum TaskOperationState {
    Queued,
    Running,
    Succeeded(TaskSnapshot),
    Failed(ErrorInfo),
    Expired { succeeded: bool },
}

/// An owned safe projection. Native causes stay behind the trusted grant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorInfo {
    pub status: u16,
    pub code: Box<str>,
    pub message: Box<str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub operation: Option<OperationId>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub available_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub private_detail: Option<Box<str>>,
}
impl std::fmt::Display for ErrorInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for ErrorInfo {}
pub type Result<T> = std::result::Result<T, ErrorInfo>;

impl AdapterClient {
    pub(super) fn new(client: Client, grants: Grants) -> Self {
        Self::new_scoped(client, grants, "service".into())
    }
    pub(super) fn new_scoped(client: Client, grants: Grants, command_scope: String) -> Self {
        Self {
            client,
            grants,
            command_scope,
        }
    }
    pub fn grants(&self) -> Grants {
        self.grants
    }
    pub fn query(&self, query: Query) -> Result<QueryResult> {
        if matches!(query, Query::Capabilities) {
            let authoring = self.client.shared.authoring.limits();
            let operations = self.client.shared.operations.retention();
            let prepared = self.client.shared.tasks.limits();
            let recipe_store = self
                .client
                .shared
                .recipes
                .as_ref()
                .map(|store| store.info())
                .transpose()
                .map_err(|error| self.error(error, None))?;
            let durable_commands = if recipe_store.is_some() {
                vec![DurableCommand::SaveTaskRecipe]
            } else {
                Vec::new()
            };
            return Ok(QueryResult::Capabilities(Capabilities {
                version: 1,
                service_id: self.client.shared.id,
                grants: self.grants,
                durability: Durability::Ephemeral,
                command_deduplication: false,
                task_definition: "loaded_serial_language".into(),
                authoring_max_count: authoring.max_count,
                authoring_max_bytes: authoring.max_bytes,
                operation_max_count: operations.max_count,
                operation_max_bytes: operations.max_bytes,
                operation_ttl_millis: u64::try_from(operations.ttl.as_millis()).unwrap_or(u64::MAX),
                prepared_max_count: prepared.max_count,
                prepared_max_bytes: prepared.max_bytes,
                recipe_store,
                durable_commands,
                resource_operations: vec![ResourceOperation::Inspect],
                resource_max_page: ResourceQuery::MAX_PAGE,
                observations: ObservationCapabilities {
                    stream: ObservationStream::ControlInvalidations,
                    retained_events: OBSERVATION_CAPACITY,
                    max_page: MAX_OBSERVATION_PAGE,
                },
            }));
        }
        self.require(self.grants.observe)?;
        match query {
            Query::Capabilities => unreachable!("capabilities handled above"),
            Query::ResourceInspection { query } => self
                .client
                .resources()
                .inspect(query)
                .map(|observation| QueryResult::ResourceInspection(Box::new(observation)))
                .map_err(|error| self.error(error, None)),
            Query::ObservationStart => self
                .client
                .observations()
                .start()
                .map(QueryResult::ObservationStart)
                .map_err(|error| self.error(error, None)),
            Query::Observations { cursor, limit } => self
                .client
                .observations()
                .page(cursor, limit)
                .map(QueryResult::Observations)
                .map_err(|error| self.error(error, None)),

            Query::SavedRecipes => self
                .client
                .recipes()
                .list()
                .map(QueryResult::SavedRecipes)
                .map_err(|error| self.error(error, None)),
            Query::SavedRecipe { reference } => {
                self.require(self.grants.private_details)?;
                self.client
                    .recipes()
                    .get(reference)
                    .map(QueryResult::SavedRecipe)
                    .map_err(|error| self.error(error, None))
            }
            Query::SavedCommand { key } => self
                .client
                .recipes_in(&self.command_scope)
                .lookup(&key)
                .map(QueryResult::SavedCommand)
                .map_err(|error| self.error(error, None)),

            Query::Draft { reference } => {
                self.require(self.grants.private_details)?;
                self.client
                    .drafts()
                    .get(reference)
                    .map(|definition| QueryResult::Draft(definition.as_ref().clone()))
                    .map_err(|error| self.error(error, None))
            }
            Query::Revision { reference } => {
                self.require(self.grants.private_details)?;
                self.client
                    .drafts()
                    .revision(reference)
                    .map(|definition| QueryResult::Revision(definition.as_ref().clone()))
                    .map_err(|error| self.error(error, None))
            }
            Query::ValidateDraft { reference } => self
                .client
                .drafts()
                .validate(reference)
                .map(QueryResult::Validation)
                .map_err(|error| self.error(error, None)),
            Query::ValidateRevision { reference } => self
                .client
                .drafts()
                .revision(reference)
                .and_then(|definition| definition.validate(self.client.shared.id))
                .map(QueryResult::Validation)
                .map_err(|error| self.error(error, None)),
            Query::Operation { id } => self.operation(id).map(QueryResult::Operation),
            Query::Tasks => self
                .client
                .tasks()
                .map(QueryResult::Tasks)
                .map_err(|error| self.error(error, None)),
            Query::Task { reference } => self
                .client
                .task(reference)
                .and_then(|task| task.inspect())
                .map(QueryResult::Task)
                .map_err(|error| self.error(error, None)),
        }
    }
    pub fn command(&self, command: Command) -> Result<CommandResult> {
        match &command {
            Command::PrepareTask { .. }
            | Command::CancelOperation { .. }
            | Command::ForgetTask { .. } => {
                self.require(self.grants.prepare)?;
            }
            _ => self.require(self.grants.author)?,
        }
        let drafts = self.client.drafts();
        let result = match command {
            Command::SaveTaskRecipe { key, recipe } => self
                .client
                .recipes_in(&self.command_scope)
                .save(&key, recipe)
                .map(CommandResult::SavedRecipe),

            Command::CreateDraft { definition } => {
                drafts.create(definition).map(CommandResult::Draft)
            }
            Command::EditDraft { reference, edits } => {
                drafts.edit(reference, edits).map(CommandResult::Draft)
            }
            Command::FreezeDraft { reference } => {
                drafts.freeze(reference).map(CommandResult::Revision)
            }
            Command::DeriveDraft { reference } => {
                drafts.derive(reference).map(CommandResult::Draft)
            }
            Command::RemoveDraft { reference } => {
                drafts.remove(reference).map(|()| CommandResult::Removed)
            }
            Command::RemoveRevision { reference } => drafts
                .remove_revision(reference)
                .map(|()| CommandResult::Removed),
            Command::ForgetTask { reference } => self
                .client
                .forget_task(reference)
                .map(|()| CommandResult::Removed),
            Command::PrepareTask { reference } => {
                let operation = self.client.prepare_task(reference);
                if let Some(id) = operation.id() {
                    // Dropping this observer does not cancel service-owned work.
                    return Ok(CommandResult::Accepted(id));
                }
                // An unaccepted native operation is already failed; preserve its refusal.
                return match operation.wait() {
                    Err(error) => Err(self.error(error, None)),
                    Ok(_) => Err(self.error(
                        ServiceError::new(
                            500,
                            "missing_operation_identity",
                            "task preparation has no accepted identity",
                        )
                        .into(),
                        None,
                    )),
                };
            }
            Command::CancelOperation { id } => {
                self.require_task_operation(id)?;
                return self
                    .client
                    .operations()
                    .cancel(id)
                    .map(|status| {
                        CommandResult::Cancellation(match status {
                            CancelStatus::Requested => Cancellation::Requested,
                            CancelStatus::AlreadyFinished => Cancellation::AlreadyFinished,
                        })
                    })
                    .map_err(|error| self.error(error, Some(id)));
            }
        };
        result.map_err(|error| self.error(error, None))
    }
    fn require(&self, allowed: bool) -> Result<()> {
        if allowed {
            return Ok(());
        }
        Err(self.error(
            ServiceError::new(
                403,
                "permission_denied",
                "the restricted Client does not grant this action",
            )
            .into(),
            None,
        ))
    }
    fn require_task_operation(&self, id: OperationId) -> Result<crate::service::OperationSnapshot> {
        let snapshot = self
            .client
            .operations()
            .get(id)
            .map_err(|error| self.error(error, Some(id)))?;
        if snapshot.kind != OperationKind::PrepareTask {
            return Err(self.error(
                ServiceError::new(
                    403,
                    "operation_scope_denied",
                    "this adapter only exposes task preparation operations",
                )
                .into(),
                Some(id),
            ));
        }
        Ok(snapshot)
    }
    fn operation(&self, id: OperationId) -> Result<TaskOperation> {
        let snapshot = self.require_task_operation(id)?;
        let state = match snapshot.state {
            OperationState::Queued => TaskOperationState::Queued,
            OperationState::Running => TaskOperationState::Running,
            OperationState::Completed(result) => match result.as_ref() {
                Ok(RetainedValue::Task(task)) => TaskOperationState::Succeeded(task.clone()),
                Ok(_) => {
                    return Err(self.error(
                        ServiceError::new(
                            500,
                            "invalid_task_result",
                            "task preparation retained an incompatible result",
                        )
                        .into(),
                        Some(id),
                    ));
                }
                Err(error) => TaskOperationState::Failed(
                    self.error(ControlError::Shared(error.clone()), Some(id)),
                ),
            },
            OperationState::Expired { terminal, .. } => TaskOperationState::Expired {
                succeeded: terminal == TerminalState::Succeeded,
            },
        };
        Ok(TaskOperation {
            id,
            durability: Durability::Ephemeral,
            cancellation_requested: snapshot.cancellation_requested,
            state,
        })
    }
    fn error(&self, error: ControlError, operation: Option<OperationId>) -> ErrorInfo {
        let private_detail = self
            .grants
            .private_details
            .then(|| error.to_string().into_boxed_str());
        let error = error.into_service();
        let details = error.details();
        ErrorInfo {
            status: error.status,
            code: details.code.into(),
            message: details.public_message().into(),
            operation,
            requested_bytes: details.requested_bytes,
            available_bytes: details.available_bytes,
            private_detail,
        }
    }
}

#[cfg(test)]
mod tests;
