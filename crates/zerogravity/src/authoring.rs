//! Bounded task/model/mapping authoring over original definitions and owners.
//! Validation grants no source access, registration, execution or resource permit.
use crate::{
    client::ModelReference,
    control::ControlError,
    pipelines::{Config, PipelinePatch},
    run_policy::Entrypoint,
    runtime::text::ServiceError,
    service::Result,
};
mod program_metadata;
pub use program_metadata::{MappingDefinition, MappingRecipe, ModelRecipe};
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
mod program_recipes;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
mod programs;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
pub use programs::{MappingDescription, MappingEdit};
#[cfg(all(
    feature = "cpu",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
mod checkpoints;
mod recipes;
pub(crate) use recipes::RecipeStore;
pub use recipes::{RecipeRef, RecipeStoreInfo, RecipeStoreLimits, StoreId, StoredRecipe};

use serde::{Deserialize, Serialize};
use std::{
    io::Write,
    mem::size_of,
    sync::{Arc, Mutex, MutexGuard},
};

/// A loaded-owner task recipe. Model mathematics and source ownership remain in
/// the original model; bindings name registrations without retaining them.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TaskDefinition {
    pub graph: Config,
    pub pipeline: String,
    pub bindings: Vec<TaskBinding>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TaskBinding {
    pub model: String,
    pub reference: ModelReference,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
#[allow(clippy::large_enum_variant)] // Cold bounded patches preserve the existing owned API.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TaskEdit {
    Graph(PipelinePatch),
    Bindings(Vec<TaskBinding>),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DraftRef {
    pub service_id: u64,
    pub id: u64,
    pub version: u64,
}
impl DraftRef {
    pub fn service_id(self) -> u64 {
        self.service_id
    }
    pub fn id(self) -> u64 {
        self.id
    }
    pub fn version(self) -> u64 {
        self.version
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RevisionRef {
    pub service_id: u64,
    pub id: u64,
}
impl RevisionRef {
    pub fn service_id(self) -> u64 {
        self.service_id
    }
    pub fn id(self) -> u64 {
        self.id
    }
}
/// Registry retention ends on explicit deletion or Service destruction. These
/// references cannot be reopened after a restart and are not durable commands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Retention {
    ServiceLifetime,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ValidationReport {
    pub stages: usize,
    pub retention: Retention,
}
/// Maximum retained records and known serialized recipe/control bytes. External
/// observers may retain their own immutable snapshots after registry deletion.
#[derive(Clone, Copy, Debug)]
pub struct AuthoringLimits {
    pub max_count: usize,
    pub max_bytes: usize,
}
impl Default for AuthoringLimits {
    fn default() -> Self {
        Self {
            max_count: 64,
            max_bytes: 4 * 1024 * 1024,
        }
    }
}
/// Portable task structure. Required binding slots are the declared model IDs;
/// loading a recipe never restores a registration or source permission.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TaskRecipe {
    pub graph: Config,
    pub pipeline: String,
}
impl TaskRecipe {
    pub fn validate(&self) -> Result<usize> {
        validate_graph(&self.graph, &self.pipeline)
    }
    /// Supply fresh exact registrations; ordinary draft creation checks them.
    pub fn bind(self, bindings: Vec<TaskBinding>) -> TaskDefinition {
        TaskDefinition {
            graph: self.graph,
            pipeline: self.pipeline,
            bindings,
        }
    }
}
fn validate_graph(graph: &Config, pipeline: &str) -> Result<usize> {
    if graph.models.iter().any(|model| {
        model.source.is_some()
            || model.model_config.is_some()
            || model.tokenizer.is_some()
            || model.snapshot.is_some()
            || model.native_artifacts.is_some()
    }) {
        return Err(refusal(
            422,
            "unsupported_task_definition",
            "loaded-owner task recipes cannot contain unresolved source declarations",
        ));
    }
    Ok(graph
        .language_chain(pipeline)
        .map_err(definition_error)?
        .len())
}
impl TaskDefinition {
    pub fn recipe(&self) -> TaskRecipe {
        TaskRecipe {
            graph: self.graph.clone(),
            pipeline: self.pipeline.clone(),
        }
    }
    /// Pure checking of the supported serial task and declared exact bindings.
    /// Registration liveness is checked separately by original preparation.
    pub fn validate(&self, service_id: u64) -> Result<ValidationReport> {
        let stages = validate_graph(&self.graph, &self.pipeline)?;
        if self.bindings.len() != self.graph.models.len() {
            return Err(invalid_bindings());
        }
        for (index, binding) in self.bindings.iter().enumerate() {
            if !self
                .graph
                .models
                .iter()
                .any(|model| model.id == binding.model)
                || self.bindings[..index]
                    .iter()
                    .any(|prior| prior.model == binding.model)
                || binding.reference.alias.is_empty()
                || binding.reference.registration_id == 0
            {
                return Err(invalid_bindings());
            }
            if binding.reference.service_id() != service_id || service_id == 0 {
                return Err(refusal(
                    409,
                    "foreign_task_binding",
                    "task bindings must belong to this Service",
                ));
            }
        }
        Ok(ValidationReport {
            stages,
            retention: Retention::ServiceLifetime,
        })
    }
}

pub(crate) struct Registry {
    service_id: u64,
    limits: AuthoringLimits,
    records: Mutex<Records>,
}
struct Records {
    closed: bool,
    issued: u64,
    bytes: usize,
    entries: Vec<Entry>,
}
struct Entry {
    id: u64,
    bytes: usize,
    value: Value,
}
enum Value {
    Draft {
        version: u64,
        definition: Arc<TaskDefinition>,
    },
    Revision(Arc<TaskDefinition>),
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    ModelDraft {
        version: u64,
        program: Arc<programs::ImportedModel>,
    },
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    ModelRevision(Arc<programs::ImportedModel>),
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    MappingDraft {
        version: u64,
        mapping: Arc<programs::MappingRecord>,
    },
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    MappingRevision(Arc<programs::MappingRecord>),
    #[cfg(all(
        feature = "cpu",
        feature = "cache",
        any(target_os = "linux", target_os = "macos")
    ))]
    PreparedMapping(Arc<crate::client::execution::PreparedMapping>),
    #[cfg(all(
        feature = "cpu",
        feature = "model-qwen35",
        feature = "state-checkpoint"
    ))]
    Checkpoint(Box<zerogravity_model_qwen35::CommittedCheckpointMetadata>),
}
const RECORD_BYTES: usize = size_of::<Entry>() + 2 * size_of::<usize>();
pub(crate) const MAX_EDITS: usize = 64;

impl Registry {
    pub(crate) fn limits(&self) -> AuthoringLimits {
        self.limits
    }
    pub(crate) fn new(service_id: u64, limits: AuthoringLimits) -> Result<Self> {
        if service_id == 0 || limits.max_count == 0 || limits.max_bytes <= RECORD_BYTES {
            return Err(refusal(
                400,
                "invalid_authoring_limits",
                "authoring requires a Service identity and positive record/byte limits",
            ));
        }
        Ok(Self {
            service_id,
            limits,
            records: Mutex::new(Records {
                closed: false,
                issued: 0,
                bytes: 0,
                entries: Vec::new(),
            }),
        })
    }
    pub(crate) fn create(&self, definition: TaskDefinition) -> Result<DraftRef> {
        let bytes = self.recipe_bytes(&definition)?;
        definition.validate(self.service_id)?;
        let mut records = self.lock();
        let id = self.insert(
            &mut records,
            Value::Draft {
                version: 1,
                definition: Arc::new(definition),
            },
            bytes,
        )?;
        Ok(DraftRef {
            service_id: self.service_id,
            id,
            version: 1,
        })
    }
    pub(crate) fn get_draft(&self, reference: DraftRef) -> Result<Arc<TaskDefinition>> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        Ok(Arc::clone(draft(&records, reference)?.1))
    }
    pub(crate) fn edit(&self, reference: DraftRef, edits: Vec<TaskEdit>) -> Result<DraftRef> {
        self.scope(reference.service_id)?;
        if edits.is_empty() || edits.len() > MAX_EDITS {
            return Err(refusal(
                400,
                "invalid_task_edit_batch",
                "task edits require a nonempty batch of at most 64 changes",
            ));
        }
        encoded_bytes(&edits, self.limits.max_bytes)?;
        let mut records = self.lock();
        let (index, original) = draft(&records, reference)?;
        let version = reference
            .version
            .checked_add(1)
            .ok_or_else(|| refusal(409, "draft_version_exhausted", "draft version exhausted"))?;
        let mut definition = original.as_ref().clone();
        let mut entrypoint = Some(Entrypoint::Pipeline(definition.pipeline.clone()));
        for edit in edits {
            match edit {
                TaskEdit::Graph(patch) => patch
                    .apply(&mut definition.graph, &mut entrypoint)
                    .map_err(definition_error)?,
                TaskEdit::Bindings(bindings) => definition.bindings = bindings,
            }
        }
        definition.validate(self.service_id)?;
        let bytes = self.recipe_bytes(&definition)?;
        let total = records.bytes - records.entries[index].bytes;
        let total = total
            .checked_add(bytes)
            .filter(|bytes| *bytes <= self.limits.max_bytes)
            .ok_or_else(capacity)?;
        records.entries[index].value = Value::Draft {
            version,
            definition: Arc::new(definition),
        };
        records.entries[index].bytes = bytes;
        records.bytes = total;
        Ok(DraftRef {
            version,
            ..reference
        })
    }
    pub(crate) fn validate(&self, reference: DraftRef) -> Result<ValidationReport> {
        self.get_draft(reference)?.validate(self.service_id)
    }
    pub(crate) fn freeze(&self, reference: DraftRef) -> Result<RevisionRef> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let (_, definition) = draft(&records, reference)?;
        definition.validate(self.service_id)?;
        let bytes = self.recipe_bytes(definition)?;
        let definition = Arc::clone(definition);
        let id = self.insert(&mut records, Value::Revision(definition), bytes)?;
        Ok(RevisionRef {
            service_id: self.service_id,
            id,
        })
    }
    pub(crate) fn derive(&self, reference: RevisionRef) -> Result<DraftRef> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let definition = Arc::clone(revision(&records, reference)?);
        let bytes = self.recipe_bytes(&definition)?;
        let id = self.insert(
            &mut records,
            Value::Draft {
                version: 1,
                definition,
            },
            bytes,
        )?;
        Ok(DraftRef {
            service_id: self.service_id,
            id,
            version: 1,
        })
    }
    pub(crate) fn revision(&self, reference: RevisionRef) -> Result<Arc<TaskDefinition>> {
        self.scope(reference.service_id)?;
        let records = self.lock();
        Ok(Arc::clone(revision(&records, reference)?))
    }
    pub(crate) fn remove_draft(&self, reference: DraftRef) -> Result<()> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        let (index, _) = draft(&records, reference)?;
        let removed = records.entries.swap_remove(index);
        records.bytes -= removed.bytes;
        Ok(())
    }
    pub(crate) fn remove_revision(&self, reference: RevisionRef) -> Result<()> {
        self.scope(reference.service_id)?;
        let mut records = self.lock();
        revision(&records, reference)?;
        let index = records
            .entries
            .iter()
            .position(|entry| entry.id == reference.id)
            .expect("revision was checked under the same lock");
        let removed = records.entries.swap_remove(index);
        records.bytes -= removed.bytes;
        Ok(())
    }
    /// End Service retention without running original source destructors under the registry lock.
    pub(crate) fn clear(&self) {
        let entries = {
            let mut records = self.lock();
            records.closed = true;
            records.bytes = 0;
            std::mem::take(&mut records.entries)
        };
        drop(entries);
    }
    fn lock(&self) -> MutexGuard<'_, Records> {
        self.records
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
    fn scope(&self, service_id: u64) -> Result<()> {
        if service_id != self.service_id {
            return Err(refusal(
                409,
                "foreign_authoring_reference",
                "authoring reference belongs to another Service",
            ));
        }
        Ok(())
    }
    fn recipe_bytes(&self, definition: &TaskDefinition) -> Result<usize> {
        encoded_bytes(definition, self.limits.max_bytes - RECORD_BYTES)?
            .checked_add(RECORD_BYTES)
            .ok_or_else(capacity)
    }
    fn insert(&self, records: &mut Records, value: Value, bytes: usize) -> Result<u64> {
        require_records_open(records)?;
        let total = records
            .bytes
            .checked_add(bytes)
            .filter(|bytes| *bytes <= self.limits.max_bytes)
            .ok_or_else(capacity)?;
        if records.entries.len() >= self.limits.max_count {
            return Err(capacity());
        }
        let id = records.issued.checked_add(1).ok_or_else(|| {
            refusal(
                500,
                "authoring_id_exhausted",
                "authoring sequence exhausted",
            )
        })?;
        records.entries.push(Entry { id, bytes, value });
        records.issued = id;
        records.bytes = total;
        Ok(id)
    }
}
fn draft(records: &Records, reference: DraftRef) -> Result<(usize, &Arc<TaskDefinition>)> {
    require_records_open(records)?;
    let (index, entry) = records
        .entries
        .iter()
        .enumerate()
        .find(|(_, entry)| entry.id == reference.id)
        .ok_or_else(|| missing(records, reference.id))?;
    match &entry.value {
        Value::Draft {
            version,
            definition,
        } if *version == reference.version => Ok((index, definition)),
        Value::Draft { .. } => Err(refusal(
            409,
            "stale_draft_version",
            "draft version differs from the exact supplied reference",
        )),
        _ => Err(wrong_kind()),
    }
}
fn revision(records: &Records, reference: RevisionRef) -> Result<&Arc<TaskDefinition>> {
    require_records_open(records)?;
    let entry = records
        .entries
        .iter()
        .find(|entry| entry.id == reference.id)
        .ok_or_else(|| missing(records, reference.id))?;
    match &entry.value {
        Value::Revision(definition) => Ok(definition),
        _ => Err(wrong_kind()),
    }
}
fn require_records_open(records: &Records) -> Result<()> {
    if records.closed {
        Err(crate::service::closed())
    } else {
        Ok(())
    }
}
fn missing(records: &Records, id: u64) -> ControlError {
    if id != 0 && id <= records.issued {
        refusal(
            410,
            "authoring_expired",
            "authoring record is no longer retained",
        )
    } else {
        refusal(404, "authoring_not_found", "authoring reference is unknown")
    }
}
fn wrong_kind() -> ControlError {
    refusal(
        409,
        "authoring_kind_mismatch",
        "authoring reference has a different definition kind",
    )
}
fn invalid_bindings() -> ControlError {
    refusal(
        400,
        "invalid_task_bindings",
        "task bindings must cover each declared model exactly once with an exact registration",
    )
}
fn definition_error(error: crate::Error) -> ControlError {
    match error {
        crate::Error::Unsupported(_) => refusal(
            422,
            "unsupported_task_definition",
            "task definition exceeds the supported serial language contract",
        ),
        _ => refusal(
            400,
            "invalid_task_definition",
            "task graph, model declaration or port contract is invalid",
        ),
    }
}
fn refusal(status: u16, code: &'static str, message: &'static str) -> ControlError {
    ServiceError::new(status, code, message).into()
}
fn capacity() -> ControlError {
    refusal(
        429,
        "authoring_capacity",
        "authoring record or known-byte limit exceeded",
    )
}
fn encoded_bytes(value: &impl Serialize, limit: usize) -> Result<usize> {
    struct Counter {
        count: usize,
        limit: usize,
    }
    impl Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            let count = self
                .count
                .checked_add(bytes.len())
                .filter(|count| *count <= self.limit)
                .ok_or_else(|| std::io::Error::other("recipe exceeds retention limit"))?;
            self.count = count;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter { count: 0, limit };
    serde_json::to_writer(&mut counter, value).map_err(|_| capacity())?;
    Ok(counter.count)
}

#[cfg(test)]
mod tests;
