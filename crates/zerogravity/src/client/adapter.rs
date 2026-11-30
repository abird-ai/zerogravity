//! Version 1 authoring boundary for authenticated adapters.
//! Trusted embedded code grants a service-wide view; requests cannot elevate it.
//! Recipe-save and keyed mapping preparation commands have durable scoped-key replay.
#[cfg(all(feature = "cache", target_os = "linux"))]
use super::inspection::{
    MAX_PROGRAM_METADATA_BYTES, MAX_PROGRAM_NAME_BYTES, MAX_PROGRAM_OPERANDS, MAX_PROGRAM_PAGE,
    MAX_PROGRAM_PARAMETER_RANK, MAX_PROGRAM_PORTS, ProgramPage, ProgramQuery,
    ProgramRegionInspection,
};
use super::observations::{
    MAX_OBSERVATION_PAGE, OBSERVATION_CAPACITY, ObservationCursor, ObservationPage,
};
#[cfg(all(
    feature = "cpu",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
use super::{CheckpointRef, CheckpointSnapshot};
use super::{
    Client, OperationId, ResourceObservation, ResourceQuery, TaskBindingReference,
    TaskBindingSnapshot, TaskReference, TaskSnapshot,
};
#[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
use super::{RegionReference, RegionResourceEstimate, RegionSnapshot};
#[cfg(all(feature = "cache", target_os = "linux"))]
use crate::authoring::{
    MappingDefinition, MappingDescription, MappingEdit, MappingRecipe, ModelRecipe,
};
#[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
use crate::service::{PreparationRef, PreparationSnapshot};
use crate::{
    authoring::{
        DraftRef, RecipeRef, RecipeStoreInfo, RevisionRef, StoredRecipe, TaskDefinition, TaskEdit,
        TaskRecipe, ValidationReport,
    },
    control::ControlError,
    runtime::text::ServiceError,
    service::{
        ActivationRef, ActivationSnapshot, CancelStatus, OperationKind, OperationState,
        RetainedValue, TerminalState,
    },
};
use serde::{Deserialize, Serialize};
mod control_snapshot;
pub use control_snapshot::{
    ControlModel, ControlModelCapabilities, ControlPerformance, ControlRequestPerformance,
    ControlRuntime, ControlSnapshot, ControlStatus,
};
mod downloads;
pub use downloads::{DownloadRef, DownloadSource, DownloadView};
mod inventory;
mod profiles;
pub use inventory::{
    CacheEntry, CachePage, CacheSourceLayout, CatalogEntry, DeviceInventory, DeviceObservation,
    DiscoverySource, PartialEntry, PartialPage, SourceInventory,
};
pub use profiles::ProfilePage;
mod management;
pub use management::{
    ListenerReference, ListenerView, MAX_MANAGEMENT_METADATA_BYTES, MAX_MANAGEMENT_PAGE,
    MAX_MANAGEMENT_TEXT_BYTES, ManagementCommand, ManagementContext, ManagementOutcome, ModelPage,
    ModelView, ReclaimView, SettingsChange, SourceBrowseRequest, SourceDefinition, SourceEntry,
    SourceKind,
};
mod acquisition;
#[cfg(all(feature = "acquisition", target_os = "linux"))]
pub use acquisition::AcquisitionContext;
pub use acquisition::{
    AcquisitionPreview, AcquisitionProvider, AcquisitionRequest, AcquisitionView,
    MAX_ACQUISITION_FILES,
};
mod inference;
pub use inference::{
    ControlRunEvent, MAX_RUN_INPUT_BYTES, MAX_RUN_RESULT_BYTES, MAX_RUN_TOKENS, RunOutput, RunRef,
    RunRequest, RunTarget,
};

/// Service-wide permissions, fixed when the trusted Client creates a view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Grants {
    pub observe: bool,
    pub author: bool,
    pub prepare: bool,
    /// Publish or retire future-request task bindings; preparation alone cannot publish.
    #[serde(default)]
    pub activate: bool,
    pub private_details: bool,
    #[serde(default)]
    pub run: bool,
    #[serde(default)]
    pub manage_models: bool,
    #[serde(default)]
    pub manage_sources: bool,
    #[serde(default)]
    pub online_sources: bool,
    #[serde(default)]
    pub manage_settings: bool,
    #[serde(default)]
    pub manage_listeners: bool,
    #[serde(default)]
    pub maintain_cache: bool,
    #[serde(default)]
    pub preview_acquisition: bool,
    #[serde(default)]
    pub acquire: bool,
    /// Control the original live download slot independently of acquisition authority.
    #[serde(default)]
    pub control_download: bool,
}

/// No native Client, runtime or execution handle is exposed by this view.
#[derive(Clone)]
pub struct AdapterClient {
    client: Client,
    grants: Grants,
    command_scope: String,
    management: ManagementContext,
    #[cfg(all(feature = "acquisition", target_os = "linux"))]
    acquisition: Option<AcquisitionContext>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Durability {
    Ephemeral,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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
    pub definition_domains: Vec<DefinitionDomain>,
    pub preparation_kinds: Vec<PreparationKind>,
    /// Generation-guarded serial-task publication for future requests.
    pub task_activation: bool,
    pub program_inspection: Option<ProgramInspectionCapabilities>,
    /// Validated envelope/source/extent/SHA256 facts from trusted native imports.
    /// Does not promise finite-value/fingerprint validation, restore or task continuation.
    pub checkpoint_inspection: bool,
    /// Listener inspection is independent of listener-management grants.
    #[serde(default)]
    pub listener_inspection: bool,
    /// Portable live runtime and registration observations without source authority.
    #[serde(default)]
    pub control_snapshot: bool,
    #[serde(default)]
    pub cache_inventory: bool,
    /// Cold checkpoint records; no active-transfer, recovery or acquisition authority.
    #[serde(default)]
    pub partial_inventory: bool,
    #[serde(default)]
    pub download_observation: bool,
    #[serde(default)]
    pub control_download: bool,
    #[serde(default)]
    pub device_inventory: bool,
    #[serde(default)]
    pub source_inventory: bool,
    #[serde(default)]
    pub profile_inventory: bool,
    /// Explicit provider metadata browsing; never an acquisition permit.
    #[serde(default)]
    pub source_browse_online: bool,
    pub bounded_run: bool,
    pub run_max_input_bytes: usize,
    pub run_max_result_bytes: usize,
    pub run_max_tokens: usize,
    pub management_commands: Vec<String>,
    pub management_max_page: usize,
    pub management_max_metadata_bytes: usize,
    pub configuration_available: bool,
    pub cache_context_available: bool,
}

/// Safe metadata from an immutable imported recording, independent of preparation support.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProgramInspectionCapabilities {
    pub immutable_model_revisions: bool,
    pub private_details_required: bool,
    /// Applies to node pages and flattened logical region boundary pages.
    pub max_page: usize,
    /// Serialized inspection payload bytes, excluding the query-result envelope.
    pub max_metadata_bytes: usize,
    /// Per ordered input or output list; the total byte bound also applies.
    pub max_node_ports: usize,
    /// Per matrix or parameter list; the total byte bound also applies.
    pub max_node_operands: usize,
    pub max_name_bytes: usize,
    pub max_parameter_rank: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DefinitionDomain {
    SerialTask,
    /// Enrollment/replacement requires a trusted native source owner.
    ImportedModel,
    Mapping,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PreparationKind {
    SerialTask,
    /// Partial diagnostic preparation; bound-call execution stays native.
    MappingRegion,
}

/// Scalar facts about an original recording, never a source/program constructor.
#[cfg(all(feature = "cache", target_os = "linux"))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProgramView {
    pub source_bound: bool,
    pub node_count: usize,
    pub value_count: usize,
    pub state_node_count: usize,
    pub state_domain_count: usize,
    pub context_capacity: usize,
    pub logits: Option<u32>,
    pub frontier_delta: usize,
    pub source_template: Option<SourceGeometryView>,
}
#[cfg(all(feature = "cache", target_os = "linux"))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SourceGeometryView {
    pub vocabulary: usize,
    pub context_capacity: usize,
    pub max_rows: usize,
}
#[cfg(all(feature = "cache", target_os = "linux"))]
impl From<crate::provider::ProgramDescription> for ProgramView {
    fn from(description: crate::provider::ProgramDescription) -> Self {
        Self {
            source_bound: description.source.is_bound(),
            node_count: description.node_count,
            value_count: description.value_count,
            state_node_count: description.state_node_count,
            state_domain_count: description.state_domain_count,
            context_capacity: description.context_capacity,
            logits: description.logits.map(|value| value.0),
            frontier_delta: description.frontier_delta,
            source_template: description
                .source_template
                .map(|geometry| SourceGeometryView {
                    vocabulary: geometry.vocabulary(),
                    context_capacity: geometry.context_capacity(),
                    max_rows: geometry.max_rows(),
                }),
        }
    }
}
#[cfg(all(feature = "cache", target_os = "linux"))]
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MappingView {
    pub definition: MappingDefinition,
    pub program: ProgramView,
    pub input_count: usize,
    pub output_count: usize,
    pub state_input_count: usize,
    pub state_output_count: usize,
    pub observation_count: usize,
}
#[cfg(all(feature = "cache", target_os = "linux"))]
impl From<MappingDescription> for MappingView {
    fn from(description: MappingDescription) -> Self {
        Self {
            definition: description.definition,
            program: description.program.into(),
            input_count: description.input_count,
            output_count: description.output_count,
            state_input_count: description.state_input_count,
            state_output_count: description.state_output_count,
            observation_count: description.observation_count,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ResourceOperation {
    Inspect,
    EstimatePreparedRegion,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ObservationStream {
    ControlInvalidations,
}
/// Bounded invalidations only; raw capture, execution traces and a complete
/// activity history are outside this observation contract.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ObservationCapabilities {
    pub stream: ObservationStream,
    pub retained_events: usize,
    pub max_page: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DurableCommand {
    SaveTaskRecipe,
    ActivateTask,
    DeactivateTask,
    SaveModelRecipe,
    SaveMappingRecipe,
    PrepareMapping,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Query {
    ControlSnapshot {},
    Download {},
    CacheInventory {
        after: Option<String>,
        limit: usize,
    },
    PartialInventory {
        offset: usize,
        limit: usize,
    },
    DeviceInventory {},
    SourceInventory {},
    ProfileInventory {
        after: Option<String>,
        limit: usize,
    },
    Models {
        after: Option<u64>,
        limit: usize,
    },
    Model {
        reference: super::ModelReference,
    },
    Listener {},
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelDraft {
        reference: DraftRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelRevision {
        reference: RevisionRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelNodes {
        reference: RevisionRef,
        query: ProgramQuery,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelRegion {
        reference: RevisionRef,
        nodes: std::ops::Range<usize>,
        query: ProgramQuery,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    MappingRegion {
        reference: RevisionRef,
        query: ProgramQuery,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelValidation {
        reference: DraftRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelRevisions,
    #[cfg(all(feature = "cache", target_os = "linux"))]
    MappingDraft {
        reference: DraftRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    MappingRevision {
        reference: RevisionRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    MappingValidation {
        reference: DraftRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    MappingRevisions,
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    Region {
        reference: RegionReference,
    },
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    Regions,
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    Preparation {
        reference: PreparationRef,
    },
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    PreparationCommand {
        key: String,
    },
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    Preparations {},
    #[cfg(all(
        feature = "cpu",
        feature = "model-qwen35",
        feature = "state-checkpoint"
    ))]
    Checkpoint {
        reference: CheckpointRef,
    },
    #[cfg(all(
        feature = "cpu",
        feature = "model-qwen35",
        feature = "state-checkpoint"
    ))]
    Checkpoints {},
    ResourceInspection {
        query: ResourceQuery,
    },
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    RegionResourceEstimate {
        reference: RegionReference,
        rows: usize,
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
    TaskBinding {
        name: String,
    },
    TaskBindings,
    Activation {
        reference: ActivationRef,
    },
    ActivationCommand {
        key: String,
    },
    Activations,
    SavedRecipes,
    SavedRecipe {
        reference: RecipeRef,
    },
    SavedRecord {
        reference: RecipeRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    SavedModelRecipe {
        reference: RecipeRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    SavedMappingRecipe {
        reference: RecipeRef,
    },
    SavedCommand {
        key: String,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Feature-specific results require the corresponding decoding features locally.
/// Capability vocabulary describes the host independently of local execution support.
pub enum QueryResult {
    ControlSnapshot(Box<ControlSnapshot>),
    Download(Option<DownloadView>),
    CacheInventory(CachePage),
    PartialInventory(PartialPage),
    DeviceInventory(DeviceInventory),
    SourceInventory(SourceInventory),
    ProfileInventory(ProfilePage),
    Models(ModelPage),
    Model(ModelView),
    Listener(ListenerView),
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelDraft {
        reference: DraftRef,
        description: ProgramView,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelRevision {
        reference: RevisionRef,
        description: ProgramView,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ProgramNodes(ProgramPage),
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ProgramRegion(ProgramRegionInspection),
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelValidation {
        reference: DraftRef,
        description: ProgramView,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    ModelRevisions(Vec<RevisionRef>),
    #[cfg(all(feature = "cache", target_os = "linux"))]
    MappingDraft {
        reference: DraftRef,
        description: MappingView,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    MappingRevision {
        reference: RevisionRef,
        description: MappingView,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    MappingValidation {
        reference: DraftRef,
        description: MappingView,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    MappingRevisions(Vec<RevisionRef>),
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    Region(RegionSnapshot),
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    Regions(Vec<RegionSnapshot>),
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    Preparation(PreparationSnapshot),
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    Preparations(Vec<PreparationSnapshot>),
    #[cfg(all(
        feature = "cpu",
        feature = "model-qwen35",
        feature = "state-checkpoint"
    ))]
    Checkpoint(CheckpointSnapshot),
    #[cfg(all(
        feature = "cpu",
        feature = "model-qwen35",
        feature = "state-checkpoint"
    ))]
    Checkpoints(Vec<CheckpointSnapshot>),
    ResourceInspection(Box<ResourceObservation>),
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    RegionResourceEstimate(RegionResourceEstimate),
    ObservationStart(ObservationCursor),
    Observations(ObservationPage),
    Capabilities(Capabilities),
    Draft(TaskDefinition),
    Revision(TaskDefinition),
    Validation(ValidationReport),
    Operation(TaskOperation),
    Task(TaskSnapshot),
    Tasks(Vec<TaskSnapshot>),
    TaskBinding(TaskBindingSnapshot),
    TaskBindings(Vec<TaskBindingSnapshot>),
    Activation(ActivationSnapshot),
    Activations(Vec<ActivationSnapshot>),
    SavedRecipes(Vec<RecipeRef>),
    SavedRecipe(TaskRecipe),
    SavedRecord(StoredRecipe),
    #[cfg(all(feature = "cache", target_os = "linux"))]
    SavedModelRecipe(ModelRecipe),
    #[cfg(all(feature = "cache", target_os = "linux"))]
    SavedMappingRecipe(MappingRecipe),
    SavedCommand(RecipeRef),
}

/// Every mutation is checked against the immutable view before native dispatch.
/// Recipe-save and keyed mapping preparation commands replay scoped keys.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Command {
    ControlDownload {
        reference: DownloadRef,
        command: crate::control::DownloadCommand,
    },
    Management {
        command: ManagementCommand,
    },
    Run {
        request: RunRequest,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    CreateMappingDraft {
        definition: MappingDefinition,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    EditMappingDraft {
        reference: DraftRef,
        edits: Vec<MappingEdit>,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    FreezeModelDraft {
        reference: DraftRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    DeriveModelDraft {
        reference: RevisionRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    RemoveModelDraft {
        reference: DraftRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    RemoveModelRevision {
        reference: RevisionRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    FreezeMappingDraft {
        reference: DraftRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    DeriveMappingDraft {
        reference: RevisionRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    RemoveMappingDraft {
        reference: DraftRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    RemoveMappingRevision {
        reference: RevisionRef,
    },
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    PrepareMapping {
        reference: RevisionRef,
    },
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    PrepareMappingKeyed {
        key: String,
        reference: RevisionRef,
    },
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    ReconcilePreparation {
        reference: PreparationRef,
    },
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    ForgetRegion {
        reference: RegionReference,
    },
    SaveTaskRecipe {
        key: String,
        recipe: TaskRecipe,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    SaveModelRecipe {
        key: String,
        reference: RevisionRef,
    },
    #[cfg(all(feature = "cache", target_os = "linux"))]
    SaveMappingRecipe {
        key: String,
        reference: RevisionRef,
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
    ActivateTask {
        name: String,
        reference: TaskReference,
        expected_generation: u64,
    },
    DeactivateTask {
        reference: TaskBindingReference,
    },
    ActivateTaskKeyed {
        key: String,
        name: String,
        reference: TaskReference,
        expected_generation: u64,
    },
    DeactivateTaskKeyed {
        key: String,
        reference: TaskBindingReference,
    },
    ReconcileActivation {
        reference: ActivationRef,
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
/// Feature-specific results retain their original local feature requirements.
pub enum CommandResult {
    DownloadControlled(DownloadRef),
    SavedRecipe(RecipeRef),
    Draft(DraftRef),
    Revision(RevisionRef),
    Removed,
    Accepted(OperationId),
    Activation(ActivationSnapshot),
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    Preparation(PreparationSnapshot),
    Cancellation(Cancellation),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Cancellation {
    Requested,
    AlreadyFinished,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Retained preparation facts for serial tasks or partial model mappings.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TaskOperation {
    pub id: OperationId,
    pub durability: Durability,
    pub cancellation_requested: bool,
    pub state: TaskOperationState,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TaskOperationState {
    Queued,
    Running,
    Succeeded(TaskSnapshot),
    BindingSucceeded(TaskBindingSnapshot),
    ManagementSucceeded(ManagementOutcome),
    RunSucceeded(RunOutput),
    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
    RegionSucceeded(RegionSnapshot),
    Failed(ErrorInfo),
    Expired {
        succeeded: bool,
    },
}

/// An owned safe projection. Native causes stay behind the trusted grant.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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
            management: ManagementContext::default(),
            #[cfg(all(feature = "acquisition", target_os = "linux"))]
            acquisition: None,
        }
    }
    pub fn grants(&self) -> Grants {
        self.grants
    }
    /// Identity of the original Service; does not query storage or confer access.
    pub fn service_id(&self) -> u64 {
        self.client.shared.id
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
                let commands = vec![
                    DurableCommand::SaveTaskRecipe,
                    DurableCommand::ActivateTask,
                    DurableCommand::DeactivateTask,
                ];
                #[cfg(all(feature = "cache", target_os = "linux"))]
                let commands = {
                    let mut commands = commands;
                    commands.extend([
                        DurableCommand::SaveModelRecipe,
                        DurableCommand::SaveMappingRecipe,
                    ]);
                    commands
                };
                #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
                let commands = {
                    let mut commands = commands;
                    commands.push(DurableCommand::PrepareMapping);
                    commands
                };
                commands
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
                resource_operations: vec![
                    ResourceOperation::Inspect,
                    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
                    ResourceOperation::EstimatePreparedRegion,
                ],
                resource_max_page: ResourceQuery::MAX_PAGE,
                definition_domains: {
                    let domains = vec![DefinitionDomain::SerialTask];
                    #[cfg(all(feature = "cache", target_os = "linux"))]
                    let domains = {
                        let mut domains = domains;
                        domains
                            .extend([DefinitionDomain::ImportedModel, DefinitionDomain::Mapping]);
                        domains
                    };
                    domains
                },
                preparation_kinds: {
                    let kinds = vec![PreparationKind::SerialTask];
                    #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
                    let kinds = {
                        let mut kinds = kinds;
                        kinds.push(PreparationKind::MappingRegion);
                        kinds
                    };
                    kinds
                },
                task_activation: true,
                program_inspection: {
                    #[cfg(all(feature = "cache", target_os = "linux"))]
                    {
                        Some(ProgramInspectionCapabilities {
                            immutable_model_revisions: true,
                            private_details_required: true,
                            max_page: MAX_PROGRAM_PAGE,
                            max_metadata_bytes: MAX_PROGRAM_METADATA_BYTES,
                            max_node_ports: MAX_PROGRAM_PORTS,
                            max_node_operands: MAX_PROGRAM_OPERANDS,
                            max_name_bytes: MAX_PROGRAM_NAME_BYTES,
                            max_parameter_rank: MAX_PROGRAM_PARAMETER_RANK,
                        })
                    }
                    #[cfg(not(all(feature = "cache", target_os = "linux")))]
                    {
                        None
                    }
                },
                checkpoint_inspection: cfg!(all(
                    feature = "cpu",
                    feature = "model-qwen35",
                    feature = "state-checkpoint"
                )),
                listener_inspection: cfg!(feature = "serve"),
                control_snapshot: self.grants.observe,
                cache_inventory: self.cache_inventory_available(),
                partial_inventory: self.cache_inventory_available(),
                download_observation: self.grants.observe
                    && cfg!(all(feature = "acquisition", target_os = "linux")),
                control_download: self.grants.observe
                    && self.grants.control_download
                    && cfg!(all(feature = "acquisition", target_os = "linux")),
                device_inventory: self.grants.observe,
                source_inventory: self.source_inventory_available(),
                profile_inventory: self.profile_inventory_available(),
                source_browse_online: self.source_inventory_available()
                    && self.grants.online_sources
                    && cfg!(all(feature = "acquisition", target_os = "linux")),
                bounded_run: self.grants.run,
                run_max_input_bytes: MAX_RUN_INPUT_BYTES,
                run_max_result_bytes: MAX_RUN_RESULT_BYTES,
                run_max_tokens: MAX_RUN_TOKENS,
                management_commands: [
                    #[cfg(all(feature = "acquisition", target_os = "linux"))]
                    "preview_pull",
                    #[cfg(all(feature = "acquisition", target_os = "linux"))]
                    "pull",
                    #[cfg(all(feature = "acquisition", target_os = "linux"))]
                    "load_acquired",
                    "load_model",
                    "load_configured",
                    "unload_model",
                    "read_sources",
                    "browse_sources",
                    #[cfg(all(feature = "acquisition", target_os = "linux"))]
                    "inspect_repository",
                    "replace_sources",
                    "read_settings",
                    "update_settings",
                    "read_profile",
                    "create_profile",
                    "copy_profile",
                    "validate_profile",
                    "update_profile",
                    "remove_profile",
                    #[cfg(feature = "serve")]
                    "start_listener",
                    #[cfg(feature = "serve")]
                    "stop_listener",
                    #[cfg(all(feature = "cache", target_os = "linux"))]
                    "inspect_cache",
                    #[cfg(all(feature = "cache", target_os = "linux"))]
                    "verify_cache",
                    #[cfg(all(feature = "cache", target_os = "linux"))]
                    "alias_cache",
                    #[cfg(all(feature = "cache", target_os = "linux"))]
                    "reclaim_cache",
                ]
                .into_iter()
                .filter(|kind| ManagementCommand::kind_allowed(kind, self.grants))
                .filter(|kind| {
                    #[cfg(all(feature = "acquisition", target_os = "linux"))]
                    {
                        !matches!(*kind, "preview_pull" | "pull") || self.acquisition.is_some()
                    }
                    #[cfg(not(all(feature = "acquisition", target_os = "linux")))]
                    {
                        let _ = kind;
                        true
                    }
                })
                .filter(|kind| {
                    !matches!(
                        *kind,
                        "read_profile"
                            | "create_profile"
                            | "copy_profile"
                            | "validate_profile"
                            | "update_profile"
                            | "remove_profile"
                    ) || self.profile_namespace().is_ok()
                })
                .filter(|kind| {
                    !matches!(
                        *kind,
                        "read_sources"
                            | "browse_sources"
                            | "replace_sources"
                            | "inspect_repository"
                    ) || self.management.configuration.is_some()
                })
                .filter(|kind| {
                    !matches!(
                        *kind,
                        "inspect_cache" | "verify_cache" | "alias_cache" | "reclaim_cache"
                    ) || self.cache_maintenance_available()
                })
                .filter(|kind| {
                    *kind != "load_configured"
                        || (crate::client::native_load::CONFIGURED_LOADING_COMPILED
                            && self.management.configuration.is_some()
                            && self
                                .management
                                .cache_root
                                .as_ref()
                                .is_some_and(|root| root.is_absolute()))
                })
                .map(str::to_owned)
                .collect(),
                management_max_page: management::MAX_MANAGEMENT_PAGE,
                management_max_metadata_bytes: management::MAX_MANAGEMENT_METADATA_BYTES,
                configuration_available: self.management.configuration.is_some(),
                cache_context_available: self.management.cache_root.is_some(),
                observations: ObservationCapabilities {
                    stream: ObservationStream::ControlInvalidations,
                    retained_events: OBSERVATION_CAPACITY,
                    max_page: MAX_OBSERVATION_PAGE,
                },
            }));
        }
        self.require(self.grants.observe)?;
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if matches!(
            query,
            Query::ModelNodes { .. } | Query::ModelRegion { .. } | Query::MappingRegion { .. }
        ) {
            self.require(self.grants.private_details)?;
        }
        #[cfg(all(
            feature = "cpu",
            feature = "model-qwen35",
            feature = "state-checkpoint"
        ))]
        if matches!(query, Query::Checkpoint { .. } | Query::Checkpoints {}) {
            self.require(self.grants.private_details)?;
        }
        match query {
            Query::Capabilities => unreachable!("capabilities handled above"),
            Query::Download {} => self.download_view().map(QueryResult::Download),
            Query::ControlSnapshot {} => self
                .control_snapshot()
                .map(|value| QueryResult::ControlSnapshot(Box::new(value))),
            Query::CacheInventory { after, limit } => self
                .cache_inventory(after, limit)
                .map(QueryResult::CacheInventory),
            Query::PartialInventory { offset, limit } => self
                .partial_inventory(offset, limit)
                .map(QueryResult::PartialInventory),
            Query::DeviceInventory {} => self.device_inventory().map(QueryResult::DeviceInventory),
            Query::SourceInventory {} => self.source_inventory().map(QueryResult::SourceInventory),
            Query::ProfileInventory { after, limit } => self
                .profile_inventory(after, limit)
                .map(QueryResult::ProfileInventory),
            Query::Models { after, limit } => {
                self.models_page(after, limit).map(QueryResult::Models)
            }
            Query::Model { reference } => self.inspect_model(reference).map(QueryResult::Model),
            Query::Listener {} => self.listener_view().map(QueryResult::Listener),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::ModelDraft { reference } => self
                .client
                .model_drafts()
                .get(reference)
                .map(|description| QueryResult::ModelDraft {
                    reference,
                    description: description.into(),
                })
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::ModelRevision { reference } => self
                .client
                .model_drafts()
                .revision(reference)
                .map(|description| QueryResult::ModelRevision {
                    reference,
                    description: description.into(),
                })
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::ModelNodes { reference, query } => self
                .client
                .model_drafts()
                .inspect(reference, query)
                .map(QueryResult::ProgramNodes)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::ModelRegion {
                reference,
                nodes,
                query,
            } => self
                .client
                .model_drafts()
                .inspect_region(reference, nodes, query)
                .map(QueryResult::ProgramRegion)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::MappingRegion { reference, query } => self
                .client
                .mapping_drafts()
                .inspect(reference, query)
                .map(QueryResult::ProgramRegion)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::ModelValidation { reference } => self
                .client
                .model_drafts()
                .validate(reference)
                .map(|description| QueryResult::ModelValidation {
                    reference,
                    description: description.into(),
                })
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::ModelRevisions => self
                .client
                .model_drafts()
                .list()
                .map(QueryResult::ModelRevisions)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::MappingDraft { reference } => self
                .client
                .mapping_drafts()
                .get(reference)
                .map(|description| QueryResult::MappingDraft {
                    reference,
                    description: description.into(),
                })
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::MappingRevision { reference } => self
                .client
                .mapping_drafts()
                .revision(reference)
                .map(|description| QueryResult::MappingRevision {
                    reference,
                    description: description.into(),
                })
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::MappingValidation { reference } => self
                .client
                .mapping_drafts()
                .validate(reference)
                .map(|description| QueryResult::MappingValidation {
                    reference,
                    description: description.into(),
                })
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::MappingRevisions => self
                .client
                .mapping_drafts()
                .list()
                .map(QueryResult::MappingRevisions)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Query::Regions => self
                .client
                .regions()
                .map(QueryResult::Regions)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Query::Region { reference } => self
                .client
                .region(reference)
                .and_then(|region| region.snapshot())
                .map(QueryResult::Region)
                .map_err(|error| self.error(error, None)),

            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Query::Preparation { reference } => self
                .client
                .preparation(reference)
                .map(QueryResult::Preparation)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Query::PreparationCommand { key } => self
                .client
                .preparation_command_in(&self.command_scope, &key)
                .map(QueryResult::Preparation)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Query::Preparations {} => self
                .client
                .preparations()
                .map(QueryResult::Preparations)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(
                feature = "cpu",
                feature = "model-qwen35",
                feature = "state-checkpoint"
            ))]
            Query::Checkpoint { reference } => self
                .client
                .checkpoints()
                .get(reference)
                .map(QueryResult::Checkpoint)
                .map_err(|error| self.error(error, None)),
            #[cfg(all(
                feature = "cpu",
                feature = "model-qwen35",
                feature = "state-checkpoint"
            ))]
            Query::Checkpoints {} => self
                .client
                .checkpoints()
                .list()
                .map(QueryResult::Checkpoints)
                .map_err(|error| self.error(error, None)),
            Query::ResourceInspection { query } => self
                .client
                .resources()
                .inspect(query)
                .map(|observation| QueryResult::ResourceInspection(Box::new(observation)))
                .map_err(|error| self.error(error, None)),
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Query::RegionResourceEstimate { reference, rows } => self
                .client
                .resources()
                .estimate_region(reference, rows)
                .map(QueryResult::RegionResourceEstimate)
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
            Query::SavedRecord { reference } => {
                self.require(self.grants.private_details)?;
                self.client
                    .recipes()
                    .get_record(reference)
                    .map(QueryResult::SavedRecord)
                    .map_err(|error| self.error(error, None))
            }
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::SavedModelRecipe { reference } => {
                self.require(self.grants.private_details)?;
                self.client
                    .recipes()
                    .get_model(reference)
                    .map(QueryResult::SavedModelRecipe)
                    .map_err(|error| self.error(error, None))
            }
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Query::SavedMappingRecipe { reference } => {
                self.require(self.grants.private_details)?;
                self.client
                    .recipes()
                    .get_mapping(reference)
                    .map(QueryResult::SavedMappingRecipe)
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
            Query::TaskBinding { name } => self
                .client
                .task_binding(&name)
                .map(QueryResult::TaskBinding)
                .map_err(|error| self.error(error, None)),
            Query::TaskBindings => self
                .client
                .task_bindings()
                .map(QueryResult::TaskBindings)
                .map_err(|error| self.error(error, None)),
            Query::Activation { reference } => self
                .client
                .activation(reference)
                .map(QueryResult::Activation)
                .map_err(|error| self.error(error, None)),
            Query::ActivationCommand { key } => self
                .client
                .activation_command_in(&self.command_scope, &key)
                .map(QueryResult::Activation)
                .map_err(|error| self.error(error, None)),
            Query::Activations => self
                .client
                .activations()
                .map(QueryResult::Activations)
                .map_err(|error| self.error(error, None)),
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
            Command::ControlDownload { .. } => {
                self.require(self.grants.observe && self.grants.control_download)?;
            }
            Command::ActivateTask { .. }
            | Command::DeactivateTask { .. }
            | Command::ActivateTaskKeyed { .. }
            | Command::DeactivateTaskKeyed { .. }
            | Command::ReconcileActivation { .. } => self.require(self.grants.activate)?,
            Command::CancelOperation { .. } => {}
            Command::Management { command } => self.require(command.is_allowed(self.grants))?,
            Command::Run { .. } => self.require(self.grants.run)?,
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Command::PrepareMapping { .. }
            | Command::PrepareMappingKeyed { .. }
            | Command::ReconcilePreparation { .. }
            | Command::ForgetRegion { .. } => self.require(self.grants.prepare)?,
            Command::PrepareTask { .. } | Command::ForgetTask { .. } => {
                self.require(self.grants.prepare)?;
            }
            _ => self.require(self.grants.author)?,
        }
        let drafts = self.client.drafts();
        let result = match command {
            Command::ControlDownload { reference, command } => {
                return self.control_download(reference, command);
            }
            Command::Management { command } => return self.management_command(command),
            Command::Run { request } => return self.run_request(request),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::CreateMappingDraft { definition } => self
                .client
                .mapping_drafts()
                .create(definition)
                .map(CommandResult::Draft),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::EditMappingDraft { reference, edits } => self
                .client
                .mapping_drafts()
                .edit(reference, edits)
                .map(CommandResult::Draft),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::FreezeModelDraft { reference } => self
                .client
                .model_drafts()
                .freeze(reference)
                .map(CommandResult::Revision),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::DeriveModelDraft { reference } => self
                .client
                .model_drafts()
                .derive(reference)
                .map(CommandResult::Draft),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::RemoveModelDraft { reference } => self
                .client
                .model_drafts()
                .remove(reference)
                .map(|()| CommandResult::Removed),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::RemoveModelRevision { reference } => self
                .client
                .model_drafts()
                .remove_revision(reference)
                .map(|()| CommandResult::Removed),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::FreezeMappingDraft { reference } => self
                .client
                .mapping_drafts()
                .freeze(reference)
                .map(CommandResult::Revision),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::DeriveMappingDraft { reference } => self
                .client
                .mapping_drafts()
                .derive(reference)
                .map(CommandResult::Draft),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::RemoveMappingDraft { reference } => self
                .client
                .mapping_drafts()
                .remove(reference)
                .map(|()| CommandResult::Removed),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::RemoveMappingRevision { reference } => self
                .client
                .mapping_drafts()
                .remove_revision(reference)
                .map(|()| CommandResult::Removed),
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Command::ForgetRegion { reference } => self
                .client
                .forget_region(reference)
                .map(|()| CommandResult::Removed),
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Command::PrepareMappingKeyed { key, reference } => self
                .client
                .prepare_mapping_keyed_in(&self.command_scope, &key, reference)
                .map(CommandResult::Preparation),
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Command::ReconcilePreparation { reference } => self
                .client
                .reconcile_preparation(reference)
                .map(CommandResult::Preparation),
            #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
            Command::PrepareMapping { reference } => {
                let operation = self.client.prepare_mapping(reference);
                if let Some(id) = operation.id() {
                    return Ok(CommandResult::Accepted(id));
                }
                return match operation.wait() {
                    Err(error) => Err(self.error(error, None)),
                    Ok(_) => Err(self.error(
                        ServiceError::new(
                            500,
                            "missing_operation_identity",
                            "mapping preparation has no accepted identity",
                        )
                        .into(),
                        None,
                    )),
                };
            }

            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::SaveModelRecipe { key, reference } => self
                .client
                .recipes_in(&self.command_scope)
                .save_model(&key, reference)
                .map(CommandResult::SavedRecipe),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Command::SaveMappingRecipe { key, reference } => self
                .client
                .recipes_in(&self.command_scope)
                .save_mapping(&key, reference)
                .map(CommandResult::SavedRecipe),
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
            Command::ActivateTask {
                name,
                reference,
                expected_generation,
            } => {
                return self.accept_task_operation(self.client.activate_task(
                    name,
                    reference,
                    expected_generation,
                ));
            }
            Command::DeactivateTask { reference } => {
                return self.accept_task_operation(self.client.deactivate_task(reference));
            }
            Command::ActivateTaskKeyed {
                key,
                name,
                reference,
                expected_generation,
            } => self
                .client
                .activate_task_keyed_in(
                    &self.command_scope,
                    &key,
                    &name,
                    reference,
                    expected_generation,
                )
                .map(CommandResult::Activation),
            Command::DeactivateTaskKeyed { key, reference } => self
                .client
                .deactivate_task_keyed_in(&self.command_scope, &key, reference)
                .map(CommandResult::Activation),
            Command::ReconcileActivation { reference } => self
                .client
                .reconcile_activation(reference)
                .map(CommandResult::Activation),
            Command::CancelOperation { id } => {
                let snapshot = self.require_task_operation(id)?;
                self.require(self.operation_mutation_allowed(snapshot.kind))?;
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
    fn accept_task_operation<T>(
        &self,
        operation: crate::service::Operation<T>,
    ) -> Result<CommandResult> {
        if let Some(id) = operation.id() {
            return Ok(CommandResult::Accepted(id));
        }
        match operation.wait() {
            Err(error) => Err(self.error(error, None)),
            Ok(_) => Err(self.error(
                ServiceError::new(
                    500,
                    "missing_operation_identity",
                    "task operation has no accepted identity",
                )
                .into(),
                None,
            )),
        }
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
    fn operation_mutation_allowed(&self, kind: OperationKind) -> bool {
        if let Some(allowed) = self.management_permission(kind) {
            return allowed;
        }
        match kind {
            OperationKind::Run => self.grants.run,
            OperationKind::ActivateTask | OperationKind::DeactivateTask => self.grants.activate,
            OperationKind::PrepareTask | OperationKind::PrepareMapping => self.grants.prepare,
            _ => false,
        }
    }
    fn require_task_operation(&self, id: OperationId) -> Result<crate::service::OperationSnapshot> {
        let snapshot = self
            .client
            .operations()
            .get(id)
            .map_err(|error| self.error(error, Some(id)))?;
        if let Some(allowed) = self.management_permission(snapshot.kind) {
            self.require(allowed)?;
            return Ok(snapshot);
        }
        if snapshot.kind == OperationKind::Run {
            self.require(self.grants.run)?;
            return Ok(snapshot);
        }
        if !matches!(
            snapshot.kind,
            OperationKind::PrepareTask
                | OperationKind::PrepareMapping
                | OperationKind::ActivateTask
                | OperationKind::DeactivateTask
        ) {
            return Err(self.error(
                ServiceError::new(
                    403,
                    "operation_scope_denied",
                    "this adapter does not expose this operation kind",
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
                Ok(RetainedValue::TaskBinding(binding)) => {
                    TaskOperationState::BindingSucceeded(binding.clone())
                }
                #[cfg(all(feature = "cpu", feature = "cache", target_os = "linux"))]
                Ok(RetainedValue::Region(region)) => {
                    TaskOperationState::RegionSucceeded(region.clone())
                }
                Ok(RetainedValue::Run(result)) => {
                    self.require(self.grants.run && self.grants.private_details)?;
                    TaskOperationState::RunSucceeded(RunOutput::from(result.as_ref()))
                }
                Ok(value) => {
                    if let Some(outcome) = self.management_outcome(value)? {
                        return Ok(TaskOperation {
                            id,
                            durability: Durability::Ephemeral,
                            cancellation_requested: snapshot.cancellation_requested,
                            state: TaskOperationState::ManagementSucceeded(outcome),
                        });
                    }
                    return Err(self.error(
                        ServiceError::new(
                            500,
                            "invalid_task_result",
                            "task operation retained an incompatible result",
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
        self.grants.error(error, operation)
    }
}

impl Grants {
    pub(super) fn error(&self, error: ControlError, operation: Option<OperationId>) -> ErrorInfo {
        let private_detail = self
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
