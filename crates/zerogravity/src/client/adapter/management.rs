//! Native management projection; the Service retains work and original outcomes.
use super::*;
use crate::client::{ConfigurationTarget, ModelReference, SettingChange, SourceQuery};
use std::{net::SocketAddr, path::PathBuf};

pub const MAX_MANAGEMENT_PAGE: usize = 64;
pub const MAX_MANAGEMENT_TEXT_BYTES: usize = 16 * 1024;
pub const MAX_MANAGEMENT_METADATA_BYTES: usize = 256 * 1024;

/// Trusted host context. Wire requests cannot select configuration or cache roots.
#[derive(Clone, Debug, Default)]
pub struct ManagementContext {
    pub configuration: Option<ConfigurationTarget>,
    pub cache_root: Option<PathBuf>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ManagementCommand {
    PreviewPull {
        request: AcquisitionRequest,
        #[serde(default)]
        offline: bool,
    },
    Pull {
        request: AcquisitionRequest,
        consent: bool,
    },
    LoadAcquired {
        observed: OperationId,
    },
    LoadModel {
        source: String,
    },
    LoadConfigured {
        source: Option<String>,
        #[serde(default)]
        require_single: bool,
    },
    UnloadModel {
        reference: ModelReference,
    },
    ReadSources,
    BrowseSources {
        query: SourceBrowseRequest,
    },
    InspectRepository {
        locator: String,
        #[serde(default)]
        offline: bool,
    },
    ReplaceSources {
        observed: OperationId,
        entries: Vec<SourceDefinition>,
    },
    ReadSettings,
    UpdateSettings {
        observed: OperationId,
        change: SettingsChange,
    },
    ReadProfile {
        name: String,
    },
    CreateProfile {
        name: String,
    },
    CopyProfile {
        observed: OperationId,
        name: String,
    },
    ValidateProfile {
        observed: OperationId,
    },
    UpdateProfile {
        observed: OperationId,
        change: SettingsChange,
    },
    RemoveProfile {
        observed: OperationId,
    },
    StartListener {
        reference: ModelReference,
        address: SocketAddr,
    },
    StopListener {
        reference: ListenerReference,
    },
    InspectCache {
        selector: String,
    },
    VerifyCache {
        selector: String,
    },
    AliasCache {
        digest: String,
        name: String,
    },
    ReclaimCache {
        digest: String,
        apply: bool,
    },
}
impl ManagementCommand {
    pub fn kind_allowed(kind: &str, grants: Grants) -> bool {
        match kind {
            "preview_pull" => grants.preview_acquisition,
            "pull" => grants.acquire,
            "load_acquired" => grants.acquire && grants.manage_models,
            "load_model" | "load_configured" | "unload_model" => grants.manage_models,
            "read_sources" | "browse_sources" | "replace_sources" => grants.manage_sources,
            "inspect_repository" => {
                grants.manage_sources && grants.online_sources && grants.private_details
            }
            "read_settings" | "update_settings" | "read_profile" | "create_profile"
            | "copy_profile" | "validate_profile" | "update_profile" | "remove_profile" => {
                grants.manage_settings
            }
            "start_listener" | "stop_listener" => grants.manage_listeners,
            "inspect_cache" | "verify_cache" | "alias_cache" | "reclaim_cache" => {
                grants.maintain_cache
            }
            _ => false,
        }
    }
    pub fn is_allowed(&self, grants: Grants) -> bool {
        match self {
            Self::PreviewPull { offline, .. } => {
                grants.preview_acquisition && (*offline || grants.online_sources)
            }
            Self::Pull { .. } => grants.acquire,
            Self::LoadAcquired { .. } => grants.acquire && grants.manage_models,
            Self::LoadModel { .. } | Self::LoadConfigured { .. } | Self::UnloadModel { .. } => {
                grants.manage_models
            }
            Self::ReadSources | Self::ReplaceSources { .. } => grants.manage_sources,
            Self::BrowseSources { query } => {
                grants.manage_sources && (!query.online || grants.online_sources)
            }
            Self::InspectRepository { .. } => {
                grants.manage_sources && grants.online_sources && grants.private_details
            }
            Self::ReadSettings
            | Self::UpdateSettings { .. }
            | Self::ReadProfile { .. }
            | Self::CreateProfile { .. }
            | Self::CopyProfile { .. }
            | Self::ValidateProfile { .. }
            | Self::UpdateProfile { .. }
            | Self::RemoveProfile { .. } => grants.manage_settings,
            Self::StartListener { .. } | Self::StopListener { .. } => grants.manage_listeners,
            Self::InspectCache { .. }
            | Self::VerifyCache { .. }
            | Self::AliasCache { .. }
            | Self::ReclaimCache { .. } => grants.maintain_cache,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SettingsChange {
    Set { path: String, yaml: String },
    Unset { path: String },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SourceKind {
    HuggingFace,
    Github,
    Local,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SourceDefinition {
    pub name: String,
    pub kind: SourceKind,
    pub scope: Option<String>,
    pub enabled: bool,
}
impl From<crate::discovery::Kind> for SourceKind {
    fn from(kind: crate::discovery::Kind) -> Self {
        match kind {
            crate::discovery::Kind::HuggingFace => Self::HuggingFace,
            crate::discovery::Kind::Github => Self::Github,
            crate::discovery::Kind::Local => Self::Local,
        }
    }
}
impl From<SourceKind> for crate::discovery::Kind {
    fn from(kind: SourceKind) -> Self {
        match kind {
            SourceKind::HuggingFace => Self::HuggingFace,
            SourceKind::Github => Self::Github,
            SourceKind::Local => Self::Local,
        }
    }
}
impl From<crate::discovery::Source> for SourceDefinition {
    fn from(source: crate::discovery::Source) -> Self {
        Self {
            name: source.name,
            kind: source.kind.into(),
            scope: source.scope,
            enabled: source.enabled,
        }
    }
}
impl From<SourceDefinition> for crate::discovery::Source {
    fn from(source: SourceDefinition) -> Self {
        Self {
            name: source.name,
            kind: source.kind.into(),
            scope: source.scope,
            enabled: source.enabled,
        }
    }
}
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SourceBrowseRequest {
    pub source: String,
    // None retains the original strict request grammar on older hosts. A
    // requested pin is never retried as an unpinned browse on refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_kind: Option<SourceKind>,
    #[serde(default)]
    pub query: String,
    #[serde(default)]
    pub page: usize,
    pub cursor: Option<String>,
    #[serde(default)]
    pub online: bool,
    #[serde(default)]
    pub offline: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ListenerReference {
    pub service_id: u64,
    pub generation: u64,
    pub address: SocketAddr,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ListenerView {
    pub state: String,
    pub reference: Option<ListenerReference>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelView {
    pub references: Vec<ModelReference>,
    pub ready: bool,
    pub admitted_requests: usize,
    pub independent_retirement: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelPage {
    pub models: Vec<ModelView>,
    pub next: Option<u64>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SourceEntry {
    pub name: String,
    pub locator: Option<String>,
    pub curated: Option<String>,
    pub payload_hold: bool,
    pub bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub search: Option<crate::discovery::SearchFacts>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ManagementOutcome {
    PullPreview(AcquisitionPreview),
    Acquired(AcquisitionView),
    Done,
    Models(Vec<ModelReference>),
    Listener {
        reference: ListenerReference,
        model: Option<ModelReference>,
    },
    Settings {
        exists: bool,
        contents: Option<String>,
    },
    Sources(Vec<SourceDefinition>),
    Repository(crate::discovery::Repository),
    Browse {
        source: SourceDefinition,
        query: SourceBrowseRequest,
        entries: Vec<SourceEntry>,
        more: bool,
        next_cursor: Option<String>,
    },
    Cached {
        snapshot: String,
        bytes: u64,
        files: usize,
        payload_verified: bool,
    },
    CacheAlias {
        name: String,
        snapshot: Option<String>,
        changed: bool,
        projection_warning: bool,
    },
    Reclaimed {
        status: String,
        report: Option<ReclaimView>,
        references: Option<usize>,
    },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ReclaimView {
    pub snapshot: String,
    pub retired: bool,
    pub used_before_bytes: u64,
    pub used_after_bytes: Option<u64>,
    pub candidate_files: usize,
    pub candidate_directories: usize,
    pub removed_files: usize,
    pub removed_directories: usize,
    pub retained_blobs: usize,
    pub projection_warning: bool,
}

impl AdapterClient {
    /// A trusted application supplies the Service host's fixed configuration/cache context.
    pub fn with_management(mut self, context: ManagementContext) -> Self {
        self.management = context;
        self
    }
    /// Host-selected inference credential. Never serialized, accepted from
    /// the control wire, or derived from control-plane authentication.
    #[cfg(feature = "serve")]
    pub fn with_inference_api_key(mut self, key: Option<String>) -> crate::Result<Self> {
        crate::serving::auth::validate_key(key.as_deref())?;
        self.inference_api_key = key.map(std::sync::Arc::from);
        Ok(self)
    }

    pub(super) fn invalid_management(&self, message: &'static str) -> ErrorInfo {
        self.error(
            ServiceError::new(400, "invalid_management_request", message).into(),
            None,
        )
    }
    pub(super) fn management_text(&self, text: &str, empty: bool) -> Result<()> {
        if (!empty && text.is_empty())
            || text.len() > MAX_MANAGEMENT_TEXT_BYTES
            || text.chars().any(|c| c == '\0')
        {
            return Err(self.invalid_management(
                "management text is empty, invalid or exceeds its byte limit",
            ));
        }
        Ok(())
    }
    pub(super) fn bounded_management<T: Serialize>(&self, value: T) -> Result<T> {
        let bytes = serde_json::to_vec(&value)
            .map_err(|_| self.invalid_management("management result cannot be encoded"))?;
        if bytes.len() > MAX_MANAGEMENT_METADATA_BYTES {
            return Err(self.invalid_management("management metadata exceeds its byte limit"));
        }
        Ok(value)
    }
    pub(super) fn models_page(&self, after: Option<u64>, limit: usize) -> Result<ModelPage> {
        if !(1..=MAX_MANAGEMENT_PAGE).contains(&limit) {
            return Err(self.invalid_management("model page limit must be between 1 and 64"));
        }
        self.client
            .shared
            .require_open()
            .map_err(|e| self.error(e, None))?;
        let mut snapshots = self
            .client
            .runtime()
            .models()
            .snapshot()
            .map_err(|e| self.error(e.into(), None))?;
        snapshots.sort_by_key(|s| s.registration_id);
        let mut snapshots = snapshots
            .into_iter()
            .filter(|s| after.is_none_or(|id| s.registration_id > id));
        let models: Vec<_> = snapshots
            .by_ref()
            .take(limit)
            .map(|s| self.model_view(s))
            .collect();
        let next = snapshots.next().and_then(|_| {
            models
                .last()
                .and_then(|m| m.references.first())
                .map(|r| r.registration_id)
        });
        self.bounded_management(ModelPage { models, next })
    }
    fn model_view(&self, snapshot: crate::models::ModelSnapshot) -> ModelView {
        ModelView {
            references: snapshot
                .aliases
                .into_iter()
                .map(|alias| ModelReference {
                    alias,
                    registration_id: snapshot.registration_id,
                    service_id: self.client.shared.id,
                })
                .collect(),
            ready: snapshot.capabilities.is_some(),
            admitted_requests: snapshot.admitted_requests,
            independent_retirement: snapshot.independent_retirement,
        }
    }
    pub(super) fn inspect_model(&self, reference: ModelReference) -> Result<ModelView> {
        self.management_text(&reference.alias, false)?;
        let model = self
            .client
            .model(reference)
            .and_then(|m| m.inspect())
            .map_err(|e| self.error(e, None))?;
        self.bounded_management(self.model_view(model))
    }
    #[cfg(feature = "serve")]
    pub(super) fn listener_view(&self) -> Result<ListenerView> {
        use crate::control::ServeSummary;
        let summary = self
            .client
            .runtime()
            .control()
            .serving()
            .map_err(|e| self.error(e.into(), None))?;
        let (state, binding) = match summary {
            ServeSummary::Unavailable => ("unavailable", None),
            ServeSummary::Idle => ("idle", None),
            ServeSummary::Transitioning => ("transitioning", None),
            ServeSummary::Listening { binding, .. } => ("listening", Some(binding)),
            ServeSummary::Finished { binding } => ("finished", Some(binding)),
        };
        Ok(ListenerView {
            state: state.into(),
            reference: binding.map(|b| self.listener_reference(b)),
        })
    }
    #[cfg(not(feature = "serve"))]
    pub(super) fn listener_view(&self) -> Result<ListenerView> {
        Err(self.listener_unavailable())
    }
    #[cfg(not(feature = "serve"))]
    fn listener_unavailable(&self) -> ErrorInfo {
        self.error(
            ServiceError::new(
                400,
                "serve_not_compiled",
                "listener management is not compiled",
            )
            .into(),
            None,
        )
    }
    fn listener_reference(&self, binding: crate::control::ServeBinding) -> ListenerReference {
        ListenerReference {
            service_id: self.client.shared.id,
            generation: binding.generation,
            address: binding.address,
        }
    }
    pub(super) fn configuration_target(&self) -> Result<ConfigurationTarget> {
        self.management
            .configuration
            .clone()
            .ok_or_else(|| self.invalid_management("host has not configured a management document"))
    }
    fn require_existing_local_roots(
        &self,
        previous: &[crate::discovery::Source],
        proposed: &[crate::discovery::Source],
    ) -> Result<()> {
        if proposed.len() > MAX_MANAGEMENT_PAGE {
            return Err(self.invalid_management("too many discovery sources"));
        }
        crate::discovery::validate(proposed).map_err(|error| self.error(error.into(), None))?;
        if proposed.iter().any(|source| {
            source.kind == crate::discovery::Kind::Local
                && !previous
                    .iter()
                    .any(|old| old.kind == source.kind && old.scope == source.scope)
        }) {
            return Err(self.error(
                ServiceError::new(
                    403,
                    "local_source_root_denied",
                    "Configure new local discovery roots through trusted native configuration",
                )
                .into(),
                None,
            ));
        }
        Ok(())
    }
    pub(super) fn update_configuration(
        &self,
        target: ConfigurationTarget,
        snapshot: &crate::client::ConfigurationSnapshot,
        change: SettingsChange,
    ) -> Result<CommandResult> {
        let change = match change {
            SettingsChange::Set { path, yaml } => {
                self.management_text(&path, false)?;
                self.management_text(&yaml, true)?;
                SettingChange::Set { path, yaml }
            }
            SettingsChange::Unset { path } => {
                self.management_text(&path, false)?;
                SettingChange::Unset { path }
            }
        };
        let edit = match &change {
            SettingChange::Set { path, yaml } => crate::configuration::Change::Set { path, yaml },
            SettingChange::Unset { path } => crate::configuration::Change::Unset { path },
            _ => unreachable!("adapter exposes set and unset only"),
        };
        let proposed = crate::configuration::changed(snapshot.path(), snapshot.bytes(), edit)
            .and_then(|bytes| crate::pipelines::parse_document(&bytes))
            .map_err(|error| self.error(error.into(), None))?;
        let previous = snapshot
            .document()
            .map_err(|error| self.error(error.into(), None))?;
        self.require_existing_local_roots(
            &crate::discovery::sources(&previous),
            &crate::discovery::sources(&proposed),
        )?;
        self.accept_task_operation(
            self.client
                .settings(target)
                .update(snapshot.clone(), change),
        )
    }
    /// A fixed cache namespace and grant; individual actions still require platform support.
    pub(super) fn cache_context_available(&self) -> bool {
        cfg!(all(
            feature = "cache",
            any(target_os = "linux", target_os = "macos", windows)
        )) && self.grants.maintain_cache
            && self
                .management
                .cache_root
                .as_ref()
                .is_some_and(|root| root.is_absolute())
    }
    fn cache_root(&self) -> Result<PathBuf> {
        let root =
            self.management.cache_root.clone().ok_or_else(|| {
                self.invalid_management("host has not configured a management cache")
            })?;
        if !root.is_absolute() {
            return Err(self.invalid_management("explicit cache root must be absolute"));
        }
        Ok(root)
    }
    pub(super) fn observed_value(
        &self,
        id: OperationId,
    ) -> Result<std::sync::Arc<crate::service::RetainedValue>> {
        let snapshot = self
            .client
            .operations()
            .get(id)
            .map_err(|e| self.error(e, Some(id)))?;
        match snapshot.state {
            OperationState::Completed(value) => match value.as_ref() {
                Ok(value) => Ok(std::sync::Arc::new(value.clone())),
                Err(error) => Err(self.error(ControlError::Shared(error.clone()), Some(id))),
            },
            _ => Err(self
                .invalid_management("observed operation must have a retained successful terminal")),
        }
    }
    pub(super) fn management_command(&self, command: ManagementCommand) -> Result<CommandResult> {
        self.require(command.is_allowed(self.grants))?;
        match command {
            command @ (ManagementCommand::ReadProfile { .. }
            | ManagementCommand::CreateProfile { .. }
            | ManagementCommand::CopyProfile { .. }
            | ManagementCommand::ValidateProfile { .. }
            | ManagementCommand::UpdateProfile { .. }
            | ManagementCommand::RemoveProfile { .. }) => self.profile_command(command),
            #[cfg(not(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            )))]
            ManagementCommand::PreviewPull { .. }
            | ManagementCommand::Pull { .. }
            | ManagementCommand::LoadAcquired { .. } => Err(self.error(
                ServiceError::new(
                    400,
                    "acquisition_not_compiled",
                    "acquisition is not compiled on this host",
                )
                .into(),
                None,
            )),
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            ManagementCommand::PreviewPull { request, offline } => {
                self.preview_acquisition(request, offline)
            }
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            ManagementCommand::Pull { request, consent } => self.acquire(request, consent),
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            ManagementCommand::LoadAcquired { observed } => self.load_acquired(observed),
            ManagementCommand::LoadModel { source } => {
                self.management_text(&source, false)?;
                let selector = crate::run_policy::SourceSelector::parse(&source)
                    .map_err(|e| self.error(e.into(), None))?;
                if matches!(selector, crate::run_policy::SourceSelector::Http(_)) {
                    return Err(self.invalid_management("model loading requires existing local or cached bytes; acquisition is explicit"));
                }
                self.accept_task_operation(self.client.load(source).start())
            }
            ManagementCommand::LoadConfigured {
                source,
                require_single,
            } => {
                let source = source.filter(|source| !source.trim().is_empty());
                if let Some(source) = &source {
                    self.management_text(source, false)?;
                    crate::client::native_load::configured_route(source.trim())
                        .map_err(|error| self.error(error.into(), None))?;
                }
                let target = self.configuration_target()?;
                let cache_root = self.management.cache_root.clone().ok_or_else(|| {
                    self.invalid_management("host has not configured a management cache")
                })?;
                if !cache_root.is_absolute() {
                    return Err(self.invalid_management("explicit cache root must be absolute"));
                }
                if !crate::client::native_load::CONFIGURED_LOADING_COMPILED {
                    return Err(self.error(
                        ServiceError::new(
                            400,
                            "backend_not_compiled",
                            "canonical configured loading is not compiled",
                        )
                        .into(),
                        None,
                    ));
                }
                self.accept_task_operation(self.client.load_configured_routes(
                    target,
                    cache_root,
                    source,
                    require_single,
                ))
            }
            ManagementCommand::UnloadModel { reference } => {
                self.management_text(&reference.alias, false)?;
                self.accept_task_operation(self.client.unload(reference))
            }
            ManagementCommand::ReadSources => {
                self.accept_task_operation(self.client.sources(self.configuration_target()?).list())
            }
            ManagementCommand::BrowseSources { query } => {
                self.management_text(&query.source, false)?;
                self.management_text(&query.query, true)?;
                if let Some(cursor) = &query.cursor {
                    self.management_text(cursor, false)?;
                }
                if query.page > 1_000_000 {
                    return Err(self.invalid_management("discovery page exceeds its limit"));
                }
                self.accept_task_operation(
                    self.client
                        .sources(self.configuration_target()?)
                        .browse(SourceQuery {
                            source: query.source,
                            expected_kind: query.expected_kind.map(Into::into),
                            query: query.query,
                            page: query.page,
                            cursor: query.cursor,
                            online: query.online,
                            offline: query.offline,
                        }),
                )
            }
            ManagementCommand::ReplaceSources { observed, entries } => {
                if entries.len() > MAX_MANAGEMENT_PAGE {
                    return Err(self.invalid_management("too many discovery sources"));
                }
                for entry in &entries {
                    self.management_text(&entry.name, false)?;
                    if let Some(scope) = &entry.scope {
                        self.management_text(scope, false)?;
                    }
                }
                let value = self.observed_value(observed)?;
                let RetainedValue::Sources(snapshot) = value.as_ref() else {
                    return Err(
                        self.invalid_management("source edits require an observed source snapshot")
                    );
                };
                let entries: Vec<_> = entries.into_iter().map(Into::into).collect();
                self.require_existing_local_roots(snapshot.entries(), &entries)?;
                self.accept_task_operation(
                    self.client
                        .sources(self.configuration_target()?)
                        .replace(snapshot.as_ref().clone(), entries),
                )
            }
            ManagementCommand::InspectRepository { locator, offline } => {
                self.management_text(&locator, false)?;
                let target = self.configuration_target()?;
                #[cfg(all(
                    feature = "acquisition",
                    any(target_os = "linux", target_os = "macos", windows)
                ))]
                {
                    let transport = self
                        .acquisition
                        .as_ref()
                        .and_then(|context| context.transport.clone());
                    self.accept_task_operation(
                        self.client
                            .sources(target)
                            .repository_with_transport(locator, offline, transport),
                    )
                }
                #[cfg(not(all(
                    feature = "acquisition",
                    any(target_os = "linux", target_os = "macos", windows)
                )))]
                {
                    let _ = (target, offline);
                    Err(self.error(
                        ServiceError::new(
                            400,
                            "acquisition_not_compiled",
                            "repository metadata inspection is not compiled",
                        )
                        .into(),
                        None,
                    ))
                }
            }
            ManagementCommand::ReadSettings => self
                .accept_task_operation(self.client.settings(self.configuration_target()?).read()),
            ManagementCommand::UpdateSettings { observed, change } => {
                let value = self.observed_value(observed)?;
                let RetainedValue::Settings(snapshot) = value.as_ref() else {
                    return Err(self.invalid_management(
                        "settings edits require an observed configuration snapshot",
                    ));
                };
                self.update_configuration(self.configuration_target()?, snapshot, change)
            }
            #[cfg(not(feature = "serve"))]
            ManagementCommand::StartListener { .. } | ManagementCommand::StopListener { .. } => {
                Err(self.listener_unavailable())
            }
            #[cfg(feature = "serve")]
            ManagementCommand::StartListener { reference, address } => {
                let model = self
                    .client
                    .model(reference)
                    .map_err(|e| self.error(e, None))?;
                self.accept_task_operation(
                    self.client
                        .serve(&model)
                        .bind(address)
                        .api_key(self.inference_api_key.as_deref().map(str::to_owned))
                        .start(),
                )
            }
            #[cfg(feature = "serve")]
            ManagementCommand::StopListener { reference } => {
                self.require(reference.service_id == self.client.shared.id)?;
                if self.listener_view()?.reference != Some(reference) {
                    return Err(self.error(
                        ServiceError::new(
                            409,
                            "stale_listener",
                            "listener reference no longer names the current listener",
                        )
                        .into(),
                        None,
                    ));
                }
                self.accept_task_operation(self.client.stop_serving(reference.generation))
            }
            #[cfg(not(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            )))]
            ManagementCommand::InspectCache { .. }
            | ManagementCommand::VerifyCache { .. }
            | ManagementCommand::AliasCache { .. }
            | ManagementCommand::ReclaimCache { .. } => {
                self.cache_root()?;
                Err(self.error(
                    ServiceError::new(
                        400,
                        "cache_not_compiled",
                        "cache maintenance is not compiled",
                    )
                    .into(),
                    None,
                ))
            }
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            ManagementCommand::InspectCache { selector } => {
                let selector = self.cache_selector(&selector)?;
                self.accept_task_operation(self.client.inspect_cached(
                    self.cache_root()?,
                    selector,
                    None,
                ))
            }
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            ManagementCommand::VerifyCache { selector } => {
                let selector = self.cache_selector(&selector)?;
                self.accept_task_operation(self.client.verify_cached(
                    self.cache_root()?,
                    selector,
                    None,
                ))
            }
            #[cfg(all(feature = "cache", windows))]
            ManagementCommand::AliasCache { .. } | ManagementCommand::ReclaimCache { .. } => {
                self.cache_root()?;
                Err(self.error(
                    ServiceError::new(
                        400,
                        "unsupported_cache_operation",
                        "cache alias mutation and reclamation are not supported on Windows",
                    )
                    .into(),
                    None,
                ))
            }
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            ManagementCommand::AliasCache { digest, name } => {
                self.cache_digest(&digest)?;
                self.management_text(&name, false)?;
                self.accept_task_operation(self.client.alias_cached(
                    self.cache_root()?,
                    digest,
                    name,
                ))
            }
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            ManagementCommand::ReclaimCache { digest, apply } => {
                self.cache_digest(&digest)?;
                self.accept_task_operation(self.client.reclaim_cached(
                    self.cache_root()?,
                    digest,
                    if apply {
                        crate::cache::ReclaimMode::Apply
                    } else {
                        crate::cache::ReclaimMode::DryRun
                    },
                ))
            }
        }
    }
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    fn cache_digest(&self, digest: &str) -> Result<()> {
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(self.invalid_management("cache target requires an exact SHA256 digest"));
        }
        Ok(())
    }
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    fn cache_selector(&self, selector: &str) -> Result<crate::run_policy::SourceSelector> {
        self.management_text(selector, false)?;
        let selector = crate::run_policy::SourceSelector::parse(selector)
            .map_err(|e| self.error(e.into(), None))?;
        if matches!(selector, crate::run_policy::SourceSelector::Local(_)) {
            return Err(self.invalid_management("cache maintenance requires a cache selector"));
        }
        Ok(selector)
    }
    pub(super) fn management_permission(&self, kind: OperationKind) -> Option<bool> {
        Some(match kind {
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            OperationKind::PullPreview => self.grants.preview_acquisition,
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            OperationKind::Pull => self.grants.acquire,
            OperationKind::Load | OperationKind::Unload | OperationKind::LoadCheck => {
                self.grants.manage_models
            }
            OperationKind::Settings => self.grants.manage_settings,
            OperationKind::Sources | OperationKind::Browse => self.grants.manage_sources,
            OperationKind::Repository => {
                self.grants.manage_sources
                    && self.grants.online_sources
                    && self.grants.private_details
            }
            OperationKind::Serve | OperationKind::StopServing => self.grants.manage_listeners,
            OperationKind::CacheInspection
            | OperationKind::CacheVerification
            | OperationKind::CacheAlias
            | OperationKind::CacheReclamation => self.grants.maintain_cache,
            _ => return None,
        })
    }
    pub(super) fn management_outcome(
        &self,
        value: &RetainedValue,
    ) -> Result<Option<ManagementOutcome>> {
        let outcome = match value {
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            RetainedValue::PullPreview(preview) => {
                ManagementOutcome::PullPreview(self.acquisition_preview(preview)?)
            }
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            RetainedValue::Pulled(source) => {
                ManagementOutcome::Acquired(self.acquisition_view(source)?)
            }
            RetainedValue::Done => ManagementOutcome::Done,
            RetainedValue::Models(models) => {
                if models.len() > MAX_MANAGEMENT_PAGE {
                    return Err(
                        self.invalid_management("loaded model result exceeds its entry limit")
                    );
                }
                ManagementOutcome::Models(models.clone())
            }
            RetainedValue::Serving(binding) => ManagementOutcome::Listener {
                reference: self.listener_reference(*binding),
                model: None,
            },
            RetainedValue::Listener { binding, model } => ManagementOutcome::Listener {
                reference: self.listener_reference(*binding),
                model: Some(model.clone()),
            },
            RetainedValue::Settings(snapshot) => ManagementOutcome::Settings {
                exists: snapshot.exists(),
                contents: if self.grants.private_details {
                    Some(
                        String::from_utf8(snapshot.bytes().to_vec())
                            .map_err(|_| self.invalid_management("configuration is not UTF-8"))?,
                    )
                } else {
                    None
                },
            },
            RetainedValue::Sources(snapshot) => {
                if snapshot.entries().len() > MAX_MANAGEMENT_PAGE {
                    return Err(self.invalid_management("source inventory exceeds its entry limit"));
                }
                ManagementOutcome::Sources(
                    snapshot
                        .entries()
                        .iter()
                        .cloned()
                        .map(|s| {
                            let mut source: SourceDefinition = s.into();
                            if !self.grants.private_details {
                                source.scope = None;
                            }
                            source
                        })
                        .collect(),
                )
            }
            RetainedValue::Browse(page) => {
                if page.result.entries.len() > MAX_MANAGEMENT_PAGE {
                    return Err(self.invalid_management("discovery page exceeds its entry limit"));
                }
                let mut source: SourceDefinition = page.source.clone().into();
                if !self.grants.private_details {
                    source.scope = None;
                }
                ManagementOutcome::Browse {
                    source,
                    query: SourceBrowseRequest {
                        source: page.query.source.clone(),
                        expected_kind: page.query.expected_kind.map(Into::into),
                        query: page.query.query.clone(),
                        page: page.query.page,
                        cursor: page.query.cursor.clone(),
                        online: page.query.online,
                        offline: page.query.offline,
                    },
                    entries: page
                        .result
                        .entries
                        .iter()
                        .map(|e| SourceEntry {
                            name: e.name.clone(),
                            locator: self.grants.private_details.then(|| e.locator.clone()),
                            curated: e.curated.clone(),
                            payload_hold: e.payload_hold,
                            bytes: e.bytes,
                            search: if self.grants.private_details
                                && page.source.kind != crate::discovery::Kind::Local
                            {
                                e.search.clone()
                            } else {
                                None
                            },
                        })
                        .collect(),
                    more: page.result.more,
                    next_cursor: page.result.next_cursor.clone(),
                }
            }
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            RetainedValue::Repository(repository) => {
                ManagementOutcome::Repository(repository.as_ref().clone())
            }
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            RetainedValue::Cached(detail) => ManagementOutcome::Cached {
                snapshot: detail.snapshot.clone(),
                bytes: detail.manifest.total_bytes(),
                files: detail.manifest.entries().len(),
                payload_verified: detail.payload_verified,
            },
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            RetainedValue::CacheAlias(alias) => ManagementOutcome::CacheAlias {
                name: alias.name().into(),
                snapshot: alias.snapshot().map(Into::into),
                changed: alias.changed(),
                projection_warning: alias.projection_warning().is_some(),
            },
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            RetainedValue::Reclaimed(outcome) => {
                use crate::cache::ReclaimOutcome;
                let (status, report, references) = match outcome.as_ref() {
                    ReclaimOutcome::DryRun(report) => ("dry_run", Some(report), None),
                    ReclaimOutcome::Durable(report) => ("durable", Some(report), None),
                    ReclaimOutcome::Incomplete { report, .. } => ("incomplete", Some(report), None),
                    ReclaimOutcome::Busy => ("busy", None, None),
                    ReclaimOutcome::Referenced { references } => {
                        ("referenced", None, Some(*references))
                    }
                };
                ManagementOutcome::Reclaimed {
                    status: status.into(),
                    report: report.map(|r| ReclaimView {
                        snapshot: r.snapshot().into(),
                        retired: r.retired(),
                        used_before_bytes: r.used_before_bytes(),
                        used_after_bytes: r.used_after_bytes(),
                        candidate_files: r.candidate_files(),
                        candidate_directories: r.candidate_directories(),
                        removed_files: r.removed_files(),
                        removed_directories: r.removed_directories(),
                        retained_blobs: r.retained_blobs(),
                        projection_warning: r.by_name_warning().is_some(),
                    }),
                    references,
                }
            }
            _ => return Ok(None),
        };
        self.bounded_management(outcome).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn repository_inspection_requires_combined_grants_and_fixed_context_before_admission() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let (root, context) = context();
        let full = Grants {
            observe: true,
            manage_sources: true,
            online_sources: true,
            private_details: true,
            ..Default::default()
        };
        for grants in [
            Grants {
                manage_sources: false,
                ..full
            },
            Grants {
                online_sources: false,
                ..full
            },
            Grants {
                private_details: false,
                ..full
            },
        ] {
            let adapter = client.restricted(grants).with_management(context.clone());
            let error = adapter
                .command(Command::Management {
                    command: ManagementCommand::InspectRepository {
                        locator: "hf:owner/repository".into(),
                        offline: false,
                    },
                })
                .unwrap_err();
            assert_eq!(error.status, 403);
            let QueryResult::Capabilities(caps) = adapter.query(Query::Capabilities).unwrap()
            else {
                panic!("capabilities")
            };
            assert!(
                !caps
                    .management_commands
                    .iter()
                    .any(|kind| kind == "inspect_repository")
            );
        }
        let missing = client.restricted(full);
        assert!(
            missing
                .command(Command::Management {
                    command: ManagementCommand::InspectRepository {
                        locator: "hf:owner/repository".into(),
                        offline: false
                    },
                })
                .is_err()
        );
        let adapter = client.restricted(full).with_management(context);
        let QueryResult::Capabilities(caps) = adapter.query(Query::Capabilities).unwrap() else {
            panic!("capabilities")
        };
        assert_eq!(
            caps.management_commands
                .iter()
                .any(|kind| kind == "inspect_repository"),
            cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))
        );
        #[cfg(not(all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        )))]
        assert!(
            adapter
                .command(Command::Management {
                    command: ManagementCommand::InspectRepository {
                        locator: "hf:owner/repository".into(),
                        offline: false
                    },
                })
                .is_err()
        );
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        assert!(!root.exists());
        service.shutdown_blocking().unwrap();
    }

    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    #[test]
    fn repository_request_and_exact_metadata_decode_without_execution_features() {
        let command = Command::Management {
            command: ManagementCommand::InspectRepository {
                locator: "gh:owner/repository@refs/heads/main".into(),
                offline: false,
            },
        };
        let encoded = crate::wire::request_command(&command).unwrap();
        let restored = crate::wire::decode_command(encoded.as_object().unwrap().clone()).unwrap();
        assert!(matches!(
            restored,
            Command::Management {
                command: ManagementCommand::InspectRepository { .. }
            }
        ));
        let outcome = ManagementOutcome::Repository(crate::discovery::Repository {
            locator: format!("hf:owner/repository@{}", "1".repeat(40)),
            files: vec![
                crate::discovery::File {
                    path: "nested/model.gguf".into(),
                    bytes: Some(u64::MAX),
                    role: "weights".into(),
                },
                crate::discovery::File {
                    path: "unknown.bin".into(),
                    bytes: None,
                    role: "auxiliary".into(),
                },
            ],
            payload_hold: true,
            curated: None,
        });
        let encoded = crate::wire::encode(&outcome).unwrap();
        assert_eq!(encoded["value"]["files"][0]["bytes"], u64::MAX.to_string());
        let restored: ManagementOutcome = crate::wire::decode_response(encoded).unwrap();
        assert_eq!(
            serde_json::to_value(restored).unwrap(),
            serde_json::to_value(outcome).unwrap()
        );
    }

    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    #[test]
    fn repository_inspection_reuses_original_pinned_metadata_and_retained_operation_without_cache()
    {
        use crate::acquisition::http::{HttpRequest, HttpResponse, HttpTransport};
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize},
        };
        struct Metadata {
            repository: String,
            calls: AtomicUsize,
        }
        impl HttpTransport for Metadata {
            fn get(&self, request: &HttpRequest, _: &AtomicBool) -> crate::Result<HttpResponse> {
                assert!(request.range.is_none());
                let pin = "1".repeat(40);
                let body = match self.calls.fetch_add(1, Ordering::AcqRel) {
                    0 => {
                        assert_eq!(
                            request.url,
                            format!(
                                "https://huggingface.co/api/models/{}/revision/main",
                                self.repository
                            )
                        );
                        serde_json::json!({"sha":pin})
                    }
                    1 => {
                        assert_eq!(
                            request.url,
                            format!(
                                "https://huggingface.co/api/models/{}/tree/{pin}?recursive=true&expand=false&limit=1000",
                                self.repository
                            )
                        );
                        serde_json::Value::Array((0..65).map(|index| {
                            if index == 0 {serde_json::json!({"type":"file","path":format!("model-{index:02}.gguf"),"size":u64::MAX})}
                            else {serde_json::json!({"type":"file","path":format!("model-{index:02}.gguf")})}
                        }).collect())
                    }
                    _ => panic!("unexpected metadata/payload request"),
                };
                Ok(HttpResponse {
                    status: 200,
                    headers: Default::default(),
                    body: Box::new(std::io::Cursor::new(serde_json::to_vec(&body).unwrap())),
                })
            }
            fn head(&self, _: &HttpRequest, _: &AtomicBool) -> crate::Result<HttpResponse> {
                panic!("repository inspection cannot HEAD payloads")
            }
        }
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let (root, context) = context();
        let held = crate::targets::MODEL_TARGETS
            .iter()
            .find(|target| target.payload_hold && target.repository.is_some())
            .unwrap();
        let repository = held.repository.unwrap();
        let metadata = Arc::new(Metadata {
            repository: repository.into(),
            calls: AtomicUsize::new(0),
        });
        let mut acquisition = AcquisitionContext::new(crate::cache::CacheOptions::new(
            Some(root.join("unused-cache")),
            1024 * 1024,
        ));
        acquisition.transport = Some(metadata.clone());
        let grants = Grants {
            observe: true,
            manage_sources: true,
            online_sources: true,
            private_details: true,
            ..Default::default()
        };
        let adapter = client
            .restricted(grants)
            .with_management(context.clone())
            .with_acquisition(acquisition);
        let id = accepted(
            &adapter,
            ManagementCommand::InspectRepository {
                locator: format!("hf:{repository}"),
                offline: false,
            },
        );
        let TaskOperationState::ManagementSucceeded(ManagementOutcome::Repository(result)) =
            terminal(&adapter, id)
        else {
            panic!("repository result")
        };
        assert_eq!(
            result.locator,
            format!("hf:{repository}@{}", "1".repeat(40))
        );
        assert_eq!(result.files.len(), 65);
        assert_eq!(result.files[0].bytes, Some(u64::MAX));
        assert_eq!(result.files[1].bytes, None);
        assert!(result.payload_hold);
        assert_eq!(result.curated.as_deref(), Some(held.slug));
        assert_eq!(metadata.calls.load(Ordering::Acquire), 2);
        assert!(!root.exists());
        assert_eq!(
            client.operations().get(id).unwrap().kind,
            OperationKind::Repository
        );
        for grants in [
            Grants {
                manage_sources: false,
                ..grants
            },
            Grants {
                online_sources: false,
                ..grants
            },
            Grants {
                private_details: false,
                ..grants
            },
        ] {
            let denied = client.restricted(grants).with_management(context.clone());
            assert_eq!(
                denied.query(Query::Operation { id }).unwrap_err().status,
                403
            );
            assert_eq!(
                denied
                    .command(Command::CancelOperation { id })
                    .unwrap_err()
                    .status,
                403
            );
        }
        assert!(matches!(
            terminal(&adapter, id),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Repository(_))
        ));
        assert_eq!(metadata.calls.load(Ordering::Acquire), 2);
        let offline = accepted(
            &adapter,
            ManagementCommand::InspectRepository {
                locator: format!("hf:{repository}"),
                offline: true,
            },
        );
        assert!(matches!(
            terminal(&adapter, offline),
            TaskOperationState::Failed(_)
        ));
        assert_eq!(metadata.calls.load(Ordering::Acquire), 2);
        let large = crate::discovery::Repository {
            locator: format!("hf:{repository}@{}", "1".repeat(40)),
            files: vec![crate::discovery::File {
                path: "x".repeat(MAX_MANAGEMENT_METADATA_BYTES),
                bytes: None,
                role: "auxiliary".into(),
            }],
            payload_hold: true,
            curated: None,
        };
        assert!(
            adapter
                .management_outcome(&RetainedValue::Repository(Arc::new(large)))
                .is_err()
        );
        service.shutdown_blocking().unwrap();
        assert!(matches!(
            terminal(&adapter, id),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Repository(_))
        ));
        assert!(!root.exists());
    }

    fn accepted(adapter: &AdapterClient, command: ManagementCommand) -> OperationId {
        match adapter.command(Command::Management { command }).unwrap() {
            CommandResult::Accepted(id) => id,
            _ => panic!("management command did not retain an operation"),
        }
    }
    fn terminal(adapter: &AdapterClient, id: OperationId) -> TaskOperationState {
        for _ in 0..1000 {
            match adapter.query(Query::Operation { id }).unwrap() {
                QueryResult::Operation(operation) => match operation.state {
                    TaskOperationState::Queued | TaskOperationState::Running => {
                        std::thread::sleep(std::time::Duration::from_millis(2))
                    }
                    state => return state,
                },
                _ => panic!("wrong operation result"),
            }
        }
        panic!("management operation did not complete");
    }
    fn context() -> (PathBuf, ManagementContext) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zg-adapter-management-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let target = ConfigurationTarget::new(root.join("config.yaml"), true).unwrap();
        (
            root,
            ManagementContext {
                configuration: Some(target),
                cache_root: None,
            },
        )
    }
    fn cache_commands() -> Vec<ManagementCommand> {
        let digest = "a".repeat(64);
        vec![
            ManagementCommand::InspectCache {
                selector: format!("sha256:{digest}"),
            },
            ManagementCommand::VerifyCache {
                selector: format!("sha256:{digest}"),
            },
            ManagementCommand::AliasCache {
                digest: digest.clone(),
                name: "cached-model".into(),
            },
            ManagementCommand::ReclaimCache {
                digest: digest.clone(),
                apply: false,
            },
            ManagementCommand::ReclaimCache {
                digest,
                apply: true,
            },
        ]
    }
    #[test]
    fn cache_maintenance_requests_remain_portable_closed_and_grant_bound() {
        let grants = Grants {
            maintain_cache: true,
            ..Default::default()
        };
        for command in cache_commands() {
            let value = serde_json::to_value(&command).unwrap();
            let decoded: ManagementCommand = serde_json::from_value(value.clone()).unwrap();
            assert!(decoded.is_allowed(grants));
            assert!(!decoded.is_allowed(Grants::default()));
            assert!(ManagementCommand::kind_allowed(
                value["kind"].as_str().unwrap(),
                grants
            ));
            assert_eq!(serde_json::to_value(decoded).unwrap(), value);
            let mut extra = value;
            extra["cache_root"] = serde_json::json!("/client-selected/root");
            assert!(serde_json::from_value::<ManagementCommand>(extra).is_err());
        }
    }

    #[test]
    fn cache_maintenance_context_and_support_refuse_before_operation_admission() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let (root, mut context) = context();
        context.cache_root = Some(root.join("host-cache"));
        let grants = Grants {
            maintain_cache: true,
            ..Default::default()
        };
        let capability = |adapter: &AdapterClient| {
            let QueryResult::Capabilities(value) = adapter.query(Query::Capabilities).unwrap()
            else {
                panic!("capabilities result")
            };
            value.management_commands
        };
        let available = client.restricted(grants).with_management(context.clone());
        for kind in [
            "inspect_cache",
            "verify_cache",
            "alias_cache",
            "reclaim_cache",
        ] {
            assert_eq!(
                capability(&available).iter().any(|item| item == kind),
                cfg!(all(
                    feature = "cache",
                    any(target_os = "linux", target_os = "macos", windows)
                )) && (!cfg!(windows) || matches!(kind, "inspect_cache" | "verify_cache"))
            );
        }
        #[cfg(all(windows, feature = "cache"))]
        for command in cache_commands().into_iter().filter(|command| {
            matches!(
                command,
                ManagementCommand::AliasCache { .. } | ManagementCommand::ReclaimCache { .. }
            )
        }) {
            let error = available
                .command(Command::Management { command })
                .unwrap_err();
            assert_eq!(error.code.as_ref(), "unsupported_cache_operation");
            assert!(error.operation.is_none());
        }
        let no_grants = client
            .restricted(Grants::default())
            .with_management(context);
        let missing = client.restricted(grants);
        let relative = client
            .restricted(grants)
            .with_management(ManagementContext {
                configuration: None,
                cache_root: Some("relative-cache".into()),
            });
        for adapter in [&no_grants, &missing, &relative] {
            for kind in [
                "inspect_cache",
                "verify_cache",
                "alias_cache",
                "reclaim_cache",
            ] {
                assert!(!capability(adapter).iter().any(|item| item == kind));
            }
            for command in cache_commands() {
                assert!(adapter.command(Command::Management { command }).is_err());
            }
        }
        #[cfg(not(all(
            feature = "cache",
            any(target_os = "linux", target_os = "macos", windows)
        )))]
        for command in cache_commands() {
            let error = available
                .command(Command::Management { command })
                .unwrap_err();
            assert_eq!(error.code.as_ref(), "cache_not_compiled");
            assert!(error.operation.is_none());
        }
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        assert!(!root.exists());
        service.shutdown_blocking().unwrap();
    }

    #[test]
    fn configured_loading_requires_model_grant_fixed_roots_and_cached_selectors_before_dispatch() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let (root, mut context) = context();
        context.cache_root = Some(root.join("host-cache"));
        let command = || Command::Management {
            command: ManagementCommand::LoadConfigured {
                source: None,
                require_single: false,
            },
        };
        let denied = client
            .restricted(Grants::default())
            .with_management(context.clone());
        assert_eq!(denied.command(command()).unwrap_err().status, 403);
        let grants = Grants {
            manage_models: true,
            ..Default::default()
        };
        let no_context = client.restricted(grants);
        assert!(no_context.command(command()).is_err());
        let capability = |adapter: &AdapterClient| {
            let QueryResult::Capabilities(capabilities) =
                adapter.query(Query::Capabilities).unwrap()
            else {
                panic!("capabilities result")
            };
            capabilities
                .management_commands
                .iter()
                .any(|kind| kind == "load_configured")
        };
        assert!(!capability(&denied));
        assert!(!capability(&no_context));
        let no_cache = client
            .restricted(grants)
            .with_management(ManagementContext {
                configuration: context.configuration.clone(),
                cache_root: None,
            });
        assert!(!capability(&no_cache));
        assert!(no_cache.command(command()).is_err());
        let adapter = client.restricted(grants).with_management(context.clone());
        assert_eq!(
            capability(&adapter),
            crate::client::native_load::CONFIGURED_LOADING_COMPILED
        );
        for source in [
            "/private/model.gguf",
            "alias=../model.gguf",
            "https://example.invalid/model",
        ] {
            let error = adapter
                .command(Command::Management {
                    command: ManagementCommand::LoadConfigured {
                        source: Some(source.into()),
                        require_single: false,
                    },
                })
                .unwrap_err();
            assert_eq!(error.status, 403);
            assert_eq!(error.code.as_ref(), "configured_source_denied");
        }
        let relative = client
            .restricted(grants)
            .with_management(ManagementContext {
                cache_root: Some("relative-cache".into()),
                ..context
            });
        assert!(!capability(&relative));
        assert!(relative.command(command()).is_err());
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        assert!(!root.exists());
        assert_eq!(client.runtime().status().loaded_models, 0);
        service.shutdown_blocking().unwrap();
    }

    #[test]
    fn configured_quick_run_refuses_multiple_routes_before_source_or_cache_io() {
        if !crate::client::native_load::CONFIGURED_LOADING_COMPILED {
            return;
        }
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let (root, mut context) = context();
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("config.yaml"),
            "schema: zerogravity.pipeline.v2\nmodel:\n  - {id: first, target: qwen3.5-0.8b, source: ./absent-first.gguf}\n  - {id: second, target: qwen3.5-0.8b, source: ./absent-second.gguf}\n"
        ).unwrap();
        let cache_root = root.join("host-cache");
        context.cache_root = Some(cache_root.clone());
        let adapter = client
            .restricted(Grants {
                observe: true,
                manage_models: true,
                ..Default::default()
            })
            .with_management(context);
        let id = accepted(
            &adapter,
            ManagementCommand::LoadConfigured {
                source: Some(" ".into()),
                require_single: true,
            },
        );
        let TaskOperationState::Failed(error) = terminal(&adapter, id) else {
            panic!("multi-route quick run did not refuse")
        };
        assert_eq!(error.code.as_ref(), "single_route_required");
        assert_eq!(client.runtime().status().loaded_models, 0);
        assert!(!cache_root.exists());
        service.shutdown_blocking().unwrap();
        assert!(matches!(
            terminal(&adapter, id),
            TaskOperationState::Failed(_)
        ));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn online_browse_refuses_same_name_rebound_to_another_provider() {
        use crate::discovery::{Kind, Source};
        let service = crate::Service::embedded_blocking().unwrap();
        let (root, context) = context();
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("config.yaml");
        std::fs::write(&path, crate::configuration::INITIAL).unwrap();
        let edit = |kind, scope: &str| {
            crate::discovery::replace(
                &crate::configuration::ConfigFile::open(path.clone()).unwrap(),
                &[Source {
                    name: "registry".into(),
                    kind,
                    scope: Some(scope.into()),
                    enabled: true,
                }],
            )
            .unwrap();
        };
        let adapter = service
            .client()
            .restricted(Grants {
                observe: true,
                manage_sources: true,
                online_sources: true,
                private_details: true,
                ..Default::default()
            })
            .with_management(context);
        // Exact repository scopes keep this test free of network IO even if
        // the owner check regresses and the wrong online search is dispatched.
        edit(Kind::HuggingFace, "fixture/original");
        let QueryResult::SourceInventory(inventory) =
            adapter.query(Query::SourceInventory {}).unwrap()
        else {
            panic!("inventory")
        };
        let source = &inventory.sources[0];
        let browse = |online| {
            accepted(
                &adapter,
                ManagementCommand::BrowseSources {
                    query: SourceBrowseRequest {
                        source: source.name.clone(),
                        expected_kind: Some(source.kind),
                        online,
                        ..Default::default()
                    },
                },
            )
        };
        edit(Kind::Github, "fixture/replacement");
        assert!(
            matches!(terminal(&adapter, browse(true)), TaskOperationState::Failed(error)
            if error.private_detail.as_deref().is_some_and(|message| message.contains("source provider changed")))
        );
        // This is not a freeze of the original bytes or scope. The same
        // provider can serve its newly configured repository.
        edit(Kind::HuggingFace, "fixture/updated");
        assert!(
            matches!(terminal(&adapter, browse(false)), TaskOperationState::ManagementSucceeded(ManagementOutcome::Browse { entries, query, .. })
            if entries.len() == 1 && entries[0].name == "fixture/updated" && query.expected_kind == Some(SourceKind::HuggingFace))
        );
        service.shutdown_blocking().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn source_browse_pin_is_omitted_for_legacy_requests_and_strictly_typed_when_present() {
        let old = serde_json::json!({"source":"registry","query":"","page":0,"cursor":null,"online":true,"offline":false});
        let mut query: SourceBrowseRequest = serde_json::from_value(old.clone()).unwrap();
        assert_eq!(query.expected_kind, None);
        assert_eq!(serde_json::to_value(&query).unwrap(), old);
        query.expected_kind = Some(SourceKind::Github);
        let mut pinned = serde_json::to_value(query).unwrap();
        assert_eq!(pinned["expected_kind"], "github");
        pinned["expected_kind"] = "other-provider".into();
        assert!(serde_json::from_value::<SourceBrowseRequest>(pinned).is_err());
    }

    #[test]
    fn original_settings_and_source_outcomes_preserve_staleness_and_redaction() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let (root, context) = context();
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("config.yaml");
        std::fs::write(&path, crate::configuration::INITIAL).unwrap();
        crate::discovery::replace(
            &crate::configuration::ConfigFile::open(path.clone()).unwrap(),
            &[crate::discovery::Source {
                name: "private".into(),
                kind: crate::discovery::Kind::Local,
                scope: Some(root.to_string_lossy().into()),
                enabled: true,
            }],
        )
        .unwrap();
        let grants = Grants {
            observe: true,
            manage_settings: true,
            manage_sources: true,
            ..Default::default()
        };
        let adapter = client.restricted(grants).with_management(context.clone());
        let observed = accepted(&adapter, ManagementCommand::ReadSettings);
        assert!(matches!(
            terminal(&adapter, observed),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings {
                exists: true,
                contents: None
            })
        ));
        let update = accepted(
            &adapter,
            ManagementCommand::UpdateSettings {
                observed,
                change: SettingsChange::Set {
                    path: "ui.theme".into(),
                    yaml: "dark".into(),
                },
            },
        );
        assert!(matches!(
            terminal(&adapter, update),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings { .. })
        ));
        let stale = accepted(
            &adapter,
            ManagementCommand::UpdateSettings {
                observed,
                change: SettingsChange::Set {
                    path: "ui.theme".into(),
                    yaml: "light".into(),
                },
            },
        );
        assert!(matches!(
            terminal(&adapter, stale),
            TaskOperationState::Failed(_)
        ));
        assert!(std::fs::read_to_string(&path).unwrap().contains("dark"));
        let observed = accepted(&adapter, ManagementCommand::ReadSources);
        assert!(matches!(
            terminal(&adapter, observed),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Sources(_))
        ));
        let settings = accepted(&adapter, ManagementCommand::ReadSettings);
        terminal(&adapter, settings);
        let before = std::fs::read(&path).unwrap();
        let forbidden = vec![SourceDefinition {
            name: "ungranted".into(),
            kind: SourceKind::Local,
            scope: Some(root.join("ungranted").to_string_lossy().into()),
            enabled: true,
        }];
        for command in [
            ManagementCommand::ReplaceSources {
                observed,
                entries: forbidden.clone(),
            },
            ManagementCommand::UpdateSettings {
                observed: settings,
                change: SettingsChange::Set {
                    path: "sources".into(),
                    yaml: serde_yaml::to_string(&forbidden).unwrap(),
                },
            },
        ] {
            let error = adapter
                .command(Command::Management { command })
                .unwrap_err();
            assert_eq!(error.status, 403);
            assert_eq!(error.code.as_ref(), "local_source_root_denied");
            assert_eq!(std::fs::read(&path).unwrap(), before);
        }
        let replace = accepted(
            &adapter,
            ManagementCommand::ReplaceSources {
                observed,
                entries: vec![SourceDefinition {
                    name: "private-renamed".into(),
                    kind: SourceKind::Local,
                    scope: Some(root.to_string_lossy().into()),
                    enabled: true,
                }],
            },
        );
        let TaskOperationState::ManagementSucceeded(ManagementOutcome::Sources(entries)) =
            terminal(&adapter, replace)
        else {
            panic!("sources not published")
        };
        assert!(entries[0].scope.is_none());
        let detailed = client
            .restricted(Grants {
                private_details: true,
                ..grants
            })
            .with_management(context);
        let TaskOperationState::ManagementSucceeded(ManagementOutcome::Sources(entries)) =
            terminal(&detailed, replace)
        else {
            panic!("sources not retained")
        };
        assert_eq!(entries[0].scope.as_deref(), root.to_str());
        let stale = accepted(
            &adapter,
            ManagementCommand::ReplaceSources {
                observed,
                entries: vec![],
            },
        );
        assert!(matches!(
            terminal(&adapter, stale),
            TaskOperationState::Failed(_)
        ));
        service.shutdown_blocking().unwrap();
        assert!(matches!(
            terminal(&adapter, replace),
            TaskOperationState::ManagementSucceeded(_)
        ));
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn fixed_grants_and_context_reject_before_native_dispatch() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let adapter = client.restricted(Grants {
            observe: true,
            author: true,
            prepare: true,
            ..Default::default()
        });
        let denied = adapter
            .command(Command::Management {
                command: ManagementCommand::ReadSettings,
            })
            .unwrap_err();
        assert_eq!(denied.status, 403);
        assert!(
            adapter
                .query(Query::Models {
                    after: None,
                    limit: 0
                })
                .is_err()
        );
        assert!(
            adapter
                .query(Query::Models {
                    after: None,
                    limit: MAX_MANAGEMENT_PAGE + 1
                })
                .is_err()
        );
        assert!(
            matches!(adapter.query(Query::Models { after: None, limit: 1 }).unwrap(), QueryResult::Models(ModelPage { models, next: None }) if models.is_empty())
        );
        let managed = client.restricted(Grants {
            manage_settings: true,
            manage_models: true,
            manage_sources: true,
            ..Default::default()
        });
        assert!(
            managed
                .command(Command::Management {
                    command: ManagementCommand::ReadSettings
                })
                .is_err()
        );
        assert!(
            managed
                .command(Command::Management {
                    command: ManagementCommand::LoadModel {
                        source: "x".repeat(MAX_MANAGEMENT_TEXT_BYTES + 1)
                    }
                })
                .is_err()
        );
        assert_eq!(
            managed
                .command(Command::Management {
                    command: ManagementCommand::BrowseSources {
                        query: SourceBrowseRequest {
                            source: "hf".into(),
                            online: true,
                            ..Default::default()
                        }
                    }
                })
                .unwrap_err()
                .status,
            403
        );
        let operation = client.settings(context().1.configuration.unwrap()).read();
        let id = operation.id().unwrap();
        operation.wait().unwrap();
        assert_eq!(
            adapter
                .command(Command::CancelOperation { id })
                .unwrap_err()
                .status,
            403
        );
        assert_eq!(
            adapter.query(Query::Operation { id }).unwrap_err().status,
            403
        );
        service.shutdown_blocking().unwrap();
    }
    #[test]
    fn observed_snapshot_cannot_target_a_different_configuration() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let (first_root, first) = context();
        let (second_root, second) = context();
        let grants = Grants {
            observe: true,
            manage_settings: true,
            ..Default::default()
        };
        let first_adapter = client.restricted(grants).with_management(first);
        let observed = accepted(&first_adapter, ManagementCommand::ReadSettings);
        terminal(&first_adapter, observed);
        let second_adapter = client.restricted(grants).with_management(second);
        let operation = accepted(
            &second_adapter,
            ManagementCommand::UpdateSettings {
                observed,
                change: SettingsChange::Set {
                    path: "ui.theme".into(),
                    yaml: "dark".into(),
                },
            },
        );
        assert!(matches!(
            terminal(&second_adapter, operation),
            TaskOperationState::Failed(_)
        ));
        assert!(!first_root.exists());
        assert!(!second_root.exists());
        service.shutdown_blocking().unwrap();
    }
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    #[test]
    fn maintenance_projects_original_verification_alias_and_reclamation() {
        use crate::cache::{
            CacheOptions, CacheStore, CommitOutcome, FileRole, Manifest, ManifestEntry,
            ManifestSource, TransferAdmission,
        };
        use crate::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};
        use sha2::{Digest, Sha256};
        use std::{
            os::unix::fs::DirBuilderExt,
            sync::{Arc, atomic::AtomicBool},
        };
        let (root, _) = context();
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let cache_root = root.join("cache");
        let store =
            CacheStore::open(CacheOptions::new(Some(cache_root.clone()), 8 * 1024 * 1024)).unwrap();
        let bytes = b"{}\n";
        let manifest = Manifest::new(
            ManifestSource::new("local", "adapter-fixture", "immutable-v1").unwrap(),
            vec![
                ManifestEntry::new(
                    "config.json",
                    format!("{:x}", Sha256::digest(bytes)),
                    bytes.len() as u64,
                    FileRole::Config,
                )
                .unwrap(),
            ],
            &Default::default(),
        )
        .unwrap();
        let digest = manifest.digest().unwrap();
        let arbiter = ResourceArbiter::new();
        let resource = PhysicalDeviceKey::new("test-host", "adapter-maintenance").unwrap();
        arbiter
            .register(resource.clone(), 128 * 1024 * 1024)
            .unwrap();
        let admission = TransferAdmission {
            arbiter,
            resource,
            owner: ResourceOwner::new("fixture", "adapter-maintenance").unwrap(),
        };
        let mut transaction = store
            .begin(manifest, &admission, Arc::new(AtomicBool::new(false)))
            .unwrap();
        transaction
            .import_object("config.json", &mut bytes.as_slice())
            .unwrap();
        assert!(matches!(
            transaction.commit(None).unwrap(),
            CommitOutcome::Durable(_)
        ));
        let service = crate::Service::embedded_blocking().unwrap();
        let adapter = service
            .client()
            .restricted(Grants {
                observe: true,
                maintain_cache: true,
                ..Default::default()
            })
            .with_management(ManagementContext {
                configuration: None,
                cache_root: Some(cache_root),
            });
        let inspect = accepted(
            &adapter,
            ManagementCommand::InspectCache {
                selector: format!("sha256:{digest}"),
            },
        );
        assert!(matches!(
            terminal(&adapter, inspect),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Cached {
                payload_verified: false,
                bytes: 3,
                files: 1,
                ..
            })
        ));
        let verify = accepted(
            &adapter,
            ManagementCommand::VerifyCache {
                selector: format!("sha256:{digest}"),
            },
        );
        assert!(matches!(
            terminal(&adapter, verify),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Cached {
                payload_verified: true,
                ..
            })
        ));
        let alias = accepted(
            &adapter,
            ManagementCommand::AliasCache {
                digest: digest.clone(),
                name: "adapter-fixture".into(),
            },
        );
        assert!(matches!(
            terminal(&adapter, alias),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::CacheAlias {
                changed: true,
                ..
            })
        ));
        let dry = accepted(
            &adapter,
            ManagementCommand::ReclaimCache {
                digest: digest.clone(),
                apply: false,
            },
        );
        assert!(
            matches!(terminal(&adapter, dry), TaskOperationState::ManagementSucceeded(ManagementOutcome::Reclaimed { status, report: Some(_), .. }) if status == "dry_run")
        );
        let apply = accepted(
            &adapter,
            ManagementCommand::ReclaimCache {
                digest,
                apply: true,
            },
        );
        assert!(
            matches!(terminal(&adapter, apply), TaskOperationState::ManagementSucceeded(ManagementOutcome::Reclaimed { status, report: Some(_), .. }) if status == "durable")
        );
        service.shutdown_blocking().unwrap();
        assert!(matches!(
            terminal(&adapter, verify),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Cached {
                payload_verified: true,
                ..
            })
        ));
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }
    fn listener_commands() -> Vec<ManagementCommand> {
        vec![
            ManagementCommand::StartListener {
                reference: ModelReference {
                    alias: "selected".into(),
                    registration_id: u64::MAX - 1,
                    service_id: u64::MAX,
                },
                address: "127.0.0.1:0".parse().unwrap(),
            },
            ManagementCommand::StopListener {
                reference: ListenerReference {
                    service_id: u64::MAX,
                    generation: u64::MAX - 1,
                    address: "[::1]:12345".parse().unwrap(),
                },
            },
        ]
    }

    #[test]
    fn listener_requests_remain_portable_closed_and_grant_bound() {
        let grants = Grants {
            manage_listeners: true,
            ..Default::default()
        };
        for command in listener_commands() {
            let value = serde_json::to_value(&command).unwrap();
            let decoded: ManagementCommand = serde_json::from_value(value.clone()).unwrap();
            assert!(decoded.is_allowed(grants));
            assert!(!decoded.is_allowed(Grants::default()));
            assert!(ManagementCommand::kind_allowed(
                value["kind"].as_str().unwrap(),
                grants
            ));
            assert_eq!(serde_json::to_value(decoded).unwrap(), value);
            let mut extra = value;
            extra["api_key"] = serde_json::json!("request-selected");
            assert!(serde_json::from_value::<ManagementCommand>(extra).is_err());
        }
        assert!(matches!(
            serde_json::from_value::<Query>(serde_json::json!({"kind": "listener"})).unwrap(),
            Query::Listener {}
        ));
        assert!(
            serde_json::from_value::<Query>(serde_json::json!({
                "kind": "listener", "service_id": 1
            }))
            .is_err()
        );
    }

    #[test]
    fn listener_support_and_grants_remain_independent() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let observer = client.restricted(Grants {
            observe: true,
            ..Default::default()
        });
        let manager = client.restricted(Grants {
            manage_listeners: true,
            ..Default::default()
        });
        for adapter in [&observer, &manager] {
            let QueryResult::Capabilities(caps) = adapter.query(Query::Capabilities).unwrap()
            else {
                panic!("capabilities")
            };
            assert_eq!(caps.listener_inspection, cfg!(feature = "serve"));
            for kind in ["start_listener", "stop_listener"] {
                assert_eq!(
                    caps.management_commands.iter().any(|value| value == kind),
                    adapter.grants.manage_listeners && cfg!(feature = "serve")
                );
            }
        }
        assert_eq!(manager.query(Query::Listener {}).unwrap_err().status, 403);
        for command in listener_commands() {
            let error = observer
                .command(Command::Management { command })
                .unwrap_err();
            assert_eq!(error.status, 403);
            assert!(error.operation.is_none());
        }
        #[cfg(feature = "serve")]
        assert!(matches!(
            observer.query(Query::Listener {}).unwrap(),
            QueryResult::Listener(ListenerView {
                reference: None,
                ..
            })
        ));
        #[cfg(not(feature = "serve"))]
        {
            let error = observer.query(Query::Listener {}).unwrap_err();
            assert_eq!(error.code.as_ref(), "serve_not_compiled");
            assert!(error.operation.is_none());
            for command in listener_commands() {
                let error = manager
                    .command(Command::Management { command })
                    .unwrap_err();
                assert_eq!(error.code.as_ref(), "serve_not_compiled");
                assert!(error.operation.is_none());
            }
        }
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        service.shutdown_blocking().unwrap();
    }

    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    #[test]
    fn listener_wire_preserves_exact_identities_without_execution_features() {
        for command in listener_commands() {
            let command = Command::Management { command };
            let encoded = crate::wire::request_command(&command).unwrap();
            assert_eq!(
                encoded["command"]["reference"]["service_id"],
                u64::MAX.to_string()
            );
            let decoded =
                crate::wire::decode_command(encoded.as_object().unwrap().clone()).unwrap();
            assert_eq!(
                serde_json::to_value(decoded).unwrap(),
                serde_json::to_value(command).unwrap()
            );
        }
        let query = crate::wire::request_query(&Query::Listener {}).unwrap();
        assert!(matches!(
            crate::wire::decode_query(query.as_object().unwrap().clone()).unwrap(),
            Query::Listener {}
        ));
        let reference = ListenerReference {
            service_id: u64::MAX,
            generation: u64::MAX - 1,
            address: "[::1]:12345".parse().unwrap(),
        };
        let result = QueryResult::Listener(ListenerView {
            state: "listening".into(),
            reference: Some(reference),
        });
        let encoded = crate::wire::encode(&result).unwrap();
        assert_eq!(
            encoded["value"]["reference"]["service_id"],
            u64::MAX.to_string()
        );
        assert_eq!(
            encoded["value"]["reference"]["generation"],
            (u64::MAX - 1).to_string()
        );
        let decoded: QueryResult = crate::wire::decode_response(encoded).unwrap();
        assert_eq!(
            serde_json::to_value(decoded).unwrap(),
            serde_json::to_value(result).unwrap()
        );
        let outcome = ManagementOutcome::Listener {
            reference,
            model: None,
        };
        let encoded = crate::wire::encode(&outcome).unwrap();
        let decoded: ManagementOutcome = crate::wire::decode_response(encoded).unwrap();
        assert_eq!(
            serde_json::to_value(decoded).unwrap(),
            serde_json::to_value(outcome).unwrap()
        );
    }

    #[cfg(feature = "serve")]
    #[test]
    fn listener_boundary_rejects_missing_and_cross_service_references() {
        let first = crate::Service::embedded_blocking().unwrap();
        let second = crate::Service::embedded_blocking().unwrap();
        let adapter = first.client().restricted(Grants {
            observe: true,
            manage_listeners: true,
            ..Default::default()
        });
        let reference = ModelReference {
            alias: "missing".into(),
            registration_id: 1,
            service_id: first.client().shared.id,
        };
        assert!(
            adapter
                .command(Command::Management {
                    command: ManagementCommand::StartListener {
                        reference,
                        address: "0.0.0.0:0".parse().unwrap()
                    }
                })
                .is_err()
        );
        let foreign = ListenerReference {
            service_id: second.client().shared.id,
            generation: 1,
            address: "127.0.0.1:0".parse().unwrap(),
        };
        assert_eq!(
            adapter
                .command(Command::Management {
                    command: ManagementCommand::StopListener { reference: foreign }
                })
                .unwrap_err()
                .status,
            403
        );
        let local = ListenerReference {
            service_id: first.client().shared.id,
            ..foreign
        };
        assert_eq!(
            adapter
                .command(Command::Management {
                    command: ManagementCommand::StopListener { reference: local }
                })
                .unwrap_err()
                .status,
            409
        );
        assert!(matches!(
            adapter.query(Query::Listener {}).unwrap(),
            QueryResult::Listener(ListenerView {
                reference: None,
                ..
            })
        ));
        first.shutdown_blocking().unwrap();
        second.shutdown_blocking().unwrap();
    }
}
