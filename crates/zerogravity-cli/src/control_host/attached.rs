//! Presentation over an existing authenticated Service; no local execution owner.
use super::{
    Selection, profile,
    progress::{self, Observer, Stage},
    work::{
        self, ActionResult, Cancellation, Completed, Observation, Owner, Prompt, Request, Response,
    },
};
use std::{
    sync::{Mutex, atomic::Ordering},
    time::Duration,
};
use zerogravity::{
    Error,
    client::{
        ControlClient, ControlError, ModelReference, OperationId,
        adapter::{
            AcquisitionRequest, Command, CommandResult, ControlRunEvent, DownloadRef, DownloadView,
            ManagementCommand, ManagementOutcome, ProfilePage, Query, QueryResult, RunRequest,
            RunTarget, SettingsChange, SourceBrowseRequest, SourceEntry, SourceKind,
            TaskOperationState,
        },
    },
    runtime::text::ServiceError,
};

pub(crate) const DOWNLOAD_WARNING: &str =
    "Original host download observation unavailable. Refresh to observe again.";

#[derive(Clone)]
pub(crate) struct Attached {
    pub client: ControlClient,
    pub handle: tokio::runtime::Handle,
}
fn failure(error: ControlError) -> ServiceError {
    match error {
        ControlError::Native(error) => {
            ServiceError::new(error.status, "native_control", String::from(error.message))
        }
        ControlError::Transport(_) => ServiceError::new(
            503,
            "native_transport",
            "Native exchange interrupted; command acceptance may be unknown. Refresh the original host before retrying.",
        ),
    }
}
fn acquisition_matches(
    request: &zerogravity::client::adapter::AcquisitionRequest,
    outcome: &ManagementOutcome,
    offline: bool,
) -> bool {
    use zerogravity::client::adapter::{
        AcquisitionPreview, AcquisitionProvider, MAX_ACQUISITION_FILES,
    };
    let hex = |value: &str, digits: usize| {
        value.len() == digits && value.bytes().all(|byte| byte.is_ascii_hexdigit())
    };
    match (request, outcome) {
        (
            AcquisitionRequest::Files { .. } | AcquisitionRequest::Quant { .. },
            ManagementOutcome::PullPreview(AcquisitionPreview::UnresolvedOffline),
        ) => offline,
        (
            AcquisitionRequest::Catalog { .. },
            ManagementOutcome::PullPreview(AcquisitionPreview::Catalog {
                revision, snapshot, ..
            }),
        ) => hex(revision, 40) && hex(snapshot, 64),
        (
            AcquisitionRequest::Files {
                revision: selected, ..
            }
            | AcquisitionRequest::Quant {
                revision: selected, ..
            },
            ManagementOutcome::PullPreview(AcquisitionPreview::Resolved {
                revision,
                total_bytes,
                maximum_bytes,
                file_count,
                files,
            }),
        ) => {
            !offline
                && hex(revision, 40)
                && (!hex(selected, 40) || selected.eq_ignore_ascii_case(revision))
                && (1..=MAX_ACQUISITION_FILES).contains(file_count)
                && total_bytes.is_none_or(|bytes| bytes <= *maximum_bytes)
                && files.as_ref().is_none_or(|files| {
                    files.len() == *file_count
                        && files.iter().all(|file| {
                            zerogravity::artifacts::validate_relative_path(file).is_ok()
                        })
                })
        }
        (request, ManagementOutcome::Acquired(view)) => {
            hex(&view.snapshot, 64)
                && view.selector == format!("sha256:{}", view.snapshot)
                && hex(&view.revision, 40)
                && (1..=MAX_ACQUISITION_FILES).contains(&view.files)
                && match request {
                    AcquisitionRequest::Files {
                        provider,
                        repository,
                        revision,
                        ..
                    }
                    | AcquisitionRequest::Quant {
                        provider,
                        repository,
                        revision,
                        ..
                    } => {
                        revision.eq_ignore_ascii_case(&view.revision)
                            && view
                                .repository
                                .as_ref()
                                .is_none_or(|value| value == repository)
                            && view.provider.as_deref().is_none_or(|value| {
                                value
                                    == match provider {
                                        AcquisitionProvider::HuggingFace => "huggingface",
                                        AcquisitionProvider::Github => "github",
                                    }
                            })
                    }
                    AcquisitionRequest::Catalog { .. } => true,
                }
        }
        _ => false,
    }
}

impl Attached {
    pub fn block_on<T>(&self, future: impl std::future::Future<Output = T>) -> T {
        self.handle.block_on(future)
    }
    pub fn snapshot(
        &self,
    ) -> zerogravity::Result<Box<zerogravity::client::adapter::ControlSnapshot>> {
        self.block_on(self.snapshot_async())
    }
    pub async fn snapshot_async(
        &self,
    ) -> zerogravity::Result<Box<zerogravity::client::adapter::ControlSnapshot>> {
        let result = self
            .client
            .query(Query::ControlSnapshot {})
            .await
            .map_err(|error| Error::State(error.to_string()))?;
        match result {
            QueryResult::ControlSnapshot(snapshot)
                if snapshot.service_id == self.client.service_id() =>
            {
                Ok(snapshot)
            }
            _ => Err(Error::State("Original control snapshot unavailable".into())),
        }
    }
    pub async fn management(&self, command: ManagementCommand) -> ActionResult<OperationId> {
        match self
            .client
            .command(Command::Management { command })
            .await
            .map_err(failure)?
        {
            CommandResult::Accepted(id) => Ok(id),
            _ => Err(Error::State("Unexpected management acceptance".into()).into()),
        }
    }
    pub async fn outcome(
        &self,
        id: OperationId,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        stop: Option<&std::sync::atomic::AtomicBool>,
    ) -> ActionResult<Option<ManagementOutcome>> {
        let mut cancelling = false;
        loop {
            if stop.is_some_and(|stop| stop.load(Ordering::Acquire)) {
                return Ok(None);
            }
            if !cancelling && cancel.is_some_and(|cancel| cancel.load(Ordering::Acquire)) {
                self.client.cancel(id).await.map_err(failure)?;
                cancelling = true;
            }
            match self.client.operation(id).await.map_err(failure)?.state {
                TaskOperationState::Queued | TaskOperationState::Running => {
                    tokio::time::sleep(Duration::from_millis(100)).await
                }
                TaskOperationState::ManagementSucceeded(value) => return Ok(Some(value)),
                TaskOperationState::Failed(error) => return Err(failure(error.into())),
                TaskOperationState::Expired { .. } => {
                    return Err(Error::State(
                        "Original host result expired; refresh before retrying".into(),
                    )
                    .into());
                }
                _ => return Err(Error::State("Unexpected management outcome".into()).into()),
            }
        }
    }
    async fn model(&self, owner: &Owner, require_ready: bool) -> ActionResult<ModelReference> {
        let mut after = None;
        loop {
            let QueryResult::Models(page) = self
                .client
                .query(Query::Models { after, limit: 64 })
                .await
                .map_err(failure)?
            else {
                return Err(Error::State("Unexpected model inventory".into()).into());
            };
            if let Some(reference) = page
                .models
                .into_iter()
                .filter(|model| !require_ready || model.ready)
                .flat_map(|model| model.references)
                .find(|reference| {
                    reference.alias == owner.alias
                        && reference.registration_id == owner.registration
                })
            {
                return Ok(reference);
            }
            match page.next {
                Some(next) if after.is_none_or(|old| next > old) => after = Some(next),
                _ => {
                    return Err(
                        Error::State("Selected registration is no longer ready".into()).into(),
                    );
                }
            }
        }
    }
    pub fn configured_load_available(&self) -> bool {
        self.client.grants().manage_models
            && self
                .client
                .remote_capabilities()
                .is_some_and(|capabilities| {
                    capabilities.configuration_available
                        && capabilities
                            .management_commands
                            .iter()
                            .any(|command| command == "load_configured")
                })
    }
    pub fn download_observation_available(&self) -> bool {
        self.client.grants().observe
            && self
                .client
                .remote_capabilities()
                .is_some_and(|caps| caps.download_observation)
    }
    /// Portable observation only: a minimal native client needs no acquisition owner.
    pub async fn download_async(&self) -> zerogravity::Result<Option<DownloadView>> {
        if !self.download_observation_available() {
            return Ok(None);
        }
        match self.client.query(Query::Download {}).await {
            Ok(QueryResult::Download(None)) => Ok(None),
            Ok(QueryResult::Download(Some(row)))
                if row.reference.service_id == self.client.service_id()
                    && row.reference.id != 0 =>
            {
                Ok(Some(row))
            }
            _ => Err(Error::State(DOWNLOAD_WARNING.into())),
        }
    }
    pub fn download_control_available(&self) -> bool {
        self.download_observation_available()
            && self.client.grants().control_download
            && self
                .client
                .remote_capabilities()
                .is_some_and(|caps| caps.control_download)
    }
    /// Submit once to the original live owner. Success acknowledges the request,
    /// never the executor's eventual pause/cancellation or durable completion.
    pub async fn control_download(
        &self,
        reference: DownloadRef,
        command: zerogravity::control::DownloadCommand,
    ) -> ActionResult<()> {
        if !self.download_control_available()
            || reference.service_id != self.client.service_id()
            || reference.id == 0
        {
            return Err(Error::Unsupported("Download control is unavailable".into()).into());
        }
        match self
            .client
            .command(Command::ControlDownload { reference, command })
            .await
            .map_err(failure)?
        {
            CommandResult::DownloadControlled(observed) if observed == reference => Ok(()),
            _ => Err(Error::State("Unexpected download control acknowledgement".into()).into()),
        }
    }
    pub fn acquisition_available(&self, pull: bool, online: bool) -> bool {
        let grants = self.client.grants();
        let command = if pull { "pull" } else { "preview_pull" };
        grants.observe
            && (if pull {
                grants.acquire
            } else {
                grants.preview_acquisition && (!online || grants.online_sources)
            })
            && self
                .client
                .remote_capabilities()
                .is_some_and(|caps| caps.management_commands.iter().any(|kind| kind == command))
    }
    pub fn acquisition_quant_available(&self) -> bool {
        self.client.grants().observe
            && self
                .client
                .remote_capabilities()
                .is_some_and(|caps| caps.acquisition_quant)
    }
    pub fn acquisition_request_available(
        &self,
        request: &AcquisitionRequest,
        pull: bool,
        online: bool,
    ) -> bool {
        self.acquisition_available(pull, online)
            && (!matches!(request, AcquisitionRequest::Quant { .. })
                || self.acquisition_quant_available())
    }
    async fn acquisition(
        &self,
        request: Request,
        cancellation: &Cancellation,
    ) -> ActionResult<Completed> {
        let (command, pull) = match request {
            Request::PreviewAcquisition { request, offline }
                if self.acquisition_request_available(&request, false, !offline) =>
            {
                (ManagementCommand::PreviewPull { request, offline }, false)
            }
            Request::Acquire {
                request,
                consent: true,
            } if self.acquisition_request_available(&request, true, false) => (
                ManagementCommand::Pull {
                    request,
                    consent: true,
                },
                true,
            ),
            _ => return Err(Error::Unsupported("Acquisition action is unavailable".into()).into()),
        };
        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
            return Ok(Completed::Message(
                "Stopped before acquisition admission".into(),
            ));
        }
        let (submitted, offline) = match &command {
            ManagementCommand::PreviewPull { request, offline } => (request.clone(), *offline),
            ManagementCommand::Pull { request, .. } => (request.clone(), false),
            _ => unreachable!("acquisition dispatch"),
        };
        let operation_id = self.management(command).await?;
        let outcome = self
            .outcome(
                operation_id,
                Some(cancellation.flag().as_ref()),
                Some(cancellation.observer_stop()),
            )
            .await?;
        match outcome {
            Some(outcome @ ManagementOutcome::PullPreview(_))
                if !pull && acquisition_matches(&submitted, &outcome, offline) =>
            {
                Ok(Completed::Acquisition {
                    operation_id,
                    outcome: Box::new(outcome),
                })
            }
            Some(outcome @ ManagementOutcome::Acquired(_))
                if pull && acquisition_matches(&submitted, &outcome, offline) =>
            {
                Ok(Completed::Acquisition {
                    operation_id,
                    outcome: Box::new(outcome),
                })
            }
            None => Ok(Completed::Message(
                "Detached; accepted acquisition remains with the original Service".into(),
            )),
            _ => Err(Error::State("Unexpected original acquisition outcome".into()).into()),
        }
    }
    pub fn listener_command_available(&self, command: &str) -> bool {
        let grants = self.client.grants();
        grants.observe
            && grants.manage_listeners
            && self
                .client
                .remote_capabilities()
                .is_some_and(|caps| caps.management_commands.iter().any(|kind| kind == command))
    }
    async fn listener(
        &self,
        request: Request,
        cancellation: &Cancellation,
    ) -> ActionResult<Completed> {
        let (command, selected) = match request {
            Request::StartListener { owner, address }
                if self.listener_command_available("start_listener") =>
            {
                let reference = self.model(&owner, true).await?;
                (
                    ManagementCommand::StartListener {
                        reference: reference.clone(),
                        address,
                    },
                    Some((reference, address)),
                )
            }
            Request::StopListener(reference)
                if self.listener_command_available("stop_listener") =>
            {
                (ManagementCommand::StopListener { reference }, None)
            }
            _ => return Err(Error::Unsupported("Listener action is unavailable".into()).into()),
        };
        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
            return Ok(Completed::Message(
                "Stopped before request admission".into(),
            ));
        }
        let id = self.management(command).await?;
        match self
            .outcome(
                id,
                Some(cancellation.flag().as_ref()),
                Some(cancellation.observer_stop()),
            )
            .await?
        {
            Some(ManagementOutcome::Listener { reference, model })
                if selected.as_ref().is_some_and(|(expected, address)| {
                    model.as_ref() == Some(expected)
                        && reference.address.ip() == address.ip()
                        && reference.address.port() != 0
                        && (address.port() == 0 || reference.address.port() == address.port())
                }) && reference.service_id == self.client.service_id() =>
            {
                Ok(Completed::Message(format!(
                    "Listening: {}",
                    crate::output::inference_endpoint(reference.address)
                )))
            }
            Some(ManagementOutcome::Done) if selected.is_none() => Ok(Completed::Message(
                "Listener stopped; loaded models retained".into(),
            )),
            None => Ok(Completed::Message(
                "Detached; accepted listener work remains with the original Service".into(),
            )),
            _ => Err(Error::State("Unexpected listener outcome".into()).into()),
        }
    }
    pub fn profile_management_available(&self) -> bool {
        let grants = self.client.grants();
        grants.observe
            && grants.manage_settings
            && grants.private_details
            && self.client.remote_capabilities().is_some_and(|caps| {
                caps.profile_inventory
                    && [
                        "read_profile",
                        "create_profile",
                        "copy_profile",
                        "validate_profile",
                        "update_profile",
                        "remove_profile",
                    ]
                    .iter()
                    .all(|command| caps.management_commands.iter().any(|kind| kind == command))
            })
    }
    /// One actually granted, bounded page from the original profile namespace.
    /// Cursors are exact names, not paths or frontend-host selections.
    pub async fn profile_page(&self, after: Option<&str>) -> zerogravity::Result<ProfilePage> {
        if !self.profile_management_available() {
            return Err(Error::Unsupported("Host profiles are unavailable".into()));
        }
        if after.is_some_and(|name| !profile::valid_name(name)) {
            return Err(Error::Malformed("Invalid host profile cursor".into()));
        }
        let QueryResult::ProfileInventory(page) = self
            .client
            .query(Query::ProfileInventory {
                after: after.map(str::to_owned),
                limit: 32,
            })
            .await
            .map_err(|_| Error::State("Original host profile inventory unavailable".into()))?
        else {
            return Err(Error::State("Unexpected host profile inventory".into()));
        };
        validate_profile_page(&page, after)?;
        Ok(page)
    }

    #[cfg(feature = "tui")]
    async fn read_profile(
        &self,
        name: String,
        cancellation: &Cancellation,
    ) -> ActionResult<Completed> {
        if !profile::valid_name(&name) {
            return Err(Error::Malformed("Invalid host profile name".into()).into());
        }
        let id = self
            .management(ManagementCommand::ReadProfile { name: name.clone() })
            .await?;
        if id.service_id() != self.client.service_id() || id.sequence() == 0 {
            return Err(Error::State("Invalid host profile observation identity".into()).into());
        }
        match self
            .outcome(
                id,
                Some(cancellation.flag().as_ref()),
                Some(cancellation.observer_stop()),
            )
            .await?
        {
            Some(ManagementOutcome::Settings {
                exists,
                contents: Some(contents),
            }) => Ok(Completed::Profile(Box::new(
                profile::Document::from_contents(name, id, exists, &contents)?,
            ))),
            None => Ok(Completed::Message(
                "Detached; accepted profile observation remains with the original Service".into(),
            )),
            _ => Err(Error::State("Original profile contents are unavailable".into()).into()),
        }
    }

    pub fn cache_command_available(&self, command: &str) -> bool {
        let grants = self.client.grants();
        grants.observe
            && grants.maintain_cache
            && self
                .client
                .remote_capabilities()
                .is_some_and(|capabilities| {
                    capabilities.cache_context_available
                        && capabilities
                            .management_commands
                            .iter()
                            .any(|available| available == command)
                })
    }
    pub fn source_browse_available(&self, online: bool) -> bool {
        let grants = self.client.grants();
        grants.observe
            && grants.manage_sources
            && self.client.remote_capabilities().is_some_and(|caps| {
                caps.source_inventory
                    && caps
                        .management_commands
                        .iter()
                        .any(|kind| kind == "browse_sources")
                    && (!online || (grants.online_sources && caps.source_browse_online))
            })
    }
    pub fn source_management_available(&self) -> bool {
        let grants = self.client.grants();
        grants.observe
            && grants.manage_sources
            && grants.private_details
            && self.client.remote_capabilities().is_some_and(|caps| {
                caps.source_inventory
                    && ["read_sources", "replace_sources"].iter().all(|kind| {
                        caps.management_commands
                            .iter()
                            .any(|available| available == kind)
                    })
            })
    }
    async fn sources(
        &self,
        request: Request,
        cancellation: &Cancellation,
    ) -> ActionResult<Completed> {
        if !self.source_management_available() {
            return Err(Error::Unsupported(
                "Source management is unavailable to this connection".into(),
            )
            .into());
        }
        let replacement = match request {
            Request::ReadSources => None,
            Request::ReplaceSources { observed, entries } => Some((observed, entries)),
            _ => {
                return Err(
                    Error::Unsupported("Unexpected source management request".into()).into(),
                );
            }
        };
        let command = if let Some((observed, entries)) = replacement {
            if observed.service_id() != self.client.service_id() {
                return Err(
                    Error::State("Source observation belongs to another Service".into()).into(),
                );
            }
            let original = self.client.operation(observed).await.map_err(failure)?;
            let TaskOperationState::ManagementSucceeded(ManagementOutcome::Sources(original)) =
                original.state
            else {
                return Err(Error::State(
                    "Source edit requires its original completed source observation".into(),
                )
                .into());
            };
            let entries = restore_source_roots(&original, entries)?;
            ManagementCommand::ReplaceSources { observed, entries }
        } else {
            ManagementCommand::ReadSources
        };
        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
            return Ok(Completed::Message(
                "Stopped before request admission".into(),
            ));
        }
        let replacing = matches!(command, ManagementCommand::ReplaceSources { .. });
        let id = self.management(command).await?;
        let Some(outcome) = self
            .outcome(
                id,
                Some(cancellation.flag().as_ref()),
                Some(cancellation.observer_stop()),
            )
            .await?
        else {
            return Ok(Completed::Message(
                "Detached; accepted source configuration work remains with the original Service"
                    .into(),
            ));
        };
        let ManagementOutcome::Sources(entries) = outcome else {
            return Err(Error::State("Unexpected source configuration outcome".into()).into());
        };
        if replacing {
            return Ok(Completed::SourcesUpdated);
        }
        if entries.len() > zerogravity::client::adapter::MAX_MANAGEMENT_PAGE {
            return Err(Error::Limit("Source observation exceeds its entry limit".into()).into());
        }
        let entries = entries
            .into_iter()
            .map(|source| {
                let local = matches!(source.kind, SourceKind::Local);
                work::SourceEdit {
                    name: source.name,
                    kind: match source.kind {
                        SourceKind::Local => zerogravity::discovery::Kind::Local,
                        SourceKind::HuggingFace => zerogravity::discovery::Kind::HuggingFace,
                        SourceKind::Github => zerogravity::discovery::Kind::Github,
                    },
                    scope: if local { None } else { source.scope },
                    enabled: source.enabled,
                }
            })
            .collect();
        Ok(Completed::Discovery(Box::new(
            work::DiscoveryResult::Sources {
                observed: id,
                entries,
            },
        )))
    }
    pub fn repository_available(&self) -> bool {
        let grants = self.client.grants();
        grants.observe
            && grants.manage_sources
            && grants.online_sources
            && grants.private_details
            && self.client.remote_capabilities().is_some_and(|caps| {
                caps.management_commands
                    .iter()
                    .any(|kind| kind == "inspect_repository")
            })
    }
    async fn repository(
        &self,
        locator: String,
        cancellation: &Cancellation,
    ) -> ActionResult<Completed> {
        if !self.repository_available() {
            return Err(Error::Unsupported(
                "Repository inspection is unavailable to this connection".into(),
            )
            .into());
        }
        let locator = work::repository_locator(&locator).ok_or_else(|| {
            Error::Malformed("Expected a supported remote repository locator".into())
        })?;
        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
            return Ok(Completed::Message(
                "Stopped before request admission".into(),
            ));
        }
        let id = self
            .management(ManagementCommand::InspectRepository {
                locator: locator.clone(),
                offline: false,
            })
            .await?;
        let Some(outcome) = self
            .outcome(
                id,
                Some(cancellation.flag().as_ref()),
                Some(cancellation.observer_stop()),
            )
            .await?
        else {
            return Ok(Completed::Message(
                "Detached; accepted repository inspection remains with the original Service".into(),
            ));
        };
        let ManagementOutcome::Repository(result) = outcome else {
            return Err(Error::State("Unexpected repository inspection outcome".into()).into());
        };
        validate_repository_result(&locator, &result)?;
        Ok(Completed::Discovery(Box::new(
            work::DiscoveryResult::Repository { result },
        )))
    }
    async fn browse(
        &self,
        query: SourceBrowseRequest,
        cancellation: &Cancellation,
    ) -> ActionResult<Completed> {
        if !self.source_browse_available(query.online) {
            return Err(Error::Unsupported(
                "Source browsing is unavailable to this connection".into(),
            )
            .into());
        }
        let QueryResult::SourceInventory(inventory) = self
            .client
            .query(Query::SourceInventory {})
            .await
            .map_err(failure)?
        else {
            return Err(Error::State("Unexpected source inventory".into()).into());
        };
        let source = inventory
            .sources
            .into_iter()
            .find(|source| source.name == query.source && source.enabled)
            .ok_or_else(|| Error::State("Selected discovery source is no longer enabled".into()))?;
        if matches!(source.kind, SourceKind::Local) && (query.online || !source.configured) {
            return Err(Error::Unsupported(
                "Local discovery requires a configured host source".into(),
            )
            .into());
        }
        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
            return Ok(Completed::Message(
                "Stopped before request admission".into(),
            ));
        }
        let id = self
            .management(ManagementCommand::BrowseSources {
                query: query.clone(),
            })
            .await?;
        let Some(outcome) = self
            .outcome(
                id,
                Some(cancellation.flag().as_ref()),
                Some(cancellation.observer_stop()),
            )
            .await?
        else {
            return Ok(Completed::Message(
                "Detached; accepted discovery remains with the original Service".into(),
            ));
        };
        let ManagementOutcome::Browse {
            source: observed,
            query: returned,
            entries,
            more,
            next_cursor,
        } = outcome
        else {
            return Err(Error::State("Unexpected source browse outcome".into()).into());
        };
        if observed.name != query.source
            || !observed.enabled
            || observed.kind != source.kind
            || query
                .expected_kind
                .is_some_and(|kind| kind != observed.kind)
            || returned.expected_kind != query.expected_kind
            || returned.source != query.source
            || returned.query != query.query
            || returned.page != query.page
            || returned.cursor != query.cursor
            || returned.online != query.online
            || returned.offline != query.offline
        {
            return Err(Error::State(
                "Source browse outcome does not match the exact request".into(),
            )
            .into());
        }
        let private = self.client.grants().private_details;
        let entries = entries
            .into_iter()
            .map(|mut entry| {
                if !private {
                    entry.search = None;
                }
                browser_source_entry(source.kind, entry)
            })
            .collect::<zerogravity::Result<Vec<_>>>()?;
        Ok(Completed::Discovery(Box::new(
            work::DiscoveryResult::Page {
                source: query.source,
                query: query.query,
                page: query.page,
                cursor: query.cursor,
                online: query.online,
                result: zerogravity::discovery::Page {
                    entries,
                    more,
                    next_cursor,
                },
            },
        )))
    }
    async fn cache(
        &self,
        request: Request,
        cancellation: &Cancellation,
        progress: &Observer,
    ) -> ActionResult<Completed> {
        let (command, kind, digest) = match &request {
            Request::Inspect(digest) => (
                ManagementCommand::InspectCache {
                    selector: format!("sha256:{digest}"),
                },
                "inspect_cache",
                digest,
            ),
            Request::Verify(digest) => (
                ManagementCommand::VerifyCache {
                    selector: format!("sha256:{digest}"),
                },
                "verify_cache",
                digest,
            ),
            Request::Alias { digest, name } => (
                ManagementCommand::AliasCache {
                    digest: digest.clone(),
                    name: name.clone(),
                },
                "alias_cache",
                digest,
            ),
            Request::Reclaim { digest, apply } => (
                ManagementCommand::ReclaimCache {
                    digest: digest.clone(),
                    apply: *apply,
                },
                "reclaim_cache",
                digest,
            ),
            _ => return Err(Error::Unsupported("Unsupported cache request".into()).into()),
        };
        if !self.cache_command_available(kind) {
            return Err(Error::Unsupported(
                "Cache operation is unavailable to this connection".into(),
            )
            .into());
        }
        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
            return Ok(Completed::Message(
                "Stopped before request admission".into(),
            ));
        }
        if matches!(request, Request::Reclaim { apply: true, .. }) {
            progress::stage(progress, Stage::Retiring);
        }
        let id = self.management(command).await?;
        let Some(outcome) = self
            .outcome(
                id,
                Some(cancellation.flag().as_ref()),
                Some(cancellation.observer_stop()),
            )
            .await?
        else {
            return Ok(Completed::Message(
                "Detached; accepted cache work remains with the original Service".into(),
            ));
        };
        let mismatch = || {
            ServiceError::new(
                502,
                "native_cache_result",
                "Original cache result does not match the exact request",
            )
        };
        let (succeeded, message) = match (&request, &outcome) {
            (
                Request::Inspect(_) | Request::Verify(_),
                ManagementOutcome::Cached {
                    snapshot,
                    bytes,
                    files,
                    payload_verified,
                },
            ) if snapshot == digest
                && (!matches!(request, Request::Verify(_)) || *payload_verified) =>
            {
                (
                    true,
                    format!(
                        "{}\nSnapshot: sha256:{snapshot}\n{files} files · {bytes} bytes\nNo execution or remote freshness qualification.",
                        if *payload_verified {
                            "Payloads verified"
                        } else {
                            "Manifest identity checked; payloads not verified"
                        }
                    ),
                )
            }
            (
                Request::Alias { name, .. },
                ManagementOutcome::CacheAlias {
                    name: returned,
                    snapshot: Some(snapshot),
                    changed,
                    projection_warning,
                },
            ) if name == returned && snapshot == digest => (
                true,
                format!(
                    "Alias by-name:{name} {}\nSnapshot: sha256:{snapshot}{}",
                    if *changed { "created" } else { "already bound" },
                    if *projection_warning {
                        "\nBy-name projection needs refresh"
                    } else {
                        ""
                    }
                ),
            ),
            (
                Request::Reclaim { apply, .. },
                ManagementOutcome::Reclaimed {
                    status,
                    report,
                    references,
                },
            ) => {
                if report
                    .as_ref()
                    .is_some_and(|report| report.snapshot != *digest)
                {
                    return Err(mismatch());
                }
                match (status.as_str(), *apply, report) {
                    ("dry_run", false, Some(report)) => (
                        true,
                        format!(
                            "Removal preview; no mutation\nSnapshot: sha256:{digest}\n{} candidate files · {} candidate directories\nApply revalidates exact target.",
                            report.candidate_files, report.candidate_directories
                        ),
                    ),
                    ("durable", true, Some(report)) => (
                        true,
                        format!(
                            "Removal durable\nSnapshot: sha256:{digest}\n{} removed files · {} removed directories{}",
                            report.removed_files,
                            report.removed_directories,
                            if report.projection_warning {
                                "\nBy-name projection needs refresh"
                            } else {
                                ""
                            }
                        ),
                    ),
                    ("busy", _, _) => (
                        false,
                        "Cache removal busy; retry after active readers close".into(),
                    ),
                    ("referenced", _, _) => (
                        false,
                        format!(
                            "Snapshot retained by {} references; none removed",
                            references.ok_or_else(mismatch)?
                        ),
                    ),
                    ("incomplete", true, Some(report)) => (
                        false,
                        format!(
                            "Removal incomplete; {} removed files · {} removed directories. Completed changes were not rolled back; inspect and retry the same digest",
                            report.removed_files, report.removed_directories
                        ),
                    ),
                    _ => return Err(mismatch()),
                }
            }
            _ => return Err(mismatch()),
        };
        Ok(Completed::Cache {
            outcome: Box::new(outcome),
            message,
            succeeded,
        })
    }
    async fn invoke(
        &self,
        reference: ModelReference,
        prompt: Prompt,
        cancellation: &Cancellation,
        response: &Mutex<Response>,
        progress: &Observer,
    ) -> ActionResult<Completed> {
        if reference.service_id() != self.client.service_id() {
            return Err(Error::State("Run reference belongs to another Service".into()).into());
        }
        let owner = Owner {
            alias: reference.alias.clone(),
            registration: reference.registration_id,
        };
        let capabilities = self.client.capabilities().await.map_err(failure)?;
        let QueryResult::ControlSnapshot(snapshot) = self
            .client
            .query(Query::ControlSnapshot {})
            .await
            .map_err(failure)?
        else {
            return Err(Error::State("Original control snapshot unavailable".into()).into());
        };
        let output_tokens = snapshot
            .runtime
            .scheduler
            .as_ref()
            .ok_or_else(|| Error::State("No ready text scheduler".into()))?
            .output_tokens;
        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
            return Ok(Completed::Message(
                "Run skipped after cancellation request".into(),
            ));
        }
        let max_tokens = prompt.token_limit(capabilities.run_max_tokens.min(output_tokens))?;
        if let Some((observed, _)) = prompt.profile {
            if !self.profile_management_available()
                || !self.client.grants().run
                || observed.service_id() != self.client.service_id()
            {
                return Err(Error::Unsupported(
                    "Profile run unavailable to this attachment".into(),
                )
                .into());
            }
            // Validate the reviewed host bytes, not a fresh name lookup. After
            // validation this run owns two values; later edits cannot redirect it.
            let id = self
                .management(ManagementCommand::ValidateProfile { observed })
                .await
                .map_err(profile_failure)?;
            let outcome = self
                .outcome(
                    id,
                    Some(cancellation.flag().as_ref()),
                    Some(cancellation.observer_stop()),
                )
                .await
                .map_err(profile_failure)?;
            if outcome.is_none() {
                return Ok(Completed::Message(
                    "Detached before profile run admission".into(),
                ));
            }
            let Some(ManagementOutcome::Settings {
                exists: true,
                contents: Some(contents),
            }) = outcome
            else {
                return Err(Error::State(
                    "Validated host profile unavailable; no run submitted".into(),
                )
                .into());
            };
            let validated =
                profile::parse(&contents).and_then(|(_, rows)| profile::run_defaults(&rows));
            if validated
                != Some(profile::RunDefaults {
                    chat: prompt.chat,
                    max_tokens,
                })
            {
                return Err(Error::State(
                    "Reviewed run settings no longer match; no run submitted".into(),
                )
                .into());
            }
            if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
                return Ok(Completed::Message(
                    "Profile run skipped before inference admission".into(),
                ));
            }
        }
        progress::stage(progress, Stage::Generating);
        let mut stream = self
            .client
            .run(RunRequest {
                target: RunTarget::Model { reference },
                input: prompt.text,
                chat: prompt.chat,
                max_tokens,
                max_result_bytes: capabilities.run_max_result_bytes.min(1024 * 1024),
            })
            .await
            .map_err(failure)?;
        {
            let mut output = response
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            output.owner = Some(owner);
            output.revision = output.revision.wrapping_add(1);
        }
        loop {
            if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
                stream.close();
                return Ok(Completed::Message(
                    "Cancellation requested; original terminal outcome was not observed".into(),
                ));
            }
            tokio::select! {
                next = stream.next() => match next.map_err(failure)? {
                    Some(ControlRunEvent::Text(text)) => response.lock().unwrap_or_else(std::sync::PoisonError::into_inner).append(&text),
                    Some(ControlRunEvent::Done(result)) => {
                        let mut output = response.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        output.done(&result.text);
                        let message = format!("{} output tokens · {} prompt tokens · {}", result.usage.completion_tokens, result.usage.prompt_tokens, result.finish_reason);
                        #[cfg(feature = "web")]
                        { output.usage = Some(work::Usage { prompt_tokens: result.usage.prompt_tokens, completion_tokens: result.usage.completion_tokens, finish_reason: result.finish_reason }); }
                        return Ok(Completed::Message(message));
                    }
                    None => return Err(Error::State("Original run ended without an observed terminal outcome".into()).into()),
                },
                _ = async {
                    loop {
                        if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) { break; }
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                } => {
                    stream.close();
                    return Ok(Completed::Message("Cancellation requested; original terminal outcome was not observed".into()));
                },
            }
        }
    }
    pub(super) fn perform(
        &self,
        selection: &Selection,
        request: Request,
        cancellation: &Cancellation,
        Observation { response, progress }: Observation<'_>,
    ) -> ActionResult<Completed> {
        self.block_on(async {
            if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
                return Ok(Completed::Message("Stopped before request admission".into()));
            }
            match request {
                request @ (Request::PreviewAcquisition { .. } | Request::Acquire { .. }) =>
                    self.acquisition(request, cancellation).await.map_err(|error| {
                        if error.code == "native_transport" { error } else {
                            ServiceError::new(error.status, "native_acquisition",
                                "Acquisition failed or its outcome was not observed; refresh the original host before any further action.")
                        }
                    }),
                request @ (Request::StartListener { .. } | Request::StopListener(_)) =>
                    self.listener(request, cancellation).await.map_err(|error| {
                        if error.code == "native_transport" { error } else {
                            ServiceError::new(error.status, "native_listener",
                                "Listener work failed or its outcome was not observed; refresh the original host before retrying.")
                        }
                    }),
                request @ (Request::Inspect(_) | Request::Verify(_) | Request::Alias {..} | Request::Reclaim {..}) => self.cache(request,cancellation,progress).await,
                Request::Browse {source,expected_kind,query,page,cursor,online} => self.browse(SourceBrowseRequest {
                    source,expected_kind:expected_kind.map(Into::into),query,page,cursor,online,offline:!online,
                },cancellation).await.map_err(|error| {
                    if error.code == "native_transport" { error } else {
                        ServiceError::new(error.status, "native_discovery",
                            "Original discovery failed or its outcome was not observed; refresh the original host before any further action.")
                    }
                }),
                Request::Repository {locator} => self.repository(locator,cancellation).await.map_err(|error| {
                    if error.code == "native_transport" { error } else {
                        ServiceError::new(error.status,"native_repository",
                            "Original repository inspection failed or its outcome was not observed; refresh before any further action.")
                    }
                }),
                request @ (Request::ReadSources | Request::ReplaceSources {..}) => self.sources(request,cancellation).await.map_err(|error| {
                    if error.code == "native_transport" { error } else {
                        ServiceError::new(error.status,"native_sources",
                            "Source configuration could not be updated or its observation expired; refresh sources before retrying.")
                    }
                }),
                Request::Load {source,prompt,execution} => {
                    let grants = self.client.grants();
                    if execution != super::execution::Execution::default()
                        || !self.configured_load_available()
                        || (prompt.is_some() && !(grants.run && grants.private_details))
                    {
                        return Err(Error::Unsupported("Host-policy loading is unavailable to this request".into()).into());
                    }
                    progress::stage(progress, Stage::Loading);
                    let id = self.management(ManagementCommand::LoadConfigured {
                        source:(!source.trim().is_empty()).then_some(source),
                        require_single:prompt.is_some(),
                    }).await?;
                    let Some(outcome) = self.outcome(id, Some(cancellation.flag().as_ref()), Some(cancellation.observer_stop())).await? else {
                        return Ok(Completed::Message("Detached; accepted loading remains with the original Service".into()));
                    };
                    let ManagementOutcome::Models(mut models) = outcome else {
                        return Err(Error::State("Unexpected configured load outcome".into()).into());
                    };
                    let Some(prompt) = prompt else {
                        return Ok(Completed::Message("Model route set loaded with host policy".into()));
                    };
                    if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
                        return Ok(Completed::Message("Model route set loaded; run skipped after cancellation request".into()));
                    }
                    if models.len() != 1 {
                        return Err(Error::State("Original load did not identify exactly one run target".into()).into());
                    }
                    self.invoke(models.pop().expect("one exact load reference"),prompt,cancellation,response,progress).await
                }
                Request::Invoke { owner, prompt } => {
                    let reference = self.model(&owner, false).await?;
                    self.invoke(reference,prompt,cancellation,response,progress).await
                }
                Request::Unload(owner) => {
                    progress::stage(progress, Stage::Retiring);
                    let reference = self.model(&owner, false).await?;
                    if cancellation.detached() || cancellation.flag().load(Ordering::Acquire) {
                        return Ok(Completed::Message("Stopped before request admission".into()));
                    }
                    let id = self.management(ManagementCommand::UnloadModel { reference }).await?;
                    match self.outcome(id, Some(cancellation.flag().as_ref()), Some(cancellation.observer_stop())).await? {
                        Some(ManagementOutcome::Done) => Ok(Completed::Message(format!("Registration {} retired", owner.registration))),
                        None => Ok(Completed::Message("Detached; accepted work remains with the original Service".into())),
                        _ => Err(Error::State("Unexpected unload outcome".into()).into()),
                    }
                }
                Request::AttachedProfile(action) => {
                    use work::AttachedProfile;
                    if !self.profile_management_available() {
                        return Err(Error::Unsupported("Host profiles are unavailable".into()).into());
                    }
                    let changes = !matches!(&action, AttachedProfile::Validate(_));
                    let removes = matches!(&action, AttachedProfile::Remove(_));
                    let (command, message) = match action {
                        #[cfg(feature = "tui")]
                        AttachedProfile::Read(name) => {
                            // Read completions contain only the safe projection;
                            // no selection or cold/configuration invalidation.
                            return self.read_profile(name, cancellation).await.map_err(profile_failure);
                        }
                        AttachedProfile::Create(name) => (
                            ManagementCommand::CreateProfile { name },
                            "Created host profile",
                        ),
                        AttachedProfile::Copy { observed, name } => (
                            ManagementCommand::CopyProfile { observed, name },
                            "Copied host profile",
                        ),
                        AttachedProfile::Validate(observed) => (
                            ManagementCommand::ValidateProfile { observed },
                            "Valid configuration (cold policy only)",
                        ),
                        AttachedProfile::Remove(observed) => (
                            ManagementCommand::RemoveProfile { observed },
                            "Removed host profile",
                        ),
                        AttachedProfile::Update { observed, key, value } => (
                            ManagementCommand::UpdateProfile {
                                observed,
                                change: match value {
                                    Some(yaml) => SettingsChange::Set { path: key, yaml },
                                    None => SettingsChange::Unset { path: key },
                                },
                            },
                            "Saved host profile",
                        ),
                    };
                    let result = async {
                        let id = self.management(command).await?;
                        let outcome = self.outcome(id, Some(cancellation.flag().as_ref()), Some(cancellation.observer_stop())).await;
                        if changes {
                            selection.configuration_changed();
                        }
                        match outcome? {
                            Some(ManagementOutcome::Done) if removes => Ok(Completed::Message(message.into())),
                            Some(ManagementOutcome::Settings { .. }) if !removes => Ok(Completed::Message(message.into())),
                            None => Ok(Completed::Message("Detached; accepted profile work remains with the original Service".into())),
                            _ => Err(Error::State("Unexpected profile outcome".into()).into()),
                        }
                    }.await;
                    result.map_err(profile_failure)
                }
                Request::AttachedSettings { observed, key, value } => {
                    let change = match value {
                        Some(yaml) => SettingsChange::Set { path: key, yaml },
                        None => SettingsChange::Unset { path: key },
                    };
                    let result = async {
                        let id = self.management(ManagementCommand::UpdateSettings { observed, change }).await?;
                        let outcome = self.outcome(id, Some(cancellation.flag().as_ref()), Some(cancellation.observer_stop())).await;
                        selection.configuration_changed();
                        match outcome? {
                            Some(ManagementOutcome::Settings { .. }) => Ok(Completed::Message("Updated host configuration for future actions".into())),
                            None => Ok(Completed::Message("Detached; accepted configuration work remains with the original Service".into())),
                            _ => Err(Error::State("Unexpected settings outcome".into()).into()),
                        }
                    }.await;
                    result.map_err(|error: ServiceError| {
                        if error.code == "native_transport" { error } else {
                            ServiceError::new(error.status, "native_settings",
                                "Configuration work failed or its observation expired; refresh the host document before retrying.")
                        }
                    })
                }
                _ => Err(Error::Unsupported("This action is unavailable through the attached presentation".into()).into()),
            }
        })
    }
}

fn profile_failure(error: ServiceError) -> ServiceError {
    if error.code == "native_transport" {
        error
    } else {
        ServiceError::new(
            error.status,
            "native_profile",
            "Profile work failed or its observation expired; refresh the selected host document before retrying.",
        )
    }
}

fn validate_profile_page(page: &ProfilePage, after: Option<&str>) -> zerogravity::Result<()> {
    if !profile::valid_name(&page.active)
        || page.entries.len() > 32
        || page.entries.iter().any(|name| {
            !profile::valid_name(name) || after.is_some_and(|after| name.as_str() <= after)
        })
        || page.entries.windows(2).any(|names| names[0] >= names[1])
        || page
            .next
            .as_ref()
            .is_some_and(|next| page.entries.len() != 32 || page.entries.last() != Some(next))
    {
        return Err(Error::State("Invalid host profile inventory".into()));
    }
    Ok(())
}

// Browser observations never carry local selectors, even with private_details.
pub(crate) fn browser_source_entry(
    kind: SourceKind,
    entry: SourceEntry,
) -> zerogravity::Result<zerogravity::discovery::Entry> {
    let component = |value: &str| {
        !value.is_empty()
            && value.len() <= 240
            && !matches!(value, "." | "..")
            && value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
    };
    let remote = !matches!(kind, SourceKind::Local);
    let valid_name = if remote {
        entry
            .name
            .split_once('/')
            .is_some_and(|(owner, name)| component(owner) && component(name))
    } else {
        !entry.name.is_empty()
            && entry.name.len() <= 512
            && !entry
                .name
                .chars()
                .any(|ch| ch.is_control() || matches!(ch, '/' | '\\'))
            && !matches!(entry.name.as_str(), "." | "..")
    };
    if !valid_name {
        return Err(Error::State(
            "Source observation has an invalid display name".into(),
        ));
    }
    let locator = if remote {
        let prefix = if matches!(kind, SourceKind::HuggingFace) {
            "hf"
        } else {
            "gh"
        };
        let expected = format!("{prefix}:{}", entry.name);
        entry
            .locator
            .filter(|locator| locator == &expected)
            .unwrap_or_default()
    } else {
        String::new()
    };
    // Never introduce extra host text for a local or redacted selector.
    let search = if remote && !locator.is_empty() {
        entry
            .search
            .and_then(zerogravity::discovery::SearchFacts::bounded)
    } else {
        None
    };
    Ok(zerogravity::discovery::Entry {
        search,
        name: entry.name,
        locator,
        curated: entry.curated.filter(|slug| component(slug)),
        payload_hold: entry.payload_hold,
        bytes: entry.bytes,
    })
}

fn restore_source_roots(
    original: &[zerogravity::client::adapter::SourceDefinition],
    mut sources: Vec<zerogravity::discovery::Source>,
) -> zerogravity::Result<Vec<zerogravity::client::adapter::SourceDefinition>> {
    use zerogravity::discovery::Kind;
    if sources.len() > zerogravity::client::adapter::MAX_MANAGEMENT_PAGE {
        return Err(Error::Limit("Too many discovery sources".into()));
    }
    for source in &mut sources {
        let previous = original.iter().find(|old| old.name == source.name);
        if source.kind == Kind::Local {
            let old = previous
                .filter(|old| matches!(old.kind, SourceKind::Local))
                .ok_or_else(|| {
                    Error::Unsupported(
                        "Configure local sources from the native client or CLI".into(),
                    )
                })?;
            if source.scope.is_some() {
                return Err(Error::Unsupported(
                    "Local source roots remain with the original host".into(),
                ));
            }
            source.scope.clone_from(&old.scope);
        } else if previous.is_some_and(|old| matches!(old.kind, SourceKind::Local)) {
            return Err(Error::Unsupported(
                "Local sources cannot change provider through the browser".into(),
            ));
        }
    }
    zerogravity::discovery::validate(&sources)?;
    Ok(sources.into_iter().map(Into::into).collect())
}

fn validate_repository_result(
    request: &str,
    result: &zerogravity::discovery::Repository,
) -> zerogravity::Result<()> {
    let invalid = || {
        Error::State(
            "Repository observation does not match the exact request or metadata bounds".into(),
        )
    };
    let (provider, repository, requested) =
        work::repository_identity(request).ok_or_else(invalid)?;
    let (observed_provider, observed_repository, revision) =
        work::repository_identity(&result.locator).ok_or_else(invalid)?;
    let revision = revision.ok_or_else(invalid)?;
    let pin = |value: &str| value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit());
    if provider != observed_provider
        || repository != observed_repository
        || !pin(revision)
        || requested
            .is_some_and(|requested| pin(requested) && !requested.eq_ignore_ascii_case(revision))
        || work::repository_locator(&result.locator).as_deref() != Some(result.locator.as_str())
        || result.files.len() > 4096
        || result.curated.as_ref().is_some_and(|slug| {
            slug.is_empty()
                || slug.len() > 240
                || !slug
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
        })
    {
        return Err(invalid());
    }
    let mut paths = std::collections::BTreeSet::new();
    for file in &result.files {
        validate_repository_path(&file.path)?;
        if !paths.insert(&file.path)
            || file.role.len() > zerogravity::client::adapter::MAX_MANAGEMENT_TEXT_BYTES
            || file.role.chars().any(char::is_control)
        {
            return Err(invalid());
        }
    }
    let encoded = serde_json::to_vec(result).map_err(|_| invalid())?;
    let display_bytes = encoded.len().saturating_add(
        result
            .files
            .iter()
            .filter(|file| file.bytes.is_some())
            .count()
            .saturating_mul(2),
    );
    if display_bytes > zerogravity::client::adapter::MAX_MANAGEMENT_METADATA_BYTES {
        return Err(invalid());
    }
    Ok(())
}
fn validate_repository_path(path: &str) -> zerogravity::Result<()> {
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    {
        zerogravity::cache::paths::validate_relative_path(path)
    }
    #[cfg(not(all(feature = "cache", any(target_os = "linux", target_os = "macos"))))]
    {
        // Same logical path policy for portable metadata-only clients.
        let parts = path.split('/').collect::<Vec<_>>();
        if path.is_empty()
            || path.len() > 4096
            || path.contains('\\')
            || path.chars().any(char::is_control)
            || parts.len() > 64
            || parts
                .iter()
                .any(|part| part.is_empty() || matches!(*part, "." | "..") || part.len() > 255)
        {
            return Err(Error::Malformed("Invalid repository-relative path".into()));
        }
        Ok(())
    }
}
