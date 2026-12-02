//! Presentation adapters over native Service operations and original receipts.
use super::{Document, execution::Execution};
use super::{
    progress::{self, Observer, Stage},
    settings,
};
use crate::resident;
use zerogravity::runtime::text::ServiceError;
pub(super) type ActionResult<T> = std::result::Result<T, ServiceError>;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
#[cfg(any(
    test,
    all(feature = "cache", any(target_os = "linux", target_os = "macos"))
))]
use std::time::Duration;
use zerogravity::{
    Client, Error, control::ControlError, diagnostics::RuntimePhase, run::config::resolve_serving,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Owner {
    pub alias: String,
    pub registration: u64,
}
impl Owner {
    fn model(&self, client: &Client) -> ActionResult<zerogravity::ModelHandle> {
        let model = client
            .resolve(&self.alias)
            .map_err(ControlError::into_service)?;
        if model.reference().registration_id != self.registration {
            return Err(Error::State("Selected registration is no longer ready".into()).into());
        }
        Ok(model)
    }
}

/// Adapter cancellation intent, bridged to the currently admitted native operation.
#[derive(Clone)]
pub(super) struct Cancellation(Arc<CancellationState>);
struct CancellationState {
    client: Option<Client>,
    flag: Arc<AtomicBool>,
    detached: AtomicBool,
    operation: Mutex<Option<zerogravity::client::OperationId>>,
    worker: Mutex<Option<std::thread::Thread>>,
}
impl Cancellation {
    pub fn new(client: Client) -> Self {
        Self(Arc::new(CancellationState {
            client: Some(client),
            flag: Arc::new(AtomicBool::new(false)),
            detached: AtomicBool::new(false),
            operation: Mutex::new(None),
            worker: Mutex::new(None),
        }))
    }
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub fn attached() -> Self {
        Self(Arc::new(CancellationState {
            client: None,
            flag: Arc::new(AtomicBool::new(false)),
            detached: AtomicBool::new(false),
            operation: Mutex::new(None),
            worker: Mutex::new(None),
        }))
    }
    pub(super) fn retire(&self) {
        if self.0.client.is_some() {
            self.request();
        } else {
            self.0.detached.store(true, Ordering::Release);
        }
    }
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub(super) fn detached(&self) -> bool {
        self.0.detached.load(Ordering::Acquire)
    }
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub(super) fn observer_stop(&self) -> &AtomicBool {
        &self.0.detached
    }
    pub fn flag(&self) -> &Arc<AtomicBool> {
        &self.0.flag
    }
    /// Returns whether cancellation had already been requested.
    pub fn request(&self) -> bool {
        let previous = self.flag().swap(true, Ordering::AcqRel);
        if let Some(id) = *self
            .0
            .operation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            && let Some(client) = &self.0.client
        {
            let _ = client.operations().cancel(id);
        }
        if let Some(worker) = &*self
            .0
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            worker.unpark();
        }
        previous
    }
    pub(super) fn wait<T>(&self, operation: zerogravity::service::Operation<T>) -> ActionResult<T> {
        {
            let mut current = self
                .0
                .operation
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *current = operation.id();
            if self.flag().load(Ordering::Acquire) {
                operation.cancel();
            }
        }
        let result = operation.wait().map_err(ControlError::into_service);
        *self
            .0
            .operation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        result
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Prompt {
    pub text: String,
    pub chat: bool,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub(super) profile: Option<(zerogravity::client::OperationId, usize)>,
}
impl Prompt {
    pub fn new(text: String, chat: bool) -> Self {
        Self {
            text,
            chat,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            profile: None,
        }
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn from_profile(
        text: String,
        observed: zerogravity::client::OperationId,
        defaults: super::profile::RunDefaults,
    ) -> Self {
        Self {
            text,
            chat: defaults.chat,
            profile: Some((observed, defaults.max_tokens)),
        }
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub(super) fn token_limit(&self, available: usize) -> ActionResult<usize> {
        match self.profile {
            None => Ok(available),
            Some((_, n)) if (1..=available).contains(&n) => Ok(n),
            Some(_) => Err(ServiceError::new(
                400,
                "profile_run_limit",
                "Profile token limit exceeds the supported run range; no run submitted",
            )),
        }
    }
}

#[cfg(all(
    any(feature = "tui", feature = "web"),
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SourceEdit {
    pub name: String,
    pub kind: zerogravity::discovery::Kind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    pub enabled: bool,
}
#[cfg(all(
    any(feature = "tui", feature = "web"),
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
impl From<SourceEdit> for zerogravity::discovery::Source {
    fn from(source: SourceEdit) -> Self {
        Self {
            name: source.name,
            kind: source.kind,
            scope: source.scope,
            enabled: source.enabled,
        }
    }
}

#[cfg(all(
    any(feature = "tui", feature = "web"),
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum AttachedProfile {
    #[cfg(feature = "tui")]
    Read(String),
    Create(String),
    Copy {
        observed: zerogravity::client::OperationId,
        name: String,
    },
    Validate(zerogravity::client::OperationId),
    Remove(zerogravity::client::OperationId),
    Update {
        observed: zerogravity::client::OperationId,
        key: String,
        value: Option<String>,
    },
}
#[cfg(all(
    any(feature = "tui", feature = "web"),
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
impl AttachedProfile {
    fn title(&self) -> &'static str {
        match self {
            #[cfg(feature = "tui")]
            Self::Read(_) => "Read profile",
            Self::Create(_) => "Create profile",
            Self::Copy { .. } => "Copy profile",
            Self::Validate(_) => "Validate config",
            Self::Remove(_) => "Remove profile",
            Self::Update { .. } => "Save config",
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Request {
    Load {
        source: String,
        prompt: Option<Prompt>,
        execution: Execution,
    },
    Invoke {
        owner: Owner,
        prompt: Prompt,
    },
    Unload(Owner),
    Start(String),
    Stop(u64),
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    StartListener {
        owner: Owner,
        address: std::net::SocketAddr,
    },
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    StopListener(zerogravity::client::adapter::ListenerReference),
    Settings(settings::Action),
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    #[cfg_attr(
        not(feature = "web"),
        allow(
            dead_code,
            reason = "attached cold controls currently have a Web consumer"
        )
    )]
    AttachedSettings {
        observed: zerogravity::client::OperationId,
        key: String,
        value: Option<String>,
    },
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    AttachedProfile(AttachedProfile),
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    ReadSources,
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    ReplaceSources {
        observed: zerogravity::client::OperationId,
        entries: Vec<zerogravity::discovery::Source>,
    },
    Inspect(String),
    Browse {
        source: String,
        expected_kind: Option<zerogravity::discovery::Kind>,
        query: String,
        page: usize,
        cursor: Option<String>,
        online: bool,
    },
    Repository {
        locator: String,
    },
    SaveSources {
        expected: Vec<zerogravity::discovery::Source>,
        entries: Vec<zerogravity::discovery::Source>,
    },

    Verify(String),
    Reclaim {
        digest: String,
        apply: bool,
    },
    Alias {
        digest: String,
        name: String,
    },
    CheckFit {
        source: String,
        device: String,
    },
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    PreviewAcquisition {
        request: zerogravity::client::adapter::AcquisitionRequest,
        offline: bool,
    },
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    Acquire {
        request: zerogravity::client::adapter::AcquisitionRequest,
        consent: bool,
    },
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    Pull(crate::pull::native::Intent),
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    PullPreview(crate::pull::native::Intent),
}
impl Request {
    /// Preview source metadata only; this never grants acquisition consent.
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub fn preview_acquisition(
        request: zerogravity::client::adapter::AcquisitionRequest,
        offline: bool,
    ) -> zerogravity::Result<Self> {
        Ok(Self::PreviewAcquisition {
            request: acquisition_grammar::validate(request, false)?,
            offline,
        })
    }

    /// Only call after explicit acquisition consent, never while prefilling or
    /// previewing a draft. The original host still revalidates policy and holds.
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub fn acquire(
        request: zerogravity::client::adapter::AcquisitionRequest,
    ) -> zerogravity::Result<Self> {
        Ok(Self::Acquire {
            request: acquisition_grammar::validate(request, true)?,
            consent: true,
        })
    }

    /// Shared pre-admission checks for root-free TUI/Web source drafts.
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub fn replace_sources(
        observed: zerogravity::client::OperationId,
        entries: Vec<SourceEdit>,
    ) -> zerogravity::Result<Self> {
        if entries.len() > zerogravity::client::adapter::MAX_MANAGEMENT_PAGE {
            return Err(Error::Limit("Too many discovery sources".into()));
        }
        if entries
            .iter()
            .any(|entry| entry.kind == zerogravity::discovery::Kind::Local && entry.scope.is_some())
        {
            return Err(Error::Unsupported(
                "Local source roots remain with the original host".into(),
            ));
        }
        let entries: Vec<zerogravity::discovery::Source> =
            entries.into_iter().map(Into::into).collect();
        zerogravity::discovery::validate(&entries)?;
        Ok(Self::ReplaceSources { observed, entries })
    }

    pub fn title(&self) -> &'static str {
        match self {
            Self::Load {
                prompt: Some(_), ..
            } => "Load and run",
            Self::Load { .. } => "Load",
            Self::Invoke { .. } => "Run",
            Self::Unload(_) => "Unload",
            Self::Start(_) => "Start listener",
            Self::Stop(_) => "Stop listener",
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Self::StartListener { .. } => "Start listener",
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Self::StopListener(_) => "Stop listener",
            Self::Settings(action) => action.title(),
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Self::AttachedSettings { .. } => "Update host configuration",
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Self::AttachedProfile(action) => action.title(),
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Self::ReadSources => "Read sources",
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Self::ReplaceSources { .. } => "Update sources",
            Self::Inspect(_) => "Inspect snapshot",
            Self::Browse { .. } => "Browse source",
            Self::Repository { .. } => "Inspect repository",
            Self::SaveSources { .. } => "Update sources",
            Self::Verify(_) => "Verify snapshot",
            Self::Reclaim { apply: false, .. } => "Removal preview",
            Self::Reclaim { apply: true, .. } => "Remove snapshot",
            Self::Alias { .. } => "Create alias",
            Self::CheckFit { .. } => "Check device policy",
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Self::PreviewAcquisition { .. } => "Acquisition preview",
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Self::Acquire { .. } => "Acquire source",
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Self::Pull(_) => "Pull model",
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Self::PullPreview(_) => "Pull preview",
        }
    }
    pub fn generates(&self) -> bool {
        matches!(
            self,
            Self::Invoke { .. }
                | Self::Load {
                    prompt: Some(_),
                    ..
                }
        )
    }
}

/// Bounded presentation copy only, independent of the original output stream.
const MAX_DISPLAY_BYTES: usize = 64 * 1024;
#[derive(Clone, Debug, Default)]
pub(crate) struct Response {
    pub owner: Option<Owner>,
    pub text: String,
    pub clipped: bool,
    pub revision: u64,
    #[cfg(feature = "web")]
    pub usage: Option<Usage>,
}
#[cfg(feature = "web")]
#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Usage {
    pub(super) prompt_tokens: usize,
    pub(super) completion_tokens: usize,
    pub(super) finish_reason: String,
}
impl Response {
    pub(super) fn append(&mut self, text: &str) {
        let limit = text
            .len()
            .min(MAX_DISPLAY_BYTES.saturating_sub(self.text.len()));
        let mut end = limit;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        self.text.push_str(&text[..end]);
        self.clipped |= end != text.len();
        self.revision = self.revision.wrapping_add(1);
    }
    pub(super) fn done(&mut self, text: &str) {
        self.text.clear();
        self.clipped = false;
        self.append(text);
    }
}

#[derive(Clone, Debug, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum DiscoveryResult {
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    Sources {
        observed: zerogravity::client::OperationId,
        entries: Vec<SourceEdit>,
    },
    Page {
        source: String,
        query: String,
        page: usize,
        cursor: Option<String>,
        online: bool,
        result: zerogravity::discovery::Page,
    },
    #[cfg(any(
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
        all(
            any(feature = "tui", feature = "web"),
            feature = "native",
            any(target_os = "linux", target_os = "macos")
        )
    ))]
    Repository {
        result: zerogravity::discovery::Repository,
    },
}

pub(crate) enum Completed {
    #[cfg(all(
        feature = "tui",
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    Profile(Box<super::profile::Document>),
    SourcesUpdated,
    Message(String),
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    Acquisition {
        #[cfg_attr(
            not(feature = "web"),
            allow(dead_code, reason = "structured attached outcome is rendered by Web")
        )]
        operation_id: zerogravity::client::OperationId,
        #[cfg_attr(
            not(feature = "web"),
            allow(dead_code, reason = "structured attached outcome is rendered by Web")
        )]
        outcome: Box<zerogravity::client::adapter::ManagementOutcome>,
    },
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    Cache {
        #[cfg_attr(
            not(feature = "web"),
            allow(dead_code, reason = "structured attached outcome is rendered by Web")
        )]
        outcome: Box<zerogravity::client::adapter::ManagementOutcome>,
        message: String,
        succeeded: bool,
    },
    Discovery(Box<DiscoveryResult>),
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    ConfirmPull {
        intent: Box<crate::pull::native::Intent>,
        message: String,
    },
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    Refused {
        message: String,
        native_detail: Option<String>,
    },
    Settings(Box<settings::Outcome>),
}

fn resolve_request(
    document: &Document,
    source: &str,
    execution: Execution,
) -> ActionResult<(
    zerogravity::run_policy::Request,
    zerogravity::pipelines::ServeDoc,
)> {
    let models = if source.trim().is_empty() {
        Vec::new()
    } else {
        // One exact selector, or ID=MODEL. URLs containing '=' remain
        // opaque when passed as the source after a valid alias.
        let source = source.trim();
        let explicit = source
            .split_once('=')
            .filter(|(id, _)| zerogravity::runtime::text::validate_alias(id).is_ok());
        let route = if let Some((id, source)) = explicit {
            resident::route(Some(id), source)
        } else {
            resident::route(None, source)
        };
        vec![route?]
    };
    resolve_serving(
        document.read()?,
        execution.overrides(),
        models,
        &std::env::current_dir().map_err(Error::from)?,
    )
    .map_err(ServiceError::inference)
}

/// Borrow the two independent presentation channels for one owned worker.
pub(super) struct Observation<'a> {
    pub response: &'a Mutex<Response>,
    pub progress: &'a Observer,
}

pub(super) fn perform(
    client: &Client,
    selection: &super::Selection,
    document: &Document,
    request: Request,
    cancellation: &Cancellation,
    origin: super::Origin,
    Observation {
        response: output,
        progress,
    }: Observation<'_>,
) -> ActionResult<Completed> {
    let cancel = cancellation.flag();
    *cancellation
        .0
        .worker
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(std::thread::current());
    if let Request::Settings(action) = request {
        if cancel.load(Ordering::Acquire) {
            return Ok(Completed::Message("Cancelled before starting".into()));
        }
        let changes = !matches!(&action, settings::Action::Validate(_));
        let result = settings::perform(client, action, &document.target, cancellation);
        // A failed publication can still have changed durable bytes.
        if result.is_err() && changes {
            selection.configuration_changed();
        }
        let mut outcome = result?;
        #[cfg(feature = "web")]
        if origin == super::Origin::Web
            && outcome
                .active
                .as_ref()
                .is_some_and(|(target, _)| target.profile.is_none())
        {
            outcome.message = "Updated portable configuration for future actions".into();
        }
        // Commit selection while the same action is still the slot owner.
        // A competing Web action must not read the previous selection.
        if let Some((target, config)) = outcome.active.take() {
            selection.update(Document::from_config(target, config, document.offline));
        }
        if changes {
            selection.configuration_changed();
        }
        return Ok(Completed::Settings(Box::new(outcome)));
    }
    if cancel.load(Ordering::Acquire) {
        return Ok(Completed::Message("Cancelled before starting".into()));
    }
    let browser = match origin {
        #[cfg(feature = "web")]
        super::Origin::Web => true,
        #[cfg(feature = "tui")]
        super::Origin::Native => false,
    };
    match request {
        Request::Browse {
            source,
            expected_kind,
            query,
            page,
            cursor,
            online,
        } => {
            let observation =
                cancellation.wait(client.sources(document.target.native()?).browse(
                    zerogravity::client::SourceQuery {
                        source,
                        expected_kind,
                        query,
                        page,
                        cursor,
                        online,
                        offline: document.offline,
                    },
                ))?;
            let source = observation.source;
            let zerogravity::client::SourceQuery {
                query,
                page,
                cursor,
                online,
                ..
            } = observation.query;
            let result = observation.result;
            Ok(Completed::Discovery(Box::new(DiscoveryResult::Page {
                source: source.name,
                query,
                page,
                cursor,
                online,
                result,
            })))
        }
        #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
        Request::PullPreview(intent) => {
            use zerogravity::loading::pull::PullPreview;
            let mut message = intent.confirmation()?;
            let preview =
                cancellation.wait(client.preview_pull(intent.request(document.offline)?))?;
            match preview.as_ref() {
                PullPreview::UnresolvedOffline => {
                    message.push_str("\nOffline preview: file closure and sizes not resolved.")
                }
                PullPreview::Catalog { .. } => {}
                PullPreview::Resolved {
                    revision,
                    total_bytes,
                    maximum_bytes,
                    files,
                } => {
                    let bytes = total_bytes.map_or_else(
                        || format!("up to {maximum_bytes} bytes"),
                        |bytes| format!("{bytes} bytes"),
                    );
                    message.push_str(&format!(
                        "\nResolved closure: {} files · {bytes}\nRevision: {revision}",
                        files.len()
                    ));
                    for file in files.iter().take(24) {
                        message.push_str(&format!("\n{file}"));
                    }
                    if files.len() > 24 {
                        message.push_str("\n… additional closure files");
                    }
                }
            }
            Ok(Completed::ConfirmPull {
                intent: Box::new(intent),
                message,
            })
        }
        Request::Repository { locator } => {
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            {
                Ok(Completed::Discovery(Box::new(
                    DiscoveryResult::Repository {
                        result: cancellation.wait(
                            client
                                .sources(document.target.native()?)
                                .repository(locator, document.offline),
                        )?,
                    },
                )))
            }
            #[cfg(not(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            )))]
            {
                let _ = locator;
                Err(Error::Unsupported("Repository discovery requires acquisition".into()).into())
            }
        }
        Request::SaveSources { expected, entries } => {
            // Web can change remote source instances, but cannot grant new
            // filesystem roots. A local root must first be configured natively.
            if browser
                && entries.iter().any(|entry| {
                    entry.kind == zerogravity::discovery::Kind::Local
                        && !expected
                            .iter()
                            .any(|old| old.kind == entry.kind && old.scope == entry.scope)
                })
            {
                return Err(Error::Unsupported(
                    "Configure local directory roots from the native client or CLI".into(),
                )
                .into());
            }
            let sources = client.sources(document.target.native()?);
            let snapshot = cancellation.wait(sources.list())?;
            if snapshot.entries() != expected || selection.snapshot().target != document.target {
                return Err(Error::State(
                    "Discovery sources changed; refresh before saving".into(),
                )
                .into());
            }
            let result = cancellation.wait(sources.replace(snapshot, entries));
            selection.configuration_changed();
            result?;
            Ok(Completed::SourcesUpdated)
        }
        Request::Inspect(digest) => cache_action(
            client,
            CacheAction::Inspect,
            &digest,
            cancellation,
            browser,
            progress,
        ),
        Request::Verify(digest) => cache_action(
            client,
            CacheAction::Verify,
            &digest,
            cancellation,
            browser,
            progress,
        ),
        Request::Reclaim { digest, apply } => cache_action(
            client,
            CacheAction::Reclaim(apply),
            &digest,
            cancellation,
            browser,
            progress,
        ),
        Request::Alias { digest, name } => cache_action(
            client,
            CacheAction::Alias(name),
            &digest,
            cancellation,
            browser,
            progress,
        ),
        other => {
            execute(client, document, other, cancellation, output, progress).map(Completed::Message)
        }
    }
}

fn execute(
    client: &Client,
    document: &Document,
    request: Request,
    cancellation: &Cancellation,
    output: &Mutex<Response>,
    progress: &Observer,
) -> ActionResult<String> {
    let runtime = client.runtime();
    let cancel = cancellation.flag();
    if cancel.load(Ordering::Acquire) {
        return Ok("Cancelled before starting".into());
    }
    match request {
        Request::Settings(_) => unreachable!("settings worker dispatch"),
        Request::Browse { .. } | Request::Repository { .. } | Request::SaveSources { .. } => {
            unreachable!("discovery worker dispatch")
        }
        Request::Inspect(_)
        | Request::Verify(_)
        | Request::Reclaim { .. }
        | Request::Alias { .. } => unreachable!("cache worker dispatch"),
        Request::CheckFit { source, device } => {
            progress::stage(progress, Stage::Resolving);
            let (request, settings) =
                resolve_request(document, &source, Execution::on_device(device.clone()))?;
            let observation = progress.clone_for_worker();
            cancellation.wait(client.check_prepared_routes_observed(
                request,
                settings,
                None,
                move |route| {
                    progress::update(&observation, |p| p.resolved = Some(route.to_owned()))
                },
            ))?;
            Ok(format!(
                "Cold source/device policy accepted for {device}.\nMetadata and budget observation only; actual load must revalidate and admit."
            ))
        }
        #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
        Request::Pull(intent) => {
            progress::stage(progress, Stage::Downloading);
            let request = intent.request(document.offline)?;
            let acquired = cancellation.wait(client.pull(request).start())?;
            let warning = match acquired.receipt().outcome() {
                zerogravity::cache::CommitOutcome::Durable(snapshot)
                    if snapshot.by_name_warning().is_some() =>
                {
                    " · by-name projection needs refresh"
                }
                _ => "",
            };
            Ok(format!(
                "Durable snapshot: {}{warning}",
                acquired.snapshot()
            ))
        }
        #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
        Request::PullPreview(_) => unreachable!("preview worker dispatch"),
        Request::Load {
            source,
            prompt,
            execution,
        } => {
            if runtime.status().phase != RuntimePhase::Empty {
                return Err(Error::State(
                    "Retire the current route set before loading another".into(),
                )
                .into());
            }
            progress::stage(progress, Stage::Resolving);
            let (request, settings) = resolve_request(document, &source, execution)?;
            if prompt.is_some() && request.graph.models.len() != 1 {
                return Err(Error::InvalidInput("Quick run requires one source; load the configured route set and select an owner".into()).into());
            }
            let alias = request.graph.models.first().map(|model| model.id.clone());
            if cancel.load(Ordering::Acquire) {
                return Ok("Cancelled before model load".into());
            }
            progress::stage(progress, Stage::Loading);
            let observation = progress.clone_for_worker();
            let models = cancellation.wait(client.load_prepared_routes_observed(
                request,
                settings,
                None,
                move |route| {
                    progress::update(&observation, |p| p.resolved = Some(route.to_owned()))
                },
            ))?;
            if let Some(prompt) = prompt {
                if cancel.load(Ordering::Acquire) {
                    return Ok("Load completed; run skipped after cancellation request".into());
                }
                let alias = alias.expect("validated single route");
                let model = models
                    .iter()
                    .find(|model| model.reference().alias == alias)
                    .ok_or_else(|| Error::State("Loaded registration is no longer ready".into()))?;
                progress::stage(progress, Stage::Generating);
                invoke(
                    client,
                    Owner {
                        alias,
                        registration: model.reference().registration_id,
                    },
                    prompt,
                    cancellation,
                    output,
                )
            } else {
                Ok(if cancel.load(Ordering::Acquire) {
                    "Model route set loaded; synchronous load could not be interrupted"
                } else {
                    "Model route set loaded"
                }
                .into())
            }
        }
        #[cfg(all(
            any(feature = "tui", feature = "web"),
            feature = "native",
            any(target_os = "linux", target_os = "macos")
        ))]
        Request::AttachedSettings { .. }
        | Request::PreviewAcquisition { .. }
        | Request::Acquire { .. }
        | Request::AttachedProfile(_)
        | Request::StartListener { .. }
        | Request::StopListener(_)
        | Request::ReadSources
        | Request::ReplaceSources { .. } => {
            Err(Error::Unsupported("Attached action requires its original host".into()).into())
        }
        Request::Invoke { owner, prompt } => {
            progress::stage(progress, Stage::Generating);
            invoke(client, owner, prompt, cancellation, output)
        }
        Request::Unload(owner) => {
            progress::stage(progress, Stage::Retiring);
            let model = owner.model(client)?;
            cancellation.wait(client.unload(model.reference()))?;
            Ok(format!("Registration {} retired", owner.registration))
        }
        Request::Start(address) => {
            #[cfg(feature = "serve")]
            {
                if runtime.status().loaded_owners == 0 {
                    return Err(Error::State(
                        "Load a model before starting the inference API".into(),
                    )
                    .into());
                }
                let settings = document
                    .read()?
                    .and_then(|(_, doc)| doc.serve)
                    .unwrap_or_default();
                let address = if address.trim().is_empty() {
                    settings.listen.as_deref().unwrap_or("127.0.0.1:8000")
                } else {
                    address.trim()
                };
                let listener = crate::serve::Listener::new(
                    address,
                    settings.enable_per_request_metrics.unwrap_or(false),
                    settings.enable_error_details.unwrap_or(false),
                )?;
                if cancel.load(Ordering::Acquire) {
                    return Ok("Cancelled before listener start".into());
                }
                let binding = cancellation.wait(client.start_serving(listener.options()))?;
                Ok(format!(
                    "Listening: {}",
                    crate::output::inference_endpoint(binding.address)
                ))
            }
            #[cfg(not(feature = "serve"))]
            {
                let _ = address;
                Err(
                    Error::Unsupported("Inference API requires the optional serve feature".into())
                        .into(),
                )
            }
        }
        Request::Stop(generation) => {
            #[cfg(feature = "serve")]
            {
                cancellation.wait(client.stop_serving(generation))?;
                Ok("Listener stopped; loaded models retained".into())
            }
            #[cfg(not(feature = "serve"))]
            {
                let _ = generation;
                Err(
                    Error::Unsupported("Inference API requires the optional serve feature".into())
                        .into(),
                )
            }
        }
    }
}

enum CacheAction {
    Inspect,
    Verify,
    Reclaim(bool),
    Alias(String),
}
fn cache_action(
    client: &Client,
    action: CacheAction,
    digest: &str,
    cancellation: &Cancellation,
    browser: bool,
    progress: &Observer,
) -> ActionResult<Completed> {
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    {
        use zerogravity::{
            cache::{ReclaimMode, ReclaimOutcome},
            run_policy::SourceSelector,
        };
        let root = super::inventory::cache_root()?;
        let selector = SourceSelector::Snapshot(digest.to_owned());
        match action {
            CacheAction::Inspect | CacheAction::Verify => {
                let detail = if matches!(action, CacheAction::Verify) {
                    progress::stage(progress, Stage::Verifying);
                    let mut last = std::time::Instant::now();
                    let mut files = 0;
                    let progress = progress.clone_for_worker();
                    cancellation.wait(client.verify_cached_observed(
                        root.clone(),
                        selector,
                        None,
                        move |sample| {
                            // Avoid locking the presentation slot per hash chunk.
                            if sample.bytes_read == 0
                                || sample.files_verified != files
                                || last.elapsed() >= Duration::from_millis(100)
                            {
                                progress::update(&progress, |p| p.verification = Some(sample));
                                last = std::time::Instant::now();
                                files = sample.files_verified;
                            }
                        },
                    ))?
                } else {
                    progress::stage(progress, Stage::Inspecting);
                    cancellation.wait(client.inspect_cached(root.clone(), selector, None))?
                };
                let manifest = &detail.manifest;
                let source = manifest.source();
                Ok(Completed::Message(format!(
                    "{}\nSnapshot: {}\n{}:{}@{}\n{} files · {} bytes\nNo execution or remote freshness qualification.",
                    if detail.payload_verified {
                        "Payloads verified"
                    } else {
                        "Manifest identity checked; payloads not verified"
                    },
                    detail.snapshot,
                    source.provider(),
                    if browser {
                        super::inventory::public_repository(source.provider(), source.repository())
                    } else {
                        source.repository()
                    },
                    if browser {
                        super::inventory::public_revision(source.provider(), source.revision())
                    } else {
                        source.revision()
                    },
                    manifest.entries().len(),
                    manifest.total_bytes()
                )))
            }
            CacheAction::Alias(name) => {
                let result =
                    cancellation.wait(client.alias_cached(root.clone(), digest.into(), name))?;
                Ok(Completed::Message(format!(
                    "Alias by-name:{} {}\nSnapshot: {}{}",
                    result.name(),
                    if result.changed() {
                        "created"
                    } else {
                        "already bound"
                    },
                    digest,
                    if result.projection_warning().is_some() {
                        "\nBy-name projection needs refresh"
                    } else {
                        ""
                    }
                )))
            }
            CacheAction::Reclaim(apply) => {
                let result = cancellation.wait(client.reclaim_cached(
                    root.clone(),
                    digest.into(),
                    if apply {
                        ReclaimMode::Apply
                    } else {
                        ReclaimMode::DryRun
                    },
                ))?;
                match result.as_ref() {
                    ReclaimOutcome::DryRun(report) => Ok(Completed::Message(format!(
                        "Removal preview; no mutation\n{} candidate files · {} candidate directories\nApply revalidates exact target.",
                        report.candidate_files(),
                        report.candidate_directories()
                    ))),
                    ReclaimOutcome::Durable(report) => Ok(Completed::Message(format!(
                        "Removal durable\n{} removed files · {} removed directories{}",
                        report.removed_files(),
                        report.removed_directories(),
                        if report.by_name_warning().is_some() {
                            "\nBy-name projection needs refresh"
                        } else {
                            ""
                        }
                    ))),
                    ReclaimOutcome::Busy => Ok(Completed::Refused {
                        message: "Cache removal busy; retry after active readers close".into(), native_detail: None,
                    }),
                    ReclaimOutcome::Referenced { references } => Ok(Completed::Refused {
                        message: format!("Snapshot retained by {references} references; none removed"), native_detail: None,
                    }),
                    ReclaimOutcome::Incomplete { cause, .. } => Ok(Completed::Refused {
                        message: "Removal incomplete; inspect and retry the same digest. Completed changes were not rolled back".into(),
                        native_detail: Some(cause.to_string()),
                    }),
                }
            }
        }
    }
    #[cfg(not(all(feature = "cache", any(target_os = "linux", target_os = "macos"))))]
    {
        match action {
            CacheAction::Reclaim(apply) => {
                let _ = apply;
            }
            CacheAction::Alias(name) => {
                let _ = name;
            }
            _ => {}
        }
        let _ = (client, digest, cancellation, browser, progress);
        Err(Error::Unsupported("Cache controls are unavailable in this UI build; use model list, inspect or verify where compiled.".into()).into())
    }
}

struct ThreadWake(std::thread::Thread);
impl std::task::Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}
fn wait_future<F: std::future::Future>(
    future: F,
    cancel: Option<&AtomicBool>,
) -> Option<F::Output> {
    let waker = std::task::Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut context = std::task::Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            return None;
        }
        match future.as_mut().poll(&mut context) {
            std::task::Poll::Ready(result) => return Some(result),
            std::task::Poll::Pending => std::thread::park(),
        }
    }
}
fn invoke(
    client: &Client,
    owner: Owner,
    prompt: Prompt,
    cancellation: &Cancellation,
    output: &Mutex<Response>,
) -> ActionResult<String> {
    let cancel = cancellation.flag();
    if cancel.load(Ordering::Acquire) {
        return Ok("Cancelled before request admission".into());
    }
    let model = owner.model(client)?;
    let scheduler = client
        .runtime()
        .scheduler_snapshot()?
        .ok_or_else(|| Error::State("No ready text scheduler".into()))?;
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    if prompt.profile.is_some() {
        return Err(Error::Unsupported(
            "Named host prompt requires its original attachment".into(),
        )
        .into());
    }
    let mut stream = wait_future(
        model
            .run(prompt.text)
            .max_tokens(scheduler.config.output)
            .chat(prompt.chat)
            .stream(),
        None,
    )
    .expect("noncancelling admission")?;
    {
        let mut response = output
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        response.owner = Some(owner);
        response.revision = response.revision.wrapping_add(1);
    }
    let mut cancelling = false;
    loop {
        if !cancelling && cancel.load(Ordering::Acquire) {
            stream.cancel()?;
            cancelling = true;
        }
        let next = wait_future(stream.try_next(), (!cancelling).then_some(cancel.as_ref()));
        let Some(next) = next else { continue };
        match next? {
            Some(zerogravity::client::RunEvent::Output(event)) => {
                if let zerogravity::run::ResponseEvent::Text(text)
                | zerogravity::run::ResponseEvent::TokenText { text, .. } = event
                {
                    output
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .append(&text);
                }
            }
            Some(zerogravity::client::RunEvent::Done(result)) => {
                let mut response = output
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                response.done(result.text());
                let usage = result.usage();
                #[cfg(feature = "web")]
                {
                    response.usage = Some(Usage {
                        prompt_tokens: usage.prompt_tokens,
                        completion_tokens: usage.completion_tokens,
                        finish_reason: result.finish_reason.into(),
                    });
                }
                return Ok(format!(
                    "{} output tokens · {} prompt tokens · {}",
                    usage.completion_tokens, usage.prompt_tokens, result.finish_reason
                ));
            }
            None => {
                return Err(
                    Error::State("Text stream ended without a terminal result".into()).into(),
                );
            }
        }
    }
}

/// Pure root-free presentation grammar, shared by drafts and selection hints.
/// Native source resolution, payload holds and transfer admission stay with the host.
#[cfg(all(
    any(feature = "tui", feature = "web"),
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
pub(crate) mod acquisition_grammar {
    #[cfg(feature = "tui")]
    use zerogravity::client::adapter::AcquisitionProvider;
    use zerogravity::client::adapter::{AcquisitionRequest, MAX_ACQUISITION_FILES};

    fn text(value: &str) -> bool {
        !value.is_empty() && value.len() <= 4096 && !value.chars().any(char::is_control)
    }
    fn part(value: &str) -> bool {
        !value.is_empty()
            && !matches!(value, "." | "..")
            && value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
    }
    fn path(value: &str) -> bool {
        text(value)
            && !value.contains('\\')
            && !value.contains(':')
            && value
                .split('/')
                .all(|part| !part.is_empty() && !matches!(part, "." | ".."))
    }
    fn repository(value: &str) -> bool {
        value
            .split_once('/')
            .is_some_and(|(owner, name)| part(owner) && part(name))
    }
    fn revision(value: &str, pinned: bool) -> bool {
        text(value)
            && path(value)
            && (!pinned
                || (value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())))
    }
    pub fn catalog_target(value: &str) -> bool {
        text(value) && value.split('/').all(part)
    }

    /// Borrow an exact selected file identity without normalizing paths, losing
    /// subdirectories, guessing a revision, or allocating a request for a hint.
    #[cfg(feature = "tui")]
    pub fn pinned_file<'a>(
        locator: &'a str,
        selected_path: &str,
    ) -> Option<(AcquisitionProvider, &'a str, &'a str)> {
        let (provider, selected_repository, selected_revision) =
            super::repository_identity(locator)?;
        let selected_revision = selected_revision?;
        if !repository(selected_repository)
            || !revision(selected_revision, true)
            || !path(selected_path)
        {
            return None;
        }
        Some((
            match provider {
                "hf" => AcquisitionProvider::HuggingFace,
                "gh" => AcquisitionProvider::Github,
                _ => return None,
            },
            selected_repository,
            selected_revision,
        ))
    }

    /// Validate a draft without creating an action or granting consent. Use
    /// `pinned: true` to review a complete, independently pinned acquisition draft.
    pub(crate) fn validate(
        request: AcquisitionRequest,
        pinned: bool,
    ) -> zerogravity::Result<AcquisitionRequest> {
        let source = |repo: &str, rev: &str, folder: Option<&str>| {
            repository(repo) && revision(rev, pinned) && folder.is_none_or(path)
        };
        let valid = match &request {
            AcquisitionRequest::Catalog { target } => catalog_target(target),
            AcquisitionRequest::Files {
                repository: selected_repository,
                revision: selected_revision,
                paths,
                subfolder,
                ..
            } => {
                source(selected_repository, selected_revision, subfolder.as_deref())
                    && !paths.is_empty()
                    && paths.len() <= MAX_ACQUISITION_FILES
                    && paths.iter().all(|value| path(value))
            }
            AcquisitionRequest::Quant {
                repository,
                revision,
                tag,
                subfolder,
                ..
            } => {
                if !zerogravity::client::adapter::valid_quant_tag(tag) {
                    return Err(zerogravity::Error::InvalidInput(
                        "GGUF filename tag must start with a letter and use at most 32 ASCII letters, digits or underscores".into(),
                    ));
                }
                source(repository, revision, subfolder.as_deref())
            }
        };
        if !valid {
            return Err(zerogravity::Error::InvalidInput(
                "Invalid acquisition source, revision or relative file selection".into(),
            ));
        }
        Ok(request)
    }
}

// Pure presentation grammar; metadata never selects a local/object source.
#[cfg(any(
    feature = "web",
    all(
        feature = "tui",
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    )
))]
pub(crate) fn repository_locator(value: &str) -> Option<String> {
    if value.is_empty() || value.len() > 4096 || value.chars().any(char::is_control) {
        return None;
    }
    let normalized = zerogravity::discovery::normalize_locator(value);
    let (provider, repository, revision) = repository_identity(&normalized)?;
    let parts = repository.split('/').collect::<Vec<_>>();
    let component = |part: &&str| {
        !part.is_empty()
            && !matches!(*part, "." | "..")
            && part
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
    };
    if parts.is_empty()
        || parts.len() > 2
        || !parts.iter().all(component)
        || (provider == "gh"
            && (parts.len() != 2
                || parts
                    .iter()
                    .any(|part| part.len() > 100 || part.starts_with('.'))))
        || repository.len() > 4096
        || revision.is_some_and(|revision| {
            revision.is_empty()
                || revision.len() > 256
                || revision.chars().any(char::is_control)
                || revision.contains(['\\', '@', '?', '#'])
                || revision.contains("://")
                || revision
                    .split('/')
                    .any(|component| matches!(component, "." | ".."))
        })
    {
        return None;
    }
    Some(normalized)
}
#[cfg(any(
    feature = "web",
    all(
        feature = "tui",
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    )
))]
pub(crate) fn repository_identity(value: &str) -> Option<(&str, &str, Option<&str>)> {
    let (provider, value) = value.split_once(':')?;
    if !matches!(provider, "hf" | "gh") {
        return None;
    }
    let (repository, revision) = value
        .rsplit_once('@')
        .map_or((value, None), |(repository, revision)| {
            (repository, Some(revision))
        });
    Some((provider, repository, revision))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_wakes_a_parked_foreground_observer() {
        let service = zerogravity::Service::embedded_blocking().unwrap();
        let cancellation = Cancellation::new(service.client());
        let observer = cancellation.clone();
        let (ready, wait) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            *observer.0.worker.lock().unwrap() = Some(std::thread::current());
            let mut ready = Some(ready);
            wait_future(
                std::future::poll_fn(|_| {
                    if let Some(ready) = ready.take() {
                        ready.send(()).unwrap();
                    }
                    std::task::Poll::<()>::Pending
                }),
                Some(observer.flag().as_ref()),
            )
        });
        wait.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(!cancellation.request());
        assert!(cancellation.request());
        assert!(worker.join().unwrap().is_none());
        service.shutdown_blocking().unwrap();
    }
}
