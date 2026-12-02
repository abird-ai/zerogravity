//! Observations of the existing foreground worker, not another task owner.
#[cfg(feature = "tui")]
use super::work::Completed;
use super::{actions::ActionSummary, execution::Execution, work::Request};
use std::{
    cell::Cell,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Subject {
    Snapshot(String),
    Catalog(String),
    Registration(u64),
    // A pull intent can resolve a different snapshot than any cached row.
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    Repository {
        provider: String,
        repository: String,
        revision: String,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Stage {
    #[default]
    Starting,
    Resolving,
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    Verifying,
    Loading,
    Generating,
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    Downloading,
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    Inspecting,
    Retiring,
}
impl Stage {
    pub fn label(self) -> &'static str {
        match self {
            Self::Starting => "Starting",
            Self::Resolving => "Resolving source and execution policy",
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            Self::Verifying => "Verifying payloads",
            Self::Loading => "Preparing and loading model",
            Self::Generating => "Generating",
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Self::Downloading => "Downloading",
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            Self::Inspecting => "Inspecting metadata",
            Self::Retiring => "Retiring",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Progress {
    pub stage: Stage,
    pub resolved: Option<String>,
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    pub verification: Option<zerogravity::cache::VerificationProgress>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Task {
    pub action: ActionSummary,
    #[cfg_attr(
        not(feature = "tui"),
        allow(dead_code, reason = "native model detail association")
    )]
    pub subject: Option<Subject>,
    #[cfg_attr(
        not(feature = "tui"),
        allow(dead_code, reason = "native requested route display")
    )]
    pub requested: Option<String>,
    pub started: Instant,
    pub progress: Progress,
}
#[cfg(feature = "tui")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FinishedTask {
    pub task: Task,
    pub elapsed: std::time::Duration,
    pub failed: bool,
    // Native display only. Browser output must use its existing safe projection.
    pub message: String,
}

#[cfg(feature = "tui")]
impl FinishedTask {
    pub fn new(task: Task, result: &super::work::ActionResult<Completed>) -> Self {
        let (failed, message) = match result {
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Profile(_)) => (false, "Host profile ready".into()),
            Ok(Completed::SourcesUpdated) => (false, "Discovery sources updated".into()),
            Ok(Completed::Message(message)) => (false, message.clone()),
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Ok(Completed::Cache {
                message, succeeded, ..
            }) => (!*succeeded, message.clone()),
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Ok(Completed::Acquisition { .. }) => {
                (false, "Original acquisition outcome ready".into())
            }
            Ok(Completed::Discovery(_)) => (false, "Source observations ready".into()),
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::ConfirmPull { message, .. }) => (false, message.clone()),
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Refused {
                message,
                native_detail,
            }) => (
                true,
                native_detail
                    .as_ref()
                    .map_or_else(|| message.clone(), |detail| format!("{message}: {detail}")),
            ),
            Ok(Completed::Settings(outcome)) => (false, outcome.message.clone()),
            Err(error) => (true, error.to_string()),
        };
        // Bound the retained observation, not the underlying typed result.
        let mut end = message.len().min(2048);
        while !message.is_char_boundary(end) {
            end -= 1;
        }
        Self {
            elapsed: task.started.elapsed(),
            task,
            failed,
            message: message[..end].to_owned(),
        }
    }
}

impl Task {
    pub fn correlation(&self) -> String {
        match self.subject.as_ref() {
            Some(Subject::Snapshot(digest))
                if digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()) =>
            {
                format!("sha256:{digest}")
            }
            Some(Subject::Catalog(name))
                if zerogravity::targets::MODEL_TARGETS
                    .iter()
                    .any(|target| target.slug == name) =>
            {
                format!("catalog:{name}")
            }
            Some(Subject::Registration(id)) => format!("registration {id}"),
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Some(Subject::Repository {
                provider,
                repository,
                revision,
            }) => {
                use super::inventory::{public_repository, public_revision};
                crate::output::operational::bounded_message(&format!(
                    "source {}@{}",
                    public_repository(provider, repository),
                    public_revision(provider, revision)
                ))
            }
            _ => "local source".into(),
        }
    }
    pub fn new(action: ActionSummary, request: &Request, profile: &str) -> Self {
        let (subject, requested) = match request {
            Request::Load {
                source, execution, ..
            } => (source_subject(source), Some(execution.summary(profile))),
            Request::CheckFit { source, device } => (
                source_subject(source),
                Some(Execution::on_device(device.clone()).summary(profile)),
            ),
            Request::Verify(digest)
            | Request::Inspect(digest)
            | Request::Reclaim { digest, .. }
            | Request::Alias { digest, .. } => (Some(Subject::Snapshot(digest.clone())), None),
            Request::Invoke { owner, .. } | Request::Unload(owner) => {
                (Some(Subject::Registration(owner.registration)), None)
            }
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Request::Pull(intent) => (Some(intent.subject()), None),
            _ => (None, None),
        };
        Self {
            action,
            subject,
            requested,
            started: Instant::now(),
            progress: Progress::default(),
        }
    }
}

fn source_subject(source: &str) -> Option<Subject> {
    use zerogravity::run_policy::SourceSelector;
    let source = source
        .split_once('=')
        .filter(|(alias, _)| zerogravity::runtime::text::validate_alias(alias).is_ok())
        .map_or(source, |(_, source)| source);
    match SourceSelector::parse(source).ok()? {
        SourceSelector::Snapshot(digest) => Some(Subject::Snapshot(digest)),
        SourceSelector::Name(name) | SourceSelector::Catalog(name) => Some(Subject::Catalog(name)),
        _ => None, // no inferred source identity for a local path or floating ref
    }
}

/// One worker's observational channel; never holds the action-slot lock.
pub(super) struct Observer {
    task: Task,
    state: Arc<Mutex<Progress>>,
    log: Arc<Mutex<super::logs::Ring>>,
    last: Cell<Instant>,
}
impl Observer {
    pub fn clone_for_worker(&self) -> Self {
        Self {
            task: self.task.clone(),
            state: Arc::clone(&self.state),
            log: Arc::clone(&self.log),
            last: Cell::new(Instant::now()),
        }
    }
    pub fn new(
        task: Task,
        state: Arc<Mutex<Progress>>,
        log: Arc<Mutex<super::logs::Ring>>,
    ) -> Self {
        Self {
            task,
            state,
            log,
            last: Cell::new(Instant::now()),
        }
    }
}
pub(super) fn update(observer: &Observer, change: impl FnOnce(&mut Progress)) {
    let mut progress = observer
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before = progress.clone();
    change(&mut progress);
    if *progress == before {
        return;
    }
    let changed_stage = progress.stage != before.stage || progress.resolved != before.resolved;
    if !changed_stage && observer.last.get().elapsed() < Duration::from_secs(1) {
        return;
    }
    let mut task = observer.task.clone();
    task.progress = progress.clone();
    drop(progress);
    observer.last.set(Instant::now());
    observer
        .log
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .task(&task, None);
}
pub(super) fn stage(progress: &Observer, stage: Stage) {
    update(progress, |progress| progress.stage = stage);
}
