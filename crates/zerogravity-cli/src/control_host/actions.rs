//! One foreground presentation slot over native Service operations.
//! Completion publishes independently of UI polling; host retirement joins the adapter.
#[cfg(feature = "tui")]
use super::progress::FinishedTask;
use super::{
    Selection,
    logs::Ring,
    progress::{Observer, Progress, Task},
    work::{self, ActionResult, Completed, Request, Response},
};
use std::{
    sync::{Arc, Mutex, MutexGuard, atomic::Ordering},
    thread::{self, JoinHandle},
};
#[cfg(feature = "web")]
use zerogravity::runtime::text::FailureCategory;
use zerogravity::runtime::text::ServiceError;
use zerogravity::{Client, Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Origin {
    #[cfg(feature = "tui")]
    Native,
    #[cfg(feature = "web")]
    Web,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ActionSummary {
    pub id: u64,
    pub origin: Origin,
    pub title: &'static str,
    pub cancel_requested: bool,
}
struct Active {
    id: u64,
    origin: Origin,
    title: &'static str,
    generates: bool,
    #[cfg(feature = "tui")]
    invalidates_cold: bool,
    #[cfg(feature = "web")]
    settings: bool,
    cancel: work::Cancellation,
    response: Arc<Mutex<Response>>,
    task: Task,
    progress: Arc<Mutex<Progress>>,
    worker: Option<JoinHandle<()>>,
    terminal: Arc<Mutex<Option<ActionResult<()>>>>,
}
impl Active {
    fn summary(&self) -> ActionSummary {
        ActionSummary {
            id: self.id,
            origin: self.origin,
            title: self.title,
            cancel_requested: self.cancel.flag().load(Ordering::Acquire),
        }
    }
    fn task(&self) -> Task {
        let mut task = self.task.clone();
        task.action = self.summary();
        task.progress = self
            .progress
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        task
    }
    fn sample(&self, revision: Option<u64>) -> Option<Response> {
        if !self.generates {
            return None;
        }
        let response = self
            .response
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (revision != Some(response.revision)).then(|| response.clone())
    }
}

#[cfg(feature = "web")]
#[derive(Clone)]
pub(crate) struct WebResult {
    pub summary: ActionSummary,
    pub state: &'static str,
    pub message: Option<String>,
    pub response: Option<Response>,
    pub discovery: Option<Box<work::DiscoveryResult>>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub cache: Option<Box<zerogravity::client::adapter::ManagementOutcome>>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub acquisition: Option<serde_json::Value>,
}

#[derive(Default)]
struct Slot {
    client: Option<Client>,
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    attached: Option<super::attached::Attached>,
    next: u64,
    closed: bool,
    revision: u64,
    #[cfg(feature = "tui")]
    cold_revision: u64,
    active: Option<Active>,
    logs: Arc<Mutex<Ring>>,
    finished: Option<JoinHandle<()>>,
    #[cfg(feature = "tui")]
    native: Option<NativeResult>,
    #[cfg(feature = "tui")]
    last_task: Option<FinishedTask>,
    #[cfg(feature = "web")]
    latest: Option<WebResult>,
}
impl Slot {
    fn logs(&self) -> MutexGuard<'_, Ring> {
        self.logs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    fn changed(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }
    fn record_terminal(&self, task: &Task, result: &ActionResult<Completed>) {
        let (success, details, causes) = match result {
            Err(error) => {
                let details = error.details();
                let load_failure = matches!(task.progress.stage, super::progress::Stage::Loading)
                    || (task.progress.stage == super::progress::Stage::Resolving
                        && matches!(
                            details.category,
                            zerogravity::runtime::text::FailureCategory::Resource
                                | zerogravity::runtime::text::FailureCategory::Unsupported
                        ));
                let sensitive = (task.subject.is_none() && !load_failure)
                    || task.progress.stage == super::progress::Stage::Generating;
                #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
                let sensitive =
                    sensitive || task.progress.stage == super::progress::Stage::Downloading;
                let causes = if sensitive {
                    vec![details.public_message().into()]
                } else {
                    crate::output::operational::causes(error)
                };
                (false, Some(details), causes)
            }
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Refused {
                message,
                native_detail,
            }) => {
                let mut causes = vec![crate::output::operational::bounded_message(message)];
                if let Some(detail) = native_detail {
                    causes.push(crate::output::operational::bounded_message(detail));
                }
                (false, None, causes)
            }
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            Ok(Completed::Cache {
                message, succeeded, ..
            }) => (
                *succeeded,
                None,
                if *succeeded {
                    Vec::new()
                } else {
                    vec![crate::output::operational::bounded_message(message)]
                },
            ),
            _ => (true, None, Vec::new()),
        };
        self.logs().task(task, Some((success, details, causes)));
    }
    fn finish(&mut self, id: u64, result: ActionResult<Completed>) {
        let Some(mut job) = self.active.take() else {
            return;
        };
        if job.id != id {
            self.active = Some(job);
            return;
        }
        #[cfg(feature = "tui")]
        if job.invalidates_cold {
            self.cold_revision = self.cold_revision.wrapping_add(1);
        }
        let task = job.task();
        self.record_terminal(&task, &result);
        #[cfg(feature = "tui")]
        if task.subject.is_some() {
            self.last_task = Some(FinishedTask::new(task, &result));
        }
        self.finished = job.worker.take();
        match job.origin {
            #[cfg(feature = "tui")]
            Origin::Native => {
                self.native = Some(NativeResult {
                    id,
                    response: job.sample(None),
                    result,
                });
            }
            #[cfg(feature = "web")]
            Origin::Web => {
                let summary = job.summary();
                let response = job.sample(None);
                let settings = job.settings;
                let mut discovery = None;
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                let mut cache = None;
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                let mut acquisition = None;
                let (state, message) = match result {
            Ok(Completed::Discovery(result)) => {
                discovery = Some(result);
                ("completed", "Source observations ready".into())
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Acquisition {operation_id,outcome}) => {
                let mut value = serde_json::json!(*outcome);
                for field in ["total_bytes", "maximum_bytes"] {
                    if let Some(bytes) = value["value"][field].as_u64() {
                        value["value"][field] = serde_json::json!(bytes.to_string());
                    }
                }
                value["operation_id"] = serde_json::json!({
                    "service": operation_id.service_id().to_string(),
                    "sequence": operation_id.sequence().to_string(),
                });
                acquisition = Some(value);
                ("completed", "Original acquisition outcome ready".into())
            }
            #[cfg(all(feature = "tui", feature = "native", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Profile(_)) => ("completed", "Host profile ready".into()),
            Ok(Completed::SourcesUpdated) => ("completed", "Discovery sources updated".into()),
            Ok(Completed::Message(message)) => ("completed", message),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Cache {outcome,message,succeeded}) => {
                cache = Some(outcome);
                (if succeeded {"completed"} else {"failed"}, message)
            },
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::ConfirmPull { intent, message }) => { let _ = intent; ("completed", message) },
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Refused {
                message,
                native_detail,
            }) => {
                let _ = native_detail;
                ("failed", message)
            }
            Ok(Completed::Settings(outcome)) => {
                let _ = outcome.editor;
                ("completed", outcome.message)
            }
            Err(error) => ("failed", if error.code == "native_transport" {
                safe_error(&error)
            } else if settings {
                match error.details().category {
                    FailureCategory::State => "Configuration changed, already exists, or publication is uncertain; refresh before retrying.",
                    FailureCategory::Unsupported => "Configuration action refused; default and active profiles are protected.",
                    FailureCategory::Artifact => "Configuration validation refused the draft.",
                    _ => safe_error(&error),
                }
            } else { safe_error(&error) }.into()),
        };
                self.latest = Some(WebResult {
                    summary,
                    state,
                    message: Some(message),
                    response,
                    discovery,
                    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                    cache,
                    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                    acquisition,
                });
            }
        }
        self.changed();
    }
}

#[cfg(feature = "tui")]
struct NativeResult {
    id: u64,
    response: Option<Response>,
    result: ActionResult<Completed>,
}

fn join(worker: Option<JoinHandle<()>>) -> Result<()> {
    if let Some(worker) = worker
        && worker.thread().id() != thread::current().id()
    {
        worker
            .join()
            .map_err(|_| Error::State("control presentation worker panicked".into()))?;
    }
    Ok(())
}
impl Drop for Slot {
    fn drop(&mut self) {
        if let Some(mut job) = self.active.take() {
            job.cancel.retire();
            let _ = join(job.worker.take());
        }
        let _ = join(self.finished.take());
    }
}

/// Trusted host clones share this slot, not the execution worker. Only the
/// foreground host calls shutdown; browser disconnection cannot cancel it.
#[derive(Clone, Default)]
pub(crate) struct Actions(Arc<Mutex<Slot>>);
impl Actions {
    pub fn new(client: &Client) -> Self {
        let mut slot = Slot::default();
        slot.client = Some(client.clone());
        slot.logs = Arc::new(Mutex::new(Ring::with_log(client.operational())));
        Self(Arc::new(Mutex::new(slot)))
    }
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub fn attached(control: super::attached::Attached) -> Self {
        let mut slot = Slot::default();
        slot.attached = Some(control);
        Self(Arc::new(Mutex::new(slot)))
    }
    fn lock(&self) -> MutexGuard<'_, Slot> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn with_logs<T>(&self, f: impl FnOnce(&Ring) -> T) -> T {
        f(&self.lock().logs())
    }
    pub fn with_logs_mut<T>(&self, f: impl FnOnce(&mut Ring) -> T) -> T {
        f(&mut self.lock().logs())
    }

    pub fn start(&self, selection: &Selection, request: Request, origin: Origin) -> Result<u64> {
        let mut slot = self.lock();
        if slot.closed || slot.active.is_some() {
            return Err(Error::State(
                "An action is already in progress or the host is closing".into(),
            ));
        }
        let id = slot
            .next
            .checked_add(1)
            .ok_or_else(|| Error::Limit("control action identities exhausted".into()))?;
        let title = request.title();

        let generates = request.generates();
        #[cfg(feature = "tui")]
        let invalidates_cold = match &request {
            Request::Load { .. }
            | Request::Unload(_)
            | Request::Alias { .. }
            | Request::Reclaim { apply: true, .. } => true,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Request::Acquire { .. } | Request::ReplaceSources { .. } => true,
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Request::Pull(_) => true,
            _ => false,
        };
        #[cfg(feature = "web")]
        let settings = matches!(&request, Request::Settings(_) | Request::SaveSources { .. });
        #[cfg(all(
            feature = "web",
            feature = "native",
            any(target_os = "linux", target_os = "macos")
        ))]
        let settings = settings
            || matches!(
                &request,
                Request::AttachedSettings { .. } | Request::AttachedProfile(_)
            );
        join(slot.finished.take())?;
        let client = slot.client.clone();
        #[cfg(all(
            any(feature = "tui", feature = "web"),
            feature = "native",
            any(target_os = "linux", target_os = "macos")
        ))]
        let attached = slot.attached.clone();
        if client.is_none() {
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            if attached.is_none() {
                return Err(Error::State("Action host has no control client".into()));
            }
            #[cfg(not(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            )))]
            return Err(Error::State("Action host has no native Service".into()));
        }
        let selection = selection.clone();
        let document = selection.snapshot();
        let cancel = match &client {
            Some(client) => work::Cancellation::new(client.clone()),
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            ))]
            None => work::Cancellation::attached(),
            #[cfg(not(all(
                any(feature = "tui", feature = "web"),
                feature = "native",
                any(target_os = "linux", target_os = "macos")
            )))]
            None => unreachable!("checked native client"),
        };
        let response = Arc::new(Mutex::new(Response::default()));
        let task = Task::new(
            ActionSummary {
                id,
                origin,
                title,
                cancel_requested: false,
            },
            &request,
            &document.execution_default,
        );
        let progress = Arc::new(Mutex::new(Progress::default()));
        let observation =
            Observer::new(task.clone(), Arc::clone(&progress), Arc::clone(&slot.logs));
        slot.next = id;
        slot.logs().start(id, title, task.correlation());
        let cancellation = cancel.clone();
        let output = Arc::clone(&response);
        let terminal = Arc::new(Mutex::new(None));
        let terminal_output = Arc::clone(&terminal);
        let completion = Arc::downgrade(&self.0);
        let worker = thread::Builder::new()
            .name("zg-control-action".into())
            .spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    #[cfg(all(
                        any(feature = "tui", feature = "web"),
                        feature = "native",
                        any(target_os = "linux", target_os = "macos")
                    ))]
                    if let Some(attached) = &attached {
                        return attached.perform(
                            &selection,
                            request,
                            &cancellation,
                            work::Observation {
                                response: &output,
                                progress: &observation,
                            },
                        );
                    }
                    work::perform(
                        client.as_ref().expect("checked native client"),
                        &selection,
                        &document,
                        request,
                        &cancellation,
                        origin,
                        work::Observation {
                            response: &output,
                            progress: &observation,
                        },
                    )
                }))
                .unwrap_or_else(|_| {
                    Err(Error::State("control presentation worker panicked".into()).into())
                });
                *terminal_output
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner) =
                    Some(result.as_ref().map(|_| ()).map_err(Clone::clone));
                if let Some(slot) = completion.upgrade() {
                    slot.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .finish(id, result);
                }
            });
        let worker = match worker {
            Ok(worker) => worker,
            Err(error) => {
                let error = ServiceError::inference(Error::Io(error));
                slot.record_terminal(&task, &Err(error.clone()));
                slot.changed();
                return Err(error.into_core());
            }
        };

        #[cfg(feature = "web")]
        if origin == Origin::Web {
            slot.latest = None;
        }
        slot.active = Some(Active {
            id,
            origin,
            title,
            generates,
            #[cfg(feature = "tui")]
            invalidates_cold,
            #[cfg(feature = "web")]
            settings,
            cancel,
            response,
            task,
            progress,
            worker: Some(worker),
            terminal,
        });
        slot.changed();
        Ok(id)
    }

    #[cfg(feature = "tui")]
    pub fn active(&self) -> Option<ActionSummary> {
        let slot = &*self.lock();
        slot.active.as_ref().map(Active::summary)
    }

    /// Terminal effects through this shared action owner; independent of tokens.
    #[cfg(feature = "tui")]
    pub fn cold_revision(&self) -> u64 {
        self.lock().cold_revision
    }

    /// Progress is sampled separately from the stable action identity.
    #[cfg(feature = "tui")]
    pub fn tasks(&self) -> (Option<Task>, Option<FinishedTask>) {
        let slot = &*self.lock();
        (
            slot.active.as_ref().map(Active::task),
            slot.last_task.clone(),
        )
    }

    /// Exact cancellation, including an observed Web action from the native
    /// host. Browser callers pass their own origin and cannot cancel native
    /// private work through a guessed or stale identity.
    pub fn cancel(&self, id: u64, origin: Option<Origin>) -> Result<()> {
        let mut slot = self.lock();
        let job = slot
            .active
            .as_ref()
            .filter(|job| job.id == id && origin.is_none_or(|origin| origin == job.origin))
            .ok_or_else(|| Error::State("Selected action is no longer active".into()))?;
        if !job.cancel.request() {
            slot.logs().cancel(id);
            slot.changed();
        }
        Ok(())
    }

    #[cfg(feature = "tui")]
    pub fn poll_native(
        &self,
        id: u64,
        revision: u64,
    ) -> (Option<Response>, Option<ActionResult<Completed>>) {
        let mut slot = self.lock();
        if let Some(job) = slot
            .active
            .as_ref()
            .filter(|job| job.id == id && job.origin == Origin::Native)
        {
            return (job.sample(Some(revision)), None);
        }
        if slot.native.as_ref().is_some_and(|result| result.id == id) {
            let result = slot.native.take().expect("native completion");
            return (result.response, Some(result.result));
        }
        (
            None,
            Some(Err(
                Error::State("Native action ownership lost".into()).into()
            )),
        )
    }

    #[cfg(feature = "web")]
    pub fn observe(&self) -> (u64, Option<Task>, Option<u64>) {
        let slot = self.lock();
        let active = slot.active.as_ref().map(Active::task);
        let web = slot
            .active
            .as_ref()
            .filter(|job| job.origin == Origin::Web)
            .map(|job| job.id)
            .or_else(|| slot.latest.as_ref().map(|job| job.summary.id));
        (slot.revision, active, web)
    }

    #[cfg(feature = "web")]
    pub fn web_result(&self, id: u64) -> Option<WebResult> {
        let slot = self.lock();
        if let Some(job) = slot
            .active
            .as_ref()
            .filter(|job| job.id == id && job.origin == Origin::Web)
        {
            return Some(WebResult {
                summary: job.summary(),
                state: "running",
                message: None,
                response: job.sample(None),
                discovery: None,
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                cache: None,
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                acquisition: None,
            });
        }
        slot.latest
            .as_ref()
            .filter(|job| job.summary.id == id)
            .cloned()
    }

    pub fn shutdown(&self) -> Result<()> {
        let (worker, terminal) = {
            let mut slot = self.lock();
            slot.closed = true;
            if let Some(job) = slot.active.as_mut() {
                job.cancel.retire();
                (job.worker.take(), Some(Arc::clone(&job.terminal)))
            } else {
                (slot.finished.take(), None)
            }
        };
        join(worker)?;
        match terminal {
            Some(terminal) => terminal
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take()
                .unwrap_or_else(|| {
                    Err(Error::State("control presentation completion unavailable".into()).into())
                })
                .map_err(ServiceError::into_core),
            None => Ok(()),
        }
    }
}

#[cfg(feature = "web")]
fn safe_error(error: &ServiceError) -> &'static str {
    // The original native error is useful locally but may contain paths,
    // provider URLs or arbitrary artifact text. Never forward it verbatim.
    if error.code == "native_repository" {
        return "Repository inspection failed or its outcome was not observed; inspect the original host before retrying.";
    }
    if error.code == "native_sources" {
        return "Source configuration changed, its observation expired, or the action was refused; refresh sources before retrying.";
    }
    if error.code == "native_listener" {
        return "Listener work failed or its outcome was not observed; refresh the original host before retrying.";
    }
    if error.code == "native_transport" {
        return "Native exchange interrupted; command acceptance may be unknown. Refresh the original host before retrying.";
    }
    match error.details().category {
        FailureCategory::Io => {
            "Source or local I/O unavailable; inspect the selected cache/configuration in the native client."
        }
        FailureCategory::Artifact => {
            "The original source or artifact validator refused this action."
        }
        FailureCategory::Input => {
            "The configuration or request is invalid; check the selected settings and input."
        }
        FailureCategory::Unsupported => {
            "The selected source or execution route is unavailable; check the cached model and compiled backend."
        }
        FailureCategory::Resource | FailureCategory::Limit => {
            "The original resource or execution bound refused this action."
        }
        FailureCategory::State => {
            "The action could not complete in the current runtime state; refresh and inspect the owner."
        }
    }
}

#[cfg(all(test, feature = "tui", feature = "web"))]
mod tests {
    use super::*;
    use crate::control_host::Document;

    #[test]
    fn exact_origin_cancellation_and_joined_publication() {
        let service = super::super::service().unwrap();
        let client = service.client();
        let actions = Actions::new(&client);
        let cancellation = work::Cancellation::new(client);
        let (release, wait) = std::sync::mpsc::channel();
        let completion = Arc::downgrade(&actions.0);
        let terminal = Arc::new(Mutex::new(None));
        let terminal_output = Arc::clone(&terminal);
        let worker = thread::spawn(move || {
            wait.recv().unwrap();
            *terminal_output.lock().unwrap() = Some(Ok(()));
            completion.upgrade().unwrap().lock().unwrap().finish(
                1,
                Ok(Completed::Message("native private completion".into())),
            );
        });
        actions.lock().active = Some(Active {
            id: 1,
            origin: Origin::Native,
            title: "Run",
            generates: false,
            invalidates_cold: false,
            settings: false,
            cancel: cancellation.clone(),
            response: Arc::new(Mutex::new(Response::default())),
            task: Task::new(
                ActionSummary {
                    id: 1,
                    origin: Origin::Native,
                    title: "Run",
                    cancel_requested: false,
                },
                &Request::Stop(1),
                "Auto",
            ),
            progress: Arc::new(Mutex::new(Progress::default())),
            worker: Some(worker),
            terminal,
        });
        assert!(actions.cancel(1, Some(Origin::Web)).is_err());
        assert!(actions.cancel(2, None).is_err());
        assert!(!cancellation.flag().load(Ordering::Acquire));
        actions.cancel(1, None).unwrap();
        assert!(cancellation.flag().load(Ordering::Acquire));
        assert!(actions.web_result(1).is_none());
        release.send(()).unwrap();
        actions.shutdown().unwrap();
        let (_, result) = actions.poll_native(1, 0);
        assert!(
            matches!(result.unwrap().unwrap(), Completed::Message(text) if text == "native private completion")
        );
        service.shutdown_blocking().unwrap();
    }

    #[test]
    fn completion_releases_slot_without_ui_polling_and_preserves_private_result() {
        let service = super::super::service().unwrap();
        let client = service.client();
        let selection = Selection::new(Document::test_default());
        let actions = Actions::new(&client);
        assert_eq!(actions.cold_revision(), 0);
        let id = actions
            .start(
                &selection,
                Request::Unload(work::Owner {
                    alias: "missing".into(),
                    registration: 1,
                }),
                Origin::Native,
            )
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        // Inspect the completion cell directly; no UI read reaps this action.
        while actions.lock().active.is_some() {
            assert!(std::time::Instant::now() < deadline);
            thread::yield_now();
        }
        assert_eq!(actions.cold_revision(), 1);
        assert!(actions.web_result(id).is_none());
        assert!(actions.cancel(id, Some(Origin::Web)).is_err());
        let (_, result) = actions.poll_native(id, 0);
        assert!(result.unwrap().is_err());
        let next = actions
            .start(
                &selection,
                Request::Unload(work::Owner {
                    alias: "missing".into(),
                    registration: 1,
                }),
                Origin::Web,
            )
            .unwrap();
        assert_eq!(next, id + 1);
        while actions.lock().active.is_some() {
            assert!(std::time::Instant::now() < deadline);
            thread::yield_now();
        }
        assert_eq!(actions.web_result(next).unwrap().state, "failed");
        assert_eq!(actions.cold_revision(), 2);
        actions.shutdown().unwrap();
        service.shutdown_blocking().unwrap();
    }
}
