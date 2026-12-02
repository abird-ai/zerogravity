//! Presentation views retain original native or portable observations.
use super::work::{Owner, Request};
use crate::control_host::Actions;
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use zerogravity::{
    Client, Result, Runtime,
    control::{ControlSnapshot, ServeSummary},
    diagnostics::RuntimeStatus,
};
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
use zerogravity::{
    Error,
    client::adapter::{AcquisitionRequest, DownloadRef, DownloadView},
    control::DownloadCommand,
    diagnostics::RuntimePhase,
};

pub(super) enum Host {
    Embedded(Client),
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    Attached(crate::control_host::attached::Attached),
}
impl Host {
    pub fn runtime(&self) -> Option<&Runtime> {
        match self {
            Self::Embedded(client) => Some(client.runtime()),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached(_) => None,
        }
    }
    pub fn snapshot(&self) -> Result<Snapshot> {
        match self {
            Self::Embedded(client) => client.runtime().control().snapshot().map(Snapshot::from),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached(control) => Snapshot::attached(control.snapshot()?),
        }
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn observer(&self) -> Result<Option<Observer>> {
        match self {
            Self::Embedded(_) => Ok(None),
            Self::Attached(control) => Observer::new(control.clone()).map(Some),
        }
    }
    pub fn library(&self, target: crate::control_host::Target) -> super::library::Library {
        match self {
            Self::Embedded(_) => super::library::Library::new(target),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached(control) => super::library::Library::attached(target, control.clone()),
        }
    }
    pub fn actions(&self) -> Actions {
        match self {
            Self::Embedded(client) => Actions::new(client),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached(control) => Actions::attached(control.clone()),
        }
    }
    pub fn permissions(&self) -> Permissions {
        match self {
            Self::Embedded(_) => Permissions::default(),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached(control) => {
                let grants = control.client.grants();
                Permissions {
                    attached: true,
                    download_observation: control.download_observation_available(),
                    control_download: control.download_control_available(),
                    acquisition_quant: control.acquisition_quant_available(),
                    preview_acquisition: control.acquisition_available(false, false),
                    online_acquisition_preview: control.acquisition_available(false, true),
                    acquire: control.acquisition_available(true, false),
                    run: grants.run && grants.private_details,
                    unload: grants.manage_models,
                    start: control.listener_command_available("start_listener"),
                    stop: control.listener_command_available("stop_listener"),
                    load: control.configured_load_available(),
                    browse: control.source_browse_available(false),
                    edit_sources: control.source_management_available(),
                    profiles: control.profile_management_available(),
                    online_browse: control.source_browse_available(true),
                    repository: control.repository_available(),
                    cache: [
                        "inspect_cache",
                        "verify_cache",
                        "alias_cache",
                        "reclaim_cache",
                    ]
                    .map(|command| control.cache_command_available(command)),
                }
            }
        }
    }
    pub fn allows(&self, request: &Request) -> bool {
        let permissions = self.permissions();
        if !permissions.attached {
            return true;
        }
        match request {
            Request::Invoke { .. } => permissions.run,
            Request::Unload(_) => permissions.unload,
            Request::Load {
                prompt, execution, ..
            } => {
                permissions.load
                    && *execution == crate::control_host::execution::Execution::default()
                    && (prompt.is_none() || permissions.run)
            }
            Request::Browse { online, .. } => {
                permissions.browse && (!online || permissions.online_browse)
            }
            Request::Repository { .. } => permissions.repository,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Request::ReadSources | Request::ReplaceSources { .. } => permissions.edit_sources,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Request::AttachedProfile(_) => permissions.profiles,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Request::PreviewAcquisition { request, offline } => {
                permissions.supports_selector(request)
                    && if *offline {
                        permissions.preview_acquisition
                    } else {
                        permissions.online_acquisition_preview
                    }
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Request::Acquire { request, consent } => {
                *consent && permissions.acquire && permissions.supports_selector(request)
            }
            Request::Inspect(_) => permissions.cache[0],
            Request::Verify(_) => permissions.cache[1],
            Request::Alias { .. } => permissions.cache[2],
            Request::Reclaim { .. } => permissions.cache[3],
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Request::StartListener { .. } => permissions.start,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Request::StopListener(_) => permissions.stop,
            _ => false,
        }
    }
    #[cfg(all(
        feature = "web",
        feature = "native",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub fn attached_control(&self) -> Option<&crate::control_host::attached::Attached> {
        match self {
            Self::Attached(control) => Some(control),
            Self::Embedded(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Permissions {
    pub attached: bool,
    pub download_observation: bool,
    pub control_download: bool,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub acquisition_quant: bool,
    pub preview_acquisition: bool,
    pub online_acquisition_preview: bool,
    pub acquire: bool,
    pub run: bool,
    pub unload: bool,
    pub start: bool,
    pub stop: bool,
    pub load: bool,
    pub browse: bool,
    pub edit_sources: bool,
    pub profiles: bool,
    pub online_browse: bool,
    pub repository: bool,
    pub cache: [bool; 4],
}
impl Permissions {
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn supports_selector(&self, request: &AcquisitionRequest) -> bool {
        self.acquisition_quant || !matches!(request, AcquisitionRequest::Quant { .. })
    }
    pub fn stage_acquisition(&self) -> bool {
        self.preview_acquisition || self.acquire
    }
}
impl Default for Permissions {
    fn default() -> Self {
        Self {
            attached: false,
            download_observation: cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            )),
            control_download: cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            )),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            acquisition_quant: false,
            preview_acquisition: false,
            online_acquisition_preview: false,
            acquire: false,
            run: true,
            unload: true,
            start: true,
            stop: true,
            load: true,
            browse: true,
            edit_sources: true,
            profiles: false,
            online_browse: cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            )),
            repository: cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            )),
            cache: [cfg!(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos")
            )); 4],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Binding {
    pub service: Option<u64>,
    pub generation: u64,
    pub address: std::net::SocketAddr,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Listener {
    Unavailable,
    Idle,
    Transitioning,
    Listening(Binding),
    Finished(Binding),
}

pub(super) enum Snapshot {
    Native(Box<ControlSnapshot>),
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    Attached {
        value: Box<zerogravity::client::adapter::ControlSnapshot>,
        status: RuntimeStatus,
        download: Option<Box<DownloadView>>,
        download_warning: Option<&'static str>,
    },
}
impl From<ControlSnapshot> for Snapshot {
    fn from(value: ControlSnapshot) -> Self {
        Self::Native(Box::new(value))
    }
}
impl Snapshot {
    pub fn native(&self) -> Option<&ControlSnapshot> {
        match self {
            Self::Native(value) => Some(value),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached { .. } => None,
        }
    }
    #[cfg(test)]
    pub fn native_mut(&mut self) -> Option<&mut ControlSnapshot> {
        match self {
            Self::Native(value) => Some(value),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached { .. } => None,
        }
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn attached(value: Box<zerogravity::client::adapter::ControlSnapshot>) -> Result<Self> {
        let status = &value.runtime.status;
        let phase = match status.phase.as_str() {
            "empty" => RuntimePhase::Empty,
            "loading" => RuntimePhase::Loading,
            "ready" => RuntimePhase::Ready,
            "retiring" => RuntimePhase::Retiring,
            "joining" => RuntimePhase::Joining,
            "closed" => RuntimePhase::Closed,
            _ => {
                return Err(Error::Unsupported(
                    "Original host runtime phase is unsupported".into(),
                ));
            }
        };
        if value.runtime.models.iter().any(|model| {
            !matches!(
                model.lifecycle.as_str(),
                "ready" | "draining" | "retiring" | "retired" | "failed"
            )
        }) {
            return Err(Error::Unsupported(
                "Original host model lifecycle is unsupported".into(),
            ));
        }
        if value.serving.as_ref().is_some_and(|listener| {
            !matches!(
                listener.state.as_str(),
                "unavailable" | "idle" | "transitioning" | "listening" | "finished"
            ) || listener
                .reference
                .as_ref()
                .is_some_and(|reference| reference.service_id != value.service_id)
                || (matches!(listener.state.as_str(), "listening" | "finished")
                    && listener.reference.is_none())
        }) {
            return Err(Error::State(
                "Original listener observation is invalid".into(),
            ));
        }
        let status = RuntimeStatus {
            closed: status.closed,
            phase,
            failed: status.failed,
            loaded_models: status.loaded_models,
            loaded_owners: status.loaded_owners,
            execution_adapters: status.execution_adapters,
        };
        Ok(Self::Attached {
            value,
            status,
            download: None,
            download_warning: Some("Waiting for the original host download observation"),
        })
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn remote(&self) -> Option<&zerogravity::client::adapter::ControlSnapshot> {
        match self {
            Self::Attached { value, .. } => Some(value),
            Self::Native(_) => None,
        }
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn remote_download(&self) -> Option<&DownloadView> {
        match self {
            Self::Attached { download, .. } => download.as_deref(),
            Self::Native(_) => None,
        }
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn download_warning(&self) -> Option<&'static str> {
        match self {
            Self::Attached {
                download_warning, ..
            } => *download_warning,
            Self::Native(_) => None,
        }
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn observed_download(&mut self, observation: Result<Option<DownloadView>>) {
        if let Self::Attached {
            download,
            download_warning,
            ..
        } = self
        {
            match observation {
                Ok(row) => {
                    *download = row.map(Box::new);
                    *download_warning = None;
                }
                Err(_) => {
                    *download = None;
                    *download_warning = Some(crate::control_host::attached::DOWNLOAD_WARNING);
                }
            }
        }
    }
    /// Revoke only transfer actionability; unrelated original facts remain visible.
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn clear_remote_download(&mut self) {
        if let Self::Attached {
            download,
            download_warning,
            ..
        } = self
        {
            *download = None;
            *download_warning = Some("Waiting for the original host download observation");
        }
    }
    pub fn service_id(&self) -> Option<u64> {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let Some(value) = self.remote() {
            return Some(value.service_id);
        }
        None
    }
    pub fn status(&self) -> RuntimeStatus {
        match self {
            Self::Native(value) => value.runtime.status,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached { status, .. } => *status,
        }
    }
    pub fn owners(&self, query: &str) -> Vec<Owner> {
        match self {
            Self::Native(value) => value
                .runtime
                .catalog
                .iter()
                .filter(|model| model.lifecycle == zerogravity::models::ModelLifecycle::Ready)
                .filter(|model| {
                    model
                        .aliases
                        .iter()
                        .any(|alias| alias.to_ascii_lowercase().contains(query))
                })
                .filter_map(|model| {
                    model.aliases.first().map(|alias| Owner {
                        alias: alias.clone(),
                        registration: model.registration_id,
                    })
                })
                .collect(),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached { value, .. } => value
                .runtime
                .models
                .iter()
                .filter(|model| model.lifecycle == "ready")
                .filter(|model| {
                    model
                        .aliases
                        .iter()
                        .any(|alias| alias.to_ascii_lowercase().contains(query))
                })
                .filter_map(|model| {
                    model.aliases.first().map(|alias| Owner {
                        alias: alias.clone(),
                        registration: model.registration_id,
                    })
                })
                .collect(),
        }
    }
    pub fn listener(&self) -> Listener {
        match self {
            Self::Native(value) => match value.serving {
                ServeSummary::Unavailable => Listener::Unavailable,
                ServeSummary::Idle => Listener::Idle,
                ServeSummary::Transitioning => Listener::Transitioning,
                ServeSummary::Listening { binding, .. } => Listener::Listening(Binding {
                    service: None,
                    generation: binding.generation,
                    address: binding.address,
                }),
                ServeSummary::Finished { binding } => Listener::Finished(Binding {
                    service: None,
                    generation: binding.generation,
                    address: binding.address,
                }),
            },
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached { value, .. } => match value.serving.as_ref() {
                Some(listener) => {
                    let binding = listener.reference.as_ref().map(|reference| Binding {
                        service: Some(reference.service_id),
                        generation: reference.generation,
                        address: reference.address,
                    });
                    match (listener.state.as_str(), binding) {
                        ("idle", _) => Listener::Idle,
                        ("transitioning", _) => Listener::Transitioning,
                        ("listening", Some(binding)) => Listener::Listening(binding),
                        ("finished", Some(binding)) => Listener::Finished(binding),
                        _ => Listener::Unavailable,
                    }
                }
                None => Listener::Unavailable,
            },
        }
    }
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    pub fn download(&self) -> Option<&zerogravity::control::DownloadSummary> {
        self.native().and_then(|value| value.download.as_ref())
    }
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
enum ObserveRequest {
    Read,
    Control(DownloadRef, DownloadCommand),
}
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(super) struct Observed {
    pub value: Result<Snapshot>,
    pub control_message: Option<String>,
}

/// One bounded, ordered worker on the fixed Attached/reactor, independent of
/// Actions. Read requests coalesce; an admitted control is sent exactly once.
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(super) struct Observer {
    stop: Arc<AtomicBool>,
    request: Option<mpsc::SyncSender<ObserveRequest>>,
    read_pending: Arc<AtomicBool>,
    downloads: Arc<AtomicBool>,
    result: Option<mpsc::Receiver<Observed>>,
    worker: Option<std::thread::JoinHandle<()>>,
    download_pending: bool,
}
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
impl Observer {
    fn new(control: crate::control_host::attached::Attached) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let read_pending = Arc::new(AtomicBool::new(false));
        let downloads = Arc::new(AtomicBool::new(false));
        // At most one queued Read and one Control; results may backpressure only
        // this worker, never terminal input. Close drops the receiver before join.
        let (request, requests) = mpsc::sync_channel(2);
        let (results, result) = mpsc::sync_channel(1);
        let worker = {
            let stopped = Arc::clone(&stop);
            let queued = Arc::clone(&read_pending);
            let downloads = Arc::clone(&downloads);
            std::thread::Builder::new().name("zg-tui-observer".into()).spawn(move || {
                while let Ok(request) = requests.recv() {
                    if stopped.load(Ordering::Acquire) { break; }
                    let (command, download) = match request {
                        ObserveRequest::Read => {
                            queued.store(false, Ordering::Release);
                            (None, downloads.swap(false, Ordering::AcqRel))
                        }
                        ObserveRequest::Control(reference, command) => (Some((reference, command)), true),
                    };
                    let observation = control.block_on(async {
                        tokio::select! {
                            _ = Self::until_stopped(&stopped) => None,
                            value = async {
                                let control_message = if let Some((reference, command)) = command {
                                    Some(match control.control_download(reference, command).await {
                                        Ok(()) => format!(
                                            "{command:?} requested for download {} (Service {}); acknowledgement is not completion",
                                            reference.id, reference.service_id,
                                        ),
                                        Err(error) => format!(
                                            "Download control failed or acknowledgement unavailable: {error}. Command was not retried."
                                        ),
                                    })
                                } else { None };
                                // Always sample after the one native command, including failure.
                                Observed { value: Self::sample(&control, download).await, control_message }
                            } => Some(value),
                        }
                    });
                    let Some(observation) = observation else { break };
                    if results.send(observation).is_err() { break; }
                }
            })?
        };
        Ok(Self {
            stop,
            request: Some(request),
            read_pending,
            downloads,
            result: Some(result),
            worker: Some(worker),
            download_pending: false,
        })
    }
    async fn sample(
        control: &crate::control_host::attached::Attached,
        downloads: bool,
    ) -> Result<Snapshot> {
        let (snapshot, download) = tokio::join!(control.snapshot_async(), async {
            if downloads {
                Some(control.download_async().await)
            } else {
                None
            }
        });
        snapshot.and_then(Snapshot::attached).map(|mut snapshot| {
            // Transfer-only failure clears actionability, not unrelated host facts.
            if let Some(download) = download {
                snapshot.observed_download(download);
            }
            snapshot
        })
    }
    async fn until_stopped(stop: &AtomicBool) {
        while !stop.load(Ordering::Acquire) {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    }
    /// Merge Download demand into the one queued Read, without scanning partials.
    pub fn request(&self, downloads: bool) {
        if let Some(request) = &self.request {
            if downloads {
                self.downloads.store(true, Ordering::Release);
            }
            if !self.read_pending.swap(true, Ordering::AcqRel)
                && request.try_send(ObserveRequest::Read).is_err()
            {
                self.read_pending.store(false, Ordering::Release);
            }
        }
    }
    pub fn poll(&mut self) -> Option<Observed> {
        match self.result.as_ref()?.try_recv() {
            Ok(mut observation) => {
                if observation.control_message.is_some() {
                    self.download_pending = false;
                } else if self.download_pending
                    && let Ok(snapshot) = &mut observation.value
                {
                    // FIFO puts all pre-command results before its combined fresh result.
                    // Suppress only their transfer; preserve runtime/listener/model facts.
                    snapshot.clear_remote_download();
                }
                Some(observation)
            }
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                let control_message = self.download_pending.then(||
                    "Original download control worker stopped; acceptance may be unknown. Refresh the original host; command was not replayed.".into()
                );
                self.download_pending = false;
                Some(Observed {
                    value: Err(Error::State(
                        "Original host observation worker stopped".into(),
                    )),
                    control_message,
                })
            }
        }
    }
    pub fn download_pending(&self) -> bool {
        self.download_pending
    }
    /// No IO on terminal input. UI checks the visible row; original fixed grants,
    /// exact reference and live state remain authoritative at the native owner.
    pub fn control_download(
        &mut self,
        reference: DownloadRef,
        command: DownloadCommand,
    ) -> Result<()> {
        if self.download_pending() {
            return Err(Error::State(
                "Await the control acknowledgement and fresh observation".into(),
            ));
        }
        self.request
            .as_ref()
            .filter(|_| !self.stop.load(Ordering::Acquire))
            .ok_or_else(|| Error::State("Original host observation worker stopped".into()))?
            .try_send(ObserveRequest::Control(reference, command))
            .map_err(|_| {
                Error::State("Download control was not queued; refresh before retrying".into())
            })?;
        self.download_pending = true;
        Ok(())
    }
    pub fn close(&mut self) -> Result<()> {
        self.stop.store(true, Ordering::Release);
        self.request.take();
        self.result.take();
        self.worker.take().map_or(Ok(()), |worker| {
            worker
                .join()
                .map_err(|_| Error::State("TUI observation worker panicked".into()))
        })
    }
}
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
impl Drop for Observer {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(all(
    test,
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
pub(super) mod tests {
    use super::*;
    pub fn portable() -> Box<zerogravity::client::adapter::ControlSnapshot> {
        serde_json::from_value(serde_json::json!({
            "service_id": 9007199254740993u64,
            "runtime": {
                "status": { "closed": false, "phase": "ready", "failed": false,
                    "loaded_models": 2, "loaded_owners": 1, "execution_adapters": 1 },
                "scheduler": null,
                "models": [{ "registration_id": 9007199254740995u64,
                    "aliases": ["fixture", "search-alias"], "lifecycle": "ready",
                    "admitted_requests": 1, "independent_retirement": true,
                    "capabilities": null,
                    "performance": { "loaded_ms": 1200, "output_tokens": 7,
                        "completed_requests": 1, "avg_decode_tps": 12.5, "avg_ttft_ms": null,
                        "ttft_samples": 0, "decode_intervals": 6, "last_completed": null }
                }]
            },
            "serving": { "state": "listening", "reference": {
                "service_id": 9007199254740993u64, "generation": 9007199254740997u64,
                "address": "127.0.0.1:8099"
            }}
        }))
        .unwrap()
    }
    #[test]
    fn portable_owner_and_listener_identity_remain_exact_and_unknown_states_refuse() {
        let value = portable();
        let snapshot = Snapshot::attached(value.clone()).unwrap();
        assert!(snapshot.native().is_none());
        assert_eq!(
            snapshot.owners("search")[0],
            Owner {
                alias: "fixture".into(),
                registration: 9007199254740995,
            }
        );
        assert_eq!(
            snapshot.listener(),
            Listener::Listening(Binding {
                service: Some(9007199254740993),
                generation: 9007199254740997,
                address: "127.0.0.1:8099".parse().unwrap(),
            })
        );
        let mut foreign = value.clone();
        foreign
            .serving
            .as_mut()
            .unwrap()
            .reference
            .as_mut()
            .unwrap()
            .service_id += 1;
        assert!(Snapshot::attached(foreign).is_err());
        let mut unknown = value.clone();
        unknown.runtime.status.phase = "new-phase".into();
        assert!(Snapshot::attached(unknown).is_err());
        let mut unknown = value;
        unknown.runtime.models[0].lifecycle = "new-lifecycle".into();
        assert!(Snapshot::attached(unknown).is_err());
    }
}
