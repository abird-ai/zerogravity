//! Presentation views retain original native or portable observations.
use super::work::{Owner, Request};
use crate::control_host::Actions;
use zerogravity::{
    Client, Result, Runtime,
    control::{ControlSnapshot, ServeSummary},
    diagnostics::RuntimeStatus,
};
#[cfg(all(feature = "native", target_os = "linux"))]
use zerogravity::{Error, diagnostics::RuntimePhase};

pub(super) enum Host {
    Embedded(Client),
    #[cfg(all(feature = "native", target_os = "linux"))]
    Attached(crate::control_host::attached::Attached),
}
impl Host {
    pub fn runtime(&self) -> Option<&Runtime> {
        match self {
            Self::Embedded(client) => Some(client.runtime()),
            #[cfg(all(feature = "native", target_os = "linux"))]
            Self::Attached(_) => None,
        }
    }
    pub fn snapshot(&self) -> Result<Snapshot> {
        match self {
            Self::Embedded(client) => client.runtime().control().snapshot().map(Snapshot::from),
            #[cfg(all(feature = "native", target_os = "linux"))]
            Self::Attached(control) => Snapshot::attached(control.snapshot()?),
        }
    }
    #[cfg(all(feature = "native", target_os = "linux"))]
    pub fn observer(&self) -> Result<Option<Observer>> {
        match self {
            Self::Embedded(_) => Ok(None),
            Self::Attached(control) => Observer::new(control.clone()).map(Some),
        }
    }
    pub fn library(&self, target: crate::control_host::Target) -> super::library::Library {
        match self {
            Self::Embedded(_) => super::library::Library::new(target),
            #[cfg(all(feature = "native", target_os = "linux"))]
            Self::Attached(control) => super::library::Library::attached(target, control.clone()),
        }
    }
    pub fn actions(&self) -> Actions {
        match self {
            Self::Embedded(client) => Actions::new(client),
            #[cfg(all(feature = "native", target_os = "linux"))]
            Self::Attached(control) => Actions::attached(control.clone()),
        }
    }
    pub fn permissions(&self) -> Permissions {
        match self {
            Self::Embedded(_) => Permissions::default(),
            #[cfg(all(feature = "native", target_os = "linux"))]
            Self::Attached(control) => {
                let grants = control.client.grants();
                Permissions {
                    attached: true,
                    run: grants.run && grants.private_details,
                    unload: grants.manage_models,
                    start: control.listener_command_available("start_listener"),
                    stop: control.listener_command_available("stop_listener"),
                    load: control.configured_load_available(),
                    browse: control.source_browse_available(false),
                    edit_sources: control.source_management_available(),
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
            #[cfg(all(feature = "native", target_os = "linux"))]
            Request::ReadSources | Request::ReplaceSources { .. } => permissions.edit_sources,
            Request::Inspect(_) => permissions.cache[0],
            Request::Verify(_) => permissions.cache[1],
            Request::Alias { .. } => permissions.cache[2],
            Request::Reclaim { .. } => permissions.cache[3],
            #[cfg(all(feature = "native", target_os = "linux"))]
            Request::StartListener { .. } => permissions.start,
            #[cfg(all(feature = "native", target_os = "linux"))]
            Request::StopListener(_) => permissions.stop,
            _ => false,
        }
    }
    #[cfg(all(feature = "web", feature = "native", target_os = "linux"))]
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
    pub run: bool,
    pub unload: bool,
    pub start: bool,
    pub stop: bool,
    pub load: bool,
    pub browse: bool,
    pub edit_sources: bool,
    pub online_browse: bool,
    pub repository: bool,
    pub cache: [bool; 4],
}
impl Default for Permissions {
    fn default() -> Self {
        Self {
            attached: false,
            run: true,
            unload: true,
            start: true,
            stop: true,
            load: true,
            browse: true,
            edit_sources: true,
            online_browse: true,
            repository: true,
            cache: [true; 4],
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
    #[cfg(all(feature = "native", target_os = "linux"))]
    Attached {
        value: Box<zerogravity::client::adapter::ControlSnapshot>,
        status: RuntimeStatus,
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
            #[cfg(all(feature = "native", target_os = "linux"))]
            Self::Attached { .. } => None,
        }
    }
    #[cfg(test)]
    pub fn native_mut(&mut self) -> Option<&mut ControlSnapshot> {
        match self {
            Self::Native(value) => Some(value),
            #[cfg(all(feature = "native", target_os = "linux"))]
            Self::Attached { .. } => None,
        }
    }
    #[cfg(all(feature = "native", target_os = "linux"))]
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
        Ok(Self::Attached { value, status })
    }
    #[cfg(all(feature = "native", target_os = "linux"))]
    pub fn remote(&self) -> Option<&zerogravity::client::adapter::ControlSnapshot> {
        match self {
            Self::Attached { value, .. } => Some(value),
            Self::Native(_) => None,
        }
    }
    pub fn service_id(&self) -> Option<u64> {
        #[cfg(all(feature = "native", target_os = "linux"))]
        if let Some(value) = self.remote() {
            return Some(value.service_id);
        }
        None
    }
    pub fn status(&self) -> RuntimeStatus {
        match self {
            Self::Native(value) => value.runtime.status,
            #[cfg(all(feature = "native", target_os = "linux"))]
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
            #[cfg(all(feature = "native", target_os = "linux"))]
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
            #[cfg(all(feature = "native", target_os = "linux"))]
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
    #[cfg(all(feature = "acquisition", target_os = "linux"))]
    pub fn download(&self) -> Option<&zerogravity::control::DownloadSummary> {
        self.native().and_then(|value| value.download.as_ref())
    }
}

/// One coalesced reader; no native exchange blocks terminal input or shutdown.
#[cfg(all(feature = "native", target_os = "linux"))]
pub(super) struct Observer {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    request: Option<std::sync::mpsc::SyncSender<()>>,
    result: Option<std::sync::mpsc::Receiver<Result<Snapshot>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}
#[cfg(all(feature = "native", target_os = "linux"))]
impl Observer {
    fn new(control: crate::control_host::attached::Attached) -> Result<Self> {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let (request, requests) = mpsc::sync_channel(1);
        let (results, result) = mpsc::sync_channel(1);
        let worker = std::thread::Builder::new().name("zg-tui-observer".into()).spawn(move || {
            while requests.recv().is_ok() {
                if stopped.load(Ordering::Acquire) { break; }
                let observation = control.block_on(async {
                    tokio::select! {
                        value = control.snapshot_async() => Some(value.and_then(Snapshot::attached)),
                        _ = async {
                            while !stopped.load(Ordering::Acquire) {
                                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                            }
                        } => None,
                    }
                });
                let Some(observation) = observation else { break };
                if results.send(observation).is_err() { break; }
            }
        })?;
        Ok(Self {
            stop,
            request: Some(request),
            result: Some(result),
            worker: Some(worker),
        })
    }
    pub fn request(&self) {
        if let Some(request) = &self.request {
            let _ = request.try_send(());
        }
    }
    pub fn poll(&self) -> Option<Result<Snapshot>> {
        match self.result.as_ref()?.try_recv() {
            Ok(result) => Some(result),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(Err(Error::State(
                "Original host observation worker stopped".into(),
            ))),
        }
    }
    pub fn close(&mut self) -> Result<()> {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        self.request.take();
        self.result.take();
        self.worker.take().map_or(Ok(()), |worker| {
            worker
                .join()
                .map_err(|_| Error::State("TUI observation worker panicked".into()))
        })
    }
}
#[cfg(all(feature = "native", target_os = "linux"))]
impl Drop for Observer {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(all(test, feature = "native", target_os = "linux"))]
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
