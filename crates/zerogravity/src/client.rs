//! Direct native client over one embedded Service and original receipts.
use crate::{
    control::{ControlError as RuntimeControlError, RegisteredModel},
    models::{ModelLoadRequest, ModelSnapshot},
    runtime::text::ServiceError,
    service::{Operation, OperationKind, Result, RetainedValue, Shared},
};
use std::{
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

#[cfg(feature = "serve")]
mod listener;
#[cfg(feature = "serve")]
pub use listener::{ListenerHandle, ServeBuilder};

#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
mod pull;
#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub use pull::{PullBuilder, PullInput};
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub(crate) mod cache;
mod native_load;
use native_load::native_aliases;
mod run;
pub use run::{RunBuilder, RunEvent, RunHandle, RunResult, RunStream, Usage, UsageScope};
pub(crate) use run::{RunCancellation, RunCompletion};
pub mod adapter;
mod control;
pub use control::{
    ControlClient, ControlError, ControlModelHandle, ControlRunBuilder, ControlRunEvent,
    ControlRunHandle, ControlRunStream, RunRef,
};
mod observations;
pub use observations::{
    MAX_OBSERVATION_PAGE, OBSERVATION_CAPACITY, ObservationCursor, ObservationEvent,
    ObservationFailure, ObservationKind, ObservationPage, Observations,
};
mod resources;
pub use resources::{
    RegionResourceEstimate, ResourceAccountingScope, ResourceConsistency, ResourceCounters,
    ResourceLimits, ResourceObservation, ResourceQuery, ResourceQueue, ResourceSampleWindow,
    Resources, SchedulerHostBudget, SchedulerObservation,
};
mod recipes;
pub use recipes::Recipes;
mod checkpoints;
#[cfg(all(
    feature = "cpu",
    feature = "model-qwen35",
    feature = "state-checkpoint"
))]
pub use checkpoints::Checkpoints;
pub use checkpoints::{
    CheckpointRef, CheckpointSnapshot, CommittedCheckpointCompatibility,
    CommittedCheckpointMetadata,
};
pub mod inspection;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
mod programs;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
pub use programs::{MappingDrafts, ModelDrafts};
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
pub(crate) mod execution;
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
pub use execution::RegionHandle;
mod region;
pub use region::{RegionReference, RegionSnapshot};
mod activations;
mod tasks;
pub use tasks::{
    Drafts, TaskBindingReference, TaskBindingSnapshot, TaskHandle, TaskReference, TaskSnapshot,
    TaskStageSnapshot,
};
mod settings;
pub use settings::{ConfigurationSnapshot, ConfigurationTarget, SettingChange, Settings};
mod discovery;
pub use crate::service::{CancelStatus, OperationId, OperationPage, OperationSnapshot};
pub use discovery::{SourcePage, SourceQuery, SourceSnapshot, Sources};

/// A borrowed view of this service's bounded management outcomes.
pub struct Operations<'a> {
    shared: &'a Shared,
}
impl Operations<'_> {
    pub fn get(&self, id: OperationId) -> Result<OperationSnapshot> {
        self.shared.operations.get(id)
    }
    pub fn list(&self, after: Option<OperationId>, limit: usize) -> Result<OperationPage> {
        self.shared.operations.list(after, limit)
    }
    pub fn cancel(&self, id: OperationId) -> Result<CancelStatus> {
        self.shared.operations.cancel(id)
    }
}

#[derive(Clone)]
pub struct Client {
    pub(crate) shared: Arc<Shared>,
}
impl Client {
    pub(crate) fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }
    /// Connect to an existing Service. The returned owned control view has no
    /// borrowed Runtime or shutdown authority. Failure never starts a host.
    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub async fn connect(
        endpoint: &crate::native::Endpoint,
    ) -> std::result::Result<ControlClient, crate::native::Error> {
        ControlClient::connect(endpoint).await
    }
    /// Connect to the existing default local endpoint without creating a host
    /// or its runtime directory, acquiring ownership, or falling back to embed.
    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub async fn connect_local() -> std::result::Result<ControlClient, crate::native::Error> {
        Self::connect(&crate::native::Endpoint::existing_default()?).await
    }
    pub fn restricted(&self, grants: adapter::Grants) -> adapter::AdapterClient {
        adapter::AdapterClient::new(self.clone(), grants)
    }
    /// Trusted command namespace, not a tenant or authorization boundary.
    pub fn restricted_scoped(
        &self,
        grants: adapter::Grants,
        scope: impl Into<String>,
    ) -> adapter::AdapterClient {
        adapter::AdapterClient::new_scoped(self.clone(), grants, scope.into())
    }
    /// Advanced borrowed view; the Service remains the shutdown owner.
    pub fn runtime(&self) -> &crate::Runtime {
        &self.shared.runtime
    }
    pub fn operational(&self) -> crate::operational::Log {
        self.shared.operational.clone()
    }
    pub fn operations(&self) -> Operations<'_> {
        Operations {
            shared: &self.shared,
        }
    }
    pub fn settings(&self, target: ConfigurationTarget) -> Settings {
        Settings::new(self.clone(), target)
    }
    pub fn sources(&self, target: ConfigurationTarget) -> Sources {
        Sources::new(self.clone(), target)
    }
    /// Cold builder. Existing local/cache bytes only; acquisition is explicit.
    pub fn load(&self, input: impl Into<LoadInput>) -> LoadBuilder {
        LoadBuilder {
            client: self.clone(),
            input: Some(input.into()),
            pending: None,
        }
    }
    /// Atomically load the requested routes; supported live additions preserve existing owners.
    pub fn load_routes(&self, request: ModelLoadRequest) -> Operation<Vec<ModelHandle>> {
        let client = self.clone();
        self.shared.submit_recorded(
            OperationKind::Load,
            move |runtime, _| {
                let aliases = native_aliases(&request);
                runtime.control().load(request)?;
                handles_for(&client, &aliases)
            },
            |models| RetainedValue::Models(models.iter().map(ModelHandle::reference).collect()),
        )
    }
    /// Load an already resolved plan through the original atomic catalog owner.
    pub fn load_plan(&self, plan: crate::loading::Plan) -> Operation<Vec<ModelHandle>> {
        let client = self.clone();
        self.shared.submit_with(
            Some(OperationKind::Load),
            plan.cancellation(),
            move |runtime, cancel| {
                if cancel.load(std::sync::atomic::Ordering::Acquire) {
                    return Err(
                        ServiceError::new(499, "cancelled", "model loading was cancelled").into(),
                    );
                }
                let aliases = plan.aliases();
                plan.load(runtime.control())?;
                handles_for(&client, &aliases)
            },
            |models| RetainedValue::Models(models.iter().map(ModelHandle::reference).collect()),
        )
    }
    /// Prepare and atomically load the original declared route set.
    pub fn load_prepared_routes(
        &self,
        request: crate::run_policy::Request,
        settings: crate::pipelines::ServeDoc,
        pending_override: Option<Option<usize>>,
    ) -> Operation<Vec<ModelHandle>> {
        self.load_prepared_routes_observed(request, settings, pending_override, |_| {})
    }
    pub fn load_prepared_routes_observed(
        &self,
        request: crate::run_policy::Request,
        settings: crate::pipelines::ServeDoc,
        pending_override: Option<Option<usize>>,
        observe: impl Fn(&str) + Send + 'static,
    ) -> Operation<Vec<ModelHandle>> {
        let client = self.clone();
        self.shared.submit_recorded(
            OperationKind::Load,
            move |runtime, cancel| {
                let plan = crate::loading::prepare(
                    request,
                    settings,
                    pending_override,
                    Arc::clone(cancel),
                    &observe,
                )?
                .ok_or_else(|| {
                    ServiceError::new(499, "cancelled", "model preparation was cancelled")
                })?;
                let aliases = plan.aliases();
                plan.load(runtime.control())?;
                handles_for(&client, &aliases)
            },
            |models| RetainedValue::Models(models.iter().map(ModelHandle::reference).collect()),
        )
    }
    /// Inspect source/device policy and budgets without registering or loading a model.
    /// A successful check is an observation, not a reservation; load revalidates it.
    pub fn check_prepared_routes(
        &self,
        request: crate::run_policy::Request,
        settings: crate::pipelines::ServeDoc,
        pending_override: Option<Option<usize>>,
    ) -> Operation<()> {
        self.check_prepared_routes_observed(request, settings, pending_override, |_| {})
    }
    pub fn check_prepared_routes_observed(
        &self,
        request: crate::run_policy::Request,
        settings: crate::pipelines::ServeDoc,
        pending_override: Option<Option<usize>>,
        observe: impl Fn(&str) + Send + 'static,
    ) -> Operation<()> {
        self.shared.submit_recorded(
            OperationKind::LoadCheck,
            move |_, cancel| {
                crate::loading::prepare(
                    request,
                    settings,
                    pending_override,
                    Arc::clone(cancel),
                    &observe,
                )?
                .ok_or_else(|| {
                    ServiceError::new(499, "cancelled", "model preparation was cancelled")
                })?;
                Ok(())
            },
            |()| RetainedValue::Done,
        )
    }
    /// Expose this runtime's configured route set through its original listener.
    #[cfg(feature = "serve")]
    pub fn start_serving(
        &self,
        options: crate::control::ServeOptions,
    ) -> Operation<crate::control::ServeBinding> {
        self.shared.submit_recorded(
            OperationKind::Serve,
            move |runtime, _| Ok(runtime.control().start_serving(options)?),
            |binding| RetainedValue::Serving(*binding),
        )
    }
    /// Generation is relative to this Client's Service-owned listener slot.
    #[cfg(feature = "serve")]
    pub fn stop_serving(&self, generation: u64) -> Operation<()> {
        self.shared.submit_recorded(
            OperationKind::StopServing,
            move |runtime, _| {
                runtime.control().stop_serving(generation)?;
                Ok(())
            },
            |()| RetainedValue::Done,
        )
    }
    /// Recover a live view from a retained exact registration reference.
    pub fn model(&self, reference: ModelReference) -> Result<ModelHandle> {
        if reference.service_id != self.shared.id {
            return Err(RuntimeControlError::Service(ServiceError::new(
                409,
                "wrong_service",
                "model belongs to another service",
            )));
        }
        let model = ModelHandle {
            client: self.clone(),
            reference,
        };
        model.inspect()?;
        Ok(model)
    }
    pub fn resolve(&self, alias: &str) -> Result<ModelHandle> {
        self.shared.require_open()?;
        self.shared
            .runtime
            .models()
            .snapshot()?
            .into_iter()
            .find_map(|snapshot| {
                snapshot
                    .aliases
                    .iter()
                    .any(|candidate| candidate == alias)
                    .then(|| ModelHandle {
                        client: self.clone(),
                        reference: ModelReference {
                            alias: alias.into(),
                            registration_id: snapshot.registration_id,
                            service_id: self.shared.id,
                        },
                    })
            })
            .ok_or_else(|| {
                RuntimeControlError::Service(ServiceError::new(
                    404,
                    "model_not_found",
                    "model is not registered",
                ))
            })
    }
    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn pull(&self, request: impl Into<PullInput>) -> PullBuilder {
        PullBuilder {
            client: self.clone(),
            input: Some(request.into()),
            pending: None,
        }
    }
    pub fn inspect(&self) -> Result<crate::control::ControlSnapshot> {
        Ok(self.shared.runtime.control().snapshot()?)
    }
    pub fn unload(&self, reference: ModelReference) -> Operation<()> {
        let service_id = self.shared.id;
        self.shared.submit_recorded(
            OperationKind::Unload,
            move |runtime, _| {
                if reference.service_id != service_id {
                    return Err(RuntimeControlError::Service(ServiceError::new(
                        409,
                        "wrong_service",
                        "model belongs to another service",
                    )));
                }
                runtime.control().unload(reference.borrowed())?;
                Ok(())
            },
            |()| RetainedValue::Done,
        )
    }
    #[cfg(feature = "serve")]
    pub fn serve(&self, model: &ModelHandle) -> ServeBuilder {
        ServeBuilder::new(self.clone(), model)
    }
}
fn handles_for(client: &Client, aliases: &[String]) -> Result<Vec<ModelHandle>> {
    let models = handles(client)?;
    aliases
        .iter()
        .map(|alias| {
            models
                .iter()
                .find(|model| model.reference.alias == *alias)
                .cloned()
                .ok_or_else(|| {
                    RuntimeControlError::Core(crate::Error::State(
                        "loaded alias absent from original catalog".into(),
                    ))
                })
        })
        .collect()
}
fn handles(client: &Client) -> Result<Vec<ModelHandle>> {
    let mut result = Vec::new();
    for snapshot in client.shared.runtime.models().snapshot()? {
        for alias in snapshot.aliases {
            result.push(ModelHandle {
                client: client.clone(),
                reference: ModelReference {
                    alias,
                    registration_id: snapshot.registration_id,
                    service_id: client.shared.id,
                },
            });
        }
    }
    Ok(result)
}
/// Exact process-local registration; an alias alone is never an execution permit.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ModelReference {
    pub alias: String,
    pub registration_id: u64,
    pub(crate) service_id: u64,
}
impl ModelReference {
    pub fn service_id(&self) -> u64 {
        self.service_id
    }
    pub(crate) fn borrowed(&self) -> RegisteredModel<'_> {
        RegisteredModel {
            alias: &self.alias,
            registration_id: self.registration_id,
        }
    }
}
#[derive(Clone)]
pub struct ModelHandle {
    pub(crate) client: Client,
    pub(crate) reference: ModelReference,
}
impl ModelHandle {
    pub fn reference(&self) -> ModelReference {
        self.reference.clone()
    }
    pub fn inspect(&self) -> Result<ModelSnapshot> {
        self.client.shared.require_open()?;
        self.client
            .shared
            .runtime
            .models()
            .snapshot()?
            .into_iter()
            .find(|model| {
                model.registration_id == self.reference.registration_id
                    && model.aliases.contains(&self.reference.alias)
            })
            .ok_or_else(|| {
                RuntimeControlError::Service(ServiceError::new(
                    409,
                    "stale_registration",
                    "selected model registration is no longer ready",
                ))
            })
    }
    pub fn run(&self, input: impl Into<String>) -> RunBuilder {
        RunBuilder::new(self.clone(), input.into())
    }
}
pub enum LoadInput {
    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    Acquired(Box<crate::loading::pull::AcquiredSource>),
    Native(Box<ModelLoadRequest>),
    Source(String),
    Path(std::path::PathBuf),
    Prepared {
        request: Box<crate::run_policy::Request>,
        settings: Box<crate::pipelines::ServeDoc>,
        pending_override: Option<Option<usize>>,
    },
}
#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
impl From<crate::loading::pull::AcquiredSource> for LoadInput {
    fn from(value: crate::loading::pull::AcquiredSource) -> Self {
        Self::Acquired(Box::new(value))
    }
}
impl From<ModelLoadRequest> for LoadInput {
    fn from(value: ModelLoadRequest) -> Self {
        Self::Native(Box::new(value))
    }
}
impl From<String> for LoadInput {
    fn from(value: String) -> Self {
        Self::Source(value)
    }
}
impl From<&str> for LoadInput {
    fn from(value: &str) -> Self {
        Self::Source(value.into())
    }
}
impl From<&std::path::Path> for LoadInput {
    fn from(value: &std::path::Path) -> Self {
        Self::Path(value.to_owned())
    }
}
impl From<std::path::PathBuf> for LoadInput {
    fn from(value: std::path::PathBuf) -> Self {
        Self::Path(value)
    }
}
#[must_use = "load builders are cold until awaited or started"]
pub struct LoadBuilder {
    client: Client,
    input: Option<LoadInput>,
    pending: Option<Operation<ModelHandle>>,
}
impl LoadBuilder {
    pub fn start(mut self) -> Operation<ModelHandle> {
        let input = self.input.take().expect("load builder consumed once");
        let client = self.client.clone();
        self.client.shared.submit_recorded(OperationKind::Load, move |runtime, cancel| {
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos", windows)))]
            let input = match input {
                LoadInput::Acquired(acquired) => {
                    let default_root = crate::cache::paths::process_root(None)?;
                    if acquired.cache_options().root.as_ref().is_some_and(|root| root != &default_root) {
                        return Err(RuntimeControlError::Service(ServiceError::new(400, "unsupported_cache_context", "selector loading currently uses the configured default cache; use an explicit native load request for a custom cache")));
                    }
                    LoadInput::Source(acquired.selector())
                }
                input => input,
            };
            let input = match input {
                LoadInput::Path(path) => LoadInput::Source(path.into_os_string().into_string()
                    .map_err(|_| crate::Error::InvalidInput("model source path must be UTF-8".into()))?),
                input => input,
            };
            let preferred_alias = match input {
                LoadInput::Path(_) => unreachable!("path input resolved"),
                #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos", windows)))]
                LoadInput::Acquired(_) => unreachable!("acquired input resolved"),
                LoadInput::Native(request) => {
                    let aliases = native_aliases(&request);
                    if aliases.len() != 1 { return Err(RuntimeControlError::Service(ServiceError::new(400, "route_set_required", "load accepts one alias; use load_routes for an atomic route set"))); }
                    let alias = aliases[0].clone();
                    runtime.control().load(*request)?;
                    Some(alias)
                }
                LoadInput::Source(source) => {
                    let cwd = std::env::current_dir().map_err(crate::Error::Io)?;
                    let route = crate::loading::route(None, &source)?;
                    let alias = route.id.clone();
                    let (request, settings) = crate::run::config::resolve_serving(None, Default::default(), vec![route], &cwd)?;
                    let plan = crate::loading::prepare(request, settings, None, Arc::clone(cancel), &|_| {})?
                        .ok_or_else(|| ServiceError::new(499, "cancelled", "model preparation was cancelled"))?;
                    plan.load(runtime.control())?;
                    Some(alias)
                }
                LoadInput::Prepared { request, settings, pending_override } => {
                    if request.graph.models.len() != 1 { return Err(RuntimeControlError::Service(ServiceError::new(400, "route_set_required", "load accepts one model declaration"))); }
                    let alias = request.graph.models[0].id.clone();
                    let plan = crate::loading::prepare(*request, *settings, pending_override, Arc::clone(cancel), &|_| {})?
                        .ok_or_else(|| ServiceError::new(499, "cancelled", "model preparation was cancelled"))?;
                    plan.load(runtime.control())?;
                    Some(alias)
                }
            };
            let models = handles(&client)?;
            if let Some(alias) = preferred_alias {
                models.into_iter().find(|model| model.reference.alias == alias)
                    .ok_or_else(|| RuntimeControlError::Core(crate::Error::State("loaded alias absent from original catalog".into())))
            } else {
                models.into_iter().next()
                    .ok_or_else(|| RuntimeControlError::Core(crate::Error::State("load published no model registration".into())))
            }
        }, |model| RetainedValue::Models(vec![model.reference()]))
    }
    pub fn wait(self) -> Result<ModelHandle> {
        self.start().wait()
    }
}
impl Future for LoadBuilder {
    type Output = Result<ModelHandle>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.pending.is_none() {
            let builder = LoadBuilder {
                client: self.client.clone(),
                input: self.input.take(),
                pending: None,
            };
            self.pending = Some(builder.start());
        }
        Pin::new(self.pending.as_mut().expect("load operation")).poll(cx)
    }
}
