//! One bounded alias table; aliases share the exact typed prepared owner.
//! Locks occur at admission, request handoff and retirement, never per token.
use super::{
    ServiceError,
    performance::{RegistrationPerformance, RequestTiming},
    worker::SchedulerSnapshot,
};
use crate::model_instance::{
    EmbeddingEncoder, ModelInstance, PreparedModel,
    execution::{Executor, ModelHandle, ModelRetirement, WorkerConfig},
};
use crate::state_cache::{PrefixCacheEviction, PrefixSharingScope};
use crate::transcription::{SpeechRecognizer, SpeechTask};
use crate::{
    Error, Result,
    diagnostics::{ModelCapabilities, ModelLifecycle, ModelSnapshot},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard,
        atomic::{AtomicU64, Ordering},
    },
};
use zerogravity_core::identity::SourceIdentity;

/// Public serving projection. The alias, not the optional display name, is routable.
#[derive(Debug, PartialEq, Eq)]
pub struct ServingModel {
    pub id: String,
    pub name: Option<String>,
    pub text: Option<ServingTextLimits>,
}
#[derive(Debug, PartialEq, Eq)]
pub struct ServingTextLimits {
    pub context: usize,
    pub output: usize,
}

fn cache_display_name(
    alias: &str,
    artifact: crate::diagnostics::ArtifactDescription,
) -> Option<String> {
    if !zerogravity_core::run_policy::SourceSelector::is_snapshot_digest(alias)
        || artifact.cache_snapshot.as_deref() != Some(alias)
    {
        return None;
    }
    // Display a bounded public identifier, never arbitrary diagnostics, paths or URLs.
    let label = |s: &str| {
        !s.is_empty()
            && s != "."
            && s != ".."
            && s.len() <= 96
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    if let Some(revision) = artifact.revision
        && revision
            .repository
            .split_once('/')
            .is_some_and(|(org, repo)| label(org) && label(repo))
    {
        return Some(revision.repository);
    }
    label(&artifact.family).then(|| format!("{} ({})", artifact.family, &alias[..12]))
}

/// A single owner may be visible, draining, or retired. Retired entries may
/// be reclaimed by the next atomic registration; no separate live catalog.
struct OwnerState<M> {
    model: Option<M>,
    lifecycle: ModelLifecycle,
    readers: usize,
    deferred_readers: usize,
    deferred_closed: bool,
}

/// Process-local registration, distinct from the source identity. Aliases
/// share it; even registering the same Arc in a new route set issues a new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RegisteredOwner {
    pub(crate) id: u64,
    pub(crate) source: SourceIdentity,
}
static NEXT_REGISTRATION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
enum RouteModel<M> {
    Text(M),
    Encoder(Arc<dyn EmbeddingEncoder>),
    Speech(Arc<dyn SpeechRecognizer>),
}
impl<M: ModelHandle> RouteModel<M> {
    fn source(&self) -> SourceIdentity {
        match self {
            Self::Text(model) => model.model().source(),
            Self::Encoder(model) => model.source(),
            Self::Speech(model) => model.source(),
        }
    }
}

pub(super) struct Route<A: Executor> {
    registration: RegisteredOwner,
    state: Mutex<OwnerState<RouteModel<A::Model>>>,
    drained: Condvar,
    retire: Option<ModelRetirement<A::Model>>,
    independent_retirement: bool,
    public_realtime_text: bool,
    public_embeddings: bool,
    public_transcription: bool,
    translation: bool,
    public_translation: bool,
    performance: RegistrationPerformance,
    _registration_charge: Option<Arc<super::pending::ServingCharge>>,
}
impl<A: Executor> Route<A> {
    fn new(model: RouteModel<A::Model>) -> Result<Self> {
        let retire = A::selective_retirement();
        let independent_retirement = !matches!(&model, RouteModel::Text(_)) || retire.is_some();
        let public_realtime_text =
            matches!(&model, RouteModel::Text(text) if text.model().public_realtime_text());
        let public_embeddings =
            matches!(&model, RouteModel::Encoder(encoder) if encoder.public_embeddings());
        let public_transcription =
            matches!(&model, RouteModel::Speech(speech) if speech.public_transcription());
        let translation =
            matches!(&model, RouteModel::Speech(speech) if speech.supports_translation());
        let public_translation = translation
            && matches!(&model, RouteModel::Speech(speech) if speech.public_translation());
        let id = NEXT_REGISTRATION
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map_err(|_| Error::Limit("model registration identity exhausted".into()))?;
        Ok(Self {
            registration: RegisteredOwner {
                id,
                source: model.source(),
            },
            state: Mutex::new(OwnerState {
                model: Some(model),
                lifecycle: ModelLifecycle::Ready,
                readers: 0,
                deferred_readers: 0,
                deferred_closed: false,
            }),
            drained: Condvar::new(),
            retire,
            independent_retirement,
            public_realtime_text,
            public_embeddings,
            public_transcription,
            translation,
            public_translation,
            performance: RegistrationPerformance::new(std::time::Instant::now()),
            _registration_charge: None,
        })
    }
    fn state(&self) -> MutexGuard<'_, OwnerState<RouteModel<A::Model>>> {
        // No executor work or destructors run in this critical section.
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
    fn accepting(&self) -> bool {
        self.state().lifecycle == ModelLifecycle::Ready
    }
    fn model(&self) -> Option<RouteModel<A::Model>> {
        let state = self.state();
        if state.lifecycle == ModelLifecycle::Ready {
            state.model.clone()
        } else {
            None
        }
    }
    fn visible_model(&self, public: bool) -> Option<RouteModel<A::Model>> {
        self.model().filter(|model| {
            matches!(model, RouteModel::Text(_))
                || (public
                    && (self.public_embeddings
                        || self.public_transcription
                        || self.public_translation))
        })
    }
    fn matches(&self, model: &Arc<dyn PreparedModel>) -> bool {
        matches!(self.model(), Some(RouteModel::Text(current)) if Arc::ptr_eq(&current.erased(), model))
    }
    fn matches_encoder(&self, model: &Arc<dyn EmbeddingEncoder>) -> bool {
        matches!(self.model(), Some(RouteModel::Encoder(current)) if Arc::ptr_eq(&current, model))
    }
    fn acquire(
        self: &Arc<Self>,
    ) -> std::result::Result<(RouteModel<A::Model>, ModelRead), ServiceError> {
        let mut state = self.state();
        if state.lifecycle != ModelLifecycle::Ready {
            return Err(missing_model());
        }
        let model = state.model.as_ref().ok_or_else(missing_model)?.clone();
        state.readers = state.readers.checked_add(1).ok_or_else(|| {
            ServiceError::new(503, "model_readers", "model request reader count exhausted")
        })?;
        Ok((
            model,
            ModelRead {
                owner: self.clone(),
                timing: RequestTiming::new(std::time::Instant::now()),
                deferred: false,
            },
        ))
    }
    fn close(self: &Arc<Self>) -> Result<SelectiveRetirement> {
        // Only a concrete executor that can retire one independent owner
        // while other owners run may opt in.
        if !self.independent_retirement {
            return Err(Error::Unsupported(
                "executor has no independent model retirement".into(),
            ));
        }
        let mut state = self.state();
        if state.lifecycle != ModelLifecycle::Ready {
            return Err(Error::State("model is already retiring or retired".into()));
        }
        state.lifecycle = ModelLifecycle::Draining;
        Ok(SelectiveRetirement(self.clone()))
    }
}

trait RouteControl: Send + Sync {
    fn as_any(&self) -> &dyn std::any::Any;
    fn registration(&self) -> RegisteredOwner;
    fn performance(&self) -> &RegistrationPerformance;
    fn defer(&self) -> std::result::Result<(), ServiceError>;
    fn activate(&self) -> std::result::Result<(), ServiceError>;
    fn release(&self, deferred: bool);
    fn close_deferred(&self);
    fn retire(&self) -> Result<()>;
    fn failed_retirement(&self);
}
impl<A: Executor> RouteControl for Route<A> {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn registration(&self) -> RegisteredOwner {
        self.registration
    }
    fn performance(&self) -> &RegistrationPerformance {
        &self.performance
    }
    fn defer(&self) -> std::result::Result<(), ServiceError> {
        let mut state = self.state();
        if state.deferred_closed || state.lifecycle != ModelLifecycle::Ready {
            return Err(missing_model());
        }
        state.deferred_readers += 1;
        Ok(())
    }
    fn activate(&self) -> std::result::Result<(), ServiceError> {
        let mut state = self.state();
        if state.deferred_closed {
            return Err(ServiceError::new(
                503,
                "runtime_closed",
                "pipeline admission is closed",
            ));
        }
        state.deferred_readers -= 1;
        Ok(())
    }
    fn release(&self, deferred: bool) {
        let mut state = self.state();
        state.readers -= 1;
        if deferred {
            state.deferred_readers -= 1;
        }
        if state.lifecycle == ModelLifecycle::Draining
            && (state.readers == 0
                || (state.deferred_closed && state.readers == state.deferred_readers))
        {
            self.drained.notify_all();
        }
    }
    fn close_deferred(&self) {
        self.state().deferred_closed = true;
        self.drained.notify_all();
    }
    fn retire(&self) -> Result<()> {
        if !self.independent_retirement {
            return Err(Error::Unsupported(
                "executor has no independent model retirement".into(),
            ));
        }
        let mut state = self
            .drained
            .wait_while(self.state(), |state| {
                state.readers
                    != if state.deferred_closed {
                        state.deferred_readers
                    } else {
                        0
                    }
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.lifecycle != ModelLifecycle::Draining {
            return Err(Error::State(
                "model retirement requires draining admission".into(),
            ));
        }
        let model = state
            .model
            .take()
            .ok_or_else(|| Error::State("model already retired".into()))?;
        state.lifecycle = ModelLifecycle::Retiring;
        drop(state);
        // Actual adapter cleanup and final source destruction are unlocked.
        let result = match &model {
            RouteModel::Text(model) => self.retire.expect("text retirement admitted")(model)
                .map_err(ServiceError::into_core),
            // Synchronous stateless encoder; the last admitted call has
            // completed. Original source/scratch owners drop normally.
            RouteModel::Encoder(_) | RouteModel::Speech(_) => Ok(()),
        };
        drop(model);
        self.state().lifecycle = if result.is_ok() {
            ModelLifecycle::Retired
        } else {
            ModelLifecycle::Failed
        };
        result
    }
    fn failed_retirement(&self) {
        let mut state = self.state();
        if matches!(
            state.lifecycle,
            ModelLifecycle::Draining | ModelLifecycle::Retiring
        ) {
            state.lifecycle = ModelLifecycle::Failed;
        }
    }
}

/// Original registry reader, moved from admitted request to active row.
/// The last field of each owner, after its session/physical/decoder readers.
pub struct ModelRead {
    owner: Arc<dyn RouteControl>,
    timing: RequestTiming,
    deferred: bool,
}
impl ModelRead {
    pub(crate) fn registration(&self) -> RegisteredOwner {
        self.owner.registration()
    }
    pub(crate) fn defer(&mut self) -> std::result::Result<(), ServiceError> {
        self.owner.defer()?;
        self.deferred = true;
        Ok(())
    }
    pub(crate) fn begin_request(&mut self) -> std::result::Result<(), ServiceError> {
        if self.deferred {
            self.owner.activate()?;
            self.deferred = false;
        }
        self.timing = RequestTiming::new(std::time::Instant::now());
        Ok(())
    }
    pub(super) fn observe_token(&mut self, committed: std::time::Instant) {
        self.owner
            .performance()
            .observe(&mut self.timing, committed);
    }
    pub(crate) fn complete(&mut self) {
        self.owner.performance().complete(&mut self.timing);
    }
}
impl Drop for ModelRead {
    fn drop(&mut self) {
        self.owner.release(self.deferred);
    }
}

pub(crate) struct SelectiveRetirement(Arc<dyn RouteControl>);
impl SelectiveRetirement {
    pub(crate) fn finish(self) -> Result<()> {
        self.0.retire()
    }
}
impl Drop for SelectiveRetirement {
    fn drop(&mut self) {
        // On unwind preserve a failed lifecycle observation, not Ready.
        self.0.failed_retirement();
    }
}

pub(crate) struct Registry<A: Executor> {
    routes: RwLock<BTreeMap<String, Arc<Route<A>>>>,
    has_finite_tasks: bool,
}
impl<A: Executor> Registry<A> {
    pub(super) fn new(
        models: BTreeMap<String, A::Model>,
        encoders: BTreeMap<String, Arc<dyn EmbeddingEncoder>>,
        speech: BTreeMap<String, Arc<dyn SpeechRecognizer>>,
    ) -> Result<Self> {
        let mut routes = BTreeMap::<String, Arc<Route<A>>>::new();
        for (alias, model) in models {
            let identity = model.erased();
            let route = match routes.values().find(|route| route.matches(&identity)) {
                Some(route) => route.clone(),
                None => Arc::new(Route::new(RouteModel::Text(model))?),
            };
            routes.insert(alias, route);
        }
        let has_finite_tasks = !encoders.is_empty() || !speech.is_empty();
        for (alias, model) in encoders {
            let route = match routes.values().find(|route| route.matches_encoder(&model)) {
                Some(route) => route.clone(),
                None => Arc::new(Route::new(RouteModel::Encoder(model))?),
            };
            routes.insert(alias, route);
        }
        for (alias, model) in speech {
            let route=match routes.values().find(|route|matches!(route.model(),Some(RouteModel::Speech(current)) if Arc::ptr_eq(&current,&model))){
                Some(route)=>route.clone(),
                None=>Arc::new(Route::new(RouteModel::Speech(model))?),
            };
            routes.insert(alias, route);
        }
        Ok(Self {
            routes: RwLock::new(routes),
            has_finite_tasks,
        })
    }

    fn routes(&self) -> RwLockReadGuard<'_, BTreeMap<String, Arc<Route<A>>>> {
        self.routes
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) fn has_finite_tasks(&self) -> bool {
        self.has_finite_tasks
    }

    fn retire_route(
        routes: &BTreeMap<String, Arc<Route<A>>>,
        route: &Arc<Route<A>>,
    ) -> Result<Option<SelectiveRetirement>> {
        if routes
            .values()
            .any(|other| !Arc::ptr_eq(route, other) && other.accepting())
        {
            route.close().map(Some)
        } else {
            // Last owner uses the established whole-queue drain and join.
            Ok(None)
        }
    }

    pub(super) fn model_for_job(
        &self,
        _alias: &str,
        reader: &ModelRead,
    ) -> std::result::Result<A::Model, ServiceError> {
        // The original reader owns the exact typed route, independently of
        // its public alias. Closed admission cannot revoke admitted work.
        let route = reader
            .owner
            .as_any()
            .downcast_ref::<Route<A>>()
            .ok_or_else(|| {
                ServiceError::new(
                    500,
                    "model_reader",
                    "queued request belongs to another executor",
                )
            })?;
        match route.state().model.clone() {
            Some(RouteModel::Text(model)) => Ok(model),
            _ => Err(ServiceError::new(
                500,
                "model_reader",
                "accepted text reader lost its owner",
            )),
        }
    }

    // Bounded cold adapter views, not a second registry. Retired/draining
    // aliases are no longer exposed. Shutdown closes deferred admission,
    // then joins actual work and invokes the original retirement hooks.
    fn snapshot(&self) -> BTreeMap<String, A::Model> {
        self.routes()
            .iter()
            .filter_map(|(alias, route)| match route.model() {
                Some(RouteModel::Text(model)) => Some((alias.clone(), model)),
                _ => None,
            })
            .collect()
    }
    pub(super) fn retire_all(&self) -> std::result::Result<(), ServiceError> {
        A::retire(&self.snapshot())
    }
}

pub(crate) struct HostAddition(BTreeMap<String, Arc<Route<super::host::HostLogits>>>);

impl Registry<super::host::HostLogits> {
    pub(super) fn validate_addition(
        &self,
        aliases: &[&str],
    ) -> std::result::Result<(), ServiceError> {
        super::validate_aliases(aliases.iter().copied())?;
        let routes = self.routes();
        let retained = routes
            .values()
            .filter(|route| route.state().lifecycle != ModelLifecycle::Retired)
            .count();
        if retained.saturating_add(aliases.len()) > 16 {
            return Err(ServiceError::new(
                409,
                "registration_capacity",
                "live catalog supports at most 16 aliases; retire existing owners before adding more",
            ));
        }
        if aliases.iter().any(|alias| {
            routes
                .get(*alias)
                .is_some_and(|route| route.state().lifecycle != ModelLifecycle::Retired)
        }) {
            return Err(ServiceError::new(
                409,
                "alias_conflict",
                "model alias is already registered or retiring",
            ));
        }
        Ok(())
    }

    pub(super) fn prepare_addition(
        models: BTreeMap<String, Arc<dyn crate::model_instance::LogitModel>>,
        charge: super::pending::ServingCharge,
    ) -> std::result::Result<HostAddition, ServiceError> {
        let charge = Arc::new(charge);
        let mut prepared = BTreeMap::<String, Arc<Route<super::host::HostLogits>>>::new();
        for (alias, model) in models {
            let identity = model.erased();
            let route = match prepared.values().find(|route| route.matches(&identity)) {
                Some(route) => route.clone(),
                None => {
                    let mut route =
                        Route::new(RouteModel::Text(model)).map_err(ServiceError::inference)?;
                    route._registration_charge = Some(charge.clone());
                    Arc::new(route)
                }
            };
            prepared.insert(alias, route);
        }
        Ok(HostAddition(prepared))
    }
    pub(super) fn publish_addition(&self, mut prepared: HostAddition) -> HostAddition {
        let mut routes = self
            .routes
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let retired = routes
            .extract_if(.., |_, route| {
                route.state().lifecycle == ModelLifecycle::Retired
            })
            .collect();
        routes.append(&mut prepared.0);
        HostAddition(retired)
    }
}

fn missing_model() -> ServiceError {
    ServiceError::new(404, "model_not_found", "model is not registered")
}
pub(crate) trait Models: Send + Sync {
    fn close_deferred(&self);
    fn model(&self, alias: &str) -> Option<Arc<dyn PreparedModel>>;
    fn realtime_text_registration(&self, alias: &str) -> std::result::Result<u64, ServiceError>;
    fn registration(&self, alias: &str) -> Option<RegisteredOwner>;
    fn acquire(
        &self,
        alias: &str,
    ) -> std::result::Result<(Arc<dyn PreparedModel>, ModelRead), ServiceError>;
    fn acquire_encoder(
        &self,
        alias: &str,
        public: bool,
    ) -> std::result::Result<(Arc<dyn EmbeddingEncoder>, ModelRead), ServiceError>;
    fn acquire_speech(
        &self,
        alias: &str,
        task: SpeechTask,
        public: bool,
    ) -> std::result::Result<(Arc<dyn SpeechRecognizer>, ModelRead), ServiceError>;
    fn begin_unload_registration(
        &self,
        alias: &str,
        id: u64,
    ) -> Result<Option<SelectiveRetirement>>;
    fn as_any(&self) -> &dyn std::any::Any;
    fn ready_counts(&self) -> (usize, usize);
    fn catalog_snapshot(&self, registrations: Option<&[u64]>) -> Result<Vec<ModelSnapshot>>;
    fn aliases(&self, public: bool) -> Vec<String>;
    fn serving_models(&self, config: WorkerConfig, only: Option<(&str, u64)>) -> Vec<ServingModel>;
    fn begin_unload(&self, model: &ModelInstance) -> Result<Option<SelectiveRetirement>>;
    fn admission(
        &self,
        snapshot: &SchedulerSnapshot,
    ) -> std::result::Result<serde_json::Value, ServiceError>;
    fn invalidate_prefix_scope(
        &self,
        sharing: PrefixSharingScope,
    ) -> std::result::Result<PrefixCacheEviction, ServiceError>;
    fn retirement_pending(&self) -> bool;
}
impl<A: Executor> Models for Registry<A> {
    fn close_deferred(&self) {
        for route in self.routes().values() {
            route.close_deferred();
        }
    }
    fn model(&self, alias: &str) -> Option<Arc<dyn PreparedModel>> {
        let routes = self.routes();
        match routes.get(alias)?.model()? {
            RouteModel::Text(model) => Some(model.erased()),
            RouteModel::Encoder(_) | RouteModel::Speech(_) => None,
        }
    }
    fn realtime_text_registration(&self, alias: &str) -> std::result::Result<u64, ServiceError> {
        let routes = self.routes();
        let route = routes.get(alias).ok_or_else(missing_model)?;
        if !route.public_realtime_text || !route.accepting() {
            return Err(missing_model());
        }
        Ok(route.registration.id)
    }
    fn registration(&self, alias: &str) -> Option<RegisteredOwner> {
        let routes = self.routes();
        let route = routes.get(alias)?;
        route.accepting().then_some(route.registration)
    }

    fn acquire(
        &self,
        alias: &str,
    ) -> std::result::Result<(Arc<dyn PreparedModel>, ModelRead), ServiceError> {
        let routes = self.routes();
        let (model, reader) = routes.get(alias).ok_or_else(missing_model)?.acquire()?;
        let reader = reader;
        let model = model;
        match model {
            RouteModel::Text(model) => Ok((model.erased(), reader)),
            RouteModel::Encoder(_) | RouteModel::Speech(_) => Err(ServiceError::new(
                400,
                "unsupported_task",
                "model is not a text generator",
            )),
        }
    }
    fn acquire_encoder(
        &self,
        alias: &str,
        public: bool,
    ) -> std::result::Result<(Arc<dyn EmbeddingEncoder>, ModelRead), ServiceError> {
        let routes = self.routes();
        let route = routes.get(alias).ok_or_else(missing_model)?;
        let (model, reader) = route.acquire()?;
        let reader = reader;
        let model = model;
        match model {
            RouteModel::Encoder(model) if !public || route.public_embeddings => Ok((model, reader)),
            RouteModel::Encoder(_) => Err(ServiceError::new(
                404,
                "not_found",
                "encoder is not qualified for public serving",
            )),
            RouteModel::Text(_) | RouteModel::Speech(_) => Err(ServiceError::new(
                400,
                "unsupported_task",
                "model is not an encoder",
            )),
        }
    }
    fn acquire_speech(
        &self,
        alias: &str,
        task: SpeechTask,
        public: bool,
    ) -> std::result::Result<(Arc<dyn SpeechRecognizer>, ModelRead), ServiceError> {
        let routes = self.routes();
        let route = routes.get(alias).ok_or_else(missing_model)?;
        let (model, reader) = route.acquire()?;
        let reader = reader;
        let model = model;
        match model {
            RouteModel::Speech(_) if task == SpeechTask::Translation && !route.translation => {
                Err(ServiceError::new(
                    400,
                    "unsupported_task",
                    "model does not support speech translation",
                ))
            }
            RouteModel::Speech(model)
                if !public
                    || match task {
                        SpeechTask::Transcription => route.public_transcription,
                        SpeechTask::Translation => route.public_translation,
                    } =>
            {
                Ok((model, reader))
            }
            RouteModel::Speech(_) => Err(ServiceError::new(
                404,
                "not_found",
                "speech recognizer is not qualified for public serving",
            )),
            _ => Err(ServiceError::new(
                400,
                "unsupported_task",
                "model is not a speech recognizer",
            )),
        }
    }
    fn begin_unload_registration(
        &self,
        alias: &str,
        id: u64,
    ) -> Result<Option<SelectiveRetirement>> {
        let routes = self.routes();
        let route = routes
            .get(alias)
            .filter(|route| route.registration.id == id && route.accepting())
            .ok_or_else(|| Error::State("selected model registration is no longer ready".into()))?;
        Self::retire_route(&routes, route)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn ready_counts(&self) -> (usize, usize) {
        let routes = self.routes();
        let mut aliases = 0;
        let mut owners = 0;
        for (index, route) in routes.values().enumerate() {
            if route.accepting() {
                aliases += 1;
                if !routes
                    .values()
                    .take(index)
                    .any(|prior| Arc::ptr_eq(prior, route))
                {
                    owners += 1;
                }
            }
        }
        (aliases, owners)
    }
    fn catalog_snapshot(&self, registrations: Option<&[u64]>) -> Result<Vec<ModelSnapshot>> {
        let routes = self.routes();
        let mut entries = Vec::new();
        for (index, route) in routes.values().enumerate() {
            if registrations.is_some_and(|ids| !ids.contains(&route.registration.id))
                || routes
                    .values()
                    .take(index)
                    .any(|prior| Arc::ptr_eq(prior, route))
            {
                continue;
            }
            let (lifecycle, admitted_requests, model) = {
                let state = route.state();
                (
                    state.lifecycle,
                    state.readers,
                    if state.lifecycle == ModelLifecycle::Ready {
                        state.model.clone()
                    } else {
                        None
                    },
                )
            };
            let capabilities = model
                .map(|model| {
                    Ok::<_, Error>(match model {
                        RouteModel::Text(model) => {
                            let prepared = model.model();
                            ModelCapabilities {
                                max_context: prepared.max_context(),
                                vocabulary_size: prepared.vocabulary_size(),
                                max_token_bytes: Some(prepared.max_token_bytes()),
                                prefill: Some(A::prefill(&model)),
                                embedding_dimensions: None,
                                transcription: false,
                                translation: false,
                                realtime_text: route.public_realtime_text,
                                chat_allowed: prepared.validate_chat().is_ok(),
                                details: A::describe_model(&model)?,
                            }
                        }
                        RouteModel::Encoder(model) => ModelCapabilities {
                            max_context: model.max_context(),
                            vocabulary_size: model.vocabulary_size(),
                            max_token_bytes: None,
                            prefill: None,
                            embedding_dimensions: Some(model.dimensions()),
                            transcription: false,
                            translation: false,
                            realtime_text: false,
                            chat_allowed: false,
                            details: model.describe()?,
                        },
                        RouteModel::Speech(model) => ModelCapabilities {
                            max_context: model.max_context(),
                            vocabulary_size: model.vocabulary_size(),
                            max_token_bytes: None,
                            prefill: None,
                            embedding_dimensions: None,
                            transcription: true,
                            translation: route.translation,
                            realtime_text: false,
                            chat_allowed: false,
                            details: model.describe()?,
                        },
                    })
                })
                .transpose()?;
            entries.push(ModelSnapshot {
                registration_id: route.registration.id,
                source: route.registration.source,
                aliases: routes
                    .iter()
                    .filter(|(_, other)| Arc::ptr_eq(other, route))
                    .map(|(alias, _)| alias.clone())
                    .collect(),
                lifecycle,
                admitted_requests,
                performance: route.performance.snapshot(std::time::Instant::now()),
                independent_retirement: route.independent_retirement,
                capabilities,
            });
        }
        Ok(entries)
    }
    fn aliases(&self, public: bool) -> Vec<String> {
        self.routes()
            .iter()
            .filter_map(|(alias, route)| route.visible_model(public).map(|_| alias.clone()))
            .collect()
    }
    fn serving_models(&self, config: WorkerConfig, only: Option<(&str, u64)>) -> Vec<ServingModel> {
        self.routes()
            .iter()
            .filter_map(|(alias, route)| {
                if only.is_some_and(|(id, reg)| alias != id || route.registration.id != reg) {
                    return None;
                }
                let model = route.visible_model(true)?;
                let text = if let RouteModel::Text(model) = &model {
                    let context = model.model().max_context().min(config.context);
                    Some(ServingTextLimits {
                        context,
                        output: context.min(config.output),
                    })
                } else {
                    None
                };
                let name =
                    if zerogravity_core::run_policy::SourceSelector::is_snapshot_digest(alias) {
                        let details = match model {
                            RouteModel::Text(model) => model.model().describe(),
                            RouteModel::Encoder(model) => model.describe(),
                            RouteModel::Speech(model) => model.describe(),
                        };
                        details
                            .ok()
                            .and_then(|d| d.artifact)
                            .and_then(|a| cache_display_name(alias, a))
                    } else {
                        None
                    };
                Some(ServingModel {
                    id: alias.clone(),
                    name,
                    text,
                })
            })
            .collect()
    }
    fn begin_unload(&self, model: &ModelInstance) -> Result<Option<SelectiveRetirement>> {
        let routes = self.routes();
        let route = routes
            .values()
            .find(|route| route.matches(model.prepared()))
            .ok_or_else(|| Error::State("model is not the original registered owner".into()))?;
        Self::retire_route(&routes, route)
    }
    fn admission(
        &self,
        snapshot: &SchedulerSnapshot,
    ) -> std::result::Result<serde_json::Value, ServiceError> {
        A::diagnostics(&self.snapshot(), snapshot)
    }
    fn invalidate_prefix_scope(
        &self,
        sharing: PrefixSharingScope,
    ) -> std::result::Result<PrefixCacheEviction, ServiceError> {
        let models = self
            .routes()
            .iter()
            .filter_map(|(alias, route)| match route.state().model.clone() {
                Some(RouteModel::Text(model)) => Some((alias.clone(), model)),
                _ => None,
            })
            .collect();
        A::invalidate_prefix_scope(&models, sharing)
    }
    fn retirement_pending(&self) -> bool {
        A::retirement_pending(&self.snapshot())
    }
}

pub(crate) fn instance(models: &dyn Models, alias: &str) -> Option<ModelInstance> {
    models.model(alias).map(ModelInstance::new)
}

#[cfg(test)]
mod directory_tests {
    use super::cache_display_name;
    use crate::diagnostics::{ArtifactDescription, SourceRevision};
    use zerogravity_artifacts::artifact::ArtifactFormat;

    #[test]
    fn cache_display_name_requires_a_full_digest_and_public_labels() {
        let name = |id: &str, repository: &str, family: &str| {
            cache_display_name(
                id,
                ArtifactDescription {
                    cache_snapshot: Some(id.into()),
                    format: ArtifactFormat::Gguf,
                    family: family.into(),
                    revision: Some(SourceRevision {
                        repository: repository.into(),
                        revision: "pin".into(),
                    }),
                },
            )
        };
        for invalid in ["abc", &"A".repeat(64), &"é".repeat(32)] {
            assert_eq!(name(invalid, "Publisher/Model", "family"), None);
            assert_eq!(name(invalid, "/tmp/path", "family"), None);
        }
        let digest = "a".repeat(64);
        for private in [
            "/private/model",
            "../model",
            "owner/../model",
            "https://host/model",
            "owner/model?token=x",
            "dir\\model",
            "owner/line\nbreak",
        ] {
            assert_eq!(
                name(&digest, private, "family"),
                Some("family (aaaaaaaaaaaa)".into())
            );
            assert_eq!(name(&digest, private, "/private/family"), None);
        }
    }
}
