//! Direct native client over one embedded Service and original receipts.
use crate::{
    control::{ControlError, RegisteredModel},
    models::{ModelLoadRequest, ModelSnapshot},
    run::{OutputPoll, OutputStream, ResponseEvent, TextControls},
    runtime::text::ServiceError,
    service::{Operation, Result, Shared},
};
use std::{
    future::{Future, poll_fn},
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

#[cfg(feature = "serve")]
mod listener;
#[cfg(feature = "serve")]
pub use listener::{ListenerHandle, ServeBuilder};

#[cfg(all(feature = "acquisition", target_os = "linux"))]
mod pull;
#[cfg(all(feature = "acquisition", target_os = "linux"))]
pub use pull::{PullBuilder, PullInput};
mod native_load;
use native_load::native_aliases;

#[derive(Clone)]
pub struct Client {
    pub(crate) shared: Arc<Shared>,
}
impl Client {
    pub(crate) fn new(shared: Arc<Shared>) -> Self {
        Self { shared }
    }
    /// Cold builder. Existing local/cache bytes only; acquisition is explicit.
    pub fn load(&self, input: impl Into<LoadInput>) -> LoadBuilder {
        LoadBuilder {
            client: self.clone(),
            input: Some(input.into()),
            pending: None,
        }
    }
    /// One atomic initial route-set load through the original catalog.
    pub fn load_routes(&self, request: ModelLoadRequest) -> Operation<Vec<ModelHandle>> {
        let client = self.clone();
        self.shared.submit(move |runtime, _| {
            runtime.control().load(request)?;
            handles(&client)
        })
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
                ControlError::Service(ServiceError::new(
                    404,
                    "model_not_found",
                    "model is not registered",
                ))
            })
    }
    #[cfg(all(feature = "acquisition", target_os = "linux"))]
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
        self.shared.submit(move |runtime, _| {
            if reference.service_id != service_id {
                return Err(ControlError::Service(ServiceError::new(
                    409,
                    "wrong_service",
                    "model belongs to another service",
                )));
            }
            runtime.control().unload(reference.borrowed())?;
            Ok(())
        })
    }
    #[cfg(feature = "serve")]
    pub fn serve(&self, model: &ModelHandle) -> ServeBuilder {
        ServeBuilder::new(self.clone(), model)
    }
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelReference {
    pub alias: String,
    pub registration_id: u64,
    service_id: u64,
}
impl ModelReference {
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
                ControlError::Service(ServiceError::new(
                    409,
                    "stale_registration",
                    "selected model registration is no longer ready",
                ))
            })
    }
    pub fn run(&self, input: impl Into<String>) -> RunBuilder {
        RunBuilder {
            model: Some(self.clone()),
            input: input.into(),
            max_tokens: 256,
            chat: true,
            observe_tokens: false,
            max_result_bytes: 16 * 1024 * 1024,
            stream: None,
        }
    }
}
pub enum LoadInput {
    #[cfg(all(feature = "acquisition", target_os = "linux"))]
    Acquired(Box<crate::loading::pull::AcquiredSource>),
    Native(Box<ModelLoadRequest>),
    Source(String),
    Path(std::path::PathBuf),
    Prepared {
        request: Box<crate::run_policy::Request>,
        settings: crate::pipelines::ServeDoc,
        pending_override: Option<Option<usize>>,
    },
}
#[cfg(all(feature = "acquisition", target_os = "linux"))]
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
        self.client.shared.submit(move |runtime, cancel| {
            #[cfg(all(feature = "acquisition", target_os = "linux"))]
            let input = match input {
                LoadInput::Acquired(acquired) => {
                    let default_root = crate::cache::paths::resolve_root(None, std::env::var_os("XDG_CACHE_HOME").as_deref(), std::env::var_os("HOME").as_deref())?;
                    if acquired.cache_options().root.as_ref().is_some_and(|root| root != &default_root) {
                        return Err(ControlError::Service(ServiceError::new(400, "unsupported_cache_context", "selector loading currently uses the configured default cache; use an explicit native load request for a custom cache")));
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
                #[cfg(all(feature = "acquisition", target_os = "linux"))]
                LoadInput::Acquired(_) => unreachable!("acquired input resolved"),
                LoadInput::Native(request) => {
                    let aliases = native_aliases(&request);
                    if aliases.len() != 1 { return Err(ControlError::Service(ServiceError::new(400, "route_set_required", "load accepts one alias; use load_routes for an atomic route set"))); }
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
                    if request.graph.models.len() != 1 { return Err(ControlError::Service(ServiceError::new(400, "route_set_required", "load accepts one model declaration"))); }
                    let alias = request.graph.models[0].id.clone();
                    let plan = crate::loading::prepare(*request, settings, pending_override, Arc::clone(cancel), &|_| {})?
                        .ok_or_else(|| ServiceError::new(499, "cancelled", "model preparation was cancelled"))?;
                    plan.load(runtime.control())?;
                    Some(alias)
                }
            };
            let models = handles(&client)?;
            if let Some(alias) = preferred_alias {
                models.into_iter().find(|model| model.reference.alias == alias)
                    .ok_or_else(|| ControlError::Core(crate::Error::State("loaded alias absent from original catalog".into())))
            } else {
                models.into_iter().next()
                    .ok_or_else(|| ControlError::Core(crate::Error::State("load published no model registration".into())))
            }
        })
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsageScope {
    Model,
    FinalStage,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub scope: UsageScope,
}
/// Caller-owned terminal data, bounded by the request's result byte budget.
/// Retaining a result does not retain the execution receipt or model admission.
#[derive(Clone, Debug)]
pub struct RunResult {
    output: Arc<String>,
    pub request_id: Option<u64>,
    pub model: ModelReference,
    pub finish_reason: &'static str,
    usage: Usage,
}
impl RunResult {
    pub fn text(&self) -> &str {
        &self.output
    }
    pub fn usage(&self) -> &Usage {
        &self.usage
    }
}
pub enum RunEvent {
    Output(ResponseEvent),
    Done(RunResult),
}
impl RunEvent {
    pub fn text_delta(&self) -> Option<&str> {
        match self {
            Self::Output(ResponseEvent::Text(text) | ResponseEvent::TokenText { text, .. }) => {
                Some(text)
            }
            _ => None,
        }
    }
}
#[must_use = "run builders are cold until awaited or streamed"]
pub struct RunBuilder {
    model: Option<ModelHandle>,
    input: String,
    max_tokens: usize,
    chat: bool,
    observe_tokens: bool,
    max_result_bytes: usize,
    stream: Option<RunStream>,
}
impl RunBuilder {
    pub fn max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }
    pub fn chat(mut self, chat: bool) -> Self {
        self.chat = chat;
        self
    }
    pub fn observe_tokens(mut self, observe: bool) -> Self {
        self.observe_tokens = observe;
        self
    }
    /// Complete native result budget; exceeding it returns an error without truncation.
    pub fn max_result_bytes(mut self, bytes: usize) -> Self {
        self.max_result_bytes = bytes;
        self
    }
    fn submit(&mut self, streaming: bool) -> std::result::Result<RunStream, ServiceError> {
        let model = self.model.take().expect("run builder consumed once");
        model
            .client
            .shared
            .require_open()
            .map_err(|error| match error {
                ControlError::Service(error) => error,
                ControlError::Core(error) => ServiceError::from_core(500, "service_error", error),
            })?;
        if self.max_result_bytes == 0 {
            return Err(ServiceError::new(
                400,
                "invalid_request",
                "result budget must be positive",
            ));
        }
        let max_output = self.max_tokens.try_into().map_err(|_| {
            ServiceError::new(400, "invalid_request", "max_tokens must be positive")
        })?;
        let original = model.client.shared.runtime.control().invoke(
            model.reference.borrowed(),
            &self.input,
            TextControls {
                max_output,
                chat: self.chat,
                stream: streaming,
                observe_tokens: self.observe_tokens,
            },
        )?;
        let request_id = original.request_id();
        Ok(RunStream {
            original,
            model: model.reference,
            request_id,
            max_result_bytes: self.max_result_bytes,
            terminal: None,
        })
    }
    pub async fn stream(mut self) -> std::result::Result<RunStream, ServiceError> {
        self.submit(true)
    }
    pub fn wait(mut self) -> std::result::Result<RunResult, ServiceError> {
        self.submit(false)?.wait()
    }
}
impl Future for RunBuilder {
    type Output = std::result::Result<RunResult, ServiceError>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.stream.is_none() {
            match self.submit(false) {
                Ok(stream) => self.stream = Some(stream),
                Err(error) => return Poll::Ready(Err(error)),
            }
        }
        self.stream.as_mut().expect("run stream").poll_result(cx)
    }
}
pub struct RunStream {
    original: Box<dyn OutputStream>,
    model: ModelReference,
    request_id: Option<u64>,
    max_result_bytes: usize,
    terminal: Option<std::result::Result<RunResult, ServiceError>>,
}
impl RunStream {
    pub fn cancel(&mut self) -> crate::Result<()> {
        self.original.cancel()
    }
    fn accept(&mut self, event: ResponseEvent) -> std::result::Result<RunEvent, ServiceError> {
        match event {
            ResponseEvent::Done {
                output,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                finish_reason,
            } => {
                if output.len() > self.max_result_bytes {
                    let error = ServiceError::new(
                        413,
                        "result_limit",
                        "complete native output exceeds the selected result budget",
                    );
                    self.terminal = Some(Err(error.clone()));
                    return Err(error);
                }
                let result = RunResult {
                    output: Arc::new(output),
                    request_id: self.request_id,
                    model: self.model.clone(),
                    finish_reason,
                    usage: Usage {
                        prompt_tokens,
                        cached_prompt_tokens,
                        completion_tokens,
                        scope: UsageScope::Model,
                    },
                };
                self.terminal = Some(Ok(result.clone()));
                Ok(RunEvent::Done(result))
            }
            ResponseEvent::Error(error) => {
                self.terminal = Some(Err(error.clone()));
                Err(error)
            }
            event => Ok(RunEvent::Output(event)),
        }
    }
    fn missing_terminal(&mut self) -> ServiceError {
        let error = ServiceError::new(
            500,
            "worker_disconnected",
            "output receipt ended without a terminal result",
        );
        self.terminal = Some(Err(error.clone()));
        error
    }
    fn poll_event(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<std::result::Result<RunEvent, ServiceError>>> {
        if self.terminal.is_some() {
            return Poll::Ready(None);
        }
        match self.original.poll_next_async(cx) {
            Poll::Pending | Poll::Ready(Ok(OutputPoll::Pending)) => Poll::Pending,
            Poll::Ready(Ok(OutputPoll::Event(event))) => Poll::Ready(Some(self.accept(event))),
            Poll::Ready(Ok(OutputPoll::Finished)) => {
                Poll::Ready(Some(Err(self.missing_terminal())))
            }
            Poll::Ready(Err(error)) => {
                self.terminal = Some(Err(error.clone()));
                Poll::Ready(Some(Err(error)))
            }
        }
    }
    fn poll_result(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<std::result::Result<RunResult, ServiceError>> {
        for _ in 0..64 {
            if let Some(result) = &self.terminal {
                return Poll::Ready(result.clone());
            }
            match self.poll_event(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(_) => {}
            }
        }
        cx.waker().wake_by_ref();
        Poll::Pending
    }
    pub async fn try_next(&mut self) -> std::result::Result<Option<RunEvent>, ServiceError> {
        poll_fn(|cx| self.poll_event(cx)).await.transpose()
    }
    pub async fn result(&mut self) -> std::result::Result<RunResult, ServiceError> {
        poll_fn(|cx| self.poll_result(cx)).await
    }
    pub fn wait(mut self) -> std::result::Result<RunResult, ServiceError> {
        loop {
            if let Some(result) = &self.terminal {
                return result.clone();
            }
            match self
                .original
                .poll_next(std::time::Duration::from_secs(30))?
            {
                OutputPoll::Pending => {}
                OutputPoll::Event(event) => {
                    self.accept(event)?;
                }
                OutputPoll::Finished => return Err(self.missing_terminal()),
            }
        }
    }
}
impl futures_core::Stream for RunStream {
    type Item = std::result::Result<RunEvent, ServiceError>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.poll_event(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Terminal(Option<ResponseEvent>);
    impl OutputStream for Terminal {
        fn next(&mut self) -> crate::Result<Option<ResponseEvent>> {
            Ok(self.0.take())
        }
        fn cancel(&mut self) -> crate::Result<()> {
            Ok(())
        }
        fn poll_next(
            &mut self,
            _: std::time::Duration,
        ) -> std::result::Result<OutputPoll, ServiceError> {
            Ok(self
                .0
                .take()
                .map(OutputPoll::Event)
                .unwrap_or(OutputPoll::Finished))
        }
        fn poll_next_async(
            &mut self,
            _: &mut Context<'_>,
        ) -> Poll<std::result::Result<OutputPoll, ServiceError>> {
            Poll::Ready(self.poll_next(std::time::Duration::ZERO))
        }
    }
    fn receipt(output: String, budget: usize) -> RunStream {
        RunStream {
            original: Box::new(Terminal(Some(ResponseEvent::Done {
                output,
                prompt_tokens: 3,
                cached_prompt_tokens: 1,
                completion_tokens: 7,
                finish_reason: "length",
            }))),
            model: ModelReference {
                alias: "test".into(),
                registration_id: 5,
                service_id: 1,
            },
            request_id: Some(41),
            max_result_bytes: budget,
            terminal: None,
        }
    }
    #[test]
    fn native_results_preserve_long_utf8_usage_and_length_finish() {
        let text = "λ🦀".repeat(32768);
        assert!(text.len() > 64 * 1024);
        let result = receipt(text.clone(), text.len()).wait().unwrap();
        assert_eq!(result.text(), text);
        assert_eq!(result.request_id, Some(41));
        assert_eq!(result.finish_reason, "length");
        assert_eq!(
            *result.usage(),
            Usage {
                prompt_tokens: 3,
                cached_prompt_tokens: 1,
                completion_tokens: 7,
                scope: UsageScope::Model
            }
        );
        let error = receipt(text, 64 * 1024).wait().unwrap_err();
        assert_eq!(error.code, "result_limit");
    }
    #[test]
    fn incomplete_receipt_cannot_become_a_successful_result() {
        let mut stream = receipt(String::new(), 10);
        stream.original = Box::new(Terminal(None));
        assert_eq!(stream.wait().unwrap_err().code, "worker_disconnected");
    }
}
