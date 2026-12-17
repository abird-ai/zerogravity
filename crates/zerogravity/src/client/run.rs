//! Foreground inference over the original bounded native receipt.
use super::{Client, ModelHandle, ModelReference, TaskHandle, TaskReference};
use crate::{
    control::ControlError,
    run::{OutputPoll, OutputStream, ResponseEvent, TextControls},
    runtime::text::ServiceError,
};
use std::{
    future::{Future, poll_fn},
    pin::Pin,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll, Waker},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum UsageScope {
    Model,
    FinalStage,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Usage {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Hidden reasoning is part of, not additional to, completion usage.
    #[serde(default, skip_serializing_if = "no_reasoning")]
    pub reasoning_tokens: usize,
    pub scope: UsageScope,
}
fn no_reasoning(count: &usize) -> bool {
    *count == 0
}
/// Caller-owned terminal data, bounded by the request's result byte budget.
/// Retaining a result does not retain the execution receipt or model admission.
#[derive(Clone, Debug)]
pub struct RunResult {
    output: Arc<String>,
    /// Original submission identity; the initial stage for serial tasks.
    pub request_id: Option<u64>,
    /// Final output owner for a serial task.
    pub model: ModelReference,
    pub task: Option<TaskReference>,
    pub finish_reason: &'static str,
    usage: Usage,
}
impl RunResult {
    pub(crate) fn accounted_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(self.output.capacity())
            .saturating_add(self.model.alias.capacity())
    }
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
enum RunTarget {
    Model(ModelHandle),
    Task(TaskHandle),
}
impl RunTarget {
    fn client(&self) -> &Client {
        match self {
            Self::Model(model) => &model.client,
            Self::Task(task) => &task.client,
        }
    }
}
#[must_use = "run builders are cold until awaited or streamed"]
pub struct RunBuilder {
    target: Option<RunTarget>,
    input: String,
    max_tokens: usize,
    chat: bool,
    observe_tokens: bool,
    max_result_bytes: usize,
    stream: Option<RunStream>,
}
impl RunBuilder {
    pub(super) fn new(model: ModelHandle, input: String) -> Self {
        Self {
            target: Some(RunTarget::Model(model)),
            input,
            max_tokens: 256,
            chat: true,
            observe_tokens: false,
            max_result_bytes: 16 * 1024 * 1024,
            stream: None,
        }
    }
    pub(super) fn task(task: TaskHandle, input: String) -> Self {
        Self {
            target: Some(RunTarget::Task(task)),
            input,
            max_tokens: 256,
            chat: false,
            observe_tokens: false,
            max_result_bytes: 16 * 1024 * 1024,
            stream: None,
        }
    }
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
        let target = self.target.take().expect("run builder consumed once");
        let client = target.client();
        client
            .shared
            .require_open()
            .map_err(ControlError::into_service)?;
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
        let controls = TextControls {
            max_output,
            chat: self.chat,
            stream: streaming,
            observe_tokens: self.observe_tokens,
        };
        let (original, model, task) = match &target {
            RunTarget::Model(model) => (
                client.shared.runtime.control().invoke(
                    model.reference.borrowed(),
                    &self.input,
                    controls,
                )?,
                model.reference.clone(),
                None,
            ),
            RunTarget::Task(task) => {
                let model = task
                    .data
                    .snapshot
                    .stages
                    .last()
                    .ok_or_else(|| {
                        ServiceError::new(409, "invalid_task", "prepared task has no final stage")
                    })?
                    .model
                    .clone();
                let original = task.submit(&self.input, controls)?;
                (original, model, Some(task.reference()))
            }
        };
        let request_id = original.request_id();
        Ok(RunStream {
            original: Some(original),
            model,
            task,
            request_id,
            max_result_bytes: self.max_result_bytes,
            terminal: None,
        })
    }
    /// Accept bounded Service-owned inference on the existing result collector.
    /// The returned operation survives observer/adapter disconnect; explicit
    /// cancellation or Service shutdown drains the original receipt. Results
    /// have the Service's ephemeral operation retention, not restart durability.
    pub fn start_background(mut self) -> crate::service::Result<crate::service::OperationId> {
        let shared = self
            .target
            .as_ref()
            .expect("run builder consumed once")
            .client()
            .shared
            .clone();
        shared.require_open()?;
        let reservation = shared.collector.reserve()?;
        let cancel = Arc::new(AtomicBool::new(false));
        let id = shared
            .operations
            .reserve(crate::service::OperationKind::Run, cancel.clone())?;
        match self.submit(false) {
            Ok(stream) => {
                shared.operations.started(id);
                if let Err(error) = reservation.start_recorded(
                    stream,
                    shared.operations.clone(),
                    id,
                    cancel,
                    Arc::downgrade(&shared),
                ) {
                    shared
                        .operations
                        .finish(id, Err(Arc::new(ControlError::Service(error))));
                    shared.runtime.control().emit(
                        crate::control::ControlEventKind::OperationFinished {
                            id,
                            kind: crate::service::OperationKind::Run,
                            success: false,
                        },
                    );
                }
            }
            Err(error) => {
                shared
                    .operations
                    .finish(id, Err(Arc::new(ControlError::Service(error))));
                shared.runtime.control().emit(
                    crate::control::ControlEventKind::OperationFinished {
                        id,
                        kind: crate::service::OperationKind::Run,
                        success: false,
                    },
                );
            }
        }
        Ok(id)
    }
    /// Starts a foreground collector on the Service's shared driver.
    /// Dropping the public handle requests cancellation; collection continues.
    pub async fn start(self) -> std::result::Result<RunHandle, ServiceError> {
        self.collect_with(|_| Ok(())).map(|(_, handle)| handle)
    }
    /// Capture acceptance from the original receipt before the collector can
    /// consume it. Reservation always precedes native submission.
    pub(crate) fn collect_with<T>(
        mut self,
        capture: impl FnOnce(&RunStream) -> std::result::Result<T, ServiceError>,
    ) -> std::result::Result<(T, RunHandle), ServiceError> {
        let collector = self
            .target
            .as_ref()
            .expect("run builder consumed once")
            .client()
            .shared
            .collector
            .clone();
        let reservation = collector.reserve()?;
        let stream = self.submit(false)?;
        let reference = capture(&stream)?;
        let handle = reservation.start(stream)?;
        Ok((reference, handle))
    }
    pub async fn stream(mut self) -> std::result::Result<RunStream, ServiceError> {
        self.submit(true)
    }
    /// Blocking submission of the same original streaming receipt.
    pub fn stream_blocking(mut self) -> std::result::Result<RunStream, ServiceError> {
        self.submit(true)
    }
    /// Submit without incremental text delivery, retaining the original receipt
    /// for bounded waits and cancellation before its terminal result.
    pub fn submit_blocking(mut self) -> std::result::Result<RunStream, ServiceError> {
        self.submit(false)
    }
    pub fn wait(self) -> std::result::Result<RunResult, ServiceError> {
        self.submit_blocking()?.wait()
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
    original: Option<Box<dyn OutputStream>>,
    model: ModelReference,
    task: Option<TaskReference>,
    request_id: Option<u64>,
    max_result_bytes: usize,
    terminal: Option<std::result::Result<RunResult, ServiceError>>,
}
impl RunStream {
    /// Initial original submission identity, retained across serial task stages.
    pub fn request_id(&self) -> Option<u64> {
        self.request_id
    }
    pub fn model(&self) -> &ModelReference {
        &self.model
    }
    pub fn task(&self) -> Option<TaskReference> {
        self.task
    }
    #[cfg(test)]
    pub(crate) fn test_receipt(original: Box<dyn OutputStream>) -> Self {
        Self {
            original: Some(original),
            model: ModelReference {
                alias: "test".into(),
                registration_id: 5,
                service_id: 1,
            },
            task: None,
            request_id: Some(41),
            max_result_bytes: 1024 * 1024,
            terminal: None,
        }
    }
    pub fn cancel(&mut self) -> crate::Result<()> {
        self.original
            .as_mut()
            .map_or(Ok(()), |original| original.cancel())
    }
    fn accept(&mut self, event: ResponseEvent) -> std::result::Result<RunEvent, ServiceError> {
        match event {
            ResponseEvent::Done {
                output,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                finish_reason,
            } => {
                if output.len() > self.max_result_bytes {
                    let error = ServiceError::new(
                        413,
                        "result_limit",
                        "complete native output exceeds the selected result budget",
                    );
                    self.terminal = Some(Err(error.clone()));
                    self.original.take();
                    return Err(error);
                }
                let result = RunResult {
                    output: Arc::new(output),
                    request_id: self.request_id,
                    model: self.model.clone(),
                    task: self.task,
                    finish_reason,
                    usage: Usage {
                        prompt_tokens,
                        cached_prompt_tokens,
                        completion_tokens,
                        reasoning_tokens,
                        scope: if self.task.is_some() {
                            UsageScope::FinalStage
                        } else {
                            UsageScope::Model
                        },
                    },
                };
                self.terminal = Some(Ok(result.clone()));
                self.original.take();
                Ok(RunEvent::Done(result))
            }
            ResponseEvent::Error(error) => {
                self.terminal = Some(Err(error.clone()));
                self.original.take();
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
        self.original.take();
        error
    }
    fn poll_event(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<std::result::Result<RunEvent, ServiceError>>> {
        if self.terminal.is_some() {
            return Poll::Ready(None);
        }
        match self
            .original
            .as_mut()
            .expect("active receipt")
            .poll_next_async(cx)
        {
            Poll::Pending | Poll::Ready(Ok(OutputPoll::Pending)) => Poll::Pending,
            Poll::Ready(Ok(OutputPoll::Event(event))) => Poll::Ready(Some(self.accept(event))),
            Poll::Ready(Ok(OutputPoll::Finished)) => {
                Poll::Ready(Some(Err(self.missing_terminal())))
            }
            Poll::Ready(Err(error)) => {
                self.terminal = Some(Err(error.clone()));
                self.original.take();
                Poll::Ready(Some(Err(error)))
            }
        }
    }
    pub(crate) fn poll_result(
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
    /// Blocking view of the original receipt. Pending means timeout; None is
    /// returned only after its terminal event has already been consumed.
    pub fn poll_next_timeout(
        &mut self,
        timeout: std::time::Duration,
    ) -> Poll<Option<std::result::Result<RunEvent, ServiceError>>> {
        if self.terminal.is_some() {
            return Poll::Ready(None);
        }
        match self
            .original
            .as_mut()
            .expect("active receipt")
            .poll_next(timeout)
        {
            Ok(OutputPoll::Pending) => Poll::Pending,
            Ok(OutputPoll::Event(event)) => Poll::Ready(Some(self.accept(event))),
            Ok(OutputPoll::Finished) => Poll::Ready(Some(Err(self.missing_terminal()))),
            Err(error) => {
                self.terminal = Some(Err(error.clone()));
                self.original.take();
                Poll::Ready(Some(Err(error)))
            }
        }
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
            match self.poll_next_timeout(std::time::Duration::from_secs(30)) {
                Poll::Pending => {}
                Poll::Ready(Some(event)) => {
                    event?;
                }
                Poll::Ready(None) => return Err(self.missing_terminal()),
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

impl Drop for RunStream {
    fn drop(&mut self) {
        // The collector is an observer/consumer, never a background ownership opt-in.
        if let Some(original) = &mut self.original {
            let _ = original.cancel();
        }
    }
}

type RunOutcome = std::result::Result<RunResult, ServiceError>;
struct CompletionState {
    result: Option<RunOutcome>,
    waker: Option<Waker>,
}
pub(crate) struct RunCompletion {
    state: Mutex<CompletionState>,
    ready: Condvar,
    cancel: Arc<AtomicBool>,
    wake: Waker,
    recorded: Option<(
        Arc<crate::service::operations::Registry>,
        crate::service::OperationId,
        std::sync::Weak<crate::service::Shared>,
    )>,
}
impl RunCompletion {
    pub(crate) fn recorded(
        wake: Waker,
        registry: Arc<crate::service::operations::Registry>,
        id: crate::service::OperationId,
        cancel: Arc<AtomicBool>,
        owner: std::sync::Weak<crate::service::Shared>,
    ) -> Arc<Self> {
        registry.set_cancel_waker(id, wake.clone());
        Arc::new(Self {
            state: Mutex::new(CompletionState {
                result: None,
                waker: None,
            }),
            ready: Condvar::new(),
            cancel,
            wake,
            recorded: Some((registry, id, owner)),
        })
    }
    pub(crate) fn waker(&self) -> Waker {
        self.wake.clone()
    }
    pub(crate) fn cancel_requested(&self) -> bool {
        self.cancel.load(Ordering::Acquire)
    }
    pub(crate) fn publish(&self, result: RunOutcome) {
        let success = result.is_ok();
        let wake = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.result.is_some() {
                return;
            }
            if let Some((registry, id, _)) = &self.recorded {
                let retained = match &result {
                    Ok(result) => Ok(crate::service::RetainedValue::Run(Arc::new(result.clone()))),
                    Err(error) => Err(Arc::new(ControlError::Service(error.clone()))),
                };
                registry.finish(*id, retained);
            }
            state.result = Some(result);
            state.waker.take()
        };
        self.ready.notify_all();
        if let Some((_, id, owner)) = &self.recorded
            && let Some(owner) = owner.upgrade()
        {
            owner
                .runtime
                .control()
                .emit(crate::control::ControlEventKind::OperationFinished {
                    id: *id,
                    kind: crate::service::OperationKind::Run,
                    success,
                });
        }
        if let Some(wake) = wake {
            wake.wake();
        }
    }
    fn request_cancel(&self) -> bool {
        {
            let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.result.is_some() {
                return false;
            }
            self.cancel.store(true, Ordering::Release);
        }
        self.wake.wake_by_ref();
        true
    }
}
/// Non-owning cancellation of an original collected run. It retains neither the
/// receipt nor its result, and never acquires background ownership.
pub(crate) struct RunCancellation {
    completion: std::sync::Weak<RunCompletion>,
}
impl RunCancellation {
    /// True only when delivered to a live, nonterminal original completion.
    pub(crate) fn request(&self) -> bool {
        self.completion
            .upgrade()
            .is_some_and(|completion| completion.request_cancel())
    }
}
/// Foreground request owner. Drop requests cancellation while the Service's
/// shared collector keeps draining the original terminal receipt. Completed
/// handles retain only caller-owned result data and small wait controls.
pub struct RunHandle {
    completion: Arc<RunCompletion>,
}
impl RunHandle {
    pub(crate) fn new(wake: Waker) -> (Self, Arc<RunCompletion>) {
        let completion = Arc::new(RunCompletion {
            state: Mutex::new(CompletionState {
                result: None,
                waker: None,
            }),
            ready: Condvar::new(),
            cancel: Arc::new(AtomicBool::new(false)),
            wake,
            recorded: None,
        });
        (
            Self {
                completion: Arc::clone(&completion),
            },
            completion,
        )
    }
    pub(crate) fn cancel_control(&self) -> crate::client::RunCancellation {
        RunCancellation {
            completion: Arc::downgrade(&self.completion),
        }
    }
    /// Requests cancellation; the terminal outcome remains the worker's result.
    pub fn cancel(&self) -> crate::Result<()> {
        self.completion.request_cancel();
        Ok(())
    }
    fn poll_result(&mut self, cx: &mut Context<'_>) -> Poll<RunOutcome> {
        let mut state = self
            .completion
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(result) = &state.result {
            return Poll::Ready(result.clone());
        }
        if state
            .waker
            .as_ref()
            .is_none_or(|wake| !wake.will_wake(cx.waker()))
        {
            state.waker = Some(cx.waker().clone());
        }
        Poll::Pending
    }
    pub async fn result(&mut self) -> RunOutcome {
        poll_fn(|cx| self.poll_result(cx)).await
    }
    pub fn wait(self) -> RunOutcome {
        let mut state = self
            .completion
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(result) = &state.result {
                return result.clone();
            }
            state = self
                .completion
                .ready
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}
impl Drop for RunHandle {
    fn drop(&mut self) {
        self.completion.request_cancel();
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
            original: Some(Box::new(Terminal(Some(ResponseEvent::Done {
                output,
                prompt_tokens: 3,
                cached_prompt_tokens: 1,
                completion_tokens: 7,
                reasoning_tokens: 2,
                finish_reason: "length",
            })))),
            model: ModelReference {
                alias: "test".into(),
                registration_id: 5,
                service_id: 1,
            },
            task: None,
            request_id: Some(41),
            max_result_bytes: budget,
            terminal: None,
        }
    }
    #[test]
    fn native_results_preserve_long_utf8_usage_and_length_finish() {
        let text = "λ🦀".repeat(32768);
        assert!(text.len() > 64 * 1024);
        let mut stream = receipt(text.clone(), text.len());
        let Poll::Ready(Some(Ok(RunEvent::Done(result)))) =
            stream.poll_next_timeout(std::time::Duration::ZERO)
        else {
            panic!("original terminal result expected");
        };
        assert!(matches!(
            stream.poll_next_timeout(std::time::Duration::ZERO),
            Poll::Ready(None)
        ));
        assert_eq!(stream.wait().unwrap().text(), text);
        assert_eq!(result.text(), text);
        assert_eq!(result.request_id, Some(41));
        assert_eq!(result.finish_reason, "length");
        assert_eq!(
            *result.usage(),
            Usage {
                prompt_tokens: 3,
                cached_prompt_tokens: 1,
                completion_tokens: 7,
                reasoning_tokens: 2,
                scope: UsageScope::Model
            }
        );
        let error = receipt(text, 64 * 1024).wait().unwrap_err();
        assert_eq!(error.code, "result_limit");
    }
    #[test]
    fn incomplete_receipt_cannot_become_a_successful_result() {
        let mut stream = receipt(String::new(), 10);
        stream.original = Some(Box::new(Terminal(None)));
        assert!(matches!(
            stream.poll_next_timeout(std::time::Duration::ZERO),
            Poll::Ready(Some(Err(error))) if error.code == "worker_disconnected"
        ));
        assert_eq!(stream.wait().unwrap_err().code, "worker_disconnected");
    }
}

#[cfg(test)]
mod collector_tests {
    use super::*;
    use crate::service::collector::Collector;
    use std::{collections::VecDeque, sync::mpsc, time::Duration};
    #[derive(Default)]
    struct Queue {
        events: VecDeque<ResponseEvent>,
        waker: Option<Waker>,
        cancelled: bool,
    }
    type NativeQueue = Arc<(Mutex<Queue>, Condvar)>;
    struct Native {
        queue: NativeQueue,
        retired: mpsc::Sender<()>,
    }
    impl Drop for Native {
        fn drop(&mut self) {
            let _ = self.retired.send(());
        }
    }
    impl OutputStream for Native {
        fn next(&mut self) -> crate::Result<Option<ResponseEvent>> {
            unreachable!("collector uses original async readiness")
        }
        fn cancel(&mut self) -> crate::Result<()> {
            let (state, ready) = &*self.queue;
            state.lock().unwrap().cancelled = true;
            ready.notify_all();
            Ok(())
        }
        fn poll_next_async(
            &mut self,
            cx: &mut Context<'_>,
        ) -> Poll<std::result::Result<OutputPoll, ServiceError>> {
            let (state, ready) = &*self.queue;
            let mut state = state.lock().unwrap();
            if let Some(event) = state.events.pop_front() {
                ready.notify_all();
                return Poll::Ready(Ok(OutputPoll::Event(event)));
            }
            state.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
    fn stream() -> (RunStream, NativeQueue, mpsc::Receiver<()>) {
        let queue = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let (retired, released) = mpsc::channel();
        (
            RunStream {
                original: Some(Box::new(Native {
                    queue: Arc::clone(&queue),
                    retired,
                })),
                model: ModelReference {
                    alias: "test".into(),
                    registration_id: 5,
                    service_id: 1,
                },
                task: None,
                request_id: Some(41),
                max_result_bytes: 1024 * 1024,
                terminal: None,
            },
            queue,
            released,
        )
    }
    fn send(queue: &NativeQueue, event: ResponseEvent) {
        let (state, ready) = &**queue;
        let mut state = state.lock().unwrap();
        while !state.events.is_empty() {
            state = ready.wait(state).unwrap();
        }
        state.events.push_back(event);
        let wake = state.waker.take();
        drop(state);
        if let Some(wake) = wake {
            wake.wake();
        }
    }
    fn cancelled(queue: &NativeQueue) {
        let (state, ready) = &**queue;
        let state = state.lock().unwrap();
        let (state, timeout) = ready
            .wait_timeout_while(state, Duration::from_secs(5), |state| !state.cancelled)
            .unwrap();
        assert!(!timeout.timed_out() && state.cancelled);
    }
    #[test]
    fn cancellation_control_is_weak_send_sync_and_terminal_aware() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<crate::client::RunCancellation>();
        let (handle, completion) = RunHandle::new(Waker::noop().clone());
        let cancellation = handle.cancel_control();
        assert_eq!(Arc::strong_count(&completion), 2);
        assert!(cancellation.request());
        assert!(completion.cancel_requested());
        assert!(cancellation.request());
        completion.publish(Err(ServiceError::new(
            499,
            "cancelled",
            "original terminal",
        )));
        assert!(!cancellation.request());
        drop(completion);
        let error = handle.wait().unwrap_err();
        assert_eq!(error.code, "cancelled");
        assert_eq!(error.message, "original terminal");
        assert!(cancellation.completion.upgrade().is_none());
        assert!(!cancellation.request());
    }
    #[test]
    fn weak_control_requests_original_cancel_without_observing_result() {
        let mut collector = Collector::start(1).unwrap();
        let (stream, queue, released) = stream();
        let handle = collector.handle().start(stream).unwrap();
        let cancellation = handle.cancel_control();
        assert!(cancellation.request());
        cancelled(&queue);
        assert!(released.try_recv().is_err());
        assert!(cancellation.request());
        send(
            &queue,
            ResponseEvent::Error(ServiceError::new(499, "cancelled", "original terminal")),
        );
        released.recv_timeout(Duration::from_secs(5)).unwrap();
        let error = handle.wait().unwrap_err();
        assert_eq!(error.code, "cancelled");
        assert_eq!(error.message, "original terminal");
        assert!(!cancellation.request());
        collector.request_stop();
        collector.join().unwrap();
    }
    #[test]
    fn collector_drains_bounded_original_without_result_poll_and_releases_terminal_owner() {
        let mut collector = Collector::start(1).unwrap();
        let (stream, queue, released) = stream();
        let handle = collector.handle().start(stream).unwrap();
        let expected = "λ🦀".repeat(32768);
        let output = expected.clone();
        let producer = std::thread::spawn(move || {
            // More than the driver's 64-event budget, through one original slot.
            for _ in 0..129 {
                send(&queue, ResponseEvent::Text("delta".into()));
            }
            send(
                &queue,
                ResponseEvent::Done {
                    output,
                    prompt_tokens: 3,
                    cached_prompt_tokens: 1,
                    completion_tokens: 129,
                    reasoning_tokens: 0,
                    finish_reason: "length",
                },
            );
        });
        released.recv_timeout(Duration::from_secs(5)).unwrap();
        producer.join().unwrap();
        let result = handle.wait().unwrap();
        assert_eq!(result.text(), expected);
        assert_eq!(result.finish_reason, "length");
        assert_eq!(result.request_id, Some(41));
        assert_eq!(result.usage().completion_tokens, 129);
        collector.request_stop();
        collector.join().unwrap();
    }
    #[test]
    fn foreground_drop_and_service_stop_request_cancel_but_wait_for_native_terminal() {
        let mut collector = Collector::start(2).unwrap();
        let (first, first_queue, first_retired) = stream();
        let first = collector.handle().start(first).unwrap();
        let (second, second_queue, second_retired) = stream();
        let mut second = collector.handle().start(second).unwrap();
        assert!(
            matches!(collector.handle().reserve(), Err(error) if error.code == "collector_full")
        );
        drop(first);
        cancelled(&first_queue);
        assert!(first_retired.try_recv().is_err());
        collector.request_stop();
        cancelled(&second_queue);
        let mut cx = Context::from_waker(Waker::noop());
        assert!(second.poll_result(&mut cx).is_pending());
        assert!(second_retired.try_recv().is_err());
        for queue in [&first_queue, &second_queue] {
            send(
                queue,
                ResponseEvent::Error(ServiceError::new(
                    499,
                    "cancelled",
                    "native worker terminal",
                )),
            );
        }
        collector.join().unwrap();
        assert_eq!(second.wait().unwrap_err().code, "cancelled");
        first_retired.recv_timeout(Duration::from_secs(5)).unwrap();
        second_retired.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(
            matches!(collector.handle().reserve(), Err(error) if error.code == "service_closed")
        );
    }
    struct Lost;
    impl OutputStream for Lost {
        fn next(&mut self) -> crate::Result<Option<ResponseEvent>> {
            unreachable!()
        }
        fn cancel(&mut self) -> crate::Result<()> {
            Ok(())
        }
        fn poll_next_async(
            &mut self,
            _: &mut Context<'_>,
        ) -> Poll<std::result::Result<OutputPoll, ServiceError>> {
            panic!("injected collector receipt loss");
        }
    }
    #[test]
    fn receipt_panic_reports_loss_and_releases_collector_capacity() {
        let mut collector = Collector::start(1).unwrap();
        let (mut stream, _, _) = stream();
        stream.original = Some(Box::new(Lost));
        let error = collector
            .handle()
            .start(stream)
            .unwrap()
            .wait()
            .unwrap_err();
        assert_eq!(error.code, "collector_panicked");
        drop(collector.handle().reserve().unwrap());
        collector.request_stop();
        collector.join().unwrap();
    }

    #[test]
    fn abandoned_reservation_releases_capacity_without_submitting_inference() {
        let mut collector = Collector::start(1).unwrap();
        let handle = collector.handle();
        let reservation = handle.reserve().unwrap();
        assert!(matches!(handle.reserve(), Err(error) if error.code == "collector_full"));
        drop(reservation);
        drop(handle.reserve().unwrap());
        collector.request_stop();
        collector.join().unwrap();
    }
}
