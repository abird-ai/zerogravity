//! Caller-owned foreground requests over the shared bounded SSE session.
use super::{
    CancelToken, Connection, Context, EVENT_IDLE_TIMEOUT, Error, MAX_BODY_BYTES,
    MAX_RUN_FRAME_BYTES, Request, RunCapability, events::Session, wire,
};
use crate::client::adapter::{ControlRunEvent, RunOutput, RunRef, RunRequest, RunTarget};
use http::Method;
use serde_json::Value;
use sse_stream::Sse;
use std::{
    future::{Future, poll_fn},
    pin::{Pin, pin},
    task::{Context as TaskContext, Poll},
    time::Duration,
};

mod collected;
pub use collected::CollectedRun;

/// Drop/close disconnects this request and cancels its original foreground receipt.
/// This stream has no reconnect, operation record, background collector or replay.
pub struct RunStream {
    run: RunSession,
}

struct RunSession {
    reference: RunRef,
    session: Option<Session>,
    max_result_bytes: usize,
    max_tokens: usize,
    text_bytes: usize,
    idle: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl Connection {
    pub async fn run(&self, request: RunRequest) -> Result<RunStream, Error> {
        let (run, _) = self.open_run(request, false).await?;
        Ok(RunStream { run })
    }

    // Both routes have identical request encoding, pinned context, opening deadline,
    // reference checks and transport limits. Only their acceptance/event vocabulary
    // differs; collected support is never inferred from ordinary streaming support.
    async fn open_run(
        &self,
        request: RunRequest,
        collected: bool,
    ) -> Result<(RunSession, Option<CancelToken>), Error> {
        let limits = self
            .info()
            .runs
            .as_ref()
            .ok_or(Error::Protocol("native_runs_unavailable"))?;
        if collected && !limits.collected {
            return Err(Error::Protocol("native_collected_runs_unavailable"));
        }
        if limits.max_frame_bytes as usize != MAX_RUN_FRAME_BYTES
            || limits.max_result_bytes as usize != crate::client::adapter::MAX_RUN_RESULT_BYTES
            || limits.heartbeat_millis != super::RunLimits::default().heartbeat_millis
            || limits.idle_timeout_millis != super::RunLimits::default().idle_timeout_millis
        {
            return Err(Error::Protocol("unsupported_native_run_limits"));
        }
        let grants = self.pinned_grants()?;
        let max_result_bytes = request.max_result_bytes;
        let max_tokens = request.max_tokens;
        let target = request.target.clone();
        let mut command = wire::command(&crate::client::adapter::Command::Run { request })?;
        let request = command
            .as_object_mut()
            .and_then(|value| value.remove("request"))
            .ok_or(Error::Protocol("invalid_run_request"))?;
        let bytes = wire::json(
            &Request {
                context: Context {
                    service_id: self.info().service_id.clone(),
                    grants: Some(grants),
                },
                request,
            },
            MAX_BODY_BYTES,
        )?;
        // Only opening (including acceptance) has a submission deadline. Long
        // inference keeps its request scope and requires continued frame progress.
        tokio::time::timeout(Duration::from_secs(30), async {
            let mut session = Session::open(
                self.endpoint(),
                Method::POST,
                if collected {
                    "/zg/v1/runs/start"
                } else {
                    "/zg/v1/runs"
                }
                .into(),
                bytes,
                MAX_RUN_FRAME_BYTES,
            )
            .await?;
            let event = session.read().await?;
            let (reference, cancel_token) =
                acceptance(&event, collected, &self.info().service_id, &target)?;
            Ok((
                RunSession {
                    reference,
                    session: Some(session),
                    max_result_bytes,
                    max_tokens,
                    text_bytes: 0,
                    idle: None,
                },
                cancel_token,
            ))
        })
        .await
        .map_err(|_| Error::Protocol("run_open_timeout"))?
    }
}

impl RunStream {
    pub fn reference(&self) -> &RunRef {
        &self.run.reference
    }
    pub async fn next(&mut self) -> Result<Option<ControlRunEvent>, Error> {
        self.run.next(true).await
    }
    pub fn close(self) {}
}

impl RunSession {
    async fn next(&mut self, allow_text: bool) -> Result<Option<ControlRunEvent>, Error> {
        // Preserve the stream's per-wait idle deadline. The continuously driven
        // collected reader instead keeps this timer across individual polls.
        self.idle = None;
        poll_fn(|cx| self.poll_next(cx, allow_text)).await
    }

    // No borrow of the session survives a poll. A collected handle can therefore
    // retain synchronous ownership of its IO while its one task drives this same
    // parser, validation and persistent per-frame deadline.
    fn poll_next(
        &mut self,
        cx: &mut TaskContext<'_>,
        allow_text: bool,
    ) -> Poll<Result<Option<ControlRunEvent>, Error>> {
        let result = loop {
            let Some(session) = self.session.as_mut() else {
                return Poll::Ready(Ok(None));
            };
            let polled = {
                let read = pin!(session.read());
                read.poll(cx)
            };
            let event = match polled {
                Poll::Ready(event) => {
                    self.idle = None;
                    event
                }
                Poll::Pending => {
                    let idle = self
                        .idle
                        .get_or_insert_with(|| Box::pin(tokio::time::sleep(EVENT_IDLE_TIMEOUT)));
                    if idle.as_mut().poll(cx).is_pending() {
                        return Poll::Pending;
                    }
                    Err(Error::Protocol("run_frame_timeout"))
                }
            };
            match event.and_then(|event| self.event(&event, allow_text)) {
                Ok(None) => continue,
                result => break result,
            }
        };
        if matches!(&result, Ok(Some(ControlRunEvent::Done(_))) | Err(_)) {
            self.session = None;
            self.idle = None;
        }
        Poll::Ready(result)
    }

    fn event(&mut self, event: &Sse, allow_text: bool) -> Result<Option<ControlRunEvent>, Error> {
        let value = payload(event)?;
        match event.event.as_deref() {
            Some("heartbeat") if value == serde_json::json!({}) => Ok(None),
            Some("text") if allow_text => {
                let text: String = serde_json::from_value(value)
                    .map_err(|_| Error::Protocol("invalid_run_text"))?;
                self.text_bytes = self.text_bytes.saturating_add(text.len());
                if self.text_bytes > self.max_result_bytes {
                    return Err(Error::Protocol("run_result_limit"));
                }
                Ok(Some(ControlRunEvent::Text(text)))
            }
            Some("done") => {
                let output: RunOutput = crate::wire::decode_response(value)
                    .map_err(|_| Error::Protocol("invalid_run_terminal"))?;
                if output.request_id != Some(self.reference.request_id)
                    || output.model != self.reference.model
                    || output.task != self.reference.task
                    || output.text.len() > self.max_result_bytes
                    || output.usage.completion_tokens > self.max_tokens
                    || output.usage.reasoning_tokens > output.usage.completion_tokens
                    || output.usage.cached_prompt_tokens > output.usage.prompt_tokens
                    || output.usage.scope
                        != if self.reference.task.is_some() {
                            crate::client::UsageScope::FinalStage
                        } else {
                            crate::client::UsageScope::Model
                        }
                {
                    return Err(Error::Protocol("inconsistent_run_terminal"));
                }
                Ok(Some(ControlRunEvent::Done(output)))
            }
            Some("error") => Err(remote(value)?),
            _ => Err(Error::Protocol("invalid_run_event")),
        }
    }
}

fn acceptance(
    event: &Sse,
    collected: bool,
    service_id: &str,
    target: &RunTarget,
) -> Result<(RunRef, Option<CancelToken>), Error> {
    let value = payload(event)?;
    if event.event.as_deref() == Some("error") {
        return Err(remote(value)?);
    }
    if event.event.as_deref() != Some(if collected { "started" } else { "accepted" }) {
        return Err(Error::Protocol("missing_run_acceptance"));
    }
    let (value, cancel_token) = if collected {
        // Deserialize the envelope directly as well as checking its JSON payload,
        // so duplicate capability fields cannot be silently overwritten by Value.
        let started: RunCapability<Value> =
            serde_json::from_str(event.data.as_deref().expect("checked payload"))
                .map_err(|_| Error::Protocol("invalid_run_acceptance"))?;
        (started.reference, Some(started.cancel_token))
    } else {
        (value, None)
    };
    let reference: RunRef = crate::wire::decode_response(value)
        .map_err(|_| Error::Protocol("invalid_run_acceptance"))?;
    if reference.service_id.to_string() != service_id
        || reference.model.service_id() != reference.service_id
        || reference
            .task
            .is_some_and(|task| task.service_id != reference.service_id)
        || match target {
            RunTarget::Model { reference: model } => {
                reference.model != *model || reference.task.is_some()
            }
            RunTarget::Task { reference: task } => reference.task != Some(*task),
        }
    {
        return Err(Error::Protocol("inconsistent_run_acceptance"));
    }
    Ok((reference, cancel_token))
}

fn payload(event: &Sse) -> Result<Value, Error> {
    if event.id.is_some() || event.retry.is_some() {
        return Err(Error::Protocol("unsupported_run_event_fields"));
    }
    serde_json::from_str(
        event
            .data
            .as_deref()
            .ok_or(Error::Protocol("missing_run_event_data"))?,
    )
    .map_err(|_| Error::Protocol("invalid_run_event_json"))
}
fn remote(value: Value) -> Result<Error, Error> {
    let error = wire::error(value)?;
    if !(400..600).contains(&error.status) {
        return Err(Error::Protocol("invalid_run_error_status"));
    }
    Ok(Error::Remote(error))
}

impl std::fmt::Debug for RunStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunStream")
            .field("reference", &self.run.reference)
            .field("closed", &self.run.session.is_none())
            .finish_non_exhaustive()
    }
}
