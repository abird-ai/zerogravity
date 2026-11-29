//! One caller-owned foreground request over the shared bounded SSE session.
use super::{
    Connection, Context, EVENT_IDLE_TIMEOUT, Error, MAX_BODY_BYTES, MAX_RUN_FRAME_BYTES, Request,
    events::Session, wire,
};
use crate::client::adapter::{ControlRunEvent, RunOutput, RunRef, RunRequest, RunTarget};
use http::Method;
use serde_json::Value;
use sse_stream::Sse;
use std::time::Duration;

/// Drop/close disconnects this request and cancels its original foreground receipt.
/// This stream has no reconnect, operation record, background collector or replay.
pub struct RunStream {
    reference: RunRef,
    session: Option<Session>,
    max_result_bytes: usize,
    max_tokens: usize,
    text_bytes: usize,
}
impl Connection {
    pub async fn run(&self, request: RunRequest) -> Result<RunStream, Error> {
        let limits = self
            .info()
            .runs
            .as_ref()
            .ok_or(Error::Protocol("native_runs_unavailable"))?;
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
                "/zg/v1/runs".into(),
                bytes,
                MAX_RUN_FRAME_BYTES,
            )
            .await?;
            let event = session.read().await?;
            let value = payload(&event)?;
            if event.event.as_deref() == Some("error") {
                return Err(remote(value)?);
            }
            if event.event.as_deref() != Some("accepted") {
                return Err(Error::Protocol("missing_run_acceptance"));
            }
            let reference: RunRef = crate::wire::decode_response(value)
                .map_err(|_| Error::Protocol("invalid_run_acceptance"))?;
            if reference.service_id.to_string() != self.info().service_id
                || reference.model.service_id() != reference.service_id
                || reference
                    .task
                    .is_some_and(|task| task.service_id != reference.service_id)
                || match &target {
                    RunTarget::Model { reference: model } => {
                        reference.model != *model || reference.task.is_some()
                    }
                    RunTarget::Task { reference: task } => reference.task != Some(*task),
                }
            {
                return Err(Error::Protocol("inconsistent_run_acceptance"));
            }
            Ok(RunStream {
                reference,
                session: Some(session),
                max_result_bytes,
                max_tokens,
                text_bytes: 0,
            })
        })
        .await
        .map_err(|_| Error::Protocol("run_open_timeout"))?
    }
}
impl RunStream {
    pub fn reference(&self) -> &RunRef {
        &self.reference
    }
    pub async fn next(&mut self) -> Result<Option<ControlRunEvent>, Error> {
        let Some(session) = self.session.as_mut() else {
            return Ok(None);
        };
        let result = async {
            loop {
                let event = tokio::time::timeout(EVENT_IDLE_TIMEOUT, session.read())
                    .await
                    .map_err(|_| Error::Protocol("run_frame_timeout"))??;
                let value = payload(&event)?;
                match event.event.as_deref() {
                    Some("heartbeat") if value == serde_json::json!({}) => {}
                    Some("text") => {
                        let text: String = serde_json::from_value(value)
                            .map_err(|_| Error::Protocol("invalid_run_text"))?;
                        self.text_bytes = self.text_bytes.saturating_add(text.len());
                        if self.text_bytes > self.max_result_bytes {
                            return Err(Error::Protocol("run_result_limit"));
                        }
                        return Ok(ControlRunEvent::Text(text));
                    }
                    Some("done") => {
                        let output: RunOutput = crate::wire::decode_response(value)
                            .map_err(|_| Error::Protocol("invalid_run_terminal"))?;
                        if output.request_id != Some(self.reference.request_id)
                            || output.model != self.reference.model
                            || output.task != self.reference.task
                            || output.text.len() > self.max_result_bytes
                            || output.usage.completion_tokens > self.max_tokens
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
                        return Ok(ControlRunEvent::Done(output));
                    }
                    Some("error") => return Err(remote(value)?),
                    _ => return Err(Error::Protocol("invalid_run_event")),
                }
            }
        }
        .await;
        if matches!(&result, Ok(ControlRunEvent::Done(_)) | Err(_)) {
            self.session = None;
        }
        result.map(Some)
    }
    pub fn close(self) {}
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
            .field("reference", &self.reference)
            .field("closed", &self.session.is_none())
            .finish_non_exhaustive()
    }
}
