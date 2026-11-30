//! Bounded inference uses the original Service collector and retained operations.
use super::{AdapterClient, CommandResult, Result};
use crate::client::{ModelReference, RunBuilder, RunHandle, RunStream, TaskReference, Usage};
use crate::runtime::text::ServiceError;
use serde::{Deserialize, Serialize};

pub const MAX_RUN_INPUT_BYTES: usize = 1024 * 1024;
pub const MAX_RUN_RESULT_BYTES: usize = 1024 * 1024;
pub const MAX_RUN_TOKENS: usize = 65_536;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RunTarget {
    Model { reference: ModelReference },
    Task { reference: TaskReference },
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RunRequest {
    pub target: RunTarget,
    pub input: String,
    pub max_tokens: usize,
    pub max_result_bytes: usize,
    #[serde(default)]
    pub chat: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RunOutput {
    pub text: String,
    pub request_id: Option<u64>,
    pub model: ModelReference,
    pub task: Option<TaskReference>,
    pub finish_reason: String,
    pub usage: Usage,
}
/// Identity captured once from the original foreground submission receipt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RunRef {
    pub service_id: u64,
    pub request_id: u64,
    pub model: ModelReference,
    pub task: Option<TaskReference>,
}
/// Owned foreground projection. RunRequest does not request token telemetry.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ControlRunEvent {
    Text(String),
    Done(RunOutput),
}
impl From<&crate::client::RunResult> for RunOutput {
    fn from(result: &crate::client::RunResult) -> Self {
        Self {
            text: result.text().to_owned(),
            request_id: result.request_id,
            model: result.model.clone(),
            task: result.task,
            finish_reason: result.finish_reason.into(),
            usage: result.usage().clone(),
        }
    }
}
impl AdapterClient {
    pub(super) fn run_request(&self, request: RunRequest) -> Result<CommandResult> {
        self.run_builder(request)?
            .start_background()
            .map(CommandResult::Accepted)
            .map_err(|error| self.error(error, None))
    }
    pub(crate) fn require_foreground(&self) -> Result<()> {
        self.require(self.grants.run && self.grants.private_details)
    }
    pub(crate) fn foreground_receipt(&self, request: RunRequest) -> Result<(RunRef, RunStream)> {
        self.require_foreground()?;
        let stream = self
            .run_builder(request)?
            .stream_blocking()
            .map_err(|error| self.error(error.into(), None))?;
        let reference = self
            .run_reference(&stream)
            .map_err(|error| self.error(error.into(), None))?;
        Ok((reference, stream))
    }
    /// Reserve the original collector before submitting a nonstreaming receipt.
    /// No operation is recorded; the returned handle owns foreground cancellation.
    pub(crate) fn collected_receipt(&self, request: RunRequest) -> Result<(RunRef, RunHandle)> {
        self.require_foreground()?;
        self.run_builder(request)?
            .collect_with(|stream| self.run_reference(stream))
            .map_err(|error| self.error(error.into(), None))
    }
    fn run_reference(&self, stream: &RunStream) -> std::result::Result<RunRef, ServiceError> {
        let request_id = stream.request_id().ok_or_else(|| {
            ServiceError::new(
                500,
                "missing_run_identity",
                "Original run identity is unavailable",
            )
        })?;
        Ok(RunRef {
            service_id: self.service_id(),
            request_id,
            model: stream.model().clone(),
            task: stream.task(),
        })
    }
    pub(crate) fn run_error(&self, error: ServiceError) -> super::ErrorInfo {
        self.error(error.into(), None)
    }
    fn run_builder(&self, request: RunRequest) -> Result<RunBuilder> {
        self.require(self.grants.run)?;
        if request.input.len() > MAX_RUN_INPUT_BYTES
            || request.max_result_bytes == 0
            || request.max_result_bytes > MAX_RUN_RESULT_BYTES
            || request.max_tokens == 0
            || request.max_tokens > MAX_RUN_TOKENS
        {
            return Err(self.error(
                ServiceError::new(
                    400,
                    "invalid_run_bounds",
                    "run input, output or token bound exceeds the adapter limit",
                )
                .into(),
                None,
            ));
        }
        let builder = match request.target {
            RunTarget::Model { reference } => self
                .client
                .model(reference)
                .map(|model| model.run(request.input)),
            RunTarget::Task { reference } => self
                .client
                .task(reference)
                .map(|task| task.run(request.input)),
        }
        .map_err(|error| self.error(error, None))?;
        Ok(builder
            .chat(request.chat)
            .max_tokens(request.max_tokens)
            .max_result_bytes(request.max_result_bytes))
    }
}
