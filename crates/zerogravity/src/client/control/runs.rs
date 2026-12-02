//! Caller-owned foreground transport; no operation record or retained run store.
use super::{Backend, ControlClient, ControlError, Result, unexpected};
use crate::client::{
    RunEvent, RunStream,
    adapter::{AdapterClient, ControlRunEvent, ErrorInfo, RunOutput, RunRef, RunRequest},
};

/// One foreground request. Drop/close cancels its original receipt; it cannot be
/// resumed. Explicit background Command::Run retains its separate lifetime.
pub struct ControlRunStream {
    reference: RunRef,
    backend: Option<RunBackend>,
    terminal: Option<std::result::Result<RunOutput, ControlError>>,
    max_result_bytes: usize,
    text_bytes: usize,
}
enum RunBackend {
    Direct {
        adapter: std::sync::Arc<AdapterClient>,
        stream: RunStream,
    },
    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    Attached(crate::native::RunStream),
}
impl ControlClient {
    /// Submit once and return the original acceptance before reading any output.
    /// Inference text requires run and private_details, as retained run results do.
    pub async fn run(&self, request: RunRequest) -> Result<ControlRunStream> {
        let max_result_bytes = request.max_result_bytes;
        let (reference, backend) = match &self.backend {
            Backend::Direct(adapter) => {
                let (reference, stream) = adapter.foreground_receipt(request)?;
                (
                    reference,
                    RunBackend::Direct {
                        adapter: adapter.clone(),
                        stream,
                    },
                )
            }
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Backend::Attached { connection, .. } => {
                let stream = connection.run(request).await?;
                (stream.reference().clone(), RunBackend::Attached(stream))
            }
        };
        Ok(ControlRunStream {
            reference,
            backend: Some(backend),
            terminal: None,
            max_result_bytes,
            text_bytes: 0,
        })
    }
}
impl ControlRunStream {
    pub fn reference(&self) -> &RunRef {
        &self.reference
    }
    /// A terminal error is delivered once. Subsequent next calls return None;
    /// result retains the original native terminal error or completed output.
    pub async fn next(&mut self) -> Result<Option<ControlRunEvent>> {
        let Some(backend) = self.backend.as_mut() else {
            return Ok(None);
        };
        let event = match backend {
            RunBackend::Direct { adapter, stream } => stream
                .try_next()
                .await
                .map_err(|error| ControlError::Native(adapter.run_error(error)))
                .map(|event| {
                    event.map(|event| match event {
                        RunEvent::Output(
                            crate::run::ResponseEvent::Text(text)
                            | crate::run::ResponseEvent::TokenText { text, .. },
                        ) => ControlRunEvent::Text(text),
                        RunEvent::Done(result) => ControlRunEvent::Done(RunOutput::from(&result)),
                        RunEvent::Output(_) => {
                            unreachable!("terminal events are consumed by RunStream")
                        }
                    })
                }),
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            RunBackend::Attached(stream) => stream.next().await.map_err(Into::into),
        };
        match event {
            Ok(Some(ControlRunEvent::Text(text))) => {
                self.text_bytes = self.text_bytes.saturating_add(text.len());
                if self.text_bytes > self.max_result_bytes {
                    let error = ErrorInfo {
                        status: 413,
                        code: "result_limit".into(),
                        message: "Complete native output exceeds the selected result budget".into(),
                        operation: None,
                        requested_bytes: None,
                        available_bytes: None,
                        private_detail: None,
                    };
                    self.terminal = Some(Err(error.clone().into()));
                    self.backend = None;
                    return Err(error.into());
                }
                Ok(Some(ControlRunEvent::Text(text)))
            }
            Ok(Some(ControlRunEvent::Done(output))) => {
                self.terminal = Some(Ok(output.clone()));
                self.backend = None;
                Ok(Some(ControlRunEvent::Done(output)))
            }
            Ok(None) => {
                let error = unexpected();
                self.terminal = Some(Err(error.clone()));
                self.backend = None;
                Err(error)
            }
            Err(error) => {
                self.terminal = Some(Err(error.clone()));
                self.backend = None;
                Err(error)
            }
        }
    }
    pub async fn result(&mut self) -> Result<RunOutput> {
        loop {
            if let Some(result) = &self.terminal {
                return result.clone();
            }
            if self.next().await?.is_none() {
                return Err(unexpected());
            }
        }
    }
    /// Release IO and request cancellation; no terminal outcome is fabricated or
    /// retained. Drainable cancellation remains on the direct native RunStream.
    pub fn close(self) {}
}

impl std::fmt::Debug for ControlRunStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ControlRunStream")
            .field("reference", &self.reference)
            .field("closed", &self.backend.is_none())
            .finish_non_exhaustive()
    }
}
