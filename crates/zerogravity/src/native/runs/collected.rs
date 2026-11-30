//! One owned transport reader, never a second inference collector or result store.
use super::{Connection, ControlRunEvent, Error, RunOutput, RunRef, RunRequest, RunSession};
use crate::native::RunCapability;
use std::{
    future::poll_fn,
    sync::{Arc, Mutex},
    task::{Context, Poll},
};
use tokio::task::JoinHandle;

/// One original server-collected run and its caller-owned terminal transport.
///
/// An active Tokio runtime is required. Exactly one task drains the bounded
/// terminal-only SSE response, even while `result()` is not being polled. There
/// is no token queue, client inference collector, reconnect or replay registry.
/// Drop aborts the reader and synchronously releases its original request IO.
pub struct CollectedRun {
    connection: Connection,
    capability: RunCapability,
    owner: Arc<Mutex<Option<RunSession>>>,
    reader: Option<JoinHandle<Result<RunOutput, Error>>>,
    terminal: Option<Result<RunOutput, Error>>,
}

impl Connection {
    /// Start an original collected receipt. Unsupported hosts are refused before
    /// submission; this never falls back to streaming or a retained operation.
    pub async fn start_run(&self, request: RunRequest) -> Result<CollectedRun, Error> {
        let (run, cancel_token) = self.open_run(request, true).await?;
        let reference = run.reference.clone();
        let cancel_token = cancel_token.ok_or(Error::Protocol("invalid_run_acceptance"))?;
        let owner = Arc::new(Mutex::new(Some(run)));
        // Capture the guard before spawning, so even runtime shutdown of an
        // unpolled task releases IO while the caller still retains its handle.
        let transport = TransportGuard(owner.clone());
        let reader = tokio::spawn(poll_fn(move |cx| transport.poll(cx)));
        Ok(CollectedRun {
            connection: self.clone(),
            capability: RunCapability {
                reference,
                cancel_token,
            },
            owner,
            reader: Some(reader),
            terminal: None,
        })
    }
}

impl CollectedRun {
    pub fn reference(&self) -> &RunRef {
        &self.capability.reference
    }

    /// Request cancellation of the exact original live receipt. False means the
    /// server reports it no longer live, or an original terminal is known here.
    ///
    /// Transport failure leaves acceptance uncertain. There is no automatic retry,
    /// and every cancellation outcome leaves the original result readable.
    pub async fn cancel(&mut self) -> Result<bool, Error> {
        if self.reader.as_ref().is_some_and(JoinHandle::is_finished) {
            self.cache_reader().await;
        }
        // A task failure, timeout or broken stream is not native completion.
        // Only a validated done/error terminal makes cancellation unnecessary.
        if matches!(&self.terminal, Some(Ok(_) | Err(Error::Remote(_)))) {
            return Ok(false);
        }
        let capability = crate::wire::encode(&self.capability)
            .map_err(|_| Error::Protocol("invalid_run_reference"))?;
        let value = self
            .connection
            .request(
                "/zg/v1/runs/cancel",
                capability,
                Some(self.connection.pinned_grants()?),
            )
            .await?;
        value
            .as_bool()
            .ok_or(Error::Protocol("invalid_run_cancel_reply"))
    }

    /// Wait for the sole transport reader. Cancelling this wait retains its task
    /// and partial SSE frame. Repeated completed waits return the cached outcome.
    /// Reader task failure becomes a cached typed IO error, not a caller panic.
    pub async fn result(&mut self) -> Result<RunOutput, Error> {
        self.cache_reader().await;
        copy_terminal(self.terminal.as_ref().expect("cached run terminal"))
    }

    async fn cache_reader(&mut self) {
        if self.terminal.is_none() {
            // Await by mutable reference: dropping this future must not detach or
            // discard the task, its partially read frame, or its eventual result.
            let joined = self.reader.as_mut().expect("owned run reader").await;
            self.reader = None;
            release_io(&self.owner);
            self.terminal = Some(joined.unwrap_or_else(|error| {
                Err(super::super::io_error(std::io::Error::other(format!(
                    "native run reader: {error}"
                ))))
            }));
        }
    }
}

// Each poll briefly borrows the shared session; no mutex guard spans an await.
// Both task teardown and handle Drop can synchronously release its sole IO owner.
struct TransportGuard(Arc<Mutex<Option<RunSession>>>);
impl TransportGuard {
    fn poll(&self, cx: &mut Context<'_>) -> Poll<Result<RunOutput, Error>> {
        let mut owner = self.0.lock().unwrap_or_else(|error| error.into_inner());
        let Some(run) = owner.as_mut() else {
            return Poll::Ready(Err(Error::Protocol("run_reader_closed")));
        };
        match run.poll_next(cx, false) {
            Poll::Ready(Ok(Some(ControlRunEvent::Done(output)))) => Poll::Ready(Ok(output)),
            Poll::Ready(Ok(_)) => Poll::Ready(Err(Error::Protocol("missing_run_terminal"))),
            Poll::Ready(Err(error)) => Poll::Ready(Err(error)),
            Poll::Pending => Poll::Pending,
        }
    }
}
impl Drop for TransportGuard {
    fn drop(&mut self) {
        release_io(&self.0);
    }
}
fn release_io(owner: &Mutex<Option<RunSession>>) {
    let run = owner
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .take();
    drop(run);
}

impl Drop for CollectedRun {
    fn drop(&mut self) {
        if let Some(reader) = &self.reader {
            reader.abort();
        }
        // Aborting alone releases a future only when Tokio next polls it. Taking
        // the shared transport here also preserves synchronous owner-loss IO.
        release_io(&self.owner);
    }
}

fn copy_terminal(terminal: &Result<RunOutput, Error>) -> Result<RunOutput, Error> {
    match terminal {
        Ok(output) => Ok(output.clone()),
        Err(error) => Err(match error {
            Error::Protocol(code) => Error::Protocol(code),
            Error::Io { kind, message } => Error::Io {
                kind: *kind,
                message: message.clone(),
            },
            Error::Remote(error) => Error::Remote(error.clone()),
            // Join failures are normalized to repeatable IO errors before caching.
            Error::Join(error) => super::super::io_error(std::io::Error::other(error.to_string())),
        }),
    }
}

impl std::fmt::Debug for CollectedRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CollectedRun")
            .field("reference", &self.capability.reference)
            .field(
                "reader_finished",
                &self.reader.as_ref().is_none_or(JoinHandle::is_finished),
            )
            .field("terminal_cached", &self.terminal.is_some())
            .finish_non_exhaustive()
    }
}
