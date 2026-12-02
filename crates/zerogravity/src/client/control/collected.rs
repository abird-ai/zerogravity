//! Caller-owned collection on the original Service collector or attached receipt.
use super::{Backend, ControlClient, ControlError, Result};
use crate::client::{
    RunHandle,
    adapter::{Grants, RunOutput, RunRef, RunRequest},
};

/// One collected foreground run. Drop requests cancellation; keep the handle to
/// await the original outcome. There is no background operation or result lookup.
pub struct ControlRunHandle(CollectedBackend);
enum CollectedBackend {
    Direct {
        reference: RunRef,
        grants: Grants,
        handle: RunHandle,
    },
    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    Attached(Box<crate::native::CollectedRun>),
}

impl ControlClient {
    /// Reserve a collector on the original Service before submitting inference.
    /// Like `run`, this requires both `run` and `private_details` authority.
    pub async fn start_run(&self, request: RunRequest) -> Result<ControlRunHandle> {
        let backend = match &self.backend {
            Backend::Direct(adapter) => {
                let (reference, handle) = adapter.collected_receipt(request)?;
                CollectedBackend::Direct {
                    reference,
                    grants: adapter.grants(),
                    handle,
                }
            }
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Backend::Attached { connection, .. } => {
                CollectedBackend::Attached(Box::new(connection.start_run(request).await?))
            }
        };
        Ok(ControlRunHandle(backend))
    }
}

impl ControlRunHandle {
    /// Initial identity captured from the original receipt before collection.
    pub fn reference(&self) -> &RunRef {
        match &self.0 {
            CollectedBackend::Direct { reference, .. } => reference,
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            CollectedBackend::Attached(handle) => handle.reference(),
        }
    }

    /// True if the request reached the original live completion; not a terminal
    /// outcome or proof of retirement. A failed exchange does not consume the result.
    pub async fn cancel(&mut self) -> Result<bool> {
        match &mut self.0 {
            CollectedBackend::Direct { handle, .. } => Ok(handle.cancel_control().request()),
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            CollectedBackend::Attached(handle) => handle.cancel().await.map_err(Into::into),
        }
    }

    /// Wait for the original output or error. Cancelling this wait keeps it drainable.
    pub async fn result(&mut self) -> Result<RunOutput> {
        match &mut self.0 {
            CollectedBackend::Direct { grants, handle, .. } => handle
                .result()
                .await
                .map(|result| RunOutput::from(&result))
                .map_err(|error| ControlError::Native(grants.error(error.into(), None))),
            #[cfg(all(
                feature = "native",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            CollectedBackend::Attached(handle) => handle.result().await.map_err(Into::into),
        }
    }
}

impl std::fmt::Debug for ControlRunHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ControlRunHandle")
            .field("reference", self.reference())
            .finish_non_exhaustive()
    }
}
