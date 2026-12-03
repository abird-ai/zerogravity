use crate::OwnedCudaQueue;
use cubecl_core::server::ServerError;
use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
use std::{ffi::CStr, path::Path};

#[derive(Debug)]
pub(super) struct ProviderLibrary<F, C> {
    pub(super) launch: F,
    compatible: C,
    _library: Library,
}

impl<F: Copy, C: Copy + Send> ProviderLibrary<F, C> {
    // Caller trusts the library and its dependencies. Both symbols must have the declared ABIs.
    pub(super) unsafe fn load(
        path: &Path,
        launch: &CStr,
        compatible: &CStr,
    ) -> Result<Self, ServerError> {
        if !path.is_absolute() {
            return Err(ServerError::graph_state(
                "CUDA provider path must be absolute",
            ));
        }
        // Resolve all dependencies before admitting the provider, not on first launch.
        let library = unsafe { Library::open(Some(path), RTLD_NOW | RTLD_LOCAL) }.map_err(|e| {
            ServerError::graph_state(format!("load CUDA provider {}: {e}", path.display()))
        })?;
        let symbol_error = |symbol: &CStr, e| {
            ServerError::graph_state(format!(
                "CUDA provider {} symbol {symbol:?}: {e}",
                path.display()
            ))
        };
        Ok(Self {
            launch: *unsafe { library.get(launch) }.map_err(|e| symbol_error(launch, e))?,
            compatible: *unsafe { library.get(compatible) }
                .map_err(|e| symbol_error(compatible, e))?,
            _library: library,
        })
    }

    pub(super) fn check_compatible(
        &self,
        queue: &OwnedCudaQueue,
        provider: &str,
        probe: impl FnOnce(C) -> i32 + Send,
    ) -> Result<(), ServerError> {
        let compatible = self.compatible;
        queue
            .actor
            .submit_blocking(move |server| {
                server.unsafe_set_current()?;
                // SAFETY: trusted synchronous probe, called on the original actor's context.
                let status = probe(compatible);
                if status != 0 {
                    return Err(ServerError::graph_state(format!(
                        "{provider} compatibility returned CUDA status {status}"
                    )));
                }
                Ok(())
            })
            .map_err(|e| {
                ServerError::graph_state(format!("{provider} compatibility original actor: {e:?}"))
            })?
    }
}
