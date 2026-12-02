//! OS-local runtime discovery, independent of devices, models and execution.
#[cfg(target_os = "linux")]
mod environment;
#[cfg(target_os = "linux")]
pub use environment::{
    LibraryFamily, RuntimeEnvironment, RuntimeManifest, RuntimeSelectionError, configure_runtime,
    library_candidates, selected_runtime,
};
