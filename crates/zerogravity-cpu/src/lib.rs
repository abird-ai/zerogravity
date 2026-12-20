//! CPU operations and numerical profiles for the shared mathematical engine.

pub use zerogravity_artifacts::{artifact, codecs};
pub use zerogravity_core::{Error, Result, accelerator};

#[cfg(target_arch = "x86_64")]
mod avx2;
pub mod numerics;
pub mod ops;
pub mod reference_text;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
pub mod region;
pub mod runtime;
pub mod source;
