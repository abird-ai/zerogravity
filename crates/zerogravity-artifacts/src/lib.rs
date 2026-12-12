pub use zerogravity_core::{Error, Result, accelerator};
pub mod artifact;
#[cfg(any(
    feature = "state-checkpoint",
    all(feature = "cache", target_os = "linux")
))]
mod checked_payload;
#[cfg(feature = "state-checkpoint")]
pub mod checkpoint;
pub mod codecs;
pub mod config;
pub mod derived;
pub mod json_allocation;
#[cfg(all(feature = "cache", target_os = "linux"))]
pub mod local_image;
pub mod sharded;
pub mod source_weights;
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub mod ssd_extent;
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub mod verified_shards;
pub use source_weights::SourceWeights;

mod names;
pub use names::{valid_quant_tag, validate_relative_path};

#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub mod cache;

#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub mod acquisition;
