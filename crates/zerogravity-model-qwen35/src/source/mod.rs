//! Qwen source layouts and authenticated family tensor bindings.
// Previous module: original_binding.
pub mod binding;
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
pub mod owned;
pub mod safetensors;
