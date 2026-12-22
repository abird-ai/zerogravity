//! Source-bound Qwen reference adapters and independent comparison records.
//! Uses the existing arithmetic and session authority; no reference SDK runtime.
pub mod layer;
pub mod precision;
mod session;
pub use session::DynamicFp8Session;
pub mod source;
pub mod state;
pub mod trace;
