//! Source-bound Qwen reference adapters and independent comparison records.
//! Uses the existing arithmetic and session authority; no reference SDK runtime.
pub mod layer;
pub mod precision;
mod session;
pub use session::OriginalCpuSession;
pub use state::PreparedCpuPair;
/// Original W8A8 API. `new` still requires a dynamic FP8 source.
pub type DynamicFp8Session = OriginalCpuSession;
pub mod source;
pub mod state;
pub mod trace;
