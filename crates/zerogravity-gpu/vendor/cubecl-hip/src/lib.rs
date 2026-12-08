#[allow(unused_imports)]
#[macro_use]
extern crate derive_new;
extern crate alloc;

pub mod compiler;
pub mod compute;
pub mod device;
mod prepared_native;
pub mod runtime;
pub use compiler::{HipCompilationOptions, HipCompiler, HipRepresentation};
#[cfg(target_os = "linux")]
pub use compute::context::rtc_process::{hiprtc_worker_entry, register_hiprtc_worker};
pub use compute::{HipSourcePageActor, OwnedHipTransferRetirement};
#[cfg(feature = "source-page-event-probe")]
pub use compute::{
    SourcePageEventProbeMode, SourcePageEventProbeSnapshot, SourcePageEventProbeState,
};
pub use device::*;
pub use prepared_native::{
    HipNativeAdmission, HipNativeEnvironment, HipNativeInventory, HipScopedObservation,
    HipScopedSetObservation, NativeRetention, PreparedHipNative, RegisteredHipNative,
    SourcePageAuthority, observe_native_versions, scoped_metadata_bytes,
};
pub use runtime::{HipDeviceMetadata, HipRuntime, observe_device, preflight_physical};

/// Whether both dynamic HIP runtime and RTC libraries can be loaded. Does not
/// enumerate devices, create a client, compile or launch a kernel. Set SDK
/// environment paths before the first lookup; the loader caches its result.
pub fn is_runtime_available() -> bool {
    cubecl_hip_sys::is_available()
}

pub fn runtime_loader_error() -> Option<String> {
    cubecl_hip_sys::loader_error().map(str::to_owned)
}

// HIP has no runtime on Apple platforms. Keep the compiler-only unit tests above
// available there, but don't generate hundreds of tests that unconditionally
// open device 0.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod tests {
    use half::{bf16, f16};
    pub type TestRuntime = crate::HipRuntime;

    cubecl_std::testgen!();
    cubecl_core::testgen_all!(f32: [f16, bf16, f32], i32: [i16, i32], u32: [u16, u32]);
    cubecl_core::testgen_complex_validation!();
    cubecl_core::testgen_launch_dynamic_count!();
    cubecl_core::testgen_profiling!();
    cubecl_core::testgen_profiling_nested!();
}

#[cfg(target_os = "linux")]
mod rocblas;
#[cfg(target_os = "linux")]
pub use rocblas::{
    ROCBLAS_WORKSPACE_BYTES, RocBlasGemm, RocBlasSolveWorkspace, RocBlasUnitLowerSolve,
    StockBbsProvider, is_rocblas_available, rocblas_factored_metadata_bytes, rocblas_loader_error,
};
