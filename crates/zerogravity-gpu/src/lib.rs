//! Source-exact resident GPU execution of the shared engine's typed schedule.
//! Provider features are explicit and optional. This library owns the one
//! physical queue/service/quarantine implementation; frontends supply immutable
//! source bindings and the already-recorded mathematical plan.

mod async_bridge;
mod attention_provider;
mod attention_qk;
mod attention_softmax;
mod attention_value;
mod backend;
#[cfg(any(feature = "qualification", test))]
mod batch_attention;
#[cfg(any(feature = "qualification", test))]
mod batch_elementwise;
#[cfg(any(feature = "qualification", feature = "cuda-cublas", test))]
mod batch_kv;
mod batch_projection;
#[cfg(any(feature = "qualification", test))]
mod batch_recurrent;
#[cfg(all(
    any(feature = "qualification", feature = "hip-source"),
    target_os = "linux"
))]
mod bf16_projection_kernel;
#[cfg(all(feature = "qualification", feature = "cuda", target_os = "linux"))]
mod cpu_bf16_projection;
#[cfg(all(feature = "hip-source", target_os = "linux"))]
mod dense;
mod device_activation;
mod elementwise;
mod embedding;
mod gdn_coefficients;
mod gdn_conv;
mod gdn_recurrent;
#[cfg(feature = "qualification")]
mod gpu_telemetry;
mod host_descriptor;
#[expect(
    dead_code,
    reason = "retained cross-model A/B candidates; no production selector"
)]
mod performance_candidates;
#[cfg(feature = "hardware-abort-probe")]
mod physical_abort_probe;
mod physical_quarantine;
mod physical_queue;
mod physical_service;
mod projection_f32;
mod quantization;
#[cfg(feature = "cuda")]
pub use physical_service::initialize_cuda_physical_identity;
#[cfg(any(feature = "cuda-native", test))]
#[cfg_attr(not(feature = "cuda-native-qualification"), allow(dead_code))]
mod prepared_kernel_key;
mod program_kernels;
mod residency;
pub mod resident_batch;
mod resident_batch_greedy;
mod resident_bindings;
#[expect(
    dead_code,
    reason = "retained model-neutral exact-root cache; first GDN consumer was rejected by A/B"
)]
mod resident_derived_state;
mod resident_greedy;
#[cfg(feature = "qualification")]
mod resident_greedy_qualification;
mod resident_inference;
mod resident_leases;
pub use resident_leases::ResidentPhysical;
mod resident_program;
#[cfg(all(feature = "gemma-bf16-qualification", target_os = "linux"))]
pub use resident_inference::bf16_text::{
    Bf16TextCandidate, Bf16TextPending, Bf16TextResult, Bf16TextSession, Bf16TextSnapshot,
};
#[cfg(all(feature = "gemma-bf16-qualification", target_os = "linux"))]
pub use resident_program::bf16_text::{
    Bf16TextObserver, TextHostOwners, TextNativeOwners, TextResourceInventory, TextStorage,
    TextTraffic,
};
#[cfg(all(feature = "hip-source", target_os = "linux"))]
pub use resident_program::window_projection::HipWindowProjector;
// Pure physical byte metadata; no allocation/backend/model eligibility permit.
#[cfg(all(feature = "cuda-native-qualification", target_os = "linux"))]
pub use resident_program::qwen2b_component::{ComponentOutput, ComponentRecipe};
#[cfg(all(feature = "cuda-native-qualification", target_os = "linux"))]
pub use resident_program::source_bindings::{SourceBindings, SourceSelection};
pub use resident_program::{ResidentBufferLayout, ResidentPhysicalType, hip_gguf_context};

/// Original diagnostic profile; use [`hip_gguf_context`] for serving.
pub fn hip_gguf_qualification_context(capacity: usize) -> bool {
    cfg!(feature = "qualification") && capacity > 512 && hip_gguf_context(capacity)
}
#[cfg(all(feature = "cuda-native-qualification", target_os = "linux"))]
pub use resident_program::{StateLayout, StateRequirement};
mod model_provider;
mod resident_provider;
pub use model_provider::ResidentModelProvider;
#[cfg(all(
    target_os = "linux",
    any(feature = "cuda-cublas", all(feature = "hip-source", feature = "hip"))
))]
pub use model_provider::{ResidentTextPolicy, ResidentTextProvider};
mod resident_state_transport;
mod rms_norm;
mod rope_angles;
mod rope_kv;
mod silu;
mod source_accumulation;
#[cfg(feature = "hip-source")]
mod source_activation;
mod source_arithmetic;
#[cfg(any(
    feature = "cuda-cublas",
    feature = "gemma-bf16-qualification",
    feature = "hip-source"
))]
mod source_attention;
mod source_float;
#[cfg(all(feature = "hip-source", target_os = "linux"))]
mod source_gdn;
#[cfg(any(feature = "gemma-bf16-qualification", feature = "hip-source"))]
mod source_rms;
#[cfg(any(
    feature = "cuda-cublas",
    feature = "gemma-bf16-qualification",
    feature = "hip-source"
))]
mod source_rotary;
#[cfg(feature = "hip-source")]
mod source_sigmoid;
#[cfg(any(
    feature = "cuda-cublas",
    feature = "gemma-bf16-qualification",
    feature = "hip-source"
))]
mod source_sleef;
#[cfg(any(feature = "gemma-bf16-qualification", feature = "hip-source"))]
mod source_standalone_exp;
mod source_transcendentals;
mod source_trig;
// Shared retirement has no source, provider or qualification dependency.
#[cfg_attr(not(feature = "cuda-native-qualification"), allow(dead_code))]
mod transfer_retirement;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "hip")]
pub mod hip;
#[cfg(feature = "vulkan")]
pub mod vulkan;

#[cfg(feature = "qualification")]
pub mod qualification;

pub use attention_provider::{AttentionProvider, AttentionProviderPlan};
#[cfg(feature = "cuda")]
pub use cubecl::cuda::{
    CudaDeviceMetadata, driver_loader_error as cuda_driver_error,
    is_driver_available as cuda_driver_available, is_nvrtc_available as cuda_nvrtc_available,
    nvrtc_loader_error as cuda_nvrtc_error, observe_cuda_devices,
};
#[cfg(feature = "hip")]
pub use cubecl::hip::{
    is_runtime_available as hip_runtime_libraries_available,
    runtime_loader_error as hip_runtime_error,
};
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
pub use cubecl::wgpu::{
    is_vulkan_loader_available as vulkan_loader_available, vulkan_loader_error,
};
pub use cubecl::{Device, device::WgpuDeviceKind};
#[cfg(all(feature = "hip", target_os = "linux"))]
pub use cubecl_hip::{hiprtc_worker_entry, register_hiprtc_worker};
#[cfg(all(feature = "hip", target_os = "linux"))]
pub use cubecl_hip::{is_rocblas_available as rocblas_available, rocblas_loader_error};

#[cfg(all(
    feature = "cuda",
    any(feature = "qualification", feature = "cuda-native")
))]
pub use resident_inference::{
    CapturedGraphObservation, GraphCacheObservation, GraphCaptureReceipt, GraphWorkspaceObservation,
};
pub use resident_inference::{
    InferenceReadback, PreparedInference, PreparedResidentCohort, ResidentModel, ResidentSession,
    ResidentSnapshot, ResidentToken,
};
#[cfg(all(
    feature = "cuda",
    any(feature = "qualification", feature = "cuda-native")
))]
pub use resident_program::BatchGraphProfile;
pub use resident_provider::CubeResidentProvider;

#[cfg(feature = "cuda")]
mod ordered_silu;

#[cfg(all(feature = "hip", feature = "hardware-abort-probe"))]
pub use cubecl::hip::{SourcePageEventProbeMode, SourcePageEventProbeSnapshot};
#[cfg(all(
    feature = "qwen-source-qualification",
    feature = "hardware-abort-probe",
    target_os = "linux"
))]
pub use resident_inference::bf16_text_source::TextSourceFinalOwnerReceipt;
#[cfg(all(feature = "qwen-source-qualification", target_os = "linux"))]
pub use resident_inference::bf16_text_source::{
    Bf16TextSourceCandidate, Bf16TextSourceGreedyPending, Bf16TextSourceGreedyResult,
    Bf16TextSourcePending, Bf16TextSourceResult, Bf16TextSourceSession, Bf16TextSourceSnapshot,
};
#[cfg(all(
    feature = "qwen-source-qualification",
    feature = "hip",
    target_os = "linux"
))]
pub use resident_inference::source_text::{
    SourceSetInventory, SourceTextCandidate, SourceTextOutput, SourceTextPending,
    SourceTextSession, SourceTextSnapshot,
};
#[cfg(all(
    feature = "qwen-source-qualification",
    feature = "hardware-abort-probe",
    feature = "hip",
    target_os = "linux"
))]
pub use resident_inference::source_text::{
    SourceTextFinalReader, SourceTextReaderObservation, SourceTextState,
};
#[cfg(all(
    feature = "hip",
    feature = "hardware-abort-probe",
    any(
        feature = "gemma-bf16-qualification",
        feature = "qwen-source-qualification"
    ),
    target_os = "linux"
))]
pub use resident_leases::source_page::SourcePageProbeParts;
#[cfg(all(feature = "qwen-source-qualification", target_os = "linux"))]
pub use resident_program::bf16_text_source::{
    TextSourceFrame, TextSourceFrameKind, TextSourceObserver, TextSourceResourceInventory,
};

#[cfg(all(
    feature = "gemma-bf16-qualification",
    any(feature = "hip", feature = "vulkan"),
    feature = "hardware-abort-probe",
    target_os = "linux"
))]
pub use resident_inference::bf16_text::TextFinalOwnerReceipt;
#[cfg(all(
    feature = "gemma-bf16-qualification",
    feature = "vulkan",
    feature = "hip",
    feature = "hardware-abort-probe",
    target_os = "linux"
))]
pub use resident_inference::bf16_text::{LearnedSamePciPeerReceipt, TextVulkanNativeRetention};
#[cfg(all(
    any(
        feature = "gemma-bf16-qualification",
        feature = "qwen-source-qualification"
    ),
    feature = "hip",
    feature = "vulkan",
    feature = "hardware-abort-probe"
))]
pub use resident_inference::{SamePciPeerReceipt, same_pci_peer};
#[cfg(all(
    any(
        feature = "gemma-bf16-qualification",
        feature = "qwen-source-qualification"
    ),
    feature = "vulkan",
    feature = "hardware-abort-probe",
    target_os = "linux"
))]
pub use vulkan::native::retained_partial_native_modules;

#[cfg(all(
    feature = "hip",
    feature = "qwen-source-qualification",
    feature = "gemma-bf16-qualification",
    target_os = "linux"
))]
pub use hip::native::{HipSourceSetIdentity, SharedHipColdPlan, SharedHipNative};

#[cfg(all(feature = "cuda-cublas", target_os = "linux"))]
pub use resident_inference::CudaSourceStatePolicy;
#[cfg(all(
    target_os = "linux",
    any(feature = "cuda-cublas", all(feature = "hip-source", feature = "hip"))
))]
pub use resident_inference::ResidentTextPagedPoolSnapshot;
#[cfg(all(
    target_os = "linux",
    any(feature = "cuda-cublas", all(feature = "hip-source", feature = "hip"))
))]
pub use resident_inference::{
    ResidentTextAdmission, ResidentTextModel, ResidentTextPending, ResidentTextPreparation,
    ResidentTextPublication, ResidentTextReadback, ResidentTextSession, ResidentTextSnapshot,
    ResidentTextStateIdentity,
};
#[cfg(all(
    target_os = "linux",
    any(feature = "cuda-cublas", all(feature = "hip-source", feature = "hip"))
))]
pub use resident_inference::{ResidentTextCohortPending, ResidentTextCohortPreparation};
#[cfg(all(
    feature = "hip-source",
    feature = "hip",
    feature = "hardware-abort-probe",
    feature = "qwen-source-qualification",
    target_os = "linux"
))]
pub use resident_inference::{ResidentTextFinalReader, ResidentTextReaderObservation};
#[cfg(any(
    all(
        feature = "cuda",
        any(feature = "qualification", feature = "cuda-native")
    ),
    all(
        target_os = "linux",
        any(feature = "cuda-cublas", all(feature = "hip-source", feature = "hip"))
    )
))]
pub use resident_program::ResidentOutput;

#[cfg(all(
    target_os = "linux",
    any(feature = "cuda-cublas", all(feature = "hip-source", feature = "hip"))
))]
pub use resident_program::text_observation::{TextFrame, TextFrameKind, TextObserver};

#[cfg(all(
    feature = "hip-source",
    feature = "hardware-abort-probe",
    target_os = "linux"
))]
pub use resident_inference::source_native_probe::{SourceTextNativeProbe, SourceTextNativeState};

#[cfg(feature = "hip")]
pub use cubecl_hip::{HipDeviceMetadata, observe_device as observe_hip_device};
#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
pub use hip::native::HipSourceBudget;
#[cfg(all(feature = "cuda-cublas", target_os = "linux"))]
pub use resident_inference::{CudaForwardSourceInventory, CudaForwardWeightStorage};
#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
pub use resident_inference::{
    HipTextAdmission, ResidentTextHostImage, ResidentTextHostImageReady, ResidentTextInventory,
    ResidentTextSsdImage,
};
