//! Cold validation for the explicitly selected production provider.
//! No source arithmetic, layout, device-memory or completion permission.
use cubecl::{Device, client::Client};
use zerogravity_core::Result;

mod contract;
mod environment;
#[cfg(test)]
mod tests;

pub(crate) use contract::Provider;

/// Typed server identity, never adapter names or a guessed runtime ordinal.
pub(crate) fn is_cuda_service(client: &Client) -> bool {
    is_cuda_server(client.service_id().service)
}

fn is_cuda_server(service: std::any::TypeId) -> bool {
    #[cfg(feature = "cuda")]
    {
        service
            == std::any::TypeId::of::<
                <cubecl::cuda::CudaRuntime as cubecl_runtime::runtime::Runtime>::Server,
            >()
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = service;
        false
    }
}

pub(crate) fn is_gfx1151(client: &Client) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        client.service_id().service
            == std::any::TypeId::of::<
                <cubecl::hip::HipRuntime as cubecl_runtime::runtime::Runtime>::Server,
            >()
            && client.properties().identity.fingerprint == "hip-kernel_gfx1151"
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        let _ = client;
        false
    }
}

pub(crate) fn gfx1151_wave32(client: &Client) -> bool {
    let hw = &client.properties().hardware;
    is_gfx1151(client) && hw.plane_size_min == 32 && hw.plane_size_max == 32
}

/// Reject unlinked providers and unavailable HIP libraries before CubeCL's
/// client path, which otherwise panics on a missing HIP runtime. Device
/// capabilities and source-numerical contracts remain separately required.
pub(crate) fn validate_provider(device: &Device) -> Result<()> {
    validate_with(device, Provider::compiled, environment::hip_available)
}

fn validate_with(
    device: &Device,
    compiled: impl FnOnce(Provider) -> bool,
    hip_available: impl FnOnce() -> bool,
) -> Result<()> {
    let provider = Provider::selected(device)?;
    provider.require_compiled(compiled(provider))?;
    environment::require_runtime(provider, hip_available)
}

#[cfg(test)]
pub(crate) fn validate_build_provider(device: &Device) -> Result<()> {
    let provider = Provider::selected(device)?;
    provider.require_compiled(provider.compiled())
}

#[cfg(all(
    feature = "hardware-abort-probe",
    feature = "gemma-bf16-qualification",
    any(feature = "hip", feature = "vulkan"),
    target_os = "linux"
))]
pub(crate) mod final_native;
