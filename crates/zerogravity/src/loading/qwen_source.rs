//! Qwen cold backend policy and original source load construction.
use crate::cache::CacheOptions;
use crate::models::{ModelLoadRequest, QwenServingProfile};
use crate::{
    Error, Result, devices,
    run_policy::{Backend, Headroom, Request},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectedBackend {
    Cuda,
    Hip,
}

/// Cold overrides only; the loaded model and scheduler retain the resolved
/// profile. No per-request policy, alternate allocator or extra worker.
pub struct SourceLoadOptions {
    pub profile: QwenServingProfile,
    pub cohort_width: Option<usize>,
    pub device_mib: Option<usize>,
    pub host_mib: Option<usize>,
}

pub fn load_request(
    request: &Request,
    inventory: &devices::Inventory,
    backend: SelectedBackend,
    aliases: Vec<String>,
    cache: CacheOptions,
    snapshot: String,
    options: SourceLoadOptions,
) -> Result<ModelLoadRequest> {
    crate::devices::fresh(inventory)?;
    let SourceLoadOptions {
        profile,
        cohort_width,
        device_mib,
        host_mib,
    } = options;
    validate_host_override(request, backend, host_mib)?;
    match backend {
        SelectedBackend::Cuda => {
            if device_mib.is_some() {
                return Err(Error::Unsupported(
                    "canonical device-mib currently requires original ROCm source".into(),
                ));
            }
            let target = crate::models::qwen_target_for_snapshot(&snapshot)
                .ok_or_else(|| Error::State("Unrecognized Qwen source snapshot".into()))?;
            let allowed = crate::devices::allowed(request, inventory)?;
            let available = require_cuda(&allowed, target, &request.headroom)?;
            cuda_load(aliases, cache, snapshot, profile, cohort_width, available)
        }
        SelectedBackend::Hip => hip_load(
            aliases,
            cache,
            snapshot,
            profile
                .with_cohort(cohort_width)
                .map_err(|e| e.into_core())?,
            hip_budget_with_host(request, inventory, device_mib, host_mib)?,
            request.numerical.as_deref() == Some("native"),
        ),
    }
}

/// Validate the override before any source transfer or model preparation.
pub(crate) fn validate_host_override(
    request: &Request,
    backend: SelectedBackend,
    host_mib: Option<usize>,
) -> Result<()> {
    if let Some(mib) = host_mib {
        if backend != SelectedBackend::Hip || request.numerical.as_deref() != Some("native") {
            return Err(Error::Unsupported(
                "original-source host-mib requires native ROCm".into(),
            ));
        }
        if !(16384..=1048576).contains(&mib) {
            return Err(Error::Limit(
                "native ROCm source host-mib must be 16384..=1048576".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "hip")]
fn hip_budget_with_host(
    request: &Request,
    inventory: &devices::Inventory,
    device_mib: Option<usize>,
    host_mib: Option<usize>,
) -> Result<crate::models::HipSourceBudget> {
    let budget = hip_budget(request, inventory, device_mib)?;
    match host_mib {
        Some(mib) => budget.with_host_bytes(
            (mib as u64)
                .checked_mul(1024 * 1024)
                .ok_or_else(|| Error::Limit("host-mib overflow".into()))?,
        ),
        None => Ok(budget),
    }
}
#[cfg(not(feature = "hip"))]
fn hip_budget_with_host(
    request: &Request,
    inventory: &devices::Inventory,
    device_mib: Option<usize>,
    _: Option<usize>,
) -> Result<()> {
    hip_budget(request, inventory, device_mib)
}

pub fn select_backend(
    request: &Request,
    inventory: &devices::Inventory,
    target: &str,
) -> Result<Option<SelectedBackend>> {
    if matches!(request.backend, Backend::Cpu | Backend::Vulkan) {
        return Ok(None);
    }
    require_source_backend(request, inventory, target).map(Some)
}

/// Check actual cold bindings before selecting. Auto may choose another
/// eligible backend here, but never after a route has been selected/loaded.
pub fn require_source_backend(
    request: &Request,
    inventory: &devices::Inventory,
    target: &str,
) -> Result<SelectedBackend> {
    let allowed = crate::devices::allowed(request, inventory)?;
    // Native arithmetic is a route constraint, not permission to execute
    // the source-reference CUDA numerical profile under another label.
    if request.numerical.as_deref() == Some("native") {
        if !matches!(request.backend, Backend::Auto | Backend::Rocm) {
            return Err(Error::Unsupported(
                "native numerical profile requires ROCm".into(),
            ));
        }
        require_hip(&allowed)?;
        return Ok(SelectedBackend::Hip);
    }
    match request.backend {
        Backend::Cuda => {
            require_cuda(&allowed, target, &request.headroom)?;
            Ok(SelectedBackend::Cuda)
        }
        Backend::Rocm => {
            require_hip(&allowed)?;
            Ok(SelectedBackend::Hip)
        }
        Backend::Auto => {
            let cuda = match require_cuda(&allowed, target, &request.headroom) {
                Ok(_) => return Ok(SelectedBackend::Cuda),
                Err(error) => error,
            };
            let hip = match require_hip(&allowed) {
                Ok(()) => return Ok(SelectedBackend::Hip),
                Err(error) => error,
            };
            // Retain measured byte bounds if an otherwise eligible CUDA
            // route was refused by capacity and no HIP binding is usable.
            if matches!(cuda, Error::Resource(_)) {
                return Err(cuda);
            }
            Err(Error::Unsupported(format!(
                "No eligible original-source Qwen GPU route. CUDA: {cuda}; ROCm/HIP: {hip}. Check the runtime environment and selected devices."
            )))
        }
        Backend::Cpu | Backend::Vulkan => Err(Error::Unsupported(
            "Original Qwen GPU execution requires CUDA or ROCm/HIP.".into(),
        )),
    }
}

#[cfg(feature = "acquisition")]
pub fn preflight_acquisition(
    request: &Request,
    inventory: &devices::Inventory,
    backend: SelectedBackend,
) -> Result<()> {
    crate::devices::fresh(inventory)?;
    if request.numerical.as_deref() == Some("native") && backend != SelectedBackend::Hip {
        return Err(Error::Unsupported(
            "native numerical profile requires ROCm".into(),
        ));
    }
    if request.task.teacher_ids.is_some()
        || request.diagnostics.audit_logits_jsonl.is_some()
        || request.diagnostics.audit_layers_jsonl.is_some()
        || request.graph.models.iter().any(|model| {
            model.model_config.is_some()
                || model.tokenizer.is_some()
                || model.native_artifacts.is_some()
        })
    {
        return Err(Error::Unsupported("automatic original-source acquisition requires ordinary role-bound source execution without diagnostic overrides".into()));
    }
    if backend == SelectedBackend::Hip {
        hip_budget(request, inventory, None)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_fit(device: &devices::Observation, headroom: &Headroom) -> Result<u64> {
    let ceiling = device
        .ceiling
        .ok_or_else(|| Error::State("CUDA capacity unknown".into()))?;
    let available = device
        .available
        .ok_or_else(|| Error::State("CUDA availability unknown".into()))?;
    Ok(available
        .min(ceiling)
        .saturating_sub(headroom.bytes(ceiling, false)?))
}

fn require_cuda(
    devices: &[devices::Observation],
    target: &str,
    headroom: &Headroom,
) -> Result<u64> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (devices, target, headroom);
        Err(Error::Unsupported("CUDA backend is not compiled".into()))
    }
    #[cfg(feature = "cuda")]
    {
        if target == "qwen3.8-27b" {
            return Err(Error::Unsupported(
                "Original Qwen 27B CUDA execution is not yet qualified; select the eligible ROCm route".into(),
            ));
        }
        let device = devices
            .iter()
            .find(|device| {
                device.class == "gpu" && device.vendor == "nvidia" && device.cuda_ordinal == Some(0)
            })
            .ok_or_else(|| {
                let nvidia = devices.iter().filter(|device|
                    device.class == "gpu" && device.vendor == "nvidia");
                let observed = nvidia.clone().any(|device| device.cuda_ordinal.is_some());
                let present = nvidia.count() != 0;
                Error::Unsupported(if observed {
                    "Original Qwen CUDA requires selected CUDA device 0; another ordinal is not qualified"
                } else if present {
                    "NVIDIA GPU detected but CUDA runtime/driver binding unavailable. Check the host's driver and runtime libraries; for Cargo on NixOS, build and run the model host inside `nix develop`"
                } else {
                    "No NVIDIA GPU in the selected device policy"
                }.into())
            })?;
        if device.cuda_cc != Some((8, 6)) {
            return Err(Error::Unsupported(format!(
                "current Qwen CUDA source kernels are SM86-qualified; selected device reports compute capability {}",
                device
                    .cuda_cc
                    .map(|(major, minor)| format!("{major}.{minor}"))
                    .unwrap_or_else(|| "unknown".into())
            )));
        }
        crate::gpu::cuda::compiler::validate_environment()?;
        let available = cuda_fit(device, headroom)?;
        let budget = ModelLoadRequest::qwen_cuda_budget()?;
        let ceiling = device
            .ceiling
            .ok_or_else(|| Error::State("CUDA capacity unknown".into()))?;
        if ceiling < budget.device_bytes() {
            return Err(Error::resource(
                "CUDA physical capacity",
                "original-source Qwen device envelope",
                budget.device_bytes(),
                ceiling,
            ));
        }
        // Discovery is not a model-size estimate. Narrow the model envelope
        // with the original budget and let the exact source planner fit it.
        budget.fit_available(available)?;
        Ok(available)
    }
}

fn require_hip(devices: &[devices::Observation]) -> Result<()> {
    #[cfg(not(feature = "hip"))]
    {
        let _ = devices;
        Err(Error::Unsupported(
            "ROCm/HIP backend is not compiled".into(),
        ))
    }
    #[cfg(feature = "hip")]
    {
        observe_selected_hip(devices).map(|_| ())
    }
}

#[cfg(feature = "cuda")]
fn cuda_load(
    aliases: Vec<String>,
    cache: CacheOptions,
    snapshot: String,
    profile: QwenServingProfile,
    cohort_width: Option<usize>,
    available: u64,
) -> Result<ModelLoadRequest> {
    let request = match cohort_width {
        None => ModelLoadRequest::qwen_cuda(aliases, cache, snapshot, profile),
        Some(width) => ModelLoadRequest::qwen_cuda_with_smart_config(
            aliases,
            cache,
            snapshot,
            profile,
            crate::models::SmartConfig::enabled(crate::models::QwenCudaSmartOverrides {
                cohort_width: Some(width),
                ..Default::default()
            }),
        ),
    };
    request.fit_cuda_available(available)
}
#[cfg(not(feature = "cuda"))]
fn cuda_load(
    _: Vec<String>,
    _: CacheOptions,
    _: String,
    _: QwenServingProfile,
    _: Option<usize>,
    _: u64,
) -> Result<ModelLoadRequest> {
    Err(Error::Unsupported("CUDA backend is not compiled".into()))
}

#[cfg(feature = "hip")]
fn hip_load(
    aliases: Vec<String>,
    cache: CacheOptions,
    snapshot: String,
    profile: QwenServingProfile,
    budget: crate::models::HipSourceBudget,
    native: bool,
) -> Result<ModelLoadRequest> {
    Ok(if native {
        ModelLoadRequest::qwen_hip_native(aliases, cache, snapshot, profile, budget)
    } else {
        ModelLoadRequest::qwen_hip(aliases, cache, snapshot, profile, budget)
    })
}
#[cfg(not(feature = "hip"))]
fn hip_load(
    _: Vec<String>,
    _: CacheOptions,
    _: String,
    _: QwenServingProfile,
    _: (),
    _: bool,
) -> Result<ModelLoadRequest> {
    Err(Error::Unsupported(
        "ROCm/HIP backend is not compiled".into(),
    ))
}

#[cfg(feature = "hip")]
fn observe_selected_hip(
    devices: &[devices::Observation],
) -> Result<(crate::gpu::HipDeviceMetadata, String)> {
    if !devices
        .iter()
        .any(|device| device.class == "gpu" && device.vendor == "amd")
    {
        return Err(Error::Unsupported(
            "No AMD GPU in the selected device policy".into(),
        ));
    }
    observe_hip(|pci| {
        let id = format!("pci:{pci}");
        devices
            .iter()
            .any(|device| device.class == "gpu" && device.vendor == "amd" && device.id == id)
    })
}

#[cfg(feature = "hip")]
fn observe_hip(
    selected: impl FnOnce(&str) -> bool,
) -> Result<(crate::gpu::HipDeviceMetadata, String)> {
    if !crate::gpu::hip_runtime_libraries_available() {
        return Err(Error::Unsupported(
            "ROCm/HIP runtime libraries unavailable; check the packaged runtime environment".into(),
        ));
    }
    let observed = crate::gpu::observe_hip_device(Default::default())
        .ok_or_else(|| Error::Unsupported("HIP runtime cannot observe device 0; check driver/device access and runtime compatibility".into()))?;
    let pci = observed
        .physical
        .pci_address
        .and_then(|pci| crate::devices::normalize_pci(&pci.to_string()).ok())
        .filter(|pci| selected(pci))
        .ok_or_else(|| Error::Unsupported("HIP device 0 is outside the selected device policy or its physical identity is unavailable".into()))?;
    Ok((observed, pci))
}

#[cfg(feature = "hip")]
fn hip_budget(
    request: &Request,
    inventory: &devices::Inventory,
    device_mib: Option<usize>,
) -> Result<crate::models::HipSourceBudget> {
    let allowed = crate::devices::allowed(request, inventory)?;
    let (observed, _) = observe_selected_hip(&allowed)?;
    // HIP's own allocator/runtime reports the allocatable pool, including UMA
    // on integrated GPUs. Do not infer capacity from DRM GTT addressability.
    hip_fit(
        &request.headroom,
        observed.total_memory,
        observed.free_memory,
        device_mib,
    )
}

#[cfg(feature = "hip")]
fn hip_fit(
    headroom: &Headroom,
    ceiling: u64,
    available: u64,
    device_mib: Option<usize>,
) -> Result<crate::models::HipSourceBudget> {
    let margin = headroom.bytes(ceiling, true)?;
    let usable = available
        .min(ceiling)
        .checked_sub(margin)
        .ok_or_else(|| Error::Limit("HIP availability is below configured headroom".into()))?;
    let requested = device_mib
        .map(|mib| {
            u64::try_from(mib)
                .ok()
                .and_then(|n| n.checked_mul(1024 * 1024))
                .ok_or_else(|| Error::Limit("device-mib overflow".into()))
        })
        .transpose()?;
    crate::models::HipSourceBudget::from_observation(ceiling, usable, requested)
}
#[cfg(not(feature = "hip"))]
fn hip_budget(_: &Request, _: &devices::Inventory, _: Option<usize>) -> Result<()> {
    Err(Error::Unsupported(
        "ROCm/HIP backend is not compiled".into(),
    ))
}

#[cfg(feature = "hip")]
fn hip_memory(observed: &crate::gpu::HipDeviceMetadata, pci: &str) -> Result<(u64, u64)> {
    // Apply headroom to the same local/driver intersection as HIP preadmission.
    let local = crate::placement::LocalVramObservation::observe(
        &std::path::Path::new("/sys/bus/pci/devices").join(pci),
    );
    local.intersect_driver(
        observed.total_memory,
        observed.free_memory,
        observed.integrated,
    )
}

/// Unscoped window projector, not the native HF context. The physical
/// limit is stable; only provider credit tracks live availability.
#[cfg(all(feature = "hip", feature = "cpu"))]
pub struct HipWindowAdmission {
    pci: String,
    headroom: Headroom,
    physical_limit: u64,
    budget: crate::provider::ProviderMemoryBudget,
    explicit: bool,
}

#[cfg(all(feature = "hip", feature = "cpu"))]
impl HipWindowAdmission {
    const PUBLISHED_POOL_RATIO: u64 = 4;

    pub(crate) fn check_context(context: usize, pool_ratio: u64) -> Result<()> {
        let limit = crate::gpu::HipWindowProjector::pooled_attention_limit(pool_ratio);
        if context == 0 || context as u64 > limit {
            return Err(Error::Limit(format!(
                "Qwen4 ROCm context must be 1..={limit} positions"
            )));
        }
        Ok(())
    }

    fn new(
        pci: String,
        headroom: Headroom,
        ceiling: u64,
        device_mib: Option<usize>,
    ) -> Result<Self> {
        const RUNTIME: usize = 1536 << 20;
        let device = match device_mib {
            Some(mib) => mib
                .checked_mul(1 << 20)
                .ok_or_else(|| Error::Limit("device-mib overflow".into()))?,
            None => usize::try_from(ceiling)
                .map_err(|_| Error::Limit("HIP window device capacity overflow".into()))?,
        };
        // Keep the 512 MiB provider for smaller explicit envelopes. Auto
        // always leaves the full runtime allowance outside provider credit.
        let explicit = device_mib.is_some();
        let minimum = if explicit { 512 << 20 } else { RUNTIME + 1 };
        if device < minimum {
            return Err(Error::resource(
                "HIP memory",
                "window device envelope",
                minimum as u64,
                device as u64,
            ));
        }
        let provider = if explicit {
            device.saturating_sub(RUNTIME).max(minimum)
        } else {
            device - RUNTIME
        };
        Ok(Self {
            pci,
            headroom,
            physical_limit: ceiling,
            budget: crate::provider::ProviderMemoryBudget::new(provider, device as u64)?,
            explicit,
        })
    }

    fn memory(observed: &crate::gpu::HipDeviceMetadata, pci: &str) -> Result<(u64, u64)> {
        if observed.arch_name.split(':').next() != Some("gfx1151") {
            return Err(Error::Unsupported(
                "HIP window projection requires gfx1151".into(),
            ));
        }
        hip_memory(observed, pci)
    }

    pub(super) fn select(
        request: &Request,
        inventory: &devices::Inventory,
        device_mib: Option<usize>,
    ) -> Result<Self> {
        Self::check_context(request.task.context, Self::PUBLISHED_POOL_RATIO)?;
        devices::fresh(inventory)?;
        let (observed, pci) = observe_selected_hip(&devices::allowed(request, inventory)?)?;
        let (ceiling, available) = Self::memory(&observed, &pci)?;
        let admission = Self::new(pci, request.headroom.clone(), ceiling, device_mib)?;
        admission.provider_bytes(ceiling, available)?;
        Ok(admission)
    }

    fn provider_bytes(&self, ceiling: u64, available: u64) -> Result<usize> {
        if ceiling != self.physical_limit {
            return Err(Error::State(
                "HIP physical capacity changed during load".into(),
            ));
        }
        let usable = available
            .min(ceiling)
            .saturating_sub(self.headroom.bytes(ceiling, true)?);
        if self.explicit && self.budget.device_bytes() > usable {
            return Err(Error::resource(
                "HIP memory",
                "window device envelope after headroom",
                self.budget.device_bytes(),
                usable,
            ));
        }
        self.budget.fit_available(usable)
    }

    pub(crate) fn open(self) -> Result<(std::sync::Arc<crate::gpu::ResidentPhysical>, usize)> {
        let (observed, pci) = observe_hip(|pci| pci == self.pci)?;
        let (ceiling, available) = Self::memory(&observed, &pci)?;
        let provider = self.provider_bytes(ceiling, available)?;
        let expected = crate::resource_arbiter::PhysicalDeviceKey::new("pci", &pci)?;
        let physical = crate::gpu::ResidentPhysical::new(
            devices::GpuBackend::Hip.device()?,
            provider,
            self.physical_limit,
        )?;
        if physical.physical_key() != expected {
            return Err(Error::State(
                "HIP identity changed while opening the window provider".into(),
            ));
        }
        let capacity = physical.available_model_capacity()?;
        Ok((physical, capacity))
    }
}

/// Cold selection only. Source preparation can outlive the initial observation.
#[cfg(feature = "hip")]
pub struct HipGgufAdmission {
    pci: String,
    headroom: Headroom,
    physical_limit: u64,
    required_mib: usize,
}

#[cfg(feature = "hip")]
impl HipGgufAdmission {
    pub(crate) fn revalidate(&self) -> Result<u64> {
        let (observed, pci) = observe_hip(|pci| pci == self.pci)?;
        let (ceiling, available) = hip_memory(&observed, &pci)?;
        if ceiling != self.physical_limit {
            return Err(Error::State(
                "HIP physical capacity changed during load".into(),
            ));
        }
        hip_fit(&self.headroom, ceiling, available, Some(self.required_mib))?;
        Ok(ceiling)
    }
}

#[cfg(feature = "hip")]
pub(super) fn hip_gguf_limits(
    request: &Request,
    inventory: &devices::Inventory,
    device_mib: Option<usize>,
) -> Result<(usize, usize, HipGgufAdmission)> {
    devices::fresh(inventory)?;
    let allowed = devices::allowed(request, inventory)?;
    let (observed, pci) = observe_selected_hip(&allowed)?;
    let (ceiling, available) = hip_memory(&observed, &pci)?;
    let (device_mib, provider_mib) =
        gguf_limits(&request.headroom, ceiling, available, device_mib)?;
    let admission = HipGgufAdmission {
        pci,
        headroom: request.headroom.clone(),
        physical_limit: ceiling,
        required_mib: device_mib,
    };
    Ok((device_mib, provider_mib, admission))
}

#[cfg(feature = "hip")]
fn gguf_limits(
    headroom: &Headroom,
    ceiling: u64,
    available: u64,
    requested_mib: Option<usize>,
) -> Result<(usize, usize)> {
    const MIB: usize = 1024 * 1024;
    let budget = hip_fit(headroom, ceiling, available, requested_mib)?;
    // The profile is this load's envelope. Only the observed physical
    // ceiling is registered with the process arbiter, never a per-load cap.
    let provider_mib = budget.model_device_bytes() / MIB;
    if provider_mib < 256 {
        return Err(Error::Limit(
            "ROCm GGUF requires at least 256 MiB after the HIP context allowance".into(),
        ));
    }
    Ok((budget.total_device_bytes() / MIB, provider_mib))
}

#[cfg(all(test, feature = "hip"))]
mod tests {
    use super::*;

    #[cfg(feature = "cpu")]
    #[test]
    fn window_provider_tracks_live_room_inside_a_stable_limit() {
        let ceiling = 48 << 30;
        let admission =
            |mib| HipWindowAdmission::new(String::new(), Headroom::Bytes(2 << 30), ceiling, mib);
        let auto = admission(None).unwrap();
        assert_eq!(auto.budget.device_bytes(), ceiling);
        assert_eq!(auto.provider_bytes(ceiling, 26 << 30).unwrap(), 23040 << 20);
        assert_eq!(auto.provider_bytes(ceiling, 4 << 30).unwrap(), 512 << 20);
        assert!(auto.provider_bytes(ceiling, 3584 << 20).is_err());
        let capped = admission(Some(4096)).unwrap();
        assert_eq!(capped.budget.device_bytes(), 4 << 30);
        assert_eq!(capped.physical_limit, auto.physical_limit);
        assert!(capped.provider_bytes(ceiling - 1, 26 << 30).is_err());
        assert_eq!(
            capped.provider_bytes(ceiling, 26 << 30).unwrap(),
            2560 << 20
        );
        assert!(matches!(
            capped.provider_bytes(ceiling, (6 << 30) - 1),
            Err(Error::Resource(_))
        ));
        assert_eq!(
            admission(Some(512)).unwrap().budget.provider_bytes(),
            512 << 20
        );
        assert!(admission(Some(511)).is_err());
        assert!(admission(Some(usize::MAX)).is_err());
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn window_context_respects_the_pool_ratio() {
        let ratio = HipWindowAdmission::PUBLISHED_POOL_RATIO;
        assert!(HipWindowAdmission::check_context(0, ratio).is_err());
        HipWindowAdmission::check_context(32_768, ratio).unwrap();
        assert!(HipWindowAdmission::check_context(32_769, ratio).is_err());
        assert!(HipWindowAdmission::check_context(16_385, 2).is_err());
        assert!(HipWindowAdmission::check_context(32_769, 8).is_err());
    }

    #[test]
    fn gguf_preserves_operator_cap_and_refuses_short_live_fit() {
        let margin = Headroom::Bytes(2 << 30);
        let ceiling = 48 << 30;
        let available = 26 << 30;
        assert_eq!(
            gguf_limits(&margin, ceiling, available, None).unwrap(),
            (24576, 20480)
        );
        assert_eq!(
            gguf_limits(&margin, ceiling, available, Some(24576)).unwrap(),
            (24576, 20480)
        );
        assert_eq!(
            gguf_limits(&margin, 96 << 30, 90 << 30, Some(81920)).unwrap(),
            (81920, 77824)
        );
        assert!(matches!(
            gguf_limits(&margin, ceiling, available - 1, Some(24576)),
            Err(Error::Resource(_))
        ));
    }
}
