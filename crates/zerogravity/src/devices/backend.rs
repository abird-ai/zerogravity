//! Explicit backend selection; inspection/construction does not probe hardware.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBackend {
    VulkanAmd,
    VulkanNvidia,
    Cuda,
    Hip,
}

/// A local native loader observation, not a physical execution qualification.
#[derive(Clone, Debug, serde::Serialize)]
pub struct RuntimeComponent {
    pub name: &'static str,
    pub available: bool,
    pub diagnostic: Option<String>,
}
#[cfg(any(feature = "cuda", feature = "hip", feature = "vulkan"))]
impl RuntimeComponent {
    fn new(name: &'static str, diagnostic: Option<String>) -> Self {
        Self {
            name,
            available: diagnostic.is_none(),
            diagnostic,
        }
    }
}

impl GpuBackend {
    pub fn command(self) -> &'static str {
        match self {
            Self::VulkanAmd => "run-vulkan-amd",
            Self::VulkanNvidia => "run-vulkan-nvidia",
            Self::Cuda => "run-cuda",
            Self::Hip => "run-rocm",
        }
    }

    pub fn feature(self) -> &'static str {
        match self {
            Self::VulkanAmd | Self::VulkanNvidia => "vulkan",
            Self::Cuda => "cuda",
            Self::Hip => "hip",
        }
    }

    pub fn compiled(self) -> bool {
        match self {
            Self::VulkanAmd | Self::VulkanNvidia => cfg!(feature = "vulkan"),
            Self::Cuda => cfg!(feature = "cuda"),
            Self::Hip => cfg!(feature = "hip"),
        }
    }

    /// Can the original backend loader open its runtime libraries?
    /// No explicit device initialization, client, context or model. None
    /// means no compiled probe; success is not a physical binding or ABI,
    /// compiler/provider or execution qualification.
    pub fn runtime_libraries(self) -> Option<bool> {
        let components = self.runtime_components();
        (!components.is_empty()).then(|| components.iter().all(|(_, available)| *available))
    }

    /// Named loader observations, kept separate from device and model qualification.
    pub fn runtime_components(self) -> Vec<(&'static str, bool)> {
        self.runtime_component_diagnostics()
            .into_iter()
            .map(|component| (component.name, component.available))
            .collect()
    }

    /// Preserves the original loader's failure, including incompatible glibc
    /// or other transitive ABI dependencies.
    pub fn runtime_component_diagnostics(self) -> Vec<RuntimeComponent> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda => vec![
                RuntimeComponent::new("CUDA driver", crate::gpu::cuda_driver_error()),
                RuntimeComponent::new("NVRTC", crate::gpu::cuda_nvrtc_error()),
            ],
            #[cfg(feature = "hip")]
            Self::Hip => {
                let components = vec![RuntimeComponent::new(
                    "HIP runtime + RTC",
                    crate::gpu::hip_runtime_error(),
                )];
                #[cfg(target_os = "linux")]
                let components = components
                    .into_iter()
                    .chain([RuntimeComponent::new(
                        "rocBLAS",
                        crate::gpu::rocblas_loader_error(),
                    )])
                    .collect();
                components
            }
            #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
            Self::VulkanAmd | Self::VulkanNvidia => vec![RuntimeComponent::new(
                "Vulkan loader",
                crate::gpu::vulkan_loader_error(),
            )],
            #[allow(unreachable_patterns)]
            _ => Vec::new(),
        }
    }

    #[cfg(all(
        feature = "model-qwen35",
        feature = "text",
        any(feature = "vulkan", feature = "cuda", feature = "hip")
    ))]
    pub fn device(self) -> crate::Result<crate::gpu::Device> {
        use crate::gpu::Device;
        let device = match self {
            #[cfg(feature = "vulkan")]
            Self::VulkanAmd => Device::vulkan(crate::gpu::WgpuDeviceKind::IntegratedGpu(0)),
            #[cfg(feature = "vulkan")]
            Self::VulkanNvidia => Device::vulkan(crate::gpu::WgpuDeviceKind::DiscreteGpu(0)),
            #[cfg(feature = "cuda")]
            Self::Cuda => Device::cuda(0),
            #[cfg(feature = "hip")]
            Self::Hip => Device::rocm(0),
            #[cfg(not(all(feature = "vulkan", feature = "cuda", feature = "hip")))]
            _ => return Err(self.unavailable()),
        };
        device.map_err(|error| {
            crate::Error::Unsupported(format!("{} device unavailable: {error}", self.command(),))
        })
    }

    pub fn unavailable(self) -> crate::Error {
        crate::Error::Unsupported(format!(
            "{} requires compiled features {}, model-qwen35 and text",
            self.command(),
            self.feature(),
        ))
    }
}
