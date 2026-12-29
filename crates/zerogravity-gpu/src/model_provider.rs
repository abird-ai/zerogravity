//! Ordinary resident whole-model preparation, with original physical ownership.
use crate::{ResidentModel, backend::Provider};
use cubecl::Device;
use std::sync::Arc;
#[cfg(all(feature = "hip-source", target_os = "linux"))]
use zerogravity_artifacts::source_weights::VerifiedTensorSource;
use zerogravity_core::{
    Result,
    model::ModelProgram,
    provider::{ExecutionMode, RegionExecutionProvider, SelectedMode},
};

/// Selection is cold; construction grants no source, kernel, placement or
/// allocation permission. The original loader performs all those checks.
pub struct ResidentModelProvider {
    device: Device,
    provider: Provider,
    provider_cap: usize,
    device_cap: u64,
    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    gguf_windows: Option<VerifiedTensorSource>,
}
impl ResidentModelProvider {
    pub fn new(device: Device, provider_cap: usize, device_cap: u64) -> Result<Self> {
        Ok(Self {
            provider: Provider::selected(&device)?,
            device,
            provider_cap,
            device_cap,
            #[cfg(all(feature = "hip-source", target_os = "linux"))]
            gguf_windows: None,
        })
    }

    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    pub fn with_gguf_windows(mut self, windows: VerifiedTensorSource) -> Self {
        self.gguf_windows = Some(windows);
        self
    }
}
impl RegionExecutionProvider for ResidentModelProvider {
    type Executable = Arc<ResidentModel>;
    fn selected(&self) -> SelectedMode {
        SelectedMode {
            provider: self.provider.kind(),
            mode: ExecutionMode::Native,
        }
    }
    async fn prepare(&self, program: ModelProgram) -> Result<Self::Executable> {
        let (source, plan) = program.into_parts();
        #[cfg(all(feature = "hip-source", target_os = "linux"))]
        if let Some(windows) = &self.gguf_windows {
            return ResidentModel::load_windowed_gguf(
                self.device.clone(),
                source,
                windows,
                plan,
                self.provider_cap,
                self.device_cap,
            )
            .await;
        }
        ResidentModel::load(
            self.device.clone(),
            source,
            plan,
            self.provider_cap,
            self.device_cap,
        )
        .await
    }
}

#[cfg(all(
    target_os = "linux",
    any(feature = "cuda-cublas", all(feature = "hip-source", feature = "hip"))
))]
mod text;
#[cfg(all(
    target_os = "linux",
    any(feature = "cuda-cublas", all(feature = "hip-source", feature = "hip"))
))]
pub use text::{ResidentTextPolicy, ResidentTextProvider};
