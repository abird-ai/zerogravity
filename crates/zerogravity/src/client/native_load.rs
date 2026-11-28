use super::*;

pub(super) fn native_aliases(request: &ModelLoadRequest) -> Vec<String> {
    match request {
        #[cfg(all(feature = "cpu", feature = "model-qwen35", feature = "text"))]
        ModelLoadRequest::CpuPlanned(plan) => vec![plan.model_alias().to_owned()],
        ModelLoadRequest::CpuText { declared, .. } => {
            declared.iter().map(|(alias, _)| alias.clone()).collect()
        }
        #[cfg(feature = "serve")]
        ModelLoadRequest::ServingText { declared, .. } => {
            declared.iter().map(|(alias, _)| alias.clone()).collect()
        }
        #[cfg(all(
            feature = "text",
            any(feature = "vulkan", feature = "cuda", feature = "hip")
        ))]
        ModelLoadRequest::GpuText { declared, .. } => {
            declared.iter().map(|(alias, _)| alias.clone()).collect()
        }
        #[cfg(all(feature = "model-qwen35", feature = "cuda", target_os = "linux"))]
        ModelLoadRequest::QwenCuda { aliases, .. }
        | ModelLoadRequest::QwenCudaWithStatePolicy { aliases, .. }
        | ModelLoadRequest::QwenCudaWithSmartConfig { aliases, .. } => aliases.clone(),
        #[cfg(all(feature = "model-qwen35", feature = "hip", target_os = "linux"))]
        ModelLoadRequest::QwenHip { aliases, .. }
        | ModelLoadRequest::QwenHipWithBudget { aliases, .. }
        | ModelLoadRequest::QwenHipNative { aliases, .. } => aliases.clone(),
    }
}
