//! Cold, phase-specific provider selection. Pricing never opens a library or creates a context.

#[cfg(any(feature = "cuda-flash-attn", feature = "cuda-flashinfer"))]
use super::attention::SCALE;
#[cfg(feature = "cuda-flash-attn")]
use super::layout::MAX_ROWS;
use crate::{cuda::text_forward::Geometry, resident_leases::ResidentService};
use std::path::PathBuf;
use zerogravity_core::{
    Error, Result, accelerator::program::ForwardPlan, numerics::NumericalProfile,
};

const FA2: &str = "ZEROGRAVITY_FLASH_ATTN_LIBRARY";
const FLASHINFER: &str = "ZEROGRAVITY_FLASHINFER_LIBRARY";

#[derive(Clone)]
pub(super) struct CudaAttentionPlan {
    #[cfg(feature = "cuda-flash-attn")]
    fa2: Option<(PathBuf, usize)>,
    #[cfg(feature = "cuda-flashinfer")]
    flashinfer: Option<(PathBuf, cubecl::cuda::Bf16FlashInferDecode)>,
}

pub(super) struct CheckedAttentionLibraries {
    #[cfg(feature = "cuda-flash-attn")]
    pub(super) fa2: Option<(cubecl::cuda::FlashAttentionLibrary, usize)>,
    #[cfg(feature = "cuda-flashinfer")]
    pub(super) flashinfer: Option<(cubecl::cuda::FlashInferLibrary, usize)>,
}

impl CudaAttentionPlan {
    pub(super) fn configured(plan: &ForwardPlan, geometry: Geometry) -> Result<Self> {
        Self::from_paths(
            plan.prefix_capacity(),
            geometry,
            std::env::var_os(FA2).map(PathBuf::from),
            std::env::var_os(FLASHINFER).map(PathBuf::from),
        )?
        .for_profile(plan.numerical_profile())
    }

    #[cfg(all(
        feature = "cuda-native-qualification",
        feature = "cuda-flash-attn",
        target_os = "linux"
    ))]
    pub(super) fn fa2_candidate(
        plan: &ForwardPlan,
        geometry: Geometry,
        path: &std::path::Path,
    ) -> Result<Self> {
        if plan.numerical_profile() != NumericalProfile::CudaSm86Bf16ReferenceV1 {
            return Err(Error::Unsupported(
                "FA2 candidate requires the CUDA SM86 reference profile".into(),
            ));
        }
        for key in [FA2, FLASHINFER] {
            if std::env::var_os(key).is_some() {
                return Err(Error::Unsupported(format!(
                    "{key}: unset for explicit FA2 qualification"
                )));
            }
        }
        Self::from_paths(
            plan.prefix_capacity(),
            geometry,
            Some(path.to_owned()),
            None,
        )
    }

    fn from_paths(
        _capacity: usize,
        _geometry: Geometry,
        fa2: Option<PathBuf>,
        flashinfer: Option<PathBuf>,
    ) -> Result<Self> {
        for (key, enabled, path) in [
            (FA2, cfg!(feature = "cuda-flash-attn"), &fa2),
            (FLASHINFER, cfg!(feature = "cuda-flashinfer"), &flashinfer),
        ] {
            if let Some(path) = path {
                if !enabled {
                    return Err(Error::Unsupported(format!("{key}: loader not compiled")));
                }
                if !path.is_absolute() {
                    return Err(Error::Unsupported(format!(
                        "{key}: expected an absolute library path"
                    )));
                }
            }
        }
        Ok(Self {
            #[cfg(feature = "cuda-flash-attn")]
            fa2: fa2
                .map(|path| {
                    // Largest query tile at the longest admitted KV prefix.
                    let rows = MAX_ROWS.min(_capacity);
                    cubecl::cuda::Bf16FlashAttention::new(
                        rows,
                        _capacity - rows,
                        _capacity,
                        _geometry.query_heads,
                        _geometry.kv_heads,
                        SCALE,
                    )
                    .map_err(|e| Error::Unsupported(format!("FlashAttention geometry: {e}")))?;
                    let lse = rows * _geometry.query_heads * size_of::<f32>();
                    Ok::<_, Error>((path, lse))
                })
                .transpose()?,
            #[cfg(feature = "cuda-flashinfer")]
            flashinfer: flashinfer
                .map(|path| {
                    cubecl::cuda::Bf16FlashInferDecode::new(
                        1,
                        _capacity,
                        _geometry.query_heads,
                        _geometry.kv_heads,
                        SCALE,
                    )
                    .map(|operation| (path, operation))
                    .map_err(|e| Error::Unsupported(format!("FlashInfer geometry: {e}")))
                })
                .transpose()?,
        })
    }

    // Device compatibility and finite-output parity alone do not qualify a numerical profile.
    fn for_profile(self, _profile: NumericalProfile) -> Result<Self> {
        #[cfg(feature = "cuda-flash-attn")]
        if self.fa2.is_some() {
            let reason = match _profile {
                NumericalProfile::CudaSm86Bf16ReferenceV1 => {
                    "FA2 prefill not qualified for exact reference arithmetic"
                }
                _ => "FA2 not qualified for this profile",
            };
            return Err(Error::Unsupported(format!("{FA2}: {_profile:?}: {reason}")));
        }
        #[cfg(feature = "cuda-flashinfer")]
        if self.flashinfer.is_some() {
            let reason = match _profile {
                NumericalProfile::CudaSm86Bf16ReferenceV1 => {
                    "FlashInfer decode differs from reference BF16 softmax-weight rounding"
                }
                _ => "FlashInfer not qualified for this profile",
            };
            return Err(Error::Unsupported(format!(
                "{FLASHINFER}: {_profile:?}: {reason}"
            )));
        }
        Ok(self)
    }

    pub(super) fn workspace_bytes(&self) -> usize {
        [
            0usize,
            #[cfg(feature = "cuda-flash-attn")]
            self.fa2.as_ref().map_or(0, |(_, bytes)| *bytes),
            #[cfg(feature = "cuda-flashinfer")]
            self.flashinfer
                .as_ref()
                .map_or(0, |(_, op)| op.scratch_bytes()),
        ]
        .into_iter()
        .sum()
    }

    pub(super) fn check(&self, _service: &ResidentService) -> Result<CheckedAttentionLibraries> {
        // SAFETY: paths come from trusted process config or the explicit unsafe qualification API.
        // The operator trusts the providers, their dependencies, initializers and versioned ABIs.
        Ok(CheckedAttentionLibraries {
            #[cfg(feature = "cuda-flash-attn")]
            fa2: self
                .fa2
                .as_ref()
                .map(|(path, bytes)| {
                    let library = unsafe { cubecl::cuda::FlashAttentionLibrary::load(path) }
                        .map_err(|e| Error::Unsupported(format!("{FA2}: {e}")))?;
                    library
                        .check_compatible(_service.pinned_cuda_queue()?)
                        .map_err(|e| Error::Unsupported(format!("{FA2}: {e}")))?;
                    Ok::<_, Error>((library, *bytes))
                })
                .transpose()?,
            #[cfg(feature = "cuda-flashinfer")]
            flashinfer: self
                .flashinfer
                .as_ref()
                .map(|(path, op)| {
                    let library = unsafe { cubecl::cuda::FlashInferLibrary::load(path) }
                        .map_err(|e| Error::Unsupported(format!("{FLASHINFER}: {e}")))?;
                    library
                        .check_compatible(_service.pinned_cuda_queue()?, *op)
                        .map_err(|e| Error::Unsupported(format!("{FLASHINFER}: {e}")))?;
                    Ok::<_, Error>((library, op.scratch_bytes()))
                })
                .transpose()?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omitted_providers_cost_nothing_and_explicit_relative_path_is_refused() {
        let g = Geometry::qwen35_08();
        assert_eq!(
            CudaAttentionPlan::from_paths(512, g, None, None)
                .unwrap()
                .for_profile(NumericalProfile::CudaSm86Bf16ReferenceV1)
                .unwrap()
                .workspace_bytes(),
            0
        );
        assert!(CudaAttentionPlan::from_paths(512, g, None, Some("bridge.so".into())).is_err());
    }

    #[cfg(all(feature = "cuda-flash-attn", feature = "cuda-flashinfer"))]
    #[test]
    fn adapter_workspace_is_phase_specific_but_exact_profile_refuses_both() {
        let g = Geometry::qwen35_2b();
        let adapters = |fa2, fi| CudaAttentionPlan::from_paths(512, g, fa2, fi).unwrap();
        let path = || Some(PathBuf::from("/configured/provider.so"));
        let lse = MAX_ROWS * g.query_heads * size_of::<f32>();
        let short = CudaAttentionPlan::from_paths(1, g, path(), None).unwrap();
        assert_eq!(short.workspace_bytes(), g.query_heads * size_of::<f32>());
        // Two 256-token chunks, each with BF16 heads and one F32 LSE per head.
        let decode = 2 * g.query_heads * (g.head_width * 2 + 4);
        for (fa2, fi, bytes) in [
            (path(), None, lse),
            (None, path(), decode),
            (path(), path(), lse + decode),
        ] {
            let plan = adapters(fa2, fi);
            assert_eq!(plan.workspace_bytes(), bytes);
            assert!(matches!(
                plan.for_profile(NumericalProfile::CudaSm86Bf16ReferenceV1),
                Err(Error::Unsupported(_))
            ));
        }
    }
}
