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
    pub(super) flashinfer: Option<cubecl::cuda::FlashInferLibrary>,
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
                    _geometry.validate()?;
                    cubecl::cuda::Bf16FlashInferDecode::new(
                        cubecl::cuda::FlashInferDecodeKind::Sm86MmaV3,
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
        if self.fa2.is_some() && _profile != NumericalProfile::CudaSm86Bf16ReferenceV1 {
            return Err(Error::Unsupported(format!(
                "{FA2}: {_profile:?}: FA2 prefill not qualified for this profile"
            )));
        }
        #[cfg(feature = "cuda-flashinfer")]
        if self.flashinfer.is_some() && _profile != NumericalProfile::CudaSm86Bf16ReferenceV1 {
            return Err(Error::Unsupported(format!(
                "{FLASHINFER}: {_profile:?}: SM86 MMA decode requires the SM86 BF16 reference profile"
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
        // SAFETY: these absolute paths are trusted process configuration, never request input.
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
                    unsafe {
                        cubecl::cuda::FlashInferLibrary::prepare(
                            path,
                            _service.pinned_cuda_queue()?,
                            *op,
                        )
                    }
                    .map_err(|e| Error::Unsupported(format!("{FLASHINFER}: {e}")))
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
        let relative = || Some(PathBuf::from("bridge.so"));
        assert!(CudaAttentionPlan::from_paths(512, g, relative(), None).is_err());
        assert!(CudaAttentionPlan::from_paths(512, g, None, relative()).is_err());
    }

    #[cfg(feature = "cuda-flashinfer")]
    #[test]
    fn explicit_decode_selects_only_zero_scratch_mma_v3_on_the_exact_profile() {
        use cubecl::cuda::FlashInferDecodeKind;
        let g = Geometry {
            query_heads: 12,
            kv_heads: 3,
            ..Geometry::qwen35_2b()
        };
        let decode = |cap, geometry| {
            CudaAttentionPlan::from_paths(
                cap,
                geometry,
                None,
                Some(PathBuf::from("/configured/provider.so")),
            )
        };
        for capacity in [1, 512, 32768] {
            let plan = decode(capacity, g).unwrap();
            assert_eq!(
                plan.flashinfer.as_ref().unwrap().1.kind(),
                FlashInferDecodeKind::Sm86MmaV3
            );
            assert!(matches!(
                plan.clone()
                    .for_profile(NumericalProfile::TorchCpuAvx2Bf16MixedV1),
                Err(Error::Unsupported(_))
            ));
            assert_eq!(
                plan.for_profile(NumericalProfile::CudaSm86Bf16ReferenceV1)
                    .unwrap()
                    .workspace_bytes(),
                0
            );
        }
        assert!(decode(0, g).is_err());
        // Valid SIMT groups must not silently select SIMT (or builtin) for this profile.
        assert!(
            decode(
                512,
                Geometry {
                    query_heads: 9,
                    ..g
                }
            )
            .is_err()
        );
        assert!(
            decode(
                512,
                Geometry {
                    head_width: 128,
                    ..g
                }
            )
            .is_err()
        );
    }

    #[cfg(feature = "cuda-flashinfer")]
    #[test]
    fn mma_padded_index_bound_and_simt_workspace_remain_distinct() {
        use cubecl::cuda::{
            Bf16FlashInferDecode,
            FlashInferDecodeKind::{SimtV2, Sm86MmaV3},
        };
        let make = |kind, cap, q, kv| Bf16FlashInferDecode::new(kind, cap, q, kv, SCALE);
        // MMA grid.z counts KV heads; the SIMT merge grid.y counts Q heads.
        let limit = u16::MAX as usize;
        assert!(make(Sm86MmaV3, 1, 4 * limit, limit).is_ok());
        assert!(make(Sm86MmaV3, 1, 4 * (limit + 1), limit + 1).is_err());
        assert!(make(SimtV2, 1, 4 * limit, limit).is_err());
        // Last safe 64-key padded tile on the exact u32 NHD element boundary.
        let max = u32::MAX as usize / 256 / 3 - 64;
        assert_eq!(make(Sm86MmaV3, max, 12, 3).unwrap().scratch_bytes(), 0);
        assert!(make(Sm86MmaV3, max + 1, 12, 3).is_err());
        assert!(make(Sm86MmaV3, usize::MAX, 12, 3).is_err());
        assert!(make(Sm86MmaV3, 512, 12, 0).is_err());
        assert!(make(Sm86MmaV3, 512, 0, 3).is_err());
        assert!(make(Sm86MmaV3, 512, 9, 3).is_err());
        assert_eq!(make(SimtV2, 256, 9, 3).unwrap().scratch_bytes(), 16);
        assert_eq!(
            make(SimtV2, 512, 12, 3).unwrap().scratch_bytes(),
            2 * 12 * (256 * 2 + 4)
        );
    }

    #[cfg(all(feature = "cuda-flash-attn", feature = "cuda-flashinfer"))]
    #[test]
    fn combined_providers_price_only_fa2_prefill_workspace() {
        let g = Geometry {
            query_heads: 12,
            kv_heads: 3,
            ..Geometry::qwen35_2b()
        };
        let exact = NumericalProfile::CudaSm86Bf16ReferenceV1;
        let path = || Some(PathBuf::from("/configured/provider.so"));
        let lse = MAX_ROWS * g.query_heads * size_of::<f32>();
        let short = CudaAttentionPlan::from_paths(1, g, path(), None).unwrap();
        assert_eq!(short.workspace_bytes(), g.query_heads * size_of::<f32>());
        for fi in [None, path()] {
            let plan = CudaAttentionPlan::from_paths(512, g, path(), fi).unwrap();
            assert!(matches!(
                plan.clone()
                    .for_profile(NumericalProfile::TorchCpuAvx2Bf16MixedV1),
                Err(Error::Unsupported(_))
            ));
            assert_eq!(plan.for_profile(exact).unwrap().workspace_bytes(), lse);
        }
        assert!(
            CudaAttentionPlan::from_paths(512, Geometry { kv_heads: 5, ..g }, path(), None)
                .is_err()
        );
    }
}
