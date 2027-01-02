use super::*;
fn check_cuda_toolkit(path: &Path) -> Result<(), ServiceError> {
    for header in ["include/cuda_runtime.h", "include/cuda_fp16.h"] {
        if !path.join(header).is_file() {
            return Err(ServiceError::new(
                503,
                "cuda_toolkit_missing",
                format!("CUDA_PATH={} does not contain {header}", path.display()),
            ));
        }
    }
    if ![
        path.join("include/cccl/cuda/std"),
        path.join("include/cuda/std"),
    ]
    .iter()
    .any(|p| p.is_dir())
    {
        return Err(ServiceError::new(
            503,
            "cuda_cccl_missing",
            format!(
                "CUDA_PATH={} has no CUDA CCCL device headers",
                path.display()
            ),
        ));
    }
    Ok(())
}
pub(crate) fn preflight_cuda_toolkit(backend: GpuBackend) -> Result<(), ServiceError> {
    if backend != GpuBackend::Cuda {
        return Ok(());
    }
    let installed = std::env::var_os("CUDA_PATH")
        .map(PathBuf::from)
        .or_else(|| {
            ["/usr/local/cuda", "/opt/cuda"]
                .into_iter()
                .map(PathBuf::from)
                .find(|p| p.is_dir())
        })
        .or_else(|| {
            Path::new("/usr/bin/nvcc")
                .exists()
                .then(|| PathBuf::from("/usr"))
        })
        .ok_or_else(|| {
            ServiceError::new(
                503,
                "cuda_toolkit_missing",
                "CUDA NVRTC requires CUDA_PATH pointing to toolkit include headers",
            )
        })?;
    check_cuda_toolkit(&installed)
}

pub(crate) fn validate_profile(
    backend: GpuBackend,
    profile: &GpuProfile,
) -> Result<(), ServiceError> {
    let max_mib = if backend == GpuBackend::Hip {
        isize::MAX as usize >> 20 // physical admission checks the actual device
    } else {
        65536
    };
    let context_ok = profile.context == GPU_CAPACITY
        || (backend == GpuBackend::Hip && crate::gpu::hip_gguf_context(profile.context));
    if profile.workers != 1
        || !(1..=MAX_ACTIVE).contains(&profile.active)
        || !context_ok
        || !(1..=profile.context).contains(&profile.output)
        || !(256..=max_mib).contains(&profile.provider_mib)
        || !(256..=max_mib).contains(&profile.device_mib)
        || profile.provider_mib > profile.device_mib
    {
        return Err(ServiceError::new(
            400,
            "invalid_gpu_profile",
            "GPU serve requires workers=1, context=512 (ROCm: 512..32768 by 256), active=1..8, \
                 output=1..context, 256 MiB <= provider <= device within backend limits",
        ));
    }
    let width = profile.cohort_width;
    let fused = backend == GpuBackend::Cuda
        || (backend == GpuBackend::Hip && cfg!(all(feature = "hip", target_os = "linux")));
    if width != 0 && (!fused || !matches!(width, 2 | 4 | 8) || profile.active < width) {
        return Err(ServiceError::new(
            400,
            "unsupported_batch_mode",
            "fused GGUF serving requires CUDA or Linux ROCm, rows=2/4/8 and active>=rows",
        ));
    }
    Ok(())
}
pub fn load_gpu_router(
    declared: Vec<(String, PathBuf)>,
    backend: GpuBackend,
    profile: GpuProfile,
) -> Result<Router, ServiceError> {
    load_gpu_router_declared(local::SourceDeclarations::Paths(declared), backend, profile)
}
pub(crate) fn load_gpu_router_declared(
    declared: local::SourceDeclarations<'_>,
    backend: GpuBackend,
    profile: GpuProfile,
) -> Result<Router, ServiceError> {
    load_gpu_router_checked(declared, backend, profile, || {
        Ok((profile.device_mib as u64) << 20)
    })
}

pub(crate) fn load_gpu_router_checked(
    declared: local::SourceDeclarations<'_>,
    backend: GpuBackend,
    profile: GpuProfile,
    physical_limit: impl Fn() -> crate::Result<u64>,
) -> Result<Router, ServiceError> {
    let GpuProfile {
        context,
        provider_mib,
        cohort_width,
        host_mib,
        max_pending,
        ..
    } = profile;
    if !(256..=1_048_576).contains(&host_mib) {
        return Err(ServiceError::new(
            400,
            "invalid_host_budget",
            "host-mib must be 256..=1048576",
        ));
    }
    if max_pending == Some(0) {
        return Err(ServiceError::new(
            400,
            "invalid_config",
            "max-pending-requests must be a positive count or none",
        ));
    }
    validate_profile(backend, &profile)?;
    if !backend.compiled() {
        return Err(ServiceError::new(
            400,
            "backend_not_compiled",
            "selected GPU backend was not compiled into this library",
        ));
    }
    preflight_cuda_toolkit(backend)?;
    let declared = declared.resolve()?;
    // CPU fallback is forbidden: unlinked or absent provider must refuse
    // before a resident model is constructed or HTTP announces readiness.
    let provider_cap = provider_mib
        .checked_mul(1024 * 1024)
        .ok_or_else(|| ServiceError::new(400, "provider_budget", "GPU provider cap overflow"))?;
    // The host ledger exists before any source is parsed so the
    // process-global tokenizer bootstrap, the retained inventory and the
    // cold constructor are admitted ahead of the work they price.
    let host = ServingHost::new(host_mib)?;
    // No whole-weight materialization on cached HIP: conversion and bounce stay charged.
    let materialize_limit = (backend == GpuBackend::Hip).then_some(0);
    let models = declared.prepare(|alias, selected, target, group| {
        let local::GgufModel {
            weights: source,
            tokenizer,
            max_token_bytes,
        } = local::load(alias, selected, &host, target, context, materialize_limit)?;
        let hidden_width =
            usize::try_from(source.model().geometry().hidden_size).map_err(|_| {
                ServiceError::new(400, "source_hidden", "invalid Qwen source hidden width")
            })?;
        let vocabulary_size = source.model().geometry().vocab_size;
        let source_identity = source.model().source_identity();
        let cache_snapshot = source.cache_snapshot().map(str::to_owned);
        let source_host_reserved_bytes = source
            .host_reserved_bytes()
            .map_err(ServiceError::inference)?;

        #[cfg(all(feature = "hip", feature = "cache", target_os = "linux"))]
        let windows = source.model().gguf_windows().cloned();
        let program = crate::models::ModelProgram::record(
            source,
            crate::models::ProgramRequest {
                task: crate::task::TaskKind::Language,
                context,
                logits: true,
                observations: true,
            },
        )
        .map_err(ServiceError::inference)?;
        let device = backend.device().map_err(ServiceError::inference)?;
        let device_cap = physical_limit().map_err(ServiceError::inference)?;
        let provider = crate::gpu::ResidentModelProvider::new(device, provider_cap, device_cap)
            .map_err(ServiceError::inference)?;
        #[cfg(all(feature = "hip", feature = "cache", target_os = "linux"))]
        let provider = match (backend, windows) {
            (GpuBackend::Hip, Some(windows)) => provider.with_gguf_windows(windows),
            _ => provider,
        };
        let resident = block_on(crate::models::prepare_executable(program, &provider))
            .map_err(ServiceError::inference)?
            .into_prepared();
        if backend == GpuBackend::Hip && cohort_width != 0 && !resident.supports_packed_cohort() {
            block_on(resident.shutdown_tensor_source()).map_err(ServiceError::inference)?;
            return Err(ServiceError::new(
                400,
                "unsupported_batch_mode",
                format!("{alias}: prepared ROCm GGUF lacks packed decode for width {cohort_width}"),
            ));
        }
        let execution =
            block_on(resident.tensor_source_description()).map_err(ServiceError::inference)?;
        let metadata = adapter_metadata::<Model>(&host, alias, "gpu-model-adapter")?;
        Ok(Arc::new(Model {
            prompt_rows: resident
                .prompt_tile_rows()
                .unwrap_or(32)
                .clamp(32, prompt_limit(backend, profile.active)),
            resident: Mutex::new(Some(resident)),
            source: source_identity,
            execution,
            source_host_reserved_bytes: Some(source_host_reserved_bytes),
            cache_snapshot,
            tokenizer,
            group,
            context,
            hidden_width,
            vocabulary_size,
            backend,
            cohort_width,
            max_token_bytes,
            readers: Arc::new(AtomicUsize::new(0)),
            _metadata: metadata,
        }))
    })?;
    start(models, backend, profile, host)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn absent_backend_refuses_before_tokenizer_source_or_device_lookup() {
        let Some(backend) = [GpuBackend::Cuda, GpuBackend::Hip, GpuBackend::VulkanAmd]
            .into_iter()
            .find(|b| !b.compiled())
        else {
            return;
        };
        let profile = GpuProfile {
            workers: 1,
            active: 1,
            context: 512,
            output: 1,
            provider_mib: 256,
            device_mib: 256,
            cohort_width: 0,
            host_mib: 256,
            max_pending: Some(1),
        };
        let error = load_gpu_router(
            vec![("not-opened".into(), PathBuf::from("/source-not-opened"))],
            backend,
            profile,
        )
        .err()
        .expect("absent backend must refuse");
        assert_eq!(error.code, "backend_not_compiled");
    }

    #[test]
    fn final_source_reader_retains_original_counter_and_its_admission() {
        let _serial = crate::builtins::text::tokenizer_tests::CHANNEL_TESTS
            .lock()
            .unwrap();
        let host = ServingHost::new(256).unwrap();
        let baseline = host.snapshot().unwrap();
        let metadata = adapter_metadata::<Model>(&host, "reader-test", "adapter").unwrap();
        let readers = Arc::new(AtomicUsize::new(0));
        let weak_counter = Arc::downgrade(&readers);
        let weak_charge = Arc::downgrade(&metadata);
        let last = SourceReaders::enter(&readers, &metadata);
        let reserved = host.snapshot().unwrap();
        drop((readers, metadata));
        assert_eq!(weak_counter.upgrade().unwrap().load(Ordering::Acquire), 1);
        assert!(weak_charge.upgrade().is_some());
        assert_eq!(host.snapshot().unwrap(), reserved);
        drop(last);
        assert!(weak_counter.upgrade().is_none());
        assert!(weak_charge.upgrade().is_none());
        assert_eq!(host.snapshot().unwrap(), baseline);
    }

    #[test]
    fn cuda_requires_runtime_and_cccl_headers_before_device_startup() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "zerogravity-cuda-prerequisite-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(root.join("include")).unwrap();
        assert_eq!(
            check_cuda_toolkit(&root).unwrap_err().code,
            "cuda_toolkit_missing"
        );
        std::fs::write(root.join("include/cuda_runtime.h"), b"").unwrap();
        std::fs::write(root.join("include/cuda_fp16.h"), b"").unwrap();
        assert_eq!(
            check_cuda_toolkit(&root).unwrap_err().code,
            "cuda_cccl_missing"
        );
        std::fs::create_dir_all(root.join("include/cccl/cuda/std")).unwrap();
        assert!(check_cuda_toolkit(&root).is_ok());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn gguf_cohorts_regroup_without_waiting_and_only_cuda_splits_prompts() {
        for backend in [GpuBackend::Hip, GpuBackend::Cuda] {
            let WorkPolicy::Waves(default) = policy(backend, 4, 0) else {
                panic!("expected interleaved waves");
            };
            assert!(matches!(default.cohorts, Cohorts::PromptTails));
            let WorkPolicy::Waves(wave) = policy(backend, 4, 2) else {
                panic!("expected fused waves");
            };
            assert!(wave.initial_fill.is_none() && wave.unequal_decode);
            let Cohorts::Fused {
                split_prefix,
                retry,
                ..
            } = wave.cohorts
            else {
                panic!("expected native cohorts");
            };
            assert_eq!(split_prefix, backend == GpuBackend::Cuda);
            assert_eq!(retry, RetryOrder::Regroup);
        }
    }

    #[test]
    fn gpu_profile_is_bounded_before_any_device_lookup() {
        let profile = GpuProfile {
            workers: 1,
            active: 2,
            context: 512,
            output: 16,
            provider_mib: 2048,
            device_mib: 4096,
            cohort_width: 0,
            host_mib: 4096,
            max_pending: None,
        };
        assert!(validate_profile(GpuBackend::Cuda, &profile).is_ok());
        let large = GpuProfile {
            device_mib: 81920,
            provider_mib: 77824,
            ..profile
        };
        assert!(validate_profile(GpuBackend::Hip, &large).is_ok());
        assert!(validate_profile(GpuBackend::Cuda, &large).is_err());
        for cohort_width in [2, 4, 8] {
            let fused = GpuProfile {
                active: cohort_width,
                cohort_width,
                ..profile
            };
            assert_eq!(
                validate_profile(GpuBackend::Hip, &fused).is_ok(),
                cfg!(all(feature = "hip", target_os = "linux")),
            );
            assert!(validate_profile(GpuBackend::Cuda, &fused).is_ok());
            assert!(validate_profile(GpuBackend::VulkanAmd, &fused).is_err());
        }
        for (active, cohort_width) in [(8, 1), (8, 3), (2, 4), (7, 8), (8, 16)] {
            let bad = GpuProfile {
                active,
                cohort_width,
                ..profile
            };
            assert!(validate_profile(GpuBackend::Hip, &bad).is_err());
            assert!(validate_profile(GpuBackend::Cuda, &bad).is_err());
        }
        for context in [1280, 2304, 4096, 4352, 8192, 8448, 16_384, 16_640, 32_768] {
            let wide = GpuProfile {
                context,
                output: context,
                ..profile
            };
            assert_eq!(
                validate_profile(GpuBackend::Hip, &wide).is_ok(),
                cfg!(all(feature = "hip", target_os = "linux")),
            );
            assert!(validate_profile(GpuBackend::Cuda, &wide).is_err());
            assert!(validate_profile(GpuBackend::VulkanAmd, &wide).is_err());
        }
        for bad in [
            GpuProfile {
                workers: 2,
                ..profile
            },
            GpuProfile {
                active: 0,
                ..profile
            },
            GpuProfile {
                active: 9,
                ..profile
            },
            GpuProfile {
                context: 513,
                ..profile
            },
            GpuProfile {
                context: 16_383,
                ..profile
            },
            GpuProfile {
                context: 33_024,
                ..profile
            },
            GpuProfile {
                output: 513,
                ..profile
            },
            GpuProfile {
                device_mib: usize::MAX,
                ..profile
            },
            GpuProfile {
                device_mib: 1024,
                ..profile
            },
            GpuProfile {
                provider_mib: 0,
                ..profile
            },
        ] {
            assert!(validate_profile(GpuBackend::Hip, &bad).is_err());
        }
    }
}
