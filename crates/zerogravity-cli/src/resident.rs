//! CLI consent and presentation adapter over the shared SDK cold planner.
#[cfg(feature = "serve")]
use std::sync::{Arc, atomic::AtomicBool};
#[cfg(all(cache_host, any(feature = "tui", feature = "web")))]
use zerogravity::loading::CachedRoute as Route;
#[cfg(feature = "serve")]
pub(crate) use zerogravity::loading::Plan;
pub(crate) use zerogravity::loading::route;
#[cfg(feature = "serve")]
pub(crate) use zerogravity::loading::{DEFAULT_ACTIVE, DEFAULT_HOST_MIB, DEFAULT_WORKERS};
#[cfg(feature = "serve")]
use zerogravity::{pipelines::ServeDoc, run_policy::Request, runtime::text::ServiceError};

#[cfg(feature = "serve")]
pub(crate) struct Acquisition {
    pub offer: bool,
    pub pull: bool,
    pub cancel: Arc<AtomicBool>,
}

#[cfg(feature = "serve")]
pub(crate) fn prepare(
    request: Request,
    settings: ServeDoc,
    pending_override: Option<Option<usize>>,
    acquisition: Acquisition,
    observe_route: &dyn Fn(&str),
    cache_root: Option<&std::path::Path>,
) -> Result<Option<Plan>, ServiceError> {
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    let acquire = if acquisition.offer || acquisition.pull {
        let offer = acquisition.offer;
        let pull = acquisition.pull;
        Some(Arc::new(
            move |request: &Request,
                  inventory: &zerogravity::devices::Inventory,
                  missing: &zerogravity::loading::source::MissingSource,
                  cancel: Arc<AtomicBool>| {
                crate::run_cli::source::acquire_missing(
                    request,
                    inventory,
                    offer,
                    pull,
                    missing,
                    Some(cancel),
                )
            },
        ) as Arc<zerogravity::loading::AcquisitionHandler>)
    } else {
        None
    };
    #[cfg(not(all(feature = "cache", any(target_os = "linux", target_os = "macos"))))]
    let _ = (acquisition.offer, acquisition.pull);
    #[cfg(windows)]
    if acquisition.pull {
        return Err(ServiceError::new(
            501,
            "unsupported",
            "serve --pull is unavailable on Windows; use model pull for explicit acquisition, not execution qualification",
        ));
    }
    zerogravity::loading::prepare_with_acquisition_in(
        request,
        settings,
        pending_override,
        zerogravity::loading::Acquisition {
            cancel: acquisition.cancel,
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            acquire,
            // Explicit model pull does not enable automatic acquisition for serving.
            #[cfg(all(feature = "cache", windows))]
            acquire: None,
        },
        observe_route,
        cache_root,
    )
}

/// Cold planner observation, not authentication or admission.
#[cfg(all(cache_host, any(feature = "tui", feature = "web")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CachedRoute(Route);
#[cfg(all(cache_host, any(feature = "tui", feature = "web")))]
impl CachedRoute {
    pub fn label(self) -> &'static str {
        zerogravity::client::adapter::CacheEntry::route_label(self.0)
    }
    pub fn permits(self, execution: &crate::control_host::execution::Execution) -> bool {
        use zerogravity::run_policy::Backend;
        let backend = execution.backend.as_ref();
        let device = execution.device.as_deref();
        let (cpu, cuda, hip) = match self.0 {
            Route::Refused { .. } => return backend.is_none() && device.is_none(),
            Route::Gguf => (
                cfg!(feature = "cpu"),
                false,
                cfg!(all(target_os = "linux", feature = "hip")),
            ),
            #[cfg(feature = "model-qwen35")]
            Route::OriginalQwen { cpu, cuda, hip } => (cpu, cuda, hip),
            #[cfg(feature = "model-qwen35")]
            Route::Qwen4 { hip } => (true, false, hip),
        };
        let cpu = cpu && matches!(device, None | Some("cpu:0"));
        let gpu = device.is_none_or(|id| id.starts_with("pci:"));
        let cuda = cuda && gpu;
        let rocm = hip && gpu;
        match (self.0, backend) {
            #[cfg(feature = "model-qwen35")]
            (Route::OriginalQwen { .. }, None | Some(Backend::Auto)) => cpu || cuda || rocm,
            // GGUF can inherit a ROCm profile. Qwen4 needs an explicit ROCm choice.
            (Route::Gguf, None) => cpu || rocm,
            (_, None | Some(Backend::Auto | Backend::Cpu)) => cpu,
            (_, Some(Backend::Cuda)) => cuda,
            (_, Some(Backend::Rocm)) => rocm,
            (_, Some(Backend::Vulkan)) => false,
        }
    }
    /// Expose unavailable backend-wide routes with a reason, not as
    /// actionable selections. Only compatible exact device pairs are shown.
    pub fn choices(
        self,
        choices: &[crate::control_host::execution::Choice],
    ) -> Vec<crate::control_host::execution::Choice> {
        use zerogravity::run_policy::Backend;
        choices
            .iter()
            .filter_map(|choice| {
                let mut choice = choice.clone();
                let backend = choice.execution.backend.as_ref();
                if self.permits(&choice.execution) {
                    if self.0 == Route::Gguf
                        && backend == Some(&Backend::Rocm)
                        && choice.execution.device.is_none()
                    {
                        choice.label = "ROCm · device 0".into();
                    }
                    return Some(choice);
                }
                if self.refusal().is_some() || choice.execution.device.is_some() {
                    return None;
                }
                choice.refusal = choice.refusal.or(Some(match (self.0, backend) {
                    (Route::Gguf, Some(Backend::Auto)) => "Select ROCm explicitly",
                    _ => "Not supported for this source",
                }));
                Some(choice)
            })
            .collect()
    }

    pub fn refusal(self) -> Option<&'static str> {
        match self.0 {
            Route::Refused { reason, .. } => Some(reason),
            _ => None,
        }
    }

    #[cfg(feature = "web")]
    pub fn refusal_code(self) -> Option<&'static str> {
        match self.0 {
            Route::Refused { code, .. } => Some(code),
            _ => None,
        }
    }
}

#[cfg(all(cache_host, any(feature = "tui", feature = "web")))]
pub(crate) fn cached_route(digest: &str, layout: zerogravity::cache::SourceLayout) -> CachedRoute {
    CachedRoute(zerogravity::loading::cached_route(digest, layout))
}

#[cfg(all(
    test,
    feature = "model-qwen35",
    cache_host,
    any(feature = "tui", feature = "web")
))]
mod tests {
    use super::*;
    use crate::control_host::execution::{self, Execution};
    use zerogravity::{cache::SourceLayout, run_policy::Backend};

    #[test]
    fn source_candidates_filter_choices_without_granting_execution() {
        let missing = cached_route("unrelated", SourceLayout::default());
        assert!(missing.refusal().unwrap().contains("no weight payloads"));
        assert!(missing.permits(&Execution::default()));
        let gguf = CachedRoute(Route::Gguf);
        let cpu = cfg!(feature = "cpu");
        let hip = cfg!(all(target_os = "linux", feature = "hip"));
        let hip_only = CachedRoute(Route::OriginalQwen {
            cpu: false,
            cuda: false,
            hip: true,
        });
        assert_eq!(hip_only.label(), "Original Qwen · GPU candidate");
        for (backend, gguf_ok, hip_ok) in [
            (Backend::Auto, cpu, true),
            (Backend::Cpu, cpu, false),
            (Backend::Cuda, false, false),
            (Backend::Rocm, hip, true),
            (Backend::Vulkan, false, false),
        ] {
            let choice = Execution {
                backend: Some(backend),
                device: None,
            };
            assert_eq!(gguf.permits(&choice), gguf_ok);
            assert_eq!(hip_only.permits(&choice), hip_ok);
            assert!(!missing.permits(&choice));
        }
        let mut pinned = Execution::on_device("pci:0000:01:00.0".into());
        assert_eq!(gguf.permits(&pinned), hip);
        pinned.backend = Some(Backend::Auto);
        assert!(!gguf.permits(&pinned));
        pinned.backend = Some(Backend::Rocm);
        assert_eq!(gguf.permits(&pinned), hip);
        pinned.device = Some("cpu:0".into());
        assert!(!gguf.permits(&pinned));
        pinned.backend = None;
        assert_eq!(gguf.permits(&pinned), cpu);
        assert!(!hip_only.permits(&pinned));
        let profile = "Profile · ROCm · pinned devices";
        let choices = execution::for_profile(execution::choices(&[]), profile);
        let projected = hip_only.choices(&choices);
        let cpu_choice = projected
            .iter()
            .find(|c| c.execution.backend == Some(Backend::Cpu))
            .unwrap();
        assert_eq!(
            cpu_choice.refusal,
            Some(if cpu {
                "Not supported for this source"
            } else {
                "Not compiled"
            })
        );
        assert!(
            missing
                .choices(&choices)
                .iter()
                .all(|c| c.execution == Execution::default())
        );
        let projected = gguf.choices(&choices);
        assert_eq!(projected[0].label, profile);
        let refusal = |backend| {
            projected
                .iter()
                .find(|c| c.execution.backend == backend && c.execution.device.is_none())
                .unwrap()
                .refusal
        };
        assert_eq!(refusal(None).is_none(), cpu || hip);
        assert_eq!(refusal(Some(Backend::Auto)).is_none(), cpu);
        assert_eq!(
            refusal(Some(Backend::Cpu)),
            (!cpu).then_some("Not compiled")
        );
        let original = SourceLayout {
            weights: 2,
            safetensors: 2,
            configs: 1,
            tokenizers: 1,
            ..Default::default()
        };
        assert!(cached_route("unapproved", original).refusal().is_some());
        #[cfg(all(target_os = "linux", any(feature = "cpu", feature = "hip")))]
        assert_eq!(
            cached_route(
                zerogravity::models::qwen_source_snapshot("qwen3.8-27b").unwrap(),
                original
            ),
            CachedRoute(Route::OriginalQwen {
                cpu,
                cuda: false,
                hip,
            })
        );
    }

    #[test]
    fn qwen_auto_respects_device_pins_and_qwen4_requires_explicit_rocm() {
        let original = |cuda| {
            CachedRoute(Route::OriginalQwen {
                cpu: true,
                cuda,
                hip: false,
            })
        };
        let qwen4 = |hip| CachedRoute(Route::Qwen4 { hip });
        for (route, label) in [
            (original(false), "Original Qwen · CPU candidate"),
            (original(true), "Original Qwen · CPU or GPU candidate"),
            (qwen4(false), "Qwen4 · CPU candidate"),
            (qwen4(true), "Qwen4 · CPU or explicit ROCm candidate"),
        ] {
            assert_eq!(route.label(), label);
            for backend in [None, Some(Backend::Auto), Some(Backend::Cpu)] {
                let mut choice = Execution {
                    backend,
                    device: None,
                };
                assert!(route.permits(&choice));
                choice.device = Some("cpu:0".into());
                assert!(route.permits(&choice));
            }
        }
        let gpu = "pci:0000:01:00.0";
        let mut pinned = Execution::on_device(gpu.into());
        for backend in [None, Some(Backend::Auto), Some(Backend::Cuda)] {
            pinned.backend = backend;
            assert!(!original(false).permits(&pinned));
            assert!(original(true).permits(&pinned));
            assert!(!qwen4(true).permits(&pinned));
        }
        pinned.backend = Some(Backend::Cpu);
        assert!(!original(true).permits(&pinned));
        assert!(!qwen4(true).permits(&pinned));
        pinned.device = Some("cpu:0".into());
        pinned.backend = Some(Backend::Cuda);
        assert!(!original(true).permits(&pinned));
        pinned.backend = Some(Backend::Rocm);
        assert!(!qwen4(true).permits(&pinned));
        for device in [None, Some(gpu.into())] {
            let rocm = Execution {
                backend: Some(Backend::Rocm),
                device,
            };
            assert!(!original(true).permits(&rocm));
            assert!(!qwen4(false).permits(&rocm));
            assert!(qwen4(true).permits(&rocm));
        }
    }
}
