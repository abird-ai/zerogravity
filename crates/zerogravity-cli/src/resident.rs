//! CLI consent and presentation adapter over the shared SDK cold planner.
#[cfg(feature = "serve")]
use std::sync::{Arc, atomic::AtomicBool};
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
    zerogravity::loading::prepare_with_acquisition(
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
    )
}

/// Cold source route observation shared by the canonical planner and
/// both control clients. Candidate is not authenticated or admitted.
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos"),
    any(feature = "tui", feature = "web")
))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CachedRoute {
    #[cfg(feature = "model-qwen35")]
    OriginalQwen {
        cuda: bool,
        hip: bool,
    },
    Gguf,
    Refused {
        code: &'static str,
        reason: &'static str,
    },
}
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos"),
    any(feature = "tui", feature = "web")
))]
impl CachedRoute {
    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn label(self) -> &'static str {
        match self {
            #[cfg(feature = "model-qwen35")]
            Self::OriginalQwen { .. } => "Original Qwen · GPU candidate",
            Self::Gguf => "GGUF · CPU candidate",
            Self::Refused { .. } => "No canonical execution route",
        }
    }
    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn permits(self, execution: &crate::control_host::execution::Execution) -> bool {
        use zerogravity::run_policy::Backend;
        let backend = execution.backend.as_ref();
        let device = execution.device.as_deref();
        match self {
            Self::Refused { .. } => backend.is_none() && device.is_none(),
            Self::Gguf => {
                matches!(backend, None | Some(Backend::Auto | Backend::Cpu))
                    && matches!(device, None | Some("cpu:0"))
            }
            #[cfg(feature = "model-qwen35")]
            Self::OriginalQwen { cuda, hip } => {
                device != Some("cpu:0")
                    && match backend {
                        None | Some(Backend::Auto) => cuda || hip,
                        Some(Backend::Cuda) => cuda,
                        Some(Backend::Rocm) => hip,
                        _ => false,
                    }
            }
        }
    }
    /// Expose unavailable backend-wide routes with a reason, not as
    /// actionable selections. Only compatible exact device pairs are shown.
    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn choices(
        self,
        choices: &[crate::control_host::execution::Choice],
    ) -> Vec<crate::control_host::execution::Choice> {
        choices
            .iter()
            .filter_map(|choice| {
                let mut choice = choice.clone();
                if self.permits(&choice.execution) {
                    return Some(choice);
                }
                if self.refusal().is_some() || choice.execution.device.is_some() {
                    return None;
                }
                choice.refusal =
                    choice
                        .refusal
                        .or(Some(match (self, choice.execution.backend.as_ref()) {
                            #[cfg(feature = "model-qwen35")]
                            (
                                Self::OriginalQwen { .. },
                                Some(zerogravity::run_policy::Backend::Cpu),
                            ) => "GGUF required",
                            (Self::Gguf, _) => "GGUF execution currently uses CPU",
                            _ => "Not supported for this source",
                        }));
                Some(choice)
            })
            .collect()
    }

    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn refusal(self) -> Option<&'static str> {
        match self {
            Self::Refused { reason, .. } => Some(reason),
            _ => None,
        }
    }

    #[cfg(feature = "web")]
    pub fn refusal_code(self) -> Option<&'static str> {
        match self {
            Self::Refused { code, .. } => Some(code),
            _ => None,
        }
    }
}

#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos"),
    any(feature = "tui", feature = "web")
))]
pub(crate) fn cached_route(digest: &str, layout: zerogravity::cache::SourceLayout) -> CachedRoute {
    match zerogravity::loading::cached_route(digest, layout) {
        #[cfg(feature = "model-qwen35")]
        zerogravity::loading::CachedRoute::OriginalQwen { cuda, hip } => {
            CachedRoute::OriginalQwen { cuda, hip }
        }
        zerogravity::loading::CachedRoute::Gguf => CachedRoute::Gguf,
        zerogravity::loading::CachedRoute::Refused { code, reason } => {
            CachedRoute::Refused { code, reason }
        }
    }
}

#[cfg(all(
    test,
    feature = "model-qwen35",
    feature = "cache",
    any(target_os = "linux", target_os = "macos"),
    any(feature = "tui", feature = "web")
))]
mod tests {
    use super::*;
    use crate::control_host::execution::Execution;
    use zerogravity::{cache::SourceLayout, run_policy::Backend};

    #[test]
    fn source_candidates_filter_choices_without_granting_execution() {
        let missing = cached_route("unrelated", SourceLayout::default());
        assert!(missing.refusal().unwrap().contains("no weight payloads"));
        assert!(missing.permits(&Execution::default()));
        let gguf = CachedRoute::Gguf;
        let hip_only = CachedRoute::OriginalQwen {
            cuda: false,
            hip: true,
        };
        for (backend, gguf_ok, hip_ok) in [
            (Backend::Auto, true, true),
            (Backend::Cpu, true, false),
            (Backend::Cuda, false, false),
            (Backend::Rocm, false, true),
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
        assert!(!gguf.permits(&Execution {
            backend: Some(Backend::Auto),
            device: Some("pci:0000:01:00.0".into())
        }));
        assert!(!hip_only.permits(&Execution::on_device("cpu:0".into())));
        let choices = crate::control_host::execution::choices(&[]);
        let projected = hip_only.choices(&choices);
        let cpu = projected
            .iter()
            .find(|c| c.execution.backend == Some(Backend::Cpu))
            .unwrap();
        assert!(cpu.refusal.is_some());
        assert!(
            missing
                .choices(&choices)
                .iter()
                .all(|c| c.execution == Execution::default())
        );
        if cfg!(feature = "cpu") {
            assert!(
                gguf.choices(&choices)
                    .iter()
                    .any(|c| c.execution.backend == Some(Backend::Cpu) && c.refusal.is_none())
            );
        }
        let original = SourceLayout {
            weights: 2,
            safetensors: 2,
            configs: 1,
            tokenizers: 1,
            ..Default::default()
        };
        assert!(cached_route("unapproved", original).refusal().is_some());
        #[cfg(all(feature = "model-qwen35", feature = "text", feature = "hip"))]
        assert_eq!(
            cached_route(
                zerogravity::models::qwen_source_snapshot("qwen3.8-27b").unwrap(),
                original
            ),
            hip_only
        );
    }
}
