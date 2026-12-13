//! Original source plan + resident owners on the existing engine worker.
use crate::{
    gpu::{ResidentTextModel, ResidentTextSession},
    identity::SourceIdentity,
    qwen35::plan::QwenForwardPlan,
    resource_arbiter::{AllocationClass, GlobalResourceLease},
};
use std::sync::{Arc, Mutex};
use zerogravity_engine::state_cache::PrefixCache;
use zerogravity_engine::{
    model_instance::{PreparedModel, TextTokenizer},
    router::{ServiceError, pending::ServingHost},
};
mod execute;
mod load;
pub(crate) use load::{SourceBackend, load_router};

/// One cold source shared by aliases. The selected physical cohort is
/// bounded by active capacity; host/provider/context bounds stay backend-owned.
#[derive(Clone, Copy, Debug)]
pub struct QwenServingProfile {
    pub active: usize,
    pub context: usize,
    pub output: usize,
    pub max_pending: Option<usize>,
    /// Legacy/public cohort-width value. Under CUDA smart config, nonzero values
    /// are treated as user overrides; zero leaves the knob eligible for Auto.
    /// Use `QwenCudaSmartOverrides::cohort_width = Some(0)` to explicitly force
    /// sequential execution while keeping smart selection enabled for other knobs.
    pub cohort_width: usize,
    /// Cold retention policy. Authorization is still supplied by a trusted caller.
    pub prefix_retention: crate::models::PrefixRetention,
    /// Cold projection arithmetic; not a permission to coalesce requests.
    pub projection_arithmetic: crate::models::ProjectionArithmetic,
}
impl QwenServingProfile {
    /// Refuse an explicit reference partition before source transfer or
    /// model preparation. Device/provider admission remains independent.
    pub(crate) fn validate_projection_arithmetic(
        self,
        native_hip: bool,
        target: &str,
    ) -> Result<(), ServiceError> {
        if self.projection_arithmetic == crate::models::ProjectionArithmetic::Reference64
            && (!native_hip
                || self.active != 8
                || self.cohort_width != 8
                || self.context < 16384
                || !self.context.is_multiple_of(128)
                || !matches!(target, "qwen3.5-0.8b" | "qwen3.5-2b"))
        {
            return Err(ServiceError::new(
                400,
                "projection_arithmetic_unsupported",
                "reference64 requires original Qwen 0.8B/2B native ROCm, active/cohort 8 and aligned paged context >=16384",
            ));
        }
        Ok(())
    }
    pub fn validate_base(self) -> Result<(), ServiceError> {
        use crate::qwen35::plan::{FORWARD_SOURCE_MAX_CONTEXT, FORWARD_SOURCE_MIN_CONTEXT};
        self.prefix_retention
            .validate()
            .map_err(ServiceError::inference)?;
        if self
            .prefix_retention
            .policy
            .is_some_and(crate::models::PrefixCachePolicy::uses_replay_cost)
            && self.projection_arithmetic != crate::models::ProjectionArithmetic::Reference64
        {
            return Err(ServiceError::new(
                400,
                "prefix_recompute_unsupported",
                "recompute prefix retention requires explicit resident Reference64",
            ));
        }
        if self.prefix_retention.host_mib != 0
            && self.projection_arithmetic != crate::models::ProjectionArithmetic::Reference64
        {
            return Err(ServiceError::new(
                400,
                "prefix_ram_unsupported",
                "prefix RAM placement requires explicit reference64",
            ));
        }
        if !(1..=zerogravity_engine::router::MAX_ACTIVE_PER_WORKER).contains(&self.active)
            || !(FORWARD_SOURCE_MIN_CONTEXT..=FORWARD_SOURCE_MAX_CONTEXT).contains(&self.context)
            || self.output == 0
            || self.output > self.context
            || self.output > zerogravity_engine::router::MAX_OUTPUT_TOKENS
            || self.max_pending == Some(0)
        {
            return Err(ServiceError::new(
                400,
                "invalid_source_profile",
                "source GPU requires active=1..64, context=512..81920, bounded configured output and a positive pending bound",
            ));
        }
        // Keep every shared worker refusal before source IO or device creation.
        zerogravity_engine::router::validate_config(
            1,
            1,
            self.active,
            self.context,
            self.output,
            self.max_pending,
        )
    }

    /// Candidate widths in preference order, with singleton fallback before
    /// preparation. Shared with CUDA's capacity-aware plan selection.
    pub(crate) fn cohort_candidates(self) -> &'static [usize] {
        match self.active {
            64.. => &[64, 32, 16, 8, 4, 2, 0],
            32..=63 => &[32, 16, 8, 4, 2, 0],
            16..=31 => &[16, 8, 4, 2, 0],
            8..=15 => &[8, 4, 2, 0],
            4..=7 => &[4, 2, 0],
            2..=3 => &[2, 0],
            _ => &[0],
        }
    }

    /// Select an explicit or automatic aligned cohort. Use for native
    /// preparation where max_sessions owns the admitted workspace and state.
    /// The actual backend must still validate and admit the resulting plan.
    pub fn with_cohort(mut self, requested: Option<usize>) -> Result<Self, ServiceError> {
        self.validate_base()?;
        // Wider modes are explicit until independent wide-state qualification.
        let width = requested.unwrap_or_else(|| self.cohort_candidates()[0].min(8));
        self.validate_cohort_width(width)?;
        self.cohort_width = width;
        Ok(self)
    }

    pub(crate) fn validate_cohort_width(self, cohort_width: usize) -> Result<(), ServiceError> {
        if (cohort_width != 0 && !zerogravity_core::provider::is_cohort_width(cohort_width))
            || cohort_width > self.active
        {
            return Err(ServiceError::new(
                400,
                "invalid_source_profile",
                "source GPU requires cohort_width=0 or power of two 2..64 with active>=cohort_width",
            ));
        }
        Ok(())
    }
}
struct Source {
    plan: QwenForwardPlan,
    metadata: crate::qwen35_source::Metadata,
    _snapshot: Arc<crate::cache::SnapshotDescriptorLease>,
    snapshot_digest: String,
    // Source/canonical metadata and plan allocation, not device/root storage.
    _control: GlobalResourceLease,
}
enum TextPrefixPayload {
    Resident(crate::gpu::ResidentTextSnapshot),
    #[cfg(all(feature = "model-qwen35", feature = "hip"))]
    Host(crate::gpu::ResidentTextHostImage),
    #[cfg(all(feature = "model-qwen35", feature = "hip"))]
    Ssd(crate::gpu::ResidentTextSsdImage),
}
impl TextPrefixPayload {
    fn resident(&self) -> Option<&crate::gpu::ResidentTextSnapshot> {
        match self {
            Self::Resident(snapshot) => Some(snapshot),
            #[cfg(all(feature = "model-qwen35", feature = "hip"))]
            Self::Host(_) | Self::Ssd(_) => None,
        }
    }
    fn host_bytes(&self) -> usize {
        match self {
            Self::Resident(_) => 0,
            #[cfg(all(feature = "model-qwen35", feature = "hip"))]
            Self::Host(image) => image.reserved_host_bytes(),
            #[cfg(all(feature = "model-qwen35", feature = "hip"))]
            Self::Ssd(image) => image.reserved_host_bytes(),
        }
    }
    fn disk_bytes(&self) -> u64 {
        match self {
            #[cfg(all(feature = "model-qwen35", feature = "hip"))]
            Self::Ssd(image) => image.reserved_disk_bytes(),
            _ => 0,
        }
    }
}
type TextPrefixCache = PrefixCache<u32, TextPrefixPayload, crate::gpu::ResidentTextStateIdentity>;
#[derive(Default)]
struct PrefixPlacementStats {
    demotions: u64,
    restores: u64,
    selected_attempts: u64,
    selected_restores: u64,
    observed_idle_pages: u64,
    observed_idle_vector_sets: u64,
    #[cfg(feature = "hip")]
    ssd_spills: u64,
    #[cfg(feature = "hip")]
    ssd_restores: u64,
    #[cfg(feature = "hip")]
    ssd_failures: u64,
}
struct CachedPrefixes {
    #[cfg(feature = "hip")]
    ssd_store: Option<zerogravity_artifacts::local_image::LocalImageStore>,
    cache: TextPrefixCache,
    placement: PrefixPlacementStats,
    _storage: GlobalResourceLease,
}
struct Model {
    resident: Mutex<Option<Arc<ResidentTextModel>>>,
    prefix_cache: Mutex<Option<CachedPrefixes>>,
    prefix_retention: crate::models::PrefixRetention,
    source: Arc<Source>,
    tokenizer: Arc<dyn TextTokenizer>,
    max_token_bytes: usize,
    _metadata: Arc<zerogravity_engine::router::pending::ServingCharge>,
}
impl Model {
    fn resident(&self) -> Result<Arc<ResidentTextModel>, ServiceError> {
        self.resident
            .lock()
            .map_err(|_| poison())?
            .as_ref()
            .cloned()
            .ok_or_else(|| ServiceError::new(503, "model_retired", "original source model retired"))
    }
}
fn poison() -> ServiceError {
    ServiceError::new(500, "source_owner", "original model owner lock poisoned")
}
impl PreparedModel for Model {
    fn source(&self) -> SourceIdentity {
        self.source.plan.source_seal().source_identity()
    }
    fn tokenizer(&self) -> Arc<dyn TextTokenizer> {
        self.tokenizer.clone()
    }
    fn max_context(&self) -> usize {
        self.source.plan.context_capacity_tokens()
    }
    fn max_token_bytes(&self) -> usize {
        self.max_token_bytes
    }
    fn vocabulary_size(&self) -> u64 {
        self.source.plan.model_profile().vocabulary_size() as u64
    }
    fn describe(&self) -> crate::Result<zerogravity_engine::diagnostics::ModelDetails> {
        use zerogravity_core::provider::PreparedExecutable;
        use zerogravity_engine::diagnostics::{
            ArtifactDescription, LayerDevice, LayerPlacement, ModelDetails, ModelMemory,
            SourceRevision,
        };
        let resident = self.resident().map_err(ServiceError::into_core)?;
        let prepared = resident.prepared_text().ok_or_else(|| {
            crate::Error::State("original resident text preparation absent".into())
        })?;
        let metadata = &self.source.metadata;
        let prefix_sharing = self
            .prefix_cache
            .lock()
            .map_err(|_| poison().into_core())?
            .is_some();
        Ok(ModelDetails {
            artifact: Some(ArtifactDescription {
                family: metadata.family.into(),
                format: zerogravity_artifacts::artifact::ArtifactFormat::Safetensors,
                cache_snapshot: Some(self.source.snapshot_digest.clone()),
                revision: Some(SourceRevision {
                    repository: metadata.repository.into(),
                    revision: metadata.revision.into(),
                }),
            }),
            execution: Some(prepared.description()),
            state_policy: Some(resident.state_policy()),
            prefix_sharing: Some(prefix_sharing),
            source_host_reserved_bytes: None,
            // Original whole-text plan is prepared by the one retained
            // resident service. This is layer execution, not a claim
            // that every weight or host operation lives on the GPU.
            layer_placement: LayerPlacement::single(
                self.source.plan.boundaries().len(),
                LayerDevice::Device {
                    device: resident.admission().device.clone(),
                },
            ),
            memory: Some(ModelMemory::ResidentText {
                admission: resident.admission().clone(),
                resident_bytes: resident.resident_bytes()?,
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn serving_profile_refuses_unsupported_limits_before_io() {
        let good = QwenServingProfile {
            active: 2,
            context: 514,
            output: 2,
            max_pending: Some(4),
            cohort_width: 0,
            prefix_retention: Default::default(),
            projection_arithmetic: Default::default(),
        };
        let valid = |profile: QwenServingProfile| {
            profile
                .validate_base()
                .and_then(|_| profile.validate_cohort_width(profile.cohort_width))
        };
        assert!(valid(good).is_ok());
        for (active, width) in [(1, 0), (2, 2), (3, 2), (4, 4), (7, 4), (8, 8)] {
            let profile = QwenServingProfile { active, ..good };
            assert_eq!(profile.with_cohort(None).unwrap().cohort_width, width);
            assert_eq!(profile.with_cohort(Some(0)).unwrap().cohort_width, 0);
        }
        assert!(good.with_cohort(Some(4)).is_err());
        assert_eq!(good.with_cohort(Some(2)).unwrap().cohort_width, 2);
        assert_eq!(
            QwenServingProfile { active: 8, ..good }
                .with_cohort(Some(2))
                .unwrap()
                .cohort_width,
            2
        );
        assert_eq!(
            QwenServingProfile { active: 8, ..good }
                .with_cohort(Some(4))
                .unwrap()
                .cohort_width,
            4
        );
        for context in [8192, 16384, 32768, 65536, 81920] {
            assert!(valid(QwenServingProfile { context, ..good }).is_ok());
        }
        for bad in [
            QwenServingProfile { active: 0, ..good },
            QwenServingProfile { active: 65, ..good },
            QwenServingProfile {
                context: 511,
                ..good
            },
            QwenServingProfile {
                context: 81921,
                ..good
            },
            QwenServingProfile {
                context: 16384,
                output: 16385,
                ..good
            },
            QwenServingProfile {
                output: 515,
                ..good
            },
            QwenServingProfile {
                max_pending: Some(0),
                ..good
            },
            QwenServingProfile {
                active: 1,
                cohort_width: 2,
                ..good
            },
            QwenServingProfile {
                active: 3,
                cohort_width: 3,
                ..good
            },
            QwenServingProfile {
                active: 2,
                cohort_width: 4,
                ..good
            },
        ] {
            assert!(valid(bad).is_err());
        }
    }

    #[cfg(all(feature = "model-qwen35", feature = "cuda"))]
    #[test]
    fn paged_cuda_policy_refuses_invalid_shape_before_source_io() {
        let base = QwenServingProfile {
            active: 4,
            context: 1024,
            output: 2,
            max_pending: Some(4),
            cohort_width: 0,
            prefix_retention: Default::default(),
            projection_arithmetic: Default::default(),
        };
        let load = |profile, page_tokens, max_append_tokens| {
            load::load_router(
                vec!["paged-policy-preflight".into()],
                crate::cache::CacheOptions::new(None, 1),
                "not-a-source-digest".into(),
                profile,
                load::SourceBackend::Cuda {
                    provider_bytes: 1,
                    device_bytes: 1,
                    smart_config: crate::models::SmartConfig::enabled(
                        crate::models::QwenCudaSmartOverrides {
                            state_policy: Some(crate::models::QwenCudaStatePolicy::Paged {
                                page_tokens,
                                max_append_tokens,
                            }),
                            cohort_width: None,
                        },
                    ),
                },
                &crate::operational::Log::default(),
                None,
            )
        };
        for (profile, page_tokens, max_append_tokens) in [
            (base, 0, 64),
            (base, 4, 0),
            (base, 1025, 64),
            (base, 4, 1025),
        ] {
            let error = match load(profile, page_tokens, max_append_tokens) {
                Ok(_) => panic!("invalid paged policy reached source loading"),
                Err(error) => error,
            };
            assert_eq!(error.status, 400);
            assert_eq!(error.code, "invalid_source_state_policy");
        }
    }
}
