//! Cold preparation joins original source and model-family validation. It does
//! not acquire data, publish a session root, select a backend or run inference.
use crate::artifact::ArtifactInfo;
use crate::qwen35::LoadedQwenModel;
use crate::qwen35::config::ModelGeometry;
use crate::tokenize::QwenTokenizer;
use crate::{Error, Result};
use std::path::Path;
use std::sync::Arc;

/// Cold source-geometry target inference for explicit direct GGUF routes.
/// Declared sidecars and exact snapshot selection use the original reader;
/// actual loading independently validates all source bytes and admission.
pub fn gguf_target(model: &crate::pipeline::ModelInstance, context: usize) -> Result<String> {
    gguf_target_in(model, context, None)
}

pub fn gguf_target_in(
    model: &crate::pipeline::ModelInstance,
    context: usize,
    cache_root: Option<&Path>,
) -> Result<String> {
    use source::{GgufSource, require_geometry};
    let geometry = match GgufSource::resolve(model, cache_root)? {
        GgufSource::Local(source) => source.read_config()?.1,
        #[cfg(all(
            feature = "cache",
            any(target_os = "linux", target_os = "macos", windows)
        ))]
        GgufSource::Cached(source) => source.geometry()?,
    };
    require_geometry(&geometry, Some(&model.target), context)
}

pub struct PreparedQwen {
    model: Arc<LoadedQwenModel>,
    tokenizer: QwenTokenizer,
}
impl PreparedQwen {
    /// Pure family routing metadata; no source authority or execution grant.
    pub fn routing_target(g: &ModelGeometry) -> Result<String> {
        LoadedQwenModel::validate_direct_geometry(g)?;
        Ok(if g.hidden_size == 1024 {
            "qwen3.5-0.8b"
        } else {
            "qwen3.5-2b"
        }
        .into())
    }
    pub fn routing_bytes(
        info: &ArtifactInfo,
        g: &ModelGeometry,
        tokenizer_bytes: u64,
        context: usize,
    ) -> Result<u64> {
        LoadedQwenModel::validate_gguf_info(info, g)?;
        if info
            .tensors
            .iter()
            .any(crate::artifact::TensorInfo::uses_gguf_scaling)
        {
            return Err(crate::Error::Unsupported(
                "scaled GGUF is not qualified for product routing".into(),
            ));
        }
        let add = |a: u64, b: u64| {
            a.checked_add(b)
                .ok_or_else(|| Error::Limit("source-shaped CPU planning overflow".into()))
        };
        let mut decoded = 0u64;
        for t in &info.tensors {
            let n = t
                .shape
                .iter()
                .try_fold(1u64, |n, &d| n.checked_mul(d))
                .ok_or_else(|| Error::Limit("tensor shape planning overflow".into()))?;
            decoded = add(
                decoded,
                n.checked_mul(4)
                    .ok_or_else(|| Error::Limit("tensor planning overflow".into()))?,
            )?;
        }
        // Conservative planning, distinct from the existing raw-source tickets.
        // Full decoded tensor population dominates transient matvec rows/caches;
        // the original engine still owns its state/transaction admission.
        let kv = (g
            .layers
            .iter()
            .filter(|kind| **kind == crate::qwen35::config::LayerKind::FullAttention)
            .count() as u64)
            .checked_mul(g.num_key_value_heads)
            .and_then(|n| n.checked_mul(g.head_dim))
            .and_then(|n| n.checked_mul(context as u64))
            .and_then(|n| n.checked_mul(32))
            .ok_or_else(|| Error::Limit("state planning overflow".into()))?;
        let mut recurrent = 0u64;
        for (i, kind) in g.layers.iter().enumerate() {
            if *kind == crate::qwen35::config::LayerKind::LinearAttention {
                let name = format!("blk.{i}.ssm_norm.weight");
                let norm = info
                    .tensors
                    .iter()
                    .find(|t| t.name == name && t.shape.len() == 1)
                    .ok_or_else(|| {
                        crate::Error::Malformed("GDN routing needs actual source norm width".into())
                    })?;
                let dim = norm.shape[0];
                let heads = g
                    .recurrent_value_heads
                    .ok_or_else(|| crate::Error::Malformed("GDN routing head count".into()))?;
                let bytes = heads
                    .checked_mul(dim)
                    .and_then(|n| n.checked_mul(dim.checked_add(9)?))
                    .and_then(|n| n.checked_mul(16))
                    .ok_or_else(|| Error::Limit("recurrent planning overflow".into()))?;
                recurrent = add(recurrent, bytes)?;
            }
        }
        let tokenizer = tokenizer_bytes
            .checked_mul(64)
            .ok_or_else(|| Error::Limit("tokenizer planning overflow".into()))?;
        add(
            add(
                add(
                    info.file_len,
                    decoded
                        .checked_mul(4)
                        .ok_or_else(|| Error::Limit("decoded planning overflow".into()))?,
                )?,
                add(kv, recurrent)?,
            )?,
            add(tokenizer, 512 * 1024 * 1024)?,
        )
    }

    /// Existing path preparation, preserving tokenizer-first validation order.
    pub fn from_paths(model: &Path, config: &Path, tokenizer: &Path) -> Result<Self> {
        let tokenizer = QwenTokenizer::from_file(tokenizer)?;
        let model = LoadedQwenModel::open(model, config)?;
        model.require_unscaled_gguf()?;
        Ok(Self { model, tokenizer })
    }

    /// Continue direct preparation from the same already inspected descriptor
    /// and bounded sidecar bytes. Reuses the original source issuer and family
    /// validation; no metadata view grants model execution authority.
    pub fn from_inspected_gguf(
        artifact: crate::artifact::Artifact,
        config: &[u8],
        tokenizer: &[u8],
    ) -> Result<Self> {
        let geometry = crate::qwen35::config::ModelGeometry::from_json(config)?;
        LoadedQwenModel::validate_direct_geometry(&geometry)?;
        let tokenizer = QwenTokenizer::from_bytes(tokenizer)?;
        let model = LoadedQwenModel::from_inspected_gguf(artifact, geometry)?;
        model.require_unscaled_gguf()?;
        Ok(Self { model, tokenizer })
    }

    pub fn model(&self) -> &Arc<LoadedQwenModel> {
        &self.model
    }
    pub fn tokenizer(&self) -> &QwenTokenizer {
        &self.tokenizer
    }
    pub fn into_parts(self) -> (Arc<LoadedQwenModel>, QwenTokenizer) {
        (self.model, self.tokenizer)
    }

    /// Resolve each named snapshot once and retain those original leases through
    /// verified preparation. Equal selectors share the same resolved generation.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn from_cache(
        store: &crate::cache::CacheStore,
        model: crate::artifacts::SnapshotFile<'_>,
        config: crate::artifacts::SnapshotFile<'_>,
        tokenizer: crate::artifacts::SnapshotFile<'_>,
        admission: &crate::cache::TransferAdmission,
    ) -> Result<Self> {
        for file in [model, config, tokenizer] {
            crate::cache::paths::validate_relative_path(file.path)?;
            if file.snapshot.is_empty()
                || file.snapshot.len() > 4096
                || file.snapshot.chars().any(char::is_control)
            {
                return Err(Error::Malformed("invalid cached source selector".into()));
            }
        }
        let weights = crate::artifacts::cached(store, model.snapshot)?;
        let configuration = if config.snapshot == model.snapshot {
            None
        } else {
            Some(crate::artifacts::cached(store, config.snapshot)?)
        };
        let vocabulary =
            if tokenizer.snapshot == model.snapshot || tokenizer.snapshot == config.snapshot {
                None
            } else {
                Some(crate::artifacts::cached(store, tokenizer.snapshot)?)
            };
        let configuration = configuration.as_ref().unwrap_or(&weights);
        let vocabulary = if tokenizer.snapshot == model.snapshot {
            &weights
        } else if tokenizer.snapshot == config.snapshot {
            configuration
        } else {
            vocabulary
                .as_ref()
                .expect("distinct tokenizer snapshot resolved")
        };
        Self::from_snapshots(
            &weights,
            model.path,
            configuration,
            config.path,
            vocabulary,
            tokenizer.path,
            admission,
        )
    }

    /// Explicit already-open cache inputs may come from independently pinned
    /// snapshots. Leases stay borrowed until actual owned bytes have been
    /// hashed and parsed. Cache metadata alone grants no model eligibility.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn from_snapshots(
        model: &crate::cache::SnapshotLease,
        model_file: &str,
        config: &crate::cache::SnapshotLease,
        config_file: &str,
        tokenizer: &crate::cache::SnapshotLease,
        tokenizer_file: &str,
        admission: &crate::cache::TransferAdmission,
    ) -> Result<Self> {
        Self::from_snapshots_with_layout(
            model,
            model_file,
            config,
            config_file,
            tokenizer,
            tokenizer_file,
            admission,
            None,
        )
    }

    /// Optional routing table binds only metadata; original verified owned
    /// source bytes must reproduce it before model decoded allocations.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn from_snapshots_with_layout(
        model: &crate::cache::SnapshotLease,
        model_file: &str,
        config: &crate::cache::SnapshotLease,
        config_file: &str,
        tokenizer: &crate::cache::SnapshotLease,
        tokenizer_file: &str,
        admission: &crate::cache::TransferAdmission,
        expected: Option<&crate::artifact::ArtifactInfo>,
    ) -> Result<Self> {
        use crate::cache::{FileRole, SnapshotLease};
        fn role(lease: &SnapshotLease, path: &str, expected: FileRole) -> Result<()> {
            if lease
                .manifest()
                .entries()
                .iter()
                .find(|entry| entry.path() == path)
                .is_none_or(|entry| entry.role() != expected)
            {
                return Err(crate::Error::Malformed(
                    "cached model component role/path mismatch".into(),
                ));
            }
            Ok(())
        }
        role(model, model_file, FileRole::Weights)?;
        role(config, config_file, FileRole::Config)?;
        role(tokenizer, tokenizer_file, FileRole::Tokenizer)?;
        let entry_len = |lease: &SnapshotLease, path: &str, limit: u64| -> Result<u64> {
            let bytes = lease
                .manifest()
                .entries()
                .iter()
                .find(|entry| entry.path() == path)
                .ok_or_else(|| crate::Error::Malformed("cached sidecar missing".into()))?
                .bytes();
            if bytes > limit {
                return Err(crate::Error::Limit(
                    "cached sidecar exceeds parser bound".into(),
                ));
            }
            Ok(bytes)
        };
        let config_bytes = entry_len(config, config_file, 1024 * 1024)?;
        let tokenizer_bytes = entry_len(tokenizer, tokenizer_file, 64 * 1024 * 1024)?;
        // This accounts the bounded raw sidecar copies and hash scratch through
        // parsing, not all parser/model/session heap allocations or global RAM.
        let sidecar_memory = admission.arbiter.admit(
            &admission.resource,
            admission.owner.clone(),
            &[crate::resource_arbiter::AllocationRequest {
                kind: crate::resource_arbiter::AllocationClass::TransferStaging,
                bytes: config_bytes + tokenizer_bytes + 64 * 1024,
            }],
        )?;
        let config_bytes = config.read_verified(config_file, 1024 * 1024)?;
        let geometry = crate::qwen35::config::ModelGeometry::from_json(&config_bytes)?;
        LoadedQwenModel::validate_direct_geometry(&geometry)?;
        let tokenizer_bytes = tokenizer.read_verified(tokenizer_file, 64 * 1024 * 1024)?;
        let tokenizer = QwenTokenizer::from_bytes(&tokenizer_bytes)?;
        drop(tokenizer_bytes);
        let weights = model.source_weights(model_file, admission)?;
        if let Some(expected) = expected {
            let names = weights.tensor_names().collect::<Vec<_>>();
            if weights.source_len() as u64 != expected.file_len
                || names.len() != expected.tensors.len()
                || expected.tensors.iter().any(|t| {
                    weights.tensor(&t.name).map_or(true, |a| {
                        a.shape != t.shape
                            || a.kind != t.kind
                            || a.byte_offset != t.byte_offset
                            || a.byte_len != t.byte_len
                    })
                })
            {
                return Err(crate::Error::State(
                    "verified owned source differs from routing tensor layout".into(),
                ));
            }
        }
        let model = LoadedQwenModel::from_source(weights, &config_bytes)?;
        model.require_unscaled_gguf()?;
        drop(config_bytes);
        drop(sidecar_memory);
        Ok(Self { model, tokenizer })
    }
}

/// The caller approves both manifests, never a mutable cache reference.
/// Only the window reader authenticates the split weights; do not hash them twice.
#[cfg(all(
    feature = "cpu",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub(crate) fn qwen4_from_cache(
    store: &crate::cache::CacheStore,
    approved: crate::qwen35::qwen4::TextSnapshotIds<'_>,
    scan_chunk_bytes: usize,
    admission: &crate::cache::TransferAdmission,
    cancelled: &std::sync::atomic::AtomicBool,
) -> Result<crate::qwen35::qwen4::NativeTokenizer<'static>> {
    use crate::cache::{FileRole, paths::validate_digest};
    use zerogravity_artifacts::source_weights::WindowOpenLimits;

    validate_digest(approved.original)?;
    validate_digest(approved.weights)?;
    if approved.original == approved.weights {
        return Err(Error::Malformed("expected distinct Qwen4 snapshots".into()));
    }
    let weights = store.open_snapshot_descriptors_cancellable(approved.weights, cancelled)?;
    // A subset of the checked manifest total. Sidecars never raise the ceiling.
    let max_source_bytes = weights
        .manifest()
        .entries()
        .iter()
        .filter(|entry| entry.role() == FileRole::Weights)
        .map(|entry| entry.bytes())
        .sum();
    if max_source_bytes == 0 {
        return Err(Error::Malformed("missing Qwen4 split weights".into()));
    }
    let original = store.open_snapshot_cancellable(approved.original, cancelled)?;
    crate::qwen35::qwen4::NativeTokenizer::from_snapshots(
        &original,
        &weights,
        approved,
        WindowOpenLimits {
            max_source_bytes,
            scan_chunk_bytes,
            ..Default::default()
        },
        admission,
        cancelled,
    )
}

// Cold target inspection needs the reader even without an execution backend.
#[cfg_attr(
    not(any(feature = "cpu", feature = "cuda", feature = "hip", feature = "vulkan")),
    allow(dead_code)
)]
pub(crate) mod source;

/// Cold source selection and owner-retaining CPU materialization.
#[cfg(feature = "cpu")]
pub mod selection;

/// Original raw cache-source/staging pool. Not total model/session or host RAM.
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub fn cached_source_admission(memory: u64) -> Result<crate::resource_arbiter::TransferAdmission> {
    use crate::resource_arbiter::{
        PhysicalDeviceKey, ResourceArbiter, ResourceOwner, TransferAdmission,
    };
    let arbiter = ResourceArbiter::process_shared();
    let resource = PhysicalDeviceKey::new("host", "cache-model-source")?;
    arbiter.observe_host_backing()?;
    arbiter.register_matching(resource.clone(), memory)?;
    Ok(TransferAdmission {
        arbiter,
        resource,
        owner: ResourceOwner::new("cached-model", "sdk")?,
    })
}
