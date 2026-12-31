//! One immutable original source allocation and bounded cold decoding.
use crate::artifact::{Artifact, ArtifactFormat, ArtifactInfo, TensorInfo};
use crate::codecs::dequantize;
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub use crate::verified_shards::{ExpectedSourceShard, SourceOpenLimits, VerifiedShardPlan};
use crate::{Error, Result};
use std::{collections::HashMap, ops::Range, path::Path};
use zerogravity_core::accelerator::{EmbeddingRegion, SourceIdentity};
use zerogravity_core::encoding::{QuantScheme, ScalarDType, StoredTensorEncoding};
use zerogravity_core::resource_arbiter::GlobalResourceLease;
use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest, TransferAdmission};

const MAX_GGUF_SOURCE: u64 = 4 * 1024 * 1024 * 1024;

#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
mod tensor_window;
#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub use tensor_window::{
    GatheredRows, ParameterWindow, ProjectionWindow, SourceOwnerWitness, TensorWindow,
    VerifiedExperts, VerifiedGather, VerifiedLookup, VerifiedMatrix, VerifiedParameter,
    VerifiedProjection, VerifiedTensorSource, VerifiedWindowPlan, WindowCacheStats, WindowModel,
    WindowOpenLimits, WindowProjector, WindowStateImport, WindowSwiGlu, WindowWeight,
    WindowWorkspace,
};

#[cfg(all(feature = "cache", target_os = "linux"))]
struct ProjectionCache {
    projections: Vec<VerifiedProjection>,
    bytes: usize,
    _directory: WindowWorkspace,
}

/// One source identity, possibly backed by several independently verified
/// immutable allocations. Unadmitted local GGUF remains capped at 4 GiB.
enum SourceStorage {
    Gguf {
        bytes: Vec<u8>,
        /// Dense weight name → external F32 scale in the same allocation.
        scales: HashMap<String, Range<usize>>,
    },
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    Safetensors(Vec<Vec<u8>>),
    #[cfg(all(feature = "cache", target_os = "linux"))]
    GgufWindows(
        VerifiedTensorSource,
        std::sync::OnceLock<Box<ProjectionCache>>,
    ),
}
impl SourceStorage {
    fn total_bytes(&self) -> usize {
        match self {
            Self::Gguf { bytes, .. } => bytes.len(),
            #[cfg(all(feature = "cache", target_os = "linux"))]
            Self::GgufWindows(source, _) => source.source_bytes() as usize,
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Self::Safetensors(shards) => shards.iter().map(Vec::len).sum(),
        }
    }
    fn file(&self, shard: usize) -> Option<&[u8]> {
        match self {
            Self::Gguf { bytes, .. } if shard == 0 => Some(bytes),
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            Self::Safetensors(shards) => shards.get(shard).map(Vec::as_slice),
            _ => None,
        }
    }
}
pub struct SourceWeights {
    source_identity: SourceIdentity,
    source: SourceStorage,
    #[cfg(feature = "state-checkpoint")]
    gguf_digest: std::sync::OnceLock<[u8; 32]>,
    tensors: HashMap<String, TensorInfo>,
    /// Each tensor binds one exact immutable owned file allocation.
    shards: HashMap<String, usize>,
    architecture: String,
    /// Exact independently authenticated index of the owned ORIGINAL
    /// Safetensors shard collection. GGUF has none. This provenance is
    /// published only by the verified_shards cold transaction.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    verified_shard_index_sha256: Option<String>,
    /// Authenticated source bundle digest covers the pinned index SHA256 and
    /// every exact owned shard basename, length and whole-file SHA256.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    verified_bundle_sha256: Option<String>,
    /// Digest of an exact single-file Safetensors owner, not a shard index.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    verified_single_sha256: Option<String>,
    _memory: Option<GlobalResourceLease>,
}

// Physical GGML coordinates. Output rows include the expert-plane offset.
#[derive(Clone, Copy)]
enum ScaleAxis {
    Scalar,
    Output,
    Expert,
}

fn gguf_scale_axis(w: &TensorInfo, t: &TensorInfo, allow_experts: bool) -> Result<ScaleAxis> {
    let invalid = || Error::Malformed(format!("invalid GGUF output scale '{}'", t.name));
    if w.name == ".weight"
        || w.shape.contains(&0)
        || t.kind != StoredTensorEncoding::Scalar(ScalarDType::F32)
        || !(1..=4).contains(&t.shape.len())
        || t.shape.iter().skip(2).any(|&n| n != 1)
    {
        return Err(invalid());
    }
    // GGML pads unused axes with ones. A routed vector indexes experts,
    // never channels, including when both dimensions have the same size.
    let first = t.shape[0];
    let second = t.shape.get(1).copied().unwrap_or(1);
    match w.shape.as_slice() {
        [_, rows] => match (first, second) {
            (1, 1) => Ok(ScaleAxis::Scalar),
            (n, 1) if n == *rows => Ok(ScaleAxis::Output),
            _ => Err(invalid()),
        },
        [_, rows, experts] if allow_experts => match (first, second) {
            (1, 1) => Ok(ScaleAxis::Scalar),
            (n, 1) if n == *experts => Ok(ScaleAxis::Expert),
            (n, e) if n == *rows && e == *experts => Ok(ScaleAxis::Output),
            _ => Err(invalid()),
        },
        _ => Err(Error::Unsupported(format!(
            "unsupported scaled weight '{}'",
            w.name
        ))),
    }
}

fn validate_gguf_factors(bytes: &[u8]) -> Result<()> {
    if bytes
        .as_chunks::<4>()
        .0
        .iter()
        .any(|&b| !f32::from_le_bytes(b).is_finite())
    {
        return Err(Error::Malformed("nonfinite GGUF output scale".into()));
    }
    Ok(())
}

fn validate_gguf_codes(w: &TensorInfo, data: &[u8]) -> Result<()> {
    let valid = match w.kind {
        StoredTensorEncoding::Quantized(QuantScheme::NvFp4) => data
            .as_chunks::<36>()
            .0
            .iter()
            .all(|b| b[..4].iter().all(|&d| d < 127)),
        StoredTensorEncoding::F8E4M3 => data.iter().all(|code| code & 127 != 127),
        _ => unreachable!("GGML scale-required types"),
    };
    if !valid {
        return Err(Error::Malformed(format!(
            "invalid GGUF codes in '{}'",
            w.name
        )));
    }
    Ok(())
}

/// Only the directory reparsed from the owned bytes may issue bindings.
/// Corresponding ranges were checked for overflow, overlap and EOF by parse_gguf.
fn bind_gguf_scales(
    tensors: &HashMap<String, TensorInfo>,
    source: &[u8],
) -> Result<HashMap<String, Range<usize>>> {
    let range = |t: &TensorInfo| t.byte_offset as usize..(t.byte_offset + t.byte_len) as usize;
    let mut scales = HashMap::new();
    for t in tensors.values().filter(|t| t.uses_gguf_scaling()) {
        if t.name.ends_with(".input_scale") {
            return Err(Error::Unsupported("GGUF input scaling".into()));
        }
        if let Some(stem) = t.name.strip_suffix(".scale") {
            let name = format!("{stem}.weight");
            let w = tensors
                .get(&name)
                .ok_or_else(|| Error::Malformed(format!("orphan GGUF scale '{}'", t.name)))?;
            // A stored F8 filter has one contiguous plane per output channel.
            // Retain its physical axes; it is not a dense or routed matrix.
            if let [_, _, _, channels] = w.shape.as_slice()
                && w.kind == StoredTensorEncoding::F8E4M3
            {
                if stem.is_empty()
                    || w.shape.contains(&0)
                    || t.kind != StoredTensorEncoding::Scalar(ScalarDType::F32)
                    || t.shape != [*channels]
                {
                    return Err(Error::Malformed(format!(
                        "invalid GGUF filter scale '{}'",
                        t.name
                    )));
                }
            } else {
                gguf_scale_axis(w, t, false)?;
            }
            validate_gguf_factors(&source[range(t)])?;
            scales.insert(name, range(t));
        }
    }
    for w in tensors.values().filter(|w| w.kind.requires_ggml_scale()) {
        if !scales.contains_key(&w.name) {
            return Err(Error::Malformed(format!(
                "missing GGUF output scale for '{}'",
                w.name
            )));
        }
        validate_gguf_codes(w, &source[range(w)])?;
    }
    Ok(scales)
}

impl std::fmt::Debug for SourceWeights {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SourceWeights")
            .field("source_identity", &self.source_identity)
            .field("source_bytes", &self.source.total_bytes())
            .field("tensors", &self.tensors)
            .field("architecture", &self.architecture)
            .finish_non_exhaustive()
    }
}

impl SourceWeights {
    pub fn open(path: &Path) -> Result<Self> {
        Self::from_inspected_artifact(Artifact::open(path)?)
    }

    /// Materialize the original inspected descriptor. A routing metadata view
    /// is not trusted if its tensor table changed before the owned copy.
    pub fn from_inspected_artifact(parsed: Artifact) -> Result<Self> {
        Self::materialize_gguf(parsed, None)
    }

    /// Charge the actual extent before copying and retain that charge with
    /// the owned bytes, even when they outlive a planner or serving alias.
    pub fn from_admitted_gguf(parsed: Artifact, admission: &TransferAdmission) -> Result<Self> {
        let memory = Self::admit_gguf(parsed.info.file_len, admission)?;
        Self::materialize_gguf(parsed, Some(memory))
    }

    /// Authenticate the entire unscaled GGUF before exposing metadata. The
    /// source retains the admitted directory and extents, not the payload.
    #[cfg(all(feature = "cache", target_os = "linux"))]
    pub fn from_windowed_gguf(
        plan: VerifiedWindowPlan,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<Self> {
        usize::try_from(plan.source_bytes())
            .map_err(|_| Error::Limit("GGUF source length".into()))?;
        let source = plan.open_cancellable(cancelled)?;
        let architecture = source
            .gguf_architecture()
            .ok_or_else(|| Error::Unsupported("expected GGUF windows".into()))?
            .to_owned();
        Ok(Self {
            source_identity: source.source_identity(),
            source: SourceStorage::GgufWindows(source, Default::default()),
            #[cfg(feature = "state-checkpoint")]
            gguf_digest: std::sync::OnceLock::new(),
            tensors: HashMap::new(),
            shards: HashMap::new(),
            architecture,
            verified_shard_index_sha256: None,
            verified_bundle_sha256: None,
            verified_single_sha256: None,
            _memory: None,
        })
    }

    #[cfg(all(feature = "cache", target_os = "linux"))]
    pub fn gguf_windows(&self) -> Option<&VerifiedTensorSource> {
        match &self.source {
            SourceStorage::GgufWindows(source, _) => Some(source),
            _ => None,
        }
    }

    fn materialize_gguf(parsed: Artifact, memory: Option<GlobalResourceLease>) -> Result<Self> {
        Self::validate_gguf_info(&parsed.info)?;
        let maximum = match &memory {
            Some(lease) => lease.reserved_bytes()?,
            None => MAX_GGUF_SOURCE,
        };
        let expected = parsed.info.tensors.clone();
        let architecture = parsed.info.architecture.clone();
        // Materialize through the SAME opened file descriptor and reparse
        // tensor metadata from those exact bytes.
        let (info, source) = parsed.into_bounded_source(maximum)?;
        if info.architecture != architecture
            || info.tensors.len() != expected.len()
            || info.tensors.iter().zip(&expected).any(|(a, b)| {
                a.name != b.name
                    || a.shape != b.shape
                    || a.kind != b.kind
                    || a.byte_offset != b.byte_offset
                    || a.byte_len != b.byte_len
            })
        {
            return Err(Error::State(
                "inspected source tensor metadata changed before materialization".into(),
            ));
        }
        Self::from_owned_source(info, source, memory)
    }

    /// Directory eligibility only. The copying owner enforces its byte limit.
    pub fn validate_gguf_info(info: &ArtifactInfo) -> Result<()> {
        if info.format != ArtifactFormat::Gguf {
            return Err(Error::Unsupported(
                "direct source materialization requires GGUF v3".into(),
            ));
        }
        if info.gguf_split.is_some() {
            return Err(Error::Unsupported(
                "GGUF split requires the complete verified family".into(),
            ));
        }
        Ok(())
    }

    /// The cache digest authenticates the actual immutable owned allocation,
    /// before the same source issuer used by ordinary open can run. It grants
    /// neither trained-model eligibility nor a new runtime/source identity.
    /// The caller's existing resource domain retains exactly the raw source
    /// byte charge until this source drops; metadata/allocator/host-wide memory
    /// are outside that scoped reservation.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn from_verified_artifact(
        parsed: Artifact,
        expected_bytes: u64,
        expected_sha256: &str,
        admission: &crate::cache::TransferAdmission,
    ) -> Result<Self> {
        Self::validate_gguf_info(&parsed.info)?;
        let memory = Self::admit_gguf(expected_bytes, admission)?;
        let (info, source) = parsed.into_verified_bounded_source(
            memory.reserved_bytes()?,
            expected_bytes,
            expected_sha256,
        )?;
        Self::from_owned_source(info, source, Some(memory))
    }

    /// Authenticated tensor-only GGUF export, without model metadata.
    /// Framework tensor names up to 128 bytes are preserved verbatim.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn from_verified_gguf_tensors(
        file: &std::fs::File,
        expected_bytes: u64,
        expected_sha256: &str,
        admission: &crate::cache::TransferAdmission,
    ) -> Result<Self> {
        let memory = Self::admit_gguf(expected_bytes, admission)?;
        let source = crate::artifact::copy_verified_file(
            file,
            expected_bytes,
            expected_sha256,
            MAX_GGUF_SOURCE,
        )?;
        let info = crate::artifact::parse_gguf_tensors(&source)?;
        Self::from_owned_source(info, source, Some(memory))
    }

    fn admit_gguf(
        expected_bytes: u64,
        admission: &TransferAdmission,
    ) -> Result<GlobalResourceLease> {
        if admission.resource.backend != "host" {
            return Err(Error::State("GGUF requires a host reservation".into()));
        }
        admission
            .arbiter
            .check_host_cold_allocation(expected_bytes)?;
        admission.arbiter.admit(
            &admission.resource,
            admission.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::ImmutableWeights,
                bytes: expected_bytes,
            }],
        )
    }

    fn from_owned_source(
        info: ArtifactInfo,
        source: Vec<u8>,
        _memory: Option<GlobalResourceLease>,
    ) -> Result<Self> {
        // An inspected directory cannot vouch for the eventual owned bytes.
        Self::validate_gguf_info(&info)?;
        let shards = info.tensors.iter().map(|t| (t.name.clone(), 0)).collect();
        let tensors = info
            .tensors
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        let scales = bind_gguf_scales(&tensors, &source)?;
        Ok(Self {
            source_identity: SourceIdentity::for_new_allocation()?,
            source: SourceStorage::Gguf {
                bytes: source,
                scales,
            },
            #[cfg(feature = "state-checkpoint")]
            gguf_digest: std::sync::OnceLock::new(),
            tensors,
            shards,
            architecture: info.architecture.unwrap_or_default(),
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            verified_shard_index_sha256: None,
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            verified_bundle_sha256: None,
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            verified_single_sha256: None,
            _memory,
        })
    }

    /// The only materialization seam for indexed source shards.
    /// Verification and admission are owned by the original verified_shards
    /// module; this constructs no second issuer or model/runtime state.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub(crate) fn from_verified_shard_storage(
        source: Vec<Vec<u8>>,
        tensors: HashMap<String, TensorInfo>,
        shards: HashMap<String, usize>,
        verified_index_sha256: String,
        verified_bundle_sha256: String,
        memory: GlobalResourceLease,
    ) -> Result<Self> {
        // Only internal verified_shards may construct this source. The SHA
        // is not a user-visible reassignment facility or secondary ID.
        Ok(Self {
            source_identity: SourceIdentity::for_new_allocation()?,
            source: SourceStorage::Safetensors(source),
            #[cfg(feature = "state-checkpoint")]
            gguf_digest: std::sync::OnceLock::new(),
            tensors,
            shards,
            architecture: String::new(),
            verified_shard_index_sha256: Some(verified_index_sha256),
            verified_bundle_sha256: Some(verified_bundle_sha256),
            verified_single_sha256: None,
            _memory: Some(memory),
        })
    }

    /// A complete single-file Safetensors source; authenticate the actual
    /// owned bytes from the original opened descriptor. No synthetic index
    /// and no inference eligibility inferred from successful ingestion.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub(crate) fn from_verified_single_safetensors(
        file: &std::fs::File,
        expected_bytes: u64,
        expected_sha256: &str,
        maximum: u64,
        admission: &crate::cache::TransferAdmission,
    ) -> Result<Self> {
        use std::io::Read;

        // The first single-file owner uses a deliberately smaller directory
        // envelope than the generic inspector. Price the owned bytes and
        // directory (including parsing temporaries) before allocating either.
        if expected_bytes > maximum || expected_bytes < 10 {
            return Err(Error::Limit("single source byte extent".into()));
        }
        let mut prefix = [0; 8];
        crate::artifact::positioned_reader(file)?.read_exact(&mut prefix)?;
        let header = u64::from_le_bytes(prefix);
        if header == 0 || header > 1024 * 1024 || header > expected_bytes - 8 {
            return Err(Error::Limit("single source directory extent".into()));
        }
        let memory = admission.arbiter.admit(
            &admission.resource,
            admission.owner.clone(),
            &[
                AllocationRequest {
                    kind: AllocationClass::ImmutableWeights,
                    bytes: expected_bytes,
                },
                AllocationRequest {
                    kind: AllocationClass::Other,
                    bytes: 16 * header + 64 * 1024,
                },
            ],
        )?;
        let source =
            crate::artifact::copy_verified_file(file, expected_bytes, expected_sha256, maximum)?;
        // Only the authenticated owned snapshot establishes geometry. Do not
        // let a changed length invalidate the directory admission.
        if source[..8] != prefix {
            return Err(Error::Malformed("single source directory changed".into()));
        }
        let info = crate::artifact::parse_safetensors(
            &mut std::io::Cursor::new(source.as_slice()),
            expected_bytes,
        )?;
        let shards = info.tensors.iter().map(|t| (t.name.clone(), 0)).collect();
        let tensors = info
            .tensors
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        Ok(Self {
            source_identity: SourceIdentity::for_new_allocation()?,
            source: SourceStorage::Safetensors(vec![source]),
            #[cfg(feature = "state-checkpoint")]
            gguf_digest: std::sync::OnceLock::new(),
            tensors,
            shards,
            architecture: String::new(),
            verified_shard_index_sha256: None,
            verified_bundle_sha256: None,
            verified_single_sha256: Some(expected_sha256.to_owned()),
            _memory: Some(memory),
        })
    }

    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn verified_single_sha256(&self) -> Option<&str> {
        self.verified_single_sha256.as_deref()
    }

    /// No inferred free memory or alternate host for unadmitted weights.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn host_admission(&self) -> Result<zerogravity_core::resource_arbiter::HostAdmission> {
        self.host_reservation()?.host_admission()
    }

    /// Current charge of the source lease, including any directory envelope.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn host_reserved_bytes(&self) -> Result<u64> {
        self.host_reservation()?.reserved_bytes()
    }

    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    fn host_reservation(&self) -> Result<&GlobalResourceLease> {
        self._memory
            .as_ref()
            .ok_or_else(|| Error::State("source has no host reservation".into()))
    }

    /// Identity of this immutable loaded model allocation for safe GPU
    /// residency/cache lookup. Loading the same pathname again gets a new ID.
    pub fn source_identity(&self) -> SourceIdentity {
        self.source_identity
    }

    /// Exact owned GGUF content identity, computed once on explicit cold use.
    /// Source identity and verified model eligibility remain independent.
    #[cfg(feature = "state-checkpoint")]
    pub fn gguf_content_sha256(&self) -> Result<[u8; 32]> {
        use sha2::{Digest, Sha256};
        match &self.source {
            SourceStorage::Gguf { bytes, .. } => Ok(*self
                .gguf_digest
                .get_or_init(|| Sha256::digest(bytes).into())),
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            _ => Err(Error::Unsupported(
                "checkpoint requires an owned GGUF source".into(),
            )),
        }
    }

    /// Complete source extent including headers, not resident memory.
    pub fn source_len(&self) -> usize {
        self.source.total_bytes()
    }

    /// Borrow exact *owned* tensor names, not index/path claims. Useful
    /// for detecting forbidden unexpected family-specific weights.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        let names = self.tensors.keys().map(String::as_str);
        #[cfg(all(feature = "cache", target_os = "linux"))]
        let names = names.chain(
            self.gguf_windows()
                .into_iter()
                .flat_map(VerifiedTensorSource::tensor_names),
        );
        names
    }

    /// Original pinned index digest of this *owned* safetensors collection,
    /// or None for an ordinary GGUF allocation. This is provenance only;
    /// it never substitutes family numerical or tokenizer qualification.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn verified_shard_index_sha256(&self) -> Option<&str> {
        self.verified_shard_index_sha256.as_deref()
    }

    /// Exact authenticated source bundle digest, unlike an index-only hash.
    /// The latter does not identify learned weight BYTES. Never substitute
    /// this hash for an external numerical reference or model permit.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn verified_bundle_sha256(&self) -> Option<&str> {
        self.verified_bundle_sha256.as_deref()
    }

    pub fn has_gguf_scales(&self) -> bool {
        matches!(&self.source, SourceStorage::Gguf { scales, .. } if !scales.is_empty())
    }

    /// Little-endian F32 multipliers, scalar or per output channel.
    /// Dense dots scale after reduction. Never inferred from SafeTensors.
    pub fn gguf_projection_scale(&self, name: &str) -> Option<&[[u8; 4]]> {
        match &self.source {
            SourceStorage::Gguf { bytes, scales } if !scales.is_empty() => {
                Some(bytes[scales.get(name)?.clone()].as_chunks().0)
            }
            _ => None,
        }
    }

    /// Decode one F8 lookup row or filter channel, never a projection dot.
    /// The last GGML axis selects the output; retain the source's inner order.
    pub fn gguf_f8_channel(&self, name: &str, index: usize, out: &mut [f32]) -> Result<()> {
        let info = self.tensor(name)?;
        let scales = self
            .gguf_projection_scale(name)
            .filter(|_| info.kind == StoredTensorEncoding::F8E4M3)
            .ok_or_else(|| Error::Unsupported("expected a scaled GGUF F8 weight".into()))?;
        let channels = info.shape[info.shape.len() - 1] as usize;
        let bytes = self.bytes(info)?;
        let width = bytes.len() / channels;
        if index >= channels || out.len() != width {
            return Err(Error::Malformed("GGUF F8 channel extent".into()));
        }
        let scale = f32::from_le_bytes(scales[if scales.len() == 1 { 0 } else { index }]);
        let plane = &bytes[index * width..(index + 1) * width];
        for (v, decoded) in out
            .iter_mut()
            .zip(crate::codecs::scaled_e4m3fn(plane, scale))
        {
            *v = decoded;
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed("nonfinite GGUF F8 channel".into()));
        }
        Ok(())
    }

    pub fn gguf_scaled_weights(&self) -> impl Iterator<Item = &str> {
        let scales = match &self.source {
            SourceStorage::Gguf { scales, .. } => Some(scales),
            #[cfg(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            _ => None,
        };
        scales
            .into_iter()
            .flat_map(|scales| scales.keys().map(String::as_str))
    }

    fn require_unscaled(&self, name: &str) -> Result<()> {
        if self.gguf_projection_scale(name).is_some() {
            return Err(Error::Unsupported(format!(
                "'{name}' needs a scaled GGUF projection"
            )));
        }
        Ok(())
    }

    pub fn contains(&self, key: &str) -> bool {
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if let Some(source) = self.gguf_windows() {
            return source.tensor_info(key).is_ok();
        }
        self.tensors.contains_key(key)
    }

    pub fn tensor(&self, key: &str) -> Result<&TensorInfo> {
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if let Some(windows) = self.gguf_windows() {
            return windows.tensor_info(key);
        }
        self.tensors
            .get(key)
            .ok_or_else(|| Error::Malformed(format!("required source tensor '{key}' missing")))
    }

    /// Borrow original packed bytes from THIS immutable source allocation.
    /// Pair with tensor metadata/source identity; no expansion or copy occurs.
    pub fn tensor_bytes(&self, key: &str) -> Result<&[u8]> {
        self.bytes(self.tensor(key)?)
    }

    pub fn bytes<'a>(&'a self, t: &TensorInfo) -> Result<&'a [u8]> {
        let offset =
            usize::try_from(t.byte_offset).map_err(|_| Error::Limit("offset too large".into()))?;
        let len =
            usize::try_from(t.byte_len).map_err(|_| Error::Limit("tensor too large".into()))?;
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::Limit("tensor byte range overflow".into()))?;
        let owned = self.tensor(&t.name)?;
        if owned.kind != t.kind
            || owned.shape != t.shape
            || owned.byte_offset != t.byte_offset
            || owned.byte_len != t.byte_len
        {
            return Err(Error::Malformed(
                "foreign tensor metadata for owned source".into(),
            ));
        }
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if self.gguf_windows().is_some() {
            return Err(Error::Unsupported(
                "GGUF windows do not provide whole borrowed tensors".into(),
            ));
        }
        let shard = *self
            .shards
            .get(&t.name)
            .ok_or_else(|| Error::State("owned tensor missing shard binding".into()))?;
        self.source
            .file(shard)
            .and_then(|bytes| bytes.get(offset..end))
            .ok_or_else(|| Error::Malformed(format!("tensor '{}' extends beyond source", t.name)))
    }

    /// Source-only admission for original indexed safetensors. No model
    /// family gains trained numerical support by constructing a source.
    #[cfg(all(
        feature = "cache",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn prepare_verified_shards(
        index_json: &[u8],
        expected_index_sha256: &str,
        shards: Vec<ExpectedSourceShard>,
        limits: SourceOpenLimits,
        admission: &crate::cache::TransferAdmission,
    ) -> Result<VerifiedShardPlan> {
        VerifiedShardPlan::prepare(index_json, expected_index_sha256, shards, limits, admission)
    }

    fn decode_parameter(&self, t: &TensorInfo, count: usize) -> Result<Vec<f32>> {
        #[cfg(all(feature = "cache", target_os = "linux"))]
        if let Some(source) = self.gguf_windows() {
            let parameter = source.dense_parameter(&t.name, &t.shape)?;
            let window = source.read_complete_parameter(&parameter, None)?;
            return dequantize(t.kind, window.as_slice(), count);
        }
        dequantize(t.kind, self.bytes(t)?, count)
    }

    pub fn vector(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor(name)?;
        if t.shape.len() != 1 {
            return Err(Error::Malformed(format!("tensor {name} must be vector")));
        }
        let count =
            usize::try_from(t.shape[0]).map_err(|_| Error::Limit("vector too large".into()))?;
        if count > 1_000_000 {
            return Err(Error::Limit("reference vector too large".into()));
        }
        self.decode_parameter(t, count)
    }

    pub fn embedding_region<'a>(
        &'a self,
        token: u32,
        name: &'a str,
    ) -> Result<EmbeddingRegion<'a>> {
        self.require_unscaled(name)?;
        let t = self.tensor(name)?;
        if t.shape.len() != 2 {
            return Err(Error::Malformed("token embedding rank invalid".into()));
        }
        let r = EmbeddingRegion {
            source_identity: self.source_identity(),
            tensor_name: name,
            kind: t.kind,
            packed_weights: self.bytes(t)?,
            token,
            width: usize::try_from(t.shape[0])
                .map_err(|_| Error::Limit("embedding width".into()))?,
            vocabulary: usize::try_from(t.shape[1])
                .map_err(|_| Error::Limit("embedding vocabulary".into()))?,
        };
        r.validate()?;
        Ok(r)
    }

    /// Small dense convolution matrices only (not arbitrary model weights).
    pub fn matrix_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.require_unscaled(name)?;
        let t = self.tensor(name)?;
        if t.shape.len() != 2 || t.shape.iter().product::<u64>() > 100_000 {
            return Err(Error::Limit(
                "matrix_f32 only accepts small 2D tensors".into(),
            ));
        }
        let count = (t.shape[0] * t.shape[1]) as usize;
        self.decode_parameter(t, count)
    }

    pub fn architecture(&self) -> &str {
        &self.architecture
    }
}

impl zerogravity_core::source::TensorSource for SourceWeights {
    fn source_identity(&self) -> SourceIdentity {
        self.source_identity()
    }
    fn tensor(&self, name: &str) -> Result<zerogravity_core::source::SourceTensorRef<'_>> {
        self.require_unscaled(name)?;
        let info = self.tensor(name)?;
        let tensor = zerogravity_core::source::SourceTensorRef {
            kind: info.kind,
            shape: &info.shape,
            packed_bytes: self.bytes(info)?,
        };
        tensor.validate()?;
        Ok(tensor)
    }

    fn gguf_scaled_projection(
        &self,
        name: &str,
    ) -> Result<Option<zerogravity_core::source::GgufScaledProjectionRef<'_>>> {
        use zerogravity_core::source::{GgufScaledProjectionRef, SourceTensorRef};
        let Some(scale) = self.gguf_projection_scale(name) else {
            return Ok(None);
        };
        let info = self.tensor(name)?;
        if info.shape.len() != 2 {
            return Err(Error::Unsupported(
                "GGUF filter is not a dense projection".into(),
            ));
        }
        Ok(Some(GgufScaledProjectionRef {
            weight: SourceTensorRef {
                kind: info.kind,
                shape: &info.shape,
                packed_bytes: self.bytes(info)?,
            },
            scale,
        }))
    }
}

#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
mod parameter_binding;
