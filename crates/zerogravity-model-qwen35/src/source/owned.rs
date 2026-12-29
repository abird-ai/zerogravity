//! Original (not converted GGUF) Qwen dense-text source bindings.
//! One immutable source, verified owned or windowed sharded or single-file
//! content and caller-authorized config. Never synthesize an index.
//!
//! This is NOT a trained HF inference pathway: tokenization, BF16 numerical
//! schedules, GDN grouped Q/K→V packing, vision/MTP learned components,
//! session and GPU/SSD execution require independent source-real gates.

use super::safetensors::{QwenTextConfig, QwenTextStateBytes};
use crate::artifact::TensorInfo;
use crate::{Error, Result};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;
use zerogravity_artifacts::source_weights::SourceWeights;
use zerogravity_artifacts::source_weights::{
    VerifiedMatrix, VerifiedTensorSource, WindowWorkspace,
};
use zerogravity_core::accelerator::{EmbeddingRegion, SourceIdentity, program::MatrixAxes};
use zerogravity_core::encoding::StoredTensorEncoding;
use zerogravity_core::source::{SourceTensorRef, TensorSource};

const MAX_CONFIG: usize = 1024 * 1024;

#[cfg(feature = "cpu")]
mod fp8;

fn verified_config(config_json: &[u8], expected: &str) -> Result<QwenTextConfig> {
    zerogravity_artifacts::cache::paths::validate_digest(expected)?;
    if config_json.is_empty()
        || config_json.len() > MAX_CONFIG
        || format!("{:x}", Sha256::digest(config_json)) != expected
    {
        return Err(Error::Malformed(
            "original Qwen config content digest/length disagreement".into(),
        ));
    }
    QwenTextConfig::from_json(config_json)
}

enum Payload<'a> {
    Owned(&'a SourceWeights),
    Windowed(Box<WindowPayload>),
}

struct WindowPayload {
    matrices: BTreeMap<String, VerifiedMatrix>,
    parameters: BTreeMap<String, Box<[u8]>>,
    source: VerifiedTensorSource,
    _parameters: WindowWorkspace,
    _metadata: WindowWorkspace,
}

/// Immutable source-bound *ordinary text* view. It retains NO duplicate
/// large model allocation; the borrow cannot outlive the owner/host-RAM lease.
pub struct QwenOriginalText<'a> {
    source: Payload<'a>,
    config: QwenTextConfig,
    text_names: BTreeSet<String>,
    expected_config_sha256: String,
    other_tensor_count: usize,
}

impl<'a> QwenOriginalText<'a> {
    /// Enforce caller-authorized config and the pinned index of the *same*
    /// original owned shard allocation. Neither digest may be replaced by
    /// a synthetic alias to obtain a model eligibility claim.
    pub fn bind(
        source: &'a SourceWeights,
        config_json: &[u8],
        expected_config_sha256: &str,
        expected_index_sha256: &str,
    ) -> Result<Self> {
        zerogravity_artifacts::cache::paths::validate_digest(expected_index_sha256)?;
        if source.verified_shard_index_sha256() != Some(expected_index_sha256) {
            return Err(Error::Malformed(
                "Qwen config bound to a different or unverified source index".into(),
            ));
        }
        let config = verified_config(config_json, expected_config_sha256)?;
        let (allowed, other) =
            validate_text_headers(&config, |name| source.tensor(name), source.tensor_names())?;
        for name in &allowed {
            TensorSource::tensor(source, name)?.validate()?;
        }
        Ok(Self {
            source: Payload::Owned(source),
            config,
            text_names: allowed,
            expected_config_sha256: expected_config_sha256.into(),
            other_tensor_count: other,
        })
    }
    pub fn config(&self) -> &QwenTextConfig {
        &self.config
    }
    pub fn config_sha256(&self) -> &str {
        &self.expected_config_sha256
    }
    #[cfg(feature = "cpu")]
    pub(crate) fn source_weights(&self) -> Result<&SourceWeights> {
        match self.source {
            Payload::Owned(w) => Ok(w),
            Payload::Windowed(_) => Err(Error::Unsupported(
                "operation requires fully owned original weights".into(),
            )),
        }
    }
    /// Exact sharded bundle digest or the original single-file digest.
    pub fn source_bundle_sha256(&self) -> &str {
        match &self.source {
            Payload::Owned(w) => w
                .verified_bundle_sha256()
                .or_else(|| w.verified_single_sha256())
                .expect("verified source"),
            Payload::Windowed(w) => w.source.verified_bundle_sha256(),
        }
    }
    pub fn verified_index_sha256(&self) -> Option<&str> {
        match &self.source {
            Payload::Owned(w) => w.verified_shard_index_sha256(),
            Payload::Windowed(w) => Some(w.source.verified_shard_index_sha256()),
        }
    }
    pub fn source_identity(&self) -> SourceIdentity {
        match &self.source {
            Payload::Owned(w) => w.source_identity(),
            Payload::Windowed(w) => w.source.source_identity(),
        }
    }
    pub fn host_reserved_bytes(&self) -> Result<u64> {
        match &self.source {
            Payload::Owned(w) => w.host_reserved_bytes(),
            Payload::Windowed(w) => Ok(w.source.metadata_reserved_bytes()
                + w._parameters.bytes() as u64
                + w._metadata.bytes() as u64),
        }
    }
    pub fn window_matrix(
        &self,
        name: &str,
    ) -> Result<Option<(&VerifiedTensorSource, &VerifiedMatrix)>> {
        match &self.source {
            Payload::Owned(_) => Ok(None),
            Payload::Windowed(w) => w
                .matrices
                .get(name)
                .map(|m| Some((&w.source, m)))
                .ok_or_else(|| Error::Unsupported(format!("not a bound text matrix: {name}"))),
        }
    }
    pub fn text_tensor_count(&self) -> usize {
        self.text_names.len()
    }
    pub fn other_tensor_count(&self) -> usize {
        self.other_tensor_count
    }
    pub fn numerical_state_bytes(&self, prefix: u64) -> Result<QwenTextStateBytes> {
        self.config.numerical_state_bytes(prefix)
    }
    /// Source tensor original order: a matrix has [output,input], unlike
    /// GGUF's [input,output]. Never mutate its original TensorInfo to
    /// pretend the weights have been transposed or permuted.
    pub fn text_tensor(&self, name: &str) -> Result<SourceTensorRef<'_>> {
        if !self.text_names.contains(name) {
            return Err(Error::Unsupported(
                "not an ordinary Qwen text tensor".into(),
            ));
        }
        match &self.source {
            Payload::Owned(w) => TensorSource::tensor(*w, name),
            Payload::Windowed(w) => {
                let info = w.source.tensor_info(name)?;
                let packed_bytes = w.parameters.get(name).ok_or_else(|| {
                    Error::Unsupported("matrix requires verified row windows".into())
                })?;
                Ok(SourceTensorRef {
                    kind: info.kind,
                    shape: &info.shape,
                    packed_bytes,
                })
            }
        }
    }
    /// Build the existing *source-typed* CPU embedding view directly over
    /// original HF [vocab,hidden] bytes; this does not copy/transpose data.
    /// Embedding rows are complete contiguous packed vectors.
    pub fn embedding_region(&self, token: u32) -> Result<EmbeddingRegion<'_>> {
        let tensor = self.text_tensor("model.language_model.embed_tokens.weight")?;
        if tensor.shape.len() != 2 {
            return Err(Error::Malformed(
                "original Qwen embedding rank invalid".into(),
            ));
        }
        let vocabulary = usize::try_from(tensor.shape[0])
            .map_err(|_| Error::Limit("Qwen source vocabulary overflow".into()))?;
        let width = usize::try_from(tensor.shape[1])
            .map_err(|_| Error::Limit("Qwen source hidden width overflow".into()))?;
        let result = EmbeddingRegion {
            source_identity: self.source_identity(),
            tensor_name: "model.language_model.embed_tokens.weight",
            kind: tensor.kind,
            packed_weights: tensor.packed_bytes,
            token,
            width,
            vocabulary,
        };
        result.validate()?;
        Ok(result)
    }
}

/// Same original header closure; payload validation remains with each owner.
fn validate_text_headers<'a>(
    config: &QwenTextConfig,
    mut header: impl FnMut(&str) -> Result<&'a TensorInfo>,
    names: impl Iterator<Item = &'a str>,
) -> Result<(BTreeSet<String>, usize)> {
    let mut allowed = BTreeSet::new();
    for spec in config.tensor_specs()? {
        if !allowed.insert(spec.name.clone()) {
            return Err(Error::Malformed(
                "duplicate source-specific Qwen tensor contract".into(),
            ));
        }
        let info = header(&spec.name)?;
        spec.validate_header(info)?;
        if !matches!(
            info.kind,
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16)
                | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16)
                | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32)
        ) {
            return Err(Error::Unsupported(format!(
                "unregistered Qwen original text tensor encoding: {}",
                spec.name
            )));
        }
        let elements = info
            .shape
            .iter()
            .try_fold(1u64, |n, dim| n.checked_mul(*dim))
            .ok_or_else(|| Error::Limit("original text header shape overflow".into()))?;
        if info.shape.is_empty()
            || info.shape.contains(&0)
            || info.kind.byte_len(elements)? != info.byte_len
        {
            return Err(Error::Malformed(
                "original text header raw byte geometry".into(),
            ));
        }
    }
    let other = check_namespace(&allowed, names)?;
    Ok((allowed, other))
}

fn check_namespace<'a>(
    allowed: &BTreeSet<String>,
    names: impl Iterator<Item = &'a str>,
) -> Result<usize> {
    let mut other = 0usize;
    for name in names {
        if !allowed.contains(name) {
            if name.starts_with("model.language_model.") || name.starts_with("lm_head.") {
                return Err(Error::Malformed(format!(
                    "unregistered ordinary-text Qwen tensor: {name}"
                )));
            }
            other += 1;
        }
    }
    Ok(other)
}

/// Authenticated original text metadata over ONE sealed window source.
/// No TensorSource, LoadedQwenModel, session or executable-model permit.
pub struct QwenOriginalWindowText {
    source: VerifiedTensorSource,
    config: QwenTextConfig,
    text_names: BTreeSet<String>,
    config_sha256: String,
    other_tensors: usize,
    // Reserve before config/spec/namespace allocations; retain until metadata drops.
    _workspace: WindowWorkspace,
}
impl QwenOriginalWindowText {
    pub fn bind(
        source: VerifiedTensorSource,
        config_json: &[u8],
        expected_config_sha256: &str,
        expected_index_sha256: &str,
    ) -> Result<Self> {
        zerogravity_artifacts::cache::paths::validate_digest(expected_config_sha256)?;
        zerogravity_artifacts::cache::paths::validate_digest(expected_index_sha256)?;
        if config_json.is_empty()
            || config_json.len() > 64 * 1024
            || format!("{:x}", Sha256::digest(config_json)) != expected_config_sha256
            || source.verified_shard_index_sha256() != expected_index_sha256
        {
            return Err(Error::Malformed(
                "original window Qwen config/index pin".into(),
            ));
        }
        let workspace = source.reserve_workspace(4 * 1024 * 1024)?;
        let config = QwenTextConfig::from_json(config_json)?;
        // Bound newly owned spec/namespace metadata independently of the source.
        if config.geometry().layers.len() > 128 {
            return Err(Error::Limit(
                "original window text role metadata bound".into(),
            ));
        }
        let (text_names, other_tensors) = validate_text_headers(
            &config,
            |name| source.tensor_info(name),
            source.tensor_names(),
        )?;
        Ok(Self {
            source,
            config,
            text_names,
            config_sha256: expected_config_sha256.into(),
            other_tensors,
            _workspace: workspace,
        })
    }
    /// Keep small original parameters, not their enclosing authentication
    /// chunks. Matrices remain sealed and are read a row tile at a time.
    pub fn into_windowed_bf16(self, cancelled: &AtomicBool) -> Result<QwenOriginalText<'static>> {
        use zerogravity_core::encoding::ScalarDType;
        let source = self.source;
        let mut matrices = BTreeMap::new();
        let mut bytes = 0usize;
        for name in &self.text_names {
            let info = source.tensor_info(name)?;
            if info.shape.len() >= 2 && info.kind != StoredTensorEncoding::Scalar(ScalarDType::Bf16)
            {
                return Err(Error::Unsupported(format!("non-BF16 Qwen matrix: {name}")));
            }
            if info.shape.len() == 2 {
                matrices.insert(name.clone(), source.matrix(name, MatrixAxes::OutputInput)?);
            } else {
                let _ = source.dense_parameter(name, &info.shape)?;
                bytes = bytes
                    .checked_add(info.byte_len as usize)
                    .ok_or_else(|| Error::Limit("original parameter storage".into()))?;
            }
        }
        let charge = source.reserve_workspace(bytes)?;
        let mut parameters = BTreeMap::new();
        for name in &self.text_names {
            if matrices.contains_key(name) {
                continue;
            }
            let info = source.tensor_info(name)?;
            let parameter = source.dense_parameter(name, &info.shape)?;
            let raw = source.read_complete_parameter(&parameter, Some(cancelled))?;
            parameters.insert(name.clone(), Box::from(raw.as_slice()));
        }
        Ok(QwenOriginalText {
            source: Payload::Windowed(Box::new(WindowPayload {
                matrices,
                parameters,
                source,
                _parameters: charge,
                _metadata: self._workspace,
            })),
            config: self.config,
            text_names: self.text_names,
            expected_config_sha256: self.config_sha256,
            other_tensor_count: self.other_tensors,
        })
    }

    pub fn source(&self) -> &VerifiedTensorSource {
        &self.source
    }
    pub(crate) fn host_reserved_bytes(&self) -> u64 {
        self.source.metadata_reserved_bytes() + self._workspace.bytes() as u64
    }
    pub fn config(&self) -> &QwenTextConfig {
        &self.config
    }
    pub fn config_sha256(&self) -> &str {
        &self.config_sha256
    }
    pub fn verified_index_sha256(&self) -> &str {
        self.source.verified_shard_index_sha256()
    }
    pub fn source_bundle_sha256(&self) -> &str {
        self.source.verified_bundle_sha256()
    }
    pub fn source_identity(&self) -> SourceIdentity {
        self.source.source_identity()
    }
    pub fn text_tensor_count(&self) -> usize {
        self.text_names.len()
    }
    pub fn other_tensor_count(&self) -> usize {
        self.other_tensors
    }
    pub fn text_tensor(&self, name: &str) -> Result<&TensorInfo> {
        if !self.text_names.contains(name) {
            return Err(Error::Unsupported(
                "not an ordinary Qwen text tensor".into(),
            ));
        }
        self.source.tensor_info(name)
    }
}
