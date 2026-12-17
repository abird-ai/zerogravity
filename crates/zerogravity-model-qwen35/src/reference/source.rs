//! Cold source-bound Qwen original text CPU value adapters.
//!
//! This deliberately does NOT implement a second token loop, Qwen GDN math,
//! attention, tokenization, training-precision rounding or session state.
//! It connects authenticated original HF tensors to the SAME source-typed
//! CPU project/embed and quant source decoder used by existing GGUF math.
//! A compiled original HF tensor layout is NOT a runnable model.
use crate::accelerator::MatVecKernel;
use crate::source::owned::QwenOriginalText;
use crate::{Error, Result};
use std::collections::BTreeMap;
use zerogravity_artifacts::SourceWeights;
use zerogravity_artifacts::codecs::dequantize;
use zerogravity_cpu::source::fp8::BlockScaledE4M3;

/// One borrowed verified Safetensors allocation and exact Qwen text geometry.
/// This does not mint any new model/source identity or resource reservation.
pub struct CpuSource<'a> {
    bound: QwenOriginalText<'a>,
    fp8: BTreeMap<String, BlockScaledE4M3<'a>>,
    pub(super) host: zerogravity_core::resource_arbiter::HostAdmission,
}
impl<'a> CpuSource<'a> {
    pub fn bind(
        source: &'a SourceWeights,
        config_json: &[u8],
        expected_config_sha256: &str,
        expected_index_sha256: &str,
    ) -> Result<Self> {
        Ok(Self {
            bound: QwenOriginalText::bind(
                source,
                config_json,
                expected_config_sha256,
                expected_index_sha256,
            )?,
            fp8: BTreeMap::new(),
            host: source.host_admission()?,
        })
    }

    /// Borrow a verified single-file checkpoint. Bind and validate all
    /// dynamic weight/scale pairs once, not at every token.
    pub fn bind_dynamic_fp8(
        source: &'a SourceWeights,
        config_json: &[u8],
        expected_config_sha256: &str,
        expected_file_sha256: &str,
    ) -> Result<Self> {
        let mut fp8 = BTreeMap::new();
        let bound = QwenOriginalText::bind_single_fp8(
            source,
            config_json,
            expected_config_sha256,
            expected_file_sha256,
            |name| {
                fp8.insert(name.to_owned(), BlockScaledE4M3::bind(source, name)?);
                Ok(())
            },
        )?;
        Ok(Self {
            bound,
            fp8,
            host: source.host_admission()?,
        })
    }

    pub(super) fn is_dynamic_fp8(&self) -> bool {
        !self.fp8.is_empty()
    }

    pub(super) fn project_dynamic_fp8(&self, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        if let Some(matrix) = self.fp8.get(name) {
            return matrix.project_dynamic(input);
        }
        // Tied embedding/head and explicitly excluded GDN projections.
        self.project_with_profile(
            name,
            input,
            None,
            zerogravity_core::numerics::ProjectionContract::TorchCpuBf16Avx2,
        )
    }

    pub fn binding(&self) -> &QwenOriginalText<'a> {
        &self.bound
    }

    /// Original [output,input] HF matrix with unchanged packed source bytes.
    /// This calls the existing qualified CPU/source projection seam and
    /// source-typed optional physical provider, not a new runtime kernel.
    pub fn project(
        &self,
        tensor_name: &str,
        input: &[f32],
        provider: Option<&dyn MatVecKernel>,
    ) -> Result<Vec<f32>> {
        self.project_with_profile(
            tensor_name,
            input,
            provider,
            zerogravity_core::numerics::ProjectionContract::Source,
        )
    }

    /// Explicit numerical policy in the same original source/CPU operator.
    pub fn project_with_profile(
        &self,
        tensor_name: &str,
        input: &[f32],
        provider: Option<&dyn MatVecKernel>,
        profile: zerogravity_core::numerics::ProjectionContract,
    ) -> Result<Vec<f32>> {
        if self.is_dynamic_fp8() && !tensor_name.ends_with(".weight") {
            return Err(Error::Unsupported("not a Qwen projection weight".into()));
        }
        let tensor = self.bound.text_tensor(tensor_name)?;
        zerogravity_cpu::source::projection::output_first_projection_with_profile(
            self.bound.source_identity(),
            tensor_name,
            tensor,
            input,
            provider,
            profile,
        )
    }

    /// Contiguous original HF token embedding [vocab,hidden], borrowed from
    /// the same immutable verified source. No whole weight transposition.
    pub fn embed(&self, token: u32) -> Result<Vec<f32>> {
        zerogravity_cpu::source::source_reference_embedding(self.bound.embedding_region(token)?)
    }

    /// Exact original source vector (norm/bias/A_log) decode. FP32 CPU
    /// interpretation only; original framework intermediate-rounding remains
    /// a separate numerical acceptance gate.
    pub fn vector(&self, name: &str) -> Result<Vec<f32>> {
        let tensor = self.bound.text_tensor(name)?;
        if tensor.shape.len() != 1 {
            return Err(Error::Malformed(
                "original Qwen parameter vector rank invalid".into(),
            ));
        }
        let count = usize::try_from(tensor.shape[0])
            .map_err(|_| Error::Limit("original Qwen parameter vector width".into()))?;
        if count > 1_000_000 {
            return Err(Error::Limit(
                "original Qwen parameter vector exceeds limit".into(),
            ));
        }
        dequantize(tensor.kind, tensor.packed_bytes, count)
    }
}
