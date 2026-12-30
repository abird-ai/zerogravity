//! Cold source-bound Qwen original text CPU value adapters.
//!
//! This deliberately does NOT implement a second token loop, Qwen GDN math,
//! attention, tokenization, training-precision rounding or session state.
//! It connects authenticated original HF tensors to the SAME source-typed
//! CPU project/embed and quant source decoder used by existing GGUF math.
//! A compiled original HF tensor layout is NOT a runnable model.
use crate::accelerator::MatVecKernel;
use crate::source::owned::{QwenOriginalText, QwenOriginalWindowText};
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;
use zerogravity_artifacts::SourceWeights;
use zerogravity_artifacts::codecs::dequantize;
use zerogravity_core::encoding::{ScalarDType, StoredTensorEncoding};
use zerogravity_core::source::{SourceTensorRef, TensorSource};
use zerogravity_cpu::source::fp8::BlockScaledE4M3;

/// One verified Safetensors owner and exact Qwen text geometry.
pub struct CpuSource<'a> {
    bound: QwenOriginalText<'a>,
    fp8: BTreeMap<String, BlockScaledE4M3<'a>>,
    indexed_bf16: bool,
    mtp: bool,
    pub(super) host: zerogravity_core::resource_arbiter::HostAdmission,
}
impl<'a> CpuSource<'a> {
    pub fn bind(
        source: &'a SourceWeights,
        config_json: &[u8],
        expected_config_sha256: &str,
        expected_index_sha256: &str,
    ) -> Result<Self> {
        Self::bind_indexed(
            source,
            config_json,
            expected_config_sha256,
            expected_index_sha256,
            false,
        )
    }

    /// The indexed CPU worker uses BF16 matrices, with the original
    /// scalar/vector parameters (including FP32 GDN coefficients) intact.
    pub fn bind_indexed_bf16(
        source: &'a SourceWeights,
        config_json: &[u8],
        expected_config_sha256: &str,
        expected_index_sha256: &str,
    ) -> Result<Self> {
        Self::bind_indexed(
            source,
            config_json,
            expected_config_sha256,
            expected_index_sha256,
            true,
        )
    }

    fn bind_indexed(
        source: &'a SourceWeights,
        config_json: &[u8],
        expected_config_sha256: &str,
        expected_index_sha256: &str,
        require_bf16: bool,
    ) -> Result<Self> {
        let bound = QwenOriginalText::bind(
            source,
            config_json,
            expected_config_sha256,
            expected_index_sha256,
        )?;
        // The generic indexed binding also accepts F16 and F32 matrices.
        let mut indexed_bf16 = true;
        for spec in bound.config().tensor_specs()? {
            if spec.shape.len() >= 2
                && bound.text_tensor(&spec.name)?.kind
                    != StoredTensorEncoding::Scalar(ScalarDType::Bf16)
            {
                if require_bf16 {
                    return Err(Error::Unsupported(format!(
                        "non-BF16 Qwen matrix: {}",
                        spec.name
                    )));
                }
                indexed_bf16 = false;
                break;
            }
        }
        Ok(Self {
            bound,
            fp8: BTreeMap::new(),
            indexed_bf16,
            mtp: false,
            host: source.host_admission()?,
        })
    }

    /// Sealed matrices, compact parameters and state share the original
    /// host owner. No whole-file materialization or inferred fallback.
    pub fn bind_windowed_bf16(
        source: QwenOriginalWindowText,
        cancelled: &AtomicBool,
    ) -> Result<CpuSource<'static>> {
        let host = source.source().host_admission()?;
        Ok(CpuSource {
            bound: source.into_windowed_bf16(cancelled)?,
            indexed_bf16: true,
            host,
            fp8: BTreeMap::new(),
            mtp: false,
        })
    }

    pub(super) fn project_windowed(
        &self,
        name: &str,
        input: &[f32],
        cancelled: Option<&AtomicBool>,
    ) -> Result<Option<Vec<f32>>> {
        let Some((source, matrix)) = self.bound.window_matrix(name)? else {
            return Ok(None);
        };
        let tile = matrix.tile_rows(8 << 20, matrix.rows());
        zerogravity_cpu::source::window_projection::project_output_first(
            source,
            matrix,
            input,
            zerogravity_core::numerics::ProjectionContract::TorchCpuBf16Avx2,
            tile,
            cancelled,
        )
        .map(Some)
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
            indexed_bf16: false,
            mtp: false,
            host: source.host_admission()?,
        })
    }

    /// Windowed projections require additional staging credit after draft
    /// admission. Only owned weights can admit a complete pair up front.
    pub fn supports_decode_pair(&self) -> bool {
        self.indexed_bf16 && !self.mtp && self.bound.source_weights().is_ok()
    }

    pub(super) fn is_indexed_bf16(&self) -> bool {
        self.indexed_bf16
    }

    pub(super) fn is_dynamic_fp8(&self) -> bool {
        !self.fp8.is_empty()
    }

    pub(super) fn project_dynamic_fp8(
        &self,
        name: &str,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>> {
        if let Some(matrix) = self.fp8.get(name) {
            return matrix.project_dynamic_rows(input, rows);
        }
        // Tied embedding/head and explicitly excluded GDN projections.
        if rows == 1 {
            return self.project_with_profile(
                name,
                input,
                None,
                zerogravity_core::numerics::ProjectionContract::TorchCpuBf16Avx2,
            );
        }
        zerogravity_cpu::numerics::torch_cpu::projection::project_bf16_rows(
            self.bound.source_identity(),
            self.bound.text_tensor(name)?,
            input,
            rows,
        )
    }

    /// Validate the trained roles in the same sealed indexed source; no new weights.
    pub fn with_diagnostic_mtp(mut self) -> Result<Self> {
        if self.bound.verified_index_sha256().is_none() || self.is_dynamic_fp8() {
            return Err(Error::Unsupported(
                "Qwen MTP requires the indexed BF16 source".into(),
            ));
        }
        let specs = self.bound.config().mtp_specs()?;
        let source = self.bound.source_weights()?;
        for spec in &specs {
            spec.validate_header(source.tensor(&spec.name)?)?;
            let tensor = TensorSource::tensor(source, &spec.name)?;
            if tensor.kind != StoredTensorEncoding::Scalar(ScalarDType::Bf16) {
                return Err(Error::Unsupported(format!(
                    "non-BF16 Qwen MTP role: {}",
                    spec.name
                )));
            }
            tensor.validate()?;
        }
        if source
            .tensor_names()
            .filter(|name| name.starts_with("mtp."))
            .count()
            != specs.len()
        {
            return Err(Error::Unsupported(
                "unexpected Qwen MTP source roles".into(),
            ));
        }
        self.mtp = true;
        Ok(self)
    }

    pub(super) fn has_mtp(&self) -> bool {
        self.mtp
    }

    fn diagnostic_tensor(&self, name: &str) -> Result<SourceTensorRef<'_>> {
        if self.mtp && name.starts_with("mtp.") {
            TensorSource::tensor(self.bound.source_weights()?, name)
        } else {
            self.bound.text_tensor(name)
        }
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
        let tensor = self.diagnostic_tensor(tensor_name)?;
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
        const NAME: &str = "model.language_model.embed_tokens.weight";
        if let Some((source, matrix)) = self.bound.window_matrix(NAME)? {
            let row = token as usize;
            if row >= matrix.rows() {
                return Err(Error::Malformed(
                    "embedding token outside vocabulary".into(),
                ));
            }
            let expected = crate::accelerator::program::SourceTensor {
                source: source.source_identity(),
                name: NAME.into(),
                kind: matrix.tensor().kind,
                axes: matrix.axes(),
                columns: matrix.columns(),
                rows: matrix.rows(),
            };
            let window = source.read_rows(matrix, row..row + 1)?;
            return zerogravity_cpu::source::window_embedding::embedding_bf16_window(
                &expected, token, &window, None, None,
            );
        }
        zerogravity_cpu::source::source_reference_embedding(self.bound.embedding_region(token)?)
    }

    /// Exact original source vector (norm/bias/A_log) decode. FP32 CPU
    /// interpretation only; original framework intermediate-rounding remains
    /// a separate numerical acceptance gate.
    pub fn vector(&self, name: &str) -> Result<Vec<f32>> {
        let tensor = self.diagnostic_tensor(name)?;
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
