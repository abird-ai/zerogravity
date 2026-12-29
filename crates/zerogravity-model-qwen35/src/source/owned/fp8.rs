//! Single-file dynamic E4M3FN text namespace. Inactive vision/MTP and
//! exclusions beyond this model's layers never create executable roles.
use super::{QwenOriginalText, check_namespace, verified_config};
use crate::source::safetensors::GdnOutputGate;
use crate::{Error, Result};
use serde::Deserialize;
use std::collections::BTreeSet;
use zerogravity_artifacts::SourceWeights;
use zerogravity_core::encoding::{ScalarDType, StoredTensorEncoding};
use zerogravity_core::source::TensorSource;

#[derive(Deserialize)]
struct Config<'a> {
    dtype: &'a str,
    text_config: Text<'a>,
    #[serde(borrow)]
    quantization_config: Quantization<'a>,
}

#[derive(Deserialize)]
struct Text<'a> {
    dtype: &'a str,
    mamba_ssm_dtype: &'a str,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Quantization<'a> {
    quant_method: &'a str,
    activation_scheme: &'a str,
    dequantize: bool,
    weight_block_size: [u64; 2],
    modules_to_not_convert: BTreeSet<&'a str>,
}

fn bf16_module(module: &str) -> bool {
    if module == "model.language_model.embed_tokens" {
        return true;
    }
    let Some((layer, role)) = module
        .strip_prefix("model.language_model.layers.")
        .and_then(|tail| tail.split_once(".linear_attn."))
    else {
        return false;
    };
    layer.parse::<usize>().is_ok() && matches!(role, "conv1d" | "in_proj_a" | "in_proj_b")
}

impl Quantization<'_> {
    fn encoding(&self, name: &str, shape: &[u64]) -> Result<StoredTensorEncoding> {
        let bf16 = StoredTensorEncoding::Scalar(ScalarDType::Bf16);
        if shape.len() == 1 {
            return Ok(bf16);
        }
        let module = name
            .strip_suffix(".weight")
            .ok_or_else(|| Error::Malformed("FP8 Qwen weight role".into()))?;
        let excluded = bf16_module(module);
        if self.modules_to_not_convert.contains(module) != excluded {
            return Err(Error::Unsupported(format!("Qwen FP8 exclusion: {module}")));
        }
        if excluded {
            return Ok(bf16);
        }
        if shape.len() != 2 || !shape[1].is_multiple_of(128) {
            return Err(Error::Unsupported("Qwen FP8 activation group width".into()));
        }
        Ok(StoredTensorEncoding::F8E4M3)
    }
}

impl<'a> QwenOriginalText<'a> {
    pub(crate) fn bind_single_fp8(
        source: &'a SourceWeights,
        config_json: &[u8],
        expected_config_sha256: &str,
        expected_file_sha256: &str,
        mut bind_matrix: impl FnMut(&str) -> Result<()>,
    ) -> Result<Self> {
        if source.verified_single_sha256() != Some(expected_file_sha256) {
            return Err(Error::Malformed(
                "Qwen FP8 single-file digest disagreement".into(),
            ));
        }
        let config = verified_config(config_json, expected_config_sha256)?;
        let raw: Config<'_> = serde_json::from_slice(config_json)
            .map_err(|e| Error::Malformed(format!("Qwen FP8 config: {e}")))?;
        let q = raw.quantization_config;
        if raw.dtype != "bfloat16"
            || raw.text_config.dtype != "bfloat16"
            || raw.text_config.mamba_ssm_dtype != "float32"
            || !config.tie_word_embeddings()
            || !config.attention_output_gate()
            || config.gdn_output_gate() != GdnOutputGate::Silu
            // Only literal exclusions; no implicit regex, suffix or subtree selectors.
            || !q.modules_to_not_convert.iter().all(|&module| {
                bf16_module(module) || module == "model.lm_head"
                    || module.starts_with("model.visual.") || module.starts_with("mtp.")
            })
            || q.quant_method != "fp8"
            || q.activation_scheme != "dynamic"
            || q.dequantize
            || q.weight_block_size != [128, 128]
        {
            return Err(Error::Unsupported(
                "Qwen dynamic block FP8 configuration".into(),
            ));
        }
        let mut text_names = BTreeSet::new();
        for spec in config.tensor_specs()? {
            let name = &spec.name;
            let info = source.tensor(name)?;
            spec.validate_header(info)?;
            if info.kind != q.encoding(name, &spec.shape)? {
                return Err(Error::Malformed(format!("Qwen FP8 source dtype: {name}")));
            }
            if info.kind == StoredTensorEncoding::F8E4M3 {
                // The CPU binder validates both planes, including payloads.
                bind_matrix(name)?;
                text_names.insert(format!("{name}_scale_inv"));
            } else {
                TensorSource::tensor(source, name)?.validate()?;
            }
            text_names.insert(spec.name);
        }
        let other_tensor_count = check_namespace(&text_names, source.tensor_names())?;
        Ok(Self {
            source: super::Payload::Owned(source),
            config,
            text_names,
            expected_config_sha256: expected_config_sha256.into(),
            other_tensor_count,
        })
    }
}
