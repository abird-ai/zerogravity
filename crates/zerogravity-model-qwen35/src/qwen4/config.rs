//! Original config (one-based PLE) versus GGML conversion/qwen4exp.py
//! (zero-based PLE, recurrent/compression arrays include any draft).
use super::{Error, GgufValue, Header, Result};
use serde::Deserialize;

#[derive(Deserialize)]
struct Original {
    architectures: Vec<String>,
    model_type: String,
    text_config: TextConfig,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Deserialize)]
struct Rope {
    rope_theta: f32,
    partial_rotary_factor: f32,
    mrope_section: [i32; 3],
    rope_type: String,
    mrope_interleaved: bool,
}

#[derive(Deserialize)]
pub struct TextConfig {
    model_type: String,
    tie_word_embeddings: bool,
    attention_bias: bool,
    hidden_act: String,
    output_gate_type: String,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub max_position_embeddings: u64,
    num_hidden_layers: u64,
    pub layer_types: Vec<LayerType>,
    full_attention_interval: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub head_dim: u64,
    pub rms_norm_eps: f32,
    rope_parameters: Rope,
    pub linear_conv_kernel_dim: u64,
    pub linear_key_head_dim: u64,
    pub linear_num_key_heads: u64,
    pub linear_num_value_heads: u64,
    pub linear_value_head_dim: u64,
    pub hc_count: u64,
    pub hc_lowrank: u64,
    pub indexer_n_heads: u64,
    pub indexer_head_dim: u64,
    pub indexer_kv_heads: u64,
    pub indexer_budget: u64,
    pub indexer_compress_ratio: u64,
    // Absent in the original; Transformers defaults to normalized top-k.
    #[serde(default = "normalize_topk")]
    norm_topk_prob: bool,
    pub num_experts: u64,
    pub num_experts_per_tok: u64,
    pub moe_intermediate_size: u64,
    pub shared_expert_intermediate_size: u64,
    pub eos_token_id: u32,
    pub ple_layer_ids: [u32; 1],
    pub ple_embed_dim: u64,
    pub ple_conv_kernel_size: u64,
    pub ngram_size: u64,
    pub ngram_vocab_size_base: u64,
    pub heads_per_ngram: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    #[serde(default)]
    mtp_num_hidden_layers: u64,
}

fn normalize_topk() -> bool {
    true
}

impl TextConfig {
    /// Convolution channels and value width, after dimension validation.
    pub(super) fn linear_widths(&self) -> (u64, u64) {
        let inner = self.linear_value_head_dim * self.linear_num_value_heads;
        (
            2 * self.linear_key_head_dim * self.linear_num_key_heads + inner,
            inner,
        )
    }

    /// Validated text axes use the same position in all three sections.
    #[cfg(feature = "cpu")]
    pub(super) fn rotary(&self) -> (usize, f32) {
        let width = self.rope_parameters.mrope_section.iter().sum::<i32>() as usize * 2;
        (
            width,
            self.rope_parameters.rope_theta.powf(-2.0 / width as f32),
        )
    }
}

pub(super) fn bind(header: &Header<'_>, bytes: &[u8]) -> Result<(TextConfig, usize)> {
    let original: Original = serde_json::from_slice(bytes)
        .map_err(|err| Error::Malformed(format!("Qwen4 original config: {err}")))?;
    let c = original.text_config;
    if original.architectures != ["Qwen4MoeForConditionalGeneration"]
        || original.model_type != "qwen4_moe"
        || c.model_type != "qwen4_moe_text"
        || c.tie_word_embeddings
        || c.attention_bias
        || c.hidden_act != "silu"
        || c.output_gate_type != "sigmoid"
        || !matches!(
            header.get("attention.scale"),
            None | Some(GgufValue::F32(0.0))
        )
        || !c.norm_topk_prob
        || !matches!(
            header.get("expert_weights_scale"),
            None | Some(GgufValue::F32(1.0))
        )
        || !matches!(
            header.get("expert_gating_func"),
            None | Some(GgufValue::U32(1))
        )
        || !matches!(
            header.get("expert_weights_norm"),
            None | Some(GgufValue::Bool(true))
        )
        || c.ngram_size != 3
        || c.indexer_kv_heads != 1
    {
        return Err(Error::Unsupported(
            "Qwen4 text architecture or operation".into(),
        ));
    }
    // Bound untrusted dimensions before forming combined roles.
    let dimensions = [
        ("embedding_length", c.hidden_size),
        ("full_attention_interval", c.full_attention_interval),
        ("attention.head_count", c.num_attention_heads),
        ("attention.head_count_kv", c.num_key_value_heads),
        ("attention.key_length", c.head_dim),
        ("attention.value_length", c.head_dim),
        ("ssm.conv_kernel", c.linear_conv_kernel_dim),
        ("ssm.state_size", c.linear_key_head_dim),
        ("ssm.group_count", c.linear_num_key_heads),
        ("ssm.time_step_rank", c.linear_num_value_heads),
        ("hyper_connection.count", c.hc_count),
        ("hyper_connection.low_rank", c.hc_lowrank),
        ("attention.indexer.head_count", c.indexer_n_heads),
        ("attention.indexer.key_length", c.indexer_head_dim),
        ("attention.indexer.top_k", c.indexer_budget),
        ("expert_count", c.num_experts),
        ("expert_used_count", c.num_experts_per_tok),
        ("expert_feed_forward_length", c.moe_intermediate_size),
        (
            "expert_shared_feed_forward_length",
            c.shared_expert_intermediate_size,
        ),
        ("ple.ngram_size", c.ngram_size),
        ("ple.heads_per_ngram", c.heads_per_ngram),
        ("ple.conv_kernel", c.ple_conv_kernel_size),
    ];
    for (key, value) in dimensions {
        if !(1..=1_048_576).contains(&value) {
            return Err(Error::Limit(format!("Qwen4 {key}")));
        }
        header.dimension(key, value)?;
    }
    let ple = c.ple_layer_ids[0];
    if c.num_hidden_layers != c.layer_types.len() as u64
        || !(1..=4096).contains(&c.num_hidden_layers)
        || c.full_attention_interval > c.num_hidden_layers
        || !(1..=10_000_000).contains(&c.vocab_size)
        || u64::from(c.eos_token_id) >= c.vocab_size
        || c.max_position_embeddings == 0
        || c.hc_count < 2
        || !c.num_attention_heads.is_multiple_of(c.num_key_value_heads)
        || c.linear_value_head_dim != c.linear_key_head_dim
        || !c
            .linear_num_value_heads
            .is_multiple_of(c.linear_num_key_heads)
        || c.num_experts_per_tok > c.num_experts
        || c.indexer_compress_ratio < 2
        || !c.indexer_budget.is_multiple_of(c.indexer_compress_ratio)
        || c.ple_embed_dim != c.hidden_size
        || !c.ple_embed_dim.is_multiple_of(c.heads_per_ngram * 2)
        || c.ngram_vocab_size_base == 0
        || c.make_ngram_vocab_size_divisible_by == 0
        || ple == 0
        || c.layer_types.get(ple as usize - 1) != Some(&LayerType::LinearAttention)
        || !c.rms_norm_eps.is_finite()
        || c.rms_norm_eps <= 0.0
    {
        return Err(Error::Malformed("Qwen4 text geometry".into()));
    }
    let draft = match header.get("nextn_predict_layers") {
        None => 0,
        Some(GgufValue::U32(n)) if u64::from(*n) <= c.mtp_num_hidden_layers && *n <= 1 => {
            *n as usize
        }
        _ => return Err(Error::Unsupported("Qwen4 draft count".into())),
    };
    header.dimension("block_count", c.num_hidden_layers + draft as u64)?;
    header.dimension("context_length", c.max_position_embeddings)?;
    header.dimension(
        "ssm.inner_size",
        c.linear_num_value_heads * c.linear_value_head_dim,
    )?;
    header.dimension(
        "embedding_length_per_layer_input",
        c.ple_embed_dim / (c.heads_per_ngram * 2),
    )?;
    header.dimension("ple.eos_token_id", u64::from(c.eos_token_id))?;
    header.require("ple.layers", GgufValue::I32Array(vec![ple as i32 - 1]))?;
    header.require(
        "attention.layer_norm_rms_epsilon",
        GgufValue::F32(c.rms_norm_eps),
    )?;
    let mut recurrent = Vec::with_capacity(c.layer_types.len() + draft);
    for (i, &layer) in c.layer_types.iter().enumerate() {
        let full = layer == LayerType::FullAttention;
        if full != (i as u64 + 1).is_multiple_of(c.full_attention_interval) {
            return Err(Error::Malformed("Qwen4 layer schedule".into()));
        }
        recurrent.push(!full);
    }
    recurrent.extend(std::iter::repeat_n(false, draft));
    let compression = recurrent
        .iter()
        .map(|&r| {
            if r {
                0
            } else {
                c.indexer_compress_ratio as i32
            }
        })
        .collect();
    header.require(
        "attention.recurrent_layers",
        GgufValue::BoolArray(recurrent),
    )?;
    header.require(
        "attention.compress_ratios",
        GgufValue::I32Array(compression),
    )?;

    let rope = &c.rope_parameters;
    let mut sections = rope.mrope_section.to_vec();
    let width = sections.iter().map(|&n| i64::from(n)).sum::<i64>() * 2;
    if rope.rope_type != "default"
        || !rope.mrope_interleaved
        || !rope.rope_theta.is_finite()
        || rope.rope_theta <= 0.0
        || sections.iter().any(|&n| n <= 0)
        || width > c.head_dim.min(c.indexer_head_dim) as i64
        || c.head_dim as f32 * rope.partial_rotary_factor != width as f32
    {
        return Err(Error::Malformed("Qwen4 rotary geometry".into()));
    }
    sections.push(0);
    header.require("rope.dimension_sections", GgufValue::I32Array(sections))?;
    header.dimension("rope.dimension_count", width as u64)?;
    header.require("rope.freq_base", GgufValue::F32(rope.rope_theta))?;
    Ok((c, draft))
}
