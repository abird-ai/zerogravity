//! GGML qwen4exp.cpp native axes. Merged sibling projections are alternatives,
//! never additional roles. No ordinary final norm in the gated residual stack.
use super::{Error, LayerType, Result, TextConfig, VerifiedTensorSource};
use zerogravity_core::encoding::StoredTensorEncoding;

struct Roles<'a> {
    source: &'a VerifiedTensorSource,
    count: usize,
}

impl Roles<'_> {
    fn tensor(&mut self, name: &str, shape: &[u64]) -> Result<()> {
        let info = self.source.tensor_info(name)?;
        if info.shape != shape
            || (shape.len() == 1 && !matches!(info.kind, StoredTensorEncoding::Scalar(_)))
        {
            return Err(Error::Malformed(format!("Qwen4 role: {name}")));
        }
        self.count += 1;
        Ok(())
    }
    fn weight(&mut self, name: &str, shape: &[u64]) -> Result<()> {
        self.tensor(&format!("{name}.weight"), shape)
    }
    // Original grouped RMS weights are flat. Only the contiguous
    // [hidden, streams] reshape has the same per-stream order.
    fn norm(&mut self, name: &str, c: &TextConfig) -> Result<()> {
        let name = format!("{name}.weight");
        let info = self.source.tensor_info(&name)?;
        if !matches!(info.kind, StoredTensorEncoding::Scalar(_)) {
            return Err(Error::Malformed(format!("Qwen4 grouped norm: {name}")));
        }
        if info.shape.len() == 1 {
            self.tensor(&name, &[c.hidden_size * c.hc_count])
        } else {
            self.tensor(&name, &[c.hidden_size, c.hc_count])
        }
    }
    fn pair(&mut self, prefix: &str, names: [&str; 3], input: u64, a: u64, b: u64) -> Result<()> {
        let [merged, first, second] = names;
        let merged = format!("{prefix}{merged}.weight");
        if self.source.tensor_info(&merged).is_ok() {
            self.tensor(&merged, &[input, a + b])
        } else {
            self.weight(&format!("{prefix}{first}"), &[input, a])?;
            self.weight(&format!("{prefix}{second}"), &[input, b])
        }
    }
}

pub(super) fn validate(
    source: &VerifiedTensorSource,
    c: &TextConfig,
    draft: usize,
    lookup: &super::lookup::Table,
) -> Result<()> {
    let mut r = Roles {
        source,
        count: lookup.tensor_count(),
    };
    let h = c.hidden_size;
    let hc = h * c.hc_count;
    let rank = c.hc_lowrank;
    r.weight("token_embd", &[h, c.vocab_size])?;
    r.weight("output", &[h, c.vocab_size])?;
    r.norm("output_hc_norm", c)?;
    r.weight("output_hc_down", &[hc, rank])?;
    r.weight("output_hc_up", &[rank, hc])?;
    let trunk = c.layer_types.len();
    for i in 0..trunk + draft {
        let prefix = format!("blk.{i}.");
        let w = |name: &str| format!("{prefix}{name}");
        for stem in ["hc_attn", "hc_ffn"] {
            let base = format!("{prefix}{stem}_");
            r.norm(&format!("{base}norm"), c)?;
            r.pair(
                &base,
                ["down_inject", "down", "inject"],
                hc,
                rank,
                c.hc_count,
            )?;
            r.weight(&format!("{base}up"), &[rank, hc])?;
        }
        if i + 1 == c.ple_layer_ids[0] as usize {
            r.weight(&w("ple_key"), &[c.ple_embed_dim, hc])?;
            r.weight(&w("ple_value"), &[c.ple_embed_dim, h])?;
            for role in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                r.norm(&w(role), c)?;
            }
            r.weight(&w("ple_conv1d"), &[c.ple_conv_kernel_size, hc])?;
        }
        if c.layer_types.get(i) == Some(&LayerType::LinearAttention) {
            let inner = c.linear_value_head_dim * c.linear_num_value_heads;
            let qkv = 2 * c.linear_key_head_dim * c.linear_num_key_heads + inner;
            r.pair(
                &prefix,
                ["attn_qkv_gate", "attn_qkv", "attn_gate"],
                h,
                qkv,
                inner,
            )?;
            r.weight(&w("ssm_conv1d"), &[c.linear_conv_kernel_dim, qkv])?;
            let n = c.linear_num_value_heads;
            r.tensor(&w("ssm_dt.bias"), &[n])?;
            r.tensor(&w("ssm_a"), &[n])?;
            r.pair(
                &prefix,
                ["ssm_beta_alpha", "ssm_beta", "ssm_alpha"],
                h,
                n,
                n,
            )?;
            r.weight(&w("ssm_norm"), &[c.linear_value_head_dim])?;
            r.weight(&w("ssm_out"), &[inner, h])?;
        } else {
            let q = c.num_attention_heads * c.head_dim;
            let kv = c.num_key_value_heads * c.head_dim;
            r.weight(&w("attn_q"), &[h, q * 2])?;
            r.weight(&w("attn_k"), &[h, kv])?;
            r.weight(&w("attn_v"), &[h, kv])?;
            r.weight(&w("attn_output"), &[q, h])?;
            r.weight(&w("attn_q_norm"), &[c.head_dim])?;
            r.weight(&w("attn_k_norm"), &[c.head_dim])?;
            let d = c.indexer_head_dim;
            r.weight(&w("indexer.q_proj"), &[h, d * c.indexer_n_heads])?;
            r.weight(&w("indexer.k_proj"), &[h, d])?;
            r.weight(&w("indexer.q_norm"), &[d])?;
            r.weight(&w("indexer.k_norm"), &[d])?;
        }
        let (experts, m, s) = (
            c.num_experts,
            c.moe_intermediate_size,
            c.shared_expert_intermediate_size,
        );
        r.weight(&w("ffn_gate_inp"), &[h, experts])?;
        if source.tensor_info(&w("ffn_gate_up_exps.weight")).is_ok() {
            r.weight(&w("ffn_gate_up_exps"), &[h, m * 2, experts])?;
        } else {
            r.weight(&w("ffn_gate_exps"), &[h, m, experts])?;
            r.weight(&w("ffn_up_exps"), &[h, m, experts])?;
        }
        r.weight(&w("ffn_down_exps"), &[m, h, experts])?;
        // One scalar gate per token. GGML also loads a squeezed vector.
        let shared_gate = w("ffn_gate_inp_shexp.weight");
        if source.tensor_info(&shared_gate)?.shape.len() == 1 {
            r.tensor(&shared_gate, &[h])?;
        } else {
            r.tensor(&shared_gate, &[h, 1])?;
        }
        r.weight(&w("ffn_gate_shexp"), &[h, s])?;
        r.weight(&w("ffn_up_shexp"), &[h, s])?;
        r.weight(&w("ffn_down_shexp"), &[s, h])?;
        if i >= trunk {
            r.weight(&w("nextn.eh_proj"), &[h * 2, h])?;
            r.weight(&w("nextn.enorm"), &[h])?;
            r.norm(&w("nextn.hnorm"), c)?;
            r.norm(&w("nextn.hc_head_norm"), c)?;
            r.weight(&w("nextn.hc_head_down"), &[hc, rank])?;
            r.weight(&w("nextn.hc_head_up"), &[rank, hc])?;
        }
    }
    if r.count != source.tensor_names().count() {
        return Err(Error::Malformed("extra or ambiguous Qwen4 roles".into()));
    }
    Ok(())
}
