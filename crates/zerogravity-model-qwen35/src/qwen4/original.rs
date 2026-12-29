//! Logical trunk roles to the original checkpoint. Only the names are shared
//! with converted models; the bound tensors keep their native axes and dtype.
use super::{Error, Result};

#[cfg(feature = "cpu")]
pub(super) fn weight(source: &super::VerifiedTensorSource, role: &str) -> Result<String> {
    if source.gguf_architecture().is_some() {
        Ok(format!("{role}.weight"))
    } else {
        name(role)
    }
}

pub(super) fn name(role: &str) -> Result<String> {
    let role = role.strip_suffix(".weight").unwrap_or(role);
    let unknown = || Error::Unsupported(format!("unknown original Qwen4 role: {role}"));
    match role {
        "token_embd" => return Ok("model.language_model.embed_tokens.weight".into()),
        "output" => return Ok("lm_head.weight".into()),
        _ => {}
    }
    if let Some(part) = role.strip_prefix("output_hc_") {
        return Ok(format!(
            "model.language_model.hyper_connection_mixer.{}",
            mixer(part).ok_or_else(unknown)?
        ));
    }
    let (layer, part) = role
        .strip_prefix("blk.")
        .and_then(|v| v.split_once('.'))
        .ok_or_else(unknown)?;
    let base = format!("model.language_model.layers.{layer}");
    for (stem, module) in [
        ("hc_attn_", "attn_hyper_connection"),
        ("hc_ffn_", "mlp_hyper_connection"),
    ] {
        if let Some(part) = part.strip_prefix(stem) {
            return Ok(format!(
                "{base}.{module}.{}",
                mixer(part).ok_or_else(unknown)?
            ));
        }
    }
    let operand = match part {
        "attn_qkv" => "linear_attn.in_proj_qkv.weight",
        "attn_gate" => "linear_attn.in_proj_z.weight",
        "ssm_conv1d" => "linear_attn.conv1d.weight",
        "ssm_a" => "linear_attn.A_log",
        "ssm_dt.bias" => "linear_attn.dt_bias",
        "ssm_alpha" => "linear_attn.in_proj_a.weight",
        "ssm_beta" => "linear_attn.in_proj_b.weight",
        "ssm_out" => "linear_attn.out_proj.weight",
        "ssm_norm" => "linear_attn.norm.weight",
        "attn_q" => "self_attn.q_proj.weight",
        "attn_k" => "self_attn.k_proj.weight",
        "attn_v" => "self_attn.v_proj.weight",
        "attn_output" => "self_attn.o_proj.weight",
        "attn_q_norm" => "self_attn.q_norm.weight",
        "attn_k_norm" => "self_attn.k_norm.weight",
        "indexer.qk_proj" => "self_attn.indexer.index_qk_proj.weight",
        "indexer.q_norm" => "self_attn.indexer.q_layernorm.weight",
        "indexer.k_norm" => "self_attn.indexer.k_layernorm.weight",
        "ple_conv1d" => "ple.conv1d.weight",
        "ple_key" => "ple.key_proj.weight",
        "ple_value" => "ple.value_proj.weight",
        "ple_norm_conv" => "ple.norm_conv.weight",
        "ple_norm_key" => "ple.norm_key.weight",
        "ple_norm_query" => "ple.norm_query.weight",
        "ffn_gate_up_exps" => "mlp.experts.gate_up_proj",
        "ffn_down_exps" => "mlp.experts.down_proj",
        "ffn_gate_inp" => "mlp.gate.weight",
        "ffn_down_shexp" => "mlp.shared_expert.down_proj.weight",
        "ffn_gate_shexp" => "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp" => "mlp.shared_expert.up_proj.weight",
        "ffn_gate_inp_shexp" => "mlp.shared_expert_gate.weight",
        _ => return Err(unknown()),
    };
    Ok(format!("{base}.{operand}"))
}

fn mixer(part: &str) -> Option<&'static str> {
    Some(match part {
        "norm" => "hc_norm.weight",
        "down" => "input_mix_weight_down.weight",
        "inject" => "block_inject_weight.weight",
        "up" => "input_mix_weight_up.weight",
        _ => return None,
    })
}
