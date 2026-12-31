//! Validate native tensor axes. Merged siblings are alternatives, not extra roles.
//! No ordinary final norm in the gated residual stack.
use super::{Error, LayerType, Result, TextConfig, TextSource, VerifiedTensorSource};
use zerogravity_artifacts::source_weights::{WindowModel, WindowWeight};
use zerogravity_core::encoding::StoredTensorEncoding;

type Visit<'a> = &'a mut dyn FnMut(&str, WindowWeight) -> Result<()>;

impl WindowModel for TextSource {
    fn weight_source(&self) -> &VerifiedTensorSource {
        self.source()
    }

    fn visit_weights(&self, visit: Visit<'_>) -> Result<()> {
        self.lookup.visit_weights(visit)?;
        // Only the authenticated trunk is reachable from text sessions.
        walk(self.source(), self.config(), 0, Some(visit))?;
        Ok(())
    }
}

#[cfg(feature = "cpu")]
impl TextSource {
    /// Place GGUF operands for a single CPU session.
    pub fn retain_cpu_projections(
        &self,
        capacity: usize,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<usize> {
        self.retain_cpu_worker_projections(capacity, 1, cancelled)
    }

    /// One interleaved worker: protect all live sessions but only one prompt
    /// traversal. Place dense operands, then expert planes. Lookups stay streamed.
    pub fn retain_cpu_worker_projections(
        &self,
        capacity: usize,
        active: usize,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<usize> {
        super::check_cancelled(cancelled)?;
        if active == 0 {
            return Err(Error::Limit("empty CPU worker".into()));
        }
        let source = self.source();
        let retained = self.placement.retained_bytes(source)?;
        if retained != 0 || cfg!(windows) || source.gguf_architecture().is_none() {
            return Ok(retained);
        }
        // An explicitly pinned readout already owns its tiles.
        let pinned = match &self.output {
            super::rows::Projection::Gguf(p) if p.is_retained() => Some(p.tensor().name.as_str()),
            _ => None,
        };
        let prepare = || -> Result<usize> {
            let count = source.tensor_names().count();
            let _names = source.reserve_workspace(count * size_of::<&str>())?;
            let mut names = Vec::with_capacity(count);
            let roles = self.visit_weights(&mut |name, kind| {
                if matches!(kind, WindowWeight::Projection | WindowWeight::Experts)
                    && Some(name) != pinned
                {
                    names.push(source.tensor_info(name)?.name.as_str());
                }
                Ok(())
            });
            // The inventory declines scaled sources. Keep their existing
            // paired-operand path; never place one half of a sealed pair.
            if matches!(roles, Err(Error::Unsupported(_))) {
                return Ok(0);
            }
            roles?;
            names.sort_unstable();
            // Probe real layer workspaces as well as the capacity-derived banks.
            // On pressure drop the entire probe and leave weights streamed.
            let _session = self.ggml_session(capacity, cancelled)?;
            let peers = active - 1;
            let _directory = (peers > 0)
                .then(|| {
                    source.reserve_workspace(super::state::extent(
                        peers as u128 * size_of::<super::TextSession<'_>>() as u128,
                    )?)
                })
                .transpose()?;
            let mut sessions = Vec::with_capacity(peers);
            for _ in 0..peers {
                sessions.push(self.ggml_session(capacity, cancelled)?);
            }
            let rows = capacity.min(zerogravity_cpu::ops::GgmlBatch::MICROBATCH_ROWS);
            let _prompt = self.prompt_tiles(rows, rows > 1)?;
            // Leave another quarter for gathers, staging and the serving worker.
            let limit = source.workspace_limit_bytes()?;
            let spare = (limit - limit / 4).saturating_sub(source.workspace_reserved_bytes()?);
            self.placement
                .retain(source, spare as usize, cancelled, |info| {
                    names.binary_search(&info.name.as_str()).is_ok()
                })
        };
        match prepare() {
            Err(Error::Resource(_)) => {
                super::check_cancelled(cancelled)?;
                Ok(0)
            }
            result => result,
        }
    }
}

struct Roles<'a, 'v> {
    source: &'a VerifiedTensorSource,
    visit: Option<Visit<'v>>,
    count: usize,
    trunk: bool,
    original: bool,
}

impl<'a> Roles<'a, '_> {
    fn checked_name(&mut self, name: &str, shape: &[u64]) -> Result<&'a str> {
        if self.original {
            let path = super::original::name(name)?;
            let info = self.source.tensor_info(&path)?;
            let shape_ok = match shape {
                [width] => info.shape == [*width],
                [taps, channels] if name.ends_with("conv1d.weight") => {
                    info.shape == [*channels, 1, *taps]
                }
                [input, output] => info.shape == [*output, *input],
                [input, output, count] => info.shape == [*count, *output, *input],
                _ => false,
            };
            if !shape_ok
                || info.kind
                    != StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16)
            {
                return Err(Error::Malformed(format!("Qwen4 original role: {path}")));
            }
            self.count += 1;
            return Ok(&info.name);
        }
        let info = self.source.tensor_info(name)?;
        if info.shape != shape
            || (shape.len() == 1 && !matches!(info.kind, StoredTensorEncoding::Scalar(_)))
        {
            return Err(Error::Malformed(format!("Qwen4 role: {name}")));
        }
        self.count += 1;
        Ok(&info.name)
    }
    fn tensor(&mut self, name: &str, shape: &[u64]) -> Result<()> {
        self.checked_name(name, shape).map(|_| ())
    }
    fn weight(&mut self, name: &str, shape: &[u64]) -> Result<()> {
        self.tensor(&format!("{name}.weight"), shape)
    }
    fn window(&mut self, name: &str, shape: &[u64], kind: WindowWeight) -> Result<()> {
        let name = self.checked_name(name, shape)?;
        if !self.trunk {
            return Ok(());
        }
        // Count sealed operands with their companions at bind. Never report
        // a partial inventory or offer a scaled operand as a bare weight.
        let scaled = !self.original
            && match kind {
                WindowWeight::Projection => self.source.gguf_projection(name)?.has_scale(),
                WindowWeight::Experts => self.source.gguf_experts(name)?.has_scale(),
                WindowWeight::Lookup | WindowWeight::Vector => false,
            };
        if let Some(visit) = &mut self.visit {
            if scaled {
                return Err(Error::Unsupported(format!(
                    "scaled Qwen4 window weight: {name}"
                )));
            }
            visit(name, kind)?;
        } else if scaled {
            self.count += 1;
        }
        Ok(())
    }
    fn projection(&mut self, role: &str, shape: &[u64; 2]) -> Result<()> {
        self.window(&format!("{role}.weight"), shape, WindowWeight::Projection)
    }
    fn experts(&mut self, role: &str, shape: &[u64; 3]) -> Result<()> {
        self.window(&format!("{role}.weight"), shape, WindowWeight::Experts)
    }
    // Original grouped RMS weights are flat. Only the contiguous
    // [hidden, streams] reshape has the same per-stream order.
    fn norm(&mut self, name: &str, c: &TextConfig) -> Result<()> {
        let name = format!("{name}.weight");
        if self.original {
            return self.tensor(&name, &[c.hidden_size * c.hc_count]);
        }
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
        let merged = format!("{prefix}{merged}");
        if !self.original && self.source.tensor_info(&format!("{merged}.weight")).is_ok() {
            self.projection(&merged, &[input, a + b])
        } else {
            self.projection(&format!("{prefix}{first}"), &[input, a])?;
            self.projection(&format!("{prefix}{second}"), &[input, b])
        }
    }
}

pub(super) fn validate(
    source: &VerifiedTensorSource,
    c: &TextConfig,
    draft: usize,
    lookup: &super::lookup::Table,
) -> Result<()> {
    let count = lookup.tensor_count() + walk(source, c, draft, None)?;
    // Other original namespaces are authenticated but never routed to text.
    let original = source.gguf_architecture().is_none();
    let text = source.tensor_names().filter(|name| {
        !original || !(name.starts_with("model.visual.") || name.starts_with("mtp."))
    });
    if count != text.count() {
        return Err(Error::Malformed("extra or ambiguous Qwen4 roles".into()));
    }
    Ok(())
}

fn walk(
    source: &VerifiedTensorSource,
    c: &TextConfig,
    draft: usize,
    visit: Option<Visit<'_>>,
) -> Result<usize> {
    let mut r = Roles {
        source,
        visit,
        count: 0,
        trunk: true,
        original: source.gguf_architecture().is_none(),
    };
    let h = c.hidden_size;
    let hc = h * c.hc_count;
    let rank = c.hc_lowrank;
    r.window(
        "token_embd.weight",
        &[h, c.vocab_size],
        WindowWeight::Lookup,
    )?;
    r.projection("output", &[h, c.vocab_size])?;
    r.norm("output_hc_norm", c)?;
    r.projection("output_hc_down", &[hc, rank])?;
    r.projection("output_hc_up", &[rank, hc])?;
    let trunk = c.layer_types.len();
    for i in 0..trunk + draft {
        r.trunk = i < trunk;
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
            r.projection(&format!("{base}up"), &[rank, hc])?;
        }
        if i + 1 == c.ple_layer_ids[0] as usize {
            r.projection(&w("ple_key"), &[c.ple_embed_dim, hc])?;
            r.projection(&w("ple_value"), &[c.ple_embed_dim, h])?;
            for role in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                r.norm(&w(role), c)?;
            }
            r.weight(&w("ple_conv1d"), &[c.ple_conv_kernel_size, hc])?;
        }
        if c.layer_types.get(i) == Some(&LayerType::LinearAttention) {
            let (qkv, inner) = c.linear_widths();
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
            r.projection(&w("ssm_out"), &[inner, h])?;
        } else {
            let q = c.num_attention_heads * c.head_dim;
            let kv = c.num_key_value_heads * c.head_dim;
            r.projection(&w("attn_q"), &[h, q * 2])?;
            r.projection(&w("attn_k"), &[h, kv])?;
            r.projection(&w("attn_v"), &[h, kv])?;
            r.projection(&w("attn_output"), &[q, h])?;
            r.weight(&w("attn_q_norm"), &[c.head_dim])?;
            r.weight(&w("attn_k_norm"), &[c.head_dim])?;
            let d = c.indexer_head_dim;
            if r.original {
                r.projection(&w("indexer.qk_proj"), &[h, d * (c.indexer_n_heads + 1)])?;
            } else {
                r.projection(&w("indexer.q_proj"), &[h, d * c.indexer_n_heads])?;
                r.projection(&w("indexer.k_proj"), &[h, d])?;
            }
            r.weight(&w("indexer.q_norm"), &[d])?;
            r.weight(&w("indexer.k_norm"), &[d])?;
        }
        let (experts, m, s) = (
            c.num_experts,
            c.moe_intermediate_size,
            c.shared_expert_intermediate_size,
        );
        r.projection(&w("ffn_gate_inp"), &[h, experts])?;
        if r.original || source.tensor_info(&w("ffn_gate_up_exps.weight")).is_ok() {
            r.experts(&w("ffn_gate_up_exps"), &[h, m * 2, experts])?;
        } else {
            r.experts(&w("ffn_gate_exps"), &[h, m, experts])?;
            r.experts(&w("ffn_up_exps"), &[h, m, experts])?;
        }
        r.experts(&w("ffn_down_exps"), &[m, h, experts])?;
        // One scalar gate per token. GGML also loads a squeezed vector.
        let shared_gate = w("ffn_gate_inp_shexp.weight");
        if !r.original && source.tensor_info(&shared_gate)?.shape.len() == 1 {
            r.window(&shared_gate, &[h], WindowWeight::Vector)?;
        } else {
            r.projection(&w("ffn_gate_inp_shexp"), &[h, 1])?;
        }
        r.projection(&w("ffn_gate_shexp"), &[h, s])?;
        r.projection(&w("ffn_up_shexp"), &[h, s])?;
        r.projection(&w("ffn_down_shexp"), &[s, h])?;
        if i >= trunk {
            r.weight(&w("nextn.eh_proj"), &[h * 2, h])?;
            r.weight(&w("nextn.enorm"), &[h])?;
            r.norm(&w("nextn.hnorm"), c)?;
            r.norm(&w("nextn.hc_head_norm"), c)?;
            r.weight(&w("nextn.hc_head_down"), &[hc, rank])?;
            r.weight(&w("nextn.hc_head_up"), &[rank, hc])?;
        }
    }
    Ok(r.count)
}
