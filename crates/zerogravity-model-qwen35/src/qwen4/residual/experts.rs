//! GGML build_moe_ffn: full softmax before selection, normalized selected
//! weights, SwiGLU then down projection, ranked accumulation. The shared
//! expert has a separate sigmoid gate, never a slot in the routed top-k.
use super::{Error, Result, Rows, TextConfig, VerifiedProjection, finite};
use zerogravity_artifacts::source_weights::{VerifiedExperts, VerifiedParameter};
use zerogravity_core::accelerator::MatVecRegion;
use zerogravity_cpu::{
    ops::{ggml_source_exp_sum, ggml_source_silu_in_place, top_k},
    source::source_reference_projection,
};

pub(super) struct Experts {
    router: VerifiedProjection,
    // Bind the stacks once. Only selected IDs create plane views.
    gate: VerifiedExperts,
    up: Option<VerifiedExperts>,
    down: VerifiedExperts,
    share: SharedGate,
    shared_gate: VerifiedProjection,
    shared_up: VerifiedProjection,
    shared_down: VerifiedProjection,
}

enum SharedGate {
    Vector(VerifiedParameter),
    Matrix(VerifiedProjection),
}

impl SharedGate {
    fn project(&self, rows: &Rows<'_, '_>, input: &[f32]) -> Result<f32> {
        let y = match self {
            Self::Matrix(matrix) => rows.project(matrix, input)?,
            Self::Vector(p) => {
                let window = rows
                    .source
                    .read_complete_parameter(p, Some(rows.cancelled))?;
                source_reference_projection(MatVecRegion {
                    source_identity: p.source_identity(),
                    tensor_name: &p.tensor().name,
                    kind: p.tensor().kind,
                    columns: p.elements(),
                    rows: 1,
                    packed_weights: window.as_slice(),
                    activation: input,
                })?
            }
        };
        Ok(crate::sigmoid(y[0]))
    }
}

impl Experts {
    pub(super) fn bind(rows: &Rows<'_, '_>, layer: u64) -> Result<Self> {
        let role = |name: &str| format!("blk.{layer}.ffn_{name}");
        let name = |r: &str| {
            rows.source
                .tensor_info(&format!("{}.weight", role(r)))
                .map(|t| t.name.as_str())
        };
        let (gate, up) = match name("gate_up_exps") {
            Ok(merged) => (merged, None),
            Err(_) => (name("gate_exps")?, Some(name("up_exps")?)),
        };
        let share = name("gate_inp_shexp")?;
        let share = if rows.source.tensor_info(share)?.shape.len() == 1 {
            SharedGate::Vector(rows.source.parameter(share)?)
        } else {
            SharedGate::Matrix(rows.matrix(&role("gate_inp_shexp"))?)
        };
        Ok(Self {
            router: rows.matrix(&role("gate_inp"))?,
            gate: rows.source.gguf_experts(gate)?,
            up: up.map(|name| rows.source.gguf_experts(name)).transpose()?,
            down: rows.source.gguf_experts(name("down_exps")?)?,
            share,
            shared_gate: rows.matrix(&role("gate_shexp"))?,
            shared_up: rows.matrix(&role("up_shexp"))?,
            shared_down: rows.matrix(&role("down_shexp"))?,
        })
    }

    pub(super) fn run(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        input: &[f32],
    ) -> Result<Vec<f32>> {
        // Only the gate/up inputs are shared. Each down sees its own SwiGLU.
        let mut hidden = rows.input(input);
        let selected = route(
            &hidden.project(&self.router)?,
            c.num_experts_per_tok as usize,
        )?;
        let mut result = vec![0.; input.len()];
        for (expert, weight) in selected {
            let mut gate = hidden.project(&self.gate.select(expert)?)?;
            if let Some(up) = &self.up {
                swiglu(&mut gate, &hidden.project(&up.select(expert)?)?);
            } else {
                let width = c.moe_intermediate_size as usize;
                let (first, second) = gate.split_at_mut(width);
                swiglu(first, second);
                gate.truncate(width);
            }
            let down = rows.project(&self.down.select(expert)?, &gate)?;
            for (dst, v) in result.iter_mut().zip(down) {
                *dst += v * weight;
            }
        }
        let mut gate = hidden.project(&self.shared_gate)?;
        swiglu(&mut gate, &hidden.project(&self.shared_up)?);
        drop(hidden);
        let down = rows.project(&self.shared_down, &gate)?;
        let weight = self.share.project(rows, input)?;
        for (dst, v) in result.iter_mut().zip(down) {
            *dst += v * weight;
        }
        finite(&result)?;
        Ok(result)
    }
}

fn route(logits: &[f32], k: usize) -> Result<impl Iterator<Item = (usize, f32)> + use<>> {
    let mut prob = Vec::with_capacity(logits.len());
    let sum = ggml_source_exp_sum::<false>(logits, &mut prob);
    let inv = sum.recip() as f32;
    for p in &mut prob {
        *p *= inv;
    }
    let selected = top_k(&prob, k)?;
    let mass = selected.iter().map(|&i| f64::from(prob[i])).sum::<f64>() as f32;
    if !mass.is_finite() || mass <= 0. {
        return Err(Error::Malformed("Qwen4 router mass".into()));
    }
    // GGML clamps the selected sum to the smallest normal F16.
    let denominator = mass.max(1.0 / 16384.0);
    Ok(selected
        .into_iter()
        .map(move |i| (i, prob[i] / denominator)))
}

fn swiglu(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    ggml_source_silu_in_place(gate);
    for (x, &v) in gate.iter_mut().zip(up) {
        *x *= v;
    }
}

#[cfg(test)]
mod tests {
    use super::route;

    #[test]
    fn ranked_weights_match_ggml_haswell() {
        // ggml_soft_max -> argsort_top_k -> get_rows -> sum_rows -> div.
        let logits: Vec<_> = (0..256)
            .map(|i| (((i * 59 + 7) % 257) - 128) as f32 / 32.)
            .collect();
        let actual = route(&logits, 8).unwrap().map(|(i, w)| (i, w.to_bits()));
        assert!(actual.eq([
            (26, 0x3e0e6dcf),
            (222, 0x3e0a0bff),
            (161, 0x3e05ccb3),
            (100, 0x3e01aeda),
            (39, 0x3dfb62dc),
            (235, 0x3df3a6dd),
            (174, 0x3dec27cb),
            (113, 0x3de4e3c4)
        ]));
        assert!(route(&[0.; 4], 2).unwrap().eq([(0, 0.5), (1, 0.5)]));
    }
}
