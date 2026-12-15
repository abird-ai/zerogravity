//! GGML build_moe_ffn: full softmax before selection, normalized selected
//! weights, SwiGLU then down projection, ranked accumulation. The shared
//! expert has a separate sigmoid gate, never a slot in the routed top-k.
use super::{Error, Mixer, Result, Rows, TextConfig, VerifiedProjection, combine, finite};
use zerogravity_artifacts::source_weights::{VerifiedExperts, VerifiedParameter};
use zerogravity_core::accelerator::MatVecRegion;
use zerogravity_cpu::{
    ops::{GgmlBatch, ggml_source_exp_sum, ggml_source_silu_in_place, grouped_experts},
    source::GgufInput,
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

struct Routes<'a> {
    choices: &'a [(usize, f32)],
    counts: &'a [usize],
}

enum SharedGate {
    Vector(VerifiedParameter),
    Matrix(VerifiedProjection),
}

impl SharedGate {
    fn project(
        &self,
        rows: &Rows<'_, '_>,
        input: &[f32],
        hidden: &mut GgufInput<'_>,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Matrix(matrix) => hidden.project(matrix),
            Self::Vector(p) => {
                let window = rows
                    .source
                    .read_complete_parameter(p, Some(rows.cancelled))?;
                input
                    .chunks_exact(p.elements())
                    .map(|activation| {
                        Ok(rows.batch.project_vector(MatVecRegion {
                            source_identity: p.source_identity(),
                            tensor_name: &p.tensor().name,
                            kind: p.tensor().kind,
                            columns: p.elements(),
                            rows: 1,
                            packed_weights: window.as_slice(),
                            activation,
                        })?[0])
                    })
                    .collect()
            }
        }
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

    pub(super) fn apply(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        mixer: &Mixer,
        residual: &mut [f32],
        tile: usize,
    ) -> Result<()> {
        let width = c.hidden_size as usize;
        let streams = c.hc_count as usize;
        let wide = width * streams;
        let tokens = residual.len() / wide;
        if tokens <= tile {
            let (input, scatter) = mixer.mix(rows, c, residual)?;
            let output = self.run(rows, c, &input, None)?;
            return combine(residual, &output, &scatter, width);
        }

        // GGML mul_mat_id chooses the reduction by the number of rows
        // routed to this expert in the *whole* logical operation.
        let k = c.num_experts_per_tok as usize;
        let mut inputs = Vec::with_capacity(tokens * width);
        let mut gates = Vec::with_capacity(tokens * streams);
        let mut choices = Vec::with_capacity(tokens * k);
        let mut counts = vec![0; c.num_experts as usize];
        for part in residual.chunks(tile * wide) {
            let (input, scatter) = mixer.mix(rows, c, part)?;
            for logits in rows
                .project(&self.router, &input)?
                .chunks_exact(counts.len())
            {
                for (id, weight) in route(rows.batch, logits, k)? {
                    counts[id] += 1;
                    choices.push((id, weight));
                }
            }
            inputs.extend_from_slice(&input);
            gates.extend_from_slice(&scatter);
        }
        for (((part, input), scatter), choices) in residual
            .chunks_mut(tile * wide)
            .zip(inputs.chunks(tile * width))
            .zip(gates.chunks(tile * streams))
            .zip(choices.chunks(tile * k))
        {
            let plan = Routes {
                choices,
                counts: &counts,
            };
            let output = self.run(rows, c, input, Some(plan))?;
            combine(part, &output, scatter, width)?;
        }
        Ok(())
    }

    fn run(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        input: &[f32],
        plan: Option<Routes<'_>>,
    ) -> Result<Vec<f32>> {
        let width = c.hidden_size as usize;
        let k = c.num_experts_per_tok as usize;
        let (mut result, mut gate, up, shared) = rows.with_input(input, width, |hidden| {
            let project = |id: usize, selected: &[&[f32]]| {
                let count = plan.as_ref().map_or(selected.len(), |p| p.counts[id]);
                let batch = if rows.batch.is_vector() {
                    rows.batch
                } else {
                    GgmlBatch::for_rows(count)
                };
                let expert = Rows { batch, ..*rows };
                let mut inputs =
                    GgufInput::batch_with(rows.source, selected, batch, rows.cancelled);
                self.expert(&expert, c, &mut inputs, id)
            };
            let result = if let Some(plan) = &plan {
                let routes = plan.choices.chunks_exact(k).map(|r| Ok(r.iter().copied()));
                grouped_experts(input, k, routes, project)?
            } else {
                let logits = hidden.project(&self.router)?;
                if input.len() == width {
                    // Decode reuses the same packed row across selected planes.
                    let mut result = vec![0.; width];
                    for (expert, weight) in route(rows.batch, &logits, k)? {
                        let down = self.expert(rows, c, hidden, expert)?;
                        accumulate(&mut result, &down, weight);
                    }
                    result
                } else {
                    let routes = logits
                        .chunks_exact(c.num_experts as usize)
                        .map(|x| route(rows.batch, x, k));
                    grouped_experts(input, k, routes, project)?
                }
            };
            Ok((
                result,
                hidden.project(&self.shared_gate)?,
                hidden.project(&self.shared_up)?,
                self.share.project(rows, input, hidden)?,
            ))
        })?;
        swiglu(&mut gate, &up);
        drop(up);
        let down = rows.project(&self.shared_down, &gate)?;
        for ((dst, v), w) in result
            .chunks_exact_mut(width)
            .zip(down.chunks_exact(width))
            .zip(shared)
        {
            accumulate(dst, v, crate::sigmoid(w));
        }
        finite(&result)?;
        Ok(result)
    }

    fn expert(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        hidden: &mut GgufInput<'_>,
        expert: usize,
    ) -> Result<Vec<f32>> {
        let (mut gate, up) = hidden.project_pair(
            &self.gate.select(expert)?,
            self.up
                .as_ref()
                .map(|up| up.select(expert))
                .transpose()?
                .as_ref(),
            c.moe_intermediate_size as usize,
        )?;
        swiglu(&mut gate, &up);
        drop(up);
        rows.project(&self.down.select(expert)?, &gate)
    }
}

fn accumulate(dst: &mut [f32], values: &[f32], weight: f32) {
    for (sum, &v) in dst.iter_mut().zip(values) {
        *sum += v * weight;
    }
}

fn route(
    batch: GgmlBatch,
    logits: &[f32],
    k: usize,
) -> Result<impl ExactSizeIterator<Item = (usize, f32)> + use<>> {
    let mut prob = Vec::with_capacity(logits.len());
    let sum = ggml_source_exp_sum::<false>(logits, &mut prob);
    let inv = sum.recip() as f32;
    for p in &mut prob {
        *p *= inv;
    }
    let selected = batch.argsort_top_k(&prob, k)?;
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
    use super::{GgmlBatch, route};

    #[test]
    fn ranked_weights_match_ggml_haswell() {
        // ggml_soft_max -> argsort_top_k -> get_rows -> sum_rows -> div.
        let logits: Vec<_> = (0..256)
            .map(|i| (((i * 59 + 7) % 257) - 128) as f32 / 32.)
            .collect();
        let actual = route(GgmlBatch::Vector, &logits, 8)
            .unwrap()
            .map(|(i, w)| (i, w.to_bits()));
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
        assert!(
            route(GgmlBatch::Reference, &[0.; 4], 2)
                .unwrap()
                .eq([(0, 0.5), (1, 0.5)])
        );
        assert!(
            route(GgmlBatch::Tiled, &[0.; 256], 8)
                .unwrap()
                .map(|(id, _)| id)
                .eq([176, 161, 162, 163, 164, 165, 166, 167])
        );
    }
}
