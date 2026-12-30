//! Full softmax before selection, normalized selected weights, SwiGLU then
//! down projection, ranked accumulation. The shared expert has a separate
//! sigmoid gate, never a slot in the routed top-k.
use super::super::{
    WindowProjector,
    rows::{Input, Projection},
    state::{extent, zeros},
};
use super::{
    Error, Mixer, PromptTiles, Result, Rows, TextConfig, check_cancelled, combine, finite,
};
use zerogravity_artifacts::source_weights::{VerifiedExperts, VerifiedMatrix, VerifiedParameter};
use zerogravity_core::accelerator::{MatVecRegion, WindowTransform};
use zerogravity_cpu::ops::{
    GgmlBatch, ggml_source_exp_sum, grouped_expert_dispatch_bytes, grouped_experts,
    ranked_expert_rows, top_k, try_grouped_experts_tiled,
};

pub(super) struct Experts {
    router: Projection,
    // Bind the stacks once. Only selected IDs create plane views.
    gate: ExpertStack,
    up: Option<ExpertStack>,
    down: ExpertStack,
    share: SharedGate,
    shared_gate: Projection,
    shared_up: Projection,
    shared_down: Projection,
}

enum ExpertStack {
    Gguf(VerifiedExperts),
    Original(VerifiedExperts<VerifiedMatrix>),
}

impl ExpertStack {
    fn select(&self, expert: usize) -> Result<Projection> {
        match self {
            Self::Gguf(stack) => stack.select(expert).map(Projection::Gguf),
            Self::Original(stack) => stack.select(expert).map(Projection::Original),
        }
    }
}

enum SharedGate {
    Vector(VerifiedParameter),
    Matrix(Projection),
}

impl SharedGate {
    fn project(
        &self,
        rows: &Rows<'_, '_>,
        input: &[f32],
        hidden: &mut Input<'_>,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Matrix(matrix) => hidden.project(matrix),
            Self::Vector(p) => {
                if let Some(projector) = rows.projector {
                    check_cancelled(rows.cancelled)?;
                    let gate = projector.project_parameter(p, input, rows.cancelled)?;
                    check_cancelled(rows.cancelled)?;
                    if gate.len() != hidden.row_count() || !crate::all_finite_f32(&gate) {
                        return Err(Error::State("invalid Qwen4 shared gate output".into()));
                    }
                    return Ok(gate);
                }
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
        let name = |r: &str| rows.weight(&role(r));
        let gguf = rows.source.gguf_architecture().is_some();
        let stack = |name: &str| {
            if gguf {
                rows.source.gguf_experts(name).map(ExpertStack::Gguf)
            } else {
                rows.source
                    .output_first_experts(name)
                    .map(ExpertStack::Original)
            }
        };
        // Only GGUF permits separate gate and up stacks or a squeezed shared gate.
        let merged = name("gate_up_exps")?;
        let (gate, up) = if gguf && rows.source.tensor_info(&merged).is_err() {
            (name("gate_exps")?, Some(name("up_exps")?))
        } else {
            (merged, None)
        };
        let router = rows.matrix(&role("gate_inp"))?;
        let share = name("gate_inp_shexp")?;
        let share = if gguf && rows.source.tensor_info(&share)?.shape.len() == 1 {
            let p = rows.source.parameter(&share)?;
            if p.elements() != router.columns() {
                return Err(Error::Malformed("Qwen4 shared gate width".into()));
            }
            SharedGate::Vector(p)
        } else {
            let matrix = Projection::bind(rows.source, &share)?;
            if matrix.rows() != 1 || matrix.columns() != router.columns() {
                return Err(Error::Malformed("Qwen4 shared gate geometry".into()));
            }
            SharedGate::Matrix(matrix)
        };
        Ok(Self {
            router,
            gate: stack(&gate)?,
            up: up.as_deref().map(stack).transpose()?,
            down: stack(&name("down_exps")?)?,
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
        tiles: PromptTiles,
    ) -> Result<()> {
        let width = c.hidden_size as usize;
        let streams = c.hc_count as usize;
        let wide = width * streams;
        let tokens = residual.len() / wide;
        let tile = tiles.projection;
        let k = c.num_experts_per_tok as usize;
        let ggml = rows.source.gguf_architecture().map(|_| rows.batch);
        if tokens <= tile {
            let (input, scatter) = mixer.mix(rows, c, residual)?;
            let output = rows.with_input(&input, width, |hidden| {
                if let Some(projector) = rows.projector {
                    return self.projected(rows, c, tiles, projector, &input, hidden);
                }
                let logits = hidden.project(&self.router)?;
                let mut result = if tokens == 1 {
                    // Decode reuses the same packed row across selected planes.
                    let mut result = vec![0.; width];
                    for (expert, weight) in route(ggml, &logits, k)? {
                        let down = self.expert(rows, c, hidden, expert)?;
                        accumulate(&mut result, &down, weight);
                    }
                    result
                } else {
                    let routes = logits
                        .chunks_exact(c.num_experts as usize)
                        .map(|x| route(ggml, x, k));
                    grouped_experts(&input, k, routes, |id, selected| {
                        self.project_group(rows, c, id, selected, selected.len())
                    })?
                };
                self.add_shared(rows, &input, hidden, &mut result)?;
                Ok(result)
            })?;
            return combine(rows, residual, &output, &scatter, width);
        }
        if rows.projector.is_some() {
            return Err(Error::Limit("Qwen4 projected expert tile".into()));
        }

        // GGML mul_mat_id chooses the reduction by the number of rows
        // routed to this expert in the *whole* logical operation.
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
                for (id, weight) in route(ggml, logits, k)? {
                    counts[id] += 1;
                    choices.push((id, weight));
                }
            }
            inputs.extend_from_slice(&input);
            gates.extend_from_slice(&scatter);
        }

        // Group the full logical operation when the rank-order backlog fits.
        // A smaller span is selected before any expert projection on refusal.
        let mut start = 0;
        while start < tokens {
            let mut span = tokens - start;
            let (end, input, mut output) = loop {
                let end = start + span;
                let input = &inputs[start * width..end * width];
                let routes = choices[start * k..end * k]
                    .chunks_exact(k)
                    .map(|r| Ok(r.iter().copied()));
                if let Some(output) = try_grouped_experts_tiled(
                    input,
                    k,
                    routes,
                    tile,
                    tiles.expert_workspace,
                    |id, selected| self.project_group(rows, c, id, selected, counts[id]),
                )? {
                    break (end, input, output);
                }
                if span <= tile {
                    return Err(Error::Limit("Qwen4 ranked expert workspace".into()));
                }
                span = span.div_ceil(2).max(tile);
            };
            for (x, y) in input
                .chunks(tile * width)
                .zip(output.chunks_mut(tile * width))
            {
                rows.with_input(x, width, |hidden| self.add_shared(rows, x, hidden, y))?;
            }
            combine(
                rows,
                &mut residual[start * wide..end * wide],
                &output,
                &gates[start * streams..end * streams],
                width,
            )?;
            start = end;
        }
        Ok(())
    }

    fn projected(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        tiles: PromptTiles,
        projector: &dyn WindowProjector,
        input: &[f32],
        hidden: &mut Input<'_>,
    ) -> Result<Vec<f32>> {
        let tokens = hidden.row_count();
        let experts = c.num_experts as usize;
        let k = c.num_experts_per_tok as usize;
        let slots = extent(tokens as u128 * k as u128)?;
        let words = extent(input.len() as u128 * k as u128)?;
        // The traversal covers logits, projection temporaries and the block
        // result. Prompt tiles also admit routing scratch; SINGLE admits none.
        let bytes = extent(
            grouped_expert_dispatch_bytes(tokens, k)? as u128
                + slots as u128 * (size_of::<[f32; 2]>() + size_of::<f32>()) as u128
                + words as u128 * size_of::<f32>() as u128,
        )?;
        let extra = bytes.saturating_sub(tiles.expert_workspace);
        let _scratch = (extra != 0)
            .then(|| rows.source.reserve_workspace(extra))
            .transpose()?;

        let logits = hidden.project(&self.router)?;
        if k == 0 || k > experts || tokens.checked_mul(experts) != Some(logits.len()) {
            return Err(Error::State("invalid Qwen4 router geometry".into()));
        }
        // Unwritten pairs must not be mistaken for expert zero or zero weight.
        let mut choices = vec![[f32::NAN; 2]; slots];
        projector.transform(
            WindowTransform::SoftmaxTopK {
                width: experts,
                k,
                vector: rows.source.gguf_architecture().is_some(),
                logits: &logits,
                choices: &mut choices,
            },
            rows.cancelled,
        )?;
        drop(logits);
        let routes = choices
            .chunks_exact(k)
            .map(|row| projected_route(row, experts));
        let mut ranked = zeros(words)?;
        let mut weights = zeros(slots)?;
        ranked_expert_rows(
            input,
            k,
            routes,
            &mut ranked,
            &mut weights,
            |id, selected| self.project_group(rows, c, id, selected, selected.len()),
        )?;
        drop(choices);

        let (shared, gate) = self.project_shared(rows, input, hidden)?;
        let mut output = vec![f32::NAN; input.len()];
        projector.transform(
            WindowTransform::RankedSum {
                width: c.hidden_size as usize,
                ranks: k,
                rows: &ranked,
                weights: &weights,
                shared: &shared,
                gate: &gate,
                output: &mut output,
            },
            rows.cancelled,
        )?;
        finite(&output)?;
        Ok(output)
    }

    fn project_group(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        id: usize,
        selected: &[&[f32]],
        count: usize,
    ) -> Result<Vec<f32>> {
        let batch = if rows.batch.is_vector() {
            rows.batch
        } else {
            GgmlBatch::for_rows(count)
        };
        let expert = Rows { batch, ..*rows };
        expert.with_selected_input(selected, |input| self.expert(&expert, c, input, id))
    }

    fn project_shared(
        &self,
        rows: &Rows<'_, '_>,
        input: &[f32],
        hidden: &mut Input<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if let Some(down) = try_swiglu(
            hidden,
            &self.shared_gate,
            Some(&self.shared_up),
            &self.shared_down,
            self.shared_gate.rows(),
        )? {
            return Ok((down, self.share.project(rows, input, hidden)?));
        }
        let mut gate = hidden.project(&self.shared_gate)?;
        let up = hidden.project(&self.shared_up)?;
        let shared = self.share.project(rows, input, hidden)?;
        rows.silu_in_place(&mut gate, Some(&up))?;
        drop(up);
        let down = rows.project(&self.shared_down, &gate)?;
        Ok((down, shared))
    }

    fn add_shared(
        &self,
        rows: &Rows<'_, '_>,
        input: &[f32],
        hidden: &mut Input<'_>,
        result: &mut [f32],
    ) -> Result<()> {
        let width = self.shared_gate.columns();
        let (down, shared) = self.project_shared(rows, input, hidden)?;
        for ((dst, v), w) in result
            .chunks_exact_mut(width)
            .zip(down.chunks_exact(width))
            .zip(shared)
        {
            accumulate(dst, v, crate::sigmoid(w));
        }
        finite(result)
    }

    fn expert(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        hidden: &mut Input<'_>,
        expert: usize,
    ) -> Result<Vec<f32>> {
        let gate = self.gate.select(expert)?;
        let up = self.up.as_ref().map(|up| up.select(expert)).transpose()?;
        let down = self.down.select(expert)?;
        let split = c.moe_intermediate_size as usize;
        if let Some(output) = try_swiglu(hidden, &gate, up.as_ref(), &down, split)? {
            return Ok(output);
        }
        let (mut gate, up) = hidden.project_pair(&gate, up.as_ref(), split)?;
        rows.silu_in_place(&mut gate, Some(&up))?;
        drop(up);
        rows.project(&down, &gate)
    }
}

fn try_swiglu(
    hidden: &Input<'_>,
    gate: &Projection,
    up: Option<&Projection>,
    down: &Projection,
    split: usize,
) -> Result<Option<Vec<f32>>> {
    use Projection::{Gguf, Original};
    let Input::Contiguous {
        rows,
        values,
        count,
    } = hidden
    else {
        return Ok(None);
    };
    let Some(projector) = rows.projector else {
        return Ok(None);
    };
    let cancel = rows.cancelled;
    check_cancelled(cancel)?;
    if split != down.columns()
        || down.rows() != gate.columns()
        || gate.columns().checked_mul(*count) != Some(values.len())
    {
        return Err(Error::Malformed("Qwen4 expert projection geometry".into()));
    }
    let output = match (gate, up, down) {
        (Gguf(g), Some(Gguf(u)), Gguf(d)) => {
            projector.try_swiglu_gguf(g, Some(u), d, values, cancel)?
        }
        (Gguf(g), None, Gguf(d)) => projector.try_swiglu_gguf(g, None, d, values, cancel)?,
        (Original(g), Some(Original(u)), Original(d)) => {
            projector.try_swiglu_original(g, Some(u), d, values, cancel)?
        }
        (Original(g), None, Original(d)) => {
            projector.try_swiglu_original(g, None, d, values, cancel)?
        }
        _ => return Err(Error::State("mixed Qwen4 expert sources".into())),
    };
    check_cancelled(cancel)?;
    if let Some(output) = &output
        && (output.len() != values.len() || !crate::all_finite_f32(output))
    {
        return Err(Error::State("invalid Qwen4 projected expert".into()));
    }
    Ok(output)
}

fn accumulate(dst: &mut [f32], values: &[f32], weight: f32) {
    for (sum, &v) in dst.iter_mut().zip(values) {
        *sum += v * weight;
    }
}

// Numeric FP32 IDs are exact over the validated expert domain. The grouped
// dispatcher rejects duplicate IDs per token before any plane is selected.
fn projected_route(
    choices: &[[f32; 2]],
    experts: usize,
) -> Result<impl ExactSizeIterator<Item = (usize, f32)> + '_> {
    let mut mass = 0.0f32;
    let mut prior = 1.;
    for &[id, weight] in choices {
        if !(0.0..experts as f32).contains(&id)
            || id.fract() != 0.
            || !(0.0..=prior).contains(&weight)
        {
            return Err(Error::State("invalid Qwen4 projected route".into()));
        }
        mass += weight;
        prior = weight;
    }
    // Allow the two ordered FP32 sums and rounding each quotient.
    if (mass - 1.).abs() > 4. * choices.len() as f32 * f32::EPSILON {
        return Err(Error::State("invalid Qwen4 projected router mass".into()));
    }
    Ok(choices.iter().map(|&[id, weight]| (id as usize, weight)))
}

fn route(
    ggml: Option<GgmlBatch>,
    logits: &[f32],
    k: usize,
) -> Result<impl ExactSizeIterator<Item = (usize, f32)> + use<>> {
    let mut prob = Vec::with_capacity(logits.len());
    let (selected, mass) = if let Some(batch) = ggml {
        let sum = ggml_source_exp_sum::<false>(logits, &mut prob);
        let inv = sum.recip() as f32;
        for p in &mut prob {
            *p *= inv;
        }
        let selected = batch.argsort_top_k(&prob, k)?;
        let mass = selected.iter().map(|&i| f64::from(prob[i])).sum::<f64>() as f32;
        (selected, mass)
    } else {
        // Source: scalar FP32 softmax and lower-ID ties, independent of batch size.
        finite(logits)?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        prob.extend(logits.iter().map(|&x| (x - max).exp()));
        let sum = prob.iter().sum::<f32>();
        for p in &mut prob {
            *p /= sum;
        }
        let selected = top_k(&prob, k)?;
        let mass = selected.iter().map(|&i| prob[i]).sum::<f32>();
        (selected, mass)
    };
    if !mass.is_finite() || mass <= 0. {
        return Err(Error::Malformed("Qwen4 router mass".into()));
    }
    // Only GGML clamps the selected sum to the smallest normal F16.
    let denominator = if ggml.is_some() {
        mass.max(1.0 / 16384.0)
    } else {
        mass
    };
    Ok(selected
        .into_iter()
        .map(move |i| (i, prob[i] / denominator)))
}

#[cfg(test)]
mod tests {
    use super::{GgmlBatch, route};

    #[test]
    fn original_routes_normalize_selected_mass_in_rank_order() {
        let logits = [0., 2f32.ln(), -2., 0.];
        let mut ranks = route(None, &logits, 2).unwrap();
        for (id, expected) in [(1, 2. / 3.), (0, 1. / 3.)] {
            let (chosen, weight) = ranks.next().unwrap();
            assert_eq!(chosen, id);
            assert!((weight - expected).abs() <= f32::EPSILON);
        }
        assert_eq!(ranks.next(), None);
        assert!(route(None, &[0., f32::NAN], 1).is_err());
    }

    #[test]
    fn ranked_weights_match_ggml_haswell() {
        // ggml_soft_max -> argsort_top_k -> get_rows -> sum_rows -> div.
        let logits: Vec<_> = (0..256)
            .map(|i| (((i * 59 + 7) % 257) - 128) as f32 / 32.)
            .collect();
        let actual = route(Some(GgmlBatch::Vector), &logits, 8)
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
            route(Some(GgmlBatch::Reference), &[0.; 4], 2)
                .unwrap()
                .eq([(0, 0.5), (1, 0.5)])
        );
        assert!(
            route(Some(GgmlBatch::Tiled), &[0.; 256], 8)
                .unwrap()
                .map(|(id, _)| id)
                .eq([176, 161, 162, 163, 164, 165, 166, 167])
        );
    }
}
