//! Full softmax before selection, normalized selected weights, SwiGLU then
//! down projection, ranked accumulation. The shared expert has a separate
//! sigmoid gate, never a slot in the routed top-k.
use super::super::{
    WindowProjector,
    rows::{Input, Projection},
    state::{extent, slots, zeros},
};
use super::{
    Error, Mixer, PromptTiles, Result, Rows, TextConfig, check_cancelled, combine, finite,
};
use std::borrow::Cow;
use zerogravity_artifacts::source_weights::{
    VerifiedExperts, VerifiedMatrix, VerifiedParameter, WindowRankedSum, WindowSwiGlu,
};
use zerogravity_core::accelerator::{MatVecRegion, WindowTransform};
use zerogravity_cpu::ops::{
    ExpertGroup, GgmlBatch, ggml_source_exp_sum, grouped_expert_dispatch_bytes,
    ranked_expert_batches, top_k, try_grouped_experts_tiled, try_parallel_experts,
};

type ExpertPlanes = (Projection, Option<Projection>, Projection);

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
                        check_cancelled(rows.cancelled)?;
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
                    // This tile is the complete logical operation, so the
                    // selected row count is also the expert's reduction size.
                    let project = |id, selected: &[&[f32]]| {
                        self.project_group(rows, c, id, selected, selected.len())
                    };
                    if tiles.parallel_experts {
                        try_parallel_experts(&input, k, routes, tiles.expert_workspace, project)?
                    } else {
                        try_grouped_experts_tiled(
                            &input,
                            k,
                            routes,
                            tile,
                            tiles.expert_workspace,
                            project,
                        )?
                    }
                    .ok_or_else(|| Error::Limit("Qwen4 ranked expert workspace".into()))?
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
        let (shared, gate) = self.project_shared(rows, input, hidden)?;
        if shared.len() != input.len() || gate.len() != tokens {
            return Err(Error::State("invalid shared expert output".into()));
        }
        let width = c.hidden_size as usize;
        let mut output = vec![f32::NAN; input.len()];
        // A ranked flight needs every expert of every selected token. Tile
        // only on token boundaries; streamed chains keep the full grouping.
        let span = projector
            .ranked_rows(k)
            .min(tokens)
            .min(WindowSwiGlu::MAX_CHAINS / k);
        let tile = if span == 0 { tokens } else { span };
        for (i, dst) in output.chunks_mut(tile * width).enumerate() {
            let first = i * tile;
            let count = dst.len() / width;
            let range = first * width..first * width + dst.len();
            let routes = choices[first * k..][..count * k]
                .chunks_exact(k)
                .map(|row| projected_route(row, experts));
            let shared = &shared[range.clone()];
            let gate = &gate[first..][..count];
            let mut weights = zeros(count * k)?;
            let mut ranked = None;
            ranked_expert_batches::<{ WindowSwiGlu::MAX_CHAINS }, _>(
                &input[range],
                k,
                routes,
                |groups| {
                    if span != 0 {
                        let mut order = [0; WindowSwiGlu::MAX_CHAINS];
                        let order = &mut order[..count * k];
                        for (row, (slot, weight)) in
                            groups.iter().flat_map(|g| g.destinations()).enumerate()
                        {
                            order[slot] = row;
                            weights[slot] = weight;
                        }
                        let sum = WindowRankedSum {
                            width,
                            ranks: k,
                            order,
                            weights: &weights,
                            shared,
                            gate,
                        };
                        if self.with_jobs(rows, c, groups, |jobs| {
                            let Some(reduced) =
                                projector.try_swiglu_ranked(jobs, sum, rows.cancelled)?
                            else {
                                return Ok(false);
                            };
                            if reduced.len() != dst.len() {
                                return Err(Error::State("invalid ranked expert output".into()));
                            }
                            dst.copy_from_slice(&reduced);
                            Ok(true)
                        })? {
                            return Ok(());
                        }
                    }
                    if ranked.is_none() {
                        ranked = Some(zeros(dst.len() * k)?);
                    }
                    self.project_batches(
                        rows,
                        c,
                        projector,
                        groups,
                        ranked.as_mut().unwrap(),
                        &mut weights,
                    )
                },
            )?;
            if let Some(ranked) = ranked {
                projector.transform(
                    WindowTransform::RankedSum {
                        width,
                        ranks: k,
                        rows: &ranked,
                        weights: &weights,
                        shared,
                        gate,
                        output: dst,
                    },
                    rows.cancelled,
                )?;
            }
            check_cancelled(rows.cancelled)?;
        }
        finite(&output)?;
        Ok(output)
    }

    fn select(&self, expert: usize) -> Result<ExpertPlanes> {
        Ok((
            self.gate.select(expert)?,
            self.up.as_ref().map(|up| up.select(expert)).transpose()?,
            self.down.select(expert)?,
        ))
    }

    fn project_batches(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        projector: &dyn WindowProjector,
        groups: &[ExpertGroup<'_>],
        ranked: &mut [f32],
        weights: &mut [f32],
    ) -> Result<()> {
        if groups.len() > 1 {
            if self.with_jobs(rows, c, groups, |jobs| {
                let outputs = projector.try_swiglu_batch(jobs, rows.cancelled)?;
                check_cancelled(rows.cancelled)?;
                let Some(outputs) = outputs else {
                    return Ok(false);
                };
                if outputs.len() != groups.len() {
                    return Err(Error::State("invalid Qwen4 expert batch size".into()));
                }
                for (group, output) in groups.iter().zip(&outputs) {
                    if !crate::all_finite_f32(output) {
                        return Err(Error::State("invalid Qwen4 projected expert".into()));
                    }
                    group.scatter(output, ranked, weights)?;
                }
                Ok(true)
            })? {
                return Ok(());
            }
            // The selected row count, not just the number of distinct experts,
            // can exceed one flight. Split only a pre-submission decline.
            if projector.prompt_rows() > 1 {
                let (left, right) = groups.split_at(groups.len() / 2);
                self.project_batches(rows, c, projector, left, ranked, weights)?;
                return self.project_batches(rows, c, projector, right, ranked, weights);
            }
        }
        let mut selected = Vec::new();
        for group in groups {
            selected.clear();
            selected.extend(group.inputs());
            let output = self.project_group(rows, c, group.id(), &selected, selected.len())?;
            group.scatter(&output, ranked, weights)?;
        }
        Ok(())
    }

    fn with_jobs(
        &self,
        rows: &Rows<'_, '_>,
        c: &TextConfig,
        groups: &[ExpertGroup<'_>],
        apply: impl FnOnce(&[WindowSwiGlu<'_>]) -> Result<bool>,
    ) -> Result<bool> {
        check_cancelled(rows.cancelled)?;
        // All down rows coexist until scatter. Only discontiguous groups
        // need an activation copy; decode borrows the mixed row throughout.
        let metadata = size_of::<(ExpertPlanes, Cow<'_, [f32]>)>()
            + size_of::<WindowSwiGlu<'_>>()
            + size_of::<Vec<f32>>();
        let mut live_rows = 0u128;
        for group in groups {
            let count = group.inputs().len() as u128;
            live_rows += count;
            if group.contiguous_input().is_none() {
                live_rows += count;
            }
        }
        let bytes = extent(
            groups.len() as u128 * metadata as u128
                + live_rows * u128::from(c.hidden_size) * size_of::<f32>() as u128,
        )?;
        let _scratch = match rows.source.reserve_workspace(bytes) {
            Err(Error::Resource(_) | Error::Limit(_)) => return Ok(false),
            result => result?,
        };

        let (Ok(mut batch), Ok(mut jobs)) = (slots(groups.len()), slots(groups.len())) else {
            return Ok(false);
        };
        for group in groups {
            let input = if let Some(values) = group.contiguous_input() {
                Cow::Borrowed(values)
            } else {
                let inputs = group.inputs();
                let Ok(mut values) = slots(inputs.len() * c.hidden_size as usize) else {
                    return Ok(false);
                };
                for row in inputs {
                    values.extend_from_slice(row);
                }
                Cow::Owned(values)
            };
            batch.push((self.select(group.id())?, input));
        }
        for (group, ((gate, up, down), input)) in groups.iter().zip(&batch) {
            jobs.push(swiglu_job(
                gate,
                up.as_ref(),
                down,
                c.moe_intermediate_size as usize,
                input,
                group.inputs().len(),
            )?);
        }
        check_cancelled(rows.cancelled)?;
        apply(&jobs)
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
        let (gate, up, down) = self.select(expert)?;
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
    let output = match swiglu_job(gate, up, down, split, values, *count)? {
        WindowSwiGlu::Gguf {
            gate,
            up,
            down,
            input,
        } => projector.try_swiglu_gguf(gate, up, down, input, cancel)?,
        WindowSwiGlu::Original {
            gate,
            up,
            down,
            input,
        } => projector.try_swiglu_original(gate, up, down, input, cancel)?,
    };
    check_cancelled(cancel)?;
    if let Some(output) = &output
        && (output.len() != values.len() || !crate::all_finite_f32(output))
    {
        return Err(Error::State("invalid Qwen4 projected expert".into()));
    }
    Ok(output)
}

fn swiglu_job<'a>(
    gate: &'a Projection,
    up: Option<&'a Projection>,
    down: &'a Projection,
    split: usize,
    input: &'a [f32],
    count: usize,
) -> Result<WindowSwiGlu<'a>> {
    use Projection::{Gguf, Original};
    if split != down.columns()
        || down.rows() != gate.columns()
        || split.checked_mul(if up.is_some() { 1 } else { 2 }) != Some(gate.rows())
        || up.is_some_and(|u| u.rows() != split || u.columns() != gate.columns())
        || gate.columns().checked_mul(count) != Some(input.len())
    {
        return Err(Error::Malformed("Qwen4 expert projection geometry".into()));
    }
    let mixed = || Error::State("mixed Qwen4 expert sources".into());
    match (gate, down) {
        (Gguf(gate), Gguf(down)) => Ok(WindowSwiGlu::Gguf {
            gate,
            up: match up {
                Some(Gguf(up)) => Some(up),
                None => None,
                _ => return Err(mixed()),
            },
            down,
            input,
        }),
        (Original(gate), Original(down)) => Ok(WindowSwiGlu::Original {
            gate,
            up: match up {
                Some(Original(up)) => Some(up),
                None => None,
                _ => return Err(mixed()),
            },
            down,
            input,
        }),
        _ => Err(mixed()),
    }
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
