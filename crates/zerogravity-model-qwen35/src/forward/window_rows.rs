//! Share each source matrix across prompt rows, not their causal state.
use super::*;
use crate::accelerator::program::SourceTensor;
use crate::host_math::{HostMath, HostValue};
use crate::hybrid_decoder::HybridDecoder;
use crate::source::binding::{
    OriginalWindowOperators, SourceLayerState, SourceStep, WindowCpuSession,
};

pub(crate) fn window_source_prompt(
    source: &OriginalWindowOperators,
    math: &mut HostMath<'_, '_, '_>,
    states: &mut [SourceLayerState<HostValue>],
    tokens: &[u32],
    step: SourceStep,
) -> Result<HostValue> {
    if !(2..=WindowCpuSession::PROMPT_ROWS).contains(&tokens.len()) {
        return Err(Error::Limit("source prompt row count".into()));
    }
    let (layers, row) = source_decoder(source, math, states, step, tokens.len(), ())?;
    let mut prompt = WindowRows { row, tokens };
    let [output] = crate::hybrid_decoder::compose(layers, &mut prompt)?
        .try_into()
        .map_err(|_| Error::State("source prompt last readout".into()))?;
    Ok(output)
}

type Rows = Vec<HostValue>;

struct WindowRows<'a, 'e, 's, 't> {
    row: SourceDecoder<'a, HostMath<'e, 's, 't>, ()>,
    tokens: &'a [u32],
}

impl<'a, 'e, 's, 't> WindowRows<'a, 'e, 's, 't> {
    fn project(&mut self, role: QwenMatrixRole, input: &[HostValue]) -> Result<Rows> {
        self.project_tensor(self.row.source.matrix_descriptor(role)?, input)
    }

    fn project_tensor(&mut self, tensor: SourceTensor, input: &[HostValue]) -> Result<Rows> {
        if input.len() != self.tokens.len() {
            return Err(Error::State("source prompt projection row count".into()));
        }
        self.row.math.project_window_rows(tensor, input)
    }

    // Install each successor in the caller's private proposal before the next
    // row. The next layer starts again at the original prompt frontier.
    fn evolve<T>(
        &mut self,
        layer: usize,
        inputs: impl Iterator<Item = T>,
        mut step: impl FnMut(&mut SourceDecoder<'a, HostMath<'e, 's, 't>, ()>, T) -> Result<HostValue>,
    ) -> Result<Rows> {
        let position = self.row.position;
        let mut gated = Vec::with_capacity(self.tokens.len());
        for (offset, input) in inputs.enumerate() {
            self.row.position = position + offset;
            gated.push(step(&mut self.row, input)?);
            self.row.install_evolved(layer)?;
        }
        self.row.position = position;
        Ok(gated)
    }
}

fn no_residual<T>(residual: Option<T>) -> Result<()> {
    if residual.is_some() {
        return Err(Error::State("source prompt deferred BF16 residual".into()));
    }
    Ok(())
}

impl HybridDecoder for WindowRows<'_, '_, '_, '_> {
    type Value = Rows;
    type GdnInputs = [Rows; 4];
    type AttentionInputs = (AttentionGeometry, [SourceParameter; 2], [Rows; 3]);
    type FfnInputs = [Rows; 2];

    fn embedding(&mut self) -> Result<Rows> {
        self.tokens
            .iter()
            .map(|&token| {
                self.row.token = Some(token as usize);
                self.row.embedding()
            })
            .collect()
    }

    fn input_norm(
        &mut self,
        layer: usize,
        branch: Rows,
        residual: Option<Rows>,
    ) -> Result<(Rows, Rows)> {
        no_residual(residual)?;
        branch
            .into_iter()
            .map(|x| self.row.input_norm(layer, x, None))
            .collect()
    }

    fn gdn_inputs(&mut self, layer: usize, normal: &Rows) -> Result<Self::GdnInputs> {
        if !matches!(
            &self.row.states[layer],
            SourceLayerState::Gdn {
                full_history: Some(_),
                ..
            }
        ) {
            return Err(Error::State(
                "source prompt requires full GDN history".into(),
            ));
        }
        source_gdn_inputs(layer, |role| self.project(role, normal))
    }

    fn gdn_evolve(
        &mut self,
        layer: usize,
        [qkv, gate, alpha, beta]: Self::GdnInputs,
    ) -> Result<Rows> {
        let inputs = qkv.into_iter().zip(gate).zip(alpha.into_iter().zip(beta));
        self.evolve(layer, inputs, |row, ((qkv, gate), (alpha, beta))| {
            row.gdn_evolve(layer, [qkv, gate, alpha, beta])
        })
    }

    fn attention_inputs(&mut self, layer: usize, normal: &Rows) -> Result<Self::AttentionInputs> {
        let roles = self.row.checked_attention_roles(layer)?;
        Ok((
            attention_heads(&roles),
            [roles.query_norm, roles.key_norm],
            [
                self.project_tensor(roles.query, normal)?,
                self.project_tensor(roles.key, normal)?,
                self.project_tensor(roles.value, normal)?,
            ],
        ))
    }

    fn attention_evolve(
        &mut self,
        layer: usize,
        (heads, norms, [query, key, value]): Self::AttentionInputs,
    ) -> Result<Rows> {
        let inputs = query.into_iter().zip(key).zip(value);
        self.evolve(layer, inputs, |row, ((q, k), v)| {
            let p = attention_head_norm(row.math, heads, norms.clone(), [q, k, v])?;
            row.attention_evolve(layer, p)
        })
    }

    fn attention_output(&mut self, layer: usize, kind: LayerKind, value: Rows) -> Result<Rows> {
        self.project(source_attention_output(layer, kind), &value)
    }

    fn post_attention_norm(
        &mut self,
        layer: usize,
        branch: Rows,
        carried: Rows,
    ) -> Result<(Rows, Rows)> {
        branch
            .into_iter()
            .zip(carried)
            .map(|(x, skip)| self.row.post_attention_norm(layer, x, skip))
            .collect()
    }

    fn ffn_inputs(&mut self, layer: usize, normal: &Rows) -> Result<Self::FfnInputs> {
        source_ffn_inputs(layer, |role| self.project(role, normal))
    }

    fn ffn_activate(&mut self, layer: usize, [gate, up]: Self::FfnInputs) -> Result<Rows> {
        gate.into_iter()
            .zip(up)
            .map(|(gate, up)| self.row.ffn_activate(layer, [gate, up]))
            .collect()
    }

    fn ffn_output(&mut self, layer: usize, value: Rows) -> Result<Rows> {
        self.project(QwenMatrixRole::FfnDown(layer), &value)
    }

    fn finish_layer(
        &mut self,
        layer: usize,
        branch: Rows,
        carried: Rows,
    ) -> Result<(Rows, Option<Rows>)> {
        let mut output = Vec::with_capacity(self.tokens.len());
        for (x, skip) in branch.into_iter().zip(carried) {
            let (value, residual) = self.row.finish_layer(layer, x, skip)?;
            no_residual(residual)?;
            output.push(value);
        }
        Ok((output, None))
    }

    fn finish_model(&mut self, branch: Rows, residual: Option<Rows>) -> Result<Rows> {
        no_residual(residual)?;
        let last = branch
            .into_iter()
            .next_back()
            .ok_or_else(|| Error::State("source prompt missing last row".into()))?;
        Ok(vec![self.row.finish_model(last, None)?])
    }
}
