//! Borrowed source operations; admission, flights and roots remain caller-owned.
#[cfg(test)]
mod cached_coefficients_tests;
mod cohort_gdn;
use super::{
    cold::{Cold, view},
    *,
};
pub(super) use cohort_gdn::cohort_gdn_words;
use cubecl::{prelude::*, server::Handle};
use zerogravity_core::accelerator::program::{InvocationPhase, SourceGdnGeometry, SourceParameter};

pub(super) enum GdnState<'a> {
    Chunk {
        prior: &'a Handle,
        next: &'a Handle,
        private_next: Option<&'a [Handle]>,
    },
    Cached {
        priors: &'a [Handle],
        candidates: &'a [Handle],
    },
}

pub(super) fn arg(h: &Handle, n: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(h.clone(), n) }
}
pub(super) fn grid(n: usize) -> CubeCount {
    CubeCount::Static((n as u32).div_ceil(32), 1, 1)
}
pub(super) fn dim() -> CubeDim {
    CubeDim::new_1d(32)
}
impl Cold {
    pub(super) fn s(&self, index: usize, words: usize) -> Result<Handle> {
        view(
            &self.scratch[index],
            0,
            words
                .checked_mul(4)
                .ok_or_else(|| Error::Limit("text-execution scratch words".into()))?,
        )
    }
    pub(super) fn table(&self, index: usize, bytes: usize) -> Result<Handle> {
        view(&self.tables[index], 0, bytes)
    }
    pub(super) fn silu_table_arg(&self) -> Result<BufferArg> {
        let table = self.silu_table()?;
        Ok(arg(
            &table,
            table.size_in_used() as usize / size_of::<f32>(),
        ))
    }
    pub(super) fn trig_table(&self) -> Result<Handle> {
        self.table(2, std::mem::size_of_val(&crate::source_trig::cpu::TABLES))
    }
    pub(super) fn parameter(&self, p: &SourceParameter) -> Result<Handle> {
        if self.layout.parameters.get(&p.name) != Some(p) {
            return Err(Error::State(
                "text-execution learned parameter descriptor changed".into(),
            ));
        }
        let n = p
            .shape
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(usize::try_from(*b).ok()?))
            .ok_or_else(|| Error::Limit("text-execution parameter words".into()))?;
        view(
            self.parameters
                .get(&p.name)
                .ok_or_else(|| Error::State("text-execution missing parameter owner".into()))?,
            0,
            n * 4,
        )
    }
    pub(super) fn status_view(&self) -> Result<Handle> {
        view(&self.status, 0, 4)
    }
    pub(super) fn zero_view(&self) -> Result<Handle> {
        view(&self.zero, 0, 4)
    }
    pub(super) fn packed_rms(
        &self,
        descriptor: &zerogravity_core::accelerator::program::SourceOperator,
        inputs: &[Handle],
        outputs: &[Handle],
        packed: &Handle,
        rows: usize,
    ) -> Result<usize> {
        use crate::source_rms::{Gamma, RmsInput, region};
        use zerogravity_core::accelerator::program::SourceOperatorKind;
        let (g, input) = match descriptor.kind() {
            SourceOperatorKind::Rms(g) => (g, RmsInput::Direct(&inputs[0])),
            SourceOperatorKind::ResidualRms(g) => (
                g,
                RmsInput::Residual {
                    input: &inputs[0],
                    prior: &inputs[1],
                    residual: &outputs[1],
                },
            ),
            _ => return Err(Error::State("packed RMS producer".into())),
        };
        region::launch_native_packed(
            self.service.client(),
            &self.s(layout::RMS.start, rows)?,
            input,
            Some(&self.parameter(&descriptor.parameters()[0])?),
            &outputs[0],
            packed,
            &self.status_view()?,
            &self.zero_view()?,
            g.width,
            rows,
            Gamma::OnePlusRaw,
        )
    }

    pub(super) fn rms(
        &self,
        input: &Handle,
        gamma: &Handle,
        output: &Handle,
        width: usize,
        groups: usize,
        mode: crate::source_rms::Gamma,
    ) -> Result<usize> {
        self.rms_input(input, None, gamma, output, width, groups, mode)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn residual_rms(
        &self,
        input: &Handle,
        prior: &Handle,
        residual: &Handle,
        gamma: &Handle,
        output: &Handle,
        width: usize,
        groups: usize,
        mode: crate::source_rms::Gamma,
    ) -> Result<usize> {
        self.rms_input(
            input,
            Some((prior, residual)),
            gamma,
            output,
            width,
            groups,
            mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_input(
        &self,
        input: &Handle,
        residual: Option<(&Handle, &Handle)>,
        gamma: &Handle,
        output: &Handle,
        width: usize,
        groups: usize,
        mode: crate::source_rms::Gamma,
    ) -> Result<usize> {
        if self.layout.native_row_regions() {
            use crate::source_rms::{RmsInput, region};
            let input = match residual {
                Some((prior, residual)) => RmsInput::Residual {
                    input,
                    prior,
                    residual,
                },
                None => RmsInput::Direct(input),
            };
            let launch = if residual.is_some() {
                region::launch
            } else {
                region::launch_native
            };
            return launch(
                self.service.client(),
                &self.s(layout::RMS.start, groups)?,
                input,
                Some(gamma),
                output,
                &self.status_view()?,
                &self.zero_view()?,
                width,
                groups,
                mode,
            );
        }
        let (bytes, tiles) = rms_tiles(width, groups)?;
        // Validate the complete borrowed vectors before submitting any tile.
        subview(input, 0, bytes)?;
        subview(output, 0, bytes)?;
        if let Some((prior, residual)) = residual {
            subview(prior, 0, bytes)?;
            subview(residual, 0, bytes)?;
        }
        let lengths =
            crate::source_rms::scratch_words(width, groups.min(crate::source_rms::MAX_GROUPS))?;
        let scratch = lengths
            .into_iter()
            .enumerate()
            .map(|(i, n)| self.s(layout::RMS.start + i, n))
            .collect::<Result<Vec<_>>>()?;
        let mut count = 0;
        for (offset, bytes, groups) in tiles {
            let input = subview(input, offset, bytes)?;
            let output = subview(output, offset, bytes)?;
            count += if let Some((prior, residual)) = residual {
                crate::source_rms::launch_residual(
                    self.service.client(),
                    &scratch,
                    &input,
                    &subview(prior, offset, bytes)?,
                    &subview(residual, offset, bytes)?,
                    Some(gamma),
                    &output,
                    &self.status_view()?,
                    &self.zero_view()?,
                    width,
                    groups,
                    mode,
                )?
            } else {
                crate::source_rms::launch(
                    self.service.client(),
                    &scratch,
                    &input,
                    Some(gamma),
                    &output,
                    &self.status_view()?,
                    &self.zero_view()?,
                    width,
                    groups,
                    mode,
                )?
            };
        }
        Ok(count)
    }
    pub(super) fn sigmoid(
        &self,
        input: &Handle,
        output: &Handle,
        elements: usize,
    ) -> Result<usize> {
        self.sigmoid_calls(input, output, elements, 1)
    }
    fn sigmoid_calls(
        &self,
        input: &Handle,
        output: &Handle,
        call_words: usize,
        calls: usize,
    ) -> Result<usize> {
        let table = self.table(1, 72 * 8)?;
        let status = self.status_view()?;
        let cap = self.scratch[layout::SIGMOID_SHIFT].bytes() / 8;
        let elements = call_words
            .checked_mul(calls)
            .ok_or_else(|| Error::Limit("text-execution sigmoid calls".into()))?;
        if elements == 0 || cap == 0 || (calls != 1 && elements > cap) {
            return Err(Error::State("text-execution sigmoid extent".into()));
        }
        // Use the original bounded shift scratch for all independent elements.
        subview(input, 0, elements * 4)?;
        subview(output, 0, elements * 4)?;
        let mut count = 0;
        for first in (0..elements).step_by(cap) {
            let n = cap.min(elements - first);
            let input = subview(input, first * 4, n * 4)?;
            let output = subview(output, first * 4, n * 4)?;
            let shifted = self.s(layout::SIGMOID_SHIFT, n * 2)?;
            unsafe {
                crate::source_sigmoid::call_shift::launch_unchecked(
                    self.service.client(),
                    grid(n),
                    dim(),
                    arg(&input, n),
                    arg(&table, 72),
                    arg(&shifted, n),
                    n as u32,
                );
                // Grouped cached calls fit one tile. Preserve each original
                // call's scalar tail even when adjacent calls fill a wave.
                let span = n / calls;
                crate::source_sigmoid::call::launch_unchecked(
                    self.service.client(),
                    CubeCount::Static(span.div_ceil(32) as u32, calls as u32, 1),
                    dim(),
                    arg(&input, n),
                    arg(&table, 72),
                    arg(&shifted, n),
                    arg(&output, n),
                    arg(&status, 1),
                    span as u32,
                );
            }
            count += 2;
        }
        Ok(count)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn(
        &self,
        flight: &crate::resident_leases::ResidentSubmission<'_>,
        activated: &Handle,
        gate: &Handle,
        ba: &Handle,
        prior: &Handle,
        next: &Handle,
        output: &Handle,
        packed_output: Option<&Handle>,
        parameters: &[SourceParameter],
        geometry: SourceGdnGeometry,
        rows: usize,
        mode: InvocationPhase,
    ) -> Result<usize> {
        if rows > layout::GDN_CHUNK_ROWS {
            if mode != InvocationPhase::Prefill
                || !self.layout.native_row_regions()
                || packed_output.is_some()
                || rows > self.layout.region_rows
            {
                return Err(Error::State("larger prefill recurrent region".into()));
            }
            let vh = geometry.value_heads;
            let channels = (2 * geometry.key_heads + vh) * 128;
            let values = vh * 128;
            let chain = self.s(layout::STATE_CHAIN, vh * 16384)?;
            let chunks = rows.div_ceil(layout::GDN_CHUNK_ROWS);
            let mut previous = prior.clone();
            let mut count = 0usize;
            for (index, first) in (0..rows).step_by(layout::GDN_CHUNK_ROWS).enumerate() {
                let n = layout::GDN_CHUNK_ROWS.min(rows - first);
                // Final output is always the original candidate. Intermediate
                // states live only on the ordered queue within this flight.
                let target = if (chunks - index).is_multiple_of(2) {
                    &chain
                } else {
                    next
                };
                let av = subview(activated, first * channels * 4, n * channels * 4)?;
                let gv = subview(gate, first * values * 4, n * values * 4)?;
                let bv = subview(ba, first * vh * 2 * 4, n * vh * 2 * 4)?;
                let ov = subview(output, first * values * 4, n * values * 4)?;
                let state = if n == 1 {
                    GdnState::Cached {
                        priors: std::slice::from_ref(&previous),
                        candidates: std::slice::from_ref(target),
                    }
                } else {
                    GdnState::Chunk {
                        prior: &previous,
                        next: target,
                        private_next: None,
                    }
                };
                count += self.gdn_with_scratch(
                    flight,
                    &av,
                    &gv,
                    &bv,
                    state,
                    &ov,
                    None,
                    parameters,
                    geometry,
                    n,
                    1,
                    self.chunk_solve,
                    |i, words| self.s(i, words),
                )?;
                previous = target.clone();
            }
            return Ok(count);
        }
        self.gdn_with_scratch(
            flight,
            activated,
            gate,
            ba,
            match mode {
                InvocationPhase::Prefill => GdnState::Chunk {
                    prior,
                    next,
                    private_next: None,
                },
                InvocationPhase::Decode => GdnState::Cached {
                    priors: std::slice::from_ref(prior),
                    candidates: std::slice::from_ref(next),
                },
            },
            output,
            packed_output,
            parameters,
            geometry,
            rows,
            1,
            self.chunk_solve,
            |i, words| self.s(i, words),
        )
    }

    // Callers supply the same logical scratch roles, from the cold arena for
    // one request or the priced cohort arena for multiple private sequences.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gdn_with_scratch(
        &self,
        flight: &crate::resident_leases::ResidentSubmission<'_>,
        activated: &Handle,
        gate: &Handle,
        ba: &Handle,
        state: GdnState<'_>,
        output: &Handle,
        packed_output: Option<&Handle>,
        parameters: &[SourceParameter],
        geometry: SourceGdnGeometry,
        rows_per_lane: usize,
        lanes: usize,
        method: crate::source_gdn::chunk::execution::NativeSolve,
        scratch: impl Fn(usize, usize) -> Result<Handle>,
    ) -> Result<usize> {
        if let GdnState::Cached { priors, candidates } = &state
            && (rows_per_lane != 1
                || (lanes != 1 && !zerogravity_core::provider::is_cohort_width(lanes))
                || (lanes != 1 && !self.layout.native_row_regions())
                || priors.len() != lanes
                || candidates.len() != lanes)
        {
            return Err(Error::State("cached GDN private state coverage".into()));
        }
        let rows = rows_per_lane * lanes;
        let kh = geometry.key_heads;
        let vh = geometry.value_heads;
        let width = vh * 128;
        let channels = (2 * kh + vh) * 128;
        let n = rows * width;
        let coeff = rows * vh;
        let client = self.service.client();
        let status = self.status_view()?;
        let a = self.parameter(&parameters[0])?;
        let bias = self.parameter(&parameters[1])?;
        let gamma = self.parameter(&parameters[2])?;
        let normal = self.table(0, 256 * 4)?;
        let a_exp = self.s(layout::A_EXP, vh)?;
        let beta_input = scratch(layout::BETA_INPUT, coeff)?;
        let beta = scratch(layout::BETA, coeff)?;
        let decay_log = scratch(layout::LOG_DECAY, coeff)?;
        let core = scratch(layout::CORE, n)?;
        let native_cached =
            matches!(&state, GdnState::Cached { .. }) && self.layout.native_row_regions();
        let mut count = 0;
        if !native_cached {
            unsafe {
                crate::source_standalone_exp::normal_vector::launch_unchecked(
                    client,
                    grid(vh),
                    dim(),
                    arg(&a, vh),
                    arg(&normal, 256),
                    arg(&a_exp, vh),
                    arg(&status, 1),
                    vh,
                );
                super::kernels::coefficients::launch_unchecked(
                    client,
                    grid(coeff),
                    dim(),
                    arg(ba, coeff * 2),
                    arg(&bias, vh),
                    arg(&a_exp, vh),
                    arg(&beta_input, coeff),
                    arg(&decay_log, coeff),
                    arg(&status, 1),
                    rows as u32,
                    vh,
                    self.layout.native_row_regions(),
                );
            }
            count += 2;
        }
        // Sigmoid's vector/scalar tail is defined by the original call (e.g.
        // 16 heads and odd rows), not by the size of the pooled activation.
        let lane_coeff = rows_per_lane * vh;
        match state {
            GdnState::Chunk {
                prior,
                next,
                private_next,
            } => {
                if coeff <= self.scratch[layout::SIGMOID_SHIFT].bytes() / 8 {
                    count += self.sigmoid_calls(&beta_input, &beta, lane_coeff, lanes)?;
                } else {
                    for lane in 0..lanes {
                        let offset = lane * lane_coeff * 4;
                        count += self.sigmoid(
                            &subview(&beta_input, offset, lane_coeff * 4)?,
                            &subview(&beta, offset, lane_coeff * 4)?,
                            lane_coeff,
                        )?;
                    }
                }
                use crate::source_gdn::chunk::execution::{Geometry, Inputs, Vectors};
                let native_solve = (geometry.contract
                    == zerogravity_core::accelerator::program::GdnContract::HipRocBlasF32SolveV2)
                    .then_some(method);
                let staged;
                let vectors = if native_solve.is_none() {
                    staged = [
                        scratch(layout::QUERY, n)?,
                        scratch(layout::KEY, n)?,
                        scratch(layout::VALUE, n)?,
                    ];
                    let [q, k, v] = staged.each_ref();
                    unsafe {
                        super::kernels::repeat_qkv::launch_unchecked(
                            client,
                            grid(n),
                            dim(),
                            arg(activated, rows * channels),
                            arg(q, n),
                            arg(k, n),
                            arg(v, n),
                            rows as u32,
                            kh,
                            vh,
                        );
                    }
                    count += 1;
                    Vectors::Split([q, k, v])
                } else {
                    Vectors::Activated {
                        qkv: activated,
                        key_heads: kh,
                    }
                };
                let g = if lanes == 1 {
                    Geometry::new(rows_per_lane, vh)?
                } else {
                    Geometry::cohort(rows_per_lane, vh, lanes)?
                };
                let out = g
                    .output_words()
                    .into_iter()
                    .enumerate()
                    .map(|(i, n)| match i {
                        17 => Ok(next.clone()),
                        18 => Ok(core.clone()),
                        _ => scratch(layout::CHUNK.start + i, n),
                    })
                    .collect::<Result<Vec<_>>>()?;
                let temp = g
                    .scratch_words()
                    .into_iter()
                    .enumerate()
                    .map(|(i, n)| scratch(layout::CHUNK_SCRATCH.start + i, n))
                    .collect::<Result<Vec<_>>>()?;
                let rare = self.table(4, 128 * 8)?;
                let inputs = Inputs {
                    vectors,
                    beta: &beta,
                    log_decay: &decay_log,
                    prior,
                };
                let outputs = std::array::from_fn(|i| &out[i]);
                let temp = [&temp[0], &temp[1]];
                let dense = self
                    .rocblas_workspace
                    .as_ref()
                    .map(|workspace| {
                        crate::hip::dense::Dense::new(
                            &self.native,
                            &self.service,
                            workspace,
                            flight,
                        )
                    })
                    .transpose()?;
                count += crate::source_gdn::chunk::execution::launch_with_dense(
                    client,
                    g,
                    self.guarded_triangular,
                    inputs,
                    outputs,
                    temp,
                    &normal,
                    &rare,
                    &status,
                    native_solve,
                    private_next,
                    self.layout.ordered_f32_products,
                    dense.as_ref().map(|dense| {
                        move |command: crate::dense::Command<'_>| {
                            // SAFETY: the original flight and shared chunk validate all views,
                            // scratch and private state remain retained through completion.
                            unsafe { dense.enqueue(command) }
                        }
                    }),
                )?;
            }
            GdnState::Cached { priors, candidates } => {
                // Same decay view as the staged route; no prior/candidate binding here.
                let decay = if lanes == 1 {
                    self.s(layout::DECAY, vh)?
                } else {
                    beta_input.clone()
                };
                if native_cached {
                    let tables = self.table(1, 72 * 8)?;
                    let shifted = self.s(layout::SIGMOID_SHIFT, coeff * 2)?;
                    count += cached_coefficients(
                        client, ba, &bias, &a, &normal, &tables, &decay_log, &shifted, &beta,
                        &decay, &status, vh, lanes,
                    )?;
                } else {
                    count += self.sigmoid_calls(&beta_input, &beta, vh, lanes)?;
                    unsafe {
                        crate::source_standalone_exp::normal_vector::launch_unchecked(
                            client,
                            CubeCount::Static(vh.div_ceil(32) as u32, lanes as u32, 1),
                            dim(),
                            arg(&decay_log, coeff),
                            arg(&normal, 256),
                            arg(&decay, coeff),
                            arg(&status, 1),
                            vh,
                        );
                    }
                    count += 1;
                }
                count += self.cached_gdn(
                    geometry, activated, priors, candidates, &beta, &decay, &core, &status,
                )?;
            }
        }
        let bf16_gamma = parameters[2].kind
            == zerogravity_core::encoding::StoredTensorEncoding::Scalar(
                zerogravity_core::encoding::ScalarDType::Bf16,
            );
        if let Some(packed) = packed_output {
            if !native_cached || !self.layout.silu_lookup {
                return Err(Error::State("gated packed RMS selection".into()));
            }
            let table = self.silu_table()?;
            unsafe {
                crate::hip::ordered_rows::OrderedRows::gated_rms_packed(
                    client,
                    rows * vh,
                    bf16_gamma,
                    [&core, gate, &gamma, &table, &self.zero_view()?],
                    [output, packed],
                    &status,
                )?;
            }
            return Ok(count + 1);
        }
        let normalized = scratch(layout::NORMAL, n)?;
        count += self.rms(
            &core,
            &gamma,
            &normalized,
            128,
            rows * vh,
            crate::source_rms::Gamma::DirectF32AfterBf16,
        )?;
        if self.layout.native_row_regions() {
            // Independent head/token rows share one exact gate launch.
            subview(gate, 0, n * 4)?;
            subview(output, 0, n * 4)?;
            unsafe {
                crate::source_activation::gated_rows::launch_unchecked(
                    client,
                    grid(n),
                    dim(),
                    arg(&normalized, n),
                    arg(gate, n),
                    arg(output, n),
                    arg(&status, 1),
                    self.silu_table_arg()?,
                    bf16_gamma,
                    self.layout.silu_lookup,
                );
            }
            return Ok(count + 1);
        }
        for row in 0..rows {
            let normalized_row = subview(&normalized, row * width * 4, width * 4)?;
            let gate_row = subview(gate, row * width * 4, width * 4)?;
            let output_row = subview(output, row * width * 4, width * 4)?;
            unsafe {
                crate::source_activation::gated::launch_unchecked(
                    client,
                    grid(width),
                    dim(),
                    arg(&normalized_row, width),
                    arg(&gate_row, width),
                    arg(&output_row, width),
                    arg(&status, 1),
                    width,
                    bf16_gamma,
                );
            }
            count += 1;
        }
        Ok(count)
    }

    // Prepare independent head rows together; the state transition still uses
    // one immutable prior and one private candidate per member.
    #[allow(clippy::too_many_arguments)]
    fn cached_gdn(
        &self,
        geometry: SourceGdnGeometry,
        activated: &Handle,
        priors: &[Handle],
        candidates: &[Handle],
        beta: &Handle,
        decay: &Handle,
        core: &Handle,
        status: &Handle,
    ) -> Result<usize> {
        use crate::source_gdn::recurrent as r;
        let kh = geometry.key_heads;
        let vh = geometry.value_heads;
        let width = vh * 128;
        let channels = (2 * kh + vh) * 128;
        let state = vh * 16384;
        let client = self.service.client();
        let lanes = priors.len();
        let q = self.s(layout::QUERY, lanes * width)?;
        let k = self.s(layout::KEY, lanes * width)?;
        let launch_inputs = || unsafe {
            r::normalize_qk_plane32::launch_unchecked(
                client,
                CubeCount::Static((lanes * vh) as u32, 1, 1),
                dim(),
                arg(activated, lanes * channels),
                arg(&q, lanes * width),
                arg(&k, lanes * width),
                arg(status, 1),
                lanes as u32,
                kh,
                vh,
                true,
            );
        };
        if self.layout.native_row_regions() {
            launch_inputs();
            // V2 cold admission requires the qualified gfx1151 owner.
            // The cohort flight has authenticated independent root views.
            unsafe {
                crate::hip::gdn::enqueue_cached(
                    client,
                    vh,
                    2 * kh * 128,
                    priors,
                    candidates,
                    [
                        decay,
                        &k,
                        &subview(activated, 0, lanes * channels * 4)?,
                        beta,
                        &q,
                        core,
                        status,
                    ],
                )?;
            }
            return Ok(2);
        }
        let (prior, next) = (&priors[0], &candidates[0]);
        let decayed = self.s(layout::DECAYED, state)?;
        let memory = self.s(layout::MEMORY, width)?;
        let delta = self.s(layout::DELTA, width)?;
        launch_inputs();
        unsafe {
            r::decayed::launch_unchecked(
                client,
                grid(state),
                dim(),
                arg(prior, state),
                arg(decay, vh),
                arg(&decayed, state),
                arg(status, 1),
                state,
                false,
            );
            r::key_reduce::launch_unchecked(
                client,
                grid(width),
                dim(),
                arg(&decayed, state),
                arg(&k, width),
                arg(&memory, width),
                arg(status, 1),
                width,
                false,
            );
            r::delta::launch_unchecked(
                client,
                grid(width),
                dim(),
                arg(activated, channels),
                arg(&memory, width),
                arg(beta, vh),
                arg(&delta, width),
                arg(status, 1),
                1u32,
                kh,
                width,
            );
            r::state_update::launch_unchecked(
                client,
                grid(state),
                dim(),
                arg(&decayed, state),
                arg(&k, width),
                arg(&delta, width),
                arg(activated, channels),
                arg(beta, vh),
                arg(next, state),
                arg(status, 1),
                kh,
                state,
                false,
            );
            r::key_reduce::launch_unchecked(
                client,
                grid(width),
                dim(),
                arg(next, state),
                arg(&q, width),
                arg(core, width),
                arg(status, 1),
                width,
                true,
            );
        }
        Ok(6)
    }
}

// Checked, borrowed views only. The grid Y extent is the number of true
// decode rows, not a padded batch folded into the sigmoid's vector width.
#[allow(clippy::too_many_arguments)]
fn cached_coefficients(
    client: &cubecl::client::Client,
    packed: &Handle,
    bias: &Handle,
    a_log: &Handle,
    normal: &Handle,
    tables: &Handle,
    log_decay: &Handle,
    shifted: &Handle,
    beta: &Handle,
    decay: &Handle,
    status: &Handle,
    heads: usize,
    rows: usize,
) -> Result<usize> {
    let n = heads
        .checked_mul(rows)
        .filter(|&n| n != 0 && n <= u32::MAX as usize / 8)
        .ok_or_else(|| Error::Limit("cached GDN coefficients".into()))?;
    for (h, bytes) in [
        (packed, n * 8),
        (bias, heads * 4),
        (a_log, heads * 4),
        (normal, 256 * 4),
        (tables, 72 * 8),
        (log_decay, n * 4),
        (shifted, n * 8),
        (beta, n * 4),
        (decay, n * 4),
        (status, 4),
    ] {
        if view_bytes(h)? < bytes as u64 {
            return Err(Error::State("cached GDN coefficient view extent".into()));
        }
    }
    let grid = || CubeCount::Static(heads.div_ceil(32) as u32, rows as u32, 1);
    unsafe {
        super::kernels::cached_log_shift::launch_unchecked(
            client,
            grid(),
            dim(),
            arg(packed, 2 * n),
            arg(bias, heads),
            arg(a_log, heads),
            arg(normal, 256),
            arg(tables, 72),
            arg(log_decay, n),
            arg(shifted, n),
            arg(status, 1),
            heads,
        );
        super::kernels::cached_beta_decay::launch_unchecked(
            client,
            grid(),
            dim(),
            arg(packed, 2 * n),
            arg(log_decay, n),
            arg(shifted, n),
            arg(normal, 256),
            arg(tables, 72),
            arg(beta, n),
            arg(decay, n),
            arg(status, 1),
            heads,
        );
    }
    Ok(2)
}

// Flatten only independent RMS groups; each launch retains the existing bound.
fn rms_tiles(
    width: usize,
    groups: usize,
) -> Result<(usize, impl Iterator<Item = (usize, usize, usize)>)> {
    let bound = crate::source_rms::MAX_GROUPS;
    crate::source_rms::scratch_words(width, groups.min(bound))?;
    let bytes = width
        .checked_mul(groups)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| Error::Limit("text-execution RMS complete byte extent".into()))?;
    let tiles = (0..groups).step_by(bound).map(move |first| {
        let count = (groups - first).min(bound);
        (first * width * 4, count * width * 4, count)
    });
    Ok((bytes, tiles))
}

fn view_bytes(handle: &Handle) -> Result<u64> {
    handle
        .size()
        .checked_sub(handle.offset_start.unwrap_or(0))
        .and_then(|n| n.checked_sub(handle.offset_end.unwrap_or(0)))
        .ok_or_else(|| Error::State("text-execution parent view".into()))
}

pub(in crate::resident_program) fn subview(
    handle: &Handle,
    offset: usize,
    bytes: usize,
) -> Result<Handle> {
    let total = view_bytes(handle)?;
    let end = offset
        .checked_add(bytes)
        .filter(|n| bytes > 0 && *n as u64 <= total)
        .ok_or_else(|| Error::State("text-execution nested view extent".into()))?;
    Ok(handle
        .clone()
        .offset_start(offset as u64)
        .offset_end(total - end as u64))
}

#[cfg(test)]
mod tests {
    use super::rms_tiles;

    #[test]
    fn rms_tiles_cover_independent_head_rows_with_bounded_complete_groups() {
        for width in [32, 128, 256, 1024, 5120] {
            for rows in 1..=64 {
                for heads in [1, 2, 3, 4, 8, 16, 24, 32, 48, 64] {
                    let groups = rows * heads;
                    let (bytes, tiles) = rms_tiles(width, groups).unwrap();
                    let (mut offset, mut seen) = (0, 0);
                    for (start, length, count) in tiles {
                        assert_eq!(start, offset);
                        assert_eq!(length, count * width * 4);
                        assert!(crate::source_rms::scratch_words(width, count).is_ok());
                        offset += length;
                        seen += count;
                    }
                    assert_eq!(seen, groups);
                    assert_eq!(offset, bytes);
                    assert_eq!(bytes, groups * width * 4);
                }
            }
        }
    }

    #[test]
    fn rms_tiles_refuse_empty_invalid_and_overflowing_extents() {
        for (width, groups) in [
            (0, 1),
            (31, 1),
            (5121, 1),
            (128, 0),
            (128, usize::MAX),
            (5120, usize::MAX / 5120),
        ] {
            assert!(rms_tiles(width, groups).is_err());
        }
    }
}
