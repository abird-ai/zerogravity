//! Physical dynamic-Q8 preparation buffers and ordered source kernel launches.
//!
//! The enclosing region owns admission, fair scheduling, source identity,
//! submission, completion/readback and quarantine. This helper never computes
//! live quantization on the host or publishes a result. Every handle returned
//! by `handles` must be retained by the existing InFlightRegion BEFORE calling
//! `launch_prepare`; both status arrays must join its actual readback cohort.
use crate::quantization::activation::{ActivationLayout, PARAMETER_WORDS};
use crate::quantization::activation_fused::{BlockBindings, PreparedBlocks};
use cubecl::{client::Client, prelude::*, server::Handle};
use zerogravity_core::Error;
use zerogravity_core::Result;

/// Ten original handles: input/static metadata and seven quant work buffers.
/// Source bytes and final GEMV output are separately owned by the caller.
pub(crate) struct DeviceActivation {
    layout: ActivationLayout,
    batch: usize,
    prepared_blocks: Option<PreparedBlocks>,
    pub input: Handle,
    pub weight_scales: Handle,
    pub biases: Handle,
    pub parameters: Handle,
    pub scaled: Handle,
    pub codes: Handle,
    pub scales: Handle,
    pub offsets: Handle,
    pub block_status: Handle,
    pub row_status: Handle,
}

impl DeviceActivation {
    /// Includes input, source scales, actual/dummy biases and all seven
    /// workspace buffers. Excludes compressed source and final GEMV output.
    pub fn admission_bytes(layout: &ActivationLayout) -> Result<usize> {
        layout.validate()?;
        layout
            .workspace_bytes
            .checked_add(Self::upload_bytes(layout)?)
            .ok_or_else(|| Error::Limit("device activation admission byte overflow".into()))
    }

    /// Actual H2D input/static metadata bytes; includes the no-bias dummy.
    /// This differs from admitted bytes because device work buffers start
    /// empty and are filled by the source kernels, never uploaded as answers.
    pub fn upload_bytes(layout: &ActivationLayout) -> Result<usize> {
        layout.validate()?;
        let bias_words = if layout.with_bias {
            layout.composite_count
        } else {
            1
        };
        layout
            .columns
            .checked_add(layout.weight_count)
            .and_then(|n| n.checked_add(bias_words))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::Limit("device activation upload byte overflow".into()))
    }

    /// Both GPU-written status buffers must be physically read back along
    /// with the real matrix output before any Completed/Ready publication.
    pub fn status_bytes(layout: &ActivationLayout) -> Result<usize> {
        layout.validate()?;
        layout
            .blocks
            .checked_add(layout.row_status_count())
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::Limit("device activation status byte overflow".into()))
    }

    /// Fallible validation can run BEFORE the enclosing physical submission.
    /// Static metadata originates in the existing miss-only source decoder;
    /// it is not rescanned per token. GPU composite status also checks it.
    pub fn validate_inputs(
        layout: &ActivationLayout,
        input: &[f32],
        weight_scales: &[f32],
        biases: &[f32],
    ) -> Result<()> {
        layout.validate()?;
        if input.len() != layout.columns
            || input.iter().any(|x| !x.is_finite())
            || weight_scales.len() != layout.weight_count
            || biases.len()
                != if layout.with_bias {
                    layout.composite_count
                } else {
                    0
                }
        {
            return Err(Error::Malformed(
                "device activation input/static metadata geometry or finite mismatch".into(),
            ));
        }
        Ok(())
    }

    /// Allocate exactly the admitted footprint and upload only original
    /// input/static metadata. Retain `handles()` before launching anything.
    /// Host finite/shape checks repeat the preflight but never quantize input.
    pub fn new(
        client: &Client,
        layout: &ActivationLayout,
        input: &[f32],
        weight_scales: &[f32],
        biases: &[f32],
    ) -> Result<Self> {
        Self::validate_inputs(layout, input, weight_scales, biases)?;
        if layout.composite_count == 0 {
            return Err(Error::Unsupported(
                "direct Q8_0 dot requires resident bindings".into(),
            ));
        }
        crate::quantization::activation_fused::ensure_selected_capability(client)?;
        // Resolve every checked byte calculation before the first allocation.
        Self::admission_bytes(layout)?;
        let parameters_bytes = layout.blocks * PARAMETER_WORDS * 4;
        let columns_bytes = layout.columns * 4;
        let composite_bytes = layout.composite_count * 4;
        let offsets_bytes = if layout.with_bias { composite_bytes } else { 4 };
        let mut bound = Self {
            layout: *layout,
            batch: 1,
            prepared_blocks: None,
            input: client.create_from_slice(f32::as_bytes(input)),
            weight_scales: client.create_from_slice(f32::as_bytes(weight_scales)),
            biases: if layout.with_bias {
                client.create_from_slice(f32::as_bytes(biases))
            } else {
                client.create_from_slice(f32::as_bytes(&[0.0]))
            },
            parameters: client.empty(parameters_bytes),
            scaled: client.empty(columns_bytes),
            codes: client.empty(columns_bytes),
            scales: client.empty(composite_bytes),
            offsets: client.empty(offsets_bytes),
            block_status: client.empty(layout.blocks * 4),
            row_status: client.empty(layout.rows * 4),
        };
        bound.prepared_blocks = bound.bind_blocks(client)?;
        Ok(bound)
    }

    /// Bind already-resident input/static metadata and seven admitted scratch
    /// buffers. This performs no upload, allocation or live numerical work.
    pub(crate) fn from_bound(
        client: &Client,
        layout: &ActivationLayout,
        input: Handle,
        weight_scales: Handle,
        biases: Handle,
        workspace: [Handle; 7],
        batch: usize,
    ) -> Result<Self> {
        layout.validate()?;
        if batch == 0 || (batch > 1 && layout.composite_count == 0) {
            return Err(Error::Unsupported(
                "resident activation batch layout".into(),
            ));
        }
        // Source operands are shared; only request-local arrays widen.
        let bytes = |words: usize| {
            words
                .checked_mul(batch)
                .filter(|&n| u32::try_from(n).is_ok())
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| Error::Limit("resident activation shader extent".into()))
        };
        let [
            parameters,
            scaled,
            codes,
            scales,
            offsets,
            block_status,
            row_status,
        ] = workspace;
        let expected = [
            (&input, bytes(layout.columns)?),
            (&weight_scales, layout.weight_count * 4),
            (
                &biases,
                if layout.with_bias {
                    layout.composite_count * 4
                } else {
                    4
                },
            ),
            (&parameters, bytes(layout.blocks * PARAMETER_WORDS)?),
            (&scaled, bytes(layout.columns)?),
            (&codes, bytes(layout.columns)?),
            (&scales, bytes(layout.composite_count)?),
            (
                &offsets,
                if layout.with_bias {
                    bytes(layout.composite_count)?
                } else {
                    4
                },
            ),
            (&block_status, bytes(layout.blocks)?),
            (&row_status, bytes(layout.row_status_count())?),
        ];
        if expected.iter().any(|(handle, bytes)| {
            handle.service != client.service_id() || handle.size_in_used() < *bytes as u64
        }) {
            return Err(Error::State(
                "resident activation binding service/size mismatch".into(),
            ));
        }
        let mut bound = Self {
            layout: *layout,
            batch,
            prepared_blocks: None,
            input,
            weight_scales,
            biases,
            parameters,
            scaled,
            codes,
            scales,
            offsets,
            block_status,
            row_status,
        };
        bound.prepared_blocks = bound.bind_blocks(client)?;
        if batch > 1 && bound.prepared_blocks.is_none() {
            return Err(Error::Unsupported(
                "batched activation requires a fused producer".into(),
            ));
        }
        Ok(bound)
    }

    fn bind_blocks(&self, client: &Client) -> Result<Option<PreparedBlocks>> {
        PreparedBlocks::for_selected(
            client,
            &self.layout,
            self.batch,
            &BlockBindings {
                input: &self.input,
                parameters: &self.parameters,
                scaled: &self.scaled,
                codes: &self.codes,
                block_status: &self.block_status,
            },
        )
    }

    /// Retain all originals through existing physical completion/quarantine.
    /// The caller additionally retains its compressed source and GEMV output.
    pub fn handles(&self) -> [Handle; 10] {
        self.handle_refs().map(Clone::clone)
    }

    /// Prepare activation blocks, then composites only for dots that use them.
    pub fn launch_prepare(&self, client: &Client, layout: &ActivationLayout) -> Result<usize> {
        self.launch(client, layout, 1, false)
    }

    /// Only the resident schedule can supply an immediately preceding pack.
    /// Even a sibling must form its own composites and row status.
    pub(crate) fn launch(
        &self,
        client: &Client,
        layout: &ActivationLayout,
        batch: usize,
        reuse: bool,
    ) -> Result<usize> {
        let service = client.service_id();
        if *layout != self.layout
            || batch != self.batch
            || self.handle_refs().iter().any(|h| h.service != service)
        {
            return Err(Error::State(
                "device activation launch layout or service changed".into(),
            ));
        }
        let dispatches = if reuse {
            0
        } else if let Some(prepared) = &self.prepared_blocks {
            prepared.launch(client)?
        } else {
            self.launch_staged(client)?
        };
        if layout.composite_count == 0 {
            return Ok(dispatches);
        }
        let parameter_count = layout.blocks * PARAMETER_WORDS;
        let bias_count = if layout.with_bias {
            layout.composite_count
        } else {
            1
        };
        // SAFETY: validated request-local extents, shared immutable source
        // scales and one dummy element when offsets are unused.
        unsafe {
            crate::quantization::activation::composites::launch_unchecked(
                client,
                CubeCount::Static(((layout.rows * batch) as u32).div_ceil(32), 1, 1),
                CubeDim::new_1d(32),
                BufferArg::from_raw_parts(self.weight_scales.clone(), layout.composite_count),
                BufferArg::from_raw_parts(self.biases.clone(), bias_count),
                BufferArg::from_raw_parts(self.parameters.clone(), parameter_count * batch),
                BufferArg::from_raw_parts(self.scales.clone(), layout.composite_count * batch),
                BufferArg::from_raw_parts(
                    self.offsets.clone(),
                    if layout.with_bias {
                        bias_count * batch
                    } else {
                        1
                    },
                ),
                BufferArg::from_raw_parts(self.row_status.clone(), layout.rows * batch),
                layout.blocks,
                layout.rows,
                batch,
                layout.with_bias,
                layout.signed_scale,
            );
        }
        Ok(dispatches + 1)
    }

    /// Word-per-code block stages. A fused binding can also run these
    /// stages for differential qualification, never as an error fallback.
    pub(crate) fn launch_staged(&self, client: &Client) -> Result<usize> {
        if self.input.service != client.service_id() {
            return Err(Error::State("staged activation service changed".into()));
        }
        let layout = &self.layout;
        let blocks = layout.blocks * self.batch;
        let columns = layout.columns * self.batch;
        let grid = |n: usize| CubeCount::Static((n as u32).div_ceil(32), 1, 1);
        let threads = CubeDim::new_1d(32);
        let parameter_count = blocks * PARAMETER_WORDS;
        let mut dispatches = 0;
        // SAFETY: cold validation covers every complete block. No stage
        // crosses a block boundary; the owner retains all ordered stores.
        unsafe {
            crate::quantization::activation::block_parameters::launch_unchecked(
                client,
                grid(blocks),
                threads,
                BufferArg::from_raw_parts(self.input.clone(), columns),
                BufferArg::from_raw_parts(self.parameters.clone(), parameter_count),
                BufferArg::from_raw_parts(self.block_status.clone(), blocks),
                blocks,
                layout.block_width,
                layout.signed_scale,
            );
            dispatches += 1;
            crate::quantization::activation::block_scales::launch_unchecked(
                client,
                grid(blocks),
                threads,
                BufferArg::from_raw_parts(self.parameters.clone(), parameter_count),
                BufferArg::from_raw_parts(self.block_status.clone(), blocks),
                blocks,
                layout.signed_scale,
            );
            dispatches += 1;
            crate::quantization::activation::scaled_inputs::launch_unchecked(
                client,
                grid(columns),
                threads,
                BufferArg::from_raw_parts(self.input.clone(), columns),
                BufferArg::from_raw_parts(self.parameters.clone(), parameter_count),
                BufferArg::from_raw_parts(self.scaled.clone(), columns),
                columns,
                layout.block_width,
            );
            dispatches += 1;
            crate::quantization::activation::codes::launch_unchecked(
                client,
                grid(columns),
                threads,
                BufferArg::from_raw_parts(self.scaled.clone(), columns),
                BufferArg::from_raw_parts(self.codes.clone(), columns),
                columns,
            );
            dispatches += 1;
            if !layout.signed_scale {
                crate::quantization::activation::sum_products::launch_unchecked(
                    client,
                    grid(blocks),
                    threads,
                    BufferArg::from_raw_parts(self.codes.clone(), columns),
                    BufferArg::from_raw_parts(self.parameters.clone(), parameter_count),
                    blocks,
                );
                dispatches += 1;
                crate::quantization::activation::sum_halves::launch_unchecked(
                    client,
                    grid(blocks),
                    threads,
                    BufferArg::from_raw_parts(self.parameters.clone(), parameter_count),
                    BufferArg::from_raw_parts(self.block_status.clone(), blocks),
                    blocks,
                    layout.with_bias,
                );
                dispatches += 1;
            }
        }
        Ok(dispatches)
    }

    /// # Safety
    /// Weights and output must match this prepared activation's checked
    /// source layout and remain bound to its device through completion.
    pub(crate) unsafe fn launch_gemv(
        &self,
        client: &Client,
        weights: BufferArg,
        output: BufferArg,
        mode: crate::source_accumulation::SourceAccumulation,
    ) -> Result<()> {
        let l = &self.layout;
        let composites = l.composite_count * self.batch;
        // SAFETY: launch preparation validated these views. The caller
        // supplies the matching admitted weight and output extents.
        unsafe {
            crate::quantization::Gemv {
                weights,
                scales: BufferArg::from_raw_parts(self.scales.clone(), composites),
                offsets: l
                    .with_bias
                    .then(|| BufferArg::from_raw_parts(self.offsets.clone(), composites)),
                codes: BufferArg::from_raw_parts(self.codes.clone(), l.columns * self.batch),
                output,
                blocks: l.blocks,
                rows: l.rows,
            }
            .launch(client, l.kind, self.batch, mode)
        }
    }

    fn handle_refs(&self) -> [&Handle; 10] {
        [
            &self.input,
            &self.weight_scales,
            &self.biases,
            &self.parameters,
            &self.scaled,
            &self.codes,
            &self.scales,
            &self.offsets,
            &self.block_status,
            &self.row_status,
        ]
    }
}
