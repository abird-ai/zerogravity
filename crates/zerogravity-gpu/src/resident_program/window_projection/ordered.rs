//! Ordered FP32 transforms on caller-billed private rows. The caller never
//! exposes its mutable destination to a device write or partially completed copy.
use super::*;
use crate::{
    hip::ordered_f32::{MAX_TOP_K_WIDTH, Operation},
    resident_program::checked_sum,
    source_transcendentals::TABLES,
};
use cubecl::server::Handle;
use futures_lite::future::block_on;
use zerogravity_core::accelerator::WindowTransform;

fn rows(len: usize, width: usize, streams: usize) -> Result<()> {
    if width == 0
        || streams == 0
        || len == 0
        || len > (8 << 20)
        || !len.is_multiple_of(width)
        || !(len / width).is_multiple_of(streams)
    {
        return Err(Error::Limit("HIP stream geometry".into()));
    }
    Ok(())
}

impl HipWindowProjector {
    pub(super) fn project_f32_vector(
        &self,
        weights: &[u8],
        inputs: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let width = weights.len() / 4;
        rows(inputs.len(), width, 1)?;
        if !weights.len().is_multiple_of(4) || !zerogravity_core::numerics::all_finite_f32(inputs) {
            return Err(Error::Malformed("HIP vector dot operands".into()));
        }
        let n = inputs.len() / width;
        let result = self.ordered(
            [weights, f32::as_bytes(inputs)],
            n,
            cancelled,
            |[weights, inputs], output| Operation::VectorDot {
                width,
                weights,
                inputs,
                output,
            },
        )?;
        let mut out = vec![0.; n];
        result.copy_to(&mut out);
        Ok(out)
    }

    pub(super) fn transform_rows(
        &self,
        op: WindowTransform<'_>,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        use WindowTransform::*;
        let invalid = || Error::Malformed("HIP stream operands".into());
        let tables = f64::as_bytes(&TABLES);
        fn raw(values: &[f32]) -> Result<&[u8]> {
            if values.iter().any(|x| !x.is_finite()) {
                return Err(Error::Malformed("nonfinite HIP stream operand".into()));
            }
            Ok(f32::as_bytes(values))
        }
        active(cancelled)?;
        match op {
            Rotary {
                width,
                rotate,
                theta_scale,
                position,
                values,
            } => self.rotate(width, rotate, theta_scale, position, values, cancelled)?,
            SoftmaxTopK {
                width,
                k,
                vector,
                logits,
                choices,
            } => {
                rows(logits.len(), width, 1)?;
                if width > MAX_TOP_K_WIDTH
                    || !(1..=width).contains(&k)
                    || choices.len() != logits.len() / width * k
                {
                    return Err(invalid());
                }
                self.ordered(
                    [raw(logits)?, tables],
                    choices.len() * 2,
                    cancelled,
                    |[logits, tables], output| Operation::SoftmaxTopK {
                        width,
                        k,
                        vector,
                        logits,
                        tables,
                        output,
                    },
                )?
                .copy_to(choices.as_flattened_mut());
            }
            RankedSum {
                width,
                ranks,
                rows: ranked,
                weights,
                shared,
                gate,
                output,
            } => {
                rows(ranked.len(), width, ranks)?;
                if ranks > MAX_TOP_K_WIDTH
                    || ranked.len() / ranks != output.len()
                    || shared.len() != output.len()
                    || gate.len() != output.len() / width
                    || weights.len() != ranked.len() / width
                {
                    return Err(invalid());
                }
                self.ordered(
                    [
                        raw(ranked)?,
                        raw(weights)?,
                        raw(shared)?,
                        raw(gate)?,
                        tables,
                    ],
                    output.len(),
                    cancelled,
                    |[rows, weights, shared, gate, tables], output| Operation::RankedSum {
                        width,
                        ranks,
                        rows,
                        weights,
                        shared,
                        gate,
                        tables,
                        output,
                    },
                )?
                .copy_to(output);
            }
            Rms {
                width,
                eps,
                gamma,
                values,
            } => {
                rows(gamma.len(), width, 1)?;
                let streams = gamma.len() / width;
                rows(values.len(), width, streams)?;
                if !eps.is_finite() || eps <= 0. {
                    return Err(invalid());
                }
                self.ordered(
                    [raw(values)?, raw(gamma)?],
                    values.len(),
                    cancelled,
                    |[input, gamma], output| Operation::RmsStreams {
                        width,
                        streams,
                        eps,
                        input,
                        gamma,
                        output,
                    },
                )?
                .copy_to(values);
            }
            SigmoidMul { gate, value } => {
                if gate.len() != value.len() {
                    return Err(invalid());
                }
                self.ordered(
                    [raw(gate)?, raw(value)?, tables],
                    gate.len(),
                    cancelled,
                    |[gate, value, tables], output| Operation::Sigmoid {
                        gate,
                        value,
                        tables,
                        output,
                    },
                )?
                .copy_to(gate);
            }
            Silu {
                values,
                multiplier,
                vector,
            } => {
                let n = values.len();
                if multiplier.is_some_and(|x| x.len() != n) {
                    return Err(invalid());
                }
                if vector && values.iter().any(|x| x.abs() > 256.) {
                    return Err(Error::Unsupported(
                        "HIP vector SiLU outside the qualified interval".into(),
                    ));
                }
                let input = raw(values)?;
                let read = match (vector, multiplier) {
                    (true, None) => {
                        self.ordered([input], n, cancelled, |[input], output| Operation::Silu {
                            input,
                            multiplier: None,
                            output,
                        })
                    }
                    (true, Some(m)) => {
                        self.ordered([input, raw(m)?], n, cancelled, |[input, m], output| {
                            Operation::Silu {
                                input,
                                multiplier: Some(m),
                                output,
                            }
                        })
                    }
                    (false, None) => {
                        self.ordered([input, tables], n, cancelled, |[input, tables], output| {
                            Operation::ScalarSilu {
                                input,
                                multiplier: None,
                                tables,
                                output,
                            }
                        })
                    }
                    (false, Some(m)) => self.ordered(
                        [input, raw(m)?, tables],
                        n,
                        cancelled,
                        |[input, m, tables], output| Operation::ScalarSilu {
                            input,
                            multiplier: Some(m),
                            tables,
                            output,
                        },
                    ),
                }?;
                read.copy_to(values);
            }
            Mix {
                width,
                streams,
                scale,
                input,
                gate,
                output,
            } => {
                rows(input.len(), width, streams)?;
                if input.len() != gate.len()
                    || input.len() / streams != output.len()
                    || !scale.is_finite()
                {
                    return Err(invalid());
                }
                self.ordered(
                    [raw(input)?, raw(gate)?, tables],
                    output.len(),
                    cancelled,
                    |[input, gate, tables], output| Operation::Mix {
                        width,
                        streams,
                        scale,
                        input,
                        gate,
                        tables,
                        output,
                    },
                )?
                .copy_to(output);
            }
            Inject {
                width,
                streams,
                values,
                scatter,
                value,
            } => {
                rows(values.len(), width, streams)?;
                if scatter.len() != values.len() / width || value.len() != values.len() / streams {
                    return Err(invalid());
                }
                self.ordered(
                    [raw(values)?, raw(scatter)?, raw(value)?],
                    values.len(),
                    cancelled,
                    |[input, scatter, value], output| Operation::Inject {
                        width,
                        streams,
                        input,
                        scatter,
                        value,
                        output,
                    },
                )?
                .copy_to(values);
            }
            GatedDot {
                width,
                streams,
                scale,
                floor,
                values,
                query,
                value,
            } => {
                rows(values.len(), width, streams)?;
                if query.len() != values.len()
                    || value.len() != values.len() / streams
                    || !scale.is_finite()
                    || !floor.is_finite()
                    || floor <= 0.
                {
                    return Err(invalid());
                }
                self.ordered(
                    [raw(values)?, raw(query)?, raw(value)?, tables],
                    values.len(),
                    cancelled,
                    |[key, query, value, tables], output| Operation::GatedDot {
                        width,
                        streams,
                        scale,
                        floor,
                        key,
                        query,
                        value,
                        tables,
                        output,
                    },
                )?
                .copy_to(values);
            }
        }
        Ok(())
    }

    fn ordered<const N: usize>(
        &self,
        inputs: [&[u8]; N],
        n: usize,
        cancelled: &AtomicBool,
        lower: impl for<'a> FnOnce([&'a Handle; N], &'a Handle) -> Operation<'a>,
    ) -> Result<Readout> {
        if !(1..=8 << 20).contains(&n) {
            return Err(Error::Limit("HIP transform length".into()));
        }
        let bytes = checked_sum(inputs.iter().map(|x| x.len()).chain([n * 4, 4]))?;
        let limits = self.service.client().properties();
        if bytes as u64 > limits.memory.max_page_size
            || n > limits.hardware.max_cube_count.0 as usize
        {
            return Err(Error::Limit("HIP transform scratch or grid".into()));
        }
        let host = Arc::new(
            self.source
                .reserve_transfer_workspace(16384 + 4 * (bytes + 4))?,
        );
        let request = AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: bytes as u64,
        };
        let values = block_on(self.with_slot(&[request], bytes, Some(cancelled), async {
            let mut init = self.initialize(0, &host)?;
            let reads = inputs
                .into_iter()
                .map(|x| init.upload_bytes(x, BufferRole::Scratch))
                .collect::<Result<Vec<_>>>()?;
            let output = init.allocate_empty(4 * n, BufferRole::Scratch)?;
            let status = init.upload_zeroed(4, BufferRole::Scratch)?;
            self.settle(init, reads.iter().chain([&output, &status]))
                .await?;
            active(cancelled)?;
            let back = [output.readback(0, output.bytes())?, status.readback(0, 4)?];
            let handles: [Handle; N] = std::array::from_fn(|i| reads[i].handle());
            let accesses = reads
                .into_iter()
                .map(|x| (x, DeviceAccess::Read))
                .chain([
                    (output.clone(), DeviceAccess::Write),
                    (status.clone(), DeviceAccess::Write),
                ])
                .collect::<Vec<_>>();
            // SAFETY: immutable uploads and disjoint full output/status leases
            // on one armed flight. The operation verifies exact handle extents.
            let flight = unsafe {
                lower(handles.each_ref(), &output.handle()).enqueue_with(
                    self.service.client(),
                    n,
                    &status.handle(),
                    || self.arm(0, &accesses, &host),
                )?
            };
            physical::finish(flight, std::slice::from_ref(&output), &back, n, cancelled).await
        }))?;
        Ok(Readout {
            values,
            _host: host,
        })
    }
}
