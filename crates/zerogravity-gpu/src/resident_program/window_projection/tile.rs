//! One authenticated dot, either standalone or within a larger ordered flight.
use super::*;
use crate::{
    hip::{half_rows::HalfRows, packed_rows::PackedRows},
    host_descriptor::{StaticLayout, StaticSource},
    quantization::{
        activation::{ActivationLayout, PARAMETER_WORDS},
        activation_fused::{BlockBindings, PreparedBlocks},
    },
    resident_leases::{ResidentInitialization, ResidentLease},
    resident_program::checked_sum,
};
use cubecl::{
    client::Client,
    prelude::{CubeCount, CubeDim},
    server::Handle,
};
use zerogravity_core::encoding::StoredTensorEncoding::{Quantized, Scalar};

#[derive(Clone, Copy)]
pub(super) struct Plan {
    kind: StoredTensorEncoding,
    columns: usize,
    rows: usize,
    n: usize,
    layout: Option<ActivationLayout>,
    pub source_bytes: usize,
    pub weights: usize,
    pub transfer: usize,
    // Output, pack and certificates. The caller accounts for the input once.
    pub scratch: usize,
}

impl Plan {
    pub(super) fn new(
        client: &Client,
        kind: StoredTensorEncoding,
        columns: usize,
        rows: usize,
        n: usize,
        resident: bool,
    ) -> Result<Self> {
        let limits = client.properties();
        let source = kind
            .byte_len(columns as u64)?
            .checked_mul(rows as u64)
            .filter(|&bytes| bytes <= u32::MAX as u64)
            .ok_or_else(|| Error::Limit("HIP window source extent".into()))?
            as usize;
        if !(1..=16).contains(&n)
            || source == 0
            || columns > u32::MAX as usize / (16 * 4)
            || rows > (u32::MAX as usize / 4) / n
            || (kind == Scalar(ScalarDType::F32)
                && (rows * n).div_ceil(32) > limits.hardware.max_cube_count.0 as usize)
            || rows.div_ceil(16) > limits.hardware.max_cube_count.0 as usize
            || n > limits.hardware.max_cube_count.1 as usize
        {
            return Err(Error::Limit("HIP window tile extent or grid".into()));
        }
        let (layout, packed, factors) = match kind {
            Quantized(_) => {
                let l = ActivationLayout::new(kind, columns, rows)?;
                if l.blocks * n > limits.hardware.max_cube_count.0 as usize {
                    return Err(Error::Limit("HIP window activation grid".into()));
                }
                let factors = l.weight_count * 4 + if l.with_bias { l.weight_count * 4 } else { 4 };
                let packed = StaticLayout::new(kind, columns, rows)?.gpu_bytes;
                (Some(l), packed, factors)
            }
            Scalar(ScalarDType::F32 | ScalarDType::Bf16 | ScalarDType::F16) => (None, source, 0),
            _ => return Err(Error::Unsupported("HIP window projection encoding".into())),
        };
        let pack_words =
            layout.map_or(0, |l| l.blocks * (PARAMETER_WORDS + 1) + 2 * columns + rows);
        let scratch = 4 * n * (rows + pack_words);
        let transfer = source + factors;
        if transfer.max(scratch + 4 * n * columns) as u64 > limits.memory.max_page_size {
            return Err(Error::Limit("HIP window tile page bound".into()));
        }
        Ok(Self {
            kind,
            columns,
            rows,
            n,
            layout,
            source_bytes: if resident { 0 } else { source },
            weights: if resident { 0 } else { packed + factors },
            transfer: if resident { 0 } else { transfer },
            scratch,
        })
    }

    /// Decode static factors only after host admission, before any upload.
    pub(super) fn prepare<'a>(
        self,
        source: &VerifiedTensorSource,
        name: &str,
        data: Operand<'a>,
    ) -> Result<Upload<'a>> {
        let converted = match data {
            Operand::Window(bytes) if self.source_bytes == bytes.len() => match self.kind {
                Scalar(ScalarDType::Bf16 | ScalarDType::F16) => None,
                _ => Some(StaticSource::from_region(MatVecRegion {
                    source_identity: source.source_identity(),
                    tensor_name: name,
                    kind: self.kind,
                    columns: self.columns,
                    rows: self.rows,
                    packed_weights: bytes,
                    activation: &[],
                })?),
            },
            Operand::Resident(..) if self.weights == 0 => None,
            _ => return Err(Error::State("HIP projection placement changed".into())),
        };
        Ok(Upload {
            plan: self,
            data,
            converted,
        })
    }
}

pub(super) struct Upload<'a> {
    plan: Plan,
    data: Operand<'a>,
    converted: Option<(StaticSource, Vec<u8>)>,
}

struct Packed {
    layout: ActivationLayout,
    scales: Handle,
    bias: Handle,
    parameters: Handle,
    scaled: Handle,
    codes: Handle,
    blocks: ResidentLease,
    rows: ResidentLease,
}

pub(super) struct Bound {
    plan: Plan,
    weight: Handle,
    input: Handle,
    pub output: ResidentLease,
    packed: Option<Packed>,
}

impl Upload<'_> {
    /// The caller binds the input once, including when a prior Write produces it.
    pub(super) fn bind(
        &self,
        init: &mut ResidentInitialization<'_>,
        accesses: &mut Vec<(ResidentLease, DeviceAccess)>,
        input: &ResidentLease,
    ) -> Result<Bound> {
        use BufferRole::{ImmutableWeights, Scratch};
        use DeviceAccess::{Read, Write};
        let plan = self.plan;
        let (weight, factors) = match self.data {
            Operand::Resident(pages, first) => pages.bind(first..first + plan.rows, accesses)?,
            Operand::Window(raw) => {
                let mut upload = |bytes: &[u8]| -> Result<_> {
                    let lease = init.upload_bytes(bytes, ImmutableWeights)?;
                    let handle = lease.handle();
                    accesses.push((lease, Read));
                    Ok(handle)
                };
                let weight = upload(self.converted.as_ref().map_or(raw, |(_, v)| v.as_slice()))?;
                let factors = if let Some(layout) = plan.layout {
                    let desc = &self.converted.as_ref().expect("packed source").0;
                    let bias = if layout.with_bias {
                        desc.biases()
                    } else {
                        &[0.]
                    };
                    Some([
                        upload(f32::as_bytes(desc.weight_scales()))?,
                        upload(f32::as_bytes(bias))?,
                    ])
                } else {
                    None
                };
                (weight, factors)
            }
        };
        let output = init.allocate_empty(4 * plan.rows * plan.n, Scratch)?;
        let packed = if let Some(layout) = plan.layout {
            let [scales, bias] =
                factors.ok_or_else(|| Error::State("missing resident factors".into()))?;
            let mut bind = |lease: ResidentLease, access| {
                let handle = lease.handle();
                accesses.push((lease, access));
                handle
            };
            let mut scratch = |words| init.allocate_empty(words * plan.n * 4, Scratch);
            let packed = Packed {
                layout,
                scales,
                bias,
                parameters: bind(scratch(layout.blocks * PARAMETER_WORDS)?, Write),
                scaled: bind(scratch(plan.columns)?, Write),
                codes: bind(scratch(plan.columns)?, Write),
                blocks: scratch(layout.blocks)?,
                rows: scratch(plan.rows)?,
            };
            accesses.extend([(packed.blocks.clone(), Write), (packed.rows.clone(), Write)]);
            Some(packed)
        } else {
            None
        };
        accesses.push((output.clone(), Write));
        Ok(Bound {
            plan,
            weight,
            input: input.handle(),
            output,
            packed,
        })
    }
}

pub(super) enum Validation<'a> {
    Standalone,
    Intermediate(&'a Handle),
    Final(&'a Handle),
}

impl Bound {
    /// Complete all fallible operand preparation before arming the submission.
    pub(super) fn prepare<'a>(
        &'a self,
        client: &'a Client,
        validation: Validation<'a>,
    ) -> Result<impl FnOnce() -> Result<()> + 'a> {
        let Plan {
            kind,
            columns,
            rows,
            n,
            ..
        } = self.plan;
        if self.input.size_in_used() != (4 * columns * n) as u64 {
            return Err(Error::State("HIP window activation extent".into()));
        }
        // Standalone reads every plane. A flight reads only the final FP32
        // values and the shared word, so packed refusals must always reach it.
        let status = match validation {
            Validation::Standalone => None,
            Validation::Final(word) => self.packed.is_some().then_some(word),
            Validation::Intermediate(word) => Some(word),
        };
        let output = self.output.handle();
        let packed = if let Some(p) = &self.packed {
            let certificate = status.filter(|_| client.properties().hardware.max_bindings >= 9);
            let pack = PreparedBlocks::prepare(
                client,
                &p.layout,
                n,
                &BlockBindings {
                    input: &self.input,
                    parameters: &p.parameters,
                    scaled: &p.scaled,
                    codes: &p.codes,
                    block_status: &p.blocks.handle(),
                },
            )?
            .for_packed_dot(certificate)?;
            let dot = PackedRows::prepare(
                client,
                &p.layout,
                n,
                [
                    &self.weight,
                    &p.scales,
                    &p.bias,
                    &p.parameters,
                    &p.codes,
                    &output,
                    &p.rows.handle(),
                ],
                certificate,
            )?;
            Some((pack, dot))
        } else {
            None
        };
        let half = if matches!(kind, Scalar(ScalarDType::Bf16 | ScalarDType::F16)) {
            Some(HalfRows::prepare(
                client,
                kind,
                columns,
                rows,
                n,
                [&self.weight, &self.input, &output],
            )?)
        } else {
            None
        };
        Ok(move || {
            if let Some((pack, dot)) = packed {
                pack.launch(client)?;
                dot.launch(client)?;
                if dot.certifies_output() {
                    return Ok(());
                }
            } else if let Some(dot) = half {
                dot.launch(client)?;
            } else {
                // SAFETY: StaticSource checked complete F32 rows with a 32-wide
                // stride. Exact n*columns input and n*rows output, disjoint leases.
                unsafe {
                    crate::batch_projection::f32_source_batched_projection::launch_unchecked(
                        client,
                        grid(rows * n),
                        threads(),
                        arg(&self.weight, rows * columns),
                        arg(&self.input, columns * n),
                        arg(&output, rows * n),
                        columns,
                        rows,
                        n,
                        true,
                    );
                }
            }
            if let Some(word) = status {
                self.certify(client, word);
            }
            Ok(())
        })
    }

    /// Preserve both packed certificates and the finite result check when
    /// the projection no longer crosses the host boundary.
    fn certify(&self, client: &Client, status: &Handle) {
        let words = self.plan.rows * self.plan.n;
        // SAFETY: exact token-major buffers and initialized sticky word.
        // The selector bounds the full certificate extent and grid.
        unsafe {
            if let Some(p) = &self.packed {
                let blocks = p.layout.blocks * self.plan.n;
                // Exact coverage even for a sub-wave plane: the unchecked
                // merge need not short-circuit its status load on excess lanes.
                let lanes = 1u32 << blocks.trailing_zeros().min(5);
                crate::resident_bindings::merge_status::launch_unchecked(
                    client,
                    CubeCount::Static(blocks as u32 / lanes, 1, 1),
                    CubeDim::new_1d(lanes),
                    arg(&p.blocks.handle(), blocks),
                    arg(status, 1),
                    blocks,
                );
                crate::resident_bindings::merge_packed_rows::launch_unchecked(
                    client,
                    grid(words),
                    threads(),
                    arg(&p.rows.handle(), words),
                    arg(&self.output.handle(), words),
                    arg(status, 1),
                    words,
                );
            } else {
                crate::program_kernels::certify_finite_strided::launch_unchecked(
                    client,
                    grid(words),
                    threads(),
                    arg(&self.output.handle(), words),
                    arg(status, 1),
                    0,
                    words as u32,
                    1,
                    words,
                );
            }
        }
    }
}

impl HipWindowProjector {
    pub(super) async fn tile(
        &self,
        plan: Plan,
        name: &str,
        data: Operand<'_>,
        x: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Readout> {
        let client = self.service.client();
        let n = plan.n;
        let len = plan.rows * n;
        let scratch = size_of_val(x) + plan.scratch;
        let flags = plan.layout.map_or(0, |l| n * (l.blocks + l.rows));
        let transfer = checked_sum([plan.transfer, size_of_val(x), 4 * (len + flags)])?;
        let host = self.staging(transfer)?;
        let upload = plan.prepare(&self.source, name, data)?;
        let values = self
            .with_weight_slot(plan.weights, scratch, cancelled, async {
                let mut init = self.initialize(0, &host)?;
                let input = init.upload_bytes(f32::as_bytes(x), BufferRole::Scratch)?;
                let mut accesses = vec![(input.clone(), DeviceAccess::Read)];
                let dot = upload.bind(&mut init, &mut accesses, &input)?;
                self.settle(init, accesses.iter().map(|(l, _)| l)).await?;
                active(cancelled)?;
                let output = &dot.output;
                let mut back = vec![output.readback(0, output.bytes())?];
                if let Some(p) = &dot.packed {
                    for flags in [&p.blocks, &p.rows] {
                        back.push(flags.readback(0, flags.bytes())?);
                    }
                }
                let launch = dot.prepare(client, Validation::Standalone)?;
                let flight = self.arm(0, &accesses, &host)?;
                launch()?;
                #[cfg(all(test, feature = "hardware-abort-probe"))]
                if self.interrupt_after_launch.swap(false, Ordering::AcqRel) {
                    return Err(Error::State("interrupted window dispatch".into()));
                }
                physical::finish(flight, std::slice::from_ref(output), &back, len, cancelled).await
            })
            .await?;
        Ok(Readout {
            values,
            _host: host,
        })
    }
}
