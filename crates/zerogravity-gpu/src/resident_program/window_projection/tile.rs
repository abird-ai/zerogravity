//! One authenticated dot, either standalone or within a larger ordered flight.
use super::*;
use crate::{
    hip::{half_rows::HalfRows, packed_rows::PackedRows},
    host_descriptor::{StaticLayout, StaticSource},
    quantization::{
        activation::{ActivationLayout, PARAMETER_WORDS},
        activation_fused::{BlockBindings, MAX_PACKED_ROWS, PreparedBlocks},
    },
    resident_leases::ResidentLease,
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
        if !(1..=MAX_PACKED_ROWS).contains(&n)
            || source == 0
            || columns > u32::MAX as usize / (n * 4)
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

    fn shares_pack(self, first: Self) -> bool {
        self.n == first.n
            && matches!((self.layout, first.layout),
            (Some(a), Some(b)) if a.activation == b.activation)
    }

    /// Siblings write independent outputs and row certificates but the
    /// first projection owns the common block pack and its certificate.
    pub(super) fn scratch_after(self, first: Self) -> usize {
        if self.shares_pack(first) {
            8 * self.n * self.rows
        } else {
            self.scratch
        }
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
            starts: Vec::new(),
        })
    }
}

pub(super) struct Upload<'a> {
    plan: Plan,
    data: Operand<'a>,
    converted: Option<(StaticSource, Vec<u8>)>,
    starts: Vec<usize>,
}

#[derive(Clone)]
struct PackedInput {
    parameters: Handle,
    scaled: Handle,
    codes: Handle,
    blocks: ResidentLease,
}

struct Packed {
    layout: ActivationLayout,
    scales: Handle,
    bias: Handle,
    input: PackedInput,
    reused: bool,
    rows: ResidentLease,
}

pub(super) struct Bound {
    half: HalfLayout,
    plan: Plan,
    weight: Handle,
    input: Handle,
    starts: Vec<usize>,
    pub output: ResidentLease,
    target: Handle,
    packed: Option<Packed>,
}

impl Upload<'_> {
    /// Coalesce complete matrix views on a single original page. Scratch and
    /// outputs remain linear in the sum of input counts, not the page span.
    pub(super) fn select_rows(mut self, client: &Client, mut starts: Vec<usize>) -> Result<Self> {
        let Operand::Resident(pages, _) = self.data else {
            return Err(Error::State(
                "indexed projection requires resident weights".into(),
            ));
        };
        let first = *starts
            .iter()
            .min()
            .ok_or_else(|| Error::State("empty weight selection".into()))?;
        let p = self.plan;
        let page = pages.packed(first)?.0;
        for start in &mut starts {
            if !page.contains(start)
                || page.end - *start < p.rows
                || !(*start - first).is_multiple_of(p.rows)
            {
                return Err(Error::State(
                    "indexed projection outside matrix page".into(),
                ));
            }
            *start -= first;
        }
        self.data = Operand::Resident(pages, first);
        self.plan = Plan::new(client, p.kind, p.columns, p.rows, starts.len(), true)?;
        if starts.iter().any(|&s| s != 0) {
            if p.kind == Scalar(ScalarDType::F32) {
                return Err(Error::Unsupported("indexed F32 window projection".into()));
            }
            self.starts = starts;
        }
        Ok(self)
    }

    /// The caller binds the input once, including when a prior Write produces it.
    pub(super) fn bind(
        &self,
        turn: &mut physical::Turn<'_>,
        accesses: &mut Vec<(ResidentLease, DeviceAccess)>,
        input: &ResidentLease,
    ) -> Result<Bound> {
        let output = turn.allocate_empty(self.output_bytes(), BufferRole::Scratch)?;
        accesses.push((output.clone(), DeviceAccess::Write));
        self.bind_into(turn, accesses, input, &output, 0)
    }

    /// Same input, ordered after `first` in the same flight and sticky word.
    pub(super) fn bind_sibling(
        &self,
        turn: &mut physical::Turn<'_>,
        accesses: &mut Vec<(ResidentLease, DeviceAccess)>,
        first: &Bound,
    ) -> Result<Bound> {
        let output = turn.allocate_empty(self.output_bytes(), BufferRole::Scratch)?;
        accesses.push((output.clone(), DeviceAccess::Write));
        let shared = self
            .plan
            .shares_pack(first.plan)
            .then(|| &first.packed.as_ref().expect("packed sibling").input);
        self.bind_target(turn, accesses, first.input.clone(), &output, 0, shared)
    }

    pub(super) fn output_bytes(&self) -> usize {
        4 * self.plan.rows * self.plan.n
    }

    /// An exact subrange of a caller-owned write. The enclosing flight
    /// submits the parent once and assigns non-overlapping producer ranges.
    pub(super) fn bind_into(
        &self,
        turn: &mut physical::Turn<'_>,
        accesses: &mut Vec<(ResidentLease, DeviceAccess)>,
        input: &ResidentLease,
        output: &ResidentLease,
        offset: usize,
    ) -> Result<Bound> {
        self.bind_target(turn, accesses, input.handle(), output, offset, None)
    }

    fn bind_target(
        &self,
        turn: &mut physical::Turn<'_>,
        accesses: &mut Vec<(ResidentLease, DeviceAccess)>,
        input: Handle,
        output: &ResidentLease,
        offset: usize,
        shared: Option<&PackedInput>,
    ) -> Result<Bound> {
        use BufferRole::{ImmutableWeights, Scratch};
        use DeviceAccess::Write;
        let plan = self.plan;
        let target = output.view(offset, self.output_bytes())?;
        let (weight, factors) = match self.data {
            Operand::Resident(pages, first) => {
                let last = first + self.starts.iter().max().copied().unwrap_or(0);
                pages.bind(first..last + plan.rows, accesses)?
            }
            Operand::Window(raw) => {
                let mut upload = |bytes: &[u8]| -> Result<_> {
                    let lease = turn.upload_bytes(bytes, ImmutableWeights)?;
                    let handle = lease.handle();
                    accesses.push((lease, Write));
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
        let packed = if let Some(layout) = plan.layout {
            let [scales, bias] =
                factors.ok_or_else(|| Error::State("missing resident factors".into()))?;
            let mut bind = |lease: ResidentLease, access| {
                let handle = lease.handle();
                accesses.push((lease, access));
                handle
            };
            let scratch = |words| turn.allocate_empty(words * plan.n * 4, Scratch);
            let input = if let Some(shared) = shared {
                shared.clone()
            } else {
                let input = PackedInput {
                    parameters: bind(scratch(layout.blocks * PARAMETER_WORDS)?, Write),
                    scaled: bind(scratch(plan.columns)?, Write),
                    codes: bind(scratch(plan.columns)?, Write),
                    blocks: scratch(layout.blocks)?,
                };
                accesses.push((input.blocks.clone(), Write));
                input
            };
            let rows = scratch(plan.rows)?;
            accesses.push((rows.clone(), Write));
            Some(Packed {
                layout,
                scales,
                bias,
                input,
                reused: shared.is_some(),
                rows,
            })
        } else {
            None
        };
        Ok(Bound {
            half: match self.data {
                Operand::Resident(pages, _) => pages.half,
                Operand::Window(_) => HalfLayout::Rows,
            },
            plan,
            weight,
            input,
            starts: self.starts.clone(),
            output: output.clone(),
            target,
            packed,
        })
    }
}

fn packed_certificate_available(client: &Client) -> bool {
    client.properties().hardware.max_bindings >= 9
}

pub(super) enum Validation<'a> {
    /// Host checks the output and both packed planes, if present.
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
        // Final FP32 values still cross the host boundary. Packed failures
        // must reach the word whenever the planes stay on device.
        let status = match validation {
            Validation::Standalone => None,
            Validation::Final(word) => self.packed.is_some().then_some(word),
            Validation::Intermediate(word) => Some(word),
        };
        let output = self.target.clone();
        let packed = if let Some(p) = &self.packed {
            let certificate = status.filter(|_| packed_certificate_available(client));
            let pack = if p.reused {
                None
            } else {
                Some(
                    PreparedBlocks::prepare(
                        client,
                        &p.layout,
                        n,
                        &BlockBindings {
                            input: &self.input,
                            parameters: &p.input.parameters,
                            scaled: &p.input.scaled,
                            codes: &p.input.codes,
                            block_status: &p.input.blocks.handle(),
                        },
                    )?
                    .for_packed_dot(certificate)?,
                )
            };
            let dot = PackedRows::prepare_mapped(
                client,
                &p.layout,
                n,
                [
                    &self.weight,
                    &p.scales,
                    &p.bias,
                    &p.input.parameters,
                    &p.input.codes,
                    &output,
                    &p.rows.handle(),
                ],
                certificate,
                &self.starts,
            )?;
            Some((pack, dot))
        } else {
            None
        };
        let half = if matches!(kind, Scalar(ScalarDType::Bf16 | ScalarDType::F16)) {
            Some(HalfRows::prepare(
                client,
                (kind, self.half),
                columns,
                rows,
                n,
                [&self.weight, &self.input, &output],
                &self.starts,
            )?)
        } else {
            None
        };
        Ok(move || {
            if let Some((pack, dot)) = packed {
                if let Some(pack) = pack {
                    pack.launch(client)?;
                }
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
                if !p.reused {
                    let blocks = p.layout.blocks * self.plan.n;
                    // Exact coverage even for a sub-wave plane: the unchecked
                    // merge need not short-circuit its status load on excess lanes.
                    let lanes = 1u32 << blocks.trailing_zeros().min(5);
                    crate::resident_bindings::merge_status::launch_unchecked(
                        client,
                        CubeCount::Static(blocks as u32 / lanes, 1, 1),
                        CubeDim::new_1d(lanes),
                        arg(&p.input.blocks.handle(), blocks),
                        arg(status, 1),
                        blocks,
                    );
                }
                crate::resident_bindings::merge_packed_rows::launch_unchecked(
                    client,
                    grid(words),
                    threads(),
                    arg(&p.rows.handle(), words),
                    arg(&self.target, words),
                    arg(status, 1),
                    words,
                );
            } else {
                super::super::ResidentProgram::certify_plane(client, &self.target, words, status);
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
        let scratch = checked_sum([size_of_val(x), plan.scratch])?;
        let flag_words = plan.layout.map_or(0, |l| n * (l.blocks + l.rows));
        // One zero upload and one readback. Keep the original plane reads
        // if the extra scratch word would change tile eligibility.
        let compact = flag_words > 2
            && packed_certificate_available(client)
            && (scratch + 4) as u64 <= client.properties().memory.max_page_size
            && checked_sum([plan.weights, scratch, 4])? <= self.service.remaining_capacity()?;
        let (scratch, status_bytes) = if compact {
            (scratch + 4, 8)
        } else {
            (scratch, 4 * flag_words)
        };
        let transfer = checked_sum([plan.transfer, size_of_val(x), 4 * len, status_bytes])?;
        let host = self.staging(transfer)?;
        let upload = plan.prepare(&self.source, name, data)?;
        let values = self
            .with_weight_slot(plan.weights, scratch, cancelled, async {
                let mut turn = self.turn(0, &host);
                let input = turn.upload_bytes(f32::as_bytes(x), BufferRole::Scratch)?;
                let mut accesses = vec![(input.clone(), DeviceAccess::Write)];
                let dot = upload.bind(&mut turn, &mut accesses, &input)?;
                let status = if compact {
                    let word = turn.upload_zeroed(4, BufferRole::Scratch)?;
                    accesses.push((word.clone(), DeviceAccess::Write));
                    Some(word)
                } else {
                    None
                };
                active(cancelled)?;
                let output = &dot.output;
                let values = output.readback(0, output.bytes())?;
                let word;
                let (validation, back) = if let Some(status) = status {
                    word = status.handle();
                    (
                        Validation::Final(&word),
                        vec![values, status.readback(0, 4)?],
                    )
                } else {
                    let mut back = vec![values];
                    if let Some(p) = &dot.packed {
                        for flags in [&p.input.blocks, &p.rows] {
                            back.push(flags.readback(0, flags.bytes())?);
                        }
                    }
                    (Validation::Standalone, back)
                };
                let launch = dot.prepare(client, validation)?;
                active(cancelled)?;
                let flight = turn.arm(&accesses)?;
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
