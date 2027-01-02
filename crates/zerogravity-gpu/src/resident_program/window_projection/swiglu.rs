//! Independent SwiGLU chains, one full tile per matrix and one physical flight.
use super::tile::{Plan, Upload, Validation};
use super::*;
use crate::resident_leases::ResidentLease;
use crate::{
    hip::ordered_f32::Operation, resident_program::checked_sum, source_transcendentals::TABLES,
};
use futures_lite::future::block_on;
use std::borrow::Cow;
use zerogravity_artifacts::source_weights::{WindowSwiGlu, WindowWorkspace};

impl<'a> Matrix<'a> {
    // Keep each visitor (including retained-window stamp checks) around the
    // complete use of its bytes. Down has no host activation to stage.
    fn with_full<T>(
        self,
        source: &VerifiedTensorSource,
        plan: Plan,
        cancelled: &AtomicBool,
        run: impl FnOnce(Upload<'_>) -> Result<T>,
    ) -> Result<T> {
        let invalid = || Error::State("HIP window expected one complete tile".into());
        let mut run = Some(run);
        let mut result = None;
        self.visit(source, cancelled, &mut |span, data| {
            if span != (0..self.rows) {
                return Err(invalid());
            }
            let upload = plan.prepare(source, &self.tensor.name, data)?;
            let run = run.take().ok_or_else(invalid)?;
            result = Some(run(upload)?);
            Ok(())
        })?;
        result.ok_or_else(invalid)
    }

    pub(super) fn resident(self, source: &VerifiedTensorSource, plan: Plan) -> Result<Upload<'a>> {
        let pages = self
            .pages
            .ok_or_else(|| Error::State("missing resident projection page".into()))?;
        plan.prepare(
            source,
            &self.tensor.name,
            Operand::Resident(pages, self.matrix.first_row()),
        )
    }
}

struct Chain<'a, T> {
    gate: T,
    up: Option<T>,
    down: T,
    input: Cow<'a, [f32]>,
    width: usize,
    elements: usize,
}

type Planned<'a> = Chain<'a, (Matrix<'a>, Plan)>;

impl<'a> Planned<'a> {
    fn matrices(&self) -> impl Iterator<Item = (Matrix<'a>, Plan)> {
        [Some(self.gate), self.up, Some(self.down)]
            .into_iter()
            .flatten()
    }

    fn inputs(&self) -> usize {
        self.input.len() / self.gate.0.columns
    }

    fn shares_pages(&self, other: &Self) -> Result<bool> {
        if self.up.is_some() != other.up.is_some() {
            return Ok(false);
        }
        for ((left, _), (right, _)) in self.matrices().zip(other.matrices()) {
            let (Some(a), Some(b)) = (left.pages, right.pages) else {
                return Ok(false);
            };
            let start = left.matrix.first_row();
            let next = right.matrix.first_row();
            if !std::ptr::eq(a, b)
                || left.rows != right.rows
                || left.columns != right.columns
                || left.tensor.kind == StoredTensorEncoding::Scalar(ScalarDType::F32)
                || !start.abs_diff(next).is_multiple_of(left.rows)
                || !a.packed(start)?.0.contains(&next)
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// One ordered activation plane and one launch per projection. Each
    /// input keeps the selected row base in its own authenticated stack.
    fn resident_group(owner: &HipWindowProjector, group: &[Self]) -> Result<Chain<'a, Upload<'a>>> {
        let first = &group[0];
        let view = |select: fn(&Self) -> (Matrix<'a>, Plan)| {
            let (m, p) = select(first);
            let upload = m.resident(&owner.source, p)?;
            if group.len() == 1 {
                return Ok(upload);
            }
            let starts = group
                .iter()
                .flat_map(|c| std::iter::repeat_n(select(c).0.matrix.first_row(), c.inputs()))
                .collect();
            upload.select_rows(owner.service.client(), starts)
        };
        Ok(Chain {
            gate: view(|c| c.gate)?,
            up: first
                .up
                .map(|_| view(|c| c.up.expect("matching SwiGLU chains")))
                .transpose()?,
            down: view(|c| c.down)?,
            input: if group.len() == 1 {
                first.input.clone()
            } else {
                let mut input = Vec::with_capacity(group.iter().map(|c| c.input.len()).sum());
                for chain in group {
                    input.extend_from_slice(&chain.input);
                }
                Cow::Owned(input)
            },
            width: first.width,
            elements: group.iter().map(|c| c.elements).sum(),
        })
    }
}

/// The reduction consumes the concatenated down outputs on the same stream.
/// Only its terminal value and the common sticky word need a readback.
struct Reduction<'a> {
    sum: WindowRankedSum<'a>,
    rows: ResidentLease,
    weights: ResidentLease,
    shared: ResidentLease,
    gate: ResidentLease,
    output: ResidentLease,
}

impl<'a> Reduction<'a> {
    fn bind(
        sum: WindowRankedSum<'a>,
        turn: &mut physical::Turn<'_>,
        accesses: &mut Vec<(ResidentLease, DeviceAccess)>,
    ) -> Result<Self> {
        use BufferRole::Scratch;
        let mut upload = |values| {
            let lease = turn.upload_bytes(f32::as_bytes(values), Scratch)?;
            accesses.push((lease.clone(), DeviceAccess::Write));
            Ok::<_, Error>(lease)
        };
        let weights = upload(sum.weights)?;
        let shared = upload(sum.shared)?;
        let gate = upload(sum.gate)?;
        let rows = turn.allocate_empty(size_of_val(sum.shared) * sum.ranks, Scratch)?;
        let output = turn.allocate_empty(size_of_val(sum.shared), Scratch)?;
        accesses.extend([
            (rows.clone(), DeviceAccess::Write),
            (output.clone(), DeviceAccess::Write),
        ]);
        Ok(Self {
            sum,
            rows,
            weights,
            shared,
            gate,
            output,
        })
    }
}

fn fits_chain(
    gate: Matrix<'_>,
    up: Option<Matrix<'_>>,
    down: Matrix<'_>,
    n: usize,
    grid: usize,
) -> bool {
    down.columns <= grid / n
        && [Some(gate), up, Some(down)].into_iter().flatten().all(|m| {
            m.tile == m.rows && m.rows <= (8 << 20) / n && (m.rows * n).div_ceil(32) <= grid
        })
}

impl HipWindowProjector {
    fn plan_swiglu<'a>(&'a self, job: WindowSwiGlu<'a>) -> Result<Option<Planned<'a>>> {
        let (gate, up, down, input) = match job {
            WindowSwiGlu::Gguf {
                gate,
                up,
                down,
                input,
            } => (
                Matrix::gguf(self, gate)?,
                up.map(|p| Matrix::gguf(self, p)).transpose()?,
                Matrix::gguf(self, down)?,
                input,
            ),
            WindowSwiGlu::Original {
                gate,
                up,
                down,
                input,
            } => (
                Matrix::original(self, gate)?,
                up.map(|m| Matrix::original(self, m)).transpose()?,
                Matrix::original(self, down)?,
                input,
            ),
        };
        let client = self.service.client();
        let width = down.columns;
        if gate.columns == 0
            || width == 0
            || down.rows == 0
            || input.is_empty()
            || !input.len().is_multiple_of(gate.columns)
            || input.iter().any(|x| !x.is_finite())
            || up.is_some_and(|u| u.columns != gate.columns || u.rows != width)
            || width.checked_mul(if up.is_some() { 1 } else { 2 }) != Some(gate.rows)
            || client.is_capturing()
        {
            return Err(Error::Malformed("HIP SwiGLU operands or capture".into()));
        }
        let n = input.len() / gate.columns;
        let limits = client.properties();
        let max_grid = limits.hardware.max_cube_count.0 as usize;
        if n > MAX_INPUT_ROWS || !fits_chain(gate, up, down, n, max_grid) {
            return Ok(None);
        }
        let plan = |m: Matrix<'a>| {
            Plan::new(
                client,
                m.tensor.kind,
                m.columns,
                m.rows,
                n,
                m.pages.is_some(),
            )
            .map(|p| (m, p))
        };
        Ok(Some(Chain {
            gate: plan(gate)?,
            up: up.map(plan).transpose()?,
            down: plan(down)?,
            input: Cow::Borrowed(input),
            width,
            elements: width * n,
        }))
    }

    pub(super) fn swiglu_chains(
        &self,
        jobs: &[WindowSwiGlu<'_>],
        sum: Option<WindowRankedSum<'_>>,
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        active(cancelled)?;
        self.service.ensure_usable()?;
        if jobs.is_empty() || jobs.len() > WindowSwiGlu::MAX_CHAINS {
            return Ok(None);
        }
        let mut chains = Vec::with_capacity(jobs.len());
        for &job in jobs {
            let Some(chain) = self.plan_swiglu(job)? else {
                return Ok(None);
            };
            chains.push(chain);
        }
        let matrices = || chains.iter().flat_map(Planned::matrices);
        let weights = checked_sum(matrices().map(|(_, p)| p.weights))?;
        // Only single chains can hold streamed visitors around the flight.
        if (chains.len() > 1 || sum.is_some()) && weights != 0 {
            return Ok(None);
        }
        let down_bytes = checked_sum(chains.iter().map(|c| 4 * c.down.0.rows * c.inputs()))?;
        let (side_bytes, result_bytes) = if let Some(s) = sum {
            let slots = s.order.len();
            if slots > MAX_INPUT_ROWS {
                return Ok(None);
            }
            let mut seen = [false; MAX_INPUT_ROWS];
            if slots == 0
                || s.ranks == 0
                || s.width == 0
                || s.gate.len().checked_mul(s.ranks) != Some(slots)
                || s.gate.len().checked_mul(s.width) != Some(s.shared.len())
                || s.weights.len() != slots
                || chains.iter().any(|c| c.down.0.rows != s.width)
                || checked_sum(chains.iter().map(Planned::inputs))? != slots
                || s.order
                    .iter()
                    .any(|&i| i >= slots || std::mem::replace(&mut seen[i], true))
                || [s.weights, s.shared, s.gate]
                    .into_iter()
                    .any(|v| !zerogravity_core::numerics::all_finite_f32(v))
            {
                return Err(Error::Malformed(
                    "HIP ranked SwiGLU geometry or permutation".into(),
                ));
            }
            (
                checked_sum([
                    size_of_val(s.weights),
                    size_of_val(s.shared),
                    size_of_val(s.gate),
                ])?,
                size_of_val(s.shared),
            )
        } else {
            (0, down_bytes)
        };
        let tables = (sum.is_some() || self.source.gguf_architecture().is_none())
            .then(|| f64::as_bytes(&TABLES));
        let table_bytes = tables.map_or(0, <[u8]>::len);
        let inputs = checked_sum(
            chains
                .iter()
                .map(|c| size_of_val(c.input.as_ref()))
                .chain([table_bytes, side_bytes]),
        )?;
        // One activation per chain and one shared sticky word. No host gate/up.
        let scratch = checked_sum(
            chains
                .iter()
                .flat_map(|c| {
                    [
                        c.gate.1.scratch,
                        c.up.map_or(0, |(_, u)| u.scratch_after(c.gate.1)),
                        c.down.1.scratch,
                        4 * c.elements,
                    ]
                })
                .chain([inputs, 4, if sum.is_some() { result_bytes } else { 0 }]),
        )?;
        let fresh = checked_sum([weights, scratch])?;
        let page = self.service.client().properties().memory.max_page_size;
        if ((chains.len() > 1 || sum.is_some()) && fresh > Self::TURN_BYTES)
            || (sum.is_some() && fresh as u64 > page)
            || fresh > self.service.remaining_capacity()?
            || chains
                .iter()
                .any(|c| (12 * c.elements + 4 + table_bytes) as u64 > page)
        {
            return Ok(None);
        }
        let transfer =
            checked_sum(
                matrices()
                    .map(|(_, p)| p.transfer)
                    .chain([inputs, result_bytes, 8]),
            )?;
        let source = &self.source;
        // Hold the uncached window bound through transfer admission only.
        // The nested visitors charge actual windows; no retry once reads begin.
        let admission = if weights == 0 {
            self.staging(transfer)
        } else {
            source
                .reserve_window_staging(matrices().map(|(_, p)| p.source_bytes).filter(|&n| n != 0))
                .and_then(|_windows| self.staging(transfer))
        };
        let host = match admission {
            Err(Error::Resource(_)) => return Ok(None),
            Err(Error::Limit(_)) if chains.len() > 1 => return Ok(None),
            result => result?,
        };
        let run = |dots: &[Chain<'_, Upload<'_>>]| {
            block_on(self.with_weight_slot(
                weights,
                scratch,
                cancelled,
                self.swiglu_flight(dots, tables, sum, &host, cancelled),
            ))
        };
        let results = if weights == 0 {
            let mut views = Vec::new();
            let mut rest = chains.as_slice();
            let limits = self.service.client().properties();
            let grid = limits.hardware.max_cube_count;
            while let Some(first) = rest.first() {
                let mut count = 1;
                let mut n = first.inputs();
                // The combined buffers have the same total charge. Keep
                // independent bindings across pages or outside tile limits.
                for next in &rest[1..] {
                    n += next.inputs();
                    if n > crate::quantization::activation_fused::MAX_PACKED_ROWS
                        || n > grid.1 as usize
                        || scratch as u64 > page
                        || !fits_chain(
                            first.gate.0,
                            first.up.map(|(m, _)| m),
                            first.down.0,
                            n,
                            grid.0 as usize,
                        )
                        || first
                            .matrices()
                            .any(|(m, _)| m.columns > grid.0 as usize / n)
                        || !first.shares_pages(next)?
                    {
                        break;
                    }
                    count += 1;
                }
                views.push(Planned::resident_group(self, &rest[..count])?);
                rest = &rest[count..];
            }
            let results = run(&views)?;
            for (m, _) in matrices() {
                source.require_current_matrix(m.matrix)?;
            }
            results
        } else {
            let c = &chains[0];
            c.gate.0.with_full(source, c.gate.1, cancelled, |gate| {
                let with_up = |up: Option<Upload<'_>>| {
                    c.down.0.with_full(source, c.down.1, cancelled, |down| {
                        run(&[Chain {
                            gate,
                            up,
                            down,
                            input: Cow::Borrowed(&c.input),
                            width: c.width,
                            elements: c.elements,
                        }])
                    })
                };
                match c.up {
                    Some((up, plan)) => {
                        up.with_full(source, plan, cancelled, |tile| with_up(Some(tile)))
                    }
                    None => with_up(None),
                }
            })?
        };
        if sum.is_some() {
            active(cancelled)?;
            return Ok(Some(vec![
                results[0]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&word| f32::from_le_bytes(word))
                    .collect(),
            ]));
        }
        let mut outputs = Vec::with_capacity(chains.len());
        for values in results {
            let mut rest = &values[..];
            while !rest.is_empty() {
                let chain = chains
                    .get(outputs.len())
                    .ok_or_else(|| Error::State("unexpected HIP expert output".into()))?;
                let len = chain.down.0.rows * chain.inputs();
                let (head, tail) = rest
                    .split_at_checked(4 * len)
                    .ok_or_else(|| Error::State("short HIP expert output".into()))?;
                outputs.push(
                    head.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&word| f32::from_le_bytes(word))
                        .collect(),
                );
                rest = tail;
            }
        }
        if outputs.len() != chains.len() {
            return Err(Error::State("incomplete HIP expert output".into()));
        }
        active(cancelled)?;
        Ok(Some(outputs))
    }

    async fn swiglu_flight(
        &self,
        chains: &[Chain<'_, Upload<'_>>],
        tables: Option<&[u8]>,
        sum: Option<WindowRankedSum<'_>>,
        host: &Arc<WindowWorkspace>,
        cancelled: &AtomicBool,
    ) -> Result<Vec<Bytes>> {
        use BufferRole::Scratch;
        use DeviceAccess::Write;
        let client = self.service.client();
        let mut turn = self.turn(0, host);
        let status = turn.upload_zeroed(4, Scratch)?;
        let mut accesses = vec![(status.clone(), Write)];
        let tables = if let Some(bytes) = tables {
            let table = turn.upload_bytes(bytes, Scratch)?;
            let handle = table.handle();
            accesses.push((table, Write));
            Some(handle)
        } else {
            None
        };
        let reduction = sum
            .map(|s| Reduction::bind(s, &mut turn, &mut accesses))
            .transpose()?;
        let vector = self.source.gguf_architecture().is_some();
        let mut offset = 0;
        let mut bound = Vec::with_capacity(chains.len());
        for dots in chains {
            let input = turn.upload_bytes(f32::as_bytes(&dots.input), Scratch)?;
            let gate = dots.gate.bind(&mut turn, &mut accesses, &input)?;
            let up = dots
                .up
                .as_ref()
                .map(|u| u.bind_sibling(&mut turn, &mut accesses, &gate))
                .transpose()?;
            let activated = turn.allocate_empty(4 * dots.elements, Scratch)?;
            let down = if let Some(r) = &reduction {
                let dot =
                    dots.down
                        .bind_into(&mut turn, &mut accesses, &activated, &r.rows, offset)?;
                offset += dots.down.output_bytes();
                dot
            } else {
                dots.down.bind(&mut turn, &mut accesses, &activated)?
            };
            bound.push((gate, up, activated.handle(), down));
            accesses.extend([(input, Write), (activated, Write)]);
        }
        if reduction.as_ref().is_some_and(|r| r.rows.bytes() != offset) {
            return Err(Error::State("incomplete ranked output bindings".into()));
        }
        active(cancelled)?;
        // Siblings and experts can borrow views into one immutable page. Check
        // original lease identity before submitting each shared read once.
        if !self
            .service
            .independent_accesses(accesses.iter().map(|(l, a)| (l, *a)))?
        {
            return Err(Error::State("overlapping HIP SwiGLU chains".into()));
        }
        accesses.sort_unstable_by_key(|(l, _)| l.id());
        accesses.dedup_by_key(|(l, _)| l.id());
        Self::check_bank_bindings(&accesses)?;
        let mut back = Vec::with_capacity(chains.len() + 1);
        let mut outputs = Vec::with_capacity(chains.len());
        let flags = status.handle();
        let mut launches = Vec::with_capacity(chains.len());
        for (dots, (gate, up, out, down)) in chains.iter().zip(&bound) {
            if reduction.is_none() {
                back.push(down.output.readback(0, down.output.bytes())?);
                outputs.push(down.output.clone());
            }
            let g = gate.output.handle();
            let u = up.as_ref().map(|u| u.output.handle());
            let op = match (u.as_ref(), tables.as_ref().filter(|_| !vector)) {
                (None, tables) => Operation::MergedSilu {
                    width: dots.width,
                    input: &g,
                    tables,
                    output: out,
                },
                (Some(u), None) => Operation::Silu {
                    input: &g,
                    multiplier: Some(u),
                    output: out,
                },
                (Some(u), Some(tables)) => Operation::ScalarSilu {
                    input: &g,
                    multiplier: Some(u),
                    tables,
                    output: out,
                },
            };
            let gate_dot = gate.prepare(client, Validation::Intermediate(&flags))?;
            let up_dot = up
                .as_ref()
                .map(|u| u.prepare(client, Validation::Intermediate(&flags)))
                .transpose()?;
            let validation = if reduction.is_some() {
                Validation::Intermediate(&flags)
            } else {
                Validation::Final(&flags)
            };
            let down_dot = down.prepare(client, validation)?;
            // SAFETY: each original lease is held once in the flight. The
            // stream orders producers, certificates and the consuming dot.
            let activate = unsafe { op.prepare(client, dots.elements, &flags) }?;
            launches.push((gate_dot, up_dot, activate, down_dot));
        }
        let reduce = if let Some(r) = &reduction {
            back.push(r.output.readback(0, r.output.bytes())?);
            outputs.push(r.output.clone());
            // SAFETY: one original write spans the disjoint down views. Their
            // certified launches precede this read in the same armed flight.
            Some(unsafe {
                Operation::RankedSum {
                    order: r.sum.order,
                    width: r.sum.width,
                    ranks: r.sum.ranks,
                    rows: &r.rows.handle(),
                    weights: &r.weights.handle(),
                    shared: &r.shared.handle(),
                    gate: &r.gate.handle(),
                    tables: tables.as_ref().expect("ranked sigmoid tables"),
                    output: &r.output.handle(),
                }
                .prepare(client, r.sum.shared.len(), &flags)?
            })
        } else {
            None
        };
        back.push(status.readback(0, 4)?);
        active(cancelled)?;
        let flight = turn.arm(&accesses)?;
        for (gate, up, activate, down) in launches {
            gate()?;
            if let Some(up) = up {
                up()?;
            }
            activate();
            down()?;
        }
        #[cfg(all(test, feature = "hardware-abort-probe"))]
        if self.interrupt_swiglu.swap(false, Ordering::AcqRel) {
            return Err(Error::State("interrupted SwiGLU dispatch".into()));
        }
        #[cfg(all(test, feature = "hardware-abort-probe"))]
        if self.cancel_swiglu.swap(false, Ordering::AcqRel) {
            cancelled.store(true, Ordering::Release);
        }
        if let Some(reduce) = reduce {
            reduce();
        }
        physical::finish_activated(flight, &outputs, &back, cancelled, vector).await
    }
}
