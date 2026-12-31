//! Independent SwiGLU chains, one full tile per matrix and one physical flight.
use super::tile::{Plan, Upload, Validation};
use super::*;
use crate::{
    hip::ordered_f32::Operation,
    program_kernels::{MAX_WORD_OPS, OUTSIDE_INTERVAL},
    resident_program::checked_sum,
    source_transcendentals::TABLES,
};
use futures_lite::future::block_on;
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

    fn resident(self, source: &VerifiedTensorSource, plan: Plan) -> Result<Upload<'a>> {
        let pages = self
            .pages
            .ok_or_else(|| Error::State("missing resident SwiGLU page".into()))?;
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
    input: &'a [f32],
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

    fn resident(&self, source: &VerifiedTensorSource) -> Result<Chain<'a, Upload<'a>>> {
        let view = |(m, p): (Matrix<'a>, Plan)| m.resident(source, p);
        Ok(Chain {
            gate: view(self.gate)?,
            up: self.up.map(view).transpose()?,
            down: view(self.down)?,
            input: self.input,
            width: self.width,
            elements: self.elements,
        })
    }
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
        let mut producers = [Some(gate), up].into_iter().flatten();
        if n > MAX_INPUT_ROWS
            || width > max_grid / n
            || producers.clone().chain([down]).any(|m| {
                m.tile != m.rows || m.rows > (8 << 20) / n || (m.rows * n).div_ceil(32) > max_grid
            })
            || producers.any(|m| {
                matches!(m.tensor.kind, StoredTensorEncoding::Scalar(_))
                    && m.rows > MAX_WORD_OPS / n
            })
        {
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
            input,
            width,
            elements: width * n,
        }))
    }

    pub(super) fn swiglu_chains(
        &self,
        jobs: &[WindowSwiGlu<'_>],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        active(cancelled)?;
        self.service.ensure_usable()?;
        if jobs.is_empty() || jobs.len() > 8 {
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
        if chains.len() > 1 && weights != 0 {
            return Ok(None);
        }
        for (m, _) in matrices() {
            if let Some(pages) = m.pages {
                let first = m.matrix.first_row();
                if pages.packed(first)?.0.end - first < m.rows {
                    return Ok(None);
                }
            }
        }
        let tables = self
            .source
            .gguf_architecture()
            .is_none()
            .then(|| f64::as_bytes(&TABLES));
        let table_bytes = tables.map_or(0, <[u8]>::len);
        let inputs = checked_sum(
            chains
                .iter()
                .map(|c| size_of_val(c.input))
                .chain([table_bytes]),
        )?;
        // One activation per chain and one shared sticky word. No host gate/up.
        let scratch = checked_sum(
            matrices()
                .map(|(_, p)| p.scratch)
                .chain(chains.iter().map(|c| 4 * c.elements))
                .chain([inputs, 4]),
        )?;
        let fresh = checked_sum([weights, scratch])?;
        let page = self.service.client().properties().memory.max_page_size;
        if fresh > self.service.remaining_capacity()?
            || chains
                .iter()
                .any(|c| (12 * c.elements + 4 + table_bytes) as u64 > page)
        {
            return Ok(None);
        }
        let transfer = checked_sum(
            matrices()
                .map(|(_, p)| p.transfer)
                .chain(
                    chains
                        .iter()
                        .map(|c| 4 * c.down.0.rows * (c.input.len() / c.gate.0.columns)),
                )
                .chain([inputs, 8]),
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
                self.swiglu_flight(dots, tables, &host, cancelled),
            ))
        };
        let results = if weights == 0 {
            let views = chains
                .iter()
                .map(|c| c.resident(source))
                .collect::<Result<Vec<_>>>()?;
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
                            input: c.input,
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
        let mut outputs = Vec::with_capacity(results.len());
        for values in results {
            let mut output = vec![0.; values.len() / 4];
            Readout {
                values,
                _host: host.clone(),
            }
            .copy_to(&mut output);
            outputs.push(output);
        }
        active(cancelled)?;
        Ok(Some(outputs))
    }

    async fn swiglu_flight(
        &self,
        chains: &[Chain<'_, Upload<'_>>],
        tables: Option<&[u8]>,
        host: &Arc<WindowWorkspace>,
        cancelled: &AtomicBool,
    ) -> Result<Vec<Bytes>> {
        use BufferRole::Scratch;
        use DeviceAccess::{Read, Write};
        let client = self.service.client();
        let mut init = self.initialize(0, host)?;
        let status = init.upload_zeroed(4, Scratch)?;
        let mut accesses = vec![(status.clone(), Write)];
        let tables = if let Some(bytes) = tables {
            let table = init.upload_bytes(bytes, Scratch)?;
            let handle = table.handle();
            accesses.push((table, Read));
            Some(handle)
        } else {
            None
        };
        let mut bound = Vec::with_capacity(chains.len());
        for dots in chains {
            let input = init.upload_bytes(f32::as_bytes(dots.input), Scratch)?;
            let gate = dots.gate.bind(&mut init, &mut accesses, &input)?;
            let up = dots
                .up
                .as_ref()
                .map(|u| u.bind(&mut init, &mut accesses, &input))
                .transpose()?;
            let activated = init.allocate_empty(4 * dots.elements, Scratch)?;
            let down = dots.down.bind(&mut init, &mut accesses, &activated)?;
            bound.push((gate, up, activated.handle(), down));
            accesses.extend([(input, Read), (activated, Write)]);
        }
        self.settle(init, accesses.iter().map(|(l, _)| l)).await?;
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
            back.push(down.output.readback(0, down.output.bytes())?);
            outputs.push(down.output.clone());
            let g = gate.output.handle();
            let u = up.as_ref().map(|u| u.output.handle());
            let op = match (u.as_ref(), tables.as_ref()) {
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
            let down_dot = down.prepare(client, Validation::Final(&flags))?;
            // SAFETY: each original lease is held once in the flight. The
            // stream orders producers, certificates and the consuming dot.
            let activate = unsafe { op.prepare(client, dots.elements, &flags) }?;
            launches.push((gate_dot, up_dot, activate, down_dot));
        }
        back.push(status.readback(0, 4)?);
        active(cancelled)?;
        let flight = self.arm(0, &accesses, host)?;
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
        let mut results = physical::finish_many(flight, &outputs, &back, cancelled, |read| {
            // Physical readback checks each exact byte extent. Validate every
            // output even for cancellation or a lone vector interval refusal.
            let (values, status) = read.split_at(outputs.len());
            for (bytes, output) in values.iter().zip(&outputs) {
                physical::validate_readout(std::slice::from_ref(bytes), 1, output.bytes() / 4)?;
            }
            if tables.is_none() && status[0][..] == OUTSIDE_INTERVAL.to_le_bytes() {
                return Ok(Some(Error::Unsupported(
                    "HIP vector SiLU outside the qualified interval".into(),
                )));
            }
            if status[0][..] != [0; 4] {
                return Err(Error::State("HIP SwiGLU status".into()));
            }
            Ok(None)
        })
        .await?;
        results.pop(); // shared status
        Ok(results)
    }
}
