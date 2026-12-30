//! Independent token rows, one full authenticated tile per matrix and one physical flight.
use super::tile::{Plan, Upload, requests};
use super::*;
use crate::{
    hip::ordered_f32::Operation,
    program_kernels::{MAX_WORD_OPS, OUTSIDE_INTERVAL},
    resident_program::checked_sum,
    source_transcendentals::TABLES,
};
use futures_lite::future::block_on;
use zerogravity_artifacts::source_weights::WindowWorkspace;

impl Matrix<'_> {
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
        self.visit(source, cancelled, &mut |span, packed_weights| {
            if span != (0..self.rows) {
                return Err(invalid());
            }
            let upload = plan.prepare(MatVecRegion {
                source_identity: source.source_identity(),
                tensor_name: &self.tensor.name,
                kind: self.tensor.kind,
                columns: self.columns,
                rows: self.rows,
                packed_weights,
                activation: &[],
            })?;
            let run = run.take().ok_or_else(invalid)?;
            result = Some(run(upload)?);
            Ok(())
        })?;
        result.ok_or_else(invalid)
    }
}

struct Projections<'a> {
    gate: Upload<'a>,
    up: Option<Upload<'a>>,
    down: Upload<'a>,
    width: usize,
    elements: usize,
}

impl HipWindowProjector {
    pub(super) fn try_swiglu(
        &self,
        gate: Matrix<'_>,
        up: Option<Matrix<'_>>,
        down: Matrix<'_>,
        input: &[f32],
        cancelled: &AtomicBool,
    ) -> Result<Option<Vec<f32>>> {
        active(cancelled)?;
        self.service.ensure_usable()?;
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
        if n > 16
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
        let elements = width * n;
        let output_len = down.rows * n;
        let plan = |m: Matrix<'_>| Plan::new(client, m.tensor.kind, m.columns, m.rows, n);
        let g = plan(gate)?;
        let u = up.map(plan).transpose()?;
        let d = plan(down)?;
        let plans = [Some(g), u, Some(d)].into_iter().flatten();
        let weights = checked_sum(plans.clone().map(|p| p.weights))?;
        let tables = if matches!(gate.weight, Weight::Original(_)) {
            Some(f64::as_bytes(&TABLES))
        } else {
            None
        };
        let table_bytes = tables.map_or(0, <[u8]>::len);
        let inputs = checked_sum([size_of_val(input), table_bytes])?;
        // One activation, one zero-initialized sticky word, no host gate/up.
        let scratch =
            checked_sum(
                plans
                    .clone()
                    .map(|p| p.scratch)
                    .chain([inputs, 4 * elements, 4]),
            )?;
        let fresh = checked_sum([weights, scratch])?;
        if fresh > self.service.remaining_capacity()?
            || (12 * elements + 4 + table_bytes) as u64 > limits.memory.max_page_size
        {
            return Ok(None);
        }
        let transfer =
            checked_sum(
                plans
                    .clone()
                    .map(|p| p.transfer)
                    .chain([inputs, 4 * output_len, 8]),
            )?;
        let source = &self.source;
        // Hold the uncached window bound through transfer admission only.
        // The nested visitors charge actual windows; no retry once reads begin.
        let admission = source
            .reserve_window_staging(plans.map(|p| p.source_bytes))
            .and_then(|_windows| self.staging(transfer));
        let host = match admission {
            Err(Error::Resource(_)) => return Ok(None),
            result => result?,
        };
        let values = gate.with_full(source, g, cancelled, |gate| {
            let run = |up: Option<Upload<'_>>| {
                down.with_full(source, d, cancelled, |down| {
                    let dots = Projections {
                        gate,
                        up,
                        down,
                        width,
                        elements,
                    };
                    block_on(self.with_slot(
                        &requests(weights, scratch),
                        fresh,
                        Some(cancelled),
                        self.swiglu_flight(dots, input, tables, &host, cancelled),
                    ))
                })
            };
            match up.zip(u) {
                Some((up, plan)) => up.with_full(source, plan, cancelled, |tile| run(Some(tile))),
                None => run(None),
            }
        })?;
        let mut output = vec![0.; output_len];
        Readout {
            values,
            _host: host,
        }
        .copy_to(&mut output);
        active(cancelled)?;
        Ok(Some(output))
    }

    async fn swiglu_flight(
        &self,
        dots: Projections<'_>,
        input: &[f32],
        tables: Option<&[u8]>,
        host: &Arc<WindowWorkspace>,
        cancelled: &AtomicBool,
    ) -> Result<Bytes> {
        use BufferRole::Scratch;
        use DeviceAccess::{Read, Write};
        let client = self.service.client();
        let mut init = self.initialize(0, host)?;
        let input = init.upload_bytes(f32::as_bytes(input), Scratch)?;
        let mut accesses = vec![(input.clone(), Read)];
        let gate = dots.gate.bind(&mut init, &mut accesses, &input)?;
        let up = dots
            .up
            .as_ref()
            .map(|u| u.bind(&mut init, &mut accesses, &input))
            .transpose()?;
        let activated = init.allocate_empty(4 * dots.elements, Scratch)?;
        let down = dots.down.bind(&mut init, &mut accesses, &activated)?;
        let status = init.upload_zeroed(4, Scratch)?;
        accesses.extend([(activated.clone(), Write), (status.clone(), Write)]);
        let tables = if let Some(bytes) = tables {
            let table = init.upload_bytes(bytes, Scratch)?;
            let handle = table.handle();
            accesses.push((table, Read));
            Some(handle)
        } else {
            None
        };
        self.settle(init, accesses.iter().map(|(l, _)| l)).await?;
        active(cancelled)?;
        self.check_bank_accesses(&accesses)?;
        let back = [
            down.output.readback(0, down.output.bytes())?,
            status.readback(0, 4)?,
        ];
        let g = gate.output.handle();
        let u = up.as_ref().map(|u| u.output.handle());
        let out = activated.handle();
        let op = match (u.as_ref(), tables.as_ref()) {
            (None, tables) => Operation::MergedSilu {
                width: dots.width,
                input: &g,
                tables,
                output: &out,
            },
            (Some(u), None) => Operation::Silu {
                input: &g,
                multiplier: Some(u),
                output: &out,
            },
            (Some(u), Some(tables)) => Operation::ScalarSilu {
                input: &g,
                multiplier: Some(u),
                tables,
                output: &out,
            },
        };
        let gate_dot = gate.prepare(client)?;
        let up_dot = up.as_ref().map(|u| u.prepare(client)).transpose()?;
        let down_dot = down.prepare(client)?;
        let flags = status.handle();
        // SAFETY: all bindings checked before arm. Each original lease occurs
        // once; merged halves share a read-only binding. The queue orders every
        // producer, its finite/status certificate and the consuming kernel.
        let flight = unsafe {
            op.enqueue_with(client, dots.elements, &flags, || {
                active(cancelled)?;
                let flight = self.arm(0, &accesses, host)?;
                gate_dot()?;
                gate.certify(client, &flags);
                if let (Some(up), Some(dot)) = (&up, up_dot) {
                    dot()?;
                    up.certify(client, &flags);
                }
                Ok(flight)
            })?
        };
        down_dot()?;
        // The readback checks the final FP32 values. Packed dots also carry
        // separate block and row refusal flags.
        if down.has_pack() {
            down.certify(client, &flags);
        }
        #[cfg(all(test, feature = "hardware-abort-probe"))]
        if self.interrupt_swiglu.swap(false, Ordering::AcqRel) {
            return Err(Error::State("interrupted SwiGLU dispatch".into()));
        }
        #[cfg(all(test, feature = "hardware-abort-probe"))]
        if self.cancel_swiglu.swap(false, Ordering::AcqRel) {
            cancelled.store(true, Ordering::Release);
        }
        let len = down.output.bytes() / 4;
        physical::finish_or_discard(flight, &[down.output], &back, cancelled, |read| {
            // Gate/up and SiLU nonfinites and packed refusals set other bits.
            // Only a lone vector interval bit permits a checked discard.
            if tables.is_none()
                && let [values, status] = read
                && status[..] == OUTSIDE_INTERVAL.to_le_bytes()
            {
                physical::validate_readout(std::slice::from_ref(values), 1, len)?;
                return Ok(Some(Error::Unsupported(
                    "HIP vector SiLU outside the qualified interval".into(),
                )));
            }
            physical::validate_readout(read, back.len(), len)?;
            Ok(None)
        })
        .await
    }
}
