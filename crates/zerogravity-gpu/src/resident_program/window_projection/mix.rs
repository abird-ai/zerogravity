//! One physical flight for an RMS-normalized, low-rank stream mixer.
//! Only the mixed rows and scatter gates cross the readback boundary.
use super::tile::{Plan, Validation};
use super::*;
use crate::{
    hip::ordered_f32::Operation, resident_program::checked_sum, source_transcendentals::TABLES,
};
use futures_lite::future::block_on;

impl HipWindowProjector {
    pub(super) fn mix_rows(
        &self,
        op: WindowMix<'_>,
        cancelled: &AtomicBool,
    ) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        use BufferRole::Scratch;
        use DeviceAccess::{Read, Write};
        active(cancelled)?;
        self.service.ensure_usable()?;
        let client = self.service.client();
        let bind = |view| match view {
            Weight::Gguf(p) => Matrix::gguf(self, p),
            Weight::Original(m) => Matrix::original(self, m),
        };
        let down = bind(op.down)?;
        let side = op.scatter.map(bind).transpose()?;
        let up = bind(op.up)?;
        let wide = op.gamma.len();
        let rank = up.columns;
        let width = op.width;
        if width == 0
            || wide == 0
            || !wide.is_multiple_of(width)
            || rank == 0
            || op.input.is_empty()
            || !op.input.len().is_multiple_of(wide)
            || !zerogravity_core::numerics::all_finite_f32(op.input)
            || !zerogravity_core::numerics::all_finite_f32(op.gamma)
            || down.columns != wide
            || up.rows != wide
            || client.is_capturing()
        {
            return Err(Error::Malformed(
                "HIP stream mixer operands or capture".into(),
            ));
        }
        let streams = wide / width;
        if side.is_some_and(|m| m.rows != streams || m.columns != wide)
            || rank.checked_add(if side.is_some() { 0 } else { streams }) != Some(down.rows)
        {
            return Err(Error::Malformed("HIP stream mixer projections".into()));
        }
        let n = op.input.len() / wide;
        let matrices = [Some(down), side, Some(up)];
        if n > MAX_INPUT_ROWS
            || matrices
                .iter()
                .flatten()
                .any(|m| m.pages.is_none() || m.tile != m.rows || m.rows > (8 << 20) / n)
        {
            return Ok(None);
        }
        let plan = |m: Matrix<'_>| Plan::new(client, m.tensor.kind, m.columns, m.rows, n, true);
        let d = plan(down)?;
        let s = side.map(plan).transpose()?;
        let u = plan(up)?;
        let tables = f64::as_bytes(&TABLES);
        let x = f32::as_bytes(op.input);
        let gamma = f32::as_bytes(op.gamma);
        let transfer = checked_sum([
            x.len(),
            gamma.len(),
            tables.len(),
            4 * n * width,
            4 * n * streams,
            8,
        ])?;
        // The status word is both initialized and read back, but allocated once.
        let scratch = checked_sum([
            transfer - 4,
            x.len(),
            4 * n * rank,
            d.scratch,
            s.map_or(0, |p| p.scratch),
            u.scratch,
        ])?;
        if scratch > Self::TURN_BYTES
            || scratch > self.service.remaining_capacity()?
            || scratch as u64 > client.properties().memory.max_page_size
        {
            return Ok(None);
        }
        let host = match self.staging(transfer) {
            Err(Error::Resource(_) | Error::Limit(_)) => return Ok(None),
            other => other?,
        };
        let result = block_on(self.with_weight_slot(0, scratch, cancelled, async {
            let mut init = self.initialize(0, &host)?;
            let input = init.upload_bytes(x, Scratch)?;
            let gamma = init.upload_bytes(gamma, Scratch)?;
            let tables = init.upload_bytes(tables, Scratch)?;
            let status = init.upload_zeroed(4, Scratch)?;
            let norm = init.allocate_empty(x.len(), Scratch)?;
            let activated = init.allocate_empty(4 * n * rank, Scratch)?;
            let mixed = init.allocate_empty(4 * n * width, Scratch)?;
            let scatter = init.allocate_empty(4 * n * streams, Scratch)?;
            let mut accesses = vec![
                (input.clone(), Read),
                (gamma.clone(), Read),
                (tables.clone(), Read),
                (status.clone(), Write),
                (norm.clone(), Write),
                (activated.clone(), Write),
                (mixed.clone(), Write),
                (scatter.clone(), Write),
            ];
            let down = down
                .resident(&self.source, d)?
                .bind(&mut init, &mut accesses, &norm)?;
            let side = side
                .zip(s)
                .map(|(m, p)| {
                    m.resident(&self.source, p)?
                        .bind(&mut init, &mut accesses, &norm)
                })
                .transpose()?;
            let up = up
                .resident(&self.source, u)?
                .bind(&mut init, &mut accesses, &activated)?;
            self.settle(init, accesses.iter().map(|(l, _)| l)).await?;
            active(cancelled)?;
            self.check_bank_accesses(&accesses)?;
            let back = [
                mixed.readback(0, mixed.bytes())?,
                scatter.readback(0, scatter.bytes())?,
                status.readback(0, 4)?,
            ];
            let flags = status.handle();
            let down_dot = down.prepare(client, Validation::Intermediate(&flags))?;
            let side_dot = side
                .as_ref()
                .map(|m| m.prepare(client, Validation::Intermediate(&flags)))
                .transpose()?;
            let up_dot = up.prepare(client, Validation::Intermediate(&flags))?;
            // SAFETY: one ordered flight owns all distinct leases from upload
            // through readback. Every intermediate producer certifies its output.
            let (normalize, activate, mix) = unsafe {
                (
                    Operation::RmsStreams {
                        width,
                        streams,
                        eps: op.eps,
                        input: &input.handle(),
                        gamma: &gamma.handle(),
                        output: &norm.handle(),
                    }
                    .prepare(client, x.len() / 4, &flags)?,
                    Operation::SplitSilu {
                        width: rank,
                        streams,
                        scale: op.scale,
                        gain: op.scatter_gain,
                        vector: op.vector_silu,
                        low: &down.output.handle(),
                        gate: side.as_ref().map(|m| m.output.handle()).as_ref(),
                        tables: &tables.handle(),
                        activated: &activated.handle(),
                        scatter: &scatter.handle(),
                    }
                    .prepare(client, n * rank, &flags)?,
                    Operation::Mix {
                        width,
                        streams,
                        scale: op.scale,
                        input: &norm.handle(),
                        gate: &up.output.handle(),
                        tables: &tables.handle(),
                        output: &mixed.handle(),
                    }
                    .prepare(client, n * width, &flags)?,
                )
            };
            active(cancelled)?;
            let flight = self.arm(0, &accesses, &host)?;
            normalize();
            down_dot()?;
            if let Some(dot) = side_dot {
                dot()?;
            }
            activate();
            up_dot()?;
            mix();
            physical::finish_activated(flight, &[mixed, scatter], &back, cancelled, op.vector_silu)
                .await
        }))?;
        for m in matrices.into_iter().flatten() {
            self.source.require_current_matrix(m.matrix)?;
        }
        active(cancelled)?;
        let decode = |bytes: &Bytes| {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&word| f32::from_le_bytes(word))
                .collect()
        };
        Ok(Some((decode(&result[0]), decode(&result[1]))))
    }
}
