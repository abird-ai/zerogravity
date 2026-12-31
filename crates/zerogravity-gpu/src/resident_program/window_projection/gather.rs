//! Gather page-local IDs from immutable raw rows or stream the issuer's
//! packed selection. The caller restores duplicates and request order.
use super::*;
use crate::{
    embedding::{self, EmbeddingCodec, EmbeddingLayout},
    resident_leases::ResidentLease,
    resident_program::{BufferRange, bf16_projection, bytes, checked_sum},
};
use cubecl::prelude::CubeCount;
use futures_lite::future::block_on;
use zerogravity_artifacts::source_weights::VerifiedGather;

const MAX_ROWS: usize = 64;

#[derive(Clone, Copy)]
enum GatherWeight<'a> {
    Resident(&'a ResidentLease, usize), // full page and its vocabulary
    Streamed(&'a [u8]),
}

// Seven batch specializations, without padding or crossing a page.
fn tile_rows(remaining: usize) -> usize {
    1usize << remaining.min(MAX_ROWS).ilog2()
}

impl HipWindowProjector {
    pub(super) fn gather_rows(
        &self,
        batch: VerifiedGather<'_>,
        output: &mut [f32],
        cancelled: &AtomicBool,
    ) -> Result<()> {
        active(cancelled)?;
        self.service.ensure_usable()?;
        if !self.source.same_issuer(batch.source())
            || self.service.source_identity() != batch.source().source_identity()
        {
            return Err(Error::State("foreign HIP gather source".into()));
        }
        let width = batch.columns();
        let rows = batch.rows().len();
        if output.is_empty() || rows.checked_mul(width) != Some(output.len()) {
            return Err(Error::Malformed("HIP gather output geometry".into()));
        }
        let (stride, codec) = match (self.source.gguf_architecture(), batch.kind()) {
            (None, StoredTensorEncoding::Scalar(ScalarDType::Bf16)) if width.is_multiple_of(2) => {
                (bytes(width, 2)?, None)
            }
            (Some(_), StoredTensorEncoding::Quantized(_)) => {
                let row = EmbeddingLayout::for_window(batch.kind(), 1, width)?;
                (row.source_bytes, Some(row.codec))
            }
            _ => return Err(Error::Unsupported("HIP gather source layout".into())),
        };
        let table = embedding::codebook(batch.kind()).map(i8::as_bytes);
        let mut run = |first: usize, ids: &[u32], weight: GatherWeight<'_>| -> Result<()> {
            active(cancelled)?;
            let read = block_on(self.gather_tile(width, codec, table, weight, ids, cancelled))?;
            read.copy_to(&mut output[first * width..(first + ids.len()) * width]);
            Ok(())
        };
        let mut first = 0;
        // Lookup checks the held source before use. Only an admitted placement streams.
        if let Some(pages) = self.weights.lookup(&self.source, batch.matrix())? {
            let selected = batch.rows();
            let mut ids = [0; MAX_ROWS];
            while first < rows {
                let (span, page) = pages.packed(selected[first])?;
                if !span.contains(&selected[first])
                    || span.end > batch.matrix().rows()
                    || page.role() != BufferRole::ImmutableWeights
                    || stride.checked_mul(span.len()) != Some(page.bytes())
                    || page.bytes() > 1 << 30
                    || span.len() > u32::MAX as usize / width
                {
                    return Err(Error::State("HIP gather resident page extent".into()));
                }
                let end = first + selected[first..].partition_point(|&row| row < span.end);
                let weight = GatherWeight::Resident(page, span.len());
                while first < end {
                    let n = tile_rows(end - first);
                    for (id, &row) in ids[..n].iter_mut().zip(&selected[first..first + n]) {
                        *id = (row - span.start) as u32;
                    }
                    run(first, &ids[..n], weight)?;
                    first += n;
                }
            }
            self.source.require_current_matrix(batch.matrix())?;
        } else {
            let packed = batch.packed()?;
            if stride.checked_mul(rows) != Some(packed.len()) {
                return Err(Error::Malformed("HIP gather packed extent".into()));
            }
            let ids: [u32; MAX_ROWS] = std::array::from_fn(|i| i as u32);
            while first < rows {
                let n = tile_rows(rows - first);
                let bytes = &packed[first * stride..(first + n) * stride];
                run(first, &ids[..n], GatherWeight::Streamed(bytes))?;
                first += n;
            }
        }
        active(cancelled)
    }

    async fn gather_tile(
        &self,
        width: usize,
        codec: Option<EmbeddingCodec>,
        table: Option<&[u8]>,
        input: GatherWeight<'_>,
        ids: &[u32],
        cancelled: &AtomicBool,
    ) -> Result<Readout> {
        let client = self.service.client();
        let limits = client.properties();
        let n = ids.len();
        let (vocabulary, upload, retained) = match input {
            GatherWeight::Resident(page, rows) => (rows, 0, page.bytes()),
            GatherWeight::Streamed(packed) => (n, packed.len(), 0),
        };
        let len = n * width;
        let value_bytes = bytes(len, 4)?;
        // GGUF writes every status word. BF16 atomically ORs one zeroed word.
        let (x, y, status_bytes) = if codec.is_some() {
            (len.div_ceil(32), 1, value_bytes)
        } else {
            (width.div_ceil(32), n, 4)
        };
        let max = limits.hardware.max_cube_count;
        if x > max.0 as usize || y > max.1 as usize || max.2 == 0 {
            return Err(Error::Limit("HIP gather grid".into()));
        }
        let grid = CubeCount::Static(x as u32, y as u32, 1);
        let weights = checked_sum([upload, table.map_or(0, <[u8]>::len)])?;
        let scratch = checked_sum([size_of_val(ids), value_bytes, status_bytes])?;
        let largest = weights.max(scratch).max(retained);
        if largest > u32::MAX as usize || largest as u64 > limits.memory.max_page_size {
            return Err(Error::Limit("HIP gather index or page extent".into()));
        }
        let fresh = checked_sum([weights, scratch])?;
        // Only fresh bytes cross, twice for BF16 status (upload and read).
        // Include fixed metadata, host copies and runtime bounce through readout.
        let transfer = checked_sum([fresh, if codec.is_none() { 4 } else { 0 }])?;
        let host = self.staging(transfer)?;
        let values = self
            .with_weight_slot(weights, scratch, cancelled, async {
                let mut init = self.initialize(0, &host)?;
                let streamed;
                let weight = match input {
                    GatherWeight::Resident(lease, _) => lease,
                    GatherWeight::Streamed(packed) => {
                        streamed = init.upload_bytes(packed, BufferRole::ImmutableWeights)?;
                        &streamed
                    }
                };
                let book = table
                    .map(|t| init.upload_bytes(t, BufferRole::ImmutableWeights))
                    .transpose()?;
                let tokens = init.upload_bytes(u32::as_bytes(ids), BufferRole::Scratch)?;
                let result = init.allocate_empty(value_bytes, BufferRole::Scratch)?;
                let status = if codec.is_some() {
                    init.allocate_empty(status_bytes, BufferRole::Scratch)?
                } else {
                    init.upload_zeroed(status_bytes, BufferRole::Scratch)?
                };
                let reads = [weight, &tokens].into_iter().chain(book.iter());
                let writes = [&result, &status];
                let leases = reads.clone().chain(writes);
                // The first read is already initialized for retained pages.
                self.settle(init, leases.clone().skip(usize::from(retained != 0)))
                    .await?;
                active(cancelled)?;
                if !self.service.pairwise_disjoint_iter(leases.clone())? {
                    return Err(Error::State("HIP gather overlapping leases".into()));
                }
                for lease in leases {
                    BufferRange::new(&lease.handle())?.require_exact_len(lease.bytes())?;
                }
                let back = [
                    result.readback(0, value_bytes)?,
                    status.readback(0, status_bytes)?,
                ];
                let accesses = reads
                    .map(|l| (l.clone(), DeviceAccess::Read))
                    .chain(writes.into_iter().map(|l| (l.clone(), DeviceAccess::Write)))
                    .collect::<Vec<_>>();
                let flight = self.arm(0, &accesses, &host)?;
                // SAFETY: complete rows, IDs within the bound vocabulary and
                // disjoint full leases. BF16 pitch is even and unpadded.
                unsafe {
                    if let Some(codec) = codec {
                        // Codecs without a grid ignore this second read-only binding.
                        let book = book.as_ref().unwrap_or(weight);
                        embedding::gather_quantized::launch_unchecked(
                            client,
                            grid,
                            threads(),
                            arg(&weight.handle(), weight.bytes()),
                            arg(&book.handle(), book.bytes()),
                            arg(&tokens.handle(), n),
                            arg(&result.handle(), len),
                            arg(&status.handle(), len),
                            vocabulary,
                            width,
                            n,
                            codec,
                        );
                    } else {
                        bf16_projection::gather_prompt_rows::launch_unchecked(
                            client,
                            grid,
                            threads(),
                            arg(&weight.handle(), weight.bytes() / 4),
                            arg(&tokens.handle(), n),
                            arg(&result.handle(), len),
                            arg(&status.handle(), 1),
                            vocabulary,
                            width,
                            width,
                        );
                    }
                }
                physical::finish(flight, std::slice::from_ref(&result), &back, len, cancelled).await
            })
            .await?;
        Ok(Readout {
            values,
            _host: host,
        })
    }
}
