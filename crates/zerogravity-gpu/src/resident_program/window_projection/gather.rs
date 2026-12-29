//! Decode only the issuer's packed unique rows. The caller owns the host
//! input, private output and permutation back to request order.
use super::*;
use crate::{
    embedding::{self, EmbeddingCodec, EmbeddingLayout},
    resident_program::{BufferRange, bf16_projection, bytes, checked_sum},
};
use cubecl::prelude::CubeCount;
use futures_lite::future::block_on;
use zerogravity_artifacts::source_weights::VerifiedGather;

const MAX_ROWS: usize = 64;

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
        if width == 0 || output.is_empty() || !output.len().is_multiple_of(width) {
            return Err(Error::Malformed("HIP gather output geometry".into()));
        }
        let rows = output.len() / width;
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
        if stride.checked_mul(rows) != Some(batch.packed().len()) {
            return Err(Error::Malformed("HIP gather packed extent".into()));
        }

        // Both the local vocabulary and the batch are specialization keys.
        // Only seven widths, with no padding or absolute source row IDs.
        let mut first = 0;
        while first < rows {
            active(cancelled)?;
            let n = 1usize << (rows - first).min(MAX_ROWS).ilog2();
            let end = first + n;
            let read = block_on(self.gather_tile(&batch, first..end, stride, codec, cancelled))?;
            read.copy_to(&mut output[first * width..end * width]);
            first = end;
        }
        active(cancelled)
    }

    async fn gather_tile(
        &self,
        batch: &VerifiedGather<'_>,
        rows: Range<usize>,
        stride: usize,
        codec: Option<EmbeddingCodec>,
        cancelled: &AtomicBool,
    ) -> Result<Readout> {
        let client = self.service.client();
        let limits = client.properties();
        let width = batch.columns();
        let n = rows.len();
        let packed = &batch.packed()[rows.start * stride..rows.end * stride];
        let table = embedding::codebook(batch.kind()).map(i8::as_bytes);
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
        let weights = checked_sum([packed.len(), table.map_or(0, <[u8]>::len)])?;
        let scratch = checked_sum([n * 4, value_bytes, status_bytes])?;
        let largest = weights.max(scratch);
        if largest > u32::MAX as usize || largest as u64 > limits.memory.max_page_size {
            return Err(Error::Limit("HIP gather index or page extent".into()));
        }
        let fresh = checked_sum([weights, scratch])?;
        // Each device byte crosses once except BF16 status (upload and read).
        // Include fixed metadata, host copies and runtime bounce through readout.
        let transfer = checked_sum([fresh, if codec.is_none() { 4 } else { 0 }])?;
        let staging = checked_sum([16384, bytes(transfer, 4)?])?;
        let host = Arc::new(self.source.reserve_transfer_workspace(staging)?);
        let requests = [
            AllocationRequest {
                kind: AllocationClass::ImmutableWeights,
                bytes: weights as u64,
            },
            AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: scratch as u64,
            },
        ];
        let values = self
            .with_slot(&requests, fresh, Some(cancelled), async {
                let ids: [u32; MAX_ROWS] = std::array::from_fn(|i| i as u32);
                let mut init = self.initialize(0, &host)?;
                let weight = init.upload_bytes(packed, BufferRole::ImmutableWeights)?;
                let book = table
                    .map(|t| init.upload_bytes(t, BufferRole::ImmutableWeights))
                    .transpose()?;
                let tokens = init.upload_bytes(u32::as_bytes(&ids[..n]), BufferRole::Scratch)?;
                let result = init.allocate_empty(value_bytes, BufferRole::Scratch)?;
                let status = if codec.is_some() {
                    init.allocate_empty(status_bytes, BufferRole::Scratch)?
                } else {
                    init.upload_zeroed(status_bytes, BufferRole::Scratch)?
                };
                let reads = [&weight, &tokens].into_iter().chain(book.iter());
                let writes = [&result, &status];
                let leases = reads.clone().chain(writes);
                self.settle(init, leases.clone()).await?;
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
                // SAFETY: exact complete rows, local IDs 0..n and disjoint full
                // leases on this flight. BF16 pitch is even and unpadded.
                unsafe {
                    if let Some(codec) = codec {
                        // Codecs without a grid ignore this second read-only binding.
                        let book = book.as_ref().unwrap_or(&weight);
                        embedding::gather_quantized::launch_unchecked(
                            client,
                            grid,
                            threads(),
                            arg(&weight.handle(), packed.len()),
                            arg(&book.handle(), book.bytes()),
                            arg(&tokens.handle(), n),
                            arg(&result.handle(), len),
                            arg(&status.handle(), len),
                            n,
                            width,
                            n,
                            codec,
                        );
                    } else {
                        bf16_projection::gather_prompt_rows::launch_unchecked(
                            client,
                            grid,
                            threads(),
                            arg(&weight.handle(), len / 2),
                            arg(&tokens.handle(), n),
                            arg(&result.handle(), len),
                            arg(&status.handle(), 1),
                            n,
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
