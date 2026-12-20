//! Request-major GGUF dots with word-per-code activations. The schedule
//! admits codecs separately; a kernel is not a provider capability.
use super::*;
use crate::source_accumulation::SourceAccumulation;
use cubecl::{client::Client, prelude::*};

pub(crate) struct Gemv {
    pub weights: BufferArg,
    pub scales: BufferArg,
    pub offsets: Option<BufferArg>,
    pub codes: BufferArg,
    pub output: BufferArg,
    pub blocks: usize,
    pub rows: usize,
}

impl Gemv {
    /// # Safety
    /// Validate the source, batch, shader index and buffer extents and device
    /// capabilities (including Int64/UInt64 for affine K). Retain every allocation
    /// through physical completion. No transfer or completion is implied.
    pub(crate) unsafe fn launch(
        self,
        client: &Client,
        kind: StoredTensorEncoding,
        batch: usize,
        mode: SourceAccumulation,
    ) -> Result<()> {
        use QuantScheme::*;
        use StoredTensorEncoding::Quantized;
        let Self {
            weights,
            scales,
            offsets,
            codes,
            output,
            blocks,
            rows,
        } = self;
        let outputs = rows
            .checked_mul(batch)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n != 0)
            .ok_or_else(|| Error::Limit("source GEMV output extent".into()))?;
        let grid = CubeCount::Static(outputs.div_ceil(32), 1, 1);
        let threads = CubeDim::new_1d(32);
        let wide = mode == SourceAccumulation::WideF64;
        // SAFETY: the validated codec selects the original dot and its exact operands.
        unsafe {
            match (kind, offsets) {
                (Quantized(Q4_0), None) => q4_0::source_q4_q8_gemv::launch_unchecked(
                    client, grid, threads, weights, scales, codes, output, blocks, rows, batch,
                    wide,
                ),
                (Quantized(Q4_1), Some(offsets)) => q4_1::q4_1_q8_1_gemv::launch_unchecked(
                    client, grid, threads, weights, scales, offsets, codes, output, blocks, rows,
                    batch, wide,
                ),
                (Quantized(Q8_0), None) => q8_0::q8_0_q8_0_gemv::launch_unchecked(
                    client, grid, threads, weights, scales, codes, output, blocks, rows, batch,
                    wide,
                ),
                (Quantized(Q6K), None) => q6_k::q6_k_q8_k_gemv::launch_unchecked(
                    client, grid, threads, weights, scales, codes, output, blocks, rows, batch,
                    wide,
                ),
                // Affine K keeps its exact integer-emulated FMA. There is
                // no NativeF32 diagnostic variant of this dot.
                (Quantized(scheme @ (Q4K | Q5K)), Some(offsets)) if wide => {
                    affine_k::affine_k_q8_k_gemv::launch_unchecked(
                        client,
                        grid,
                        threads,
                        weights,
                        scales,
                        offsets,
                        codes,
                        output,
                        blocks,
                        rows,
                        batch,
                        scheme == Q5K,
                    )
                }
                _ => {
                    return Err(Error::Unsupported(
                        "source GEMV codec, offsets or accumulation".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}
