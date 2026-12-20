//! One launch ABI for the portable GGUF dots. Host-prepared and device-coded
//! inputs have the same word-per-code layout, not the native packed layout.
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
    /// The caller must validate the source encoding, single input row,
    /// buffer extents and device capabilities, and retain every allocation
    /// through physical completion. No transfer or completion is implied.
    pub(crate) unsafe fn launch(
        self,
        client: &Client,
        kind: StoredTensorEncoding,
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
        let grid = CubeCount::Static((rows as u32).div_ceil(32), 1, 1);
        let threads = CubeDim::new_1d(32);
        let wide = mode == SourceAccumulation::WideF64;
        // SAFETY: the validated codec selects the original dot and its exact operands.
        unsafe {
            match (kind, offsets) {
                (Quantized(Q4_0), None) => q4_0::source_q4_q8_gemv::launch_unchecked(
                    client, grid, threads, weights, scales, codes, output, blocks, rows, wide,
                ),
                (Quantized(Q4_1), Some(offsets)) => q4_1::q4_1_q8_1_gemv::launch_unchecked(
                    client, grid, threads, weights, scales, offsets, codes, output, blocks, rows,
                    wide,
                ),
                (Quantized(Q8_0), None) => q8_0::q8_0_q8_0_gemv::launch_unchecked(
                    client, grid, threads, weights, scales, codes, output, blocks, rows, wide,
                ),
                (Quantized(Q6K), None) => q6_k::q6_k_q8_k_gemv::launch_unchecked(
                    client, grid, threads, weights, scales, codes, output, blocks, rows, wide,
                ),
                _ => {
                    return Err(Error::Unsupported(
                        "portable source GEMV codec or offsets".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}
