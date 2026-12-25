//! Explicit numerical implementations; selection never grants model eligibility.

use crate::{Error, Result};
use rayon::prelude::*;
use std::mem::MaybeUninit;
use zerogravity_core::numerics::ActivationPrecision;

pub mod haswell_bulk_f32;
pub mod torch_cpu;
pub mod zen_blas_q8_f32;

/// Append to an admitted private buffer. Check and copy the same cache-sized
/// spans together; no partially written bytes are exposed on failure.
pub fn append_validated_le(
    dst: &mut Vec<u8>,
    values: &[f32],
    precision: ActivationPrecision,
) -> Result<()> {
    let bytes = std::mem::size_of_val(values);
    if bytes > dst.capacity() - dst.len() {
        return Err(Error::Limit("activation copy exceeds destination".into()));
    }
    let copy = |(out, input): (&mut [MaybeUninit<u8>], &[f32])| -> Result<()> {
        precision.validate_values(input)?;
        #[cfg(target_endian = "little")]
        {
            // SAFETY: initialized F32 words have no padding. Copy their native LE bytes.
            let raw = unsafe {
                std::slice::from_raw_parts(
                    input.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(input),
                )
            };
            out.write_copy_of_slice(raw);
        }
        #[cfg(target_endian = "big")]
        for (word, value) in out.chunks_exact_mut(4).zip(input) {
            word.write_copy_of_slice(&value.to_le_bytes());
        }
        Ok(())
    };
    if values.is_empty() {
        return Ok(());
    }
    // Contiguous stripes as in GGML's same-type dup, on the caller's pool.
    const WORDS: usize = 16 * 1024;
    let out = &mut dst.spare_capacity_mut()[..bytes];
    if bytes >= 1024 * 1024 && crate::runtime::current_workers() > 1 {
        out.par_chunks_mut(4 * WORDS)
            .zip_eq(values.par_chunks(WORDS))
            .try_for_each(copy)?;
    } else {
        copy((out, values))?;
    }
    // SAFETY: every byte in the exact spare extent was initialized above.
    unsafe { dst.set_len(dst.len() + bytes) };
    Ok(())
}

/// Same 4, 2, 1 lane reduction as the shared AVX2 sum.
#[inline]
pub(crate) fn sum8(v: [f32; 8]) -> f32 {
    ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]))
}
