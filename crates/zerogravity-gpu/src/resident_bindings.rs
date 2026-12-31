//! Fixed-capacity resident graph transport only; source math stays in qualified kernels.
use cubecl::prelude::*;

#[cube(launch_unchecked)]
pub(crate) fn write_token(output: &mut [u32], token: u32) {
    if ABSOLUTE_POS == 0usize {
        output[0] = token;
    }
}

#[cube(launch_unchecked)]
pub(crate) fn coefficient_input(
    alpha: &[u32],
    beta: &[u32],
    dt: &[u32],
    a: &[u32],
    output: &mut [u32],
    #[comptime] heads: usize,
) {
    let h = ABSOLUTE_POS;
    if h < heads {
        output[h * 4] = alpha[h];
        output[h * 4 + 1] = beta[h];
        output[h * 4 + 2] = dt[h];
        output[h * 4 + 3] = a[h];
    }
}

#[cube(launch_unchecked)]
pub(crate) fn coefficient_output(
    input: &[u32],
    packed: &mut [u32],
    softplus: &mut [u32],
    raw: &mut [u32],
    scale: f32,
    #[comptime] heads: usize,
) {
    let h = ABSOLUTE_POS;
    if h < heads {
        packed[h * 3] = input[h * 4 + 2];
        packed[h * 3 + 1] = input[h * 4 + 3];
        packed[h * 3 + 2] = u32::reinterpret(scale);
        softplus[h] = input[h * 4];
        raw[h] = input[h * 4 + 1];
    }
}

#[cube]
fn appended(
    previous: &[u32],
    current: &[u32],
    position: u32,
    i: usize,
    #[comptime] slab: usize,
) -> u32 {
    let token = i / slab;
    let mut word = 0u32;
    if token < position as usize {
        word = previous[i];
    } else if token == position as usize {
        word = current[i % slab];
    }
    word
}

/// Every private candidate cell is written, including the zero tail.
#[cube(launch_unchecked)]
pub(crate) fn append_kv(
    previous_k: &[u32],
    previous_v: &[u32],
    k: &[u32],
    v: &[u32],
    candidate_k: &mut [u32],
    candidate_v: &mut [u32],
    position: u32,
    #[comptime] slab: usize,
    #[comptime] capacity: usize,
) {
    let i = ABSOLUTE_POS;
    if i < slab * capacity {
        candidate_k[i] = appended(previous_k, k, position, i, slab);
        candidate_v[i] = appended(previous_v, v, position, i, slab);
    }
}

/// Full private initialization or two consecutive slabs in an already
/// initialized alternating bank. Every written word contributes to status.
#[cfg(any(feature = "hip-source", feature = "qualification"))]
#[cube(launch_unchecked)]
pub(crate) fn append_checked_kv(
    previous_k: &[u32],
    previous_v: &[u32],
    k: &[u32],
    v: &[u32],
    candidate_k: &mut [u32],
    candidate_v: &mut [u32],
    status: &[Atomic<u32>],
    position: u32,
    first: u32,
    #[comptime] slab: usize,
    #[comptime] tokens: usize,
) {
    if ABSOLUTE_POS < slab * tokens {
        let i = first as usize * slab + ABSOLUTE_POS;
        let key = appended(previous_k, k, position, i, slab);
        let value = appended(previous_v, v, position, i, slab);
        candidate_k[i] = key;
        candidate_v[i] = value;
        if (key & 0x7f800000u32) == 0x7f800000u32 || (value & 0x7f800000u32) == 0x7f800000u32 {
            status[0].fetch_or(crate::program_kernels::NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn masked_scores(
    input: &[u32],
    output: &mut [u32],
    valid: u32,
    #[comptime] heads: usize,
    #[comptime] capacity: usize,
) {
    let i = ABSOLUTE_POS;
    if i < heads * capacity {
        let mut bits = 0xff800000u32;
        if i % capacity < valid as usize {
            bits = input[heads * capacity + i];
        }
        output[i] = bits;
    }
}

/// Clamp inactive exponentials to canonical +0 before the original padded
/// reduction. Active exponents and all source arithmetic remain untouched.
#[cube(launch_unchecked)]
pub(crate) fn zero_future(
    values: &mut [u32],
    valid: u32,
    #[comptime] heads: usize,
    #[comptime] capacity: usize,
) {
    let i = ABSOLUTE_POS;
    if i < heads * capacity && i % capacity >= valid as usize {
        values[i] = 0u32;
    }
}

#[cube(launch_unchecked)]
pub(crate) fn masked_scores_rows(
    input: &[u32],
    output: &mut [u32],
    positions: &[u32],
    #[comptime] heads: usize,
    #[comptime] batch: usize,
    #[comptime] capacity: usize,
) {
    let i = ABSOLUTE_POS;
    if i < batch * heads * capacity {
        let row = i / (heads * capacity);
        let mut bits = 0xff800000u32;
        if i % capacity <= positions[row] as usize {
            bits = input[batch * heads * capacity + i];
        }
        output[i] = bits;
    }
}

#[cube(launch_unchecked)]
pub(crate) fn zero_future_rows(
    values: &mut [u32],
    positions: &[u32],
    #[comptime] heads: usize,
    #[comptime] batch: usize,
    #[comptime] capacity: usize,
) {
    let i = ABSOLUTE_POS;
    if i < batch * heads * capacity {
        let row = i / (heads * capacity);
        if i % capacity > positions[row] as usize {
            values[i] = 0u32;
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn certify_causal_rows(
    input: &[u32],
    status: &[Atomic<u32>],
    positions: &[u32],
    #[comptime] heads: usize,
    #[comptime] batch: usize,
    #[comptime] capacity: usize,
) {
    let i = ABSOLUTE_POS;
    if i < batch * heads * capacity {
        let row = i / (heads * capacity);
        if i % capacity <= positions[row] as usize && (input[i] & 0x7f800000u32) == 0x7f800000u32 {
            status[0].fetch_or(2u32);
        }
    }
}

/// Preserve each diagnostic status array and carry any refusal into the
/// attempt certificate consumed by downstream compact output selection.
#[cube(launch_unchecked)]
pub(crate) fn merge_status(input: &[u32], status: &[Atomic<u32>], #[comptime] count: usize) {
    let i = ABSOLUTE_POS;
    if i < count && input[i] != 0u32 {
        status[0].fetch_or(8u32);
    }
}

/// One pass over the aligned row diagnostics and FP32 output. Keep
/// quantization failures distinct from nonfinite result words.
#[cfg(all(feature = "hip-source", target_os = "linux"))]
#[cube(launch_unchecked)]
pub(crate) fn merge_packed_rows(
    flags: &[u32],
    values: &[u32],
    status: &[Atomic<u32>],
    #[comptime] count: usize,
) {
    let i = ABSOLUTE_POS;
    if i < count {
        if flags[i] != 0u32 {
            status[0].fetch_or(8u32);
        }
        if (values[i] & 0x7f800000u32) == 0x7f800000u32 {
            status[0].fetch_or(crate::program_kernels::NONFINITE_VALUE);
        }
    }
}

#[cube(launch_unchecked)]
pub(crate) fn certify_interval(
    input: &[u32],
    status: &[Atomic<u32>],
    low: f32,
    high: f32,
    #[comptime] count: usize,
) {
    let i = ABSOLUTE_POS;
    if i < count {
        let bits = input[i];
        let x = f32::reinterpret(bits);
        if (bits & 0x7f800000u32) == 0x7f800000u32 || x < low || x > high {
            status[0].fetch_or(crate::program_kernels::OUTSIDE_INTERVAL);
        }
    }
}

#[allow(clippy::collapsible_if)] // Keep the physical bounds guard before device memory access.
#[cube(launch_unchecked)]
pub(crate) fn certify_causal(
    input: &[u32],
    status: &[Atomic<u32>],
    valid: u32,
    #[comptime] heads: usize,
    #[comptime] capacity: usize,
) {
    let i = ABSOLUTE_POS;
    if i < heads * capacity && i % capacity < valid as usize {
        if (input[i] & 0x7f800000u32) == 0x7f800000u32 {
            status[0].fetch_or(2u32);
        }
    }
}
