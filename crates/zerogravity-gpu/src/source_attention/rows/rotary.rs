//! Packed Q/gate/K/V to normalized rotary Q/K and original gate rows.
//! Each workgroup owns one head of one real member; no root or state authority.
use crate::program_kernels::NONFINITE_VALUE;
use crate::source_arithmetic::{bf16, finite, mul_normal, neg, source_bf16};
use crate::source_rms::kernels::{normalized_store, row_inverse};
use crate::source_rotary::kernels::rotate_component;
use cubecl::prelude::*;

/// The caller prepares one trig row per member and binds exact original
/// activation extents. All source BF16 boundaries and ordered RMS reductions
/// are shared with the independent normalization and rotary operations.
#[allow(dead_code)] // Retained for head-local consumers.
#[cube(launch_unchecked)]
pub(crate) fn packed_qk_rotary(
    packed: &[f32],
    gamma_q: &[f32],
    gamma_k: &[f32],
    trig: &[f32],
    zero: &[f32],
    query: &mut [f32],
    key: &mut [f32],
    gate: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] width: usize,
    #[comptime] qh: usize,
    #[comptime] kh: usize,
    #[comptime] half: usize,
) {
    let head = usize::cast_from(CUBE_POS_X);
    let row = usize::cast_from(CUBE_POS_Y);
    let lane = usize::cast_from(UNIT_POS);
    let threads = usize::cast_from(CUBE_DIM_X);
    let base = row * 2usize * (qh + kh) * width;
    let is_query = head < qh;
    let raw = if is_query {
        base + head * 2usize * width
    } else {
        base + (qh + head) * width
    };
    let mut squares = Shared::<[f32]>::new_slice(width);
    for j in range_stepped(lane, width, threads) {
        let x = packed[raw + j];
        let square = mul_normal(x, x);
        squares[j] = square;
        if !source_bf16(x) || !finite(square) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
        if is_query {
            gate[(row * qh + head) * width + j] = packed[raw + width + j];
        }
    }
    let inv = row_inverse(&mut squares, status, zero[0], width);
    // Do not overwrite the inverse in squares[0] while peers consume it.
    let mut norm = Shared::<[f32]>::new_slice(width);
    for j in range_stepped(lane, width, threads) {
        norm[j] = if is_query {
            normalized_store(packed[raw + j], inv, gamma_q, j, status, 2u32, true)
        } else {
            normalized_store(packed[raw + j], inv, gamma_k, j, status, 2u32, true)
        };
    }
    sync_cube();
    for j in range_stepped(lane, width, threads) {
        let a = norm[j];
        let mut y = a;
        if j < 2usize * half {
            let pair = j % half;
            let t = (row * half + pair) * 2usize;
            let sin = bf16(trig[t]);
            let cos = bf16(trig[t + 1usize]);
            let b = if j < half {
                norm[j + half]
            } else {
                norm[j - half]
            };
            y = rotate_component(a, if j < half { neg(b) } else { b }, cos, sin);
            if !source_bf16(b) || !finite(y) {
                status[0].fetch_or(NONFINITE_VALUE);
            }
        }
        if !source_bf16(a) {
            status[0].fetch_or(NONFINITE_VALUE);
        }
        if is_query {
            query[(row * qh + head) * width + j] = y;
        } else {
            key[(row * kh + head - qh) * width + j] = y;
        }
    }
}
