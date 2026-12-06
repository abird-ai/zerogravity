//! Sequence indices must be expansion-time constants. Branch only at private
//! memory operations, so I/O analysis sees every real binding and member zero
//! is never read speculatively. Singleton callers use empty tails.
use cubecl::prelude::*;

#[cube]
pub(crate) fn private_load(
    first: &[f32],
    more: &Sequence<Box<[f32]>>,
    member: usize,
    at: usize,
) -> f32 {
    let mut x = 0.0f32;
    if member == 0usize {
        x = first[at];
    }
    #[unroll]
    for b in 0..more.len() {
        if member == b + 1usize {
            x = more[b][at];
        }
    }
    x
}

#[cube]
pub(crate) fn private_store(
    first: &mut [f32],
    more: &mut Sequence<Box<[f32]>>,
    member: usize,
    at: usize,
    y: f32,
) {
    if member == 0usize {
        first[at] = y;
    }
    #[unroll]
    for b in 0..more.len() {
        if member == b + 1usize {
            let dst = &mut more[b];
            dst[at] = y;
        }
    }
}
