//! Explicit numerical implementations; selection never grants model eligibility.

pub mod haswell_bulk_f32;
pub mod torch_cpu;
pub mod zen_blas_q8_f32;

/// Same 4, 2, 1 lane reduction as the shared AVX2 sum.
#[inline]
pub(crate) fn sum8(v: [f32; 8]) -> f32 {
    ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]))
}
