//! The inspected rocBLAS TRTRI joins two diagonal blocks with a pair of
//! SGEMMs *per matrix*. Keep the two products, batching independent matrices.
use super::{PANEL_LD, RocBlasUnitLowerSolve, Trtri, UNIT, UPPER, checked};
use crate::rocblas::SgemmBatched;
use cubecl_core::server::ServerError;
use cubecl_hip_sys::{hipMemset2DAsync, hipStream_t};
use std::ffi::c_void;

// rocBLAS 7.2.4 rocblas_trtri_diagonal_kernel inverts two 16-wide tiles.
pub(super) const BLOCK: i32 = 32;

/// Caller proved original exact views, zeroed the full factor, and bound the
/// stream/workspace. In 7.2.4 neither the two-tile STRTRI nor SGEMM needs
/// extra vendor workspace (sgemm_strided_batched reports zero in size query).
pub(super) unsafe fn invert(
    trtri: Trtri,
    gemm: SgemmBatched,
    handle: *mut c_void,
    stream: hipStream_t,
    op: RocBlasUnitLowerSolve,
    a: *const f32,
    f: *mut f32,
) -> Result<(), ServerError> {
    let n = op.order;
    let sa = i64::from(n) * i64::from(n);
    let sf = i64::from(op.panel_elements());
    // Column-major upper triangular view of the row-major lower matrix.
    unsafe {
        let f22 = f.wrapping_add((BLOCK * (PANEL_LD + 1)) as usize);
        for (diag, inv) in [(a, f), (a.wrapping_add((BLOCK * (n + 1)) as usize), f22)] {
            checked(
                trtri(
                    handle, UPPER, UNIT, BLOCK, diag, n, sa, inv, PANEL_LD, sf, op.batches,
                ),
                "strtri diagonal blocks",
            )?;
        }
        // F12 = -F11 * (A12 * F22). T occupies padding rows n..n+BLOCK
        // in the first BLOCK columns of each factor, disjoint from F11/F22.
        let tmp = f.wrapping_add(n as usize);
        let product = |alpha, left, lda, stride, right, out| {
            checked(
                gemm(
                    handle, 111, 111, BLOCK, BLOCK, BLOCK, &alpha, left, lda, stride, right,
                    PANEL_LD, sf, &0.0, out, PANEL_LD, sf, op.batches,
                ),
                "sgemm triangular off-diagonal blocks",
            )
        };
        product(1.0, a.wrapping_add((BLOCK * n) as usize), n, sa, f22, tmp)?;
        product(
            -1.0,
            f.cast_const(),
            PANEL_LD,
            sf,
            tmp,
            f.wrapping_add((BLOCK * PANEL_LD) as usize),
        )?;
        // Restore the complete packed panel, including the unused columns.
        crate::compute::status::checked(
            "hipMemset2DAsync(rocBLAS packed panel padding)",
            hipMemset2DAsync(
                tmp.cast(),
                PANEL_LD as usize * size_of::<f32>(),
                0,
                BLOCK as usize * size_of::<f32>(),
                n as usize * op.batches as usize,
                stream,
            ),
        )?;
    }
    Ok(())
}
