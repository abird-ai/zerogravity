//! Pointer-array BF16 projection on the inspected stock gfx1151 TN route.
use super::*;

// rocblas_gemm_batched_ex: device pointer tables (C ABI void*), NOT
// strided-batched operands. batch_count precedes compute_type.
pub(super) type GemmBatchedEx = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    c_int,
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    i32,
    u32,
) -> c_int;

pub(super) fn load(provider: &Provider) -> Option<GemmBatchedEx> {
    // Independent of ordinary stock BBS placement. Do not probe or enable
    // alternate backends (nor extra check-numerics kernels) on this path.
    if ["ROCBLAS_USE_HIPBLASLT_BATCHED", "ROCBLAS_CHECK_NUMERICS"]
        .iter()
        .any(|k| std::env::var_os(k).is_some_and(|v| v != "0"))
        || size_of::<usize>() != 8
    {
        return None;
    }
    let library = provider.library.as_ref()?;
    let pair = unsafe {
        *library
            .get::<GemmBatchedEx>(b"rocblas_gemm_batched_ex\0")
            .ok()?
    };
    factored::inspected_build(&[provider.api.gemm as usize, pair as usize]).then_some(pair)
}

impl RocBlasGemm {
    /// Per-view bytes, including each complete physical weight pitch. The
    /// inspected BF16 TN default bypasses GEMV even at N=1 (transB=none).
    /// No projection-role or model-shape whitelist.
    pub fn pair_extents(self) -> Result<[usize; 7], ServerError> {
        self.pair_extents_with_workspace(ROCBLAS_WORKSPACE_BYTES)
    }
    pub fn pair_extents_with_workspace(
        self,
        workspace_bytes: usize,
    ) -> Result<[usize; 7], ServerError> {
        if !self.bf16 || self.batches != 1 || self.rows <= 1 || self.solution.is_some() {
            return Err(failure(
                "rocBLAS pair requires a stock BF16 TN matrix projection",
            ));
        }
        // Stock twins use 32-bit byte offsets for 128-wide buffer loads/stores.
        // Require 128 * sizeof(BF16) * LD < 2^32 for A, B, C and D;
        // the complete allocation fitting in memory does not imply this bound.
        if self.weight_pitch.max(self.columns).max(self.rows) >= 1 << 24 {
            return Err(failure("rocBLAS pair exceeds stock TN buffer offset bound"));
        }
        let [w, x, y, workspace] = self.extents_with_workspace(workspace_bytes)?;
        Ok([x, w, w, y, y, 6 * size_of::<u64>(), workspace])
    }
}

impl Api {
    /// Safety: the scope has resolved and range-checked ALL seven bindings;
    /// the ordered producer stored their exact addresses as W0,W1,X,X,Y0,Y1.
    pub(crate) unsafe fn enqueue_pair(
        self,
        handle: usize,
        stream: cubecl_hip_sys::hipStream_t,
        op: RocBlasGemm,
        [_, _, _, _, _, tables, workspace]: [*mut c_void; 7],
    ) -> Result<(), ServerError> {
        let pair = self
            .pair
            .ok_or_else(|| failure("rocBLAS pair not prepared"))?;
        let handle = handle as *mut c_void;
        let (alpha, beta) = (1.0f32, 0.0f32);
        let a = tables;
        let b = tables.wrapping_byte_add(2 * size_of::<u64>());
        let cd = tables.wrapping_byte_add(4 * size_of::<u64>());
        unsafe {
            self.bind(handle, stream, workspace)?;
            checked(
                pair(
                    handle,
                    112,
                    111,
                    op.rows,
                    op.requests,
                    op.columns,
                    (&alpha as *const f32).cast(),
                    a,
                    168,
                    op.weight_pitch,
                    b,
                    168,
                    op.columns,
                    (&beta as *const f32).cast(),
                    cd,
                    168,
                    op.rows,
                    cd,
                    168,
                    op.rows,
                    2,
                    151,
                    0,
                    0,
                    0,
                ),
                "gemm_batched_ex",
            )
        }
    }
}
