//! Native GEMM API, independent of source/model semantics.
//! The server owns the handle; the caller owns the original physical envelope.
use crate::prepared_native::failure;
use cubecl_core::server::ServerError;
use libloading::Library;
use std::ffi::{c_int, c_void};

mod factored;
mod full_k;
mod pair;

/// Default scratch for the existing text route; not a provider limit.
pub const ROCBLAS_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

pub fn rocblas_factored_metadata_bytes(geometries: usize) -> Result<usize, ServerError> {
    geometries
        .checked_mul(size_of::<RocBlasUnitLowerSolve>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| failure("rocBLAS factored table extent"))
}
/// Probe the same SONAME used by the provider, without creating a handle.
pub fn is_rocblas_available() -> bool {
    Provider::open().is_ok()
}

pub fn rocblas_loader_error() -> Option<String> {
    Provider::open().err().map(|error| format!("{error:?}"))
}
/// Uninitialized provider whose actual GEMM entry belongs to the inspected
/// 7.2.4 build. Consumed by the original actor, never reopened by name.
/// This checks the library side only; the caller qualifies the gfx1151 device.
pub struct StockBbsProvider(pub(crate) Provider, bool);

impl StockBbsProvider {
    pub fn detect() -> Option<Self> {
        use std::env::var_os;
        // Only the original non-batched Tensile selection. Both path variables
        // distinguish unset from set; "0" is a path, or a real solution index.
        let changed = |key: &str, default: &str| var_os(key).is_some_and(|v| v != default);
        if var_os("ROCBLAS_TENSILE_LIBPATH").is_some()
            || var_os("ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH").is_some()
            || changed("TENSILE_SOLUTION_INDEX", "-1")
            || changed("TENSILE_METRIC", "")
            || [
                "ROCBLAS_USE_HIPBLASLT", // 0 explicitly selects Tensile
                "TENSILE_EXPERIMENTAL_SELECTION",
                "TENSILE_TAM_SELECTION_ENABLE",
                "TENSILE_NAIVE_SEARCH",
                "TENSILE_DB2", // skip-kernel-launch flags, not logging
            ]
            .iter()
            .any(|key| changed(key, "0"))
        {
            return None;
        }
        let cold = full_k::unloaded();
        let provider = Provider::open().ok()?;
        factored::inspected_build(&[provider.api.gemm as usize]).then_some(Self(provider, cold))
    }

    /// The exact unstaggered full-K selection contract on the inspected
    /// gfx1151 runtime closure. Already-loaded/unknown providers stay stock.
    pub fn supports_full_k_projection(&self) -> bool {
        self.1 && full_k::projections(&self.0).is_some()
    }

    /// Cold opt-in to explicit BF16 solutions on the inspected stock closure.
    /// Retains the same provider/actor; unknown catalogue identities refuse.
    #[must_use]
    pub fn prepare_ordered_bf16_projections(&mut self) -> bool {
        let catalogue = self.1.then(|| full_k::projections(&self.0)).flatten();
        self.0.api.ordered_bf16_projections = catalogue;
        catalogue.is_some()
    }

    /// Original FP32 strided-batched selection closure for ordered small products.
    pub fn supports_ordered_f32_products(&self) -> bool {
        self.1 && full_k::matches_f32_products(&self.0)
    }

    /// Cold opt-in on this exact library, before attaching it to the actor.
    /// `false` leaves ordinary GEMM available. The caller must separately
    /// qualify the actual gfx1151 device and prepare the table producer.
    #[must_use]
    pub fn prepare_projection_pair(&mut self) -> bool {
        self.0.api.pair = pair::load(&self.0);
        self.0.api.pair.is_some()
    }
}

fn open_library() -> Result<Library, ServerError> {
    use zerogravity_platform::{LibraryFamily, library_candidates};
    let mut errors = Vec::new();
    for path in library_candidates(LibraryFamily::Hip, &["librocblas.so.5"]) {
        // SAFETY: use the selected provider's published SONAME; the original
        // owner retains the handle before invoking any of its symbols.
        match unsafe { Library::new(&path) } {
            Ok(library) => return Ok(library),
            Err(error) => errors.push(format!("{}: {error}", path.display())),
        }
    }
    Err(failure(format!("rocBLAS library: {}", errors.join("; "))))
}

/// Row-major dense matrix product. The backend performs the transposed
/// column-major operation without copying either input.
#[derive(Clone, Copy, Debug)]
pub struct RocBlasGemm {
    rows: i32,         // output columns
    columns: i32,      // inner
    weight_pitch: i32, // physical BF16 row stride, not the reduction dimension
    requests: i32,     // output rows
    batches: i32,
    transpose_left: bool,
    transpose_right: bool,
    bf16: bool,
    solution: Option<full_k::Solution>,
}
impl RocBlasGemm {
    fn dim(n: usize) -> Result<i32, ServerError> {
        i32::try_from(n)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| failure("rocBLAS positive i32 matrix geometry"))
    }
    /// BF16 X[requests,K] * W[rows,K]^T, with packed BF16 output.
    pub fn new(rows: usize, columns: usize, requests: usize) -> Result<Self, ServerError> {
        Self::bf16_strided(rows, columns, requests, columns)
    }
    /// Identical TN GEMM; the complete weight allocation has `rows` full pitches.
    pub fn bf16_strided(
        rows: usize,
        columns: usize,
        requests: usize,
        pitch: usize,
    ) -> Result<Self, ServerError> {
        if pitch < columns {
            return Err(failure("rocBLAS overlapping BF16 weight rows"));
        }
        let op = Self {
            rows: Self::dim(rows)?,
            columns: Self::dim(columns)?,
            weight_pitch: Self::dim(pitch)?,
            requests: Self::dim(requests)?,
            batches: 1,
            transpose_left: false,
            transpose_right: true,
            bf16: true,
            solution: None,
        };
        op.extents()?;
        Ok(op)
    }
    /// Contiguous independent row-major F32 products, no broadcast or padding.
    pub fn f32_batched(
        m: usize,
        n: usize,
        k: usize,
        batches: usize,
        transpose_left: bool,
        transpose_right: bool,
    ) -> Result<Self, ServerError> {
        let op = Self {
            rows: Self::dim(n)?,
            columns: Self::dim(k)?,
            weight_pitch: Self::dim(k)?,
            requests: Self::dim(m)?,
            batches: Self::dim(batches)?,
            transpose_left,
            transpose_right,
            bf16: false,
            solution: None,
        };
        op.extents()?;
        Ok(op)
    }
    /// Exact larger-region replacement for the original 64-row stock partition.
    /// Requires the prepared ordered BF16 provider capability.
    /// None means use the original row partition, not another solution.
    pub fn reference64_region(mut self) -> Option<Self> {
        self.solution = Some(full_k::reference64_solution(self)?);
        Some(self)
    }

    /// Alternate solution preserving the stock whole-product reduction.
    /// Independent of the reference64 contract; requires the prepared capability.
    pub fn stock_prefill_equivalent(mut self) -> Option<Self> {
        self.solution = Some(full_k::stock_prefill_solution(self)?);
        Some(self)
    }

    pub(crate) fn element_bytes(self) -> usize {
        if self.bf16 { 2 } else { 4 }
    }
    /// Binding order: right, left, output, workspace.
    pub fn extents(self) -> Result<[usize; 4], ServerError> {
        self.extents_with_workspace(ROCBLAS_WORKSPACE_BYTES)
    }
    pub fn extents_with_workspace(self, workspace_bytes: usize) -> Result<[usize; 4], ServerError> {
        let extent = |a: i32, b: i32| {
            (a as usize)
                .checked_mul(b as usize)
                .and_then(|n| n.checked_mul(self.batches as usize))
                .and_then(|n| n.checked_mul(self.element_bytes()))
                .ok_or_else(|| failure("rocBLAS matrix extent"))
        };
        Ok([
            extent(self.rows, self.weight_pitch)?,
            extent(self.requests, self.columns)?,
            extent(self.requests, self.rows)?,
            workspace_bytes,
        ])
    }
}

/// Compact row-major FP32 L*X=B, unit lower, independent batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RocBlasUnitLowerSolve {
    order: i32,
    rhs_columns: i32,
    batches: i32,
}
impl RocBlasUnitLowerSolve {
    pub fn new(order: usize, rhs_columns: usize, batches: usize) -> Result<Self, ServerError> {
        let op = Self {
            order: RocBlasGemm::dim(order)?,
            rhs_columns: RocBlasGemm::dim(rhs_columns)?,
            batches: RocBlasGemm::dim(batches)?,
        };
        op.extents()?;
        Ok(op)
    }
    pub fn extents(self) -> Result<[usize; 3], ServerError> {
        self.extents_with_workspace(ROCBLAS_WORKSPACE_BYTES)
    }
    pub fn extents_with_workspace(self, workspace_bytes: usize) -> Result<[usize; 3], ServerError> {
        let extent = |a: i32, b: i32| {
            (a as usize)
                .checked_mul(b as usize)
                .and_then(|n| n.checked_mul(self.batches as usize))
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| failure("rocBLAS solve extent"))
        };
        Ok([
            extent(self.order, self.order)?,
            extent(self.order, self.rhs_columns)?,
            workspace_bytes,
        ])
    }
}

/// Optimal exclusive scratch for the exact attached solve ABI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RocBlasSolveWorkspace {
    pub direct_bytes: usize,
    /// None when the single-panel supplied-inverse route is unavailable.
    pub factored_bytes: Option<usize>,
}

type Create = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type Destroy = unsafe extern "C" fn(*mut c_void) -> c_int;
type SetStream = unsafe extern "C" fn(*mut c_void, cubecl_hip_sys::hipStream_t) -> c_int;
type SetWorkspace = unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> c_int;
type SetPointerMode = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type Gemm = unsafe extern "C" fn(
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
    u32,
) -> c_int;

type SgemmBatched = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    c_int,
    i64,
    *const f32,
    c_int,
    i64,
    *const f32,
    *mut f32,
    c_int,
    i64,
    c_int,
) -> c_int;

type StrsmBatched = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    c_int,
    i64,
    *mut f32,
    c_int,
    i64,
    c_int,
) -> c_int;

#[derive(Clone, Copy)]
pub(crate) struct Api {
    destroy: Destroy,
    stream: SetStream,
    workspace: SetWorkspace,
    pub(crate) workspace_bytes: usize,
    gemm: Gemm,
    ordered_bf16_projections: Option<full_k::Catalogue>,
    pair: Option<pair::GemmBatchedEx>,
    sgemm_batched: SgemmBatched,
    strsm_batched: StrsmBatched,
}
fn checked(status: c_int, name: &'static str) -> Result<(), ServerError> {
    if status == 0 {
        Ok(())
    } else {
        Err(failure(format!("rocBLAS {name}: {status}")))
    }
}

pub(crate) struct Provider {
    library: Option<Library>,
    pub handle: usize,
    pub api: Api,
    create: Create,
    unresolved: bool,
    pointer_mode: SetPointerMode,
    factored: Option<factored::FactoredApi>,
    // Exact caller-planned cold table, separately host-admitted.
    factored_geometries: Vec<RocBlasUnitLowerSolve>,
    _factored_storage: Option<crate::prepared_native::NativeRetention>,
}
impl std::fmt::Debug for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RocBlasProvider")
            .field("live", &(self.handle != 0))
            .finish()
    }
}
impl Provider {
    pub(crate) fn open() -> Result<Self, ServerError> {
        // SAFETY: symbols have the published rocBLAS C ABI; retain the library
        // until the original actor has actually destroyed the handle.
        let library = open_library()?;
        fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, ServerError> {
            unsafe { library.get::<T>(name) }
                .map(|s| *s)
                .map_err(|e| failure(format!("rocBLAS symbol: {e}")))
        }
        let api = Api {
            destroy: symbol(&library, b"rocblas_destroy_handle\0")?,
            stream: symbol(&library, b"rocblas_set_stream\0")?,
            workspace: symbol(&library, b"rocblas_set_workspace\0")?,
            workspace_bytes: ROCBLAS_WORKSPACE_BYTES,
            gemm: symbol(&library, b"rocblas_gemm_ex\0")?,
            ordered_bf16_projections: None,
            pair: None,
            sgemm_batched: symbol(&library, b"rocblas_sgemm_strided_batched\0")?,
            strsm_batched: symbol(&library, b"rocblas_strsm_strided_batched\0")?,
        };
        let create = symbol(&library, b"rocblas_create_handle\0")?;
        let pointer_mode = symbol(&library, b"rocblas_set_pointer_mode\0")?;
        let factored = factored::FactoredApi::load(&library);
        Ok(Self {
            library: Some(library),
            factored,
            factored_geometries: Vec::new(),
            _factored_storage: None,
            handle: 0,
            api,
            create,
            pointer_mode,
            unresolved: false,
        })
    }
    pub(crate) fn configure(
        &mut self,
        workspace_bytes: usize,
        factored_capacity: usize,
        admission: &dyn crate::prepared_native::HipNativeAdmission,
    ) -> Result<(), ServerError> {
        if workspace_bytes == 0
            || !workspace_bytes.is_multiple_of(256)
            || workspace_bytes > isize::MAX as usize
        {
            return Err(failure("rocBLAS admitted workspace extent"));
        }
        self.api.workspace_bytes = workspace_bytes;
        if self.factored.is_some() && factored_capacity != 0 {
            let bytes = rocblas_factored_metadata_bytes(factored_capacity)?;
            let owner = admission.reserve_rocblas_metadata(bytes)?;
            self.factored_geometries
                .try_reserve_exact(factored_capacity)
                .map_err(|_| failure("rocBLAS factored table allocation"))?;
            if self.factored_geometries.capacity() != factored_capacity {
                return Err(failure("rocBLAS factored table allocation extent"));
            }
            self._factored_storage = Some(owner);
        }
        Ok(())
    }

    pub(crate) fn initialize(&mut self) -> Result<(), ServerError> {
        self.unresolved = true;
        let mut handle = std::ptr::null_mut();
        let status = unsafe { (self.create)(&mut handle) };
        self.handle = handle as usize;
        checked(status, "create handle")?;
        if self.handle == 0 {
            return Err(failure("rocBLAS null handle"));
        }
        checked(
            unsafe { (self.pointer_mode)(handle, 0) },
            "host scalar mode",
        )
    }
    /// The original actor has synchronized its actual streams before this.
    pub(crate) fn retire(&mut self) -> Result<(), ServerError> {
        if self.handle == 0 {
            return Err(failure("rocBLAS unresolved handle"));
        }
        checked(
            unsafe { (self.api.destroy)(self.handle as *mut c_void) },
            "destroy handle",
        )?;
        self.handle = 0;
        self.unresolved = false;
        Ok(())
    }
}
impl Drop for Provider {
    fn drop(&mut self) {
        if self.unresolved {
            // An unresolved provider cannot unload its code while work may use it.
            if let Some(lib) = self.library.take() {
                std::mem::forget(lib);
            }
        }
    }
}
impl Api {
    unsafe fn bind(
        self,
        handle: *mut c_void,
        stream: cubecl_hip_sys::hipStream_t,
        workspace: *mut c_void,
    ) -> Result<(), ServerError> {
        unsafe {
            checked((self.stream)(handle, stream), "original stream")?;
            checked(
                (self.workspace)(handle, workspace, self.workspace_bytes),
                "original workspace",
            )
        }
    }

    /// Native contiguous products; alpha1 beta0.
    pub(crate) unsafe fn enqueue(
        self,
        handle: usize,
        stream: cubecl_hip_sys::hipStream_t,
        op: RocBlasGemm,
        ptrs: [*mut c_void; 4],
    ) -> Result<(), ServerError> {
        let handle = handle as *mut c_void;
        let [weights, input, output, workspace] = ptrs;
        let (alpha, beta) = (1.0f32, 0.0f32);
        let index = match (op.solution, self.ordered_bf16_projections) {
            (None, _) => 0,
            (Some(solution), Some(catalogue)) => catalogue.index(solution),
            (Some(_), None) => return Err(failure("rocBLAS ordered BF16 projection not admitted")),
        };
        unsafe {
            self.bind(handle, stream, workspace)?;
            if op.bf16 {
                checked(
                    (self.gemm)(
                        handle,
                        112,
                        111,
                        op.rows,
                        op.requests,
                        op.columns,
                        (&alpha as *const f32).cast(),
                        weights,
                        168,
                        op.weight_pitch,
                        input,
                        168,
                        op.columns,
                        (&beta as *const f32).cast(),
                        output,
                        168,
                        op.rows,
                        output,
                        168,
                        op.rows,
                        151,
                        i32::from(op.solution.is_some()),
                        index,
                        0,
                    ),
                    "gemm_ex",
                )
            } else {
                let trans = |yes| if yes { 112 } else { 111 };
                let lda = if op.transpose_right {
                    op.columns
                } else {
                    op.rows
                };
                let ldb = if op.transpose_left {
                    op.requests
                } else {
                    op.columns
                };
                checked(
                    (self.sgemm_batched)(
                        handle,
                        trans(op.transpose_right),
                        trans(op.transpose_left),
                        op.rows,
                        op.requests,
                        op.columns,
                        &alpha,
                        weights.cast(),
                        lda,
                        i64::from(op.rows) * i64::from(op.columns),
                        input.cast(),
                        ldb,
                        i64::from(op.requests) * i64::from(op.columns),
                        &beta,
                        output.cast(),
                        op.rows,
                        i64::from(op.requests) * i64::from(op.rows),
                        op.batches,
                    ),
                    "sgemm_strided_batched",
                )
            }
        }
    }

    pub(crate) unsafe fn solve(
        self,
        handle: usize,
        stream: cubecl_hip_sys::hipStream_t,
        op: RocBlasUnitLowerSolve,
        ptrs: [*mut c_void; 3],
    ) -> Result<(), ServerError> {
        let handle = handle as *mut c_void;
        let [lower, rhs, workspace] = ptrs;
        unsafe {
            self.bind(handle, stream, workspace)?;
            checked(
                self.solve_call(handle, op, lower, rhs),
                "strsm_strided_batched",
            )
        }
    }

    /// Exact original call, also used by the inspected size-query path.
    unsafe fn solve_call(
        self,
        handle: *mut c_void,
        op: RocBlasUnitLowerSolve,
        lower: *mut c_void,
        rhs: *mut c_void,
    ) -> c_int {
        let alpha = 1.0f32;
        // Row-major L*X=B becomes X^T*L^T=B^T.
        unsafe {
            (self.strsm_batched)(
                handle,
                142,
                121,
                111,
                132,
                op.rhs_columns,
                op.order,
                &alpha,
                lower.cast(),
                op.order,
                i64::from(op.order) * i64::from(op.order),
                rhs.cast(),
                op.rhs_columns,
                i64::from(op.order) * i64::from(op.rhs_columns),
                op.batches,
            )
        }
    }
}
