//! Public STRTRI + supplied-inverse TRSM-EX, for one packed diagonal block.
mod two_block;
use super::{Api, Provider, RocBlasSolveWorkspace, RocBlasUnitLowerSolve, checked, failure};
use cubecl_core::server::ServerError;
use cubecl_hip_sys::{hipMemsetAsync, hipStream_t};
use libloading::Library;
use std::{
    ffi::{c_int, c_void},
    ptr,
};

// Documented packed invA leading dimension for rocblas_trsm_strided_batched_ex.
const PANEL_LD: i32 = 128;
const UPPER: c_int = 121;
const UNIT: c_int = 132;

type Trtri = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    *const f32,
    c_int,
    i64,
    *mut f32,
    c_int,
    i64,
    c_int,
) -> c_int;
type TrsmEx = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const c_void,
    *const c_void,
    c_int,
    i64,
    *mut c_void,
    c_int,
    i64,
    c_int,
    *const c_void,
    c_int,
    i64,
    c_int,
) -> c_int;

#[derive(Clone, Copy)]
pub(crate) struct FactoredApi {
    trtri: Trtri,
    trsm: TrsmEx,
    start_query: unsafe extern "C" fn(*mut c_void) -> c_int,
    stop_query: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
}

pub(super) fn inspected_build(symbols: &[usize]) -> bool {
    std::fs::read_to_string("/proc/self/maps")
        .is_ok_and(|maps| inspected_query_mapping(&maps, symbols))
}

fn inspected_query_mapping(maps: &str, symbols: &[usize]) -> bool {
    maps.lines().any(|line| {
        // One executable file mapping must contain every queried entry point.
        let Some((range, rest)) = line.split_once(' ') else {
            return false;
        };
        if !rest.starts_with("r-x") || !rest.ends_with("/librocblas.so.5.2.70204") {
            return false;
        }
        let Some((lo, hi)) = range.split_once('-') else {
            return false;
        };
        let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
        else {
            return false;
        };
        symbols.iter().all(|p| (lo..hi).contains(p))
    })
}

impl RocBlasUnitLowerSolve {
    // Exact views: coefficient, packed factor, in-place RHS, exclusive workspace.
    pub(crate) fn factored_extents(
        self,
        workspace_bytes: usize,
    ) -> Result<[usize; 4], ServerError> {
        if self.order > PANEL_LD {
            return Err(failure("rocBLAS factor requires a single diagonal block"));
        }
        let [lower, rhs, workspace] = self.extents_with_workspace(workspace_bytes)?;
        let factor = (self.panel_elements() as usize)
            .checked_mul(self.batches as usize)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| failure("rocBLAS packed factor extent"))?;
        Ok([lower, factor, rhs, workspace])
    }

    // Only used after checking 0 < order <= PANEL_LD. invA_size is PER batch,
    // in elements (i32); stride_invA is the same element count, as i64.
    fn panel_elements(self) -> i32 {
        PANEL_LD * self.order
    }
}

impl Provider {
    /// Cold query on the same attached handle. A different library or
    /// numerics policy is unmeasured, not a zero-byte requirement.
    pub(crate) fn solve_workspace(
        &self,
        op: RocBlasUnitLowerSolve,
    ) -> Result<Option<RocBlasSolveWorkspace>, ServerError> {
        let Some(api) = self
            .factored
            .filter(|api| api.inspected_query_build(self.api))
        else {
            return Ok(None);
        };
        op.extents()?;
        let handle = self.handle as *mut c_void;
        let direct_bytes = unsafe {
            api.query(handle, || {
                query_status(
                    self.api
                        .solve_call(handle, op, ptr::null_mut(), ptr::null_mut()),
                    "direct TRSM",
                )
            })?
        };
        let factored_bytes = if op.order <= PANEL_LD {
            op.factored_extents(self.api.workspace_bytes)?;
            Some(unsafe { api.workspace(handle, op)? })
        } else {
            None
        };
        Ok(Some(RocBlasSolveWorkspace {
            direct_bytes,
            factored_bytes,
        }))
    }

    /// Query each planned independent batch geometry before use.
    /// Never evict a previously prepared geometry.
    pub(crate) fn prepare_factored_solve(
        &mut self,
        op: RocBlasUnitLowerSolve,
    ) -> Result<bool, ServerError> {
        let Some(api) = self.factored else {
            return Ok(false);
        };
        if self.factored_geometries.contains(&op) {
            return Ok(true);
        }
        if op.order > PANEL_LD
            || self.factored_geometries.len() == self.factored_geometries.capacity()
            || !api.inspected_query_build(self.api)
        {
            return Ok(false);
        }
        op.factored_extents(self.api.workspace_bytes)?;
        if unsafe { api.workspace(self.handle as *mut c_void, op)? } > self.api.workspace_bytes {
            return Ok(false);
        }
        self.factored_geometries.push(op);
        Ok(true)
    }

    pub(crate) fn prepared_factor(
        &self,
        op: RocBlasUnitLowerSolve,
    ) -> Result<FactoredApi, ServerError> {
        self.factored
            .filter(|_| self.factored_geometries.contains(&op))
            .ok_or_else(|| failure("rocBLAS factored geometry not preflighted"))
    }
}

fn query_status(status: c_int, name: &'static str) -> Result<(), ServerError> {
    if matches!(status, 9 | 10) {
        Ok(())
    } else {
        Err(failure(format!("rocBLAS {name} workspace query: {status}")))
    }
}

impl FactoredApi {
    pub(super) fn load(lib: &Library) -> Option<Self> {
        // 7.2.4 TRSM-EX can check input numerics before entering its size-query
        // branch. Never use data-less queries on a handle created in that mode.
        if std::env::var_os("ROCBLAS_CHECK_NUMERICS").is_some_and(|v| v != "0") {
            return None;
        }
        // Optional as a group. No ordinary GEMM/TRSM dependency on these symbols.
        unsafe {
            Some(Self {
                trtri: *lib.get(b"rocblas_strtri_strided_batched\0").ok()?,
                trsm: *lib.get(b"rocblas_trsm_strided_batched_ex\0").ok()?,
                start_query: *lib.get(b"rocblas_start_device_memory_size_query\0").ok()?,
                stop_query: *lib.get(b"rocblas_stop_device_memory_size_query\0").ok()?,
            })
        }
    }

    fn inspected_query_build(self, api: Api) -> bool {
        // Null operands in workspace() rely on the inspected 7.2.4 query paths.
        // Its version API reports only "5.2.0.". Identify the backing ELF of
        // the loader's actual function pointers, not a potentially retargeted
        // librocblas.so.5 symlink. No procfs/unknown build => ordinary TRSM.
        let symbols = [
            self.trtri as usize,
            self.trsm as usize,
            api.sgemm_batched as usize,
            api.strsm_batched as usize,
            self.start_query as usize,
            self.stop_query as usize,
        ];
        inspected_build(&symbols)
    }

    unsafe fn invert(
        self,
        handle: *mut c_void,
        op: RocBlasUnitLowerSolve,
        lower: *mut c_void,
        factor: *mut c_void,
    ) -> c_int {
        let n = i64::from(op.order);
        unsafe {
            (self.trtri)(
                handle,
                UPPER,
                UNIT,
                op.order,
                lower.cast(),
                op.order,
                n * n,
                factor.cast(),
                PANEL_LD,
                i64::from(op.panel_elements()),
                op.batches,
            )
        }
    }

    unsafe fn apply(
        self,
        handle: *mut c_void,
        op: RocBlasUnitLowerSolve,
        lower: *mut c_void,
        factor: *mut c_void,
        rhs: *mut c_void,
    ) -> c_int {
        let n = i64::from(op.order);
        let alpha = 1f32;
        unsafe {
            (self.trsm)(
                handle,
                142,
                UPPER,
                111,
                UNIT,
                op.rhs_columns,
                op.order,
                (&alpha as *const f32).cast(),
                lower,
                op.order,
                n * n,
                rhs,
                op.rhs_columns,
                n * i64::from(op.rhs_columns),
                op.batches,
                factor,
                op.panel_elements(),
                i64::from(op.panel_elements()),
                151,
            )
        }
    }

    unsafe fn query(
        self,
        handle: *mut c_void,
        call: impl FnOnce() -> Result<(), ServerError>,
    ) -> Result<usize, ServerError> {
        unsafe {
            checked((self.start_query)(handle), "start workspace query")?;
            let result = call();
            let mut bytes = 0;
            checked(
                (self.stop_query)(handle, &mut bytes),
                "stop workspace query",
            )?;
            result?;
            Ok(bytes)
        }
    }

    unsafe fn workspace(
        self,
        handle: *mut c_void,
        op: RocBlasUnitLowerSolve,
    ) -> Result<usize, ServerError> {
        // Exact sizes/strides and host alpha as execution; supplied invA
        // element count, not the pointer, drives the inspected 7.2.4 query.
        unsafe {
            self.query(handle, || {
                let p = ptr::null_mut();
                query_status(self.invert(handle, op, p, p), "TRTRI")?;
                query_status(self.apply(handle, op, p, p, p), "TRSM-EX")
            })
        }
    }

    pub(crate) unsafe fn factor(
        self,
        api: Api,
        handle: usize,
        stream: hipStream_t,
        op: RocBlasUnitLowerSolve,
        [lower, factor, workspace]: [*mut c_void; 3],
        bytes: usize,
    ) -> Result<(), ServerError> {
        let handle = handle as *mut c_void;
        unsafe {
            api.bind(handle, stream, workspace)?;
            // TRTRI guarantees the triangular inverse, not zeros in its other
            // half or padding. Scratch may hold arbitrary previous-flight data.
            crate::compute::status::checked(
                "hipMemsetAsync(rocBLAS packed factor)",
                hipMemsetAsync(factor, 0, bytes, stream),
            )?;
            if op.order == 2 * two_block::BLOCK {
                two_block::invert(
                    self.trtri,
                    api.sgemm_batched,
                    handle,
                    stream,
                    op,
                    lower.cast(),
                    factor.cast(),
                )
            } else {
                checked(
                    self.invert(handle, op, lower, factor),
                    "strtri_strided_batched",
                )
            }
        }
    }

    pub(crate) unsafe fn solve(
        self,
        api: Api,
        handle: usize,
        stream: hipStream_t,
        op: RocBlasUnitLowerSolve,
        [lower, factor, rhs, workspace]: [*mut c_void; 4],
    ) -> Result<(), ServerError> {
        let handle = handle as *mut c_void;
        unsafe {
            api.bind(handle, stream, workspace)?;
            checked(
                self.apply(handle, op, lower, factor, rhs),
                "trsm_strided_batched_ex",
            )
        }
    }
}
