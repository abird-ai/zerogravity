//! Keep native BLAS on the original actor/stream and normal write scope.
use super::*;
use crate::{
    RocBlasGemm, RocBlasUnitLowerSolve,
    prepared_native::failure,
    rocblas::{Api, Provider},
};
use std::ffi::c_void;

#[derive(Clone, Copy)]
enum Access {
    Read,
    Write,
    ReadWrite,
}

impl HipServer {
    pub(crate) fn prepare_rocblas(
        &mut self,
        key: u64,
        stock: Option<crate::StockBbsProvider>,
        workspace_bytes: usize,
        factored_capacity: usize,
    ) -> Result<(), ServerError> {
        self.require_native(key)?;
        let prepared = self
            .ctx
            .native
            .set_mut(key)
            .ok_or_else(|| failure("rocBLAS native set absent"))?;
        if prepared.rocblas.is_some() {
            return Err(failure("rocBLAS already attached"));
        }
        // Symbol discovery is cold. No foreign workspace allocator or stream.
        let mut provider = match stock {
            Some(stock) => stock.0,
            None => Provider::open()?,
        };
        // A known cold admission refusal has no native handle to fence.
        provider.configure(
            workspace_bytes,
            factored_capacity,
            prepared.admission.as_ref(),
        )?;
        prepared.rocblas = Some(provider);
        let result = prepared.rocblas.as_mut().unwrap().initialize();
        if result.is_err() {
            self.ctx.native.fence_all();
        }
        result
    }

    pub(crate) fn rocblas_solve_workspace(
        &mut self,
        key: u64,
        stream: StreamId,
        op: RocBlasUnitLowerSolve,
    ) -> Result<Option<crate::RocBlasSolveWorkspace>, ServerError> {
        self.require_native(key)?;
        self.ctx.native.require_stream(stream)?;
        let result = self.rocblas_provider(key)?.solve_workspace(op);
        if result.is_err() {
            self.ctx.native.fence_all();
        }
        result
    }

    pub(crate) fn prepare_rocblas_factored_solve(
        &mut self,
        key: u64,
        stream: StreamId,
        op: RocBlasUnitLowerSolve,
    ) -> Result<bool, ServerError> {
        self.require_native(key)?;
        self.ctx.native.require_stream(stream)?;
        let provider = self
            .ctx
            .native
            .set_mut(key)
            .and_then(|s| s.rocblas.as_mut())
            .filter(|p| p.handle != 0)
            .ok_or_else(|| failure("rocBLAS provider not prepared"))?;
        let result = provider.prepare_factored_solve(op);
        if result.is_err() {
            // An unexpected query/stop failure is not a usable cold fallback.
            self.ctx.native.fence_all();
        }
        result
    }

    pub(crate) fn enqueue_rocblas(
        &mut self,
        key: u64,
        stream: StreamId,
        op: RocBlasGemm,
        [right, left, out, work]: [Handle; 4],
    ) -> Result<(), ServerError> {
        self.enqueue_dense(
            key,
            stream,
            op.extents_with_workspace(self.rocblas_provider(key)?.api.workspace_bytes)?,
            [
                op.element_bytes(),
                op.element_bytes(),
                op.element_bytes(),
                256,
            ],
            [
                (right, Access::Read),
                (left, Access::Read),
                (out, Access::Write),
                (work, Access::Write),
            ],
            move |api, handle, stream, ptrs| unsafe { api.enqueue(handle, stream, op, ptrs) },
        )
    }

    pub(crate) fn pin_rocblas_pair(
        &mut self,
        key: u64,
        stream: StreamId,
        handles: [Handle; 4],
    ) -> Result<Vec<cubecl_server::memory_management::PageGuard>, ServerError> {
        self.require_native(key)?;
        self.ctx.native.require_stream(stream)?;
        self.rocblas_provider(key)?;
        if handles.iter().any(|h| h.service != self.utilities.service) {
            return Err(failure("rocBLAS pair pin service"));
        }
        let bindings = handles.map(Handle::binding);
        let mut command = self.command(stream, bindings.iter())?;
        if command.stream().capturing.is_recording() {
            return Err(failure("rocBLAS pair pin during capture"));
        }
        // This is lifetime only. A target plane or packed X need not have a
        // previous writer yet. Resolve the live allocations, never read data.
        for b in &bindings {
            command.resource(b.clone())?;
        }
        let pages = bindings.map(|b| cubecl_server::stream::TouchedPage {
            stream: b.stream,
            location: b.memory.descriptor().location(),
        });
        // The same original, serialized actor observes locations and guards the
        // pages in one callback. guard_pages filters missing pages: fail closed.
        let guards = command.guard_pages(&pages);
        if guards.len() != pages.len() {
            return Err(failure("rocBLAS pair pin missing backing page"));
        }
        Ok(guards)
    }

    pub(crate) fn enqueue_rocblas_pair(
        &mut self,
        key: u64,
        stream: StreamId,
        op: RocBlasGemm,
        [x, w0, w1, y0, y1, tables, work]: [Handle; 7],
    ) -> Result<(), ServerError> {
        if w0.clone().binding().memory.id() == w1.clone().binding().memory.id() {
            return Err(failure("rocBLAS pair requires independent weight bindings"));
        }
        if y0.clone().binding().memory.id() != y1.clone().binding().memory.id() {
            return Err(failure(
                "rocBLAS pair planes require one guarded allocation",
            ));
        }
        self.enqueue_dense(
            key,
            stream,
            op.pair_extents_with_workspace(self.rocblas_provider(key)?.api.workspace_bytes)?,
            // Match the pack producer's 16-byte data-plane contract on actual
            // resolved addresses, not just on relative view offsets.
            [16, 16, 16, 16, 16, 8, 256],
            [
                (x, Access::Read),
                (w0, Access::Read),
                (w1, Access::Read),
                (y0, Access::Write),
                (y1, Access::Write),
                (tables, Access::Read),
                (work, Access::Write),
            ],
            move |api, handle, stream, ptrs| unsafe { api.enqueue_pair(handle, stream, op, ptrs) },
        )
    }

    pub(crate) fn enqueue_rocblas_solve(
        &mut self,
        key: u64,
        stream: StreamId,
        op: RocBlasUnitLowerSolve,
        [lower, rhs, work]: [Handle; 3],
    ) -> Result<(), ServerError> {
        self.enqueue_dense(
            key,
            stream,
            op.extents_with_workspace(self.rocblas_provider(key)?.api.workspace_bytes)?,
            [4, 4, 256],
            [
                (lower, Access::Read),
                (rhs, Access::ReadWrite),
                (work, Access::Write),
            ],
            move |api, handle, stream, ptrs| unsafe { api.solve(handle, stream, op, ptrs) },
        )
    }

    pub(crate) fn enqueue_rocblas_factor(
        &mut self,
        key: u64,
        stream: StreamId,
        op: RocBlasUnitLowerSolve,
        [lower, factor, work]: [Handle; 3],
    ) -> Result<(), ServerError> {
        let kernels = self.rocblas_provider(key)?.prepared_factor(op)?;
        let [a, f, _, w] = op.factored_extents(self.rocblas_provider(key)?.api.workspace_bytes)?;
        self.enqueue_dense(
            key,
            stream,
            [a, f, w],
            [4, 4, 256],
            [
                (lower, Access::Read),
                (factor, Access::Write),
                (work, Access::Write),
            ],
            move |api, handle, stream, ptrs| unsafe {
                kernels.factor(api, handle, stream, op, ptrs, f)
            },
        )
    }

    pub(crate) fn enqueue_rocblas_factored_solve(
        &mut self,
        key: u64,
        stream: StreamId,
        op: RocBlasUnitLowerSolve,
        [lower, factor, rhs, work]: [Handle; 4],
    ) -> Result<(), ServerError> {
        let kernels = self.rocblas_provider(key)?.prepared_factor(op)?;
        self.enqueue_dense(
            key,
            stream,
            op.factored_extents(self.rocblas_provider(key)?.api.workspace_bytes)?,
            [4, 4, 4, 256],
            [
                (lower, Access::Read),
                (factor, Access::Read),
                (rhs, Access::ReadWrite),
                (work, Access::Write),
            ],
            move |api, handle, stream, ptrs| unsafe {
                kernels.solve(api, handle, stream, op, ptrs)
            },
        )
    }

    fn rocblas_provider(&self, key: u64) -> Result<&Provider, ServerError> {
        self.ctx
            .native
            .set(key)
            .and_then(|p| p.rocblas.as_ref())
            .filter(|p| p.handle != 0)
            .ok_or_else(|| failure("rocBLAS provider not prepared"))
    }

    fn enqueue_dense<const N: usize>(
        &mut self,
        key: u64,
        stream: StreamId,
        extents: [usize; N],
        alignments: [usize; N],
        handles: [(Handle, Access); N],
        operation: impl FnOnce(
            Api,
            usize,
            cubecl_hip_sys::hipStream_t,
            [*mut c_void; N],
        ) -> Result<(), ServerError>,
    ) -> Result<(), ServerError> {
        self.require_native(key)?;
        self.ctx.native.require_stream(stream)?;
        let provider = self.rocblas_provider(key)?;
        let (api, handle) = (provider.api, provider.handle);
        let service = self.utilities.service;
        for (i, (h, _)) in handles.iter().enumerate() {
            let bytes = h
                .size()
                .checked_sub(h.offset_start.unwrap_or(0))
                .and_then(|n| n.checked_sub(h.offset_end.unwrap_or(0)));
            if h.service != service || bytes != Some(extents[i] as u64) {
                return Err(failure("rocBLAS original binding extent/service"));
            }
        }
        let bindings = handles.map(|(h, access)| (h.binding(), access));
        // Validate the previous writer before claiming the new write set.
        // TRSM's RHS is both input and output; checking inside the scope
        // would see our own provisional failure rather than its prior writer.
        self.streams.ensure_written(
            bindings
                .iter()
                .filter(|(_, a)| matches!(a, Access::Read | Access::ReadWrite))
                .map(|(b, _)| b),
        )?;
        let mut written = self.write_set();
        written.extend(
            bindings
                .iter()
                .filter(|(_, a)| matches!(a, Access::Write | Access::ReadWrite))
                .map(|(b, _)| b.clone()),
        );
        ExecuteScope::over(self, stream, written)
            .execute(move |server| {
                let mut command = server.command(stream, bindings.iter().map(|(b, _)| b))?;
                if command.stream().capturing.is_recording() {
                    return Err(failure("rocBLAS graph capture is not admitted"));
                }
                let mut ptrs = [std::ptr::null_mut(); N];
                for (i, (b, _)) in bindings.iter().enumerate() {
                    let actual = command.resource(b.clone())?;
                    if actual.size != extents[i] as u64 {
                        return Err(failure("rocBLAS physical view extent"));
                    }
                    ptrs[i] = actual.ptr as *mut c_void;
                    let start = ptrs[i] as usize;
                    let end = start
                        .checked_add(extents[i])
                        .ok_or_else(|| failure("rocBLAS physical range"))?;
                    if start == 0
                        || !start.is_multiple_of(alignments[i])
                        || (0..i).any(|j| {
                            let other = ptrs[j] as usize;
                            other
                                .checked_add(extents[j])
                                .is_none_or(|n| start < n && other < end)
                        })
                    {
                        return Err(failure("rocBLAS physical bindings overlap/alignment"));
                    }
                }
                operation(api, handle, command.stream().sys, ptrs)
            })
            .into_result()
    }
}
