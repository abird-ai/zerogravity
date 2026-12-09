//! Lower compact dense operations into the original prepared HIP actor.
//! Borrow the existing native set and workspace; never create a new owner.
use super::native::PreparedSourceNative;
use crate::{
    dense::{Command, DensePrecision, Gemm, UnitLowerSolve},
    resident_leases::{ResidentLease, ResidentService, ResidentSubmission},
    resident_program::BufferRange,
};
use std::sync::Arc;
use zerogravity_core::{Error, Result, provider::ProviderRequirements};

pub(crate) fn solve_op(s: UnitLowerSolve) -> Result<cubecl::hip::RocBlasUnitLowerSolve> {
    cubecl::hip::RocBlasUnitLowerSolve::new(s.order, s.rhs_columns, s.batches)
        .map_err(|e| Error::State(format!("native solve geometry: {e}")))
}

/// Public rocBLAS packed inverse layout: 128 FP32 words per column per batch.
/// Independent of the number of RHS columns.
pub(crate) fn packed_factor_bytes(s: UnitLowerSolve) -> Result<usize> {
    s.order
        .checked_mul(s.batches)
        .and_then(|n| n.checked_mul(128 * size_of::<f32>()))
        .filter(|&n| n != 0)
        .ok_or_else(|| Error::Limit("native solve packed factor extent".into()))
}

/// Arithmetic contract for the original BF16 projection, not a model policy.
#[derive(Clone, Copy)]
#[allow(dead_code)] // Alternatives retained without default selection.
pub(crate) enum ProjectionOrder {
    Stock,
    StockEquivalent,
    Reference64,
}

pub(crate) struct Dense<'a> {
    native: &'a PreparedSourceNative,
    service: &'a Arc<ResidentService>,
    workspace: &'a ResidentLease,
    projection_order: ProjectionOrder,
}
impl<'a> Dense<'a> {
    pub(crate) const REQUIREMENTS: ProviderRequirements =
        ProviderRequirements::original_queue(cubecl::hip::ROCBLAS_WORKSPACE_BYTES, 0);
    pub(crate) fn new(
        native: &'a PreparedSourceNative,
        service: &'a Arc<ResidentService>,
        workspace: &'a ResidentLease,
        flight: &ResidentSubmission<'_>,
    ) -> Result<Self> {
        flight.require_provider(
            service,
            ProviderRequirements::original_queue(workspace.bytes(), 0),
            Some(workspace),
            &[],
        )?;
        Ok(Self {
            native,
            service,
            workspace,
            projection_order: ProjectionOrder::Stock,
        })
    }

    /// Select an explicitly admitted arithmetic contract on the original owner.
    #[must_use]
    pub(crate) fn with_projection_order(mut self, order: ProjectionOrder) -> Self {
        self.projection_order = order;
        self
    }

    pub(crate) fn projection_order(&self) -> ProjectionOrder {
        self.projection_order
    }

    /// # Safety
    /// Views have the same original flight/access contract as `enqueue`.
    /// Alternative solutions require the matching cold provider capability.
    pub(crate) unsafe fn projection(
        &self,
        geometry: Gemm,
        weight_pitch: usize,
        views: [&cubecl::server::Handle; 3],
    ) -> Result<usize> {
        if geometry != Gemm::bf16_projection(geometry.m, geometry.n, geometry.k) {
            return Err(Error::Unsupported(
                "native HIP BF16 projection layout".into(),
            ));
        }
        let op = cubecl::hip::RocBlasGemm::bf16_strided(
            geometry.n,
            geometry.k,
            geometry.m,
            weight_pitch,
        )
        .map_err(|e| Error::State(format!("native dense geometry: {e}")))?;
        let op = match self.projection_order {
            ProjectionOrder::Reference64 if geometry.m > 64 => {
                return self.reference64_projection(op, geometry, weight_pitch, views);
            }
            ProjectionOrder::StockEquivalent => op.stock_prefill_equivalent().unwrap_or(op),
            _ => op,
        };
        self.gemm(op, views)?;
        Ok(1)
    }

    /// One exact-order region product when available; otherwise original
    /// stock64 products over borrowed contiguous input/output row slices.
    /// No repacking, workspace duplication or post-submission fallback.
    fn reference64_projection(
        &self,
        op: cubecl::hip::RocBlasGemm,
        geometry: Gemm,
        weight_pitch: usize,
        [input, weights, output]: [&cubecl::server::Handle; 3],
    ) -> Result<usize> {
        if let Some(region) = op.reference64_region() {
            self.gemm(region, [input, weights, output])?;
            return Ok(1);
        }
        let [w, x, y, _] = op
            .extents_with_workspace(self.workspace.bytes())
            .map_err(|e| Error::State(e.to_string()))?;
        for (handle, bytes) in [(weights, w), (input, x), (output, y)] {
            BufferRange::new(handle)?.require_exact_len(bytes)?;
        }
        // Complete parent extents checked above; each tile is nonempty
        // and within the same physical view, including the final partial tile.
        for first in (0..geometry.m).step_by(64) {
            let rows = 64.min(geometry.m - first);
            let sub = |handle: &cubecl::server::Handle, stride: usize| {
                handle
                    .clone()
                    .offset_start((first * stride * 2) as u64)
                    .offset_end(((geometry.m - first - rows) * stride * 2) as u64)
            };
            let input = sub(input, geometry.k);
            let output = sub(output, geometry.n);
            let tile =
                cubecl::hip::RocBlasGemm::bf16_strided(geometry.n, geometry.k, rows, weight_pitch)
                    .map_err(|e| Error::State(format!("native dense geometry: {e}")))?;
            self.gemm(tile, [&input, weights, &output])?;
        }
        Ok(geometry.m.div_ceil(64))
    }

    fn gemm(
        &self,
        op: cubecl::hip::RocBlasGemm,
        [left, right, output]: [&cubecl::server::Handle; 3],
    ) -> Result<()> {
        let handles = [
            right.clone(),
            left.clone(),
            output.clone(),
            self.workspace.handle(),
        ];
        for (handle, bytes) in handles.iter().zip(
            op.extents_with_workspace(self.workspace.bytes())
                .map_err(|e| Error::State(e.to_string()))?,
        ) {
            BufferRange::new(handle)?.require_exact_len(bytes)?;
        }
        self.native.enqueue_rocblas(self.service, op, handles)
    }

    /// # Safety
    /// Each operand view belongs to an already validated original flight
    /// access. A solve RHS is initialized and retained with Write authority.
    /// A factor is exclusive scratch, produced for exactly this L and layout
    /// on the same stream. No operand or native owner retires before completion.
    pub(crate) unsafe fn enqueue(&self, command: Command<'_>) -> Result<()> {
        match command {
            Command::Gemm {
                geometry,
                left,
                right,
                output,
            } => match geometry.precision {
                DensePrecision::Bf16 => unsafe {
                    self.projection(geometry, geometry.k, [left, right, output])
                        .map(|_| ())
                },
                DensePrecision::F32 => {
                    let op = cubecl::hip::RocBlasGemm::f32_batched(
                        geometry.m,
                        geometry.n,
                        geometry.k,
                        geometry.batches,
                        geometry.left.is_transposed(),
                        geometry.right.is_transposed(),
                    )
                    .map_err(|e| Error::State(format!("native dense geometry: {e}")))?;
                    self.gemm(op, [left, right, output])
                }
            },
            Command::Factor {
                geometry,
                lower,
                factor,
            } => {
                BufferRange::new(lower)?.require_exact_len(geometry.operand_bytes()?[0])?;
                BufferRange::new(factor)?.require_exact_len(packed_factor_bytes(geometry)?)?;
                self.native.enqueue_rocblas_factor(
                    self.service,
                    solve_op(geometry)?,
                    [lower.clone(), factor.clone(), self.workspace.handle()],
                )
            }
            Command::Solve {
                geometry,
                lower,
                rhs,
                factor,
            } => {
                let sizes = geometry.operand_bytes()?;
                for (handle, bytes) in [lower, rhs].into_iter().zip(sizes) {
                    BufferRange::new(handle)?.require_exact_len(bytes)?;
                }
                let op = solve_op(geometry)?;
                if let Some(factor) = factor {
                    BufferRange::new(factor)?.require_exact_len(packed_factor_bytes(geometry)?)?;
                    self.native.enqueue_rocblas_factored_solve(
                        self.service,
                        op,
                        [
                            lower.clone(),
                            factor.clone(),
                            rhs.clone(),
                            self.workspace.handle(),
                        ],
                    )
                } else {
                    self.native.enqueue_rocblas_solve(
                        self.service,
                        op,
                        [lower.clone(), rhs.clone(), self.workspace.handle()],
                    )
                }
            }
        }
    }
}
