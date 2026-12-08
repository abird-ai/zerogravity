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

pub(crate) struct Dense<'a> {
    native: &'a PreparedSourceNative,
    service: &'a Arc<ResidentService>,
    workspace: &'a ResidentLease,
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
        })
    }

    /// # Safety
    /// Views have the same original flight/access contract as `enqueue`.
    pub(crate) unsafe fn projection(
        &self,
        geometry: Gemm,
        weight_pitch: usize,
        views: [&cubecl::server::Handle; 3],
    ) -> Result<()> {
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
        self.gemm(op, views)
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
