//! Lower compact dense operations into the original prepared HIP actor.
//! Borrow the existing native set and workspace; never create a new owner.
use super::native::PreparedSourceNative;
use crate::{
    dense::{Command, DensePrecision, Transpose, UnitLowerSolve},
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
        flight.require_provider(service, Self::REQUIREMENTS, Some(workspace), &[])?;
        Ok(Self {
            native,
            service,
            workspace,
        })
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
            } => {
                let sizes = geometry.operand_bytes()?;
                for (handle, bytes) in [left, right, output].into_iter().zip(sizes) {
                    BufferRange::new(handle)?.require_exact_len(bytes)?;
                }
                let op = match geometry.precision {
                    DensePrecision::Bf16
                        if geometry.batches == 1
                            && geometry.left == Transpose::None
                            && geometry.right == Transpose::Transposed =>
                    {
                        cubecl::hip::RocBlasGemm::new(geometry.n, geometry.k, geometry.m)
                    }
                    DensePrecision::F32 => cubecl::hip::RocBlasGemm::f32_batched(
                        geometry.m,
                        geometry.n,
                        geometry.k,
                        geometry.batches,
                        geometry.left.is_transposed(),
                        geometry.right.is_transposed(),
                    ),
                    _ => {
                        return Err(Error::Unsupported(
                            "native HIP dense precision/layout".into(),
                        ));
                    }
                }
                .map_err(|e| Error::State(format!("native dense geometry: {e}")))?;
                self.native.enqueue_rocblas(
                    self.service,
                    op,
                    [
                        right.clone(),
                        left.clone(),
                        output.clone(),
                        self.workspace.handle(),
                    ],
                )
            }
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
