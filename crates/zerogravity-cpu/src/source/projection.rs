//! Output-first immutable source rows through the existing CPU operations.
//! Numerical profiles and provider eligibility remain explicit.

use crate::accelerator::{MatVecKernel, MatVecRegion, RegionExecution, validate_completed};
use crate::source::{MAX_MATRIX_ROWS, source_reference_projection_with_profile};
use crate::{Error, Result};
use zerogravity_core::encoding::StoredTensorEncoding;
use zerogravity_core::numerics::ProjectionContract;
use zerogravity_core::source::SourceTensorRef;

/// Split a merged token-major output into two planes. The caller admits
/// the suffix while the first plane compacts in its original allocation.
pub fn split_projected_rows(
    mut a: Vec<f32>,
    stride: usize,
    split: usize,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if split == 0 || split > stride || a.is_empty() || !a.len().is_multiple_of(stride) {
        return Err(Error::Malformed("merged projection geometry".into()));
    }
    if split == stride {
        return Ok((a, Vec::new()));
    }
    if a.len() == stride {
        let b = a.split_off(split);
        return Ok((a, b));
    }
    let n = a.len() / stride;
    let mut b = Vec::with_capacity(n * (stride - split));
    for row in 0..n {
        let start = row * stride;
        b.extend_from_slice(&a[start + split..start + stride]);
        a.copy_within(start..start + split, row * split);
    }
    a.truncate(n * split);
    Ok((a, b))
}

/// Project one already source-qualified original [output,input] tensor
/// through the same real CPU kernel and optional physical provider.
pub fn output_first_projection(
    source_id: crate::accelerator::SourceIdentity,
    tensor_name: &str,
    tensor: SourceTensorRef<'_>,
    input: &[f32],
    provider: Option<&dyn MatVecKernel>,
) -> Result<Vec<f32>> {
    output_first_projection_with_profile(
        source_id,
        tensor_name,
        tensor,
        input,
        provider,
        ProjectionContract::Source,
    )
}

fn output_first_shape(
    source_id: crate::accelerator::SourceIdentity,
    tensor_name: &str,
    tensor: SourceTensorRef<'_>,
) -> Result<(usize, usize)> {
    tensor.validate()?;
    if !source_id.is_bound()
        || tensor_name.is_empty()
        || tensor.shape.len() != 2
        || tensor.shape.contains(&0)
        || tensor.shape[0] > MAX_MATRIX_ROWS
        || !matches!(
            tensor.kind,
            StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32)
                | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16)
                | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16)
        )
    {
        return Err(Error::Malformed(
            "original output-first source geometry/encoding invalid".into(),
        ));
    }
    let rows = usize::try_from(tensor.shape[0])
        .map_err(|_| Error::Limit("output-first matrix rows exceed address space".into()))?;
    let columns = usize::try_from(tensor.shape[1])
        .map_err(|_| Error::Limit("output-first matrix columns exceed address space".into()))?;
    Ok((rows, columns))
}

/// Project contiguous input rows through immutable [output,input] source
/// bytes. Source reductions only; no provider, packing or dtype conversion.
/// The destination starts at this window and ends at its last written value.
/// Discard it on error. The cancellation check may run on worker threads.
pub fn output_first_rows_into(
    source_id: crate::accelerator::SourceIdentity,
    tensor_name: &str,
    tensor: SourceTensorRef<'_>,
    inputs: &[f32],
    output: &mut [f32],
    stride: usize,
    check: impl Fn() -> Result<()> + Sync,
) -> Result<()> {
    use super::batch::{MAX_ROWS, project_stripes};

    check()?;
    let (rows, columns) = output_first_shape(source_id, tensor_name, tensor)?;
    let count = inputs.len() / columns;
    if !inputs.len().is_multiple_of(columns)
        || stride < rows
        || count
            .checked_sub(1)
            .and_then(|n| n.checked_mul(stride))
            .and_then(|n| n.checked_add(rows))
            != Some(output.len())
    {
        return Err(Error::Malformed("output-first row layout".into()));
    }
    let row_bytes = tensor.packed_bytes.len() / rows;
    for (index, tile) in inputs.chunks(columns.saturating_mul(MAX_ROWS)).enumerate() {
        check()?;
        if !tile.iter().all(|v| v.is_finite()) {
            return Err(Error::Malformed("nonfinite output-first input".into()));
        }
        let base = index * MAX_ROWS * stride;
        let len = (tile.len() / columns - 1) * stride + rows;
        let dst = &mut output[base..base + len];
        project_stripes(
            tensor.packed_bytes,
            row_bytes,
            rows,
            dst,
            stride,
            |cols, weights, start| {
                check()?;
                for (x, col) in tile.chunks_exact(columns).zip(cols) {
                    for (value, row) in col[start..].iter_mut().zip(weights.chunks_exact(row_bytes))
                    {
                        *value = super::dot_row(tensor.kind, row, x);
                    }
                }
                Ok(())
            },
        )?;
        dst.chunks_mut(stride)
            .try_for_each(|col| super::finish_projection(tensor_name, None, &mut col[..rows]))?;
    }
    check()
}

/// Closed CPU numerical profile; an unaware physical provider must refuse.
pub fn output_first_projection_with_profile(
    source_id: crate::accelerator::SourceIdentity,
    tensor_name: &str,
    tensor: SourceTensorRef<'_>,
    input: &[f32],
    provider: Option<&dyn MatVecKernel>,
    profile: ProjectionContract,
) -> Result<Vec<f32>> {
    let (rows, columns) = output_first_shape(source_id, tensor_name, tensor)?;
    if columns != input.len() || !input.iter().all(|x| x.is_finite()) {
        return Err(Error::Malformed("output-first GEMV input".into()));
    }
    let region = MatVecRegion {
        source_identity: source_id,
        tensor_name,
        kind: tensor.kind,
        columns,
        rows,
        packed_weights: tensor.packed_bytes,
        activation: input,
    };
    if let Some(provider) = provider {
        if profile != ProjectionContract::Source {
            return Err(Error::Unsupported(
                "physical provider does not declare the CPU projection profile".into(),
            ));
        }
        match provider.try_execute(region)? {
            RegionExecution::Unsupported => {}
            RegionExecution::Completed(values) => {
                validate_completed(region, &values)?;
                return Ok(values);
            }
        }
    }
    source_reference_projection_with_profile(region, profile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accelerator::{MatVecKernel, RegionExecution, SourceIdentity};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct UnawareProvider(AtomicBool);
    impl MatVecKernel for UnawareProvider {
        fn try_execute(&self, region: MatVecRegion<'_>) -> Result<RegionExecution> {
            self.0.store(true, Ordering::Relaxed);
            Ok(RegionExecution::Completed(vec![77.0; region.rows]))
        }
    }
    #[test]
    fn explicit_cpu_profile_refuses_unaware_provider_without_invoking_it() {
        let provider = UnawareProvider(AtomicBool::new(false));
        let packed = 0x3f80u16.to_le_bytes();
        let tensor = SourceTensorRef {
            kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
            shape: &[1, 1],
            packed_bytes: &packed,
        };
        let source = source_id();
        assert!(matches!(
            output_first_projection_with_profile(
                source,
                "synthetic.weight",
                tensor,
                &[1.0],
                Some(&provider),
                ProjectionContract::TorchCpuBf16Avx2,
            ),
            Err(Error::Unsupported(_))
        ));
        assert!(!provider.0.load(Ordering::Relaxed));
        assert_eq!(
            output_first_projection_with_profile(
                source,
                "synthetic.weight",
                tensor,
                &[1.0],
                None,
                ProjectionContract::TorchCpuBf16Avx2,
            )
            .unwrap(),
            [1.0]
        );
        assert_eq!(
            output_first_projection(source, "synthetic.weight", tensor, &[1.0], Some(&provider))
                .unwrap(),
            [77.0]
        );
        assert!(provider.0.load(Ordering::Relaxed));
    }

    fn source_id() -> SourceIdentity {
        SourceIdentity::for_new_allocation().unwrap()
    }
    fn projected(
        kind: StoredTensorEncoding,
        shape: &[u64],
        bytes: &[u8],
        input: &[f32],
    ) -> Result<Vec<f32>> {
        output_first_projection(
            source_id(),
            "original.linear.weight",
            SourceTensorRef {
                kind,
                shape,
                packed_bytes: bytes,
            },
            input,
            None,
        )
    }
    #[test]
    fn strided_source_tiles_preserve_each_dot_and_neighboring_windows() {
        let data: Vec<_> = (0..35 * 3)
            .flat_map(|i| ((i as f32 - 51.) / 7.).to_le_bytes())
            .collect();
        let tensor = SourceTensorRef {
            kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32),
            shape: &[3, 35],
            packed_bytes: &data,
        };
        let source = source_id();
        let inputs: Vec<_> = (0..35 * 33).map(|i| ((i % 13) as f32 - 6.) / 3.).collect();
        let mut out = vec![-1.; 33 * 5];
        let project = |out: &mut [f32], stride| {
            output_first_rows_into(source, "matrix", tensor, &inputs, out, stride, || Ok(()))
        };
        assert!(project(&mut out, 2).is_err());
        assert!(project(&mut out, 5).is_err());
        project(&mut out[1..164], 5).unwrap();
        for (input, result) in inputs.chunks_exact(35).zip(out.chunks_exact(5)) {
            let expected = output_first_projection(source, "matrix", tensor, input, None).unwrap();
            assert_eq!(result[0], -1.);
            assert_eq!(result[4], -1.);
            for (actual, expected) in result[1..4].iter().zip(expected) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }

    #[test]
    fn original_f32_hf_output_first_uses_same_reference_projection_without_transposition() {
        let mut bytes = Vec::new();
        for x in [1., 2., 3., 4., 5., 6.] {
            bytes.extend_from_slice(&f32::to_le_bytes(x));
        }
        assert_eq!(
            projected(
                StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32),
                &[2, 3],
                &bytes,
                &[7., 8., 9.]
            )
            .unwrap(),
            [50., 122.]
        );
        assert!(
            projected(
                StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32),
                &[3, 2],
                &bytes,
                &[7., 8., 9.]
            )
            .is_err()
        );
    }
    #[test]
    fn original_bf16_and_f16_rows_reuse_existing_raw_source_math() {
        let mut bf16 = Vec::new();
        for bits in [0x3f80u16, 0x4000, 0x4040, 0x4080] {
            bf16.extend(bits.to_le_bytes());
        }
        assert_eq!(
            projected(
                StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
                &[2, 2],
                &bf16,
                &[5., 6.]
            )
            .unwrap(),
            [17., 39.]
        );
        let mut f16 = Vec::new();
        for bits in [0x3c00u16, 0x4000, 0x4200, 0x4400] {
            f16.extend(bits.to_le_bytes());
        }
        assert_eq!(
            projected(
                StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16),
                &[2, 2],
                &f16,
                &[5., 6.]
            )
            .unwrap(),
            [17., 39.]
        );
    }
    struct UnsupportedProvider;
    impl MatVecKernel for UnsupportedProvider {
        fn try_execute(&self, _region: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Unsupported)
        }
    }
    struct BadProvider;
    impl MatVecKernel for BadProvider {
        fn try_execute(&self, _region: MatVecRegion<'_>) -> Result<RegionExecution> {
            Ok(RegionExecution::Completed(vec![f32::NAN]))
        }
    }
    #[test]
    fn optional_physical_unsupported_allows_cpu_but_invalid_completion_refuses() {
        let mut bytes = Vec::new();
        for x in [1., 2., 3., 4.] {
            bytes.extend_from_slice(&f32::to_le_bytes(x));
        }
        let tensor = SourceTensorRef {
            kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32),
            shape: &[2, 2],
            packed_bytes: &bytes,
        };
        let normal =
            output_first_projection(source_id(), "q.weight", tensor, &[5., 6.], None).unwrap();
        let fallback = output_first_projection(
            source_id(),
            "q.weight",
            tensor,
            &[5., 6.],
            Some(&UnsupportedProvider),
        )
        .unwrap();
        assert_eq!(normal, fallback);
        assert!(
            output_first_projection(
                source_id(),
                "q.weight",
                tensor,
                &[5., 6.],
                Some(&BadProvider)
            )
            .is_err()
        );
        assert!(
            output_first_projection(
                SourceIdentity::unbound(),
                "q.weight",
                tensor,
                &[5., 6.],
                None
            )
            .is_err()
        );
        assert!(
            output_first_projection(source_id(), "q.weight", tensor, &[f32::NAN, 6.], None)
                .is_err()
        );
        assert!(output_first_projection(source_id(), "q.weight", tensor, &[1.], None).is_err());
        assert!(
            output_first_projection(
                source_id(),
                "q.weight",
                SourceTensorRef {
                    kind: StoredTensorEncoding::Quantized(
                        zerogravity_core::encoding::QuantScheme::Q4_0
                    ),
                    ..tensor
                },
                &[5., 6.],
                None
            )
            .is_err()
        );
        assert!(
            output_first_projection(
                source_id(),
                "q.weight",
                SourceTensorRef {
                    shape: &[2, 3],
                    ..tensor
                },
                &[5., 6.],
                None
            )
            .is_err()
        );
        // Original source bound MUST apply before a physical provider
        // is ever permitted to override the CPU's matrix safety cap.
        let large = vec![0u8; 2 * 1_000_001];
        let huge = SourceTensorRef {
            kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16),
            shape: &[1_000_001, 1],
            packed_bytes: &large,
        };
        assert!(
            output_first_projection(
                source_id(),
                "oversized.hf.weight",
                huge,
                &[1.0],
                Some(&UnsupportedProvider)
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use crate::accelerator::{MatVecKernel, SourceIdentity};
    use std::sync::atomic::{AtomicBool, Ordering};

    struct ObservedProvider<'a>(&'a AtomicBool);
    impl MatVecKernel for ObservedProvider<'_> {
        fn try_execute(&self, _region: MatVecRegion<'_>) -> Result<RegionExecution> {
            self.0.store(true, Ordering::Relaxed);
            Ok(RegionExecution::Unsupported)
        }
    }

    #[test]
    fn oversize_hf_output_rows_refuse_before_accelerator_invocation() {
        let called = AtomicBool::new(false);
        let source = SourceIdentity::for_new_allocation().unwrap();
        let bytes = vec![0u8; 2 * 1_000_001];
        let tensor = SourceTensorRef {
            kind: StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16),
            shape: &[1_000_001, 1],
            packed_bytes: &bytes,
        };
        let result = output_first_projection(
            source,
            "original.large.weight",
            tensor,
            &[1.0],
            Some(&ObservedProvider(&called)),
        );
        assert!(matches!(result, Err(Error::Malformed(_))));
        assert!(!called.load(Ordering::Relaxed));
    }
}
