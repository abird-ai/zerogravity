//! Source arithmetic and activation coding, independent of weight storage or readiness.
pub mod sleef;
pub use crate::accelerator::program::StandaloneExpProfile;
use crate::encoding::{QuantScheme, ScalarDType, StoredTensorEncoding};
use crate::{Error, Result};
use std::mem::MaybeUninit;

#[inline]
pub(crate) fn finite_bits(x: f32) -> bool {
    const EXPONENT: u32 = f32::INFINITY.to_bits();
    x.to_bits() & EXPONENT != EXPONENT
}

// Unsigned order also rejects -0, infinities and either sign of NaN.
#[inline]
pub(crate) fn valid_probability(x: f32) -> bool {
    x.to_bits() <= 1.0f32.to_bits()
}

/// Full finite check for dense FP32 slices. Neither fold short-circuits.
#[inline]
pub fn all_finite_f32(values: &[f32]) -> bool {
    // Amortize dispatch and the horizontal reduction over at least 4 KiB.
    #[cfg(target_arch = "x86_64")]
    if values.len() >= 1024 && std::is_x86_feature_detected!("avx2") {
        // Shift out the sign so all nonfinite encodings sort above finite ones.
        // SAFETY: AVX2 checked above.
        let largest = unsafe { max_key_avx2(values, |x| x.to_bits() << 1) };
        return largest < (f32::INFINITY.to_bits() << 1);
    }
    values.iter().fold(true, |ok, &x| ok & finite_bits(x))
}

#[inline]
pub(crate) fn all_probabilities_f32(values: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if values.len() >= 1024 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above.
        let largest = unsafe { max_key_avx2(values, f32::to_bits) };
        return largest <= 1.0f32.to_bits();
    }
    values.iter().fold(true, |ok, &x| ok & valid_probability(x))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn max_key_avx2(values: &[f32], key: impl Fn(f32) -> u32) -> u32 {
    values.iter().copied().map(key).fold(0, u32::max)
}

/// This thread has masked exceptions, nearest-even rounding and gradual underflow.
/// Only x86-64 MXCSR is verified. Ignore sticky arithmetic flags; never set controls.
pub fn source_f32_environment() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let mut controls = 0u32;
        // SAFETY: read-only control instruction writes one valid stack word.
        unsafe {
            std::arch::asm!("stmxcsr [{at}]", at = in(reg) &mut controls,
                options(nostack, preserves_flags));
        }
        controls & 0xffc0 == 0x1f80
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Mathematical precision carried in F32 storage, independent of weight codec.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum ActivationPrecision {
    #[default]
    F32,
    Bf16WidenedF32,
}
// Shift out the sign. Negating a nonzero low word sorts it above infinity.
#[cfg(target_arch = "x86_64")]
#[inline]
fn bf16_key(x: f32) -> u32 {
    let bits = x.to_bits();
    (bits << 1) | (bits & 0xffff).wrapping_neg()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn copy_key_avx2<const BF16: bool>(values: &[f32], dst: &mut [[MaybeUninit<u8>; 4]]) -> u32 {
    use std::arch::x86_64::*;
    let key = |x: f32| if BF16 { bf16_key(x) } else { x.to_bits() << 1 };
    // Stream only whole cache lines. A byte-misaligned destination
    // cannot reach a line boundary in whole words; use the edge path.
    let start = dst.as_ptr().align_offset(64).min(values.len());
    let (first, rest) = values.split_at(start);
    let (head, out) = dst.split_at_mut(start);
    let (lines, last) = rest.as_chunks::<16>();
    let (blocks, tail) = out.as_chunks_mut::<16>();
    let mut maxima = [0u32; 16];
    for (line, block) in lines.iter().zip(blocks) {
        for (peak, &x) in maxima.iter_mut().zip(line) {
            *peak = (*peak).max(key(x));
        }
        // SAFETY: two unaligned source vectors, two aligned stores in
        // this disjoint 64-byte block. No fallible work until the fence.
        unsafe {
            let src = line.as_ptr();
            let dst = block.as_mut_ptr().cast::<f32>();
            _mm256_stream_ps(dst, _mm256_loadu_ps(src));
            _mm256_stream_ps(dst.add(8), _mm256_loadu_ps(src.add(8)));
        }
    }
    // Complete this worker's streaming stores before any handoff, even
    // on validation failure when the caller may immediately reuse storage.
    _mm_sfence();
    let maximum = maxima.into_iter().max().unwrap_or(0);
    first
        .iter()
        .zip(head)
        .chain(last.iter().zip(tail))
        .fold(maximum, |m, (&x, word)| {
            word.write_copy_of_slice(&x.to_le_bytes());
            m.max(key(x))
        })
}

impl ActivationPrecision {
    /// Check and encode large spans together on AVX2. Only expose the destination
    /// on success: an invalid word may already have been copied.
    pub fn write_le(self, values: &[f32], dst: &mut [MaybeUninit<u8>]) -> Result<()> {
        if dst.len() != std::mem::size_of_val(values) {
            return Err(Error::Malformed("activation copy extent".into()));
        }
        let dst = dst.as_chunks_mut::<4>().0;
        #[cfg(target_arch = "x86_64")]
        if values.len() >= 4096 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above; exactly one output word per input.
            let largest = unsafe {
                match self {
                    Self::F32 => copy_key_avx2::<false>(values, dst),
                    Self::Bf16WidenedF32 => copy_key_avx2::<true>(values, dst),
                }
            };
            return Self::require_valid(largest < (f32::INFINITY.to_bits() << 1));
        }
        self.validate_values(values)?;
        for (word, x) in dst.iter_mut().zip(values) {
            word.write_copy_of_slice(&x.to_le_bytes());
        }
        Ok(())
    }

    pub fn validate_values(self, values: &[f32]) -> Result<()> {
        let valid = match self {
            Self::F32 => all_finite_f32(values),
            #[cfg(target_arch = "x86_64")]
            Self::Bf16WidenedF32
                if values.len() >= 256 && std::is_x86_feature_detected!("avx2") =>
            {
                // SAFETY: AVX2 checked above.
                unsafe { max_key_avx2(values, bf16_key) < (f32::INFINITY.to_bits() << 1) }
            }
            Self::Bf16WidenedF32 => values.iter().fold(true, |ok, v| {
                ok & v.is_finite() & (v.to_bits() & 0xffff == 0)
            }),
        };
        Self::require_valid(!values.is_empty() && valid)
    }

    fn require_valid(valid: bool) -> Result<()> {
        if !valid {
            return Err(Error::Malformed(
                "activation differs from explicit precision".into(),
            ));
        }
        Ok(())
    }
}

/// Reserved program contract, not inference support or a backend-global dtype.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum NumericalProfile {
    #[default]
    GgufReferenceV1,
    TorchCpuAvx2Bf16MixedV1,
    /// Prior name: Vllm031CudaSm86Bf16SourceV1. Arithmetic unchanged; no eligibility.
    CudaSm86Bf16ReferenceV1,
    /// Bounded mathematical text reference; no trained/framework parity grant.
    AnalyticF32TextV1,
    /// Prior name: Gemma4E2bBf16TextCandidateV1. Direct gamma; no qualification.
    DirectGammaBf16TextCandidateV1,
    HipRocBlasBf16MixedV1,
    /// Also uses batched FP32 unit-lower triangular solves.
    HipRocBlasBf16MixedV2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingContract {
    Source,
    Bf16OutputInput,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProjectionContract {
    Source,
    TorchCpuBf16Avx2,
}

/// Cold source projection selection, independent of cache policy or admission.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProjectionArithmetic {
    #[default]
    Auto,
    /// Preserve the original 64-row projection reference partition.
    /// Provider capability and actual plan shape must independently qualify.
    Reference64,
}
impl ProjectionArithmetic {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Reference64 => "reference64",
        }
    }
}

/// Exact historical arithmetic identity, independent of a model's source roles.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum NumericalContract {
    // Prior arithmetic name: Vllm031CudaSm86Bf16V1.
    CudaSm86Bf16ReferenceV1,
    /// Original Torch CPU AVX2 BF16/mixed parameters and normal-domain MKL exp.
    /// A mathematical identity, not CPU/HIP execution eligibility.
    TorchCpuAvx2Bf16MixedV1,
    GgmlF32V1,
    GgmlQ4Repack8x8F32V1,
    OpenBlas033Zen16Q8F32V1,
    /// Mixed source layout, native BF16 projection and batched F32 GDN products.
    /// Reduction differs from the CPU64 projection reference.
    HipRocBlasBf16MixedV1,
    /// Also uses batched FP32 unit-lower triangular solves.
    HipRocBlasBf16MixedV2,
}
/// Bounded native HIP source-attention/liveness extent, not a model or
/// physical admission guarantee. Other arithmetic profiles retain their bounds.
pub const HIP_NATIVE_SOURCE_MAX_CONTEXT: usize = 81_920;

impl NumericalProfile {
    pub const fn uses_hip_native_dense(self) -> bool {
        matches!(
            self,
            Self::HipRocBlasBf16MixedV1 | Self::HipRocBlasBf16MixedV2
        )
    }
}

impl NumericalContract {
    /// Original mixed source roles, state geometry and standalone exp.
    pub fn uses_torch_mixed_operators(self) -> bool {
        matches!(
            self,
            Self::TorchCpuAvx2Bf16MixedV1
                | Self::HipRocBlasBf16MixedV1
                | Self::HipRocBlasBf16MixedV2
        )
    }
    pub fn is_f32(self) -> bool {
        matches!(
            self,
            Self::GgmlF32V1 | Self::GgmlQ4Repack8x8F32V1 | Self::OpenBlas033Zen16Q8F32V1
        )
    }
    pub fn program_profile(self) -> NumericalProfile {
        match self {
            Self::CudaSm86Bf16ReferenceV1 => NumericalProfile::CudaSm86Bf16ReferenceV1,
            Self::TorchCpuAvx2Bf16MixedV1 => NumericalProfile::TorchCpuAvx2Bf16MixedV1,
            Self::HipRocBlasBf16MixedV1 => NumericalProfile::HipRocBlasBf16MixedV1,
            Self::HipRocBlasBf16MixedV2 => NumericalProfile::HipRocBlasBf16MixedV2,
            Self::GgmlF32V1 | Self::GgmlQ4Repack8x8F32V1 | Self::OpenBlas033Zen16Q8F32V1 => {
                NumericalProfile::GgufReferenceV1
            }
        }
    }
}
/// Input coding for an explicit numerical operation; not a kernel permit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationEncoding {
    Scalar(ActivationPrecision),
    GgmlQ8_0,
    GgmlQ8_1,
    GgmlQ8K,
}

/// Numerical compatibility of one activation row. Reuse also requires the
/// same immutable input rows and live, compatible backend storage. Weight
/// scales, output extent and reduction are not part of an activation pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivationRow {
    encoding: ActivationEncoding,
    columns: usize,
}

impl ActivationEncoding {
    /// Activation groups need not match the source weight block width.
    pub const fn block_width(self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::GgmlQ8_0 | Self::GgmlQ8_1 => 32,
            Self::GgmlQ8K => 256,
        }
    }

    pub fn row(self, columns: usize) -> Result<ActivationRow> {
        if columns == 0 || !columns.is_multiple_of(self.block_width()) {
            return Err(Error::Malformed(
                "invalid projection activation width".into(),
            ));
        }
        Ok(ActivationRow {
            encoding: self,
            columns,
        })
    }
}

impl ActivationRow {
    pub const fn encoding(self) -> ActivationEncoding {
        self.encoding
    }

    pub const fn blocks(self) -> usize {
        self.columns / self.encoding.block_width()
    }
}

impl ProjectionContract {
    pub fn activation_row(
        self,
        weights: StoredTensorEncoding,
        columns: usize,
    ) -> Result<ActivationRow> {
        self.activation(weights)?.row(columns)
    }

    /// Source pairing only. Shape, source ownership, backend and implementation
    /// checks remain mandatory; a known pairing does not grant kernel support.
    pub fn activation(self, weights: StoredTensorEncoding) -> Result<ActivationEncoding> {
        match self {
            Self::Source => Ok(match weights {
                StoredTensorEncoding::F8E4M3
                | StoredTensorEncoding::Quantized(QuantScheme::NvFp4) => {
                    return Err(Error::Unsupported(
                        "projection requires an explicit scale contract".into(),
                    ));
                }
                StoredTensorEncoding::I64 => {
                    return Err(Error::Unsupported(
                        "integer source buffer has no projection activation codec".into(),
                    ));
                }
                StoredTensorEncoding::Scalar(_) => {
                    ActivationEncoding::Scalar(ActivationPrecision::F32)
                }
                StoredTensorEncoding::Quantized(
                    QuantScheme::Q1_0
                    | QuantScheme::Q2_0
                    | QuantScheme::Iq4Nl
                    | QuantScheme::MxFp4
                    | QuantScheme::Q5_0
                    | QuantScheme::Q4_0
                    | QuantScheme::Q8_0,
                ) => ActivationEncoding::GgmlQ8_0,
                StoredTensorEncoding::Quantized(QuantScheme::Q4_1 | QuantScheme::Q5_1) => {
                    ActivationEncoding::GgmlQ8_1
                }
                StoredTensorEncoding::Quantized(
                    QuantScheme::Q2K
                    | QuantScheme::Q3K
                    | QuantScheme::Iq2Xxs
                    | QuantScheme::Iq2Xs
                    | QuantScheme::Iq3Xxs
                    | QuantScheme::Iq1S
                    | QuantScheme::Iq3S
                    | QuantScheme::Iq2S
                    | QuantScheme::Iq1M
                    | QuantScheme::Iq4Xs
                    | QuantScheme::Tq1_0
                    | QuantScheme::Tq2_0
                    | QuantScheme::Q4K
                    | QuantScheme::Q5K
                    | QuantScheme::Q6K,
                ) => ActivationEncoding::GgmlQ8K,
            }),
            Self::TorchCpuBf16Avx2 => {
                if weights != StoredTensorEncoding::Scalar(ScalarDType::Bf16) {
                    return Err(Error::Unsupported(
                        "CPU BF16 AVX2 profile requires BF16 source rows".into(),
                    ));
                }
                Ok(ActivationEncoding::Scalar(
                    ActivationPrecision::Bf16WidenedF32,
                ))
            }
        }
    }
}

/// Finite greedy readout: first numeric maximum, including ±0 ties.
/// Returns the original selected value, without normalizing its bits.
pub fn greedy_finite(logits: &[f32]) -> Result<(u32, f32)> {
    if logits.is_empty() || u32::try_from(logits.len()).is_err() {
        return Err(Error::Limit("greedy vocabulary extent".into()));
    }
    let mut best = 0;
    for (i, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::State("greedy requires finite logits".into()));
        }
        if value > logits[best] {
            best = i;
        }
    }
    Ok((best as u32, logits[best]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_scan_covers_signed_extremes_and_unaligned_tails() {
        assert!(all_finite_f32(&[]));
        let mut values = [
            0.0,
            -0.0,
            f32::MAX,
            f32::MIN,
            f32::from_bits(1),
            -f32::from_bits(1),
        ]
        .repeat(176);
        for len in [33, 1024, values.len() - 1] {
            let row = &mut values[1..=len];
            assert!(all_finite_f32(row));
            for i in [0, len / 2, len - 1] {
                let saved = row[i];
                for bad in [
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                    f32::from_bits(0xff80_0001),
                ] {
                    row[i] = bad;
                    assert!(!all_finite_f32(row));
                }
                row[i] = saved;
            }
        }
    }

    #[test]
    fn widened_bf16_rejects_nonfinite_and_noncanonical_words() {
        let precision = ActivationPrecision::Bf16WidenedF32;
        let mut row = [f32::from_bits(0xff7f_0000); 513];
        for i in [0, 512] {
            for v in [f32::INFINITY, f32::from_bits(0xffc0_0000), 1.0f32.next_up()] {
                row[i] = v;
                assert!(precision.validate_values(&row).is_err());
            }
            row[i] = -0.0;
            precision.validate_values(&row).unwrap();
        }
    }

    #[test]
    fn finite_greedy_preserves_first_numeric_tie_and_source_bits() {
        for values in [[-0.0, 0.0], [0.0, -0.0], [3.0, 3.0]] {
            let (id, maximum) = greedy_finite(&values).unwrap();
            assert_eq!(id, 0);
            assert_eq!(maximum.to_bits(), values[0].to_bits());
        }
        assert_eq!(greedy_finite(&[-2.0, 4.0, 4.0]).unwrap(), (1, 4.0));
        for values in [
            &[][..],
            &[f32::NAN, 1.0],
            &[1.0, f32::INFINITY],
            &[f32::NEG_INFINITY],
        ] {
            assert!(greedy_finite(values).is_err());
        }
    }

    #[test]
    fn source_storage_does_not_select_the_numerical_profile() {
        let weights = StoredTensorEncoding::Scalar(ScalarDType::Bf16);
        assert_eq!(
            ProjectionContract::Source.activation(weights).unwrap(),
            ActivationEncoding::Scalar(ActivationPrecision::F32)
        );
        assert_eq!(
            ProjectionContract::TorchCpuBf16Avx2
                .activation(weights)
                .unwrap(),
            ActivationEncoding::Scalar(ActivationPrecision::Bf16WidenedF32)
        );
        for dtype in [ScalarDType::F32, ScalarDType::F16] {
            assert!(matches!(
                ProjectionContract::TorchCpuBf16Avx2
                    .activation(StoredTensorEncoding::Scalar(dtype)),
                Err(Error::Unsupported(_))
            ));
        }
        for (scheme, expected) in [
            (QuantScheme::Q4_0, ActivationEncoding::GgmlQ8_0),
            (QuantScheme::Q4_1, ActivationEncoding::GgmlQ8_1),
            (QuantScheme::Q8_0, ActivationEncoding::GgmlQ8_0),
            (QuantScheme::Q6K, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Q4K, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Q5K, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Q1_0, ActivationEncoding::GgmlQ8_0),
            (QuantScheme::Q2_0, ActivationEncoding::GgmlQ8_0),
            (QuantScheme::Q2K, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Q3K, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Iq4Nl, ActivationEncoding::GgmlQ8_0),
            (QuantScheme::Iq4Xs, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Tq1_0, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Tq2_0, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Q5_0, ActivationEncoding::GgmlQ8_0),
            (QuantScheme::Q5_1, ActivationEncoding::GgmlQ8_1),
            (QuantScheme::Iq2Xxs, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Iq2Xs, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Iq3Xxs, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Iq1S, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Iq3S, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Iq2S, ActivationEncoding::GgmlQ8K),
            (QuantScheme::Iq1M, ActivationEncoding::GgmlQ8K),
            (QuantScheme::MxFp4, ActivationEncoding::GgmlQ8_0),
        ] {
            let storage = StoredTensorEncoding::Quantized(scheme);
            assert_eq!(
                ProjectionContract::Source.activation(storage).unwrap(),
                expected
            );
            assert!(matches!(
                ProjectionContract::TorchCpuBf16Avx2.activation(storage),
                Err(Error::Unsupported(_))
            ));
        }
    }
}
