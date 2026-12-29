//! Source-byte embedding gather for single and batched GGUF tokens.
//!
//! No row is dequantized or copied on the host during token execution. The
//! runtime token per request is one resident u32, permitting direct GPU sampler binding.
//! Caller-owned admission, source identity, completion and quarantine remain
//! mandatory; this module neither submits work nor publishes model state.
use crate::quantization::{affine_k, iq4};
use crate::source_float::{round_source, widen_source};
use cubecl::prelude::*;
use zerogravity_core::Error;
use zerogravity_core::Result;
use zerogravity_core::encoding::{QuantScheme, StoredTensorEncoding};

pub(crate) const TOKEN_OUT_OF_RANGE: u32 = 1;
pub(crate) const NONFINITE_SCALE: u32 = 2;
pub(crate) const NONFINITE_OUTPUT: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum EmbeddingCodec {
    Q8_0,
    Q6K,
    Q2K,
    Iq2Xxs,
    Q4K,
    Q5K,
    Iq4Nl,
}

impl TryFrom<StoredTensorEncoding> for EmbeddingCodec {
    type Error = Error;

    fn try_from(kind: StoredTensorEncoding) -> Result<Self> {
        use StoredTensorEncoding::Quantized;
        match kind {
            Quantized(QuantScheme::Q8_0) => Ok(Self::Q8_0),
            Quantized(QuantScheme::Q6K) => Ok(Self::Q6K),
            Quantized(QuantScheme::Q2K) => Ok(Self::Q2K),
            Quantized(QuantScheme::Iq2Xxs) => Ok(Self::Iq2Xxs),
            Quantized(QuantScheme::Q4K) => Ok(Self::Q4K),
            Quantized(QuantScheme::Q5K) => Ok(Self::Q5K),
            _ => Err(Error::Unsupported(format!("GPU embedding codec {kind:?}"))),
        }
    }
}

/// Shared original codec grid, not expanded embedding rows.
pub(crate) fn codebook(kind: StoredTensorEncoding) -> Option<&'static [i8]> {
    match kind {
        StoredTensorEncoding::Quantized(QuantScheme::Iq2Xxs) => {
            zerogravity_artifacts::codecs::iq::codebook(QuantScheme::Iq2Xxs)
        }
        _ => None,
    }
}

/// Shape/admission metadata only; no model-name-specific behavior or source
/// allocation is introduced. Each output channel has one complete status word.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EmbeddingLayout {
    pub source_bytes: usize,
    /// Runtime token, optional grid, FP32 output, and per-output u32 status. Excludes source.
    pub workspace_bytes: usize,
    pub codec: EmbeddingCodec,
}

impl EmbeddingLayout {
    pub fn new(kind: StoredTensorEncoding, vocabulary: usize, width: usize) -> Result<Self> {
        Self::checked(kind, EmbeddingCodec::try_from(kind)?, vocabulary, width)
    }

    /// IQ4_NL is a window gather, not a new resident embedding profile.
    #[cfg(all(feature = "hip-source", target_os = "linux"))]
    pub fn for_window(kind: StoredTensorEncoding, vocabulary: usize, width: usize) -> Result<Self> {
        let codec = match kind {
            StoredTensorEncoding::Quantized(QuantScheme::Iq4Nl) => EmbeddingCodec::Iq4Nl,
            _ => EmbeddingCodec::try_from(kind)?,
        };
        Self::checked(kind, codec, vocabulary, width)
    }

    fn checked(
        kind: StoredTensorEncoding,
        codec: EmbeddingCodec,
        vocabulary: usize,
        width: usize,
    ) -> Result<Self> {
        let (block_width, block_bytes) = kind.block();
        let block_width = block_width as usize;
        if vocabulary == 0
            || width == 0
            || !width.is_multiple_of(block_width)
            || u32::try_from(vocabulary).is_err()
            || u32::try_from(width).is_err()
        {
            return Err(Error::Malformed(
                "source embedding GPU geometry invalid".into(),
            ));
        }
        let blocks_per_row = width / block_width;
        let row_bytes = blocks_per_row
            .checked_mul(block_bytes as usize)
            .ok_or_else(|| Error::Limit("source embedding row byte overflow".into()))?;
        let source_bytes = row_bytes
            .checked_mul(vocabulary)
            .ok_or_else(|| Error::Limit("source embedding byte overflow".into()))?;
        if u32::try_from(source_bytes).is_err() {
            return Err(Error::Limit(
                "source embedding exceeds shader index domain".into(),
            ));
        }
        let workspace_bytes = width
            .checked_mul(8)
            .and_then(|n| n.checked_add(4 + codebook(kind).map_or(0, <[i8]>::len)))
            .ok_or_else(|| Error::Limit("source embedding workspace overflow".into()))?;
        Ok(Self {
            source_bytes,
            workspace_bytes,
            codec,
        })
    }
}

/// Integer-only IEEE binary16 expansion, identical to codecs::f16_to_f32.
/// Half subnormals become normal binary32 values; both zero signs survive.
#[cube]
pub(crate) fn half_to_float(bits: u32) -> f32 {
    let sign = (bits & 0x8000u32) << 16u32;
    let exponent = (bits >> 10u32) & 31u32;
    let mantissa = bits & 0x03ffu32;
    let mut word = sign;
    if exponent == 0u32 {
        if mantissa != 0u32 {
            let mut m = mantissa;
            let mut e = 113i32;
            while (m & 0x0400u32) == 0u32 {
                m <<= 1u32;
                e -= 1i32;
            }
            word |= (u32::cast_from(e) << 23u32) | ((m & 0x03ffu32) << 13u32);
        }
    } else if exponent == 31u32 {
        word |= 0x7f800000u32 | (mantissa << 13u32);
    } else {
        word |= ((exponent + 112u32) << 23u32) | (mantissa << 13u32);
    }
    f32::reinterpret(word)
}

#[cube]
pub(crate) fn signed_byte(byte: u8) -> i32 {
    let value = u32::cast_from(byte);
    let mut signed = i32::cast_from(value);
    if value >= 128u32 {
        signed -= 256i32;
    }
    signed
}

#[cube]
fn signed_value(
    packed: &[u8],
    row: usize,
    i: usize,
    #[comptime] width: usize,
    #[comptime] codec: EmbeddingCodec,
) -> (f32, u32) {
    let (scale_bits, code, local_scale) = if comptime!(codec == EmbeddingCodec::Q6K) {
        let base = (row * (width / 256) + i / 256) * 210;
        let scale_bits =
            u32::cast_from(packed[base + 208]) | (u32::cast_from(packed[base + 209]) << 8u32);
        let half = (i % 256) / 128;
        let group = (i % 128) / 32;
        let lane = i % 32;
        let low = u32::cast_from(packed[base + half * 64 + (group % 2) * 32 + lane]);
        let high = u32::cast_from(packed[base + 128 + half * 32 + lane]);
        let mut nibble = low & 15u32;
        if group >= 2usize {
            nibble = low >> 4u32;
        }
        let code =
            i32::cast_from(nibble | (((high >> u32::cast_from(2 * group)) & 3u32) << 4u32)) - 32i32;
        let local_scale = signed_byte(packed[base + 192 + half * 8 + group * 2 + lane / 16]);
        (scale_bits, code, local_scale)
    } else {
        let nonlinear = comptime!(codec == EmbeddingCodec::Iq4Nl);
        let stride = if nonlinear { 18usize } else { 34usize };
        let base = (row * (width / 32) + i / 32) * stride;
        let scale_bits = u32::cast_from(packed[base]) | (u32::cast_from(packed[base + 1]) << 8u32);
        let code = if nonlinear {
            let byte = u32::cast_from(packed[base + 2 + i % 16]);
            let shift = u32::cast_from(i % 32 / 16) * 4u32;
            iq4::lookup((byte >> shift) & 15u32)
        } else {
            signed_byte(packed[base + 2 + i % 32])
        };
        (scale_bits, code, 1i32)
    };
    if (scale_bits & 0x7c00u32) == 0x7c00u32 {
        (0.0f32, NONFINITE_SCALE)
    } else {
        let d = half_to_float(scale_bits);
        let scale = f32::cast_from(local_scale);
        let value = f32::cast_from(code);
        let sign = (u32::reinterpret(d) ^ u32::reinterpret(scale) ^ u32::reinterpret(value))
            & 0x80000000u32;
        // Q6_K first evaluates d * signed block scale in source F32.
        // This product is exact: binary16 has at most 11 significant
        // bits, and i8 adds at most 7. No physical intermediate store
        // is needed before the final source-rounded code product.
        let decoded = round_source(
            widen_source(d) * widen_source(scale) * widen_source(value),
            sign,
        );
        (decoded, 0u32)
    }
}

#[cube]
fn affine_value(
    packed: &[u8],
    row: usize,
    i: usize,
    #[comptime] width: usize,
    #[comptime] codec: EmbeddingCodec,
) -> (f32, u32) {
    let high_plane = comptime!(codec == EmbeddingCodec::Q5K);
    let stride = if comptime!(codec == EmbeddingCodec::Q2K) {
        84usize
    } else if high_plane {
        176usize
    } else {
        144usize
    };
    let base = (row * (width / 256) + i / 256) * stride;
    let factors = base
        + if comptime!(codec == EmbeddingCodec::Q2K) {
            80usize
        } else {
            0usize
        };
    let d = u32::cast_from(packed[factors]) | (u32::cast_from(packed[factors + 1]) << 8u32);
    let dm = u32::cast_from(packed[factors + 2]) | (u32::cast_from(packed[factors + 3]) << 8u32);
    if (d & 0x7c00u32) == 0x7c00u32 || (dm & 0x7c00u32) == 0x7c00u32 {
        (0.0f32, NONFINITE_SCALE)
    } else {
        let group = i % 256 / 32;
        let (scale, minimum, code) = if comptime!(codec == EmbeddingCodec::Q2K) {
            let pair = u32::cast_from(packed[base + i % 256 / 16]);
            let bits = u32::cast_from(packed[base + 16 + group / 4 * 32 + i % 32]);
            (
                i32::cast_from(pair & 15u32),
                i32::cast_from(pair >> 4u32),
                i32::cast_from((bits >> u32::cast_from(2 * (group % 4))) & 3u32),
            )
        } else {
            let (scale, minimum) = affine_k::factors(packed, base, group);
            let (lo, hi) = affine_k::codes(
                packed,
                base,
                group / 2,
                i % 32,
                comptime!(codec == EmbeddingCodec::Q5K),
            );
            let mut code = lo;
            if group % 2 == 1usize {
                code = hi;
            }
            (scale, minimum, code)
        };
        // Both products are exact in source f32 (11 + 6 + 5 bits). Only
        // (-0) - (+0) yields negative zero, never nonzero cancellation.
        let product = widen_source(half_to_float(d)) * f64::cast_from(scale * code);
        let offset = widen_source(half_to_float(dm)) * f64::cast_from(minimum);
        let sign = (d & !dm & 0x8000u32) << 16u32;
        (round_source(product - offset, sign), 0u32)
    }
}

#[cube]
fn iq2_xxs_value(
    packed: &[u8],
    grid: &[u8],
    row: usize,
    i: usize,
    #[comptime] width: usize,
) -> (f32, u32) {
    let block = (row * (width / 256) + i / 256) * 66;
    let d = u32::cast_from(packed[block]) | (u32::cast_from(packed[block + 1]) << 8u32);
    if (d & 0x7c00u32) == 0x7c00u32 {
        (0.0f32, NONFINITE_SCALE)
    } else {
        let group = block + 2 + (i % 256 / 32) * 8;
        let meta = u32::cast_from(packed[group + 4])
            | (u32::cast_from(packed[group + 5]) << 8u32)
            | (u32::cast_from(packed[group + 6]) << 16u32)
            | (u32::cast_from(packed[group + 7]) << 24u32);
        let part = i % 32 / 8;
        let index = usize::cast_from(packed[group + part]);
        let bits = (meta >> u32::cast_from(7 * part)) & 127u32;
        let signs = bits | ((bits.count_ones() & 1u32) << 7u32);
        let sign = (signs >> u32::cast_from(i % 8)) & 1u32;
        let magnitude = (1u32 + 2u32 * (meta >> 28u32)) * u32::cast_from(grid[index * 8 + i % 8]);
        // Half times odd eighths is exact; round the final code product once.
        let value = widen_source(half_to_float(d)) * 0.125f64 * f64::cast_from(magnitude);
        let rounded = round_source(value, (d & 0x8000u32) << 16u32);
        (
            f32::reinterpret(u32::reinterpret(rounded) ^ (sign << 31u32)),
            0u32,
        )
    }
}

/// Bind the validated source, `batch` resident token IDs and `batch * width`
/// FP32 outputs and u32 statuses. A nonzero status rejects the whole region.
#[cube(launch_unchecked)]
pub(crate) fn gather_quantized(
    packed: &[u8],
    grid: &[u8],
    tokens: &[u32],
    output: &mut [f32],
    status: &mut [u32],
    #[comptime] vocabulary: usize,
    #[comptime] width: usize,
    #[comptime] batch: usize,
    #[comptime] codec: EmbeddingCodec,
) {
    let at = ABSOLUTE_POS;
    if at < batch * width {
        let token = tokens[at / width];
        if token >= u32::cast_from(vocabulary) {
            output[at] = 0.0f32;
            status[at] = TOKEN_OUT_OF_RANGE;
        } else {
            let row = usize::cast_from(token);
            let i = at % width;
            let (decoded, flags) = if comptime!(codec == EmbeddingCodec::Iq2Xxs) {
                iq2_xxs_value(packed, grid, row, i, width)
            } else if comptime!(
                codec == EmbeddingCodec::Q2K
                    || codec == EmbeddingCodec::Q4K
                    || codec == EmbeddingCodec::Q5K
            ) {
                affine_value(packed, row, i, width, codec)
            } else {
                signed_value(packed, row, i, width, codec)
            };
            if (u32::reinterpret(decoded) & 0x7f800000u32) == 0x7f800000u32 {
                output[at] = 0.0f32;
                status[at] = NONFINITE_OUTPUT;
            } else {
                output[at] = decoded;
                status[at] = flags;
            }
        }
    }
}
