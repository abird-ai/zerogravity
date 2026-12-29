//! Exact source byte codecs, independent of model and execution eligibility.

pub mod bf16_tile;
#[cfg(test)]
mod exact_tests;
pub mod iq;
pub mod low_bit;
mod q4;
mod q6;
mod q8;

pub use q4::AffineKBlock;

use crate::{Error, Result};
use zerogravity_core::encoding::StoredTensorEncoding;

/// F8_E4M3 (E4M3FN, bias 7). Both signed zeros, finite
/// exponent 15 except ±0x7f. This decodes a code, not a scaled weight.
#[inline]
pub fn e4m3fn_to_f32(code: u8) -> f32 {
    const VALUES: [f32; 256] = {
        let mut values = [0.0; 256];
        let mut i = 0;
        while i < 256 {
            let magnitude = (i & 127) as u32;
            let bits = match magnitude {
                0..=7 => (magnitude as f32 / 512.0).to_bits(),
                127 => f32::NAN.to_bits(),
                _ => (120 << 23) + (magnitude << 20),
            };
            values[i] = f32::from_bits(bits | ((i as u32 & 128) << 24));
            i += 1;
        }
        values
    };
    VALUES[code as usize]
}

/// GGUF lookup/gather order, not the post-dot projection epilogue.
pub(crate) fn scaled_e4m3fn(bytes: &[u8], scale: f32) -> impl Iterator<Item = f32> + '_ {
    bytes.iter().map(move |&b| e4m3fn_to_f32(b) * scale)
}

/// Decodes IEEE binary16 exactly into f32, including subnormals and NaN/Inf.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exp = (bits >> 10) & 0x1f;
    let mant = u32::from(bits & 0x03ff);
    let word = match exp {
        0 if mant == 0 => sign,
        0 => {
            let mut m = mant;
            let mut e = 127i32 - 14;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (mant << 13),
        _ => sign | ((u32::from(exp) + 112) << 23) | (mant << 13),
    };
    f32::from_bits(word)
}

/// Reference decoding, intended for correctness fixtures rather than speed.
/// Q4_0 has 16 low-nibble values followed by 16 high-nibble values per block.
pub fn dequantize(kind: StoredTensorEncoding, data: &[u8], elements: usize) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    decode(kind, data, elements, &mut out)?;
    Ok(out)
}

/// Reuse one private decode buffer across gathered rows.
pub(crate) fn decode(
    kind: StoredTensorEncoding,
    data: &[u8],
    elements: usize,
    out: &mut Vec<f32>,
) -> Result<()> {
    if kind.requires_ggml_scale() {
        return Err(Error::Unsupported("weights require explicit scales".into()));
    }
    if kind == StoredTensorEncoding::I64 {
        return Err(Error::Unsupported(
            "I64 source buffer is not a floating weight".into(),
        ));
    }
    let expected = kind.byte_len(elements as u64)?;
    if data.len() as u64 != expected {
        return Err(Error::Malformed(format!(
            "{} expected {expected} bytes, got {}",
            kind.name(),
            data.len()
        )));
    }
    out.try_reserve_exact(elements)
        .map_err(|_| Error::Limit("reference tensor allocation failed".into()))?;
    use iq::Grid;
    use zerogravity_core::encoding::{QuantScheme::*, StoredTensorEncoding::Quantized};
    match kind {
        StoredTensorEncoding::I64 | StoredTensorEncoding::F8E4M3 | Quantized(NvFp4) => {
            unreachable!("standalone codec checked before allocation")
        }
        StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F32) => {
            for b in data.chunks_exact(4) {
                out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
        }
        StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::F16)
        | StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16) => {
            for b in data.chunks_exact(2) {
                let bits = u16::from_le_bytes([b[0], b[1]]);
                out.push(
                    if kind
                        == StoredTensorEncoding::Scalar(
                            zerogravity_core::encoding::ScalarDType::F16,
                        )
                    {
                        f16_to_f32(bits)
                    } else {
                        f32::from_bits(u32::from(bits) << 16)
                    },
                );
            }
        }
        Quantized(Q5_0) => low_bit::decode_finite(out, low_bit::q5::<22>(data.as_chunks().0))?,
        Quantized(Q5_1) => low_bit::decode_finite(out, low_bit::q5::<24>(data.as_chunks().0))?,
        Quantized(Iq2Xxs) => low_bit::decode_finite(out, iq::Iq2Xxs.values(data.as_chunks().0))?,
        Quantized(Iq2Xs) => low_bit::decode_finite(out, iq::Iq2Xs.values(data.as_chunks().0))?,
        Quantized(Iq3Xxs) => low_bit::decode_finite(out, iq::Iq3Xxs.values(data.as_chunks().0))?,
        Quantized(Iq1S) => low_bit::decode_finite(out, iq::Iq1S.values(data.as_chunks().0))?,
        Quantized(Iq3S) => low_bit::decode_finite(out, iq::Iq3S.values(data.as_chunks().0))?,
        Quantized(Iq2S) => low_bit::decode_finite(out, iq::Iq2S.values(data.as_chunks().0))?,
        Quantized(Iq1M) => low_bit::decode_finite(out, iq::Iq1M.values(data.as_chunks().0))?,
        Quantized(MxFp4) => low_bit::decode_finite(out, low_bit::mxfp4(data.as_chunks().0))?,
        Quantized(Q1_0) => low_bit::decode_finite(out, low_bit::q1_0(data.as_chunks().0))?,
        Quantized(Q2_0) => low_bit::decode_finite(out, low_bit::q2_0(data.as_chunks().0))?,
        Quantized(Q2K) => low_bit::decode_finite(out, low_bit::q2_k(data.as_chunks().0))?,
        Quantized(Q3K) => low_bit::decode_finite(out, low_bit::q3_k(data.as_chunks().0))?,
        Quantized(Iq4Nl) => low_bit::decode_finite(out, low_bit::iq4_nl(data.as_chunks().0))?,
        Quantized(Iq4Xs) => low_bit::decode_finite(out, low_bit::iq4_xs(data.as_chunks().0))?,
        Quantized(Tq1_0) => low_bit::decode_finite(out, low_bit::tq1_0(data.as_chunks().0))?,
        Quantized(Tq2_0) => low_bit::decode_finite(out, low_bit::tq2_0(data.as_chunks().0))?,
        Quantized(Q8_0) => q8::decode_q8_0(data, out)?,
        Quantized(Q4_0) => q4::decode_q4_0(data, out)?,
        Quantized(Q4_1) => q4::decode_q4_1(data, out)?,
        Quantized(Q6K) => q6::decode_q6_k(data, out)?,
        Quantized(Q4K) => {
            q4::decode_affine_k(data.as_chunks::<144>().0.iter().map(AffineKBlock::q4), out)?
        }
        Quantized(Q5K) => {
            q4::decode_affine_k(data.as_chunks::<176>().0.iter().map(AffineKBlock::q5), out)?
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3fn_signed_zero_subnormals_and_extended_finite_range() {
        for (code, expected) in [
            (0, 0.0f32),
            (1, 1.0 / 512.0),
            (7, 7.0 / 512.0),
            (8, 1.0 / 64.0),
            (0x38, 1.0),
            (0x78, 256.0),
            (0x7e, 448.0),
        ] {
            assert_eq!(e4m3fn_to_f32(code).to_bits(), expected.to_bits());
            assert_eq!(e4m3fn_to_f32(code | 128).to_bits(), (-expected).to_bits());
        }
        assert!(e4m3fn_to_f32(127).is_nan() && e4m3fn_to_f32(255).is_nan());
        assert!(dequantize(StoredTensorEncoding::F8E4M3, &[0x38], 1).is_err());
    }

    #[test]
    fn f16_specials_subnormal_and_normal() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
    }

    #[test]
    fn dequantize_floats_and_blocks() {
        let raw = [0x80, 0x3f, 0x80, 0xbf];
        assert_eq!(
            dequantize(
                StoredTensorEncoding::Scalar(zerogravity_core::encoding::ScalarDType::Bf16),
                &raw,
                2
            )
            .unwrap(),
            [1.0, -1.0]
        );
        let mut q8 = vec![0x00, 0x3c];
        q8.extend([0x80, 0x7f]);
        q8.extend([0u8; 30]);
        assert_eq!(
            &dequantize(
                StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q8_0),
                &q8,
                32
            )
            .unwrap()[..2],
            &[-128.0, 127.0]
        );
        let mut q4 = vec![0x00, 0x3c];
        q4.extend([0x80; 16]);
        let values = dequantize(
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0),
            &q4,
            32,
        )
        .unwrap();
        assert_eq!(&values[..16], &[-8.0; 16]);
        assert_eq!(&values[16..], &[0.0; 16]);
        let mut q4k = [0u8; 144];
        // d = 1, dmin = 0.5; first 32 elements: 2*3 - 4*0.5 = 4.
        q4k[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        q4k[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        q4k[4] = 2;
        q4k[8] = 4;
        q4k[16..48].fill(0x53);
        let data = dequantize(
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4K),
            &q4k,
            256,
        )
        .unwrap();
        assert_eq!(&data[..32], &[4.0; 32]);
        assert_eq!(&data[32..64], &[0.0; 32]);
        // Packed 6-bit group high bits (group index 4).
        q4k[4] = 0b0100_0000;
        q4k[8] = 0b1000_0000;
        q4k[12] = 0b0010_0110;
        q4k[80..112].fill(0x33);
        let data = dequantize(
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4K),
            &q4k,
            256,
        )
        .unwrap();
        assert_eq!(&data[128..160], &[49.0; 32]);

        let mut q5k = [0u8; 176];
        q5k[..16].copy_from_slice(&q4k[..16]);
        q5k[48..].copy_from_slice(&q4k[16..]);
        q5k[17] = 1 << 4; // group 4, position 1: add 16 * 22
        let values = dequantize(
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q5K),
            &q5k,
            256,
        )
        .unwrap();
        assert_eq!(&values[128..131], &[49.0, 401.0, 49.0]);
    }

    #[test]
    fn rejects_truncation_and_invalid_dimensions() {
        assert!(
            dequantize(
                StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q8_0),
                &[0; 3],
                32
            )
            .is_err()
        );
        assert!(
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4_0)
                .byte_len(31)
                .is_err()
        );
        assert!(
            StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q4K)
                .byte_len(u64::MAX)
                .is_err()
        );
        let nv = StoredTensorEncoding::from_ggml(40).unwrap();
        assert!(matches!(
            dequantize(nv, &[0; 36], 64),
            Err(Error::Unsupported(_))
        ));
        let mut q8 = [0u8; 34];
        q8[0..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(
            dequantize(
                StoredTensorEncoding::Quantized(zerogravity_core::encoding::QuantScheme::Q8_0),
                &q8,
                32
            )
            .is_err()
        );
    }
}

/// IEEE binary32 -> binary16, nearest-even, without platform ISA dependence.
/// Used by GGUF's ephemeral quantized-activation codec to reproduce source
/// quant/block semantics on CPUs without an external inference runtime.
pub fn f32_to_f16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) as u16 & 0x8000;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & 0x7fffff;
    if exponent == 255 {
        return sign
            | 0x7c00
            | if fraction == 0 {
                0
            } else {
                ((fraction >> 13) as u16) | 0x0200
            };
    }
    let half_exp = exponent - 127 + 15;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mantissa = fraction | 0x800000;
        let shift = (14 - half_exp) as u32;
        let half = (mantissa + ((1u32 << (shift - 1)) - 1) + ((mantissa >> shift) & 1)) >> shift;
        return sign | half as u16;
    }
    let rounded = fraction + 0x0fff + ((fraction >> 13) & 1);
    if rounded >= 0x800000 {
        return sign | (((half_exp + 1) as u16) << 10);
    }
    sign | ((half_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[cfg(test)]
mod half_roundtrip_tests {
    use super::*;
    #[test]
    fn round_to_even_half_roundtrip_source_activation_scales() {
        let cases = [
            (0.0f32, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-1.0, 0xbc00),
            (65504.0, 0x7bff),
            (2f32.powi(-24), 0x0001),
            (2f32.powi(-25), 0x0000),
            (1.0 + 2f32.powi(-11), 0x3c00),
            (1.0 + 3.0 * 2f32.powi(-11), 0x3c02),
            (f32::INFINITY, 0x7c00),
        ];
        for (x, raw) in cases {
            assert_eq!(f32_to_f16_rne(x), raw, "{x:?}");
        }
        assert_eq!(f32_to_f16_rne(-2f32.powi(-24)), 0x8001);
        assert!(f16_to_f32(f32_to_f16_rne(f32::NAN)).is_nan());
    }
}
