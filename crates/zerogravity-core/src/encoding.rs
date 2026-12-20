//! Stored bytes, not activation arithmetic or execution eligibility.
use crate::{Error, Result};

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum ScalarDType {
    F32,
    F16,
    Bf16,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum QuantScheme {
    Q4_0,
    Q4_1,
    Q8_0,
    Q6K,
    Q4K,
    Q5K,
    Q1_0,
    Q2_0,
    Q2K,
    Q3K,
    Iq4Nl,
    Iq4Xs,
    Tq1_0,
    Tq2_0,
    Q5_0,
    Q5_1,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq3S,
    Iq2S,
    Iq1M,
    MxFp4,
    NvFp4,
}

// Declaration order preserves source encoding ordering in inventories.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum StoredTensorEncoding {
    Scalar(ScalarDType),
    Quantized(QuantScheme),
    /// Original integer buffers (e.g. BERT position IDs), not activation
    /// precision and never a floating-point or quantized projection codec.
    I64,
    /// E4M3FN codes (SafeTensors or GGML). Scale convention belongs to the model,
    /// not the raw plane; never infer a standalone matrix from the dtype.
    F8E4M3,
}

impl std::fmt::Debug for StoredTensorEncoding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Preserve source diagnostics independently of the scalar/quant split.
        match self {
            Self::Scalar(dtype) => std::fmt::Debug::fmt(dtype, f),
            Self::Quantized(scheme) => std::fmt::Debug::fmt(scheme, f),
            Self::I64 => f.write_str("I64"),
            Self::F8E4M3 => f.write_str("F8E4M3"),
        }
    }
}

impl StoredTensorEncoding {
    pub fn name(self) -> &'static str {
        match self {
            Self::Scalar(ScalarDType::F32) => "F32",
            Self::Scalar(ScalarDType::F16) => "F16",
            Self::Scalar(ScalarDType::Bf16) => "BF16",
            Self::Quantized(QuantScheme::Q4_0) => "Q4_0",
            Self::Quantized(QuantScheme::Q4_1) => "Q4_1",
            Self::Quantized(QuantScheme::Q6K) => "Q6_K",
            Self::Quantized(QuantScheme::Q8_0) => "Q8_0",
            Self::Quantized(QuantScheme::Q4K) => "Q4_K",
            Self::Quantized(QuantScheme::Q5K) => "Q5_K",
            Self::Quantized(QuantScheme::Q1_0) => "Q1_0",
            Self::Quantized(QuantScheme::Q2_0) => "Q2_0",
            Self::Quantized(QuantScheme::Q2K) => "Q2_K",
            Self::Quantized(QuantScheme::Q3K) => "Q3_K",
            Self::Quantized(QuantScheme::Iq4Nl) => "IQ4_NL",
            Self::Quantized(QuantScheme::Iq4Xs) => "IQ4_XS",
            Self::Quantized(QuantScheme::Tq1_0) => "TQ1_0",
            Self::Quantized(QuantScheme::Tq2_0) => "TQ2_0",
            Self::Quantized(QuantScheme::Q5_0) => "Q5_0",
            Self::Quantized(QuantScheme::Q5_1) => "Q5_1",
            Self::Quantized(QuantScheme::Iq2Xxs) => "IQ2_XXS",
            Self::Quantized(QuantScheme::Iq2Xs) => "IQ2_XS",
            Self::Quantized(QuantScheme::Iq3Xxs) => "IQ3_XXS",
            Self::Quantized(QuantScheme::Iq1S) => "IQ1_S",
            Self::Quantized(QuantScheme::Iq3S) => "IQ3_S",
            Self::Quantized(QuantScheme::Iq2S) => "IQ2_S",
            Self::Quantized(QuantScheme::Iq1M) => "IQ1_M",
            Self::Quantized(QuantScheme::MxFp4) => "MXFP4",
            Self::Quantized(QuantScheme::NvFp4) => "NVFP4",
            Self::I64 => "I64",
            Self::F8E4M3 => "F8_E4M3",
        }
    }

    /// (logical elements per block, physical bytes per block).
    pub fn block(self) -> (u64, u64) {
        match self {
            Self::Scalar(ScalarDType::F32) => (1, 4),
            Self::Scalar(ScalarDType::F16) | Self::Scalar(ScalarDType::Bf16) => (1, 2),
            Self::Quantized(QuantScheme::Q4_0) => (32, 18),
            Self::Quantized(QuantScheme::Q4_1) => (32, 20),
            Self::Quantized(QuantScheme::Q6K) => (256, 210),
            Self::Quantized(QuantScheme::Q8_0) => (32, 34),
            Self::Quantized(QuantScheme::Q4K) => (256, 144),
            Self::Quantized(QuantScheme::Q5K) => (256, 176),
            Self::Quantized(QuantScheme::Q1_0) => (128, 18),
            Self::Quantized(QuantScheme::Q2_0) => (64, 18),
            Self::Quantized(QuantScheme::Q2K) => (256, 84),
            Self::Quantized(QuantScheme::Q3K) => (256, 110),
            Self::Quantized(QuantScheme::Iq4Nl) => (32, 18),
            Self::Quantized(QuantScheme::Iq4Xs) => (256, 136),
            Self::Quantized(QuantScheme::Tq1_0) => (256, 54),
            Self::Quantized(QuantScheme::Tq2_0) => (256, 66),
            Self::Quantized(QuantScheme::Q5_0) => (32, 22),
            Self::Quantized(QuantScheme::Q5_1) => (32, 24),
            Self::Quantized(QuantScheme::Iq2Xxs) => (256, 66),
            Self::Quantized(QuantScheme::Iq2Xs) => (256, 74),
            Self::Quantized(QuantScheme::Iq3Xxs) => (256, 98),
            Self::Quantized(QuantScheme::Iq1S) => (256, 50),
            Self::Quantized(QuantScheme::Iq3S) => (256, 110),
            Self::Quantized(QuantScheme::Iq2S) => (256, 82),
            Self::Quantized(QuantScheme::Iq1M) => (256, 56),
            Self::Quantized(QuantScheme::MxFp4) => (32, 17),
            Self::Quantized(QuantScheme::NvFp4) => (64, 36),
            Self::I64 => (1, 8),
            Self::F8E4M3 => (1, 1),
        }
    }

    pub fn byte_len(self, elements: u64) -> Result<u64> {
        let (block, bytes) = self.block();
        if !elements.is_multiple_of(block) {
            return Err(Error::Malformed(format!(
                "{} requires an element count divisible by {block}",
                self.name()
            )));
        }
        (elements / block)
            .checked_mul(bytes)
            .ok_or_else(|| Error::Limit("tensor byte size overflow".into()))
    }

    /// GGML weight planes that cannot stand alone. Other matmuls can
    /// also carry an explicit output scale in the GGUF directory.
    pub fn requires_ggml_scale(self) -> bool {
        matches!(self, Self::Quantized(QuantScheme::NvFp4) | Self::F8E4M3)
    }

    pub fn from_ggml(code: u32) -> Result<Self> {
        match code {
            0 => Ok(Self::Scalar(ScalarDType::F32)),
            1 => Ok(Self::Scalar(ScalarDType::F16)),
            2 => Ok(Self::Quantized(QuantScheme::Q4_0)),
            3 => Ok(Self::Quantized(QuantScheme::Q4_1)),
            6 => Ok(Self::Quantized(QuantScheme::Q5_0)),
            7 => Ok(Self::Quantized(QuantScheme::Q5_1)),
            8 => Ok(Self::Quantized(QuantScheme::Q8_0)),
            10 => Ok(Self::Quantized(QuantScheme::Q2K)),
            11 => Ok(Self::Quantized(QuantScheme::Q3K)),
            12 => Ok(Self::Quantized(QuantScheme::Q4K)),
            13 => Ok(Self::Quantized(QuantScheme::Q5K)),
            14 => Ok(Self::Quantized(QuantScheme::Q6K)),
            16 => Ok(Self::Quantized(QuantScheme::Iq2Xxs)),
            17 => Ok(Self::Quantized(QuantScheme::Iq2Xs)),
            18 => Ok(Self::Quantized(QuantScheme::Iq3Xxs)),
            19 => Ok(Self::Quantized(QuantScheme::Iq1S)),
            20 => Ok(Self::Quantized(QuantScheme::Iq4Nl)),
            21 => Ok(Self::Quantized(QuantScheme::Iq3S)),
            22 => Ok(Self::Quantized(QuantScheme::Iq2S)),
            23 => Ok(Self::Quantized(QuantScheme::Iq4Xs)),
            29 => Ok(Self::Quantized(QuantScheme::Iq1M)),
            30 => Ok(Self::Scalar(ScalarDType::Bf16)),
            34 => Ok(Self::Quantized(QuantScheme::Tq1_0)),
            35 => Ok(Self::Quantized(QuantScheme::Tq2_0)),
            39 => Ok(Self::Quantized(QuantScheme::MxFp4)),
            40 => Ok(Self::Quantized(QuantScheme::NvFp4)),
            41 => Ok(Self::Quantized(QuantScheme::Q1_0)),
            42 => Ok(Self::Quantized(QuantScheme::Q2_0)),
            43 => Ok(Self::F8E4M3),
            other => Err(Error::Unsupported(format!(
                "GGUF ggml tensor type {other}: no validated byte codec"
            ))),
        }
    }

    pub fn from_safetensors(code: &str) -> Result<Self> {
        match code {
            "F32" => Ok(Self::Scalar(ScalarDType::F32)),
            "F16" => Ok(Self::Scalar(ScalarDType::F16)),
            "BF16" => Ok(Self::Scalar(ScalarDType::Bf16)),
            "I64" => Ok(Self::I64),
            "F8_E4M3" => Ok(Self::F8E4M3),
            other => Err(Error::Unsupported(format!(
                "safetensors dtype {other}: no validated tensor codec"
            ))),
        }
    }
}

/// Validate complete little-endian F32 source words, including unaligned input.
pub fn f32_bytes_are_finite(bytes: &[u8]) -> bool {
    let (words, tail) = bytes.as_chunks::<4>();
    tail.is_empty()
        && words
            .iter()
            .all(|&word| f32::from_le_bytes(word).is_finite())
}

/// Validate every little-endian BF16 encoding without decoding floating-point values.
pub fn bf16_bytes_are_finite(bytes: &[u8]) -> bool {
    const EXPONENT: u64 = 0x7f80_7f80_7f80_7f80;
    const HIGH: u64 = 0x8000_8000_8000_8000;
    const ONE: u64 = 0x0001_0001_0001_0001;

    let (words, tail) = bytes.as_chunks::<8>();
    words.iter().all(|word| {
        // An all-ones exponent has no missing bits. Set each lane's high
        // bit before subtraction so no borrow can cross a lane boundary.
        let missing = !u64::from_le_bytes(*word) & EXPONENT;
        (((missing | HIGH) - ONE) & HIGH) == HIGH
    }) && tail.len().is_multiple_of(2)
        && tail
            .chunks_exact(2)
            .all(|word| u16::from_le_bytes([word[0], word[1]]) & 0x7f80 != 0x7f80)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_f32_bytes_require_complete_little_endian_words() {
        let mut bytes = vec![1];
        bytes.extend(f32::MAX.to_le_bytes());
        assert!(f32_bytes_are_finite(&bytes[1..]));
        assert!(!f32_bytes_are_finite(&bytes));
        for value in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            bytes.extend(value.to_le_bytes());
            assert!(!f32_bytes_are_finite(&bytes[1..]));
            bytes.truncate(5);
        }
    }

    #[test]
    fn finite_bf16_bytes_match_every_encoding() {
        // Include unaligned storage, all four packed lanes, and the tail.
        let mut bytes = [0u8; 17];
        for bits in 0..=u16::MAX {
            for lane in 0..7 {
                bytes.fill(0);
                let start = 1 + lane * 2;
                bytes[start..start + 2].copy_from_slice(&bits.to_le_bytes());
                assert_eq!(
                    bf16_bytes_are_finite(&bytes[1..15]),
                    bits & 0x7f80 != 0x7f80
                );
            }
        }
        assert!(bf16_bytes_are_finite(&[]));
        assert!(!bf16_bytes_are_finite(&[0]));
    }

    #[test]
    fn exact_source_mapping_names_geometry_and_inventory_order() {
        use {
            QuantScheme::*,
            ScalarDType::*,
            StoredTensorEncoding::{Quantized, Scalar},
        };
        let cases = [
            (0, Scalar(F32), "F32", "F32", (1, 4)),
            (1, Scalar(F16), "F16", "F16", (1, 2)),
            (30, Scalar(Bf16), "BF16", "Bf16", (1, 2)),
            (2, Quantized(Q4_0), "Q4_0", "Q4_0", (32, 18)),
            (3, Quantized(Q4_1), "Q4_1", "Q4_1", (32, 20)),
            (8, Quantized(Q8_0), "Q8_0", "Q8_0", (32, 34)),
            (14, Quantized(Q6K), "Q6_K", "Q6K", (256, 210)),
            (12, Quantized(Q4K), "Q4_K", "Q4K", (256, 144)),
            (13, Quantized(Q5K), "Q5_K", "Q5K", (256, 176)),
            (41, Quantized(Q1_0), "Q1_0", "Q1_0", (128, 18)),
            (42, Quantized(Q2_0), "Q2_0", "Q2_0", (64, 18)),
            (10, Quantized(Q2K), "Q2_K", "Q2K", (256, 84)),
            (11, Quantized(Q3K), "Q3_K", "Q3K", (256, 110)),
            (20, Quantized(Iq4Nl), "IQ4_NL", "Iq4Nl", (32, 18)),
            (23, Quantized(Iq4Xs), "IQ4_XS", "Iq4Xs", (256, 136)),
            (34, Quantized(Tq1_0), "TQ1_0", "Tq1_0", (256, 54)),
            (35, Quantized(Tq2_0), "TQ2_0", "Tq2_0", (256, 66)),
            (6, Quantized(Q5_0), "Q5_0", "Q5_0", (32, 22)),
            (7, Quantized(Q5_1), "Q5_1", "Q5_1", (32, 24)),
            (16, Quantized(Iq2Xxs), "IQ2_XXS", "Iq2Xxs", (256, 66)),
            (17, Quantized(Iq2Xs), "IQ2_XS", "Iq2Xs", (256, 74)),
            (18, Quantized(Iq3Xxs), "IQ3_XXS", "Iq3Xxs", (256, 98)),
            (19, Quantized(Iq1S), "IQ1_S", "Iq1S", (256, 50)),
            (21, Quantized(Iq3S), "IQ3_S", "Iq3S", (256, 110)),
            (22, Quantized(Iq2S), "IQ2_S", "Iq2S", (256, 82)),
            (29, Quantized(Iq1M), "IQ1_M", "Iq1M", (256, 56)),
            (39, Quantized(MxFp4), "MXFP4", "MxFp4", (32, 17)),
            (40, Quantized(NvFp4), "NVFP4", "NvFp4", (64, 36)),
            (
                43,
                StoredTensorEncoding::F8E4M3,
                "F8_E4M3",
                "F8E4M3",
                (1, 1),
            ),
        ];
        for &(code, encoding, name, debug, (block, bytes)) in &cases {
            assert_eq!(StoredTensorEncoding::from_ggml(code).unwrap(), encoding);
            assert_eq!(encoding.name(), name);
            assert_eq!(format!("{encoding:?}"), debug);
            assert_eq!(encoding.block(), (block, bytes));
            assert_eq!(encoding.byte_len(0).unwrap(), 0);
            assert_eq!(encoding.byte_len(block).unwrap(), bytes);
            assert_eq!(encoding.byte_len(256).unwrap(), 256 / block * bytes);
            if block > 1 {
                assert!(matches!(
                    encoding.byte_len(block - 1),
                    Err(Error::Malformed(_))
                ));
                assert!(matches!(
                    encoding.byte_len(block + 1),
                    Err(Error::Malformed(_))
                ));
            } else {
                assert_eq!(
                    StoredTensorEncoding::from_safetensors(name).unwrap(),
                    encoding
                );
                if bytes > 1 {
                    assert!(matches!(encoding.byte_len(u64::MAX), Err(Error::Limit(_))));
                } else {
                    assert_eq!(encoding.byte_len(u64::MAX).unwrap(), u64::MAX);
                }
            }
        }
        assert!(cases.windows(2).all(|pair| pair[0].1 < pair[1].1));
    }

    #[test]
    fn unknown_and_future_codecs_remain_unavailable() {
        for code in (0..=44).chain([u32::MAX]) {
            if !matches!(code, 0..=3 | 6..=8 | 10..=14 | 16..=23 | 29..=30 | 34..=35 | 39..=43) {
                assert!(matches!(
                    StoredTensorEncoding::from_ggml(code),
                    Err(Error::Unsupported(_))
                ));
            }
        }
        for code in [
            "",
            "f32",
            "F64",
            "F8_E4M3FNUZ",
            "F8_E5M2",
            "I8",
            "Q1",
            "Q2_K",
            "Q3_K",
            "Q4_K",
            "NVFP4",
            "EXL3",
        ] {
            assert!(matches!(
                StoredTensorEncoding::from_safetensors(code),
                Err(Error::Unsupported(_))
            ));
        }
    }
}
