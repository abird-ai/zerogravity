use super::dequantize;
use crate::Error;
use zerogravity_core::encoding::{QuantScheme, ScalarDType, StoredTensorEncoding};

#[test]
fn scalar_decode_preserves_special_value_bits() {
    let f32_words = [0u32, 0x8000_0000, 1, 0x7f80_0000, 0xff80_0000, 0x7fc1_2345];
    let f32_bytes: Vec<_> = f32_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let decoded = dequantize(
        StoredTensorEncoding::Scalar(ScalarDType::F32),
        &f32_bytes,
        f32_words.len(),
    )
    .unwrap();
    assert_eq!(
        decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        f32_words
    );

    let bf16_words = [0u16, 0x8000, 1, 0x7f80, 0xff80, 0x7fc1, 0xff81];
    let bf16_bytes: Vec<_> = bf16_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let decoded = dequantize(
        StoredTensorEncoding::Scalar(ScalarDType::Bf16),
        &bf16_bytes,
        bf16_words.len(),
    )
    .unwrap();
    assert_eq!(
        decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        bf16_words.map(|word| u32::from(word) << 16)
    );

    let f16_words = [0u16, 0x8000, 1, 0x7c00, 0xfc00, 0x7e01, 0xfc01];
    let f16_bytes: Vec<_> = f16_words
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect();
    let decoded = dequantize(
        StoredTensorEncoding::Scalar(ScalarDType::F16),
        &f16_bytes,
        f16_words.len(),
    )
    .unwrap();
    assert_eq!(
        decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [
            0,
            0x8000_0000,
            0x3380_0000,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_2000,
            0xff80_2000
        ]
    );
}

#[test]
fn q4_1_offset_and_q6_k_signed_scales_keep_source_lane_order() {
    let mut q4 = [0xf2; 20];
    q4[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
    q4[2..4].copy_from_slice(&0xbc00u16.to_le_bytes()); // -1
    let decoded = dequantize(StoredTensorEncoding::Quantized(QuantScheme::Q4_1), &q4, 32).unwrap();
    assert_eq!(&decoded[..16], &[0.0; 16]);
    assert_eq!(&decoded[16..], &[6.5; 16]);

    let mut q6 = [0u8; 210];
    q6[..128].fill(0x21);
    q6[128..192].fill(0xe4);
    for half in 0..2 {
        q6[192 + half * 8..200 + half * 8].copy_from_slice(&[1, 255, 2, 254, 3, 253, 4, 252]);
    }
    q6[208..].copy_from_slice(&0x3c00u16.to_le_bytes()); // 1
    let decoded = dequantize(StoredTensorEncoding::Quantized(QuantScheme::Q6K), &q6, 256).unwrap();
    let expected = [-31.0, 31.0, -30.0, 30.0, 6.0, -6.0, 72.0, -72.0];
    for half in decoded.chunks_exact(128) {
        for (lane, expected) in half.chunks_exact(16).zip(expected) {
            assert_eq!(lane, &[expected; 16]);
        }
    }
}

#[test]
fn low_bit_layouts_distinguish_consecutive_codes_and_k_planes() {
    use StoredTensorEncoding::Quantized;
    let mut small = [0xe4; 18];
    small[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    let q1 = dequantize(Quantized(QuantScheme::Q1_0), &small, 128).unwrap();
    assert_eq!(q1, [-1., -1., 1., -1., -1., 1., 1., 1.].repeat(16));
    let q2 = dequantize(Quantized(QuantScheme::Q2_0), &small, 64).unwrap();
    assert_eq!(q2, [-1., 0., 1., 2.].repeat(16));

    let mut q2 = [0xe4; 84];
    q2[..16].fill(0x32);
    q2[80..].copy_from_slice(&[0, 0x3c, 0, 0x38]); // d=1, dmin=0.5
    let decoded = dequantize(Quantized(QuantScheme::Q2K), &q2, 256).unwrap();
    for (g, codes) in decoded.chunks_exact(32).enumerate() {
        assert_eq!(codes, &[2. * (g % 4) as f32 - 1.5; 32]);
    }

    let mut q3 = [0xe4; 110];
    q3[..32].fill(0xaa);
    q3[96..104].fill(0x21);
    q3[104..108].fill(0xaa); // scales +1 then +2
    q3[108..].copy_from_slice(&0x3c00u16.to_le_bytes());
    let decoded = dequantize(Quantized(QuantScheme::Q3K), &q3, 256).unwrap();
    for (codes, value) in decoded
        .chunks_exact(32)
        .zip([-4., 1., -2., 3., -8., 2., -4., 6.])
    {
        assert_eq!(codes, &[value; 32]);
    }
}

#[test]
fn nonlinear_and_ternary_codes_preserve_scale_and_tail_layouts() {
    use StoredTensorEncoding::Quantized;
    let mut w = [0xf0; 136];
    w[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    let nl = dequantize(Quantized(QuantScheme::Iq4Nl), &w[..18], 32).unwrap();
    assert_eq!(&nl[..16], &[-127.; 16]);
    assert_eq!(&nl[16..], &[113.; 16]);
    w[2..4].fill(0xaa);
    w[4..8].fill(0xf1);
    let xs = dequantize(Quantized(QuantScheme::Iq4Xs), &w, 256).unwrap();
    for (i, group) in xs.chunks_exact(32).enumerate() {
        let scale = if i % 2 == 0 { 1. } else { 15. };
        assert_eq!(&group[..16], &[-127. * scale; 16]);
        assert_eq!(&group[16..], &[113. * scale; 16]);
    }
    let mut w = [0; 54];
    w[0] = 86;
    w[32] = 171;
    w[48] = 128;
    w[52..].copy_from_slice(&0x3c00u16.to_le_bytes());
    let t = dequantize(Quantized(QuantScheme::Tq1_0), &w, 256).unwrap();
    assert_eq!((t[0], t[32], t[160], t[176]), (0., -1., 1., -1.));
    assert!(t[240..].iter().step_by(4).all(|&x| x == 0.));
    let mut w = [0x24; 66];
    w[64..].copy_from_slice(&0x3c00u16.to_le_bytes());
    let t = dequantize(Quantized(QuantScheme::Tq2_0), &w, 256).unwrap();
    assert_eq!((t[0], t[32], t[64], t[96]), (-1., 0., 1., -1.));
}

#[test]
fn every_codec_rejects_truncated_and_excess_bytes() {
    use {QuantScheme::*, StoredTensorEncoding::Quantized};
    for encoding in [
        StoredTensorEncoding::Scalar(ScalarDType::F32),
        StoredTensorEncoding::Scalar(ScalarDType::F16),
        StoredTensorEncoding::Scalar(ScalarDType::Bf16),
        Quantized(Q4_0),
        Quantized(Q4_1),
        Quantized(Q4K),
        Quantized(Q5K),
        Quantized(Q1_0),
        Quantized(Q2_0),
        Quantized(Q2K),
        Quantized(Q3K),
        Quantized(Iq4Nl),
        Quantized(Iq4Xs),
        Quantized(Tq1_0),
        Quantized(Tq2_0),
        Quantized(Q5_0),
        Quantized(Q5_1),
        Quantized(Iq2Xxs),
        Quantized(Iq2Xs),
        Quantized(Iq3Xxs),
        Quantized(Iq1S),
        Quantized(Iq3S),
        Quantized(Iq2S),
        Quantized(Iq1M),
        Quantized(MxFp4),
        Quantized(Q6K),
        Quantized(Q8_0),
    ] {
        let (elements, bytes) = encoding.block();
        for length in [0, bytes - 1, bytes + 1] {
            assert!(matches!(
                dequantize(encoding, &vec![0; length as usize], elements as usize),
                Err(Error::Malformed(_))
            ));
        }
        assert_eq!(
            dequantize(encoding, &vec![0; bytes as usize], elements as usize)
                .unwrap()
                .len(),
            elements as usize
        );
        assert!(dequantize(encoding, &[], 0).unwrap().is_empty());
    }
}

#[test]
fn every_quantized_scale_and_offset_rejects_nonfinite_values() {
    use {QuantScheme::*, StoredTensorEncoding::Quantized};
    let mut m = [0; 56];
    m[53] = 0xc0;
    m[55] = 0x70; // IQ1_M split base = +infinity
    assert!(dequantize(Quantized(Iq1M), &m, 256).is_err());
    let mut mx = [0; 17];
    mx[0] = 255;
    assert!(dequantize(Quantized(MxFp4), &mx, 32).is_err());
    for (scheme, offsets) in [
        (QuantScheme::Q4_0, &[0][..]),
        (QuantScheme::Q4_1, &[0, 2][..]),
        (QuantScheme::Q4K, &[0, 2][..]),
        (QuantScheme::Q5K, &[0, 2][..]),
        (QuantScheme::Q1_0, &[0][..]),
        (QuantScheme::Q2_0, &[0][..]),
        (QuantScheme::Q2K, &[80, 82][..]),
        (QuantScheme::Q3K, &[108][..]),
        (QuantScheme::Iq4Nl, &[0][..]),
        (QuantScheme::Iq4Xs, &[0][..]),
        (QuantScheme::Tq1_0, &[52][..]),
        (QuantScheme::Tq2_0, &[64][..]),
        (QuantScheme::Q5_0, &[0][..]),
        (QuantScheme::Q5_1, &[0, 2][..]),
        (QuantScheme::Iq2Xxs, &[0][..]),
        (QuantScheme::Iq2Xs, &[0][..]),
        (QuantScheme::Iq3Xxs, &[0][..]),
        (QuantScheme::Iq1S, &[0][..]),
        (QuantScheme::Iq3S, &[0][..]),
        (QuantScheme::Iq2S, &[0][..]),
        (QuantScheme::Q6K, &[208][..]),
        (QuantScheme::Q8_0, &[0][..]),
    ] {
        let encoding = StoredTensorEncoding::Quantized(scheme);
        let (elements, bytes) = encoding.block();
        for &offset in offsets {
            for bits in [0x7c00u16, 0xfc00, 0x7e01] {
                let mut data = vec![0; bytes as usize];
                data[offset..offset + 2].copy_from_slice(&bits.to_le_bytes());
                assert!(matches!(
                    dequantize(encoding, &data, elements as usize),
                    Err(Error::Malformed(_))
                ));
            }
        }
    }
}
