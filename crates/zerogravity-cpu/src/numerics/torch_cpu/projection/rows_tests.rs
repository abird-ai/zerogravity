use super::*;
use crate::accelerator::SourceIdentity;
use zerogravity_core::{
    encoding::{ScalarDType, StoredTensorEncoding},
    source::SourceTensorRef,
};

fn source() -> SourceIdentity {
    SourceIdentity::for_new_allocation().unwrap()
}
fn tensor<'a>(shape: &'a [u64], bytes: &'a [u8]) -> SourceTensorRef<'a> {
    SourceTensorRef {
        kind: StoredTensorEncoding::Scalar(ScalarDType::Bf16),
        shape,
        packed_bytes: bytes,
    }
}
#[test]
fn complete_rows_keep_output_order_and_bf16_precision() {
    let weights = [1.0f32, 2., 3., 4., 5., 6.]
        .into_iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(
        project_bf16_rows(
            source(),
            tensor(&[2, 3], &weights),
            &[1., 2., 3., 4., 5., 6.],
            2
        )
        .unwrap(),
        [14., 32., 32., 77.]
    );
    for rows in [0, 65, usize::MAX] {
        assert!(project_bf16_rows(source(), tensor(&[2, 3], &weights), &[1.; 6], rows).is_err());
    }
    for input in [
        vec![],
        vec![1.; 5],
        vec![f32::INFINITY; 6],
        vec![f32::from_bits(0x3f800001); 6],
    ] {
        assert!(project_bf16_rows(source(), tensor(&[2, 3], &weights), &input, 2).is_err());
    }
    let mut malformed = weights.clone();
    malformed[..2].copy_from_slice(&0x7f80u16.to_le_bytes());
    assert!(matches!(
        project_bf16_rows(source(), tensor(&[2, 3], &malformed), &[0.; 6], 2),
        Err(crate::Error::Malformed(_))
    ));
    assert!(project_bf16_rows(source(), tensor(&[2, 3], &weights[..10]), &[1.; 6], 2).is_err());
}

#[test]
fn shared_rows_match_independent_dots_with_an_odd_token_and_column_tail() {
    let columns = 79;
    let outputs = 257;
    let weights: Vec<_> = (0..outputs * columns)
        .flat_map(|i| {
            let w = (i % 37 - 18) as f32 / 16.0;
            ((w.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect();
    let activation: Vec<_> = (0..3 * columns)
        .map(|i| (i % 17 - 8) as f32 / 32.0)
        .collect();
    let result = project_bf16_rows(
        source(),
        tensor(&[outputs as u64, columns as u64], &weights),
        &activation,
        3,
    )
    .unwrap();
    for (x, y) in activation
        .chunks_exact(columns as usize)
        .zip(result.chunks_exact(outputs as usize))
    {
        for (weight, actual) in weights.chunks_exact(2 * columns as usize).zip(y) {
            let expected = super::super::norm::round_bf16(dot_bf16_cpu_avx2(weight, x)).unwrap();
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn striped_bf16_dots_preserve_unrounded_bits_and_padding() {
    // Cancellation across different exponent ranges exposes a changed FMA tree.
    let bf16 = |i: usize| {
        let mantissa = (i * 73 % 509) as f32 - 254.;
        mantissa * 2f32.powi((i * 53 % 27) as i32 - 21)
    };
    let (outputs, stride) = (33, 36);
    for (rows, columns) in [(4, 1024), (9, 3584)] {
        let weights: Vec<_> = (0..columns * outputs)
            .flat_map(|i| ((bf16(i).to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let input: Vec<_> = (0..columns * rows).map(|i| bf16(17 * i + 3)).collect();
        let mut actual = vec![-1.; (rows - 1) * stride + outputs];
        rows_into(&weights, &input, &mut actual, outputs, columns, stride, Ok).unwrap();
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            let mut channels = weights.chunks_exact(2 * columns);
            let pair = std::array::from_fn(|_| channels.next().unwrap());
            let mut readers = input.chunks_exact(columns);
            let tile =
                std::array::from_fn::<_, 3, _>(|_| readers.next().unwrap().as_chunks::<64>().0);
            // SAFETY: ISA checked above, complete channel and activation blocks.
            for (i, dots) in unsafe { dot_pair(pair, tile) }.into_iter().enumerate() {
                for (r, dot) in dots.into_iter().enumerate() {
                    assert_eq!(actual[r * stride + i].to_bits(), dot.to_bits());
                }
            }
        }
        for (x, y) in input.chunks_exact(columns).zip(actual.chunks(stride)) {
            for (weight, value) in weights.chunks_exact(columns * 2).zip(y) {
                assert_eq!(value.to_bits(), dot_bf16_cpu_avx2(weight, x).to_bits());
            }
            assert!(y[outputs..].iter().all(|&v| v == -1.));
        }
    }
}

#[test]
#[ignore = "requires the independently captured pinned Torch CPU projection archive"]
fn original_linear_rows_are_exact() {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let path = std::env::var("ZG_TORCH_CPU_LINEAR_REFERENCE").expect("original reference path");
    let file = std::fs::File::open(path).unwrap();
    assert_eq!(file.metadata().unwrap().len(), 7_135_232);
    let mut bytes = Vec::new();
    file.take(7_135_233).read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes.len(), 7_135_232);
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        "87060268f5fd936e17218ca33d8a1860a366e408f52ddf7e64c0537989c0611d"
    );
    let mut at = 0;
    let mut take = |n: usize| {
        let value = &bytes[at..at + n];
        at += n;
        value
    };
    assert_eq!(take(8), b"ZGLIN001");
    assert_eq!(u64::from_le_bytes(take(8).try_into().unwrap()), 49);
    let mut words = 0;
    for case in 0..49 {
        let [rows, outputs, columns] = std::array::from_fn(|_| {
            usize::try_from(u64::from_le_bytes(take(8).try_into().unwrap())).unwrap()
        });
        assert!((1..=64).contains(&rows) && outputs <= 33 && columns <= 6144);
        let decode = |raw: &[u8]| {
            raw.chunks_exact(2)
                .map(|v| f32::from_bits(u32::from(u16::from_le_bytes(v.try_into().unwrap())) << 16))
                .collect::<Vec<_>>()
        };
        let input = decode(take(rows * columns * 2));
        let weight = take(outputs * columns * 2);
        let expected = decode(take(rows * outputs * 2));
        let shape = [outputs as u64, columns as u64];
        let actual = project_bf16_rows(source(), tensor(&shape, weight), &input, rows).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (word, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "case={case} word={word}");
        }
        words += actual.len();
    }
    assert_eq!(at, bytes.len());
    eprintln!("SOURCE_LINEAR_CPU_EXACT cases=49 words={words} trained_model=false gpu=false");
}
