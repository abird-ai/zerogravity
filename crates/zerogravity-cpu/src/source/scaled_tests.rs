use super::*;
use crate::codecs::f32_to_f16_rne;
use std::io::Write;
use zerogravity_core::{accelerator::program::GgufScaledProjection, source::TensorSource};

fn q8_block() -> [u8; 34] {
    let mut block = [1; 34];
    block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    block
}

// One unscaled sibling and two dense rows with an optional scale.
fn open(tag: u32, weights: &[u8], companion: &str, scales: &[f32]) -> Result<CpuWeights> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((2 + u64::from(!scales.is_empty())).to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let mut tensor = |name: &str, shape: &[u64], kind: u32, offset: u64| {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend((shape.len() as u32).to_le_bytes());
        bytes.extend(shape.iter().flat_map(|n| n.to_le_bytes()));
        bytes.extend(kind.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    };
    if !scales.is_empty() {
        tensor(companion, &[scales.len() as u64], 0, 0);
    }
    tensor("plain.weight", &[64, 1], 8, 32);
    tensor("w.weight", &[64, 2], tag, 128);
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    let start = bytes.len() + 32;
    bytes.extend(scales.iter().flat_map(|v| v.to_le_bytes()));
    bytes.resize(start, 0);
    bytes.extend(q8_block().repeat(2));
    bytes.resize(start + 96, 0);
    bytes.extend(weights);
    let path = std::env::temp_dir().join(format!("zg-scaled-{}-{tag}.gguf", std::process::id()));
    std::fs::File::create_new(&path)?.write_all(&bytes)?;
    let result = CpuWeights::open(&path);
    std::fs::remove_file(path)?;
    result
}

struct UnscaledProvider;
impl MatVecKernel for UnscaledProvider {
    fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
        panic!("scale would be lost before submission")
    }
}

#[test]
fn scaled_dots_match_ggml_haswell_and_refuse_bare_execution() {
    // ggml_mul_mat_ext: second Q8_0 record has scale F16(23/127),
    // whereas E4M3 multiplies the original F32 input.
    let x: [f32; 64] = std::array::from_fn(|i| [127., 1., 63., 2., 23., 3., 7., 4.][i / 8]);
    let mut nv = [0x21; 36];
    nv[..4].copy_from_slice(&[0x38, 0x40, 0x44, 0x48]);
    let q8 = q8_block();
    let d = f16_to_f32(f32_to_f16_rne(23. / 127.));
    for (tag, row, encoding, expected) in [
        (
            40,
            nv.to_vec(),
            ActivationEncoding::GgmlQ8_0,
            1052. + 3260. * d,
        ),
        (
            43,
            vec![0x38; 64],
            ActivationEncoding::Scalar(ActivationPrecision::F32),
            1840.,
        ),
        (
            8,
            q8.repeat(2),
            ActivationEncoding::GgmlQ8_0,
            1544. + 1640. * d,
        ),
    ] {
        let name = "w.weight";
        let weights = open(tag, &row.repeat(2), "w.scale", &[1.1, 0.2]).unwrap();
        let kind = weights.tensor(name).unwrap().kind;
        let activation = QuantizedActivation::prepare(encoding, &x).unwrap();
        assert_eq!(
            quantization::dot_row_with_activation(kind, &row, &x, &activation),
            expected
        );
        assert_eq!(
            weights.matvec(name, &x).unwrap(),
            [expected * 1.1, expected * 0.2]
        );
        let scalar = open(tag, &row.repeat(2), "w.scale", &[0.1]).unwrap();
        assert_eq!(scalar.matvec(name, &x).unwrap(), [expected * 0.1; 2]);
        let projection = GgufScaledProjection::from_source(&*weights, name)
            .unwrap()
            .unwrap();
        let output = [expected * 1.1, expected * 0.2];
        let negative = x.map(|v| -v);
        // Q8_0 and scaled NVFP4 share one pack. E4M3 needs the original
        // input. Neither the scale nor the output extent crosses a boundary.
        let plain = vec![1544. + 1640. * d];
        let names = ["plain.weight", name, "plain.weight"];
        let siblings =
            crate::runtime::in_worker(|| GgmlBatch::Vector.matvec_siblings(&weights, names, &x))
                .unwrap();
        assert_eq!(siblings, [plain.clone(), output.to_vec(), plain]);
        assert_eq!(
            GgmlBatch::Vector
                .matvec_gguf_scaled(&weights, &projection, &x)
                .unwrap(),
            output
        );
        assert_eq!(
            GgmlBatch::Tiled
                .matmul_gguf_scaled(&weights, &projection, &[&x, &negative])
                .unwrap(),
            [output, output.map(|v| -v)].concat()
        );
        let inputs: [&[f32]; 2] = [&x, &negative];
        let mut tile = SourceBatch::new(&weights, &inputs);
        let expected_rows = [output, output.map(|v| -v)].concat();
        let tail = output.map(|v| -v);
        // A short final tile keeps its input position and its own pack.
        let tiled =
            SourceBatch::map_tiles(&weights, &[&x, &negative, &negative], 2, |tile, range| {
                Ok((range, tile.project_scaled(GgmlBatch::Tiled, &projection)?))
            })
            .unwrap();
        assert_eq!(
            tiled,
            [(0..2, expected_rows.clone()), (2..3, tail.to_vec())]
        );
        assert_eq!(
            tile.project_suffix(GgmlBatch::Tiled, name, 1).unwrap(),
            tail
        );
        // A suffix pack must not supply an earlier row. Once widened the
        // same pack can be indexed by the scaled sibling, including row 1.
        assert_eq!(tile.project(GgmlBatch::Tiled, name).unwrap(), expected_rows);
        assert_eq!(
            tile.project_scaled_suffix(GgmlBatch::Tiled, &projection, 1)
                .unwrap(),
            tail
        );
        assert!(
            tile.project_suffix(GgmlBatch::Tiled, name, inputs.len())
                .is_err()
        );
        let foreign = GgufScaledProjection::from_source(&*scalar, name)
            .unwrap()
            .unwrap();
        assert!(tile.project_scaled(GgmlBatch::Vector, &foreign).is_err());
        assert_eq!(
            tile.project_scaled(GgmlBatch::Vector, &projection).unwrap(),
            expected_rows
        );
        assert!(projection.bind_source(&*scalar).is_err());
        assert!(weights.matvec_fp32_reference(name, &x).is_err());
        assert!(
            weights
                .matvec_with(name, &x, Some(&UnscaledProvider))
                .is_err()
        );
        assert!(weights.embedding_region(0, name).is_err());
        assert!(TensorSource::tensor(&*weights, name).is_err());
        if tag != 8 {
            assert!(ProjectionContract::Source.activation(kind).is_err());
            assert!(open(tag, &row.repeat(2), "", &[]).is_err());
        }
    }
    for code in [127, 128, 255] {
        nv[3] = code;
        assert!(open(40, &nv.repeat(2), "w.scale", &[1.]).is_err());
    }
    assert!(open(43, &[0xff; 128], "w.scale", &[1.]).is_err());
    assert!(open(43, &[0; 127], "w.scale", &[1.]).is_err());
    assert!(open(8, &q8.repeat(4), "other.scale", &[1.]).is_err());
    assert!(open(8, &q8.repeat(4), "w.input_scale", &[1.]).is_err());
    assert!(open(8, &q8.repeat(4), "w.scale", &[1.; 3]).is_err());
    assert!(open(8, &q8.repeat(4), "w.scale", &[1., f32::NAN]).is_err());
}
