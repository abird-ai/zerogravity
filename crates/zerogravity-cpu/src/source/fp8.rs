//! Weight-only SafeTensors E4M3FN × f32. Explicit 128×128 inverse-scale
//! convention, not an activation-quantized W8A8 or vendor FP8 profile.
use super::MAX_MATRIX_ROWS;
use crate::codecs::e4m3fn_to_f32;
use crate::{Error, Result};
use rayon::prelude::*;
use zerogravity_core::encoding::{ScalarDType, StoredTensorEncoding};
use zerogravity_core::source::TensorSource;

const BLOCK: usize = 128;

/// Borrow packed [output,input] codes and their F32 weight_scale_inv grid
/// from one immutable source. No full-size dequantized weight allocation.
pub struct BlockScaledE4M3<'a> {
    codes: &'a [u8],
    scales: &'a [[u8; 4]],
    columns: usize,
    scale_columns: usize,
}

impl<'a> BlockScaledE4M3<'a> {
    /// Caller selects this exact format from the model configuration.
    pub fn bind(source: &'a dyn TensorSource, name: &str) -> Result<Self> {
        if !source.source_identity().is_bound() || !(name == "weight" || name.ends_with(".weight"))
        {
            return Err(Error::Malformed(
                "FP8 projection requires a bound weight".into(),
            ));
        }
        let weight = source.tensor(name)?;
        let grid = source.tensor(&format!("{name}_scale_inv"))?;
        weight.validate()?;
        grid.validate()?;
        if weight.kind != StoredTensorEncoding::F8E4M3
            || grid.kind != StoredTensorEncoding::Scalar(ScalarDType::F32)
        {
            return Err(Error::Unsupported(
                "FP8 projection requires E4M3FN codes and F32 inverse scales".into(),
            ));
        }
        let &[rows, columns] = weight.shape else {
            return Err(Error::Malformed("FP8 matrix rank".into()));
        };
        if rows > MAX_MATRIX_ROWS
            || grid.shape != [rows.div_ceil(BLOCK as u64), columns.div_ceil(BLOCK as u64)]
        {
            return Err(Error::Malformed(
                "FP8 inverse-scale geometry or matrix extent".into(),
            ));
        }
        let scales = grid.packed_bytes.as_chunks::<4>().0;
        if weight.packed_bytes.iter().any(|x| x & 0x7f == 0x7f)
            || scales.iter().any(|&b| {
                let d = f32::from_le_bytes(b);
                !d.is_finite() || d <= 0.0
            })
        {
            return Err(Error::Malformed("invalid FP8 code or inverse scale".into()));
        }
        // Both shapes already close exactly over addressable byte slices.
        Ok(Self {
            codes: weight.packed_bytes,
            scales,
            columns: columns as usize,
            scale_columns: grid.shape[1] as usize,
        })
    }

    /// F32 weight × inverse scale, then ordered F32 multiply-add per column.
    pub fn project(&self, input: &[f32]) -> Result<Vec<f32>> {
        if input.len() != self.columns || !input.iter().all(|v| v.is_finite()) {
            return Err(Error::Malformed("FP8 projection input".into()));
        }
        crate::runtime::record_generic_rayon();
        #[cfg(target_arch = "x86_64")]
        let fma = is_x86_feature_detected!("fma");
        let output: Vec<_> = self
            .codes
            .par_chunks_exact(self.columns)
            .enumerate()
            .map(|(i, row)| {
                let start = (i / BLOCK) * self.scale_columns;
                let scales = &self.scales[start..start + self.scale_columns];
                #[cfg(target_arch = "x86_64")]
                if fma {
                    // SAFETY: runtime feature check above, same rounded dot.
                    return unsafe { dot_fma(row, scales, input) };
                }
                dot(row, scales, input)
            })
            .collect();
        if !output.iter().all(|x| x.is_finite()) {
            return Err(Error::Malformed("nonfinite FP8 projection".into()));
        }
        Ok(output)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn dot_fma(row: &[u8], scales: &[[u8; 4]], input: &[f32]) -> f32 {
    dot(row, scales, input)
}

#[inline(always)]
fn dot(row: &[u8], scales: &[[u8; 4]], input: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for ((codes, x), &bytes) in row.chunks(BLOCK).zip(input.chunks(BLOCK)).zip(scales) {
        let scale = f32::from_le_bytes(bytes);
        for (&code, &value) in codes.iter().zip(x) {
            sum = (e4m3fn_to_f32(code) * scale).mul_add(value, sum);
        }
    }
    sum
}

#[cfg(all(test, feature = "cache", unix))]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::{fs, io::Write, path::Path};
    use zerogravity_artifacts::{
        artifact::Artifact,
        cache::TransferAdmission,
        source_weights::{ExpectedSourceShard, SourceOpenLimits, SourceWeights},
    };
    use zerogravity_core::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};

    fn source(code: u8, scale: f32) -> SourceWeights {
        const FILE: &str = "original.safetensors";
        const N: usize = 129 * 129;
        let header = serde_json::to_vec(&serde_json::json!({
            "proj.weight":{"dtype":"F8_E4M3","shape":[129,129],"data_offsets":[0,N]},
            "proj.weight_scale_inv":{"dtype":"F32","shape":[2,2],"data_offsets":[N,N+16]}
        }))
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(std::iter::repeat_n(code, N));
        for d in [scale, 2.0, 0.5, 4.0] {
            bytes.extend(d.to_le_bytes());
        }
        let index = serde_json::to_vec(&serde_json::json!({
            "metadata":{"total_size":N+16},
            "weight_map":{"proj.weight":FILE,"proj.weight_scale_inv":FILE}
        }))
        .unwrap();
        let path = std::env::temp_dir().join(format!("zg-fp8-{}", std::process::id()));
        let mut file = fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        fs::remove_file(path).unwrap();
        file.write_all(&bytes).unwrap();
        let shard = ExpectedSourceShard::new(
            FILE.into(),
            Artifact::from_file(file, Path::new(FILE)).unwrap(),
            bytes.len() as u64,
            format!("{:x}", Sha256::digest(&bytes)),
        )
        .unwrap();
        let arbiter = ResourceArbiter::new();
        let resource = PhysicalDeviceKey::new("host", "fp8").unwrap();
        arbiter.register(resource.clone(), 64 << 20).unwrap();
        let host = TransferAdmission {
            arbiter,
            resource,
            owner: ResourceOwner::new("test", "fp8").unwrap(),
        };
        SourceWeights::prepare_verified_shards(
            &index,
            &format!("{:x}", Sha256::digest(&index)),
            vec![shard],
            SourceOpenLimits {
                max_owned_bytes: 1 << 20,
                max_metadata_bytes: 16 << 20,
                max_shards: 1,
                max_tensors: 2,
            },
            &host,
        )
        .unwrap()
        .materialize()
        .unwrap()
    }

    #[test]
    fn verified_block_scales_cover_both_partial_axes() {
        let weights = source(0xb8, 1.0);
        let matrix = BlockScaledE4M3::bind(&weights, "proj.weight").unwrap();
        let out = matrix.project(&[1.; 129]).unwrap();
        assert_eq!(&out[..128], &[-130.; 128]);
        assert_eq!(out[128], -68.);
        assert!(matrix.project(&[0.; 128]).is_err());
        assert!(matrix.project(&[f32::NAN; 129]).is_err());
        assert!(weights.matrix_f32("proj.weight").is_err());
        for (code, scale) in [(0x7f, 1.0), (0xff, 1.0), (0x38, 0.0), (0x38, f32::INFINITY)] {
            assert!(BlockScaledE4M3::bind(&source(code, scale), "proj.weight").is_err());
        }
    }
}
