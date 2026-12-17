//! Source-bound BF16 greedy readout. A GGML proxy only excludes proven losers;
//! the winner is always produced by the original ordered BF16 dot.
use super::quantization::{QuantizedActivation, row_dot};
use super::{MAX_MATRIX_ROWS, SourceWeights};
use crate::codecs::{f16_to_f32, f32_to_f16_rne};
use crate::numerics::torch_cpu::{norm::round_bf16, projection::dot_bf16_cpu_avx2};
use crate::ops::GgmlBatch;
use crate::{Error, Result};
use rayon::prelude::*;
use zerogravity_core::encoding::{QuantScheme, ScalarDType, StoredTensorEncoding};
use zerogravity_core::numerics::{ActivationEncoding, greedy_finite, source_f32_environment};
use zerogravity_core::resource_arbiter::{
    AllocationClass, AllocationRequest, GlobalResourceLease, HostAdmission,
};
use zerogravity_core::source::TensorSource;

const Q4: StoredTensorEncoding = StoredTensorEncoding::Quantized(QuantScheme::Q4_0);
const BF16: StoredTensorEncoding = StoredTensorEncoding::Scalar(ScalarDType::Bf16);
const ROW_TILE: usize = 128;
// <= 2048 columns: both known reduction paths have fewer than 128 F32
// roundings on any term. gamma_128 < 2^-16. Absolute slack covers underflow.
const F32_ERROR: f64 = 1.0 / 65536.0;
const ABS_ERROR: f64 = 1e-35;
const SAFE_MAGNITUDE: f64 = f32::MAX as f64 / 256.0;
// Covers the <= 2048 dyadic subtractions, squares and sum in F64.
const NORM_PAD: f64 = 1.0 + 1.0 / (1u64 << 36) as f64;

#[derive(Clone, Copy, Debug)]
pub struct GreedyWinner {
    pub token: u32,
    pub value: f32,
    /// Original BF16 rows evaluated, including the exact seed.
    pub evaluated_rows: usize,
}

#[derive(Clone, Copy)]
struct Norms {
    source: f32,
    proxy: f32,
    residual: f32,
}
struct Proxy {
    packed: Vec<u8>,
    norms: Vec<Norms>,
    _lease: GlobalResourceLease,
}

/// Borrows original `[output,input]` BF16 rows from verified SafeTensors.
/// `bind` is dense and cheap; preparing a proxy is explicitly opt-in.
pub struct Bf16GreedyHead<'a> {
    source: &'a SourceWeights,
    tensor_name: &'a str,
    raw: &'a [u8],
    columns: usize,
    rows: usize,
    host: HostAdmission,
    proxy: Option<Proxy>,
}

impl<'a> Bf16GreedyHead<'a> {
    pub fn bind(source: &'a SourceWeights, tensor_name: &'a str) -> Result<Self> {
        if source.verified_shard_index_sha256().is_none()
            && source.verified_single_sha256().is_none()
        {
            return Err(Error::Unsupported(
                "greedy head requires output-first SafeTensors".into(),
            ));
        }
        let tensor = TensorSource::tensor(source, tensor_name)?;
        tensor.validate()?;
        let [rows, columns] = tensor.shape else {
            return Err(Error::Unsupported(
                "greedy head requires output-first rows".into(),
            ));
        };
        let rows = usize::try_from(*rows).map_err(|_| Error::Limit("greedy rows".into()))?;
        let columns =
            usize::try_from(*columns).map_err(|_| Error::Limit("greedy columns".into()))?;
        if tensor.kind != BF16 || rows as u64 > MAX_MATRIX_ROWS || rows == 0 || columns == 0 {
            return Err(Error::Unsupported(
                "greedy head requires nonempty BF16 rows".into(),
            ));
        }
        Ok(Self {
            source,
            tensor_name,
            raw: tensor.packed_bytes,
            columns,
            rows,
            host: source.host_admission()?,
            proxy: None,
        })
    }

    /// Match the original allocation owner too, not only its content identity.
    pub fn is_bound_to(&self, source: &SourceWeights, tensor_name: &str) -> bool {
        std::ptr::eq(self.source, source) && self.tensor_name == tensor_name
    }

    pub fn with_proxy(mut self) -> Result<Self> {
        if self.proxy.is_some() {
            return Ok(self);
        }
        if !proxy_cpu() || self.columns > 2048 || !self.columns.is_multiple_of(64) {
            return Err(Error::Unsupported(
                "greedy proxy requires AVX2 aligned BF16 rows".into(),
            ));
        }
        let q4_row = self.columns / 32 * 18;
        let packed_bytes = self.rows * q4_row;
        let total = packed_bytes + self.rows * size_of::<Norms>();
        let lease = self.host.admit(&[AllocationRequest {
            kind: AllocationClass::ImmutableWeights,
            bytes: total as u64,
        }])?;
        let mut packed = reserved_vec(packed_bytes)?;
        let mut norms = reserved_vec(self.rows)?;
        for row in self.raw.chunks_exact(self.columns * 2) {
            norms.push(pack_q4(row, &mut packed)?);
        }
        self.proxy = Some(Proxy {
            packed,
            norms,
            _lease: lease,
        });
        Ok(self)
    }

    pub fn project(&self, x: &[f32]) -> Result<GreedyWinner> {
        if x.len() != self.columns
            || x.iter()
                .any(|v| !v.is_finite() || v.to_bits() & 0xffff != 0)
        {
            return Err(Error::Malformed(
                "greedy head requires finite widened BF16 input".into(),
            ));
        }
        if let Some(proxy) = &self.proxy
            && source_f32_environment()
            && let Some(winner) = self.project_proxy(x, proxy)?
        {
            return Ok(winner);
        }
        self.reduce(x, None, |_| true)
    }

    fn project_proxy(&self, x: &[f32], proxy: &Proxy) -> Result<Option<GreedyWinner>> {
        let scratch = (self.rows * size_of::<f32>() + self.columns * size_of::<f32>()) as u64;
        let _lease = match self.host.admit(&[AllocationRequest {
            kind: AllocationClass::Scratch,
            bytes: scratch,
        }]) {
            Ok(lease) => lease,
            Err(Error::Resource(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        let activation = QuantizedActivation::prepare(ActivationEncoding::GgmlQ8_0, x)?;
        let Some(residual2) = activation.small_residual_squared(x) else {
            return Ok(None);
        };
        let x_norm = norm(x.iter().map(|&v| f64::from(v).powi(2)).sum());
        let residual = norm(residual2);
        let q_norm = (x_norm + residual) * NORM_PAD;
        let dot = row_dot(Q4, self.rows, x, &activation, GgmlBatch::Reference);
        let q4_row = self.columns / 32 * 18;
        let mut scores = reserved_vec(self.rows)?;
        scores.resize(self.rows, 0.0);
        crate::runtime::record_generic_rayon();
        let usable = scores
            .par_chunks_mut(ROW_TILE)
            .zip(proxy.packed.par_chunks(q4_row * ROW_TILE))
            .all(|(scores, packed)| {
                if !source_f32_environment() {
                    return false;
                }
                for (score, row) in scores.iter_mut().zip(packed.chunks_exact(q4_row)) {
                    *score = dot(row);
                    if !score.is_finite() {
                        return false;
                    }
                }
                true
            });
        if !usable {
            return Ok(None);
        }
        let seed = greedy_finite(&scores)?.0 as usize;
        let row_bytes = self.columns * 2;
        let incumbent = round_bf16(dot_bf16_cpu_avx2(
            &self.raw[seed * row_bytes..(seed + 1) * row_bytes],
            x,
        ))?;
        let best = GreedyWinner {
            token: seed as u32,
            value: incumbent,
            evaluated_rows: 1,
        };
        self.reduce(x, Some(best), |i| {
            !can_skip(
                proxy.norms[i],
                x_norm,
                q_norm,
                residual,
                scores[i],
                incumbent,
            )
        })
        .map(Some)
    }

    fn reduce(
        &self,
        x: &[f32],
        seed: Option<GreedyWinner>,
        keep: impl Fn(usize) -> bool + Sync,
    ) -> Result<GreedyWinner> {
        let bytes = self.columns * 2;
        let tile_rows = ROW_TILE.min(self.rows);
        crate::runtime::record_generic_rayon();
        let winner = self
            .raw
            .par_chunks(bytes * tile_rows)
            .enumerate()
            .map(|(tile, rows)| {
                let check = seed.is_some() && source_f32_environment();
                let mut winner = None;
                for (i, row) in rows.chunks_exact(bytes).enumerate() {
                    let id = tile * tile_rows + i;
                    if seed.is_none_or(|s| s.token as usize != id) && (!check || keep(id)) {
                        winner = merge(
                            winner,
                            Some(GreedyWinner {
                                token: id as u32,
                                value: round_bf16(dot_bf16_cpu_avx2(row, x))?,
                                evaluated_rows: 1,
                            }),
                        );
                    }
                }
                Ok::<_, Error>(winner)
            })
            .try_reduce(|| None, |a, b| Ok(merge(a, b)))?;
        merge(seed, winner)
            .ok_or_else(|| Error::State("greedy projection has no evaluated row".into()))
    }
}

fn merge(a: Option<GreedyWinner>, b: Option<GreedyWinner>) -> Option<GreedyWinner> {
    let (Some(a), Some(b)) = (a, b) else {
        return a.or(b);
    };
    let mut best = if b.value > a.value || (b.value == a.value && b.token < a.token) {
        b
    } else {
        a
    };
    best.evaluated_rows = a.evaluated_rows + b.evaluated_rows;
    Some(best)
}

fn can_skip(row: Norms, h: f64, h_q: f64, residual: f64, score: f32, incumbent: f32) -> bool {
    let original = f64::from(row.source) * h;
    let approximate = f64::from(row.proxy) * h_q;
    // A skipped row must also be unable to overflow any intermediate/cast.
    if !(original < SAFE_MAGNITUDE && approximate < SAFE_MAGNITUDE) {
        return false;
    }
    let error = f64::from(row.residual) * h
        + f64::from(row.proxy) * residual
        + (original + approximate) * F32_ERROR
        + ABS_ERROR;
    let upper = f64::from(score) + error * NORM_PAD;
    round_bf16((upper as f32).next_up()).is_ok_and(|b| b < incumbent)
}

fn pack_q4(row: &[u8], packed: &mut Vec<u8>) -> Result<Norms> {
    let (mut source, mut proxy, mut residual) = (0.0, 0.0, 0.0);
    for block in row.as_chunks::<64>().0 {
        let values = block.as_chunks::<2>().0;
        let x: [f32; 32] =
            std::array::from_fn(|i| f32::from_bits(u32::from(u16::from_le_bytes(values[i])) << 16));
        if x.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed("nonfinite BF16 greedy weight".into()));
        }
        let peak = x.iter().fold(0.0f32, |p, v| p.max(v.abs()));
        let bits = f32_to_f16_rne(peak / 7.);
        let scale = f16_to_f32(bits);
        if !scale.is_finite() {
            return Err(Error::Unsupported(
                "greedy proxy half-scale overflow".into(),
            ));
        }
        // Symmetric -7..7 approximant in the existing GGML Q4_0 layout.
        let codes = if scale == 0. {
            [8; 32]
        } else {
            let inv = scale.recip();
            x.map(|v| ((v * inv).round_ties_even().clamp(-7., 7.) as i32 + 8) as u8)
        };
        packed.extend_from_slice(&bits.to_le_bytes());
        packed.extend((0..16).map(|i| codes[i] | (codes[i + 16] << 4)));
        for (&value, code) in x.iter().zip(codes) {
            let w = f64::from(value);
            let b = f64::from(scale) * f64::from(i32::from(code) - 8);
            source += w * w;
            proxy += b * b;
            residual += (w - b).powi(2);
        }
    }
    Ok(Norms {
        source: upper_norm(source),
        proxy: upper_norm(proxy),
        residual: upper_norm(residual),
    })
}

fn norm(squared: f64) -> f64 {
    squared.sqrt() * NORM_PAD
}
fn upper_norm(squared: f64) -> f32 {
    (norm(squared) as f32).next_up()
}

fn reserved_vec<T>(capacity: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| Error::Limit("greedy projection allocation".into()))?;
    if values.capacity() != capacity {
        return Err(Error::Limit("greedy projection allocation extent".into()));
    }
    Ok(values)
}

fn proxy_cpu() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
            && source_f32_environment()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exclusion_is_strict_and_ties_preserve_lower_row_bits() {
        let row = Norms {
            source: 1.,
            proxy: 1.,
            residual: 0.,
        };
        assert!(can_skip(row, 1., 1., 0., 0., 1.));
        assert!(!can_skip(row, 1., 1., 0., 1., 1.));
        assert!(!can_skip(row, SAFE_MAGNITUDE, 1., 0., 0., 1.));
        let earlier = GreedyWinner {
            token: 2,
            value: -0.,
            evaluated_rows: 1,
        };
        let later = GreedyWinner {
            token: 3,
            value: 0.,
            evaluated_rows: 1,
        };
        let best = merge(Some(later), Some(earlier)).unwrap();
        assert_eq!(
            (best.token, best.value.to_bits(), best.evaluated_rows),
            (2, (-0.0f32).to_bits(), 2)
        );
    }
}
