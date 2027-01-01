//! Device-agnostic, source-typed matvec specialization boundary.
//!
//! First optional region seam between independently verified Qwen3.5 Rust
//! CPU model execution and future native CUDA/ROCm/Vulkan DeviceBackend.
//! No GPU runtime dependency, asynchronous scheduler, or device residency
//! is claimed here.
//!
//! A kernel accepts immutable original source-GGUF matrix bytes and the
//! current f32 activation. Only physically completed, host-visible results
//! may be published. Unsupported permits deliberate CPU fallback; device
//! errors and invalid output must fail the entire prepared state.

use crate::encoding::StoredTensorEncoding;
use crate::numerics::{all_finite_f32, all_probabilities_f32, finite_bits, valid_probability};
use crate::{Error, Result};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_SOURCE_ALLOCATION: AtomicU64 = AtomicU64::new(1);

pub mod dense;
pub mod program;

/// Process-unique identity for ONE immutable loaded source model allocation.
///
/// A model reopen (even with the same pathname/shape) obtains a new identity.
/// This prevents an accelerator from reusing a GPU weight lease after a
/// source artifact is replaced or its previous CPU allocation was released.
/// ID 0 is exclusively reserved for manually constructed diagnostic regions;
/// persistent device caches must reject that unbound identity.
///
/// This is a local residency identity, not a cryptographic model checksum or
/// a distributed content-addressed artifact identity.
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SourceIdentity(u64);

impl SourceIdentity {
    pub const fn unbound() -> Self {
        Self(0)
    }

    pub const fn is_bound(self) -> bool {
        self.0 != 0
    }

    /// Issue a fresh identity for a newly owned immutable source allocation.
    /// This never accepts a caller-provided numeric identity or wraps.
    pub fn for_new_allocation() -> Result<Self> {
        NEXT_SOURCE_ALLOCATION
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map(Self)
            .map_err(|_| Error::Limit("process source residency identity exhausted".into()))
    }

    #[cfg(test)]
    pub(crate) const fn from_issued_id(id: u64) -> Self {
        Self(id)
    }
}

/// A source-validated matrix-vector region. Packed weights preserve GGUF
/// block scales and quant codes, never an idealized F32 dequant expansion.
#[derive(Clone, Copy)]
pub struct MatVecRegion<'a> {
    /// The unique identity of an immutable loaded GGUF source allocation.
    /// A backend must include this in every resident-cache key, together
    /// with tensor name, quant codec and matrix geometry.
    pub source_identity: SourceIdentity,
    pub tensor_name: &'a str,
    pub kind: StoredTensorEncoding,
    pub columns: usize,
    pub rows: usize,
    pub packed_weights: &'a [u8],
    pub activation: &'a [f32],
}

/// Immutable source-trained RMS normalization: weights are predecoded,
/// source-matched F32 norm coefficients; they are not a GGUF matrix or a
/// mutable session. The exact f32-square -> f64-sum -> f32-RMS scale
/// contract is kept by the existing Rust Qwen reference function.
#[derive(Clone, Copy)]
pub struct RmsNormRegion<'a> {
    pub source_identity: SourceIdentity,
    pub tensor_name: &'a str,
    pub input: &'a [f32],
    pub weights: &'a [f32],
    pub eps: f32,
}

/// Source RMS normalization of independently normalized, contiguous heads.
/// Immutable F32 coefficients (source weights or explicitly source-derived
/// scale constants) are *shared* across heads; each head receives
/// its own independently rounded squared-sum/mean/inverse. One grouped
/// physical readback gates the entire region, not one fake Ready per head.
#[derive(Clone, Copy)]
pub struct GroupedRmsNormRegion<'a> {
    pub source_identity: SourceIdentity,
    pub tensor_name: &'a str,
    pub input: &'a [f32],
    pub weights: &'a [f32],
    pub group_width: usize,
    pub groups: usize,
    pub eps: f32,
}

/// A private causal GDN convolution step over source F32 parameters and
/// COPY-ON-WRITE tentative three-frame history. The provider never mutates
/// the input session StateRoot. A Completed result includes BOTH the raw
/// pre-SiLU convolution and the updated history, only after actual readback.
#[derive(Clone, Copy)]
pub struct GdnConvRegion<'a> {
    pub source_identity: SourceIdentity,
    pub tensor_name: &'a str,
    pub activation: &'a [f32],
    pub weights: &'a [f32],
    pub history: &'a [f32],
}

#[derive(Debug)]
pub struct GdnConvCompleted {
    pub raw: Vec<f32>,
    pub history: Vec<f32>,
}

#[derive(Debug)]
pub enum GdnConvExecution {
    Unsupported,
    Completed(GdnConvCompleted),
}

/// Original single-token GDN coefficients, rounded on the source host.
#[derive(Clone, Copy, Debug)]
pub struct GdnCoefficients {
    pub gain: f32,
    pub beta: f32,
    pub scale: f32,
}

/// Per-head source GDN nonlinear coefficients, before any recurrent state write.
/// `scale` is the immutable source-derived inverse sqrt of head width.
#[derive(Clone, Copy)]
pub struct GdnCoefficientRegion<'a> {
    pub source_identity: SourceIdentity,
    pub operation: &'a str,
    pub alpha: &'a [f32],
    pub beta: &'a [f32],
    pub dt: &'a [f32],
    pub a: &'a [f32],
    pub scale: f32,
}

impl GdnCoefficientRegion<'_> {
    pub fn validate(self) -> Result<()> {
        self.validate_rows(self.alpha.len(), 1)
    }

    fn validate_rows(self, heads: usize, rows: usize) -> Result<()> {
        if heads == 0
            || rows == 0
            || rows.checked_mul(heads) != Some(self.alpha.len())
            || self.beta.len() != self.alpha.len()
            || self.dt.len() != heads
            || self.a.len() != heads
            || !all_finite_f32(self.alpha)
            || !all_finite_f32(self.beta)
            || !all_finite_f32(self.dt)
            || !all_finite_f32(self.a)
            || !self.scale.is_finite()
            || self.scale <= 0.0
        {
            return Err(Error::Malformed(
                "invalid source GDN coefficient inputs".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct GdnCoefficientCompleted {
    pub coefficients: Vec<GdnCoefficients>,
    pub softplus: Vec<f32>,
    pub gate_raw: Vec<f32>,
}

impl GdnCoefficientCompleted {
    pub fn validate(&self, heads: usize) -> Result<()> {
        if self.coefficients.len() != heads
            || self.softplus.len() != heads
            || self.gate_raw.len() != heads
            || !self
                .softplus
                .iter()
                .chain(&self.gate_raw)
                .all(|x| x.is_finite())
            || !self
                .coefficients
                .iter()
                .all(|c| c.gain.is_finite() && c.beta.is_finite() && c.scale.is_finite())
        {
            return Err(Error::State(
                "incomplete/nonfinite source GDN coefficients".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub enum GdnCoefficientExecution {
    Unsupported,
    Completed(GdnCoefficientCompleted),
}

/// Source text IMRoPE and ONE proposed current-token KV slab. Prefix state
/// stays private to the caller; providers cannot replace or mutate it.
#[derive(Clone, Copy)]
pub struct RopeKvRegion<'a> {
    pub source_identity: SourceIdentity,
    pub operation: &'a str,
    pub query: &'a [f32],
    pub key: &'a [f32],
    pub value: &'a [f32],
    pub head_width: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub rotate: usize,
    pub position: usize,
    pub theta_scale: f32,
}
impl RopeKvRegion<'_> {
    pub fn validate(self) -> Result<()> {
        if self.head_width == 0
            || self.query_heads == 0
            || self.kv_heads == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || self.query_heads.checked_mul(self.head_width) != Some(self.query.len())
            || self.kv_heads.checked_mul(self.head_width) != Some(self.key.len())
            || self.value.len() != self.key.len()
            || self.rotate == 0
            || self.rotate > self.head_width
            || !self.rotate.is_multiple_of(2)
            || self.position > i32::MAX as usize
            || !self.theta_scale.is_finite()
            || self.theta_scale <= 0.0
            || self.theta_scale > 1.0
            || !all_finite_f32(self.query)
            || !all_finite_f32(self.key)
            || !all_finite_f32(self.value)
        {
            return Err(Error::Malformed(
                "invalid source RoPE/KV geometry or FP32 input".into(),
            ));
        }
        Ok(())
    }
}
#[derive(Debug)]
pub struct RopeKvCompleted {
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
}
impl RopeKvCompleted {
    pub fn validate(&self, region: RopeKvRegion<'_>) -> Result<()> {
        region.validate()?;
        // Lengths checked below. Identical values inherit the input's finiteness.
        let same_bits = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .fold(true, |ok, (x, y)| ok & (x.to_bits() == y.to_bits()))
        };
        if self.query.len() != region.query.len()
            || self.key.len() != region.key.len()
            || self.value.len() != region.value.len()
            || !all_finite_f32(&self.query)
            || !all_finite_f32(&self.key)
            || !same_bits(&self.value, region.value)
            || self
                .query
                .chunks_exact(region.head_width)
                .zip(region.query.chunks_exact(region.head_width))
                .chain(
                    self.key
                        .chunks_exact(region.head_width)
                        .zip(region.key.chunks_exact(region.head_width)),
                )
                .any(|(a, b)| !same_bits(&a[region.rotate..], &b[region.rotate..]))
        {
            return Err(Error::State(
                "incomplete/nonfinite RoPE proposal or modified source KV/tail".into(),
            ));
        }
        Ok(())
    }
}
#[derive(Debug)]
pub enum RopeKvExecution {
    Unsupported,
    Completed(RopeKvCompleted),
}

/// Uniform finite FP32 rows. Only immutable borrows escape the owner.
#[derive(Clone, Debug, Default)]
pub struct KvSlabs(Vec<Arc<[f32]>>);

impl KvSlabs {
    /// FP32 payload, allocation counters and one owning slice handle.
    pub fn row_bytes(width: u64) -> u128 {
        (u128::from(width) * size_of::<f32>() as u128).next_multiple_of(align_of::<usize>() as u128)
            + (2 * size_of::<usize>() + size_of::<Arc<[f32]>>()) as u128
    }

    /// Reserve row handles once. The immutable slabs themselves grow on append.
    pub fn try_with_capacity(rows: usize) -> Result<Self> {
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(rows)
            .map_err(|_| Error::Limit("KV row storage".into()))?;
        if slots.capacity() > rows {
            return Err(Error::Limit("KV row allocation exceeds admission".into()));
        }
        Ok(Self(slots))
    }

    pub fn try_from_rows(rows: Vec<Arc<[f32]>>) -> Result<Self> {
        if let Some(first) = rows.first() {
            let width = first.len();
            for row in &rows {
                Self::validate_row(row, width)?;
            }
        }
        Ok(Self(rows))
    }

    pub fn append(&mut self, row: &[f32]) -> Result<()> {
        Self::validate_row(row, self.width().unwrap_or(row.len()))?;
        self.0.push(Arc::from(row));
        Ok(())
    }

    /// Drop an unpublished suffix without releasing the reserved row slots.
    pub fn truncate(&mut self, len: usize) {
        self.0.truncate(len);
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Borrow the selected immutable slabs in caller order. The new list
    /// owns its own prefix identity; no payload copy or second finite scan.
    pub fn select(&self, count: usize, positions: impl Iterator<Item = usize>) -> Result<Self> {
        let bad = || Error::State("invalid KV selection".into());
        if count > self.len() {
            return Err(bad());
        }
        let mut rows = Vec::with_capacity(count);
        for p in positions {
            if rows.len() == count {
                return Err(bad());
            }
            rows.push(Arc::clone(self.get(p).ok_or_else(bad)?));
        }
        if rows.len() != count {
            return Err(bad());
        }
        Ok(Self(rows))
    }

    pub fn width(&self) -> Option<usize> {
        self.first().map(|row| row.len())
    }

    /// Logical payload, including shared rows. Uniform width is checked on entry.
    pub fn logical_bytes(&self) -> usize {
        self.len()
            .saturating_mul(self.width().unwrap_or(0))
            .saturating_mul(size_of::<f32>())
    }

    fn validate_row(row: &[f32], width: usize) -> Result<()> {
        if width == 0 || row.len() != width || !all_finite_f32(row) {
            return Err(Error::Malformed("invalid immutable KV slab".into()));
        }
        Ok(())
    }

    fn covers(&self, rows: &[Arc<[f32]>], width: usize) -> bool {
        // A causal reader can see a prefix of the same immutable backing.
        self.0
            .get(..rows.len())
            .is_some_and(|prefix| std::ptr::eq(prefix, rows))
            && self.width() == Some(width)
    }
}

impl std::ops::Deref for KvSlabs {
    type Target = [Arc<[f32]>];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// Causal QK scores over immutable session-owned key slabs. No prefix writer.
pub struct AttentionQkRegion<'a, Row = Arc<[f32]>> {
    pub source_identity: SourceIdentity,
    pub operation: &'a str,
    pub query: &'a [f32],
    pub keys: &'a [Row],
    pub head_width: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub scale: f32,
}
impl<Row> Copy for AttentionQkRegion<'_, Row> {}
impl<Row> Clone for AttentionQkRegion<'_, Row> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Row: AsRef<[f32]>> AttentionQkRegion<'_, Row> {
    pub fn validate(self) -> Result<()> {
        self.validate_with(|width| {
            self.keys.iter().all(|row| {
                let row = row.as_ref();
                row.len() == width && all_finite_f32(row)
            })
        })
    }

    fn validate_with(self, valid_rows: impl FnOnce(usize) -> bool) -> Result<()> {
        if self.head_width == 0
            || self.query_heads == 0
            || self.kv_heads == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || self.query_heads.checked_mul(self.head_width) != Some(self.query.len())
            || self.keys.is_empty()
            || self.query_heads.checked_mul(self.keys.len()).is_none()
            || !self.scale.is_finite()
            || self.scale <= 0.0
            || !all_finite_f32(self.query)
            || !self
                .kv_heads
                .checked_mul(self.head_width)
                .is_some_and(valid_rows)
        {
            return Err(Error::Malformed(
                "invalid source attention QK region".into(),
            ));
        }
        Ok(())
    }

    /// Synchronous computation over a raw read set, including all finite checks.
    pub fn compute(
        self,
        f: impl FnOnce(Self) -> AttentionQkCompleted,
    ) -> Result<AttentionQkCompleted> {
        self.validate()?;
        self.compute_validated(f)
    }

    fn compute_validated(
        self,
        f: impl FnOnce(Self) -> AttentionQkCompleted,
    ) -> Result<AttentionQkCompleted> {
        let ready = f(self);
        ready.validate_output(self)?;
        Ok(ready)
    }
}

impl AttentionQkRegion<'_> {
    /// Validate a nonempty, exact prefix before sharing key loads across readers.
    pub fn validate_retained(self, keys: &KvSlabs) -> Result<()> {
        self.validate_with(|width| keys.covers(self.keys, width))
    }

    /// Every query must borrow its own exact prefix of the same retained keys.
    pub fn compute_retained_batch(
        rows: &[Self],
        keys: &KvSlabs,
        f: impl FnOnce(&[Self]) -> Result<Vec<AttentionQkCompleted>>,
    ) -> Result<Vec<AttentionQkCompleted>> {
        for row in rows {
            row.validate_retained(keys)?;
        }
        let outputs = f(rows)?;
        if outputs.len() != rows.len() {
            return Err(Error::State("incomplete QK batch".into()));
        }
        for (row, out) in rows.iter().zip(&outputs) {
            out.validate_output(*row)?;
        }
        Ok(outputs)
    }

    /// Reuse the exact retained key validation, not that of another owner's rows.
    pub fn compute_retained(
        self,
        keys: &KvSlabs,
        f: impl FnOnce(Self) -> AttentionQkCompleted,
    ) -> Result<AttentionQkCompleted> {
        self.validate_retained(keys)?;
        self.compute_validated(f)
    }
}

#[derive(Debug)]
pub struct AttentionQkCompleted {
    /// Head-major, valid causal positions only. Padding is not model state.
    pub dots: Vec<f32>,
    pub scores: Vec<f32>,
}
impl AttentionQkCompleted {
    pub fn validate(&self, region: AttentionQkRegion<'_, impl AsRef<[f32]>>) -> Result<()> {
        region.validate()?;
        self.validate_output(region)
    }

    fn validate_output(&self, region: AttentionQkRegion<'_, impl AsRef<[f32]>>) -> Result<()> {
        let n = region.query_heads * region.keys.len();
        if self.dots.len() != n
            || self.scores.len() != n
            || !valid_scaled_pairs(&self.dots, &self.scores, region.scale, finite_bits)
        {
            return Err(Error::State(
                "incomplete/nonfinite QK proposal or wrong source scale".into(),
            ));
        }
        Ok(())
    }
}
#[derive(Debug)]
pub enum AttentionQkExecution {
    Unsupported,
    Completed(AttentionQkCompleted),
}

/// Valid causal scores only; the source's padded eight-lane tail is implicit.
#[derive(Clone, Copy)]
pub struct AttentionSoftmaxRegion<'a> {
    pub source_identity: SourceIdentity,
    pub operation: &'a str,
    pub scores: &'a [f32],
    pub heads: usize,
    pub width: usize,
}
impl AttentionSoftmaxRegion<'_> {
    pub fn validate(self) -> Result<()> {
        if self.heads == 0
            || self.width == 0
            || self.heads.checked_mul(self.width) != Some(self.scores.len())
            || !all_finite_f32(self.scores)
        {
            return Err(Error::Malformed(
                "invalid source attention softmax region".into(),
            ));
        }
        Ok(())
    }
}

// Callers check both lengths before comparing any elements. Keep both
// range checks: a finite dot can overflow, and a small inverse can hide
// an invalid exponential.
fn valid_scaled_pairs(
    input: &[f32],
    output: &[f32],
    scale: f32,
    valid: impl Fn(f32) -> bool,
) -> bool {
    #[inline(always)]
    fn check(input: &[f32], output: &[f32], scale: f32, valid: impl Fn(f32) -> bool) -> bool {
        input.iter().zip(output).fold(true, |ok, (&x, &y)| {
            ok & valid(x) & valid(y) & ((x * scale).to_bits() == y.to_bits())
        })
    }

    #[cfg(target_arch = "x86_64")]
    if input.len() >= 1024
        && std::is_x86_feature_detected!("avx2")
        && crate::numerics::source_f32_environment()
    {
        #[target_feature(enable = "avx2")]
        fn avx2(input: &[f32], output: &[f32], scale: f32, valid: impl Fn(f32) -> bool) -> bool {
            check(input, output, scale, valid)
        }
        // SAFETY: AVX2 checked on this thread.
        return unsafe { avx2(input, output, scale, valid) };
    }
    check(input, output, scale, valid)
}

#[derive(Debug)]
pub struct AttentionSoftmaxCompleted {
    pub exponentials: Vec<f32>,
    pub probabilities: Vec<f32>,
    pub sums: Vec<f64>,
    pub reciprocals: Vec<f64>,
    pub inverse: Vec<f32>,
}
impl AttentionSoftmaxCompleted {
    pub fn validate(&self, region: AttentionSoftmaxRegion<'_>) -> Result<()> {
        region.validate()?;
        let n = region.scores.len();
        if self.exponentials.len() != n
            || self.probabilities.len() != n
            || self.sums.len() != region.heads
            || self.reciprocals.len() != region.heads
            || self.inverse.len() != region.heads
        {
            return Err(Error::State("incomplete source softmax proposal".into()));
        }
        for h in 0..region.heads {
            let sum = self.sums[h];
            let reciprocal = self.reciprocals[h];
            let inv = self.inverse[h];
            if !sum.is_finite()
                || sum < 1.0
                || !reciprocal.is_finite()
                || reciprocal.to_bits() != (1.0f64 / sum).to_bits()
                || inv.to_bits() != (reciprocal as f32).to_bits()
                || inv <= 0.0
            {
                return Err(Error::State(
                    "invalid source softmax two-round normalizer".into(),
                ));
            }
            let row = h * region.width..(h + 1) * region.width;
            if !valid_scaled_pairs(
                &self.exponentials[row.clone()],
                &self.probabilities[row],
                inv,
                valid_probability,
            ) {
                return Err(Error::State("invalid source softmax probability".into()));
            }
        }
        Ok(())
    }
}
#[derive(Debug)]
pub enum AttentionSoftmaxExecution {
    Unsupported,
    Completed(AttentionSoftmaxCompleted),
}

/// Source value-cache matmul with an explicit canonical +0 padded tail.
/// Only valid immutable slabs are owned by the session. Padding is execution
/// geometry, and must participate in the source FMA schedule (including zeros).
pub struct AttentionValueRegion<'a, Row = Arc<[f32]>> {
    pub source_identity: SourceIdentity,
    pub operation: &'a str,
    pub probabilities: &'a [f32],
    pub values: &'a [Row],
    pub head_width: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub padded_tokens: usize,
}
impl<Row> Copy for AttentionValueRegion<'_, Row> {}
impl<Row> Clone for AttentionValueRegion<'_, Row> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<Row: AsRef<[f32]>> AttentionValueRegion<'_, Row> {
    pub fn validate(self) -> Result<()> {
        self.validate_with(|width| {
            self.values.iter().all(|row| {
                let row = row.as_ref();
                row.len() == width && all_finite_f32(row)
            })
        })
    }

    fn validate_with(self, valid_rows: impl FnOnce(usize) -> bool) -> Result<()> {
        if self.head_width == 0
            || self.query_heads == 0
            || self.kv_heads == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || self.query_heads.checked_mul(self.head_width).is_none()
            || self.values.is_empty()
            || self.query_heads.checked_mul(self.values.len()) != Some(self.probabilities.len())
            || self.padded_tokens < self.values.len()
            || !self.padded_tokens.is_multiple_of(32)
            || !all_probabilities_f32(self.probabilities)
            || !self
                .kv_heads
                .checked_mul(self.head_width)
                .is_some_and(valid_rows)
        {
            return Err(Error::Malformed(
                "invalid source attention value region".into(),
            ));
        }
        Ok(())
    }

    /// Synchronous computation over a raw read set, including all finite checks.
    pub fn compute(self, f: impl FnOnce(Self) -> Vec<f32>) -> Result<Vec<f32>> {
        self.validate()?;
        self.compute_validated(f)
    }

    fn compute_validated(self, f: impl FnOnce(Self) -> Vec<f32>) -> Result<Vec<f32>> {
        let output = f(self);
        self.validate_output(&output)?;
        Ok(output)
    }

    pub fn validate_completed(self, values: &[f32]) -> Result<()> {
        self.validate()?;
        self.validate_output(values)
    }

    fn validate_output(self, values: &[f32]) -> Result<()> {
        if values.len() != self.query_heads * self.head_width || !all_finite_f32(values) {
            return Err(Error::State(
                "incomplete/nonfinite source attention value proposal".into(),
            ));
        }
        Ok(())
    }
}

impl AttentionValueRegion<'_> {
    /// Reuse the exact retained value validation; probabilities still validate.
    pub fn compute_retained(
        self,
        values: &KvSlabs,
        f: impl FnOnce(Self) -> Vec<f32>,
    ) -> Result<Vec<f32>> {
        let [output] = Self::compute_retained_batch([self], values, |[r]| [f(r)])?;
        Ok(output)
    }

    /// Each reader must cover its own exact prefix of the same immutable cache.
    pub fn compute_retained_batch<const N: usize>(
        regions: [Self; N],
        values: &KvSlabs,
        f: impl FnOnce([Self; N]) -> [Vec<f32>; N],
    ) -> Result<[Vec<f32>; N]> {
        Self::compute_retained_window(regions, values, None, f)
    }

    /// A head window narrows the probability/output planes, not the retained
    /// rows. Supply (first KV head, full KV head count) for a partial plane.
    pub fn compute_retained_window<const N: usize>(
        regions: [Self; N],
        values: &KvSlabs,
        window: Option<(usize, usize)>,
        f: impl FnOnce([Self; N]) -> [Vec<f32>; N],
    ) -> Result<[Vec<f32>; N]> {
        for r in regions {
            r.validate_with(|width| match window {
                None => values.covers(r.values, width),
                Some((first, full)) => {
                    first.checked_add(r.kv_heads).is_some_and(|end| end <= full)
                        && full
                            .checked_mul(r.head_width)
                            .is_some_and(|w| values.covers(r.values, w))
                }
            })?;
        }
        let outputs = f(regions);
        for (r, output) in regions.iter().zip(&outputs) {
            r.validate_output(output)?;
        }
        Ok(outputs)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOperation {
    Add,
    /// `left * (1 / (1 + expf(-right)))`, with separate FP32 rounding.
    SigmoidGate,
}

#[derive(Clone, Copy)]
pub struct BinaryRegion<'a> {
    pub source_identity: SourceIdentity,
    pub operation: &'a str,
    pub kind: BinaryOperation,
    pub left: &'a [f32],
    pub right: &'a [f32],
}
impl BinaryRegion<'_> {
    pub fn validate(self) -> Result<()> {
        if self.left.is_empty()
            || self.left.len() != self.right.len()
            || !all_finite_f32(self.left)
            || !all_finite_f32(self.right)
        {
            return Err(Error::Malformed("invalid source binary region".into()));
        }
        Ok(())
    }
    pub fn validate_completed(self, values: &[f32]) -> Result<()> {
        self.validate()?;
        if values.len() != self.left.len() || !all_finite_f32(values) {
            return Err(Error::State(
                "incomplete/nonfinite source binary proposal".into(),
            ));
        }
        Ok(())
    }
}

/// Original immutable compressed embedding tensor; runtime token selects a row.
#[derive(Clone, Copy)]
pub struct EmbeddingRegion<'a> {
    pub source_identity: SourceIdentity,
    pub tensor_name: &'a str,
    pub kind: StoredTensorEncoding,
    pub packed_weights: &'a [u8],
    pub token: u32,
    pub width: usize,
    pub vocabulary: usize,
}
impl EmbeddingRegion<'_> {
    pub fn validate(self) -> Result<()> {
        let row = usize::try_from(self.kind.byte_len(self.width as u64)?)
            .map_err(|_| Error::Limit("source embedding row bytes overflow".into()))?;
        if self.width == 0
            || self.vocabulary == 0
            || self.tensor_name.is_empty()
            || self.token as usize >= self.vocabulary
            || row.checked_mul(self.vocabulary) != Some(self.packed_weights.len())
        {
            return Err(Error::Malformed(
                "invalid original source embedding region".into(),
            ));
        }
        Ok(())
    }
    pub fn validate_completed(self, values: &[f32]) -> Result<()> {
        self.validate()?;
        if values.len() != self.width || values.iter().any(|x| !x.is_finite()) {
            return Err(Error::State(
                "incomplete/nonfinite source embedding proposal".into(),
            ));
        }
        Ok(())
    }
}

/// Token-major bigram/trigram row addresses. Each head supplies an offset
/// and nonzero modulus. First half use two products, second half three.
/// The two preceding IDs are newest first. A preceding EOS resets both.
pub struct NgramRows<'a> {
    pub tokens: &'a [u32],
    pub previous: [u32; 2],
    pub eos: u32,
    pub multipliers: [u64; 3],
    pub heads: &'a [(u64, u64)],
    pub addresses: &'a mut [u32],
}

/// Ordered FP32 row operations. All inputs and outputs are caller-owned,
/// token-major slices; stream index precedes column within each token.
/// A failed operation invalidates the private attempt, never its committed state.
pub enum WindowTransform<'a> {
    /// Rotate split halves in `[rows, heads, width]` order. All heads in
    /// row `r` share absolute position `position + r`.
    Rotary {
        rows: usize,
        width: usize,
        rotate: usize,
        theta_scale: f32,
        position: usize,
        values: &'a mut [f32],
    },
    /// Normalize the whole row before ranking. Lower index wins ties;
    /// renormalize selected weights in rank order. Numeric IDs are exact.
    SoftmaxTopK {
        width: usize,
        k: usize,
        vector: bool,
        logits: &'a [f32],
        choices: &'a mut [[f32; 2]],
    },
    /// Accumulate weighted rows in token-rank order, then add the
    /// shared row times its scalar sigmoid gate.
    RankedSum {
        width: usize,
        ranks: usize,
        rows: &'a [f32],
        weights: &'a [f32],
        shared: &'a [f32],
        gate: &'a [f32],
        output: &'a mut [f32],
    },
    /// Stream-wise RMS, cycling the same gamma rows for every token.
    Rms {
        width: usize,
        eps: f32,
        gamma: &'a [f32],
        values: &'a mut [f32],
    },
    /// Multiply each element by scale. With a gain, return gain * sigmoid(scaled).
    Scale {
        values: &'a mut [f32],
        scale: f32,
        sigmoid_gain: Option<f32>,
    },
    Add {
        values: &'a mut [f32],
        rhs: &'a [f32],
    },
    /// Replace the gate with the value times the scalar source sigmoid.
    SigmoidMul {
        gate: &'a mut [f32],
        value: &'a [f32],
    },
    /// Vector exponential for packed source arithmetic, scalar expf otherwise.
    Silu {
        values: &'a mut [f32],
        multiplier: Option<&'a [f32]>,
        vector: bool,
    },
    /// Reduce sigmoid-weighted streams in order, then apply the scale.
    Mix {
        width: usize,
        streams: usize,
        scale: f32,
        input: &'a [f32],
        gate: &'a [f32],
        output: &'a mut [f32],
    },
    /// Add one broadcast token row, weighted separately per stream.
    Inject {
        width: usize,
        streams: usize,
        values: &'a mut [f32],
        scatter: &'a [f32],
        value: &'a [f32],
    },
    /// Replace each key with the broadcast value times a sigmoid gate on
    /// the signed square root of its scaled dot with the corresponding query.
    GatedDot {
        width: usize,
        streams: usize,
        scale: f32,
        floor: f32,
        values: &'a mut [f32],
        query: &'a [f32],
        value: &'a [f32],
    },
}

/// Resident, token-major FP32 keys and values for grouped attention.
#[derive(Clone, Copy, Debug)]
pub struct KvBankGeometry {
    pub capacity: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
}

/// Consecutive queries ending at the KV frontier. Positions are absolute,
/// strictly increasing within each row. An empty row selects its causal prefix.
/// Preserved lanes retain gaps in the source reduction tree; compact lanes
/// use selected ordinals.
pub struct KvQuery<'a> {
    pub query: &'a [f32],
    pub positions: &'a [usize],
    pub preserve_lanes: bool,
    pub scale: f32,
}

/// Append only past the published prefix. The session's root is the sole
/// publication authority; begin discards any uncommitted suffix.
pub trait KvBank: Send + Sync {
    fn begin(&mut self, authority: &crate::session_root::SessionAuthority) -> Result<()>;
    fn frontier(&self) -> usize;
    /// Nonempty matching `[rows, kv_heads, width]` planes in token order.
    fn append(
        &mut self,
        key: &[f32],
        value: &[f32],
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<()>;
    /// One selected query or a dense suffix, both `[rows, heads, width]`.
    fn attend(
        &self,
        row: KvQuery<'_>,
        output: &mut [f32],
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<()> {
        self.attend_suffix(row, &[], output, cancelled)
    }
    /// `row_ends` gives the cumulative end in `positions` for each query.
    /// Omit it only for one query or an entirely dense suffix. Multi-row
    /// queries must address only the current attempt's private suffix.
    fn attend_suffix(
        &self,
        batch: KvQuery<'_>,
        row_ends: &[usize],
        output: &mut [f32],
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<()>;
    fn readback(
        &self,
        base: crate::session_root::RootBinding,
        start: usize,
        keys: &mut [f32],
        values: &mut [f32],
    ) -> Result<()>;
}

/// Group consecutive raw keys before normalization and rotation. Capacity
/// counts tokens, not completed groups; each group uses its start position.
#[derive(Clone, Copy, Debug)]
pub struct PoolGeometry {
    pub capacity: usize,
    pub width: usize,
    pub heads: usize,
    pub ratio: usize,
    pub rotate: usize,
    pub theta_scale: f32,
    pub eps: f32,
    pub scale: f32,
}

/// Append one raw row. With a nonempty query, write the selected complete
/// group IDs in ascending order. Empty query and output skip selection.
pub struct PoolRow<'a> {
    pub key: &'a [f32],
    pub key_gamma: &'a [f32],
    pub query: &'a [f32],
    pub query_gamma: &'a [f32],
    pub selected: &'a mut [usize],
}

/// Session-private compressed history and partial sums. Only the live
/// authority advances the committed prefix or discards an abandoned draft.
pub trait PoolBank: Send + Sync {
    fn begin(&mut self, authority: &crate::session_root::SessionAuthority) -> Result<()>;
    fn frontier(&self) -> usize;
    /// Append consecutive unranked `[rows, width]` keys with one shared gamma.
    /// `false` declines before submission; only then may the caller use `append`.
    /// Success advances the private frontier by the entire run, never a prefix.
    fn try_append_keys(
        &mut self,
        _keys: &[f32],
        _key_gamma: &[f32],
        _cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Return whether the last selected score tied an omitted score.
    fn append(
        &mut self,
        row: PoolRow<'_>,
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<bool>;
    fn readback(
        &self,
        base: crate::session_root::RootBinding,
        keys: &mut [f32],
        partial: &mut [f32],
    ) -> Result<()>;
}

/// An even run of at least two consecutive tokens. Each per-token vector
/// independently stores contiguous `[rows, ...]` data. The bank checks
/// three distinct, in-range slots: `prior` is the immutable committed root,
/// `alternate` holds the penultimate state and `next` the final proposal.
/// Never retry after an error.
#[derive(Clone, Copy, Debug)]
pub struct RecurrentPrompt {
    pub rows: usize,
    pub alternate: usize,
}

/// Four taps and three private history frames per channel. Slot ownership
/// follows the same commit/rollback contract as `GdnBank`.
pub struct ConvBankStep<'a> {
    pub base: crate::session_root::RootBinding,
    pub prior: usize,
    pub next: usize,
    pub input: &'a [f32],
    pub weights: &'a [f32],
}

pub trait ConvBank: Send + Sync {
    fn step(
        &mut self,
        row: ConvBankStep<'_>,
        output: &mut [f32],
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<()>;
    /// Process `[rows, channels]` input and output with shared tap weights.
    fn prompt(
        &mut self,
        step: ConvBankStep<'_>,
        prompt: RecurrentPrompt,
        output: &mut [f32],
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<()>;
    fn readback(
        &self,
        base: crate::session_root::RootBinding,
        slot: usize,
        output: &mut [f32],
    ) -> Result<()>;
}

/// Recurrent FP32 planes. Tiled keys repeat the entire Q/K set; grouped
/// keys each serve a contiguous group of value heads. No expanded Q/K copy.
#[derive(Clone, Copy, Debug)]
pub struct GdnBankGeometry {
    pub width: usize,
    pub key_heads: usize,
    pub heads: usize,
    pub grouped: bool,
}

impl GdnBankGeometry {
    fn value_row_len(self) -> Result<usize> {
        if self.width == 0
            || self.heads == 0
            || self.key_heads == 0
            || !self.heads.is_multiple_of(self.key_heads)
        {
            return Err(Error::Malformed("invalid GDN bank geometry".into()));
        }
        self.heads
            .checked_mul(self.width)
            .ok_or_else(|| Error::Malformed("GDN value row overflow".into()))
    }
}

/// Per-value-head coefficients in the same order as V and the state planes.
#[derive(Clone, Copy)]
pub enum GdnBankCoefficients<'a> {
    Prepared(&'a [GdnCoefficients]),
    /// Compute softplus as `x` above 20, otherwise `exp(x).ln_1p()`.
    Log1p(GdnCoefficientRegion<'a>),
}

/// Apply per-head RMS to the recurrent output, then multiply by sigmoid(gate).
#[derive(Clone, Copy)]
pub struct GdnRmsGate<'a> {
    pub gamma: &'a [f32],
    pub eps: f32,
    pub gate: &'a [f32],
}

impl GdnRmsGate<'_> {
    pub fn validate(self, shape: GdnBankGeometry) -> Result<()> {
        self.validate_rows(shape, 1)
    }

    /// One shared gamma vector and a gate per token, value head and lane.
    pub fn validate_rows(self, shape: GdnBankGeometry, rows: usize) -> Result<()> {
        if rows == 0
            || self.gamma.len() != shape.width
            || shape.value_row_len()?.checked_mul(rows) != Some(self.gate.len())
            || self.eps <= 0.
            || !self.eps.is_finite()
            || !all_finite_f32(self.gamma)
            || !all_finite_f32(self.gate)
        {
            return Err(Error::Malformed("invalid GDN output gate".into()));
        }
        Ok(())
    }
}

/// A private step under the sole session authority. The caller alternates
/// the two inactive destinations and never writes the committed plane.
#[derive(Clone, Copy)]
pub struct GdnBankStep<'a> {
    pub base: crate::session_root::RootBinding,
    pub prior: usize,
    pub next: usize,
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub coefficients: GdnBankCoefficients<'a>,
}

impl GdnBankStep<'_> {
    /// The bank separately verifies session ownership and prior state validity.
    pub fn validate(&self, shape: GdnBankGeometry, state_elements: usize) -> Result<()> {
        self.validate_rows(shape, state_elements, 1)
    }

    /// `state_elements` counts one state plane, independent of the token count.
    pub fn validate_rows(
        &self,
        shape: GdnBankGeometry,
        state_elements: usize,
        rows: usize,
    ) -> Result<()> {
        let value_row = shape.value_row_len()?;
        if rows == 0
            || rows
                .checked_mul(shape.key_heads)
                .and_then(|n| n.checked_mul(shape.width))
                != Some(self.q.len())
            || rows.checked_mul(value_row) != Some(self.v.len())
        {
            return Err(Error::Malformed("GDN bank head count mismatch".into()));
        }
        match self.coefficients {
            GdnBankCoefficients::Prepared(_) if rows > 1 => Err(Error::Malformed(
                "GDN prompt requires Log1p coefficients".into(),
            )),
            GdnBankCoefficients::Prepared(coefficients) => validate_gdn_recurrent_row(
                shape.width,
                self.q,
                self.k,
                self.v,
                coefficients,
                state_elements,
            ),
            GdnBankCoefficients::Log1p(region) => {
                if !region.source_identity.is_bound()
                    || region.source_identity != self.base.source()
                {
                    return Err(Error::State("foreign GDN coefficient source".into()));
                }
                if value_row.checked_mul(shape.width) != Some(state_elements)
                    || !valid_gdn_vectors(self.q, self.k, self.v)
                {
                    return Err(Error::Malformed("invalid GDN bank row".into()));
                }
                region.validate_rows(shape.heads, rows)
            }
        }
    }
}

/// Session-local storage: initial zeros in slot 0, private planes 1 and 2.
/// Only checked physical completion can make a proposal readable. Logical
/// publication changes the session's slot selector, never this allocation.
pub trait GdnBank: Send + Sync {
    fn step(
        &mut self,
        step: GdnBankStep<'_>,
        output: &mut [f32],
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<()>;
    /// `false` declines before mutation. Errors never authorize replay.
    fn try_step_gated(
        &mut self,
        _step: GdnBankStep<'_>,
        _gate: GdnRmsGate<'_>,
        _output: &mut [f32],
        _cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Log1p only. Q, K, V, alpha, beta, gate and output each carry all rows;
    /// dt, A and gamma are shared across rows.
    fn prompt_gated(
        &mut self,
        step: GdnBankStep<'_>,
        prompt: RecurrentPrompt,
        gate: GdnRmsGate<'_>,
        output: &mut [f32],
        cancelled: &std::sync::atomic::AtomicBool,
    ) -> Result<()>;
    fn readback(
        &self,
        base: crate::session_root::RootBinding,
        slot: usize,
        output: &mut [f32],
    ) -> Result<()>;
}

/// One layer's independent heads. State is column-major within each head;
/// providers only read previous private state and return a complete proposal.
/// `operation` identifies the source layer, not a resident parameter tensor.
#[derive(Clone, Copy)]
pub struct GdnRecurrentRegion<'a> {
    pub source_identity: SourceIdentity,
    pub operation: &'a str,
    pub width: usize,
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub coefficients: &'a [GdnCoefficients],
    pub state: &'a [f32],
}

impl GdnRecurrentRegion<'_> {
    /// Validate the entire read set before allocation, submission or mutation.
    pub fn validate(self) -> Result<()> {
        // A provider region always supplies one Q/K pair per value head.
        if self.q.len() != self.v.len() {
            return Err(Error::Malformed("GDN provider head count mismatch".into()));
        }
        validate_gdn_recurrent_heads(
            self.width,
            self.q,
            self.k,
            self.v,
            self.coefficients,
            self.state,
        )
    }
}

/// Complete read set for one source GDN step. Q/K heads may repeat as
/// whole tiles, but state and coefficients are distinct per value head.
pub fn validate_gdn_recurrent_heads(
    width: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    coefficients: &[GdnCoefficients],
    state: &[f32],
) -> Result<()> {
    validate_gdn_recurrent_row(width, q, k, v, coefficients, state.len())?;
    validate_gdn_state_values(state)
}

/// Finiteness of a bank or a disjoint part of it. The row check owns geometry.
pub fn validate_gdn_state_values(state: &[f32]) -> Result<()> {
    if !all_finite_f32(state) {
        return Err(Error::Malformed("nonfinite source GDN state".into()));
    }
    Ok(())
}

fn valid_gdn_vectors(q: &[f32], k: &[f32], v: &[f32]) -> bool {
    q.len() == k.len() && all_finite_f32(q) && all_finite_f32(k) && all_finite_f32(v)
}

/// Row read set for a sequence whose state bank is validated separately.
pub fn validate_gdn_recurrent_row(
    width: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    coefficients: &[GdnCoefficients],
    state_elements: usize,
) -> Result<()> {
    if width == 0
        || q.is_empty()
        || !q.len().is_multiple_of(width)
        || coefficients.is_empty()
        || coefficients.len().checked_mul(width) != Some(v.len())
        || !v.len().is_multiple_of(q.len())
        || v.len().checked_mul(width) != Some(state_elements)
        || !valid_gdn_vectors(q, k, v)
        || !coefficients
            .iter()
            .all(|c| c.gain.is_finite() && c.beta.is_finite() && c.scale.is_finite())
    {
        return Err(Error::Malformed(
            "invalid source GDN recurrent geometry or FP32 inputs".into(),
        ));
    }
    Ok(())
}

#[derive(Debug)]
pub struct GdnRecurrentCompleted {
    pub output: Vec<f32>,
    pub state: Vec<f32>,
}

#[derive(Debug)]
pub enum GdnRecurrentExecution {
    Unsupported,
    Completed(GdnRecurrentCompleted),
}

/// Original GGML Haswell SiLU polynomial, optionally followed by a separately
/// rounded elementwise multiplication. No native exponential approximation.
#[derive(Clone, Copy)]
pub struct SiluRegion<'a> {
    pub source_identity: SourceIdentity,
    pub operation: &'a str,
    pub input: &'a [f32],
    pub multiplier: Option<&'a [f32]>,
}

impl SiluRegion<'_> {
    pub fn validate(self) -> Result<()> {
        if self.input.is_empty()
            || !all_finite_f32(self.input)
            || self
                .multiplier
                .is_some_and(|m| m.len() != self.input.len() || !all_finite_f32(m))
        {
            return Err(Error::Malformed("invalid source SiLU inputs".into()));
        }
        Ok(())
    }
}

/// Completed implies the device execution and readback are confirmed.
#[derive(Debug)]
pub enum RegionExecution {
    Unsupported,
    Completed(Vec<f32>),
}

/// A region provider cannot publish/mutate the caller's Qwen StateRoot.
/// Existing matvec-only implementations retain source compatibility.
/// Unknown optional regions return Unsupported and use the authoritative
/// Rust CPU operator. A device error never permits implicit CPU fallback.
pub trait MatVecKernel: Send + Sync {
    fn try_execute(&self, region: MatVecRegion<'_>) -> Result<RegionExecution>;

    fn try_rms_norm(&self, _region: RmsNormRegion<'_>) -> Result<RegionExecution> {
        Ok(RegionExecution::Unsupported)
    }

    fn try_grouped_rms_norm(&self, _region: GroupedRmsNormRegion<'_>) -> Result<RegionExecution> {
        Ok(RegionExecution::Unsupported)
    }

    fn try_gdn_conv(&self, _region: GdnConvRegion<'_>) -> Result<GdnConvExecution> {
        Ok(GdnConvExecution::Unsupported)
    }
    fn try_gdn_recurrent(&self, _region: GdnRecurrentRegion<'_>) -> Result<GdnRecurrentExecution> {
        Ok(GdnRecurrentExecution::Unsupported)
    }

    fn try_silu(&self, _region: SiluRegion<'_>) -> Result<RegionExecution> {
        Ok(RegionExecution::Unsupported)
    }

    fn try_gdn_coefficients(
        &self,
        _region: GdnCoefficientRegion<'_>,
    ) -> Result<GdnCoefficientExecution> {
        Ok(GdnCoefficientExecution::Unsupported)
    }
    fn try_rope_kv(&self, _region: RopeKvRegion<'_>) -> Result<RopeKvExecution> {
        Ok(RopeKvExecution::Unsupported)
    }
    fn try_attention_qk(&self, _region: AttentionQkRegion<'_>) -> Result<AttentionQkExecution> {
        Ok(AttentionQkExecution::Unsupported)
    }
    fn try_attention_softmax(
        &self,
        _region: AttentionSoftmaxRegion<'_>,
    ) -> Result<AttentionSoftmaxExecution> {
        Ok(AttentionSoftmaxExecution::Unsupported)
    }
    fn try_attention_value(&self, _region: AttentionValueRegion<'_>) -> Result<RegionExecution> {
        Ok(RegionExecution::Unsupported)
    }
    fn try_binary(&self, _region: BinaryRegion<'_>) -> Result<RegionExecution> {
        Ok(RegionExecution::Unsupported)
    }
    fn try_embedding(&self, _region: EmbeddingRegion<'_>) -> Result<RegionExecution> {
        Ok(RegionExecution::Unsupported)
    }
}

/// Validate completed shape/finite output before using it in state.
pub fn validate_completed(region: MatVecRegion<'_>, values: &[f32]) -> Result<()> {
    if values.len() != region.rows || !values.iter().all(|v| v.is_finite()) {
        return Err(Error::State(format!(
            "accelerator returned invalid or incomplete output for '{}': expected {} finite f32 values, got {}",
            region.tensor_name,
            region.rows,
            values.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_optional_norm_is_explicit_unsupported_not_fake_device_completion() {
        struct MatVecOnly;
        impl MatVecKernel for MatVecOnly {
            fn try_execute(&self, _region: MatVecRegion<'_>) -> Result<RegionExecution> {
                Ok(RegionExecution::Unsupported)
            }
        }
        let weights = [1.0_f32, 2.0];
        let region = RmsNormRegion {
            source_identity: SourceIdentity::unbound(),
            tensor_name: "source.test.norm",
            input: &[0.5, -0.25],
            weights: &weights,
            eps: 1e-6,
        };
        assert!(matches!(
            MatVecOnly.try_rms_norm(region).unwrap(),
            RegionExecution::Unsupported
        ));
        assert!(matches!(
            MatVecOnly
                .try_grouped_rms_norm(GroupedRmsNormRegion {
                    source_identity: SourceIdentity::unbound(),
                    tensor_name: "source.test.grouped-norm",
                    input: &[0.5, -0.25, 0.1, 0.2],
                    weights: &weights,
                    group_width: 2,
                    groups: 2,
                    eps: 1e-6,
                })
                .unwrap(),
            RegionExecution::Unsupported
        ));
        assert!(matches!(
            MatVecOnly
                .try_gdn_conv(GdnConvRegion {
                    source_identity: SourceIdentity::unbound(),
                    tensor_name: "blk.0.ssm_conv1d.weight",
                    activation: &[0.1],
                    weights: &[0.1, 0.2, 0.3, 0.4],
                    history: &[0.5, 0.6, 0.7],
                })
                .unwrap(),
            GdnConvExecution::Unsupported
        ));
    }

    #[test]
    fn retained_attention_reuses_only_its_own_validated_slabs() {
        let mut values = KvSlabs::default();
        assert_eq!(values.logical_bytes(), 0);
        values.append(&[0.5, -0.0]).unwrap();
        assert!(values.append(&[1.0, f32::NAN]).is_err());
        assert!(values.append(&[1.0]).is_err());
        assert!(KvSlabs::try_from_rows(vec![Arc::from([f32::INFINITY])]).is_err());
        values.append(&[1.0, 2.0]).unwrap();
        assert_eq!(values.logical_bytes(), 16);
        let r = AttentionValueRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "pv",
            probabilities: &[1.0],
            values: &values[..1],
            head_width: 2,
            query_heads: 1,
            kv_heads: 1,
            padded_tokens: 32,
        };
        assert_eq!(
            r.compute_retained(&values, |_| vec![0.5, 0.0]).unwrap(),
            [0.5, 0.0]
        );
        for bad in [-0.0, 1.01, f32::NAN] {
            assert!(
                AttentionValueRegion {
                    probabilities: &[bad],
                    ..r
                }
                .compute_retained(&values, |_| unreachable!())
                .is_err()
            );
        }
        assert!(
            AttentionValueRegion {
                values: &values[1..],
                ..r
            }
            .compute_retained(&values, |_| unreachable!())
            .is_err()
        );
        assert!(
            r.compute_retained(&values.clone(), |_| unreachable!())
                .is_err()
        );
        assert!(
            r.compute_retained(&values, |_| vec![f32::NAN, 0.0])
                .is_err()
        );
        assert!(values.select(1, [2].into_iter()).is_err());
        assert!(values.select(1, 0..2).is_err());
        assert!(values.select(2, 0..1).is_err());
        let selected = values.select(1, 1..2).unwrap();
        assert!(Arc::ptr_eq(&selected[0], &values[1]));
        assert!(r.compute_retained(&selected, |_| unreachable!()).is_err());
        let raw = [Arc::from([0.5, f32::NAN])];
        assert!(
            AttentionValueRegion { values: &raw, ..r }
                .validate()
                .is_err()
        );
        values.truncate(1);
        values.append(&[3., 4.]).unwrap();
        assert_eq!(&*selected[0], &[1., 2.]);
    }

    #[test]
    fn recurrent_region_rejects_overflow_nonfinite_and_incomplete_read_sets() {
        let coefficients = [GdnCoefficients {
            gain: 0.9,
            beta: 0.4,
            scale: 0.5,
        }];
        let region = GdnRecurrentRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "blk.0.gdn_recurrent",
            width: 2,
            q: &[1.0, 2.0],
            k: &[0.25, -0.5],
            v: &[0.1, 0.2],
            coefficients: &coefficients,
            state: &[0.0; 4],
        };
        assert!(region.validate().is_ok());
        for invalid in [
            GdnRecurrentRegion {
                width: usize::MAX,
                ..region
            },
            GdnRecurrentRegion {
                state: &[0.0; 3],
                ..region
            },
            GdnRecurrentRegion {
                q: &[1.0, f32::NAN],
                ..region
            },
            GdnRecurrentRegion {
                state: &[0.0, 0.0, f32::INFINITY, 0.0],
                ..region
            },
            GdnRecurrentRegion {
                coefficients: &[],
                ..region
            },
            // Tiled Q/K is a CPU layout, not a provider capability.
            GdnRecurrentRegion {
                v: &[0.1; 4],
                coefficients: &[coefficients[0]; 2],
                state: &[0.0; 8],
                ..region
            },
            GdnRecurrentRegion {
                coefficients: &[GdnCoefficients {
                    gain: 1.0,
                    beta: f32::NAN,
                    scale: 0.5,
                }],
                ..region
            },
        ] {
            assert!(invalid.validate().is_err());
        }
    }

    #[test]
    fn gdn_prompt_shares_parameters_and_one_state_plane() -> Result<()> {
        let source_identity = SourceIdentity::for_new_allocation()?;
        let shape = GdnBankGeometry {
            width: 2,
            key_heads: 1,
            heads: 2,
            grouped: true,
        };
        let mut region = GdnCoefficientRegion {
            source_identity,
            operation: "gdn",
            alpha: &[0.; 4],
            beta: &[1.; 4],
            dt: &[-1.; 2],
            a: &[-2.; 2],
            scale: 0.5,
        };
        let mut step = GdnBankStep {
            base: crate::session_root::SessionAuthority::new(source_identity)?.binding(),
            prior: 0,
            next: 2,
            q: &[1.; 4],
            k: &[2.; 4],
            v: &[3.; 8],
            coefficients: GdnBankCoefficients::Log1p(region),
        };
        let mut gate = GdnRmsGate {
            gamma: &[1.; 2],
            eps: 1e-6,
            gate: &[0.; 8],
        };
        step.validate_rows(shape, 8, 2)?;
        gate.validate_rows(shape, 2)?;
        assert!(step.validate_rows(shape, 16, 2).is_err());
        region.beta = &[1., 1., 1., f32::NAN];
        step.coefficients = GdnBankCoefficients::Log1p(region);
        assert!(step.validate_rows(shape, 8, 2).is_err());
        gate.gamma = &[1.; 4];
        assert!(gate.validate_rows(shape, 2).is_err());
        Ok(())
    }

    #[test]
    fn completed_region_rejects_shape_nan_and_infinity() {
        let weight = [0u8; 18];
        let activations = [0.0f32; 32];
        let region = MatVecRegion {
            source_identity: SourceIdentity::unbound(),
            tensor_name: "blk.0.attn_gate.weight",
            kind: StoredTensorEncoding::Quantized(crate::encoding::QuantScheme::Q4_0),
            columns: 32,
            rows: 1,
            packed_weights: &weight,
            activation: &activations,
        };
        assert!(validate_completed(region, &[0.0]).is_ok());
        assert!(validate_completed(region, &[]).is_err());
        assert!(validate_completed(region, &[1.0, 2.0]).is_err());
        assert!(validate_completed(region, &[f32::NAN]).is_err());
        assert!(validate_completed(region, &[f32::INFINITY]).is_err());
    }
}

#[cfg(test)]
mod silu_tests {
    use super::*;
    #[test]
    fn silu_validation_and_explicit_unsupported() {
        struct MatrixOnly;
        impl MatVecKernel for MatrixOnly {
            fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
                Ok(RegionExecution::Unsupported)
            }
        }
        let r = SiluRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "silu",
            input: &[0.0, -0.0, -3.0],
            multiplier: None,
        };
        r.validate().unwrap();
        assert!(matches!(
            MatrixOnly.try_silu(r).unwrap(),
            RegionExecution::Unsupported
        ));
        assert!(
            SiluRegion {
                multiplier: Some(&[1.0]),
                ..r
            }
            .validate()
            .is_err()
        );
        assert!(
            SiluRegion {
                input: &[f32::NAN],
                ..r
            }
            .validate()
            .is_err()
        );
        assert!(SiluRegion { input: &[], ..r }.validate().is_err());
    }
}

#[cfg(test)]
mod coefficient_tests {
    use super::*;
    #[test]
    fn coefficient_shape_values_and_optional_unsupported() {
        struct MatrixOnly;
        impl MatVecKernel for MatrixOnly {
            fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
                Ok(RegionExecution::Unsupported)
            }
        }
        let r = GdnCoefficientRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "gdn.coefficients",
            alpha: &[0., 1.],
            beta: &[1., 0.],
            dt: &[-3., -4.],
            a: &[-1., -2.],
            scale: 0.5,
        };
        r.validate().unwrap();
        assert!(matches!(
            MatrixOnly.try_gdn_coefficients(r).unwrap(),
            GdnCoefficientExecution::Unsupported
        ));
        for bad in [
            GdnCoefficientRegion { dt: &[], ..r },
            GdnCoefficientRegion {
                alpha: &[f32::NAN, 1.],
                ..r
            },
            GdnCoefficientRegion { scale: 0., ..r },
        ] {
            assert!(bad.validate().is_err());
        }
    }
}

#[cfg(test)]
mod rope_tests {
    use super::*;
    #[test]
    fn rope_proposal_validation_rejects_bad_geometry_and_immutable_copy_changes() {
        struct MatrixOnly;
        impl MatVecKernel for MatrixOnly {
            fn try_execute(&self, _: MatVecRegion<'_>) -> Result<RegionExecution> {
                Ok(RegionExecution::Unsupported)
            }
        }
        let values = [-0.0f32, 0., 1., 2.];
        let r = RopeKvRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "rope",
            query: &values,
            key: &values,
            value: &values,
            head_width: 4,
            query_heads: 1,
            kv_heads: 1,
            rotate: 2,
            position: 1,
            theta_scale: 0.5,
        };
        r.validate().unwrap();
        assert!(matches!(
            MatrixOnly.try_rope_kv(r).unwrap(),
            RopeKvExecution::Unsupported
        ));
        for bad in [
            RopeKvRegion { rotate: 5, ..r },
            RopeKvRegion { kv_heads: 0, ..r },
            RopeKvRegion {
                head_width: usize::MAX,
                ..r
            },
            RopeKvRegion {
                position: usize::MAX,
                ..r
            },
        ] {
            assert!(bad.validate().is_err());
        }
        let mut ready = RopeKvCompleted {
            query: values.to_vec(),
            key: values.to_vec(),
            value: values.to_vec(),
        };
        ready.validate(r).unwrap();
        ready.value[0] = 0.;
        assert!(ready.validate(r).is_err());
        ready.value = values.to_vec();
        ready.key[2] = 3.;
        assert!(ready.validate(r).is_err());
    }
}

#[cfg(test)]
mod attention_tests {
    use super::*;
    #[test]
    fn scaled_pairs_check_both_planes_and_the_tail() {
        for n in [17, 1025] {
            let (x, y) = (&mut [0.; 1025][..n], &mut [0.; 1025][..n]);
            x[n - 1] = -0.;
            y[n - 1] = -0.;
            assert!(valid_scaled_pairs(x, y, 2., finite_bits));
            assert!(!valid_scaled_pairs(x, y, 0.5, valid_probability));
            assert!(!all_probabilities_f32(y));
            y[n - 1] = 0.;
            assert!(!valid_scaled_pairs(x, y, 2., finite_bits));
            x[n - 1] = 0.;
            x[3] = -f32::MAX;
            y[3] = f32::NEG_INFINITY;
            assert!(!valid_scaled_pairs(x, y, 2., finite_bits));
            x[3] = 1.5;
            y[3] = 0.75;
            assert!(!valid_scaled_pairs(x, y, 0.5, valid_probability));
            assert!(all_probabilities_f32(y));
            x[3] = 1.;
            y[3] = 0.5;
            assert!(valid_scaled_pairs(x, y, 0.5, valid_probability));
        }
    }

    #[test]
    fn qk_validates_complete_shape_and_original_scale_bits() {
        let query = [1.0f32; 64];
        let keys = [Arc::<[f32]>::from(vec![2.0; 32])];
        let r = AttentionQkRegion {
            source_identity: SourceIdentity::unbound(),
            operation: "qk",
            query: &query,
            keys: &keys,
            head_width: 32,
            query_heads: 2,
            kv_heads: 1,
            scale: 0.5,
        };
        r.validate().unwrap();
        let mut invalid = keys[0].to_vec();
        invalid[31] = f32::INFINITY;
        let invalid = [Arc::clone(&keys[0]), invalid.into()];
        for bad in [
            AttentionQkRegion {
                keys: &invalid,
                ..r
            },
            AttentionQkRegion { keys: &[], ..r },
            AttentionQkRegion {
                head_width: usize::MAX,
                ..r
            },
            AttentionQkRegion { kv_heads: 0, ..r },
            AttentionQkRegion {
                scale: f32::NAN,
                ..r
            },
        ] {
            assert!(bad.compute(|_| unreachable!()).is_err());
        }
        let mut ready = AttentionQkCompleted {
            dots: vec![-0.0, 2.0],
            scores: vec![-0.0, 1.0],
        };
        ready.validate(r).unwrap();
        ready.scores[0] = 0.0;
        assert!(ready.validate(r).is_err());
        ready.scores[0] = -0.0;
        ready.scores[1] = 0.5;
        assert!(ready.validate(r).is_err());
        ready.scores[1] = 1.0;
        ready.dots.pop();
        assert!(ready.validate(r).is_err());
        assert!(r.compute(|_| ready).is_err());
    }
}
