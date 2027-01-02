//! Ordered ReferenceV1 producers on Linux gfx1151 Wave32.
use super::raw::{check_launch, source_hash};
use crate::attention_softmax::MAX_WIDTH;
use crate::program_kernels::{INVALID_REDUCTION, NONFINITE_VALUE, OUTSIDE_INTERVAL};
use crate::resident_program::BufferRange;
use cubecl::{
    client::Client,
    prelude::{CubeCount, ElemType, KernelId, Scope},
    server::{Handle, KernelArguments, MetadataBindingInfo},
};
use cubecl_core::ir::{
    AddressType, UIntKind,
    metadata::Info,
    settings::{Dim3, ExecutionMode, KernelSettings},
};
use cubecl_server::kernel::{
    BufferIOAttr, CubeKernel, KernelDefinition, KernelMetadata, PrecompiledSource,
};
use zerogravity_core::{Error, Result};

pub(crate) const MAX_HEAD_WIDTH: usize = 4096;
pub(crate) const MAX_RMS_WIDTH: usize = 16384;
pub(crate) const MAX_TOP_K_WIDTH: usize = 4096;
pub(crate) const MAX_POOL_GROUPS: usize = 8192;
pub(crate) const MAX_POOL_ROWS: usize = crate::quantization::activation_fused::MAX_PACKED_ROWS;
const SOFTMAX_CACHE: usize = 4096;
pub(crate) const SOFTMAX_SHARED_BYTES: usize = (SOFTMAX_CACHE + SOFTMAX_CACHE / 8) * 4;
// FP32 scores and u16 permutation. Softmax also needs one subtotal per eight lanes.
const RANK_BYTES: usize = size_of::<f32>() + size_of::<u16>();
const TOP_K_SHARED_BYTES: usize = MAX_TOP_K_WIDTH * RANK_BYTES + MAX_TOP_K_WIDTH / 8 * 4;

pub(crate) fn pool_selection(groups: usize, scored: bool) -> (&'static str, usize) {
    let wide = groups > MAX_TOP_K_WIDTH;
    let kernel = match (wide, scored) {
        (false, false) => "zg_f32_pool_select",
        (true, false) => "zg_f32_pool_select_wide",
        (false, true) => "zg_f32_pool_rank",
        (true, true) => "zg_f32_pool_rank_wide",
    };
    let capacity = if wide {
        MAX_POOL_GROUPS
    } else {
        MAX_TOP_K_WIDTH
    };
    (kernel, capacity * RANK_BYTES)
}

const SOURCE: &str = concat!(
    include_str!("ordered.hip"),
    include_str!("f32_inverse.hip"),
    include_str!("f32_wave.hip"),
    include_str!("ordered_f32.hip")
);

struct Kernel(&'static str);

impl KernelMetadata for Kernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(Dim3::new_1d(128)).info((
            self.0,
            const { source_hash(SOURCE) },
            MAX_WIDTH,
            SOFTMAX_CACHE,
            MAX_TOP_K_WIDTH,
            MAX_POOL_GROUPS,
            NONFINITE_VALUE,
            INVALID_REDUCTION,
            OUTSIDE_INTERVAL,
        ))
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for Kernel {
    fn define(&self) -> KernelDefinition {
        let settings =
            KernelSettings::new(Dim3::new_1d(128), ExecutionMode::Checked, AddressType::U32);
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: format!(
                "#define ZG_SOFTMAX_MAX {MAX_WIDTH}u\n\
                 #define ZG_SOFTMAX_CACHE {SOFTMAX_CACHE}u\n\
                 #define ZG_TOP_K_MAX {MAX_TOP_K_WIDTH}u\n\
                 #define ZG_POOL_MAX {MAX_POOL_GROUPS}u\n\
                 #define ZG_NONFINITE_VALUE {NONFINITE_VALUE}u\n\
                 #define ZG_INVALID_REDUCTION {INVALID_REDUCTION}u\n\
                 #define ZG_INTERVAL {OUTSIDE_INTERVAL}u\n\
                 {SOURCE}"
            ),
            entrypoint_name: self.0.into(),
            lang: "hip",
        })
    }
}

pub(crate) enum Operation<'a> {
    Rms {
        width: usize,
        eps: f32,
        input: &'a Handle,
        gamma: &'a Handle,
        output: &'a Handle,
    },
    /// `[token, stream, channel]` with one gamma row per stream.
    RmsStreams {
        width: usize,
        streams: usize,
        eps: f32,
        input: &'a Handle,
        gamma: &'a Handle,
        output: &'a Handle,
    },
    Add {
        left: &'a Handle,
        right: &'a Handle,
        output: &'a Handle,
    },
    Rope {
        rows: usize,
        width: usize,
        pairs: usize,
        kv: usize,
        inputs: [&'a Handle; 3],
        trig: &'a Handle,
        outputs: [&'a Handle; 3],
    },
    /// `[row, head, channel]` with one shared trig table per row.
    Rotary {
        rows: usize,
        width: usize,
        pairs: usize,
        input: &'a Handle,
        trig: &'a Handle,
        output: &'a Handle,
    },
    /// Consecutive raw keys starting at zero-based `phase`. Emit the closed
    /// groups' means in order and exactly one final partial sum.
    PoolSum {
        rows: usize,
        phase: usize,
        ratio: usize,
        key: &'a Handle,
        prior: &'a Handle,
        next: &'a Handle,
        pooled: &'a Handle,
    },
    /// Score the complete prefix of `[capacity, width]`. With `select`,
    /// rank in the same workgroup instead of writing a score plane.
    PoolScores {
        width: usize,
        heads: usize,
        capacity: usize,
        complete: usize,
        select: Option<usize>,
        scale: f32,
        query: &'a Handle,
        keys: &'a Handle,
        output: &'a Handle,
    },
    /// As for fused selection: `k` ascending group IDs and a cutoff tie flag.
    PoolRank {
        complete: usize,
        k: usize,
        scores: &'a Handle,
        output: &'a Handle,
    },
    Softmax {
        capacity: usize,
        valid: usize,
        scores: &'a Handle,
        probabilities: &'a Handle,
    },
    /// Consecutive dense rows; `valid` is the first visible prefix.
    SoftmaxRows {
        rows: usize,
        capacity: usize,
        valid: usize,
        scores: &'a Handle,
        probabilities: &'a Handle,
    },
    /// Only mapped score producers may emit -inf for absent lanes.
    MaskedSoftmax {
        capacity: usize,
        valid: usize,
        scores: &'a Handle,
        probabilities: &'a Handle,
    },
    VectorDot {
        width: usize,
        weights: &'a Handle,
        inputs: &'a Handle,
        output: &'a Handle,
    },
    /// Full row softmax, then `[token, rank, (numeric index, weight)]`.
    /// `vector` selects eight-lane exponentials and an unpadded scalar tail.
    SoftmaxTopK {
        width: usize,
        k: usize,
        vector: bool,
        logits: &'a Handle,
        tables: &'a Handle,
        output: &'a Handle,
    },
    /// Weighted `[token, rank, channel]` sum, then one gated shared row.
    RankedSum {
        order: &'a [usize],
        width: usize,
        ranks: usize,
        rows: &'a Handle,
        weights: &'a Handle,
        shared: &'a Handle,
        gate: &'a Handle,
        tables: &'a Handle,
        output: &'a Handle,
    },
    Silu {
        input: &'a Handle,
        multiplier: Option<&'a Handle>,
        output: &'a Handle,
    },
    ScalarSilu {
        input: &'a Handle,
        multiplier: Option<&'a Handle>,
        tables: &'a Handle,
        output: &'a Handle,
    },
    /// `[token, (gate, up), channel]` to `[token, channel]` in one pass.
    MergedSilu {
        width: usize,
        input: &'a Handle,
        tables: Option<&'a Handle>,
        output: &'a Handle,
    },
    /// Reduce `[token, stream, channel]` to `[token, channel]`.
    SplitSilu {
        width: usize,
        streams: usize,
        scale: f32,
        gain: f32,
        vector: bool,
        low: &'a Handle,
        gate: Option<&'a Handle>,
        tables: &'a Handle,
        activated: &'a Handle,
        scatter: &'a Handle,
    },
    Mix {
        width: usize,
        streams: usize,
        scale: f32,
        input: &'a Handle,
        gate: &'a Handle,
        tables: &'a Handle,
        output: &'a Handle,
    },
    /// Scatter `[token, stream]` and value `[token, channel]` broadcast independently.
    Inject {
        width: usize,
        streams: usize,
        input: &'a Handle,
        scatter: &'a Handle,
        value: &'a Handle,
        output: &'a Handle,
    },
    /// One gate per `[token, stream]`, applied to the token's shared value.
    GatedDot {
        width: usize,
        streams: usize,
        scale: f32,
        floor: f32,
        key: &'a Handle,
        query: &'a Handle,
        value: &'a Handle,
        tables: &'a Handle,
        output: &'a Handle,
    },
    Ngram {
        heads: usize,
        tokens: &'a Handle,
        controls: &'a Handle,
        output: &'a Handle,
    },
    Scale {
        scale: f32,
        sigmoid_gain: Option<f32>,
        input: &'a Handle,
        tables: &'a Handle,
        output: &'a Handle,
    },
    Sigmoid {
        gate: &'a Handle,
        value: &'a Handle,
        tables: &'a Handle,
        output: &'a Handle,
    },
    Coefficients {
        /// The same dt and A vectors apply to each row of alpha and beta.
        heads: usize,
        /// Use exp().ln_1p() softplus instead of the ReferenceV1 log(1+exp()).
        log1p: bool,
        alpha: &'a Handle,
        beta: &'a Handle,
        dt: &'a Handle,
        a: &'a Handle,
        tables: &'a Handle,
        scale: f32,
        packed: &'a Handle,
        softplus: &'a Handle,
        raw: &'a Handle,
    },
    Conv {
        input: &'a Handle,
        weights: &'a Handle,
        prior: &'a Handle,
        next: &'a Handle,
        output: &'a Handle,
    },
    /// Consecutive `[row, channel]` inputs. Only a continuation reads `next`
    /// in place; `prior` always names the immutable root of the flight.
    ConvRows {
        rows: usize,
        continuation: bool,
        input: &'a Handle,
        weights: &'a Handle,
        prior: &'a Handle,
        alternate: &'a Handle,
        next: &'a Handle,
        output: &'a Handle,
    },
}

impl Operation<'_> {
    /// For stream and ranked operations `n` counts output elements, including
    /// both words of each `SoftmaxTopK` pair and the pool selection tie flag.
    /// `PoolSum` takes the width of one key.
    ///
    /// # Safety
    /// Qualified gfx1151 Wave32 FP mode, original typed flight with disjoint
    /// writes, immutable source tables and initialized status. Retain every
    /// binding through physical completion and check status before publication.
    pub(crate) unsafe fn enqueue(
        self,
        client: &Client,
        n: usize,
        status: &Handle,
    ) -> Result<usize> {
        // SAFETY: the caller already owns the armed submission.
        unsafe { self.enqueue_with(client, n, status, || Ok(1)) }
    }

    /// Run all fallible checks before arming a new submission.
    ///
    /// # Safety
    /// As for `enqueue`; `arm` must protect the bindings through completion.
    pub(crate) unsafe fn enqueue_with<T>(
        self,
        client: &Client,
        n: usize,
        status: &Handle,
        arm: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        // SAFETY: the caller's arm protects these bindings through completion.
        let launch = unsafe { self.prepare(client, n, status) }?;
        let flight = arm()?;
        launch();
        Ok(flight)
    }

    /// Validate and own the launch arguments before arming an ordered chain.
    ///
    /// # Safety
    /// As for `enqueue`; only invoke the returned launch in the armed flight.
    pub(crate) unsafe fn prepare<'a>(
        self,
        client: &'a Client,
        n: usize,
        status: &Handle,
    ) -> Result<impl FnOnce() + use<'a>> {
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};
        if n == 0 || n > u32::MAX as usize / 16 {
            return Err(Error::Limit("FP32 producer extent".into()));
        }
        let bytes = 4 * n;
        let read = |h| (h, bytes, 4, ReadOnly);
        let write = |h| (h, bytes, 4, WriteOnly);
        let tables = |h| {
            (
                h,
                crate::source_transcendentals::TABLES.len() * 8,
                8,
                ReadOnly,
            )
        };
        let stream_width = |width: usize, streams: usize| {
            width
                .checked_mul(streams)
                .filter(|&wide| wide != 0 && n.is_multiple_of(wide))
                .ok_or_else(|| Error::State("FP32 stream geometry".into()))
        };
        let ranked_bytes = |row: usize, count: usize| {
            row.checked_mul(count)
                .filter(|&b| b <= u32::MAX as usize)
                .ok_or_else(|| Error::Limit("FP32 ranked extent".into()))
        };
        let mut checked = None;
        let mut third_output = None;
        let mut grid = n.div_ceil(128);
        let mut grid_y = match self {
            Self::SoftmaxRows { rows, .. } => rows,
            _ => 1,
        };
        let mut info = [n as u64, 0, 0, 0];
        let mut row_map = &[][..];
        let masked = matches!(self, Self::MaskedSoftmax { .. });
        let (entry, bindings): (_, &[_]) = match self {
            Self::Rms {
                width,
                eps,
                input,
                gamma,
                output,
            } => {
                if !(1..=MAX_RMS_WIDTH).contains(&width)
                    || !n.is_multiple_of(width)
                    || !eps.is_finite()
                    || eps <= 0.
                {
                    return Err(Error::State("FP32 RMS geometry".into()));
                }
                grid = n / width;
                info[..2].copy_from_slice(&[width as u64, u64::from(eps.to_bits())]);
                (
                    "zg_f32_rms",
                    &[read(input), (gamma, width * 4, 4, ReadOnly), write(output)],
                )
            }
            Self::RmsStreams {
                width,
                streams,
                eps,
                input,
                gamma,
                output,
            } => {
                let wide = stream_width(width, streams)?;
                if !eps.is_finite() || eps <= 0. {
                    return Err(Error::State("FP32 stream RMS epsilon".into()));
                }
                grid = n / width;
                info = [width as u64, u64::from(eps.to_bits()), streams as u64, 0];
                (
                    "zg_f32_rms",
                    &[read(input), (gamma, wide * 4, 4, ReadOnly), write(output)],
                )
            }
            Self::Add {
                left,
                right,
                output,
            } => ("zg_f32_add", &[read(left), read(right), write(output)]),
            Self::Rope {
                rows,
                width,
                pairs,
                kv,
                inputs: [q, k, v],
                trig,
                outputs: [query, key, value],
            } => {
                if width == 0
                    || !(1..=width / 2).contains(&pairs)
                    || !(1..=n).contains(&kv)
                    || rows == 0
                    || !n.is_multiple_of(rows)
                    || !kv.is_multiple_of(rows)
                    || !(n / rows).is_multiple_of(width)
                    || !(kv / rows).is_multiple_of(width)
                {
                    return Err(Error::State("FP32 rotary geometry".into()));
                }
                grid = ((n + 2 * kv) / rows).div_ceil(128);
                grid_y = rows;
                info[0] = (n / rows) as u64;
                info[1] = (kv / rows) as u64;
                info[2] = width as u64;
                info[3] = pairs as u64;
                (
                    "zg_f32_rope",
                    &[
                        read(q),
                        (k, kv * 4, 4, ReadOnly),
                        (v, kv * 4, 4, ReadOnly),
                        (trig, rows * pairs * 8, 4, ReadOnly),
                        write(query),
                        (key, kv * 4, 4, WriteOnly),
                        (value, kv * 4, 4, WriteOnly),
                    ],
                )
            }
            Self::Rotary {
                rows,
                width,
                pairs,
                input,
                trig,
                output,
            } => {
                if !(1..=MAX_HEAD_WIDTH).contains(&width)
                    || !(1..=width / 2).contains(&pairs)
                    || rows == 0
                    || !n.is_multiple_of(rows)
                    || !(n / rows).is_multiple_of(width)
                {
                    return Err(Error::State("FP32 rotary geometry".into()));
                }
                checked = Some((output, None, 0));
                grid = (n / rows).div_ceil(128);
                grid_y = rows;
                info = [(n / rows) as u64, width as u64, pairs as u64, 0];
                (
                    "zg_f32_rotary",
                    &[
                        read(input),
                        (trig, rows * pairs * 8, 4, ReadOnly),
                        write(output),
                    ],
                )
            }
            Self::PoolSum {
                rows,
                phase,
                ratio,
                key,
                prior,
                next,
                pooled,
            } => {
                if n > MAX_HEAD_WIDTH
                    || !(1..=MAX_POOL_ROWS).contains(&rows)
                    || phase >= ratio
                    || ratio > u32::MAX as usize
                    || phase > u32::MAX as usize - rows
                {
                    return Err(Error::State("FP32 pool sum geometry".into()));
                }
                let closed = (phase + rows) / ratio;
                grid_y = (phase + rows).div_ceil(ratio);
                checked = Some((next, Some(pooled), 0));
                info[1] = ((phase as u64) << 32) | rows as u64;
                info[2] = ratio as u64;
                info[3] = u64::from((ratio as f32).recip().to_bits());
                (
                    "zg_f32_pool_sum",
                    &[
                        (key, rows * bytes, 4, ReadOnly),
                        read(prior),
                        write(next),
                        (pooled, closed.max(1) * bytes, 4, WriteOnly),
                    ],
                )
            }
            Self::PoolScores {
                width,
                heads,
                capacity,
                complete,
                select,
                scale,
                query,
                keys,
                output,
            } => {
                // The source score uses a distinct FP64 fold for a ragged tail.
                if !(1..=MAX_HEAD_WIDTH).contains(&width)
                    || !width.is_multiple_of(32)
                    || heads == 0
                    || !(1..=MAX_POOL_GROUPS).contains(&capacity)
                    || !(1..=capacity).contains(&complete)
                    || !scale.is_finite()
                    || scale <= 0.
                {
                    return Err(Error::State("FP32 pool selection geometry".into()));
                }
                let query_bytes = ranked_bytes(4 * width, heads)?;
                let key_bytes = ranked_bytes(4 * width, capacity)?;
                let (kernel, shared) = match select {
                    Some(k) if (1..complete).contains(&k) && k == n - 1 => {
                        grid = 1;
                        pool_selection(complete, false)
                    }
                    None if n == complete => {
                        grid = complete.div_ceil(4);
                        ("zg_f32_pool_scores", 0)
                    }
                    _ => return Err(Error::State("FP32 pool score output".into())),
                };
                checked = Some((output, None, shared));
                info = [
                    width as u64,
                    heads as u64,
                    ((select.unwrap_or(0) as u64) << 32) | complete as u64,
                    u64::from(scale.to_bits()),
                ];
                (
                    kernel,
                    &[
                        (query, query_bytes, 4, ReadOnly),
                        (keys, key_bytes, 4, ReadOnly),
                        write(output),
                    ],
                )
            }
            Self::PoolRank {
                complete,
                k,
                scores,
                output,
            } => {
                if complete > MAX_POOL_GROUPS || !(1..complete).contains(&k) || k != n - 1 {
                    return Err(Error::State("FP32 pool rank geometry".into()));
                }
                grid = 1;
                let (kernel, shared) = pool_selection(complete, true);
                checked = Some((output, None, shared));
                info[2] = ((k as u64) << 32) | complete as u64;
                (
                    kernel,
                    &[(scores, complete * 4, 4, ReadOnly), write(output)],
                )
            }
            Self::SoftmaxRows {
                capacity,
                valid,
                scores,
                probabilities,
                ..
            }
            | Self::MaskedSoftmax {
                capacity,
                valid,
                scores,
                probabilities,
            }
            | Self::Softmax {
                capacity,
                valid,
                scores,
                probabilities,
            } => {
                if !(1..=MAX_WIDTH).contains(&capacity)
                    || !(1..=capacity).contains(&valid)
                    || !(1..=capacity - valid + 1).contains(&grid_y)
                    || !n.is_multiple_of(capacity * grid_y)
                {
                    return Err(Error::State("FP32 softmax geometry".into()));
                }
                grid = n / (capacity * grid_y);
                checked = Some((probabilities, None, SOFTMAX_SHARED_BYTES));
                info[2] = u64::from(masked);
                info[..2].copy_from_slice(&[capacity as u64, valid as u64]);
                (
                    "zg_f32_softmax",
                    &[read(scores), (probabilities, bytes, 4, ReadWrite)],
                )
            }
            Self::VectorDot {
                width,
                weights,
                inputs,
                output,
            } => {
                if width == 0 || width > u32::MAX as usize / 4 {
                    return Err(Error::State("FP32 vector width".into()));
                }
                grid = n.div_ceil(4);
                info[1] = width as u64;
                (
                    "zg_f32_vector_dot",
                    &[
                        (weights, 4 * width, 4, ReadOnly),
                        (inputs, ranked_bytes(bytes, width)?, 4, ReadOnly),
                        write(output),
                    ],
                )
            }
            Self::SoftmaxTopK {
                width,
                k,
                vector,
                logits,
                tables: t,
                output,
            } => {
                if !(1..=MAX_TOP_K_WIDTH).contains(&width)
                    || !(1..=width).contains(&k)
                    || !n.is_multiple_of(2 * k)
                {
                    return Err(Error::State("FP32 softmax top-k geometry".into()));
                }
                grid = n / (2 * k);
                let logits_bytes = ranked_bytes(4 * width, grid)?;
                checked = Some((output, None, TOP_K_SHARED_BYTES));
                info = [width as u64, k as u64, u64::from(vector), 0];
                (
                    "zg_f32_softmax_top_k",
                    &[
                        (logits, logits_bytes, 4, ReadOnly),
                        tables(t),
                        write(output),
                    ],
                )
            }
            Self::RankedSum {
                order,
                width,
                ranks,
                rows,
                weights,
                shared,
                gate,
                tables: t,
                output,
            } => {
                if width == 0 || !n.is_multiple_of(width) || !(1..=MAX_TOP_K_WIDTH).contains(&ranks)
                {
                    return Err(Error::State("FP32 ranked sum geometry".into()));
                }
                let rows_bytes = ranked_bytes(bytes, ranks)?;
                if !order.is_empty() {
                    let count = n / width * ranks;
                    if order.len() != count || order.iter().any(|&i| i >= count) {
                        return Err(Error::State("FP32 ranked row index".into()));
                    }
                    row_map = order;
                }
                checked = Some((output, None, 0));
                info = [n as u64, width as u64, ranks as u64, order.len() as u64];
                (
                    "zg_f32_ranked_sum",
                    &[
                        (rows, rows_bytes, 4, ReadOnly),
                        (weights, rows_bytes / width, 4, ReadOnly),
                        read(shared),
                        (gate, bytes / width, 4, ReadOnly),
                        tables(t),
                        write(output),
                    ],
                )
            }
            Self::Silu {
                input,
                multiplier,
                output,
            } => {
                info[1] = u64::from(multiplier.is_some());
                (
                    "zg_f32_silu",
                    &[
                        read(input),
                        read(multiplier.unwrap_or(input)),
                        write(output),
                    ],
                )
            }
            Self::ScalarSilu {
                input,
                multiplier,
                tables: t,
                output,
            } => {
                info[1] = u64::from(multiplier.is_some());
                (
                    "zg_f32_scalar_silu",
                    &[
                        read(input),
                        read(multiplier.unwrap_or(input)),
                        tables(t),
                        write(output),
                    ],
                )
            }
            Self::MergedSilu {
                width,
                input,
                tables: t,
                output,
            } => {
                stream_width(width, 1)?;
                info[1] = 1;
                info[2] = width as u64;
                checked = Some((output, None, 0));
                let pair = || (input, 2 * bytes, 4, ReadOnly);
                match t {
                    Some(t) => (
                        "zg_f32_scalar_silu",
                        &[pair(), pair(), tables(t), write(output)],
                    ),
                    None => ("zg_f32_silu", &[pair(), pair(), write(output)]),
                }
            }
            Self::SplitSilu {
                width,
                streams,
                scale,
                gain,
                vector,
                low,
                gate,
                tables: t,
                activated,
                scatter,
            } => {
                stream_width(width, 1)?;
                let tail = ranked_bytes(bytes / width, streams)?;
                let total = bytes
                    .checked_add(tail)
                    .filter(|&b| b <= u32::MAX as usize)
                    .ok_or_else(|| Error::Limit("FP32 split projection extent".into()))?;
                if streams == 0 || !scale.is_finite() || !gain.is_finite() {
                    return Err(Error::Malformed("FP32 split gate".into()));
                }
                grid = (total / 4).div_ceil(128);
                info[1] = width as u64 | (u64::from(gate.is_none()) << 32);
                info[2] = streams as u64 | (u64::from(vector) << 32);
                info[3] = u64::from(scale.to_bits()) | (u64::from(gain.to_bits()) << 32);
                checked = Some((activated, Some(scatter), 0));
                (
                    "zg_f32_split_silu",
                    &[
                        (low, if gate.is_some() { bytes } else { total }, 4, ReadOnly),
                        (
                            gate.unwrap_or(low),
                            if gate.is_some() { tail } else { total },
                            4,
                            ReadOnly,
                        ),
                        tables(t),
                        write(activated),
                        (scatter, tail, 4, WriteOnly),
                    ],
                )
            }
            Self::Mix {
                width,
                streams,
                scale,
                input,
                gate,
                tables: t,
                output,
            } => {
                if width == 0 || streams == 0 || !n.is_multiple_of(width) || !scale.is_finite() {
                    return Err(Error::State("FP32 stream mix geometry".into()));
                }
                let expanded = bytes
                    .checked_mul(streams)
                    .filter(|&b| b <= u32::MAX as usize)
                    .ok_or_else(|| Error::Limit("FP32 stream mix extent".into()))?;
                info = [
                    n as u64,
                    width as u64,
                    streams as u64,
                    u64::from(scale.to_bits()),
                ];
                (
                    "zg_f32_mix",
                    &[
                        (input, expanded, 4, ReadOnly),
                        (gate, expanded, 4, ReadOnly),
                        tables(t),
                        write(output),
                    ],
                )
            }
            Self::Inject {
                width,
                streams,
                input,
                scatter,
                value,
                output,
            } => {
                stream_width(width, streams)?;
                info[1] = width as u64;
                info[2] = streams as u64;
                (
                    "zg_f32_inject",
                    &[
                        read(input),
                        (scatter, bytes / width, 4, ReadOnly),
                        (value, bytes / streams, 4, ReadOnly),
                        write(output),
                    ],
                )
            }
            Self::GatedDot {
                width,
                streams,
                scale,
                floor,
                key,
                query,
                value,
                tables: t,
                output,
            } => {
                stream_width(width, streams)?;
                if !scale.is_finite() || !floor.is_finite() || floor < 0. {
                    return Err(Error::State("FP32 gated dot parameters".into()));
                }
                grid = n / width;
                info = [
                    width as u64,
                    streams as u64,
                    u64::from(scale.to_bits()),
                    u64::from(floor.to_bits()),
                ];
                (
                    "zg_f32_gated_dot",
                    &[
                        read(key),
                        read(query),
                        (value, bytes / streams, 4, ReadOnly),
                        tables(t),
                        write(output),
                    ],
                )
            }
            Self::Ngram {
                heads,
                tokens,
                controls,
                output,
            } => {
                if heads == 0 || !heads.is_multiple_of(2) || !n.is_multiple_of(heads) {
                    return Err(Error::State("HIP n-gram head geometry".into()));
                }
                info[1] = heads as u64;
                checked = Some((output, None, 0));
                (
                    "zg_ngram_rows",
                    &[
                        (tokens, bytes / heads, 4, ReadOnly),
                        (controls, (6 + 2 * heads) * 8, 8, ReadOnly),
                        write(output),
                    ],
                )
            }
            Self::Scale {
                scale,
                sigmoid_gain,
                input,
                tables: t,
                output,
            } => {
                if !scale.is_finite() || sigmoid_gain.is_some_and(|x| !x.is_finite()) {
                    return Err(Error::Malformed("HIP row scale".into()));
                }
                info[1] = u64::from(scale.to_bits());
                info[2] = u64::from(sigmoid_gain.is_some());
                info[3] = u64::from(sigmoid_gain.unwrap_or_default().to_bits());
                checked = Some((output, None, 0));
                ("zg_f32_scale", &[read(input), tables(t), write(output)])
            }
            Self::Sigmoid {
                gate,
                value,
                tables: t,
                output,
            } => (
                "zg_f32_sigmoid",
                &[read(gate), read(value), tables(t), write(output)],
            ),
            Self::Coefficients {
                heads,
                log1p,
                alpha,
                beta,
                dt,
                a,
                tables: t,
                scale,
                packed,
                softplus,
                raw,
            } => {
                if heads == 0 || !n.is_multiple_of(heads) {
                    return Err(Error::State("FP32 coefficient head geometry".into()));
                }
                info[1] = u64::from(scale.to_bits());
                info[2] = u64::from(log1p);
                info[3] = heads as u64;
                (
                    "zg_f32_coefficients",
                    &[
                        read(alpha),
                        read(beta),
                        (dt, heads * 4, 4, ReadOnly),
                        (a, heads * 4, 4, ReadOnly),
                        tables(t),
                        (packed, bytes * 3, 4, WriteOnly),
                        write(softplus),
                        write(raw),
                    ],
                )
            }
            Self::Conv {
                input,
                weights,
                prior,
                next,
                output,
            } => (
                "zg_f32_conv",
                &[
                    read(input),
                    (weights, bytes * 4, 4, ReadOnly),
                    (prior, bytes * 3, 4, ReadOnly),
                    (next, bytes * 3, 4, WriteOnly),
                    write(output),
                ],
            ),
            Self::ConvRows {
                rows,
                continuation,
                input,
                weights,
                prior,
                alternate,
                next,
                output,
            } => {
                if rows < 2 || !rows.is_multiple_of(2) || !n.is_multiple_of(rows) {
                    return Err(Error::State("FP32 convolution prompt geometry".into()));
                }
                let channels = n / rows;
                let history = channels * 3 * 4;
                let access = if continuation { ReadWrite } else { WriteOnly };
                checked = Some((output, Some(next), 0));
                third_output = Some(alternate);
                grid = channels.div_ceil(128);
                info = [channels as u64, rows as u64, u64::from(continuation), 0];
                (
                    "zg_f32_conv_rows",
                    &[
                        read(input),
                        (weights, channels * 4 * 4, 4, ReadOnly),
                        (prior, history, 4, ReadOnly),
                        (alternate, history, 4, WriteOnly),
                        (next, history, 4, access),
                        write(output),
                    ],
                )
            }
        };
        // HIP also bounds the number of work-items along a grid axis.
        if grid > u32::MAX as usize / 128 {
            return Err(Error::Limit("FP32 producer grid".into()));
        }
        check_launch(
            client,
            [grid, grid_y],
            bindings
                .iter()
                .map(|&(h, b, a, _)| (h, b, a))
                .chain([(status, 4, 4)]),
        )?;
        if let Some((output, second, shared_bytes)) = checked {
            let limits = client.properties();
            let hw = &limits.hardware;
            // check_launch covers grid x/y and exact views. Include the sticky
            // status and custom metadata pointer in the argument count.
            if !super::gfx1151_wave32(client, 128)
                || hw.max_cube_dim.0 < 128
                || hw.max_cube_dim.1 == 0
                || hw.max_cube_dim.2 == 0
                || hw.max_cube_count.2 == 0
                || hw.max_shared_memory_size < shared_bytes
                || hw.max_bindings < bindings.len() as u32 + 2
            {
                return Err(Error::Unsupported("HIP FP32 launch limits".into()));
            }
            let page = limits.memory.max_page_size;
            if ((info.len() + row_map.len()) * size_of::<u64>()) as u64 > page
                || bindings.iter().any(|&(_, b, _, _)| b as u64 > page)
            {
                return Err(Error::Limit("HIP FP32 binding extent".into()));
            }
            let flags = BufferRange::new(status)?;
            let result = BufferRange::new(output)?;
            let others = [
                second.map(BufferRange::new).transpose()?,
                third_output.map(BufferRange::new).transpose()?,
            ];
            let overlaps_other =
                |view: &BufferRange| others.iter().flatten().any(|s| s.overlaps(view));
            if overlaps_other(&result) || matches!(&others, [Some(a), Some(b)] if a.overlaps(b)) {
                return Err(Error::State("overlapping HIP FP32 outputs".into()));
            }
            for &(handle, _, _, io) in bindings {
                let view = BufferRange::new(handle)?;
                let aliases_read =
                    matches!(io, ReadOnly) && (result.overlaps(&view) || overlaps_other(&view));
                if flags.overlaps(&view) || aliases_read {
                    return Err(Error::State("overlapping HIP FP32 writes".into()));
                }
            }
        }
        let mut args = KernelArguments::new();
        for &(h, _, _, io) in bindings {
            args = args.with_buffer_io(h.clone().binding(), io);
        }
        let mut metadata = Vec::with_capacity(info.len() + row_map.len());
        metadata.extend(info);
        metadata.extend(row_map.iter().map(|&i| i as u64));
        let args = args
            .with_buffer_io(status.clone().binding(), ReadWrite)
            .with_info(MetadataBindingInfo::custom(metadata));
        Ok(move || {
            client.launch(
                Box::new(Kernel(entry)),
                CubeCount::Static(grid as u32, grid_y as u32, 1),
                args,
            )
        })
    }
}

#[cfg(all(test, feature = "qualification"))]
mod tests;
