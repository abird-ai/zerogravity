//! RDNA3 wave32 BF16 matrix multiplication with native FP32 accumulation.
//! Different reduction identity from the CPU64 reference; never substitute it
//! under that contract. No allocator, stream, model or publication authority.
use super::raw::{check_launch, source_hash};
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

const SOURCE: &str = include_str!("wmma.hip");
const VECTOR_SOURCE: &str = concat!(
    include_str!("wmma.hip"),
    include_str!("wmma_vectorized.hip")
);
const STAGGERED_SOURCE: &str =
    concat!(include_str!("wmma.hip"), include_str!("wmma_staggered.hip"));
const GATE_UP_SOURCE: &str = concat!(include_str!("wmma.hip"), include_str!("wmma_gate_up.hip"));

/// Bypass ordinary weight caching for independent one-use projection operands.
/// Activation loads retain their original cache policy.
pub(crate) const STREAM_WEIGHTS: usize = 2;
/// Original cyclic stock K traversal, not a split or reordered reduction.
/// The inspected large-K BBS TN route has all 32 stagger offsets available.
pub(crate) const CYCLIC_K: usize = 4;
pub(crate) const STREAM_CYCLIC: usize = STREAM_WEIGHTS | CYCLIC_K;
/// Reuse one weight fragment across two independent activation tiles.
pub(crate) const REUSE_WEIGHTS: usize = 8;

const fn activation_tile_rows(policy: usize) -> usize {
    if policy & REUSE_WEIGHTS != 0 { 32 } else { 16 }
}

fn vector_source<const K: usize, const W: usize, const T: usize, const POLICY: usize>() -> String {
    if K == 128 && W == 4 && T == 1 && POLICY == 0 {
        VECTOR_SOURCE.into()
    } else {
        format!(
            "#define ZG_WMMA_K_BLOCK {K}\n#define ZG_WMMA_WAVES {W}\n#define ZG_WMMA_OUTPUT_TILES {T}\n#define ZG_WMMA_POLICY {POLICY}\n{VECTOR_SOURCE}"
        )
    }
}

#[allow(dead_code)]
pub(crate) struct Bf16Wmma<
    const PACKED: bool = false,
    const TILED: bool = false,
    const VECTOR: bool = false,
    const K: usize = 128,
    const WAVES: usize = 4,
    const TILES: usize = 1,
    const POLICY: usize = 0,
>;
impl<
    const PACKED: bool,
    const TILED: bool,
    const VECTOR: bool,
    const K: usize,
    const WAVES: usize,
    const TILES: usize,
    const POLICY: usize,
> Bf16Wmma<PACKED, TILED, VECTOR, K, WAVES, TILES, POLICY>
{
    const THREADS: u32 = if VECTOR {
        (32 * WAVES) as u32
    } else if PACKED || TILED {
        128
    } else {
        32
    };
}
impl<
    const PACKED: bool,
    const TILED: bool,
    const VECTOR: bool,
    const K: usize,
    const WAVES: usize,
    const TILES: usize,
    const POLICY: usize,
> KernelMetadata for Bf16Wmma<PACKED, TILED, VECTOR, K, WAVES, TILES, POLICY>
{
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(Self::THREADS))
            .info(const { source_hash(if VECTOR { VECTOR_SOURCE } else { SOURCE }) })
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl<
    const PACKED: bool,
    const TILED: bool,
    const VECTOR: bool,
    const K: usize,
    const WAVES: usize,
    const TILES: usize,
    const POLICY: usize,
> CubeKernel for Bf16Wmma<PACKED, TILED, VECTOR, K, WAVES, TILES, POLICY>
{
    fn define(&self) -> KernelDefinition {
        let settings = KernelSettings::new(
            Dim3::new_1d(Self::THREADS),
            ExecutionMode::Checked,
            AddressType::U32,
        );
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: if VECTOR {
                vector_source::<K, WAVES, TILES, POLICY>()
            } else {
                SOURCE.into()
            },
            entrypoint_name: if VECTOR && PACKED {
                "zg_bf16_wmma_vector_packed"
            } else if VECTOR {
                "zg_bf16_wmma_vector_widened"
            } else if PACKED {
                "zg_bf16_wmma_packed"
            } else if TILED {
                "zg_bf16_wmma_widened"
            } else {
                "zg_bf16_wmma"
            }
            .into(),
            lang: "hip",
        })
    }
}

/// Independent full-K projections, concatenating only their workgroup grids.
pub(crate) struct Bf16VectorPair<
    const PACKED: bool,
    const K: usize,
    const WAVES: usize,
    const TILES: usize = 1,
    const POLICY: usize = 0,
>;
impl<const P: bool, const K: usize, const W: usize, const T: usize, const POLICY: usize>
    KernelMetadata for Bf16VectorPair<P, K, W, T, POLICY>
{
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d((32 * W) as u32))
            .info(const { source_hash(VECTOR_SOURCE) })
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl<const P: bool, const K: usize, const W: usize, const T: usize, const POLICY: usize> CubeKernel
    for Bf16VectorPair<P, K, W, T, POLICY>
{
    fn define(&self) -> KernelDefinition {
        let settings = KernelSettings::new(
            Dim3::new_1d((32 * W) as u32),
            ExecutionMode::Checked,
            AddressType::U32,
        );
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: vector_source::<K, W, T, POLICY>(),
            entrypoint_name: if P {
                "zg_bf16_wmma_vector_pair_packed"
            } else {
                "zg_bf16_wmma_vector_pair_widened"
            }
            .into(),
            lang: "hip",
        })
    }
}
/// Packed independent result planes or two adjacent widened result columns.
pub(crate) enum PairOutput<'a> {
    Packed([&'a Handle; 2]),
    Widened {
        output: &'a Handle,
        stride: usize,
        offset: usize,
    },
}
/// # Safety
/// The original flight validates finite source inputs, disjoint views and
/// the exact provider reduction order of both independent projections.
pub(crate) unsafe fn enqueue_vector_pair<
    const K: usize,
    const W: usize,
    const T: usize,
    const POLICY: usize,
>(
    client: &Client,
    [a, b]: [PackedGeometry; 2],
    [first, second, input, status]: [&Handle; 4],
    output: PairOutput<'_>,
) -> Result<()> {
    a.check_vector::<true, K, W, T, POLICY>()?;
    b.check_vector::<true, K, W, T, POLICY>()?;
    let [wa, xa, ya] = a.extents()?;
    let [wb, xb, yb] = b.extents()?;
    if a.requests != b.requests || a.columns != b.columns || xa != xb {
        return Err(Error::State("vector pair shared input geometry".into()));
    }
    let split = a.rows.div_ceil(16 * W * T);
    let gx = split
        .checked_add(b.rows.div_ceil(16 * W * T))
        .ok_or_else(|| Error::Limit("vector pair grid".into()))?;
    let gy = a.requests.div_ceil(activation_tile_rows(POLICY));
    let ro = BufferIOAttr::ReadOnly;
    let wo = BufferIOAttr::WriteOnly;
    let args = KernelArguments::new()
        .with_buffer_io(first.clone().binding(), ro)
        .with_buffer_io(second.clone().binding(), ro)
        .with_buffer_io(input.clone().binding(), ro);
    let bindings = [
        (first, wa, 32),
        (second, wb, 32),
        (input, xa, 32),
        (status, 4, 4),
    ];
    let (kernel, args, stride, offset): (Box<dyn CubeKernel>, _, _, _) = match output {
        PairOutput::Packed([out0, out1]) => {
            check_launch(
                client,
                [gx, gy],
                bindings.into_iter().chain([(out0, ya, 4), (out1, yb, 4)]),
            )?;
            (
                Box::new(Bf16VectorPair::<true, K, W, T, POLICY>),
                args.with_buffer_io(out0.clone().binding(), wo)
                    .with_buffer_io(out1.clone().binding(), wo),
                0,
                0,
            )
        }
        PairOutput::Widened {
            output,
            stride,
            offset,
        } => {
            if offset
                .checked_add(a.rows)
                .and_then(|n| n.checked_add(b.rows))
                .is_none_or(|end| end > stride)
            {
                return Err(Error::State("vector pair widened columns".into()));
            }
            let y = a
                .requests
                .checked_mul(stride)
                .filter(|&n| n <= u32::MAX as usize)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| Error::Limit("vector pair output extent".into()))?;
            check_launch(
                client,
                [gx, gy],
                bindings.into_iter().chain([(output, y, 4)]),
            )?;
            (
                Box::new(Bf16VectorPair::<false, K, W, T, POLICY>),
                args.with_buffer_io(output.clone().binding(), wo),
                stride,
                offset,
            )
        }
    };
    client.launch(
        kernel,
        CubeCount::Static(gx as u32, gy as u32, 1),
        args.with_buffer_io(status.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(MetadataBindingInfo::custom(
                [
                    a.requests,
                    a.columns,
                    a.rows,
                    b.rows,
                    a.weight_pitch,
                    b.weight_pitch,
                    split,
                    stride,
                    offset,
                ]
                .map(|n| n as u64)
                .to_vec(),
            )),
    );
    Ok(())
}

/// Paired full-K projection with the independently rounded table epilogue.
#[allow(dead_code)] // Retained without a selected consumer.
pub(crate) struct Bf16GateUp;
impl KernelMetadata for Bf16GateUp {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(128))
            .info(const { source_hash(GATE_UP_SOURCE) })
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl CubeKernel for Bf16GateUp {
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
            source: GATE_UP_SOURCE.into(),
            entrypoint_name: "zg_bf16_wmma_gate_up".into(),
            lang: "hip",
        })
    }
}

/// Two independent full-K matrices with cyclic stock traversal.
pub(crate) struct Bf16StaggeredPair;
impl KernelMetadata for Bf16StaggeredPair {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(64))
            .info(const { source_hash(STAGGERED_SOURCE) })
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl CubeKernel for Bf16StaggeredPair {
    fn define(&self) -> KernelDefinition {
        let settings =
            KernelSettings::new(Dim3::new_1d(64), ExecutionMode::Checked, AddressType::U32);
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: STAGGERED_SOURCE.into(),
            entrypoint_name: "zg_bf16_wmma_staggered_pair".into(),
            lang: "hip",
        })
    }
}

/// Independent input rows times transposed BF16 weight rows. Both inputs
/// are contiguous packed BF16; output is BF16-rounded, widened F32 with
/// an optional larger destination row stride.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    pub requests: usize,
    pub rows: usize,
    pub columns: usize,
    pub output_stride: usize,
}
impl Geometry {
    fn extents(self) -> Result<[usize; 3]> {
        let Self {
            requests,
            rows,
            columns,
            output_stride,
        } = self;
        let span = || Error::Limit("WMMA projection geometry".into());
        if requests == 0
            || rows == 0
            || columns == 0
            || !columns.is_multiple_of(16)
            || output_stride < rows
        {
            return Err(span());
        }
        let words = [
            rows.checked_mul(columns),
            requests.checked_mul(columns),
            (requests - 1)
                .checked_mul(output_stride)
                .and_then(|n| n.checked_add(rows)),
        ];
        let mut bytes = [0; 3];
        for (i, n) in words.into_iter().enumerate() {
            bytes[i] = n
                .filter(|n| *n <= u32::MAX as usize)
                .and_then(|n| n.checked_mul(if i == 2 { 4 } else { 2 }))
                .ok_or_else(span)?;
        }
        Ok(bytes)
    }

    /// Caller owns the original HIP flight, native capability and non-aliasing
    /// physical buffers. Status is initialized once by the enclosing attempt.
    /// The kernel uses native matrix arithmetic, not CPU64 reference arithmetic.
    ///
    /// # Safety
    /// All four handles must be live, appropriately aligned non-overlapping
    /// views on the same qualified gfx11 client, retained through completion.
    #[allow(dead_code)]
    pub(crate) unsafe fn enqueue(
        self,
        client: &Client,
        weights: &Handle,
        input: &Handle,
        output: &Handle,
        status: &Handle,
    ) -> Result<()> {
        let [w, x, y] = self.extents()?;
        let grid = (self.rows.div_ceil(16), self.requests.div_ceil(16), 1usize);
        enqueue::<false, false, false, 128, 4, 1, 0>(
            client,
            [weights, input, output, status],
            [w, x, y],
            &[self.requests, self.rows, self.columns, self.output_stride],
            [grid.0, grid.1],
        )
    }
}

/// Full-K, output-channel-parallel BF16 projection. Finite packed inputs
/// and the original pitched immutable weight rows belong to the caller.
/// Compact independently rounded BF16 output, no extra workspace.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PackedGeometry {
    pub requests: usize,
    pub rows: usize,
    pub columns: usize,
    pub weight_pitch: usize,
}
#[allow(dead_code)]
impl PackedGeometry {
    fn extents(self) -> Result<[usize; 3]> {
        let span = || Error::Limit("packed WMMA projection geometry".into());
        if self.requests == 0
            || self.rows == 0
            || !self.rows.is_multiple_of(2)
            || self.columns == 0
            || !self.columns.is_multiple_of(16)
            || self.weight_pitch < self.columns
            || !self.weight_pitch.is_multiple_of(16)
        {
            return Err(span());
        }
        let words = [
            self.rows.checked_mul(self.weight_pitch),
            self.requests.checked_mul(self.columns),
            self.requests.checked_mul(self.rows),
        ];
        let mut bytes = [0; 3];
        for (i, n) in words.into_iter().enumerate() {
            bytes[i] = n
                .filter(|n| *n <= u32::MAX as usize)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(span)?;
        }
        Ok(bytes)
    }

    /// # Safety
    /// Same original-flight and non-aliasing requirements as Geometry::enqueue.
    /// Both BF16 inputs must be finite, with the enclosing attempt preserving
    /// pack/weight status. Native numerical identity is separately qualified.
    pub(crate) unsafe fn enqueue<
        const VECTOR: bool,
        const K: usize,
        const WAVES: usize,
        const TILES: usize,
        const POLICY: usize,
    >(
        self,
        client: &Client,
        weights: &Handle,
        input: &Handle,
        output: &Handle,
        status: &Handle,
    ) -> Result<()> {
        self.check_vector::<VECTOR, K, WAVES, TILES, POLICY>()?;
        enqueue::<true, false, VECTOR, K, WAVES, TILES, POLICY>(
            client,
            [weights, input, output, status],
            self.extents()?,
            &[self.requests, self.rows, self.columns, self.weight_pitch],
            [
                self.rows
                    .div_ceil(16 * if VECTOR { WAVES * TILES } else { 4 }),
                self.requests.div_ceil(if VECTOR {
                    activation_tile_rows(POLICY)
                } else {
                    16
                }),
            ],
        )
    }

    /// Pair two independent pitched matrices, retaining both BF16 boundaries.
    ///
    /// # Safety
    /// Original-flight finite inputs and disjoint views, with the admitted
    /// exact source SiLU table. The qualified gfx1151 arithmetic is required.
    pub(crate) unsafe fn enqueue_gate_up(
        self,
        client: &Client,
        [gate, up, input, output, status, table]: [&Handle; 6],
    ) -> Result<()> {
        let [w, x, y] = self.extents()?;
        let [gx, gy] = [self.rows.div_ceil(64), self.requests.div_ceil(16)];
        check_launch(
            client,
            [gx, gy],
            [
                (gate, w, 32),
                (up, w, 32),
                (input, x, 32),
                (output, y, 4),
                (status, 4, 4),
                (table, 65536 * 4, 4),
            ],
        )?;
        client.launch(
            Box::new(Bf16GateUp),
            CubeCount::Static(gx as u32, gy as u32, 1),
            KernelArguments::new()
                .with_buffer_io(gate.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(up.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(input.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(output.clone().binding(), BufferIOAttr::WriteOnly)
                .with_buffer_io(status.clone().binding(), BufferIOAttr::ReadWrite)
                .with_buffer_io(table.clone().binding(), BufferIOAttr::ReadOnly)
                .with_info(MetadataBindingInfo::custom(
                    [self.requests, self.rows, self.columns, self.weight_pitch]
                        .map(|n| n as u64)
                        .to_vec(),
                )),
        );
        Ok(())
    }

    /// Two original equally shaped matrices, each with its own cyclic
    /// K order. Directly widen both independent BF16-rounded results.
    ///
    /// # Safety
    /// Original flight, finite inputs and provider-qualified stagger order.
    /// Both weight views are immutable, disjoint from all writable views.
    pub(crate) unsafe fn enqueue_staggered_pair(
        self,
        client: &Client,
        [first, second, input, output, status]: [&Handle; 5],
        stride: usize,
        offset: usize,
    ) -> Result<()> {
        let [w, x, _] = self.extents()?;
        if !self.columns.is_power_of_two() || self.columns < 128 {
            return Err(Error::Limit("staggered WMMA K geometry".into()));
        }
        if self
            .rows
            .checked_mul(2)
            .and_then(|n| offset.checked_add(n))
            .is_none_or(|end| end > stride)
        {
            return Err(Error::State("staggered WMMA output columns".into()));
        }
        let y = self
            .requests
            .checked_mul(stride)
            .filter(|&n| n <= u32::MAX as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::Limit("staggered WMMA output extent".into()))?;
        let gx = self
            .rows
            .div_ceil(32)
            .checked_mul(2)
            .ok_or_else(|| Error::Limit("staggered WMMA grid".into()))?;
        let gy = self.requests.div_ceil(16);
        check_launch(
            client,
            [gx, gy],
            [
                (first, w, 32),
                (second, w, 32),
                (input, x, 32),
                (output, y, 4),
                (status, 4, 4),
            ],
        )?;
        client.launch(
            Box::new(Bf16StaggeredPair),
            CubeCount::Static(gx as u32, gy as u32, 1),
            KernelArguments::new()
                .with_buffer_io(first.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(second.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(input.clone().binding(), BufferIOAttr::ReadOnly)
                .with_buffer_io(output.clone().binding(), BufferIOAttr::WriteOnly)
                .with_buffer_io(status.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(MetadataBindingInfo::custom(
                    [
                        self.requests,
                        self.rows,
                        self.columns,
                        self.weight_pitch,
                        stride,
                        offset,
                    ]
                    .map(|n| n as u64)
                    .to_vec(),
                )),
        );
        Ok(())
    }

    /// Place BF16-rounded values directly into the original widened output.
    /// Stride/offset are in F32 elements, not a separate allocation.
    ///
    /// # Safety
    /// Same original-flight, finite-input and disjoint-view contract as enqueue.
    pub(crate) unsafe fn enqueue_widened<
        const VECTOR: bool,
        const K: usize,
        const WAVES: usize,
        const TILES: usize,
        const POLICY: usize,
    >(
        self,
        client: &Client,
        [weights, input, output, status]: [&Handle; 4],
        stride: usize,
        offset: usize,
    ) -> Result<()> {
        self.check_vector::<VECTOR, K, WAVES, TILES, POLICY>()?;
        let [w, x, _] = self.extents()?;
        if offset.checked_add(self.rows).is_none_or(|end| end > stride) {
            return Err(Error::State("WMMA output column range".into()));
        }
        let y = self
            .requests
            .checked_mul(stride)
            .filter(|&n| n <= u32::MAX as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Error::Limit("WMMA widened output extent".into()))?;
        enqueue::<false, true, VECTOR, K, WAVES, TILES, POLICY>(
            client,
            [weights, input, output, status],
            [w, x, y],
            &[
                self.requests,
                self.rows,
                self.columns,
                self.weight_pitch,
                stride,
                offset,
            ],
            [
                self.rows
                    .div_ceil(16 * if VECTOR { WAVES * TILES } else { 4 }),
                self.requests.div_ceil(if VECTOR {
                    activation_tile_rows(POLICY)
                } else {
                    16
                }),
            ],
        )
    }

    fn check_vector<
        const VECTOR: bool,
        const K: usize,
        const WAVES: usize,
        const TILES: usize,
        const POLICY: usize,
    >(
        self,
    ) -> Result<()> {
        if VECTOR
            && (!matches!(K, 32 | 64 | 128)
                || !matches!(WAVES, 1 | 2 | 4)
                || !matches!(TILES, 1 | 2)
                || POLICY > 15
                || (POLICY & REUSE_WEIGHTS != 0 && TILES != 1)
                || !self.columns.is_multiple_of(K)
                || (POLICY & CYCLIC_K != 0
                    && (K != 128
                        || TILES != 1
                        || (self.columns < 4096 && !self.columns.is_power_of_two()))))
        {
            return Err(Error::Limit("vectorized WMMA tile geometry".into()));
        }
        Ok(())
    }
}

/// Common raw launch. Both checked geometry adapters borrow the original
/// handles; callers retain their flight and non-aliasing authority.
fn enqueue<
    const PACKED: bool,
    const TILED: bool,
    const VECTOR: bool,
    const K: usize,
    const WAVES: usize,
    const TILES: usize,
    const POLICY: usize,
>(
    client: &Client,
    [weights, input, output, status]: [&Handle; 4],
    [w, x, y]: [usize; 3],
    info: &[usize],
    [gx, gy]: [usize; 2],
) -> Result<()> {
    check_launch(
        client,
        [gx, gy],
        [
            (weights, w, 32),
            (input, x, 32),
            (output, y, 4),
            (status, 4, 4),
        ],
    )?;
    client.launch(
        Box::new(Bf16Wmma::<PACKED, TILED, VECTOR, K, WAVES, TILES, POLICY>),
        CubeCount::Static(gx as u32, gy as u32, 1),
        KernelArguments::new()
            .with_buffer_io(weights.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(input.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(output.clone().binding(), BufferIOAttr::WriteOnly)
            .with_buffer_io(status.clone().binding(), BufferIOAttr::ReadWrite)
            .with_info(MetadataBindingInfo::custom(
                info.iter().map(|&n| n as u64).collect(),
            )),
    );
    Ok(())
}

#[cfg(test)]
mod tests;
