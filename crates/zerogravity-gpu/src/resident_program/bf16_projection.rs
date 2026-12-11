//! Prepared exact source operand; shared full-K64lane dots and original flight.
use super::*;
#[cfg(feature = "hip-source")]
pub(crate) mod compact_ffn;
#[cfg(feature = "hip-source")]
pub(crate) mod projection_pair;
use crate::resident_leases::resident_matrix::{
    Bf16MatrixSource, MatrixUpload, PendingResidentMatrix, ResidentMatrix, UploadScratch,
};
use crate::resident_leases::{
    ResidentInitialization, ResidentLease, ResidentService, ResidentSubmission as Flight,
    source_page,
};
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};
use zerogravity_artifacts::source_weights::{VerifiedMatrix, VerifiedTensorSource};
use zerogravity_core::device_events::{BufferRole, DeviceAccess};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bf16ProjectionStorage {
    Streamed,
    Resident,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FullKProjection {
    Disabled,
    #[cfg(feature = "hip-source")]
    StreamingK64,
    #[cfg(feature = "hip-source")]
    VectorizedK128,
    #[cfg(feature = "hip-source")]
    StreamingK128,
    #[cfg(feature = "hip-source")]
    StreamingCyclicK128,
    #[cfg(feature = "hip-source")]
    CachedCyclicK128,
    #[cfg(feature = "hip-source")]
    StaggeredPair,
}

/// Source/geometry/storage preparation carries no invocation/root authority.
pub(crate) struct PreparedBf16Projection {
    source: VerifiedTensorSource,
    matrix: VerifiedMatrix,
    storage: Bf16ProjectionStorage,
    weight_stride_bytes: usize,
    rows_per_launch: usize,
    launch_row_cap: Option<usize>,
    hoist_packed_indices: bool,
    #[cfg(feature = "hip-source")]
    full_k: FullKProjection,
    #[cfg(feature = "hip-source")]
    prefill_reuse_limit: usize,
    resident: OnceLock<Arc<ResidentMatrix>>,
}
#[derive(Clone, Copy)]
pub(crate) struct Bf16ProjectionBindings<'a> {
    pub input: &'a Handle,
    pub input_lease: &'a ResidentLease,
    pub output: &'a Handle,
    pub output_lease: &'a ResidentLease,
    pub packed: &'a ResidentLease,
    pub accumulation: &'a ResidentLease,
    pub flags: &'a ResidentLease,
    pub status: &'a ResidentLease,
    pub zero: &'a ResidentLease,
}
impl PreparedBf16Projection {
    #[cfg(any(feature = "hip-source", test))]
    pub(crate) fn new(
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        storage: Bf16ProjectionStorage,
    ) -> Result<Arc<Self>> {
        Self::new_with_launch_row_cap(source, matrix, storage, None)
    }
    /// An immutable selected launch-row bound. Vulkan chooses at most 8192 rows
    /// per dispatch because the grid is a device limit, not an allocation
    /// limit; the head 262144-row embedding is therefore 32 exact full-K tiles.
    pub(crate) fn new_with_launch_row_cap(
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        storage: Bf16ProjectionStorage,
        launch_row_cap: Option<usize>,
    ) -> Result<Arc<Self>> {
        Self::new_with_traversal(
            source,
            matrix,
            storage,
            launch_row_cap,
            false,
            0,
            FullKProjection::Disabled,
            0,
        )
    }
    /// Resident full-K64 projection with hoisted packed indices.
    #[cfg(feature = "hip-source")]
    pub(crate) fn new_resident_hoisted(
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        row_padding: usize,
        full_k: FullKProjection,
        prefill_reuse_limit: usize,
    ) -> Result<Arc<Self>> {
        Self::new_with_traversal(
            source,
            matrix,
            Bf16ProjectionStorage::Resident,
            None,
            true,
            row_padding,
            full_k,
            prefill_reuse_limit,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn new_with_traversal(
        source: VerifiedTensorSource,
        matrix: VerifiedMatrix,
        storage: Bf16ProjectionStorage,
        launch_row_cap: Option<usize>,
        hoist_packed_indices: bool,
        row_padding: usize,
        #[allow(unused_variables)] full_k: FullKProjection,
        #[allow(unused_variables)] prefill_reuse_limit: usize,
    ) -> Result<Arc<Self>> {
        if launch_row_cap.is_some_and(|n| n == 0 || n > 8192) {
            return Err(Error::Limit(
                "BF16 selected launch-row bound exceeds 8192".into(),
            ));
        }
        let authenticated = Bf16MatrixSource::new(source.clone(), matrix)?;
        let matrix = authenticated.matrix().clone();
        let rows = matrix.rows();
        let columns = matrix.columns();
        if rows == 0
            || rows > i32::MAX as usize
            || columns == 0
            || !columns.is_multiple_of(64)
            || rows
                .checked_mul(columns)
                .is_none_or(|n| n / 2 > i32::MAX as usize)
        {
            return Err(Error::Limit(
                "BF16 CPU64 full-K grid/address contract".into(),
            ));
        }
        let row_bytes = columns
            .checked_mul(2)
            .filter(|n| *n != 0 && *n <= source_page::PAGE_BYTES)
            .ok_or_else(|| {
                Error::Limit("BF16 prepared full-K row exceeds transport bound".into())
            })?;
        let weight_stride_bytes = row_bytes
            .checked_add(row_padding)
            .filter(|n| {
                *n <= source_page::PAGE_BYTES
                    && n.is_multiple_of(16)
                    && rows.checked_mul(*n).is_some()
            })
            .ok_or_else(|| Error::Limit("BF16 physical row pitch/extent".into()))?;
        let rows_per_launch = match storage {
            Bf16ProjectionStorage::Streamed => source_page::PAGE_BYTES / row_bytes,
            Bf16ProjectionStorage::Resident => rows,
        };
        let rows_per_launch =
            launch_row_cap.map_or(rows_per_launch, |cap| rows_per_launch.min(cap).min(rows));
        Ok(Arc::new(Self {
            source,
            matrix,
            storage,
            weight_stride_bytes,
            rows_per_launch,
            launch_row_cap,
            hoist_packed_indices,
            #[cfg(feature = "hip-source")]
            full_k,
            #[cfg(feature = "hip-source")]
            prefill_reuse_limit,
            resident: OnceLock::new(),
        }))
    }
    #[cfg(any(
        feature = "qwen-source-qualification",
        feature = "gemma-bf16-qualification"
    ))]
    pub(crate) fn source(&self) -> &VerifiedTensorSource {
        &self.source
    }
    pub(crate) fn matrix(&self) -> &VerifiedMatrix {
        &self.matrix
    }
    #[cfg(any(
        feature = "hip-source",
        feature = "qwen-source-qualification",
        feature = "gemma-bf16-qualification"
    ))]
    pub(crate) fn storage(&self) -> Bf16ProjectionStorage {
        self.storage
    }
    /// The cold catalogue and execution use the same immutable traversal.
    pub(crate) fn uses_hoisted_indices(&self) -> bool {
        self.hoist_packed_indices
    }
    pub(crate) fn launch_rows(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.matrix.rows())
            .step_by(self.rows_per_launch)
            .map(|first| self.rows_per_launch.min(self.matrix.rows() - first))
    }
    pub(crate) fn max_launch_rows(&self) -> usize {
        self.rows_per_launch.min(self.matrix.rows())
    }
    pub(crate) fn resident(&self) -> Option<&Arc<ResidentMatrix>> {
        self.resident.get()
    }
    pub(crate) fn require_capability(&self, service: &Arc<ResidentService>) -> Result<()> {
        service.ensure_usable()?;
        // Every Vulkan view starts at a row multiple of the source row extent,
        // so a non-multiple row cannot use the effective offset alignment.
        let stride = self.weight_stride_bytes as u64;
        let launch_rows = u64::try_from(self.max_launch_rows())
            .map_err(|_| Error::Limit("BF16 prepared launch-row width".into()))?;
        let launch_bytes = launch_rows
            .checked_mul(stride)
            .ok_or_else(|| Error::Limit("BF16 prepared launch-row binding extent".into()))?;
        let alignment = service.client().properties().memory.alignment;
        if self.launch_row_cap.is_some() && (alignment == 0 || !stride.is_multiple_of(alignment)) {
            return Err(Error::Unsupported(
                "BF16 selected Vulkan launch-row binding alignment".into(),
            ));
        }
        if service.source_identity() != self.source.source_identity()
            || self.max_launch_rows()
                > service.client().properties().hardware.max_cube_count.0 as usize
            || self.storage == Bf16ProjectionStorage::Resident
                && launch_bytes > service.client().properties().memory.max_page_size
        {
            return Err(Error::Unsupported(
                "BF16 prepared source/full-row grid/binding capability".into(),
            ));
        }
        Ok(())
    }
    #[cfg_attr(
        not(any(
            feature = "gemma-bf16-qualification",
            feature = "qwen-source-qualification"
        )),
        allow(dead_code)
    )]
    pub(crate) async fn upload(
        &self,
        init: &mut ResidentInitialization<'_>,
        flag: Option<&AtomicBool>,
    ) -> Result<Option<PendingResidentMatrix>> {
        self.upload_placed(init, flag, MatrixUpload::default(), None)
            .await
    }
    #[cfg(feature = "hip-source")]
    pub(crate) fn finite_upload(
        &self,
        direct: Option<cubecl::hip::HipSourcePageActor>,
        window: crate::resident_leases::resident_matrix::UploadWindow,
    ) -> MatrixUpload {
        MatrixUpload {
            finite_stride_bytes: Some(self.weight_stride_bytes),
            direct,
            window,
        }
    }
    pub(crate) async fn upload_placed(
        &self,
        init: &mut ResidentInitialization<'_>,
        flag: Option<&AtomicBool>,
        placement: MatrixUpload,
        scratch: Option<&mut UploadScratch>,
    ) -> Result<Option<PendingResidentMatrix>> {
        match self.storage {
            Bf16ProjectionStorage::Streamed => {
                if placement.finite_stride_bytes.is_some() {
                    return Err(Error::Unsupported(
                        "native GEMM requires resident finite weights".into(),
                    ));
                }
                Ok(None)
            }
            Bf16ProjectionStorage::Resident => {
                let pending = init
                    .upload_bf16_matrix_placed(
                        self.source.clone(),
                        self.matrix.clone(),
                        flag,
                        placement,
                        scratch,
                    )
                    .await?;
                let range = self.matrix.byte_range()?;
                if (self.matrix.rows() * self.matrix.columns() * 2) as u64
                    != range.end - range.start
                    || pending.lease().bytes() != self.matrix.rows() * self.weight_stride_bytes
                    || pending.lease().source_identity() != self.source.source_identity()
                {
                    return Err(Error::State(
                        "BF16 prepared upload actual source/extent".into(),
                    ));
                }
                Ok(Some(pending))
            }
        }
    }
    pub(crate) fn bind_initialized(&self, pending: Option<PendingResidentMatrix>) -> Result<()> {
        match (self.storage, pending) {
            (Bf16ProjectionStorage::Streamed, None) => Ok(()),
            (Bf16ProjectionStorage::Resident, Some(pending)) => {
                let matrix = pending.bind_initialized()?;
                matrix.require_placed_matrix(
                    &self.source,
                    matrix.lease().service(),
                    &self.matrix,
                    self.weight_stride_bytes,
                )?;
                self.resident
                    .set(matrix)
                    .map_err(|_| Error::State("BF16 prepared operand rebound".into()))
            }
            _ => Err(Error::State(
                "BF16 prepared storage/initialization differs".into(),
            )),
        }
    }
    #[cfg(any(
        feature = "qwen-source-qualification",
        feature = "gemma-bf16-qualification"
    ))]
    pub(crate) async fn enqueue(
        &self,
        flight: &mut Flight<'_>,
        page: &Arc<source_page::ResidentSourcePage>,
        b: Bf16ProjectionBindings<'_>,
        flag: Option<&AtomicBool>,
    ) -> Result<usize> {
        self.enqueue_rows(flight, page, b, 1, flag).await
    }
    /// One text invocation's token-major rows, retaining the same weight window and
    /// original flight. Projection rows do not publish independent model steps.
    pub(crate) async fn enqueue_rows(
        &self,
        flight: &mut Flight<'_>,
        page: &Arc<source_page::ResidentSourcePage>,
        b: Bf16ProjectionBindings<'_>,
        input_rows: usize,
        flag: Option<&AtomicBool>,
    ) -> Result<usize> {
        self.enqueue_rows_with_options(flight, page, b, input_rows, flag, true, false, false)
            .await
    }

    /// A full ordinary GEMM operand, with its original source pitch and flight hold.
    #[cfg(feature = "hip-source")]
    fn native_weight(
        &self,
        service: &Arc<ResidentService>,
        flight: &mut Flight<'_>,
        owners: &[&ResidentLease],
    ) -> Result<Handle> {
        let resident = self
            .resident()
            .ok_or_else(|| Error::State("native GEMM resident operand absent".into()))?;
        resident.require_placed_matrix(
            &self.source,
            service,
            &self.matrix,
            self.weight_stride_bytes,
        )?;
        resident.require_finite()?;
        flight.require_accesses([(resident.lease(), DeviceAccess::Read)])?;
        flight.retain_completion_owner(resident.clone())?;
        let handle = resident.lease().handle();
        let weights = BufferRange::new(&handle)?;
        for lease in owners {
            if resident.lease().id() == lease.id()
                || weights.overlaps(&BufferRange::new(&lease.handle())?)
            {
                return Err(Error::State("native GEMM original leases alias".into()));
            }
        }
        Ok(handle)
    }

    #[cfg(feature = "hip-source")]
    pub(crate) fn weight_pitch(&self) -> usize {
        self.weight_stride_bytes / 2
    }

    #[cfg(feature = "hip-source")]
    pub(crate) fn uses_streaming_k128(&self) -> bool {
        self.full_k == FullKProjection::StreamingK128
    }

    #[cfg(feature = "hip-source")]
    pub(crate) fn uses_streaming_cyclic_k128(&self) -> bool {
        self.full_k == FullKProjection::StreamingCyclicK128
    }

    #[cfg(feature = "hip-source")]
    pub(crate) fn uses_cached_cyclic_k128(&self) -> bool {
        self.full_k == FullKProjection::CachedCyclicK128
    }

    #[cfg(feature = "hip-source")]
    pub(crate) fn uses_streaming_k64(&self) -> bool {
        self.full_k == FullKProjection::StreamingK64
    }

    #[cfg(feature = "hip-source")]
    pub(crate) fn uses_k128_full_k(&self) -> bool {
        self.full_k == FullKProjection::VectorizedK128
    }

    #[cfg(feature = "hip-source")]
    pub(crate) fn uses_staggered_pair(&self) -> bool {
        self.full_k == FullKProjection::StaggeredPair
    }

    /// Cached activation reuse wins for short multirow wide products and
    /// the unstaggered half of the narrow K/V selection.
    #[cfg(feature = "hip-source")]
    pub(crate) fn uses_cached_prefill_k64(&self) -> bool {
        self.uses_staggered_pair()
            || (self.uses_streaming_k64()
                && (self.matrix.rows(), self.matrix.columns()) == (6144, 2048))
    }

    /// Reuse a weight fragment over two activation tiles only where the
    /// inspected stock traversal is linear. The cold owner limits the
    /// admitted rows to the original reference partition when necessary.
    #[cfg(feature = "hip-source")]
    pub(crate) fn uses_prefill_reuse(&self) -> bool {
        self.prefill_reuse_limit != 0
            && matches!(
                (
                    self.matrix.rows(),
                    self.matrix.columns(),
                    self.weight_pitch()
                ),
                (2048, 1024, 1088)
                    | (2048 | 4096 | 6144 | 1024, 2048, 2112)
                    | (2048, 6144, 6208)
                    | (1024, 3584, 3584)
            )
    }
    #[cfg(feature = "hip-source")]
    fn reuses_prefill(&self, rows: usize) -> bool {
        self.uses_prefill_reuse()
            && rows <= self.prefill_reuse_limit
            && match (self.matrix.rows(), self.matrix.columns()) {
                (4096, 2048) => (33..=96).contains(&rows),
                (6144, 2048) => (65..=128).contains(&rows),
                _ => (33..=128).contains(&rows),
            }
    }

    #[cfg(feature = "hip-source")]
    fn full_k_geometry(
        &self,
        input_rows: usize,
        decode: bool,
        order: crate::hip::dense::ProjectionOrder,
    ) -> Option<crate::hip::wmma::PackedGeometry> {
        let small_decode = decode && (1..=8).contains(&input_rows);
        let selected = match self.full_k {
            FullKProjection::Disabled => false,
            FullKProjection::StreamingK128
            | FullKProjection::StreamingCyclicK128
            | FullKProjection::CachedCyclicK128 => small_decode,
            FullKProjection::VectorizedK128 => {
                small_decode
                    || match (self.matrix.rows(), self.matrix.columns()) {
                        (16, 1024 | 2048) => (1..=512).contains(&input_rows),
                        (512, 1024) => {
                            (1..=384).contains(&input_rows)
                                || (matches!(
                                    order,
                                    crate::hip::dense::ProjectionOrder::Reference64
                                ) && (385..=512).contains(&input_rows))
                        }
                        // Same original pitched stock64 K16 order on gfx1151.
                        // Keep wider/reference-partitioned products on the
                        // existing provider until independently qualified.
                        (48 | 1024, 5120) => (1..=64).contains(&input_rows),
                        _ => false,
                    }
            }
            FullKProjection::StreamingK64 => {
                small_decode || (self.uses_cached_prefill_k64() && (1..=64).contains(&input_rows))
            }
            // Original stock Euclidean selection switches to SU0 at 192.
            // The cyclic range is handled only by the original sibling pair.
            FullKProjection::StaggeredPair => {
                !matches!(order, crate::hip::dense::ProjectionOrder::Reference64)
                    && (192..=384).contains(&input_rows)
            }
        };
        (selected || (!decode && self.reuses_prefill(input_rows))).then(|| {
            crate::hip::wmma::PackedGeometry {
                requests: input_rows,
                rows: self.matrix.rows(),
                columns: self.matrix.columns(),
                weight_pitch: self.weight_stride_bytes / 2,
            }
        })
    }

    /// Both matrices retain their own original pitch and full-K contract.
    #[cfg(feature = "hip-source")]
    fn vector_pair_geometry(
        &self,
        peer: &Self,
        rows: usize,
        decode: bool,
        order: crate::hip::dense::ProjectionOrder,
    ) -> Option<[crate::hip::wmma::PackedGeometry; 2]> {
        if self.full_k != peer.full_k
            || self.matrix.columns() != peer.matrix.columns()
            || self.reuses_prefill(rows) != peer.reuses_prefill(rows)
        {
            return None;
        }
        Some([
            self.full_k_geometry(rows, decode, order)?,
            peer.full_k_geometry(rows, decode, order)?,
        ])
    }
    #[cfg(feature = "hip-source")]
    unsafe fn enqueue_vector_pair(
        &self,
        client: &cubecl::client::Client,
        geometry: [crate::hip::wmma::PackedGeometry; 2],
        handles: [&Handle; 4],
        output: crate::hip::wmma::PairOutput<'_>,
    ) -> Result<()> {
        if self.reuses_prefill(geometry[0].requests) {
            unsafe {
                crate::hip::wmma::enqueue_vector_pair::<
                    128,
                    4,
                    1,
                    { crate::hip::wmma::REUSE_WEIGHTS },
                >(client, geometry, handles, output)
            }
        } else if self.uses_cached_cyclic_k128() {
            unsafe {
                crate::hip::wmma::enqueue_vector_pair::<128, 4, 1, { crate::hip::wmma::CYCLIC_K }>(
                    client, geometry, handles, output,
                )
            }
        } else if self.uses_streaming_cyclic_k128() {
            unsafe {
                crate::hip::wmma::enqueue_vector_pair::<
                    128,
                    4,
                    1,
                    { crate::hip::wmma::STREAM_CYCLIC },
                >(client, geometry, handles, output)
            }
        } else if self.uses_streaming_k128() {
            unsafe {
                crate::hip::wmma::enqueue_vector_pair::<
                    128,
                    4,
                    1,
                    { crate::hip::wmma::STREAM_WEIGHTS },
                >(client, geometry, handles, output)
            }
        } else if self.uses_k128_full_k() {
            unsafe {
                crate::hip::wmma::enqueue_vector_pair::<128, 4, 1, 0>(
                    client, geometry, handles, output,
                )
            }
        } else if geometry[0].requests > 8 {
            unsafe {
                crate::hip::wmma::enqueue_vector_pair::<64, 2, 1, 0>(
                    client, geometry, handles, output,
                )
            }
        } else {
            unsafe {
                crate::hip::wmma::enqueue_vector_pair::<
                    64,
                    2,
                    1,
                    { crate::hip::wmma::STREAM_WEIGHTS },
                >(client, geometry, handles, output)
            }
        }
    }

    #[cfg(feature = "hip-source")]
    unsafe fn native_widened(
        &self,
        client: &cubecl::client::Client,
        geometry: crate::hip::wmma::PackedGeometry,
        handles: [&Handle; 4],
        stride: usize,
        offset: usize,
    ) -> Result<()> {
        unsafe {
            if self.reuses_prefill(geometry.requests) {
                geometry.enqueue_widened::<true, 128, 4, 1, { crate::hip::wmma::REUSE_WEIGHTS }>(
                    client, handles, stride, offset,
                )
            } else if self.uses_cached_cyclic_k128() {
                geometry.enqueue_widened::<true, 128, 4, 1, { crate::hip::wmma::CYCLIC_K }>(
                    client, handles, stride, offset,
                )
            } else if self.uses_streaming_cyclic_k128() {
                geometry.enqueue_widened::<true, 128, 4, 1, { crate::hip::wmma::STREAM_CYCLIC }>(
                    client, handles, stride, offset,
                )
            } else if self.uses_streaming_k128() {
                geometry.enqueue_widened::<true, 128, 4, 1, { crate::hip::wmma::STREAM_WEIGHTS }>(
                    client, handles, stride, offset,
                )
            } else if self.uses_k128_full_k() {
                geometry.enqueue_widened::<true, 128, 4, 1, 0>(client, handles, stride, offset)
            } else if geometry.requests > 8 {
                geometry.enqueue_widened::<true, 64, 2, 1, 0>(client, handles, stride, offset)
            } else {
                geometry.enqueue_widened::<true, 64, 2, 1, { crate::hip::wmma::STREAM_WEIGHTS }>(
                    client, handles, stride, offset,
                )
            }
        }
    }

    /// Independently rounded compact output on the original flight.
    #[cfg(feature = "hip-source")]
    unsafe fn native_compact(
        &self,
        dense: &crate::hip::dense::Dense<'_>,
        client: &cubecl::client::Client,
        rows: usize,
        [input, weights, output, status]: [&Handle; 4],
        decode: bool,
    ) -> Result<usize> {
        if let Some(geometry) = self.full_k_geometry(rows, decode, dense.projection_order()) {
            unsafe {
                if self.reuses_prefill(geometry.requests) {
                    geometry.enqueue::<true, 128, 4, 1, { crate::hip::wmma::REUSE_WEIGHTS }>(
                        client, weights, input, output, status,
                    )
                } else if self.uses_cached_cyclic_k128() {
                    geometry.enqueue::<true, 128, 4, 1, { crate::hip::wmma::CYCLIC_K }>(
                        client, weights, input, output, status,
                    )
                } else if self.uses_streaming_cyclic_k128() {
                    geometry.enqueue::<true, 128, 4, 1, { crate::hip::wmma::STREAM_CYCLIC }>(
                        client, weights, input, output, status,
                    )
                } else if self.uses_streaming_k128() {
                    geometry.enqueue::<true, 128, 4, 1, { crate::hip::wmma::STREAM_WEIGHTS }>(
                        client, weights, input, output, status,
                    )
                } else if self.uses_k128_full_k() {
                    geometry.enqueue::<true, 128, 4, 1, 0>(client, weights, input, output, status)
                } else if geometry.requests > 8 {
                    geometry.enqueue::<true, 64, 2, 1, 0>(client, weights, input, output, status)
                } else {
                    geometry.enqueue::<true, 64, 2, 1, { crate::hip::wmma::STREAM_WEIGHTS }>(
                        client, weights, input, output, status,
                    )
                }?;
            }
            Ok(1)
        } else {
            unsafe {
                dense.projection(
                    crate::dense::Gemm::bf16_projection(
                        rows,
                        self.matrix.rows(),
                        self.matrix.columns(),
                    ),
                    self.weight_stride_bytes / 2,
                    [input, weights, output],
                )
            }
        }
    }

    /// Gather a bounded set of resolved tokens from the exact original
    /// resident embedding. The caller retains the output and scratch.
    #[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gather_rows(
        &self,
        flight: &mut Flight<'_>,
        ids: &[u32],
        device_tokens: Option<&[Handle]>,
        output: &Handle,
        output_lease: &ResidentLease,
        scratch: &ResidentLease,
        status: &ResidentLease,
    ) -> Result<usize> {
        let width = self.matrix.columns();
        let pitch = self.weight_pitch();
        let rows = self.matrix.rows();
        let (words, _) = row_extents(ids.len(), width, width)?;
        if ids.iter().any(|&id| id as usize >= rows)
            || device_tokens
                .is_some_and(|tokens| !zerogravity_core::provider::is_cohort_width(tokens.len()))
            || device_tokens.is_some_and(|tokens| tokens.len() != ids.len())
            || scratch.role() != BufferRole::Scratch
            || status.role() != BufferRole::Scratch
            || output_lease.role() != BufferRole::Activation
        {
            return Err(Error::State("resident embedding row bindings".into()));
        }
        let service = output_lease.service();
        let client = service.client();
        flight.require_accesses([
            (output_lease, DeviceAccess::Write),
            (scratch, DeviceAccess::Write),
            (status, DeviceAccess::Write),
        ])?;
        require_view(output_lease, output, words * 4)?;
        let tokens = view(scratch, 0, ids.len() * 4)?;
        let status_view = view(status, 0, 4)?;
        let resident = self
            .resident()
            .ok_or_else(|| Error::State("embedding not resident".into()))?;
        resident.with_placed_rows(
            flight,
            &self.source,
            &self.matrix,
            self.weight_stride_bytes,
            0..rows,
            &mut |actual| {
                let matrix = actual.handle();
                let mut ranges = Vec::with_capacity(4);
                for handle in [matrix, output, &tokens, &status_view] {
                    let range = BufferRange::new(handle)?;
                    if handle.service != client.service_id()
                        || ranges.iter().any(|r: &BufferRange| r.overlaps(&range))
                    {
                        return Err(Error::State("embedding distinct original views".into()));
                    }
                    ranges.push(range);
                }
                let grid = CubeCount::Static(width.div_ceil(32) as u32, ids.len() as u32, 1);
                let max_grid = client.properties().hardware.max_cube_count;
                if width.div_ceil(32) > max_grid.0 as usize || ids.len() > max_grid.1 as usize {
                    return Err(Error::Limit("embedding gather grid".into()));
                }
                if let Some(committed) = device_tokens {
                    for h in committed {
                        let r = BufferRange::new(h)?;
                        if h.service != client.service_id()
                            || h.size_in_used() != 4
                            || ranges.iter().any(|other| other.overlaps(&r))
                        {
                            return Err(Error::State("embedding committed token view".into()));
                        }
                    }
                }
                // IDs are small runtime data, not a new persistent buffer. The
                // existing scratch is overwritten only after this ordered gather.
                client.write(
                    &tokens,
                    cubecl::bytes::Bytes::from_bytes_vec(u32::as_bytes(ids).to_vec()),
                );
                unsafe {
                    if let Some(committed) = device_tokens {
                        gather_committed_rows::launch_unchecked(
                            client,
                            grid,
                            threads(),
                            arg(matrix, rows * pitch / 2),
                            arg(&tokens, ids.len()),
                            committed.iter().map(|h| arg(h, 1)).collect(),
                            arg(output, words),
                            arg(&status_view, 1),
                            rows,
                            width,
                            pitch,
                        );
                    } else {
                        gather_prompt_rows::launch_unchecked(
                            client,
                            grid,
                            threads(),
                            arg(matrix, rows * pitch / 2),
                            arg(&tokens, ids.len()),
                            arg(output, words),
                            arg(&status_view, 1),
                            rows,
                            width,
                            pitch,
                        );
                    }
                }
                Ok(1)
            },
        )
    }

    /// Share input packing and place each result directly into its output columns.
    /// Keep each member's logical M and K; only its authenticated weight pitch can differ.
    #[cfg(feature = "hip-source")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_native_rows<'a>(
        members: impl Iterator<Item = &'a Self>,
        flight: &mut Flight<'_>,
        b: Bf16ProjectionBindings<'_>,
        input_rows: usize,
        stride: usize,
        native: &crate::hip::native::PreparedSourceNative,
        workspace: &ResidentLease,
        projection_order: crate::hip::dense::ProjectionOrder,
        decode: bool,
        pack_input: bool,
    ) -> Result<usize> {
        let mut members = members.peekable();
        let columns = members
            .peek()
            .ok_or_else(|| Error::State("native projection without weights".into()))?
            .matrix
            .columns();
        let (inputs, outputs) = row_extents(input_rows, columns, stride)?;
        let service = b.output_lease.service();
        flight.require_accesses([
            (b.input_lease, DeviceAccess::Read),
            (b.output_lease, DeviceAccess::Write),
            (b.packed, DeviceAccess::Write),
            (b.accumulation, DeviceAccess::Write),
            (b.status, DeviceAccess::Write),
            (workspace, DeviceAccess::Write),
        ])?;
        require_view(b.input_lease, b.input, inputs * 4)?;
        require_view(b.output_lease, b.output, outputs * 4)?;
        if b.input_lease.role() != BufferRole::Activation
            || b.output_lease.role() != BufferRole::Activation
            || b.packed.role() != BufferRole::Scratch
            || b.accumulation.role() != BufferRole::Scratch
            || b.status.role() != BufferRole::Scratch
            || workspace.role() != BufferRole::Scratch
        {
            return Err(Error::State("native GEMM original lease roles".into()));
        }
        let owners = [
            b.input_lease,
            b.output_lease,
            b.packed,
            b.accumulation,
            b.status,
            workspace,
        ];
        for (i, lease) in owners.iter().enumerate() {
            let range = BufferRange::new(&lease.handle())?;
            for peer in &owners[..i] {
                if lease.id() == peer.id() || range.overlaps(&BufferRange::new(&peer.handle())?) {
                    return Err(Error::State("native GEMM original leases alias".into()));
                }
            }
        }
        let packed = view(b.packed, 0, inputs * 2)?;
        let status = view(b.status, 0, 4)?;
        let dense = crate::hip::dense::Dense::new(native, service, workspace, flight)?
            .with_projection_order(projection_order);
        let mut offset = 0;
        let mut dispatches = 0;
        while let Some(member) = members.next() {
            let rows = member.matrix.rows();
            if !columns.is_multiple_of(2) || !rows.is_multiple_of(2) {
                return Err(Error::Unsupported(
                    "packed BF16 native GEMM geometry".into(),
                ));
            }
            if member.matrix.columns() != columns || rows > stride - offset {
                return Err(Error::State("native GEMM packed member extent".into()));
            }
            let elements = input_rows * rows;
            let weight_handle = member.native_weight(service, flight, &owners)?;
            // Reuse the same compact C=D scratch prefix, even for later siblings.
            let rounded = view(b.accumulation, 0, elements * 2)?;
            // SAFETY: original flight retains this finite, full-pitch weight lease and disjoint IO.
            unsafe {
                if offset == 0 && pack_input {
                    pack::launch_unchecked(
                        service.client(),
                        grid(inputs / 2),
                        threads(),
                        arg(b.input, inputs),
                        arg(&packed, inputs / 2),
                        arg(&status, 1),
                    );
                }
                // Same logical M/K and pitch; group only adjacent independent
                // projections whose stock traversal was qualified at cold load.
                if ((1..=191).contains(&input_rows)
                    || matches!(
                        projection_order,
                        crate::hip::dense::ProjectionOrder::Reference64
                    ))
                    && member.uses_staggered_pair()
                    && rows <= (stride - offset) / 2
                    && members.peek().is_some_and(|peer| {
                        peer.uses_staggered_pair()
                            && peer.matrix.rows() == rows
                            && peer.matrix.columns() == columns
                            && peer.weight_stride_bytes == member.weight_stride_bytes
                    })
                {
                    let peer = members.next().expect("checked adjacent projection");
                    let second = peer.native_weight(service, flight, &owners)?;
                    crate::hip::wmma::PackedGeometry {
                        requests: input_rows,
                        rows,
                        columns,
                        weight_pitch: member.weight_stride_bytes / 2,
                    }
                    .enqueue_staggered_pair(
                        service.client(),
                        [&weight_handle, &second, &packed, b.output, &status],
                        stride,
                        offset,
                    )?;
                    dispatches += usize::from(offset == 0 && pack_input) + 1;
                    offset += rows * 2;
                    continue;
                }
                if let Some(pair) = members.peek().and_then(|peer| {
                    member.vector_pair_geometry(peer, input_rows, decode, projection_order)
                }) && pair[1].rows <= stride - offset - rows
                {
                    let peer = members.next().expect("checked vector pair");
                    let second = peer.native_weight(service, flight, &owners)?;
                    member.enqueue_vector_pair(
                        service.client(),
                        pair,
                        [&weight_handle, &second, &packed, &status],
                        crate::hip::wmma::PairOutput::Widened {
                            output: b.output,
                            stride,
                            offset,
                        },
                    )?;
                    dispatches += usize::from(offset == 0 && pack_input) + 1;
                    offset += rows + pair[1].rows;
                    continue;
                }
                if let Some(geometry) = member.full_k_geometry(input_rows, decode, projection_order)
                {
                    let handles = [&weight_handle, &packed, b.output, &status];
                    member.native_widened(service.client(), geometry, handles, stride, offset)?;
                    dispatches += usize::from(offset == 0 && pack_input) + 1;
                    offset += rows;
                    continue;
                }
                // Both compact outputs fit the already-admitted arena.
                // Do not consume a sibling that has a native pair/direct route.
                let peer_rows = members.peek().and_then(|peer| {
                    let n = peer.matrix.rows();
                    let bytes = input_rows * n * 2;
                    (peer.matrix.columns() == columns
                        && n.is_multiple_of(2)
                        && n <= stride - offset - rows
                        && !peer.uses_staggered_pair()
                        && peer
                            .full_k_geometry(input_rows, decode, projection_order)
                            .is_none()
                        && (elements * 2).is_multiple_of(
                            service.client().properties().memory.alignment as usize,
                        )
                        && bytes <= b.accumulation.bytes().saturating_sub(elements * 2))
                    .then_some(n)
                });
                if let Some(peer_rows) = peer_rows {
                    let peer = members.next().expect("checked compact sibling");
                    let second = peer.native_weight(service, flight, &owners)?;
                    let next_elements = input_rows * peer_rows;
                    let next = view(b.accumulation, elements * 2, next_elements * 2)?;
                    dispatches += member.native_compact(
                        &dense,
                        service.client(),
                        input_rows,
                        [&packed, &weight_handle, &rounded, &status],
                        false,
                    )? + peer.native_compact(
                        &dense,
                        service.client(),
                        input_rows,
                        [&packed, &second, &next, &status],
                        false,
                    )?;
                    widen_columns_pair::launch_unchecked(
                        service.client(),
                        CubeCount::Static(
                            ((rows + peer_rows) as u32).div_ceil(32),
                            input_rows as u32,
                            1,
                        ),
                        threads(),
                        arg(&rounded, elements / 2),
                        arg(&next, next_elements / 2),
                        arg(b.output, outputs),
                        arg(&status, 1),
                        rows as u32,
                        peer_rows as u32,
                        stride as u32,
                        offset as u32,
                    );
                    dispatches += usize::from(offset == 0 && pack_input) + 1;
                    offset += rows + peer_rows;
                    continue;
                }
                dispatches += member.native_compact(
                    &dense,
                    service.client(),
                    input_rows,
                    [&packed, &weight_handle, &rounded, &status],
                    false,
                )?;
                if rows == stride {
                    widen::launch_unchecked(
                        service.client(),
                        grid(elements),
                        threads(),
                        arg(&rounded, elements / 2),
                        arg(b.output, elements),
                        arg(&status, 1),
                        crate::program_kernels::NONFINITE_VALUE,
                    );
                } else {
                    widen_columns::launch_unchecked(
                        service.client(),
                        CubeCount::Static((rows as u32).div_ceil(32), input_rows as u32, 1),
                        threads(),
                        arg(&rounded, elements / 2),
                        arg(b.output, outputs),
                        arg(&status, 1),
                        rows as u32,
                        stride as u32,
                        offset as u32,
                    );
                }
            }
            dispatches += usize::from(offset == 0 && pack_input) + 1;
            offset += rows;
        }
        if offset != stride {
            return Err(Error::State("incomplete native projection row".into()));
        }
        Ok(dispatches)
    }

    /// Retained alternate: reuse the exact packed input produced by an earlier
    /// projection on this same ordered flight. CPU64 keeps per-matrix packing:
    /// streamed weights overlap pack with source transport, while the resident
    /// singleton A/B still loses wall time despite fewer launches.
    #[allow(dead_code)]
    pub(crate) async fn enqueue_rows_prepacked(
        &self,
        flight: &mut Flight<'_>,
        page: &Arc<source_page::ResidentSourcePage>,
        b: Bf16ProjectionBindings<'_>,
        input_rows: usize,
        flag: Option<&AtomicBool>,
    ) -> Result<usize> {
        self.enqueue_rows_with_options(flight, page, b, input_rows, flag, false, false, false)
            .await
    }

    /// Retained alternate for devices/models where one status reduction after all
    /// singleton weight tiles wins. Current Qwen HIP keeps the per-tile contract.
    #[allow(dead_code)]
    pub(crate) async fn enqueue_rows_coalesced_status(
        &self,
        flight: &mut Flight<'_>,
        page: &Arc<source_page::ResidentSourcePage>,
        b: Bf16ProjectionBindings<'_>,
        flag: Option<&AtomicBool>,
    ) -> Result<usize> {
        self.enqueue_rows_with_options(flight, page, b, 1, flag, true, true, false)
            .await
    }

    /// Retained alternate: keep exact projection arithmetic while certifying
    /// validity directly into the shared flight status. Current Qwen HIP does
    /// not select it because the lower launch count loses the decode-heavy A/B.
    #[allow(dead_code)]
    pub(crate) async fn enqueue_rows_certified(
        &self,
        flight: &mut Flight<'_>,
        page: &Arc<source_page::ResidentSourcePage>,
        b: Bf16ProjectionBindings<'_>,
        input_rows: usize,
        flag: Option<&AtomicBool>,
    ) -> Result<usize> {
        self.enqueue_rows_with_options(flight, page, b, input_rows, flag, true, false, true)
            .await
    }

    #[allow(clippy::too_many_arguments)] // Explicit flight, bindings and retained projection modes.
    async fn enqueue_rows_with_options(
        &self,
        flight: &mut Flight<'_>,
        page: &Arc<source_page::ResidentSourcePage>,
        b: Bf16ProjectionBindings<'_>,
        input_rows: usize,
        flag: Option<&AtomicBool>,
        pack_input: bool,
        coalesce_singleton_status: bool,
        certified_status: bool,
    ) -> Result<usize> {
        if coalesce_singleton_status && certified_status {
            return Err(Error::State(
                "BF16 projection status modes are mutually exclusive".into(),
            ));
        }
        let (input_elements, output_elements) =
            row_extents(input_rows, self.matrix.columns(), self.matrix.rows())?;
        cancelled(flag)?;
        let service = b.output_lease.service();
        self.require_capability(service)?;
        flight.require_accesses([
            (b.input_lease, DeviceAccess::Read),
            (b.output_lease, DeviceAccess::Write),
            (b.packed, DeviceAccess::Write),
            (b.accumulation, DeviceAccess::Write),
            (b.flags, DeviceAccess::Write),
            (b.status, DeviceAccess::Write),
            (b.zero, DeviceAccess::Read),
        ])?;
        let columns = self.matrix.columns();
        let total_rows = self.matrix.rows();
        require_view(b.input_lease, b.input, input_elements * 4)?;
        require_view(b.output_lease, b.output, output_elements * 4)?;
        if b.output_lease.role() != BufferRole::Activation
            || b.input_lease.id() == b.output_lease.id()
            || b.zero.role() != BufferRole::ImmutableWeights
            || b.status.bytes() < 4
        {
            return Err(Error::State(
                "BF16 original projection logical roles/alias".into(),
            ));
        }
        if b.input_lease.role() != BufferRole::Activation
            || b.packed.role() != BufferRole::Scratch
            || b.accumulation.role() != BufferRole::Scratch
            || b.flags.role() != BufferRole::Scratch
            || b.status.role() != BufferRole::Scratch
            || !b.zero.is_initialized()
        {
            return Err(Error::State(
                "BF16 prepared original scratch/input/status/zero roles".into(),
            ));
        }
        let (batch, scratch_words) = row_tile(input_rows, total_rows, self.max_launch_rows())?;
        if scratch_words > service.client().properties().hardware.max_cube_count.0 as usize {
            return Err(Error::Unsupported(
                "BF16 projection token/weight row grid".into(),
            ));
        }
        view(b.accumulation, 0, scratch_words * 4)?;
        view(b.flags, 0, scratch_words * 4)?;
        if self.storage == Bf16ProjectionStorage::Resident {
            let resident = self
                .resident
                .get()
                .ok_or_else(|| Error::State("BF16 resident operand not initialized".into()))?;
            resident.require_matrix(&self.source, service, &self.matrix)?;
            flight.require_accesses([(resident.lease(), DeviceAccess::Read)])?;
        }
        if self.storage == Bf16ProjectionStorage::Streamed {
            page.require_operand(&self.source, service, &self.matrix)?;
            flight.require_accesses([(page.lease(), DeviceAccess::Write)])?;
        }
        let storage_lease = match self.storage {
            Bf16ProjectionStorage::Resident => self
                .resident
                .get()
                .ok_or_else(|| Error::State("BF16 resident operand not initialized".into()))?
                .lease(),
            Bf16ProjectionStorage::Streamed => page.lease(),
        };
        let all = [
            storage_lease,
            b.input_lease,
            b.output_lease,
            b.packed,
            b.accumulation,
            b.flags,
            b.status,
            b.zero,
        ];
        for (i, lease) in all.iter().enumerate() {
            let range = BufferRange::new(&lease.handle())?;
            for peer in &all[..i] {
                if lease.id() == peer.id() || range.overlaps(&BufferRange::new(&peer.handle())?) {
                    return Err(Error::State(
                        "BF16 original projection buffers alias".into(),
                    ));
                }
            }
        }
        let packed = view(b.packed, 0, input_elements * 2)?;
        if pack_input {
            unsafe {
                pack::launch_unchecked(
                    service.client(),
                    grid(input_elements / 2),
                    threads(),
                    arg(b.input, input_elements),
                    arg(&packed, input_elements / 2),
                    arg(&b.status.handle(), 1),
                );
            }
        }
        let hoisted = self.uses_hoisted_indices();
        let singleton = coalesce_singleton_status;
        if singleton {
            view(b.flags, 0, output_elements * 4)?;
        }
        let mut commands = usize::from(pack_input);
        for first in (0..total_rows).step_by(self.rows_per_launch) {
            cancelled(flag)?;
            let rows = self.rows_per_launch.min(total_rows - first);
            let range = first..first + rows;
            let elements = rows * batch;
            let launches = if singleton || certified_status { 1 } else { 2 };
            let accumulation = view(b.accumulation, 0, elements * 4)?;
            let flags = if singleton {
                view(b.flags, first * 4, elements * 4)?
            } else {
                view(b.flags, 0, elements * 4)?
            };
            let destination_rows = row_destination(batch, total_rows, first, rows)?;
            let destination = b
                .output
                .clone()
                .offset_start((destination_rows.start * 4) as u64)
                .offset_end(((output_elements - destination_rows.end) * 4) as u64);
            let launch = |weights: &Handle| unsafe {
                if certified_status {
                    crate::bf16_projection_kernel::project_cpu_bf16_certified::launch_unchecked(
                        service.client(),
                        CubeCount::Static(elements as u32, 1, 1),
                        CubeDim::new_1d(64),
                        arg(weights, rows * columns / 2),
                        arg(&packed, batch * columns / 2),
                        arg(&b.zero.handle(), 1),
                        arg(&accumulation, elements),
                        arg(&destination, destination_rows.len()),
                        arg(&b.status.handle(), 1),
                        rows,
                        columns,
                        total_rows,
                    );
                } else {
                    // Compact accumulation. Singleton flags keep their final row
                    // positions so one status reduction can follow all weight tiles.
                    let project = if hoisted {
                        crate::bf16_projection_kernel::project_cpu_bf16_hoisted::launch_unchecked
                    } else {
                        crate::bf16_projection_kernel::project_cpu_bf16::launch_unchecked
                    };
                    project(
                        service.client(),
                        CubeCount::Static(elements as u32, 1, 1),
                        CubeDim::new_1d(64),
                        arg(weights, rows * columns / 2),
                        arg(&packed, batch * columns / 2),
                        arg(&b.zero.handle(), 1),
                        arg(&accumulation, elements),
                        arg(&destination, destination_rows.len()),
                        arg(&flags, elements),
                        rows,
                        columns,
                        total_rows,
                    );
                    if !singleton {
                        projection_status::launch_unchecked(
                            service.client(),
                            grid(elements),
                            threads(),
                            arg(&flags, elements),
                            arg(&b.status.handle(), 1),
                        );
                    }
                }
            };
            match self.storage {
                Bf16ProjectionStorage::Resident => {
                    let resident = self.resident.get().ok_or_else(|| {
                        Error::State("BF16 resident operand not initialized".into())
                    })?;
                    resident.with_rows(
                        flight,
                        &self.source,
                        &self.matrix,
                        range.clone(),
                        &mut |actual| {
                            if !actual.matrix().same_binding(&self.matrix)
                                || actual.rows() != range
                                || actual.bytes() != rows * columns * 2
                            {
                                return Err(Error::State("BF16 resident exact full-K view".into()));
                            }
                            launch(actual.handle());
                            Ok(launches)
                        },
                    )?;
                }
                Bf16ProjectionStorage::Streamed => {
                    page.with_rows(flight, &self.matrix, range.clone(), flag, |actual| {
                        if !actual.matrix().same_binding(&self.matrix)
                            || actual.rows() != range
                            || actual.bytes() != rows * columns * 2
                        {
                            return Err(Error::State("BF16 streamed exact full-K view".into()));
                        }
                        launch(actual.handle());
                        let mut outputs = vec![b.output_lease.clone(), b.accumulation.clone()];
                        if certified_status {
                            outputs.push(b.status.clone());
                        } else {
                            outputs.push(b.flags.clone());
                            if !singleton {
                                outputs.push(b.status.clone());
                            }
                        }
                        Ok(outputs)
                    })
                    .await?;
                }
            }
            commands += launches;
        }
        if singleton {
            let flags = view(b.flags, 0, output_elements * 4)?;
            unsafe {
                projection_status::launch_unchecked(
                    service.client(),
                    grid(output_elements),
                    threads(),
                    arg(&flags, output_elements),
                    arg(&b.status.handle(), 1),
                );
            }
            commands += 1;
        }
        Ok(commands)
    }
}
fn row_tile(input_rows: usize, outputs: usize, tile_rows: usize) -> Result<(usize, usize)> {
    row_extents(input_rows, 1, outputs)?;
    if tile_rows == 0 || tile_rows > outputs {
        return Err(Error::Limit("BF16 projection weight row tile".into()));
    }
    Ok((input_rows, input_rows * tile_rows))
}
fn row_destination(
    input_rows: usize,
    outputs: usize,
    first: usize,
    tile_rows: usize,
) -> Result<std::ops::Range<usize>> {
    let (_, complete) = row_extents(input_rows, 1, outputs)?;
    let last = first
        .checked_add(tile_rows)
        .filter(|last| tile_rows != 0 && *last <= outputs)
        .ok_or_else(|| Error::Limit("BF16 projection output row window".into()))?;
    let end = (input_rows - 1)
        .checked_mul(outputs)
        .and_then(|base| base.checked_add(last))
        .filter(|end| *end <= complete)
        .ok_or_else(|| Error::Limit("BF16 projection strided output extent".into()))?;
    Ok(first..end)
}
// One bounded cohort can flatten independent 64-row invocations.
// The weight tile, arithmetic tree and exact output view are unchanged.
pub(crate) const MAX_PROJECTION_INPUT_ROWS: usize =
    zerogravity_core::provider::MAX_COHORT_MEMBERS * 64;
fn row_extents(input_rows: usize, columns: usize, outputs: usize) -> Result<(usize, usize)> {
    if !(1..=MAX_PROJECTION_INPUT_ROWS).contains(&input_rows) || columns == 0 || outputs == 0 {
        return Err(Error::Limit("BF16 projection source row geometry".into()));
    }
    let elements = |width: usize| {
        input_rows
            .checked_mul(width)
            .filter(|n| *n <= u32::MAX as usize && n.checked_mul(4).is_some())
            .ok_or_else(|| Error::Limit("BF16 projection row extent overflow".into()))
    };
    Ok((elements(columns)?, elements(outputs)?))
}
fn cancelled(flag: Option<&AtomicBool>) -> Result<()> {
    if flag.is_some_and(|f| f.load(Ordering::Acquire)) {
        return Err(Error::State("BF16 prepared projection cancelled".into()));
    }
    Ok(())
}
fn require_view(lease: &ResidentLease, handle: &Handle, bytes: usize) -> Result<()> {
    if !bytes.is_multiple_of(4) || bytes == 0 {
        return Err(Error::State("BF16 widened F32 view extent".into()));
    }
    let layout = zerogravity_core::placement::PreparedTensorLayout::dense(4, 4, bytes / 4)?;
    BufferRange::new(&lease.handle())?.require_view(&BufferRange::new(handle)?, layout)
}
fn view(lease: &ResidentLease, offset: usize, bytes: usize) -> Result<Handle> {
    lease.view(offset, bytes)
}
fn arg(handle: &Handle, count: usize) -> BufferArg {
    unsafe { BufferArg::from_raw_parts(handle.clone(), count) }
}
fn grid(n: usize) -> CubeCount {
    CubeCount::Static((n as u32).div_ceil(32), 1, 1)
}
fn threads() -> CubeDim {
    CubeDim::new_1d(32)
}

// Bit packing and terminal arithmetic flags are shared by every CPU64 consumer.
#[cube(launch_unchecked)]
pub(crate) fn pack(input: &[f32], output: &mut [u32], status: &[Atomic<u32>]) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        output[i] = pack_word(input[2usize * i], input[2usize * i + 1usize], status);
    }
}
#[cube]
fn pack_word(low: f32, high: f32, status: &[Atomic<u32>]) -> u32 {
    let a = u32::reinterpret(low);
    let b = u32::reinterpret(high);
    if (a & 0xffffu32) != 0u32
        || (b & 0xffffu32) != 0u32
        || (a & 0x7f800000u32) == 0x7f800000u32
        || (b & 0x7f800000u32) == 0x7f800000u32
    {
        status[0].fetch_or(1u32);
    }
    (a >> 16u32) | (b & 0xffff0000u32)
}
/// Projection-specific pack sibling. It preserves the canonical packed bytes,
/// but publishes the input-nonfinite bit here as well as the source-invalid bit.
/// Composed with `project_cpu_bf16_input_certified`, the final shared status is
/// identical to `pack` + canonical projection while the GEMM avoids rechecking
/// the same packed activation once per output row. Retained dormant because the
/// current gfx1150 consumer does not win direct projection device time.
#[allow(dead_code)]
#[cube(launch_unchecked)]
pub(crate) fn pack_projection_input(input: &[f32], output: &mut [u32], status: &[Atomic<u32>]) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        let a = u32::reinterpret(input[2usize * i]);
        let b = u32::reinterpret(input[2usize * i + 1usize]);
        let non_bf16 = (a & 0xffffu32) != 0u32 || (b & 0xffffu32) != 0u32;
        let nonfinite =
            (a & 0x7f800000u32) == 0x7f800000u32 || (b & 0x7f800000u32) == 0x7f800000u32;
        let mut flags = 0u32;
        if non_bf16 || nonfinite {
            flags |= 1u32;
        }
        if nonfinite {
            flags |= 2u32;
        }
        if flags != 0u32 {
            status[0].fetch_or(flags);
        }
        output[i] = (a >> 16u32) | (b & 0xffff0000u32);
    }
}

#[cube(launch_unchecked)]
pub(crate) fn projection_status(input: &[u32], status: &[Atomic<u32>]) {
    let i = ABSOLUTE_POS;
    if i < input.len() && input[i] != 0u32 {
        status[0].fetch_or(input[i]);
    }
}

#[cube(launch_unchecked)]
pub(crate) fn widen(
    input: &[u32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] nonfinite_mask: u32,
) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        output[i] = widen_at(input, i, status, nonfinite_mask);
    }
}

#[cube]
fn widen_at(
    input: &[u32],
    i: usize,
    status: &[Atomic<u32>],
    #[comptime] nonfinite_mask: u32,
) -> f32 {
    widen_word(input[i / 2usize], i, status, nonfinite_mask)
}

#[cube]
fn widen_word(word: u32, column: usize, status: &[Atomic<u32>], #[comptime] mask: u32) -> f32 {
    let bits = ((word >> (u32::cast_from(column % 2usize) * 16u32)) & 0xffffu32) << 16u32;
    if (bits & 0x7f800000u32) == 0x7f800000u32 {
        status[0].fetch_or(mask);
    }
    f32::reinterpret(bits)
}

/// Resolved prompt IDs index independent dense BF16 embedding rows on grid Y.
#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
#[cube(launch_unchecked)]
pub(crate) fn gather_prompt_rows(
    matrix: &[u32],
    tokens: &[u32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] rows: usize,
    #[comptime] width: usize,
    #[comptime] pitch: usize,
) {
    let col =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    if col < width {
        let row = usize::cast_from(CUBE_POS_Y);
        gather_embedding_word(
            matrix,
            output,
            status,
            tokens[row],
            row,
            col,
            rows,
            width,
            pitch,
        );
    }
}

#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
#[cube]
fn gather_embedding_word(
    matrix: &[u32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    id: u32,
    row: usize,
    col: usize,
    #[comptime] rows: usize,
    #[comptime] width: usize,
    #[comptime] pitch: usize,
) {
    let id = usize::cast_from(id);
    let dst = row * width + col;
    if id < rows {
        let word = matrix[id * (pitch / 2usize) + col / 2usize];
        output[dst] = widen_word(word, col, status, crate::program_kernels::NONFINITE_VALUE);
    } else {
        output[dst] = 0.0f32;
        status[0].fetch_or(crate::program_kernels::INVALID_REDUCTION);
    }
}

/// Bind actual original committed device tokens, not a host substitute.
/// The host IDs authenticate the invocation against each original packet.
#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
#[cube(launch_unchecked)]
pub(crate) fn gather_committed_rows(
    matrix: &[u32],
    expected: &[u32],
    tokens: &Sequence<Box<[u32]>>,
    output: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] rows: usize,
    #[comptime] width: usize,
    #[comptime] pitch: usize,
) {
    let col =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    let row = usize::cast_from(CUBE_POS_Y);
    if col < width {
        let mut id = 0xffffffffu32;
        #[unroll]
        for b in 0..tokens.len() {
            if row == b {
                id = tokens[b][0];
            }
        }
        if id != expected[row] {
            id = 0xffffffffu32;
        }
        gather_embedding_word(matrix, output, status, id, row, col, rows, width, pitch);
    }
}

/// Widen a compact GEMM result into its slice of the token-major activation.
#[cfg(feature = "hip-source")]
#[cube(launch_unchecked)]
pub(crate) fn widen_columns(
    input: &[u32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    width: u32,
    stride: u32,
    offset: u32,
) {
    let col =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    if col < width as usize {
        let row = usize::cast_from(CUBE_POS_Y);
        output[row * stride as usize + offset as usize + col] = widen_at(
            input,
            row * width as usize + col,
            status,
            crate::program_kernels::NONFINITE_VALUE,
        );
    }
}

/// Place two independently rounded compact results into adjacent output columns.
#[cfg(feature = "hip-source")]
#[cube(launch_unchecked)]
pub(crate) fn widen_columns_pair(
    first: &[u32],
    second: &[u32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    first_width: u32,
    second_width: u32,
    stride: u32,
    offset: u32,
) {
    let col =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    let row = usize::cast_from(CUBE_POS_Y);
    let width = first_width as usize;
    if col < width + second_width as usize {
        let value = if col < width {
            widen_at(
                first,
                row * width + col,
                status,
                crate::program_kernels::NONFINITE_VALUE,
            )
        } else {
            widen_at(
                second,
                row * second_width as usize + col - width,
                status,
                crate::program_kernels::NONFINITE_VALUE,
            )
        };
        output[row * stride as usize + offset as usize + col] = value;
    }
}

/// Gather one source-exact packed BF16 matrix row selected by a committed
/// device token. No host ID upload or intermediate packed row allocation.
#[cfg(all(feature = "hip-source", feature = "hip", target_os = "linux"))]
#[cube(launch_unchecked)]
pub(crate) fn gather_widened_row(
    matrix: &[u32],
    token: &[u32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    expected: u32,
    #[comptime] rows: usize,
    #[comptime] width: usize,
    #[comptime] pitch: usize,
) {
    let i = ABSOLUTE_POS;
    if i < width {
        let id = token[0];
        if id != expected || id >= u32::cast_from(rows) {
            if i == 0usize {
                status[0].fetch_or(crate::program_kernels::INVALID_REDUCTION);
            }
            output[i] = 0.0f32;
        } else {
            let word = usize::cast_from(id) * (pitch / 2usize) + i / 2usize;
            let bits =
                ((matrix[word] >> (u32::cast_from(i % 2usize) * 16u32)) & 0xffffu32) << 16u32;
            if (bits & 0x7f800000u32) == 0x7f800000u32 {
                status[0].fetch_or(crate::program_kernels::NONFINITE_VALUE);
            }
            output[i] = f32::reinterpret(bits);
        }
    }
}

#[cfg(test)]
mod row_tests {
    use super::{row_destination, row_extents, row_tile};

    #[test]
    fn whole_and_partial_weight_windows_group_all_rows() {
        for input_rows in [1, 17, 47, 62, 64, 376, 512, 1024, 4096] {
            for outputs in [1, 128, 6144, 248320] {
                assert_eq!(
                    row_tile(input_rows, outputs, outputs).unwrap(),
                    (input_rows, input_rows * outputs)
                );
                if outputs > 1 {
                    assert_eq!(
                        row_tile(input_rows, outputs, outputs - 1).unwrap(),
                        (input_rows, input_rows * (outputs - 1))
                    );
                }
            }
        }
        for (inputs, outputs, tile) in [
            (0, 64, 64),
            (4097, 64, 64),
            (64, 0, 1),
            (64, 64, 0),
            (64, 64, 65),
            (64, u32::MAX as usize, 1),
        ] {
            assert!(row_tile(inputs, outputs, tile).is_err());
        }
    }

    #[test]
    fn every_partial_window_fits_the_complete_output_owner() {
        for inputs in [1, 17, 47, 62, 64, 376, 512, 1024, 4096] {
            for outputs in [1usize, 128, 6144, 248320] {
                for tile in [1, outputs.div_ceil(3), outputs] {
                    for first in (0..outputs).step_by(tile) {
                        let rows = tile.min(outputs - first);
                        let span = row_destination(inputs, outputs, first, rows).unwrap();
                        assert_eq!(span.start, first);
                        assert_eq!(span.len(), (inputs - 1) * outputs + rows);
                        assert!(span.end <= inputs * outputs);
                        assert_eq!(span.end - 1, (inputs - 1) * outputs + first + rows - 1);
                        let (batch, scratch) = row_tile(inputs, outputs, rows).unwrap();
                        assert_eq!(batch, inputs);
                        assert_eq!(scratch, inputs * rows);
                        assert!(scratch <= inputs * outputs);
                    }
                }
            }
        }
        for (inputs, outputs, first, rows) in [
            (0, 64, 0, 64),
            (4097, 64, 0, 64),
            (1, 0, 0, 1),
            (1, 64, 0, 0),
            (1, 64, 64, 1),
            (64, 64, 63, 2),
            (1, 64, usize::MAX, 1),
            (64, usize::MAX, 0, 1),
        ] {
            assert!(row_destination(inputs, outputs, first, rows).is_err());
        }
    }

    #[test]
    fn rows_price_complete_inputs_and_outputs_without_changing_weight_tiles() {
        assert_eq!(row_extents(1, 1024, 3072).unwrap(), (1024, 3072));
        assert_eq!(row_extents(47, 2048, 6144).unwrap(), (47 * 2048, 47 * 6144));
        assert_eq!(
            row_extents(64, 6144, 248320).unwrap(),
            (64 * 6144, 64 * 248320)
        );
    }

    #[test]
    fn invalid_or_overflowing_complete_row_extents_refuse() {
        for (rows, columns, outputs) in [
            (0, 64, 64),
            (4097, 64, 64),
            (1, 0, 64),
            (1, 64, 0),
            (64, usize::MAX, 64),
            (64, 64, usize::MAX),
            (64, u32::MAX as usize, 64),
            (64, 64, u32::MAX as usize),
        ] {
            assert!(row_extents(rows, columns, outputs).is_err());
        }
    }
}
