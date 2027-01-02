//! Authenticated matrix rows into the original immutable resident planes.
use super::{BufferRole, ResidentInitialization, ResidentLease};
use crate::{
    hip::half_rows::HalfLayout,
    host_descriptor::{StaticLayout, StaticSource},
    resident_program::BufferRange,
};
use cubecl::{CubeElement, bytes::Bytes};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use zerogravity_artifacts::source_weights::{
    TensorWindow, VerifiedMatrix, VerifiedTensorSource, WindowWorkspace,
};
use zerogravity_core::{
    Error, Result,
    accelerator::{MatVecRegion, program::MatrixAxes},
    encoding::{
        QuantScheme, ScalarDType,
        StoredTensorEncoding::{Quantized, Scalar},
    },
};

// Leave room for both boundary chunks of an unaligned source range.
pub(crate) fn matrix_transfer_bytes(source: &VerifiedTensorSource) -> usize {
    source
        .staging_chunk_bytes()
        .saturating_mul(256)
        .min(16 << 20)
}

struct Transfer {
    window: TensorWindow,
    planes: [Option<Bytes>; 3],
    _workspace: WindowWorkspace,
}

impl Transfer {
    fn prepare(
        source: &VerifiedTensorSource,
        window: TensorWindow,
        stride: usize,
        scales: bool,
        half: HalfLayout,
    ) -> Result<Self> {
        let matrix = window.matrix();
        let kind = matrix.tensor().kind;
        let rows = window.row_range().len();
        // Decoded factors, owned transfer bytes and runtime bounce, including
        // transient Vec -> Arc copies. Source storage is charged separately.
        let charge = stride
            .checked_mul(rows)
            .and_then(|n| n.checked_mul(4))
            .and_then(|n| n.checked_add(4096))
            .ok_or_else(|| Error::Limit("matrix transfer workspace".into()))?;
        let workspace = source.reserve_transfer_workspace(charge)?;
        let planes = if half == HalfLayout::Bands {
            let bytes = HalfLayout::pack_bands(window.as_slice(), matrix.columns())?;
            [Some(Bytes::from_bytes_vec(bytes).shared()), None, None]
        } else if scales || kind == Scalar(ScalarDType::F32) {
            let (descriptor, values) = StaticSource::from_region(MatVecRegion {
                source_identity: source.source_identity(),
                tensor_name: &matrix.tensor().name,
                kind,
                columns: matrix.columns(),
                rows,
                packed_weights: window.as_slice(),
                activation: &[],
            })?;
            let factor = |v: &[f32]| {
                (!v.is_empty()).then(|| Bytes::from_bytes_vec(f32::as_bytes(v).to_vec()).shared())
            };
            [
                Some(Bytes::from_bytes_vec(values).shared()),
                factor(descriptor.weight_scales()),
                factor(descriptor.biases()),
            ]
        } else {
            // Original half or packed gather bytes, including in-block factors.
            [
                Some(Bytes::from_bytes_vec(window.as_slice().to_vec()).shared()),
                None,
                None,
            ]
        };
        Ok(Self {
            window,
            planes,
            _workspace: workspace,
        })
    }
}

fn not_cancelled(cancelled: Option<&AtomicBool>) -> Result<()> {
    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(Error::State("verified matrix upload cancelled".into()));
    }
    Ok(())
}

impl ResidentInitialization<'_> {
    /// An in-flight copy or failed barrier still owns its transfer. Only a
    /// between-tile host refusal may drain normally without publishing a model.
    pub(crate) fn gguf_transfer_pending(&self) -> bool {
        self.completion_owners
            .iter()
            .any(|owner| owner.is::<Transfer>())
    }

    pub(crate) async fn upload_gguf_matrix(
        &mut self,
        source: &VerifiedTensorSource,
        name: &str,
        packed: &ResidentLease,
        scales: Option<&ResidentLease>,
        biases: Option<&ResidentLease>,
    ) -> Result<()> {
        let matrix = source.matrix(name, MatrixAxes::InputOutput)?;
        self.upload_matrix_rows(
            source,
            &matrix,
            0..matrix.rows(),
            [Some(packed), scales, biases],
            HalfLayout::Rows,
            None,
        )
        .await
    }

    /// Original source rows fill a complete, zero-based resident page.
    pub(crate) async fn upload_matrix_rows(
        &mut self,
        source: &VerifiedTensorSource,
        matrix: &VerifiedMatrix,
        rows: std::ops::Range<usize>,
        planes: [Option<&ResidentLease>; 3],
        half: HalfLayout,
        cancelled: Option<&AtomicBool>,
    ) -> Result<()> {
        not_cancelled(cancelled)?;
        if self.service.source_identity() != source.source_identity()
            || self.service.client().is_capturing()
        {
            return Err(Error::State("matrix upload source/service/capture".into()));
        }
        source.require_current_matrix(matrix)?;
        if rows.is_empty() || rows.end > matrix.rows() {
            return Err(Error::Malformed("matrix upload row range".into()));
        }
        let count = rows.len();
        let scales = planes[1].is_some();
        let expected =
            StaticLayout::page_bytes(matrix.tensor().kind, matrix.columns(), count, scales)?;
        if planes.map(|p| p.map(ResidentLease::bytes)) != expected
            || !self
                .service
                .pairwise_disjoint_iter(planes.into_iter().flatten())?
        {
            return Err(Error::State("matrix upload plane extent/alias".into()));
        }
        let mut tile = matrix.tile_rows(matrix_transfer_bytes(source), count);
        if half == HalfLayout::Bands {
            if scales
                || !matches!(
                    matrix.tensor().kind,
                    Scalar(ScalarDType::Bf16 | ScalarDType::F16)
                )
                || !rows.start.is_multiple_of(HalfLayout::CHANNELS)
                || !count.is_multiple_of(HalfLayout::CHANNELS)
            {
                return Err(Error::State("invalid half matrix packing".into()));
            }
            tile -= tile % HalfLayout::CHANNELS;
        } else if scales && matrix.tensor().kind == Quantized(QuantScheme::Q4_0) {
            tile -= tile % 8;
        }
        if tile == 0 {
            return Err(Error::Limit("matrix upload row alignment".into()));
        }
        let mut stride = 0usize;
        for lease in planes.into_iter().flatten() {
            if lease.role() != BufferRole::ImmutableWeights {
                return Err(Error::State("matrix upload plane role".into()));
            }
            BufferRange::new(&lease.handle())?.require_exact_len(lease.bytes())?;
            self.claim_initializing_write(lease)?;
            stride = stride
                .checked_add(lease.bytes() / count)
                .ok_or_else(|| Error::Limit("matrix upload row bytes".into()))?;
        }
        let mut previous = None;
        for local in (0..count).step_by(tile) {
            let span = tile.min(count - local);
            let first = rows.start + local;
            let range = first..first + span;
            let window =
                source.read_transfer_rows_reusing(matrix, range.clone(), cancelled, previous)?;
            window.require_rows(matrix, range)?;
            let flight = Arc::new(Transfer::prepare(source, window, stride, scales, half)?);
            let mut views = Vec::with_capacity(3);
            for (lease, data) in planes.into_iter().zip(&flight.planes) {
                match (lease, data) {
                    (Some(lease), Some(data)) if data.len() == span * (lease.bytes() / count) => {
                        let view = lease.view(local * (lease.bytes() / count), data.len())?;
                        BufferRange::new(&view)?.require_exact_len(data.len())?;
                        views.push(view);
                    }
                    (None, None) => (),
                    _ => return Err(Error::State("matrix upload plane coverage".into())),
                }
            }
            not_cancelled(cancelled)?;
            // Dropped future or failed barrier: initialization quarantines this
            // exact flight alongside the original destinations and events.
            self.retain_completion_owner(flight.clone())?;
            for (view, data) in views.iter().zip(flight.planes.iter().flatten()) {
                self.service.client().write(view, data.clone());
                self.service.record_value_upload(data.len());
            }
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            if local == 0 {
                futures_lite::future::yield_now().await;
            }
            self.service
                .client()
                .sync_buffers(views.iter())
                .await
                .map_err(|e| Error::State(format!("matrix upload barrier: {e}")))?;
            self.service.ensure_usable()?;
            self.completion_owners.pop();
            previous = Arc::try_unwrap(flight).ok().map(|retired| retired.window);
        }
        source.require_current_matrix(matrix)?;
        not_cancelled(cancelled)?;
        self.pending_writes
            .extend(planes.into_iter().flatten().map(ResidentLease::id));
        Ok(())
    }
}
