//! Authenticated GGUF rows into the original immutable resident planes.
use super::{BufferRole, ResidentInitialization, ResidentLease};
use crate::host_descriptor::StaticSource;
use cubecl::{CubeElement, bytes::Bytes};
use std::sync::Arc;
use zerogravity_artifacts::source_weights::{TensorWindow, VerifiedTensorSource, WindowWorkspace};
use zerogravity_core::{
    Error, Result,
    accelerator::{MatVecRegion, program::MatrixAxes},
    encoding::{QuantScheme, ScalarDType, StoredTensorEncoding},
};

struct Transfer {
    window: TensorWindow,
    planes: [Option<Bytes>; 3],
    _workspace: WindowWorkspace,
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
        if self.service.source_identity() != source.source_identity()
            || self.service.client().is_capturing()
        {
            return Err(Error::State("GGUF upload source/service/capture".into()));
        }
        let matrix = source.matrix(name, MatrixAxes::InputOutput)?;
        source.require_current_matrix(&matrix)?;
        let rows = matrix.rows();
        let kind = matrix.tensor().kind;
        let mut tile = matrix.tile_rows(16 << 20, rows);
        if scales.is_some() && kind == StoredTensorEncoding::Quantized(QuantScheme::Q4_0) {
            tile -= tile % 8;
        }
        if tile == 0 {
            return Err(Error::Limit("GGUF upload row alignment".into()));
        }
        let planes = [Some(packed), scales, biases];
        let mut stride = 0usize;
        for (index, plane) in planes.iter().enumerate() {
            let Some(lease) = plane else { continue };
            if lease.role() != BufferRole::ImmutableWeights
                || !lease.bytes().is_multiple_of(rows)
                || planes[..index]
                    .iter()
                    .flatten()
                    .any(|p| p.id() == lease.id())
            {
                return Err(Error::State("GGUF upload plane role/extent/alias".into()));
            }
            self.claim_initializing_write(lease)?;
            stride = stride
                .checked_add(lease.bytes() / rows)
                .ok_or_else(|| Error::Limit("GGUF upload row bytes".into()))?;
        }
        let mut previous = None;
        for first in (0..rows).step_by(tile) {
            let span = tile.min(rows - first);
            let range = first..first + span;
            let window =
                source.read_transfer_rows_reusing(&matrix, range.clone(), None, previous)?;
            window.require_rows(&matrix, range)?;
            // Decoded factors, owned transfer bytes and runtime bounce, including
            // transient Vec -> Arc copies. Source storage is charged separately.
            let charge = stride
                .checked_mul(span)
                .and_then(|n| n.checked_mul(4))
                .and_then(|n| n.checked_add(4096))
                .ok_or_else(|| Error::Limit("GGUF transfer workspace".into()))?;
            let workspace = source.reserve_transfer_workspace(charge)?;
            let payload =
                if scales.is_some() || kind == StoredTensorEncoding::Scalar(ScalarDType::F32) {
                    let (descriptor, values) = StaticSource::from_region(MatVecRegion {
                        source_identity: source.source_identity(),
                        tensor_name: name,
                        kind,
                        columns: matrix.columns(),
                        rows: span,
                        packed_weights: window.as_slice(),
                        activation: &[],
                    })?;
                    let factor = |v: &[f32]| {
                        (!v.is_empty())
                            .then(|| Bytes::from_bytes_vec(f32::as_bytes(v).to_vec()).shared())
                    };
                    [
                        Some(Bytes::from_bytes_vec(values).shared()),
                        factor(descriptor.weight_scales()),
                        factor(descriptor.biases()),
                    ]
                } else {
                    // Embedding-only rows retain their original in-block factors.
                    [
                        Some(Bytes::from_bytes_vec(window.as_slice().to_vec()).shared()),
                        None,
                        None,
                    ]
                };
            let mut views = Vec::with_capacity(3);
            for (lease, data) in planes.into_iter().zip(&payload) {
                match (lease, data) {
                    (Some(lease), Some(data)) if data.len() == span * (lease.bytes() / rows) => {
                        views.push(lease.view(first * (lease.bytes() / rows), data.len())?);
                    }
                    (None, None) => (),
                    _ => return Err(Error::State("GGUF upload plane coverage".into())),
                }
            }
            let flight = Arc::new(Transfer {
                window,
                planes: payload,
                _workspace: workspace,
            });
            // Dropped future or failed barrier: initialization quarantines this
            // exact flight alongside the original destinations and events.
            self.retain_completion_owner(flight.clone())?;
            for (view, data) in views.iter().zip(flight.planes.iter().flatten()) {
                self.service.client().write(view, data.clone());
                self.service.record_value_upload(data.len());
            }
            #[cfg(all(test, feature = "hardware-abort-probe"))]
            if first == 0 {
                futures_lite::future::yield_now().await;
            }
            self.service
                .client()
                .sync_buffers(views.iter())
                .await
                .map_err(|e| Error::State(format!("GGUF upload barrier: {e}")))?;
            self.service.ensure_usable()?;
            self.completion_owners.pop();
            previous = Arc::try_unwrap(flight).ok().map(|retired| retired.window);
        }
        self.pending_writes
            .extend(planes.into_iter().flatten().map(ResidentLease::id));
        Ok(())
    }
}
