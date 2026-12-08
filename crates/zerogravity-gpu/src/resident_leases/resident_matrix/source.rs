//! Authenticated HF BF16 windows. No family role, kernel or completion authority.
use super::{Geometry, ResidentMatrix, layout::Region};
use std::sync::atomic::AtomicBool;
use zerogravity_artifacts::source_weights::{TensorWindow, VerifiedMatrix, VerifiedTensorSource};
use zerogravity_core::{Error, Result};

#[derive(Clone)]
pub(crate) struct Bf16MatrixSource {
    source: VerifiedTensorSource,
    matrix: VerifiedMatrix,
    geometry: Geometry,
}
impl Bf16MatrixSource {
    pub(crate) fn new(source: VerifiedTensorSource, matrix: VerifiedMatrix) -> Result<Self> {
        let geometry = ResidentMatrix::authenticate(&source, &matrix)?;
        Ok(Self {
            source,
            matrix,
            geometry,
        })
    }
    pub(super) fn with_stride(mut self, stride: usize) -> Result<Self> {
        self.geometry = self.geometry.with_stride(stride)?;
        Ok(self)
    }
    #[cfg(feature = "hip-source")]
    pub(super) fn with_upload_window(mut self, window: super::UploadWindow) -> Self {
        self.geometry = self.geometry.with_upload_window(window);
        self
    }
    pub(crate) fn source(&self) -> &VerifiedTensorSource {
        &self.source
    }
    pub(crate) fn matrix(&self) -> &VerifiedMatrix {
        &self.matrix
    }
    #[cfg(all(feature = "cuda-native-qualification", target_os = "linux"))]
    pub(crate) fn rows(&self) -> usize {
        self.geometry.rows()
    }
    #[cfg(all(feature = "cuda-native-qualification", target_os = "linux"))]
    pub(crate) fn columns(&self) -> usize {
        self.geometry.row_bytes() / 2
    }
    pub(crate) fn windows(&self) -> usize {
        self.geometry.windows()
    }
    #[cfg(feature = "cuda-native-qualification")]
    fn region(&self, ordinal: usize) -> Result<super::layout::Region> {
        let first = ordinal
            .checked_mul(super::layout::WINDOW / self.geometry.row_bytes())
            .ok_or_else(|| Error::Limit("BF16 source window ordinal overflow".into()))?;
        self.geometry
            .region(first)?
            .ok_or_else(|| Error::State("BF16 source window absent".into()))
    }
    #[cfg(feature = "cuda-native-qualification")]
    pub(crate) fn read_window(
        &self,
        ordinal: usize,
        cancel: Option<&AtomicBool>,
    ) -> Result<TensorWindow> {
        self.read_region(self.region(ordinal)?, cancel)
    }
    pub(in crate::resident_leases) fn geometry(&self) -> Geometry {
        self.geometry
    }
    pub(in crate::resident_leases) fn read_region(
        &self,
        region: Region,
        cancel: Option<&AtomicBool>,
    ) -> Result<TensorWindow> {
        if self.geometry.region(region.first)? != Some(region) {
            return Err(Error::State(
                "BF16 source region differs from authenticated geometry".into(),
            ));
        }
        #[cfg(feature = "hip-source")]
        if region.bytes > super::UploadWindow::WIDE.bytes() {
            return self
                .source
                .read_transfer_rows(&self.matrix, region.first..region.end, cancel);
        }
        match cancel {
            Some(flag) => {
                self.source
                    .read_rows_cancellable(&self.matrix, region.first..region.end, flag)
            }
            None => self
                .source
                .read_rows(&self.matrix, region.first..region.end),
        }
    }
    pub(super) fn read_region_reusing(
        &self,
        region: Region,
        cancel: Option<&AtomicBool>,
        previous: Option<TensorWindow>,
        cached_tails: bool,
        boundary: Option<&TensorWindow>,
    ) -> Result<TensorWindow> {
        if self.geometry.region(region.first)? != Some(region) {
            return Err(Error::State(
                "BF16 source region differs from authenticated geometry".into(),
            ));
        }
        if region.bytes > 8 * super::layout::WINDOW || (!cached_tails && previous.is_some()) {
            if let Some(boundary) = boundary {
                self.source.read_transfer_rows_with_boundary(
                    &self.matrix,
                    region.first..region.end,
                    cancel,
                    previous,
                    boundary,
                )
            } else {
                self.source.read_transfer_rows_reusing(
                    &self.matrix,
                    region.first..region.end,
                    cancel,
                    previous,
                )
            }
        } else if cached_tails {
            self.source
                .read_rows_reusing(&self.matrix, region.first..region.end, cancel, previous)
        } else {
            self.read_region(region, cancel)
        }
    }
    pub(in crate::resident_leases) fn require_window(
        &self,
        window: &TensorWindow,
        region: Region,
    ) -> Result<()> {
        if self.geometry.region(region.first)? != Some(region) {
            return Err(Error::State("BF16 upload region differs".into()));
        }
        window.require_rows(&self.matrix, region.first..region.end)
    }
    /// Arithmetic consumers opt into finite BF16; byte transport alone does not.
    #[cfg(feature = "cuda-native-qualification")]
    pub(crate) fn require_finite_window(
        &self,
        ordinal: usize,
        window: &TensorWindow,
        staging_upper: usize,
    ) -> Result<()> {
        self.require_window(window, self.region(ordinal)?)?;
        if window.charged_staging_bytes() > staging_upper
            || !zerogravity_core::encoding::bf16_bytes_are_finite(window.as_slice())
        {
            return Err(Error::State("BF16 finite window/staging bound".into()));
        }
        Ok(())
    }
}
