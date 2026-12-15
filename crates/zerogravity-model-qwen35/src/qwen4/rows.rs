//! Cold role binding and authenticated token-major projections shared by the trunk.
use super::{Error, Result, VerifiedTensorSource};
use std::sync::atomic::AtomicBool;
use zerogravity_artifacts::{codecs::dequantize, source_weights::VerifiedProjection};
use zerogravity_cpu::{ops::GgmlBatch, source::GgufInput};

#[derive(Clone, Copy)]
pub(super) struct Rows<'m, 'a> {
    pub(super) source: &'m VerifiedTensorSource,
    pub(super) cancelled: &'a AtomicBool,
    pub(super) batch: GgmlBatch,
}

impl Rows<'_, '_> {
    pub(super) fn matrix(&self, role: &str) -> Result<VerifiedProjection> {
        self.source.gguf_projection(&format!("{role}.weight"))
    }

    // Cold, small scalar operands only. Grouped gamma is already 1 + w in GGUF.
    pub(super) fn parameter(&self, role: &str) -> Result<Vec<f32>> {
        self.dense(&format!("{role}.weight"))
    }

    pub(super) fn dense(&self, name: &str) -> Result<Vec<f32>> {
        let info = self.source.tensor_info(name)?;
        let param = self.source.dense_parameter(name, &info.shape)?;
        let window = self
            .source
            .read_complete_parameter(&param, Some(self.cancelled))?;
        let values = dequantize(info.kind, window.as_slice(), param.elements())?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed(format!(
                "nonfinite Qwen4 parameter: {name}"
            )));
        }
        Ok(values)
    }

    pub(super) fn with_input<T>(
        &self,
        values: &[f32],
        width: usize,
        f: impl FnOnce(&mut GgufInput<'_>) -> Result<T>,
    ) -> Result<T> {
        if values.len() == width {
            return if self.batch == GgmlBatch::Reference {
                f(&mut GgufInput::new(self.source, values, self.cancelled))
            } else {
                f(&mut GgufInput::batch_with(
                    self.source,
                    &[values],
                    self.batch,
                    self.cancelled,
                ))
            };
        }
        let inputs: Vec<_> = values.chunks(width).collect();
        f(&mut GgufInput::batch_with(
            self.source,
            &inputs,
            self.batch,
            self.cancelled,
        ))
    }

    pub(super) fn project(&self, matrix: &VerifiedProjection, input: &[f32]) -> Result<Vec<f32>> {
        self.with_input(input, matrix.columns(), |x| x.project(matrix))
    }
}
