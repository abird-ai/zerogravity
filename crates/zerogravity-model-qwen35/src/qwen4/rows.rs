//! Cold role binding and authenticated single-row operations shared by the trunk.
use super::{Error, Result, VerifiedTensorSource};
use std::sync::atomic::AtomicBool;
use zerogravity_artifacts::{codecs::dequantize, source_weights::VerifiedProjection};
use zerogravity_cpu::source::GgufInput;

pub(super) struct Rows<'m, 'a> {
    pub(super) source: &'m VerifiedTensorSource,
    pub(super) cancelled: &'a AtomicBool,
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
        let window =
            self.source
                .read_parameter_cancellable(&param, 0..param.elements(), self.cancelled)?;
        let values = dequantize(info.kind, window.as_slice(), param.elements())?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed(format!(
                "nonfinite Qwen4 parameter: {name}"
            )));
        }
        Ok(values)
    }

    pub(super) fn input<'a>(&'a self, values: &'a [f32]) -> GgufInput<'a> {
        GgufInput::new(self.source, values, self.cancelled)
    }

    pub(super) fn project(&self, matrix: &VerifiedProjection, input: &[f32]) -> Result<Vec<f32>> {
        self.input(input).project(matrix)
    }
}
