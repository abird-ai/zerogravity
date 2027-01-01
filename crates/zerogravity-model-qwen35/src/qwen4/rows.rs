//! Cold role binding and authenticated token-major projections shared by the trunk.
use super::{Binding, Error, Result, VerifiedTensorSource, WindowProjector, check_cancelled};
use std::sync::atomic::AtomicBool;
use zerogravity_artifacts::{
    codecs::dequantize,
    source_weights::{ProjectionPlacement, VerifiedMatrix, VerifiedProjection, WindowMatrix},
};
use zerogravity_core::{
    accelerator::{WindowTransform, program::MatrixAxes},
    encoding::{ScalarDType, StoredTensorEncoding},
};
use zerogravity_cpu::{
    ops::GgmlBatch,
    source::{GgufInput, projection::split_projected_rows, projection_batch_rows},
};

pub(super) enum Projection {
    Gguf(VerifiedProjection),
    Original(VerifiedMatrix),
}

impl Projection {
    pub(super) fn view(&self) -> WindowMatrix<'_> {
        match self {
            Self::Gguf(p) => WindowMatrix::Gguf(p),
            Self::Original(m) => WindowMatrix::Original(m),
        }
    }

    pub(super) fn bind(source: &VerifiedTensorSource, name: &str) -> Result<Self> {
        if source.gguf_architecture().is_some() {
            return source.gguf_projection(name).map(Self::Gguf);
        }
        let matrix = source.matrix(name, MatrixAxes::OutputInput)?;
        if !matches!(
            matrix.tensor().kind,
            StoredTensorEncoding::Scalar(ScalarDType::Bf16)
        ) {
            return Err(Error::Unsupported(format!(
                "expected unscaled BF16 Qwen4 projection: {name}"
            )));
        }
        Ok(Self::Original(matrix))
    }

    pub(super) fn columns(&self) -> usize {
        match self {
            Self::Gguf(p) => p.columns(),
            Self::Original(m) => m.columns(),
        }
    }

    pub(super) fn rows(&self) -> usize {
        match self {
            Self::Gguf(p) => p.rows(),
            Self::Original(m) => m.rows(),
        }
    }

    #[cfg(test)]
    pub(super) fn tensor(&self) -> &crate::artifact::TensorInfo {
        match self {
            Self::Gguf(p) => p.tensor(),
            Self::Original(m) => m.tensor(),
        }
    }

    pub(super) fn retain_tiles(
        &self,
        source: &VerifiedTensorSource,
        placement: &ProjectionPlacement,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        match self {
            Self::Gguf(p) => placement
                .resolve(source, p)?
                .retain_tiles(source, cancelled),
            Self::Original(_) => Err(Error::Unsupported(
                "original Qwen4 projections are streamed only".into(),
            )),
        }
    }

    fn project_with(
        &self,
        projector: &dyn WindowProjector,
        inputs: &[f32],
        count: usize,
        cancelled: &AtomicBool,
    ) -> Result<Vec<f32>> {
        check_cancelled(cancelled)?;
        let output = match self {
            Self::Gguf(p) => projector.project_gguf(p, inputs, cancelled)?,
            Self::Original(m) => projector.project_original(m, inputs, cancelled)?,
        };
        check_cancelled(cancelled)?;
        if self.rows().checked_mul(count) != Some(output.len())
            || output.iter().any(|x| !x.is_finite())
        {
            return Err(Error::State("invalid Qwen4 projector output".into()));
        }
        Ok(output)
    }

    fn gguf(&self) -> Result<&VerifiedProjection> {
        match self {
            Self::Gguf(p) => Ok(p),
            Self::Original(_) => Err(Error::State("expected a GGUF Qwen4 projection".into())),
        }
    }
}

pub(super) enum Input<'a> {
    Gguf(GgufInput<'a>),
    // Contiguous token-major inputs for original weights or a borrowed projector.
    Contiguous {
        rows: Rows<'a, 'a>,
        values: &'a [f32],
        count: usize,
    },
}

impl Input<'_> {
    pub(super) fn row_count(&self) -> usize {
        match self {
            Self::Gguf(input) => input.row_count(),
            Self::Contiguous { count, .. } => *count,
        }
    }

    pub(super) fn project(&mut self, projection: &Projection) -> Result<Vec<f32>> {
        self.project_suffix(projection, 0)
    }

    pub(super) fn project_suffix(
        &mut self,
        projection: &Projection,
        first: usize,
    ) -> Result<Vec<f32>> {
        match self {
            Self::Gguf(input) => input.project_suffix(projection.gguf()?, first),
            Self::Contiguous {
                rows,
                values,
                count,
            } => {
                let width = projection.columns();
                if first >= *count || width.checked_mul(*count) != Some(values.len()) {
                    return Err(Error::Malformed("Qwen4 projection geometry".into()));
                }
                let inputs = &values[first * width..];
                let cancelled = rows.cancelled;
                if let Some(projector) = rows.projector {
                    return projection.project_with(projector, inputs, *count - first, cancelled);
                }
                let Projection::Original(matrix) = projection else {
                    return Err(Error::State("expected an original Qwen4 projection".into()));
                };
                let source = rows.source;
                #[cfg(windows)]
                {
                    check_cancelled(cancelled)?;
                    source.require_matrix_binding(matrix)?;
                    Err(Error::Unsupported(
                        "original Qwen4 window projection on Windows".into(),
                    ))
                }
                #[cfg(unix)]
                {
                    // Same authenticated window bound as GGUF, including narrow rows.
                    let bytes = source.projection_tile_bytes();
                    let tile = matrix.tile_rows(bytes, (bytes / size_of::<f32>()).max(1));
                    // FP32 source accumulations, not the Torch BF16 profile.
                    zerogravity_cpu::source::window_projection::project_output_first(
                        source,
                        matrix,
                        inputs,
                        zerogravity_core::numerics::ProjectionContract::Source,
                        tile,
                        Some(cancelled),
                    )
                }
            }
        }
    }

    pub(super) fn project_pair(
        &mut self,
        first: &Projection,
        second: Option<&Projection>,
        split: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if let Self::Gguf(input) = self {
            return input.project_pair(
                first.gguf()?,
                second.map(Projection::gguf).transpose()?,
                split,
            );
        }
        let stride = first.rows();
        if split == 0 || split > stride || (second.is_some() && stride != split) {
            return Err(Error::Malformed("Qwen4 projection split".into()));
        }
        let a = self.project(first)?;
        match second {
            Some(second) => Ok((a, self.project(second)?)),
            None => split_projected_rows(a, stride, split),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rows<'m, 'a> {
    pub(super) source: &'m VerifiedTensorSource,
    pub(super) projector: Option<&'m dyn WindowProjector>,
    pub(super) placement: Option<&'m ProjectionPlacement>,
    pub(super) cancelled: &'a AtomicBool,
    pub(super) batch: GgmlBatch,
}

impl Binding<'_> {
    pub(super) fn rows<'m, 'a>(
        &'m self,
        batch: GgmlBatch,
        cancelled: &'a AtomicBool,
    ) -> Rows<'m, 'a> {
        Rows {
            source: self.model().source(),
            projector: self.projector(),
            placement: Some(&self.model().placement),
            cancelled,
            batch,
        }
    }
}

impl Rows<'_, '_> {
    pub(super) fn normalize_heads(
        &self,
        input: &[f32],
        gamma: &[f32],
        heads: usize,
        eps: f32,
    ) -> Result<Vec<f32>> {
        let Some(projector) = self.projector else {
            return crate::source_grouped_rms_normalize(input, gamma, heads, eps);
        };
        if heads == 0 || gamma.is_empty() || gamma.len().checked_mul(heads) != Some(input.len()) {
            return Err(Error::Malformed(
                "Qwen4 grouped normalization geometry".into(),
            ));
        }
        let mut values = input.to_vec();
        projector.transform(
            WindowTransform::Rms {
                width: gamma.len(),
                eps,
                gamma,
                values: &mut values,
            },
            self.cancelled,
        )?;
        Ok(values)
    }

    pub(super) fn silu_in_place(
        &self,
        values: &mut [f32],
        multiplier: Option<&[f32]>,
    ) -> Result<()> {
        let vector = self.source.gguf_architecture().is_some();
        if let Some(projector) = self.projector {
            projector.transform(
                WindowTransform::Silu {
                    values,
                    multiplier,
                    vector,
                },
                self.cancelled,
            )?;
            if !crate::all_finite_f32(values) {
                return Err(Error::State("invalid Qwen4 SiLU output".into()));
            }
            return Ok(());
        }
        if vector {
            zerogravity_cpu::ops::ggml_source_silu_in_place(values);
        } else {
            for x in &mut *values {
                *x = zerogravity_cpu::ops::silu(*x);
            }
        }
        if let Some(up) = multiplier {
            debug_assert_eq!(values.len(), up.len());
            for (x, &v) in values.iter_mut().zip(up) {
                *x *= v;
            }
        }
        Ok(())
    }

    pub(super) fn weight(&self, role: &str) -> Result<String> {
        super::original::weight(self.source, role)
    }

    pub(super) fn matrix(&self, role: &str) -> Result<Projection> {
        Projection::bind(self.source, &self.weight(role)?)
    }

    // Converted grouped and attention gamma already includes the unit shift.
    // Gated recurrent RMS and raw convolution taps do not use that shift.
    pub(super) fn parameter(&self, role: &str) -> Result<Vec<f32>> {
        let mut values = self.dense(&self.weight(role)?)?;
        if self.source.gguf_architecture().is_none()
            && !role.ends_with(".ssm_norm")
            && (role.ends_with("_norm") || role.contains(".ple_norm_"))
        {
            for v in &mut values {
                *v += 1.;
            }
        }
        Ok(values)
    }

    pub(super) fn raw(&self, role: &str) -> Result<Vec<f32>> {
        if self.source.gguf_architecture().is_some() {
            self.dense(role)
        } else {
            self.dense(&super::original::name(role)?)
        }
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

    fn cpu_gguf(&self) -> bool {
        self.projector.is_none() && self.source.gguf_architecture().is_some()
    }

    fn gguf_batch<'a>(&'a self, inputs: &'a [&'a [f32]]) -> Input<'a> {
        Input::Gguf(
            GgufInput::prompt_with(self.source, inputs, self.batch, self.cancelled)
                .with_placement(self.placement),
        )
    }

    pub(super) fn with_input<T>(
        &self,
        values: &[f32],
        width: usize,
        f: impl FnOnce(&mut Input<'_>) -> Result<T>,
    ) -> Result<T> {
        if width == 0 || values.is_empty() || !values.len().is_multiple_of(width) {
            return Err(Error::Malformed("Qwen4 projection input geometry".into()));
        }
        if !self.cpu_gguf() {
            return f(&mut Input::Contiguous {
                rows: *self,
                values,
                count: values.len() / width,
            });
        }
        if values.len() == width {
            return if self.batch == GgmlBatch::Reference {
                f(&mut Input::Gguf(
                    GgufInput::new(self.source, values, self.cancelled)
                        .with_placement(self.placement),
                ))
            } else {
                f(&mut self.gguf_batch(&[values]))
            };
        }
        let inputs: Vec<_> = values.chunks_exact(width).collect();
        f(&mut self.gguf_batch(&inputs))
    }

    // One caller-admitted activation plane, shared by all siblings of this route.
    pub(super) fn with_selected_input<T>(
        &self,
        selected: &[&[f32]],
        f: impl FnOnce(&mut Input<'_>) -> Result<T>,
    ) -> Result<T> {
        if self.cpu_gguf() {
            return f(&mut self.gguf_batch(selected));
        }
        check_cancelled(self.cancelled)?;
        if let [row] = selected {
            return self.with_input(row, row.len(), f);
        }
        let width = selected.first().map_or(0, |row| row.len());
        if width == 0 || selected.iter().any(|row| row.len() != width) {
            return Err(Error::Malformed("Qwen4 selected row geometry".into()));
        }
        if selected.len()
            > projection_batch_rows(width)
                .max(self.projector.map_or(1, WindowProjector::prompt_rows))
        {
            return Err(Error::Limit("Qwen4 selected input tile".into()));
        }
        let mut tile = Vec::with_capacity(selected.len() * width);
        for row in selected {
            tile.extend_from_slice(row);
        }
        self.with_input(&tile, width, f)
    }

    pub(super) fn project(&self, matrix: &Projection, input: &[f32]) -> Result<Vec<f32>> {
        self.with_input(input, matrix.columns(), |x| x.project(matrix))
    }
}
