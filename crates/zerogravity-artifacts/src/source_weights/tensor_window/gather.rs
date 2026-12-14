//! Bounded, authenticated row gathers in request order.
use super::*;

/// Decoded rows and their live host reservation.
pub struct GatheredRows {
    values: Vec<f32>,
    _output: WindowWorkspace,
}

impl GatheredRows {
    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

impl VerifiedTensorSource {
    /// Sort the private permutation, not the result. Rows starting in one
    /// authentication chunk share a single read including any crossing row.
    pub fn gather_rows(
        &self,
        matrix: &VerifiedMatrix,
        count: usize,
        rows: impl Iterator<Item = usize>,
        cancelled: &AtomicBool,
    ) -> Result<GatheredRows> {
        self.require_matrix_binding(matrix)?;
        source_not_cancelled(Some(cancelled))?;
        let overflow = || Error::Limit("gather buffer size".into());
        let width = matrix.columns;
        let decoded = width.checked_mul(size_of::<f32>()).ok_or_else(overflow)?;
        let output_bytes = count.checked_mul(decoded).ok_or_else(overflow)?;
        let scratch_bytes = count
            .checked_mul(size_of::<(usize, usize)>())
            .and_then(|n| n.checked_add(decoded))
            .ok_or_else(overflow)?;
        let (output, _scratch) =
            self.reserve_operator_buffers_split(output_bytes, scratch_bytes)?;
        let mut order = Vec::with_capacity(count);
        for row in rows {
            if row >= matrix.rows || order.len() == count {
                return Err(Error::Malformed("gather row or count".into()));
            }
            order.push((row, order.len()));
        }
        if order.len() != count {
            return Err(Error::Malformed("short gather".into()));
        }
        order.sort_unstable();
        let base = matrix.byte_range()?.start;
        let stride = matrix.row_bytes;
        let chunk =
            |row: usize| (base + row as u64 * stride as u64) / self.staging_chunk_bytes() as u64;
        let mut values = vec![0.0; count * width];
        let mut buffer = Vec::with_capacity(width);
        let mut previous = None;
        for group in order.chunk_by(|a, b| chunk(a.0) == chunk(b.0)) {
            let first = group[0].0;
            let end = group[group.len() - 1].0 + 1;
            let window = self.read_rows_reusing(matrix, first..end, Some(cancelled), previous)?;
            for duplicates in group.chunk_by(|a, b| a.0 == b.0) {
                let start = (duplicates[0].0 - first) * stride;
                buffer.clear();
                crate::codecs::decode(
                    matrix.tensor().kind,
                    &window.as_slice()[start..start + stride],
                    width,
                    &mut buffer,
                )?;
                if buffer.iter().any(|v| !v.is_finite()) {
                    return Err(Error::Malformed("nonfinite gathered row".into()));
                }
                for &(_, index) in duplicates {
                    values[index * width..(index + 1) * width].copy_from_slice(&buffer);
                }
            }
            previous = Some(window);
        }
        source_not_cancelled(Some(cancelled))?;
        Ok(GatheredRows {
            values,
            _output: output,
        })
    }
}
