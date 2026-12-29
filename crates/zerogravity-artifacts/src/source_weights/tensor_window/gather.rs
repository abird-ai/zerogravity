//! Bounded, authenticated row gathers in request order.
use super::*;

type RowIndex = (usize, usize); // source row, destination row

/// A sealed GGUF table. The underlying matrix never escapes as a bare
/// projection, parameter, or transfer window.
pub struct VerifiedLookup(VerifiedMatrix);

impl VerifiedLookup {
    pub fn columns(&self) -> usize {
        self.0.columns()
    }
    pub fn rows(&self) -> usize {
        self.0.rows()
    }
    pub fn max_gather_rows(&self) -> usize {
        self.0.max_gather_rows()
    }
    pub fn has_scale(&self) -> bool {
        self.0.lookup_scale().is_some()
    }
}

impl VerifiedMatrix {
    /// Request rows (including duplicates) fitting the operator envelope.
    /// Live host capacity and authenticated staging are still checked at use.
    pub fn max_gather_rows(&self) -> usize {
        let decoded = self.columns.saturating_mul(size_of::<f32>());
        // One reusable decode row, then output and permutation per request.
        MAX_OPERATOR_BYTES.saturating_sub(decoded) / decoded.saturating_add(size_of::<RowIndex>())
    }

    fn lookup_scale(&self) -> Option<f32> {
        self.owner
            .scales
            .lookup
            .as_ref()
            .filter(|s| Arc::ptr_eq(&s.weight, &self.location))
            .map(|s| s.value)
    }
}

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
    /// Bind the original matrix and any declared same-family scalar together.
    pub fn gguf_lookup(&self, name: &str) -> Result<VerifiedLookup> {
        if !self.0.scales.is_lookup(name) {
            self.require_unscaled(name)?;
        }
        self.matrix_inner(name, MatrixAxes::InputOutput)
            .map(VerifiedLookup)
    }

    pub fn gather_lookup(
        &self,
        table: &VerifiedLookup,
        count: usize,
        rows: impl Iterator<Item = usize>,
        cancelled: &AtomicBool,
    ) -> Result<GatheredRows> {
        self.gather_rows(&table.0, count, rows, cancelled)
    }

    /// Sort the private permutation, not the result. Rows starting in one
    /// authentication chunk share a single read including any crossing row.
    pub fn gather_rows(
        &self,
        matrix: &VerifiedMatrix,
        count: usize,
        rows: impl Iterator<Item = usize>,
        cancelled: &AtomicBool,
    ) -> Result<GatheredRows> {
        self.gather_sharded_rows(std::slice::from_ref(matrix), count, rows, cancelled)
    }

    /// Global row IDs span equal-width matrices in caller-supplied shard order.
    /// Each member contributes its actual row count and retains its own encoding.
    pub fn gather_sharded_rows(
        &self,
        matrices: &[VerifiedMatrix],
        count: usize,
        rows: impl Iterator<Item = usize>,
        cancelled: &AtomicBool,
    ) -> Result<GatheredRows> {
        let Some(first) = matrices.first() else {
            return Err(Error::Malformed("empty gather table".into()));
        };
        let width = first.columns;
        let mut total_rows = 0usize;
        for matrix in matrices {
            self.require_matrix_binding(matrix)?;
            source_not_cancelled(Some(cancelled))?;
            if matrix.columns != width {
                return Err(Error::Malformed("gather matrix width mismatch".into()));
            }
            total_rows = total_rows
                .checked_add(matrix.rows)
                .ok_or_else(|| Error::Limit("gather row span".into()))?;
        }
        let overflow = || Error::Limit("gather buffer size".into());
        let decoded = width.checked_mul(size_of::<f32>()).ok_or_else(overflow)?;
        let output_bytes = count.checked_mul(decoded).ok_or_else(overflow)?;
        let scratch_bytes = count
            .checked_mul(size_of::<RowIndex>())
            .and_then(|n| n.checked_add(decoded))
            .ok_or_else(overflow)?;
        let (output, _scratch) =
            self.reserve_operator_buffers_split(output_bytes, scratch_bytes)?;
        let mut order = Vec::<RowIndex>::with_capacity(count);
        for row in rows {
            if row >= total_rows || order.len() == count {
                return Err(Error::Malformed("gather row or count".into()));
            }
            order.push((row, order.len()));
        }
        if order.len() != count {
            return Err(Error::Malformed("short gather".into()));
        }
        order.sort_unstable();
        let mut values = vec![0.0; count * width];
        let mut buffer = Vec::with_capacity(width);
        let mut previous = None;
        let chunk_bytes = self.staging_chunk_bytes() as u64;
        let mut remaining = order.as_slice();
        let mut row_end = 0;
        for matrix in matrices {
            if remaining.is_empty() {
                break;
            }
            let row_start = row_end;
            row_end += matrix.rows; // Prefix sums checked before admission.
            if remaining[0].0 >= row_end {
                continue;
            }
            let split = if row_end == total_rows {
                remaining.len()
            } else {
                remaining.partition_point(|&(row, _)| row < row_end)
            };
            let (selected, rest) = remaining.split_at(split);
            remaining = rest;

            // Only chunk addresses and read ranges need matrix-local rows.
            let kind = matrix.tensor().kind;
            let scale = matrix.lookup_scale();
            let base = matrix.byte_range()?.start;
            let stride = matrix.row_bytes;
            let chunk =
                |row: usize| (base + (row - row_start) as u64 * stride as u64) / chunk_bytes;
            for group in selected.chunk_by(|a, b| chunk(a.0) == chunk(b.0)) {
                let first = group[0].0;
                let end = group[group.len() - 1].0 + 1;
                let local = first - row_start..end - row_start;
                let window = self.read_rows_reusing(matrix, local, Some(cancelled), previous)?;
                for duplicates in group.chunk_by(|a, b| a.0 == b.0) {
                    let start = (duplicates[0].0 - first) * stride;
                    buffer.clear();
                    let bytes = &window.as_slice()[start..start + stride];
                    // GGML get_rows then scale, once per unique row. Never fold
                    // the scalar into block factors or activation arithmetic.
                    if let (StoredTensorEncoding::F8E4M3, Some(scale)) = (kind, scale) {
                        buffer.extend(crate::codecs::scaled_e4m3fn(bytes, scale));
                    } else {
                        crate::codecs::decode(kind, bytes, width, &mut buffer)?;
                        if let Some(scale) = scale {
                            for v in &mut buffer {
                                *v *= scale;
                            }
                        }
                    }
                    if buffer.iter().any(|v| !v.is_finite()) {
                        return Err(Error::Malformed("nonfinite gathered row".into()));
                    }
                    for &(_, index) in duplicates {
                        values[index * width..(index + 1) * width].copy_from_slice(&buffer);
                    }
                }
                previous = Some(window);
            }
        }
        source_not_cancelled(Some(cancelled))?;
        Ok(GatheredRows {
            values,
            _output: output,
        })
    }
}
