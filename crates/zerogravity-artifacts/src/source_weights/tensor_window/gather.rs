//! Bounded, authenticated row gathers in request order.
use super::*;

type RowIndex = (usize, usize); // source row, destination row
const DEVICE_BATCH_ROWS: usize = 64;

/// Sorted unique local rows of one sealed, unscaled matrix. A resident
/// projector needs only the binding and IDs, never a host weight window.
pub struct VerifiedGather<'a> {
    source: &'a VerifiedTensorSource,
    matrix: &'a VerifiedMatrix,
    rows: &'a [usize],
    ranges: &'a [Range<usize>],
    stream: &'a mut GatherStream,
    cancelled: &'a AtomicBool,
}

#[derive(Default)]
struct GatherStream {
    previous: Option<TensorWindow>,
    packed: Option<(Vec<u8>, WindowWorkspace)>,
}

impl<'a> VerifiedGather<'a> {
    pub fn source(&self) -> &VerifiedTensorSource {
        self.source
    }
    pub fn matrix(&self) -> &VerifiedMatrix {
        self.matrix
    }
    pub fn rows(&self) -> &[usize] {
        self.rows
    }
    pub fn kind(&self) -> StoredTensorEncoding {
        self.matrix.tensor().kind
    }
    pub fn columns(&self) -> usize {
        self.matrix.columns
    }

    /// Stream only: pack the exact rows under a separate transfer reservation.
    /// Each read spans the whole selected chunk group, even across batches.
    pub fn packed(self) -> Result<&'a [u8]> {
        source_not_cancelled(Some(self.cancelled))?;
        let stride = self.matrix.row_bytes;
        let bytes = self
            .rows
            .len()
            .checked_mul(stride)
            .ok_or_else(|| Error::Limit("gather packed extent".into()))?;
        let GatherStream { previous, packed } = self.stream;
        if packed
            .as_ref()
            .is_none_or(|(_, lease)| lease.bytes() < bytes)
        {
            *packed = None;
            let transfer = self.source.reserve_transfer_workspace(bytes)?;
            *packed = Some((Vec::with_capacity(bytes), transfer));
        }
        let (buffer, _) = packed.as_mut().unwrap();
        buffer.clear();
        for (&row, range) in self.rows.iter().zip(self.ranges) {
            if previous.as_ref().is_none_or(|window| {
                window.row_range() != *range || !window.matrix().same_binding(self.matrix)
            }) {
                *previous = Some(self.source.read_rows_reusing(
                    self.matrix,
                    range.clone(),
                    Some(self.cancelled),
                    previous.take(),
                )?);
            }
            let start = (row - range.start) * stride;
            let window = previous.as_ref().unwrap();
            buffer.extend_from_slice(&window.as_slice()[start..start + stride]);
        }
        Ok(buffer)
    }
}

/// A sealed GGUF table. Only unscaled matrices may reach a device projector.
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

    fn scatter(&mut self, duplicates: &[RowIndex], row: &[f32]) -> Result<()> {
        if row.iter().any(|v| !v.is_finite()) {
            return Err(Error::Malformed("nonfinite gathered row".into()));
        }
        let width = row.len();
        for &(_, index) in duplicates {
            self.values[index * width..(index + 1) * width].copy_from_slice(row);
        }
        Ok(())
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
        self.gather_lookup_with(table, count, rows, cancelled, None)
    }

    pub fn gather_lookup_with(
        &self,
        table: &VerifiedLookup,
        count: usize,
        rows: impl Iterator<Item = usize>,
        cancelled: &AtomicBool,
        projector: Option<&dyn WindowProjector>,
    ) -> Result<GatheredRows> {
        self.gather_sharded_rows_with(
            std::slice::from_ref(&table.0),
            count,
            rows,
            cancelled,
            projector,
        )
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
        self.gather_sharded_rows_with(matrices, count, rows, cancelled, None)
    }

    /// A supplied projector must decode every selected row. No CPU fallback.
    pub fn gather_sharded_rows_with(
        &self,
        matrices: &[VerifiedMatrix],
        count: usize,
        rows: impl Iterator<Item = usize>,
        cancelled: &AtomicBool,
        projector: Option<&dyn WindowProjector>,
    ) -> Result<GatheredRows> {
        let Some(first) = matrices.first() else {
            return Err(Error::Malformed("empty gather table".into()));
        };
        if projector.is_some_and(|p| !self.same_issuer(p.source())) {
            return Err(Error::State("foreign gather projector source".into()));
        }
        let width = first.columns;
        let mut total_rows = 0usize;
        for matrix in matrices {
            self.require_matrix_binding(matrix)?;
            source_not_cancelled(Some(cancelled))?;
            if matrix.columns != width {
                return Err(Error::Malformed("gather matrix width mismatch".into()));
            }
            if projector.is_some() {
                let kind = matrix.tensor().kind;
                if matrix.lookup_scale().is_some() || kind.requires_ggml_scale() {
                    return Err(Error::Unsupported("scaled device gather".into()));
                }
                if kind == StoredTensorEncoding::I64 {
                    return Err(Error::Unsupported("integer device gather".into()));
                }
            }
            total_rows = total_rows
                .checked_add(matrix.rows)
                .ok_or_else(|| Error::Limit("gather row span".into()))?;
        }
        let overflow = || Error::Limit("gather buffer size".into());
        let decoded = width.checked_mul(size_of::<f32>()).ok_or_else(overflow)?;
        let output_bytes = count.checked_mul(decoded).ok_or_else(overflow)?;
        let order_bytes = count
            .checked_mul(size_of::<RowIndex>())
            .ok_or_else(overflow)?;
        // Preserve max_gather_rows even when only one decode row fits.
        let batch_rows = if projector.is_some() {
            let available = MAX_OPERATOR_BYTES
                .saturating_sub(output_bytes)
                .saturating_sub(order_bytes);
            (available / decoded).min(count).clamp(1, DEVICE_BATCH_ROWS)
        } else {
            1
        };
        let scratch_bytes = batch_rows
            .checked_mul(decoded)
            .and_then(|bytes| bytes.checked_add(order_bytes))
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
        let mut result = GatheredRows {
            values: vec![0.0; count * width],
            _output: output,
        };
        let mut buffer = Vec::with_capacity(if projector.is_some() {
            batch_rows * width
        } else {
            0
        });
        let mut remaining = order.as_slice();
        let mut stream = GatherStream::default();
        let chunk_bytes = self.staging_chunk_bytes() as u64;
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

            let base = matrix.byte_range()?.start;
            let stride = matrix.row_bytes;
            let chunk =
                |row: usize| (base + (row - row_start) as u64 * stride as u64) / chunk_bytes;
            // Plan whole authentication groups before splitting unique rows into
            // batches. Only the CPU decoder or a streaming projector reads them.
            let same_chunk = |a: &RowIndex, b: &RowIndex| chunk(a.0) == chunk(b.0);
            let range = |group: &[RowIndex]| {
                group[0].0 - row_start..group[group.len() - 1].0 - row_start + 1
            };
            let groups = selected.chunk_by(same_chunk);
            if let Some(projector) = projector {
                let mut unique = groups.flat_map(|group| {
                    let range = range(group);
                    group
                        .chunk_by(|a, b| a.0 == b.0)
                        .map(move |duplicates| (range.clone(), duplicates))
                });
                let mut ids = [0; DEVICE_BATCH_ROWS];
                let mut ranges = [const { 0..0 }; DEVICE_BATCH_ROWS];
                let mut targets: [&[RowIndex]; DEVICE_BATCH_ROWS] = [&[]; DEVICE_BATCH_ROWS];
                loop {
                    let mut used = 0;
                    for (range, duplicates) in unique.by_ref().take(batch_rows) {
                        ids[used] = duplicates[0].0 - row_start;
                        ranges[used] = range;
                        targets[used] = duplicates;
                        used += 1;
                    }
                    if used == 0 {
                        break;
                    }
                    source_not_cancelled(Some(cancelled))?;
                    let batch = VerifiedGather {
                        source: self,
                        matrix,
                        rows: &ids[..used],
                        ranges: &ranges[..used],
                        stream: &mut stream,
                        cancelled,
                    };
                    // An incomplete write must not reuse a preceding batch's values.
                    buffer.clear();
                    buffer.resize(used * width, f32::NAN);
                    projector.gather(batch, &mut buffer, cancelled)?;
                    source_not_cancelled(Some(cancelled))?;
                    for (duplicates, row) in targets[..used].iter().zip(buffer.chunks_exact(width))
                    {
                        result.scatter(duplicates, row)?;
                    }
                }
                continue;
            }

            let kind = matrix.tensor().kind;
            let scale = matrix.lookup_scale();
            // Sorted destinations can interleave. Share only the final copy;
            // reads, authentication and one decode per unique row are private.
            let result = std::sync::Mutex::new(&mut result);
            let lanes = if selected.len() < 16 {
                1
            } else {
                groups.count() / 8
            };
            crate::ssd_extent::source_workers(
                &self.0.admission,
                lanes,
                decoded,
                |n| {
                    self.reserve_window_staging(std::iter::repeat_n(
                        self.staging_chunk_bytes() + stride,
                        n,
                    ))
                    .map(drop)
                },
                |lane, lanes| {
                    // Round partitions down to an authentication boundary. No
                    // duplicate or crossing row can be assigned to two lanes.
                    let boundary = |i: usize| {
                        let at = selected.len() * i / lanes;
                        if at == 0 || at == selected.len() {
                            return at;
                        }
                        let key = chunk(selected[at].0);
                        selected.partition_point(|r| chunk(r.0) < key)
                    };
                    let part = &selected[boundary(lane)..boundary(lane + 1)];
                    let mut previous = None;
                    let mut buffer = Vec::with_capacity(width);
                    for group in part.chunk_by(same_chunk) {
                        let first = group[0].0;
                        let window = self.read_rows_reusing(
                            matrix,
                            range(group),
                            Some(cancelled),
                            previous,
                        )?;
                        for duplicates in group.chunk_by(|a, b| a.0 == b.0) {
                            let start = (duplicates[0].0 - first) * stride;
                            let bytes = &window.as_slice()[start..start + stride];
                            decode_row(kind, bytes, width, scale, &mut buffer)?;
                            result
                                .lock()
                                .map_err(|_| Error::State("gather output poisoned".into()))?
                                .scatter(duplicates, &buffer)?;
                        }
                        previous = Some(window);
                    }
                    Ok(())
                },
            )?;
        }
        source_not_cancelled(Some(cancelled))?;
        Ok(result)
    }
}

// GGML get_rows then scale, once per unique row. Never fold the scalar
// into block factors or activation arithmetic.
fn decode_row(
    kind: StoredTensorEncoding,
    bytes: &[u8],
    width: usize,
    scale: Option<f32>,
    buffer: &mut Vec<f32>,
) -> Result<()> {
    buffer.clear();
    if let (StoredTensorEncoding::F8E4M3, Some(scale)) = (kind, scale) {
        buffer.extend(crate::codecs::scaled_e4m3fn(bytes, scale));
    } else {
        crate::codecs::decode(kind, bytes, width, buffer)?;
        if let Some(scale) = scale {
            for v in buffer {
                *v *= scale;
            }
        }
    }
    Ok(())
}
