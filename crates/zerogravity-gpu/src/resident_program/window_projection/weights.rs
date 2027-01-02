//! One immutable placement per verified source and physical model admission.
//! A directory miss is not permission to stream. Only a cold fit decision is.
use super::*;
use crate::{
    host_descriptor::StaticLayout,
    resident_leases::{ResidentLease, gguf_upload::matrix_transfer_bytes},
    resident_program::checked_sum,
};
use cubecl::server::Handle;
use futures_lite::future::block_on;
use std::collections::BTreeMap;
use zerogravity_artifacts::source_weights::{
    VerifiedParameter, WindowModel, WindowWeight, WindowWorkspace,
};
use zerogravity_core::{
    encoding::QuantScheme,
    optimization::{
        MemoryFootprint, ResidencyChoice, ResidencyCosts, ResidencyPreference,
        select_immutable_residency,
    },
};

#[derive(Default)]
pub(super) struct Weights {
    entries: BTreeMap<String, (WindowWeight, Option<Pages>)>,
    pub resident: usize,
    pub streamed: usize,
    pub streamed_experts: bool,
    _metadata: Option<[WindowWorkspace; 2]>,
}

pub(super) struct Pages {
    pub(super) half: HalfLayout,
    rows: usize,
    page_rows: usize,
    storage: Vec<Page>,
}

struct Page {
    packed: ResidentLease,
    // Packed dots always bind a separate minima plane (one dummy word if unused).
    factors: Option<[ResidentLease; 2]>,
}

impl Pages {
    fn page(&self, row: usize) -> Result<(Range<usize>, &Page)> {
        let i = row / self.page_rows;
        let first = i * self.page_rows;
        let page = self
            .storage
            .get(i)
            .filter(|_| row < self.rows)
            .ok_or_else(|| Error::State("resident row outside weight".into()))?;
        Ok((first..(first + self.page_rows).min(self.rows), page))
    }

    pub(super) fn packed(&self, row: usize) -> Result<(Range<usize>, &ResidentLease)> {
        let (range, page) = self.page(row)?;
        Ok((range, &page.packed))
    }

    /// Bind exact kernel views but submit the original lease identities.
    pub(super) fn bind(
        &self,
        rows: Range<usize>,
        accesses: &mut Vec<(ResidentLease, DeviceAccess)>,
    ) -> Result<(Handle, Option<[Handle; 2]>)> {
        let (span, page) = self.page(rows.start)?;
        if rows.is_empty() || rows.end > span.end {
            return Err(Error::State("projection crosses resident page".into()));
        }
        if self.half == HalfLayout::Bands
            && (!rows.start.is_multiple_of(HalfLayout::CHANNELS)
                || !rows.end.is_multiple_of(HalfLayout::CHANNELS))
        {
            return Err(Error::State("partial resident half band".into()));
        }
        let mut view = |lease: &ResidentLease| {
            accesses.push((lease.clone(), DeviceAccess::Read));
            let stride = lease.bytes() / span.len();
            lease.view((rows.start - span.start) * stride, rows.len() * stride)
        };
        let weight = view(&page.packed)?;
        let factors = match &page.factors {
            Some([s, b]) => {
                let scale = view(s)?;
                let bias = if b.bytes() == 4 {
                    accesses.push((b.clone(), DeviceAccess::Read));
                    b.handle()
                } else {
                    view(b)?
                };
                Some([scale, bias])
            }
            None => None,
        };
        Ok((weight, factors))
    }
}

enum Binding {
    Matrix(VerifiedMatrix),
    Vector(VerifiedParameter),
}

// Physical bytes per row. A zero minimum stride on a packed dot needs a
// single dummy per page, not per row. Raw tables keep in-block scales.
struct Layout {
    half: HalfLayout,
    binding: Binding,
    packed: usize,
    scales: usize,
    minima: usize,
    page_rows: usize,
    rows: usize,
}

impl Layout {
    fn new(
        source: &VerifiedTensorSource,
        name: &str,
        role: WindowWeight,
        limit: usize,
    ) -> Result<Self> {
        let info = source.tensor_info(name)?;
        let axes = if source.gguf_architecture().is_some() {
            MatrixAxes::InputOutput
        } else {
            MatrixAxes::OutputInput
        };
        let binding = match role {
            WindowWeight::Vector => Binding::Vector(source.parameter(name)?),
            WindowWeight::Experts => Binding::Matrix(source.expert_rows(name)?),
            WindowWeight::Projection | WindowWeight::Lookup => {
                Binding::Matrix(source.matrix(name, axes)?)
            }
        };
        let (rows, columns) = match &binding {
            Binding::Vector(v) => (1, v.elements()),
            Binding::Matrix(m) => (m.rows(), m.columns()),
        };
        let unit = if role == WindowWeight::Experts {
            info.shape[1] as usize
        } else {
            1
        };
        let stride = usize::try_from(info.kind.byte_len(columns as u64)?)
            .map_err(|_| Error::Limit("resident weight stride".into()))?;
        let mut layout = Self {
            half: HalfLayout::Rows,
            binding,
            packed: stride,
            scales: 0,
            minima: 0,
            rows,
            page_rows: 0,
        };
        let mut align = 1;
        if role != WindowWeight::Lookup && matches!(info.kind, StoredTensorEncoding::Quantized(_)) {
            let n = if info.kind == StoredTensorEncoding::Quantized(QuantScheme::Q4_0) {
                8
            } else {
                1
            };
            let [packed, scales, minima] = StaticLayout::page_bytes(info.kind, columns, n, true)?;
            layout.packed = packed.expect("packed projection") / n;
            layout.scales = scales.expect("packed scales") / n;
            layout.minima = minima.unwrap_or(0) / n;
            align = n;
            if !rows.is_multiple_of(n) || (role == WindowWeight::Experts && !unit.is_multiple_of(n))
            {
                return Err(Error::Unsupported("unaligned packed resident rows".into()));
            }
        }
        // Bound byte and element offsets independently. Keep expert planes
        // together for a single gate/up/down flight, even for split files.
        let max = (limit / stride.max(layout.scales)).min(u32::MAX as usize / columns);
        // Lookup bytes and streamed operands always keep source order. Align
        // bands to the smallest source, transfer, page and expert boundaries.
        if matches!(role, WindowWeight::Projection | WindowWeight::Experts)
            && matches!(
                info.kind,
                StoredTensorEncoding::Scalar(ScalarDType::Bf16 | ScalarDType::F16)
            )
            && rows.is_multiple_of(HalfLayout::CHANNELS)
            && columns.is_multiple_of(32)
            && (role != WindowWeight::Experts || unit.is_multiple_of(HalfLayout::CHANNELS))
            && max >= HalfLayout::CHANNELS
            && source
                .projection_tile_bytes()
                .min(matrix_transfer_bytes(source))
                / stride
                >= HalfLayout::CHANNELS
        {
            layout.half = HalfLayout::Bands;
            align = HalfLayout::CHANNELS;
        }
        // A plane larger than one page is tiled by the standalone projector.
        if unit <= max {
            align = align.max(unit);
        }
        layout.page_rows = (max / align * align).min(rows);
        if layout.page_rows == 0 {
            return Err(Error::Limit("resident weight page geometry".into()));
        }
        Ok(layout)
    }

    fn bytes(&self, rows: usize) -> Result<usize> {
        let extra = if self.scales != 0 && self.minima == 0 {
            4 * rows.div_ceil(self.page_rows)
        } else {
            0
        };
        checked_sum([self.packed, self.scales, self.minima])?
            .checked_mul(rows)
            .and_then(|n| n.checked_add(extra))
            .ok_or_else(|| Error::Limit("resident weight bytes".into()))
    }
}

impl Weights {
    pub(super) fn prepare(
        projector: &HipWindowProjector,
        model: &impl WindowModel,
        probe: impl FnOnce(&HipWindowProjector) -> Result<usize>,
        cancelled: &AtomicBool,
    ) -> Result<Self> {
        let source = &projector.source;
        let capacity = projector.service.remaining_capacity()?;
        let page_limit = projector
            .service
            .client()
            .properties()
            .memory
            .max_page_size
            .min(1 << 30) as usize;
        let names = source.tensor_names();
        // Cold inventory plus retained tree nodes and keys. Lease and
        // compiler metadata use the runtime grant.
        let count = source.tensor_names().count();
        let metadata = checked_sum(names.map(|s| 512 + s.len()))?;
        let directory = source.reserve_backend_workspace(metadata)?;
        let mut weights = Self::default();
        let mut inventory = Vec::with_capacity(count);
        model.visit_weights(&mut |name, role| {
            active(cancelled)?;
            let info = source.tensor_info(name)?;
            if weights
                .entries
                .insert(name.to_owned(), (role, None))
                .is_some()
            {
                return Err(Error::State("duplicate window weight".into()));
            }
            let layout = Layout::new(source, name, role, page_limit)?;
            // Dense operands first, then whole expert stacks, then sparse tables.
            let priority = match role {
                WindowWeight::Vector | WindowWeight::Projection => 0,
                WindowWeight::Experts => 1,
                WindowWeight::Lookup => 2,
            };
            inventory.push((priority, info, layout));
            Ok(())
        })?;
        // Include the page directory in the host peak while probing every
        // private bank. The probe retires before any persistent device upload.
        let pages = checked_sum(
            inventory
                .iter()
                .map(|(_, _, l)| l.rows.div_ceil(l.page_rows)),
        )?;
        let bytes = pages
            .checked_mul(size_of::<Page>())
            .ok_or_else(|| Error::Limit("HIP weight directory".into()))?;
        weights._metadata = Some([directory, source.reserve_backend_workspace(bytes)?]);
        let protected = probe(projector)?;
        inventory
            .sort_unstable_by_key(|(priority, info, _)| (*priority, info.byte_len, &info.name));
        for (_, info, layout) in inventory {
            active(cancelled)?;
            let need = layout.bytes(layout.rows)?;
            let held = checked_sum([protected, weights.resident])?;
            if !fits(held, need, capacity)? {
                weights.streamed = checked_sum([weights.streamed, info.byte_len as usize])?;
                weights.streamed_experts |= weights.entries[&info.name].0 == WindowWeight::Experts;
                continue;
            }
            let pages = projector.upload_weight(&layout, cancelled)?;
            weights
                .entries
                .get_mut(&info.name)
                .expect("planned weight")
                .1 = Some(pages);
            weights.resident = checked_sum([weights.resident, need])?;
        }
        if weights.resident != projector.service.resident_bytes()? {
            return Err(Error::State(
                "HIP weight placement and live bytes differ".into(),
            ));
        }
        active(cancelled)?;
        Ok(weights)
    }

    fn entry(&self, name: &str, role: WindowWeight) -> Result<Option<&Pages>> {
        let (_, pages) = self
            .entries
            .get(name)
            .filter(|(planned, _)| *planned == role)
            .ok_or_else(|| Error::State(format!("unplanned HIP weight: {name}")))?;
        Ok(pages.as_ref())
    }

    pub(super) fn lookup(
        &self,
        source: &VerifiedTensorSource,
        matrix: &VerifiedMatrix,
    ) -> Result<Option<&Pages>> {
        self.matrix_entry(source, matrix, WindowWeight::Lookup)
    }

    pub(super) fn projection(
        &self,
        source: &VerifiedTensorSource,
        matrix: &VerifiedMatrix,
    ) -> Result<Option<&Pages>> {
        let tensor = matrix.tensor();
        let role = if tensor.shape.len() == 3 {
            WindowWeight::Experts
        } else {
            WindowWeight::Projection
        };
        self.matrix_entry(source, matrix, role)
    }

    fn matrix_entry(
        &self,
        source: &VerifiedTensorSource,
        matrix: &VerifiedMatrix,
        role: WindowWeight,
    ) -> Result<Option<&Pages>> {
        let pages = self.entry(&matrix.tensor().name, role)?;
        if pages.is_some() {
            source.require_current_matrix(matrix)?;
        } else {
            // Streamed reads verify the held descriptor, even after a rename.
            source.require_matrix_binding(matrix)?;
        }
        Ok(pages)
    }

    pub(super) fn vector(
        &self,
        source: &VerifiedTensorSource,
        weight: &VerifiedParameter,
    ) -> Result<Option<&Pages>> {
        let pages = self.entry(&weight.tensor().name, WindowWeight::Vector)?;
        if pages.is_some() {
            source.require_current_parameter(weight)?;
        }
        Ok(pages)
    }
}

// Host metadata and staging are separately admitted on the verified issuer.
fn fits(held: usize, need: usize, capacity: usize) -> Result<bool> {
    let device = |bytes: usize| MemoryFootprint {
        host_bytes: 0,
        device_bytes: bytes as u64,
    };
    Ok(select_immutable_residency(
        ResidencyCosts {
            streamed: device(held),
            resident: Some(device(checked_sum([held, need])?)),
        },
        device(capacity),
        ResidencyPreference::Auto,
    )? == ResidencyChoice::Resident)
}

impl HipWindowProjector {
    fn upload_weight(&self, layout: &Layout, cancelled: &AtomicBool) -> Result<Pages> {
        let source = &self.source;
        let count = layout.rows.div_ceil(layout.page_rows);
        let mut storage = Vec::with_capacity(count);
        for first in (0..layout.rows).step_by(layout.page_rows) {
            let end = (first + layout.page_rows).min(layout.rows);
            let n = end - first;
            let bytes = layout.bytes(n)?;
            let request = AllocationRequest {
                kind: AllocationClass::ImmutableWeights,
                bytes: bytes as u64,
            };
            let page = block_on(self.with_slot(&[request], bytes, Some(cancelled), async {
                use BufferRole::ImmutableWeights;
                let matrix = match &layout.binding {
                    Binding::Matrix(matrix) => matrix,
                    Binding::Vector(parameter) => {
                        let window = source.read_complete_parameter(parameter, Some(cancelled))?;
                        let host = self.staging(bytes)?;
                        let mut init = self.initialize(0, &host)?;
                        let packed = init.upload_bytes(window.as_slice(), ImmutableWeights)?;
                        self.settle(init, std::iter::once(&packed)).await?;
                        source.require_current_parameter(parameter)?;
                        return Ok(Page {
                            packed,
                            factors: None,
                        });
                    }
                };
                let mut init = self.service.begin_initialization(0)?;
                let packed = init.allocate_weight(layout.packed * n)?;
                let factors = if layout.scales != 0 {
                    let scales = init.allocate_weight(layout.scales * n)?;
                    let minima = if layout.minima == 0 {
                        init.upload_zeroed(4, ImmutableWeights)?
                    } else {
                        init.allocate_weight(layout.minima * n)?
                    };
                    Some([scales, minima])
                } else {
                    None
                };
                let handles = std::iter::once(&packed)
                    .chain(factors.iter().flatten())
                    .map(ResidentLease::handle)
                    .collect::<Vec<_>>();
                self.service
                    .client()
                    .sync_buffers(&handles)
                    .await
                    .map_err(|e| Error::State(format!("HIP immutable allocation: {e}")))?;
                let planes = [
                    Some(&packed),
                    factors.as_ref().map(|f| &f[0]),
                    factors
                        .as_ref()
                        .filter(|_| layout.minima != 0)
                        .map(|f| &f[1]),
                ];
                if let Err(error) = init
                    .upload_matrix_rows(
                        source,
                        matrix,
                        first..end,
                        planes,
                        layout.half,
                        Some(cancelled),
                    )
                    .await
                {
                    if !init.gguf_transfer_pending() {
                        drop(init.complete_sync().await?);
                    }
                    return Err(error);
                }
                drop(init.complete_sync().await?);
                Ok(Page { packed, factors })
            }))?;
            storage.push(page);
        }
        Ok(Pages {
            half: layout.half,
            rows: layout.rows,
            page_rows: layout.page_rows,
            storage,
        })
    }
}
