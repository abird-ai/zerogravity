//! ProjectionContract::Source: unscaled BF16/F16 rows × native FP32 inputs.
use super::raw::{check_launch, source_hash};
use crate::resident_program::BufferRange;
use cubecl::{
    client::Client,
    prelude::{CubeCount, ElemType, KernelId, Scope},
    server::{Handle, KernelArguments, MetadataBindingInfo},
};
use cubecl_core::ir::{
    AddressType, UIntKind,
    metadata::Info,
    settings::{Dim3, ExecutionMode, KernelSettings},
};
use cubecl_server::kernel::{
    BufferIOAttr, CubeKernel, KernelDefinition, KernelMetadata, PrecompiledSource,
};
use zerogravity_core::{
    Error, Result,
    encoding::{ScalarDType, StoredTensorEncoding},
    placement::PreparedTensorLayout,
};

const SOURCE: &str = concat!(
    include_str!("ordered.hip"),
    "\n",
    include_str!("half_rows.hip")
);

/// Resident half matrices can be read directly by one lane per channel.
/// Each band interleaves eight-column runs from 32 consecutive rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HalfLayout {
    Rows,
    Bands,
}

impl HalfLayout {
    pub(crate) const CHANNELS: usize = 32;

    pub(crate) fn pack_bands(data: &[u8], columns: usize) -> Result<Vec<u8>> {
        let band = columns
            .checked_mul(2 * Self::CHANNELS)
            .ok_or_else(|| Error::Limit("half projection band extent".into()))?;
        let stride = band / Self::CHANNELS;
        if columns == 0 || !columns.is_multiple_of(32) || !data.len().is_multiple_of(band) {
            return Err(Error::State("unaligned half projection band".into()));
        }
        let mut bytes = Vec::with_capacity(data.len());
        for rows in data.chunks_exact(band) {
            for col in (0..stride).step_by(16) {
                for row in rows.chunks_exact(stride) {
                    bytes.extend_from_slice(&row[col..col + 16]);
                }
            }
        }
        Ok(bytes)
    }
}

#[derive(Clone, Copy, Debug)]
struct Kernel {
    banded: bool,
    bf16: bool,
    indexed: bool,
    batch: usize,
    height: usize,
}

impl Kernel {
    fn threads(self) -> u32 {
        if self.batch == 1 {
            self.height as u32
        } else {
            128
        }
    }
}

pub(crate) struct HalfRows {
    kernel: Kernel,
    grid: [u32; 2],
    info: Vec<u64>,
    handles: [Handle; 3],
}

impl HalfRows {
    /// Contiguous weight view, optionally selecting a matrix per input row.
    pub(crate) fn prepare(
        client: &Client,
        (kind, layout): (StoredTensorEncoding, HalfLayout),
        columns: usize,
        rows: usize,
        inputs: usize,
        [weights, activations, output]: [&Handle; 3],
        starts: &[usize],
    ) -> Result<Self> {
        let weight_rows = super::raw::weight_rows(rows, inputs, starts)?;
        let banded = layout == HalfLayout::Bands;
        if banded && (!rows.is_multiple_of(HalfLayout::CHANNELS) || !columns.is_multiple_of(32)) {
            return Err(Error::State("misaligned resident half projection".into()));
        }
        let bf16 = match kind {
            StoredTensorEncoding::Scalar(ScalarDType::Bf16) => true,
            StoredTensorEncoding::Scalar(ScalarDType::F16) => false,
            _ => return Err(Error::Unsupported("half projection weight encoding".into())),
        };
        let extent = |encoding, width, height| {
            let bytes = PreparedTensorLayout::packed_rows(encoding, width, height)?.byte_len()?;
            if bytes == 0 || bytes > u32::MAX as usize {
                return Err(Error::Limit("native half projection extent".into()));
            }
            Ok(bytes)
        };
        let floats = StoredTensorEncoding::Scalar(ScalarDType::F32);
        // One matrix per input for indexed dots. For wide dense batches,
        // each lane computes a 4 × 4 rectangle rather than a single row.
        let panel = starts.is_empty()
            && inputs >= 32
            && columns.is_multiple_of(32)
            && rows.div_ceil(64) <= client.properties().hardware.max_cube_count.1 as usize;
        let (height, batch) = if panel {
            (64, 32)
        } else if starts.is_empty() && inputs >= 4 {
            (128, 8)
        } else {
            // No cross-wave reuse for one reader. Each wave can transpose
            // its own rows and advance along K without waiting for peers.
            (32, 1)
        };
        let kernel = Kernel {
            banded,
            bf16,
            indexed: !starts.is_empty(),
            batch,
            height,
        };
        if !super::gfx1151_wave32(client, kernel.threads()) {
            return Err(Error::Unsupported(
                "native half projection unavailable".into(),
            ));
        }
        if client.properties().hardware.max_shared_memory_size < (height * 33 + batch * 32) * 4 {
            return Err(Error::Unsupported(
                "native half projection shared tile".into(),
            ));
        }
        let mut grid = [rows.div_ceil(height), inputs.div_ceil(batch)];
        if panel {
            grid.swap(0, 1);
        }
        check_launch(
            client,
            grid,
            [
                (
                    weights,
                    extent(kind, columns, weight_rows)?,
                    if banded { 16 } else { 2 },
                ),
                (activations, extent(floats, columns, inputs)?, 4),
                (output, extent(floats, rows, inputs)?, 4),
            ],
        )?;
        let w = BufferRange::new(weights)?;
        let x = BufferRange::new(activations)?;
        let y = BufferRange::new(output)?;
        if w.overlaps(&x) || w.overlaps(&y) || x.overlaps(&y) {
            return Err(Error::State("overlapping half projection operands".into()));
        }
        // Take the signed identity (-0.0) from the same f32 Sum as dot_row.
        let seed = std::iter::empty::<f32>().sum::<f32>().to_bits();
        let mut info = Vec::with_capacity(4 + starts.len());
        info.extend([columns as u64, rows as u64, u64::from(seed), inputs as u64]);
        info.extend(starts.iter().map(|&s| s as u64));
        Ok(Self {
            kernel,
            grid: grid.map(|n| n as u32),
            info,
            handles: [weights.clone(), activations.clone(), output.clone()],
        })
    }

    /// Enqueue only. The caller initializes the reads, retains the original
    /// leases through completion and checks every readback value for finiteness.
    pub(crate) fn launch(self, client: &Client) -> Result<()> {
        let [weights, activations, output] = &self.handles;
        if client.service_id() != weights.service {
            return Err(Error::State("half projection service changed".into()));
        }
        let args = KernelArguments::new()
            .with_buffer_io(weights.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(activations.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(output.clone().binding(), BufferIOAttr::WriteOnly)
            .with_info(MetadataBindingInfo::custom(self.info));
        client.launch(
            Box::new(self.kernel),
            CubeCount::Static(self.grid[0], self.grid[1], 1),
            args,
        );
        Ok(())
    }
}

impl KernelMetadata for Kernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(self.threads()))
            .info((
                self.banded,
                self.bf16,
                self.indexed,
                self.batch,
                self.height,
                const { source_hash(SOURCE) },
            ))
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for Kernel {
    fn define(&self) -> KernelDefinition {
        let settings = KernelSettings::new(
            Dim3::new_1d(self.threads()),
            ExecutionMode::Checked,
            AddressType::U32,
        );
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: format!(
                "#define ZG_BANDED {}\n#define ZG_BF16 {}\n#define ZG_INDEXED {}\n#define ZG_BATCH {}\n#define ZG_HEIGHT {}\n#define ZG_THREADS {}\n{SOURCE}",
                self.banded,
                self.bf16,
                self.indexed,
                self.batch,
                self.height,
                self.threads()
            ),
            entrypoint_name: "zg_half_rows".into(),
            lang: "hip",
        })
    }
}
