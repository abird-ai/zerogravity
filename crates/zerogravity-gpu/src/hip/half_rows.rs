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
const THREADS: u32 = 128;

#[derive(Clone, Copy, Debug)]
struct Kernel {
    bf16: bool,
    indexed: bool,
    batch: usize,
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
        kind: StoredTensorEncoding,
        columns: usize,
        rows: usize,
        inputs: usize,
        [weights, activations, output]: [&Handle; 3],
        starts: &[usize],
    ) -> Result<Self> {
        let weight_rows = super::raw::weight_rows(rows, inputs, starts)?;
        let bf16 = match kind {
            StoredTensorEncoding::Scalar(ScalarDType::Bf16) => true,
            StoredTensorEncoding::Scalar(ScalarDType::F16) => false,
            _ => return Err(Error::Unsupported("half projection weight encoding".into())),
        };
        if !super::gfx1151_wave32(client, THREADS) {
            return Err(Error::Unsupported(
                "native half projection unavailable".into(),
            ));
        }
        let extent = |encoding, width, height| {
            let bytes = PreparedTensorLayout::packed_rows(encoding, width, height)?.byte_len()?;
            if bytes == 0 || bytes > u32::MAX as usize {
                return Err(Error::Limit("native half projection extent".into()));
            }
            Ok(bytes)
        };
        let floats = StoredTensorEncoding::Scalar(ScalarDType::F32);
        // Indexed inputs need not address the same matrix.
        let batch = if starts.is_empty() && inputs >= 4 {
            8
        } else {
            1
        };
        if client.properties().hardware.max_shared_memory_size < (128 * 33 + batch * 32) * 4 {
            return Err(Error::Unsupported(
                "native half projection shared tile".into(),
            ));
        }
        let grid = [rows.div_ceil(THREADS as usize), inputs.div_ceil(batch)];
        check_launch(
            client,
            grid,
            [
                (weights, extent(kind, columns, weight_rows)?, 2),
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
            kernel: Kernel {
                bf16,
                indexed: !starts.is_empty(),
                batch,
            },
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
            .cube_dim(Dim3::new_1d(THREADS))
            .info((
                self.bf16,
                self.indexed,
                self.batch,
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
            Dim3::new_1d(THREADS),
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
                "#define ZG_BF16 {}\n#define ZG_INDEXED {}\n#define ZG_BATCH {}\n{SOURCE}",
                self.bf16, self.indexed, self.batch
            ),
            entrypoint_name: "zg_half_rows".into(),
            lang: "hip",
        })
    }
}
