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
}

pub(crate) struct HalfRows {
    kernel: Kernel,
    grid: [u32; 2],
    info: [u64; 3],
    handles: [Handle; 3],
}

impl HalfRows {
    /// Exact contiguous views: [rows, columns], [inputs, columns], [inputs, rows].
    pub(crate) fn prepare(
        client: &Client,
        kind: StoredTensorEncoding,
        columns: usize,
        rows: usize,
        inputs: usize,
        [weights, activations, output]: [&Handle; 3],
    ) -> Result<Self> {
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
        let grid = [rows.div_ceil(THREADS as usize), inputs];
        check_launch(
            client,
            grid,
            [
                (weights, extent(kind, columns, rows)?, 2),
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
        Ok(Self {
            kernel: Kernel { bf16 },
            grid: grid.map(|n| n as u32),
            info: [columns as u64, rows as u64, u64::from(seed)],
            handles: [weights.clone(), activations.clone(), output.clone()],
        })
    }

    /// Enqueue only. The caller initializes the reads, retains the original
    /// leases through completion and checks every readback value for finiteness.
    pub(crate) fn launch(&self, client: &Client) -> Result<()> {
        let [weights, activations, output] = &self.handles;
        if client.service_id() != weights.service {
            return Err(Error::State("half projection service changed".into()));
        }
        let args = KernelArguments::new()
            .with_buffer_io(weights.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(activations.clone().binding(), BufferIOAttr::ReadOnly)
            .with_buffer_io(output.clone().binding(), BufferIOAttr::WriteOnly)
            .with_info(MetadataBindingInfo::custom(self.info.to_vec()));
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
            .info((self.bf16, const { source_hash(SOURCE) }))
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
            source: format!("#define ZG_BF16 {}\n{SOURCE}", self.bf16),
            entrypoint_name: "zg_half_rows".into(),
            lang: "hip",
        })
    }
}
