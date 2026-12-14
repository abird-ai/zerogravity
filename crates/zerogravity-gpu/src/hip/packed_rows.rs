//! GGML packed weights × request-major device activations. One checked
//! lowering for a single vector or several independent input rows.
use super::raw::{check_launch, source_hash};
use crate::{
    quantization::activation::{ActivationLayout, PARAMETER_WORDS},
    resident_program::BufferRange,
};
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
use zerogravity_core::encoding::{QuantScheme, StoredTensorEncoding};
use zerogravity_core::{Error, Result};

const SOURCE: &str = concat!(
    include_str!("ordered.hip"),
    "\n",
    include_str!("packed_rows.hip")
);
const THREADS: u32 = 128;

#[cfg(all(test, feature = "qualification"))]
mod tests;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum Dot {
    Q5_0,
    Q5_1,
    Q8,
    Q4K,
    Q5K,
    Q6K,
    Tq1,
    Tq2,
}

impl Dot {
    pub(crate) fn select(client: &Client, kind: StoredTensorEncoding) -> Option<Self> {
        if !super::gfx1151_wave32(client, THREADS) {
            return None;
        }
        match kind {
            StoredTensorEncoding::Quantized(QuantScheme::Q5_0) => Some(Self::Q5_0),
            StoredTensorEncoding::Quantized(QuantScheme::Q5_1) => Some(Self::Q5_1),
            StoredTensorEncoding::Quantized(QuantScheme::Q8_0) => Some(Self::Q8),
            StoredTensorEncoding::Quantized(QuantScheme::Q4K) => Some(Self::Q4K),
            StoredTensorEncoding::Quantized(QuantScheme::Q5K) => Some(Self::Q5K),
            StoredTensorEncoding::Quantized(QuantScheme::Q6K) => Some(Self::Q6K),
            StoredTensorEncoding::Quantized(QuantScheme::Tq1_0) => Some(Self::Tq1),
            StoredTensorEncoding::Quantized(QuantScheme::Tq2_0) => Some(Self::Tq2),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Kernel {
    dot: Dot,
    columns: usize,
}

pub(crate) struct PackedRows {
    kernel: Kernel,
    grid: [u32; 2],
    shape: [u64; 2],
    handles: [Handle; 7],
}

impl PackedRows {
    #[cfg(feature = "qualification")]
    pub(crate) fn handles(&self) -> &[Handle; 7] {
        &self.handles
    }

    /// Cold views only. No lease, allocation, queue or completion authority.
    pub(crate) fn prepare(
        client: &Client,
        layout: &ActivationLayout,
        inputs: usize,
        [packed, scales, minima, parameters, codes, output, status]: [&Handle; 7],
    ) -> Result<Self> {
        layout.validate()?;
        let dot = Dot::select(client, layout.kind)
            .ok_or_else(|| Error::Unsupported("native packed dot unavailable".into()))?;
        let extent = |count: usize, stride: usize| {
            count
                .checked_mul(stride)
                .filter(|&n| n != 0 && n <= u32::MAX as usize)
                .ok_or_else(|| Error::Limit("native packed projection extent".into()))
        };
        let results = extent(inputs, layout.rows)?;
        let blocks = extent(inputs, layout.blocks)?;
        let prefix = |handle: &Handle, words: usize| -> Result<Handle> {
            let bytes = extent(words, 4)? as u64;
            let trim = handle
                .size()
                .checked_sub(handle.offset_start.unwrap_or(0))
                .and_then(|size| size.checked_sub(handle.offset_end.unwrap_or(0)))
                .and_then(|size| size.checked_sub(bytes))
                .ok_or_else(|| Error::State("short packed activation view".into()))?;
            Ok(handle.clone().offset_end(trim))
        };
        let parameters = prefix(parameters, extent(blocks, PARAMETER_WORDS)?)?;
        let codes = prefix(codes, extent(inputs, layout.columns)?)?;
        // Four prompt columns share each decoded weight fragment. Decode
        // and uneven batches keep one independent vector per workgroup.
        let columns = if inputs.is_multiple_of(4) { 4 } else { 1 };
        let grid = [layout.rows.div_ceil(THREADS as usize / 8), inputs / columns];
        let buffers = [
            (
                packed,
                extent(layout.weight_count, layout.kind.block().1 as usize)?,
                2,
            ),
            (scales, extent(layout.weight_count, 4)?, 4),
            (
                minima,
                if layout.with_bias {
                    extent(layout.weight_count, 4)?
                } else {
                    4
                },
                4,
            ),
            (&parameters, parameters.size_in_used() as usize, 4),
            (&codes, codes.size_in_used() as usize, 4),
            (output, extent(results, 4)?, 4),
            (status, extent(results, 4)?, 4),
        ];
        check_launch(client, grid, buffers)?;
        for (i, (h, _, _)) in buffers.iter().enumerate() {
            let range = BufferRange::new(h)?;
            for (other, _, _) in &buffers[..i] {
                if range.overlaps(&BufferRange::new(other)?) {
                    return Err(Error::State(
                        "overlapping packed projection operands".into(),
                    ));
                }
            }
        }
        Ok(Self {
            kernel: Kernel { dot, columns },
            grid: grid.map(|n| n as u32),
            shape: [layout.rows as u64, layout.blocks as u64],
            handles: buffers.map(|(h, _, _)| h.clone()),
        })
    }

    /// The enclosing flight retains the originals and prepares matching
    /// activation rows on this queue before any consuming projection.
    pub(crate) fn launch(&self, client: &Client) -> Result<()> {
        if client.service_id() != self.handles[0].service {
            return Err(Error::State("packed projection service changed".into()));
        }
        let mut args = KernelArguments::new();
        for (index, h) in self.handles.iter().enumerate() {
            let access = if index < 5 {
                BufferIOAttr::ReadOnly
            } else {
                BufferIOAttr::WriteOnly
            };
            args = args.with_buffer_io(h.clone().binding(), access);
        }
        client.launch(
            Box::new(self.kernel),
            CubeCount::Static(self.grid[0], self.grid[1], 1),
            args.with_info(MetadataBindingInfo::custom(self.shape.to_vec())),
        );
        Ok(())
    }
}

impl KernelMetadata for Kernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(THREADS))
            .info((*self, source_hash(SOURCE)))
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
            source: format!("#define ZG_COLUMNS {}\n{SOURCE}", self.columns),
            entrypoint_name: match self.dot {
                Dot::Q5_0 => "zg_q5_0_rows",
                Dot::Q5_1 => "zg_q5_1_rows",
                Dot::Q8 => "zg_q8_0_rows",
                Dot::Q4K => "zg_q4_k_rows",
                Dot::Q5K => "zg_q5_k_rows",
                Dot::Q6K => "zg_q6_k_rows",
                Dot::Tq1 => "zg_tq1_0_rows",
                Dot::Tq2 => "zg_tq2_0_rows",
            }
            .into(),
            lang: "hip",
        })
    }
}
