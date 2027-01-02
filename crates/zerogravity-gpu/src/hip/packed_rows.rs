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
    include_str!("packed_rows.hip"),
    "\n",
    include_str!("packed_matrix.hip")
);
const THREADS: u32 = 128;

#[cfg(all(test, feature = "qualification"))]
mod tests;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dot(QuantScheme);

impl Dot {
    pub(crate) fn select(client: &Client, kind: StoredTensorEncoding) -> Option<Self> {
        let StoredTensorEncoding::Quantized(scheme) = kind else {
            return None;
        };
        crate::quantization::ProjectionFormat::new(kind).ok()?;
        super::gfx1151_wave32(client, THREADS).then_some(Self(scheme))
    }

    fn matrix(self) -> bool {
        use QuantScheme::*;
        matches!(
            self.0,
            Q2K | Q3K
                | Q4K
                | Q5K
                | Q6K
                | Iq4Xs
                | Iq1S
                | Iq1M
                | Iq2Xxs
                | Iq2Xs
                | Iq2S
                | Iq3Xxs
                | Iq3S
        )
    }

    // StaticSource stores Q4_0 codes separately from the original half scale.
    fn stride(self) -> usize {
        match self.0 {
            QuantScheme::Q4_0 => 16,
            _ => StoredTensorEncoding::Quantized(self.0).block().1 as usize,
        }
    }

    fn table(self) -> &'static [i8] {
        use zerogravity_artifacts::codecs::{iq, low_bit};
        match self.0 {
            QuantScheme::Iq4Nl | QuantScheme::Iq4Xs => &low_bit::IQ4_LEVELS,
            QuantScheme::MxFp4 => &low_bit::FP4_LEVELS,
            _ => iq::codebook(self.0).unwrap_or_default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Kernel {
    dot: Dot,
    columns: usize,
    channels: usize,
    inputs_first: bool,
    indexed: bool,
    certify: bool,
    table_hash: u64,
}

impl Kernel {
    fn threads(self) -> u32 {
        match (self.columns, self.channels) {
            (64, 64) => 512,
            (64, _) => 256,
            _ => THREADS,
        }
    }
}

pub(crate) struct PackedRows {
    kernel: Kernel,
    grid: [u32; 2],
    shape: Vec<u64>,
    handles: [Handle; 7],
    certificate: Option<Handle>,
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
        handles: [&Handle; 7],
        certificate: Option<&Handle>,
    ) -> Result<Self> {
        Self::prepare_mapped(client, layout, inputs, handles, certificate, &[])
    }

    pub(crate) fn prepare_mapped(
        client: &Client,
        layout: &ActivationLayout,
        inputs: usize,
        [packed, scales, minima, parameters, codes, output, status]: [&Handle; 7],
        certificate: Option<&Handle>,
        starts: &[usize],
    ) -> Result<Self> {
        layout.validate()?;
        let weight_rows = super::raw::weight_rows(layout.rows, inputs, starts)?;
        let dot = Dot::select(client, layout.kind)
            .ok_or_else(|| Error::Unsupported("native packed dot unavailable".into()))?;
        let extent = |count: usize, stride: usize| {
            count
                .checked_mul(stride)
                .filter(|&n| n != 0 && n <= u32::MAX as usize)
                .ok_or_else(|| Error::Limit("native packed projection extent".into()))
        };
        if dot.0 == QuantScheme::Q4_0 && !layout.rows.is_multiple_of(8) {
            return Err(Error::Unsupported("unaligned Q4_0 reduction".into()));
        }
        let weights = extent(weight_rows, layout.weight_count / layout.rows)?;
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
        let max_grid = client.properties().hardware.max_cube_count;
        // A complete wave shares weights across four eight-lane groups.
        // Q8 streams four source blocks, K dots distribute one block's
        // groups. Indexed inputs must never broadcast another expert's row.
        use QuantScheme::*;
        let panel: usize = match dot.0 {
            Q8_0 if layout.blocks.is_multiple_of(4) => 8,
            Iq2Xxs | Iq2Xs | Iq2S | Iq3Xxs | Iq3S => 4,
            Q4K | Q5K | Iq1S | Iq1M => 2,
            _ => 0,
        };
        // Four or eight wave32 tiles share the decoded weights. Bound the
        // two weight planes, input plane, scales and up to eight sum pairs.
        let height = match dot.0 {
            Q8_0 if layout.blocks.is_multiple_of(4) && layout.rows.is_multiple_of(32) => 32,
            Q8_0 | Iq4Nl if layout.blocks.is_multiple_of(4) => 16,
            _ if dot.matrix() => 32,
            _ => 0,
        };
        let lds = client.properties().hardware.max_shared_memory_size;
        let matrix = height != 0
            && inputs.is_multiple_of(32)
            && layout.rows.is_multiple_of(height)
            && lds >= 27 * 1024;
        let (columns, lanes) = if !starts.is_empty() {
            (1, 8)
        } else if matrix {
            let wide =
                inputs.is_multiple_of(64) && lds >= 36 * 1024 && super::gfx1151_wave32(client, 256);
            (if wide { 64 } else { 32 }, THREADS as usize)
        } else if panel != 0
            && inputs.is_multiple_of(16)
            && layout.rows.div_ceil(4) <= max_grid.0 as usize
        {
            (16, 32)
        } else if dot.0 != Q8_0 && inputs.is_multiple_of(8) {
            (8, 8)
        } else if inputs.is_multiple_of(4) {
            (4, 8)
        } else if inputs.is_multiple_of(2) {
            (2, 8)
        } else {
            (1, 8)
        };
        // Use complete channel panels only. No padded or masked weight rows.
        let channels = if lanes == THREADS as usize {
            height
        } else if lanes == 32 {
            panel.min(1 << layout.rows.trailing_zeros())
        } else {
            1
        };
        let row_tiles = layout.rows.div_ceil(THREADS as usize / lanes * channels);
        let input_tiles = inputs / columns;
        let inputs_first =
            inputs > 1 && input_tiles <= max_grid.0 as usize && row_tiles <= max_grid.1 as usize;
        let grid = if inputs_first {
            [input_tiles, row_tiles]
        } else {
            [row_tiles, input_tiles]
        };
        // MXFP4 reads byte codes via memcpy. A plane can begin on an
        // odd byte after an odd number of 17-byte blocks.
        let alignment = if dot.0 == QuantScheme::MxFp4 { 1 } else { 2 };
        let buffers = [
            (packed, extent(weights, dot.stride())?, alignment),
            (scales, extent(weights, 4)?, 4),
            (
                minima,
                if layout.with_bias {
                    extent(weights, 4)?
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
        if let Some(word) = certificate {
            if client.properties().hardware.max_bindings < 9 {
                return Err(Error::Unsupported("HIP packed certificate bindings".into()));
            }
            BufferRange::check_certificate(word, buffers.map(|(h, _, _)| h))?;
        }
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
        // Hash the immutable table at binding, never in the launch loop.
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        dot.table().hash(&mut hasher);
        let mut shape = Vec::with_capacity(2 + starts.len());
        shape.extend([layout.rows as u64, layout.blocks as u64]);
        shape.extend(starts.iter().map(|&s| s as u64));
        Ok(Self {
            kernel: Kernel {
                dot,
                columns,
                channels,
                inputs_first,
                indexed: !starts.is_empty(),
                certify: certificate.is_some(),
                table_hash: hasher.finish(),
            },
            grid: grid.map(|n| n as u32),
            shape,
            handles: buffers.map(|(h, _, _)| h.clone()),
            certificate: certificate.cloned(),
        })
    }

    pub(crate) fn certifies_output(&self) -> bool {
        self.kernel.certify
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
        if let Some(word) = &self.certificate {
            args = args.with_buffer_io(word.clone().binding(), BufferIOAttr::ReadWrite);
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
        let kind = StoredTensorEncoding::Quantized(self.dot.0);
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(self.threads()))
            .info((
                kind.name(),
                self.dot.stride(),
                self.columns,
                self.channels,
                self.inputs_first,
                self.indexed,
                self.certify,
                crate::program_kernels::NONFINITE_VALUE,
                self.table_hash,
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
        use std::fmt::Write;
        let kind = StoredTensorEncoding::Quantized(self.dot.0);
        let name = kind.name();
        let stride = self.dot.stride();
        let matrix = self.columns >= 32;
        let short = matches!(self.dot.0, QuantScheme::Q8_0 | QuantScheme::Iq4Nl);
        let operation = if matrix { "matrix" } else { "rows" };
        let entry = format!("zg_{}_{operation}", name.to_ascii_lowercase());
        // Instantiate only this dot and its codec table, not every variant
        // for each compilation. No expanded weights or auxiliary binding.
        let mut source = format!(
            "#define ZG_MATRIX {}\n#define ZG_SHORT_BLOCK {}\n#define ZG_THREADS {}\n\
             #define ZG_COLUMNS {}\n#define ZG_CHANNELS {}\n#define ZG_INPUTS_FIRST {}\n\
             #define ZG_INDEXED {}\n#define ZG_CERTIFY {}\n#define ZG_NONFINITE_VALUE {}u\n{SOURCE}\n",
            u8::from(matrix),
            u8::from(short),
            self.threads(),
            self.columns,
            self.channels,
            u8::from(self.inputs_first),
            u8::from(self.indexed),
            u8::from(self.certify),
            crate::program_kernels::NONFINITE_VALUE
        );
        let table = self.dot.table();
        let words = table.as_chunks::<4>().0;
        write!(
            source,
            "__device__ __constant__ unsigned zg_table[{}] = {{",
            words.len().max(4)
        )
        .unwrap();
        for word in words {
            write!(
                source,
                "0x{:08x}u,",
                u32::from_le_bytes(word.map(i8::cast_unsigned))
            )
            .unwrap();
        }
        writeln!(source, "}};\nPACKED_ROWS({entry}, {name}, {stride})").unwrap();
        Some(PrecompiledSource {
            source,
            entrypoint_name: entry,
            lang: "hip",
        })
    }
}
