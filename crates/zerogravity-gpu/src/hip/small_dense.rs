//! Small exact FP32 tiles on the qualified native selection closure.
//! The caller owns all original operand views and completion.
use super::raw::{check_launch, source_hash};
use crate::dense::{DensePrecision, Gemm, Transpose, UnitLowerSolve};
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
use zerogravity_core::{Error, Result};

const SOURCE: &str = include_str!("small_dense.hip");

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum F32Tile {
    NtPair,
    NnPair,
    Nn,
    Tn,
}

impl F32Tile {
    fn geometry(self, batches: usize) -> Gemm {
        let (m, n, k, left, right) = match self {
            Self::NtPair => (64, 64, 128, Transpose::None, Transpose::Transposed),
            Self::NnPair => (64, 128, 128, Transpose::None, Transpose::None),
            Self::Nn => (64, 128, 64, Transpose::None, Transpose::None),
            Self::Tn => (128, 128, 64, Transpose::Transposed, Transpose::None),
        };
        Gemm {
            m,
            n,
            k,
            batches,
            left,
            right,
            precision: DensePrecision::F32,
        }
    }
    fn threads(self) -> u32 {
        if self == Self::NnPair { 128 } else { 64 }
    }
    fn pair(self) -> bool {
        matches!(self, Self::NtPair | Self::NnPair)
    }
    fn blocks(self) -> usize {
        match self {
            Self::NtPair | Self::NnPair | Self::Nn => 8,
            Self::Tn => 16,
        }
    }
    pub(crate) fn selected(self, geometry: Gemm) -> bool {
        geometry == self.geometry(geometry.batches)
            && geometry.batches.is_multiple_of(16)
            && (if self.pair() { 16 } else { 32 }..=256).contains(&geometry.batches)
    }
    /// # Safety
    /// Exact original provider traversal on the qualified native FP mode.
    /// The caller retains distinct same-service outputs, immutable reads
    /// and original flight until all epilogues and completion retire.
    pub(crate) unsafe fn enqueue(
        self,
        client: &Client,
        geometry: Gemm,
        left: &[&Handle],
        right: &Handle,
        output: &[&Handle],
    ) -> Result<()> {
        let arity = 1 + usize::from(self.pair());
        if !self.selected(geometry) || left.len() != arity || output.len() != arity {
            return Err(Error::State("ordered FP32 tile geometry".into()));
        }
        let [a, b, c] = geometry.operand_bytes()?;
        let gx = self.blocks();
        let gy = geometry.batches;
        check_launch(
            client,
            [gx, gy],
            left.iter()
                .map(|&h| (h, a, 4))
                .chain([(right, b, 4)])
                .chain(output.iter().map(|&h| (h, c, 4))),
        )?;
        let mut args = KernelArguments::new();
        for &h in left {
            args = args.with_buffer_io(h.clone().binding(), BufferIOAttr::ReadOnly);
        }
        args = args.with_buffer_io(right.clone().binding(), BufferIOAttr::ReadOnly);
        for &h in output {
            args = args.with_buffer_io(h.clone().binding(), BufferIOAttr::WriteOnly);
        }
        client.launch(
            Box::new(self),
            CubeCount::Static(gx as u32, gy as u32, 1),
            args.with_info(MetadataBindingInfo::custom(vec![gy as u64])),
        );
        Ok(())
    }
}

impl KernelMetadata for F32Tile {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(self.threads()))
            .info((*self, const { source_hash(SOURCE) }))
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl CubeKernel for F32Tile {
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
            source: SOURCE.into(),
            entrypoint_name: match self {
                Self::NtPair => "zg_f32_nt_pair",
                Self::NnPair => "zg_f32_nn_pair",
                Self::Nn => "zg_f32_nn",
                Self::Tn => "zg_f32_tn",
            }
            .into(),
            lang: "hip",
        })
    }
}
/// One packed single-panel inverse, two independent in-place RHS planes.
/// Each workgroup owns all rows of its disjoint RHS column tile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PanelPair;

impl PanelPair {
    pub(crate) fn supports(solve: UnitLowerSolve) -> bool {
        solve.order == 64 && solve.rhs_columns == 128 && matches!(solve.batches, 16 | 32 | 48)
    }

    /// # Safety
    /// The original provider produced the padded packed factor. The same
    /// flight owns both disjoint RHS planes and retains all three views.
    pub(crate) unsafe fn enqueue(
        client: &Client,
        solve: UnitLowerSolve,
        factor: &Handle,
        rhs: [&Handle; 2],
    ) -> Result<()> {
        if !Self::supports(solve) {
            return Err(Error::Unsupported(
                "ordered packed panel pair geometry".into(),
            ));
        }
        let bytes = solve.batches * solve.order * 128 * size_of::<f32>();
        let grid = [4, solve.batches];
        check_launch(
            client,
            grid,
            [(factor, bytes, 4), (rhs[0], bytes, 4), (rhs[1], bytes, 4)],
        )?;
        let mut args =
            KernelArguments::new().with_buffer_io(factor.clone().binding(), BufferIOAttr::ReadOnly);
        for h in rhs {
            args = args.with_buffer_io(h.clone().binding(), BufferIOAttr::ReadWrite);
        }
        client.launch(
            Box::new(Self),
            CubeCount::Static(grid[0] as u32, grid[1] as u32, 1),
            args.with_info(MetadataBindingInfo::custom(vec![grid[1] as u64])),
        );
        Ok(())
    }
}
impl KernelMetadata for PanelPair {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(128))
            .info(const { source_hash(SOURCE) })
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl CubeKernel for PanelPair {
    fn define(&self) -> KernelDefinition {
        let settings =
            KernelSettings::new(Dim3::new_1d(128), ExecutionMode::Checked, AddressType::U32);
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: SOURCE.into(),
            entrypoint_name: "zg_f32_panel_pair".into(),
            lang: "hip",
        })
    }
}
pub(crate) fn kernels() -> impl Iterator<Item = Box<dyn CubeKernel>> {
    [F32Tile::NtPair, F32Tile::NnPair, F32Tile::Nn, F32Tile::Tn]
        .into_iter()
        .map(|k| Box::new(k) as Box<dyn CubeKernel>)
        .chain(std::iter::once(Box::new(PanelPair) as Box<dyn CubeKernel>))
}
