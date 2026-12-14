//! Ordered row reductions using the admitted native FP32 mode.
use super::raw::{check_launch, source_hash};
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

const SOURCE: &str = concat!(
    include_str!("ordered.hip"),
    include_str!("f32_inverse.hip"),
    include_str!("ordered_rows.hip")
);

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(crate) enum OrderedRows {
    Qkv,
    AttentionQk,
    Rms,
    ResidualRms,
    RmsPacked,
    ResidualRmsPacked,
    GatedRmsPacked,
}

impl KernelMetadata for OrderedRows {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(128))
            .info((*self, const { source_hash(SOURCE) }))
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl CubeKernel for OrderedRows {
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
            entrypoint_name: match self {
                Self::Qkv => "zg_gdn_qkv",
                Self::AttentionQk => "zg_attention_qk",
                Self::Rms => "zg_rms_direct",
                Self::ResidualRms => "zg_rms_residual",
                Self::RmsPacked => "zg_rms_direct_packed",
                Self::ResidualRmsPacked => "zg_rms_residual_packed",
                Self::GatedRmsPacked => "zg_gated_rms_packed",
            }
            .into(),
            lang: "hip",
        })
    }
}

impl OrderedRows {
    fn enqueue(
        self,
        client: &Client,
        gx: usize,
        bindings: &[(&Handle, usize, BufferIOAttr)],
        status: &Handle,
        info: &[usize],
    ) -> Result<()> {
        if gx == 0 || gx > u32::MAX as usize {
            return Err(Error::Limit("native ordered row extent".into()));
        }
        check_launch(
            client,
            [gx, 1],
            bindings
                .iter()
                .map(|&(h, n, _)| (h, n * 4, 4))
                .chain([(status, 4, 4)]),
        )?;
        let mut args = KernelArguments::new();
        for &(h, _, access) in bindings {
            args = args.with_buffer_io(h.clone().binding(), access);
        }
        client.launch(
            Box::new(self),
            CubeCount::Static(gx as u32, 1, 1),
            args.with_buffer_io(status.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(MetadataBindingInfo::custom(
                    info.iter().map(|&n| n as u64).collect(),
                )),
        );
        Ok(())
    }

    /// # Safety
    /// The qualified native FP mode, checked source geometry and disjoint
    /// immutable inputs and private output views of the original flight.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn qkv(
        client: &Client,
        rows: usize,
        keys: usize,
        heads: usize,
        batches: usize,
        inputs: [&Handle; 4],
        outputs: [&Handle; 7],
        status: &Handle,
    ) -> Result<()> {
        if !(1..=64).contains(&rows)
            || !(1..=16).contains(&keys)
            || !(1..=48).contains(&heads)
            || !heads.is_multiple_of(keys)
            || batches == 0
            || batches > zerogravity_core::provider::MAX_COHORT_MEMBERS * 48
            || !batches.is_multiple_of(heads)
            || (batches / heads != 1
                && !zerogravity_core::provider::is_cohort_width(batches / heads))
        {
            return Err(Error::State("native QKV geometry".into()));
        }
        let n = batches * 64 * 128;
        let ro = BufferIOAttr::ReadOnly;
        let wo = BufferIOAttr::WriteOnly;
        let [q, k, kb, v, kr, qd, kd] = outputs;
        Self::Qkv.enqueue(
            client,
            batches * 16,
            &[
                (
                    inputs[0],
                    rows * (batches / heads) * (2 * keys + heads) * 128,
                    ro,
                ),
                (inputs[1], rows * batches, ro),
                (inputs[2], batches * 64, ro),
                (inputs[3], batches * 64, ro),
                (q, n, wo),
                (k, n, wo),
                (kb, n, wo),
                (v, n, wo),
                (kr, n, wo),
                (qd, n, wo),
                (kd, n, wo),
            ],
            status,
            &[rows, keys, heads, batches],
        )
    }

    /// # Safety
    /// Qualified native FP mode, original packed activation and immutable
    /// gamma/trig inputs, distinct output/status views retained by the flight.
    pub(crate) unsafe fn attention_qk(
        client: &Client,
        rows: usize,
        heads: [usize; 2],
        trig_rows: usize,
        [packed, gamma_q, gamma_k, trig, zero]: [&Handle; 5],
        [query, key, gate]: [&Handle; 3],
        status: &Handle,
    ) -> Result<()> {
        let [qh, kh] = heads;
        if !(1..=zerogravity_core::provider::MAX_COHORT_MEMBERS * 64).contains(&rows)
            || !(1..=24).contains(&qh)
            || !(1..=4).contains(&kh)
            || !qh.is_multiple_of(kh)
            || trig_rows == 0
            || !rows.is_multiple_of(trig_rows)
        {
            return Err(Error::State("native attention QK geometry".into()));
        }
        let ro = BufferIOAttr::ReadOnly;
        let wo = BufferIOAttr::WriteOnly;
        Self::AttentionQk.enqueue(
            client,
            (rows * (qh + kh)).div_ceil(4),
            &[
                (packed, rows * 2 * (qh + kh) * 256, ro),
                (gamma_q, 256, ro),
                (gamma_k, 256, ro),
                (trig, trig_rows * 64, ro),
                (zero, 1, ro),
                (query, rows * qh * 256, wo),
                (key, rows * kh * 256, wo),
                (gate, rows * qh * 256, wo),
            ],
            status,
            &[rows, qh, kh, trig_rows],
        )
    }

    /// # Safety
    /// Same flight and numerical contract as qkv. Only the checked RMS
    /// region can bind the independent residual and output owners.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn rms(
        client: &Client,
        width: usize,
        groups: usize,
        mode: u32,
        input: &Handle,
        residual: Option<(&Handle, &Handle)>,
        zero: &Handle,
        gamma: &Handle,
        output: &Handle,
        packed: Option<&Handle>,
        status: &Handle,
    ) -> Result<()> {
        if width == 0
            || width > 5120
            || !width.is_multiple_of(32)
            || mode > 3
            || (packed.is_some() && mode == 3)
        {
            return Err(Error::State("native RMS geometry".into()));
        }
        let n = width
            .checked_mul(groups)
            .filter(|&n| n <= u32::MAX as usize / 4)
            .ok_or_else(|| Error::Limit("native RMS extent".into()))?;
        let gamma_words = if mode == 0 { 1 } else { width };
        let gx = if width <= 512 {
            groups.div_ceil(4)
        } else {
            groups
        };
        let ro = BufferIOAttr::ReadOnly;
        let wo = BufferIOAttr::WriteOnly;
        let info = [width, groups, mode as usize];
        let omit = usize::from(packed.is_none());
        let compact = (packed.unwrap_or(output), n / 2, wo);
        if let Some((prior, r)) = residual {
            let bindings = [
                (input, n, ro),
                (prior, n, ro),
                (r, n, BufferIOAttr::ReadWrite),
                (zero, 1, ro),
                (gamma, gamma_words, ro),
                (output, n, wo),
                compact,
            ];
            let kind = if packed.is_some() {
                Self::ResidualRmsPacked
            } else {
                Self::ResidualRms
            };
            kind.enqueue(
                client,
                gx,
                &bindings[..bindings.len() - omit],
                status,
                &info,
            )
        } else {
            let bindings = [
                (input, n, ro),
                (zero, 1, ro),
                (gamma, gamma_words, ro),
                (output, n, wo),
                compact,
            ];
            let kind = if packed.is_some() {
                Self::RmsPacked
            } else {
                Self::Rms
            };
            kind.enqueue(
                client,
                gx,
                &bindings[..bindings.len() - omit],
                status,
                &info,
            )
        }
    }

    /// # Safety
    /// Same native FP mode and original flight. The immutable SiLU table
    /// has the admitted source identity; no private state is bound here.
    pub(crate) unsafe fn gated_rms_packed(
        client: &Client,
        groups: usize,
        bf16_gamma: bool,
        [input, gate, gamma, table, zero]: [&Handle; 5],
        [output, packed]: [&Handle; 2],
        status: &Handle,
    ) -> Result<()> {
        let n = groups
            .checked_mul(128)
            .filter(|&n| n > 0 && n <= u32::MAX as usize / 4)
            .ok_or_else(|| Error::Limit("gated RMS extent".into()))?;
        use crate::resident_program::BufferRange;
        let mut ranges = Vec::with_capacity(8);
        for h in [input, gate, gamma, table, zero, output, packed, status] {
            let r = BufferRange::new(h)?;
            if ranges.iter().any(|other: &BufferRange| other.overlaps(&r)) {
                return Err(Error::State("gated RMS distinct views".into()));
            }
            ranges.push(r);
        }
        let ro = BufferIOAttr::ReadOnly;
        let wo = BufferIOAttr::WriteOnly;
        Self::GatedRmsPacked.enqueue(
            client,
            groups.div_ceil(4),
            &[
                (input, n, ro),
                (gate, n, ro),
                (gamma, 128, ro),
                (table, 65536, ro),
                (zero, 1, ro),
                (output, n, wo),
                (packed, n / 2, wo),
            ],
            status,
            &[groups, usize::from(bf16_gamma)],
        )
    }
}
