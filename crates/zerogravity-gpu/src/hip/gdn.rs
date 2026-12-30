//! Ordered cached GDN on the qualified gfx1151 native compiler/device.
//! The original resident flight owns every read and write until completion.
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

const SOURCE: &str = concat!(include_str!("ordered.hip"), include_str!("gdn.hip"));

pub(crate) struct CachedGdn<const MEMBERS: usize, const COLUMNS: usize, const REGISTERS: bool>;

impl<const M: usize, const C: usize, const R: bool> KernelMetadata for CachedGdn<M, C, R> {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d((C * 8) as u32))
            .info(const { source_hash(SOURCE) })
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl<const M: usize, const C: usize, const R: bool> CubeKernel for CachedGdn<M, C, R> {
    fn define(&self) -> KernelDefinition {
        let settings = KernelSettings::new(
            Dim3::new_1d((C * 8) as u32),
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
        let mut source = format!(
            "#define ZG_MEMBERS {M}\n#define ZG_COLUMNS {C}\n#define ZG_REGISTERS {}\n",
            usize::from(R)
        );
        if M > 1 {
            use std::fmt::Write;
            source.push_str("#define ZG_EXTRA_PRIORS ");
            for member in 1..M {
                write!(source, "const float* prior{member}, ").unwrap();
            }
            source.push_str("\n#define ZG_EXTRA_CANDIDATES ");
            for member in 1..M {
                write!(source, "float* next{member}, ").unwrap();
            }
            source.push_str("\n#define ZG_EXTRA_SELECT ");
            for member in 1..M {
                write!(
                    source,
                    "case {member}: prior = prior{member}; next = next{member}; break; "
                )
                .unwrap();
            }
            source.push('\n');
        }
        source.push_str(SOURCE);
        Some(PrecompiledSource {
            source,
            entrypoint_name: "zg_gdn_cached".into(),
            lang: "hip",
        })
    }
}

impl<const M: usize, const C: usize, const R: bool> CachedGdn<M, C, R> {
    fn kernel() -> Box<dyn CubeKernel> {
        Box::new(Self)
    }

    /// # Safety
    /// Qualified native FP mode; original-flight independent immutable priors
    /// and disjoint candidates, activations and status. Only the caller commits.
    pub(crate) unsafe fn enqueue(
        client: &Client,
        heads: usize,
        prefix: usize,
        priors: &[Handle],
        candidates: &[Handle],
        [decay, key, activated, beta, query, core, status]: [&Handle; 7],
    ) -> Result<()> {
        if (M != 1 && !zerogravity_core::provider::is_decode_width(M))
            || !matches!(C, 16 | 32 | 64)
            || priors.len() != M
            || candidates.len() != M
            || heads == 0
        {
            return Err(Error::State("native cached GDN geometry".into()));
        }
        let extent = || Error::Limit("native cached GDN extent".into());
        let bytes = |words: usize| {
            words
                .checked_mul(4)
                .filter(|&n| n <= u32::MAX as usize)
                .ok_or_else(extent)
        };
        let width = heads.checked_mul(128).ok_or_else(extent)?;
        let state = bytes(width.checked_mul(128).ok_or_else(extent)?)?;
        let vector = bytes(width.checked_mul(M).ok_or_else(extent)?)?;
        let coeff = bytes(heads.checked_mul(M).ok_or_else(extent)?)?;
        let values = bytes(
            prefix
                .checked_add(width)
                .and_then(|n| n.checked_mul(M))
                .ok_or_else(extent)?,
        )?;
        let gx = heads.checked_mul(128 / C).ok_or_else(extent)?;
        check_launch(
            client,
            [gx, M],
            priors
                .iter()
                .chain(candidates)
                .map(|h| (h, state, 4))
                .chain([
                    (decay, coeff, 4),
                    (key, vector, 4),
                    (activated, values, 4),
                    (beta, coeff, 4),
                    (query, vector, 4),
                    (core, vector, 4),
                    (status, 4, 4),
                ]),
        )?;
        let ro = BufferIOAttr::ReadOnly;
        let wo = BufferIOAttr::WriteOnly;
        let mut args = KernelArguments::new();
        for h in priors {
            args = args.with_buffer_io(h.clone().binding(), ro);
        }
        for h in [decay, key, activated, beta, query] {
            args = args.with_buffer_io(h.clone().binding(), ro);
        }
        for h in candidates {
            args = args.with_buffer_io(h.clone().binding(), wo);
        }
        client.launch(
            Box::new(Self),
            CubeCount::Static(gx as u32, M as u32, 1),
            args.with_buffer_io(core.clone().binding(), wo)
                .with_buffer_io(status.clone().binding(), BufferIOAttr::ReadWrite)
                .with_info(MetadataBindingInfo::custom(vec![
                    heads as u64,
                    prefix as u64,
                ])),
        );
        Ok(())
    }
}

/// The V2 profile is admitted only on the qualified gfx1151 native owner.
type Selected<const M: usize> = CachedGdn<M, 32, false>;

pub(crate) fn kernels(max_members: usize) -> impl Iterator<Item = Box<dyn CubeKernel>> {
    zerogravity_core::provider::DECODE_WIDTHS
        .into_iter()
        .filter(move |&m| m <= max_members)
        .map(|m| -> Box<dyn CubeKernel> {
            match m {
                1 => Selected::<1>::kernel(),
                2 => Selected::<2>::kernel(),
                3 => Selected::<3>::kernel(),
                4 => Selected::<4>::kernel(),
                5 => Selected::<5>::kernel(),
                6 => Selected::<6>::kernel(),
                7 => Selected::<7>::kernel(),
                8 => Selected::<8>::kernel(),
                16 => Selected::<16>::kernel(),
                32 => Selected::<32>::kernel(),
                64 => Selected::<64>::kernel(),
                _ => unreachable!(),
            }
        })
}

/// # Safety
/// Same qualified device and original-flight contract as CachedGdn::enqueue.
pub(crate) unsafe fn enqueue_cached(
    client: &Client,
    heads: usize,
    prefix: usize,
    priors: &[Handle],
    candidates: &[Handle],
    operands: [&Handle; 7],
) -> Result<()> {
    unsafe {
        match priors.len() {
            1 => Selected::<1>::enqueue(client, heads, prefix, priors, candidates, operands),
            2 => Selected::<2>::enqueue(client, heads, prefix, priors, candidates, operands),
            3 => Selected::<3>::enqueue(client, heads, prefix, priors, candidates, operands),
            4 => Selected::<4>::enqueue(client, heads, prefix, priors, candidates, operands),
            5 => Selected::<5>::enqueue(client, heads, prefix, priors, candidates, operands),
            6 => Selected::<6>::enqueue(client, heads, prefix, priors, candidates, operands),
            7 => Selected::<7>::enqueue(client, heads, prefix, priors, candidates, operands),
            8 => Selected::<8>::enqueue(client, heads, prefix, priors, candidates, operands),
            16 => Selected::<16>::enqueue(client, heads, prefix, priors, candidates, operands),
            32 => Selected::<32>::enqueue(client, heads, prefix, priors, candidates, operands),
            64 => Selected::<64>::enqueue(client, heads, prefix, priors, candidates, operands),
            _ => Err(Error::State("native cached GDN cohort width".into())),
        }
    }
}

const F32_SOURCE: &str = concat!(
    include_str!("ordered.hip"),
    include_str!("f32_wave.hip"),
    include_str!("f32_gdn.hip")
);

/// ReferenceV1: contiguous keys per column, FP32 state and output.
struct F32Gdn {
    prompt: bool,
    key_heads: usize,
    // Contiguous value heads per Q/K head; zero selects tiled indexing.
    group_size: usize,
}

impl KernelMetadata for F32Gdn {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(Dim3::new_1d(128)).info((
            const { source_hash(F32_SOURCE) },
            self.prompt,
            self.key_heads,
            self.group_size,
            crate::program_kernels::NONFINITE_VALUE,
        ))
    }

    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for F32Gdn {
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
            source: format!(
                "#define ZG_KEY_HEADS {}u\n#define ZG_GROUP_SIZE {}u\n#define ZG_NONFINITE_VALUE {}u\n{F32_SOURCE}",
                self.key_heads,
                self.group_size,
                crate::program_kernels::NONFINITE_VALUE
            ),
            entrypoint_name: if self.prompt {
                "zg_f32_gdn_rows"
            } else {
                "zg_f32_gdn"
            }
            .into(),
            lang: "hip",
        })
    }
}

/// # Safety
/// Qualified gfx1151 Wave32. The original flight retains immutable inputs,
/// disjoint private proposal/output and initialized attempt status.
pub(crate) unsafe fn enqueue_f32(
    client: &Client,
    key_heads: usize,
    heads: usize,
    operands: [&Handle; 8],
) -> Result<()> {
    unsafe { enqueue_f32_heads(client, key_heads, heads, false, operands) }
}

/// Grouped Q/K heads serve contiguous value heads; otherwise tile Q/K modulo
/// `key_heads`. State, values, coefficients and output stay in value-head order.
///
/// # Safety
/// Same device and original-flight contract as `enqueue_f32`.
pub(crate) unsafe fn enqueue_f32_heads(
    client: &Client,
    key_heads: usize,
    heads: usize,
    grouped: bool,
    operands: [&Handle; 8],
) -> Result<()> {
    unsafe { enqueue_f32_rows(client, key_heads, heads, grouped, operands, None) }
}

pub(crate) struct Prompt<'a> {
    pub rows: usize,
    pub alternate: &'a Handle,
    pub continuation: bool,
}

/// # Safety
/// As for `enqueue_f32`. Prompt tiles must belong to one ordered flight with
/// two distinct private banks. `prior` always names the immutable root. For
/// continuation tiles `next` is also the previous tile's final state.
pub(crate) unsafe fn enqueue_f32_rows(
    client: &Client,
    key_heads: usize,
    heads: usize,
    grouped: bool,
    [prior, query, key, value, coeff, next, output, status]: [&Handle; 8],
    prompt: Option<Prompt<'_>>,
) -> Result<()> {
    if !(1..=64).contains(&heads) || key_heads == 0 || !heads.is_multiple_of(key_heads) {
        return Err(Error::State("FP32 GDN head count".into()));
    }
    use BufferIOAttr::*;
    let columns = heads * 128;
    let state = columns * 128 * 4;
    let grid = columns / 4;
    let (rows, access) = if let Some(tile) = &prompt {
        if tile.rows < 2
            || !tile.rows.is_multiple_of(2)
            || tile.rows > u32::MAX as usize / (columns * 4)
        {
            return Err(Error::State("FP32 GDN prompt rows".into()));
        }
        (
            tile.rows,
            if tile.continuation {
                ReadWrite
            } else {
                WriteOnly
            },
        )
    } else {
        (1, WriteOnly)
    };
    let vector = rows * columns * 4;
    let bindings = [
        (prior, state, ReadOnly),
        (query, rows * key_heads * 128 * 4, ReadOnly),
        (key, rows * key_heads * 128 * 4, ReadOnly),
        (value, vector, ReadOnly),
        (coeff, rows * heads * 3 * 4, ReadOnly),
        (next, state, access),
        (output, vector, WriteOnly),
        (status, 4, ReadWrite),
    ];
    check_launch(
        client,
        [grid, 1],
        bindings
            .map(|(h, n, _)| (h, n, 4))
            .into_iter()
            .chain(prompt.as_ref().map(|t| (t.alternate, state, 4))),
    )?;
    let mut args = KernelArguments::new();
    for (h, _, access) in bindings {
        args = args.with_buffer_io(h.clone().binding(), access);
    }
    if let Some(tile) = &prompt {
        args = args
            .with_buffer_io(tile.alternate.clone().binding(), WriteOnly)
            .with_info(MetadataBindingInfo::custom(vec![
                rows as u64,
                u64::from(tile.continuation),
            ]));
    }
    client.launch(
        Box::new(F32Gdn {
            prompt: prompt.is_some(),
            key_heads,
            group_size: if grouped { heads / key_heads } else { 0 },
        }),
        CubeCount::Static(grid as u32, 1, 1),
        args,
    );
    Ok(())
}

#[cfg(test)]
mod tests;
