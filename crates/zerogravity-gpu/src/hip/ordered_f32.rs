//! Ordered ReferenceV1 producers on Linux gfx1151 Wave32.
use super::raw::{check_launch, source_hash};
use crate::program_kernels::{NONFINITE_VALUE, OUTSIDE_INTERVAL};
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

const SOURCE: &str = concat!(include_str!("ordered.hip"), include_str!("ordered_f32.hip"));

struct Kernel(&'static str);

impl KernelMetadata for Kernel {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().cube_dim(Dim3::new_1d(128)).info((
            self.0,
            source_hash(SOURCE),
            NONFINITE_VALUE,
            OUTSIDE_INTERVAL,
        ))
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}

impl CubeKernel for Kernel {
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
                "#define ZG_NONFINITE_VALUE {NONFINITE_VALUE}u\n#define ZG_INTERVAL {OUTSIDE_INTERVAL}u\n{SOURCE}"
            ),
            entrypoint_name: self.0.into(),
            lang: "hip",
        })
    }
}

pub(crate) enum Operation<'a> {
    Softmax {
        capacity: usize,
        valid: usize,
        scores: &'a Handle,
        probabilities: &'a Handle,
    },
    Silu {
        input: &'a Handle,
        multiplier: Option<&'a Handle>,
        output: &'a Handle,
    },
    Sigmoid {
        gate: &'a Handle,
        value: &'a Handle,
        tables: &'a Handle,
        output: &'a Handle,
    },
    Coefficients {
        alpha: &'a Handle,
        beta: &'a Handle,
        dt: &'a Handle,
        a: &'a Handle,
        tables: &'a Handle,
        scale: f32,
        packed: &'a Handle,
        softplus: &'a Handle,
        raw: &'a Handle,
    },
    Conv {
        input: &'a Handle,
        weights: &'a Handle,
        prior: &'a Handle,
        next: &'a Handle,
        output: &'a Handle,
    },
}

impl Operation<'_> {
    /// # Safety
    /// Qualified FP mode, original typed flight with disjoint writes and
    /// initialized status. Retain every binding through physical completion.
    pub(crate) unsafe fn enqueue(
        self,
        client: &Client,
        n: usize,
        status: &Handle,
    ) -> Result<usize> {
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};
        if n == 0 || n > u32::MAX as usize / 16 {
            return Err(Error::Limit("FP32 producer extent".into()));
        }
        let bytes = 4 * n;
        let read = |h| (h, bytes, 4, ReadOnly);
        let write = |h| (h, bytes, 4, WriteOnly);
        let tables = |h| {
            (
                h,
                crate::source_transcendentals::TABLES.len() * 8,
                8,
                ReadOnly,
            )
        };
        let mut grid = n.div_ceil(128);
        let mut info = [n as u64, 0];
        let (entry, bindings): (_, &[_]) = match self {
            Self::Softmax {
                capacity,
                valid,
                scores,
                probabilities,
            } => {
                if !(1..=4096).contains(&capacity)
                    || !(1..=capacity).contains(&valid)
                    || !n.is_multiple_of(capacity)
                {
                    return Err(Error::State("FP32 softmax geometry".into()));
                }
                grid = n / capacity;
                info = [capacity as u64, valid as u64];
                ("zg_f32_softmax", &[read(scores), write(probabilities)])
            }
            Self::Silu {
                input,
                multiplier,
                output,
            } => {
                info[1] = u64::from(multiplier.is_some());
                (
                    "zg_f32_silu",
                    &[
                        read(input),
                        read(multiplier.unwrap_or(input)),
                        write(output),
                    ],
                )
            }
            Self::Sigmoid {
                gate,
                value,
                tables: t,
                output,
            } => (
                "zg_f32_sigmoid",
                &[read(gate), read(value), tables(t), write(output)],
            ),
            Self::Coefficients {
                alpha,
                beta,
                dt,
                a,
                tables: t,
                scale,
                packed,
                softplus,
                raw,
            } => {
                info[1] = u64::from(scale.to_bits());
                (
                    "zg_f32_coefficients",
                    &[
                        read(alpha),
                        read(beta),
                        read(dt),
                        read(a),
                        tables(t),
                        (packed, bytes * 3, 4, WriteOnly),
                        write(softplus),
                        write(raw),
                    ],
                )
            }
            Self::Conv {
                input,
                weights,
                prior,
                next,
                output,
            } => (
                "zg_f32_conv",
                &[
                    read(input),
                    (weights, bytes * 4, 4, ReadOnly),
                    (prior, bytes * 3, 4, ReadOnly),
                    (next, bytes * 3, 4, WriteOnly),
                    write(output),
                ],
            ),
        };
        check_launch(
            client,
            [grid, 1],
            bindings
                .iter()
                .map(|&(h, b, a, _)| (h, b, a))
                .chain([(status, 4, 4)]),
        )?;
        let mut args = KernelArguments::new();
        for &(h, _, _, io) in bindings {
            args = args.with_buffer_io(h.clone().binding(), io);
        }
        client.launch(
            Box::new(Kernel(entry)),
            CubeCount::Static(grid as u32, 1, 1),
            args.with_buffer_io(status.clone().binding(), ReadWrite)
                .with_info(MetadataBindingInfo::custom(info.to_vec())),
        );
        Ok(1)
    }
}

#[cfg(all(test, feature = "qualification"))]
mod tests;
