//! One flight's pointer arrays, produced together with the shared packed X.
use super::{Handle, grid, widen_at};
use crate::resident_program::BufferRange;
use cubecl::{
    client::Client,
    prelude::*,
    server::{KernelArguments, MetadataBindingInfo},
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

const SOURCE: &str = include_str!("pack_projection_pair.hip");
const SOURCE_HASH: u64 = {
    let bytes = SOURCE.as_bytes();
    let mut hash = 0xcbf29ce484222325u64;
    let mut i = 0;
    while i < bytes.len() {
        hash = (hash ^ bytes[i] as u64).wrapping_mul(0x100000001b3);
        i += 1;
    }
    hash
};

pub(crate) struct PairPack;
impl KernelMetadata for PairPack {
    fn id(&self) -> KernelId {
        KernelId::new::<Self>()
            .cube_dim(Dim3::new_1d(32))
            .info(SOURCE_HASH)
    }
    fn address_type(&self) -> ElemType {
        ElemType::UInt(UIntKind::U32)
    }
}
impl CubeKernel for PairPack {
    fn define(&self) -> KernelDefinition {
        let settings =
            KernelSettings::new(Dim3::new_1d(32), ExecutionMode::Checked, AddressType::U32);
        KernelDefinition {
            body: Scope::root(settings.clone()),
            settings,
            info: Info::default(),
        }
    }
    fn source(&self) -> Option<PrecompiledSource> {
        Some(PrecompiledSource {
            source: SOURCE.into(),
            entrypoint_name: "zg_pack_projection_pair".into(),
            lang: "hip",
        })
    }
}

/// Pack widened BF16 input and write `[W0, W1, X, X, Y0, Y1]` on its stream.
/// W and Y are address-only, never checked as prior writers or claimed as outputs.
///
/// # Safety
/// Caller owns the original HIP flight, its accesses and these exact views. If a
/// consumer will dereference the table, acquire the actor's four `PageGuard`s for
/// `[packed X, W0, W1, Y]` **before** this producer. W0 and W1 must be independent
/// checked finite weights; disjoint Y0 and Y1 share the guarded Y backing. Retain
/// all guards and owners through real completion, including failure/quarantine:
/// live handles alone do not prevent relocation. Keep the table unchanged for
/// its same-stream consumer; never expose its pointers or reuse it across flights.
#[allow(dead_code)] // Reusable transport; not selected by ordinary projections.
pub(crate) unsafe fn pack(
    client: &Client,
    input: &Handle,
    packed: &Handle,
    status: &Handle,
    [w0, w1]: [&Handle; 2],
    [y0, y1]: [&Handle; 2],
    tables: &Handle,
) -> Result<()> {
    use BufferIOAttr::{Dead, ReadOnly, ReadWrite, WriteOnly};
    let views = [
        (input, 4),
        (packed, 16),
        (status, 4),
        (w0, 16),
        (w1, 16),
        (y0, 16),
        (y1, 16),
        (tables, 8),
    ];
    for (i, &(handle, align)) in views.iter().enumerate() {
        let range = BufferRange::new(handle)?;
        if handle.service != client.service_id() || !range.bytes.start.is_multiple_of(align) {
            return Err(Error::State(
                "projection pack binding service/alignment".into(),
            ));
        }
        for &(prior, _) in &views[..i] {
            if range.overlaps(&BufferRange::new(prior)?) {
                return Err(Error::State("projection pack overlapping views".into()));
            }
        }
    }
    let bytes = packed.size_in_used();
    let words = bytes / 4;
    if !bytes.is_multiple_of(4)
        || words > u64::from(u32::MAX / 2)
        || input.size_in_used() != 2 * bytes
        || status.size_in_used() != 4
        || tables.size_in_used() != 48
        || y0.size_in_used() != y1.size_in_used()
        || words.div_ceil(32) > u64::from(client.properties().hardware.max_cube_count.0)
    {
        return Err(Error::Limit("projection pack binding extents/grid".into()));
    }
    let args = [
        (input, ReadOnly),
        (packed, WriteOnly),
        (status, ReadWrite),
        (w0, Dead),
        (w1, Dead),
        (y0, Dead),
        (y1, Dead),
        (tables, WriteOnly),
    ]
    .into_iter()
    .fold(KernelArguments::new(), |args, (handle, io)| {
        args.with_buffer_io(handle.clone().binding(), io)
    });
    client.launch(
        Box::new(PairPack),
        grid(words as usize),
        args.with_info(MetadataBindingInfo::custom(vec![words])),
    );
    Ok(())
}

/// Place two compact BF16 planes in adjacent columns of a token-major F32 view.
/// Grid = (ceil(width / lanes), rows, 2); preserve the original sticky status.
#[allow(dead_code)] // Companion transport for a caller with two adjacent outputs.
#[cube(launch_unchecked)]
pub(crate) fn widen_pair_columns(
    input: &[u32],
    output: &mut [f32],
    status: &[Atomic<u32>],
    width: u32,
    stride: u32,
    offset: u32,
) {
    let col =
        usize::cast_from(CUBE_POS_X) * usize::cast_from(CUBE_DIM_X) + usize::cast_from(UNIT_POS);
    if col < width as usize {
        let row = usize::cast_from(CUBE_POS_Y);
        let plane = usize::cast_from(CUBE_POS_Z);
        output[row * stride as usize + offset as usize + plane * width as usize + col] = widen_at(
            input,
            (plane * usize::cast_from(CUBE_COUNT_Y) + row) * width as usize + col,
            status,
            crate::program_kernels::NONFINITE_VALUE,
        );
    }
}

#[cfg(test)]
#[path = "projection_pair/tests.rs"]
mod tests;
