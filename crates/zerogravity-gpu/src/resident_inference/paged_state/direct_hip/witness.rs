//! One physical page-boundary differential using the existing native fixture.
use super::*;
use crate::hip::ordered_attention::OrderedAttention;
use crate::resident_leases::backing_pool::ResidentPlaneLayout;
use cubecl::client::Client;
use cubecl_server::kernel::CubeKernel;
use zerogravity_core::{
    accelerator::program::{KvDomain, NumericalContract},
    resource_arbiter::{
        AllocationClass, AllocationRequest, PhysicalDeviceKey, ResourceArbiter, ResourceOwner,
    },
};

const HEADS: usize = 8;
const KV_HEADS: usize = 2;
const WIDTH: usize = KV_HEADS * 256;
const STRIDE: usize = WIDTH + 32;
const OFFSET: usize = 16;
const CAPACITY: usize = 256;
const PAGE: usize = 16;

fn geometry() -> Result<rows::Geometry> {
    Ok(rows::Geometry::new(HEADS, KV_HEADS, CAPACITY)?.with_compact_kv(true))
}

pub(crate) fn direct_kv_catalogue(client: &Client) -> Result<Vec<Box<dyn CubeKernel>>> {
    let mut kernels = rows::kernels(client, geometry()?, true, false, true, 0);
    let b = || BufferCompilationArg { inplace: None };
    kernels.push(Box::new(append_kv::AppendKv::new(
        KernelSettings::new(
            CubeDim::new_1d(32).into(),
            ExecutionMode::Unchecked,
            AddressType::U32,
        ),
        client.properties_shared(),
        client.target_properties_shared(),
        b(),
        b(),
        b(),
        b(),
        b(),
        b(),
        b(),
        (),
        (),
        (),
        WIDTH,
        STRIDE,
        CAPACITY,
        true,
    )));
    for packed_query in [false, true] {
        kernels.push(Box::new(OrderedAttention::PagedCompactScores {
            packed_query,
        }));
    }
    for temporal in [false, true] {
        kernels.push(Box::new(OrderedAttention::PagedValues {
            heads: 4,
            temporal,
        }));
    }
    Ok(kernels)
}

fn host(service: &Arc<ResidentService>, bytes: usize, role: &str) -> Result<HostWorkspace> {
    ResourceArbiter::process_shared()
        .admit(
            &PhysicalDeviceKey::new("host", "system-ram")?,
            ResourceOwner::new("native-owner-fixture", role)?,
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: bytes as u64,
            }],
        )?
        .into_host_workspace(service.source_identity(), Arc::new(()))
}

fn sample(i: usize, salt: usize) -> f32 {
    match (i + salt) % 41 {
        0 => -0.,
        1 => f32::from_bits(0x80010000),
        2 if salt == 3 => f32::from_bits(0x71800000),
        3 if salt == 3 => f32::from_bits(0xf1800000),
        _ => (((i * 17 + salt * 13) % 127) as i32 - 63) as f32 / 32.,
    }
}

pub(crate) async fn direct_kv_witness(
    service: &Arc<ResidentService>,
    native: &Arc<PreparedHipNative>,
    unknown: bool,
) -> Result<()> {
    let g = geometry()?;
    let page_bytes = PAGE * WIDTH * 2;
    let alignment = service.client().properties().memory.alignment as usize;
    let max_pages = 2 * CAPACITY.div_ceil(PAGE) + 4;
    let metadata = host(
        service,
        ResidentPagePool::metadata_bytes(max_pages)?,
        "direct-page-pool",
    )?;
    let pool = ResidentPagePool::prepare(
        service.clone(),
        metadata,
        ResidentPlaneLayout {
            bytes: page_bytes,
            role: BufferRole::RecurrentState,
            alignment,
        },
        max_pages,
    )?;
    let requirement = StateRequirement {
        slot: StateSlot::Kv(KvDomain(0)),
        layout: StateLayout::Kv {
            slab: WIDTH,
            capacity: CAPACITY,
        },
        physical: ResidentPhysicalType::Bf16,
        bytes: 2 * CAPACITY * WIDTH * 2,
    };
    let mut domain = ResidentPagedKvDomain::empty_for_contract(
        &requirement,
        pool.clone(),
        PAGE,
        NumericalContract::HipRocBlasBf16MixedV2,
    )?;
    let table =
        service.allocate_uninitialized(CAPACITY.div_ceil(PAGE) * 16, BufferRole::Scratch)?;
    let scores = service.allocate_uninitialized(g.active_words() * 4, BufferRole::Scratch)?;
    let mut key_bytes = Vec::new();
    let mut value_bytes = Vec::new();
    let mut base = 0usize;
    for count in [15, 3, 14, 1, 95] {
        let candidate = domain.fork_for_append(count)?;
        let host = Arc::new(host(
            service,
            candidate.direct_binding_host_bytes()?,
            "direct-page-bindings",
        )?);
        let key: Vec<_> = (0..count * WIDTH)
            .map(|i| sample(base * WIDTH + i, 1))
            .collect();
        let packed: Vec<_> = (0..count * STRIDE)
            .map(|i| sample(base * STRIDE + i, 3))
            .collect();
        let query: Vec<_> = (0..count * HEADS * 256)
            .map(|i| sample(base * HEADS * 256 + i, 2))
            .collect();
        key_bytes.extend(
            key.iter()
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()),
        );
        value_bytes.extend(
            packed
                .chunks_exact(STRIDE)
                .flat_map(|r| r[OFFSET..OFFSET + WIDTH].iter())
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()),
        );
        let mut init = service.begin_initialization(0)?;
        init.retain_completion_owner(native.clone())?;
        let k = init.upload_bytes(f32::as_bytes(&key), BufferRole::Activation)?;
        let v = init.upload_bytes(f32::as_bytes(&packed), BufferRole::Activation)?;
        let q = init.upload_bytes(f32::as_bytes(&query), BufferRole::Activation)?;
        // Diagnostic only: the contiguous exact arithmetic comparator.
        let ck = init.upload_bytes(&key_bytes, BufferRole::RecurrentState)?;
        let cv = init.upload_bytes(&value_bytes, BufferRole::RecurrentState)?;
        let zero = init.upload_bytes(&0u32.to_le_bytes(), BufferRole::Activation)?;
        let flag = init.upload_bytes(&64u32.to_le_bytes(), BufferRole::Scratch)?;
        let ref_flag = init.upload_bytes(&64u32.to_le_bytes(), BufferRole::Scratch)?;
        drop(init.complete_sync().await?);
        let output = service.allocate_uninitialized(query.len() * 4, BufferRole::Output)?;
        let reference = service.allocate_uninitialized(query.len() * 4, BufferRole::Output)?;
        let packed_q =
            service.allocate_uninitialized(g.packed_query_words(count) * 4, BufferRole::Scratch)?;
        let mut accesses = candidate.direct_accesses()?.to_vec();
        accesses.extend([&k, &v, &q, &ck, &cv, &zero].map(|l| (l.clone(), DeviceAccess::Read)));
        accesses.extend(
            [
                &flag, &ref_flag, &table, &scores, &output, &reference, &packed_q,
            ]
            .map(|l| (l.clone(), DeviceAccess::Write)),
        );
        let mut flight = service.submit(0, &accesses)?;
        let dispatches = unsafe {
            candidate.enqueue_compact_append_hip(
                &flight,
                &k.handle(),
                &v.handle(),
                &flag.handle(),
                &zero.handle(),
                STRIDE,
                OFFSET,
            )?
        };
        let attn_dispatches = unsafe {
            candidate.enqueue_attention_hip(
                &mut flight,
                native,
                &host,
                &table,
                HEADS,
                &q.handle(),
                &output.handle(),
                &scores.handle(),
                &flag.handle(),
                &zero.handle(),
                Some(&packed_q.handle()),
            )?
        };
        if unknown && base == 32 {
            // An inherited complete prefix and private new page have both
            // participated in a real indirect-read submission. No completion
            // observation: the address guards must follow the original flight.
            let host_owner = Arc::downgrade(&host);
            let before = crate::physical_quarantine::quarantined_handles_for(service.client())?;
            let writes = candidate.outputs()?;
            assert!(writes.iter().all(|lease| !lease.is_initialized()));
            drop(host);
            drop(flight);
            assert!(host_owner.upgrade().is_some());
            assert!(service.ensure_usable().is_err());
            assert!(pool.checkout().is_err());
            assert!(candidate.into_candidate(&domain).is_err());
            assert!(
                crate::physical_quarantine::quarantined_handles_for(service.client())?
                    >= before + accesses.len()
            );
            eprintln!(
                "DIRECT_COMPACT_KV_UNKNOWN retained=true fenced=true unpublished=true frontier={base}"
            );
            return Ok(());
        }
        rows::launch_active(
            service.client(),
            g,
            base,
            count,
            &q.handle(),
            &ck.handle(),
            &cv.handle(),
            &reference.handle(),
            &scores.handle(),
            &ref_flag.handle(),
            &zero.handle(),
            rows::Packing {
                query: Some(&packed_q.handle()),
                ..Default::default()
            },
        )?;
        let writes = candidate.outputs()?;
        let mut reads = vec![
            output.readback(0, output.bytes())?,
            reference.readback(0, reference.bytes())?,
            flag.readback(0, 4)?,
            ref_flag.readback(0, 4)?,
        ];
        let mut expected = Vec::new();
        for (append, full) in [
            (&candidate.keys, &key_bytes),
            (&candidate.values, &value_bytes),
        ] {
            for i in 0..append.candidate.page_count() {
                let (lease, valid) = append.candidate.page(i).unwrap();
                let mut bytes = vec![0; page_bytes];
                bytes[..valid].copy_from_slice(&full[i * page_bytes..i * page_bytes + valid]);
                reads.push(lease.readback(0, page_bytes)?);
                expected.push(bytes);
            }
        }
        let (ready, _) = flight
            .complete_with_readback(&writes, &reads, |raw| {
                if raw[0][..] != raw[1][..]
                    || raw[2][..] != 64u32.to_le_bytes()
                    || raw[3][..] != 64u32.to_le_bytes()
                    || raw[4..]
                        .iter()
                        .zip(&expected)
                        .any(|(actual, expected)| actual[..] != expected[..])
                {
                    return Err(Error::State(format!(
                        "direct compact KV differential base={base} rows={count} flags={:?}/{:?}",
                        &raw[2][..],
                        &raw[3][..]
                    )));
                }
                Ok(())
            })
            .await?;
        let next = candidate.into_candidate(&domain)?;
        assert_eq!(
            next.required_write_leases_from(&domain)?.len(),
            writes.len()
        );
        assert_eq!(dispatches, (base % PAGE + count).div_ceil(PAGE));
        for (old, new) in [(&domain.keys, &next.keys), (&domain.values, &next.values)] {
            for i in 0..base / PAGE {
                assert!(same_resident_lease(
                    old.page(i).unwrap().0,
                    new.page(i).unwrap().0
                ));
            }
        }
        base += count;
        assert_eq!(next.tokens()?, base);
        eprintln!(
            "DIRECT_COMPACT_KV exact=true frontier={base} rows={count} pages={} append_dispatches={dispatches} attention_dispatches={attn_dispatches}",
            base.div_ceil(PAGE)
        );
        domain = next;
        drop(ready);
    }
    drop((domain, pool, table, scores));
    Ok(())
}
