use super::*;
use crate::host_descriptor::StaticSource;
use crate::quantization::activation_fused::{BlockBindings, PreparedBlocks};
use crate::resident_leases::ResidentService;
use cubecl::CubeElement;
use zerogravity_core::accelerator::{MatVecRegion, SourceIdentity};
use zerogravity_core::device_events::{BufferRole, DeviceAccess};
use zerogravity_core::resource_arbiter::{
    AllocationClass, AllocationRequest, ResourceArbiter, ResourceOwner,
};

#[test]
#[ignore = "release X2 gfx1151; packed multi-row projection, not model prefill"]
fn hip_packed_input_rows() -> Result<()> {
    if cfg!(debug_assertions) {
        panic!("release only");
    }
    futures_lite::future::block_on(async {
        for scheme in [
            QuantScheme::Q1_0,
            QuantScheme::Q2_0,
            QuantScheme::Q4_0,
            QuantScheme::Q4_1,
            QuantScheme::Q2K,
            QuantScheme::Q3K,
            QuantScheme::Iq4Nl,
            QuantScheme::Iq4Xs,
            QuantScheme::Q5_0,
            QuantScheme::Q5_1,
            QuantScheme::Q8_0,
            QuantScheme::Q4K,
            QuantScheme::Q5K,
            QuantScheme::Q6K,
            QuantScheme::Tq1_0,
            QuantScheme::Tq2_0,
            QuantScheme::Iq1S,
            QuantScheme::Iq1M,
            QuantScheme::Iq2Xxs,
            QuantScheme::Iq2Xs,
            QuantScheme::Iq2S,
            QuantScheme::Iq3Xxs,
            QuantScheme::Iq3S,
            QuantScheme::MxFp4,
        ] {
            let service = ResidentService::new(
                cubecl::Device::Hip(cubecl::device::AmdDevice::new(0)),
                SourceIdentity::for_new_allocation()?,
                ResourceOwner::new("packed-rows", "projection")?,
                64 << 20,
                6 << 30,
            )?;
            let key = service.physical_key();
            for inputs in [16, 3, 2, 1] {
                compare(&service, StoredTensorEncoding::Quantized(scheme), inputs).await?;
            }
            assert_eq!(service.resident_bytes()?, 0);
            assert_eq!(service.pending_events()?, 0);
            drop(service);
            let state = ResourceArbiter::process_shared().snapshot(&key)?;
            assert_eq!(state.reserved, 0);
            assert!(!state.fenced);
        }
        Ok(())
    })
}

async fn compare(
    service: &std::sync::Arc<ResidentService>,
    kind: StoredTensorEncoding,
    inputs: usize,
) -> Result<()> {
    // Odd block stride, independent inputs, partial final wave.
    let (width, stride) = kind.block();
    let rows = if kind == StoredTensorEncoding::Quantized(QuantScheme::Q4_0) {
        24
    } else {
        19
    };
    let l = ActivationLayout::new(kind, 3 * width as usize, rows)?;
    let mut w = (0..l.weight_count * stride as usize)
        .map(|i| (i * 197 + i / 7) as u8)
        .collect::<Vec<_>>();
    let factors = crate::quantization::ProjectionFormat::new(kind)?;
    for (i, block) in w.chunks_exact_mut(stride as usize).enumerate() {
        use crate::quantization::BlockScale;
        let scale = if i % 2 == 0 { 0xb300 } else { 0x3b00 } | i as u16;
        match factors.scale {
            BlockScale::Half(at) => {
                block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
                if l.with_bias {
                    block[at + 2..at + 4].copy_from_slice(&[i as u8, 0x32]);
                }
            }
            BlockScale::Iq1M => {
                for j in 0..4 {
                    let byte = &mut block[49 + 2 * j];
                    *byte = (*byte & 15) | (((scale >> (4 * j)) as u8) << 4);
                }
            }
            BlockScale::E8M0 => block[0] = if i < 3 { i as u8 } else { 120 + (i % 12) as u8 },
        }
    }
    let mut xs = (0..l.columns * inputs)
        .map(|i| ((i * 37 + i / 9) % 239) as f32 / 87.0 - 1.0)
        .collect::<Vec<_>>();
    if kind == StoredTensorEncoding::Quantized(QuantScheme::Q8_0) {
        // 68 * (1025/1024)^2 is an FP32 midpoint. The first block adds
        // 2^-48, lost if the second FMA rounds through FP64 (0x42884408).
        w[..3 * 34].fill(0);
        xs[..l.columns].fill(0.);
        for (block, bits, code, scale) in [
            (0, 0x0001u16, 1, f32::from_bits(0x3380_0000)),
            (1, 0x3c01, 68, 1025. / 1024.),
        ] {
            let at = block * 34;
            w[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            w[at + 2] = code;
            xs[block * 32] = scale;
            xs[block * 32 + 31] = 127. * scale;
        }
    }
    if kind == StoredTensorEncoding::Quantized(QuantScheme::Q6K) {
        // First corrected lane = -30,439,741: converting directly to F64
        // instead of rounding to F32 before scaling changes the final row.
        w[..192].fill(0xff); // code 63
        w[192..208].fill(127);
        w[208..210].copy_from_slice(&0x3e00u16.to_le_bytes()); // 1.5
        xs[..l.columns].fill(0.);
        for group in xs[..256].chunks_exact_mut(32) {
            group[..4].fill(-127.);
        }
        xs[1] = -124.;
    }
    let matrix = MatVecRegion {
        source_identity: service.source_identity(),
        tensor_name: "packed",
        kind,
        columns: l.columns,
        rows: l.rows,
        packed_weights: &w,
        activation: &xs[..l.columns],
    };
    let (desc, bytes) = StaticSource::from_region(matrix)?;
    let mut expected = Vec::new();
    for activation in xs.chunks_exact(l.columns) {
        expected.extend(zerogravity_cpu::source::source_reference_projection(
            MatVecRegion {
                activation,
                ..matrix
            },
        )?);
    }
    if kind == StoredTensorEncoding::Quantized(QuantScheme::Q8_0) {
        assert_eq!(expected[0].to_bits(), 0x4288_4409);
    }
    let biases = if l.with_bias { desc.biases() } else { &[0.0] };
    let weights = [
        &bytes[..],
        f32::as_bytes(desc.weight_scales()),
        f32::as_bytes(biases),
        f32::as_bytes(&xs),
    ];
    let sizes = [
        l.blocks * PARAMETER_WORDS,
        l.columns,
        l.columns,
        l.blocks,
        l.rows,
        l.rows,
    ]
    .map(|n| n * inputs * 4);
    let mut slot = service
        .queue()
        .submit(
            service.budget(),
            service.owner().clone(),
            &[
                AllocationRequest {
                    kind: AllocationClass::ImmutableWeights,
                    bytes: weights.iter().map(|w| w.len() as u64).sum(),
                },
                AllocationRequest {
                    kind: AllocationClass::Scratch,
                    bytes: sizes.iter().sum::<usize>() as u64,
                },
            ],
            None,
        )?
        .wait()
        .await?;
    slot.begin_submission()?;
    let mut init = service.begin_initialization(0)?;
    let reads = weights
        .into_iter()
        .map(|w| init.upload_bytes(w, BufferRole::ImmutableWeights))
        .collect::<Result<Vec<_>>>()?;
    let writes = sizes
        .into_iter()
        .map(|n| init.allocate_empty(n, BufferRole::Scratch))
        .collect::<Result<Vec<_>>>()?;
    drop(init.complete_sync().await?);
    let client = service.client();
    let pack = PreparedBlocks::prepare(
        client,
        &l,
        inputs,
        &BlockBindings {
            input: &reads[3].handle(),
            parameters: &writes[0].handle(),
            scaled: &writes[1].handle(),
            codes: &writes[2].handle(),
            block_status: &writes[3].handle(),
        },
    )?
    .for_packed_dot();
    let bind = |status: &Handle| {
        PackedRows::prepare(
            client,
            &l,
            inputs,
            [
                &reads[0].handle(),
                &reads[1].handle(),
                &reads[2].handle(),
                &writes[0].handle(),
                &writes[2].handle(),
                &writes[4].handle(),
                status,
            ],
        )
    };
    assert!(bind(&writes[4].handle()).is_err());
    let dot = bind(&writes[5].handle())?;
    let accesses = reads
        .iter()
        .map(|l| (l.clone(), DeviceAccess::Read))
        .chain(writes.iter().map(|l| (l.clone(), DeviceAccess::Write)))
        .collect::<Vec<_>>();
    let readbacks = writes[3..]
        .iter()
        .map(|l| l.readback(0, l.bytes()))
        .collect::<Result<Vec<_>>>()?;
    let flight = service.submit(0, &accesses)?;
    pack.launch(client)?;
    dot.launch(client)?;
    let (_ready, read) = flight
        .complete_with_readback(&writes, &readbacks, |v| {
            if v[0].iter().chain(v[2].iter()).any(|x| *x != 0) {
                return Err(Error::State("packed row status".into()));
            }
            Ok(())
        })
        .await?;
    slot.finish()?;
    assert_eq!(&read[1][..], f32::as_bytes(&expected), "{kind:?}");
    eprintln!(
        "PACKED_ROWS_PASS {kind:?} inputs={inputs} outputs={}",
        expected.len()
    );
    Ok(())
}
