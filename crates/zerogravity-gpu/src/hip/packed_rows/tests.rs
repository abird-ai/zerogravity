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
            let kind = StoredTensorEncoding::Quantized(scheme);
            for inputs in [32, 16, 3, 2, 1] {
                compare(&service, kind, inputs, None).await?;
            }
            if Dot(scheme).matrix() {
                compare(&service, kind, 64, None).await?;
            }
            if matches!(scheme, QuantScheme::Q8_0 | QuantScheme::Iq4Nl) {
                compare(&service, kind, 96, None).await?;
                compare(&service, kind, 128, None).await?;
            }
            if scheme == QuantScheme::Q8_0 {
                compare(&service, kind, 96, Some(f32::MAX)).await?;
                compare(&service, kind, 128, Some(f32::MAX)).await?;
                // A nonfinite input need not corrupt the dot. An overflowing
                // half scale must also flag the nonfinite result.
                compare(&service, kind, 16, Some(f32::NAN)).await?;
                compare(&service, kind, 16, Some(f32::MAX)).await?;
                compare(&service, kind, 32, Some(f32::NAN)).await?;
                compare(&service, kind, 32, Some(f32::MAX)).await?;
                compare(&service, kind, 48, None).await?;
                compare(&service, kind, 64, None).await?;
            } else if scheme == QuantScheme::Q2K {
                // Finite Q8_K scale; only its product with a weight overflows.
                compare(&service, kind, 16, Some(f32::MAX / 4.)).await?;
                compare(&service, kind, 32, Some(f32::MAX / 4.)).await?;
                compare(&service, kind, 64, Some(f32::MAX / 4.)).await?;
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
    fault: Option<f32>,
) -> Result<()> {
    // Odd block strides and partial final waves; Q8 also exercises two
    // complete four-block groups in one cooperative wave.
    let (width, stride) = kind.block();
    let rows = if inputs == 128 {
        if fault.is_some() { 32 } else { 64 }
    } else if inputs == 96 {
        16
    } else if kind == StoredTensorEncoding::Quantized(QuantScheme::Q4_0) {
        24
    } else if kind == StoredTensorEncoding::Quantized(QuantScheme::Q8_0) {
        // Partial final workgroups with eight, four, two and one channel per wave.
        match inputs {
            32 => 24,
            48 => 18,
            64 => 20,
            _ => 19,
        }
    } else if inputs == 64 {
        64
    } else if inputs == 32 {
        // Full multi-channel panels with a partial final workgroup.
        20
    } else {
        19
    };
    let blocks = if inputs == 128 {
        12
    } else if inputs == 96 {
        16
    } else if inputs >= 16 && kind == StoredTensorEncoding::Quantized(QuantScheme::Q8_0) {
        8
    } else {
        3
    };
    let l = ActivationLayout::new(kind, blocks * width as usize, rows)?;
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
    let low = kind == StoredTensorEncoding::Quantized(QuantScheme::Q2K);
    if low {
        // Earlier in the source, but later in lane order.
        xs[31] = -4.;
        xs[32] = 4.;
        if fault.is_some() {
            w[80..82].copy_from_slice(&0x7400u16.to_le_bytes()); // 2^14
        }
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
    let (desc, mut bytes) = StaticSource::from_region(matrix)?;
    // A resident expert immediately following one odd-stride row.
    let offset = if kind == StoredTensorEncoding::Quantized(QuantScheme::MxFp4) && inputs == 3 {
        let row = blocks * stride as usize;
        bytes.splice(..0, std::iter::repeat_n(0, row));
        row
    } else {
        0
    };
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
    if let Some(bad) = fault {
        // Cover both the first and last input groups on the same sticky word.
        let row = if inputs == 32 { inputs - 1 } else { 0 };
        xs[row * l.columns + 19] = bad;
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
                    bytes: sizes.iter().sum::<usize>() as u64 + 4,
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
    let mut writes = sizes
        .into_iter()
        .map(|n| init.allocate_empty(n, BufferRole::Scratch))
        .collect::<Result<Vec<_>>>()?;
    writes.push(init.upload_bytes(u32::as_bytes(&[0x40]), BufferRole::Scratch)?);
    let word = writes[6].handle();
    let certificate = (inputs >= 16).then_some(&word);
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
    .for_packed_dot(certificate)?;
    let packed = reads[0].view(offset, bytes.len() - offset)?;
    let bind = |status: &Handle| {
        PackedRows::prepare(
            client,
            &l,
            inputs,
            [
                &packed,
                &reads[1].handle(),
                &reads[2].handle(),
                &writes[0].handle(),
                &writes[2].handle(),
                &writes[4].handle(),
                status,
            ],
            certificate,
        )
    };
    assert!(bind(&writes[4].handle()).is_err());
    let dot = bind(&writes[5].handle())?;
    if inputs == 64 && dot.kernel.dot.matrix() {
        assert_eq!(dot.grid, [1, 2]);
    } else if inputs == 96 {
        assert_eq!(dot.grid, [3, 1]);
    } else if inputs == 128 {
        assert_eq!(dot.kernel.columns, 64);
        assert_eq!(
            dot.kernel.channels,
            if kind == StoredTensorEncoding::Quantized(QuantScheme::Q8_0) {
                32
            } else {
                16
            }
        );
    }
    let accesses = reads
        .iter()
        .map(|l| (l.clone(), DeviceAccess::Read))
        .chain(writes.iter().map(|l| (l.clone(), DeviceAccess::Write)))
        .collect::<Vec<_>>();
    let mut readbacks = writes[3..]
        .iter()
        .map(|l| l.readback(0, l.bytes()))
        .collect::<Result<Vec<_>>>()?;
    if low && fault.is_none() {
        readbacks.push(writes[0].readback(0, PARAMETER_WORDS * 4)?);
    }
    let flight = service.submit(0, &accesses)?;
    pack.launch(client)?;
    dot.launch(client)?;
    let (_ready, read) = flight
        .complete_with_readback(&writes, &readbacks, |v| {
            if v[0].iter().any(|x| *x != 0) != (fault.is_some() && !low)
                || v[2].iter().any(|x| *x != 0) != fault.is_some_and(f32::is_finite)
            {
                return Err(Error::State("packed row status".into()));
            }
            Ok(())
        })
        .await?;
    slot.finish()?;
    let flags = match fault {
        None => {
            if low {
                assert_eq!(f32::from_bytes(&read[4])[0], 127. / 4.);
            }
            assert_eq!(&read[1][..], f32::as_bytes(&expected), "{kind:?}");
            0
        }
        Some(x) if x.is_nan() => 8,
        Some(_) => 8 | crate::program_kernels::NONFINITE_VALUE,
    };
    assert_eq!(&read[3][..], u32::as_bytes(&[0x40 | flags]));
    eprintln!(
        "PACKED_ROWS_PASS {kind:?} inputs={inputs} outputs={}",
        expected.len()
    );
    Ok(())
}
