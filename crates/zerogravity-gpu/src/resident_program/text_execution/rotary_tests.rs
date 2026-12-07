use super::{
    kernels,
    math::{arg, dim, grid},
};
use crate::{
    program_kernels::{NONFINITE_VALUE, VIEW_OUT_OF_BOUNDS},
    source_attention::rows::rotary::packed_qk_rotary,
    source_rms::kernels::region_row,
    source_rotary::kernels::{apply_copy_rows, decode_trig, prefill_trig},
};
use cubecl::prelude::*;

#[test]
#[ignore = "physical packed decode RMS/rotary differential on approved X2"]
fn packed_decode_rotary_matches_independent_head_regions() {
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
    let device = cubecl::device::AmdDevice::new(0);
    let observed = cubecl::hip::observe_device(device.clone()).unwrap();
    assert_eq!(observed.arch_name, "gfx1151");
    assert_eq!(
        observed.physical.pci_address,
        Some("0000:c6:00.0".parse().unwrap())
    );
    let client = cubecl::Device::Hip(device).client();
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    const R: usize = 8;
    const Q: usize = 8;
    const K: usize = 2;
    const W: usize = 256;
    const HALF: usize = 32;
    let positions = [0, 31, 47, 1023, 19, 47, 97, 32767];
    let pattern = [
        0, 0x80000000, 0x10000, 0x80010000, 0x00800000, 0x3e800000, 0xbe800000, 0x3f800000,
        0xbf800000, 0x40800000,
    ];
    let source: Vec<_> = (0..R * 2 * (Q + K) * W)
        .map(|i| f32::from_bits(pattern[(i * 7 + i / W) % pattern.len()]))
        .collect();
    let qgamma = upload(
        &(0..W)
            .map(|i| (i % 11) as f32 / 128.0 - 0.125)
            .collect::<Vec<_>>(),
    );
    let kgamma = upload(
        &(0..W)
            .map(|i| (i % 7) as f32 / 64.0 - 0.125)
            .collect::<Vec<_>>(),
    );
    let frequencies = upload(
        &(0..HALF)
            .map(|i| 1.0 / (1.0 + i as f32 * 0.125))
            .collect::<Vec<_>>(),
    );
    let table = client.create_from_slice(u32::as_bytes(&crate::source_trig::cpu::TABLES));
    let zero = upload(&[0.0]);
    for fault in [false, true] {
        let mut input = source.clone();
        if fault {
            input[2 * (Q + K) * W + W - 1] = f32::from_bits(0x3f800001);
        }
        let packed = upload(&input);
        let rawq = client.empty(R * Q * W * 4);
        let rawk = client.empty(R * K * W * 4);
        let expected_gate = client.empty(R * Q * W * 4);
        let expected_trig = client.empty(R * HALF * 8);
        let trig = client.empty(R * HALF * 8);
        let a_status = client.create_from_slice(u32::as_bytes(&[VIEW_OUT_OF_BOUNDS]));
        let b_status = client.create_from_slice(u32::as_bytes(&[VIEW_OUT_OF_BOUNDS]));
        let guard = 0xdeadbeefu32;
        let output = |n| client.create_from_slice(u32::as_bytes(&vec![guard; n + 32]));
        let q = output(R * Q * W);
        let k = output(R * K * W);
        let gate = output(R * Q * W);
        let n = R * HALF * 2;
        unsafe {
            kernels::split_attention::launch_unchecked(
                &client,
                grid(R * Q * W),
                dim(),
                arg(&packed, input.len()),
                arg(&rawq, R * Q * W),
                arg(&rawk, R * K * W),
                arg(&expected_gate, R * Q * W),
                R as u32,
                Q,
                K,
            );
            for (row, pos) in positions.into_iter().enumerate() {
                let h = expected_trig
                    .clone()
                    .offset_start((row * HALF * 8) as u64)
                    .offset_end(((R - row - 1) * HALF * 8) as u64);
                prefill_trig::launch_unchecked(
                    &client,
                    grid(HALF),
                    dim(),
                    arg(&frequencies, HALF),
                    arg(&table, crate::source_trig::cpu::TABLES.len()),
                    arg(&h, HALF * 2),
                    arg(&a_status, 1),
                    pos,
                    HALF,
                );
            }
            decode_trig::launch_unchecked(
                &client,
                grid(R * HALF),
                dim(),
                arg(&frequencies, HALF),
                arg(&table, crate::source_trig::cpu::TABLES.len()),
                arg(&trig, n),
                arg(&b_status, 1),
                positions[0],
                positions[1],
                positions[2],
                positions[3],
                positions[4],
                positions[5],
                positions[6],
                positions[7],
                HALF,
            );
            packed_qk_rotary::launch_unchecked(
                &client,
                CubeCount::Static((Q + K) as u32, R as u32, 1),
                CubeDim::new_1d(W as u32),
                arg(&packed, input.len()),
                arg(&qgamma, W),
                arg(&kgamma, W),
                arg(&trig, n),
                arg(&zero, 1),
                arg(&q.clone().offset_end(128), R * Q * W),
                arg(&k.clone().offset_end(128), R * K * W),
                arg(&gate.clone().offset_end(128), R * Q * W),
                arg(&b_status, 1),
                W,
                Q,
                K,
                HALF,
            );
        }
        let native_q = output(R * Q * W);
        let native_k = output(R * K * W);
        let native_gate = output(R * Q * W);
        let native_status = client.create_from_slice(u32::as_bytes(&[VIEW_OUT_OF_BOUNDS]));
        unsafe {
            crate::hip::ordered_rows::OrderedRows::attention_qk(
                &client,
                R,
                [Q, K],
                R,
                [&packed, &qgamma, &kgamma, &trig, &zero],
                [
                    &native_q.clone().offset_end(128),
                    &native_k.clone().offset_end(128),
                    &native_gate.clone().offset_end(128),
                ],
                &native_status,
            )
            .unwrap();
        }
        assert_eq!(read(native_q), read(q.clone()));
        assert_eq!(read(native_k), read(k.clone()));
        assert_eq!(read(native_gate), read(gate.clone()));
        assert_eq!(read(native_status), read(b_status.clone()));
        for (raw, gamma, result, heads) in [(&rawq, &qgamma, q, Q), (&rawk, &kgamma, k, K)] {
            let count = R * heads * W;
            let norm = client.empty(count * 4);
            let expected = client.empty(count * 4);
            unsafe {
                region_row::launch_unchecked(
                    &client,
                    CubeCount::Static((R * heads) as u32, 1, 1),
                    CubeDim::new_1d(W as u32),
                    arg(raw, count),
                    arg(&zero, 1),
                    arg(gamma, W),
                    arg(&norm, count),
                    arg(&a_status, 1),
                    W,
                    2u32,
                );
                apply_copy_rows::launch_unchecked(
                    &client,
                    grid(R * heads * (W - HALF)),
                    dim(),
                    arg(&norm, count),
                    arg(&expected_trig, n),
                    arg(&expected, count),
                    arg(&a_status, 1),
                    W,
                    heads,
                    HALF,
                );
            }
            let actual = read(result);
            assert_eq!(&actual[..count], &read(expected));
            assert_eq!(&actual[count..], &[guard; 32]);
        }
        let actual = read(gate);
        assert_eq!(&actual[..R * Q * W], &read(expected_gate));
        assert_eq!(&actual[R * Q * W..], &[guard; 32]);
        assert_eq!(read(trig), read(expected_trig));
        let expected = VIEW_OUT_OF_BOUNDS | if fault { NONFINITE_VALUE } else { 0 };
        assert_eq!(read(a_status), [expected]);
        assert_eq!(read(b_status), [expected]);
    }
}
