//! Physical matrix geometry and native numerical/throughput qualification.
use super::*;
use cubecl::prelude::*;
use cubecl_common::profile::TimingMethod;
use cubecl_hip::HipRuntime;
use cubecl_server::runtime::Runtime;
use futures_lite::future::block_on;

#[test]
#[ignore = "qualified physical gfx1151, isolated release process"]
fn native_bf16_wmma_projection() {
    let device = cubecl::hip::AmdDevice::default();
    let observed = cubecl::hip::observe_device(device.clone()).unwrap();
    assert_eq!(observed.arch_name, "gfx1151");
    let client = HipRuntime::client(&device);
    assert_eq!(client.properties().timing_method, TimingMethod::Device);
    // Exact integer-valued partial tiles and strided output.
    let g = Geometry {
        requests: 19,
        rows: 21,
        columns: 64,
        output_stride: 24,
    };
    let w = (0..g.rows * g.columns)
        .map(|i| ((i * 13 + i / 64 * 3 + i / 3) % 7) as f32 - 3.)
        .collect::<Vec<_>>();
    let x = (0..g.requests * g.columns)
        .map(|i| ((i * 17 + i / 64 * 5 + i / 5) % 11) as f32 - 5.)
        .collect::<Vec<_>>();
    let packed = |xs: &[f32]| {
        xs.chunks_exact(2)
            .map(|v| (v[0].to_bits() >> 16) | (v[1].to_bits() & 0xffff0000))
            .collect::<Vec<u32>>()
    };
    let (wh, xh) = (
        client.create_from_slice(u32::as_bytes(&packed(&w))),
        client.create_from_slice(u32::as_bytes(&packed(&x))),
    );
    let out_words = (g.requests - 1) * g.output_stride + g.rows;
    let output = client.create_from_slice(u32::as_bytes(&vec![0x7fc0beefu32; out_words]));
    let status = client.create_from_slice(&[0; 4]);
    unsafe {
        g.enqueue(&client, &wh, &xh, &output, &status).unwrap();
    }
    let actual = client.read_one(output).unwrap();
    let actual = f32::from_bytes(&actual);
    assert_eq!(u32::from_bytes(&client.read_one(status).unwrap()), &[0]);
    for i in 0..g.requests {
        for j in 0..g.rows {
            let sum = x[i * g.columns..(i + 1) * g.columns]
                .iter()
                .zip(&w[j * g.columns..(j + 1) * g.columns])
                .map(|(a, b)| a * b)
                .sum::<f32>();
            let bits = sum.to_bits();
            let rounded = f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
            assert_eq!(
                actual[i * g.output_stride + j],
                rounded,
                "row={i} column={j}"
            );
        }
        if i + 1 < g.requests {
            assert!(
                actual[i * g.output_stride + g.rows..(i + 1) * g.output_stride]
                    .iter()
                    .all(|v| v.to_bits() == 0x7fc0beef)
            );
        }
    }
    println!("WMMA exact integer and strided tails pass");
    for (rows, columns) in [(3584, 1024), (6144, 1024), (1024, 3584), (5120, 2048)] {
        for requests in [1, 47, 128] {
            let mut seed = 79u32;
            let mut random = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed & 0x807f) | 0x3d80
            };
            let weights = (0..rows * columns / 2)
                .map(|_| random() | (random() << 16))
                .collect::<Vec<_>>();
            let inputs = (0..requests * columns / 2)
                .map(|_| random() | (random() << 16))
                .collect::<Vec<_>>();
            let wh = client.create_from_slice(u32::as_bytes(&weights));
            let xh = client.create_from_slice(u32::as_bytes(&inputs));
            let z = client.create_from_slice(&[0; 4]);
            let count = rows * requests;
            let accum = client.empty(count * 4);
            let flags = client.empty(count * 4);
            let out = client.empty(count * 4);
            let status = client.create_from_slice(&[0; 4]);
            let g = Geometry {
                requests,
                rows,
                columns,
                output_stride: rows,
            };
            let launch = |native: bool| unsafe {
                if native {
                    g.enqueue(&client, &wh, &xh, &out, &status).unwrap();
                } else {
                    crate::bf16_projection_kernel::project_cpu_bf16_hoisted::launch_unchecked(
                        &client,
                        CubeCount::Static(count as u32, 1, 1),
                        CubeDim::new_1d(64),
                        BufferArg::from_raw_parts(wh.clone(), weights.len()),
                        BufferArg::from_raw_parts(xh.clone(), inputs.len()),
                        BufferArg::from_raw_parts(z.clone(), 1),
                        BufferArg::from_raw_parts(accum.clone(), count),
                        BufferArg::from_raw_parts(out.clone(), count),
                        BufferArg::from_raw_parts(flags.clone(), count),
                        rows,
                        columns,
                        rows,
                    );
                    crate::resident_program::bf16_projection::projection_status::launch_unchecked(
                        &client,
                        CubeCount::Static((count as u32).div_ceil(32), 1, 1),
                        CubeDim::new_1d(32),
                        BufferArg::from_raw_parts(flags.clone(), count),
                        BufferArg::from_raw_parts(status.clone(), 1),
                    );
                }
            };
            launch(false);
            let reference = client.read_one(out.clone()).unwrap();
            launch(true);
            let native = client.read_one(out.clone()).unwrap();
            assert_eq!(
                u32::from_bytes(&client.read_one(status.clone()).unwrap()),
                &[0]
            );
            let reference = f32::from_bytes(&reference);
            let native = f32::from_bytes(&native);
            let (mut error, mut norm, mut different) = (0.0f64, 0.0f64, 0usize);
            for (&a, &b) in reference.iter().zip(native) {
                assert!(a.is_finite() && b.is_finite());
                assert_eq!(b.to_bits() & 0xffff, 0);
                error += (f64::from(a) - f64::from(b)).powi(2);
                norm += f64::from(a).powi(2);
                different += usize::from(a.to_bits() != b.to_bits());
            }
            assert!(norm > 0.0);
            let nrmse = (error / norm).sqrt();
            assert!(nrmse < 0.01, "WMMA error {nrmse}");
            let measure = |native| {
                let window = client.profile_start().unwrap();
                for _ in 0..8 {
                    launch(native);
                }
                let time = client.profile_end(window).unwrap();
                assert_eq!(time.timing_method(), TimingMethod::Device);
                block_on(time.resolve()).unwrap().duration().as_secs_f64() * 1000.0 / 8.0
            };
            let (a, b) = (measure(false), measure(true));
            let (d, c) = (measure(true), measure(false));
            println!(
                "WMMA rows={rows} columns={columns} requests={requests} reference_ms={:.6} native_ms={:.6} speedup={:.3} nrmse={nrmse:.8} different={different}/{count}",
                (a + c) / 2.,
                (b + d) / 2.,
                (a + c) / (b + d)
            );
        }
    }
    block_on(client.sync()).unwrap();
}

#[test]
#[ignore = "physical gfx1151, original pitched BF16 geometry and compact output"]
fn packed_full_k_matches_widened_projection_and_preserves_guards() {
    let device = cubecl::hip::AmdDevice::default();
    assert_eq!(
        cubecl::hip::observe_device(device.clone())
            .unwrap()
            .arch_name,
        "gfx1151"
    );
    let client = HipRuntime::client(&device);
    let g = PackedGeometry {
        requests: 17,
        rows: 66,
        columns: 128,
        weight_pitch: 144,
    };
    let words = |xs: &[u16]| {
        xs.chunks_exact(2)
            .map(|v| u32::from(v[0]) | (u32::from(v[1]) << 16))
            .collect::<Vec<_>>()
    };
    let upload = |xs: &[u16]| client.create_from_slice(u32::as_bytes(&words(xs)));
    let mut seed = 127u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        ((seed & 0x807f) | 0x3d80) as u16
    };
    let source: Vec<_> = (0..g.rows * g.columns).map(|_| random()).collect();
    // Nonfinite padding must not enter the complete logical K.
    let mut pitched = vec![0x7fc0u16; g.rows * g.weight_pitch];
    for row in 0..g.rows {
        pitched[row * g.weight_pitch..row * g.weight_pitch + g.columns]
            .copy_from_slice(&source[row * g.columns..(row + 1) * g.columns]);
    }
    let inputs: Vec<_> = (0..g.requests * g.columns).map(|_| random()).collect();
    let wh = upload(&source);
    let ph = upload(&pitched);
    let xh = upload(&inputs);
    let n = g.requests * g.rows;
    let flags = client.create_from_slice(u32::as_bytes(&[4]));
    let packed_flags = client.create_from_slice(u32::as_bytes(&[4]));
    let out = client.create_from_slice(u32::as_bytes(&vec![0u32; n]));
    let backing = client.create_from_slice(u32::as_bytes(&vec![0xdead_beefu32; n / 2 + 32]));
    let compact = backing.clone().offset_end(32 * 4);
    unsafe {
        Geometry {
            requests: g.requests,
            rows: g.rows,
            columns: g.columns,
            output_stride: g.rows,
        }
        .enqueue(&client, &wh, &xh, &out, &flags)
        .unwrap();
        g.enqueue::<false, 128, 4, 1, 0>(&client, &ph, &xh, &compact, &packed_flags)
            .unwrap();
    }
    let old = client.read_one(out).unwrap();
    let expected: Vec<_> = u32::from_bytes(&old)
        .chunks_exact(2)
        .map(|v| (v[0] >> 16) | (v[1] & 0xffff0000))
        .collect();
    let new = client.read_one(backing).unwrap();
    let actual = u32::from_bytes(&new);
    assert_eq!(&actual[..n / 2], &expected);
    assert_eq!(&actual[n / 2..], &[0xdead_beef; 32]);
    assert_eq!(u32::from_bytes(&client.read_one(flags).unwrap()), &[4]);
    assert_eq!(
        u32::from_bytes(&client.read_one(packed_flags.clone()).unwrap()),
        &[4]
    );

    let compact64 = client.empty(n * 2);
    unsafe {
        g.enqueue::<true, 64, 2, 1, 0>(&client, &ph, &xh, &compact64, &packed_flags)
            .unwrap();
    }
    assert_eq!(
        u32::from_bytes(&client.read_one(compact64).unwrap()),
        &expected
    );
    assert_eq!(
        u32::from_bytes(&client.read_one(packed_flags.clone()).unwrap()),
        &[4]
    );

    let streaming = client.empty(n * 2);
    unsafe {
        g.enqueue::<true, 64, 2, 1, STREAM_WEIGHTS>(&client, &ph, &xh, &streaming, &packed_flags)
            .unwrap();
    }
    assert_eq!(
        u32::from_bytes(&client.read_one(streaming).unwrap()),
        &expected
    );
    // Same full-K primitive, independently pitched unequal sibling shapes.
    let second = PackedGeometry {
        rows: 18,
        weight_pitch: 160,
        ..g
    };
    let mut data = vec![0x7fc0u16; second.rows * second.weight_pitch];
    for row in data.chunks_exact_mut(second.weight_pitch) {
        for v in &mut row[..second.columns] {
            *v = random();
        }
    }
    let peer = upload(&data);
    for (tile, stream, tiles) in [
        (64, false, 1),
        (128, false, 1),
        (64, true, 1),
        (64, false, 2),
    ] {
        let p0 = client.empty(n * 2);
        let p1 = client.empty(second.requests * second.rows * 2);
        let status = client.create_from_slice(u32::as_bytes(&[0x40]));
        unsafe {
            if tile == 64 {
                second
                    .enqueue::<true, 64, 2, 1, 0>(&client, &peer, &xh, &p1, &status)
                    .unwrap();
            } else {
                second
                    .enqueue::<true, 128, 4, 1, 0>(&client, &peer, &xh, &p1, &status)
                    .unwrap();
            }
        }
        let expected1 = client.read_one(p1.clone()).unwrap();
        unsafe {
            let args = [&ph, &peer, &xh, &status];
            let output = PairOutput::Packed([&p0, &p1]);
            if stream {
                enqueue_vector_pair::<64, 2, 1, STREAM_WEIGHTS>(&client, [g, second], args, output)
                    .unwrap();
            } else if tiles == 2 {
                enqueue_vector_pair::<64, 2, 2, 0>(&client, [g, second], args, output).unwrap();
            } else if tile == 64 {
                enqueue_vector_pair::<64, 2, 1, 0>(&client, [g, second], args, output).unwrap();
            } else {
                enqueue_vector_pair::<128, 4, 1, 0>(&client, [g, second], args, output).unwrap();
            }
        }
        assert_eq!(u32::from_bytes(&client.read_one(p0).unwrap()), &expected);
        assert_eq!(&client.read_one(p1).unwrap()[..], &expected1[..]);
        let stride = g.rows + second.rows + 8;
        let out = client.create_from_slice(u32::as_bytes(&vec![0xdead_beef; g.requests * stride]));
        unsafe {
            let args = [&ph, &peer, &xh, &status];
            let output = PairOutput::Widened {
                output: &out,
                stride,
                offset: 4,
            };
            if stream {
                enqueue_vector_pair::<64, 2, 1, STREAM_WEIGHTS>(&client, [g, second], args, output)
                    .unwrap();
            } else if tiles == 2 {
                enqueue_vector_pair::<64, 2, 2, 0>(&client, [g, second], args, output).unwrap();
            } else if tile == 64 {
                enqueue_vector_pair::<64, 2, 1, 0>(&client, [g, second], args, output).unwrap();
            } else {
                enqueue_vector_pair::<128, 4, 1, 0>(&client, [g, second], args, output).unwrap();
            }
        }
        let result = client.read_one(out).unwrap();
        let word = |p: &[u32], i: usize| ((p[i / 2] >> (16 * (i % 2))) & 0xffff) << 16;
        for (row, actual) in u32::from_bytes(&result).chunks_exact(stride).enumerate() {
            assert_eq!(&actual[..4], &[0xdead_beef; 4]);
            assert_eq!(&actual[stride - 4..], &[0xdead_beef; 4]);
            for j in 0..g.rows {
                assert_eq!(actual[4 + j], word(&expected, row * g.rows + j));
            }
            for j in 0..second.rows {
                assert_eq!(
                    actual[4 + g.rows + j],
                    word(u32::from_bytes(&expected1), row * second.rows + j)
                );
            }
        }
        assert_eq!(u32::from_bytes(&client.read_one(status).unwrap()), &[0x40]);
    }

    // Direct widening keeps the exact packed result and only writes its columns.
    let stride = g.rows + 12;
    let offset = 4;
    let widened_words = g.requests * stride;
    let guard = 0xdead_beefu32;
    for tile in [16, 64, 128] {
        let backing = client.create_from_slice(u32::as_bytes(&vec![guard; widened_words + 32]));
        let widened = backing.clone().offset_end(32 * 4);
        let wide_flags = client.create_from_slice(u32::as_bytes(&[4]));
        unsafe {
            assert!(
                g.enqueue_widened::<false, 128, 4, 1, 0>(
                    &client,
                    [&ph, &xh, &widened, &wide_flags],
                    stride,
                    13
                )
                .is_err()
            );
            if tile == 128 {
                g.enqueue_widened::<true, 128, 4, 1, 0>(
                    &client,
                    [&ph, &xh, &widened, &wide_flags],
                    stride,
                    offset,
                )
                .unwrap();
            } else if tile == 64 {
                g.enqueue_widened::<true, 64, 2, 1, 0>(
                    &client,
                    [&ph, &xh, &widened, &wide_flags],
                    stride,
                    offset,
                )
                .unwrap();
            } else {
                g.enqueue_widened::<false, 128, 4, 1, 0>(
                    &client,
                    [&ph, &xh, &widened, &wide_flags],
                    stride,
                    offset,
                )
                .unwrap();
            }
        }
        let actual = client.read_one(backing).unwrap();
        let actual = u32::from_bytes(&actual);
        for (row, values) in u32::from_bytes(&old).chunks_exact(g.rows).enumerate() {
            let start = row * stride;
            assert_eq!(&actual[start..start + offset], &[guard; 4]);
            assert_eq!(&actual[start + offset..start + offset + g.rows], values);
            assert!(
                actual[start + offset + g.rows..start + stride]
                    .iter()
                    .all(|v| *v == guard)
            );
        }
        assert_eq!(&actual[widened_words..], &[guard; 32]);
        assert_eq!(u32::from_bytes(&client.read_one(wide_flags).unwrap()), &[4]);
    }

    // Finite inputs with overflowing accumulation still fail the native flight.
    let input = upload(&vec![0x7f7f; g.requests * g.columns]);
    let weights = upload(&vec![0x7f7f; g.rows * g.weight_pitch]);
    let status = client.create_from_slice(u32::as_bytes(&[4]));
    let output = client.create_from_slice(u32::as_bytes(&vec![0u32; n / 2]));
    unsafe {
        g.enqueue::<true, 128, 4, 1, 0>(&client, &weights, &input, &output, &status)
            .unwrap();
    }
    assert_eq!(
        u32::from_bytes(&client.read_one(status).unwrap()),
        &[4 | crate::program_kernels::NONFINITE_VALUE]
    );
    println!("PACKED_FULL_K_PASS pitched=true tails=true sticky_status=true");
}

#[test]
#[ignore = "physical qualified gfx1151 cyclic K pair"]
fn staggered_pair_preserves_independent_matrix_order_and_columns() {
    let device = cubecl::hip::AmdDevice::default();
    let observed = cubecl::hip::observe_device(device.clone()).unwrap();
    assert_eq!(observed.arch_name, "gfx1151");
    assert_eq!(
        observed.physical.pci_address,
        Some("0000:c6:00.0".parse().unwrap())
    );
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
    let client = HipRuntime::client(&device);
    let g = PackedGeometry {
        requests: 8,
        rows: 512,
        columns: 2048,
        weight_pitch: 2112,
    };
    let upload = |xs: &[u16]| {
        let words: Vec<_> = xs
            .chunks_exact(2)
            .map(|v| u32::from(v[0]) | (u32::from(v[1]) << 16))
            .collect();
        client.create_from_slice(u32::as_bytes(&words))
    };
    let mut seed = 177u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        ((seed & 0x807f) | ((110 + (seed >> 8) % 35) << 7)) as u16
    };
    let matrices = [(); 2].map(|_| {
        let mut w = vec![0x7fc0u16; g.rows * g.weight_pitch];
        for row in w.chunks_exact_mut(g.weight_pitch) {
            for v in &mut row[..g.columns] {
                *v = random();
            }
        }
        w
    });
    let mut x: Vec<_> = (0..g.requests * g.columns).map(|_| random()).collect();
    x[..g.columns].fill(0x3f80);
    let weights = matrices.each_ref().map(|w| upload(w));
    let input = upload(&x);
    let stride = 2 * g.rows + 12;
    let offset = 4;
    let count = g.requests * stride;
    let guard = 0xdeadbeefu32;
    let actual = client.create_from_slice(u32::as_bytes(&vec![guard; count + 32]));
    let expected = client.create_from_slice(u32::as_bytes(&vec![guard; count + 32]));
    let out = actual.clone().offset_end(128);
    let reference = expected.clone().offset_end(128);
    let flags = [(); 2].map(|_| client.create_from_slice(u32::as_bytes(&[4])));
    unsafe {
        assert!(
            g.enqueue_staggered_pair(
                &client,
                [&weights[0], &weights[1], &input, &out, &flags[0]],
                stride,
                13
            )
            .is_err()
        );
        g.enqueue_staggered_pair(
            &client,
            [&weights[0], &weights[1], &input, &out, &flags[0]],
            stride,
            offset,
        )
        .unwrap();
        // Independently rotate each logical 128-row tile's operands, then
        // use the original sequential K16 primitive, including its epilogue.
        let tile = PackedGeometry { rows: 128, ..g };
        for (member, matrix) in matrices.iter().enumerate() {
            for first in (0..g.rows).step_by(tile.rows) {
                let start = first;
                let mut w =
                    matrix[first * g.weight_pitch..(first + tile.rows) * g.weight_pitch].to_vec();
                for row in w.chunks_exact_mut(g.weight_pitch) {
                    row[..g.columns].rotate_left(start);
                }
                let mut rotated = x.clone();
                for row in rotated.chunks_exact_mut(g.columns) {
                    row.rotate_left(start);
                }
                tile.enqueue_widened::<false, 128, 4, 1, 0>(
                    &client,
                    [&upload(&w), &upload(&rotated), &reference, &flags[1]],
                    stride,
                    offset + member * g.rows + first,
                )
                .unwrap();
            }
        }
    }
    let a = client.read_one(actual).unwrap();
    let b = client.read_one(expected).unwrap();
    assert_eq!(a, b);
    for row in u32::from_bytes(&a)[..count].chunks_exact(stride) {
        assert!(row[..offset].iter().all(|&v| v == guard));
        assert!(row[offset + 2 * g.rows..].iter().all(|&v| v == guard));
    }
    assert_eq!(&u32::from_bytes(&a)[count..], &[guard; 32]);
    for h in flags {
        assert_eq!(u32::from_bytes(&client.read_one(h).unwrap()), &[4]);
    }
}

#[test]
fn cyclic_projection_geometry_retains_complete_k_wrap() {
    let geometry = PackedGeometry {
        requests: 8,
        rows: 3584,
        columns: 1024,
        weight_pitch: 1088,
    };
    assert!(geometry.check_vector::<true, 128, 4, 1, CYCLIC_K>().is_ok());
    assert!(
        geometry
            .check_vector::<true, 128, 4, 1, STREAM_CYCLIC>()
            .is_ok()
    );
    assert!(
        PackedGeometry {
            columns: 3072,
            weight_pitch: 3136,
            ..geometry
        }
        .check_vector::<true, 128, 4, 1, CYCLIC_K>()
        .is_err()
    );
    assert!(
        PackedGeometry {
            columns: 5120,
            weight_pitch: 5184,
            ..geometry
        }
        .check_vector::<true, 128, 4, 1, STREAM_CYCLIC>()
        .is_ok()
    );
}
