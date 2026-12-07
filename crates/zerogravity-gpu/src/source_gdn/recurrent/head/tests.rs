use super::*;
use crate::source_activation::gated_rows;
use crate::source_gdn::recurrent::{cached_update_members, cached_update_tile};
use crate::source_rms::kernels::region_row;
use cubecl::server::Handle;
use cubecl_common::profile::TimingMethod;
use futures_lite::future::block_on;

#[test]
#[ignore = "physical complete-head cached GDN differential and timing on X2"]
fn cached_head_gate_matches_tiled_recurrence() {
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
    const H: usize = 16;
    const W: usize = H * 128;
    const S: usize = W * 128;
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let read = |h: Handle| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let arg = |h: &Handle, n| unsafe { BufferArg::from_raw_parts(h.clone(), n) };
    let table = client.create_from_slice(u32::as_bytes(
        &zerogravity_core::numerics::sleef::silu_bf16_words().collect::<Vec<_>>(),
    ));
    let gamma = upload(
        &(0..128)
            .map(|j| ((j % 23) as f32 + 12.0) / 32.0)
            .collect::<Vec<_>>(),
    );
    let zero = upload(&[0.0]);
    for rows in [1usize, 8] {
        let priors: Vec<_> = (0..rows)
            .map(|r| {
                let mut data: Vec<_> = (0..S)
                    .map(|i| ((i * 31 + r * 17) % 4093) as f32 / 4096.0 - 0.5)
                    .collect();
                data[0] = f32::MIN_POSITIVE;
                data[1] = f32::from_bits(1);
                data[2] = -0.0;
                upload(&data)
            })
            .collect();
        let key = upload(
            &(0..rows * W)
                .map(|i| ((i * 17 % 97) as f32 - 48.0) / 509.0)
                .collect::<Vec<_>>(),
        );
        let query = upload(
            &(0..rows * W)
                .map(|i| ((i * 19 % 113) as f32 - 56.0) / 4093.0)
                .collect::<Vec<_>>(),
        );
        let activated = upload(
            &(0..rows * W * 3)
                .map(|i| ((i * 13 % 127) as f32 - 63.0) / 64.0)
                .collect::<Vec<_>>(),
        );
        let gate = upload(
            &(0..rows * W)
                .map(|i| ((i * 7 % 127) as f32 - 63.0) / 64.0)
                .collect::<Vec<_>>(),
        );
        let beta = upload(
            &(0..rows * H)
                .map(|i| 0.25 + ((i * 7) % 19) as f32 / 32.0)
                .collect::<Vec<_>>(),
        );
        let decay = upload(
            &(0..rows * H)
                .map(|i| 0.5 + ((i * 13) % 13) as f32 / 32.0)
                .collect::<Vec<_>>(),
        );
        let next: Vec<_> = (0..rows).map(|_| client.empty(S * 4)).collect();
        let fused: Vec<_> = (0..rows).map(|_| client.empty(S * 4)).collect();
        let core = client.empty(rows * W * 4);
        let norm = client.empty(rows * W * 4);
        let a = client.empty(rows * W * 4);
        let b = client.empty(rows * W * 4);
        let statuses = [(); 2].map(|_| client.create_from_slice(u32::as_bytes(&[0x40])));
        let launch = |candidate: bool| unsafe {
            if candidate {
                cached_head_gated::launch_unchecked(
                    &client,
                    CubeCount::Static(H as u32, rows as u32, 1),
                    CubeDim::new_1d(512),
                    arg(&priors[0], S),
                    priors[1..].iter().map(|h| arg(h, S)).collect(),
                    arg(&decay, rows * H),
                    arg(&key, rows * W),
                    arg(&activated, rows * 3 * W),
                    arg(&beta, rows * H),
                    arg(&query, rows * W),
                    arg(&fused[0], S),
                    fused[1..].iter().map(|h| arg(h, S)).collect(),
                    arg(&gate, rows * W),
                    arg(&gamma, 128),
                    arg(&table, 65536),
                    arg(&zero, 1),
                    arg(&b, rows * W),
                    arg(&statuses[1], 1),
                    (2 * W) as u32,
                    true,
                    true,
                );
            } else {
                if rows == 1 {
                    cached_update_tile::launch_unchecked(
                        &client,
                        CubeCount::Static((H * 4) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        arg(&priors[0], S),
                        arg(&decay, H),
                        arg(&key, W),
                        arg(&activated.clone().offset_start((2 * W * 4) as u64), W),
                        arg(&beta, H),
                        arg(&query, W),
                        arg(&next[0], S),
                        arg(&core, W),
                        arg(&statuses[0], 1),
                    );
                } else {
                    cached_update_members::launch_unchecked(
                        &client,
                        CubeCount::Static((H * 4) as u32, rows as u32, 1),
                        CubeDim::new_1d(256),
                        arg(&priors[0], S),
                        priors[1..].iter().map(|h| arg(h, S)).collect(),
                        arg(&decay, rows * H),
                        arg(&key, rows * W),
                        arg(&activated, rows * 3 * W),
                        arg(&beta, rows * H),
                        arg(&query, rows * W),
                        arg(&next[0], S),
                        next[1..].iter().map(|h| arg(h, S)).collect(),
                        arg(&core, rows * W),
                        arg(&statuses[0], 1),
                        (2 * W) as u32,
                    );
                }
                region_row::launch_unchecked(
                    &client,
                    CubeCount::Static((rows * H) as u32, 1, 1),
                    CubeDim::new_1d(128),
                    arg(&core, rows * W),
                    arg(&zero, 1),
                    arg(&gamma, 128),
                    arg(&norm, rows * W),
                    arg(&statuses[0], 1),
                    128,
                    3u32,
                );
                gated_rows::launch_unchecked(
                    &client,
                    CubeCount::Static((rows * W / 32) as u32, 1, 1),
                    CubeDim::new_1d(32),
                    arg(&norm, rows * W),
                    arg(&gate, rows * W),
                    arg(&a, rows * W),
                    arg(&statuses[0], 1),
                    arg(&table, 65536),
                    true,
                    true,
                );
            }
        };
        launch(false);
        launch(true);
        for (x, y) in next.iter().zip(&fused) {
            assert_eq!(read(x.clone()), read(y.clone()));
        }
        assert_eq!(read(a.clone()), read(b.clone()));
        for h in &statuses {
            assert_eq!(read(h.clone()), [0x40]);
        }
        for bf16_gamma in [true, false] {
            let expected = client.empty(rows * W * 4);
            let actual = client.empty(rows * W * 4);
            let packed = client.empty(rows * W * 2);
            let status = client.create_from_slice(u32::as_bytes(&[0x40]));
            unsafe {
                gated_rows::launch_unchecked(
                    &client,
                    CubeCount::Static((rows * W / 32) as u32, 1, 1),
                    CubeDim::new_1d(32),
                    arg(&norm, rows * W),
                    arg(&gate, rows * W),
                    arg(&expected, rows * W),
                    arg(&status, 1),
                    arg(&table, 65536),
                    bf16_gamma,
                    true,
                );
                crate::hip::ordered_rows::OrderedRows::gated_rms_packed(
                    &client,
                    rows * H,
                    bf16_gamma,
                    [&core, &gate, &gamma, &table, &zero],
                    [&actual, &packed],
                    &status,
                )
                .unwrap();
            }
            let words = read(expected);
            assert_eq!(read(actual), words);
            let expected: Vec<_> = words.iter().map(|&w| (w >> 16) as u16).collect();
            assert_eq!(
                u16::from_bytes(&client.read_one(packed).unwrap()),
                &expected
            );
            assert_eq!(read(status), [0x40]);
        }
        let mut samples = [Vec::new(), Vec::new()];
        for rep in 0..9 {
            for arm in if rep % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let event = client.profile_start().unwrap();
                launch(arm);
                let timing = client.profile_end(event).unwrap();
                assert_eq!(timing.timing_method(), TimingMethod::Device);
                samples[usize::from(arm)]
                    .push(block_on(timing.resolve()).unwrap().duration().as_secs_f64() * 1e6);
            }
        }
        for sample in &mut samples {
            sample.sort_by(f64::total_cmp);
        }
        println!(
            "GDN_HEAD_EXACT rows={rows} state_words={} output_words={} staged_us={:.3} fused_us={:.3}",
            rows * S,
            rows * W,
            samples[0][4],
            samples[1][4]
        );
    }
}
