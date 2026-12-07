use super::*;
use crate::source_gdn::recurrent::{cached_update_members, cached_update_tile};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_common::profile::TimingMethod;
use futures_lite::future::block_on;

#[test]
#[ignore = "physical native cached GDN differential and timing on X2"]
fn cached_gdn_matches_tiled_recurrence() {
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
    for rows in [1usize, 2, 4, 8] {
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
        let actual: Vec<_> = (0..rows).map(|_| client.empty(S * 4)).collect();
        let core = client.empty(rows * W * 4);
        let output = client.empty(rows * W * 4);
        let statuses = [(); 2].map(|_| client.create_from_slice(u32::as_bytes(&[0x40])));
        let reference = || unsafe {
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
        };
        let launch = |variant| unsafe {
            let operands = [
                &decay,
                &key,
                &activated,
                &beta,
                &query,
                &output,
                &statuses[1],
            ];
            macro_rules! run {
                ($c:literal, $r:literal) => {
                    match rows {
                        1 => CachedGdn::<1, $c, $r>::enqueue(
                            &client,
                            H,
                            2 * W,
                            &priors,
                            &actual,
                            operands,
                        ),
                        2 => CachedGdn::<2, $c, $r>::enqueue(
                            &client,
                            H,
                            2 * W,
                            &priors,
                            &actual,
                            operands,
                        ),
                        4 => CachedGdn::<4, $c, $r>::enqueue(
                            &client,
                            H,
                            2 * W,
                            &priors,
                            &actual,
                            operands,
                        ),
                        8 => CachedGdn::<8, $c, $r>::enqueue(
                            &client,
                            H,
                            2 * W,
                            &priors,
                            &actual,
                            operands,
                        ),
                        _ => unreachable!(),
                    }
                    .unwrap()
                };
            }
            match variant {
                0 => reference(),
                1 => run!(32, false),
                2 => run!(32, true),
                3 => run!(16, true),
                4 => run!(64, true),
                _ => unreachable!(),
            }
        };
        launch(0);
        let expected: Vec<_> = next.iter().cloned().map(read).collect();
        let expected_core = read(core.clone());
        let mut times = [0.0; 5];
        for variant in 1..5 {
            launch(variant);
            for (x, y) in actual.iter().zip(&expected) {
                let got = read(x.clone());
                assert_eq!(got.len(), y.len());
                assert!(
                    got == *y,
                    "state mismatch rows={rows} variant={variant} first={:?}",
                    got.iter().zip(y).position(|(a, b)| a != b)
                );
            }
            let got = read(output.clone());
            assert!(
                got == expected_core,
                "core mismatch rows={rows} variant={variant} first={:?}",
                got.iter().zip(&expected_core).position(|(a, b)| a != b)
            );
            for h in &statuses {
                assert_eq!(read(h.clone()), [0x40]);
            }
        }
        for variant in 0..5 {
            let mut samples = Vec::new();
            for _ in 0..9 {
                let event = client.profile_start().unwrap();
                for _ in 0..8 {
                    launch(variant);
                }
                let timing = client.profile_end(event).unwrap();
                assert_eq!(timing.timing_method(), TimingMethod::Device);
                samples
                    .push(block_on(timing.resolve()).unwrap().duration().as_secs_f64() * 1e6 / 8.0);
            }
            samples.sort_by(f64::total_cmp);
            times[variant] = samples[4];
        }
        println!(
            "GDN_CACHED_EXACT rows={rows} state_words={} output_words={} us [baseline,lds32,reg32,reg16,reg64]={times:?}",
            rows * S,
            rows * W
        );
    }
}
