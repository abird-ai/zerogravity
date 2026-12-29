use super::*;
use crate::source_gdn::recurrent::{cached_update_members, cached_update_tile};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_common::profile::TimingMethod;
use futures_lite::future::block_on;

#[test]
#[ignore = "physical ReferenceV1 FP32 GDN differential on X2"]
fn hip_f32_gdn_columns() -> Result<()> {
    use zerogravity_core::accelerator::GdnCoefficients;

    assert!(!cfg!(debug_assertions), "release only");
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
    let client = cubecl::Device::Hip(cubecl::device::AmdDevice::new(0)).client();
    assert!(crate::hip::gfx1151_wave32(&client, 128));
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let read = |h: &Handle| client.read_one(h.clone()).unwrap();
    let mut prior = vec![0.0; 128 * 128];
    let mut key = [0.0; 128];
    let mut value = [0.0; 128];
    let mut query = [0.0; 128];
    // Cancel the key dot. The first update is the original Q8_0 Standard
    // double-rounding counterexample; multiplication through FP64 fails.
    let [a, b, c] = [0xbbbcfe87, 0xbc11ad28, 0xbe674e13].map(f32::from_bits);
    prior[..2].fill(c);
    key[..2].copy_from_slice(&[a, -a]);
    value[0] = b;
    query[0] = 1.0;
    prior[128 + 31] = f32::from_bits(1);
    prior[128 + 127] = -0.0;
    prior[2 * 128] = 2.0;
    let mut expected = prior.clone();
    let mut result = [0.0; 128];
    zerogravity_model_qwen35::source_gdn_recurrent_step(
        &mut expected,
        &query,
        &key,
        &value,
        GdnCoefficients {
            gain: 1.0,
            beta: 1.0,
            scale: 0.125,
        },
        &mut result,
    )?;
    assert_eq!(expected[0].to_bits(), 0xbe6740a1);
    let previous = upload(&prior);
    let k = upload(&key);
    let v = upload(&value);
    let coeff = upload(&[1.0, 1.0, 0.125]);
    let next = client.empty(prior.len() * 4);
    let out = client.empty(query.len() * 4);
    let status = client.create_from_slice(u32::as_bytes(&[0x40]));
    let run = |q: &Handle| unsafe {
        enqueue_f32(
            &client,
            1,
            1,
            [&previous, q, &k, &v, &coeff, &next, &out, &status],
        )
    };
    assert!(run(&coeff).is_err());
    run(&upload(&query))?;
    assert_eq!(&read(&next)[..], f32::as_bytes(&expected));
    assert_eq!(&read(&out)[..], f32::as_bytes(&result));
    assert_eq!(&read(&status)[..], u32::as_bytes(&[0x40]));
    // Only the readout overflows. A later clean row must not erase its bit.
    let mut overflow = query;
    overflow[0] = f32::MAX;
    run(&upload(&overflow))?;
    run(&upload(&query))?;
    assert_eq!(
        &read(&status)[..],
        u32::as_bytes(&[0x40 | crate::program_kernels::NONFINITE_VALUE])
    );
    assert_eq!(&read(&previous)[..], f32::as_bytes(&prior));
    Ok(())
}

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
