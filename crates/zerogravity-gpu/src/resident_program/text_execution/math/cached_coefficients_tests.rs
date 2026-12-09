use super::{arg, cached_coefficients, dim, grid};
use crate::{
    program_kernels::NONFINITE_VALUE, source_sigmoid, source_standalone_exp::normal_vector,
};
use cubecl::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    TailWitness,
    PackedA,
    Bias,
    HighA,
    LowA,
    NanA,
    LogRange,
    Overflow,
}

#[test]
#[ignore = "physical two-stage cached coefficient differential on approved X2 gfx1151"]
fn cached_coefficients_match_five_private_stages() {
    use Fault::*;
    assert_eq!(std::env::var("ZG_SOURCE_GDN_GFX1151").as_deref(), Ok("1"));
    let pci = std::path::Path::new("/sys/bus/pci/devices/0000:c6:00.0");
    for (field, expected) in [("vendor", "0x1002"), ("device", "0x1586")] {
        assert_eq!(
            std::fs::read_to_string(pci.join(field)).unwrap().trim(),
            expected
        );
    }
    let device = cubecl::device::AmdDevice::new(0);
    let physical = cubecl::hip::preflight_physical(device.clone()).unwrap();
    assert_eq!(physical.pci_address, Some("0000:c6:00.0".parse().unwrap()));
    let client = cubecl::Device::Hip(device).client();
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let [normal, tables, ..] = super::super::tables();
    let normal = client.create_from_slice(&normal);
    let tables = client.create_from_slice(&tables);
    let poison = 0x5a5a1234;
    let buffer = |words| client.create_from_slice(u32::as_bytes(&vec![poison; words + 32]));

    for heads in [16usize, 32, 48] {
        for rows in [1usize, 2, 4, 8] {
            for fault in [
                None,
                TailWitness,
                PackedA,
                Bias,
                HighA,
                LowA,
                NanA,
                LogRange,
                Overflow,
            ] {
                if fault != None && fault != TailWitness && (heads, rows) != (48, 2) {
                    continue;
                }
                let mut bias: Vec<_> = (0..heads).map(|h| (h as f32 - 24.) / 37.).collect();
                let mut a_log: Vec<_> = (0..heads).map(|h| (h as f32 - 19.) / 32.).collect();
                bias[..4].copy_from_slice(&[-0., 0., -0., 0.]);
                a_log[..4].copy_from_slice(&[-0., 0., 87., -87.]);
                let mut packed = vec![0.; 2 * heads * rows];
                for (row, ba) in packed.chunks_exact_mut(2 * heads).enumerate() {
                    for h in 0..heads {
                        let i = row * heads + h;
                        ba[h] = ((17 * i % 251) as f32 - 125.) / 16.;
                        ba[heads + h] = ((19 * i % 197) as f32 - 93.) / 16.;
                    }
                    ba[..2].copy_from_slice(&[0., -0.]);
                    // Exact log_decay = -87, -0 (with |A_log|=87 still accepted).
                    ba[heads..heads + 4].copy_from_slice(&[-0., 87., -87., -128.]);
                }
                let last = (rows - 1) * 2 * heads;
                match fault {
                    None => (),
                    TailWitness => {
                        // Deliberately not BF16: flag it, but the rounded sigmoid
                        // straddles a BF16 midpoint on vector vs scalar exp.
                        for h in [0, heads - 1] {
                            packed[last + h] = f32::from_bits(0xc075b603);
                        }
                    }
                    PackedA => packed[last + heads + 4] = f32::from_bits(1),
                    Bias => bias[4] = f32::NEG_INFINITY,
                    HighA => a_log[4] = 87.0f32.next_up(),
                    LowA => a_log[4] = (-87.0f32).next_down(),
                    NanA => a_log[4] = f32::NAN,
                    LogRange => bias[1] = 87.0f32.next_up() - 87.,
                    Overflow => packed[last + heads + 2] = 128.,
                }
                let bias = upload(&bias);
                let a_log = upload(&a_log);
                let seed = if rows == 1 { 0 } else { 0x40 };
                let run = |ba: &[f32], members, staged| {
                    let n = heads * members;
                    let packed = upload(ba);
                    let status = client.create_from_slice(u32::as_bytes(&[seed]));
                    let [logs, beta, decay] = [(); 3].map(|_| buffer(n));
                    let shifted = buffer(n * 2);
                    if staged {
                        assert_eq!(members, 1);
                        let a_exp = buffer(heads);
                        let input = buffer(heads);
                        unsafe {
                            normal_vector::launch_unchecked(
                                &client,
                                grid(heads),
                                dim(),
                                arg(&a_log, heads),
                                arg(&normal, 256),
                                arg(&a_exp, heads),
                                arg(&status, 1),
                                heads,
                            );
                            super::super::kernels::coefficients::launch_unchecked(
                                &client,
                                grid(heads),
                                dim(),
                                arg(&packed, 2 * heads),
                                arg(&bias, heads),
                                arg(&a_exp, heads),
                                arg(&input, heads),
                                arg(&logs, heads),
                                arg(&status, 1),
                                1u32,
                                heads,
                                true,
                            );
                            source_sigmoid::call_shift::launch_unchecked(
                                &client,
                                grid(heads),
                                dim(),
                                arg(&input, heads),
                                arg(&tables, 72),
                                arg(&shifted, heads),
                                heads as u32,
                            );
                            source_sigmoid::call::launch_unchecked(
                                &client,
                                grid(heads),
                                dim(),
                                arg(&input, heads),
                                arg(&tables, 72),
                                arg(&shifted, heads),
                                arg(&beta, heads),
                                arg(&status, 1),
                                heads as u32,
                            );
                            normal_vector::launch_unchecked(
                                &client,
                                grid(heads),
                                dim(),
                                arg(&logs, heads),
                                arg(&normal, 256),
                                arg(&decay, heads),
                                arg(&status, 1),
                                heads,
                            );
                        }
                    } else {
                        assert_eq!(
                            cached_coefficients(
                                &client, &packed, &bias, &a_log, &normal, &tables, &logs, &shifted,
                                &beta, &decay, &status, heads, members
                            )
                            .unwrap(),
                            2
                        );
                    }
                    let words =
                        [(logs, n), (shifted, 2 * n), (beta, n), (decay, n)].map(|(h, words)| {
                            let bits = read(h);
                            assert!(bits[words..].iter().all(|&v| v == poison));
                            bits[..words].to_vec()
                        });
                    (words, read(status)[0])
                };
                let (actual, flags) = run(&packed, rows, false);
                let mut expected_flags = seed;
                for (row, ba) in packed.chunks_exact(2 * heads).enumerate() {
                    let (expected, private_flags) = run(ba, 1, true);
                    expected_flags |= private_flags;
                    for (actual, expected) in actual.iter().zip(expected) {
                        let w = expected.len();
                        assert_eq!(
                            &actual[row * w..(row + 1) * w],
                            &expected,
                            "{row}/{rows} heads={heads} {fault:?}"
                        );
                    }
                }
                assert_eq!(flags, expected_flags);
                assert_eq!(
                    flags,
                    seed | if fault == None { 0 } else { NONFINITE_VALUE }
                );
                if fault == None {
                    assert_eq!(actual[0][1], (-87.0f32).to_bits());
                    assert_eq!(actual[0][3], (-0.0f32).to_bits());
                    assert_ne!(actual[3][1], 0); // -87 accepted, not refused
                } else if fault == LogRange {
                    assert_eq!(actual[3][1], 0); // first value below -87: +0 and sticky flag
                } else if fault == TailWitness {
                    for h in [0, heads - 1] {
                        let vector = h < heads / 32 * 32;
                        assert_eq!(
                            actual[2][(rows - 1) * heads + h],
                            if vector { 0x3cad0000 } else { 0x3cac0000 }
                        );
                    }
                }
            }
        }
    }
}
