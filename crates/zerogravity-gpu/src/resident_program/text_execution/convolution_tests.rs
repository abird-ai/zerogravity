use super::{
    kernels,
    math::{arg, dim, grid},
};
use crate::program_kernels::NONFINITE_VALUE;
use cubecl::prelude::*;

#[test]
#[ignore = "physical temporal Conv4 differential on approved X2 gfx1151 only"]
fn temporal_convolution_rows_match_source() {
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
    let table_words: Vec<_> = zerogravity_core::numerics::sleef::silu_bf16_words().collect();
    let table = client.create_from_slice(u32::as_bytes(&table_words));
    let dummy = upload(&[0.0]);

    // Ragged channels, unequal gate width, distinct token / tap / channel data.
    const C: usize = 67;
    const G: usize = 19;
    const STRIDE: usize = C + G;
    const HISTORY: usize = C * 4;
    let data = |i: usize| ((17 * i % 251) as f32 - 125.0) / 64.0;
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Fault {
        None,
        Input,
        Gate,
        Weight,
        Prior,
        InitialSign,
        Overflow,
    }
    let mut members = Vec::new();
    for (member, (rows, initialized, fault, seed)) in [
        (2, false, Fault::None, 0),
        (3, true, Fault::None, 0x40),
        (4, true, Fault::None, 0),
        (47, true, Fault::None, 0),
        (5, true, Fault::Input, 0x40),
        (5, true, Fault::Gate, 0x40),
        (5, true, Fault::Weight, 0x40),
        (5, true, Fault::Prior, 0x40),
        (2, false, Fault::InitialSign, 0x40),
        (5, true, Fault::Overflow, 0),
    ]
    .into_iter()
    .map(|case| (None, case))
    .chain((0..8).map(|m| (Some(m), (3, true, Fault::None, 0x40))))
    {
        let salt = 13 * member.unwrap_or(0);
        let mut packed: Vec<_> = (0..rows * STRIDE).map(|i| data(i + salt)).collect();
        let mut weights: Vec<_> = (1..=HISTORY).map(data).collect();
        let mut history = vec![0.0; HISTORY];
        if initialized {
            for (i, x) in history.iter_mut().enumerate() {
                *x = data(i + 7 + salt);
            }
            // Source left fold gives 1, pairwise products/sum would give 0.
            history[1..4].copy_from_slice(&[33554432.0, 1.0, -33554432.0]);
            history[4..8].fill(-0.0);
        }
        weights[..8].fill(1.0);
        weights[8..12].copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
        packed[0] = 1.0;
        for row in packed.chunks_exact_mut(STRIDE) {
            row[1] = -0.0;
            row[2] = f32::from_bits(0x0003_0000); // BF16 subnormal
            row[C] = -0.0;
        }
        let last = (rows - 1) * STRIDE;
        let bad = f32::from_bits(0x3f80_0001); // finite, not widened BF16
        match fault {
            Fault::None => (),
            Fault::Input => packed[last + C - 1] = bad,
            Fault::Gate => packed[last + STRIDE - 1] = bad,
            Fault::Weight => weights[HISTORY - 1] = bad,
            // Oldest prior tap is never consumed, but must still be checked.
            Fault::Prior => history[HISTORY - 4] = bad,
            Fault::InitialSign => history[HISTORY - 4] = -0.0,
            Fault::Overflow => {
                packed[last + C - 1] = f32::from_bits(0x7f7f_0000);
                weights[HISTORY - 1] = 2.0;
            }
        }
        let (input, weight) = (upload(&packed), upload(&weights));
        let lengths = [rows * C, rows * G, HISTORY];
        let [reference, candidate] = [false, true].map(|candidate| {
            let launch = if candidate {
                kernels::convolution_rows::launch_unchecked
            } else {
                kernels::convolution::launch_unchecked
            };
            let prior = upload(&history);
            let poison: f32 = if candidate { 10101.0 } else { -20202.0 };
            let outputs = lengths.map(|n| upload(&vec![poison; n + 128]));
            let status = client.create_from_slice(u32::as_bytes(&[seed]));
            unsafe {
                launch(
                    &client,
                    grid(if candidate {
                        rows.div_ceil(kernels::CONV_TILE_ROWS) * C
                    } else {
                        C
                    }),
                    dim(),
                    arg(&input, packed.len()),
                    arg(&prior, HISTORY),
                    arg(&weight, HISTORY),
                    arg(&outputs[0], lengths[0]),
                    arg(&outputs[1], lengths[1]),
                    arg(&outputs[2], HISTORY),
                    arg(&status, 1),
                    if candidate {
                        arg(&table, table_words.len())
                    } else {
                        arg(&dummy, 1)
                    },
                    rows as u32,
                    u32::from(initialized),
                    C,
                    G,
                    candidate,
                );
            }
            let expected = seed
                | if fault == Fault::None {
                    0
                } else {
                    NONFINITE_VALUE
                };
            assert_eq!(
                read(status),
                [expected],
                "{rows}/{fault:?} candidate={candidate} status"
            );
            assert_eq!(
                read(prior),
                history.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{rows}/{fault:?} candidate={candidate} prior"
            );
            let mut words = outputs.map(read);
            for (field, n) in words.iter_mut().zip(lengths) {
                assert!(
                    field[n..].iter().all(|&b| b == poison.to_bits()),
                    "{rows}/{fault:?} candidate={candidate} output overrun"
                );
                field.truncate(n);
            }
            words
        });
        // Independently replay the FIFO
        // and split gate words directly from the original packed rows.
        for (c, frame) in history.chunks_exact(4).enumerate() {
            let mut taps: [u32; 4] = std::array::from_fn(|i| frame[i].to_bits());
            for row in packed.chunks_exact(STRIDE) {
                taps.rotate_left(1);
                taps[3] = row[c].to_bits();
            }
            assert_eq!(
                candidate[2][c * 4..c * 4 + 4],
                taps,
                "{rows}/{fault:?} history channel {c}"
            );
        }
        for (t, row) in packed.chunks_exact(STRIDE).enumerate() {
            for (g, x) in row[C..].iter().enumerate() {
                assert_eq!(
                    candidate[1][t * G + g],
                    x.to_bits(),
                    "{rows}/{fault:?} gate[{t},{g}]"
                );
            }
        }
        assert_eq!(
            candidate[0][0], 0x3f3b_0000,
            "{rows}/{fault:?} BF16 SiLU(1)"
        );
        if member.is_some() {
            members.push((packed, history, candidate.clone(), weight));
        }
        for ((field, a), b) in ["activated", "gate", "proposed"]
            .into_iter()
            .zip(reference)
            .zip(candidate)
        {
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                assert_eq!(*a, b, "{rows}/{fault:?} {field}[{i}]: {a:08x} vs {b:08x}");
            }
        }
    }

    // Three frames retain one actual prior tap in every candidate. Compare the
    // grouped launch against the private temporal outputs just certified above.
    let b = members.len();
    let rows = 3;
    let packed: Vec<_> = members.iter().flat_map(|m| m.0.iter().copied()).collect();
    let input = upload(&packed);
    for bad in [false, true] {
        if bad {
            // Unused oldest tap on a nonzero member must still set sticky status.
            members[b - 1].1[HISTORY - 4] = f32::from_bits(0x3f80_0001);
        }
        let priors: Vec<_> = members.iter().map(|m| upload(&m.1)).collect();
        let poison = -10101.0f32;
        let next: Vec<_> = (0..b)
            .map(|_| upload(&vec![poison; HISTORY + 32]))
            .collect();
        let a = upload(&vec![poison; b * rows * C]);
        let z = upload(&vec![poison; b * rows * G]);
        let flags = client.create_from_slice(u32::as_bytes(&[0x40]));
        unsafe {
            kernels::convolution_rows_members::launch_unchecked(
                &client,
                CubeCount::Static(C.div_ceil(32) as u32, b as u32, 1),
                dim(),
                arg(&input, packed.len()),
                arg(&priors[0], HISTORY),
                priors[1..].iter().map(|p| arg(p, HISTORY)).collect(),
                arg(&members[0].3, HISTORY),
                arg(&a, b * rows * C),
                arg(&z, b * rows * G),
                arg(&next[b - 1], HISTORY),
                next[..b - 1]
                    .iter()
                    .rev()
                    .map(|n| arg(n, HISTORY))
                    .collect(),
                arg(&flags, 1),
                arg(&table, table_words.len()),
                rows as u32,
                1u32,
                C,
                G,
                true,
            );
        }
        assert_eq!(read(flags), [0x40 | if bad { NONFINITE_VALUE } else { 0 }]);
        let (a, z) = (read(a), read(z));
        for (m, (p, n)) in priors.into_iter().zip(next.into_iter().rev()).enumerate() {
            let (n, expected) = (read(n), &members[m].2);
            assert_eq!(&a[m * rows * C..(m + 1) * rows * C], expected[0]);
            assert_eq!(&z[m * rows * G..(m + 1) * rows * G], expected[1]);
            assert_eq!(&n[..HISTORY], expected[2]);
            assert!(n[HISTORY..].iter().all(|&x| x == poison.to_bits()));
            assert_eq!(
                read(p),
                members[m].1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}
