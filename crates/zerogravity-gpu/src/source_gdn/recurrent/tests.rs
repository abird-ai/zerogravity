use super::*;
use cubecl::server::Handle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    EmptyPrior,
    Cached,
    BadDecay,
    Bf16Overflow,
}

#[test]
#[ignore = "physical source GDN differential on approved X2 gfx1151 only"]
fn private_decode_matches_source() {
    // Same opt-in as the chunk GDN diagnostic. Bind the selected adapter,
    // not just the presence of a particular PCI card, before requesting a client.
    assert_eq!(std::env::var("ZG_SOURCE_GDN_GFX1151").as_deref(), Ok("1"));
    let pci = std::path::Path::new("/sys/bus/pci/devices/0000:c6:00.0");
    assert_eq!(
        std::fs::read_to_string(pci.join("vendor")).unwrap().trim(),
        "0x1002"
    );
    assert_eq!(
        std::fs::read_to_string(pci.join("device")).unwrap().trim(),
        "0x1586"
    );
    let device = cubecl::device::AmdDevice::new(0);
    let physical = cubecl::hip::preflight_physical(device.clone()).unwrap();
    assert_eq!(physical.pci_address, Some("0000:c6:00.0".parse().unwrap()));
    let client = cubecl::Device::Hip(device).client();

    const W: usize = 128;
    const HEADS: usize = 2;
    const VALUES: usize = HEADS * W;
    const STATE: usize = VALUES * W;
    const KH: usize = 1;
    const PREFIX: usize = KH * 2 * W;
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let arg = |h: &Handle| unsafe {
        // All handles (including the value subview) contain only 32-bit words.
        BufferArg::from_raw_parts(h.clone(), (h.size_in_used() / 4) as usize)
    };
    let grid = |n: usize| CubeCount::Static(n.div_ceil(32) as u32, 1, 1);
    let dim = || CubeDim::new_1d(32);

    // EmptyPrior exercises the cached ABI with an empty state. True initial
    // chunk/prefill has different source arithmetic and does not use this kernel.
    for case in [
        Case::EmptyPrior,
        Case::Cached,
        Case::BadDecay,
        Case::Bf16Overflow,
    ] {
        let mut input = vec![0.0; STATE];
        let mut k = vec![0.0; VALUES];
        let mut q = vec![0.0; VALUES];
        let mut activated = vec![8.0; PREFIX + VALUES];
        let v = &mut activated[PREFIX..];
        v[..W].fill(0.0);
        // Coordinate-varying dense second head catches head/tile/stride aliases.
        for j in 0..W {
            k[W + j] = ((17 * j % 37) as f32 - 18.0) / 127.0;
            q[W + j] = ((7 * j % 41) as f32 - 20.0) / 2047.0;
            v[W + j] = ((11 * j % 47) as f32 - 23.0) / 16.0;
            if case != Case::EmptyPrior {
                for i in 0..W {
                    input[(W + i) * W + j] = ((31 * i + j) as f32 - 1957.0) / 3331.0;
                }
            }
        }
        k[3] = 0.8;
        for i in [0, 16, 17] {
            k[i] = 0.125;
        }
        for i in [1, 18, 19] {
            q[i] = 1.0 / 32.0;
        }
        v[W - 1] = 2.5;
        q[3] = 1.0 / 64.0;
        if case != Case::EmptyPrior {
            // Opposing terms in *different* 16-key groups; flattening either
            // reduction keeps the half-ULP that the second subtotal must lose.
            for (i, term) in [(0, 16385.0), (16, -16385.0), (17, 1.0 / 1024.0)] {
                input[i * W] = term * 8.0;
            }
            for (i, term) in [(1, 16385.0), (18, -16385.0), (19, 1.0 / 1024.0)] {
                input[i * W + 1] = term * 32.0;
            }
            input[W + 2] = f32::from_bits(0x3f81_8000) * 32.0;
            input[W + 3] = f32::from_bits(0x3f80_8000) * 32.0;
            input[W + 4] = f32::from_bits(1);
            input[2 * W + 5] = -0.0;
            input[3 * W + 5] = 1.0; // Produces 1 - (0.8 * 0.8), not an FMA.
        }
        if case == Case::Cached {
            // Two normal operands, subnormal decay product; a zero key leaves
            // it observable in next even on devices that flush native products.
            input[W * W] = f32::MIN_POSITIVE;
            k[W] = 0.0;
        }
        if case == Case::Bf16Overflow {
            // No nonfinite inputs or intermediate FP32 results. Only rounding
            // the final query reduction to BF16 turns this column into +inf.
            k[..W].fill(0.0);
            q[..W].fill(1.0 / 128.0);
            for i in 0..W {
                input[i * W + 6] = f32::MAX;
            }
        }
        let prior = upload(&input);
        let (key, query, packed) = (upload(&k), upload(&q), upload(&activated));
        let value = packed.clone().offset_start((PREFIX * 4) as u64);
        let d = if case == Case::BadDecay { 1.25 } else { 1.0 };
        let (decay, beta) = (upload(&[d, 0.73]), upload(&[1.0, 0.75]));
        let decayed = client.empty(4 * STATE);
        let memory = client.empty(4 * VALUES);
        let delta = client.empty(4 * VALUES);
        let reference_next = client.empty(4 * STATE);
        let reference_core = client.empty(4 * VALUES);
        let next = upload(&vec![f32::NAN; STATE]);
        let core = upload(&vec![f32::NAN; VALUES]);
        // Exercise clean flags and preservation of an unrelated bit on failure.
        let seed = if case == Case::BadDecay { 0x40u32 } else { 0 };
        let reference_status = client.create_from_slice(&seed.to_ne_bytes());
        let status = client.create_from_slice(&seed.to_ne_bytes());

        // Same five source kernels as ordinary single-row decode. Distinct
        // outputs/status on each side; all private allocations live to readback.
        unsafe {
            super::decayed::launch_unchecked(
                &client,
                grid(STATE),
                dim(),
                arg(&prior),
                arg(&decay),
                arg(&decayed),
                arg(&reference_status),
                STATE,
                false,
            );
            key_reduce::launch_unchecked(
                &client,
                grid(VALUES),
                dim(),
                arg(&decayed),
                arg(&key),
                arg(&memory),
                arg(&reference_status),
                VALUES,
                false,
            );
            super::delta::launch_unchecked(
                &client,
                grid(VALUES),
                dim(),
                arg(&packed),
                arg(&memory),
                arg(&beta),
                arg(&delta),
                arg(&reference_status),
                1u32,
                KH,
                VALUES,
            );
            state_update::launch_unchecked(
                &client,
                grid(STATE),
                dim(),
                arg(&decayed),
                arg(&key),
                arg(&delta),
                arg(&packed),
                arg(&beta),
                arg(&reference_next),
                arg(&reference_status),
                KH,
                STATE,
                false,
            );
            key_reduce::launch_unchecked(
                &client,
                grid(VALUES),
                dim(),
                arg(&reference_next),
                arg(&query),
                arg(&reference_core),
                arg(&reference_status),
                VALUES,
                true,
            );
            cached_update_tile::launch_unchecked(
                &client,
                CubeCount::Static((HEADS * 4) as u32, 1, 1),
                CubeDim::new_1d(256),
                arg(&prior),
                arg(&decay),
                arg(&key),
                arg(&value),
                arg(&beta),
                arg(&query),
                arg(&next),
                arg(&core),
                arg(&status),
            );
        }
        let exact = |field: &str, actual: &[u32], expected: &[u32]| {
            assert_eq!(actual.len(), expected.len());
            for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(a, b, "{case:?} {field}[{i}]: {a:08x} vs {b:08x}");
            }
        };
        let (state, output) = (read(next), read(core));
        exact("next", &state, &read(reference_next));
        exact("core", &output, &read(reference_core));
        exact(
            "prior",
            &read(prior),
            &input.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        );
        let expected = match case {
            Case::BadDecay | Case::Bf16Overflow => seed | NONFINITE_VALUE,
            _ => seed,
        };
        assert_eq!(read(reference_status), [expected], "{case:?} source status");
        assert_eq!(read(status), [expected], "{case:?} candidate status");
        if case == Case::Cached {
            assert_eq!(state[3 * W], 0, "memory subtotal");
            assert_eq!(output[1], 0, "query subtotal");
            assert_eq!(&output[2..4], &[0x3f82_0000, 0x3f80_0000], "BF16 ties");
            assert_eq!(state[W + 4], 1, "retained subnormal");
            assert_eq!(
                state[W * W],
                (f32::MIN_POSITIVE * 0.73).to_bits(),
                "decay underflow"
            );
            assert_eq!(state[2 * W + 5], 0x8000_0000, "negative zero");
            assert_eq!(state[3 * W + 5], 0x3eb8_51ea, "separate mul/add");
        }
        if case == Case::Bf16Overflow {
            assert_eq!(output[6], f32::INFINITY.to_bits());
        }
    }
}
