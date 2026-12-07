use super::*;
use cubecl::server::Handle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    EmptyPrior,
    Cached,
    BadDecay,
    Bf16Overflow,
}

fn approved_client() -> cubecl::client::Client {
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
    cubecl::Device::Hip(device).client()
}

#[test]
#[ignore = "physical source GDN differential on approved X2 gfx1151 only"]
fn private_decode_matches_source() {
    let client = approved_client();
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
        let native_next = client.empty(4 * STATE);
        let native_core = client.empty(4 * VALUES);
        let native_status = client.create_from_slice(&seed.to_ne_bytes());
        unsafe {
            crate::hip::gdn::enqueue_cached(
                &client,
                HEADS,
                PREFIX,
                std::slice::from_ref(&prior),
                std::slice::from_ref(&native_next),
                [
                    &decay,
                    &key,
                    &packed,
                    &beta,
                    &query,
                    &native_core,
                    &native_status,
                ],
            )
            .unwrap();
        }
        let (state, output) = (read(next), read(core));
        exact("next", &state, &read(reference_next));
        exact("core", &output, &read(reference_core));
        exact("native next", &read(native_next), &state);
        exact("native core", &read(native_core), &output);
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
        assert_eq!(read(native_status), [expected], "{case:?} native status");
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

#[test]
#[ignore = "physical packed prefill private-root transport on approved X2 gfx1151 only"]
fn packed_gdn_private_state_transport_matches_reference() {
    use crate::source_gdn::chunk::{gather_prior, state_epilogue, state_epilogue_members};
    const B: usize = 8;
    const H: usize = 2;
    const S: usize = H * 16384;
    const GUARD: usize = 64;
    const CANARY: u32 = 0xdead_beef;
    const SEED: u32 = 0x40;
    let client = approved_client();
    let upload = |v: &[u32]| client.create_from_slice(u32::as_bytes(v));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let arg = |h: &Handle| unsafe {
        BufferArg::from_raw_parts(h.clone(), (h.size_in_used() / 4) as usize)
    };
    let interior = |h: &Handle| {
        h.clone()
            .offset_start((GUARD * 4) as u64)
            .offset_end((GUARD * 4) as u64)
    };
    let grid = CubeCount::Static((S / 32) as u32, B as u32, 1);
    let dim = CubeDim::new_1d(32);
    let decays: Vec<_> = (1..=B * H).map(|v| (v as f32 / 32.0).to_bits()).collect();
    let decay = upload(&decays);
    // Check each stage's sticky certificate independently, not just final refusal.
    for (bad_prior, bad_product) in [(false, false), (true, false), (false, true)] {
        let mut roots = vec![vec![CANARY; GUARD + S + GUARD]; B];
        for (b, root) in roots.iter_mut().enumerate() {
            for (i, word) in root[GUARD..GUARD + S].iter_mut().enumerate() {
                *word = ((1 + b * 13 + i % 89) as f32 / 32.0).to_bits();
            }
            root[GUARD] = (-0.0f32).to_bits();
            root[GUARD + 1] = 1; // transport must not flush subnormals
        }
        if bad_prior {
            roots[B - 1][GUARD + S - 1] = 0xffc0_1234; // preserve NaN payload on gather
        }
        let prior: Vec<_> = roots.iter().map(|v| upload(v)).collect();
        let dense: Vec<_> = roots
            .iter()
            .flat_map(|v| v[GUARD..GUARD + S].iter().copied())
            .collect();
        let status = upload(&[SEED]);
        let packed = upload(&vec![CANARY; B * S + 2 * GUARD]);
        unsafe {
            gather_prior::launch_unchecked(
                &client,
                grid.clone(),
                dim,
                prior.iter().map(|h| arg(&interior(h))).collect(),
                arg(&interior(&packed)),
                arg(&status),
            );
        }
        let check = |words: &[u32], n: usize| {
            assert!(
                words[..GUARD]
                    .iter()
                    .chain(&words[GUARD + n..])
                    .all(|&x| x == CANARY)
            );
        };
        let gathered = read(packed.clone());
        check(&gathered, B * S);
        assert_eq!(&gathered[GUARD..GUARD + B * S], &dense);
        assert_eq!(
            read(status.clone()),
            [SEED | if bad_prior { NONFINITE_VALUE } else { 0 }]
        );
        let mut increment: Vec<_> = (0..B * S)
            .map(|i| ((i % 97) as f32 / -64.0).to_bits())
            .collect();
        if bad_product {
            increment[B * S - 1] = f32::INFINITY.to_bits();
        }
        let product = upload(&increment);
        let reference = upload(&increment);
        let reference_status = upload(&[SEED]);
        let next: Vec<_> = (0..B)
            .map(|_| upload(&vec![CANARY; S + 2 * GUARD]))
            .collect();
        unsafe {
            state_epilogue::launch_unchecked(
                &client,
                CubeCount::Static((B * S / 32) as u32, 1, 1),
                dim,
                arg(&interior(&packed)),
                arg(&decay),
                arg(&reference),
                arg(&reference_status),
            );
            state_epilogue_members::launch_unchecked(
                &client,
                grid.clone(),
                dim,
                arg(&interior(&packed)),
                arg(&decay),
                arg(&product),
                next.iter().rev().map(|h| arg(&interior(h))).collect(),
                arg(&status),
            );
        }
        let flags = [SEED
            | if bad_prior || bad_product {
                NONFINITE_VALUE
            } else {
                0
            }];
        assert_eq!(read(status), flags);
        assert_eq!(read(reference_status), flags);
        assert_eq!(read(product), increment);
        let expected = read(reference);
        for (b, h) in next.into_iter().rev().enumerate() {
            let words = read(h);
            check(&words, S);
            // Unpublished nonfinite result is unspecified; all unaffected lanes are exact.
            let n = S - usize::from((bad_prior || bad_product) && b == B - 1);
            assert_eq!(&words[GUARD..GUARD + n], &expected[b * S..b * S + n]);
        }
        for (h, original) in prior.into_iter().zip(roots) {
            assert_eq!(read(h), original);
        }
    }
}

#[test]
#[ignore = "physical private-root binding differential on approved X2 gfx1151 only"]
fn eight_private_tiles_match_singletons() {
    let client = approved_client();
    const B: usize = 8;
    const H: usize = 2;
    const W: usize = H * 128;
    const S: usize = W * 128;
    const PREFIX: usize = 256;
    const GUARD: usize = 64;
    const POISON: f32 = -99991.0;
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let arg =
        |h: &Handle| unsafe { BufferArg::from_raw_parts(h.clone(), h.size_in_used() as usize / 4) };
    let region = |h: &Handle, first: usize, n: usize| {
        let end = (first + n) as u64 * 4;
        h.clone()
            .offset_start(first as u64 * 4)
            .offset_end(h.size_in_used() - end)
    };
    let init = |n: usize, salt: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 31 + salt) % 241) as f32 - 120.0) / 256.0)
            .collect()
    };
    let mut key_words = init(B * W, 37);
    for row in key_words.chunks_exact_mut(W) {
        row[0] = 0.0;
    }
    let key = upload(&key_words);
    let query = upload(&init(B * W, 71));
    let activated = upload(&init(B * (PREFIX + W), 113));
    let beta = upload(&init(B * H, 217).iter().map(|b| b + 0.5).collect::<Vec<_>>());
    let words: Vec<_> = (0..B)
        .map(|m| {
            let mut v = init(S + 2 * GUARD, 17 * m);
            v[GUARD] = f32::MIN_POSITIVE;
            v
        })
        .collect();
    let prior: Vec<_> = words.iter().map(|v| upload(v)).collect();
    let p: Vec<_> = prior.iter().map(|h| region(h, GUARD, S)).collect();
    for fault in [false, true] {
        for native in [false, true] {
            let mut d = (0..B * H)
                .map(|i| (13 + i) as f32 / 32.0)
                .collect::<Vec<_>>();
            if fault {
                d[B * H - 1] = 1.25;
            }
            let decay = upload(&d);
            let next: Vec<_> = (0..B)
                .map(|_| upload(&vec![POISON; S + 2 * GUARD]))
                .collect();
            let n: Vec<_> = next.iter().map(|h| region(h, GUARD, S)).collect();
            let core_owner = upload(&vec![POISON; B * W + 2 * GUARD]);
            let core = region(&core_owner, GUARD, B * W);
            let seed = 0x40u32;
            let flags = || client.create_from_slice(&seed.to_ne_bytes());
            let status = flags();
            if native {
                unsafe {
                    crate::hip::gdn::enqueue_cached(
                        &client,
                        H,
                        PREFIX,
                        &p,
                        &n,
                        [&decay, &key, &activated, &beta, &query, &core, &status],
                    )
                    .unwrap();
                }
            } else {
                unsafe {
                    cached_update_members::launch_unchecked(
                        &client,
                        CubeCount::Static((H * 4) as u32, B as u32, 1),
                        CubeDim::new_1d(256),
                        arg(&p[0]),
                        p[1..].iter().map(arg).collect(),
                        arg(&decay),
                        arg(&key),
                        arg(&activated),
                        arg(&beta),
                        arg(&query),
                        arg(&n[0]),
                        n[1..].iter().map(arg).collect(),
                        arg(&core),
                        arg(&status),
                        PREFIX as u32,
                    );
                }
            }
            let core_bits = read(core_owner);
            let check_guard = |bits: &[u32], n: usize| {
                assert!(
                    bits[..GUARD]
                        .iter()
                        .chain(&bits[GUARD + n..])
                        .all(|&w| w == POISON.to_bits())
                );
            };
            check_guard(&core_bits, B * W);
            let mut expected_flags = seed;
            for m in 0..B {
                let reference_next = client.empty(S * 4);
                let reference_core = client.empty(W * 4);
                let reference_status = flags();
                unsafe {
                    cached_update_tile::launch_unchecked(
                        &client,
                        CubeCount::Static((H * 4) as u32, 1, 1),
                        CubeDim::new_1d(256),
                        arg(&p[m]),
                        arg(&region(&decay, m * H, H)),
                        arg(&region(&key, m * W, W)),
                        arg(&region(&activated, m * (PREFIX + W) + PREFIX, W)),
                        arg(&region(&beta, m * H, H)),
                        arg(&region(&query, m * W, W)),
                        arg(&reference_next),
                        arg(&reference_core),
                        arg(&reference_status),
                    );
                }
                let actual = read(next[m].clone());
                check_guard(&actual, S);
                assert_eq!(&actual[GUARD..GUARD + S], read(reference_next));
                assert_eq!(
                    &core_bits[GUARD + m * W..GUARD + (m + 1) * W],
                    read(reference_core)
                );
                assert_eq!(
                    read(prior[m].clone()),
                    words[m].iter().map(|f| f.to_bits()).collect::<Vec<_>>()
                );
                expected_flags |= read(reference_status)[0];
            }
            assert_eq!(read(status), [expected_flags]);
            assert_eq!(
                expected_flags,
                seed | if fault { NONFINITE_VALUE } else { 0 }
            );
        }
    }
}
