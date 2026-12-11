//! Physical bit-transport differential. Never copy or log a device pointer.
use super::Handle;
use crate::resident_program::bf16_projection::{arg, grid, pack, threads};
use cubecl::prelude::*;

// Reduce mismatches on device. In particular, never read the pointer-table allocation
// to the host, even if a broken pack wrote a pointer in one of its guard regions.
#[cube(launch_unchecked)]
fn compare_words(actual: &[u32], expected: &[u32], errors: &[Atomic<u32>], tag: u32) {
    let i = ABSOLUTE_POS;
    if i < expected.len() {
        let word = actual[i];
        if word != expected[i] {
            errors[0].fetch_or(tag);
        }
    }
}

fn span(h: &Handle, start: usize, count: usize) -> Handle {
    let end = ((start + count) * 4) as u64;
    assert!(end <= h.size_in_used());
    h.clone()
        .offset_start((start * 4) as u64)
        .offset_end(h.size_in_used() - end)
}

fn isolated_x2_client() -> cubecl::client::Client {
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
    let device = cubecl::device::AmdDevice::new(0);
    let physical = cubecl::hip::observe_device(device.clone()).unwrap();
    assert_eq!(physical.arch_name, "gfx1151");
    assert_eq!(
        physical.physical.pci_address,
        Some("0000:c6:00.0".parse().unwrap())
    );
    cubecl::Device::Hip(device).client()
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "isolated physical X2 gfx1151 embedding gather differential"]
fn prompt_gather_matches_selected_bf16_words_and_sticky_status() {
    use crate::program_kernels::{INVALID_REDUCTION, NONFINITE_VALUE, VIEW_OUT_OF_BOUNDS};
    use crate::resident_program::bf16_projection::gather_prompt_rows;

    let client = isolated_x2_client();
    let upload = |v: &[u32]| client.create_from_slice(u32::as_bytes(v));
    const PITCH: usize = WIDTH + 16;
    const WIDTH: usize = 66; // two packed values per word, partial last workgroup
    let mut source: [[u16; WIDTH]; 4] =
        std::array::from_fn(|row| std::array::from_fn(|col| 0x3e00 + (row * WIDTH + col) as u16));
    source[0][0..2].copy_from_slice(&[0, 0x8000]);
    source[3][WIDTH - 2..].copy_from_slice(&[0xff80, 0x7fc5]);
    let packed: Vec<_> = source
        .as_flattened()
        .chunks_exact(2)
        .map(|p| u32::from(p[0]) | (u32::from(p[1]) << 16))
        .collect();
    let packed: Vec<_> = packed
        .chunks_exact(WIDTH / 2)
        .flat_map(|row| {
            row.iter()
                .copied()
                .chain(std::iter::repeat_n(0x7fc07fc0u32, (PITCH - WIDTH) / 2))
        })
        .collect();
    let matrix = upload(&packed);
    for (ids, flags) in [
        ([2, 0, 2, 1], 0),
        ([1, 3, 3, 0], NONFINITE_VALUE),
        ([0, 4, 2, u32::MAX], INVALID_REDUCTION),
        ([3, u32::MAX, 0, 3], INVALID_REDUCTION | NONFINITE_VALUE),
    ] {
        let tokens = upload(&ids);
        const GUARD: u32 = 0xdead_beef;
        let output = upload(&[GUARD; 4 * WIDTH + 32]);
        let status = upload(&[VIEW_OUT_OF_BOUNDS]);
        unsafe {
            gather_prompt_rows::launch_unchecked(
                &client,
                CubeCount::Static(WIDTH.div_ceil(32) as u32, ids.len() as u32, 1),
                threads(),
                arg(&matrix, packed.len()),
                arg(&tokens, ids.len()),
                arg(&output, ids.len() * WIDTH),
                arg(&status, 1),
                source.len(),
                WIDTH,
                PITCH,
            );
        }
        let bytes = client.read_one(output).unwrap();
        let (active, guard) = u32::from_bytes(&bytes).split_at(ids.len() * WIDTH);
        assert_eq!(guard, &[GUARD; 32]);
        for (&id, actual) in ids.iter().zip(active.chunks_exact(WIDTH)) {
            let row = source.get(id as usize).copied().unwrap_or([0; WIDTH]);
            assert_eq!(actual, row.map(|word| u32::from(word) << 16), "id={id}");
        }
        assert_eq!(
            u32::from_bytes(&client.read_one(status).unwrap()),
            &[VIEW_OUT_OF_BOUNDS | flags]
        );
        // Same physical row gather with actual committed packet bindings.
        // A disagreeing host ID cannot authorize a different device token.
        let expected = upload(&ids);
        let actual_ids = [ids[0], ids[1], ids[2], ids[3] ^ 1];
        let handles = actual_ids.map(|id| upload(&[id]));
        let output = upload(&[GUARD; 4 * WIDTH + 32]);
        let status = upload(&[VIEW_OUT_OF_BOUNDS]);
        unsafe {
            crate::resident_program::bf16_projection::gather_committed_rows::launch_unchecked(
                &client,
                CubeCount::Static(WIDTH.div_ceil(32) as u32, 4, 1),
                threads(),
                arg(&matrix, packed.len()),
                arg(&expected, 4),
                handles.iter().map(|h| arg(h, 1)).collect(),
                arg(&output, 4 * WIDTH),
                arg(&status, 1),
                source.len(),
                WIDTH,
                PITCH,
            );
        }
        let bytes = client.read_one(output).unwrap();
        let (active, guard) = u32::from_bytes(&bytes).split_at(4 * WIDTH);
        assert_eq!(guard, &[GUARD; 32]);
        let mut flags = INVALID_REDUCTION;
        for (i, actual) in active.chunks_exact(WIDTH).enumerate() {
            let row = if i == 3 {
                None
            } else {
                source.get(ids[i] as usize)
            };
            if row.is_none() {
                flags |= INVALID_REDUCTION;
            }
            let row = row.copied().unwrap_or([0; WIDTH]);
            if row.iter().any(|b| b & 0x7f80 == 0x7f80) {
                flags |= NONFINITE_VALUE;
            }
            assert_eq!(actual, row.map(|word| u32::from(word) << 16));
        }
        assert_eq!(
            u32::from_bytes(&client.read_one(status).unwrap()),
            &[VIEW_OUT_OF_BOUNDS | flags]
        );
    }
}

#[test]
#[ignore = "isolated physical X2 gfx1151 projection pack differential"]
fn pair_pack_matches_original_bits_and_sticky_status() {
    let client = isolated_x2_client();
    let upload = |v: &[u32]| client.create_from_slice(u32::as_bytes(v));
    const P: usize = 37; // packed u32 words: full first workgroup, 5 active lanes in second
    const G: usize = 32; // guards cover even a full unpredicated tail
    const PLANE: usize = 16;
    const GUARD: u32 = 0x655a_2bb2;
    const SEED: u32 = 0x40; // distinct from invalid-input 1 and nonfinite-output 2
    let guards = upload(&[GUARD; G]);
    let weight_words = [[0x3780_3f80; PLANE], [0xc080_3b80; PLANE]];
    let weights = weight_words.map(|v| upload(&v));
    for (name, fault) in [
        ("finite", None),
        ("low-even", Some((64, 0x3f80_0100))),
        ("low-odd", Some((73, 0xbf80_0001))),
        ("inf-even", Some((72, 0xff80_0000))),
        ("nan-odd", Some((65, 0x7fc5_0000))),
    ] {
        let finite = [
            0u32,
            0x8000_0000,
            0x0001_0000,
            0x8001_0000,
            0x0080_0000,
            0x7f7f_0000,
            0x3f81_0000,
        ];
        let mut input: Vec<u32> = (0..2 * P).map(|i| finite[i % finite.len()]).collect();
        if let Some((i, bits)) = fault {
            input[i] = bits;
        }
        let mut expected = vec![GUARD; P + 2 * G];
        for (dst, ab) in expected[G..G + P].iter_mut().zip(input.chunks_exact(2)) {
            *dst = (ab[0] >> 16) | (ab[1] & 0xffff_0000);
        }
        let mut padded_input = vec![GUARD; 2 * (P + 2 * G)];
        padded_input[2 * G..2 * (G + P)].copy_from_slice(&input);
        let input = span(&upload(&padded_input), 2 * G, 2 * P);
        let [old, new] = [(); 2].map(|_| upload(&[GUARD; P + 2 * G]));
        let mut initial_status = [GUARD; 2 * G + 1];
        initial_status[G] = SEED;
        let [s0, s1] = [(); 2].map(|_| upload(&initial_status));
        let mut plane_words = [GUARD; 2 * G + 2 * PLANE];
        plane_words[G..G + PLANE].fill(0x1212_3456);
        plane_words[G + PLANE..G + 2 * PLANE].fill(0xcdcd_6789);
        let y = upload(&plane_words);
        let table = upload(&[GUARD; 2 * G + 12]); // six u64 pointers; inspect ONLY outer guards
        // Exact views of initialized, disjoint ranges on one stream; raw production launcher
        // must take the two plane addresses without modifying either plane's contents.
        unsafe {
            pack::launch_unchecked(
                &client,
                grid(P),
                threads(),
                arg(&input, 2 * P),
                arg(&span(&old, G, P), P),
                arg(&span(&s0, G, 1), 1),
            );
            super::pack(
                &client,
                &input,
                &span(&new, G, P),
                &span(&s1, G, 1),
                weights.each_ref(),
                [&span(&y, G, PLANE), &span(&y, G + PLANE, PLANE)],
                &span(&table, G, 12),
            )
            .unwrap();
        }
        let errors = upload(&[0]);
        let check = |a: &Handle, b: &Handle, tag: u32| {
            assert_eq!(a.size_in_used(), b.size_in_used());
            let n = a.size_in_used() as usize / 4;
            // SAFETY: exact u32 extents, independent one-word initialized OR destination.
            unsafe {
                compare_words::launch_unchecked(
                    &client,
                    grid(n),
                    threads(),
                    arg(a, n),
                    arg(b, n),
                    arg(&errors, 1),
                    tag,
                );
            }
        };
        check(&new, &old, 1);
        check(&old, &upload(&expected), 2);
        check(&s1, &s0, 4);
        initial_status[G] = SEED | u32::from(fault.is_some());
        check(&s0, &upload(&initial_status), 8);
        check(&y, &upload(&plane_words), 16);
        check(&span(&table, 0, G), &guards, 32);
        check(&span(&table, G + 12, G), &guards, 64);
        for (weight, words) in weights.iter().zip(&weight_words) {
            check(weight, &upload(words), 128);
        }
        assert_eq!(
            u32::from_bytes(&client.read_one(errors).unwrap()),
            &[0],
            "{name}: pack/expected/status/expected-status/planes/table-head/table-tail/weights mask"
        );
    }
}

#[test]
fn pair_preserves_member_pitches_and_one_shared_input() {
    use cubecl::hip::{ROCBLAS_WORKSPACE_BYTES, RocBlasGemm};
    let pair = RocBlasGemm::bf16_strided(32, 64, 1, 80).unwrap();
    assert_eq!(
        pair.pair_extents().unwrap(),
        [128, 5120, 5120, 64, 64, 48, ROCBLAS_WORKSPACE_BYTES]
    );
    assert!(RocBlasGemm::new(1, 64, 7).unwrap().pair_extents().is_err());
    // An explicit nonbatched solution cannot silently become a stock pair.
    let stock = RocBlasGemm::bf16_strided(3584, 1024, 122, 1088).unwrap();
    let ordered = stock.reference64_region().unwrap();
    assert_eq!(ordered.extents().unwrap(), stock.extents().unwrap());
    assert!(ordered.pair_extents().is_err());
    let wide = RocBlasGemm::bf16_strided(5120, 6144, 256, 6208).unwrap();
    assert_eq!(
        wide.reference64_region().unwrap().extents().unwrap(),
        wide.extents().unwrap()
    );
    let stock = RocBlasGemm::bf16_strided(2048, 6144, 256, 6208).unwrap();
    assert!(stock.stock_prefill_equivalent().is_none());
    let ordered = stock.reference64_region().unwrap();
    assert_eq!(ordered.extents().unwrap(), stock.extents().unwrap());
    assert!(ordered.pair_extents().is_err());
    assert!(wide.stock_prefill_equivalent().is_none());
    for (m, k, pitch) in [
        (1024, 2048, 2112),
        (1024, 3584, 3584),
        (2048, 1024, 1088),
        (3584, 1024, 1088),
        (4096, 1024, 1088),
        (6144, 1024, 1088),
    ] {
        for rows in [129, 255, 256, 257, 511, 512] {
            let op = RocBlasGemm::bf16_strided(m, k, rows, pitch).unwrap();
            assert_eq!(
                op.reference64_region().unwrap().extents().unwrap(),
                op.extents().unwrap()
            );
        }
    }
    for rows in [129, 255, 257, 511, 512] {
        assert!(
            RocBlasGemm::bf16_strided(5120, 6144, rows, 6208)
                .unwrap()
                .reference64_region()
                .is_none()
        );
    }
    let stock = RocBlasGemm::bf16_strided(17408, 5120, 512, 5184).unwrap();
    let equivalent = stock.stock_prefill_equivalent().unwrap();
    assert_eq!(equivalent.extents().unwrap(), stock.extents().unwrap());
    assert!(equivalent.pair_extents().is_err());
    for (m, k, n, pitch) in [
        (5120, 17408, 512, 17472),
        (17408, 5120, 511, 5184),
        (17408, 5120, 512, 5120),
    ] {
        assert!(
            RocBlasGemm::bf16_strided(m, k, n, pitch)
                .unwrap()
                .stock_prefill_equivalent()
                .is_none()
        );
    }
    // Small live extents can still exceed the per-LD instruction bound.
    for (m, ld) in [(2, 1 << 24), (1 << 24, 64)] {
        assert!(
            RocBlasGemm::bf16_strided(m, 64, 2, ld)
                .unwrap()
                .pair_extents()
                .is_err()
        );
    }
    assert!(
        RocBlasGemm::bf16_strided(2, 64, 1, (1 << 24) - 1)
            .unwrap()
            .pair_extents()
            .is_ok()
    );
    assert!(
        RocBlasGemm::f32_batched(32, 64, 8, 2, false, false)
            .unwrap()
            .pair_extents()
            .is_err()
    );
}
