use super::{
    kernels,
    math::{arg, dim, grid},
};
use crate::program_kernels::{INVALID_REDUCTION, NONFINITE_VALUE};
use crate::resident_program::bf16_projection::{compact_ffn::silu_mul_pack, pack, widen_columns};
use cubecl::prelude::*;

#[test]
#[ignore = "physical compact BF16 FFN differential on isolated X2 gfx1151"]
fn compact_ffn_matches_staged_words_and_flags() {
    assert_eq!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network")
    );
    let device = cubecl::device::AmdDevice::new(0);
    let info = cubecl::hip::observe_device(device.clone()).unwrap();
    assert_eq!(info.arch_name, "gfx1151");
    assert_eq!(
        info.physical.pci_address,
        Some("0000:c6:00.0".parse().unwrap())
    );
    let client = cubecl::Device::Hip(device).client();
    let upload = |xs: &[u32]| client.create_from_slice(u32::as_bytes(xs));
    let table: Vec<_> = zerogravity_core::numerics::sleef::silu_bf16_words().collect();
    let table_mem = upload(&table);
    // Odd workgroup tail; each row and both halves of each packed word differ.
    const W: usize = 66;
    const ROWS: usize = 3;
    const N: usize = W * ROWS;
    const PAIRS: usize = N / 2;
    const GUARD: u32 = 0xdead_beef;
    let compact = |x: &[u16]| {
        upload(
            &x.chunks_exact(2)
                .map(|p| u32::from(p[0]) | u32::from(p[1]) << 16)
                .collect::<Vec<_>>(),
        )
    };
    for (gate_word, up_word, expected_flags) in [
        (0x8000, 0x3f80, 0),                   // negative zero
        (0x7f7f, 0x4000, 1 | NONFINITE_VALUE), // finite operands, overflowing product
        (0xbf80, 0x7fc5, 1 | NONFINITE_VALUE),
    ] {
        let mut gate: Vec<_> = (0..N)
            .map(|i| (0x3c00 + (i * 17 % 1550) as u16) | ((i as u16 & 1) << 15))
            .collect();
        let mut up: Vec<_> = (0..N)
            .map(|i| (0x3980 + (i * 7 % 1000) as u16) | ((i as u16 % 3 == 0) as u16) << 15)
            .collect();
        gate[..4].copy_from_slice(&[0x8000, 0, 0x0001, 0x8001]);
        gate[N - 1] = gate_word;
        up[N - 1] = up_word;
        let (gate, up) = (compact(&gate), compact(&up));
        for lookup in [false, true] {
            let run = |fused| {
                let status = upload(&[INVALID_REDUCTION]); // independent sticky bit
                let backing = upload(&vec![GUARD; PAIRS + 32]);
                // Both pack kernels use the binding extent. Bind the same checked
                // prefix as production; read the whole backing to detect overruns.
                let out = super::math::subview(&backing, 0, PAIRS * 4).unwrap();
                unsafe {
                    if fused {
                        silu_mul_pack::launch_unchecked(
                            &client,
                            grid(PAIRS),
                            dim(),
                            arg(&gate, PAIRS),
                            arg(&up, PAIRS),
                            arg(&out, PAIRS),
                            arg(&status, 1),
                            arg(&table_mem, table.len()),
                            lookup,
                        );
                    } else {
                        let interleaved = upload(&vec![GUARD; 2 * N]);
                        let product = upload(&vec![GUARD; N]);
                        for (input, offset) in [(&gate, 0), (&up, W)] {
                            widen_columns::launch_unchecked(
                                &client,
                                CubeCount::Static(W.div_ceil(32) as u32, ROWS as u32, 1),
                                dim(),
                                arg(input, PAIRS),
                                arg(&interleaved, 2 * N),
                                arg(&status, 1),
                                W as u32,
                                (2 * W) as u32,
                                offset as u32,
                            );
                        }
                        kernels::silu_mul::launch_unchecked(
                            &client,
                            grid(N),
                            dim(),
                            arg(&interleaved, 2 * N),
                            arg(&product, N),
                            arg(&status, 1),
                            arg(&table_mem, table.len()),
                            ROWS as u32,
                            W,
                            lookup,
                        );
                        pack::launch_unchecked(
                            &client,
                            grid(PAIRS),
                            dim(),
                            arg(&product, N),
                            arg(&out, PAIRS),
                            arg(&status, 1),
                        );
                    }
                }
                let bytes = client.read_one(backing).unwrap();
                let words = u32::from_bytes(&bytes);
                assert_eq!(&words[PAIRS..], &[GUARD; 32]);
                assert_eq!(
                    u32::from_bytes(&client.read_one(status).unwrap()),
                    &[INVALID_REDUCTION | expected_flags]
                );
                words[..PAIRS].to_vec()
            };
            assert_eq!(
                run(true),
                run(false),
                "lookup={lookup}, gate={gate_word:04x}, up={up_word:04x}"
            );
        }
    }
}

#[test]
#[ignore = "physical paired BF16 output placement differential on isolated X2 gfx1151"]
fn paired_projection_placement_matches_staged_words_and_flags() {
    use crate::resident_program::bf16_projection::widen_columns_pair;
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
    let device = cubecl::device::AmdDevice::new(0);
    let info = cubecl::hip::observe_device(device.clone()).unwrap();
    assert_eq!(info.arch_name, "gfx1151");
    assert_eq!(
        info.physical.pci_address,
        Some("0000:c6:00.0".parse().unwrap())
    );
    let client = cubecl::Device::Hip(device).client();
    let upload = |xs: &[u32]| client.create_from_slice(u32::as_bytes(xs));
    const ROWS: usize = 3;
    const A: usize = 66;
    const B: usize = 34;
    const OFFSET: usize = 4;
    const STRIDE: usize = A + B + OFFSET + 6;
    const N: usize = ROWS * STRIDE;
    const GUARD: u32 = 0xdead_beef;
    let compact = |width: usize, seed: usize| {
        let mut bf16: Vec<_> = (0..ROWS * width)
            .map(|i| (0x3900 + ((i * seed) % 1700) as u16) | ((i as u16 & 1) << 15))
            .collect();
        bf16[..6].copy_from_slice(&[0, 0x8000, 1, 0x8001, 0x7f80, 0x7fc5]);
        let words = bf16
            .chunks_exact(2)
            .map(|p| u32::from(p[0]) | u32::from(p[1]) << 16)
            .collect::<Vec<_>>();
        (upload(&words), bf16)
    };
    let (a, aw) = compact(A, 17);
    let (b, bw) = compact(B, 23);
    let run = |paired| {
        let status = upload(&[INVALID_REDUCTION]);
        let backing = upload(&vec![GUARD; N + 32]);
        let out = super::math::subview(&backing, 0, N * 4).unwrap();
        unsafe {
            if paired {
                widen_columns_pair::launch_unchecked(
                    &client,
                    CubeCount::Static((A + B).div_ceil(32) as u32, ROWS as u32, 1),
                    dim(),
                    arg(&a, ROWS * A / 2),
                    arg(&b, ROWS * B / 2),
                    arg(&out, N),
                    arg(&status, 1),
                    A as u32,
                    B as u32,
                    STRIDE as u32,
                    OFFSET as u32,
                );
            } else {
                for (input, width, offset) in [(&a, A, OFFSET), (&b, B, OFFSET + A)] {
                    widen_columns::launch_unchecked(
                        &client,
                        CubeCount::Static(width.div_ceil(32) as u32, ROWS as u32, 1),
                        dim(),
                        arg(input, ROWS * width / 2),
                        arg(&out, N),
                        arg(&status, 1),
                        width as u32,
                        STRIDE as u32,
                        offset as u32,
                    );
                }
            }
        }
        let bytes = client.read_one(backing).unwrap();
        let words = u32::from_bytes(&bytes);
        let mut expected = vec![GUARD; N + 32];
        for row in 0..ROWS {
            for (width, offset, values) in [(A, OFFSET, &aw), (B, OFFSET + A, &bw)] {
                for col in 0..width {
                    expected[row * STRIDE + offset + col] =
                        u32::from(values[row * width + col]) << 16;
                }
            }
        }
        assert_eq!(words, expected);
        assert_eq!(
            u32::from_bytes(&client.read_one(status).unwrap()),
            &[INVALID_REDUCTION | NONFINITE_VALUE]
        );
    };
    run(false);
    run(true);
}

#[test]
fn compact_ffn_requires_exclusive_intermediates() {
    use super::cohort::projections::exclusive_ffn_edges;
    use zerogravity_core::accelerator::program::{PlanNode, PlanOperation, ValueId, ValueLifetime};

    let nodes = [0, 1, 2].map(|i| {
        PlanNode::new(
            String::new(),
            PlanOperation::Contiguous,
            vec![ValueId(i)],
            vec![ValueId(i + 1)],
            None,
        )
    });
    let start = 9;
    let lives = [
        ValueLifetime {
            producer: 0,
            last_use: start,
        },
        ValueLifetime {
            producer: start,
            last_use: start + 1,
        },
        ValueLifetime {
            producer: start + 1,
            last_use: start + 2,
        },
        ValueLifetime {
            producer: start + 2,
            last_use: start + 4,
        },
    ];
    assert!(exclusive_ffn_edges(start, &nodes, &lives));
    for value in [1, 2] {
        let mut live = lives;
        live[value].last_use += 1; // another consumer still needs the widened row
        assert!(!exclusive_ffn_edges(start, &nodes, &live));
    }
    let mut other = nodes;
    other[2].inputs[0] = ValueId(0);
    assert!(!exclusive_ffn_edges(start, &other, &lives));
}
