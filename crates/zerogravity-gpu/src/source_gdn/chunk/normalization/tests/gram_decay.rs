//! Actual operator and retained scalar primitive, independent of model/schedule selection.
use crate::{program_kernels::NONFINITE_VALUE, source_gdn::chunk, source_standalone_exp::negative};
use cubecl::{prelude::*, server::Handle};
use zerogravity_core::accelerator::program::standalone_exp::{
    MKL_EXHA_EXP2_64_F64, MKL_EXHA_SSE2_EXP2_128,
};

#[cube(launch_unchecked)]
fn exp_probe(
    input: &[f32],
    normal: &[u32],
    rare: &[u64],
    out: &mut [f32],
    status: &[Atomic<u32>],
    #[comptime] bounded: bool,
) {
    let i = ABSOLUTE_POS;
    if i < input.len() {
        out[i] = if comptime!(bounded) {
            negative::bounded_lane(input[i], normal, rare, status)
        } else {
            negative::lane(input[i], normal, rare, status)
        };
    }
}

fn accepted_probes() -> Vec<f32> {
    let mut x = vec![0.0, -0.0, f32::NEG_INFINITY, -f32::MAX, -88.0, -104.0];
    // +/- 1 ULP around: negative subnormal/normal, tiny early exit and first
    // rounding below one, bounded/fallback cut, rare entry and gradual underflow.
    for b in [
        0x8000_0001,
        0x8080_0000,
        0xa000_0000,
        0xb280_0000,
        0xb300_0000,
        0xc280_0000,
        0xc2ae_ac4f,
        0xc2cf_f1b4,
    ] {
        x.extend([b - 1, b, b + 1].map(f32::from_bits));
    }
    // Every reduction table row, at centers and tie-to-even transitions,
    // both near zero and at a distant binary scale still inside [-64, 0].
    for base in [0, 90 * 128] {
        for j in 0..128 {
            for fraction in [0.0, 0.5] {
                let v = -((base + j) as f32 + fraction) / f32::from_bits(0x4338_aa3b);
                x.extend([v.next_down(), v, v.next_up().min(0.0)]);
            }
        }
    }
    x.extend([0xbcec_df1d, 0xbf24_61c6].map(f32::from_bits));
    x
}

#[test]
#[ignore = "physical padded Gram and bounded exp differential on approved X2 gfx1151 only"]
fn chunk_gram_decay_matches_original() {
    let client = super::approved_client();
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let flags = |seed| client.create_from_slice(u32::as_bytes(&[seed]));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let arg = |h: &Handle, n| unsafe { BufferArg::from_raw_parts(h.clone(), n) };
    let normal = client.create_from_slice(u32::as_bytes(MKL_EXHA_SSE2_EXP2_128.as_flattened()));
    let rare = client.create_from_slice(u64::as_bytes(MKL_EXHA_EXP2_64_F64.as_flattened()));
    let grid = |n: usize| CubeCount::Static(n.div_ceil(32) as u32, 1, 1);
    let dim = CubeDim::new_1d(32);

    // Separate launches per refusal: a neighboring bad lane must not supply its sticky bit.
    let invalid = [
        1,
        0x3280_0000,
        0x4280_0001,
        0x7f80_0000,
        0x7fc0_1234,
        0xff80_0001,
    ];
    for (xs, refusal) in std::iter::once((accepted_probes(), false))
        .chain(invalid.map(|b| (vec![f32::from_bits(b)], true)))
    {
        let n = xs.len();
        let input = upload(&xs);
        let [reference, candidate] = [false, true].map(|bounded| {
            let out = upload(&vec![if bounded { -7.0 } else { -9.0 }; n]);
            let status = flags(0x40);
            unsafe {
                exp_probe::launch_unchecked(
                    &client,
                    grid(n),
                    dim,
                    arg(&input, n),
                    arg(&normal, 256),
                    arg(&rare, 128),
                    arg(&out, n),
                    arg(&status, 1),
                    bounded,
                );
            }
            (read(out), read(status))
        });
        assert_eq!(
            candidate.1,
            reference.1,
            "exp flags x0={:08x}",
            xs[0].to_bits()
        );
        // The original positive-subnormal comparison may be device-mode sensitive;
        // require its *exact* flags and value above/below, not a new refusal policy.
        if xs[0].to_bits() != 1 {
            assert_eq!(
                reference.1,
                [0x40 | if refusal { NONFINITE_VALUE } else { 0 }],
                "original exp flags x0={:08x}",
                xs[0].to_bits()
            );
        }
        for (i, x) in xs.iter().enumerate() {
            assert_eq!(candidate.0[i], reference.0[i], "exp x={:08x}", x.to_bits());
        }
        if !refusal {
            // Independently captured original CPU words (normal_lane counterexamples).
            assert_eq!(&reference.0[n - 2..], &[0x3f78_b42a, 0x3f06_b38f]);
        }
    }

    for (rows, heads, masked_inf) in [
        (1usize, 16usize, None),
        (37, 32, None),
        (64, 48, None),
        (9, 16, Some(0)),
        (9, 16, Some(1)),
    ] {
        let m = heads * 64;
        let n = m * 64;
        let cumulative = upload(
            &(0..m)
                .map(|i| -((i % 64).min(rows - 1) as f32) * ((i / 64) as f32 + 0.375) / 13.0)
                .collect::<Vec<_>>(),
        );
        let pair = client.empty(n * 4);
        let [exponents, tail] = [(); 2].map(|_| client.empty(m * 4));
        let chunk_decay = client.empty(heads * 4);
        let seed = if rows == 64 { 0 } else { 0x50 };
        let status = [(); 2].map(|_| flags(seed));
        let dots = [0, 1].map(|plane| {
            (0..n)
                .map(|i| match i {
                    0 => -0.0,
                    1 => -3.0, // upper triangle must still multiply by +0, not write +0
                    2 if masked_inf == Some(plane) => f32::INFINITY,
                    _ if i % 19 == 0 => f32::from_bits(0x8000_0003),
                    _ => ((i * (17 + plane) % 257) as f32 - 128.0) / 19.0,
                })
                .collect::<Vec<_>>()
        });
        let [old, new] = [(); 2].map(|_| dots.each_ref().map(|v| upload(v)));
        unsafe {
            // Old materialized decay plane + unchanged physical Gram scaling. The row
            // exponents are incidental; only final_exponents feed the candidate.
            chunk::decays::launch_unchecked(
                &client,
                grid(n),
                dim,
                arg(&cumulative, m),
                arg(&normal, 256),
                arg(&rare, 128),
                arg(&pair, n),
                arg(&exponents, m),
                arg(&tail, m),
                arg(&chunk_decay, heads),
                arg(&status[0], 1),
            );
            chunk::gram_epilogue::launch_unchecked(
                &client,
                grid(n),
                dim,
                arg(&old[0], n),
                arg(&old[1], n),
                arg(&pair, n),
                arg(&status[0], 1),
            );
            chunk::gram_decay_epilogue::launch_unchecked(
                &client,
                grid(n),
                dim,
                arg(&new[0], n),
                arg(&new[1], n),
                arg(&cumulative, m),
                arg(&tail, m),
                arg(&normal, 256),
                arg(&rare, 128),
                arg(&status[1], 1),
                rows as u32,
                false,
                true,
            );
        }
        let flag = seed
            | if masked_inf.is_some() {
                NONFINITE_VALUE
            } else {
                0
            };
        assert_eq!(
            status.map(read),
            [vec![flag], vec![flag]],
            "masked Inf plane={masked_inf:?}"
        );
        for (plane, (o, c)) in old.into_iter().zip(new).enumerate() {
            let (o, c) = (read(o), read(c));
            assert_eq!((o.len(), c.len()), (n, n));
            assert_eq!(&o[..2], &[0, (-0.0f32).to_bits()]);
            if masked_inf == Some(plane) {
                assert!(f32::from_bits(o[2]).is_nan());
            }
            for (i, (o, c)) in o.into_iter().zip(c).enumerate() {
                assert_eq!(c, o, "rows={rows} heads={heads} plane={plane} word={i}");
            }
        }
    }
}
