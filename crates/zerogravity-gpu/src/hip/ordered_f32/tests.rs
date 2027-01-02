use super::*;
use cubecl::CubeElement;
use zerogravity_core::accelerator::{AttentionSoftmaxRegion, GdnCoefficientRegion, SourceIdentity};
use zerogravity_model_qwen35::{source_attention_softmax, source_gdn_coefficients};

fn isolated_client() -> Client {
    if cfg!(debug_assertions) {
        panic!("release only");
    }
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
    let client = cubecl::Device::Hip(cubecl::device::AmdDevice::new(0)).client();
    assert!(crate::hip::gfx1151_wave32(&client, 128));
    client
}

#[test]
#[ignore = "physical ReferenceV1 FP32 row differential on X2"]
fn hip_ordered_f32_rows() -> Result<()> {
    let client = isolated_client();
    let source_identity = SourceIdentity::for_new_allocation()?;
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let status = client.create_from_slice(u32::as_bytes(&[0x40]));
    let run = |op: Operation<'_>, n| unsafe { op.enqueue(&client, n, &status) };
    let check = |h: &Handle, expected: &[f32]| {
        let got = client.read_one(h.clone()).unwrap();
        assert_eq!(got.len(), expected.len() * 4);
        for (i, (bytes, x)) in got.chunks_exact(4).zip(expected).enumerate() {
            assert_eq!(
                u32::from_ne_bytes(bytes.try_into().unwrap()),
                x.to_bits(),
                "word {i}: expected {x:?}"
            );
        }
    };
    // The tiny prior tilts a midpoint. Rounding via FP64 would lose it.
    // The second row also consumes a separate multiply/add in the tail.
    let mut weights = [0.; 65];
    weights[0] = 1.;
    weights[32] = 1.5;
    weights[64] = -2.;
    let mut inputs = [0.; 130];
    inputs[0] = 2f32.powi(-60);
    inputs[32] = 1. + 3. * f32::EPSILON;
    inputs[129] = 2.;
    let dots = client.empty(8);
    run(
        Operation::VectorDot {
            width: 65,
            weights: &upload(&weights),
            inputs: &upload(&inputs),
            output: &dots,
        },
        2,
    )?;
    check(&dots, &[weights[32].mul_add(inputs[32], inputs[0]), -4.]);

    // A four-row tile and a two-row continuation. The first channel cancels
    // only if the second product rounds before the add.
    let initial = [-1., 1. + f32::EPSILON, -0., 3., 4., 5.];
    let taps = [1., 1. - f32::EPSILON, 0.5, 1., -1., 0.5, 0.25, 2.];
    let prior = upload(&initial);
    let weights = upload(&taps);
    let alternate = client.empty(6 * 4);
    let next = client.empty(6 * 4);
    let conv_status = client.create_from_slice(u32::as_bytes(&[0x40]));
    let conv = |frames: &[[f32; 2]], continuation, fault| -> Result<Handle> {
        let words = frames.as_flattened();
        let input = upload(words);
        let output = client.empty(words.len() * 4);
        let op = Operation::ConvRows {
            rows: frames.len(),
            continuation,
            input: &input,
            weights: &weights,
            prior: &prior,
            alternate: &alternate,
            next: &next,
            output: &output,
        };
        // SAFETY: distinct private banks retained through the same-queue status read.
        unsafe { op.enqueue(&client, words.len(), &conv_status)? };
        assert_eq!(
            &client.read_one(conv_status.clone()).unwrap()[..],
            u32::as_bytes(&[0x40 | fault])
        );
        Ok(output)
    };
    let mut history = initial;
    let first = [[0., 7.], [3., -0.], [-2., 8.], [5., 1.]];
    let tail = [[2., -3.], [4., 6.]];
    for (continuation, frames) in [(false, first.as_slice()), (true, tail.as_slice())] {
        let output = conv(frames, continuation, 0)?;
        let mut expected = vec![[0.; 2]; frames.len()];
        for (i, (frame, out)) in frames.iter().zip(&mut expected).enumerate() {
            zerogravity_cpu::ops::causal_conv4_step(frame, &taps, &mut history, out)?;
            if i + 2 == frames.len() {
                check(&alternate, &history);
            }
        }
        check(&next, &history);
        check(&output, expected.as_flattened());
    }
    // Only the first row overflows. Both final histories and the last row are finite.
    let output = conv(&[[0., f32::MAX], [0., 0.]], true, NONFINITE_VALUE)?;
    let result = client.read_one(output).unwrap();
    assert!(f32::from_bytes(&result)[2..].iter().all(|y| y.is_finite()));
    check(&prior, &initial);

    // Dense certificates skip the intentional -infinity suffix, but not
    // overflow at the scaled score or the value readout.
    use crate::hip::ordered_attention::{F32Layout, OrderedAttention};
    use zerogravity_core::accelerator::program::AttentionGeometry;
    let g = AttentionGeometry {
        query_heads: 1,
        kv_heads: 1,
        width: 256,
    };
    let mut kv = vec![0.; 256 * 256];
    kv[0] = f32::MAX;
    let cache = upload(&kv);
    let mut first = [0.; 256];
    first[0] = 1.;
    let q = upload(&first);
    let dots = client.empty(256 * 4);
    let masked = client.empty(256 * 4);
    let value = client.empty(256 * 4);
    let dense = |scale, p: &[f32]| -> Result<u32> {
        let flags = client.create_from_slice(u32::as_bytes(&[0x40]));
        let probs = upload(p);
        // SAFETY: independent full views, zeroed suffix and same-queue status read.
        unsafe {
            OrderedAttention::f32_scores(
                &client,
                g,
                256,
                1,
                scale,
                [&q, &cache, &dots, &masked, &flags],
            )?;
            OrderedAttention::f32_values(&client, g, 256, 1, [&probs, &cache, &value, &flags])?;
        }
        Ok(u32::from_bytes(&client.read_one(flags).unwrap())[0])
    };
    assert_eq!(dense(1., &first)?, 0x40);
    assert_eq!(dense(2., &first)?, 0x40 | NONFINITE_VALUE);
    first[0] = 2.;
    assert_eq!(dense(1., &first)?, 0x40 | NONFINITE_VALUE);

    // A negative min-subnormal times a uniform P rounds to -0. At 255
    // visible tokens only the padded +0 V turns the result into +0, even
    // with token 256 already populated. At 256 no extra FMA may execute.
    let cap = 512;
    let tiny = -f32::from_bits(1);
    let bank = |n: usize, x: f32| {
        let mut words = vec![0.; cap * 256];
        words[..n * 256].fill(x);
        words
    };
    // Vary a channel unused by Q to expose a stale or misplaced KV slab.
    let keys = |n: usize| {
        let mut k = bank(n, 1.);
        for t in 0..n {
            k[256 * t + 1] = t as f32;
        }
        k
    };
    let root_k = upload(&keys(253));
    let root_v = upload(&bank(253, tiny));
    let [alt_k, alt_v, next_k, next_v] = [(); 4].map(|_| client.empty(cap * 256 * 4));
    for (start, rows) in [(253, 32), (285, 4), (289, 2)] {
        let layout = F32Layout::dense(g, cap, start + 1, rows)?;
        let k = upload(&keys(start + rows)[start * 256..(start + rows) * 256]);
        let v = upload(&vec![tiny; rows * 256]);
        let mut queries = vec![0.; rows * 256];
        let mut dots = vec![0.; rows * cap];
        let mut scores = vec![f32::NEG_INFINITY; rows * cap];
        let mut probabilities = vec![0.; rows * cap];
        let mut expected = vec![0.; rows * 256];
        for r in 0..rows {
            let valid = start + r + 1;
            let q = (r + 1) as f32;
            queries[r * 256] = q;
            let visible = r * cap..r * cap + valid;
            dots[visible.clone()].fill(q);
            scores[visible.clone()].fill(q * 0.5);
            probabilities[visible].fill((1.0 / valid as f64) as f32);
            if valid == 256 {
                expected[r * 256..(r + 1) * 256].fill(-0.);
            }
        }
        let query = upload(&queries);
        let [d, s, p] = [(); 3].map(|_| client.empty(rows * cap * 4));
        let result = client.empty(rows * 256 * 4);
        // SAFETY: disjoint full planes retained through same-queue readback.
        unsafe {
            layout.append(
                &client,
                start != 253,
                [
                    &root_k, &root_v, &k, &v, &alt_k, &alt_v, &next_k, &next_v, &status,
                ],
            )?;
            layout.attend(
                &client,
                0.5,
                [&query, &next_k, &next_v],
                [&d, &s, &p, &result],
                &status,
            )?;
        }
        check(&alt_k, &keys(start + rows - 1));
        check(&alt_v, &bank(start + rows - 1, tiny));
        check(&next_k, &keys(start + rows));
        check(&next_v, &bank(start + rows, tiny));
        check(&d, &dots);
        check(&s, &scores);
        check(&p, &probabilities);
        check(&result, &expected);
    }
    // KV publication relies on the producing append, even for a copied
    // word outside the current query's nonzero channels. Neither append
    // may clear an earlier status bit or inspect the unused prior suffix.
    use cubecl::prelude::{BufferArg, CubeDim};
    let mut poisoned = keys(253);
    poisoned[252 * 256 + 1] = f32::NAN;
    let prior = upload(&poisoned);
    let new = upload(&[1.; 4 * 256]);
    for start in [252, 253] {
        let flags = || client.create_from_slice(u32::as_bytes(&[0x40]));
        let (single, tile) = (flags(), flags());
        let layout = F32Layout::dense(g, cap, start + 1, 4)?;
        // SAFETY: complete disjoint banks and four new rows. The singleton
        // consumes only the first. Read back on the same queue.
        unsafe {
            let arg = |h: &Handle, n| BufferArg::from_raw_parts(h.clone(), n);
            crate::resident_bindings::append_checked_kv::launch_unchecked(
                &client,
                CubeCount::Static(cap as u32 * 2, 1, 1),
                CubeDim::new_1d(128),
                arg(&prior, cap * 256),
                arg(&root_v, cap * 256),
                arg(&new, 256),
                arg(&new, 256),
                arg(&next_k, cap * 256),
                arg(&next_v, cap * 256),
                arg(&single, 1),
                start as u32,
                0,
                256,
                cap,
            );
            layout.append(
                &client,
                false,
                [
                    &prior, &root_v, &new, &new, &alt_k, &alt_v, &next_k, &next_v, &tile,
                ],
            )?;
        }
        for flag in [single, tile] {
            let expected = if start == 253 { NONFINITE_VALUE } else { 0 };
            assert_eq!(
                u32::from_bytes(&client.read_one(flag).unwrap())[0],
                0x40 | expected
            );
        }
    }
    check(&root_k, &keys(253));
    check(&root_v, &bank(253, tiny));

    // Descending prefixes, poisoned future, partial groups and gradual underflow.
    let cap = MAX_WIDTH;
    let out = client.empty(cap * 4);
    let mut scores: Vec<f32> = (0..cap)
        .map(|i| -((i * 131 % 4093) as f32) / 41.0)
        .collect();
    scores[..8].copy_from_slice(&[-0., 0., -88., -103., -104., -f32::MAX, -0.25, -0.5]);
    // Equal logits exercise both the power-of-two and long-division paths
    // above 8K. Mixed rows check the ordered fold and the LDS handoff.
    let mut uniform = vec![1.0; cap];
    for valid in [
        cap,
        cap - 1,
        cap - 2,
        16_640,
        16_385,
        16_384,
        8193,
        8192,
        4097,
        4096,
        2043,
        257,
        9,
        8,
        1,
    ] {
        scores[valid..].fill(f32::NAN);
        uniform[valid..].fill(f32::NAN);
        let scores = if valid >= cap - 1 || valid == 8193 {
            &uniform
        } else {
            &scores
        };
        let mut expected = source_attention_softmax(AttentionSoftmaxRegion {
            source_identity,
            operation: "attention",
            scores: &scores[..valid],
            heads: 1,
            width: valid,
        })?
        .probabilities;
        expected.resize(cap, 0.);
        let input = upload(scores);
        let op = |capacity, valid| Operation::Softmax {
            scores: &input,
            probabilities: &out,
            capacity,
            valid,
        };
        assert!(run(op(cap, cap + 1), cap).is_err());
        assert!(run(op(cap + 1, valid), cap + 1).is_err());
        run(op(cap, valid), cap)?;
        check(&out, &expected);
    }
    let tables = client.create_from_slice(f64::as_bytes(&crate::source_transcendentals::TABLES));
    let mut x: Vec<f32> = (-8192..=8192).map(|i| i as f32 / 64.).collect();
    x[..7].copy_from_slice(&[
        -0.,
        f32::from_bits(1),
        -f32::from_bits(3),
        -88.72,
        -88.73,
        20.000002,
        -20.000002,
    ]);
    // Independent groups, including a partial wave and the largest native row.
    for width in [129, 4096, 5120, 8192] {
        let input = &x[..2 * width];
        let gamma = &x[17..17 + width];
        let expected =
            zerogravity_model_qwen35::source_grouped_rms_normalize(input, gamma, 2, 1e-6)?;
        let data = upload(input);
        let weights = upload(gamma);
        let result = client.empty(input.len() * 4);
        let rms = |width| Operation::Rms {
            input: &data,
            gamma: &weights,
            output: &result,
            width,
            eps: 1e-6,
        };
        assert!(run(rms(0), input.len()).is_err());
        run(rms(width), input.len())?;
        check(&result, &expected);
    }
    let n = x.len();
    let input = upload(&x);
    let output = client.empty(n * 4);
    let a = vec![-0.75; n];
    let mul = upload(&a);
    let silu = |input| Operation::Silu {
        input,
        multiplier: Some(&mul),
        output: &output,
    };
    assert!(run(silu(&out), n).is_err());
    run(silu(&input), n)?;
    check(
        &output,
        &x.iter()
            .map(|&v| zerogravity_cpu::ops::ggml_source_silu(v) * -0.75)
            .collect::<Vec<_>>(),
    );
    let expected = source_gdn_coefficients(GdnCoefficientRegion {
        source_identity,
        operation: "coefficients",
        alpha: &x,
        beta: &x,
        dt: &vec![0.; n],
        a: &a,
        scale: 0.125,
    })?;
    run(
        Operation::Sigmoid {
            gate: &input,
            value: &mul,
            tables: &tables,
            output: &output,
        },
        n,
    )?;
    check(
        &output,
        &expected
            .coefficients
            .iter()
            .map(|c| -0.75 * c.beta)
            .collect::<Vec<_>>(),
    );
    let packed = client.empty(12 * n);
    let raw = client.empty(4 * n);
    run(
        Operation::Coefficients {
            heads: n,
            log1p: false,
            alpha: &input,
            beta: &input,
            dt: &upload(&vec![0.; n]),
            a: &mul,
            tables: &tables,
            scale: 0.125,
            packed: &packed,
            softplus: &output,
            raw: &raw,
        },
        n,
    )?;
    check(
        &packed,
        &expected
            .coefficients
            .iter()
            .flat_map(|c| [c.gain, c.beta, c.scale])
            .collect::<Vec<_>>(),
    );
    check(&output, &expected.softplus);
    check(&raw, &expected.gate_raw);
    let flags = || {
        u32::from_ne_bytes(
            client.read_one(status.clone()).unwrap()[..]
                .try_into()
                .unwrap(),
        )
    };
    assert_eq!(flags(), 0x40);
    x[0] = 257.;
    let bad = upload(&x);
    run(silu(&bad), n)?;
    assert_eq!(flags(), 0x40 | OUTSIDE_INTERVAL);
    // Finite operands, overflow only in the residual result.
    let large = upload(&[f32::MAX]);
    let add_flags = client.create_from_slice(u32::as_bytes(&[0x40]));
    let sum = client.empty(4);
    let add = Operation::Add {
        left: &large,
        right: &large,
        output: &sum,
    };
    // SAFETY: single word, disjoint output, initialized status on the same queue.
    unsafe { add.enqueue(&client, 1, &add_flags)? };
    assert_eq!(
        &client.read_one(add_flags).unwrap()[..],
        u32::as_bytes(&[0x40 | NONFINITE_VALUE])
    );
    run(
        Operation::Softmax {
            scores: &upload(&scores),
            probabilities: &out,
            capacity: cap,
            valid: 2,
        },
        cap,
    )?;
    run(silu(&input), n)?;
    assert_eq!(flags(), 0x40 | OUTSIDE_INTERVAL | NONFINITE_VALUE);
    Ok(())
}

#[test]
#[ignore = "physical log1p GDN coefficient differential on X2"]
fn hip_log1p_coefficients() -> Result<()> {
    let client = isolated_client();
    let tables = client.create_from_slice(f64::as_bytes(&crate::source_transcendentals::TABLES));
    let scale = 128f32.sqrt().recip();
    let run = |cases: &[[f32; 4]], flags: u32| -> Result<[Handle; 3]> {
        let n = cases.len();
        let [alpha, beta, dt, a] = [0, 1, 2, 3].map(|j| {
            let column: Vec<_> = cases.iter().map(|row| row[j]).collect();
            client.create_from_slice(f32::as_bytes(&column))
        });
        let softplus = client.empty(4 * n);
        let raw = client.empty(4 * n);
        let packed = client.empty(12 * n);
        let status = client.create_from_slice(u32::as_bytes(&[0x40]));
        let op = Operation::Coefficients {
            heads: n,
            log1p: true,
            alpha: &alpha,
            beta: &beta,
            dt: &dt,
            a: &a,
            tables: &tables,
            scale,
            packed: &packed,
            softplus: &softplus,
            raw: &raw,
        };
        // SAFETY: disjoint exact views retained through the same-queue status read.
        unsafe { op.enqueue(&client, n, &status)? };
        assert_eq!(
            u32::from_bytes(&client.read_one(status).unwrap()),
            &[0x40 | flags],
            "status for {n} rows starting with {:?}",
            cases[0]
        );
        Ok([softplus, raw, packed])
    };

    // [alpha, beta, dt, a]. Include signed raw zeros and subnormal products.
    let tiny = f32::from_bits(1);
    let mut cases = vec![
        [-0., -0., -0., -0.],
        [0., 0., 0., 0.],
        [tiny, -tiny, -tiny, -tiny],
        [-tiny, tiny, tiny, -f32::MIN_POSITIVE],
        [-103., -88.72, 0., -0.75],
        [-104., -88.73, 0., -0.75],
        [f32::MAX, f32::MAX, 0., -0.5],
        [-f32::MAX, -f32::MAX, -f32::MAX, -1.],
    ];
    for center in [
        20.,
        -20.,
        -17.,
        -24. * std::f32::consts::LN_2,
        -f32::from_bits(0x42b1_7217), // exp(-beta) overflow boundary
        f32::from_bits(0xc2cf_f1b4),  // exp(x) underflow boundary
    ] {
        for x in [center.next_down(), center, center.next_up()] {
            cases.push([x, x, 0., -0.75]);
        }
    }
    for i in 0..32768 {
        let unit = |stride: i32| ((i * stride % 32768) as f32 - 16384.) / 16384.;
        let dt = unit(773) * 5.3;
        let u = unit(1);
        let alpha = match i % 4 {
            0 => u / 1024.,
            1 => -dt + u / 1024.,
            2 => u * 16.,
            _ => u * 160.,
        };
        let beta = unit(283) * if i % 4 == 3 { 160. } else { 12.5 };
        let a = -(1.001 + unit(137)) * 2.3;
        cases.push([alpha, beta, dt, a]);
    }
    let [softplus, raw, packed] =
        run(&cases, 0)?.map(|h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec());
    let n = cases.len();
    assert_eq!([softplus.len(), raw.len(), packed.len()], [n, n, 3 * n]);
    let mut mismatches = [0; 5];
    for (i, &[alpha, beta, dt, a]) in cases.iter().enumerate() {
        let x = alpha + dt;
        let sp = if x > 20. { x } else { x.exp().ln_1p() };
        let log_gain = sp * a;
        let sigmoid = 1. / (1. + (-beta).exp());
        for (j, (name, got, expected)) in [
            ("softplus", softplus[i], sp),
            ("raw", raw[i], log_gain),
            ("gain", packed[3 * i], log_gain.exp()),
            ("beta", packed[3 * i + 1], sigmoid),
            ("scale", packed[3 * i + 2], scale),
        ]
        .into_iter()
        .enumerate()
        {
            if got != expected.to_bits() {
                if mismatches[j] == 0 {
                    eprintln!(
                        "{name}[{i}] alpha={alpha:?} dt={dt:?} x={x:?} beta={beta:?} a={a:?} \
                         got={got:08x} expected={:08x}",
                        expected.to_bits()
                    );
                }
                mismatches[j] += 1;
            }
        }
    }
    assert_eq!(mismatches, [0; 5], "[softplus, raw, gain, beta, scale]");

    // Softplus and sigmoid can mask infinite inputs. Check each independently.
    for field in 0..4 {
        let mut invalid = [0., 0., 0., -1.];
        invalid[field] = f32::NEG_INFINITY;
        run(&[invalid], NONFINITE_VALUE)?;
    }
    Ok(())
}
