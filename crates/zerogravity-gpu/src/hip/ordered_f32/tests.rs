use super::*;
use cubecl::CubeElement;
use zerogravity_core::accelerator::{AttentionSoftmaxRegion, GdnCoefficientRegion, SourceIdentity};
use zerogravity_model_qwen35::{source_attention_softmax, source_gdn_coefficients};

#[test]
#[ignore = "physical ReferenceV1 FP32 row differential on X2"]
fn hip_ordered_f32_rows() -> Result<()> {
    if cfg!(debug_assertions) {
        panic!("release only");
    }
    assert!(matches!(
        std::env::var("ZG_NATIVE_GPU_ISOLATION").as_deref(),
        Ok("unshare-user-network" | "bubblewrap-child-network-namespace")
    ));
    let client = cubecl::Device::Hip(cubecl::device::AmdDevice::new(0)).client();
    assert!(crate::hip::gfx1151_wave32(&client, 128));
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
    // Descending prefixes, poisoned future, partial groups and gradual underflow.
    let cap = MAX_WIDTH;
    let out = client.empty(cap * 4);
    let mut scores: Vec<f32> = (0..cap)
        .map(|i| -((i * 131 % 4093) as f32) / 41.0)
        .collect();
    scores[..8].copy_from_slice(&[-0., 0., -88., -103., -104., -f32::MAX, -0.25, -0.5]);
    // Equal logits exercise reciprocal sums beyond the old limit. Then
    // cross the local/output staging boundary with nonuniform masked rows.
    for valid in [cap, cap - 1, 4097, 4096, 2043, 257, 9, 8, 1] {
        scores[valid..].fill(f32::NAN);
        let uniform;
        let scores = if valid == cap {
            uniform = vec![1.0; cap];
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
        let op = |valid| Operation::Softmax {
            scores: &input,
            probabilities: &out,
            capacity: cap,
            valid,
        };
        assert!(run(op(cap + 1), cap).is_err());
        run(op(valid), cap)?;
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
    for width in [129, 4096] {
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
