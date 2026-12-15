//! Nonzero merged and separate GDN pairs, two K heads and four tiled V
//! heads. Two query/gate pairs with shared or independent KV heads.
use super::*;

pub(super) fn fill(name: &str, data: &mut [u8], d: usize) {
    let rows = data.len() / 256;
    let mut put = |i: usize, x: f32| data[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
    let role = name
        .strip_suffix(".weight")
        .unwrap_or(name)
        .splitn(3, '.')
        .last()
        .unwrap();
    match role {
        "attn_qkv_gate" | "attn_qkv" | "attn_gate" => {
            let offset = if role == "attn_gate" { 64 } else { 0 };
            for j in 0..rows {
                let r = j + offset;
                if r % 8 < 2 {
                    put(j * 64 + r % 2, (1 + (r / 8 + r % 2) % 5) as f32 / 8.);
                }
            }
        }
        "ssm_conv1d" => {
            for j in 0..256 {
                put(j, [0.125, -0.25, 0.5, 1.][j % 4]);
            }
        }
        "ssm_beta_alpha" | "ssm_beta" | "ssm_alpha" => {
            let offset = if role == "ssm_alpha" { 4 } else { 0 };
            for j in 0..rows {
                let r = j + offset;
                put(j * 64 + r % 2, (r as f32 - 3.) / 8.);
            }
        }
        "ssm_a" => {
            for i in 0..4 {
                put(i, -(i as f32 + 1.) / 4.);
            }
        }
        "ssm_dt.bias" => {
            for i in 0..4 {
                put(i, (i as f32 - 1.) / 8.);
            }
        }
        "ssm_norm" => {
            for i in 0..8 {
                put(i, 1.);
            }
        }
        "ssm_out" => {
            for h in 0..4 {
                put(h * 8, (h as f32 + 1.) / 32.);
                put(32 + h * 8 + 1, (2. - h as f32) / 8.);
            }
        }
        "attn_q" => {
            for h in 0..2 {
                let base = h * 2 * d;
                put(base * 64, 1.);
                put((base + 1) * 64 + 1, 1. + h as f32);
                put((base + d) * 64 + h, 0.5);
                put((base + d + 1) * 64 + 1 - h, -0.25);
            }
        }
        "attn_k" | "attn_v" => {
            for base in (0..rows).step_by(d) {
                put(base * 64, 1.);
                put(base * 64 + 65, 1.);
            }
        }
        "attn_q_norm" | "attn_k_norm" => {
            for j in 0..d {
                put(j, if j == 0 { 0.75 } else { 1. });
            }
        }
        "attn_output" => {
            put(0, 0.25);
            put(3 * d + 1, -0.5);
        }
        "output" => {
            for j in 0..16 {
                put(j * 64 + j % 2, (j as f32 - 7.) / 8.);
            }
        }
        _ => {}
    }
}

pub(super) const IDS: [u32; 17] = [1, 3, 10, 9, 0, 15, 9, 9, 1, 3, 10, 9, 0, 6, 1, 2, 7];

pub(super) fn check(model: &TextSource) -> Vec<u32> {
    use std::sync::atomic::Ordering;
    let stop = AtomicBool::new(false);
    let ids = IDS;
    let n = ids.len();
    assert!(model.session(0, &stop).is_err());
    assert!(model.session(65, &stop).is_err());
    let source = model.source();
    let available =
        source.workspace_limit_bytes().unwrap() - source.workspace_reserved_bytes().unwrap();
    let hold = source
        .reserve_backend_workspace(available as usize - 1)
        .unwrap();
    assert!(matches!(model.session(n, &stop), Err(Error::Resource(_))));
    drop(hold);
    let mut whole = model.session(n, &stop).unwrap();
    let initial = whole.binding();
    assert_eq!(initial.frontier(), 0);
    let attempt = whole.prepare(&ids, &stop).unwrap();
    let expected = attempt.logits().unwrap().to_vec();
    let binding = attempt.commit().unwrap();
    assert_eq!((binding.root(), binding.frontier()), (1, n as u64));
    assert_eq!(binding.source(), model.source().source_identity());
    assert!(whole.prepare(&[1], &stop).is_err());
    assert_eq!(whole.binding(), binding);

    let mut split = model.session(n, &stop).unwrap();
    // Cross EOS, QSA group and convolution boundaries inside each proposal.
    split.limit_gather_span(3);
    let prefix = split.prefill_without_logits(&ids[..7], &stop).unwrap();
    assert_ne!(prefix.session(), binding.session());
    assert_eq!((prefix.root(), prefix.frontier()), (1, 7));
    assert!(split.prepare(&[], &stop).is_err());
    assert!(split.prepare(&[1, 2, 3, 16], &stop).is_err());
    let other = [2, 7, 0, 5, 9, 10, 1];
    drop(split.prepare(&other, &stop).unwrap());
    let cancelled = split.prepare(&other, &stop).unwrap();
    stop.store(true, Ordering::Release);
    assert!(cancelled.commit().is_err());
    assert_eq!(split.binding(), prefix);
    assert!(split.prepare(&ids[7..], &stop).is_err());
    stop.store(false, Ordering::Release);
    let retry = split.prepare(&ids[7..], &stop).unwrap();
    let same_logits = |values: &[f32]| {
        assert!(
            values
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().map(|x| x.to_bits()))
        )
    };
    same_logits(retry.logits().unwrap());
    let end = retry.commit().unwrap();
    assert_eq!((end.root(), end.frontier()), (2, n as u64));

    // Transformers 5.20.2 recurrent delta rule and configured sigmoid
    // RMS gate, tiled V order and earlier-group ties. Each vocabulary
    // row reads one of these two nonzero final channels.
    let hidden: [[f32; 2]; 17] = [
        [3.336865, -1.2587645],
        [3.3884053, -0.8006116],
        [3.3421683, -1.1905098],
        [3.3567207, -1.2470415],
        [3.2966704, -1.286736],
        [3.3343437, -1.2656155],
        [3.3845232, -0.8610896],
        [3.3784113, -0.1888669],
        [3.3397312, -1.2533267],
        [3.374462, -0.9326147],
        [3.2881422, -1.5111514],
        [3.3592298, -1.2313861],
        [3.3636808, -0.44437265],
        [3.3521755, -1.1669809],
        [3.2884135, -1.5421007],
        [3.3506246, -1.1200807],
        [3.3642616, -0.85604554],
    ];
    let mut words = Vec::new();
    let mut singles = model.session(n, &stop).unwrap();
    for (i, id) in ids.iter().enumerate() {
        let step = singles.prepare(&[*id], &stop).unwrap();
        let logits = step.logits().unwrap();
        assert_eq!(logits.len(), 16);
        for (j, &v) in logits.iter().enumerate() {
            let target = hidden[i][j % 2] * (j as f32 - 7.) / 8.;
            assert!(
                (v - target).abs() <= 1e-5,
                "token {i} row {j}: {v} vs {target}"
            );
        }
        if i + 1 == n {
            same_logits(logits);
        }
        words.extend(logits.iter().map(|v| v.to_bits()));
        step.commit().unwrap();
    }
    words
}
