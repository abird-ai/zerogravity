//! Three synthetic blocks with nonzero channels 0 and 1. Both GGUF sibling
//! layouts carry the same logical weights. No attention/GDN fixture here.
use super::*;

pub(super) fn fill(name: &str, bytes: &mut [u8]) {
    if name == "blk.2.ffn_gate_up_exps.weight" {
        // Q8_0: two blocks per row; exact gate/up weights at scale 1/16.
        for (i, plane) in bytes.chunks_exact_mut(32 * 2 * 34).enumerate() {
            plane[..3].copy_from_slice(&[0, 0x2c, i as u8 + 1]);
            let up = 16 * 2 * 34;
            plane[up..up + 3].copy_from_slice(&[0, 0x2c, 4]);
        }
        return;
    }
    let mut put = |i: usize, x: f32| bytes[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes());
    let role = name
        .strip_suffix(".weight")
        .unwrap_or(name)
        .rsplit('.')
        .next()
        .unwrap();
    match role {
        "token_embd" => {
            for i in 0..16 {
                put(i * 64, 0.25 + (i % 4) as f32 / 8.);
                put(i * 64 + 1, -0.5 + (i % 5) as f32 / 8.);
            }
        }
        "hc_attn_norm" | "hc_ffn_norm" | "output_hc_norm" | "ple_norm_key" | "ple_norm_query"
        | "ple_norm_conv" => {
            for i in 0..128 {
                put(
                    i,
                    match i {
                        1 => 0.75,
                        64 => 0.5,
                        65 => 1.25,
                        _ => 1.,
                    },
                );
            }
        }
        "hc_attn_down_inject" | "hc_ffn_down" | "output_hc_down" => {
            put(0, 0.25);
            put(65, -0.125);
            if role.ends_with("inject") {
                put(8 * 128, 0.25);
                put(9 * 128 + 64, -0.25);
            }
        }
        "hc_ffn_inject" => {
            put(0, 0.25);
            put(128 + 64, -0.25);
        }
        "hc_attn_up" | "hc_ffn_up" | "output_hc_up" => {
            put(0, 0.5);
            put(65 * 8, -0.25);
        }
        "ple_key" => {
            put(0, 1.);
            put(64 * 64, -1.);
        }
        "ple_value" => {
            put(32, 0.125);
            put(64, 0.0625);
        }
        "ple_conv1d" => {
            for i in 0..128 * 4 {
                put(i, [0.0625, -0.125, 0.25, 0.125][i % 4]);
            }
        }
        "ffn_gate_inp" => {
            for i in 0..4 {
                put(i * 64, (i as f32 - 1.5) * 0.125);
            }
        }
        "ffn_gate_exps" | "ffn_up_exps" | "ffn_gate_up_exps" => {
            for i in 0..4 {
                let stride = 16 * 64;
                let start = if role == "ffn_gate_up_exps" {
                    i * stride * 2
                } else {
                    i * stride
                };
                if role != "ffn_up_exps" {
                    put(start, 0.0625 * (i + 1) as f32);
                }
                if role != "ffn_gate_exps" {
                    put(
                        start + usize::from(role == "ffn_gate_up_exps") * stride,
                        0.25,
                    );
                }
            }
        }
        "ffn_down_exps" => {
            for i in 0..4 {
                put(i * 64 * 16, 0.0625 * (i + 1) as f32);
                put(i * 64 * 16 + 16, -0.125);
            }
        }
        "ffn_gate_inp_shexp" => put(0, 0.125),
        "ffn_gate_shexp" => put(0, -0.125),
        "ffn_up_shexp" => put(0, 0.25),
        "ffn_down_shexp" => put(16, 0.25),
        _ => {}
    }
}

fn block(_layer: usize, input: &[f32], output: &mut [f32]) -> Result<()> {
    for (dst, &x) in output.iter_mut().zip(input) {
        *dst = x * 0.125;
    }
    Ok(())
}

fn chunk(stack: &mut ResidualStack<'_>, ids: &[u32]) -> Vec<Vec<f32>> {
    let cancel = AtomicBool::new(false);
    let mut proposal = stack.begin(ids, &cancel).unwrap();
    let out = ids
        .iter()
        .map(|_| proposal.step(block).unwrap().to_vec())
        .collect();
    proposal.commit().unwrap();
    out
}

pub(super) fn check(model: &TextSource) {
    use std::sync::atomic::Ordering;
    let ids = [1, 3, 10, 9, 0, 15, 9, 9, 1, 3, 10, 9, 0];
    // Transformers 5.20.2 F32 GatedResidual, PLELayer and SparseMoeBlock.
    // Same table rows, x/8 for attention/GDN and software Q8_0
    // activation rounding before layer 2's routed gate/up only.
    let expected: [[f32; 2]; 13] = [
        [1.1775289, -3.5848122],
        [2.634659, -2.6395817],
        [1.1543729, -3.593574],
        [2.1613917, -3.0653152],
        [-0.56388897, -3.875626],
        [1.7586977, -3.3182175],
        [2.754487, -2.4171443],
        [3.2386498, -1.4402001],
        [1.1005133, -3.615458],
        [2.3552504, -2.905882],
        [1.0022582, -3.6375535],
        [2.1226077, -3.0915124],
        [-0.7130335, -3.8511195],
    ];
    let flag = AtomicBool::new(true);
    assert!(model.residuals(&flag).is_err());
    flag.store(false, Ordering::Release);
    let full = chunk(&mut model.residuals(&flag).unwrap(), &ids);
    for (i, (row, pair)) in full.iter().zip(expected).enumerate() {
        assert_eq!(row.len(), 64);
        for (&actual, reference) in row.iter().zip(pair) {
            assert!(
                (actual - reference).abs() <= 1e-5,
                "row {i}: {actual} vs {reference}"
            );
        }
        assert!(row[2..].iter().all(|&x| x == 0.));
    }

    let mut stack = model.residuals(&flag).unwrap();
    let mut split = chunk(&mut stack, &ids[..5]);
    assert!(stack.begin(&[16], &flag).is_err());
    stack.gather_span = 1;
    let mut proposal = stack.begin(&[4, 7], &flag).unwrap();
    proposal.step(block).unwrap();
    assert!(proposal.commit().is_err()); // complete window, incomplete proposal
    let mut proposal = stack.begin(&[2], &flag).unwrap();
    assert!(
        proposal
            .step(|i, x, out| if i == 2 { Ok(()) } else { block(i, x, out) })
            .is_err()
    );
    assert!(proposal.commit().is_err()); // missing output after PLE
    let mut proposal = stack.begin(&[4], &flag).unwrap();
    proposal.step(block).unwrap();
    flag.store(true, Ordering::Release);
    assert!(proposal.commit().is_err());
    flag.store(false, Ordering::Release);
    assert_eq!(stack.position(), 5);
    for token in ids[5..].chunks(1) {
        split.extend(chunk(&mut stack, token));
    }
    let bits = |rows: Vec<Vec<f32>>| rows.into_iter().flatten().map(f32::to_bits);
    assert!(bits(split).eq(bits(full)));
    assert_eq!(stack.position(), ids.len() as u64);
}
