use super::*;

// Synthetic projected rows at the original geometry. Same omissions from
// Transformers 5.20.2 eager QSA and GGML 1.1.1 Haswell; score bits from
// ggml_lightning_indexer after RMS and IMRoPE, groups 0, 221 and last.
#[test]
fn complete_groups_and_visible_tail_match_independent_masks() {
    let controls: [(&[usize], [u32; 3]); 9] = [
        (&[1784], [0x4167dfc6, 0x412740ad, 0x4132bcc2]),
        (&[416], [0x40f24d97, 0x41711789, 0x414b6573]),
        (&[1148], [0x402d0d17, 0x4126a8a0, 0x41404ff4]),
        (&[620], [0x40dc6a05, 0x410f89ca, 0x411bad0d]),
        (&[700, 1888], [0x4052b65f, 0x41651440, 0x412850ae]),
        (&[1228, 1260], [0x41144e8c, 0x40e5ad33, 0x411424ab]),
        (&[1352, 1412], [0x416c16a9, 0x40e006df, 0x4171022f]),
        (&[156, 1444], [0x41248186, 0x4172e8db, 0x41756001]),
        (&[168, 308, 1204], [0x4054a211, 0x411f2c0f, 0x40fcb3ea]),
    ];
    let mut q = [0.; 512];
    q[0] = 1.;
    q[32] = 2.;
    q[65] = 2.;
    q[128] = -2.;
    q[160] = -1.;
    q[193] = 1.;
    q[223] = 1.;
    for i in 0..256 {
        q[256 + i] = -q[i];
    }
    for tied in [false, true] {
        let shape = Geometry {
            width: 128,
            heads: 4,
            ratio: 4,
            limit: 512,
            eps: 1e-6,
            rotate: 64,
            theta_scale: 1e7f32.powf(-2. / 64.),
        };
        let mut groups = Groups::new(shape, 2060, vec![1.; 128], vec![1.; 128]).unwrap();
        for j in 0..2060 {
            let mut k = [0.; 128];
            k[0] = (j % 17) as f32 - 8.;
            k[1] = (j * 3 % 11) as f32 - 5.;
            k[32] = (j * 7 % 23) as f32 - 11.;
            k[65] = (j % 4 + 1) as f32;
            k[95] = (j * 5 % 31) as f32 - 15.;
            // Finish a sparse group without scores, then resume the same selector.
            if !tied && (2053..2056).contains(&j) {
                assert!(groups.append(j, &k, None).unwrap().is_none());
                continue;
            }
            let mut query = if tied { [0.; 512] } else { q };
            let mask = groups.append(j, &k, Some(&mut query)).unwrap().unwrap();
            let n = j + 1;
            if n < 2052 {
                if n >= 2047 {
                    assert!(mask.positions().eq(0..n));
                }
            } else if tied {
                // Torch topk has no stable equal-score membership guarantee.
                assert!(mask.cutoff_tied());
                assert!(mask.positions().eq((0..2048).chain(n / 4 * 4..n)));
            } else {
                let (omitted, bits) = controls[n - 2052];
                assert!(!mask.cutoff_tied());
                assert!(
                    mask.positions()
                        .eq((0..n).filter(|t| !omitted.contains(&(t / 4 * 4)))),
                    "visible {n}"
                );
                assert_eq!(
                    [0, 221, n / 4 - 1].map(|i| groups.scores[i].to_bits()),
                    bits,
                    "visible {n}"
                );
            }
        }
    }
}
