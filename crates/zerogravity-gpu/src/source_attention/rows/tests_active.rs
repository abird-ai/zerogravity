//! Actual complete calls against the capacity-pitched attention path.
use super::*;
use crate::program_kernels::NONFINITE_VALUE;

mod cached;

fn x2_client() -> Client {
    assert_eq!(
        std::env::var("ZG_SOURCE_ATTENTION_GFX1151").as_deref(),
        Ok("1")
    );
    let pci = std::path::Path::new("/sys/bus/pci/devices/0000:c6:00.0");
    for (field, expected) in [("vendor", "0x1002"), ("device", "0x1586")] {
        assert_eq!(
            std::fs::read_to_string(pci.join(field)).unwrap().trim(),
            expected
        );
    }
    let device = cubecl::device::AmdDevice::new(0);
    let physical = cubecl::hip::preflight_physical(device.clone()).unwrap();
    assert_eq!(physical.pci_address, Some("0000:c6:00.0".parse().unwrap()));
    cubecl::Device::Hip(device).client()
}

fn samples(mut rng: u32) -> impl FnMut() -> f32 {
    move || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        ((rng >> 24) as i32 - 128) as f32 / 32.0
    }
}

fn value(i: usize, sample: &mut impl FnMut() -> f32) -> f32 {
    match i % 17 {
        0 => -0.0,
        1 => f32::from_bits(0x80010000),
        2 => f32::from_bits(0x71800000),
        3 => f32::from_bits(0xf1800000),
        _ => sample(),
    }
}

#[test]
#[ignore = "physical exact full-call attention differential on approved X2 gfx1151"]
fn compact_attention_matches_capacity_calls() {
    let client = x2_client();
    for (heads, kv_heads) in [(8, 2), (24, 4)] {
        compact_attention_case(&client, Geometry::new(heads, kv_heads, 2050).unwrap());
    }
}

fn compact_attention_case(client: &Client, g: Geometry) {
    let upload = |v: &[f32]| client.create_from_slice(f32::as_bytes(v));
    let read = |h| u32::from_bytes(&client.read_one(h).unwrap()).to_vec();
    let old = g.scratch_words().map(|n| client.empty(n * 4));
    let old_views = old.each_ref();
    let poison = f32::from_bits(0x7fc10000);
    let compact = upload(&vec![poison; g.active_words() + 32]);
    let scratch = compact.clone().offset_end(128);
    let zero = upload(&[0.0]);
    for (base, rows, fault) in [
        (0, 1, 0),
        (0, 3, 0),
        (0, 7, 0),
        (5, 3, 0),
        (0, 47, 0),
        (0, 64, 0),
        (992, 32, 0),
        (993, 32, 0),
        (0, 32, 1), // packed four-score masked overflow
        (126, 1, 0),
        (127, 1, 0),
        (513, 1, 0),
        (1023, 1, 0),
        (2047, 1, 0),
        (247, 9, 0),
        (457, 49, 0),
        (1023, 9, 0),
        (0, 2, 1),
        (1, 7, 2),
        (0, 16, 1), // complete temporal tile, masked dot overflow
        (9, 7, 2),  // complete temporal tile, invalid V
    ] {
        let tokens = base + rows;
        let qw = g.heads * 256;
        let kw = g.kv_heads * 256;
        // Exact dyadics in widened BF16, interspersed with signed zeros,
        // tiny values and extreme scale differences in the PV cancellation.
        let mut sample = samples(42);
        let mut q: Vec<_> = (0..rows * qw).map(|_| sample()).collect();
        let mut k = vec![poison; g.capacity * kw];
        let mut v = k.clone();
        for i in 0..tokens * kw {
            k[i] = sample();
            v[i] = value(i + i / kw, &mut sample);
        }
        // Dot overflows *only* in the upper triangle. It must be certified
        // before masking; the observable output alone cannot catch this fault.
        if fault == 1 {
            q.fill(0.0);
            k[..tokens * kw].fill(0.0);
            q[0] = f32::from_bits(0x67800000);
            k[kw] = q[0];
        } else if fault == 2 {
            v[tokens * kw - 1] = f32::from_bits(1);
        }
        let query = upload(&q);
        let backing = [&k, &v].map(|data| upload(data));
        let [keys, values] = backing.each_ref().map(|h| {
            h.clone()
                .offset_end(((g.capacity - tokens) * kw * 4) as u64)
        });
        let outs = [(); 5].map(|_| upload(&vec![poison; rows * qw + 32]));
        let outputs = outs.each_ref().map(|h| h.clone().offset_end(128));
        let flags = [(); 5].map(|_| client.create_from_slice(u32::as_bytes(&[64])));
        launch(
            client,
            g,
            base,
            rows,
            &query,
            &keys,
            &values,
            &outputs[0],
            old_views,
            &flags[0],
            &zero,
        )
        .unwrap();
        launch_active(
            client,
            g,
            base,
            rows,
            &query,
            &keys,
            &values,
            &outputs[1],
            &scratch,
            &flags[1],
            &zero,
            Packing::default(),
        )
        .unwrap();
        let n = launch_active_ordered(
            client,
            g,
            base,
            rows,
            &query,
            &keys,
            &values,
            &outputs[2],
            &scratch,
            &flags[2],
            &zero,
            Some(GroupedTiles {
                score_rows: 2,
                value_rows: 2,
                packed_probabilities: true,
                ..GroupedTiles::SINGLE
            }),
            Packing::default(),
        )
        .unwrap();
        let batch = (g.active_words() / (tokens * g.heads)).min(rows);
        assert_eq!(
            n,
            3 * rows.div_ceil(
                GroupedTiles {
                    score_rows: 2,
                    value_rows: 2,
                    packed_probabilities: true,
                    ..GroupedTiles::SINGLE
                }
                .align(batch)
            )
        );
        launch_active_ordered(
            client,
            g,
            base,
            rows,
            &query,
            &keys,
            &values,
            &outputs[3],
            &scratch,
            &flags[3],
            &zero,
            Some(GroupedTiles {
                score_rows: 2,
                native_score_keys: Some(4),
                native_probabilities: true,
                native_value_dimensions: Some(2),
                ..GroupedTiles::SINGLE
            }),
            Packing::default(),
        )
        .unwrap();
        let pv = client.empty(
            crate::hip::ordered_attention::OrderedAttention::packed_value_words(tokens, g.kv_heads)
                .unwrap()
                * 4,
        );
        let pq = client.empty(rows * g.heads * 128 * 4);
        let pk = client.empty(tokens * g.kv_heads * 128 * 4);
        launch_active_ordered(
            client,
            g,
            base,
            rows,
            &query,
            &keys,
            &values,
            &outputs[4],
            &scratch,
            &flags[4],
            &zero,
            Some(GroupedTiles {
                score_rows: 2,
                value_rows: 2,
                native_score_keys: Some(4),
                native_probabilities: true,
                packed_probabilities: true,
                ..GroupedTiles::SINGLE
            }),
            Packing {
                value: Some(&pv),
                query: Some(&pq),
                key: Some(&pk),
            },
        )
        .unwrap();
        let [expected, actual, grouped, native, packed] = outs.map(read);
        // Canonical compact roots retain the same logical BF16 words.
        // Fault2 is a non-BF16 producer input, rejected at append before storage.
        if fault != 2 {
            let narrow = |src: &[f32]| {
                client.create_from_slice(u16::as_bytes(
                    &src[..tokens * kw]
                        .iter()
                        .map(|v| (v.to_bits() >> 16) as u16)
                        .collect::<Vec<_>>(),
                ))
            };
            let ck = narrow(&k);
            let cv = narrow(&v);
            let flag = client.create_from_slice(u32::as_bytes(&[64]));
            let dst = upload(&vec![poison; rows * qw + 32]);
            let view = dst.clone().offset_end(128);
            for grouped in [
                None,
                Some(GroupedTiles {
                    score_rows: 2,
                    native_score_keys: Some(4),
                    native_probabilities: true,
                    native_value_dimensions: Some(2),
                    ..GroupedTiles::SINGLE
                }),
            ] {
                let packing = if grouped.is_some() {
                    Packing {
                        query: Some(&pq),
                        ..Packing::default()
                    }
                } else {
                    Packing::default()
                };
                launch_active_ordered(
                    client,
                    g.with_compact_kv(true),
                    base,
                    rows,
                    &query,
                    &ck,
                    &cv,
                    &view,
                    &scratch,
                    &flag,
                    &zero,
                    grouped,
                    packing,
                )
                .unwrap();
                let got = read(dst.clone());
                if fault == 0 {
                    assert_eq!(expected, got, "compact KV base={base} rows={rows}");
                }
                assert!(got[rows * qw..].iter().all(|&w| w == poison.to_bits()));
            }
            let dispatched = launch_active(
                client,
                g.with_compact_kv(true),
                base,
                rows,
                &query,
                &ck,
                &cv,
                &view,
                &scratch,
                &flag,
                &zero,
                Packing::default(),
            )
            .unwrap();
            if rows == 1 && g.shared_head_tile() == 4 {
                assert_eq!(dispatched, if tokens >= 128 { 3 } else { 2 });
            }
            if fault == 0 {
                assert_eq!(
                    expected,
                    read(dst),
                    "selected compact KV base={base} rows={rows}"
                );
            }
            assert_eq!(
                read(flag),
                vec![64 | if fault == 0 { 0 } else { NONFINITE_VALUE }]
            );
        }
        if fault == 0 {
            assert_eq!(actual, expected, "base={base} rows={rows}");
            assert_eq!(grouped, expected, "grouped base={base} rows={rows}");
            assert_eq!(native, expected, "native base={base} rows={rows}");
            assert_eq!(packed, expected, "packed base={base} rows={rows}");
        }
        for output in [&actual, &expected, &grouped, &native, &packed] {
            assert!(output[rows * qw..].iter().all(|&w| w == poison.to_bits()));
        }
        let flag = 64 | if fault == 0 { 0 } else { NONFINITE_VALUE };
        assert_eq!(
            flags.map(read),
            [vec![flag], vec![flag], vec![flag], vec![flag], vec![flag]]
        );
        for (handle, original) in backing.into_iter().zip([k, v]) {
            assert!(
                read(handle)
                    .iter()
                    .copied()
                    .eq(original.into_iter().map(f32::to_bits))
            );
        }
    }
    assert!(
        read(compact)[g.active_words()..]
            .iter()
            .all(|&w| w == poison.to_bits())
    );
}
