//! Independent original operator data; never runtime inputs from expected outputs.
use super::*;
use crate::accelerator::SourceIdentity;
use zerogravity_core::{
    encoding::{ScalarDType, StoredTensorEncoding},
    source::SourceTensorRef,
};

use super::rows_reference::{Archive, number};
fn source() -> SourceIdentity {
    SourceIdentity::for_new_allocation().unwrap()
}

#[test]
#[ignore = "requires independently captured original source Conv4 and attention archive"]
fn original_convolution_calls() {
    let archive = Archive::open();
    let mut words = 0;
    let mut cases = 0;
    for call in archive.doc["calls"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|v| v["operation"] == "conv")
    {
        let case = number(call, "case");
        let rows = number(call, "rows");
        let channels = number(call, "channels");
        let input = archive.values(case, "input");
        let prior = archive.values(case, "prior");
        let shape = [channels as u64, 1, 4];
        let source = source();
        let done = conv::rows::causal_bf16(conv::rows::Inputs {
            source,
            tensor_name: "original.conv.weight",
            weight: SourceTensorRef {
                kind: StoredTensorEncoding::Scalar(ScalarDType::Bf16),
                shape: &shape,
                packed_bytes: archive.bytes(case, "weight"),
            },
            activation: &input,
            rows,
            previous: call["initialized"]
                .as_bool()
                .unwrap()
                .then_some(prior.as_slice()),
        })
        .unwrap();
        words += archive.compare(case, "raw", &done.raw_bf16);
        words += archive.compare(case, "after", &done.state);
        let activated = transcendentals::silu_bf16_widened_f32_contiguous16(source, &done.raw_bf16)
            .unwrap()
            .into_iter()
            .map(|v| norm::round_bf16(v).unwrap())
            .collect::<Vec<_>>();
        words += archive.compare(case, "activated", &activated);
        cases += 1;
        eprintln!(
            "SOURCE_CONV_ROWS_CASE case={case} rows={rows} initialized={} exact=true",
            call["initialized"]
        );
    }
    assert_eq!(cases, 12);
    eprintln!("SOURCE_CONV_ROWS_EXACT cases={cases} words={words} trained_model=false gpu=false");
}

#[test]
#[ignore = "requires independently captured original source Conv4 and attention archive"]
fn original_full_call_attention() {
    let archive = Archive::open();
    let mut words = 0;
    let mut cases = 0;
    for call in archive.doc["calls"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|v| v["operation"] == "attention")
    {
        let case = number(call, "case");
        let rows = number(call, "rows");
        let tokens = number(call, "tokens");
        let query = archive.values(case, "query");
        let key = archive.values(case, "key");
        let value = archive.values(case, "value");
        let done = attention::rows::causal_bf16(
            attention::rows::Inputs {
                source: source(),
                query: &query,
                keys: &key,
                values: &value,
                rows,
                prior_tokens: number(call, "base"),
                query_heads: number(call, "heads"),
                kv_heads: number(call, "kv_heads"),
                width: number(call, "width"),
            },
            None,
        )
        .unwrap();
        for (label, data) in [
            ("dots", &done.dots),
            ("scores", &done.scores),
            ("probabilities", &done.probabilities),
            ("context", &done.context),
        ] {
            words += archive.compare(case, label, data);
        }
        cases += 1;
        eprintln!("SOURCE_ATTENTION_ROWS_CASE case={case} rows={rows} tokens={tokens} exact=true");
    }
    assert_eq!(cases, 20);
    eprintln!(
        "SOURCE_ATTENTION_ROWS_EXACT cases={cases} words={words} trained_model=false gpu=false"
    );
}

#[test]
fn grouped_slab_heads_match_serial_attention() {
    let data = |len: usize, stride: usize| {
        (0..len)
            .map(|i| ((i * stride % 37) as f32 - 18.0) / 32.0)
            .collect::<Vec<_>>()
    };
    let q = data(4 * 256, 3);
    let k = data(257 * 512, 5);
    let v = data(257 * 512, 11);
    let keys: Vec<_> = k.chunks_exact(512).collect();
    let values: Vec<_> = v.chunks_exact(512).collect();
    let inputs = |start: usize| attention::rows::Inputs {
        source: source(),
        query: &q,
        keys: &keys[start..],
        values: &values[start..],
        rows: 1,
        prior_tokens: 256,
        query_heads: 4,
        kv_heads: 2,
        width: 256,
    };
    let run = || attention::rows::causal_bf16_slabs(inputs(0), None).unwrap();
    let serial = run();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let mut history: Vec<f32> = keys[..256]
        .iter()
        .zip(&values)
        .flat_map(|(&k, &v)| k.iter().chain(v).copied())
        .collect();
    let mut draft = Vec::with_capacity(std::mem::size_of_val(history.as_slice()));
    let staged = pool.install(|| {
        let prefix = attention::rows::Bf16Prefix::stage(&history, &mut draft).unwrap();
        prefix.causal_slabs(inputs(256), None).unwrap()
    });
    let bits = |x: &f32| x.to_bits();
    for got in [pool.install(run), staged] {
        for (a, b) in [
            (&serial.dots, &got.dots),
            (&serial.scores, &got.scores),
            (&serial.probabilities, &got.probabilities),
            (&serial.context, &got.context),
        ] {
            assert!(a.iter().map(bits).eq(b.iter().map(bits)));
        }
    }
    assert!(
        draft
            .iter()
            .copied()
            .eq(history.iter().flat_map(|x| x.to_le_bytes()))
    );
    draft.clear();
    // Every contraction residue mod 4, including the 259→260 PV boundary.
    let prefix = attention::rows::Bf16Prefix::stage(&history, &mut draft).unwrap();
    let queries = data(4 * 4 * 256, 3);
    let k = data(4 * 512, 5);
    let v = data(4 * 512, 11);
    let keys: Vec<_> = k.chunks_exact(512).collect();
    let values: Vec<_> = v.chunks_exact(512).collect();
    let tile = attention::rows::Inputs {
        query: &queries,
        keys: &keys,
        values: &values,
        rows: 4,
        ..inputs(256)
    };
    let got = pool.install(|| prefix.cached_context(tile, || Ok(())).unwrap());
    for (i, (query, actual)) in queries
        .chunks_exact(q.len())
        .zip(got.chunks_exact(q.len()))
        .enumerate()
    {
        let single = prefix
            .causal_slabs(
                attention::rows::Inputs {
                    query,
                    keys: &keys[..=i],
                    values: &values[..=i],
                    prior_tokens: 256 + i,
                    ..inputs(256)
                },
                None,
            )
            .unwrap();
        assert!(actual.iter().map(bits).eq(single.context.iter().map(bits)));
    }
    draft.clear();
    for i in [0, history.len() / 2 + 32, history.len() - 1] {
        let saved = std::mem::replace(&mut history[i], f32::from_bits(1));
        assert!(
            pool.install(|| attention::rows::Bf16Prefix::stage(&history, &mut draft))
                .is_err()
        );
        assert!(draft.is_empty());
        history[i] = saved;
    }
}

#[test]
fn causal_rows_mask_future_values_but_keep_the_complete_contraction() {
    let query = vec![0.0; 512];
    let keys = vec![0.0; 512];
    let mut values = vec![1.0; 512];
    values[256..].fill(3.0);
    let input = || attention::rows::Inputs {
        source: source(),
        query: &query,
        keys: &keys,
        values: &values,
        rows: 2,
        prior_tokens: 0,
        query_heads: 1,
        kv_heads: 1,
        width: 256,
    };
    let done = attention::rows::causal_bf16(input(), None).unwrap();
    assert_eq!(done.probabilities, [1.0, 0.0, 0.5, 0.5]);
    assert!(
        done.context[..256]
            .iter()
            .all(|v| v.to_bits() == 1.0f32.to_bits())
    );
    assert!(
        done.context[256..]
            .iter()
            .all(|v| v.to_bits() == 2.0f32.to_bits())
    );
    let cancelled = std::sync::atomic::AtomicBool::new(true);
    assert!(attention::rows::causal_bf16(input(), Some(&cancelled)).is_err());
    let mut invalid = input();
    invalid.prior_tokens = usize::MAX;
    assert!(attention::rows::causal_bf16(invalid, None).is_err());
    let mut invalid = input();
    invalid.rows = 65;
    assert!(attention::rows::causal_bf16(invalid, None).is_err());
    let mut invalid = input();
    invalid.kv_heads = 0;
    assert!(attention::rows::causal_bf16(invalid, None).is_err());
    let mut invalid = input();
    invalid.source = SourceIdentity::unbound();
    assert!(attention::rows::causal_bf16(invalid, None).is_err());
    let mut wrong = values.clone();
    wrong[511] = f32::from_bits(0x3f80_0001);
    let mut invalid = input();
    invalid.values = &wrong;
    assert!(attention::rows::causal_bf16(invalid, None).is_err());
}
