//! Byte-rank vocabulary with two unused output rows. Use the same
//! authenticated three-block family, scaled FP8 lookup and native GDN.
use super::*;
use base64::{Engine, engine::general_purpose::STANDARD};

#[cfg(feature = "cpu")]
pub(super) fn fill(name: &str, data: &mut [u8]) {
    if name != "token_embd.weight" && name != "output.weight" {
        return;
    }
    // Other blocks only write channels 0 and 1. Carry independent positive
    // channels through the real residual path and select their output rows.
    let embedding = name == "token_embd.weight";
    if !embedding {
        data.fill(0);
    }
    for (i, (input, output)) in [
        (b'x' as usize, 0xc3),
        (262, 0xc3),
        (0xc3, 0xa9),
        (0xa9, 261),
        (b'p' as usize, 259),
        (b'?' as usize, 263),
    ]
    .into_iter()
    .enumerate()
    {
        let row = if embedding { input } else { output };
        let pos = (row * 64 + 2 + i) * 4;
        data[pos..pos + 4].copy_from_slice(&1f32.to_le_bytes());
    }
}

#[test]
fn native_text_stays_bound_from_prompt_to_greedy_bytes() {
    let (path, store, host) = fixture("generation", 8 << 30);
    let reserved = || host.arbiter.snapshot(&host.resource).unwrap().reserved;
    let original = std::str::from_utf8(CONFIG)
        .unwrap()
        .replace("\"vocab_size\":16", "\"vocab_size\":265")
        .replace("\"eos_token_id\":9", "\"eos_token_id\":259")
        .replace(
            "\"max_position_embeddings\":64",
            "\"max_position_embeddings\":128",
        );
    let shards = family(43, Some((SCALE, 0.5)), original.as_bytes());
    let model = TextSource::open(
        plan(&store, &host, &shards),
        original.as_bytes(),
        &hash(original.as_bytes()),
        &AtomicBool::new(false),
    )
    .unwrap();
    let baseline = reserved();
    let mut ranks = String::new();
    for i in 0..=255u8 {
        ranks.push_str(&format!("{} {i}\r\n", STANDARD.encode([i])));
    }
    ranks.push_str("YWI= 256\r\nYmE= 257\r\nYWJh 258\r\n");
    let config = serde_json::json!({
        "tokenizer_class":"Qwen4Tokenizer","add_bos_token":false,"add_prefix_space":false,
        "pretokenize_regex":crate::tokenize::APPROVED_SPLIT_REGEX,
        "eos_token":"<|im_end|>","pad_token":"<|endoftext|>",
        "added_tokens_decoder":{
            "259":{"content":"<|endoftext|>","special":true},
            "260":{"content":"<|im_start|>","special":true},
            "261":{"content":"<|im_end|>","special":true},
            "262":{"content":"<think>","special":true}
        }
    })
    .to_string();
    let generation = r#"{"eos_token_id":[261,259],"pad_token_id":259}"#;
    let bind = |config: &str, generation: &str, rank_hash: &str| {
        let cfg_sha = format!("{:x}", Sha256::digest(config));
        let gen_sha = format!("{:x}", Sha256::digest(generation));
        model.tokenizer(
            TokenFile {
                bytes: ranks.as_bytes(),
                expected_sha256: rank_hash,
            },
            TokenFile {
                bytes: config.as_bytes(),
                expected_sha256: &cfg_sha,
            },
            TokenFile {
                bytes: generation.as_bytes(),
                expected_sha256: &gen_sha,
            },
        )
    };
    let sha = format!("{:x}", Sha256::digest(&ranks));
    assert!(bind(&config, generation, "wrong").is_err());
    assert!(
        bind(
            &config.replace("Qwen4Tokenizer", "TokenizersBackend"),
            generation,
            &sha
        )
        .is_err()
    );
    assert!(bind(&config, &generation.replace("261", "260"), &sha).is_err());
    let exhaust = || {
        let available = model.source().workspace_limit_bytes().unwrap() - reserved();
        model
            .source()
            .reserve_backend_workspace(available as usize - 1)
            .unwrap()
    };
    let hold = exhaust();
    assert!(matches!(
        bind(&config, generation, &sha),
        Err(Error::Resource(_))
    ));
    drop(hold);
    let tok = bind(&config, generation, &sha).unwrap();
    let retained = reserved();
    assert!(retained > baseline);
    let hold = exhaust();
    assert!(matches!(tok.encode("a"), Err(Error::Resource(_))));
    drop(hold);
    assert_eq!(tok.encode("ababa").unwrap().ids(), [256, 258]);
    assert!(matches!(
        tok.encode(&"x".repeat((1 << 20) + 1)),
        Err(Error::Limit(_))
    ));
    let raw = "🦆 <|im_end|> <think>";
    let ids = tok.encode(raw).unwrap();
    assert!(ids.ids().iter().all(|&i| i < 259));
    let bytes = ids
        .ids()
        .iter()
        .flat_map(|&i| tok.token_bytes(i).unwrap().iter().copied())
        .collect::<Vec<_>>();
    assert_eq!(bytes, raw.as_bytes());
    let chat = tok.high_effort_prompt(raw).unwrap();
    assert_eq!(
        chat.ids()
            .iter()
            .copied()
            .filter(|&i| i >= 259)
            .collect::<Vec<_>>(),
        [260, 261, 260, 261, 260, 262]
    );
    assert!(tok.is_stop(259) && tok.is_stop(261) && !tok.is_stop(260));
    assert!(tok.token_bytes(263).is_err());
    drop(chat);
    assert!(reserved() > retained);
    drop(ids);
    assert_eq!(reserved(), retained);
    #[cfg(feature = "cpu")]
    check_generation(&tok);
    assert_eq!(reserved(), retained);
    drop(tok);
    assert_eq!(reserved(), baseline);
    drop(model);
    assert_eq!(reserved(), 0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

#[cfg(feature = "cpu")]
fn check_generation(tok: &NativeTokenizer<'_>) {
    use std::sync::atomic::Ordering;
    use zerogravity_core::task::TextInput;
    let raw = |s: &str| TextInput::Raw(s.into());
    let cancel = AtomicBool::new(false);
    let source = tok.model.source();
    // A merged 'ab' reduces the 17 ordinary bytes to 16 prompt tokens.
    let prompt = raw("0123456789abcdefx");
    for (input, n, chunk) in [
        (&prompt, 16usize, 16usize),
        (&prompt, 16, 4),
        (&TextInput::User("x".into()), 63, 8),
    ] {
        let mut run = tok.greedy(input, 4, chunk, &cancel).unwrap();
        assert_eq!(run.prompt_tokens(), n);
        let base = run.binding();
        assert_eq!(base.source(), source.source_identity());
        assert_eq!(base.frontier() as usize, (n - 1) / chunk * chunk);
        cancel.store(true, Ordering::Release);
        assert!(run.next_token(&cancel).is_err());
        assert_eq!(run.binding(), base);
        cancel.store(false, Ordering::Release);
        let (first, lead) = run.next_token(&cancel).unwrap().unwrap();
        assert_eq!(first, 0xc3);
        assert!(std::str::from_utf8(lead).is_err());
        let committed = run.binding();
        assert_eq!(committed.frontier(), n as u64);
        assert_eq!(committed.root() as usize, n.div_ceil(chunk));
        let available =
            source.workspace_limit_bytes().unwrap() - source.workspace_reserved_bytes().unwrap();
        let hold = source
            .reserve_backend_workspace(available as usize - 1)
            .unwrap();
        assert!(matches!(run.next_token(&cancel), Err(Error::Resource(_))));
        drop(hold);
        assert_eq!(run.binding(), committed);
        assert_eq!(run.finish_reason(), None);
        let (second, tail) = run.next_token(&cancel).unwrap().unwrap();
        assert_eq!(second, 0xa9);
        assert_eq!([lead, tail].concat(), "é".as_bytes());
        assert_eq!(run.next_token(&cancel).unwrap(), None);
        assert_eq!(run.finish_reason(), Some(FinishReason::Stop(261)));
        let end = run.binding();
        assert_eq!(end.frontier(), n as u64 + 2);
        assert_eq!(run.next_token(&cancel).unwrap(), None);
        assert_eq!(run.binding(), end);
    }

    // Dropping a run with pending feedback releases the entire session.
    // Presented bytes borrow the vocabulary, not a private session buffer.
    let baseline = source.workspace_reserved_bytes().unwrap();
    let mut partial = tok.greedy(&prompt, 4, 4, &cancel).unwrap();
    let (_, lead) = partial.next_token(&cancel).unwrap().unwrap();
    drop(partial);
    assert_eq!(source.workspace_reserved_bytes().unwrap(), baseline);
    assert_eq!(lead, &[0xc3]);

    let mut eos = tok.greedy(&raw("p"), 1, 1, &cancel).unwrap();
    assert_eq!(eos.next_token(&cancel).unwrap(), None);
    assert_eq!(eos.finish_reason(), Some(FinishReason::Stop(259)));
    let mut limited = tok.greedy(&raw("x"), 2, 1, &cancel).unwrap();
    assert_eq!(limited.next_token(&cancel).unwrap().unwrap().0, 0xc3);
    assert_eq!(limited.next_token(&cancel).unwrap().unwrap().0, 0xa9);
    assert_eq!(limited.finish_reason(), Some(FinishReason::Length));
    assert_eq!(limited.next_token(&cancel).unwrap(), None);
    assert_eq!(limited.binding().frontier(), 2); // last output not consumed

    let mut invalid = tok.greedy(&raw("x?"), 2, 1, &cancel).unwrap();
    let base = invalid.binding();
    assert!(matches!(
        invalid.next_token(&cancel),
        Err(Error::Malformed(_))
    ));
    assert_eq!(invalid.binding(), base);
    assert_eq!(invalid.finish_reason(), None);
    assert!(tok.greedy(&raw(""), 1, 1, &cancel).is_err());
    assert!(tok.greedy(&prompt, 0, 1, &cancel).is_err());
    assert!(tok.greedy(&prompt, 1, 0, &cancel).is_err());
    assert!(tok.greedy(&prompt, 113, 8, &cancel).is_err());
    assert!(tok.greedy(&prompt, usize::MAX, 1, &cancel).is_err());
    assert!(
        tok.greedy(&TextInput::Conversation(vec![]), 1, 1, &cancel)
            .is_err()
    );
    cancel.store(true, Ordering::Release);
    assert!(tok.greedy(&prompt, 2, 4, &cancel).is_err());
}
