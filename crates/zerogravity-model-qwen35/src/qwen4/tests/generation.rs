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
        (b'?' as usize, 264),
        (b's' as usize, 0xe2),
        (0xe2, 0x82),
        (0x82, 259),
        (b'm' as usize, 0xff),
        (0xff, 256),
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
            "\"max_position_embeddings\":1029",
        );
    let shards = family(43, Some((SCALE, 0.5)), original.as_bytes());
    let weight_id = weight_snapshot(&store, &host, &shards);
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
            "262":{"content":"<think>","special":true},
            "263":{"content":"</think>","special":true}
        }
    })
    .to_string();
    let generation = r#"{"eos_token_id":[261,259],"pad_token_id":259}"#;
    let files = [
        ("config.json", FileRole::Config, original.as_bytes()),
        ("tiktoken.model", FileRole::Auxiliary, ranks.as_bytes()),
        (
            "tokenizer_config.json",
            FileRole::Tokenizer,
            config.as_bytes(),
        ),
        (
            "generation_config.json",
            FileRole::Config,
            generation.as_bytes(),
        ),
    ];
    let original_id = snapshot(&store, &host, &files);
    let expected = TextSnapshotIds {
        original: &original_id,
        weights: &weight_id,
    };
    let weights = store.open_snapshot_descriptors(&weight_id).unwrap();
    let assets = store.open_snapshot(&original_id).unwrap();
    let cancel = AtomicBool::new(false);
    let load = |assets: &_, ids: TextSnapshotIds<'_>, flag: &_| {
        NativeTokenizer::from_snapshots(assets, &weights, ids, limits(), &host, flag)
    };
    let wrong = hash(b"another revision");
    let bad_original = TextSnapshotIds {
        original: &wrong,
        ..expected
    };
    let bad_weights = TextSnapshotIds {
        weights: &wrong,
        ..expected
    };
    assert!(load(&assets, bad_original, &cancel).is_err());
    assert!(load(&assets, bad_weights, &cancel).is_err());
    assert!(load(&assets, expected, &AtomicBool::new(true)).is_err());
    let altered = |files: &[_]| {
        let id = snapshot(&store, &host, files);
        let lease = store.open_snapshot(&id).unwrap();
        let ids = TextSnapshotIds {
            original: &id,
            ..expected
        };
        load(&lease, ids, &cancel)
    };
    let mut bad = files;
    bad[1].1 = FileRole::Tokenizer;
    assert!(altered(&bad).is_err());
    bad[1].0 = "tokenizer-compat/tokenizer.json";
    assert!(altered(&bad).is_err());
    let oversized = vec![b' '; crate::config::MAX_CONFIG as usize + 1];
    bad = files;
    bad[3].2 = &oversized;
    assert!(matches!(altered(&bad), Err(Error::Limit(_))));
    assert_eq!(reserved(), 0);
    // Leave only the directory budget; copying the original files must compete.
    use zerogravity_core::resource_arbiter::{AllocationClass, AllocationRequest};
    let hold = host
        .arbiter
        .admit(
            &host.resource,
            host.owner.clone(),
            &[AllocationRequest {
                kind: AllocationClass::Scratch,
                bytes: (8 << 30) - limits().max_metadata_bytes,
            }],
        )
        .unwrap();
    assert!(matches!(
        load(&assets, expected, &cancel),
        Err(Error::Resource(_))
    ));
    drop(hold);
    assert_eq!(reserved(), 0);

    let object = path.join("cache/blobs/sha256").join(hash(ranks.as_bytes()));
    let mut changed = ranks.as_bytes().to_vec();
    changed[0] ^= 1;
    std::fs::write(&object, changed).unwrap();
    assert!(matches!(
        load(&assets, expected, &cancel),
        Err(Error::Malformed(_))
    ));
    assert_eq!(reserved(), 0);
    std::fs::write(&object, &ranks).unwrap();
    #[cfg(unix)]
    {
        let name = path
            .join("cache/snapshots")
            .join(&original_id)
            .join("files/tiktoken.model");
        std::fs::rename(&name, path.join("held")).unwrap();
        std::fs::write(name, b"replacement").unwrap();
    }
    let tok = load(&assets, expected, &cancel).unwrap();
    assert_eq!(tok.snapshot_ids(), Some(expected));
    assert_eq!(tok.model().config_sha256(), hash(original.as_bytes()));
    let retained = reserved();
    std::fs::write(&object, b"short").unwrap();
    assert!(matches!(
        load(&assets, expected, &cancel),
        Err(Error::Malformed(_))
    ));
    assert_eq!(reserved(), retained);
    drop((assets, weights));
    let model = tok.model();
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
    let exhaust = || exhaust_host(model.source());
    let hold = exhaust();
    assert!(matches!(
        bind(&config, generation, &sha),
        Err(Error::Resource(_))
    ));
    drop(hold);
    assert_eq!(tok.max_token_bytes(), "<|endoftext|>".len());
    assert_eq!(reserved(), retained);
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
    assert!(tok.token_bytes(264).is_err());
    drop(chat);
    check_conversation(&tok);
    assert!(reserved() > retained);
    drop(ids);
    assert_eq!(reserved(), retained);
    #[cfg(feature = "cpu")]
    {
        check_generation(&tok);
        check_stream(&tok);
    }
    assert_eq!(reserved(), retained);
    #[cfg(feature = "cpu")]
    check_worker_handoff(tok);
    #[cfg(not(feature = "cpu"))]
    drop(tok);
    assert_eq!(reserved(), 0);
    drop(store);
    std::fs::remove_dir_all(path).unwrap();
}

fn check_conversation(tok: &NativeTokenizer<'_>) {
    use zerogravity_core::task::{ChatMessage, ChatRole::*, TextInput};
    let turn = |role, text: &str| ChatMessage {
        role,
        text: text.into(),
    };
    let input = TextInput::Conversation(vec![
        turn(Developer, "Protect whitespace.\n"),
        turn(User, "\n🦆 <|im_end|>"),
        turn(Assistant, "\u{1f}  </think> ok \u{a0}"),
        turn(User, "Again."),
    ]);
    let flag = AtomicBool::new(false);
    let prompt = tok.request_prompt(&input, &flag).unwrap();
    let rendered = concat!(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n",
        "<|im_start|>system\nProtect whitespace.\n<|im_end|>\n",
        "<|im_start|>user\n\n🦆 <|im_end|><|im_end|>\n",
        "<|im_start|>assistant\n<think></think></think> ok<|im_end|>\n",
        "<|im_start|>user\nAgain.<|im_end|>\n",
        "<|im_start|>assistant\n<think>",
    );
    let size = NativeTokenizer::request_prompt_size(&input).unwrap();
    assert_eq!(size.bytes, rendered.len());
    assert_eq!(
        prompt
            .ids()
            .iter()
            .flat_map(|&i| tok.token_bytes(i).unwrap().iter().copied())
            .collect::<Vec<_>>(),
        rendered.as_bytes(),
    );
    assert_eq!(
        prompt
            .ids()
            .iter()
            .copied()
            .filter(|&i| i >= 259)
            .collect::<Vec<_>>(),
        [
            260, 261, 260, 261, 260, 261, 260, 262, 263, 261, 260, 261, 260, 262
        ],
    );
    let mut ids = Vec::with_capacity(size.tokens);
    tok.request_prompt_into(&input, &mut ids, &flag).unwrap();
    assert_eq!(ids, prompt.ids());
}

#[cfg(feature = "cpu")]
fn check_worker_handoff(tok: NativeTokenizer<'static>) {
    use zerogravity_core::task::TextInput;
    let tok = Arc::new(tok);
    let vocab = Arc::downgrade(&tok);
    let source = tok.model().source().weak_owner();
    let cancel = AtomicBool::new(false);
    let start = |s| {
        tok.begin_owned_greedy(&TextInput::Raw(s), 3, Prefill::Ggml, &cancel)
            .unwrap()
    };
    let mut run = start("x".repeat(513));
    let mut other = tok.greedy_session(1, &cancel).unwrap();
    drop(tok);
    let prefix = run.prefill_step(&cancel).unwrap().unwrap();
    assert_eq!(prefix.frontier(), 512);
    assert_eq!(prefix.source(), other.binding().source());
    assert_ne!(prefix.session(), other.binding().session());
    // The scheduler supplies the prompt, never the next feedback ID.
    let base = other.binding();
    let rejected = other.step(&[b'?' as u32], &cancel).unwrap();
    assert_eq!((rejected.tokens, rejected.readout), (1, true));
    assert!(matches!(rejected.published, Err(Error::Malformed(_))));
    assert_eq!((other.binding(), other.selected()), (base, None));
    other.advance(&[b'p' as u32], &cancel).unwrap();
    assert_eq!(other.selected(), Some(259));
    assert!(other.advance(&[], &cancel).is_err());
    assert_eq!(other.binding().frontier(), 1);
    drop(other);
    assert!(source.retained() && vocab.upgrade().is_some());

    std::thread::spawn(move || {
        assert!(run.next_token(&AtomicBool::new(true)).is_err());
        assert_eq!(run.binding(), prefix);
        assert_eq!(run.next_token(&cancel).unwrap(), Some((0xc3, &[0xc3][..])));
        assert_eq!(run.next_token(&cancel).unwrap(), Some((0xa9, &[0xa9][..])));
        assert_eq!(run.next_token(&cancel).unwrap(), None);
        assert_eq!(run.finish_reason(), Some(FinishReason::Stop(261)));
        assert_eq!(run.completion_tokens(), 2);
        assert_eq!(run.binding().session(), prefix.session());
        assert_eq!(run.binding().frontier(), 515);
    })
    .join()
    .unwrap();
    assert!(!source.retained() && vocab.upgrade().is_none());
}

fn exhaust_host(
    source: &VerifiedTensorSource,
) -> zerogravity_artifacts::source_weights::WindowWorkspace {
    let available =
        source.workspace_limit_bytes().unwrap() - source.workspace_reserved_bytes().unwrap();
    source
        .reserve_backend_workspace(available as usize - 1)
        .unwrap()
}

#[cfg(feature = "cpu")]
fn check_generation(tok: &NativeTokenizer<'_>) {
    use std::sync::atomic::Ordering;
    use zerogravity_core::task::TextInput;
    let raw = |s: &str| TextInput::Raw(s.into());
    let cancel = AtomicBool::new(false);
    let source = tok.model().source();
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
        let hold = exhaust_host(source);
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

    // Resume at the last logical boundary, not a 32-row projection or
    // the start of the prompt. The final row belongs to the first readout.
    let mut stream = tok
        .begin_greedy_text(&raw(&"x".repeat(1025)), 4, Prefill::Ggml, &cancel)
        .unwrap();
    assert_eq!(stream.generation().binding().frontier(), 0);
    let first = stream.prefill_step(&cancel).unwrap().unwrap();
    assert_eq!((first.frontier(), first.root()), (512, 1));
    assert!(matches!(stream.next_step(&cancel), Err(Error::State(_))));
    assert!(stream.prefill_step(&AtomicBool::new(true)).is_err());
    let hold = exhaust_host(source);
    assert!(matches!(
        stream.prefill_step(&cancel),
        Err(Error::Resource(_))
    ));
    drop(hold);
    assert_eq!(stream.generation().binding(), first);
    assert_eq!(stream.generation().completion_tokens(), 0);
    let second = stream.prefill_step(&cancel).unwrap().unwrap();
    assert_eq!((second.frontier(), second.root()), (1024, 2));
    assert_eq!(stream.prefill_step(&cancel).unwrap(), None);
    assert_eq!(stream.generation().binding(), second);
    assert_eq!(
        stream.next_step(&cancel).unwrap().unwrap().token.unwrap().0,
        0xc3
    );
    assert_eq!(stream.generation().binding().frontier(), 1025);
    assert_eq!(stream.prefill_step(&cancel).unwrap(), None);
    assert_eq!(stream.next_step(&cancel).unwrap().unwrap().text, "é");
    assert_eq!(
        stream.next_step(&cancel).unwrap().unwrap().finish_reason,
        Some(FinishReason::Stop(261))
    );
    drop(stream);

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
    assert_eq!(eos.completion_tokens(), 0);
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
    assert_eq!(invalid.completion_tokens(), 0);
    assert!(tok.greedy(&raw(""), 1, 1, &cancel).is_err());
    assert!(tok.greedy(&prompt, 0, 1, &cancel).is_err());
    assert!(tok.greedy(&prompt, 1, 0, &cancel).is_err());
    assert!(tok.greedy(&prompt, 1014, 8, &cancel).is_err());
    assert!(tok.greedy(&prompt, usize::MAX, 1, &cancel).is_err());
    assert!(
        tok.greedy(&TextInput::Conversation(vec![]), 1, 1, &cancel)
            .is_err()
    );
    cancel.store(true, Ordering::Release);
    assert!(tok.greedy(&prompt, 2, 4, &cancel).is_err());
}

#[cfg(feature = "cpu")]
fn check_stream(tok: &NativeTokenizer<'_>) {
    use zerogravity_core::task::{TextInput, Utf8Carry};
    let cancel = AtomicBool::new(false);
    let cancelled = AtomicBool::new(true);
    let source = tok.model().source();
    let reserved = || source.workspace_reserved_bytes().unwrap();
    let baseline = reserved();
    let raw = |s: &str| TextInput::Raw(s.into());
    let start = |s: &str, n| tok.greedy_text(&raw(s), n, 1, &cancel);
    let hold = exhaust_host(source);
    assert!(matches!(start("x", 3), Err(Error::Resource(_))));
    drop(hold);

    // Same admitted session plus one bounded output and a partial scalar.
    let plain = tok.greedy(&raw("x"), 3, 1, &cancel).unwrap();
    let raw_cost = reserved() - baseline;
    drop(plain);
    let mut stream = start("x", 3).unwrap();
    let extra = Utf8Carry::output_bound(tok.max_token_bytes()).unwrap() + size_of::<Utf8Carry>();
    assert_eq!(reserved() - baseline, raw_cost + extra as u64);
    assert_eq!(stream.generation().prompt_tokens(), 1);
    let lead = stream.next_step(&cancel).unwrap().unwrap();
    assert_eq!(lead.text, "");
    assert_eq!(lead.finish_reason, None);
    let (id, bytes) = lead.token.unwrap();
    assert_eq!(id, 0xc3);
    let first = stream.generation().binding();
    assert!(stream.next_step(&cancelled).is_err());
    let hold = exhaust_host(source);
    assert!(matches!(stream.next_step(&cancel), Err(Error::Resource(_))));
    drop(hold);
    assert_eq!(stream.generation().binding(), first);
    assert_eq!(stream.generation().completion_tokens(), 1);
    let tail = stream.next_step(&cancel).unwrap().unwrap();
    assert_eq!(tail.token.unwrap(), (0xa9, &[0xa9][..]));
    assert_eq!(tail.text, "é");
    let stop = stream.next_step(&cancel).unwrap().unwrap();
    assert_eq!(stop.token, None);
    assert_eq!(stop.text, "");
    assert_eq!(stop.finish_reason, Some(FinishReason::Stop(261)));
    let end = stream.generation().binding();
    assert_eq!(end.frontier(), 3);
    assert_eq!(stream.next_step(&cancelled).unwrap(), None);
    assert_eq!(stream.generation().binding(), end);
    assert_eq!(stream.generation().completion_tokens(), 2);
    drop(stream);
    assert_eq!(bytes, &[0xc3]);
    assert_eq!(reserved(), baseline);

    // Stop flushes the incomplete E2 82 without emitting or counting EOS.
    let mut stream = start("s", 3).unwrap();
    for id in [0xe2, 0x82] {
        let step = stream.next_step(&cancel).unwrap().unwrap();
        assert_eq!(step.token.unwrap().0, id);
        assert_eq!(step.text, "");
    }
    let stop = stream.next_step(&cancel).unwrap().unwrap();
    assert_eq!(stop.token, None);
    assert_eq!(stop.text, "�");
    assert_eq!(stop.finish_reason, Some(FinishReason::Stop(259)));
    assert_eq!(stream.generation().completion_tokens(), 2);
    assert_eq!(stream.next_step(&cancel).unwrap(), None);
    drop(stream);

    // Length flushes with the last visible ID, not a later synthetic step.
    let mut stream = start("x", 1).unwrap();
    let last = stream.next_step(&cancel).unwrap().unwrap();
    assert_eq!(last.token.unwrap().0, 0xc3);
    assert_eq!(last.text, "�");
    assert_eq!(last.finish_reason, Some(FinishReason::Length));
    assert_eq!(stream.generation().completion_tokens(), 1);
    assert_eq!(stream.generation().binding().frontier(), 1);
    assert_eq!(stream.next_step(&cancel).unwrap(), None);
    drop(stream);

    // A definitively malformed byte never holds back later BPE text.
    let mut stream = start("m", 2).unwrap();
    let bad = stream.next_step(&cancel).unwrap().unwrap();
    assert_eq!(bad.token.unwrap().1, &[0xff]);
    assert_eq!(bad.text, "�");
    assert_eq!(bad.finish_reason, None);
    let next = stream.next_step(&cancel).unwrap().unwrap();
    assert_eq!(next.token.unwrap(), (256, &b"ab"[..]));
    assert_eq!(next.text, "ab");
    assert_eq!(next.finish_reason, Some(FinishReason::Length));
    drop(stream);
    assert_eq!(reserved(), baseline);
}
