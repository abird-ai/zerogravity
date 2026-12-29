//! Private CPU qualification with the original AXERA GGUF and Qwen sidecars.
use super::{PARIS, ResponseEvent, ServingHost, cancel, cpu, leave_headroom};
use crate::{
    Runtime,
    cache::{
        CacheOptions, CacheStore, CommitOutcome, FileRole, Manifest, ManifestEntry, ManifestSource,
    },
    run::{TaskTarget, TextControls, TextTask},
    runtime::TextConfig,
};
use std::{
    path::Path,
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};
use zerogravity_engine::output::OutputStream;

#[cfg(feature = "serve")]
use super::wire;

type Check<T = ()> = Result<T, Box<dyn std::error::Error>>;
const ALIAS: &str = "private-gguf";
const WEIGHTS: &str = "61ada48c7df03a4c60ce2e369acab1bf25ebdcc175165a3529f568899735c08f";
const ORIGINAL: &str = "88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52";

// The original single-file download is Auxiliary, not a runnable snapshot.
// Import the independently approved bytes under explicit roles in scratch only.
fn compose(host: &ServingHost, root: &Path) -> Check<String> {
    let source = CacheStore::open_existing(CacheOptions::new(None, 96 << 30))?;
    let weight = source.open_snapshot_descriptors(WEIGHTS)?;
    let original = source.open_snapshot_descriptors(ORIGINAL)?;
    let file = "qwen3.5-2b-nvfp4.gguf";
    let mut entries = vec![ManifestEntry::new(
        file,
        "8791c0e619969a325ac5a00e79d001ae2b5bcb6e86ce4d669add06f234c010b6",
        1_612_176_288,
        FileRole::Weights,
    )?];
    for (path, role) in [
        ("config.json", FileRole::Config),
        ("tokenizer.json", FileRole::Tokenizer),
    ] {
        entries.push(
            original
                .manifest()
                .entries()
                .iter()
                .find(|e| e.path() == path && e.role() == role)
                .ok_or("missing original component")?
                .clone(),
        );
    }
    let manifest = Manifest::new(
        ManifestSource::new("local", "axera-qwen35", ORIGINAL)?,
        entries,
        &Default::default(),
    )?;
    let digest = manifest.digest()?;
    let cache = CacheStore::open(CacheOptions::new(Some(root.into()), 2 << 30))?;
    if !cache.list_snapshots()?.contains(&digest) {
        let mut tx = cache.begin(
            manifest,
            &host.transfer_admission(ALIAS, "import")?,
            Arc::new(AtomicBool::new(false)),
        )?;
        tx.import_object(file, &mut weight.file(file)?)?;
        for path in ["config.json", "tokenizer.json"] {
            tx.import_object(path, &mut original.file(path)?)?;
        }
        if let CommitOutcome::DurabilityUnknown { cause, .. } = tx.commit(None)? {
            return Err(cause.into());
        }
    }
    Ok(digest)
}

fn submit(runtime: &Runtime, input: &str, limit: usize) -> Check<Box<dyn OutputStream>> {
    Ok(runtime.submit_task(TextTask {
        target: TaskTarget::Model(ALIAS),
        input,
        controls: TextControls {
            observe_tokens: true,
            ..TextControls::new(limit.try_into()?)
        },
    })?)
}

fn complete(runtime: &Runtime, input: &str, limit: usize) -> Check<serde_json::Value> {
    let start = Instant::now();
    let mut request = submit(runtime, input, limit)?;
    let mut ids = Vec::new();
    let mut text = String::new();
    let mut first = None;
    loop {
        match request.next()? {
            Some(ResponseEvent::TokenText { text: delta, token }) => {
                first.get_or_insert_with(|| start.elapsed().as_secs_f64());
                assert_eq!(token.index, ids.len());
                ids.push(token.id);
                text.push_str(&delta);
            }
            Some(ResponseEvent::Done {
                output,
                prompt_tokens,
                cached_prompt_tokens: 0,
                completion_tokens,
                reasoning_tokens: 0,
                finish_reason,
            }) => {
                assert_eq!(text, output);
                assert_eq!(completion_tokens, ids.len());
                assert!(request.next()?.is_none());
                return Ok(
                    serde_json::json!({"prompt":prompt_tokens,"ids":ids,"output":text,"finish":finish_reason,"first":first,"elapsed":start.elapsed().as_secs_f64()}),
                );
            }
            Some(ResponseEvent::Error(e)) => return Err(e.into()),
            _ => panic!("missing token or terminal usage"),
        }
    }
}

#[cfg(feature = "serve")]
fn check_http(runtime: &Runtime) -> Check {
    use std::io::BufReader;
    let server = runtime
        .server()
        .bind(([127, 0, 0, 1], 0).into())
        .build()?
        .start()?;
    let body = serde_json::json!({"model":ALIAS,"prompt":PARIS,"max_tokens":8});
    let mut input = BufReader::new(wire::connect(
        server.local_addr(),
        "/v1/completions",
        &body,
        "stop",
    ));
    let head = wire::headers(&mut input);
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    let doc: serde_json::Value = serde_json::from_reader(input)?;
    assert_eq!(doc["choices"][0]["text"], "Paris");
    assert_eq!(doc["choices"][0]["finish_reason"], "stop");
    assert_eq!(doc["usage"], super::uncached_usage(19, 1));
    server.shutdown()?;
    Ok(())
}

#[test]
#[ignore = "managed AXERA and Qwen originals, ZG_GGUF_TEST_CACHE scratch; run alone in release"]
fn private_gguf_completion() -> Check {
    let root = std::path::PathBuf::from(std::env::var("ZG_GGUF_TEST_CACHE")?);
    let config = TextConfig {
        workers: 1,
        active_per_worker: 1,
        max_context: 18432,
        max_output: 256,
        host_mib: 4096,
        max_pending: Some(2),
    };
    let host = ServingHost::new(config.host_mib)?;
    let admission = host.transfer_admission(ALIAS, "startup")?;
    crate::cpu::runtime::admit_global_rayon(&admission)?;
    crate::tokenize_admission::approve_arbiter(&admission, "bootstrap")?;
    let totals = || host.budget_snapshot().unwrap().totals();
    let baseline = totals();
    let digest = compose(&host, &root)?;
    // The same complete, role-bound snapshot stays ineligible for public serving.
    let source = crate::prepare::source::CachedGguf::pinned(&root, &digest)?;
    let source = crate::prepare::source::GgufSource::Cached(Box::new(source));
    let refused = super::local::load(ALIAS, &source, &host, None, config.max_context)
        .err()
        .expect("public scaled GGUF must refuse");
    assert!(matches!(refused.into_core(), crate::Error::Unsupported(_)));
    assert_eq!(totals(), baseline);
    let runtime = Runtime::builder().build()?;
    let load = |cancel| {
        cpu::load_private_gguf(
            &runtime,
            ALIAS,
            &root,
            &digest,
            config,
            &AtomicBool::new(cancel),
        )
    };
    assert_eq!(load(true).unwrap_err().status, 499);
    let pressure = leave_headroom(&host, 64 << 20)?;
    assert_eq!(load(false).unwrap_err().status, 503);
    drop(pressure);
    assert!(runtime.scheduler_snapshot()?.is_none());
    assert_eq!(totals(), baseline);
    load(false)?;
    let snapshot = runtime.snapshot()?;
    let caps = snapshot.catalog[0].capabilities.as_ref().unwrap();
    assert!(!caps.chat_allowed && !caps.realtime_text);
    assert_eq!(
        caps.details
            .artifact
            .as_ref()
            .unwrap()
            .cache_snapshot
            .as_ref(),
        Some(&digest)
    );
    eprintln!("loaded host bytes: {}", totals().1);
    // Admit ingress, deny the full session reservation, then retry on the same worker.
    let pressure = leave_headroom(&host, 128 << 20)?;
    let mut refused = submit(&runtime, PARIS, 8)?;
    let Some(ResponseEvent::Error(err)) = refused.next()? else {
        panic!("expected session refusal before any output");
    };
    assert_eq!(err.status, 503);
    assert!(refused.next()?.is_none());
    drop(refused);
    drop(pressure);
    let mut interrupted = submit(&runtime, "The capital of France is", 64)?;
    assert!(matches!(
        interrupted.next()?,
        Some(ResponseEvent::TokenText { .. })
    ));
    cancel(interrupted.as_mut())?;
    drop(interrupted);
    let stop = complete(&runtime, PARIS, 8)?;
    assert_eq!(stop["prompt"], 19);
    assert_eq!(stop["ids"], serde_json::json!([57590]));
    assert_eq!(stop["output"], "Paris");
    assert_eq!(stop["finish"], "stop");
    #[cfg(feature = "serve")]
    check_http(&runtime)?;
    if let Some(path) = std::env::var_os("ZG_GGUF_WORKLOAD") {
        let document: serde_json::Value = serde_json::from_reader(std::fs::File::open(path)?)?;
        for request in document["requests"].as_array().ok_or("requests")? {
            let input = request["prompt"].as_str().ok_or("prompt")?;
            let limit = usize::try_from(request["max_tokens"].as_u64().ok_or("max_tokens")?)?;
            eprintln!("completion {}", complete(&runtime, input, limit)?);
        }
    }
    runtime.shutdown()?;
    assert_eq!(totals(), baseline);
    eprintln!("released to {} host bytes", baseline.1);
    Ok(())
}
