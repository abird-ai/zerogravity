//! Public loopback HTTP on the same runtime/worker; supervised private netns only.
#[path = "qwen_hip_http/progress.rs"]
mod progress;

use super::{population::Harness, *};
use serde_json::json;
use std::{collections::BTreeSet, net::TcpStream, sync::Barrier};

#[path = "qwen_source_http.rs"]
mod protocol;
use protocol::*;

#[test]
#[ignore = "approved gfx1151/source, private loopback netns, fresh release process"]
fn public_source_http_population_json_sse_disconnect_and_replay() {
    let label = std::env::var("ZG_QWEN_HIP_SDK_MODEL").unwrap();
    let clients: usize = std::env::var("ZG_QWEN_HIP_CLIENTS")
        .unwrap()
        .parse()
        .unwrap();
    let mode = std::env::var("ZG_QWEN_HIP_POPULATION").unwrap();
    assert!([1, 4, 8, 16, 32, 64].contains(&clients));
    assert!(matches!(mode.as_str(), "complete" | "disconnect"));
    // The launch wrapper verifies namespace ownership before enabling only lo.
    assert_eq!(std::env::var("ZG_PRIVATE_LOOPBACK").as_deref(), Ok("1"));
    let h = Harness::open(&label, clients.min(8), 514, 3, clients + 1);
    let (prompt, expected) = h.canonical();
    let expected_text = h.tokenizer.decode(&expected, true).unwrap();
    let server = h
        .runtime
        .server()
        .bind("127.0.0.1:0".parse().unwrap())
        .limits(zerogravity::serving::ingress::IngressLimits {
            connections: clients,
            body_bytes: 64 * 1024,
            output_bytes: 64 * 1024,
        })
        .enable_per_request_metrics(true)
        .build()
        .unwrap()
        .start()
        .unwrap();
    let address = server.local_addr();
    refuse_chat(address);
    let barrier = Barrier::new(clients);
    let outcomes = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for i in 0..clients {
            let disconnect = mode == "disconnect" && i % 3 == 0;
            let stream = disconnect || i % 2 != 0;
            let body = json!({"model":if i%2==0 {"source"} else {"alias"},"prompt":prompt,"max_tokens":3,"stream":stream,"return_token_ids":true});
            let (barrier, expected, text) = (&barrier, &expected, &expected_text);
            handles.push(scope.spawn(move || {
                barrier.wait();
                completion(
                    address,
                    body,
                    expected,
                    text,
                    &format!("population-{i}"),
                    disconnect,
                    47,
                )
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    let mut responses = BTreeSet::new();
    let mut sessions = BTreeSet::new();
    let mut disconnects = 0;
    for outcome in outcomes {
        if let Some((response, session)) = outcome {
            assert!(responses.insert(response));
            assert!(sessions.insert(session));
        } else {
            disconnects += 1;
        }
    }
    assert_eq!(responses.len() + disconnects, clients);
    let metrics = server.metrics();
    server.shutdown().unwrap();
    assert!(TcpStream::connect(address).is_err());
    assert!(!h.runtime.status().closed);
    let replay = complete(
        h.runtime.request_text(request("alias", &prompt)).unwrap(),
        47,
        h.tokenizer.as_ref(),
    );
    assert_eq!(replay.ids, expected);
    assert!(sessions.insert(replay.roots[0].producer_root.unwrap().session_id));
    let admission = h.admission();
    assert_eq!(admission["failed_gpu_quanta"], 0);
    assert_eq!(admission["gpu_fused_batches"], 0);
    println!(
        "SOURCE_HTTP_OUTCOME model={label} mode={mode} offered={clients} completed_readers={} disconnect_requested={disconnects} active_limit={} accepted_http_requests={} fused_cohorts=false original_ids=true sdk_replay=true full_float_comparisons=0 admission={admission}",
        responses.len(),
        clients.min(8),
        metrics.accepted_requests
    );
    h.retire();
    println!("SOURCE_HTTP_PASS model={label} mode={mode} offered={clients}");
}

#[test]
#[ignore = "approved original reference, gfx1151, private loopback, fresh release process"]
fn public_source_http_completion_disconnect_and_replay() {
    if cfg!(debug_assertions) {
        panic!("release physical target required");
    }
    assert_eq!(std::env::var("ZG_PRIVATE_LOOPBACK").as_deref(), Ok("1"));
    let label = std::env::var("ZG_QWEN_HIP_SDK_MODEL").unwrap();
    let h = Harness::open(&label, 1, 514, 3, 2);
    let (prompt, expected) = h.canonical();
    let text = h.tokenizer.decode(&expected, true).unwrap();
    let server = h
        .runtime
        .server()
        .bind("127.0.0.1:0".parse().unwrap())
        .limits(zerogravity::serving::ingress::IngressLimits {
            connections: 2,
            body_bytes: 64 * 1024,
            output_bytes: 64 * 1024,
        })
        .enable_per_request_metrics(true)
        .build()
        .unwrap()
        .start()
        .unwrap();
    let address = server.local_addr();
    refuse_chat(address);
    let mut responses = BTreeSet::new();
    let mut sessions = BTreeSet::new();
    for (id, alias, streaming, disconnect) in [
        ("json", "source", false, false),
        ("sse", "alias", true, false),
        ("disconnect", "source", true, true),
    ] {
        let body = json!({"model":alias,"prompt":prompt,"max_tokens":3,"stream":streaming,"return_token_ids":true});
        let outcome = completion(address, body, &expected, &text, id, disconnect, 47);
        if disconnect {
            assert!(outcome.is_none());
        } else {
            let (response, session) = outcome.unwrap();
            assert!(responses.insert(response));
            assert!(sessions.insert(session));
        }
    }
    assert_eq!(responses.len(), 2);
    server.shutdown().unwrap();
    assert!(TcpStream::connect(address).is_err());
    assert!(!h.runtime.status().closed);
    let replay = complete(
        h.runtime.request_text(request("alias", &prompt)).unwrap(),
        47,
        h.tokenizer.as_ref(),
    );
    assert_eq!(replay.ids, expected);
    assert!(sessions.insert(replay.roots[0].producer_root.unwrap().session_id));
    let admission = h.admission();
    assert_eq!(admission["failed_gpu_quanta"], 0);
    assert_eq!(admission["queued_requests"], 0);
    assert_eq!(admission["gpu_fused_batches"], 0);
    println!(
        "SOURCE_HTTP_SEQUENTIAL_OUTCOME model={label} concurrent_clients=1 active_limit=1 completed_readers=2 disconnect_requested=1 json=true sse=true original_ids=true sdk_replay=true fused_cohorts=false full_float_comparisons=0 admission={admission}"
    );
    h.retire();
    println!("SOURCE_HTTP_SEQUENTIAL_PASS model={label}");
}

#[test]
#[ignore = "approved populated original, gfx1151, private loopback, fresh release process"]
fn public_source_populated_http_json_sse_disconnect_and_replay() {
    let label = std::env::var("ZG_QWEN_HIP_SDK_MODEL").unwrap();
    let capacity: usize = std::env::var("ZG_QWEN_CONTEXT").unwrap().parse().unwrap();
    let reference = super::contexts::ContextReference::open(&label);
    let case = reference.case(capacity);
    let mode = std::env::var("ZG_QWEN_HIP_POPULATION").unwrap();
    assert!(matches!(mode.as_str(), "complete" | "disconnect"));
    assert_eq!(std::env::var("ZG_PRIVATE_LOOPBACK").as_deref(), Ok("1"));
    let h = Harness::open(&label, 2, capacity, 3, 3);
    let (prompt, expected) = reference.trajectory(case, capacity, h.tokenizer.as_ref());
    let expected_text = h.tokenizer.decode(&expected, true).unwrap();
    let server = h
        .runtime
        .server()
        .bind("127.0.0.1:0".parse().unwrap())
        .limits(zerogravity::serving::ingress::IngressLimits {
            connections: 2,
            body_bytes: 128 * 1024,
            output_bytes: 64 * 1024,
        })
        .enable_per_request_metrics(true)
        .build()
        .unwrap()
        .start()
        .unwrap();
    let address = server.local_addr();
    // Long transport framing here; SDK/context and population cover concurrency.
    let outcomes = (0..2).map(|i| {
        let body = json!({"model":if i == 0 {"source"} else {"alias"},"prompt":prompt,"max_tokens":3,"stream":i==0,"return_token_ids":true});
        assert!(serde_json::to_vec(&body).unwrap().len() <= 128*1024);
        completion(address,body,&expected,&expected_text,&format!("context-{i}"),mode == "disconnect" && i == 0,capacity-2)
    }).collect::<Vec<_>>();
    let mut sessions = BTreeSet::new();
    let mut responses = BTreeSet::new();
    let mut disconnects = 0;
    for outcome in outcomes {
        if let Some((response, session)) = outcome {
            assert!(responses.insert(response));
            assert!(sessions.insert(session));
        } else {
            disconnects += 1;
        }
    }
    assert_eq!(disconnects, usize::from(mode == "disconnect"));
    assert_eq!(sessions.len() + disconnects, 2);
    server.shutdown().unwrap();
    assert!(TcpStream::connect(address).is_err());
    assert!(!h.runtime.status().closed);
    let replay = complete(
        h.runtime.request_text(request("source", &prompt)).unwrap(),
        capacity - 2,
        h.tokenizer.as_ref(),
    );
    assert_eq!(replay.ids, expected);
    assert!(sessions.insert(replay.roots[0].producer_root.unwrap().session_id));
    let admission = h.admission();
    assert_eq!(admission["failed_gpu_quanta"], 0);
    assert_eq!(admission["queued_requests"], 0);
    assert_eq!(admission["gpu_fused_batches"], 0);
    println!(
        "SOURCE_CONTEXT_HTTP_OUTCOME model={label} context={capacity} mode={mode} offered=2 concurrent_clients=1 completed_readers={} disconnect_requested={disconnects} prompt_tokens={} original_ids=true sdk_replay=true fused_cohorts=false full_float_comparisons=0 admission={admission}",
        responses.len(),
        capacity - 2
    );
    drop(reference);
    h.retire();
    println!("SOURCE_CONTEXT_HTTP_PASS model={label} context={capacity} mode={mode}");
}

#[test]
#[ignore = "approved original native HIP direct paging; private loopback; fresh release process"]
fn public_native_hip_listener_prefix_retirement_and_reload() {
    qualify_listener_prefix_retirement(Default::default());
}

#[test]
#[ignore = "approved original HIP Reference64; private loopback cold producer stop"]
fn public_native_hip_cold_prefix_listener_retirement() {
    qualify_listener_prefix_retirement(zerogravity::models::ProjectionArithmetic::Reference64);
}

fn qualify_listener_prefix_retirement(arithmetic: zerogravity::models::ProjectionArithmetic) {
    use std::{
        io::{BufReader, Read},
        net::SocketAddr,
    };
    use zerogravity::runtime::PrefixSharingScope;
    assert_eq!(std::env::var("ZG_PRIVATE_LOOPBACK").as_deref(), Ok("1"));
    if let Some(worker) = std::env::var_os("ZG_RTC_TEST_WORKER") {
        zerogravity::gpu::register_hiprtc_worker(Path::new(&worker)).unwrap();
    }
    let label = std::env::var("ZG_QWEN_HIP_SDK_MODEL").unwrap();
    let runtime = Runtime::builder()
        .limits(SchedulerLimits {
            max_active: 8,
            max_queued: Some(16),
            ..Default::default()
        })
        .build()
        .unwrap();
    let load = || {
        runtime
            .models()
            .load(ModelLoadRequest::QwenHipNative {
                aliases: vec!["source".into()],
                cache: CacheOptions::new(None, 96 * 1024 * 1024 * 1024),
                snapshot: source_snapshot(&label).into(),
                profile: QwenServingProfile {
                    active: 8,
                    context: 18432,
                    output: 128,
                    max_pending: Some(16),
                    cohort_width: 8,
                    prefix_retention: Default::default(),
                    projection_arithmetic: arithmetic,
                },
                budget: zerogravity::models::HipSourceBudget::new(24 * 1024 * 1024 * 1024).unwrap(),
                prefix_ssd: None,
            })
            .unwrap()
    };
    load();
    let report = || {
        let engine: zerogravity_engine::Runtime = runtime.clone().into();
        engine
            .with_text_router(|router| router.admission())
            .unwrap()["source_models"][0]
            .clone()
    };
    assert_eq!(report()["prefix_cache"]["max_entries"], 8);
    let idle = || {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let snap = runtime.scheduler_snapshot().unwrap().unwrap();
            if snap.counters.active == 0 && snap.queue.pending == 0 && snap.queue.in_progress == 0 {
                break;
            }
            assert!(Instant::now() < deadline, "producer did not retire");
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    let corpus: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("ZG_SMALL_MODEL_PROMPTS").unwrap()).unwrap(),
    )
    .unwrap();
    let prompt = corpus["requests"][0]["prompt"].as_str().unwrap();
    let other = corpus["requests"][1]["prompt"]
        .as_str()
        .unwrap()
        .strip_prefix("<|im_start|>user\n")
        .unwrap()
        .split_once("<|im_end|>\n<|im_start|>assistant\n")
        .unwrap()
        .0;
    let server = || {
        runtime
            .server()
            .bind("127.0.0.1:0".parse().unwrap())
            .api_key(Some("prefix-fixture".into()))
            .enable_per_request_metrics(true)
            .prefix_sharing_scope(Some(PrefixSharingScope::new(7).unwrap()))
            .build()
            .unwrap()
            .start()
            .unwrap()
    };
    let post = |address: SocketAddr, path: &str, body: serde_json::Value| {
        let mut reader = BufReader::new(connect_with_key(
            address,
            path,
            &body,
            "prefix-lifecycle",
            Some("prefix-fixture"),
        ));
        let head = headers(&mut reader);
        let mut raw = Vec::new();
        reader.take(1024 * 1024 + 1).read_to_end(&mut raw).unwrap();
        assert!(raw.len() <= 1024 * 1024);
        assert!(
            head.starts_with("HTTP/1.1 200"),
            "{head}{}",
            String::from_utf8_lossy(&raw)
        );
        serde_json::from_slice::<serde_json::Value>(&raw).unwrap()
    };
    let request = |address| {
        post(
            address,
            "/v1/completions",
            json!({"model":"source","prompt":prompt,"max_tokens":16,"return_token_ids":true,"stream":false}),
        )
    };
    let cached = |doc: &serde_json::Value| {
        doc["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap()
    };
    let exact = |a: &serde_json::Value, b: &serde_json::Value| {
        for key in ["text", "token_ids", "finish_reason"] {
            assert_eq!(a["choices"][0][key], b["choices"][0][key]);
        }
        assert_eq!(
            a["usage"]["completion_tokens"],
            b["usage"]["completion_tokens"]
        );
    };
    let a = server();
    let b = server();
    if arithmetic == zerogravity::models::ProjectionArithmetic::Reference64 {
        let peer = request(b.local_addr());
        idle();
        assert_eq!(cached(&peer), 0);
        let before = runtime.scheduler_snapshot().unwrap().unwrap().counters;
        let body = json!({"model":"source","prompt":prompt,"max_tokens":128,"stream":true});
        let sockets = (0..4)
            .map(|i| {
                connect_with_key(
                    a.local_addr(),
                    "/v1/completions",
                    &body,
                    &format!("cold-stop-{i}"),
                    Some("prefix-fixture"),
                )
            })
            .collect::<Vec<_>>();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let now = runtime.scheduler_snapshot().unwrap().unwrap().counters;
            if now.cold_prefix_waits >= before.cold_prefix_waits + 3 {
                break;
            }
            assert!(Instant::now() < deadline, "listener cold wait not observed");
            std::thread::sleep(Duration::from_millis(2));
        }
        a.shutdown().unwrap();
        drop(sockets);
        idle();
        // Reference64 retains the peer's canonical prefill checkpoint,
        // not a numerically incompatible completed decode root.
        assert_eq!(report()["prefix_cache"]["entries"], 1);
        let peer_warm = request(b.local_addr());
        idle();
        assert_eq!(cached(&peer_warm), 2048);
        exact(&peer, &peer_warm);
        let replacement = server();
        let rotated = request(replacement.local_addr());
        idle();
        assert_eq!(cached(&rotated), 0);
        exact(&peer, &rotated);
        replacement.shutdown().unwrap();
        b.shutdown().unwrap();
        assert_eq!(report()["prefix_cache"]["entries"], 0);
        assert_eq!(report()["paged_pool"]["occupied_pages"], 0);
        runtime.shutdown().unwrap();
        assert!(runtime.status().closed);
        eprintln!(
            "HIP_COLD_PREFIX_LISTENER_STOP_PASS model={label} waits=3 peer_warm=2048 replacement_miss=0 occupied=0"
        );
        return;
    }
    let cold = request(a.local_addr());
    idle();
    assert_eq!(cached(&cold), 0);
    let warm = request(a.local_addr());
    idle();
    assert_eq!(cached(&warm), 2048);
    exact(&cold, &warm);
    let peer = request(b.local_addr());
    idle();
    assert_eq!(cached(&peer), 0);
    exact(&cold, &peer);
    assert_eq!(report()["prefix_cache"]["entries"], 4);
    let before = report()["paged_pool"]["occupied_pages"].as_u64().unwrap();
    // A background response has its own original receipt, not a socket-only
    // lifetime. Stop must cancel/join it and then purge A, keeping B.
    let bg = post(
        a.local_addr(),
        "/v1/responses",
        json!({"model":"source","input":other,"max_output_tokens":128,"background":true,"store":true}),
    );
    assert!(bg["id"].is_string());
    a.shutdown().unwrap();
    let after = report();
    assert_eq!(after["prefix_cache"]["entries"], 2);
    assert!(after["paged_pool"]["occupied_pages"].as_u64().unwrap() < before);
    assert_eq!(
        runtime
            .scheduler_snapshot()
            .unwrap()
            .unwrap()
            .counters
            .active,
        0
    );
    let peer_warm = request(b.local_addr());
    idle();
    assert_eq!(cached(&peer_warm), 2048);
    exact(&cold, &peer_warm);
    let replacement = server();
    let rotated = request(replacement.local_addr());
    idle();
    assert_eq!(cached(&rotated), 0);
    exact(&cold, &rotated);
    replacement.shutdown().unwrap();
    assert_eq!(report()["prefix_cache"]["entries"], 2);
    // Original model unload/reload while the same authenticated listener
    // survives. Its old weak registry must not pin or alias the replacement.
    let model = runtime.models().resolve("source").unwrap();
    runtime.models().unload(&model).unwrap();
    drop(model);
    assert_eq!(runtime.status().loaded_owners, 0);
    load();
    let reloaded = request(b.local_addr());
    idle();
    assert_eq!(cached(&reloaded), 0);
    exact(&cold, &reloaded);
    let reloaded_warm = request(b.local_addr());
    idle();
    assert_eq!(cached(&reloaded_warm), 2048);
    exact(&cold, &reloaded_warm);
    b.shutdown().unwrap();
    let final_report = report();
    assert_eq!(final_report["prefix_cache"]["entries"], 0);
    assert_eq!(final_report["paged_pool"]["occupied_pages"], 0);
    assert_eq!(
        final_report["paged_pool"]["vector_allocated_sets"],
        final_report["paged_pool"]["vector_idle_sets"]
    );
    runtime.shutdown().unwrap();
    assert!(runtime.status().closed);
    eprintln!(
        "HIP_LISTENER_RETIREMENT_PASS model={label} warm=2048 peer_miss=0 peer_warm=2048 background_stop=true generation_miss=0 reload_miss=0 reload_warm=2048 exact=true occupied_before={before} after_peer={} final_occupied=0",
        after["paged_pool"]["occupied_pages"]
    );
}
