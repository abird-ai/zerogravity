//! Explicit existing-source embedded acceptance; never acquires weights.
use std::{
    future::Future,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Wake, Waker},
};

struct ThreadWake(std::thread::Thread);
impl Wake for ThreadWake {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}
fn block_on<T>(future: impl Future<Output = T>) -> T {
    let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
    let mut context = Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        if let Poll::Ready(result) = Pin::as_mut(&mut future).poll(&mut context) {
            return result;
        }
        std::thread::park_timeout(std::time::Duration::from_secs(30));
    }
}
#[test]
fn ordinary_load_rejects_multiple_aliases_before_source_io() {
    block_on(async {
        let service = zerogravity::Service::embedded().await.unwrap();
        let error = service
            .client()
            .load(zerogravity::models::ModelLoadRequest::CpuText {
                declared: vec![
                    ("first".into(), "/source-not-opened".into()),
                    ("second".into(), "/source-not-opened".into()),
                ],
                config: Default::default(),
            })
            .await
            .err()
            .expect("explicit route-set API required");
        assert!(
            matches!(error, zerogravity::control::ControlError::Service(error) if error.code == "route_set_required")
        );
        assert_eq!(service.runtime().status().loaded_models, 0);
        service.shutdown().await.unwrap();
    });
}
#[cfg(all(
    feature = "cpu",
    feature = "text",
    feature = "cache",
    feature = "serve"
))]
#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; no download"]
fn embedded_load_run_stream_exact_http_and_joined_shutdown() {
    use std::{
        io::{Read, Write},
        net::TcpStream,
        time::Duration,
    };
    use zerogravity::{Service, models::ModelLoadRequest, runtime::TextConfig};
    fn http(
        address: std::net::SocketAddr,
        path: &str,
        body: Option<&str>,
    ) -> (u16, serde_json::Value) {
        let mut connection = TcpStream::connect(address).unwrap();
        connection
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        let body = body.unwrap_or("");
        let request = format!(
            "{} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            if body.is_empty() { "GET" } else { "POST" },
            body.len()
        );
        connection.write_all(request.as_bytes()).unwrap();
        let mut response = String::new();
        connection.read_to_string(&mut response).unwrap();
        let (head, body) = response.split_once("\r\n\r\n").expect("HTTP response");
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, serde_json::from_str(body).unwrap())
    }
    block_on(async {
        let source = std::path::PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/models/qwen35-0.8b/model.gguf"
        ));
        let service = Service::embedded().await.unwrap();
        let client = service.client();
        let loading = client.load_routes(ModelLoadRequest::CpuText {
            declared: vec![("sdk".into(), source.clone()), ("private".into(), source)],
            config: TextConfig {
                max_context: 64,
                max_output: 3,
                host_mib: 8192,
                ..Default::default()
            },
        });
        let load_id = loading.id().expect("accepted load identity");
        let mut models = loading.await.unwrap();
        let record = client.operations().get(load_id).unwrap();
        let zerogravity::service::OperationState::Completed(result) = record.state else {
            panic!("load outcome was not retained");
        };
        let zerogravity::service::RetainedValue::Models(references) =
            result.as_ref().as_ref().unwrap()
        else {
            panic!("load outcome must contain exact model references");
        };
        assert_eq!(references.len(), 2);
        let model = models.swap_remove(
            models
                .iter()
                .position(|model| model.reference().alias == "sdk")
                .unwrap(),
        );
        let input = "Continue: 1, 2, 3,";
        let answer = model.run(input).chat(false).max_tokens(2).await.unwrap();
        assert!(answer.usage().prompt_tokens > 0);
        assert!(answer.usage().completion_tokens <= 2);
        assert_eq!(
            answer.model.registration_id,
            model.inspect().unwrap().registration_id
        );
        assert!(answer.request_id.is_some());
        let mut stream = model
            .run(input)
            .chat(false)
            .max_tokens(2)
            .stream()
            .await
            .unwrap();
        let mut delivered = String::new();
        while let Some(event) = stream.try_next().await.unwrap() {
            if let Some(delta) = event.text_delta() {
                delivered.push_str(delta);
            }
        }
        let streamed = stream.result().await.unwrap();
        assert_eq!(streamed.text(), answer.text());
        assert_eq!(streamed.usage(), answer.usage());
        assert_eq!(streamed.finish_reason, answer.finish_reason);
        assert_eq!(delivered, answer.text());
        // No result future is polled while the collector drives this request.
        let mut started = model
            .run(input)
            .chat(false)
            .max_tokens(2)
            .observe_tokens(true)
            .start()
            .await
            .unwrap();
        let listener = client.serve(&model).await.unwrap();
        let address = listener.local_addr();
        assert!(
            matches!(client.inspect().unwrap().serving, zerogravity::control::ServeSummary::Listening { binding, .. } if binding == listener.binding)
        );
        drop(listener);
        let (status, models) = http(address, "/v1/models", None);
        assert_eq!(status, 200);
        let ids: Vec<_> = models["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["sdk"]);
        let (status, health) = http(address, "/health", None);
        assert_eq!(status, 200);
        let catalog = health["admission"]["catalog"].as_array().unwrap();
        assert_eq!(catalog.len(), 1);
        assert_eq!(
            catalog[0]["registration_id"],
            model.reference().registration_id
        );
        assert_eq!(catalog[0]["aliases"], serde_json::json!(["sdk"]));
        assert!(health["admission"].get("scheduler").is_none());
        assert!(!health.to_string().contains("private"));
        let body = serde_json::json!({ "model": "sdk", "prompt": input, "max_tokens": 2, "stream": false }).to_string();
        let (status, response) = http(address, "/v1/completions", Some(&body));
        assert_eq!(status, 200, "{response}");
        assert_eq!(response["choices"][0]["text"], answer.text());
        assert_eq!(
            response["choices"][0]["finish_reason"],
            answer.finish_reason
        );
        assert_eq!(
            response["usage"]["prompt_tokens"],
            answer.usage().prompt_tokens
        );
        assert_eq!(
            response["usage"]["completion_tokens"],
            answer.usage().completion_tokens
        );
        let collected = started.result().await.unwrap();
        assert_eq!(collected.text(), answer.text());
        assert_eq!(collected.usage(), answer.usage());
        assert_eq!(collected.finish_reason, answer.finish_reason);
        drop(started);
        let refused =
            serde_json::json!({ "model": "private", "prompt": input, "max_tokens": 2 }).to_string();
        assert_eq!(http(address, "/v1/completions", Some(&refused)).0, 404);
        let peer = Service::embedded().await.unwrap();
        let error = peer.client().unload(model.reference()).await.unwrap_err();
        assert!(
            matches!(error, zerogravity::control::ControlError::Service(error) if error.code == "wrong_service")
        );
        peer.shutdown().await.unwrap();
        service.shutdown().await.unwrap();
        assert!(client.inspect().unwrap().runtime.status.closed);
        assert!(TcpStream::connect(address).is_err());
    });
}

#[cfg(all(feature = "cpu", feature = "text", feature = "cache"))]
#[test]
#[ignore = "existing authorized local Qwen 0.8B GGUF; no download"]
fn embedded_local_path_load_run_and_joined_shutdown() {
    block_on(async {
        let source = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/models/qwen35-0.8b/model.gguf"
        ));
        let service = zerogravity::Service::embedded().await.unwrap();
        let client = service.client();
        let result: zerogravity::service::Result<_> = async {
            let model = client.load(source).await?;
            let observed = model.inspect()?;
            let answer = model
                .run("Continue: 1, 2, 3,")
                .chat(false)
                .max_tokens(2)
                .await?;
            Ok((observed, answer))
        }
        .await;
        // Always join the original owners before reporting a load/run refusal.
        let cleanup = service.shutdown().await;
        let (observed, answer) = result.unwrap();
        cleanup.unwrap();
        assert_eq!(answer.model.registration_id, observed.registration_id);
        assert!(answer.request_id.is_some());
        assert!(answer.usage().prompt_tokens > 0);
        assert!(answer.usage().completion_tokens <= 2);
        assert!(client.inspect().unwrap().runtime.status.closed);
    });
}
