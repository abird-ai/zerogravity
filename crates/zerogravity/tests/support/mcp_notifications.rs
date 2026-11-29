//! Current-protocol invalidation streams over original native observations.
use super::*;
use rmcp::{
    model::{ClientRequest, ReadResourceRequestParams, SubscriptionFilter},
    service::{Subscription, SubscriptionEnd},
};
use std::{
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll},
};
use tokio::io::AsyncWrite;
use zerogravity::{
    Client,
    client::{ConfigurationTarget, OBSERVATION_CAPACITY, ObservationKind},
};

const SUBSCRIPTION_ID: &str = "io.modelcontextprotocol/subscriptionId";
const PRIVATE: &str = "PRIVATE_NOTIFICATION_SETTINGS";

#[derive(Default)]
struct Trace {
    partial: Vec<u8>,
    frames: Vec<Value>,
}

#[derive(Default)]
struct Wire {
    trace: Mutex<Trace>,
    blocked: AtomicBool,
    stalled: tokio::sync::Notify,
}
impl Wire {
    fn frames(&self) -> Vec<Value> {
        self.trace.lock().unwrap().frames.clone()
    }
    fn record(&self, bytes: &[u8]) {
        let mut trace = self.trace.lock().unwrap();
        trace.partial.extend_from_slice(bytes);
        while let Some(end) = trace.partial.iter().position(|byte| *byte == b'\n') {
            let line = trace.partial.drain(..=end).collect::<Vec<_>>();
            trace
                .frames
                .push(serde_json::from_slice(&line).expect("actual JSON-RPC frame"));
        }
    }
}

struct RecordedWrite<W> {
    inner: W,
    wire: Arc<Wire>,
}
impl<W: AsyncWrite + Unpin> AsyncWrite for RecordedWrite<W> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bytes: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        if self.wire.blocked.load(Ordering::Acquire) {
            self.wire.stalled.notify_one();
            return Poll::Pending;
        }
        match Pin::new(&mut self.inner).poll_write(cx, bytes) {
            Poll::Ready(Ok(count)) => {
                self.wire.record(&bytes[..count]);
                Poll::Ready(Ok(count))
            }
            other => other,
        }
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}

async fn bounded<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(10), future)
        .await
        .expect("notification protocol/cleanup deadline")
}

async fn recorded(server: Server) -> (Remote, RunningServer, Arc<Wire>) {
    let (wire, transport) = tokio::io::duplex(4096);
    let (read, write) = tokio::io::split(transport);
    let trace = Arc::new(Wire::default());
    let starting = tokio::spawn(server.serve(
        read,
        RecordedWrite {
            inner: write,
            wire: trace.clone(),
        },
    ));
    let remote = bounded(().serve_with_lifecycle(
        wire,
        ClientLifecycleMode::Discover {
            preferred_versions: vec![rmcp::model::ProtocolVersion::V_2026_07_28],
        },
    ))
    .await
    .unwrap();
    bounded(remote.list_tools(None)).await.unwrap();
    let host = bounded(starting).await.unwrap().unwrap();
    (remote, host, trace)
}

fn filter(uri: &str) -> SubscriptionFilter {
    SubscriptionFilter::builder()
        .resource_subscriptions([uri])
        .build()
}

async fn listen(remote: &Remote, uri: &str) -> Subscription {
    let subscription = bounded(remote.listen(filter(uri))).await.unwrap();
    assert_eq!(subscription.acknowledged(), &filter(uri));
    subscription
}

fn assert_hint(note: rmcp::model::ServerNotification, id: &Value, uri: &str) {
    assert_eq!(
        serde_json::to_value(note).unwrap(),
        json!({
            "method": "notifications/resources/updated",
            "params": {"uri":uri, "_meta":{SUBSCRIPTION_ID:id}}
        }),
        "notification carries only its URI and request correlation"
    );
}

async fn hint(subscription: &mut Subscription, uri: &str) {
    let note = bounded(subscription.next())
        .await
        .expect("valid correlated notification")
        .expect("active native observation stream");
    assert_hint(note, &serde_json::to_value(subscription.id()).unwrap(), uri);
}

async fn drained(subscription: &mut Subscription, uri: &str) {
    let id = serde_json::to_value(subscription.id()).unwrap();
    bounded(async {
        while let Some(note) = subscription.next().await.expect("closed stream") {
            assert_hint(note, &id, uri);
        }
    })
    .await;
}

async fn joined_after_peer_close(host: RunningServer) {
    // A fully closed peer cannot receive the SDK's final listen response.
    let result = bounded(host.waiting()).await;
    assert!(
        result.is_ok()
            || matches!(
                &result,
                Err(zerogravity::mcp::Error::Io {
                    kind: std::io::ErrorKind::BrokenPipe,
                    ..
                })
            ),
        "{result:?}"
    );
}

async fn observation_start(remote: &Remote, uri: &str) -> Value {
    let result = bounded(remote.read_resource(ReadResourceRequestParams::new(uri)))
        .await
        .unwrap();
    let result = serde_json::to_value(result).unwrap();
    assert_eq!(result["ttlMs"], 0);
    assert_eq!(result["cacheScope"], "private");
    assert_eq!(result["contents"].as_array().unwrap().len(), 1);
    assert_eq!(result["contents"][0]["uri"], uri);
    assert_eq!(result["contents"][0]["mimeType"], "application/json");
    serde_json::from_str(result["contents"][0]["text"].as_str().unwrap()).unwrap()
}

struct Configuration {
    root: std::path::PathBuf,
    target: ConfigurationTarget,
}
impl Configuration {
    fn new(service_id: u64) -> Self {
        let root = std::env::temp_dir().join(format!(
            "zg-mcp-notifications-{}-{service_id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("config.yaml");
        std::fs::write(
            &path,
            format!("{}\n# {PRIVATE}\n", zerogravity::configuration::INITIAL),
        )
        .unwrap();
        Self {
            root,
            target: ConfigurationTarget::new(path, false).unwrap(),
        }
    }
    async fn read(&self, client: &Client) -> zerogravity::service::OperationId {
        let operation = client.settings(self.target.clone()).read();
        let id = operation.id().expect("accepted native settings operation");
        assert!(bounded(operation).await.is_ok());
        id
    }
}
impl Drop for Configuration {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn service_id(client: &Client) -> u64 {
    client.observations().start().unwrap().service_id
}

fn assert_ack_before_hint(trace: &Wire, subscription: &Subscription, uri: &str) {
    let id = serde_json::to_value(subscription.id()).unwrap();
    let frames = trace.frames();
    let correlated = frames
        .iter()
        .filter(|frame| frame["params"]["_meta"][SUBSCRIPTION_ID] == id)
        .collect::<Vec<_>>();
    assert_eq!(
        correlated[0]["method"],
        "notifications/subscriptions/acknowledged"
    );
    assert_eq!(
        correlated[0]["params"]["notifications"],
        json!({"resourceSubscriptions":[uri]})
    );
    assert_eq!(correlated[1]["method"], "notifications/resources/updated");
    assert!(correlated.iter().all(|frame| frame.get("id").is_none()));
}

#[tokio::test]
async fn sdk_mcp_notifications_original_cursor_wire_hints_cancel_and_reconnect() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let id = service_id(&client);
    let configuration = Configuration::new(id);
    let uri = format!("zg://{id}/control-observations");
    let adapter = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });
    let (remote, host, trace) = recorded(Server::from_adapter(adapter.clone())).await;
    let start = client.observations().start().unwrap();
    let original = query(&remote, Query::ObservationStart).await;
    assert_eq!(original["kind"], "observation_start");
    assert_eq!(
        original["value"],
        wire(serde_json::to_value(start).unwrap())
    );
    assert_eq!(observation_start(&remote, &uri).await, original);
    assert_eq!(observation_start(&remote, &uri).await, original);

    let mut first = listen(&remote, &uri).await;
    hint(&mut first, &uri).await;
    assert_ack_before_hint(&trace, &first, &uri);
    let mut second = listen(&remote, &uri).await;
    assert_ne!(first.id(), second.id());
    hint(&mut second, &uri).await;
    assert_ack_before_hint(&trace, &second, &uri);
    assert!(
        client
            .observations()
            .page(start, 64)
            .unwrap()
            .events
            .is_empty()
    );

    let operation = configuration.read(&client).await;
    hint(&mut first, &uri).await;
    hint(&mut second, &uri).await;
    let page = client.observations().page(start, 64).unwrap();
    assert_eq!(page.missed, 0);
    assert!(page.events.iter().any(|event| matches!(
        event.kind,
        ObservationKind::OperationFinished { id, success: true, .. } if id == operation
    )));
    assert_eq!(
        client.observations().page(start, 64).unwrap(),
        page,
        "subscription consumption does not advance another native cursor"
    );
    assert_eq!(
        success(
            &remote,
            "query",
            json!({
                "kind":"observations",
                "cursor":wire(serde_json::to_value(start).unwrap()),
                "limit":64
            })
        )
        .await,
        json!({"kind":"observations", "value":wire(serde_json::to_value(&page).unwrap())})
    );
    assert!(!serde_json::to_string(&page).unwrap().contains(PRIVATE));

    let cancelled_id = serde_json::to_value(first.id()).unwrap();
    bounded(first.cancel()).await.unwrap();
    assert_eq!(first.end(), Some(&SubscriptionEnd::Cancelled));
    bounded(remote.list_tools(None)).await.unwrap();
    let boundary = trace.frames().len();
    configuration.read(&client).await;
    hint(&mut second, &uri).await;
    assert!(trace.frames()[boundary..].iter().all(|frame| {
        frame["method"] != "notifications/resources/updated"
            || frame["params"]["_meta"][SUBSCRIPTION_ID] != cancelled_id
    }));

    // Native retention loss is visible to an independent cursor; hints carry no events.
    for _ in 0..OBSERVATION_CAPACITY + 1 {
        configuration.read(&client).await;
    }
    hint(&mut second, &uri).await;
    let lagged = client.observations().page(start, 5).unwrap();
    assert!(lagged.missed > 0);
    assert_eq!(lagged.events.len(), 5);
    assert!(lagged.more);
    assert_eq!(
        success(
            &remote,
            "query",
            json!({
                "kind":"observations",
                "cursor":wire(serde_json::to_value(start).unwrap()),
                "limit":5
            })
        )
        .await,
        json!({"kind":"observations", "value":wire(serde_json::to_value(&lagged).unwrap())})
    );
    bounded(remote.cancel()).await.unwrap();
    joined_after_peer_close(host).await;
    drained(&mut second, &uri).await;
    assert!(matches!(second.end(), Some(SubscriptionEnd::Abrupt)));
    assert!(!client.inspect().unwrap().runtime.status.closed);

    let (remote, host, trace) = recorded(Server::from_adapter(adapter)).await;
    configuration.read(&client).await;
    // A completed ordinary request fences the captured connection traffic.
    query(&remote, Query::ObservationStart).await;
    assert!(trace.frames().iter().all(|frame| {
        frame["method"] != "notifications/resources/updated"
            && frame["method"] != "notifications/subscriptions/acknowledged"
    }));
    let mut reconnected = listen(&remote, &uri).await;
    hint(&mut reconnected, &uri).await;
    assert_ack_before_hint(&trace, &reconnected, &uri);
    configuration.read(&client).await;
    hint(&mut reconnected, &uri).await;
    bounded(host.shutdown()).await.unwrap();
    bounded(remote.waiting()).await.unwrap();
    service.shutdown().await.unwrap();
}

#[tokio::test]
async fn sdk_mcp_notifications_grants_raw_filters_and_current_protocol_only() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let id = service_id(&client);
    let uri = format!("zg://{id}/control-observations");
    assert_eq!(zerogravity::mcp::MAX_SUBSCRIPTION_RESOURCES, 1);
    let (remote, host, trace) = recorded(Server::new(client.clone())).await;
    let capabilities = serde_json::to_value(remote.peer_info().unwrap()).unwrap();
    assert_eq!(
        capabilities["capabilities"]["resources"],
        json!({"subscribe":true})
    );
    let mixed: SubscriptionFilter = serde_json::from_value(json!({
        "toolsListChanged":true,
        "promptsListChanged":true,
        "resourcesListChanged":true,
        "resourceSubscriptions":[uri]
    }))
    .unwrap();
    let mut accepted = bounded(remote.listen(mixed)).await.unwrap();
    assert_eq!(accepted.acknowledged(), &filter(&uri));
    hint(&mut accepted, &uri).await;
    bounded(accepted.cancel()).await.unwrap();

    for requested in [
        json!({}),
        json!({"toolsListChanged":true,"promptsListChanged":true,"resourcesListChanged":true}),
        json!({"resourceSubscriptions":["zg://0/control-observations"]}),
        json!({"resourceSubscriptions":[format!("zg://{id}/tasks")]}),
        json!({"resourceSubscriptions":[format!("zg://0{id}/control-observations")]}),
        json!({"resourceSubscriptions":[format!("{uri}?private=true")]}),
        json!({"resourceSubscriptions":["x".repeat(zerogravity::mcp::MAX_RESOURCE_URI_BYTES + 1)]}),
        json!({"resourceSubscriptions":[uri,uri]}),
        json!({"resourceSubscriptions":[uri,format!("zg://{id}/tasks")]}),
    ] {
        let requested: SubscriptionFilter = serde_json::from_value(requested).unwrap();
        let mut excluded = bounded(remote.listen(requested.clone())).await.unwrap();
        assert_eq!(
            excluded.acknowledged(),
            &SubscriptionFilter::default(),
            "{requested:?}"
        );
        assert!(bounded(excluded.next()).await.unwrap().is_none());
        assert!(matches!(excluded.end(), Some(SubscriptionEnd::Graceful(_))));
        let excluded_id = serde_json::to_value(excluded.id()).unwrap();
        assert!(trace.frames().iter().all(|frame| {
            frame["method"] != "notifications/resources/updated"
                || frame["params"]["_meta"][SUBSCRIPTION_ID] != excluded_id
        }));
    }
    for method in ["resources/subscribe", "resources/unsubscribe"] {
        let request: ClientRequest = serde_json::from_value(json!({
            "method":method, "params":{"uri":uri}
        }))
        .unwrap();
        assert_eq!(
            protocol_code(bounded(remote.send_request(request)).await.unwrap_err()),
            -32601
        );
    }
    bounded(remote.cancel()).await.unwrap();
    bounded(host.waiting()).await.unwrap();

    let denied = client.restricted(Grants::default());
    let (remote, host, trace) = recorded(Server::from_adapter(denied.clone())).await;
    let capabilities = serde_json::to_value(remote.peer_info().unwrap()).unwrap();
    assert_eq!(capabilities["capabilities"]["resources"], json!({}));
    assert!(
        remote
            .list_resources(None)
            .await
            .unwrap()
            .resources
            .iter()
            .all(|resource| resource.uri != uri)
    );
    let mut excluded = bounded(remote.listen(filter(&uri))).await.unwrap();
    assert_eq!(excluded.acknowledged(), &SubscriptionFilter::default());
    assert!(bounded(excluded.next()).await.unwrap().is_none());
    let error = bounded(remote.read_resource(ReadResourceRequestParams::new(&uri)))
        .await
        .unwrap_err();
    let rmcp::ServiceError::McpError(error) = error else {
        panic!("native observe permission error");
    };
    assert_eq!(error.data.unwrap()["error"]["code"], "permission_denied");
    assert_eq!(
        denied
            .query(Query::ObservationStart)
            .unwrap_err()
            .code
            .as_ref(),
        "permission_denied"
    );
    assert!(
        trace
            .frames()
            .iter()
            .all(|frame| frame["method"] != "notifications/resources/updated")
    );
    bounded(remote.cancel()).await.unwrap();
    bounded(host.waiting()).await.unwrap();
    service.shutdown().await.unwrap();
}

#[tokio::test]
async fn sdk_mcp_notifications_service_and_connection_lifetimes_are_joined() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let id = service_id(&client);
    let configuration = Configuration::new(id);
    let uri = format!("zg://{id}/control-observations");
    let adapter = client.restricted(Grants {
        observe: true,
        ..Default::default()
    });

    // EOF, explicit host closure and handle Drop close active streams, not the Service.
    for mode in 0..3 {
        let (remote, host, _) = recorded(Server::from_adapter(adapter.clone())).await;
        let mut subscription = listen(&remote, &uri).await;
        hint(&mut subscription, &uri).await;
        match mode {
            0 => {
                bounded(remote.cancel()).await.unwrap();
                joined_after_peer_close(host).await;
            }
            1 => {
                bounded(host.shutdown()).await.unwrap();
                bounded(remote.waiting()).await.unwrap();
            }
            _ => {
                drop(host);
                bounded(remote.waiting()).await.unwrap();
            }
        }
        drained(&mut subscription, &uri).await;
        assert!(matches!(
            subscription.end(),
            Some(SubscriptionEnd::Abrupt | SubscriptionEnd::Graceful(_))
        ));
        assert!(!client.inspect().unwrap().runtime.status.closed);
        configuration.read(&client).await;
    }

    let (remote, host, _) = recorded(Server::from_adapter(adapter.clone())).await;
    let mut subscription = listen(&remote, &uri).await;
    hint(&mut subscription, &uri).await;
    let completed = configuration.read(&client).await;
    hint(&mut subscription, &uri).await;
    bounded(service.shutdown()).await.unwrap();
    let native_error = adapter.query(Query::ObservationStart).unwrap_err();
    let subscription_id = serde_json::to_value(subscription.id()).unwrap();
    let error = bounded(async {
        loop {
            match subscription.next().await {
                Ok(Some(note)) => assert_hint(note, &subscription_id, &uri),
                Ok(None) => panic!("native closure must retain its error"),
                Err(error) => break error,
            }
        }
    })
    .await;
    let rmcp::ServiceError::McpError(error) = error else {
        panic!("native service closure remains a bounded protocol error");
    };
    assert_eq!(
        error.data.unwrap(),
        json!({"error":serde_json::to_value(native_error).unwrap()})
    );
    assert!(matches!(subscription.end(), Some(SubscriptionEnd::Abrupt)));
    assert!(matches!(
        client.operations().get(completed).unwrap().state,
        zerogravity::service::OperationState::Completed(_)
    ));
    bounded(remote.cancel()).await.unwrap();
    bounded(host.waiting()).await.unwrap();
}

#[tokio::test]
async fn sdk_mcp_notifications_pending_bound_and_stalled_hint_cleanup() {
    let service = Service::embedded().await.unwrap();
    let client = service.client();
    let id = service_id(&client);
    let uri = format!("zg://{id}/control-observations");
    let configuration = Configuration::new(id);
    let (remote, host, _) = recorded(Server::new(client.clone())).await;
    let mut subscriptions = Vec::new();
    for _ in 0..zerogravity::mcp::MAX_IN_FLIGHT_REQUESTS {
        let mut subscription = listen(&remote, &uri).await;
        hint(&mut subscription, &uri).await;
        subscriptions.push(subscription);
    }
    assert!(bounded(remote.listen(filter(&uri))).await.is_err());
    let result = bounded(host.waiting()).await;
    assert!(
        matches!(
            result,
            Err(zerogravity::mcp::Error::Protocol(
                "too_many_in_flight_requests"
            ))
        ),
        "{result:?}"
    );
    for mut subscription in subscriptions {
        drained(&mut subscription, &uri).await;
    }
    bounded(remote.cancel()).await.unwrap();
    assert!(!client.inspect().unwrap().runtime.status.closed);

    let (remote, host, trace) = recorded(Server::new(client.clone())).await;
    let mut subscription = listen(&remote, &uri).await;
    hint(&mut subscription, &uri).await;
    trace.blocked.store(true, Ordering::Release);
    configuration.read(&client).await;
    bounded(trace.stalled.notified()).await;
    let result = bounded(host.shutdown()).await;
    assert!(
        result.is_ok()
            || matches!(
                result,
                Err(zerogravity::mcp::Error::Io {
                    kind: std::io::ErrorKind::TimedOut,
                    ..
                })
            ),
        "{result:?}"
    );
    bounded(remote.cancel()).await.unwrap();
    drained(&mut subscription, &uri).await;
    assert!(!client.inspect().unwrap().runtime.status.closed);
    service.shutdown().await.unwrap();
}
