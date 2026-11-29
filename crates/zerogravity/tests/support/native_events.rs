//! Bounded SSE inspection over actual Unix HTTP; the test owns its HTTP driver.
use super::support::{bounded, decode};
use bytes::Bytes;
use http_body_util::{BodyExt, Empty};
use hyper::{body::Incoming, client::conn::http1};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use tokio::{net::UnixStream, task::JoinHandle};
use zerogravity::{
    client::{
        ObservationCursor,
        adapter::{Query, QueryResult},
    },
    native::{Connection, Endpoint, Error},
};

pub fn token(cursor: ObservationCursor) -> String {
    format!("{}.{}", cursor.service_id, cursor.next_sequence)
}

pub struct Event {
    pub name: String,
    pub id: Option<String>,
    pub data: Value,
    pub encoded: String,
}

pub struct WireStream {
    body: Incoming,
    _sender: http1::SendRequest<Empty<Bytes>>,
    driver: JoinHandle<Result<(), hyper::Error>>,
    buffered: Vec<u8>,
}
impl WireStream {
    pub async fn open(endpoint: &Endpoint, cursor: ObservationCursor) -> Self {
        let socket = bounded(UnixStream::connect(endpoint.path())).await.unwrap();
        let (mut sender, connection) =
            bounded(http1::Builder::new().handshake(TokioIo::new(socket)))
                .await
                .unwrap();
        let driver = tokio::spawn(connection);
        let request = http::Request::builder()
            .method("GET")
            .uri(format!("/zg/v1/events?after={}", token(cursor)))
            .header("Host", "zerogravity.local")
            .header("Accept", "text/event-stream")
            .header("Connection", "close")
            .body(Empty::<Bytes>::new())
            .unwrap();
        let response = bounded(sender.send_request(request)).await.unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        assert_eq!(response.headers()["cache-control"], "no-store");
        assert!(
            !response
                .headers()
                .contains_key("access-control-allow-origin")
        );
        Self {
            body: response.into_body(),
            _sender: sender,
            driver,
            buffered: Vec::new(),
        }
    }

    pub async fn next(&mut self) -> Option<Event> {
        bounded(async {
            loop {
                let boundary = self
                    .buffered
                    .windows(2)
                    .position(|bytes| bytes == b"\n\n")
                    .map(|index| (index, 2))
                    .or_else(|| {
                        self.buffered
                            .windows(4)
                            .position(|bytes| bytes == b"\r\n\r\n")
                            .map(|index| (index, 4))
                    });
                if let Some((end, delimiter)) = boundary {
                    assert!(end + delimiter <= 64 * 1024, "bounded encoded SSE frame");
                    let encoded =
                        String::from_utf8(self.buffered.drain(..end + delimiter).collect())
                            .unwrap();
                    let mut name = None;
                    let mut id = None;
                    let mut data = Vec::new();
                    for line in encoded.lines().filter(|line| !line.is_empty()) {
                        let (field, value) = line.split_once(':').unwrap();
                        let value = value.strip_prefix(' ').unwrap_or(value);
                        match field {
                            "event" => assert!(name.replace(value.to_owned()).is_none()),
                            "id" => assert!(id.replace(value.to_owned()).is_none()),
                            "data" => data.push(value),
                            "" => {}
                            other => panic!("unexpected SSE field: {other}"),
                        }
                    }
                    return Some(Event {
                        name: name.expect("typed native SSE event"),
                        id,
                        data: serde_json::from_str(&data.join("\n")).unwrap(),
                        encoded,
                    });
                }
                assert!(
                    self.buffered.len() <= 64 * 1024,
                    "bounded unfinished SSE frame"
                );
                let Some(frame) = self.body.frame().await else {
                    assert!(self.buffered.is_empty(), "complete SSE frame before EOF");
                    return None;
                };
                let frame = frame.expect("native HTTP stream");
                if let Ok(bytes) = frame.into_data() {
                    self.buffered.extend_from_slice(&bytes);
                }
            }
        })
        .await
    }
}
impl Drop for WireStream {
    fn drop(&mut self) {
        self.driver.abort();
    }
}

pub async fn tasks_after_release(connection: &Connection) {
    bounded(async {
        loop {
            match connection.query(Query::Tasks).await {
                Ok(value) => {
                    assert!(matches!(decode(value), QueryResult::Tasks(_)));
                    break;
                }
                Err(Error::Remote(error))
                    if error.status == 429 && error.code.as_ref() == "request_capacity" => {}
                other => panic!("request after lease release: {other:?}"),
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await;
}
