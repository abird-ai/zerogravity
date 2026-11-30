//! Shared 1 KiB non-weight transfer. Every URL is answered in process; no network.
use serde_json::json;
use std::{
    collections::BTreeMap,
    io::{Cursor, Read},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use zerogravity::{
    artifacts::acquisition::http::{HttpRequest, HttpResponse, HttpTransport},
    client::adapter::{AdapterClient, DownloadView, Query, QueryResult},
};

pub const PIN: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub const SIZE: usize = 1024;
pub const VALIDATOR: &str = "\"PRIVATE_TRANSFER_VALIDATOR\"";
const LIMIT: Duration = Duration::from_secs(10);

pub struct Gate {
    pub allowed: AtomicUsize,
    pub blocked: AtomicUsize,
    pub stopped: AtomicBool,
    pub active: AtomicUsize,
    pub ranges: Mutex<Vec<u64>>,
    pub requests: Mutex<Vec<String>>,
}
impl Default for Gate {
    fn default() -> Self {
        Self {
            allowed: AtomicUsize::new(128),
            blocked: AtomicUsize::new(0),
            stopped: AtomicBool::new(false),
            active: AtomicUsize::new(0),
            ranges: Mutex::new(Vec::new()),
            requests: Mutex::new(Vec::new()),
        }
    }
}
struct Body {
    gate: Arc<Gate>,
    position: usize,
}
impl Drop for Body {
    fn drop(&mut self) {
        self.gate.active.fetch_sub(1, Ordering::Release);
    }
}
impl Read for Body {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let deadline = Instant::now() + Duration::from_secs(45);
        while self.position < SIZE {
            if self.gate.stopped.load(Ordering::Acquire) {
                return Err(std::io::Error::other("controlled transfer stopped"));
            }
            let available = self
                .gate
                .allowed
                .load(Ordering::Acquire)
                .saturating_sub(self.position);
            if available != 0 {
                self.gate.blocked.store(0, Ordering::Release);
                let count = bytes
                    .len()
                    .min(128)
                    .min(available)
                    .min(SIZE - self.position);
                bytes[..count].fill(b'x');
                self.position += count;
                return Ok(count);
            }
            self.gate
                .blocked
                .store(self.position + 1, Ordering::Release);
            if Instant::now() >= deadline {
                return Err(std::io::Error::other("controlled transfer read deadline"));
            }
            thread::sleep(Duration::from_millis(2));
        }
        Ok(0)
    }
}
pub struct Transport(pub Arc<Gate>);
impl HttpTransport for Transport {
    fn get(&self, request: &HttpRequest, _: &AtomicBool) -> zerogravity::Result<HttpResponse> {
        self.0.requests.lock().unwrap().push(request.url.clone());
        if request
            .url
            .starts_with("https://huggingface.co/api/models/fixture/")
        {
            let value = if request.url.contains("/revision/") {
                json!({"sha":PIN})
            } else {
                assert!(request.url.ends_with(&format!(
                    "/tree/{PIN}?recursive=true&expand=false&limit=1000"
                )));
                json!([{"type":"file","path":"LICENSE","size":SIZE}])
            };
            return Ok(HttpResponse {
                status: 200,
                headers: BTreeMap::new(),
                body: Box::new(Cursor::new(serde_json::to_vec(&value).unwrap())),
            });
        }
        assert!(request.url.starts_with("https://huggingface.co/fixture/"));
        assert!(request.url.ends_with(&format!("/resolve/{PIN}/LICENSE")));
        let start = request.range.as_ref().map_or(0, |range| {
            assert_eq!(range.validator, VALIDATOR);
            assert_eq!(range.total, SIZE as u64);
            assert_eq!(request.max_body_bytes, SIZE as u64 - range.start);
            range.start
        });
        self.0.ranges.lock().unwrap().push(start);
        let mut headers = BTreeMap::from([
            ("etag".into(), VALIDATOR.into()),
            ("content-length".into(), (SIZE as u64 - start).to_string()),
        ]);
        if start != 0 {
            headers.insert(
                "content-range".into(),
                format!("bytes {start}-{}/{SIZE}", SIZE - 1),
            );
        }
        self.0.active.fetch_add(1, Ordering::Release);
        Ok(HttpResponse {
            status: if start == 0 { 200 } else { 206 },
            headers,
            body: Box::new(Body {
                gate: self.0.clone(),
                position: start as usize,
            }),
        })
    }
}
pub struct Stop(pub Arc<Gate>);
impl Drop for Stop {
    fn drop(&mut self) {
        self.0.stopped.store(true, Ordering::Release);
    }
}
pub fn observed(adapter: &AdapterClient) -> Option<DownloadView> {
    let QueryResult::Download(row) = adapter.query(Query::Download {}).unwrap() else {
        panic!("original download query")
    };
    row
}
pub fn wait_view(
    adapter: &AdapterClient,
    condition: impl Fn(&DownloadView) -> bool,
) -> DownloadView {
    let deadline = Instant::now() + LIMIT;
    loop {
        if let Some(row) = observed(adapter)
            && condition(&row)
        {
            return row;
        }
        assert!(
            Instant::now() < deadline,
            "original transfer did not reach expected state"
        );
        thread::sleep(Duration::from_millis(2));
    }
}
/// The reader is parked after accepting exactly `bytes`; not a timing guess.
pub fn wait_blocked(gate: &Gate, bytes: usize) {
    let deadline = Instant::now() + LIMIT;
    while gate.blocked.load(Ordering::Acquire) != bytes + 1 {
        assert!(
            Instant::now() < deadline,
            "body did not enter controlled read at {bytes}"
        );
        thread::sleep(Duration::from_millis(2));
    }
}
