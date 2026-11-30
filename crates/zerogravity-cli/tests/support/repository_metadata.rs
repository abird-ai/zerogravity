//! Shared metadata-only transport for attached Web and PTY journeys.
use super::LIMIT;
use serde_json::json;
use std::{
    collections::BTreeMap,
    io::Cursor,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
use zerogravity::artifacts::acquisition::http::{HttpRequest, HttpResponse, HttpTransport};

pub(super) const PIN: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
pub(super) const TREE: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
pub(super) const FAILURE: &str = "PRIVATE_REPOSITORY_FAILURE_WITH_HOST_PATH";

#[derive(Default)]
pub(super) struct Metadata {
    calls: Mutex<Vec<String>>,
    pub unexpected: AtomicUsize,
    entered: AtomicUsize,
    pub cancelled: AtomicUsize,
    pub released: AtomicBool,
}
impl Metadata {
    pub fn count(&self) -> usize {
        self.calls.lock().unwrap().len()
    }
    pub fn wait_entered(&self, count: usize) {
        let deadline = Instant::now() + LIMIT;
        while self.entered.load(Ordering::Acquire) < count {
            assert!(
                Instant::now() < deadline,
                "repository metadata gate not reached"
            );
            thread::sleep(Duration::from_millis(2));
        }
    }
    fn hold(&self, cancel: &AtomicBool) -> zerogravity::Result<()> {
        self.entered.fetch_add(1, Ordering::Release);
        let deadline = Instant::now() + LIMIT;
        while !self.released.load(Ordering::Acquire) {
            if cancel.load(Ordering::Acquire) {
                self.cancelled.fetch_add(1, Ordering::Release);
                return Err(zerogravity::Error::State("repository cancelled".into()));
            }
            if Instant::now() >= deadline {
                return Err(zerogravity::Error::State(
                    "fixture metadata gate deadline".into(),
                ));
            }
            thread::sleep(Duration::from_millis(2));
        }
        Ok(())
    }
}
impl HttpTransport for Metadata {
    fn get(&self, request: &HttpRequest, cancel: &AtomicBool) -> zerogravity::Result<HttpResponse> {
        self.calls.lock().unwrap().push(request.url.clone());
        let value = if let Some(rest) = request
            .url
            .strip_prefix("https://huggingface.co/api/models/")
        {
            if let Some((repository, _revision)) = rest.split_once("/revision/") {
                if repository == "fixture/private-error" {
                    return Err(zerogravity::Error::State(format!(
                        "{FAILURE}/private/host/token"
                    )));
                }
                if repository == "fixture/blocked" {
                    self.hold(cancel)?;
                }
                json!({"sha":PIN})
            } else if let Some((repository, tree)) = rest.split_once("/tree/") {
                assert_eq!(
                    tree,
                    format!("{PIN}?recursive=true&expand=false&limit=1000")
                );
                match repository {
                    "fixture/many" => json!(
                        (0..70)
                            .map(|i| json!({
                                "type":"file","path":format!("metadata-{i:03}.txt"),"size":0
                            }))
                            .collect::<Vec<_>>()
                    ),
                    "fixture/oversize" => json!((0..1500).map(|i| json!({
                        "type":"file","path":format!("{}-{i:04}.txt","x".repeat(200)),"size":0
                    })).collect::<Vec<_>>()),
                    "fixture/unsafe" => {
                        json!([{"type":"file","path":"../PRIVATE_HOST_FILE","size":1}])
                    }
                    _ => json!([
                        {"type":"file","path":"config.json","size":2},
                        {"type":"file","path":"model.safetensors","size":9007199254741001_u64},
                        {"type":"file","path":"tokenizer.json"},
                        {"type":"file","path":"notes/模型 card.txt","size":0}
                    ]),
                }
            } else {
                self.unexpected.fetch_add(1, Ordering::Relaxed);
                return Err(zerogravity::Error::State(
                    "unexpected HF fixture request".into(),
                ));
            }
        } else if let Some(rest) = request
            .url
            .strip_prefix("https://api.github.com/repos/fixture/repository")
        {
            match rest {
                "" => json!({"default_branch":"main"}),
                "/commits/main" => json!({"sha":PIN,"commit":{"tree":{"sha":TREE}}}),
                path if path == format!("/git/trees/{TREE}?recursive=1") => json!({
                    "sha":TREE,"truncated":false,"tree":[
                        {"type":"blob","mode":"100644","path":"LICENSE","sha":PIN,"size":0},
                        {"type":"blob","mode":"100644","path":"model.gguf","sha":PIN,"size":4096},
                        {"type":"blob","mode":"120000","path":"ignored-link","sha":PIN,"size":12}
                    ]
                }),
                _ => {
                    self.unexpected.fetch_add(1, Ordering::Relaxed);
                    return Err(zerogravity::Error::State(
                        "unexpected GitHub fixture request".into(),
                    ));
                }
            }
        } else {
            self.unexpected.fetch_add(1, Ordering::Relaxed);
            return Err(zerogravity::Error::State(
                "payload or undeclared fixture request".into(),
            ));
        };
        Ok(HttpResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: Box::new(Cursor::new(serde_json::to_vec(&value).unwrap())),
        })
    }
    fn head(&self, _: &HttpRequest, _: &AtomicBool) -> zerogravity::Result<HttpResponse> {
        self.unexpected.fetch_add(1, Ordering::Relaxed);
        Err(zerogravity::Error::State(
            "repository inspection cannot probe payloads".into(),
        ))
    }
}
