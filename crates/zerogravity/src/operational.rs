//! Explicit per-service operational observations. No global sink, hooks or implicit files.
use crate::control::{ControlEvent, ControlEventKind, ReclaimStatus};
use crate::runtime::text::FailureDetails;
use serde::Serialize;
use std::{
    collections::VecDeque,
    io,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
mod writer;
pub use writer::{Format, Writer};
pub const CAPACITY: usize = 128;
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .min(u64::MAX as u128) as u64
}

pub fn clock(ms: u64) -> String {
    let seconds = ms / 1000 % 86400;
    format!(
        "{:02}:{:02}:{:02}.{:03}Z",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60,
        ms % 1000
    )
}

/// Local bounded diagnostic, separate from the safe wire failure projection.
/// Arbitrary input and provider URLs are not log correlation identities.
pub fn bounded_message(message: &str) -> String {
    let lower = message.to_ascii_lowercase();
    // Do not try to reconstruct arbitrary quoted credentials or header
    // values. Suppress the entire diagnostic if it looks credential-bearing.
    if [
        "bearer ",
        "authorization:",
        "authorization=",
        "api_key",
        "api-key",
        "access_token",
        "password",
        "hf_",
        "ghp_",
        "github_pat_",
        "sk-",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
    {
        return "[credential-bearing diagnostic omitted]".into();
    }
    let mut out = String::new();
    for word in message.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        // The original serving readiness URL is public numeric loopback
        // without credentials, query strings or arbitrary path content.
        let loopback = word
            .strip_prefix("http://")
            .and_then(|url| url.strip_suffix("/v1"))
            .and_then(|addr| addr.parse::<std::net::SocketAddr>().ok())
            .is_some_and(|addr| addr.ip().is_loopback());
        let value = if word.contains("://") && !loopback {
            "[redacted URL]"
        } else {
            word
        };
        for c in value.chars() {
            if out.len() + c.len_utf8() > 2048 {
                return out;
            }
            out.push(if c.is_control() { ' ' } else { c });
        }
    }
    out
}

pub fn causes(error: &(dyn std::error::Error + 'static)) -> Vec<String> {
    let mut current = Some(error);
    let mut result = Vec::new();
    for _ in 0..8 {
        let Some(error) = current else { break };
        let text = bounded_message(&error.to_string());
        if result.last() != Some(&text) {
            result.push(text);
        }
        current = error.source();
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Level {
    Info,
    #[serde(rename = "WARN")]
    Warning,
    Error,
}
impl Level {
    pub fn label(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warning => "WARN",
            Self::Error => "ERROR",
        }
    }
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "info" => Some(Self::Info),
            "warn" => Some(Self::Warning),
            "error" => Some(Self::Error),
            _ => None,
        }
    }
}

#[derive(Serialize)]
pub struct Record<'a> {
    pub timestamp_unix_ms: u64,
    pub level: Level,
    pub component: &'a str,
    pub correlation: &'a str,
    pub message: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<FailureDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    pub causes: &'a [String],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    Action,
    Models,
    Requests,
    Serve,
    Cache,
    Download,
    Control,
}
impl Component {
    pub const ALL: [Self; 7] = [
        Self::Action,
        Self::Models,
        Self::Requests,
        Self::Serve,
        Self::Cache,
        Self::Download,
        Self::Control,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Self::Action => "action",
            Self::Models => "models",
            Self::Requests => "requests",
            Self::Serve => "serve",
            Self::Cache => "cache",
            Self::Download => "download",
            Self::Control => "control",
        }
    }
}

#[derive(Clone)]
pub struct Entry {
    pub sequence: u64,
    pub timestamp_unix_ms: u64,
    pub level: Level,
    pub component: Component,
    pub correlation: String,
    pub message: String,
    pub details: Option<FailureDetails>,
    pub stage: Option<String>,
    pub elapsed_ms: Option<u64>,
    pub causes: Vec<String>,
}
impl Entry {
    pub fn new(
        level: Level,
        component: Component,
        correlation: String,
        message: impl Into<String>,
    ) -> Self {
        Self {
            sequence: 0,
            timestamp_unix_ms: now_ms(),
            level,
            component,
            correlation,
            message: message.into(),
            details: None,
            stage: None,
            elapsed_ms: None,
            causes: Vec::new(),
        }
    }
}

impl Entry {
    pub fn line(&self) -> String {
        format!(
            "{} {:5} {:9} {}{} · {}{}",
            clock(self.timestamp_unix_ms),
            self.level.label(),
            self.component.label(),
            self.stage
                .as_ref()
                .map_or_else(String::new, |stage| format!("{stage} · ")),
            self.message,
            self.correlation,
            self.causes
                .first()
                .map_or_else(String::new, |cause| format!(" · {cause}"))
        )
    }
}

/// Cold host observation consumer; implementations must not retain execution owners.
/// Called outside control/history locks. A slow sink delays the publishing cold caller.
pub trait Sink: Send + Sync {
    fn record(&self, record: &Record<'_>) -> io::Result<()>;
    fn flush(&self) -> io::Result<()> {
        Ok(())
    }
}
impl Sink for Mutex<Writer> {
    fn record(&self, record: &Record<'_>) -> io::Result<()> {
        self.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .write(record)
    }
    fn flush(&self) -> io::Result<()> {
        self.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .flush()
    }
}
#[derive(Clone, Default)]
pub struct Ring {
    entries: VecDeque<Entry>,
    next: u64,
}
impl Ring {
    pub fn revision(&self) -> u64 {
        self.next
    }
    pub fn entries(&self) -> &VecDeque<Entry> {
        &self.entries
    }
    pub fn into_entries(self) -> VecDeque<Entry> {
        self.entries
    }
    pub fn dropped(&self) -> u64 {
        self.next.saturating_sub(self.entries.len() as u64)
    }
}
#[derive(Default)]
struct State {
    ring: Ring,
    failure: Option<String>,
}
struct Shared {
    state: Mutex<State>,
    sinks: Vec<Arc<dyn Sink>>,
}
/// Cheap cloned view of one bounded history and its explicitly selected sinks.
#[derive(Clone)]
pub struct Log(Arc<Shared>);
impl Default for Log {
    fn default() -> Self {
        Self(Arc::new(Shared {
            state: Mutex::new(State::default()),
            sinks: Vec::new(),
        }))
    }
}
impl Log {
    pub fn with_sink(sink: Arc<dyn Sink>) -> Self {
        Self::with_sinks(vec![sink])
    }
    pub fn with_sinks(sinks: Vec<Arc<dyn Sink>>) -> Self {
        Self(Arc::new(Shared {
            state: Mutex::new(State::default()),
            sinks,
        }))
    }
    pub fn revision(&self) -> u64 {
        self.0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ring
            .revision()
    }
    pub fn dropped(&self) -> u64 {
        self.0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ring
            .dropped()
    }
    pub fn snapshot(&self) -> Ring {
        self.0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .ring
            .clone()
    }
    pub fn failure_message(&self) -> Option<String> {
        self.0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .failure
            .clone()
    }
    fn failed(&self, error: &io::Error) {
        let mut state = self
            .0
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.failure.is_none() {
            state.failure = Some(bounded_message(&error.to_string()));
        }
    }
    /// Write a diagnostic without adding another history observation.
    pub fn record(&self, record: Record<'_>) {
        for sink in &self.0.sinks {
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink.record(&record)))
                    .unwrap_or_else(|_| {
                        Err(io::Error::other("operational sink panicked during record"))
                    });
            if let Err(error) = result {
                self.failed(&error);
            }
        }
    }
    pub fn append(&self, mut entry: Entry) {
        // Native local diagnostics stay bounded; browser projection remains adapter-owned.
        entry.correlation = bounded_message(&entry.correlation);
        entry.message = bounded_message(&entry.message);
        entry.stage = entry.stage.as_deref().map(bounded_message);
        entry.causes = entry
            .causes
            .iter()
            .take(8)
            .map(|value| bounded_message(value))
            .collect();
        {
            let mut state = self
                .0
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            entry.sequence = state.ring.next;
            state.ring.next = state.ring.next.saturating_add(1);
            if state.ring.entries.len() == CAPACITY {
                state.ring.entries.pop_front();
            }
            state.ring.entries.push_back(entry.clone());
        }
        self.record(Record {
            timestamp_unix_ms: entry.timestamp_unix_ms,
            level: entry.level,
            component: entry.component.label(),
            correlation: &entry.correlation,
            message: &entry.message,
            details: entry.details,
            stage: entry.stage.as_deref(),
            elapsed_ms: entry.elapsed_ms,
            causes: &entry.causes,
        });
    }
    pub fn flush(&self) -> io::Result<()> {
        let mut first = None;
        for sink in &self.0.sinks {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| sink.flush()))
                .unwrap_or_else(|_| {
                    Err(io::Error::other("operational sink panicked during flush"))
                });
            if let Err(error) = result {
                self.failed(&error);
                if first.is_none() {
                    first = Some(error);
                }
            }
        }
        first.map_or(Ok(()), Err)
    }
    pub fn event(&self, event: ControlEvent) {
        use ControlEventKind as E;
        let outcome = |ok| if ok { Level::Info } else { Level::Error };
        let result = |ok| if ok { "succeeded" } else { "failed" };
        let (level, component, correlation, message) = match event.kind {
            // The management owner already records its detailed terminal entry.
            E::OperationFinished { .. } => return,
            E::ModelLoadFinished { success } => (
                outcome(success),
                Component::Models,
                "route set".into(),
                format!("Load {}", result(success)),
            ),
            E::ModelUnloadFinished {
                registration_id,
                success,
            } => (
                outcome(success),
                Component::Models,
                format!("registration {registration_id}"),
                format!("Unload {}", result(success)),
            ),
            E::RequestAccepted { registration_id } => (
                Level::Info,
                Component::Requests,
                format!("registration {registration_id}"),
                "Request accepted (not completed)".into(),
            ),
            E::CacheAliasFinished { success } => (
                outcome(success),
                Component::Cache,
                "alias".into(),
                format!("Alias {}", result(success)),
            ),
            E::CacheVerificationFinished { success } => (
                outcome(success),
                Component::Cache,
                "verification".into(),
                format!("Verification {}", result(success)),
            ),
            E::CacheReclamationFinished { outcome } => (
                match outcome {
                    ReclaimStatus::Failed => Level::Error,
                    ReclaimStatus::Busy | ReclaimStatus::Referenced | ReclaimStatus::Incomplete => {
                        Level::Warning
                    }
                    _ => Level::Info,
                },
                Component::Cache,
                "reclaim".into(),
                format!("Reclamation {outcome:?}"),
            ),
            E::ServeRequestFailed {
                generation,
                details,
            } => {
                let mut entry = Entry::new(
                    if details.status.is_some_and(|status| status >= 500) {
                        Level::Error
                    } else {
                        Level::Warning
                    },
                    Component::Serve,
                    format!("event {} · generation {generation}", event.sequence),
                    details.public_message(),
                );
                entry.details = Some(details);
                entry.timestamp_unix_ms = event.timestamp_unix_ms;
                self.append(entry);
                return;
            }
            E::ServeStartFinished { success } => (
                outcome(success),
                Component::Serve,
                "listener".into(),
                format!("Start {}", result(success)),
            ),
            E::ServeStopFinished {
                generation,
                success,
            } => (
                outcome(success),
                Component::Serve,
                format!("generation {generation}"),
                format!("Stop {}", result(success)),
            ),
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            E::DownloadChanged { .. } => return, // progress is not log history
        };
        let mut entry = Entry::new(
            level,
            component,
            format!("event {} · {correlation}", event.sequence),
            message,
        );
        entry.timestamp_unix_ms = event.timestamp_unix_ms;
        self.append(entry);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io;
    #[derive(Default)]
    struct Capture {
        messages: Mutex<Vec<String>>,
        flushed: std::sync::atomic::AtomicUsize,
    }
    impl Sink for Capture {
        fn record(&self, record: &Record<'_>) -> io::Result<()> {
            self.messages
                .lock()
                .unwrap()
                .push(record.message.to_owned());
            Ok(())
        }
        fn flush(&self) -> io::Result<()> {
            self.flushed
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
    }
    #[test]
    fn cloned_log_retains_bounded_history_and_only_its_explicit_sink() -> io::Result<()> {
        let capture = Arc::new(Capture::default());
        let log = Log::with_sink(capture.clone());
        let cloned = log.clone();
        let independent = Log::default();
        for i in 0..CAPACITY + 7 {
            cloned.append(Entry::new(
                Level::Info,
                Component::Control,
                format!("operation {i}"),
                "complete",
            ));
        }
        let history = log.snapshot();
        assert_eq!(history.entries().len(), CAPACITY);
        assert_eq!(history.entries().front().unwrap().sequence, 7);
        assert_eq!(history.dropped(), 7);
        assert_eq!(independent.revision(), 0);
        assert_eq!(capture.messages.lock().unwrap().len(), CAPACITY + 7);
        log.flush()?;
        assert_eq!(
            capture.flushed.load(std::sync::atomic::Ordering::Relaxed),
            1
        );
        cloned.append(Entry::new(
            Level::Error,
            Component::Control,
            "operation 9".into(),
            "Bearer secret",
        ));
        assert_eq!(
            log.snapshot().entries().back().unwrap().message,
            "[credential-bearing diagnostic omitted]"
        );
        Ok(())
    }

    #[test]
    fn sink_panics_preserve_observation_and_continue_other_sinks_and_flush() {
        struct Panics;
        impl Sink for Panics {
            fn record(&self, _: &Record<'_>) -> io::Result<()> {
                panic!("record fixture panic");
            }
            fn flush(&self) -> io::Result<()> {
                panic!("flush fixture panic");
            }
        }
        let healthy = Arc::new(Capture::default());
        let log = Log::with_sinks(vec![Arc::new(Panics), healthy.clone()]);
        log.append(Entry::new(
            Level::Info,
            Component::Control,
            "operation 1".into(),
            "complete",
        ));
        assert_eq!(log.snapshot().entries().len(), 1);
        assert_eq!(healthy.messages.lock().unwrap().as_slice(), ["complete"]);
        assert_eq!(
            log.failure_message().as_deref(),
            Some("operational sink panicked during record")
        );
        let failure = log.flush().expect_err("panic must report failed flush");
        assert_eq!(
            failure.to_string(),
            "operational sink panicked during flush"
        );
        assert_eq!(
            healthy.flushed.load(std::sync::atomic::Ordering::Relaxed),
            1
        );
    }

    #[test]
    fn operational_record_preserves_typed_cause_without_credential_text() -> io::Result<()> {
        use crate::runtime::text::ServiceError;
        let cause = crate::Error::resource("device memory", "model admission", 12, 8);
        let error = ServiceError::from_core(503, "source_capacity", cause);
        let details = error.details();
        assert_eq!(details.code, "source_capacity");
        assert_eq!(details.requested_bytes, Some(12));
        assert_eq!(details.available_bytes, Some(8));
        let chain = causes(&error);
        assert!(chain.iter().any(|cause| cause.contains("model admission")));
        assert!(
            chain
                .iter()
                .any(|cause| cause.contains("requested 12 bytes"))
        );
        assert_eq!(
            bounded_message("Bearer secret fixture value"),
            "[credential-bearing diagnostic omitted]"
        );
        assert_eq!(
            bounded_message("failed https://example.invalid?key=private"),
            "failed [redacted URL]"
        );
        assert_eq!(
            bounded_message("API http://127.0.0.1:8000/v1"),
            "API http://127.0.0.1:8000/v1"
        );
        let record = Record {
            timestamp_unix_ms: 1795829000123,
            level: Level::Error,
            component: "models",
            correlation: "action #7",
            message: "Load failed",
            details: Some(details),
            stage: Some("loading"),
            elapsed_ms: Some(123),
            causes: &chain,
        };
        let json = serde_json::to_value(record).map_err(io::Error::other)?;
        assert_eq!(json["timestamp_unix_ms"], 1795829000123u64);
        assert_eq!(json["details"]["requested_bytes"], 12);
        assert_eq!(json["details"]["status"], 503);
        assert_eq!(json["stage"], "loading");
        Ok(())
    }
}
