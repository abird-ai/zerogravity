//! Process presentation/bootstrap for the reusable native operational log.
#[cfg(any(feature = "tui", feature = "web", feature = "serve"))]
pub(crate) mod ring;
use std::{
    io::{self, IsTerminal},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};
#[cfg(feature = "tui")]
pub(crate) use zerogravity::operational::clock;
use zerogravity::operational::{Format, Log, Sink, Writer};
pub(crate) use zerogravity::operational::{Level, Record, bounded_message, causes, now_ms};
#[derive(Clone, Copy, PartialEq, Eq)]
#[allow(dead_code, reason = "entrypoints are independently feature-gated")]
pub(crate) enum Mode {
    Command,
    Interactive,
    Web,
    Service,
}

struct ProcessSink {
    writer: Mutex<WriterState>,
    mode: Mode,
}
struct WriterState {
    writer: Writer,
    failure: Option<String>,
}
struct Process {
    mode: Mode,
    sink: Arc<ProcessSink>,
    log: Log,
}
static LOG: OnceLock<Process> = OnceLock::new();
impl Sink for ProcessSink {
    fn record(&self, record: &Record<'_>) -> io::Result<()> {
        let mut state = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.failure.is_some() && self.mode == Mode::Interactive {
            return Ok(());
        }
        if let Err(error) = state.writer.write(record) {
            let first = state.failure.is_none();
            let message = bounded_message(&error.to_string());
            state.failure = Some(message.clone());
            if self.mode != Mode::Interactive && first {
                eprintln!("WARNING: operational log failed; using stderr: {message}");
                state.writer.fallback_stderr();
                return state.writer.write(record);
            }
            return Err(error);
        }
        Ok(())
    }
    fn flush(&self) -> io::Result<()> {
        let mut state = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Err(error) = state.writer.flush() {
            let message = bounded_message(&error.to_string());
            state.failure = Some(message.clone());
            if self.mode != Mode::Interactive {
                eprintln!("WARNING: operational log final flush failed: {message}");
            }
            return Err(error);
        }
        Ok(())
    }
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
fn state_root() -> io::Result<PathBuf> {
    let base = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| {
            crate::config_cli::process_home()
                .map(PathBuf::from)
                .filter(|path| path.is_absolute())
                .map(|path| path.join(".local/state"))
        })
        .ok_or_else(|| invalid("absolute XDG_STATE_HOME or HOME required for session logs"))?;
    Ok(base.join("abird/zerogravity/logs"))
}

/// Called by the executable after selecting its actual presentation mode.
pub(crate) fn start(mode: Mode) {
    if LOG.get().is_some() {
        return;
    }
    let explicit = std::env::var_os("ZEROGRAVITY_LOG_FILE");
    if mode == Mode::Command && explicit.is_none() {
        return;
    }
    let requested_level = std::env::var("ZEROGRAVITY_LOG_LEVEL").ok();
    let minimum = requested_level
        .as_deref()
        .and_then(Level::parse)
        .unwrap_or(Level::Info);
    let format = |stderr| match std::env::var("ZEROGRAVITY_LOG_FORMAT").as_deref() {
        Ok("jsonl") => Format::Jsonl,
        Ok("text") => Format::Text,
        _ if stderr => Format::Text,
        _ => Format::Jsonl,
    };
    let opened = match explicit.as_deref() {
        Some(value) if value == "stderr" => {
            if mode == Mode::Interactive && io::stderr().is_terminal() {
                Err(invalid(
                    "TUI stderr logging requires redirecting stderr outside the terminal",
                ))
            } else {
                Ok(Writer::stderr(format(true), minimum))
            }
        }
        Some(value) => Writer::file(Path::new(value), format(false), minimum),
        None if matches!(mode, Mode::Interactive | Mode::Web) => {
            state_root().and_then(|root| Writer::session(&root, minimum))
        }
        None => Ok(Writer::stderr(format(true), minimum)),
    };
    let (writer, failure) = match opened {
        Ok(writer) => (writer, None),
        Err(error) => (
            Writer::stderr(format(true), minimum),
            Some(bounded_message(&error.to_string())),
        ),
    };
    let sink = Arc::new(ProcessSink {
        writer: Mutex::new(WriterState { writer, failure }),
        mode,
    });
    let log = Log::with_sink(sink.clone());
    let _ = LOG.set(Process { mode, sink, log });
    if requested_level
        .as_deref()
        .is_some_and(|value| Level::parse(value).is_none())
    {
        status(
            "logging",
            Level::Warning,
            "Invalid ZEROGRAVITY_LOG_LEVEL; using info",
        );
    }
    if mode != Mode::Interactive {
        if let Some(message) = failure_message() {
            eprintln!("WARNING: operational log unavailable; using stderr: {message}");
        } else if matches!(mode, Mode::Web | Mode::Command)
            && let Some(location) = location()
        {
            eprintln!("{location}");
        }
    }
}
/// Give each Service its own history with the explicitly selected process sink.
pub(crate) fn service_log() -> Log {
    LOG.get()
        .map_or_else(Log::default, |process| Log::with_sink(process.sink.clone()))
}
pub(crate) fn active() -> bool {
    LOG.get().is_some()
}
pub(crate) fn interactive() -> bool {
    LOG.get()
        .is_some_and(|process| process.mode == Mode::Interactive)
}
pub(crate) fn replaces_terminal_failure() -> bool {
    LOG.get()
        .is_some_and(|process| process.mode == Mode::Service && failure_message().is_none())
}
pub(crate) fn failure_message() -> Option<String> {
    LOG.get()?
        .sink
        .writer
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .failure
        .clone()
}
pub(crate) fn location() -> Option<String> {
    let state = LOG
        .get()?
        .sink
        .writer
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Some(state.failure.as_ref().map_or_else(
        || state.writer.location(),
        |failure| format!("Log unavailable: {failure}"),
    ))
}
pub(crate) fn record(record: Record<'_>) {
    if let Some(process) = LOG.get() {
        process.log.record(record);
    }
}
pub(crate) fn finish() {
    if let Some(process) = LOG.get() {
        let _ = process.log.flush();
    }
}
pub(crate) fn status(component: &str, level: Level, message: &str) {
    record(Record {
        timestamp_unix_ms: now_ms(),
        level,
        component,
        correlation: "process",
        message: &bounded_message(message),
        details: None,
        stage: None,
        elapsed_ms: None,
        causes: &[],
    });
}
