//! Presentation/keyboard adapter over the same bounded control observations.
//! No second transfer loop, cache writer, request parser or progress authority.
use crate::output::Switch;
use crate::output::{Event, reporter};
#[cfg(unix)]
use rustix::termios::{self, LocalModes, OptionalActions, SpecialCodeIndex, Termios};
#[cfg(unix)]
use std::io::IsTerminal;
use std::{
    io::{self, Write},
    time::Duration,
};
use zerogravity::{
    Error, Result,
    control::{
        ControlPlane, ControlPoll, DownloadCommand, DownloadOperation, DownloadStatus,
        DownloadSummary,
    },
};

/// Normal exit/unwind restores the original terminal modes. Keep ISIG so the
/// existing signal guard remains the sole SIGINT/SIGTERM cancellation owner.
#[cfg(unix)]
pub(super) struct TerminalInput(Termios);
#[cfg(unix)]
impl TerminalInput {
    /// Validate the capability before credentials, cache or provider IO.
    pub(super) fn prepare() -> Result<Option<Termios>> {
        let policy = reporter();
        let requested = policy.download_interaction();
        let enabled = match requested {
            Switch::Never => false,
            Switch::Auto => policy.download_auto_input(),
            Switch::Always => true,
        };
        if !enabled {
            return Ok(None);
        }
        let stdin = io::stdin();
        let capable = stdin.is_terminal()
            && io::stderr().is_terminal()
            && std::env::var_os("TERM").is_none_or(|term| term != "dumb")
            && termios::tcgetpgrp(&stdin).is_ok_and(|group| group == rustix::process::getpgrp());
        if capable {
            match termios::tcgetattr(&stdin) {
                Ok(saved) => return Ok(Some(saved)),
                Err(error) if requested == Switch::Always => return Err(Error::Io(error.into())),
                Err(_) => {}
            }
        }
        if requested == Switch::Always {
            return Err(Error::Unsupported(
                "interactive pull requires a foreground capable terminal".into(),
            ));
        }
        Ok(None)
    }

    /// Enter only after the process cancellation handlers are installed.
    pub(super) fn enter(saved: Option<Termios>) -> Result<Option<Self>> {
        let Some(saved) = saved else {
            return Ok(None);
        };
        let mut mode = saved.clone();
        mode.local_modes
            .remove(LocalModes::ICANON | LocalModes::ECHO | LocalModes::ECHONL);
        mode.special_codes[SpecialCodeIndex::VMIN] = 0;
        mode.special_codes[SpecialCodeIndex::VTIME] = 0;
        termios::tcsetattr(io::stdin(), OptionalActions::Now, &mode)
            .map_err(|error| Error::Io(error.into()))?;
        Ok(Some(Self(saved)))
    }

    fn keys(&self, control: ControlPlane<'_>, id: u64) -> Result<()> {
        let stdin = io::stdin();
        if !termios::tcgetpgrp(&stdin).is_ok_and(|group| group == rustix::process::getpgrp()) {
            return Err(Error::State(
                "download terminal no longer foreground".into(),
            ));
        }
        let mut bytes = [0u8; 32];
        let count = match rustix::io::read(&stdin, &mut bytes[..]) {
            Ok(count) => count,
            Err(error) if error == rustix::io::Errno::INTR || error == rustix::io::Errno::AGAIN => {
                return Ok(());
            }
            Err(error) => return Err(Error::Io(error.into())),
        };
        for byte in &bytes[..count] {
            key(control, id, u16::from(*byte));
        }
        Ok(())
    }
}
#[cfg(unix)]
impl Drop for TerminalInput {
    fn drop(&mut self) {
        if termios::tcsetattr(io::stdin(), OptionalActions::Now, &self.0).is_err() {
            crate::output::emit!(
                Warning,
                "Could not restore terminal input modes; run stty sane in your terminal."
            );
        }
    }
}

// Hold the actual stdin handle, not CONIN$: redirected input is never read.
#[cfg(windows)]
pub(super) struct TerminalInput {
    input: std::fs::File,
    saved: u32,
    active: bool,
}
#[cfg(windows)]
impl TerminalInput {
    pub(super) fn prepare() -> Result<Option<Self>> {
        use std::os::windows::io::{AsHandle, AsRawHandle};
        use windows_sys::Win32::System::Console::{GetConsoleMode, GetNumberOfConsoleInputEvents};
        let policy = reporter();
        let requested = policy.download_interaction();
        if requested == Switch::Never
            || (requested == Switch::Auto && !policy.download_auto_input())
        {
            return Ok(None);
        }
        let capture = || -> io::Result<Self> {
            let input = std::fs::File::from(io::stdin().as_handle().try_clone_to_owned()?);
            let mut saved = 0;
            let mut output = 0;
            let mut pending = 0;
            // SAFETY: live held/std handles and valid output storage. This
            // rejects pipes, files and detached consoles before reading input.
            if unsafe { GetConsoleMode(input.as_raw_handle(), &mut saved) } == 0
                || unsafe { GetNumberOfConsoleInputEvents(input.as_raw_handle(), &mut pending) }
                    == 0
                || unsafe { GetConsoleMode(io::stderr().as_raw_handle(), &mut output) } == 0
                || std::env::var_os("TERM").is_some_and(|term| term == "dumb")
            {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "interactive pull requires console input and diagnostics",
                ));
            }
            Ok(Self {
                input,
                saved,
                active: false,
            })
        };
        match capture() {
            Ok(saved) => Ok(Some(saved)),
            Err(error) if requested == Switch::Always => Err(Error::Io(error)),
            Err(_) => Ok(None),
        }
    }

    pub(super) fn enter(saved: Option<Self>) -> Result<Option<Self>> {
        use windows_sys::Win32::System::Console::*;
        let Some(mut input) = saved else {
            return Ok(None);
        };
        // Keep Ctrl-C with CancellationSignals, not the key adapter. Disable
        // Quick Edit selection stalls and VT byte input; preserve all else.
        let mode = (input.saved | ENABLE_PROCESSED_INPUT | ENABLE_EXTENDED_FLAGS)
            & !(ENABLE_LINE_INPUT
                | ENABLE_ECHO_INPUT
                | ENABLE_QUICK_EDIT_MODE
                | ENABLE_VIRTUAL_TERMINAL_INPUT);
        input.set_mode(mode)?;
        input.active = true;
        Ok(Some(input))
    }

    fn set_mode(&self, mode: u32) -> io::Result<()> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Console::SetConsoleMode;
        // SAFETY: same held console input buffer captured in prepare.
        if unsafe { SetConsoleMode(self.input.as_raw_handle(), mode) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn keys(&self, control: ControlPlane<'_>, id: u64) -> Result<()> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Console::*;
        let handle = self.input.as_raw_handle();
        let mut pending = 0;
        // Avoid spawning a reader for an empty queue or draining a key flood.
        // The cancellation below also bounds the readiness/consumption race.
        if unsafe { GetNumberOfConsoleInputEvents(handle, &mut pending) } == 0 {
            return Err(Error::Io(io::Error::last_os_error()));
        }
        if pending == 0 {
            return Ok(());
        }
        let input = self.input.try_clone()?;
        let reader = std::thread::Builder::new()
            .name("zg-pull-input".into())
            .spawn(move || {
                let mut records = [INPUT_RECORD::default(); 32];
                let mut count = 0;
                // SAFETY: held input handle and bounded initialized record storage.
                if unsafe {
                    ReadConsoleInputW(
                        input.as_raw_handle(),
                        records.as_mut_ptr(),
                        pending.min(records.len() as u32),
                        &mut count,
                    )
                } == 0
                {
                    return Err(io::Error::last_os_error());
                }
                Ok((records, count))
            })?;
        use windows_sys::Win32::{
            Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT},
            System::Threading::WaitForSingleObject,
        };
        // Ctrl-Break or another reader can drain a ready queue before this
        // read starts. Bound that race, cancel its exact owner, then join.
        // SAFETY: reader owns a live thread handle through the following join.
        let wait = unsafe { WaitForSingleObject(reader.as_raw_handle(), 50) };
        let wait_error =
            (wait != WAIT_OBJECT_0 && wait != WAIT_TIMEOUT).then(io::Error::last_os_error);
        if wait != WAIT_OBJECT_0 {
            crate::process_host::windows_io::cancel_pending(&reader);
        }
        let result = reader
            .join()
            .map_err(|_| Error::State("console reader panicked".into()))?;
        if let Some(error) = wait_error {
            return Err(Error::Io(error));
        }
        let (records, count) = match result {
            Ok(batch) => batch,
            Err(error)
                if error.raw_os_error()
                    == Some(windows_sys::Win32::Foundation::ERROR_OPERATION_ABORTED as i32) =>
            {
                return Ok(());
            }
            Err(error) => return Err(Error::Io(error)),
        };
        for record in &records[..count as usize] {
            if record.EventType != KEY_EVENT as u16 {
                continue;
            }
            // SAFETY: union tag identifies a key event.
            let event = unsafe { record.Event.KeyEvent };
            if event.bKeyDown == 0
                || event.dwControlKeyState
                    & (LEFT_CTRL_PRESSED
                        | RIGHT_CTRL_PRESSED
                        | LEFT_ALT_PRESSED
                        | RIGHT_ALT_PRESSED)
                    != 0
            {
                continue;
            }
            // Do not expand repetition counts into multiple pause toggles.
            key(control, id, unsafe { event.uChar.UnicodeChar });
        }
        Ok(())
    }
}
#[cfg(windows)]
impl Drop for TerminalInput {
    fn drop(&mut self) {
        if self.active && self.set_mode(self.saved).is_err() {
            crate::output::emit!(Warning, "Could not restore console input modes.");
        }
    }
}

fn key(control: ControlPlane<'_>, id: u64, value: u16) {
    let command = match value {
        0x63 | 0x43 => DownloadCommand::Cancel,
        0x20 => {
            let Some(row) = control.download().filter(|row| row.id == id) else {
                return;
            };
            if matches!(
                row.status,
                DownloadStatus::Paused | DownloadStatus::PauseRequested
            ) {
                DownloadCommand::Resume
            } else {
                DownloadCommand::Pause
            }
        }
        _ => return,
    };
    // Racing completion/publication never retargets another operation.
    let _ = control.control_download(id, command);
}

#[derive(Default)]
struct Display {
    last_state: Option<(zerogravity::control::DownloadPhase, DownloadStatus, bool)>,
    last_progress: Option<(Option<String>, u64, u64, u64, u64)>,
    last_jsonl: Option<DownloadSummary>,
}
impl Display {
    fn render(&mut self, row: &DownloadSummary) {
        let policy = reporter();
        if policy.download_jsonl() {
            if (policy.progress() || row.status.terminal()) && self.last_jsonl.as_ref() != Some(row)
            {
                // The same owner snapshot as the human view. Notifications
                // may coalesce; terminal receipts are rendered separately.
                let line = serde_json::json!({"event":"download.state", "download":row});
                let mut out = io::stdout().lock();
                let _ = serde_json::to_writer(&mut out, &line);
                let _ = writeln!(out);
                self.last_jsonl = Some(row.clone());
            }
            return;
        }
        if !policy.progress() {
            return;
        }
        let state = (row.phase, row.status, row.cancel_requested);
        if self.last_state != Some(state) {
            crate::output::emit!(
                Progress,
                "Download: {:?} · {:?}{}",
                row.phase,
                row.status,
                if row.cancel_requested {
                    " (cancel requested)"
                } else {
                    ""
                }
            );
            self.last_state = Some(state);
        }
        if let Some(path) = &row.path {
            let progress = (
                row.path.clone(),
                row.total_bytes,
                row.cached_bytes,
                row.resumed_bytes,
                row.checkpoint_bytes,
            );
            if self.last_progress.as_ref() != Some(&progress) {
                let total =
                    super::selected_bytes(row.total_expected_bytes, row.total_maximum_bytes);
                let file = super::selected_bytes(row.file_expected_bytes, row.file_maximum_bytes);
                let rate = row.logical_bytes_per_second.filter(|rate| *rate > 0);
                let eta = rate.and_then(|rate| {
                    row.total_expected_bytes
                        .map(|total| total.saturating_sub(row.total_bytes) / rate)
                });
                let suffix = rate.map_or_else(String::new, |rate| {
                    format!(
                        " · {:.1} MiB/s logical{}",
                        rate as f64 / (1024.0 * 1024.0),
                        eta.map_or_else(String::new, |seconds| format!(" · ~{seconds}s"))
                    )
                });
                let _ = policy.write(
                    Event::Progress(format_args!(
                        "Pull bytes: {}/{} (file {}/{}, cached {}, resumed {}) · {path}{suffix}",
                        row.total_bytes,
                        total,
                        row.file_bytes,
                        file,
                        row.cached_bytes,
                        row.resumed_bytes
                    )),
                    &mut io::stderr().lock(),
                );
                self.last_progress = Some(progress);
            }
        }
    }
}

/// At most one scoped transfer worker, joined on every normal return. With
/// suppressed presentation there is no extra thread. Progress remains best
/// effort; only the original typed receipt determines command success.
pub(super) fn drive<'a, T: Send>(
    control: ControlPlane<'a>,
    operation: DownloadOperation<'a>,
    terminal: Option<TerminalInput>,
    run: impl FnOnce(DownloadOperation<'a>) -> Result<T> + Send,
) -> Result<T> {
    let mut display = Display::default();
    let policy = reporter();
    let id = operation.id();
    let observe = |display: &mut Display| {
        if let Some(row) = control.download().filter(|row| row.id == id) {
            display.render(&row);
        }
    };
    if terminal.is_none() && !policy.progress() {
        let result = run(operation);
        observe(&mut display);
        return result;
    }
    if terminal.is_some() {
        crate::output::emit!(Status, "space pause/resume · c cancel · Ctrl-C cancel");
    }
    let mut events = control.subscribe();
    observe(&mut display);
    let result = std::thread::scope(|scope| {
        let worker = std::thread::Builder::new()
            .name("zg-download".into())
            .spawn_scoped(scope, move || run(operation))?;
        let mut input_ok = terminal.is_some();
        while !worker.is_finished() {
            if input_ok
                && let Some(terminal) = &terminal
                && let Err(error) = terminal.keys(control, id)
            {
                crate::output::emit!(
                    Warning,
                    "Interactive input unavailable; requesting cancellation: {error}"
                );
                let _ = control.control_download(id, DownloadCommand::Cancel);
                input_ok = false;
            }
            if !matches!(events.poll(Duration::from_millis(50)), ControlPoll::Pending) {
                observe(&mut display);
            }
        }
        worker
            .join()
            .map_err(|_| Error::State("download worker panicked".into()))?
    });
    observe(&mut display);
    result
}

pub(super) fn jsonl_receipt(
    receipt: &zerogravity::acquisition::PullReceipt,
    reference: &str,
) -> Result<()> {
    use zerogravity::cache::CommitOutcome;
    let (snapshot, durable) = match receipt.outcome() {
        CommitOutcome::Durable(snapshot) => (snapshot, true),
        CommitOutcome::DurabilityUnknown { snapshot, .. } => (snapshot, false),
    };
    let manifest: serde_json::Value =
        serde_json::from_slice(&receipt.manifest().canonical_bytes()?)
            .map_err(|_| Error::State("cache manifest encoding".into()))?;
    let mut out = io::stdout().lock();
    serde_json::to_writer(
        &mut out,
        &serde_json::json!({
            "event":"download.receipt",
            "snapshot":snapshot.digest(),
            "reference":reference,
            "durable":durable,
            "manifest":manifest,
            "execution_qualified":false,
        }),
    )
    .map_err(|error| Error::State(error.to_string()))?;
    writeln!(out)?;
    Ok(())
}

#[cfg(all(test, windows))]
const LIMIT: Duration = Duration::from_secs(10);

#[cfg(all(test, windows))]
#[allow(dead_code)] // Support also serves the optional TUI integration tests.
#[path = "../tests/support/windows_console.rs"]
mod windows_console;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    #[cfg(unix)]
    use std::{io::Read, sync::atomic::AtomicUsize};
    #[cfg(unix)]
    use zerogravity::{
        acquisition::{
            PullLimits, ResolvedFile, ResolvedPullPlan,
            http::{HttpRequest, HttpResponse, HttpTransport},
        },
        cache::{CacheOptions, CacheStore, FileRole, ManifestSource},
    };

    #[cfg(windows)]
    #[test]
    fn windows_foreground_pause_resume_cancel_restores_modes_and_redirected_input() {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Console::*;
        windows_console::isolated(
            "pull::monitor::tests::windows_foreground_pause_resume_cancel_restores_modes_and_redirected_input",
            || {
                // The isolated worker inherited redirected stdio; Always must
                // refuse it before even looking at an attached console buffer.
                crate::output::install(crate::output::Options {
                    interactive: Switch::Always,
                    ..Default::default()
                });
                assert!(TerminalInput::prepare().is_err());
                let input = std::fs::File::options()
                    .read(true)
                    .write(true)
                    .open(r"\\.\CONIN$")
                    .unwrap();
                let output = std::fs::File::options()
                    .read(true)
                    .write(true)
                    .open(r"\\.\CONOUT$")
                    .unwrap();
                // Only this disposable worker's std handles change.
                assert_ne!(
                    unsafe { SetStdHandle(STD_INPUT_HANDLE, input.as_raw_handle()) },
                    0
                );
                assert_ne!(
                    unsafe { SetStdHandle(STD_ERROR_HANDLE, output.as_raw_handle()) },
                    0
                );
                let mode = || windows_console::mode(&input);
                let output_before = windows_console::mode(&output);
                let unusual =
                    (mode() | ENABLE_LINE_INPUT | ENABLE_QUICK_EDIT_MODE | ENABLE_EXTENDED_FLAGS)
                        & !(ENABLE_ECHO_INPUT | ENABLE_PROCESSED_INPUT);
                assert_ne!(unsafe { SetConsoleMode(input.as_raw_handle(), unusual) }, 0);
                let before = mode();
                let runtime = zerogravity::Runtime::builder().build().unwrap();
                let control = runtime.control();
                let cancel = Arc::new(AtomicBool::new(false));
                let _signals =
                    crate::signals::CancellationSignals::register(cancel.clone()).unwrap();
                let operation = control.begin_resolved_download(cancel.clone()).unwrap();
                let id = operation.id();
                {
                    let terminal = TerminalInput::enter(TerminalInput::prepare().unwrap())
                        .unwrap()
                        .unwrap();
                    assert_ne!(mode() & ENABLE_PROCESSED_INPUT, 0);
                    assert_eq!(
                        mode()
                            & (ENABLE_LINE_INPUT
                                | ENABLE_ECHO_INPUT
                                | ENABLE_QUICK_EDIT_MODE
                                | ENABLE_VIRTUAL_TERMINAL_INPUT),
                        0
                    );
                    terminal.keys(control, id).unwrap(); // empty queue cannot block
                    for (value, expected) in [
                        (b' ', DownloadStatus::PauseRequested),
                        (b' ', DownloadStatus::Running),
                        (b'C', DownloadStatus::Running),
                    ] {
                        windows_console::key(&input, value);
                        terminal.keys(control, id).unwrap();
                        let row = control.download().unwrap();
                        assert_eq!(row.id, id);
                        assert_eq!(row.status, expected);
                        assert_eq!(row.cancel_requested, value == b'C');
                    }
                    assert!(cancel.load(Ordering::Acquire));
                    drop(operation);
                    let replacement_cancel = Arc::new(AtomicBool::new(false));
                    let replacement = control
                        .begin_resolved_download(replacement_cancel.clone())
                        .unwrap();
                    windows_console::key(&input, b'C');
                    terminal.keys(control, id).unwrap();
                    assert_eq!(control.download().unwrap().id, replacement.id());
                    assert!(
                        !replacement_cancel.load(Ordering::Acquire),
                        "stale keys cannot retarget"
                    );
                }
                assert_eq!(mode(), before, "exact original input mode");
                assert_eq!(windows_console::mode(&output), output_before);
            },
        );
    }

    // Explicit process fixture for the real terminal/JSONL adapter. No
    // production test URL override, credentials or remote transfer.
    #[cfg(unix)]
    #[test]
    #[ignore = "owned monitor subprocess; invoked with private fixture root"]
    fn monitor_child() {
        let root = std::path::PathBuf::from(std::env::var_os("ZG_MONITOR_FIXTURE").unwrap());
        let mode = std::env::var("ZG_MONITOR_MODE").unwrap();
        let interactive = mode == "interactive" || mode == "cancel";
        crate::output::install(crate::output::Options {
            jsonl: !interactive,
            plain: !interactive,
            interactive: if interactive {
                Switch::Always
            } else {
                Switch::Never
            },
            verbosity: if mode == "quiet" {
                crate::output::Verbosity::Quiet
            } else {
                crate::output::Verbosity::Normal
            },
            ..Default::default()
        });
        const SIZE: usize = 8192;
        struct Body(std::io::Cursor<Vec<u8>>, bool);
        impl Read for Body {
            fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
                std::thread::sleep(Duration::from_millis(if self.1 { 40 } else { 12 }));
                let n = out.len().min(128);
                self.0.read(&mut out[..n])
            }
        }
        #[derive(Default)]
        struct Transport(AtomicUsize, bool);
        impl HttpTransport for Transport {
            fn get(&self, request: &HttpRequest, _: &AtomicBool) -> Result<HttpResponse> {
                self.0.fetch_add(1, Ordering::Relaxed);
                let start = request
                    .range
                    .as_ref()
                    .map_or(0, |range| range.start as usize);
                let mut headers = std::collections::BTreeMap::from([
                    ("etag".into(), "\"monitor-stable\"".into()),
                    ("content-length".into(), (SIZE - start).to_string()),
                ]);
                if let Some(range) = &request.range {
                    assert_eq!(range.validator, "\"monitor-stable\"");
                    assert_eq!(range.total, SIZE as u64);
                    headers.insert(
                        "content-range".into(),
                        format!("bytes {start}-{}/{SIZE}", SIZE - 1),
                    );
                }
                Ok(HttpResponse {
                    status: if start == 0 { 200 } else { 206 },
                    headers,
                    body: Box::new(Body(std::io::Cursor::new(vec![b'a'; SIZE - start]), self.1)),
                })
            }
        }
        let store =
            CacheStore::open(CacheOptions::new(Some(root.clone()), 16 * 1024 * 1024)).unwrap();
        let plan = ResolvedPullPlan::new(
            ManifestSource::new("github", "fixture/monitor", "1".repeat(40)).unwrap(),
            vec![
                ResolvedFile::new(
                    "LICENSE",
                    "https://fixture.invalid/file?secret=NOT_IN_OUTPUT",
                    FileRole::Auxiliary,
                    SIZE as u64,
                    None,
                    "fixture-file",
                )
                .unwrap(),
            ],
            &PullLimits::default(),
        )
        .unwrap();
        let admission = zerogravity::artifacts::transfer_admission(128 * 1024 * 1024).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let _signals = crate::signals::CancellationSignals::register(cancel.clone()).unwrap();
        let service = zerogravity::Service::embedded_blocking().unwrap();
        #[cfg(any(feature = "tui", feature = "web"))]
        let client = service.client();
        let runtime = service.runtime();
        let control = runtime.control();
        let operation = control.begin_resolved_download(cancel.clone()).unwrap();
        let transport = Transport(
            AtomicUsize::new(0),
            mode.starts_with("tui") || mode.starts_with("web"),
        );
        #[cfg(feature = "web")]
        if matches!(mode.as_str(), "web" | "web-cancel") {
            use crate::control_host::{Actions, Document, Selection, Target};
            use zerogravity::control::DownloadCommand;
            // Park before serving the fixture. The real protected transfer
            // cannot complete while the HTTP client attaches.
            control
                .control_download(operation.id(), DownloadCommand::Pause)
                .unwrap();
            let actions = Actions::new(&client);
            let document = Document::from_config(
                Target {
                    path: root.join("unused.yaml"),
                    profile: None,
                    allow_missing: true,
                },
                Default::default(),
                true,
            );
            let host = crate::web::Host::start(
                runtime,
                "127.0.0.1:0".parse().unwrap(),
                Selection::new(document),
                actions.clone(),
            )
            .unwrap();
            println!("Web UI: {}", host.private_url());
            io::stdout().flush().unwrap();
            let result = operation.execute_plan(
                &store,
                &plan,
                &transport,
                &admission,
                Some("fixture"),
                &mut |_| {},
            );
            if mode == "web-cancel" {
                assert!(result.is_err());
                assert_eq!(
                    control.download().unwrap().status,
                    DownloadStatus::Cancelled
                );
                assert!(store.resolve_ref("fixture").is_err());
                assert!(!control.cached_partials(&root).unwrap().is_empty());
            } else {
                assert!(result.is_ok());
                assert_eq!(control.download().unwrap().status, DownloadStatus::Durable);
                assert_eq!(transport.0.load(Ordering::Relaxed), 2);
                assert_eq!(
                    store
                        .resolve_ref("fixture")
                        .unwrap()
                        .manifest()
                        .total_bytes(),
                    SIZE as u64
                );
            }
            // Keep the original host alive for terminal observations until
            // the test client explicitly releases its owned child.
            let _ = io::stdin().read_line(&mut String::new()).unwrap();
            host.close().unwrap();
            actions.shutdown().unwrap();
            service.shutdown_blocking().unwrap();
            return;
        }
        #[cfg(feature = "tui")]
        if matches!(mode.as_str(), "tui" | "tui-cancel") {
            use zerogravity::control::DownloadCommand;
            // Park at the original safe boundary before attaching the
            // terminal. The fixture cannot finish before the first input.
            control
                .control_download(operation.id(), DownloadCommand::Pause)
                .unwrap();
            let result = std::thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    operation.execute_plan(
                        &store,
                        &plan,
                        &transport,
                        &admission,
                        Some("fixture"),
                        &mut |_| {},
                    )
                });
                let ui = crate::tui::download_fixture_session(&client, &root);
                cancel.store(true, Ordering::Release);
                let result = worker.join().unwrap();
                ui.unwrap();
                result
            });
            if mode == "tui-cancel" {
                assert!(result.is_err());
                assert_eq!(
                    control.download().unwrap().status,
                    DownloadStatus::Cancelled
                );
                assert!(store.resolve_ref("fixture").is_err());
            } else {
                assert!(result.is_ok());
                assert_eq!(control.download().unwrap().status, DownloadStatus::Durable);
                assert_eq!(
                    transport.0.load(Ordering::Relaxed),
                    2,
                    "same-operation safe range reopen"
                );
                assert_eq!(
                    store
                        .resolve_ref("fixture")
                        .unwrap()
                        .manifest()
                        .total_bytes(),
                    SIZE as u64
                );
            }
            service.shutdown_blocking().unwrap();
            return;
        }
        let terminal = TerminalInput::enter(TerminalInput::prepare().unwrap()).unwrap();
        let result = drive(control, operation, terminal, |operation| {
            operation.execute_plan(
                &store,
                &plan,
                &transport,
                &admission,
                Some("fixture"),
                &mut |_| {},
            )
        });
        if mode == "cancel" {
            assert!(result.is_err());
            assert_eq!(
                control.download().unwrap().status,
                DownloadStatus::Cancelled
            );
            assert!(store.resolve_ref("fixture").is_err());
            assert!(!control.cached_partials(&root).unwrap().is_empty());
        } else {
            let receipt = result.unwrap();
            if interactive {
                assert_eq!(transport.0.load(Ordering::Relaxed), 2);
            } else {
                jsonl_receipt(&receipt, "fixture").unwrap();
            }
            assert_eq!(
                store
                    .resolve_ref("fixture")
                    .unwrap()
                    .manifest()
                    .total_bytes(),
                SIZE as u64
            );
        }
        service.shutdown_blocking().unwrap();
    }
}
