//! Process input only. No source, model or backend ownership.
use super::*;
#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    not(any(
        windows,
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))
    )),
    any(
        feature = "cpu",
        all(
            feature = "cache",
            target_os = "linux",
            any(feature = "cuda", feature = "hip")
        )
    )
))]
use std::io::BufRead;
#[cfg(any(
    all(feature = "cpu", feature = "model-qwen35", feature = "text"),
    all(
        feature = "model-qwen35",
        feature = "cache",
        feature = "text",
        target_os = "linux",
        any(feature = "cuda", feature = "hip")
    )
))]
use std::io::Write;
use std::io::{self, IsTerminal, Read};

const MAX_PROMPT: u64 = 1024 * 1024;

fn read_prompt(reader: impl Read) -> Result<String> {
    let mut bytes = Vec::new();
    reader.take(MAX_PROMPT + 1).read_to_end(&mut bytes)?;
    decode_prompt(bytes, false)
}

fn decode_prompt(bytes: Vec<u8>, stop_at_newline: bool) -> Result<String> {
    let mut text = String::from_utf8(bytes)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    if stop_at_newline && text.ends_with('\n') {
        text.pop();
        if text.ends_with('\r') {
            text.pop();
        }
    }
    if text.len() as u64 > MAX_PROMPT {
        return Err(Error::Limit("prompt exceeds 1 MiB".into()));
    }
    Ok(text)
}

#[cfg(all(feature = "cpu", feature = "model-qwen35", feature = "text"))]
pub(super) fn prompt(
    value: Option<String>,
    _cancellation: &std::sync::atomic::AtomicBool,
) -> Result<String> {
    match value {
        Some(prompt) => Ok(prompt),
        None => {
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            {
                read_process_input_from(&io::stdin(), _cancellation, false)
                    .map(|text| text.unwrap_or_default())
            }
            #[cfg(windows)]
            {
                read_process_input_from(io::stdin(), _cancellation, false)
                    .map(|text| text.unwrap_or_default())
            }
            #[cfg(not(any(
                windows,
                all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))
            )))]
            {
                read_prompt(io::stdin().lock())
            }
        }
    }
}

pub(super) fn prompt_file(path: &Path) -> Result<String> {
    if !std::fs::metadata(path)?.is_file() {
        return Err(bad("prompt file must be regular"));
    }
    let file = std::fs::File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(bad("prompt file must be regular"));
    }
    read_prompt(file)
}

pub(crate) fn interaction() -> Result<bool> {
    crate::output::reporter().run_interaction()
}

/// Configured and explicitly supplied prompts take precedence over stdin.
/// Dry-run never reads process input; a TTY is not an implicit EOF reader.
pub(super) fn prepare(
    request: &mut Request,
    interactive: bool,
    _cancellation: &std::sync::atomic::AtomicBool,
) -> Result<bool> {
    if request.diagnostics.dry_run || request.task.prompt.is_some() {
        return Ok(false);
    }
    if io::stdin().is_terminal() {
        if !interactive {
            return Err(bad(
                "provide a prompt or --prompt-file when interactive run is disabled",
            ));
        }
        if request.task.teacher_ids.is_some()
            || request.diagnostics.audit_logits_jsonl.is_some()
            || request.diagnostics.audit_layers_jsonl.is_some()
        {
            return Err(Error::Unsupported("interactive run does not repeat teacher/audit diagnostics; provide one explicit prompt".into()));
        }
        return Ok(true);
    }
    #[cfg(windows)]
    let prompt = read_process_input_from(io::stdin(), _cancellation, false)?.unwrap_or_default();
    #[cfg(not(windows))]
    let prompt = read_prompt(io::stdin().lock())?;
    request.task.prompt = Some(prompt);
    request.provenance.insert("task.prompt".into(), Origin::Cli);
    Ok(false)
}

#[cfg(all(
    feature = "acquisition",
    feature = "model-qwen35",
    feature = "text",
    target_os = "linux",
    any(feature = "cpu", feature = "cuda", feature = "hip")
))]
pub(crate) fn confirm_download() -> Result<bool> {
    eprint!("Download and use this exact source? [y/N] ");
    io::stderr().flush()?;
    let line = read_process_line(&std::sync::atomic::AtomicBool::new(false))?;
    Ok(line.is_some_and(|line| matches!(line.trim(), "y" | "Y" | "yes" | "YES")))
}

#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    not(any(
        windows,
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))
    )),
    any(
        feature = "cpu",
        all(
            feature = "cache",
            target_os = "linux",
            any(feature = "cuda", feature = "hip")
        )
    )
))]
fn read_line(reader: &mut impl BufRead) -> Result<Option<String>> {
    let mut line = String::new();
    let count = reader.take(MAX_PROMPT + 2).read_line(&mut line)?;
    if count == 0 {
        return Ok(None);
    }
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
    if line.len() as u64 > MAX_PROMPT {
        return Err(Error::Limit("prompt exceeds 1 MiB".into()));
    }
    Ok(Some(line))
}

/// A small repeated one-shot session, not conversation history. Each
/// request creates fresh model state on the same already prepared owner.
#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    not(any(
        windows,
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))
    )),
    any(
        feature = "cpu",
        all(
            feature = "cache",
            target_os = "linux",
            any(feature = "cuda", feature = "hip")
        )
    )
))]
pub(super) fn session(model: &str, generate: impl FnMut(String) -> Result<()>) -> Result<()> {
    let mut stdin = io::stdin().lock();
    session_loop(model, generate, || read_line(&mut stdin), || false)
}

#[cfg(all(
    any(
        windows,
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))
    ),
    feature = "model-qwen35",
    feature = "text",
    any(
        feature = "cpu",
        all(target_os = "linux", any(feature = "cuda", feature = "hip"))
    )
))]
pub(super) fn session_cancellable(
    model: &str,
    generate: impl FnMut(String) -> Result<()>,
    cancellation: &std::sync::atomic::AtomicBool,
) -> Result<()> {
    session_loop(
        model,
        generate,
        || read_process_line(cancellation),
        || cancellation.load(std::sync::atomic::Ordering::Acquire),
    )
}

#[cfg(all(windows, feature = "cpu", feature = "model-qwen35", feature = "text"))]
fn read_process_line(cancellation: &std::sync::atomic::AtomicBool) -> Result<Option<String>> {
    read_process_input_from(io::stdin(), cancellation, true)
}

#[cfg(windows)]
fn read_process_input_from(
    mut input: impl Read + Send + 'static,
    cancellation: &std::sync::atomic::AtomicBool,
    stop_at_newline: bool,
) -> Result<Option<String>> {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread::{self, JoinHandle},
        time::Duration,
    };

    struct Reader {
        stopping: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }
    impl Drop for Reader {
        fn drop(&mut self) {
            self.stopping.store(true, Ordering::Release);
            if let Some(thread) = self.thread.take() {
                crate::process_host::windows_io::cancel_pending(&thread);
                let _ = thread.join();
            }
        }
    }
    let (reply, result) = mpsc::sync_channel(1);
    let stopping = Arc::new(AtomicBool::new(false));
    let stopped = stopping.clone();
    let _reader = Reader {
        stopping,
        thread: Some(
            thread::Builder::new()
                .name("run stdin".into())
                .spawn(move || {
                    let _ = reply.send(read_windows_input(&mut input, &stopped, stop_at_newline));
                })?,
        ),
    };
    loop {
        if cancellation.load(Ordering::Acquire) {
            // Drop cancels and joins before the command can retire its Service.
            return Err(Error::State(
                "run cancelled while waiting for prompt".into(),
            ));
        }
        match result.recv_timeout(Duration::from_millis(50)) {
            Ok(value) if !cancellation.load(Ordering::Acquire) => return value,
            Ok(_) | Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(Error::State("stdin worker disconnected".into()));
            }
        }
    }
}

#[cfg(windows)]
fn read_windows_input(
    input: &mut impl Read,
    stopping: &std::sync::atomic::AtomicBool,
    stop_at_newline: bool,
) -> Result<Option<String>> {
    use std::sync::atomic::Ordering;
    let limit = (MAX_PROMPT + if stop_at_newline { 2 } else { 1 }) as usize;
    let mut bytes = Vec::new();
    let mut buffer = [0; 4096];
    while bytes.len() < limit {
        if stopping.load(Ordering::Acquire) {
            return Err(Error::State(
                "run cancelled while waiting for prompt".into(),
            ));
        }
        let count = if stop_at_newline {
            1
        } else {
            (limit - bytes.len()).min(buffer.len())
        };
        // Stdin retains Rust's console UTF-16 decoding and process-wide buffer.
        // Never read_line/read_to_string here: they retry Interrupted internally.
        // A line consumes one byte at a time, leaving the next prompt buffered.
        match input.read(&mut buffer[..count]) {
            Ok(0) => break,
            Ok(count) => {
                bytes.extend_from_slice(&buffer[..count]);
                if stop_at_newline && buffer[0] == b'\n' {
                    break;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) if error.kind() == io::ErrorKind::BrokenPipe => break,
            Err(error) => return Err(error.into()),
        }
    }
    if bytes.is_empty() {
        return Ok(None);
    }
    decode_prompt(bytes, stop_at_newline).map(Some)
}

/// Read each available byte without waiting for a partial line's next byte.
/// This also serves download consent, so no buffered stdin bytes are bypassed.
#[cfg(all(
    feature = "acquisition",
    feature = "model-qwen35",
    feature = "text",
    any(target_os = "linux", target_os = "macos"),
    any(
        feature = "cpu",
        all(target_os = "linux", any(feature = "cuda", feature = "hip"))
    )
))]
fn read_process_line(cancellation: &std::sync::atomic::AtomicBool) -> Result<Option<String>> {
    read_process_line_from(&io::stdin(), cancellation)
}

#[cfg(all(
    feature = "acquisition",
    feature = "model-qwen35",
    feature = "text",
    any(target_os = "linux", target_os = "macos"),
    any(
        feature = "cpu",
        all(target_os = "linux", any(feature = "cuda", feature = "hip"))
    )
))]
fn read_process_line_from(
    input: &impl std::os::fd::AsFd,
    cancellation: &std::sync::atomic::AtomicBool,
) -> Result<Option<String>> {
    read_process_input_from(input, cancellation, true)
}

#[cfg(all(
    feature = "acquisition",
    feature = "model-qwen35",
    feature = "text",
    any(target_os = "linux", target_os = "macos"),
    any(
        feature = "cpu",
        all(target_os = "linux", any(feature = "cuda", feature = "hip"))
    )
))]
fn read_process_input_from(
    input: &impl std::os::fd::AsFd,
    cancellation: &std::sync::atomic::AtomicBool,
    stop_at_newline: bool,
) -> Result<Option<String>> {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};
    use std::sync::atomic::Ordering;
    let timeout = Timespec {
        tv_sec: 0,
        tv_nsec: 50_000_000,
    };
    let limit = (MAX_PROMPT + if stop_at_newline { 2 } else { 1 }) as usize;
    let mut bytes = Vec::new();
    let mut buffer = [0; 4096];
    while bytes.len() < limit {
        if cancellation.load(Ordering::Acquire) {
            return Err(Error::State(
                "run cancelled while waiting for prompt".into(),
            ));
        }
        let mut descriptors = [PollFd::new(input, PollFlags::IN)];
        match poll(&mut descriptors, Some(&timeout)) {
            Ok(0) | Err(rustix::io::Errno::INTR) => continue,
            Err(error) => return Err(io::Error::from(error).into()),
            Ok(_) => {}
        }
        let count = if stop_at_newline {
            1
        } else {
            (limit - bytes.len()).min(buffer.len())
        };
        match rustix::io::read(input, &mut buffer[..count]) {
            Ok(0) if bytes.is_empty() => return Ok(None),
            Ok(0) => break,
            Ok(count) => {
                bytes.extend_from_slice(&buffer[..count]);
                if stop_at_newline && buffer[0] == b'\n' {
                    break;
                }
            }
            Err(rustix::io::Errno::INTR | rustix::io::Errno::AGAIN) => continue,
            Err(error) => return Err(io::Error::from(error).into()),
        }
    }
    decode_prompt(bytes, stop_at_newline).map(Some)
}

#[cfg(any(
    all(feature = "cpu", feature = "model-qwen35", feature = "text"),
    all(
        feature = "model-qwen35",
        feature = "cache",
        feature = "text",
        target_os = "linux",
        any(feature = "cuda", feature = "hip")
    )
))]
fn session_loop(
    model: &str,
    mut generate: impl FnMut(String) -> Result<()>,
    mut read: impl FnMut() -> Result<Option<String>>,
    cancelled: impl Fn() -> bool,
) -> Result<()> {
    eprintln!("Independent prompts (no conversation history). /help or /exit.");
    loop {
        eprint!("You › ");
        io::stderr().flush()?;
        let Some(prompt) = read()? else {
            break;
        };
        match prompt.as_str() {
            "/exit" | "/quit" => break,
            "/help" => eprintln!("/help · /model · /new · /exit. Each prompt is independent."),
            "/model" => eprintln!("{model}"),
            "/new" => eprintln!("Each request already starts with fresh state."),
            "" => continue,
            _ => {
                eprint!("Assistant › ");
                io::stderr().flush()?;
                if let Err(error) = generate(prompt) {
                    if cancelled() {
                        return Err(error);
                    }
                    // Per-request errors retain the prepared source.
                    crate::output::fail(crate::output::Failure::core("run", &error));
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(
    test,
    feature = "acquisition",
    feature = "model-qwen35",
    feature = "text",
    any(target_os = "linux", target_os = "macos"),
    any(
        feature = "cpu",
        all(target_os = "linux", any(feature = "cuda", feature = "hip"))
    )
))]
mod tests {
    use super::*;
    use std::{
        os::unix::net::UnixStream,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        time::{Duration, Instant},
    };

    #[test]
    fn full_prompt_preserves_newlines_and_cancels_an_open_partial_pipe() {
        let (input, mut writer) = UnixStream::pair().unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        writer.write_all("λ🦀\r\nsecond\n".as_bytes()).unwrap();
        writer.shutdown(std::net::Shutdown::Write).unwrap();
        assert_eq!(
            read_process_input_from(&input, &cancel, false)
                .unwrap()
                .as_deref(),
            Some("λ🦀\r\nsecond\n")
        );

        let (input, mut writer) = UnixStream::pair().unwrap();
        writer.write_all(b"partial\nwithout eof").unwrap();
        let observed = input.try_clone().unwrap();
        let worker_cancel = Arc::clone(&cancel);
        let (finished, result) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            finished
                .send(read_process_input_from(&input, &worker_cancel, false))
                .unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while rustix::io::ioctl_fionread(&observed).unwrap() != 0 {
            assert!(Instant::now() < deadline, "partial prompt was not consumed");
            std::thread::sleep(Duration::from_millis(1));
        }
        // A complete line still waits for EOF; cancellation releases the reader.
        cancel.store(true, Ordering::Release);
        assert!(
            matches!(result.recv_timeout(Duration::from_secs(2)).unwrap(), Err(Error::State(message)) if message.contains("cancelled"))
        );
        worker.join().unwrap();
    }

    #[test]
    fn interactive_input_preserves_utf8_lines_and_cancels_an_open_partial_line() {
        let (input, mut writer) = UnixStream::pair().unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        writer.write_all("λ🦀\r\n".as_bytes()).unwrap();
        assert_eq!(
            read_process_line_from(&input, &cancel).unwrap().as_deref(),
            Some("λ🦀")
        );
        writer.write_all(b"partial").unwrap();
        let observed = input.try_clone().unwrap();
        let worker_cancel = Arc::clone(&cancel);
        let (finished, result) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            finished
                .send(read_process_line_from(&input, &worker_cancel))
                .unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while rustix::io::ioctl_fionread(&observed).unwrap() != 0 {
            assert!(Instant::now() < deadline, "partial line was not consumed");
            std::thread::sleep(Duration::from_millis(1));
        }
        // The writer remains open: neither newline nor EOF may be needed.
        cancel.store(true, Ordering::Release);
        assert!(
            matches!(result.recv_timeout(Duration::from_secs(2)).unwrap(), Err(Error::State(message)) if message.contains("cancelled"))
        );
        worker.join().unwrap();
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    #[test]
    fn windows_input_preserves_buffered_lines_and_joins_cancelled_pipe() {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut buffered = io::BufReader::new(io::Cursor::new("λ🦀\r\nnext\n".as_bytes()));
        for expected in ["λ🦀", "next"] {
            assert_eq!(
                read_windows_input(&mut buffered, &cancel, true)
                    .unwrap()
                    .as_deref(),
                Some(expected)
            );
        }
        assert_eq!(
            read_process_input_from(io::Cursor::new("λ\r\nnext\n"), &cancel, false)
                .unwrap()
                .as_deref(),
            Some("λ\r\nnext\n")
        );

        for line in [false, true] {
            let (input, _writer) = io::pipe().unwrap();
            let cancel = Arc::new(AtomicBool::new(false));
            let request_cancel = cancel.clone();
            let (finished, result) = mpsc::sync_channel(1);
            let reader = thread::spawn(move || {
                finished
                    .send(read_process_input_from(input, &request_cancel, line))
                    .unwrap();
            });
            // Writer stays open and idle: the read cannot complete on its own.
            thread::sleep(Duration::from_millis(50));
            cancel.store(true, Ordering::Release);
            assert!(
                matches!(result.recv_timeout(Duration::from_secs(2)).unwrap(), Err(Error::State(message)) if message.contains("cancelled"))
            );
            reader.join().unwrap();
        }
    }
}
