//! Real foreground console, independent of the CI/test runner's stdio.
use std::{
    fs::File,
    io,
    os::windows::{io::AsRawHandle, process::CommandExt},
    process::{Child, Command},
    thread,
    time::{Duration, Instant},
};
use windows_sys::Win32::System::{Console::*, Threading::DETACHED_PROCESS};

#[track_caller]
fn check(ok: i32) {
    assert_ne!(ok, 0, "{}", io::Error::last_os_error());
}

pub(super) fn isolated(name: &str, run: impl FnOnce()) {
    const CHILD: &str = "ZG_TEST_ALLOC_CONSOLE";
    if std::env::var_os(CHILD).is_some() {
        // AllocConsole fails if already attached; never detach from or modify a shell.
        check(unsafe { AllocConsole() });
        run();
        return; // The OS discards this console when the worker exits.
    }
    let result = Command::new(std::env::current_exe().unwrap())
        .creation_flags(DETACHED_PROCESS)
        .args(["--exact", name, "--nocapture"])
        .env(CHILD, "1")
        .env_remove("TERM")
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}: {}{}",
        result.status,
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}

pub(super) fn mode(file: &File) -> u32 {
    let mut value = 0;
    check(unsafe { GetConsoleMode(file.as_raw_handle(), &mut value) });
    value
}

struct Tui(Child);
impl Drop for Tui {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) fn quit(mut command: Command) -> ((u32, u32), (u32, u32)) {
    let device = |name| File::options().read(true).write(true).open(name).unwrap();
    let input = device(r"\\.\CONIN$");
    let output = device(r"\\.\CONOUT$");
    let cooked = ENABLE_LINE_INPUT | ENABLE_PROCESSED_INPUT;
    // A default cooked mode wouldn't catch restoration by unconditionally OR'ing bits.
    check(unsafe {
        SetConsoleMode(
            input.as_raw_handle(),
            (mode(&input) | cooked) & !ENABLE_ECHO_INPUT,
        )
    });
    check(unsafe {
        SetConsoleMode(
            output.as_raw_handle(),
            mode(&output) & !ENABLE_VIRTUAL_TERMINAL_PROCESSING,
        )
    });
    let modes = || (mode(&input), mode(&output));
    let before = modes();
    assert_eq!(before.0 & (cooked | ENABLE_ECHO_INPUT), cooked);
    assert_eq!(before.1 & ENABLE_VIRTUAL_TERMINAL_PROCESSING, 0);
    let mut tui = Tui(command
        .env_remove("TERM") // A headless runner may advertise a dumb terminal.
        .stdin(input.try_clone().unwrap())
        .stdout(output.try_clone().unwrap())
        .stderr(output.try_clone().unwrap())
        .spawn()
        .unwrap());

    // Explicit --connect has received the host snapshot before entering raw mode.
    let deadline = Instant::now() + super::LIMIT;
    while mode(&input) & (cooked | ENABLE_ECHO_INPUT) != 0 {
        assert_eq!(
            tui.0.try_wait().unwrap(),
            None,
            "TUI exited before raw mode"
        );
        assert!(Instant::now() < deadline, "TUI never entered raw mode");
        thread::sleep(Duration::from_millis(5));
    }
    key(&input, b'q');
    let deadline = Instant::now() + super::LIMIT;
    loop {
        if let Some(status) = tui.0.try_wait().unwrap() {
            assert!(status.success(), "TUI quit: {status}");
            break;
        }
        assert!(Instant::now() < deadline, "TUI did not exit on q");
        thread::sleep(Duration::from_millis(5));
    }
    (before, modes())
}

pub(super) fn key(input: &File, value: u8) {
    let keys = [1, 0].map(|down| INPUT_RECORD {
        EventType: KEY_EVENT as u16,
        Event: INPUT_RECORD_0 {
            KeyEvent: KEY_EVENT_RECORD {
                bKeyDown: down,
                wRepeatCount: 1,
                wVirtualKeyCode: u16::from(value.to_ascii_uppercase()),
                uChar: KEY_EVENT_RECORD_0 {
                    UnicodeChar: u16::from(value),
                },
                ..Default::default()
            },
        },
    });
    let mut written = 0;
    check(unsafe {
        WriteConsoleInputW(
            input.as_raw_handle(),
            keys.as_ptr(),
            keys.len() as u32,
            &mut written,
        )
    });
    assert_eq!(written as usize, keys.len());
}
