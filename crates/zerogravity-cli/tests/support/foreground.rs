//! Send foreground cancellation to just the child under test, with stdin still open.
#[path = "cli_binary.rs"]
mod cli_binary;

use std::{
    process::{Child, Command},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub(super) fn command() -> Command {
    let mut command = cli_binary::command();
    command.env("PYTHONDONTWRITEBYTECODE", "1");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        use windows_sys::Win32::System::{
            Console::{AllocConsole, GetConsoleProcessList},
            Threading::CREATE_NEW_PROCESS_GROUP,
        };
        // A redirected test runner need not already share a console. Scope
        // every generated CTRL_BREAK to the intended child group, never 0.
        static CONSOLE: std::sync::Once = std::sync::Once::new();
        CONSOLE.call_once(|| unsafe {
            let mut pid = 0;
            if GetConsoleProcessList(&mut pid, 1) == 0 {
                assert_ne!(AllocConsole(), 0, "{}", std::io::Error::last_os_error());
            }
        });
        command.creation_flags(CREATE_NEW_PROCESS_GROUP);
    }
    command
}

// A leaked inherited pipe writer must fail the test, not hang its stdout join.
pub(super) fn join_reader(reader: JoinHandle<()>, deadline: Instant) -> Result<(), &'static str> {
    while !reader.is_finished() {
        if Instant::now() >= deadline {
            return Err("child stdout reader never reached EOF");
        }
        thread::sleep(Duration::from_millis(5));
    }
    reader.join().map_err(|_| "child stdout reader panicked")
}

pub(super) fn interrupt(child: &mut Child) {
    assert!(
        child.try_wait().unwrap().is_none(),
        "child exited before signal"
    );
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Console::{CTRL_BREAK_EVENT, GenerateConsoleCtrlEvent};
        // SAFETY: this child is the leader of its own console process group.
        assert_ne!(
            unsafe { GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, child.id()) },
            0,
            "{}",
            std::io::Error::last_os_error()
        );
    }
    #[cfg(unix)]
    assert!(
        Command::new("python3")
            .args([
                "-B",
                "-c",
                "import os,signal,sys; os.kill(int(sys.argv[1]),signal.SIGTERM)",
                &child.id().to_string(),
            ])
            .status()
            .unwrap()
            .success()
    );
}
