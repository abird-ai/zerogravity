//! Terminal state belongs to the foreground client, including failed setup.
use crossterm::{
    cursor::Show,
    event::{DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, enable_raw_mode},
};
use ratatui::{DefaultTerminal, Terminal, backend::CrosstermBackend};
use std::io::{self, stdout};
use zerogravity::Result;

pub(super) struct Session {
    pub terminal: DefaultTerminal,
    state: State,
}

impl Session {
    pub fn enter(mouse: bool) -> Result<Self> {
        #[cfg(windows)]
        let modes = [
            ConsoleMode::capture(r"\\.\CONIN$")?,
            ConsoleMode::capture(r"\\.\CONOUT$")?,
        ];
        enable_raw_mode()?;
        let mut state = State {
            active: true,
            mouse: false,
            #[cfg(windows)]
            modes,
        };
        execute!(stdout(), EnterAlternateScreen, EnableBracketedPaste)?;
        state.set_mouse(mouse)?;
        Ok(Self {
            terminal: Terminal::new(CrosstermBackend::new(stdout()))?,
            state,
        })
    }
    pub fn mouse(&self) -> bool {
        self.state.mouse
    }
    pub fn set_mouse(&mut self, enabled: bool) -> Result<()> {
        Ok(self.state.set_mouse(enabled)?)
    }
    pub fn restore(self) -> Result<()> {
        let Self {
            terminal,
            mut state,
        } = self;
        drop(terminal); // Ratatui may show the cursor in Drop.
        Ok(state.restore()?)
    }
}

struct State {
    active: bool,
    mouse: bool,
    #[cfg(windows)]
    modes: [ConsoleMode; 2],
}

impl State {
    fn set_mouse(&mut self, enabled: bool) -> io::Result<()> {
        if enabled != self.mouse {
            if enabled {
                self.mouse = true; // also unwind a partially applied enable
                execute!(stdout(), EnableMouseCapture)?;
            } else {
                execute!(stdout(), DisableMouseCapture)?;
                self.mouse = false;
            }
        }
        Ok(())
    }
    fn restore(&mut self) -> io::Result<()> {
        let capture = self.set_mouse(false);
        let screen = execute!(stdout(), DisableBracketedPaste, LeaveAlternateScreen, Show);
        #[cfg(windows)]
        let raw = self.modes[0].restore().and(self.modes[1].restore());
        #[cfg(not(windows))]
        let raw = crossterm::terminal::disable_raw_mode();
        capture.and(screen).and(raw)?;
        self.active = false;
        Ok(())
    }
}
impl Drop for State {
    fn drop(&mut self) {
        if self.active {
            let _ = self.restore();
        }
    }
}

// Crossterm enables VT output and restores a cooked input mode on Windows,
// not the caller's actual modes. Hold the original console buffers across the
// alternate screen and restore them after the last presentation command.
#[cfg(windows)]
struct ConsoleMode {
    buffer: std::fs::File,
    flags: u32,
}
#[cfg(windows)]
impl ConsoleMode {
    fn capture(name: &str) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Console::GetConsoleMode;
        let buffer = std::fs::File::options().read(true).write(true).open(name)?;
        let mut flags = 0;
        // SAFETY: held console buffer and valid output storage.
        if unsafe { GetConsoleMode(buffer.as_raw_handle(), &mut flags) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { buffer, flags })
    }
    fn restore(&self) -> io::Result<()> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Console::SetConsoleMode;
        // SAFETY: flags captured from this same live console buffer.
        if unsafe { SetConsoleMode(self.buffer.as_raw_handle(), self.flags) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

pub(super) use crate::control_host::Stop;
