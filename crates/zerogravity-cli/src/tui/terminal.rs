//! Terminal state is scoped to the foreground client, even on error or
//! unwind. Crossterm handles input; process signals request exit.
use crossterm::{
    cursor::Show,
    event::{DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{DefaultTerminal, Terminal, backend::CrosstermBackend};
use std::io::{self, stdout};
use zerogravity::Result;

pub(super) struct Session {
    pub terminal: DefaultTerminal,
    active: bool,
    mouse: bool,
}
impl Session {
    pub fn enter(mouse: bool) -> Result<Self> {
        enable_raw_mode()?;
        if let Err(error) = execute!(stdout(), EnterAlternateScreen, EnableBracketedPaste) {
            let _ = restore(false);
            return Err(error.into());
        }
        if mouse && let Err(error) = execute!(stdout(), EnableMouseCapture) {
            let _ = restore(true);
            return Err(error.into());
        }
        let terminal = match Terminal::new(CrosstermBackend::new(stdout())) {
            Ok(terminal) => terminal,
            Err(error) => {
                let _ = restore(mouse);
                return Err(error.into());
            }
        };
        Ok(Self {
            terminal,
            active: true,
            mouse,
        })
    }
    pub fn mouse(&self) -> bool {
        self.mouse
    }
    pub fn set_mouse(&mut self, enabled: bool) -> Result<()> {
        if enabled != self.mouse {
            if enabled {
                execute!(stdout(), EnableMouseCapture)?;
            } else {
                execute!(stdout(), DisableMouseCapture)?;
            }
            self.mouse = enabled;
        }
        Ok(())
    }
    pub fn restore(&mut self) -> Result<()> {
        restore(self.mouse)?;
        self.active = false;
        Ok(())
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        if self.active {
            let _ = restore(self.mouse);
        }
    }
}
fn restore(mouse: bool) -> io::Result<()> {
    // Windows mouse capture saves the console input mode *after* entering raw mode.
    let capture = if mouse {
        execute!(stdout(), DisableMouseCapture)
    } else {
        Ok(())
    };
    let screen = execute!(stdout(), DisableBracketedPaste, LeaveAlternateScreen, Show);
    let raw = disable_raw_mode();
    capture.and(screen).and(raw)
}

pub(super) use crate::control_host::Stop;
