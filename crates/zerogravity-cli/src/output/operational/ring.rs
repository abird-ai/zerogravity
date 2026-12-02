//! Frontend task/download formatting over the Service-owned native history.
use super as operational;
#[cfg(any(feature = "tui", feature = "web"))]
use std::collections::VecDeque;
use zerogravity::control::ControlEvent;
#[cfg(all(test, feature = "tui"))]
pub(crate) use zerogravity::operational::CAPACITY;
pub(crate) use zerogravity::operational::{Component, Entry, Level};
#[cfg(any(feature = "tui", feature = "web"))]
use zerogravity::runtime::text::FailureDetails;
pub(crate) struct Ring {
    log: zerogravity::operational::Log,
    attached: bool,
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos")
    ))]
    download: Option<(
        u64,
        zerogravity::control::DownloadPhase,
        zerogravity::control::DownloadStatus,
        bool,
    )>,
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos")
    ))]
    download_sample: Option<(std::time::Instant, u64)>,
}

impl Ring {
    #[cfg(any(feature = "tui", feature = "web", feature = "serve"))]
    pub fn with_log(log: zerogravity::operational::Log) -> Self {
        Self {
            log,
            attached: true,
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            ))]
            download: None,
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            ))]
            download_sample: None,
        }
    }
    fn append(&mut self, entry: Entry) {
        self.log.append(entry);
    }
    fn push(
        &mut self,
        level: Level,
        component: Component,
        correlation: String,
        message: impl Into<String>,
    ) {
        self.append(Entry::new(level, component, correlation, message));
    }

    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn start(&mut self, id: u64, title: &str, correlation: String) {
        self.push(
            Level::Info,
            Component::Action,
            format!("action #{id} · {correlation}"),
            format!("{title} started"),
        );
    }

    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn task(
        &mut self,
        task: &crate::control_host::progress::Task,
        terminal: Option<(bool, Option<FailureDetails>, Vec<String>)>,
    ) {
        let mut message = match terminal.as_ref() {
            Some((true, _, _)) => format!("{} completed", task.action.title),
            Some(_) => format!("{} returned error", task.action.title),
            None => task.action.title.to_owned(),
        };
        if let Some(requested) = &task.requested {
            message.push_str(&format!(
                " · requested {}",
                operational::bounded_message(requested)
            ));
        }
        if let Some(resolved) = &task.progress.resolved {
            message.push_str(&format!(
                " · selected {}",
                operational::bounded_message(resolved)
            ));
        }
        #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
        if let Some(v) = task.progress.verification {
            message.push_str(&format!(
                " · hashed {}/{} bytes · verified {}/{} files",
                v.bytes_read, v.total_bytes, v.files_verified, v.total_files
            ));
        }
        let (success, details, causes) = terminal.unwrap_or((true, None, Vec::new()));
        let mut entry = Entry::new(
            if success { Level::Info } else { Level::Error },
            Component::Action,
            format!("action #{} · {}", task.action.id, task.correlation()),
            message,
        );
        entry.stage = Some(task.progress.stage.label().into());
        entry.elapsed_ms = Some(task.started.elapsed().as_millis().min(u64::MAX as u128) as u64);
        entry.details = details;
        entry.causes = causes;
        self.append(entry);
    }

    #[cfg(all(test, feature = "tui"))]
    pub fn finish(&mut self, id: u64, title: &str, success: bool, details: Option<FailureDetails>) {
        let mut entry = Entry::new(
            if success { Level::Info } else { Level::Error },
            Component::Action,
            format!("action #{id}"),
            format!(
                "{title} {}",
                if success {
                    "completed"
                } else {
                    "returned error"
                }
            ),
        );
        entry.details = details;
        self.append(entry);
    }
    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn cancel(&mut self, id: u64) {
        self.push(
            Level::Info,
            Component::Action,
            format!("action #{id}"),
            "Cancellation requested",
        );
    }
    pub fn gap(&mut self, missed: u64) {
        self.push(
            Level::Warning,
            Component::Control,
            "events".into(),
            format!("Missed {missed} transient notifications; resnapshot requested"),
        );
    }
    #[cfg(feature = "serve")]
    pub fn drain(&mut self, events: &mut zerogravity::control::ControlEvents<'_>) {
        use zerogravity::control::ControlPoll;
        for _ in 0..64 {
            match events.poll(std::time::Duration::ZERO) {
                ControlPoll::Event(event) => self.event(event),
                ControlPoll::Resync { missed } => self.gap(missed),
                ControlPoll::Pending => break,
            }
        }
    }

    pub fn event(&mut self, event: ControlEvent) {
        // Service captures the original publication; UI cursors only invalidate views.
        if !self.attached {
            self.log.event(event);
        }
    }
    #[cfg(all(
        any(feature = "tui", feature = "web"),
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub fn observe_download(&mut self, row: Option<&zerogravity::control::DownloadSummary>) {
        use zerogravity::control::DownloadStatus;
        let current = row.map(|row| (row.id, row.phase, row.status, row.cancel_requested));
        let changed = current != self.download;
        if !changed
            && !row.is_some_and(|row| {
                self.download_sample.is_none_or(|(time, bytes)| {
                    time.elapsed() >= std::time::Duration::from_secs(1) && bytes != row.total_bytes
                })
            })
        {
            return;
        }
        self.download = current;
        if let Some((id, phase, status, cancel)) = current {
            let row = row.expect("observed download");
            self.download_sample = Some((std::time::Instant::now(), row.total_bytes));
            self.push(
                match status {
                    DownloadStatus::Failed => Level::Error,
                    DownloadStatus::DurabilityUnknown => Level::Warning,
                    _ => Level::Info,
                },
                Component::Download,
                format!("operation {id}"),
                format!(
                    "{phase:?} · {status:?} · {} bytes · {}/{} files{}{}",
                    row.total_bytes,
                    row.completed_files,
                    row.selected_files,
                    row.total_expected_bytes
                        .map_or_else(String::new, |n| format!(" · expected {n} bytes")),
                    if cancel {
                        " · cancellation requested"
                    } else {
                        ""
                    },
                ),
            );
        }
    }

    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn revision(&self) -> u64 {
        self.log.revision()
    }
    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn entries(&self) -> VecDeque<Entry> {
        self.log.snapshot().into_entries()
    }
    #[cfg(any(feature = "tui", feature = "web"))]
    pub fn dropped(&self) -> u64 {
        self.log.dropped()
    }
}

impl Default for Ring {
    fn default() -> Self {
        Self {
            log: operational::service_log(),
            attached: false,
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            ))]
            download: None,
            #[cfg(all(
                any(feature = "tui", feature = "web"),
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            ))]
            download_sample: None,
        }
    }
}
