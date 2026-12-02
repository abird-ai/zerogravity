//! Live transfer presentation. Checkpoints and acquisition receipts are not controls.
use super::{App, view::View};
use zerogravity::control::{DownloadPhase, DownloadStatus};

/// Only identity and command eligibility belong to a rendered control binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Selection {
    pub id: u64,
    pub phase: DownloadPhase,
    pub status: DownloadStatus,
    pub cancel_requested: bool,
}

impl App {
    pub(super) fn download_selection(&self) -> Option<Selection> {
        if self.navigation.view() != View::Downloads {
            return None;
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if self.permissions.attached {
            return self.snapshot.remote_download().map(|d| Selection {
                id: d.reference.id,
                phase: d.phase,
                status: d.status,
                cancel_requested: d.cancel_requested,
            });
        }
        #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
        {
            self.snapshot.download().map(|d| Selection {
                id: d.id,
                phase: d.phase,
                status: d.status,
                cancel_requested: d.cancel_requested,
            })
        }
        #[cfg(not(all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))))]
        None
    }

    pub(super) fn download_pending(&self) -> bool {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        {
            self.observer
                .as_ref()
                .is_some_and(|observer| observer.download_pending())
        }
        #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
        {
            false
        }
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub(super) fn control_host_download(&mut self, command: zerogravity::control::DownloadCommand) {
        if let Some(reason) = super::controls::Scope::capture(self).download(command) {
            self.notice = Some(reason.into());
            return;
        }
        let (Some(row), Some(observer)) = (self.snapshot.remote_download(), &mut self.observer)
        else {
            return;
        };
        // Address the row on screen, not whatever occupies the host slot later.
        self.notice = Some(match observer.control_download(row.reference, command) {
            Ok(()) => format!(
                "{command:?} queued for download #{}; awaiting host acknowledgement",
                row.reference.id
            ),
            Err(error) => error.to_string(),
        });
    }
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(super) fn render(
    rows: &mut Vec<ratatui::text::Line<'static>>,
    app: &App,
    theme: super::theme::Theme,
) {
    use super::view::{label, text};
    rows.push(label("Original host download", theme));
    if app.permissions.stage_acquisition() {
        rows.push(text(
            "d · Stage a host acquisition. Nothing transfers until you confirm.",
        ));
    }
    if !app.permissions.download_observation {
        rows.push(text(
            "Live download observation is unavailable on this connection.",
        ));
        return;
    }
    if let Some(warning) = app.snapshot.download_warning() {
        rows.push(text(warning));
        return;
    }
    let Some(d) = app.snapshot.remote_download() else {
        rows.push(text("The host reports no current or previous download."));
        return;
    };
    rows.push(text(format!(
        "Download #{} · Service {}",
        d.reference.id, d.reference.service_id
    )));
    rows.push(text(format!(
        "Status: {:?} · phase: {:?}",
        d.status, d.phase
    )));
    rows.push(text(if let Some(source) = &d.source {
        format!(
            "Source: {}:{}@{}",
            source.provider, source.repository, source.revision
        )
    } else {
        "Source: (not reported)".into()
    }));
    rows.push(text(format!(
        "Files: {} / {}",
        d.completed_files, d.selected_files
    )));
    rows.push(text(format!(
        "File: {}{}",
        d.path.as_deref().unwrap_or("(not reported)"),
        if d.file_complete { " · complete" } else { "" }
    )));
    for (label, bytes, expected, maximum) in [
        (
            "File bytes",
            d.file_bytes,
            d.file_expected_bytes,
            d.file_maximum_bytes,
        ),
        (
            "Total bytes",
            d.total_bytes,
            d.total_expected_bytes,
            d.total_maximum_bytes,
        ),
    ] {
        rows.push(text(match expected {
            Some(total) => format!("{label}: {bytes} / {total}"),
            None => format!("{label}: {bytes} · total unknown (max {maximum})"),
        }));
    }
    rows.push(text(format!(
        "Cached: {} bytes · resumed: {} bytes",
        d.cached_bytes, d.resumed_bytes
    )));
    rows.push(text(format!(
        "Last observed checkpoint: {} bytes",
        d.checkpoint_bytes
    )));
    if d.status == DownloadStatus::Running
        && !d.cancel_requested
        && let Some(rate) = d.logical_bytes_per_second.filter(|r| *r != 0)
    {
        rows.push(text(format!("Accepted: {rate} bytes/s")));
        if let Some(total) = d.total_expected_bytes {
            rows.push(text(format!(
                "Approximate transfer ETA: {}s (not publication)",
                total.saturating_sub(d.total_bytes).div_ceil(rate)
            )));
        }
    }
    if let Some(snapshot) = &d.snapshot {
        rows.push(text(format!("Snapshot: {snapshot}")));
    }
    if d.cancel_requested && !d.status.terminal() {
        rows.push(text(
            "Cancellation requested; awaiting original host outcome.",
        ));
    } else if d.status == DownloadStatus::DurabilityUnknown {
        rows.push(text(
            "Publication durability unknown; inspect before retrying.",
        ));
    }
    if !d.status.terminal() && !app.permissions.control_download {
        rows.push(text(
            "Read-only: this connection cannot control the download.",
        ));
    }
}
