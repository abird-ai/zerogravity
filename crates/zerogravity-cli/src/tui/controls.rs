//! Visible native actions. Bind to observed identities, not coordinates or
//! simulated keystrokes. The original App handlers remain the effect owners.
use super::host::{Listener, Permissions};
use super::view::DownloadAction;
use super::{
    App,
    library::{Key, Kind, Shelf},
    settings::Snapshot,
    view::{Action, LibraryAction, LogAction, SettingsAction, View},
    work::Owner,
};
use crate::control_host::{ActionSummary, Target};
use std::rc::Rc;
use zerogravity::diagnostics::RuntimePhase;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Command {
    Load,
    Run,
    Unload,
    Start,
    Stop,
    Cancel,
    Library(LibraryAction),
    Download(DownloadAction),
    Settings(SettingsAction),
    Logs(LogAction),
    Details,
    LogDetails(u64),
    FollowOutput,
    OpenWeb,
    Appearance,
    Refresh,
    Quit,
}
impl Command {
    pub fn action(self) -> Action {
        match self {
            Self::Load => Action::Load,
            Self::Run => Action::Run,
            Self::Unload => Action::Unload,
            Self::Start => Action::Start,
            Self::Stop => Action::Stop,
            Self::Cancel => Action::Cancel,
            Self::Library(action) => Action::Library(action),
            Self::Download(action) => Action::Download(action),
            Self::Settings(action) => Action::Settings(action),
            Self::Logs(action) => Action::Logs(action),
            Self::Details => Action::ShowDetails,
            Self::LogDetails(id) => Action::ShowLog(Some(id)),
            Self::FollowOutput => Action::FollowOutput,
            Self::OpenWeb => Action::OpenWeb,
            Self::Appearance => Action::Appearance,
            Self::Refresh => Action::Refresh,
            Self::Quit => Action::Quit,
        }
    }
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
#[derive(Debug, PartialEq, Eq)]
struct ProfileFacts {
    observed: zerogravity::client::OperationId,
    valid: bool,
    removable: bool,
    run_refusal: Option<&'static str>,
    editable: bool,
    explicit: bool,
}

/// One small binding per rendered action surface. No counter/progress
/// snapshots or large text copies. ConfigFile snapshots share their bytes.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Scope {
    view: View,
    service_id: Option<u64>,
    connected: bool,
    permissions: Permissions,
    selection: Option<Key>,
    search_source: Option<super::view::SourceTarget>,
    source_refusal: Option<&'static str>,
    shelf: Shelf,
    owner: Option<Owner>,
    editor: Option<Snapshot>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    host_profile: Option<ProfileFacts>,
    active_document: Target,
    configuration_revision: u64,
    cold_revision: u64,
    cold_ready: bool,
    inventory_page: (bool, bool),
    phase: RuntimePhase,
    listener: Listener,
    download_pending: bool,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    acquisition_result: bool,
    download: Option<super::downloads::Selection>,
    active: Option<ActionSummary>,
    native_busy: bool,
    offline: bool,
    valid_document: bool,
    explicit_value: bool,
    raw: bool,
    follow_logs: bool,
    log: Option<u64>,
    follow_output: bool,
    has_response: bool,
}
impl Scope {
    pub fn capture(app: &App) -> Self {
        let view = app.navigation.view();
        let kind = match view {
            View::Models => Some(Kind::Models),
            View::Devices => Some(Kind::Devices),
            View::Profiles => Some(Kind::Profiles),
            View::Config => Some(Kind::Config),
            _ => None,
        };
        let selection =
            kind.and_then(|kind| app.library.rows(kind).selected().map(|row| row.key.clone()));
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        let (cold_revision, cold_ready, inventory_page) = if app.permissions.attached {
            (
                app.library.remote_revision(),
                kind.is_some_and(|kind| app.library.remote_ready(kind)),
                if kind == Some(Kind::Profiles) {
                    app.library.profile_page()
                } else {
                    app.library.remote_page()
                },
            )
        } else {
            (0, true, (false, false))
        };
        #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
        let (cold_revision, cold_ready, inventory_page) = (0, true, (false, false));
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        let host_profile = app
            .library
            .host_profile()
            .filter(|_| view == View::Config)
            .map(|doc| {
                let row = match &selection {
                    Some(Key::Setting(key)) => doc.rows.iter().find(|row| &row.key == key),
                    _ => None,
                };
                ProfileFacts {
                    observed: doc.observed,
                    valid: doc.valid,
                    run_refusal: app.profile_run().err(),
                    removable: doc.exists
                        && doc.name != "default"
                        && app
                            .library
                            .host_profile_active()
                            .is_some_and(|active| active != doc.name),
                    editable: row.is_some_and(|row| row.editable),
                    explicit: row.is_some_and(|row| row.explicit),
                }
            });
        let document = app.document.snapshot();
        let editor = if view == View::Config {
            app.library.snapshot()
        } else {
            None
        };
        let explicit_value = match &selection {
            Some(Key::Setting(key)) => app.library.value(key).is_some(),
            _ => false,
        };
        Self {
            view,
            service_id: app.snapshot.service_id(),
            connected: app.connected,
            permissions: app.permissions,
            source_refusal: match &selection {
                Some(Key::Snapshot(digest)) => app.library.source_refusal(digest),
                _ => None,
            },
            selection,
            search_source: app.source_target(),
            shelf: app.library.shelf,
            owner: app.selected.clone(),
            editor,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            host_profile,
            active_document: document.target,
            configuration_revision: app.document.configuration_revision(),
            cold_revision,
            cold_ready,
            inventory_page,
            phase: app.snapshot.status().phase,
            listener: app.snapshot.listener(),
            download: app.download_selection(),
            download_pending: app.download_pending(),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            acquisition_result: !app.acquisition.result.is_empty(),
            active: app.active.clone(),
            native_busy: app.job.is_some(),
            offline: document.offline,
            valid_document: app.library.observed().is_some_and(|o| o.warning.is_none()),
            explicit_value,
            raw: app.library.raw,
            follow_logs: app.logs.following(),
            log: app.logs.selected,
            follow_output: app.navigation.following_output(),
            has_response: app.response.is_some(),
        }
    }
    fn busy(&self) -> Option<&'static str> {
        (self.active.is_some() || self.native_busy).then_some("Action in progress")
    }
    fn load(&self) -> Option<&'static str> {
        self.busy()
            .or((self.phase != RuntimePhase::Empty).then_some("Retire current route set first"))
    }
    fn run(&self) -> Option<&'static str> {
        self.busy()
            .or((self.owner.is_none() && self.phase != RuntimePhase::Empty)
                .then_some("No ready model"))
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn host_settings(&self, action: SettingsAction) -> Option<&'static str> {
        use SettingsAction as S;
        if !self.permissions.profiles || !self.connected {
            return Some("Host profiles unavailable in attached TUI");
        }
        if let Some(busy) = self.busy() {
            return Some(busy);
        }
        match self.view {
            View::Profiles if self.cold_ready => match action {
                S::Create => None,
                S::Open if matches!(self.selection, Some(Key::Profile(_))) => None,
                _ => Some("Choose an observed host profile"),
            },
            View::Config => {
                let Some(doc) = &self.host_profile else {
                    return Some("Open a host profile first");
                };
                if Some(doc.observed.service_id()) != self.service_id {
                    return Some("Host document observation changed; reopen the profile");
                }
                match action {
                    S::Open | S::Choose | S::Unset if !doc.editable || !doc.valid => {
                        Some("Host setting is read-only")
                    }
                    S::RunOnce => doc.run_refusal,
                    S::Unset if !doc.explicit => Some("Inherited or unset"),
                    S::Remove if !doc.removable => Some("Active/default/missing profile"),
                    S::Copy if !doc.valid => Some("Invalid host document"),
                    S::Open | S::Choose | S::Unset | S::Copy | S::Remove | S::Validate => None,
                    _ => Some("Unavailable through attached TUI"),
                }
            }
            _ => Some("Host profiles not observed"),
        }
    }
    fn host_acquisition(&self) -> bool {
        if !self.permissions.attached || !self.permissions.stage_acquisition() {
            return false;
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if self.view == View::Models && self.shelf == Shelf::Catalog {
            return self.cold_ready
                && self
                    .selection
                    .as_ref()
                    .is_some_and(Key::can_seed_acquisition);
        }
        self.view == View::Downloads
    }
    fn repository_download(&self, needs_listing: bool) -> Option<&'static str> {
        let key = self.selection.as_ref()?;
        if key.download_source().is_none_or(|(_, held)| held) {
            return Some("Unavailable or on payload hold");
        }
        if !self.permissions.attached {
            return self.pull();
        }
        self.busy()
            .or(self.offline.then_some("Offline mode"))
            .or((!self.cold_ready || !self.connected).then_some("Refresh host observation"))
            .or((!self.permissions.stage_acquisition())
                .then_some("Acquisition unavailable on host"))
            .or(((needs_listing || key.offered_catalog().is_none())
                && !self.permissions.repository)
                .then_some("Host repository inspection unavailable"))
    }
    fn pull(&self) -> Option<&'static str> {
        self.busy()
            .or((!cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            )))
            .then_some("Acquisition not compiled"))
            .or(self.offline.then_some("Offline mode"))
    }
    fn file(&self) -> Option<&'static str> {
        self.busy()
            .or(self.editor.is_none().then_some("Observe document first"))
    }
    fn valid_file(&self) -> Option<&'static str> {
        self.file()
            .or((!self.valid_document).then_some("Invalid document"))
    }
    pub fn download(&self, action: DownloadAction) -> Option<&'static str> {
        use zerogravity::control::DownloadStatus;
        if self.permissions.attached && (!self.connected || !self.permissions.control_download) {
            return Some("Host download control unavailable");
        }
        if self.download_pending {
            return Some("Waiting for the host transfer observation");
        }
        let Some(row) = self.download else {
            return Some("No active transfer");
        };
        if row.status.terminal() {
            return Some("Transfer finished");
        }
        if row.cancel_requested {
            return Some("Cancellation requested");
        }
        match action {
            DownloadAction::Pause
                if row.phase == zerogravity::control::DownloadPhase::Publishing =>
            {
                Some("Publishing")
            }
            DownloadAction::Pause if row.status != DownloadStatus::Running => Some("Not running"),
            DownloadAction::Resume
                if !matches!(
                    row.status,
                    DownloadStatus::Paused | DownloadStatus::PauseRequested
                ) =>
            {
                Some("Not paused")
            }
            _ => None,
        }
    }

    /// Hints are based on the same observed state as the existing handlers.
    /// They are not an admission decision; original requests revalidate.
    pub fn buttons(&self) -> Vec<Button> {
        use Command as C;
        use LibraryAction as L;
        use LogAction as G;
        use SettingsAction as S;
        let mut out = Vec::new();
        let mut add = |command, label, key, disabled| {
            out.push(Button {
                command,
                label,
                key,
                disabled,
            })
        };
        let selected = self.selection.is_some();
        let choose_owner = self.owner.is_none().then_some("No ready registration");
        let select_row = (!selected).then_some("Select a row");
        match self.view {
            View::Home => {
                add(
                    C::Run,
                    if self.permissions.attached && self.owner.is_none() {
                        "Run configured"
                    } else {
                        "Run"
                    },
                    "Enter",
                    self.run(),
                );
                add(
                    C::Load,
                    if self.permissions.attached {
                        "Load configured"
                    } else {
                        "Load"
                    },
                    "l",
                    self.load(),
                );
            }
            View::Running => {
                if self.owner.is_some() {
                    add(C::Run, "Run", "p", self.run());
                    add(C::Unload, "Unload", "u", self.busy().or(choose_owner));
                    add(C::Details, "Performance details", "D", None);
                } else if self.phase == RuntimePhase::Empty {
                    add(C::Load, "Load", "l", self.load());
                }
            }
            View::Serve => {
                let blocked = self
                    .busy()
                    .or((!self.connected).then_some("Listener observation unavailable"));
                match self.listener {
                    Listener::Listening(_) | Listener::Finished(_) => {
                        add(C::Stop, "Stop", "t", blocked)
                    }
                    Listener::Idle => {
                        add(C::Start, "Start", "s", blocked.or(choose_owner));
                        if self.owner.is_none() {
                            add(C::Load, "Load", "l", self.load());
                        }
                    }
                    Listener::Transitioning | Listener::Unavailable => {}
                }
            }
            View::Models
                if self.shelf == Shelf::Catalog
                    && matches!(self.selection, Some(Key::Repository { .. })) =>
            {
                let offered = self.permissions.attached
                    && self
                        .selection
                        .as_ref()
                        .and_then(Key::offered_catalog)
                        .is_some();
                add(
                    C::Library(L::Pull),
                    if offered {
                        "Download original (host catalog)…"
                    } else {
                        "Download original…"
                    },
                    "d",
                    self.repository_download(false),
                );
                if offered {
                    add(
                        C::Library(L::OriginalFiles),
                        "Choose original from repository…",
                        "O",
                        self.repository_download(true),
                    );
                }
                add(
                    C::Library(L::ChooseGguf),
                    "Choose GGUF download…",
                    "g",
                    self.repository_download(true),
                );
                add(
                    C::Library(L::OpenSource),
                    "Inspect files online",
                    "o",
                    if self.permissions.attached {
                        self.busy()
                    } else {
                        self.pull()
                    },
                );
                add(C::Details, "Details", "D", None);
            }
            View::Models if self.permissions.attached && self.shelf == Shelf::Catalog => {
                match &self.selection {
                    Some(Key::Source { .. }) => {
                        add(C::Library(L::OpenSource), "Browse source", "o", self.busy());
                    }
                    Some(Key::Repository { .. }) => add(
                        C::Library(L::OpenSource),
                        "Inspect files online",
                        "o",
                        self.busy(),
                    ),
                    Some(Key::SourceManager) => add(
                        C::Library(L::OpenSource),
                        "Edit host sources…",
                        "o",
                        self.busy(),
                    ),
                    Some(Key::DiscoverBack | Key::DiscoverMore) => {
                        add(C::Library(L::OpenSource), "Open", "o", self.busy())
                    }
                    _ => {}
                }
                if self.host_acquisition() {
                    add(
                        C::Library(L::Pull),
                        if matches!(self.selection, Some(Key::ModelFile { .. })) {
                            "Review model download…"
                        } else {
                            "Stage host acquisition…"
                        },
                        "d",
                        self.busy(),
                    );
                }
                if selected {
                    add(C::Details, "Details", "D", None);
                }
            }
            View::Models if self.permissions.attached && self.shelf == Shelf::Partial => {
                if selected {
                    add(C::Details, "Details", "D", None);
                }
            }
            View::Models => match &self.selection {
                Some(Key::Snapshot(_)) => {
                    let load = self.load().or(self.source_refusal);
                    add(C::Library(L::Load(false)), "Load", "l", load);
                    add(C::Library(L::Run), "Run", "p", load);
                    add(C::Details, "Details", "D", None);
                    add(C::Library(L::Inspect), "Inspect manifest", "i", self.busy());
                    add(C::Library(L::Verify), "Verify payloads", "v", self.busy());
                    add(C::Library(L::Alias), "Alias", "a", self.busy());
                    add(
                        C::Library(L::Load(true)),
                        "Load for Serve",
                        "Alt-s",
                        load.or((!cfg!(feature = "serve")).then_some("Serving not compiled")),
                    );
                    add(
                        C::Library(L::Reclaim(false)),
                        "Removal preview",
                        "X",
                        self.busy(),
                    );
                    add(C::Library(L::Reclaim(true)), "Remove", "x", self.busy());
                    add(C::Library(L::Execution), "Execution…", "e", self.busy());
                }
                Some(Key::Source { .. })
                | Some(Key::DiscoverBack)
                | Some(Key::DiscoverMore)
                | Some(Key::SourceManager) => {
                    add(C::Library(L::OpenSource), "Open", "o", self.busy());
                }
                Some(Key::Repository { .. }) => {
                    add(C::Library(L::OpenSource), "Browse files", "o", self.busy());
                    add(C::Details, "Details", "D", None);
                }
                Some(Key::ModelFile { .. }) => add(
                    C::Library(L::Pull),
                    "Review model download…",
                    "d",
                    self.pull(),
                ),
                Some(Key::RemoteFile { held: true, .. }) => add(C::Details, "Details", "D", None),
                Some(Key::RemoteFile { held: false, .. }) => {
                    add(C::Library(L::Pull), "Pull selection…", "d", self.pull());
                    add(C::Details, "Details", "D", None);
                }
                Some(Key::Local(_)) => {
                    add(C::Library(L::Load(false)), "Load", "l", self.load());
                    add(C::Library(L::Run), "Run", "p", self.load());
                    add(C::Details, "Details", "D", None);
                }
                Some(Key::Target(_)) | Some(Key::Partial(_)) => {
                    add(
                        C::Library(L::Pull),
                        if matches!(self.selection, Some(Key::Partial(_))) {
                            "Resume pull…"
                        } else {
                            "Pull"
                        },
                        "d",
                        self.pull(),
                    );
                    add(C::Details, "Details", "D", None);
                    if matches!(&self.selection, Some(Key::Target(_))) {
                        add(
                            C::Library(L::OpenSource),
                            "Browse repository",
                            "o",
                            self.busy(),
                        );
                    }
                }
                _ => add(C::Library(L::Pull), "New pull", "d", self.pull()),
            },
            View::Downloads => {
                if let Some(row) = self.download
                    && !row.status.terminal()
                {
                    let action = if matches!(
                        row.status,
                        zerogravity::control::DownloadStatus::Paused
                            | zerogravity::control::DownloadStatus::PauseRequested
                    ) {
                        DownloadAction::Resume
                    } else {
                        DownloadAction::Pause
                    };
                    add(
                        C::Download(action),
                        if action == DownloadAction::Pause {
                            "Pause"
                        } else {
                            "Resume"
                        },
                        if action == DownloadAction::Pause {
                            "p"
                        } else {
                            "s"
                        },
                        self.download(action),
                    );
                    add(
                        C::Download(DownloadAction::Cancel),
                        "Cancel transfer",
                        "c",
                        self.download(DownloadAction::Cancel),
                    );
                } else if !self.permissions.attached {
                    add(C::Library(L::Pull), "New pull", "d", self.pull());
                }
                if self.host_acquisition() {
                    add(
                        C::Library(L::Pull),
                        "Stage host acquisition…",
                        "d",
                        self.busy(),
                    );
                }
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if self.permissions.attached && self.acquisition_result {
                    add(C::Details, "Last acquisition result", "D", None);
                }
            }
            View::Devices => {
                if selected {
                    add(C::Library(L::Fit), "Check policy", "e", self.busy());
                    add(C::Library(L::Load(false)), "Load", "l", self.load());
                    add(C::Details, "Details", "D", None);
                }
            }
            View::Profiles => {
                add(C::Settings(S::Open), "Open editor", "Enter", select_row);
                add(C::Settings(S::Create), "Create", "c", self.busy());
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            View::Config if self.permissions.attached => {
                for (action, label, key) in [
                    (S::Choose, "Edit host setting", "e"),
                    (S::RunOnce, "Run once with profile…", "p"),
                    (S::Validate, "Validate", "t"),
                    (S::Copy, "Copy", "y"),
                    (S::Unset, "Unset", "z"),
                    (S::Remove, "Remove profile", "x"),
                ] {
                    add(C::Settings(action), label, key, None);
                }
            }
            View::Config => {
                add(
                    C::Settings(S::Choose),
                    "Edit",
                    "e",
                    self.file().or(select_row),
                );
                add(C::Settings(S::Validate), "Validate", "t", self.valid_file());
                add(
                    C::Settings(S::RawView),
                    if self.raw { "Typed view" } else { "Raw view" },
                    "v",
                    None,
                );
                add(C::Settings(S::RawEdit), "Raw edit", "w", self.file());
                add(
                    C::Settings(S::Activate),
                    "Activate",
                    "a",
                    self.valid_file().or(self
                        .editor
                        .as_ref()
                        .is_some_and(|f| f.target.path == self.active_document.path)
                        .then_some("Already active")),
                );
                add(C::Settings(S::Copy), "Copy", "y", self.valid_file());
                add(
                    C::Settings(S::Unset),
                    "Unset",
                    "z",
                    self.file()
                        .or((!self.explicit_value).then_some("Inherited or unset")),
                );
                let protected = self.editor.as_ref().is_none_or(|f| {
                    f.target.profile.as_deref().is_none_or(|n| n == "default")
                        || f.target.path == self.active_document.path
                });
                add(
                    C::Settings(S::Remove),
                    "Remove profile",
                    "x",
                    self.file()
                        .or(protected.then_some("Active/default/portable document")),
                );
            }
            View::Logs => {
                if let Some(id) = self.log {
                    add(C::LogDetails(id), "Details", "Enter", None);
                }
                add(
                    C::Logs(G::Follow),
                    if self.follow_logs {
                        "Pause view"
                    } else {
                        "Follow"
                    },
                    "p",
                    None,
                );
                add(C::Logs(G::PickLevel), "Level", "l", None);
                add(C::Logs(G::PickComponent), "Component", "f", None);
            }
        }
        if self.permissions.attached
            && ((self.view == View::Models && matches!(self.shelf, Shelf::Cached | Shelf::Partial))
                || (self.view == View::Profiles && self.permissions.profiles))
        {
            add(
                C::Library(L::FirstPage),
                "First",
                "[",
                (!self.inventory_page.0).then_some("Already on first page"),
            );
            add(
                C::Library(L::NextPage),
                "Next",
                "]",
                (!self.inventory_page.1).then_some("No next observed page"),
            );
        }
        if self.has_response && matches!(self.view, View::Home | View::Running) {
            add(
                C::FollowOutput,
                if self.follow_output {
                    "Pause output"
                } else {
                    "Follow output"
                },
                "F9",
                None,
            );
        }
        if let Some(active) = &self.active {
            add(
                C::Cancel,
                "Cancel action",
                "Ctrl-C",
                active.cancel_requested.then_some("Cancellation requested"),
            );
        }
        if let Some(target) = &self.search_source {
            add(
                C::Library(L::SearchSource),
                if target.online {
                    "Search online"
                } else {
                    "Search source"
                },
                "f",
                self.busy(),
            );
        }
        if selected && matches!(self.view, View::Profiles | View::Config) {
            add(C::Details, "Details", "D", None);
        }
        if self.permissions.attached {
            for button in &mut out {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if let C::Settings(action) = button.command {
                    button.disabled = self.host_settings(action);
                    continue;
                }
                let allowed = match button.command {
                    C::Run => {
                        self.permissions.run
                            && (self.owner.is_some()
                                || self.permissions.load && self.phase == RuntimePhase::Empty)
                    }
                    C::Load => self.permissions.load,
                    C::Library(L::Load(false)) => {
                        self.view == View::Models && self.permissions.load && self.cold_ready
                    }
                    C::Library(L::Run) => {
                        self.view == View::Models
                            && self.permissions.load
                            && self.permissions.run
                            && self.cold_ready
                    }
                    C::Library(L::Inspect) => {
                        self.view == View::Models && self.permissions.cache[0] && self.cold_ready
                    }
                    C::Library(L::Verify) => self.permissions.cache[1] && self.cold_ready,
                    C::Library(L::Alias) => self.permissions.cache[2] && self.cold_ready,
                    C::Library(L::Reclaim(_)) => self.permissions.cache[3] && self.cold_ready,
                    C::Library(L::OpenSource) => {
                        self.cold_ready
                            && match self.selection {
                                Some(Key::DiscoverBack) => true,
                                Some(Key::SourceManager) => self.permissions.edit_sources,
                                Some(Key::Repository { .. }) => self.permissions.repository,
                                Some(Key::Source { .. } | Key::DiscoverMore) => {
                                    self.permissions.browse
                                }
                                _ => false,
                            }
                    }
                    C::Library(L::SearchSource) => self.search_source.is_some(),
                    C::Library(L::FirstPage | L::NextPage) => {
                        (self.view == View::Profiles && self.permissions.profiles)
                            || (self.view == View::Models
                                && matches!(self.shelf, Shelf::Cached | Shelf::Partial))
                    }
                    C::Library(L::Pull | L::ChooseGguf | L::OriginalFiles)
                        if matches!(self.selection, Some(Key::Repository { .. })) =>
                    {
                        self.permissions.stage_acquisition()
                    }
                    C::Library(L::Pull) => self.host_acquisition(),
                    C::Download(_) => self.permissions.control_download,
                    C::Unload => self.permissions.unload,
                    C::Start => self.permissions.start,
                    C::Stop => self.permissions.stop,
                    C::Details | C::LogDetails(_) | C::Logs(_) | C::FollowOutput | C::Cancel => {
                        true
                    }
                    _ => false,
                };
                if !allowed {
                    button.disabled = Some("Unavailable through attached TUI");
                } else if !self.connected
                    && matches!(
                        button.command,
                        C::Load | C::Run | C::Unload | C::Start | C::Stop | C::Library(_)
                    )
                {
                    button.disabled = Some("Original host observation unavailable");
                }
            }
        }
        out
    }
    pub fn session_buttons(&self) -> Vec<Button> {
        let web = (!cfg!(feature = "web"))
            .then_some("Web not compiled")
            .or((self.permissions.attached && !self.connected)
                .then_some("Original host observation unavailable"));
        vec![
            Button {
                command: Command::OpenWeb,
                label: "Open Web",
                key: "b",
                disabled: web,
            },
            Button {
                command: Command::Appearance,
                label: "Appearance",
                key: "T",
                disabled: self
                    .permissions
                    .attached
                    .then_some("Host document unavailable in attached TUI"),
            },
            Button {
                command: Command::Refresh,
                label: "Refresh",
                key: "r",
                disabled: None,
            },
            Button {
                command: Command::Quit,
                label: "Quit",
                key: "Ctrl-Q",
                disabled: None,
            },
        ]
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Button {
    pub command: Command,
    pub label: &'static str,
    pub key: &'static str,
    pub disabled: Option<&'static str>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Bound {
    pub command: Command,
    scope: Rc<Scope>,
}
impl Bound {
    pub fn new(command: Command, scope: &Rc<Scope>) -> Self {
        Self {
            command,
            scope: Rc::clone(scope),
        }
    }
    pub fn valid(&self, app: &App) -> bool {
        let current = Scope::capture(app);
        self.scope.as_ref() == &current
            && current
                .buttons()
                .into_iter()
                .chain(current.session_buttons())
                .any(|button| button.command == self.command && button.disabled.is_none())
    }
}

#[derive(Debug)]
pub(super) struct Menu {
    pub scope: Rc<Scope>,
    pub title: String,
    pub buttons: Vec<Button>,
    pub cursor: usize,
    pub scroll: u16,
}
impl Menu {
    pub fn new(app: &App, session: bool) -> Self {
        let scope = Rc::new(Scope::capture(app));
        let title = if session {
            "Session".into()
        } else if let Some(kind) = scope.view.library() {
            app.library
                .rows(kind)
                .selected()
                .map_or_else(|| scope.view.name().to_owned(), |row| row.title.clone())
        } else if scope.view == View::Running {
            scope
                .owner
                .as_ref()
                .map_or_else(|| "Running actions".into(), |owner| owner.alias.clone())
        } else {
            scope.view.name().to_owned()
        };
        let buttons = if session {
            scope.session_buttons()
        } else {
            scope.buttons()
        };
        let cursor = buttons
            .iter()
            .position(|b| b.disabled.is_none())
            .unwrap_or(0);
        Self {
            scope,
            title,
            buttons,
            cursor,
            scroll: 0,
        }
    }
    pub fn selected(&self) -> Option<Bound> {
        let button = self.buttons.get(self.cursor)?;
        button
            .disabled
            .is_none()
            .then(|| Bound::new(button.command, &self.scope))
    }
}
