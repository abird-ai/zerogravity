//! Native client shell. Runtime lifetime belongs to the outer host; view
//! selection owns no model, task, listener or download.
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
mod acquisition;
mod choice;
mod controls;
mod downloads;
mod editor;
mod format;
mod host;
mod input;
mod layout;
pub(crate) mod library;
mod logs;
mod model_tasks;
mod performance;
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
mod profiles;
pub(crate) mod settings;
mod terminal;
mod theme;
mod view;
mod work;

use crate::{
    control_host::{self, ActionSummary, Actions, Origin, Selection, execution::Execution},
    output,
};
use crossterm::event::{self, Event, KeyEventKind};
use host::{Host, Listener, Permissions, Snapshot};
use library::{Key, Kind, Library};
use std::time::{Duration, Instant};
use view::{
    Action, DownloadAction, Form, FormKind, LibraryAction, LogAction, Navigation, RunTarget,
    SettingsAction, View,
};
use work::{Completed, Document, Job, Owner, Prompt, Request, Response};
use zerogravity::{
    Result, Runtime,
    control::{ControlPlane, ControlPoll},
    diagnostics::RuntimePhase,
};

pub(super) fn launch(
    args: &[String],
    selection: Option<(&str, &str)>,
    offline: bool,
) -> Result<()> {
    #[cfg(all(windows, feature = "native"))]
    if args != ["--embedded"] && (!args.is_empty() || output::launch_interaction()?) {
        return Err(zerogravity::Error::Unsupported(
            crate::process_host::WINDOWS_UI_POLICY.into(),
        ));
    }
    if !output::launch_interaction()? {
        output::usage();
        return Ok(());
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    {
        let (options, remaining) = crate::process_host::UiOptions::parse(args, selection, offline)?;
        if !remaining.is_empty() {
            return Err(zerogravity::Error::Malformed(
                "tui accepts only native process options; see tui --help".into(),
            ));
        }
        let selected = selection.map(|(kind, value)| (kind.to_owned(), value.to_owned()));
        let stop = terminal::Stop::install()?;
        output::operational::start(output::operational::Mode::Interactive);
        crate::process_host::run_ui(options, stop, move |client, stop| {
            let selection = selected
                .as_ref()
                .map(|(kind, value)| (kind.as_str(), value.as_str()));
            let (host, document) = match client {
                crate::process_host::UiClient::Embedded { client } => {
                    crate::config_cli::apply_presentation(selection)?;
                    (Host::Embedded(client), Document::new(selection, offline)?)
                }
                crate::process_host::UiClient::Attached { control, handle } => (
                    Host::Attached(crate::control_host::attached::Attached {
                        client: control,
                        handle,
                    }),
                    Document {
                        target: control_host::Target {
                            path: Default::default(),
                            profile: None,
                            allow_missing: false,
                        },
                        ui: Default::default(),
                        chat: true,
                        offline: false,
                        execution_default: "Host policy".into(),
                    },
                ),
            };
            if !output::reporter().run_interaction()? {
                output::usage();
                return Ok(());
            }
            session(
                &host,
                Selection::new(document),
                output::reporter().color_enabled(),
                &stop,
            )
        })
    }
    #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
    {
        if !args.is_empty() && args != ["--embedded"] {
            return Err(zerogravity::Error::Unsupported(
                "TUI attachment requires Linux or macOS and the native feature".into(),
            ));
        }
        crate::config_cli::apply_presentation(selection)?;
        if !output::reporter().run_interaction()? {
            output::usage();
            return Ok(());
        }
        let document = Document::new(selection, offline)?;
        let stop = terminal::Stop::install()?;
        output::operational::start(output::operational::Mode::Interactive);
        let service = control_host::service()?;
        let result = session(
            &Host::Embedded(service.client()),
            Selection::new(document),
            output::reporter().color_enabled(),
            &stop,
        );
        let result = work::combine(
            result,
            service
                .shutdown_blocking()
                .map_err(zerogravity::control::ControlError::into_core),
        );
        output::operational::status(
            "control",
            if result.is_ok() {
                crate::output::operational::Level::Info
            } else {
                crate::output::operational::Level::Error
            },
            "Interactive host retirement finished",
        );
        result
    }
}

#[cfg(all(
    test,
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos")
))]
pub(crate) fn download_fixture_session(
    client: &zerogravity::Client,
    root: &std::path::Path,
) -> Result<()> {
    let stop = terminal::Stop::install()?;
    let mut document = Document::test_default();
    document.target.path = root.join("config.yaml");
    output::operational::start(output::operational::Mode::Interactive);
    session(
        &Host::Embedded(client.clone()),
        Selection::new(document),
        false,
        &stop,
    )
}

/// Client-local session over the caller's runtime; effectful actions have
/// explicit ownership, and view changes never retire shared owners.
fn session(host: &Host, document: Selection, color: bool, stop: &terminal::Stop) -> Result<()> {
    let runtime = host.runtime();
    output::operational::status(
        "control",
        crate::output::operational::Level::Info,
        "Interactive session started",
    );
    let control = runtime.map(Runtime::control);
    let mut events = control.as_ref().map(|control| control.subscribe());
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    let mut observer = host.observer()?;
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    let snapshot = if let Some(observer) = &mut observer {
        observer.request(false);
        loop {
            if stop.requested() {
                return Ok(());
            }
            if let Some(observation) = observer.poll() {
                break observation.value?;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    } else {
        host.snapshot()?
    };
    #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
    let snapshot = host.snapshot()?;
    let actions = host.actions();
    let cold_revision = actions.cold_revision();
    let mut app = App {
        navigation: Navigation::default(),
        snapshot,
        connected: true,
        permissions: host.permissions(),
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        observer,
        logs: logs::Logs::new(actions.clone()),
        #[cfg(feature = "web")]
        web: None,
        library: host.library(document.snapshot().target),
        notice: None,
        color,
        appearance: theme::Environment::detect(),
        document,
        actions,
        active: None,
        job: None,
        cold_revision,
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        model_intent: None,
        selected: None,
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        listener_owner: None,
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        acquisition: Default::default(),
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        profiles: Default::default(),
        response: None,
        running_query: String::new(),
        abandoned_discovery: None,
        performance: performance::History::default(),
    };
    app.reconcile_owner();
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    app.actions
        .with_logs_mut(|ring| ring.observe_download(app.snapshot.download()));
    let mut mouse_preference = app.document.snapshot().ui.mouse.unwrap_or_default();
    let mut terminal = terminal::Session::enter(mouse_preference != output::Switch::Never)?;
    let result = (|| {
        let mut dirty = true;
        let mut sampled = Instant::now();
        let mut config_revision = app.document.configuration_revision();
        let mut log_revision = 0;
        while !stop.requested() {
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            if let Some(observation) = app.observer.as_mut().and_then(host::Observer::poll) {
                app.observed(observation.value);
                if app.navigation.view() == View::Downloads
                    && let Some(message) = observation.control_message
                {
                    app.notice = Some(message);
                }
                dirty = true;
            }
            dirty |= app.poll_job(host);
            let active = app.actions.active();
            let action_changed = active != app.active;
            app.active = active;
            dirty |= action_changed;
            let cold_revision = app.actions.cold_revision();
            if cold_revision != app.cold_revision {
                app.cold_revision = cold_revision;
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if app.permissions.attached {
                    app.library.invalidate_attached(Kind::Models, false);
                    app.library.invalidate_attached(Kind::Devices, false);
                    app.refresh_attached_cold(false);
                }
                dirty = true;
            }
            let cold_changed = runtime.is_some_and(|runtime| app.library.poll(runtime));
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            let cold_changed =
                cold_changed || (app.permissions.attached && app.library.poll_attached());
            if cold_changed {
                app.navigation.invalidate_pointer();
                dirty = true;
            }
            let observed = app.document.configuration_revision();
            if config_revision != observed {
                config_revision = observed;
                let ui = app.document.snapshot().ui;
                app.color = output::document_color(ui);
                let mouse = ui.mouse.unwrap_or_default();
                if mouse != mouse_preference {
                    mouse_preference = mouse;
                    terminal.set_mouse(mouse != output::Switch::Never)?;
                }
                app.navigation.cancel_pointer();
                app.library.invalidate_config();
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if app.permissions.attached {
                    app.invalidate_profile_configuration();
                }
                if !app.permissions.attached
                    && let Ok(doc) = app.document.snapshot().read()
                {
                    app.library.sync_sources(&zerogravity::discovery::sources(
                        &doc.map(|(_, doc)| doc).unwrap_or_default(),
                    ));
                }
                if !app.permissions.attached
                    && matches!(app.navigation.view(), View::Config | View::Profiles)
                {
                    app.refresh_cold(host);
                }
                dirty = true;
            }
            let mut changed = false;
            let mut cache_changed = false;
            let mut devices_changed = false;
            let mut resync = false;
            // Bounded transient invalidations, not a second runtime history.
            for _ in 0..64 {
                let Some(events) = events.as_mut() else { break };
                match events.poll(Duration::ZERO) {
                    ControlPoll::Pending => break,
                    ControlPoll::Event(event) => {
                        cache_changed |= control_host::inventory::models_changed(event.kind);
                        devices_changed |= control_host::inventory::devices_changed(event.kind);
                        app.actions.with_logs_mut(|ring| ring.event(event));
                        changed = true;
                    }
                    ControlPoll::Resync { missed } => {
                        app.actions.with_logs_mut(|ring| ring.gap(missed));
                        app.notice =
                            Some(format!("Missed {missed} events; reloaded owner snapshot"));
                        changed = true;
                        resync = true;
                    }
                }
            }
            if changed
                || action_changed
                || ((app.permissions.attached || app.live() || app.active.is_some())
                    && sampled.elapsed() >= Duration::from_secs(1))
            {
                app.refresh(host);
                if resync
                    || (cache_changed && app.navigation.view() == View::Models)
                    || (devices_changed && app.navigation.view() == View::Devices)
                {
                    app.refresh_cold(host);
                }
                sampled = Instant::now();
                dirty = true;
            }
            if matches!(app.navigation.view(), View::Logs | View::Models) {
                // A short Web action can begin and finish between native
                // samples without a runtime event (e.g. cold validation).
                // The shared operational ring is the redraw authority here.
                let observed = app.actions.with_logs(|ring| ring.revision());
                dirty |= observed != log_revision;
                log_revision = observed;
            }
            if dirty {
                terminal
                    .terminal
                    .draw(|frame| view::render(frame, &mut app))?;
                dirty = false;
            }
            let ready = event::poll(Duration::from_millis(200));
            if stop.requested() {
                break;
            }
            if !ready? {
                continue;
            }
            let input = event::read();
            if stop.requested() {
                break;
            }
            match input? {
                Event::Resize(_, _) => {
                    app.navigation.cancel_pointer();
                    dirty = true;
                }
                Event::Mouse(mouse) if terminal.mouse() => {
                    if let Some(action) = app.navigation.mouse(mouse) {
                        if app.handle(host, action) {
                            break;
                        }
                        dirty = true;
                    }
                }
                Event::Paste(value) => {
                    app.navigation.cancel_pointer();
                    if app.navigation.inline_search() {
                        app.edit_search(view::SearchEdit::Insert(value));
                    } else if !app.navigation.paste(&value) {
                        app.notice = Some(
                            "Paste ignored outside an editable field or outside its input bounds"
                                .into(),
                        );
                    }
                    dirty = true;
                }
                Event::Key(key)
                    if matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) =>
                {
                    if key.code == crossterm::event::KeyCode::F(8) && app.navigation.idle() {
                        app.navigation.cancel_pointer();
                        terminal.set_mouse(!terminal.mouse())?;
                        app.notice = Some(
                            if terminal.mouse() {
                                "Mouse capture enabled"
                            } else {
                                "Mouse capture disabled · F8 enables it"
                            }
                            .into(),
                        );
                        dirty = true;
                        continue;
                    }
                    // Ctrl-C is cooperative cancellation while an action
                    // owns work, otherwise it follows the explicit quit path.
                    if key.code == crossterm::event::KeyCode::Char('c')
                        && key
                            .modifiers
                            .contains(crossterm::event::KeyModifiers::CONTROL)
                        && app.active.is_some()
                    {
                        app.cancel();
                    } else {
                        let action = app.navigation.key(key);
                        if app.handle(host, action) {
                            break;
                        }
                    }
                    dirty = true;
                }
                _ => {}
            }
        }
        Ok(())
    })();
    let restored = terminal.restore();
    #[cfg(feature = "web")]
    let restored = work::combine(
        restored,
        app.web.take().map_or(Ok(()), crate::web::Host::close),
    );
    // Never hold raw terminal state over a synchronous load/retirement join.
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    let restored = work::combine(
        restored,
        app.observer
            .take()
            .map_or(Ok(()), |mut observer| observer.close()),
    );
    let joined = app.actions.shutdown();
    let observed = app.library.join();
    output::operational::status(
        "control",
        if joined.is_ok() && observed.is_ok() {
            crate::output::operational::Level::Info
        } else {
            crate::output::operational::Level::Error
        },
        "Interactive client and owned actions joined",
    );
    work::combine(
        work::combine(work::combine(result, restored), joined),
        observed,
    )
}

struct App {
    navigation: Navigation,
    snapshot: Snapshot,
    connected: bool,
    permissions: Permissions,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    observer: Option<host::Observer>,
    logs: logs::Logs,
    #[cfg(feature = "web")]
    web: Option<crate::web::Host>,
    notice: Option<String>,
    color: bool,
    appearance: theme::Environment,
    document: Selection,
    actions: Actions,
    active: Option<ActionSummary>,
    job: Option<Job>,
    cold_revision: u64,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    model_intent: Option<(u64, u64, Key)>, // Service, observation revision and initiating row.
    selected: Option<Owner>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    listener_owner: Option<Owner>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    acquisition: acquisition::Drafts,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    profiles: profiles::State,
    response: Option<Response>,
    running_query: String,
    abandoned_discovery: Option<u64>,
    performance: performance::History,
    library: Library,
}

impl App {
    fn unavailable(&mut self) {
        self.notice = Some(
            "This screen or action is unavailable in attached TUI; use the original host controls"
                .into(),
        );
    }

    fn host_label(&self) -> String {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let Some(snapshot) = self.snapshot.remote() {
            return format!("Attached Service {}", snapshot.service_id);
        }
        self.document.snapshot().target.label()
    }

    fn theme(&self) -> theme::Theme {
        let mode = self
            .navigation
            .preview_theme()
            .unwrap_or_else(|| self.document.snapshot().ui.theme.unwrap_or_default());
        self.appearance.resolve(mode, self.color)
    }
    fn owners(&self) -> impl Iterator<Item = Owner> + '_ {
        let query = if self.navigation.view() == View::Running {
            self.running_query.to_ascii_lowercase()
        } else {
            String::new()
        };
        self.snapshot.owners(&query).into_iter()
    }

    fn owner_matches(&self, aliases: &[String]) -> bool {
        if self.navigation.view() != View::Running || self.running_query.is_empty() {
            return true;
        }
        let query = self.running_query.to_ascii_lowercase();
        aliases
            .iter()
            .any(|alias| alias.to_ascii_lowercase().contains(&query))
    }
    fn source_target(&self) -> Option<view::SourceTarget> {
        if self.navigation.view() != View::Models
            || !self.connected
            || !self.library_ready(Kind::Models)
        {
            return None;
        }
        let (source, kind) = self.library.search_source()?;
        let provider = kind != zerogravity::discovery::Kind::Local;
        let offline = self.document.snapshot().offline;
        let online = if self.permissions.attached {
            if !self.permissions.browse
                || (provider && (!self.permissions.online_browse || offline))
            {
                return None;
            }
            provider
        } else {
            provider
                && !offline
                && cfg!(all(
                    feature = "acquisition",
                    any(target_os = "linux", target_os = "macos")
                ))
        };
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        let revision = self.library.remote_revision();
        #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
        let revision = 0;
        Some(view::SourceTarget {
            source,
            kind,
            online,
            revision,
            service: self.snapshot.service_id(),
            configuration: self.document.configuration_revision(),
        })
    }

    fn search_query(&self) -> &str {
        if let Some(draft) = self.navigation.source_draft() {
            return &draft.query;
        }
        let view = self.navigation.view();
        if let Some(kind) = view.library() {
            self.library.rows(kind).query()
        } else if view == View::Logs {
            &self.logs.query
        } else if view == View::Running {
            &self.running_query
        } else {
            ""
        }
    }
    fn edit_search(&mut self, edit: view::SearchEdit) {
        if edit == view::SearchEdit::Focus {
            self.navigation.focus_filter();
        }
        let mut query = self.search_query().to_owned();
        let leave = edit == view::SearchEdit::Escape;
        if !self.navigation.edit_search(&mut query, edit) || leave {
            return;
        }
        if query == self.search_query() {
            return;
        }
        if let Some(draft) = self.navigation.source_draft_mut() {
            draft.query = query;
            return;
        }
        if let Some(kind) = self.navigation.view().library() {
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            if matches!(kind, Kind::Profiles | Kind::Config) {
                self.invalidate_profile_intent();
            }
            self.library.rows_mut(kind).set_query(query);
            if kind == Kind::Config {
                self.library.raw = false;
            }
        } else if self.navigation.view() == View::Logs {
            self.logs.query = query;
        } else if self.navigation.view() == View::Running {
            self.running_query = query;
            self.reconcile_owner();
        }
        self.navigation.reveal_library(0);
    }
    fn select_row(&mut self, kind: Kind, key: library::Key) -> bool {
        if self.navigation.view().library() != Some(kind)
            || !self.library.rows(kind).visible().any(|row| row.key == key)
        {
            return false;
        }
        self.library.rows_mut(kind).selected = Some(key);
        self.navigation.reveal_library(0);
        true
    }
    fn reconcile_owner(&mut self) {
        let selected = self.selected.as_ref();
        if selected.is_none() || !self.owners().any(|owner| Some(&owner) == selected) {
            let first = self.owners().next();
            self.selected = first;
        }
    }

    fn move_owner(&mut self, delta: i8) {
        let owners: Vec<_> = self.owners().collect();
        if owners.is_empty() {
            self.selected = None;
            return;
        }
        let index = self
            .selected
            .as_ref()
            .and_then(|selected| owners.iter().position(|owner| owner == selected))
            .unwrap_or(0);
        let next = if delta < 0 {
            index.saturating_sub(1)
        } else {
            (index + 1).min(owners.len() - 1)
        };
        self.selected = Some(owners[next].clone());
        self.navigation.reveal_owner(next);
    }

    fn cancel(&mut self) {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if self.job.as_ref().is_some_and(|job| job.profile.is_some()) {
            self.invalidate_profile_intent();
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if self
            .job
            .as_ref()
            .is_some_and(|job| job.acquisition.is_some())
        {
            self.acquisition.disconnect();
        }
        if let Some(active) = &self.active {
            match self.actions.cancel(active.id, None) {
                Ok(()) => {
                    self.notice =
                        Some("Cancellation requested; waiting for the action owner".into());
                }
                Err(error) => self.notice = Some(error.to_string()),
            }
        }
    }

    fn start(&mut self, host: &Host, request: Request) {
        if !self.connected || !host.allows(&request) {
            self.notice = Some(
                "Action unavailable through this connection; refresh the original host".into(),
            );
            return;
        }
        if self.job.is_some() || self.active.is_some() {
            self.notice =
                Some("An action is already in progress; wait or request cancellation".into());
            return;
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if self.permissions.attached && !self.attached_request_valid(&request) {
            self.notice = Some("Host cache selection or observation changed; refresh and choose the exact digest again".into());
            return;
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if self.permissions.attached
            && matches!(request, Request::Browse { .. } | Request::Repository { .. })
        {
            self.model_intent = self.model_selection();
            if self.navigation.view() != View::Models
                || self.library.shelf != library::Shelf::Catalog
                || self.model_intent.is_none()
            {
                self.unavailable();
                return;
            }
        }
        let generates = request.generates();
        let mut job = Job::ticket(&request);
        match self.actions.start(&self.document, request, Origin::Native) {
            Ok(id) => {
                job.id = id;
                if generates {
                    self.response = Some(Response::default());
                    self.navigation.follow_response();
                }
                self.notice = None;
                self.job = Some(job);
                self.active = self.actions.active();
            }
            Err(error) => {
                self.notice = Some(error.to_string());
            }
        }
    }

    fn poll_job(&mut self, host: &Host) -> bool {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        {
            self.observe_editor_context();
            self.observe_acquisition_context();
            self.observe_profile_context();
        }
        let Some(job) = &self.job else {
            return false;
        };
        let revision = self
            .response
            .as_ref()
            .map_or(0, |response| response.revision);
        let (sample, result) = self.actions.poll_native(job.id, revision);
        let changed = sample.is_some();
        if let Some(response) = sample {
            self.response = Some(response);
        }
        let Some(result) = result else {
            return changed;
        };
        let mut job = self.job.take().expect("finished native ticket");
        let abandoned = self.abandoned_discovery.take() == Some(job.id);
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let Some(profile) = job.profile.take() {
            self.finish_profile(profile, result);
            // Named profile completions never reopen another screen, read a
            // second time, or run the generic cold-refresh path.
            return true;
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let Some(sources) = job.sources.take() {
            self.finish_sources(sources, result);
            // Shared action invalidation refreshes inventory, never the source
            // observation or draft. Do not refresh/reopen a different view here.
            return true;
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let Some(ticket) = job.acquisition.take() {
            self.finish_acquisition(ticket, job.id, result);
            self.refresh(host);
            return true;
        }
        let message = match result {
            Ok(Completed::Message(message)) => message,
            Ok(Completed::SourcesUpdated) => {
                if !self.permissions.attached {
                    match self.document.snapshot().read() {
                        Ok(doc) => self.library.show_sources(&zerogravity::discovery::sources(
                            &doc.map(|(_, doc)| doc).unwrap_or_default(),
                        )),
                        Err(error) => self.notice = Some(error.to_string()),
                    }
                }
                "Discovery sources updated".into()
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Cache {
                message, succeeded, ..
            }) => {
                if succeeded {
                    message
                } else {
                    format!("Cache action failed: {message}")
                }
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Acquisition { .. }) => "Original acquisition outcome ready".into(),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Profile(_)) => return true, // No matching named-profile intent.
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::ConfirmPull { intent, message }) => {
                self.navigation
                    .confirm(message, view::Confirmation::Request(Request::Pull(*intent)));
                "Acquisition preview ready".into()
            }
            Ok(Completed::Discovery(_)) if abandoned => return true,
            Ok(Completed::Discovery(result)) => {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if self.permissions.attached && !self.take_discover_intent() {
                    // The original action completed; the user has since left its context.
                    return true;
                }
                if let Some((key, format)) = job.repository_download.take() {
                    if self.navigation.view() != View::Models
                        || self.library.shelf != library::Shelf::Catalog
                        || !self.navigation.idle()
                        || self.library.rows(Kind::Models).selected.as_ref() != Some(&key)
                    {
                        return true;
                    }
                    self.library.present_discovery(*result, Some(format));
                    self.navigation.shelf_changed(library::Shelf::Catalog);
                    let rows = self.library.rows(Kind::Models);
                    if format == library::DownloadFormat::Original
                        && rows.visible().len() == 2
                        && matches!(rows.selected.as_ref(), Some(Key::ModelFile { .. }))
                    {
                        // The initiating download action found exactly one pinned
                        // entry. Stage/preview it; neither path is pull consent.
                        self.active = self.actions.active();
                        self.handle(host, Action::Library(LibraryAction::Pull));
                        return true;
                    }
                    if rows.visible().len() == 1 {
                        "No selectable model at this revision · Back to inspect files".into()
                    } else {
                        "Choose a model to review · nothing downloaded".into()
                    }
                } else {
                    self.show_discovery(*result);
                    "Source observations ready".into()
                }
            }
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            Ok(Completed::Refused {
                message,
                native_detail,
            }) => native_detail
                .map_or_else(|| message.clone(), |detail| format!("{message}: {detail}")),
            Ok(Completed::Settings(outcome)) => {
                self.color = output::document_color(self.document.snapshot().ui);
                if let Some(editor) = outcome.editor {
                    self.library.set_editor(editor);
                    if matches!(self.navigation.view(), View::Config | View::Profiles) {
                        self.navigation.open(View::Config);
                        self.navigation.focus_main();
                    }
                } else {
                    self.library.invalidate_config();
                }
                self.refresh_cold(host);
                outcome.message
            }
            Err(error) => {
                if let Some(retry) = job.retry.take()
                    && self.navigation.view() == View::Config
                    && self.navigation.idle()
                {
                    match retry {
                        settings::Action::Set { file, key, value }
                            if file.target == self.library.editor =>
                        {
                            self.navigation.edit_setting(file, key, value)
                        }
                        settings::Action::Replace { file, yaml } => {
                            self.navigation.form_value(FormKind::RawYaml { file }, yaml)
                        }
                        _ => {}
                    }
                }
                format!("{} failed: {error}", job.title)
            }
        };
        self.notice = Some(message.lines().next().unwrap_or("").to_owned());
        if let Some(key) = job.detail_key.take() {
            self.library.detail = Some((key, message));
        }
        self.refresh(host);
        true
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn source_editor_context(&self) -> bool {
        self.navigation.idle()
            && !self.navigation.inline_search()
            && self.navigation.view() == View::Models
            && self.library.shelf == library::Shelf::Catalog
            && self.library.rows(Kind::Models).selected.as_ref() == Some(&Key::SourceManager)
    }

    // Poll between input events. Leaving the editor's context gives up only UI
    // delivery; a redraw or ignored key must not discard a failed save's draft.
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn observe_editor_context(&mut self) {
        if !self.source_editor_context()
            && let Some(editor) = self.job.as_mut().and_then(|job| job.sources.as_mut())
        {
            *editor = work::SourceJob::LeftEditor;
        }
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn finish_sources(
        &mut self,
        job: work::SourceJob,
        result: std::result::Result<Completed, zerogravity::runtime::text::ServiceError>,
    ) {
        match job {
            work::SourceJob::LeftEditor => {}
            work::SourceJob::Read => {
                if !self.take_discover_intent() {
                    return;
                }
                match result {
                    Ok(Completed::Discovery(result)) => match *result {
                        work::DiscoveryResult::Sources { observed, entries }
                            if self.snapshot.service_id() == Some(observed.service_id()) =>
                        {
                            match serde_yaml::to_string(&entries) {
                                Ok(value) => {
                                    self.navigation.form_value(
                                        FormKind::AttachedSourceEdit { observed },
                                        value,
                                    );
                                    self.notice = None;
                                }
                                Err(error) => {
                                    self.notice =
                                        Some(format!("Cannot stage source YAML: {error}"));
                                }
                            }
                        }
                        _ => {
                            self.notice =
                                Some("Unexpected source observation; reopen sources".into());
                        }
                    },
                    Ok(Completed::Message(message)) => self.notice = Some(message),
                    Ok(_) => {
                        self.notice = Some("Source observation unavailable; reopen sources".into());
                    }
                    Err(error) => {
                        self.notice = Some(format!("Read sources failed: {error}; reopen sources"));
                    }
                }
            }
            work::SourceJob::Save(form) => {
                let FormKind::AttachedSourceEdit { observed } = &form.kind else {
                    return;
                };
                if self.snapshot.service_id() != Some(observed.service_id()) {
                    return;
                }
                let message = match result {
                    Ok(Completed::SourcesUpdated) => {
                        self.notice = Some("Discovery sources updated".into());
                        return;
                    }
                    // Messages can mean not admitted or acceptance unknown.
                    Ok(Completed::Message(message)) => message,
                    Ok(_) => "Source save outcome was not observed".into(),
                    Err(error) => error.to_string(),
                };
                self.navigation.restore_form(form);
                self.notice = Some(format!(
                    "Save refused or outcome unknown; draft retained with original observation. Cancel and reopen before retrying. {message}"
                ));
            }
        }
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn save_attached_sources(
        &mut self,
        host: &Host,
        observed: zerogravity::client::OperationId,
        value: String,
    ) {
        if !self.source_editor_context()
            || self.snapshot.service_id() != Some(observed.service_id())
        {
            self.notice = Some(
                "Source editor context changed; reopen sources on the intended Service".into(),
            );
            return;
        }
        let form = Form {
            kind: FormKind::AttachedSourceEdit { observed },
            value,
        };
        let request = serde_yaml::from_str::<Vec<work::SourceEdit>>(&form.value)
            .map_err(|error| error.to_string())
            .and_then(|entries| {
                Request::replace_sources(observed, entries).map_err(|error| error.to_string())
            });
        let request = match request {
            Ok(request) => request,
            Err(error) => {
                self.navigation.restore_form(form);
                self.notice = Some(format!(
                    "Invalid source list: {error}; draft retained, nothing submitted"
                ));
                return;
            }
        };
        // Submit is handled only with an empty native slot. Keep the exact YAML
        // and original typed observation on its ticket, not a reconstructed list.
        self.start(host, request);
        if let Some(job) = &mut self.job {
            job.sources = Some(work::SourceJob::Save(form));
        } else {
            self.navigation.restore_form(form);
            let message = self
                .notice
                .take()
                .unwrap_or_else(|| "Source save was not started".into());
            self.notice = Some(format!(
                "{message}; draft retained with original observation"
            ));
        }
    }

    fn handle(&mut self, host: &Host, action: Action) -> bool {
        match action {
            Action::Bound(bound) => {
                if !self.refresh(host) { return false; }
                self.active = self.actions.active();
                if bound.valid(self) {
                    return self.handle(host, bound.command.action());
                }
                self.notice = Some("Action target or availability changed; choose again".into());
            }
            Action::ModelTabDelta(delta) if self.navigation.view() == View::Models => {
                let mut shelf = self.library.shelf;
                for _ in 0..delta.rem_euclid(3) { shelf = shelf.next(); }
                if shelf != self.library.shelf { return self.handle(host, Action::Library(LibraryAction::SelectShelf(shelf))); }
            }
            Action::ModelTabDelta(_) => {},
            Action::DiscoverBack => {
                if self.navigation.view() == View::Models && self.library.shelf == library::Shelf::Catalog
                    && self.navigation.idle() && !self.navigation.inline_search()
                    && self.library.pop_discovery() {
                    // Leave any admitted work alone; only discard late discovery rows.
                    self.abandoned_discovery = self.job.as_ref().map(|job| job.id);
                    self.navigation.reveal_library(self.library.rows(Kind::Models).index());
                    self.notice = None;
                }
            }
            Action::OpenModelRow if self.library.rows(Kind::Models).selected().is_some_and(|row| row.key == Key::DiscoverBack) => return self.handle(host, Action::DiscoverBack),
            Action::OpenModelRow if matches!(self.library.rows(Kind::Models).selected.as_ref(), Some(Key::ModelFile { .. })) && self.navigation.view() == View::Models => return self.handle(host, Action::Library(LibraryAction::Pull)),
            Action::OpenModelRow | Action::OpenActions => self.navigation.menu(controls::Menu::new(self,false)),
            Action::OpenSessionMenu => self.navigation.menu(controls::Menu::new(self,true)),
            Action::RowActions(kind,key) => {
                if self.select_row(kind,key) {
                    self.navigation.focus_main();
                    self.navigation.menu(controls::Menu::new(self,false));
                }
            }
            Action::OwnerActions(owner) => {
                if self.navigation.view()==View::Running && self.owners().any(|candidate|candidate==owner) {
                    self.selected=Some(owner);
                    self.navigation.focus_main();
                    self.navigation.menu(controls::Menu::new(self,false));
                }
            }
            Action::Search(edit) => self.edit_search(edit),
            Action::SubmitSearch(draft) => {
                if self.navigation.idle() && !self.navigation.inline_search() && self.source_target().as_ref() == Some(&draft.target) {
                    let request = Library::browse(draft.target.source, draft.target.kind, draft.query, draft.target.online);
                    self.start(host, request);
                } else {
                    self.notice = Some("Source observation changed; choose the source again. Nothing submitted.".into());
                }
            }
            Action::ShowDetails => {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if self.permissions.attached && self.navigation.view() == View::Downloads {
                    self.navigation.details("Last original acquisition result".into(), self.acquisition.result.clone());
                    return false;
                }
                if self.navigation.view()==View::Running {
                    if let Some(model)=self.selected.as_ref().and_then(|owner|
                        self.snapshot.native().into_iter().flat_map(|snapshot| snapshot.runtime.catalog.iter()).find(|model|model.registration_id==owner.registration)) {
                        let title=format!("Performance · registration {}",model.registration_id);
                        self.navigation.details(title,performance::details(model));
                    }
                    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                    if let Some(model) = self.selected.as_ref().and_then(|owner| self.snapshot.remote().and_then(|snapshot| snapshot.runtime.models.iter().find(|model| model.registration_id == owner.registration))) {
                        self.navigation.details(format!("Performance · registration {}", model.registration_id), performance::remote_details(model));
                    }
                    return false;
                }
                let kind=match self.navigation.view() {
                    View::Models=>Kind::Models,
                    View::Devices=>Kind::Devices,
                    View::Profiles=>Kind::Profiles,
                    View::Config=>Kind::Config,
                    _=>return false,
                };
                if let Some(row)=self.library.rows(kind).selected() {
                    let mut lines=row.details.clone();
                    if !row.technical.is_empty() {
                        lines.push(String::new());
                        lines.extend(row.technical.iter().cloned());
                    }
                    if let Some((key,result))=&self.library.detail && key==&row.key {
                        lines.push(String::new());
                        lines.push("Last action result".into());
                        lines.extend(result.lines().map(str::to_owned));
                    }
                    self.navigation.details(row.title.clone(),lines);
                }
            }
            Action::FollowOutput => self.navigation.toggle_output_follow(),
            Action::Quit if self.live() || self.active.is_some() || self.web_owned() => self.navigation.confirm(
                if self.permissions.attached {
                    "Detach this TUI? Its foreground run is cancelled; accepted management work and loaded models stay with the original Service.".into()
                } else {
                    "Quit this process? Its Web/inference listeners and loaded models will be retired after owned work joins.".into()
                },
                view::Confirmation::Quit,
            ),
            Action::Quit | Action::Confirmed(view::Confirmation::Quit) => return true,
            Action::Open => {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if self.permissions.attached {
                    self.invalidate_profile_intent();
                    self.profiles.editor = None;
                    self.library.clear_host_profile();
                }
                self.notice = None;
                self.reconcile_owner();
                if self.permissions.attached && self.navigation.view() == View::Downloads {
                    self.refresh(host);
                }
                self.refresh_cold(host);
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Refresh if self.permissions.attached && matches!(self.navigation.view(), View::Profiles | View::Config) => {
                self.refresh(host);
                self.refresh_profiles(host);
            }
            Action::Refresh => {
                self.refresh(host);
                self.refresh_cold(host);
            }
            Action::Library(action @ (LibraryAction::Pull | LibraryAction::ChooseGguf | LibraryAction::OriginalFiles)) if self.navigation.view() == View::Models && self.library.shelf == library::Shelf::Catalog && matches!(self.library.rows(Kind::Models).selected.as_ref(), Some(Key::Repository {..})) => self.repository_download(host, action),
            Action::Library(LibraryAction::ChooseGguf | LibraryAction::OriginalFiles) => self.notice = Some("Select an observed Discover repository first".into()),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Library(LibraryAction::Pull) if self.permissions.attached => self.stage_acquisition(),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Library(action) if self.permissions.attached => self.attached_library_action(host, action),
            Action::Library(action) => if host.runtime().is_some() { self.library_action(host, action) } else { self.unavailable() },
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Download(action) if self.permissions.attached => self.control_host_download(action),
            Action::Download(action) => if let Some(runtime) = host.runtime() { self.download_action(host, runtime.control(), action) } else { self.unavailable() },
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Settings(action) if self.permissions.attached => self.attached_profile_settings(host, action),
            Action::Settings(action) => if let Some(runtime) = host.runtime() { self.settings_action(host, runtime, action) } else { self.unavailable() },
            Action::Logs(action) => self.log_action(action),
            Action::OpenWeb => self.open_web(host),
            Action::Appearance if self.permissions.attached => self.unavailable(),
            Action::Appearance => {
                let runtime = host.runtime().expect("embedded appearance");
                // A shortcut to the same cold Config reader and typed setting.
                // No file creation, preview or write on navigation.
                self.library.set_editor(self.document.snapshot().target);
                self.library.rows_mut(Kind::Config).set_query("ui.theme".into());
                self.navigation.open(View::Config);
                self.navigation.focus_main();
                self.library.request(runtime, Kind::Config);
            }
            Action::Redraw => {},
            Action::Cancel => self.cancel(),
            Action::MoveOwner(delta) => self.move_owner(delta),
            Action::MoveLog(delta) => {
                if self.navigation.view()==View::Logs && self.logs.move_selection(delta) {
                    self.navigation.reveal_library(0);
                }
            }
            Action::SelectLog(id) => {
                if self.navigation.view()==View::Logs && self.logs.select(id) {self.navigation.reveal_library(0);}
            }
            Action::ShowLog(id) => {
                if self.navigation.view()==View::Logs
                    && let Some(id)=id.or(self.logs.selected)
                    && let Some(lines)=self.logs.detail(id) {
                    self.navigation.details(format!("Log #{id}"),lines);
                }
            }
            Action::SelectOwner(owner) => {
                if self.navigation.view() == View::Running && self.owners().any(|candidate| candidate == owner) {
                    self.selected = Some(owner);
                    self.navigation.reveal_owner(0);
                }
            }
            Action::SelectRow(kind,key) => {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if matches!(kind, Kind::Profiles | Kind::Config)
                    && self.library.rows(kind).selected.as_ref() != Some(&key)
                {
                    self.invalidate_profile_intent();
                }
                let back = kind == Kind::Models && key == Key::DiscoverBack;
                if self.select_row(kind,key) && back { return self.handle(host, Action::DiscoverBack); }
            }
            Action::Scroll(pane, motion) => {
                let at_end = self.navigation.scroll(pane, motion,self.library.shelf);
                if self.navigation.view()==View::Logs && pane==layout::Pane::Main {
                    let resume=at_end && matches!(motion,layout::Motion::End|layout::Motion::Step(1..)|layout::Motion::Page(1..));
                    if (!at_end && self.logs.following()) || (resume && !self.logs.following()) {
                        self.logs.toggle_follow();
                    }
                }
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::SwitchAcquisition => self.switch_acquisition(),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::PreviewAcquisition { form, offline } => self.preview_acquisition(host, form, offline),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::ReviewAcquisition(form) => self.review_acquisition(form),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Confirmed(view::Confirmation::Acquisition { binding, request }) => self.acquire(host, binding, request),
            // A generic form/Request confirmation cannot manufacture acquisition consent.
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Submit(form) if form.kind.acquisition() => {
                self.navigation.restore_form(form);
                self.notice = Some("Use Ctrl-O / Ctrl-P to preview, or Ctrl-S to review; nothing submitted".into());
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Confirmed(view::Confirmation::Request(Request::Acquire { .. } | Request::PreviewAcquisition { .. })) => self.unavailable(),
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Action::Confirmed(view::Confirmation::Request(Request::Pull(_) | Request::PullPreview(_))) if self.permissions.attached => self.unavailable(),
            Action::Submit(form) if self.active.is_some() || self.job.is_some() => {
                self.navigation.restore_form(form);
                self.notice = Some("An action is already in progress; draft retained".into());
            }
            // A modal or repeated key cannot queue another effectful operation.
            _ if self.active.is_some() || self.job.is_some() => {
                self.notice = Some("An action is already in progress; wait or request cancellation".into());
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Submit(form) if form.kind.attached_profile() => self.submit_profile(host, form),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Confirmed(view::Confirmation::Profile { binding, request }) => self.confirm_profile(host, binding, request),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Confirmed(view::Confirmation::Request(Request::AttachedProfile(_))) => self.unavailable(),
            Action::Load if self.permissions.attached => {
                self.start(host, Request::Load { source: String::new(), prompt: None, execution: Execution::default() });
            },
            Action::Load => {
                if self.snapshot.status().phase != RuntimePhase::Empty {
                    self.notice = Some("Retire the current route set before loading another".into());
                } else {
                    self.navigation.form(FormKind::Source { run: false });
                }
            }
            Action::Run if !self.connected || !self.permissions.run => self.unavailable(),
            Action::Run => {
                if let Some(owner) = self.selected.clone() {
                    self.navigation.form(FormKind::Prompt {
                        target: RunTarget::Owner(owner),
                        chat: self.document.snapshot().chat,
                    });
                } else if self.permissions.attached && self.permissions.load && self.snapshot.status().phase == RuntimePhase::Empty {
                    self.navigation.form(FormKind::Prompt { target: RunTarget::Source { source: String::new(), execution: Execution::default() }, chat: self.document.snapshot().chat });
                } else if !self.permissions.attached && self.snapshot.status().phase == RuntimePhase::Empty {
                    self.navigation.form(FormKind::Source { run: true });
                } else {
                    self.notice = Some("No ready model owner".into());
                }
            }
            Action::Unload if !self.connected || !self.permissions.unload => self.unavailable(),
            Action::Unload => {
                if let Some(owner) = self.selected.clone() {
                    self.navigation.confirm(
                        format!("Retire {} (registration {}) and all its aliases? Accepted work drains; the listener is unchanged.", owner.alias, owner.registration),
                        view::Confirmation::Request(Request::Unload(owner)),
                    );
                } else { self.notice = Some("No ready model owner".into()); }
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Start if self.permissions.attached => {
                if !self.connected || !self.permissions.start || self.snapshot.listener() != Listener::Idle {
                    self.unavailable();
                } else if let Some(owner) = self.selected.clone() {
                    self.listener_owner = Some(owner);
                    self.navigation.form(FormKind::Listen);
                } else { self.notice = Some("Choose a ready model registration first".into()); }
            }
            Action::Start => {
                if self.snapshot.native().map_or(zerogravity::control::ServeSummary::Unavailable, |snapshot| snapshot.serving) == zerogravity::control::ServeSummary::Unavailable {
                    self.notice = Some("Inference API requires the optional serve feature".into());
                } else if self.snapshot.native().map_or(zerogravity::control::ServeSummary::Unavailable, |snapshot| snapshot.serving) != zerogravity::control::ServeSummary::Idle {
                    self.notice = Some("Stop the current listener first".into());
                } else if self.snapshot.status().loaded_owners == 0 {
                    self.notice = Some("Load a model first (l)".into());
                } else {
                    self.navigation.form(FormKind::Listen);
                }
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Action::Stop if self.permissions.attached => {
                if !self.connected || !self.permissions.stop { self.unavailable(); }
                else if let Some(reference) = self.snapshot.remote().and_then(|snapshot| snapshot.serving.as_ref()).and_then(|listener| listener.reference) {
                    self.navigation.confirm(
                        format!("Stop and join original listener at {}? Loaded models remain with the Service.", reference.address),
                        view::Confirmation::Request(Request::StopListener(reference)),
                    );
                } else { self.notice = Some("No observed listener to stop".into()); }
            }
            Action::Stop => {
                match self.snapshot.native().map_or(zerogravity::control::ServeSummary::Unavailable, |snapshot| snapshot.serving) {
                    zerogravity::control::ServeSummary::Listening { binding, .. } | zerogravity::control::ServeSummary::Finished { binding } => {
                        self.navigation.confirm(
                            format!("Stop and join listener at {}? Loaded models will be retained.", binding.address),
                            view::Confirmation::Request(Request::Stop(binding.generation)),
                        );
                    }
                    _ => self.notice = Some("No owned listener to stop".into()),
                }
            }
            Action::SetExecution { digest, revision, execution } => {
                if self.navigation.view() == View::Models
                    && self.library.rows(Kind::Models).selected().is_some_and(|row| row.key == Key::Snapshot(digest.clone()))
                    && self.document.configuration_revision() == revision
                {
                    self.library.set_execution(digest, execution);
                } else { self.notice = Some("Model or profile changed; choose execution again".into()); }
            }
            Action::Submit(Form { kind, value }) if self.permissions.attached && !kind.attached_sources() && !matches!(kind, FormKind::Prompt { .. } | FormKind::Alias { .. } | FormKind::Listen) => {
                self.navigation.restore_form(Form { kind, value });
                self.unavailable();
            }
            Action::Submit(Form { kind, value }) => match kind {
                FormKind::Source { run: false } => self.start(host, Request::Load { source: value, prompt: None, execution: Execution::default() }),
                FormKind::Source { run: true } => self.navigation.form(FormKind::Prompt { target: RunTarget::Source { source: value, execution: Execution::default() }, chat: self.document.snapshot().chat }),
                FormKind::Prompt { target, chat } => {
                    if self.navigation.view() == View::Models {
                        self.navigation.open(View::Home);
                    }
                    let prompt = Prompt::new(value, chat);
                    let request = match target {
                        RunTarget::Owner(owner) => Request::Invoke { owner, prompt },
                        RunTarget::Source { source, execution } => Request::Load { source, prompt: Some(prompt), execution },
                    };
                    self.start(host, request);
                }
                FormKind::Listen => {
                    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                    if self.permissions.attached {
                        if let (Some(owner), Ok(address)) = (self.listener_owner.take(), value.parse::<std::net::SocketAddr>()) {
                            self.start(host, Request::StartListener { owner, address });
                        } else { self.notice = Some("Choose the exact model again and supply numeric IP:PORT".into()); }
                    } else { self.start(host, Request::Start(value)); }
                    #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
                    self.start(host, Request::Start(value));
                },
                FormKind::ProfileCreate => self.start(host, Request::Settings(settings::Action::Create(value))),
                FormKind::ProfileCopy { source } => self.start(host, Request::Settings(settings::Action::Copy { source, name: value })),
                FormKind::ConfigValue { file, key } => self.start(host, Request::Settings(settings::Action::Set { file, key, value })),
                FormKind::RawYaml { file } => self.start(host, Request::Settings(settings::Action::Replace { file, yaml: value })),

                FormKind::PullSource => self.pull_source(host, value),
                FormKind::SourceEdit { expected } => {
                    match serde_yaml::from_str::<Vec<zerogravity::discovery::Source>>(&value) {
                        Ok(entries) => self.start(host, Request::SaveSources { expected, entries }),
                        Err(_) => self.notice = Some("Invalid source list; edit the YAML and retry".into()),
                    }
                }
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                FormKind::AttachedSourceEdit { observed } => self.save_attached_sources(host, observed, value),
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                FormKind::Acquisition { .. } => unreachable!("acquisition drafts have bound handlers"),
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                FormKind::AttachedProfileCreate { .. } | FormKind::AttachedProfileCopy { .. } | FormKind::AttachedProfileRun { .. } | FormKind::AttachedConfigValue { .. } => unreachable!("profile drafts have bound handlers"),
                FormKind::PullSelection { source } => self.confirm_pull(host, &source, &value),
                FormKind::Alias { digest } => self.start(host, Request::Alias { digest, name: value }),
                FormKind::DeviceSource { device, load } => {
                    if load {
                        self.start(host, Request::Load { source: value, prompt: None, execution: Execution::on_device(device) });
                    } else {
                        self.start(host, Request::CheckFit { source: value, device });
                    }
                }

            },
            Action::Confirmed(view::Confirmation::Request(request)) => {
                #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
                if matches!(&request, Request::Pull(_)) {
                    self.navigation.open(View::Downloads);
                }
                self.start(host, request);
            }
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        {
            self.observe_acquisition_context();
            self.observe_profile_context();
        }
        false
    }

    fn library_ready(&self, kind: Kind) -> bool {
        if !self.permissions.attached {
            return true;
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        {
            self.library.remote_ready(kind)
        }
        #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
        {
            let _ = kind;
            false
        }
    }

    fn library_available(&self, kind: Kind) -> bool {
        if !self.permissions.attached {
            return true;
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        {
            self.library.remote_available(kind)
        }
        #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
        {
            let _ = kind;
            false
        }
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn refresh_attached_cold(&mut self, reset: bool) {
        if !self.connected {
            return;
        }
        match self.navigation.view() {
            View::Models => self.library.request_attached(Kind::Models, reset),
            View::Devices => self.library.request_attached(Kind::Devices, false),
            View::Profiles => self.library.request_attached(Kind::Profiles, reset),
            // A named editor is read only by explicit Profiles/Open or Config/r.
            View::Config => {}
            _ => {}
        }
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn model_selection(&self) -> Option<(u64, u64, Key)> {
        if !self.connected || !self.library.remote_ready(Kind::Models) {
            return None;
        }
        Some((
            self.snapshot.service_id()?,
            self.library.remote_revision(),
            match self.library.rows(Kind::Models).selected() {
                Some(row) => row.key.clone(),
                None => {
                    let (name, kind) = self.library.search_source()?;
                    Key::Source { name, kind }
                }
            },
        ))
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn take_discover_intent(&mut self) -> bool {
        self.navigation.view() == View::Models
            && self.library.shelf == library::Shelf::Catalog
            && self
                .model_intent
                .take()
                .is_some_and(|intent| Some(intent) == self.model_selection())
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn attached_intent_valid(&self, digest: &str) -> bool {
        self.library.remote_observed(digest) && self.model_intent == self.model_selection()
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn attached_request_valid(&self, request: &Request) -> bool {
        match request {
            Request::Load {
                source,
                prompt,
                execution,
            } => {
                if self.snapshot.status().phase != RuntimePhase::Empty
                    || *execution != Execution::default()
                {
                    return false;
                }
                if source.is_empty() {
                    return true;
                }
                source.strip_prefix("sha256:").is_some_and(|digest| {
                    self.library.remote_observed(digest)
                        && self.library.source_refusal(digest).is_none()
                        && (prompt.is_none() || self.attached_intent_valid(digest))
                })
            }
            Request::Inspect(digest)
            | Request::Verify(digest)
            | Request::Reclaim {
                digest,
                apply: false,
            } => self.library.remote_observed(digest),
            Request::Alias { digest, .. }
            | Request::Reclaim {
                digest,
                apply: true,
            } => self.attached_intent_valid(digest),
            _ => true,
        }
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    fn attached_library_action(&mut self, host: &Host, action: LibraryAction) {
        if self.navigation.view() == View::Profiles {
            if matches!(action, LibraryAction::NextPage | LibraryAction::FirstPage) {
                self.invalidate_profile_intent();
                if self.connected && self.permissions.profiles {
                    self.library
                        .page_profiles(action == LibraryAction::NextPage);
                    self.navigation.reveal_library(0);
                }
            } else {
                self.unavailable();
            }
            return;
        }
        let kind = if self.navigation.view() == View::Devices {
            Kind::Devices
        } else {
            Kind::Models
        };
        match action {
            LibraryAction::Move(delta) => {
                let index = self.library.rows_mut(kind).move_selection(delta);
                self.navigation.reveal_library(index);
                return;
            }
            LibraryAction::Cycle | LibraryAction::SelectShelf(_) if kind == Kind::Models => {
                self.library.shelf = match action {
                    LibraryAction::SelectShelf(shelf) => shelf,
                    _ => self.library.shelf.next(),
                };
                self.navigation.shelf_changed(self.library.shelf);
                self.refresh_attached_cold(false);
                return;
            }
            LibraryAction::NextPage | LibraryAction::FirstPage
                if kind == Kind::Models
                    && matches!(
                        self.library.shelf,
                        library::Shelf::Cached | library::Shelf::Partial
                    ) =>
            {
                if self.connected {
                    self.library
                        .page_attached(action == LibraryAction::NextPage);
                    self.navigation.reveal_library(0);
                }
                return;
            }
            LibraryAction::Inspect if kind == Kind::Devices => {
                self.refresh_attached_cold(false);
                return;
            }
            _ => {}
        }
        if !self.connected || !self.library_available(kind) || kind != Kind::Models {
            self.unavailable();
            return;
        }
        if self.library.shelf == library::Shelf::Partial {
            self.notice = Some(
                "Host checkpoints are read-only; use Downloads to control a live transfer".into(),
            );
            return;
        }
        if self.library.shelf == library::Shelf::Catalog {
            if matches!(
                action,
                LibraryAction::OpenSource | LibraryAction::SearchSource
            ) && self.library.remote_ready(kind)
                && self.job.is_none()
                && self.active.is_none()
            {
                self.discovery_action(host, action);
            } else {
                self.unavailable();
            }
            return;
        }
        let Some(Key::Snapshot(digest)) = self
            .library
            .rows(kind)
            .selected()
            .map(|row| row.key.clone())
        else {
            self.notice = Some("Observe and select an exact host cache digest first".into());
            return;
        };
        if self.job.is_some() || self.active.is_some() {
            self.notice =
                Some("An action is already in progress; wait or request cancellation".into());
            return;
        }
        match action {
            LibraryAction::Inspect => self.start(host, Request::Inspect(digest)),
            LibraryAction::Verify => self.start(host, Request::Verify(digest)),
            LibraryAction::Reclaim(false) => self.start(
                host,
                Request::Reclaim {
                    digest,
                    apply: false,
                },
            ),
            LibraryAction::Alias if self.permissions.cache[2] => {
                self.model_intent = self.model_selection();
                self.navigation.form(FormKind::Alias { digest });
            }
            LibraryAction::Reclaim(true) if self.permissions.cache[3] => {
                self.model_intent = self.model_selection();
                self.navigation.confirm(
                    format!("Remove exact host cached snapshot sha256:{digest}? Active readers or references refuse removal. Original host revalidates."),
                    view::Confirmation::Request(Request::Reclaim { digest, apply: true }),
                );
            }
            LibraryAction::Load(false) => self.start(
                host,
                Request::Load {
                    source: format!("sha256:{digest}"),
                    prompt: None,
                    execution: Execution::default(),
                },
            ),
            LibraryAction::Run
                if self.permissions.load
                    && self.permissions.run
                    && self.snapshot.status().phase == RuntimePhase::Empty
                    && self.library.source_refusal(&digest).is_none() =>
            {
                self.model_intent = self.model_selection();
                self.navigation.form(FormKind::Prompt {
                    target: RunTarget::Source {
                        source: format!("sha256:{digest}"),
                        execution: Execution::default(),
                    },
                    chat: self.document.snapshot().chat,
                });
            }
            _ => self.unavailable(),
        }
    }

    fn library_action(&mut self, host: &Host, action: LibraryAction) {
        let kind = if self.navigation.view() == View::Devices {
            Kind::Devices
        } else {
            Kind::Models
        };
        match action {
            LibraryAction::NextPage | LibraryAction::FirstPage => {
                self.notice = Some("Host paging is available in attached Models".into());
                return;
            }
            LibraryAction::Cycle | LibraryAction::SelectShelf(_) => {
                if self.navigation.view() != View::Models {
                    return;
                }
                self.library.shelf = match action {
                    LibraryAction::SelectShelf(shelf) => shelf,
                    _ => self.library.shelf.next(),
                };
                self.navigation.shelf_changed(self.library.shelf);
                return;
            }
            LibraryAction::Move(delta) => {
                let index = self.library.rows_mut(kind).move_selection(delta);
                self.navigation.reveal_library(index);
                return;
            }
            LibraryAction::Inspect if kind == Kind::Devices => {
                self.refresh_cold(host);
                return;
            }
            _ => {}
        }
        if self.active.is_some() || self.job.is_some() {
            self.notice =
                Some("An action is already in progress; wait or request cancellation".into());
            return;
        }
        if matches!(
            action,
            LibraryAction::OpenSource | LibraryAction::SearchSource
        ) {
            self.discovery_action(host, action);
            return;
        }
        if action == LibraryAction::Pull {
            if self.document.snapshot().offline {
                self.notice = Some("Offline mode prohibits acquisition".into());
                return;
            }
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            {
                if self.navigation.view() == View::Models
                    && let Some(Key::Target(target)) = self.library.rows(kind).selected.clone()
                    && let Ok(intent) = crate::pull::native::Intent::parse(&target, "")
                {
                    self.confirm_intent(host, intent);
                    return;
                }
                if let Some(Key::ModelFile { locator, path }) =
                    self.library.rows(kind).selected.clone()
                {
                    self.confirm_pull(host, &locator, &path);
                    return;
                }
                if let Some(Key::RemoteFile {
                    locator,
                    path,
                    held: false,
                }) = self.library.rows(kind).selected.clone()
                {
                    self.navigation
                        .form_value(FormKind::PullSelection { source: locator }, path);
                    return;
                }
                if let Some(Key::Target(target)) = self.library.rows(kind).selected.clone()
                    && let Some(repository) =
                        zerogravity::targets::find(&target).and_then(|t| t.repository)
                {
                    self.start(
                        host,
                        Request::Repository {
                            locator: format!("hf:{repository}"),
                        },
                    );
                    return;
                }
                self.navigation.form(FormKind::PullSource);
            }
            #[cfg(not(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            )))]
            {
                self.notice = Some(
                    "Acquisition is unavailable in this UI build; use model pull where compiled."
                        .into(),
                );
            }
            return;
        }
        let Some(key) = self.library.rows(kind).selected.clone() else {
            self.notice = Some("No observed selection".into());
            return;
        };
        if let Key::Snapshot(digest) = &key
            && matches!(action, LibraryAction::Run | LibraryAction::Load(_))
            && let Some(reason) = self.library.source_refusal(digest)
        {
            self.notice = Some(reason.into());
            return;
        }
        if action == LibraryAction::Load(true) && !cfg!(feature = "serve") {
            self.notice = Some("Serving not compiled".into());
            return;
        }
        match (key, action) {
            (Key::Snapshot(digest), LibraryAction::Inspect) => self.start(host, Request::Inspect(digest)),
            (Key::Snapshot(digest), LibraryAction::Verify) => self.start(host, Request::Verify(digest)),
            (Key::Snapshot(digest), LibraryAction::Alias) => self.navigation.form(FormKind::Alias { digest }),
            (Key::Snapshot(digest), LibraryAction::Reclaim(false)) => self.start(host, Request::Reclaim { digest, apply: false }),
            (Key::Snapshot(digest), LibraryAction::Reclaim(true)) => self.navigation.confirm(
                format!("Remove exact cached snapshot sha256:{digest}? Active readers or references refuse removal. No references are deleted; original owner revalidates."),
                view::Confirmation::Request(Request::Reclaim { digest, apply: true }),
            ),
            (Key::Snapshot(digest), LibraryAction::Execution) => {
                let profile = self.document.snapshot().execution_default;
                let current = self.library.execution_for(&digest);
                self.navigation.pick_execution(choice::Picker::execution(
                    digest.clone(), self.document.configuration_revision(), self.library.execution_choices(&digest), current, &profile,
                ));
            }
            (Key::Snapshot(digest), LibraryAction::Run) => {
                if self.snapshot.status().phase != RuntimePhase::Empty {
                    self.notice = Some("Retire the current route set before loading another, or invoke its owner from Running".into());
                } else {
                    self.navigation.form(FormKind::Prompt { target: RunTarget::Source { source: format!("sha256:{digest}"), execution: self.library.execution_for(&digest) }, chat: self.document.snapshot().chat });
                }
            }
            (Key::Snapshot(digest), LibraryAction::Load(serve)) => {
                if self.snapshot.status().phase != RuntimePhase::Empty {
                    self.notice = Some("Retire the current route set before loading another".into());
                } else {
                    if serve { self.navigation.open(View::Serve); }
                    self.start(host, Request::Load { source: format!("sha256:{digest}"), prompt: None, execution: self.library.execution_for(&digest) });
                }
            }
            (Key::Local(source), LibraryAction::Run) => {
                self.navigation.form(FormKind::Prompt { target: RunTarget::Source { source, execution: Default::default() }, chat: self.document.snapshot().chat });
            }
            (Key::Local(source), LibraryAction::Load(_)) => self.start(host, Request::Load { source, prompt: None, execution: Default::default() }),
            (Key::Device(device), LibraryAction::Fit) => self.navigation.form(FormKind::DeviceSource { device, load: false }),
            (Key::Device(device), LibraryAction::Load(false)) => {
                if self.snapshot.status().phase != RuntimePhase::Empty {
                    self.notice = Some("Retire the current route set before loading another".into());
                } else {
                    self.navigation.form(FormKind::DeviceSource { device, load: true });
                }
            }
            (Key::Target(_) | Key::Partial(_), LibraryAction::Inspect) => {
                self.notice = Some("Selected observation shown; not an execution or resume grant".into());
            }
            _ => self.notice = Some("Action requires a compatible observed selection".into()),
        }
    }

    fn show_discovery(&mut self, result: crate::control_host::work::DiscoveryResult) {
        self.library.show_discovery(result);
        if self.navigation.view() == View::Models && self.library.shelf == library::Shelf::Catalog {
            self.navigation.shelf_changed(library::Shelf::Catalog);
        }
    }

    fn repository_download(&mut self, host: &Host, action: LibraryAction) {
        let Some(key) = self
            .library
            .rows(Kind::Models)
            .selected()
            .map(|row| row.key.clone())
        else {
            return;
        };
        let Some((locator, held)) = key.download_source() else {
            self.notice = Some("No published repository for this target".into());
            return;
        };
        if held {
            self.notice = Some("Payload hold · metadata inspection only".into());
            return;
        }
        if self.document.snapshot().offline {
            self.notice = Some("Offline mode prohibits acquisition".into());
            return;
        }
        if self.job.is_some() || self.active.is_some() {
            self.notice = Some("An action is already in progress".into());
            return;
        }
        if !self.library_ready(Kind::Models) || !self.connected {
            self.notice = Some("Observe the current repository first".into());
            return;
        }
        let format = if action == LibraryAction::ChooseGguf {
            library::DownloadFormat::Gguf
        } else {
            library::DownloadFormat::Original
        };
        if self.permissions.attached {
            if !self.permissions.stage_acquisition() {
                self.unavailable();
                return;
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            if action == LibraryAction::Pull && key.offered_catalog().is_some() {
                self.stage_acquisition();
                return;
            }
            if !self.permissions.repository {
                self.unavailable();
                return;
            }
        } else {
            if !cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos")
            )) {
                self.notice = Some("Acquisition not compiled".into());
                return;
            }
            #[cfg(all(
                feature = "acquisition",
                feature = "model-qwen35",
                any(target_os = "linux", target_os = "macos")
            ))]
            if action == LibraryAction::Pull
                && let Some(target) = key.offered_catalog()
                && let Ok(intent) = crate::pull::native::Intent::parse(target, "")
            {
                self.confirm_intent(host, intent);
                return;
            }
        }
        // Explicit online action: use the host's own metadata-only resolver and
        // immutable revision. Neither listing nor selecting a row is consent.
        self.start(host, Request::Repository { locator });
        if let Some(job) = self.job.as_mut() {
            job.repository_download = Some((key, format));
        }
    }

    fn discovery_action(&mut self, host: &Host, action: LibraryAction) {
        let key = self
            .library
            .rows(Kind::Models)
            .selected()
            .map(|row| row.key.clone());
        if action == LibraryAction::SearchSource {
            if let Some(target) = self.source_target() {
                self.navigation.focus_source(target);
            } else if self.permissions.attached {
                self.unavailable();
            } else {
                self.notice = Some("Select a discovery source first".into());
            }
            return;
        }
        match key {
            Some(Key::Source { name, kind }) => {
                let request = Library::browse(name, kind, String::new(), false);
                self.start(host, request);
            }
            Some(Key::DiscoverBack) => {
                self.handle(host, Action::DiscoverBack);
            }
            Some(Key::DiscoverMore) => {
                if let Some(request) = self.library.next_discovery() {
                    self.start(host, request);
                }
            }
            Some(Key::Repository { locator, .. }) => {
                self.start(host, Request::Repository { locator })
            }
            Some(Key::Target(target)) if !self.permissions.attached => {
                if let Some(repository) =
                    zerogravity::targets::find(&target).and_then(|t| t.repository)
                {
                    self.start(
                        host,
                        Request::Repository {
                            locator: self
                                .library
                                .discovery_repository
                                .clone()
                                .unwrap_or_else(|| format!("hf:{repository}")),
                        },
                    );
                }
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Some(Key::SourceManager) if self.permissions.attached => {
                if !self.permissions.edit_sources
                    || !self.navigation.idle()
                    || self.job.is_some()
                    || self.active.is_some()
                {
                    self.unavailable();
                    return;
                }
                self.model_intent = self.model_selection();
                self.start(host, Request::ReadSources);
                if let Some(job) = &mut self.job {
                    job.sources = Some(work::SourceJob::Read);
                }
            }
            Some(Key::SourceManager) if !self.permissions.attached => {
                match self.document.snapshot().read() {
                    Ok(doc) => {
                        let expected = zerogravity::discovery::sources(
                            &doc.map(|(_, doc)| doc).unwrap_or_default(),
                        );
                        let value =
                            serde_yaml::to_string(&expected).expect("source list serialization");
                        self.navigation
                            .form_value(FormKind::SourceEdit { expected }, value);
                    }
                    Err(error) => self.notice = Some(error.to_string()),
                }
            }
            _ if self.permissions.attached => self.unavailable(),
            _ => self.notice = Some("Select a discovery source or repository".into()),
        }
    }

    fn pull_source(&mut self, host: &Host, source: String) {
        #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
        {
            if self.document.snapshot().offline {
                self.notice = Some("Offline mode prohibits acquisition".into());
            } else if let source = zerogravity::discovery::normalize_locator(source.trim())
                && (source.starts_with("hf:") || source.starts_with("gh:"))
            {
                // A fully pinned locator still allows explicit offline-style
                // selection; floating repository locators browse metadata.
                if source.rsplit_once('@').is_some_and(|(_, revision)| {
                    revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit())
                }) {
                    self.navigation.form(FormKind::PullSelection { source });
                } else {
                    self.library.shelf = library::Shelf::Catalog;
                    self.navigation.open(View::Models);
                    self.start(host, Request::Repository { locator: source });
                }
            } else {
                self.confirm_pull(host, &source, "");
            }
        }
        #[cfg(not(all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))))]
        {
            let _ = (host, source);
            self.notice = Some(
                "Acquisition is unavailable in this UI build; use model pull where compiled."
                    .into(),
            );
        }
    }
    fn confirm_pull(&mut self, host: &Host, source: &str, selection: &str) {
        #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
        {
            match crate::pull::native::Intent::parse(source, selection) {
                Ok(intent) => self.confirm_intent(host, intent),
                Err(error) => self.notice = Some(error.to_string()),
            }
        }
        #[cfg(not(all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))))]
        {
            let _ = (host, source, selection);
            self.notice = Some("Acquisition unavailable".into());
        }
    }
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    fn confirm_intent(&mut self, host: &Host, intent: crate::pull::native::Intent) {
        self.start(host, Request::PullPreview(intent));
    }

    fn download_action(&mut self, host: &Host, control: ControlPlane<'_>, action: DownloadAction) {
        #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
        {
            // Exact observed id, never resolve "latest" at action time.
            let Some(download) = self
                .snapshot
                .download()
                .filter(|download| !download.status.terminal())
            else {
                if action == DownloadAction::Cancel {
                    self.cancel();
                } else {
                    self.notice = Some("No observed active download".into());
                }
                return;
            };
            self.notice = Some(match control.control_download(download.id, action) {
                Ok(()) => format!(
                    "{:?} requested for operation {}; awaiting owner observation",
                    action, download.id
                ),
                Err(error) => error.to_string(),
            });
            self.refresh(host);
        }
        #[cfg(not(all(feature = "acquisition", any(target_os = "linux", target_os = "macos"))))]
        {
            let _ = (host, control);
            if action == DownloadAction::Cancel {
                self.cancel();
            } else {
                self.notice = Some("Acquisition unavailable".into());
            }
        }
    }

    fn live(&self) -> bool {
        let runtime = self.snapshot.status();
        if runtime.loaded_owners != 0
            || matches!(
                self.snapshot.listener(),
                Listener::Listening(_) | Listener::Transitioning
            )
        {
            return true;
        }
        #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
        if self
            .snapshot
            .download()
            .is_some_and(|d| !d.status.terminal())
        {
            return true;
        }
        false
    }

    fn refresh(&mut self, host: &Host) -> bool {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let Some(observer) = &self.observer {
            observer.request(self.navigation.view() == View::Downloads);
            return self.connected;
        }
        self.observed(host.snapshot())
    }

    fn observed(&mut self, result: Result<Snapshot>) -> bool {
        match result {
            Ok(snapshot) => {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if !self.connected || self.snapshot.service_id() != snapshot.service_id() {
                    self.acquisition.disconnect();
                    self.disconnect_profiles();
                    if self.permissions.attached {
                        self.library.invalidate_attached(Kind::Profiles, true);
                    }
                }
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                let cold_changed = self.permissions.attached
                    && (!self.connected
                        || self.snapshot.owners("") != snapshot.owners("")
                        || self.snapshot.status().phase != snapshot.status().phase);
                self.snapshot = snapshot;
                self.connected = true;
                #[cfg(all(
                    feature = "acquisition",
                    any(target_os = "linux", target_os = "macos")
                ))]
                self.actions
                    .with_logs_mut(|ring| ring.observe_download(self.snapshot.download()));
                self.reconcile_owner();
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if cold_changed {
                    self.library.invalidate_attached(Kind::Models, true);
                    self.library.invalidate_attached(Kind::Devices, false);
                    self.refresh_attached_cold(false);
                }
                true
            }
            Err(error) => {
                self.connected = false;
                self.selected = None;
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                self.acquisition.disconnect();
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                self.disconnect_profiles();
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if self.permissions.attached {
                    self.library.invalidate_attached(Kind::Models, true);
                    self.library.invalidate_attached(Kind::Devices, false);
                    self.library.invalidate_attached(Kind::Profiles, true);
                }
                self.notice = Some(format!(
                    "Observation unavailable: {error}. Refresh to reconnect; commands are disabled."
                ));
                false
            }
        }
    }

    fn refresh_cold(&mut self, host: &Host) {
        let Some(runtime) = host.runtime() else {
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            self.refresh_attached_cold(true);
            return;
        };
        let kind = match self.navigation.view() {
            View::Models => Kind::Models,
            View::Devices => Kind::Devices,
            View::Profiles => Kind::Profiles,
            View::Config => Kind::Config,
            _ => return,
        };
        self.library.request(runtime, kind);
    }

    fn settings_action(&mut self, host: &Host, runtime: &Runtime, action: SettingsAction) {
        let kind = if self.navigation.view() == View::Profiles {
            Kind::Profiles
        } else {
            Kind::Config
        };
        match action {
            SettingsAction::Move(delta) => {
                let index = self.library.rows_mut(kind).move_selection(delta);
                self.navigation.reveal_library(index);
                return;
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            SettingsAction::RunOnce => return, // Attached Config only.
            SettingsAction::RawView => {
                self.library.raw = !self.library.raw;
                self.navigation.reveal_library(0);
                return;
            }
            SettingsAction::Open if kind == Kind::Profiles => {
                if let Some(Key::Profile(name)) = self.library.rows(kind).selected.as_ref() {
                    match settings::Target::profile(name) {
                        Ok(target) => {
                            self.library.set_editor(target);
                            self.navigation.open(View::Config);
                            self.navigation.focus_main();
                            self.library.request(runtime, Kind::Config);
                        }
                        Err(error) => self.notice = Some(error.to_string()),
                    }
                }
                return;
            }
            _ => {}
        }
        if self.active.is_some() || self.job.is_some() {
            self.notice =
                Some("An action is already in progress; wait or request cancellation".into());
            return;
        }
        if action == SettingsAction::Create {
            self.navigation.form(FormKind::ProfileCreate);
            return;
        }
        let Some(file) = self.library.snapshot() else {
            self.notice = Some("Open a configuration document and wait for its observation".into());
            return;
        };
        match action {
            SettingsAction::Open | SettingsAction::Choose => {
                if let Some(Key::Setting(key)) = self.library.rows(kind).selected.as_ref() {
                    let value = self.library.value(key).unwrap_or("").to_owned();
                    if action == SettingsAction::Choose
                        && let Some(choices) = settings::choices(key)
                        && let Some(effective) = self.library.effective_choice(key)
                    {
                        self.navigation
                            .pick_setting(file, key.clone(), choices, effective, value);
                    } else {
                        self.navigation.edit_setting(file, key.clone(), value);
                    }
                }
            }
            SettingsAction::RawEdit => match file.raw() {
                Ok(yaml) => self
                    .navigation
                    .form_value(FormKind::RawYaml { file: file.clone() }, yaml.to_owned()),
                Err(error) => self.notice = Some(error.to_string()),
            },
            SettingsAction::Activate => {
                self.start(host, Request::Settings(settings::Action::Activate(file)))
            }
            SettingsAction::Validate => {
                self.start(host, Request::Settings(settings::Action::Validate(file)))
            }
            SettingsAction::Copy => self.navigation.form(FormKind::ProfileCopy { source: file }),
            SettingsAction::Remove => {
                if file
                    .target
                    .profile
                    .as_deref()
                    .is_none_or(|name| name == "default")
                    || file.target.path == self.document.snapshot().target.path
                {
                    self.notice = Some("Activate another profile first; default and portable files cannot be removed here".into());
                } else {
                    self.navigation.confirm(
                        format!(
                            "Remove profile {} at {}? Existing runtime owners remain unchanged.",
                            file.target.label(),
                            file.target.path.display()
                        ),
                        view::Confirmation::Request(Request::Settings(settings::Action::Remove(
                            file,
                        ))),
                    );
                }
            }
            SettingsAction::Unset => {
                if let Some(Key::Setting(key)) = self.library.rows(kind).selected.as_ref() {
                    if self.library.value(key).is_some() {
                        self.navigation.confirm(
                            format!("Unset {key}? Future actions inherit the configured default."),
                            view::Confirmation::Request(Request::Settings(
                                settings::Action::Unset {
                                    file,
                                    key: key.clone(),
                                },
                            )),
                        );
                    } else {
                        self.notice = Some("Setting is already inherited or unset".into());
                    }
                }
            }
            _ => {}
        }
    }

    fn web_owned(&self) -> bool {
        #[cfg(feature = "web")]
        {
            self.web.is_some()
        }
        #[cfg(not(feature = "web"))]
        {
            false
        }
    }

    fn open_web(&mut self, host: &Host) {
        #[cfg(feature = "web")]
        {
            if self.permissions.attached && !self.connected {
                self.unavailable();
                return;
            }
            if self.web.as_ref().is_some_and(crate::web::Host::finished)
                && let Err(error) = self.web.take().expect("finished host").close()
            {
                self.notice = Some(format!("Web host stopped: {error}"));
                return;
            }
            if self.web.is_none() {
                let address = "127.0.0.1:0".parse().expect("loopback default");
                let result = if let Some(runtime) = host.runtime() {
                    crate::web::Host::start(
                        runtime,
                        address,
                        self.document.clone(),
                        self.actions.clone(),
                    )
                } else {
                    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                    {
                        crate::web::Host::start_attached(
                            host.attached_control().expect("attached host").clone(),
                            address,
                            self.document.clone(),
                            self.actions.clone(),
                        )
                    }
                    #[cfg(not(all(
                        feature = "native",
                        any(target_os = "linux", target_os = "macos")
                    )))]
                    {
                        unreachable!("embedded host required")
                    }
                };
                match result {
                    Ok(host) => self.web = Some(host),
                    Err(error) => {
                        self.notice = Some(format!("Web host failed: {error}"));
                        return;
                    }
                }
            }
            self.navigation
                .web_url(self.web.as_ref().expect("owned host").private_url());
        }
        #[cfg(not(feature = "web"))]
        {
            let _ = host;
            self.notice = Some("Web control requires the optional web feature".into());
        }
    }

    fn log_action(&mut self, action: LogAction) {
        match action {
            LogAction::Follow => self.logs.toggle_follow(),
            LogAction::Level => self.logs.cycle_level(),
            LogAction::Component => self.logs.cycle_component(),
            LogAction::PickLevel => self.navigation.pick_level(self.logs.level()),
            LogAction::PickComponent => self.navigation.pick_component(self.logs.component()),
            LogAction::SetLevel(level) => self.logs.set_level(level),
            LogAction::SetComponent(component) => self.logs.set_component(component),
        }
        self.navigation.reveal_library(0);
    }
}
