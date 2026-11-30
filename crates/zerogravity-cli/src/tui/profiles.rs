//! Attached named-profile intent only. Actions owns every read/write; Library
//! owns the safe observation. Nothing here selects a future-action profile.
use super::{
    App, Host,
    controls::Scope,
    library::{Key, Kind},
    view::{Confirmation, Form, FormKind, SettingsAction, View},
    work::{AttachedProfile, Completed, Owner, Prompt, Request},
};
use crate::control_host::profile::RunDefaults;
use zerogravity::client::OperationId;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Run {
    pub owner: Owner,
    pub defaults: RunDefaults,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Binding {
    pub service: u64,
    pub intent: u64,
    pub name: Option<String>,
    pub observed: Option<OperationId>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Operation {
    Read,
    Create,
    Copy,
    Update,
    Validate,
    Remove,
}
impl Operation {
    fn changes(self) -> bool {
        matches!(
            self,
            Self::Create | Self::Copy | Self::Update | Self::Remove
        )
    }
}
struct Intent {
    binding: Binding,
    view: View,
    selection: Option<Key>,
    inventory_revision: u64,
    configuration_revision: u64,
}
#[derive(Default)]
pub(super) struct State {
    next: u64,
    intent: Option<Intent>,
    inventory_configuration_revision: Option<u64>,
    // Keep only the exact editor name after expiry, for an explicit r reread.
    // A name alone never enables editing or an automatic read.
    pub editor: Option<String>,
}
pub(super) struct Ticket {
    binding: Binding,
    operation: Operation,
}
impl App {
    pub(super) fn profile_run(&self) -> Result<Run, &'static str> {
        if !self.permissions.run {
            return Err("Run unavailable through this connection");
        }
        let doc = self
            .library
            .host_profile()
            .ok_or("Open a host profile first")?;
        if self.profiles.editor.as_ref() != Some(&doc.name) {
            return Err("Reopen the exact named host profile");
        }
        let defaults = doc
            .run_defaults()
            .ok_or("Host profile run policy unavailable")?;
        let owner = self
            .owners()
            .find(|owner| self.selected.as_ref() == Some(owner))
            .ok_or("Choose a ready model registration first")?;
        Ok(Run { owner, defaults })
    }

    fn profile_selection(&self) -> Option<Key> {
        self.navigation.view().library().and_then(|kind| {
            self.library
                .rows(kind)
                .selected()
                .map(|row| row.key.clone())
        })
    }

    pub(super) fn invalidate_profile_intent(&mut self) {
        self.profiles.intent = None;
    }

    pub(super) fn disconnect_profiles(&mut self) {
        self.invalidate_profile_intent();
        self.profiles.editor = None;
        self.library.clear_host_profile();
        self.navigation.dismiss_profile_modal();
    }

    // A configured-selection revision is an invalidation, never a request.
    // A submitted mutation may still report its original outcome; it cannot
    // deliver an editor or reuse its old observation, even on an unknown result.
    pub(super) fn invalidate_profile_configuration(&mut self) {
        let revision = self.document.configuration_revision();
        let submitted_change = self
            .job
            .as_ref()
            .and_then(|job| job.profile.as_ref())
            .is_some_and(|ticket| ticket.operation.changes());
        if !submitted_change {
            self.invalidate_profile_intent();
        }
        self.library.clear_host_profile();
        self.navigation.dismiss_profile_modal();
        // Library's reader is shared by inventories. Never invalidate Profiles
        // off-screen: it would cancel unrelated Models/Devices observations.
        // A pending own mutation refreshes inventory on completion instead.
        if self.navigation.view() == View::Profiles
            && !submitted_change
            && self.profiles.inventory_configuration_revision != Some(revision)
            && self.connected
            && self.permissions.profiles
        {
            self.refresh_profile_inventory();
        }
    }

    fn profile_context(&self, intent: &Intent, submitted: Option<Operation>) -> bool {
        if !self.permissions.attached
            || !self.connected
            || !self.permissions.profiles
            || self.snapshot.service_id() != Some(intent.binding.service)
            || self.navigation.view() != intent.view
        {
            return false;
        }
        if submitted.is_some_and(Operation::changes) {
            // Invalidation retains the preferred key even when rows disappear.
            // Compare it too: a moved selection gives up result delivery, but
            // clearing the original write observation by itself does not.
            if intent
                .view
                .library()
                .is_none_or(|kind| self.library.rows(kind).selected != intent.selection)
            {
                return false;
            }
            return intent.view == View::Profiles
                || (intent.view == View::Config
                    && self.profiles.editor == intent.binding.name
                    && self.library.host_profile().is_none_or(|doc| {
                        Some(doc.observed) == intent.binding.observed
                            && Some(&doc.name) == intent.binding.name.as_ref()
                    }));
        }
        if self.document.configuration_revision() != intent.configuration_revision {
            return false;
        }
        if intent.view == View::Profiles {
            return self.library.remote_ready(Kind::Profiles)
                && self.library.remote_revision() == intent.inventory_revision
                && self.profile_selection() == intent.selection;
        }
        if intent.view != View::Config || self.profiles.editor != intent.binding.name {
            return false;
        }
        self.profile_selection() == intent.selection
            && match intent.binding.observed {
                Some(observed) => self.library.host_profile().is_some_and(|doc| {
                    doc.observed == observed && Some(&doc.name) == intent.binding.name.as_ref()
                }),
                None => true, // Explicit reread of the current exact editor name.
            }
    }

    pub(super) fn observe_profile_context(&mut self) {
        let pending = self.job.as_ref().and_then(|job| job.profile.as_ref());
        let valid = self.profiles.intent.as_ref().is_some_and(|intent| {
            self.profile_context(intent, pending.map(|ticket| ticket.operation))
                && if let Some(ticket) = pending {
                    ticket.binding == intent.binding
                        && self.navigation.idle()
                        && !self.navigation.inline_search()
                } else {
                    self.navigation.profile_binding() == Some(&intent.binding)
                        && self
                            .navigation
                            .profile_run_draft()
                            .is_none_or(|run| self.profile_run().as_ref() == Ok(run))
                }
        });
        if !valid {
            self.invalidate_profile_intent();
        }
    }

    fn bind_profile(
        &mut self,
        name: Option<String>,
        observed: Option<OperationId>,
    ) -> Option<Binding> {
        let service = self.snapshot.service_id()?;
        self.profiles.next = self.profiles.next.wrapping_add(1);
        let binding = Binding {
            service,
            intent: self.profiles.next,
            name,
            observed,
        };
        self.profiles.intent = Some(Intent {
            binding: binding.clone(),
            view: self.navigation.view(),
            selection: self.profile_selection(),
            inventory_revision: self.library.remote_revision(),
            configuration_revision: self.document.configuration_revision(),
        });
        Some(binding)
    }

    pub(super) fn profile_bound(&self, binding: &Binding) -> bool {
        self.profiles
            .intent
            .as_ref()
            .is_some_and(|intent| intent.binding == *binding && self.profile_context(intent, None))
    }

    fn expire_profile_observation(&mut self, binding: &Binding) {
        if self.library.host_profile().is_some_and(|doc| {
            Some(doc.observed) == binding.observed && Some(&doc.name) == binding.name.as_ref()
        }) {
            self.library.clear_host_profile();
        }
    }

    fn refresh_profile_inventory(&mut self) {
        self.profiles.inventory_configuration_revision =
            Some(self.document.configuration_revision());
        self.library.request_attached(Kind::Profiles, false);
    }

    fn start_profile(
        &mut self,
        host: &Host,
        binding: Binding,
        operation: Operation,
        request: AttachedProfile,
    ) {
        if !self.profile_bound(&binding)
            || !self.navigation.idle()
            || self.navigation.inline_search()
        {
            self.notice =
                Some("Profile context changed; reopen/read the exact named host profile".into());
            return;
        }
        if self.job.is_some() || self.active.is_some() {
            self.notice = Some("An action is already in progress; nothing submitted".into());
            return;
        }
        self.start(host, Request::AttachedProfile(request));
        if let Some(job) = &mut self.job {
            job.profile = Some(Ticket { binding, operation });
        } else {
            if operation.changes() {
                self.expire_profile_observation(&binding);
            }
            self.invalidate_profile_intent();
        }
    }

    pub(super) fn refresh_profiles(&mut self, host: &Host) {
        self.invalidate_profile_intent();
        if !self.connected || !self.permissions.profiles {
            self.unavailable();
            return;
        }
        if self.navigation.view() == View::Profiles {
            // Refresh this page, not a fresh first page, and never read a row.
            self.library.request_attached(Kind::Profiles, false);
            return;
        }
        if self.navigation.view() != View::Config {
            return;
        }
        let name = self.profiles.editor.clone();
        self.library.clear_host_profile();
        if self.job.is_some() || self.active.is_some() {
            self.notice =
                Some("An action is already in progress; press r again to reread when idle".into());
            return;
        }
        let Some(name) = name else {
            self.notice = Some("Open a named host profile from Profiles first".into());
            return;
        };
        if let Some(binding) = self.bind_profile(Some(name.clone()), None) {
            self.start_profile(host, binding, Operation::Read, AttachedProfile::Read(name));
        }
    }

    pub(super) fn attached_profile_settings(&mut self, host: &Host, action: SettingsAction) {
        let kind = match self.navigation.view() {
            View::Profiles => Kind::Profiles,
            View::Config => Kind::Config,
            _ => {
                self.unavailable();
                return;
            }
        };
        if let SettingsAction::Move(delta) = action {
            let before = self.profile_selection();
            let index = self.library.rows_mut(kind).move_selection(delta);
            if before != self.profile_selection() {
                self.invalidate_profile_intent();
            }
            self.navigation.reveal_library(index);
            return;
        }
        if let Some(reason) = Scope::capture(self).host_settings(action) {
            self.notice = Some(reason.into());
            return;
        }
        if action == SettingsAction::Create {
            if let Some(binding) = self.bind_profile(None, None) {
                self.navigation
                    .form(FormKind::AttachedProfileCreate { binding });
            }
            return;
        }
        if kind == Kind::Profiles && action == SettingsAction::Open {
            let Some(Key::Profile(name)) = self.profile_selection() else {
                return;
            };
            self.library.clear_host_profile();
            if let Some(binding) = self.bind_profile(Some(name.clone()), None) {
                self.start_profile(host, binding, Operation::Read, AttachedProfile::Read(name));
            }
            return;
        }
        let Some(doc) = self.library.host_profile() else {
            self.notice = Some("Open/read the named host profile first".into());
            return;
        };
        let name = doc.name.clone();
        let observed = doc.observed;
        if action == SettingsAction::RunOnce {
            if self.navigation.idle()
                && !self.navigation.inline_search()
                && let Ok(run) = self.profile_run()
                && let Some(binding) = self.bind_profile(Some(name), Some(observed))
            {
                self.navigation
                    .form(FormKind::AttachedProfileRun { binding, run });
                self.notice = None;
            }
            return;
        }
        let value = match self.profile_selection() {
            Some(Key::Setting(key)) => doc
                .rows
                .iter()
                .find(|row| row.key == key)
                .map(|row| (key, row.value.clone().unwrap_or_default())),
            _ => None,
        };
        let Some(binding) = self.bind_profile(Some(name.clone()), Some(observed)) else {
            return;
        };
        match action {
            SettingsAction::Open | SettingsAction::Choose => {
                if let Some((key, value)) = value {
                    self.navigation.form_value(FormKind::AttachedConfigValue { binding, key }, value);
                }
            }
            SettingsAction::Copy => self.navigation.form(FormKind::AttachedProfileCopy { binding }),
            SettingsAction::Validate => self.start_profile(host, binding, Operation::Validate, AttachedProfile::Validate(observed)),
            SettingsAction::Remove => self.navigation.confirm(
                format!("Remove named host profile {name}? No activation or runtime owners are changed. Confirm removal explicitly."),
                Confirmation::Profile { binding, request: AttachedProfile::Remove(observed) },
            ),
            SettingsAction::Unset => {
                if let Some((key, _)) = value {
                    let request = self.library.host_profile().expect("bound profile").change(&key, None);
                    match request {
                        Ok(request) => self.navigation.confirm(
                            format!("Unset {key} in named host profile {name}? The stored value will be removed; no activation."),
                            Confirmation::Profile { binding, request },
                        ),
                        Err(error) => { self.invalidate_profile_intent(); self.notice = Some(error.to_string()); }
                    }
                }
            }
            // Activation/raw/local settings are deliberately absent here.
            _ => { self.invalidate_profile_intent(); self.unavailable(); }
        }
    }

    pub(super) fn submit_profile(&mut self, host: &Host, form: Form) {
        let (binding, permission) = match &form.kind {
            FormKind::AttachedProfileRun { binding, .. } => (binding, SettingsAction::RunOnce),
            FormKind::AttachedProfileCreate { binding } => (binding, SettingsAction::Create),
            FormKind::AttachedProfileCopy { binding } => (binding, SettingsAction::Copy),
            FormKind::AttachedConfigValue { binding, .. } => (binding, SettingsAction::Choose),
            _ => return,
        };
        if !self.profile_bound(binding)
            || matches!(&form.kind, FormKind::AttachedConfigValue { key, .. }
                if self.profile_selection() != Some(Key::Setting(key.clone())))
        {
            self.invalidate_profile_intent();
            self.notice = Some(
                "Profile draft expired; cancel and reopen/read the exact named profile".into(),
            );
            return;
        }
        if let Some(reason) = Scope::capture(self).host_settings(permission) {
            self.notice = Some(reason.into());
            return;
        }
        if let FormKind::AttachedProfileRun { binding, run } = form.kind {
            self.invalidate_profile_intent(); // Consume the original draft, never rebase or replay it.
            if !self.navigation.idle()
                || self.navigation.inline_search()
                || self.profile_run().as_ref() != Ok(&run)
                || form.value.trim().is_empty()
            {
                self.notice = Some("Run draft expired or empty; nothing submitted".into());
                return;
            }
            let Some(observed) = binding.observed else {
                self.unavailable();
                return;
            };
            let prompt = Prompt::from_profile(form.value, observed, run.defaults);
            self.start(
                host,
                Request::Invoke {
                    owner: run.owner,
                    prompt,
                },
            );
            return;
        }
        let request = match &form.kind {
            FormKind::AttachedProfileCreate { .. } | FormKind::AttachedProfileCopy { .. } => {
                if !crate::control_host::profile::valid_name(&form.value) {
                    Err(
                        "New profile name must be a bounded lowercase name; no overwrite"
                            .to_owned(),
                    )
                } else if permission == SettingsAction::Create {
                    Ok((
                        Operation::Create,
                        AttachedProfile::Create(form.value.clone()),
                    ))
                } else if let Some(observed) = binding.observed {
                    Ok((
                        Operation::Copy,
                        AttachedProfile::Copy {
                            observed,
                            name: form.value.clone(),
                        },
                    ))
                } else {
                    Err("Copy observation expired; reopen/read the source profile".into())
                }
            }
            FormKind::AttachedConfigValue { key, .. } => self
                .library
                .host_profile()
                .expect("bound document")
                .change(key, Some(&form.value))
                .map(|request| (Operation::Update, request))
                .map_err(|error| error.to_string()),
            _ => return,
        };
        match request {
            Ok((operation, request)) => {
                self.start_profile(host, binding.clone(), operation, request)
            }
            Err(message) => {
                self.navigation.restore_form(form);
                self.notice = Some(format!("{message}; nothing submitted"));
            }
        }
    }

    pub(super) fn confirm_profile(
        &mut self,
        host: &Host,
        binding: Binding,
        request: AttachedProfile,
    ) {
        let action = match &request {
            AttachedProfile::Remove(observed) if Some(*observed) == binding.observed => {
                SettingsAction::Remove
            }
            AttachedProfile::Update {
                observed,
                value: None,
                key,
            } if Some(*observed) == binding.observed
                && self.profile_selection() == Some(Key::Setting(key.clone())) =>
            {
                SettingsAction::Unset
            }
            _ => {
                self.unavailable();
                return;
            }
        };
        if let Some(reason) = Scope::capture(self).host_settings(action) {
            self.notice = Some(reason.into());
            return;
        }
        let operation = if action == SettingsAction::Remove {
            Operation::Remove
        } else {
            Operation::Update
        };
        self.start_profile(host, binding, operation, request);
    }

    pub(super) fn finish_profile(
        &mut self,
        ticket: Ticket,
        result: std::result::Result<Completed, zerogravity::runtime::text::ServiceError>,
    ) {
        let current = self.profiles.intent.as_ref().is_some_and(|intent| {
            intent.binding == ticket.binding
                && self.profile_context(intent, Some(ticket.operation))
                && self.navigation.idle()
                && !self.navigation.inline_search()
        });
        // Expire the original write authority even if UI delivery was given
        // up (including pre-admission failures). Compute context first, and
        // never erase a newer observation of the same named profile.
        if ticket.operation.changes() {
            self.expire_profile_observation(&ticket.binding);
        }
        if !current {
            return;
        }
        self.invalidate_profile_intent();
        if ticket.operation == Operation::Read {
            match result {
                Ok(Completed::Profile(doc))
                    if Some(&doc.name) == ticket.binding.name.as_ref()
                        && doc.observed.service_id() == ticket.binding.service =>
                {
                    self.profiles.editor = Some(doc.name.clone());
                    self.library.show_host_profile(doc);
                    self.navigation.open(View::Config);
                    self.navigation.focus_main();
                    self.notice = Some(
                        "Named host profile observed; stored edits only, no activation".into(),
                    );
                }
                Err(error) => {
                    self.notice = Some(format!(
                        "Read profile failed: {error}; explicitly reopen/read to retry"
                    ))
                }
                _ => {
                    self.notice = Some(
                        "Named profile observation unavailable; explicitly reopen/read to retry"
                            .into(),
                    )
                }
            }
            return;
        }
        match result {
            Ok(Completed::Message(message)) => {
                match ticket.operation {
                    Operation::Create | Operation::Copy => {
                        self.refresh_profile_inventory();
                        self.notice = Some(format!("{message}; Profiles inventory refreshed, never activated. Explicitly open/read a named profile."));
                    }
                    Operation::Remove => {
                        // Message also covers a detach/unknown outcome. Do not
                        // infer success from English text: abandon this editor
                        // and show the original result beside fresh inventory.
                        self.profiles.editor = None;
                        self.navigation.open(View::Profiles);
                        self.navigation.focus_main();
                        self.refresh_profile_inventory();
                        self.notice = Some(format!("{message}; returned to Profiles for a fresh inventory; no activation"));
                    }
                    Operation::Validate => self.notice = Some(message),
                    _ => self.notice = Some(format!("{message}; reopen/read the named profile before another edit")),
                }
            }
            Err(error) => self.notice = Some(format!("Profile action failed: {error}; explicitly reopen/read before retrying; nothing replayed")),
            _ => self.notice = Some("Profile outcome unavailable; explicitly reopen/read before retrying; nothing replayed".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{host, view};
    use super::*;

    #[test]
    fn late_named_read_cannot_replace_same_name_intent_after_reconnect() {
        let mut app = view::tests::attached_app();
        app.permissions.profiles = true;
        app.navigation.open(View::Config);
        app.profiles.editor = Some("review".into());
        let old = app.bind_profile(Some("review".into()), None).unwrap();
        assert!(app.profile_bound(&old));

        // Exercise the real connection-loss/reconnect path, with the exact
        // same Service and editor name on both sides of the interruption.
        assert!(!app.observed(Err(zerogravity::Error::State("disconnected".into()))));
        assert!(app.profiles.editor.is_none());
        assert!(app.observed(Ok(
            host::Snapshot::attached(host::tests::portable()).unwrap()
        )));
        app.profiles.editor = Some("review".into());
        let current = app.bind_profile(Some("review".into()), None).unwrap();
        assert!(app.profile_bound(&current));
        app.notice = Some("new explicit read pending".into());
        let observed = serde_json::from_value(serde_json::json!({
            "service": old.service, "sequence": 71,
        }))
        .unwrap();
        app.finish_profile(
            Ticket {
                binding: old,
                operation: Operation::Read,
            },
            Ok(Completed::Profile(Box::new(
                crate::control_host::profile::Document {
                    name: "review".into(),
                    observed,
                    exists: true,
                    valid: true,
                    rows: Vec::new(),
                    warning: None,
                },
            ))),
        );

        assert_eq!(app.navigation.view(), View::Config);
        assert_eq!(app.notice.as_deref(), Some("new explicit read pending"));
        assert!(
            app.profile_bound(&current),
            "late result consumed a newer intent"
        );
        assert!(app.library.host_profile().is_none());
        assert!(
            app.job.is_none(),
            "late completion scheduled another request"
        );
    }
}
