//! Root-free attached drafts. Actions owns all work/receipts; this module keeps
//! only UI intent, a matching revision pin, and text for the last original result.
use super::{
    App, Host,
    library::{Key, Kind, Shelf},
    view::{Confirmation, Form, FormKind, View},
    work::{Completed, Request},
};
use zerogravity::client::{
    OperationId,
    adapter::{AcquisitionPreview, AcquisitionProvider, AcquisitionRequest, ManagementOutcome},
};

const NO_QUANT: &str = "GGUF quant is unavailable on this host; draft retained";

fn parse_draft(yaml: &str) -> Result<AcquisitionRequest, String> {
    serde_yaml::from_str(yaml)
        .map_err(|error| format!("Invalid AcquisitionRequest YAML: {error}; nothing submitted"))
}

/// Switch only the selector. Neither derive a tag from a path nor choose a file from a tag.
pub(super) fn switched_yaml(yaml: &str, quant_available: bool) -> Result<(String, usize), String> {
    use AcquisitionRequest::{Catalog, Files, Quant};
    let request = match parse_draft(yaml)? {
        Files {
            provider,
            repository,
            revision,
            subfolder,
            ..
        } if quant_available => Quant {
            provider,
            repository,
            revision,
            subfolder,
            tag: String::new(),
        },
        Files { .. } => return Err(NO_QUANT.into()),
        Quant {
            provider,
            repository,
            revision,
            subfolder,
            ..
        } => Files {
            provider,
            repository,
            revision,
            subfolder,
            paths: Vec::new(),
        },
        Catalog { .. } => {
            return Err(
                "Only Files and GGUF quant selectors can be switched; catalog draft retained"
                    .into(),
            );
        }
    };
    let yaml = serde_yaml::to_string(&request).map_err(|error| error.to_string())?;
    // Match only a complete top-level field in our generated YAML, never user text.
    let caret = ["\ntag: ''\n", "\ntag: \"\"\n"]
        .into_iter()
        .find_map(|field| yaml.find(field).map(|at| at + "\ntag: ".len() + 1))
        .unwrap_or(yaml.len());
    Ok((yaml, caret))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Binding {
    pub service: u64,
    pub intent: u64,
    pub edit: u64,
}

#[derive(Default)]
pub(super) struct Drafts {
    next: u64,
    intent: Option<Intent>,
    // Bounded presentation, not another retained receipt or replay queue.
    pub result: Vec<String>,
    result_binding: Option<Binding>,
}
struct Intent {
    binding: Binding,
    view: View,
    selection: Option<(u64, u64, Key)>,
    pin: Option<Pin>,
}
struct Pin {
    request: AcquisitionRequest,
    revision: String,
    operation: OperationId,
}
pub(super) struct Ticket {
    binding: Binding,
    // Only previews need the original typed request for pin provenance.
    preview: Option<(AcquisitionRequest, bool)>,
}
impl Drafts {
    pub fn disconnect(&mut self) {
        self.intent = None;
    }
    pub fn preview(&self, binding: Binding) -> &[String] {
        if self.result_binding == Some(binding) {
            &self.result
        } else {
            &[]
        }
    }
}
impl App {
    fn acquisition_context(&self, intent: &Intent) -> bool {
        self.permissions.attached
            && self.connected
            && self.snapshot.service_id() == Some(intent.binding.service)
            && self.navigation.view() == intent.view
            && match intent.view {
                View::Downloads => true, // Deliberately independent of inventory/download grants.
                View::Models => {
                    self.library.shelf == Shelf::Catalog
                        && intent.selection.is_some()
                        && intent.selection == self.model_selection()
                }
                _ => false,
            }
    }
    fn acquisition_bound(&self, binding: Binding) -> bool {
        self.acquisition
            .intent
            .as_ref()
            .is_some_and(|intent| intent.binding == binding && self.acquisition_context(intent))
    }
    pub(super) fn observe_acquisition_context(&mut self) {
        let binding = self.navigation.acquisition_binding();
        let valid = self.acquisition.intent.as_ref().is_some_and(|intent| {
            self.acquisition_context(intent)
                && binding.is_some_and(|binding| {
                    binding.service == intent.binding.service
                        && binding.intent == intent.binding.intent
                })
        });
        if !valid {
            self.acquisition.intent = None;
        } else if let (Some(intent), Some(binding)) = (&mut self.acquisition.intent, binding)
            && intent.binding != binding
        {
            intent.binding = binding;
            intent.pin = None;
        }
    }

    pub(super) fn stage_acquisition(&mut self) {
        if !self.connected || !(self.permissions.preview_acquisition || self.permissions.acquire) {
            self.unavailable();
            return;
        }
        if self.job.is_some() || self.active.is_some() {
            self.notice = Some("An action is already in progress; nothing staged".into());
            return;
        }
        let Some(service) = self.snapshot.service_id() else {
            self.unavailable();
            return;
        };
        let view = self.navigation.view();
        let (request, selection) = match view {
            View::Downloads => (
                AcquisitionRequest::Files {
                    provider: AcquisitionProvider::HuggingFace,
                    repository: String::new(),
                    revision: "main".into(),
                    paths: Vec::new(),
                    subfolder: None,
                },
                None,
            ),
            View::Models
                if self.library.shelf == Shelf::Catalog
                    && self.library.remote_ready(Kind::Models) =>
            {
                let Some(request) = self.library.acquisition_seed() else {
                    self.unavailable();
                    return;
                };
                (request, self.model_selection())
            }
            _ => {
                self.unavailable();
                return;
            }
        };
        let value = match serde_yaml::to_string(&request) {
            Ok(value) => value,
            Err(error) => {
                self.notice = Some(error.to_string());
                return;
            }
        };
        self.acquisition.next = self.acquisition.next.wrapping_add(1);
        let binding = Binding {
            service,
            intent: self.acquisition.next,
            edit: 0,
        };
        self.acquisition.intent = Some(Intent {
            binding,
            view,
            selection,
            pin: None,
        });
        self.navigation
            .form_value(FormKind::Acquisition { binding }, value);
        self.notice = None;
    }

    pub(super) fn switch_acquisition(&mut self) {
        if !self
            .navigation
            .acquisition_binding()
            .is_some_and(|binding| self.acquisition_bound(binding))
        {
            self.notice = Some("Draft context changed; nothing switched".into());
            return;
        }
        self.notice = self
            .navigation
            .switch_acquisition(self.permissions.acquisition_quant)
            .err();
    }

    fn acquisition_form(
        &self,
        form: &Form,
    ) -> std::result::Result<(Binding, AcquisitionRequest), String> {
        let FormKind::Acquisition { binding } = &form.kind else {
            return Err("Not an acquisition draft; nothing submitted".into());
        };
        if !self.acquisition_bound(*binding) {
            return Err("Draft context changed; discard and reopen on the intended Service".into());
        }
        if self.job.is_some() || self.active.is_some() {
            return Err("An action is already in progress; draft retained".into());
        }
        let request = parse_draft(&form.value)?;
        if !self.permissions.supports_selector(&request) {
            return Err(NO_QUANT.into());
        }
        Ok((*binding, request))
    }

    pub(super) fn preview_acquisition(&mut self, host: &Host, form: Form, offline: bool) {
        let staged = self.acquisition_form(&form).and_then(|(binding, request)| {
            if !(if offline {
                self.permissions.preview_acquisition
            } else {
                self.permissions.online_acquisition_preview
            }) {
                return Err(
                    "This metadata preview is not granted by the host; draft retained".into(),
                );
            }
            Request::preview_acquisition(request, offline)
                .map(|request| (binding, request))
                .map_err(|error| format!("{error}; nothing submitted"))
        });
        self.navigation.restore_form(form);
        let (binding, request) = match staged {
            Ok(value) => value,
            Err(message) => {
                self.notice = Some(message);
                return;
            }
        };
        let Request::PreviewAcquisition {
            request: selected, ..
        } = &request
        else {
            unreachable!()
        };
        let ticket = Ticket {
            binding,
            preview: Some((selected.clone(), offline)),
        };
        if let Some(intent) = &mut self.acquisition.intent {
            intent.pin = None;
        }
        self.start(host, request);
        if let Some(job) = &mut self.job {
            job.acquisition = Some(ticket);
            self.notice = Some(
                if offline {
                    "Offline metadata preview in progress; no pull. Esc discards UI delivery."
                } else {
                    "Online metadata preview in progress; no pull. Esc discards UI delivery."
                }
                .into(),
            );
        }
    }

    pub(super) fn review_acquisition(&mut self, form: Form) {
        let staged = self.acquisition_form(&form).and_then(|(binding, mut request)| {
            if !self.permissions.acquire {
                return Err("Acquisition is not granted; metadata preview remains available".into());
            }
            // Only the matching native preview may turn this mutable draft into
            // an immutable pull. Unresolved offline metadata never creates a pin.
            let pin = self.acquisition.intent.as_ref().and_then(|intent| intent.pin.as_ref())
                .filter(|pin| pin.request == request && pin.operation.service_id() == binding.service);
            let pinned_by = pin.map(|pin| pin.operation);
            if let (Some(pin), AcquisitionRequest::Files { revision, .. } | AcquisitionRequest::Quant { revision, .. }) = (pin, &mut request) {
                *revision = pin.revision.clone();
            }
            // Acquire-only users may directly review an immutable selector;
            // no preview permission, inventory or local policy is assumed here.
            let request = crate::control_host::work::acquisition_grammar::validate(request, true)
                .map_err(|error| format!("{error}; draft retained"))?;
            let yaml = serde_yaml::to_string(&request).map_err(|error| error.to_string())?;
            let mut question = format!(
                "Pull this exact request on original Service {}?\nHost policy and payload-hold rules revalidate. No load or run follows.\n\n{yaml}",
                binding.service
            );
            if let Some(operation) = pinned_by {
                question.push_str(&format!("\nRevision from original Service {} operation {}.\n", operation.service_id(), operation.sequence()));
            }
            if self.acquisition.result_binding == Some(binding) {
                question.push('\n');
                question.push_str(&self.acquisition.result.join("\n"));
            }
            question.push_str("\n\nOnly lowercase y confirms. Enter/click do not consent; n/Esc discards.");
            Ok((binding, request, question))
        });
        match staged {
            Ok((binding, request, question)) => {
                self.navigation
                    .confirm(question, Confirmation::Acquisition { binding, request });
                self.notice = None;
            }
            Err(message) => {
                self.navigation.restore_form(form);
                self.notice = Some(message);
            }
        }
    }

    pub(super) fn acquire(&mut self, host: &Host, binding: Binding, request: AcquisitionRequest) {
        // The confirmation modal has just been consumed. Recheck intent/context,
        // then consume it even on failure: there is no stored consent or replay.
        let valid = self.acquisition_bound(binding)
            && self.permissions.acquire
            && self.permissions.supports_selector(&request);
        self.acquisition.intent = None;
        if !valid || self.job.is_some() || self.active.is_some() {
            self.notice = Some(
                "Consent context changed or action busy; reopen and review, nothing submitted"
                    .into(),
            );
            return;
        }
        let request = match Request::acquire(request) {
            Ok(request) => request,
            Err(error) => {
                self.notice = Some(error.to_string());
                return;
            }
        };
        let ticket = Ticket {
            binding,
            preview: None,
        };
        self.start(host, request);
        if let Some(job) = &mut self.job {
            job.acquisition = Some(ticket);
        }
        // Neither submission nor completion navigates away from the user's view.
    }

    pub(super) fn finish_acquisition(
        &mut self,
        ticket: Ticket,
        native_id: u64,
        result: std::result::Result<Completed, zerogravity::runtime::text::ServiceError>,
    ) {
        let title = if ticket.preview.is_some() {
            "Acquisition preview"
        } else {
            "Acquisition"
        };
        let mut lines = vec![format!("{title} · native action {native_id}")];
        let status = match result {
            Ok(Completed::Acquisition {
                operation_id,
                outcome,
            }) => {
                lines.push(format!(
                    "Original Service {} · operation {}",
                    operation_id.service_id(),
                    operation_id.sequence()
                ));
                describe(&outcome, &mut lines);
                if operation_id.service_id() == ticket.binding.service
                    && self.acquisition_bound(ticket.binding)
                    && self.navigation.acquisition_binding() == Some(ticket.binding)
                    && let (
                        Some((
                            request @ (AcquisitionRequest::Files { .. }
                            | AcquisitionRequest::Quant { .. }),
                            false,
                        )),
                        ManagementOutcome::PullPreview(AcquisitionPreview::Resolved {
                            revision,
                            ..
                        }),
                    ) = (ticket.preview, &*outcome)
                    && let Some(intent) = &mut self.acquisition.intent
                {
                    // Shared acquisition_matches already validated the original
                    // outcome's grammar and revision. UI adds intent ownership only.
                    intent.pin = Some(Pin {
                        request,
                        revision: revision.clone(),
                        operation: operation_id,
                    });
                }
                let status = match &*outcome {
                    ManagementOutcome::PullPreview(AcquisitionPreview::UnresolvedOffline) => {
                        "Offline preview unresolved (no pin)"
                    }
                    ManagementOutcome::PullPreview(_) => "Acquisition preview ready",
                    ManagementOutcome::Acquired(_) => "Acquisition completed",
                    _ => "Unexpected acquisition outcome",
                };
                format!(
                    "{status} · Service {} operation {}",
                    operation_id.service_id(),
                    operation_id.sequence()
                )
            }
            Ok(Completed::Message(message)) => {
                lines.push(format!(
                    "Intended Service {} · original operation not observed",
                    ticket.binding.service
                ));
                lines.extend(message.lines().map(str::to_owned));
                lines.push(
                    "Do not replay automatically; inspect the original host before retrying."
                        .into(),
                );
                format!(
                    "{title} · original outcome not observed · intended Service {}",
                    ticket.binding.service
                )
            }
            Err(error) => {
                lines.push(format!(
                    "Intended Service {} · {title} failed: {error}",
                    ticket.binding.service
                ));
                lines.push("No automatic retry. Discard and review again if the connection was interrupted.".into());
                format!(
                    "{title} failed · intended Service {} · native action {native_id}",
                    ticket.binding.service
                )
            }
            Ok(_) => {
                lines.push(
                    "Unexpected original outcome; no revision pin or consent retained".into(),
                );
                format!(
                    "Unexpected {title} outcome · intended Service {}",
                    ticket.binding.service
                )
            }
        };
        self.notice = Some(format!("{status} · Downloads / D: full result"));
        self.acquisition.result_binding = Some(ticket.binding);
        self.acquisition.result = lines;
    }
}

fn describe(outcome: &ManagementOutcome, lines: &mut Vec<String>) {
    let withheld =
        |value: &Option<String>| value.as_deref().unwrap_or("withheld by host").to_owned();
    match outcome {
        ManagementOutcome::PullPreview(AcquisitionPreview::UnresolvedOffline) => {
            lines.push("Offline metadata unresolved; no usable revision pin, no pull.".into());
        }
        ManagementOutcome::PullPreview(AcquisitionPreview::Catalog {
            repository,
            revision,
            snapshot,
            total_bytes,
        }) => {
            lines.extend([
                format!("Catalog repository: {}", withheld(repository)),
                format!("Revision: {revision}"),
                format!("Snapshot: {snapshot}"),
                format!("Total bytes: {total_bytes}"),
                "Files: not reported".into(),
            ]);
        }
        ManagementOutcome::PullPreview(AcquisitionPreview::Resolved {
            revision,
            total_bytes,
            maximum_bytes,
            file_count,
            files,
        }) => {
            lines.extend([
                format!("Resolved revision: {revision}"),
                format!(
                    "Total bytes: {}",
                    total_bytes.map_or_else(|| "not reported".into(), |bytes| bytes.to_string())
                ),
                format!("Maximum bytes: {maximum_bytes}"),
                format!("Files: {file_count}"),
            ]);
            if let Some(files) = files {
                lines.extend(files.iter().map(|file| format!("  {file}")));
            } else {
                lines.push("File paths: withheld by host".into());
            }
        }
        ManagementOutcome::Acquired(value) => {
            lines.extend([
                format!("Snapshot: {}", value.snapshot),
                format!("Selector: {}", value.selector),
                format!("Provider: {}", withheld(&value.provider)),
                format!("Repository: {}", withheld(&value.repository)),
                format!("Revision: {}", value.revision),
                format!("Total bytes: {}", value.total_bytes),
                format!("Files: {} (paths not reported)", value.files),
            ]);
        }
        _ => lines.push("Unexpected acquisition outcome".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{host, view::Action};
    use super::*;
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

    fn draft() -> (App, Binding, AcquisitionRequest) {
        let mut app = super::super::view::tests::attached_app();
        app.permissions.preview_acquisition = true;
        app.permissions.online_acquisition_preview = true;
        app.permissions.acquire = true;
        app.navigation.open(View::Downloads);
        app.stage_acquisition();
        let binding = app.navigation.acquisition_binding().unwrap();
        let request = AcquisitionRequest::Files {
            provider: AcquisitionProvider::HuggingFace,
            repository: "owner/repo".into(),
            revision: "main".into(),
            paths: vec!["model.gguf".into()],
            subfolder: None,
        };
        app.navigation.form_value(
            FormKind::Acquisition { binding },
            serde_yaml::to_string(&request).unwrap(),
        );
        (app, binding, request)
    }

    fn online_preview(app: &mut App, binding: Binding, request: AcquisitionRequest) {
        let operation_id = serde_json::from_value(serde_json::json!({
            "service": binding.service, "sequence": 9007199254740995u64,
        }))
        .unwrap();
        app.finish_acquisition(
            Ticket {
                binding,
                preview: Some((request, false)),
            },
            7,
            Ok(Completed::Acquisition {
                operation_id,
                outcome: Box::new(ManagementOutcome::PullPreview(
                    AcquisitionPreview::Resolved {
                        revision: "a".repeat(40),
                        total_bytes: Some(123),
                        maximum_bytes: 456,
                        file_count: 1,
                        files: None,
                    },
                )),
            }),
        );
    }

    #[test]
    fn f2_switch_is_local_preserves_scope_and_requires_an_explicit_selector() {
        use AcquisitionRequest::{Files, Quant};
        let (mut app, binding, _) = draft();
        let files = Files {
            provider: AcquisitionProvider::Github,
            repository: "Owner/Repo".into(),
            revision: "refs/tags/MyRev".into(),
            subfolder: Some("models/GGUF".into()),
            paths: vec!["model-Q4_K_M.gguf".into()],
        };
        let yaml = serde_yaml::to_string(&files).unwrap();
        app.navigation
            .form_value(FormKind::Acquisition { binding }, yaml.clone());
        let switch = |app: &mut App| {
            assert_eq!(
                app.navigation
                    .key(KeyEvent::new(KeyCode::F(2), KeyModifiers::NONE)),
                Action::SwitchAcquisition
            );
            app.switch_acquisition();
            app.observe_acquisition_context();
        };
        let review_form = |app: &mut App| {
            let Action::ReviewAcquisition(form) = app
                .navigation
                .key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL))
            else {
                panic!("expected editable draft");
            };
            form
        };
        switch(&mut app); // No negotiated capability: not even a local conversion.
        assert_eq!(app.notice.as_deref(), Some(NO_QUANT));
        let form = review_form(&mut app);
        assert_eq!(form.value, yaml);
        app.navigation.restore_form(form);
        app.permissions.acquisition_quant = true;
        online_preview(&mut app, binding, files);
        assert!(app.acquisition.intent.as_ref().unwrap().pin.is_some());
        switch(&mut app);
        assert!(app.acquisition.intent.as_ref().unwrap().pin.is_none());
        let quant_binding = app.navigation.acquisition_binding().unwrap();
        assert_ne!(binding, quant_binding);
        for c in "Q4_K_M".chars() {
            assert_eq!(
                app.navigation
                    .key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)),
                Action::Redraw
            );
        }
        app.observe_acquisition_context();
        let form = review_form(&mut app);
        let Quant {
            provider,
            repository,
            revision,
            subfolder,
            tag,
        } = parse_draft(&form.value).unwrap()
        else {
            panic!("quant draft");
        };
        assert_eq!(provider, AcquisitionProvider::Github);
        assert_eq!(repository, "Owner/Repo");
        assert_eq!(revision, "refs/tags/MyRev");
        assert_eq!(subfolder.as_deref(), Some("models/GGUF"));
        assert_eq!(tag, "Q4_K_M");
        app.navigation.restore_form(form);
        switch(&mut app);
        assert_ne!(app.navigation.acquisition_binding(), Some(quant_binding));
        assert_eq!(
            parse_draft(&review_form(&mut app).value).unwrap(),
            Files {
                provider,
                repository,
                revision,
                subfolder,
                paths: vec![]
            }
        );
        assert!(app.job.is_none() && app.active.is_none());
    }

    #[test]
    fn late_preview_cannot_pin_or_replace_an_edited_or_dismissed_draft() {
        for discard in [false, true] {
            let (mut app, binding, request) = draft();
            if discard {
                app.navigation
                    .key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
            } else {
                assert!(app.navigation.paste("\n"));
            }
            app.observe_acquisition_context();
            let current = app.navigation.acquisition_binding();
            assert_ne!(current, Some(binding));
            online_preview(&mut app, binding, request);
            assert_eq!(app.navigation.acquisition_binding(), current);
            assert!(
                app.acquisition
                    .intent
                    .as_ref()
                    .is_none_or(|intent| intent.pin.is_none())
            );
            let report = app.acquisition.result.join("\n");
            assert!(
                report.contains(&binding.service.to_string())
                    && report.contains("9007199254740995")
            );
            assert!(
                report.contains("File paths: withheld by host") && !report.contains("model.gguf")
            );
        }
    }

    #[test]
    fn floating_quant_review_uses_only_the_matching_online_pin() {
        let (mut app, binding, _) = draft();
        let request = |tag: &str, revision: &str| AcquisitionRequest::Quant {
            provider: AcquisitionProvider::HuggingFace,
            repository: "owner/repo".into(),
            revision: revision.into(),
            tag: tag.into(),
            subfolder: Some("GGUF".into()),
        };
        let form = |tag: &str| Form {
            kind: FormKind::Acquisition { binding },
            value: serde_yaml::to_string(&request(tag, "main")).unwrap(),
        };
        assert_eq!(app.acquisition_form(&form("Q4_K_M")).unwrap_err(), NO_QUANT);
        app.permissions.acquisition_quant = true;
        app.navigation.restore_form(form("Q4_K_M"));
        online_preview(&mut app, binding, request("Q4_K_M", "main"));
        app.review_acquisition(form("Q5_K_M"));
        assert!(app.notice.as_deref().unwrap().contains("draft retained"));
        app.review_acquisition(form("Q4_K_M"));
        assert_eq!(
            app.navigation
                .key(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE)),
            Action::Confirmed(Confirmation::Acquisition {
                binding,
                request: request("Q4_K_M", &"a".repeat(40))
            })
        );
        assert!(app.job.is_none() && app.active.is_none());
    }

    #[test]
    fn disconnect_reconnect_and_navigation_revoke_even_already_captured_consent() {
        let service = zerogravity::Service::embedded_blocking().unwrap();
        let host = Host::Embedded(service.client());
        for disconnect in [true, false] {
            let (mut app, binding, mut request) = draft();
            if let AcquisitionRequest::Files { revision, .. } = &mut request {
                *revision = "a".repeat(40);
            }
            app.review_acquisition(Form {
                kind: FormKind::Acquisition { binding },
                value: serde_yaml::to_string(&request).unwrap(),
            });
            let Action::Confirmed(Confirmation::Acquisition { binding, request }) = app
                .navigation
                .key(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE))
            else {
                panic!("exact consent");
            };
            if disconnect {
                app.observed(Err(zerogravity::Error::State(
                    "connection interrupted".into(),
                )));
                app.observed(host::Snapshot::attached(host::tests::portable()));
            } else {
                app.navigation.open(View::Home);
                app.observe_acquisition_context();
                app.navigation.open(View::Downloads);
            }
            app.acquire(&host, binding, request);
            assert!(app.job.is_none() && app.active.is_none());
            assert!(
                app.notice
                    .as_deref()
                    .unwrap()
                    .contains("Consent context changed")
            );
        }
        service.shutdown_blocking().unwrap();
    }
}
