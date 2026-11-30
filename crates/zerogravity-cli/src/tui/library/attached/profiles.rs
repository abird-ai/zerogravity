//! Named-profile observations only. No client paths, raw documents or effects.
use super::{Key, Kind, Library, Row};
use crate::control_host::profile;
use zerogravity::client::adapter::ProfilePage;

pub(super) fn inventory_rows(page: &ProfilePage) -> Vec<Row> {
    page.entries
        .iter()
        .map(|name| {
            let active = name == &page.active;
            Row {
                key: Key::Profile(name.clone()),
                title: name.clone(),
                annotation: active.then(|| "Active on original host".into()),
                details: vec!["Original host named profile · opening does not activate it".into()],
                technical: vec![],
            }
        })
        .collect()
}

fn preview(value: &str) -> String {
    let flat = value.replace('\n', " ");
    let mut shown: String = flat.chars().take(100).collect();
    if flat.chars().count() > 100 {
        shown.push('…');
    }
    shown
}

fn document_rows(document: &profile::Document) -> Vec<Row> {
    document
        .rows
        .iter()
        .map(|setting| {
            let shown = setting
                .value
                .as_deref()
                .map_or_else(|| "[withheld]".into(), preview);
            let mut details = vec![
                if setting.explicit {
                    "Explicit value".into()
                } else {
                    "Inherited / built-in".into()
                },
                if setting.value.is_none() {
                    "Value withheld · unavailable as editor input, not unset".into()
                } else if setting.editable && document.valid {
                    "Typed host value · original validation applies".into()
                } else {
                    "Read-only value".into()
                },
            ];
            if !document.valid {
                details.push("Invalid document · setting edits unavailable".into());
            }
            Row {
                key: Key::Setting(setting.key.clone()),
                title: format!("{} = {shown}", setting.key),
                annotation: Some(if !document.valid {
                    "Invalid document".into()
                } else if setting.value.is_none() {
                    "Withheld".into()
                } else if setting.explicit {
                    "Explicit".into()
                } else {
                    "Inherited".into()
                }),
                details,
                technical: vec![
                    format!("Origin: {}", setting.origin),
                    // Only the shared safe projection may supply a value here.
                    setting.value.as_ref().map_or_else(
                        || "YAML value: withheld".into(),
                        |value| format!("YAML value: {value}"),
                    ),
                ],
            }
        })
        .collect()
}

impl Library {
    // The original host selection outlives a page invalidation, not a disconnect.
    pub fn host_profile_active(&self) -> Option<&str> {
        self.remote.as_ref()?.profile_active.as_deref()
    }

    /// Independent named-profile page: (has exact after, has usable next).
    pub fn profile_page(&self) -> (bool, bool) {
        self.remote.as_ref().map_or((false, false), |state| {
            (
                state.profile_after.is_some(),
                self.remote_ready(Kind::Profiles) && state.profile_next.is_some(),
            )
        })
    }

    /// `false` requests the first page. Refresh the current page with
    /// `request_attached(Kind::Profiles, false)`; `true` there also resets it.
    pub fn page_profiles(&mut self, next: bool) {
        if !self.remote_available(Kind::Profiles) {
            self.fail_attached(Kind::Profiles);
            return;
        }
        let Some(state) = &mut self.remote else {
            return;
        };
        if next {
            if !state.profiles_ready {
                return;
            }
            let Some(after) = state.profile_next.clone() else {
                return;
            };
            state.profile_after = Some(after);
        } else {
            state.profile_after = None;
        }
        self.request_attached(Kind::Profiles, false);
    }

    /// The safe document and its original operation identity are the only
    /// attached form authority. A local Snapshot/Target is never substituted.
    pub fn host_profile(&self) -> Option<&profile::Document> {
        if !self.remote_ready(Kind::Config) {
            return None;
        }
        self.remote.as_ref()?.profile.as_deref()
    }

    /// Accept only a shared safe named-document projection for this Service.
    /// Invalid documents remain observable (with a warning), not editable.
    pub fn show_host_profile(&mut self, document: Box<profile::Document>) {
        self.clear_host_profile();
        let Some(state) = &mut self.remote else {
            return;
        };
        if !state.control.profile_management_available()
            || document.observed.service_id() != state.control.client.service_id()
            || !profile::valid_name(&document.name)
        {
            self.config_notice = Some(
                "Named host profile observation unavailable; open it again from Profiles.".into(),
            );
            return;
        }
        self.config.set_query(String::new());
        self.config.replace(document_rows(&document));
        self.config_notice = Some(if !document.valid {
            "Invalid host document · repair on the original host".into()
        } else if !document.exists {
            "Host built-in defaults · no stored document".into()
        } else {
            "Named host document · safe typed values only".into()
        });
        state.profile = Some(document);
    }

    pub fn clear_host_profile(&mut self) {
        if self.remote.is_none() {
            return;
        }
        self.clear_attached(Kind::Config, None);
    }
}
