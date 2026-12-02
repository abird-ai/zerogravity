//! Explicit browser policy projection over the original ConfigFile snapshot.
//! Native-only values are neither disclosed nor writable through this seam.
use super::Shared;
use crate::control_host::{
    Target,
    profile::{
        self as safe_profile, change_value, editable_existing, encode, project_row, safe_document,
        valid_name as profile,
    },
    settings::{self, Action, Snapshot},
};
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
use crate::control_host::{
    profile::{RunDefaults, lookup, run_defaults},
    work::Prompt,
};
use serde::Deserialize;
use serde_json::{Value, json};
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
use serde_yaml::Value as Yaml;
use zerogravity::{Error, Result};

pub(super) type Observed = Option<(String, Snapshot)>;

pub(super) fn target(name: &str, shared: &Shared) -> Option<Target> {
    if name == "@active" {
        Some(shared.selection.snapshot().target)
    } else if profile(name) {
        Target::profile(name).ok()
    } else {
        None
    }
}
pub(super) fn profiles(shared: &Shared) -> Result<Value> {
    Ok(json!({
        "profiles": settings::profiles()?,
        "active": shared.selection.snapshot().target.profile,
    }))
}

fn new_snapshot() -> Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes)
        .map_err(|_| Error::State("configuration observation identity".into()))?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}

pub(super) fn valid_snapshot(token: &str) -> bool {
    token.len() == 32
        && token
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn policy_status(error: Error) -> &'static str {
    match error {
        Error::Unsupported(_) => "403 Forbidden",
        _ => "400 Bad Request",
    }
}

pub(super) fn observe(shared: &Shared, target: Target) -> Result<Value> {
    let observed = settings::observe(target)?;
    let valid = observed.warning.is_none();
    let raw = if let Some(node) = &observed.node {
        if safe_document(node, "") {
            Some(encode(node)?)
        } else {
            None
        }
    } else {
        None
    };
    let rows = observed
        .rows
        .into_iter()
        .map(|row| {
            let projected = project_row(row.key, &row.value, row.explicit, &row.origin, true);
            let mut value = json!(projected);
            value["help"] = json!(row.help);
            value
        })
        .collect::<Vec<_>>();
    let active = shared.selection.snapshot().target;
    let selected = &observed.snapshot.target;
    let is_active = selected.path == active.path;
    let removable = selected
        .profile
        .as_deref()
        .is_some_and(|name| name != "default")
        && !is_active;
    let exists = observed.snapshot.exists();
    let name = selected.profile.clone();
    let mut retained = shared
        .config_snapshot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !retained
        .as_ref()
        .is_some_and(|(_, snapshot)| snapshot == &observed.snapshot)
    {
        *retained = Some((new_snapshot()?, observed.snapshot));
    }
    let token = &retained.as_ref().expect("retained snapshot").0;
    Ok(
        json!({"snapshot": token, "profile": name, "active": is_active, "exists": exists,
        "removable": removable, "valid": valid, "raw": raw, "rows": rows,
        "warning": (!valid).then_some(safe_profile::INVALID_WARNING)}),
    )
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(super) struct AttachedObserved {
    token: String,
    target: String,
    observed: zerogravity::client::OperationId,
    contents: String,
    exists: bool,
    active: bool,
    node: Option<Yaml>,
    run_defaults: Option<RunObservation>,
}

// Unlike an edit token, this token names one native Settings observation,
// even when the next read of the same target returns identical bytes.
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
#[derive(serde::Serialize)]
struct RunObservation {
    snapshot: String,
    #[serde(flatten)]
    defaults: RunDefaults,
}

/// Resolve only the document the user reviewed, never @active, a fresh read,
/// a browser override or settings from this process's own configuration.
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(super) fn observed_run_prompt(
    shared: &Shared,
    control: &crate::control_host::attached::Attached,
    service_id: u64,
    target: &str,
    snapshot: &str,
    text: String,
) -> std::result::Result<Prompt, &'static str> {
    if !control.profile_management_available() || !control.client.grants().run {
        return Err("403 Forbidden");
    }
    let retained = shared
        .attached_config
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let file = retained
        .as_ref()
        .filter(|file| {
            service_id == control.client.service_id()
                && file.observed.service_id() == service_id
                && file.target == target
        })
        .ok_or("409 Conflict")?;
    let run = file
        .run_defaults
        .as_ref()
        .filter(|run| run.snapshot == snapshot)
        .ok_or("409 Conflict")?;
    Ok(Prompt::from_profile(text, file.observed, run.defaults))
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(super) fn profiles_attached(
    control: &crate::control_host::attached::Attached,
    after: Option<&str>,
) -> Result<Value> {
    let page = control.block_on(control.profile_page(after))?;
    Ok(
        json!({"profiles":page.entries,"active":page.active,"after":after,"next":page.next,"attached":true}),
    )
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(super) fn observe_attached(
    shared: &Shared,
    control: &crate::control_host::attached::Attached,
    target: &str,
) -> Result<Value> {
    use zerogravity::client::adapter::{ManagementCommand, ManagementOutcome};
    let grants = control.client.grants();
    if !grants.observe || !grants.manage_settings || !grants.private_details {
        return Err(Error::Unsupported(
            "Host settings are unavailable to this connection".into(),
        ));
    }
    let profile_actions = control.profile_management_available();
    let active_profile = if target != "@active" && profile_actions {
        profiles_attached(control, None)?["active"]
            .as_str()
            .map(str::to_owned)
    } else {
        None
    };
    let command = if target == "@active" {
        ManagementCommand::ReadSettings
    } else if profile_actions && profile(target) {
        ManagementCommand::ReadProfile {
            name: target.into(),
        }
    } else {
        return Err(Error::Unsupported(
            "Host profile selection is unavailable".into(),
        ));
    };
    let (id, outcome) = control
        .block_on(async {
            let id = control.management(command).await?;
            if id.service_id() != control.client.service_id() || id.sequence() == 0 {
                return Err(
                    Error::State("Invalid host configuration observation identity".into()).into(),
                );
            }
            let outcome = control.outcome(id, None, Some(&shared.stop)).await?;
            Ok::<_, zerogravity::runtime::text::ServiceError>((id, outcome))
        })
        .map_err(zerogravity::runtime::text::ServiceError::into_core)?;
    let Some(ManagementOutcome::Settings {
        exists,
        contents: Some(contents),
    }) = outcome
    else {
        return Err(Error::State(
            "Original settings contents are unavailable".into(),
        ));
    };
    let (node, rows, defaults) = match safe_profile::parse(&contents) {
        Some((node, rows)) => {
            let defaults = if exists
                && profile_actions
                && grants.run
                && target != "@active"
                && let Some(defaults) = run_defaults(&rows)
            {
                Some(RunObservation {
                    snapshot: new_snapshot()?,
                    defaults,
                })
            } else {
                None
            };
            let rows = rows
                .into_iter()
                .map(|row| {
                    let mut value = json!(row);
                    value["help"] =
                        json!("Host configuration; existing native validation applies.");
                    value
                })
                .collect::<Vec<_>>();
            (Some(node), rows, defaults)
        }
        None => (None, Vec::new(), None),
    };
    let valid = node.is_some();
    let active = target == "@active" || active_profile.as_deref() == Some(target);
    let name = if target == "@active" {
        active_profile
    } else {
        Some(target.into())
    };
    let removable = target != "@active" && target != "default" && !active;
    let mut retained = shared
        .attached_config
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let unchanged = retained.as_ref().is_some_and(|previous| {
        previous.target == target && previous.contents == contents && previous.exists == exists
    });
    let token = if unchanged {
        retained
            .as_ref()
            .expect("retained observation")
            .token
            .clone()
    } else {
        new_snapshot()?
    };
    if active
        && !unchanged
        && let Some(node) = &node
    {
        let mut presentation = shared.selection.snapshot();
        presentation.ui.theme = lookup(node, "ui.theme")
            .and_then(Yaml::as_str)
            .and_then(zerogravity::configuration::ThemeMode::parse);
        presentation.chat = lookup(node, "run.task.raw").and_then(Yaml::as_bool) != Some(true);
        // Presentation may follow an explicitly observed active document, but
        // a read is not a cold/configuration mutation or a refresh trigger.
        shared.selection.update(presentation);
    }
    let response = json!({"snapshot":token,"profile":name,"active":active,"exists":exists,"removable":removable,
        "valid":valid,"raw":null,"rows":rows,"warning":(!valid).then_some(safe_profile::INVALID_WARNING),
        "attached":true,"profile_actions":profile_actions,"run_defaults":defaults});
    *retained = Some(AttachedObserved {
        token,
        target: target.into(),
        observed: id,
        contents,
        exists,
        active,
        node,
        run_defaults: defaults,
    });
    Ok(response)
}

#[derive(Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Input {
    Create {
        name: String,
    },
    Copy {
        snapshot: String,
        name: String,
    },
    Remove {
        snapshot: String,
        confirm: bool,
    },
    Activate {
        snapshot: String,
    },
    Validate {
        snapshot: String,
    },
    Set {
        snapshot: String,
        key: String,
        value: String,
    },
    Unset {
        snapshot: String,
        key: String,
        confirm: bool,
    },
    Replace {
        snapshot: String,
        yaml: String,
    },
}
impl Input {
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub(super) fn attached_action(
        self,
        shared: &Shared,
        control: &crate::control_host::attached::Attached,
    ) -> std::result::Result<crate::control_host::work::Request, &'static str> {
        use crate::control_host::work::{AttachedProfile, Request};
        let grants = control.client.grants();
        if !grants.observe || !grants.manage_settings || !grants.private_details {
            return Err("403 Forbidden");
        }
        let profiles = control.profile_management_available();
        if !profiles
            && matches!(
                &self,
                Self::Create { .. }
                    | Self::Copy { .. }
                    | Self::Remove { .. }
                    | Self::Validate { .. }
            )
        {
            return Err("403 Forbidden");
        }
        let safe_name = |name: String| {
            if profile(&name) && name != "default" {
                Ok(name)
            } else {
                Err("400 Bad Request")
            }
        };
        if let Self::Create { name } = self {
            if !profiles {
                return Err("403 Forbidden");
            }
            return Ok(Request::AttachedProfile(AttachedProfile::Create(
                safe_name(name)?,
            )));
        }
        let snapshot = match &self {
            Self::Copy { snapshot, .. }
            | Self::Remove { snapshot, .. }
            | Self::Validate { snapshot }
            | Self::Set { snapshot, .. }
            | Self::Unset { snapshot, .. } => snapshot,
            _ => return Err("403 Forbidden"),
        };
        if !valid_snapshot(snapshot) {
            return Err("400 Bad Request");
        }
        let retained = shared
            .attached_config
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let file = retained
            .as_ref()
            .filter(|file| &file.token == snapshot)
            .ok_or("409 Conflict")?;
        let profile_action = |action| {
            if profiles {
                Ok(Request::AttachedProfile(action))
            } else {
                Err("403 Forbidden")
            }
        };
        let (key, value) = match self {
            Self::Copy { name, .. } => {
                return profile_action(AttachedProfile::Copy {
                    observed: file.observed,
                    name: safe_name(name)?,
                });
            }
            Self::Validate { .. } => {
                return profile_action(AttachedProfile::Validate(file.observed));
            }
            Self::Remove { confirm: true, .. }
                if !file.active && file.target != "default" && file.target != "@active" =>
            {
                return profile_action(AttachedProfile::Remove(file.observed));
            }
            Self::Set { key, value, .. } => (key, Some(value)),
            Self::Unset {
                key, confirm: true, ..
            } => (key, None),
            _ => return Err("403 Forbidden"),
        };
        let node = file.node.as_ref().ok_or("400 Bad Request")?;
        editable_existing(node, &key).map_err(policy_status)?;
        let value = change_value(&key, value.as_deref()).map_err(policy_status)?;
        if file.target == "@active" {
            Ok(Request::AttachedSettings {
                observed: file.observed,
                key,
                value,
            })
        } else {
            profile_action(AttachedProfile::Update {
                observed: file.observed,
                key,
                value,
            })
        }
    }

    pub(super) fn action(self, shared: &Shared) -> std::result::Result<Action, &'static str> {
        let bad = "400 Bad Request";
        let observed = |token: &str| {
            if !valid_snapshot(token) {
                return Err(bad);
            }
            shared
                .config_snapshot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .as_ref()
                .filter(|(id, _)| id == token)
                .map(|(_, file)| file.clone())
                .ok_or("409 Conflict")
        };
        let name = |name: String| {
            if profile(&name) && name != "default" {
                Ok(name)
            } else {
                Err(bad)
            }
        };
        let editable_file = |file: &Snapshot, key: &str| -> std::result::Result<(), &'static str> {
            let node = file.node().map_err(|_| bad)?;
            editable_existing(&node, key).map_err(policy_status)
        };
        Ok(match self {
            Self::Create { name: new } => Action::Create(name(new)?),
            Self::Copy {
                snapshot,
                name: new,
            } => Action::Copy {
                source: observed(&snapshot)?,
                name: name(new)?,
            },
            Self::Remove {
                snapshot,
                confirm: true,
            } => Action::Remove(observed(&snapshot)?),
            Self::Activate { snapshot } => Action::Activate(observed(&snapshot)?),
            Self::Validate { snapshot } => Action::Validate(observed(&snapshot)?),
            Self::Set {
                snapshot,
                key,
                value,
            } => {
                let file = observed(&snapshot)?;
                editable_file(&file, &key)?;
                let value = change_value(&key, Some(&value))
                    .map_err(policy_status)?
                    .expect("submitted set value");
                Action::Set { file, key, value }
            }
            Self::Unset {
                snapshot,
                key,
                confirm: true,
            } => {
                let file = observed(&snapshot)?;
                editable_file(&file, &key)?;
                Action::Unset { file, key }
            }
            Self::Replace { snapshot, yaml } => {
                let file = observed(&snapshot)?;
                if !safe_document(&file.node().map_err(|_| bad)?, "") {
                    return Err("403 Forbidden");
                }
                let node =
                    zerogravity::configuration::document_value(&file.target.path, yaml.as_bytes())
                        .map_err(|_| bad)?;
                if !safe_document(&node, "") {
                    return Err("403 Forbidden");
                }
                Action::Replace {
                    file,
                    yaml: encode(&node).map_err(|_| bad)?,
                }
            }
            _ => return Err(bad),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_policy_is_not_a_path_or_arbitrary_text_grant() {
        for yaml in [
            "schema: zerogravity.pipeline.v2\nrun: {backend: cpu, device: ['cpu:0'], task: {context: 1024}}",
            "schema: zerogravity.pipeline.v2\nserve: {listen: '127.0.0.1:0'}\nui: {color: never}",
            "schema: zerogravity.pipeline.v2\nserve: {listen: '0.0.0.0:80'}",
        ] {
            assert!(safe_document(&serde_yaml::from_str(yaml).unwrap(), ""));
        }
        for yaml in [
            "run: {task: {prompt: secret}}",
            "run: {diagnostics: {audit_logits_jsonl: /tmp/file}}",
            "run: {device: [/dev/dri/renderD128]}",
            "run: {speculation: 'draft:/tmp/weights'}",
            "model: [{source: /tmp/weights}]",
            "serve: {listen: 'localhost:80'}",
            "api_key: secret",
        ] {
            assert!(
                !safe_document(&serde_yaml::from_str(yaml).unwrap(), ""),
                "{yaml}"
            );
        }
    }
}
