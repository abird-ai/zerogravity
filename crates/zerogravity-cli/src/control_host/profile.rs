//! Safe named-profile boundary shared by attached native and browser views.
//! Raw documents and parser diagnostics never travel in a native completion.
use serde_yaml::Value as Yaml;
use zerogravity::{Error, Result, run_policy::Headroom};

pub(crate) const INVALID_WARNING: &str = "Invalid configuration; repair in the native editor.";

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "web", derive(serde::Serialize))]
pub(crate) struct Row {
    pub key: String,
    pub value: Option<String>,
    pub explicit: bool,
    pub editable: bool,
    pub origin: String,
}

/// The only named-profile settings used for an already-loaded model. Never
/// import a stored prompt, model selector, device policy or listener setting.
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "web", derive(serde::Serialize))]
pub(crate) struct RunDefaults {
    pub chat: bool,
    pub max_tokens: usize,
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(crate) fn run_defaults(rows: &[Row]) -> Option<RunDefaults> {
    let value = |key: &str| rows.iter().find(|row| row.key == key)?.value.as_deref();
    let raw = serde_yaml::from_str::<bool>(value("run.task.raw")?).ok()?;
    let max_tokens = serde_yaml::from_str::<usize>(value("run.task.max_tokens")?).ok()?;
    (max_tokens != 0).then_some(RunDefaults {
        chat: !raw,
        max_tokens,
    })
}

#[cfg(all(
    feature = "tui",
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Document {
    pub name: String,
    pub observed: zerogravity::client::OperationId,
    pub exists: bool,
    pub valid: bool,
    pub rows: Vec<Row>,
    pub warning: Option<&'static str>,
}

#[cfg(all(
    feature = "tui",
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
impl Document {
    pub(super) fn from_contents(
        name: String,
        observed: zerogravity::client::OperationId,
        exists: bool,
        contents: &str,
    ) -> Result<Self> {
        if !valid_name(&name) {
            return Err(Error::Malformed("Invalid host profile name".into()));
        }
        let parsed = parse(contents);
        let valid = parsed.is_some();
        let rows = parsed
            .map(|(_, rows)| rows.into_iter().filter(|row| editable(&row.key)).collect())
            .unwrap_or_default();
        Ok(Self {
            name,
            observed,
            exists,
            valid,
            rows,
            warning: (!valid).then_some(INVALID_WARNING),
        })
    }

    pub fn run_defaults(&self) -> Option<RunDefaults> {
        if !self.valid || !self.exists {
            return None;
        }
        run_defaults(&self.rows)
    }

    /// Validate a draft against this safe observation, without another read or
    /// admission. The original host still checks the retained ID and typed edit.
    pub fn change(&self, key: &str, value: Option<&str>) -> Result<super::work::AttachedProfile> {
        if !self.valid {
            return Err(Error::Malformed(INVALID_WARNING.into()));
        }
        if !self
            .rows
            .iter()
            .any(|row| row.key == key && row.editable && row.value.is_some())
        {
            return Err(Error::Unsupported("Setting is not safely editable".into()));
        }
        // The projection already checked the original value. Validate only the
        // submitted draft; neither edits nor unsets read the document again.
        Ok(super::work::AttachedProfile::Update {
            observed: self.observed,
            key: key.into(),
            value: change_value(key, value)?,
        })
    }
}

pub(crate) fn valid_name(name: &str) -> bool {
    zerogravity::run::config::validate_profile_name(name).is_ok()
}

pub(crate) fn editable(key: &str) -> bool {
    matches!(
        key,
        "run.backend"
            | "run.device"
            | "run.headroom"
            | "run.numerical"
            | "run.speculation"
            | "run.draft_device"
            | "run.task.context"
            | "run.task.max_tokens"
            | "run.task.raw"
            | "run.task.prefill_chunk"
            | "run.diagnostics.explain"
            | "run.diagnostics.dry_run"
            | "serve.listen"
            | "serve.workers"
            | "serve.active_per_worker"
            | "serve.cohort_width"
            | "serve.device_mib"
            | "serve.max_context"
            | "serve.max_output"
            | "serve.host_mib"
            | "serve.max_pending_requests"
            | "serve.enable_per_request_metrics"
            | "ui.mouse"
            | "ui.theme"
            | "ui.color"
            | "ui.progress"
            | "ui.interactive"
            | "downloads.ask_before_pull"
    )
}

pub(crate) fn safe_value(key: &str, value: &Yaml) -> bool {
    if !editable(key) {
        return false;
    }
    if value.is_null() {
        return true;
    }
    let text = value.as_str().unwrap_or("");
    match key {
        "run.backend" => matches!(text, "auto" | "cpu" | "cuda" | "rocm" | "vulkan"),
        "run.numerical" => matches!(text, "source" | "native"),
        "run.speculation" => matches!(text, "auto" | "off" | "mtp"),
        "run.headroom" => text.len() <= 32 && Headroom::parse(text).is_ok(),
        "run.device" | "run.draft_device" => value.as_sequence().is_some_and(|items| {
            items.len() <= 64
                && items.iter().all(|item| {
                    item.as_str().is_some_and(|id| {
                        matches!(id, "auto" | "cpu" | "cpu:0")
                            || id.strip_prefix("pci:").is_some_and(|pci| {
                                zerogravity::devices::normalize_pci(pci)
                                    .is_ok_and(|canonical| canonical == pci)
                            })
                    })
                })
        }),
        "serve.listen" => text.len() <= 128 && text.parse::<std::net::SocketAddr>().is_ok(),
        "ui.theme" => zerogravity::configuration::ThemeMode::parse(text).is_some(),
        "ui.mouse" | "ui.color" | "ui.progress" | "ui.interactive" => {
            matches!(text, "auto" | "always" | "never")
        }
        "run.task.raw"
        | "run.diagnostics.explain"
        | "run.diagnostics.dry_run"
        | "serve.enable_per_request_metrics"
        | "downloads.ask_before_pull" => value.as_bool().is_some(),
        _ => value.as_u64().is_some(),
    }
}

pub(crate) fn lookup<'a>(node: &'a Yaml, key: &str) -> Option<&'a Yaml> {
    key.split('.').try_fold(node, |node, part| node.get(part))
}

// Web raw YAML remains an opt-in normalized view of a wholly safe document.
// No comments, arbitrary strings, native paths or graph/source authority.
#[cfg(feature = "web")]
pub(crate) fn safe_document(node: &Yaml, prefix: &str) -> bool {
    node.as_mapping().is_some_and(|map| {
        map.iter().all(|(key, value)| {
            let Some(key) = key.as_str() else {
                return false;
            };
            let path = if prefix.is_empty() {
                key.to_owned()
            } else {
                format!("{prefix}.{key}")
            };
            match path.as_str() {
                "schema" => matches!(
                    value.as_str(),
                    Some("zerogravity.pipeline.v2" | "zerogravity.pipeline.v1")
                ),
                "run" | "run.task" | "run.diagnostics" | "serve" | "ui" | "downloads" => {
                    value.is_null() || safe_document(value, &path)
                }
                "model" | "pipeline" | "route" => value.as_sequence().is_some_and(Vec::is_empty),
                _ => safe_value(&path, value),
            }
        })
    })
}

pub(crate) fn encode(value: &Yaml) -> Result<String> {
    serde_yaml::to_string(value).map_err(|_| Error::State("configuration encoding".into()))
}

/// Check existing explicit values before either a set or an unset. A withheld
/// native value is not an implicit grant to replace or remove that value.
#[cfg(feature = "web")]
pub(crate) fn editable_existing(node: &Yaml, key: &str) -> Result<()> {
    if editable(key) && lookup(node, key).is_none_or(|value| safe_value(key, value)) {
        Ok(())
    } else {
        Err(Error::Unsupported("Setting is not safely editable".into()))
    }
}

/// Shared submitted-value grammar. Errors are intentionally diagnostic-free;
/// Web retains the distinction between malformed (400) and forbidden (403).
pub(crate) fn change_value(key: &str, value: Option<&str>) -> Result<Option<String>> {
    if !editable(key) {
        return Err(Error::Unsupported("Setting is not safely editable".into()));
    }
    value
        .map(|value| {
            if value.len() > 8192 {
                return Err(Error::Malformed("Configuration value is too large".into()));
            }
            let node: Yaml = serde_yaml::from_str(value)
                .map_err(|_| Error::Malformed("Invalid configuration YAML value".into()))?;
            if !safe_value(key, &node) {
                return Err(Error::Unsupported(
                    "Configuration value is not allowed".into(),
                ));
            }
            encode(&node)
        })
        .transpose()
}

/// One row projection. Only local resolver defaults are already trusted display
/// text (notably explanatory automatic headroom); attached values are checked
/// even when the remote host calls them defaults. This preserves Web policy.
pub(crate) fn project_row(
    key: String,
    value: &Yaml,
    explicit: bool,
    origin: &str,
    trusted_default: bool,
) -> Row {
    let allowed = editable(&key) && ((!explicit && trusted_default) || safe_value(&key, value));
    Row {
        value: allowed.then(|| encode(value).ok()).flatten(),
        editable: allowed,
        explicit,
        origin: match origin {
            "unset" => "unset",
            "built-in" => "built-in",
            _ => "document",
        }
        .into(),
        key,
    }
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(crate) fn parse(contents: &str) -> Option<(Yaml, Vec<Row>)> {
    // Pure parsers only. Never read a frontend-host file or expose this name.
    let diagnostic = std::path::Path::new("/native-host/config.yaml");
    let node = zerogravity::configuration::document_value(diagnostic, contents.as_bytes()).ok()?;
    let effective = zerogravity::configuration::explain(diagnostic, contents.as_bytes()).ok()?;
    let rows = effective
        .into_iter()
        .map(|(key, setting)| {
            let explicit = lookup(&node, &key);
            let value = explicit.unwrap_or(&setting.value);
            let origin = if explicit.is_some() {
                "document"
            } else if setting.origin == "unset" {
                "unset"
            } else {
                "built-in"
            };
            project_row(key, value, explicit.is_some(), origin, false)
        })
        .collect();
    Some((node, rows))
}

#[cfg(all(
    test,
    feature = "tui",
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
mod tests {
    use super::*;

    fn document(contents: &str) -> Document {
        let observed =
            serde_json::from_value(serde_json::json!({"service": 7, "sequence": 11})).unwrap();
        Document::from_contents("work".into(), observed, true, contents).unwrap()
    }

    #[test]
    fn named_run_uses_only_the_two_observed_fields_and_never_clamps() {
        let mut doc = document(
            "schema: zerogravity.pipeline.v2\nrun: {task: {prompt: SECRET, raw: true, max_tokens: 9}}\n",
        );
        let policy = doc.run_defaults().expect("safe run fields");
        assert_eq!(
            policy,
            RunDefaults {
                chat: false,
                max_tokens: 9
            }
        );
        let prompt = super::super::work::Prompt::from_profile(
            "fresh user input".into(),
            doc.observed,
            policy,
        );
        assert_eq!(prompt.token_limit(9).unwrap(), 9);
        assert_eq!(prompt.token_limit(8).unwrap_err().code, "profile_run_limit");
        doc.exists = false;
        assert!(doc.run_defaults().is_none());
        doc.exists = true;
        doc.rows.retain(|row| row.key != "run.task.raw");
        assert!(doc.run_defaults().is_none());
    }

    #[test]
    fn named_projection_withholds_private_values_and_invalid_diagnostics() {
        let doc = document(
            "schema: zerogravity.pipeline.v2\nrun: {backend: cpu, task: {prompt: TOP_SECRET}}\n",
        );
        assert!(doc.valid);
        assert!(doc.rows.iter().all(|row| editable(&row.key)));
        assert!(!format!("{doc:?}").contains("TOP_SECRET"));
        assert!(!format!("{doc:?}").contains("/native-host"));
        let change = doc.change("run.backend", Some("auto")).unwrap();
        assert!(
            matches!(change, super::super::work::AttachedProfile::Update { observed, key, value: Some(_) }
            if observed == doc.observed && key == "run.backend")
        );
        assert!(doc.change("run.backend", None).is_ok());
        assert!(doc.change("run.task.prompt", None).is_err());
        let mut redacted = doc.clone();
        let row = redacted
            .rows
            .iter_mut()
            .find(|row| row.key == "run.backend")
            .unwrap();
        row.editable = false;
        row.value = None;
        assert!(redacted.change("run.backend", None).is_err());

        for contents in [
            "secret: TOP_SECRET",
            "run: [TOP_SECRET",
            "run: {backend: TOP_SECRET}",
        ] {
            let doc = document(contents);
            assert!(!doc.valid);
            assert!(doc.rows.is_empty());
            assert_eq!(doc.warning, Some(INVALID_WARNING));
            assert!(!format!("{doc:?}").contains("TOP_SECRET"));
            assert!(doc.change("run.backend", Some("cpu")).is_err());
        }
    }
}
