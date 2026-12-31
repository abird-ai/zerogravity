//! Shared cold configuration actions and typed observations; no second store.
use super::{Target, work::Cancellation};
use std::fmt;
#[cfg(feature = "tui")]
use zerogravity::Error;
use zerogravity::{
    Result,
    client::{ConfigurationSnapshot, SettingChange},
    configuration::{self as cfg, ConfigDocument},
};

#[derive(Clone)]
pub(crate) struct Snapshot {
    pub target: Target,
    file: ConfigurationSnapshot,
}
impl fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Snapshot")
            .field("target", &self.target)
            .field("exists", &self.file.exists())
            .finish_non_exhaustive()
    }
}
impl PartialEq for Snapshot {
    fn eq(&self, other: &Self) -> bool {
        self.target == other.target
            && self.file.exists() == other.file.exists()
            && self.file.bytes() == other.file.bytes()
    }
}
impl Eq for Snapshot {}
impl Snapshot {
    pub(crate) fn open(target: Target) -> Result<Self> {
        Ok(Self {
            file: ConfigurationSnapshot::read(target.native()?)?,
            target,
        })
    }
    pub fn exists(&self) -> bool {
        self.file.exists()
    }
    #[cfg(feature = "tui")]
    pub fn raw(&self) -> Result<&str> {
        std::str::from_utf8(self.file.bytes()).map_err(|_| {
            Error::Malformed("Configuration is not UTF-8; use config edit to repair".into())
        })
    }
    #[cfg(feature = "web")]
    pub fn node(&self) -> Result<serde_yaml::Value> {
        cfg::document_value(self.file.path(), self.file.bytes())
    }
}

pub(crate) struct SettingRow {
    pub key: String,
    pub value: serde_yaml::Value,
    pub explicit: bool,
    pub origin: String,
    pub help: &'static str,
}
pub(crate) struct Observed {
    pub snapshot: Snapshot,
    pub rows: Vec<SettingRow>,
    pub warning: Option<String>,
    #[cfg(feature = "web")]
    pub node: Option<serde_yaml::Value>,
}

// Descriptions of the existing typed schema, not new policy or defaults.
fn help(key: &str) -> &'static str {
    match key {
        "run.backend" => "auto, cpu, cuda, rocm or vulkan; original qualification still applies.",
        "run.device" => "Ordered physical device selectors, or [auto]. CPU is terminal.",
        "run.headroom" => "Memory reserve: bytes/size or percentage; unset for automatic policy.",
        "run.numerical" => "source or native; native requires the qualified ROCm route.",
        "run.speculation" => {
            "auto, off, mtp or draft:MODEL; adapter eligibility is checked separately."
        }
        "run.draft_device" => "Explicit ordered draft device selectors.",
        "run.entrypoint" => "Mapping: {model: ID} or {pipeline: NAME}.",
        "run.task.context" => {
            "Requested context tokens; existing model and scheduler bounds apply."
        }
        "run.task.max_tokens" => "Maximum generated tokens per direct run.",
        "run.task.raw" => "true uses raw text instead of a chat template.",
        "run.task.prefill_chunk" => "Requested prefill chunk size.",
        "run.task.prompt" => "Optional example prompt for direct run; not an HTTP request.",
        "run.task.teacher_ids" => "Explicit token ID sequence for supported diagnostics.",
        "run.diagnostics.explain" => "Show the resolved execution decision.",
        "run.diagnostics.dry_run" => "Inspect decision without execution.",
        "run.diagnostics.audit_logits_jsonl" | "run.diagnostics.audit_layers_jsonl" => {
            "Explicit diagnostic output path; supported direct diagnostic routes only."
        }
        "serve.listen" => {
            "Numeric IP:PORT (loopback by default). Port zero requests an ephemeral port."
        }
        "serve.workers" => "Worker count; unset for the selected backend default.",
        "serve.active_per_worker" => "Concurrent admitted rows per worker.",
        "serve.cohort_width" => {
            "GPU cohort width: auto, 0 (off), 2 (ROCm), 4 or 8 within active capacity. ROCm GGUF: opt-in decode only."
        }
        "serve.device_mib" => {
            "ROCm device envelope in MiB or auto. Qwen4 places shared weights after reserving active sessions."
        }
        "serve.max_context" => "Serving context capacity; may inherit run.task.context.",
        "serve.max_output" => "Serving output capacity; may inherit run.task.max_tokens.",
        "serve.response_mib" => {
            "Finite emitted HTTP bytes per connection in MiB (1..=16, default1)."
        }
        "serve.response_timeout_secs" => {
            "Finite response lifetime in seconds (1..=3600, default 180)."
        }
        "serve.host_mib" => "Host admission envelope in MiB, not a memory availability claim.",
        "serve.max_pending_requests" => {
            "Optional finite queue count; host admission still applies."
        }
        "serve.enable_per_request_metrics" => "Enable supported per-request inference metrics.",
        "serve.enable_error_details" => {
            "Trusted diagnostic responses; requires an authenticated listener. Off by default."
        }
        "serve.prefix_cache" => {
            "Opt-in resident reuse within one authenticated inference listener."
        }
        "serve.projection_arithmetic" => {
            "Cold original source projection selection: auto or reference64; native ROCm paged cohort only."
        }
        "serve.prefix_cache_policy" => {
            "Original paged model replacement: auto, lru, fifo, recompute, recompute-protected or recompute-aged (recompute policies: resident Reference64 only); not an authorization grant."
        }
        "serve.prefix_cache_entries" => {
            "Auto or 0..=8 checkpoint upper bound; 0 disables retention. Actual admission can be smaller."
        }
        "serve.prefix_cache_host_mib" => {
            "Opt-in retained RAM quota in MiB, zero off; native ROCm Reference64 only."
        }
        "serve.prefix_cache_ssd_directory" => {
            "Explicit authorized absolute directory for anonymous local prefix extents."
        }
        "serve.prefix_cache_ssd_mib" => {
            "Shared retained local SSD extent quota in MiB; zero disables."
        }
        "serve.prefix_cache_ssd_min_free_mib" => {
            "Minimum free filesystem MiB required for a new extent."
        }
        "serve.prefix_cache_live_promotion" => {
            "Opt-in bounded RAM promotion as selected fair prefill work, only with already-idle backing."
        }
        "serve.prefix_cache_resident_entries" => {
            "Soft GPU-resident target inside the total cache entry limit; auto uses half when RAM is enabled."
        }
        "serve.prefix_cache_idle_secs" => {
            "Lazy idle expiry on cache access or pressure; 0 disables expiry."
        }
        "ui.mouse" => {
            "Native mouse capture: auto/always on a capable terminal, never disables it; F8 toggles this session."
        }
        "ui.theme" => "Auto, dark or light appearance; no execution policy changes.",
        "ui.color" | "ui.progress" | "ui.interactive" => {
            "auto, always or never; explicit CLI presentation preferences win."
        }
        "downloads.ask_before_pull" => "Offer preference, not consent or network authority.",
        "model" | "pipeline" | "route" => {
            "Whole typed YAML list; existing graph/source validation remains authoritative."
        }
        _ => "Existing typed document setting; unset to inherit its default.",
    }
}

fn lookup<'a>(node: &'a serde_yaml::Value, key: &str) -> Option<&'a serde_yaml::Value> {
    key.split('.').try_fold(node, |node, part| node.get(part))
}

pub(crate) fn observe(target: Target) -> Result<Observed> {
    let snapshot = Snapshot::open(target)?;
    let file = &snapshot.file;
    let (node, mut effective) = match (|| -> Result<_> {
        Ok((
            cfg::document_value(file.path(), file.bytes())?,
            file.effective()?,
        ))
    })() {
        Ok(pair) => pair,
        Err(error) => {
            return Ok(Observed {
                snapshot,
                rows: Vec::new(),
                #[cfg(feature = "web")]
                node: None,
                warning: Some(format!(
                    "Invalid document: {error}; raw YAML repair is available"
                )),
            });
        }
    };
    for key in [
        "run.entrypoint",
        "run.draft_device",
        "run.task.prompt",
        "run.task.teacher_ids",
        "run.diagnostics.audit_logits_jsonl",
        "run.diagnostics.audit_layers_jsonl",
    ] {
        effective.entry(key.into()).or_insert_with(|| cfg::Setting {
            value: serde_yaml::Value::Null,
            origin: "unset".into(),
        });
    }
    let mut rows = Vec::with_capacity(effective.len());
    for (key, setting) in effective {
        let explicit = lookup(&node, &key);
        rows.push(SettingRow {
            help: help(&key),
            value: explicit.cloned().unwrap_or(setting.value),
            explicit: explicit.is_some(),
            origin: setting.origin,
            key,
        });
    }
    rows.sort_by(|a, b| {
        group(&a.key)
            .cmp(group(&b.key))
            .then_with(|| a.key.cmp(&b.key))
    });
    Ok(Observed {
        snapshot,
        rows,
        warning: None,
        #[cfg(feature = "web")]
        node: Some(node),
    })
}
pub(crate) fn group(key: &str) -> &str {
    if key.starts_with("ui.") {
        "Appearance"
    } else {
        key.rsplit_once('.').map_or("graph", |(group, _)| group)
    }
}

pub(crate) fn profiles() -> Result<Vec<String>> {
    let root = Target::profile("default")?;
    cfg::profiles(root.path.parent().expect("configuration parent"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    Create(String),
    Copy {
        source: Snapshot,
        name: String,
    },
    Remove(Snapshot),
    Activate(Snapshot),
    Validate(Snapshot),
    Set {
        file: Snapshot,
        key: String,
        value: String,
    },
    Unset {
        file: Snapshot,
        key: String,
    },
    Replace {
        file: Snapshot,
        yaml: String,
    },
}
impl Action {
    pub fn title(&self) -> &'static str {
        match self {
            Self::Create(_) => "Create profile",
            Self::Copy { .. } => "Copy profile",
            Self::Remove(_) => "Remove profile",
            Self::Activate(_) => "Activate profile",
            Self::Validate(_) => "Validate config",
            Self::Set { .. } | Self::Unset { .. } | Self::Replace { .. } => "Save config",
        }
    }
}
pub(crate) struct Outcome {
    pub message: String,
    pub editor: Option<Target>,
    pub active: Option<(Target, ConfigDocument)>,
}
impl Outcome {
    fn message(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            editor: None,
            active: None,
        }
    }
}
fn new_profile(
    client: &zerogravity::Client,
    name: &str,
    source: Option<Snapshot>,
    cancellation: &Cancellation,
) -> Result<Outcome> {
    let target = Target::profile(name)?;
    let settings = client.settings(target.native()?);
    let operation = match source {
        Some(source) => settings.copy_profile(source.file),
        None => settings.create_profile(),
    };
    cancellation
        .wait(operation)
        .map_err(|error| error.into_core())?;
    let mut outcome = Outcome::message(format!("Created profile {name}"));
    outcome.editor = Some(target);
    Ok(outcome)
}
fn save(
    client: &zerogravity::Client,
    file: Snapshot,
    change: SettingChange,
    active: &Target,
    cancellation: &Cancellation,
) -> Result<Outcome> {
    let operation = client
        .settings(file.target.native()?)
        .update(file.file, change);
    let saved = cancellation
        .wait(operation)
        .map_err(|error| error.into_core())?;
    let mut outcome = Outcome::message("Saved configuration");
    if file.target.path == active.path {
        outcome.active = Some((active.clone(), saved.document()?));
    }
    Ok(outcome)
}
pub(super) fn perform(
    client: &zerogravity::Client,
    action: Action,
    active: &Target,
    cancellation: &Cancellation,
) -> Result<Outcome> {
    match action {
        Action::Create(name) => new_profile(client, &name, None, cancellation),
        Action::Copy { source, name } => new_profile(client, &name, Some(source), cancellation),
        Action::Remove(file) => {
            let operation = client
                .settings(file.target.native()?)
                .remove_profile(file.file, active.native()?);
            cancellation
                .wait(operation)
                .map_err(|error| error.into_core())?;
            let mut outcome = Outcome::message("Removed profile");
            outcome.editor = Some(active.clone());
            Ok(outcome)
        }
        Action::Activate(file) => {
            let operation = client.settings(file.target.native()?).activate(file.file);
            let snapshot = cancellation
                .wait(operation)
                .map_err(|error| error.into_core())?;
            let mut outcome = Outcome::message(format!(
                "Activated {} for future actions",
                file.target.label()
            ));
            outcome.active = Some((file.target, snapshot.document()?));
            Ok(outcome)
        }
        Action::Validate(file) => {
            let operation = client.settings(file.target.native()?).validate(file.file);
            cancellation
                .wait(operation)
                .map_err(|error| error.into_core())?;
            Ok(Outcome::message("Valid configuration (cold policy only)"))
        }
        Action::Set { file, key, value } => save(
            client,
            file,
            SettingChange::Set {
                path: key,
                yaml: value,
            },
            active,
            cancellation,
        ),
        Action::Unset { file, key } => save(
            client,
            file,
            SettingChange::Unset { path: key },
            active,
            cancellation,
        ),
        Action::Replace { file, yaml } => save(
            client,
            file,
            SettingChange::Replace(yaml.into_bytes()),
            active,
            cancellation,
        ),
    }
}
