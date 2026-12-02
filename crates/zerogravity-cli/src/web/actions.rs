//! Bounded browser action grammar. Never accept arbitrary argv, local file
//! paths, remote URLs, credential fields, or caller-supplied runtime policy.
use super::Shared;
use crate::control_host::{
    Origin,
    execution::Execution,
    work::{Owner, Prompt, Request},
};
use serde::Deserialize;
use serde_json::{Value, json};
use zerogravity::{Runtime, run_policy::SourceSelector};

pub(super) const MAX_BODY: usize = 256 * 1024;
const MAX_PROMPT: usize = 32 * 1024;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Input {
    Load {
        source: String,
        execution: Option<ExecutionInput>,
    },
    RunSource {
        source: String,
        prompt: String,
        chat: bool,
        execution: Option<ExecutionInput>,
    },
    Invoke {
        alias: String,
        registration_id: String,
        prompt: String,
        chat: bool,
    },
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    RunProfile {
        service_id: String,
        alias: String,
        registration_id: String,
        target: String,
        snapshot: String,
        prompt: String,
    },
    Unload {
        alias: String,
        registration_id: String,
        confirm: bool,
    },
    Start {
        address: String,
    },
    Stop {
        generation: String,
        confirm: bool,
    },
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    StartListener {
        alias: String,
        registration_id: String,
        #[serde(default = "default_listener_address")]
        address: String,
    },
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    StopListener {
        service_id: String,
        generation: String,
        address: String,
        confirm: bool,
    },
    Inspect {
        digest: String,
    },
    Browse {
        source: String,
        query: String,
        page: usize,
        cursor: Option<String>,
        online: bool,
    },
    Repository {
        locator: String,
    },
    SaveSources {
        expected: Vec<zerogravity::discovery::Source>,
        entries: Vec<zerogravity::discovery::Source>,
    },
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    ReadSources,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    ReplaceSources {
        observed: String,
        entries: Vec<crate::control_host::work::SourceEdit>,
    },
    Verify {
        digest: String,
    },
    RemovalPreview {
        digest: String,
    },
    Remove {
        digest: String,
        confirm: bool,
    },
    Alias {
        digest: String,
        name: String,
    },
    CheckFit {
        digest: String,
        device: String,
    },
    LoadOnDevice {
        digest: String,
        device: String,
    },
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    PreviewAcquisition {
        request: zerogravity::client::adapter::AcquisitionRequest,
        offline: bool,
    },
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    Acquire {
        request: zerogravity::client::adapter::AcquisitionRequest,
        consent: bool,
    },
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    PullPreview {
        source: String,
        selection: String,
    },
    #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
    Pull {
        source: String,
        selection: String,
        confirm: bool,
    },
    #[cfg(any(
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
        all(any(target_os = "linux", target_os = "macos"), feature = "native")
    ))]
    Download {
        service_id: Option<String>,
        operation_id: String,
        command: zerogravity::control::DownloadCommand,
    },
    Settings {
        action: super::settings::Input,
    },
    Cancel {
        id: String,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExecutionInput {
    backend: String,
    device: Option<String>,
}

fn execution(value: Option<ExecutionInput>) -> Option<Execution> {
    let Some(value) = value else {
        return Some(Execution::default());
    };
    Some(Execution {
        backend: Some(zerogravity::run_policy::Backend::parse(&value.backend).ok()?),
        device: match value.device {
            Some(id) => Some(device(id)?),
            None => None,
        },
    })
}

fn digest(value: String) -> Option<String> {
    SourceSelector::is_snapshot_digest(&value).then_some(value)
}
fn device(value: String) -> Option<String> {
    // Only an exact physical inventory identity. No ordinal remapping, node
    // path or remote host. Explicit backend choices are a separate finite field.
    let valid = value == "cpu:0"
        || value.strip_prefix("pci:").is_some_and(|pci| {
            zerogravity::devices::normalize_pci(pci).is_ok_and(|canonical| canonical == pci)
        });
    valid.then_some(value)
}
#[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
fn pull(source: &str, selection: &str) -> Option<crate::pull::native::Intent> {
    if source.len() > 4096
        || selection.len() > 64 * 1024
        || selection
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\r' | '\n' | '\t'))
    {
        return None;
    }
    let normalized = zerogravity::discovery::normalize_locator(source);
    let valid = match SourceSelector::parse(&normalized).ok()? {
        SourceSelector::Name(_) => true,
        SourceSelector::HuggingFace(value) | SourceSelector::GitHub(value) => pinned(&value),
        _ => false,
    };
    if !valid {
        return None;
    }
    crate::pull::native::Intent::parse(source, selection).ok()
}

fn id(value: &str) -> Option<u64> {
    let parsed = value.parse::<u64>().ok()?;
    (parsed.to_string() == value).then_some(parsed)
}
fn owner(alias: String, registration_id: String) -> Option<Owner> {
    zerogravity::runtime::text::validate_alias(&alias).ok()?;
    Some(Owner {
        alias,
        registration: id(&registration_id)?,
    })
}
fn prompt_text(text: String) -> Option<String> {
    (!text.trim().is_empty() && text.len() <= MAX_PROMPT && !text.contains('\0')).then_some(text)
}
fn prompt(text: String, chat: bool) -> Option<Prompt> {
    Some(Prompt::new(prompt_text(text)?, chat))
}
fn part(value: &str) -> bool {
    !value.is_empty()
        && !matches!(value, "." | "..")
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
fn pinned(value: &str) -> bool {
    let Some((repo, commit)) = value.split_once('@') else {
        return false;
    };
    let Some((owner, name)) = repo.split_once('/') else {
        return false;
    };
    part(owner)
        && part(name)
        && commit.len() == 40
        && commit
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn source(value: String) -> Option<String> {
    if value.len() > 4096 || value.chars().any(char::is_control) {
        return None;
    }
    let value = value.trim();
    if value.is_empty() {
        return Some(String::new());
    } // trusted selected document
    let selector = if let Some((alias, source)) = value.split_once('=') {
        zerogravity::runtime::text::validate_alias(alias).ok()?;
        source
    } else {
        value
    };
    let allowed = match SourceSelector::parse(selector).ok()? {
        SourceSelector::Name(_) | SourceSelector::Snapshot(_) | SourceSelector::ByName(_) => true,
        SourceSelector::HuggingFace(locator) | SourceSelector::GitHub(locator) => pinned(&locator),
        SourceSelector::Catalog(reference) => {
            // Catalog reference segments, not filesystem authority.
            reference.split('/').all(part)
        }
        SourceSelector::Local(_) | SourceSelector::Http(_) => false,
    };
    allowed.then(|| value.to_owned())
}

enum Intent {
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    RunProfile {
        service_id: u64,
        owner: Owner,
        target: String,
        snapshot: String,
        text: String,
    },
    Settings(super::settings::Input),
    Start(Request),
    Cancel(u64),
    #[cfg(any(
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
        all(any(target_os = "linux", target_os = "macos"), feature = "native")
    ))]
    Download {
        service_id: Option<u64>,
        id: u64,
        command: zerogravity::control::DownloadCommand,
    },
}
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
fn default_listener_address() -> String {
    "127.0.0.1:0".into()
}
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
fn listener_address(value: &str) -> Option<std::net::SocketAddr> {
    if value.len() > 128 || value.chars().any(char::is_control) {
        return None;
    }
    value.parse().ok()
}
impl Input {
    fn validate(self) -> Option<Intent> {
        let request = match self {
            Self::Load {
                source: value,
                execution: selected,
            } => Request::Load {
                source: source(value)?,
                prompt: None,
                execution: execution(selected)?,
            },
            Self::RunSource {
                source: value,
                prompt: text,
                chat,
                execution: selected,
            } => Request::Load {
                source: source(value)?,
                prompt: Some(prompt(text, chat)?),
                execution: execution(selected)?,
            },
            Self::Invoke {
                alias,
                registration_id,
                prompt: text,
                chat,
            } => Request::Invoke {
                owner: owner(alias, registration_id)?,
                prompt: prompt(text, chat)?,
            },
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::RunProfile {
                service_id,
                alias,
                registration_id,
                target,
                snapshot,
                prompt,
            } if crate::control_host::profile::valid_name(&target)
                && super::settings::valid_snapshot(&snapshot) =>
            {
                let owner = owner(alias, registration_id)?;
                if owner.registration == 0 {
                    return None;
                }
                return Some(Intent::RunProfile {
                    service_id: id(&service_id).filter(|id| *id != 0)?,
                    owner,
                    target,
                    snapshot,
                    text: prompt_text(prompt)?,
                });
            }
            Self::Unload {
                alias,
                registration_id,
                confirm: true,
            } => Request::Unload(owner(alias, registration_id)?),
            Self::Start { address } => {
                if !cfg!(feature = "serve")
                    || address.len() > 128
                    || address.chars().any(char::is_control)
                {
                    return None;
                }
                let address = address.trim();
                if !address.is_empty() && address.parse::<std::net::SocketAddr>().is_err() {
                    return None;
                }
                Request::Start(address.to_owned())
            }
            Self::Stop {
                generation,
                confirm: true,
            } if cfg!(feature = "serve") => Request::Stop(id(&generation)?),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::StartListener {
                alias,
                registration_id,
                address,
            } => {
                let address = listener_address(&address)?;
                Request::StartListener {
                    owner: owner(alias, registration_id)?,
                    address,
                }
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::StopListener {
                service_id,
                generation,
                address,
                confirm: true,
            } => Request::StopListener(zerogravity::client::adapter::ListenerReference {
                service_id: id(&service_id)?,
                generation: id(&generation)?,
                address: listener_address(&address)?,
            }),
            Self::Inspect { digest: value } => Request::Inspect(digest(value)?),
            Self::Browse {
                source,
                query,
                page,
                cursor,
                online,
            } if part(&source)
                && query.len() <= 256
                && !query.chars().any(char::is_control)
                && page <= 1_000_000
                && cursor.as_ref().is_none_or(|cursor| {
                    !cursor.is_empty()
                        && cursor.len() <= zerogravity::client::adapter::MAX_MANAGEMENT_TEXT_BYTES
                        && !cursor.chars().any(char::is_control)
                }) =>
            {
                Request::Browse {
                    source,
                    expected_kind: None,
                    query,
                    page,
                    cursor,
                    online,
                }
            }
            Self::Repository { locator } => Request::Repository {
                locator: crate::control_host::work::repository_locator(&locator)?,
            },
            Self::SaveSources { expected, entries } => {
                zerogravity::discovery::validate(&expected).ok()?;
                zerogravity::discovery::validate(&entries).ok()?;
                Request::SaveSources { expected, entries }
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::ReadSources => Request::ReadSources,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::ReplaceSources { observed, entries } => {
                if observed.len() != 32
                    || !observed
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                {
                    return None;
                }
                let service = u64::from_str_radix(&observed[..16], 16).ok()?;
                let sequence = u64::from_str_radix(&observed[16..], 16).ok()?;
                if service == 0 || sequence == 0 {
                    return None;
                }
                let observed =
                    serde_json::from_value(json!({"service":service,"sequence":sequence})).ok()?;
                Request::replace_sources(observed, entries).ok()?
            }
            Self::Verify { digest: value } => Request::Verify(digest(value)?),
            Self::RemovalPreview { digest: value } => Request::Reclaim {
                digest: digest(value)?,
                apply: false,
            },
            Self::Remove {
                digest: value,
                confirm: true,
            } => Request::Reclaim {
                digest: digest(value)?,
                apply: true,
            },
            Self::Alias {
                digest: value,
                name,
            } if SourceSelector::is_human_name(&name) => Request::Alias {
                digest: digest(value)?,
                name,
            },
            Self::CheckFit {
                digest: value,
                device: selected,
            } => Request::CheckFit {
                source: format!("sha256:{}", digest(value)?),
                device: device(selected)?,
            },
            Self::LoadOnDevice {
                digest: value,
                device: selected,
            } => Request::Load {
                source: format!("sha256:{}", digest(value)?),
                execution: Execution::on_device(device(selected)?),
                prompt: None,
            },
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::PreviewAcquisition { request, offline } => {
                Request::preview_acquisition(request, offline).ok()?
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Acquire {
                request,
                consent: true,
            } => Request::acquire(request).ok()?,
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Self::PullPreview { source, selection } => {
                Request::PullPreview(pull(&source, &selection)?)
            }
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            Self::Pull {
                source,
                selection,
                confirm: true,
            } => Request::Pull(pull(&source, &selection)?),
            #[cfg(any(
                all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
                all(any(target_os = "linux", target_os = "macos"), feature = "native")
            ))]
            Self::Download {
                service_id,
                operation_id,
                command,
            } => {
                let selected = id(&operation_id).filter(|value| *value != 0)?;
                let service_id = match service_id {
                    Some(value) => Some(id(&value).filter(|value| *value != 0)?),
                    None => None,
                };
                return Some(Intent::Download {
                    service_id,
                    id: selected,
                    command,
                });
            }
            Self::Settings { action } => return Some(Intent::Settings(action)),
            Self::Cancel { id: value } => return Some(Intent::Cancel(id(&value)?)),
            _ => return None,
        };
        Some(Intent::Start(request))
    }
}

pub(super) fn submit(
    runtime: Option<&Runtime>,
    shared: &Shared,
    body: &[u8],
) -> Result<(&'static str, Value), &'static str> {
    let _ = runtime;
    let intent = serde_json::from_slice::<Input>(body)
        .ok()
        .and_then(Input::validate)
        .ok_or("400 Bad Request")?;
    if shared.stop.load(std::sync::atomic::Ordering::Acquire) {
        return Err("503 Service Unavailable");
    }
    let intent = match intent {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        Intent::RunProfile {
            service_id,
            owner,
            target,
            snapshot,
            text,
        } => {
            let super::Backend::Attached(control) = &shared.backend else {
                return Err("403 Forbidden");
            };
            let prompt = super::settings::observed_run_prompt(
                shared, control, service_id, &target, &snapshot, text,
            )?;
            Intent::Start(Request::Invoke { owner, prompt })
        }
        Intent::Settings(input) => {
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            if let super::Backend::Attached(control) = &shared.backend {
                Intent::Start(input.attached_action(shared, control)?)
            } else {
                Intent::Start(Request::Settings(input.action(shared)?))
            }
            #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
            {
                Intent::Start(Request::Settings(input.action(shared)?))
            }
        }
        other => other,
    };
    match intent {
        Intent::Settings(_) => unreachable!("settings resolved before admission"),
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        Intent::RunProfile { .. } => unreachable!("profile resolved before admission"),
        Intent::Start(request) => {
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            if let super::Backend::Attached(control) = &shared.backend {
                let grants = control.client.grants();
                match &request {
                    Request::Invoke { .. }
                        if grants.observe && grants.run && grants.private_details => {}
                    Request::Load {
                        prompt, execution, ..
                    } if grants.observe
                        && control.configured_load_available()
                        && *execution == Execution::default()
                        && (prompt.is_none() || (grants.run && grants.private_details)) => {}
                    Request::PreviewAcquisition { request, offline }
                        if control.acquisition_request_available(request, false, !offline) => {}
                    Request::Acquire {
                        request,
                        consent: true,
                    } if control.acquisition_request_available(request, true, false) => {}
                    Request::Browse { online, .. } if control.source_browse_available(*online) => {}
                    Request::Repository { .. } if control.repository_available() => {}
                    Request::ReadSources | Request::ReplaceSources { .. }
                        if control.source_management_available() => {}
                    Request::Inspect(_) if control.cache_command_available("inspect_cache") => {}
                    Request::Verify(_) if control.cache_command_available("verify_cache") => {}
                    Request::Alias { .. } if control.cache_command_available("alias_cache") => {}
                    Request::Reclaim { .. } if control.cache_command_available("reclaim_cache") => {
                    }
                    Request::Unload(_) if grants.observe && grants.manage_models => {}
                    Request::StartListener { .. }
                        if control.listener_command_available("start_listener") => {}
                    Request::StopListener(_)
                        if control.listener_command_available("stop_listener") => {}
                    Request::AttachedSettings { .. }
                        if grants.observe && grants.manage_settings && grants.private_details => {}
                    Request::AttachedProfile(_) if control.profile_management_available() => {}
                    _ => return Err("403 Forbidden"),
                }
            }
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            if runtime.is_some()
                && matches!(
                    &request,
                    Request::ReadSources
                        | Request::PreviewAcquisition { .. }
                        | Request::Acquire { .. }
                        | Request::ReplaceSources { .. }
                        | Request::StartListener { .. }
                        | Request::StopListener(_)
                )
            {
                return Err("403 Forbidden");
            }
            if runtime.is_some()
                && !cfg!(all(
                    feature = "cache",
                    any(target_os = "linux", target_os = "macos")
                ))
                && (matches!(
                    &request,
                    Request::Inspect(_)
                        | Request::Verify(_)
                        | Request::Alias { .. }
                        | Request::Reclaim { .. }
                        | Request::CheckFit { .. }
                ) || matches!(&request, Request::Load {source,execution,..} if source.starts_with("sha256:") && execution.device.is_some()))
            {
                return Err("403 Forbidden");
            }
            #[cfg(all(feature = "acquisition", any(target_os = "linux", target_os = "macos")))]
            if matches!(&request, Request::Pull(_)) && shared.selection.snapshot().offline {
                return Err("403 Forbidden");
            }
            let id = shared
                .actions
                .start(&shared.selection, request, Origin::Web)
                .map_err(|error| match error {
                    zerogravity::Error::State(_) => "409 Conflict",
                    _ => "503 Service Unavailable",
                })?;
            Ok(("202 Accepted", json!({"id": id.to_string()})))
        }
        #[cfg(any(
            all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
            all(any(target_os = "linux", target_os = "macos"), feature = "native")
        ))]
        Intent::Download {
            service_id,
            id,
            command,
        } => {
            // Direct original-owner control; an active pull occupies Actions and
            // the native management worker until its transaction retires.
            #[cfg(feature = "native")]
            if let super::Backend::Attached(control) = &shared.backend {
                if !control.download_control_available() {
                    return Err("403 Forbidden");
                }
                let service_id = service_id.ok_or("400 Bad Request")?;
                if service_id != control.client.service_id() {
                    return Err("409 Conflict");
                }
                let reference = zerogravity::client::adapter::DownloadRef { service_id, id };
                control
                    .block_on(control.control_download(reference, command))
                    .map_err(|error| match error.status {
                        401 | 403 => "403 Forbidden",
                        500.. => "503 Service Unavailable",
                        _ => "409 Conflict",
                    })?;
                return Ok((
                    "202 Accepted",
                    json!({
                        "service_id": service_id.to_string(), "operation_id": id.to_string(),
                    }),
                ));
            }
            if service_id.is_some() {
                return Err("403 Forbidden");
            }
            #[cfg(feature = "acquisition")]
            {
                runtime
                    .ok_or("403 Forbidden")?
                    .control()
                    .control_download(id, command)
                    .map_err(|_| "409 Conflict")?;
                Ok(("202 Accepted", json!({"operation_id": id.to_string()})))
            }
            #[cfg(not(feature = "acquisition"))]
            {
                let _ = (id, command);
                Err("403 Forbidden")
            }
        }
        Intent::Cancel(id) => {
            shared
                .actions
                .cancel(id, Some(Origin::Web))
                .map_err(|_| "409 Conflict")?;
            Ok((
                "202 Accepted",
                json!({"id": id.to_string(), "cancel_requested": true}),
            ))
        }
    }
}

pub(super) fn result(shared: &Shared, identity: &str) -> Result<Value, &'static str> {
    let id = id(identity).ok_or("404 Not Found")?;
    let result = shared.actions.web_result(id).ok_or("404 Not Found")?;
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    let cache = result.cache.and_then(|outcome| {
        use zerogravity::client::adapter::ManagementOutcome;
        match *outcome {
            ManagementOutcome::Cached {snapshot,bytes,files,payload_verified} => Some(json!({"kind":"cached","snapshot":snapshot,"bytes":bytes,"files":files,"payload_verified":payload_verified})),
            ManagementOutcome::CacheAlias {name,snapshot,changed,projection_warning} => Some(json!({"kind":"cache_alias","name":name,"snapshot":snapshot,"changed":changed,"projection_warning":projection_warning})),
            ManagementOutcome::Reclaimed {status,report,references} => Some(json!({"kind":"reclaimed","status":status,"report":report,"references":references})),
            _ => None,
        }
    });
    #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
    let cache: Option<Value> = None;
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    let acquisition = result.acquisition;
    #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
    let acquisition: Option<Value> = None;
    let discovery = result.discovery.map(|discovery| {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let crate::control_host::work::DiscoveryResult::Sources { observed, entries } =
            discovery.as_ref()
        {
            return json!({
                "kind": "sources",
                "observed": format!("{:016x}{:016x}", observed.service_id(), observed.sequence()),
                "entries": entries,
            });
        }
        let value = json!(discovery);
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        {
            let mut value = value;
            if matches!(&shared.backend, super::Backend::Attached(_))
                && value["kind"] == "repository"
                && let Some(files) = value["result"]["files"].as_array_mut()
            {
                for file in files {
                    if let Some(bytes) = file["bytes"].as_u64() {
                        file["bytes"] = json!(bytes.to_string());
                    }
                }
            }
            value
        }
        #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
        value
    });
    let response = result.response.map(|response| json!({
        "revision": response.revision.to_string(),
        "owner": response.owner.map(|owner| json!({"alias": owner.alias, "registration_id": owner.registration.to_string()})),
        "text": response.text,
        "clipped": response.clipped,
        "usage": response.usage,
    }));
    Ok(json!({
        "id": result.summary.id.to_string(),
        "title": result.summary.title,
        "state": result.state,
        "cancel_requested": result.summary.cancel_requested,
        "message": result.message,
        "response": response,
        "discovery": discovery,
        "cache": cache,
        "acquisition": acquisition,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    #[test]
    fn attached_acquisition_input_is_bounded_pinned_and_explicitly_consented() {
        let draft = json!({"kind":"files", "provider":"hugging_face", "repository":"owner/repository", "revision":"main", "paths":["LICENSE"], "subfolder":null});
        let decode = |value| {
            serde_json::from_value::<Input>(value)
                .ok()
                .and_then(Input::validate)
        };
        assert!(
            decode(json!({"kind":"preview_acquisition", "request":draft, "offline":true}))
                .is_some()
        );
        assert!(decode(json!({"kind":"acquire", "request":draft, "consent":true})).is_none());
        let mut pinned = draft.clone();
        pinned["revision"] = json!("a".repeat(40));
        assert!(decode(json!({"kind":"acquire", "request":pinned, "consent":true})).is_some());
        assert!(decode(json!({"kind":"acquire", "request":pinned, "consent":false})).is_none());
        assert!(
            decode(
                json!({"kind":"acquire", "request":pinned, "consent":true, "cache_root":"/tmp"})
            )
            .is_none()
        );
        for field in ["repository", "revision"] {
            let mut bad = pinned.clone();
            bad[field] = json!("https://example.com/model");
            assert!(
                decode(json!({"kind":"preview_acquisition", "request":bad, "offline":false}))
                    .is_none()
            );
        }
        for paths in [
            vec![],
            vec!["../LICENSE"; 1],
            vec!["LICENSE"; 65],
            vec!["/LICENSE"; 1],
        ] {
            let mut bad = pinned.clone();
            bad["paths"] = json!(paths);
            assert!(
                decode(json!({"kind":"preview_acquisition", "request":bad, "offline":false}))
                    .is_none()
            );
        }
        assert!(decode(json!({"kind":"preview_acquisition", "request":{"kind":"catalog","target":"qwen35/0.8b"}, "offline":true})).is_some());
    }

    #[cfg(any(
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
        all(any(target_os = "linux", target_os = "macos"), feature = "native")
    ))]
    #[test]
    fn download_input_preserves_exact_native_identity_without_an_action_submission() {
        let decode = |value| {
            serde_json::from_value::<Input>(value)
                .ok()
                .and_then(Input::validate)
        };
        let input = json!({"kind":"download", "service_id":u64::MAX.to_string(),
            "operation_id":"9007199254740993", "command":"pause"});
        assert!(matches!(
            decode(input.clone()),
            Some(Intent::Download {
                service_id: Some(u64::MAX),
                id: 9_007_199_254_740_993,
                command: zerogravity::control::DownloadCommand::Pause
            })
        ));
        for field in ["operation_id", "service_id"] {
            for invalid in [
                json!(1),
                json!("0"),
                json!("01"),
                json!("-1"),
                json!("18446744073709551616"),
            ] {
                let mut malformed = input.clone();
                malformed[field] = invalid;
                assert!(decode(malformed).is_none());
            }
        }
        let mut embedded = input.clone();
        embedded.as_object_mut().unwrap().remove("service_id");
        assert!(matches!(
            decode(embedded),
            Some(Intent::Download {
                service_id: None,
                ..
            })
        ));
        for command in ["start", "restart", "delete", "load"] {
            let mut malformed = input.clone();
            malformed["command"] = json!(command);
            assert!(decode(malformed).is_none());
        }
        let mut malformed = input;
        malformed["cache_root"] = json!("/tmp/cache");
        assert!(decode(malformed).is_none());
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    #[test]
    fn attached_listeners_preserve_exact_references_and_explicit_start_policy() {
        let decode = |value| {
            serde_json::from_value::<Input>(value)
                .ok()
                .and_then(Input::validate)
        };
        assert!(matches!(
            decode(json!({"kind":"start_listener","alias":"model","registration_id":u64::MAX.to_string()})),
            Some(Intent::Start(Request::StartListener { owner, address }))
                if owner.registration == u64::MAX && address.to_string() == "127.0.0.1:0"
        ));
        assert!(matches!(
            decode(
                json!({"kind":"start_listener","alias":"model","registration_id":"1","address":"[::1]:0"})
            ),
            Some(Intent::Start(Request::StartListener { .. }))
        ));
        assert!(matches!(
            decode(json!({"kind":"stop_listener","service_id":u64::MAX.to_string(),"generation":"9007199254740993","address":"192.0.2.1:8000","confirm":true})),
            Some(Intent::Start(Request::StopListener(reference)))
                if reference.service_id == u64::MAX && reference.generation == 9_007_199_254_740_993
                    && reference.address.to_string() == "192.0.2.1:8000"
        ));
        for address in ["0.0.0.0:8000", "192.0.2.1:8000", "[::]:0"] {
            assert!(matches!(
                decode(json!({"kind":"start_listener","alias":"model","registration_id":"1","address":address})),
                Some(Intent::Start(Request::StartListener { address: bound, .. })) if bound.to_string() == address
            ));
        }
        for address in ["", "localhost:8000", "127.0.0.1:65536", "127.0.0.1:0\n"] {
            assert!(decode(json!({"kind":"start_listener","alias":"model","registration_id":"1","address":address})).is_none());
        }
        for value in [
            json!({"kind":"start_listener","registration_id":"1","address":"127.0.0.1:0"}),
            json!({"kind":"start_listener","alias":"model","registration_id":1,"address":"127.0.0.1:0"}),
            json!({"kind":"start_listener","alias":"model","registration_id":"1","address":"127.0.0.1:0","api_key":"secret"}),
            json!({"kind":"stop_listener","service_id":"1","generation":"1","address":"127.0.0.1:8000","confirm":false}),
            json!({"kind":"stop_listener","service_id":"1","generation":"1","address":"127.0.0.1:8000"}),
            json!({"kind":"stop_listener","generation":"1","address":"127.0.0.1:8000","confirm":true}),
            json!({"kind":"stop_listener","service_id":"01","generation":"1","address":"127.0.0.1:8000","confirm":true}),
            json!({"kind":"stop_listener","service_id":"1","generation":"1","address":"localhost:8000","confirm":true}),
        ] {
            assert!(decode(value).is_none());
        }
    }
    #[test]
    fn execution_intent_is_bounded_and_preserves_exact_pair() {
        use zerogravity::run_policy::Backend;
        let decode = |value: &str| {
            serde_json::from_str::<Input>(value)
                .ok()
                .and_then(Input::validate)
        };
        assert!(matches!(decode(r#"{"kind":"load","source":"model"}"#),
            Some(Intent::Start(Request::Load { execution, .. })) if execution == Execution::default()));
        assert!(
            matches!(decode(r#"{"kind":"run_source","source":"model","prompt":"hi","chat":false,"execution":{"backend":"rocm","device":"pci:0000:01:00.0"}}"#),
            Some(Intent::Start(Request::Load { execution, prompt: Some(_), .. }))
            if execution.backend == Some(Backend::Rocm) && execution.device.as_deref() == Some("pci:0000:01:00.0"))
        );
        for value in [
            r#"{"kind":"load","source":"model","execution":{"backend":"unknown"}}"#,
            r#"{"kind":"load","source":"model","execution":{"backend":"cuda","device":"gpu:0"}}"#,
            r#"{"kind":"load","source":"model","execution":{"backend":"auto","device":"/dev/dri/card0"}}"#,
            r#"{"kind":"load","source":"model","execution":{"backend":"cpu","headroom":"0"}}"#,
        ] {
            assert!(decode(value).is_none(), "{value}");
        }
    }

    #[test]
    fn typed_web_intent_refuses_paths_credentials_stale_id_coercions_and_missing_consent() {
        for value in [
            "",
            "qwen3.5-2b",
            "by-name:local",
            "route=sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "hf:org/repo@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "catalog:huggingface/org/repo/revision",
        ] {
            assert!(source(value.into()).is_some(), "{value}");
        }
        for value in [
            "/tmp/model.gguf",
            "../model.gguf",
            "route=/tmp/model.gguf",
            "https://host/file",
            "hf:org/repo@main",
            "catalog:../model.gguf",
            "catalog:/etc/passwd",
            "hf:org/../repo@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "route=hf:org/repo@token?key=secret",
        ] {
            assert!(source(value.into()).is_none(), "{value}");
        }
        for bytes in [
            br#"{"kind":"load","source":"","api_key":"secret"}"#.as_slice(),
            br#"{"kind":"load","source":"","source":"other"}"#,
            br#"{"kind":"load","kind":"invoke","source":""}"#,
            br#"{"kind":"unload","alias":"model","registration_id":1,"confirm":true}"#,
            br#"{"kind":"unload","alias":"model","registration_id":"01","confirm":true}"#,
            br#"{"kind":"unload","alias":"model","registration_id":"1","confirm":false}"#,
            br#"{"kind":"unload","alias":"model","registration_id":"1"}"#,
            br#"{"kind":"invoke","alias":"model","registration_id":"1","prompt":"","chat":false}"#,
        ] {
            assert!(
                serde_json::from_slice::<Input>(bytes)
                    .ok()
                    .and_then(Input::validate)
                    .is_none()
            );
        }
        assert!(matches!(serde_json::from_str::<Input>(r#"{"kind":"unload","alias":"model","registration_id":"18446744073709551615","confirm":true}"#).unwrap().validate(), Some(Intent::Start(Request::Unload(Owner { registration: u64::MAX, .. })))));
    }
}
