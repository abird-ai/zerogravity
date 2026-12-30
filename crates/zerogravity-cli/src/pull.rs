//! Explicit acquisition frontend. Ordinary inspect/run never call this module.
use std::path::PathBuf;
use std::sync::{Arc, atomic::AtomicBool};

#[path = "pull_azure.rs"]
mod azure;
#[path = "pull_candidates.rs"]
mod candidates;
#[path = "pull_components.rs"]
mod components;
#[path = "pull_gcs.rs"]
mod gcs;
#[path = "pull_modelscope.rs"]
mod modelscope;
#[cfg(any(feature = "tui", feature = "web", feature = "model-qwen35"))]
#[path = "pull_native.rs"]
pub(crate) mod native;
#[path = "pull_object.rs"]
mod object;
#[path = "pull_oci.rs"]
mod oci;
#[path = "pull_s3.rs"]
mod s3;
use crate::signals;
#[path = "pull_monitor.rs"]
mod monitor;
#[path = "pull_xet.rs"]
mod xet;
use zerogravity::acquisition::http::{HttpOptions, HttpsClient};
use zerogravity::acquisition::{self, Provider, PullLimits, PullRequest, Selection};
use zerogravity::artifacts::{HubSelection, PullMode, cached, transfer_admission as admission};
use zerogravity::cache::{
    CacheOptions, CacheStore, CommitOutcome, PublishedSnapshot, SnapshotLease,
};
#[cfg(test)]
use zerogravity::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};
use zerogravity::{Error, Result};

#[cfg(test)]
use zerogravity::cache::TransferAdmission;

const DISK_DEFAULT: u64 = 16 * 1024 * 1024 * 1024;
const MEMORY_DEFAULT: u64 = 128 * 1024 * 1024;

#[cfg(windows)]
pub(super) fn check_console() -> Result<()> {
    if crate::output::reporter().download_interaction() == crate::output::Switch::Always {
        return Err(Error::Unsupported("This catalog acquisition route does not support single-key controls; select explicit files for interactive pull, or omit --interactive=always and use Ctrl-C to cancel.".into()));
    }
    Ok(())
}

pub(super) fn report_publication(snapshot: &PublishedSnapshot) {
    for name in snapshot.by_name() {
        crate::output::emit!(Status, "By-name: by-name/{name}");
    }
    if let Some(warning) = snapshot.by_name_warning() {
        crate::output::emit!(
            Warning,
            "canonical snapshot is durable; by-name projection unavailable: {warning}"
        );
    }
}

// Test-only spawn scheduling: another case's child can inherit temporary cache
// descriptors until CLOEXEC. Intentional concurrency within a case is retained.
#[cfg(test)]
static PROCESS_FIXTURE_SCHEDULE: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[derive(Debug, PartialEq, Eq)]
enum Action {
    Help,
    List,
    Inspect(String),
    Verify(String),
    Fetch(PullRequest),
    Quant(acquisition::GgufQuantRequest),
    Filters(acquisition::filters::FilterRequest),
    Components(String),
}
#[derive(Debug)]
struct Options {
    action: Action,
    root: Option<PathBuf>,
    disk: u64,
    memory: u64,
    max_file: Option<u64>,
    unknown_size_cap: Option<u64>,
    max_snapshot: Option<u64>,
    max_files: Option<usize>,
    metadata: Option<usize>,
    pages: Option<usize>,
    timeout: Option<u64>,
    reference: Option<String>,
    dry_run: bool,
    offline: bool,
}
fn invalid() -> Error {
    // Do not echo unknown argv: a mistaken token option must stay out of logs.
    Error::Malformed("invalid pull arguments; use pull --help (tokens are environment-only)".into())
}
fn parse(args: &[String]) -> Result<Options> {
    if args.len() > 8192 || args.iter().any(|s| s.len() > 4096) {
        return Err(Error::Limit("pull arguments exceed bounds".into()));
    }
    let first = args.first().ok_or_else(invalid)?;
    if matches!(first.as_str(), "help" | "--help" | "-h") {
        return if args.len() == 1 {
            Ok(Options {
                action: Action::Help,
                root: None,
                disk: DISK_DEFAULT,
                memory: MEMORY_DEFAULT,
                max_file: None,
                unknown_size_cap: None,
                max_snapshot: None,
                max_files: None,
                metadata: None,
                pages: None,
                timeout: None,
                reference: None,
                dry_run: false,
                offline: false,
            })
        } else {
            Err(invalid())
        };
    }
    let mut rest = args[1..].iter();
    let provider = match first.as_str() {
        "hf" => Some(Provider::HuggingFace),
        "github" => Some(Provider::GitHub),
        "list" | "inspect" | "verify" | "components" => None,
        _ => return Err(invalid()),
    };
    let positional = if first == "list" {
        None
    } else {
        Some(rest.next().ok_or_else(invalid)?.clone())
    };
    let mut result = Options {
        action: Action::List,
        root: None,
        disk: DISK_DEFAULT,
        memory: MEMORY_DEFAULT,
        max_file: None,
        unknown_size_cap: None,
        max_snapshot: None,
        max_files: None,
        metadata: None,
        pages: None,
        timeout: None,
        reference: None,
        dry_run: false,
        offline: false,
    };
    let mut revision = None;
    let mut release = None;
    let mut asset = None;
    let mut subfolder = None;
    let mut files = Vec::new();
    let mut quant = None;
    let mut includes = Vec::new();
    let mut excludes = Vec::new();
    let mut bundle = false;
    let mut seen = std::collections::BTreeSet::new();
    while let Some(flag) = rest.next() {
        if !matches!(flag.as_str(), "--file" | "--include" | "--exclude")
            && !seen.insert(flag.as_str())
        {
            return Err(invalid());
        }
        match flag.as_str() {
            "--offline" => result.offline = true,
            "--dry-run" => result.dry_run = true,
            "--bundle" => bundle = true,
            "--cache"
            | "--ref"
            | "--revision"
            | "--release"
            | "--asset"
            | "--file"
            | "--quant"
            | "--include"
            | "--exclude"
            | "--subfolder"
            | "--disk-limit-bytes"
            | "--memory-limit-bytes"
            | "--max-file-bytes"
            | "--unknown-size-cap-bytes"
            | "--max-snapshot-bytes"
            | "--max-files"
            | "--max-metadata-bytes"
            | "--max-pages"
            | "--timeout-seconds" => {
                let value = rest.next().ok_or_else(invalid)?;
                if value.is_empty() {
                    return Err(invalid());
                }
                let number = || {
                    value
                        .parse::<u64>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(invalid)
                };
                let count = || usize::try_from(number()?).map_err(|_| invalid());
                match flag.as_str() {
                    "--cache" => {
                        let path = PathBuf::from(value);
                        if !path.is_absolute() {
                            return Err(invalid());
                        }
                        result.root = Some(path);
                    }
                    "--ref" => {
                        if value.chars().any(char::is_control) {
                            return Err(invalid());
                        }
                        result.reference = Some(value.clone());
                    }
                    "--revision" => revision = Some(value.clone()),
                    "--release" => release = Some(value.clone()),
                    "--asset" => asset = Some(value.clone()),
                    "--file" => files.push(value.clone()),
                    "--quant" => quant = Some(value.clone()),
                    "--include" => includes.push(value.clone()),
                    "--exclude" => excludes.push(value.clone()),
                    "--subfolder" => subfolder = Some(value.clone()),
                    "--disk-limit-bytes" => result.disk = number()?,
                    "--memory-limit-bytes" => result.memory = number()?,
                    "--max-file-bytes" => result.max_file = Some(number()?),
                    "--unknown-size-cap-bytes" => result.unknown_size_cap = Some(number()?),
                    "--max-snapshot-bytes" => result.max_snapshot = Some(number()?),
                    "--max-files" => result.max_files = Some(count()?),
                    "--max-metadata-bytes" => result.metadata = Some(count()?),
                    "--max-pages" => result.pages = Some(count()?),
                    "--timeout-seconds" => {
                        let seconds = number()?;
                        if seconds > 86400 {
                            return Err(invalid());
                        }
                        result.timeout = Some(seconds);
                    }
                    _ => unreachable!(),
                }
            }
            _ => return Err(invalid()),
        }
    }
    // The cap authorizes online unknown-body transfer only. Reject it before
    // reading a component plan/cache or touching credentials/client state.
    if result.unknown_size_cap.is_some()
        && (result.offline || (provider.is_none() && first != "components"))
    {
        return Err(invalid());
    }
    limits(&result)?;
    if let Some(provider) = provider {
        if let Some(tag) = quant {
            if bundle
                || !files.is_empty()
                || !includes.is_empty()
                || release.is_some()
                || asset.is_some()
                || result.unknown_size_cap.is_some()
                || result.offline && result.dry_run
            {
                return Err(invalid());
            }
            if result.offline {
                zerogravity::cache::paths::validate_digest(
                    result.reference.as_deref().ok_or_else(invalid)?,
                )
                .map_err(|_| invalid())?;
            }
            let source = acquisition::CandidateRequest::new(
                provider,
                &positional.ok_or_else(invalid)?,
                &revision.ok_or_else(invalid)?,
                subfolder.as_deref(),
            )?;
            let quant = acquisition::GgufQuantRequest::new(source, &tag)?;
            result.action = if excludes.is_empty() {
                Action::Quant(quant)
            } else {
                Action::Filters(acquisition::filters::FilterRequest::for_quant(
                    quant, excludes,
                )?)
            };
            return Ok(result);
        }
        if bundle || !includes.is_empty() || !excludes.is_empty() {
            if includes.is_empty()
                || !files.is_empty()
                || release.is_some()
                || asset.is_some()
                || result.unknown_size_cap.is_some()
                || result.offline && result.dry_run
            {
                return Err(invalid());
            }
            if result.offline {
                zerogravity::cache::paths::validate_digest(
                    result.reference.as_deref().ok_or_else(invalid)?,
                )
                .map_err(|_| invalid())?;
            }
            let source = acquisition::CandidateRequest::new(
                provider,
                &positional.ok_or_else(invalid)?,
                &revision.ok_or_else(invalid)?,
                subfolder.as_deref(),
            )?;
            result.action = Action::Filters(if bundle {
                acquisition::filters::FilterRequest::bundle(source, includes, excludes)?
            } else {
                acquisition::filters::FilterRequest::new(source, includes, excludes)?
            });
            return Ok(result);
        }
        let (revision, selection) = match (revision, release, asset) {
            (Some(revision), None, None) if !files.is_empty() => (
                revision,
                Selection::Files {
                    paths: files,
                    subfolder,
                },
            ),
            (None, Some(tag), Some(name))
                if provider == Provider::GitHub && files.is_empty() && subfolder.is_none() =>
            {
                (tag, Selection::ReleaseAsset { name })
            }
            _ => return Err(invalid()),
        };
        let request = PullRequest {
            provider,
            repository: positional.ok_or_else(invalid)?,
            revision,
            selection,
        };
        request.validate(&limits(&result)?)?;
        result.action = Action::Fetch(request);
    } else {
        if quant.is_some()
            || bundle
            || !includes.is_empty()
            || !excludes.is_empty()
            || revision.is_some()
            || release.is_some()
            || asset.is_some()
            || subfolder.is_some()
            || !files.is_empty()
            || result.reference.is_some()
            || result.dry_run && first != "components"
        {
            return Err(invalid());
        }
        result.action = match first.as_str() {
            "list" => Action::List,
            "components" => Action::Components(positional.ok_or_else(invalid)?),
            "inspect" => Action::Inspect(positional.ok_or_else(invalid)?),
            "verify" => Action::Verify(positional.ok_or_else(invalid)?),
            _ => unreachable!(),
        };
    }
    Ok(result)
}
fn limits(options: &Options) -> Result<PullLimits> {
    let mut limits = PullLimits::default();
    if let Some(n) = options.max_file {
        limits.cache.max_file_bytes = n;
    }
    if let Some(n) = options.max_snapshot {
        limits.cache.max_snapshot_bytes = n;
    }
    if let Some(n) = options.max_files {
        limits.cache.max_files = n;
    }
    if let Some(n) = options.metadata {
        limits.max_metadata_bytes = n;
    }
    if let Some(n) = options.pages {
        limits.max_pages = n;
    }
    limits.unknown_length_cap = options.unknown_size_cap;
    limits.validate()?;
    Ok(limits)
}
fn cache_options(options: &Options) -> Result<CacheOptions> {
    let mut cache = CacheOptions::new(options.root.clone(), options.disk);
    cache.limits = limits(options)?.cache;
    Ok(cache)
}
fn describe(lease: &SnapshotLease) -> Result<()> {
    use std::io::Write;
    std::io::stdout().write_all(&lease.manifest().canonical_bytes()?)?;
    crate::output::emit!(
        Status,
        "Verified cached data; no model execution support or remote freshness inferred."
    );
    Ok(())
}
fn selected_bytes(exact: Option<u64>, maximum: u64) -> String {
    exact.map_or_else(
        || format!("unknown; reservation maximum {maximum}"),
        |bytes| bytes.to_string(),
    )
}

#[derive(Default)]
struct ProgressDisplay {
    last_report: Option<std::time::Instant>,
    last_path: String,
}
impl ProgressDisplay {
    fn report(
        &mut self,
        event: &acquisition::PullProgress<'_>,
        output: &mut impl std::io::Write,
    ) -> std::io::Result<()> {
        let reporter = crate::output::reporter();
        if !reporter.progress() {
            return Ok(());
        }
        let now = std::time::Instant::now();
        if self.last_path != event.path()
            || event.file_complete()
            || self.last_report.is_none_or(|last| {
                now.duration_since(last) >= std::time::Duration::from_millis(200)
            })
        {
            reporter.write(
                crate::output::Event::Progress(format_args!(
                    "Pull bytes: {}/{} (file {}/{}, cached {}, resumed {})",
                    event.total_bytes(),
                    selected_bytes(event.total_expected_bytes(), event.total_maximum_bytes()),
                    event.file_bytes(),
                    selected_bytes(event.file_total_bytes(), event.file_maximum_bytes()),
                    event.cached_bytes(),
                    event.resumed_bytes()
                )),
                output,
            )?;
            self.last_report = Some(now);
            self.last_path.clear();
            self.last_path.push_str(event.path());
        }
        Ok(())
    }
}

pub(super) fn run(args: &[String]) -> Result<()> {
    if args.first().is_some_and(|arg| arg == "candidates") {
        return candidates::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "xet") {
        return xet::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "modelscope") {
        return modelscope::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "azure") {
        return azure::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "s3") {
        return s3::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "gcs") {
        return gcs::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "oci") {
        return oci::run(&args[1..]);
    }
    if args.first().is_some_and(|arg| arg == "object") {
        return object::run(&args[1..]);
    }
    let options = parse(args)?;
    match &options.action {
        Action::Help => {
            help();
            Ok(())
        }
        Action::List => {
            if let Some(store) = CacheStore::open_if_present(cache_options(&options)?)? {
                for digest in store.list_snapshots()? {
                    println!("{digest}");
                }
            }
            Ok(())
        }
        Action::Inspect(name) | Action::Verify(name) => {
            let store = CacheStore::open_existing(cache_options(&options)?)?;
            describe(&cached(&store, name)?)
        }
        Action::Components(path) => components::run(path, &options),
        Action::Fetch(request) => run_fetch(&options, HubSelection::Files(request), None),
        Action::Quant(request) => run_fetch(&options, HubSelection::Quant(request), None),
        Action::Filters(request) => run_fetch(&options, HubSelection::Filters(request), None),
    }
}
/// Already-resolved direct-provider plans share the same control view.
fn execute_plan(
    store: &CacheStore,
    plan: &acquisition::ResolvedPullPlan,
    transport: &impl acquisition::http::HttpTransport,
    admission: &zerogravity::cache::TransferAdmission,
    cancel: &Arc<AtomicBool>,
) -> Result<acquisition::PullReceipt> {
    crate::command_host::with_default_service(|client| {
        let control = client.runtime().control();
        let operation = control.begin_resolved_download(cancel.clone())?;
        monitor::drive(control, operation, None, |operation| {
            operation.execute_plan(store, plan, transport, admission, None, &mut |_| {})
        })
    })
}

#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    target_os = "linux",
    any(feature = "cpu", feature = "cuda", feature = "hip")
))]
pub(super) fn default_disk_limit() -> u64 {
    DISK_DEFAULT
}

/// Exact catalog acquisition requested by run. Reuse the same hub resolver,
/// bounded monitor, original transaction and cancel flag. No stdout manifest,
/// reference retargeting, fallback source or implicit disk-quota expansion.
#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    target_os = "linux",
    any(feature = "cpu", feature = "cuda", feature = "hip")
))]
pub(super) fn acquire_for_run(
    recipe: &zerogravity::models::QwenPullRecipe,
    root: &std::path::Path,
    disk: u64,
    cancellation: Option<Arc<AtomicBool>>,
) -> Result<()> {
    if cancellation
        .as_ref()
        .is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire))
    {
        return Err(Error::State("acquisition canceled".into()));
    }
    crate::command_host::with_default_service(|service| {
        let runtime = service.runtime();
        let request = recipe.request();
        let filtered = recipe.filter_request()?;
        let selection = filtered
            .as_ref()
            .map_or(HubSelection::Files(&request), HubSelection::Filters);
        let mut bounds = PullLimits::default();
        bounds.cache.max_snapshot_bytes = recipe.bytes();
        let hub = runtime.artifacts().hub(selection, bounds, None, None)?;
        let terminal = monitor::TerminalInput::prepare()?;
        let client = HttpsClient::from_env(
            "https://huggingface.co",
            "huggingface",
            Some("HF_TOKEN"),
            HttpOptions::default(),
        )?;
        let admission = admission(MEMORY_DEFAULT)?;
        let (cancel, _signals) = match cancellation {
            Some(cancel) => (cancel, None),
            None => {
                let cancel = Arc::new(AtomicBool::new(false));
                let signals = signals::CancellationSignals::register(cancel.clone())?;
                (cancel, Some(signals))
            }
        };
        let terminal = monitor::TerminalInput::enter(terminal)?;
        let control = runtime.control();
        let operation = control
            .begin_download(cancel.clone())?
            .expect_snapshot(recipe.snapshot())?;
        let receipt = monitor::drive(control, operation, terminal, |operation| {
            transfer_recipe(operation, &hub, &client, &admission, recipe, root, disk)
        })?;
        match receipt.outcome() {
            CommitOutcome::Durable(snapshot) if snapshot.digest() == recipe.snapshot() => {
                crate::output::emit!(Status, "Verified durable snapshot {}", snapshot.digest());
                report_publication(snapshot);
                Ok(())
            }
            CommitOutcome::DurabilityUnknown { .. } => Err(Error::State(
                "cache publication durability unknown; inspect before retrying".into(),
            )),
            _ => Err(Error::State(
                "acquisition did not publish the required exact snapshot".into(),
            )),
        }
    })
}

#[cfg(all(
    feature = "model-qwen35",
    feature = "text",
    target_os = "linux",
    any(feature = "cpu", feature = "cuda", feature = "hip")
))]
fn transfer_recipe(
    operation: zerogravity::control::DownloadOperation<'_>,
    hub: &zerogravity::artifacts::HubPull<'_>,
    client: &impl acquisition::http::HttpTransport,
    admission: &zerogravity::cache::TransferAdmission,
    recipe: &zerogravity::models::QwenPullRecipe,
    root: &std::path::Path,
    disk: u64,
) -> Result<acquisition::PullReceipt> {
    let cancel = operation.cancel_flag().clone();
    let result = (|| {
        let prepared = hub.resolve(client, admission, &cancel, PullMode::Transfer)?;
        recipe.validate_plan(prepared.plan())?;
        let store = CacheStore::open(CacheOptions::new(Some(root.to_owned()), disk))?;
        Ok((prepared, store))
    })();
    let (prepared, store) = match result {
        Ok(pair) => pair,
        Err(error) => {
            operation.fail(&error);
            return Err(error);
        }
    };
    operation.execute_plan(
        &store,
        prepared.plan(),
        client,
        admission,
        None,
        &mut |_| {},
    )
}

fn hub_client(provider: Provider, timeout: Option<u64>) -> Result<HttpsClient> {
    let (origin, token) = match provider {
        Provider::HuggingFace => ("https://huggingface.co", "HF_TOKEN"),
        Provider::GitHub => ("https://api.github.com", "GITHUB_TOKEN"),
    };
    let mut http_options = HttpOptions::default();
    if let Some(seconds) = timeout {
        http_options.total_timeout = std::time::Duration::from_secs(seconds);
    }
    let mut client = HttpsClient::from_env(origin, provider.label(), Some(token), http_options)?;
    if provider == Provider::GitHub {
        client = client.with_credential_origin("https://raw.githubusercontent.com")?;
    }
    Ok(client)
}

/// Original controlled hub resolver and publisher, independent of terminal
/// presentation. Both frontends own their one operation and worker.
fn transfer_hub(
    operation: zerogravity::control::DownloadOperation<'_>,
    hub: &zerogravity::artifacts::HubPull<'_>,
    client: &impl acquisition::http::HttpTransport,
    admission: &zerogravity::cache::TransferAdmission,
    open: impl FnOnce() -> Result<CacheStore>,
    observe_plan: impl FnOnce(&acquisition::ResolvedPullPlan) -> Result<()>,
) -> Result<acquisition::PullReceipt> {
    let cancel = operation.cancel_flag().clone();
    let result = (|| {
        let prepared = hub.resolve(client, admission, &cancel, PullMode::Transfer)?;
        observe_plan(prepared.plan())?;
        let store = open()?;
        Ok((prepared, store))
    })();
    let (prepared, store) = match result {
        Ok(pair) => pair,
        Err(error) => {
            operation.fail(&error);
            return Err(error);
        }
    };
    operation.execute_prepared(&prepared, &store, client, admission, &mut |_| {})
}

/// Continue a pinned repository choice with the same cancellation as discovery.
pub(super) fn fetch_discovered(args: &[String], cancel: Arc<AtomicBool>) -> Result<()> {
    let options = parse(args)?;
    let Action::Fetch(request) = &options.action else {
        return Err(Error::Malformed("expected a pinned file selection".into()));
    };
    fetch(&options, HubSelection::Files(request), None, Some(cancel))
}

fn run_fetch(
    options: &Options,
    request: HubSelection<'_>,
    native: Option<&acquisition::xet::XetOptions>,
) -> Result<()> {
    fetch(options, request, native, None)
}

fn fetch(
    options: &Options,
    request: HubSelection<'_>,
    native: Option<&acquisition::xet::XetOptions>,
    cancel: Option<Arc<AtomicBool>>,
) -> Result<()> {
    let presentation = crate::output::reporter();
    if (options.offline || options.dry_run)
        && (presentation.download_jsonl()
            || presentation.download_interaction() == crate::output::Switch::Always)
    {
        return Err(Error::Unsupported(
            "JSONL/forced interaction require an online payload transfer".into(),
        ));
    }
    let terminal = if options.offline || options.dry_run {
        None
    } else {
        monitor::TerminalInput::prepare()?
    };
    crate::command_host::with_default_service(|service| {
        let runtime = service.runtime();
        let hub = runtime.artifacts().hub(
            request,
            limits(options)?,
            options.reference.clone(),
            native.cloned(),
        )?;
        let reference = hub.reference();
        // Offline is terminal before client, credentials, signals or admission.
        if options.offline {
            let store = CacheStore::open_existing(cache_options(options)?)?;
            let lease = hub.cached(&store, &AtomicBool::new(false))?;
            match request {
                HubSelection::Filters(filters) if filters.is_bundle() => crate::output::emit!(
                    Status,
                    "Exact pinned opaque Auxiliary-only bundle verified; no filtered copy, model closure, remote uniqueness or execution qualification."
                ),
                HubSelection::Filters(_) => crate::output::emit!(
                    Status,
                    "Full-path filters validated against the exact closed cached snapshot; no filtered copy or remote uniqueness/native execution claim."
                ),
                HubSelection::Quant(_) => crate::output::emit!(
                    Status,
                    "Explicit quant over verified cache subset only; not remote uniqueness, native Xet execution, current freshness/access or inference qualification."
                ),
                HubSelection::Files(_) if native.is_some() => crate::output::emit!(
                    Status,
                    "Offline verified HF data only; cached bytes do not attest native Xet protocol execution, remote freshness or current authorization."
                ),
                HubSelection::Files(_) => {}
            }
            return describe(&lease);
        }
        let client = hub_client(request.provider(), options.timeout)?;
        let admission = admission(options.memory)?;
        let (cancel, _signals) = match cancel {
            Some(cancel) => (cancel, None),
            None => {
                let cancel = Arc::new(AtomicBool::new(false));
                let signals = signals::CancellationSignals::register(cancel.clone())?;
                (cancel, Some(signals))
            }
        };
        let report_plan = |plan: &acquisition::ResolvedPullPlan| {
            crate::output::emit!(
                Verbose,
                "Resolved {}: {} selected file(s)",
                plan.source().provider(),
                plan.files().len()
            );
            crate::output::emit!(Diagnostic, "Pinned revision: {}", plan.source().revision());
            if let HubSelection::Quant(request) = request {
                crate::output::emit!(
                    Status,
                    "Requested GGUF filename tag: {}; not tensor encoding eligibility.",
                    request.quant()
                );
            }
            if let HubSelection::Filters(r) = request {
                crate::output::emit!(
                    Status,
                    "{}: bounded Unicode full-path selection; no model fallback, auto-assembly, runtime or codec eligibility.",
                    if r.is_bundle() {
                        "Opaque Auxiliary-only source bundle"
                    } else {
                        "Closed model filters"
                    }
                );
            }
        };
        if options.dry_run {
            let prepared = hub.resolve(&client, &admission, &cancel, PullMode::Inspect)?;
            let plan = prepared.plan();
            report_plan(plan);
            if native.is_some() {
                println!(
                    "Explicit native Xet: Hub metadata/discovery only; no CAS grants or signed range payloads. No silent compatibility fallback."
                );
            }
            println!(
                "Provider: {}\nRepository: {}\nPinned revision: {}\nSelected bytes: {}",
                plan.source().provider(),
                plan.source().repository(),
                plan.source().revision(),
                selected_bytes(plan.total_bytes(), plan.maximum_bytes())
            );
            for file in plan.files() {
                println!(
                    "{} {} {:?}",
                    file.path(),
                    selected_bytes(file.bytes(), file.maximum_bytes()),
                    file.digest_provenance()
                );
            }
            println!(
                "DRY RUN: metadata only; no model-weight transfer/cache publication or inference qualification."
            );
            return Ok(());
        }
        let terminal = monitor::TerminalInput::enter(terminal)?;
        let control = runtime.control();
        let operation = control.begin_download(cancel.clone())?;
        let receipt = monitor::drive(control, operation, terminal, |operation| {
            transfer_hub(
                operation,
                &hub,
                &client,
                &admission,
                || CacheStore::open(cache_options(options)?),
                |plan| {
                    report_plan(plan);
                    Ok(())
                },
            )
        })?;
        if presentation.download_jsonl() {
            monitor::jsonl_receipt(&receipt, reference)?;
        }
        match receipt.outcome() {
        CommitOutcome::Durable(snapshot) => {
            if !presentation.download_jsonl() {
                println!(
                    "Snapshot: {}\nReference: {reference}\nVerified data only; no inference eligibility implied.",
                    snapshot.digest()
                );
                use std::io::Write;
                std::io::stdout().write_all(&receipt.manifest().canonical_bytes()?)?;
            }
            report_publication(snapshot);
            crate::output::emit!(
                Status,
                "Verified during acquisition; data only, not protection against arbitrary same-user writers or executable model readiness."
            );
            Ok(())
        }
        CommitOutcome::DurabilityUnknown { .. } => Err(Error::State(
            "complete cache binding is visible but durability is unknown; inspect before retrying"
                .into(),
        )),
    }
    })
}

pub(super) fn help() {
    println!(
        "USAGE:
    zerogravity pull hf REPO --revision REV --file PATH [--file PATH ...]
    zerogravity pull candidates --help
    zerogravity pull xet --help
    zerogravity pull hf|github OWNER/REPO --revision REV --quant TAG
    zerogravity pull hf|github OWNER/REPO --revision REV --include GLOB [--exclude GLOB ...]
    zerogravity pull hf|github OWNER/REPO --revision REV --bundle --include GLOB [--include GLOB ...]
    zerogravity pull hf|github OWNER/REPO --revision REV --quant TAG --exclude GLOB
    zerogravity pull github OWNER/REPO --revision REV --file PATH
    zerogravity pull github OWNER/REPO --release TAG --asset NAME
    zerogravity pull components PLAN.json [--dry-run | --offline]
    zerogravity pull object --help
    zerogravity pull oci --help
    zerogravity pull gcs --help
    zerogravity pull modelscope --help
    zerogravity pull s3 --help
    zerogravity pull azure --help
    zerogravity pull list
    zerogravity pull inspect DIGEST_OR_REF
    zerogravity pull verify DIGEST_OR_REF

OPTIONS:
    --cache ABS_PATH           Override XDG cache root
                              Default: $XDG_CACHE_HOME/abird/zerogravity/models
                              (fallback $HOME/.cache/abird/zerogravity/models)
    --ref NAME                 Local reference (default provider/repo/requested-revision)
    --quant TAG                Explicit terminal GGUF filename tag instead of --file; no fallback
                              Tag ASCII letter then letters/digits/_ (1..32); case-insensitive tag only
                              Offline requires --ref SNAPSHOT_DIGEST and a complete role-bound cached subset
                              No remote uniqueness/tensor/inference claim; releases/caps refuse
    --bundle                   Opt-in opaque multi-component source bundle; requires --include
                              ALL files Auxiliary under provider-bundle source identity
                              No model closure/loader/codec inferred; native Xet bundle refuses
                              Supply exact model_index/processor/shard trees yourself
    --include GLOB             Full-path case-exact Unicode fnmatchcase selection (repeatable)
    --exclude GLOB             Remove optional selections or whole competing families (repeatable)
                              Requires --include or --quant; cannot combine --include with --quant
                              * and ? cross /; [] scalar classes; no implicit fallback
                              Offline requires --ref SNAPSHOT_DIGEST with exact closure (no extra files)
    --subfolder PATH           Paths are relative to this repository subfolder
    --dry-run                  Resolve metadata; no model-weight transfer/publication
    --offline                  Verified local cache only; no token/client/provider construction
    --disk-limit-bytes N       Cooperative cache-owned disk policy (default16GiB)
    --memory-limit-bytes N     This process transfer-staging cap (default128MiB, not all RAM)
    --max-file-bytes N --max-snapshot-bytes N --max-files N
    --unknown-size-cap-bytes N Explicit online cap for still-unknown auxiliary bodies
    --max-metadata-bytes N --max-pages N
    --timeout-seconds N        Per HTTP operation total deadline (1..86400, default120)

Component PLAN.json: schema=zerogravity.pull.components.v1, components array
(up to 16) of label, role (weights/config/tokenizer/tiktoken_text/auxiliary), provider
(huggingface/github), repository and revision/files (optional subfolder), or
release/asset. Offline additionally requires snapshot per component. No tokens
or URLs in plans. Original component snapshots remain independent; no atomic
cross-source ref/model-readiness claim. Instead of config + tokenizer,
tiktoken_text requires a full commit and exactly these root files:
config.json, generation_config.json, tokenizer_config.json, tiktoken.model.

Credentials: HF_TOKEN or GITHUB_TOKEN environment only; no token command-line option.
HF --file supports bounded component-local * and ? filters, including offline.
For pinned, sharded HF safetensors weights, select the exact
--file model.safetensors.index.json; the source index supplies all referenced
shards and same-directory known tokenizer, chat-template and processor companions.
Do not request every variant or guess the shard count. Large original sources
need an explicit --disk-limit-bytes above their full admitted snapshot (the
default16GiB is intentionally conservative, and the quota is not free-space
telemetry). Use --dry-run for bounded pin/tree/index metadata only and inspect
the exact pinned revision and selected sizes before any APPLY. Native Xet
--dry-run can refuse a required Xet-backed index without CAS permission; the
ordinary HF metadata route is the inspection alternative. Source acquisition
does not grant model loading, license approval, tokenizer parity or GPU support.
{cancel} requests cooperative cancellation of online pulls; a blocked read
can take its configured HTTP deadline. Progress bytes are logical accepted bytes
including verified cached/resumed prefixes, not a network-throughput measurement.
For HF/GitHub repository pulls, select an exact weight/index or auxiliary path;
same-repository required model closure is added, and missing sidecars or ambiguous
variants refuse. Direct object pulls use only the caller's exact contract and add
no repository closure; see pull object --help. First-seen
SHA256 is weaker than a trusted provider digest. Missing listing sizes may be recovered
from pinned provider metadata or bounded body-free HEAD. Still-unknown auxiliary
bodies require explicit --unknown-size-cap-bytes (positive, <=max-file-bytes);
without opt-in unknown totals refuse. Exact sizes and strict model closure stay unchanged.
The cap is an upper reservation bound, never an expected length; unknown streams
need proved HTTP body completion and have no resume/checkpoint or body retry.
This cap is online-only (including metadata-only dry-run); offline-cap combinations refuse.
HEAD is metadata only and does not establish content digest trust. {maintenance}
CPU/Qwen builds can run a verified GGUF from an existing cache with run-cache.
Acquisition adds no inference formats. Exact-length resume requires a rehashed saved prefix and matching strong ETag;
changed or ignored range responses refuse.",
        cancel = if cfg!(windows) { "Ctrl-C or Ctrl-Break" } else { "SIGINT or SIGTERM" },
        maintenance = if cfg!(windows) {
            "Windows requires a private local NTFS cache. Human by-name aliases, local HF import and reclamation are unavailable."
        } else {
            "Protected cache roots support explicit cache remove; legacy roots are not migrated."
        }
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }
    #[test]
    fn sharded_model_pull_is_one_explicit_index_with_a_separate_disk_admission() {
        let options = parse(&args(&[
            "hf",
            "google/gemma-4-26B-A4B-it",
            "--revision",
            "a".repeat(40).as_str(),
            "--file",
            "model.safetensors.index.json",
            "--disk-limit-bytes",
            "137438953472",
            "--dry-run",
        ]))
        .unwrap();
        assert_eq!(options.disk, 137438953472);
        assert!(options.dry_run);
        let Action::Fetch(request) = options.action else {
            panic!("large HF model metadata selection is not an explicit pull");
        };
        assert_eq!(request.repository, "google/gemma-4-26B-A4B-it");
        assert!(matches!(
            request.selection,
            Selection::Files { paths, subfolder: None }
                if paths == ["model.safetensors.index.json"]
        ));
    }

    #[test]
    fn exact_selection_and_release_are_explicit() {
        let _schedule = PROCESS_FIXTURE_SCHEDULE.lock().unwrap();
        assert!(matches!(
            parse(&args(&[
                "github",
                "a/b",
                "--revision",
                "main",
                "--file",
                "x",
                "--file",
                "y"
            ]))
            .unwrap()
            .action,
            Action::Fetch(_)
        ));
        assert!(matches!(
            parse(&args(&[
                "github",
                "a/b",
                "--release",
                "v1",
                "--asset",
                "tiny.gguf"
            ]))
            .unwrap()
            .action,
            Action::Fetch(PullRequest {
                selection: Selection::ReleaseAsset { .. },
                ..
            })
        ));
        for parts in [
            vec!["hf", "a/b"],
            vec!["hf", "a/b", "--release", "v1", "--asset", "x"],
            vec!["github", "a/b", "--revision", "main", "--file", "../x"],
            vec!["list", "--revision", "main"],
            vec!["github", "a/b", "--token", "secret-value"],
        ] {
            let error = parse(&args(&parts)).unwrap_err().to_string();
            assert!(!error.contains("secret-value"));
        }
    }
    #[test]
    fn limits_duplicate_flags_and_relative_cache_refuse() {
        let _schedule = PROCESS_FIXTURE_SCHEDULE.lock().unwrap();
        for parts in [
            vec!["list", "--cache", "relative"],
            vec!["list", "--max-pages", "0"],
            vec!["list", "--timeout-seconds", "0"],
            vec!["list", "--timeout-seconds", "86401"],
            vec!["list", "--offline", "--offline"],
            vec!["list", "--max-files", "999999"],
        ] {
            assert!(parse(&args(&parts)).and_then(|o| limits(&o)).is_err());
        }
    }
    #[test]
    fn unknown_cap_is_explicit_online_only_and_bounded() {
        let _schedule = PROCESS_FIXTURE_SCHEDULE.lock().unwrap();
        let accepted = parse(&args(&[
            "github",
            "a/b",
            "--revision",
            "main",
            "--file",
            "note.txt",
            "--unknown-size-cap-bytes",
            "4",
            "--max-file-bytes",
            "4",
            "--dry-run",
        ]))
        .unwrap();
        assert_eq!(limits(&accepted).unwrap().unknown_length_cap, Some(4));
        for flags in [
            vec!["--unknown-size-cap-bytes", "0"],
            vec!["--unknown-size-cap-bytes", "5", "--max-file-bytes", "4"],
            vec!["--unknown-size-cap-bytes", "1", "--offline"],
            vec![
                "--unknown-size-cap-bytes",
                "1",
                "--unknown-size-cap-bytes",
                "1",
            ],
        ] {
            let mut input = args(&["hf", "a/b", "--revision", "main", "--file", "note.txt"]);
            input.extend(args(&flags));
            assert!(parse(&input).is_err());
        }
        assert!(
            parse(&args(&[
                "components",
                "missing.json",
                "--offline",
                "--unknown-size-cap-bytes",
                "4"
            ]))
            .is_err()
        );
        assert!(
            parse(&args(&[
                "inspect",
                "missing",
                "--unknown-size-cap-bytes",
                "4"
            ]))
            .is_err()
        );
    }

    #[test]
    fn capped_progress_never_reports_the_reservation_as_an_exact_total() {
        let _schedule = PROCESS_FIXTURE_SCHEDULE.lock().unwrap();
        use std::io::Cursor;
        use zerogravity::acquisition::http::{HttpRequest, HttpResponse, HttpTransport};
        use zerogravity::acquisition::{ResolvedFile, ResolvedPullPlan};
        use zerogravity::cache::{ByteLength, FileRole, Manifest, ManifestEntry, ManifestSource};
        let root =
            std::env::temp_dir().join(format!("zg-pull-capped-progress-{}", std::process::id()));
        assert!(!root.exists());
        let store = CacheStore::open(CacheOptions::new(Some(root.clone()), DISK_DEFAULT)).unwrap();
        let arbiter = ResourceArbiter::new();
        let resource = PhysicalDeviceKey::new("test-host", "capped-progress").unwrap();
        arbiter.register(resource.clone(), MEMORY_DEFAULT).unwrap();
        let admission = TransferAdmission {
            arbiter,
            resource,
            owner: ResourceOwner::new("fixture", "capped-progress").unwrap(),
        };
        let hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let source = ManifestSource::new("github", "fixture/progress", "1".repeat(40)).unwrap();
        let seeded = Manifest::new(
            source.clone(),
            vec![ManifestEntry::new("old", hash, 3, FileRole::Auxiliary).unwrap()],
            &Default::default(),
        )
        .unwrap();
        let mut tx = store
            .begin(seeded, &admission, Arc::new(AtomicBool::new(false)))
            .unwrap();
        tx.import_object("old", &mut Cursor::new(b"abc")).unwrap();
        tx.commit(None).unwrap();
        let bounds = PullLimits {
            unknown_length_cap: Some(4),
            ..PullLimits::default()
        };
        let file = |path, sha| {
            ResolvedFile::new_with_length(
                path,
                "https://fixture.invalid/?secret=HIDDEN",
                FileRole::Auxiliary,
                ByteLength::AtMost(4),
                sha,
                path,
            )
            .unwrap()
        };
        let plan = ResolvedPullPlan::new(
            source,
            vec![file("cached", Some(hash.into())), file("download", None)],
            &bounds,
        )
        .unwrap();
        assert_eq!(plan.total_bytes(), None);
        assert_eq!(
            selected_bytes(plan.total_bytes(), plan.maximum_bytes()),
            "unknown; reservation maximum 8"
        );
        struct Body;
        impl HttpTransport for Body {
            fn get(&self, _: &HttpRequest, _: &AtomicBool) -> Result<HttpResponse> {
                Ok(HttpResponse {
                    status: 200,
                    headers: [("transfer-encoding".into(), "chunked".into())].into(),
                    body: Box::new(Cursor::new(b"body")),
                })
            }
        }
        let mut output = Vec::new();
        let mut reached_cap_before_eof = false;
        let mut completed = false;
        let receipt = acquisition::execute_with_progress(
            &store,
            &plan,
            &Body,
            &admission,
            &Arc::new(AtomicBool::new(false)),
            None,
            &mut |event| {
                if event.path() == "download" && event.file_bytes() == 4 {
                    reached_cap_before_eof |= !event.file_complete();
                    completed |= event.file_complete();
                    if !event.file_complete() {
                        assert_eq!(event.file_total_bytes(), None);
                    }
                }
                // A fresh formatter exposes every event without timing assumptions.
                ProgressDisplay::default()
                    .report(event, &mut output)
                    .unwrap();
            },
        )
        .unwrap();
        let output = String::from_utf8(output).unwrap();
        assert!(reached_cap_before_eof && completed);
        assert!(output.contains("unknown; reservation maximum"));
        assert!(!output.contains("7/8"));
        assert!(!output.contains("4/4"));
        assert!(!output.contains("HIDDEN"));
        assert!(!output.contains("https://"));
        assert_eq!(
            receipt.files().iter().map(|file| file.bytes()).sum::<u64>(),
            7
        );
        assert_eq!(receipt.files()[0].bytes(), 3);
        assert_eq!(
            admission
                .arbiter
                .snapshot(&admission.resource)
                .unwrap()
                .reserved,
            0
        );
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn byte_progress_reports_actual_cache_and_transfer_without_urls() {
        let _schedule = PROCESS_FIXTURE_SCHEDULE.lock().unwrap();
        use std::io::Cursor;
        use std::sync::atomic::Ordering;
        use zerogravity::acquisition::http::{HttpRequest, HttpResponse, HttpTransport};
        use zerogravity::acquisition::{ResolvedFile, ResolvedPullPlan};
        use zerogravity::cache::{CacheLimits, FileRole, Manifest, ManifestEntry, ManifestSource};
        let root = std::env::temp_dir().join(format!("zg-pull-progress-{}", std::process::id()));
        assert!(!root.exists());
        let store = CacheStore::open(CacheOptions::new(Some(root.clone()), DISK_DEFAULT)).unwrap();
        // An isolated test arbiter avoids sharing the production-domain registration
        // with other parallel tests. Production still uses process_shared().
        let arbiter = ResourceArbiter::new();
        let resource = PhysicalDeviceKey::new("test-host", "progress").unwrap();
        arbiter.register(resource.clone(), MEMORY_DEFAULT).unwrap();
        let admission = TransferAdmission {
            arbiter,
            resource,
            owner: ResourceOwner::new("test", "progress").unwrap(),
        };
        let hash = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let source = ManifestSource::new("github", "fixture/progress", "1".repeat(40)).unwrap();
        let old = Manifest::new(
            source.clone(),
            vec![ManifestEntry::new("old", hash, 3, FileRole::Auxiliary).unwrap()],
            &CacheLimits::default(),
        )
        .unwrap();
        let mut tx = store
            .begin(old, &admission, Arc::new(AtomicBool::new(false)))
            .unwrap();
        tx.import_object("old", &mut Cursor::new(b"abc")).unwrap();
        tx.commit(None).unwrap();
        struct FixtureTransport(std::sync::atomic::AtomicUsize);
        impl HttpTransport for FixtureTransport {
            fn get(&self, _: &HttpRequest, _: &AtomicBool) -> Result<HttpResponse> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(HttpResponse {
                    status: 200,
                    headers: Default::default(),
                    body: Box::new(Cursor::new(b"body")),
                })
            }
        }
        let plan = ResolvedPullPlan::new(
            source,
            vec![
                ResolvedFile::new(
                    "cached",
                    "https://fixture.invalid/?token=secret-value",
                    FileRole::Auxiliary,
                    3,
                    Some(hash.into()),
                    "cached",
                )
                .unwrap(),
                ResolvedFile::new(
                    "download",
                    "https://fixture.invalid/?token=secret-value",
                    FileRole::Auxiliary,
                    4,
                    None,
                    "download",
                )
                .unwrap(),
            ],
            &PullLimits::default(),
        )
        .unwrap();
        let transport = FixtureTransport(Default::default());
        let mut display = ProgressDisplay::default();
        let mut output = Vec::new();
        acquisition::execute_with_progress(
            &store,
            &plan,
            &transport,
            &admission,
            &Arc::new(AtomicBool::new(false)),
            None,
            &mut |event| display.report(event, &mut output).unwrap(),
        )
        .unwrap();
        let output = String::from_utf8(output).unwrap();
        assert!(
            output.contains("Pull bytes: 7/7 (file 4/4, cached 3, resumed 0)"),
            "{output}"
        );
        assert!(!output.contains("secret-value"));
        assert!(!output.contains("https://"));
        assert_eq!(transport.0.load(Ordering::Relaxed), 1);
        assert_eq!(
            admission
                .arbiter
                .snapshot(&admission.resource)
                .unwrap()
                .reserved,
            0
        );
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn real_process_signals_cancel_pull_and_preserve_previous_reference() {
        let _schedule = PROCESS_FIXTURE_SCHEDULE.lock().unwrap();
        use std::io::{BufRead, BufReader};
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};
        struct OwnedChild(std::process::Child);
        impl Drop for OwnedChild {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        for signal in ["-INT", "-TERM"] {
            let root = std::env::temp_dir()
                .join(format!("zg-pull-signal-{}-{signal}", std::process::id()));
            assert!(!root.exists());
            let mut child = OwnedChild(
                Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--ignored",
                        "--exact",
                        "pull::tests::signal_child",
                        "--nocapture",
                    ])
                    .env("ZG_PULL_SIGNAL_FIXTURE", &root)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::inherit())
                    .spawn()
                    .unwrap(),
            );
            let stdout = child.0.stdout.take().unwrap();
            let (send, recv) = std::sync::mpsc::channel();
            let reader = std::thread::spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    if line.unwrap().ends_with("PULL_SIGNAL_READY") {
                        let _ = send.send(());
                    }
                }
            });
            recv.recv_timeout(Duration::from_secs(15))
                .expect("child reached real body read");
            assert!(
                Command::new("kill")
                    .args([signal, &child.0.id().to_string()])
                    .status()
                    .unwrap()
                    .success()
            );
            let deadline = Instant::now() + Duration::from_secs(15);
            let status = loop {
                if let Some(status) = child.0.try_wait().unwrap() {
                    break status;
                }
                assert!(Instant::now() < deadline, "signal child did not retire");
                std::thread::sleep(Duration::from_millis(10));
            };
            reader.join().unwrap();
            assert!(status.success(), "signal child failed: {status}");
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "owned child helper; invoked only by real-process signal test"]
    fn signal_child() {
        use std::io::{Cursor, Read, Write};
        use std::sync::atomic::Ordering;
        use std::time::{Duration, Instant};
        use zerogravity::cache::{CacheLimits, FileRole, Manifest, ManifestEntry, ManifestSource};
        let root = PathBuf::from(std::env::var_os("ZG_PULL_SIGNAL_FIXTURE").unwrap());
        let store = CacheStore::open(CacheOptions::new(Some(root), DISK_DEFAULT)).unwrap();
        let admission = admission(MEMORY_DEFAULT).unwrap();
        let make = |revision: &str, hash: String| {
            Manifest::new(
                ManifestSource::new("github", "fixture/source", revision).unwrap(),
                vec![ManifestEntry::new("tiny", hash, 3, FileRole::Auxiliary).unwrap()],
                &CacheLimits::default(),
            )
            .unwrap()
        };
        let old = make(
            &"1".repeat(40),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into(),
        );
        let mut initial = store
            .begin(old, &admission, Arc::new(AtomicBool::new(false)))
            .unwrap();
        initial
            .import_object("tiny", &mut Cursor::new(b"abc"))
            .unwrap();
        initial.commit(Some("previous")).unwrap();
        let previous = store
            .resolve_ref("previous")
            .unwrap()
            .manifest()
            .digest()
            .unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let guard = signals::CancellationSignals::register(cancel.clone()).unwrap();
        let mut tx = store
            .begin(
                make(&"2".repeat(40), "0".repeat(64)),
                &admission,
                cancel.clone(),
            )
            .unwrap();
        assert!(
            admission
                .arbiter
                .snapshot(&admission.resource)
                .unwrap()
                .reserved
                > 0
        );
        struct WaitingReader {
            cancel: Arc<AtomicBool>,
            read: bool,
        }
        impl Read for WaitingReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                if !self.read {
                    self.read = true;
                    buffer[0] = b'a';
                    return Ok(1);
                }
                println!("PULL_SIGNAL_READY");
                std::io::stdout().flush()?;
                let deadline = Instant::now() + Duration::from_secs(12);
                while !self.cancel.load(Ordering::Acquire) {
                    if Instant::now() >= deadline {
                        return Err(std::io::Error::other("fixture signal deadline"));
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(std::io::Error::other("fixture observed cancellation"))
            }
        }
        assert!(
            tx.import_object(
                "tiny",
                &mut WaitingReader {
                    cancel: cancel.clone(),
                    read: false
                }
            )
            .is_err()
        );
        assert!(cancel.load(Ordering::Acquire));
        drop(tx);
        assert_eq!(
            store
                .resolve_ref("previous")
                .unwrap()
                .manifest()
                .digest()
                .unwrap(),
            previous
        );
        assert_eq!(
            admission
                .arbiter
                .snapshot(&admission.resource)
                .unwrap()
                .reserved,
            0
        );
        assert_eq!(store.usage().unwrap().reserved_bytes, 0);
        drop(guard);
        cancel.store(false, Ordering::Release);
        signal_hook::low_level::raise(signal_hook::consts::SIGINT).unwrap();
        signal_hook::low_level::raise(signal_hook::consts::SIGTERM).unwrap();
        assert!(
            !cancel.load(Ordering::Acquire),
            "scoped callbacks were not removed"
        );
    }
}
