//! Normal model commands; the original SDK/cache owners retain all authority.
use crate::args::{Format, ModelRead};
use zerogravity::{Client, Error, Result, run_policy::SourceSelector};

#[cfg(windows)]
pub(super) const NO_RECLAIM: &str =
    "Snapshot reclamation (including dry-run) is unavailable on Windows.";
#[cfg(windows)]
pub(super) const NO_BY_NAME: &str = "Human by-name aliases and projection are unavailable on Windows; use a canonical reference or snapshot digest.";
#[cfg(windows)]
pub(super) const NO_IMPORT: &str = "Local HF cache import is unavailable on Windows; model pull is a separate explicit acquisition.";

fn wait<T>(operation: zerogravity::service::Operation<T>) -> Result<T> {
    operation
        .wait()
        .map_err(zerogravity::control::ControlError::into_core)
}

pub(super) fn search(args: &[String]) -> Result<()> {
    let query = match args {
        [] => None,
        [query] => Some(query.to_ascii_lowercase()),
        _ => {
            return Err(Error::Malformed(
                "model search accepts at most one query".into(),
            ));
        }
    };
    println!("Known model families (intent only; not cache or execution status):");
    for model in zerogravity::targets::MODEL_TARGETS {
        if query.as_ref().is_none_or(|q| {
            model.slug.to_ascii_lowercase().contains(q)
                || model
                    .repository
                    .is_some_and(|r| r.to_ascii_lowercase().contains(q))
        }) {
            println!(
                "{}  {}  {}",
                model.slug,
                model.task.label(),
                model.source_status.label()
            );
        }
    }
    Ok(())
}

/// Browse and manage the selected document's discovery sources. No second
/// catalog, cache or credential store; remote queries are explicit.
pub(super) fn discovery(
    operation: &str,
    args: &[String],
    selection: Option<(&str, &str)>,
    offline: bool,
    format: Format,
) -> Result<()> {
    crate::command_host::with_default_service(|client| {
        discovery_with_client(client, operation, args, selection, offline, format)
    })
}

fn discovery_with_client(
    client: &Client,
    operation: &str,
    args: &[String],
    selection: Option<(&str, &str)>,
    offline: bool,
    format: Format,
) -> Result<()> {
    use zerogravity::{
        client::{ConfigurationTarget, SourceQuery},
        discovery::{Kind, Source},
    };
    let bad =
        || Error::Malformed("invalid discovery command; see model sources/browse --help".into());
    let target = ConfigurationTarget::new(
        crate::config_cli::selected_path(selection)?,
        selection.is_none(),
    )?;
    let native = client.sources(target);
    let observed = wait(native.list())?;
    let mut sources = observed.entries().to_vec();
    if operation == "sources" {
        match args {
            [] => {}
            [op] if op == "list" => {}
            [op, name, kind, scope @ ..]
                if matches!(op.as_str(), "add" | "edit") && scope.len() <= 1 =>
            {
                let kind = match kind.as_str() {
                    "hf" | "hugging_face" => Kind::HuggingFace,
                    "github" | "gh" => Kind::Github,
                    "local" => Kind::Local,
                    _ => return Err(bad()),
                };
                let existing = sources.iter().position(|source| &source.name == name);
                if (op == "add") == existing.is_some() {
                    return Err(Error::State(
                        "source already exists or does not exist".into(),
                    ));
                }
                let source = Source {
                    name: name.clone(),
                    kind,
                    scope: scope.first().cloned(),
                    enabled: existing.is_none_or(|i| sources[i].enabled),
                };
                if let Some(i) = existing {
                    sources[i] = source;
                } else {
                    sources.push(source);
                }
                wait(native.replace(observed.clone(), sources.clone()))?;
            }
            [op, name] if matches!(op.as_str(), "remove" | "enable" | "disable") => {
                let i = sources
                    .iter()
                    .position(|source| &source.name == name)
                    .ok_or_else(bad)?;
                if op == "remove" {
                    sources.remove(i);
                } else {
                    sources[i].enabled = op == "enable";
                }
                wait(native.replace(observed.clone(), sources.clone()))?;
            }
            _ => return Err(bad()),
        }
        if format == Format::Json {
            return crate::output::json(&sources);
        }
        for s in sources {
            println!(
                "{}  {}  {}{}",
                s.name,
                s.kind.label(),
                s.scope.as_deref().unwrap_or("default"),
                if s.enabled { "" } else { " · disabled" }
            );
        }
        return Ok(());
    }
    let (name, rest) = if operation == "search" {
        let pos = args.iter().position(|a| a == "--source").ok_or_else(bad)?;
        if pos + 2 != args.len() {
            return Err(bad());
        }
        (&args[pos + 1], &args[..pos])
    } else {
        args.split_first().ok_or_else(bad)?
    };
    let mut query = "";
    let mut page = 0;
    let mut cursor: Option<&str> = None;
    let mut rest = rest.iter();
    while let Some(arg) = rest.next() {
        if arg == "--page" {
            page = rest.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
        } else if arg == "--cursor" {
            cursor = Some(rest.next().ok_or_else(bad)?.as_str());
        } else if query.is_empty() && !arg.starts_with('-') {
            query = arg;
        } else {
            return Err(bad());
        }
    }
    let Some(source) = sources.iter().find(|s| &s.name == name && s.enabled) else {
        if operation != "browse" || !query.is_empty() || page != 0 || cursor.is_some() {
            return Err(bad());
        }
        #[cfg(all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        ))]
        {
            let repository = wait(native.repository(name.clone(), offline))?;
            if format == Format::Json {
                return crate::output::json(&repository);
            }
            println!("{}", repository.locator);
            for f in repository.files {
                println!(
                    "{}  {}  {}",
                    f.path,
                    f.bytes.map_or("unknown".into(), |n| n.to_string()),
                    f.role
                );
            }
            return Ok(());
        }
        #[cfg(not(all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        )))]
        return Err(Error::Unsupported(
            "remote repository discovery requires acquisition".into(),
        ));
    };
    #[cfg(not(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    )))]
    if source.kind != Kind::Local && !offline {
        return Err(Error::Unsupported(
            "remote discovery requires acquisition; use --offline for curated metadata".into(),
        ));
    }
    let curated = offline && source.kind != Kind::Local;
    let mut result = wait(native.browse(SourceQuery {
        source: name.clone(),
        expected_kind: None,
        query: if curated { String::new() } else { query.into() },
        page,
        // Legacy local/curated views ignore remote cursors.
        cursor: if curated || source.kind == Kind::Local {
            None
        } else {
            cursor.map(str::to_owned)
        },
        online: !offline,
        offline,
    }))?
    .result;
    if curated {
        result
            .entries
            .retain(|entry| entry.name.to_lowercase().contains(&query.to_lowercase()));
    }
    if format == Format::Json {
        return crate::output::json(&result);
    }
    for e in result.entries {
        println!(
            "{}  {}{}",
            e.name,
            e.locator,
            if e.payload_hold {
                " · payload hold"
            } else {
                ""
            }
        );
    }
    if result.more {
        if let Some(cursor) = result.next_cursor {
            println!("More results: --page {} --cursor {}", page + 1, cursor);
        } else {
            println!("More results: use --page {}", page + 1);
        }
    }
    Ok(())
}

#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
pub(super) fn pull(args: &[String]) -> Result<()> {
    use zerogravity::cache::provenance::ProviderLocator;
    let first = args.first().ok_or_else(|| {
        Error::Malformed(
            "model pull requires an explicit provider source and selection; see model pull --help"
                .into(),
        )
    })?;
    if matches!(
        first.as_str(),
        "hf" | "github"
            | "candidates"
            | "xet"
            | "modelscope"
            | "azure"
            | "s3"
            | "gcs"
            | "oci"
            | "object"
            | "components"
    ) {
        return crate::pull::run(args);
    }
    let normalized = zerogravity::discovery::normalize_locator(first);
    let (provider, value) = match SourceSelector::parse(&normalized)? {
        SourceSelector::HuggingFace(value) => ("huggingface", value),
        SourceSelector::GitHub(value) => ("github", value),
        _ => return Err(Error::Unsupported("model pull requires an explicit hf: or gh: locator and file/quant selection; no implicit acquisition".into())),
    };
    let locator = ProviderLocator::parse(provider, &value)?;
    if provider == "huggingface"
        && zerogravity::targets::MODEL_TARGETS.iter().any(|t| {
            t.payload_hold
                && t.repository
                    .is_some_and(|repo| repo.eq_ignore_ascii_case(&locator.repository))
        })
    {
        return Err(Error::Unsupported(
            "Repository is on an explicit model payload hold".into(),
        ));
    }
    let options = &args[1..];
    let default_model = options.is_empty() || options == ["--dry-run"];
    #[cfg(windows)]
    if default_model {
        // Catalog/default selection can do IO before reaching the transfer monitor.
        crate::pull::check_console()?;
    }
    #[cfg(feature = "model-qwen35")]
    if default_model
        && provider == "huggingface"
        && let Some(target) = zerogravity::targets::MODEL_TARGETS
            .iter()
            .find(|t| t.repository == Some(locator.repository.as_str()))
        && let Ok(recipe) = zerogravity::models::QwenPullRecipe::for_target(target.slug)
        && locator
            .revision
            .as_deref()
            .is_none_or(|revision| revision == recipe.revision())
    {
        if crate::output::reporter().download_jsonl() {
            return Err(Error::Unsupported("JSONL download events require an explicit file or quant selection, not a catalog recipe".into()));
        }
        if !options.is_empty() {
            let zerogravity::acquisition::Selection::Files { paths, .. } =
                recipe.request().selection
            else {
                unreachable!("catalog recipe has exact members")
            };
            println!(
                "{}@{}\nSnapshot: {}\nSelected bytes: {}\n{}\nDRY RUN: pinned catalog recipe; no transfer.",
                recipe.repository(),
                recipe.revision(),
                recipe.snapshot(),
                recipe.bytes(),
                paths.join("\n")
            );
            return Ok(());
        }
        let intent = crate::pull::native::Intent::parse(target.slug, "")?;
        return crate::command_host::with_default_service(|client| {
            let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let _signals = crate::signals::CancellationSignals::register(cancel.clone())?;
            crate::output::emit!(Status, "{}", intent.confirmation()?);
            let acquired = crate::command_host::wait_operation(
                client.pull(intent.request(false)?).start(),
                &cancel,
            )?;
            let warning = match acquired.receipt().outcome() {
                zerogravity::cache::CommitOutcome::Durable(snapshot)
                    if snapshot.by_name_warning().is_some() =>
                {
                    " · by-name projection unavailable"
                }
                _ => "",
            };
            println!("Durable snapshot: {}{warning}", acquired.snapshot());
            Ok(())
        });
    }
    // An explicit pull without a selector chooses only an unambiguous original.
    // Inspect once and carry its immutable commit into the ordinary transfer.
    if default_model && provider == "huggingface" {
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let _signals = crate::signals::CancellationSignals::register(cancel.clone())?;
        let observed = zerogravity::discovery::files(&normalized, false, &cancel)?;
        let mut canonical = original_args(&locator, &observed)?;
        canonical.extend_from_slice(options);
        return crate::pull::fetch_discovered(&canonical, cancel);
    }
    if options.is_empty() {
        return Err(Error::Malformed("Select repository files or quantization: model browse REPOSITORY_URL, then model pull SOURCE --file PATH or --quant TAG".into()));
    }
    let mut canonical = vec![
        if provider == "huggingface" {
            "hf".into()
        } else {
            "github".into()
        },
        locator.repository,
    ];
    if let Some(revision) = locator.revision {
        if options.iter().any(|arg| arg == "--revision") {
            return Err(Error::Malformed("specify the revision only once".into()));
        }
        canonical.extend(["--revision".into(), revision]);
    } else if provider == "huggingface" && !options.iter().any(|arg| arg == "--revision") {
        canonical.extend(["--revision".into(), "main".into()]);
    }
    canonical.extend_from_slice(options);
    crate::pull::run(&canonical)
}

#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
fn original_args(
    locator: &zerogravity::cache::provenance::ProviderLocator,
    repository: &zerogravity::discovery::Repository,
) -> Result<Vec<String>> {
    if repository.payload_hold {
        return Err(Error::Unsupported(
            "Repository is on an explicit model payload hold".into(),
        ));
    }
    let paths = repository.original_model_paths();
    let [path] = paths.as_slice() else {
        return Err(Error::Unsupported("No unique original model in this repository. Use model browse to inspect variants, --file for an exact model, or --quant TAG in a GGUF repository.".into()));
    };
    let pin = repository
        .locator
        .strip_prefix("hf:")
        .and_then(|s| s.rsplit_once('@'))
        .filter(|(repo, pin)| *repo == locator.repository && immutable(pin))
        .map(|(_, pin)| pin)
        .filter(|pin| {
            locator
                .revision
                .as_ref()
                .is_none_or(|r| !immutable(r) || r.eq_ignore_ascii_case(pin))
        })
        .ok_or_else(|| {
            Error::Malformed(
                "inspection must pin the selected Hugging Face repository and revision".into(),
            )
        })?;
    Ok(vec![
        "hf".into(),
        locator.repository.clone(),
        "--revision".into(),
        pin.into(),
        "--file".into(),
        (*path).into(),
    ])
}

#[cfg(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
fn immutable(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(all(
    test,
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
))]
mod pull_tests {
    use super::*;
    use zerogravity::{
        cache::provenance::ProviderLocator,
        discovery::{File, Repository},
    };
    #[test]
    fn automatic_original_preserves_pin_and_refuses_ambiguity_or_hold() {
        let pin = "a".repeat(40);
        let file = |path: &str| File {
            path: path.into(),
            role: "index".into(),
            bytes: None,
        };
        let mut repo = Repository {
            locator: format!("hf:team/model@{pin}"),
            files: vec![file("model.safetensors.index.json")],
            payload_hold: false,
            curated: None,
        };
        let locator = |value: &str| ProviderLocator::parse("huggingface", value).unwrap();
        assert_eq!(
            original_args(&locator("team/model@release"), &repo).unwrap(),
            [
                "hf",
                "team/model",
                "--revision",
                &pin,
                "--file",
                "model.safetensors.index.json"
            ]
        );
        assert!(original_args(&locator("team/other"), &repo).is_err());
        assert!(original_args(&locator(&format!("team/model@{}", "b".repeat(40))), &repo).is_err());
        repo.payload_hold = true;
        assert!(original_args(&locator("team/model"), &repo).is_err());
        repo.payload_hold = false;
        repo.files.push(file("other/model.safetensors.index.json"));
        assert!(original_args(&locator("team/model"), &repo).is_err());
    }
}

#[cfg(not(all(
    feature = "acquisition",
    any(target_os = "linux", target_os = "macos", windows)
)))]
pub(super) fn pull(_: &[String]) -> Result<()> {
    Err(Error::Unsupported(
        "model pull requires the optional acquisition feature on a supported platform".into(),
    ))
}

struct Query {
    selector: Option<SourceSelector>,
    cache: Option<std::path::PathBuf>,
    snapshot: Option<String>,
    dry_run: bool,
    partial: bool,
}

fn parse(operation: ModelRead, args: &[String], yes: bool) -> Result<Query> {
    let invalid = || Error::Malformed("invalid model arguments; use model COMMAND --help".into());
    let mut query = Query {
        selector: None,
        cache: None,
        snapshot: None,
        dry_run: false,
        partial: false,
    };
    let mut rest = args.iter();
    while let Some(raw) = rest.next() {
        match raw.as_str() {
            "--cache" if query.cache.is_none() => {
                let path = std::path::PathBuf::from(rest.next().ok_or_else(invalid)?);
                if !path.is_absolute() {
                    return Err(invalid());
                }
                query.cache = Some(path);
            }
            "--snapshot" if query.snapshot.is_none() && operation != ModelRead::List => {
                let value = rest.next().ok_or_else(invalid)?;
                if !SourceSelector::is_snapshot_digest(value) {
                    return Err(invalid());
                }
                query.snapshot = Some(value.clone());
            }
            "--partial" if operation == ModelRead::List && !query.partial => query.partial = true,
            "--dry-run" if operation == ModelRead::Remove && !query.dry_run => query.dry_run = true,
            raw if !raw.starts_with('-')
                && operation != ModelRead::List
                && query.selector.is_none() =>
            {
                query.selector = Some(SourceSelector::parse(raw)?);
            }
            _ => return Err(invalid()),
        }
    }
    if operation != ModelRead::List && query.selector.is_none() {
        return Err(invalid());
    }
    if operation == ModelRead::Remove && query.dry_run == yes {
        return Err(Error::Malformed(
            "model remove requires exactly one of --dry-run or --yes".into(),
        ));
    }
    Ok(query)
}

pub(super) fn read(operation: ModelRead, args: &[String], format: Format, yes: bool) -> Result<()> {
    let query = parse(operation, args, yes)?;
    if let Some(SourceSelector::Local(path)) = &query.selector {
        if operation != ModelRead::Inspect || query.snapshot.is_some() || query.cache.is_some() {
            return Err(Error::Unsupported("local paths support artifact inspection only; cache operations require an acquired reference".into()));
        }
        return crate::inspect_with_format(path, format);
    }
    cached(operation, query, format)
}

#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
fn cached(operation: ModelRead, query: Query, format: Format) -> Result<()> {
    #[cfg(windows)]
    {
        if operation == ModelRead::Remove {
            return Err(Error::Unsupported(NO_RECLAIM.into()));
        }
        if matches!(query.selector, Some(SourceSelector::ByName(_))) {
            return Err(Error::Unsupported(NO_BY_NAME.into()));
        }
    }
    let root = zerogravity::cache::paths::process_root(query.cache.as_deref())?;
    crate::command_host::with_default_service(|client| {
        let control = client.runtime().control();
        if operation == ModelRead::List {
            if query.partial {
                let partials = control.cached_partials(&root)?;
                if format == Format::Json {
                    return crate::output::json(&partials);
                }
                println!(
                    "Checkpoint records (may include active attempts; resume must revalidate):"
                );
                for partial in partials {
                    println!("{}  {}/{} bytes", partial.key, partial.bytes, partial.total);
                }
                return Ok(());
            }
            let snapshots = control.cached_models(&root)?;
            if format == Format::Json {
                return crate::output::json(&snapshots);
            }
            if snapshots.is_empty() {
                println!("No acquired snapshots.");
                return Ok(());
            }
            println!("Cached snapshot metadata (payloads and execution not verified):");
            for snapshot in snapshots {
                println!(
                    "{}  {}:{}@{}  {} bytes",
                    snapshot.snapshot,
                    snapshot.provider,
                    snapshot.repository,
                    snapshot.revision,
                    snapshot.bytes,
                );
            }
            return Ok(());
        }
        let selector = query.selector.as_ref().expect("validated selector");
        let pin = query.snapshot.as_deref();
        match operation {
            ModelRead::Inspect | ModelRead::Verify => {
                let detail = if operation == ModelRead::Inspect {
                    wait(client.inspect_cached(
                        root.clone(),
                        selector.clone(),
                        pin.map(str::to_owned),
                    ))?
                } else {
                    wait(client.verify_cached(
                        root.clone(),
                        selector.clone(),
                        pin.map(str::to_owned),
                    ))?
                };
                describe(
                    &detail.snapshot,
                    &detail.manifest,
                    detail.payload_verified,
                    format,
                )
            }
            #[cfg(windows)]
            ModelRead::Remove => unreachable!("refused before cache access"),
            #[cfg(unix)]
            ModelRead::Remove => {
                use zerogravity::cache::ReclaimMode;
                let selected = wait(client.inspect_cached(
                    root.clone(),
                    selector.clone(),
                    pin.map(str::to_owned),
                ))?;
                let outcome = control.reclaim_cached(
                    &root,
                    &selected.snapshot,
                    if query.dry_run {
                        ReclaimMode::DryRun
                    } else {
                        ReclaimMode::Apply
                    },
                    &std::sync::atomic::AtomicBool::new(false),
                )?;
                crate::cache_manage::describe_reclaim(outcome)
            }
            ModelRead::List => unreachable!(),
        }
    })
}

#[cfg(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
))]
fn describe(
    digest: &str,
    manifest: &zerogravity::cache::Manifest,
    verified: bool,
    format: Format,
) -> Result<()> {
    if format == Format::Json {
        let document: serde_json::Value = serde_json::from_slice(&manifest.canonical_bytes()?)
            .map_err(|_| Error::State("cache manifest encoding".into()))?;
        return crate::output::json(&serde_json::json!({
            "snapshot": digest, "bytes": manifest.total_bytes(), "manifest": document,
            "payload_verified": verified, "execution_qualified": false,
        }));
    }
    let source = manifest.source();
    println!(
        "Snapshot: {digest}\nSource: {}:{}@{}\nFiles: {}\nBytes: {}",
        source.provider(),
        source.repository(),
        source.revision(),
        manifest.entries().len(),
        manifest.total_bytes()
    );
    println!(
        "{}",
        if verified {
            "Payloads verified; no remote freshness or execution claim."
        } else {
            "Manifest identity checked; payloads and execution not verified."
        }
    );
    Ok(())
}

#[cfg(not(all(
    feature = "cache",
    any(target_os = "linux", target_os = "macos", windows)
)))]
fn cached(_: ModelRead, _: Query, _: Format) -> Result<()> {
    Err(Error::Unsupported(
        "cached model commands require a supported platform and the cache feature".into(),
    ))
}
