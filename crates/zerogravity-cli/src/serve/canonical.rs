//! Canonical serve grammar, using the same typed document and source policy
//! as run. Legacy explicit diagnostic/local forms are compatibility adapters.
use super::*;
use crate::resident::route;
use zerogravity::{
    Error,
    pipeline::ModelInstance,
    pipelines::ServeDoc,
    run::config::{self, DocumentSelection, RunOverrides},
    run_policy::{Backend, Headroom, Request, SourceSelector},
};

fn invalid(message: &'static str) -> ServiceError {
    ServiceError::new(400, "invalid_config", message)
}
fn core(error: Error) -> ServiceError {
    ServiceError::inference(error)
}

pub(super) enum Invocation {
    Legacy(Box<YamlConfig>),
    Canonical(Box<Options>),
}

pub(super) struct Options {
    request: Request,
    settings: ServeDoc,
    pending_override: Option<Option<usize>>,
    cache_root: Option<PathBuf>,
    pull: bool,
    offline: bool,
    ask_before_pull: bool,
}

#[derive(Default)]
struct Parsed {
    models: Vec<ModelInstance>,
    overrides: RunOverrides,
    settings: ServeDoc,
    pending: Option<Option<usize>>,
    cohort: Option<Option<usize>>,
    device_mib: Option<Option<usize>>,
    prefix_policy: Option<Option<zerogravity::models::PrefixCachePolicy>>,
    prefix_entries: Option<Option<usize>>,
    prefix_resident_entries: Option<Option<usize>>,
    file: Option<String>,
    profile: Option<String>,
    cache_root: Option<PathBuf>,
    pull: bool,
    offline: bool,
    // Old advanced options and explicit local-only routes retain their
    // original owner and defaults. Never silently mix old/new policies.
    advanced: bool,
    canonical: bool,
    explicit_local: bool,
}

impl Invocation {
    pub(super) fn parse(args: &[String]) -> Result<Self, ServiceError> {
        if args.len() > 2048
            || args
                .iter()
                .try_fold(0usize, |n, s| n.checked_add(s.len()))
                .is_none_or(|n| n > 2 * 1024 * 1024)
        {
            return Err(invalid("bounded serve argument count/bytes"));
        }
        let mut p = Parsed::default();
        let mut seen = std::collections::BTreeSet::new();
        let mut it = args.iter();
        let mut literal = false;
        while let Some(raw) = it.next() {
            if !literal && raw == "--" {
                literal = true;
                continue;
            }
            if literal || !raw.starts_with('-') {
                p.models.push(route(None, raw)?);
                p.canonical = true;
                continue;
            }
            let (flag, inline) = raw
                .split_once('=')
                .map_or((raw.as_str(), None), |(k, v)| (k, Some(v)));
            let flag = match flag {
                "-d" => "--device",
                "--context" => "--max-context",
                "--max-tokens" => "--max-output",
                flag => flag,
            };
            if !matches!(flag, "--model" | "--device") && !seen.insert(flag) {
                return Err(invalid("duplicate serve option"));
            }
            if matches!(
                flag,
                "--pull"
                    | "--offline"
                    | "--enable-per-request-metrics"
                    | "--enable-error-details"
                    | "--prefix-cache"
                    | "--no-prefix-cache"
            ) {
                if inline.is_some() {
                    return Err(invalid("serve switch takes no value"));
                }
                match flag {
                    "--pull" => {
                        p.pull = true;
                        p.canonical = true;
                    }
                    "--offline" => {
                        p.offline = true;
                        p.canonical = true;
                    }
                    "--enable-error-details" => p.settings.enable_error_details = Some(true),
                    "--prefix-cache" | "--no-prefix-cache" => {
                        p.settings.prefix_cache = Some(flag == "--prefix-cache");
                    }
                    _ => p.settings.enable_per_request_metrics = Some(true),
                }
                continue;
            }
            let value = inline
                .or_else(|| it.next().map(String::as_str))
                .ok_or_else(|| invalid("serve option requires a value"))?;
            match flag {
                "--model" => {
                    let (id, source) = value
                        .split_once('=')
                        .ok_or_else(|| invalid("--model requires ID=MODEL"))?;
                    let local = matches!(
                        SourceSelector::parse(source).map_err(core)?,
                        SourceSelector::Local(_)
                    );
                    p.explicit_local |= local;
                    p.canonical |= !local;
                    p.models.push(route(Some(id), source)?);
                }
                "--cache" => {
                    let root = PathBuf::from(value);
                    if !root.is_absolute() {
                        return Err(invalid("--cache requires an absolute path"));
                    }
                    p.cache_root = Some(root);
                    p.canonical = true;
                }
                "--config" => p.file = Some(value.into()),
                "--profile" => {
                    p.profile = Some(value.into());
                    p.canonical = true;
                }
                "--listen" => p.settings.listen = Some(value.into()),
                "--workers" => p.settings.workers = Some(parse_usize(value, flag)?),
                "--active-per-worker" => {
                    p.settings.active_per_worker = Some(parse_usize(value, flag)?)
                }
                "--cohort-width" => {
                    p.cohort = Some(if value == "auto" {
                        None
                    } else {
                        Some(parse_usize(value, flag)?)
                    });
                    p.canonical = true;
                }
                "--device-mib" => {
                    p.device_mib = Some(if value == "auto" {
                        p.canonical = true;
                        None
                    } else {
                        Some(parse_usize(value, flag)?)
                    });
                }
                "--projection-arithmetic" => {
                    use zerogravity::models::ProjectionArithmetic;
                    p.settings.projection_arithmetic = Some(match value {
                        "auto" => ProjectionArithmetic::Auto,
                        "reference64" => ProjectionArithmetic::Reference64,
                        _ => {
                            return Err(invalid(
                                "projection arithmetic must be auto or reference64",
                            ));
                        }
                    });
                    p.canonical = true;
                }
                "--prefix-cache-policy" => {
                    use zerogravity::models::PrefixCachePolicy;
                    p.prefix_policy = Some(match value {
                        "auto" => None,
                        "fifo" => Some(PrefixCachePolicy::Fifo),
                        "lru" => Some(PrefixCachePolicy::Lru),
                        "recompute" => Some(PrefixCachePolicy::Recompute),
                        "recompute-protected" => Some(PrefixCachePolicy::RecomputeProtected),
                        "recompute-aged" => Some(PrefixCachePolicy::RecomputeAged),
                        _ => {
                            return Err(invalid(
                                "prefix cache policy must be auto, fifo, lru, recompute, recompute-protected or recompute-aged",
                            ));
                        }
                    });
                    p.canonical = true;
                }
                "--prefix-cache-entries" => {
                    p.prefix_entries = Some(if value == "auto" {
                        None
                    } else {
                        Some(parse_usize(value, flag)?)
                    });
                    p.canonical = true;
                }
                "--prefix-cache-host-mib" => {
                    p.settings.prefix_cache_host_mib = Some(parse_usize(value, flag)?);
                    p.canonical = true;
                }
                "--prefix-cache-ssd-directory" => {
                    p.settings.prefix_cache_ssd_directory = Some(std::path::PathBuf::from(value));
                    p.canonical = true;
                }
                "--prefix-cache-ssd-mib" => {
                    p.settings.prefix_cache_ssd_mib = Some(parse_usize(value, flag)?);
                    p.canonical = true;
                }
                "--prefix-cache-ssd-min-free-mib" => {
                    p.settings.prefix_cache_ssd_min_free_mib = Some(parse_usize(value, flag)?);
                    p.canonical = true;
                }
                "--prefix-cache-live-promotion" => {
                    p.settings.prefix_cache_live_promotion = Some(match value {
                        "true" => true,
                        "false" => false,
                        _ => {
                            return Err(invalid(
                                "prefix cache live promotion must be true or false",
                            ));
                        }
                    });
                    p.canonical = true;
                }
                "--prefix-cache-resident-entries" => {
                    p.prefix_resident_entries = Some(if value == "auto" {
                        None
                    } else {
                        Some(parse_usize(value, flag)?)
                    });
                    p.canonical = true;
                }
                "--prefix-cache-idle-secs" => {
                    p.settings.prefix_cache_idle_secs = Some(
                        value
                            .parse::<u64>()
                            .map_err(|_| invalid("invalid prefix cache idle seconds"))?,
                    );
                    p.canonical = true;
                }
                "--max-context" => p.overrides.task.context = Some(parse_usize(value, flag)?),
                "--max-output" => p.overrides.task.max_tokens = Some(parse_usize(value, flag)?),
                "--response-timeout-secs" => {
                    p.settings.response_timeout_secs = Some(parse_usize(value, flag)? as u64)
                }
                "--response-mib" => p.settings.response_mib = Some(parse_usize(value, flag)?),
                "--host-mib" => p.settings.host_mib = Some(parse_usize(value, flag)?),
                "--max-pending-requests" => p.pending = Some(parse_optional_usize(value, flag)?),
                "--backend" if matches!(value, "vulkan-amd" | "vulkan-nvidia") => p.advanced = true,
                "--backend" => {
                    p.overrides.backend = Some(Backend::parse(value).map_err(|_| {
                        ServiceError::new(
                            400,
                            "invalid_backend",
                            "backend must be auto, cpu, cuda, rocm or vulkan",
                        )
                    })?);
                    p.canonical |= value == "auto" || value == "vulkan";
                }
                "--device" => {
                    p.overrides
                        .devices
                        .get_or_insert_with(Vec::new)
                        .push(value.into());
                    p.canonical = true;
                }
                "--headroom" => {
                    p.overrides.headroom = Some(Headroom::parse(value).map_err(core)?);
                    p.canonical = true;
                }
                "--numerical" => {
                    p.overrides.numerical = Some(value.into());
                    p.canonical = true;
                }
                "--source-profile"
                | "--native-artifacts"
                | "--provider-mib"
                | "--batch-mode"
                | "--batch-rows"
                | "--native-batch-rows" => p.advanced = true,
                _ => return Err(invalid("unknown serve option; use serve --help")),
            }
        }
        if p.pull && p.offline {
            return Err(invalid("--offline conflicts with --pull"));
        }
        if p.file.is_some() && p.profile.is_some() {
            return Err(invalid("--config and --profile are mutually exclusive"));
        }
        // Keep the established finite/GGUF explicit local flag grammar,
        // including old benchmark profiles, without guessing new source paths.
        if p.file.is_none()
            && p.profile.is_none()
            && !p.canonical
            && (p.advanced || p.explicit_local)
        {
            return YamlConfig::cli(args).map(Box::new).map(Self::Legacy);
        }
        if p.advanced {
            return Err(invalid(
                "advanced legacy serving profiles require the explicit local --model ID=PATH grammar",
            ));
        }
        let cwd = std::env::current_dir().map_err(|error| core(error.into()))?;
        let selection = match (&p.file, &p.profile) {
            (Some(file), None) => DocumentSelection::File(Path::new(file)),
            (None, Some(profile)) => DocumentSelection::Profile(profile),
            (None, None) => DocumentSelection::Default,
            _ => unreachable!(),
        };
        let selected = config::select_document(
            if selection == DocumentSelection::Default {
                DocumentSelection::None
            } else {
                selection
            },
            &cwd,
            std::env::var_os("XDG_CONFIG_HOME").as_deref(),
            crate::config_cli::process_home().as_deref(),
        )
        .map_err(core)?;
        let document = if selection == DocumentSelection::Default {
            zerogravity::configuration::load_selected(
                selection,
                &cwd,
                std::env::var_os("XDG_CONFIG_HOME").as_deref(),
                crate::config_cli::process_home().as_deref(),
            )
            .map_err(core)?
        } else if let Some(path) = selected {
            let bytes = zerogravity::pipelines::read_document_bytes(&path).map_err(core)?;
            match zerogravity::pipelines::parse_document(&bytes) {
                Ok(doc) => Some((path, doc)),
                Err(error) => {
                    if p.file.is_some()
                        && args.len() == 2
                        && p.models.is_empty()
                        && !p.canonical
                        && let Ok(legacy) = YamlConfig::from_yaml(&path, &bytes)
                    {
                        return Ok(Self::Legacy(Box::new(legacy)));
                    }
                    return Err(core(error));
                }
            }
        } else {
            None
        };
        let preferences = document
            .as_ref()
            .map(|(_, doc)| {
                (
                    doc.ui.unwrap_or_default(),
                    doc.downloads.unwrap_or_default(),
                )
            })
            .unwrap_or_default();
        let (request, mut settings) =
            config::resolve_serving(document, p.overrides, p.models, &cwd).map_err(core)?;
        macro_rules! overlay {
            ($($field:ident),*) => { $(settings.$field = p.settings.$field.or(settings.$field);)* }
        }
        overlay!(
            listen,
            workers,
            active_per_worker,
            host_mib,
            response_timeout_secs,
            response_mib,
            enable_per_request_metrics,
            enable_error_details,
            prefix_cache,
            prefix_cache_idle_secs,
            prefix_cache_host_mib,
            prefix_cache_live_promotion,
            prefix_cache_ssd_directory,
            prefix_cache_ssd_mib,
            prefix_cache_ssd_min_free_mib,
            projection_arithmetic
        );
        settings.prefix_cache_policy = p.prefix_policy.unwrap_or(settings.prefix_cache_policy);
        settings.prefix_cache_entries = p.prefix_entries.unwrap_or(settings.prefix_cache_entries);
        settings.prefix_cache_resident_entries = p
            .prefix_resident_entries
            .unwrap_or(settings.prefix_cache_resident_entries);
        settings.cohort_width = p.cohort.unwrap_or(settings.cohort_width);
        settings.device_mib = p.device_mib.unwrap_or(settings.device_mib);
        zerogravity::configuration::validate_serving_capacity(&settings).map_err(core)?;
        #[cfg(not(test))]
        crate::output::install_document(preferences.0);
        Ok(Self::Canonical(Box::new(Options {
            request,
            settings,
            pending_override: p.pending,
            cache_root: p.cache_root,
            pull: p.pull,
            offline: p.offline,
            ask_before_pull: preferences.1.ask_before_pull.unwrap_or(true),
        })))
    }
}

pub(super) fn run(
    options: Box<Options>,
    shutdown: &mut shutdown::Shutdown,
) -> Result<(), ServiceError> {
    let Options {
        request,
        settings,
        pending_override,
        cache_root,
        pull,
        offline,
        ask_before_pull,
    } = *options;
    let listener = Listener::new(
        settings.listen.as_deref().unwrap_or("127.0.0.1:8000"),
        settings.enable_per_request_metrics.unwrap_or(false),
        settings.enable_error_details.unwrap_or(false),
        settings.response_timeout_secs,
        settings.response_mib,
    )?
    .with_prefix_cache(settings.prefix_cache.unwrap_or(false))?;
    let offer = crate::run_cli::input::interaction().map_err(core)? && !offline && ask_before_pull;
    crate::output::operational::status(
        "models",
        crate::output::operational::Level::Info,
        &format!(
            "Resolving model routes · backend {:?} · context {} · output {}",
            request.backend, request.task.context, request.task.max_tokens
        ),
    );
    let Some(plan) = crate::resident::prepare(
        request,
        settings,
        pending_override,
        crate::resident::Acquisition {
            offer,
            pull,
            cancel: shutdown.requested.clone(),
        },
        &|route| {
            crate::output::operational::status(
                "models",
                crate::output::operational::Level::Info,
                &format!("Selected route · {route}"),
            )
        },
        cache_root.as_deref(),
    )?
    else {
        return Ok(());
    };
    launch(
        shutdown,
        listener,
        plan.limits.max_active,
        plan.limits.max_queued,
        |client| client.load_plan(plan),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_routes_and_document_share_run_settings() {
        let root = std::env::temp_dir().join(format!("zg-serve-config-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join("run.yaml");
        {
            std::fs::write(
                &path,
                r#"schema: zerogravity.pipeline.v2
model:
  - id: configured
    target: qwen3.5-0.8b
    source: ./weights.gguf
run:
  entrypoint: {model: configured}
  backend: cpu
  device: [cpu:0]
  headroom: '0'
  task: {context: 32, max_tokens: 4, prompt: example}
serve:
  listen: 127.0.0.1:0
  workers: 1
  active_per_worker: 1
  max_context: 64
  max_output: 256
  max_pending_requests: 3
  prefix_cache_policy: fifo
  prefix_cache_entries: 4
  prefix_cache_idle_secs: 60
  projection_arithmetic: reference64
"#,
            )
            .unwrap();
            let parse = |args: &[&str]| {
                Invocation::parse(&args.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>())
            };
            let path = path.to_str().unwrap();
            let Invocation::Canonical(doc) = parse(&["--config", path]).unwrap() else {
                panic!("canonical document")
            };
            assert_eq!(
                doc.request.graph.models[0].source.as_deref(),
                Some(root.join("./weights.gguf").to_str().unwrap())
            );
            assert!(doc.cache_root.is_none());
            assert_eq!(doc.request.task.context, 64);
            assert_eq!(doc.request.task.max_tokens, 256);
            assert!(doc.request.task.prompt.is_none());
            assert_eq!(doc.request.backend, Backend::Cpu);
            assert_eq!(doc.request.headroom, Headroom::Bytes(0));
            assert_eq!(doc.settings.workers, Some(1));
            assert_eq!(doc.settings.max_pending_requests, Some(3));
            assert_eq!(
                doc.settings.prefix_retention(),
                zerogravity::models::PrefixRetention {
                    policy: Some(zerogravity::models::PrefixCachePolicy::Fifo),
                    max_entries: Some(4),
                    idle_secs: 60,
                    ..Default::default()
                }
            );
            assert_eq!(
                doc.settings.projection_arithmetic,
                Some(zerogravity::models::ProjectionArithmetic::Reference64)
            );
            let Invocation::Canonical(retention) = parse(&[
                "--config",
                path,
                "--prefix-cache-policy",
                "auto",
                "--prefix-cache-entries",
                "0",
                "--prefix-cache-idle-secs",
                "0",
                "--projection-arithmetic",
                "auto",
            ])
            .unwrap() else {
                panic!("retention overrides")
            };
            assert_eq!(
                retention.settings.prefix_retention(),
                zerogravity::models::PrefixRetention {
                    policy: None,
                    max_entries: Some(0),
                    idle_secs: 0,
                    ..Default::default()
                }
            );
            assert_eq!(
                retention.settings.projection_arithmetic,
                Some(zerogravity::models::ProjectionArithmetic::Auto)
            );
            assert!(parse(&["by-name:tiny", "--projection-arithmetic", "unknown"]).is_err());
            assert!(parse(&["by-name:tiny", "--prefix-cache-entries", "9"]).is_err());
            assert!(parse(&["by-name:tiny", "--prefix-cache-policy", "unknown"]).is_err());
            let Invocation::Canonical(ram) = parse(&[
                "--config",
                path,
                "--prefix-cache-host-mib",
                "512",
                "--prefix-cache-resident-entries",
                "2",
                "--prefix-cache-live-promotion",
                "true",
            ])
            .unwrap() else {
                panic!("RAM controls");
            };
            assert_eq!(
                ram.settings.prefix_retention().host_bytes(),
                512 * 1024 * 1024
            );
            assert_eq!(ram.settings.prefix_retention().resident_target(4), 2);
            assert!(ram.settings.prefix_retention().live_promotion);
            let Invocation::Canonical(disk) = parse(&[
                "--config",
                path,
                "--prefix-cache-host-mib",
                "128",
                "--projection-arithmetic",
                "reference64",
                "--prefix-cache-ssd-directory",
                "/explicit/private/prefix",
                "--prefix-cache-ssd-mib",
                "512",
                "--prefix-cache-ssd-min-free-mib",
                "1024",
            ])
            .unwrap() else {
                panic!("SSD controls");
            };
            let config = disk.settings.prefix_ssd().unwrap().unwrap();
            assert_eq!(config.max_mib, 512);
            assert_eq!(config.min_free_mib, 1024);
            assert_eq!(
                config.directory,
                std::path::Path::new("/explicit/private/prefix")
            );
            assert!(parse(&["--config", path, "--prefix-cache-ssd-mib", "512"]).is_err());

            assert!(parse(&["--config", path, "--prefix-cache-live-promotion", "true"]).is_err());
            assert!(parse(&["--config", path, "--prefix-cache-resident-entries", "2"]).is_err());

            let Invocation::Canonical(native) = parse(&[
                "--config",
                path,
                "by-name:tiny",
                "--backend",
                "rocm",
                "--device",
                "auto",
                "--numerical",
                "native",
                "--active-per-worker",
                "8",
                "--cohort-width",
                "4",
                "--device-mib",
                "24576",
            ])
            .unwrap() else {
                panic!("canonical native policy")
            };
            assert_eq!(native.settings.cohort_width, Some(4));
            assert_eq!(native.settings.device_mib, Some(24576));
            assert!(parse(&["by-name:tiny", "--cohort-width", "8"]).is_err());
            assert!(parse(&["by-name:tiny", "--device-mib", "0"]).is_err());
            let Invocation::Canonical(auto) = parse(&[
                "by-name:tiny",
                "--cohort-width",
                "auto",
                "--device-mib",
                "auto",
            ])
            .unwrap() else {
                panic!("canonical automatic policy")
            };
            assert_eq!(auto.settings.cohort_width, None);
            assert_eq!(auto.settings.device_mib, None);
            let Invocation::Canonical(gguf) = parse(&[
                "--model",
                "local=./model.gguf",
                "--backend",
                "rocm",
                "--cohort-width",
                "2",
            ])
            .unwrap() else {
                panic!("cohort-width must select the canonical local GGUF route")
            };
            assert_eq!(gguf.request.backend, Backend::Rocm);
            assert_eq!(gguf.settings.cohort_width, Some(2));
            assert!(matches!(
                parse(&["--model", "legacy=./model.gguf", "--device-mib", "4096"]),
                Ok(Invocation::Legacy(_))
            ));
            let cache = root.to_str().unwrap();
            let Invocation::Canonical(overridden) = parse(&[
                "--config",
                path,
                "by-name:tiny",
                "--model",
                "fast=sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "--max-output",
                "1",
                "--max-pending-requests",
                "none",
                "--cache",
                cache,
                "--offline",
            ])
            .unwrap() else {
                panic!("canonical routes")
            };
            assert_eq!(
                overridden
                    .request
                    .graph
                    .models
                    .iter()
                    .map(|m| m.id.as_str())
                    .collect::<Vec<_>>(),
                ["tiny", "fast"]
            );
            assert_eq!(overridden.request.task.max_tokens, 1);
            assert_eq!(overridden.pending_override, Some(None));
            assert!(overridden.offline);
            assert_eq!(overridden.cache_root.as_deref(), Some(root.as_path()));
            let inline = format!("--cache={cache}");
            assert!(matches!(
                parse(&["--model", "local=./weights.gguf", &inline]),
                Ok(Invocation::Canonical(options)) if options.cache_root.as_deref() == Some(root.as_path())
            ));
            assert!(parse(&["by-name:tiny", "--cache", "relative"]).is_err());
            assert!(parse(&["by-name:tiny", &inline, "--cache", cache]).is_err());
            assert!(parse(&["by-name:tiny", "--cache"]).is_err());
            assert!(parse(&["--offline", "tiny", "--pull"]).is_err());
            assert!(parse(&["--config", path, "--profile", "other"]).is_err());
            assert!(parse(&["tiny", "--batch-mode", "fused"]).is_err());
            assert!(matches!(
                parse(&["--model", "local=./weights.gguf"]),
                Ok(Invocation::Legacy(_))
            ));
            assert!(matches!(
                parse(&[
                    "--model", "local=./weights.gguf", "--backend", "rocm",
                    "--source-profile", "gguf", "--enable-error-details",
                ]),
                Ok(Invocation::Legacy(options)) if options.enable_error_details && options.backend == "rocm"
            ));
            assert!(matches!(
                parse(&["--model", "remote=by-name:tiny"]),
                Ok(Invocation::Canonical(_))
            ));
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
