use super::*;
pub(crate) fn takes_value(raw: &str) -> bool {
    raw.starts_with('-')
        && !raw.contains('=')
        && !matches!(
            raw,
            "-h" | "--help"
                | "--raw"
                | "--dry-run"
                | "--explain"
                | "--realtime"
                | "--pull"
                | "--offline"
                | "--"
        )
}
pub(super) fn parse(args: &[String], alias: Option<&str>) -> Result<Arguments> {
    if args.len() > 2048
        || args
            .iter()
            .try_fold(0usize, |n, s| n.checked_add(s.len()))
            .is_none_or(|n| n > 2 * 1024 * 1024)
    {
        return Err(Error::Limit("run argument count/bytes".into()));
    }
    let mut a = Arguments::default();
    let mut rest = args.iter();
    if let Some(alias) = alias {
        a.backend = Some(Backend::parse(match alias {
            "run-cpu" => "cpu",
            "run-cuda" => "cuda",
            "run-rocm" => "rocm",
            "run-vulkan" | "run-vulkan-amd" | "run-vulkan-nvidia" => "vulkan",
            _ => return Err(bad("unregistered run alias")),
        })?);
        a.vendor = match alias {
            "run-vulkan-amd" => Some("amd".into()),
            "run-vulkan-nvidia" => Some("nvidia".into()),
            _ => None,
        };
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut literal = false;
    let mut positional_prompt = None;
    while let Some(raw) = rest.next() {
        if !literal && raw == "--" {
            literal = true;
            continue;
        }
        let (flag, inline) = if !literal && raw.starts_with('-') {
            raw.split_once('=')
                .map_or((raw.as_str(), None), |(a, b)| (a, Some(b)))
        } else {
            (raw.as_str(), None)
        };
        if !literal && matches!(flag, "-h" | "--help") {
            if args.len() != 1 {
                return Err(bad("run help must stand alone"));
            }
            a.help = true;
            continue;
        }
        if literal || !flag.starts_with('-') {
            if a.positional.is_none() {
                a.positional = Some(raw.clone());
            } else if positional_prompt.replace(raw.clone()).is_some() {
                return Err(bad(
                    "run accepts one selector and one quoted positional prompt",
                ));
            }
            continue;
        }
        if matches!(flag, "--pull" | "--offline") {
            if inline.is_some() || !seen.insert(flag.into()) {
                return Err(bad(
                    "run pull/offline flags take no value and cannot repeat",
                ));
            }
            if flag == "--pull" {
                a.pull = true;
            } else {
                a.offline = true;
            }
            continue;
        }
        if matches!(flag, "--raw" | "--dry-run" | "--explain" | "--realtime") {
            if !seen.insert(flag.to_string()) {
                return Err(bad(format!("duplicate {flag}")));
            }
            let b = match inline {
                None | Some("true") => true,
                Some("false") => false,
                _ => return Err(bad(format!("{flag} accepts true/false"))),
            };
            match flag {
                "--raw" => a.task.raw = Some(b),
                "--dry-run" => a.diagnostics.dry_run = Some(b),
                "--explain" => a.diagnostics.explain = Some(b),
                _ => {
                    a.graph.push("--realtime-value".into());
                    a.graph.push(b.to_string());
                }
            }
            continue;
        }
        let v = inline
            .map(str::to_string)
            .or_else(|| rest.next().cloned())
            .ok_or_else(|| bad(format!("{flag} requires a value")))?;
        let canonical = match flag {
            "-p" => "--prompt",
            "-n" => "--max-tokens",
            "-d" => "--device",
            other => other,
        };
        let repeat = matches!(
            canonical,
            "--device"
                | "--backend"
                | "--define-model"
                | "--step"
                | "--link"
                | "--route"
                | "--draft-device"
                | "--chat-context-source"
                | "--chat-context-match"
                | "--chat-context-decision"
        );
        if !repeat && !seen.insert(canonical.into()) {
            return Err(bad(format!("duplicate {canonical}")));
        }
        match canonical {
            "--native-artifacts" => a.native_artifacts = Some(v),
            "--snapshot" => a.snapshot = Some(v),
            "--cache" => {
                let root = PathBuf::from(v);
                if !root.is_absolute() {
                    return Err(bad("--cache requires an absolute path"));
                }
                a.cache_root = Some(root);
            }
            "--config" => a.config = Some(v),
            "--profile" => a.profile = Some(v),
            "--model" => a.model = Some(v),
            "--model-config" => a.model_config = Some(v),
            "--tokenizer" => a.tokenizer = Some(v),
            "--backend" => {
                let b = Backend::parse(&v)?;
                if a.backend.as_ref().is_some_and(|old| *old != b) {
                    return Err(bad("contradictory explicit backend/alias values"));
                }
                a.backend = Some(b);
            }
            "--device" => a.devices.get_or_insert_with(Vec::new).push(v),
            "--draft-device" => a.draft_device.get_or_insert_with(Vec::new).push(v),
            "--headroom" => a.headroom = Some(Headroom::parse(&v)?),
            "--device-mib" if v == "auto" => a.device_mib = None,
            "--host-mib" | "--device-mib" => {
                let mib = v
                    .parse()
                    .map_err(|_| bad(format!("{flag} requires integer MiB")))?;
                if flag == "--host-mib" {
                    a.host_mib = Some(mib);
                } else {
                    a.device_mib = Some(mib);
                }
            }
            "--entrypoint" => a.entrypoint = Some(Entrypoint::parse(&v)?),
            "--numerical" => a.numerical = Some(v),
            "--speculation" => a.speculation = Some(Speculation::parse(&v)?),
            "--prompt" => a.task.prompt = Some(v),
            "--prompt-file" => a.prompt_file = Some(v),
            "--context" => {
                a.task.context = Some(
                    v.parse()
                        .map_err(|_| bad("context requires positive integer"))?,
                )
            }
            "--max-tokens" => {
                a.task.max_tokens = Some(
                    v.parse()
                        .map_err(|_| bad("max-tokens requires positive integer"))?,
                )
            }
            "--prefill-chunk" => {
                a.task.prefill_chunk = Some(
                    v.parse()
                        .map_err(|_| bad("prefill-chunk requires positive integer"))?,
                )
            }
            "--teacher-ids" => {
                a.task.teacher_ids = Some(
                    v.split(',')
                        .map(|s| {
                            s.parse()
                                .map_err(|_| bad("invalid comma-separated teacher IDs"))
                        })
                        .collect::<Result<Vec<_>>>()?,
                )
            }
            "--audit-logits-jsonl" => a.diagnostics.audit_logits_jsonl = Some(v),
            "--audit-layers-jsonl" => a.diagnostics.audit_layers_jsonl = Some(v),
            "--define-model"
            | "--name"
            | "--input"
            | "--output"
            | "--step"
            | "--link"
            | "--route"
            | "--chat-context-from"
            | "--chat-context-enabled"
            | "--chat-context-max-bytes"
            | "--chat-context-source"
            | "--chat-context-match"
            | "--chat-context-decision" => {
                a.graph.push(canonical.into());
                a.graph.push(v);
            }
            _ => return Err(bad("unknown run option; use run --help")),
        }
    }
    if usize::from(positional_prompt.is_some())
        + usize::from(a.task.prompt.is_some())
        + usize::from(a.prompt_file.is_some())
        > 1
    {
        return Err(bad(
            "select one positional prompt, --prompt or --prompt-file",
        ));
    }
    if let Some(prompt) = positional_prompt {
        a.task.prompt = Some(prompt);
    }
    if a.pull && a.offline {
        return Err(bad("--offline conflicts with --pull"));
    }
    if a.positional.is_some() && a.model.is_some() {
        return Err(bad(
            "positional selector conflicts with explicit --config/--model; old model metadata --config migrated to --model-config",
        ));
    }
    if let Some(v) = a.positional.take() {
        if SourceSelector::implies_run_document(&v)? {
            a.config = Some(v)
        } else {
            a.model = Some(v);
            a.direct_positional = true;
        }
    }
    if a.config.is_some() && a.profile.is_some() {
        return Err(bad("--config and --profile are mutually exclusive"));
    }
    if let Some(devices) = &a.devices {
        Devices::parse(devices)?.validate_backend(a.backend.as_ref().unwrap_or(&Backend::Auto))?;
    }
    Ok(a)
}
