//! Configuration/profile presentation over native supervised settings.
use crate::args::{Format, Topic};
use std::{
    io::{self, BufRead, Read, Write},
    path::{Path, PathBuf},
    process::Command,
};
use zerogravity::{
    Client, Error, Result,
    client::{ConfigurationSnapshot, ConfigurationTarget, SettingChange},
    configuration::{self as cfg, INITIAL},
    run::config::{DocumentSelection, select_document},
};

fn bad(message: &'static str) -> Error {
    Error::Malformed(message.into())
}

// Model commands read the selected UI document before reaching the cache.
// A normal Windows console need not have a POSIX HOME variable.
fn config_home() -> Option<std::ffi::OsString> {
    let home = std::env::var_os("HOME");
    #[cfg(windows)]
    let home = home.or_else(|| std::env::home_dir().map(PathBuf::into_os_string));
    home
}

fn path(selection: DocumentSelection<'_>) -> Result<PathBuf> {
    select_document(
        selection,
        &std::env::current_dir()?,
        std::env::var_os("XDG_CONFIG_HOME").as_deref(),
        config_home().as_deref(),
    )?
    .ok_or_else(|| bad("configuration selection required"))
}

pub(super) fn selected_path(document: Option<(&str, &str)>) -> Result<PathBuf> {
    let selection = match document {
        None => DocumentSelection::Default,
        Some(("--config", file)) => DocumentSelection::File(Path::new(file)),
        Some(("--profile", name)) => DocumentSelection::Profile(name),
        _ => return Err(bad("invalid document selector")),
    };
    path(selection)
}
pub(crate) fn target(document: Option<(&str, &str)>, create: bool) -> Result<ConfigurationTarget> {
    let path = selected_path(document)?;
    if create {
        return ConfigurationTarget::new(path, true);
    }
    match document {
        None | Some(("--profile", "default")) => {
            ConfigurationTarget::profile_in(path.parent().expect("configuration parent"), "default")
        }
        Some(("--profile", name)) => ConfigurationTarget::profile_in(
            path.parent()
                .and_then(Path::parent)
                .expect("profile namespace"),
            name,
        ),
        _ => ConfigurationTarget::new(path, false),
    }
}
fn wait<T>(operation: zerogravity::service::Operation<T>) -> Result<T> {
    operation
        .wait()
        .map_err(zerogravity::control::ControlError::into_core)
}
fn selected(
    client: &Client,
    document: Option<(&str, &str)>,
    create: bool,
) -> Result<ConfigurationSnapshot> {
    wait(client.settings(target(document, create)?).read())
}
fn named_target(name: &str) -> Result<ConfigurationTarget> {
    let default = selected_path(None)?;
    ConfigurationTarget::profile_in(default.parent().expect("configuration parent"), name)
}
fn named(client: &Client, name: &str) -> Result<ConfigurationSnapshot> {
    wait(client.settings(named_target(name)?).read())
}

pub(super) fn help(topic: Topic, _: Option<&str>) {
    match topic {
        Topic::Config => println!(
            "USAGE: zerogravity [--config FILE | --profile NAME] config [COMMAND]\n\
            show | path | get KEY | set KEY YAML | unset KEY | validate [FILE] | edit | explain | init\n\
            Keys follow the existing schema, e.g. ui.color, run.backend, run.task.context, serve.listen.\n\
            Values are one quoted YAML scalar, sequence or mapping. set/unset normalize YAML formatting.\n\
            edit invokes VISUAL or EDITOR (executable, no shell), validates a temporary draft, then replaces.\n\
            --format json for read commands (place global flags before operands). No model/device/network IO."
        ),
        Topic::Profile => println!(
            "USAGE: zerogravity profile [list | show NAME | create NAME | copy FROM TO | edit NAME | remove NAME --yes]\n\
            default is config.yaml; named profiles use profiles/NAME.yaml with identical schema.\n\
            --profile NAME selects one document, not inheritance. Create/copy never overwrite.\n\
            Use config --profile NAME to inspect or edit a named profile."
        ),
        _ => unreachable!(),
    }
}

/// Non-execution product commands consume only the selected UI preferences.
pub(super) fn apply_presentation(document: Option<(&str, &str)>) -> Result<()> {
    let selected = read_selected_document(document)?;
    crate::output::install_document(selected.and_then(|(_, doc)| doc.ui).unwrap_or_default());
    Ok(())
}

pub(super) fn read_selected_document(
    document: Option<(&str, &str)>,
) -> Result<Option<(PathBuf, zerogravity::configuration::ConfigDocument)>> {
    let selection = match document {
        None => DocumentSelection::Default,
        Some(("--config", file)) => DocumentSelection::File(Path::new(file)),
        Some(("--profile", name)) => DocumentSelection::Profile(name),
        _ => return Err(bad("invalid document selector")),
    };
    cfg::load_selected(
        selection,
        &std::env::current_dir()?,
        std::env::var_os("XDG_CONFIG_HOME").as_deref(),
        config_home().as_deref(),
    )
}

fn preferences(file: &ConfigurationSnapshot) {
    if let Ok(doc) = zerogravity::pipelines::parse_document(file.bytes()) {
        crate::output::install_document(doc.ui.unwrap_or_default());
    }
}

pub(super) fn config(
    args: &[String],
    document: Option<(&'static str, String)>,
    format: Format,
) -> Result<()> {
    crate::command_host::with_default_service(|client| {
        let selection = document
            .as_ref()
            .map(|(flag, value)| (*flag, value.as_str()));
        if args.is_empty() {
            if let Ok(file) = selected(client, selection, false) {
                preferences(&file);
            }
            if format != Format::Json && crate::output::reporter().run_interaction()? {
                return manager(
                    "Config",
                    "show · get KEY · set KEY YAML · unset KEY · explain · edit · validate · init · exit",
                    |args| config_action(client, args, selection, Format::Text),
                );
            }
            return config_action(client, &["show".into()], selection, format);
        }
        config_action(client, args, selection, format)
    })
}

fn config_action(
    client: &Client,
    args: &[String],
    selection: Option<(&str, &str)>,
    format: Format,
) -> Result<()> {
    let words = args.iter().map(String::as_str).collect::<Vec<_>>();
    if let ["validate", file] = words.as_slice() {
        if selection.is_some() {
            return Err(bad("validate FILE conflicts with --config/--profile"));
        }
        let doc = selected(client, Some(("--config", file)), false)?;
        return validate(client, &doc, format);
    }
    if words == ["path"] {
        let path = selected_path(selection)?;
        return if format == Format::Json {
            crate::output::json(&serde_json::json!({"path":path}))
        } else {
            println!("{}", path.display());
            Ok(())
        };
    }
    // Only init permits creating a missing explicit named/portable document.
    let file = selected(client, selection, words == ["init"])?;
    preferences(&file);
    match words.as_slice() {
        ["show"] => show(&file, format),
        ["get", key] => {
            let setting = cfg::get(file.path(), file.bytes(), key)?;
            if format == Format::Json {
                crate::output::json(&setting)
            } else {
                print!("{}", yaml(&setting.value)?);
                Ok(())
            }
        }
        ["explain"] => explain(&file, format),
        ["validate"] => validate(client, &file, format),
        ["set", key, value] => {
            text_only(format)?;
            wait(client.settings(file.target().clone()).update(
                file.clone(),
                SettingChange::Set {
                    path: (*key).into(),
                    yaml: (*value).into(),
                },
            ))?;
            saved(&file);
            Ok(())
        }
        ["unset", key] => {
            text_only(format)?;
            wait(client.settings(file.target().clone()).update(
                file.clone(),
                SettingChange::Unset {
                    path: (*key).into(),
                },
            ))?;
            saved(&file);
            Ok(())
        }
        ["init"] => {
            text_only(format)?;
            wait(client.settings(file.target().clone()).update(
                file.clone(),
                SettingChange::Create(INITIAL.as_bytes().to_vec()),
            ))?;
            saved(&file);
            Ok(())
        }
        ["edit"] => {
            text_only(format)?;
            edit(client, &file)
        }
        _ => Err(bad("invalid config command; see config --help")),
    }
}

pub(super) fn profile(args: &[String], format: Format, yes: bool) -> Result<()> {
    crate::command_host::with_default_service(|client| {
        if let Ok(file) = selected(client, None, false) {
            preferences(&file);
        }
        if args.is_empty() {
            if format != Format::Json && crate::output::reporter().run_interaction()? {
                list(format)?;
                return manager(
                    "Profiles",
                    "list · show NAME · create NAME · copy FROM TO · edit NAME · remove NAME · exit",
                    |args| profile_action(client, args, Format::Text, false),
                );
            }
            return list(format);
        }
        profile_action(client, args, format, yes)
    })
}

fn profile_action(client: &Client, args: &[String], format: Format, yes: bool) -> Result<()> {
    let words = args.iter().map(String::as_str).collect::<Vec<_>>();
    match words.as_slice() {
        ["list"] => list(format),
        ["show", name] => {
            let file = named(client, name)?;
            show(&file, format)
        }
        ["create", name] => {
            text_only(format)?;
            let file = wait(client.settings(new_profile(name)?).create_profile())?;
            saved(&file);
            Ok(())
        }
        ["copy", from, to] => {
            text_only(format)?;
            let original = named(client, from)?;
            let file = wait(client.settings(new_profile(to)?).copy_profile(original))?;
            saved(&file);
            Ok(())
        }
        ["edit", name] => {
            text_only(format)?;
            let file = named(client, name)?;
            edit(client, &file)
        }
        ["remove", name] => {
            text_only(format)?;
            if *name == "default" {
                return Err(bad("default is config.yaml; edit or unset its settings"));
            }
            let file = named(client, name)?;
            if !yes {
                if !crate::output::reporter().run_interaction()? {
                    return Err(bad(
                        "profile remove requires --yes without an interactive terminal",
                    ));
                }
                eprint!("Remove profile {name}? [y/N] ");
                io::stderr().flush()?;
                if !line()?.is_some_and(|line| matches!(line.trim(), "y" | "yes" | "Y" | "YES")) {
                    return Err(bad("profile removal declined"));
                }
            }
            // CLI profile commands do not select a named active document.
            wait(
                client
                    .settings(file.target().clone())
                    .remove_profile(file.clone(), named_target("default")?),
            )?;
            crate::output::emit!(Status, "Removed profile {name}");
            Ok(())
        }
        _ => Err(bad("invalid profile command; see profile --help")),
    }
}

fn new_profile(name: &str) -> Result<ConfigurationTarget> {
    if name == "default" {
        return Err(bad("default is config.yaml; use config init"));
    }
    named_target(name)
}

fn list(format: Format) -> Result<()> {
    let default = path(DocumentSelection::Default)?;
    let root = default.parent().expect("config root");
    let names = cfg::profiles(root)?;
    let mut rows = Vec::new();
    for name in names {
        let path = if name == "default" {
            default.clone()
        } else {
            root.join("profiles").join(format!("{name}.yaml"))
        };
        let exists = path.is_file();
        rows.push(serde_json::json!({"name":name,"path":path,"exists":exists}));
    }
    if format == Format::Json {
        crate::output::json(&rows)
    } else {
        for row in rows {
            println!(
                "{:20} {}{}",
                row["name"].as_str().unwrap(),
                row["path"].as_str().unwrap_or(""),
                if row["exists"] == false {
                    " (built-in defaults)"
                } else {
                    ""
                }
            );
        }
        Ok(())
    }
}
fn show(file: &ConfigurationSnapshot, format: Format) -> Result<()> {
    if format == Format::Json {
        let document = cfg::document_value(file.path(), file.bytes())?;
        let effective = file.effective()?;
        return crate::output::json(&serde_json::json!({
            "path": file.path(), "exists": file.exists(), "document": document, "effective": effective
        }));
    }
    if !file.exists() {
        println!(
            "# {} does not exist; effective built-in defaults",
            file.path().display()
        );
        return explain(file, format);
    }
    // Raw view is useful even when the document needs repair.
    io::stdout().lock().write_all(file.bytes())?;
    Ok(())
}
fn explain(file: &ConfigurationSnapshot, format: Format) -> Result<()> {
    let values = file.effective()?;
    if format == Format::Json {
        return crate::output::json(&values);
    }
    for (key, setting) in values {
        let value = serde_json::to_string(&setting.value)
            .map_err(|_| bad("configuration value encoding"))?;
        println!("{key:32} {value:24} {}", setting.origin);
    }
    Ok(())
}
fn validate(client: &Client, file: &ConfigurationSnapshot, format: Format) -> Result<()> {
    wait(
        client
            .settings(file.target().clone())
            .validate(file.clone()),
    )?;
    if format == Format::Json {
        crate::output::json(
            &serde_json::json!({"valid":true,"path":file.path(),"exists":file.exists(),"execution_qualified":false}),
        )
    } else {
        println!(
            "Valid configuration (cold policy only): {}",
            file.path().display()
        );
        Ok(())
    }
}
fn yaml(value: &serde_yaml::Value) -> Result<String> {
    serde_yaml::to_string(value).map_err(|_| bad("configuration value encoding"))
}
fn text_only(format: Format) -> Result<()> {
    if format == Format::Json {
        Err(bad("configuration mutations use text mode"))
    } else {
        Ok(())
    }
}
fn saved(file: &ConfigurationSnapshot) {
    crate::output::emit!(Status, "Saved {}", file.path().display());
}
fn edit(client: &Client, file: &ConfigurationSnapshot) -> Result<()> {
    let editor = std::env::var_os("VISUAL")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("EDITOR").filter(|v| !v.is_empty()))
        .unwrap_or_else(|| "vi".into());
    let draft = EditorDraft::new(file.bytes())?;
    let status = Command::new(editor).arg(&draft.0).status()?;
    if !status.success() {
        return Err(Error::State(
            "editor exited unsuccessfully; configuration unchanged".into(),
        ));
    }
    // Only the process-local draft is read directly; native publication retains
    // the exact pre-editor document observation and validates before replacing.
    let candidate = zerogravity::configuration::ConfigFile::open(draft.0.clone())?;
    if !candidate.exists() {
        return Err(bad("editor removed configuration draft"));
    }
    wait(client.settings(file.target().clone()).update(
        file.clone(),
        SettingChange::Replace(candidate.bytes().to_vec()),
    ))?;
    saved(file);
    Ok(())
}

struct EditorDraft(PathBuf);
impl EditorDraft {
    fn new(bytes: &[u8]) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        for _ in 0..64 {
            let path = std::env::temp_dir().join(format!(
                ".zg-config-{}-{}.yaml",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            let mut options = std::fs::OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            match options.open(&path) {
                Ok(mut file) => {
                    let draft = Self(path);
                    file.write_all(bytes)?;
                    file.sync_all()?;
                    return Ok(draft);
                }
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error.into()),
            }
        }
        Err(Error::State("configuration staging name exhausted".into()))
    }
}
impl Drop for EditorDraft {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn line() -> Result<Option<String>> {
    let mut line = String::new();
    let count = io::stdin()
        .lock()
        .take(zerogravity::pipelines::MAX_CONFIG_BYTES as u64 + 1)
        .read_line(&mut line)?;
    if count == 0 {
        return Ok(None);
    }
    if count > zerogravity::pipelines::MAX_CONFIG_BYTES {
        return Err(Error::Limit("configuration input extent".into()));
    }
    Ok(Some(line.trim().into()))
}
fn manager(name: &str, help: &str, mut action: impl FnMut(&[String]) -> Result<()>) -> Result<()> {
    eprintln!("{name}\n{help}");
    loop {
        eprint!("{name} › ");
        io::stderr().flush()?;
        let Some(line) = line()? else {
            return Ok(());
        };
        if matches!(line.as_str(), "exit" | "quit" | "/exit") {
            return Ok(());
        }
        if line.is_empty() {
            continue;
        }
        if line == "help" {
            eprintln!("{help}");
            continue;
        }
        // Values following set KEY are one YAML expression, not shell argv.
        let args: Vec<String> = if line.starts_with("set ") {
            line.splitn(3, ' ').map(str::to_owned).collect()
        } else {
            line.split_whitespace().map(str::to_owned).collect()
        };
        if let Err(error) = action(&args) {
            crate::output::fail(crate::output::Failure::core("config/profile", &error));
        }
    }
}
