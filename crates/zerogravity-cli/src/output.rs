//! CLI presentation.
pub(crate) mod operational;
mod presentation;
pub(crate) use presentation::{
    Event, Failure, Options, Switch, Verbosity, emit, fail, install, report,
};

use super::VERSION;
use crate::args::{TREE, Topic, node};
#[cfg(feature = "tui")]
pub(crate) use presentation::{document_color, launch_interaction};
pub(crate) use presentation::{install_document, reporter};

#[cfg(any(
    feature = "serve",
    all(
        feature = "model-qwen35",
        feature = "cpu",
        feature = "hip",
        target_os = "linux"
    )
))]
pub(crate) fn windowed_weights(memory: Option<&zerogravity::models::ModelMemory>) {
    if let Some(zerogravity::models::ModelMemory::WindowedText {
        device,
        resident_weight_bytes,
        streamed_weight_bytes,
        ..
    }) = memory
    {
        emit!(
            Status,
            "{}:{} · resident weights {resident_weight_bytes} B · streamed matrices {streamed_weight_bytes} B",
            device.backend,
            device.device
        );
    }
}

/// Wildcard addresses are bindings, not usable client destinations.
#[cfg(any(feature = "serve", feature = "tui", all(feature = "web", native_host)))]
pub(crate) fn inference_endpoint(address: std::net::SocketAddr) -> String {
    if address.ip().is_unspecified() {
        format!(
            "bound to {address} · use a reachable host IP on port {}/v1",
            address.port()
        )
    } else {
        format!("http://{address}/v1")
    }
}

pub(super) fn usage() {
    println!(
        "zerogravity v{VERSION} — AI execution fabric\n\nUSAGE:\n    zerogravity [global options] <command> [options]\n\nCOMMANDS:"
    );
    for n in TREE {
        let description = match n.topic {
            Topic::Serve if !cfg!(feature = "serve") => "Local API (requires serve feature)",
            _ => n.description,
        };
        println!("    {:12} {description}", n.name);
    }
    println!(
        "\nGLOBAL OPTIONS:\n    -q, --quiet | -v, --verbose | -vv\n    --format auto|text|json|jsonl  (structured formats where supported)\n    --color auto|always|never --progress auto|always|never\n    --interactive auto|never|always (run, serve, config/profile and online hub/Xet pull)\n    --config FILE | --profile NAME (where supported)\n    --offline  --yes (model/profile remove)\n\nRun 'zerogravity help <command>' for details. Bare TTY opens the native UI where compiled. No implicit acquisition."
    );
}

pub(super) fn topic_usage(topic: Topic, child: Option<&str>) -> zerogravity::Result<()> {
    match topic {
        Topic::Run => crate::run_cli::help(),
        Topic::Serve => {
            #[cfg(feature = "serve")]
            crate::serve::help();
            #[cfg(not(feature = "serve"))]
            println!(
                "USAGE: zerogravity serve MODEL... | --model ID=MODEL | --config FILE | --profile NAME\nRequires the optional serve feature."
            );
        }
        Topic::Daemon => crate::process_host::help(false),
        Topic::Mcp => crate::process_host::help(true),
        Topic::Config | Topic::Profile => crate::config_cli::help(topic, child),
        Topic::Model => match child {
            Some("pull") => {
                println!(
                    "USAGE: zerogravity model pull hf:OWNER/REPO[@REV] [--dry-run]\n       zerogravity model pull hf:OWNER/GGUF-REPO[@REV] --quant TAG [--dry-run]\n       zerogravity model pull hf:OWNER/REPO[@REV] --file PATH [--file PATH ...]\n       zerogravity model pull gh:OWNER/REPO@REV --file PATH\nA bare HF repository uses an approved exact catalog recipe or one unambiguous original Safetensors model. Use a GGUF repository and an explicit tag for quantized files.\nAdvanced provider forms retain the existing pull grammar. Acquisition is explicit.\nOnline hub/Xet transfers: --format jsonl."
                );
                #[cfg(any(unix, windows))]
                println!(
                    "--interactive auto|always|never: space requests pause/resume; c/Ctrl-C requests cancellation."
                );
                #[cfg(all(
                    feature = "acquisition",
                    any(target_os = "linux", target_os = "macos", windows)
                ))]
                crate::pull::help();
                #[cfg(not(all(
                    feature = "acquisition",
                    any(target_os = "linux", target_os = "macos", windows)
                )))]
                println!("Requires the optional acquisition feature on a supported platform.");
            }
            Some("list") => println!(
                "USAGE: zerogravity model list [--partial] [--cache ABS_PATH] [--format json]\nRead-only manifest metadata or recorded checkpoints; no payload or execution qualification."
            ),
            Some("inspect") | Some("verify") => {
                let operation = child.expect("known operation");
                println!(
                    "USAGE: zerogravity model {operation} REF [--snapshot DIGEST] [--cache ABS_PATH] [--format json]\nREF: explicit local file (inspect only), canonical reference, sha256:DIGEST, full digest, or acquired hf:/gh:/http(s): locator. No remote lookup."
                );
                #[cfg(unix)]
                println!("by-name:NAME selects an explicit human name.");
                #[cfg(windows)]
                println!("{}", crate::model_cli::NO_BY_NAME);
            }
            #[cfg(windows)]
            Some("remove") => println!("{}", crate::model_cli::NO_RECLAIM),
            #[cfg(not(windows))]
            Some("remove") => println!(
                "USAGE: zerogravity model remove REF [--cache ABS_PATH] --dry-run | --yes\nExact canonical snapshot reclamation; referenced or busy data refuses."
            ),
            Some("search") => println!(
                "USAGE: zerogravity model search [QUERY] [--source NAME]\nWithout --source, search known model definitions. With --source, browse the configured provider."
            ),
            Some("sources") => println!(
                "USAGE: zerogravity model sources [list | add NAME hf|github|local [SCOPE] | edit NAME hf|github|local [SCOPE] | remove NAME | enable NAME | disable NAME]\nNamed discovery sources in the selected config. Local scope is an absolute directory; remote scope is optional namespace or repository."
            ),
            Some("browse") => println!(
                "USAGE: zerogravity model browse NAME [QUERY] [--page N] | REPOSITORY_URL\nMetadata only. --offline uses curated/local observations; never downloads model weights."
            ),
            #[cfg(windows)]
            Some("import") => println!("{}", crate::model_cli::NO_IMPORT),
            #[cfg(not(windows))]
            Some("import") => println!(
                "USAGE: zerogravity model import --source PATH --repository REPO --commit SHA --file ROLE:PATH ...\nExisting cache import-hf grammar; see cache import-hf --help."
            ),
            #[cfg(windows)]
            Some("alias") => println!("{}", crate::model_cli::NO_BY_NAME),
            #[cfg(not(windows))]
            Some("alias") => println!(
                "USAGE: zerogravity model alias list|set|remove [arguments]\nExisting cache by-name grammar; see cache --help."
            ),
            _ => {
                println!("USAGE: zerogravity model <command> [options]\n\nCOMMANDS:");
                for child in node(Topic::Model).children {
                    println!("    {child}");
                }
                println!(
                    "\nRun 'zerogravity help model <command>' for details. Cached source operations require the cache feature. See command help for platform restrictions."
                );
            }
        },
        Topic::Device => println!(
            "USAGE: zerogravity device list [--format json]\n       zerogravity device inspect ID [--model MODEL] [--format json]\nObserved hardware only; use exact PCI, gpu:N, cpu:0 or supported device-node selectors. --model invokes the original cold run decision (JSON plan, no load)."
        ),
        Topic::Pipeline => crate::pipeline::help(child),
        Topic::Cache => {
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            crate::cache_manage::help();
            #[cfg(all(feature = "cache", windows))]
            println!(
                "Use model list, model inspect or model verify with [--cache ABS_PATH].\n{}\n{}\n{}",
                crate::model_cli::NO_RECLAIM,
                crate::model_cli::NO_BY_NAME,
                crate::model_cli::NO_IMPORT
            );
            #[cfg(not(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            )))]
            println!(
                "Advanced cache maintenance requires the optional cache feature on a supported platform."
            );
        }
        Topic::Completion => println!("USAGE: zerogravity completion bash|zsh|fish|powershell"),
        Topic::Tui | Topic::Web => {
            let command = if topic == Topic::Tui { "tui" } else { "web" };
            println!(
                "USAGE: zerogravity {command} [--connect PATH | --embedded | --endpoint PATH | --instance NAME]"
            );
            println!("Host creation: [--config FILE | --profile NAME] [--offline] [--allow LIST]");
            println!(
                "Native builds on Linux, macOS and Windows attach to the selected host, or reserve its endpoint before embedding when absence is verified. Builds without native attachment embed locally."
            );
            #[cfg(all(windows, native_host))]
            println!("Use --instance NAME or the SDK’s local named-pipe path.");
            #[cfg(native_host)]
            println!(
                "--embedded creates a private owner without endpoint discovery. --connect only attaches. Host creation flags refuse an existing Service; new endpoints observe by default, with additional remote authority selected by --allow."
            );
            if topic == Topic::Web {
                println!(
                    "Web options: [--listen ADDRESS], default 127.0.0.1:8080. Use a numeric IP, IP:PORT, [IPv6]:PORT, or :PORT. Port 0 asks the OS; 0.0.0.0 binds all IPv4 interfaces. Keep the printed control URL private. Browser and native authentication remain independent."
                );
            } else {
                println!(
                    "Requires a capable terminal and the tui feature. Attached Home/Running/Serve use the original host; unsupported local configuration and inventory controls stay unavailable."
                );
            }
            println!(
                "Quitting an attached UI disconnects its observers and cancels its foreground request; accepted management work stays with the Service. Quitting an embedded owner joins its Service cleanup."
            );
        }
        Topic::Doctor => println!(
            "USAGE: zerogravity [--profile NAME | --config FILE] doctor [--format json]\nCold local configuration, cache metadata, device and source-path observations. No model load, remote access or execution qualification."
        ),
        Topic::Version => println!("USAGE: zerogravity version"),
        Topic::Help => usage(),
    }
    Ok(())
}

pub(super) fn json(value: &impl serde::Serialize) -> zerogravity::Result<()> {
    use std::io::Write;
    let mut out = std::io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, value)
        .map_err(|error| zerogravity::Error::State(error.to_string()))?;
    writeln!(out)?;
    Ok(())
}

#[cfg(all(feature = "cpu", feature = "model-qwen35", feature = "text"))]
pub(crate) struct CpuAuditFile {
    path: String,
    writer: Option<std::io::BufWriter<std::fs::File>>,
}
#[cfg(all(feature = "cpu", feature = "model-qwen35", feature = "text"))]
impl CpuAuditFile {
    pub(crate) fn new(path: String) -> Self {
        Self { path, writer: None }
    }
}
#[cfg(all(feature = "cpu", feature = "model-qwen35", feature = "text"))]
impl zerogravity::diagnostics::cpu_text::AuditSink for CpuAuditFile {
    fn open(&mut self) -> zerogravity::Result<&mut dyn std::io::Write> {
        if self.writer.is_none() {
            self.writer = Some(std::io::BufWriter::new(std::fs::File::create(&self.path)?));
        }
        Ok(self.writer.as_mut().expect("opened audit file"))
    }
}
