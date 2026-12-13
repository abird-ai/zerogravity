//! Typed v1/v2 configuration declarations. Parsing never grants execution.
use serde::Deserialize;

use super::{
    ApiRoute, ChatContextPolicy, Config, ModelInstance, Pipeline, PipelineEdge, PipelineNode,
    ValueKind,
};
use crate::context_filter::{
    ContextFilter, ContextFilterPlan, ContextSource, DecisionUnavailable, FilterAction, MatchField,
    default_sources,
};
use crate::run_policy::Entrypoint;
use crate::{Error, Result};

const SCHEMA: &str = "zerogravity.pipeline.v1";

/// YAML declarations before graph compilation or entrypoint validation.
///
/// Paths and source selectors remain verbatim. Callers choosing a config base
/// directory may resolve them before compilation; no source is opened here.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub schema: String,
    #[serde(default)]
    pub model: Vec<ModelDoc>,
    #[serde(default)]
    pub pipeline: Vec<PipelineDoc>,
    #[serde(default)]
    pub route: Vec<RouteDoc>,
    #[serde(default)]
    pub run: Option<RunDoc>,
    #[serde(default)]
    pub serve: Option<ServeDoc>,
    #[serde(default)]
    pub ui: Option<UiDoc>,
    #[serde(default)]
    pub downloads: Option<DownloadDoc>,
    #[serde(default)]
    pub sources: Option<Vec<crate::discovery::Source>>,
}
impl Default for Document {
    fn default() -> Self {
        Self {
            schema: "zerogravity.pipeline.v2".into(),
            model: Vec::new(),
            pipeline: Vec::new(),
            route: Vec::new(),
            run: None,
            serve: None,
            ui: None,
            downloads: None,
            sources: None,
        }
    }
}

/// Presentation preferences in the same document; never execution grants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum UiSwitch {
    #[default]
    Auto,
    Always,
    Never,
}
impl UiSwitch {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "always" => Some(Self::Always),
            "never" => Some(Self::Never),
            _ => None,
        }
    }
}
/// Application appearance; independent of whether terminal colors are enabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    #[default]
    Auto,
    Dark,
    Light,
}
impl ThemeMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "dark" => Some(Self::Dark),
            "light" => Some(Self::Light),
            _ => None,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UiDoc {
    pub theme: Option<ThemeMode>,
    pub mouse: Option<UiSwitch>,
    pub color: Option<UiSwitch>,
    pub progress: Option<UiSwitch>,
    pub interactive: Option<UiSwitch>,
}
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DownloadDoc {
    /// False suppresses a missing-model offer. It NEVER authorizes a pull.
    pub ask_before_pull: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDoc {
    pub id: String,
    pub target: String,
    pub source: Option<String>,
    pub model_config: Option<String>,
    pub tokenizer: Option<String>,
    pub snapshot: Option<String>,
    pub native_artifacts: Option<String>,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDoc {
    pub name: String,
    pub input: String,
    pub output: String,
    #[serde(default)]
    pub realtime: bool,
    /// Absent = off. Present = explicit same-session prior committed context.
    pub chat_context: Option<ChatContextDoc>,
    #[serde(default)]
    pub step: Vec<StepDoc>,
    #[serde(default)]
    pub link: Vec<LinkDoc>,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatContextDoc {
    pub enabled: bool,
    pub from_model: String,
    pub max_bytes: Option<usize>,
    pub sources: Option<Vec<String>>,
    #[serde(default)]
    pub filter: Vec<ContextFilterDoc>,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContextFilterDoc {
    Match {
        action: String,
        field: String,
        values: Vec<String>,
    },
    Decision {
        model: String,
        question: String,
        min_confidence_bps: Option<u16>,
        on_unavailable: Option<String>,
    },
}
impl ContextFilterDoc {
    fn compile(self) -> Result<ContextFilter> {
        match self {
            Self::Match {
                action,
                field,
                values,
            } => Ok(ContextFilter::Match {
                action: FilterAction::parse(&action)?,
                field: MatchField::parse(&field)?,
                values,
            }),
            Self::Decision {
                model,
                question,
                min_confidence_bps,
                on_unavailable,
            } => Ok(ContextFilter::Decision {
                model,
                question,
                min_confidence_bps: min_confidence_bps.unwrap_or(7500),
                unavailable: DecisionUnavailable::parse(
                    on_unavailable.as_deref().unwrap_or("omit"),
                )?,
            }),
        }
    }
}
impl ChatContextDoc {
    fn compile(self) -> Result<ChatContextPolicy> {
        let sources = match self.sources {
            Some(names) => names
                .into_iter()
                .map(|s| ContextSource::parse(&s))
                .collect::<Result<Vec<_>>>()?,
            None => default_sources(),
        };
        let stages = self
            .filter
            .into_iter()
            .map(ContextFilterDoc::compile)
            .collect::<Result<Vec<_>>>()?;
        Ok(ChatContextPolicy {
            enabled: self.enabled,
            from_model: self.from_model,
            max_bytes: self.max_bytes.unwrap_or(ChatContextPolicy::DEFAULT_BYTES),
            selection: ContextFilterPlan { sources, stages },
        })
    }
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepDoc {
    pub id: String,
    pub kind: String,
    pub model: Option<String>,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkDoc {
    pub from: String,
    pub to: String,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RouteDoc {
    pub path: String,
    pub protocol: String,
    pub pipeline: String,
}

/// Optional v2 run settings. Semantic run-policy validation and CLI precedence
/// are separate from pipeline structural validation.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunDoc {
    pub entrypoint: Option<EntryDoc>,
    pub backend: Option<String>,
    pub device: Option<Vec<String>>,
    pub headroom: Option<String>,
    pub task: Option<TaskDoc>,
    pub numerical: Option<String>,
    pub speculation: Option<String>,
    pub draft_device: Option<Vec<String>>,
    pub diagnostics: Option<DiagnosticDoc>,
}
/// Listener and worker policy in the same v2 document as model and run
/// declarations. Shared backend/device/headroom/context defaults live in run.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServeDoc {
    pub listen: Option<String>,
    pub workers: Option<usize>,
    pub active_per_worker: Option<usize>,
    /// Unset selects the backend's prepared-plan policy; zero is sequential.
    #[serde(default, deserialize_with = "auto_usize")]
    pub cohort_width: Option<usize>,
    /// Explicit total device admission envelope in MiB (original ROCm source).
    #[serde(default, deserialize_with = "auto_usize")]
    pub device_mib: Option<usize>,
    pub max_context: Option<usize>,
    pub max_output: Option<usize>,
    pub host_mib: Option<usize>,
    pub max_pending_requests: Option<usize>,
    /// Finite server-owned response lifetime in seconds (default 180).
    pub response_timeout_secs: Option<u64>,
    /// Total emitted bytes per HTTP connection in MiB (default1).
    pub response_mib: Option<usize>,
    pub enable_per_request_metrics: Option<bool>,
    pub enable_error_details: Option<bool>,
    /// Opt in to one authenticated listener's resident prefix sharing.
    pub prefix_cache: Option<bool>,
    /// Model-owned replacement policy, separate from listener authorization.
    #[serde(default, deserialize_with = "auto_prefix_policy")]
    pub prefix_cache_policy: Option<crate::models::PrefixCachePolicy>,
    /// Upper bound; zero disables retention, auto follows actual admission.
    #[serde(default, deserialize_with = "auto_usize")]
    pub prefix_cache_entries: Option<usize>,
    /// Lazy idle expiry; zero (default) disables expiry.
    pub prefix_cache_idle_secs: Option<u64>,
    /// Opt-in RAM retention quota in MiB (zero off).
    pub prefix_cache_host_mib: Option<usize>,
    /// Soft resident target within the total retained entry bound.
    #[serde(default, deserialize_with = "auto_usize")]
    pub prefix_cache_resident_entries: Option<usize>,
    /// Opt-in selected fair-prefill RAM promotion, idle backing only.
    pub prefix_cache_live_promotion: Option<bool>,
    /// Explicit local SSD placement. Zero quota disables disk retention.
    pub prefix_cache_ssd_directory: Option<std::path::PathBuf>,
    pub prefix_cache_ssd_mib: Option<usize>,
    pub prefix_cache_ssd_min_free_mib: Option<usize>,
    /// Explicit cold source projection arithmetic, independent of retention.
    pub projection_arithmetic: Option<crate::models::ProjectionArithmetic>,
}
impl ServeDoc {
    pub fn prefix_ssd(&self) -> crate::Result<Option<crate::models::PrefixSsdConfig>> {
        let Some(max_mib) = self.prefix_cache_ssd_mib else {
            if self.prefix_cache_ssd_directory.is_some()
                || self.prefix_cache_ssd_min_free_mib.is_some()
            {
                return Err(crate::Error::InvalidInput(
                    "prefix SSD requires an explicit quota".into(),
                ));
            }
            return Ok(None);
        };
        if max_mib == 0 {
            return Ok(None);
        }
        let config = crate::models::PrefixSsdConfig {
            directory: self.prefix_cache_ssd_directory.clone().ok_or_else(|| {
                crate::Error::InvalidInput("prefix SSD requires an authorized directory".into())
            })?,
            max_mib,
            min_free_mib: self.prefix_cache_ssd_min_free_mib.ok_or_else(|| {
                crate::Error::InvalidInput("prefix SSD requires a minimum free-space floor".into())
            })?,
        };
        config.validate(
            self.prefix_retention(),
            self.projection_arithmetic.unwrap_or_default(),
        )?;
        Ok(Some(config))
    }
    pub fn prefix_retention(&self) -> crate::models::PrefixRetention {
        crate::models::PrefixRetention {
            policy: self.prefix_cache_policy,
            max_entries: self.prefix_cache_entries,
            idle_secs: self.prefix_cache_idle_secs.unwrap_or(0),
            host_mib: self.prefix_cache_host_mib.unwrap_or(0),
            resident_entries: self.prefix_cache_resident_entries,
            live_promotion: self.prefix_cache_live_promotion.unwrap_or(false),
        }
    }
}

fn auto_prefix_policy<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<crate::models::PrefixCachePolicy>, D::Error> {
    #[derive(Deserialize)]
    #[serde(rename_all = "lowercase")]
    enum Choice {
        Auto,
        Fifo,
        Lru,
        Recompute,
        #[serde(rename = "recompute-protected")]
        RecomputeProtected,
        #[serde(rename = "recompute-aged")]
        RecomputeAged,
    }
    Ok(match Option::<Choice>::deserialize(deserializer)? {
        None | Some(Choice::Auto) => None,
        Some(Choice::Fifo) => Some(crate::models::PrefixCachePolicy::Fifo),
        Some(Choice::Lru) => Some(crate::models::PrefixCachePolicy::Lru),
        Some(Choice::Recompute) => Some(crate::models::PrefixCachePolicy::Recompute),
        Some(Choice::RecomputeProtected) => {
            Some(crate::models::PrefixCachePolicy::RecomputeProtected)
        }
        Some(Choice::RecomputeAged) => Some(crate::models::PrefixCachePolicy::RecomputeAged),
    })
}

fn auto_usize<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<usize>, D::Error> {
    #[derive(Deserialize)]
    #[serde(rename_all = "lowercase")]
    enum Auto {
        Auto,
    }
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Value {
        Count(usize),
        Automatic(Auto),
    }
    Ok(match Value::deserialize(deserializer)? {
        Value::Count(n) => Some(n),
        Value::Automatic(Auto::Auto) => None,
    })
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum EntryDoc {
    Model(ModelEntry),
    Pipeline(PipelineEntry),
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    pub model: String,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineEntry {
    pub pipeline: String,
}
impl EntryDoc {
    pub fn typed(&self) -> Entrypoint {
        match self {
            Self::Model(v) => Entrypoint::Model(v.model.clone()),
            Self::Pipeline(v) => Entrypoint::Pipeline(v.pipeline.clone()),
        }
    }
}
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskDoc {
    pub prompt: Option<String>,
    pub context: Option<usize>,
    pub max_tokens: Option<usize>,
    pub raw: Option<bool>,
    pub teacher_ids: Option<Vec<u32>>,
    pub prefill_chunk: Option<usize>,
}
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiagnosticDoc {
    pub explain: Option<bool>,
    pub dry_run: Option<bool>,
    pub audit_logits_jsonl: Option<String>,
    pub audit_layers_jsonl: Option<String>,
}

impl Document {
    /// Compile declarations into the core graph. Use `check` for graph and
    /// selected-entrypoint validation; compilation alone is not validation.
    pub fn compile(self) -> Result<Config> {
        if !matches!(self.schema.as_str(), SCHEMA | "zerogravity.pipeline.v2") {
            return Err(Error::Unsupported(
                "pipeline schema version unavailable".into(),
            ));
        }
        if self.schema == SCHEMA
            && (self.run.is_some()
                || self.serve.is_some()
                || self.ui.is_some()
                || self.downloads.is_some()
                || self.model.iter().any(|m| {
                    m.model_config.is_some()
                        || m.tokenizer.is_some()
                        || m.snapshot.is_some()
                        || m.native_artifacts.is_some()
                }))
        {
            return Err(Error::Malformed(
                "run/source-sidecar fields require zerogravity.pipeline.v2".into(),
            ));
        }
        Ok(Config {
            models: self
                .model
                .into_iter()
                .map(|m| {
                    // Only a direct source request may infer its target from
                    // source geometry; a declared table states it now.
                    if m.target.is_empty() {
                        return Err(Error::Malformed(
                            "declared model target must be nonempty".into(),
                        ));
                    }
                    // Stored documents cannot carry transient signed URLs or
                    // embedded authority credentials. Explicit CLI locators
                    // retain the original transient acquisition contract.
                    if let Some(source) = &m.source
                        && let Ok(crate::run_policy::SourceSelector::Http(url)) =
                            crate::run_policy::SourceSelector::parse(source)
                    {
                        let authority = url.split_once("://").map(|(_, tail)| tail.split('/').next().unwrap_or("")).unwrap_or("");
                        if url.contains(['?', '#']) || authority.contains('@') {
                            return Err(Error::Malformed("configuration HTTP sources must not contain query, fragment or user information; use an acquired reference".into()));
                        }
                    }
                    Ok(ModelInstance {
                        id: m.id,
                        target: m.target,
                        source: m.source,
                        model_config: m.model_config,
                        tokenizer: m.tokenizer,
                        snapshot: m.snapshot,
                        native_artifacts: m.native_artifacts,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            pipelines: self
                .pipeline
                .into_iter()
                .map(|p| {
                    Ok(Pipeline {
                        name: p.name,
                        input: ValueKind::parse(&p.input)?,
                        output: ValueKind::parse(&p.output)?,
                        realtime: p.realtime,
                        chat_context: p.chat_context.map(ChatContextDoc::compile).transpose()?,
                        steps: p
                            .step
                            .into_iter()
                            .map(|s| PipelineNode {
                                id: s.id,
                                kind: s.kind,
                                model: s.model,
                            })
                            .collect(),
                        links: p
                            .link
                            .into_iter()
                            .map(|l| PipelineEdge {
                                from: l.from,
                                to: l.to,
                            })
                            .collect(),
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            routes: self
                .route
                .into_iter()
                .map(|r| ApiRoute {
                    path: r.path,
                    protocol: r.protocol,
                    pipeline: r.pipeline,
                })
                .collect(),
        })
    }

    /// Check every declared graph and route, including the optional v2
    /// entrypoint. No model, source, device, context store or listener is opened.
    pub fn check(self) -> Result<super::CheckedDocument> {
        // Preserve the v1 run-field refusal in compile before extracting run.
        let run = self.run.clone();
        let serve = self.serve.clone();
        let config = self.compile()?;
        let shape = match run.as_ref().and_then(|r| r.entrypoint.as_ref()) {
            Some(entry) => super::check_entrypoint(&config, &entry.typed())?,
            None if serve.is_some() && config.pipelines.is_empty() && config.routes.is_empty() => {
                let mut shape = None;
                for model in &config.models {
                    shape = Some(super::check_entrypoint(
                        &config,
                        &Entrypoint::Model(model.id.clone()),
                    )?);
                }
                shape.ok_or_else(|| {
                    Error::Malformed("serve document requires a model declaration".into())
                })?
            }
            None => super::check(&config)?,
        };
        Ok(super::CheckedDocument {
            config,
            run,
            serve,
            shape,
        })
    }
}
