//! Presentation-only model/device rows and a single coalesced read worker.
//! Selection is an exact observed identity, not a cache lease or admission.
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
mod attached;
mod download;
use super::{
    format,
    settings::{self, Observed, Snapshot, Target},
};
use crate::control_host::execution::{self, Choice, Execution};
pub(super) use download::DownloadFormat;
use std::thread::{self, JoinHandle};
use zerogravity::{Error, Result, Runtime, control::ControlPlane};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Key {
    Snapshot(String),
    #[cfg_attr(
        not(all(
            feature = "model-qwen35",
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos")
        )),
        allow(
            dead_code,
            reason = "exact recipe rows require a compiled acquisition recipe"
        )
    )]
    Target(String),
    Source {
        name: String,
        kind: zerogravity::discovery::Kind,
    },
    Repository {
        locator: String,
        /// Exact host catalog metadata if reported, never inferred from a
        /// repository slug. Keep held targets distinct for selection identity.
        target: Option<String>,
        held: bool,
    },
    #[cfg_attr(
        not(any(
            all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
            all(any(target_os = "linux", target_os = "macos"), feature = "native")
        )),
        allow(
            dead_code,
            reason = "remote file observations require a native consumer"
        )
    )]
    RemoteFile {
        locator: String,
        path: String,
        held: bool,
    },
    // One literal model entry point from an explicitly inspected immutable tree.
    #[cfg_attr(
        not(any(
            all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
            all(any(target_os = "linux", target_os = "macos"), feature = "native")
        )),
        allow(
            dead_code,
            reason = "repository trees require native host observation or acquisition"
        )
    )]
    ModelFile {
        locator: String,
        path: String,
    },
    Local(String),
    DiscoveryObservation(usize),
    DiscoverBack,
    DiscoverMore,
    SourceManager,

    #[cfg_attr(
        not(all(feature = "cache", any(target_os = "linux", target_os = "macos"))),
        allow(dead_code, reason = "checkpoint inventory is optional")
    )]
    Partial(String),
    /// Absolute position in a fresh attached checkpoint sample, never a selector.
    #[cfg_attr(
        not(all(feature = "native", any(target_os = "linux", target_os = "macos"))),
        allow(dead_code, reason = "attached checkpoint inventory is optional")
    )]
    PartialObservation(usize),
    Device(String),
    Profile(String),
    Setting(String),
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
impl Key {
    /// Cheap attached-Discover hint only: no request allocation, recipe lookup,
    /// consent or policy grant. Readiness and connection grants are separate.
    pub fn can_seed_acquisition(&self) -> bool {
        use crate::control_host::work::acquisition_grammar;
        match self {
            Self::Repository {
                target: Some(target),
                held: false,
                locator,
            } => !locator.contains('@') && acquisition_grammar::catalog_target(target),
            Self::RemoteFile {
                locator,
                path,
                held: false,
            }
            | Self::ModelFile { locator, path } => {
                acquisition_grammar::pinned_file(locator, path).is_some()
            }
            _ => false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Shelf {
    #[default]
    Cached,
    Catalog,
    Partial,
}
impl Shelf {
    pub fn next(self) -> Self {
        match self {
            Self::Cached => Self::Catalog,
            Self::Catalog => Self::Partial,
            Self::Partial => Self::Cached,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Models,
    Devices,
    Profiles,
    Config,
}

#[derive(Clone)]
pub(super) struct Row {
    pub key: Key,
    pub title: String,
    pub annotation: Option<String>,
    pub details: Vec<String>,
    pub technical: Vec<String>,
}

#[derive(Default)]
pub(super) struct Rows {
    rows: Vec<Row>,
    visible: Vec<usize>,
    query: String,
    pub selected: Option<Key>,
}
impl Rows {
    fn replace(&mut self, rows: Vec<Row>) {
        self.rows = rows;
        self.filter();
    }
    fn invalidate(&mut self) {
        self.rows.clear();
        self.visible.clear();
        // Keep the preferred key until the next observation reconciles it.
    }
    pub fn query(&self) -> &str {
        &self.query
    }
    pub fn set_query(&mut self, query: String) {
        self.query = query;
        self.filter();
    }
    fn filter(&mut self) {
        let query = self.query.to_ascii_lowercase();
        self.visible.clear();
        self.visible
            .extend(self.rows.iter().enumerate().filter_map(|(i, row)| {
                (query.is_empty()
                    || row.title.to_ascii_lowercase().contains(&query)
                    || row
                        .annotation
                        .as_ref()
                        .is_some_and(|value| value.to_ascii_lowercase().contains(&query))
                    || row
                        .details
                        .iter()
                        .chain(&row.technical)
                        .any(|detail| detail.to_ascii_lowercase().contains(&query)))
                .then_some(i)
            }));
        if !self
            .visible
            .iter()
            .any(|&i| self.selected.as_ref() == Some(&self.rows[i].key))
        {
            self.selected = self.visible.first().map(|&i| self.rows[i].key.clone());
        }
    }
    pub fn visible(&self) -> impl ExactSizeIterator<Item = &Row> {
        self.visible.iter().map(|&i| &self.rows[i])
    }
    pub fn selected(&self) -> Option<&Row> {
        self.visible()
            .find(|row| self.selected.as_ref() == Some(&row.key))
    }
    pub fn index(&self) -> usize {
        self.visible()
            .position(|row| self.selected.as_ref() == Some(&row.key))
            .unwrap_or(0)
    }
    pub fn move_selection(&mut self, delta: i8) -> usize {
        let index = self.index();
        let next = if delta < 0 {
            index.saturating_sub(1)
        } else {
            (index + 1).min(self.visible.len().saturating_sub(1))
        };
        self.selected = self.visible.get(next).map(|&i| self.rows[i].key.clone());
        next
    }
}
#[derive(Default)]
struct Models {
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    sources: Vec<zerogravity::control::CachedModelSummary>,
    execution_choices: Vec<Choice>,
    cached: Vec<Row>,
    partial: Vec<Row>,
    warning: Option<String>,
}
enum Observation {
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    Attached(attached::Read),
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    Cancelled,
    Models(Models),
    Devices(Vec<Row>),
    Profiles(Vec<Row>),
    Config(Observed),
}

struct Reader {
    kind: Kind,
    // Only embedded observations carry a client-local editor target.
    target: Option<Target>,
    thread: Option<JoinHandle<Result<Observation>>>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    key: Option<attached::ReadKey>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}
impl Reader {
    fn start(runtime: &Runtime, kind: Kind, target: Target) -> Result<Self> {
        let runtime = runtime.clone();
        let editor = target.clone();
        let worker = thread::Builder::new()
            .name("zg-control-observe".into())
            .spawn(move || {
                let control = runtime.control();
                match kind {
                    Kind::Models => Ok(Observation::Models(models(control))),
                    Kind::Devices => devices(control).map(Observation::Devices),
                    Kind::Profiles => settings::profiles().map(Observation::Profiles),
                    Kind::Config => settings::observe(editor).map(Observation::Config),
                }
            })?;
        Ok(Self {
            kind,
            target: Some(target),
            thread: Some(worker),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            key: None,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            cancel: None,
        })
    }
    fn cancel(&self) {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let Some(cancel) = &self.cancel {
            cancel.store(true, std::sync::atomic::Ordering::Release);
        }
    }
    fn finished(&self) -> bool {
        self.thread
            .as_ref()
            .is_some_and(|thread| thread.is_finished())
    }
    fn joined(&mut self) -> Result<Result<Observation>> {
        self.thread
            .take()
            .expect("owned reader")
            .join()
            .map_err(|_| Error::State("inventory worker panicked".into()))
    }
    fn join(&mut self) -> Result<Observation> {
        self.joined()?
    }
}
impl Drop for Reader {
    fn drop(&mut self) {
        self.cancel();
        if self.thread.is_some() {
            let _ = self.join();
        }
    }
}

pub(super) struct Library {
    pub shelf: Shelf,
    execution_choices: Vec<Choice>,
    execution: Option<(String, Execution)>,
    cached: Rows,
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    sources: Vec<zerogravity::control::CachedModelSummary>,
    catalog: Rows,
    // At most one source list and one result page; Back never replays a provider read.
    source_list: Option<Rows>,
    result_list: Option<Rows>,
    configured_sources: Vec<zerogravity::discovery::Source>,
    pub discovery_source: Option<String>,
    pub discovery_query: String,
    discovery_page: usize,
    discovery_next: Option<String>,
    discovery_more: bool,
    discovery_online: bool,
    pub discovery_repository: Option<String>,

    partial: Rows,
    devices: Rows,
    profiles: Rows,
    config: Rows,
    pub editor: Target,
    observed: Option<Observed>,
    pub raw: bool,
    profile_notice: Option<String>,
    config_notice: Option<String>,
    model_notice: Option<String>,
    device_notice: Option<String>,
    pub detail: Option<(Key, String)>,
    reader: Option<Reader>,
    pending: Option<Kind>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    remote: Option<attached::State>,
}

impl Library {
    pub fn new(editor: Target) -> Self {
        let sources = editor
            .read()
            .ok()
            .flatten()
            .map(|(_, doc)| zerogravity::discovery::sources(&doc))
            .unwrap_or_else(zerogravity::discovery::defaults);
        let mut library = Self::empty(editor);
        library.catalog.replace(source_rows(&sources));
        library.configured_sources = sources;
        library
    }
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn unavailable(editor: Target) -> Self {
        let mut library = Self::empty(editor);
        let notice = "Unavailable in attached TUI; host inventory and documents stay with the original Service";
        library.model_notice = Some(notice.into());
        library.device_notice = Some(notice.into());
        library.profile_notice = Some(notice.into());
        library.config_notice = Some(notice.into());
        library
    }
    fn empty(editor: Target) -> Self {
        Self {
            shelf: Shelf::Cached,
            execution_choices: execution::choices(&[]),
            execution: None,
            cached: Rows::default(),
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            sources: Vec::new(),
            catalog: Rows::default(),
            source_list: None,
            result_list: None,
            configured_sources: Vec::new(),
            discovery_source: None,
            discovery_query: String::new(),
            discovery_page: 0,
            discovery_next: None,
            discovery_more: false,
            discovery_online: false,
            discovery_repository: None,
            partial: Rows::default(),
            devices: Rows::default(),
            profiles: Rows::default(),
            config: Rows::default(),
            editor,
            observed: None,
            raw: false,
            profile_notice: None,
            config_notice: None,
            model_notice: None,
            device_notice: None,
            detail: None,
            reader: None,
            pending: None,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            remote: None,
        }
    }
}
impl Library {
    /// Prefill only from the actual visible attached selection. This copies
    /// metadata, never reads local roots, resolves a recipe or grants consent.
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub fn acquisition_seed(&self) -> Option<zerogravity::client::adapter::AcquisitionRequest> {
        use crate::control_host::work::acquisition_grammar;
        use zerogravity::client::adapter::AcquisitionRequest;
        if self.shelf != Shelf::Catalog || !self.remote_ready(Kind::Models) {
            return None;
        }
        match &self.catalog.selected()?.key {
            Key::Repository {
                target: Some(target),
                held: false,
                locator,
            } if !locator.contains('@') && acquisition_grammar::catalog_target(target) => {
                Some(AcquisitionRequest::Catalog {
                    target: target.clone(),
                })
            }
            Key::RemoteFile {
                locator,
                path,
                held: false,
            }
            | Key::ModelFile { locator, path } => {
                let (provider, repository, revision) =
                    acquisition_grammar::pinned_file(locator, path)?;
                Some(AcquisitionRequest::Files {
                    provider,
                    repository: repository.into(),
                    revision: revision.into(),
                    // Keep the entire repository-relative path; moving its
                    // parent to subfolder would change the selection grammar.
                    paths: vec![path.clone()],
                    subfolder: None,
                })
            }
            _ => None,
        }
    }

    pub fn sync_sources(&mut self, sources: &[zerogravity::discovery::Source]) {
        if self.configured_sources != sources {
            self.show_sources(sources);
        }
    }
    pub fn show_sources(&mut self, sources: &[zerogravity::discovery::Source]) {
        self.configured_sources = sources.to_vec();
        self.source_list = None;
        self.result_list = None;
        self.discovery_source = None;
        self.discovery_repository = None;
        self.discovery_query.clear();
        self.discovery_page = 0;
        self.discovery_next = None;
        self.discovery_more = false;
        self.catalog.set_query(String::new());
        self.catalog.replace(source_rows(sources));
    }

    pub fn show_discovery(&mut self, result: crate::control_host::work::DiscoveryResult) {
        self.present_discovery(result, None);
    }

    pub fn present_discovery(
        &mut self,
        result: crate::control_host::work::DiscoveryResult,
        download: Option<DownloadFormat>,
    ) {
        use crate::control_host::work::DiscoveryResult;
        #[cfg(not(any(
            all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
            all(any(target_os = "linux", target_os = "macos"), feature = "native")
        )))]
        let _ = download;
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        let attached = self.remote.is_some();
        #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
        let attached = false;
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if attached {
            if self.shelf != Shelf::Catalog || !self.remote_ready(Kind::Models) {
                return;
            }
            self.discovery_changed();
        }
        let rows = match result {
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            DiscoveryResult::Sources { .. } => return,
            DiscoveryResult::Page {
                source,
                query,
                page,
                online,
                result,
                ..
            } => {
                if self.source_list.is_none() {
                    self.source_list = Some(std::mem::take(&mut self.catalog));
                }
                self.result_list = None;
                self.discovery_query = query;
                self.discovery_online = online;
                self.discovery_source = Some(source);
                self.discovery_repository = None;
                self.discovery_page = page;
                self.discovery_next = result.next_cursor;
                self.discovery_more = result.more;
                let mut rows = vec![back_row("Sources")];
                rows.extend(result.entries.into_iter().enumerate().map(|(index, e)| {
                    let remote = e.locator.starts_with("hf:") || e.locator.starts_with("gh:");
                    let key = if remote {
                        Key::Repository {
                            locator: e.locator.clone(),
                            target: e.curated.clone(),
                            held: e.payload_hold,
                        }
                    } else if attached {
                        Key::DiscoveryObservation(index)
                    } else {
                        Key::Local(e.locator.clone())
                    };
                    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                    let can_seed = attached && key.can_seed_acquisition();
                    #[cfg(not(all(
                        feature = "native",
                        any(target_os = "linux", target_os = "macos")
                    )))]
                    let can_seed = false;
                    let mut details = repository_details(&e);
                    if !remote {
                        details.push(if attached {
                            "Host observation · selector redacted or not reported".into()
                        } else {
                            e.locator.clone()
                        });
                    }
                    if remote {
                        details.push(format!("Repository: {}", e.locator));
                        if !attached
                            && let Some(target) =
                                e.curated.as_deref().and_then(zerogravity::targets::find)
                            && target.repository == Some(e.name.as_str())
                        {
                            details.push(format!("Catalog task: {}", target.task.label()));
                            details.push(target.note.into());
                        }
                    }
                    let mut technical =
                        vec!["Metadata observation · not execution eligibility".into()];
                    if let Some(bytes) = e.bytes {
                        technical.push(format!("Size: {}", format::exact_bytes(bytes)));
                    }
                    if attached && let Some(target) = &e.curated {
                        details.push(format!("Catalog target: {target}"));
                    }
                    if attached {
                        details.push(if e.payload_hold {
                            "Payload hold · metadata inspection only".into()
                        } else if can_seed {
                            "Catalog intent only · host validates recipe for an acquisition draft"
                                .into()
                        } else if remote {
                            "d Download original · g Choose GGUF · o Inspect files".into()
                        } else {
                            "Read-only host observation · no supported acquisition seed".into()
                        });
                    }
                    Row {
                        key,
                        title: e.name,
                        annotation: Some(if e.payload_hold {
                            "Payload hold".into()
                        } else if attached && !remote {
                            "Read-only host observation".into()
                        } else if e.curated.is_some() {
                            "Recommended".into()
                        } else {
                            e.bytes.map_or("Discovered".into(), format::bytes)
                        }),
                        details,
                        technical,
                    }
                }));
                if result.more {
                    rows.push(Row {
                        key: Key::DiscoverMore,
                        title: "Next page…".into(),
                        annotation: None,
                        details: vec![],
                        technical: vec![],
                    });
                }
                rows
            }
            #[cfg(any(
                all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
                all(any(target_os = "linux", target_os = "macos"), feature = "native")
            ))]
            DiscoveryResult::Repository { result } => {
                if self.source_list.is_none() {
                    self.source_list = Some(std::mem::take(&mut self.catalog));
                } else if self.discovery_repository.is_none() {
                    self.result_list = Some(std::mem::take(&mut self.catalog));
                }
                self.discovery_repository = Some(result.locator.clone());
                let mut rows = vec![back_row(if self.result_list.is_some() {
                    "Repositories"
                } else {
                    "Sources"
                })];
                let summary = inspected_listing(&result.files);
                if let Some(results) = self.result_list.as_mut() {
                    remember_listing(results, &result, &summary);
                }
                if let Some(format) = download {
                    download::append_choices(&mut rows, &result, format);
                } else {
                    #[cfg(all(feature = "model-qwen35", feature = "acquisition"))]
                    if !attached
                        && let Some(target) = &result.curated
                        && !result.payload_hold
                        && let Ok(recipe) = zerogravity::models::QwenPullRecipe::for_target(target)
                        && result.locator
                            == format!("hf:{}@{}", recipe.repository(), recipe.revision())
                    {
                        rows.push(Row {
                            key: Key::Target(target.clone()),
                            title: "Approved original model".into(),
                            annotation: Some("Exact recipe".into()),
                            details: vec![target.clone()],
                            technical: vec![],
                        });
                    }
                    for file in result.files {
                        let key = Key::RemoteFile {
                            locator: result.locator.clone(),
                            path: file.path.clone(),
                            held: result.payload_hold,
                        };
                        #[cfg(all(
                            feature = "native",
                            any(target_os = "linux", target_os = "macos")
                        ))]
                        let can_seed = attached && key.can_seed_acquisition();
                        #[cfg(not(all(
                            feature = "native",
                            any(target_os = "linux", target_os = "macos")
                        )))]
                        let can_seed = false;
                        let mut details = vec![
                            format!("Role: {}", file.role),
                            result.locator.clone(),
                            if result.payload_hold {
                                "Payload hold — no acquisition".into()
                            } else if can_seed {
                                "Exact pinned file draft seed · explicit consent required; preview optional".into()
                            } else if attached {
                                "Read-only file metadata · not a supported acquisition seed".into()
                            } else {
                                "Select files; resolver revalidates closure".into()
                            },
                        ];
                        if attached && let Some(target) = &result.curated {
                            details.push(format!("Catalog target: {target}"));
                        }
                        rows.push(Row {
                        key,
                        title: file.path,
                        annotation: Some(file.bytes.map_or("Unknown size".into(), format::bytes)),
                        details,
                        technical: if attached { vec![
                            format!("Size: {}", file.bytes.map_or_else(|| "Not reported".into(), format::exact_bytes)),
                            "Host file metadata · not payload verification or execution eligibility".into(),
                        ] } else { vec![] },
                    });
                    }
                }
                // Keep the original first selectable file/recipe; also show
                // the listing on Back when the provider returned no candidates.
                for row in rows.iter_mut().take(2) {
                    row.details.insert(0, summary.clone());
                }
                rows
            }
        };
        self.catalog.query.clear();
        self.catalog.selected = Some(Key::DiscoverBack);
        self.catalog.replace(rows);
        if self.catalog.visible().len() > 1 {
            self.catalog.move_selection(1);
        }
    }
    pub fn browse(
        source: String,
        kind: zerogravity::discovery::Kind,
        query: String,
        online: bool,
    ) -> crate::control_host::work::Request {
        crate::control_host::work::Request::Browse {
            source,
            expected_kind: online.then_some(kind),
            query,
            page: 0,
            cursor: None,
            online,
        }
    }
    pub fn search_source(&self) -> Option<(String, zerogravity::discovery::Kind)> {
        if self.shelf != Shelf::Catalog {
            return None;
        }
        let source = if let Some(name) = &self.discovery_source {
            self.source_list
                .as_ref()?
                .rows
                .iter()
                .find(|r| matches!(&r.key, Key::Source { name: n, .. } if n == name))?
        } else if self.source_list.is_none() {
            self.catalog.selected()?
        } else {
            return None;
        };
        match &source.key {
            Key::Source { name, kind } => Some((name.clone(), *kind)),
            _ => None,
        }
    }
    pub fn next_discovery(&self) -> Option<crate::control_host::work::Request> {
        if !self.discovery_more || self.discovery_repository.is_some() {
            return None;
        }
        let (source, kind) = self.search_source()?;
        Some(crate::control_host::work::Request::Browse {
            source,
            expected_kind: self.discovery_online.then_some(kind),
            query: self.discovery_query.clone(),
            page: self.discovery_page.checked_add(1)?,
            cursor: self.discovery_next.clone(),
            online: self.discovery_online,
        })
    }
    pub fn pop_discovery(&mut self) -> bool {
        if self.shelf != Shelf::Catalog {
            return false;
        }
        if let Some(results) = self.result_list.take() {
            self.catalog = results;
        } else if let Some(sources) = self.source_list.take() {
            self.catalog = sources;
            self.discovery_source = None;
            self.discovery_query.clear();
            self.discovery_page = 0;
            self.discovery_next = None;
            self.discovery_more = false;
            self.discovery_online = false;
        } else {
            return false;
        }
        self.discovery_repository = None;
        self.detail = None;
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        self.discovery_changed();
        true
    }

    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    pub fn source(&self, digest: &str) -> Option<&zerogravity::control::CachedModelSummary> {
        self.sources.iter().find(|source| source.snapshot == digest)
    }

    /// Only a structural route refusal, never a cached capacity grant.
    pub fn source_refusal(&self, digest: &str) -> Option<&'static str> {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let Some(remote) = &self.remote {
            if !remote.models_ready
                || !self
                    .cached
                    .visible()
                    .any(|row| row.key == Key::Snapshot(digest.into()))
            {
                return Some("Observe the exact host cache page first");
            }
            return remote
                .refused
                .iter()
                .any(|value| value == digest)
                .then_some("Original host reports this route unavailable");
        }
        #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
        {
            self.source(digest).and_then(|model| {
                crate::resident::cached_route(&model.snapshot, model.source_layout).refusal()
            })
        }
        #[cfg(not(all(feature = "cache", any(target_os = "linux", target_os = "macos"))))]
        {
            let _ = digest;
            None
        }
    }

    pub fn execution_for(&self, digest: &str) -> Execution {
        self.execution
            .as_ref()
            .filter(|(source, _)| source == digest)
            .map(|(_, choice)| choice.clone())
            .unwrap_or_default()
    }
    pub fn set_execution(&mut self, digest: String, execution: Execution) {
        self.execution = (execution != Execution::default()).then_some((digest, execution));
    }
    pub fn execution_choices(&self, digest: &str) -> Vec<Choice> {
        #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
        if let Some(model) = self.source(digest) {
            let route = crate::resident::cached_route(&model.snapshot, model.source_layout);
            return route.choices(&self.execution_choices);
        }
        let _ = digest;
        self.execution_choices.clone()
    }
    pub fn set_editor(&mut self, target: Target) {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if self.remote.is_some() {
            // A client path must never become attached editor authority.
            self.clear_host_profile();
            return;
        }
        self.editor = target;
        self.observed = None;
        self.config.replace(Vec::new());
        self.config_notice = None;
        self.config.set_query(String::new());
        self.raw = false;
    }
    pub fn invalidate_config(&mut self) {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if self.remote.is_some() {
            self.clear_host_profile();
            return;
        }
        self.observed = None;
        self.config.invalidate();
        self.config_notice = None;
    }
    pub fn snapshot(&self) -> Option<Snapshot> {
        self.observed
            .as_ref()
            .map(|observed| observed.snapshot.clone())
    }
    pub fn observed(&self) -> Option<&Observed> {
        self.observed.as_ref()
    }
    pub fn value(&self, key: &str) -> Option<&str> {
        self.observed.as_ref()?.values.get(key).map(String::as_str)
    }
    pub fn effective_choice(&self, key: &str) -> Option<&str> {
        self.observed
            .as_ref()?
            .effective_choices
            .get(key)
            .map(String::as_str)
    }
    pub fn rows(&self, kind: Kind) -> &Rows {
        match (kind, self.shelf) {
            (Kind::Models, Shelf::Cached) => &self.cached,
            (Kind::Models, Shelf::Catalog) => &self.catalog,
            (Kind::Models, Shelf::Partial) => &self.partial,
            (Kind::Devices, _) => &self.devices,
            (Kind::Profiles, _) => &self.profiles,
            (Kind::Config, _) => &self.config,
        }
    }
    #[cfg(test)]
    pub fn test_replace(&mut self, kind: Kind, rows: Vec<Row>) {
        self.rows_mut(kind).replace(rows);
    }
    pub fn rows_mut(&mut self, kind: Kind) -> &mut Rows {
        match (kind, self.shelf) {
            (Kind::Models, Shelf::Cached) => &mut self.cached,
            (Kind::Models, Shelf::Catalog) => &mut self.catalog,
            (Kind::Models, Shelf::Partial) => &mut self.partial,
            (Kind::Devices, _) => &mut self.devices,
            (Kind::Profiles, _) => &mut self.profiles,
            (Kind::Config, _) => &mut self.config,
        }
    }
    pub fn notice(&self, kind: Kind) -> Option<&str> {
        if self
            .reader
            .as_ref()
            .is_some_and(|reader| reader.kind == kind)
            || self.pending == Some(kind)
        {
            return Some("Refreshing observations…");
        }
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if kind == Kind::Models
            && self.shelf == Shelf::Partial
            && let Some(state) = &self.remote
        {
            return state.partial_notice.as_deref();
        }
        match kind {
            Kind::Models => self.model_notice.as_deref(),
            Kind::Devices => self.device_notice.as_deref(),
            Kind::Profiles => self.profile_notice.as_deref(),
            Kind::Config => self.config_notice.as_deref(),
        }
    }
    /// Coalesce observation invalidation; never queue an effect or open a
    /// second cache owner. Only one read worker exists regardless of refreshes.
    pub fn request(&mut self, runtime: &Runtime, kind: Kind) {
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if self.remote.is_some() {
            self.request_attached(kind, false);
            return;
        }
        if self.reader.is_some() {
            self.pending = Some(kind);
        } else {
            match Reader::start(runtime, kind, self.editor.clone()) {
                Ok(reader) => self.reader = Some(reader),
                Err(error) => self.error(kind, error),
            }
        }
    }
    fn error(&mut self, kind: Kind, error: Error) {
        let notice = Some(format!("Observation unavailable: {error}"));
        match kind {
            Kind::Models => self.model_notice = notice,
            Kind::Devices => self.device_notice = notice,
            Kind::Profiles => self.profile_notice = notice,
            Kind::Config => {
                self.config_notice = notice;
                self.observed = None;
                self.config.replace(Vec::new());
            }
        }
    }
    pub fn poll(&mut self, runtime: &Runtime) -> bool {
        if !self.finish_reader() {
            return false;
        }
        if let Some(kind) = self.pending.take() {
            self.request(runtime, kind);
        }
        true
    }
    fn finish_reader(&mut self) -> bool {
        if !self.reader.as_ref().is_some_and(Reader::finished) {
            return false;
        }
        let mut reader = self.reader.take().expect("finished observation");
        let result = reader.join();
        #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
        if let Some(key) = &reader.key
            && !self
                .remote
                .as_ref()
                .is_some_and(|remote| remote.matches(key, self.shelf))
        {
            return true;
        }
        match result {
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Ok(Observation::Attached(result)) => self.publish_attached(result),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Ok(Observation::Cancelled) => {}
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Err(_) if reader.key.is_some() => self.fail_attached(reader.kind),
            Ok(Observation::Models(models)) => {
                self.execution_choices = if models.execution_choices.is_empty() {
                    execution::choices(&[])
                } else {
                    models.execution_choices
                };
                #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
                {
                    self.sources = models.sources;
                }
                self.cached.replace(models.cached);
                self.partial.replace(models.partial);
                self.model_notice = models.warning;
            }
            Ok(Observation::Devices(rows)) => {
                self.devices.replace(rows);
                self.device_notice = None;
            }
            Ok(Observation::Profiles(rows)) => {
                self.profiles.replace(rows);
                self.profile_notice = None;
            }
            Ok(Observation::Config(mut observed)) => {
                if observed.snapshot.target == self.editor {
                    self.config_notice = observed.warning.clone();
                    self.config.replace(std::mem::take(&mut observed.rows));
                    self.observed = Some(observed);
                }
            }
            Err(error)
                if reader.kind != Kind::Config || reader.target.as_ref() == Some(&self.editor) =>
            {
                self.error(reader.kind, error)
            }
            Err(_) => {}
        }
        true
    }
    pub fn join(&mut self) -> Result<()> {
        self.pending = None;
        if let Some(mut reader) = self.reader.take() {
            reader.cancel();
            let observation = reader.joined()?;
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            if reader.key.is_some() {
                return Ok(());
            }
            observation.map(|_| ())
        } else {
            Ok(())
        }
    }
}

/// Pure projection of the selected row; changing selection performs no IO.
fn repository_details(entry: &zerogravity::discovery::Entry) -> Vec<String> {
    // Local display names have no slash; a remote repo name may be visible
    // even when the host withholds its selector and richer private details.
    let Some((publisher, _)) = entry.name.split_once('/') else {
        return Vec::new();
    };
    let mut details = vec![format!("Publisher: {publisher}")];
    if let Some(facts) = &entry.search {
        if let Some(summary) = &facts.summary {
            details.push(format!("Summary: {summary}"));
        }
        if let Some(task) = &facts.task {
            details.push(format!("Task: {task}"));
        }
        if !facts.tags.is_empty() {
            details.push(format!("Tags: {}", facts.tags.join(", ")));
        }
        for (label, count) in [
            ("Downloads (30 days)", facts.downloads),
            ("Likes", facts.likes),
            ("Stars", facts.stars),
            ("Listed files", facts.listed_files),
        ] {
            if let Some(count) = count {
                details.push(format!("{label}: {count}"));
            }
        }
        if let Some(bytes) = facts.storage_bytes {
            details.push(format!("Hub storage: {}", format::bytes(bytes)));
        }
        if let Some(kb) = facts.size_kb {
            details.push(format!("Repository size: {kb} KB"));
        }
    }
    details
}

#[cfg(any(
    all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
    all(any(target_os = "linux", target_os = "macos"), feature = "native")
))]
fn inspected_listing(files: &[zerogravity::discovery::File]) -> String {
    let missing = files.iter().filter(|file| file.bytes.is_none()).count();
    let mut summary = format!("Inspected listing: {} files", files.len());
    if missing < files.len() {
        let sum = files
            .iter()
            .filter_map(|file| file.bytes)
            .try_fold(0u64, u64::checked_add);
        match sum {
            Some(sum) => summary.push_str(&format!(
                " · {} in reported sizes",
                format::exact_bytes(sum)
            )),
            None => summary.push_str(" · reported sizes exceed u64"),
        }
    }
    if missing != 0 {
        summary.push_str(&format!(" · missing sizes: {missing}"));
    }
    if let Some(readme) = files.iter().map(|file| &file.path).find(|path| {
        path.len() <= 256
            && path.rsplit('/').next().is_some_and(|name| {
                ["README", "README.md", "README.rst", "README.txt"]
                    .iter()
                    .any(|readme| name.eq_ignore_ascii_case(readme))
            })
    }) {
        summary.push_str(&format!(" · README: {readme}"));
    }
    summary
}

#[cfg(any(
    all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
    all(any(target_os = "linux", target_os = "macos"), feature = "native")
))]
fn remember_listing(rows: &mut Rows, result: &zerogravity::discovery::Repository, summary: &str) {
    let Some((base, pin)) = result.locator.rsplit_once('@') else {
        return;
    };
    if pin.len() != 40 || !pin.bytes().all(|b| b.is_ascii_hexdigit()) {
        return;
    }
    let Some(row) = rows
        .rows
        .iter_mut()
        .find(|row| Some(&row.key) == rows.selected.as_ref())
    else {
        return;
    };
    let matches = match &row.key {
        Key::Repository {
            locator,
            target,
            held,
        } => locator == base && target == &result.curated && *held == result.payload_hold,
        Key::Target(slug) => {
            result.curated.as_ref() == Some(slug)
                && zerogravity::targets::find(slug).is_some_and(|target| {
                    base.strip_prefix("hf:")
                        .is_some_and(|repo| target.repository == Some(repo))
                        && target.payload_hold == result.payload_hold
                })
        }
        _ => false,
    };
    if matches {
        // Replace, do not accumulate summaries across reinspections. This is
        // presentation text on an existing result row, never a revision seed.
        row.details
            .retain(|line| !line.starts_with("Inspected listing:"));
        let index = usize::from(
            row.details
                .first()
                .is_some_and(|s| s.starts_with("Publisher:")),
        );
        row.details.insert(index, format!("{summary} · @{pin}"));
    }
}

fn back_row(label: &str) -> Row {
    Row {
        key: Key::DiscoverBack,
        title: format!("‹ {label}"),
        annotation: None,
        details: vec![],
        technical: vec![],
    }
}
fn source_rows(sources: &[zerogravity::discovery::Source]) -> Vec<Row> {
    let mut rows = sources
        .iter()
        .filter(|s| s.enabled)
        .map(|s| Row {
            key: Key::Source {
                name: s.name.clone(),
                kind: s.kind,
            },
            title: s.name.clone(),
            annotation: Some(s.kind.label().into()),
            details: vec![
                s.scope.clone().unwrap_or_else(|| "Default scope".into()),
                "Open to browse; search explicitly for remote repositories".into(),
            ],
            technical: vec![],
        })
        .collect::<Vec<_>>();
    rows.push(source_manager(
        "Add, edit, disable or remove configured sources",
    ));
    rows
}

fn source_manager(description: &str) -> Row {
    Row {
        key: Key::SourceManager,
        title: "Manage sources…".into(),
        annotation: None,
        details: vec![description.into()],
        technical: vec![],
    }
}

fn models(control: ControlPlane<'_>) -> Models {
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    {
        let result = (|| {
            let observation = crate::control_host::inventory::cache(control)?;
            let inventory = if observation.cached.is_empty() {
                None
            } else {
                control.devices().ok()
            };
            let execution_choices =
                execution::choices(inventory.as_ref().map_or(&[], |row| row.devices.as_slice()));
            let cached = observation
                .cached
                .iter()
                .map(|model| Row {
                    key: Key::Snapshot(model.snapshot.clone()),
                    title: model.repository.clone(),
                    annotation: Some(if model.has_weights {
                        format::bytes(model.bytes)
                    } else {
                        format!("{} · metadata", format::bytes(model.bytes))
                    }),
                    details: vec![
                        format!(
                            "Size: {} · {} files",
                            format::bytes(model.bytes),
                            model.files
                        ),
                        format!("Source: {}", model.provider),
                        if model.has_weights {
                            "Cached payloads · not verified by inventory".into()
                        } else {
                            "Metadata-only snapshot · no weights".into()
                        },
                        crate::resident::cached_route(&model.snapshot, model.source_layout)
                            .label()
                            .into(),
                        crate::resident::cached_route(&model.snapshot, model.source_layout)
                            .refusal()
                            .unwrap_or("Candidate only · planner revalidates before load")
                            .into(),
                    ],
                    technical: vec![
                        format!("Snapshot: sha256:{}", model.snapshot),
                        format!("Repository: {}", model.repository),
                        format!("Revision: {}", model.revision),
                        format!("Size: {}", format::exact_bytes(model.bytes)),
                        "No execution or remote freshness qualification.".into(),
                    ],
                })
                .collect();
            // A malformed/contended checkpoint record must not hide good
            // canonical snapshots or the static intent catalog.
            let (partial, warning) = match observation.partial {
                Ok(partials) => (
                    partials
                        .into_iter()
                        .map(|partial| Row {
                            key: Key::Partial(partial.key.clone()),
                            title: format!(
                                "Partial · {}",
                                partial.key.chars().take(12).collect::<String>()
                            ),
                            annotation: Some(format!(
                                "{} / {}",
                                format::bytes(partial.bytes),
                                format::bytes(partial.total)
                            )),
                            details: vec![
                                format!(
                                    "Checkpoint: {} / {}",
                                    format::bytes(partial.bytes),
                                    format::bytes(partial.total)
                                ),
                                "Resume the original pull to revalidate.".into(),
                            ],
                            technical: vec![
                                partial.key,
                                format!("Observed bytes: {}", format::exact_bytes(partial.bytes)),
                                format!("Expected bytes: {}", format::exact_bytes(partial.total)),
                                "Checkpoint observation only; may be active or invalid.".into(),
                            ],
                        })
                        .collect(),
                    None,
                ),
                Err(error) => (
                    Vec::new(),
                    Some(format!("Partial inventory unavailable: {error}")),
                ),
            };
            Ok(Models {
                sources: observation.cached,
                execution_choices,
                cached,
                partial,
                warning,
            })
        })();
        result.unwrap_or_else(|error: Error| Models {
            warning: Some(format!("Cache observation unavailable: {error}")),
            ..Default::default()
        })
    }
    #[cfg(not(all(feature = "cache", any(target_os = "linux", target_os = "macos"))))]
    {
        let _ = control;
        Models {
            warning: Some("Cache inspection is unavailable in this build.".into()),
            ..Default::default()
        }
    }
}

fn devices(control: ControlPlane<'_>) -> Result<Vec<Row>> {
    let inventory = control.devices()?;
    Ok(inventory
        .devices
        .into_iter()
        .map(|device| Row {
            key: Key::Device(device.id.clone()),
            title: format!("{} · {}", device.id, device.vendor),
            annotation: device.available.map(format::bytes),
            details: vec![
                format!("Class: {}", device.class),
                format!("Backends: {}", device.backends.join(", ")),
                format!(
                    "Capacity: {}",
                    device
                        .ceiling
                        .map_or_else(|| "Unknown".into(), format::bytes)
                ),
                format!(
                    "Available: {}",
                    device
                        .available
                        .map_or_else(|| "Unknown".into(), format::bytes)
                ),
                device
                    .exclusion
                    .clone()
                    .unwrap_or_else(|| "Hardware observed · model fit not checked".into()),
            ],
            technical: vec![
                format!("Observed: {} (Unix ms)", inventory.observed_unix_ms),
                format!("Observation: {}", device.provenance),
                format!(
                    "Capacity: {}",
                    device
                        .ceiling
                        .map_or_else(|| "Unknown".into(), format::exact_bytes)
                ),
                format!(
                    "Available: {}",
                    device
                        .available
                        .map_or_else(|| "Unknown".into(), format::exact_bytes)
                ),
                "Physical observation is not execution admission.".into(),
            ],
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_search_keeps_exact_visible_selection_without_losing_inventory() {
        let mut library = Library::new(super::super::work::Document::test_default().target);
        library.shelf = Shelf::Catalog;
        let source = zerogravity::discovery::defaults().remove(0);
        library.show_discovery(crate::control_host::work::DiscoveryResult::Page {
            source: source.name.clone(),
            query: String::new(),
            page: 0,
            cursor: None,
            online: false,
            result: zerogravity::discovery::Page {
                entries: zerogravity::discovery::curated(&source),
                more: false,
                next_cursor: None,
            },
        });
        let rows = library.rows_mut(Kind::Models);
        let count = rows.visible().len();
        rows.set_query("gemma".into());
        assert!(rows.visible().len() > 0 && rows.visible().len() < count);
        assert!(rows.selected().unwrap().title.contains("gemma"));
        rows.set_query("no such source".into());
        assert!(rows.selected().is_none());
        assert_eq!(rows.visible().len(), 0);
        rows.set_query(String::new());
        assert_eq!(rows.visible().len(), count);
        assert!(rows.selected().is_some());
    }
    #[cfg(any(
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
        all(any(target_os = "linux", target_os = "macos"), feature = "native")
    ))]
    #[test]
    fn back_restores_filtered_results_selection_and_opaque_next_cursor() {
        use crate::control_host::work::{DiscoveryResult, Request};
        let mut library = Library::new(super::super::work::Document::test_default().target);
        library.shelf = Shelf::Catalog;
        let source = zerogravity::discovery::defaults().remove(0);
        library.catalog.set_query(source.name.clone());
        library.show_discovery(DiscoveryResult::Page {
            source: source.name.clone(),
            query: "original".into(),
            page: 2,
            cursor: Some("current".into()),
            online: true,
            result: zerogravity::discovery::Page {
                entries: zerogravity::discovery::curated(&source),
                more: true,
                next_cursor: Some("following".into()),
            },
        });
        library.catalog.set_query("gemma".into());
        let selected = library.catalog.selected().unwrap().key.clone();
        library.show_discovery(DiscoveryResult::Repository {
            result: zerogravity::discovery::Repository {
                locator: "hf:example/selected".into(),
                files: vec![],
                payload_hold: false,
                curated: None,
            },
        });
        assert!(library.next_discovery().is_none());
        assert!(library.pop_discovery());
        assert_eq!(library.catalog.query(), "gemma");
        assert_eq!(library.catalog.selected().unwrap().key, selected);
        assert!(
            matches!(library.next_discovery(), Some(Request::Browse { page: 3, cursor: Some(c), query, online: true, .. }) if c == "following" && query == "original")
        );
        assert!(library.pop_discovery());
        assert_eq!(library.catalog.query(), source.name);
        assert_eq!(library.search_source(), Some((source.name, source.kind)));
        assert!(!library.pop_discovery());
        assert!(library.next_discovery().is_none());
    }
    #[cfg(any(
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
        all(any(target_os = "linux", target_os = "macos"), feature = "native")
    ))]
    #[test]
    fn inspected_listing_counts_only_reported_files_and_stays_with_its_repository() {
        use zerogravity::discovery::{File, Repository};
        let file = |path: &str, bytes| File {
            path: path.into(),
            bytes,
            role: "metadata".into(),
        };
        let files = vec![file("README.md", Some(100)), file("model.gguf", None)];
        let summary = inspected_listing(&files);
        assert!(summary.contains("2 files") && summary.contains("100 bytes"));
        assert!(summary.contains("missing sizes: 1") && summary.contains("README: README.md"));
        assert!(
            inspected_listing(&[file("a", Some(u64::MAX)), file("b", Some(1))])
                .contains("exceed u64")
        );
        let mut rows = Rows::default();
        rows.replace(vec![Row {
            key: Key::Repository {
                locator: "hf:team/model".into(),
                target: None,
                held: false,
            },
            title: "team/model".into(),
            annotation: None,
            details: vec![],
            technical: vec![],
        }]);
        let mut result = Repository {
            locator: "hf:team/model@main".into(),
            files,
            payload_hold: false,
            curated: None,
        };
        remember_listing(&mut rows, &result, &summary);
        let pin = "e".repeat(40);
        result.locator = format!("gh:team/model@{pin}");
        remember_listing(&mut rows, &result, &summary);
        assert!(rows.selected().unwrap().details.is_empty());
        result.locator = format!("hf:team/model@{pin}");
        for _ in 0..2 {
            remember_listing(&mut rows, &result, &summary);
        }
        assert_eq!(
            rows.selected().unwrap().details,
            [format!("{summary} · @{pin}")]
        );
    }

    #[test]
    fn exact_selection_survives_reordering_and_stale_rows_clear() {
        let row = |id: &str| Row {
            key: Key::Snapshot(id.into()),
            title: id.into(),
            annotation: None,
            details: Vec::new(),
            technical: Vec::new(),
        };
        let mut rows = Rows::default();
        rows.replace(vec![row("a"), row("b")]);
        rows.move_selection(1);
        rows.replace(vec![row("b"), row("c")]);
        assert_eq!(rows.selected().unwrap().key, Key::Snapshot("b".into()));
        rows.replace(Vec::new());
        assert!(rows.selected().is_none());
    }
}
