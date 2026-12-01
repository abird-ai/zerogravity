//! Bounded portable cold observations projected into the existing rows.
mod discovery;
mod profiles;
use super::{Key, Kind, Library, Observation, Reader, Row, Shelf, Target, format};
use crate::control_host::attached::Attached;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use zerogravity::{
    Error, Result,
    client::adapter::{ProfilePage, Query, QueryResult},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ReadKey {
    service: u64,
    kind: Kind,
    shelf: Shelf,
    after: Option<String>,
    profile_after: Option<String>,
    partial_offset: usize,
    revision: u64,
}
pub(super) struct State {
    control: Attached,
    revision: u64,
    after: Option<String>,
    next: Option<String>,
    profile_after: Option<String>,
    profile_next: Option<String>,
    profile_active: Option<String>,
    profiles_ready: bool,
    profile: Option<Box<crate::control_host::profile::Document>>,
    partial_offset: usize,
    partial_next: Option<usize>,
    partial_ready: bool,
    pub partial_notice: Option<String>,
    pub models_ready: bool,
    devices_ready: bool,
    sources_ready: bool,
    pub refused: Vec<String>,
}
impl State {
    pub fn matches(&self, key: &ReadKey, shelf: Shelf) -> bool {
        key.service == self.control.client.service_id()
            && key.revision == self.revision
            && (key.kind != Kind::Profiles
                || (self.available(Kind::Profiles, shelf)
                    && key.profile_after == self.profile_after))
            && (key.kind != Kind::Models
                || (key.shelf == shelf
                    && match shelf {
                        Shelf::Cached => key.after == self.after,
                        Shelf::Partial => key.partial_offset == self.partial_offset,
                        Shelf::Catalog => true,
                    }))
    }
    fn available(&self, kind: Kind, shelf: Shelf) -> bool {
        let grants = self.control.client.grants();
        let caps = self.control.client.remote_capabilities();
        grants.observe
            && match kind {
                Kind::Models => match shelf {
                    Shelf::Cached => {
                        grants.maintain_cache && caps.is_some_and(|caps| caps.cache_inventory)
                    }
                    Shelf::Catalog => {
                        grants.manage_sources && caps.is_some_and(|caps| caps.source_inventory)
                    }
                    Shelf::Partial => {
                        grants.maintain_cache && caps.is_some_and(|caps| caps.partial_inventory)
                    }
                },
                Kind::Devices => caps.is_some_and(|caps| caps.device_inventory),
                Kind::Profiles => self.control.profile_management_available(),
                Kind::Config => {
                    self.profile.is_some() && self.control.profile_management_available()
                }
            }
    }
}
pub(super) enum Read {
    Cache {
        rows: Vec<Row>,
        next: Option<String>,
        refused: Vec<String>,
    },
    Partial {
        rows: Vec<Row>,
        next: Option<usize>,
    },
    Sources(Vec<Row>),
    Devices(Vec<Row>),
    Profiles(ProfilePage),
}
impl Reader {
    fn attached(state: &State, kind: Kind, shelf: Shelf) -> Result<Self> {
        let key = ReadKey {
            service: state.control.client.service_id(),
            kind,
            shelf,
            after: (kind == Kind::Models && shelf == Shelf::Cached)
                .then(|| state.after.clone())
                .flatten(),
            profile_after: (kind == Kind::Profiles)
                .then(|| state.profile_after.clone())
                .flatten(),
            partial_offset: state.partial_offset,
            revision: state.revision,
        };
        let selected = key.clone();
        let control = state.control.clone();
        let available = state.available(kind, shelf);
        let cancel = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&cancel);
        let thread = std::thread::Builder::new()
            .name("zg-tui-cold-read".into())
            .spawn(move || {
                if !available {
                    return Err(Error::Unsupported(
                        "Original host does not expose this inventory to this connection".into(),
                    ));
                }
                control.block_on(async {
                    tokio::select! {
                        result = read(&control, &selected) => result.map(Observation::Attached),
                        _ = async {
                            while !stopped.load(Ordering::Acquire) {
                                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                            }
                        } => Ok(Observation::Cancelled),
                    }
                })
            })?;
        Ok(Self {
            kind,
            target: None,
            thread: Some(thread),
            key: Some(key),
            cancel: Some(cancel),
        })
    }
}
async fn read(control: &Attached, key: &ReadKey) -> Result<Read> {
    if key.kind == Kind::Profiles {
        return control
            .profile_page(key.profile_after.as_deref())
            .await
            .map(Read::Profiles);
    }
    let query = match (key.kind, key.shelf) {
        (Kind::Models, Shelf::Cached) => Query::CacheInventory {
            after: key.after.clone(),
            limit: 32,
        },
        (Kind::Models, Shelf::Partial) => Query::PartialInventory {
            offset: key.partial_offset,
            limit: 32,
        },
        (Kind::Models, Shelf::Catalog) => Query::SourceInventory {},
        (Kind::Devices, _) => Query::DeviceInventory {},
        _ => {
            return Err(Error::Unsupported(
                "This attached inventory is unavailable".into(),
            ));
        }
    };
    let value = control
        .client
        .query(query)
        .await
        .map_err(|_| Error::State("Original host inventory observation unavailable".into()))?;
    match (key.kind, value) {
        (Kind::Models, QueryResult::CacheInventory(page)) if key.shelf == Shelf::Cached => {
            let mut refused = Vec::new();
            let rows = page.entries.into_iter().map(|entry| {
                if entry.route_refusal.is_some() { refused.push(entry.digest.clone()); }
                Row {
                    key: Key::Snapshot(entry.digest.clone()),
                    title: entry.repository.clone(),
                    annotation: Some(format!("{}{}", format::bytes(entry.bytes), if entry.has_weights { "" } else { " · metadata" })),
                    details: vec![
                        format!("Snapshot: sha256:{}", entry.digest),
                        format!("Size: {} · {} files", format::exact_bytes(entry.bytes), entry.files),
                        format!("Source: {}", entry.provider),
                        format!("Host route candidate: {}", entry.route),
                        entry.route_refusal.unwrap_or_else(|| "Candidate only · original host revalidates before load".into()),
                        if entry.payload_verified { "Inventory reports verified payloads".into() } else { "Cached payloads are not verified by this observation".into() },
                        if entry.has_weights { "Payload weights observed".into() } else { "Metadata only · no payload weights".into() },
                        "Loading follows the fixed host policy; no acquisition or execution override.".into(),
                    ],
                    technical: vec![format!("Repository: {}", entry.repository), format!("Revision: {}", entry.revision),
                        "Fresh host metadata, not a cache lease or execution qualification.".into()],
                }
            }).collect();
            Ok(Read::Cache {
                rows,
                next: page.next,
                refused,
            })
        }
        (Kind::Models, QueryResult::PartialInventory(page)) if key.shelf == Shelf::Partial => {
            // The original owner validates offsets and bounds; only guard
            // positional identity arithmetic here.
            if key.partial_offset.checked_add(page.entries.len()).is_none() {
                return Err(Error::State(
                    "Host partial observation position overflow".into(),
                ));
            }
            let rows = page
                .entries
                .into_iter()
                .enumerate()
                .map(|(index, entry)| Row {
                    // Keys may repeat across attempts; position is not checkpoint authority.
                    key: Key::PartialObservation(key.partial_offset + index),
                    title: format!(
                        "Partial · {}",
                        entry.key.chars().take(12).collect::<String>()
                    ),
                    annotation: Some(format!(
                        "{} / {}",
                        format::bytes(entry.bytes),
                        format::bytes(entry.total)
                    )),
                    details: vec![
                        format!("Observed logical bytes: {}", format::exact_bytes(entry.bytes)),
                        format!("Expected logical bytes: {}", format::exact_bytes(entry.total)),
                        "Read-only checkpoint; it may be active, stale or invalid.".into(),
                        "To control a live transfer, open Downloads.".into(),
                    ],
                    technical: vec![
                        format!("Checkpoint key: {}", entry.key),
                        format!("Observation position: {}", key.partial_offset + index),
                        "Fresh positional sample · concurrent changes may repeat or omit records across pages".into(),
                    ],
                })
                .collect();
            Ok(Read::Partial {
                rows,
                next: page.next,
            })
        }
        (Kind::Models, QueryResult::SourceInventory(inventory)) if key.shelf == Shelf::Catalog => {
            Ok(Read::Sources(discovery::inventory_rows(
                inventory,
                control.source_management_available(),
            )))
        }
        (Kind::Devices, QueryResult::DeviceInventory(inventory)) => Ok(Read::Devices(
            inventory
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
                                .map_or_else(|| "Not reported".into(), format::exact_bytes)
                        ),
                        format!(
                            "Available: {}",
                            device
                                .available
                                .map_or_else(|| "Not reported".into(), format::exact_bytes)
                        ),
                        device.exclusion.unwrap_or_else(|| {
                            "Hardware observation only · model fit not checked".into()
                        }),
                    ],
                    technical: vec![
                        format!("Observed: {} (Unix ms)", inventory.observed_unix_ms),
                        format!("Observation: {}", device.provenance),
                        "Read-only original host observation; no device or execution override."
                            .into(),
                    ],
                })
                .collect(),
        )),
        _ => Err(Error::State(
            "Original host returned an unexpected inventory".into(),
        )),
    }
}
impl Library {
    pub fn attached(editor: Target, control: Attached) -> Self {
        let mut library = Self::unavailable(editor);
        library.remote = Some(State {
            control,
            revision: 0,
            after: None,
            next: None,
            profile_after: None,
            profile_next: None,
            profile_active: None,
            profiles_ready: false,
            profile: None,
            partial_offset: 0,
            partial_next: None,
            partial_ready: false,
            partial_notice: None,
            models_ready: false,
            devices_ready: false,
            sources_ready: false,
            refused: Vec::new(),
        });
        library.profile_notice =
            Some("Host named profiles not observed; refresh to read a page.".into());
        library.config_notice = Some("Open a named host profile from Profiles.".into());
        library
    }
    pub fn remote_revision(&self) -> u64 {
        self.remote.as_ref().map_or(0, |state| state.revision)
    }
    pub(super) fn discovery_changed(&mut self) {
        if let Some(state) = &mut self.remote {
            state.revision = state.revision.wrapping_add(1);
            self.detail = None;
            self.model_notice = Some("Original host metadata · explicit consent required; preview optional · Backspace returns to the previous list".into());
        }
    }
    pub fn remote_available(&self, kind: Kind) -> bool {
        self.remote
            .as_ref()
            .is_some_and(|state| state.available(kind, self.shelf))
    }
    pub fn remote_ready(&self, kind: Kind) -> bool {
        self.remote.as_ref().is_some_and(|state| match kind {
            Kind::Models => match self.shelf {
                Shelf::Cached => state.models_ready,
                Shelf::Catalog => state.sources_ready,
                Shelf::Partial => state.partial_ready,
            },
            Kind::Devices => state.devices_ready,
            Kind::Profiles => state.available(kind, self.shelf) && state.profiles_ready,
            Kind::Config => state.available(kind, self.shelf),
        })
    }
    pub fn remote_page(&self) -> (bool, bool) {
        self.remote
            .as_ref()
            .map_or((false, false), |state| match self.shelf {
                Shelf::Cached => (
                    state.after.is_some(),
                    state.models_ready && state.next.is_some(),
                ),
                Shelf::Partial => (
                    state.partial_offset != 0,
                    state.partial_ready && state.partial_next.is_some(),
                ),
                Shelf::Catalog => (false, false),
            })
    }
    pub fn remote_observed(&self, digest: &str) -> bool {
        self.remote_ready(Kind::Models)
            && self.shelf == super::Shelf::Cached
            && self
                .cached
                .selected()
                .is_some_and(|row| row.key == Key::Snapshot(digest.into()))
    }
    fn clear_attached(&mut self, kind: Kind, shelf: Option<Shelf>) {
        if let Some(state) = &mut self.remote {
            match kind {
                Kind::Models => {
                    if shelf.is_none_or(|shelf| shelf == Shelf::Cached) {
                        state.models_ready = false;
                        state.next = None;
                        state.refused.clear();
                        self.cached.invalidate();
                    }
                    if shelf.is_none_or(|shelf| shelf == Shelf::Partial) {
                        state.partial_ready = false;
                        state.partial_next = None;
                        state.partial_notice = None;
                        self.partial.invalidate();
                    }
                    if shelf.is_none_or(|shelf| shelf == Shelf::Catalog) {
                        state.sources_ready = false;
                        // Refresh returns to the source root: retain only its own filter
                        // and preferred key, not child results or their query.
                        if let Some(root) = self.source_list.take() {
                            self.catalog = root;
                        }
                        self.result_list = None;
                        self.catalog.invalidate();
                        self.discovery_source = None;
                        self.discovery_query.clear();
                        self.discovery_page = 0;
                        self.discovery_next = None;
                        self.discovery_more = false;
                        self.discovery_online = false;
                        self.discovery_repository = None;
                    }
                }
                Kind::Devices => {
                    state.devices_ready = false;
                    self.devices.invalidate();
                }
                Kind::Profiles => {
                    state.profiles_ready = false;
                    state.profile_next = None;
                    self.profiles.invalidate();
                    self.profile_notice =
                        Some("Host named profiles not observed; refresh to read a page.".into());
                }
                Kind::Config => {
                    state.profile = None;
                    self.observed = None;
                    self.config.invalidate();
                    self.raw = false;
                    self.config_notice = Some("Open a named host profile from Profiles.".into());
                }
            }
            self.detail = None;
        }
    }
    pub fn invalidate_attached(&mut self, kind: Kind, reset: bool) {
        self.invalidate_attached_shelf(kind, reset, None);
    }
    fn invalidate_attached_shelf(&mut self, kind: Kind, reset: bool, shelf: Option<Shelf>) {
        let Some(state) = &mut self.remote else {
            return;
        };
        state.revision = state.revision.wrapping_add(1);
        if reset && kind == Kind::Models {
            if shelf.is_none_or(|shelf| shelf == Shelf::Cached) {
                state.after = None;
            }
            if shelf.is_none_or(|shelf| shelf == Shelf::Partial) {
                state.partial_offset = 0;
            }
        }
        if reset && kind == Kind::Profiles {
            state.profile_after = None;
            state.profile_active = None;
        }
        if let Some(reader) = &self.reader {
            reader.cancel();
        }
        self.pending = None;
        self.clear_attached(kind, shelf);
    }
    /// The UI owns connection state and only requests reads while connected.
    /// Profiles refresh the exact current page unless `reset` selects the first.
    pub fn request_attached(&mut self, kind: Kind, reset: bool) {
        // Config is populated only by an explicitly opened named profile result.
        // Never turn direct Config navigation into an @active settings read.
        if kind == Kind::Config {
            self.clear_host_profile();
            return;
        }
        // A shelf read/reset/failure must not disturb other shelf observations or cursors.
        self.invalidate_attached_shelf(kind, reset, Some(self.shelf));
        if !self.remote_available(kind) {
            self.fail_attached(kind);
            return;
        }
        if self.reader.is_some() {
            self.pending = Some(kind);
            return;
        }
        self.start_attached(kind);
    }
    fn start_attached(&mut self, kind: Kind) {
        let Some(state) = &self.remote else { return };
        match Reader::attached(state, kind, self.shelf) {
            Ok(reader) => self.reader = Some(reader),
            Err(_) => self.fail_attached(kind),
        }
    }
    pub fn page_attached(&mut self, next: bool) {
        let Some(state) = &mut self.remote else {
            return;
        };
        match self.shelf {
            Shelf::Cached => {
                if next {
                    if !state.models_ready {
                        return;
                    }
                    let Some(cursor) = state.next.clone() else {
                        return;
                    };
                    state.after = Some(cursor);
                } else {
                    state.after = None;
                }
            }
            Shelf::Partial => {
                if next {
                    if !state.partial_ready {
                        return;
                    }
                    let Some(offset) = state.partial_next else {
                        return;
                    };
                    state.partial_offset = offset;
                } else {
                    state.partial_offset = 0;
                }
            }
            Shelf::Catalog => return,
        }
        self.request_attached(Kind::Models, false);
    }
    pub fn poll_attached(&mut self) -> bool {
        if !self.finish_reader() {
            return false;
        }
        if let Some(kind) = self.pending.take() {
            self.start_attached(kind);
        }
        true
    }
    pub(super) fn fail_attached(&mut self, kind: Kind) {
        self.clear_attached(kind, Some(self.shelf));
        if kind == Kind::Models && self.shelf == Shelf::Partial {
            if let Some(state) = &mut self.remote {
                state.partial_notice = Some("Partial inventory unavailable; other host metadata is unaffected. Refresh to observe again.".into());
            }
            return;
        }
        let notice = Some("Original host inventory unavailable; refresh to observe again.".into());
        match kind {
            Kind::Models => self.model_notice = notice,
            Kind::Devices => self.device_notice = notice,
            Kind::Profiles => self.profile_notice = notice,
            Kind::Config => self.config_notice = notice,
        }
    }
    pub(super) fn publish_attached(&mut self, read: Read) {
        let Some(state) = &mut self.remote else {
            return;
        };
        match read {
            Read::Cache {
                rows,
                next,
                refused,
            } => {
                self.cached.replace(rows);
                state.next = next;
                state.refused = refused;
                state.models_ready = true;
                self.model_notice = Some("Fresh host page · maximum 32 rows".into());
            }
            Read::Partial { rows, next } => {
                self.partial.replace(rows);
                state.partial_next = next;
                state.partial_ready = true;
                state.partial_notice =
                    Some("Fresh host checkpoint sample · maximum 32 rows · read-only".into());
            }
            Read::Sources(rows) => {
                self.catalog.replace(rows);
                state.sources_ready = true;
                self.model_notice = Some(
                    "Original host sources and catalog · metadata only · local roots private"
                        .into(),
                );
            }
            Read::Devices(rows) => {
                self.devices.replace(rows);
                state.devices_ready = true;
                self.device_notice = Some("Original host observations · read-only".into());
            }
            Read::Profiles(page) => {
                self.profiles.replace(profiles::inventory_rows(&page));
                state.profile_next = page.next;
                state.profile_active = Some(page.active);
                state.profiles_ready = true;
                self.profile_notice =
                    Some("Fresh host named-profile page · maximum 32 rows".into());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control_host::{Document, work::DiscoveryResult};
    use zerogravity::{
        client::adapter::{AcquisitionProvider, AcquisitionRequest, CatalogEntry, SourceInventory},
        discovery::{Entry, File, Page, Repository},
    };

    #[test]
    fn discover_prefill_uses_the_exact_unheld_visible_selection() {
        // No configuration, inventory or provider I/O: project host observations
        // directly, with a control view that is never queried by this test.
        let service = zerogravity::Service::embedded_blocking().unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let control = Attached {
            client: service.client().restricted(Default::default()).into(),
            handle: runtime.handle().clone(),
        };
        let mut library = Library::attached(Document::test_default().target, control);
        library.shelf = Shelf::Catalog;
        let target = "host-catalog-target";
        let mut rows = discovery::inventory_rows(
            SourceInventory {
                sources: vec![],
                curated: Default::default(),
                catalog: vec![CatalogEntry {
                    slug: target.into(),
                    task: "text".into(),
                    repository: Some("fixture/catalog-repository".into()),
                    source_layout: "host-layout".into(),
                    source_status: "verified-metadata-only".into(),
                    execution_status: "NOT IMPLEMENTED".into(),
                    payload_hold: false,
                    note: String::new(),
                }],
            },
            false,
        );
        rows[0].title = "not-the-catalog-target".into();
        library.publish_attached(Read::Sources(rows));
        library.catalog.set_query("CATALOG-target".into());
        let root_selection = library.catalog.selected.clone();
        assert_eq!(
            library.acquisition_seed(),
            Some(AcquisitionRequest::Catalog {
                target: target.into()
            })
        );

        let revision = "Ab".repeat(20);
        let path = "nested/权重/model.safetensors";
        let mut repository = Repository {
            locator: format!("hf:fixture/files@{revision}"),
            files: ["LICENSE", path]
                .into_iter()
                .map(|path| File {
                    path: path.into(),
                    bytes: None,
                    role: "metadata".into(),
                })
                .collect(),
            payload_hold: false,
            curated: None,
        };
        library.show_discovery(DiscoveryResult::Repository {
            result: repository.clone(),
        });
        // Select the second actual file, not the initially selected LICENSE row.
        library.rows_mut(Kind::Models).move_selection(1);
        assert!(
            library
                .rows(Kind::Models)
                .selected()
                .unwrap()
                .key
                .can_seed_acquisition()
        );
        assert_eq!(
            library.acquisition_seed(),
            Some(AcquisitionRequest::Files {
                provider: AcquisitionProvider::HuggingFace,
                repository: "fixture/files".into(),
                revision,
                paths: vec![path.into()],
                subfolder: None,
            })
        );

        repository.payload_hold = true;
        library.show_discovery(DiscoveryResult::Repository { result: repository });
        library.rows_mut(Kind::Models).move_selection(1);
        assert!(
            !library
                .rows(Kind::Models)
                .selected()
                .unwrap()
                .key
                .can_seed_acquisition()
        );
        assert_eq!(library.acquisition_seed(), None);

        library.show_discovery(DiscoveryResult::Page {
            source: "host-hf".into(),
            query: String::new(),
            page: 0,
            cursor: None,
            online: false,
            result: Page {
                entries: vec![Entry {
                    name: target.into(),
                    locator: "hf:fixture/loose".into(),
                    search: None,
                    curated: None,
                    payload_hold: false,
                    bytes: None,
                }],
                more: false,
                next_cursor: None,
            },
        });
        assert!(
            !library
                .rows(Kind::Models)
                .selected()
                .unwrap()
                .key
                .can_seed_acquisition()
        );
        assert_eq!(library.acquisition_seed(), None);
        // A cold refresh on shelf reentry keeps the root's filter/selection,
        // never a child query or an actionable stale row.
        library.catalog.set_query("model.safetensors".into());
        library.clear_attached(Kind::Models, Some(Shelf::Catalog));
        assert_eq!(library.catalog.query(), "CATALOG-target");
        assert_eq!(library.catalog.selected, root_selection);
        assert!(library.catalog.selected().is_none());
        assert!(!library.pop_discovery());
        drop(library);
        service.shutdown_blocking().unwrap();
    }
}
