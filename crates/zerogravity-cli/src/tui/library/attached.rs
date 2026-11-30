//! Bounded portable cold observations projected into the existing rows.
mod discovery;
use super::{Key, Kind, Library, Observation, Reader, Row, Shelf, Target, format};
use crate::control_host::attached::Attached;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use zerogravity::{
    Error, Result,
    client::adapter::{Query, QueryResult},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ReadKey {
    service: u64,
    kind: Kind,
    shelf: Shelf,
    after: Option<String>,
    revision: u64,
}
pub(super) struct State {
    control: Attached,
    revision: u64,
    after: Option<String>,
    next: Option<String>,
    pub models_ready: bool,
    devices_ready: bool,
    sources_ready: bool,
    pub refused: Vec<String>,
}
impl State {
    pub fn matches(&self, key: &ReadKey, shelf: Shelf) -> bool {
        key.service == self.control.client.service_id()
            && key.revision == self.revision
            && (key.kind != Kind::Models
                || (key.shelf == shelf && (shelf != Shelf::Cached || key.after == self.after)))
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
                    Shelf::Partial => false,
                },
                Kind::Devices => caps.is_some_and(|caps| caps.device_inventory),
                _ => false,
            }
    }
}
pub(super) enum Read {
    Cache {
        rows: Vec<Row>,
        next: Option<String>,
        refused: Vec<String>,
    },
    Sources(Vec<Row>),
    Devices(Vec<Row>),
}
impl Reader {
    fn attached(state: &State, kind: Kind, shelf: Shelf, target: Target) -> Result<Self> {
        let key = ReadKey {
            service: state.control.client.service_id(),
            kind,
            shelf,
            after: (kind == Kind::Models && shelf == Shelf::Cached)
                .then(|| state.after.clone())
                .flatten(),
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
            target,
            thread: Some(thread),
            key: Some(key),
            cancel: Some(cancel),
        })
    }
}
async fn read(control: &Attached, key: &ReadKey) -> Result<Read> {
    let query = match (key.kind, key.shelf) {
        (Kind::Models, Shelf::Cached) => Query::CacheInventory {
            after: key.after.clone(),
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
            models_ready: false,
            devices_ready: false,
            sources_ready: false,
            refused: Vec::new(),
        });
        library
    }
    pub fn remote_revision(&self) -> u64 {
        self.remote.as_ref().map_or(0, |state| state.revision)
    }
    pub(super) fn discovery_changed(&mut self) {
        if let Some(state) = &mut self.remote {
            state.revision = state.revision.wrapping_add(1);
            self.detail = None;
            self.model_notice = Some("Original host metadata · read-only · Back returns to Sources without online replay".into());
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
                Shelf::Partial => false,
            },
            Kind::Devices => state.devices_ready,
            _ => false,
        })
    }
    pub fn remote_page(&self) -> (bool, bool) {
        if self.shelf != Shelf::Cached {
            return (false, false);
        }
        self.remote.as_ref().map_or((false, false), |state| {
            (
                state.after.is_some(),
                state.models_ready && state.next.is_some(),
            )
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
    fn clear_attached(&mut self, kind: Kind) {
        if let Some(state) = &mut self.remote {
            match kind {
                Kind::Models => {
                    state.models_ready = false;
                    state.next = None;
                    state.refused.clear();
                    state.sources_ready = false;
                    self.cached.invalidate();
                    self.catalog.invalidate();
                    self.discovery_source = None;
                    self.discovery_query.clear();
                    self.discovery_page = 0;
                    self.discovery_cursor = None;
                    self.discovery_next = None;
                    self.discovery_more = false;
                    self.discovery_online = false;
                    self.discovery_repository = None;
                }
                Kind::Devices => {
                    state.devices_ready = false;
                    self.devices.invalidate();
                }
                _ => {}
            }
            self.detail = None;
        }
    }
    pub fn invalidate_attached(&mut self, kind: Kind, reset: bool) {
        let Some(state) = &mut self.remote else {
            return;
        };
        state.revision = state.revision.wrapping_add(1);
        if reset && kind == Kind::Models {
            state.after = None;
        }
        if let Some(reader) = &self.reader {
            reader.cancel();
        }
        self.pending = None;
        self.clear_attached(kind);
    }
    pub fn request_attached(&mut self, kind: Kind, reset: bool) {
        self.invalidate_attached(kind, reset);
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
        match Reader::attached(state, kind, self.shelf, self.editor.clone()) {
            Ok(reader) => self.reader = Some(reader),
            Err(_) => self.fail_attached(kind),
        }
    }
    pub fn page_attached(&mut self, next: bool) {
        if self.shelf != Shelf::Cached {
            return;
        }
        let Some(state) = &mut self.remote else {
            return;
        };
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
        self.clear_attached(kind);
        let notice = Some("Original host inventory unavailable; refresh to observe again.".into());
        match kind {
            Kind::Models => self.model_notice = notice,
            Kind::Devices => self.device_notice = notice,
            _ => {}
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
        }
    }
}
