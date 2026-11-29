//! Portable cold observations through the original cache and device owners.
use super::{AdapterClient, MAX_MANAGEMENT_PAGE, Result, SourceEntry, SourceKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SourceInventory {
    pub sources: Vec<DiscoverySource>,
    pub curated: BTreeMap<String, Vec<SourceEntry>>,
    /// Original family intent, independent of cache presence or execution support.
    pub catalog: Vec<CatalogEntry>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DiscoverySource {
    pub name: String,
    pub kind: SourceKind,
    pub enabled: bool,
    pub configured: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CatalogEntry {
    pub slug: String,
    pub task: String,
    pub repository: Option<String>,
    pub source_layout: String,
    pub source_status: String,
    pub execution_status: String,
    pub payload_hold: bool,
    pub note: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CachePage {
    pub entries: Vec<CacheEntry>,
    /// Exclusive digest cursor. Pages are fresh observations, not a reservation.
    pub next: Option<String>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CacheEntry {
    pub digest: String,
    pub provider: String,
    pub repository: String,
    pub revision: String,
    pub files: usize,
    pub bytes: u64,
    pub payload_verified: bool,
    pub has_weights: bool,
    pub source_layout: CacheSourceLayout,
    /// Host-build candidate only; actual loading revalidates source and policy.
    pub route: String,
    pub route_refusal: Option<String>,
    pub route_refusal_code: Option<String>,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CacheSourceLayout {
    pub weights: usize,
    pub gguf: usize,
    pub safetensors: usize,
    pub configs: usize,
    pub tokenizers: usize,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DeviceInventory {
    pub observed_unix_ms: u64,
    pub devices: Vec<DeviceObservation>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DeviceObservation {
    pub id: String,
    pub class: String,
    pub vendor: String,
    pub backends: Vec<String>,
    pub ceiling: Option<u64>,
    pub available: Option<u64>,
    pub provenance: String,
    pub exclusion: Option<String>,
}

impl AdapterClient {
    pub(super) fn source_inventory_available(&self) -> bool {
        self.grants.observe && self.grants.manage_sources && self.management.configuration.is_some()
    }

    pub(super) fn source_inventory(&self) -> Result<SourceInventory> {
        self.require(self.grants.manage_sources)?;
        self.client
            .shared
            .require_open()
            .map_err(|error| self.error(error, None))?;
        let target = self.management.configuration.clone().ok_or_else(|| {
            self.invalid_management("host has not configured a management document")
        })?;
        let snapshot = crate::client::SourceSnapshot::read(target)
            .map_err(|error| self.error(error.into(), None))?;
        if snapshot.entries().len() > MAX_MANAGEMENT_PAGE
            || crate::targets::MODEL_TARGETS.len() > MAX_MANAGEMENT_PAGE
        {
            return Err(self.invalid_management("source inventory exceeds its entry limit"));
        }
        let mut sources = Vec::with_capacity(snapshot.entries().len());
        let mut curated = BTreeMap::new();
        for source in snapshot.entries() {
            let entries = crate::discovery::curated(source);
            if entries.len() > MAX_MANAGEMENT_PAGE {
                return Err(self.invalid_management("curated source exceeds its entry limit"));
            }
            curated.insert(
                source.name.clone(),
                entries
                    .into_iter()
                    .map(|entry| SourceEntry {
                        name: entry.name,
                        locator: (source.kind != crate::discovery::Kind::Local)
                            .then_some(entry.locator),
                        curated: entry.curated,
                        payload_hold: entry.payload_hold,
                        bytes: entry.bytes,
                    })
                    .collect(),
            );
            sources.push(DiscoverySource {
                name: source.name.clone(),
                kind: match source.kind {
                    crate::discovery::Kind::HuggingFace => SourceKind::HuggingFace,
                    crate::discovery::Kind::Github => SourceKind::Github,
                    crate::discovery::Kind::Local => SourceKind::Local,
                },
                enabled: source.enabled,
                configured: source.scope.is_some(),
            });
        }
        let catalog = crate::targets::MODEL_TARGETS
            .iter()
            .map(|target| CatalogEntry {
                slug: target.slug.into(),
                task: target.task.label().into(),
                repository: target.repository.map(Into::into),
                source_layout: target.source_layout.label().into(),
                source_status: target.source_status.label().into(),
                execution_status: target.execution_status.label().into(),
                payload_hold: target.payload_hold,
                note: target.note.into(),
            })
            .collect();
        self.bounded_management(SourceInventory {
            sources,
            curated,
            catalog,
        })
    }

    pub(super) fn cache_inventory_available(&self) -> bool {
        cfg!(all(feature = "cache", target_os = "linux"))
            && self.grants.observe
            && self.grants.maintain_cache
            && self
                .management
                .cache_root
                .as_ref()
                .is_some_and(|root| root.is_absolute())
    }

    pub(super) fn cache_inventory(&self, after: Option<String>, limit: usize) -> Result<CachePage> {
        self.require(self.grants.maintain_cache)?;
        if !(1..=MAX_MANAGEMENT_PAGE).contains(&limit) {
            return Err(self.invalid_management("cache page limit must be between 1 and 64"));
        }
        if after
            .as_ref()
            .is_some_and(|digest| !crate::run_policy::SourceSelector::is_snapshot_digest(digest))
        {
            return Err(
                self.invalid_management("cache page cursor requires an exact SHA256 digest")
            );
        }
        let root =
            self.management.cache_root.as_ref().ok_or_else(|| {
                self.invalid_management("host has not configured a management cache")
            })?;
        if !root.is_absolute() {
            return Err(self.invalid_management("explicit cache root must be absolute"));
        }
        #[cfg(all(feature = "cache", target_os = "linux"))]
        {
            // Preserve the original total snapshot/metadata bounds and absence semantics.
            let mut rows = self
                .client
                .runtime()
                .control()
                .cached_models(root)
                .map_err(|error| self.error(error.into(), None))?;
            rows.sort_by(|left, right| left.snapshot.cmp(&right.snapshot));
            let mut rows = rows.into_iter().filter(|row| {
                after
                    .as_ref()
                    .is_none_or(|after| row.snapshot.as_str() > after.as_str())
            });
            let entries: Vec<_> = rows.by_ref().take(limit).map(CacheEntry::from).collect();
            let next = rows
                .next()
                .and_then(|_| entries.last().map(|row| row.digest.clone()));
            self.bounded_management(CachePage { entries, next })
        }
        #[cfg(not(all(feature = "cache", target_os = "linux")))]
        {
            let _ = root;
            Err(self.error(
                crate::runtime::text::ServiceError::new(
                    400,
                    "cache_not_compiled",
                    "cache inventory is not compiled",
                )
                .into(),
                None,
            ))
        }
    }

    pub(super) fn device_inventory(&self) -> Result<DeviceInventory> {
        let inventory = self
            .client
            .runtime()
            .control()
            .devices()
            .map_err(|error| self.error(error.into(), None))?;
        if inventory.devices.len() > MAX_MANAGEMENT_PAGE {
            return Err(self.invalid_management("device inventory exceeds its entry limit"));
        }
        let observed_unix_ms = u64::try_from(inventory.observed_unix_ms).map_err(|_| {
            self.invalid_management("device observation time exceeds its integer range")
        })?;
        self.bounded_management(DeviceInventory {
            observed_unix_ms,
            devices: inventory
                .devices
                .into_iter()
                .map(|row| DeviceObservation {
                    id: row.id,
                    class: row.class,
                    vendor: row.vendor,
                    backends: row.backends,
                    ceiling: row.ceiling,
                    available: row.available,
                    provenance: row.provenance,
                    exclusion: row.exclusion,
                })
                .collect(),
        })
    }
}

#[cfg(all(feature = "cache", target_os = "linux"))]
fn remote(provider: &str) -> bool {
    matches!(
        provider,
        "huggingface"
            | "huggingface-bundle"
            | "github"
            | "github-bundle"
            | "modelscope"
            | "local-hf-cache"
    )
}
#[cfg(all(feature = "cache", target_os = "linux"))]
fn label(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 240
        && !matches!(value, "." | "..")
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
}
#[cfg(all(feature = "cache", target_os = "linux"))]
impl From<crate::control::CachedModelSummary> for CacheEntry {
    fn from(row: crate::control::CachedModelSummary) -> Self {
        use crate::loading::CachedRoute;
        let (route, route_refusal_code, route_refusal) =
            match crate::loading::cached_route(&row.snapshot, row.source_layout) {
                #[cfg(feature = "model-qwen35")]
                CachedRoute::OriginalQwen { .. } => ("Original Qwen · GPU candidate", None, None),
                CachedRoute::Gguf => ("GGUF · CPU candidate", None, None),
                CachedRoute::Refused { code, reason } => (
                    "No canonical execution route",
                    Some(code.into()),
                    Some(reason.into()),
                ),
            };
        let repository = if remote(&row.provider)
            && row.repository.len() <= 512
            && row
                .repository
                .split_once('/')
                .is_some_and(|(owner, name)| label(owner) && label(name))
        {
            row.repository
        } else {
            "Repository not exposed".into()
        };
        let revision = if remote(&row.provider) && label(&row.revision) {
            row.revision
        } else {
            "Revision not exposed".into()
        };
        let provider = if remote(&row.provider) || row.provider == "local" {
            row.provider
        } else {
            "Provider not exposed".into()
        };
        Self {
            digest: row.snapshot,
            provider,
            repository,
            revision,
            files: row.files,
            bytes: row.bytes,
            payload_verified: row.payload_verified,
            has_weights: row.has_weights,
            source_layout: CacheSourceLayout {
                weights: row.source_layout.weights,
                gguf: row.source_layout.gguf,
                safetensors: row.source_layout.safetensors,
                configs: row.source_layout.configs,
                tokenizers: row.source_layout.tokenizers,
            },
            route: route.into(),
            route_refusal,
            route_refusal_code,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::client::adapter::{Grants, ManagementContext, Query, QueryResult};
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    fn root() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "zg-native-inventory-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ))
    }
    fn capabilities(adapter: &AdapterClient) -> super::super::Capabilities {
        let QueryResult::Capabilities(value) = adapter.query(Query::Capabilities).unwrap() else {
            panic!("capabilities result")
        };
        value
    }

    #[test]
    fn source_inventory_requires_grants_and_fixed_document_without_creating_owners() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let root = root();
        let context = ManagementContext {
            configuration: Some(
                crate::client::ConfigurationTarget::new(root.join("config.yaml"), true).unwrap(),
            ),
            cache_root: None,
        };
        for grants in [
            Grants::default(),
            Grants {
                observe: true,
                ..Default::default()
            },
            Grants {
                manage_sources: true,
                ..Default::default()
            },
        ] {
            let adapter = client.restricted(grants).with_management(context.clone());
            assert!(!capabilities(&adapter).source_inventory);
            assert_eq!(
                adapter.query(Query::SourceInventory {}).unwrap_err().status,
                403
            );
        }
        let grants = Grants {
            observe: true,
            manage_sources: true,
            online_sources: true,
            ..Default::default()
        };
        let missing = client.restricted(grants);
        assert!(!capabilities(&missing).source_inventory);
        assert!(!capabilities(&missing).source_browse_online);
        assert!(capabilities(&missing).management_commands.is_empty());
        assert!(missing.query(Query::SourceInventory {}).is_err());
        let adapter = client.restricted(grants).with_management(context);
        let caps = capabilities(&adapter);
        assert!(caps.source_inventory);
        assert_eq!(
            caps.source_browse_online,
            cfg!(all(feature = "acquisition", target_os = "linux"))
        );
        for _ in 0..2 {
            let QueryResult::SourceInventory(inventory) =
                adapter.query(Query::SourceInventory {}).unwrap()
            else {
                panic!("source inventory result")
            };
            assert_eq!(inventory.sources.len(), crate::discovery::defaults().len());
            assert!(inventory.sources.iter().all(|source| !source.configured));
        }
        assert!(!root.exists());
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        assert_eq!(client.runtime().status().loaded_models, 0);
        service.shutdown_blocking().unwrap();
        assert!(adapter.query(Query::SourceInventory {}).is_err());
    }

    #[test]
    fn source_inventory_preserves_original_intent_without_private_scopes_or_local_io() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let root = root();
        std::fs::create_dir(&root).unwrap();
        let path = root.join("config.yaml");
        std::fs::write(&path, crate::configuration::INITIAL).unwrap();
        let sources = vec![
            crate::discovery::Source {
                name: "private-local".into(),
                kind: crate::discovery::Kind::Local,
                scope: Some(root.join("secret-unread-folder").to_string_lossy().into()),
                enabled: true,
            },
            crate::discovery::Source {
                name: "qwen".into(),
                kind: crate::discovery::Kind::HuggingFace,
                scope: Some("Qwen".into()),
                enabled: true,
            },
            crate::discovery::Source {
                name: "disabled".into(),
                kind: crate::discovery::Kind::Github,
                scope: Some("owner/repository".into()),
                enabled: false,
            },
        ];
        crate::discovery::replace(
            &crate::configuration::ConfigFile::open(path.clone()).unwrap(),
            &sources,
        )
        .unwrap();
        let context = ManagementContext {
            configuration: Some(crate::client::ConfigurationTarget::new(path, false).unwrap()),
            cache_root: None,
        };
        let mut expected = None;
        for private_details in [false, true] {
            let adapter = client
                .restricted(Grants {
                    observe: true,
                    manage_sources: true,
                    private_details,
                    ..Default::default()
                })
                .with_management(context.clone());
            let result = adapter.query(Query::SourceInventory {}).unwrap();
            let encoded = serde_json::to_value(&result).unwrap();
            if let Some(expected) = &expected {
                assert_eq!(&encoded, expected);
            }
            expected = Some(encoded);
            let QueryResult::SourceInventory(inventory) = result else {
                panic!("source inventory result")
            };
            let text = serde_json::to_string(&inventory).unwrap();
            assert!(!text.contains("secret-unread-folder"));
            assert!(!text.contains("\"scope\""));
            assert!(!text.contains("\"recipe\""));
            assert!(inventory.sources.iter().all(|source| source.configured));
            assert!(inventory.curated["private-local"].is_empty());
            assert!(inventory.curated["disabled"].is_empty());
            let original = crate::discovery::curated(&sources[1]);
            let curated = &inventory.curated["qwen"];
            assert_eq!(curated.len(), original.len());
            for (row, original) in curated.iter().zip(original) {
                assert_eq!(row.name, original.name);
                assert_eq!(row.locator.as_deref(), Some(original.locator.as_str()));
                assert_eq!(row.curated, original.curated);
                assert_eq!(row.payload_hold, original.payload_hold);
                assert_eq!(row.bytes, original.bytes);
            }
            assert_eq!(inventory.catalog.len(), crate::targets::MODEL_TARGETS.len());
            for (row, original) in inventory.catalog.iter().zip(crate::targets::MODEL_TARGETS) {
                assert_eq!(row.slug, original.slug);
                assert_eq!(row.task, original.task.label());
                assert_eq!(row.repository.as_deref(), original.repository);
                assert_eq!(row.source_layout, original.source_layout.label());
                assert_eq!(row.source_status, original.source_status.label());
                assert_eq!(row.execution_status, original.execution_status.label());
                assert_eq!(row.payload_hold, original.payload_hold);
                assert_eq!(row.note, original.note);
            }
        }
        assert!(!root.join("secret-unread-folder").exists());
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        assert_eq!(client.runtime().status().loaded_models, 0);
        service.shutdown_blocking().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn source_inventory_refuses_excess_entries_and_bounded_metadata() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let root = root();
        std::fs::create_dir(&root).unwrap();
        let path = root.join("config.yaml");
        std::fs::write(&path, crate::configuration::INITIAL).unwrap();
        let sources: Vec<_> = (0..=MAX_MANAGEMENT_PAGE)
            .map(|index| crate::discovery::Source {
                name: format!("source-{index}"),
                kind: crate::discovery::Kind::Local,
                scope: None,
                enabled: true,
            })
            .collect();
        crate::discovery::replace(
            &crate::configuration::ConfigFile::open(path.clone()).unwrap(),
            &sources,
        )
        .unwrap();
        let adapter = client
            .restricted(Grants {
                observe: true,
                manage_sources: true,
                ..Default::default()
            })
            .with_management(ManagementContext {
                configuration: Some(crate::client::ConfigurationTarget::new(path, false).unwrap()),
                cache_root: None,
            });
        assert!(adapter.query(Query::SourceInventory {}).is_err());
        assert!(
            adapter
                .bounded_management(SourceInventory {
                    sources: vec![],
                    curated: BTreeMap::new(),
                    catalog: vec![CatalogEntry {
                        slug: "bounded".into(),
                        task: "text".into(),
                        repository: None,
                        source_layout: "unknown".into(),
                        source_status: "unverified".into(),
                        execution_status: "NOT IMPLEMENTED".into(),
                        payload_hold: true,
                        note: "x".repeat(super::super::MAX_MANAGEMENT_METADATA_BYTES),
                    }],
                })
                .is_err()
        );
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        service.shutdown_blocking().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(all(feature = "native", target_os = "linux"))]
    #[test]
    fn portable_source_inventory_preserves_metadata_without_execution_features() {
        let original = QueryResult::SourceInventory(SourceInventory {
            sources: vec![DiscoverySource {
                name: "local".into(),
                kind: SourceKind::Local,
                enabled: true,
                configured: true,
            }],
            curated: BTreeMap::from([(
                "local".into(),
                vec![SourceEntry {
                    name: "model.gguf".into(),
                    locator: None,
                    curated: None,
                    payload_hold: true,
                    bytes: Some(u64::MAX),
                }],
            )]),
            catalog: vec![],
        });
        let encoded = crate::wire::encode(&original).unwrap();
        assert_eq!(
            encoded["value"]["curated"]["local"][0]["bytes"],
            u64::MAX.to_string()
        );
        let restored: QueryResult = crate::wire::decode_response(encoded).unwrap();
        assert_eq!(
            serde_json::to_value(restored).unwrap(),
            serde_json::to_value(original).unwrap()
        );
    }

    #[test]
    fn inventories_require_original_grants_and_host_cache_context_before_io() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let root = root();
        let context = ManagementContext {
            configuration: None,
            cache_root: Some(root.clone()),
        };
        let no_grants = client
            .restricted(Grants::default())
            .with_management(context.clone());
        assert!(!capabilities(&no_grants).cache_inventory);
        assert!(!capabilities(&no_grants).device_inventory);
        assert_eq!(
            no_grants
                .query(Query::DeviceInventory {})
                .unwrap_err()
                .status,
            403
        );
        let observed = client
            .restricted(Grants {
                observe: true,
                ..Default::default()
            })
            .with_management(context);
        assert!(capabilities(&observed).device_inventory);
        assert!(!capabilities(&observed).cache_inventory);
        assert_eq!(
            observed
                .query(Query::CacheInventory {
                    after: None,
                    limit: 1
                })
                .unwrap_err()
                .status,
            403
        );
        let grants = Grants {
            observe: true,
            maintain_cache: true,
            ..Default::default()
        };
        let missing = client.restricted(grants);
        assert!(!capabilities(&missing).cache_inventory);
        assert!(
            missing
                .query(Query::CacheInventory {
                    after: None,
                    limit: 1
                })
                .is_err()
        );
        let relative = client
            .restricted(grants)
            .with_management(ManagementContext {
                configuration: None,
                cache_root: Some("relative-cache".into()),
            });
        assert!(!capabilities(&relative).cache_inventory);
        assert!(
            relative
                .query(Query::CacheInventory {
                    after: None,
                    limit: 1
                })
                .is_err()
        );
        assert!(!root.exists());
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        assert_eq!(client.runtime().status().loaded_models, 0);
        service.shutdown_blocking().unwrap();
        assert!(observed.query(Query::DeviceInventory {}).is_err());
    }

    #[cfg(all(feature = "cache", target_os = "linux"))]
    #[test]
    fn cache_inventory_pages_exact_host_metadata_without_payload_holds_or_path_disclosure() {
        use crate::cache::{
            CacheOptions, CacheStore, FileRole, Manifest, ManifestEntry, ManifestSource,
            TransferAdmission,
        };
        use crate::resource_arbiter::{PhysicalDeviceKey, ResourceArbiter, ResourceOwner};
        use sha2::{Digest, Sha256};
        use std::{
            os::unix::fs::DirBuilderExt,
            sync::{Arc, atomic::AtomicBool},
        };
        let root = root();
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let cache = root.join("host-cache");
        let store =
            CacheStore::open(CacheOptions::new(Some(cache.clone()), 8 * 1024 * 1024)).unwrap();
        let arbiter = ResourceArbiter::new();
        let resource = PhysicalDeviceKey::new("test-host", "native-inventory").unwrap();
        arbiter
            .register(resource.clone(), 128 * 1024 * 1024)
            .unwrap();
        let admission = TransferAdmission {
            arbiter,
            resource,
            owner: ResourceOwner::new("fixture", "native-inventory").unwrap(),
        };
        let bytes = b"abc";
        let mut expected = Vec::new();
        for (provider, repository, revision) in [
            ("local", "/private/model.gguf", "/private/revision"),
            ("huggingface", "org/model", "revision"),
            ("private-provider", "/secret/source", "/secret/revision"),
        ] {
            let manifest = Manifest::new(
                ManifestSource::new(provider, repository, revision).unwrap(),
                vec![
                    ManifestEntry::new(
                        "config.json",
                        format!("{:x}", Sha256::digest(bytes)),
                        bytes.len() as u64,
                        FileRole::Config,
                    )
                    .unwrap(),
                ],
                &Default::default(),
            )
            .unwrap();
            expected.push(manifest.digest().unwrap());
            let mut transaction = store
                .begin(manifest, &admission, Arc::new(AtomicBool::new(false)))
                .unwrap();
            transaction
                .import_object("config.json", &mut bytes.as_slice())
                .unwrap();
            transaction.commit(None).unwrap();
        }
        expected.sort();
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let grants = Grants {
            observe: true,
            maintain_cache: true,
            private_details: true,
            ..Default::default()
        };
        let adapter = client
            .restricted(grants)
            .with_management(ManagementContext {
                configuration: None,
                cache_root: Some(cache),
            });
        assert!(capabilities(&adapter).cache_inventory);
        let mut actual = Vec::new();
        let mut after = None;
        loop {
            let QueryResult::CacheInventory(page) = adapter
                .query(Query::CacheInventory { after, limit: 1 })
                .unwrap()
            else {
                panic!("cache inventory result")
            };
            assert_eq!(page.entries.len(), 1);
            let row = &page.entries[0];
            actual.push(row.digest.clone());
            assert!(!row.payload_verified && !row.has_weights);
            assert_eq!((row.bytes, row.files, row.source_layout.configs), (3, 1, 1));
            assert!(row.route_refusal.is_some() && row.route_refusal_code.is_some());
            if row.provider == "huggingface" {
                assert_eq!(row.repository, "org/model");
                assert_eq!(row.revision, "revision");
            } else {
                assert_eq!(row.repository, "Repository not exposed");
                assert_eq!(row.revision, "Revision not exposed");
            }
            assert!(!serde_json::to_string(&page).unwrap().contains("/private"));
            assert!(!serde_json::to_string(&page).unwrap().contains("/secret"));
            after = page.next;
            if after.is_none() {
                break;
            }
        }
        assert_eq!(actual, expected);
        for (after, limit) in [(Some("../path".into()), 1), (None, 0), (None, 65)] {
            assert!(
                adapter
                    .query(Query::CacheInventory { after, limit })
                    .is_err()
            );
        }
        let absent = root.join("other-cache");
        let other = client
            .restricted(grants)
            .with_management(ManagementContext {
                configuration: None,
                cache_root: Some(absent.clone()),
            });
        let QueryResult::CacheInventory(page) = other
            .query(Query::CacheInventory {
                after: None,
                limit: 64,
            })
            .unwrap()
        else {
            panic!("cache inventory result")
        };
        assert!(page.entries.is_empty() && page.next.is_none());
        assert!(!absent.exists());
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        assert_eq!(client.runtime().status().loaded_models, 0);
        service.shutdown_blocking().unwrap();
        assert!(
            adapter
                .query(Query::CacheInventory {
                    after: None,
                    limit: 1
                })
                .is_err()
        );
        drop(store);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(all(feature = "native", target_os = "linux"))]
    #[test]
    fn portable_device_observations_preserve_exact_wide_wire_values_without_execution_features() {
        let original = QueryResult::DeviceInventory(DeviceInventory {
            observed_unix_ms: u64::MAX,
            devices: vec![DeviceObservation {
                id: "cpu:0".into(),
                class: "host-memory".into(),
                vendor: "cpu".into(),
                backends: vec![],
                ceiling: Some(u64::MAX),
                available: None,
                provenance: "observation".into(),
                exclusion: Some("unknown capacity".into()),
            }],
        });
        let encoded = crate::wire::encode(&original).unwrap();
        assert_eq!(encoded["value"]["observed_unix_ms"], u64::MAX.to_string());
        assert_eq!(
            encoded["value"]["devices"][0]["ceiling"],
            u64::MAX.to_string()
        );
        let restored: QueryResult = crate::wire::decode_response(encoded).unwrap();
        assert_eq!(
            serde_json::to_value(restored).unwrap(),
            serde_json::to_value(original).unwrap()
        );
    }
}
