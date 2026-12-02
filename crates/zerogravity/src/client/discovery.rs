//! Typed source observations and edits over the existing discovery/configuration owners.
use super::{
    Client,
    settings::{ConfigurationSnapshot, ConfigurationTarget, check_cancel, require_target},
};
use crate::{
    Error,
    discovery::{self, Kind, Page, Source},
    service::{Operation, OperationKind, RetainedValue},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

#[derive(Clone, Debug)]
pub struct SourceSnapshot {
    configuration: ConfigurationSnapshot,
    entries: Vec<Source>,
}
impl SourceSnapshot {
    pub(crate) fn read(target: ConfigurationTarget) -> crate::Result<Self> {
        let configuration = ConfigurationSnapshot::read(target)?;
        let entries = discovery::sources(&configuration.document()?);
        discovery::validate(&entries)?;
        Ok(Self {
            configuration,
            entries,
        })
    }
    pub fn configuration(&self) -> &ConfigurationSnapshot {
        &self.configuration
    }
    pub fn entries(&self) -> &[Source] {
        &self.entries
    }
    pub(crate) fn accounted_bytes(&self) -> usize {
        self.configuration.accounted_bytes().saturating_add(
            self.entries.iter().fold(
                std::mem::size_of::<Self>().saturating_add(
                    self.entries
                        .capacity()
                        .saturating_sub(self.entries.len())
                        .saturating_mul(std::mem::size_of::<Source>()),
                ),
                |bytes, source| bytes.saturating_add(source_bytes(source)),
            ),
        )
    }
}
#[derive(Clone, Debug, Default)]
pub struct SourceQuery {
    pub source: String,
    /// Optional precondition on the named source, not a provider override.
    pub expected_kind: Option<Kind>,
    pub query: String,
    pub page: usize,
    pub cursor: Option<String>,
    pub online: bool,
    pub offline: bool,
}
#[derive(Clone, Debug)]
pub struct SourcePage {
    pub source: Source,
    pub query: SourceQuery,
    pub result: Page,
}
impl SourcePage {
    pub(crate) fn accounted_bytes(&self) -> usize {
        let query = self
            .query
            .source
            .capacity()
            .saturating_add(self.query.query.capacity())
            .saturating_add(self.query.cursor.as_ref().map_or(0, String::capacity));
        self.result.entries.iter().fold(
            std::mem::size_of::<Self>()
                .saturating_add(
                    self.result
                        .entries
                        .capacity()
                        .saturating_sub(self.result.entries.len())
                        .saturating_mul(std::mem::size_of::<discovery::Entry>()),
                )
                .saturating_add(source_bytes(&self.source))
                .saturating_add(query)
                .saturating_add(self.result.next_cursor.as_ref().map_or(0, String::capacity)),
            |bytes, entry| {
                bytes
                    .saturating_add(std::mem::size_of_val(entry))
                    .saturating_add(entry.name.capacity())
                    .saturating_add(entry.locator.capacity())
                    .saturating_add(entry.curated.as_ref().map_or(0, String::capacity))
                    .saturating_add(
                        entry
                            .search
                            .as_ref()
                            .map_or(0, discovery::SearchFacts::heap_bytes),
                    )
            },
        )
    }
}
impl SourceQuery {
    /// Shared synchronous reducer for native and presentation adapters. Discovery
    /// only observes; it never acquires bytes or grants execution eligibility.
    pub fn resolve(self, sources: &[Source], cancel: &AtomicBool) -> crate::Result<SourcePage> {
        discovery::validate(sources)?;
        if cancel.load(Ordering::Acquire) {
            return Err(Error::State("discovery canceled".into()));
        }
        let source = sources
            .iter()
            .find(|source| source.name == self.source && source.enabled)
            .cloned()
            .ok_or_else(|| Error::State("Discovery source changed or is disabled".into()))?;
        // Compare the observation to the very source we will dispatch. A
        // separate inventory check cannot close a race with a config edit.
        if self.expected_kind.is_some_and(|kind| kind != source.kind) {
            return Err(Error::State(
                "Discovery source provider changed; refresh before browsing".into(),
            ));
        }
        if self.cursor.is_some() && (!self.online || source.kind == Kind::Local) {
            return Err(Error::Malformed("unexpected discovery cursor".into()));
        }
        let result = if source.kind == Kind::Local {
            discovery::local(&source, &self.query, self.page, cancel)?
        } else if self.online {
            #[cfg(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))]
            {
                discovery::browse(
                    &source,
                    &self.query,
                    self.page,
                    self.cursor.as_deref(),
                    self.offline,
                    cancel,
                )?
            }
            #[cfg(not(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            )))]
            {
                return Err(Error::Unsupported(
                    "Remote discovery requires acquisition".into(),
                ));
            }
        } else {
            let query = self.query.to_lowercase();
            Page {
                entries: discovery::curated(&source)
                    .into_iter()
                    .filter(|entry| {
                        entry.name.to_lowercase().contains(&query)
                            || entry
                                .curated
                                .as_ref()
                                .is_some_and(|name| name.contains(&query))
                    })
                    .collect(),
                more: false,
                next_cursor: None,
            }
        };
        Ok(SourcePage {
            source,
            query: self,
            result,
        })
    }
}
#[derive(Clone)]
pub struct Sources {
    client: Client,
    target: ConfigurationTarget,
}
impl Sources {
    pub(crate) fn new(client: Client, target: ConfigurationTarget) -> Self {
        Self { client, target }
    }
    pub fn list(&self) -> Operation<SourceSnapshot> {
        let target = self.target.clone();
        self.client.shared.submit_recorded(
            OperationKind::Sources,
            move |_, cancel| {
                check_cancel(cancel)?;
                Ok(SourceSnapshot::read(target)?)
            },
            |value| RetainedValue::Sources(Arc::new(value.clone())),
        )
    }
    pub fn browse(&self, query: SourceQuery) -> Operation<SourcePage> {
        let target = self.target.clone();
        self.client.shared.submit_recorded(
            OperationKind::Browse,
            move |_, cancel| {
                check_cancel(cancel)?;
                let snapshot = SourceSnapshot::read(target)?;
                Ok(query.resolve(snapshot.entries(), cancel)?)
            },
            |value| RetainedValue::Browse(Arc::new(value.clone())),
        )
    }
    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub fn repository(&self, locator: String, offline: bool) -> Operation<discovery::Repository> {
        self.repository_with_transport(locator, offline, None)
    }
    #[cfg(all(
        feature = "acquisition",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    pub(crate) fn repository_with_transport(
        &self,
        locator: String,
        offline: bool,
        transport: Option<Arc<dyn crate::acquisition::http::HttpTransport>>,
    ) -> Operation<discovery::Repository> {
        self.client.shared.submit_recorded(
            OperationKind::Repository,
            move |_, cancel| {
                Ok(discovery::files_with_transport(
                    &locator,
                    offline,
                    transport.as_deref(),
                    cancel,
                )?)
            },
            |value| RetainedValue::Repository(Arc::new(value.clone())),
        )
    }
    /// Direct native configuration mutation. Restricted presentation adapters
    /// retain their existing local-root permission checks before dispatch.
    pub fn replace(
        &self,
        expected: SourceSnapshot,
        entries: Vec<Source>,
    ) -> Operation<SourceSnapshot> {
        let target = self.target.clone();
        self.client.shared.submit_recorded(
            OperationKind::Sources,
            move |_, cancel| {
                check_cancel(cancel)?;
                require_target(&target, expected.configuration())?;
                let file = discovery::replace_observed(expected.configuration().file(), &entries)?;
                Ok(SourceSnapshot {
                    configuration: ConfigurationSnapshot::from_file(target, file),
                    entries,
                })
            },
            |value| RetainedValue::Sources(Arc::new(value.clone())),
        )
    }
}
fn source_bytes(source: &Source) -> usize {
    std::mem::size_of::<Source>()
        .saturating_add(source.name.capacity())
        .saturating_add(source.scope.as_ref().map_or(0, String::capacity))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_source_queries_preserve_source_context_and_cancellation() {
        let source = Source {
            name: "qwen".into(),
            kind: Kind::HuggingFace,
            scope: Some("Qwen".into()),
            enabled: true,
        };
        let query = SourceQuery {
            source: "qwen".into(),
            query: "qwen".into(),
            ..Default::default()
        };
        let page = query
            .clone()
            .resolve(std::slice::from_ref(&source), &AtomicBool::new(false))
            .unwrap();
        assert_eq!(page.source, source);
        assert_eq!(page.query.query, query.query);
        assert!(!page.result.more);
        assert!(page.result.next_cursor.is_none());
        assert!(
            page.result
                .entries
                .iter()
                .all(|entry| entry.name.starts_with("Qwen/"))
        );
        assert!(
            query
                .resolve(std::slice::from_ref(&source), &AtomicBool::new(true))
                .is_err()
        );
        assert!(
            SourceQuery {
                source: "qwen".into(),
                cursor: Some("stale".into()),
                ..Default::default()
            }
            .resolve(&[source], &AtomicBool::new(false))
            .is_err()
        );
    }
}
