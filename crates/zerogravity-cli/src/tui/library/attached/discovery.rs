//! Initial host-only DTO projection. Browse and repository rows stay shared.
use super::{Key, Row};
use zerogravity::client::adapter::{SourceInventory, SourceKind};

pub(super) fn inventory_rows(inventory: SourceInventory, edit_sources: bool) -> Vec<Row> {
    let mut rows = Vec::with_capacity(
        inventory.sources.len() + inventory.catalog.len() + usize::from(edit_sources),
    );
    for source in inventory.sources {
        let kind = zerogravity::discovery::Kind::from(source.kind);
        rows.push(Row {
            key: if source.enabled
                && (source.configured || !matches!(source.kind, SourceKind::Local))
            {
                Key::Source {
                    name: source.name.clone(),
                    kind,
                }
            } else {
                Key::DiscoveryObservation(rows.len())
            },
            title: source.name,
            annotation: Some(format!(
                "{}{}",
                kind.label(),
                if !source.enabled {
                    " · disabled"
                } else if matches!(source.kind, SourceKind::Local) && !source.configured {
                    " · not configured"
                } else {
                    ""
                }
            )),
            details: vec![
                format!(
                    "Enabled: {} · configured scope: {}",
                    source.enabled, source.configured
                ),
                if matches!(source.kind, SourceKind::Local) {
                    "Host-local metadata only · roots and selectors remain private".into()
                } else {
                    "Open recommendations; online repository search is explicit".into()
                },
                "Browsing does not change the configuration or grant execution".into(),
            ],
            technical: vec![],
        });
    }
    for target in inventory.catalog {
        // Only explicit host catalog metadata supplies a target seed. Retain
        // the exact held target identity without making it seedable; placeholders
        // without a repository remain read-only observations.
        let key = target
            .repository
            .as_ref()
            .map(|repository| Key::Repository {
                locator: format!("hf:{repository}"),
                target: Some(target.slug.clone()),
                held: target.payload_hold,
            })
            .unwrap_or(Key::DiscoveryObservation(rows.len()));
        let mut details = vec![
            format!("Catalog target: {}", target.slug),
            format!("Task: {}", target.task),
            format!("Source layout: {}", target.source_layout),
            format!("Source status: {}", target.source_status),
            format!("Execution status: {}", target.execution_status),
            target.note,
            if target.payload_hold {
                "Payload hold · metadata inspection only".into()
            } else if key.can_seed_acquisition() {
                "Catalog intent only · host validates recipe for an acquisition draft".into()
            } else {
                "Catalog intent only · no recipe, payload verification or execution grant".into()
            },
            "Catalog metadata is not payload verification or an acquisition permit".into(),
        ];
        if let Some(repository) = target.repository {
            if let Some((publisher, _)) = repository.split_once('/') {
                details.insert(0, format!("Publisher: {publisher}"));
            }
            details.insert(0, format!("Repository: {repository}"));
        }
        rows.push(Row {
            key,
            title: target.slug,
            annotation: Some(if target.payload_hold {
                "Host catalog · payload hold".into()
            } else {
                format!("Host catalog · {}", target.task)
            }),
            details,
            technical: vec!["Original host metadata; client build support is not inferred.".into()],
        });
    }
    if edit_sources {
        rows.push(super::super::source_manager(
            "Edit the host source list. Local roots stay hidden; nothing changes until you save.",
        ));
    }
    rows
}
