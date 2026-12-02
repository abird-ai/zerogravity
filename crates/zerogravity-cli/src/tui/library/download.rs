//! Repository-level actions use the original pinned file/recipe acquisition owners.
use super::Key;
#[cfg(any(
    all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
    all(any(target_os = "linux", target_os = "macos"), feature = "native")
))]
use super::Row;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::tui) enum DownloadFormat {
    Original,
    Gguf,
}

impl Key {
    /// An offered catalog target is not proof its host has an approved recipe.
    /// Never replace a user-specified branch or commit with a catalog revision.
    pub(in crate::tui) fn offered_catalog(&self) -> Option<&str> {
        let (slug, locator) = match self {
            Key::Target(slug) => (slug, None),
            Key::Repository {
                target: Some(slug),
                locator,
                held: false,
            } => (slug, Some(locator)),
            _ => return None,
        };
        let target = zerogravity::targets::find(slug)?;
        let repository = target.repository?;
        if target.payload_hold || locator.is_some_and(|l| l.strip_prefix("hf:") != Some(repository))
        {
            return None;
        }
        Some(slug.as_str())
    }

    pub(in crate::tui) fn download_source(&self) -> Option<(String, bool)> {
        match self {
            Key::Repository { locator, held, .. } => Some((locator.clone(), *held)),
            Key::Target(slug) => {
                let target = zerogravity::targets::find(slug)?;
                Some((format!("hf:{}", target.repository?), target.payload_hold))
            }
            _ => None,
        }
    }
}

#[cfg(any(
    all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
    all(any(target_os = "linux", target_os = "macos"), feature = "native")
))]
pub(super) fn append_choices(
    rows: &mut Vec<Row>,
    repo: &zerogravity::discovery::Repository,
    format: DownloadFormat,
) {
    let kind = match format {
        DownloadFormat::Original => "original",
        DownloadFormat::Gguf => "GGUF",
    };
    if repo.payload_hold
        || !repo
            .locator
            .rsplit_once('@')
            .is_some_and(|(_, pin)| pin.len() == 40 && pin.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        rows[0]
            .details
            .push("Acquisition unavailable: held repository or missing immutable revision".into());
        return;
    }
    let paths = match format {
        DownloadFormat::Original => repo.original_model_paths(),
        DownloadFormat::Gguf => repo
            .files
            .iter()
            .filter(|f| f.role == "weights" && f.path.ends_with(".gguf"))
            .map(|f| f.path.as_str())
            .collect(),
    };
    for path in paths {
        // The Files resolver accepts globs and the embedded editor accepts lines.
        // Never turn an observed filename into a different/wider request.
        if path.trim() != path
            || path.contains(['*', '?', '\\', ':'])
            || path.chars().any(char::is_control)
            || path.split('/').any(|part| matches!(part, "" | "." | ".."))
        {
            continue;
        }
        let (folder, leaf) = path.rsplit_once('/').unwrap_or(("", path));
        let title = match format {
            DownloadFormat::Original => format!(
                "Original · {} ({})",
                if folder.is_empty() {
                    "repository root"
                } else {
                    folder
                },
                if leaf.ends_with(".index.json") {
                    "indexed Safetensors"
                } else {
                    "Safetensors"
                }
            ),
            DownloadFormat::Gguf => {
                let stem = leaf.trim_end_matches(".gguf");
                // Display a split as one choice, using its actual first member as
                // the exact Files seed. Only the resolver can validate its closure.
                let display = if let Some((head, count)) = stem.rsplit_once("-of-")
                    && let Some((base, part)) = head.rsplit_once('-')
                    && part.len() == 5
                    && count.len() == 5
                    && part
                        .bytes()
                        .chain(count.bytes())
                        .all(|b| b.is_ascii_digit())
                {
                    if part != "00001" {
                        continue;
                    }
                    format!("{base} ({count} parts)")
                } else {
                    stem.to_owned()
                };
                if folder.is_empty() {
                    format!("GGUF · {display}")
                } else {
                    format!("GGUF · {folder}/{display}")
                }
            }
        };
        rows.push(Row {
            key: Key::ModelFile {
                locator: repo.locator.clone(),
                path: path.into(),
            },
            title,
            annotation: Some("Enter to review".into()),
            details: vec![
                format!("d Review selected {kind} download"),
                path.into(),
                repo.locator.clone(),
                "Resolver validates shards and companions. No automatic load or run.".into(),
            ],
            technical: vec![],
        });
    }
    let description = if rows.len() == 1 {
        format!("No supported {kind} model entries at this revision; go Back to inspect files")
    } else {
        format!("Select one {kind} model, then d to review. Nothing has been downloaded.")
    };
    rows[0].details.push(description);
}

#[cfg(all(
    test,
    any(
        all(feature = "acquisition", any(target_os = "linux", target_os = "macos")),
        all(any(target_os = "linux", target_os = "macos"), feature = "native")
    )
))]
mod tests {
    use super::*;
    use zerogravity::discovery::{File, Repository};

    #[cfg(all(feature = "model-qwen35", feature = "acquisition"))]
    #[test]
    fn inspect_files_offers_exact_recipe_only_for_its_own_commit() {
        use super::super::{Kind, Library, Shelf};
        use crate::control_host::{Document, work::DiscoveryResult};
        let target = "qwen3.5-2b";
        let recipe = zerogravity::models::QwenPullRecipe::for_target(target).unwrap();
        let wrong_pin = "f".repeat(40);
        for (pin, available) in [(wrong_pin.as_str(), false), (recipe.revision(), true)] {
            let mut library = Library::new(Document::test_default().target);
            library.shelf = Shelf::Catalog;
            let locator = format!("hf:{}@{pin}", recipe.repository());
            library.show_discovery(DiscoveryResult::Repository {
                result: Repository {
                    locator: locator.clone(),
                    curated: Some(target.into()),
                    payload_hold: false,
                    files: vec![File {
                        path: "model.safetensors".into(),
                        role: "weights".into(),
                        bytes: None,
                    }],
                },
            });
            assert_eq!(
                library
                    .rows(Kind::Models)
                    .visible()
                    .any(|r| matches!(&r.key, Key::Target(t) if t == target)),
                available
            );
            assert!(
                library
                    .rows(Kind::Models)
                    .visible()
                    .any(|r| matches!(&r.key, Key::RemoteFile { locator: l, .. } if l == &locator))
            );
        }
    }

    #[test]
    fn repository_actions_keep_pin_hold_and_exact_variant() {
        let locator = "hf:Qwen/Qwen3.5-0.8B";
        let key = |source: String, held| Key::Repository {
            locator: source,
            target: Some("qwen3.5-0.8b".into()),
            held,
        };
        assert_eq!(
            key(locator.into(), false).offered_catalog(),
            Some("qwen3.5-0.8b")
        );
        assert!(key(locator.into(), true).offered_catalog().is_none());
        assert!(
            key(format!("{locator}@branch"), false)
                .offered_catalog()
                .is_none()
        );
        assert!(
            key("hf:other/repo".into(), false)
                .offered_catalog()
                .is_none()
        );
        let mut repo = Repository {
            locator: format!("{locator}@{}", "b".repeat(40)),
            curated: None,
            payload_hold: false,
            files: [
                ("model.safetensors.index.json", "index"),
                ("alt/model.safetensors", "weights"),
                ("model-00001-of-00002.safetensors", "weights"),
                ("q/a-Q8_0.gguf", "weights"),
                ("q/a-Q4-00001-of-00002.gguf", "weights"),
                ("q/a-Q4-00002-of-00002.gguf", "weights"),
                ("*.gguf", "weights"),
                ("run.py", "auxiliary"),
            ]
            .into_iter()
            .map(|(path, role)| File {
                path: path.into(),
                role: role.into(),
                bytes: None,
            })
            .collect(),
        };
        let choices = |repo: &Repository, format| {
            let mut rows = vec![super::super::back_row("Repositories")];
            append_choices(&mut rows, repo, format);
            rows.into_iter()
                .skip(1)
                .map(|row| match row.key {
                    Key::ModelFile { locator, path } => {
                        assert_eq!(locator, repo.locator);
                        path
                    }
                    _ => panic!("not an exact model choice"),
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            choices(&repo, DownloadFormat::Original),
            ["model.safetensors.index.json", "alt/model.safetensors"]
        );
        assert_eq!(
            choices(&repo, DownloadFormat::Gguf),
            ["q/a-Q8_0.gguf", "q/a-Q4-00001-of-00002.gguf"]
        );
        repo.payload_hold = true;
        assert!(choices(&repo, DownloadFormat::Original).is_empty());
        assert!(choices(&repo, DownloadFormat::Gguf).is_empty());
    }
}
