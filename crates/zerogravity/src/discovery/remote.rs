//! Metadata-only discovery over the existing verified HTTP and tree resolver.
use super::*;
use crate::acquisition::{
    self, CandidateRequest, Provider, PullLimits,
    http::{HttpAccept, HttpOptions, HttpRequest, HttpTransport, HttpsClient},
};
use std::time::Duration;

fn provider(kind: Kind) -> Result<(Provider, &'static str, &'static str)> {
    match kind {
        Kind::HuggingFace => Ok((Provider::HuggingFace, "https://huggingface.co", "HF_TOKEN")),
        Kind::Github => Ok((Provider::GitHub, "https://api.github.com", "GITHUB_TOKEN")),
        Kind::Local => Err(bad("remote provider required")),
    }
}
fn client(kind: Kind) -> Result<HttpsClient> {
    let (p, origin, token) = provider(kind)?;
    HttpsClient::from_env(
        origin,
        p.label(),
        Some(token),
        HttpOptions {
            total_timeout: Duration::from_secs(20),
            ..Default::default()
        },
    )
}
fn encode(s: &str) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            out.push(b as char);
        } else {
            write!(out, "%{b:02X}").expect("String write");
        }
    }
    out
}
/// One bounded page; HF uses its server-issued cursor, GitHub page numbers.
pub fn browse(
    source: &Source,
    query: &str,
    page: usize,
    cursor: Option<&str>,
    offline: bool,
    cancel: &AtomicBool,
) -> Result<Page> {
    check(source, cancel)?;
    if source.kind == Kind::Local {
        return local(source, query, page, cancel);
    }
    if offline {
        return Err(Error::Unsupported(
            "offline mode prohibits remote discovery".into(),
        ));
    }
    if query.len() > 256 || query.chars().any(char::is_control) {
        return Err(bad("invalid repository query"));
    }
    if let Some(scope) = &source.scope
        && repo(scope)
    {
        return Ok(Page {
            entries: if page == 0 && scope.to_lowercase().contains(&query.to_lowercase()) {
                vec![entry(source.kind, scope.clone())]
            } else {
                vec![]
            },
            more: false,
            next_cursor: None,
        });
    }
    let (p, origin, _) = provider(source.kind)?;
    let url = match p {
        Provider::HuggingFace => {
            if (page != 0) != cursor.is_some()
                || cursor.is_some_and(|v| {
                    v.is_empty() || v.len() > 8192 || v.chars().any(char::is_control)
                })
            {
                return Err(bad("Hugging Face next page requires its returned cursor"));
            }
            let next = cursor
                .map(|v| format!("&cursor={}", encode(v)))
                .unwrap_or_default();
            let author = source
                .scope
                .as_ref()
                .map(|s| format!("&author={}", encode(s)))
                .unwrap_or_default();
            format!(
                "{origin}/api/models?search={}&limit={PAGE}&sort=downloads&direction=-1&cardData=true{author}{next}",
                encode(query)
            )
        }
        Provider::GitHub => {
            if cursor.is_some() {
                return Err(bad("GitHub uses numeric pages"));
            }
            let mut q = if query.trim().is_empty() {
                "model".to_owned()
            } else {
                query.to_owned()
            };
            if let Some(scope) = &source.scope {
                q.push_str(&format!(" user:{scope}"));
            }
            let page = page
                .checked_add(1)
                .filter(|p| *p <= 34)
                .ok_or_else(|| bad("GitHub search page out of range"))?;
            format!(
                "{origin}/search/repositories?q={}&per_page={PAGE}&page={page}",
                encode(&q)
            )
        }
    };
    let mut request = HttpRequest::new(url, 1024 * 1024);
    request.accept = if p == Provider::GitHub {
        HttpAccept::GitHubJson
    } else {
        HttpAccept::Json
    };
    let admission = crate::artifacts::transfer_admission(128 * 1024 * 1024)?;
    let _charge = admission.arbiter.admit(
        &admission.resource,
        admission.owner.clone(),
        &[crate::resource_arbiter::AllocationRequest {
            kind: crate::resource_arbiter::AllocationClass::TransferStaging,
            bytes: 16 * 1024 * 1024,
        }],
    )?;
    let response = client(source.kind)?.get_without_redirects(&request, cancel)?;
    let next_cursor = if p == Provider::HuggingFace {
        response
            .header("link")
            .map(acquisition::model_search_cursor)
            .transpose()?
            .flatten()
    } else {
        None
    };
    let bytes = response.read_bounded(1024 * 1024, cancel)?;
    let json: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|_| bad("invalid provider discovery metadata"))?;
    let result = search_page(source, p, &json, page, next_cursor)?;
    check(source, cancel)?;
    Ok(result)
}

fn search_page(
    source: &Source,
    p: Provider,
    json: &serde_json::Value,
    page: usize,
    next_cursor: Option<String>,
) -> Result<Page> {
    let items = if p == Provider::GitHub {
        json.get("items")
    } else {
        Some(json)
    }
    .and_then(|v| v.as_array())
    .ok_or_else(|| bad("invalid provider discovery response"))?;
    if items.len() > PAGE {
        return Err(Error::Limit("provider exceeded discovery page".into()));
    }
    let mut seen = BTreeSet::new();
    let entries = items
        .iter()
        .filter_map(|row| {
            let name = row
                .get(if p == Provider::GitHub {
                    "full_name"
                } else {
                    "id"
                })?
                .as_str()?;
            (repo(name) && in_scope(source, name) && seen.insert(name)).then(|| {
                let mut hit = entry(source.kind, name.to_owned());
                hit.search = search_facts(p, row);
                hit
            })
        })
        .collect();
    Ok(Page {
        entries,
        more: next_cursor.is_some() || (p == Provider::GitHub && items.len() == PAGE && page < 33),
        next_cursor,
    })
}

// Only selected public-facing fields from this one search response. A model
// card's YAML metadata is not its README; do not fetch it or infer file sizes.
fn search_facts(provider: Provider, row: &serde_json::Value) -> Option<SearchFacts> {
    let text = |path| row.pointer(path)?.as_str().map(str::to_owned);
    let tags = |value: &serde_json::Value| {
        value
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|tag| tag.as_str())
            .take(SearchFacts::TAG_LIMIT)
            .map(str::to_owned)
            .collect()
    };
    match provider {
        Provider::HuggingFace => SearchFacts {
            summary: text("/description")
                .or_else(|| text("/cardData/description"))
                .or_else(|| text("/cardData/summary")),
            task: text("/pipeline_tag").or_else(|| text("/cardData/pipeline_tag")),
            tags: tags(row.get("tags").unwrap_or(&row["cardData"]["tags"])),
            downloads: row["downloads"].as_u64(),
            likes: row["likes"].as_u64(),
            storage_bytes: row["usedStorage"].as_u64(),
            listed_files: row["siblings"]
                .as_array()
                .filter(|files| {
                    files
                        .iter()
                        .all(|file| file["rfilename"].as_str().is_some_and(|s| !s.is_empty()))
                })
                .map(|files| files.len() as u64),
            ..Default::default()
        },
        Provider::GitHub => SearchFacts {
            summary: text("/description"),
            tags: tags(&row["topics"]),
            stars: row["stargazers_count"].as_u64(),
            size_kb: row["size"].as_u64(),
            ..Default::default()
        },
    }
    .bounded()
}

/// Resolve current branch/default or explicitly selected revision, then use the
/// original pinned tree resolver. No weight data or cache publication.
pub fn files(locator: &str, offline: bool, cancel: &AtomicBool) -> Result<Repository> {
    files_with_transport(locator, offline, None, cancel)
}
pub(crate) fn files_with_transport(
    locator: &str,
    offline: bool,
    transport: Option<&dyn HttpTransport>,
    cancel: &AtomicBool,
) -> Result<Repository> {
    if offline {
        return Err(Error::Unsupported(
            "offline mode prohibits remote discovery".into(),
        ));
    }
    if cancel.load(Ordering::Acquire) {
        return Err(Error::State("discovery canceled".into()));
    }
    let (kind, value) = match crate::run_policy::SourceSelector::parse(&normalize_locator(locator))?
    {
        crate::run_policy::SourceSelector::HuggingFace(value) => (Kind::HuggingFace, value),
        crate::run_policy::SourceSelector::GitHub(value) => (Kind::Github, value),
        _ => {
            return Err(bad(
                "repository discovery requires a Hugging Face or GitHub locator",
            ));
        }
    };
    let (p, origin, _) = provider(kind)?;
    let loc = crate::cache::provenance::ProviderLocator::parse(p.label(), &value)?;
    let native = if transport.is_none() {
        Some(client(kind)?)
    } else {
        None
    };
    let client =
        MetadataTransport(transport.unwrap_or_else(|| native.as_ref().expect("native transport")));
    let revision = match loc.revision {
        Some(revision) => revision,
        None if p == Provider::HuggingFace => "main".into(),
        None => {
            let mut request =
                HttpRequest::new(format!("{origin}/repos/{}", loc.repository), 1024 * 1024);
            request.accept = HttpAccept::GitHubJson;
            let bytes = client
                .get(&request, cancel)?
                .read_bounded(1024 * 1024, cancel)?;
            let json: serde_json::Value = serde_json::from_slice(&bytes)
                .map_err(|_| bad("invalid GitHub repository metadata"))?;
            json.get("default_branch")
                .and_then(|s| s.as_str())
                .ok_or_else(|| bad("GitHub default branch unavailable"))?
                .to_owned()
        }
    };
    let request = CandidateRequest::new(p, &loc.repository, &revision, None)?;
    let limits = PullLimits::default();
    let admission = crate::artifacts::transfer_admission(128 * 1024 * 1024)?;
    let observed =
        acquisition::discover_candidates(&client, &request, &limits, &admission, cancel)?;
    let e = entry(kind, loc.repository);
    let files = observed
        .files()
        .iter()
        .map(|f| File {
            path: f.path().into(),
            bytes: f.bytes(),
            role: format!("{:?}", f.role()).to_lowercase(),
        })
        .collect();
    Ok(Repository {
        locator: format!("{}@{}", e.locator, observed.source().revision()),
        files,
        payload_hold: e.payload_hold,
        curated: e.curated,
    })
}

struct MetadataTransport<'a>(&'a dyn HttpTransport);
impl HttpTransport for MetadataTransport<'_> {
    fn get(
        &self,
        request: &HttpRequest,
        cancel: &AtomicBool,
    ) -> Result<crate::acquisition::http::HttpResponse> {
        self.0.get(request, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hugging_face_search_keeps_card_metadata_but_not_manifests_or_payload_sizes() {
        let source = defaults().remove(0);
        let response = serde_json::json!([
            {"id":"Qwen/Qwen3-0.6B", "pipeline_tag":"text-generation", "likes":0,
             "downloads":18421, "tags":["transformers", "safetensors", "text-generation"],
             "cardData":{"description":"Small causal\nlanguage model.", "license":"apache-2.0"},
             "usedStorage":1234567890, "siblings":[{"rfilename":"config.json"},{"rfilename":"model.safetensors"}]},
            {"id":"team/metadata-only", "safetensors":{"total":7000000000_u64}, "siblings":null},
            {"id":"../invalid"}]);
        let page = search_page(
            &source,
            Provider::HuggingFace,
            &response,
            0,
            Some("next".into()),
        )
        .unwrap();
        assert_eq!(page.entries.len(), 2);
        assert!(page.more);
        let hit = &page.entries[0];
        assert_eq!(hit.locator, "hf:Qwen/Qwen3-0.6B");
        assert_eq!(hit.bytes, None);
        let facts = hit.search.as_ref().unwrap();
        assert_eq!(
            facts.summary.as_deref(),
            Some("Small causal language model.")
        );
        assert_eq!(facts.task.as_deref(), Some("text-generation"));
        assert_eq!(
            facts.tags,
            ["transformers", "safetensors", "text-generation"]
        );
        assert_eq!((facts.likes, facts.downloads), (Some(0), Some(18421)));
        assert_eq!(
            (facts.storage_bytes, facts.listed_files),
            (Some(1234567890), Some(2))
        );
        let encoded = serde_json::to_string(facts).unwrap();
        assert!(!encoded.contains("model.safetensors"));
        assert!(page.entries[1].search.is_none()); // parameter count is not storage
    }

    #[test]
    fn github_search_keeps_only_bounded_display_fields_and_reported_units() {
        let mut source = defaults().remove(1);
        source.scope = Some("ggml-org".into());
        let response = serde_json::json!({"total_count":921, "items":[
            {"full_name":"ggml-org/llama.cpp", "owner":{"login":"ggml-org"},
             "description":"LLM inference in C/C++", "stargazers_count":91234, "size":83456,
             "topics":["gguf", "inference", "bad\u{1b}[31m", "a".repeat(100), "cpu", "llm", "models", "c", "extra"],
             "html_url":"https://github.com/ggml-org/llama.cpp"},
            {"full_name":"outside/not-in-scope"},
            {"full_name":"ggml-org/sparse", "description":"x\u{202e}y", "size":-1}
        ]});
        let page = search_page(&source, Provider::GitHub, &response, 0, None).unwrap();
        assert_eq!(page.entries.len(), 2);
        let hit = &page.entries[0];
        assert_eq!(hit.locator, "gh:ggml-org/llama.cpp");
        let facts = hit.search.as_ref().unwrap();
        assert_eq!(facts.summary.as_deref(), Some("LLM inference in C/C++"));
        assert_eq!((facts.stars, facts.size_kb), (Some(91234), Some(83456)));
        assert_eq!(
            (facts.storage_bytes, facts.listed_files, hit.bytes),
            (None, None, None)
        );
        assert_eq!(facts.tags.len(), 7);
        assert_eq!(facts.tags[2].len(), 64);
        assert!(page.entries[1].search.is_none());
    }

    struct NoRequests;
    impl HttpTransport for NoRequests {
        fn get(
            &self,
            _: &HttpRequest,
            _: &AtomicBool,
        ) -> Result<crate::acquisition::http::HttpResponse> {
            panic!("refused repository inspection must not issue a request")
        }
    }
    #[test]
    fn repository_offline_cancellation_and_nonprovider_locators_refuse_before_transport() {
        for (locator, offline, canceled) in [
            ("hf:owner/repository", true, false),
            ("gh:owner/repository", false, true),
            ("/private/model.gguf", false, false),
            ("https://example.invalid/model.gguf", false, false),
            ("hf:../repository", false, false),
        ] {
            assert!(
                files_with_transport(
                    locator,
                    offline,
                    Some(&NoRequests),
                    &AtomicBool::new(canceled)
                )
                .is_err()
            );
        }
    }
}
