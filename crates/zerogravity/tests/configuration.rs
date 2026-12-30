use std::path::PathBuf;
use zerogravity::configuration::{self as cfg, Change, ConfigFile, INITIAL};
use zerogravity::run::config::DocumentSelection;

struct Root(PathBuf);
impl Drop for Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(windows)]
#[test]
fn editor_directory_cleanup_requires_original_name_and_identity() {
    use zerogravity_core::windows_filesystem as disk;

    let path = std::env::temp_dir().join(format!("zg-editor-pin-{}", std::process::id()));
    std::fs::create_dir(&path).unwrap();
    let root = Root(path);
    let parent = disk::pin_subdirectory_parent(&root.0).unwrap();
    std::fs::create_dir(root.0.join("draft")).unwrap();
    std::fs::create_dir(root.0.join("other")).unwrap();
    let pin = || {
        disk::open_pinned(
            &parent,
            "draft".as_ref(),
            disk::OpenKind::Directory,
            disk::Access::Read,
            None,
            false,
        )
        .unwrap()
    };
    // Either the identity or the spelling alone could match. Neither suffices.
    for wrong in ["other", "DRAFT"] {
        assert!(disk::remove_pinned_directory(&parent, wrong.as_ref(), pin()).is_err());
        assert!(root.0.join("draft").is_dir());
        assert!(root.0.join("other").is_dir());
    }
    disk::remove_pinned_directory(&parent, "draft".as_ref(), pin()).unwrap();
    assert!(!root.0.join("draft").exists());
    assert!(root.0.join("other").is_dir());
}

#[test]
fn typed_documents_and_atomic_profile_edits_share_the_same_owner() {
    let root = Root(std::env::temp_dir().join(format!("zg-config-test-{}", std::process::id())));
    let base = root.0.join("abird/zerogravity");
    let path = base.join("config.yaml");
    let missing = ConfigFile::open(path.clone()).unwrap();
    assert!(!missing.exists());
    assert_eq!(
        cfg::get(&path, missing.bytes(), "ui.color").unwrap().origin,
        "built-in"
    );
    assert_eq!(cfg::profiles(&base).unwrap(), ["default"]);
    assert!(!root.0.exists());
    let set = |path, yaml| Change::Set { path, yaml };
    for invalid in [
        set("ui.color", "green"),
        set("run.headroom", "100%"),
        set("run.task.max_tokens", "1025"),
        set("serve.listen", "localhost:8000"),
        set("serve.workers", "0"),
        set("serve.cohort_width", "3"),
        set("serve.cohort_width", "8"),
        set("serve.device_mib", "0"),
        set("serve.prefix_cache_policy", "unknown"),
        set("serve.projection_arithmetic", "unknown"),
        set("serve.prefix_cache_entries", "9"),
        set("serve.prefix_cache_idle_secs", "-1"),
        set("run.api_key", "never-persist"),
        set(
            "model",
            "[{id: main, target: qwen3.5-0.8b, source: 'https://fixture.invalid/model.gguf?token=never-persist'}]",
        ),
        set("run.backend", "null"),
    ] {
        assert!(missing.change(invalid).is_err(), "{invalid:?}");
        assert!(!root.0.exists());
    }
    cfg::validate(
        &path,
        b"schema: zerogravity.pipeline.v2\nrun: {task: {max_tokens: 513}}\n",
    )
    .unwrap();
    for listen in ["0.0.0.0:8000", "[::]:0", "192.0.2.1:8000"] {
        let yaml = format!("schema: zerogravity.pipeline.v2\nserve: {{listen: '{listen}'}}\n");
        let doc = cfg::validate(&path, yaml.as_bytes()).unwrap();
        assert_eq!(doc.serve.unwrap().listen.as_deref(), Some(listen));
    }
    assert!(cfg::validate(&path, b"schema: zerogravity.pipeline.v2\nserve: {listen: '0.0.0.0:0', enable_error_details: true}\n").is_err());
    let serving = b"schema: zerogravity.pipeline.v2\nserve:\n  active_per_worker: 8\n  cohort_width: 4\n  device_mib: 24576\n";
    let doc = cfg::validate(&path, serving).unwrap().serve.unwrap();
    assert_eq!(doc.cohort_width, Some(4));
    assert_eq!(doc.device_mib, Some(24576));
    let automatic = cfg::validate(
        &path,
        b"schema: zerogravity.pipeline.v2\nserve: {cohort_width: auto, device_mib: auto}\n",
    )
    .unwrap()
    .serve
    .unwrap();
    assert_eq!((automatic.cohort_width, automatic.device_mib), (None, None));
    let retention = b"schema: zerogravity.pipeline.v2\nserve: {prefix_cache: true, prefix_cache_policy: fifo, prefix_cache_entries: 4, prefix_cache_idle_secs: 60}\n";
    let doc = cfg::validate(&path, retention).unwrap().serve.unwrap();
    assert_eq!(doc.prefix_cache, Some(true));
    assert_eq!(doc.projection_arithmetic, None);
    let reference = cfg::validate(
        &path,
        b"schema: zerogravity.pipeline.v2\nserve: {projection_arithmetic: reference64}\n",
    )
    .unwrap()
    .serve
    .unwrap();
    assert_eq!(
        reference.projection_arithmetic,
        Some(zerogravity::models::ProjectionArithmetic::Reference64)
    );
    assert_eq!(
        doc.prefix_retention(),
        zerogravity::models::PrefixRetention {
            policy: Some(zerogravity::models::PrefixCachePolicy::Fifo),
            max_entries: Some(4),
            idle_secs: 60,
            ..Default::default()
        }
    );
    let automatic = b"schema: zerogravity.pipeline.v2\nserve: {prefix_cache_policy: auto, prefix_cache_entries: auto, prefix_cache_idle_secs: 0}\n";
    let doc = cfg::validate(&path, automatic).unwrap().serve.unwrap();
    assert_eq!(doc.prefix_retention(), Default::default());
    for policy in [
        zerogravity::models::PrefixCachePolicy::Recompute,
        zerogravity::models::PrefixCachePolicy::RecomputeProtected,
        zerogravity::models::PrefixCachePolicy::RecomputeAged,
    ] {
        let yaml = format!(
            "schema: zerogravity.pipeline.v2\nserve: {{prefix_cache: true, prefix_cache_policy: {}, projection_arithmetic: reference64}}\n",
            policy.as_str()
        );
        let recompute = cfg::validate(&path, yaml.as_bytes())
            .unwrap()
            .serve
            .unwrap();
        assert_eq!(recompute.prefix_retention().policy, Some(policy));
        assert!(recompute.prefix_retention().validate().is_ok());
        assert!(
            zerogravity::models::PrefixRetention {
                host_mib: 128,
                ..recompute.prefix_retention()
            }
            .validate()
            .is_err()
        );
    }

    missing.create(INITIAL.as_bytes()).unwrap();
    #[cfg(windows)]
    let owner = zerogravity_core::windows_filesystem::PrivateOwner::current().unwrap();
    #[cfg(windows)]
    owner
        .require_private(&std::fs::File::open(&path).unwrap())
        .unwrap();
    assert!(missing.create(INITIAL.as_bytes()).is_err());
    let first = ConfigFile::open(path.clone()).unwrap();
    let peer = ConfigFile::open(path.clone()).unwrap();
    first.change(set("run.backend", "cpu")).unwrap();
    assert!(peer.change(set("ui.color", "never")).is_err());
    let after = ConfigFile::open(path.clone()).unwrap();
    let original = after.bytes().to_vec();
    assert!(after.change(set("run.device", "[gpu:0]")).is_err());
    assert!(
        after
            .change(set("serve.max_pending_requests", "0"))
            .is_err()
    );
    assert!(
        after
            .change(Change::Unset {
                path: "unknown.field"
            })
            .is_err()
    );
    assert!(
        after
            .edit(|draft| {
                std::fs::write(draft, "schema: broken")?;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(std::fs::read(&path).unwrap(), original);
    after
        .edit(|draft| {
            #[cfg(windows)]
            owner.require_private(&std::fs::File::open(draft)?)?;
            std::fs::write(
                draft,
                r#"schema: zerogravity.pipeline.v2
model:
  - id: main
    target: qwen3.5-0.8b
    source: ./weights.gguf
run:
  entrypoint: {model: main}
  backend: cpu
  task: {context: 64, max_tokens: 3}
serve:
  prefix_cache_policy: lru
  prefix_cache_entries: 4
  prefix_cache_idle_secs: 120
  projection_arithmetic: reference64
ui:
  color: never
downloads:
  ask_before_pull: false
"#,
            )?;
            Ok(())
        })
        .unwrap();
    let current = ConfigFile::open(path.clone()).unwrap();
    let report = cfg::explain(&path, current.bytes()).unwrap();
    assert_eq!(report["run.task.context"].value.as_u64(), Some(64));
    assert_eq!(
        report["serve.prefix_cache_policy"].value.as_str(),
        Some("lru")
    );
    assert_eq!(report["serve.prefix_cache_entries"].value.as_u64(), Some(4));
    assert_eq!(
        report["serve.projection_arithmetic"].value.as_str(),
        Some("reference64")
    );
    assert_eq!(
        report["serve.prefix_cache_idle_secs"].value.as_u64(),
        Some(120)
    );

    assert_eq!(report["serve.max_context"].value.as_u64(), Some(64));
    assert_eq!(
        report["serve.max_context"].origin,
        path.display().to_string()
    );
    assert_eq!(
        report["downloads.ask_before_pull"].value.as_bool(),
        Some(false)
    );
    let named_path = base.join("profiles/laptop.yaml");
    let copied = cfg::copy_document(&path, &named_path, current.bytes()).unwrap();
    let profile = ConfigFile::open(named_path.clone()).unwrap();
    profile.create(&copied).unwrap();
    assert_eq!(cfg::profiles(&base).unwrap(), ["default", "laptop"]);
    let selected = cfg::load_selected(
        DocumentSelection::Profile("laptop"),
        &root.0,
        Some(root.0.as_os_str()),
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(selected.0, named_path);
    let anchored = selected.1.model[0].source.as_deref().unwrap();
    assert_eq!(std::path::Path::new(anchored), base.join("./weights.gguf"));
    let profile = ConfigFile::open(named_path.clone()).unwrap();
    profile.change(Change::Unset { path: "ui.color" }).unwrap();
    let profile = ConfigFile::open(named_path.clone()).unwrap();
    assert_eq!(
        cfg::get(&named_path, profile.bytes(), "ui.color")
            .unwrap()
            .origin,
        "built-in"
    );
    assert_eq!(
        cfg::get(&path, current.bytes(), "ui.color")
            .unwrap()
            .value
            .as_str(),
        Some("never")
    );
    profile.remove().unwrap();
    assert!(!named_path.exists());
    assert_eq!(cfg::profiles(&base).unwrap(), ["default"]);
    #[cfg(unix)]
    {
        let link = base.join("link.yaml");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        assert!(ConfigFile::open(link).is_err());
    }
}
