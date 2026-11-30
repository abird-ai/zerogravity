//! Foreground interactive host policy, shared by native and browser clients.
mod actions;
#[cfg(all(
    any(feature = "tui", feature = "web"),
    feature = "native",
    target_os = "linux"
))]
pub(crate) mod attached;
pub(crate) mod execution;
pub(crate) mod inventory;
pub(crate) use crate::output::operational::ring as logs;
#[cfg(any(
    feature = "web",
    all(feature = "tui", feature = "native", target_os = "linux")
))]
pub(crate) mod profile;
pub(crate) mod progress;
pub(crate) mod settings;
pub(crate) mod work;
#[cfg(feature = "tui")]
pub(crate) use actions::ActionSummary;
pub(crate) use actions::{Actions, Origin};
use std::{
    path::PathBuf,
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};
use zerogravity::{
    Error, Result, Runtime,
    configuration::{self as cfg, ConfigDocument},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Target {
    pub path: PathBuf,
    pub profile: Option<String>,
    pub allow_missing: bool,
}
impl Target {
    pub(crate) fn native(&self) -> Result<zerogravity::client::ConfigurationTarget> {
        use zerogravity::client::ConfigurationTarget;
        let path = if self.path.is_absolute() {
            self.path.clone()
        } else {
            std::env::current_dir()?.join(&self.path)
        };
        let Some(name) = self.profile.as_deref() else {
            return ConfigurationTarget::new(path, self.allow_missing);
        };
        let parent = path
            .parent()
            .ok_or_else(|| Error::Malformed("profile path has no namespace".into()))?;
        let root = if name == "default" {
            parent
        } else {
            parent
                .parent()
                .ok_or_else(|| Error::Malformed("profile path has no namespace".into()))?
        };
        let target = ConfigurationTarget::profile_in(root, name)?;
        if target.path() != path {
            return Err(Error::State(
                "profile target does not match its namespace".into(),
            ));
        }
        Ok(if self.allow_missing {
            target
        } else {
            target.require_existing()
        })
    }
    pub fn selected(selection: Option<(&str, &str)>) -> Result<Self> {
        Ok(Self {
            path: crate::config_cli::selected_path(selection)?,
            profile: match selection {
                None => Some("default".into()),
                Some(("--profile", name)) => Some(name.into()),
                _ => None,
            },
            allow_missing: selection.is_none(),
        })
    }
    pub fn profile(name: &str) -> Result<Self> {
        Self::selected(if name == "default" {
            None
        } else {
            Some(("--profile", name))
        })
    }
    pub fn label(&self) -> String {
        self.profile
            .clone()
            .unwrap_or_else(|| self.path.display().to_string())
    }
    pub fn read(&self) -> Result<Option<(PathBuf, ConfigDocument)>> {
        cfg::load_path(self.path.clone(), self.allow_missing)
    }
}

#[derive(Clone)]
pub(crate) struct Document {
    pub target: Target,
    pub ui: zerogravity::configuration::UiDoc,
    #[cfg_attr(
        not(feature = "tui"),
        allow(dead_code, reason = "terminal prompt default")
    )]
    pub chat: bool,
    pub offline: bool,
    pub execution_default: String,
}
impl Document {
    #[cfg(all(test, feature = "tui"))]
    pub fn test_default() -> Self {
        Self {
            target: Target {
                path: "/nonexistent/config.yaml".into(),
                profile: Some("default".into()),
                allow_missing: true,
            },
            chat: true,
            offline: false,
            execution_default: "Auto".into(),
            ui: Default::default(),
        }
    }

    pub fn new(selection: Option<(&str, &str)>, offline: bool) -> Result<Self> {
        let target = Target::selected(selection)?;
        let doc = target.read()?.map(|(_, doc)| doc).unwrap_or_default();
        Ok(Self::from_config(target, doc, offline))
    }
    pub fn from_config(
        target: Target,
        doc: zerogravity::configuration::ConfigDocument,
        offline: bool,
    ) -> Self {
        let execution_default = execution::profile_summary(doc.run.as_ref());
        let chat = doc.run.and_then(|run| run.task).and_then(|task| task.raw) != Some(true);
        Self {
            target,
            chat,
            offline,
            execution_default,
            ui: doc.ui.unwrap_or_default(),
        }
    }
    pub(crate) fn read(
        &self,
    ) -> Result<
        Option<(
            std::path::PathBuf,
            zerogravity::configuration::ConfigDocument,
        )>,
    > {
        self.target.read()
    }
}

/// One process-local selection. Workers take a cheap owned snapshot before
/// their cold operation; selection changes cannot reconfigure an admitted owner.
#[derive(Clone)]
pub(crate) struct Selection(Arc<Selected>);
struct Selected {
    document: RwLock<Document>,
    configuration_revision: std::sync::atomic::AtomicU64,
    #[cfg(feature = "web")]
    revision: std::sync::atomic::AtomicU64,
}
impl Selection {
    pub fn new(document: Document) -> Self {
        Self(Arc::new(Selected {
            document: RwLock::new(document),
            configuration_revision: std::sync::atomic::AtomicU64::new(0),
            #[cfg(feature = "web")]
            revision: std::sync::atomic::AtomicU64::new(0),
        }))
    }
    pub fn snapshot(&self) -> Document {
        self.0
            .document
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
    #[cfg(feature = "web")]
    pub fn revision(&self) -> u64 {
        self.0.revision.load(Ordering::Acquire)
    }
    pub fn configuration_revision(&self) -> u64 {
        self.0.configuration_revision.load(Ordering::Acquire)
    }
    pub fn configuration_changed(&self) {
        self.0
            .configuration_revision
            .fetch_add(1, Ordering::Release);
    }
    pub fn update(&self, document: Document) {
        *self
            .0
            .document
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = document;
        #[cfg(feature = "web")]
        self.0.revision.fetch_add(1, Ordering::Release);
    }
}

pub(crate) fn runtime_builder() -> zerogravity::RuntimeBuilder {
    Runtime::builder().limits(zerogravity::runtime::SchedulerLimits {
        max_active: 32 * zerogravity::runtime::text::MAX_ACTIVE_PER_WORKER,
        max_queued: None,
        ..Default::default()
    })
}

/// The foreground application owns the Service; native and Web views borrow it.
#[cfg(any(
    not(all(feature = "native", target_os = "linux")),
    all(test, feature = "tui", feature = "web")
))]
pub(crate) fn service() -> Result<zerogravity::Service> {
    zerogravity::Service::builder()
        .runtime_builder(runtime_builder())
        .operational(crate::output::operational::service_log())
        .build_blocking()
        .map_err(zerogravity::control::ControlError::into_core)
}

pub(crate) fn combine(primary: Result<()>, cleanup: Result<()>) -> Result<()> {
    match (primary, cleanup) {
        (Ok(()), result) | (result, Ok(())) => result,
        (Err(primary), Err(cleanup)) => Err(Error::State(format!("{primary}; cleanup: {cleanup}"))),
    }
}

pub(crate) struct Stop {
    flag: Arc<AtomicBool>,
    #[cfg(unix)]
    signals: Vec<signal_hook::SigId>,
}
impl Stop {
    pub fn install() -> Result<Self> {
        let flag = Arc::new(AtomicBool::new(false));
        #[cfg(unix)]
        {
            let mut stop = Self {
                flag,
                signals: Vec::new(),
            };
            for signal in [
                signal_hook::consts::SIGINT,
                signal_hook::consts::SIGTERM,
                signal_hook::consts::SIGHUP,
            ] {
                stop.signals
                    .push(signal_hook::flag::register(signal, stop.flag.clone())?);
            }
            Ok(stop)
        }
        #[cfg(not(unix))]
        Ok(Self { flag })
    }
    pub fn requested(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }
    #[cfg(all(feature = "native", target_os = "linux"))]
    pub(crate) fn flag(&self) -> Arc<AtomicBool> {
        self.flag.clone()
    }
}
#[cfg(unix)]
impl Drop for Stop {
    fn drop(&mut self) {
        for id in self.signals.drain(..) {
            signal_hook::low_level::unregister(id);
        }
    }
}
