//! Native action ticket and presentation metadata. The shared host owns the
//! actual worker, cancellation, output and terminal result.
use super::{library::Key, settings};
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(super) use crate::control_host::work::{AttachedProfile, DiscoveryResult, SourceEdit};
pub(super) use crate::control_host::work::{Completed, Owner, Prompt, Request, Response};
pub(super) use crate::control_host::{Document, combine};

/// Only the initiating UI context may consume a source editor result.
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(super) enum SourceJob {
    Read,
    Save(super::view::Form),
    LeftEditor,
}

impl Request {
    fn detail_key(&self) -> Option<Key> {
        match self {
            Self::Inspect(digest)
            | Self::Verify(digest)
            | Self::Reclaim { digest, .. }
            | Self::Alias { digest, .. } => Some(Key::Snapshot(digest.clone())),
            Self::CheckFit { device, .. } => Some(Key::Device(device.clone())),
            _ => None,
        }
    }
}
pub(super) struct Job {
    pub id: u64,
    pub title: &'static str,
    pub detail_key: Option<Key>,
    pub retry: Option<settings::Action>,
    // Only this explicit repository action may turn its pinned listing into a picker.
    pub repository_download: Option<(Key, super::library::DownloadFormat)>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub sources: Option<SourceJob>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub acquisition: Option<super::acquisition::Ticket>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub profile: Option<super::profiles::Ticket>,
}
impl Job {
    pub fn ticket(request: &Request) -> Self {
        let retry = match request {
            Request::Settings(
                action @ (settings::Action::Set { .. } | settings::Action::Replace { .. }),
            ) => Some(action.clone()),
            _ => None,
        };
        Self {
            id: 0,
            title: request.title(),
            detail_key: request.detail_key(),
            retry,
            repository_download: None,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            sources: None,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            acquisition: None,
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            profile: None,
        }
    }
}
