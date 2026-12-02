//! Private process-host paths; no environment changes or model sources.
#[cfg(unix)]
use std::{os::unix::fs::PermissionsExt, path::PathBuf};
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};
use zerogravity::native::Endpoint;

pub async fn bounded<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(10), future)
        .await
        .expect("process-host cleanup deadline")
}

pub struct Fixture {
    #[cfg(unix)]
    pub root: PathBuf,
    pub endpoint: Endpoint,
}
impl Fixture {
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let instance = format!(
            "zg-process-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        #[cfg(windows)]
        {
            Self {
                endpoint: Endpoint::for_instance(&instance).unwrap(),
            }
        }
        #[cfg(unix)]
        {
            #[cfg(target_os = "macos")]
            let base = PathBuf::from("/private/tmp");
            #[cfg(target_os = "linux")]
            let base = std::env::temp_dir();
            let root = base.join(instance);
            std::fs::create_dir(&root).unwrap();
            std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
            let endpoint = Endpoint::new(root.join("service.sock")).unwrap();
            Self { root, endpoint }
        }
    }
}
#[cfg(unix)]
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}
