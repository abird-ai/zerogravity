//! Atomic, optimistic document replacement. A short parent-directory lock
//! serializes our writers; an editor never holds the lock while open.
use super::*;
use crate::atomic_file::{PublicationError, Temporary, lock_parent, publish, sync_parent};
use std::{fs, io::ErrorKind};
#[cfg(windows)]
use zerogravity_core::windows_filesystem as native;

pub struct ConfigFile {
    path: PathBuf,
    original: Option<Vec<u8>>,
}
impl ConfigFile {
    pub fn open(path: PathBuf) -> Result<Self> {
        if !path.is_absolute() || path.file_name().is_none() {
            return Err(bad("configuration file requires an absolute path"));
        }
        #[cfg(windows)]
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                name.split(':')
                    .next()
                    .unwrap_or_default()
                    .trim_end_matches([' ', '.'])
                    .eq_ignore_ascii_case(crate::atomic_file::LOCK_NAME)
            })
        {
            return Err(bad(
                "configuration path is reserved for the publication lock",
            ));
        }
        let original = read_optional(&path)?;
        Ok(Self { path, original })
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn exists(&self) -> bool {
        self.original.is_some()
    }
    pub fn bytes(&self) -> &[u8] {
        self.original.as_deref().unwrap_or(INITIAL.as_bytes())
    }

    pub fn require_existing(&self) -> Result<()> {
        if self.exists() {
            Ok(())
        } else {
            Err(Error::Unsupported(
                "selected configuration file does not exist".into(),
            ))
        }
    }
    pub fn change(&self, edit: Change<'_>) -> Result<()> {
        self.replace(&changed(&self.path, self.bytes(), edit)?)
    }
    pub fn create(&self, bytes: &[u8]) -> Result<()> {
        if self.exists() {
            return Err(Error::State("configuration already exists".into()));
        }
        self.replace(bytes)
    }
    /// Validate before creating directories or staging. Compare the exact
    /// original bytes under the cooperative lock to refuse stale clients.
    pub fn replace(&self, bytes: &[u8]) -> Result<()> {
        validate(&self.path, bytes)?;
        let parent = self.path.parent().expect("absolute file parent");
        fs::create_dir_all(parent)?;
        let lock = lock_parent(parent)?;
        #[cfg(windows)]
        self.require_current(lock.directory())?;
        #[cfg(not(windows))]
        self.require_current()?;
        if self.original.as_deref() == Some(bytes) {
            return Ok(());
        }
        publish(&self.path, self.exists(), bytes, &lock).map_err(PublicationError::into_core)
    }

    /// Return the exact published observation without a racy filesystem reread.
    /// Later external changes are refused by this observation's next edit.
    pub(crate) fn replace_observed(&self, bytes: &[u8]) -> Result<Self> {
        self.replace(bytes)?;
        Ok(Self {
            path: self.path.clone(),
            original: Some(bytes.to_vec()),
        })
    }

    pub fn remove(&self) -> Result<()> {
        self.require_existing()?;
        let lock = lock_parent(self.path.parent().expect("absolute file parent"))?;
        #[cfg(windows)]
        {
            let directory = lock.directory();
            let name = self.path.file_name().expect("absolute file name");
            let file = native::open_pinned(
                directory,
                name,
                native::OpenKind::File,
                native::Access::ReadDelete,
                None,
                false,
            )?;
            self.require_bytes(Some(&pipelines::read_document_file(&file)?))?;
            // SAFETY: synchronous, exclusive DELETE handle to the checked file.
            if !unsafe { native::remove_name(file) }? {
                // Legacy disposition can defer unlink; only observed absence
                // establishes removal after the exclusive handle has closed.
                match native::open_pinned(
                    directory,
                    name,
                    native::OpenKind::File,
                    native::Access::Read,
                    None,
                    false,
                ) {
                    Err(error) if error.kind() == ErrorKind::NotFound => {}
                    Err(error) => return Err(PublicationError::Unknown(error.into()).into_core()),
                    Ok(_) => {
                        return Err(PublicationError::Unknown(Error::State(
                            "configuration removal is pending or the name was recreated".into(),
                        ))
                        .into_core());
                    }
                }
            }
        }
        #[cfg(not(windows))]
        {
            self.require_current()?;
            fs::remove_file(&self.path)?;
        }
        sync_parent(&lock).map_err(|error| PublicationError::Unknown(error).into_core())
    }

    /// Caller owns editor invocation; all frontends use the same final
    /// replacement. Invalid, canceled and stale drafts leave old bytes intact.
    pub fn edit(&self, editor: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
        self.replace(&self.edited_bytes(editor)?)
    }

    pub(crate) fn edited_bytes(&self, editor: impl FnOnce(&Path) -> Result<()>) -> Result<Vec<u8>> {
        let staged = Temporary::yaml(&std::env::temp_dir(), self.bytes())?;
        editor(&staged.path)?;
        #[cfg(windows)]
        {
            let mut staged = staged;
            pipelines::read_document_file(staged.returned_draft()?)
        }
        #[cfg(not(windows))]
        {
            read_optional(&staged.path)?.ok_or_else(|| bad("editor removed configuration draft"))
        }
    }

    fn require_current(&self, #[cfg(windows)] directory: &fs::File) -> Result<()> {
        #[cfg(windows)]
        let current = read_optional_at(
            directory,
            self.path.file_name().expect("absolute file name"),
        )?;
        #[cfg(not(windows))]
        let current = read_optional(&self.path)?;
        self.require_bytes(current.as_deref())
    }

    fn require_bytes(&self, current: Option<&[u8]>) -> Result<()> {
        if current != self.original.as_deref() {
            return Err(Error::State(
                "configuration changed since it was read; reload before saving".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(windows)]
fn read_optional_at(directory: &fs::File, name: &std::ffi::OsStr) -> Result<Option<Vec<u8>>> {
    match native::open_pinned(
        directory,
        name,
        native::OpenKind::File,
        native::Access::Read,
        None,
        false,
    ) {
        Ok(file) => pipelines::read_document_file(&file).map(Some),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn read_optional(path: &Path) -> Result<Option<Vec<u8>>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => pipelines::read_document_bytes(path).map(Some),
        Ok(_) => Err(bad(
            "configuration management requires a regular file, not a symlink",
        )),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.into()),
    }
}
