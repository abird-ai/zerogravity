use super::*;
use std::fs::{self, OpenOptions};

pub(super) struct Directory {
    pub path: PathBuf,
}
pub(super) struct Removal(PathBuf);

fn private_file(path: &Path, new: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.append(true);
    if new {
        options.create_new(true);
    } else {
        options.create(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    if !new
        && let Ok(metadata) = fs::symlink_metadata(path)
        && !metadata.is_file()
    {
        return Err(invalid("log destination must be a regular file"));
    }
    let file = options.open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(invalid("log destination must be a regular file"));
    }
    private_metadata(&metadata)?;
    Ok(file)
}
fn private_metadata(metadata: &fs::Metadata) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o077 != 0 {
            return Err(invalid(
                "log destination is not private (require owner-only permissions)",
            ));
        }
    }
    let _ = metadata;
    Ok(())
}
fn private_directory(path: &Path, parents: bool) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(parents);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)?;
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_dir() {
        return Err(invalid("log directory must not be a symlink"));
    }
    private_metadata(&metadata)
}

impl Directory {
    pub fn root(path: &Path) -> io::Result<Self> {
        private_directory(path, true)?;
        Ok(Self { path: path.into() })
    }
    pub fn create(&self, name: &str) -> io::Result<Self> {
        let path = self.path.join(name);
        private_directory(&path, false)?;
        Ok(Self { path })
    }
    pub fn writable(&self, name: &str, new: bool) -> io::Result<File> {
        private_file(&self.path.join(name), new)
    }
    pub fn names(&self) -> io::Result<impl Iterator<Item = io::Result<OsString>>> {
        Ok(fs::read_dir(&self.path)?.map(|entry| entry.map(|e| e.file_name())))
    }
    pub fn closed(&self, name: &str) -> io::Result<(Self, File)> {
        let path = self.path.join(name);
        let metadata = fs::symlink_metadata(&path)?;
        if !metadata.is_dir() {
            return Err(invalid("not a session directory"));
        }
        private_metadata(&metadata)?;
        let active = path.join(".active");
        if !fs::symlink_metadata(&active)?.is_file() {
            return Err(invalid("not a session lock"));
        }
        let lock = OpenOptions::new().read(true).write(true).open(active)?;
        lock.try_lock().map_err(io::Error::other)?;
        Ok((Self { path }, lock))
    }
    pub fn segment(&self, name: &str) -> io::Result<Removal> {
        let path = self.path.join(name);
        if !fs::symlink_metadata(&path)?.is_file() {
            return Err(invalid("not a log segment"));
        }
        Ok(Removal(path))
    }
    pub fn expire(&self, name: &str) -> io::Result<()> {
        match fs::remove_file(self.path.join(name)) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            result => result,
        }
    }
    pub fn remove(self, _lock: File) -> io::Result<()> {
        fs::remove_file(self.path.join(".active"))?;
        fs::remove_dir(self.path)
    }
}
impl Removal {
    pub fn retire(self) -> io::Result<bool> {
        fs::remove_file(self.0).map(|_| true)
    }
}
pub(super) fn explicit(path: &Path) -> io::Result<File> {
    let file = private_file(path, false)?;
    file.try_lock().map_err(io::Error::other)?;
    Ok(file)
}
