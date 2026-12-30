//! Explicit cold checkpoint file IO. Integrity is not authentication.
//! The caller owns compatibility, allocation admission and state publication.

pub use crate::checked_payload::IO_WORKSPACE_BYTES;
use crate::checked_payload::{BUFFER_BYTES, read_payload, write_payload};
use crate::{Error, Result};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const DIGEST_BYTES: u64 = 32;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct Temp {
    path: PathBuf,
    renamed: bool,
}
impl Drop for Temp {
    fn drop(&mut self) {
        if !self.renamed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// One-shot publication. The staging owner stays outside the caller's guard.
pub struct Rename<'a> {
    temp: &'a mut Temp,
    destination: &'a Path,
}

impl Rename<'_> {
    pub fn commit(self) -> Result<()> {
        fs::rename(&self.temp.path, self.destination)?;
        self.temp.renamed = true;
        Ok(())
    }
}

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

/// Publish a complete file by same-directory rename. Unique private staging
/// never truncates another writer's file (or a caller's existing .part file).
/// Last successful rename wins. A failed directory sync after rename reports
/// an error, not a guarantee that the prior file survived.
pub fn atomic_write(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    atomic_write_guarded(path, write, |rename| rename.commit())
}

fn atomic_write_guarded(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    guard: impl FnOnce(Rename<'_>) -> Result<()>,
) -> Result<()> {
    if path.file_name().is_none() {
        return Err(Error::Malformed(
            "checkpoint destination requires a filename".into(),
        ));
    }
    let directory = parent(path);
    let (candidate, file) = loop {
        let id = NEXT_TEMP
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| Error::Limit("checkpoint temporary IDs exhausted".into()))?;
        let candidate = directory.join(format!(".zg-checkpoint-{}-{id}.part", std::process::id()));
        // A caller can legally choose any filename, including a staging name.
        if candidate.file_name() == path.file_name() {
            continue;
        }
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&candidate) {
            Ok(file) => break (candidate, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    };
    let mut temp = Temp {
        path: candidate,
        renamed: false,
    };
    let mut writer = BufWriter::with_capacity(BUFFER_BYTES, file);
    write(&mut writer)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    drop(writer);
    guard(Rename {
        temp: &mut temp,
        destination: path,
    })?;
    if !temp.renamed {
        return Err(Error::State("checkpoint guard skipped rename".into()));
    }
    #[cfg(unix)]
    File::open(directory)?.sync_all()?;
    Ok(())
}

/// Held regular-file descriptor, with no symlink/FIFO traversal on Linux.
pub fn open_regular(path: &Path) -> Result<File> {
    #[cfg(target_os = "linux")]
    let file = File::from(
        rustix::fs::open(
            path,
            rustix::fs::OFlags::RDONLY
                | rustix::fs::OFlags::NOFOLLOW
                | rustix::fs::OFlags::NONBLOCK
                | rustix::fs::OFlags::CLOEXEC,
            rustix::fs::Mode::empty(),
        )
        .map_err(io::Error::from)?,
    );
    #[cfg(not(target_os = "linux"))]
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(Error::Malformed("checkpoint is not a regular file".into()));
    }
    Ok(file)
}

/// Write exactly the caller's bounded payload plus its SHA256 trailer.
pub fn write_checked(
    path: &Path,
    payload_bytes: u64,
    write: impl FnOnce(&mut dyn Write) -> Result<()>,
) -> Result<()> {
    write_checked_guarded(path, payload_bytes, write, |rename| rename.commit())
}

/// As [`write_checked`], but invoke `guard` only after syncing and closing the
/// complete staging file. Refuse with an error or return [`Rename::commit`]'s
/// result. Cleanup and directory sync run outside the guard.
pub fn write_checked_guarded(
    path: &Path,
    payload_bytes: u64,
    write: impl FnOnce(&mut dyn Write) -> Result<()>,
    guard: impl FnOnce(Rename<'_>) -> Result<()>,
) -> Result<()> {
    payload_bytes
        .checked_add(DIGEST_BYTES)
        .ok_or_else(|| Error::Limit("checkpoint length overflow".into()))?;
    atomic_write_guarded(
        path,
        |writer| {
            let digest = write_payload(writer, payload_bytes, write)?;
            writer.write_all(&digest)?;
            Ok(())
        },
        guard,
    )
}

/// Decode privately from one bounded descriptor; return the candidate only
/// after every declared byte and the integrity trailer have been verified.
/// A digest detects corruption, not an attacker who can rewrite the file.
pub fn read_checked<T>(
    path: &Path,
    max_payload_bytes: u64,
    decode: impl FnOnce(&mut dyn Read, u64) -> Result<T>,
) -> Result<T> {
    let file = open_regular(path)?;
    let payload_bytes = file
        .metadata()?
        .len()
        .checked_sub(DIGEST_BYTES)
        .ok_or_else(|| Error::Malformed("checkpoint integrity trailer absent".into()))?;
    if payload_bytes > max_payload_bytes {
        return Err(Error::Limit("checkpoint exceeds file budget".into()));
    }
    let mut reader = BufReader::with_capacity(BUFFER_BYTES, file);
    let (candidate, actual) = read_payload(&mut reader, payload_bytes, decode)?;
    let mut expected = [0u8; DIGEST_BYTES as usize];
    reader.read_exact(&mut expected)?;
    let mut extra = [0u8; 1];
    if actual != expected || reader.read(&mut extra)? != 0 {
        return Err(Error::Malformed(
            "checkpoint integrity/extent mismatch".into(),
        ));
    }
    Ok(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn atomic_checked_io_preserves_destination_and_rejects_corruption() {
        let dir = std::env::temp_dir().join(format!("zg-checkpoint-io-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let path = dir.join("state");
        let legacy_part = path.with_extension("part");
        fs::write(&legacy_part, b"another owner's file").unwrap();
        let read = |path: &Path| {
            read_checked(path, 8, |reader, len| {
                let mut bytes = vec![0; len as usize];
                reader.read_exact(&mut bytes)?;
                Ok(bytes)
            })
        };
        write_checked(&path, 4, |w| {
            w.write_all(b"root")?;
            Ok(())
        })
        .unwrap();
        assert_eq!(read(&path).unwrap(), b"root");
        assert!(
            write_checked(&path, 4, |w| {
                w.write_all(b"bad")?;
                Ok(())
            })
            .is_err()
        );
        assert!(
            write_checked(&path, 4, |w| {
                w.write_all(b"oversize")?;
                Ok(())
            })
            .is_err()
        );
        let refused = write_checked_guarded(
            &path,
            4,
            |w| {
                w.write_all(b"next")?;
                Ok(())
            },
            |rename| {
                assert_eq!(read(&rename.temp.path).unwrap(), b"next");
                Err(Error::State("cancelled".into()))
            },
        );
        assert!(matches!(refused, Err(Error::State(reason)) if reason == "cancelled"));
        assert_eq!(read(&path).unwrap(), b"root");
        assert_eq!(fs::read(&legacy_part).unwrap(), b"another owner's file");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        let mut file = fs::read(&path).unwrap();
        file[0] ^= 1;
        fs::write(&path, &file).unwrap();
        assert!(read(&path).is_err());
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::symlink;
            let alias = dir.join("alias");
            symlink(&path, &alias).unwrap();
            assert!(open_regular(&alias).is_err());
        }
    }
}
