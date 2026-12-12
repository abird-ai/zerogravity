//! Explicit process-local image extents. One cold store owns the byte quota;
//! immutable anonymous file descriptors are the only publication handles.
//! No pathname reopen, restart authority, model cache or semantic index.
use crate::artifact::positioned_reader;
pub use crate::checked_payload::IO_WORKSPACE_BYTES;
use crate::checked_payload::{BUFFER_BYTES, read_payload, write_payload};
use crate::{Error, Result};
use rustix::fs::{self, Advice, FallocateFlags, FlockOperation, Mode, OFlags};
use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    os::unix::fs::MetadataExt,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

struct Store {
    directory: File,
    max_bytes: u64,
    min_free_bytes: u64,
    block_bytes: u64,
    reserved: AtomicU64,
}

/// Caller explicitly supplies a dedicated local directory and finite quota.
/// A single cloneable physical store owns all its in-flight/retained extents.
#[derive(Clone)]
pub struct LocalImageStore(Arc<Store>);

struct Reservation {
    store: Arc<Store>,
    bytes: u64,
}
impl Drop for Reservation {
    fn drop(&mut self) {
        self.store.reserved.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// The final descriptor close retires the anonymous file before its charge.
/// No public mutable file or externally supplied digest/manifest constructor.
pub struct LocalImageExtent {
    file: File,
    payload_bytes: u64,
    digest: [u8; 32],
    _reservation: Reservation,
}

fn allocated_bytes(metadata: &std::fs::Metadata) -> Result<u64> {
    metadata
        .blocks()
        .checked_mul(512)
        .ok_or_else(|| Error::Limit("local image allocated bytes".into()))
}

fn available(file: &File) -> Result<u64> {
    let stat = fs::fstatvfs(file).map_err(io::Error::from)?;
    stat.f_bavail
        .checked_mul(stat.f_frsize)
        .ok_or_else(|| Error::Limit("local image available bytes".into()))
}

impl LocalImageStore {
    pub fn open(directory: &Path, max_bytes: u64, min_free_bytes: u64) -> Result<Self> {
        if max_bytes == 0 || min_free_bytes == 0 {
            return Err(Error::InvalidInput(
                "local image store requires finite quota and free-space floor".into(),
            ));
        }
        let directory = File::from(
            fs::open(
                directory,
                OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
                Mode::empty(),
            )
            .map_err(io::Error::from)?,
        );
        fs::flock(&directory, FlockOperation::NonBlockingLockExclusive).map_err(io::Error::from)?;
        let block_bytes = fs::fstatvfs(&directory).map_err(io::Error::from)?.f_frsize;
        if block_bytes == 0 {
            return Err(Error::State(
                "local image filesystem allocation unit absent".into(),
            ));
        }
        Ok(Self(Arc::new(Store {
            directory,
            max_bytes,
            min_free_bytes,
            block_bytes,
            reserved: AtomicU64::new(0),
        })))
    }
    pub fn reserved_bytes(&self) -> u64 {
        self.0.reserved.load(Ordering::Acquire)
    }
    pub fn max_bytes(&self) -> u64 {
        self.0.max_bytes
    }
    fn reserve(&self, payload_bytes: u64) -> Result<Reservation> {
        if payload_bytes == 0 {
            return Err(Error::InvalidInput("empty local image extent".into()));
        }
        let bytes = payload_bytes
            .div_ceil(self.0.block_bytes)
            .checked_mul(self.0.block_bytes)
            .ok_or_else(|| Error::Limit("local image block-rounded extent".into()))?;
        self.0
            .reserved
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|&n| n <= self.0.max_bytes)
            })
            .map_err(|used| {
                Error::resource(
                    "local-image-store",
                    "retain",
                    bytes,
                    self.0.max_bytes.saturating_sub(used),
                )
            })?;
        Ok(Reservation {
            store: self.0.clone(),
            bytes,
        })
    }
    fn require_free(&self, additional: u64) -> Result<()> {
        let free = available(&self.0.directory)?;
        let allowed = free.saturating_sub(self.0.min_free_bytes);
        if free < self.0.min_free_bytes || additional > allowed {
            return Err(Error::resource(
                "local-image-filesystem",
                "retain",
                additional.max(1),
                allowed,
            ));
        }
        Ok(())
    }
    /// Caller admits IO_WORKSPACE_BYTES and any decoded/encoded metadata
    /// or payload buffers separately. Reserve quota before file allocation.
    /// Anonymous O_TMPFILE|EXCL prevents namespace linking, including
    /// crash-orphan paths. Unsupported filesystems refuse, never fall back
    /// to named files. Preallocation and sync must succeed before return.
    pub fn write(
        &self,
        payload_bytes: u64,
        write: impl FnOnce(&mut dyn Write) -> Result<()>,
    ) -> Result<LocalImageExtent> {
        let reservation = self.reserve(payload_bytes)?;
        self.require_free(reservation.bytes)?;
        let file = File::from(
            fs::openat(
                &self.0.directory,
                ".",
                OFlags::TMPFILE | OFlags::EXCL | OFlags::RDWR | OFlags::CLOEXEC,
                Mode::RUSR | Mode::WUSR,
            )
            .map_err(io::Error::from)?,
        );
        fs::fallocate(&file, FallocateFlags::empty(), 0, payload_bytes).map_err(io::Error::from)?;
        let digest = {
            let mut writer = BufWriter::with_capacity(BUFFER_BYTES, &file);
            let digest = write_payload(&mut writer, payload_bytes, write)?;
            writer.flush()?;
            digest
        };
        file.sync_all()?;
        let metadata = file.metadata()?;
        if !metadata.is_file() || metadata.nlink() != 0 || metadata.len() != payload_bytes {
            return Err(Error::State("local image anonymous extent differs".into()));
        }
        let allocated = allocated_bytes(&metadata)?;
        if allocated > reservation.bytes {
            return Err(Error::resource(
                "local-image-store",
                "retain-data-blocks",
                allocated,
                reservation.bytes,
            ));
        }
        self.require_free(0)?;
        Ok(LocalImageExtent {
            file,
            payload_bytes,
            digest,
            _reservation: reservation,
        })
    }
}
impl LocalImageExtent {
    pub fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }
    pub fn reserved_bytes(&self) -> u64 {
        self._reservation.bytes
    }
    /// Filesystem-reported allocated data blocks; not global physical usage
    /// or a promise about filesystem metadata, COW or device writeback.
    pub fn allocated_bytes(&self) -> Result<u64> {
        allocated_bytes(&self.file.metadata()?)
    }
    /// A per-file advisory hint only; no global cache flush or cold-media
    /// guarantee. Useful for explicit isolated transfer measurements.
    pub fn advise_drop_cache(&self) -> Result<()> {
        fs::fadvise(&self.file, 0, None, Advice::DontNeed).map_err(io::Error::from)?;
        Ok(())
    }
    /// Same original descriptor, independent positioned cursor. The
    /// independently retained expected digest is never read from disk.
    /// Publish no decoded value before exact extent and digest verification.
    pub fn read<T>(&self, decode: impl FnOnce(&mut dyn Read, u64) -> Result<T>) -> Result<T> {
        if self.file.metadata()?.len() != self.payload_bytes {
            return Err(Error::Malformed("local image extent differs".into()));
        }
        let mut reader = BufReader::with_capacity(BUFFER_BYTES, positioned_reader(&self.file)?);
        let (candidate, digest) = read_payload(&mut reader, self.payload_bytes, decode)?;
        let mut extra = [0u8; 1];
        if digest != self.digest
            || reader.read(&mut extra)? != 0
            || self.file.metadata()?.len() != self.payload_bytes
        {
            return Err(Error::Malformed(
                "local image integrity/extent mismatch".into(),
            ));
        }
        Ok(candidate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::FileExt;
    #[test]
    fn anonymous_image_is_bounded_verified_and_owned() {
        let path = std::env::temp_dir().join(format!("zg-local-image-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir(&self.0);
            }
        }
        let _cleanup = Cleanup(path.clone());
        let store = LocalImageStore::open(&path, 1024 * 1024, 1).unwrap();
        let charge = store.0.block_bytes;
        let image = store
            .write(4, |w| {
                w.write_all(b"root")?;
                Ok(())
            })
            .unwrap();
        let read = || {
            image.read(|r, n| {
                assert_eq!(n, 4);
                let mut bytes = [0; 4];
                r.read_exact(&mut bytes)?;
                Ok(bytes)
            })
        };
        assert_eq!(read().unwrap(), *b"root");
        assert_eq!(read().unwrap(), *b"root");
        assert_eq!(image.reserved_bytes(), charge);
        assert!(image.allocated_bytes().unwrap() <= charge);
        assert_eq!(image.file.metadata().unwrap().nlink(), 0);
        assert_eq!(image.file.metadata().unwrap().mode() & 0o077, 0);
        assert_eq!(store.reserved_bytes(), charge);
        assert_eq!(std::fs::read_dir(&path).unwrap().count(), 0);
        assert!(matches!(
            store.write(1024 * 1024, |_| panic!("quota must precede IO")),
            Err(Error::Resource(_))
        ));
        assert!(
            store
                .write(4, |w| {
                    w.write_all(b"x")?;
                    Ok(())
                })
                .is_err()
        );
        assert!(
            store
                .write(4, |w| {
                    w.write_all(b"oversized")?;
                    Ok(())
                })
                .is_err()
        );
        assert!(
            store
                .write(4, |w| {
                    w.write_all(b"ab")?;
                    w.flush()?;
                    Err(Error::State("cancelled".into()))
                })
                .is_err()
        );
        assert_eq!(store.reserved_bytes(), charge);
        assert!(LocalImageStore::open(&path, 1024 * 1024, 1).is_err());
        assert!(image.read(|_, _| Ok(())).is_err());
        image.file.write_at(b"x", 0).unwrap();
        assert!(matches!(read(), Err(Error::Malformed(_))));
        image.file.set_len(3).unwrap();
        assert!(matches!(read(), Err(Error::Malformed(_))));
        let held = Arc::new(image);
        let peer = held.clone();
        drop(held);
        assert_eq!(store.reserved_bytes(), charge);
        drop(peer);
        assert_eq!(store.reserved_bytes(), 0);
        drop(store);
        let tight = LocalImageStore::open(&path, 1024 * 1024, u64::MAX).unwrap();
        assert!(matches!(
            tight.write(4, |_| panic!("free floor must precede IO")),
            Err(Error::Resource(_))
        ));
        assert_eq!(tight.reserved_bytes(), 0);
        assert_eq!(std::fs::read_dir(&path).unwrap().count(), 0);
    }
}
