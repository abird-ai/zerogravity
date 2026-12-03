//! Explicit text/JSONL destinations with private bounded session retention.
use super::{Level, Record, clock, now_ms};
use std::{
    ffi::OsString,
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
    time::Instant,
};
#[cfg_attr(windows, path = "writer/windows.rs")]
#[cfg_attr(not(windows), path = "writer/portable.rs")]
mod storage;
use storage::Directory;

const SEGMENT_BYTES: u64 = 4 * 1024 * 1024;
const SEGMENTS: u64 = 4;
const RETAIN_CLOSED: usize = 16;

#[derive(Clone, Copy, Debug)]
pub enum Format {
    Text,
    Jsonl,
}
struct Session {
    directory: Directory,
    // A held OS file lock identifies a live session, including during rotation.
    _lock: File,
    file: File,
    segment: u64,
    written: u64,
}
enum Destination {
    Stderr,
    Explicit { path: PathBuf, file: File },
    Session(Session),
}
pub struct Writer {
    destination: Destination,
    jsonl: bool,
    minimum: Level,
    started: Instant,
    sequence: u64,
}
fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
fn segment_leaf(segment: u64) -> String {
    format!("events-{segment:016x}.jsonl")
}
fn segment_name(name: &str) -> bool {
    name.strip_prefix("events-")
        .and_then(|value| value.strip_suffix(".jsonl"))
        .is_some_and(|value| value.len() == 16 && value.bytes().all(|b| b.is_ascii_hexdigit()))
}

impl Session {
    fn open(root: &Path) -> io::Result<Self> {
        let root = Directory::root(root)?;
        // Serialize directory publication and pruning, never session writes.
        let retention = root.writable(".retention", false)?;
        retention.lock()?;
        let stamp = now_ms();
        let mut ordinal = 0u64;
        let directory = loop {
            let name = format!("session-{stamp:020}-{}-{ordinal}", std::process::id());
            match root.create(&name) {
                Ok(directory) => break directory,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => ordinal += 1,
                Err(error) => return Err(error),
            }
        };
        let lock = directory.writable(".active", true)?;
        lock.lock()?;
        let file = directory.writable(&segment_leaf(0), true)?;
        let session = Self {
            directory,
            _lock: lock,
            file,
            segment: 0,
            written: 0,
        };
        prune(&root, &session.directory.path)?;
        drop(retention);
        Ok(session)
    }
    fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.written > 0 && self.written.saturating_add(bytes.len() as u64) > SEGMENT_BYTES {
            self.file.sync_all()?;
            let next = self
                .segment
                .checked_add(1)
                .ok_or_else(|| invalid("log segment overflow"))?;
            if next >= SEGMENTS {
                self.directory.expire(&segment_leaf(next - SEGMENTS))?;
            }
            self.file = self.directory.writable(&segment_leaf(next), true)?;
            self.segment = next;
            self.written = 0;
        }
        self.file.write_all(bytes)?;
        self.written += bytes.len() as u64;
        self.file.flush()
    }
}

/// Only our exact session directories and segment files are candidates.
/// A crashed session releases its lock; a live concurrent host never does.
fn prune(root: &Directory, current: &Path) -> io::Result<()> {
    let mut closed = Vec::new();
    for name in root.names()? {
        let name = name?;
        let Some(name) = name.to_str() else { continue };
        let Some(rest) = name.strip_prefix("session-") else {
            continue;
        };
        let parts: Vec<_> = rest.split('-').collect();
        if parts.len() == 3
            && parts[0].len() == 20
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
            && current.file_name() != Some(name.as_ref())
            && let Ok(candidate) = root.closed(name)
        {
            closed.push(candidate);
        }
    }
    closed.sort_by(|a, b| b.0.path.cmp(&a.0.path));
    'sessions: for (directory, lock) in closed.into_iter().skip(RETAIN_CLOSED) {
        let mut segments = Vec::new();
        let mut active = false;
        for name in directory.names()? {
            let name = name?;
            match name.to_str() {
                Some(".active") => active = true,
                Some(name) if segment_name(name) && segments.len() <= SEGMENTS as usize => {
                    let Ok(file) = directory.segment(name) else {
                        continue 'sessions;
                    };
                    segments.push(file);
                }
                _ => continue 'sessions,
            }
        }
        if active {
            for segment in segments {
                if !segment.retire()? {
                    continue 'sessions;
                }
            }
            directory.remove(lock)?;
        }
    }
    Ok(())
}

impl Writer {
    pub fn write(&mut self, record: &Record<'_>) -> io::Result<()> {
        if record.level < self.minimum {
            return Ok(());
        }
        let sequence = self.sequence;
        self.sequence = self.sequence.saturating_add(1);
        let mut line = if self.jsonl {
            serde_json::to_vec(&serde_json::json!({
                "schema": "zerogravity.operational.v1", "pid": std::process::id(),
                "sequence": sequence, "since_start_ms": self.started.elapsed().as_millis(),
                "event": record,
            }))
            .map_err(io::Error::other)?
        } else {
            let mut text = format!(
                "{} {} {:7} [{}] {}",
                clock(record.timestamp_unix_ms),
                record.level.label(),
                record.component,
                record.correlation,
                record.message
            );
            text.push_str(&format!(
                " unix_ms={} pid={} seq={sequence}",
                record.timestamp_unix_ms,
                std::process::id()
            ));
            if let Some(stage) = record.stage {
                text.push_str(&format!(" stage={stage}"));
            }
            if let Some(elapsed) = record.elapsed_ms {
                text.push_str(&format!(" elapsed_ms={elapsed}"));
            }
            if let Some(details) = record.details {
                text.push_str(&format!(" code={}", details.code));
                if let Some(status) = details.status {
                    text.push_str(&format!(" status={status}"));
                }
                if let Some(bytes) = details.requested_bytes {
                    text.push_str(&format!(" requested_bytes={bytes}"));
                }
                if let Some(bytes) = details.available_bytes {
                    text.push_str(&format!(" available_bytes={bytes}"));
                }
                if let Some(code) = details.os_error {
                    text.push_str(&format!(" os_error={code}"));
                }
            }
            for cause in record.causes {
                text.push_str(&format!("; cause: {cause}"));
            }
            text.into_bytes()
        };
        line.push(b'\n');
        match &mut self.destination {
            Destination::Stderr => io::stderr().lock().write_all(&line),
            Destination::Explicit { file, .. } => {
                file.write_all(&line)?;
                file.flush()
            }
            Destination::Session(session) => session.append(&line),
        }
    }
}

impl Writer {
    fn new(destination: Destination, format: Format, minimum: Level) -> Self {
        Self {
            destination,
            jsonl: matches!(format, Format::Jsonl),
            minimum,
            started: Instant::now(),
            sequence: 0,
        }
    }
    pub fn stderr(format: Format, minimum: Level) -> Self {
        Self::new(Destination::Stderr, format, minimum)
    }
    pub fn file(path: &Path, format: Format, minimum: Level) -> io::Result<Self> {
        if !path.is_absolute() {
            return Err(invalid("log destination requires an absolute path"));
        }
        let file = storage::explicit(path)?;
        Ok(Self::new(
            Destination::Explicit {
                path: path.to_owned(),
                file,
            },
            format,
            minimum,
        ))
    }
    /// Explicit private session root; no environment or process hook is consulted.
    pub fn session(root: &Path, minimum: Level) -> io::Result<Self> {
        if !root.is_absolute() {
            return Err(invalid("session log root requires an absolute path"));
        }
        Ok(Self::new(
            Destination::Session(Session::open(root)?),
            Format::Jsonl,
            minimum,
        ))
    }
    pub fn location(&self) -> String {
        match &self.destination {
            Destination::Stderr => "Log: stderr".into(),
            Destination::Explicit { path, .. } => format!("Log: {}", path.display()),
            Destination::Session(session) => format!(
                "Log: {}",
                session
                    .directory
                    .path
                    .join(segment_leaf(session.segment))
                    .display()
            ),
        }
    }
    pub fn flush(&mut self) -> io::Result<()> {
        match &mut self.destination {
            Destination::Stderr => io::stderr().lock().flush(),
            Destination::Explicit { file, .. } => file.sync_all(),
            Destination::Session(session) => session.file.sync_all(),
        }
    }
    pub fn fallback_stderr(&mut self) {
        self.destination = Destination::Stderr;
        self.jsonl = false;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn private_live_sessions_rotate_and_retain_closed_history() -> io::Result<()> {
        struct Temp(PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let temp = std::env::temp_dir().join(format!(
            "zg-operational-{}-{}",
            std::process::id(),
            now_ms()
        ));

        fs::create_dir(&temp)?;
        let _cleanup = Temp(temp.clone());
        #[cfg(windows)]
        {
            let unprotected = temp.join("public.log");
            fs::write(&unprotected, b"untouched")?;
            assert!(Writer::file(&unprotected, Format::Text, Level::Info).is_err());
            assert!(Session::open(&temp).is_err());
            assert_eq!(fs::read(&unprotected)?, b"untouched");
            assert!(!temp.join(".retention").exists());
        }
        let root = temp.join("logs");
        let mut active = Session::open(&root)?;
        let active_path = active.directory.path.clone();
        let concurrent = Session::open(&root)?;
        let other_path = concurrent.directory.path.clone();
        // Real complete records remain bounded within four segments.
        let mut line = vec![b'x'; SEGMENT_BYTES as usize - 1];
        line.push(b'\n');
        for _ in 0..SEGMENTS {
            active.append(&line)?;
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            let held = fs::OpenOptions::new()
                .read(true)
                .share_mode(1 | 2)
                .open(active_path.join(segment_leaf(0)))?;
            assert!(active.append(&line).is_err());
            assert_eq!(fs::read_dir(&active_path)?.count(), SEGMENTS as usize + 1);
            drop(held);
        }
        active.append(&line)?;
        active.append(&line)?;
        assert!(!active_path.join(segment_leaf(0)).exists());
        assert_eq!(fs::read_dir(&active_path)?.count(), SEGMENTS as usize + 1);
        assert_eq!(
            fs::metadata(active_path.join(segment_leaf(active.segment)))?.len(),
            SEGMENT_BYTES
        );
        let unrelated = root.join("user-not-a-session.log");
        fs::write(&unrelated, b"untouched")?;
        for _ in 0..RETAIN_CLOSED + 3 {
            let session = Session::open(&root)?;
            session.file.sync_all()?;
            drop(session);
        }
        // One more open performs retention on the already closed sessions.
        let newest = Session::open(&root)?;
        assert!(active_path.is_dir() && other_path.is_dir());
        assert_eq!(fs::read(&unrelated)?, b"untouched");
        assert_eq!(
            fs::read_dir(&root)?
                .filter_map(Result::ok)
                .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
                .count(),
            RETAIN_CLOSED + 3
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&active_path)?.permissions().mode() & 0o777,
                0o700
            );
            assert_eq!(active.file.metadata()?.permissions().mode() & 0o777, 0o600);
        }
        #[cfg(windows)]
        {
            use zerogravity_core::windows_filesystem::PrivateOwner;
            let owner = PrivateOwner::current()?;
            owner.require_private(&active.file)?;
            owner.require_private(&active._lock)?;
            assert!(fs::remove_file(active_path.join(".active")).is_err());
            let path = root.join("explicit.log");
            for n in 1..=2 {
                let writer = Writer::file(&path, Format::Text, Level::Info)?;
                let Destination::Explicit { mut file, .. } = writer.destination else {
                    unreachable!()
                };
                owner.require_private(&file)?;
                assert!(Writer::file(&path, Format::Text, Level::Info).is_err());
                assert!(fs::remove_file(&path).is_err());
                file.write_all(b"log")?;
                file.sync_all()?;
                assert_eq!(fs::read(&path)?, b"log".repeat(n));
            }
            assert_eq!(fs::read(path)?, b"loglog");
        }
        drop((active, concurrent, newest));
        Ok(())
    }
}
