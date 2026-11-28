//! Explicit text/JSONL destinations with private bounded session retention.
use super::{Level, Record, clock, now_ms};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    time::Instant,
};
const SEGMENT_BYTES: u64 = 4 * 1024 * 1024;
const SEGMENTS: u64 = 4;
const RETAIN_CLOSED: usize = 16;

#[derive(Clone, Copy, Debug)]
pub enum Format {
    Text,
    Jsonl,
}
struct Session {
    directory: PathBuf,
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
fn segment_path(directory: &Path, segment: u64) -> PathBuf {
    directory.join(format!("events-{segment:016x}.jsonl"))
}
fn segment_name(name: &str) -> bool {
    name.strip_prefix("events-")
        .and_then(|value| value.strip_suffix(".jsonl"))
        .is_some_and(|value| value.len() == 16 && value.bytes().all(|b| b.is_ascii_hexdigit()))
}

impl Session {
    fn open(root: &Path) -> io::Result<Self> {
        private_directory(root, true)?;
        // Serialize directory publication and pruning, never session writes.
        let retention = private_file(&root.join(".retention"), false)?;
        retention.lock()?;
        let stamp = now_ms();
        let mut ordinal = 0u64;
        let directory = loop {
            let path = root.join(format!(
                "session-{stamp:020}-{}-{ordinal}",
                std::process::id()
            ));
            match private_directory(&path, false) {
                Ok(()) => break path,
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => ordinal += 1,
                Err(error) => return Err(error),
            }
        };
        let lock = private_file(&directory.join(".active"), true)?;
        lock.lock()?;
        let file = private_file(&segment_path(&directory, 0), true)?;
        let session = Self {
            directory,
            _lock: lock,
            file,
            segment: 0,
            written: 0,
        };
        prune(root, &session.directory)?;
        drop(retention);
        Ok(session)
    }
    fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.written > 0 && self.written.saturating_add(bytes.len() as u64) > SEGMENT_BYTES {
            self.file.sync_all()?;
            self.segment = self
                .segment
                .checked_add(1)
                .ok_or_else(|| invalid("log segment overflow"))?;
            self.file = private_file(&segment_path(&self.directory, self.segment), true)?;
            self.written = 0;
            if self.segment >= SEGMENTS {
                fs::remove_file(segment_path(&self.directory, self.segment - SEGMENTS))?;
            }
        }
        self.file.write_all(bytes)?;
        self.written += bytes.len() as u64;
        self.file.flush()
    }
}

/// Only our exact session directories and segment files are candidates.
/// A crashed session releases its lock; a live concurrent host never does.
fn prune(root: &Path, current: &Path) -> io::Result<()> {
    let mut closed = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(rest) = name.strip_prefix("session-") else {
            continue;
        };
        let parts: Vec<_> = rest.split('-').collect();
        if parts.len() != 3
            || parts[0].len() != 20
            || !parts
                .iter()
                .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
            || entry.path() == current
            || !entry.file_type()?.is_dir()
            || private_metadata(&entry.metadata()?).is_err()
        {
            continue;
        }
        let path = entry.path();
        let lock_path = path.join(".active");
        if !fs::symlink_metadata(&lock_path).is_ok_and(|m| m.is_file()) {
            continue;
        }
        let Ok(lock) = OpenOptions::new().read(true).write(true).open(&lock_path) else {
            continue;
        };
        if lock.try_lock().is_ok() {
            closed.push((path, lock));
        }
    }
    closed.sort_by(|a, b| b.0.cmp(&a.0));
    for (path, _lock) in closed.into_iter().skip(RETAIN_CLOSED) {
        let files = fs::read_dir(&path)?.collect::<io::Result<Vec<_>>>()?;
        if !files.iter().all(|file| {
            file.file_type().is_ok_and(|kind| kind.is_file())
                && file
                    .file_name()
                    .to_str()
                    .is_some_and(|name| name == ".active" || segment_name(name))
        }) {
            continue;
        }
        for file in files {
            if file.file_name() != ".active" {
                fs::remove_file(file.path())?;
            }
        }
        fs::remove_file(path.join(".active"))?;
        fs::remove_dir(path)?;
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
        let file = private_file(path, false)?;
        file.try_lock().map_err(io::Error::other)?;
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
                segment_path(&session.directory, session.segment).display()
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

    #[test]
    fn private_live_sessions_rotate_and_retain_closed_history() -> io::Result<()> {
        struct Temp(PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let root = std::env::temp_dir().join(format!(
            "zg-operational-{}-{}",
            std::process::id(),
            now_ms()
        ));
        private_directory(&root, false)?;
        let _cleanup = Temp(root.clone());
        let mut active = Session::open(&root)?;
        let active_path = active.directory.clone();
        let concurrent = Session::open(&root)?;
        let other_path = concurrent.directory.clone();
        // Real complete records remain bounded within four segments.
        let mut line = vec![b'x'; SEGMENT_BYTES as usize - 1];
        line.push(b'\n');
        for _ in 0..SEGMENTS + 2 {
            active.append(&line)?;
        }
        assert!(!segment_path(&active_path, 0).exists());
        assert_eq!(fs::read_dir(&active_path)?.count(), SEGMENTS as usize + 1);
        assert_eq!(
            fs::metadata(segment_path(&active_path, active.segment))?.len(),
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
        drop((active, concurrent, newest));
        Ok(())
    }
}
