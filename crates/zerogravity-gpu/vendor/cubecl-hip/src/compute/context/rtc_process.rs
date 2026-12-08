//! Cold compiler-only exec workers. The original actor lowers and loads every
//! kernel; subprocesses own no HIP device, stream, module or model state.
use super::*;
use crate::prepared_native::{HipNativeAdmission, NativeRetention};
use cubecl_hip_sys::RtcLibraryIdentity;
use std::{
    fs::File,
    io::{self, Read, Write},
    os::{
        fd::{AsRawFd, OwnedFd},
        unix::{
            fs::{FileExt, PermissionsExt},
            net::UnixStream,
            process::CommandExt,
        },
    },
    path::Path,
    process::{Child, Command, ExitCode, Stdio},
    sync::{
        OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};

const WORKER_ARG: &str = "--internal-hiprtc-worker-v1";
const HELLO: &[u8; 8] = b"ZGRTC001";
const MIB: usize = 1024 * 1024;
const CATALOGUE_BYTES: usize = 32 * MIB;
const PARENT_COMPILER_BYTES: usize = 512 * MIB;
const WORKER_BYTES: usize = 480 * MIB;
const MAX_WORKERS: usize = 16;
const MAX_CODE: usize = 64 * MIB;
const IO_TIMEOUT: Duration = Duration::from_secs(120);
static EXECUTABLE: OnceLock<File> = OnceLock::new();

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
fn compilation(error: impl std::fmt::Display) -> LaunchError {
    CompilationError::Generic {
        reason: error.to_string(),
        backtrace: BackTrace::capture(),
    }
    .into()
}

/// An embedding host may register an explicitly trusted executable which
/// implements [hiprtc_worker_entry] before normal application initialization.
/// Pin its opened ELF file; never resolve a command from PATH or model input.
/// No registration (or unsupported physical admission) means serial RTC.
pub fn register_hiprtc_worker(executable: &Path) -> io::Result<()> {
    if !executable.is_absolute() {
        return Err(invalid("HIPRTC worker executable must be absolute"));
    }
    let file = File::open(executable)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.permissions().mode() & 0o111 == 0 {
        return Err(invalid("HIPRTC worker executable is not executable"));
    }
    let mut magic = [0; 4];
    file.read_exact_at(&mut magic, 0)?;
    if magic != *b"\x7fELF" {
        return Err(invalid("HIPRTC worker requires an ELF executable"));
    }
    EXECUTABLE
        .set(file)
        .map_err(|_| invalid("HIPRTC worker executable already registered"))
}

fn read_length(reader: &mut impl Read) -> io::Result<usize> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}
fn write_length(writer: &mut impl Write, bytes: usize) -> io::Result<()> {
    let bytes = u32::try_from(bytes).map_err(|_| invalid("HIPRTC frame length"))?;
    writer.write_all(&bytes.to_le_bytes())
}
fn bytes(size: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    out.try_reserve_exact(size).map_err(io::Error::other)?;
    if out.capacity() != size {
        return Err(invalid("HIPRTC frame allocation extent"));
    }
    out.resize(size, 0);
    Ok(out)
}

/// Return the worker exit code only for the private compiler-only invocation.
/// Call before constructing a runtime, logging or any GPU context.
pub fn hiprtc_worker_entry() -> Option<ExitCode> {
    let mut args = std::env::args_os().skip(1);
    if args.next()?.as_os_str() != WORKER_ARG {
        return None;
    }
    Some(match worker_main(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!(
                "HIPRTC worker: {}",
                error.to_string().chars().take(512).collect::<String>()
            );
            ExitCode::FAILURE
        }
    })
}

fn worker_main(mut args: impl Iterator<Item = std::ffi::OsString>) -> io::Result<()> {
    let path = args
        .next()
        .ok_or_else(|| invalid("HIPRTC library path"))?
        .into();
    let stamp = args
        .next()
        .and_then(|s| s.into_string().ok())
        .ok_or_else(|| invalid("HIPRTC library identity"))?;
    let include = args
        .next()
        .and_then(|s| s.into_string().ok())
        .ok_or_else(|| invalid("HIPRTC include"))?;
    let target = args
        .next()
        .and_then(|s| s.into_string().ok())
        .ok_or_else(|| invalid("HIPRTC target"))?;
    let version = args
        .next()
        .and_then(|s| s.into_string().ok())
        .ok_or_else(|| invalid("HIPRTC version"))?;
    if args.next().is_some()
        || !include.starts_with("-I/")
        || !target.starts_with("--gpu-architecture=gfx")
    {
        return Err(invalid("HIPRTC worker option identity"));
    }
    let include = CString::new(include).map_err(io::Error::other)?;
    let target = CString::new(target).map_err(io::Error::other)?;
    cubecl_hip_sys::initialize_rtc_worker(&RtcLibraryIdentity { path, stamp }).map_err(invalid)?;
    if rtc_version()? != version {
        return Err(invalid("HIPRTC worker version differs"));
    }
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    output.write_all(HELLO)?;
    output.flush()?;
    loop {
        let size = read_length(&mut input)?;
        if size == 0 {
            return Ok(());
        }
        if size > CATALOGUE_BYTES {
            return Err(invalid("HIPRTC worker source extent"));
        }
        let mut source = bytes(size)?;
        input.read_exact(&mut source)?;
        let source = std::str::from_utf8(&source).map_err(io::Error::other)?;
        let code = compile_rtc(source, None, &include, Some(&target)).map_err(io::Error::other)?;
        if code.is_empty() || code.len() > MAX_CODE {
            return Err(invalid("HIPRTC worker code extent"));
        }
        write_length(&mut output, code.len())?;
        output.write_all(bytemuck::cast_slice(&code))?;
        output.flush()?;
    }
}

fn rtc_version() -> io::Result<String> {
    let (mut major, mut minor) = (0, 0);
    // SAFETY: RTC writes two live stack integers, no GPU context.
    checked("hiprtcVersion", unsafe {
        cubecl_hip_sys::hiprtcVersion(&mut major, &mut minor)
    })
    .map_err(io::Error::other)?;
    Ok(format!("{major}.{minor}"))
}

pub(super) struct ProcessCompiler {
    executable: &'static File,
    library: &'static RtcLibraryIdentity,
    include: CString,
    target: CString,
    version: String,
    workers: usize,
    worker_bytes: usize,
    _storage: NativeRetention,
}

impl ProcessCompiler {
    pub(super) fn for_catalogue(
        fingerprint: &str,
        count: usize,
        admission: &dyn HipNativeAdmission,
    ) -> Result<Option<Self>, LaunchError> {
        let Some(executable) = EXECUTABLE.get() else {
            return Ok(None);
        };
        // The engine separately authorizes the original measured device/runtime.
        let Some(arch) = fingerprint.strip_prefix("hip-kernel_") else {
            return Ok(None);
        };
        let budget = admission.parallel_compiler_bytes().map_err(compilation)?;
        let workers = (budget.saturating_sub(PARENT_COMPILER_BYTES) / WORKER_BYTES)
            .min(MAX_WORKERS)
            .min(count)
            .min(std::thread::available_parallelism().map_or(1, usize::from));
        if workers < 2 {
            return Ok(None);
        }
        let Some(library) = cubecl_hip_sys::rtc_library_identity() else {
            return Ok(None);
        };
        let Some(storage) = admission
            .reserve_catalogue_reuse(CATALOGUE_BYTES)
            .map_err(compilation)?
        else {
            return Ok(None);
        };
        let include = rtc_include_option()?;
        let target = CString::new(format!("--gpu-architecture={arch}")).map_err(compilation)?;
        let version = rtc_version().map_err(compilation)?;
        Ok(Some(Self {
            executable,
            library,
            include,
            target,
            version,
            workers,
            worker_bytes: WORKER_BYTES,
            _storage: storage,
        }))
    }

    fn spawn<'a>(&self, unknown: &'a AtomicBool) -> io::Result<(Worker<'a>, UnixStream)> {
        let (parent, child) = UnixStream::pair()?;
        parent.set_read_timeout(Some(IO_TIMEOUT))?;
        parent.set_write_timeout(Some(IO_TIMEOUT))?;
        let mut command = Command::new(format!("/proc/self/fd/{}", self.executable.as_raw_fd()));
        use std::os::unix::ffi::OsStrExt;
        command
            .arg(WORKER_ARG)
            .arg(&self.library.path)
            .arg(&self.library.stamp)
            .arg(std::ffi::OsStr::from_bytes(self.include.to_bytes()))
            .arg(std::ffi::OsStr::from_bytes(self.target.to_bytes()))
            .arg(&self.version)
            .stdin(Stdio::from(OwnedFd::from(child.try_clone()?)))
            .stdout(Stdio::from(OwnedFd::from(child)))
            .stderr(Stdio::inherit());
        let parent_pid = std::process::id() as libc::pid_t;
        let limit = libc::rlimit {
            rlim_cur: self.worker_bytes as libc::rlim_t,
            rlim_max: self.worker_bytes as libc::rlim_t,
        };
        // SAFETY: async-signal-safe Linux syscalls only, no runtime/library work
        // after fork. The child execs the held executable immediately.
        unsafe {
            command.pre_exec(move || {
                if libc::prctl(
                    libc::PR_SET_PDEATHSIG,
                    libc::SIGKILL as libc::c_ulong,
                    0,
                    0,
                    0,
                ) != 0
                    || libc::setrlimit(libc::RLIMIT_AS, &limit) != 0
                    // Do not inherit a driver descriptor or another host
                    // capability. Keep the executable fd until exec resolves it.
                    || libc::syscall(libc::SYS_close_range, 3u32, u32::MAX, libc::CLOSE_RANGE_CLOEXEC) != 0
                {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != parent_pid {
                    return Err(io::Error::from_raw_os_error(libc::ECHILD));
                }
                Ok(())
            });
        }
        let child = command.spawn()?;
        Ok((
            Worker {
                child: Some(child),
                unknown,
            },
            parent,
        ))
    }

    fn compile_part(
        &self,
        sources: Vec<&mut SourceCode>,
        remaining: &AtomicUsize,
        unknown: &AtomicBool,
    ) -> io::Result<()> {
        let (worker, mut pipe) = self.spawn(unknown)?;
        let mut hello = [0; HELLO.len()];
        pipe.read_exact(&mut hello)?;
        if &hello != HELLO {
            return Err(invalid("HIPRTC worker protocol identity"));
        }
        for source in sources {
            write_length(&mut pipe, source.source.len())?;
            pipe.write_all(source.source.as_bytes())?;
            let count = read_length(&mut pipe)?;
            if count == 0 || count > MAX_CODE {
                return Err(invalid("HIPRTC returned code extent"));
            }
            remaining
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                    n.checked_sub(count)
                })
                .map_err(|_| invalid("HIPRTC catalogue code budget"))?;
            let mut code = Vec::<i8>::new();
            code.try_reserve_exact(count).map_err(io::Error::other)?;
            if code.capacity() != count {
                return Err(invalid("HIPRTC code allocation extent"));
            }
            code.resize(count, 0);
            pipe.read_exact(bytemuck::cast_slice_mut(&mut code))?;
            source.code = code;
        }
        write_length(&mut pipe, 0)?;
        if pipe.read(&mut [0; 1])? != 0 {
            return Err(invalid("HIPRTC worker trailing response"));
        }
        worker.finish()
    }

    fn compile(
        &self,
        sources: &mut [SourceCode],
        remaining: usize,
        admission: &dyn HipNativeAdmission,
    ) -> Result<bool, LaunchError> {
        let width = self.workers.min(sources.len());
        if width < 2 {
            return Ok(false);
        }
        let mut parts = (0..width).map(|_| Vec::new()).collect::<Vec<_>>();
        for (i, source) in sources.iter_mut().enumerate() {
            parts[i % width].push(source);
        }
        let remaining = AtomicUsize::new(remaining);
        let unknown = AtomicBool::new(false);
        let result = std::thread::scope(|scope| {
            let mut tasks = Vec::with_capacity(width);
            let mut result = Ok(());
            for part in parts {
                let remaining = &remaining;
                let unknown = &unknown;
                match std::thread::Builder::new()
                    .stack_size(MIB)
                    .spawn_scoped(scope, move || self.compile_part(part, remaining, unknown))
                {
                    Ok(task) => tasks.push(task),
                    Err(error) => {
                        result = Err(error);
                        break;
                    }
                }
            }
            for task in tasks {
                let checked = task
                    .join()
                    .unwrap_or_else(|_| Err(io::Error::other("HIPRTC worker supervisor panicked")));
                result = result.and(checked);
            }
            result
        });
        if unknown.load(Ordering::Acquire) {
            admission.fence_unknown();
            return Err(compilation("HIPRTC worker termination is unknown"));
        }
        match result {
            Ok(()) => {
                admission.require_usable().map_err(compilation)?;
                Ok(true)
            }
            Err(error) => {
                // No module has been loaded; all compiler-only children reaped.
                // Retry with the original serial owner (or surface its real error).
                log::warn!("HIPRTC subprocess catalogue unavailable, using serial: {error}");
                Ok(false)
            }
        }
    }
}

/// Own the exact child until wait proves retirement, including on unwind.
struct Worker<'a> {
    child: Option<Child>,
    unknown: &'a AtomicBool,
}
impl Worker<'_> {
    fn finish(mut self) -> io::Result<()> {
        let deadline = Instant::now() + IO_TIMEOUT;
        loop {
            if let Some(status) = self
                .child
                .as_mut()
                .expect("live compiler child")
                .try_wait()?
            {
                self.child = None;
                return if status.success() {
                    Ok(())
                } else {
                    Err(io::Error::other(format!("HIPRTC worker exited {status}")))
                };
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "HIPRTC worker exit",
                ));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}
impl Drop for Worker<'_> {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            if child.wait().is_err() {
                self.unknown.store(true, Ordering::Release);
                // Keep the exact child identity when retirement cannot be proved.
                std::mem::forget(child);
            }
        }
    }
}

struct SourceCode {
    source: String,
    code: Vec<i8>,
}
struct PendingKernel<'a> {
    id: &'a KernelId,
    entrypoint: String,
    cube_dim: CubeDim,
    shared: usize,
    io: Option<Vec<BufferIOAttr>>,
    recording: CompilationRecording,
    source: usize,
    first: bool,
}

impl HipContext {
    pub(super) fn compile_process_catalogue(
        &mut self,
        kernels: &[(Box<dyn CubeKernel>, KernelId)],
        admission: &dyn HipNativeAdmission,
        compiler: &ProcessCompiler,
    ) -> Result<bool, LaunchError> {
        // Both vectors, exact generated strings and returned code are charged
        // before retention. Leave a fixed small metadata/IPC allowance.
        let mut pending = Vec::new();
        let mut sources = Vec::<SourceCode>::new();
        if pending.try_reserve_exact(kernels.len()).is_err()
            || sources.try_reserve_exact(kernels.len()).is_err()
        {
            return Ok(false);
        }
        let Some(mut remaining) = CATALOGUE_BYTES.checked_sub(
            MIB + pending.capacity() * size_of::<PendingKernel>()
                + sources.capacity() * size_of::<SourceCode>(),
        ) else {
            return Ok(false);
        };
        for (kernel, id) in kernels {
            self.require_compilable(id)?;
            let mut recording = CompilationRecording::new(id);
            let jit = self.lower_kernel(id, &**kernel, &mut recording)?;
            #[cfg(feature = "llvm")]
            if matches!(jit.repr, Some(HipRepresentation::Llvm(_))) {
                return Ok(false);
            }
            let shared = jit
                .repr
                .as_ref()
                .map_or(0, |repr| repr.shared_memory_size());
            let source = sources.iter().position(|s| s.source == jit.source);
            let first = source.is_none();
            let Some(next) = remaining.checked_sub(
                jit.entrypoint_name.capacity()
                    + jit
                        .io
                        .as_ref()
                        .map_or(0, |io| io.capacity() * size_of::<BufferIOAttr>())
                    + if first { jit.source.capacity() } else { 0 },
            ) else {
                return Ok(false);
            };
            remaining = next;
            let source = source.unwrap_or_else(|| {
                let index = sources.len();
                sources.push(SourceCode {
                    source: jit.source,
                    code: Vec::new(),
                });
                index
            });
            pending.push(PendingKernel {
                id,
                entrypoint: jit.entrypoint_name,
                cube_dim: jit.cube_dim,
                shared,
                io: jit.io,
                recording,
                source,
                first,
            });
        }
        let start = Instant::now();
        if !compiler.compile(&mut sources, remaining, admission)? {
            return Ok(false);
        }
        log::debug!(
            "HIPRTC compiled {} unique sources for {} modules with {} processes in {:?}",
            sources.len(),
            pending.len(),
            compiler.workers.min(sources.len()),
            start.elapsed()
        );
        // All compiler processes have exited. The original actor validates,
        // admits and loads every separate module exactly as in the serial path.
        for kernel in pending {
            self.require_compilable(kernel.id)?;
            self.load_compiled_binary(
                &sources[kernel.source].code,
                kernel.id.clone(),
                kernel.entrypoint,
                kernel.cube_dim,
                kernel.shared,
                kernel.io.map(Arc::from),
            )?;
            if kernel.first {
                kernel.recording.compiled(false);
            } else {
                kernel.recording.loaded();
            }
        }
        Ok(true)
    }
}
