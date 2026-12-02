//! Foreground process ownership and native attachment policy.
#[cfg(all(
    any(feature = "tui", feature = "web"),
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
mod ui;
#[cfg(all(
    any(feature = "tui", feature = "web"),
    feature = "native",
    any(target_os = "linux", target_os = "macos")
))]
pub(crate) use ui::{UiClient, UiOptions, run_ui};
#[cfg(all(windows, feature = "native"))]
pub(crate) const WINDOWS_UI_POLICY: &str = "Windows native UI attachment and automatic embedding are unavailable. Pass --embedded for a private Service, or connect an SDK client to daemon.";

const MCP_UNAVAILABLE: &str = if cfg!(windows) {
    "MCP stdio is unavailable on Windows: inherited stdio cannot yet be cancelled and joined. Use daemon with a native SDK client."
} else {
    "MCP process hosting requires the mcp feature"
};

pub(crate) fn help(mcp: bool) {
    if mcp {
        println!(
            "USAGE: zerogravity mcp --stdio [--connect PATH | --embedded | --endpoint PATH | --instance NAME]"
        );
        if cfg!(windows) {
            println!("{MCP_UNAVAILABLE}");
            return;
        }
        println!(
            "Default: authenticate the selected native host, or reserve its endpoint before creating a Service. Requires Linux or macOS and the mcp feature."
        );
    } else {
        println!("USAGE: zerogravity daemon [--endpoint PATH | --instance NAME]");
        if cfg!(windows) {
            println!(
                "Foreground native named-pipe owner. Use --instance NAME or the SDK's local pipe path. Ctrl-C or Ctrl-Break requests joined shutdown."
            );
        } else {
            println!("Foreground native control owner; SIGINT/SIGTERM joins Service cleanup.");
        }
    }
    println!("Host creation: [--config FILE | --profile NAME] [--offline] [--allow LIST]");
    println!(
        "--allow: author,prepare,activate,run,manage_models,manage_sources,manage_settings,manage_listeners,maintain_cache,preview_acquisition,acquire,control_download,online_sources,private_details"
    );
    println!(
        "Observation is enabled by default. Host creation options refuse attachment to an existing host."
    );
    println!(
        "No model is loaded or acquired during bootstrap. Daemon hosting requires Linux, macOS or Windows and the native feature."
    );
}

pub(crate) fn run(
    mcp: bool,
    args: Vec<String>,
    selection: Option<(&'static str, String)>,
    offline: bool,
) -> zerogravity::Result<()> {
    if mcp && cfg!(windows) {
        // Refuse before discovery, Service construction, or touching inherited handles.
        return Err(zerogravity::Error::Unsupported(MCP_UNAVAILABLE.into()));
    }
    #[cfg(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    ))]
    {
        crate::output::operational::start(crate::output::operational::Mode::Service);
        let options = host::Options::parse(mcp, args, selection, offline)?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        runtime.block_on(host::run(options))
    }
    #[cfg(not(all(
        feature = "native",
        any(target_os = "linux", target_os = "macos", windows)
    )))]
    {
        let _ = (mcp, args, selection, offline);
        Err(zerogravity::Error::Unsupported(
            "native process hosting requires Linux, macOS or Windows and the native feature".into(),
        ))
    }
}

#[cfg(all(
    feature = "native",
    any(target_os = "linux", target_os = "macos", windows)
))]
mod host {
    use std::{
        io,
        path::PathBuf,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        time::Duration,
    };
    use zerogravity::{
        Error, Result, Service,
        client::{
            ControlClient,
            adapter::{AdapterClient, Grants, ManagementContext},
        },
        native::{BoundEndpoint, Endpoint, EndpointOwnership, RunningServer},
    };

    fn failure(error: impl std::fmt::Display) -> Error {
        Error::State(error.to_string())
    }
    fn bad(message: &str) -> Error {
        Error::Malformed(message.into())
    }

    pub(super) struct Options {
        mcp: bool,
        attach: bool,
        #[cfg(all(unix, any(feature = "tui", feature = "web")))]
        ui: bool,
        endpoint: Option<PathBuf>,
        instance: Option<String>,
        connect: bool,
        embedded: bool,
        selection: Option<(&'static str, String)>,
        grants: Grants,
        host_policy: bool,
    }
    impl Options {
        pub(super) fn parse(
            mcp: bool,
            args: Vec<String>,
            selection: Option<(&'static str, String)>,
            offline: bool,
        ) -> Result<Self> {
            Self::parse_mode(mcp, false, args, selection, offline)
        }
        #[cfg(all(unix, any(feature = "tui", feature = "web")))]
        pub(super) fn parse_ui(
            args: Vec<String>,
            selection: Option<(&'static str, String)>,
            offline: bool,
        ) -> Result<Self> {
            Self::parse_mode(false, true, args, selection, offline)
        }
        fn parse_mode(
            mcp: bool,
            ui: bool,
            args: Vec<String>,
            selection: Option<(&'static str, String)>,
            offline: bool,
        ) -> Result<Self> {
            if mcp && !cfg!(feature = "mcp") {
                return Err(Error::Unsupported(super::MCP_UNAVAILABLE.into()));
            }
            let mut value = Self {
                mcp,
                attach: mcp || ui,
                #[cfg(all(unix, any(feature = "tui", feature = "web")))]
                ui,
                endpoint: None,
                instance: None,
                connect: false,
                embedded: false,
                host_policy: selection.is_some() || offline,
                selection,
                grants: Grants {
                    observe: true,
                    ..Grants::default()
                },
            };
            let mut stdio = false;
            let mut mode = false;
            let mut args = args.into_iter();
            while let Some(raw) = args.next() {
                let (flag, inline) = raw
                    .split_once('=')
                    .map_or((raw.as_str(), None), |(a, b)| (a, Some(b)));
                match flag {
                    "--stdio" if inline.is_none() && mcp && !stdio => stdio = true,
                    "--embedded" if inline.is_none() && (mcp || ui) && !mode => {
                        value.embedded = true;
                        mode = true;
                    }
                    "--endpoint" | "--connect" | "--instance"
                        if !mode && (mcp || ui || flag != "--connect") =>
                    {
                        let item = inline
                            .map(str::to_owned)
                            .or_else(|| args.next())
                            .ok_or_else(|| bad("endpoint selector requires a value"))?;
                        if item.is_empty() {
                            return Err(bad("endpoint selector requires a nonempty value"));
                        }
                        if flag == "--instance" {
                            value.instance = Some(item);
                        } else {
                            value.endpoint = Some(item.into());
                            value.connect = flag == "--connect";
                        }
                        mode = true;
                    }
                    "--allow" => {
                        value.host_policy = true;
                        let list = inline
                            .map(str::to_owned)
                            .or_else(|| args.next())
                            .ok_or_else(|| bad("--allow requires a comma-separated list"))?;
                        for grant in list.split(',') {
                            match grant {
                                "author" => value.grants.author = true,
                                "prepare" => value.grants.prepare = true,
                                "activate" => value.grants.activate = true,
                                "run" => value.grants.run = true,
                                "manage_models" => value.grants.manage_models = true,
                                "manage_sources" => value.grants.manage_sources = true,
                                "manage_settings" => value.grants.manage_settings = true,
                                "manage_listeners" => value.grants.manage_listeners = true,
                                "maintain_cache" => value.grants.maintain_cache = true,
                                "preview_acquisition" => value.grants.preview_acquisition = true,
                                "acquire" => value.grants.acquire = true,
                                "control_download" => value.grants.control_download = true,
                                "online_sources" => value.grants.online_sources = true,
                                "private_details" => value.grants.private_details = true,
                                _ => return Err(bad("unknown --allow grant; see command help")),
                            }
                        }
                    }
                    _ => return Err(bad("invalid process option; see command help")),
                }
            }
            if mcp && !stdio {
                return Err(bad("mcp requires --stdio"));
            }
            if value.connect && value.host_policy {
                return Err(bad("--connect cannot apply host creation options"));
            }
            if offline && (value.grants.online_sources || value.grants.acquire) {
                return Err(bad("--offline conflicts with online_sources or acquire"));
            }
            if !cfg!(feature = "acquisition")
                && (value.grants.preview_acquisition
                    || value.grants.acquire
                    || value.grants.control_download)
            {
                return Err(Error::Unsupported(
                    "acquisition and download-control host grants require the acquisition feature"
                        .into(),
                ));
            }
            Ok(value)
        }
        fn endpoint(&self) -> Result<Endpoint> {
            self.endpoint.as_ref().map_or_else(
                || {
                    Endpoint::for_instance(self.instance.as_deref().unwrap_or("default"))
                        .map_err(failure)
                },
                |path| Endpoint::new(path).map_err(failure),
            )
        }
    }

    pub(super) enum Bootstrap {
        Attached(ControlClient),
        Reserved(BoundEndpoint),
        Embedded,
    }
    impl Options {
        /// Probe and reserve once for every process presentation.
        pub(super) async fn bootstrap(&self, cancel: &AtomicBool) -> Result<Option<Bootstrap>> {
            if cancel.load(Ordering::Acquire) {
                return Ok(None);
            }
            if self.embedded {
                return Ok(Some(Bootstrap::Embedded));
            }
            let endpoint = self.endpoint()?;
            if self.attach {
                let connected = tokio::select! {
                    biased;
                    _ = signal(cancel) => return Ok(None),
                    result = ControlClient::connect(&endpoint) => result,
                };
                match connected {
                    Ok(attached) => {
                        if self.host_policy {
                            return Err(bad(
                                "host creation options cannot apply to an attached Service",
                            ));
                        }
                        return Ok(Some(Bootstrap::Attached(attached)));
                    }
                    Err(error)
                        if !self.connect
                            && matches!(
                                &error,
                                zerogravity::native::Error::Io {
                                    kind: io::ErrorKind::NotFound
                                        | io::ErrorKind::ConnectionRefused,
                                    ..
                                }
                            ) => {}
                    Err(error) => return Err(failure(error)),
                }
            }
            // Binding repeats live-owner checks under the original lifetime lock.
            let bound = tokio::select! {
                biased;
                _ = signal(cancel) => return Ok(None),
                result = endpoint.bind() => result.map_err(failure)?,
            };
            if cancel.load(Ordering::Acquire) {
                return Ok(None);
            }
            Ok(Some(Bootstrap::Reserved(bound)))
        }
    }

    /// Drop also joins the Service on unwind before the original endpoint lock drops.
    pub(super) struct Owner {
        service: Option<Service>,
        native: Option<RunningServer>,
        _ownership: Option<EndpointOwnership>,
    }
    impl Owner {
        pub(super) async fn create(
            options: &Options,
            bound: Option<BoundEndpoint>,
        ) -> Result<(Self, AdapterClient)> {
            let mut owner = Self {
                service: None,
                native: None,
                _ownership: bound.as_ref().map(BoundEndpoint::ownership),
            };
            let selection = options
                .selection
                .as_ref()
                .map(|(flag, value)| (*flag, value.as_str()));
            let target = crate::config_cli::target(selection, false)?;
            crate::config_cli::read_selected_document(selection)?;
            let context = ManagementContext {
                configuration: Some(target),
                #[cfg(feature = "cache")]
                cache_root: Some(zerogravity::cache::paths::process_root(None)?),
                #[cfg(not(feature = "cache"))]
                cache_root: None,
            };
            #[cfg(feature = "acquisition")]
            let acquisition = if options.grants.preview_acquisition || options.grants.acquire {
                use zerogravity::{
                    cache::{CacheMetadata, CacheOptions},
                    client::adapter::AcquisitionContext,
                    loading::pull::DEFAULT_DISK_BYTES,
                };
                let root = context
                    .cache_root
                    .as_ref()
                    .expect("resolved host cache root");
                let disk = match CacheMetadata::open(root) {
                    Ok(metadata) => metadata.disk_limit_bytes()?,
                    Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
                        DEFAULT_DISK_BYTES
                    }
                    Err(error) => return Err(error),
                };
                Some(AcquisitionContext::new(CacheOptions::new(
                    Some(root.clone()),
                    disk,
                )))
            } else {
                None
            };
            let builder = Service::builder().operational(crate::output::operational::service_log());
            #[cfg(all(unix, any(feature = "tui", feature = "web")))]
            let builder = if options.ui {
                builder.runtime_builder(crate::control_host::runtime_builder())
            } else {
                builder
            };
            owner.service = Some(
                builder
                    .build()
                    .await
                    .map_err(zerogravity::control::ControlError::into_core)?,
            );
            let adapter = owner
                .service
                .as_ref()
                .expect("created Service")
                .client()
                .restricted(options.grants)
                .with_management(context);
            #[cfg(feature = "serve")]
            let adapter = adapter.with_inference_api_key(crate::serve::inference_api_key())?;
            #[cfg(feature = "acquisition")]
            let adapter = match acquisition {
                Some(context) => adapter.with_acquisition(context),
                None => adapter,
            };
            if let Some(bound) = bound {
                match zerogravity::native::Server::from_adapter(adapter.clone())
                    .serve_bound(bound)
                    .await
                {
                    Ok(server) => {
                        eprintln!(
                            "zerogravity: native control ready endpoint={} service_id={}",
                            server.endpoint().path().display(),
                            adapter.service_id()
                        );
                        owner.native = Some(server);
                    }
                    Err(error) => {
                        let primary = failure(error);
                        let cleanup = owner.cleanup().await;
                        report_cleanup(cleanup);
                        return Err(primary);
                    }
                }
            }
            Ok((owner, adapter))
        }
        #[cfg(all(unix, any(feature = "tui", feature = "web")))]
        pub(super) fn client(&self) -> zerogravity::client::Client {
            self.service.as_ref().expect("created Service").client()
        }
        pub(super) async fn cleanup(&mut self) -> Result<()> {
            if let Some(native) = &self.native {
                native.request_shutdown();
            }
            let service = match self.service.take() {
                Some(service) => service
                    .shutdown()
                    .await
                    .map_err(zerogravity::control::ControlError::into_core),
                None => Ok(()),
            };
            let native = match self.native.take() {
                Some(native) => native.shutdown().await.map_err(failure),
                None => Ok(()),
            };
            self._ownership.take();
            match (service, native) {
                (Err(primary), later) => {
                    report_cleanup(later);
                    Err(primary)
                }
                (Ok(()), later) => later,
            }
        }
        pub(super) async fn stopped(&mut self) -> Result<()> {
            match self.native.as_mut() {
                Some(native) => native.stopped().await.map_err(failure),
                None => std::future::pending().await,
            }
        }
    }
    impl Drop for Owner {
        fn drop(&mut self) {
            if let Some(native) = &self.native {
                native.request_shutdown();
            }
            if let Some(service) = self.service.take() {
                report_cleanup(
                    service
                        .shutdown_blocking()
                        .map_err(zerogravity::control::ControlError::into_core),
                );
            }
        }
    }
    fn report_cleanup(result: Result<()>) {
        if let Err(error) = result {
            eprintln!("zerogravity: cleanup failed: {error}");
        }
    }
    async fn signal(cancel: &AtomicBool) {
        while !cancel.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    pub(super) async fn run(options: Options) -> Result<()> {
        let cancel = Arc::new(AtomicBool::new(false));
        let _signals = crate::signals::CancellationSignals::register(cancel.clone())?;
        let Some(bootstrap) = options.bootstrap(&cancel).await? else {
            return Ok(());
        };
        let bound = match bootstrap {
            Bootstrap::Attached(attached) => return session(attached, None, &cancel).await,
            Bootstrap::Reserved(bound) => Some(bound),
            Bootstrap::Embedded => None,
        };
        let (mut owner, adapter) = Owner::create(&options, bound).await?;
        let result = if options.mcp {
            session(adapter.into(), Some(&mut owner), &cancel).await
        } else {
            tokio::select! {
                result = owner.stopped() => result.and_then(|()| Err(failure("native host stopped unexpectedly"))),
                _ = signal(&cancel) => Ok(()),
            }
        };
        let cleanup = owner.cleanup().await;
        match result {
            Ok(()) => cleanup,
            Err(primary) => {
                report_cleanup(cleanup);
                Err(primary)
            }
        }
    }

    #[cfg(not(all(feature = "mcp", unix)))]
    async fn session(_: ControlClient, _: Option<&mut Owner>, _: &AtomicBool) -> Result<()> {
        Err(Error::Unsupported(super::MCP_UNAVAILABLE.into()))
    }

    #[cfg(all(feature = "mcp", unix))]
    async fn session(
        control: ControlClient,
        mut owner: Option<&mut Owner>,
        cancel: &AtomicBool,
    ) -> Result<()> {
        use tokio_util::sync::CancellationToken;
        let _flags = super::stdio::Flags::capture()?;
        let input = super::stdio::Fd::open(0)?;
        let output = super::stdio::Fd::open(1)?;
        let (read, mut write) = tokio::io::duplex(8192);
        let stop = CancellationToken::new();
        let pump_stop = stop.clone();
        let mut pump = tokio::spawn(async move {
            let mut input = input;
            tokio::select! {
                result = tokio::io::copy(&mut input, &mut write) => result.map(|_| ()),
                _ = pump_stop.cancelled() => Ok(()),
            }
        });
        let mut mcp = tokio::spawn(async move {
            zerogravity::mcp::Server::from_control(control)
                .serve(read, output)
                .await?
                .waiting()
                .await
        });
        let mut mcp_done = false;
        let mut pump_done = false;
        let mut interrupted = false;
        let result = tokio::select! {
            result = &mut mcp => { mcp_done = true; result.map_err(failure).and_then(|result| result.map_err(failure)) }
            result = &mut pump => { pump_done = true; result.map_err(failure).and_then(|result| result.map_err(Error::from)) }
            _ = signal(cancel) => { interrupted = true; Ok(()) }
            result = async {
                match owner.as_mut() { Some(owner) => owner.stopped().await, None => std::future::pending().await }
            } => result.and_then(|()| Err(failure("native host stopped unexpectedly"))),
        };
        stop.cancel();
        if !pump_done {
            match pump.await {
                Ok(result) => {
                    if result.is_err() {
                        report_cleanup(result.map_err(Error::from));
                    }
                }
                Err(error) => report_cleanup(Err(failure(error))),
            }
        }
        let joined = if mcp_done {
            Ok(())
        } else {
            mcp.await
                .map_err(failure)
                .and_then(|result| result.map_err(failure))
        };
        if interrupted {
            report_cleanup(joined);
            result
        } else {
            match result {
                Ok(()) => joined,
                Err(primary) => {
                    report_cleanup(joined);
                    Err(primary)
                }
            }
        }
    }
}

#[cfg(all(feature = "mcp", any(target_os = "linux", target_os = "macos")))]
mod stdio {
    use std::{
        fs::File,
        io::{self, Read, Write},
        os::fd::BorrowedFd,
        pin::Pin,
        task::{Context, Poll},
    };
    use tokio::{
        io::unix::AsyncFd,
        io::{AsyncRead, AsyncWrite, ReadBuf},
    };
    enum FileMode {
        Regular(File),
        Pollable(AsyncFd<File>),
    }
    pub(super) struct Fd {
        file: FileMode,
    }
    // Descriptors can share one open-file description. Restore only after both
    // transport scopes have joined, and capture both flags before either changes.
    pub(super) struct Flags(Vec<(File, rustix::fs::OFlags)>);
    impl Flags {
        pub(super) fn capture() -> io::Result<Self> {
            let mut flags = Self(Vec::with_capacity(2));
            for raw in [0, 1] {
                let source = unsafe { BorrowedFd::borrow_raw(raw) };
                let file = File::from(rustix::io::dup(source)?);
                let original = rustix::fs::fcntl_getfl(&file)?;
                flags.0.push((file, original));
            }
            Ok(flags)
        }
    }
    impl Drop for Flags {
        fn drop(&mut self) {
            for (file, flags) in &self.0 {
                let _ = rustix::fs::fcntl_setfl(file, *flags);
            }
        }
    }
    impl Fd {
        pub(super) fn open(raw: i32) -> io::Result<Self> {
            // The inherited descriptor remains valid for the process lifetime.
            let source = unsafe { BorrowedFd::borrow_raw(raw) };
            let file = File::from(rustix::io::dup(source)?);
            let flags = rustix::fs::fcntl_getfl(&file)?;
            let mode = if file.metadata()?.is_file() {
                FileMode::Regular(file)
            } else {
                rustix::fs::fcntl_setfl(&file, flags | rustix::fs::OFlags::NONBLOCK)?;
                FileMode::Pollable(AsyncFd::new(file)?)
            };
            Ok(Self { file: mode })
        }
    }
    impl AsyncRead for Fd {
        fn poll_read(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            target: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            if target.remaining() == 0 {
                return Poll::Ready(Ok(()));
            }
            let bytes = target.initialize_unfilled();
            let result = match &mut self.get_mut().file {
                FileMode::Regular(file) => Poll::Ready(file.read(bytes)),
                FileMode::Pollable(file) => loop {
                    let mut ready = std::task::ready!(file.poll_read_ready(cx))?;
                    match ready.try_io(|file| (&mut file.get_ref()).read(bytes)) {
                        Ok(result) => break Poll::Ready(result),
                        Err(_) => continue,
                    }
                },
            };
            match result {
                Poll::Ready(Ok(count)) => {
                    target.advance(count);
                    Poll::Ready(Ok(()))
                }
                Poll::Ready(Err(error)) => Poll::Ready(Err(error)),
                Poll::Pending => Poll::Pending,
            }
        }
    }
    impl AsyncWrite for Fd {
        fn poll_write(
            self: Pin<&mut Self>,
            cx: &mut Context<'_>,
            bytes: &[u8],
        ) -> Poll<io::Result<usize>> {
            match &mut self.get_mut().file {
                FileMode::Regular(file) => Poll::Ready(file.write(bytes)),
                FileMode::Pollable(file) => loop {
                    let mut ready = std::task::ready!(file.poll_write_ready(cx))?;
                    match ready.try_io(|file| (&mut file.get_ref()).write(bytes)) {
                        Ok(result) => break Poll::Ready(result),
                        Err(_) => continue,
                    }
                },
            }
        }
        fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
        fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }
}
