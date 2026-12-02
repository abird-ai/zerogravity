//! Loopback-default embedded control transport. The process host, not a browser
//! connection, owns the runtime and the shared action slot.
mod actions;
#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
mod attached;
mod http;
mod settings;
mod wire;

use crate::control_host::{self, Actions, Document, Selection, Stop};
use std::{
    fmt::Write as _,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};
use zerogravity::{Error, Result, Runtime};

const DEFAULT_PORT: u16 = 8080;
const CONNECTIONS: usize = 8;
const EVENT_STREAMS: usize = 4;

enum Backend {
    Embedded(Runtime),
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    Attached(crate::control_host::attached::Attached),
}
impl Backend {
    fn runtime(&self) -> Option<&Runtime> {
        match self {
            Self::Embedded(runtime) => Some(runtime),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            Self::Attached(_) => None,
        }
    }
}

struct Shared {
    backend: Backend,
    address: SocketAddr,
    key: String,
    stop: AtomicBool,
    streams: AtomicUsize,
    inventory_read: std::sync::Mutex<()>,
    config_snapshot: std::sync::Mutex<settings::Observed>,
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    attached_config: std::sync::Mutex<Option<settings::AttachedObserved>>,
    selection: Selection,
    actions: Actions,
}

/// Separate listener lifetime. Drop/close never retires inference owners.
pub(crate) struct Host {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<Result<()>>>,
}
impl Host {
    pub fn start(
        runtime: &Runtime,
        address: SocketAddr,
        selection: Selection,
        actions: Actions,
    ) -> Result<Self> {
        Self::start_backend(
            Backend::Embedded(runtime.clone()),
            address,
            selection,
            actions,
        )
    }

    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    pub(crate) fn start_attached(
        control: crate::control_host::attached::Attached,
        address: SocketAddr,
        selection: Selection,
        actions: Actions,
    ) -> Result<Self> {
        Self::start_backend(Backend::Attached(control), address, selection, actions)
    }

    fn start_backend(
        backend: Backend,
        address: SocketAddr,
        selection: Selection,
        actions: Actions,
    ) -> Result<Self> {
        let mut random = [0u8; 32];
        getrandom::fill(&mut random)
            .map_err(|_| Error::State("OS control credential generation failed".into()))?;
        let mut key = String::with_capacity(64);
        for byte in random {
            write!(key, "{byte:02x}").expect("String write");
        }
        let listener = TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let shared = Arc::new(Shared {
            backend,
            address,
            key,
            stop: AtomicBool::new(false),
            streams: AtomicUsize::new(0),
            inventory_read: std::sync::Mutex::new(()),
            config_snapshot: std::sync::Mutex::new(None),
            #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
            attached_config: std::sync::Mutex::new(None),
            selection,
            actions,
        });
        let state = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("zg-web-host".into())
            .spawn(move || accept(listener, &state))?;
        Ok(Self {
            shared,
            worker: Some(worker),
        })
    }

    /// Intentional user-visible capability handoff, never an HTTP request
    /// target, event payload, diagnostic log, or inference API credential.
    pub fn private_url(&self) -> String {
        let mut address = self.shared.address;
        if address.ip().is_unspecified() {
            address.set_ip(if address.is_ipv4() {
                Ipv4Addr::LOCALHOST.into()
            } else {
                Ipv6Addr::LOCALHOST.into()
            });
        }
        format!(
            "http://{}/ui/#control={}",
            authority(address),
            self.shared.key
        )
    }

    fn announce(&self) -> Result<()> {
        use std::io::Write;
        let mut output = std::io::stdout().lock();
        if !self.shared.address.ip().is_loopback() {
            writeln!(
                output,
                "Listening on {} (plain HTTP). Use the host’s numeric IP for remote access; keep the control URL private.",
                self.shared.address
            )?;
        }
        writeln!(output, "Web UI: {}", self.private_url())?;
        output.flush()?;
        Ok(())
    }

    pub fn finished(&self) -> bool {
        self.worker
            .as_ref()
            .is_none_or(|worker| worker.is_finished())
    }

    pub fn close(mut self) -> Result<()> {
        self.join()
    }

    fn join(&mut self) -> Result<()> {
        self.shared.stop.store(true, Ordering::Release);
        self.worker.take().map_or(Ok(()), |worker| {
            worker
                .join()
                .map_err(|_| Error::State("Web control host panicked".into()))?
        })
    }
}
impl Drop for Host {
    fn drop(&mut self) {
        let _ = self.join();
    }
}

fn authority(address: SocketAddr) -> String {
    if address.port() != 80 {
        return address.to_string();
    }
    match address.ip() {
        IpAddr::V4(ip) => ip.to_string(),
        IpAddr::V6(ip) => format!("[{ip}]"),
    }
}

fn accept(listener: TcpListener, shared: &Shared) -> Result<()> {
    thread::scope(|scope| {
        let mut clients = Vec::<thread::ScopedJoinHandle<'_, ()>>::new();
        let result = (|| {
            while !shared.stop.load(Ordering::Acquire) {
                let mut index = 0;
                while index < clients.len() {
                    if clients[index].is_finished() {
                        // Connection failure is independent of the host.
                        let _ = clients.swap_remove(index).join();
                    } else {
                        index += 1;
                    }
                }
                match listener.accept() {
                    Ok((socket, _)) if clients.len() < CONNECTIONS => {
                        let worker = thread::Builder::new()
                            .name("zg-web-client".into())
                            .spawn_scoped(scope, move || {
                                let _ = http::connection(socket, shared);
                            })?;
                        clients.push(worker);
                    }
                    Ok(_) => {} // bounded; drop excess sockets rather than queue
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(20))
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(error) => return Err(error.into()),
                }
            }
            Ok(())
        })();
        // Close listener before joining every connection, including idle SSE.
        shared.stop.store(true, Ordering::Release);
        drop(listener);
        for client in clients {
            let _ = client.join();
        }
        result
    })
}

pub(crate) fn listen(args: &[String]) -> Result<SocketAddr> {
    let raw = match args {
        [] => return Ok((Ipv4Addr::LOCALHOST, DEFAULT_PORT).into()),
        [flag, value] if flag == "--listen" => value.as_str(),
        [option] if option.starts_with("--listen=") => &option["--listen=".len()..],
        _ => {
            return Err(Error::InvalidInput(
                "web accepts only --listen ADDRESS; see web --help".into(),
            ));
        }
    };
    if let Ok(address) = raw.parse::<SocketAddr>() {
        return Ok(address);
    }
    if let Ok(ip) = raw.parse::<IpAddr>() {
        return Ok(SocketAddr::new(ip, DEFAULT_PORT));
    }
    if let Some(ip) = raw.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
        && let Ok(ip) = ip.parse::<Ipv6Addr>()
    {
        return Ok((ip, DEFAULT_PORT).into());
    }
    if let Some(port) = raw.strip_prefix(':')
        && port.bytes().all(|b| b.is_ascii_digit())
        && let Ok(port) = port.parse::<u16>()
    {
        return Ok((Ipv4Addr::LOCALHOST, port).into());
    }
    Err(Error::InvalidInput(
        "web --listen expects a numeric IP, IP:PORT, [IPv6]:PORT, or :PORT".into(),
    ))
}

#[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
pub(crate) fn run_control(
    control: zerogravity::client::ControlClient,
    address: SocketAddr,
    handle: tokio::runtime::Handle,
    stop: Stop,
) -> Result<()> {
    if stop.requested() {
        return Ok(());
    }
    let control = crate::control_host::attached::Attached {
        client: control,
        handle,
    };
    let capabilities = control
        .block_on(control.client.capabilities())
        .map_err(|_| Error::State("Original host capabilities are unavailable".into()))?;
    if !capabilities.control_snapshot || !capabilities.grants.observe {
        return Err(Error::Unsupported(
            "Original host does not expose control snapshots to this connection".into(),
        ));
    }
    // Presentation defaults only. The selected Service keeps every execution/configuration owner.
    let selection = Selection::new(Document {
        target: crate::control_host::Target {
            path: std::path::PathBuf::new(),
            profile: None,
            allow_missing: false,
        },
        ui: Default::default(),
        chat: true,
        offline: false,
        execution_default: "Host policy".into(),
    });
    let actions = Actions::attached(control.clone());
    crate::output::operational::start(crate::output::operational::Mode::Web);
    let result = (|| {
        // Fail before exposing a browser endpoint when the original observation is unavailable.
        control.snapshot()?;
        if stop.requested() {
            return Ok(());
        }
        let host = Host::start_attached(control, address, selection, actions.clone())?;
        host.announce()?;
        while !stop.requested() && !host.finished() {
            thread::sleep(Duration::from_millis(100));
        }
        host.close()
    })();
    control_host::combine(result, actions.shutdown())
}

pub(super) fn run(args: &[String], selection: Option<(&str, &str)>, offline: bool) -> Result<()> {
    #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
    {
        use crate::process_host::{UiClient, UiOptions, run_ui};
        let (options, browser_args) = UiOptions::parse(args, selection, offline)?;
        let address = listen(&browser_args)?;
        let selection = selection.map(|(flag, value)| (flag.to_owned(), value.to_owned()));
        let stop = Stop::install()?;
        crate::output::operational::start(crate::output::operational::Mode::Web);
        let owned = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let owner = std::sync::Arc::clone(&owned);
        let result = run_ui(options, stop, move |client, stop| match client {
            UiClient::Embedded { client } => {
                owner.store(true, std::sync::atomic::Ordering::Relaxed);
                let selection = selection
                    .as_ref()
                    .map(|(flag, value)| (flag.as_str(), value.as_str()));
                let document = Selection::new(Document::new(selection, offline)?);
                run_local(&client, address, document, &stop)
            }
            UiClient::Attached { control, handle } => run_control(control, address, handle, stop),
        });
        if owned.load(std::sync::atomic::Ordering::Relaxed) {
            retired(&result);
        }
        result
    }
    #[cfg(not(all(feature = "native", any(target_os = "linux", target_os = "macos"))))]
    {
        let mut embedded = false;
        let mut browser_args = Vec::new();
        for argument in args {
            let flag = argument
                .split_once('=')
                .map_or(argument.as_str(), |(flag, _)| flag);
            match flag {
                "--embedded" if argument == "--embedded" && !embedded => embedded = true,
                "--connect" | "--endpoint" | "--instance" | "--allow" => {
                    #[cfg(all(windows, feature = "native"))]
                    let message = crate::process_host::WINDOWS_UI_POLICY;
                    #[cfg(not(all(windows, feature = "native")))]
                    let message = "UI attachment requires Linux or macOS and the native feature";
                    return Err(Error::Unsupported(message.into()));
                }
                _ => browser_args.push(argument.clone()),
            }
        }
        #[cfg(all(windows, feature = "native"))]
        if !embedded {
            return Err(Error::Unsupported(
                crate::process_host::WINDOWS_UI_POLICY.into(),
            ));
        }
        let address = listen(&browser_args)?;
        let document = Selection::new(Document::new(selection, offline)?);
        let stop = Stop::install()?;
        crate::output::operational::start(crate::output::operational::Mode::Web);
        let service = control_host::service()?;
        let result = run_local(&service.client(), address, document, &stop);
        let result = control_host::combine(
            result,
            service
                .shutdown_blocking()
                .map_err(zerogravity::control::ControlError::into_core),
        );
        retired(&result);
        result
    }
}

// The process sink outlives Service; publish only after its owned cleanup joins.
fn retired(result: &Result<()>) {
    use crate::output::operational::{self, Level};
    let (level, message) = if result.is_ok() {
        (Level::Info, "Web control host retired")
    } else {
        (
            Level::Error,
            "Web control host retirement finished with errors",
        )
    };
    operational::status("control", level, message);
}

fn run_local(
    client: &zerogravity::Client,
    address: SocketAddr,
    document: Selection,
    stop: &Stop,
) -> Result<()> {
    if stop.requested() {
        return Ok(());
    }
    let runtime = client.runtime();
    crate::output::operational::status(
        "control",
        crate::output::operational::Level::Info,
        "Web control session started",
    );
    let actions = Actions::new(client);
    let result = (|| {
        let control = runtime.control();
        let mut events = control.subscribe();
        let host = Host::start(runtime, address, document, actions.clone())?;
        host.announce()?;
        while !stop.requested() && !host.finished() {
            actions.observe();
            actions.with_logs_mut(|ring| {
                for _ in 0..64 {
                    match events.poll(Duration::ZERO) {
                        zerogravity::control::ControlPoll::Pending => break,
                        zerogravity::control::ControlPoll::Event(event) => ring.event(event),
                        zerogravity::control::ControlPoll::Resync { missed } => ring.gap(missed),
                    }
                }
                #[cfg(all(
                    feature = "acquisition",
                    any(target_os = "linux", target_os = "macos")
                ))]
                ring.observe_download(control.download().as_ref());
            });
            thread::sleep(Duration::from_millis(100));
        }
        host.close()
    })();
    let result = control_host::combine(result, actions.shutdown());
    crate::output::operational::status(
        "control",
        if result.is_ok() {
            crate::output::operational::Level::Info
        } else {
            crate::output::operational::Level::Error
        },
        "Web control session finished",
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn web_listen_defaults_only_omitted_parts() {
        assert_eq!(listen(&[]).unwrap(), "127.0.0.1:8080".parse().unwrap());
        for (value, expected) in [
            (":0", "127.0.0.1:0"),
            (":3000", "127.0.0.1:3000"),
            ("0.0.0.0", "0.0.0.0:8080"),
            ("0.0.0.0:0", "0.0.0.0:0"),
            ("10.1.2.3:9090", "10.1.2.3:9090"),
            ("::", "[::]:8080"),
            ("[::]", "[::]:8080"),
            ("[::]:0", "[::]:0"),
        ] {
            assert_eq!(
                listen(&["--listen".into(), value.into()]).unwrap(),
                expected.parse().unwrap()
            );
        }
        for input in [
            "--listen=",
            "--listen=localhost:0",
            "--listen=:+1",
            "--listen=:65536",
            "--listen=0.0.0.0:",
            "--api-key=x",
        ] {
            assert!(listen(&[input.into()]).is_err(), "{input}");
        }
    }
}
