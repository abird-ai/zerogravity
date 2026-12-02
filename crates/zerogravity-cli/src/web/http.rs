//! Small HTTP/1.1 control boundary, not the inference wire parser. Explicit
//! route allowlist, numeric Host, same-origin bearer, finite socket owners.
use super::{EVENT_STREAMS, Shared, actions, settings, wire};
use crate::control_host::inventory;
use std::{
    io::{self, Read, Write},
    net::TcpStream,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};
use zerogravity::{Runtime, control::ControlPoll};

const HEADERS: usize = 8192;
// Bounded 64 KiB display prefix can expand up to 6x in JSON.
const MAX_RESPONSE: usize = 512 * 1024;
const IO_BOUND: Duration = Duration::from_secs(2);
const POLL: Duration = Duration::from_millis(250);
const EVENT_LIFETIME: Duration = Duration::from_secs(60);
const INDEX: &[u8] = include_bytes!("../../web/dist/index.html");
const SCRIPT: &[u8] = include_bytes!("../../web/dist/app.js");
const STYLE: &[u8] = include_bytes!("../../web/dist/style.css");
const LICENSES: &[u8] = include_bytes!("../../web/dist/.vite/license.md");

pub(super) const SECURITY: &str = concat!(
    "Cache-Control: no-store\r\n",
    "Referrer-Policy: no-referrer\r\n",
    "X-Content-Type-Options: nosniff\r\n",
    "X-Frame-Options: DENY\r\n",
    "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; ",
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n",
    "Cross-Origin-Resource-Policy: same-origin\r\n",
    "Connection: close\r\n",
);

fn response(
    socket: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    if body.len() > MAX_RESPONSE {
        return error(socket, "503 Service Unavailable");
    }
    write!(
        socket,
        "HTTP/1.1 {status}\r\n{SECURITY}Content-Type: {content_type}\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )?;
    socket.write_all(body)
}

pub(super) fn error(socket: &mut TcpStream, status: &str) -> io::Result<()> {
    response(
        socket,
        status,
        "text/plain; charset=utf-8",
        status.as_bytes(),
    )
}

fn header<'a>(headers: &'a [httparse::Header<'a>], name: &str) -> Result<Option<&'a [u8]>, ()> {
    let mut values = headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case(name));
    let value = values.next().map(|header| header.value);
    if values.next().is_some() {
        Err(())
    } else {
        Ok(value)
    }
}

fn bearer(value: Option<&[u8]>, key: &str) -> bool {
    let Some(value) = value.and_then(|value| value.strip_prefix(b"Bearer ")) else {
        return false;
    };
    value.len() == key.len()
        && value
            .iter()
            .zip(key.bytes())
            .fold(0u8, |difference, (a, b)| difference | (a ^ b))
            == 0
}

fn model_inventory_cursors(query: &str) -> Result<(Option<&str>, Option<usize>), ()> {
    let mut after = None;
    let mut partial_offset = None;
    for parameter in query.split('&') {
        let (name, value) = parameter.split_once('=').ok_or(())?;
        match name {
            "after" if after.is_none() => {
                if value.len() != 64
                    || !value
                        .bytes()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                {
                    return Err(());
                }
                after = Some(value);
            }
            "partial_offset" if partial_offset.is_none() => {
                let offset = value.parse::<usize>().map_err(|_| ())?;
                if offset > 4096 || offset.to_string() != value {
                    return Err(());
                }
                partial_offset = Some(offset);
            }
            _ => return Err(()),
        }
    }
    Ok((after, partial_offset))
}

pub(super) fn connection(mut socket: TcpStream, shared: &Shared) -> io::Result<()> {
    let runtime = shared.backend.runtime();
    socket.set_write_timeout(Some(IO_BOUND))?;
    let mut buffer = [0u8; HEADERS];
    let mut used = 0;
    let deadline = Instant::now() + IO_BOUND;
    let end = loop {
        if shared.stop.load(Ordering::Acquire) {
            return Ok(());
        }
        let mut headers = [httparse::EMPTY_HEADER; 32];
        match httparse::Request::new(&mut headers).parse(&buffer[..used]) {
            Ok(httparse::Status::Complete(end)) => break end,
            Ok(httparse::Status::Partial) if used < HEADERS => {}
            _ => return error(&mut socket, "400 Bad Request"),
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(());
        }
        socket.set_read_timeout(Some(remaining.min(POLL)))?;
        match socket.read(&mut buffer[used..]) {
            Ok(0) => return Ok(()),
            Ok(bytes) => used += bytes,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(error) => return Err(error),
        }
    };
    let mut headers = [httparse::EMPTY_HEADER; 32];
    let mut request = httparse::Request::new(&mut headers);
    request.parse(&buffer[..end]).map_err(io::Error::other)?;
    // A wildcard is a bind address, not a browser origin. Validate against the
    // destination of this connection, never a forwarded or arbitrary Host.
    let local = socket.local_addr()?;
    let host = header(request.headers, "Host");
    let mut address = local;
    if let std::net::SocketAddr::V6(v6) = local
        && let Some(ip) = v6.ip().to_ipv4_mapped()
        && matches!(host, Ok(Some(h)) if !h.starts_with(b"["))
    {
        address = (ip, v6.port()).into();
    }
    let authority = super::authority(address);
    if request.version != Some(1)
        || !matches!(host, Ok(Some(value)) if value == authority.as_bytes() || (address.port() == 80 && value == address.to_string().as_bytes()))
        || header(request.headers, "Transfer-Encoding") != Ok(None)
        || header(request.headers, "Expect") != Ok(None)
    {
        return error(&mut socket, "400 Bad Request");
    }
    let length = match header(request.headers, "Content-Length") {
        Ok(None) => 0,
        Ok(Some(value)) => match std::str::from_utf8(value)
            .ok()
            .and_then(|text| text.parse::<usize>().ok().filter(|n| n.to_string() == text))
        {
            Some(length) => length,
            None => return error(&mut socket, "400 Bad Request"),
        },
        Err(()) => return error(&mut socket, "400 Bad Request"),
    };
    if length > actions::MAX_BODY {
        return error(&mut socket, "413 Payload Too Large");
    }
    if used - end > length {
        return error(&mut socket, "400 Bad Request");
    }
    let target = request.path.unwrap_or("");
    let (path, inventory_after, inventory_partial_offset) = match target.split_once('?') {
        Some(("/zg/control/inventory/models", query)) => {
            let Ok((after, partial_offset)) = model_inventory_cursors(query) else {
                return error(&mut socket, "400 Bad Request");
            };
            ("/zg/control/inventory/models", after, partial_offset)
        }
        Some(("/zg/control/inventory/profiles", query)) => {
            let Some(("after", after)) = query.split_once('=') else {
                return error(&mut socket, "400 Bad Request");
            };
            if zerogravity::run::config::validate_profile_name(after).is_err() {
                return error(&mut socket, "400 Bad Request");
            }
            ("/zg/control/inventory/profiles", Some(after), None)
        }
        _ => (target, None, None),
    };
    let post = request.method == Some("POST");
    if post {
        if path != "/zg/control/actions" {
            return error(&mut socket, "405 Method Not Allowed");
        }
    } else if request.method != Some("GET") {
        return error(&mut socket, "405 Method Not Allowed");
    } else if length != 0 {
        return error(&mut socket, "400 Bad Request");
    }
    // Explicit route allowlist. Static files are public, never a directory.
    let action_id = path.strip_prefix("/zg/control/actions/");
    let config_name = path.strip_prefix("/zg/control/config/");
    let control = matches!(
        path,
        "/zg/control/snapshot"
            | "/zg/events"
            | "/zg/control/actions"
            | "/zg/control/inventory/models"
            | "/zg/control/inventory/devices"
            | "/zg/control/inventory/profiles"
            | "/zg/control/inventory/logs"
    ) || action_id.is_some()
        || config_name.is_some();
    if control {
        let origin = format!("http://{authority}");
        let origin_ok = header(request.headers, "Origin").is_ok_and(|value| {
            if post {
                value == Some(origin.as_bytes())
            } else {
                value.is_none_or(|value| value == origin.as_bytes())
            }
        });
        if !origin_ok
            || !matches!(
                header(request.headers, "Sec-Fetch-Site"),
                Ok(None | Some(b"same-origin") | Some(b"none"))
            )
        {
            return error(&mut socket, "403 Forbidden");
        }
        if !matches!(header(request.headers, "Authorization"), Ok(value) if bearer(value, &shared.key))
        {
            return error(&mut socket, "401 Unauthorized");
        }
        if post {
            if length == 0
                || header(request.headers, "Content-Type") != Ok(Some(b"application/json"))
            {
                return error(&mut socket, "400 Bad Request");
            }
            // Only authenticated, same-origin POST can allocate bounded body
            // storage. One absolute header+body deadline; no chunking.
            let mut body = vec![0u8; length];
            body[..used - end].copy_from_slice(&buffer[end..used]);
            let mut offset = used - end;
            while offset < length {
                if shared.stop.load(Ordering::Acquire) {
                    return Ok(());
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return error(&mut socket, "408 Request Timeout");
                }
                socket.set_read_timeout(Some(remaining.min(POLL)))?;
                match socket.read(&mut body[offset..]) {
                    Ok(0) => return error(&mut socket, "400 Bad Request"),
                    Ok(bytes) => offset += bytes,
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::WouldBlock
                                | io::ErrorKind::TimedOut
                                | io::ErrorKind::Interrupted
                        ) => {}
                    Err(error) => return Err(error),
                }
            }
            return match actions::submit(runtime, shared, &body) {
                Ok((status, value)) => json_response(&mut socket, status, &value),
                Err(status) => error(&mut socket, status),
            };
        }
        return match path {
            "/zg/events" => {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if let super::Backend::Attached(control) = &shared.backend {
                    return super::attached::events(&mut socket, shared, control);
                }
                events(&mut socket, runtime.expect("embedded runtime"), shared)
            }
            "/zg/control/snapshot" => {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if let super::Backend::Attached(control) = &shared.backend {
                    return match super::attached::snapshot(control, shared) {
                        Ok(value) => json_response(&mut socket, "200 OK", &value),
                        Err(_) => error(&mut socket, "503 Service Unavailable"),
                    };
                }
                match wire::snapshot(
                    runtime.expect("embedded runtime"),
                    &shared.selection,
                    &shared.actions,
                ) {
                    Ok(value) => json_response(&mut socket, "200 OK", &value),
                    Err(_) => error(&mut socket, "503 Service Unavailable"),
                }
            }
            "/zg/control/inventory/logs" => {
                let value = shared.actions.with_logs(|ring| {
                    serde_json::json!({
                        "revision": ring.revision().to_string(),
                        "dropped": ring.dropped().to_string(),
                        "sink_available": crate::output::operational::failure_message().is_none(),
                        "entries": ring.entries().iter().map(|entry| serde_json::json!({
                            "sequence": entry.sequence.to_string(),
                            "timestamp_unix_ms": entry.timestamp_unix_ms,
                            "level": entry.level.label(), "component": entry.component.label(),
                            "correlation": entry.correlation, "message": entry.message,
                            "stage": entry.stage, "elapsed_ms": entry.elapsed_ms,
                            "details": entry.details,
                        })).collect::<Vec<_>>(),
                    })
                });
                json_response(&mut socket, "200 OK", &value)
            }
            "/zg/control/inventory/profiles" => {
                let Ok(_read) = shared.inventory_read.try_lock() else {
                    return error(&mut socket, "503 Service Unavailable");
                };
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if let super::Backend::Attached(control) = &shared.backend {
                    if !control.profile_management_available() {
                        return error(&mut socket, "403 Forbidden");
                    }
                    return match settings::profiles_attached(control, inventory_after) {
                        Ok(value) => json_response(&mut socket, "200 OK", &value),
                        Err(_) => error(&mut socket, "503 Service Unavailable"),
                    };
                }
                if inventory_after.is_some() {
                    return error(&mut socket, "400 Bad Request");
                }
                match settings::profiles(shared) {
                    Ok(value) => json_response(&mut socket, "200 OK", &value),
                    Err(_) => error(&mut socket, "503 Service Unavailable"),
                }
            }
            _ if config_name.is_some() => {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if let super::Backend::Attached(control) = &shared.backend {
                    let name = config_name.expect("config route");
                    if name != "@active"
                        && zerogravity::run::config::validate_profile_name(name).is_err()
                    {
                        return error(&mut socket, "400 Bad Request");
                    }
                    if name != "@active" && !control.profile_management_available() {
                        return error(&mut socket, "403 Forbidden");
                    }
                    let Ok(_read) = shared.inventory_read.try_lock() else {
                        return error(&mut socket, "503 Service Unavailable");
                    };
                    return match settings::observe_attached(shared, control, name) {
                        Ok(value) => json_response(&mut socket, "200 OK", &value),
                        Err(_) => error(&mut socket, "403 Forbidden"),
                    };
                }
                let Some(target) = settings::target(config_name.expect("config route"), shared)
                else {
                    return error(&mut socket, "400 Bad Request");
                };
                let Ok(_read) = shared.inventory_read.try_lock() else {
                    return error(&mut socket, "503 Service Unavailable");
                };
                match settings::observe(shared, target) {
                    Ok(value) => json_response(&mut socket, "200 OK", &value),
                    Err(_) => error(&mut socket, "503 Service Unavailable"),
                }
            }
            "/zg/control/inventory/models" | "/zg/control/inventory/devices" => {
                #[cfg(all(feature = "native", any(target_os = "linux", target_os = "macos")))]
                if let super::Backend::Attached(control) = &shared.backend {
                    let models = path.ends_with("/models");
                    let allowed =
                        control
                            .client
                            .remote_capabilities()
                            .is_some_and(|capabilities| {
                                if models {
                                    capabilities.cache_inventory
                                        || capabilities.source_inventory
                                        || capabilities.partial_inventory
                                } else {
                                    capabilities.device_inventory
                                }
                            });
                    if !allowed {
                        return error(&mut socket, "403 Forbidden");
                    }
                    let Ok(_read) = shared.inventory_read.try_lock() else {
                        return error(&mut socket, "503 Service Unavailable");
                    };
                    let value = if models {
                        super::attached::models(
                            control,
                            inventory_after,
                            inventory_partial_offset.unwrap_or(0),
                        )
                    } else {
                        super::attached::devices(control)
                    };
                    return match value {
                        Ok(value) => json_response(&mut socket, "200 OK", &value),
                        Err(_) => error(&mut socket, "503 Service Unavailable"),
                    };
                }
                if inventory_after.is_some() || inventory_partial_offset.is_some() {
                    return error(&mut socket, "400 Bad Request");
                }
                let Some(runtime) = runtime else {
                    return error(&mut socket, "403 Forbidden");
                };
                // Bound cold IO across Web clients independently of the
                // action slot. Native and Web borrow the same original owners.
                let Ok(_read) = shared.inventory_read.try_lock() else {
                    return error(&mut socket, "503 Service Unavailable");
                };
                if path.ends_with("/models") {
                    json_response(
                        &mut socket,
                        "200 OK",
                        &wire::models(runtime, &shared.selection),
                    )
                } else {
                    match wire::devices(runtime) {
                        Ok(value) => json_response(&mut socket, "200 OK", &value),
                        Err(_) => error(&mut socket, "503 Service Unavailable"),
                    }
                }
            }
            _ if action_id.is_some() => {
                match actions::result(shared, action_id.expect("action route")) {
                    Ok(value) => json_response(&mut socket, "200 OK", &value),
                    Err(status) => error(&mut socket, status),
                }
            }
            _ => error(&mut socket, "405 Method Not Allowed"),
        };
    }
    match path {
        "/" | "/ui/" | "/ui/index.html" => {
            response(&mut socket, "200 OK", "text/html; charset=utf-8", INDEX)
        }
        "/ui/app.js" => response(
            &mut socket,
            "200 OK",
            "text/javascript; charset=utf-8",
            SCRIPT,
        ),
        "/ui/licenses.txt" => {
            response(&mut socket, "200 OK", "text/plain; charset=utf-8", LICENSES)
        }
        "/ui/style.css" => response(&mut socket, "200 OK", "text/css; charset=utf-8", STYLE),
        _ => error(&mut socket, "404 Not Found"),
    }
}

fn json_response(
    socket: &mut TcpStream,
    status: &str,
    value: &serde_json::Value,
) -> io::Result<()> {
    match serde_json::to_vec(value) {
        Ok(bytes) => response(socket, status, "application/json", &bytes),
        Err(_) => error(socket, "503 Service Unavailable"),
    }
}

pub(super) struct StreamSlot<'a>(pub(super) &'a std::sync::atomic::AtomicUsize);
impl Drop for StreamSlot<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn events(socket: &mut TcpStream, runtime: &Runtime, shared: &Shared) -> io::Result<()> {
    if shared
        .streams
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
            (n < EVENT_STREAMS).then_some(n + 1)
        })
        .is_err()
    {
        return error(socket, "503 Service Unavailable");
    }
    let _slot = StreamSlot(&shared.streams);
    let control = runtime.control();
    let mut cursor = control.subscribe();
    let mut selection = shared.selection.revision();
    let mut action = shared.actions.observe().0;
    let mut configuration = shared.selection.configuration_revision();
    let mut logs = shared.actions.with_logs(|ring| ring.revision());
    write!(
        socket,
        "HTTP/1.1 200 OK\r\n{SECURITY}Content-Type: text/event-stream\r\n\r\nevent: refresh\ndata: {{}}\n\n"
    )?;
    let deadline = Instant::now() + EVENT_LIFETIME;
    let mut heartbeat = Instant::now();
    while !shared.stop.load(Ordering::Acquire) && Instant::now() < deadline {
        let mut changed = false;
        let mut resync = false;
        let mut models = false;
        let mut devices = false;
        for i in 0..64 {
            match cursor.poll(if i == 0 { POLL } else { Duration::ZERO }) {
                ControlPoll::Pending => break,
                ControlPoll::Event(event) => {
                    changed = true;
                    models |= inventory::models_changed(event.kind);
                    devices |= inventory::devices_changed(event.kind);
                }
                ControlPoll::Resync { .. } => {
                    resync = true;
                    break;
                }
            }
        }
        if shared.stop.load(Ordering::Acquire) {
            break;
        }
        let observed_selection = shared.selection.revision();
        changed |= observed_selection != selection;
        selection = observed_selection;
        let observed_action = shared.actions.observe().0;
        changed |= observed_action != action;
        action = observed_action;
        let observed_configuration = shared.selection.configuration_revision();
        let configuration_changed = observed_configuration != configuration;
        configuration = observed_configuration;
        let observed_logs = shared.actions.with_logs(|ring| ring.revision());
        let logs_changed = observed_logs != logs;
        logs = observed_logs;
        if changed || resync || configuration_changed || logs_changed {
            // Invalidation only. Clients refresh the same owner snapshot;
            // never treat transient notification delivery as state authority.
            socket.write_all(if resync {
                b"event: resync\ndata: {}\n\n"
            } else {
                b"event: refresh\ndata: {}\n\n"
            })?;
            if !resync {
                if configuration_changed {
                    socket.write_all(b"event: configuration\ndata: {}\n\n")?;
                }
                if logs_changed {
                    socket.write_all(b"event: logs\ndata: {}\n\n")?;
                }
                if models {
                    socket.write_all(b"event: models\ndata: {}\n\n")?;
                }
                if devices {
                    socket.write_all(b"event: devices\ndata: {}\n\n")?;
                }
            }
            heartbeat = Instant::now();
            thread_pause();
        } else if heartbeat.elapsed() >= Duration::from_secs(5) {
            socket.write_all(b": keepalive\n\n")?;
            heartbeat = Instant::now();
        }
    }
    Ok(())
}

fn thread_pause() {
    // Coalesce bursts of notifications; no inference thread or producer waits.
    std::thread::sleep(POLL);
}
