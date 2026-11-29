//! Browser projection of authenticated owned observations from the original Service.
use super::{Shared, http, wire};
use crate::control_host::attached::Attached;
use serde_json::{Value, json};
use std::{
    io::{self, Write},
    net::TcpStream,
    sync::atomic::Ordering,
    time::{Duration, Instant},
};
use zerogravity::{
    Error, Result,
    client::adapter::{Query, QueryResult},
};

pub(super) fn snapshot(control: &Attached, shared: &Shared) -> Result<Value> {
    let owner = control
        .block_on(control.client.query(Query::ControlSnapshot {}))
        .map_err(|_| Error::State("Original host control observation unavailable".into()))?;
    let QueryResult::ControlSnapshot(owner) = owner else {
        return Err(Error::State(
            "Original host returned an unexpected control observation".into(),
        ));
    };
    if owner.service_id != control.client.service_id() {
        return Err(Error::State("Original host identity changed".into()));
    }
    let models = owner
        .runtime
        .models
        .into_iter()
        .map(|model| {
            let mut value = json!(model);
            value["registration_id"] = json!(model.registration_id.to_string());
            value
        })
        .collect::<Vec<_>>();
    let scheduler = owner.runtime.scheduler.map(|row| json!({
        "context":row.context_tokens,"output":row.output_tokens,"active_limit":row.active_limit,
        "active":row.counters.active,"queued":row.queue.pending,"output_tokens":row.counters.output_tokens,
    }));
    let serving = owner.serving.map_or_else(
        || json!({"state":"unavailable"}),
        |row| {
            let mut value = json!({"state":row.state});
            if let Some(reference) = row.reference {
                value["generation"] = json!(reference.generation.to_string());
                value["address"] = json!(reference.address.to_string());
            }
            value
        },
    );
    let grants = control.client.grants();
    let capabilities = control.client.remote_capabilities();
    let settings = grants.manage_settings
        && grants.private_details
        && capabilities.is_some_and(|caps| caps.configuration_available);
    let load = control.configured_load_available();
    let (action, web_action) = wire::action(&shared.actions);
    let presentation = shared.selection.snapshot();
    Ok(json!({
        "schema":"zerogravity.control.v1","attached":true,"service_id":owner.service_id.to_string(),
        "capabilities":{"serve":false,"cache":false,"acquisition":false,"actions":true,
            "invoke":grants.run && grants.private_details,"unload":grants.manage_models,"settings":settings,
            "load":load,"profiles":false,"devices":false,"model_inventory":false},
        "configuration":{"profile":null,"offline":false,"chat":presentation.chat,"theme":presentation.ui.theme.unwrap_or_default()},
        "execution_default":"Host policy",
        "runtime":{"status":owner.runtime.status,"models":models,"scheduler":scheduler},
        "serving":serving,"download":null,"action":action,"web_action":web_action,
    }))
}

pub(super) fn events(
    socket: &mut TcpStream,
    shared: &Shared,
    control: &Attached,
) -> io::Result<()> {
    if shared
        .streams
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
            (count < super::EVENT_STREAMS).then_some(count + 1)
        })
        .is_err()
    {
        return http::error(socket, "503 Service Unavailable");
    }
    let _slot = http::StreamSlot(&shared.streams);
    let mut cursor = match control.block_on(control.client.observation_start()) {
        Ok(cursor) => cursor,
        Err(_) => return http::error(socket, "503 Service Unavailable"),
    };
    let mut action = shared.actions.observe().0;
    let mut configuration = shared.selection.configuration_revision();
    let mut logs = shared.actions.with_logs(|ring| ring.revision());
    write!(
        socket,
        "HTTP/1.1 200 OK\r\n{}Content-Type: text/event-stream\r\n\r\nevent: refresh\ndata: {{}}\n\n",
        http::SECURITY
    )?;
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut heartbeat = Instant::now();
    while !shared.stop.load(Ordering::Acquire) && Instant::now() < deadline {
        let page = control
            .block_on(control.client.observations(cursor, 64))
            .map_err(|_| io::Error::other("Original host observation interrupted"))?;
        cursor = page.next;
        let revision = shared.actions.observe().0;
        let observed_configuration = shared.selection.configuration_revision();
        let observed_logs = shared.actions.with_logs(|ring| ring.revision());
        let configuration_changed = observed_configuration != configuration;
        let logs_changed = observed_logs != logs;
        if !page.events.is_empty()
            || page.missed != 0
            || revision != action
            || configuration_changed
            || logs_changed
        {
            socket.write_all(if page.missed != 0 {
                b"event: resync\ndata: {}\n\n"
            } else {
                b"event: refresh\ndata: {}\n\n"
            })?;
            if configuration_changed {
                socket.write_all(b"event: configuration\ndata: {}\n\n")?;
            }
            if logs_changed {
                socket.write_all(b"event: logs\ndata: {}\n\n")?;
            }
            heartbeat = Instant::now();
        } else if heartbeat.elapsed() >= Duration::from_secs(5) {
            socket.write_all(b": keepalive\n\n")?;
            heartbeat = Instant::now();
        }
        action = revision;
        configuration = observed_configuration;
        logs = observed_logs;
        if !page.more {
            std::thread::sleep(Duration::from_millis(250));
        }
    }
    Ok(())
}
