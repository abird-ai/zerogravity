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
    client::{
        ObservationKind,
        adapter::{Query, QueryResult},
    },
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
                value["service_id"] = json!(reference.service_id.to_string());
                value["generation"] = json!(reference.generation.to_string());
                value["address"] = json!(reference.address.to_string());
            }
            value
        },
    );
    let (download, download_warning) = download(control);
    let grants = control.client.grants();
    let capabilities = control.client.remote_capabilities();
    let settings = grants.manage_settings
        && grants.private_details
        && capabilities.is_some_and(|caps| caps.configuration_available);
    let load = control.configured_load_available();
    let cache_actions = [
        "inspect_cache",
        "verify_cache",
        "alias_cache",
        "reclaim_cache",
    ]
    .map(|command| control.cache_command_available(command));
    let (action, web_action) = wire::action(&shared.actions);
    let presentation = shared.selection.snapshot();
    Ok(json!({
        "schema":"zerogravity.control.v1","attached":true,"service_id":owner.service_id.to_string(),
        "capabilities":{"serve":false,"cache":cache_actions.iter().any(|available| *available),
            "listener_inspection":grants.observe && capabilities.is_some_and(|caps| caps.listener_inspection),
            "start_listener":control.listener_command_available("start_listener"),
            "stop_listener":control.listener_command_available("stop_listener"),
            "cache_actions":{"inspect":cache_actions[0],"verify":cache_actions[1],"alias":cache_actions[2],"reclaim":cache_actions[3]},"acquisition":false,
            "acquisition_preview":control.acquisition_available(false, false),
            "acquisition_online":control.acquisition_available(false, true),
            "acquisition_pull":control.acquisition_available(true, false),"actions":true,
            "download_observation":control.download_observation_available(),
            "control_download":control.download_control_available(),
            "invoke":grants.run && grants.private_details,"unload":grants.manage_models,"settings":settings,
            "load":load,"profiles":control.profile_management_available(),"devices":capabilities.is_some_and(|caps| caps.device_inventory),"model_inventory":capabilities.is_some_and(|caps| caps.cache_inventory || caps.source_inventory || caps.partial_inventory),
            "cache_inventory":capabilities.is_some_and(|caps| caps.cache_inventory),
            "partial_inventory":capabilities.is_some_and(|caps| caps.partial_inventory),
            "source_inventory":capabilities.is_some_and(|caps| caps.source_inventory),
            "browse_sources":control.source_browse_available(false),
            "source_management":control.source_management_available(),
            "source_repository":control.repository_available(),
            "source_browse_online":control.source_browse_available(true)},
        "configuration":{"profile":null,"offline":false,"chat":presentation.chat,"theme":presentation.ui.theme.unwrap_or_default()},
        "execution_default":"Host policy",
        "runtime":{"status":owner.runtime.status,"models":models,"scheduler":scheduler},
        "serving":serving,"download":download,"download_warning":download_warning,
        "action":action,"web_action":web_action,
    }))
}

fn download(control: &Attached) -> (Option<Value>, Option<&'static str>) {
    if !control.download_observation_available() {
        return (None, None);
    }
    match control.block_on(control.client.query(Query::Download {})) {
        Ok(QueryResult::Download(None)) => (None, None),
        Ok(QueryResult::Download(Some(row)))
            if row.reference.service_id == control.client.service_id() && row.reference.id != 0 =>
        {
            (
                Some(json!({
                    "id":row.reference.id.to_string(),"service_id":row.reference.service_id.to_string(),
                    "phase":row.phase,"status":row.status,"terminal":row.status.terminal(),
                    "cancel_requested":row.cancel_requested,"source":row.source,
                    "selected_files":row.selected_files.to_string(),"completed_files":row.completed_files.to_string(),
                    "path":row.path,"file_complete":row.file_complete,
                    "file_bytes":row.file_bytes.to_string(),
                    "file_expected_bytes":row.file_expected_bytes.map(|bytes| bytes.to_string()),
                    "file_maximum_bytes":row.file_maximum_bytes.to_string(),
                    "total_bytes":row.total_bytes.to_string(),
                    "total_expected_bytes":row.total_expected_bytes.map(|bytes| bytes.to_string()),
                    "total_maximum_bytes":row.total_maximum_bytes.to_string(),
                    "cached_bytes":row.cached_bytes.to_string(),"resumed_bytes":row.resumed_bytes.to_string(),
                    "checkpoint_bytes":row.checkpoint_bytes.to_string(),
                    "logical_bytes_per_second":row.logical_bytes_per_second.map(|bytes| bytes.to_string()),
                    "snapshot":row.snapshot,
                })),
                None,
            )
        }
        _ => (
            None,
            Some("Original host download observation unavailable. Refresh to observe again."),
        ),
    }
}

pub(super) fn models(
    control: &Attached,
    after: Option<&str>,
    partial_offset: usize,
) -> Result<Value> {
    let caps = control.client.remote_capabilities();
    let cache_available = caps.is_some_and(|caps| caps.cache_inventory);
    let sources_available = caps.is_some_and(|caps| caps.source_inventory);
    let partial_available = caps.is_some_and(|caps| caps.partial_inventory);
    let mut result = json!({"cached":[],"after":after,"next":null,"catalog":[],"partial":[],
        "partial_available":partial_available,"partial_offset":partial_offset.to_string(),"partial_next":null,"partial_warning":null,
        "sources":[],"curated":{},"sources_available":sources_available,"cache_available":cache_available,"warning":null});
    if cache_available {
        let QueryResult::CacheInventory(page) = control
            .block_on(control.client.query(Query::CacheInventory {
                after: after.map(str::to_owned),
                limit: 32,
            }))
            .map_err(|_| Error::State("Original host cache inventory unavailable".into()))?
        else {
            return Err(Error::State("Unexpected host cache inventory".into()));
        };
        result["cached"] = json!(page.entries);
        result["next"] = json!(page.next);
    }
    if sources_available {
        let QueryResult::SourceInventory(inventory) = control
            .block_on(control.client.query(Query::SourceInventory {}))
            .map_err(|_| Error::State("Original host source inventory unavailable".into()))?
        else {
            return Err(Error::State("Unexpected host source inventory".into()));
        };
        let mut curated = serde_json::Map::new();
        for source in &inventory.sources {
            let entries = inventory
                .curated
                .get(&source.name)
                .into_iter()
                .flatten()
                .cloned()
                .map(|entry| {
                    crate::control_host::attached::browser_source_entry(source.kind, entry)
                })
                .collect::<Result<Vec<_>>>()?;
            curated.insert(source.name.clone(), json!(entries));
        }
        result["sources"] = json!(inventory.sources.iter().map(|source| json!({
            "name":source.name,"kind":source.kind,"enabled":source.enabled,"configured":source.configured,
        })).collect::<Vec<_>>());
        result["curated"] = Value::Object(curated);
        result["catalog"] = json!(inventory.catalog.iter().map(|target| json!({
            "slug":target.slug,"task":target.task,"repository":target.repository,
            "source_layout":target.source_layout,"source_status":target.source_status,
            "execution_status":target.execution_status,"payload_hold":target.payload_hold,"note":target.note,
        })).collect::<Vec<_>>());
    }
    if partial_available {
        match control.block_on(control.client.query(Query::PartialInventory {
            offset: partial_offset,
            limit: 32,
        })) {
            Ok(QueryResult::PartialInventory(page)) => {
                result["partial"] = json!(page.entries.into_iter().map(|entry| json!({
                    "key":entry.key,"bytes":entry.bytes.to_string(),"total":entry.total.to_string(),
                })).collect::<Vec<_>>());
                result["partial_next"] = json!(page.next.map(|next| next.to_string()));
            }
            _ => {
                result["partial_warning"] = json!(
                    "Partial inventory unavailable; other host metadata remains visible. Refresh to observe again."
                );
            }
        }
    }
    Ok(result)
}

pub(super) fn devices(control: &Attached) -> Result<Value> {
    let QueryResult::DeviceInventory(inventory) = control
        .block_on(control.client.query(Query::DeviceInventory {}))
        .map_err(|_| Error::State("Original host device inventory unavailable".into()))?
    else {
        return Err(Error::State(
            "Original host returned an unexpected device inventory".into(),
        ));
    };
    Ok(
        json!({"observed_unix_ms":inventory.observed_unix_ms.to_string(),"devices":inventory.devices}),
    )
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
        let models_changed = page.events.iter().any(|event| match &event.kind {
            ObservationKind::CacheAliasFinished { success } => *success,
            ObservationKind::CacheReclamationFinished { outcome } => matches!(
                outcome,
                zerogravity::control::ReclaimStatus::Durable
                    | zerogravity::control::ReclaimStatus::Incomplete
            ),
            ObservationKind::DownloadChanged { status, .. } => status.terminal(),
            ObservationKind::OperationFinished { kind, success, .. } => {
                *success
                    && matches!(
                        kind,
                        zerogravity::service::OperationKind::Sources
                            | zerogravity::service::OperationKind::Settings
                    )
            }
            _ => false,
        });
        let devices_changed = page.events.iter().any(|event| {
            matches!(
                event.kind,
                ObservationKind::ModelLoadFinished { .. }
                    | ObservationKind::ModelUnloadFinished { .. }
            )
        });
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
            if page.missed == 0 {
                if models_changed {
                    socket.write_all(b"event: models\ndata: {}\n\n")?;
                }
                if devices_changed {
                    socket.write_all(b"event: devices\ndata: {}\n\n")?;
                }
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
