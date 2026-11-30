//! Service-bound read-only projections of existing native queries.
use super::{
    Handler, MAX_RESOURCE_URI_BYTES, MAX_RESULT_BYTES, host_error, result_too_large, schema,
};
use crate::{
    authoring::RevisionRef,
    client::{
        ControlClient, ResourceQuery,
        adapter::{Capabilities, ErrorInfo, MAX_MANAGEMENT_PAGE, Query},
    },
    service::OperationId,
};
use rmcp::{
    ErrorData,
    model::{
        CacheScope, ContentBlock, ErrorCode, ReadResourceResponse, ReadResourceResult, Resource,
        ResourceContents, ResourceTemplate,
    },
};

const MIME_TYPE: &str = "application/json";

pub(super) fn list(adapter: &ControlClient, capabilities: &Capabilities) -> Vec<Resource> {
    let service = adapter.service_id();
    let mut resources = vec![resource(
        service,
        "capabilities",
        "Native Service capabilities and this host's immutable grants.",
    )];
    if adapter.grants().observe {
        resources.extend([
            resource(service, "models", "First page of native model inventory (up to 64 registrations); retains native continuation metadata."),
            resource(service, "tasks", "Current bounded native prepared-task inventory."),
            resource(service, "task-bindings", "Current bounded native task bindings."),
            resource(service, "resources", "First page of original native resource inspection; retains native continuation metadata."),
            resource(service, "control-observations", "Original native control observation cursor. Start before inspecting views; consume native observation pages and resnapshot on gaps. Subscription updates are URI-only invalidation hints, not complete activity or resource-counter updates."),
        ]);
        resources.extend([
            resource(
                service,
                "model-revisions",
                "Current bounded native model revision references.",
            ),
            resource(
                service,
                "mapping-revisions",
                "Current bounded native mapping revision references.",
            ),
        ]);
    }
    resources.retain(|resource| {
        query(service, &resource.uri)
            .ok()
            .is_some_and(|query| supported(capabilities, &query))
    });
    resources
}

pub(super) fn templates(
    adapter: &ControlClient,
    capabilities: &Capabilities,
) -> Vec<ResourceTemplate> {
    let grants = adapter.grants();
    let service = adapter.service_id();
    let mut templates = Vec::new();
    if grants.observe {
        templates.push(template(service, "operations/{sequence}", "operations", "Original retained operation; native kind grants and private-detail rules apply. Sequence is a canonical decimal u64. Native retention applies; shutdown preserves retained outcomes."));
        if grants.private_details {
            templates.push(template(service, "task-revisions/{id}", "task-revisions", "Original task revision definition; requires private details. ID is a canonical decimal u64. Deletion or Service shutdown ends access."));
        }
        templates.extend([
            template(service, "model-revisions/{id}", "model-revisions", "Original native model revision metadata. ID is a canonical decimal u64. Deletion or Service shutdown ends access."),
            template(service, "mapping-revisions/{id}", "mapping-revisions", "Original native mapping revision metadata. ID is a canonical decimal u64. Deletion or Service shutdown ends access."),
        ]);
    }
    templates.retain(|template| {
        let uri = template
            .uri_template
            .replace("{sequence}", "1")
            .replace("{id}", "1");
        query(service, &uri)
            .ok()
            .is_some_and(|query| supported(capabilities, &query))
    });
    templates
}

fn supported(capabilities: &Capabilities, query: &Query) -> bool {
    serde_json::to_value(query)
        .ok()
        .and_then(|value| {
            value
                .get("kind")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
        .is_some_and(|kind| schema::query_supported(&kind, capabilities))
}

fn resource(service: u64, path: &str, description: &str) -> Resource {
    Resource::new(format!("zg://{service}/{path}"), path)
        .with_description(description)
        .with_mime_type(MIME_TYPE)
}
pub(super) fn control_observations_uri(service: u64) -> String {
    format!("zg://{service}/control-observations")
}
fn template(service: u64, path: &str, name: &str, description: &str) -> ResourceTemplate {
    ResourceTemplate::new(format!("zg://{service}/{path}"), name)
        .with_description(description)
        .with_mime_type(MIME_TYPE)
}

pub(super) fn operation_link(id: OperationId) -> ContentBlock {
    ContentBlock::resource_link(resource(
        id.service_id(),
        &format!("operations/{}", id.sequence()),
        "Original retained operation; native grants and retention apply.",
    ))
}

pub(super) async fn read(
    handler: &Handler,
    uri: &str,
    cancelled: &tokio_util::sync::CancellationToken,
) -> Result<ReadResourceResponse, ErrorData> {
    let query = query(handler.adapter.service_id(), uri).map_err(error)?;
    // Portable URI parsing also serves attached rich hosts. Keep the original
    // unavailable-URI error on direct builds that never supported these routes;
    // attached reads still reach the native permission/capability checks.
    if handler.adapter.remote_capabilities().is_none() && !supported(&handler.capabilities, &query)
    {
        return Err(error(not_found()));
    }
    let result = handler.query(query, cancelled).await.map_err(error)?;
    if !schema::fits(&result, MAX_RESULT_BYTES) {
        return Err(error(result_too_large()));
    }
    let value = schema::encode(&result)
        .map_err(|_| ErrorData::internal_error("Could not encode native resource", None))?;
    let text = serde_json::to_string(&value)
        .map_err(|_| ErrorData::internal_error("Could not encode native resource", None))?;
    Ok(ReadResourceResult::new(vec![
        ResourceContents::text(text, uri).with_mime_type(MIME_TYPE),
    ])
    .with_ttl_ms(0)
    .with_cache_scope(CacheScope::Private)
    .into())
}

// Restricted grammar needs no decoding/normalization: each accepted byte is canonical.
fn query(service_id: u64, uri: &str) -> Result<Query, ErrorInfo> {
    if uri.len() > MAX_RESOURCE_URI_BYTES {
        return Err(invalid_uri());
    }
    let (service, path) = uri
        .strip_prefix("zg://")
        .and_then(|rest| rest.split_once('/'))
        .ok_or_else(invalid_uri)?;
    let service = decimal(service).ok_or_else(invalid_uri)?;
    let (name, id) = match path.split_once('/') {
        Some((name, id)) => (name, Some(decimal(id).ok_or_else(invalid_uri)?)),
        None => (path, None),
    };
    if !name.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        || !name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        return Err(invalid_uri());
    }
    if service != service_id {
        return Err(not_found());
    }
    let reference = |id| RevisionRef { service_id, id };
    match (name, id) {
        ("capabilities", None) => Ok(Query::Capabilities),
        ("models", None) => Ok(Query::Models {
            after: None,
            limit: MAX_MANAGEMENT_PAGE,
        }),
        ("tasks", None) => Ok(Query::Tasks),
        ("task-bindings", None) => Ok(Query::TaskBindings),
        ("control-observations", None) => Ok(Query::ObservationStart),
        ("resources", None) => Ok(Query::ResourceInspection {
            query: ResourceQuery::default(),
        }),
        ("operations", Some(sequence)) => {
            // OperationId's native fields are private; its owned serde form preserves both IDs.
            let id = serde_json::from_value(
                serde_json::json!({"service": service_id, "sequence": sequence}),
            )
            .map_err(|_| {
                host_error(
                    500,
                    "mcp_resource_reference",
                    "Could not construct native operation reference",
                )
            })?;
            Ok(Query::Operation { id })
        }
        ("task-revisions", Some(id)) => Ok(Query::Revision {
            reference: reference(id),
        }),
        ("model-revisions", None) => Ok(Query::ModelRevisions),
        ("mapping-revisions", None) => Ok(Query::MappingRevisions),
        ("model-revisions", Some(id)) => Ok(Query::ModelRevision {
            reference: reference(id),
        }),
        ("mapping-revisions", Some(id)) => Ok(Query::MappingRevision {
            reference: reference(id),
        }),
        _ => Err(not_found()),
    }
}
fn decimal(value: &str) -> Option<u64> {
    if value.is_empty()
        || value.len() > 20
        || (value.len() > 1 && value.starts_with('0'))
        || !value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    value.parse().ok()
}
fn invalid_uri() -> ErrorInfo {
    host_error(
        400,
        "mcp_invalid_resource_uri",
        "Invalid ZeroGravity resource URI",
    )
}
fn not_found() -> ErrorInfo {
    host_error(
        404,
        "mcp_resource_not_found",
        "ZeroGravity resource is unavailable",
    )
}

pub(super) fn error(error: ErrorInfo) -> ErrorData {
    let error = if schema::fits(&error, MAX_RESULT_BYTES - 16) {
        error
    } else {
        result_too_large()
    };
    let value = match schema::encode(&error) {
        Ok(value) => value,
        Err(_) => return ErrorData::internal_error("Could not encode native resource error", None),
    };
    let data = Some(serde_json::json!({"error": value}));
    match error.status {
        404 | 410 => ErrorData::resource_not_found("ZeroGravity resource is unavailable", data),
        400 => ErrorData::invalid_params("Invalid ZeroGravity resource request", data),
        _ => ErrorData::new(ErrorCode(-32000), "Native resource query failed", data),
    }
}
