//! Schemas reuse the native request DTOs; only exact integer representation differs.
use crate::client::adapter::{
    Capabilities, DefinitionDomain, DurableCommand, Grants, ManagementCommand, PreparationKind,
    ResourceOperation,
};
#[cfg(test)]
use crate::client::adapter::{Command, Query};
use serde_json::{Map, Value};

#[cfg(test)]
use crate::wire::decode;
use crate::wire::{command_native, query_native};
pub(super) use crate::wire::{decode_command, decode_query, encode, fits};
type JsonObject = Map<String, Value>;

pub(super) fn query_for(grants: Grants, capabilities: &Capabilities) -> JsonObject {
    scoped(query_native(), |kind| {
        query_supported(kind, capabilities)
            && (kind == "capabilities"
                || (grants.observe
                    && (!matches!(kind, "cache_inventory" | "partial_inventory")
                        || grants.maintain_cache)
                    && (kind != "source_inventory" || grants.manage_sources)
                    && (kind != "profile_inventory" || grants.manage_settings)
                    && (grants.private_details
                        || !matches!(
                            kind,
                            "model_nodes"
                                | "model_region"
                                | "mapping_region"
                                | "checkpoint"
                                | "checkpoints"
                                | "saved_recipe"
                                | "saved_record"
                                | "saved_model_recipe"
                                | "saved_mapping_recipe"
                                | "draft"
                                | "revision"
                        ))))
    })
}
#[cfg(test)]
pub(super) fn command(grants: Grants) -> JsonObject {
    command_for(grants, None)
}
pub(super) fn command_for(grants: Grants, remote: Option<&Capabilities>) -> JsonObject {
    let mut schema = scoped(command_native(), |kind| {
        command_supported(kind, remote)
            && match kind {
                "run" => grants.run,
                "control_download" => grants.observe && grants.control_download,
                "management" => has_management_for(grants, remote),
                "activate_task"
                | "deactivate_task"
                | "activate_task_keyed"
                | "deactivate_task_keyed"
                | "reconcile_activation" => grants.activate,
                "cancel_operation" => {
                    grants.prepare
                        || grants.activate
                        || grants.run
                        || has_management_for(grants, remote)
                }
                "prepare_mapping"
                | "prepare_mapping_keyed"
                | "reconcile_preparation"
                | "forget_region"
                | "prepare_task"
                | "forget_task" => grants.prepare,
                _ => grants.author,
            }
    });
    let management_allowed = |kind: &str| {
        ManagementCommand::kind_allowed(kind, grants)
            && (!matches!(kind, "alias_cache" | "reclaim_cache")
                || remote.is_some()
                || cfg!(all(
                    feature = "cache",
                    any(target_os = "linux", target_os = "macos")
                )))
            && (!matches!(kind, "start_listener" | "stop_listener")
                || remote.is_some()
                || cfg!(feature = "serve"))
            && (!matches!(
                kind,
                "inspect_repository" | "preview_pull" | "pull" | "load_acquired"
            ) || remote.is_some()
                || cfg!(all(
                    feature = "acquisition",
                    any(target_os = "linux", target_os = "macos", windows)
                )))
            && remote.is_none_or(|caps| {
                caps.management_commands
                    .iter()
                    .any(|command| command == kind)
            })
    };
    scope_definition(&mut schema, "ManagementCommand", management_allowed);
    let quant = remote.is_some_and(|caps| caps.acquisition_quant)
        && ["preview_pull", "pull"].into_iter().any(management_allowed);
    scope_definition(&mut schema, "AcquisitionRequest", |kind| {
        kind != "quant" || quant
    });
    schema
}
fn scope_definition(schema: &mut JsonObject, name: &str, allowed: impl Fn(&str) -> bool) {
    if let Some(definition) = schema.get_mut("$defs").and_then(|defs| defs.get_mut(name)) {
        for keyword in ["oneOf", "anyOf"] {
            if let Some(variants) = definition.get_mut(keyword).and_then(Value::as_array_mut) {
                variants.retain(|variant| kind(variant).is_some_and(&allowed));
                if variants.is_empty() {
                    *definition = Value::Bool(false);
                }
                break;
            }
        }
    }
}
fn has_management_for(grants: Grants, remote: Option<&Capabilities>) -> bool {
    remote.map_or_else(
        || has_management(grants),
        |caps| {
            caps.management_commands
                .iter()
                .any(|kind| ManagementCommand::kind_allowed(kind, grants))
        },
    )
}
pub(super) fn has_management(grants: Grants) -> bool {
    ((grants.preview_acquisition || grants.acquire)
        && cfg!(all(
            feature = "acquisition",
            any(target_os = "linux", target_os = "macos", windows)
        )))
        || grants.manage_models
        || grants.manage_sources
        || grants.manage_settings
        || (grants.manage_listeners && cfg!(feature = "serve"))
        || (grants.maintain_cache
            && cfg!(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            )))
}

// Both direct and attached discovery intersect actual native support with the
// portable read DTOs. Decoding a variant is not a host execution capability.
pub(super) fn query_supported(kind: &str, caps: &Capabilities) -> bool {
    let domain = |value| caps.definition_domains.contains(&value);
    let preparation = |value| caps.preparation_kinds.contains(&value);
    match kind {
        "model_nodes" | "model_region" => {
            domain(DefinitionDomain::ImportedModel) && caps.program_inspection.is_some()
        }
        "mapping_region" => domain(DefinitionDomain::Mapping) && caps.program_inspection.is_some(),
        "model_draft" | "model_revision" | "model_validation" | "model_revisions" => {
            domain(DefinitionDomain::ImportedModel)
        }
        "mapping_draft" | "mapping_revision" | "mapping_validation" | "mapping_revisions" => {
            domain(DefinitionDomain::Mapping)
        }
        "region" | "regions" => preparation(PreparationKind::MappingRegion),
        "preparation" | "preparation_command" | "preparations" => {
            caps.recipe_store.is_some() && preparation(PreparationKind::MappingRegion)
        }
        "region_resource_estimate" => {
            preparation(PreparationKind::MappingRegion)
                && caps
                    .resource_operations
                    .contains(&ResourceOperation::EstimatePreparedRegion)
        }
        "checkpoint" | "checkpoints" => caps.checkpoint_inspection,
        "resource_inspection" => caps
            .resource_operations
            .contains(&ResourceOperation::Inspect),
        "observation_start" | "observations" => caps.observations.max_page != 0,
        "draft" | "revision" | "validate_draft" | "validate_revision" => {
            domain(DefinitionDomain::SerialTask)
        }
        "task" | "tasks" => preparation(PreparationKind::SerialTask),
        "task_binding" | "task_bindings" => caps.task_activation,
        "activation" | "activation_command" | "activations" => {
            caps.recipe_store.is_some() && caps.task_activation
        }
        "saved_recipes" | "saved_recipe" | "saved_record" | "saved_command" => {
            caps.recipe_store.is_some()
        }
        "saved_model_recipe" => {
            caps.recipe_store.is_some() && domain(DefinitionDomain::ImportedModel)
        }
        "saved_mapping_recipe" => caps.recipe_store.is_some() && domain(DefinitionDomain::Mapping),
        "listener" => caps.listener_inspection,
        "control_snapshot" => caps.control_snapshot,
        "download" => caps.download_observation,
        "cache_inventory" => caps.cache_inventory,
        "partial_inventory" => caps.partial_inventory,
        "device_inventory" => caps.device_inventory,
        "source_inventory" => caps.source_inventory,
        "profile_inventory" => caps.profile_inventory,
        _ => true,
    }
}
fn command_supported(kind: &str, remote: Option<&Capabilities>) -> bool {
    let Some(caps) = remote else {
        return kind != "control_download"
            || cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ));
    };
    let domain = |value| caps.definition_domains.contains(&value);
    let preparation = |value| caps.preparation_kinds.contains(&value);
    let durable = |value| caps.durable_commands.contains(&value);
    match kind {
        "management" => !caps.management_commands.is_empty(),
        "run" => caps.bounded_run,
        "control_download" => caps.control_download,
        "activate_task" | "deactivate_task" => caps.task_activation,
        "reconcile_activation" => caps.recipe_store.is_some() && caps.task_activation,
        "activate_task_keyed" => caps.task_activation && durable(DurableCommand::ActivateTask),
        "deactivate_task_keyed" => caps.task_activation && durable(DurableCommand::DeactivateTask),
        "prepare_task" | "forget_task" => preparation(PreparationKind::SerialTask),
        "prepare_mapping" | "forget_region" => preparation(PreparationKind::MappingRegion),
        "reconcile_preparation" => {
            caps.recipe_store.is_some() && preparation(PreparationKind::MappingRegion)
        }
        "prepare_mapping_keyed" => {
            preparation(PreparationKind::MappingRegion) && durable(DurableCommand::PrepareMapping)
        }
        "create_mapping_draft"
        | "edit_mapping_draft"
        | "freeze_mapping_draft"
        | "derive_mapping_draft"
        | "remove_mapping_draft"
        | "remove_mapping_revision" => domain(DefinitionDomain::Mapping),
        "freeze_model_draft"
        | "derive_model_draft"
        | "remove_model_draft"
        | "remove_model_revision" => domain(DefinitionDomain::ImportedModel),
        "save_task_recipe" => {
            domain(DefinitionDomain::SerialTask) && durable(DurableCommand::SaveTaskRecipe)
        }
        "save_model_recipe" => {
            domain(DefinitionDomain::ImportedModel) && durable(DurableCommand::SaveModelRecipe)
        }
        "save_mapping_recipe" => {
            domain(DefinitionDomain::Mapping) && durable(DurableCommand::SaveMappingRecipe)
        }
        "cancel_operation" => true,
        _ => domain(DefinitionDomain::SerialTask),
    }
}

fn scoped(native: &Value, allowed: impl Fn(&str) -> bool) -> JsonObject {
    let mut schema = native.clone();
    for keyword in ["oneOf", "anyOf"] {
        if let Some(variants) = schema.get_mut(keyword).and_then(Value::as_array_mut) {
            variants.retain(|variant| kind(variant).is_some_and(&allowed));
            if variants.is_empty() {
                schema
                    .as_object_mut()
                    .expect("schema object")
                    .insert("not".into(), serde_json::json!({}));
                schema
                    .as_object_mut()
                    .expect("schema object")
                    .remove(keyword);
            }
            break;
        }
    }
    exact_integer_schema(&mut schema);
    let mut object = schema.as_object().expect("native schema object").clone();
    object.insert("type".into(), Value::String("object".into()));
    object
}
fn kind(schema: &Value) -> Option<&str> {
    let tag = schema.get("properties")?.get("kind")?;
    tag.get("const")
        .and_then(Value::as_str)
        .or_else(|| tag.get("enum")?.as_array()?.first()?.as_str())
}
fn exact_integer_schema(schema: &mut Value) {
    match schema {
        Value::Object(object) => {
            if object.get("format").and_then(Value::as_str) == Some("uint64") {
                object.remove("minimum");
                object.remove("maximum");
                let nullable = object
                    .get("type")
                    .and_then(Value::as_array)
                    .is_some_and(|types| types.iter().any(|ty| ty == "null"));
                object.insert(
                    "type".into(),
                    if nullable {
                        serde_json::json!(["string", "null"])
                    } else {
                        Value::String("string".into())
                    },
                );
                object.insert("format".into(), Value::String("uint64-decimal".into()));
                object.insert(
                    "pattern".into(),
                    Value::String("^(0|[1-9][0-9]{0,19})$".into()),
                );
                object.insert("maxLength".into(), Value::from(20));
                object.insert("description".into(), Value::String("Exact unsigned 64-bit integer as a canonical decimal string (0..18446744073709551615).".into()));
            }
            for child in object.values_mut() {
                exact_integer_schema(child);
            }
        }
        Value::Array(array) => {
            for child in array {
                exact_integer_schema(child);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::{DraftRef, TaskDefinition};
    use serde::Serialize;

    fn query(grants: Grants) -> JsonObject {
        let service = crate::Service::embedded_blocking().unwrap();
        let crate::client::adapter::QueryResult::Capabilities(capabilities) = service
            .client()
            .restricted(grants)
            .query(Query::Capabilities)
            .unwrap()
        else {
            panic!("capabilities")
        };
        let schema = query_for(grants, &capabilities);
        service.shutdown_blocking().unwrap();
        schema
    }
    fn arguments(value: Value) -> JsonObject {
        value.as_object().unwrap().clone()
    }
    fn variants(schema: &JsonObject) -> Vec<&str> {
        schema
            .get("oneOf")
            .or_else(|| schema.get("anyOf"))
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .filter_map(kind)
            .collect()
    }
    #[test]
    fn download_schema_requires_original_host_support_and_separate_control_authority() {
        use crate::client::adapter::{DownloadRef, QueryResult};
        use crate::control::DownloadCommand;
        let advertises = |schema: &JsonObject, name: &str| {
            schema
                .get("oneOf")
                .or_else(|| schema.get("anyOf"))
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .any(|variant| kind(variant) == Some(name))
        };
        let service = crate::Service::embedded_blocking().unwrap();
        let grants = Grants {
            observe: true,
            control_download: true,
            ..Grants::default()
        };
        let QueryResult::Capabilities(mut capabilities) = service
            .client()
            .restricted(grants)
            .query(Query::Capabilities)
            .unwrap()
        else {
            panic!("capabilities")
        };
        assert_eq!(
            capabilities.download_observation,
            cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))
        );
        assert_eq!(
            capabilities.control_download,
            capabilities.download_observation
        );
        capabilities.download_observation = true;
        capabilities.control_download = true;
        assert!(advertises(&query_for(grants, &capabilities), "download"));
        assert!(advertises(
            &command_for(grants, Some(&capabilities)),
            "control_download"
        ));
        for denied in [
            Grants::default(),
            Grants {
                observe: true,
                acquire: true,
                ..Grants::default()
            },
            Grants {
                control_download: true,
                ..Grants::default()
            },
        ] {
            assert!(!advertises(
                &command_for(denied, Some(&capabilities)),
                "control_download"
            ));
        }
        capabilities.control_download = false;
        assert!(!advertises(
            &command_for(grants, Some(&capabilities)),
            "control_download"
        ));
        capabilities.download_observation = false;
        assert!(!advertises(&query_for(grants, &capabilities), "download"));
        let mut legacy = serde_json::to_value(&capabilities).unwrap();
        legacy
            .as_object_mut()
            .unwrap()
            .remove("download_observation");
        legacy.as_object_mut().unwrap().remove("control_download");
        let legacy: Capabilities = serde_json::from_value(legacy).unwrap();
        assert!(!legacy.download_observation && !legacy.control_download);
        let command = Command::ControlDownload {
            reference: DownloadRef {
                service_id: u64::MAX,
                id: 9_007_199_254_740_993,
            },
            command: DownloadCommand::Pause,
        };
        let encoded = encode(&command).unwrap();
        assert_eq!(encoded["reference"]["service_id"], u64::MAX.to_string());
        assert_eq!(encoded["reference"]["id"], "9007199254740993");
        let Command::ControlDownload { reference, .. } =
            decode_command(arguments(encoded.clone())).unwrap()
        else {
            panic!("download command")
        };
        assert_eq!(reference.id, 9_007_199_254_740_993);
        for invalid in [
            serde_json::json!(1),
            serde_json::json!("01"),
            serde_json::json!("-1"),
        ] {
            let mut malformed = encoded.clone();
            malformed["reference"]["id"] = invalid;
            assert!(decode_command(arguments(malformed)).is_err());
        }
        let mut unknown = encoded;
        unknown["reference"]["operation_id"] = serde_json::json!("1");
        assert!(decode_command(arguments(unknown)).is_err());
        service.shutdown_blocking().unwrap();
    }
    #[test]
    fn acquisition_schema_intersects_native_support_and_portable_peer_commands() {
        let definition_kinds = |schema: &JsonObject, name: &str| {
            let definition = &schema["$defs"][name];
            definition
                .get("oneOf")
                .or_else(|| definition.get("anyOf"))
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(kind)
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        let service = crate::Service::embedded_blocking().unwrap();
        let grants = Grants {
            observe: true,
            preview_acquisition: true,
            acquire: true,
            ..Default::default()
        };
        let crate::client::adapter::QueryResult::Capabilities(mut remote) = service
            .client()
            .restricted(grants)
            .query(Query::Capabilities)
            .unwrap()
        else {
            panic!("capabilities")
        };
        let kinds = |schema: &JsonObject| definition_kinds(schema, "ManagementCommand");
        let requests = |schema: &JsonObject| definition_kinds(schema, "AcquisitionRequest");
        let direct = command_for(grants, None);
        for command in ["preview_pull", "pull"] {
            assert_eq!(
                kinds(&direct).iter().any(|kind| kind == command),
                cfg!(all(
                    feature = "acquisition",
                    any(target_os = "linux", target_os = "macos", windows)
                ))
            );
        }
        assert!(
            !kinds(&command_for(grants, Some(&remote)))
                .iter()
                .any(|kind| matches!(kind.as_str(), "preview_pull" | "pull"))
        );
        remote.management_commands = vec!["preview_pull".into(), "pull".into()];
        let mut legacy = serde_json::to_value(&remote).unwrap();
        legacy.as_object_mut().unwrap().remove("acquisition_quant");
        let legacy: Capabilities = serde_json::from_value(legacy).unwrap();
        assert!(!legacy.acquisition_quant);
        assert_eq!(
            requests(&command_for(grants, Some(&legacy))),
            ["catalog", "files"]
        );
        remote.acquisition_quant = true;
        for grants in [
            Grants {
                acquire: false,
                ..grants
            },
            Grants {
                preview_acquisition: false,
                ..grants
            },
        ] {
            assert_eq!(
                requests(&command_for(grants, Some(&remote))),
                ["catalog", "files", "quant"]
            );
        }
        assert_eq!(
            requests(&command_for(Grants::default(), Some(&remote))),
            ["catalog", "files"]
        );
        assert_eq!(
            kinds(&command_for(grants, Some(&remote))),
            ["preview_pull", "pull"]
        );
        assert_eq!(
            kinds(&command_for(
                Grants {
                    acquire: false,
                    ..grants
                },
                Some(&remote)
            )),
            ["preview_pull"]
        );
        assert_eq!(
            kinds(&command_for(
                Grants {
                    preview_acquisition: false,
                    ..grants
                },
                Some(&remote)
            )),
            ["pull"]
        );
        assert!(
            command_for(
                Grants {
                    preview_acquisition: false,
                    acquire: false,
                    ..grants
                },
                Some(&remote)
            )
            .contains_key("not")
        );
        service.shutdown_blocking().unwrap();
    }
    #[tokio::test]
    async fn listener_schema_intersects_host_support_and_grants_without_local_serving() {
        fn management_variants(schema: &JsonObject) -> Vec<&str> {
            let definition = &schema["$defs"]["ManagementCommand"];
            definition
                .get("oneOf")
                .or_else(|| definition.get("anyOf"))
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(kind)
                .collect()
        }
        let service = crate::Service::embedded().await.unwrap();
        let grants = Grants {
            observe: true,
            manage_listeners: true,
            ..Default::default()
        };
        let adapter = service.client().restricted(grants);
        let crate::client::adapter::QueryResult::Capabilities(mut remote) =
            adapter.query(Query::Capabilities).unwrap()
        else {
            panic!("capabilities")
        };
        assert_eq!(
            variants(&query_for(grants, &remote)).contains(&"listener"),
            cfg!(feature = "serve")
        );
        let direct = command_for(grants, None);
        assert_eq!(has_management_for(grants, None), cfg!(feature = "serve"));
        assert_eq!(
            management_variants(&direct),
            if cfg!(feature = "serve") {
                vec!["start_listener", "stop_listener"]
            } else {
                Vec::new()
            }
        );
        if !cfg!(feature = "serve") {
            assert!(direct.contains_key("not"));
        }
        remote.listener_inspection = true;
        remote.management_commands = vec!["start_listener".into(), "stop_listener".into()];
        assert!(variants(&query_for(grants, &remote)).contains(&"listener"));
        let attached = command_for(grants, Some(&remote));
        assert!(variants(&attached).contains(&"management"));
        assert!(variants(&attached).contains(&"cancel_operation"));
        assert_eq!(
            management_variants(&attached),
            ["start_listener", "stop_listener"]
        );
        let observer = Grants {
            manage_listeners: false,
            ..grants
        };
        assert!(variants(&query_for(observer, &remote)).contains(&"listener"));
        assert!(command_for(observer, Some(&remote)).contains_key("not"));
        assert!(
            !variants(&query_for(
                Grants {
                    observe: false,
                    ..grants
                },
                &remote
            ))
            .contains(&"listener")
        );
        remote.management_commands = vec!["stop_listener".into()];
        assert_eq!(
            management_variants(&command_for(grants, Some(&remote))),
            ["stop_listener"]
        );
        remote.listener_inspection = false;
        remote.management_commands.clear();
        assert!(!variants(&query_for(grants, &remote)).contains(&"listener"));
        assert!(command_for(grants, Some(&remote)).contains_key("not"));
        service.shutdown().await.unwrap();
    }

    #[test]
    fn listener_schema_decodes_portable_requests_with_exact_identities() {
        use crate::client::adapter::{ListenerReference, ListenerView, QueryResult};
        let model = serde_json::json!({
            "alias": "selected",
            "registration_id": (u64::MAX - 1).to_string(),
            "service_id": u64::MAX.to_string()
        });
        let start = decode_command(arguments(serde_json::json!({
            "kind": "management",
            "command": {
                "kind": "start_listener",
                "reference": model,
                "address": "127.0.0.1:0"
            }
        })))
        .unwrap();
        assert!(matches!(
            start,
            Command::Management {
                command: ManagementCommand::StartListener { reference, .. }
            } if reference.service_id == u64::MAX && reference.registration_id == u64::MAX - 1
        ));
        let reference = serde_json::json!({
            "service_id": u64::MAX.to_string(),
            "generation": (u64::MAX - 1).to_string(),
            "address": "[::1]:12345"
        });
        let stop = serde_json::json!({
            "kind": "management",
            "command": {"kind": "stop_listener", "reference": reference}
        });
        assert!(matches!(
            decode_command(arguments(stop.clone())).unwrap(),
            Command::Management {
                command: ManagementCommand::StopListener { reference }
            } if reference.service_id == u64::MAX && reference.generation == u64::MAX - 1
        ));
        let mut extra = stop;
        extra["command"]["api_key"] = Value::String("request-selected".into());
        assert!(decode_command(arguments(extra)).is_err());
        assert!(matches!(
            decode_query(arguments(serde_json::json!({"kind": "listener"}))).unwrap(),
            Query::Listener {}
        ));
        assert!(
            decode_query(arguments(
                serde_json::json!({"kind": "listener", "scope": "all"})
            ))
            .is_err()
        );
        let encoded = encode(&QueryResult::Listener(ListenerView {
            state: "listening".into(),
            reference: Some(ListenerReference {
                service_id: u64::MAX,
                generation: u64::MAX - 1,
                address: "[::1]:12345".parse().unwrap(),
            }),
        }))
        .unwrap();
        assert_eq!(
            encoded["value"]["reference"]["service_id"],
            u64::MAX.to_string()
        );
        assert_eq!(
            encoded["value"]["reference"]["generation"],
            (u64::MAX - 1).to_string()
        );
    }

    #[tokio::test]
    async fn profile_schema_intersects_named_host_support_and_original_settings_grants() {
        use crate::client::{
            ConfigurationTarget,
            adapter::{ManagementContext, QueryResult},
        };
        let service = crate::Service::embedded().await.unwrap();
        let grants = Grants {
            observe: true,
            manage_settings: true,
            ..Default::default()
        };
        let adapter = service.client().restricted(grants);
        let QueryResult::Capabilities(mut remote) = adapter.query(Query::Capabilities).unwrap()
        else {
            panic!("capabilities")
        };
        assert!(!variants(&query_for(grants, &remote)).contains(&"profile_inventory"));
        let mut old_capabilities = serde_json::to_value(&remote).unwrap();
        old_capabilities
            .as_object_mut()
            .unwrap()
            .remove("profile_inventory");
        let old_capabilities: Capabilities = serde_json::from_value(old_capabilities).unwrap();
        assert!(!old_capabilities.profile_inventory);
        let root = std::env::temp_dir().join("zg-profile-schema-no-io");
        let target = ConfigurationTarget::profile_in(&root, "default").unwrap();
        let kinds = [
            "read_profile",
            "create_profile",
            "copy_profile",
            "validate_profile",
            "update_profile",
            "remove_profile",
        ];
        for target in [
            ConfigurationTarget::new(target.path().to_owned(), true).unwrap(),
            target,
        ] {
            let expected = target.profile_name().is_some();
            let fixed = service
                .client()
                .restricted(grants)
                .with_management(ManagementContext {
                    configuration: Some(target),
                    cache_root: None,
                });
            let catalogue = super::super::Server::from_adapter(fixed)
                .tool_catalogue()
                .await
                .unwrap();
            let catalogue = serde_json::to_string(&catalogue).unwrap();
            assert_eq!(catalogue.contains("profile_inventory"), expected);
            for kind in kinds {
                assert_eq!(catalogue.contains(kind), expected, "{kind}");
            }
        }
        // The DTO remains usable with a capable unlike-feature remote host.
        remote.profile_inventory = true;
        remote.management_commands = kinds.iter().map(|kind| (*kind).into()).collect();
        assert!(variants(&query_for(grants, &remote)).contains(&"profile_inventory"));
        let commands = command_for(grants, Some(&remote));
        let management = commands["$defs"]["ManagementCommand"].to_string();
        for kind in kinds {
            assert!(management.contains(kind), "{kind}");
        }
        assert!(!management.contains("activate_profile"));
        for denied in [
            Grants {
                observe: false,
                ..grants
            },
            Grants {
                manage_settings: false,
                ..grants
            },
        ] {
            assert!(!variants(&query_for(denied, &remote)).contains(&"profile_inventory"));
        }
        let denied = command_for(
            Grants {
                manage_settings: false,
                ..grants
            },
            Some(&remote),
        );
        assert!(
            !serde_json::to_string(&denied)
                .unwrap()
                .contains("read_profile")
        );
        let query = decode_query(arguments(serde_json::json!({
            "kind":"profile_inventory", "after":"default", "limit":64
        })))
        .unwrap();
        assert!(matches!(query, Query::ProfileInventory { limit: 64, .. }));
        for invalid in [
            serde_json::json!({"kind":"profile_inventory","after":null,"limit":"1"}),
            serde_json::json!({"kind":"profile_inventory","after":null,"limit":1,"root":"/private"}),
            serde_json::json!({"kind":"management","command":{
                "kind":"read_profile","name":"default","path":"/private"}}),
            serde_json::json!({"kind":"management","command":{
                "kind":"activate_profile","observed":{"service":"1","sequence":"1"}}}),
            serde_json::json!({"kind":"management","command":{
                "kind":"update_profile","observed":{"service":"1","sequence":"1"},
                "change":{"kind":"replace","yaml":"version: 2"}}}),
        ] {
            if invalid["kind"] == "profile_inventory" {
                assert!(decode_query(arguments(invalid)).is_err());
            } else {
                assert!(decode_command(arguments(invalid)).is_err());
            }
        }
        let id = serde_json::from_value(serde_json::json!({
            "service": u64::MAX, "sequence": u64::MAX - 1,
        }))
        .unwrap();
        let encoded = encode(&Command::Management {
            command: ManagementCommand::ValidateProfile { observed: id },
        })
        .unwrap();
        assert_eq!(
            encoded["command"]["observed"]["service"],
            u64::MAX.to_string()
        );
        assert!(matches!(decode_command(arguments(encoded)).unwrap(),
            Command::Management { command: ManagementCommand::ValidateProfile { observed } }
            if observed == id));
        assert!(
            service
                .client()
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        service.shutdown().await.unwrap();
    }
    #[tokio::test]
    async fn partial_inventory_schema_intersects_actual_host_support_and_original_grants() {
        let service = crate::Service::embedded().await.unwrap();
        let grants = Grants {
            observe: true,
            maintain_cache: true,
            ..Default::default()
        };
        let adapter = service.client().restricted(grants);
        let crate::client::adapter::QueryResult::Capabilities(mut remote) =
            adapter.query(Query::Capabilities).unwrap()
        else {
            panic!("capabilities")
        };
        assert!(!variants(&query_for(grants, &remote)).contains(&"partial_inventory"));
        let direct = super::super::Server::from_adapter(adapter)
            .tool_catalogue()
            .await
            .unwrap();
        assert!(
            !serde_json::to_string(&direct)
                .unwrap()
                .contains("partial_inventory")
        );
        let fixed = service.client().restricted(grants).with_management(
            crate::client::adapter::ManagementContext {
                configuration: None,
                cache_root: Some(std::env::temp_dir().join("zg-partial-schema-not-opened")),
            },
        );
        let fixed = super::super::Server::from_adapter(fixed)
            .tool_catalogue()
            .await
            .unwrap();
        assert_eq!(
            serde_json::to_string(&fixed)
                .unwrap()
                .contains("partial_inventory"),
            cfg!(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))
        );
        // Portable local DTOs may advertise a capable unlike-build remote host.
        remote.partial_inventory = true;
        assert!(variants(&query_for(grants, &remote)).contains(&"partial_inventory"));
        for denied in [
            Grants {
                observe: false,
                ..grants
            },
            Grants {
                maintain_cache: false,
                ..grants
            },
        ] {
            assert!(!variants(&query_for(denied, &remote)).contains(&"partial_inventory"));
        }
        remote.partial_inventory = false;
        assert!(!query_supported("partial_inventory", &remote));
        let Query::PartialInventory { offset, limit } = decode_query(arguments(
            serde_json::json!({"kind":"partial_inventory","offset":4096,"limit":64}),
        ))
        .unwrap() else {
            panic!("partial query")
        };
        assert_eq!((offset, limit), (4096, 64));
        for invalid in [
            serde_json::json!({"kind":"partial_inventory","offset":"0","limit":1}),
            serde_json::json!({"kind":"partial_inventory","offset":0,"limit":1,"root":"/private"}),
            serde_json::json!({"kind":"partial_inventory","offset":-1,"limit":1}),
        ] {
            assert!(decode_query(arguments(invalid)).is_err());
        }
        assert!(
            service
                .client()
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        service.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn maintenance_schema_uses_host_support_even_without_local_cache_execution() {
        let service = crate::Service::embedded().await.unwrap();
        let grants = Grants {
            observe: true,
            maintain_cache: true,
            ..Default::default()
        };
        let adapter = service.client().restricted(grants);
        let crate::client::adapter::QueryResult::Capabilities(mut remote) =
            adapter.query(Query::Capabilities).unwrap()
        else {
            panic!("capabilities result")
        };
        let cache_kinds = [
            "inspect_cache",
            "verify_cache",
            "alias_cache",
            "reclaim_cache",
        ];
        remote.management_commands = cache_kinds.iter().map(|kind| (*kind).into()).collect();
        let attached = command_for(grants, Some(&remote));
        let definition = attached["$defs"]["ManagementCommand"].to_string();
        for kind in cache_kinds {
            assert!(definition.contains(kind), "{kind}");
        }
        let arguments = serde_json::json!({
            "kind": "management",
            "command": {"kind": "reclaim_cache", "digest": "a".repeat(64), "apply": true},
        });
        assert!(matches!(
            decode_command(arguments.as_object().unwrap().clone()).unwrap(),
            Command::Management {
                command: ManagementCommand::ReclaimCache { apply: true, .. }
            }
        ));
        let denied = command_for(
            Grants {
                observe: true,
                ..Default::default()
            },
            Some(&remote),
        );
        assert!(
            !serde_json::to_string(&denied)
                .unwrap()
                .contains("reclaim_cache")
        );
        let direct = super::super::Server::from_adapter(adapter)
            .tool_catalogue()
            .await
            .unwrap();
        let direct = serde_json::to_string(&direct).unwrap();
        for kind in cache_kinds {
            assert!(
                !direct.contains(kind),
                "rootless direct host advertised {kind}"
            );
        }
        let fixed = service.client().restricted(grants).with_management(
            crate::client::adapter::ManagementContext {
                configuration: None,
                cache_root: Some(std::env::temp_dir().join("zg-schema-host-cache-not-opened")),
            },
        );
        let fixed = super::super::Server::from_adapter(fixed)
            .tool_catalogue()
            .await
            .unwrap();
        let fixed = serde_json::to_string(&fixed).unwrap();
        for kind in cache_kinds {
            assert_eq!(
                fixed.contains(kind),
                cfg!(all(
                    feature = "cache",
                    any(target_os = "linux", target_os = "macos", windows)
                )) && (!cfg!(windows) || matches!(kind, "inspect_cache" | "verify_cache"))
            );
        }
        assert!(
            service
                .client()
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        service.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn attached_discovery_intersects_remote_support_and_local_grants() {
        let service = crate::Service::embedded().await.unwrap();
        let grants = Grants {
            observe: true,
            author: true,
            prepare: true,
            activate: true,
            private_details: true,
            run: true,
            manage_models: true,
            manage_sources: true,
            manage_settings: true,
            ..Default::default()
        };
        let adapter = service.client().restricted(grants);
        let crate::client::adapter::QueryResult::Capabilities(mut remote) =
            adapter.query(Query::Capabilities).unwrap()
        else {
            panic!()
        };
        // Live inventory does not require a configured durable journal.
        assert!(remote.recipe_store.is_none());
        assert!(query_supported("task_bindings", &remote));
        assert!(!query_supported("activations", &remote));
        assert!(!query_supported("preparations", &remote));
        assert!(!command_supported("reconcile_activation", Some(&remote)));
        assert!(!command_supported("reconcile_preparation", Some(&remote)));
        // Controlled support snapshot: this tests discovery, not unlike-build execution.
        remote.definition_domains = vec![DefinitionDomain::SerialTask];
        remote.preparation_kinds = vec![PreparationKind::SerialTask];
        remote.resource_operations = vec![ResourceOperation::Inspect];
        remote.program_inspection = None;
        remote.checkpoint_inspection = false;
        remote.task_activation = false;
        remote.bounded_run = false;
        remote.recipe_store = None;
        remote.durable_commands.clear();
        remote.management_commands = vec!["read_settings".into()];
        remote.listener_inspection = true;
        assert!(query_supported("listener", &remote));
        remote.listener_inspection = false;
        assert!(!query_supported("listener", &remote));
        let queries = query_for(grants, &remote);
        let queries = variants(&queries);
        for retained in [
            "models",
            "tasks",
            "resource_inspection",
            "observations",
            "draft",
        ] {
            assert!(queries.contains(&retained), "missing {retained}");
        }
        for omitted in [
            "model_revisions",
            "mapping_revisions",
            "model_nodes",
            "mapping_region",
            "checkpoint",
            "checkpoints",
            "regions",
            "preparations",
            "region_resource_estimate",
            "task_bindings",
            "activations",
            "saved_recipes",
        ] {
            assert!(!query_supported(omitted, &remote), "supported {omitted}");
            assert!(!queries.contains(&omitted), "advertised {omitted}");
        }
        let commands = command_for(grants, Some(&remote));
        let kinds = variants(&commands);
        assert!(kinds.contains(&"create_draft"));
        assert!(kinds.contains(&"prepare_task"));
        assert!(kinds.contains(&"management"));
        for omitted in [
            "run",
            "activate_task",
            "activate_task_keyed",
            "prepare_mapping",
            "save_task_recipe",
            "create_mapping_draft",
        ] {
            assert!(
                !command_supported(omitted, Some(&remote)),
                "supported {omitted}"
            );
            assert!(!kinds.contains(&omitted), "advertised {omitted}");
        }
        let management = &commands["$defs"]["ManagementCommand"];
        let management = management
            .get("oneOf")
            .or_else(|| management.get("anyOf"))
            .unwrap();
        assert_eq!(
            management
                .as_array()
                .unwrap()
                .iter()
                .filter_map(kind)
                .collect::<Vec<_>>(),
            ["read_settings"]
        );
        assert_eq!(
            variants(&query_for(Grants::default(), &remote)),
            ["capabilities"]
        );
        let public = query_for(
            Grants {
                observe: true,
                ..Default::default()
            },
            &remote,
        );
        assert!(!variants(&public).contains(&"draft"));
        let ungranted = command_for(Grants::default(), Some(&remote));
        assert!(ungranted.contains_key("not"));
        service.shutdown().await.unwrap();
    }
    #[test]
    fn discovery_omits_unavailable_domains_and_never_emits_an_empty_union() {
        for grants in [
            Grants {
                author: true,
                ..Default::default()
            },
            Grants {
                manage_listeners: true,
                ..Default::default()
            },
            Grants {
                maintain_cache: true,
                ..Default::default()
            },
        ] {
            let schema = command(grants);
            let definition = &schema["$defs"]["ManagementCommand"];
            for keyword in ["oneOf", "anyOf"] {
                assert!(
                    definition
                        .get(keyword)
                        .and_then(Value::as_array)
                        .is_none_or(|variants| !variants.is_empty())
                );
            }
        }
        assert_eq!(
            has_management(Grants {
                manage_listeners: true,
                ..Default::default()
            }),
            cfg!(feature = "serve")
        );
        assert_eq!(
            has_management(Grants {
                maintain_cache: true,
                ..Default::default()
            }),
            cfg!(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos", windows)
            ))
        );
    }
    #[test]
    fn discovery_reuses_native_nested_types_and_scopes_permissions() {
        let none = query(Grants::default());
        assert_eq!(variants(&none), ["capabilities"]);
        let observer = query(Grants {
            observe: true,
            ..Grants::default()
        });
        assert!(variants(&observer).contains(&"resource_inspection"));
        assert!(!variants(&observer).contains(&"draft"));
        assert_eq!(
            variants(&observer).contains(&"model_revision"),
            cfg!(all(
                feature = "cache",
                any(target_os = "linux", target_os = "macos")
            ))
        );
        assert!(!variants(&observer).contains(&"saved_recipes"));
        let author = command(Grants {
            author: true,
            ..Grants::default()
        });
        assert!(variants(&author).contains(&"create_draft"));
        assert!(!variants(&author).contains(&"prepare_task"));
        let definitions = author.get("$defs").unwrap();
        assert!(
            definitions
                .get("Config")
                .unwrap()
                .get("properties")
                .unwrap()
                .get("pipelines")
                .is_some()
        );
        assert_eq!(
            definitions.pointer("/DraftRef/properties/id/type"),
            Some(&Value::String("string".into()))
        );
        assert!(
            definitions
                .pointer("/PipelinePatch/properties/name")
                .is_some()
        );
    }
    #[test]
    fn repository_discovery_intersects_compilation_remote_support_and_detail_grants() {
        let grants = Grants {
            observe: true,
            manage_sources: true,
            online_sources: true,
            private_details: true,
            ..Default::default()
        };
        let exposes = |schema: JsonObject| {
            schema
                .get("$defs")
                .and_then(|defs| defs.get("ManagementCommand"))
                .is_some_and(|definition| {
                    ["oneOf", "anyOf"].iter().any(|keyword| {
                        definition
                            .get(*keyword)
                            .and_then(Value::as_array)
                            .is_some_and(|variants| {
                                variants
                                    .iter()
                                    .any(|variant| kind(variant) == Some("inspect_repository"))
                            })
                    })
                })
        };
        assert_eq!(
            exposes(command_for(grants, None)),
            cfg!(all(
                feature = "acquisition",
                any(target_os = "linux", target_os = "macos", windows)
            ))
        );
        let service = crate::Service::embedded_blocking().unwrap();
        let crate::client::adapter::QueryResult::Capabilities(mut caps) = service
            .client()
            .restricted(grants)
            .query(Query::Capabilities)
            .unwrap()
        else {
            panic!("capabilities")
        };
        assert!(!exposes(command_for(grants, Some(&caps))));
        caps.management_commands.push("inspect_repository".into());
        assert!(exposes(command_for(grants, Some(&caps))));
        for denied in [
            Grants {
                manage_sources: false,
                ..grants
            },
            Grants {
                online_sources: false,
                ..grants
            },
            Grants {
                private_details: false,
                ..grants
            },
        ] {
            assert!(!exposes(command_for(denied, Some(&caps))));
        }
        service.shutdown_blocking().unwrap();
    }
    #[test]
    fn input_preserves_full_u64_and_rejects_lossy_or_noncanonical_ids() {
        let value = serde_json::json!({"kind":"draft", "reference": {
            "service_id": u64::MAX.to_string(), "id":"1", "version":"2"
        }});
        let Query::Draft { reference } = decode_query(arguments(value)).unwrap() else {
            panic!()
        };
        assert_eq!(
            reference,
            DraftRef {
                service_id: u64::MAX,
                id: 1,
                version: 2
            }
        );
        for invalid in [
            serde_json::json!(1),
            serde_json::json!("01"),
            serde_json::json!("18446744073709551616"),
            serde_json::json!("-1"),
        ] {
            let value = serde_json::json!({"kind":"draft", "reference": {"service_id":invalid,"id":"1","version":"1"}});
            assert!(decode_query(arguments(value)).is_err());
        }
        let value = serde_json::json!({"kind":"observations","cursor":{"service_id":"1","next_sequence":"2"},"limit":1});
        assert!(decode_query(arguments(value)).is_ok());
        let value = serde_json::json!({"kind":"observations","cursor":{"service_id":"1","next_sequence":"2"},"limit":"1"});
        assert!(decode_query(arguments(value)).is_err());
    }
    #[test]
    fn nested_unknown_fields_are_rejected_before_native_dispatch() {
        let value = serde_json::json!({"kind":"create_draft", "definition": {
            "graph":{"models":[],"pipelines":[],"routes":[],"surprise":true},
            "pipeline":"example","bindings":[]
        }});
        assert!(
            decode_command(arguments(value))
                .unwrap_err()
                .contains("unknown field")
        );
        let value = serde_json::json!({"kind":"operation", "id":{"service":"1","sequence":"2","grants":true}});
        assert!(
            decode_query(arguments(value))
                .unwrap_err()
                .contains("unknown field")
        );
        let definition: TaskDefinition = serde_json::from_value(serde_json::json!({
            "graph":{"models":[],"pipelines":[],"routes":[]},"pipeline":"example","bindings":[]
        }))
        .unwrap();
        let mut value = serde_json::to_value(Command::CreateDraft { definition }).unwrap();
        value["unexpected"] = Value::Bool(true);
        assert!(decode_command(arguments(value)).is_err());
    }
    #[test]
    fn nullable_u64_keeps_its_declared_null_shape() {
        #[derive(serde::Deserialize, schemars::JsonSchema)]
        struct Maybe {
            id: Option<u64>,
        }
        let native = serde_json::to_value(schemars::schema_for!(Maybe)).unwrap();
        let mut wire = native.clone();
        exact_integer_schema(&mut wire);
        let types = wire
            .pointer("/properties/id/type")
            .unwrap()
            .as_array()
            .unwrap();
        assert!(types.contains(&Value::String("string".into())));
        assert!(types.contains(&Value::String("null".into())));
        let none: Maybe = decode(arguments(serde_json::json!({"id":null})), &native).unwrap();
        assert_eq!(none.id, None);
        let some: Maybe = decode(
            arguments(serde_json::json!({"id":u64::MAX.to_string()})),
            &native,
        )
        .unwrap();
        assert_eq!(some.id, Some(u64::MAX));
    }
    #[test]
    fn output_budget_measures_the_exact_decimal_wire_representation() {
        let value = vec![u64::MAX, 7];
        let encoded = encode(&value).unwrap();
        let size = serde_json::to_vec(&encoded).unwrap().len();
        assert!(fits(&value, size));
        assert!(!fits(&value, size - 1));
        assert!(!fits(&"large".repeat(1024), 32));
    }
    #[test]
    fn output_keeps_full_width_integer_precision_inside_every_container() {
        #[derive(Serialize)]
        struct Counters {
            full: u64,
            page: usize,
            narrow: u32,
            nested: Vec<Option<u64>>,
            bytes: [u8; 2],
        }
        let output = encode(&Counters {
            full: u64::MAX,
            page: 64,
            narrow: 7,
            nested: vec![Some(u64::MAX), None],
            bytes: [1, 2],
        })
        .unwrap();
        assert_eq!(
            output,
            serde_json::json!({"full":"18446744073709551615","page":"64","narrow":7,"nested":["18446744073709551615",null],"bytes":[1,2]})
        );
    }
}
