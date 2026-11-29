//! Named profiles in the trusted host namespace; original Settings owns effects.
use super::*;
use crate::client::{ConfigurationSnapshot, ConfigurationTarget};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProfilePage {
    pub entries: Vec<String>,
    pub active: String,
    pub next: Option<String>,
}

impl AdapterClient {
    /// A portable file never grants authority to neighboring named profiles.
    pub(super) fn profile_namespace(&self) -> Result<PathBuf> {
        let target = self.configuration_target()?;
        let name = target.profile_name().ok_or_else(|| {
            self.invalid_management("host has not configured a named profile namespace")
        })?;
        let parent = target.path().parent();
        let root = if name == "default" {
            parent
        } else {
            parent.and_then(|parent| parent.parent())
        }
        .ok_or_else(|| self.invalid_management("host profile namespace is invalid"))?;
        let mut rebuilt = ConfigurationTarget::profile_in(root, name)
            .map_err(|error| self.error(error.into(), None))?;
        if !target.allow_missing() {
            rebuilt = rebuilt.require_existing();
        }
        if rebuilt != target {
            return Err(self.invalid_management("host profile namespace does not match its target"));
        }
        Ok(root.to_owned())
    }

    pub(super) fn profile_inventory_available(&self) -> bool {
        self.grants.observe && self.grants.manage_settings && self.profile_namespace().is_ok()
    }

    fn profile_target(&self, name: &str) -> Result<ConfigurationTarget> {
        crate::run::config::validate_profile_name(name)
            .map_err(|error| self.error(error.into(), None))?;
        let root = self.profile_namespace()?;
        let active = self.configuration_target()?;
        if active.profile_name() == Some(name) {
            return Ok(active);
        }
        ConfigurationTarget::profile_in(&root, name).map_err(|error| self.error(error.into(), None))
    }

    pub(super) fn profile_inventory(
        &self,
        after: Option<String>,
        limit: usize,
    ) -> Result<ProfilePage> {
        self.require(self.grants.manage_settings)?;
        if !(1..=MAX_MANAGEMENT_PAGE).contains(&limit) {
            return Err(self.invalid_management("profile page limit must be between 1 and 64"));
        }
        if let Some(after) = &after {
            crate::run::config::validate_profile_name(after)
                .map_err(|error| self.error(error.into(), None))?;
        }
        let root = self.profile_namespace()?;
        self.client
            .shared
            .require_open()
            .map_err(|error| self.error(error, None))?;
        // Keep the original whole-directory bound and synthetic default observation.
        let mut names = crate::configuration::profiles(&root)
            .map_err(|error| self.error(error.into(), None))?;
        names.sort_unstable();
        let mut names = names.into_iter().filter(|name| {
            after
                .as_ref()
                .is_none_or(|after| name.as_str() > after.as_str())
        });
        let entries: Vec<_> = names.by_ref().take(limit).collect();
        let next = names.next().and_then(|_| entries.last().cloned());
        let active = self
            .configuration_target()?
            .profile_name()
            .expect("proven named namespace")
            .to_owned();
        self.bounded_management(ProfilePage {
            entries,
            active,
            next,
        })
    }

    fn observed_profile(&self, id: OperationId) -> Result<ConfigurationSnapshot> {
        // Registry lookup checks the original Service identity before payload access.
        let operation = self
            .client
            .operations()
            .get(id)
            .map_err(|error| self.error(error, Some(id)))?;
        if operation.kind != OperationKind::Settings {
            return Err(self.invalid_management("profile actions require a Settings operation"));
        }
        let value = match operation.state {
            OperationState::Completed(value) => value,
            _ => {
                return Err(self.invalid_management(
                    "profile actions require a retained successful configuration observation",
                ));
            }
        };
        let snapshot = match value.as_ref() {
            Ok(RetainedValue::Settings(snapshot)) => snapshot,
            Ok(_) => {
                return Err(self.invalid_management(
                    "profile actions require an observed configuration snapshot",
                ));
            }
            Err(error) => return Err(self.error(ControlError::Shared(error.clone()), Some(id))),
        };
        let name = snapshot.target().profile_name().ok_or_else(|| {
            self.invalid_management("portable configuration observations are not named profiles")
        })?;
        if snapshot.target() != &self.profile_target(name)? {
            return Err(self.invalid_management(
                "configuration observation belongs to another profile namespace or target policy",
            ));
        }
        Ok(snapshot.as_ref().clone())
    }

    pub(super) fn profile_command(&self, command: ManagementCommand) -> Result<CommandResult> {
        self.require(self.grants.manage_settings)?;
        match command {
            ManagementCommand::ReadProfile { name } => {
                self.accept_task_operation(self.client.settings(self.profile_target(&name)?).read())
            }
            ManagementCommand::CreateProfile { name } => self.accept_task_operation(
                self.client
                    .settings(self.profile_target(&name)?)
                    .create_profile(),
            ),
            ManagementCommand::CopyProfile { observed, name } => {
                let snapshot = self.observed_profile(observed)?;
                self.accept_task_operation(
                    self.client
                        .settings(self.profile_target(&name)?)
                        .copy_profile(snapshot),
                )
            }
            ManagementCommand::ValidateProfile { observed } => {
                let snapshot = self.observed_profile(observed)?;
                self.accept_task_operation(
                    self.client
                        .settings(snapshot.target().clone())
                        .validate(snapshot),
                )
            }
            ManagementCommand::UpdateProfile { observed, change } => {
                let snapshot = self.observed_profile(observed)?;
                self.update_configuration(snapshot.target().clone(), &snapshot, change)
            }
            ManagementCommand::RemoveProfile { observed } => {
                let snapshot = self.observed_profile(observed)?;
                self.accept_task_operation(
                    self.client
                        .settings(snapshot.target().clone())
                        .remove_profile(snapshot, self.configuration_target()?),
                )
            }
            _ => unreachable!("profile command dispatch"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn root() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "zg-adapter-profiles-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed),
        ))
    }
    fn grants() -> Grants {
        Grants {
            observe: true,
            manage_settings: true,
            ..Default::default()
        }
    }
    fn adapter(client: &Client, target: ConfigurationTarget, grants: Grants) -> AdapterClient {
        client
            .restricted(grants)
            .with_management(ManagementContext {
                configuration: Some(target),
                cache_root: None,
            })
    }
    fn accepted(adapter: &AdapterClient, command: ManagementCommand) -> OperationId {
        let CommandResult::Accepted(id) = adapter.command(Command::Management { command }).unwrap()
        else {
            panic!("original Settings operation")
        };
        id
    }
    fn terminal(adapter: &AdapterClient, id: OperationId) -> TaskOperationState {
        for _ in 0..1000 {
            let QueryResult::Operation(operation) = adapter.query(Query::Operation { id }).unwrap()
            else {
                panic!("operation")
            };
            match operation.state {
                TaskOperationState::Queued | TaskOperationState::Running => {
                    std::thread::sleep(std::time::Duration::from_millis(2))
                }
                state => return state,
            }
        }
        panic!("Settings operation did not complete")
    }
    fn page(adapter: &AdapterClient, after: Option<&str>, limit: usize) -> ProfilePage {
        let QueryResult::ProfileInventory(page) = adapter
            .query(Query::ProfileInventory {
                after: after.map(Into::into),
                limit,
            })
            .unwrap()
        else {
            panic!("profile inventory")
        };
        page
    }
    fn capabilities(adapter: &AdapterClient) -> Capabilities {
        let QueryResult::Capabilities(caps) = adapter.query(Query::Capabilities).unwrap() else {
            panic!("capabilities")
        };
        caps
    }

    #[test]
    fn profile_inventory_requires_named_context_and_original_grants_before_io() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let root = root();
        let target = ConfigurationTarget::profile_in(&root, "default").unwrap();
        for denied in [
            Grants::default(),
            Grants {
                observe: true,
                ..Default::default()
            },
            Grants {
                manage_settings: true,
                ..Default::default()
            },
        ] {
            let adapter = adapter(&client, target.clone(), denied);
            assert!(!capabilities(&adapter).profile_inventory);
            assert_eq!(
                adapter
                    .query(Query::ProfileInventory {
                        after: None,
                        limit: 1
                    })
                    .unwrap_err()
                    .status,
                403
            );
        }
        let missing = client.restricted(grants());
        let portable = adapter(
            &client,
            ConfigurationTarget::new(target.path().to_owned(), true).unwrap(),
            grants(),
        );
        for adapter in [&missing, &portable] {
            let caps = capabilities(adapter);
            assert!(!caps.profile_inventory);
            for kind in [
                "read_profile",
                "create_profile",
                "copy_profile",
                "validate_profile",
                "update_profile",
                "remove_profile",
            ] {
                assert!(
                    !caps
                        .management_commands
                        .iter()
                        .any(|command| command == kind)
                );
            }
            assert!(
                adapter
                    .query(Query::ProfileInventory {
                        after: None,
                        limit: 1
                    })
                    .is_err()
            );
            assert!(
                adapter
                    .command(Command::Management {
                        command: ManagementCommand::CreateProfile {
                            name: "unused".into()
                        },
                    })
                    .is_err()
            );
        }
        let adapter = adapter(&client, target, grants());
        assert!(capabilities(&adapter).profile_inventory);
        for (after, limit) in [(None, 0), (None, 65), (Some("../bad"), 1)] {
            assert!(
                adapter
                    .query(Query::ProfileInventory {
                        after: after.map(Into::into),
                        limit,
                    })
                    .is_err()
            );
        }
        let empty = page(&adapter, None, 64);
        assert_eq!(empty.entries, ["default"]);
        assert_eq!(empty.active, "default");
        assert!(empty.next.is_none());
        assert!(!root.exists());
        assert!(
            client
                .operations()
                .list(None, 64)
                .unwrap()
                .entries
                .is_empty()
        );
        assert_eq!(client.runtime().status().loaded_models, 0);
        std::fs::create_dir_all(root.join("profiles")).unwrap();
        for name in ["aardvark", "zebra"] {
            std::fs::write(
                root.join("profiles").join(format!("{name}.yaml")),
                "invalid",
            )
            .unwrap();
        }
        std::fs::write(root.join("profiles/Upper.yaml"), "ignored").unwrap();
        let first = page(&adapter, None, 1);
        assert_eq!(first.entries, ["aardvark"]);
        assert_eq!(first.next.as_deref(), Some("aardvark"));
        let second = page(&adapter, first.next.as_deref(), 1);
        assert_eq!(second.entries, ["default"]);
        let third = page(&adapter, second.next.as_deref(), 1);
        assert_eq!(third.entries, ["zebra"]);
        assert!(third.next.is_none());
        service.shutdown_blocking().unwrap();
        assert!(
            adapter
                .query(Query::ProfileInventory {
                    after: None,
                    limit: 1
                })
                .is_err()
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn profile_operations_reuse_exact_snapshots_conflicts_and_fixed_active_protection() {
        let service = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let root = root();
        std::fs::create_dir_all(&root).unwrap();
        let target = ConfigurationTarget::profile_in(&root, "default").unwrap();
        std::fs::write(target.path(), format!(
            "{}model:\n  - id: main\n    target: qwen3.5-0.8b\n    source: ./weights.gguf\nrun:\n  entrypoint: {{model: main}}\n",
            crate::configuration::INITIAL
        )).unwrap();
        let adapter = adapter(&client, target.clone(), grants());
        let observed = accepted(
            &adapter,
            ManagementCommand::ReadProfile {
                name: "default".into(),
            },
        );
        assert!(matches!(
            terminal(&adapter, observed),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings {
                exists: true,
                contents: None
            })
        ));
        let copied = accepted(
            &adapter,
            ManagementCommand::CopyProfile {
                observed,
                name: "copied".into(),
            },
        );
        assert!(matches!(
            terminal(&adapter, copied),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings {
                exists: true,
                ..
            })
        ));
        let OperationState::Completed(value) = client.operations().get(copied).unwrap().state
        else {
            panic!("retained original snapshot")
        };
        let Ok(RetainedValue::Settings(snapshot)) = value.as_ref() else {
            panic!("native Settings payload")
        };
        assert_eq!(
            PathBuf::from(
                snapshot.document().unwrap().model[0]
                    .source
                    .as_ref()
                    .unwrap()
            ),
            root.join("./weights.gguf")
        );
        let private = self::adapter(
            &client,
            target.clone(),
            Grants {
                private_details: true,
                ..grants()
            },
        );
        assert!(matches!(
            terminal(&private, copied),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings {
                contents: Some(_),
                ..
            })
        ));
        let before = std::fs::read(snapshot.path()).unwrap();
        let duplicate = accepted(
            &adapter,
            ManagementCommand::CreateProfile {
                name: "copied".into(),
            },
        );
        assert!(matches!(
            terminal(&adapter, duplicate),
            TaskOperationState::Failed(_)
        ));
        assert_eq!(std::fs::read(snapshot.path()).unwrap(), before);
        let updated = accepted(
            &adapter,
            ManagementCommand::UpdateProfile {
                observed: copied,
                change: SettingsChange::Set {
                    path: "ui.theme".into(),
                    yaml: "dark".into(),
                },
            },
        );
        assert!(matches!(
            terminal(&adapter, updated),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings { .. })
        ));
        for command in [
            ManagementCommand::UpdateProfile {
                observed: copied,
                change: SettingsChange::Set {
                    path: "ui.theme".into(),
                    yaml: "light".into(),
                },
            },
            ManagementCommand::ValidateProfile { observed: copied },
            ManagementCommand::CopyProfile {
                observed: copied,
                name: "stale".into(),
            },
            ManagementCommand::RemoveProfile { observed: copied },
        ] {
            let id = accepted(&adapter, command);
            assert!(matches!(
                terminal(&adapter, id),
                TaskOperationState::Failed(_)
            ));
        }
        assert!(!root.join("profiles/stale.yaml").exists());
        let id = accepted(&adapter, ManagementCommand::RemoveProfile { observed });
        assert!(matches!(
            terminal(&adapter, id),
            TaskOperationState::Failed(_)
        ));
        let active_target = ConfigurationTarget::profile_in(&root, "copied").unwrap();
        let active = self::adapter(&client, active_target.clone(), grants());
        assert_eq!(page(&active, None, 64).active, "copied");
        let id = accepted(
            &active,
            ManagementCommand::RemoveProfile { observed: updated },
        );
        assert!(matches!(
            terminal(&active, id),
            TaskOperationState::Failed(_)
        ));
        assert!(active_target.path().exists());
        assert_eq!(client.runtime().status().loaded_models, 0);
        drop(adapter);
        let reconnected = self::adapter(&client, target, grants());
        let validated = accepted(
            &reconnected,
            ManagementCommand::ValidateProfile { observed: updated },
        );
        assert!(matches!(
            terminal(&reconnected, validated),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings { .. })
        ));
        assert!(matches!(
            reconnected
                .command(Command::CancelOperation { id: validated })
                .unwrap(),
            CommandResult::Cancellation(Cancellation::AlreadyFinished)
        ));
        let removed = accepted(
            &reconnected,
            ManagementCommand::RemoveProfile { observed: updated },
        );
        assert!(matches!(
            terminal(&reconnected, removed),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Done)
        ));
        service.shutdown_blocking().unwrap();
        assert!(matches!(
            terminal(&reconnected, validated),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Settings { .. })
        ));
        assert!(matches!(
            terminal(&reconnected, removed),
            TaskOperationState::ManagementSucceeded(ManagementOutcome::Done)
        ));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn profile_observations_refuse_foreign_portable_namespace_kind_and_target_policy() {
        let service = crate::Service::embedded_blocking().unwrap();
        let foreign = crate::Service::embedded_blocking().unwrap();
        let client = service.client();
        let root = root();
        let target = ConfigurationTarget::profile_in(&root, "default").unwrap();
        let adapter = adapter(&client, target.clone().require_existing(), grants());
        let native = client.settings(target.clone()).read();
        let permissive = native.id().unwrap();
        native.wait().unwrap();
        let portable = client
            .settings(ConfigurationTarget::new(target.path().to_owned(), true).unwrap())
            .read();
        let portable_id = portable.id().unwrap();
        portable.wait().unwrap();
        let other = client
            .settings(ConfigurationTarget::profile_in(&root.join("another"), "default").unwrap())
            .read();
        let other_id = other.id().unwrap();
        other.wait().unwrap();
        let sources = client.sources(target.clone()).list();
        let source_id = sources.id().unwrap();
        sources.wait().unwrap();
        let foreign_operation = foreign.client().settings(target).read();
        let foreign_id = foreign_operation.id().unwrap();
        foreign_operation.wait().unwrap();
        let before = client.operations().list(None, 64).unwrap().entries.len();
        for observed in [permissive, portable_id, other_id, source_id, foreign_id] {
            assert!(
                adapter
                    .command(Command::Management {
                        command: ManagementCommand::ValidateProfile { observed },
                    })
                    .is_err()
            );
            assert_eq!(
                client.operations().list(None, 64).unwrap().entries.len(),
                before
            );
        }
        let missing = accepted(
            &adapter,
            ManagementCommand::ReadProfile {
                name: "default".into(),
            },
        );
        assert!(matches!(
            terminal(&adapter, missing),
            TaskOperationState::Failed(_)
        ));
        assert!(!root.exists());
        service.shutdown_blocking().unwrap();
        foreign.shutdown_blocking().unwrap();
    }

    #[test]
    fn profile_updates_preserve_hidden_roots_and_original_retention_expiry() {
        let service = crate::Service::builder()
            .operation_retention(crate::service::OperationRetention {
                max_count: 2,
                ..Default::default()
            })
            .build_blocking()
            .unwrap();
        let client = service.client();
        let root = root();
        std::fs::create_dir_all(&root).unwrap();
        let target = ConfigurationTarget::profile_in(&root, "default").unwrap();
        std::fs::write(target.path(), crate::configuration::INITIAL).unwrap();
        let local = crate::discovery::Source {
            name: "hidden".into(),
            kind: crate::discovery::Kind::Local,
            scope: Some(root.join("secret").to_string_lossy().into()),
            enabled: true,
        };
        crate::discovery::replace(
            &crate::configuration::ConfigFile::open(target.path().to_owned()).unwrap(),
            std::slice::from_ref(&local),
        )
        .unwrap();
        let adapter = adapter(&client, target.clone(), grants());
        let observed = accepted(
            &adapter,
            ManagementCommand::ReadProfile {
                name: "default".into(),
            },
        );
        terminal(&adapter, observed);
        let forbidden = crate::discovery::Source {
            scope: Some(root.join("ungranted").to_string_lossy().into()),
            ..local.clone()
        };
        let before = std::fs::read(target.path()).unwrap();
        let denied = adapter
            .command(Command::Management {
                command: ManagementCommand::UpdateProfile {
                    observed,
                    change: SettingsChange::Set {
                        path: "sources".into(),
                        yaml: serde_yaml::to_string(&[forbidden]).unwrap(),
                    },
                },
            })
            .unwrap_err();
        assert_eq!(denied.code.as_ref(), "local_source_root_denied");
        assert_eq!(client.operations().list(None, 2).unwrap().entries.len(), 1);
        assert_eq!(std::fs::read(target.path()).unwrap(), before);
        let updated = accepted(
            &adapter,
            ManagementCommand::UpdateProfile {
                observed,
                change: SettingsChange::Set {
                    path: "ui.theme".into(),
                    yaml: "dark".into(),
                },
            },
        );
        terminal(&adapter, updated);
        let document = ConfigurationSnapshot::read(target)
            .unwrap()
            .document()
            .unwrap();
        assert_eq!(crate::discovery::sources(&document)[0].scope, local.scope);
        let created = accepted(
            &adapter,
            ManagementCommand::CreateProfile { name: "new".into() },
        );
        terminal(&adapter, created);
        let error = adapter
            .command(Command::Management {
                command: ManagementCommand::ValidateProfile { observed },
            })
            .unwrap_err();
        assert_eq!(error.code.as_ref(), "operation_expired");
        assert_eq!(client.operations().list(None, 2).unwrap().entries.len(), 2);
        service.shutdown_blocking().unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }
}
