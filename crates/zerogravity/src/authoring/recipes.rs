//! Explicit cold durable recipe transactions; no model or execution restoration.
use super::{TaskRecipe, capacity, refusal};
use crate::{atomic_file, control::ControlError, service::Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub type StoreId = [u8; 16];
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeRef {
    pub store_id: StoreId,
    pub id: u64,
}
/// Keys are never evicted or reused. Retiring the whole store ends its horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecipeStoreLimits {
    pub max_count: usize,
    pub max_bytes: usize,
}
impl Default for RecipeStoreLimits {
    fn default() -> Self {
        Self {
            max_count: 64,
            max_bytes: 4 * 1024 * 1024,
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipeStoreInfo {
    pub store_id: StoreId,
    pub entries: usize,
    pub bytes: usize,
    pub limits: RecipeStoreLimits,
}
pub(crate) struct RecipeStore {
    path: PathBuf,
    store_id: StoreId,
    limits: RecipeStoreLimits,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    version: u32,
    store_id: StoreId,
    entries: Vec<Entry>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    scope: String,
    key: String,
    recipe: TaskRecipe,
    id: u64,
}
struct Observed {
    file: File,
    bytes: usize,
    state: State,
}
impl RecipeStore {
    pub(crate) fn open(path: PathBuf, limits: RecipeStoreLimits) -> Result<Self> {
        if !cfg!(unix) {
            return Err(refusal(
                501,
                "unsupported_recipe_store",
                "durable recipes require Unix filesystem semantics",
            ));
        }
        if !path.is_absolute()
            || path.file_name().is_none()
            || limits.max_count == 0
            || limits.max_bytes < 256
        {
            return Err(refusal(
                400,
                "invalid_recipe_store",
                "recipe store requires an absolute file path and positive bounded limits",
            ));
        }
        let parent = path.parent().expect("absolute file parent");
        // Resolve an existing parent; never create a directory whose durability is unknown.
        let parent = fs::canonicalize(parent).map_err(io)?;
        let path = parent.join(path.file_name().expect("checked file name"));
        let lock = atomic_file::lock_parent(&parent)?;
        let store_id = match read(&path, limits)? {
            Some(observed) => {
                sync(&observed.file, &lock)?;
                observed.state.store_id
            }
            None => {
                let mut store_id = [0; 16];
                File::open("/dev/urandom")
                    .map_err(io)?
                    .read_exact(&mut store_id)
                    .map_err(io)?;
                if store_id == [0; 16] {
                    return Err(refusal(
                        503,
                        "recipe_identity_unavailable",
                        "recipe store identity could not be initialized",
                    ));
                }
                let state = State {
                    version: 1,
                    store_id,
                    entries: Vec::new(),
                };
                let bytes = encode(&state, limits.max_bytes)?;
                atomic_file::publish(&path, false, &bytes, &lock).map_err(publication)?;
                store_id
            }
        };
        Ok(Self {
            path,
            store_id,
            limits,
        })
    }
    pub(crate) fn save(&self, scope: &str, key: &str, recipe: TaskRecipe) -> Result<RecipeRef> {
        check_key(scope, key)?;
        let lock = atomic_file::lock_parent(self.parent())?;
        let mut observed = self.observe()?;
        // Claim/check the submitted key before semantic validation or any effect.
        if let Some(entry) = observed
            .state
            .entries
            .iter()
            .find(|entry| entry.scope == scope && entry.key == key)
        {
            let same = match (
                encode(&entry.recipe, self.limits.max_bytes),
                encode(&recipe, self.limits.max_bytes),
            ) {
                (Ok(original), Ok(submitted)) => original == submitted,
                _ => false,
            };
            if !same {
                return Err(refusal(
                    409,
                    "command_conflict",
                    "command key already names a different submitted recipe",
                ));
            }
            sync(&observed.file, &lock)?;
            return Ok(RecipeRef {
                store_id: self.store_id,
                id: entry.id,
            });
        }
        recipe.validate()?;
        if observed.state.entries.len() >= self.limits.max_count {
            return Err(capacity());
        }
        let id = u64::try_from(observed.state.entries.len())
            .ok()
            .and_then(|id| id.checked_add(1))
            .ok_or_else(|| refusal(500, "recipe_id_exhausted", "recipe sequence exhausted"))?;
        observed.state.entries.push(Entry {
            scope: scope.into(),
            key: key.into(),
            recipe,
            id,
        });
        let bytes = encode(&observed.state, self.limits.max_bytes)?;
        atomic_file::publish(&self.path, true, &bytes, &lock).map_err(publication)?;
        Ok(RecipeRef {
            store_id: self.store_id,
            id,
        })
    }
    pub(crate) fn get(&self, reference: RecipeRef) -> Result<TaskRecipe> {
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        if reference.store_id != self.store_id {
            return Err(refusal(
                409,
                "wrong_recipe_store",
                "recipe belongs to another durable store",
            ));
        }
        let entry = observed
            .state
            .entries
            .iter()
            .find(|entry| entry.id == reference.id)
            .ok_or_else(missing)?;
        sync(&observed.file, &lock)?;
        Ok(entry.recipe.clone())
    }
    pub(crate) fn lookup(&self, scope: &str, key: &str) -> Result<RecipeRef> {
        check_key(scope, key)?;
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        let entry = observed
            .state
            .entries
            .iter()
            .find(|entry| entry.scope == scope && entry.key == key)
            .ok_or_else(missing)?;
        sync(&observed.file, &lock)?;
        Ok(RecipeRef {
            store_id: self.store_id,
            id: entry.id,
        })
    }
    pub(crate) fn list(&self) -> Result<Vec<RecipeRef>> {
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        sync(&observed.file, &lock)?;
        Ok(observed
            .state
            .entries
            .iter()
            .map(|entry| RecipeRef {
                store_id: self.store_id,
                id: entry.id,
            })
            .collect())
    }
    pub(crate) fn info(&self) -> Result<RecipeStoreInfo> {
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        sync(&observed.file, &lock)?;
        Ok(RecipeStoreInfo {
            store_id: self.store_id,
            entries: observed.state.entries.len(),
            bytes: observed.bytes,
            limits: self.limits,
        })
    }
    fn parent(&self) -> &Path {
        self.path.parent().expect("checked absolute path")
    }
    fn observe(&self) -> Result<Observed> {
        let observed = read(&self.path, self.limits)?.ok_or_else(|| {
            refusal(
                410,
                "recipe_store_unavailable",
                "recipe store disappeared; it will not be recreated",
            )
        })?;
        if observed.state.store_id != self.store_id {
            return Err(refusal(
                409,
                "recipe_store_changed",
                "durable store identity changed; reopen explicitly",
            ));
        }
        Ok(observed)
    }
}
fn read(path: &Path, limits: RecipeStoreLimits) -> Result<Option<Observed>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() => {}
        Ok(_) => return Err(corrupt()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(io(error)),
    }
    let mut file = File::open(path).map_err(io)?;
    let metadata = file.metadata().map_err(io)?;
    if !metadata.is_file() || metadata.len() > limits.max_bytes as u64 {
        return Err(corrupt());
    }
    let mut bytes = Vec::new();
    Read::by_ref(&mut file)
        .take((limits.max_bytes as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() > limits.max_bytes {
        return Err(corrupt());
    }
    let state: State = serde_json::from_slice(&bytes).map_err(|_| corrupt())?;
    if state.version != 1 || state.store_id == [0; 16] || state.entries.len() > limits.max_count {
        return Err(corrupt());
    }
    let mut keys = BTreeSet::new();
    for (index, entry) in state.entries.iter().enumerate() {
        if entry.id != index as u64 + 1
            || check_key(&entry.scope, &entry.key).is_err()
            || !keys.insert((&entry.scope, &entry.key))
            || entry.recipe.validate().is_err()
        {
            return Err(corrupt());
        }
    }
    Ok(Some(Observed {
        file,
        bytes: bytes.len(),
        state,
    }))
}
fn check_key(scope: &str, key: &str) -> Result<()> {
    if scope.is_empty()
        || scope.len() > 128
        || key.is_empty()
        || key.len() > 256
        || scope.chars().chain(key.chars()).any(char::is_control)
    {
        return Err(refusal(
            400,
            "invalid_command_key",
            "command scope and key must be bounded nonempty text",
        ));
    }
    Ok(())
}
fn io(error: std::io::Error) -> ControlError {
    crate::Error::Io(error).into()
}
fn sync(file: &File, parent: &File) -> Result<()> {
    file.sync_all()
        .map_err(|error| unknown(crate::Error::Io(error)))?;
    atomic_file::sync_parent(parent).map_err(unknown)
}
fn publication(error: atomic_file::PublicationError) -> ControlError {
    match error {
        atomic_file::PublicationError::Before(error) => error.into(),
        atomic_file::PublicationError::Unknown(error) => unknown(error),
    }
}
fn unknown(error: crate::Error) -> ControlError {
    let mut failure =
        crate::runtime::text::ServiceError::from_core(503, "recipe_publication_unknown", error);
    failure.message =
        "recipe publication may be committed; reconcile the original command key".into();
    failure.into()
}
fn corrupt() -> ControlError {
    refusal(
        409,
        "invalid_recipe_store",
        "recipe store is incompatible, corrupt, nonregular or exceeds its limits",
    )
}
fn missing() -> ControlError {
    refusal(404, "recipe_not_found", "durable recipe is unknown")
}
fn encode(value: &impl Serialize, limit: usize) -> Result<Vec<u8>> {
    struct Bounded {
        bytes: Vec<u8>,
        limit: usize,
    }
    impl Write for Bounded {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.len() > self.limit.saturating_sub(self.bytes.len()) {
                return Err(std::io::Error::other("recipe store exceeds limit"));
            }
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut output = Bounded {
        bytes: Vec::new(),
        limit,
    };
    serde_json::to_writer(&mut output, value).map_err(|_| capacity())?;
    Ok(output.bytes)
}
#[cfg(test)]
mod tests;
