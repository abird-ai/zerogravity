//! Bounded durable recipes and preparation journals; no execution restoration.
use super::{MappingRecipe, ModelRecipe, RevisionRef, TaskRecipe, capacity, refusal};
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
use crate::service::{PreparationRef, PreparationState, preparations::PreparationRecord};
use crate::{
    atomic_file,
    control::ControlError,
    service::{
        ActivationFailure, ActivationIntent, ActivationRef, ActivationState, OperationId, Result,
        activations::ActivationRecord,
    },
};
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RecipeRef {
    pub store_id: StoreId,
    pub id: u64,
}
/// Keys are never evicted or reused. Retiring the whole store ends its horizon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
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
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RecipeStoreInfo {
    pub store_id: StoreId,
    pub entries: usize,
    pub bytes: usize,
    pub limits: RecipeStoreLimits,
}
/// Portable immutable data, without a source issuer or live execution owner.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "value",
    rename_all = "snake_case",
    deny_unknown_fields
)]
#[allow(clippy::large_enum_variant)] // Cold bounded records retain the existing task schema.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum StoredRecipe {
    Task(TaskRecipe),
    Model(ModelRecipe),
    Mapping(MappingRecipe),
}
impl StoredRecipe {
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::Task(recipe) => recipe.validate().map(|_| ()),
            Self::Model(recipe) => recipe.validate(),
            Self::Mapping(recipe) => recipe.validate(),
        }
    }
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
    preparations: Vec<PreparationEntry>,
    activations: Vec<ActivationEntry>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ActivationEntry {
    scope: String,
    key: String,
    record: ActivationRecord,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StateV3 {
    version: u32,
    store_id: StoreId,
    entries: Vec<Entry>,
    preparations: Vec<PreparationEntry>,
}
const ACTIVATION_RESERVE: usize = 4096;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StateV2 {
    version: u32,
    store_id: StoreId,
    entries: Vec<Entry>,
}
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PreparationEntry {
    scope: String,
    key: String,
    record: PreparationRecord,
}
// Empty journals remain readable without the native preparation capability.
#[cfg(not(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
)))]
#[derive(Serialize, Deserialize)]
enum PreparationEntry {}
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
const PREPARATION_RESERVE: usize = 4096;
impl State {
    fn count(&self) -> usize {
        self.entries
            .len()
            .saturating_add(self.preparations.len())
            .saturating_add(self.activations.len())
    }
    fn preparation_key(&self, scope: &str, key: &str) -> bool {
        #[cfg(all(
            feature = "cpu",
            feature = "cache",
            any(target_os = "linux", target_os = "macos")
        ))]
        {
            self.preparations
                .iter()
                .any(|entry| entry.scope == scope && entry.key == key)
        }
        #[cfg(not(all(
            feature = "cpu",
            feature = "cache",
            any(target_os = "linux", target_os = "macos")
        )))]
        {
            let _ = (scope, key);
            false
        }
    }
    fn activation_key(&self, scope: &str, key: &str) -> bool {
        self.activations
            .iter()
            .any(|entry| entry.scope == scope && entry.key == key)
    }
    fn reserved_bytes(&self) -> usize {
        let activations = self
            .activations
            .iter()
            .filter(|entry| {
                matches!(
                    entry.record.state,
                    ActivationState::Accepted | ActivationState::Started
                )
            })
            .count()
            .saturating_mul(ACTIVATION_RESERVE);
        activations.saturating_add(self.preparation_reserved_bytes())
    }
    fn preparation_reserved_bytes(&self) -> usize {
        #[cfg(all(
            feature = "cpu",
            feature = "cache",
            any(target_os = "linux", target_os = "macos")
        ))]
        {
            self.preparations
                .iter()
                .filter(|entry| {
                    matches!(
                        entry.record.state,
                        PreparationState::Accepted | PreparationState::Started
                    )
                })
                .count()
                .saturating_mul(PREPARATION_RESERVE)
        }
        #[cfg(not(all(
            feature = "cpu",
            feature = "cache",
            any(target_os = "linux", target_os = "macos")
        )))]
        {
            0
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    scope: String,
    key: String,
    recipe: StoredRecipe,
    id: u64,
    // Original command intent only; never used as a fresh native binding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    submitted: Option<RevisionRef>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StateV1 {
    version: u32,
    store_id: StoreId,
    entries: Vec<EntryV1>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EntryV1 {
    scope: String,
    key: String,
    recipe: TaskRecipe,
    id: u64,
}
enum Intent<'a> {
    Task(&'a TaskRecipe),
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    Model(RevisionRef),
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    Mapping(RevisionRef),
}
impl Intent<'_> {
    fn matches(&self, entry: &Entry, limit: usize) -> bool {
        match (self, &entry.recipe, entry.submitted) {
            (Self::Task(submitted), StoredRecipe::Task(original), None) => {
                match (encode(original, limit), encode(submitted, limit)) {
                    (Ok(original), Ok(submitted)) => original == submitted,
                    _ => false,
                }
            }
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            (Self::Model(submitted), StoredRecipe::Model(_), Some(original))
            | (Self::Mapping(submitted), StoredRecipe::Mapping(_), Some(original)) => {
                *submitted == original
            }
            _ => false,
        }
    }
    fn reference(&self) -> Option<RevisionRef> {
        match self {
            Self::Task(_) => None,
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            Self::Model(reference) | Self::Mapping(reference) => Some(*reference),
        }
    }
}
impl Entry {
    fn validate(&self) -> Result<()> {
        self.recipe.validate()?;
        // Portable decoding does not expand the local journal's supported kinds.
        // Without native model/mapping authoring, even valid stored records refuse.
        let valid = match (&self.recipe, self.submitted) {
            (StoredRecipe::Task(_), None) => true,
            #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
            (StoredRecipe::Model(_) | StoredRecipe::Mapping(_), Some(reference)) => {
                reference.service_id != 0 && reference.id != 0
            }
            _ => false,
        };
        if valid { Ok(()) } else { Err(corrupt()) }
    }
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
                    version: 4,
                    store_id,
                    entries: Vec::new(),
                    preparations: Vec::new(),
                    activations: Vec::new(),
                };
                let bytes = encode_state(&state, limits.max_bytes)?;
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
        self.save_with(scope, key, Intent::Task(&recipe), || {
            Ok(StoredRecipe::Task(recipe.clone()))
        })
    }
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    pub(crate) fn save_model(
        &self,
        scope: &str,
        key: &str,
        reference: RevisionRef,
        resolve: impl FnOnce() -> Result<ModelRecipe>,
    ) -> Result<RecipeRef> {
        self.save_with(scope, key, Intent::Model(reference), || {
            resolve().map(StoredRecipe::Model)
        })
    }
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    pub(crate) fn save_mapping(
        &self,
        scope: &str,
        key: &str,
        reference: RevisionRef,
        resolve: impl FnOnce() -> Result<MappingRecipe>,
    ) -> Result<RecipeRef> {
        self.save_with(scope, key, Intent::Mapping(reference), || {
            resolve().map(StoredRecipe::Mapping)
        })
    }
    fn save_with(
        &self,
        scope: &str,
        key: &str,
        intent: Intent<'_>,
        resolve: impl FnOnce() -> Result<StoredRecipe>,
    ) -> Result<RecipeRef> {
        check_key(scope, key)?;
        let lock = atomic_file::lock_parent(self.parent())?;
        let mut observed = self.observe()?;
        // Compare submitted intent before resolving native references or any effect.
        if let Some(entry) = observed
            .state
            .entries
            .iter()
            .find(|entry| entry.scope == scope && entry.key == key)
        {
            if !intent.matches(entry, self.limits.max_bytes) {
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
        if observed.state.preparation_key(scope, key) || observed.state.activation_key(scope, key) {
            return Err(command_conflict());
        }
        if observed.state.count() >= self.limits.max_count {
            return Err(capacity());
        }
        let id = u64::try_from(observed.state.entries.len())
            .ok()
            .and_then(|id| id.checked_add(1))
            .ok_or_else(|| refusal(500, "recipe_id_exhausted", "recipe sequence exhausted"))?;
        let entry = Entry {
            scope: scope.into(),
            key: key.into(),
            recipe: resolve()?,
            id,
            submitted: intent.reference(),
        };
        entry.validate()?;
        observed.state.entries.push(entry);
        let bytes = encode_state(&observed.state, self.limits.max_bytes)?;
        atomic_file::publish(&self.path, true, &bytes, &lock).map_err(publication)?;
        Ok(RecipeRef {
            store_id: self.store_id,
            id,
        })
    }
    pub(crate) fn get(&self, reference: RecipeRef) -> Result<TaskRecipe> {
        match self.get_record(reference)? {
            StoredRecipe::Task(recipe) => Ok(recipe),
            _ => Err(wrong_kind()),
        }
    }
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    pub(crate) fn get_model(&self, reference: RecipeRef) -> Result<ModelRecipe> {
        match self.get_record(reference)? {
            StoredRecipe::Model(recipe) => Ok(recipe),
            _ => Err(wrong_kind()),
        }
    }
    #[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
    pub(crate) fn get_mapping(&self, reference: RecipeRef) -> Result<MappingRecipe> {
        match self.get_record(reference)? {
            StoredRecipe::Mapping(recipe) => Ok(recipe),
            _ => Err(wrong_kind()),
        }
    }
    pub(crate) fn get_record(&self, reference: RecipeRef) -> Result<StoredRecipe> {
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
            entries: observed.state.count(),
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
impl RecipeStore {
    pub(crate) fn accept_activation<N>(
        &self,
        scope: &str,
        key: &str,
        intent: ActivationIntent,
        resolve: impl FnOnce() -> Result<(OperationId, N)>,
    ) -> Result<(ActivationRecord, Option<N>)> {
        check_key(scope, key)?;
        let lock = atomic_file::lock_parent(self.parent())?;
        let mut observed = self.observe()?;
        if let Some(entry) = observed
            .state
            .activations
            .iter()
            .find(|entry| entry.scope == scope && entry.key == key)
        {
            if entry.record.intent != intent {
                return Err(command_conflict());
            }
            activation_sync(&observed.file, &lock)?;
            return Ok((entry.record.clone(), None));
        }
        if observed.state.preparation_key(scope, key)
            || observed
                .state
                .entries
                .iter()
                .any(|entry| entry.scope == scope && entry.key == key)
        {
            return Err(command_conflict());
        }
        if observed.state.count() >= self.limits.max_count {
            return Err(capacity());
        }
        intent.validate()?;
        let id = u64::try_from(observed.state.activations.len())
            .ok()
            .and_then(|id| id.checked_add(1))
            .ok_or_else(|| {
                refusal(
                    500,
                    "activation_id_exhausted",
                    "activation sequence exhausted",
                )
            })?;
        let (operation, native) = resolve()?;
        let record = ActivationRecord {
            reference: ActivationRef {
                store_id: self.store_id,
                id,
            },
            operation,
            intent,
            state: ActivationState::Accepted,
        };
        record.validate()?;
        observed.state.activations.push(ActivationEntry {
            scope: scope.into(),
            key: key.into(),
            record: record.clone(),
        });
        let bytes = encode_state(&observed.state, self.limits.max_bytes)?;
        atomic_file::publish(&self.path, true, &bytes, &lock).map_err(activation_publication)?;
        Ok((record, Some(native)))
    }
    pub(crate) fn activation_get(&self, reference: ActivationRef) -> Result<ActivationRecord> {
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        let index = self.activation_index(&observed.state, reference)?;
        activation_sync(&observed.file, &lock)?;
        Ok(observed.state.activations[index].record.clone())
    }
    pub(crate) fn activation_lookup(&self, scope: &str, key: &str) -> Result<ActivationRecord> {
        check_key(scope, key)?;
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        let entry = observed
            .state
            .activations
            .iter()
            .find(|entry| entry.scope == scope && entry.key == key)
            .ok_or_else(activation_missing)?;
        activation_sync(&observed.file, &lock)?;
        Ok(entry.record.clone())
    }
    pub(crate) fn activations(&self) -> Result<Vec<ActivationRecord>> {
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        activation_sync(&observed.file, &lock)?;
        Ok(observed
            .state
            .activations
            .into_iter()
            .map(|entry| entry.record)
            .collect())
    }
    /// The synced Started CAS is the sole permission to mutate the live binding.
    pub(crate) fn start_activation(
        &self,
        reference: ActivationRef,
        operation: OperationId,
    ) -> Result<bool> {
        let record = self.update_activation(reference, |record| {
            if record.operation != operation {
                return Err(activation_conflict());
            }
            match record.state {
                ActivationState::Accepted => {
                    record.state = ActivationState::Started;
                    Ok(true)
                }
                ActivationState::Interrupted => Ok(false),
                _ => Err(activation_conflict()),
            }
        })?;
        Ok(matches!(record.state, ActivationState::Started))
    }
    pub(crate) fn finish_activation(
        &self,
        reference: ActivationRef,
        operation: OperationId,
        state: ActivationState,
    ) -> Result<ActivationRecord> {
        if !matches!(
            state,
            ActivationState::Published(_) | ActivationState::Failed(_)
        ) {
            return Err(activation_conflict());
        }
        encode(&state, ACTIVATION_RESERVE)?;
        self.update_activation(reference, |record| {
            if record.operation != operation {
                return Err(activation_conflict());
            }
            if record.state == state {
                return Ok(false);
            }
            if !(matches!(record.state, ActivationState::Started)
                || matches!(record.state, ActivationState::Accepted)
                    && matches!(
                        state,
                        ActivationState::Failed(
                            ActivationFailure::ManagementUnavailable
                                | ActivationFailure::PublicationFailed
                        )
                    ))
            {
                return Err(activation_conflict());
            }
            record.state = state;
            Ok(true)
        })
    }
    /// Only an intent that has never received dispatch permission can be interrupted.
    pub(crate) fn interrupt_activation(
        &self,
        reference: ActivationRef,
    ) -> Result<ActivationRecord> {
        self.update_activation(reference, |record| {
            if matches!(record.state, ActivationState::Accepted) {
                record.state = ActivationState::Interrupted;
                Ok(true)
            } else {
                Ok(false)
            }
        })
    }
    fn activation_index(&self, state: &State, reference: ActivationRef) -> Result<usize> {
        if reference.store_id != self.store_id {
            return Err(refusal(
                409,
                "wrong_recipe_store",
                "activation belongs to another durable store",
            ));
        }
        state
            .activations
            .iter()
            .position(|entry| entry.record.reference == reference)
            .ok_or_else(activation_missing)
    }
    fn update_activation(
        &self,
        reference: ActivationRef,
        update: impl FnOnce(&mut ActivationRecord) -> Result<bool>,
    ) -> Result<ActivationRecord> {
        let lock = atomic_file::lock_parent(self.parent())?;
        let mut observed = self.observe()?;
        let index = self.activation_index(&observed.state, reference)?;
        if !update(&mut observed.state.activations[index].record)? {
            activation_sync(&observed.file, &lock)?;
        } else {
            observed.state.activations[index].record.validate()?;
            let bytes = encode_state(&observed.state, self.limits.max_bytes)?;
            atomic_file::publish(&self.path, true, &bytes, &lock)
                .map_err(activation_publication)?;
        }
        Ok(observed.state.activations[index].record.clone())
    }
}
fn activation_conflict() -> ControlError {
    refusal(
        409,
        "activation_state_conflict",
        "activation attempt or journal state conflicts",
    )
}
fn activation_missing() -> ControlError {
    refusal(404, "activation_not_found", "durable activation is unknown")
}
fn activation_publication(error: atomic_file::PublicationError) -> ControlError {
    match error {
        atomic_file::PublicationError::Before(error) => error.into(),
        atomic_file::PublicationError::Unknown(error) => activation_unknown(error),
    }
}
fn activation_sync(file: &File, parent: &atomic_file::ParentLock) -> Result<()> {
    file.sync_all()
        .map_err(|error| activation_unknown(crate::Error::Io(error)))?;
    atomic_file::sync_parent(parent).map_err(activation_unknown)
}
fn activation_unknown(error: crate::Error) -> ControlError {
    let mut failure =
        crate::runtime::text::ServiceError::from_core(503, "activation_publication_unknown", error);
    failure.message =
        "activation publication durability is unknown; reconcile the original command key".into();
    failure.into()
}
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
impl RecipeStore {
    pub(crate) fn accept_preparation<N>(
        &self,
        scope: &str,
        key: &str,
        submitted: RevisionRef,
        resolve: impl FnOnce() -> Result<(OperationId, MappingRecipe, N)>,
    ) -> Result<(PreparationRecord, Option<N>)> {
        check_key(scope, key)?;
        let lock = atomic_file::lock_parent(self.parent())?;
        let mut observed = self.observe()?;
        if let Some(entry) = observed
            .state
            .preparations
            .iter()
            .find(|entry| entry.scope == scope && entry.key == key)
        {
            if entry.record.submitted != submitted {
                return Err(command_conflict());
            }
            preparation_sync(&observed.file, &lock)?;
            return Ok((entry.record.clone(), None));
        }
        if observed.state.activation_key(scope, key)
            || observed
                .state
                .entries
                .iter()
                .any(|entry| entry.scope == scope && entry.key == key)
        {
            return Err(command_conflict());
        }
        if observed.state.count() >= self.limits.max_count {
            return Err(capacity());
        }
        let id = u64::try_from(observed.state.preparations.len())
            .ok()
            .and_then(|id| id.checked_add(1))
            .ok_or_else(|| {
                refusal(
                    500,
                    "preparation_id_exhausted",
                    "preparation sequence exhausted",
                )
            })?;
        let (operation, recipe, native) = resolve()?;
        let record = PreparationRecord {
            reference: PreparationRef {
                store_id: self.store_id,
                id,
            },
            operation,
            submitted,
            recipe,
            state: PreparationState::Accepted,
        };
        record.validate()?;
        observed.state.preparations.push(PreparationEntry {
            scope: scope.into(),
            key: key.into(),
            record: record.clone(),
        });
        let bytes = encode_state(&observed.state, self.limits.max_bytes)?;
        atomic_file::publish(&self.path, true, &bytes, &lock).map_err(preparation_publication)?;
        Ok((record, Some(native)))
    }
    pub(crate) fn preparation_get(&self, reference: PreparationRef) -> Result<PreparationRecord> {
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        let index = self.preparation_index(&observed.state, reference)?;
        preparation_sync(&observed.file, &lock)?;
        Ok(observed.state.preparations[index].record.clone())
    }
    pub(crate) fn preparation_lookup(&self, scope: &str, key: &str) -> Result<PreparationRecord> {
        check_key(scope, key)?;
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        let entry = observed
            .state
            .preparations
            .iter()
            .find(|entry| entry.scope == scope && entry.key == key)
            .ok_or_else(preparation_missing)?;
        preparation_sync(&observed.file, &lock)?;
        Ok(entry.record.clone())
    }
    pub(crate) fn preparations(&self) -> Result<Vec<PreparationRecord>> {
        let lock = atomic_file::lock_parent(self.parent())?;
        let observed = self.observe()?;
        preparation_sync(&observed.file, &lock)?;
        Ok(observed
            .state
            .preparations
            .into_iter()
            .map(|entry| entry.record)
            .collect())
    }
    /// A successful, synced transition is the sole permission to dispatch.
    pub(crate) fn start_preparation(
        &self,
        reference: PreparationRef,
        operation: OperationId,
    ) -> Result<bool> {
        let record = self.update_preparation(reference, |record| {
            if record.operation != operation {
                return Err(preparation_conflict());
            }
            match record.state {
                PreparationState::Accepted => {
                    record.state = PreparationState::Started;
                    Ok(true)
                }
                PreparationState::Interrupted => Ok(false),
                _ => Err(preparation_conflict()),
            }
        })?;
        Ok(matches!(record.state, PreparationState::Started))
    }
    pub(crate) fn finish_preparation(
        &self,
        reference: PreparationRef,
        operation: OperationId,
        state: PreparationState,
    ) -> Result<PreparationRecord> {
        use crate::service::PreparationFailure;
        if !matches!(
            state,
            PreparationState::Succeeded(_) | PreparationState::Failed(_)
        ) {
            return Err(preparation_conflict());
        }
        encode(&state, PREPARATION_RESERVE)?;
        self.update_preparation(reference, |record| {
            if record.operation != operation {
                return Err(preparation_conflict());
            }
            if record.state == state {
                return Ok(false);
            }
            let allowed = matches!(record.state, PreparationState::Started)
                || (matches!(record.state, PreparationState::Accepted)
                    && matches!(
                        state,
                        PreparationState::Failed(
                            PreparationFailure::ManagementUnavailable
                                | PreparationFailure::PublicationFailed
                        )
                    ));
            if !allowed {
                return Err(preparation_conflict());
            }
            record.state = state;
            Ok(true)
        })
    }
    /// CAS fencing: only an accepted attempt can become provably interrupted.
    pub(crate) fn interrupt_preparation(
        &self,
        reference: PreparationRef,
    ) -> Result<PreparationRecord> {
        self.update_preparation(reference, |record| {
            if matches!(record.state, PreparationState::Accepted) {
                record.state = PreparationState::Interrupted;
                Ok(true)
            } else {
                Ok(false)
            }
        })
    }
    fn preparation_index(&self, state: &State, reference: PreparationRef) -> Result<usize> {
        if reference.store_id != self.store_id {
            return Err(refusal(
                409,
                "wrong_recipe_store",
                "preparation belongs to another durable store",
            ));
        }
        state
            .preparations
            .iter()
            .position(|entry| entry.record.reference == reference)
            .ok_or_else(preparation_missing)
    }
    fn update_preparation(
        &self,
        reference: PreparationRef,
        update: impl FnOnce(&mut PreparationRecord) -> Result<bool>,
    ) -> Result<PreparationRecord> {
        let lock = atomic_file::lock_parent(self.parent())?;
        let mut observed = self.observe()?;
        let index = self.preparation_index(&observed.state, reference)?;
        if !update(&mut observed.state.preparations[index].record)? {
            preparation_sync(&observed.file, &lock)?;
        } else {
            observed.state.preparations[index].record.validate()?;
            let bytes = encode_state(&observed.state, self.limits.max_bytes)?;
            atomic_file::publish(&self.path, true, &bytes, &lock)
                .map_err(preparation_publication)?;
        }
        Ok(observed.state.preparations[index].record.clone())
    }
}
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
fn preparation_conflict() -> ControlError {
    refusal(
        409,
        "preparation_state_conflict",
        "preparation attempt or journal state conflicts",
    )
}
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
fn preparation_missing() -> ControlError {
    refusal(
        404,
        "preparation_not_found",
        "durable preparation is unknown",
    )
}
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
fn preparation_publication(error: atomic_file::PublicationError) -> ControlError {
    match error {
        atomic_file::PublicationError::Before(error) => error.into(),
        atomic_file::PublicationError::Unknown(error) => preparation_unknown(error),
    }
}
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
fn preparation_sync(file: &File, parent: &atomic_file::ParentLock) -> Result<()> {
    file.sync_all()
        .map_err(|error| preparation_unknown(crate::Error::Io(error)))?;
    atomic_file::sync_parent(parent).map_err(preparation_unknown)
}
#[cfg(all(
    feature = "cpu",
    feature = "cache",
    any(target_os = "linux", target_os = "macos")
))]
fn preparation_unknown(error: crate::Error) -> ControlError {
    let mut failure = crate::runtime::text::ServiceError::from_core(
        503,
        "preparation_publication_unknown",
        error,
    );
    failure.message =
        "preparation journal durability is unknown; reconcile the original command key".into();
    failure.into()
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
    #[derive(Deserialize)]
    struct Version {
        version: u32,
    }
    let version: Version = serde_json::from_slice(&bytes).map_err(|_| corrupt())?;
    let state: State = match version.version {
        1 => {
            let legacy: StateV1 = serde_json::from_slice(&bytes).map_err(|_| corrupt())?;
            if legacy.version != 1 {
                return Err(corrupt());
            }
            State {
                version: 4,
                store_id: legacy.store_id,
                entries: legacy
                    .entries
                    .into_iter()
                    .map(|entry| Entry {
                        scope: entry.scope,
                        key: entry.key,
                        recipe: StoredRecipe::Task(entry.recipe),
                        id: entry.id,
                        submitted: None,
                    })
                    .collect(),
                preparations: Vec::new(),
                activations: Vec::new(),
            }
        }
        2 => {
            let legacy: StateV2 = serde_json::from_slice(&bytes).map_err(|_| corrupt())?;
            if legacy.version != 2 {
                return Err(corrupt());
            }
            State {
                version: 4,
                store_id: legacy.store_id,
                entries: legacy.entries,
                preparations: Vec::new(),
                activations: Vec::new(),
            }
        }
        3 => {
            let legacy: StateV3 = serde_json::from_slice(&bytes).map_err(|_| corrupt())?;
            if legacy.version != 3 {
                return Err(corrupt());
            }
            State {
                version: 4,
                store_id: legacy.store_id,
                entries: legacy.entries,
                preparations: legacy.preparations,
                activations: Vec::new(),
            }
        }
        4 => serde_json::from_slice(&bytes).map_err(|_| corrupt())?,
        _ => return Err(corrupt()),
    };
    if state.version != 4 || state.store_id == [0; 16] || state.count() > limits.max_count {
        return Err(corrupt());
    }
    let mut keys = BTreeSet::new();
    for (index, entry) in state.entries.iter().enumerate() {
        if entry.id != index as u64 + 1
            || check_key(&entry.scope, &entry.key).is_err()
            || !keys.insert((&entry.scope, &entry.key))
            || entry.validate().is_err()
        {
            return Err(corrupt());
        }
    }
    #[cfg(all(
        feature = "cpu",
        feature = "cache",
        any(target_os = "linux", target_os = "macos")
    ))]
    for (index, entry) in state.preparations.iter().enumerate() {
        if entry.record.reference
            != (PreparationRef {
                store_id: state.store_id,
                id: index as u64 + 1,
            })
            || check_key(&entry.scope, &entry.key).is_err()
            || !keys.insert((&entry.scope, &entry.key))
            || entry.record.validate().is_err()
            || encode(&entry.record.state, PREPARATION_RESERVE).is_err()
        {
            return Err(corrupt());
        }
    }
    for (index, entry) in state.activations.iter().enumerate() {
        if entry.record.reference
            != (ActivationRef {
                store_id: state.store_id,
                id: index as u64 + 1,
            })
            || check_key(&entry.scope, &entry.key).is_err()
            || !keys.insert((&entry.scope, &entry.key))
            || entry.record.validate().is_err()
            || encode(&entry.record.state, ACTIVATION_RESERVE).is_err()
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
fn sync(file: &File, parent: &atomic_file::ParentLock) -> Result<()> {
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
fn wrong_kind() -> ControlError {
    refusal(
        409,
        "wrong_recipe_kind",
        "durable recipe has a different definition kind",
    )
}
fn missing() -> ControlError {
    refusal(404, "recipe_not_found", "durable recipe is unknown")
}
fn command_conflict() -> ControlError {
    refusal(
        409,
        "command_conflict",
        "command key already names a different submitted command",
    )
}
fn encode_state(state: &State, limit: usize) -> Result<Vec<u8>> {
    let available = limit
        .checked_sub(state.reserved_bytes())
        .ok_or_else(capacity)?;
    encode(state, available)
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
