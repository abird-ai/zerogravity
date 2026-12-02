//! Explicit synchronous durable recipe I/O; no execution owner or live binding.
use super::Client;
use crate::{
    authoring::{RecipeRef, RecipeStore, RecipeStoreInfo, StoredRecipe, TaskRecipe},
    runtime::text::ServiceError,
    service::Result,
};

/// Trusted command namespace. Grants and recipe visibility remain service-wide.
pub struct Recipes<'a> {
    client: &'a Client,
    scope: &'a str,
}
impl Recipes<'_> {
    /// Atomically save/replay this exact submitted recipe under a scoped key.
    pub fn save(&self, key: &str, recipe: TaskRecipe) -> Result<RecipeRef> {
        self.store()?.save(self.scope, key, recipe)
    }
    pub fn get(&self, reference: RecipeRef) -> Result<TaskRecipe> {
        self.store()?.get(reference)
    }
    /// Read any supported recipe kind through the shared durable reference space.
    pub fn get_record(&self, reference: RecipeRef) -> Result<StoredRecipe> {
        self.store()?.get_record(reference)
    }
    pub fn list(&self) -> Result<Vec<RecipeRef>> {
        self.store()?.list()
    }
    pub fn lookup(&self, key: &str) -> Result<RecipeRef> {
        self.store()?.lookup(self.scope, key)
    }
    pub fn info(&self) -> Result<RecipeStoreInfo> {
        self.store()?.info()
    }
    fn store(&self) -> Result<&RecipeStore> {
        self.client.shared.require_open()?;
        self.client.shared.recipes.as_ref().ok_or_else(|| {
            ServiceError::new(
                503,
                "recipe_store_unconfigured",
                "no durable recipe store is configured",
            )
            .into()
        })
    }
}
#[cfg(all(feature = "cache", any(target_os = "linux", target_os = "macos")))]
impl Recipes<'_> {
    /// Save this exact immutable revision. Replays resolve the original key before
    /// looking up live records, including after deletion or a Service restart.
    pub fn save_model(
        &self,
        key: &str,
        reference: crate::authoring::RevisionRef,
    ) -> Result<RecipeRef> {
        self.store()?.save_model(self.scope, key, reference, || {
            let program = self.client.shared.authoring.snapshot_model(reference)?;
            crate::authoring::ModelRecipe::from_program(&program)
        })
    }
    pub fn save_mapping(
        &self,
        key: &str,
        reference: crate::authoring::RevisionRef,
    ) -> Result<RecipeRef> {
        self.store()?.save_mapping(self.scope, key, reference, || {
            let (definition, program) = self.client.shared.authoring.snapshot_mapping(reference)?;
            program.closed_region(definition.nodes.clone())?;
            Ok(crate::authoring::MappingRecipe {
                model: crate::authoring::ModelRecipe::from_program(&program)?,
                nodes: definition.nodes,
                selected: definition.selected,
            })
        })
    }
    pub fn get_model(&self, reference: RecipeRef) -> Result<crate::authoring::ModelRecipe> {
        self.store()?.get_model(reference)
    }
    pub fn get_mapping(&self, reference: RecipeRef) -> Result<crate::authoring::MappingRecipe> {
        self.store()?.get_mapping(reference)
    }
}
impl Client {
    /// Explicit cold filesystem I/O. The default command namespace is service.
    pub fn recipes(&self) -> Recipes<'_> {
        self.recipes_in("service")
    }
    /// Trusted host namespace for command keys; not per-principal isolation.
    pub fn recipes_in<'a>(&'a self, scope: &'a str) -> Recipes<'a> {
        Recipes {
            client: self,
            scope,
        }
    }
}
