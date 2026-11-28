//! Explicit synchronous durable recipe I/O; no execution owner or live binding.
use super::Client;
use crate::{
    authoring::{RecipeRef, RecipeStore, RecipeStoreInfo, TaskRecipe},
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
