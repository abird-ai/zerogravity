# Zerogravity facade

The `zerogravity` library reexports the concrete engine owners. Existing public
paths and type identities remain stable; this crate adds no scheduler, numerical
engine, source identity issuer or physical admission authority.

The default features are `cpu`, `model-qwen35` and `text`. Selecting a GPU backend
(`vulkan`, `cuda`, `hip`) adds `zerogravity::gpu` without selecting a model family,
tokenizer or CPU executor. `all-models`, `all-backends` and `all` aggregate only
implemented production capabilities. Diagnostic features remain explicit.

Core state/resource contracts and bounded artifact inspection are available
without default features. Model source ownership belongs to artifacts and the
family adapter; CPU math and GPU execution remain optional independent owners.

On Windows, `cache` exposes canonical snapshots and references on a private
local NTFS cache. `acquisition` adds the same bounded pull/preview and download
control APIs. Inspecting a manifest does not verify its payloads or make it
runnable. With `model-qwen35`, `prepare::PreparedQwen::from_cache` binds GGUF,
config and tokenizer entries to verified leases and applies the normal source
and model checks. CPU route selection and admission remain separate. By-name
mutation, reclamation and local HF cache import are not Windows capabilities.
The optional `native` feature uses authenticated local named pipes on Windows
with the same control, observation and foreground run protocol as on Unix.

API integration tests and the existing diagnostic examples live here. Their
checkpoint fixtures retain workspace-root coordinates, independent of Cargo's
per-package test working directory. The default workspace members include this
crate and the CLI, preserving existing named `--example` commands.

The executable is owned by [zerogravity-cli](../zerogravity-cli/README.md).
