# Zerogravity CLI

## Quick install

**Linux / macOS**

```sh
curl -fsSL https://raw.githubusercontent.com/abird-ai/zerogravity/main/install.sh | sh
```

**Windows PowerShell**

```powershell
irm https://raw.githubusercontent.com/abird-ai/zerogravity/main/install.ps1 | iex
```

`dev` (default) · `main` (stable) · [version or commit SHA](../../docs/DEVELOPMENT.md#release-installers) — `| sh -s -- <ref>` or `.\install.ps1 <ref>`

## Build and features

This package owns the sole `zerogravity` executable, argument handling and text
rendering. Default workspace `cargo build`, `cargo run -- ...` and source
installation (`cargo install --path crates/zerogravity-cli`) select the full
production CLI: all current models and CPU, CUDA, HIP/ROCm and Vulkan backends,
acquisition, serving, TUI and Web. This enables compilation, not an unconditional
model load or device permit; native runtime availability, source compatibility,
qualification and resource admission still govern execution.

The binary also builds with `--no-default-features`: help, version and bounded
artifact/config inspection remain available. Inference requires its selected
backend, `model-qwen35` and `text`; disabled capabilities refuse before source
I/O or device initialization.

Backend commands are explicit:

- `run` uses CPU execution.
- `run-vulkan-amd` selects Vulkan integrated GPU0.
- `run-vulkan-nvidia` selects Vulkan discrete GPU0.
- `run-cuda` selects CUDA device0.
- `run-rocm` selects HIP/ROCm device0.

The Vulkan command names preserve the qualified frontend's device-kind mapping;
they do not discover or prove a vendor identity. Qualification records bind the
actual physical device separately. Execution never falls back to another backend.

Features forward through the library facade: `cpu`, `model-qwen35`,
`model-gemma4`, `text`, `vulkan`, `cuda`, `hip`, `all-models`,
`all-backends` and `all`. CLI default is `all`, the production superset.
It excludes diagnostic/qualification, fault-injection and experimental native
attention providers. Model source-contract support is not a claim of inference
qualification (e.g. Gemma4 remains source-contract-only in the production set).
The library facade keeps its own smaller defaults. For the portable CPU CLI:

```sh
cargo run --release -p zerogravity-cli --no-default-features --features cpu,model-qwen35,text,tui,web
```

With `acquisition` compiled, use the same commands on Windows. For example, in
PowerShell, preview an exact file selection, then use the revision printed by
that preview for the transfer (replace the placeholders):

```powershell
zerogravity model pull hf:OWNER/REPO@main --file LICENSE --dry-run
zerogravity model pull hf:OWNER/REPO@COMMIT --file LICENSE --cache C:\zg-cache
zerogravity model list --cache C:\zg-cache --format json
zerogravity model verify hf:OWNER/REPO@COMMIT --snapshot DIGEST --cache C:\zg-cache
```

The preview resolves metadata; it does not write a snapshot. `model list` and
`model inspect` read metadata; `model verify` checks the selected local payloads
without fetching. On Windows, choose a writable location on local NTFS and let
the transfer create the private cache directory. CPU builds with `cache`,
`model-qwen35` and `text` can use `run-cache` with a verified Qwen GGUF in an
existing cache; it never fetches or initializes the cache.
On an interactive Windows console, Space pauses or resumes a monitored online
hub/Xet pull; C cancels it. Ctrl-C or Ctrl-Break requests cooperative cancellation
without the keyboard monitor. By-name aliases, local HF import and reclamation
remain unavailable. Acquisition does not qualify native Windows releases or
model execution.

Existing diagnostic feature names remain explicit forwarders for API examples.

The CPU frontend preserves its existing argument/audit limits. The resident GPU
frontend accepts at most 512 consumed tokens, checks worst-case prompt plus
generation before GPU preparation, and requires colocated original GGUF,
`config.json` and `tokenizer.json`. It uses the existing generic GPU model/session
API and preserves EOS handling and the device-token loop.
