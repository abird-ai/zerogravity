# CLI and local control

ZeroGravity uses one runtime, typed model-source resolver, device policy,
cache and configuration authority. Use `zerogravity help COMMAND` for
the compiled binary's current options. Feature availability is not a
promise of model or hardware qualification.

### Native Nix package

On x86-64 Linux, the default Nix package builds the normal CPU, CUDA,
ROCm and Vulkan features and the supported model/control frontends.
Its launcher supplies the pinned runtime libraries, CUDA/CCCL headers
and HIP device libraries without a development shell. CUDA compiler
bindings use the version of the pinned SDK. Host driver modules, device
access, source support and resource admission remain independent
requirements.

```sh
nix run .# -- --offline
nix run .# -- --format json doctor
nix build .#default
```

The `portable` Nix package and existing cross-platform release assets
retain their portable CPU feature set. Normal Nix builds can fetch the
declared dependency closure from configured trusted caches and verified
source fetchers. Cargo compilation remains locked and offline within
the build. A missing store path is a normal realization step, not a
reason to install SDKs manually or change the lockfile. The `--offline`
after `nix run .# --` controls ZeroGravity's model acquisition, not Nix's
dependency fetching. Package realization does not acquire model weights.
Explicit GPU runtime environment overrides remain supported.

For development on x86-64 Linux, the default Nix shell supplies the same
GPU runtime as the native package, without the optional benchmark SDKs
and source trees:

```sh
nix develop -c cargo run -p zerogravity-cli
nix develop -c cargo run -p zerogravity-cli -- --offline device list
```

Use `nix develop .#portable` with explicit CPU/portable Cargo features
for a CPU-only development environment. The `gpu` shell additionally
provides optional GPU benchmarking/compiler inputs. A bare
`target/debug/zerogravity` or `cargo run` outside the native shell is an
unwrapped executable and does not inherit the Nix package launcher.
The raw executable now discovers installed runtime paths itself; a native
Nix package supplies a pinned compatible SDK closure. If an automatically
discovered runtime has incompatible native dependencies, prefer the package
(`nix run .#`) rather than adding unrelated library directories. The **model
host**, not merely its attached frontend, needs compatible libraries.
To try a fresh host without stopping an existing one:

```sh
nix develop -c cargo run -- --offline tui --embedded
```

For indexed Qwen3.5/3.8 originals, Auto prefers an eligible GPU and can
select CPU on Linux when no GPU backend is eligible. PCI detection alone
is not sufficient. A capacity failure or failed load never triggers a retry
on another backend. Qwen4 defaults to CPU; select `--backend rocm` explicitly.

## Start and run

```sh
zerogravity --help
zerogravity
zerogravity device list
zerogravity run ./model.gguf "Hello" -d cpu:0
zerogravity run ./model.gguf --dry-run --format json
zerogravity device inspect cpu:0 --model ./model.gguf --format json
```

Bare invocation opens the native control UI on a capable TTY when built
with that feature; otherwise it prints help. Direct commands remain direct.
A run accepts one positional prompt, an explicit prompt/file, a configured
prompt or piped stdin. On a capable terminal, a prompt-free direct run
supports repeated independent requests. Source and backend selection stay
explicit: a bare name resolves through the durable local name/catalog
authority, not a speculative remote search. Absolute paths and `./` paths
remain local. A local YAML positional argument selects a run document.

In the model execution picker, Automatic chooses the backend and
device. An explicitly constrained profile also retains its inherited
choice. Backend-wide choices select an eligible device; exact GPU
choices bind that backend to a physical PCI identity. Unavailable
backend-wide routes are shown with a reason, not selectable.
On Linux, use an [approved original](MODELS.md#original-bf16--safetensors)
or a [paired Qwen4 source](#qwen4-text-snapshots) as well as GGUF:

```sh
zerogravity run qwen3.5-0.8b --offline --backend cpu 'Hello'
zerogravity run qwen3.5-2b --offline --backend cpu --raw -n 2 'The capital of France is'
zerogravity run qwen3.8-27b --offline --backend cpu --dry-run --prompt 'Hello'
```

Ordinary `run` accepts `--max-tokens` up to 1,024; teacher and audit
requests remain limited to 128. The prompt and generated history must fit
the selected model, context and budget. For indexed ROCm originals, `run`
accepts `--device-mib`; an explicit `--host-mib` requires `--numerical native`
and 16,384–1,048,576 MiB. For example:

```sh
zerogravity run qwen3.5-0.8b --offline --backend rocm --numerical native \
  --host-mib 16384 --device-mib 24576 --raw -n 2 'The capital of France is'
```

`--dry-run` reports explicit limits. It does not reserve memory or establish live fit.

`run` and `serve` accept `--cache ABS_PATH` for a managed model root.
This replaces the default XDG cache for the command; it does not search
other roots. `--pull` can acquire an exact indexed Qwen3.5/3.8 recipe
when supported. It is not a general downloader. No acquisition on dry-run.

For supported Qwen3.5 GGUFs, `-d cpu:0` selects packed projections
automatically on x86-64 with AVX2, FMA and F16C. Other CPUs use
portable arithmetic. Supported weight layouts:

- Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and Q2_K through Q6_K.
- IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, TQ1_0, TQ2_0 and MXFP4.

Support depends on the actual tensor types, not just the filename.
For example, the tested Unsloth 0.8B Q4_K_M also uses Q5_K, Q6_K
and Q8_0. Weight support does not guarantee text quality. GGML
NVFP4 and F8_E4M3 with external scales are not supported.

Qwen3.5 CPU GGUF now uses [GGML prompt arithmetic](MODELS.md#quantized--gguf)
and Log1p GDN. Scheduler chunks preserve the same logical prompt.
In Rust, use `prefill_prompt_chunk` when splitting a prompt; separate
`prefill_transaction` calls can round differently. The default supports
local snapshots. For existing ReferenceV1 checkpoints, create a session
with `model.new_reference_session()` or `QwenDenseCpu::open_reference`.

### Running GGUF on Linux CPU and ROCm

For a local file, put the matching original `config.json` and `tokenizer.json`
next to the resolved weight file. Select `--backend rocm` explicitly on
gfx1151. For example:

```sh
zerogravity run ./Qwen3.5-0.8B-Q8_0.gguf --offline --backend rocm \
  --device-mib 8192 --raw -n 2 'The capital of France is'
zerogravity run ./Qwen3.8-27B-UD-IQ2_XXS.gguf --offline --backend cpu \
  --host-mib 9728 --raw -n 2 'The capital of France is'
```

For that 27B file or `UD-IQ1_M` on ROCm, keep `--host-mib 9728` and
use `--backend rocm --device-mib 24576`. Local weights must fit in host
memory. For [cached 27B Q4 and Q8](OPENAI.md#cached-27b-q4-and-q8-on-linux-cpu-and-rocm),
use the full snapshot ID with its two sidecars, not the weight digest:

```sh
zerogravity run "$SNAPSHOT" --cache "$CACHE" --offline --backend cpu \
  --raw -n 2 'The capital of France is'
zerogravity run "$SNAPSHOT" --cache "$CACHE" --offline --backend rocm \
  --device-mib 49152 --raw -n 2 'The capital of France is'
```

These runs share the `serve` loader. The default host budget is 4,096 MiB
and the default context is 2,048 positions. CPU uses verified windows when
the cached weight exceeds the budget. CPU generation reserves a single KV
history sized by `--context`; lowering it can leave more room for weight
windows. ROCm streams the upload but keeps the model on device.
`--host-mib` and `--device-mib` set admission limits,
not usage estimates. They require installed sources. Device limits require
ROCm. Use `--dry-run` to check routing without reserving memory.

Ordinary local and smaller cached CPU runs without explicit MiB limits
retain the direct planner and its diagnostic options. **Only on the direct
CPU path**, if the GGUF lacks adjacent sidecars, pass them explicitly:

```sh
zerogravity run ./Qwen3.5-0.8B-Q4_K_M.gguf -d cpu:0 \
  --model-config ./Qwen3.5-0.8B/config.json \
  --tokenizer ./Qwen3.5-0.8B/tokenizer.json --prompt "Hello"
```

The same command accepts the corresponding Q8_0 GGUF. Dynamic
FP8 SafeTensors execution is limited to the Qwen CPU diagnostic.
It is not enabled in `run` or `serve`.

Device listing/inspection reports observations, not model admission.
The optional model check uses the original run dry-run planner with the
selected physical identity, never a second allocator or loader. Dry-run
output is a JSON decision, including in text mode; it does not acquire or
reserve. A refusal may still produce a decision report. Explicit backend
and device constraints must be satisfied or refused.

## Discover and manage model sources

The Models view in embedded TUI and in Web has **Local**, **Discover**, and
**Transfers** shelves. Discover starts with named sources: Hugging Face
(`hf`), GitHub (`github`), and local directories (`local`). Open a
source for curated or configured repositories, search the provider explicitly,
browse a repository's files, choose a model or file set, and preview the
resolved acquisition before pulling. Discovery does not download model
weights or imply that a model can run on the selected backend.

```sh
zerogravity model sources
zerogravity model sources add official-qwen hf Qwen
zerogravity model sources add my-models local /absolute/path/to/models
zerogravity model sources add llama-cpp github ggml-org/llama.cpp
zerogravity model browse official-qwen qwen
zerogravity model search qwen --source hf --format json
zerogravity model browse https://huggingface.co/Qwen/Qwen3.5-0.8B
zerogravity model browse my-models
zerogravity model sources disable official-qwen
zerogravity model sources enable official-qwen
zerogravity model sources edit official-qwen hf Qwen/Qwen3.5-0.8B
zerogravity model sources remove official-qwen
```

Saved sources use the active configuration document's `sources` list;
removing or disabling one never deletes cached models or loaded owners.
A remote scope can be a namespace or a specific repository. A local
scope is an absolute directory; its immediate model candidates are listed.
Configure local roots in the CLI/native TUI; the Web client can browse
configured roots but cannot grant itself new filesystem access. TUI source
management uses the configuration editor, Web uses named source controls.
In the TUI Models list, **← / →** switches Local, Discover and Transfers;
**Tab / Shift-Tab** moves pane focus. In Discover, **s** filters the rows you
already see. **f** uses the same top field to search the selected source;
the mode labels are clickable. Typing a provider query does not contact it:
**Enter** submits, **Esc** discards. Select a result to see its publisher and
available summary, tags, activity and size information. Use **o** to open a
source or inspect a repository's file listing. **Backspace** outside the field,
**Enter** on the back row, or one click on **‹ Sources** / **‹ Repositories**
returns to the previous list without repeating a provider request. On an HF
repository row, click **Download original** (`d`) or **Choose GGUF** (`g`).
**Inspect files** (`o`) opens the file list instead. If several models are
available, select one and press **Enter** to review it. A preview does not
start the transfer; confirm separately. If the repository contains only
Safetensors, search for a GGUF distribution; ZeroGravity does not convert
the original weights. With `--offline` in the embedded TUI,
provider search uses the curated/configured references; no remote request
is made. Normal online discovery uses the existing Hugging Face/GitHub
credential policy and provider-specific pagination (`--page`; Hugging Face
also returns the opaque `--cursor`). Other acquisition adapters retain
their explicit CLI routes; they do not yet have provider browsers.

A direct repository URL is equivalent to its `hf:` or `gh:` locator.
For the official Qwen 0.8B model, no shard or index filename is needed:

```sh
zerogravity model pull hf:Qwen/Qwen3.5-0.8B --dry-run
zerogravity model pull hf:Qwen/Qwen3.5-0.8B
```

An approved recipe uses the exact catalog revision. Otherwise, a bare HF
repository pins the requested revision (`main` if omitted) and selects a
unique conventional `model.safetensors` or `model.safetensors.index.json`.
Ambiguous or absent originals require an explicit choice. For quantized
weights, substitute a repository that **publishes** the desired GGUF tag:

```sh
zerogravity model pull hf:OWNER/GGUF-REPO --quant Q4_K_M --dry-run
zerogravity model pull hf:OWNER/GGUF-REPO@COMMIT --quant Q4_K_M
```

Use the preview’s full commit for `COMMIT` to pull exactly what you reviewed.
The native resolver checks shard families and companion files; it does not
fetch an alternate quant or borrow sidecars from another repository. Use
`--file PATH` for an explicit selection. A download does not imply loadability.
Explicit direct object URLs keep the object acquisition route. The
provider browser does not bypass payload holds, cache verification, or
runtime admission.

### Qwen4 text snapshots

Choose one [weight family](MODELS.md#qwen4-35b-a3b). Both its weights
and the **original** text assets must be in the same managed cache. A
single shard, an arbitrary GGUF or a substitute tokenizer will not work.
For example, save this Q4 selection as `qwen4.json`:

```json
{
  "schema": "zerogravity.pull.components.v1",
  "components": [
    {
      "label": "original", "role": "tiktoken_text", "provider": "huggingface",
      "repository": "Qwen/Qwen4-35B-A3B",
      "revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
      "files": ["config.json", "generation_config.json", "tokenizer_config.json", "tiktoken.model"]
    },
    {
      "label": "weights", "role": "weights", "provider": "huggingface",
      "repository": "unsloth/Qwen4-35B-A3B-GGUF",
      "revision": "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
      "files": [
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
      ]
    }
  ]
}
```

```sh
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/abird/zerogravity/models-qwen4-q4"
zerogravity pull components qwen4.json --cache "$CACHE" --dry-run \
  --disk-limit-bytes 42949672960 --max-snapshot-bytes 37000000000 --max-file-bytes 37000000000
```

Review the pinned files, license, available space and transfer size (~36 GB).
To acquire them, repeat without `--dry-run`. Use the same root for execution:

```sh
zerogravity run qwen4-35b-a3b-q4 --offline --cache "$CACHE" --backend cpu \
  --raw --max-tokens 2 --prompt 'The capital of France is'
```

For gfx1151, use `--backend rocm`. Leave `--device-mib` on auto to
[fit weights after session state](OPENAI.md#managed-indexed-and-qwen4-text-on-linux).
Startup reports resident weights and any matrices still streamed from the
source. `--host-mib` is separate; raising it does not increase GPU residency.

For Q8 replace both occurrences of `UD-Q4_K_XL` in each path with
`UD-Q8_K_XL`. For `UD-IQ1_M` or `UD-IQ2_XXS` use the corresponding paths
and weight revision `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`.
For BF16 use the original repository and revision for `weights` too,
selecting just `model.safetensors.index.json` to resolve all 33 shards.
Adjust the size limits and use an adequately sized cache for each family;
Q8 needs ~62 GB of payload and BF16 ~114 GB. See the [component contract](../.agents/plans/model-acquisition/README.md#explicit-components).

## Cached models

```sh
zerogravity model search qwen
zerogravity model list --format json
zerogravity model inspect REF
zerogravity model verify REF
zerogravity model remove REF --dry-run
zerogravity help model pull
```

Here REF denotes a listed canonical reference or exact snapshot digest.
Search without a named source remains the static family intent catalog, not remote search or readiness.
Acquisition is explicit; the normal hub form is
`model pull hf:REPO@REV --file PATH` (or the corresponding `gh:` form).
Choose the intended revision and file; prefer a full immutable commit.
No implicit download is implied by search, inspection or dry-run.
`run --pull` is explicit consent for supported acquisition.
`--offline` prohibits acquisition. Supported online hub/Xet transfers
have pause/resume/cancel and structured JSONL progress. Removal requires
`--dry-run` or explicit `--yes`; referenced or busy data refuses.
Cache commands require the corresponding build features. Windows builds with
`cache` expose canonical list, inspect and verify on local NTFS. With
`acquisition` they also expose explicit pulls; use stdin (`-`) for secret
inputs. On a console, Space pauses or resumes a monitored online hub/Xet
pull, and C cancels it. Ctrl-C or Ctrl-Break requests cancellation even
without the single-key monitor. In the
embedded TUI or Web UI, Models lists cached snapshots and transfer checkpoints;
Inspect checks the manifest and Verify reads the payloads. With `acquisition`
the UI can also preview a pinned selection and control the confirmed transfer. Attaching to another host uses that host's
grants. Local HF import, by-name aliases and snapshot removal remain unavailable
on Windows. The Windows distributions do not yet select `acquisition`.

## Configuration and profiles

```sh
zerogravity config path
zerogravity config show
zerogravity config validate
zerogravity config explain
zerogravity profile list
zerogravity profile create laptop
zerogravity --profile laptop config set run.backend cpu
zerogravity --profile laptop config get run.backend
zerogravity --profile laptop run ./model.gguf "Hello"
```

Default configuration lives under
`$XDG_CONFIG_HOME/abird/zerogravity/config.yaml` (fallback
`$HOME/.config/abird/zerogravity/config.yaml`). On Windows, if `HOME` is
unset, the CLI uses the Windows user profile directory as home for both
configuration and session logs. Absolute XDG overrides still take precedence.
Named profiles are separate documents, not inherited overlays. Explicit
`--config FILE` or `--profile NAME` selects the document. CLI overrides
take precedence over selected configuration and built-in defaults.
An explicit positional model selects a fresh direct route while retaining
run policy defaults; explicit `--model` with a configured entrypoint
retains the existing override contract. Use `config edit` for local YAML
editing; typed set/unset validates and atomically replaces the document.
Profile creation and copy never overwrite existing profiles. On Windows,
new documents and editor drafts use an owner-only DACL. Editing requires a
temporary directory where the caller can create and list subdirectories.
Set `VISUAL` or `EDITOR` to an executable that waits for the edit to finish. It may write
in place or replace the draft, but a replacement must preserve its protected
owner-only DACL. An invalid draft or nonzero editor exit leaves the original
unchanged. A save flushes the staged contents, renames within the selected
directory, then flushes the held directory; removal also flushes the directory. A failed preflight
flush leaves the document unchanged.
`publication_unknown` means the change may already be visible but removal
or the final flush could not be confirmed. Reread before retrying. A
successful flush is not a universal power-loss guarantee.

## Cold diagnostics and pipeline structure

```sh
zerogravity doctor
zerogravity --profile laptop doctor --format json
zerogravity pipeline check examples/pipelines/text-model.yaml
zerogravity --config examples/pipelines/text-model.yaml pipeline list
zerogravity --config examples/pipelines/text-model.yaml pipeline inspect chat --format json
```

### GPU runtime discovery on Linux

The SDK and CLI use the same immutable process-wide runtime selection.
Explicit SDK paths, packaged runtime manifests, standard system sonames,
conventional toolkit roots, SDK tools on PATH and active Nix profiles are
resolved locally. The CUDA, HIP, rocBLAS, Vulkan and NVML loaders consume
absolute candidates when an installation is selected; otherwise the OS
dynamic loader resolves the known sonames and transitive dependencies.
Nix discovery queries active package closures, never scans the whole store.
Selected CUDA/ROCm package families are not mixed automatically.
The vendor bindings retain their native handles; no environment mutation,
CLI re-execution, model load or GPU context is needed for discovery.
CPU-only builds skip GPU discovery.

For x86-64 GNU releases install a compatible NVIDIA driver plus CUDA toolkit
with NVRTC and headers, or AMDGPU plus ROCm HIP runtime/RTC, rocBLAS, headers
and device libraries. Vulkan requires the loader and a hardware ICD.
Package names and supported toolkit versions depend on the distribution; the
presence of files is not proof of ABI or model compatibility. The native Nix
package supplies the SDK closure and uses host drivers. Use the doctor report
to inspect resolved paths, missing dependencies, compiled features and actual
loader observations:

```sh
zerogravity doctor
zerogravity doctor --format json
```

The embedded SDK defaults to lazy discovery on the first native lookup.
To select a particular installation, a trusted host can call
`devices::configure_runtime(RuntimeManifest { ... })` before that lookup.
`devices::selected_runtime()` returns the shared immutable resolution.
All Runtime/Service instances in the process use that selection; attempting
to replace it after initialization returns an error. Vendor libraries have
process-level symbol caches and may share contexts with other frameworks,
so conflicting SDK versions require separate processes rather than per-runtime
environment changes. `RuntimeEnvironment::discover()` and
`apply_to(&mut std::process::Command)` remain available for explicit child
process launches. A process restart is needed after changing installed runtimes.
Doctor preserves native loader errors, including missing symbols and
incompatible transitive glibc dependencies. An installed SDK built for a
newer glibc cannot be safely loaded into an older host process: use a Nix
package or host application built against a compatible runtime closure.
Discovery and minimum entrypoint checks do not establish full ABI, numerical
or device execution qualification.


Doctor inspects selected configuration policy, declared local path metadata,
cache metadata and existing physical inventory. Compiled GPU backends use
their original loader probes (CUDA driver, HIP runtime/RTC, Vulkan entry
loader). Library loadability is not device binding, compiler or execution
qualification. Uncompiled probes report unknown, not missing libraries.
No device client, model, payload verification or provider request is started.
Cache observations reuse the original cooperative inode charge and live
reservation calculation, under the existing nonblocking publication lock.
Busy publication reports unknown charge; no cache, lock inode or directory
is created. Logical snapshot bytes may include shared blobs; charged and
reserved bytes are quota accounting, not filesystem free space. Errors
return exit status 2 with the report; warnings alone do not fail. Neither
an `ok` diagnostic nor structural pipeline validation grants execution.
Pipeline list, inspect and check use the same typed structural checker,
including declared stages, links, context policy and routes. General
pipeline execution remains explicitly refused; declared routes are not
listening endpoints. See [pipeline examples](../examples/pipelines/README.md).

## Native UI, Web and serving

On a capable terminal, bare `zerogravity` or `zerogravity tui` opens the
native control panel. On Linux, macOS and Windows, builds with `native`
use the same attachment policy for TUI, Web and MCP (MCP also needs `mcp`):

| Mode | Behavior |
| --- | --- |
| `zerogravity tui` / `zerogravity web` | Attach to the default native instance; reserve its endpoint before creating a Service only when absence is verified. |
| `--instance NAME` / `--endpoint PATH` | Use that instance or private absolute endpoint with the same attach-or-embed policy. |
| `--connect PATH` | Only attach; report connection, authentication and compatibility failures. |
| `--embedded` | Create an independent local owner without resolving or publishing a native endpoint. |

On Unix, the default instance uses the private `XDG_RUNTIME_DIR/abird/zerogravity`
namespace. If that variable is unset on macOS, the OS-private per-user
cache directory (Darwin `confstr`) supplies the runtime base; no shared
temporary directory or user cache/configuration override is used. Mac
endpoints require local APFS with enforced ownership and no extended ACL on
the private directory and lock. Explicit paths must use their actual
directory-entry spelling. An unsafe or unavailable runtime directory, live unresponsive host,
busy owner, authentication failure or incompatible protocol is an error.
These errors never create a second Runtime. Builds without native attachment
retain local embedding and accept `--embedded` explicitly.

On Windows, source builds with `native` can host `zerogravity daemon
--instance workstation`. An SDK client on the same machine and user account
can connect with `Endpoint::for_instance("workstation")`. Use 1–48 lowercase
ASCII letters, digits, hyphens or underscores for the instance name. An
explicit endpoint must be the exact local pipe path reported by the daemon.
For example, `zerogravity web --instance workstation` attaches to that
same Service. Launch `zerogravity mcp --stdio --instance workstation`
from an MCP client with stdin and stdout redirected to separate synchronous
blocking byte-pipe handles, not console handles. Closing stdin ends that adapter without
stopping a foreign daemon. Ctrl-C or Ctrl-Break requests joined shutdown.

`--config`, `--profile`, `--offline` and `--allow` apply only to a newly created
host; they refuse an existing host. A new UI retains its original local controls,
while its published native endpoint grants observation by default. Use `--allow`
to grant specific native operations, as described by `daemon --help`. Attached
clients cannot enlarge those grants or choose new local filesystem roots.
No model is loaded or acquired during startup.

```sh
zerogravity tui --embedded
zerogravity web --instance workstation --listen 127.0.0.1:0
zerogravity tui --connect /absolute/private/control.sock
zerogravity daemon --instance workstation --allow run,manage_models,maintain_cache,private_details
```

`web` defaults to `127.0.0.1:8080`. In `--listen`, an omitted port means
8080; `:PORT` uses loopback and port `0` lets the OS pick. For example:

```sh
zerogravity web --listen 0.0.0.0     # all IPv4 interfaces, port 8080
zerogravity web --listen '[::]:0'    # IPv6 wildcard, OS-assigned port
zerogravity web --listen :0          # loopback, OS-assigned port
```

For a wildcard bind the CLI prints the actual port and a local control URL.
On another machine, replace only the loopback IP with the server’s reachable
numeric IP (bracket IPv6); keep the port and `#control=…` fragment. That URL
grants control under the host’s permissions. HTTP is unencrypted; use a trusted
network or an encrypted tunnel. This option changes only the browser listener,
not the native socket or the model inference listener.

Quitting an attached UI cancels its foreground request and joins its observers;
accepted management work and the external Service continue. Quitting the UI that
owns an embedded Service joins that Service's cleanup and removes its original
endpoint. Attached clients do not keep an embedded owner process alive. Use an
explicit foreground daemon when work must outlive the UI. Reopening a UI makes a
fresh connection; it never replays a lost mutation or reuses a replacement
Service's stale model, listener or download references.

Attached TUI supports Home/Running model observations, configured loading,
exact cached-model load/run, loaded-model invocation/unloading and supported
listener controls in Serve. Models reads the original host cache in pages of
32 entries; **]** selects the next page and **[** returns to the first page.
Inspect, verify, alias, removal preview and confirmed removal use the host's
existing cache operations and grants. Selection retains the exact digest;
removal rechecks active readers and canonical references. A by-name alias alone
does not retain a snapshot. Cache observations do not verify payloads or grant
execution. Devices shows original host facts and is read-only. Use Refresh to
observe cache changes made by another client process. Terminal cache effects
observed through Web opened by this TUI refresh their shared view automatically.

In **Models → Discover**, select a host source and press **o** to browse its local
or curated entries without contacting a provider. **f** searches that source:
local sources stay local; submitting an online search explicitly contacts the
provider. Open an observed repository with **o** to inspect pinned file metadata.
These actions require the corresponding host grants. Local paths remain hidden;
file sizes, roles and payload holds are observations, not permission to download.
Back restores the previous list; Refresh rereads host inventory. Neither replays
a provider search.

If the host grants source management and private details, **Manage sources…** opens
the host’s source list as a YAML draft. **Ctrl-S** saves; **Esc** discards. You can
edit remote definitions or disable/remove existing local sources, but cannot set
a local path. If the host document changed, reopen the editor to read it again;
the TUI never merges or resubmits the draft automatically.

**Models → Transfers** lists saved host checkpoints, 32 per page. Press **]** for
the next page, **[** for the first, and **D** for exact byte counts. These rows
are read-only: a checkpoint is not a live download and cannot be resumed here.

**Downloads** shows the host’s current or last transfer, even on a client built
without acquisition. With the host’s download-control grant, **p** requests a
pause, **s** resumes a paused transfer, and **c** requests cancellation. Watch
the status for the host’s outcome: a pause request is not an acknowledged pause.
Detaching leaves the original transfer alone. Refresh never repeats a command.

To acquire files **on the host**, press **d** in Downloads, or on an eligible
catalog target or pinned file in Discover. The YAML draft accepts no local paths
or cache settings. On a host with GGUF selection, **F2** switches between exact
files and a **GGUF filename tag**. It keeps the repository, revision and subfolder
but clears the selector. Enter a tag such as `Q4_K_M`; the host selects one
matching file or complete split family, not a guessed alternative. Narrow the
subfolder if several families match. A filename tag is not a compatibility check.

**Ctrl-O** previews offline. **Ctrl-P** explicitly requests online metadata and
shows the resolved files when host policy permits. Neither downloads payloads.
**Ctrl-S** reviews an exact catalog target or a repository selection at a full
40-hex commit. A matching online preview can supply the pin; editing the draft
discards it. Only lowercase **y** at confirmation starts the pull. The host
grants preview, online metadata and pull separately. In Downloads, **D** shows
the last acquisition result observed by this TUI, including the original
operation ID and, on publication, the host cache selector. Nothing is loaded.

For example, this draft requests only a repository’s license. Replace
`owner/project` with your repository, then preview online to resolve `main`:

```yaml
kind: files
provider: github
repository: owner/project
revision: main
paths: [LICENSE]
```

**Profiles** lists names from the host’s profile directory, 32 at a time. Use
**]** for the next page and **[** for the first. Press **c** to create a profile
or **Enter** to open the selected one in **Config**. This requires the host to
grant settings management and private details and to expose a named profile
directory. A connection to a single portable config file grants no access to
neighboring files.

In the named editor, **Enter** or **e** edits a supported setting, **z** unsets
it with confirmation, **t** validates the document, **y** copies it, and **x**
asks before removal. The default and host-selected profiles cannot be removed.
After a save or conflict, press **r** to reread the same named profile before
editing again. The TUI does not merge changes or retry a refused save. Raw YAML and private values
are not shown. Opening or editing an inactive profile does not activate it.

**Run once with profile** uses only `run.task.raw` (chat or raw input) and
`run.task.max_tokens` from a stored named host profile. In attached TUI Config,
press **p** with a ready model selected. In Web Config, pick a ready registration
and choose **Run once with profile**. Review the model, mode and token limit,
then enter your own prompt. Cancel sends nothing. Sending revalidates the exact
profile observation; if it expired or the document changed, reread it explicitly.
An excessive token limit is refused, never clamped. The next ordinary run keeps
its normal settings. This also requires the host's run grant.

Attached loading still uses fixed host configuration and cache policy. There is
no per-request backend/device override or implicit acquisition, and no
client-local configuration or cache is used.

For an embedded native UI, press **T** to open the active document's appearance setting, Enter to edit,
arrow keys to preview, Enter to apply or Esc to cancel. The Web header
opens the same setting; changes are previews until saved. To set it directly:

```sh
zerogravity config set ui.theme dark
zerogravity config set ui.theme light
zerogravity config set ui.theme auto
```

Auto follows the browser's system appearance, or the terminal's
`COLORFGBG` hint (dark if unknown). Explicit themes work without detection;
`--color never`/existing color policy remains separate. Appearance changes
do not reconfigure admitted models, transfers or listeners.

Native mouse capture is enabled by default on a capable terminal. Click
navigation, model shelves, visible rows and pane controls; drag the rail
and inner dividers, or scroll/drag a pane's scrollbar independently.
Tab moves focus, F6 switches main/detail, F7 maximizes/restores,
Alt+Left/Right resizes the rail, Ctrl+arrows resize inner splits. F8
toggles mouse capture for this session; set `ui.mouse: never` (or
`zg config set ui.mouse never`) to opt out persistently. Terminal text
selection is emulator-owned (often Shift+drag, or disable capture first).
Selection alone does not execute. No action toolbar: the selected
row's ellipsis, right-click or F4 opens contextual actions. Enter opens
model/device/registration actions; profiles open their editor and Config
retains direct YAML value editing. The relevant pane has one action menu
when the selected row is not visible or a list is absent. The footer
Menu (F10) holds Web, Appearance, Refresh and Quit.

In filterable views, press **s** or **Ctrl-F**, or click **Filter**, to narrow
visible rows. Only the focused field consumes typing and paste. **Ctrl-U**
clears; **Esc** or **Enter** leaves the local filter in place. In Discover,
**Search** edits a separate source query in the same field; only Enter submits
it. **Tab** changes pane focus. Up/Down selects or scrolls. Bare 1–9 switches views
outside search; Alt+1–9 also works from search. Alt+letter invokes
the indicated operation shortcut (Models Load for Serve is Alt+s).
F1/Alt+? shows help, Alt+: opens the destination palette, Ctrl-Q
quits outside dialogs. The wide rail contains the product and active
profile; narrow terminals retain their compact navigation control.
Models show human-readable sizes (B/KiB/MiB/GiB and larger units),
distinguish snapshots without weights, and show exact-source task
stages, elapsed time, observed verification/download counters and
the most recent matching action outcome. Related repository pulls
are not exact snapshot operations. Verification reports bytes hashed
and files authenticated separately; inventory/verification does not
grant execution. The canonical text planner and Models view share a
metadata-only route classification: missing weight payloads, unsupported
original Safetensors source, role-bound GGUF candidate, or approved
original Qwen source. Known structural refusals disable Load/Run and
Load for Serve but leave inspection, verification and cache actions
available. Model-specific execution choices omit unsupported backends;
a candidate is never a memory-fit or authentication guarantee.
Auto checks the actual CUDA compiler/runtime binding and HIP device
identity before choosing a route; native numerical selection requires
ROCm. After selection, admission and source loading may still refuse
without silently trying a different device or numerical contract.
Actual loaded backend/device comes from the runtime registration. No fabricated load percentage or persistent task history. Details in the context menu (Alt-D)
opens exact metadata, full digest/revision, raw bytes and last action
result without executing inspection or verification. Disabled actions
cannot activate; changed observations require choosing again.
Form and confirmation buttons use the same typed actions as
Enter/Ctrl-S and y/n/Esc. The Running detail title switches between
model details and Response (F3); each has its own viewport. New
responses follow the tail, manual scroll pauses and returning to the
tail or F9 resumes. Selected item/registration and log sequence
anchors preserve scroll through refresh and resize; model shelves
keep their own positions.

Running shows the selected registration's average decode TPS, engine
TTFT, recent aggregate-output trend, committed output tokens and completed
requests. Averages are since registration; the trend samples actual
counter changes over elapsed wall time, so it includes idle and concurrent
requests. TTFT runs from engine request acquisition to first committed
non-EOS token (queue/prefill included), not HTTP first byte. Decode uses
within-request commit intervals, including active and ended requests.
Unavailable measurements are shown as an em dash, not a fake zero.
Aliases share a registration's observations; reload resets them.
Performance details (Alt+D or selected-row context menu) shows sample
counts, last completed request, reported layer execution and original
memory bounds. Web provides the same details in a disclosure. CPU and
original prepared single-device Qwen routes report exact layer ranges;
unknown maps stay unreported. Compute placement does not imply weight
residency or GPU utilization. Trends are client-local, bounded, and not
persistent benchmark logs.


In Config, Edit from the context menu or Alt+e opens a finite setting
picker when available; choose a row and apply explicitly. F2 opens its
selected value in the original YAML form. Enter retains direct YAML
value editing; raw document repair remains available. Logs Level and
Component choices are in the pane menu (Alt+l/f, uppercase Alt+L/F
retain cycling). Click a log row or select it with arrows; Enter,
its ellipsis or right-click opens the exact operational entry (bounded local
causes are native-only; browser details use the safe projection).
Selecting/scrolling off tail pauses the bounded view; End resumes.
Filtering is client-local and does not trigger any
provider acquisition or runtime action.

### Operational logs

One-off commands keep their primary output on stdout and diagnostics on
stderr; they do not create a session log by default. Interactive TUI and
standalone Web control hosts write private JSONL session logs under
`$XDG_STATE_HOME/abird/zerogravity/logs` (default
`$HOME/.local/state/abird/zerogravity/logs`). The native Logs view shows
its current destination and any sink failure. A standalone Web host
reports the destination on stderr. Attached Web clients share the host's
log owner, not another writer or runtime.

On Windows, new log directories and files get a protected, current-user-only
DACL. The writer refuses an existing log root or destination that does not
meet that rule; it never changes an existing ACL. If an older log root is
refused, keep its history and select a fresh private destination. When tailing
rotating logs, allow delete sharing so the writer can retire old segments.
Pruning defers remaining cleanup if Windows cannot unlink a closed session’s files immediately.

Each session owns a separate locked directory and four rotating 4 MiB
segments. New sessions prune recognized older closed sessions beyond
16; live sessions and unrelated files are preserved. Files are flushed
for live readers and synchronized at rotation and joined shutdown.
Records include UTC timestamps, process-local sequence, elapsed time,
component, action/source correlation, real progress and typed failure
details where available. Model startup decisions (such as CUDA smart-config)
are INFO records in the Models component, with their selection rationale.
For embedded TUI sessions, find them in Logs rather than the model workspace.
The 128-entry UI ring is a bounded recent view, not a history browser. Inspect older retained JSONL segments directly.
A transient event-stream gap is reported rather than concealed. No log
can reconstruct errors from older sessions that never persisted them.

Foreground `serve` emits continuous plain timestamped stderr, including
request failures even with no UI attached. The NixOS service directs
stdout/stderr to journald; use `journalctl -u zerogravity -f` for live
service diagnostics. Service enablement and journal retention remain
operator-owned.

Optional environment overrides:

- `ZEROGRAVITY_LOG_FILE=/absolute/private/path` selects an explicit
  append-only file (one concurrent writer, operator-managed retention).
  `stderr` selects the stream; redirect it away from the TUI terminal
  before use. The parent directory must already exist for explicit files.
- `ZEROGRAVITY_LOG_FORMAT=jsonl|text` chooses an explicit file or stream
  format. Automatic interactive session files always use JSONL.
- `ZEROGRAVITY_LOG_LEVEL=info|warn|error` sets the destination threshold
  (default `info`); the live view can filter its own bounded ring.

Local causes are bounded and sanitized; generation/download/settings
failures that could contain private input use safe typed details instead.
Prompts, generated responses and credentials are not event payloads.
The Web/HTTP projection never exposes the local cause chain or session
file path. These logs are operational observations, not an exhaustive
audit trail. Unknown load totals remain unknown.

Text forms and the raw editor accept click-to-place caret, drag selection,
Shift+arrow selection, bounded paste/replacement, PageUp/PageDown and
mouse wheel/scrollbar scrolling. Ctrl-U clears, Ctrl-A/E move to the
start/end of the value; raw Ctrl-S saves, Esc cancels. An editor scroll
never changes an underlying model/setting selection or saves the draft.
Dragging outside a captured editor extends selection and scrolls one
visual row per actual drag event; releasing over another control does
not activate it. At short terminal heights dialogs use the full usable
screen and their text/results scroll. Mouse capture does not install a
clipboard bridge.

```sh
zerogravity web
zerogravity serve --model local=./model.gguf --listen 127.0.0.1:8000
```

The optional Web feature starts a local embedded control UI with a private
URL. Native and attached Web clients share the same foreground runtime,
action ownership, model/cache state and settings; their view state is local.
Control authentication is independent of optional inference API
authentication. Closing an attached browser does not stop the native host.
Ctrl-C stops the foreground host and joins its work.

In the terminal **Serve** view, use **Start serving** (`s`) on a ready model
or **Stop serving** (`t`) on the observed listener. Stopping the listener
does not unload the model. Serving requires the serve feature and an eligible
loaded model route.
The local API supports Models, Responses and conversation resources,
Chat/legacy Completions, capability-gated embeddings and finite speech,
and qualified text Realtime. Unsupported routes, models, parameters and
backends refuse. Loopback is the default; explicit numeric IPv4/IPv6
network binds are supported. Optional `ZEROGRAVITY_API_KEY` on the host
protects inference, independently of control authentication. Network
listeners log an exposure warning. Use a reachable host address, not a
wildcard, in the client URL; prefer a trusted network or TLS/auth proxy. See the [OpenAI-compatible inference guide](OPENAI.md) for the
actual endpoint matrix, model qualification boundaries and SDK example.
Public serving compatibility and performance qualification are separate work.
See [original-source GPU serving policy](OPENAI.md#original-source-gpu-serving-policy)
for automatic physical cohorts, explicit overrides and ROCm memory
envelopes.
[Resident prefix retention](OPENAI.md#resident-prefix-retention) uses
the same typed CLI/config settings in embedded and attached controls.
Set policy/capacity/idle expiry before loading the model; start/stop
sharing is a separate authenticated listener control. On stop, the
listener joins its own producers and purges only its retained prefixes;
a new listener has a fresh scope. Other sessions remain independent.
Changes to cold model settings require load/reload; changing a running
listener does not resize its model.
[Source projection arithmetic](OPENAI.md#source-projection-arithmetic)
is a separate cold setting: Auto preserves the existing route;
Reference64 is an explicit qualified native ROCm reference partition,
not a cache-sharing switch or a silent numerical default change.

The existing [ordinary benchmark client](OPENAI.md#ordinary-serving-benchmarks)
measures Chat, Responses or raw Completions through this same listener.

### Error diagnostics

HTTP and SSE errors keep their status/code and a safe public message. The
original typed failure remains in-process; missing backends, unsupported
devices, invalid input, resource shortages and malformed artifacts are
distinct. Native and attached Web Logs retain bounded structured failure
metadata (category, code, HTTP status when applicable, measured requested
and available bytes, OS error code when available) without arbitrary
diagnostic text, prompts, paths or credentials.

For trusted local debugging only, explicitly enable diagnostic responses:

```sh
zerogravity config set serve.enable_error_details true
# Or use --enable-error-details on an explicit serve invocation.
```

The listener requires a configured `ZEROGRAVITY_API_KEY` and a valid bearer
credential on the request. It remains loopback-only. Errors before successful
authentication (including framing and connection admission) never reveal
details. Authorized diagnostic responses add an `error.details` object
with the structured metadata and bounded original diagnostic/cause text.
That text can contain internal information: never enable it on a public
or reverse-proxied service intended for untrusted callers. The setting
defaults to false; the browser-safe configuration editor cannot enable it.
Changing the document applies to subsequent listener starts, not the
already-owned listener. To disable:

```sh
zerogravity config set serve.enable_error_details false
```


## Scripts and compatibility

Use `--format json` on supported structured read commands, `--color never`
for plain output and `--quiet` to reduce presentation noise. Generate shell
completion with `zerogravity completion bash` (also zsh, fish and powershell).
Normal help uses canonical subcommands. Existing `devices list`, static
`models`, `inspect PATH`, `run-cache`, provider `pull` forms and explicit
backend run aliases remain available; they are not new execution owners.
On Linux, macOS and Windows, CPU/Qwen builds accept
`run-cache SNAPSHOT_OR_REF --model-file model.gguf` for a verified GGUF in an
existing cache. A missing cache stays missing. Windows requires private local NTFS.
