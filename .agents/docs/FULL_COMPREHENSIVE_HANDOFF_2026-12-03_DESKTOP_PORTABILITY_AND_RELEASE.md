# ZeroGravity — comprehensive desktop portability, release and programmable-stack handoff

Date: 3 December 2026 (Asia/Singapore; 2 December UTC).
Repository: `/home/pvl/spaces/abird/src/zerogravity`, existing `main`.
Source recovery boundary: **`7318982eff7469d06c2e82dc6edee1401335463d`**
(`feat(cache): preserve exact artifact names on APFS and enable macOS acquisition`).
Previous filesystem boundary: `364fb3d0589bd96be309a2e91f01ec7a1db46eab`.
The source boundary has an SSH signature; Git reports U (valid signature,
not established signer trust in the current verification configuration).
The handoff commit is documentation, not another implementation gate.

Purpose: recover the interrupted Darwin cache/CLI work, then preserve the
whole project design, decisions, history, implementation boundaries and
pending work for the next agent. This is a requested navigation snapshot,
not a replacement queue, new source pinning policy or evidence workflow.
[AGENTS.md](../../AGENTS.md), [plan rulebook](../plans/README.md),
[live queue](../plans/TODO.md), owning specifications, current source and
executed results outrank historical prose.

Read §§0–14 first. The [history and current open-work companion](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)
contains the exact 46-commit delta since the last comprehensive recovery,
all retained document paths and the current owning-plan work map. The
[copyable next-agent prompt](NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md)
sets the current delivery order. Earlier documents remain intact; the
30 Nov [native-transfer handoff](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
and [original history/open-work concordance](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
carry the entire beginning-to-196f5e05 design and implementation history,
including decisions that were superseded, rejected experiments and all
pre-existing open work. Read them as part of this handoff, not as competing
continuation instructions.

## 0. Recovery outcome and scope

The user supplied the preceding implementation checkpoint and the interrupted
turn's remaining Clippy/fixture failures. Actual L5 inspection found that the
interrupted turn had already landed as 7318982e. There were no staged,
unstaged or untracked changes at entry, and the durable connector job list
was empty. No reconstruction or second implementation was necessary.
The last two source commits are 364fb3d0 (Darwin filesystem primitives) and
7318982e (exact APFS names, portable acquisition consumers and release smoke).

The initial port shared the Linux/POSIX cache engine, but conservatively
required case-sensitive storage and ASCII paths. That restriction is
superseded by the exact-directory-entry namespace boundary at 7318982e.
The remaining real restrictions are local APFS, ownership enforced,
owner-private cache directories/files, no extended ACL, valid relative
names, and same-volume local import. Do not mistake case-insensitive
support for permission to normalize, merge or overwrite different
authenticated artifact identities.

The source commit records the previously failing feature-dependent Clippy
guards and release fixture corrected. The actual validator now imports
a locally constructed, exact UTF-8 HF-layout auxiliary file, gets the
published Snapshot identity from the CLI receipt, reads that snapshot's
files, rejects case/normalization aliases, verifies the existing bytes,
and exercises cache inventory. It does not infer the snapshot directory
from the input HF commit or claim auxiliary data is a runnable model.

Recovery inspection included the Darwin mount/ACL APIs, stat/open binding,
name checks before mutations, native directory walk, CLI feature gates and
release metadata. On the exact source above the isolated existing
`source cache acquisition` phases and full default-feature CLI compilation
completed with exit 0 (977 passing test executions, zero failures, 22
ignored across 109 Rust suites). They include the existing cache/transaction
and acquisition regressions and strict Clippy. No model payload acquired.
Earlier cross-compilation and artifact test linking for both Mac targets
are retained at their actual scope; native Mac filesystem execution has
not been observed.

The interrupted optimized builds were also completed from exact clean
7318982e source using the existing Nix distributions:
`dist-macos-x86_64`, `dist-macos-aarch64`, `dist-linux-x86_64`.
All three checksums and executable headers were verified. Actual Intel
macOS 53.92 MiB and Apple Silicon 50.44 MiB artifacts link standard Apple
system frameworks (no mandatory external Vulkan SDK dylib); static musl
x86-64 24.95 MiB has no interpreter/NEEDED/RPATH/RUNPATH. The new musl
executable passed the common validator with --cache-smoke, including real
local publication and alias refusal. The Mac artifacts have not been run
on native APFS here; the existing CI native runner check remains open.
Local store outputs (historical, may be garbage-collected):
- /nix/store/csgh3mr2wn73ij55ihvx6lbz743i310b-zerogravity-zerogravity-macos-x86_64-distribution
- /nix/store/395a7gnhqxqznpp9w0paqngxs72nbq1q-zerogravity-zerogravity-macos-aarch64-distribution
- /nix/store/9d1dkbwjrsj9ifba3nbxc8byibinmh4y-zerogravity-zerogravity-linux-x86_64-musl-distribution

Both recovery jobs completed successfully. No additional production code
or test infrastructure was necessary. Full Windows release rebuilds,
Windows cache/acquisition, authenticated desktop native transport and
actual native target execution remain pending.

The prior complete workspace gate was accepted for the earlier assembled
runtime/release batch, not for every subsequent platform change. Run the
complete gate on the next assembled implementation batch as AGENTS.md
requires; do not invent a full-pass claim or repeat every unaffected check.

## 1. Read-first sequence, ownership and execution discipline

1. Read [AGENTS.md](../../AGENTS.md) completely, then the live [plan rulebook](../plans/README.md)
   and [queue](../plans/TODO.md). Read the user-priority
   [platform-and-release/TODO.md](../plans/platform-and-release/TODO.md) first.
2. Read this handoff §§0–14 and its companion. Read the 30 Nov recovery main
   body §§0–14, especially §2–4 (architecture), §7–10 (programmable Service,
   Client and attachment), §11 (performance authority) and §12–14 (open
   lanes, source navigation and discipline). Read its history companion
   original intent, chronology, ownership concordance and historical anchors;
   expand relevant appendices and original specs. The 46 new commits in the
   companion bridge that accepted implementation to 7318982e.
3. Read [programmable-service/TODO.md](../plans/programmable-service/TODO.md),
   [IMPLEMENTATION_PHASES.md](../plans/programmable-service/IMPLEMENTATION_PHASES.md),
   [API_AND_PROTOCOLS.md](../plans/programmable-service/API_AND_PROTOCOLS.md)
   and [COMPOSITION_AND_ADAPTIVE_EXECUTION.md](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
   before changing native transport, provider selection or shared owners.
4. For the next cache/platform work, read
   [MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md),
   [IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md),
   [model-acquisition/TODO.md](../plans/model-acquisition/TODO.md),
   [SECURITY_AND_RELIABILITY.md](SECURITY_AND_RELIABILITY.md),
   [RELEASE_ACCEPTANCE_GATES.md](../plans/RELEASE_ACCEPTANCE_GATES.md) and
   the actual cache/native transport source. Read the precise owning plan
   before working on any other lane.
5. Inspect live `git status --short --branch`, `git log -1`, and any known
   durable jobs. Source HEAD can advance; do not hard-reset to this
   historical checkpoint. Reuse unchanged evidence, inspect failed scopes,
   and do not overwrite unrelated source or staged changes.

**Host policy:** source authoring via dotlink---l5 only, canonical repo path
above, main only. No durable branch or worktree. A1 is execution/testing
only; X2 is the shared AMD execution/testing host. Synchronize exact L5
commits for X2 using verified Git bundles and fast-forward only after
checking the recipient checkout. Preserve all other users' work, device
capacity and process ownership. L5 has been used for approved native build
and bounded CUDA smoke evidence as recorded in Git; follow current host
assignment and capacity rather than treating an old receipt as permission
to launch a new workload. Do not recover/reset hardware or terminate
another process. Preserve the Renoir/gfx90c AMD launch hold.

**User direction:** about 30 minutes per user turn. Finish the next coherent
signed checkpoint and pause. No unsupervised active jobs at the checkpoint.
Prefer simple, elegant, intuitive, composable Rust primitives. Reuse
model-neutral ops, owners and mechanisms across libraries. Static dispatch,
borrowing and zero-cost abstractions where natural; no unnecessary heap
or per-token discovery. When a clean high-performance design is available,
favor it; otherwise clarity and correctness first, optimize measured hot
paths with focused changes. No per-helper acceptance, evidence/receipt
administration or unnecessary test matrix expansion. Work in useful
batches, use existing fixtures, validate behavior/numerics/lifetimes and
actual affected routes. User explicitly requested this comprehensive
handoff, not a mandatory recurring documentation system.

**Repository policy:** root README is user-authored; leave its bytes alone.
Git commits signed; stage only owned explicit paths. No push/tag/publish/
deploy without explicit user confirmation. Normal declared dependencies,
toolchains and Nix realizations are authorized; preserve configured trust,
locks, licensing and isolation. No new model weights or manual SDK installs
outside declared workflow without applicable authorization. No artificial
offline/no-substitution rules for dependency acquisition. Separate
acquisition from execution. Use locked/offline Cargo in the isolated
qualification environment after normal dependency provisioning.

## 2. Original mission and design — from the beginning

The 10 Oct 2026 [master plan](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md),
reviewed 12 Oct as v4.3, is the original design. First reachable Git design
commit is `be95424837deb7919adf34503db71d27d3ad3adb` (13 Oct).
Requirements U-001–U-022 and the publication engineering specification
ES-00–ES-15 preserve the original measurable goals:
[requirements/traceability](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md),
[engineering specification](../../docs/ENGINEERING_SPECIFICATION.md),
[whitepaper](../../docs/WHITEPAPER.md).
The mission is a fast, live-programmable, modular Rust inference stack and
general extensible compute fabric: faithful trained-source semantics,
useful task/model breadth, low latency/high throughput, real physical
efficiency, reliable ownership, security and low extension cost.
Inference first; arbitrary modalities/tasks/training are design ambitions,
not claims of implemented support.

Original distinction: source ecosystem (HF, GitHub, local, etc.), artifact
representation (Safetensors, GGUF, ONNX), model mathematics, physical
backend and optional compiler/provider are different axes. HF and original
Safetensors are primary; verified GGUF and ONNX are useful downstream
representations. Preserve authenticated source, codecs, tensor roles,
geometry, parameter backing and numerical identity; quantized weights
do not become original weights through a shared model name. Prefer Q8/F16
where appropriate; do not silently substitute a Q4 or a different
checkpoint. Existing approved GGUF fixtures remain valid for their own
tests. First native performance campaigns: Qwen3.5 0.8B/2B and Qwen3.8
27B. Gemma 4 and other model/task families need their actual source,
semantic and execution contracts; model catalog metadata is not support.
GPU order historically ROCm/AMD and CUDA/NVIDIA native lanes, later
Vulkan, optional MIGraphX/TensorRT/IREE/ORT. Current user-priority
desktop/release/provider work takes precedence for this continuation,
not a deletion of the existing backend plans.

Four concerns, one fabric:
- Execution fabric owns catalog/lifecycle, admission, placement, scheduling,
  state, pipelines and serving.
- Model crates own family-specific equations, typed semantic regions,
  shapes, finite-precision policy and state effects.
- Shared implementation crates own reusable operators/native kernels,
  mature libraries, capture and optional qualified compiler regions.
- Physical backend owns resources, queues, readiness/completion and capabilities.

Source ingestion authenticates configuration, tokenizer/processor, learned
tensor roles/axes and immutable backing. A canonical ModelProgram/ForwardPlan
expresses semantics/effects. Preparation binds it to real supported
implementations and physical owners. These last two are the enduring
execution representations; provider-local compiler graphs, RIR/KIR and
captures are lowering artifacts, not another canonical IR or interpreter.
No Python model runtime, second scheduler/allocator or per-model backend
engine. Original issuer/prepared object cannot be reconstructed from a
digest. Direct programmatic MIGraphX/TensorRT regions are preferred to
unnecessary ONNX export; independent ONNX interoperability remains possible.
Vulkan is a native backend, not dependent on IREE. Model-neutral primitives
with useful potential may remain dormant after negative performance trials;
remove rejected model-specific selectors/runners, not valid reusable code.

The full original governing specs are preserved:
[modular architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md),
[composition](COMPOSITION_AND_EXTENSION_CONTRACTS.md),
[semantic/compiler refinement](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md),
[minimal execution spine](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md),
[async resource commands](ASYNC_RESOURCE_COMMAND_IR.md),
[state](STATE_CACHE_AND_TRANSACTIONS.md),
[invariants and failures](INVARIANTS_AND_FAILURE_SEMANTICS.md),
[numerics](NUMERICS_QUALITY_AND_BENCHMARKS.md),
[memory](MEMORY_RESIDENCY_AND_IO.md),
[operators](OPERATOR_AND_FUSION_CATALOG.md),
[format/loading](FORMATS_QUANTIZATION_AND_LOADING.md),
[serving/UX](RUNTIME_SERVING_AND_UX.md),
[security](SECURITY_AND_RELIABILITY.md).
All other original docs, October designs, multimodal/distributed/NPU
extensions, quantization, compiler/cost/reuse and performance specifications
are indexed in the companion; no original spec was removed.

## 3. Non-negotiable execution and ownership invariants

- One semantic StateRoot publisher per session. Every required state domain
  (KV, convolution, recurrence and task-specific state) prepares private
  compatible candidates at one causal frontier. Device Ready/Failed is
  not semantic publication. Publish complete root before visible output.
- Cancellation, failure and speculative rejection expose no provisional
  committed output or partial state. Prefix reuse/fork/restore check full
  domain identities, positions, numerical/profile contracts, page/COW
  generations and actual reader lifetimes.
- Actual immutable source/backing/range/lease/generation and original
  queue identities govern access. Shared readers retain actual owners;
  independent mutable sessions stay private.
- One physical ResourceArbiter. Device/provider pools suballocate within
  it. Account source/parameters, persistent compiler/context/modules,
  scratch, code/captures, staging/transfer/synchronization and true overlap.
  UMA/shared backing charged once. Logical eviction, retained charged
  pools and physical driver/OS release are different facts.
- Actual completion allows retirement. Unknown submitted completion
  fences/quarantines affected original owners. Process death is not proof
  of physical retirement; no implicit reclamation or second global budget.
- One fair worker/cohort/scheduler lifecycle. Task control selects stages
  without another tensor/token scheduler. Retaining future stage readers
  does not reserve every future stage's largest workspace simultaneously.
- A supported pre-enqueue capability miss may refuse or select an already
  qualified decomposition; no silent provider/CPU fallback after submission
  failure against the same root. This governs the Flash provider work.
- Ordered attempted delivery is the default. Durable recipes, native
  operation retention, output replay and exactly-once external effects
  differ. Dropped acknowledgement or observer is not permission to replay
  a mutation. Agents/RAG/external side effects stay above the trusted
  computation boundary.

Read the original [engine execution protocol](ENGINE_CORE_EXECUTION_AND_PROTOCOL.md),
[regions/profiles](../plans/pipeline-composition/REGIONS_AND_PROFILES.md),
[shared execution architecture](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md),
[component reuse policy](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)
and [elastic context/residency](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md).
These apply equally to new platform adapters, dynamic runtimes and providers.

## 4. Historical implementation and programmable Service foundation

Do not restart the foundation work. The prior comprehensive packs preserve
Phase 0, original architecture transition, reference/numerical contracts,
model ingestion, physical owners, Phase 1 exit, UX-1–11D, Qwen
source-resident/native serving, OA-4/5/6/7/9/10 and programmable stack
implementation. Historical full packs and exact beginning-to-current
commit ledger through 196f5e05 are linked in the companion.
[Full ordered plan](../plans/FULL_IMPLEMENTATION_PLAN.md) superseded the
older serial backend ordering; current user-priority work below is an
explicit next-lane selection, not a rewrite of the underlying architecture.

PS-F1/F2/F3 bounded native common foundation accepted before this work:
reusable Service/Client on the existing Runtime, native CPU host-text
registration and retained serial composition, typed authoring/preparation,
generation-guarded activation, durable publication, actual source/CPU region
and checkpoint contracts. Do not infer full arbitrary graph, authored model,
adaptive provider selection, whole-task restart/fork or isolated compilation
from these accepted bounded capabilities.

Runtime is the advanced composition root. Service owns app lifecycle,
configuration, management/records/listeners around the original Runtime.
Client is a cheap cloneable native handle, not a second service. Embedded
calls use native calls/channels, not HTTP/serialization or a per-call Tokio
runtime. Borrowed advanced APIs stay valid; owned DTOs for retained/queued
or process-boundary values. The transport decision stays outside hot math.

Service owns accepted management/background work and bounded retained
outcomes. Ordinary foreground run owns the original receipt, reliable
bounded collection and explicit cancel/drain. Client/model/listener view
drops release references/observation, not the original registered object.
Explicit mutations use exact live identities. Accepted native work remains
through MCP/Web/TUI observer disconnect; request-local cleanup is separate.
Service shutdown stops admission, cancels/joins work, retires original
resources and reports cleanup errors. Embedded process exit is not silently
turned into a daemon. Exact host selection and authorization are not
tenant isolation. No replay of mutations on reconnect.

Existing MCP observation-only default, restricted grants/scopes, exact
schemas, stdio/private loopback HTTP bearer, native Unix HTTP/peer auth,
bounded original-ring SSE and retained operations are the same owned
boundary. Observation, private detail, mutation and activation are separate
fixed grants. Resolve grants before dispatch; identifiers are not access
tokens. Public OAuth/TLS, remote transport and broad multi-tenant authority
remain separate open work. Source paths, prompt/token/tensor details and
diagnostic causes require actual allowed disclosure.

Prior accepted 30 Nov native transfer boundary 196f5e05: original native
download slot; exact Service/download reference; separate read and
control_download grant; acknowledged pause/resume/cancel; typed stale/
terminal/conflict refusals; closed Service distinct; no replay of mutation
or second acquisition executor. Attached Web/SDK/MCP project the original
operation. The prior comprehensive gate was 3,094 passing executions,
0 failures, 126 ignored across 369 Rust suites; see its §0 for actual
qualification scope, not a latest-source full-gate claim.

## 5. Post-30-Nov native attachment, UI, discovery and serving changes

The entire post-handoff chronology (46 commits, exact full IDs/messages)
is in the companion. The following is the design/behavior bridge;
[programmable-service TODO](../plans/programmable-service/TODO.md)
and [CLI UX specifications](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)
hold the original acceptance details. Do not reimplement completed work.

- e62d24d8: prior comprehensive handoff finalized; all pre-existing original
  docs retained.
- 04afb525: TUI attachment and serialized attach-or-embed shared with Web
  through original endpoint/Service ownership. Explicit connect/embedded,
  no local fallback on live owner/auth/version/busy errors. Original lock
  remains until joined shutdown.
- d4b5b16c: attached Models/Devices, fixed-host cache observations,
  configured/cached exact loading and original maintenance; bounded cold
  reader joined on cancellation, stale selection invalidated by typed
  completion; accepted management persists after observer exits.
- 21b0e6e0, af9d85e4: fixed-host source/catalog browsing and pinned metadata,
  exact source document editing with conflict detection, preserve hidden
  local roots and private paths; no client-local policies.
- c823d096, 21a4fd71: attached transfer/checkpoint/active download controls,
  exact Service/download identity, explicit preview and confirmed pull
  using original host acquisition, no local engine in a thin client.
- 17b5a2f2: named Profiles manage host namespace; edit inactive named
  profiles, protect host/default, no accidental activation.
- 6168c765, bca810c8: owned SDK exact-host foreground runs and collected
  output; reserve host collector before admission, separate cancellation
  from original terminal receipt, drain results even if caller not polling.
- 7fe22422, 85565b75: portable metadata reader across producer/client feature
  combinations, region/preparation/checkpoint/authoring views with grants;
  one-shot reviewed named profile run without changing host activation.
  Backend/device overrides and artifact streams remain open.
- 7d35f137: authorized dev debug info trim to line tables; do not revert
  that earlier user change.
- e0387e0d: UX-11D recovery archive retained.
- 393897f1, 3cfe2274: NixOS unbound Cargo-host diagnostics and explicit
  Web listener addresses. Web defaults loopback:8080, explicit port zero
  lets OS choose; Host/Origin checked against actual socket destination,
  not wildcard. No silent wider exposure or auth weakening.
- 90fc414a, 37b66ebc, 67f8c4b3: Discover simplified, local Back/filter
  history, explicit reviewed provider online search, observed repo facts
  before acquisition; parse GGUF split names; variant tag is exact selection
  through original preview/publish path, no stale consent or downgrade.
- 8bd7444c, b93d3185, 5590a59c, a9b34629, ca7e6ef8, c728872b:
  Pi-compatible text discovery/digest IDs, observed model names and token
  limits, optional cache/no-reasoning hints without enabling storage/tools/
  reasoning semantics, direct extent checks; Serve pane Start/Stop; restore
  official Qwen 0.8B pulls and repository-row download actions; stale Pi
  model entries documented. Actual supported OpenAI-compatible routes are
  capability-bound; no general claim of tools/media/training.
- ec2ca7ee: user's TUI corruption during model load (cleared on resize)
  fixed by routing startup/runtime/service/pipeline diagnostics and
  smart-config decisions to existing operational logs and explicit sinks,
  not uncaptured stdout/stderr while owning the terminal. Keep worker
  retirement diagnostics with caller and interactive flush errors off
  stderr. Preserve model log history/filtering and sink isolation.
- fa23ca80: user explicitly requested 0.0.0.0 inference HTTP serving.
  Numeric IPv4/IPv6 explicit bind now works in SDK/CLI/TUI/Web/authorized
  native controls, default loopback retained. Exact listener ownership,
  host-selected inference authentication, local-only diagnostics and
  exposure advisories preserved. Wildcard bind is not a wildcard auth
  grant. Distinguish public inference listener from private native/MCP
  ownership and Web controls.

General UX priorities remain provider-first HF/GitHub/local discovery,
explicit load/run/backend/device selection, clear TTFT/TPS and per-layer
placement, log/debug metadata, mouse/resize/scroll and theme support,
one native service shared across CLI/TUI/Web/SDK/MCP. The live
[CLI lifecycle UX spec](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)
and [live model performance](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)
cover details and remaining work. Preserve the earlier website/README
branding decisions; root README changes require user direction.

## 6. Runtime discovery, native embedding and NixOS ABI

User issue: plain executable outside nix develop did not discover installed
GPU SDKs. The solution evolved from e3d5b4b9's immutable child-launch
overlay to d77d45d5's direct process loader integration. The former CLI
re-exec is superseded; do not reintroduce it as the default path.

[`zerogravity-platform`](../../crates/zerogravity-platform/src/lib.rs)
owns Linux cold SDK discovery/selection below backend/SDK layers.
[`environment.rs`](../../crates/zerogravity-platform/src/environment.rs)
contains RuntimeManifest, RuntimeEnvironment, LibraryFamily,
configure_runtime, selected_runtime and library_candidates. The facade
exports the reusable devices API. Configuration is process-scoped because
vendor bindings cache handles/symbols. Runtime construction stays cold.
Explicit trusted configuration before first lookup can select paths;
subsequent conflicting configure is refused. Lazy discovery uses OnceLock,
immutable selection, no global environment mutation. Optional child
apply_to overlay remains for actual subprocesses, not SDK requirement.

Discovery respects explicit SDK/loader overrides and compatible packaged
manifest, standard vendor roots (/usr/local/cuda, /opt/cuda, /opt/rocm,
distribution headers, tools on PATH), active Nix system/user profiles and
local closure metadata. Do not enumerate the entire /nix/store or mix
multiple installed CUDA/ROCm families. Nix split outputs need coherent
runtime/compiler/headers/CCCL/device-bitcode/math libraries. Host driver
paths including /run/opengl-driver/lib, not toolkit driver stubs. Known
sonames fall back to normal OS loader when no selected path exists.
Absolute selected candidates, canonical identities and explicit refusal
on incompatible files. No extra glibc injected into an existing process.

Pinned open-source patches (cudarc, cubecl-hip-sys, ash and existing
CubeCL CUDA/HIP/WGPU owners) consume the same selection. Preserve
upstream source provenance/license notices. Actual CUDA driver/NVRTC,
HIP/HIPRTC, rocBLAS, Vulkan and NVML call sites use resolved candidates;
existing binding owners retain native handles. Minimum symbols and real
loader errors captured for diagnostics; file existence/compiled feature,
loader availability, device observation, model/route support and physical
qualification are independent facts. SDK process must be able to coexist
with other GPU users; no runtime version switch under retained contexts.
Vendors permit in-process embedding; redistribution/license policy is
separate. Windows/macOS runtime discovery still needs actual platform
coverage; Linux resolver is not a claim of desktop autodiscovery parity.

Nix native package pins its compatible SDK closure (CUDA 12.9 / ROCm 7.2.3
at tested boundary). [Native runtime manifest/wrapper](../../nix/gpu-runtime.nix)
and [native package](../../nix/native.nix) supply actual libraries and
host driver access. e2ee3a3f added installed launcher AND direct ELF
verification with all SDK overrides removed; source integrity includes
the platform crate in Crane dependency sources. This proves loading
without device execution. Physical package smoke: L5 RTX3060
Qwen3.5-0.8B 9 prompt/2 output, context512, baseline GPU memory returned;
X2 exact checksummed d77d45d5 ELF, PCI 0000:c6:00.0, context512,
source 2 tokens and native numerical 4 tokens, joined resource retirement
(within observed VRAM variance). Existing authorized model only.
Raw full-feature Cargo binary also discovered active Nix CUDA13.5 and
ROCm7.2.4 split outputs without manifest/development environment; actual
CUDA inference and Vulkan loader passed. Newer ROCm LLVM dependencies
required GLIBC_2.44 in a glibc2.42 process, so actual loader refused.
This is a real host ABI mismatch, not missing installation/discovery.
Use a compatible native closure or separate compatible process; do not
mix libc versions or bypass ABI checks. A foreign GNU ELF on NixOS may
need nix-ld or its native package to supply its interpreter before any
in-process discovery can run.

Accepted history: e3d5b4b9, d77d45d5, e2ee3a3f, ec7f65b2, 9ec020c0,
0fe7aa5e, 83a39f9d, a2fb41d0, e11f5b00. Source and original commit
messages are preserved in the companion. The assembled earlier gate
passed across original run and resumed phases; the phase selector
preserves command sequence, failure/loopback semantics and default full
coverage. It is solely a way to resume bounded execution; do not turn
it into dozens of acceptance gates. [Development guide](../../docs/DEVELOPMENT.md)
and [CLI guide](../../docs/CLI.md) document actual runtime and installer use.

## 7. Full release pipeline — rationale, current features and qualification

User asked to follow ../dotlink's full Windows/Linux/macOS release approach.
We retain one Nix/Cargo source/build authority, expand all actual backend
features independently of architecture, and validate the exact release
artifact. GNU/glibc primary Linux to allow vendor libraries; static musl
explicit portable CPU, never silently downgrade. User explicitly reversed
the proposed HIP-on-Windows-ARM64 compilation: **no HIP/ROCm on Windows
ARM64** until user changes policy; Windows x86-64 keeps HIP. macOS Vulkan
uses an installed compatible Metal-backed portability driver/loader;
native Metal is separate future implementation.

Current source build selections (not physical/model qualification):

| Target | CPU | CUDA | HIP | Vulkan | Product scope at 7318982e |
| --- | --- | --- | --- | --- | --- |
| Linux GNU x86-64 | yes | yes | yes | yes | all production features, Qwen + Gemma model contracts, cache/acquisition/serve/native/MCP/TUI/Web |
| Linux GNU ARM64 | yes | yes | yes | yes | same compiled features; source/physical backend support still capability-bound |
| Linux static musl x86-64 and ARM64 | yes | no | no | no | Qwen + complete shared product profile; Gemma expansion deferred |
| Windows x86-64 | yes | yes | yes | yes | Qwen, TUI/Web, standalone serve; actual cache/acquisition and native attachment not ported |
| Windows ARM64 | yes | yes | **no** | yes | same portable product scope; no AMD vendor HIP claim |
| macOS x86-64 and ARM64 | yes | no | no | yes | Qwen, TUI/Web, standalone serve, cache/acquisition; native transport and CLI MCP host still open |

A Cargo flag (e.g. cache pulled by model-qwen35) does not prove its
platform-gated implementation exists. Compiled GPU flags likewise do
not prove the Linux-specific source-resident CUDA/HIP model routes
work on Windows, or that macOS has qualified Vulkan model execution.
Gemma model contracts already in GNU `all-models`; its independent CPU/HIP
candidate features and ordinary execution acceptance remain distinct.
The optional FlashAttention/FlashInfer static build flags are not default
yet; see §11. Native Metal not implemented.

Current owners:
[`nix/workspace.nix`](../../nix/workspace.nix) common CPU baseline,
[`nix/cross.nix`](../../nix/cross.nix) common extraFeatures,
[`nix/release.nix`](../../nix/release.nix) exact target matrix,
[`zerogravity-cli/Cargo.toml`](../../crates/zerogravity-cli/Cargo.toml)
product = acquisition,serve,native,mcp,tui,web; independent models and
backends; all = all-models,all-backends,product. Linux GNU builder
[`scripts/build-linux-release.sh`](../../scripts/build-linux-release.sh)
uses all for both architectures, Debian12 glibc2.36 baseline, normal
optimized profile, required interpreter, GLIBC bounds, no build-local
RPATH/RUNPATH or mandatory GPU DT_NEEDED. Nix release targets build
static musl plus four desktop cross outputs; local release-all aggregate
uses same per-target outputs and release-metadata.
[`build-binaries.yml`](../../.github/workflows/build-binaries.yml)
runs quality on PR/main/manual/tag, six independent Nix build jobs and
two Debian GNU native build jobs. Native startup matrix downloads exact
cross artifact, verifies SHA256 and actual ELF/PE/Mach-O arch not just
runner arch (avoid transparent emulation), exact workspace version,
compiled backend report and cold missing-SDK behavior.
Cache smoke applies to Linux/macOS, Windows syntax check remains.
Eight binary/checksum pairs plus VERSION/PLATFORMS.txt required for
matching version-tag release, never overwrite an existing release.
Actual native runner execution still not observed here. No push/tag or
release publication. [Installer](../../install.sh) defaults GNU; explicit
ZEROGRAVITY_LINUX_ABI=musl chooses static CPU, no silent substitute.
PowerShell installer stays separate. Signing/notarization remain open.

Historical qualification (pre-latest-portability source):
- 71253da5: optimized x86-64 GNU built in digest-pinned official Rust1.95
  Bookworm root with locked offline Cargo; GLIBC_2.35, GCC_4.2.0,
  libc/libm/libgcc_s/loader startup only; glibc2.36 supported baseline.
  ABI, startup, installer, checksum passed, no physical GNU GPU claim.
  Ordinary build dependency acquisition via trusted Nix; official
  image digest+TLS content verification distinct from publisher signature.
  No host trust weakening. Earlier rootless daemon/APT privilege and
  mount restrictions are historical provisioning issues, not new source gates.
- be286d5c, f210cce6: expand Linux ARM64 GPU flags, Windows x86-64 CUDA/HIP/
  Vulkan, Windows ARM64 CUDA/Vulkan, both Mac Vulkan. Fix target windres
  adapter in existing toolchains, macOS dynamic Vulkan not build-time SDK
  requirement, Linux-only captured/source modules guarded, ARM unsigned
  C-char ABI fixed in CUDA PCI/HIP code-object paths without temporary copy.
  Full-feature GNU x86-64 and ARM64 checks passed.
- 59588afd: optimized ARM64 GNU linked against official Bookworm ARM64
  sysroot with Clang/LLD/Rust1.95; GLIBC_2.34, standard interpreter,
  no RPATH/GPU startup imports, checksum and SDK-free version/help/doctor
  under QEMU. This is emulated ABI validation, not native ARM host result.
  ARM64 static musl under QEMU and Windows x86-64 Wine cold startup passed.
- ae5996d5: independent per-target CI jobs (large closure vs hosted runner
  storage), shared metadata, same dist outputs. f080a156: all eight
  same-Rust-source optimized artifacts assembled, headers/checksums passed;
  refreshed GNU x86 installer, both musl and Windows Wine startup, local
  stubbed publisher accepted complete asset set and rejected missing
  artifact/wrong tag. Historical local directory
  target/runtime-validation/release-0.1.0-ae5996d5/ is not latest source.
- 3dca80ae: shared product profile enabled in both static musl builds.
  No interpreter or shared-library imports; actual native daemon joined
  shutdown, embedded MCP stdio, cache listing, offline acquisition
  preview on both (ARM64 QEMU); existing approved x86-64 GGUF generated
  tokens and HTTP chat completion with joined retirement. Original Qwen
  Safetensors CPU CLI route refused; do not claim CPU original-source
  execution or Gemma production parity.

Keep physical Nix CUDA/ROCm evidence separate from these GNU/desktop build
and startup results. Rebuild affected final distributions after the
product/provider/platform changes, run the real GitHub matrix only when
authorized to push. No new pipeline solely to repeat local builds.

## 8. Shared desktop admission and cancellation (a1effdd9)

Before cache portability, standalone serving was enabled on both Mac and
Windows architectures by adding small native cold host observation and
foreground cancellation operations, reusing the same Service/Runtime and
interactive owners. Inspect
[`host_memory.rs`](../../crates/zerogravity-core/src/resource_arbiter/host_memory.rs)
and its [macos](../../crates/zerogravity-core/src/resource_arbiter/host_memory/macos.rs)
and [windows](../../crates/zerogravity-core/src/resource_arbiter/host_memory/windows.rs)
implementations. Linux keeps its existing host/cgroup-v2 ancestry logic.
Darwin uses hw.memsize, Mach VM free/inactive counters, page size and
releases the host send right; finite RLIMIT_AS/DATA or inaccessible
observations fail unknown. Windows GlobalMemoryStatusEx physical/commit
bounds, IsProcessInJob; nested job ancestry is not assumed free memory,
unknown job limits fail closed. No invented budget when constraints
cannot be observed. Keep actual allocation/admission and lifetime accounting
in original ResourceArbiter, not separate OS-specific runtime.

[`signals.rs`](../../crates/zerogravity-cli/src/signals.rs) shared scoped
foreground cancellation reused by control_host/serve/shutdown and other
existing process owners. Unix SIGINT/SIGTERM and terminal SIGHUP flags;
Windows console CTRL_C/CTRL_BREAK guarded callback requests cancellation,
does not claim forced process close/logoff/OS termination can join.
Preserve registration lifetime and joined actual Service shutdown.
No SDK-global signal policy or hot-path locking.

Linux tests/Clippy and four desktop core checks passed at that boundary.
Both optimized Mac serving builds completed; Windows x86-64 CPU serving
compile passed, full optimized Windows retries stopped at turn deadline.
Ad hoc Windows debug link lacked MinGW pthread archive search path;
fix standard declared cross build, do not add mandatory external runtime
or remove lifecycle guarantees. Native Windows/macOS execution remains
open. The cache/transport ports below extend, not replace, these primitives.

## 9. Darwin artifact/cache implementation — current recovered boundary

Source entry points:
[`artifacts/cache/mod.rs`](../../crates/zerogravity-artifacts/src/cache/mod.rs),
[`paths.rs`](../../crates/zerogravity-artifacts/src/cache/paths.rs),
[`paths/macos.rs`](../../crates/zerogravity-artifacts/src/cache/paths/macos.rs),
[`paths/namespace.rs`](../../crates/zerogravity-artifacts/src/cache/paths/namespace.rs),
[`store.rs`](../../crates/zerogravity-artifacts/src/cache/store.rs),
[`import_hf/source.rs`](../../crates/zerogravity-artifacts/src/cache/import_hf/source.rs),
[`maintenance.rs`](../../crates/zerogravity-artifacts/src/cache/maintenance.rs),
[`manifest.rs`](../../crates/zerogravity-artifacts/src/cache/manifest.rs).
Use original cache/leases/by-name/partials/provenance/acquisition owners
rather than a new filesystem cache layout. Source identity and lifecycle
are not OS-specific. See the immutable-sharded-source and acquisition
specs linked in §1.

364fb3d0 implemented descriptor-relative POSIX operations on Darwin:
- RootDir opened absolute, normal components from root with NOFOLLOW,
  pins original inode capability; do not resolve descriptor back into
  mutable pathname or follow symlink aliases. XDG absolute base or
  absolute HOME fallback under abird/zerogravity/models.
- One native stat_identity conversion; native filesystem identity and
  named no-follow mount observation. Linux statx mount ID retained;
  Darwin fstatfs/fsid and getattrlistat ATTR_CMN_FSID. Refuse crossing
  mount/volume boundary for operations requiring same backing.
- Local APFS, ownership enforced, root/owned dirs mode0700, regular
  owned files mode0400/0600, nonzero link counts. Darwin filesec/fstatx
  and explicit ACL property query, inode64 on Intel; fail closed when
  verification unavailable or extended ACL present. POSIX mode bits
  alone are not sufficient. Metadata-only import handles preserve
  symlink-own identity, native locks, immutable content and atomic
  link/no-replace/exchange publication.
- Initial conservative case-sensitive ASCII restriction only; superseded
  by 7318982e. No new separate macOS cache engine/dependency versions.

7318982e exact namespace:
APFS preserves directory-entry spelling but lookup may equate distinct
case/Unicode forms. Manifest paths/digests/provenance remain their exact
source bytes. Do not lower-case, Unicode normalize or use vnode path
name to guess a directory entry (hard links can have multiple names).
The macOS cache::fs adapter uses native Dir::read_from independent
cursor to compare exact flat CStr bytes after successful stat/open.
Lookup alias is EINVAL (invalid binding), not ENOENT (may create).
Bounded MAX_NODES; no unbounded scans, no new copy of payload data.
openat refuses unverified truncate unless exclusive create, verifies
named stat vs opened inode dev/ino. unlink/link/readlink/rename check
source exact binding; non-replace destination kernel exclusive,
replace/exchange verifies existing destination spelling, not guessing
normalized aliases. Native no-replace/exchange remains authority for
publication. Source/root mode and volume policy preserved. Directory
inventory already has actual enumeration and inode binding checks, so
it retains direct native operations rather than O(n^2) re-enumerating
every child. Linux cache::fs remains direct rustix; no Darwin scanning
on Linux. Cold metadata checks outside payload copy/inference.
Same-UID uncooperative writers can mutate opened inodes; private cache
is not OS immutability or same-user hostile sandbox. Actual copy/
executable verification still necessary. Do not claim atomic kernel
spelling enforcement beyond the admitted ownership/cooperation contract.

The commit broadens existing POSIX cache/acquisition callers in artifact
crate, Qwen source/reference CPU support, facade authoring, cache/load/
prepare, Service operations, client adapter/DTOs, MCP schemas, CLI,
TUI/Web, discovery, output/log ring and tests. Broadening cache cfg
does not authorize Linux-only source-exact GPU routes, native transport
or CLI MCP hosting. Verify owner guards at actual callsites; do not
replace every Linux cfg with generic Unix. Model original source auto
route still needs eligible compiled GPU; approved acquired GGUF CPU
route is distinct. Cache/auxiliary import does not establish runnable
model capability. Windows remains outside actual POSIX cache scope.

Existing Mac unit test exact_apfs_names_preserve_hardlinks_and_refuse_alias_mutation
checks exact path behavior and mutation; new common release validator
validates actual local HF-layout publication and case/NFD alias refusal
with temporary private cache and exact receipt Snapshot ID. No model
download. Linux artifact/cache/acquisition tests and Clippy pass;
Mac cross-linking is not native filesystem qualification. The actual
GitHub runner cache smoke is important: macOS temp root resolved without
symlink, exact spelling, owner enforced, local APFS/ACL, directory sync,
real alias refusal. If it fails, inspect precise reason, not bypass ACL,
mount, exact name or atomic publication checks.

## 10. Next desktop product parity batch

Current immediate continuation: complete real remaining desktop platform
primitives and product parity under the live platform-and-release owner,
with applicable unfinished optimized builds/native target checks.
Do not repeat accepted APFS implementation. Avoid all-or-nothing full
release builds after every helper; use target compilation and existing
behavior fixtures to diagnose real failures, then assemble coherent batch.
Prior signed `7318982e` is the recovered source, not a new permanent pin.

**Windows cache/acquisition:** inspect current POSIX descriptor seam,
separate minimal truly OS-specific operations only. Preserve exact
source/path semantics (case-insensitive and Unicode filesystem lookup
is not canonical artifact identity), handle-relative traversal, reparse/
symlink and mount/volume checks, private ownership/access, original
stable file identity, exclusive creation, immutable bytes/hash, locks,
durable sync and atomic no-replace/replace/exchange semantics. Windows
ACL/DACL/token identity, reparse points, delete-sharing and file rename
semantics need real API evaluation. Do not presume a POSIX exchange
primitive exists on Windows or implement an unsafe path-based
rename/copy fallback; keep unsupported operation explicit until a
correct small ownership primitive exists. Reuse the shared cache engine,
acquisition readers, manifest, store and maintenance lifecycle. Path/
namespace checks happen on cold IO, not inference. Enable release
acquisition only when actual route and existing fixtures are correct.
No new Windows cache engine, no alternate cache root.

**Authenticated local attachment:** existing
[`native/endpoint.rs`](../../crates/zerogravity/src/native/endpoint.rs),
[`native/connection.rs`](../../crates/zerogravity/src/native/connection.rs),
[`native/server.rs`](../../crates/zerogravity/src/native/server.rs),
[`native/runs.rs`](../../crates/zerogravity/src/native/runs.rs),
[`process_host.rs`](../../crates/zerogravity-cli/src/process_host.rs),
[`process_host/ui.rs`](../../crates/zerogravity-cli/src/process_host/ui.rs),
[`client/control.rs`](../../crates/zerogravity/src/client/control.rs)
and Service/ControlClient/wire/grant contracts are the owners. Native
module presently Linux-gated. Preserve single foreground owner and
serialized attach-or-embed, private endpoint/discovery lock, same live
Service identity, peer authority, exact protocol/version/DTO validation,
bounded joined handlers and cleanup, original event/run/download ownership.
Mac Unix socket with real peer credentials and Windows local named
pipe/private peer security are plausible transport primitives; choose
only after inspecting native APIs/lifetime constraints. Not yet
implemented decisions. Do not substitute unauthenticated localhost TCP
or make public Web/inference auth the private native contract.
Keep one request/response/control protocol and native Client projection;
no per-operator serialization, no second executor, no duplicate
Service/MCP server. MCP SDK already portable; desktop CLI hosting,
endpoint ownership and joined cancellation need actual integration.
Enable full product profile on Windows/macOS after existing owners
are supported, preserving platform-specific GPU limits.

Native target access is currently limited; cross-build/QEMU/Wine
qualification is not physical desktop GPU or actual native filesystem/
peer-auth evidence. Use the existing GitHub native runner matrix
for real platform startup and lifecycle checks when user authorizes
push. Do not start a new CI system. Use applicable accepted existing
tests; track concrete remaining unsupported scopes rather than
pretend compilation proves them.

## 11. Optional CUDA attention providers — approved redesign, not yet landed

User explicitly requested default FlashAttention/FlashInfer support and
fixing incorrectly coupled compiled availability/runtime selection.
Complete desktop product primitives first, then this batch, then dynamic
musl Vulkan, finally Gemma 4.

Current source:
[`attention_provider.rs`](../../crates/zerogravity-gpu/src/attention_provider.rs)
has model-neutral AttentionProvider and AttentionProviderPlan with prefill/
decode choices, built-in plus feature-gated FlashAttentionFa2 and
FlashInferDecode. Existing compiled routes are narrow BF16/head-256 and
FlashInfer single-request decode; do not label as arbitrary model/
shape/provider support. Inspect
[`resident_program/cuda_forward/cold.rs`](../../crates/zerogravity-gpu/src/resident_program/cuda_forward/cold.rs),
[`attention.rs`](../../crates/zerogravity-gpu/src/resident_program/cuda_forward/attention.rs),
vendor [`cubecl-cuda/build.rs`](../../crates/zerogravity-gpu/vendor/cubecl-cuda/build.rs)
and actual queue/provider bindings before change. CLI/facade/GPU opt-in
cuda-flash-attn and cuda-flashinfer currently require pinned external
source trees and nvcc to compile CUDA/C++ bridge static archives,
with mandatory cudart/stdc++ linkage. Current compile flags also select
the optional provider in cold preparation instead of independent
availability/policy. Enabling those flags blindly breaks SDK-free release
startup and can incorrectly replace the built-in route.

Approved design direction:
- Separate compiled provider integration, compatible artifact/runtime
  availability, prepared provider selection, device/shape/numerical
  capability and physical qualification. Default CUDA distribution includes
  support for optional providers; no mandatory vendor CUDA/C++ shared
  dependencies at executable startup. CPU-only and missing optional
  providers remain usable.
- Reuse existing AttentionProviderPlan and original source/math/queue/
  state/physical resource owners. Resolve and retain compatible precompiled
  provider library or kernel assets at cold preparation. Prefer smallest
  practical native/library boundary (versioned ABI and exact capabilities,
  retained handle) over a new framework; exact packaging mechanism to
  be selected after inspecting vendor bridges/licenses/builds. Preserve
  provenance and source license obligations, do not redistribute SDKs
  indiscriminately. No Python/PyTorch in production execution.
- Built-in provider remains supported; preselect separately per phase
  according to actual compatibility/numerical contract and policy.
  Refuse unsupported shape/device/ABI before allocation/submission; price
  only selected scratch and persistent state in existing ResourceArbiter.
  No fallback after a submitted failure. Do not silently change numerical
  policy or route on transient errors.
- Cold handles/symbols and prepared plan retained across actual readers,
  queue completion and retirement; no per-token loader or allocation,
  no repeated device feature checks in hot loop, no additional scheduler.
  Use existing qualification/numerical/source/device tests and targeted
  measured comparisons. Compiled flag, dlopen and physical supported
  inference are separate. Negative performance trial may reject selector
  while retaining reusable primitive.
- Default release feature set and packaging must preserve GPU SDK-free
  startup across GNU and supported Windows targets; Windows ARM64
  continues without HIP. No claim that every vendor provider supports
  every architecture. Existing optional provider flags remain explicit
  until actually decoupled.

The detailed existing GPU performance/reuse plans remain:
[cpu-gpu-optimization/TODO.md](../plans/cpu-gpu-optimization/TODO.md),
[BACKEND_PARITY.md](../plans/cpu-gpu-optimization/BACKEND_PARITY.md),
[serving-and-speculation/TODO.md](../plans/serving-and-speculation/TODO.md),
[PROFILE_POLICY_AND_COMPONENT_REUSE.md](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md).
Do not replace these with a new attention-specific engine or repeat
all previous benchmarks.

## 12. Dynamic musl Vulkan, GNU GPU service, and Gemma 4 last

Static musl is intentionally CPU-only; ordinary fully static musl does not
support dlopen of the external Vulkan driver/loader stack, and standard
CUDA/ROCm vendor libraries target glibc. Compiling Rust bindings alone
does not make vendor libraries ABI-compatible. Dynamic musl with compatible
native musl Vulkan loader/Mesa/ICD (e.g. Alpine ecosystem) is viable.
Approved direction: add separate dynamic musl Vulkan builds on both
architectures; full portable product profile; distinguish dynamic
interpreter/runtime prerequisites from dependency-free static musl.
Choose explicit artifact/installer naming when implementing (not yet fixed);
no implicit ABI downgrade, no replacement of existing GNU/static names.
Validate actual dynamic-musl ELF/load path and supported Vulkan runtime/
model/device, not just compiled feature flags. Keep absent libraries
diagnosed cleanly. Static musl remains CPU + full product.

For CUDA/HIP on musl hosts use existing native Service/Client attachment
to a compatible GNU GPU process, or GNU binary/native Nix package where
appropriate. We do not add a special GPU worker protocol or load a
second libc into the same process. All weights, tensors, KV/cache,
operators, scheduling and resource ownership stay in the GNU host.
Management/request boundaries only cross IPC; no per-kernel IPC.
Compatible ELF loader, SDK closure, peer auth, existing Service identity
and original grants still required. This is the existing live programmable
stack, not new musl-specific inference system.

Gemma 4 comes **last** in this user-priority batch. Include model feature
consistently across eligible distributions once preceding product/
platform/provider work lands. GNU all-models already selects Gemma
contracts; separate gemma4-cpu-candidate and gemma4-hip-resident-candidate
and task features are not production acceptance by themselves.
Use [model-execution/TODO.md](../plans/model-execution/TODO.md),
[multimodal/TODO.md](../plans/multimodal/TODO.md),
[numerics-and-context/TODO.md](../plans/numerics-and-context/TODO.md)
and model-gemma4 crate actual source. Keep family semantics separate,
reuse native operators/StateRoot/arbiter/service, actual authorized
source and reference/numerical tests. Do not claim audio/multimodal
or production execution merely from catalog/contracts/candidate feature.
No new unauthorized model download. Direct Metal remains a later
first-class backend; Vulkan-to-Metal is not native Metal support.

## 13. Other remaining lanes and preserved historical work

Do not let this user-priority continuation erase other active plans.
The companion indexes every current plan and its actual open work.
Read the original owning TODO before executing any lane.
The detailed prior 30 Nov handoff §12 and its full history companion
preserve original open items and rejected/superseded experiments.
Current owner queue/plan text overrides older snapshots.

- PS-M: broader backend/device override/handle parity, portable
  artifact streams and original-owner invalidations, public OAuth/TLS
  and optional remote extensions. Desktop native transport belongs
  with the current platform parity work; not a new auth stack.
- PS-C1/C2: actual useful bounded typed acyclic text fan-out/join/format
  task and complete useful source-bound authored model through normal
  catalog/load/run/serve. PS-K1/K2: requested/prepared/executed provenance
  and real multi-operation region replacement. PS-E1/E2: actual recorded
  workload trials and finite qualified native selection. PS-S: full
  task/session restart/resume/fork after complete state/RNG/input/output
  frontier codecs. PS-X: actual isolated compilation/trial with
  parent-authoritative resource IPC and retirement. Read exact
  [phases](../plans/programmable-service/IMPLEMENTATION_PHASES.md).
- ROCm Phase 3 and CUDA Phase 4: ready independent native correctness,
  state, ownership and performance campaigns; preserve original source
  comparisons, vLLM pinned baseline and real device envelope. Previously
  accepted X2 0.8B/2B/27B C1/C8, native public cells/32K context,
  source/numerical state and fused cohorts according to owning plan;
  further temporal/GDN/attention, ragged/refill, full all-state domains,
  matched concurrency and optimized parity remain open. No generic
  performance claim from small smoke. See
  [backend parity](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)
  and [serving](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md).
- Original-ledger elasticity, demand-aware fair admission, pool growth/
  trim, direct paging/streaming/residency remain in
  [memory-and-streaming](../plans/memory-and-streaming/TODO.md).
- Vulkan Phase 5 full real-model correctness/feature/performance parity;
  optional concrete MIGraphX/TensorRT/IREE/ORT Phase 6 remain later
  native-campaign priority. Compiled platform expansion and optional
  provider availability are not completion of either lane.
- Model breadth, OA serving compatibility, training seam, distributed/
  multimodal/NPU, security/release/SBOM/fuzzing, compatibility/extension
  drills, shared effective configuration and replacement/old-reader
  retirement retain all owning plan items and explicit holds. No
  arbitrary model inference or external tool side effects authorized by
  an architectural seam.

Original publication engineering specs, actual model/reference source
and historical decisions are preserved, with direct links in companion.
Do not interpret archived open markers as new authority; live plan and
source decide which old item is already satisfied. Prior work on failed
A/Bs and dormant reusable primitives must survive.

## 14. Practical continuation and validation

Source navigation for this turn is §§6–12. For original architecture,
SDK/Service/client/authoring/prepare/physical execution owners read
30 Nov handoff §13, and the exact current owning specs. Useful commands
from canonical L5 repo (not extra required evidence workflow):

~~~sh
git status --short --branch
git log -1 --format='%H %s [%G?]'
git log --reverse --oneline 196f5e05..HEAD
git show 7318982e
bash scripts/check.sh --list-phases
~~~

Do not use a dated SHA as new dependency/source restriction. Normal
declared acquisition can occur before isolated execution. Run existing
validation with actual private network namespace as needed:

~~~sh
CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 \
bwrap --unshare-net --bind / / --dev-bind /dev /dev -- \
python3 scripts/native-gpu.py --require-private-network -- \
bash scripts/check.sh --phase source --phase cache --phase acquisition
~~~

For full assembled gate omit --phase. The native-gpu harness checks
loopback-only private namespace differing from PID1 and no inherited
sockets; never bypass. Control Cargo build jobs/runtime thread budgets,
shared GPU/memory/disk, use already authorized models only. Current
portable startup validator:
[`scripts/check-cli-startup.py`](../../scripts/check-cli-startup.py)
with --arch, --workspace Cargo.toml, --gpu-backends, --verify-checksum,
--cache-smoke as applicable. Native Nix check and installer/ABI commands
in [DEVELOPMENT.md](../../docs/DEVELOPMENT.md). Ordinary Nix build
per-target outputs; check prior job before rerunning. Use job_get,
job_output and job_ack for owned results; no unattended active work.
Never weaken trust, disable isolation or modify host config to pass.
If actual platform execution is unavailable, explicitly retain that
qualification gap; do not falsely count cross-link/QEMU/Wine as native.

Finish the next cohesive implementation checkpoint (desktop cache/
transport and product parity, as source and time permit). Commit owned
source + relevant live plan updates with signing. Leave clean main,
record concrete accepted behavior and remaining blocker, pause within
the user budget. No new run receipts, per-file SHA inventories or
per-helper documentation cycles. The user asked for this handoff
only so that the next agent can resume correctly; use the existing
live docs, source and checks.
