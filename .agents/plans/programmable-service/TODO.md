# Programmable service and execution stack

**Current authority:** [plan queue](../TODO.md) and [implementation plan](../FULL_IMPLEMENTATION_PLAN.md)
set delivery order. Dated priority, continuation and status statements below
are historical evidence unless confirmed by the current selected scope; keep
all unfinished requirements and actual qualification limits.

Base: `6986470e46c1cc5d0ac4601dc9163cf041d73e7b`
Status: PS-F1/F2/F3 common foundation accepted on qualified native CPU host-text/serial-task, authenticated CPU-region and committed-checkpoint scope. SDK-hosted MCP projects native authoring, supported management, bounded Service-owned inference, explicit acquisition preview/pull, authorized MCP resource views and bounded control-ring invalidations, now through stdio or authenticated private loopback HTTP. M2 control attachment hosts native queries/commands and bounded original-ring SSE over private authenticated Unix HTTP, with portable inspection/download metadata, caller-owned streams and original live identity/retained operations. Typed owned ControlClient and attached MCP now share original dispatch. Foreground daemon and MCP stdio bootstrap reserve the native endpoint before constructing Service and retain that ownership through cleanup. Owned foreground streams now project original request receipts through direct/attached ControlClient, with exact acceptance, bounded reliable output and cancellation on owner loss. Explicit Web attachment now observes and invokes loaded owners, loads configured or explicitly cached routes under fixed host policy, unloads exact registrations and edits allowlisted fixed-host settings through the same owned boundary and existing action slot. Attached Models pages fixed-host cache metadata, loads exact observed digests and projects explicit native inspect/verify/alias/reclamation; Devices exposes original read-only host facts through portable bounded queries. Attached Discover now projects fixed-host source/catalog metadata and original local, curated or explicitly online browsing, with private paths filtered and retained operations across reconnect. Its source manager now edits remote definitions and existing-source enable/removal through exact retained native observations, preserving hidden local roots and original document conflicts. Explicit repository-file inspection now preserves original pinned metadata, bounded native operations and read-only browser results with exact optional sizes. Attached Transfers pages original partial records with exact sizes and original recovery ownership. Attached Profiles now pages trusted named inventory and projects lifecycle through original Settings, exact retained observations and safe inactive editing without changing host policy. Attached Serve now projects portable native listener inspection and exact model-scoped loopback start/stop with full listener identities, fixed grants and original operation/Service ownership. Attached acquisition now projects explicit preview/pull through portable native requests, exact confirmed selection and original cache/operation ownership. Attached Downloads now projects original live progress and exact-reference pause/resume/cancel with independent immutable authority and native checkpoint/publication ownership. Native TUI and Web now share serialized attach-or-embed, reserving endpoint ownership before Service construction and retaining it through joined cleanup. Attached TUI Home/Running/Serve observe and control original loaded owners/listeners through the existing Actions and ControlClient; Models/Devices and Discover now observe the fixed host cache, devices, source catalog and pinned file metadata. Attached TUI Discover edits sources against the original host document. Transfers pages host checkpoints; Downloads observes and controls the original live transfer. Explicit TUI preview/pull uses the original Service, exact selection and separate consent. Attached TUI named-profile edits preserve the original selection and Settings owner. Owned SDK model handles support streaming, awaiting and collected start over the original receipt. Explicit cancellation leaves the original result drainable. A backend-free observer reads original host region, preparation, checkpoint and authoring metadata. Attached TUI and Web can use a reviewed named profile for one exact-owner prompt without activating it. Backend/device overrides and artifact transport remain open. Public OAuth/remote TLS retain separate consumers. Ready ROCm, CUDA, MCP/native attachment and capability lanes proceed independently. Transport, profiles, additional durable effects, dynamic memory and GPU recovery retain their actual later consumers.
Owner: @pvl; root coordinates shared contracts and the queue.

See [service/SDK design](README.md),
[composition and adaptive execution](COMPOSITION_AND_ADAPTIVE_EXECUTION.md),
[foundation phases and parallel lanes](IMPLEMENTATION_PHASES.md),
and the authoritative [API/protocol contracts](API_AND_PROTOCOLS.md).

The user set the order on 28 Nov: UX-11D → PS-F1/F2/F3 → independent
ROCm, CUDA, MCP/native attachment and capability lanes. Full MCP, generalized
composition, tuning, continuation and arbitrary-code isolation do not gate
backend parity. This TODO is the live completion authority for this effort;
backend-specific work stays in its existing owning plans.

## Committed

### Unix endpoint lock retirement

- The original process explicitly unlocks at its last endpoint owner. A
  descriptor inherited across fork no longer delays rebind until exec.
  Retaining `EndpointOwnership` still excludes another host after unlink.
- The duplicate-descriptor regression, existing process ownership tests and
  three parallel Web attachment runs passed on Linux. This reproduces the
  lock lifetime issue, not the exact cause of the earlier `endpoint_busy`.

### `d8b55472` — Programmable stack design and developer README

Documentation batch; no runtime implementation in this commit.

- [x] Inspect original service/control/host, source preparation, SDK, semantic
  program, state/resource/capture and persistence boundaries.
- [x] Specify tagline, reusable Service/Client, native MCP, simple SDK,
  live revisions, experiments, observation and continuation.
- [x] Define typed task/model authoring, execution mappings, SDK/MCP parity
  and workload-driven qualified policies.
- [x] Record accepted design direction and next priority after UX-11D.
- [x] Split shared foundations from independent implementation lanes, including
  SDK-hosted MCP, backend independence, owners and concrete phase exits.
- [x] Propose concise README positioning, quick SDK/live-revision examples and
  subtle branding changes in [README proposal](README_PROPOSAL.md).
- [x] Apply the explicitly authorized root README and architecture SVG update:
  quick SDK, live revisions, supported fusion and expandable typed kernel chain,
  current support/roadmap and subtle live-programmable positioning.
- [x] Lead with installed-binary `zerogravity` commands and add authentic native
  terminal/Web snapshots; link the portable source-install path while the first
  public binary release remains pending.

### `06ce454f` — UX-11D exit and initial foundation preparation

- [x] Reconcile accepted UX-11D package, physical launch and assembled checks
  recorded at 683ac065; retain packaging fixes and normal dependency acquisition.
- [x] Prepare the original host/source/receipt extraction boundaries and leave
  runtime implementation to the separately assigned foundation owner.

### `f4e4d76b` — Provider handoff and PS-F1 preparation

- [x] Audit the incoming native discovery/configuration boundary, current
  frontend-reaped operations, original receipts and existing qualification
  coverage. Record the extraction map and five bounded acceptance scopes in
  [PS-F1 implementation entry](IMPLEMENTATION_PHASES.md#ps-f1--reusable-service-and-simple-sdk).

### `be6f07cb` — API/protocol contracts and Rust implementation policy

- [x] Specify native inputs/results and builder/run/stream ownership; distinguish
  acquired sources, immutable revisions, live references and durable commands.
- [x] Define typed authoring/activation, native HTTP/Unix attachment and optional
  SDK-hosted rmcp projection, independent versioning and bounded observations.
- [x] Align SDK/composition examples and phase ownership; make library reuse,
  practical zero-cost design and proportionate end-to-end validation explicit.
- [x] Reconcile landed provider discovery at fda84c16: native source configuration,
  browse/repository pages/cursors and existing qualification. Broader discovery
  adapters remain independent; acquisition/eligibility retain original owners.

### `a0307523` — Resource scheduling, paging and cache integration

- [x] Reconcile the new memory/serving design with native Service/SDK/MCP:
  one resource facade, existing configuration/operation/continuation owners.
- [x] Specify unique backing/credit accounting, real reclamation, bounded
  operation demand and enforceable progress under constrained concurrency.
- [x] Define portable cache descriptors, admitted asynchronous transfer/
  publication/retirement and the full-continuation boundary for live parking.
- [x] Keep F1/F2/F3 bounded; common memory work and independent backend
  consumers follow that exit without MCP, optimizer or all-backend gates.

### `70b575b1` — Embedded Service and original async receipts

- [x] Coordinate extraction ownership and introduce embedded Service/cloneable
  Client, independently reaped management work, exact references and joined shutdown.
- [x] Share canonical cold source selection, explicit pull and original preparation
  with CLI consumers; retain native source/receipt/cache context and refusal policy.
- [x] Return complete original output/usage through await/stream/blocking views;
  retain drainable cancellation, worker-loss wakeups and ordered UTF-8/terminal delivery.
- [x] Reuse the original control-owned exact model listener and generation checks;
  TUI/Web foreground lifetime now uses Service. Join outside the control slot lock.
- [x] Pass both existing-source CPU SDK lifecycles and the complete isolated
  `scripts/check.sh` gate, including release CLI, TUI/Web and shutdown checks.

This accepts the initial native unit only. Remaining PS-F1 work below stays open;
no new GPU inference qualification, durable F2 or live F3 support is claimed.

### `58940138` — Retained outcomes, foreground collectors and native settings/discovery

- [x] Retain scoped queued/running/terminal management outcomes independently of
  observer polling, with count/known-byte/TTL bounds and explicit expiry.
- [x] Recover exact model views from retained references; share native acquisition
  receipts and typed metadata without retaining live Runtime/Client owners.
- [x] Add one bounded wake-driven collector per Service and foreground RunHandle;
  reserve capacity before submission, drain original receipts and join shutdown.
- [x] Share native settings/source operations through original discovery and
  optimistic ConfigFile publication; return exact published configuration bytes.
- [x] Pass 60 focused native tests and strict Clippy with serve/acquisition, plus
  actual cached Qwen await/stream/start/HTTP result equality and joined shutdown.
- [x] Pass the complete isolated `scripts/check.sh` gate: 2,684 Rust test
  executions, zero failures, 114 explicit skips; release CLI, TUI/Web, installer
  and script checks pass. No new GPU physical qualification is claimed.

Full F1 acceptance, F2 durability and F3 live registration remain open.

### `4e3f10a1` — Native TUI/Web operations and Service logs

- [x] Route interactive load, pull/preview, fit, unload, listener, settings/profile,
  discovery and cache actions through typed native Client operations.
- [x] Publish presentation terminals and release action slots without UI polling;
  forward exact native cancellation and drain original foreground run terminals.
- [x] Reuse original profile protections, optimistic exact-byte configuration,
  immutable source resolution, cache outcomes and actual admission/retirement.
- [x] Move reusable bounded operational history and explicit sinks into the SDK;
  preserve original event publication, safe terminal details and joined flush.
  Keep process destination selection local and each Service history independent.
- [x] Contain sink I/O failures/panics, continue remaining sinks and preserve
  the original management result. Embedding installs no global process hooks.
- [x] Scope model-listener health to the exact exposed registration/alias and
  exclude the global scheduler/catalog projection.
- [x] Pass 68 focused native tests and 73 frontend tests, including native result
  retention, offline preview, profile conflicts, autonomous completion and
  independent bounded logs. Strict frontend Clippy passes.
- [x] Pass the actual cached Qwen await/stream/start/HTTP comparison and joined
  shutdown, including exact model health isolation (65.69 s; no new download).

- [x] Complete the isolated repository gate, including the canonical remainder
  after its Web-only import fix: 2,692 Rust test executions, zero failures,
  114 explicit skips; release CLI, authentic TUI/Web, installer and script checks
  pass. The resumed portion completed and its full output was inspected.

### `a020a03d` — Ordinary CLI Service integration

- [x] Give ordinary commands an executable-local Service scope with explicit
  process logging and joined cleanup on success, error and unwind. Preserve
  original typed primary failures and report separate cleanup failures.
- [x] Route ordinary serving through native plan/load/start/stop operations;
  retain configured scheduler limits, exact routes, readiness and signal handling.
- [x] Route source-bound GPU run through an exact native ModelHandle and its
  original cancellable receipt. Preserve nonstreaming decoder behavior, native
  output/usage and terminal cancellation; interactive input also observes signals
  while idle or holding a partial line.
- [x] Share blocking receipt submission/streaming and timed polling with the same
  native terminal consumer. No extra token channel, worker or per-call runtime.
- [x] Route configuration/profile/discovery/catalog pull and cache inspect/verify
  commands through typed Client operations. Initialize missing configuration
  through exact optimistic publication; refuse stale/existing documents.
- [x] Keep general provider acquisition and cache reclamation on their original
  typed lower control operations inside the joined command Service scope.
  Preserve monitor/transfer outcomes and owned native error causes; these paths
  do not claim retained management-operation parity.
- [x] Pass focused native/frontend checks, default and CPU-product strict Clippy,
  and the actual cached CPU SDK run/stream/start/HTTP lifecycle with joined
  shutdown (68.09 s; no new download).
- [x] Pass strict CUDA-only CLI compilation and the partial-input cancellation
  scenario. Correct its pre-existing unit-valued HIP preflight binding; retain
  the actual backend preflight and its unsupported-build refusal.
- [x] Pass the original cached Qwen 0.8B CUDA CLI lifecycle on RTX 3060 Laptop:
  context 512, two independent raw requests return the same original text
  (` Paris.`) and two-token usage; idle SIGINT reports cancellation and joins
  shutdown. No new source download, numerical parity or speedup claim.
  The initial 150 s debug startup attempt timed out and joined normally;
  its 300 s retry passed in 186.12 s. Original kernel preparation remains
  synchronous; this does not qualify mid-load interruption.
- [x] Pass the complete isolated `scripts/check.sh` gate on the assembled batch:
  2,694 Rust test executions, zero failures, 114 explicit skips across 329
  suites; release CLI, authentic TUI/Web, operational logs, installer and script
  checks pass. Full output and original cleanup outcomes were inspected.

### `273d626b` — CPU plan adoption and PS-F1 exit

- [x] Add `ModelLoadRequest::CpuPlanned(run::cpu::Plan)` through the existing
  native cold catalog operation and exact model-reference recovery. Keep Plan
  a small owning handle; its cold allocation adds no execution-loop work.
- [x] Retain original prepared GGUF/config/tokenizer owners and one exclusive
  source/session envelope in `host/system-ram`; preserve default 128 and explicit
  prefill chunks. Keep actual state/scratch observations and retire feedback and
  session state before exclusive credit becomes reusable.
- [x] Charge new router, wrapper and receipt storage through existing owners;
  retain permanent tokenizer/Rayon ownership and accepted custom sidecars.
  Include new owners in the original advisory headroom fit before publication.
- [x] Route ordinary CPU CLI run through the native ModelHandle and joined
  Service scope; preserve explicit teacher/audit diagnostics, original output
  and prompt/completion usage, and cancellable idle/partial input.
- [x] Pass focused scheduler/input checks and strict CPU/service Clippy;
  existing valid-model CLI source/cache/refusal flows pass through the bridge.
  The cached Qwen 0.8B SDK run/stream/HTTP lifecycle returns identical text,
  usage and finish reason on one registration, then joins shutdown (50.22 s;
  no new download). Reuse accepted unchanged discovery/acquisition/backend checks.
- [x] Pass the complete isolated `scripts/check.sh` gate: 2,695 Rust test
  executions, zero failures, 116 explicit skips across 329 suites; release CLI,
  actual TUI/Web, operational logging, installer and script checks pass.
  Full semantic and cleanup results were inspected; PS-F1 is accepted.

#### PS-F1 acceptance

Contract: [public SDK](API_AND_PROTOCOLS.md#3-public-sdk). Apply the shared
[Rust reuse/performance](API_AND_PROTOCOLS.md#2-rust-design-and-library-reuse)
and [proportionate validation](API_AND_PROTOCOLS.md#8-validation-without-process-overhead)
rules throughout the implementation; each checkbox is part of the coherent unit.

The native units above are verified.

Native retained outcomes, RunHandle collectors, discovery/settings/profile flows,
TUI/Web Actions, ordinary serving and CPU/source-GPU run share Service behavior.
`CpuPlanned` adopts the original prepared source and one exclusive session
reservation; explicit teacher/audit diagnostics retain their original driver.
The new source bridge reuses the original catalog, scheduler and receipts.
Accepted acquisition/discovery publication plus existing valid-model cache reuse
and the real SDK/HTTP lifecycle provide assembled coverage; no new model download
or per-adapter acceptance ceremony is required.

General provider transfers and cache reclamation intentionally retain their
advanced original control calls inside the joined Service scope; no duplicate
executor or error-cloning layer is needed solely for command formatting.
Cold read-only Runtime observations and advanced borrowed APIs remain valid.
The F1 acceptance conditions below are complete.

- [x] Extract host plus shared configuration, accepted source discovery,
  source selection, explicit acquisition and resident preparation together;
  reuse existing discovery/configuration/cache authorities and keep UI glue local.
- [x] Give Service independent management supervision/reaping, operational
  event/sink ownership and reliable joined shutdown.
- [x] Provide Service owner and cloneable direct Client with exact source,
  registration, operation, listener and client lifetimes.
- [x] Expose pull/load/run/stream/serve/inspect over original operations; preserve
  effective settings, explicit acquisition and actionable native errors.
- [x] Use original committed outputs/usage/results with explicit usage scope;
  preserve reliable terminal cancellation/worker-loss outcomes and one drained
  receipt across run/stream/start modes, without bounded UI copies as results.
- [x] Provide wakeable async waits and a shared blocking driver without token
  scheduling duplication, UI polling dependence or per-call async runtimes.
- [x] Migrate CLI/TUI/Web to the same service behavior; embedding installs no
  process-global logging, signals, socket or UI as an implicit side effect.
- [x] Complete the real embedded SDK → run/stream → shared serving → shutdown
  exit. Sequential live registration remains required in PS-F3.

Model-scoped listener `/health` now returns only the selected original registration
and alias; global scheduler/catalog diagnostics remain outside that exposed scope.

### `63a9cf18` — Serial-task authoring and restricted native adapters

- [x] Add bounded Service-scoped task drafts, exact optimistic versions, atomic
  batches of existing PipelinePatch edits, structural validation, immutable
  freeze/derive and explicit deletion. Reuse the original Config and graph
  validator; loaded exact model references are the only supported bindings.
- [x] Prepare frozen serial language tasks through original Runtime pipeline
  preparation, matching each stage to its exact declared registration.
  Retain original prepared plans independently of a dropped operation observer;
  provide bounded list, exact lookup and explicit forget.
- [x] Run tasks through the existing RunBuilder, native pipeline receipt,
  stream and collector. Results identify the preparation and final model;
  usage is explicitly FinalStage and request_id is the initial submission.
- [x] Expose owned version-1 task queries/commands/results, capabilities and safe
  errors through a restricted Client. Grants are service-wide and immutable;
  mutation/detail checks precede native dispatch. No trusted Client/runtime or
  execution handle escapes this view.
- [x] Bound authoring and prepared-plan control retention independently by count
  and known bytes. Actual execution reservations remain in original owners;
  Service shutdown releases its plan retention before joining those owners.
- [x] Pass focused atomic-edit, scope/immutability/capacity, serde, grant and
  safe-error tests. The cached Qwen 0.8B two-stage SDK/adapter lifecycle matches
  ordinary sequential model runs in text, final-stage usage and finish reason;
  streamed output matches, dropped preparation waits recover, forget and exact
  unload refuse stale lookup/run, and joined shutdown completes (66.45 s;
  no new download).
- [x] Pass strict CPU/service Clippy and the complete isolated `scripts/check.sh`
  gate: 2,705 Rust test executions, zero failures, 118 explicit skips across
  331 suites. Release CLI, actual TUI/Web, operational logging, installer and
  script checks pass; full semantic and cleanup outputs inspected. The initial
  900 s gate reached release compilation after all Rust tests passed but timed
  out there; the unchanged-source full rerun completed successfully.

This is the first F2 unit, not the F2 exit. Records and acknowledgements are
ephemeral; no command-key deduplication, restart recovery, model/mapping draft
authoring, closed-region qualification or new MCP transport is claimed.
Prepared plans currently preserve original registration checks, not all future
stage model owners; full admitted-composition pinning and activation remain F3.

### `7ffc2718` — Durable task recipes and command replay

- [x] Add portable TaskRecipe over the original Config and selected pipeline.
  Required model slots remain the original model IDs; saved data contains no
  registration, prepared owner or execution permit. Explicit fresh bindings
  produce the existing checked TaskDefinition.
- [x] Add an optional bounded local Unix recipe store, with persistent store
  identity, immutable references and scoped command keys in one atomic snapshot.
  Same key/intent returns its original result; changed intent conflicts.
  Keys are retained until store retirement; capacity refuses without eviction.
- [x] Reuse shared atomic publication with the existing configuration editor:
  private staged bytes, file sync, rename/no-clobber create and parent sync.
  Typed uncertain-publication errors preserve native causes and require
  reconciliation with the original key. Replays sync the observed publication.
- [x] Add native recipe save/get/list/lookup and restricted adapter equivalents.
  Host-selected command namespaces do not grant tenant isolation; current
  grants are checked on replay and private recipe inspection.
- [x] Advertise durability only for SaveTaskRecipe. Existing drafts, live
  preparations and managed outcomes retain their process-local semantics.
  Corrupt, incompatible, oversized, deleted and replaced stores fail closed.
- [x] Pass the cached Qwen 0.8B lifecycle with save/key replay, Service shutdown,
  store reopen, explicit fresh model binding, draft edit/freeze/preparation and
  original run/stream/retirement. Results match the original sequential SDK
  baseline in text, final-stage usage and finish reason (66.95 s; no download).
- [x] Pass focused persistence/replay/grant checks, strict CPU/service Clippy and
  the complete isolated `scripts/check.sh` gate: 2,711 Rust test executions,
  zero failures, 118 explicit skips across 331 suites. Release CLI, actual
  TUI/Web flows, operational logging, installer and script checks pass; full
  semantic and cleanup outputs inspected. No new GPU physical qualification.

Durable physical dispatch, interrupted/unknown execution and domain epoch
reconciliation remain open. A reopened recipe never proves model/device
retirement. The store uses explicit synchronous cold filesystem I/O and an
existing caller-selected parent directory; embedding remains ephemeral by default.

### `9fd574de` — Native resource inspection and control observations

- [x] Add bounded resource inspection directly over the original Runtime-owned
  arbiter. Page selected domain summaries under its lock; omit owner labels and
  avoid catalog/all-owner cloning. Preserve original classes, fences, reservation
  counts and the coherent shared host constraint without additive byte totals.
- [x] Reuse all original fixed-size scheduler counters and actual queue/limit
  observations. Distinguish Service scheduler and process ledger scopes, absent
  scheduler facts, Unix sampling time and monotonic collection duration.
  Work-step counters do not become request counts or hardware telemetry.
- [x] Add owned Service-scoped cursors and bounded pages over the existing
  64-entry control ring. Start before owner inspection; report exact eviction
  gaps, ordered continuation and explicit foreign/future/exhausted refusals.
- [x] Publish typed management completion only after retaining its terminal
  outcome, outside the admission lock. Preserve original operational details
  without duplicate log entries; notification loss cannot erase an outcome.
- [x] Add owned SDK/adapter queries, safe typed event/failure facts and capability
  limits. Current observation grants precede dispatch; raw diagnostics, inputs,
  output text and resource-owner labels are absent from public projections.
- [x] Pass focused original-ledger, cursor/grant/privacy checks and strict
  CPU/service Clippy. The cached Qwen 0.8B task lifecycle matches the previous
  output/usage/streaming baseline while observing preparation completion and
  original scheduler counters through the adapter (66.81 s; no download).
- [x] Pass the complete isolated `scripts/check.sh` gate: 2,722 Rust test
  executions, zero failures, 118 explicit skips across 331 suites. Portable
  release CLI, actual TUI/Web flows, operational logs, installer and script
  checks pass; complete semantic/cleanup output inspected. No new GPU launch
  or physical performance qualification.

This is cold sampled inspection plus retained control invalidations, not a
complete activity stream or globally atomic Runtime snapshot. Cursors are
process-local and must be discarded after host restart. Live policy mutation,
estimation, cache maintenance and raw capture remain unadvertised.

### `ca667494` — Native model/mapping authoring and CPU region execution

- [x] Extend the existing bounded authoring registry with distinct native model
  imports, immutable model/mapping revisions and retained partial preparations.
  Preserve exact original source/plan owners, service/domain/version checks,
  atomic edits, deterministic inventory and explicit deletion.
- [x] Freeze mappings to an exact model revision, closed node range and original
  SelectedMode. Retain that recording after model-record deletion; neither
  draft changes nor lookup can rebind an existing preparation.
- [x] Reuse engine prepare_region and an actual model-neutral CPU RMS provider.
  Validate original issuer/plan, CPU BF16 profile, OnePlus gamma/epsilon, complete
  ports and stateless scope. Execute the existing primitive over the original
  BoundTextCall; admit host buffers before allocation and retain output charge.
- [x] Supervise preparation on the original Service worker. Retain safe terminal
  facts independently of prepared owners; expose region lookup/list/forget.
  Close authoring on shutdown and release original owners outside its mutex,
  including failed import/preparation insertion.
- [x] Expose safe SDK/adapter lifecycle, grants and actual capabilities. Model
  import remains a trusted typed native operation; wire requests cannot construct
  source authority, arbitrary mathematics or raw tensor execution.
- [x] Qualify original cached HF CPU region output against the existing numerical
  path: exact one/four-row prefill and decode, foreign-plan/shape refusal,
  pressure/retry, adapter operation recovery and complete retirement (195.74 s).
  Focused native client/adapter checks (22) and strict CPU/service Clippy pass.
- [x] Pass focused CPU provider regressions: exact primitive output, original
  source/plan/call binding, state/profile/shape/capture refusal and output retirement.
  Correct synthetic fixtures use the same static-template construction contract
  as the accepted real Qwen plan; production validation remains unchanged.
- [x] Pass the complete isolated `scripts/check.sh` gate: 2,732 Rust test
  executions, zero failures, 120 explicit skips across 333 suites; strict Clippy,
  feature boundaries, release CLI, TUI/Web, logs, installer and script checks pass.
  Complete semantic/cleanup output inspected. No new model download, GPU launch
  or performance qualification.

Broader model mathematics, chained/fused kernels, remote tensor/artifact execution,
durable model/mapping records and live route activation remain later work.
This provider is partial diagnostic execution, never a complete inference route.

### `a4de17b6` — Original program and region inspection

- [x] Expose shared native/adapter pages from exact immutable original recordings:
  ordered nodes/values, operator geometry, numerical contracts, parameter metadata
  and explicit state/invocation/observation facts. Reuse core mathematical types;
  preserve source authority and learned payload boundaries.
- [x] Derive logical region ports through canonical ClosedRegion, with exact
  escaping values, state versions and producer observations. Inspect retained
  mappings after deletion of their original model authoring records.
- [x] Bound complete-node and flattened-port pages to 64 entries / 256 KiB;
  preflight variable metadata before cloning, shorten between complete nodes,
  and refuse an oversized single node. Registry snapshots retain the original
  Arc; inspection and final owner destruction stay outside its mutex.
- [x] Require existing observe/detail grants before adapter resolution. Publish
  actual limits and immutable revision identity; reject foreign/wrong-kind/
  expired references and unrecognized request fields.
- [x] Pass 30 focused SDK client tests, including six original-program/region
  projections and two adapter grant/schema regressions.
- [x] Qualify adapter-driven discovery → boundary inspection → retained mapping
  → original cached CPU execution and complete retirement (201.94 s). Every
  paged node preserves original topology/operator/numerical facts; native and
  adapter views agree. Original one/four-row prefill, decode, foreign-plan/shape
  refusal, pressure/retry, recovery and full host retirement pass.
- [x] Pass the complete isolated `scripts/check.sh` gate: 2,748 Rust test
  executions, zero failures, 120 explicit skips across 333 suites. Strict Clippy,
  minimal/feature boundaries, release CLI, TUI/Web, logs, installer and script
  checks pass; all semantic/cleanup output inspected. No new model download,
  GPU launch or performance claim.

Response bounds do not cap original ClosedRegion validation work. Non-template
operations expose topology and explicitly unavailable detailed metadata. No new
model math, physical provider support, raw capture, MCP transport or durability
is claimed; remaining F2 recovery and F3 ownership stay open.

### `acf966a1` — Durable model and mapping recipe recovery

- [x] Extend the existing bounded atomic store with tagged task/model/mapping
  records and original submitted revision intent. Preserve task APIs and strict
  legacy reads; replay never rewrites v1 and successful append alone migrates it.
- [x] Capture authenticated index/bundle/extent and original semantic revision,
  with a versioned complete supported-recording fingerprint. Fresh native source
  identity may differ; source, geometry, numerical/state/operator/operand drift
  refuses. Incomplete projections and unrepresented contracts remain unsupported.
- [x] Replay exact scoped key/kind/reference before live record resolution.
  Restore through original native import/closed-region/provider operations;
  retain no execution authority in serialized recipes.
- [x] Extend restricted save/query capabilities, including generic kind discovery.
  Current author grants govern replay; observation/detail grants govern contents.
  Keep physical commands ephemeral and avoid implicit source loading.
- [x] Replace restart-reset Service counters with nonzero OS-random JSON-safe
  53-bit reference namespaces. No new authorization or physical retirement claim.
- [x] Pass 93 focused SDK library tests, including stable source-normalized
  fingerprints, migration, mixed store bounds/replay and adapter grant/schema checks.
- [x] Qualify cached original HF model save → full owner retirement → fresh
  authenticated source → native restore → exact CPU region execution and retirement
  (383.22 s; no download). Replay survives deleted records and Service reopening;
  new intent conflicts. Changed source/context and invalid mapping bounds refuse.
  Original one/four-row prefill, decode, pressure/retry and adapter checks pass.
- [x] Pass the complete isolated `scripts/check.sh` gate: 2,762 Rust test
  executions, zero failures, 120 explicit skips across 333 suites (919.19 s).
  Strict CPU/service Clippy, feature boundaries, portable release CLI, actual
  TUI/Web, operational logs, installer and script checks pass; all semantic and
  cleanup output inspected. No new GPU execution/performance claim.

Recovery reconstructs no program or physical state from JSON. Supported original
templates require fresh native authentication and recording; prepared handles,
physical commands/domain reconciliation and neural continuation remain separate.
The v1 semantic fingerprint encoding is an explicit persistence contract.

### `abfbaa7a` — Durable keyed CPU preparation

- [x] Extend the same bounded atomic store to retain preparation identity, resolved
  MappingRecipe, original OperationId and immutable terminal facts. V1/v2 reads
  and replays preserve bytes; a mutation writes v3 without changing prior refs.
  Recipes and preparations share scoped keys/count/bytes. Pending attempts reserve
  4 KiB each for a terminal; every writer preserves that headroom.
- [x] Resolve/pin original native inputs and reserve the existing management slot;
  sync acceptance before enqueue. The worker must atomically publish Started
  before original CPU preparation, then publish its terminal before native success.
  RAII handles publication refusal and shutdown before enqueue.
- [x] Replay before live lookup or busy admission; same key never creates another
  attempt. Expose SDK/adapter submit, lookup, bounded inventory and reconciliation
  with current prepare/observe grants. Historical outcomes expose no recreated
  live owner; explicit new keys create fresh attempts.
- [x] Reconcile only Accepted → Interrupted, atomically fencing the worker's start.
  A foreign Service is not proof of death. Started work without a current original
  outcome remains CompletionUnknown; no replay or ResourceArbiter release follows.
  Terminal publication failure remains uncertain and preserves native error causes.
- [x] Pass 100 focused SDK library tests, including migration, shared key/capacity,
  dispatch/interruption, terminal headroom, grants and shutdown/reservation checks.
- [x] Qualify cached Qwen 0.8B concurrent keyed submission → one preparation →
  exact existing CPU output → deleted revisions → retained historical reopen →
  explicit new-key rerun → complete original host retirement (201.28 s).
  Reuse accepted fresh-source/numerical qualification for unchanged native paths.
  No download, GPU launch, device recovery or performance claim.
- [x] Pass the complete isolated `scripts/check.sh` gate: 2,780 Rust test
  executions, zero failures, 122 explicit skips across 335 suites (562.91 s).
  Strict Clippy, feature boundaries, portable release CLI, actual TUI/Web,
  operational logs, installer and script checks pass; all semantic/cleanup
  output inspected. The first gate exposed permissive unit-variant inventory
  decoding; an empty struct variant preserves the wire shape and rejects injected
  fields. Its focused regression and the complete corrected gate pass.

PreparationRef identifies one durable attempt. Success records preparation facts;
it does not mean its original source/executable owners have retired. Ordinary
unkeyed preparation, region execution and neural state remain ephemeral. This
closes the CPU/no-submission command-continuity scope, not generic GPU epoch
recovery, neural continuation or the remaining F2/F3 foundation.

### `bb6c4096` — Committed CPU checkpoint inspection

- [x] Expose owned codec/version/profile, actual model/state identity, frontier,
  numerical bytes and serialized extent from the existing committed GGUF CPU
  checkpoint. Share its header parser with restore; preserve the v2 wire format.
- [x] Inspect source/envelope/extent and complete SHA256 integrity with original
  host-admitted fixed scratch. Allocate no neural arrays, publish no root and
  expose no source, file or restore authority through serialized metadata.
  Numerical/domain/fingerprint checks remain authoritative in original restore.
- [x] Add native SDK import/get/list/forget and actual-source compatibility
  comparison. Retain immutable observations in the existing bounded authoring
  collection; snapshots neither pin files nor imply their current contents.
- [x] Expose feature-truthful restricted checkpoint queries with observe/detail
  grants before lookup and strict reference-only schemas. No wire ingestion,
  arbitrary file read or task-resume endpoint is introduced.
- [x] Pass 102 SDK library tests, including checkpoint grants, feature truth,
  wrong-kind/foreign/expired references and strict request decoding.
- [x] Qualify the existing cached 0.8B/2B checkpoint lifecycle through SDK/adapter
  inspection and fresh-source compatibility: all 248,320 continuation logits match
  bit-for-bit on each model; original state fingerprints, stale attempts and
  last-reader import-charge retirement pass (177.87 s, no download). Wrong source,
  unsupported schema, corruption and insufficient inspection/restore budgets refuse
  without publishing metadata or changing the receiving committed root.
- [x] Pass the complete isolated `scripts/check.sh` gate: 2,782 Rust test
  executions, zero failures, 122 explicit skips across 335 suites (577.70 s).
  Strict Clippy, feature boundaries, portable release CLI, actual TUI/Web,
  operational logs, installer and script checks pass. Full semantic and cleanup
  output inspected; no new model download, GPU launch or performance claim.

Inspection establishes envelope compatibility and corruption detection, not full
numerical-state validity or permission to restore. Original restore reopens and
validates current bytes, admits storage and publishes through SessionAuthority.
Sampler/history, prefix-cache credentials and full task continuation remain absent.

### `5a87d357` — Prepared-region host advisories and PS-F2 closeout

- [x] Expose Resources::estimate_region over the original retained RegionHandle
  and provider calculation. The strict owned result retains exact reference/rows
  and conservative additional host output/scratch bounds, without preparation,
  reservation or a claim about total process/device demand.
- [x] Project the same result through restricted Query::RegionResourceEstimate
  and advertise EstimatePreparedRegion only on CPU/cache/Linux. The current
  observe grant precedes reference/row validation; no detail grant is required.
- [x] Pass 102 SDK library tests (six existing explicit skips), including strict
  request/payload decoding, injected-authority refusal and permission-before-lookup.
- [x] Qualify the existing cached Qwen 0.8B CPU region lifecycle (382.85 s):
  SDK/serialized-adapter bounds equal the original provider at one, four and
  maximum rows; invalid rows and foreign/forgotten references refuse. Queries
  leave original host accounting unchanged, including under full-credit pressure
  while actual execution independently refuses. Release permits exact source/
  row/output retry; retained handles and complete original retirement pass.
  Existing source, shape, numerical, recipe and fresh-source recovery checks pass.
- [x] Pass the final assembled isolated scripts/check.sh gate: 2,786 Rust test
  executions, zero failures, 122 explicit skips across 335 suites (564.77 s).
  Strict Clippy, optional-feature boundaries, portable release CLI, actual TUI/Web,
  joined shutdown, installer and script checks pass. Full output and cleanup
  inspected; no new model download, GPU launch or performance claim.
- [x] Document existing semantic/artifact/provider boundaries and retain
  conditional follow-on work under its original consumer. No new registry,
  allocator, worker ABI or empty resource-policy framework is introduced.

This accepts PS-F2's supported native scope. The common foundation release still
requires PS-F3 safe live ownership and the complete admitted-composition workflow.

### `1c15e03c` — Live CPU registration and admitted composition

- [x] Add compatible host-text registrations through the original router, worker,
  host budget and source loader. Prepare models and route metadata outside the
  lifecycle lock; atomically publish only the requested aliases. Existing requests,
  source owners, registrations and sessions continue unchanged.
- [x] Reuse the live-add path for native CpuText and declared CPU loading,
  including the SDK source/plan builders. Return only newly requested handles.
  Configuration changes and other executors require explicit drain/reprepare.
- [x] Bound the original mutable alias table, reclaim completed retired entries
  on publication and issue fresh registration identities on alias reuse. Conflict,
  capacity, preparation failure and shutdown do not replace existing owners.
- [x] Retain every admitted pipeline stage through original model readers.
  Keep queue/session/workspace admission at each real stage boundary; deferred
  retention creates no request performance sample.
- [x] Release unstarted stages on cancellation/failure. Shutdown revokes deferred
  admission through original routes, waits actual active/queued work, and leaves
  retained deferred backing charged until its final view drops.
- [x] Pass 130 engine tests, including live add with active work, native alias
  and configuration refusals, failed private-owner cleanup, alias reuse,
  later-stage retirement and unpolled pipeline shutdown.
- [x] Qualify the cached Qwen 0.8B CPU SDK lifecycle (106.43 s): load/run A,
  add/run B with unchanged original A, exact prepared A→B and HTTP scope,
  failed source/configuration refusal, cancellation, B draining while the admitted
  chain completes exactly, and original A/B destruction plus joined shutdown.
- [x] Pass the existing physical CUDA pipeline/selective-retirement consumer
  of the shared reader path (35.32 s), using the declared Nix CUDA toolkit and
  approved cached source. Three-stage exact output and original selective
  retirement pass; this does not qualify GPU live additions.
- [x] Pass the complete final assembled isolated `scripts/check.sh` gate
  (677.03 s): 2,790 Rust test executions, zero failures and 122 explicit skips
  across 335 suites. Release CLI, real TUI/Web, operational logs, installer and
  script checks pass. Full output and joined cleanup results were inspected.

Guarded prepared-task activation, durable activation publication/reconciliation
and the remaining F3 integration exit stay open. This unit introduces no second
scheduler, registry, resource authority or activation journal.

### `7e04d55c` — Guarded task activation and common foundation exit

- [x] Publish/retire exact prepared serial-task bindings with optimistic generations
  in the original bounded registry. Retain tombstones; protect active preparations
  from forgetting; serialize bound request admission with publication. Admitted
  original compositions continue through later switches and model retirement.
- [x] Persist exact activation intent and Started dispatch permission in the same
  atomic command store. Reconcile the original pending publication receipt after
  a lost durable terminal, including after a later binding generation. Reopen
  preserves historical facts without recreating live native owners.
- [x] Share command-key/count/byte bounds and terminal headroom with recipes and
  CPU preparations; read versions 1–3 and migrate to version 4 on mutation.
- [x] Expose native and restricted adapter activation/deactivation, keyed commands,
  history and reconciliation. Enforce a separate activation grant and kind-correct
  cancellation; keep publication metadata outside token execution.
- [x] Pass 116 focused native tests, zero failures and six explicit skips, including
  admission/publication ordering, failed-publication preservation, original receipt
  recovery, concurrent key replay, migration, history and grant separation.
- [x] Pass the extended actual cached Qwen 0.8B CPU SDK lifecycle (126.47 s):
  portable recipe, live A/B, admitted A→B, guarded switch through the adapter,
  stale/foreign/refused mutations, exact outputs/usage, original owner retirement
  and historical store reopen. No new model download.
- [x] Pass the complete final isolated assembled `scripts/check.sh` gate
  (519.91 s): 2,814 Rust test executions, zero failures and 122 explicit skips
  across 335 suites. Release CLI, actual TUI/Web, operational logs, installer and
  script checks pass. Full output and joined cleanup results were inspected.

Reuse unchanged accepted F2 source-program/CPU-region inspection and pressure
refusal, fresh-binding recovery and committed CPU checkpoint compatibility/restore.
Reuse the unchanged physical CUDA shared-reader/selective-retirement check from
`1c15e03c`; this unit changes no backend execution path. The assembled checks
above accept the bounded common PS-F1/F2/F3 exit. Ready backend, adapter and
capability lanes can proceed independently. Generalized continuation, submitted
GPU recovery and live policy transitions remain with their actual consumers.

### `b262daba` — SDK-hosted MCP over the native restricted Client

- [x] Add optional `mcp` with official rmcp 3.12 and minimal stdio/byte-stream
  features. `Server::new(Client)` is observation-only; `from_adapter` uses the
  trusted embedder's fixed grants and command scope. Service ownership stays native.
- [x] Project the complete current restricted authoring/inspection surface through
  `capabilities`, `query` and `command`; reuse canonical request types and optional
  generated schemas. Discovery filters native variants by grants and compiled scope.
- [x] Encode full-width unsigned references/results as exact decimal strings;
  keep bounded input options numeric and reject unknown command/reference fields.
- [x] Bound frames, arguments, results and pending requests; bound stalled writes
  and joined closure. MCP disconnect/cancellation never implicitly cancels accepted
  Service operations. Explicit native operation cancellation retains its grants.
- [x] Pass 124 native/schema unit tests (six explicit skips), both rmcp client
  integration scenarios and strict minimal-MCP Clippy. Qualify current discovery,
  native authoring/operation continuity, grant/refusal/exact-integer behavior,
  argument/result/frame bounds and joined stalled-writer shutdown.
- [x] Pass the actual cached Qwen 0.8B CPU lifecycle (35.98 s): MCP task
  preparation/activation, reconnect continuity, exact native text/token counts
  with final-stage usage scope, deactivation and original model retirement.
  The fixture acquires no weights.
- [x] Pass the complete final isolated assembled `scripts/check.sh` gate
  (1,454.78 s): 2,824 Rust test executions, zero failures and 123 explicit skips
  across 339 suites, including CPU and minimal MCP coverage. Release CLI,
  actual TUI/Web, operational logs, installer and script checks pass. Full
  stdout/stderr and successful joined completion were inspected.

This accepts the existing restricted native surface only. General model/source/
listener/settings/run adapters, MCP HTTP authorization/resources/subscriptions and
native attachment remain with their concrete M1/M2 consumers. No new mathematical,
backend, source, StateRoot or physical resource path is introduced.


### `f9368ec1` — Operational MCP and recovered transport/collector boundaries

- [x] Recover the precise next live PS-M item after `b262daba`; no interrupted
  implementation bytes existed beyond unrelated preserved workspace changes.
- [x] Bound the writer below rmcp so SDK-generated error replies from receive
  have the same five-second stall deadline; idle reads do not acquire a timeout.
- [x] Add typed model inventory/inspection and native existing-byte load/unload,
  source read/browse/replace, validated settings read/update, exact loopback
  listener start/stop and cache inspect/verify/alias/reclaim. Keep roots in a
  trusted fixed ManagementContext; preserve source authentication, original
  loaded registrations, cache references and all native resource/refusal rules.
- [x] Add default-denied domain grants and scope native operation observation
  and cancellation to the original operation kind. Exact prior retained config
  snapshots protect settings/source edits; both edit paths reject new Local
  filesystem scopes. Private config, paths and run text require private_details.
  No new downloads or remote listener authorization.
- [x] Add `RunBuilder::start_background` over the existing bounded collector and
  operation registry; no management worker occupancy or separate run store.
  Bound native adapter input/result/tokens. Disconnect preserves accepted work;
  explicit cancellation wakes the original collector and does not invent terminal
  completion. Retain original native text/usage and final-stage scope.
- [x] Preserve valid collector reservations across graceful shutdown. Accepted
  original receipts enqueue, cancel and drain before retained terminal publication;
  invalidated worker-loss reservations explicitly report unknown completion.
- [x] Extend generated MCP schemas and capability discovery from the same native
  DTOs, including nested permission/compiled-feature filtering and exact
  full-width integers. Empty unavailable schema unions are never advertised.
- [x] Pass 132 focused CPU/native/schema library tests (six explicit skips),
  three actual rmcp integration scenarios in both CPU and minimal feature
  configurations, and strict minimal-MCP Clippy. Final authorization/schema
  corrections pass all five management and seven minimal schema tests.
- [x] Qualify the actual existing cached Qwen 0.8B lifecycle in 51.69 s: MCP load,
  prepare/activate, accepted background run, disconnect/reconnect to exact native
  text/usage/finish, loopback listener start/stop, task retirement and MCP unload.
  Later source-root/schema and exhaustive-test-match corrections leave that
  exercised physical path unchanged; reuse this applicable original-owner evidence.
- [x] Pass the complete final isolated assembled `scripts/check.sh` gate
  (610.81 s): 2,840 Rust test executions, zero failures and 123 explicit skips
  across 339 suites. Strict Clippy, feature boundaries, portable release CLI,
  actual TUI/Web, operational logs, installer and script checks pass. Full
  stdout/stderr, semantic outcomes and joined completion were inspected.

Earlier probes are separate evidence: the initial minimal-MCP all-library run
found an obsolete grant assertion (fixed) and an unchanged CPU-dependent fixture
outside that minimal gate scope. A plain child netns failed before testing; the
nested user/net wrapper preserves required isolation. One gate was stopped for
the source-root/schema corrections. Their stale-write test was corrected to make
a real edit, and the later full gate exposed one exhaustive test match (fixed).
Only the complete final gate above establishes assembled acceptance.

This completes the operational native projection on its tested scope. Explicit
acquisition preview/pull, MCP resources/notifications/HTTP, M2 attachment, live
policy/tiers and new backend/model capabilities remain separate real consumers.
Only ordinary retained ephemeral results are added; background runs and new
management commands have no durable command-key/restart/exactly-once guarantee.

### `bb28abdc` — Explicit acquisition preview/pull

- [x] Project native `Client::preview_pull` and `pull` through bounded owned
  commands; support explicit HF/GitHub files and compiled exact catalog recipes.
  Preview remains metadata-only; offline file previews remain unresolved. Pull
  requires explicit consent and an immutable commit for file selections.
- [x] Keep `preview_acquisition` and `acquire` default denied; online preview also
  requires `online_sources`. Check matching grants for operation lookup/cancel;
  `LoadAcquired` requires acquisition plus model-management authority.
- [x] Fix cache/options/limits/memory/timeout/transport in trusted host context.
  Preserve native inventory/closure limits, payload holds, exact provider pins,
  original control/transfer admission, catalog expected snapshot and verified
  publication. No request selects credentials, endpoints or filesystem roots.
- [x] Retain original `AcquiredSource` and cache context for `LoadAcquired`,
  including native custom-cache refusal. Redact private source metadata; retain
  original bounded operation outcomes without another store or replay promise.
- [x] Expose the existing native `HttpTransport` contract to trusted embedding
  through the pull request; forward all five methods and keep verified HTTPS as
  the default. Controlled fixtures exercise real native publication, not a second
  acquisition implementation.
- [x] Preserve explicit cooperative cancellation at the original artifact reader:
  initial object-response sanitization had erased canonical cancellation. Keep
  that exact safe error; redact other transport failures and never reinterpret
  unrelated failures merely because cancellation raced.
- [x] Pass all five actual rmcp/native integration scenarios with minimal
  acquisition+MCP features: metadata-only preview; consent/pin/hold/count/grant
  refusal; verified three-byte LICENSE publication and exact receipt/cache/source;
  disconnect/reconnect; private metadata; native custom-cache refusal; explicit
  cancellation and joined Service shutdown with no publication (5.49 s).
- [x] Pass the complete final isolated assembled `scripts/check.sh` gate
  (403.08 s): 2,845 Rust test executions, zero failures and 123 explicit skips
  across 340 suites. Includes acquisition+MCP strict Clippy and all five actual
  rmcp integration tests (5.50 s), feature boundaries, portable release CLI,
  actual TUI/Web, operational logs, installer and script checks. Full log,
  semantic outcomes and successful joined completion were inspected.

The first focused invocation failed before testing because its temporary log
folder was not shared across connector shells. The first executed scope passed
four scenarios and exposed the native cancellation-classification defect above;
the original canonical-error fixture remains intact and all five pass after the
production correction. The first assembled gate then exposed a test-only schema
serialization error when acquisition was disabled. A later combined run failed
at the resolved-preview assertion; its old panic omitted the native error, and a
diagnostic rerun passed all five tests. Source inspection found a valid contention
path: two independent Services share the native 128 MiB transfer pool, while
metadata resolution reserves 80 MiB and cache transfer about 72 MiB. A test-only
async guard now serializes these two ownership scenarios, preserving production
admission, capacity, richer failure diagnostics and every assertion. The final
complete gate follows both fixture corrections. Unchanged source/model/CPU
inference and GPU ownership evidence is reused from `f9368ec1` and its foundation predecessors;
no new model payload, inference capability or performance claim is added.

### `06ca3c16` — Authorized MCP resource views

- [x] Implement deterministic resource/template discovery and reads as thin native
  query projections. Fixed capabilities, model/task/binding/resource pages and
  compiled model/mapping revision lists add no inventory or execution owner.
- [x] Bind canonical `zg://` URIs to the original native Service and exact operation
  or revision IDs; retain full-width decimal encoding, grant/feature discovery,
  native redaction, operation-kind permissions and original lifetime/refusal rules.
- [x] Bound URIs to 256 bytes and query contents to the existing 4 MiB result cap.
  Preserve native page continuations; refuse malformed/foreign references and
  oversized results without truncation. Native errors retain bounded owned data
  under current rmcp protocol error codes. No raw artifact/endpoint/file access.
- [x] Link accepted tool operations to their original resource when observation is
  granted. Reads share joined native dispatch; private cache scope and zero TTL
  preserve fresh reads. Reconnect and shutdown do not revoke retained outcomes.
- [x] Pass actual rmcp integration in minimal MCP (5/5, 5.50 s) and acquisition+MCP
  (7/7, 5.51 s): deterministic discovery, native query/result/error equivalence,
  exact full-width IDs, grants/redaction, canonical/foreign/stale URIs, URI/result
  bounds, accepted links, reconnect, count-based eviction and retained outcome
  reads after joined shutdown. Existing acquisition assertions remain intact.
- [x] Pass the complete final isolated assembled `scripts/check.sh` gate
  (583.73 s): 2,851 Rust test executions, zero failures and 123 explicit skips
  across 340 suites. Strict Clippy, feature boundaries, portable release CLI,
  actual TUI/Web, operational logs, installer and script checks pass. Full log,
  semantic outcomes and successful joined completion were inspected.

Notifications, HTTP hosting and M2 attachment remain separate units. Unchanged
acquisition/source/model/inference and physical-owner evidence is reused from
`bb28abdc`, `f9368ec1` and the accepted foundations. No model weights are acquired
and no new backend, mathematical or performance support is claimed.

### `f08e9148` — Bounded MCP control notifications

- [x] Expose `control-observations` as the original native cursor query. Accept
  current-core `subscriptions/listen` only for that canonical Service URI with
  immutable observation authority; advertise no list-change or legacy methods.
- [x] Bound the raw filter to one URI before rmcp intersection, including
  duplicates. Empty/excluded filters complete without a retained listener.
- [x] Register the original cursor before the initial URI-only hint. Poll the
  existing bounded ring at 100 ms, coalesce publications/gaps and preserve each
  consumer's independent native cursor. No event, operation or result store added.
- [x] Keep sends sequential under the original sixteen-request and five-second
  write limits. Preserve bounded native observation errors. Cancellation/EOF/Drop
  close request-local listeners without cancelling accepted Service work.
- [x] Join admitted listener scopes on adapter shutdown/EOF through a connection
  read/write guard and closure wake; release synchronous native dispatch before
  awaiting listeners. Late detached SDK handlers cannot reopen native admission.
- [x] Pass actual rmcp integration in minimal MCP (9/9, 5.52 s) and
  acquisition+MCP (11/11, 5.52 s): ACK/request correlation, initial hints, native
  cursor/resource equivalence and gaps, grants/privacy, raw filter bounds,
  cancellation isolation/reconnect, Service closure, EOF/Drop/joined shutdown,
  sixteen pending listens and stalled-writer cleanup. Existing acquisition and
  resource assertions remain intact.
- [x] Pass the complete final isolated assembled `scripts/check.sh` gate
  (309.79 s): 2,863 Rust test executions, zero failures and 123 explicit skips
  across 340 suites. Strict Clippy, architecture/feature boundaries, portable
  release CLI, actual TUI/Web, operational logs, installer and script checks pass.
  Full log, semantic outcomes and successful joined completion were inspected.

Qualification probes: initial minimal MCP scope reached 7 passed / 2 failed;
retry reached 8 passed / 1 failed. Acquisition scopes were not reached. Inspected
failures were fixture wire spelling (bounded page limits and u16 error statuses
must remain numeric) and hard-peer-EOF expectations: the peer can reject rmcp's
final listen response with `BrokenPipe`. Corrected only those test assumptions;
preserved native schema/error rules and explicit joined cleanup/Service usability.
The two deliberate hard-peer-EOF sites accept only success or exact `BrokenPipe`.

Other resource invalidations require their original owners' publication coverage.
The native ring is not complete operation/task/resource activity. HTTP hosting and
M2 remain independent; unchanged acquisition and physical-owner evidence is reused.

### `dacefedc` — Private loopback MCP HTTP

- [x] Add optional `mcp-http` and `Server::serve_http` over caller-bound loopback
  TCP using official rmcp Streamable HTTP and Hyper. Share the original native
  handlers, immutable grants, Service identities, resources and subscription ring.
- [x] Require one explicitly configured endpoint bearer before body collection or
  native dispatch. Redact configuration debugging and remove Authorization before
  SDK dispatch. Enforce exact numeric Host, reject every Origin, ambiguous metadata,
  legacy sessions/replay and paths/methods outside origin-form `POST /mcp`.
- [x] Use current-core request metadata, JSON responses and request-scoped SSE.
  The SDK's NeverSessionManager adds no event/session store; responses are no-store.
  Native and inference credentials are not implicitly MCP credentials.
- [x] Bound accepted connections to 32 and admitted requests to sixteen globally.
  Retain each lease through both body and actual SDK handler ownership; disconnected
  protocol workers cannot reopen capacity early. Limit headers/body/frame sizes,
  header/body reads and stalled writes, without expiring valid idle subscriptions.
- [x] Isolate peer IO failures and join connections, dispatch, native listeners and
  SDK handlers on host shutdown. Drop requests cleanup. Accepted native operations
  retain original cancellation, outcomes, expiry and reconnect ownership; closing
  the adapter does not shut down the independently owned Service.
- [x] Pass strict minimal HTTP Clippy and actual HTTP integration with minimal
  features (stdio 9/9, HTTP 4/4) and acquisition (stdio 11/11, HTTP 4/4), 113.43 s
  including compilation. Verify auth/protocol refusals before native effects,
  native/resource/schema parity, declared and streamed body bounds, read deadlines,
  independent SSE cancellation, lost acceptance receipts, reconnect, global capacity
  and joined shutdown/Drop. Reuse accepted unchanged acquisition/physical evidence.
- [x] Pass the complete final isolated assembled `scripts/check.sh` gate
  (807.73 s): 2,875 Rust test executions, zero failures and 123 explicit skips
  across 344 suites. Strict Clippy, architecture/feature boundaries, portable
  release CLI, actual TUI/Web, operational logs, installer and script checks pass.
  The complete log was scanned; semantic outcomes and joined completion were
  inspected. No failed or interrupted final-gate scope remains.

Qualification probes: the first focused run stopped before tests on strict
Clippy's nonminimal boolean lint; its equivalent Host check was simplified.
The second passed Clippy and stdio 9/9, then HTTP 3/4: the duplicate-Host fixture
expected 400 while the deliberate Host/Origin refusal returns 403. Corrected that
assertion only; the remaining bounds scope and both feature configurations pass.
The acquisition scope was not reached in either failed attempt. Every failed scope
and its available output was inspected before the successful retry.

This accepts private preconfigured loopback hosting only. Public OAuth discovery,
issuer/audience enforcement and remote TLS remain separate actual-consumer work;
no interoperable OAuth service is claimed. M2 native attachment and broader owner
invalidations remain independent. No model download, native execution authority,
additional run store or new physical backend qualification is introduced.

### `e0383178` — Native local control attachment

- [x] Add optional Linux `native` hosting over authenticated Unix HTTP/1.1 JSON,
  independently of MCP. Expose the existing restricted adapter through three
  versioned info/query/command routes; preserve fixed grants and host-relative
  management/acquisition context.
- [x] Publish explicit or private XDG endpoints with component-wise no-follow
  traversal, pinned parent ownership, owner-only modes and OS peer credentials.
  Hold the checked instance lock throughout host lifetime. Probe existing private
  sockets under that lock; only established absence/refusal permits stale cleanup.
  Preserve live/unresponsive owners and replacement socket inodes.
- [x] Pin `Connection` to the original live Service namespace. Use existing typed
  Query/Command inputs and canonical owned JSON results; operation/cancel wrap
  original adapter operations. No replacement Runtime, Shared, run/event store,
  stable durable identity or automatic mutation retry is introduced.
- [x] Share the accepted schema-directed exact-integer codec and stalled-write
  primitive with MCP. Preserve original serde formats, strict request fields,
  additive response metadata, native safe errors and accepted/completed statuses.
- [x] Bound connections/requests, headers, bodies, read/write and exchange time.
  Keep request leases through native dispatch and response IO; refuse unsafe
  protocol metadata and stale contexts before effects. Join admitted dispatch/IO
  on closure while accepted operations retain original collectors, receipts,
  cancellation, retention and reconnect ownership.
- [x] Expose pure inspection and download-status/observation metadata without
  cache/acquisition execution features. Move native inspection providers unchanged
  under their original capability gates; retain original provider tests.
- [x] Pass 29 focused executions across six suites (59.09 s including compilation):
  portable metadata 6/6, native-only socket integration 4/4, combined acquisition/
  MCP/native stdio 11/11, private HTTP 4/4 and native 4/4. Verify endpoint/live-owner
  refusal, stale recovery, replacement cleanup, fixed grants, version/context/
  integer/body/header/capacity bounds, native result/error parity, lost acceptance
  receipts, independent cursors, reconnect and joined shutdown/Drop.
- [x] Pass the complete final isolated assembled `scripts/check.sh` gate
  (738.97 s): 2,925 Rust test executions, zero failures and 123 explicit skips
  across 349 suites. Strict Clippy, architecture/feature boundaries, portable
  release CLI, actual TUI/Web, operational logs, installer and script checks pass.
  The complete log, semantic outcomes and successful joined completion were
  inspected; no failed or interrupted final-gate scope remains.

Inspected qualification failures: missing Rustix `std` dependency support, then
a strict nonminimal-boolean lint both stopped before tests. The next scope reached
portable metadata 2/3 and exposed fixture `StateSlot` spelling (`Kv` → `kv`).
Its retry passed metadata 6/6 and native 3/4; a narrow backtrace identified the
oversized-header refusal closing with unread bytes and a complete 431 response.
The test reader now accepts reset only after an exact Content-Length-framed 4xx/5xx
response; incomplete/successful resets still fail. Combined acquisition/MCP scopes
were not reached in those failed attempts. The successful focused run also exposed
two test-only MCP imports; they were gated before the strict assembled check.
The first assembled gate (158.66 s) passed feature-boundary checks, then stopped
at CPU all-target Clippy: a test-only Serialize import and an old writer struct
literal had not followed their shared-code extraction. Restored the test import
and used the existing bounded writer constructor; runtime assertions are unchanged.
The complete successful final gate follows both test-compilation corrections.

This accepts the initial owned control transport only. High-level attached
Client/ModelHandle and MCP, native SSE, request-scoped run/artifact streams,
additional unlike-feature result DTOs and headless/attach-or-embed bootstrap remain
open. Reuse unchanged acquisition/source/model/CPU and physical-owner evidence from
the accepted foundations and M1 units. No model weights or new backend capability.

### `e9f42a08` — Bounded native control events

- [x] Project `GET /zg/v1/events?after=<service>.<next>` directly from the original
  restricted observation query. Validate explicit canonical cursors, grants and
  Service state before HTTP 200; reject ambiguous query metadata, implicit
  `Last-Event-ID` resume and request bodies without effects.
- [x] Encode exact native pages, gaps and full-width identities through the shared
  wire codec and existing SSE library. Deliver an initial page, native changes and
  five-second empty heartbeat pages; terminal safe errors remain explicit.
  No event store, additional publication coverage or automatic replay is added.
- [x] Add typed cursor registration and caller-owned `ObservationStream` consumption
  to `Connection`. Preserve parser state on cancelled reads and advance the cursor
  only after complete delivery. Explicit reconnect, close and Drop retain original
  accepted operation, collector, receipt, cancellation and retention ownership.
- [x] Bound raw/encoded frames at 64 KiB and original pages at 64 events. Reuse the
  shared 16 request leases/32 connection slots, native worker joins, stalled writes
  and host shutdown. Opening is bounded through its first page; established reads
  use a per-frame idle deadline, with no ordinary 30-second exchange lifetime.
- [x] Advertise optional version-1 `Info.events` limits without breaking JSON-only
  older peers. Keep native transport optional and independent of MCP/execution.
  The two optional SSE dependencies reuse already locked package versions.
- [x] Pass all 20 focused executions across three suites (150.10 s including
  compilation): actual SSE-library framing/cursor fixtures 4/4, native-only Unix
  integration 8/8 and combined acquisition/MCP HTTP/native integration 8/8.
  Strict all-target Clippy passes for both feature combinations. The socket tests
  cover exact pages/IDs, ring gaps, independent readers, cancelled pending reads,
  explicit reconnect, unsafe opening refusals, shared capacity release and original
  operation/Service lifetimes. Both feature combinations keep an idle stream alive
  through seven five-second heartbeats beyond the ordinary exchange deadline.

- [x] Pass the complete final isolated assembled `scripts/check.sh` gate
  (486.50 s): 2,941 Rust test executions, zero failures and 123 explicit skips
  across 349 suites. Strict Clippy, architecture/feature boundaries, portable
  release CLI, actual TUI/Web, operational logs, installer and script checks pass.
  The complete log, semantic outcomes and successful joined completion were
  inspected; no failed or interrupted final-gate scope remains.

Inspected first focused failure: strict native-only all-target Clippy reached five
new test comparisons between `Box<str>` and `&str` and stopped with E0308 (17.26 s).
Corrected those comparisons with `.as_ref()`. No runtime tests or combined feature
scopes were reached in that attempt; the complete focused retry passed after the
corrections.

The next M2 consumer is high-level attached Client/adapter and typed-result parity.
Attached MCP, request-scoped run/artifact streams and process bootstrap remain
separate open units. Reuse unchanged physical/source/acquisition and initial native
endpoint evidence; controlled settings fixtures require no model-weight download.

### `5ed41ae4` — Typed attached control SDK and MCP

- [x] Add owned async `ControlClient` over the original direct adapter or native
  attachment. Return existing typed query/command/operation/cancellation and
  observation results; direct calls serialize nothing and construct no Runtime.
  Transport uncertainty remains distinct from native ErrorInfo and never retries.
- [x] Pin original Service identity and observed grants on typed native requests.
  Advertise grant-context support, preserve raw version-1 compatibility and refuse
  changed host grants before effects. Explicit reconnect adopts new host authority.
- [x] Decode exact response integers through original DTO schemas: full-width
  counters/counts stay exact, narrow numbers and numeric-looking text keep their
  types. Optional schema derives do not move execution or source/state owners.
  Minimal clients decode richer capability vocabulary; feature-specific result
  variants retain an explicit local DTO requirement and refusal.
- [x] Reuse one `ControlClient` in MCP stdio/private HTTP hosting. Intersect remote
  support, local schemas and immutable grants for tools/resources/subscriptions.
  Advertise listener inspection independently of management grants. Hold async
  admission through full response construction; cancellation ends only an exchange
  and joined host closure preserves accepted original operations.
- [x] Add typed SSE page consumption while preserving the last delivered cursor on
  unsupported result vocabulary, cancellation and explicit reconnect.

- [x] Pass 21 focused executions across six scopes: minimal response codec 6/6,
  SSE consumer 4/4 and typed control 1/1; combined CPU/checkpoint/acquisition/MCP
  HTTP/native discovery 1/1, response codec 6/6 and control/stdio/HTTP 3/3.
  Reuse the final minimal passes after the test-only helper rename; the remaining
  successful combined scope took 101.09 s including compilation. Strict all-target
  Clippy passes for MCP-only, native-only and the combined feature set.
- [x] Verify exact original references/results and full-width values, actual settings
  publication, retained outcomes, typed SSE delivery/cancel, changed-grant refusal
  before effects, explicit reconnect and actual stdio/HTTP tools/resources/
  subscriptions with joined closure. No trained-source or backend claim follows.

The complete final isolated assembled `scripts/check.sh` gate passed in
1295.597 s: 2,955 Rust test executions passed, zero failed and 123 ignored across
353 suites. Formatting, architecture/dependency and feature boundaries, strict
Clippy, portable CPU release build, TUI/Web/operational-log smoke, offline installer,
shell/Nix lint and qualification-script self-tests all passed. The gate used the
required private user/network namespace through `scripts/native-gpu.py`, with
`CARGO_BUILD_JOBS=8`, `RAYON_NUM_THREADS=4` and no model-weight downloads. Evidence:
`tmp/ps-m2-control-20261129-6805/gate.log`. No final gate scope failed or remained
interrupted; the earlier inspected focused failures and harness interruption are
resolved below.

Inspected diagnostic compile: the initial native-only build found a collision
between the new control error and the existing runtime ControlError import. The
original runtime import now has an explicit alias; full CPU/checkpoint/acquisition/
MCP HTTP/native library compilation passed. Review also corrected minimal MCP's
Tokio-util feature wiring and extended async admission through complete handler
response construction, preserving the prior joined lifetime.

The first focused run passed strict MCP/native Clippy and nine codec/SSE tests,
then exposed real typed ObservationPage decoding: a flattened enum's selected
schema branch skipped sibling sequence/timestamp fields. No combined-feature
runtime scope was reached (86.25 s). The decoder fix retains request normalization
and adds an original operation-finished page regression. The retry passed all
11 minimal codec/SSE/control executions, then combined-feature Clippy found a
320-byte direct-adapter enum variant (65.41 s). Share that immutable adapter with
Arc at control-view construction; direct dispatch remains native and clones cheap.
The next run retained all 11 minimal passes, then combined test compilation found
a helper module named `http` shadowing the dependency (49.79 s); renamed the helper.
A follow-up passed combined strict Clippy but was interrupted before runtime tests
(42.96 s) to restore the driver's required private-loopback setup. The completed
remaining scope follows those harness corrections; neither changes production
semantics or weakens isolation.

Next: foreground headless ownership and serialized attach-or-embed for this owned
control surface. Borrowed Client/ModelHandle, foreground run/artifact transport and
fully unlike-feature metadata remain open. Reuse unchanged inference, acquisition,
source/state/resource and physical-owner evidence; no model weights acquired.

### `81dbbce0` — Foreground control process ownership

- [x] Expose the original bound native endpoint before Service construction,
  delayed-publication identity checks and an opaque hold on the same file lock.
  Borrowed native completion waits retain ownership and are cancellation-safe.
- [x] Add foreground daemon and MCP stdio with explicit connect/embedded modes;
  auto attempts binding only after initial absence/refusal, never after an
  authenticated protocol/version/error response or busy/uncertain owner.
- [x] Reuse original Service, adapter grants, settings/cache context, operations,
  collectors and receipts. New hosts observe by default; --allow is explicit.
  Host-creation policy cannot silently configure an attached host. No new store.
- [x] Keep MCP stdout protocol-only and use the existing Service log policy.
  Nonblocking stdio and a bounded input pump permit signal cancellation without
  a blocked stdio thread. Join MCP scopes, Service and native hosting before
  releasing the original endpoint lock, including failed startup/host failure.

Focused qualification: 2/2 SDK ownership tests and 3/3 actual CLI process tests
pass. Cover delayed replacement/stale recovery, cancelled borrowed waits, lock
retention through cleanup, daemon settings outcomes/restart, concurrent auto with
one owner, explicit attached/embedded modes, version/live-error/unsafe-path refusal,
startup/idle signal handling and an actually full stdout pipe. Strict all-target
Clippy passes for native SDK, native-only CLI and MCP/cache CLI. Initial assembled
compilation passed (21.00 s); no new dependency versions were resolved.

Inspected focused failure: the first run passed all three Clippy scopes and both
SDK tests, plus two CLI tests, then the simulated 503 host was rejected as
`invalid_reply` because its fixture omitted the required `result: null` envelope.
It never created an owner (94.115 s total). Corrected the controlled response to
the actual native contract; all three CLI tests then passed in 6.821 s including build.
No production retry/fallback rule changed. All scopes are complete and inspected.

The required final isolated assembled `scripts/check.sh` gate passed in
865.818 s: 2,967 Rust test executions passed, zero failed and 123 ignored across
363 suites. Formatting, architecture/dependency and feature boundaries, strict
Clippy, portable CPU release, TUI/Web/operational-log smoke, offline installer,
shell/Nix lint and qualification-script self-tests passed. Both CPU-integrated and
minimal MCP process suites pass; no final scope failed or remained interrupted.
The gate used the private user/network namespace through `scripts/native-gpu.py`,
with `CARGO_BUILD_JOBS=8` and `RAYON_NUM_THREADS=4`; retained log:
`tmp/ps-m2-process-20261129-9771/gate.log`.
Reuse accepted unchanged source/acquisition, model execution, state/resource and
physical-owner evidence. No model weights acquired and no new backend qualification
is claimed.

Next: native foreground run/artifact transport and actual TUI/Web attachment;
borrowed Client/ModelHandle parity and broader unlike-feature result metadata
remain open. Backend/resource owners retain their independent lanes.

### `5f17ca79` — Owned foreground run streams

- [x] Share bounded adapter request validation and original target resolution with
  background inference, then consume the original foreground receipt directly.
  Preserve the existing run/private-detail output grants before submission.
- [x] Expose `ControlClient::run` with one non-cloneable direct/attached stream,
  exact original Service/initial request identity and final model/task metadata.
  Preserve ordered text, complete native output/usage/finish and terminal failures.
- [x] Add native SSE `/runs`, pinned Service/grant context, acceptance before output,
  bounded pull backpressure and original cancellation on peer/host/owner loss.
  Reuse the existing SSE parser/HTTP driver with independent 8 MiB run frames and
  64 KiB observation frames. No new run store, operation record, collector or retry.
- [x] Retain parser progress across cancelled reads and cache native/transport
  terminal failures distinctly. Refuse malformed identities, resume headers, lost
  terminals and unsupported advertised timing bounds without inventing success.

Focused qualification passed: strict minimal-native all-target Clippy; 7/7 native
parser/server unit tests, 1/1 typed-control integration and 11/11 native transport
scenarios. Cover worst-case escaping of a complete 1 MiB output, separate frame
limits, fixed grants/bounds/context, malformed or repeated acceptance, mismatched
terminals, cancelled partial UTF-8 reads and existing observer/host ownership.
The assembled library initially compiled in 7.160 s.

The single existing-source Qwen 0.8B lifecycle passed in 146.87 s (156.058 s with
build). Original, direct-owned and attached model outputs/usage/finish match; a
two-stage task preserves its original acceptance and final-stage result. Active
close/drop cancellation and host shutdown reach original retirement, foreign
Service ownership remains live, an explicit later request succeeds, and task/model
retirement plus Service cleanup join. No foreground run becomes a retained
background operation. No new model weights were acquired.

Inspected focused failure: the first driver passed all 19 source-free tests and
strict Clippy, then the learned fixture failed to compile because it selected
Tokio's multi-thread test runtime without that optional feature (99.387 s driver).
Changed only that fixture to the already-supported default test runtime; its
explicit retry passed as above. No production/dependency change or validation
scope was hidden by this correction. Independent source review found no remaining
blocking issue before the final assembled gate.

The required final isolated assembled `scripts/check.sh` gate passed in
1,014.125 s: 2,979 Rust test executions passed, zero failed and 124 explicitly
ignored across 363 suites. Formatting, architecture/dependency and feature
boundaries, strict Clippy, portable CPU release, actual TUI/Web/operational smoke,
offline installer, shell/Nix lint and qualification-script self-tests all passed.
The learned-source fixture remains explicitly ignored in the general matrix and
was executed separately above. No final scope failed or remained interrupted.
The gate used the private user/network namespace through `scripts/native-gpu.py`,
with `CARGO_BUILD_JOBS=8` and `RAYON_NUM_THREADS=4`; retained log:
`tmp/ps-m2-runs-20261129-2090/gate.log`. Applicable unchanged engine, scheduler,
source/cache, state, collector and physical-owner evidence is reused; this unit
adds no backend qualification or new model weights.

Next: actual TUI/Web attachment and its remaining native data needs. Borrowed
Client/ModelHandle parity, collected `.start()`/drainable cancellation, artifact
transport and broader unlike-feature result metadata remain open. Original backend,
state, source and resource owners retain their independent lanes and evidence.

### `e56d9333` — Explicit attached Web consumer

- [x] Add `web --connect PATH` over the original owned client, before local
  configuration reads or Service construction. Refuse host-creation policy;
  preserve fixed grants, Service identity and explicit failure without fallback.
- [x] Add a bounded portable control snapshot over original runtime/model owners,
  reusing the existing scheduler observation. Exclude source authority, raw paths
  and private diagnostics; unreported memory/placement facts remain absent.
- [x] Reuse the existing Web listener/authentication, Actions slot and bounded
  Response display for loaded-model observation, foreground invoke, exact unload
  and host-fixed allowlisted settings. No second Runtime, run/action store or
  collector. Native operation IDs retain configuration observation authority.
- [x] Drive synchronous presentation workers from one process-owned native reactor.
  Preserve startup signal ownership, native stream read deadlines and original
  output limits. Foreground close reports cancellation requested/outcome unobserved.
  UI shutdown detaches management observers and joins local workers without
  cancelling accepted host work or shutting down the foreign Service.
- [x] Gate actual UI controls by host grants and supported attached workflows.
  Configuration projection retains existence/byte staleness, protected field
  redaction and host-observed theme/chat preferences. Logs identify local Web
  observer activity; full remote logs are not transported.

Focused qualification: minimal snapshot authority/portable decoding test passed;
strict Web/native and Web-only all-target Clippy passed. Five frontend tests and
the offline locked production asset build passed. Three actual daemon/Web process
tests passed in 4.752 s including build: host-relative settings despite malformed
client-local YAML, exact grants/authentication, lost browser receipt, retained
settings/stale-write refusal, host survival, original Service pin on restart and
absent/unsafe/version/grant-context/busy endpoint refusal without local fallback.

Inspected failed scopes: an early format attempt preceded a newly declared module
file; final formatting is rerun after assembly. The first strict Clippy scope
failed on private interface visibility and one collapsible conditional (11.472 s);
those boundaries were corrected. The first process driver passed both strict
feature checks but lacked private-namespace loopback setup (43.005 s); reuse the
existing check.sh setup, without changing tests. Its retry passed two tests and
exposed a real settings parsing bug: a relative diagnostic name had no absolute
base directory (4.898 s). A fixed absolute diagnostic-only name repairs pure
parsing without filesystem access or policy authority. All three assertions then
passed unchanged. Failed logs remain with the focused evidence.

The single existing-source Qwen 0.8B Web lifecycle passed in 38.24 s (78.833 s
with build). An original ModelHandle and actual attached Web invocation match
text, prompt/completion usage and finish reason at the same registration and
original two-token output bound. Live scheduler/performance facts and private-path
omission, stale-registration refusal without another run, Web exit preserving the
native model, explicit reconnect/exact unload and joined owner cleanup all passed.
Unchanged foreground close/drop cancellation evidence is reused from 5f17ca79.
No new model weights were acquired.

The required final isolated assembled `scripts/check.sh` gate passed in
1,109.888 s: 2,988 Rust test executions passed, zero failed and 125 explicitly
ignored across 369 suites. Formatting, architecture/dependency and feature
boundaries, strict Clippy (including Web/native/TUI together), the new actual
process tests, portable CPU release, TUI/Web smoke, offline installer, shell/Nix
lint and qualification-script self-tests all passed. No final scope failed or
remained interrupted. The existing-source fixture is explicitly ignored in the
general matrix and was executed separately above. The gate used the private
mapped user/network namespace through `scripts/native-gpu.py`, with
`CARGO_BUILD_JOBS=8` and `RAYON_NUM_THREADS=4`.
Log directory: `tmp/ps-m2-web-attach-20261129-4393/`.
Applicable unchanged engine, scheduler, source/cache, StateRoot, resource,
collector and receipt evidence is reused. This unit authorizes no weight download
or new backend qualification.

Next: broader TUI/Web attachment and native data/action parity, including configured
loading/routes, cold inventories, full profiles, listener/acquisition controls and
serialized UI attach-or-embed. External-client settings changes currently require
manual Config refresh; original stale-write refusal remains authoritative.
Borrowed handles, collected/drainable cancellation, artifact streams and broader
unlike-feature result metadata remain separate open consumers.

### `29653f96` — Configured load over native attachment

- [x] Add `LoadConfigured { source, require_single }` over one original supervised
  Load operation and retained exact `Models` result. Capture the fixed host
  document once inside that operation; reuse original run/serve resolution,
  cold planning, admission, source binding, payload holds and atomic publication.
- [x] Carry the absolute host cache root through cold selection, GGUF geometry,
  GPU cache options and final declared loading. Preserve existing default-root
  wrappers and raw `LoadModel`; do not mutate environment or add acquisition.
- [x] Require model-management grant, configuration/cache context and compiled
  planner support before advertising `load_configured`. Explicit wire sources
  accept cached/catalog selectors and optional aliases; host paths/URLs remain
  trusted document inputs. No client roots or execution overrides cross the wire.
- [x] Enable attached Web load/load-and-run through the existing Actions slot.
  Check all run/output grants before load side effects; quick run rejects multiple
  configured routes before source preparation and uses the exact returned
  registration. Cancellation forwards to the native operation. UI exit detaches
  accepted loading and skips a following run; the Service retains loaded owners.
- [x] Reuse the original authorized-cache fixture helper for an actual attached
  Web lifecycle with a unique selector and fixed cache root distinct from process
  and browser defaults. Keep the learned fixture explicitly ignored in the
  ordinary matrix; no new model weights are authorized.

Focused qualification: strict minimal Web/native/TUI all-target Clippy passed;
five frontend tests and the locked offline production asset build passed. Seven
filtered SDK tests passed, including six new source-free contracts. Four actual
native/Web process tests passed (0.81 s; 45.703 s including build). The new
manage-models-only host advertises load but refuses load-and-run with HTTP 403
before native operation, Web receipt, model or cache side effects.

Inspected failed scope: the first SDK filter passed six tests and rejected one
new fixture at typed YAML parsing. `run.device` requires a sequence; correcting
that fixture from `cpu:0` to `[cpu:0]` made all seven pass. Production behavior
was unchanged. The first assembled gate passed its initial feature checks but
stopped at strict CPU Clippy on an unused test-helper import (151.733 s). The
first import correction exposed its serve-only caller during the next default
feature compile (11.267 s). Qualifying that call through the shared helper module
preserves both feature scopes. All failed scopes remain retained; the complete
assembled gate was rerun after this correction.

The single existing-source Qwen 0.8B configured-Web lifecycle passed in 130.34 s
(130.570 s with invocation overhead). It proves multi-route refusal before
publication, fixed-cache selector/snapshot identity, host context/output/active
policy, exact returned registration, original ModelHandle output/usage/finish
parity, occupied-route refusal, Web exit preserving the original owner, explicit
reconnect/unload and a fresh cached-selector load under the same host policy.
It joins Web/native/Service cleanup and preserves malformed browser-local config
and absent browser cache. Unchanged foreground close/drop cancellation evidence
is reused from `5f17ca79`; this learned fixture does not claim active-load physical
cancellation qualification. No new weights were acquired.

The required final isolated assembled `scripts/check.sh` gate passed in
898.264 s: 3,007 Rust test executions passed, zero failed and 126 explicitly
ignored across 369 suites. Formatting, architecture/dependency and feature
boundaries, strict Clippy, CPU/minimal/cache/serving/native/MCP/UI matrices,
portable CPU release, TUI/Web smoke, offline installer, shell/Nix lint and
qualification-script self-tests all passed. The final scope completed without
failure or interruption against the frozen source manifest. The existing-source
fixture remains explicitly ignored in the ordinary matrix and was executed
separately above. The gate used private mapped user/network isolation through
`scripts/native-gpu.py`, `CARGO_BUILD_JOBS=8` and `RAYON_NUM_THREADS=4`.
Focused, failed and final logs: `tmp/ps-m2-configured-load-20261129-6984/`.
Applicable unchanged engine, scheduler, source/cache, StateRoot, resource,
collector and receipt evidence is reused. No new backend qualification is claimed.

Next: broader TUI/Web native data/action parity, cold source/cache/device
inventories, full profiles, listener/acquisition controls and serialized UI
attach-or-embed. Per-request execution overrides remain separate from fixed host
policy. External-client settings changes still require manual Config refresh.
Borrowed handles, collected/drainable cancellation, artifact streams and broader
unlike-feature result metadata retain their separate consumers. Original backend,
StateRoot, scheduler, resource, collector and receipt owners remain unchanged.

### `4f21c195` — Attached host cache and device inventories

- [x] Add portable CacheInventory/DeviceInventory queries over original cold
  owners. Cache reads require observe plus maintain_cache and an absolute fixed
  host root; device reads require observe. No client paths, mutation grants from
  metadata, payload leases, operation entries or additional inventory stores.
- [x] Preserve original cache inventory limits and explicit failures; bound pages
  to 1–64 entries and responses to 256 KiB. Keep exclusive canonical digest
  cursors, safe labels, host route/refusal facts, checked timestamps and unknown
  device values. Minimal clients decode without local cache/model features.
- [x] Expose one 32-row cache page in attached Models with Next/First and exact
  digest load/run through existing host policy. Add read-only Devices. Keep
  provider/catalog/partial shelves, maintenance, acquisition and placement
  controls separate. Existing browser credentials and native grants remain fixed.
- [x] Refresh cold shelves on entry, explicit refresh, relevant original owner
  events or observation gaps. Coalesce reads, abort superseded client views and
  reset pagination; hot request/token refresh does not scan inventories.

Focused qualification: strict minimal Web/native/TUI all-target Clippy passed;
two minimal native and three cache-enabled SDK inventory tests passed. Six
frontend tests and the locked offline production asset build passed. Five actual
native/Web process tests passed in 0.96 s (28.058 s including build), including
34 controlled snapshots across two exact pages, redaction even with private
native grants, host-only reads, denied deferred effects, empty operation/model
ownership and joined Web/native/Service cleanup.
The existing authorized Qwen 0.8B lifecycle passed in 138.32 s (138.568 s
including invocation overhead). It reads the actual host cache page and loads
that exact observed digest through original host policy, while retaining prior
configured-load/output/usage/registration/reconnect/unload assertions and joined
cleanup. Unchanged physical cancellation/backend evidence is reused. All focused
scopes passed on their first execution; no new model weights were acquired.
The required final assembled `scripts/check.sh` passed in 1,142.092 s inside a
private user/network namespace: 3,014 passed, 0 failed and 126 ignored across
369 Rust test scopes. Formatting, architecture/dependency and feature boundaries,
strict Clippy, native/MCP/cache/acquisition/serving tests, the portable release CLI,
TUI/Web shell and installer fixtures, shell/Nix checks and qualification-script
self-tests passed. This does not infer new physical GPU qualification.
Evidence directory: `tmp/ps-m2-inventory-20261129-9774/`.

Next: broader TUI/Web attachment, provider/catalog/partial inventories, full
profiles, cache maintenance, listener/acquisition controls and serialized UI
attach-or-embed. Execution overrides, borrowed/collected handles, artifact streams
and broader unlike-feature metadata remain with their actual consumers. Preserve
independent backend, StateRoot, scheduler, source/resource and receipt owners.

### `0aa8dd89` — Attached cache maintenance

- [x] Make existing InspectCache/VerifyCache/AliasCache/ReclaimCache requests
  portable for minimal attached clients. Preserve original cache/Linux execution,
  absolute fixed host roots, immutable maintain_cache grants and bounded original
  Service operations/results. Unsupported hosts refuse before admission.
- [x] Gate native command advertisement and MCP discovery on actual host support
  and context. Reuse original capability queries and schemas; no new protocol,
  operation/result store or cache owner.
- [x] Expose inspect, verify, by-name alias, removal preview and explicit confirmed
  removal in attached Models. Bind results and previews to the exact digest and
  receipt. Preview remains advisory; apply revalidates readers and references.
- [x] Preserve safe typed Cached/CacheAlias/Reclaimed presentation in the existing
  latest Web receipt. Busy/referenced/incomplete reclamation is not reported as
  successful deletion; incomplete results preserve partial-work facts and warnings.
  Explicit cancellation forwards to the native operation; Web exit detaches.
- [x] Preserve browser auth/origin guards, one action slot, host identity and
  reconnect without replay. No local cache/config fallback or implicit acquisition.

Focused qualification: strict minimal Web/native/TUI Clippy passed. Three
minimal SDK/MCP maintenance tests and four cache-enabled tests passed; six
frontend tests and the offline production build passed. Six actual native/Web
process tests passed in 1.50 s (7.205 s including build), covering metadata versus
verification, post-preview reader holds, canonical-reference refusal, alias
idempotency/conflict, lost browser receipt, native retained results and reconnect.

Inspected failed scope: the first process batch passed five tests and failed the
new fixture's unauthenticated POST assertion. Its missing Origin correctly hit
403 before bearer validation. Supplying the valid browser Origin isolates the
intended 401 check; production behavior was unchanged. The complete affected
process batch then passed. Both scopes remain in the evidence directory.

Unchanged native bounded-hash/partial-reclamation cancellation and physical
model/run evidence remain applicable; no new model weights were acquired. The
required final isolated assembled `scripts/check.sh` passed in 1,048.535 s:
3,022 passed, 0 failed and 126 ignored across 369 Rust test scopes. Formatting,
architecture/dependency and feature boundaries, strict Clippy, the full native/
MCP/cache/acquisition/serving matrix, portable release CLI, TUI/Web shell and
installer fixtures, shell/Nix checks and qualification-script self-tests passed.
No new physical GPU qualification is inferred.
Evidence directory: `tmp/ps-m2-cache-maintenance-20261129-4119/`.

Next: broader TUI/Web attachment, provider/catalog/partial inventories, full
profiles, listener/acquisition controls and serialized UI attach-or-embed.
Execution overrides, borrowed/collected handles, artifact streams and broader
unlike-feature metadata remain with their actual consumers.

### `571eda1d` — Attached source discovery

- [x] Add portable SourceInventory over the original fixed configuration snapshot,
  curated discovery and target catalog. Require observe/manage_sources and fixed
  host context; bound sources, catalog and curated pages to 64 plus the shared
  256 KiB metadata limit. No local folder scan, retained operation or new owner.
- [x] Preserve host target status, payload holds and source kind/enabled/configured
  facts without paths, scopes, recipes or inferred execution/acquisition permits.
  Keep minimal clients independent of local model/cache/acquisition features.
- [x] Expose read-only attached Discover beside independently authorized cache
  shelves. Local and curated browsing use existing BrowseSources operations;
  online metadata needs explicit intent, immutable online_sources and actual host
  support. Repository files, source edits and acquisition remain separate.
- [x] Bind each page to its exact source/kind/query/page/cursor/online intent.
  Strip local selectors and private failures before browser results/logs, preserve
  cancellation and detach through original operation IDs, and never replay on
  reconnect. Hot snapshots retain pending/results; cold inventory invalidation
  resets stale pages. Sources/Settings owner events refresh the cold view.

Focused qualification: strict minimal Web/native/TUI all-target Clippy passed.
Four minimal SDK inventory tests and six acquisition-enabled source-inventory
checks passed; six frontend tests and the offline production build passed.
Seven actual Web/native process tests passed in 1.81 s (67.111 s including build),
including two exact local pages, filtering, payload holds, source-only grants,
private-native/browser-safe results, refused online/deferred actions, lost browser
receipt recovery and native operation retention without replay across reconnect.
Original host configuration and browser-local files remain unchanged; no models
were loaded or weights acquired. All executed focused scopes passed initially.

Independent review corrected a live-snapshot dependency that could clear a pending
browse, and removed private native causes from the complete browser failure path
before validation. Reuse unchanged provider cancellation, acquisition/publication
and physical model/run evidence. The required final isolated assembled `scripts/check.sh` passed in 1,215.182 s:
3,034 passed, 0 failed and 126 ignored across 369 Rust test scopes. Formatting,
architecture/dependency and feature boundaries, strict Clippy, native/MCP/cache/
acquisition/serving tests, the portable release CLI, TUI/Web shell and installer
fixtures, shell/Nix checks and qualification-script self-tests passed.
All executed scopes passed initially; no new physical GPU qualification is inferred.
Evidence directory: `tmp/ps-m2-source-discovery-20261129-6473/`.

Next: broader TUI/Web attachment, source edits/repository-file inspection, partial
inventories, full profiles, listener/acquisition controls and serialized UI
attach-or-embed. Execution overrides, borrowed/collected handles, artifact streams
and broader unlike-feature metadata remain with their actual consumers.

### `261dc4fa` — Attached source management

- [x] Reuse original ReadSources/ReplaceSources and the existing Actions slot for
  attached source editing. Require observe/manage_sources/private_details and
  fixed advertised host support; read-only inventory/browse grants are unchanged.
- [x] Expose a safe source list and exact native observation ID as an opaque
  32-character token. Keep local roots private; validate remote name/kind/scope
  and bounded input through original discovery rules.
- [x] Restore hidden local scopes only by the original local name/kind before
  native replacement. Refuse supplied/new local roots, local renames and
  local/provider conversions. Preserve original target and exact-byte conflict
  checks; expired/foreign/wrong-kind observations never rebase automatically.
- [x] Stage editor changes until explicit Save changes. Keep the observation,
  draft and pending receipt across hot/cold refreshes and failures; Refresh sources
  explicitly obtains a new snapshot. Original cancellation, detach, safe errors
  and bounded retained operation ownership remain authoritative.
- [x] Keep source removal confined to configuration. No new SDK command, store,
  filesystem root, acquisition, runtime or source/cache owner.

Focused qualification: strict minimal Web/native/TUI all-target Clippy passed;
six frontend tests and the offline production build passed. Actual Web/native
process coverage passed five minimal tests (1.83 s; 5.090 s including build) and
eight acquisition-enabled tests (1.93 s; 16.273 s including build), with two existing
learned lifecycle tests explicitly skipped. The new controlled source-management
case covers staged publication, hidden-root restoration, private-detail grants,
root/provider injection refusal, exact-byte staleness, wrong-kind/foreign/count-
evicted observations, lost receipts and reconnect without mutation replay.
Original source/cache fixture bytes and browser-local files remain unchanged.

Inspected failed scope: the first minimal process batch passed four tests and
failed the new fixture because its 64-entry operation query exceeded the fixture's
explicit eight-record retention. The original invalid_page refusal was correct.
Using an eight-entry query fixed the fixture; production bytes were unchanged.
The entire affected minimal target and acquisition-enabled target then passed.
Both scopes remain in the evidence directory.

Reuse original native source/local-root/staleness, operation expiry/cancellation
and joined ownership evidence, plus unchanged physical model/provider evidence.
No new model weights were acquired. Final isolated `scripts/check.sh` passed in
512.725 s: 3,036 passed, zero failed, 126 explicitly ignored across 369 Rust
scopes. Release CLI, TUI/Web process fixtures, installer, shell/Nix and
qualification-script checks passed.
Evidence directory: `tmp/ps-m2-source-management-20261130-8578/`.

Next: repository-file inspection, partial inventories, full profiles,
listener/acquisition controls and broader TUI/Web attachment with serialized
UI attach-or-embed. Execution overrides, borrowed/collected handles and artifact
streams remain separate consumers.

### d989e01e — attached repository inspection

- [x] Add portable InspectRepository request and original File/Repository metadata
  to the owned control boundary. Execute only on acquisition/Linux hosts with
  fixed configuration and manage_sources/online_sources/private_details; Web
  additionally requires observe. No acquire grant or cache context is needed.
- [x] Reuse original Sources::repository recorded work, immutable provider pin/tree
  resolution, metadata admission, file/path limits, payload holds and retained
  operation ownership. Trusted AcquisitionContext.transport remains host-only.
- [x] Preserve complete bounded observations: original 4,096-file resolver limit
  and 256 KiB management metadata refusal, with no truncation or 64-row page cap.
  Lookup/cancel enforce repository grants; no new store or execution owner.
- [x] Project explicit attached inspection into a read-only file table. Validate
  returned provider/repository/pin and requested immutable identity; retain safe
  branch refs, relative paths, roles, unknown sizes and exact decimal byte counts.
  Keep local/object/credential paths and private failures outside browser results.
- [x] Retain dedicated repository pending/result state across cold/status refresh.
  Original cancellation, lost receipts, UI detach and reconnect never replay work.
  File selection, acquisition and model loading remain separate actions.

Focused qualification passed on the first run: strict minimal Web/native/TUI
all-target Clippy; three minimal and five acquisition-enabled SDK repository tests;
six frontend tests and the offline production build. Actual Web/native process
coverage passed five minimal tests (1.88 s; 24.700 s including build) and nine
acquisition-enabled tests (2.12 s; 40.480 s including build), with two existing
learned lifecycle tests explicitly skipped. The controlled process case covers
HF/GitHub pin/tree metadata, nonregular exclusion, branch and exact commit identity,
unknown/wide/zero sizes, payload holds, more than 64 files, complete oversize
refusal with the original native result retained, privacy, lost receipts, exact
cancel and UI detach/reconnect without replay. No payload IO, cache publication,
model load or new model-weight download; original configuration/local files stay
unchanged. Reuse original candidate parser/admission and unchanged physical evidence.

Inspected initial full-gate scope: 1,520 Rust executions passed across 138 scopes
with zero test failures and 68 explicit skips before plain-Web strict Clippy
rejected the unused Repository presentation variant. Narrowed only its CLI feature
guard and matching TUI arm; portable SDK metadata is unchanged. Plain Web, minimal
TUI and Web/native/TUI all-target Clippy then passed. Preserve the failed gate.log
and focused retry logs separately from the final assembled run.
Final isolated `scripts/check.sh` passed in 889.763 s: 3,041 passed, zero failed,
126 explicitly ignored across 369 Rust scopes. Release CLI, TUI/Web process
fixtures, installer, shell/Nix and qualification-script checks passed.
Evidence directory: `tmp/ps-m2-repository-inspection-20261130-9943/`.

Next: partial inventories, full profiles, listener/acquisition controls and broader
TUI/Web attachment with serialized UI attach-or-embed. Execution overrides,
borrowed/collected handles and artifact streams remain separate consumers.

### 1366b42d — attached partial checkpoint inventory

- [x] Add portable PartialInventory/PartialPage/PartialEntry over original
  ControlPlane::cached_partials, with defaulted actual-host capability and
  observe/maintain_cache plus a fixed absolute management root. Minimal clients
  retain exact DTO/wire support; MCP discovery intersects host support and grants.
- [x] Validate offset 0–4096, limit 1–64 and checked arithmetic before IO. Preserve
  original whole-scan record/path/byte bounds, explicit failures, duplicate order
  and missing-root absence; retain the 256 KiB response bound. Each positional
  page is a fresh sample, with no retained snapshot, new operation or store.
- [x] Add attached read-only Transfers with independent cache/partial cursors,
  explicit First/Next/Refresh, duplicate selection by prefilter position and exact
  decimal strings/BigInt sizes. A checkpoint key grants no live-transfer,
  snapshot, resume, load, deletion or acquisition authority.
- [x] Keep partial errors separate from valid cached/source observations. Original
  cold invalidations reset both cursors; captured request revisions suppress
  superseded responses, and shelf/credential changes abort and discard old reads.
- [x] Exercise controlled duplicate and wide-size records alongside a genuine
  active checkpoint and canonical snapshot. Retain original admission/writer
  owners, private-error filtering, unchanged cache bytes/bindings, no operation
  publication and independent Web detach/reconnect. No model-weight download.

Focused qualification passed: strict plain-Web, minimal-TUI and Web/native/TUI
all-target Clippy; three minimal and five cache-enabled SDK/MCP tests; eight
top-level frontend tests (the controller wrapper executes three browser-runtime
cases) and the offline production build. Actual Web/native processes passed five minimal tests and ten
cache/acquisition-enabled tests, with two existing learned lifecycle tests skipped.
The latter suite took 1.93 s (10.145 s including the focused rebuild).

Inspected the initial process-suite failure: nine passed, one fixture failed and
two were skipped. The filesystem comparison helper refused an original disposable
by-name symlink before host construction. Corrected only that helper to record
link targets without following them; the complete affected process suite then
passed. Keep the failed web-process.log separate from web-process-final.log.
Controller tests establish independent cursors, reset/coalescing and stale-response
suppression; process assertions establish real native/browser HTTP behavior, not
rendered-browser interaction. Reuse unchanged physical inference/checkpoint and
original acquisition recovery evidence; no backend, model or recovery path changed.

The complete final isolated `scripts/check.sh` gate passed in 1,130.573 s:
3,051 passed, zero failed and 126 explicitly ignored across 369 Rust scopes.
Portable release CLI, TUI/Web process fixtures, installer integrity, shell/Nix and
qualification-script checks all passed. No further source correction was needed.
Evidence directory: `tmp/ps-m2-partial-inventory-20261130-3148/`.

Next: attached profile inventory/lifecycle through original Settings operations
and the existing action slot. A trusted named-profile namespace must not be
inferred from a portable --config document's sibling directory. Original activate
only validates; future-action selection needs an explicit consumer contract and
cannot silently replace immutable host policy or admitted owners. Listener/
acquisition controls and broader TUI/Web attachment with serialized UI
attach-or-embed remain open. Execution overrides, borrowed/collected handles,
unlike-feature metadata and artifact streams remain separate consumers.

### 7b20a083 — attached profile inventory and lifecycle

- [x] Add portable ProfileInventory/ProfilePage and defaulted actual-host
  profile_inventory support. Require observe/manage_settings and a proven named
  ConfigurationTarget namespace; a portable same-path document grants no sibling
  authority. Validate safe exclusive cursors and limits 1–64 before IO.
- [x] Reuse the original bounded whole-directory inventory, missing-root behavior
  and 256 KiB response limit. Sort the complete name set, including synthetic
  default, before paging. Inventory publishes no operation or new store.
- [x] Project Read/Create/Copy/Validate/Update/RemoveProfile through original
  Settings operations and retained outcomes. Enforce original Service identity,
  Settings kind, retained success, exact target/missing-file policy and namespace
  before admission. Preserve private-detail grants, hidden local-root checks,
  exact-byte conflicts and source anchoring across default/named directories.
- [x] Keep default and the immutable host-selected profile protected from removal.
  Activation, raw replacement and a browser-selected host policy are not part of
  this unit. Original Settings::activate only validates; future-action selection
  remains an explicit separate consumer.
- [x] Add attached 32-row Profiles pages and explicit First/Next/Refresh. Named
  reads use the bounded cold-read slot; lifecycle actions use the original Actions
  worker. Retain one observation slot. Bind tokens to selector, bytes and existence;
  identical documents never share selection authority.
- [x] Preserve fixed-host @active reads/edits independently of sibling inventory.
  Inactive reads, edits and drafts do not change host presentation or chat policy.
  Invalid YAML retains a safe observation for validation/removal without exposing
  private content; unsupported raw replacement and activation stay unavailable.
- [x] Exercise controlled native and actual Web process fixtures for namespace/
  grant refusal, paging, stale/evicted observations, private fields, source
  identity, host/default protection, lost receipts and reconnect ownership.
  Add rendered Firefox coverage for paging and lifecycle controls. No model IO.

Focused qualification passed: nine top-level frontend tests and the offline
production build; strict plain-Web, minimal-TUI and Web/native/TUI all-target
Clippy; seven profile tests in each minimal/full SDK configuration; and six
original settings regressions. Actual Web/native process suites passed six minimal
and eleven cache/acquisition-enabled tests, with two existing learned lifecycle
tests explicitly skipped. The rendered Firefox run passed real paging, create/
open, inactive theme draft/save, native validation/copy, absent activation/raw
controls, removal cancel/confirm, reload and independent observer retirement
(9.483 s). Reuse unchanged physical inference/checkpoint/acquisition evidence.

Inspected both failed scopes before retry. The first SDK compile failed at the
new test's incorrect Sources::read call; corrected it to original Sources::list.
The first minimal process run passed four and failed two: a portable-host profile
denial checked a stale token before capability (409 instead of original 403), and
the new fixture requested a 64-row operation page from an eight-row retention
policy. Restored capability refusal before token lookup, preserving existing test
expectations, and corrected the fixture to request eight rows. Retain initial
minimal-sdk.log/minimal-web-process.log separately from the successful final
scopes. No failed or interrupted scope is treated as acceptance.

The first isolated full gate stopped at strict SDK-test Clippy: replace the new
one-element &[local.clone()] fixture argument with std::slice::from_ref(&local).
Applied the test-only correction and preserved gate.log (167.086 s) separately.
The complete final isolated `scripts/check.sh` passed in 1,077.396 s: 3,066 passed,
zero failed and 126 explicitly ignored across 369 Rust scopes. The actual profile
process fixture passed in both applicable full-gate configurations. Portable
release CLI, TUI/Web process fixtures, installer integrity, shell/Nix and
qualification-script checks all passed. No further source correction was needed.
Execution evidence: `tmp/ps-m2-profile-management-20261130-5592/`, with the final
complete gate in gate-final.log.

Next: attached listener/acquisition controls and broader TUI/Web attachment with
serialized UI attach-or-embed. Future-action profile selection requires an
explicit contract; it cannot replace immutable host policy or admitted owners.
Execution overrides, borrowed/collected handles, unlike-feature metadata and
artifact streams remain separate consumers.

### 18ded29e — attached listener controls

- [x] Make original Listener query/result and StartListener/StopListener requests
  portable without local serve. Preserve actual host capability advertisement,
  domain grants and explicit no-serve refusal before operation admission.
  Attached MCP discovery intersects peer support and grants; direct schemas
  continue to omit unsupported execution.
- [x] Project listener inspection independently of management permission. Keep
  original Service/generation IDs as exact decimal strings and addresses as
  numeric socket-address text. Leave unavailable counters/scope/auth facts absent.
- [x] Add attached start with explicit ready alias/registration and numeric
  loopback address. Resolve the original exact ModelReference and require a
  matching native Listener outcome. Native serving defaults remain unauthenticated;
  host profile credentials/policy are not inherited. Browser input grants no
  credential, remote-bind, automatic model-load or configuration authority.
- [x] Pin the complete observed ListenerReference at stop confirmation, preserving
  original wrong-Service/stale-generation/address checks and joined retirement.
  Keep embedded Start/Stop and its profile behavior unchanged.
- [x] Reuse the existing Actions slot, native operation retention, cancellation
  forwarding and safe error projection. Receipt loss/reconnect never replays work;
  Web retirement leaves accepted listeners with Service, whose shutdown joins them.
- [x] Add controlled support/grant/refusal process coverage and explicit existing-
  source CPU acceptance with two aliases, exact HTTP scope/text/usage/finish,
  stale/replaced listener refusals and independent Web/Service cleanup. Extend the
  existing Firefox harness for rendered listener selection, reload and confirmed
  stop; its timeout retires the test process group and disposable profile.
  No new model download or production fixture seam.

Focused qualification passed: strict SDK `native,mcp` and `serve,native,mcp`
all-target Clippy; 5 minimal and 6 serving listener tests; strict plain-Web, minimal-TUI and
Web/native/TUI all-target Clippy; 1 browser grammar test; 9 top-level frontend
tests and offline production build; 7 minimal and 12 serving Web process tests
(the latter deliberately leaves 3 learned-source tests ignored). The explicit
existing-source listener acceptance passed in 43.898s, including real Firefox
(`listener-browser-done`) against a copied Web/native/TUI binary without local
serve, original native/HTTP text/usage/finish equality, exact alias scope,
lost receipt/reconnect, stale-reference refusal and joined owner retirement.
No download or new physical GPU qualification is implied.

Two failed scopes were inspected and retained. The first serving process run
passed 11 tests but the existing profile fixture saw `endpoint_busy` on its third
sequential endpoint bind after joined shutdown. Static ownership review found no
new endpoint lock owner; concurrent subprocess descriptor inheritance is an
unconfirmed explanation, not an established diagnosis. The unchanged full suite
then passed all 12 tests in 9.465s; no production lock behavior or profile fixture
was modified. The first learned run incorrectly omitted both bearer and Origin
while expecting 401, and received the correct 403 Origin refusal. Its request now
supplies the existing same-Origin value so authentication is tested independently;
the complete learned/Firefox scope then passed.

Evidence is retained in `tmp/ps-m2-listeners-20261130-9377/`: original failures in
`web-process.log` and `learned-browser.log`, accepted reruns in
`web-process-final.log` and `learned-browser-final.log`, plus individual focused
logs. The final assembled user/network-isolated `scripts/check.sh` gate passed
at exit 0 in **1031.208s**: **3078 passed / 0 failed / 126 ignored** across
369 Rust test scopes. CPU strict Clippy, feature boundaries, optimized release,
terminal/frontend fixtures, installer, shell/Nix and qualification-script checks
all passed. The existing profile fixture and new listener process test also
passed within this gate. No further source correction was needed; the 14 owned
source/test files match the assembled bytes captured before the gate. Final gate
output is in `gate.log`. Reuse unchanged engine, scheduler, StateRoot, resource,
collector, receipt and physical backend evidence.

Next: explicit attached acquisition preview/pull controls through original native
operations, with original consent/pins/cache identity/payload holds and ownership.
Future-action profile selection, broader TUI/Web attachment and serialized UI
attach-or-embed, execution overrides, borrowed/collected handles, unlike-feature
metadata and artifact streams remain separate consumers.

### `e98a6637` — attached acquisition preview and pull

- [x] Make acquisition request/result metadata portable without local acquisition
  or model features, including exact catalog vocabulary. Preserve original native
  execution gates, grants, host context, bounded operations and source/cache owners.
  MCP direct schemas omit unsupported execution; attached schemas use peer support.
- [x] Expose separate attached preview and acquisition actions. Preview remains
  metadata-only; online metadata needs its own grant. Pull requires explicit
  consent and a complete pinned file selection or exact compiled catalog target.
  Preserve original closure validation, payload holds, transfer bounds and publication.
- [x] Bind results to original request identity and expose safe metadata with exact
  Service/sequence IDs and decimal byte counts. Keep private details optional and
  original custom-cache receipts authoritative; never load by substituting a digest
  into the observer's default cache.
- [x] Reuse the shared Actions slot and native cancellation/retention across lost
  receipts, Web retirement and reconnect. No automatic replay, transfer-control
  fiction, new store or runtime. Service shutdown joins accepted transfers.
- [x] Add explicit daemon/MCP host grants for preview/acquisition. Configure the
  original fixed cache root only when those grants are selected, preserve its
  persisted disk limit, and use the existing default only when metadata is absent.
  Bootstrap remains read-only; offline refuses online-source/acquisition grants.
- [x] Add attached Models/Discover draft selection and safe result presentation.
  Preview-derived pins require the matching receipt; edits/disconnect clear consent.
  Complete independent immutable intents remain confirmable without preview or
  inventory grants. Preserve exact file/subfolder bytes and known payload holds.
- [x] Add controlled three-byte LICENSE transfer process coverage, explicit offline
  daemon coverage and actual Firefox interaction against a minimal attached client.
  Share the existing bounded browser process-group cleanup helper. No model download.

Qualification evidence: `tmp/ps-m2-acquisition-20261130-1729/`.

- [x] Pass strict Clippy for minimal and acquisition-enabled SDK/native/MCP,
  plain Web, minimal TUI, and Web/native/TUI with and without acquisition.
  Pass five acquisition-focused SDK tests in each configuration, both existing
  native MCP acquisition regressions, and the attached browser grammar test.
- [x] Pass all 8 minimal and all 14 acquisition-enabled actual Web/native process
  tests. The final enabled scope took 8.201 s including compilation. It verifies
  pinned previews, exact original retained/cache identity, immutable grants,
  private errors, no unintended model load, payload holds, cancellation, lost
  receipts, detach/reconnect and joined host shutdown with controlled bytes.
- [x] Pass the actual Firefox flow against the separately built minimal Web client
  without local acquisition/model features (9.323 s). Exactly three explicit
  metadata previews and one confirmed pull; validate editing and consent,
  immutable pin, exact original result, mobile width and reload without replay.
  Pass the existing nine frontend tests and regenerate the tracked bundle.
- [x] Pass the final assembled isolated `scripts/check.sh` gate in 1136.862 s:
  3086 passed / 0 failed / 126 ignored across 369 reported Rust test scopes,
  plus strict feature/architecture checks, portable CPU release, actual TUI/Web
  harnesses, frontend tests/build, offline installer integrity and script checks.
  `gate.log` ends with the complete-gate success marker and exit 0. Final source
  hashes match the tested assembly; preserve root README, unrelated Cargo.toml
  edit and both older untracked UX11D handoff files byte-for-byte.

Inspected failed scopes are retained. The first Web/native/TUI compile required
portable request equality derives and two existing completion match arms. The
acquisition-enabled Clippy scope exposed a pre-existing curated-result binding
outside its model feature guard; move the existing guard to the whole binding.
The first complete gate stopped at the model-enabled strict Clippy boundary
(62.171 s), where that moved guard exposed a collapsible nested conditional;
combine its equivalent conditions and restart the entire gate. Preserve that
scope in `gate-clippy-failed.log`.
The first process scope exposed a fixture assumption that HTTP 400 bodies were
JSON; accept the existing safe text response. The next process scope and its
diagnostic rerun proved legitimate native resource refusal: repository metadata
needed 83,886,080 bytes while a held transfer reserved 75,628,544 of the shared
134,217,728-byte staging pool. Serialize only those two fixtures through their
joined shutdown; retain production limits and admission unchanged. The first
Firefox scope passed acquisition but assumed Models remained selected after
reload; explicitly reopen Models from the restored Home view. Every affected
scope then passed as recorded above. Connector timeouts did not interrupt the
durable jobs; inspect their completion and current bytes before retrying edits.
Reuse accepted listener/physical-owner evidence from `18ded29e`; no model-weight
download or unrelated backend qualification was performed.

Next: original-owner live transfer observation/control, broader TUI attachment
and serialized UI attach-or-embed. Future-action profile selection, execution
overrides, borrowed/collected handles, unlike-feature metadata and artifact
streams retain their separate consumers and owners.

### `196f5e05` — attached live download observation and control (30 Nov)

- [x] Add portable DownloadRef/View and Query::Download over the original current
  or last terminal slot. Keep Service operation IDs and cold partial keys distinct;
  source/path metadata stays private and bounded, counts preserve exact integers.
- [x] Add default-denied control_download authority and actual-host capabilities.
  Pause/resume/cancel dispatch directly to the original owner while the admitted
  pull occupies its existing worker; no new operation, store, executor or runtime.
  Foreign/stale/terminal references refuse; acknowledgement retains the exact ref.
- [x] Expose the same typed projection through native attachment and MCP schemas.
  Minimal clients decode without local acquisition; unsupported hosts refuse and
  older absent capability/grant fields remain false. Explicit foreground host
  control grants create no acquisition context or cache data, including offline.
- [x] Attach the existing Downloads panel with exact byte/file/rate/ETA arithmetic,
  original event refresh and independent read warnings. Controls need the fixed
  grant, matching Service and connected observation, without replacing the active
  acquisition receipt. Reload/reconnect never replay control or acquisition.
- [x] Add controlled 1 KiB LICENSE process coverage for proper-prefix pause,
  response retirement, pinned validator/range reopen, retained cache receipt,
  stale selections, independent grants, cancellation and paused Service shutdown.
  Reuse the bounded Firefox helper for a minimal-client resume/pause/reload/
  reconnect/resume flow. No new model-weight download.
- [x] Recover and inspect the interrupted focused results: 4 minimal and 6
  acquisition SDK tests, 1 browser grammar test, 8 minimal process tests,
  9 frontend tests/build and all six strict feature Clippy scopes passed.
- [x] Fix native stale/state-conflict classification at the original control
  boundary: typed State becomes 409 download_conflict; closed Service remains
  503 service_closed. Strengthen exact-slot/terminal/replacement/grant regression.
- [x] Pass recovered acquisition-host process suite 15/0 (3.72s; 9.443s with build)
  and actual minimal-client Firefox transfer flow 1/0 (8.29s; 8.488s invocation).
  Check original pinned Range/body release, operation/cache receipt, reload and
  process reconnect without replay, cancellation and joined paused shutdown.
- [x] Complete the final assembled isolated scripts/check.sh gate: 3,094 Rust
  executions passed, zero failed, 126 explicitly ignored across 369 suites;
  1,196.193s. Strict/feature checks, all 58 serving tests, portable release CLI,
  actual TUI/Web, installer, shell/Nix and qualification-script checks passed.
  Recovered the completed exit-zero job and inspected every suite; all changed
  source/test/assets preceded this gate. No redundant full rerun.
- [x] Revalidate the final typed-State classifier with all six acquisition/native/
  MCP download tests: 6/0, 9.557s invocation, private user/network isolation.
  This closes the source-timing gap after the earlier process/Firefox runs;
  their unchanged acquisition/UI/lifetime paths retain applicable evidence.
  Recovery logs: tmp/ps-m2-transfers-recovery-20261130-3676/, including
  gate.log and final-download-tests.log;
  original focused logs: tmp/ps-m2-transfers-20261130-4834/.

The first minimal SDK Clippy scope rejected a feature-dependent Boolean match in
MCP schema filtering; the equivalent feature-aware conjunction passed the rerun.
Static fixture review corrected cold-recovery counter expectations and synchronized
native blocked reads before asserting exact pause checkpoints. Recovery inspected
both 14/15 process failures: the original stale 503/409 classification defect,
then the fixture's duplicate read of a single process startup URL. Keep the original
Browser handle and replace it once at reconnect; production startup is unchanged.
The SDK regression passed 6/0 after the classifier fix; its final equivalent typed
State form avoids diagnostic-string matching and passed the final six-test rerun.
The assembled gate compiles that acquisition path; its ordinary library matrix
runs the portable metadata tests, so those scopes are recorded separately.
All failed scopes are retained in their original logs. Production pause/resume,
resource limits and original executor range/validator ownership remain unchanged.
Independent numerical/backend evidence is reused within its existing scope.

Next: broader TUI attachment and serialized UI attach-or-embed. Future-action
profiles, foreground handles, unlike-feature metadata and artifact transport
retain their existing consumers and owners.

### `04afb525` — attach TUI and serialize UI ownership — 30 Nov

- [x] Share original process bootstrap across native TUI/Web/daemon/MCP. Preserve
  checked absence, endpoint reservation before Service creation and joined lock
  lifetime on success, browser-bind failure, signal and transport failure.
- [x] Add explicit TUI command and embedded/connect/endpoint/instance options;
  new local UIs retain their Client, published endpoints default to observe-only.
  Attached host-creation flags refuse before reading client-local configuration.
- [x] Reuse the accepted attached action adapter for TUI loaded-owner observations,
  invocation, exact unload and listener controls, retaining original authority,
  foreground cancellation and Service-owned accepted work across disconnect.
- [x] Keep original portable facts separate from native runtime/source diagnostics;
  unavailable TUI cold controls refuse before local filesystem access. Coalesce
  remote snapshots in one bounded, cancellation-aware joined observer worker.
- [x] Pass six isolated UI-bootstrap process tests, eight existing minimal attached
  Web process tests and strict minimal Web/native and TUI/native Clippy.
- [x] Pass exact portable identity/unknown-state, attached render/grant/disconnect
  and CLI host-option grammar tests (3/0).
- [x] Pass actual source-free attached PTY cold/quit/SIGTERM and stalled-snapshot
  shutdown checks: 2/0, final 0.36s. Verify terminal/mouse restoration, untouched
  invalid client configuration, original Service survival and bounded observer
  exit while its response remains withheld.
- [x] Pass the existing authorized Qwen 0.8B CPU PTY lifecycle: 1/0, 88.47s.
  Original ModelHandle and attached TUI match text, prompt/completion usage and
  finish; exact registration/counters, admitted foreground quit cancellation,
  zero surviving requests, reconnect/exact unload and joined cleanup pass.
  No model download. Final focused invocation 102.346s including build/Clippy.
- [x] Pass strict composed native CPU/TUI/Web/acquisition and portable CPU/TUI/Web
  feature checks; formatting and independent identity/lifetime review pass.
- [x] Preserve the original Web host-retirement event after joined owned Service
  cleanup; attached observer exits never claim foreign Service retirement. The
  existing portable Web settings/SSE/logging flow passes after this fix (44.396s
  including debug build). Native owner/observer assertions pass for all three
  automatic endpoint selection modes: 6/0, 0.62s (1.495s invocation), exactly one
  owned retirement event and zero attached-observer retirement events.
- [x] Pass and independently inspect the complete final isolated scripts/check.sh
  gate: 3,117 Rust executions passed / zero failed / 127 explicitly ignored across
  381 suites, 520.425s. Keep 1,303 filtered cases separate from explicit ignores.
  Strict feature checks, all release TUI/Web flows, joined terminal/stream/host
  cleanup, offline installer integrity/idempotency, shell/Nix and remaining
  qualification-script checks pass. No final scope is failed or interrupted.
  Final log: `tmp/ps-m2-ui-20261130-8969/gate-final.log`.

Validation logs: `tmp/ps-m2-ui-20261130-8969/`. Initial compile scopes exposed
feature-gate/borrow issues before execution; focused Web process checks initially
lacked the existing guarded private-loopback setup, then passed after using it.
Cold PTY retries exposed cursor-positioned text fragments, then the learned
fixture matched a prior performance counter before the new request completed.
The fixture now reconstructs current terminal cells, requires fresh output after
input and waits for the complete original usage/finish terminal. Expected model
output/counters and cleanup assertions are unchanged. All failed scopes remain
in their logs; final focused semantic and cleanup outcomes passed. Feature checks
also caught test-helper availability, snapshot enum size and a native-only import;
those scopes passed after narrow fixes. No new model weights or GPU execution;
unchanged numerical/source/state/resource/backend evidence retains its scope.

The first assembled gate completed 381 Rust suites (3,117 passed / zero failed /
127 ignored), portable release and all TUI flows, then stopped at web_shell.py's
missing persisted host-retirement event (629.953s). Web process/SSE cleanup had
joined before that assertion. Publish the preserved event only after the outer
owned Service cleanup; keep the separate session event and attached observer
semantics. Installer and later script checks were not reached in that failed
scope. `gate.log` retains it; `web-cleanup.log` records the focused correction.
The first native retirement assertion incorrectly read the JSONL envelope rather
than its nested event (5/1 in `native-cleanup.log`); the corrected reader preserves
both zero/one expectations and passes 6/0 in `native-cleanup-verified.log`.
The final complete gate starts after all executable/test edits and passes on the
assembled source. Initial feature-boundary warnings remain in unchanged backend
helpers; changed UI/process code is strict-Clippy clean.

Next: broader attached TUI cold-data/action parity through accepted Web/native
owners. Profile selection, execution overrides, borrowed/collected handles,
unlike-feature metadata and artifact transport retain their separate consumers.

### `d4b5b16c` — Manage attached TUI models and cache

- [x] Project bounded original CacheInventory pages (32 entries; exact Next/First
  cursors) and read-only DeviceInventory through existing TUI rows and one
  cancellable joined cold reader. Preserve host byte/route/refusal facts without
  client-local configuration/cache/device discovery; failed or superseded reads
  cannot leave actionable stale rows.
- [x] Reuse native configured/cached load and load-and-run with fixed host policy,
  original output authority and exact returned model registration. No override,
  implicit acquisition, replacement Service adoption or automatic replay.
- [x] Reuse inspect/verify/alias/removal preview and confirmed reclaim through
  original Actions, grants, native operations and reader/reference checks. Forms
  retain exact digest/revision intent; failed native results remain visibly failed.
  Typed terminal effects through shared TUI/Web Actions invalidate cold views;
  token activity does not scan inventories. Other processes require Refresh.
- [x] Pass strict minimal/cache/composed native UI feature checks. Minimal PTY:
  2/0 (0.58s); cache PTY: 4/0 (5.22s); composed binary: 81/0/3 explicit ignores
  (0.47s); composed PTY: 4/0/1 explicit ignore (5.29s). Cache binary unit tests:
  53/0. The controlled tiny-byte cache is not real-model inference evidence.
  Verify exact 32+2 paging, private-path/grant refusal, inspect/verify outcomes,
  busy-reader refusal, durable removal, canonical-reference refusal, original
  alias survival across observer exit/reconnect without cancellation/replay,
  stale-row rejection on failed observation, device facts and terminal restore.
  Withheld original snapshot/cache queries cancel and join within three seconds.
- [x] Pass the existing authorized Qwen 0.8B CPU lifecycle alone: 1/0 (182.43s;
  182.766s invocation), `learned-final.log`. Actual TUI configured load and exact
  observed cache-digest load-and-run return distinct original registrations with
  the same authenticated source and fixed CPU/context/output policy. Text, full
  usage and finish match the original ModelHandle. Quit cancels an admitted run;
  no request survives or becomes a fabricated completion. Two original Load
  operations and two exact Unload operations, foreign Service survival and joined
  host/Service/terminal cleanup pass. No model download or new weight input.
- [x] Pass and independently inspect the final complete isolated scripts/check.sh
  gate: 3,123 Rust executions / zero failures / 127 explicit ignores across 382
  suites, 520.619s. Keep 1,303 filtered cases separate. Strict feature checks,
  release TUI/Web/operational flows, terminal/stream/host joined cleanup, offline
  installer integrity/idempotency, shell/Nix and qualification-script checks pass.
  Final log: `tmp/ps-m2-tui-models-20261130/gate-final-verified.log`. No final
  scope is failed or interrupted; prior failed scopes remain recorded below.

Focused logs: `tmp/ps-m2-tui-models-20261130/`. Initial compile attempts found a
minimal-feature accessor gate, collapsible conditionals and a test-only Active
initializer missing the new invalidation flag; corrected before execution.
Initial PTY helpers expected unavailable/alias labels that differed from actual
rendered titles. A later fixture incorrectly treated a human by-name alias as a
canonical reclamation reference; original durable removal was correct. The test
now publishes a real canonical reference for the same exact snapshot through the
existing cache transaction and retains the independent accepted-alias proof.
`cache-resume-verified.log` passes the controlled scopes above, then records the
learned case 0/1 (194.38s): both loads, original output, admitted quit cancellation
and first exact unload passed; the final unload helper expected owner facts while
Running retained its response pane. The helper now uses advertised F3 before the
unchanged exact-registration assertion. Host/Service cleanup passed in each failed
PTY scope; these failures remain separate from the successful final rerun.

The first assembled gate stopped at nonnative CPU-product Clippy: the newly
native-only Library::unavailable constructor lacked its consumer cfg. Its 209
completed Rust suites passed 1,887/0/77 (1,296 filtered); later stages did not run.
`gate-final.log` records EXIT101/215.614s. A precise native/Linux cfg preserves
the native behavior; affected portable all-target Clippy now passes in
`portable-final.log` (11.214s). The complete corrected gate above passes the
assembled source.

### `21b0e6e0` — Browse attached host sources and repository files

- [x] Project the original SourceInventory in Discover independently of cache
  access. Open browses local/curated entries; search and repository inspection
  use existing native Actions and immutable online/detail grants. No payload,
  source edits, client paths or new protocol. Back and Refresh read inventory.
- [x] Share embedded/attached browse and file rows; preserve host locators,
  cursor, pin, role, exact optional size and payload holds. Redacted selectors
  are observations only. A changed Service, initiating row or shelf revision
  discards stale presentation, not the original accepted operation.
- [x] Real attached PTY, minimal and acquisition-enabled: local search through
  two pages, blocked local selectors and terminal restore; controlled repository
  metadata and late completion after Refresh. Original host survives, operations
  finish once and the test joins host/Service. An initial PTY expectation used
  an obsolete source label; corrected to follow the rendered selection.
  No live public provider, model or device qualification claimed.
- [x] Final isolated `scripts/check.sh`: 3,126 passed, 0 failed, 127 explicitly
  ignored across 382 Rust suites; release TUI/Web and offline installer passed.

### `af9d85e4` — Edit attached host sources

- [x] Stage redacted host source definitions in the Discover editor. Explicit save
  uses the original `ReadSources` operation ID and exact host document; keep
  existing local roots by name/kind, refuse new roots, never rebase or replay.
  Web retains its existing observation token on the wire. No new protocol.
- [x] Actual attached PTY, minimal and acquisition-enabled: invalid draft,
  discard without writing, successful save preserving unrelated settings and
  hidden roots, stale save retaining the draft and exact concurrent host bytes,
  withheld private details, no replay or local writes, joined terminal cleanup.
  Existing attached Web exact-document regression passes. A delayed refusal
  keeps the draft after an ignored key, but cannot reopen it after navigation.
- [x] Final isolated `scripts/check.sh`: 3,127 passed, 0 failed, 127 ignored
  across 382 Rust suites; release build and offline installer passed (543s).

### `c823d096` — Control attached host transfers

- [x] Models → Transfers: observe original cold checkpoint pages, preserving duplicate
  keys, positional cursors and exact logical byte counts. Details only; no recovery,
  deletion or acquisition through a checkpoint row.
- [x] Downloads: observe the host’s current/last transfer. Pause/resume/cancel use
  its exact Service/download reference and independent `control_download` grant,
  not the acquisition operation ID or a client-local action. Only a later host
  observation reports whether a transfer paused, cancelled or published.
- [x] Actual minimal `tui,native` PTYs against an acquisition-capable host:
  35 checkpoint rows across two pages, exact counts above 2⁵³, no writes or
  admitted work; one gated 1 KiB LICENSE transfer paused at 256 bytes, survived
  detach and withheld controls, resumed under its original reference and reached
  retained cancellation without publication. Both shared Web regressions passed.
- [x] Cache-only checkpoint PTY and all seven acquisition-enabled PTYs passed.
  Serialize the held transfer and repository inspection fixtures on their shared
  staging pool; production admission is unchanged. Final isolated `scripts/check.sh`:
  3,130 passed, 0 failed, 127 ignored in 382 Rust suites (512s), including
  release build and offline installer checks.

### `21a4fd71` — Acquire files on the attached host

- [x] Stage explicit requests from Downloads or prefill a pinned file or exact
  target from Discover. Review and confirm against the same host and draft.
  Preview grants no consent; unresolved offline metadata supplies no revision.
- [x] Minimal `tui,native` PTY against an acquisition-enabled host: distinct
  preview/online/pull grants, metadata-only `main` resolution, invalidation
  after an undone edit, and one confirmed 1 KiB `LICENSE` published under the
  exact preview-derived pin. Original receipt, selector and cache bytes match;
  no model loaded, no pull replayed and poisoned client config/cache unchanged.
- [x] Stale result and disconnect/navigation regressions, exact keyboard consent,
  Discover seed provenance and three shared Web acquisition regressions passed.
- [x] All eight acquisition-enabled PTYs passed together. Discover waits for
  actual details dismissal; the release settings PTY waits for the reread of a
  refused document. Final isolated `scripts/check.sh`: 3,135 passed, 0 failed,
  127 ignored across 382 Rust suites (454s), including release TUI/Web and
  offline installer checks.

### `17b5a2f2` — Manage named profiles on the host

- [x] Original `ProfileInventory` pages contain at most 32 names; paging never
  opens a file. Named Config reads use the original Settings operation and
  retain its identity for validation, typed set/unset, copy and removal.
- [x] No raw document, client path or hidden setting is editor authority. A
  portable `@active` target does not grant sibling access. Opening or editing
  does not switch the selected profile; default and selected names cannot be removed.
- [x] Minimal `tui,native` PTY verified paging, inactive create/edit/copy and
  confirmed unset/remove, exact host operation counts and private-field retention.
  An outside edit remained intact after a refused save; explicit reread recovered.
  Detach/reconnect and denied/portable sessions submitted no additional Settings
  work. Client config/cache were untouched. Shared Web and late-read tests passed.
- [x] Corrected the native-only form predicate in the non-native TUI build.
  Final isolated `scripts/check.sh`: 3,140 passed, 0 failed, 127 ignored in
  382 Rust suites, including the profile PTY in three feature configurations,
  release TUI/Web and offline installer checks.

### `6168c765` — Run exact models on an attached host

- [x] `Client::connect(&endpoint)` and `connect_local()` return owned `ControlClient`;
  default lookup does not create the host namespace. `model(reference).await`
  inspects an exact registration; it neither resolves the alias again nor
  reserves the model. Await and streaming consume one original foreground run.
- [x] A separately built `native`-only `attached_run` client matched the borrowed
  CPU Qwen 0.8B handle's text, usage and finish reason under a distinct original
  request ID. The learned fixture covered cold builders, parent handle drop,
  owner-loss cancellation, host interruption, stale registrations after unload,
  refused grants and no retained Run operation. No new model bytes acquired.
- [x] Absent default lookup returned `NotFound` without creating directories.
  Full isolated `scripts/check.sh`: 3,140 passed, 0 failed, 127 ignored in 383
  Rust suites (1,154s); release TUI/Web and offline installer checks passed.
  The ignored real-source journey ran separately and passed (164s).

Next at that checkpoint: collected foreground `.start()` and drainable cancellation.

### feat(sdk): collect attached foreground runs

- [x] `ControlRunBuilder::start()` and `ControlClient::start_run()` reserve on the
  original Service collector before submission. A retained handle owns one
  foreground run, never a background operation. Drop requests cancellation.
- [x] Native hosts advertise `runs.collected`. Only the owning response carries the
  exact `RunRef` and secret required by `/runs/cancel`; acknowledgement does
  not establish execution outcome. An owned SDK reader drains the terminal-only
  response even when a `result()` wait is dropped. No reconnect or replay.
- [x] Existing CPU Qwen 0.8B and separate `native`-only example: exact original
  output, idle collection, one shared slot, pre-admission `collector_full`,
  drainable native cancellation, owner drop and host shutdown. Only explicit
  `Command::Run` retained an operation. Real-source journey passed (288s).
- [x] A Unix peer delivered a 1 MiB result (>6 MiB escaped) after a cancelled
  wait and failed cancel exchanges. Legacy discovery refused before submission;
  client runtime teardown released the original IO. Isolated `scripts/check.sh`:
  3,160 passed, 0 failed, 127 ignored across 383 Rust suites, plus release builds
  and offline installer checks. No downloads or device changes.

### 7fe22422 — feat(sdk): read host metadata across builds

- [x] Share the original authoring, region, preparation and committed-checkpoint
  observation types without compiling their producers. Model binding, CPU
  estimation/preparation, checkpoint import/restore and durable record acceptance
  stay with their original owners. Missing producers refuse after grant checks.
- [x] MCP uses the original host's capabilities and fixed grants for read
  discovery. Configured journal reads are distinct from live region/binding
  reads. Decoding metadata adds no mutation or replay command.
- [x] An independently compiled `native,mcp` observer with no execution backend
  matched 20 direct queries and the retained `RegionSucceeded` result on a
  non-MCP host. Source: approved Qwen 0.8B CPU RMS preparation and a separately
  saved/imported GGUF checkpoint. MCP returned the original operation and model
  revision resources. Final real journey: 216s. No downloads or device changes.
- [x] Minimal-host refusal and grant order, full-width checkpoint wire values,
  unsupported local journals, strict lean/rich builds and backend-free dependency
  tree verified. Full isolated `scripts/check.sh`: 3,169 passed, 0 failed,
  128 ignored across 385 Rust suites, plus release TUI/Web and offline installer.

### 85565b75 — feat(ui): run once with a host profile

- [x] From attached TUI/Web Config, bind a fresh prompt draft to a stored named
  profile observation and a ready registration. Show chat/raw and token limit.
  Send revalidates the original Settings bytes; no stored prompt, model selector,
  execution override, profile activation or persistent selection. Browser run
  tokens bind a single read, independently of stable content-based edit tokens.
- [x] A separately built `tui,native` frontend against the original CPU Qwen
  0.8B host matched the one-token raw oracle. Discard and a comment-only external
  edit admitted zero runs. Reread submitted once; the next ordinary two-token
  run, quit cancellation and exact unload retained their original behavior. Host
  files, cache policy and registration were unchanged by the run (347s journey).
- [x] Actual Web HTTP covered fixed grants, stale/unknown/read-vs-edit tokens,
  same-byte reread, and missing owner. Firefox exercised the rebuilt assets and
  disabled run control on an empty host. Isolated `scripts/check.sh`: 3,170
  passed, 0 failed, 128 ignored across 385 Rust suites, plus release CLI and
  offline installer. No downloads or device changes.

### 3cfe2274 — feat(web): honor explicit listener addresses

- [x] Standalone Web defaults to `127.0.0.1:8080`; an explicit numeric address
  selects the interface(s), port zero selects an OS port. Check numeric Host
  and browser Origin against each connection's local destination; no forwarded
  authority or change to bearer, host grants, native or inference listeners.
- [x] Isolated HTTP checks exercised a non-loopback peer on fixed and ephemeral
  wildcard binds, a specific interface, IPv6 wildcard and loopback defaults.
  Isolated `scripts/check.sh` passed (3,170 passed, 0 failed, 128 ignored),
  including the release Web control fixture and offline installer.

### 90fc414a — feat(tui): simplify model discovery

- [x] Switch Models shelves with Left/Right; Tab/Shift-Tab still move pane
  focus. Use one field for local filtering or an explicitly submitted source
  search. Bind an online search and continuation to the reviewed provider kind
  in the same host configuration snapshot that resolves the request.
- [x] Restore the prior source/result list, filter, selection and next cursor on
  Back without replay. A late result cannot reopen an abandoned page or move
  focus out of another view's filter. A cold refresh drops stale child rows.
- [x] Show publisher, available provider/catalog facts and exact repository
  identity. Explicit inspection shows listed files, reported/missing sizes and
  README filename if present. No payload, README body or download estimate.
- [x] A separate `tui,native` frontend drove the acquisition-enabled host through
  local, curated and explicit provider browsing; typing and Back issued no
  provider requests. Fixed grants and private host roots stayed intact.
- [x] Release PTYs exercised mouse/keyboard shelves, pane focus, filter edits
  and exact repository details. Final isolated `scripts/check.sh`: 3,183 passed,
  0 failed, 128 ignored across 385 Rust suites, plus Web and offline installer.
  An earlier Web listener `endpoint_busy` did not reproduce in three isolated
  repeats or the complete rerun with four test threads.

### feat(acquisition): select GGUF variants by tag

- [x] Extend the original native preview/pull request with an explicit GGUF
  filename tag and optional subfolder. Resolve the same pinned family and
  companions as the native CLI, under the host's limits, holds and cache policy.
  Missing or ambiguous tags refuse; filename selection grants no execution.
- [x] Attached TUI F2 and the Web selection menu stage the tag without I/O.
  Only a matching online preview pins a floating revision. Changing the draft
  invalidates prior consent. MCP advertises quant only for capable hosts;
  absent `acquisition_quant` preserves older hosts' Files/Catalog scope.
- [x] A backend-free TUI selected two shards, config and tokenizer, excluding
  a different tag and an out-of-folder match. Only explicit confirmation
  published fixture bytes; neither preview nor pull loaded a model. Actual
  Firefox checked the pinned quant preview, changed-tag consent invalidation
  and ordinary file acquisition. The MCP test exercised the same native owner.
- [x] Legacy-peer SDK/MCP quant calls sent no command; exact Files still reached
  the host. A disclosed colon-containing filename preserved the original preview.
  Isolated `scripts/check.sh`: 3,193 passed, 0 failed, 128 ignored across 385
  Rust suites, plus release TUI/Web and offline installer. No model downloads.

### feat(discover): offer model downloads on repository rows

- Select an HF result, then click **Download original**, **Choose GGUF** or
  **Inspect files**. No provider call on highlight. Keep the inspected commit,
  refuse held repositories and ambiguous automatic choices, and stage an exact
  native selection; neither preview nor publication loads the model.
- Real attached terminal exercised all three buttons with no acquire grant:
  exact metadata operations only, no payload. Embedded hit targets become
  invalid on selection change. Pin tests refuse a different catalog commit;
  bare CLI pulls select only an approved recipe or a unique conventional
  Safetensors entry. A GGUF choice is a filename, not runtime qualification.
- Full isolated `scripts/check.sh` revalidation: 3,203 passed, 0 failed,
  128 ignored across 385 Rust invocations; release TUI/Web and offline installer
  passed. The earlier interrupted gate had no result; all four `run_unified`
  cases passed on revalidation. See the serving plan for separate CUDA evidence.

## Uncommitted

### Documentation and prerequisite

- [ ] Retain API-preview labels until the examples' actual public SDK and
  execution capabilities are qualified; remaining package/Web/About metadata
  proposals are separate from the applied README and diagram.

Start with current AGENTS.md, this checklist, service design
§§2–4 and 12–14, the [API contract](API_AND_PROTOCOLS.md), and the selected parallel lane below. The provider design and acceptance remain in [model acquisition](../model-acquisition/TODO.md) and
[CLI source discovery](../cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md).
Source-provider definitions and shared orchestration live in the SDK facade
and Service. Retain execution-provider contracts in their original layer;
extend these existing owners rather than adding another registry or UI-private SDK.

PS-F1 and PS-F2 are accepted on their supported native scope, including
prepared-region host advisories and committed CPU checkpoint compatibility.
Durable recipe recovery uses fresh authenticated owners; keyed CPU preparation
retains outcomes and safe unstarted reconciliation. GPU epoch recovery remains
unadvertised and does not gate CPU/no-submission recovery.

Live CPU registration, complete admitted-composition retention, guarded serial-task
activation and durable publication/reconciliation are accepted with the actual
source lifecycle and final assembled gate. The bounded common foundation exit is
complete. Ready ROCm, CUDA, SDK-hosted MCP/native attachment and capability lanes
now proceed independently through their existing owners. Live policy transitions
require their actual supported consumer; generalized continuation, profiling and
GPU recovery remain with the follow-on owners below.

### PS-F2 — Programmable contracts, records and observation

Contract: [typed authoring](API_AND_PROTOCOLS.md#4-programmable-authoring-and-live-control)
and [commands/results/observations](API_AND_PROTOCOLS.md#5-operations-errors-and-observation).

- [x] Establish serial-task drafts, scoped IDs, atomic bounded edits, validation,
  immutable freeze/derive and exact retained preparations over loaded models.
- [x] Extend the same boundary to distinct model/mapping drafts and their
  original semantic/provider contracts.
- [x] Qualify existing authenticated model definitions and actual CPU RMS
  closed-region preparation/execution through SDK and restricted adapters.
  Native source-template records retain VerifiedTensorSource and ForwardPlan;
  GGUF invocation records and general GPU region preparation remain unsupported.
- [x] Preserve canonical ModelProgram/ForwardPlan, complete ports/shapes/source/
  parameter/numerical/state/effect/observation contracts and original binding.
  The CPU provider supports one stateless OnePlus RMS region with its exact
  profile/gamma/epsilon; final ResidualRms and other operations refuse.
- [x] Expose owned serial-task operation/result schemas, capabilities and safe
  typed errors through restricted Client; borrowed native interfaces remain valid.
- [x] Establish service-wide adapter grants and native mutation/private-detail
  enforcement without introducing a general identity-management framework.
- [x] Expose bounded original node/port/operator inspection through SDK and
  adapters so agents can discover a region from an imported recording. Shared
  detailed pages preserve original semantics; learned tensor values remain separate.
- [x] Expose owned contracts and native grants for supported resource inspection,
  prepared-region estimates and checkpoint observations. Transport principal/
  endpoint identity is assigned to PS-M1/M2 below.
- [x] Atomically save/replay scoped portable-task recipe commands with bounded
  retention, immutable results and fresh-binding recovery.
- [x] Extend deduplication to supported CPU mapping preparation: retain resolved
  recipe and original operation before dispatch, immutable attempt outcomes,
  bounded inventory/replay and explicit new-key rerun. Distinguish durable facts
  from current live references; current grants apply to first submission/replay.
- [x] Persist portable task recipes and their command results before durable
  acknowledgement, reusing atomic publication without a separate index.
- [x] Persist supported original authenticated model/mapping recipes, with exact
  source/semantic/program compatibility before fresh native restore. Unsupported
  recordings require explicit later capability support, not a parallel graph IR.
- [x] Issue restart-random, JSON-safe Service reference namespaces for durable
  command intent; preserve existing typed native/wire references.
- [x] Reconcile CPU attempts without invented retirement: atomically interrupt
  unstarted work; preserve Started/CompletionUnknown until the original owner
  records an outcome. Never infer death from a different Service or restore credit.
- [x] Keep retained management terminals separate from bounded control delivery;
  expose exact gaps, per-Service cursors, original timestamps and operation IDs.
- [x] Expose original compact scheduler counters and bounded typed resource facts
  through Client and restricted adapters, without hot-path instrumentation.
- [x] Establish read-only [resource inspection](API_AND_PROTOCOLS.md#45-resource-policy-and-cache-control)
  over original limits/queue/counters and process-wide accounting, with bounded
  ledger pages and explicit sampled consistency.
- [x] Project original conservative prepared-region host output/scratch bounds
  through Resources and the adapter without reservation or a capacity guarantee.
  Saved defaults retain the existing settings transaction; live policy and dynamic
  memory work remain with the actual consumers listed below.
- [x] Establish checkpoint envelope/compatibility contracts using the existing
  committed GGUF CPU codec, with original-source inspection and advisory target
  compatibility. Distinguish records/rerun, numerical restore and full task resume.
- [x] Document existing recognized primitive/artifact/provider extension
  boundaries in the API contract; worker IPC remains with its PS-X consumer.
- [x] Complete native Client/adapter conformance, supported draft preparation,
  idempotent recovery and truthful unsupported-capability acceptance.

### Conditional follow-ons — original owners, still open

These do not broaden F2's supported CPU/native claim. Add each contract with its
actual consumer and preserve unknown/unavailable results until then.

| Open work | Existing owning phase |
| --- | --- |
| Transport/principal identity, endpoint authentication and cross-build metadata | PS-M1/M2, API §6; native restricted grants already apply. |
| Additional durable effects | Each capability owns its actual effect. Task activation publication/reconciliation and keyed CPU preparation are implemented in the shared command store. |
| Physical-domain epochs and submitted GPU recovery | First real backend/device-dispatch consumer; PS-X adds child admission/supervision. Unknown work stays fenced until original trusted retirement proof. |
| Execution/profile provenance, trace budgets and separately authorized raw capture | PS-E1; bounded native management observation is already available. |
| Live policy generations, lower-cap drain and old obligations | First supported memory/policy consumer, including PS-E2; preserve spendable admitted guarantees/progress credit. Current resource limits are immutable; no empty policy framework or foundation gate. |
| Elastic demand, dynamic allocation, paging and tier maintenance | Existing memory/serving/backend plans; unknown demand is unavailable, not zero. |
| Worker IPC, artifact ABI and isolation | PS-X with the first resource-consuming child; parent-issued authority and actual retirement remain required. |

### PS-F3 — Live ownership and common foundation exit

Contract: [references and activation](API_AND_PROTOCOLS.md#4-programmable-authoring-and-live-control).

- [x] Implement bounded live add-registration for compatible CPU host-text loads
  through original catalog/admission; loading B preserves registered A, its
  source owner and existing sessions.
- [x] Atomically publish exact new registrations only after preparation;
  failed unpublished work retires through original owners.
- [x] Add generation-guarded serial-task binding activation for an existing
  qualified preparation and exact binding retirement.
- [x] Retain all original owners for an admitted serial composition/session,
  including later-stage models; admit compute workspace at actual stage boundaries.
- [x] Account old/new coexistence for supported host-text additions, fail
  preparation without damaging active service, and expose explicit drain/reprepare
  when coexistence/configuration cannot fit.
- [x] Preserve original admitted model/source/buffer/queued-work lifetimes and
  StateRoot publication on accepted consumers. Existing physical capture/cache/
  quarantine boundaries remain authoritative; new backend behavior stays conditional.
- [x] Persist activation intent separately from observed generation; reconcile
  crashes/retries without duplicate publication or invented device completion.
- [x] Reuse accepted committed CPU checkpoint compatibility/restore and original
  StateRoot/charge retirement. General migration/full task resume stays in PS-S.
- [x] Complete load A → run A → load B → direct/serial task → serve, guarded
  retained-stage change, conflicts/refusals and rerun. Reuse accepted source-bound
  CPU region inspection, actual pressure refusal and fresh-binding recovery.
- [x] Accept the assembled foundation on its verified scope and unblock ready
  parallel lanes immediately; no full MCP or performance parity gate.

### Parallel backend lanes — existing owners

- [ ] Resume retained ROCm P3C work after the foundation exit through
  [CPU/GPU optimization](../cpu-gpu-optimization/TODO.md) and
  [model execution](../model-execution/TODO.md); preserve original evidence.
- [ ] Run CUDA correctness/parity independently after the same exit through
  those existing backend owners and [serving](../serving-and-speculation/TODO.md).
- [ ] Coordinate shared source/build/device capacity; neither backend's result
  nor MCP completion is a prerequisite for the other backend's work.

Memory/serving work follows the [shared dependency split](../memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md#7-delivery-and-acceptance):
one common accounting/pool/scheduler owner, independent HIP/CUDA direct
consumers, then integrated elasticity on each ready backend. Basic bounded
scheduling does not depend on PS-E; live parking needs its PS-S continuation
scope. Concrete implementation items stay in the owning memory/serving TODOs.

These are scheduling/integration items, not duplicate backend acceptance lists.
Vulkan and optional compiled providers keep the later priority in the full plan.

### PS-M — SDK-hosted MCP and native attachment

Contract: [MCP projection](API_AND_PROTOCOLS.md#7-mcp-projection-m1)
and [native attachment](API_AND_PROTOCOLS.md#6-native-attachment-protocol-m2).
Use optional rmcp and existing HTTP/async/serde libraries; no custom framing or
CLI-private SDK. M1/M2 remain independent over the native foundation.

- [x] M1: implement optional stdio/byte-stream MCP host directly over Client,
  usable by embedded SDK applications without CLI/daemon dependency.
- [x] M1: expose current restricted native capabilities, task/model/mapping
  authoring and inspection, task activation/durability, resource observations,
  operation get/cancel/results and bounded control pages with original grants.
- [x] M1: extend the owned native adapter to existing-byte model load/unload,
  bounded model inventory, source discovery/configuration, settings, loopback
  listeners, cache maintenance and bounded Service-owned inference through MCP.
  Fixed grants and original owners remain authoritative; acceptance is recorded
  in the completed operational MCP section above.
- [x] M1: project explicit acquisition preview/pull for bounded HF/GitHub file
  selections and compiled exact catalog recipes; preserve consent, payload holds,
  pinned source/cache identity and native retained operations. No download follows
  from model load or discovery. Acceptance is recorded in the acquisition section.
- [x] Project explicit GGUF filename-tag acquisition through SDK/MCP and attached
  TUI/Web. Preserve native resolution, pin, bounded closure and explicit consent.
- [ ] Project filter/release selections when an actual consumer needs them;
  these remain native-only. Live policy and missing memory/tier capabilities
  retain their actual consumers.
- [x] M1: add authorized MCP resource discovery/read over existing native queries,
  exact Service/reference identities, original grants/redaction and bounded retained
  outcomes. Resource links preserve accepted operation identity across reconnects.
- [x] M1: project bounded native control-ring invalidations through current-core
  subscriptions; immutable observe, exact Service URI, independent cursors/gaps,
  bounded filters/output and joined listener lifetime retain original owners.
- [ ] Project other resource invalidations when their actual consumers require
  them; extend original owner publication coverage before promising full changes.
- [x] M1: add authenticated private loopback HTTP hosting with an explicit endpoint
  bearer, immutable native grants, current JSON/SSE protocol and bounded joined
  lifetimes. Stdio retains its host-process credential policy.
- [ ] Add public OAuth interoperability and remote TLS when an actual deployment
  consumes them; the preconfigured private host does not claim that authorization
  contract or native M2 attachment.
- [x] M1: advertise the current supported 2026-07-28 core through rmcp; native
  operation polling needs no optional Tasks/Events. Add extensions only with an
  actual consumer; no legacy compatibility is advertised by this host.
- [x] M2 initial control transport: authenticated private Unix HTTP/JSON endpoint,
  fixed native grants, original live service identity and bounded query/command
  projection. `Connection` accepts typed native inputs and returns canonical owned
  JSON values. Retain native operations across reconnect and host shutdown.
- [x] Separate pure `DownloadStatus`/observation and model/region inspection DTOs
  from acquisition/cache execution gates. Keep original native publication and
  provider methods capability-bound; minimal-build decode fixtures qualify metadata.
- [x] M2: bounded native SSE over the original observation ring, with exact pages,
  explicit cursor/gap handoff, bounded frames/heartbeats/shared admission and joined
  host ownership. Caller-owned `ObservationStream` supports cancelled reads and
  explicit reconnect without resubmitting or cancelling accepted operations.
- [x] M2 owned control SDK: `ControlClient` dispatches typed queries/commands,
  capabilities, operations/cancellation and observation pages over direct adapters
  or authenticated attachment. Pin grants, preserve native errors and distinguish
  transport uncertainty; no new Runtime, store or mutation retry.
- [x] Integrate owned M1/M2 control: the same MCP stdio/private HTTP host accepts
  `ControlClient`, intersects remote support and joins complete async handlers and
  subscriptions while accepted work retains original Service ownership.
- [x] Decode typed region, preparation, checkpoint and authoring metadata across
  builds; preserve exact references, native grants and unsupported-host refusal.
- [x] M2 owned foreground streams: `ControlClient::run` uses the original receipt,
  exact initial request identity and complete native terminal over direct/attached
  SSE, with fixed output grants, bounded framing and cancellation on owner loss.
- [x] M2 owned SDK model handles: connect explicitly or to the default host,
  inspect an exact `ModelReference`, stream/await original foreground output;
  borrowed direct owners stay direct.
- [x] M2 collected foreground `.start()` and drainable cancellation on the original
  Service collector. A cancellation acknowledgement is not a terminal result.
- [ ] M2 artifact transport for actual client-local data consumers.
- [x] M2 control process modes: foreground daemon and MCP stdio with serialized
  attach-or-embed; auth/version/busy/live-owner errors cannot trigger another Runtime.
  Reserve the original endpoint before Service construction and retain its lock
  through failed startup, native transport failure and joined owner cleanup.
- [x] Preserve explicit embedded/connect modes and fixed host-relative native
  configuration/grants in the owned control process consumer.
- [x] Explicit Web attachment over the existing owned client, browser presentation
  and action slot: live loaded-owner observations, foreground invocation, exact
  unload and fixed-host allowlisted settings. Preserve native grants, original
  receipt cancellation, host-relative configuration and observer-only UI cleanup.
- [x] Add fixed-host configured/cached-selector load and load-and-run to attached
  Web, retaining one supervised Load operation, original policy and exact refs.
- [x] Add bounded portable host cache/device inventories and attached Models/Devices
  reads, with exact cached selection/load and original cold owner invalidations.
- [x] Project existing cache inspect/verify/alias/reclamation through attached Web,
  with portable requests, exact typed outcomes, explicit confirmation, original
  reader/reference checks and bounded retained ownership across reconnect.
- [x] Add bounded fixed-host source/catalog inventory and attached local/curated/
  explicitly online BrowseSources, retaining original grants, private-path filtering,
  exact page intent, native operations and reconnect ownership.
- [x] Add attached source management over original ReadSources/ReplaceSources,
  with pinned observations, hidden local-root preservation, exact document
  conflicts, safe retained outcomes and explicit staged browser saves.
- [x] Add portable original repository inspection and attached read-only file
  observations, with exact provider/pin/size facts, payload holds, bounded native
  retention, private-error filtering and explicit metadata-only intent.
- [x] Add portable original partial checkpoint inventory and attached read-only
  Transfers, preserving whole-scan bounds/failures, duplicate positions, exact
  sizes, independent cursors, cold invalidations and original active owners.
- [x] Add portable named profile inventory and attached lifecycle over original
  Settings, with trusted namespace authority, exact retained observations, safe
  inactive editing, protected host/default and original reconnect ownership.
- [x] Let an attached user select a stored named profile for one future foreground
  prompt on an exact ready registration. Revalidate its original Settings read;
  do not activate a profile or redirect an admitted owner.
- [x] Add portable original listener requests and attached inspect/start/stop,
  preserving exact ready model scope, full listener references, fixed grants,
  loopback defaults, retained operation ownership and independent observer cleanup.
- [x] Add explicit attached acquisition preview/pull with original native consent,
  immutable selection, fixed cache policy, payload holds and retained ownership.
- [x] Project attached live transfer observation and pause/resume/cancel through
  the original single download owner, exact Service/download references, independent
  fixed authority and acknowledged native pause boundaries. Cold partial records
  and retained acquisition operations keep their separate identities.
- [x] Add serialized TUI/Web attach-or-embed through existing daemon/MCP endpoint
  ownership: reserve before Service construction, embed only on verified absence,
  preserve explicit embedded/connect modes and fixed grants/policy, join cleanup.
- [x] Expose Serve Start/Stop directly on the pane. Real embedded Qwen CPU PTY:
  mouse Start left listener idle in its address form, accepted `127.0.0.1:0`,
  then `/v1/models` returned 200. Stop kept that endpoint live until exact
  confirmation; afterward TCP refused connections and registration 1 stayed
  Ready. Compact and wide hit targets, attached grants and stale controls passed.
- [x] Attach TUI Home/Running/Serve to original portable observations and exact
  loaded-model/listener actions. Reuse Actions/ControlClient and foreground receipts;
  restore the terminal before joined observer cleanup, with no local config reads,
  replacement-Service adoption or automatic mutation replay.
- [x] Add bounded attached TUI Models/Devices observations, configured/cached
  load and original cache maintenance through the accepted Web/native owners.
- [x] Browse fixed-host sources and bounded repository/file metadata in attached
  TUI Discover. Share the native/Web operation owners; local rows never load.
- [x] Edit sources from attached TUI Discover against the retained host read;
  preserve hidden roots, stale-document refusal and explicit draft lifetime.
- [x] Page read-only host checkpoints in attached TUI Transfers. Observe the exact
  live transfer separately in Downloads; control only with the independent grant.
- [x] Preview and explicitly acquire pinned selections in attached TUI using the
  original Web/native operation, with no transfer on draft edits or navigation.
- [x] Page and manage named profiles in the attached TUI through the original
  Settings operations. Absent grants/namespace stay unavailable; profile
  activation and per-request execution overrides are not implied.
- [ ] Add explicit upload/import when an actual client-local data consumer needs
  that boundary.
- [x] Qualify M1/M2 metadata equivalence on an independently built backend-free
  reader against the original rich host’s direct native results.
- [ ] Keep public inference, browser-safe control and privileged experiments
  separate under the common native authorization rules.

### PS-C — task and model composition

- [ ] C1: simple chain plus bounded typed acyclic task graph; terminal text
  fan-out/join/format and final streaming over original admitted model calls.
- [ ] C1: typed edge identities/capacities/backpressure/context checks, independent
  stage sessions, legal cancellation and staged publication.
- [ ] C2: source-bound authored model with recognized primitives/reusable regions,
  actual parameter roles/numerics/state and one generic catalog/load adapter.
- [ ] C2: generalize canonical values/outputs/state only for the concrete authored
  model; no second graph interpreter or canonical executable IR.
- [ ] C2: validate intended model against independent specification/reference,
  then candidate lowering and all affected state against accepted semantics.
- [ ] Joint exit: authored model in a useful task graph, through SDK first and
  MCP projection when available; C1 and C2 can progress independently.

### PS-K — execution mapping and transforms

- [ ] K1: extend requested/prepared/executed many-to-many provenance with actual
  artifacts, placements, lifetimes, dependencies, bridges and unavailable detail.
- [ ] K1: explicit typed resident kernel chains/layout/capture recipes through
  original providers and prepared ownership.
- [ ] K2: execute one supported replacement covering at least two canonical
  semantic operations, preserving all escaping values/state/observations.
- [ ] K2: preserve finite-precision rules, post-mapping physical liveness and
  qualified cancellation boundaries; compare the connected plan.
- [ ] Distinguish source operations/submissions/dispatches, logical/measured bytes
  and fused-region timing; never invent missing internal measurements.
- [ ] Save/rerun actual mappings. Unsupported requests stay explicit; a slower
  correct primitive can remain reusable without production selection.
- [ ] Work on existing models immediately; new-definition mapping waits only
  for its particular C2 model, not generic task graph/MCP/parity completion.

### PS-E — profiles, experiments and policies

- [ ] E1: record supported workload observations with exact/sampled/aggregate/
  unavailable provenance; metadata profiles are not exact replay inputs.
- [ ] E1: authorized replay or declared synthetic workloads, full offered-work
  outcomes, correctness/state, latency/goodput/fairness and resource costs.
- [ ] E1: bound trials, compilation, time, retained artifacts/traces, workspace,
  concurrent trials and live-serving interference.
- [ ] E1: persist recipes/attempts/results/lineage and truthful no-gain outcomes;
  initial comparisons use existing qualified variants.
- [ ] E2: finite prepared policies with actual phase/cohort/shape/layout/state/
  target/resource guards; common allowed variants for cohort members.
- [ ] E2: pin session policy membership; qualify transitions and pre-submit
  baseline fallback while retaining submitted failure/retirement behavior.
- [ ] E2: reuse F3 activation/coexistence and account retained code/captures/
  parameters plus peak concurrently live scratch/state.
- [ ] E2: actual guarded selection, capacity/no-match, old sessions, generation
  conflict and bounded observation on a declared trial route; no speedup required.
- [ ] Keep production policy unchanged without qualified gain. Add background
  bounded retuning with hysteresis only as a consumer of this same loop.

### PS-S — qualified continuation

- [ ] Extend qualified neural checkpoints with task/RNG/input/output/session
  frontiers and explicit source/backend/layout compatibility.
- [ ] Implement supported continue/resume/rerun/fork using original state and
  durable command recovery; preserve emitted versus consumed output.
- [ ] Qualify a real single-model stop/restart/continue first; add concrete
  pipeline stage/edge continuation when C1/C2 contracts support it.
- [ ] Add state migration only for actual useful qualified pairs; no universal
  restoration claim from saved recipes or metadata.

### PS-X — isolated extension

- [ ] Isolate bounded compilation/artifact intake and a real native trial.
- [ ] Implement parent-issued resource envelopes, actual IPC admission/supervision/
  completion/retirement with the first resource-consuming child.
- [ ] Preserve unavailable/quarantined domains on unknown completion; child
  process_shared and process death cannot mint/release global resource credit.
- [ ] Qualify an honest dedicated/maintenance GPU scope first where needed;
  shared-device and GPU-fault containment claims require their own acceptance.
- [ ] Execute a newly supplied known-contract implementation, record checks and
  benchmark results, and preserve its isolation during ordinary preparation.
- [ ] Separate numerical/performance qualification from trusted in-process
  promotion or live activation; enforce the explicit trust boundary.
- [ ] Extend missing semantics/providers by controlled normal build/host
  replacement unless a real supported extension ABI exists.

## Tests and verification

The existing authorized local Qwen 0.8B source passed both embedded SDK checks:
ordinary local-path load/run/joined shutdown, and atomic route-set load → native
run/stream → exact same-registration HTTP output/usage → joined shutdown. The
latter also rejects a hidden alias and cross-Service reference; no download.
The complete isolated `scripts/check.sh` gate passed on the assembled source,
including strict Clippy, CPU/feature tests, acquisition fixtures, portable release
CLI, TUI/Web interaction, installer integrity and joined shutdown. Final no-UI
CUDA CLI Clippy also passed. This verifies the initial unit, not the full F1 exit.
Existing backend evidence retains its original scope; no new physical GPU claim.

The initial README update passed link/anchor, Markdown, SVG and visual checks.
The release-focused follow-up replaces checkout-relative commands with the
installed executable, verifies command/build scope against current help and
recipes, and captures actual terminal/Web catalog views. Publication checks passed
for 210 relative links/anchors across 11 Markdown files, Markdown structure,
SVG XML, both PNGs and whitespace; the diagram and screenshots were visually
reviewed. No runtime build or GPU qualification is implied.

During implementation, extend these shared scenarios; API rows are not separate
test/fixture/evidence gates. Reuse accepted unchanged-path evidence, combine
related behavior, and add narrow checks only for concrete unresolved risks.
Performance checks target real hot paths/workloads, not every accessor.

- [x] F1: original source/output/usage and request/owner shutdown semantics across
  embedded SDK and migrated native clients.
- [x] F2: bounded drafts, semantic/source/state rejects, adapter grant denial,
  command conflicts/durability, expiry and observer gaps.
- [x] F3: sequential loading, complete admitted serial-task pinning, guarded
  activation, coexistence refusal and original retirement on accepted native scope.
- [x] F3: accepted-command/publication crash windows, original receipt recovery,
  historical restart facts and eligible recorded rerun with fresh bindings.
  Submitted GPU recovery/dirty-domain fencing stays with its real backend consumer.
- [x] Foundation final assembled repository gate and applicable actual-source
  checks; reuse unchanged accepted physical evidence and retain unqualified scopes
  explicitly. New backend features still require their own actual consumers.
- [ ] M: embedded/attached/MCP parity for supported native operations, bootstrap
  races, auth/version refusal, disconnect and process-owner exit.
- [ ] C: real authored-model reference/state acceptance, task edge/backpressure/
  session isolation, bounded fan-out/join and failure publication.
- [ ] K: actual multi-operation replacement numerical/state/escaping-output
  acceptance, liveness/fault behavior and explained physical mapping.
- [ ] E: complete workload denominators/measurement boundaries, budget/observer
  costs and actual variant/transition selection independent of speedup.
- [ ] S: actual qualified continuation and corrupt/stale/incompatible refusal,
  committed output/input frontiers and original publication.
- [ ] X: actual artifact/worker execution, budgets, isolation, cancellation,
  unknown completion and original physical authority for advertised scope.
- [ ] Joint native SDK/MCP author → compose → map → measure → activate → save/
  reopen/rerun scenario once the corresponding lanes are available.
- [ ] Complete scripts/check.sh on each accepted assembled implementation batch
  as required by current AGENTS.md; avoid repetitive per-helper gates.
