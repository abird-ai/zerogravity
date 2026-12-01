Author: Project owner
Co-authors: GPT-6 Astra Pro; GPT-6.1 Sol (service, composition and execution review)
Owner: @pvl
Status: PS-F1/F2/F3 common foundation accepted on qualified native scope; ready ROCm, CUDA, MCP/native attachment and capability lanes proceed independently
Decision: 28 November 2026 (Asia/Singapore)

# Programmable stack — foundations and parallel implementation

## 1. Delivery decision

UX-11D acceptance is complete and provider-first discovery landed at fda84c16. The bounded PS-F1/F2/F3 common foundation is accepted on its qualified native scope; the owning TODO records exact coverage and reused evidence. Ready ROCm parity, CUDA parity, MCP/native attachment and capability lanes can now proceed independently through the same SDK and execution contracts. Coordinate overlapping source ownership and preserve existing runtime/lifecycle authority. Broader provider expansion stays independent.

This supersedes the earlier serial sequence in the [service design](README.md) and the former requirement to finish ROCm parity before beginning the CUDA campaign. It does not change numerical acceptance, source authorization, device holds or physical lifetime rules. Accepted backend results and useful dormant primitives remain valid within their original scopes.

The common prerequisite is **PS-F1 → PS-F2 → PS-F3**, not completion of the entire programmable-stack roadmap. Full MCP protocol support, arbitrary graph authoring, a general optimizer, universal checkpointing and experimental GPU workers do not gate backend parity.

The SDK is the native programming surface. It can be used directly, embedded in another application, or consumed by an optional MCP host. The MCP implementation is an outward adapter over Service/Client; it does not own inference or require CLI-private orchestration.

Interfaces in these documents remain target APIs until their actual supported scope is implemented and accepted; the initial PS-F1 slice below does not accept the whole surface. [API and protocol contracts](API_AND_PROTOCOLS.md) defines the public surface, identities, lifetimes, wire mapping and compatibility in one place. This document defines outcomes and dependency boundaries; [TODO.md](TODO.md) is the live completion checklist.

```mermaid
flowchart TB
    U["UX-11D accepted"] --> D["Provider discovery landed"]
    D --> F1["F1: reusable service and SDK"]
    F1 --> F2["F2: programmable native contracts"]
    F2 --> F3["F3: live ownership and foundation exit"]
    F3 --> R["ROCm parity"]
    F3 --> C["CUDA parity"]
    F3 --> M["MCP and attachment"]
    F3 --> E["Profiles and baseline experiments"]
    F3 --> K["Execution mapping and transforms"]
    E --> P["Qualified adaptive policies"]
    K -. additional candidates .-> P
```

Task DAGs, model authoring, continuation and isolated extension work can also start after the foundation exit; the diagram shows the main integration relationships. Mapping work can start on existing models. A new-definition mapping needs only its particular model definition. A policy using an already available qualified variant need not wait for new mappings.

## 2. Put the shared foundations in place once

The first block establishes every cross-layer contract needed by later lanes. Each contract is grounded in an existing useful consumer. A declared extension point is not a claim that every possible implementation exists.

| Foundation | Required initial behavior | What later lanes add |
| --- | --- | --- |
| Service and Client | One reusable application owner; direct native calls; supervised operations; explicit model/listener/client/shutdown lifetimes | Native attachment, MCP transports, richer presentations |
| Sources and loading | Shared eligibility/acquisition/preparation policy; exact resolved source and settings; ordinary pull/load/run/stream/serve | New model/source adapters through the existing catalog |
| Definitions and revisions | Distinct typed task/model/mapping drafts; scoped IDs; bounded atomic edits, validation, freeze and derive over supported existing definitions | Task DAGs, authored models, new implementation recipes |
| Ports, mathematics and effects | Source/parameter bindings, shapes, numerical rules, state effects, escaping outputs and commit/cancel boundaries | Concrete additional primitives, ranked values and task types |
| Prepared execution | Existing ModelProgram/ForwardPlan, region/provider bindings and original executable/resource owners; inspect requested and effective choices | New HIP/CUDA implementations, chains, fusion, capture and placement |
| Live lifecycle | Bounded registration addition, exact retirement, complete admitted composition pinning, generation-guarded activation | Adaptive variant selection and qualified state migration |
| Durable operations | Stable command/attempt identities, explicit durability, immutable recipes and bounded results; interrupted/unknown reconciliation | Studies, recorded inputs/traces and broader continuation |
| Observation | Typed identities/correlation, clocks, counters and provenance; bounded subscriptions with explicit gaps | Detailed execution traces, workload profiles and visual drill-down |
| Resource policy | Existing limits/admission observations; one resources() inspection/policy/maintenance contract with supported controls and explicit unsupported capabilities | Dynamic credit/backing, demand-aware scheduling, direct paging and qualified tiered cache in existing memory/serving/backend owners |
| SDK adapter boundary | Owned versioned request/result schemas and capabilities over native operations; authorization remains in Service | SDK-hosted MCP and authenticated native wire |
| Continuation and extension | Checkpoint compatibility/envelope contracts tied to existing formats; recognized primitive/artifact interfaces and explicit unsupported boundaries | Full task restore, actual child-worker admission and additional backend ABIs |

Preserve one mathematical engine, source authority, StateRoot publisher per session, ResourceArbiter and actual physical completion/quarantine. Extend existing provider and task interfaces where needed. Do not add a graph interpreter, allocator or plugin registry merely to unify names.

Initial task/model/mapping drafts can import and freeze existing supported definitions and preparation choices. Unsupported primitive edits or shape/effect combinations return precise capability failures. The foundation contains real paths and checks; later lanes supply additional semantics and implementations.

### Maintenance rules

Apply the [Rust design and reuse rules](API_AND_PROTOCOLS.md#2-rust-design-and-library-reuse): share existing library primitives, use efficient native ownership/static dispatch where useful, and keep adapters outside hot execution. Prefer clean, simple high performance when available; otherwise simple design with targeted optimization of measured hot paths. These are responsibilities, not a crate/trait/test per concept.

- Prefer small modules in existing crates. Add a crate only for a real dependency, packaging or isolation boundary.
- Distinguish definition identity, numerical/state compatibility, implementation identity and live prepared ownership. Content digests cannot substitute for live permits.
- Keep model-specific mathematics and source roles in their model adapters. Shared operators and physical implementations remain model-neutral.
- Keep typed SDK operations authoritative. Derive wire/tool schema information from their owned types where practical, while preserving intentional protocol projections.
- Version serialized definitions and required capabilities. Accept compatible additive data; refuse unknown required semantics or incompatible interfaces. Avoid promises about Rust binary ABI or portable GPU handles.
- Resolve discovery, policy, compilation, schema handling and human-readable diagnostics outside token/kernel execution. Native execution uses prepared bindings.
- Prefer explicit errors with stable codes, operation/region/port context and actionable details. Avoid frontend-specific string parsing.
- Introduce abstractions with a working consumer. A future capability can be described and explicitly unsupported without shipping an empty execution framework.

## 3. Shared foundation phases

### PS-F1 — Reusable Service and simple SDK

**Outcome:** one embedded Service supports the public SDK and existing CLI/TUI/Web through the original Runtime and execution owners.

**API:** [Public SDK and result/lifetime contracts](API_AND_PROTOCOLS.md#3-public-sdk). F1 establishes the completed-result builder convention and exact registration/listener/request identities; wire transport remains M2.

**Entry:** UX-11D is accepted and native discovery is committed. Read its current implementation/qualification and coordinate active configuration/control/preparation/lifecycle file ownership before extraction. Reported commit IDs identify work, not a requirement to restore historical source. Broader provider features remain in their owning plan.

**Current implementation (28 Nov; initial unit verified):** embedded Service/Client,
independent management reaping, shared canonical source/pull/preparation policy,
exact native listeners through the original control-owned serving slot and
wakeable original output receipts are implemented. Await/stream/blocking results
retain native output/usage and terminal outcomes; foreground TUI/Web ownership
uses Service. No listener/UI/global process hooks are implicit in embedding.

Bounded queryable management outcomes after observer drop, shared RunHandle/start
collectors and Client discovery/settings orchestration landed at `58940138`.
TUI/Web Actions, profile operations, fit/pull previews, cache maintenance and
operational sinks use native Service/Client at `4e3f10a1`. Presentation workers
complete without UI polling, forward exact native cancellation and drain
foreground terminal results. Process bootstrap selects logs before Service creation.

Ordinary serving and source-bound GPU run now use native load/listener/run
operations in joined Service scopes. Configuration/profile/discovery/catalog pull
and cache inspect/verify share typed Client operations. General provider transfer
monitors and owned cache-reclamation outcomes retain their original lower APIs
inside the same command owner. Blocking receipt polling preserves ordinary
nonstreaming output semantics and observes process cancellation without another
runtime or token channel.

Ordinary CPU run now submits
`Client::load_routes(ModelLoadRequest::CpuPlanned(plan))`. The CPU adapter retains
the original `run::cpu::Plan` selection's GGUF descriptor, exact sidecars and
`PreparedCpu` envelope in `host/system-ram`. One exclusive session reuses that
prepaid state and temporary storage through actual destruction. New source, model
and tokenizer wrappers, the boxed session, router and receipts have their own
original-domain charges; process-lifetime tokenizer and Rayon storage retain their existing
owners. The default prefill chunk is 128 and explicit chunks remain unchanged.
Bounded custom sidecars use the original tokenizer and its full prompt scratch
bound. A final cold observation may tighten the original availability/headroom
proposal before publication; this remains advisory, with no OS RAM guarantee.

The executable owns signals and input, drains native cancellation receipts and
joins Service cleanup on success, error and unwind. Embedding installs no implicit
process-global logging, signals, sockets or UI. CPU teacher/audit requests retain
the explicit diagnostic driver; ordinary planned loading refuses those controls
before materialization. PS-F1 is accepted on the real cached CPU lifecycle,
assembled source/cache coverage and complete repository gate; the
[live TODO](TODO.md) records their scope. Durable F2/live F3 support and backend
parity remain separate.

#### Incoming source boundary

Reuse the native `zerogravity::discovery` module introduced by the provider work. Its named `Source`/`Kind`, entries, pages, curated/local browsing, remote browsing and repository inspection are discovery observations. A selected repository or successful pull does not grant execution eligibility. Source providers are distinct from core `RegionExecutionProvider`/`PreparedExecutable` contracts for executable lowering; the current source enum/functions do not require a new plugin trait or registry.

Keep three operations distinct: discover/select → explicitly resolve and pull → prepare/load through the original source-aware planner. Normal selection can resolve a floating reference to its immutable source identity; users need not enter commits manually. Named sources, direct URLs/locators and local paths converge on those same existing authorities.

| Current boundary | Service responsibility | Retained adapter responsibility |
| --- | --- | --- |
| SDK `discovery.rs`, `discovery/remote.rs`; `configuration.rs` / `configuration/file.rs`; `pipelines::Document.sources` | Reuse discovery and original optimistic atomic configuration publication. Preserve observed source list/document checks and source-scoped results. | Navigation, focused search, source forms and rendering. |
| CLI `control_host.rs` and `control_host/{actions,work,progress,settings}.rs` | Own effective configuration, one Runtime, operation supervision, typed outcomes and joined retirement. Include `Browse`, `Repository`, `SaveSources`, `Pull` and `Load` orchestration. | Terminal preferences, Web projection/authentication, presentation progress and bounded display copies. |
| CLI `resident.rs`, `run_cli/{source,qwen_source}.rs`, `config_cli.rs`, `serve/canonical.rs` | Share cold policy, exact source resolution, eligibility, backend preflight and resident preparation. | Argv grammar, prompts/offers, process signals and output formatting. |
| CLI `pull.rs` / `pull_native.rs`; SDK `artifacts/pull.rs` | Reuse `HubSelection`, `HubPull`, `PreparedHubPull`, original receipts, cache publication and transfer controls. Expose owned typed acquisition outcomes before formatting. | Consent UI and progress destinations; credentials stay in the existing credential/transport boundary. |
| Engine `router/{event_channel,dispatch}.rs` and `output.rs` | Extend original charged receipt waiting for native async use; retain exact output, usage, errors, cancellation and backpressure. | Rendering or forwarding events. |
| CLI `output/operational.rs` and log views | Own configurable operational event/sink lifetimes without inheriting the process-global CLI singleton. | Select terminal/file destinations and restore terminal state. |

The provider plan states the implemented subset and outstanding limits. Landed discovery covers HF/GitHub/local kinds; custom endpoints, new credential stores, every release/object adapter and full hub enumeration are independent additions. Preserve native page/cursor semantics and documented search limits through Service; a bounded response is not whole-catalog enumeration.

#### One implementation unit

1. Put reusable Service/Client modules in the existing SDK facade and extract the complete cold discovery/acquisition/preparation flow. Preserve advanced Runtime/provider interfaces and explicit acquisition policy. The service does not depend on CLI types, TTY behavior or a Web host.
2. Give Service autonomous management supervision. Preserve the bounded single management action slot initially; no UI polling or result query may be required to reap work. This slot does not limit ordinary SDK run/stream concurrency: inference admission continues through the original scheduler. Retain typed discovery pages, repository observations, pull receipts and terminal errors independently of the native view or Web `latest` result. Leave durable command/restart storage in F2.
3. Implement the supported `pull`, `load`, `model.run/stream`, `serve`, capability/inspection and joined-shutdown surface. Native async waits use the existing receiver's `poll_recv`; the blocking facade shares a long-lived driver. Extend original receipt completion for cancellation/worker-loss paths and drain the same bounded receiver when collecting a result. Neither creates a second token channel or per-call runtime. Complete output/usage comes from original outcomes, including results larger than the current 64 KiB UI display limit; pipeline usage states whether it covers the final stage or all collected stages.
4. Migrate CLI/TUI/Web dispatch to the same Service. Keep model registration and listener generation checks, safe public errors and full native causes. Source edits retain stale-document checks; restricted clients cannot grant new local filesystem roots. Removing a discovery source changes its configuration, while acquired snapshots, aliases, transfers, model owners and user files retain their original lifetimes.

Embedding installs no process-global logging, signals, sockets or UI implicitly. Client/view disconnection does not shut down the owner. Owner shutdown stops new management submissions, cancels and joins work outside shared locks, closes owned listeners, retires the original Runtime and finishes sinks, preserving primary and cleanup errors. Terminal restoration remains adapter work before potentially long joins.

Cancellation requested, observed terminal cancellation and physical retirement remain distinct. The current UI message after `stream.cancel()` cannot become a successful completed SDK receipt. Remote discovery uses bounded cooperative HTTP cancellation; shutdown joins that worker instead of discarding it.

#### Working exit

| Acceptance | Reuse | Required F1 evidence |
| --- | --- | --- |
| Embedded model lifecycle | `crates/zerogravity/tests/fabric_sdk.rs` exact control-client lifecycle; CLI `tests/run_unified.rs` serving harness | One already authorized real source: public Service load → run/stream → actual HTTP inference on the same registration → joined shutdown. Compare text, usage and finish; `/v1/models` alone does not qualify serving. |
| No-UI operation completion | Shared action-slot/cancellation tests and original download outcomes | Drop observer subscriptions to Service-owned management work and make no polling/query calls while gated work completes. Service joins and records its typed outcome; a subsequent operation starts without poll-triggered reaping. Preserve cancellation-on-drop where it is the existing request-scoped inference stream contract. Exercise shutdown/cancel races in this scope. |
| Async and blocking behavior | Engine `event_channel.rs` wakeups; dispatch/backpressure/lifecycle tests | On a single-thread executor, pending receipt waits yield, unrelated work advances, publication wakes the pending consumer without lost wakeups, and cancellation/disconnect wake correctly. Blocking and async consumers preserve the same result semantics. |
| Source discovery and exact reuse | Incoming provider acceptance; `fabric_artifacts.rs`, artifact acquisition fixtures, `cache_prepare.rs` and CLI `run_unified.rs` | Combine accepted discovery/explicit transfer/publication evidence with valid-model cached loading through the same selectors and role-bound source owners. Reuse has no new transfer; missing/ambiguous/offline/stale choices refuse appropriately. LICENSE-byte pulls prove acquisition mechanics; valid cached sources must also reach actual inference. Unchanged acquisition requires no fresh model download or duplicate combined fixture. |
| Presentation-neutral embedding | Minimal SDK feature check, CLI output/privacy/logging and PTY/Web tests | Service/Client compile without TUI/Web; embedding has no unsolicited I/O/global hooks. Long UTF-8 results retain complete native output/usage while UI copies stay bounded. Run affected frontend/logging regression after migration. |

Fold typed errors, exact cancellation identities, stale registrations/configuration and source-removal preservation into these scopes. Assemble existing source/discovery/acquisition/cache evidence with the real SDK same-registration inference lifecycle; a separate scenario per boundary is unnecessary. Reuse unchanged provider/backend evidence; changed physical lifetimes retain their required real-source canary. Run the assembled `scripts/check.sh` gate once the F1 unit is complete, under current AGENTS.md acquisition/isolation rules. Preparation itself needs no build, GPU run or fresh historical acceptance cycle.

The cold atomic route-set transaction is the F1 consumer. Sequential live registration and activation remain F3; durable operations remain F2. Full MCP, daemon/remote attachment, new model families and backend parity do not gate this F1 exit.

### PS-F2 — Programmable contracts, records and observation

**Outcome:** every later client and capability uses one native authoring/control model.

**Current implementation:** bounded serial-task drafts and immutable revisions
reuse Config/PipelinePatch and exact loaded-model bindings. Native preparation,
retained task lookup/list/forget and RunBuilder use the original engine plan and
receipts. The restricted Client exposes owned version-1 authoring/preparation
commands, observations, safe errors and service-wide grants. Optional portable
task recipes now persist with scoped keyed replay in a bounded atomic store;
reopening requires explicit fresh model bindings before preparation. Model/mapping
identity recipes share that store, preserving authenticated digests and exact
supported semantic fingerprints. Native restore requires fresh authenticated owners.
Explicit keyed CPU mapping preparation now records resolved intent and its original
operation before dispatch, gates native work on an atomic Started transition and
retains immutable terminal facts. Scoped replay precedes live lookup/admission;
a new key creates a new attempt. Bounded inventory exposes historical facts and
separate optional current references. Reconciliation atomically interrupts only
unstarted work; unresolved Started attempts remain CompletionUnknown without
restoring credit. Ordinary preparation/execution remains ephemeral. Service IDs
no longer deterministically repeat after restart.
Resource inspection now reads
bounded original ledger pages and native scheduler facts; owned control cursors
reuse the existing ring, with gaps and retained management-completion correlation.
Native model imports now retain original ModelProgram/source owners in that
same bounded registry. Distinct mapping drafts freeze exact model revisions,
closed regions and SelectedMode. Managed preparation reuses engine verification
and a real CPU RMS provider; bounded region lookup/list/forget supports adapter
recovery. Original source admission covers per-execution host buffers, with
output charge retained through the native result. Bounded native/adapter node
and closed-boundary inspection derives from those same immutable recordings,
with exact topology/numerical/state facts and retained mapping inspection after
model-record deletion. Named definition details use the existing detail grant.
Arbitrary mathematics,
multi-kernel transforms, wire tensor execution and full-route activation remain
later capabilities. The CPU/no-submission durable command scope is implemented;
generic GPU physical-domain recovery remains unadvertised and independent.
Committed GGUF CPU checkpoint metadata/compatibility now uses the existing codec,
source authority, bounded integrity reader and authoring collection. Restricted
queries expose immutable observations; actual restore retains full native state
validation, admission and SessionAuthority publication. Full task continuation is
not implied. Resources::estimate_region now exposes the retained original CPU
provider's conservative per-invocation host output/scratch bounds through SDK and
restricted adapters. It neither reserves capacity nor samples total demand.
F2 is accepted on this supported native scope. Broader profiling belongs to PS-E1;
transport identity to PS-M1/M2; additional durable effects and live policy to their
actual consumers; dynamic memory/tiering to existing memory/backend lanes; worker
IPC to PS-X. Generic GPU recovery waits for real device dispatch and original
retirement authority. These remain explicitly unsupported follow-ons.
Prepared plans remain metadata. F3 now retains every original model owner when a
composition is admitted, with per-stage compute admission and original retirement.

**API:** [Typed authoring/live references](API_AND_PROTOCOLS.md#4-programmable-authoring-and-live-control) and [commands, errors and observations](API_AND_PROTOCOLS.md#5-operations-errors-and-observation). Establish these native shapes now; later adapters add transport, and capability lanes add supported semantics.

Implement the small shared object vocabulary: immutable artifacts/recipes; typed task/model/mapping drafts and revisions; live prepared references; operations/attempts; activation generations; checkpoint compatibility descriptors. Reuse existing source/session/registration identities.

Exercise the authoring boundary with an existing model definition, serial pipeline and one actual supported closed-region preparation. Validate complete ports, numerical/state/source effects and original provider binding. For already supported definitions, imported scopes retain their deterministic expansion into the canonical plan. Additional nested authoring and primitive edits are capability increments in PS-C2. Mapping descriptions remain preparation inputs and inspection views.

Provide owned request/result types, capability discovery, typed errors and operation handles directly through Client. Keep borrowed native types out of owned serialized DTOs while preserving valid advanced native Rust APIs. An adapter can submit, query, cancel, inspect and subscribe without depending on CLI modules, Web projections or a mandatory transport.

Implement a small native grant context: trusted embedded ownership and explicitly restricted adapter views, with Service enforcing mutations and private-detail access. Scope command identity and visible operations appropriately. Test denied operations and detail access here; MCP authentication later maps to this established policy. No general identity-management framework is required.

Implement the minimal durable core now:

- Persist an accepted durable command with its resolved argument identity before returning a durable acknowledgement.
- Atomically deduplicate scoped command keys against submitted intent before re-resolving floating references/defaults. Same intent returns its original result/operation; different intent conflicts. Durable acceptance commits before mutation/submission effects; result access still checks current grants.
- Retain immutable recipes and bounded operation/attempt outcomes; distinguish ephemeral work.
- Use existing atomic artifact/cache primitives. Introduce a small transactional index only for concrete consistency/search requirements.
- Record service epochs, coarse dirty/clean physical-domain ownership epochs and interrupted/completion-unknown outcomes. After unclean or unknown submitted work, fresh admission on an affected domain requires trusted original backend/supervisor retirement proof; otherwise retain unavailable/quarantined status. Process death, elapsed time or a superficial health probe do not restore credit.
- Keep terminal outcomes queryable independently of notification delivery. Make retention/expiry explicit.

Observation envelopes identify service/operation/revision/run and supported semantic/physical scopes, with clocks, units, field provenance, sequence/cursor and gap reporting. Routine counters remain compact; optional traces have budgets and declared overhead. Raw prompts/tokens/tensors require a separate capture choice.

Establish [resource policy and cache control](API_AND_PROTOCOLS.md#45-resource-policy-and-cache-control) over current native limits and observations. Keep saved configuration, per-scope policy mutation/applied generations and model/mapping revisions distinct. Estimates never grant capacity. Exercise supported inspection/control and truthful unavailable demand; dynamic allocation, native paging, tier providers and full parking are not F2 implementations.

Define the checkpoint envelope and exact compatibility fields around existing qualified codecs. Recipe recovery, neural restore and full task continuation retain distinct meanings. Establish the rule that a future experimental worker must use original parent-issued resource authority; implement worker IPC only with an actual child consumer in PS-X.

**Working exit:**

- SDK creates/edits/freezes a supported definition, prepares it, runs it and inspects actual identities and selected mapping.
- Stale edits, wrong source/state bindings and unsupported capabilities refuse before submission.
- Two native clients see the same operation/result; duplicate command submission is idempotent.
- Restart preserves recorded recipes/outcomes and reports interrupted work truthfully; rerun creates a new attempt with fresh preparation only on eligible domains. CPU or clean/no-submission recovery can qualify independently; generic GPU recovery and a cross-process broker are not foundation prerequisites.
- A native adapter conformance test consumes only public Client contracts. Full MCP protocol implementation is not required.

This exit is bounded to the advertised native scope above. Existing recognized
semantic/source/artifact/provider boundaries are documented in the API contract;
they do not imply arbitrary kernel loading or a plugin ABI. The owning TODO
retains conditional follow-ons under their actual consumers. F3's qualified live
ownership and integration exit below completes the bounded common foundation.

### PS-F3 — Safe live ownership and foundation integration

**Outcome:** later lanes can change supported registrations and prepared revisions without redesigning the shared lifecycle.

**Current implementation:** compatible host-text additions reuse the original
router, workers, host budget and CPU source loader. Private preparation runs
outside the lifecycle lock; bounded alias publication preserves existing owners
and sessions. Native/declared SDK loads return only requested new handles.
Admitted serial tasks retain all original stage readers through retirement;
future stage compute remains independently admitted. Shutdown revokes deferred
admission, waits active work and preserves retained backing. Actual CPU lifecycle,
physical CUDA shared-reader retirement and the final assembled repository gate
pass. Guarded complete serial-task publication now shares that registry and exact
admission boundary. Keyed activation persists intent/dispatch permission in the
existing command store and reconciles original publication receipts, without
restoring live references on reopen. Focused durability/admission/grant tests,
the extended actual cached CPU lifecycle and the complete assembled gate pass.
The common foundation is accepted on native CPU host-text/serial-task scope,
reusing accepted authenticated CPU-region, fresh-binding recovery and committed
CPU checkpoint compatibility/restore evidence. This does not qualify GPU live
addition, live policy transitions, general task continuation or MCP transport.

**API:** [Prepared references and guarded activation](API_AND_PROTOCOLS.md#4-programmable-authoring-and-live-control). Publish actual generations and retirement/coexistence outcomes; complete candidates, diagnostic regions and persistent recipes remain distinct.

Implement a bounded add-registration transaction through the original catalog, scheduler and admission. Preparing/loading B while A is registered must not rebuild A, replace its source owner or silently discard its sessions. Publish exact registrations only after successful preparation; release failed unpublished work through original retirement.

Implement generation-guarded route/pipeline activation for a supported existing prepared revision. Retain the full admitted composition, including later-stage model owners. Retention does not reserve every future stage's worst-case scratch; compute is admitted at its real stage boundary.

Keep public alias retirement separate from physical owner retirement. New requests see the intended registration/revision; admitted tasks and sessions retain their exact owners. Old captures, readers, buffers and queued commands live through actual completion or quarantine.

Account old/new coexistence before activation. A preparation/capacity failure leaves current service usable. Where coexistence is impossible, expose explicit drain/reprepare instead of pretending the change is immediate. Original capacity refusal suffices for this exit; elastic growth and offload do not gate it. Apply generation/owner rules when a supported live resource-policy consumer is added; lower-cap drain must preserve spendable admitted guarantees/progress credit. Current resource limits are immutable, so an empty live-policy framework is not a foundation prerequisite.

Persist activation intent and distinguish it from observed publication. Reconcile duplicate commands and crashes around publication/receipt without inventing a global transaction covering disk, routes and GPU state. Future-admission rollback does not rewind emitted output or advanced sessions.

Use existing supported checkpoint compatibility/restore as a concrete contract consumer. This phase does not add arbitrary state migration, generic task resume or a cross-process device broker.

**Foundation exit — the common release point:**

1. In one Service: load A; run A; load B; run both; prepare/run a supported A→B task; serve an exact existing registration.
2. Inspect the task, source-bound model program and one real region's requested/prepared mapping through public SDK contracts.
3. Change/retire a later-stage public alias while an admitted task retains its original complete composition. New requests follow the new generation or exact refusal.
4. Demonstrate failed preparation, capacity refusal, stale generation and cancellation without corrupting active work or prematurely releasing physical owners.
5. Record a recipe/operation, reconnect through another direct Client and reconcile a restart. Fresh preparation does not reuse serialized native handles.
6. Exercise typed serialization/adapter conformance, optional-feature boundaries, slow observation, owned logging and joined shutdown.
7. Complete applicable real-source/numerical/state/physical checks and the final assembled repository gate.

The gate proves the common contracts on advertised existing scope. It does not require vLLM performance parity, every backend's new features, a finished MCP server, generic DAG execution or an arbitrary-kernel sandbox. Missing hardware or a backend-local failure limits that affected acceptance; it must not be presented as a pass or silently broaden support.

After this exit, start ready backend and adapter lanes immediately. Do not wait for the entire roadmap below.

## 4. Public packaging and SDK-hosted MCP

Keep responsibilities small:

| Home | Responsibility |
| --- | --- |
| zerogravity::service | Application ownership, lifecycle orchestration, operation supervision, records and sinks |
| zerogravity::client | Direct/attached typed operations, convenient builders and handles |
| zerogravity::blocking | Same operation semantics through a shared long-lived driver |
| Optional zerogravity::mcp module | MCP host and protocol projection using Client |
| Existing core/engine/model/backend/artifact/serving owners | Mathematical, source, state, physical and inference-protocol contracts |
| CLI/TUI/Web | User input, process integration and presentation |

An outward MCP crate is an alternative if dependency size/build isolation justifies it; it depends on the facade, and the facade must not depend back on it. The optional-module design is sufficient initially. Native inference must build and run without MCP, Web or TUI dependencies enabled.

Current optional `mcp` hosting API for the restricted native authoring/control
surface; `Server::new` is observation-only and `from_adapter` preserves explicit
grants. The operational M1 continuation now projects supported model/source/
listener/settings/cache management, bounded Service-owned inference and explicit
acquisition preview/pull over original Client operations. Authorized MCP resource
reads project those same queries and Service identities. Bounded subscriptions
invalidate only the existing native control-observation ring, with URI-only hints,
original cursor/gap semantics and joined listener cleanup. Optional `mcp-http`
adds authenticated private loopback HTTP with fixed endpoint credentials, immutable
native grants, bounded request/connection lifetimes and joined cleanup. Public
OAuth/remote TLS remain separate consumers. M2 local control transport and the
owned `ControlClient` now support typed attached control and the same MCP host.
Borrowed Client/model/run handles retain their later transport consumer.
The stdio hosting API remains:

```rust
let service = zerogravity::Service::embedded().await?;
let client = service.client();

// The same application owns the service and exposes it to agents.
let result = zerogravity::mcp::Server::new(client)
    .serve_stdio()
    .await;
let shutdown = service.shutdown().await;
result?;
shutdown?;
```

The same host accepts the attached owned control SDK:

```rust
let control = zerogravity::client::ControlClient::connect(&endpoint).await?;

zerogravity::mcp::Server::from_control(control)
    .serve_stdio()
    .await?;
```

Both examples are implemented for their compiled control DTO intersection.
Real applications also join shutdown on error paths; the `mcp_stdio` example does
so. MCP host closure releases its transport/request scopes without unloading
Service-owned models or stopping the independently owned Service. The current
host uses rmcp's 2026-07-28 core, typed operation polling, authorized resource
views and bounded control-ring invalidations. The [private HTTP host](API_AND_PROTOCOLS.md#private-loopback-http-host)
reuses the same handlers through official rmcp Streamable HTTP and Hyper, with
JSON responses and request-scoped SSE. Broader resource invalidations, public HTTP
authorization and optional extensions retain their actual consumers.

PS-F2 establishes the adapter-facing contracts; PS-F3 completes and qualifies their supported lifecycle behavior. PS-M implements protocol/transport behavior afterward. SDK-hostability is an architectural requirement from the start, not a requirement to finish MCP before backend work.

## 5. Parallel lanes after the foundation exit

A lane can start when its concrete prerequisites exist. Every feature ships first as a native service/SDK operation; MCP and UI project it when their adapters are ready. A delayed projection does not block native acceptance. Joint product acceptance later proves parity across the supported surfaces.

| Lane | Work and useful completion | Actual dependencies |
| --- | --- | --- |
| ROCm parity — existing Phase 3 | Resume retained P3C scope on authorized AMD targets; real numerical/state/serving correctness and matched optimized baseline comparisons | Foundation exit; lane-specific source/environment/capacity. No CUDA/MCP dependency |
| CUDA parity — existing Phase 4 | Independently close NVIDIA correctness/ownership gaps and matched optimized baseline comparisons | Foundation exit; lane-specific source/environment/capacity. No ROCm/MCP dependency |
| Memory/serving — elastic residency and resource-aware scheduling | Extend original ledger, batch pool growth/trim, executor demand and fair scheduling; direct paging and optional tier consumers | Foundation exit. One common owner; HIP/CUDA direct kernels develop independently. Integrated elasticity needs that common core plus one qualified backend, not all backends or MCP |
| PS-M — native attachment and MCP | SDK-hosted MCP; foreground headless service; authenticated native Client attachment and race-safe UI bootstrap | Foundation exit. No new composition or GPU parity dependency |
| PS-C — task and model composition | Bounded useful task DAGs and independently validated authored models through normal catalog/load/run/serve | Foundation contracts. Task and model sublanes are independent |
| PS-K — execution mapping and transforms | Bidirectional provenance, explicit chains, supported multi-operation fusion/capture/layout choices | Foundation region/provider contracts; existing models suffice |
| PS-E — profiles, experiments and policies | Recorded workload comparisons and finite native qualified selection policies | Foundation observations/revisions/activation. Additional region studies consume PS-K candidates |
| PS-S — continuation | Qualified task/session checkpoint envelopes, resume and fork | Foundation records + existing checkpoint owners; pipeline continuation uses PS-C's concrete task contracts |
| PS-X — isolated extension | Actual bounded compilation/native trials and parent-authoritative cross-process admission where used | Foundation resource/ABI boundaries; actual region interface when consumed |

Vulkan and optional compiled providers remain lower-priority consumers of these same seams under the full plan. Neither is required to establish the foundation exit. A supported native fusion does not require MIGraphX/TensorRT integration.

See the [memory dependency table](../memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md#7-delivery-and-acceptance) for the exact split. Basic bounded resource scheduling does not wait for PS-E; PS-E tunes already qualified choices. Local prefix spill needs the applicable page/domain codec and real bounded IO consumer. Live parking needs PS-S's full continuation scope, and multi-stage parking also needs its concrete PS-C edge contracts. Optional remote storage is independent. Existing qualified backend routes remain available while those features develop.

### PS-M — two independent integration milestones

**M1: SDK-hosted MCP.** Implement the [MCP projection](API_AND_PROTOCOLS.md#7-mcp-projection-m1) using optional rmcp with normal compatible dependency resolution. Bind an embedded Client directly. Expose capability discovery, exact model operations, supported draft/prepare/inspect operations, operation get/cancel/results and bounded observation. Implement negotiated supported protocol features; ordinary operation polling remains available without optional protocol extensions. Keep inference, browser control and privileged experiments scoped by native authorization.

**M2: native attachment and process modes.** Implement the [native attachment protocol](API_AND_PROTOCOLS.md#6-native-attachment-protocol-m2): HTTP/JSON and bounded SSE over a private Unix socket, reusing existing transport libraries. Include owned wire DTOs, authenticated local endpoint, service epoch/identity and bounded subscriptions. Headless foreground mode owns Service. TUI/Web attach to the selected existing service or embed it only after serialized discovery establishes absence. Authentication/version/busy/live-owner failures do not launch a hidden second runtime. Explicit embedded/connect modes remain available.

**Current M2 unit:** optional Linux `native` hosts existing owned adapter queries
and commands over private authenticated Unix HTTP. `Connection` pins the original
live Service namespace, accepts typed native inputs and returns canonical owned
JSON results. Reuse shared exact-integer encoding and bounded IO; portable
inspection/download metadata no longer requires execution features. Owner-private
XDG/explicit endpoints, peer UID, lifetime lock, bounded stale-owner probing and
inode-safe cleanup preserve one discoverable owner. Accepted operations retain
their original Service collectors/receipts across reconnect and host closure.

Bounded control SSE now projects the original observation ring with explicit
cursor registration, exact original pages/gaps, five-second heartbeat pages and
shared request admission. A caller-owned `ObservationStream` retains the last
fully delivered cursor across cancelled reads, supports explicit reconnect and
drops only its own IO. Opening/idle/frame bounds and joined host cleanup retain
native operation ownership; no additional event/replay store is introduced.

The owned async `ControlClient` now dispatches original typed queries/commands
directly or through native attachment, with explicit transport uncertainty and
pinned grant context. MCP stdio/private HTTP consume that same boundary, intersect
remote support for discovery and join complete async handlers. Response schemas
reuse original DTOs; locally unavailable feature variants refuse explicitly.

Foreground `daemon` now reserves the original native endpoint before constructing
Service. MCP stdio uses explicit connect/embedded modes or serialized attach-or-embed;
only initial established absence can reach binding and then Service construction.
The original endpoint lock survives failed publication and transport termination
through joined Service cleanup. Signals close the bounded nonblocking stdio pump,
join MCP handlers, then retire owned Service/native hosting. Fixed host grants and
configuration remain native; attaching cannot apply local host-creation policy.

Owned foreground `ControlClient::run` now opens the same original request receipt
through a direct adapter or native SSE. Exact acceptance precedes reliable text and
the complete original terminal; fixed output grants, bounded framing, cancellation
on owner loss and explicit transport uncertainty preserve request ownership.
No operation record, collector, Runtime or run store is added.

Explicit Web attachment now consumes this owned boundary with the existing
browser presentation and action slot: original live model/performance/scheduler
observations, configured/cached-selector load and load-and-run, foreground
invocation, exact unload and fixed-host allowlisted settings. Configured loading
captures one host document inside the original supervised Load operation, retains
its policy and fixed cache namespace, and uses the original planner/loaders. Quick
run preflights a single route and invokes its exact returned registration. No
acquisition or per-request backend/device overrides are implied. One process
reactor drives the existing synchronous Web/action workers. Portable bounded
cache/device queries now expose original cold observations. Attached Models keeps
one 32-row cache page, sanitizes source labels and loads exact observed digests;
Devices displays host facts without placement actions. Attached Models now also
projects original cache inspection, verification, aliases and explicit confirmed
reclamation. Portable requests preserve actual host support/grants, original
reader/reference checks and retained outcomes; busy or incomplete work is never
reported as successful deletion. Relevant owner events or an observation gap
refresh cold views; token activity does not scan them.
Attached Discover now reads bounded fixed-host source/catalog metadata and routes
local, curated and explicitly online browsing through original BrowseSources
operations. Portable scope-free inventory preserves target status/payload holds;
private local selectors and failures stay outside browser results/logs. Source-only
grants need no cache context. Exact page intent, original cancellation/detach and
cold owner invalidations preserve source and operation ownership without another
store. Routine live snapshots do not reset a pending browse. Attached source
management now reuses original ReadSources/ReplaceSources: fixed grants, an exact
retained observation, private local-root reconstruction and original document
conflicts protect staged remote edits and existing-source enable/removal. No new
SDK command, snapshot registry or source/cache owner is introduced.
Explicit repository-file inspection now adds portable original File/Repository
metadata over the retained Sources repository operation. Fixed source/online/private
and observe grants, immutable pin checks, original resolver limits and safe errors
protect a read-only table; optional byte sizes remain exact across browser JSON.
Metadata-only trusted transport reuse introduces no acquisition, cache publication
or new owner. Dedicated pending/results survive cold refresh and reconnect never
replays inspection.
Attached Transfers now projects original cold checkpoint records through portable
PartialInventory pages: fixed host root, observe/maintain_cache, original full-scan
bounds and failures, duplicate-preserving positional continuation and no operation
or acquisition intent. Each page is a fresh sample; sizes remain exact through
browser strings/BigInt. Cache and partial cursors stay independent, partial failures
have a separate safe warning, and original invalidations reset both. Read-only
rows distinguish duplicate keys without treating them as snapshot/live-transfer
identities. Original payload, admission and owner checks remain with actual recovery.
Attached Profiles now pages original named inventory and projects read/create/
copy/validate/allowlisted update/remove through original Settings operations. Only
an exact named ConfigurationTarget proves sibling namespace authority; portable
same-path documents do not. Retained observations bind Service, kind, target and
policy, with original private-root checks, source anchoring and exact conflicts.
Default and the immutable selected host remain protected. One Web observation
binds selector/bytes/existence; inactive reads and edits never change selected-host
presentation or chat policy. Fixed-host @active reads/edits remain independent of
sibling inventory, and invalid YAML keeps safe validation/removal. Paging, original
action ownership and reconnect add no store or runtime. The later one-shot
foreground consumer below uses this observation; raw replacement stays unavailable.
Attached Serve now exposes original listener inspection and exact start/stop with
portable requests, actual remote support and fixed grants. Start explicitly selects
a ready model alias/registration and numeric IP:PORT (loopback by default).
The trusted host supplies optional inference authentication, independent of
control credentials; explicit network binds use plaintext HTTP. Stop pins the
full Service/generation/address reference through confirmation. Original single-slot
listener and operation owners retain cancellation, stale-ref refusal and joined
cleanup across Web receipt loss, detach/reconnect and Service shutdown. No new
store/runtime is introduced; embedded profile-based Start/Stop remains unchanged.
Attached acquisition now carries portable explicit preview/pull requests and safe
results through the existing native operation owner. Independent fixed grants,
explicit online metadata, immutable selected files or exact catalog recipes,
consent, payload holds and host cache context remain authoritative. Draft changes
have no effect; matching preview receipts may derive pins but never grant transfer
authority. The browser keeps exact operation IDs/byte counts and never loads an
acquired digest through a different cache. Explicit daemon acquisition grants fix
the existing cache policy without creating cache bytes at bootstrap. Original
cancellation, observer detach/reconnect and joined Service shutdown remain intact.
Browser closure leaves accepted actions with their process owner. UI exit closes
foreground request ownership and joins its observers; it does not cancel accepted
host management work or shut down the foreign Service. Unsupported attached controls
are unavailable, and native failures never create a local fallback.

Attached Downloads now observes the original current/last transfer and projects
exact-reference pause/resume/cancel through independent fixed authority. Commands
bypass the occupied acquisition worker without creating another operation/store;
original checkpoint acknowledgement, locks, quota, publication and shutdown remain
authoritative. Portable metadata preserves private fields and exact integer facts;
Web reload/reconnect never replay control or replace the acquisition receipt.

Native TUI and Web now share serialized attach-or-embed with daemon/MCP ownership:
reserve before Service creation; retain the original lock through joined cleanup;
only verified absence permits embedding. Explicit embedded/connect modes and fixed
host policy remain. Attached TUI Home/Running/Serve reuse original portable facts,
exact loaded-model/listener references and the existing Actions/ControlClient.
A bounded observation worker keeps terminal input responsive and joins on exit.
Attached Models now uses bounded original cache pages, exact digest controls and
configured/cached load through the same native operations as Web. Devices projects
original read-only observations. A cancellable joined cold reader preserves page
intent and clears stale rows on failure; cache mutation results retain native
reader/reference refusals and independent Service ownership. Discover projects fixed-host source/catalog inventory, explicit bounded browsing
and pinned repository-file metadata through the accepted Web/native owners.
Local entries stay observation-only. Source/page intent and original Service
identity guard late results; Back/Refresh never replay online requests.

Manage sources stages edits against an exact retained host observation. Hidden
local roots stay with the original host; concurrent document changes refuse.
Transfers pages read-only checkpoint metadata. Downloads observes and controls
only the original live transfer. A separate draft in Downloads or Discover
previews metadata and requires explicit consent to pull an immutable selection
through the original Service. Neither refresh nor detach replays the operation.
Attached TUI Profiles pages the original host namespace and uses retained
Settings observations for named edits, copy, validation and confirmed removal.
This does not switch host policy. The Rust SDK can explicitly connect to the
same host and stream, await or start a run on an exact model registration. A
collected handle can request cancellation and still await the original outcome;
it exposes no borrowed Runtime. A backend-free SDK or MCP reader can inspect a
rich host's original region, preparation, checkpoint and authoring metadata.
Host capabilities and grants govern discovery and access, not the reader's build.
For one foreground invocation, attached TUI/Web Config can select a named host
profile's chat/raw mode and token limit. The user reviews the exact registration
and supplies a fresh prompt. `ValidateProfile` checks the selected bytes before
the original run; neither host policy nor subsequent runs change. Backend/device
overrides and artifact transport remain separate.

M1 can use an embedded Client before M2 exists; M2 can serve native clients before M1 exists. Their integration proves the same SDK/MCP operation against an embedded and attached Service, with correct disconnect and owner-shutdown behavior.

Independent hosts sharing a physical device require the original coordinated authority or an explicitly supported disjoint/isolated scope. A service-discovery lock is not a global GPU allocator.

### PS-C — separate task and model authoring, then compose them

**C1: useful task DAG.** Build a bounded acyclic text task using fan-out, joins, registered formatting and terminal-value edges; retain final-stage streaming. Declare bounded handoff/backpressure, context limits, independent sessions and staged commits. Unsupported incremental/media/feedback edges refuse explicitly.

**C2: authored model.** Compose a complete useful model from recognized primitives against an already authorized real source. Preserve that source's actual architecture, parameter roles, positional/mask rules, numerical contract and state. Reusable static regions record the canonical ModelProgram/ForwardPlan. Register through one normal authored-model adapter. Independently validate intended model semantics, then its lowerings.

C1 can use existing models. C2 can run through existing direct/serial tasks. Neither waits for the other, MCP or backend parity.

**Joint exit:** an authored model participates in a useful question→independent analyses→format/join→answer task, with inspectable identities, independent state, bounded resources and correct failure behavior. SDK acceptance can precede MCP; the MCP projection joins when M1 is available.

Broader media, ranked outputs, scans and new primitive semantics are explicit capability increments when required by actual models.

### PS-K — implementation authoring over precise regions

**K1: inspection and chains.** Extend initial provenance to requested/prepared/executed many-to-many coverage, kernel/library artifacts, layouts, transfers, streams/waits, capture boundaries and resource lifetimes. Explain actual bridges and unavailable provider detail. Construct a resident chain with typed input/attribute/parameter/intermediate/output bindings.

**K2: a real multi-operation replacement.** Prepare an alternative covering at least two canonical semantic operations in one supported closed region. Preserve all escaping outputs, finite-precision observations and provisional state effects; recompute physical liveness. Existing trusted artifacts or a finite native transform template are sufficient. No generic compiler is required.

The earlier RMS reduce/apply versus fused RMS example can demonstrate alternate physical lowering of one semantic operation. It alone does not establish multi-operation semantic-region replacement. Use an actual supported residual-add→RMS or another verified multi-operation region for K2, retaining any separately rounded escaping residual.

**Exit:** run the decomposition and replacement through ordinary execution, compare affected outputs/state and complete requests, inspect actual selections, and save/rerun the mapping recipe. K2 closes only when one supported multi-operation replacement executes and passes its declared numerical/state/physical contract. A slower correct replacement can establish capability while remaining unselected; unsupported requests remain explicit refusals. Useful correct primitives remain reusable.

This lane can work on existing model programs. New model-specific mappings depend only on the corresponding PS-C2 definition.

### PS-E — measurements first, bounded selection next

**E1: profiles and recorded comparisons.** Build on native observations and durable records. Start with already available whole-model/region variants. Record arrival, actual cohort geometry, prefill/decode, lengths, cache/state, queue/backpressure and outcomes with provenance. Separate metadata-derived approximations, exact event capture and authorized replay input. Each field declares exact-event, sampled, aggregate-derived or unavailable provenance. Initial comparisons use supported fields; missing detail narrows the study claim rather than gating unrelated comparisons.

Compare declared workloads with bounded candidate/compile/time/memory/storage/concurrency/interference budgets. Include correctness/state, full offered/admitted/refused/failed/cancelled/incomplete counts, latency/goodput, fairness, memory and observer cost. Label open-loop arrival and closed-loop concurrency tests. Record measurement/drain boundaries.

**E2: prepared native policies.** Build a small immutable set of qualified alternatives and guarded native selection. Eligibility uses actual phase/shape/layout/state/target/resources; incoming concurrency is not batch size. Cohort members require compatible original owners and a common permitted variant. Pin allowed policy membership for admitted sessions.

Use foundation activation and coexistence rather than another rollout mechanism. Account retained code/captures/parameters plus peak concurrently live scratch/state. Switch only at qualified boundaries. Pre-submit baseline fallback is distinct from submitted failure/retirement.

**E1 exit:** a rerunnable study, including an honest no-qualified-gain result, with inspectable complete outcomes and budgets.

**E2 exit:** actual guarded native selection and relevant transition/state qualification, an ineligible/capacity case, stable old sessions during new activation, generation conflict and bounded observation. Exercise this on a declared trial route through ordinary execution; a negative E1 result cannot substitute for implemented E2 behavior. No speedup is required to verify the mechanism. Without a qualified gain, keep the existing production policy unchanged. An authorized background optimizer can later rerun the finite loop with hysteresis.

E1 does not wait for PS-K or PS-C. E2 waits for the particular candidates and qualification it selects, not completion of every backend or transform.

### PS-S — qualified continuation

Wrap existing qualified neural checkpoints with required sampler/RNG/input/output/session frontier data. Start with a useful supported single-model task, then add a concrete multi-stage task once its stage/edge semantics exist.

Persist completed outputs, pending edge values/cursors, exact composition and stage sessions within explicit budgets. Restore only compatible source/backend/layout/state contracts through original authority. Never serialize live device handles or claim a recipe equals a resumable session.

**Exit:** stop/restart/continue a supported real task and compare the continuation under its declared contract; exercise incompatible/stale/corrupt checkpoints, emitted-versus-consumed frontiers and interrupted operation reconciliation. Qualified migration is limited to real useful pairs. Other lanes do not wait for universal restore.

### PS-X — actual isolated extension

Start with bounded isolated compilation/artifact intake and a real supported native trial. Keep source, code/interface/compiler/target identities, declared resource limits and correctness qualification.

When a child executes resource-consuming work, implement actual parent-issued admission/envelopes, IPC supervision, completion/retirement and retained unknown-fault authority. A child calling process_shared() cannot create another global arbiter. Process death alone does not reclaim unknown submitted work.

The first honest GPU scope may use a dedicated device or declared maintenance interval. Shared-device support requires its own measured resource/failure guarantees; process isolation is not a promise of GPU fault containment.

**Exit:** an agent supplies a new implementation for a known semantic contract, compiles it within budget, runs a bounded correctness/performance trial, records outcomes and can submit the qualified artifact for ordinary preparation within its advertised isolated provider. Trial qualification does not grant trusted in-process execution: artifact loading, preparation and dispatch retain the isolation boundary; a change in execution trust or live activation requires its explicit authorization/qualification boundary. Test relevant failure/cancellation/unknown-completion paths for the advertised scope. A schema with permanently unsupported execution does not complete this lane.

New mathematical primitives still require real semantic/reference/backend work and, where necessary, a normal build and controlled host replacement. Dynamic arbitrary Rust plugin ABI is not an assumed capability.

## 6. Parallel ownership and change control

There is one persistent L5 main checkout. Use the existing plan owners and declare concrete path/build/device ownership before assigning work. The root coordinator alone updates the shared queue and accepts changes to common contracts.

| Surface | Writer |
| --- | --- |
| Shared SDK/Service/Client, canonical types, engine lifecycle, common schemas and root scheduling | Foundation/integration owner |
| Common physical credit, pool growth/trim and scheduler demand/fairness | Memory/serving integration owner; SDK/schema changes coordinated with foundation owner |
| HIP compilation/implementation/target policy and HIP-specific model adapters | ROCm lane |
| CUDA compilation/implementation/target policy and CUDA-specific model adapters | CUDA lane |
| MCP protocol/transport and native attachment modules | PS-M owner; coordinate separate native-wire and MCP subpaths |
| Task orchestration vs model definitions | PS-C sublane owners with distinct files |
| Common mapping/provenance and native transforms | PS-K owner; backend-specific kernels delegated to that backend owner |
| Profiling/experiment orchestration and policy tooling | PS-E owner; scheduler contract changes return to integration owner |
| Checkpoint envelope/restore vs worker IPC/isolation | PS-S and PS-X owners on distinct paths |

No concurrent edits to a shared ForwardPlan/provider/model traversal file. A lane needing a common change proposes the smallest concrete contract delta; the integration owner implements/reviews it once with affected consumers. This serializes that change, not every unrelated lane. Prefer additive capability/implementation support; incompatible semantic changes require an explicit version/migration decision.

ROCm and CUDA may proceed simultaneously after foundation exit. Each retains its own correctness-before-performance requirements, optimized comparison conditions and actual target scope. A ROCm failure does not imply a CUDA hold, and missing MCP transport does not block native SDK benchmarks.

Coordinate canonical build output, memory and devices. Different code lanes do not confer exclusive hardware. Run competing measurements separately on the same physical resource; include deliberate shared-load interference only in a declared experiment. Preserve L5 source authoring and existing X2/A1 execution-only rules.

Initially assign available lanes to ROCm, CUDA and MCP as capacity permits. Composition, observations, continuation and isolation can begin independently when an owner/resource slot is available. This is scheduling capacity, not a dependency on earlier lane completion.

## 7. Acceptance and stopping rules

Each phase/lane closes on useful end-to-end behavior. Follow [validation without process overhead](API_AND_PROTOCOLS.md#8-validation-without-process-overhead): fold API/protocol concerns into the existing coherent scenarios. Reuse qualification support, approved sources and unchanged-path evidence. Test actual changed numerical/source/state/lifetime behavior and concrete failure risks, with the assembled gate according to AGENTS.md. No separate gate, fixture matrix, receipt/archive or performance benchmark per helper, method, type or schema.

- Foundation acceptance enables parallel work immediately.
- Native SDK acceptance does not wait for MCP or UI projection. Later joint tests verify their equivalence.
- Correctness and physical ownership failures block the affected capability. Shared-authority failures block all affected consumers until fixed.
- Performance tooling can be accepted when it measures and rejects a losing candidate correctly. No architecture phase promises a speedup.
- A new backend/kernel/model is advertised only for its actually qualified scope.
- Missing optional capability is an explicit result, not a silent fallback or a claimed pass.
- Preserve accepted evidence for unchanged paths; run the complete gate on the assembled batch, not after every small edit.
- Report failed/interrupted/unavailable scopes separately. No implementation, builds or benchmarks are performed by this planning change.

UI changes grow with each capability through shared data: ordinary model run/serve stays simple; advanced pipeline, mapping, study and raw-detail views are opt-in. The user separately approved the README tagline, architecture narrative, SDK previews, release-binary command examples and native interface snapshots. Runtime capability acceptance remains in the phases above.

## 8. Current source risks addressed by the foundations

These are observed reasons for the phase boundaries, not a new execution audit. Re-read the accepted UX-11D source before implementation.

| Observed source | Consequence |
| --- | --- |
| crates/zerogravity-cli/src/control_host/actions.rs: frontend-specific reap/poll paths | Service needs autonomous management supervision |
| crates/zerogravity-cli/src/control_host/work.rs: MAX_DISPLAY_BYTES = 64 KiB | Preserve the original result stream; display buffers are projections |
| crates/zerogravity-cli/src/output/operational.rs: process-global log singleton | Embedding needs service-owned event/sink lifecycle |
| crates/zerogravity-engine/src/runtime.rs: configure_text_with admits only Empty | Sequential live loading requires an actual bounded insertion transaction |
| crates/zerogravity-engine/src/pipeline.rs: future stages may disappear before their boundary | Pin full admitted composition before live route changes |
| Original source/preparation/StateRoot/ResourceArbiter owners | Wrappers and schemas cannot replace original execution rights |

Repository root for those references: /home/pvl/spaces/abird/src/zerogravity.

## References

- [API and protocol contracts](API_AND_PROTOCOLS.md)
- [Service design and simple SDK](README.md)
- [Task/model composition and adaptive execution](COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
- [Live implementation checklist](TODO.md)
- [Cross-plan delivery order](../FULL_IMPLEMENTATION_PLAN.md)
- [Structure and naming](../pipeline-composition/STRUCTURE_AND_NAMING.md)
- [Existing regions and profiles](../pipeline-composition/REGIONS_AND_PROFILES.md)
- [Owning composition work](../pipeline-composition/TODO.md)
- [Owning backend optimization work](../cpu-gpu-optimization/TODO.md)
- [Owning serving work](../serving-and-speculation/TODO.md)
- [Numerical correctness policy](../numerics-and-context/CORRECTNESS_POLICY.md)
