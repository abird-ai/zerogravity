Author: Project owner
Co-authors: GPT-6 Astra Pro; GPT-6.1 Sol (native SDK, composition and protocol review)
Owner: @pvl
Status: PS-F1/F2/F3 common foundation accepted on qualified native CPU host-text, serial-task, authenticated CPU-region and committed-checkpoint scope; backend, transport and capability lanes are independent
Decision: 28 November 2026 (Asia/Singapore)

# Programmable stack — API and protocol contracts

## 1. Scope and implementation order

This is the authoritative target API/protocol reference for the [foundation phases](IMPLEMENTATION_PHASES.md). The [service design](README.md) explains ownership; [composition](COMPOSITION_AND_ADAPTIVE_EXECUTION.md) explains mathematical/task semantics. Keep contracts here and completion in [TODO.md](TODO.md). Once implemented, exported Rust types, adapter schemas and their documented behavior become the authority; update these examples with the implementation.

Current implementation notes and explicitly marked SDK examples describe the initial Rust surfaces; remaining names, examples and delivery tables below are target contracts. They describe useful operations and invariants, not a requirement for a crate, trait, registry or test suite per row. Convenience builders and adapters use the same checked operations.

**Current implementation boundary:** `zerogravity::{service, client, loading, operational}` implements embedded Service/Client, autonomous serialized management, bounded retained outcomes, native discovery/settings/profile operations, explicit pull/preview, cold fit/preparation/load, exact model references, complete run/stream/start results, cache maintenance, serving and joined shutdown. Async and blocking views consume original receipts. TUI/Web Actions submit the same typed operations, propagate cancellation and publish terminal presentation independently of UI polling. Their inference adapter drains the original terminal result. Operational history and explicit sinks belong to Service; process environment, terminal setup and destination selection stay in the executable.

Ordinary CLI run/serve and command orchestration use joined Service scopes. CPU run adopts its original plan through `Client::load_routes(ModelLoadRequest::CpuPlanned(plan))`; source-bound GPU run and ordinary serving use their existing native load/listener/receipt operations. The executable owns signal registration, input and output; cancellation drains the original terminal receipt and command cleanup joins Service on success, error and unwind. PS-F1 is accepted on the assembled lifecycle and repository checks. PS-F2 authoring, restricted adapters, resource/control observation and bounded durability are accepted on the supported native scope described below. Existing advanced Runtime APIs remain valid. Pull preserves original recipe, cache and payload-hold restrictions; not every catalog selector is acquirable. AcquiredSource loading currently supports the default cache context; custom-cache callers use explicit native load requests. Compatible host-text additions and complete admitted composition now use the original runtime, as described below. Guarded serial-task activation and durable publication now reuse those owners; their accepted scope is recorded below. The [live TODO](TODO.md) owns qualification and completion.

### Current serial-task authoring surface

`authoring::TaskDefinition` contains the original `pipelines::Config`, a selected
pipeline name and exact `TaskBinding` model references. The supported capability
is `loaded_serial_language`: original structural validation, serial language
stages and existing registrations. Definitions cannot embed mutable source,
sidecar, snapshot or native-artifact paths. A recipe is not a model owner.

```rust
let drafts = zg.drafts();
let draft = drafts.create(definition)?;
let draft = drafts.edit(draft, edits)?; // Vec<TaskEdit>; exact prior version
let revision = drafts.freeze(draft)?;
let task = zg.prepare_task(revision).await?;
let answer = task.run("Review this text.").max_tokens(64).await?;
let reference = task.reference();
let recovered = zg.task(reference)?; // original retained preparation
```

`derive(revision)` creates an independent draft. Invalid edit batches do not
publish partial changes; stale versions and foreign Service references refuse.
`tasks()` lists bounded retained preparation snapshots, including after an
operation outcome expires. `forget_task(reference)` removes future lookup;
existing native handles and admitted receipts keep their original plan. No lookup
silently prepares another plan. Shutdown releases Service retention before
original owner cleanup.

`ServiceBuilder::authoring_limits(AuthoringLimits)` applies the same count/known-byte
limits separately to the authoring collection and prepared-task collection
(default 64 records / 4 MiB each). Authoring bytes mean serialized recipe/control
size, not allocator-exact RSS. Prepared control bytes cover known snapshots;
original native plan/resource charges remain in their existing owners.

`zg.restricted(client::adapter::Grants)` creates an owned adapter-facing view.
Version-1 `Query`/`Command` enums and typed results use the same native methods,
with observation, authoring, preparation, activation, run, domain-management,
online-source and private-detail grants fixed by the trusted embedder. Full recipe inspection needs private-detail access; safe
preparation facts and errors do not. These grants are service-wide, not tenant
identity isolation. The view exposes no native Client/runtime or execution handle.
An ordinary preparation command returns an accepted OperationId; dropping its wait
does not cancel preparation. Explicit keyed CPU preparation returns durable attempt
facts, as described below. Operation queries cover task preparation, supported
mapping preparation, binding activation/deactivation, supported management and
background runs. Observation/cancellation requires the grant matching the
original operation kind; inference text additionally requires private-detail access.

Capabilities report actual limits and keep the general command surface
`Ephemeral` with `command_deduplication: false`. Drafts, revisions, live preparations
and ordinary managed outcomes remain process-local; callers discard those references
across host restarts. Explicit recipe saves, keyed CPU preparation and keyed task activation/deactivation
advertise their own durable capabilities; retained records do not recreate live references.
The SDK-hosted MCP transports, bounded adapter inference, explicit acquisition
preview/pull, authorized resource reads and bounded control-ring invalidations are
implemented on the supported native scope described in §7. HTTP hosting is private
preconfigured loopback only. Public OAuth/remote TLS, native attachment, broader
unsupported program/resource commands and durable physical command/epoch
reconciliation remain later work.

Task results contain the exact TaskReference and final model registration.
Usage is explicitly `UsageScope::FinalStage`; request_id identifies the original
initial-stage submission. This does not claim aggregate pipeline accounting.
Preparation and new-run checks reject stale registrations. Once admitted, the
original stream retains all stages independently of later public alias retirement;
each stage still admits its own compute/storage when reached.

### Current model/mapping and partial execution surfaces

`model_drafts().import(ModelProgram<VerifiedTensorSource>)` retains an original
typed source/plan owner. Import is trusted native Rust only: it performs no
source loading, graph reconstruction or mathematical certification. The family
recorder and physical provider keep their original validation responsibilities.
Model drafts support exact-version replacement, validation, freeze, derive and
removal. Broader primitive/model edits are PS-C2 work.

`MappingDefinition { model, nodes, selected }` records an exact model revision,
closed node range and original SelectedMode. `mapping_drafts()` exposes create,
bounded atomic replacement edits, validate/freeze/derive, revision inspection,
list and removal. Frozen mappings retain their original program after removal
of the model's authoring record. Unsupported preparation refuses; validation
alone does not establish provider eligibility.

Implemented native sequence, with an already authenticated family recording:

```rust
let models = zg.model_drafts();
let draft = models.import(forward.model_program()?)?;
let model = models.freeze(draft)?;

let mappings = zg.mapping_drafts();
let draft = mappings.create(MappingDefinition {
    model,
    nodes: input_rms_nodes, // inspected closed region in this exact recording
    selected: SelectedMode {
        provider: ProviderKind::Cpu,
        mode: ExecutionMode::Native,
    },
})?;
let mapping = mappings.freeze(draft)?;
let region = zg.prepare_mapping(mapping).await?;
let physical = region.inspect()?;
let output = region.execute(bound_call, dense_bf16_as_f32)?;
```

`prepare_mapping` uses the existing supervised management operation and engine
verification: source issuer, original Arc plan, exact region and selected
provider must agree. The initial provider is one stateless RMS node with the
CPU BF16 numerical contract, OnePlus BF16/F32 gamma and exact epsilon.
Widths follow the existing primitive (256/1024/2048/5120); active rows follow
the original plan and admitted bounds. Inputs/outputs are dense BF16 values
widened to F32. Stateful, invocation-dependent, captured, residual or unsupported
operators refuse. This is partial diagnostic execution, not a complete model
or activatable route.

`RegionHandle::execute` takes the original BoundTextCall and borrowed input.
It reserves original source-owned output/scratch before numerical allocation,
uses the existing RMS implementation, and transfers its original output vector.
Scratch retires on completion; the returned CpuRmsOutput retains output charge.
Direct region execution is synchronous and caller-owned. Service shutdown closes
admission and releases its retention; already-started native calls and outputs
retain their original owners through completion/drop.
`host_buffer_bytes(rows)` reports active bounds; RegionSnapshot reports maximum
host bounds separately from zero device-workspace requirements.

`regions()`, `region(reference)` and `forget_region(reference)` list/recover/release
the exact retained preparation, independently of operation-result retention.
Existing native handles preserve their owner after forget; Service closure
refuses subsequent execution. Model/mapping/preparation records share the
authoring collection's count and known control-byte limits. Original source
backing and opaque plan/executable allocations retain their own authority;
this limit is not serialized weight size or allocator-exact RSS. Shutdown closes
and clears that collection; owner destruction stays outside its mutex.

Restricted adapters expose model/mapping lifecycle, bounded revision/region
inventories, managed preparation and safe metadata under existing grants.
They cannot import a program, replace its mathematics or submit raw tensor
execution. Native source identity is not deserialized into a capability:
adapter ProgramView contains scoped references and scalar geometry only.
Live model/mapping records are Service-scoped; explicit durable identity recipes
below restore through fresh authenticated native programs. Raw artifact execution
remains separate work.

### Original program and boundary inspection

`client::inspection` owns shared read-only result types for native callers and
adapters. Pages refer to exact immutable revisions and original node/value/state
indices; they cannot construct a program, source owner or execution permit.

```rust
use zerogravity::client::inspection::ProgramQuery;

let page = zg.model_drafts().inspect(model, ProgramQuery::default())?;
// Select original node indices from page.nodes; continue with page.next_after.
let boundary = zg.model_drafts().inspect_region(
    model, selected_nodes, ProgramQuery::default(),
)?;
let retained = zg.mapping_drafts().inspect(mapping, ProgramQuery::default())?;
```

Node pages preserve ordered input/output values, shapes, precision and state
versions/effects. Original source templates expose their existing operator kind,
geometry, exact numerical contract, ordered matrix/parameter metadata and
invocation dependencies. Other operation kinds expose topology and explicitly
unavailable detailed metadata. Metadata names are original logical keys;
inspection reads no learned values, prompt/token payloads, files or device data.
Source issuer capabilities are never serialized or reconstructed.

Region inspection reuses canonical ClosedRegion derivation, including its
output-policy and state/effect checks. Port pages use one stable order: inputs,
outputs, state inputs, state outputs, then producer observations. Counts, node
range, numerical profile, invocation dependencies and maximum rows accompany
all pages. A mapping page identifies both its exact mapping revision and the
original model revision; it remains available after model-record deletion.
Producer observations describe logical sites, not enabled capture or retained
values. Preparation still independently establishes provider eligibility.

`ProgramQuery { after, limit }` accepts 1..=64 entries. `after` is the previous
original node or flattened-port index and must be reused with the same revision,
range and query kind. Node pages may end early at the metadata budget; an
oversized single node refuses without truncating its semantics. Returned
metadata is bounded to 256 KiB before the adapter envelope, with explicit
per-node port/operand/name/rank bounds advertised by capabilities. This is a
response bound: canonical region validation still scans/allocates metadata
proportional to its original plan. No prepared executable or inspection cache
is created. Registry locking only snapshots the original Arc owner; projection
and final owner release occur outside the lock.

Owned `Query::ModelNodes`, `ModelRegion` and `MappingRegion` call these same SDK
methods. They require existing `observe` and `private_details` grants before
resolution or limit checks, matching full task-recipe inspection. Scalar
model/mapping summaries retain their observation-only grant. These in-process
contracts prepare the MCP layer; transport implementation remains PS-M.

### Current resource and observation surfaces

`Client::resources().inspect(ResourceQuery)` returns current Service scheduler
limits/queue/counters and a bounded page from the original process resource
ledger. `ResourceQuery::MAX_PAGE` is 64; `after` selects the following domain
rows. The ledger reports page continuation, omitted rows, original per-class
bytes, reservation/fence counts and the same-lock host constraint. Owner/model
labels are excluded. Host backing and scheduler host scopes overlap the ledger;
they are not additional pools or OS free-memory samples. Each page is a fresh
sample; paging does not freeze the inventory across concurrent changes.

The response records explicit accounting scopes, optional Unix-millisecond
sample start and monotonic nanoseconds spent collecting components. Scheduler
and ledger are sampled separately. Missing scheduler facts remain absent.
`ResourceCounters` reuses the original native counters: attempted/completed count
work steps, not requests; provider counters retain their actual coverage rather
than implying complete hardware measurements. Existing Runtime limits are
immutable configuration, not a fabricated live policy generation.

`Client::observations()` exposes owned cursors over the original 64-event control
ring. Register before inspection, then consume invalidations:

```rust
let cursor = zg.observations().start()?;
let resources = zg.resources().inspect(ResourceQuery::default())?;
let page = zg.observations().page(cursor, 64)?;
// Resnapshot affected views when page.missed != 0; continue with page.next.
```

Pages preserve original event sequence/time and safe typed facts. Management
completion includes its OperationId and kind after the terminal result has been
retained. Outcomes remain queryable independently of notification loss. An event
may already be reflected in an observation; this is not an atomic snapshot or a
complete history of direct SDK/HTTP/device activity. Refresh resource samples
independently: the ring does not announce every allocation or counter change.
Foreign/future cursors,
invalid limits and sequence exhaustion refuse explicitly. Cursors are scoped
to the current Service and process lifetime; discard them after host restart.

Restricted adapters expose ResourceInspection, ObservationStart and Observations
under the current observe grant. Owned results retain serialization and decoding
support; diagnostics/causes, prompts, response text and resource-owner labels
are not projected. Capabilities advertise resource Inspect and bounded control
invalidations only. General estimates, live policy updates, cache maintenance,
raw capture and complete execution subscriptions remain separate work.

### Current durable recipe surface

`authoring::TaskRecipe` stores the original Config and selected pipeline, with
model slots taken from the existing graph. `TaskDefinition::recipe()` produces
portable authoring data; `recipe.bind(current_bindings)` constructs a fresh
TaskDefinition for normal validation/preparation. It carries no live registration,
model owner, source-access grant or device permit.

Opt in with `ServiceBuilder::recipe_store(path, RecipeStoreLimits)`. The absolute
file path must have an existing parent directory. The current implementation
requires Unix file/directory synchronization; defaults are 64 command records and
4 MiB of serialized store data. Ordinary embedding creates no store implicitly.
These methods perform explicit synchronous cold filesystem I/O.

```rust
let saved = zg.recipes().save("review-v1", definition.recipe())?;
// After reopening the same configured store:
let recipe = zg.recipes().get(saved)?;
let draft = zg.drafts().create(recipe.bind(current_bindings))?;
let revision = zg.drafts().freeze(draft)?;
let task = zg.prepare_task(revision).await?;
```

One transaction publishes the submitted recipe, command key and immutable
RecipeRef. Same key/intent returns the original reference, including after
reopen; different intent conflicts. File and parent synchronization precede
success. Unknown publication preserves its native cause and requires lookup or
retry with the original key. Existing handles refuse a disappeared/replaced
store; corrupt/incompatible/oversized state is never replaced with empty state.

`recipes().lookup(key)` recovers a command result and `list()` returns bounded
references. `recipes_in(scope)` and `restricted_scoped(grants, scope)` let a trusted
host choose the command namespace; namespaces do not isolate recipe visibility
or grant authority. Keys are never automatically evicted or reused. Capacity
refuses new saves; retiring the store ends that deduplication horizon.

Original model/mapping recipes use this same store on cache-enabled Linux builds.
ModelRecipe contains authenticated index/bundle digests and source extent, the
family's declared semantic revision and a versioned fingerprint of the exact
original recording. MappingRecipe adds the original node range and SelectedMode;
it embeds model identity rather than an expired live reference.

```rust
let saved_model = zg.recipes().save_model("model-v1", model)?;
let saved_mapping = zg.recipes().save_mapping("rms-v1", mapping)?;

// Reopen the same store; authenticate a fresh source and build its native plan.
let recipe = zg.recipes().get_model(saved_model)?;
let draft = zg.model_drafts().restore(&recipe, fresh_forward.model_program()?)?;
let model = zg.model_drafts().freeze(draft)?;
let recipe = zg.recipes().get_mapping(saved_mapping)?;
let draft = zg.mapping_drafts().restore(&recipe, model)?;
let mapping = zg.mapping_drafts().freeze(draft)?;
let region = zg.prepare_mapping(mapping).await?;
```

Capture and restore use the original source owner and bounded inspection projection.
Fingerprint v1 includes all supported operator/operand/topology, shape, precision,
numerical, state and geometry facts, with source IDs normalized only after native
binding checks. Its metadata encoding is a persistence contract; inspection schema
changes must preserve that encoding or add explicit version compatibility. Missing
stable revisions, incomplete projections, invocation plans, unrepresented constants
and special contracts refuse. This does not serialize ForwardPlan or reconstruct a
family from arbitrary JSON. CPU Qwen original templates are the exercised consumer.

Model/mapping command intent is the exact submitted RevisionRef. Replay checks
scope, key, kind and that original reference before resolving any live record,
including after deletion/restart. A fresh revision under the old key conflicts.
Service reference namespaces use nonzero OS-random 53-bit IDs, exactly representable
by JSON clients, instead of a counter that restarts at one. This removes deterministic
restart reuse; it is reference isolation, never authorization or physical retirement
proof. Restore checks compatibility before publishing an authoring record;
ordinary closed-region and provider admission still apply.

Version 3 retains tagged Task/Model/Mapping entries and preparation attempts. Legacy
v1/v2 stores open and replay without rewriting; a successful mutation migrates them,
preserving store identity, references and keys. All kinds share count/byte limits,
one command-key namespace and the publication transaction. Unsupported kinds fail
closed; builds without CPU preparation can read an empty preparation journal.
`get_record(reference)` returns StoredRecipe for kind discovery; existing task
`get` and typed `get_model/get_mapping` refuse wrong-kind references.

Adapters expose SaveTaskRecipe/SaveModelRecipe/SaveMappingRecipe, SavedRecipes,
SavedRecord, typed SavedRecipe/SavedModelRecipe/SavedMappingRecipe and SavedCommand.
Save and replay require the current author grant; contents require observation plus
private-detail grants. Configured-store capabilities list supported save commands and, on CPU/cache/Linux,
PrepareMapping as durable; the general command surface remains Ephemeral. Wire adapters cannot
construct source authority, restore a native program or submit raw tensor execution.

Recipe recovery remains separate from execution recovery. Preparing a recovered
recipe authenticates/binds current owners through the existing native path;
it does not resume old sessions or prove that prior physical work retired.

### Current durable CPU preparation surface

On CPU/cache/Linux, the configured recipe store also retains explicit keyed mapping
preparations. Ordinary `prepare_mapping` stays ephemeral and uses the same native
preparation helper. The durable call returns a snapshot of acceptance/current state,
not a completed RegionHandle:

```rust
let accepted = zg.prepare_mapping_keyed("rms-prepare-v1", mapping)?;
let current = zg.preparation(accepted.reference)?;
let replay = zg.prepare_mapping_keyed("rms-prepare-v1", mapping)?;
// accepted.reference == replay.reference, regardless of later live-record deletion.

// After reopening the same store:
let history = zg.preparation_command("rms-prepare-v1")?;
let attempts = zg.preparations()?; // bounded, acceptance order
// current_region is present only while the original preparation is retained.
// A fresh imported/restored mapping needs a new key to start another attempt.
```

`PreparationRef { store_id, id }` names one attempt; no separate attempt hierarchy.
`PreparationSnapshot` contains its reference, `PreparationStatus`, and optional
`current_operation/current_region`. Status is Accepted, Started, Succeeded with
the original RegionSnapshot, Failed with a safe failure class, Interrupted, or
CompletionUnknown. Historical success retains its original references as facts;
only the optional current fields identify objects still available in this Service.
Queries/listing never prepare, restore a native owner or replay an effect.

Acceptance compares scope/key/kind/exact submitted RevisionRef before live lookup
or management admission. New attempts capture the resolved MappingRecipe and pin
the original native region/source owner, reserve the existing management slot and
OperationId, then sync the accepted record before enqueue. A worker must atomically
sync Accepted → Started before native preparation. Terminal publication precedes
reporting successful completion; a failed terminal write leaves durable completion
unknown. Native failure remains available through its original operation even when
journal publication also fails. One key never dispatches a second attempt.

`reconcile_preparation(reference)` atomically changes only Accepted → Interrupted;
the same store lock prevents that attempt's worker from subsequently starting.
Started attempts cannot be declared retired by another Service. Without an active
original operation, they project CompletionUnknown until their original owner
records a terminal. A different Service ID, process death or elapsed time grants
no ResourceArbiter credit. Reconciliation does not cancel already-started work;
the ordinary operation cancellation surface remains distinct.

Recipes and attempts share the existing default 64 records / 4 MiB store. Each
pending attempt reserves 4 KiB for bounded terminal publication; all writers retain
that headroom. Reopening under a lower byte limit permits inspection when saved
bytes fit; mutations must also fit pending terminal headroom. Terminal facts are
immutable, keys never auto-evict, and exact replay
remains valid after live-record deletion or operation expiry. Inventory spans the
configured store; command namespaces do not create tenant isolation. Only private
recipe APIs expose recipe contents. No index, extra journal or background poller
is introduced; explicit cold operations perform synchronous filesystem I/O.

Adapter `PrepareMappingKeyed` and `ReconcilePreparation` require the current
prepare grant, including replay. `Preparation`, `PreparationCommand` and
`Preparations` queries require observe and return the same safe snapshots.
This initial consumer prepares the original CPU RMS region without device
submission or neural-state publication. Success does not retire its source or
prepared owner. Region execution, GPU domain recovery and resumable neural state
retain their separate lifetimes and capability requirements.

### Current committed CPU checkpoint inspection

With `cpu + model-qwen35 + state-checkpoint`, the existing production GGUF CPU v2
codec exposes `CommittedCheckpointCompatibility` and
`CommittedCheckpointMetadata`. Compatibility includes codec version, the original
numerical profile and actual source/geometry/numerical/state-layout identity.
Metadata adds committed position, numerical-state bytes, layer count and serialized
body/file lengths. Numerical bytes are not an admission budget or allocator RSS.

```rust
// Existing native session and already-held GGUF source; explicit local persistence.
session.save_committed_checkpoint(&path, &host)?;

let checkpoints = zg.checkpoints();
let saved = checkpoints.import_cpu(&source, &path, &host)?;
let facts = checkpoints.get(saved.reference)?;
let available = checkpoints.list()?;

let compatible = checkpoints.compatible_cpu(saved.reference, &fresh_source)?;
// The existing native restore remains the authority for actual state publication.
receiving.restore_committed_checkpoint(&path, &host)?;
checkpoints.forget(saved.reference)?;
```

Native import uses the original codec and held model. It checks version, source
identity, frontier/geometry bounds, exact serialized extent, declared layer count
and state bytes, then streams complete SHA256 verification through the existing
bounded file reader. Original host admission covers fixed scratch; inspection
creates no neural arrays, session root, device state or restore permit. The
checksum detects corruption; it is not authentication against a file writer.

`CheckpointRef { service_id, id }` names one immutable observation in the existing
authoring collection, sharing its count/known-byte limits. `CheckpointSnapshot`
contains that reference and metadata only. It retains no path, descriptor, source
owner, token history or tensor payload. Lookup/list do no filesystem I/O; explicit
forget and Service shutdown expire lookup. Observations are process-local and
can be imported again from an explicitly authorized file after restart.

A snapshot may outlive changes to its file. `compatible_cpu` compares its observed
contract with an actual held native source's contract; it does not establish that
current file contents can restore. Inspection intentionally leaves state-domain,
finite-value and numerical-fingerprint validation to original restore. Restore
independently reads current bytes, validates the complete candidate, admits its
retained storage and publishes through the original SessionAuthority. Failure
leaves the receiving committed root unchanged.

Restricted `Checkpoint { reference }` and `Checkpoints {}` queries require
observe plus private-details grants before resolution; their owned results reuse
the same metadata types. `checkpoint_inspection` advertises exactly the compiled
codec intersection. The adapter cannot ingest a path, source, metadata assertion
or restore permit. Trusted native import establishes observations first; later
transport/capability work supplies additional authorized source operations.

This is the existing committed numerical-state scope. It restores neither sampler
nor conversation history, grants no prefix-cache identity and cannot resume a whole
task/pipeline. Other families, GPU codecs and broader continuation remain explicit
capability increments.

### Existing extension boundaries

Reuse the original semantic/source/provider libraries. These boundaries describe
recognized contracts; they do not make every described operation executable.

| Boundary | Existing authority and extension rule |
| --- | --- |
| Recognized semantics | SourceOperatorKind and authoritative ForwardPlan carry actual ports, numerical/source/state contracts. A new semantic primitive requires ordinary semantic/reference/backend work; an enum variant alone promises no provider. |
| Artifacts and source | Artifact/ArtifactFormat readers and VerifiedTensorSource retain existing codecs and authenticated ownership. ProgramSource::same_issuer and RegionSource distinguish original authority from matching content descriptors. |
| Provider preparation | RegionExecutionProvider and PreparedExecutable retain original source/program, exact selection and physical/lifetime contracts. Engine preparation verifies issuer, plan, scope and selection; unsupported regions refuse. |
| Selection and external code | SelectedMode describes the selected physical mode, not Ready or qualification. A compiled variant does not imply an installed SDK or executable. Arbitrary artifact loading, ABI and isolation arrive with a real PS-X consumer, not an arbitrary Rust hotpatch ABI. |

### Delivery scope

| Delivery | Public contract available at that exit |
| --- | --- |
| F1 | Embedded Service/Client; source discovery/configuration, explicit pull, initial atomic load, run/stream/serve, inspect, complete results and joined shutdown. |
| F2 | Owned adapter commands/results, native grants/capabilities/errors, supported task/model/mapping authoring, original inspection, CPU regions, durable recipes/keyed CPU preparation, bounded resource/control observation, prepared-region host advisories and committed CPU checkpoint inspection. Live policy and unsupported elasticity/tier actions retain their later consumers. |
| F3 | Sequential registration, generation-checked activation, full admitted composition retention and resource-safe coexistence/retirement. Exact references are required wherever F1/F2 already use their corresponding objects. |
| M1 / M2 | Optional SDK-hosted MCP / native attachment, respectively. Either can ship first over the foundation contracts. |
| C / K / E / S / X | Broader task/model authoring; execution transforms; profiles/studies/policies; continuation; isolated extensions. Each adds supported payloads/implementations to existing operations. |

The foundation exit does not require full MCP, transport attachment, arbitrary graphs/kernels, universal checkpoint restore or backend performance parity.

## 2. Rust design and library reuse

Prefer efficient native Rust with simple ownership. A clean high-performance design wins when it stays intuitive; otherwise keep the design simple and optimize measured hot areas.

- Reuse and reexport existing semantic, source, state, provider, resource, receipt and artifact types. Extract genuinely shared behavior into its lowest appropriate existing library. Do not copy an implementation into Service, CLI, MCP and a backend.
- Use concrete types, ordinary enums, slices, moved/borrowed values, associated types and static dispatch where useful. Share immutable owners where actual lifetimes require it. Do not add a trait per helper, pervasive generics, unsafe shortcuts or compulsory allocations to pursue theoretical zero cost.
- Keep existing dynamic boundaries where heterogeneous providers, tasks or direct/attached clients need them. Choose the client transport at a management/request boundary; do not propagate transport dispatch into token/tensor arithmetic.
- Embedded calls do not serialize or use localhost HTTP. Borrowed advanced native APIs remain valid. Owned DTOs are for queued/retained data and process boundaries; they do not require every native type to implement Serialize/Deserialize.
- Resolve selectors, schemas, permissions, source identities, mapping, compilation and verbose diagnostics before execution. Prepared code uses original bound owners and compact native choices. No new graph interpreter, token scheduler, allocator or plugin registry.
- Keep defaults inexpensive. Reuse current counters; detailed traces/captures are explicit and budgeted. Move original terminal output into results where possible instead of collecting another full copy from deltas.
- Share implementation before sharing abstractions. Add a crate, generic extension interface, specialized kernel or caching layer when a real consumer or measured bottleneck justifies it.

### Existing homes

| Responsibility | Reuse / extend |
| --- | --- |
| Public application lifecycle and convenience API | Small modules in the existing zerogravity facade; existing Runtime and ControlPlane underneath |
| Discovery/configuration/acquisition | `discovery`, `configuration::ConfigFile`, original HubPull/PreparedHubPull and artifact publication |
| Model mathematics and source bindings | Model-owned adapters; core ModelProgram/ForwardPlan and RegionExecutionProvider |
| Physical preparation | Engine prepare/ExecutableBundle, original source issuer, selected provider, state/resource/retirement owners |
| Task execution | Existing task/pipeline driver and scheduler; extend supported coordination there |
| Resource policy and cache control | Original ResourceArbiter, resident/page pools, fair worker, state cache, checkpoint/storage and configuration owners; one resources() facade |
| Waiting and results | Original charged event receiver/receipt and worker completion; blocking and async views of the same submission |
| Native HTTP transport | Existing hyper/tokio/serde/bytes ecosystem; optional facade transport handlers |
| MCP | Optional official rmcp dependency and a small typed projection over Client |

The serving crate already depends on engine and the facade depends on serving. Native Service handlers must not introduce a serving → facade cycle. Share neutral transport helpers only when both consumers need them; keep OpenAI protocol behavior in its existing owner. The CLI-private browser parser remains a restricted presentation adapter.

## 3. Public SDK

### 3.1 Ownership and ordinary use

**Current native API:** use an already acquired supported local source with its required sidecars. Serving requires the optional `serve` feature; neither load nor embedding acquires missing bytes.

```rust
use zerogravity::Service;

let service = Service::embedded().await?;
let zg = service.client();

let model = zg.load(std::path::Path::new("/already-acquired/model.gguf")).await?;
let answer = model.run("Explain speculative decoding.").max_tokens(64).await?;
println!("{}", answer.text());

let listener = zg.serve(&model).await?;
println!("{}", listener.local_addr());
service.shutdown().await?;
```

Examples omit application error-path cleanup; production callers join owner shutdown on success and error. Service is the non-cloneable owner of one Runtime. Client is a cheap cloneable view. Embedding opens no listener/UI or process-global hooks implicitly. Dropping Service requests supervised cleanup; explicit shutdown joins and reports its result. Dropping a ListenerHandle view leaves its Service-owned listener running.

Pull/load/run builders are cold until awaited or started and use ordinary Future/IntoFuture behavior without boxed futures per token. Awaiting pull/load/run returns the completed typed result. Pull/load `.start()` returns a management result observer; dropping it does not cancel supervised work. Accepted operations have a scoped `OperationId` and retain a typed outcome through `zg.operations().get/list/cancel`. Immediate admission refusals have no operation ID. `.start().await` on a run returns a foreground `RunHandle` collected by the service driver. Starting or awaiting the same consumed builder cannot submit twice. Blocking methods use the same operations and original receiver waits without a per-call async runtime. Started runs share one bounded wake-driven collector thread per Service; ordinary await/stream modes still consume their original receipt directly.

The following table describes the target SDK. The implementation boundary above identifies the current subset.

| Surface | Input | Result and semantics |
| --- | --- | --- |
| `Service::embedded()` / builder | Existing effective config, limits and optional sinks | Application owner; `client()` creates a direct view; `shutdown().await` joins owned work and reports cleanup failures. |
| `Client::connect(endpoint)` / `connect_local()` | Explicit selected endpoint and credentials | Attached view after identity/version checks; M2. Auto embed belongs to process bootstrap, never connect(). |
| `zg.sources(target).list/browse/repository(...)` | Existing named discovery source, query/page/cursor, online policy or locator | Existing source/Page/Repository observations with source context and exact continuation limits. Browse does not pull or load. |
| `zg.sources(target).replace(...)`, `zg.settings(target).update(...)` | Typed change plus observed configuration revision | Original optimistic atomic publication or stale conflict; restricted adapters enforce local-root grants. Removing a source does not delete acquired data or loaded owners. |
| `zg.pull(selector)` | Existing selector, revision/file/quant/filter selection and transfer limits | `AcquiredSource`: exact resolved artifact/source identity plus original acquisition/publication receipt. This is distinct from named `discovery::Source`. |
| `zg.load(input)` | AcquiredSource, local path or existing cache/catalog selector; execution/load options | `ModelHandle` with exact registration, source and requested/effective preparation. Missing bytes require explicit acquisition policy. |
| `model.run(input)` | Exact admitted target, supported typed input and bounded run controls | Completed `RunResult`; `.stream()` or `.start()` select alternate consumption modes below. |
| `zg.capabilities()`, `model.inspect/program()` | Optional exact subject/filter | Actual supported operations/constraints and semantic/prepared observations; unavailable detail is explicit. |
| `zg.unload(model.reference())` | Exact registration | Logical unpublication plus actual retirement status; dropping a ModelHandle does not unload it. |
| `zg.serve(&model)` | Exact exposed registration/route set, bind/auth/ingress options | Service-owned `ListenerHandle`, actual address and exposed scope. Explicit stop checks its generation. |
| `zg.operations().get/list/cancel(...)` | Operation identity, bounded page/query or cancellation intent | Retained status/result or explicit expiry. A dropped observer does not cancel service-owned work. |

Keep exact registration allowlisting in the original serving owner: `serve(&model)` cannot silently expose other loaded registrations. It shares weights/scheduler/registration with native runs. Preserve the advanced scoped ServerHandle's existing Drop contract; the new service-owned listener view stops only through an explicit stop or owner shutdown.

### Current live registration and composition

Compatible CPU host-text routes can now be added to a configured Service through
the same load operations. Native CpuText and declared CPU source/plan loading
share the original source loader, host budget, queue and workers. CpuPlanned and
other executors retain explicit unsupported live-add results.

Each CpuText request below declares one distinct alias with the same configuration;
the revision is frozen after binding the resulting exact A/B references.

```rust
let a = zg.load(cpu_request_a).wait()?;
let b = zg.load(cpu_request_b).wait()?;
// A frozen serial revision binds these exact A and B references.
let task = zg.prepare_task(revision).wait()?;
let running = task.run(prompt).submit_blocking()?;
let retiring = zg.unload(b.reference());
let answer = running.wait()?; // finishes on the originally admitted B
retiring.wait()?;
```

The same load builders and management operations can be awaited. Route-set loads
return only the requested new handles. Existing owners, source identities,
registrations and in-flight sessions remain unchanged. New aliases must fit the
existing 16-alias bound. Native CpuText additions reject occupied/draining aliases
before model preparation; source/plan builders retain their prior cold source
inspection. Completed retired entries are reclaimed at the next successful publication.
Reusing a retired alias issues a fresh registration; old exact references refuse.

The current scheduler, pending ceiling, context/output limits and host budget must
match. Changes require explicit drain/reprepare; no failed add silently replaces
the runtime or weakens admission. Native model and route metadata preparation runs
outside the lifecycle lock. Publication is atomic; preparation failure, panic,
capacity refusal and racing shutdown retire unpublished work through original
owners while preserving the existing service.

At pipeline submission, all exact stage owners are retained through original
registry readers. Deferred stages reserve no queue slots, session or workspace;
their real boundary performs ordinary admission. Actual queued work resolves its
original typed reader, independently of mutable public aliases. Stage performance
timing starts at that boundary, not while the stage is merely retained.

Cancellation/terminal failure releases unstarted stages. Shutdown revokes future
admission in the original route and wakes selective retirement, but still waits
for active/queued work. A retained unpolled stream cannot block shutdown solely
through a future-stage obligation; its model view continues holding real backing
until terminal refusal/drop. Prepared recipes/plans remain metadata and do not
indefinitely pin every model.

### Current guarded task activation

The native Service publishes existing complete serial-task preparations for
future requests. It does not activate a diagnostic region or infer qualification
for a new model, mapping, numerical contract or device implementation.

```rust
let current = zg.task_binding("assistant")?;
let active = zg
    .activate_task("assistant", task.reference(), current.reference.generation)
    .wait()?;
let selected = zg.bound_task(active.reference.clone())?;
let running = selected.run(prompt).submit_blocking()?;

let next = zg
    .activate_task("assistant", candidate.reference(), active.reference.generation)
    .wait()?;
let answer = running.wait()?; // retains the admitted original composition

```

TaskBindingReference contains Service identity, name and generation.
TaskBindingSnapshot adds the exact optional TaskReference. An unpublished name
observes generation zero without allocating a record. Deactivation through the
exact binding reference increments its generation and retains a tombstone, so
reuse cannot reset an old precondition. task_bindings() includes tombstones.
Names are bounded to 256 bytes without controls or surrounding whitespace.

Bindings, preparations and pending publication receipts share the original
prepared-task count and known metadata-byte limits. An active binding protects
its preparation from forget_task; replacement/deactivation releases that
protection. Model retirement remains independent: a published reference is not a
promise that its models or compute will remain available.

bound_task selects an exact generation. The run builder rechecks it while holding
the original registry lock through whole-composition admission; a stale builder
cannot race a switch into new work. The lock ends at submission, before token
execution. Direct exact TaskHandle views remain available independently of a
name. Every actual run still rechecks original models and resource admission.

The adapter exposes TaskBinding/TaskBindings queries, ActivateTask/DeactivateTask
commands and BindingSucceeded operation results. A separate activate grant is
required before publication, retirement, keyed replay or reconciliation.
Preparation grants do not imply publication permission. Cancellation checks the
original operation kind; observe alone permits safe binding/history queries.

### Current durable task publication

activate_task_keyed(key, name, task, expected_generation) and
deactivate_task_keyed(key, binding), with corresponding _in namespace variants,
reuse the configured recipe/command store and original managed operation.
activation(), activation_command(), activations() and reconcile_activation()
return bounded owned ActivationSnapshot facts. The restricted adapter exposes
the same native operations and advertises their durable command capabilities.

The existing atomic store is version 4; versions 1–3 remain readable and migrate
on mutation. Recipes, CPU preparations and task activations share scoped key
conflicts, count/byte limits and reserved terminal headroom. Exact intent replay
happens before live reference resolution. A different intent under the same key
refuses; a deliberate new attempt uses a new key and current generation.

Accepted intent is durable before dispatch; synchronized Started is the sole
permission to mutate the live binding. Publication and a bounded pending receipt
are atomic in the original task registry. Published records the actual resulting
generation. Its pending receipt is released only after the durable result is
synchronized. Reconciliation can recover that original result even after a later
generation, without publishing again or rolling back new work.

ActivationSnapshot separates historical state from current_operation and
current_binding. Published can precede completion of the management operation's
final bookkeeping; use its original operation terminal before the next managed
mutation. Observing a terminal operation now also establishes that its management
slot has been released.

On reopen, historical publication remains historical: it recreates no task,
binding, source owner or execution permit. Unstarted intent may be atomically
interrupted; Started without an original live receipt remains CompletionUnknown.
A different Service epoch is not evidence that another owner died. Portable
recipes still require explicit fresh model binding/preparation before a new
activation. This is future-request publication, not task continuation or GPU
recovery.

Live resource-policy transitions and new backend live-add capabilities remain
conditional work for their actual consumers.

### Native frontend and operational integration

- `load_plan(loading::Plan)` supervises the original atomic route-set load and returns exact handles for its requested aliases. It shares the same supported live CPU registration path as `load_routes` and declared source loading.
- `load_prepared_routes[_observed]` and `check_prepared_routes[_observed]` reuse the original cold planner. A check observes source/device policy and budgets; it reserves nothing, and actual load revalidates admission.
- `preview_pull(PullRequest)` retains owned closure paths/revision/size metadata from original inspect resolution. Offline results explicitly remain unresolved, except exact compiled recipe facts. Preview never transfers payload or retains signed URLs/leases.
- `settings(target)` includes read/validate/update and create/copy/remove/activate profile operations. Original exact-byte optimistic publication, profile protections and relative source identities remain authoritative. Active UI selection stays in the adapter. `SettingChange::Create(bytes)` initializes only a missing observed document through that same publication path; current existing or stale missing observations cannot overwrite a file.
- Cache inspection/verification/alias/reclamation return the original owned metadata/outcome through shared `Arc` views. `start_serving`/`stop_serving` retain the original configured route-set and generation rules; `serve(&model)` scopes execution, models and health to its exact exposed registration.
- `Service::builder().operational(log)` accepts an explicit `operational::Log`; `Client::operational()` observes it. Default history is memory-only and bounded. Optional `Sink`/`Writer` destinations have no implicit global/environment/file hooks. Native control events and management terminals publish without UI polling; joined shutdown flushes sinks and reports failures. Sink I/O errors/panics are contained, remaining sinks still run, and private native causes stay outside safe terminal projections.

Ordinary CLI serving, CPU/source-GPU run, configuration/profiles and discovery
use these same native operations. The executable alone selects process signals,
prompts and logging. General provider transfers and cache reclamation retain
their original lower typed APIs within a joined Service scope.

Original synchronous model preparation remains atomic. A cancellation request
does not interrupt device/source preparation at an arbitrary point; adapters
observe it before later request admission/readiness and join original cleanup.

These are native operations and observations, not transport DTOs, durable F2 commands or general authorization grants.

### Native CPU plan adoption

`Client::load_routes(ModelLoadRequest::CpuPlanned(plan))` accepts a
`run::cpu::Plan` and returns the existing `Operation<Vec<ModelHandle>>`.
Preparation uses the original catalog's cold load slot; the private adapter
retains the complete `PreparedCpu`, selected GGUF descriptor, exact sidecars
and admitted envelope in `host/system-ram`.

One exclusive session reuses the original prepaid state and temporary storage.
Feedback and session destruction precede credit reuse; source and tokenizer
readers retain their original owner. New source/model/tokenizer wrappers, the
boxed session, router and receipts have separate charges through existing
owners. Process-lifetime tokenizer and Rayon storage retain permanent credit
in their original admission domain; a new Service cannot rebind that storage.
Actual state/scratch observations remain available without a second envelope.

The default prefill chunk is 128; explicit chunks pass through the original
model-to-executor contract. Bounded custom sidecars retain the original
full prompt scratch bound. Fresh availability may tighten the saved cold-fit
and headroom proposal before publication; this remains advisory, without an
OS RAM guarantee. Teacher IDs and audit sinks stay on the explicit CPU
diagnostic driver; ordinary planned loading refuses them before materialization.

### Native management observations

```rust
let operation = zg.load(std::path::Path::new("/already-acquired/model.gguf")).start();
let id = operation.id(); // Some only when accepted by this Service.
drop(operation);        // Work and its retained outcome remain supervised.
if let Some(id) = id {
    let observation = zg.operations().get(id)?; // Queued, Running or terminal.
}
```

Records contain owned metadata, acquisition/configuration observations and exact
model references; they never retain live Client/Runtime/model/listener owners.
`zg.model(reference)` recovers a model view only if that exact service-bound
registration remains present. `OperationRetention` configures count, known metadata
bytes and TTL (defaults: 64 records, 4 MiB, ten minutes). Native opaque error
causes retain their original type; their private allocation size is not an exact
physical budget. Count also bounds record/control inventory. Eviction and expiry
return an explicit expired outcome; oversized payloads retain terminal success
or failure with `ResultTooLarge`, never a truncated successful result. These are
process-local records, not F2 durable commands or restart identities.

Native settings/discovery require an explicit `ConfigurationTarget`; no selected
CLI document or local-root grant is silently inherited. Configuration snapshots
carry the original observed bytes. Updates and source replacements use the
original optimistic atomic `ConfigFile` publication and return the exact bytes
published, even if an external writer changes the file afterward. The restricted
adapter additionally enforces immutable grants and preserves the previously
authorized Local source scopes for both source replacement and settings edits.

### 3.2 Run, stream and cancellation

**Current native stream API:**

```rust
let mut stream = model.run("Explain Rust ownership.")
    .max_tokens(256)
    .stream()
    .await?;

while let Some(event) = stream.try_next().await? {
    if let Some(text) = event.text_delta() {
        print!("{text}");
    }
}
let result = stream.result().await?;
println!("{:?}", result.usage());
```

The current RunStream implements the runtime-neutral futures_core::Stream trait with typed Result events; try_next is a thin convenience over that same receiver. This keeps ordinary stream combinators available without imposing an async runtime on the engine. There is one owning consumer of the original charged receipt. Await-to-completion, stream and start/RunHandle are implemented alternative modes.

- `run(...).await` drains the receipt and returns its original terminal result.
- `.stream()` yields committed events with original backpressure. `stream.result()` drains any remaining events and returns/caches the terminal result; it never submits again. Do not synthesize success from EOF.
- Blocking callers use `.wait()` for the completed nonstreaming result, `.submit_blocking()` for its cancellable original receipt, or `.stream_blocking()` when incremental text is wanted. `RunStream::poll_next_timeout(Duration)` returns `Poll::Pending` on timeout, original events/results when available, and EOF only after terminal consumption. A disconnected worker without a terminal is an error. Timed polling and async consumption share the same receipt and cached terminal result; cancellation never requires enabling token streaming.
- `.start().await` gives a non-cloneable RunHandle with `cancel(&self)`, `result(&mut self).await` and `wait(self)`, plus a collector on the shared driver. Capacity is reserved before inference submission. The collector consumes the original receiver even before result() is called; waiting only on a terminal cell while an unread token queue is full would deadlock. RunHandle retains foreground cancellation independently: dropping this public request owner requests cancellation while the collector drains terminal completion. The collector does not make the request service-owned.
- Extend original receipt completion/wakeup for all terminal paths, including cancellation and worker loss. Completion notification must remain available independently of token-queue fullness or a dropped presentation. It is not another token transport or physical authority.
- A cancellation reply means requested. Actual execution outcome comes from the original worker/receipt. Its supervisor may report interrupted or completion-unknown after worker loss; neither that report nor cancellation establishes physical retirement. Submitted resources remain owned until original retirement/quarantine. The original OutputStream cancellation path now requests cancellation while keeping its receipt drainable; wrappers must preserve that terminal outcome.
- Foreground runs/streams are request-scoped; dropping their final owning request handle requests cancellation. Client-view drop alone does not invalidate a retained run handle. Explicit service-owned/background inference uses a supervised collector and advertised retention, not an accidental detached stream.
- Observers are separate from the sole result consumer. Slow telemetry may lose samples; accepted inference output cannot silently lose tokens. If a result exceeds its configured in-memory budget, use an explicitly supported artifact/spill path or report the limit without mislabelling truncation.

```rust
let mut run = model.run("Explain Rust ownership.").max_tokens(64).start().await?;
// The shared collector drains the original receipt while the application works.
let result = run.result().await?;
println!("{}", result.text());
```

`ServiceBuilder::max_collected_runs` bounds simultaneous started-run collectors
(default 256). A full collector refuses before native inference is accepted.
Original scheduler/resource admission still decides whether the run itself fits.
A retained completed RunHandle keeps result data, not a physical request receipt.

The current text ModelHandle RunResult carries original output, finish reason, usage, original request identity and the exact Service-bound registration reference, with usage scope `Model`. Immutable revision identities and complete task results remain target contracts. Preserve length-limited finishes. Pipeline totals require collecting per-stage outcomes: today's serial driver forwards only the last stage's Done. Until extended, label that usage final-stage rather than whole-task. Committed output is distinct from network delivery, acknowledgement or playback.

## 4. Programmable authoring and live control

Current supported native operations are documented above. The generalized conveniences and later capabilities below remain target contracts where they exceed that scope.

### 4.1 One lifecycle, three typed domains

Task definitions connect model/task ports; model definitions express source-bound mathematics/state; mapping definitions choose implementations for an exact model revision. Reuse a small lifecycle without erasing these domain-specific contracts into universal JSON nodes.

| Native operation | Input → result | Contract |
| --- | --- | --- |
| `drafts.create` | TaskDefinition / ModelDefinition / MappingDefinition → DraftRef | Incomplete definitions can be retained with declared durability/expiry. |
| `drafts.derive` | Exact RevisionRef → DraftRef | Copies authoring recipe/lineage; no new execution owner. |
| `drafts.edit` | DraftRef + expected version + typed edit batch → updated DraftRef | Atomic bounded batch; conflict or invalid/unauthorized edit publishes nothing. |
| `drafts.validate` | Exact draft version → ValidationReport | Structural/source/type/shape/numerical/effect/capability findings by node/port; no execution or qualification. |
| `drafts.freeze` | Exact draft version → RevisionRef | Recheck and resolve immutable recipe; no live admission. Do not silently freeze a newer draft. |
| `zg.prepare` | RevisionRef + PrepareOptions → PreparedHandle; `.start()` returns Operation<PreparedRef> | Authenticate sources and bind original owners, reusing compatible retained owners where supported; verify target and admit resources. Failure retains recipe/outcome. |
| `zg.execution().inspect` | PreparedRef or RunRef → ExecutionDescription | Distinguish requested, prepared and observed executed mapping; preserve unavailable provenance. |
| `zg.activate` | Binding + PreparedRef + expected generation + boundary → ActivationReceipt | Publish one new binding generation; default applies to future requests. |
| `zg.checkpoints()/experiments()` | Supported checkpoint/study identity and typed request | Reopen, resume, fork or rerun under the declared supported scope. Later S/E capabilities fill these operations. |

Domain accessors may provide ergonomic builders such as `pipelines().chain`, `models().draft`, `revisions().derive` and `implementations().for_region`. They lower to these same definition/edit types. Local Rust building is synchronous and has no hidden I/O. A convenience `.prepare().await` submits the built definition, checks/freezes its exact version and prepares it; shared agent drafts use explicit create/edit/freeze calls. A failed preparation does not discard the frozen recipe. Preparation builders follow pull/load: awaiting returns the completed prepared handle; start returns the accepted operation. A local derive builder records an exact base reference and edits without fetching it; awaited submission resolves that exact base. The shared drafts.derive command is asynchronous.

Task preparation returns a complete prepared task; model preparation returns its prepared model owner. A mapping candidate prepares the connected model/task with that mapping. Explicit region preparation declares its partial diagnostic/inspection scope and cannot activate a complete route.

Reuse the same reducers, validation and lowering in library and adapter consumers. Authoring closures run while building a checked definition; they are not serialized runtime callbacks. Model scopes expand into the existing ForwardPlan. Mapping recipes prepare original executables; they do not become a second canonical IR.

### 4.2 References and capability boundaries

| Reference | Meaning |
| --- | --- |
| ArtifactRef / AcquiredSource | Exact bytes/resolved source and provenance, not a live reader or execution permit. |
| RevisionRef with kind | Immutable task, model or mapping recipe. Mapping records its exact semantic model revision. |
| DraftRef + version | Editable object and optimistic concurrency precondition; returned retention/durability are explicit. |
| RegionRef / NodeRef / PortRef | Exact parent revision or draft/version plus scoped native ID. Bare indices have no cross-recording meaning. |
| PreparedRef / ModelRef / ListenerRef / RunRef | Service identity, live epoch and exact preparation/registration/listener generation/original request identity. Service resolves these to original retained owners. |
| OperationId / AttemptId | Logical accepted work / one execution attempt. Retries do not create attempts; explicit rerun does. |
| ResourceScope / policy generation | Existing service/physical-domain/exact model/trusted workload scope and its desired/active policy; not another model revision or capacity permit. |
| State/cache reference / storage instance | Exact immutable descriptor or original live continuation, and configured provider revision. Portable facts require compatibility validation and fresh live binding on restore. |

These can be small newtypes over existing identities. The service owns live retention; a serialized PreparedRef merely names/preconditions that ownership. Neither copying a reference nor pinning a disk artifact allocates a device permit. Restart reauthenticates and prepares recipes with new live identities.

Capabilities describe supported combinations: task/definition kind, primitive/schema, shapes/numerics/effects, provider/target, transforms, observations and activation/restore boundaries. Distinguish recognized semantics, implemented preparation/execution, and current availability. Capabilities never guarantee future capacity.

F2 uses existing model definitions, serial tasks and actual supported ClosedRegion choices. Broader DAGs, new mathematics, kernel chains and multi-operation fusion arrive in C/K. Kernel artifacts name recognized interfaces and exact source/compiler/target identities. Backend selection alone does not identify a fusion compiler: require a supported provider/template or report the actual unambiguous choice. Unknown required semantics refuse before execution.

### 4.3 Composition and mapping examples

Target text-chain convenience API:

```rust
let pipeline = zg.pipelines()
    .chain("draft-review", [&writer, &reviewer])
    .prepare()
    .await?;
let answer = pipeline.run("Explain this proposal.").await?;
```

The builder records immutable model/task references; preparation binds exact registrations. Admission retains every stage owner. Terminal-value edges carry committed output with declared bounds; incremental edges require supported stream contracts. No silent truncation, session sharing, mandatory host copy or new scheduler follows from an edge.

The target mapping API uses a region scoped to the actual semantic revision:

```rust
let program = model.program().await?;
let region = program.region(region_id)?; // inspected ID, not a guessed name

let candidate = zg.revisions()
    .derive(model.mapping_revision())
    .map_region(&region, &implementation_recipe)
    .prepare()
    .await?;

let description = zg.execution().inspect(candidate.reference()).await?;
```

A model exposes its semantic `revision()` separately from `mapping_revision()`. program() returns an inspected description; it grants no source-binding rights. A chain/fusion builder produces an immutable implementation recipe for map_region; it preserves every escaping output, state effect and numerical observation. See [deep authoring](COMPOSITION_AND_ADAPTIVE_EXECUTION.md#6-deep-execution-pipelines-chain-fuse-capture-and-place) for typed bindings.

### 4.4 Profiles, studies and activation

Keep an explicit finite study before introducing search strategies:

- ProfileRequest: subject, window, requested fields, observation budget and separate raw-input/tensor capture choices.
- ProfileResult: actual coverage, units/clocks, loss and per-field provenance; aggregates cannot claim exact event history.
- StudyRequest: baseline, finite candidates, authorized/synthetic workload, numerical/quality/performance acceptance, resource/time/concurrency budgets and matched observation.
- StudyResult: all offered/admitted/refused/failed/cancelled/incomplete outcomes, comparisons, tested scope and decision: keep baseline, qualified candidate, or no qualifying result.

These become E capabilities over F2 records/observations and F3 activation. A passing numerical comparison is not a speedup; a profile is not replay input. Portfolio policies are E2 preparation, not an automatic product of every E1 comparison.

Target study/activation API:

```rust
let report = zg.experiments().compare(&baseline, &candidate)
    .workload(workload_artifact)
    .budget(study_budget)
    .acceptance(service_objectives)
    .check_inherited_contract()
    .record("norm-study")
    .run()
    .await?;

if report.accepts(candidate.reference())? {
    zg.activate("assistant", &candidate)
        .if_generation(active.generation())
        .for_new_requests()
        .await?;
}
```

accepts checks the recorded numerical/state contract and selection objectives against the requested candidate, including any required meaningful gain; a caller boolean cannot authorize activation. Service independently checks grants, scope, exact owners and capacity. Desired durable binding and actual publication remain distinct; the receipt reports actual generation. Admitted requests/sessions keep their pinned composition. Rollback selects a retained/reprepared old recipe for new work; it does not rewind committed state. Failed coexistence admission leaves the active binding usable.

### 4.5 Resource policy and cache control

[Elastic context, residency and tiering](../memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
owns the accounting, scheduling and state semantics. One `zg.resources()`
facade projects those original owners. Keep a few typed operations; no public
reserve-page/dispatch-wave API, separate resource registry or second scheduler.

#### Implemented prepared-region advisory

On CPU/cache/Linux, the facade reuses the exact retained region and the original
provider's conservative allocation envelopes for a supported row count:

```rust
let estimate = zg.resources().estimate_region(region.reference(), rows)?;
// Same owned observation through the restricted adapter:
let observed = adapter.query(Query::RegionResourceEstimate {
    reference: region.reference(),
    rows,
})?;
```

RegionResourceEstimate contains only reference, rows,
additional_host_output_bytes and additional_host_scratch_bytes. These are the
original per-execution host admission bounds, including conservative buffer
growth; they are not measured allocation/RSS, total request demand or observed
free capacity. Caller input, retained source/weights/preparation backing and
device/process totals are outside this scope, not zero.

Lookup resolves the exact retained reference and original row contract; it does
not prepare work, reserve credit, read model bytes or mutate policy. Execution
independently admits the original buffers against current capacity. A successful
estimate can coexist with an execution refusal. Forgetting the live reference
ends lookup even if an existing native handle still retains its owner.

The adapter advertises ResourceOperation::EstimatePreparedRegion only for that
compiled intersection. The current observe grant is checked before reference/row
resolution; detailed/private access is unnecessary for this safe observation.
The query request and RegionResourceEstimate payload reject unknown fields.
Immutable preparation bounds need no synthetic policy generation or sample
timestamp; future dynamic capacity/policy estimates retain their actual
generation, time and availability below.

#### Target resource operations

The broader operations below acquire implementations with their actual owners.
Only advertised native operations are available.

| Native surface | Input → result and boundary |
| --- | --- |
| `resources.inspect(scope)` | Authorized existing scope → limits, unique backing/credit, pool/cache/queue state, pressure/waits, timestamps and field availability. |
| `resources.estimate(intent)` | Typed supported prepare/run/maintenance intent and optional candidate policy → demand, compatibility, available-capacity observation and limiting reason. Read-only: no physical allocation, compilation, eviction or reservation. Unknown demand is unavailable, not zero. |
| `resources.policy(scope)` | Saved defaults/config revision, desired policy/generation, active policy/generation and transition/remaining obligations. |
| `resources.update_policy(scope, policy)` | Expected policy generation + CommandKey → published policy update and actual application status; an asynchronous drain/transition returns the original OperationId. Awaiting publication does not imply drain completion. |
| `resources.providers()` | Actual configured/built-in storage instances → accepted state/codec scope, read/range/write/publish/expiry/durability capabilities, availability, quotas and costs. |
| `resources.maintain(action)` | Typed bounded trim, prefetch or provider-drain request → existing supervised operation and requested/selected/completed/physically reclaimed outcome. Advertise only implemented actions. |

ResourceScope refers to existing service, physical-domain, exact registered
model or trusted workload boundaries. A workload tag supplies attribution
within granted limits; it cannot grant tenant identity, priority, prefix sharing
or storage access. Policies compose by narrowing parent constraints, with
specific overrides inside those bounds. Child quotas do not duplicate physical
capacity; UMA aliases keep their original shared parent.

Use one concrete ResourcePolicy composed of existing native options where
possible. Add a field with its real consumer, not an empty policy framework:

- Host/device ceilings and headroom; bounded queued requests and input bytes;
  admitted-session, runnable-cohort and physical in-flight limits remain distinct.
- Elastic or guaranteed admission for declared prompt/output/work bounds;
  trusted service classes/weights and queue deadlines. Priority cannot bypass
  capacity or starve admitted work.
- Allowed qualified layouts/tiers, named provider references, cache retention,
  byte/IO budgets and bounded prefetch/maintenance. Source/layout/numerical
  changes retain their preparation and activation requirements.

Per-request RunBudget can only narrow those grants: effective context/output,
queue deadline, admission mode, resource/IO limits and allowed reuse/tiers.
Absent options use Auto. A guarantee means admitted completion capacity for
that bounded work; an elastic request can later exhaust capacity. Capabilities
state whether the backend/layout supports each choice. Neither a successful
estimate nor queue acceptance without admitted guarantee credit promises
execution capacity; an already admitted guarantee remains valid while deferred.

Estimates and observations retain exact preparation/registration/layout,
policy generation, time and known/unavailable demand. Operation admission
rechecks current capacity in the original native owner. Report queue,
input/output, capacity, restore and dependency waits; distinguish unsupported
policy, static limit, transient exhaustion, deadline and fenced domain.
Physical backing, unused guaranteed/prepaid credit and external free-memory
samples are separate. Reclaimable/pinned/shared are views, not additive totals.
Return bounded summaries; paginate entry detail and use existing artifact reads
for large traces instead of returning an unbounded service-wide cache dump.

Saved defaults use the existing `settings().update` configuration transaction.
Updating a live policy does not silently save defaults or change model/mapping
revision. Guard live updates by one per-scope mutation generation (the example's
`current.generation()`) and normal command identity. It advances on desired
policy publication; report the applied generation separately. A stale async
transition may retire its own work but cannot publish over a newer desired
generation. A lowered cap below held obligations publishes a desired cap,
blocks new admission/unreserved elastic growth and reports a drain deficit.
Existing guaranteed/progress credit remains spendable under its admitted terms;
prior obligations stay charged until retirement despite the lower target.
Supported scheduling/elastic-growth changes take effect at a safe operation
boundary; record the actual decision generation. Layout/semantic changes
require admitted preparation and guarded activation. Rollback governs future
decisions, never rewinds output or promises to recreate deleted cache data.

Storage instances use the existing configuration transaction: concrete local
host/directory variants first, with roots, limits, retention/durability and
credential references inside granted scopes. Optional remote implementations
extend a real cold IO boundary; no additional source/provider registry.
Active policy resolves a named instance to its exact configuration generation;
editing its root/endpoint does not retarget retained transfers or continuations.
Resolve the new generation through policy application; old references survive
until explicit drain/retirement, subject to current authorization.
Draining stops new placement and reconciles retained references, without
implicitly deleting authoritative continuations. Cache maintenance never
substitutes for qualified checkpoint/session park/resume/fork.

A maintenance command resolves its bounded selection and cutoff once on
acceptance; same-key retries cannot evict newly created entries. Pin sources
and destination/provider/session generations through actual IO. Revalidate
before publication and perform original generation/reader checks before
physical reclamation. Retain shared transfer ownership when one waiter cancels.
Report logical removal, pinned/idle backing, pending retirement, actually freed
bytes and unknown work separately. Current prefix invalidation
purges retained entries only; revocation also fences future producers.
Requested cancellation is not physical completion.

Target SDK use remains small:

```rust
let resources = zg.resources();
let scope = ResourceScope::Model(model.reference());
let current = resources.policy(&scope).await?;
let candidate = current.desired().clone()
    .admission(AdmissionMode::Elastic)
    .limits(workload_limits);

let update = resources.update_policy(scope, candidate)
    .if_generation(current.generation())
    .command_key("assistant-resource-policy-2")
    .await?; // inspect active/draining status; await its operation if needed

let result = model.run(prompt)
    .resource_budget(request_budget)
    .await?;
```

An autonomous manager observes → estimates → updates within granted budgets,
then observes the actual outcome or runs a bounded study. It can persist the
selected default explicitly through settings and reconnect to operations.
Native per-step decisions continue without the agent. No synchronous MCP
consultation, durable log append or storage-provider lookup enters token
execution. Resource policies are finite native choices; PS-E can later tune
qualified variants, and PS-S qualifies full live continuation.

F2 establishes the types and real current observations/controls; F3 establishes
generation/lifetime integration on supported scope. Dynamic accounting,
direct paging and tier actions arrive in their existing memory/serving/backend
lanes. Explicit unsupported results keep foundations and MCP independent of
those implementations.

## 5. Operations, errors and observation

### 5.1 Command continuity

Use a small typed Command enum for application mutations and typed Query inputs for observations; straightforward native methods/builders wrap their handlers. Do not build a dynamic command bus or serialize direct calls through JSON. Run submission uses its original fast request path rather than the serialized management slot.

A command carries its typed arguments, CommandKey and any expected draft/config/binding generation. Service derives the principal/grants from the trusted client context; fields in a request cannot grant rights.

1. Atomically claim/check the key under stable ServiceId and principal scope across concurrent callers, before re-resolving floating references/defaults or rechecking an already-applied generation. Recheck current authorization before returning an existing result/private details; a prior key does not bypass revoked or reduced grants.
2. Same key and canonical submitted intent returns the original result/operation. Different intent conflicts. Retain original submitted intent and its resolved recipe; a new upstream HEAD must not alter a retry.
3. First durable acceptance commits submitted intent, resolved arguments/recipe and operation before applying mutation/submission effects and before acknowledging durability. Ephemeral commands say so. A failed/unknown durable publication cannot return durable success.
4. Transport request IDs correlate messages; CommandKey deduplicates logical mutation; OperationId identifies accepted work; AttemptId identifies an actual execution. Retry after transport loss uses the same key. Explicit rerun uses a new command/attempt with lineage.
5. Advertise bounded retention and the deduplication horizon. Within it, retain enough result/tombstone information to refuse expired results without re-execution. Beyond it, the client must reconcile instead of blindly retrying an old mutation. Do not promise unlimited exactly-once execution.

Operation<T> is a typed view over common operation state. Expose queued/running/terminal outcome, cancellation requested and actual retirement where relevant without duplicating engine authority. Terminal results are retained independently of notifications. Restart distinguishes interrupted from completion-unknown and preserves affected physical fences. Ordinary ephemeral inference does not write a durable command log by default.

### 5.2 Errors and grants

Preserve native causal errors. Project an owned ErrorInfo for adapters: stable code, safe message, correlation/operation, typed context such as expected/current generation or requested/available resource, and reconciliation/retry guidance. Keep detailed causes behind the native grant context.

Reuse existing error codes where their meaning fits. Invalid input, unsupported capability, stale/conflicting identity, denied access, unavailable/expired data, capacity refusal, cancellation and interrupted/unknown completion must be distinguishable without parsing prose. A remote failure never silently selects another backend or starts another Service.

Trusted embedded ownership can create restricted Client views. Adapters authenticate and map to those views; requested budgets can only reduce granted limits. Observe, infer/manage, raw capture, experiment/code execution and activation are distinct permissions where needed, not separate identity-management frameworks.

### 5.3 Observations and results

`zg.observe(filter)` yields a scoped snapshot/cursor and bounded updates. Pair the control snapshot with a watermark from the same state stream; register observation before the handoff and resnapshot on overflow so changes cannot disappear between snapshot and subscription. Asynchronous device samples retain their own timestamps and provenance, not a fictitious global snapshot.

Use existing typed events/counters. An envelope adds only relevant service epoch, stream/sequence, causal IDs, time domain/units and payload. Native IDs remain compact; wire IDs/cursors are opaque strings. Ordering is per stream. Native replay is available only for advertised retained history; otherwise return a gap/resync indication.

Keep three contracts distinct: loss-tolerant observations, reliable inference/task data, and retained terminal results/artifacts. Coalesce/drop samples with loss counts. Inference keeps original backpressure or explicit failure. Trace/capture requested as complete reserves the required budget or fails visibly. Large outputs use authenticated artifact reads; prompts/tensors/secrets are never implied by basic metrics.

## 6. Native attachment protocol (M2)

Use HTTP/1.1 JSON plus SSE over a private Unix-domain socket initially, with the existing HTTP/async/serde libraries. The same application protocol can support explicit remote HTTPS later. This is ZeroGravity's management protocol, separate from MCP and OpenAI inference. No custom frame format or generic remote-code executor is needed.

### Current local control transport

Optional Linux `native` exports `native::{Endpoint, Server, RunningServer,
Connection, ObservationStream, Info, Limits, EventLimits, Error}`, independently
of MCP. It uses Hyper/Tokio HTTP/1.1 JSON and library-framed SSE over an
authenticated Unix socket. `Server::new(client)` is
observation-only; `Server::from_adapter(adapter)` preserves its immutable native
grants and trusted management/acquisition context. Paths refer to the service host.

`Endpoint::for_instance(name)` uses an absolute private `XDG_RUNTIME_DIR` under
`abird/zerogravity`; `Endpoint::new(path)` accepts an explicit private absolute
path. Component-by-component no-follow traversal, pinned parent descriptors,
owner-only directories/socket/lock and OS peer UID checks protect both ends.
The host holds a named-inode-checked exclusive instance lock for its lifetime.
An existing private socket is probed under that lock: live, timed-out and uncertain
owners refuse. Only established absence/refusal permits stale recovery, after
rechecking parent, lock and socket identity. Cleanup removes only its original
socket inode; replacement sockets and the lock inode survive.

`Connection::connect(&endpoint)` authenticates the peer, reads `Info`, requires
wire version 1 and pins the original native `AdapterClient::service_id()` namespace.
That restart-random live ID is the current epoch boundary; no separate persistent
Service identity is invented. Each request carries the observed ID and rejects
a different Service before native dispatch. Rehosting the same Service preserves
its identity and original retained outcomes.

Implemented routes:

| Route | Current result |
| --- | --- |
| `GET /zg/v1/info` | Wire version, original live service ID, native capabilities and transport limits. |
| `POST /zg/v1/queries` | Existing owned `adapter::Query` through the original restricted adapter. |
| `POST /zg/v1/commands` | Existing owned `adapter::Command`; accepted native operations return 202, completed results 200. |
| `GET /zg/v1/events?after=<service>.<next>` | Original bounded `ObservationPage` SSE, using an explicitly registered native cursor. |

POST bodies are closed `{"context":{"service_id":"…","grants":{…}},"request":{…}}`
envelopes. `grants` is optional for raw version-1 compatibility; typed control
requires advertised `Info.grant_context` and always sends the observed immutable
grants. A same-Service host with changed grants returns `stale_grant_context`
before dispatch; explicitly reconnect to adopt its new authority. Replies are `{"result":<tagged native value>,"error":null}` or
`{"result":null,"error":<ErrorInfo>}`; native error status is preserved.
`Connection::query`/`command` take the existing typed inputs and return canonical
owned JSON values. `operation(id)` and `cancel(id)` wrap the existing native query
and command; they add no operation store or endpoint-specific execution semantics.
Queries already expose original bounded observation pages and independent cursors.

`Connection::query_typed`/`command_typed` return the original owned
`QueryResult`/`CommandResult`. They use a response-specific schema decoder:
full-width `u64` and `usize` values require canonical decimal strings; narrow
integers retain JSON numbers and numeric-looking text remains text. This shares
the original DTO graph and leaves native serde/persistence and request encoding
unchanged. Missing locally compiled result variants return
`unsupported_native_result`; no fallback invents handles or operation terminals.

The asynchronous `client::ControlClient` selects this attached boundary or a
direct `AdapterClient`. Direct calls keep native values without serialization.
`ControlClient::from(adapter)` retains fixed host context;
`ControlClient::connect(&endpoint).await` authenticates and pins the original
Service and grants. Both provide typed query/command, capabilities, operation,
cancel, cursor registration and observation-page methods. `ControlError::Native`
preserves exact `ErrorInfo`; `ControlError::Transport` distinguishes uncertain
transport/protocol completion. No mutation is automatically retried. Disconnect
ends the request/wait scope; accepted work remains with its original Service,
collector, receipt, cancellation and bounded retention owners.

`Client::connect(&endpoint)` returns that same owned `ControlClient`.
`Client::connect_local()` looks up the existing default Unix endpoint under
`$XDG_RUNTIME_DIR`; it creates no directory, host lock or Service. Borrowed
`Client::runtime()` and direct `ModelHandle` remain direct. Neither attachment
constructor manufactures a Runtime or shutdown authority.

`control.model(reference).await` and `model.inspect().await` require `observe`:
`Query::Model` must return the exact Service, registration and alias. Inspection
is not a reservation or a promise of readiness. The cold `model.run(input)`
builder submits the retained reference once when awaited, streamed or started; the host
revalidates it at admission. Await drains the original `ControlRunStream` to
`RunOutput`; `.stream().await` exposes its original receipt and deltas. Both
require `run` and `private_details`. `ControlClient::run(RunRequest)` still works
without `observe` for callers that already have a reference. Defaults are chat,
256 tokens and 1 MiB of result text; exceeding a host limit is a refusal, not a
silent clamp. `.start().await` or `ControlClient::start_run(request).await` returns
a non-cloneable `ControlRunHandle` on the same grants, without an operation ID.
Use `handle.cancel().await` to request cancellation without giving up the terminal;
`handle.result().await` waits for the original output or error. Artifact transport
remains open.

**Read metadata across builds.** A native client without cache, CPU, model or
checkpoint features can issue typed queries for the host's authoring revisions,
program pages, recipes, regions, preparation attempts and checkpoint observations.
`ControlClient::operation(id)` decodes the original `RegionSucceeded` result.
The types, reference scopes, native bounds and wire fields are the same as on
an embedded client; metadata is not a source owner, execution or restore permit.
Read requests require `observe`; checkpoint metadata, detailed program pages and
saved recipe bodies also require `private_details`. A host without the producer
refuses (`inspection_not_compiled`), not an empty result. Consult capabilities
before discovery. An older host can still refuse an unknown request. Raw canonical
`Connection` results remain available; unknown outcomes are not invented.

MCP and native transports share the existing schema-driven exact-integer codec and
stalled-write primitive. Full-width IDs/counters use decimal strings; bounded
input options and version/status fields remain JSON numbers. Unknown mutation
fields refuse; additive optional response metadata is accepted. Pure inspection
DTOs and `DownloadStatus`/download observation metadata now decode without
cache/acquisition execution features. Native providers, mutations and publication
remain gated. MCP advertises read tools and resources from the original host's
capabilities and grants, not the feature set that decoded their metadata.

Limits: 32 connections, 16 admitted requests, 32 headers and 8 KiB parser buffer;
request/response bodies at most 4 MiB + 64 KiB; header/body reads 15 s, stalled
writes 5 s, graceful connection close 6 s, client exchange 30 s. Request leases
cover actual native dispatch and response IO. Exact `Host: zerogravity.local`,
origin-form paths, supported methods and every-Origin rejection precede dispatch.
Peer failure does not close host admission. Shutdown closes admission, joins IO
and admitted dispatch, then releases discovery ownership; Service shutdown remains
the caller's independent responsibility.

### Current bounded control events

Register `connection.observation_start().await?` before reading authoritative
owner snapshots, then call `connection.events(cursor).await?`. Both use the
original restricted adapter and Service ring. `Info.events` advertises frame/page
and heartbeat/idle limits; a version-1 peer without that optional field remains
connectable for JSON, while the stream helper refuses unavailable event support.

The `after` token is the canonical decimal Service ID, a dot and canonical next
sequence. Missing, malformed, duplicate or unknown query fields, percent encoding,
`Last-Event-ID` and request bodies refuse. The original adapter validates cursor
identity, future positions, grants and Service state before a 200 response.
Opening refusals use the same JSON `ErrorInfo` envelope and native status.

Each `event: observations` carries the exact original `ObservationPage` as JSON
`data`, with its `next` token as SSE `id`. An initial page is always delivered;
thereafter original pages with events/gaps and empty five-second heartbeat pages
advance only their native cursor. Full-width counters/identities remain decimal
strings. `missed` is the original ring gap and requires owner resnapshots; streams
add neither publication coverage nor an event/replay store. Register before fresh
snapshots again when recovering coverage after gaps or reconnects.

`ObservationStream::next()` returns canonical owned page JSON; `next_page()`
decodes the original typed `ObservationPage`. An unsupported typed event ends that
reader without advancing its delivered cursor. `cursor()` advances only after
delivery of a complete validated page, including the buffered first page. Cancelling a pending `next()` preserves parser progress and that cursor.
Drop or `close(self)` releases only that caller's socket/body/HTTP driver; there
is no detached client driver and no cancellation of accepted operations. Reconnect
is explicit from the last delivered cursor and never resubmits a command.

Terminal `event: error` contains the original safe `ErrorInfo` without an ID,
then closes; host closure uses `host_closed`, while Service closure retains its
native refusal. The consumer returns a terminal error once, then `None`.
Unexpected EOF and an idle deadline are interruptions, not successful completion.

Each encoded frame is at most 64 KiB, with at most 64 events per original page.
The raw-byte guard bounds incomplete/multiline frames before the SSE library
parser. Streams share the existing 16 request leases and 32 connection slots:
16 streams exhaust request admission until one closes. The host polls at 100 ms,
drains available pages promptly and writes empty heartbeat pages every five
seconds. Opening has a 30-second deadline through the first page; established
reads allow 15 seconds per complete frame, with no 30-second stream lifetime.
Existing five-second stalled writes, joined native dispatch and six-second
connection shutdown remain authoritative. No additional producer queue is added.

### Current request-scoped foreground runs

`ControlClient::run(RunRequest).await` returns a non-cloneable `ControlRunStream`
through a direct adapter or authenticated native attachment. It shares the original
bounded request validation and model/task resolution with `Command::Run`, then
consumes the original foreground `RunStream`. The existing `run` and
`private_details` grants are both required before submission because this reader
returns inference text. No operation record, collector, replay queue or run store
is added; explicit `Command::Run` keeps its Service-owned retained lifetime.

`POST /zg/v1/runs` uses the existing closed context/request envelope and checks
pinned Service identity and immutable grants before admission. Optional `Info.runs`
advertises support; an older version-1 host remains usable for control requests
without implying foreground support. The first SSE frame is `accepted`, containing
an exact `RunRef`: original Service and initial request identity, final output model
and optional task. The reference is captured before a serial task can advance to
another stage. Subsequent `text` frames carry ordered native text deltas; `done`
carries the original complete `RunOutput`, including usage and finish reason.
`error` ends the stream with the existing safe native error. EOF without a native
terminal is an interruption. Heartbeats carry no output or replay position.

The stream exposes `reference()`, `next()`, `result()` and `close(self)`. Its complete
terminal result remains caller-owned. Cancelling a pending read preserves parser
progress. Closing or dropping the owning stream requests cancellation through the
original receipt; it does not prove physical retirement. There is no automatic
reconnect or resubmission after a lost acceptance or interrupted stream.

**Collected runs** require `Info.runs.collected == true` (absent means false).
`POST /zg/v1/runs/start` accepts the same request and requires the pinned grants.
The original Service collector reserves capacity before inference submission
and drains the nonstreaming receipt independently of the caller. The response
owns its foreground `RunHandle`; `started` carries `{reference, cancel_token}`,
followed by heartbeats and one `done` or `error`, never text deltas. The attached
SDK drives only this bounded terminal transport on its Tokio runtime. Dropping a
pending `result()` wait does not stop collection or discard a partial frame.
Dropping the owning handle closes the response and requests cancellation.

`POST /zg/v1/runs/cancel` requires the exact pinned Service and grants, full
original `RunRef` and response's private 128-bit token. Its bool reply says
whether cancellation reached a live completion. Even a `true` acknowledgement
can race genuine completion. Only `result()` establishes the delivered terminal;
transport loss is not a native outcome. One additional cancel-only request permit
keeps the control reachable when all ordinary requests are busy; the global
connection ceiling still applies. No retained Run operation, result lookup by ID,
automatic retry, or physical retirement claim.

Admission retains the existing 1 MiB input/result and 65,536-token adapter maxima.
Run frames are bounded at 8 MiB to accommodate JSON escaping of a complete native
result; observation frames retain their independent 64 KiB limit. Both reuse the
same bounded SSE parser and request-owned HTTP driver. Opening, heartbeat, idle,
stalled-write and shared request/connection limits remain bounded. On the streaming
route the server pulls from the receipt as response IO advances; host closure and peer loss
release that request owner while the original Service remains independently owned.

### Remaining route and lifecycle targets

The broader table below includes target vocabulary. Current routes are `/info`,
`/queries`, `/commands`, `/events`, SSE `/runs` and `/runs/start`, and scoped
`/runs/cancel`; JSON terminal-only runs, durable reconciliation and artifact routes retain
their actual consumer prerequisites.

| Route family, under `/zg/v1` | Contract |
| --- | --- |
| `GET /info` | Stable service identity, live epoch, API compatibility, actual capabilities, limits and retention. |
| `POST /queries` | Bounded typed read/inspection/browse request → typed result/page. No arbitrary expression language. |
| `POST /commands` | Closed typed mutation → completed result (200) or accepted operation (202), with command identity and durability. |
| `GET /operations/{id}` | Authorized status plus bounded terminal result/reference; pending, expired and unavailable remain distinct. |
| `POST /operations/{id}/cancel` | Idempotent cancel request through the original operation; terminal outcome queried separately. |
| `POST /runs` | Request-scoped native inference; JSON terminal result or SSE events plus terminal outcome. Uses original admission/receipt. |
| `POST /runs/start`, `POST /runs/cancel` | Collect on the original Service; cancel by exact response capability, not request ID alone. |
| `GET /events?after=...` | Native bounded observation stream; cursor/retention/gap rules above. Snapshot handoff uses the typed observation query. |
| `POST /artifacts`, `GET /artifacts/{id}/bytes` | Explicit bounded streamed import/read, with content identity, length/integrity checks and supported ranges. No large base64 control payloads. |

A run SSE response begins with acceptance containing its exact RunRef. Attached start returns a handle to the terminal-only response, not an incremental text collector. If transport fails before acceptance arrives, its closure cancels that request; do not blindly resubmit inference.

Routes expose the same typed handlers as direct Client. Do not hand-maintain an API per frontend. Native streaming disconnect requests cancellation only for its request-scoped run; disconnecting a command wait/observer does not cancel accepted service-owned work. Explicit background inference is a command with a supervised collector. A client run handle identifies the original request even when its output is collected asynchronously.

Target durable command example, after the identity/compatibility check; this broader envelope is not the current four-route control transport:

```json
{
  "command_key": "activate-norm-study-1",
  "context": {"service_id": "service_1", "epoch": "epoch_8"},
  "kind": "activate",
  "arguments": {
    "binding": "assistant",
    "prepared": {
      "service_id": "service_1",
      "epoch": "epoch_8",
      "id": "prepared_42"
    },
    "expected_generation": "12",
    "boundary": "new_requests"
  }
}
```

Require the observed service identity/epoch on live mutations, carried in the typed request context; stale references refuse before effects. Durable command reconciliation checks stable service identity and command key first, so an accepted pre-restart command can still be queried. Use one documented ErrorInfo projection with suitable HTTP statuses; 202 means accepted, never completed.

Bound message/body/page depth and size, outstanding requests, wait deadlines, stream buffers and artifact storage with service limits. A command/operation observation deadline ends only that wait and does not cancel accepted service-owned work. Request-scoped run deadlines and disconnects follow their declared cancellation scope. Never automatically retry a mutation under a fresh key.

### Local ownership and authentication

Use the existing private XDG runtime namespace, owner-only socket/directory permissions and OS peer credentials. Verify the expected owner; authenticated service descriptions are not proof by display name. Restricted adapters receive native grant contexts, not authority from submitted principal strings. Attached filesystem paths name the service host; importing local client data is explicit.

On macOS the same native owner uses a local owner-private APFS directory,
exact entry spelling and verified absence of extended ACLs on its directory
and lifetime lock. Darwin socket bind/connect is relative to the pinned
directory on a joined thread with a thread-local cwd; no process-wide cwd
mutation or pathname reopening. Peer UID authentication and all native
protocol admission remain shared. When XDG_RUNTIME_DIR is unset, macOS
uses its OS-selected private per-user cache base for the runtime namespace;
an unsafe explicit override refuses.

Hold one instance lock throughout discoverable host lifetime. Bootstrap probes/creates under this ownership protocol. Only established absence allows embedding; starting, busy, unresponsive, unauthorized or incompatible owners return their actual state. Clean a stale socket only while holding the lock and verifying its ownership. Embedded Service construction itself opens no socket: only a process host explicitly publishes discovery/attachment.

`Endpoint::bind()` reserves the original checked listener and lifetime lock before
Service construction. The opaque `BoundEndpoint` is consumed by
`Server::serve_bound`; publication rechecks its pinned directory, named lock and
socket identity. A process takes `BoundEndpoint::ownership()` before constructing
Service and retains that `EndpointOwnership` through joined Service cleanup,
including failed publication. `RunningServer` also retains the original lock after
its transport task ends. Its borrowed `stopped()` wait is cancellation-safe;
`request_shutdown()` closes transport admission without releasing ownership.
These are views of the same file lock, not another discovery authority.

### Foreground control process modes

On Linux and macOS, CLI `native` adds `zerogravity daemon`; CLI `mcp` adds
`zerogravity mcp --stdio` and includes native attachment. The product `all` feature
includes both. A daemon always reserves its endpoint before building Service and
stays in the foreground. Select `--endpoint PATH` or `--instance NAME`; the default
instance is `default` in the existing private XDG runtime namespace.

MCP defaults to attach-or-embed over that selected endpoint. Only an initial
`NotFound` or `ConnectionRefused` permits trying the original endpoint binding;
that binding repeats live-owner checks under the exclusive lock. A concurrent
startup may return `endpoint_busy`. Authentication, version, protocol, unsafe path,
capacity and unresponsive-owner failures never construct another Service.
`--connect PATH` only attaches; `--embedded` constructs a private Service without
resolving or publishing an endpoint. Neither mode changes another host's authority.

New hosts observe by default. `--allow` explicitly selects supported original
Grants fields; `--config`/`--profile` selects their fixed native management context.
Host-creation policy flags, including `--offline`, refuse attachment rather than
silently configuring or attenuating a foreign host. Acquisition grants remain
default-denied. With native acquisition support, explicit `--allow
preview_acquisition,acquire` installs the trusted AcquisitionContext on the already
resolved host cache root. Read the existing cache metadata disk limit, or use the
existing native default only when it is absent; bootstrap creates no cache.
`--offline` conflicts with `online_sources` or `acquire`, while offline preview
remains available. An uncompiled acquisition host refuses those grant flags.
No unrestricted local-path grant is added. Startup loads no model or model weights.

MCP stdout carries protocol data only; process diagnostics use the existing
Service stderr policy. Nonblocking stdio and a bounded input pump turn process
cancellation into EOF, then join the existing MCP handler/subscription owner.
The process closes native admission, joins the original Service and native host,
then releases endpoint ownership. A peer closing an attached MCP connection leaves
its foreign Service alive. Native task failure and failed startup retain the lock
until owned Service cleanup completes. No detached daemon is created.

### Native UI attachment and serialized bootstrap

On Linux and macOS with `native`, bare `zerogravity`, `zerogravity tui` and `zerogravity web`
use the same serialized endpoint selection as MCP. `--endpoint PATH` and
`--instance NAME` select automatic attachment or reserved embedding; the default
is the private `default` instance. Only verified absence permits reservation and
Service construction. Explicit `--connect PATH` never embeds; `--embedded` never
resolves or publishes an endpoint. Builds without native attachment keep embedded
UI behavior and accept explicit `--embedded`.

The UI process reserves before constructing Service and retains original endpoint
ownership through presentation exit, native transport failure and joined Service
cleanup. One process-owned Tokio reactor drives native IO; the existing synchronous
presentation and action workers use its handle. A newly embedded UI retains its
full local Client while its published native endpoint defaults to observe-only;
`--allow` adds only explicit remote grants. Host configuration, profile, offline
and grant flags refuse an existing Service. Attached startup reads no client-local
configuration or cache and acquires no model payload.

Attached TUI Home/Running observe the original portable control snapshot and exact
model registrations. Prompt/run and unload reuse the existing shared Actions and
ControlClient, original foreground receipt and retained management operation.
Serve observes the original listener and dispatches supported start/stop through
fixed grants, the exact ready model and full Service/generation/address reference.
Unknown lifecycle/phase values refuse; unavailable source, placement or memory
facts are not reconstructed. Attached Models reads original CacheInventory pages
of at most 32 entries with exact digest Next/First cursors. Portable rows retain
host route/refusal, payload and exact byte facts without local source inspection.
Devices reads original DeviceInventory facts and remains read-only. Both use the
existing joined cold reader, separate from periodic runtime/token observations;
superseded reads cannot replace a newer page, and failures clear affected rows.
Typed potential mutations publish a terminal revision through the original shared
Actions owner, so TUI-opened Web effects invalidate the same cold views. Read-only
preview/inspection and run/token activity do not trigger inventory scans. Cache
changes from other client processes require explicit Refresh; original runtime
owner/phase observations still invalidate affected pages. Deliberate reader exit
ignores read failure while preserving a failed worker join/panic as cleanup failure.

Configured and exact cached load/load-and-run reuse the original LoadConfigured
consumer below: fixed host policy, no execution override or implicit acquisition,
preflight output authority and exact returned model references. Cache inspect,
verify, alias, removal preview and confirmed apply use the shared native action
adapter, immutable grants and advertised commands. Forms capture exact digests;
refresh/page changes invalidate stale selection-bound controls. Native reader/
reference checks and retained operation results remain authoritative. Busy,
referenced and incomplete outcomes remain failed actions, never successful removal.

The Discover shelf observes SourceInventory independently of cache authority. Open
browses a configured local source or curated provider page; provider search and
pinned repository inspection require explicit input and the original online grants.
Only an observed remote repository is inspectable; local entries are read-only.
Staging a selected pinned file is separate from inspecting its metadata. The Actions
ticket identifies the native result; publish only while its Service, observation
revision and initiating row still match. Back restores the observed parent list,
selection and local filter without I/O; Refresh invalidates history and reads the
source inventory, never the last online request.

Manage sources uses the same `ReadSources`/`ReplaceSources` operations as Web.
The TUI keeps the typed native observation with its draft; only Web encodes the
32-character observation token. Explicit save revalidates the original host
document, restoring omitted local roots by original name/kind. A conflict does
not rebase the draft or replay the save. No client-local configuration is read.

Models → Transfers pages `PartialInventory` by position, not by checkpoint key;
repeated keys retain their positions. Entries have no download-control authority.
Downloads observes the original `DownloadView` independently of local acquisition.
An explicit pause/resume/cancel addresses the displayed `DownloadRef` through
`ControlDownload`; it neither occupies nor cancels the acquisition action slot.
A command acknowledgement is not a new status or a terminal operation result.

Downloads also accepts an explicit `AcquisitionRequest` draft without inventory
or local acquisition support. Discover may prefill an exact host catalog target
or an unheld pinned file; neither selection nor editing admits work. Offline or
explicit online preview uses `PreviewPull`; an unresolved offline preview cannot
pin files. Confirming an immutable selection uses `Pull { consent: true }`.
The host validates its recipe, payload holds, limits and cache. The retained
operation identity is distinct from the published selector and live download ID.

Profiles pages the original `ProfileInventory` through the cancellable cold
reader; listing has no retained operation. Opening a selected name uses
`ReadProfile` through Actions. Config projects only safe settings from that
specific retained host observation, never a client path or raw YAML. Copy,
validate, set/unset and confirmed removal refer to the original `OperationId`;
create uses a new host name. No activation or raw replacement. Without trusted
named-profile support, this does not turn fixed-host `@active` authority into
sibling access. Logs show client actions, not host history. Opening Web from
TUI shares its control and action slot.

A bounded, coalesced TUI observation worker keeps native reads off terminal input.
Exit restores terminal state, cancels and joins observation, then joins the original
action workers. Losing an attached UI cancels only its foreground receipt; accepted
management remains Service-owned. Transport loss or replacement Service/grants
invalidates controls without adopting stale references or replaying mutations.

Attached Web authenticates and obtains the original snapshot before binding its
browser listener (default `127.0.0.1:8080`; `web --listen` may select an interface,
a wildcard or port zero). Numeric Host and Origin follow the accepted connection's
local destination, not the wildcard; the independent browser bearer and original
native grants still apply. The signal owner spans discovery and UI lifetime;
closing this UI never retires its foreign Service.

The bounded `ControlSnapshot` query requires `observe` and advertises
`Capabilities.control_snapshot`. It projects original runtime status, exact
registrations, lifecycle/performance and basic capability facts, plus the existing
owned scheduler observation. Its metadata uses the existing management byte bound.
No SourceIdentity, executable handle, raw configuration path or private failure
cause crosses this observation boundary. Counters remain sampled original facts;
missing capability/memory/placement data is not a zero or a fabricated claim.

Attached Web uses its original browser-safe projection, bearer/Origin checks and
shared Actions/Response slot. Available workflows are loaded-owner observation,
configured/cached-selector load and load-and-run, foreground invoke (run plus
private_details), exact unload (manage_models), and fixed-host allowlisted settings
(manage_settings plus private_details and an advertised configuration context). Settings keep the original retained operation
ID as their optimistic observation; the UI neither reads local configuration nor
reconstructs a ConfigFile authority. Host YAML is filtered through the existing
safe policy-field projection. Attached Models and Devices use the cold queries
below. Existing native cache maintenance is projected through the same action
slot. Source/catalog observations and browsing use the same fixed host below.
Named profile inventory and lifecycle use the original Settings boundary below.
Listener inspection and exact start/stop use the original native owner below.
Explicit acquisition preview/pull use the original native boundary below.
Raw configuration replacement stays unavailable. A named profile can supply
prompt settings for one explicitly submitted foreground run, as described below. Cold partial checkpoint
inventory uses the same fixed-host boundary described below.

`ManagementCommand::LoadConfigured { source, require_single }` requires
`manage_models`, a fixed host configuration and an absolute cache root, plus
compiled canonical loading support. Hosts advertise `load_configured` only when
these prerequisites hold. `source: null` or blank selects the trusted host document
routes; explicit text accepts the existing cached/catalog selector grammar with
optional `ID=MODEL`, refusing local paths and URLs. The request accepts no client
configuration path, cache root or execution overrides. Raw `LoadModel` retains its
existing contract.

`Client::load_configured_routes(target, cache_root, source, require_single)` records
one original supervised Load operation. It requires an empty runtime route set,
captures one host document snapshot, resolves original run/serve policy, and uses
the original no-acquisition planner and loaders. The explicit root reaches cold
selection, GGUF geometry, GPU cache options and final declared loading without
changing process environment. Existing source binding, payload holds, admission
and atomic publication remain authoritative. The bounded retained result contains
exact `Models` references; no alternate runtime or operation store is created.

Attached plain load requires observe plus manage_models and the advertised
capability. Load-and-run also checks run and private_details before any load
side effect. It requests `require_single: true`, rejecting multiple configured
routes before source preparation/publication, then invokes the exact returned
registration without alias lookup. Per-request backend/device changes refuse;
this consumer applies host policy. Explicit cancel forwards to the original native
operation; UI exit detaches accepted load observation and skips a following run.
A completed load remains with the Service across Web exit/reconnect.

`Query::Listener`, its result and original `StartListener`/`StopListener`
requests are portable without local serve support. Actual hosts still advertise
`listener_inspection` and listener management commands only when serving is
compiled; unsupported direct dispatch returns `serve_not_compiled` after grant
checks and before admitting an operation. MCP direct schemas exclude unsupported
listener execution, while attached schemas intersect the peer's actual support
and immutable grants, including original cancellation.

Attached Serve inspection uses `ControlSnapshot.serving` and requires observe,
independently of manage_listeners. It exposes original state and full
`ListenerReference { service_id, generation, address }`; IDs remain exact decimal
browser strings. The current snapshot does not identify exposed model scope,
authentication, limits or metrics; the view never invents those facts.

The browser's separate `start_listener` action requires a selected ready alias
and registration plus a numeric IP:PORT (default 127.0.0.1:0). The action
worker resolves the exact original ModelReference and submits native StartListener;
it accepts only a Listener outcome matching that model, Service and requested
binding (port zero permits the kernel-selected port). Explicit network binds
are supported. Inference credentials are supplied by the trusted host, never by
browser input or the Web control bearer; default ingress and disabled private
error details remain unchanged. There is no implicit model load.

`stop_listener` requires confirm=true and the complete reference captured when
confirmation opens. Preserve its address even for a listener created by another
trusted native consumer; stop opens no new socket. Native dispatch checks the
original Service, generation and address, and the original stop operation joins
the listener. Only Done establishes successful stop; loaded model owners remain
independent. Both actions require observe/manage_listeners plus the corresponding
advertised command. Embedded browser start/stop retain their existing behavior.

Original Actions and native operation owners handle cancellation, retained results,
lost receipts and detach. Native failures use a safe generic message; transport
uncertainty is explicit and never triggers mutation retry. Browser/Web retirement
does not stop accepted listeners or the foreign Service. Service shutdown still
joins the original single listener slot. No listener, result or run store is added.

Attached acquisition uses separate `preview_acquisition { request, offline }`
and `acquire { request, consent }` actions, leaving embedded pull and download
controls unchanged. Both require observe and the actual advertised command;
preview/acquire grants remain independent, and online preview additionally needs
online_sources. Select exact HF/GitHub files, a GGUF filename tag when the host
advertises `acquisition_quant`, or an exact catalog target. Browser input cannot
choose a transport, credentials, cache root, limits, filter/release selection or load.
Repository acquisition requires an immutable 40-hex revision and explicit true consent.

The shared action result carries `acquisition: { operation_id, kind, value }`,
with exact Service/sequence decimal strings, the original safe preview/acquired
metadata and decimal byte counts. Validate result shape, pin and exposed source
identity against the admitted request. Missing private paths or totals remain
unavailable. An acquired selector identifies the original host cache context;
it grants no automatic loading or observer-local cache authority.

UI selections only populate a draft. A resolved preview may supply a
pin only while its exact request, completed receipt and current draft still match.
Confirmation snapshots the complete request; edits and disconnection invalidate it.
Preview is not a permit: independently complete immutable requests and explicit
catalog targets remain confirmable without preview or inventory grants. Unresolved
offline metadata supplies no pin and cannot make a floating revision acquirable.
Known holds disable UI acquisition; original native checks remain authoritative.
Exact file/subfolder bytes survive selection and submission. Native cancellation,
retained outcomes and observer-only detach/reconnect use the existing owners.
Live transfer observation and controls use the separate original-owner projection
below; acquisition still performs no implicit load.

`Query::Download {}` observes the original current or last terminal download slot.
Portable `DownloadView` carries an exact `DownloadRef { service_id, id }`, original
phase/status, optional private source/path facts and bounded progress metadata.
This is not a retained acquisition OperationId or a cold partial checkpoint key.
A replacement transfer supersedes this view; no additional history store is added.

Observation requires observe and actual host acquisition support. The independent,
default-denied control_download grant permits service-wide pause/resume/cancel of
that exact original slot. `Command::ControlDownload { reference, command }` checks
Service identity and original live state, then invokes the existing control owner
directly. It does not queue behind the occupied pull worker or create a retained
management operation. Stale/terminal/state-conflicting native controls return
409 `download_conflict`; closed Service remains 503 `service_closed`.
`DownloadControlled(reference)` acknowledges only that control request. PauseRequested is distinct from the executor's Paused state;
publication, checkpoints, transaction holds and cancellation remain native-owned.

Attached browser input keeps `kind: download`, exact decimal `service_id` and
`operation_id` (the native download id), and pause/resume/cancel. Embedded input
keeps its local id without a Service field. Attached counters and rates use decimal
strings and BigInt arithmetic; no network throughput or recovery guarantee is
inferred from logical progress/checkpoint observations. Download query failure
produces a transfer-specific warning while other live facts remain available.
Original DownloadChanged events refresh live views; only terminal/cache effects
refresh cold inventory. Controls do not replace the Web action receipt, and browser
retirement/reload/reconnect neither cancel the owner nor replay a request.

Explicit daemon/MCP `--allow control_download` enables only this authority; it
needs compiled acquisition support but no new AcquisitionContext and creates no
cache. Offline hosts may control existing work without acquiring anything. Both
capabilities and wire DTOs remain usable from unlike-feature native/MCP clients.

`Query::ProfileInventory { after, limit }` requires observe/manage_settings and
a trusted named profile namespace. Portable `ProfilePage { entries, active, next }`
contains safe names and the immutable host-selected name. Defaulted
`Capabilities.profile_inventory` reports actual host support; MCP discovery
intersects it with fixed grants. Validate the original profile-name grammar for
an exclusive cursor and limit 1–64 before IO. Reuse `configuration::profiles`,
including its 4,096-entry whole-directory bound and missing-root behavior, then
sort all names, including synthetic default, lexically before paging. The shared
256 KiB response bound applies. Each page is a fresh sample and creates no
operation, retained inventory or new store.

Only `ConfigurationTarget::profile_name()` proves namespace selection. Derive the
root according to default/named layout, reconstruct `profile_in(root, name)`,
preserve require-existing policy and require exact target equality. An arbitrary
portable document gains no sibling authority, even at the same path. The active
name resolves to the original configured target; other names use original
profile construction. Inventory never changes the selected host policy.

`ReadProfile`, `CreateProfile`, `CopyProfile`, `ValidateProfile`,
`UpdateProfile` and `RemoveProfile` require manage_settings and the trusted
namespace. Observed actions require the same Service identity, Settings kind,
retained success and exact namespace/target/missing-file policy before admission.
They use original Settings operations and `ManagementOutcome::Settings` or Done;
private_details still governs returned contents. Copy preserves original relative
model/sidecar/audit source anchoring across default/named directories. Set/Unset
reuse original Settings change validation, hidden local-root authorization and
exact-byte optimistic conflicts. Removal passes the immutable host configuration
to original Settings, protecting default and the selected host profile. There is
no activation, raw replacement or additional operation/result store.

Attached Profiles accepts only an optional safe `after` name, fixes the native
page at 32 rows, and returns `profiles, active, after, next, attached`. Duplicate,
unknown and malformed parameters refuse. First/Next/Refresh and current-page
search retain the existing bounded cold-read slot. Embedded inventory preserves
its original behavior. Explicit `/zg/control/config/<safe-name>` reads project
only allowlisted policy rows. The one retained observation binds selector, exact
bytes and existence; a successful target switch invalidates prior authority even
when two documents have identical bytes. `@active` keeps its original fixed-host
ReadSettings/UpdateSettings path independently of profile inventory availability.

Web lifecycle actions additionally require observe/private_details and advertised
host support. Original action workers forward cancellation and observe native work;
the original Service owns accepted operations across browser receipt loss or Web
detach/reconnect. Invalid YAML/schema retains
the native observation with no rows and a safe warning so validation/removal stay
available; original invalid-UTF-8 refusal is unchanged. Inactive reads, edits and
theme drafts do not alter host presentation, chat policy or future-action
selection. Private values, paths, comments, prompts and model graphs remain
filtered. Successful local mutations invalidate configuration views; validation
does not. External Settings events keep their original models-only invalidation
to avoid observation feedback loops; explicit refresh/resync samples external
profile changes.

**One run from a named profile.** In attached TUI or Web Config, explicitly
open a prompt draft for one observed ready registration. Bind it to the original
Service, exact alias/registration and reviewed named Settings observation. Only
`run.task.raw` and `run.task.max_tokens` supply values; show chat/raw and the
token count before submission. Never import a stored prompt, route, backend,
device, listener or resource policy. Opening or cancelling a draft does not run.
On send, the ordinary Actions worker requires the original profile grants and
`run`, checks the token count against both native and scheduler limits, and
uses `ValidateProfile { observed }` to check the original document's existence
and bytes. A stale or expired observation, unsupported limit or replaced model
cannot fall back to another document, count or registration. After validation,
submit the existing exact-reference `RunRequest` once. The original foreground
receipt owns cancellation and completion. Later edits cannot affect that run.
Web returns a per-read `run_defaults.snapshot` for this action. It expires
on the next document read, even of identical bytes; the separate editor token
still describes content. Browser inputs cannot supply run defaults or native
Settings IDs. No new native command, global selection or replay is involved.
`Settings::activate` remains validation, not a switch of host policy.

`Query::CacheInventory { after, limit }` requires observe plus maintain_cache and
an absolute fixed host cache root. Its portable `CachePage` contains safe cache
entries and an exclusive digest continuation. Validate the canonical 64-character
lowercase hex cursor and limit 1–64 before IO. Each read uses the original cold
metadata owner, preserving its total 64-snapshot/16 MiB inventory refusal and the
shared 256 KiB response bound. Missing roots return the original empty observation;
missing context never selects a process or client default. Listings verify no
payload and retain no model, source lease or operation. Host `cached_route` supplies
candidate/refusal facts; actual loading revalidates source, policy and admission.
Provider/repository/revision labels remain sanitized even with private_details.

`Query::PartialInventory { offset, limit }` also requires observe/maintain_cache
and the fixed absolute host root. Portable `PartialPage { entries, next }` contains
only `PartialEntry { key, bytes, total }`; exact u64 values retain the existing
native wire codec. Defaulted `partial_inventory` advertises actual cache/Linux
host support and participates in the same MCP grant/capability intersection.
Offset 0–4096, limit 1–64 and checked arithmetic are validated before IO. Each page
calls the original `ControlPlane::cached_partials`; its entire canonical walk,
4,096-record cap, 4,096-byte per-record bound, ordering and any read/parse refusal
remain authoritative. The shared 256 KiB management response limit still applies.
Missing roots produce the original empty observation without creating a cache.

These are cold records, not authenticated payload prefixes, inactive attempts or
recovery permission. Keys can repeat across attempts and are neither snapshot
selectors nor live download IDs. Preserve every duplicate in original key/byte
order; `next` is a positional offset into a fresh observation, not a retained
snapshot token. Concurrent changes can repeat or omit records between pages.
No operation, store, owner-lock probe/creation, payload revalidation, repair or
source admission is added; original secure file reads retain their own binding
and nonblocking shared-file-lock checks. Actual recovery still requires explicit
original acquisition intent and original binding, validator, ownership, admission
and prefix revalidation.

`Query::DeviceInventory {}` requires observe and returns the original cold host
observation time, device IDs, class/vendor/backend facts, capacity/availability and
provenance/exclusion. Unknown values remain absent; no allocation or execution
permit is implied. Device counts and response bytes are bounded; timestamps use
checked u64 conversion and the existing exact wire codec. Cache, partial and
device inventory DTOs remain decodable without local cache/model execution
features. Defaulted inventory capabilities report actual host support and gate
attached MCP discovery and browser views.

Attached Models requests 32 rows per native page. Its existing inventory endpoint
accepts independent optional `after` (canonical digest) and `partial_offset`
(canonical decimal 0–4096), never a root or page limit. Duplicate, unknown and
malformed parameters refuse. The response retains `partial` and adds
`partial_available`, `partial_offset`, `partial_next` and `partial_warning`.
Offsets and byte counts are decimal strings; absent continuation is null. A
partial-specific native failure returns an empty partial page and a separate safe
warning while already observed cache/source rows remain visible; it never
silently drops malformed records. Unsafe canonical tree failures retain the
original cache reader's own refusal.

Local cache and attached Transfers have independent Next/First controls. Cache
selection goes through existing LoadConfigured/run grants. Transfers uses each
row's position before filtering to distinguish duplicate keys, renders exact sizes
with BigInt and exposes no resume, cancel, remove, load or acquisition action.
The view describes fresh sampling and unverified metadata. Devices is read-only. Shelf entry, explicit refresh, relevant original cache/model
owner events and observation gaps refresh cold views; generic request/token
activity does not. Page changes and invalidations retain the original bounded
cold-read slot. Owner invalidations reset both cursors; captured request revisions
prevent a page result superseded by refresh from being published. Shelf/credential
changes abort old reads and discard late responses. No inventory store is added.

Attached cache maintenance uses the existing portable InspectCache, VerifyCache,
AliasCache and ReclaimCache commands and Cached/CacheAlias/Reclaimed outcomes.
Execution remains cache/Linux-gated and uses only an absolute fixed host root.
Observe plus maintain_cache and the host's advertised command are required by
Web. Direct and attached MCP discovery intersect actual host capabilities; no
local cache execution is needed merely to encode an attached request.

The browser accepts only exact digests and validated alias names. Removal needs
explicit confirm=true; its preview is advisory, bound to the returned digest and
current receipt, and cleared when selection/inventory changes. Original apply
rechecks readers and canonical references. The latest bounded Web receipt projects
only the safe cache outcome subset. Busy/referenced/incomplete are failed UI
outcomes, preserving typed status and any partial-work report; only dry_run or
durable reclamation establishes its corresponding success. Unknown/mismatched
outcomes refuse. Verification does not turn later metadata listings into verified
payload observations. No new cache, operation or result store is introduced.

Browser disconnect leaves the shared action worker running. Explicit action cancel
requests native cancellation. UI shutdown detaches management observers without
cancelling accepted host work; foreground stream close requests original receipt
cancellation and reports an unobserved outcome rather than inventing a terminal.
Transport loss and a replaced Service/grant context refuse without replay or silent
reconnection. Plain embedded Web and TUI retain their existing behavior.

TUI/Web attach-or-embed, exact loaded-owner/listener controls and owned SDK
model handles use the original Service. Collected foreground handles keep cancellation
separate from terminal delivery. Artifact streams remain open.

Remote HTTPS and credentials are explicit later configuration; default native attachment remains local. Browser-facing endpoints retain origin/CSRF and safe-projection rules. Distinct instance names do not coordinate GPU memory: shared-device processes need original parent-authoritative envelopes or disjoint devices.

`Query::SourceInventory {}` requires observe/manage_sources and a fixed host
configuration. It reads the original SourceSnapshot without an operation record
or local directory scan, then projects original curated entries and MODEL_TARGETS.
Portable DiscoverySource fields are name/kind/enabled/configured; no scope crosses
this boundary even with private_details. CatalogEntry carries original task/layout/
source/execution status, repository, payload hold and note, with no recipe or permit.
Sources, catalog and each curated list are capped at 64; the existing 256 KiB
management metadata bound applies. Missing host context never selects local defaults.

Defaulted source_inventory/source_browse_online capabilities report actual context,
grants and compiled support. Source command advertisement requires fixed configuration.
Online metadata additionally needs immutable online_sources and acquisition/Linux
support. MCP query discovery intersects these same native capabilities.
The optional typed `BrowseSources.query.expected_kind` binds explicit TUI online
search/pagination to the selected provider. Resolve name and compare kind on the
same configuration snapshot used for dispatch. Never retry without a supplied
pin. Optional repository search facts are bounded observations from the original
response, not selectors or acquisition sizes; omit them for local/redacted entries.

Attached Models combines independently authorized cache and source observations;
source-only grants need no cache context. Discover exposes read-only host sources
and catalog, plus local folders, curated recommendations and a separate explicit
online search. Selection/refresh performs no network discovery or acquisition.
Existing BrowseSources records the original Service operation; the Web adapter
matches every returned request field and source kind, filters local locators, and
replaces private failures before presentation/logging. Requests bound page/cursor
before the action slot. These read/browse paths add no client path, source-edit
or file-listing authority.

The existing latest Web receipt retains one page. Lost browser receipts recover
that same action; Web exit detaches accepted management work, explicit cancellation
targets its original operation, and reconnect never resubmits it. Successful native
Sources/Settings events and ring gaps invalidate cold inventory; Browse/token/request
events do not scan it. Routine live snapshots preserve pending/results, while a
new cold observation clears stale source pages.

Attached source management separately requires observe/manage_sources/private_details
and advertised read_sources/replace_sources with fixed host context. The existing
Actions slot submits ReadSources and exposes safe rows plus the exact retained
OperationId as 32 lowercase hex characters (Service and sequence u64 halves).
Remote scopes remain validated editable metadata; local scopes are always omitted.
No browser/server snapshot registry or additional SDK command is introduced.

Browser replace_sources accepts that original observation and at most 64 SourceEdit
rows, rejecting unknown fields, malformed IDs, invalid names/scopes and supplied
local paths before admission. The Web adapter retrieves only the original successful
Sources outcome and restores hidden local roots by exact original name/kind.
New/renamed local sources and local/provider conversions refuse. Original
ReplaceSources receives the same observation ID and enforces target identity and
exact configuration bytes; foreign, wrong-kind or expired observations cannot
trigger automatic rereading or rebasing. Removing a definition changes only the
configuration, preserving acquired snapshots, aliases, transfers and source files.

Manage sources stages changes until Save changes. Its pinned observation/draft and
pending receipt are independent of browse pages and cold inventory refreshes,
including invalidations emitted by the ReadSources operation itself. Failed or
unobserved saves retain the draft; explicit Refresh sources replaces it. Successful
native replacement closes the editor. Cancellation and Web exit reuse original
cancel/detach behavior, and private failures are filtered before browser logs/results.

Portable `ManagementCommand::InspectRepository { locator, offline }` and
`ManagementOutcome::Repository(discovery::Repository)` reuse the original pure
File/Repository DTOs. Only acquisition/Linux hosts execute the command; fixed host
configuration and manage_sources/online_sources/private_details are required.
The existing command list advertises actual support, including to attached MCP.
Operation lookup/cancel enforce the same grants. No acquisition grant or cache
context is implied; offline requests refuse before HTTP.

Execution retains the original Sources repository operation, provider pin/tree
resolver, metadata-only transfer admission and bounded retained outcome. The
existing trusted AcquisitionContext may supply its optional HttpTransport; default
execution retains original fixed-provider HTTPS/credential ownership. Wire input
cannot replace endpoints or transport. Original 4,096-file and resolver metadata
limits remain; the 256 KiB control bound refuses a complete oversized result without
truncation or a second inventory store.

Attached Discover requires observe and advertised source_repository support.
Browse files or an explicit provider repository locator requests inspection; cold
inventory/status reads never do. Browser input excludes local paths, object URLs,
credentials and invalid refs. Returned provider/repository must match, the resolved
revision must be an immutable commit, and an explicitly pinned request must match
that commit. The read-only table retains relative paths, roles, payload holds and
catalog tags. Optional sizes cross this browser boundary as exact decimal strings;
unknown remains null. Native metadata and embedded Web encoding are unchanged.
Sizes and roles are observations, not payload verification or execution eligibility.

Repository pending/result state is independent of browsing and cold inventory
refresh. Original cancellation, observer detach and reconnect ownership remain;
lost receipts never resubmit inspection. Private failures are reduced before Web
logs/results. This action performs no payload GET/HEAD, cache publication, pull,
load or recipe activation.

### Compatibility

Native wire major version, persisted document version and MCP protocol revision are independent. Rust crate SemVer is not a wire handshake or a stable binary ABI. Start with one supported native major; add compatibility adapters only for concrete consumers.

Reuse public owned request/result types for serde/schema generation where suitable. Keep native borrowed handles and privileged error causes out of wire schemas. Accept additive optional response metadata; reject unknown command fields/variants and required semantics rather than ignoring a misspelled mutation. Required capability/version declarations make semantic changes explicit. Wire identities/cursors are opaque strings; full-width integer counters/generations use decimal strings. Ordinary bounded numeric options keep JSON numbers. Document the owned DTO encoding once so JavaScript cannot round native identities or counters.

## 7. MCP projection (M1)

Use optional official [rmcp](https://github.com/modelcontextprotocol/rust-sdk) with the current compatible supported release and minimal needed features, resolved normally in Cargo.lock. It supplies protocol framing/version handling and standard transports. Keep schemas close to the owned request/result types; handlers invoke Client. No CLI shelling, separate job store or per-kernel tool catalogue.

### Current SDK host

The optional `mcp` feature implements `Server::new(Client)`,
`Server::from_adapter(AdapterClient)`, `serve(read, write)` and `serve_stdio()`
using official rmcp 3.12. `new` grants observation only. A trusted application
supplies an explicitly restricted/scoped Client to enable authoring, preparation,
activation, bounded inference, model/source/settings/listener/cache management or
private details. Requests cannot change their grants or scope.
The host uses the caller's Tokio runtime and advertises only MCP 2026-07-28;
rmcp owns protocol discovery, version handling and standard newline framing for
byte streams. The separate `mcp-http` feature adds the private loopback host below.

Embedded hosting API; the application joins its original Service after the host:

```rust
let service = zerogravity::Service::embedded().await?;
let result = zerogravity::mcp::Server::new(service.client())
    .serve_stdio()
    .await;
let shutdown = service.shutdown().await;
result?;
shutdown?;
```

Attached hosting reuses the same tools, resources and subscriptions:

```rust
let control = zerogravity::client::ControlClient::connect(&endpoint).await?;
zerogravity::mcp::Server::from_control(control).serve_stdio().await?;
```

`from_control` also accepts a direct owned view. Attached discovery intersects
local request/result features and fixed grants with the peer's support snapshot;
fresh capabilities remain an original query. Listener inspection is advertised
independently of listener-management grants. Native host authorization remains the
authority for every dispatch. Tool/resource handlers retain an async admission
lease through response construction; shutdown closes admission and joins complete
handlers/listeners. Request cancellation drops only its attached exchange. MCP
maps transport uncertainty to safe `native_transport`/`native_protocol` errors,
without manufacturing an accepted operation or retrying a mutation.

Current tools are `capabilities` (empty arguments), `query` (tagged native
`adapter::Query`) and `command` (tagged native `adapter::Command`). Their schemas
are generated from the same owned request types and filtered by fixed native
grants/compiled capabilities. Results retain native tagged outcomes; domain
failures return `{error: ErrorInfo}` with `isError`, while malformed arguments and
unknown tools return protocol errors. Exact unsigned 64-bit inputs are decimal
strings; page sizes/node indices remain numbers. All native full-width unsigned
result values, including machine-width counts, are decimal strings; narrower
numeric values remain numbers. Native Rust/serde persistence formats are unchanged.

The current projection includes supported task/model/mapping authoring and
inspection, preparation, activation/durable publication, recipe records, operation
get/cancel/results, resource observations and bounded control pages. Trusted
native code still supplies original imported programs.

`Query::Models`/`Model` expose bounded exact registrations; `Query::Listener`
reports the original listener. `Command::Management` uses the same typed native
`ManagementCommand` for existing-byte model load/unload, source read/browse/replace,
settings read/update, inference listener start/stop and cache inspect/verify/alias/
reclaim. Domain grants are independent, default denied and checked again by the
native adapter, including operation lookup/cancellation. A trusted embedder supplies
fixed configuration/cache roots with `AdapterClient::with_management`; requests do
not select those roots. Local model inputs refer to the Service host and pass the
original native source/fit checks; loading never acquires missing bytes.

Settings/source edits address an observed retained OperationId. The original native
snapshot supplies exact path/bytes, preserving optimistic staleness and target
checks. Restricted source edits preserve existing Local scopes and cannot add
filesystem roots, including through the settings editor. Trusted native configuration
owns new local-root authorization. Configuration contents, source scopes/locators and
completed run text are private details. Source remote browsing additionally requires online_sources;
metadata discovery is not a download or execution permit. Management pages/source
lists are bounded to 64 entries, text fields to 16 KiB and encoded metadata to
256 KiB. Oversized metadata refuses without silently dropping entries.

`Command::Run { request: RunRequest }` accepts an exact model or prepared-task
reference, explicit input/token/result limits and framing. It returns the original
OperationId. `RunBuilder::start_background` submits on the existing native result
collector and retains its terminal through the Service's original operation
registry, separately from the serialized management worker. Limits are 1 MiB input,
1 MiB result and 65,536 requested tokens; actual model/context/resource limits can
refuse earlier. Native execution and full-result retention never silently truncate.
Result text requires run plus private_details; final-stage usage remains truthful.

No protocol disconnect owns an accepted background run. Explicit operation cancel
wakes the original collector; Service shutdown preserves valid reserved slots and
cancels/drains accepted receipts before retained terminal publication. Loss of the
collector does not establish physical completion. These ordinary operations are
ephemeral with the original bounded TTL/count/byte retention; they have no durable
command-key replay or restart guarantee. Do not blindly resubmit an accepted effect
after losing its receipt.

Acquisition request/result metadata and `PreviewPull`/`Pull`/`LoadAcquired`
vocabulary are portable without local acquisition or model features. Native
execution requires Linux `acquisition`; preview/pull command advertisement also
requires a configured trusted acquisition context. `LoadAcquired` instead keeps
its original retained-source authority and needs no fresh acquisition context.
Catalog execution still requires its compiled model recipe. Unsupported execution refuses before operation admission,
after original grants. `ManagementCommand::PreviewPull` and `Pull` project the
original native acquisition operations. The bounded
`AcquisitionRequest` selects explicit Hugging Face/GitHub files, a GGUF filename
tag (`kind: quant`, `provider`, `repository`, `revision`, `tag`, optional `subfolder`),
or an exact compiled catalog recipe. Host capability `acquisition_quant` defaults
to false on older peers; never downgrade a tag to an inferred file. The original
native selector requires one unambiguous complete matching family. Preview permits
a floating revision and returns the original resolved commit and selected closure.
It never grants transfer authority. Offline repository previews remain explicitly
unresolved; exact catalog metadata remains inspectable.

`Pull` requires explicit `consent: true`; file and quant requests require an immutable
40-hex commit. The caller submits the complete pinned selection independently of
any preview. Original provider resolution verifies that pin, checks payload holds,
and performs normal bounded transfer, digest verification and cache publication.
Catalog pulls retain their exact recipe/expected-snapshot checks. Loading and
source browsing never trigger acquisition.

The trusted embedder supplies `AcquisitionContext` through `with_acquisition`,
fixing cache options, transfer/metadata limits, memory and timeout. An optional
trusted native `HttpTransport` uses the existing transport contract; requests
cannot supply a transport, endpoint, credential or cache path. The default remains
the original verified HTTPS transport. Adapter requests and projected metadata
retain the 256 KiB bound and at most 64 selected files; native closure and resource
validation remain authoritative and may refuse earlier.

`preview_acquisition` and `acquire` are separate, default-denied grants. Online
preview also requires `online_sources`. Operation lookup and cancellation require
the grant matching the original preview or pull. Source repository/file details
remain subject to `private_details`. `LoadAcquired { observed }` additionally
requires `manage_models` and recovers the retained original `AcquiredSource` from
that Service. It passes that value directly to native loading, preserving its
cache context and the existing `unsupported_cache_context` refusal for a custom
cache. A digest alone never silently substitutes the default cache.

Preview/pull results use the existing bounded operation registry. Accepted work
survives adapter disconnection; explicit cancel and Service shutdown use the
original shared cancellation flag and joined worker. Publication durability,
retention expiry and native failures remain explicit. There is no new operation
store, durable replay guarantee or automatic resubmission after a lost receipt.
### Authorized resource views

`resources/list`, `resources/templates/list` and `resources/read` project existing
`AdapterClient::query` views. Every URI starts with `zg://<service_id>/`, using the
original native Service namespace across MCP reconnects. A URI grants no access,
retains no owner and cannot reopen an expired outcome or a restarted Service.
Joined Service shutdown does not itself revoke retained operation outcomes; native
retention and per-query lifecycle rules remain authoritative.

The fixed catalogue contains `capabilities`; with `observe`, it also contains
`models`, `tasks`, `task-bindings`, `resources` and `control-observations`.
The last projects the original `Query::ObservationStart` cursor, without consuming
any other reader's position. The cache/Linux build adds
`model-revisions` and `mapping-revisions`. Models and resource inspection are the
first bounded native page, including original continuation fields; use the native
query tool for later pages. Catalogue/template lists are small, deterministic and
complete; continuation cursors are rejected.

Templates expose `operations/{sequence}` with observation authority,
`task-revisions/{id}` with observation plus private details, and compiled
`model-revisions/{id}` / `mapping-revisions/{id}` metadata with observation.
Every read rechecks native grants, including the original operation-kind and
completed-run private-detail rules. Accepted command replies add at most one
operation resource link when the caller can observe; structured outcomes and
existing text fallback remain unchanged.

Resource contents are one `application/json` text item containing the same tagged
native query result and exact decimal full-width integers as the query tool.
Responses declare private cache scope and zero TTL so reads refresh native facts.
Canonical URIs are bounded to 256 bytes; decimal components reject signs, leading
zeros and overflow. Escaping, query/fragment components and extra separators are
not alternative names. Native query/result limits still apply, including the
4 MiB MCP result ceiling; oversized results refuse rather than truncate.

Resource failures use JSON-RPC errors with bounded `{error: ErrorInfo}` data.
Malformed/unknown resources and native statuses 400/404/410 use the current core's
`INVALID_PARAMS` code; original native statuses remain in the owned error data.
Other native statuses use server error `-32000`. Reads share the original bounded dispatch, cancellation and
joined transport scope. No resource read submits a management operation.

### Bounded control invalidations

With immutable `observe`, the host advertises `resources.subscribe` and accepts
current-core `subscriptions/listen` for exactly
`zg://<service_id>/control-observations`. The requested
`notifications.resourceSubscriptions` list is bounded to one URI before rmcp's
filter intersection; extra entries, including duplicates, accept no subscription.
Other URIs, foreign Service namespaces, list-change categories and absent
observation authority also accept no subscription. Empty accepted filters finish
immediately. No legacy `resources/subscribe`/`unsubscribe` support is advertised.

rmcp acknowledges the accepted filter and correlates hints with the original
listen request ID. The listener then obtains its own original native cursor and
sends one initial URI invalidation, covering the acknowledgement-to-cursor race.
While admitted, it polls bounded native observation pages every 100 ms and
coalesces events or a native gap into `notifications/resources/updated` for that
URI. Hints contain no event or operation payload. Listeners retain only their
cursor; the original bounded control ring remains the sole event store.

Consumers obtain their own `ObservationStart` cursor before reading authoritative
owner views, then page `Query::Observations` after hints. Preserve the native
`missed` count: any gap requires fresh owner observations. Reconnect requires a
new subscription and snapshot; request-local hints have no replay or delivery
acknowledgement guarantee. Native operation results remain independently retained.

The ring covers its existing typed control publications. It does not cover every
native/direct/HTTP action, task/revision mutation, queued/running/cancel transition,
retention eviction or sampled resource-counter change. Even operation completion
has native refusal/drop paths without a ring event. Thus other resource URIs do
not advertise subscriptions; a hint is never proof of complete activity history,
new readiness or physical completion.

Each listen occupies one of the existing sixteen pending request slots. Sends are
sequential and retain the bounded transport write deadline. Request cancellation,
connection closure and native observation failure end the listener; native failures
preserve bounded `ErrorInfo` in the final protocol error. Neither path cancels
accepted Service work. Joined adapter shutdown/EOF waits for admitted
listener scopes as well as synchronous native dispatch. Drop requests cleanup;
already-written bytes cannot be withdrawn. The HTTP host below shares these native
listener scopes. Raw artifact transfer, optional Tasks/Events and broader owner
invalidations remain separate consumers.

`RunningServer::waiting()` joins peer EOF; `shutdown()` closes and joins only the
adapter. Drop requests adapter cleanup. Accepted native work remains Service-owned;
MCP cancellation is separate from explicit operation cancellation. Input arguments
and structured results are bounded to 4 MiB; frame limits include protocol overhead
and text fallback. Sixteen pending requests bound dispatch. Cancellation without a response retains
its slot and prevents ID reuse until connection closure; reconnecting clears those
unresolved protocol slots without cancelling native work. Stalled writes/close have a
five-second deadline, including SDK error writes performed inside receive; idle
reads remain unbounded by that write deadline. Negotiation has a fifteen-second deadline. Limits are public
constants, not inference or physical-memory admission guarantees.

### Private loopback HTTP host

The optional `mcp-http` feature includes `mcp` and adds
`Server::serve_http(TcpListener, HttpConfig)`. The caller binds a loopback listener
and supplies one explicit endpoint credential through `HttpConfig::new(bearer)`.
The credential is 1–1024 ASCII bytes using RFC 6750's `b64token` grammar; configuration
debug output redacts it. Supply the token separately to trusted local clients.
Native/inference credentials are not inherited, and authenticated requests retain
the Server's immutable native grants. This is preconfigured private authentication;
it supplies no OAuth discovery/issuer/audience validation or remote TLS service.

```rust
let service = zerogravity::Service::embedded().await?;
let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
let config = zerogravity::mcp::HttpConfig::new(host_supplied_mcp_bearer)?;
let host = zerogravity::mcp::Server::new(service.client())
    .serve_http(listener, config)
    .await?;
let address = host.local_addr();
// Supply the endpoint and bearer to the intended private client.
let result = host.shutdown().await;
let shutdown = service.shutdown().await;
result?;
shutdown?;
```

Only origin-form `POST /mcp` is supported. The exact numeric listener authority is
required in one Host header; every present Origin is rejected and no CORS access
is granted. Authentication runs before body collection or native dispatch, rejects
duplicate Authorization headers and removes the credential before SDK dispatch.
Missing/invalid credentials return 401 with a Bearer challenge. Session/replay
headers and duplicate protocol/method/name metadata refuse. Official rmcp validates
current per-request protocol metadata and its matching HTTP headers. Ordinary
responses use JSON; subscriptions use request-scoped SSE. The SDK's
`NeverSessionManager` creates neither a session store nor an event store.
Responses use `Cache-Control: no-store`.

The host accepts at most 32 connections, including partial header readers, and
admits at most sixteen requests across all connections. Each connection carries
one request. Admission remains held by both the response body and the actual SDK
handler lifetime, so disconnect churn cannot release capacity before detached
protocol work retires. Excess admitted-request demand returns 429. Headers are
limited to 32 fields and an 8 KiB parser buffer. Body collection is bounded by
`MAX_FRAME_BYTES` (4 MiB plus 64 KiB); declared oversize requests refuse before
body reads and streamed overflow also refuses. Header/body reads have fifteen-second
deadlines. Socket writes reuse the five-second stalled-write bound, while valid
idle subscriptions have no lifetime deadline. Complete SDK JSON/SSE frames retain
`MAX_OUTPUT_FRAME_BYTES` (12 MiB plus 64 KiB), including protocol/text overhead.
These are control transport bounds, not physical resource admission guarantees.

`RunningHttpServer::shutdown()` closes admission and joins connections, native
dispatch/listeners and SDK handler ownership. Connections receive up to six seconds
for graceful closure before their local future is dropped; native scopes are still
joined. `waiting()` joins host termination; Drop requests asynchronous cleanup.
One failed peer cannot close another peer or the host. Request/SSE disconnect ends
its local protocol scope without cancelling accepted native work or closing the
original Service. Reconnect uses the same retained native operation/reference
identities and original expiry rules; a lost receipt is not permission to resubmit.
Explicit native cancellation remains separate. No new run/result store is added.

The same Server can accept an attached Client once M2 implements it. Public OAuth
interoperability, remote TLS and optional protocol extensions remain separate
consumers. The domain table below is the target vocabulary for broader native
capabilities.

| MCP projection | Native surface |
| --- | --- |
| `capabilities`, `inspect`, `sources_list/browse/repository` | Capability/inspection/discovery queries |
| `settings_get/update`, `sources_replace`, `models_pull/load/unload`, `serve_start/stop` | Existing typed configuration/model/listener queries and commands, including supported named storage configuration |
| `run` | Explicitly bounded native inference; foreground or supported service-owned mode is declared |
| `composition_create/edit/validate/freeze/prepare` | Same Task/Model/Mapping definitions, edits and revision/preparation lifecycle |
| `execution_inspect`, `transform_propose`, `revision_activate` | Actual mappings, supported implementation candidates and guarded activation |
| `workloads_profile`, `experiments_run/compare` | Bounded profile/study operations when E is available |
| `resources_inspect/estimate`, `resource_policy_get/update` | Same authorized observations, advisory demand and generation-checked policy |
| `storage_providers`, `cache_maintain` | Actual capabilities and bounded maintenance; provider configuration uses existing settings commands, continuation uses existing checkpoint/session commands |
| `operations_get/list/cancel` | Same accepted operation/result/cancellation |
| `checkpoint/resume/fork/rerun`, artifact access | Supported continuation and bounded import/read |
| Authorized `zg://` resources | Operation/revision/artifact views bound to an identified service |

Names are a small stable domain vocabulary. Tool input/output schemas reflect actual supported native operations; a known but unimplemented capability is reported explicitly. List order is deterministic and authorization-scoped. IDs/URIs do not confer access. Tool results use small structured outcomes and resource links; raw traces/tensors use bounded artifact transfer.

### Verified protocol baseline

Official [current core](https://modelcontextprotocol.io/specification/2026-07-28) on 28 November 2026 is 2026-07-28: self-contained requests with per-request version/capabilities and server discovery. Use rmcp's supported-version handling; advertise legacy compatibility only when enabled and checked. Do not couple native schema evolution to MCP's dated revisions.

- [stdio](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio) carries newline-delimited JSON-RPC; stdout is protocol-only. [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) uses POST with JSON or request-scoped SSE. This revision has no MCP protocol session, standalone GET event stream or Last-Event-ID replay. Native /events is a separate protocol.
- Use supported core subscription notifications as invalidation hints. Detailed raw observation/replay remains the native contract. [Tasks and Events](https://modelcontextprotocol.io/extensions/overview) are optional Beta extensions, explicitly enabled and capability-checked; neither gates ordinary operations.
- Long work always supports a normal tool result carrying OperationId plus get/cancel tools. Optional [Tasks](https://tasks.extensions.modelcontextprotocol.io/specification/2026-07-28/tasks) maps that same durably accepted work, without another scheduler/store. Never return a Tasks result to a request lacking support.
- Current HTTP stream closure cancels its MCP request; stdio uses cancellation notifications. Stop request-local output and preserve already accepted service-owned work. Reconcile a lost acceptance receipt by the original CommandKey only when that capability advertises durable command continuity. Ordinary management/background operations are ephemeral: inspect retained operation/native state and avoid blind resubmission; a disconnected caller may not recover a lost OperationId. Explicit operation cancellation remains separate.
- [Tool failures](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) use structured domain results with isError; malformed/unknown protocol requests use protocol errors. Native codes and authorized context remain available.
- Service grants are authoritative. The current private loopback HTTP host rejects every Origin and requires its explicitly configured bearer. Public HTTP authorization remains a separate consumer of the supported [OAuth authorization contract](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization); the private token host does not claim OAuth interoperability. A native local credential is not automatically an MCP HTTP credential. stdio follows host process credential policy.

Implement optional protocol features only for an actual supported workflow. Sampling, elicitation, Apps, Events and Tasks are not generic foundation requirements.

## 8. Validation without process overhead

The tables are API contracts, not a checklist demanding a separate test/fixture/receipt for every method, type, protocol field or helper.

Extend the existing phase scenarios: F1 embedded acquire/load/run/stream/serve/shutdown; F2 supported authoring plus accepted-command continuity; F3 live registration/activation with pinned owners and failure preservation. Fold cancellation, permission, stale identity, slow observers and error propagation into those behaviors where they exercise a real failure risk. Resource pressure, policy/drain and cache-transfer behavior joins the existing memory/serving scenarios when its consumer lands; no per-field or per-provider matrix gates the foundations.

M1 proves the same supported operations over MCP with a direct Client; M2 proves native attachment/bootstrap. Their combined scenario establishes adapter equivalence when both exist. Use library protocol tests where applicable, and add focused interoperability checks for our projections, supported version/features and lifetimes. No Cartesian matrix of every method × transport × backend × failure.

Reuse existing fixtures, approved models and accepted unchanged-path evidence. F1 combines accepted discovery/acquisition/publication checks, valid cached-model selector and reuse coverage, and real SDK run/stream/HTTP inference on the same registration through joined shutdown. These scopes can share assembled evidence; unchanged acquisition needs no fresh model download or duplicate combined fixture. Run targeted diagnostics to resolve concrete failures and the assembled repository gate at the coherent implementation boundary required by AGENTS.md. Do not requalify a backend for documentation, a pure projection or an unchanged path. Actual numerical/state/source/physical changes keep their affected real checks.

Benchmarks answer a concrete performance question on the actual hot path/workload. Prefer existing harnesses and full-workload measurements; retain correctness and complete outcomes. No performance threshold per accessor, speculative benchmark farm, per-helper acceptance cycle, mandatory evidence archive, historical source freeze or extra version pins.
