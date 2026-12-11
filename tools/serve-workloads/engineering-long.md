# Extended technical review packet — additional source documents



---

# zerogravity — modular AI execution reference architecture v4.1

**2026-10-12 · authoritative v4.1, design only.** This is the **smallest architectural contract** for a high-performance, composable Rust AI runtime, including native kernels and compiler-centric/device-graph/dataflow execution families. Exact formal execution/state details are in `MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md`; model/task/compiler details in `TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md`; critical review and decisions in `ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md`. Rejected v3 design choices are summarized in the [critical review](../prior-art/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md). No code or benchmark has been implemented.

## 1. Prime rule — compose execution capabilities, never new engines

**A model describes mathematics; a task describes control; a provider supplies an implementation; a plan schedules computation and physical resources; a coordinator owns visible state.** No new model, task, quantization, accelerator or specialization is allowed to require a second independent model server, allocator, output service or task-session authority.

We target a practical **Pareto frontier** of mathematical/task quality, latency/P95, throughput, energy, memory capacity, ease of deployment and cost of extension. A general design does not automatically beat a specialized engine on one model/hardware workload; the ability to **substitute a complete hand-tuned region** while reusing the same runtime gives us a path to compete.

The runtime is Rust-owned. Vendor drivers/toolchains are optional devices with explicit language/FFI/license policy. It must always be possible to build a useful CPU-only reference path without any GPU/NPU compiler or external model server. Unknown mathematical ops are not magically runnable from a recognized checkpoint.

## 2. The minimal system vocabulary

| Canonical concept | Authority | Not responsible for |
|---|---|---|
| **Artifact/ModelDefinition** | immutable model weights, config, tokenizer/quant, exact semantic program/registered state effects | selecting a vendor kernel or serving requests |
| **SemanticProgram (SIR)** | mathematical operations + shapes/precision/position + typed mutable effect dependencies | physical device buffers |
| **TaskDriver** | task-specific stage/iteration control, stop/frontier/output type; one driver per task session | hardware kernel codegen and external privileged agent workflows |
| **RegionExecutionProvider** | one **closed semantic region** lowered to a native kernel, captured graph, ahead-of-time device graph or static dataflow program; native KernelProvider is one option | mutating session roots, duplicating a model runtime, using unknown opaque inference APIs as verified execution |
| **ExecutableBundle** | immutable prepared kernel handles + **CIR** command/resource DAG + guarded variants/fallback | live request queue or plan search on every output |
| **DeviceBackend/IOBackend** | physical execution, memory subpool, async stream/events/transfers, runtime capability | model semantics or user-visible results |
| **PhysicalResourceArbiter** | coarse global **admission/reservation/headroom** and quotas across physical tiers | per-kernel allocation lock or setting user's firmware |
| **TaskCoordinator** | one logical mutable writer **per TaskSession/shard**; commit/stream ordering, fair scheduling | direct unsynchronized device memory mutation |
| **StateRoot/StateTransaction** | immutable version tuple across **all** state domains; prepare/validate → one atomic logical root publication | magically atomically writing all GPU device memory |
| **ModeReceipt/Evidence** | exact supported backend/shape/precision/path, performance/quality and fallback provenance | claiming unmeasured performance |

These concepts can start as **modules within one Rust library plus binary**, not nine crates and a plugin ecosystem. The exact accelerator micro-schedule can be owned by its device/compiler; Rust retains model/task/state/reservation authority and a single program submit/ready boundary. Optional device providers can later be separated into a few crates when target/compiler build constraints justify it.

## 3. Two enduring representations; compiler-internal optimization views

```text
Artifacts + ModelDefinition            Trusted task request / TaskDriver
             |                                        |
             +--------------> SemanticProgram (SIR) <+
                           tensor math, typed effects
                                     |
                   transient RIR legal-region transformations
                     + provider candidates: tile, whole graph, static dataflow
                                     |
               physical CIR command/resource/timepoint lowering
                  (kernel, graph, fabric program or supported remote program)
                                     |
                           ExecutableBundle
               guarded shape bands + code handles + memory DAG
                                     |
                PhysicalResourceArbiter (coarse reserves)
                                     |
                TaskCoordinator -> StepPlan -> DeviceWorkers
                                     |
                   Prepared StateRoot + EventCompletion
                                     |
                  PublishRoot by single session owner
                                     |
                 Ordered committed task outputs/ModeReceipt
```

**Only the semantic program and physical executable plan have durable/architecturally stable identity.** SIR is the canonical executable mathematical reference; RIR and KIR are bounded compiler-local *views*, and CIR lives within the physical plan. These stages are helpful engineering vocabulary, **not a mandate for four independently serialized dialects or runtimes**.

At steady operation, the device worker submits **precompiled regions/kernels/graphs/static dataflow programs directly**, allowing a vendor accelerator compiler to own its micro-schedule without a host-side loop per tensor operation. It does not interpret the SIR or run optimization passes per language token/audio frame/denoise timestep. Dynamic router IDs and sampling can remain in device buffers where the target mathematical/grammar contract allows, avoiding mandatory host roundtrips.

A new specialized whole-layer or whole-model code path is simply a `RegionCandidate` satisfying a closed semantic region contract (same inputs, outputs, mutable state effects, numerical/correctness mode and bounded resources). The portable decomposition remains valid and can be forced on in tests. Fallback between incompatible physical state layouts occurs at a canonical committed checkpoint with conversion/replay, not by pointer reinterpretation.

## 4. Task control without an internal workflow platform

Use a **small trusted Rust `TaskDriver`** to issue stages and transitions for a task kind, not a general user-supplied DSL for arbitrary agent steps. Stage-level control can express a bounded branch/window/loop in the TaskDriver's implementation, but device-native `StepProgram` executes repeated mathematical steps where possible without frequent host wakeups.

Primary task types:
- autoregressive text with exact sampling/optional trained speculation and token frontier;
- embedding/encoder and rerank scoring without decoder-specific KV;
- ASR and streaming speech recognition with audio-window/sample frontier;
- TTS/voice acoustic generation + vocoder with complete PCM/audio chunks;
- image generation/edit with validated denoiser/flow/timestep loop and latent state;
- video/audio with frame/window/temporal state and synchronized outputs;
- compound **AI computation** with trusted stage composition, not arbitrary tool execution by default;
- **future optional** gradient/parameter-update training task, whose mutable model version/optimizer state are isolated from running inference sessions.

External RAG, tool use, agent/cross-product workflows and privileged actions belong in an **application/orchestrator above** the inference TaskRequest boundary, with authorization/sandbox. The inference runtime is a compute engine, not an unrestricted automation system.

Every task declares its own `WorkUnit`, `CommittedFrontier`, `StreamContract`, `CancellationPolicy`, resources and numerical/quality checks. A video frame isn't an LLM token. Model/task support remains status-gated by actual checkpoint and code implementation; listing a kind is not claiming support.

## 5. State and output transaction, exactly one logical publish

The earlier `StateDomain::commit()` was insufficient. v4 requires:
1. **Begin** from pinned immutable `StateRoot{session_epoch,frontier,domains}`.
2. **Execute** into private/COW provisional state; device/IO workers return events and candidate state.
3. **Prepare** each domain under one target frontier, verify shape/schema/quant, sampler/RNG/grammar/adapter and actual device event readiness; failure → abort and quarantine buffers where DMA still live.
4. **PublishRoot** exactly once by sole logical session writer when all required domains ready. No domain independently publishes committed state and no physical CIR command has that authority.
5. **Emit** ordered verified results identified by `(session,epoch,output_seq)`; live transport promises ordering/at-most-once *attempt*, not impossible exactly-once receipt across lost network ACK. Optional authenticated cursor replay can support resumable delivery.

This is atomic **logical root visibility**; physical GPU state updates use immutable/COW/private tail or safe undo/recompute. Distributed workers require versioned epochs/fences/readiness agreement; never claim instant distributed memory atomicity or durable exactly-once semantics without a real distributed log protocol.

Full-state prefix cache (KV, recurrence, sparse indexer, n-gram, sampler/grammar, adapters, modality) reuses the last **common compatible** frontier across all domains, not simply token text; immutable shared snapshot identity prevents cross-tenant/model/quant/position leakage.

## 6. Fast scheduling and resource ownership

One session/shard writer owns current TaskCursor and committed state, but not every hardware allocation in a global mutex. **Global admission is coarse; device-local subpools allocate fast under reservations** with generation-tagged BufferLeases and async retire; all permanent/temporary model, KV, recurrent, experts, encoder/media scratch, NPU staging and remote IO count against real physical RAM/VRAM/OS headroom.

A `StepPlan` binds compiled `ExecutableBundleId` with actual request/stage rows, device slot generations, runtime `ShapeGuard`, reserved leases and target state epoch. Persistent worker batches apply diffs; precompiled device-native step islands can route/specialize/advance dependent operations without host sync as allowed. Prefill, decode1, verify, encoder, denoise and vocoder are separate shape/cost regimes. A safe host-loop plan remains for features whose grammar/recurrent effects prohibit device-only progression.

Scheduler policy uses **typed stage cost/resource budgets** and fairness deadlines, not one universal token budget. Coarse stage coordination can overlap GPU and CPU work, route through sparse expert/SSD tiers and use NPU or remote accelerators after actual availability/numeric/fabric safety qualification. A slow client cannot accumulate infinite uncommitted GPU/PCM/frame output buffers; backpressure and cancellation are required.

**Physical safety is conservative, not omniscient:** OS memory changes independently of the engine. Probe and reserve headroom, monitor pressure and fail/evict/replan safely; don't promise zero OOM on an unrestricted multiprocess OS. GPU-visible GTT/virtual addressing isn't free physical memory.

## 7. Shape, numeric, cost and specialization guards

Every KernelCandidate/ExecutableBundle variant is bound to:
- semantic/StateEffect identity, numeric policy and source artifact/quant;
- symbolic **fixed rank + bounded dynamic dimension constraints**, alignment, ragged rows, supported batch/context/step band and output layout;
- device ISA/driver/compiler/program and optional graph/eager/safe-power profile;
- scratch/physical memory leases, availability/first-use fences and state-layout compatibility;
- numerical/quality evidence and measured stage/full-task performance.

Dynamic router IDs are **runtime data**, not a per-token compiled kernel variant; unsupported shapes always have a generic runtime guard/fallback if that operator is semantically supported. Compile/tune a small set of hot shape bands, not a codegen artifact for every context length. Offline bounded search; online only select approved variants at safe epochs with hysteresis. Compiled GPU plans are expendable caches invalidated on toolchain/driver/model changes; **never persist raw driver handles** inside state snapshots.

Qualify performance under identical model/quant/context/task/power/driver and exact numeric policy, with TTFT/P95, committed output units, quality, physical memory, energy and source-proven baseline. A mathematically model-changing approximation (reduced expert top-k/mask/altered diffusion schedule) requires explicit user opt-in, never automatic "optimization."

## 8. Minimal extension seams and evolution

| Adding | Extend | Must remain unchanged |
|---|---|---|
| New model with known ops | ModelDefinition/config/weights and independent reference fixtures | TaskCoordinator, DeviceBackend, ResourceArbiter |
| Novel recurrent or sparse op | semantic op + exact StateDomain + portable reference | unrelated models, CLI/server |
| New kernel/device or graph/dataflow accelerator | RegionExecutionProvider and compatible native kernel/graph compiler/runtime adapter, state bridge, physical/topology/shape and safety evidence | model mathematics, task frontiers and user-visible session authority |
| New quant or layout | checked codec/pack and numerical contract | generic session service |
| New AI task | TaskDriver stages/output/stream frontier and needed op semantics | device/resource/other TaskDrivers |
| New storage/peer link | CIR IO/transport and ResourceTier with lease/event semantics | tensor math and TaskDriver |
| New speculative algorithm | DraftSource/target verifier + full state transaction | ordinary model operations |
| New compiler optimizer | verified legal region transformation and bounded search | model source, user tools |
| New service adapter | canonical TaskRequest/Result mapper, auth and privacy | kernel providers, state effects |
| Future training | optional GradientProgram and ParameterVersion publication separate from inference | existing immutable inference model/session semantics |

The **modularity test** is practical: implement one new model operator, one accelerator provider and one non-token TaskDriver without editing unrelated API, memory, GPU driver or other task code; measure code churn/compile/load overhead and quality.

## 9. Deferred complexity and engineering discipline

**Initial implementation:** one library and one binary (or 2–4 cohesive crates if GPU toolchain demands it); static built-in providers, one model+TaskDriver vertical slice and device event/lease checker. Small versioned types, direct prepared execution, independent reference. Avoid bloated trait hierarchies and duplicated cache ownership.

**Defer:** generic plugin ABI, unrestricted workflow DSL, online distributed training optimizer, automatic dynamic model JIT every shape, equality-saturation in steady serving, all hardware types, media endpoints without reference checkpoints, distributed durable transaction WAL, third-party executable source code loading.

**Security:** no untrusted model remote-code execution or implicit tool privilege; no automatic `sudo`, BIOS/IOMMU/fabric-clock/suspend modification to speed an experimental GPU/NPU path; no cross-session private prefix/cache leak; executable device binaries/trusted code require independently reviewed source and precise driver capability. Rust-owned kernel source requirement persists, vendor driver FFI policy open.

## 10. Evidence, scope and authority

**Primary current docs:** `COMPOSITION_AND_EXTENSION_CONTRACTS.md` (corrected illustrative interfaces), `MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md` (state and async executor), `TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md` (IR and TaskDriver), `ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md` (review and prior-art research), v4 master and decision register. All earlier subgroup documents are supporting details, subordinated where in tension with this v4 design.

**Release proof:** G0 real model and fake async event/shape/state faults, G1 CPU/GPU usable path, G2 multi-session and hybrid-state service, G3 extreme model/device specialization, G4 non-token model/task breadth and distributed, G5 reproducible release, G6 extension drill and sustainable evolution. All remain **NOT_STARTED** until code/tests/hardware evidence exists. `research/inference` is read-only evidence.

**Long-term win condition:** new semantic models, kernel hardware, state machines, iterated tasks and storage tiers attach without rewriting the runtime. When a fully specialized closed region is fastest, use it there; when it loses/unavailable/unsafe, preserve the portable model and a truthful receipt.

## 11. v4.1 execution granularity — native GPU, graph-only and dataflow accelerators

The single `RegionExecutionProvider` seam supports **multiple physical execution kinds** without adding another model or TaskDriver runtime:
- **NativeKernel** and **CapturedCommandGraph**: prepared direct CPU/GPU/edge accelerator computation;
- **AheadOfTimeDeviceGraph**: an entire legally closed model region/task stage compiled by a graph-centric accelerator, with shape, state, runtime, firmware and quant qualification;
- **StaticallyScheduledDataflow**: device compiler places entire operation pipelines/collectives and manages SRAM/on-chip program/weight streaming, preserving a large closed region boundary;
- **ManagedDeviceSession**: only when driver/SDK exposes enough program-state/snapshot/rollback/epoch and cost semantics for our StateRoot contract; opaque model-serving APIs are *application TaskService adapters*, not lowerable backend implementations.

The provider determines minimum efficient **region granularity** (tensor op, fused region, stage, whole model, multi-device partition) and micro-schedule owner. **Rust TaskCoordinator still owns model/task admission, one StateRoot PublishRoot, output sequence and global physical reservations**; a vendor graph compiler may own only internal device scheduling and memory layout. TPU-like graph programs need bounded dynamic shape groups and nontrivial compilation/warmup budget; wafer-scale/static pipelines need programmed fabric, streamed weight sources and stable on-chip residency; GPU rack domains need actual peer links/collective topology and fault fencing; coherent local SoCs need real physical UMA not assumed HBM.

A source compiler/runtime inaccessible or forbidden under Rust-source/FFI policy produces `CAN_MODEL_BUT_NOT_COMPILE` rather than a false `SUPPORTED` status. A device graph with opaque **in-place state** but no safe snapshot/recompute cannot legally replace a general stateful speculative region. Tiny host kernel launches should not be used to emulate the static pipeline; match the *target's efficient native granularity*. **All of this remains within one SemanticProgram→ExecutableBundle execution spine.**

**Detailed contract:** [accelerator execution families](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md). **External prior art:** [accelerator platform research](../prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md) (research only).

## 12. v4.2 — distributed machine and state placement as a core execution capability

**The universal runtime is local-first but network-composable.** Independent maps for compute, immutable model parameters, mutable per-layer/per-session state, and reusable immutable caches combine into **one PlacementPlan** within ExecutableBundle/CIR, with a costed TransferPlan and TopologyEpoch. This does not add a third enduring IR or an independent cluster inference engine. The same RegionExecutionProvider, DeviceWorker/RemoteRegionWorker, TaskDriver, ResourceArbiter, StateRoot Prepare/PublishRoot and output sequence apply on every machine.

Capabilities span single-host colocated, per-layer compute+KV colocated on remote peers, compute separated from attention+KV, dense/FFN/experts on other workers, prefill/decode state handoff, remote prefix hydrate, attention token-range shards, tensor/head/expert collectives, and different TaskDriver encoder/denoiser/vocoder stages. **Remote storage, remote stateful compute, and full remote state reads are different physical candidates.** Dynamic movement only at a safe committed frontier, and SIR operator-specific PartitionAlgebra is necessary before token-range attention splitting. Caches can be stale hints; authoritative mutable shard references require versioned leases and epoch fencing.

**Peer connectivity:** explicit authorized peer enrollment; control over authenticated direct/tunneled links; measured separate bulk data transport over physically eligible RDMA/peer or bounded encrypted streams. Tunnels are connectivity, not RDMA or low P95 latency guarantees; relayed WAN often favors whole layer+cache placement over chatty per-layer splits. Remote failure returns Prepared/Failed, never another session writer; a partition stops or replays safely, without claiming transparent leader failover/exactly-once output.

**Full specs:** [placement and physical cost](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md), [peer/tunnel and state protocol](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md), and [subsystem entry](DISTRIBUTED_PARALLELISM.md). Source names/benchmark caveats remain [research-only](../prior-art/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md).

## 13. v4.3 — built-in multi-model request routing without another runtime

The project now has **one small ModelCatalog/ModelRouter/ResidencyManager control plane** integrated with the same TaskCoordinator, ResourceArbiter, RegionExecutionProvider/ExecutableBundle and DeviceWorkers used by single-model direct `run`. **Router request admission is not a hot-per-token execution path**. Standalone local model inference can run in-process without an HTTP server or daemon, and a long-lived `serve` instance exposes the same library engine across multiple registered models.

Separate `RegisteredModel` immutable checkpoint/quant/ModelDefinition, versioned `ModelAlias/ModelProfile`, actual resource-admitted `ResidentModel/Replica` (potentially one sharded DeploymentPlan across nodes), and `TaskSession` with its own full StateRoot. Registered model count isn't resident model count; replicas of same checkpoint aren't multiple distinct model sources; target/draft/encoder different models in one TaskProgram aren't replicas. One alias revision resolves to an exact immutable source/adapter/template/numeric identity for the session duration. **No automatic different-model or lower-quant substitute** under memory/queue pressure.

The router chooses compatible warm replicas using measured queue/cold load/physical capacity/prefix affinity and authorized device/peer placement; stateful sessions remain sticky unless full compatible StateRoot handoff at a committed frontier. Model residency (verify→admit→load→warm→ready→idle/drain→unload) is safe under physical reservations, per-device local pools and lease/drain gates. Pin/keepalive/scale-to-zero are optional. A configured `auto` alias may deliberately choose a different target model under an explicit user/model-quality policy and reports the actual source.

**Product surface:** proposed simple `zerogravity run <model>` and `zerogravity serve`, native `models list/ps/inspect/pull`, versioned model profiles and one loopback OpenAI-compatible `/v1` API subset with honest SDK/streaming/usage/tool-output conformance. Native model-management/admin rights are separate from public generation. Full reference: [model router and residency](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md), [CLI/config/API design](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md). Source project comparisons in [non-normative research](../prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md).


---

# Semantic IR, state-effect system and ahead-of-time/JIT execution planning

> **v4 governing contract (2026-10-12):** Detailed technical mechanisms in this supporting spec remain useful, but the [minimal architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [corrected composition interfaces](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [execution/state protocol](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) and [task/compiler refinements](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md) **supersede older sketches** whenever they conflict. In particular: **StateDomains only Prepare**; TaskCoordinator performs one PublishRoot; CIR only reports readiness; global resource admission is coarse with device-local allocation; TaskDriver is trusted minimal stage control; RIR/KIR are transient compiler views; GPU-only fallback and numeric/safety gates remain. No implementation is asserted.


**This is the core architecture specification.** The IR does not itself improve GPU throughput. It creates a typed, optimization-safe bridge from exact mathematical model semantics to direct compiled GPU/CPU execution, with state transactions, tensor layouts and hardware specialization.

## 1. Principles and boundaries

1. Model **semantics** must be independent of model file, hardware backend, runtime scheduler and kernel implementation.
2. All state mutation is represented through explicit ordered effects, state versions and commit frontiers.
3. Compiler transformations must be verifiably legal under a selected numerical contract; moving two floating reductions or changing sparse selection may not preserve required behavior.
4. Backends may replace any *closed region* with a hand-written Rust target kernel or captured device graph if the region's type/effects/numerics and scratch boundaries match.
5. The semantic IR is not executed interpretively in the performance path. Model-load/compile creates executable launch programs.
6. Capability detection and plan variants are bounded to prevent a combinatorial JIT explosion; use meaningful regimes instead of per-token recompilation.
7. An optimized region is optional; a compatible canonical lowering exists for every supported semantic operator.
8. Core IR syntax must be small enough for exhaustive validation and human-readable dumps, yet expressive enough for modern recurrent/sparse/MoE models.

## 2. Three-stage representation

### SemanticModelIR (SIR)

Typed SSA tensor value graph **plus effect/state graph**. Captures mathematical operators, model-layer structure and resource requirements, model and tokenizer identity, assumptions about position/masking and API-visible semantics.

**Static:** model dimensions, weights, layer classes, quant format requirements, dependence graph, cache schema. **Dynamic inputs:** prompt tokens, modality spans, previous session state, actual positions, expert router results, sampling RNG, request batch size.

Stateful ops are not pure data-flow: a GDN step consumes one state version and produces another. A sparse indexer depends on previously compressed blocks. Speculative verification generates provisional state versions and must not advance externally visible state until committed.

### OptimizedExecutionIR (EIR)

Semantics lowered into region DAGs, tensors assigned to layout/storage/tiling, fusion groups, intermediate lifetime/scratch, typed device/host transfers, effect barriers, supported batch/context ranges and numeric constraints. Can represent multiple strategies (prefill GEMM vs decode GEMV vs verify grouped kernels, GPU resident vs cache miss) for same semantic region.

### DevicePlanIR (DPI)

No semantic interpretation in execution; immutable plan contains resolved kernel handles or GPU graph captures, kernel argument packing/shape variants, memory buffer leases, stream+event dependencies, host-driven IO callbacks only at necessary slow paths, state transaction begin/finish and fallback exits. Plan may use a direct whole-layer specialized kernel. Single physical GPU must not need server scheduler callbacks per node.

## 3. Suggested conceptual type system

```rust
type ValueId = u32;
type OpId = u32;
type StateId = u32;
type RegionId = u32;
type TensorId = u32;

enum ElementType { F32, F16, BF16, Fp8E4m3, I8, U8, I32, I64 }
enum QuantEncoding {
    None,
    Gguf { kind: GgufQuantType, block_elems: u16, block_bytes: u16 },
    BlockFp8 { block_m: u16, block_k: u16 },
    Mxfp4 { block_shape: Vec<u16> },
    CustomVerified { schema_id: String },
}
struct TensorType {
    logical_element: ElementType,
    stored: QuantEncoding,
    dims: Vec<SymbolicDim>,
    layout: LogicalLayout,
}
struct ValueRef { id: ValueId, ty: TensorType }
enum StateDomain {
    KvAttention, RecurrentGdn, RecurrentKda,
    SparseIndexer, CompressedAttention,
    TokenNgram, ModalityPositions, SamplerRng, DraftModel
}
struct StateRef { id: StateId, domain: StateDomain, version: u64 }
enum EffectKind {
    ReadState, Transition, Snapshot, Restore, Fork,
    CommitPrefix, AbortUncommitted, ConsumeRng,
    Transfer, Allreduce, Barrier
}
struct OpNode {
    id: OpId,
    semantic_op: OperatorId,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    state_inputs: Vec<StateRef>,
    state_outputs: Vec<StateRef>,
    effects: Vec<EffectKind>,
    numerical_contract: NumericContractId,
}
```

Code above is a **design sketch**; Rust enum representation/serialization and whether effect tokens are affine/linear is to be proven in Phase P04. Do not rely on this pseudo API as release ABI.

### Shape checking

Use symbolic dimensions with explicit constraints: e.g. head * head_dim, tokens ≤ context capacity, quant blocks divide padded storage stride (while logical stride differs), expert ID < n_experts, top_k <= n_experts, cache offset within allocated range. Checked u64 arithmetic for storage byte sizes; no `as usize` truncation on untrusted metadata. Valid constraints must be rechecked for dynamic batch shape and graph replay, not just compile time.

### Logical versus physical tensor

A TensorSpec describes mathematical shape/dtype and checkpoint quant. A DeviceTensor describes active device pointer, strides, packed layout and validated conversion provenance. No generic operator may treat compressed/latent attention KV as full KV or BF16 n-gram row as a Q8 dense matrix.

## 4. Stateful effects and exactly-once frontier semantics

Define `StateVersion(session, position, epoch)` for each domain. A transition consumes previous state and emits next. Multiple independent state domains may transition concurrently if the graph declares them independent, but externally visible `SessionCommit(position)` waits until **all** required domains are ready.

A speculative target verify produces `ProvisionalStates[0..D]`, one after every proposed token. Verification samples/chooses acceptance `a`. Commit means state at position `p+a` becomes current, other versions are released; rejected tail cannot affect KV, GDN, KDA, sparse indexer, n-gram, modality history or sampler RNG. Exact sampling correction needs its own RNG bookkeeping.

**State tokens are ordered resource effects.** Compiler may fuse several transitions into one kernel but must preserve logical snapshot candidates and rollback. A pure operator may be hoisted only across effects if its input values and relevant mutable state are independent.

### Effect rule examples

- `GdnStep(x, state_p) -> (y, state_p+1)`: state_p+1 must not be consumed before step finishes.
- `Snapshot(state_p) -> snap_p`: snapshot references immutably frozen state; later mutations require COW or copied affected regions.
- `Fork(snap_p) -> (stateA_p, stateB_p)`: either branch changes state without corrupting sibling.
- `VerifyDraft(x[p..p+k], state_p) -> provisional[1..k]`: no visible frontier advance yet.
- `CommitAccepted(a, provisional) -> state_p+a`: atomically publish chosen state version and release rejects.
- `Abort`: if failure before commit, all branch writes discarded or canonical state rebuilt; no false frontier.
- `RemoteCollective`: distributed ranks agree on same token/graph identity, otherwise fail-closed; no partial publish.

## 5. Typed operator families

**FullDenseAttention:** position/cached KvLayout, causal mask, Q/K/V scaling, RoPE config, head relation, sliding vs full, optional sink; verify numeric precision/softmax.

**QwenSparseAttention:** indexer compressed/pool state, block selection width/index sorting/causal mask and recurrent/cache position; separate from generic top-k which may have different ties/precision.

**NoPeSparseMla:** compressed latent KV, query absorbed vs expanded variants, no positional rotation in NoPE part, DSA indexer state, exact selected set semantics.

**GdnOperator:** gate variant and dtype, conv size, recurrent matrices, per-head dimensions and transition/snapshot formulas; prefill chunk rule and step rule are semantically equivalent within tolerance, not necessarily bit identical.

**KdaOperator:** per-channel/fine-grained gate and lower-bound parameter, conv, recurrence; cannot lower to GDN scalar decay.

**DeepSeekCompressedAttention:** short raw window, compress ratios (4/128 depending on model), indexer for selected compressed layers, causal and latency/state rules; not same as QSA.

**MoERoute/Group/Reduce:** routing function/scores, selected IDs, per-token weights, shared expert, summation precision/order; grouped backend may reorder rows but not route identities.

**HyperConnections:** gated residual vs mHC Sinkhorn with shape and iteration parameters; special numerical behavior.

**Ngram/EngramLookup:** history state, map/hash, row retrieval, output dtype/scales; disk I/O is an effectful data dependency, must error on stale/truncated reads.

**Speculation:** separate drafts, target execution, verification, rollback and RNG. Draft is not a semantic replacement for target logits.

## 6. Numerical policy / legality

Introduce explicit `NumericalContract`:
- `Reference`: canonical tested precision/order as model artifact demands;
- `ValidatedTolerant`: bounded max/relative/RMS error per op with full-model quality controls;
- `ExactReplay`: same graph/plan seed and schedule expected bitwise deterministic where implementation supports;
- `ApproximateOptIn`: changes quantization/selected attention set or sampling, user visible and separately evaluated.

Do not use unqualified terms `exact` or `equivalent` without specifying which level. FP16/BF16/F32/fused MMA may differ due reduction order; a kernel can produce matching next token for short prompts and still fail long-context quality.

Legalization rule examples:
- Fuse RMSNorm and activation quantization if intermediate rounding/numeric tolerance matches policy.
- Fuse router+MoE gather without skipping required indexer updates.
- Skip final unused projections only if no state or logits depend on those values.
- Repack Q4/GGUF weights losslessly for device but record mapping.
- Reject lowering mHC to ordinary gated residual.
- Reject MLAs expanded/absorbed variant if output precision drift fails target policy.
- Reject change of sparse top-k or attention mask unless explicit policy switch and quality proof.

## 7. Pattern matching and region formation

Candidates should match exact operator subgraphs plus state effects. A model with 48 layers may have repeated GDN/MoE patterns, but residual and sparse layer variants differ. Region formation groups operations around state-safe cut points. Fusion cost estimates must include:
- bytes loaded/stored and quant decomp;
- matrix instruction efficiency vs shape;
- launches/host sync;
- VGPR/LDS/reg pressure/occupancy and code size;
- intermediate scratch and graph lifetime;
- side streams and optional IO;
- numerical reordering and quality constraints.

Support whole-layer specialization without duplicating model structure: `RegionKey` covers model semantic operation pattern + dimensions + quant + backend + numeric policy. A specialized `gfx1151` Qwen decode island can replace several SIR ops; fallback returns to canonical region boundary where tensor and state formats are converted by a validated adapter.

Do not require exact same raw buffer layout at region cut points; implement explicit `LayoutAdapter` with measured conversion cost and state version match. Compile legal conversions ahead of time.

## 8. Device plan and persistent variant management

Suggested plan cache key:
```text
semantic_graph_hash
weights_artifact_hash + quant_manifest_hash
operator/region schema version
device vendor/arch and GPU count/topology
compiler backend and build SHA + driver/runtime version
numerical/sampling policy
context capacity tier + batch width band + prefill/verify mode
packed layout ID, state schema version and kernel capability set
```

Plan variant shapes might include `decode1`, `decode2-8`, `decode9-32`, `verify2-8`, `prefill<=256`, `prefill<=2048`, `prefill>2048`, with exact choices made by profiling, not canonical constants. Evict obsolete JIT variants and bound disk/in-memory cache size. JIT compilation must not occur synchronously inside an interactive token hot loop.

### Runtime plan selection

A `PlanSelector` operates on model identity, actual device resources, number of pending token rows, context frontier, currently leased buffers, numerical policy and optional expert cache statistics. It picks a previously validated plan and requests ResourceArbiter reservations. If a candidate cannot reserve scratch, choose a smaller legal variant before rejecting request. A runtime must never lower the quantization unilaterally to fit.

A device plan includes streams, event predicates, buffer lifetimes, launch order and rollback barriers; the server thread does not dynamically iterate semantic operations to execute them.

## 9. Cross-compilation and specialization choices

Rust `KernelSpec` should be independent of CubeCL framework APIs; CubeCL is a candidate compiler. A target extension may define architecture intrinsics and validate generated ISA. CPU baseline remains native Rust. Vendor runtime calls are packaged as `DeviceBackend` FFI but not an inference-engine fork. Metal/CUDA/ROCm/Vulkan capabilities can be unequal; expose unsupported region with fallback or explicit load-time error.

For HIP devices, graph capture support is a backend capability and may be available even if a specific source project (DwarfStar ROCm) executes eagerly. Do not encode an assumption `all ROCm cannot capture`.

## 10. Independent verifier and proof harness

Every optimization can be tested by executing:
1. SIR on canonical CPU/reference (synthetic and actual model).
2. EIR generic plan on same inputs.
3. Specialized region on same state/weights/quant.
4. State transition logs and full-vocabulary logits at each frontier.
5. Forced fallback and interrupted execution.
6. Benchmark isolated region and full HTTP request.

Store shape/quant and state traces as versioned fixtures (without private model weights/secret prompts). Test:
- invalid dimensions, unmatched quant blocks, ties and sparse masks;
- token branches, snapshots, accepted prefix lengths including zero/full;
- context and chunk boundaries;
- output differences at nonzero sampling temperature;
- recovery after IO/device error;
- multi-session concurrency and branch ABA hazards.

## 11. Practical model integration walkthrough

A GLM KDA block is declared as `RMSNorm → KDA(state) → mHC transition → router/top8 + shared expert → gated outputs`. Reference may execute separate tensors; optimizer recognizes model geometry, selects `KDA(gfx1151,decode1)`, `mHCfused`, and `MoEGroupedQ2`. A resident-path graph launches without host routing; on an expert miss an asynchronous IO stage produces a fresh validated slot generation before kernel continues. State is provisional until step ends. If ROCm cannot support a special `KdaOp` kernel, fallback reference KDA only at a legal region boundary while other operations remain specialized.

A Llama dense transformer instead lowers to optimized attention, FFN and KV. It does not pay for MoE expert-cache or GDN state machinery.

## 12. Performance and maintenance controls

IR canonicalization deterministic, region hashing stable within schema, reproducible compiler logs, readable plan dumps; all plan changes logged with reasons and benchmarks. No feature flag grows into an unbounded parallel semantic implementation. Keep kernels documented next to source and a machine-checkable capability catalog to prevent drift. Use explicit typed Rust errors rather than fallback-by-panicking. Versioned schema migrations required for persistent snapshots.

## 13. Pending design proof

- Formal effect/alias model expressivity and verification cost.
- Scalable symbolic-shape specialization without compile explosion.
- Ownership of state under mixed batched speculative execution.
- Rust GPU codegen quality and custom intrinsic path on `gfx1151`.
- Typed state layout conversion cost and when seamless fallback is impossible mid-token.
- Global plan optimization versus tractable local heuristics (choose cost model only when empirically supported).

These are P01/P04/P05/P10/P15/P16 research tasks, not pre-decided solutions.

## 2026-10-10 integrated v2 addendum — complete compiler partition

**Supersedes the three-stage-only interpretation where it omits asynchronous resource scheduling.** The authoritative design has SIR (typed model SSA + explicit state effects), RIR (legal pure-region fusion/layout/quant alternatives), **KIR** (target kernel codegen/registry branch), **CIR** (explicit async buffers, stream/timepoints, host/SSD/remote operations, graph capture legality), then immutable **ExecutableBundle**. Read `ASYNC_RESOURCE_COMMAND_IR.md`, `ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md`, and the comparative compiler research before implementing a compiler pass.

The previous conceptual `ModelDefinition::build_graph` remains; `ModelSpec::kernel_plan(hw)` from the research program is **not** a semantic-model responsibility. Use `KernelProvider::candidates(region, device, quant, numeric_policy)` and bind selected candidates to CIR with memory/event validation. The pure hardware/resource plan (`PlanSource`) and per-cycle `StepPlan` are distinct from the kernel registry; no monolithic `ExecutionPlan` may interpret model math during decode.

**State-effect legality:** model matrices, recurrent state, compressed attention indexer, sampler RNG, grammar and I/O token-history effects have separate write/snapshot/commit rules. E-graph/search techniques inspired by bounded graph-search work are permitted only in bounded **pure** regions with verified equivalence and compile budgets. Algebraic rewrites may not move a KDA/GDN state transition, token hash or tentative sampler RNG across commit. Tensor padding/quant packing must carry semantic shape and source checksum; numerical policy gates reassociation and state-compatible fallback.

**An important new acceptance:** create a synthetic 3-state-domain model (full KV, GDN, sparse indexer) and prove SIR→RIR→KIR+CIR eager/capture and CPU reference produce matching logits/frontiers after arbitrary `Fork`, `CommitAccepted(n)`, `Abort`, `Recompute` and layout fallback. Verify a poisoned buffer/stale event is rejected. On the first real dense model, compare compilation/dispatch CPU overhead with hard-coded call sequence: SIR/RIR/CIR must be eliminated from the normal token hot loop. Preserve a human-readable plan dump/validation errors for debugging, but no per-token optimizer.

**Compiler evolution:** version semantic op schemas independently of device kernels and serialized snapshot layouts; a new attention math family introduces CPU op+state contract, a new GPU introduces kernel provider+caps, and a new SSD tier introduces a CIR command+resource kind, not an HTTP or model-loader rewrite. Toolchain alternatives (portable Rust GPU DSL, Rust HIP target, CUDA tile/SIMT compiler, SPIR-V Rust provider) share one capability contract instead of multiplying IR dialects.


## 2026-10-12 integration — model-independent split-output projections and task stages

Add RIR's candidate `SplitProjectionRows`: for a pure matrix projection, divide output row map into disjoint, covering subsets assigned to GPU/NPU/CPU kernels, then explicitly assemble original tensor values at a first-use barrier. The model recipe/SIR **never names XDNA2, gfx1151, XRT or fabric-clock settings**; the numerical operator and GDN/QSA/shared expert effects remain unchanged. A transformation is legal only if every source/output row, biases, per-tensor scales and quant block geometry are covered; downstream consumers can run early only if their inputs do not depend on missing rows. A cross-row normalization or router top-k cannot be incorrectly split before the reduction. Test an equivalent unsplit reference for full logits and all state-domain positions.

The first concrete case is the `mikealanni/gufo` fork: eligible 4096-token-multiple prefill does GPU+NPU row-slice GEMMs for GDN **z**, attention Q/gate and shared expert gate/up. Its block-float `v8bfp16ebs8` is a **compute encoding**, not a source checkpoint Q8_0 type; a region may be `ValidatedTolerant` but not magically `Reference`. RIR/KIR candidate must declare encode/decode and complete quality policy; CIR supplies XRT import/events/first-use join, pinned leases and failure fence. Whole-model fallback GPU-only when unsupported or hardware safety unqualified.

**Beyond text:** SIR may represent reusable mathematical stages (encoder, projector, causal decoder, acoustic/vocoder, diffusion/flow denoiser, media decoder and pooling) but does not force all tasks into one `next_token` loop. A higher-level typed `TaskProgram` declares task's stage/control DAG, iteration frontier and stream output contract. An LM token loop, ASR recognition, TTS synthesis and image/video denoiser use different state/control graphs on the *same* SIR/RIR/KIR/CIR backend. Task stages remain capabilities until independently implemented and quality-qualified. See [NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md).

## v4 refinement — two durable representations and explicit legality

Keep exactly **one canonical SemanticProgram and one compiled ExecutableBundle** with versioned identities. RIR is a **transient legal-region optimization view**, KIR a **kernel candidate/codegen view**, and CIR the **typed command/resource DAG within the compiled executable**; a separate serialized interpreter/runtime for each dialect is not required and would create maintenance and hot-path costs. A model adapter emits semantic equations/effects and never imports hardware/kernel source decisions.

`ShapeEnv` verifies bounded dynamic dimensions, fixed rank, ragged route offsets, strides, divisibility, batch/context and device/precision guard *before dispatch*; dynamic expert IDs are device data. An unknown shape selects prevalidated generic kernel rather than per-token recompilation. Closed fused model/layer candidate has the same externally observable value/state effects and numerical constraints as portable region. A compiler pass cannot publish logical TaskSession state: it can produce only **PreparedDomainVersion** and resource readiness.

Future `GradientProgram` may define adjoint/optimizer effects, but is **not** mandatory compiler/autodiff machinery for inference-first MVP. Accept a synthetic future compatibility test while prioritizing real model + GPU direct-kernel vertical slice.


---

# Device abstraction, Rust GPU kernels, code generation and backend specialization

**15 Oct exact gfx1151 specialization addendum:** [hardware candidate and physical safety contract](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md) makes EXL3/QTIP packed WMMA GEMV, Wave32 register/fragment map, LDS bank-swizzle/padding, v_dot4 INT8 and SAD trellis, skinny GDN GEMM, grouped expert fusions, and exact first-image patch-merge convolution→GEMM **candidate implementations** only. Each requires model/source/derived-quant, m/n/k, ISA/driver/compiler, physical LDS scratch shared across all warp callers, accumulation/numerics and region event/lease guard. Neither padding=5 nor grouping=16 may enter SIR as source semantics. Use reference closed region or typed Unsupported when no verified candidate; do not silently enable CPU expert offload or graph capture from external performance claims.


> **v4 governing contract (2026-10-12):** Detailed technical mechanisms in this supporting spec remain useful, but the [minimal architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [corrected composition interfaces](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [execution/state protocol](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) and [task/compiler refinements](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md) **supersede older sketches** whenever they conflict. In particular: **StateDomains only Prepare**; TaskCoordinator performs one PublishRoot; CIR only reports readiness; global resource admission is coarse with device-local allocation; TaskDriver is trusted minimal stage control; RIR/KIR are transient compiler views; GPU-only fallback and numeric/safety gates remain. No implementation is asserted.


**Objective:** support fully Rust-maintained inference logic and custom kernels with peak GPU performance where physical hardware/driver allows, while preserving portable canonical operators. CubeCL/CubeK is a leading *candidate*, not approved mandatory dependency; physical `gfx1151` feasibility gates selection.

## 1. Backend interface and invariant

A backend handles **devices, memory, kernels, stream/event lifetimes, graph capture and errors**. It is not responsible for model interpretation, scheduling, tokenizer, speculative acceptance or resource policy.

Conceptual traits:

```rust
trait DeviceBackend {
    fn capabilities(&self) -> Result<DeviceCapabilities>;
    fn allocate(&self, request: BufferRequest) -> Result<BufferLease>;
    fn copy_async(&self, cmd: CopyCommand, deps: &[DeviceEvent]) -> Result<DeviceEvent>;
    fn compile(&self, kernel: &KernelSpec, opts: &CompileOptions) -> Result<CompiledKernel>;
    fn launch(&self, kernel: &CompiledKernel, args: &LaunchArgs,
              deps: &[DeviceEvent]) -> Result<DeviceEvent>;
    fn capture(&self, region: &CaptureRegion) -> Result<ExecutableGraph>;
    fn wait(&self, event: &DeviceEvent, deadline: Deadline) -> Result<()>;
}
```

Exact async Rust ownership/Send/Sync/ffi types must be determined by implementation. A `DeviceEvent` includes device/stream/generation and must not accidentally call a blocking synchronize on the scheduler executor.

## 2. Capability model

Record vendor, chip/architecture target (`gfx1151`, `gfx1100`, `gfx1201`, `sm_89/90/100/120/121`, Apple GPU generations), waves/warps, max threads, local/LDS/shared memory, VGPR/SM registers, matrix instructions (WMMA/MFMA/FP4/INT8/BF16/FP16), subgroup/shuffle, FP8/FP4 support, atomics, graph support, peer access, RAM/VRAM/pinned mapping limits, transfer bandwidth and versioned driver/runtime.

**Capabilities are verified by runtime probes**, not solely static tables. Distinguish a reported feature, successful compilation and successful execution of a small parity kernel. Unsupported precision may use validated conversion without silently changing quantization and quality.

## 3. Rust kernel source design

The user asked for all Rust. The engine must not turn into a Rust wrapper around another C++ model server. Rust-written kernels should compile to device ISA through a Rust GPU DSL/backend or custom compiler path; normal host GPU runtimes may be accessed via bindings depending on final O-003 decision.

Candidates:
- CubeCL/CubeK for expression, tiling, matmul, autotuning, CUDA/HIP/Metal/Vulkan;
- dedicated `gfx1151` Rust kernel lowerer with architecture intrinsics/LLVM when CubeCL misses key instructions;
- Rust-written CPU SIMD reference/optimized kernels;
- vendor BLAS as an *optional execution candidate* if final all-Rust policy permits driver/library calls, without making model execution dependent on another engine.

Every kernel `KernelCandidate` advertises exact supported shapes/quantization/position/state/memory alignment/numerical behavior/capture and scratch. Plan only runs a kernel if all preconditions hold.

## 4. Output contract and numerical precision

A kernel must specify:
- input logical/stored dtype, block quant scale and packed layout, strides and pointer alignment;
- output dtype/accumulator precision and any reduction/fusion order constraints;
- required zeroed/preserved scratch and whether it writes beyond logical shape padding;
- valid model geometry and row-count ranges;
- state input version and output transition;
- async event and synchronization semantics;
- numerical parity oracle with tensor and full-logit tolerances;
- deterministic property under fixed device plan where relevant;
- expected critical-path performance regime and fallback equivalent.

A successful compile is never sufficient. Tests include bit patterns at min/max quant, block boundaries, ragged rows, masks, zero/invalid expert IDs, NaN/Inf policy and old output guards.

## 5. Kernel families and target-specific strategies

### Dense FFN and projection
Decode1/low rows: memory-bound GEMV/MMVQ, group output rows and minimize load traffic. Prefill: shape-tuned GEMM/WMMA, reuse weights in shared memory. Speculative verifier: 2–8 row MMQ/compact GEMM; use graph capture to reduce launches. Q8 or mixed Q4/Q5/IQ2 format decoding inside tile rather than full materialize where beneficial. Ensure padded K dimensions not mistaken for mathematical inputs.

### Routed MoE
Separate GPU router top-k and weight table lookup; handle scoring bias/sigmoid/softmax exactly. Build token→expert assignment map and expert→token compact worklist entirely on device where possible. For small rows, per-expert GEMV; for many rows, group by expert and use grouped GEMM. Shared expert may run concurrently with routed expert and/or disk prefetch if no ordering hazard. Scatter and reduce in numerical-safe order. Deterministic mode may use two-pass reduction rather than atomics; speed policy requires measured numeric drift/quality checks. Distinct expert dense/down quant paths can be selected.

### Recurrent GDN/KDA
One-token state update is latency and register dependent; chunk prefill is matrix-friendly. GDN and KDA use model-specific gate types (scalar/per-channel) and conv history. Special fused kernels must preserve state after each token required for speculative rollback. Prefill chunked scan has to pass independent recurrence oracles and multiple chunk boundaries. Snapshot tiles can be written to small side buffers only at required rollback cuts.

### Qwen Sparse Attention
GPU indexer score/selection with causal masks, block grouping/pooling, top-k and empty/masked cells. Avoid CPU fallback to top-k in critical decode path if it creates context-depth scaling/round trips. Bounded scratch and register allocation important at 128K. Selection, attention and numerical semantics must match model; proof cannot silently change selected budget.

### GLM sparse MLA + KDA
Compressed latent KV `c_kv` (NoPE where appropriate) versus expanded head KV must be explicit incompatible layout types; absorption saves KV bytes but changes projection shapes. DSA score top-k, query grouping, FP16 latent shared-memory tile boundaries, and KDA recurrent step need separate tuning. Documented GLM has 34 KDA + 11 sparse attention layers, mHC repeated. Optimize prefill and decode separately.

### DeepSeek compressed attention
128-token raw sliding KV, older 4:1 / 128:1 compressed rows depending on layer; eligible indexer layers select historical rows, other layers use compressed history directly. Matrix kernels may fuse gather+softmax/value, but cannot discard required pooling history. User-visible context extension performance is measured not inferred from claimed max context.

### Hyperconnections
mHC/Sinkhorn and gated residual operations have distinct formulas. Kernel needs full width, mixing/normalization behavior, snapshot legal boundaries and FP32-sensitive numeric policy. Fusion allowed only after full-model checks.

### Quantized LM head and sampling
Support wide vocabulary head with direct row tiling, transparent top-k/top-p/min-p and stop/penalty semantics; sampled MTP proposals may need different candidate selection from target's exact distribution, but verifier corrects it. Avoid unqualified approximate shortlist as target logits.

### N-gram/Engram
Hash and row lookup often better on CPU/IO with small staging; table may be enormous and not GPU-resident. Keep row IDs and history deterministic; async pread/read compaction can overlap GPU work but must carry content/position identity and errors. Treat lookups as data-dependent operations, not giant dense embedding matrix multiplications.

## 6. Strix Halo gfx1151

Plan for Ryzen AI Max+395/Radeon 8060S (RDNA 3.5) and unified LPDDR. Use wave32 and carefully tested rocWMMA shapes where supported, Q2/IQ2/Q4 vector dequant, Q8/F16 projections, GPU sparse selector. Cited DwarfStar tuned prefill using 32-head/80-key tiles, specific x64/y64 IQ2 MMQ and per-block Q2_K staging. These are research references; our actual optimal tile shapes and generated ISA must be measured.

**Physical memory:** ROCm GTT/hipMemGetInfo may exceed safely available RAM; kernel code cannot solve OS memory overcommit. Device planner must interact with ResourceArbiter. CPU and GPU share memory bandwidth, so simultaneous CPU expert compute can reduce overall speed on UMA. Compare with discrete GPU CPU expert lanes instead of blindly applying Maya strategy.

**Graph capture:** distinguish driver HIP capabilities from DwarfStar's current eager ROCm implementation. Prove capture+replay state pointer safety and event semantics, or use low-overhead eager streams if capture isn't beneficial.

## 7. CUDA / NVIDIA and other targets

CUDA architectures differ on native FP4, BF16/FP8, tensor core instruction layouts, asynchronous copies and shared memory. Blackwell FP4 can make specific MoE quant kernels superior where hardware supports native FP4; Ada/Hopper may need different Q8/FP16 alternatives. Multi-GPU model sharding and library kernels optional; avoid losing shape-specialization by using generic BLAS always.

Metal on unified Apple memory: Metal graph capture/tapes and simdgroup matrix kernels, portable state sessions. Apple UMA is not identical to AMD gfx1151; model-specific memory residency and codegen should remain backend-specific.

Vulkan: broad portability fallback with subgroup/precision feature probes; extreme performance only where actual kernel features exist, not promised as default. CPU: SIMD portable reference and optional tuned architecture-specific vector loops; keep correctness and CPU-only server functional even without GPU.

## 8. Kernel planning and autotuning

Compile only bounded shape families; select candidate based on measured whole operation and end-to-end plan. Keys include chip, vendor driver/runtime, kernel build, model/op geometry, tensor packing and quant, batch/decode/prefill/verify, context and numeric policy. Static heuristics provide safe default; auto-tune with explicit cost/time budget or offline profiles, not surprise time-consuming warmup.

For every candidate gather kernel time, memory bytes, register/LDS occupancy, launches, GPU clock and power; then run a complete real-model request. Reject optimizations whose isolated improvement does not translate or causes quality/latency regression. Keep publicly documented rejected experiment records.

## 9. Direct execution design

After plan selection, host prepares flat launch parameters with stable pointers/offsets and events. GPU graph replay, if used, sees device-resident control values for changing position/next tokens to avoid rebuilding graph each step. No string name searches, tensor trait-object dynamic dispatch or per-op memory allocation at every token. Host callbacks reserved for IO/cache misses, cancellation boundaries and scheduler cycles.

**Graph safety:** captured memory addresses stable for graph lifetime; pointer updates only where supported. All scratch buffers preleased; no host CPU waiting in stream callback; device-side wait kernels bounded and failure-aware. If cache miss detected, park safely or exit graph region to host-driven event, then resume with new validated slot table.

## 10. Error handling and tests

Device loss/timeout invalidates provisional states. Slow IO cannot lead to spin forever. Buffer generation prevents use-after-free/evict. Host/device races guarded by fences/events; cross-queue copies ordered explicitly. Test with simulator/stub first, then physical GPU, sanitizer under CUDA/HIP where possible and valgrind/Miri where suitable for host ownership. Ensure NixOS loader paths and GPU permissions are handled without privileged operations.

## 11. Need-to-measure technical unknowns

- Can CubeCL generate efficient `gfx1151` WMMA and quantized matmul code, at competitive occupancy?
- How to expose wave/lane permutations, shared-memory barriers and low-level half/bfloat operations entirely from Rust-authored kernels?
- Cost and availability of low-overhead HIP graph capture and dynamic control tables.
- FP4/FP8 kernel availability on multiple CUDA generations.
- Workload-accurate SIMD CPU expert throughput on UMA vs discrete.
- Whether a dedicated custom Rust GPU IR/lowering would be warranted over CubeCL for extreme paths.

Do not answer these by architectural confidence alone; close P01 with disassembly, numerical parity and physical-device evidence.

## 2026-10-10 integrated v2 addendum — Rust GPU provider landscape and portability

**No GPU compiler is a permanent engine ABI.** Evaluate portable Rust GPU tensor DSLs, a stable Rust CUDA tile-programming frontend and optional experimental Rust SIMT/PTX source compilation, each on actually supported hardware with pinned driver/compiler capability and numerical tests. For AMD `gfx1151`, compare CubeCL HIP generated ISA with a Rust-authored direct AMDGPU/LLVM target kernel if its WMMA/MFMA/LDS/tile capability is insufficient. Vulkan portability toolchains and Rust CPU SIMD remain fallback options; Metal is a separate hardware backend, not automatically equal performance.

Source: https://github.com/tracel-ai/cubecl . **Do not equate vendor GPU runtime FFI with user permission to import C++/HIP source kernels**. The historical research `zg-vendor` escape tier remains a **blocked policy choice** until explicit source-language/licensing decision; prioritize truly Rust-authored target-kernel escape paths.

Backend registry now uses `KernelCapability` with region semantic hash, state effects, supported numerical precision, quant/storage layout, shape regime, hardware features, scratch, C IR event/lease contract, capture/eager mode, source/compiler/driver revision and verified evidence IDs. One model can mix providers at safe region boundaries. Compilation may use provider-specific internals, but model SIR/EngineCore cannot import their native types. A `CompiledKernelHandle` is held by `ExecutableBundle`.

**G0 physical proof:** on true `gfx1151`, Q8/IQ2/Q4 GEMV, wave32 low-bit grouped MoE, GDN state update and attention selector vs independent CPU+legal HIP reference; inspect emitted ISA, register/LDS, occupancy and bytes/token. On NVIDIA compatible GPU, test a stable Rust CUDA tile-programming frontend and a Rust CUDA SIMT compiler frontend as separate experimental paths, not whole-workspace pinned nightly requirement. Use real model kernel results and at least one end-to-end request to qualify. Graph captured islands must be tested with changing expert-resident device tables and fail-retire semantics.

**No hardware name assumptions:** older research described an RTX 3060/Cezanne 27GB dev box. P00 must probe actual reachable hardware before selecting test variants or demanding a new Strix machine. A 92/96GB UMA host may have different practical model fit from published 128GB numbers. See `ASYNC_RESOURCE_COMMAND_IR.md` for target-independent event/lease planning.


## 2026-10-12 integration — XDNA2 AIE/Rust source feasibility provider

Add **`AcceleratorKind::XDNA2`** to the device-capability design and a provisional **`NpuKernelProvider`** with explicit programmable AIE tile/BO constraints: fixed matrix input/output shapes and batch multiples, supported block-float encoding (Gufo example `v8bfp16ebs8`, 9 bytes per 8 signed mantissas + exponent), 32 AIE cores (8×4 in source example), kernel precompiled program/instruction fingerprints, resource queue-depth and XRT hardware-context capabilities. The Gufo fork uses `M=4096,K=2560,N=1024` and allows four NPU jobs in flight; these are **one candidate's shape limits**, not a model or KIR ABI constant. Control plane CPU, GPU and NPU all produce typed device events.

**Source language requirement is a real blocker to investigate:** the fork's AIE program is implemented through Python-generated AIE IR and C++ device source, with a C++ XRT host bridge and compiled `.xclbin`. Existing zerogravity user intent says **owned engine and kernels authored in Rust**. A Rust XRT runtime FFI binding by itself is not a Rust-authored AIE kernel. Investigate Rust-generated valid AIE device IR or a supported Rust→AIE compiler path with physical correctness and performance; if no viable Rust-owned path exists, label `NpuKernelProvider` BLOCKED, without using Gufo's non-Rust kernel source or relaxing policy. Explicit user approval is required for any alternative.

**Hardware safety and shared memory:** driver and device capability probe records XRT and ROCm, XDNA generation, IOMMU requirements, GPU-NPU shared LPDDR and fabric power domain. The supplied Reddit/README report **hard machine hangs** during concurrent NPU/GPU clock transitions. GPU-only stays the default; no startup `sudo`, FCLK pin, suspend override, BIOS/AGESA/IOMMU alteration, long-lived heartbeat or systemd deployment without explicit user action and hardware-specific validated procedure. A software NPU timeout cannot recover a totally frozen host. Track pinned import limits and DMA lease lifetime after failure.

**Validation:** independently compare NPU block-float projections with CPU reference and GPU-only Q8_0 calculations (full layers and logits), per-device worst-case numeric and MoE router/indexer sensitive margins, long context and selected model task quality; benchmark realistic (M=4096/8192) under held *same clock* baseline/experimental paths and C1–C8, plus GPU-only fallback for unknown NPU or shape. Report prefill tokens/s, P95, memory/energy and state safety, not implied decode t/s. Source details in [GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md](../prior-art/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md).

## v4 refinement — true closed-region providers and device-native loop proof

A KernelProvider is selected at **compile/load time** by exact semantic region, numeric and state-effect contract, bounded shape/ragged constraints, compute encoding, target device/ISA and physical resource plan. It can implement an entire layer/model closed region as Rust-authored fused code, yet must **not own its own session/allocator/service**. KIR is a transient provider/codegen representation; compiled handles and device-resident parameter slots live in ExecutableBundle and DeviceBackend.

A performance-qualified device-native step must show that router IDs, draft acceptance, next-step token input and sampling/grammar data remain on device where semantically legal, not incur host sync each output token. `DeviceBackend` must support async param buffer updates, event readiness and local pool allocation under global reserve. Fallback safe on unsupported shape/context, arithmetic/driver/capture or unqualified SoC power state. GPU-only executable unaffected by absent NPU driver/source compiler.

Device/kernel Rust source policy stays strict; optional driver and vendor libraries are a separately unresolved user decision, and wrapping foreign-language device kernel doesn't itself make it Rust-authored.

## v4.1 — kernel backend is a specialized form of a region-program provider

The old `DeviceBackend::compile(kernel)` and `KernelProvider` sketches describe **native kernel execution**, not all target accelerators. The single `RegionExecutionProvider` contract now accepts a **closed semantic region of any validated scale** and returns either `NativeKernel`, `CapturedCommandGraph`, `AheadOfTimeDeviceGraph` or `StaticallyScheduledDataflow` (plus carefully gated managed-state programs). `DeviceBackend` handles low-level buffer and program submission/event/teardown for its target. **Don't emulate a TPU/wafer/graph compiler by host-interpreting each op** or require a device to offer a CUDA-like single-GEMM launch API.

Backend capability includes `SupportedRegionScope`, op/quant/numeric/shape/graph control, program resident memory, load/compile/warmup costs, topology/fabric placement, collectives and `StateBridgeContract`. A graph-only backend's compiler can accept an **ephemeral interchange graph** containing only known exact supported operations; it is not a new enduring zerogravity IR. An unsupported custom recurrent or sparse op must be partitioned at a legal state/layout cut or rejected with `NoLegalLowering`, not silently approximated. A new compiler/runtime or static device program requires separate Rust-source/vendor SDK/licensing review. Native CUDA/ROCm/Vulkan/Metal kernels remain useful high-performance provider candidates and CPU-only remains independent.

**Blackwell family tests:** coherent ARM+GPU SoC vs discrete HBM/GDDR vs high-bandwidth multi-GPU rack are separate `TopologyProfile`/power and memory classes; do not assume a 273 GB/s LPDDR host inherits datacenter HBM speed. Distinguish NVFP4 (16-value FP8 scale), MXFP4 (different block scaling) and FP8/FP6 compute, physical layout conversion and quality. Graph-only TPU-style accelerator tests need static/bounded shape and verified program state bridge; wafer/static SRAM device needs large-region placement/streamed weights and honest simulator-only status until real compiler/hardware.

Full normative specification: [accelerator execution families](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md). Source/hardware refs: [platform prior art](../prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md).


---

# Global memory, expert residency, storage I/O and resource admission

Design requirements below. Implemented/tested scope and unfinished work are
tracked only in [the plan TODO index](../plans/TODO.md).

**15 Oct 2026 — multi-request physical memory and prefix-work accounting:** [Joint serving cost contract](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md) makes admission count immutable source weights once, per-session KV/GDN/KDA/draft and prefix-COW state, real active + queued prefill work and actual device/pinned/OS/SSD scratch before kernels submit. Physical GPU/host caches may be shared under source/tenant-compatible leases; selected/published/Ready counters remain distinct. More speculative rows increase unique routed experts and physical byte pressure, potentially slowing output even when acceptance rises. A prefix restored from SSD is not zero-cost, and a cached expert used by encoded-but-not-yet-executed GPU commands cannot be evicted. SERVOPT-05/12..18/21/26 exercise those combinations.


**15 October 2026 — FIRST-CLASS STORAGE-BACKED EXECUTION (new user requirement):** [Unified Virtual Tensor Residency and SSD Streaming](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md) elevates SSD streaming from an optional expert miss sketch into the same verified TensorView/physical BufferLease/DeviceWorker execution fabric as GPU-resident weights. One logical immutable SourceTensorId can materialize directly on GPU, mapped UMA, bounded host RAM, OS page cache or local SSD, with one global **byte-budgeted** ResourceArbiter and domain-local expert/row/frozen-state policies. Fast resident kernels incur no mandatory host/IO dispatch; SSD misses pay real bounded IO+DMA latency with asynchronous dependency overlap. Cache slots must be pinned from **GPU command encoding through actual completion**, including captured-but-unexecuted graph readers (DS4 #384); mixed Q2/Q4 size classes share ONE byte cap and prefill must not discard warm decode caches (DS4 #503). [SSD-01..SSD-32 acceptance and phase mapping](../research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md). Source integrity, file-descriptor identity, source bit output, UMA physical headroom, cache/QoS and actual device Ready are mandatory; no native SSD runner is claimed implemented.


**15 Oct UMA/source-loading precision addendum:** [gfx1151 and coherent-memory contract](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md) distinguishes device address space/GTT max, driver reserved, host Linux MemFree, **MemAvailable**, cgroup limits/PSI, reclaimable clean source-file page cache, pinned H2D pages and physically resident model/draft/KV/SSM/lookup tables. On 128GiB-class coherent memory a buffered 80–100GiB model read can duplicate weight bytes in clean file cache before reclaim; must predict and preserve OS health reserve. Safe known-shard fadvise is optional/restricted, never global cache purge or default SIGKILL. First check physical headroom before GPU launch; model alias/source sharing and sidecars avoid duplicate resident bytes but *per-session* draft rings/states remain charged. QTIP-13 and GFX-09..11 are future physical stress gates.

> **v4 governing contract (2026-10-12):** Detailed technical mechanisms in this supporting spec remain useful, but the [minimal architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [corrected composition interfaces](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [execution/state protocol](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) and [task/compiler refinements](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md) **supersede older sketches** whenever they conflict. In particular: **StateDomains only Prepare**; TaskCoordinator performs one PublishRoot; CIR only reports readiness; global resource admission is coarse with device-local allocation; TaskDriver is trusted minimal stage control; RIR/KIR are transient compiler views; GPU-only fallback and numeric/safety gates remain. No implementation is asserted.


## 1. Core architectural decision

Use **one authoritative memory-budget arbiter with specialized resource managers**. Model parameters, context state, experimental scratch, n-gram/Engram tables and disk I/O do not have the same lifecycle. A universal cache is wrong, but uncoordinated pools can fatally overcommit physical memory. This is especially critical for the 128 GB and 92/96 GB AMD Strix Halo targets.

This specification combines separately owned GPU/RAM/NVMe expert tiers, lease-safe fixed expert slabs, bounded immutable lookup-row IO, prefix-state cache tiers, hybrid snapshots and checked mapped quantized model sources. Named project provenance lives only in the prior-art atlas.

## 2. Distinguish addressability, residency and physical headroom

Measure and expose:
- installed and available physical DRAM;
- process RSS/working set, OS page cache and pinned/locked memory;
- device reported addressable VRAM, true separate VRAM, GTT/TTM and unified memory map limits;
- current HIP/CUDA/Metal allocations and driver-owned/staging bytes;
- cgroup/rlimit constraints, per-NUMA node memory and thread affinity;
- space needed for OS, file cache and untracked application load;
- host-to-device, device-to-host and peer bandwidth (possibly sharing same DRAM);
- local NVMe bandwidth, random latency and concurrency; filesystem/page cache influence.

**GPU virtual addressability is not free physical RAM.** For Strix Halo, the GPU may map over 100 GiB while `MemAvailable` and application safety margin are much smaller. Use conservative fail-closed preflight, dynamically recheck under external memory pressure and avoid mandatory unsafe firmware/boot tuning.

Illustrative budget (not fixed constants):
```text
safe_physical =
    max(0, MemAvailable_adjusted - OS_HEADROOM - safety_margin)
candidate_memory =
    mandatory_dense + mandatory_per_session_state + model_metadata
    + selected_expert_pool + IO_staging + temp_prefill + draft_weights
if candidate_memory > safe_physical OR any device limit:
    shrink optional pool / batch / context / prefill chunk in safe order
    else reject with exact shortfall
```

Use checked arithmetic and record request/lease context; never calculate with fixed total installed RAM and ignore other running processes.

## 3. Resource classes and default priorities

| Resource class | Owner / lifecycle | Demand characteristic | Placement principle |
|---|---|---|---|
| Dense model weights | model executable | read every layer/token | resident close to compute if possible |
| Shared expert and norms | model executable | active every applicable token | resident if beneficial |
| Routed MoE experts | model pool | sparse, skewed choices | dynamic cache by layer/class/cost |
| KV pages / sparse latent | session | grows with context | paged GPU then RAM/disk if valid |
| Recurrent GDN/KDA state | session | large mutable fixed shape | GPU resident active, frozen snapshots tiered |
| Sparse indexer history | session | grows/compresses with context | model-specific compressed ring/pools |
| MTP/draft weights | model option | only if activated | evaluate memory/benefit |
| Vision/audio weights | model option | sporadic | workload/budget tiered |
| N-gram/Engram table | large file | tiny row random accesses | disk primary; bounded row staging/cache |
| Prefill activation scratch | execution plan | short bursts | borrow from optional pools with leases |
| IO staging | device/IO plan | overlapping read/upload | fixed ring or slab with credits |
| Persistent prefix snapshots | prefix cache | shared immutable reads | GPU/host/disk hierarchy |

## 4. Authoritative resource arbiter

Proposed Rust interfaces:

```rust
struct ResourceEstimate {
    mandatory_bytes: u64,
    optional_bytes: u64,
    peak_scratch_bytes: u64,
    pinned_host_bytes: u64,
    device_addr_bytes: u64,
    gpu_compute_bytes: u64,
    num_sessions: u32,
}
enum ResidencyTier { Device, Unified, PinnedHost, PageableHost, FileBacked }
struct BufferLease {
    allocation_id: u64,
    generation: u64,
    tier: ResidencyTier,
    bytes: u64,
    /// physically released only after all referenced device/io events
}
trait ResourceArbiter {
    fn can_admit(&self, plan: &ResourceEstimate) -> Result<Reservation>;
    fn reserve(&mut self, plan: ResourceEstimate) -> Result<Reservation>;
    fn reclaim_optional(&mut self, target_bytes: u64) -> Result<ReclaimReport>;
}
```

These are **coarse global admission** sketches. In v4 real code, a DeviceBackend local allocator draws from an approved reservation and issues fast generation-tagged RAII leases with event-backed delayed release; the central ResourceArbiter must **not take a lock per token/kernel allocation**. Memory pressure notifies the coarse arbiter, which revises quotas/optional pools at safe boundaries. A reservation is a *cap*, not a guarantee that `malloc` cannot fail; execution must catch allocation failure and abort safely. A requested expert-cache size is not a physically guaranteed allocation.

Admission order:
1. validate artifact and desired context/modalities/quant; estimate mandatory tensor/state weights;
2. query physical/GPU topology and current use;
3. reserve OS/device headroom and mandatory buffers;
4. consider batch/session limits, context length, prefill chunk;
5. allocate remaining optional expert cache/draft/cache state based on expected benefit;
6. compile/capture plan with compatible stable pointers;
7. admit only when all mandatory leases ready; expose clearly chosen sizes and residual headroom.

On growing context or concurrency, rerun budget and shrink optional caches as legally possible; if mandatory state cannot fit, reject new request or provide explicit user-facing adjustment, not corruption.

## 5. Expert store organization

**Immutable backing source:** model file/GGUF shards, metadata offset/stride/type per `(layer, expert, projection)`, SHA/tensor manifest and optional imatrix/quant config. Read-only at runtime; page-aligned when useful.

**Mutable resident table:** `ExpertKey = (model_id, layer, expert_id, quant_layout_id)`; maps to slot `(allocation_id, generation, type/class, device addr, valid_until_event)`. GPU sees a compact current table for the model/region. The table should be updated atomically or via ordered generation publication so kernels never see new IDs with old pointers.

**Slot layout:** fixed-size class/layer slabs with deterministic padded expert sizes rather than allocate/free 11 MiB blobs per miss. Policies differ by backend: on PCIe discrete, pinned RAM can hold complementary expert set and CPU vector lane; on UMA, extra pinned copy often wastes scarce bandwidth and memory. Per-layer partitioning protects Maya-like hazards, but can reduce flexibility; measured capacity tradeoff vs pooled slots with leases.

**Residency policy:** use history (LFU/LRU/skew), miss and transfer cost, model layer/projection differences, multiple session working set and available memory. Preload known popularity profile where valid; dynamic adaptive predictions are hints not correctness. Correctness MUST NOT rely on expert being predicted. Pool can fill completely with all experts on large unified memory: avoid reserved idle spares unless needed for safe DMA replacement.

## 6. Fast resident expert path

```text
GPU router:
  route selected IDs & weights
  read device-resident slot table with generation validation
  group token rows by expert
  compute expert matrices from resident pointers
  aggregate results
  publish layer state/output event
```

No CPU copy of selected IDs, no per-layer host round trip, no global device synchronize merely to read routing. If all selected experts reside, CPU service thread can be asleep. Pointer table must be legal under captured graph replay (device-side data rather than stale baked host pointers, depending on graph design).

## 7. Expert miss path and async event protocol

```text
GPU router detects missing id(s)
  -> publish request (model/layer/IDs/expected table generation) to host-mapped ring
  -> safe dependency wait or exit current graph island
host IO service validates source + slot availability
  -> acquires lease on victim slot only after all readers/queued work are quiesced
  -> disk/pinned host read with checksum/length check (can use concurrent pread)
  -> async upload or CPU lane compute if measured superior on this topology
  -> update slot table + publish completion with release/acquire memory ordering
GPU resumes gated compute after valid completion, or aborts on failure/timeout
```

The GPU cannot spin indefinitely if host crashes or SSD fails; design bounded wait/progress counter and host-side cancellation/timeout recovery. Host and device memory ordering must be tested for HIP/CUDA specifically. Ring overflow, duplicate requests, eviction races and changing model/session epochs must be handled.

Do not over-evict active expert weights because a victim slot is being read by *another concurrent session*. Use generation leases and event completion, not only "victim from same layer" assumption, when batching across sessions.

## 8. Async SSD and NUMA

Options `mmap` + OS page cache, `pread`, `io_uring` and direct IO only after testing alignment/filesystem/queue behavior; portable fallback to bounded synchronous file reads on a worker pool is acceptable when async primitives unavailable.

For large prompt prefill, aggregate selected experts by layer and issue future reads while current layer is computing. Use multiple staged buffers only if their occupied RAM and queue depth yield net benefit. For decode, random expert misses are critical path; priority should favor current token and a known next layer.

NUMA-aware pinned memory placement and CPU pool threads can reduce PCIe costs on multi-socket machines. On Strix Halo, NUMA complexity often unnecessary; physical memory contention dominates.

Never automatically turn arbitrary model paths into network fetch operations. Downloaded model identity and checksums verified separately.

## 9. Disk-only lookup row service

Qwen n-gram and DeepSeek Engram tables are not giant MoE expert matrices. They require small indexed row reads, often BF16/native FP8 reconstruction. Data structures:
`LookupIndex{artifact_sha, tensor_offset, row_size, row_count, encoding, hash_table_schema}`
`LookupRequest{session_epoch, token_positions, row_ids, expected_generation}`
`LookupResult{verified_row_ids, staged_bytes, event}`.

Hash and row selection must match official model algorithm exactly (including history/window/padding). For repeated rows, deduplicate reads without changing output order. Use a bounded read cache sized by measured locality and physical RAM, not file size; on corruption or failed read, abort dependent transaction. Cache invalidation by model artifact/version, not file name.

DwarfStar Qwen Q2 example keeps ~95.37 GiB BF16 n-gram on disk while 41.73 GiB main/MTP weights can be resident; different model quant/quality than a closed tuned reference's lookup table. Never claim both have identical bandwidth need.

## 10. KV, prefix and recurrent state tiers

Attention KV may use page-size/batch optimized layout. Full context, sliding rings, latent compressed MLA and DeepSeek compressed history each have distinct address formula and eviction safety. Prefix cache uses immutable snapshot key and may share page memory across sessions; mutable tail COW protected. Recurrent state snapshot sizes and costs need explicit budget; offload only frozen copies, not in-flight mutable buffers. Offloaded state can often be cheaper to recompute from prefix than read from disk; scheduler compares costs.

GPU/host/disk movement is not always supported for every state type. Unsupported-tier fallback must be explicit. Never reinterpret expanded KV as latent KV. Do not evict a prefix still referenced by sibling session without COW/immutable ownership.

## 11. Dynamic scratch borrowing

Prefill may need GiB of temporary storage not used by decode. Arbiter can borrow cold optional expert cache capacity, but requires:
- prove no in-flight kernel holds victim leases;
- evict/demote optional experts safely;
- allocate bounded scratch with state generation and exact lifetime;
- run prefill;
- release scratch after GPU event;
- optionally prewarm experts for decode if justified;
- preserve mandatory state and OS headroom throughout.

Borrowing cannot be implemented as blindly mapping two overlapping buffers. Compare borrowing time/eviction cost versus smaller prefill chunk and reduced GEMM efficiency; select by measured benefit. Avoid second full scratch allocation if model can logically use tail of pool under strict exclusivity.

## 12. Safety and deployment

- default conservative memory budget, no OS-wide overcommit;
- warn on swap pressure; avoid unsafe `mlock` entire model;
- cgroup awareness and bandwidth competition;
- Linux `MemAvailable-CmaFree` adjustment where hardware kernels/CMA affect reporting; don't assume same signal on other OS;
- optional watchdog monitors physical memory threshold and aborts benchmark/load before host instability;
- protected cached prompt/session data on disk; user opts into persistence;
- pack source files immutable and checksum validated;
- model shards, staging/temp files placed under controlled paths with safe permissions.

## 13. Required test matrix

Synthetic 0/1/8/288/512 expert routes, duplicate and skewed routing, cold/hot alternation, cache sizes 0/1/half/all, forced corrupted SSD/read-only model, missing block, ABA slot reuse across concurrent requests, draft rollback during cache eviction, prefill scratch borrowing, context growth and server cancellation. Measure OOM-safe refusals. Physical tests on discrete PCIe, 92/96/128 GB UMA if available, and at least one different backend; record memory pool telemetry and clean teardown.

## 14. Known research hazards / unapproved constants

Default cache % (DwarfStar reports 80% safe in one ROCm setup), 1 GiB reserve/16 GiB headroom (Maya-specific examples), exact slot counts, pinned pool size, sparse top-k and prefill batch size are *reference configurations*, not portable zerogravity constants. Decide through measurements, hardware checks and explicit tested defaults.

## 2026-10-10 integrated v2 addendum — research-grade KV/expert algorithms governed by CIR

Adopt **research expert-tier specifics** as measured policy candidates: size-class slabs, per-layer allocations/ceilings, fill-only startup, decayed LFU+recency protections, profile-derived hotlists, device-side resident pointer table, pinned staging/O_DIRECT/io_uring vs mmap/read-ahead, one-blob expert source and host `publish` gate. Historical values such as 16 workers, 64 routes, 96 swaps, 20GiB reserve, 2ms coalescing and 3 misses are **research configurations**, not universal defaults; derive per machine profile by physical proof and source license.

**Allocator layering:** global `ResourceArbiter` controls physical GPU/UMA/CPU/OS/pinned reservations; separate `KvPool` implementations (paged baseline and contiguous extreme), expert slots, ngram/Engram disk row cache, prefix snapshots, encoder cache and scratch are all **clients**, each with domain-local eviction rules and global accounting. Radix prefix index points into the same paged pool; it must not create its own hidden allocator. The smallest valid cache frontier for hybrid models comes from `StateGroupCodec` intersection, not plain KV page count.

**CIR effect/timepoint integration:** `Acquire` and IO staging requests consume budget; `ReadArtifact` verifies immutable source identity and exact length; `Transfer` gets device event; `PublishResidency` updates slot pointer/generation only after all readers quiesce; `Dispatch` owns read leases; `Release` waits event. In a fully resident MoE decode, no per-token host route read. Miss path has bounded host ring and deadline; no GPU spin forever on IO failure. State snapshots are frozen session context and never treated as interchangeable model expert blobs.

**Policy decision:** host-visible mapped memory on Strix Halo shares LPDDR bandwidth with CPU; "promotion" from host to GPU may be a registration/alias change, **not** more physical RAM. Dynamic CPU expert lane only if measured net benefit. SSD row lookup table of 95/189GiB remains indexed file/optional tiny cache, not mandatory GPU residency. Scratch borrowing legal only when optional victim pool has no live leases and OS headroom remains valid.

**New experiment:** compare complete CIR scheduling of next-layer prefetch, resident/streamed expert grouping and prefill scratch reduction against handcoded host-stage baseline; measure critical-path latency and memory peak under cold/hot SSD and concurrent sessions. No claim of true asynchronous benefit until driver/event traces show overlap.


## 2026-10-12 integration — pinned AIE/NPU buffers and shared physical ownership

Extend global resource inventory for **XRT device/host buffer objects, GPU-mapped pinned host allocations, immutable prepacked NPU GEMM weight slices, A/B/C staging, instruction/program memory and outstanding DMA**. The Gufo fork imports `hipHostMallocMapped` pages into XRT user-pointer BO; an isolate mode copies to private XRT BO. Neither technique adds physical RAM: aliases may refer to the same LPDDR and **all pinned/duplicated allocations count toward OS-safe admission**. Shared-mapped memory requires explicit cross-API synchronization, not just a shared virtual address.

Each buffer has `(allocation, generation, owner, GPU/XRT mappings, last read/write event)` and stays pinned until both runtimes acknowledge quiescence. A timed-out NPU command can still be writing; quarantine the buffers or drain/reset correctly, never `free` based on elapsed time alone. NPU programs and weight slices may consume enough shared memory to reduce KV/expert/cache capacity, so cost planner chooses GPU-only when net TTFP/latency or safe physical memory deteriorates. The NPU can use its own program instruction BO and up to one driver-supported queue depth; do not share mutable staging inputs across active groups.

Mapped NPU buffer ownership is distinct from discrete-GPU/integrated-GPU *routed-expert ownership* and from SSD-backed n-gram tables; all coexist under one ResourceArbiter/ExecutionTopology without one universal residency policy. New `NpuBuffers` are an optional resource class, not a copy of model KV or sampler state. Early capability check can disable offload with no change to model semantics. Details in [NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md).

## v4 refinement — reservation authority versus local pool

`PhysicalResourceArbiter` owns **coarse admission, peak bounds/headroom, tenant/model/session quotas and reclaim decisions**. Each `DeviceBackend` owns efficient **local suballocation** from an approved reservation: slab/page allocator, pinned buffers/IO staging and async event-backed retirement. A central mutex may be used for rare admission/rebalancing operations but **not for each emitted token/GEMM scratch tile**. Every allocation maps to an accountable reservation and BufferLease with generation, live readers and writer/completion event; optional cache eviction cannot touch active state.

Physical RAM/GTT/driver memory changes outside our control, so guarantee conservative engine admission + safe allocation failure and reclaim, **not** absolute no-OS-OOM behavior. Use local pressure watchers and release optional cache before changing mandatory task state. Imported GPU/NPU mapped buffers count physical RAM once per aliased allocation but require **both** API event/fence retirements; a timed-out DMA stays quarantined. A specialized contiguous cache can exist next to paged state pool under same global budget without a new model serving engine.

## v4.1 — weight/program residency spans GPU, graph and static dataflow

ResourceArbiter accounts **compiled program images**, graph code cache, on-chip SRAM scratch, device HBM/VRAM, shared coherent LPDDR (actual OS/headroom), pinned host staging, remote accelerator reserved quota, program warm/load cost, runtime collectives and streamed model weights independently. Native GPU kernel residency differs from **compiled graph program residency** and a **statically scheduled weight stream**; none should be forced to emulate page-by-page local KV. Static fabrics may keep compute program on chip while streaming immutable model layers, whose source, stage and transfer cost are explicit in CIR.

A `DeviceBackend` may own opaque physical handles that cannot be exported as native pointers; state snapshots must use typed `StateBridge` codec/replay or the region restricted to stateless/no-fork modes. The logical StateRoot remains authoritative and old versions unmutated before coordinator PublishRoot. A device with static on-chip memory and limited dynamic allocation requires **compiled reservation and bounded shape policy**; OS/device pressure and program upload must be gated before dispatch. Compiled device blobs and raw physical/collective handles are ephemeral and never serialized into a persistent prefix cache.

Coherent local host+GPU systems share physical RAM/bandwidth even if pointer alias works, while HBM rack GPUs and SRAM wafer arrays have different reuse/transfer costs. Reuse one hierarchy of global admission→device-local allocations and on-device compiler-owned layouts, **not** one cache policy for all. See [backend contract](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md).

## v4.2 — one physical accounting discipline across remote model, state and cache owners

Global ResourceArbiter is a **logical aggregate quota/admission authority**, not an all-nodes one-pointer allocator. Per-node ResourceArbiter verifies its own DRAM/HBM/UMA/pinned/SSD/OS headroom, issues local reservation tickets and fast DeviceBackend pool leases. A distributed PlacementPlan must reserve **all** mandatory per-node regions, staging and transfer credits *before* launching a multi-peer collective/state migration; workers report real pressure and independent failures. Aggregate cluster memory capacity is only capacity if the transfer topology and required state/compute semantics allow the shard.

Track four distinct owners: immutable ParameterPlacement (dense weights, experts, adapter, lookup source), mutable StatePlacement (KV/GDN/indexer), immutable CachePlacement (prefix/encoder/compiled program copies) and compute RegionPlacement, all with model/quant/tenant rights. Cache locality hints can be eventually consistent; mutable remote state version/lease cannot. A remote prefix “hit” that needs GB-sized hydrate over relayed WAN may be worse than recompute, so physical IO/crypto/RTT and latency participate in admission/cost, not just byte presence.

State and expert transfer resources have bounded staging, per-flow priorities/credits, checksum/length and lease event completion; TCP/QUIC write acknowledgment is not GPU DMA quiescence. Trusted RDMA only on physically eligible registered memory, with scoped keys revoked/fenced. A lost tunnel cannot free in-flight DMA or release authoritative state; quarantine and recover from compatible committed checkpoint if possible. [Distributed placement](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md).

## v4.3 — multiple resident models under one physical ResourceArbiter

The ModelCatalog may describe very many registered immutable artifacts **without allocating GPU/system model weights**. `ResidentModel` deployment is admitted by PhysicalResourceArbiter for mandatory dense/shared/routed weights, adapter/draft/encoder, compiled program images, KV/SSM/indexer/session headroom and scratch/pinned buffers **across all selected local/remote devices**. Separate **replicas of the same semantic model** need their own actual physical bytes unless device/model source sharing is explicitly proven; one source model **sharded across devices** is one deployment, not N replicas.

Life cycle: verify→reserve→compile/load→warm→ready→idle/draining→evict after all outstanding TaskSession/DeviceWorker/StateRoot/IO/DMA generation leases are quiescent. `RegisteredModel` remains available after unload. Model prewarm/pin/keepalive/scale-to-zero policies are soft except an explicitly admitted hard pin under quota; no unlimited resident model promise and no unsafe GPU virtual GTT RAM inflation. Before unloading idle source weights, ensure any desired restorable session state has a valid frozen full-state snapshot/replay or a clear session expiration policy; **never evict an active unsnapshotable session** to serve another model.

Cold-load and model-swap cost is an explicit admission/scheduling term. Prevent thrash from alternating huge models via load dedup, hysteresis, warm TTL, prewarm priority and per-tenant fairness. Evict optional model/prefix caches and safe cold idle models before refusing, but don't silently switch source quant, trained top-k or route to another model due to OOM. A model may use multiple GPUs or authorized remote nodes, whose reservations/tenants and state/weight/cache placements are already governed by v4.2. [Router contract](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md).


---

# Session state, prefix caching, snapshots and transactional semantics

**15 Oct 2026 — generalized hybrid prefix frontier:** [Joint scheduling/prefix contract](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md) requires the **largest source-complete, compatible prefix across every required StateDomain**, not just token hashes or an intersection of two KV groups: dense KV, SWA, GDN/KDA/SSM, MLA/QSA/DSA indexing, mHC/MTP/DFlash, processor/media state and sampler. Cache identity binds original/derived artifact, tokenizer/template/processor, positions and numerical mode, exact committed state version and tenant ACL; restore from RAM/SSD competes economically with recompute. Missing recurrent checkpoint means shorten reuse or replay, never claim all cached tokens reusable. Forks are COW, with encoded GPU readers pinned through actual completion. SERVOPT-12..18 and 26 test N-domain cache mismatch and tenant security.


**15 October 2026 — DISK STATE IS NOT EXPERT SOURCE:** [Virtual residency/SSD contract](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md) shares physical IO/BufferLease but keeps **immutable routed expert bytes** separate from **mutable, tenant-private committed KV/GDN/SWA/prefix StateDomain snapshots**. Disk KV/prefix restoration needs exact model/quant/tokenizer/source/session/epoch compatibility, integrity and optional encrypted/private persistence; saved StateRoot cannot be restored merely by mapping a GPU pointer. A disk save after committed root may append asynchronously, but cannot publish uncommitted speculative state or free in-use GPU cache. DS4/specialized-engine disk resume prior art is not proof of source-compatible constant-time GPU restore. Tests SSD-27/28; unresolved retention/consent policy explicit.


**15 Oct hybrid cache/draft addendum:** [MiMo/GLM/Qwen state contract](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md) requires independent source per-layer full paged KV, sliding-window **fixed per-session rings**, GDN/KDA/MLA/mHC/indexer and trained draft caches, with generation, source position, window lookahead and rollback. SWA ring bytes are **not KV per-token**; DFlash has its own ring/hidden tap and physical charge. Complete accepted StateRoot includes draft target verifier effects, RNG/grammar/tool response, and optional MTP/eh_proj identity. No sharing mutable cache among sessions; single TaskCoordinator retains publish authority. Tests HYB-06..12 and existing snapshot/version/ABA tests qualify.


> **v4 governing contract (2026-10-12):** Detailed technical mechanisms in this supporting spec remain useful, but the [minimal architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [corrected composition interfaces](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [execution/state protocol](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) and [task/compiler refinements](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md) **supersede older sketches** whenever they conflict. In particular: **StateDomains only Prepare**; TaskCoordinator performs one PublishRoot; CIR only reports readiness; global resource admission is coarse with device-local allocation; TaskDriver is trusted minimal stage control; RIR/KIR are transient compiler views; GPU-only fallback and numeric/safety gates remain. No implementation is asserted.


This specification unifies paged KV, token-prefix indexes, hybrid recurrent/indexer snapshots, serialized session histories and event-safe resource ownership under one full-state transaction. **A correct prefix snapshot must represent every required state domain at the same logical frontier.**

## 1. The distinction between state and model parameters

**Immutable model lifetime:** checkpoint tensors, converted packed layouts, dense/shared weights, routed expert source metadata and lookup table sources. Multiple sessions share these. Expert residency may change physically; tensor identity and quant semantics do not.

**Mutable session lifetime:** logical token history/frontier, KV/attention caches, recurrent state/conv buffers (GDN/KDA), sparse indexer/compressor state, n-gram/Engram history, vision/audio positions, RNG/sampler, draft/MTP state and cancellation epoch. No session can mutate another session's committed buffers.

**Short-lived invocation lifetime:** prompt batch activations, quantized activation staging, scratch, provisional speculative rows, in-flight GPU/IO events, draft proposal buffers. These may be pooled only under lease/generation rules.

## 2. Session data model (suggested, not final code)

```rust
struct SessionIdentity {
    model: ModelIdentity,
    semantic_schema: u32,
    state_layout_schema: u32,
    numeric_plan_hash: [u8; 32],
    rendered_prefix_hash: [u8; 32],
    position_policy_hash: [u8; 32],
}
struct SessionFrontier {
    committed_tokens: u64,
    request_epoch: u64,
    state_generation: u64,
}
struct SessionState {
    identity: SessionIdentity,
    frontier: SessionFrontier,
    kv: Vec<KvStateHandle>,
    recurrence: Vec<RecurrentStateHandle>,
    indexers: Vec<IndexerStateHandle>,
    ngrams: Vec<NgramHistoryHandle>,
    modalities: Vec<ModalityStateHandle>,
    sampler: SamplerState,
    draft: Option<DraftStateHandle>,
}
```

Each handle owns a typed lease and an exact `version`. A `Session` controls all mutation; cache and device managers own physical allocation. A finalized prefix is immutable and reusable across sessions if and only if model/quant/pos/template/layout/numeric policies are compatible.

## 3. State domains, required saved content and hazards

| Domain | Checkpoint payload | Typical hazard |
|---|---|---|
| Dense attention KV | page table, K/V blocks, position/mask/rope metadata | stale page after prefix fork, incorrect causal mask |
| Sliding-window KV | visible-ring position and overwritten region or reconstruction plan | parent/sibling ring corruption |
| Gated DeltaNet | per-head recurrent matrix, per-session short-conv history, gates as needed | speculative rejected tail changes later logits |
| Kimi Delta Attention | KDA fine-grain state and conv, clipping/decay mode | treating KDA as scalar GDN |
| Sparse QSA | raw/pooled index keys, attention KV, selection boundaries, positions | wrong top-k after rewind, stale compressed rows |
| Sparse MLA / DSA | latent compressed KV, indexer pools/keys, masks, NoPE assumptions | expanded vs absorbed layout mismatch |
| DeepSeek CSA/HCA | raw recent window, compressed historical rows, indexer for selected layers | wrong compression ratio/history |
| N-gram/Engram | recent token IDs, hashing/convolution history and metadata | wrong lookup rows after fork |
| Multimodal | encoder embeddings or fingerprinted source, visual spans/positions/rope maps | identical text prefix but different image |
| Sampler | PRNG algorithm/state, filtering history, penalties and logit frontier | repeated/consumed RNG after rejected draft |
| MTP/DSpark draft | trained predictor hidden/cache/history + proposals | draft state ahead of target |

A state snapshot that contains just ordinary KV is invalid for GDN/KDA/QSA/MTP models. A text-rendering cache key that ignores image identity is invalid. A SHA of rendered bytes alone cannot replace checking model/quant/position/format compatibility.

## 4. Transactional generation protocol

Each externally visible action is tied to a monotonically increasing committed token frontier. Session operations:
- `begin_step(parent_frontier)`: verify generation, allocate provisional state and scratch reservations.
- `execute_target`: launch state transitions into provisional/isolated writable buffers.
- `verify`: read target logits, proposals and sampling, decide accepted prefix `a`.
- `commit(a)`: publish all state-domain handles and updated RNG/token history for position `parent+a` **atomically at session level** after requisite GPU events.
- `abort`: invalidate all provisional buffers/events, restore prior committed state or force safe replay from immutable snapshot.
- `cancel`: prevent further commits after cancellation epoch; wait for or safely abandon in-flight device events before recycling buffers.

The commit must correspond to actual verified tokens; do not claim state was updated at `p+a` if one indexer or recurrence remains at `p+k`. All committed domains must have same logical position even if they store compressed representations with different physical row counts.

### Pseudocode

```text
frontier = session.committed_frontier
tx = begin(session, frontier)      // reserves buffers + branch versions
proposals = drafter.maybe_propose(frontier, policy)
verified = target.execute(frontier, proposals, tx.provisional_state)
if error OR cancelled:
    tx.abort_and_quarantine_inflight()
    return failure
decision = sampler.verify(proposals, verified.logits, tx.rng_branch)
if !tx.can_publish_all_domains(decision.accepted_prefix):
    tx.abort()
    return safe_failure
tx.commit(decision.accepted_prefix)
emit_only_committed_tokens()
```

Speculation may verify an initial seed and several proposals, so `accepted_prefix` indexing must unambiguously state whether the target seed is included. Test lengths 0..k, stop at tool/end boundaries and eos in middle.

## 5. Snapshot and copy-on-write (COW) policy

Snapshots are **immutable references to logical state**, not necessarily eager copies of all buffers. Techniques:
- KV pages frozen with reference counts; new continuation allocates new tail page or COW on mutation.
- Recurrent dense matrices: private per-session live state, deferred snapshot materialization; partially copied state tiles if proven correct; COW or simple copy chosen based on actual cost.
- Sparse indexer: append-only committed block keys can be referenced; mutable current block/ring needs private copy and exact row counts.
- Ngram/token-history: small value copy.
- Multimodal position/fingerprint: stable immutable descriptors; large vision embeddings may reuse frozen cache under matching fingerprint and model.
- Sampler state: exact value copy before proposals, but parallel draft RNG sequence must not leak into target RNG when rejected.

Snapshot lifetime extends through consumers' in-flight GPU events, disk serialization, branch forks, cache eviction and error handling. A released parent must not invalidate a still-used child.

### ABA protection

Leases include `(allocation_id, generation)`. Replacing expert/KV/snapshot slots increments generation; async callbacks must validate this generation, not just reuse address. COW mutation prohibited while frozen readers exist unless a new physical buffer is used. GPU event completion required before recycle.

## 6. Prefix cache identity and compatibility

A prefix key must include at least:
- model checkpoint and tokenizer fingerprint (not only human model name);
- quantization artifact/layout and numerical/position policy;
- exact rendered token IDs and prefix boundary, tool/historical bytes where semantics require;
- multimodal spans plus content fingerprints/encoder config and positional transforms;
- state schema and graph/effect version, compiler kernel plan compatibility constraints where exact restoration depends on them.

Plan-specific buffers may be converted to canonical state for reuse across different kernel plans. If conversion is not validated, reject cross-plan reuse and recompute from tokens; do not silently load invalid layout. Similar quantizations may yield different logits: cross-quant prefix reuse should be off by default unless deliberately qualified.

Prefix sharing needs a radix-tree or equivalent token-prefix index and a separate storage layer for *full state snapshots*. Indexing should be bounded; scores for eviction may consider reuse hits, prefix length, recompute cost, lifetime, in-memory and disk sizes, context relation and model popularity.

A model with a 40K shared prefix and eight agents should be able to reuse recorded final recurrent state rather than replaying GDN 40K times when compatible.

## 7. Snapshot persistence schema

Proposed file format:
```text
magic + schema/version + endian + checked sizes
model/checkpoint/quant/tokenizer/semantic hashes
numeric/position policy + modality fingerprint
rendered prefix identity + token IDs + commit frontier
buffer table: state domain, layer, dtype, layout, logical shape,
              codec, bytes, offset, checksum, version
optional sampler/RNG, draft state and tool/rendering history
end checksum/AEAD if policy requires
```

Do not use unchecked on-disk pointers, file-sized allocations before validating header, unbounded nesting or host-native layout without explicit version. Use strong hash to detect corruption and prevent model-mismatch reuse. Snapshot files may contain private user prompts/tool data: secure file permissions and opt-in persistence/retention policy are mandatory. Serialize without blocking GPU mutability beyond necessary event-backed snapshot freeze.

When a snapshot schema changes, either migrate with reference tests or explicitly invalidate and rebuild from text. Do not load stale states for the sake of speed.

## 8. Prefix replay and chunk boundaries

The canonical state for prefix `tokens[0..p]` must be equivalent under:
- initial prefill in one large chunk;
- chunks of 1/256/1024/2048/uneven sizes;
- snapshot load at p;
- full replay from tokens;
- branching and editing after an earlier checkpoint;
- waiting/serving queue interleaving;
- speculative verification with all rejected tokens discarded.

Numerical tolerances or plan-specific behavior may make *bit identity* unsupported across different chunk algorithms; record and separately test same-plan exact replay and cross-plan closeness/quality. Do not claim universal bitwise equivalence where tensor reduction order changes.

### Attention state compression

Some ops retain only compressed or sliding history; snapshot must hold sufficient compressed metadata and recent raw rows. A restored state that has correct physical KV allocation but wrong causal selected-index IDs is invalid. Test just before and after 4:1, 128:1 and QSA/DSA sparsity activation boundaries.

## 9. Tiered cache and memory interaction

Global arbiter can demote prefix state GPU → host RAM → disk, but must know:
- rebuild cost from token history vs bytes copied vs disk load;
- snapshot type and compression, latent vs expanded KV;
- other sessions' COW references;
- swap/staging overhead and physical available RAM;
- interleaving with expert cache and prefill scratch.

An expert cache stores model weights; its eviction cannot corrupt user state. Prefix cache stores mutable/logical context frozen at a position; its eviction may require recomputation. They share a global budget but **must not share one naive LRU policy**.

## 10. Failure and cancellation handling

- GPU launch error: mark provisional region invalid, prevent commit, quarantine GPU buffers until event resolution or device reset; do not emit unverified text.
- IO/truncated table: fail closed; re-fetch or restart safely only when state clear and row identity preserved.
- Corrupt disk snapshot: reject, delete/mark bad after logging, rebuild from canonical token history if available; no partial restore.
- Application stream disconnect: either finish a bounded committed step or abort; never reuse session slot before quiescence.
- Mid-speculation stop/tool marker: choose valid accepted prefix before state commit, rollback remainder. Retokenization of tool rendering cannot silently alter cache frontier.
- Distributed worker loss: all ranks fail and need consistent committed prefix or replay; a local snapshot is not a valid global commit by itself.
- Resource eviction in flight: lease forbids freeing until last GPU/IO reader completes; when memory demand exceeds reservation, backpressure/reject or use smaller plan.
- Power/driver reset: skip optimistic resumption unless driver and runtime can prove state integrity; replay from durable checkpoint if compatible.

## 11. Test suite design

Property-based generated token trees (fork depth, 0..k accept), deterministic scalar oracle, random batch interleavings, stale pointer slot reuse, page eviction during prefill, snapshot serialize/load corrupted byte positions, 40K shared prefix branching, image fingerprint mismatches, exact RNG and penalties. Debug mode logs state domain version/checksum at each commit and forbids invisible writes. Compare per-layer stable intermediate/last logits with reference.

## 12. API invariants for implementers

- `commit` consumes a transaction exactly once, immutable parent remains valid for all siblings.
- All held state pointers protected by a lease whose generation matches.
- One session can't be concurrently mutated by unrelated requests; request scheduler may read immutable prefix while a sibling mutates its own branch.
- Cache hit is usable only if fully validated; partial hits must reconstruct missing domains via a deterministic costed path.
- Any optimizer-generated state representation must declare canonical conversion at every fallback/snapshot boundary.
- No speculative or failed operation may advance external token counter or visible output beyond committed state.

## 13. Unresolved choices

COW granularity per state domain, durable snapshot codec, cache index persistence, quantitative thresholds for demotion and cross-plan reuse, maximum snapshot memory tax and exact cross-backend reproducibility mode. All require benchmarks and explicit policy decision; avoid hardcoding unmeasured constants in the core architecture.

## 2026-10-10 integrated v2 addendum — generalized hybrid prefix state + research frontier mechanics

The original research's `FrontierStore`/`CommitPlan { FullDirect, Prefix(n), Replay(from) }` and bounded frontier ring are now the **physical implementation strategies within** this document's complete state transaction. They are not a replacement for SIR's effect/state contract. A prefix can be committed or shared only if *every* GDN/KDA, KV, sparse/compressed-indexer, token-history, RNG, grammar, modality and LoRA-sensitive state group has an exact compatible representation at that logical frontier.

Implement `StateGroupCodec` with `state_schema_id`, `can_resume(candidate_frontier, stored_rows)`, `snapshot`, `restore`, `recompute_from`, `required_suffix`, `finalization_alignment` and `estimated_cost`; an intersection coordinator finds **common legal prefix frontier across arbitrary groups**. A design limited to two cache groups is insufficient for arbitrary hybrid attention/recurrent/indexer models; do not assume exactly two groups. Compressors that finalize only at 2048-token boundaries may require rounding down and recomputing; never claim an illegal partial snapshot hit. Canonical token IDs/rendered prompt policy, model/quant, adapter generation, multimodal fingerprint and tenant salt participate in collision-resistant identity.

**Paged and contiguous state pools:** historical research paged `KvPool` with intrusive block metadata, chained hashes, optional radix *index* over same pool and extreme contiguous reserve-all `KvPool` are complementary. Both allocate through one ResourceArbiter and are isolated by typed state leases. They do not imply separate user model runtimes; transitions happen at safe checkpoint/replay with layout compatibility.

O(1) `restore_prefix` means logical pointer/frontier change only where physical GPU buffer state has already been safely retained. GDN/KDA dense recurrence, compressed indexer rows and COW mutations may need copy/deferred materialization or replay. Rejected drafts cannot alter grammar FSM, sampled penalties or RNG. Tool/Reasoning template and hidden-state renderer must be snapshotted where necessary. Read `ENGINE_CORE_EXECUTION_AND_PROTOCOL.md` for session owner and `ASYNC_RESOURCE_COMMAND_IR.md` for buffer/event/commit ordering.

**Persistent cache:** do not port research's defective "48-byte" disk-KV struct, which totals 54 stated bytes and declares a 5-character magic as u16. Design a new field-by-field serialization with explicit fixed byte counts and checked lengths, model+token+tenant/version identity, cryptographic hash and no raw pointers. Include corruption/truncation/partial-write/fuzz coverage and migration or explicit invalidation. Snapshot contains private user content; opt-in persistence/private permissions remain mandatory.


## v4 refinement — authoritative prepared-root publication

**Supersedes any independent StateDomain commit wording:** an individual domain returns a `PreparedDomainVersion`; it **must not mutate the committed root visible to other readers**. A `StateTransaction` starting at `StateRoot(epoch,frontier)` checks all required domains, a common legal resume/acceptance frontier and all GPU/IO readiness events. **Only the session TaskCoordinator publishes one new StateRoot.** Logical atomic publication does not mean a remote/GPU physical memory write is atomic; private/COW state, deferred copies or validated replay preserve old roots until publication. An unready/failed device blocks or aborts all new public state, not individual domain updates.

A full prefix hit must match exact source model/quant/adapter/task/token/pos/modality/tenant and a common valid `CanResume` frontier across KV/recurrent/indexer/grammar/RNG. Uncommitted sampler histories and media states never enter a shared prefix. Persist verified schema data, not raw GPU pointers/driver events. Old root references retire only after all device/host readers' generation-tagged leases and events quiesce.

**Required test:** inject failure during second domain Prepare after first succeeds; old root still produces exactly its previous output/state, and no emitted new token/audio chunk leaks. Then test accepted speculative prefix 0..N and cancellation with stale completion.

## v4.2 — remote mutable state owner is distinct from immutable shared cache

**StatePlacement is not CachePlacement.** Every active TaskSession per-layer KV/SSM/sparse-indexer/ngram/modal state has a versioned primary shard handle, owner peer, lease/generation/placement epoch and full StateCompatKey. TaskCoordinator alone publishes a StateRoot referencing those immutable committed versions; peers execute provisional updates and return Ready before publication. A peer directory may advertise a cached model prefix or encoded feature, but remote hit is only valid after content, schema, position, quant, adapter, tenant and *all required domains* have been confirmed and safely imported/recomputed.

**Layer co-location:** ordinary pipeline stage peer owns the layer's KV/recurrent state beside layer compute. **Layer and state decoupling:** if attention runs at state owner, send query and compact result; if compute remains local, migrate compatible state once; direct per-token remote KV read is a distinct, usually expensive topology. `PartitionAlgebra` is required to shard softmax attention KV by token range; ordinary GDN/KDA and global selected indexers don't inherit this automatically. A shared prefix cache cannot mutate a live authoritative state root, and an old peer's lease cannot survive StateRoot owner migration.

**Migration/checkpoint:** at committed TaskFrontier reserve destination, transfer entire compatible state group (KV, recurrent, indexer, modality, RNG if relevant), validate and fence old generation, publish new root/placement epoch or retain old root on failure. Network partition/crash may lose volatile proposed/committed-but-not-durable work; exactly-once client delivery and transparent coordinator failover are not promised. All remote DMA/registered buffers remain leased/quarantined until safe physical quiescence. Details: [placement](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md), [remote protocol](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md).


---

# zerogravity — Universal region-execution backend contract (v4.1)

Design requirements below. Implemented/tested scope and unfinished work are
tracked only in [the plan TODO index](../plans/TODO.md).

**Status:** authoritative technical design refinement, 2026-10-12. **No GPU/TPU/wafer-scale/remote implementation, vendor compiler integration, driver install or benchmark was performed.** Hardware-specific first-party references and license caveats are in `ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md` (NON-NORMATIVE). The architectural goal is one **minimal provider interface** able to target CPU/GPU/NPU, local/rack graph processors and static dataflow fabrics without a model-specific runtime fork.

**Authority:** v4 `MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md`, `COMPOSITION_AND_EXTENSION_CONTRACTS.md`, `MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md` and the master plan still govern mathematical semantics, task control, buffer ownership and one logical StateRoot publication. This specification **generalizes KernelProvider** to the full region/backend space; it does NOT introduce four more durable IR representations or distributed services.

## 1. The missing abstraction is *granularity*, not another framework

Some targets efficiently launch one hand-tuned tensor tile, some capture a fused device graph, others require a **whole bounded computation subgraph**, and some physically lay out a **static pipeline across a processor fabric**. Designing all targets as `launch(kernel, pointer, stream)` would force an inefficient host simulation on compiler-centric accelerators.

**One core abstraction: `RegionExecutionProvider`** (single registration/selection seam). The existing `KernelProvider` is its **native-kernel special case**, not a second competing engine. Every provider consumes **the same closed `SemanticRegion`** with exact input/output/shape/state effects and produces a device-executable **variant** bound to a physical command/resource DAG.

Allowed granularity is provider reported, not dictated by host `KernelProvider` assumptions:
- `Operation` — one tensor/GEMM/attention or few ops;
- `FusedRegion` — several pure+effect-compatible ops including recurrence;
- `ModelStage` — whole transformer layer, encoder, denoiser, vocoder or task stage;
- `ModelProgram` — most or all math for a prepared model execution regime;
- `PartitionedProgram` — statically scheduled multi-device/wafer/collective program, possibly with weight streaming, constrained by topology and authoritative state boundary.

**Closed** means all external observable inputs, outputs and effects are known and checked. A graph compiler can own more internal operations and opaque temporary layouts, but **cannot** take control of task authentication, model source integrity, session ownership or user-visible state publication.

## 2. Five physical execution kinds, one provider protocol

```rust
enum ExecutableKind {
    NativeKernel,             // direct tensor/tile/region entry point
    CapturedCommandGraph,     // driver graph handles, persistent parameter bindings
    AheadOfTimeDeviceGraph,   // whole supported subgraph via offline compiler
    StaticallyScheduledDataflow, // device/fabric micro-schedule preplaced by compiler
    ManagedDeviceSession,     // only if state/IO/effects contract is exposed and qualified
}
enum RegionScope {
    TensorOp,
    FusedRegion,
    ModelStage,
    ModelProgram,
    PartitionedProgram,
}
trait RegionExecutionProvider {
    fn capabilities(&self) -> ProviderCapabilities;
    fn candidate_regions(
        &self, closed: &ClosedSemanticRegion, topology: &TopologySnapshot,
        numerical: &NumericContract,
    ) -> Vec<RegionCandidate>;
    fn prepare(
        &self, region: &ClosedSemanticRegion, candidate: &RegionCandidate,
        compile_budget: &CompileBudget,
    ) -> Result<PreparedExecutable>;
}
```

This is **one** conceptual Rust provider trait; the actual first implementation may use an enum/table with static dispatch instead of dynamic trait objects. The provider can return an `UnsupportedOp/Shape/Precision/Topology/StateBridge` reason; only candidates passing gates reach dispatch.

`NativeKernel` and `CapturedCommandGraph` use local stream/launch/device graph APIs when supported. `AheadOfTimeDeviceGraph` can require vendor/compiler IR import/export of a legal subset and a compiler runtime instance. `StaticallyScheduledDataflow` may depend on a fabric-wide compiled layout and resident kernel network. `ManagedDeviceSession` is narrowly permitted when **provable** state/effect and cancellation/budget semantics exist; a mere opaque inference text API is **not** a qualified model-region provider.

No extra "wafer compiler IR" or "TPU semantic model" is introduced into SIR.

## 3. Provider capability contract is richer than kernel capability

```rust
struct ProviderCapabilities {
    granularity: SupportedRegionScopes,
    executable_kinds: ExecutableKindSet,
    semantic_op_set: VersionedOpCapabilitySet,
    tensor: TensorQuantShapeCapability,
    dynamic_shapes: ShapeDynamism, // static, bounded, symbolic, ragged
    control: DeviceControlCapability, // branches, loops, iteration bounds
    mutable_state: StateBridgeCapabilities,
    memory: MemoryDomainCapabilities,
    topology: FabricTopologyCapabilities,
    transport: HostDeviceTransportCapabilities,
    lifecycle: CompilationAndProgramResidency,
    reliability: FailureAndSafetyCapabilities,
    source_and_toolchain: BuildAndLicenseIdentity,
    qualification: EvidenceIdentity,
}
```

These are **capabilities advertised by measured probe and compiled program**, not marketing assumptions. An engine may accept one model's full graph but not a different model's recurrent operator, scalar routing, custom sparse top-k, dynamic context or quant codec. Support matrix labels `RECOGNIZED, CAN_LOWER, COMPILES, FUNCTIONAL, STATE_SAFE, QUALITY_VALIDATED, PERFORMANCE_QUALIFIED`; absent true devices cannot reach physical performance qualification.

**Compile granularity/shape** matters: a static graph needing `seq_len=4096` may accept a bounded dynamic variable only where its compiler supports it. Shape buckets, algebraic legal padding and ragged guards are compiled with explicit bounds and cost. Unsupported dynamic shape uses smaller portable closed region or a different topology; no unsafe hidden truncation or unbounded JIT.

## 4. One mathematical representation, many backend lowerings

The semantic program **owns mathematical truth** independently of compiler inputs or external graph dialects. `ClosedSemanticRegion` carries:
- exact operator schema versions and tensor logical shapes/layout constraints;
- checkpoint/adapter semantics, storage quant vs compute/numeric policy, position and sparse selection;
- state effects and expected immutable original `StateRoot` + provisional domain outputs;
- task phase and loop/stream boundary (prefill, decode, draft verify, encoder, denoiser, audio/video etc.);
- reference evaluator and portable fallback cut, plus candidate operator legalizations.

Provider lowering can generate:
1. **Rust direct low-level kernel** or compiled host/device code;
2. **device command graph** with kernel and async memory events;
3. **typed external compiler graph input** (only semantically compatible operations, known canonical quant/state wrappers; do not arbitrarily serialize unsupported custom ops);
4. **static graph/fabric layout program** with compiler-managed on-chip memory and link routes;
5. **remote closed-region protocol** *only if* exact ownership/state/quality rules can be satisfied.

No `ModelDefinition::if_backend_is_TPU...` condition. Any target-specific hand-tuned entire model region remains a provider candidate replacing the same closed semantics. Unhandled operator -> compiler partitions where legal to a reference/alternative provider, with *explicit* transfer/materialization cost and state conversion. Some graph devices require a whole-model eligibility decision because frequent tiny graph breaks erase their advantage; this does not imply a new server.

## 5. Device state bridge is essential for graph-only and external fabrics

**The universal hard problem** is a remote/graph device maintaining opaque mutable KV/recurrent/sparse state while our coordinator requires atomic logical **Prepare→PublishRoot** across domains.

```rust
enum StateBridgeMode {
    ExplicitProvisionalVersions, // private candidate state; preferred
    SnapshotAndRestore,          // verified bounded snapshot/rollback protocol
    RecomputeFromCheckpoint,     // last committed input history, bounded cost
    StatelessProgram,            // encoder/pure region with no mutable state
    OpaqueUnrecoverable,         // NOT qualified for stateful region reuse
}
struct StateBridgeContract {
    mode: StateBridgeMode,
    owned_domains: Vec<StateDomainId>,
    schema: StateSchemaId,
    export_import: StateSerializationCapability,
    fork_replay: FrontierAndRollbackCapability,
    memory_lifetime: ProviderLeaseContract,
    epoch_fencing: EpochCapability,
}
```

**No provider may publish semantic TaskSession state.** A vendor graph can mutate provisional device buffers privately and return `PreparedCandidateId + EventReady`; coordinator checks its logical state root's expected epoch and publishes as one. A device with only in-place opaque state and no verified snapshot/rollback might still run **stateless encoder** or a fully owned bounded read-only stage, but may not falsely claim safe speculative session migration/cancellation. It can be restricted to one whole-session opaque mode **only under separately disclosed guarantees**, not a default portable model runner.

A managed remote inference API that does not expose lowerable math, intermediate state, full KV/RNG/quant identity and buffer lifetime should be represented as an **application-level TaskServiceAdapter**, *not* a substitute for a native RegionExecutionProvider. It can provide alternative service results but is not evidence the engine runs kernels on that accelerator or can compose fine-grained state.

## 6. Physical topology is a graph of memory, compute, links and *compiler domains*

```rust
struct ComputeDomain {
    kind: ComputeEngineClass, // CPU SIMD, GPU matrix, NPU tile, static fabric, remote
    kernel_features: NumericAndOperationCaps,
    program_context: ProgramResidencyAndCompileIdentity,
    supported_execution: ExecutableKindSet,
    scheduling_owner: MicroScheduleOwner, // device compiler, kernel runner, host
}
struct MemoryDomain {
    kind: MemoryKind, // CPU RAM, coherent UMA, VRAM/HBM, on-chip SRAM, SSD, remote
    bytes_observed: CapacitySnapshot,
    ownership_and_coherence: CoherencyRules,
    buffer_mapping: BufferAddressability,
    reservations: QuotaAndSafetyRules,
}
struct TransportLink {
    src: ResourceDomainId,
    dst: ResourceDomainId,
    bandwidth_and_latency: CalibratedLinkCost,
    coherency_and_copy: TransferRules,
    collective: CollectiveCapability,
}
```

Hardware-system profiles differentiate:
- small **coherent CPU+GPU UMA**: one physical memory pool, shared bandwidth and no pretend HBM, direct CPU/GPU alias only where actual access/fences legal;
- **discrete VRAM/HBM GPU**: separate memory and PCIe/peer transfer, native low-bit instructions and graph capture, NVIDIA/AMD architecture-specific precision;
- **rack-scale multi-GPU**: NVLink/NVSwitch or Infinity/UAL fabric, rank group/collective placement, link topology and epoch fencing; aggregate HBM cannot be blindly considered one ordinary pointer;
- **compiler-centric TPU/NPU**: device graph-compiler/runtime program handles, program-owned local memory and approved compiler-runtime transport; *not* universally raw GPU kernel dispatch;
- **wafer/static dataflow**: compiler-owned mapping/PE grid/SRAM pipeline and streamed weight sources, with on-device program lifecycle and very different warmup/context costs;
- **remote accelerator**: transport/auth/privacy/egress/latency and opaque device program; fallback to app-service boundary if full contract unavailable.

All these physical systems share the **same SIR and TaskDriver**, but may have very different `ExecutableBundle` physical descriptions and eligibility.

## 7. Program lifecycle and cost are first-class

A graph-only accelerator may spend seconds/minutes compiling, reserve model SRAM/HBM/tensor program memory and reuse a compiled model graph over thousands of steps. A GPU might compile a small quant GEMV then issue many launches. A wafer-scale static pipeline might stream weights layer by layer or pin a trained fixed model over a group of processing elements.

```rust
struct ProgramLifecycle {
    build: BuildFingerprint, // compiler/vendor runtime/driver/program version
    compile_cost: CostRange,
    executable_size: u64,
    load_upload_cost: CostRange,
    warmup_cost: CostRange,
    persistent_device_memory: ResourceFootprint,
    parameter_weight_residency: ResidencyPolicy,
    shape_specializations: ShapeBandSet,
    teardown_eviction: LifetimeContract,
}
```

**Scheduler levels stay distinct:**
1. `TaskCoordinator` owns admissions/fairness/session committed state, output order and stage boundaries (Rust core).
2. `RegionExecutionProvider` at model load chooses closed region placements and compiles/loads device programs (may call approved vendor compiler/driver).
3. **Device-internal schedule** (warp/tile/ICI/wafer dataflow/collective) is owned by the target compiler/runtime *inside the compiled executable*, not simulated one micro-op at a time on the Rust host.
4. `DeviceBackend` submits executable program handles with device-local resource leases and typed event/epoch fence; returns Ready/Failed and provisional state to coordinator.

The runtime cannot assume every graph device has an asynchronous small-kernel callback or that early chunk output is available before a whole statically scheduled region finishes. Choose region/cut sizes by **host↔device transfer and compiler warmup cost**, not maximizing number of polymorphic provider calls.

**Cost objective:** quality/safety first, then measured whole TaskProgram latency/P95/throughput/energy/cold start/tenant fairness and egress; compile/load amortization and memory residency may dominate one model request, especially graph-only remote environments.

## 8. Quantization is a typed numeric encoding, not a hardware marketing label

`StoredQuant` from immutable checkpoint, `PhysicalWeightLayout` from target packing and `ComputeEncoding` (with rounding/block scaling/reduction) must be distinct. Examples of capabilities:
- FP32/BF16/FP16, FP8 and various accumulator modes;
- block-scaled FP4 including **different** 16-element FP8 scale vs 32-element power-of-two scale; never assign them one generic "FP4" binary codec;
- hardware-specific 4/6/8-bit microscaling, block-floating NPU layout and signed integer group formats;
- specialized GPU low-bit quantized GEMV vs device matrix GEMM and larger graph/pipeline numerical policy.

A provider must pass per-op/dequant/reference and full-model/task output quality, including sparse indexer selected IDs, state recurrence and speculative distribution if claimed. **No automatic conversion** of a high-quality checkpoint into a different lossy model merely to fit a specific accelerator; a new quant artifact is a separately fingerprinted model, user policy and quality tier.

## 9. Partition, collectives and remote/wafer failures

A `PartitionedProgram` may own several cooperating accelerators and internally route tensor shards/experts/layers. Need explicit:
- `TopologyId` and `CollectiveGroupId`, rank/chip set and allocation leases;
- static/interconnect compile layout, weight-stream source and stage ordering;
- per-rank versioned model/quant/semantic/StateCompatKey and TaskFrontier;
- physical event readiness, epoch fencing and lost-rank abort/replay;
- privacy/auth/egress and whether remote model operands can be sent legally;
- never reinterpret an opaque remote model's returned string as full authoritative target tensor/logit state.

A RegionExecutionProvider may compile a remote **graph program** via an authorized compiler/driver and submit compiled work, with our Rust TaskCoordinator retaining publication. This is an **architecture capability**, not a promise a SaaS model endpoint allows custom program execution. On a provider lacking source compiler/build and state API, only external TaskServiceAdapter is possible, and its semantics are explicitly different.

## 10. Seamless design vs actual hardware implementation

| Stage | v4.1 claim for every device family |
|---|---|
| **Architecture compatible** | can describe closed SIR region, task stage, program kind, physical tiers, memory/schedule/shape and state readiness; no new model server |
| **Backend feasible** | actual SDK/compiler/driver permits source-supported region lowering without unacceptable licensing/Rust-source violations |
| **Compiles** | produced real program for actual target and shape, with sourced BuildFingerprint and no unsupported op silently guessed |
| **Functional** | ran reference-verified region/model/task and handles shape/cancellation/memory safely |
| **State-safe** | correct snapshot/prepare/fork/replay or honest constrained stateless mode; no partial PublishRoot |
| **Performance-qualified** | matched actual target workloads, model/quant/driver/power/task latency/P95/energy; compared to generic and source peers |
| **Production-qualified** | resource/security/reliability/recovery/long-run multi-tenant tests pass for exact hardware/software profile |

**No physical source/toolchain support** means `Architecture compatible`, **not** `Functional` or `Performance-qualified`. A Rust-owned core using a vendor compiler is not a Rust-native device kernel compiler; which external compiler/FFI APIs are acceptable is open user policy. Preserve CPU/GPU portable functionality when TPU/wafer/LPU SDK not available.

## 11. Minimum implementation surface and extension drill

**Do not add one crate or trait per platform.** Introduce at most **one `RegionExecutionProvider` seam** that generalizes old `KernelProvider`, and one `ProgramLifecycle/StateBridge` capability carried on a candidate. A small enum dispatch table can encode `ExecutableKind` in one Rust module. CIR already understands async events, buffer leases, IO and remote; expand its **command payloads for SubmitProgram/Collective/ExternalEvent** only when a real backend proves need. Two enduring representations remain **SemanticProgram** and **ExecutableBundle**.

**Proof of composability:** implement a fake *graph-only* accelerator with a model-stage compiler and static shape guard, and a fake *stateless static-dataflow* fabric with scripted weight stream and high compile/warmup cost. Compare both against existing CPU/GPU direct kernel with:
1. same SemanticRegion/TaskDriver and exact reference tensors/output;
2. same TaskCoordinator and Prepare→PublishRoot where state supported;
3. no new server/tokenizer/model-specific allocator/StateDomain implementation;
4. shape miss fallback and compilation cache invalidation;
5. no hidden transfer of full user prompt or model to unmanaged remote endpoint;
6. correct device-internal collective graph without host micro-op interpretation;
7. transparent `NeedsBackendCompiler/StateBridgeUnsupported/LicenseUnapproved` status for devices without actual toolchain.

Later real hardware qualification: GB10 unified and Arm64 toolchain; consumer/discrete and B200/B300 native FP4; rack topology; TPU AOT graph; AWS Neuron-style graph; static dataflow/WSE/LPU if SDK accessible; AMD CDNA, Gaudi/TT and other regional accelerators as demand supports. This is a **roadmap, not a list of already implemented devices**.

## 12. Final rule

**Architecture cannot require a new inference engine when the minimum efficient device execution unit changes from a GEMM to a whole graph or wafer-scale program.** The same verified SIR and trusted TaskDriver must lower to multiple qualified physical execution families and obey one session-StateRoot publication/resource/quality contract. A generic opaque model API that cannot expose those semantics is a separate service, not a falsely universal kernel backend.

**Absorb the mechanism, not another vendor's entire serving runtime; never claim native execution until source/compiler/hardware and state contracts are proved.**

## 13. v4.2 — one RegionExecutionProvider across network topologies

A PartitionedProgram may cover GPUs/NPUs/graph accelerators **on different physical machines**, not just chips in a static rack. Its candidate includes independent **compute region**, model weight residency, per-session state shard owner, immutable cache location and TransferPlan under TopologyEpoch/PlacementEpoch; the provider may internally own fast collective/wafer micro-schedule, while the session TaskCoordinator retains PublishRoot, admission, output and authorization. A new remote machine does **not** require a new semantic model, new TaskDriver, or a separate model-specific serving process.

**Mandatory binding:** RemoteRegionWorker program/model/quant/semantic hash, supported state layout/snapshot/Prepare, device/fabric compiler and shape, trust/data handling and physical link transfer/queue limits. A remote model API that returns only text and hides mathematical state remains a TaskServiceAdapter, not a native region backend. If a session uses remote attention with state on B and FFN on A, region cuts and transfers are explicit in CIR; if B only stores immutable prefix, hydrate verified snapshot or recompute; if a fast fabric actually permits direct reads, quantify copies and coherence. Don't “optimize” a WAN tunnel as if it were NVLink.

**Topological state consistency:** mutable remote DomainVersionHandle includes StateShardGeneration and lease epoch, while content-addressed cached prefixes are optional hints. Dynamic placement changes only at safe committed frontier, peer-group fencing and buffer/event quiescence. Model state may be split by layer or valid attention token range, but an operator-specific partition algebra proof is necessary for compressed/indexed/recurrent types. RegionExecutionProvider can hand a whole compiled graph to a remote node without the Rust host issuing per-operator RPC calls.

**Normative:** [distributed placement](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md) and [peer/tunnel state protocol](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md).

## 14. U-048 — command transport within one execution provider

The [heterogeneous prefill/replay contract](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md) refines a compiled native or
captured region with transport-specific preparation: ordinary driver launches,
vendor graph, retained queue dispatches or an attested native command body. A
public-HSA packet submitting retained PM4 is distinct from experimental direct
KMD/libdrm control. These are backend details inside the existing executable
kind/provider, not another durable IR or model runtime. Record exact loaded-code
ABI, all dispatch/effect coverage, bounded patches, route-positive physical
receipts and prepared-plan pointer ownership through idle intervals and teardown.
NPU programs similarly select qualified native-driver/optional-runtime transport
without assuming XRT or LLVM23 is universally required. Capability is still not
functional, state-safe, performance or production qualification.


---

# zerogravity — Async Command/Resource IR (CIR), ownership and compiled execution

**15 October 2026 — STORAGE-AGNOSTIC MATERIALIZATION EFFECTS:** The [first-class SSD streaming contract](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md) specializes existing CIR Acquire/ReadModel/Verify/Transfer/PublishResidency/Dispatch/Wait/Release into resident-direct and bounded miss-capable prepared graph islands. It does **not** add a third persistent IR or universal tensor interpreter. A source TensorView retains its identity across GPU/UMA/RAM/SSD while a ReadyTensorLease binds physical generation, real upload event and reader lifetime. **Encoded/captured graph readers count as in-flight even before submit**; no slot reuse until all pending device consumers actually retire, preventing DS4 #384 deterministic wrong-expert logits. Fully resident islands compile away IO requests and host routing; disk misses yield/await bounded host IO, never spin GPU indefinitely. SSD-P0..P5 acceptance in [roadmap](../research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md).


> **v4 governing contract (2026-10-12):** Detailed technical mechanisms in this supporting spec remain useful, but the [minimal architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [corrected composition interfaces](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [execution/state protocol](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) and [task/compiler refinements](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md) **supersede older sketches** whenever they conflict. In particular: **StateDomains only Prepare**; TaskCoordinator performs one PublishRoot; CIR only reports readiness; global resource admission is coarse with device-local allocation; TaskDriver is trusted minimal stage control; RIR/KIR are transient compiler views; GPU-only fallback and numeric/safety gates remain. No implementation is asserted.


**Status:** proposed, unimplemented. Extends typed SIR/RIR/KernelProvider and direct compiled execution. It uses an independently defined, small Rust-native async command/resource graph exposing IO, memory and state dependencies across device and host. Named compiler research is indexed separately as prior art; it is not a dependency or runtime to clone.

## 1. Why a command IR is required

A conventional tensor graph says `C = MoE(A, W)`. It does not express that `W` is a routed expert, may be resident or streamed, occupies a generation-tagged pool slot, requires a valid host read, may overlap another layer, shares scratch with prefill, and has a state/transaction frontier that cannot be published until GPU events complete.

Without a typed command/resource representation, the same dependency appears differently in codegen, event loop, loader, scheduler, offloader, distributor and graph-capture logic; this creates duplicate policies and cross-component bugs.

**CIR separates**: math-equivalent RIR regions and their compiled kernel handles versus actual `allocate/reuse/copy/dispatch/fence/collective/commit` commands with dependency identities, resource leases and failure semantics. A CIR instance is compiled/validated at model load or plan revision; the scheduler instantiates handles and token row maps, not an interpreted CIR op graph per token.

Sources:
- Relevant public compiler/dataflow sources and exact URLs are in `PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md` and `COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md` (research-only).
- /home/pvl/spaces/abird/research/inference/analysis/synthesis/ZEROGRAVITY-ARCHITECTURE.md §2–5
- /home/pvl/spaces/abird/research/inference/analysis/ds4/ds4-backends-distributed.md

## 2. Type/identity vocabulary

```rust
type CommandId = u32;
type TimepointId = u32;
type BufferId = u64;
type LeaseGeneration = u64;
type KernelVariantId = u128;
type RegionId = u32;
type RankId = u16;

struct ResourceType {
    tier: MemoryTier,                 // device VRAM, UMA, pinned RAM, page RAM, SSD file
    bytes: SizeExpr,                   // checked symbolic/static bounds
    alignment: u32,
    access: AccessMode,                // immutable, read_write, staging, scratch
    lifetime: LifetimeClass,          // model, session, prefix, step, rank
    layout: PhysicalLayoutId,
    state_domain: Option<StateDomain>,
}
struct ResourceRef {
    buffer_id: BufferId,
    generation: LeaseGeneration,
    offset: u64,
    bytes: u64,
    alias_scope: AliasScopeId,
}
struct Timepoint {
    producer: CommandId,
    device: Option<DeviceId>,
    stream: Option<StreamId>,
    epoch: u64,
}
```

Rust signatures are illustrative; implementing packed u32/u64 indexes, lifetime regions and dynamic shape expressions is P04–P07 feasibility work. `BufferLease` is created by ResourceArbiter from a reservation, never through a kernel compiler directly.

## 3. CIR op classes and effects

| Op | Inputs and effects | Ordering guard |
|---|---|---|
| `Acquire(resource, bytes)` | consumes reservation, creates lease/generation | checked physical budget and device addressability |
| `Release(lease)` | consumes lease and final event | cannot recycle before every async consumer quiesces |
| `Alias/Subspan` | typed subview of existing allocation | no illegal mutable alias, no byte overflow |
| `Copy/Transfer(src,dst)` | input immutable read, output write, async completion | device/host access, layout and ordering |
| `ReadModel/LookupRows` | immutable artifact and row IDs, staging write | checksum/short read and model artifact epoch |
| `PrefetchExperts` | source→staging→candidate slots, no publish yet | lease for victim and in-flight read epoch |
| `PublishResidency` | updated expert slot ID/pointer/generation table | device acquire visibility; current layer pins retained |
| `DispatchKernel(variant)` | tensor/state reads/writes, scratch and compiled kernel | semantic effects and resource guards satisfied |
| `CaptureGraph/Replay` | capture-safe dispatch subset and stable pointers | no unapproved allocation under capture |
| `Wait/Signal/Barrier` | timepoint SSA edges | correct GPU queue/host memory order, no unbounded spinning |
| `PeerSend/Recv/Allreduce` | activated tensors and rank model/session epochs | matched collective shape, timeout, authentication |
| `Snapshot/ForkState` | committed state→frozen reference and optional COW | no mutable conflict with surviving parent/sibling |
| `ReadyForPublication(frontier)` | all domain writes/events completed → **prepared candidate** ready for TaskCoordinator | all state domains same causal frontier; CIR **does not publish session state** |
| `Abort/Quarantine` | provisional buffers/state invalidated on error | references held until safe quiescence |

Not all command types must be implemented at P00; define a stable extensible command effect interface, add commands only when real model needs them. Disk and remote operations may be managed by host event threads and compiled into host reactor tasks rather than GPU graphs. CIR describes dependencies, not the implementation of kernel mathematics.

## 4. Async dependency and memory legality

CIR verifier checks:
- each write's consumers see a matching timepoint/event;
- no two overlapping mutable aliases execute concurrently;
- every buffer read is preceded by successful materialization and generation match;
- lease lifetime spans last use and deferred GPU/device event completion;
- every device command is legal on the resource tier and target capability;
- IO errors abort dependent branches and prevent state commit;
- graph capture has stable pointer/resource mapping, and a read of dynamic expert table is legal to replay;
- source/destination alignments checked for DMA or fallback to legal buffered IO;
- mutable state effects are ordered according to SIR and speculative acceptance contract;
- explicit input and output snapshot conversion at any region fallback boundary.

**Important:** OS virtual memory overcommit cannot be proven away solely by static IR. ResourceArbiter still rechecks physical memory before executing an admitted plan and catches allocation errors. CIR checks logical reservation accounting and lifetime.

## 5. Two timelines: static plan and dynamic run

**Static graph**: region commands and dependencies (dense load, QSA, grouped MoE, output) with symbolic token rows. Compile/optimize/capture when weights and physical slots initialized. Cache keyed by semantic IR revision, kernel compiler/driver and layout/shape/quant/numerics.

**Dynamic run**: StepPlan binds session/committed frontier, actual token rows, resource lease handles, current expert pointer table generation, cache hit/miss IO events, and sampler/drafter policy. It is allowed to choose between prevalidated command variants but cannot add an unverified graph rewrite in token loop.

A GPU graph may be completely resident on normal decode. When an expert miss occurs, the safe graph region yields/waits on a bounded event and resumes only once the slot generation is published. The host scheduler never assumes `hipMemGetInfo` proves physical memory.

## 6. Lowering examples

### Resident MoE decode

```text
GDN(state[p])   -> event e1
QSA(latent)[p]  -> event e2
MoE router(e1/e2) -> DeviceExpertSlots(generation)
  -> fast device count/sort/tile -> group GEMV -> reduce
  -> ReadyForPublication(frontier p+1) signals event; TaskCoordinator validates all domains and PublishRoot
```

SIR effect edges determine whether GDN/QSA may overlap. Device routing knows expert pointer table, avoiding host synchronization on cache hits. CIR guarantees cache slot reads protected by GPU events.

### Missing expert

```text
GPU route produces missing expert_id
Host-mapped request ring (bounded credits)
   -> IO Read(artifact hash, offset,len) [error-aware]
   -> Staging BufferLease
   -> VictimSlot Lease waits all readers
   -> Device DMA Upload [copy event]
   -> PublishResidency(epoch,generation)
   -> compute missing expert [async dependency]
```

Prefetch hints may be issued earlier but never change routed IDs. GPU must not spin forever. Host crashes, SSD short reads and generation conflicts abort/replay from previous committed frontier.

### Prefill borrow scratch and restore cache

```text
ResourceArbiter reserves mandatory KV+state+model
Choose prefill chunk=1024/2048 if legal
Evict cold *optional* expert slots after readers quiesce
Borrow scratch lease from freed pool segments
Large GEMM prefill + async next expert stage
GPU complete -> scratch lease released
Optional prewarm decode experts if net benefit
State commit and ready-for-decode event
```

Timepoints and buffer lease checks eliminate false dependencies and prevent accidental overlap of active expert memory.

### Distributed

```text
rank(s) handshake model + semantic/schema/quant + frontier epoch
reserve / remote send / allreduce provisional results
all ranks acknowledge matched completion
commit same accepted frontier or fail-closed and rebuild
```

CIR can describe collectives, but a distributed protocol must additionally ensure authenticated peer/epoch and crash-consistent semantics.

## 7. Optimization opportunities created by CIR

1. **Eliminate redundant H2D/D2H copies** only if two resources share validated physical alias and numeric layout; UMA mapped RAM can be zero-copy but bandwidth isn't free.
2. **Overlap independent streams/IO** by timepoint analysis, eliminating accidental host fences; do not assume two HIP streams always achieve concurrent execution.
3. **Alias scratch** when lifetimes disjoint and state effects permit, otherwise reject; inspect peak allocations.
4. **Fuse or schedule all-important kernels** with registers/LDS and occupancy constraints from KIR, not mere launch-count minimization.
5. **Prefer graph islands** for fully-resident decode, and explicit graph breaks for IO/dynamic external state; choose eager path when capture slower or unsafe.
6. **Optimize per-runtime mode**: in serving-aware kernel-tuning research 2026, eager vs graph alters the winning tactic; CIR's capture/eager flag participates in KernelPlan key.
7. **Per-token partial fallback** if legal state format conversion exists; otherwise defer until canonical frontier with accurate cost estimates.

## 8. Maintainability constraints

- A small command enum/versioned typed effect registry; **do not implement an entire general-purpose external IR or stream compiler**.
- Descriptive debug dump and validation before execution, but no per-token AST walks; compile to direct command buffers/call sites.
- One device/backend module owns stream/event APIs; kernel providers return validated handles but never allocate persistent cache outside ResourceArbiter.
- One liveness/alias verifier; future NPU, FPGA, remote worker or alternative storage path adds resource kinds and commands, not model-core changes.
- Avoid op names like `HipMemCopy` or `NvmeRead` in SIR; CIR knows hardware, SIR does not.
- Must preserve Rust-only user source policy: CIR is Rust data; optional external compiled device drivers are runtime dependencies, not hidden model execution.
- If CIR abstraction adds measurable steady per-token overhead, precompile static command arrays or inline device graph launch and confirm via benchmark.

## 9. Proof and exit gates

- Fake dual-device+IO executor implements CIR ops with simulated timepoint, deterministic failures and multiple virtual RAM tiers; 1e6 random event schedules if feasible.
- Catch intentionally invalid alias, stale lease, early release, absent expert, duplicated completion and partial graph capture.
- Compare eager vs captured region execution using same model/quant/state and measured whole response, not just GPU timer.
- Prove CPU reference SIR ↔ lowered RIR+CIR output and each mutable state version match for GDN/KDA/indexer rollback.
- Prove `CIR` isn't imposing per-token interpretation/serialization cost by output assembly/disassembly or CPU perf trace.
- Demonstrate adding a new storage class or device without edits to SIR model definitions, model-specific quant handling, HTTP and session transaction code.
- Keep latest observable quality/latency/allocations with one click introspection plan dump and per-request ModeReceipt.

## 10. Open implementation details

Precise command serialization, event/timepoint ID encoding, capture support by backend, shape/batch variants, executor code generation vs indexed function pointers, IO worker and event ring technology, plan normalization/canonical hash, and move-graph optimization search budget. These are P00–P08 proof decisions; do not freeze before the first working model and physical GPU tests.

## 2026-10-12 integration — XDNA2/iGPU cooperative projection scheduling

The source-verified [Gufo fork NPU pipeline](../prior-art/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md) supplies a real use case for CIR's async resource/timepoint semantics beyond GPU↔SSD and dGPU↔iGPU: **two distinct accelerators on one SoC execute disjoint output-row segments of the same projection** and join only at their first mathematical dependency. The model's SIR `Projection` remains unchanged; RIR forms validated row-slice regions, KIR chooses an XDNA2-compatible block-float GEMM, CIR compiles `GpuEncodeInput → PublishXrtBo → NpuDispatch` concurrently with `GpuProjectionRows` and `GpuIndependentWork` → `Wait/AcquireNpuOutput` → `Join` → state commit.

**CIR command extensions (proposed):** `PackForAccelerator`, `ImportMappedBuffer`, `ExternalRuntimeSubmit`, `ExternalRuntimeCompletion`, `WaitAtFirstUse`, `AssembleProjectionSlices`, and `QuarantineExternalDma` with target-neutral `AcceleratorKind::Npu`. These operations reuse the same timepoints/lease generation/alias checker and do not create a second inference scheduler. XRT host callbacks and BO sync are **not interchangeable with HIP stream events**; bridge cross-API memory visibility and failure atomically. If the NPU has a long-lived hardware context (the Gufo fork does), represent kernel/program slot ownership and bounded in-flight depth as resource reservations.

**Fallback:** absent NPU/driver/program, unqualified SoC safety, unsupported M/K/N or quant, insufficient pinned RAM or strict reference precision means the entire independent projection row group is assigned back to a verified GPU/CPU KIR candidate **before job submission**. A failed *midflight* XRT DMA or stale completion invalidates provisional rows, holds quarantined memory until safe, and can only replay from committed model state. It cannot blend partial NPU data with valid GPU data and declare a correct output.

**Topology and power as resources:** GPU/NPU can share physical LPDDR and a fabric/power transition domain. CIR knows `MemoryTier::MappedHost` and external DMA registration separately from GPU GTT; `ResourceArbiter` accounts pinned A/B/C and prepacked weights; `PowerFabricDomain` tracks whether concurrent operation is hardware-qualified. Software event correctness does not prevent an upstream SoC hard hang; **NPU opt-in only until qualified, and no automatic privileged clock/firmware changes**.

**Performance experiment:** on real `gfx1151+XDNA2`, instrument GPU-only held-clock baseline versus same-clock GPU+NPU with queued-but-unused and fully used NPU variants, measuring actual first-use critical path, XRT queue/cache sync, CPU callback blocking, memory contention, full logits and safety. Incorporate the fork's fixed 4096×2560×1024 BF8 tile as one candidate without hard-coding it as a universal NPU shape. See [NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md).

## v4 refinement — command readiness, not semantic commit

CIR is a **compiled physical resource/timepoint view within ExecutableBundle**, not a fourth enduring serialized IR or a generic workflow engine. `Acquire/Copy/Import/Dispatch/Wait/Join/Release` and `PublishResidency` manage events/leases/IO. The former `CommitState` is now **`ReadyForPublication`**: it certifies all required candidate buffers/host/GPU/IO work completed, but **does not publish a new TaskSession state root**. TaskCoordinator must independently prepare/validate all StateDomains and publish one root. A device-facing command can remain in a graph after this event; memory isn't freed until all physical readers quiesce.

Preserve dynamic shape guard, generation-tagged parameter/row slots and stable pointer-table identity for captured device loops. A host callback submit is not automatically a ready device event and an XRT BO alias doesn't guarantee GPU/NPU coherent load; bridge availability at first actual consumer. The compiled worker hot path submits only direct code/graph handles, not a CIR AST per token.

**Fail-fast tests:** stale peer/IO completion, partial GPU writes, detached client and two provisional steps must never mutate already committed visible state or release live DMA buffers.

## U-048 — banked stages, terminal notification and retained-plan lifetime

The [banked pipeline/replay refinement](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md) uses existing closed regions,
Alias/Subspan, materialization, Dispatch/Wait and ReadyForPublication. Prompt-bank
scheduling is distinct from same-op output-row splitting. Bind A→B edges at each
state domain's actual owner phase; preserve live-across-switch values and snapshot
cuts. A terminal failure signal may unblock a queue but is neither successful
tensor readiness nor DMA retirement; poisoned private results cannot publish.
Captured/retained addresses and loaded code stay owned for an idle prepared plan
or that plan is invalidated before eviction/rebind; outstanding work additionally
requires real retirement. Compile these checks into direct executable commands;
no extra persistent command IR, per-layer host fence or inference scheduler.


---

# Scheduler, continuous batching, prefix reuse and speculative execution

**15 Oct 2026 — precise concurrent-serving requirements:** [Joint serving, goodput and combinatory specialization](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md) clarifies unified needed-versus-computed task frontiers, bounded per-step token/verification/media work, decode/duplex latency protection **and prefill starvation prevention**, separate queued requests/queued prefill tokens/active sequences and resource credits. P15 MTP/DFlash target proposals and P16 source/quant-compatible batch plans jointly account expert-row padding, unique routes, cache residency and full rollback—not batch or draft depth alone. A small **prequalified Pareto candidate set** is chosen at safe boundaries with hysteresis; default target-only/reference path remains. [SERVOPT-01..36 future tests](../research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md). vLLM already supports continuous batching, hybrid KV and disaggregation; these requirements aim to compete using demonstrated *joint* optimization, not assert feature novelty.


**15 Oct speculation/batching precision addendum:** [exact MTP/DFlash source draft contract](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md) defines TrainedMTP/DFlash/lookup proposal-specific attention, tap, mask and mutable state; target alone verifies and commits accepted prefix, including stochastic sampler, grammar and full GDN/KDA/MLA index rollback. Work rows equal sum of (1+each draft depth), but actual cost includes grouped expert quant kernel tile/padding, unique routed experts and per-session state. Policy may back off to **target-only** on low acceptance without changing model/quant. Distinct batch B and near-tie numerical modes require explicit receipts; benchmark interactive P95 separately from aggregate committed throughput. HYB-06..18 and GFX-07/08 qualify this contract.


> **v4 governing contract (2026-10-12):** Detailed technical mechanisms in this supporting spec remain useful, but the [minimal architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [corrected composition interfaces](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [execution/state protocol](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) and [task/compiler refinements](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md) **supersede older sketches** whenever they conflict. In particular: **StateDomains only Prepare**; TaskCoordinator performs one PublishRoot; CIR only reports readiness; global resource admission is coarse with device-local allocation; TaskDriver is trusted minimal stage control; RIR/KIR are transient compiler views; GPU-only fallback and numeric/safety gates remain. No implementation is asserted.


**Architectural core:** One request scheduler controls token budgets, priority, admission and complete state commit; one device-plan executor runs fused kernels; one global ResourceArbiter reserves physical memory. The original runtime scheduler jointly considers token work, prefix reuse, routed expert/lookup IO, physical memory, speculative verification and task fairness. No guarantee that complex scheduling is superior without measured thresholds.

## 1. Entities and lifecycle

```text
Incoming API request
  -> parse/render/tokenize & validate model/modality/sampling
  -> lookup compatible live/durable prefix
  -> estimate per-session mandatory state/scratch budget
  -> WAITING (may cancel/expire)
  -> ADMITTED (reservation and state fork)
  -> PREFILLING (chunks) <--> RUNNING/DECODING
  -> optionally DRAFTING/VERIFYING
  -> commit verified frontier and STREAM emitted tokens
  -> COMPLETED | CANCELLED | FAILED
  -> release or snapshot state by cache policy
```

A request may have pending prompt tokens while older requests decode; no exclusive "prefill engine". Scheduler prepares execution groups, chooses plan variant, preleases memory, dispatches async GPU work and processes completed events. GPU execution should proceed with no host decision between resident MoE ops within a captured/specialized region.

### Request ledger fields

```rust
struct Request {
    id: RequestId,
    model_id: ModelId,
    queue_class: QueueClass,
    s_lo: LatencyPolicy,
    input_tokens: Vec<TokenId>,
    committed_frontier: u64,
    computed_prefix: u64,
    max_new_tokens: u32,
    sampling: SamplingContract,
    mode: WorkMode, // prefill, decode, verify
    session: SessionId,
    cancellation_epoch: u64,
    deadline: Option<Instant>,
    resource_reservation: Option<ReservationId>,
}
```

Code sketch only. Request data and state access must avoid copying massive token histories on each schedule.

## 2. Unified token-budget scheduling

Given global capacity per cycle (tokens, running sessions, launch budget, memory scratch, device resources), choose currently running requests and new admission in one bounded pass. For each request compute required new tokens from `pending_prefix_end - computed_frontier`; allocate up to token budget and candidate plan's supported row shape; established decode requests usually require 1 new target token or a verify batch.

Chunked prefill is a service fairness mechanism and kernel-shape optimization simultaneously. A fixed 128/256 token quantum may be good for latency but bad for large GEMM utilization; choose per hardware/workload mode, profile P95 and throughput, and retain bounded maximum waiting time.

Scheduling policy must consider:
- per-model tokenizer/encoder work and modality;
- prefix cache hit probability and compatible state availability;
- per-request priority/deadline and fairness;
- model active weights and context/snapshot residency;
- GPU compute critical-path time, queues and outstanding copy/IO;
- token rows available for grouped MoE;
- scratch and per-session KV/recurrent state budget;
- speculative verification rows and acceptance;
- whether changing plan requires state-layout conversion (cost + safety).

### Baseline fairness and admission

Use stable waiting/running queues with aging/priority and optional per-tenant quotas. Running requests must not be perpetually starved by fresh long prompts; new requests cannot evict mandatory running session buffers without safe preemption/checkpoint. Out-of-memory admission fails with actionable budget report; do not preempt by corrupting sessions.

## 3. Execution groups

A group has compatible device model, kernel plan, precision/quant, operator-region state contract and batch rows. Several sessions can share immutable weights but retain private state. Mix:
- initial/continued prefill with token rows;
- target decode with one row per sequence;
- speculative verification with several rows per sequence;
- attention/recurrent state private by sequence and position;
- routed MoE expert grouping after device router selects IDs.

Do not force every row shape into same GEMM kernel. Use separate prefill, small-batch decode and verifier plans as justified by measured performance.

## 4. Route-aware MoE execution and cost

At layer L, each sequence token selects `top_k` experts. A grouped kernel can reuse expert weights across all rows routed to the same expert. Example four Qwen/GLM sequences may yield only ~15 distinct expert IDs for 32 route assignments; the actual distribution may be much less skewed and grouping may cost more than it saves.

**Mechanism:**
1. GPU route operations produce ids, gates, numerical scores.
2. GPU builds compact assignment list `(expert, session row, gate)`; optionally radix/count sort by expert within a bounded scratch and occupancy constraint.
3. Device-side table maps expert to resident slot or miss event. Missing IDs batched without stale pointer usage.
4. Resident grouped expert computation processes rows in appropriate MMVQ/WMMA tiles; layer's shared expert may overlap legally.
5. Scatter/sum to original row according to numeric contract; update layer state.
6. Profiling records distinct experts, group occupancy, byte reuse, misses, scatter and launch overhead.

**When not to group:** single row, too many unique experts, small workload, little overlap, expensive scratch or numerics requiring strict fixed reduction not achievable efficiently. Choose simple per-row path.

**Important:** scheduler generally cannot know route IDs ahead of previous layer activations. Memory decisions can use expert popularity as hints, but correctness requires on-device routing and miss handling; no blocking host lookup every token.

## 5. Prefix-aware scheduling

A token-prefix index supplies computed token length and exact compatible state snapshot identity. Rank new requests partly by reusable state and available memory only where fairness allows. A 40K shared prefix may justify admitting a request without 40K recomputation; if state is offloaded to disk and takes longer than replay, choose recomputation based on cost.

Prevent cache hoarding by low-value/one-off prefixes. Eviction score can include future reuse, state bytes, prefix length, reconstruct time, branches and disk IO. Keep LRU/LFU details local to PrefixCache; scheduler consumes estimated cost and handles memory reservations.

## 6. Speculative decoding architecture

A **Drafter** proposes token IDs but does not authorize them. A **TargetVerifier** runs the authoritative model on proposals, returns logits and provisional state snapshots. A **Sampler** chooses accepted prefix/correction under declared numerical/sampling policy. A **Controller** chooses drafter and draft length based on measured net benefit.

Drafters:
- native MTP (Qwen/GLM) with model-matched weights;
- DSpark for compatible DeepSeek version (support checkpoint verified);
- EAGLE-like trained drafter if supported;
- small independent auxiliary model;
- prompt-lookup/copied spans/n-gram suggestions;
- disabled.

No two proposals should be combined without an algorithm with correct target verification. If drafter weights unavailable or incompatible, disable rather than invent.

### Exact sampling reminder

For target distribution `p(t)` and proposal distribution `q(t)`, stochastic speculative sampling requires acceptance/correction rules that preserve `p`; a common one-draft form accepts candidate `x ~ q` with probability `min(1,p(x)/q(x))`, and upon rejection samples from normalized positive residual `max(p-q,0)`. Multi-token/tree variants additionally require careful conditioning and RNG handling. Deterministic greedy mode validates against target argmax within selected numerical plan, not necessarily bitwise cross-kernel equality.

The exact algorithm and FP32/FP64 probability arithmetic must be independently reference tested. **DwarfStar's default opportunistic sampled mode changes target sampling distribution**; zerogravity proposal is exact mode by default with explicit approximation opt-in, pending user approval.

### Transaction for verify block

```text
take snapshot of all required state domains at frontier p
draft up to d tokens; optional prompt lookup
run target forward over d proposals in one state-provisional region
compute acceptance/correction and valid a
commit all KV/GDN/KDA/indexer/history/RNG at chosen a
discard rejected state versions, reclaim scratch, emit accepted/corrected output
maybe adjust drafter policy at request/step boundary
```

Correctness for stop/EOS/structured output/tool-call boundary: stop may occur inside verified block. Accept only up to actual semantic boundary, roll back rest; if sampling mode changes, restore appropriate pre-verify snapshot and re-evaluate after boundary rather than pretending the draft has same policy.

## 7. Speculation cost model and guardrails

Estimated benefit:
```text
committed_tps =
    E[useful committed tokens per cycle] /
    E[draft_compute + verify_compute + state_snapshot/rollback + memory/IO +
      scheduler overhead and critical-path non-overlapped time]
```

Use actual measured critical-path time, not sum where stages overlap. Controller policies: initialize conservative, sample acceptance for small number of cycles, expand/shrink depth gradually with hysteresis, bypass on poor acceptance or memory pressure, re-evaluate at context or workload transitions; do not disable speculation based on one noisy token. Minimize per-token controller CPU work and toggles that invalidate graph captures.

An extreme kernel plan can optimize verification groups using MoE weight reuse and shared projection data, but must not change sampler semantics. Draft weights compete with expert/prefix caches for physical RAM, so speculation is a resource-policy decision too.

## 8. Active batch vs queued concurrency

Explicit distinction:
- **HTTP concurrency:** multiple incoming requests being accepted/queued.
- **Session concurrency:** multiple live state buffers present.
- **Native GPU batch:** multiple independent rows computed together, potentially reusing weights.
- **Throughput:** aggregate committed token rate, with P50/P95 per-user latency.

Some source projects report concurrent sessions but execute sequentially; zerogravity must label `ordered-fallback` distinctly from `native-batched`.

## 9. Multi-model hosting and eviction

User goal implies running many model families as options; not necessarily resident simultaneously on 96 GB Strix Halo. Model manager can unload/evict model-specific immutable weights when inactive, using reference-counted session frontiers and optional checkpoint/replay. Do not evict a model that still has in-flight kernels or live sessions without explicit admission policy. Cold switching time and downloaded model disk size must be visible to the user.

## 10. Distributed scheduling and prefill/decode disaggregation

Optional P/D split and remote expert parallel when network and throughput justify transfers. Every request includes model/plan/quant and committed frontier identity; remote workers may not invent independent stochastic samples or proceed after a lost collective. Scheduler sizes network and memory budgets, and can keep local single-device fast path free from transport overhead.

## 11. Cancellation, priority and stop conditions

Scheduler assigns cancellation epochs. A request cancelled in WAITING simply releases admission estimate; ACTIVE request marks pending transaction invalid, waits for current kernel/IO events to settle, emits already committed tokens only, releases state or persists valid prefix if policy. Stop sequences apply to committed token stream; never emit speculative drafts. Slow streaming clients have bounded queues and can cause request cancellation/backpressure without retaining unlimited GPU scratch.

## 12. Metrics required for correct tuning

Per request: queue time, TTFT, prefill tokens/rate, decode and total tokens/rate, per-token P50/P95, context depth, prefix cache reused tokens and state domains, speculative drafter and acceptance distribution, num verifier forwards, output quality/error, terminal reason. Per engine: GPU active %, memory allocations, expert hit/miss, unique expert grouping, IO bytes/latency, graph capture vs eager, task fairness, request rejection, P95 under load, per-model weights resident.

Do not report generated drafts as output tokens; report committed tokens only. A 60 tokens/s repetitive draft workload does not imply 60 tokens/s unpredictable reasoning.

## 13. Tests and acceptance

- C1/2/4/8/16/32 mixed workload with different cached prefixes and route distributions.
- Simulated high-variance prompt arrivals, context depths 0/4K/32K/128K and output lengths.
- Cancellation during prefill, router miss, MTP verify and after partial tool boundary.
- Equal input model state with different scheduler interleavings: same-plan state/logits with numeric tolerances and deterministic sampling configuration.
- Draft lengths 0..8, acceptance 0..d, EOS early, RNG exact/correction distribution, draft mismatch, model mismatch.
- Forced OOM admission and scratch shrinking; no running state corruption.
- HTTP P50/P95 and aggregate throughput compared with raw engine independent of network.
- Cross-session isolation with shared weights and immutable prefix fork under simultaneous GPU batch.

## 14. Open questions for empirical resolution

Optimal fairness policy, prefill quantum by GPU and batch mix, GPU route grouping critical-path tradeoff, cost model sample frequency and hysteresis, prefix eviction vs expert cache priority, speculative exactness vs optional opportunistic modes, and time to checkpoint/restore for serving preemption. Avoid prematurely locking these constants.

## 2026-10-10 integrated v2 addendum — concrete research event loop and scheduler ownership

The implementation core is research's `EngineMsg/EngineEvent/StepPlan/WorkerDelta` single logical engine owner plus per-device worker with persistent `InputBatch` diffs, **not** a global locked session list. See `ENGINE_CORE_EXECUTION_AND_PROTOCOL.md`. A `StepPlan` references already-compiled `ExecutableBundle` variant handles, state epochs, row assignment, KV block leases and CIR timepoint dependencies. A device worker may complete computation but EngineCore alone commits externally visible token frontier across all state domains.

Use two independently constrained budgets: target compute work (new prefill/decode/verify rows) and input/encoder work; then physical resource reservations and fairness/latency rules. Research's 128/2048 mixed-prefill quanta and 2ms coalescing are **measured candidates**, not unconditional settings. A generic paged token-budget `KvPool` and low-concurrency extreme contiguous ReserveAll mode are explicit different admission/preemption policies, requiring different worker output and state region mobility; switching them is *not* a pure flag change.

Speculation retains research `DraftSource`, `VerifyMode`, per-hardware acceptance EMA+backoff, and `CommitPlan/Frontier` optimizations, but must obey the project's full typed state/RNG/grammar transaction. Adaptive depth uses **committed** tokens per critical-path time, and draft weights/extra verifier rows must be charged against global memory. Exact target-distribution sampled mode is the working fidelity default, with explicit opt-in when a mode intentionally changes output statistics. Model-specific MTP and DSpark source-artifact compatibility is mandatory.

**Joint optimization experiment:** GPU routes target/verifier candidate rows by expert; group rows and reuse matrix source only when more efficient and numerically legal. Scheduler may consider cache pressure, expert union, scratch and prefix hit, but it cannot know future expert selection before router activation; device table and bounded miss service remain authoritative. serving-aware kernel-tuning research 2026 demonstrates execution-mode tactic variation: record captured-versus-eager mode per plan.

New backpressure/failure tests: two overlapping StepPlans with grammar/tool boundary, cancel after first visible token, 0..k accepted draft, GPU cache miss and slot ABA, 32 concurrent requests and long prefill. No output until all state domains commit at same causal frontier. Emit ModeReceipt showing native vs ordered batch, actual draft acceptance, numeric policy and reason for fallback.


## 2026-10-12 integration — prefill-specific GPU+NPU candidate

Eligible large prefill matrix projections may use RIR output-row split across RDNA iGPU and XDNA2 when source quant, batch shape, NPU code, numeric quality and SoC concurrency are qualified. Gufo's fixed GEMM requires prompt groups of 4096 tokens; short/ragged prefill, decode1 and most speculative verifier batches should remain GPU-only unless new NPU kernels prove a gain. Scheduler selects among prevalidated plans, and CIR owns asynchronous GPU/NPU first-use joins.

Physical pinned memory, shared LPDDR bandwidth and NPU queue/power state count against the global budget. ModeReceipt reports actual row offload and wall-time benefit, not simply NPU presence. Speculative decoding target verifier and complete GDN/QSA/KV/RNG state remain authoritative. For ASR/TTS/image/video use typed TaskProgram stage budgets and output events without pretending all tasks are token generation.

## v4 refinement — mixed task cost, prepared state and bounded overlap

TaskCoordinator schedules **ready task stages**, not necessarily text tokens, using typed `WorkUnit` and physical budgets. Text generation stages can use target token/prefill/verification budgets, while image denoise, audio encoder/vocoder, video frames and embeddings need their own cost/frontier controls. Preserve fairness/age/latency targets and backpressure so one long prefill/task cannot starve ongoing interactive output. A request accepted draft sequence is only a provisional state until target verifier and all domain Prepare checks pass.

**No independent domain commit during speculation:** draft and verifier kernels produce prepared versions; logical `PublishRoot` and output happen once after GPU events and target distribution check. Device-native verification loops can avoid host trips when grammar/sampler state supported; host loop remains a correct fallback. Kernel candidates with unsupported shape, compute quant or state layout are gated before launch or cause checkpoint replay.

Physical resource reservations are coarse; one shared global lock per token/expert cache fill is prohibited. Dynamic prefetch/route results are **data**, not requests to JIT one kernel per expert ID. No unapproved top-k/mask/sampler reduction is an optimization.

## v4.2 — cross-machine task admission and stage scheduling without central hot-path RPC

TaskCoordinator owns **one session/shard TaskDriver and StateRoot** regardless of how many physical peers execute it. Stage admission checks per-node physical reservations and network credits before submitting a multi-peer StepPlan, preferring colocated execution when network cannot meet p95/SLO. Remote workers keep their layer weights/KV persistent; only bounded stage-boundary activation and Ready/Failed messages transit each work unit. The coordinator need not synchronize every tensor op across nodes if a remote RegionExecutionProvider owns a compiled whole-layer/stage/fabric program.

For P/D, reserve decode destination memory and transfer complete compatible KV/recurrent/indexer/modal state at phase boundary; for A/FFN split, route hidden activations and compact partials with per-layer queue/RTT accounting; for long-context attention shard, only mathematically qualified softmax partial summary reduction. Immutable remote prefix cache is used only when hydration beats recompute. Preempt/cancel on slow peer must **fence placement/session epochs** and keep authoritative root, not orphan selected tokens or draft recurrent state.

Fair sharing across nodes: per-task typed WorkUnits, weighted deadlines/credits, tenant access scope and backpressure; topology may become unavailable mid-session and require planned replay at last committed frontier. Speculative target correction remains authoritative and distributed draft branches cannot publish state on a worker. Transport metadata and peer-safety do not enter generic one-host token hot loop. [Remote protocol](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md).

## v4.3 — multi-model route admission and native within-model batching

Keep two **timescales, not two inference schedulers**. `ModelRouter` resolves exact named source and selects/waits for compatible ResidentModel/Replica under ResourceArbiter at request admission, using load/warm cost, queue/p95, prefix/StateRoot affinity, effective memory, tenant/authorized peers and TaskKind. `TaskCoordinator/DeviceWorker` performs ongoing per-model/per-task decode/prefill/speculative verification batching in persistent kernel slots; do **not** select a new source/checkpoint or call HTTP router per token.

Multiple different models with unrelated state/weights can run concurrently on qualified devices if physical reservations permit; mathematically compatible sessions under *same model/adapter/precision* may batch. Never merge unrelated model token ID/position/grammar semantics into a GPU batch simply because shapes coincide. Target-draft or embedding-rerank stages are separate registered model role leases under **one TaskProgram budget**, not load balancing equivalent replicas.

Policies: bound global and per-model pending queues, cold model load wait and SLO priority to protect already warm low-latency traffic; deduplicate 100 concurrent requests for one model load; pin/cache-affine active sessions and drain before model eviction; automatic model-choice aliases only explicitly authorized. Model hot reload or replica migration requires full StateRoot/StateCompatKey and committed frontier, not a queue-level `model` string change. [Router](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md).


---

# Numerical correctness, model-quality evaluation and benchmark methodology

**26 Oct 2026 — all-model correctness policy:**
[pinned vLLM and llama.cpp practice](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
governs operator accuracy, model comparisons and separate determinism claims
across CPU/CUDA/ROCm/Vulkan. Shared comparison tools reject incomplete evidence;
their output alone grants no model/backend qualification. Existing exact source,
state and physical-ownership contracts remain binding.

**15 Oct 2026 — mandatory vLLM parity-and-beyond qualification:** [36 concurrency/source tests and fair benchmark methodology](../research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md) require pinned vLLM V1/vLLM-Omni version/config and identical original or derived quant artifact, tokenizer/template, task/numeric policy and comparable device/OS/cache state. Report cold/warm, admission and rejection, per-tenant fairness, p50/p95/p99 TTFT/ITL, accepted **committed** SLO goodput, actual bytes/driver and power, vLLM current continuous/hybrid/batch/disagg capability. Quant-model fidelity and target speculation exactness are distinct. “Outclasses vLLM” cannot be claimed on a different quant, cherry-picked prompt or from the existence of planned design.


**15 Oct specialization evidence clarification:** [derived quantization source qualification](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md) and [original extreme-specialization evidence/method](../research/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md) require **three independent comparisons**: original FP8/BF16 model vs lossy derived quant; exact kernel/source math against the *same derived pack*; and target-only vs MTP/DFlash speculative acceptance/output distribution. Source reports Qwen derived quant top1 ~93.81% vs official FP8 yet lossless speculation relative to quantized target—no contradiction. PPL/argmax-only tests can miss invalid scratch/FP16 overflow, and parallel batch reduction may change near ties. Benchmark matched checkpoint/source/quant/prompt/acceptance/context/driver/power, repeated interleaved runs and negative candidates; never promote single prompt speed or confuse pack size with speed.


> **v4 governing contract (2026-10-12):** Detailed technical mechanisms in this supporting spec remain useful, but the [minimal architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [corrected composition interfaces](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [execution/state protocol](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) and [task/compiler refinements](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md) **supersede older sketches** whenever they conflict. In particular: **StateDomains only Prepare**; TaskCoordinator performs one PublishRoot; CIR only reports readiness; global resource admission is coarse with device-local allocation; TaskDriver is trusted minimal stage control; RIR/KIR are transient compiler views; GPU-only fallback and numeric/safety gates remain. No implementation is asserted.


This is the authority for deciding whether a kernel or execution optimization is valid and whether a performance claim is supported. The user requests peak performance *without losing general compatibility and fidelity*. No quality promise may be inferred from model loading or plausible answers.

## 1. Four independent notions of correctness

**Semantic formula correctness:** operation implements exact released architecture (e.g. KDA vs GDN, MLA NoPE, sparse top-k, mHC, time compression).
**Numerical operator agreement:** tensor outputs match an independent reference to documented tolerance under chosen precision/reduction policy.
**Model quality:** aggregate behavior stays acceptable versus the chosen source checkpoint/quantization and official or independent task/reference corpus.
**Reproducible state/sampling:** same execution plan, seed, tokens and scheduler produce compatible states and outputs; exact target sampling distribution preserved where advertised.

One may pass while another fails. A 90/100 greedy first-token match against FP8 doesn't prove 90% overall reasoning equivalence; exact logits against the *previous optimized version* do not guarantee parity to original BF16 source.

## 2. Reference layers

- **A: scalar/FP64 mathematical oracle** for attention score/softmax/selection, routing and recurrence where calculable; use sufficiently stable range/reference for quantized integer dot exactness.
- **B: native reference model** (pinned HF Transformers or official source, with exact model and template) for teacher-forced layer activations/logits, sampling and image embeddings. Official reference may use different numerical reductions on GPU; document this.
- **C: zerogravity portable Rust CPU implementation** which implements exact chosen model formulas and quant layout; must agree with A and B by declared tolerance.
- **D: optimized device kernels/graph** compared with C and B under matching precision and chunk mode.
- **E: full serving lifecycle** state, prefix, tools, serialization and sampled/greedy outputs, concurrency and failure.

Never use our own optimized GPU kernel as the **sole** reference for itself. Reference kernels and corpus fixtures must be versioned independently.

## 3. Numeric error metrics

Given reference `r` and candidate `c`, record:
- max absolute `max |c_i-r_i|`;
- max relative with epsilon for near-zero denominators;
- RMS error and relative L2;
- cosine similarity for embedding vectors;
- KL divergence between logits-derived distributions and top-k agreement;
- max/mean error per tensor/layer/context/frontier;
- FP64 sparse attention error, selected-key IDs and score ties;
- first-token greedy agreement and longest matching continuation prefix;
- negative log likelihood / perplexity on checkpoint-matched corpus;
- model-specific official task quality and tool/structured output success;
- sampled distribution statistical tests where exact speculation is promised.

**Numerical tolerance values are not decided globally.** They must depend on op, dtype, quant, downstream sensitivity and reference. Keep stringent bounds for masking, index IDs, integer quant decode, positional state and sampler; allow bounded floating reduction differences only with high-level model quality proof.

## 4. Critical operator regression cases

| Operator | Required edge cases |
|---|---|
| Norm + RMS/Layer | tiny variance, zeros, large vector, BF16/F16 rounding, odd widths |
| RoPE/MRoPE | position 0, long context, extrapolation, multi-axis images, model scale |
| Attention softmax | all masked/empty, extreme logits, causal edges, head tails, ragged chunks |
| Sliding/KV | ring wrap, overwrite after branch, context eviction, page COW |
| Sparse QSA/DSA | selected width, top-k ties, negative scores, index masks, compression boundaries, 32K/128K |
| MLA | absorbed vs expanded compressed latent, NoPE, FP16 cache and head scaling |
| GDN | scalar decay variants, conv kernel 4, chunk vs step, state matrix snapshots |
| KDA | per-channel/fine-grained gate, lower bound, recurrent state, 34-layer geometry |
| mHC | Sinkhorn iterations, 4-stream mixing, normalization and rounding, phase offsets |
| MoE | router bias/scoring/top-k, duplicate experts, shared + routed order, 288/512 experts, quant tails |
| Quant matrix | all sign bits, block padding, scales, exact dequant, strange strides, type safety |
| Engram/n-gram | hashed token history, repeated IDs, invalid table row, truncated file, state restore |
| MTP/DSpark | verifier row grouping, 0..N accepted prefix, RNG rollback, tool boundary, EOS |
| Vision/audio | preprocessing, image resize, position maps, encoder cosine and ordering |

Tests must cover one-token decode, repeated 2/4/8 verification, 256/1024/2048+ prefill and continuation after deep prefixes. The best path for one shape may be slower/wrong for another.

## 5. Quantization and quality comparison

Keep three artifacts conceptually separate:
- original BF16/FP8 model reference and official model family;
- a low-bit checkpoint produced by particular imatrix/calibration recipe, with quality/precision fingerprint;
- a lossless device repack of the second checkpoint that should preserve semantic dequant output.

Comparing BF16 model vs Q2 changes quality even if source code same. Evaluate per-tensor sensitivity and per-family quality on a fixed corpus before accepting new quant. Mixed quant may retain routers, attention and dense always-active projections at higher precision while aggressively compressing routed expert matrices; document weights/bytes per category.

An optimization that changes sparse top-k, cache KV quant or sampler algorithm is not merely layout/performance; it requires its own numerical/quality contract.

## 6. Speculative decoding sampling rigor

For greedy target decoding, proposals are accepted only when matching target decisions under same reference/plan arithmetic; near-tied logits can legitimately diverge across FP precision or batch reduction. Record first divergence and logit delta, not only final answer.

For stochastic sampling, correct target-preserving speculation requires mathematically correct acceptance probabilities and residual redistribution. Verify proposed source `q`, target `p`, RNG consumption, filtering/top-p/top-k/min-p order, penalties and corrections using exact or high-precision CPU probability reference. Property tests over tiny categorical vocab exhaust probabilities and distributions; Monte Carlo validates empirical distribution (with confidence limits). Tests for zero-probability proposals and small `q(x)`, EOS/stop and batch index boundaries.

If an "opportunistic" mode accepts matching greedy proposals at nonzero temperature, label it **not distribution-preserving**, user opt-in only (proposed default policy). Record result differences, don't market as exact target.

## 7. Hybrid state replay equivalence

For a fixed model and reference plan:
- one full prefill vs chunks 1,31,256,1024,2048,non-even;
- decode after initial/continued prefill at 4K/8K/32K/128K and sparse thresholds;
- fork same immutable prefix into N branches, mutate one and ensure others identical;
- serialize/restore snapshot and compare logits/history position;
- run speculative proposals and commit every prefix length 0..d, compare to fresh token-by-token control;
- cancel between GPU events and re-run from committed prefix;
- tool-mode boundary and image/text history.

If output differs only because the execution plan uses different floating reduction order, classify separate "same-plan exact" and "cross-plan tolerance" test. Numerical drift should be bounded and model quality verified; no hidden byte-identity promise across Metal/CUDA/HIP.

## 8. Benchmark taxonomy

**Isolated kernel:** per op/shape latency, occupancy, memory throughput, numerical diff. Useful for diagnosis, not serving ranking.

**Model inference:** prefill tokens per second, target autoregressive decode tokens/sec, speculative **committed** tokens/sec, context depth and batch. Distinguish new prompt chunk length from existing cached prefix depth.

**Service benchmark:** client-observed TTFT P50/P95, inter-token latency P50/P95, total request latency and aggregate tokens/sec under concurrency and mixed arrivals, token correctness and cancellation.

**System benchmark:** cold/warm load, physical RAM peak and GTT vs VRAM, SSD read rate/hit rate, contention, network bytes and tokens per joule; no OOM/swap storms.

**Quality benchmark:** official/checkpoint-matched completions and tasks, numerical metrics and input modality. Never report speed improvement when outputs are silently lower quality.

## 9. Benchmark comparability matrix

Always match:
- **exact model family & checkpoint SHA**, quant bytes/recipe, tokenizer/template, enabled MTP support and auxiliary tables;
- GPU/CPU device model, DRAM/VRAM, PCIe/NUMA/GTT, kernel/runtime/compiler driver versions, memory clocks and power;
- prefill new-token count, existing depth, output tokens, stop policy, cancellation, beginning vs continued prefix, cached state;
- concurrency, warmup, explicit use of graph capture, batch/gpu prefill time and cache condition;
- sampling temperature/top-p/min-p, speculative exact/opportunistic mode, acceptance distribution and draft depth;
- timing method; host vs device timer, throughput vs end-to-end latency, repeat count and quality checks.

When matched comparison isn't feasible, report two separate numbers with visible caveat; do not compute misleading "engine X 10x better than engine Y" from different models.

## 10. Recorded external author baselines (research only)

- Gufo `gfx1151` Qwen3.8 Flash-Next UD-Q4_K_XL: reported pp2048 1700.52 and tg128 25.95 AR at d0; at 131K ~1478.66 pp / 24.92 tg; one-user repetitive MTP up to ~60.39 vs mixed ~31.32; C8 AR aggregate ~108.68. Project's source documents describe pinned llama.cpp comparator and one warmed sample.
- A specialized `gfx1151` Qwen3.8 native-quant engine: ~1584 pp 8K, ~1517 pp 131K, ~37.6 short-context serial, ~55–56 coding-agent speculation; different checkpoint/quant and benchmark methodology from Gufo.
- Maya GLM5.3 Flash Q2 on 128GB Strix: ~210–217 pp and ~17.8 tg when experts resident; dual-gpu AMD MTP ~33 tg with different machine.
- DwarfStar Strix DeepSeek V4 Flash Q2: ~187.26 to 292.86 pp after kernel tuning, context around 4K; model differs from Qwen/GLM.
- Prior-art evidence shows model- and operator-dependent performance gaps even when the host language is Rust; source-specific numbers belong in the research atlas, not as a universal design target.

Numbers show **mechanisms** worth reproducing, not targets achieved or ranked. Reinspect source bench documents and attach per-commit evidence before using them as acceptance thresholds.

## 11. Statistical method

Prefer at least several stable independent repeats with alternated A/B order (ABBA or randomized block), power/thermal stabilization and significance/uncertainty. Use bootstrap interval or robust median CI, show raw result distribution and context-specific outliers. For p95 need enough requests for meaningful estimates; 10 token samples do not give reliable tail percentiles. Time-of-day/OS load/SSD page cache should be controlled, and explicit test classes distinguish cold from warm and cache-hit from miss.

A win on individual kernel might be rejected if whole-model throughput worsens or P95 rises. Small single-run percentage differences should be reported as inconclusive.

## 12. Recording results

Record the command, relevant model/reference/device/toolchain profile, measured
quality/performance, actual result and remaining failures in the plan TODO.
Model content identities and independent numerical oracles remain required where
byte/source equivalence matters. Keep a bounded diagnostic capture only when it
helps investigate or assess that result; no blanket log inventory or receipt
schema is required. See [the TODO workflow](../../AGENTS.md),
[experiments](../plans/EXPERIMENT_PROGRAM.md) and
[release gates](../plans/RELEASE_ACCEPTANCE_GATES.md). Never commit model weights,
private prompts or credentials.

## 13. Quality gates and acceptance policy

A new specialized kernel only becomes default if:
1. required shape and semantic tests pass;
2. state rollback/snapshot/continuation tests pass;
3. no unauthorized change of quantization, sparse selected set or sampling distribution;
4. model quality remains within documented tolerance for the exact checkpoint;
5. matched end-to-end benchmark demonstrates gain beyond noise or a justified throughput/latency tradeoff;
6. memory and device failure/stress tests pass;
7. fallback tested when kernel disabled and compiler/driver cache invalidated.

If data incomplete, keep current simplest correct kernel; optional experimental flag permitted only with clear label. The team's optimization lab must preserve negative experimental findings to avoid rediscovering them.

## 14. Long context and quality

A model's declared max context is not proof of useful retrieval or stable latency at that depth. Exercise indexed sparse-attention threshold, latent compression and recurrent state, 8K/32K/64K/128K/256K/1M where hardware allows. Use needle/structured retrieval, code references and official continuation logprobs. Attention selector quality should be measured separately from overall model quant quality.

## 15. Acceptance report example (pseudocode)

```text
Experiment: gfx1151-quantized-moe-prefill
Model: exact GGUF SHA / official reference / quant
Hardware: AMD gfx1151, 128 GB, ROCm build, fixed power
A: kernel version 1, B: specialized version 2
Shapes: expert count, active top-k, 256/1024/2048 new rows
Correctness: maxabs/rms, selected ids, state parity, full logits
Quality: official corpus reference, greedy divergence and NLL
Performance: ABBA repeats, medians/CI, TTFT/P95, cache/SSD
Result: pass/neutral/fail/inconclusive
Next action: keep/revert/iterate, commit and source links
```

All fields filled from actual evidence, not from qualitative architectural reasoning.

## 2026-10-10 integrated v2 addendum — defensible Pareto performance and correction ledger

The long-term objective is to approach or improve the **measured Pareto frontier**, not claim faster-than-everything by architecture. Report per (model checkpoint, quant recipe, device, driver, context, batch/concurrency, acceptance, sampler, power) cells: throughput/TTFT/P95, RAM/cost/power, independent numerical fidelity/quality and availability. A win for C1 decode cannot imply a C32 serving win; repetitive MTP speed is not unconstrained reasoning t/s. External prior-art engine numbers (Gufo/Maya/DwarfStar and similar) are author reports and quant/workload-specific.

**Serving-mode-aware tactic selection:** tune candidate kernels against **actual eager vs captured graph execution**, not isolated GPU kernel timer alone. Offline schedule search demonstrates possible speedups but also a compilation-time explosion risk; use bounded experiments. Bound compile time/memory and warmup; ship measured plan, with reproducible default and no unchecked runtime JIT inside token loop.

Preserve research's detailed `S1–S12` GPU/compiler and CPU-oracle ABBA acceptance, but split tests:
- strict same-plan exact/bitwise on controlled exactly-representable cases;
- FP32/BF16/fused GPU numerical agreement at declared tolerance;
- exact target **sampling distribution** with speculative rejection/correction;
- checkpoint-level quality and long context/task tests;
- cross-plan/backends independent quality contract rather than universal bit identity.

**Source corrections:** the research's 8×L40S ~126 tok/s DwarfStar benchmark is a different model/workload and cannot stand as matched GLM-5.3 evidence. Historical 75–125 engineer-month and ~93 engineer-day Phase0/4–6wk estimates are staffing *hypotheses*, not guarantees. Research `D-14` MIT/Apache and old CUDA kernel versions are council recommendations, not user approvals.

**New test classes:** CIR lease/event failure, compiler effect rewrite legality, 3+ hybrid state group prefix share, model-version/LoRA tenant cache isolation, GPU cold/host memory/GTT and NVMe critical path, new backend codegen generated ISA. Publish and retain negative experiments; any unproven gain stays opt-in.


## 2026-10-12 integration — NPU BFP compute and performance comparability

The Gufo XDNA2 source converts Q8_0 model weights and GPU F16 activations into v8bfp16ebs8 block-float (8 signed mantissas and 1 shared exponent per nine bytes). This is a **compute-arithmetic change** rather than a new source GGUF checkpoint. Its 30 matching greedy prompts are a preliminary smoke test, not proof of equal logits, stochastic distribution, robust coding quality or GDN/QSA state. Require full tensor/logit/quality and model-continuation parity, attention selected-key identity and all-state/speculative rollback.

The claimed 16K prefill GPU-only 1698 → GPU+NPU 1821 tokens/sec was measured with held fabric clock and performance-mode NPU, so benchmark comparisons must hold clock/power/temperature constant in both arms, and measure GPU-only default vs held-clock as a separate experiment. Include pipeline first-consumer stalls, NPU BO sync, pinned RAM, energy/idle power, C1/C8 concurrency and long context. On hardware at risk of hard hang, do not conduct uncontrolled GPU-NPU load tests. Source numbers are author reports, **not** zerogravity achievements.

## v4 refinement — four distinct truth claims and task-relative units

Clearly distinguish: (1) **semantic model correctness** including trained routing/positions and state effects; (2) **numeric compute agreement** at a declared rounding/reassociation/temporary quant tolerance; (3) **checkpoint/task quality** under model+input+context/phase; (4) **distribution/state exactness** of sampled speculation and target verifier under supported modes. A faster stored quant or altered expert top-k/attention indexer is a **changed model/approximation**, not an automatic optimization. Strict bitwise replay may be a fixed-plan test; no blanket cross-driver GPU bit identity without proof.

For non-token tasks compare appropriately: ASR transcript/WER/timecodes, TTS audio output and latency, image/video sampled quality/completion, embedding/rerank accuracy, and optional future training loss/gradient. Use `WorkUnit` and `OutputUnit`, not fake t/s across all AI execution. Benchmark actual whole-task P95, time-to-first-valid-output, peak physical memory and energy in addition to operator kernels, under matched source checkpoint/quant/driver/power. Source-author claims and hypothetical architecture wins remain unverified.

## v4.1 — cross-accelerator precision and program validity

Qualify compute arithmetic and task quality per `RegionExecutionProvider`, not one generic “GPU supports FP4” flag. At minimum distinguish **native FP4 E2M1 with FP8 scale per 16 values and per-tensor scale**, power-of-two scaled microscale FP4 across 32 values, FP8/BF16 formats, integer/GGUF block encodings and device-specific compute accumulation. A temporary device compute format differs from source checkpoint quantization and a deliberately requantized checkpoint; **do not change model routing, trained attention or final sampling silently to fit a TPU/wafer/Blackwell backend**.

For graph-program backends, correctness must include **whole closed subgraph values, dynamic shape guards, device-managed recurrent/KV/indexer state, provisional snapshot/rollback or explicit stateless restriction**, and exact temporal task frontiers. A program that compiles but cannot reconstruct correct state after cancellation/spec rejection is not functionally qualified for general decoding. Published vendor tokens/s or TPU training peak does not establish same-model inference performance; compare exact checkpoint/quant/graph compiler/driver and cold compile amortization, full TaskDriver P95/quality/energy, topology/link and per-chip useful outputs. Temporary/simulated graph-only backend passes architecture proof **only**, not physical performance.

Read [accelerator backend contract](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md) and research [platform evidence](../prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md).

## v4.2 — distributed mathematical parity and transport-aware benchmarks

Three correctness classes require **different** references: (a) contiguous layer parallel with per-layer KV/SSM co-location must match unpartitioned full model state and logits; (b) attention/FFN compute/state separation must preserve the exact source attention/FFN and numeric mode with explicit cross-network activations; (c) sequence-range KV sharding may merge per-shard attention summaries only if **the operator's PartitionAlgebra** reproduces mathematically valid causal/masked softmax and data-dependent selected-indexer semantics. Empty all-masked shard and floating overflow/underflow/tie cases need numerical reference tests. **No generic GDN/KDA recurrence sharding assumption.**

Metric matrix: C1 and C8/32 latency, TTFT/p95 ITL and committed t/s, prefill/verify and long context 4K/32K/128K; same source model/quant and device capacity, network direct LAN vs encrypted overlay direct vs peer-relayed vs high-RTT WAN, tunnel encryption CPU/MTU/loss and idle power. Measure **capacity enabling** separately from raw speed. KV state transferred must include hybrid recurrent/indexer/ngram/modal/grammar when required; a text-prefix hit without that state is invalid.

Fault/quality tests: wrong remote model hash/quant/adapter, corrupted/partial transfer, stale cache hint, remote replica serving wrong checkpoint, coordinator epoch loss/split brain, remote old-epoch StateShard generation and event/DMA quiescence, old root recover/replay. A physical network test needs actual machines/links; simulated cost doesn't prove performance. [Network research](../prior-art/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md).

## v4.3 exact-model routing and multi-model performance truthfulness

Routing a request to the wrong checkpoint, different stored quant, LoRA adapter generation, model-native tokenizer/template or sampler is **a semantic correctness regression**, even if output is plausible and the destination replica produces more tokens/sec. Default exact alias routes only among model/TaskDriver/numerical-compatible replicas. Explicitly configured `auto` source selection is a **changed target model policy** and reports actual resolved source, not an equivalent kernel optimization. Model profile revision/hot reload can't change live source StateRoot.

Report three distinct measurements: (1) one model `run` direct/in-process vs `serve` through ModelRouter under same artifact/task/sampler with negligible/per-request route work and **no per-token proxy tax**; (2) several resident source models/replicas with physical RAM/session KV and native batching, C1/C8 TTFT/P95, fair queue; (3) model-loading/unloading/cold start/anti-thrash and source quality/availability. “Many registered models” isn't a claim they all run simultaneously. A multi-model total output tokens/sec can be misleading if compared across different checkpoints/context/numeric or tasks; report per-source and per-tenant workload weights.

API conformance is a separate quality gate: tested SDK and endpoint versions, chat vs Responses SSE schemas, usage, model ID, stop/JSON/tool data, Unicode and cancellation, unsupported parameter errors, no assumed stateful Response/tool execution; no silent downgrade to different model or quant when overloaded. [Router](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md), [CLI/API](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md).

## U-048 — separate NPU-twin parity, source quality and route performance

[heterogeneous pipeline qualification](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md) distinguishes exact W8/grid-scale/BF16
CPU↔GPU-twin↔NPU execution from quality versus the selected immutable source
quantization and from target-lossless speculation. Greedy text equality alone
proves neither logits nor sampled law. Paired/tail arithmetic and selected family
cuts are bound to existing numeric/state provenance or a proved compatibility
class. H5/H6 source-bit gates remain intact; incompatible exact-mode candidates
are refused. A qualified tolerant/derived encoding remains explicit policy, never
a silent tolerance increase. Timing needs matched artifacts, quality, routes,
state/KV modes, prompt/sampling/context, power and repeated stationary comparisons;
all 40 new HP gates are planned, with no new performance result here.

## Original Qwen3.5 source arithmetic profile

This technical summary retains implementation constraints formerly described in
retired phase reports. The detailed executable contract is the existing CPU/GPU
source helpers, independent reference clients and regression tests. Accepted
results and open work are in [the numerics TODO](../plans/numerics-and-context/TODO.md).

- Pin native reference revision, CPU/F32 KV/nonflash mode and physical
  microbatch/chunk history. Raw teacher token IDs avoid incomplete UTF-8 HTTP
  fragments. Functional8K thresholds do not permit source-bit operator changes.
- Quantized projections preserve their source block and reduction schedules:
  Q4_0 uses Q8_0 activation blocks and the optimized eight-row32-integer-block
  FP32 FMA order; Q4_1 adds its separate zero-point path; Q8_0 retains eight
  accumulators; Q6_K uses signed-six/four-product/eight-lane order and contiguous16
  correction. Original F32 uses four FMA accumulators and its reduction tree.
  A standalone one-row dot is not automatically the same source schedule.
- FP32 products, recurrence iterations and reduction intermediates must round
  where the source rounds. Explicit stored buffers provide required device
  boundaries; a local cast need not prevent contraction or reassociation.
  GDN order is decay, prediction, beta, state update, readout and scaling.
  RMS uses rounded squares, ordered F64 sum, then the specified FP32 stages;
  Q/K L2 retains its RMS(epsilon/width) and scale schedule.
- WideF64 GEMV uses bounded F64 multiply/add then F32 conversion, with no
  residual buffers; its measured source qualification is not general IEEE FMA
  emulation. Separately, RoPE/QK/value and other qualified FMA consumers retain
  stored FastTwoSum residual correction and midpoint regressions because a
  generic F64 multiply/add then F32 conversion can double-round.
- Preserve softmax's two-step F64 reciprocal then F32 conversion. For example,
  denominator `0x3ff0000018000024` gives F64 `0x3fefffffd0000000`, then F32
  `0x3f7ffffe`; direct exact-real-to-F32 rounding is a different operation.
- Attention value accumulation includes exactly ceil(valid/256)*256 source
  FMAs with canonical future operands +0. Skipping padding or adding capacity
  blocks changes zero signs. Rewind/import must restore canonical future KV;
  capacity changes stride, not the arithmetic prefix.
- Partial IMRoPE pairs half-head axes with iterative FP32 theta/source FMA.
  Do not replace it with a closed-form FP64 phase or unqualified device trig.
  GGML polynomial SiLU differs from scalar-libm attention sigmoid/GDN gates;
  keep each original exp/trig, contraction, underflow and signed-zero policy.
- Activation quantization preserves Q8_K first signed maximum, independent
  rounding and Q8_1 sum from unrounded d before half conversion. Source-defined
  tiny blocks can contain permitted Inf/NaN scratch and saturating NaN-to-zero
  code conversion. Validate consumed scales/status/final values according to
  the operator; this is no exception for observable nonfinite model outputs.
- Greedy selection rejects nonfinite logits and preserves finite f32 total_cmp:
  +0 outranks -0; equal-bit maxima select the lowest token ID. Preserve source
  bits and subnormals. Never silently widen zero-sign or numerical policies.


---

# Joint cost model, online adaptation and compiler autotuning

**15 Oct 2026 — explicit joint SLO-goodput optimization:** [Source-verified candidate contract](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md) requires a bounded Pareto table keyed by exact model/derived quant/ISA/shape/numeric mode and workload. Joint choices include batch compatibility and physical row packing, chunked prefill, MTP/DFlash acceptance, unique MoE expert bytes, GPU/UMA/RAM/SSD resident misses and DMA, KV/recurrent restore, kernel variant, peer/P-D placement, latency/fairness/energy and physical headroom. Select only prequalified legal candidates at safe boundaries; unknown shapes use safe generic path, not unbounded runtime autotune. Maximize valid **committed** task output meeting QoS under admitted arrival load, with rejected/timed-out requests and fairness counted, not raw proposed tokens/sec. Persist negative/noisy candidate evidence; no model-string heuristics. SERVOPT-20..25/33..36 cover optimizer correctness and measured comparisons.


**15 October 2026 — COSTED SSD/RESIDENT PLACEMENT:** A tensor SourceId is storage-tier independent, but hot path cost is not: direct GPU resident hit ≈ pointer/index + kernel; SSD miss adds IO queue/seek/length/BW, host staging, source verification, real H2D and eviction/replay, minus **proven** overlap along CIR critical path. [Full storage-tier contract](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md) requires cost-aware admission before model load: mandatory dense/state/OS reserve first, remaining GPU/host **global bytes** for expert/row caches, branch by prevalidated resident or miss-capable compiled plan, no per-token global source lookup. Prefill reads can be coalesced/overlapped by routed layer; decode latency is random-miss critical; MTP draft depth and expert union must include storage miss costs. SSD size/capacity is not an interactive QoS guarantee. [Acceptance](../research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md).


**15 Oct specialization precision addendum:** [gfx1151/UMA cost and kernel layout](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md) and [draft/MoE row cost](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md) require cost of actual **padded expert-row chunks, unique experts, source trellis decode K, draft verification rows, recurrent state and physical memory**, not merely batch size, bitcount or estimated FLOPs. Source observation of 15 vs 18 verifier rows at a 16-row MoE group is a measured *candidate* cliff, never a universal constant. Restrict online selection to tested shape/driver/quant/ISA/numeric candidates; unseen image sizes get a bounded safe path, not unbounded first-use solver search. Prior-art negative CPU-offload, graph, smaller-bit and drafter-width results are retained as experimental evidence, not defaults.


> **v4 governing contract (2026-10-12):** Detailed technical mechanisms in this supporting spec remain useful, but the [minimal architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [corrected composition interfaces](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [execution/state protocol](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) and [task/compiler refinements](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md) **supersede older sketches** whenever they conflict. In particular: **StateDomains only Prepare**; TaskCoordinator performs one PublishRoot; CIR only reports readiness; global resource admission is coarse with device-local allocation; TaskDriver is trusted minimal stage control; RIR/KIR are transient compiler views; GPU-only fallback and numeric/safety gates remain. No implementation is asserted.


**Novel research claim to test:** optimizing request batching, weight residency and speculation together may yield better system throughput/latency than tuning each independently. This is a hypothesis until experiments prove it. Keep a robust baseline schedule that avoids added complexity.

## 1. Objectives and constraints

For a selected model/hardware/workload, choose plan `p`, resource placement `m`, batch grouping `b`, speculative strategy `s` to minimize user-specific latency/energy or maximize throughput subject to:
- correct exact semantic and sampling contract;
- memory/addressability reservations, non-overlap of buffer leases, OS headroom;
- session state dependency/causal ordering;
- fairness, token budget and optional P95 SLO;
- viable device kernel, graph capture and quant format capabilities.

```text
maximize  useful_committed_output_tokens / wall_time
subject to numerics, physical-memory, latency-fairness, hardware constraints
```

For interactive mode optimize TTFT and P95 intertoken, not merely aggregate t/s. For server mode prefer total committed tokens/s with bounded latency. For memory-safe mode prefer capacity and stable operation while explicitly reporting performance sacrifice. The optimizer cannot switch to a lower precision checkpoint unless separately requested.

## 2. Critical path, not naive sum

True latency is longest dependent path through compute, transfer, disk and synchronization. If host starts reading expert weights for future layer while GPU executes current layer, some costs overlap. Model:
```text
nodes = {
  host_tokenize, prefix_load, io_read_expert, dma_upload,
  quant_prepare, gdn_step, attention_select, attention_eval,
  router, expert_gemv, shared_expert, reduce,
  lm_head, sample, speculative_rollback, stream_emit
}
edges = data/state dependencies, stream events, slot leases, host/IO readiness
cost = measured service time by hardware/model/shape/context/cache class
critical_path = longest path with contention/queue constraints
```

Approximate with calibrated per-op counters and overlap groups; exhaustive global optimization is likely intractable and shouldn't block P08 simple inference.

## 3. Cost model inputs

**Static:** model graph and tensor quant/layout, number of layers/heads/expert top-k, mandatory buffers, device arch/instruction throughput and measured memory bw, compiler/driver, network topology, per-kernel launch cost.

**Runtime:** new prompt tokens, existing context depth, active sessions, accepted draft history, router miss distribution, unique expert count, prefix hit probability, available physical RAM, scratch, GPU queues, disk read latency, power/frequency and workload priority.

**External pressure:** memory use by OS/other apps, SSD cache warmth, remote worker availability. A static plan cannot assume those stay constant.

## 4. Separate planning timescales

**Install/compile time:** load semantic ops, choose legal quant packing, kernel algorithm family, snapshot schema, graph segmentation and candidate shapes. Store validated candidate registry, not a plan for every possible context count.

**Model-load time:** device/driver probe, memory-fit and resident/disk tier policy, compile/load a bounded set of prefill/decode/verify variants and optional CUDA/HIP captures. Tune representative shapes if user explicitly enables startup tuning; cache profile keyed by versions.

**Request admission:** reserve mandatory state/scratch, evaluate prefix state, choose initial chunk size and queue placement, estimate TTFT/P95; reject/limit if resources unavailable.

**Scheduler cycles:** choose from existing candidates based on active rows, context depth, resource leases and learned cost; adapt speculation depth and expert cache *gradually*, without JIT compile or full model repack per token.

**Long-term background profiling:** only opt-in or low-priority safe windows; never compete with interactive requests or share dangerous memory allocations.

## 5. Kernel tuning database

Suggested key:
`(semantic_region_hash, model_shape, quant_id, kernel_source_version, compiler_version, backend_driver_version, device_arch, batch_band, context_band, numerical_mode, graph_capture_mode)`.

Stored evidence:
`candidate_impl, tested shapes, numeric pass IDs, median and confidence, memory/scratch, occupancy/ISA metadata, observed full-model speed, rejected alternatives, invalidation policy`.

On different driver/compiler or quant change, invalidate affected cells; never assume an old binary's codegen compatible. The database should support repeatable command-line export/import of profiles with source provenance.

## 6. Whole-model fusion decision

A fused region might save 20 launches and temporary bytes but add register spills that lower occupancy by 30%. Use:
- microkernel timing + measured bytes and compute;
- model-region timing including prior/next transfers;
- end-to-end prompt/AR/verify throughput and TTFT/P95;
- numerical correctness/quality under selected policy;
- memory peak and graph capture complexity.

Default to simplest correct region absent repeatable win.

## 7. MoE batch × cache co-planning

State includes unique experts, group token counts, cache hit count, predicted read-time and resident pool slots. Scheduler choices might be:
- dispatch immediately with 1 row and resident experts;
- wait briefly for compatible rows to share experts/launches (limited fairness);
- reduce batch to avoid scratch evicting critical expert cache;
- issue prefetch hints for likely upcoming experts while previous layer runs;
- choose CPU expert lane vs PCIe fetch when measured favorable;
- use larger prefill quantum to improve GEMM efficiency if no active decode starvation.

The system should estimate **delay to gain**: waiting for more rows may worsen TTFT more than weight reuse saves. Grouping is best considered at GPU router boundary to avoid host round-trip.

Example objective (illustrative, not final):
```text
score(batch) = expected_gpu_work_ms
             + expected_nonoverlapped_expert_miss_ms
             + queue_delay_penalty
             + memory_pressure_penalty
             - verified_weight_reuse_credit
```
Never double-count overlap; recalibrate from actual counters.

## 8. Speculation cost-aware policy

Beyond acceptance fraction `a`, use:
- proposal overhead/time and draft resident RAM;
- target verifier step time as function of row count and routed expert overlap;
- snapshot creation/restore cost and GDN/KDA/indexer size;
- correction sample and tool boundary rewind probability;
- draft-quality dependent acceptance distribution, not just mean.

Select `none / prompt_lookup / mtp_depth_n / DSpark` by predicted committed output tokens per critical-path ms with hysteresis. Stable greedy reference mode provides fixed policy for reproducible tests. Low-acceptance bypass must preserve target distribution and sampler state, not change output semantics.

## 9. Memory-pressure controller

Every adjustment requires a ResourceArbiter-approved reservation and safe device/IO lease state. On pressure:
1. stop accepting new requests or decrease token budget;
2. release expendable scratch/old caches;
3. demote cold frozen prefix snapshots or optional expert slots;
4. shrink batch/prefill chunk within valid model constraints;
5. if mandatory state cannot fit, reject new work with clear explanation.

Never solve overcommit by silently switching quant, discarding active state or relying on Linux OOM killer. Avoid frequent expand/shrink cycles that thrash page mappings on `gfx1151`; impose minimum dwell/hysteresis.

## 10. Data collection and causality

Profiler emits state/event timeline with plan hash, kernel ID/shape, allocation generation, route expert counts, IO miss events, GPU occupancy and queue latency. Requests may be sampled/redacted for performance telemetry, not actual prompts. Evaluate correlation versus causality by controlled A/B and identical request histories.

Kernel instrumentation overhead should be measured. Use non-instrumented end-to-end benchmarks as primary speed proof; separate instrumented diagnostic to attribute lost time.

## 11. Autotuner validation gates

Candidate cannot become auto-selected unless:
- op numerical parity and model quality gates pass;
- cache/snapshot/failure/cancel state tests pass;
- physical memory and no leaked allocation regression;
- repeated paired benchmarks show real gain for target work regime;
- no major p95/fairness regression on mixed workloads;
- fallback still works when candidate missing;
- plan cache version key correctly invalidates compiled binary.

When no credible benefit, keep current simpler plan and retain failed experiment only as research evidence.

## 12. Unknowns to test

Whether a global joint optimizer outperforms a few human-tuned simple heuristics; how often route overlap is predictable; speculation acceptance stationarity across reasoning/tool passages; cost-model refresh overhead and overfitting; kernel compiler variance; how much private recurrent state affects achievable batching; impacts of CPU/GPU LPDDR contention on UMA. No assumption these are solved by semantic IR alone.

## 2026-10-10 integrated v2 addendum — critical-path and serving-aware planning

**Measured engineering principles:** asynchronous resource/timepoint and allocation scheduling provide liveness/copy-overlap opportunities; serving-aware autotuning must distinguish eager from graph-captured execution because the fastest isolated GPU microkernel is not necessarily fastest in serving. Bounded offline kernel schedule search with persistent device/shape profiles provides adaptation; a published graph-rewrite Qwen3 MoE example warns that unconstrained rewrite systems can spend minutes without model benefit.

**Updated cost layers:** `KernelPlan` contains validated per-region candidate costs; the pure HardwarePolicy computes startup fit/residency, CPU/GPU/SSD topology and safe context/concurrency; CIR estimates dependency critical path with overlapped IO/compute/transfer; EngineCore's StepPlan chooses among existing variants under dynamic fairness, memory, queue and model state. Do **not** aggregate these as one mutable global plan or JIT optimize in every token loop.

Objective = maximize *committed tokens* per wall second or meet P95/TTFT/token-J objective **subject to** numerical fidelity, state legality, OS-safe RAM, request priority and verified kernel capabilities. Gather bytes/operation, expert group reuse, lookup/cache hit rates, transfer latency, device queue overlap, register occupancy and per-state snapshot cost. A theoretical bandwidth roofline or few-percent microbench alone is not a product target.

Candidate optimization hierarchy:
1. CPU/reference correct and stable;
2. measured kernel/GEMV/GEMM and fused region;
3. async command/resource scheduling and graph capture where legal;
4. token-budget scheduling and prefix cache;
5. expert-aware batch/residency and speculation as *opt-in experiments*;
6. more ambitious online policy only when shadow-mode experiments exceed simpler cost heuristic.

Policy hysteresis must avoid expert-cache thrash and compiled plan churn. `KernelPlan` cache key includes semantic region, state schema, source artifact/quant, compiler/kernel/backend/driver, target ISA, shape bucket, numeric contract, **captured-versus-eager** and memory topology where relevant. A new device/toolchain upgrade invalidates affected binaries and test verdicts, not model semantics.

**Falsifiability:** contrast offline best vs online policy at C1/2/4/8/16/32, uniform/skewed expert routing, MTP high/low acceptance, fixed 4K vs 128K context, SSD hit/miss and thermally stable power. Track p95 and UI TTFT, not just throughput. Reject joint optimizer if no repeatable whole-workload gain; simplest correct policy remains default.


## 2026-10-12 integration — costed multi-accelerator projection partition

Add a **compute-owner assignment** decision independent of weight/state residency. For an eligible projection `W` and prompt tokens, RIR can consider GPU-only, NPU row slices+GPU rest or (separately) dGPU+iGPU expert split. CIR captures host pack, NPU queue/compute/XRT sync, GPU concurrent independent work, read at first-use, output conversion and join. Estimate makespan by resource/timepoint **critical path**, not sum of two GEMM times or theoretical NPU peak TOPS; shared LPDDR bandwidth and fabric power clock coupling can degrade GPU work when NPU active.

Candidate selection is **phase/shape aware**: Gufo's `4096×2560×1024` block-float NPU kernel is only feasible for compatible multiples and prefill workloads, not arbitrary decode1 or novel model geometry. Inputs include quant/source format, NPU conversion overhead and shared pinned weight footprint, XRT call/context/warmup, clock/thermal/performance state, number of in-flight runs, NPU power and system safety qualification. The best split can be zero; reference or unqualified safety mode always chooses GPU-only.

**Measurement methodology:** matched UD-IQ4_XS 16K (GPU-only reported 1,698, GPU+NPU 1,821 tok/s) then 32K/40K cold served workload with **the same held fabric-clock and power state in both A and B**. Separate the effect of fabric clock pinning from NPU compute, and report repeated ABBA, raw request latency, P95, pinned RAM, watts/tokens/J, long soak and independent quality. 30 matching greedy prompts is a smoke test, not a complete logits/sampling-quality gate. Qualified candidate entry keyed by `(CPU/APU/NPU architecture, XRT+ROCm+firmware/BIOS, NPU program hash, shape, quant, numerical mode, power/fabric profile)`; automatically disable when key mismatches. **No online NPU experiment** on an interactive machine; physical power stability trials are opt-in and supervised.

Task-stage scheduler can separately price NPU GEMM work in ASR/TTS/vision encoders, but only after target op implementation and quality gates; otherwise the generic GPU/CPU stage remains intact.

## v4 refinement — three selection timescales and bounded cost

**Compile/load time:** validate SIR source truth, compile generic baseline modes and a small shape-band collection keyed by model/operator/quant/device/numeric mode; optional high-value candidate search **offline/bounded**. **Step runtime:** select only prevalidated guarded variants, reserving resources and parameter slots at session/batch boundary; no per-token optimizer graph traversal, exotic JIT or global allocator lock. **Physical telemetry:** use P95, real task completion and shared power/IO/bandwidth (not just synthetic FLOPs) to promote candidates, with hysteresis/disable path on regression.

ShapeGuard includes fixed-rank dynamic bounds, ragged row offsets, stride/quant alignment, selected regime (prefill, decode, verify, encoder/denoise/vocoder) and driver/profile qualification. `KernelPlan` is the candidate evidence table, not a new mutable execution engine. Bundle cache LRU is bounded; cache keys contain stable semantic/shape/compiler/driver/numeric identifiers but **exclude session IDs/active expert slot generations**, preventing cache explosion.

A generic reference/optimized plan must be available on cold unsupported shapes. Some fast device-native `StepProgram` modes can eliminate CPU sampled-token readback; where exact sampling/grammar forbids this, report the host-loop mode without claiming universal GPU-native execution.

## v4.1 — compile granularity, program warmup and topology cost

A universal optimizer must choose **region cut size and executable family**. `NativeKernel` may favor low kernel launch latency and direct quant GEMV; an AOT graph may prefer whole attention/layer/model stage to amortize graph compilation, graph parameter slots and device activation memory; static SRAM dataflow may prefer an entire placed/streamed model program and long residency. **Do not host-dispatch every op of a graph-only backend**, and do not claim a full static program has zero compilation or weight stream cost. Model load planning now includes program compilation/validation/upload/warmup, resident program SRAM/HBM, launch/collective cadence, shape bucket/cache invalidation, interchip topology and multi-session sharing.

Cost objective remains full **quality-constrained useful output**: single-request cold TTFT and warm TTFT/P95, throughput vs concurrency, program cache memory, device/host copy, compute/fabric bandwidth, energy, codegen latency, streaming weights and device safety. A local coherent memory SoC can be memory bandwidth bound at AR batch1, whereas HBM Blackwell/CDNA rack may be math/collective/latency bound. A TPU-like static graph may recompile on a new input shape: guard bounded dynamism, profile shape families and use safe generic fallback instead of unbounded per-sequence AOT.

Graph/dataflow compiler versions, device firmware/toolchain, model semantic/quant, StateBridge, shape program and topology are separate evidence/cache keys; session/request IDs are runtime data and must never generate unique executable plans. Source-specific hardware claims are research-only. See [backend contract](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md).

## v4.2 — measured topology and independent state/cache placement cost

Placement solver considers independent **compute, weights, live state and immutable cache** locations, network TransferPlan, source numeric/semantics and task mode. Cost is the **longest dependency path** of region compute, remote activation/state transfers and collectives plus scheduling/queue, tail RTT/relay jitter, staging/crypto, program/cold model loading, cache miss/recompute, memory pressure, energy and failure recovery. A placement that fits *more* model capacity may deliver *slower* C1 decode; report capability vs latency/throughput gains separately.

**Per-topology strategy:** contiguous layer+KV colocated can minimize per-token network boundaries; attention remote with KV reduces full remote cache reads to compact query/result but adds per-layer RTT; remote prefix hydrate costs full state once, then saves future network; tensor/expert/sequence shards need fast links and batch or long context to amortize collectives. Full remote per-token KV reads over a relayed tunnel normally fail cost/latency/SLO. A P/D split may protect ITL but not necessarily increase throughput due to full hybrid-state migration. Hybrid attention can defeat a one-size-fits-all attention/FFN split; profile per layer group.

`TopologyEpoch` records **measured directional throughput by payload size, RTT/P95/jitter, direct/relay, effective MTU/loss/crypto cost, permission/egress** and physical node allocation. Offline placement search is bounded; online only eligible prequalified plans with hysteresis at legal root frontiers. Prevent router/chattering placement thrash; cache-directory hint misses re-evaluate quickly and never yield wrong state. Track TTFT/P95, committed output, cache transfer bytes, network wait ratio and network energy. [Placement contract](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md).

## v4.3 — model residency, replica and cache-affinity economics

Add coarse model-level admission decisions to the existing topology/phase optimizer: source model weight bytes, derived packed formats, adapter/draft/encoder sidecars, device program compilation/load/warm, per-session KV/SSM state and memory/energy, TTL/pin/cold load time, cache reuse/prefix affinity, SLO queue delay and peer-placement cost. **Registered catalog size is not concurrent physical model capacity.** Prewarm/idle eviction, when to create another equivalent replica and when to sharded-deploy one model are different choices.

One exact model request cannot be satisfied by a smaller/different quant or family merely because it's warm. If a user explicitly selected a model-choice alias, compare authorized candidates' declared quality/task/security conditions and report resolved actual source. Stateful session sticky affinity can dominate lowest raw queue; migrating full hybrid state to idle replica may cost more than waiting. Anti-thrash/hysteresis prevents alternating massive model loads.

Benchmark direct in-process `run` vs model router HTTP same TaskDriver under fixed model/quant/sampling for **no hot-path router overhead**, then 1–8 registered/resident models, giant/small mixed loads, preload/pins and C1/C8 latency/fairness. Record physical peak memory, model unload/transfer, energy, TTFT/p95 and throughput rather than headline aggregate across dissimilar checkpoints. Existing distributed v4.2 placement planner remains source of truth for remote replicas. [Router](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md).


---

# zerogravity — Distributed placement, network and state execution contract (v4.2)

**15 Oct 2026 — P/D disaggregation and communication/compute overlap:** [Joint serving contract](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md) treats separate prefill/decode stage placement as a **measured QoS/latency isolation candidate**, not an assumed throughput improvement. TransferPlan includes **all source-required** KV, SWA, GDN/KDA, MLA/mHC/indexer, RNG/grammar and media state with model/artifact/quant/epoch/tenant-compatible receipt. Async network/collectives may overlap useful model compute only when semantic effect DAG, physical device events and peer trusts allow it; remote publisher cannot independently alter TaskCoordinator StateRoot. WAN/tunnel RTT and burst tail may make collocated mixed P/D faster; local single-GPU fast path has no RPC overhead. See SERVOPT-28..30 and vLLM prior-art study for current baseline.


**AUTHORITATIVE ARCHITECTURE · 2026-10-12 · DESIGN ONLY.** This makes distributed and heterogeneous execution **a first-class property of one AI runtime**, not a second cluster engine. Existing normative foundations remain the single SemanticProgram, transient legal region/provider lowering, one ExecutableBundle/CIR, TaskDriver, PhysicalResourceArbiter and **one logical TaskCoordinator/StateRoot publisher per session/shard**. The universal [RegionExecutionProvider](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md) can span devices or machines as one compiled PartitionedProgram. The detailed [source-attributed network research](../prior-art/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md) is non-normative.

**User goal U-020:** run any *semantically supported model/task* efficiently across available hardware, alone or together, including networked machines reached over explicitly authorized tunnels. Independently place compute layers, model weights, live KV/recurrent state and immutable/shared caches; optimize based on topology, workload, memory, network and failure cost. Support current and near-future execution patterns, yet keep the single-machine default as simple and high performing as possible.

## 1. Central design rule — four independent placement maps

A normal transformer layer contains compute, trained parameter tensors and mutable session state that are often colocated but are **not the same resource**. They must be independently placeable:

1. **ComputePlacement:** assigns closed semantic regions, operators, layer groups, attention cores, routed expert work, encoder/decoder/denoiser stages and partial tensor operations to qualified compute domains. An AOT graph or statically scheduled program can internally own multiple ranks.
2. **ParameterPlacement:** assigns immutable model weights, adapters, sparse routed experts, embedding/lookup rows, packed source tensors and graph program images to memory/storage and possible replicas. The execute owner may differ from the source storage owner.
3. **StatePlacement:** assigns **mutable authoritative per-session state shards** (layer KV, sliding/latent/compressed history, GDN/KDA conv/matrix, sparse indexer, n-gram, sampler/RNG/grammar and modality/task state) to memory and qualified stateful compute. Each has an immutable committed version and a provisional mutation scope.
4. **CachePlacement:** assigns *immutable/reusable* prefix snapshots, encoder features, checkpoint copies and other recomputable cached artifacts to local/peer/remote RAM/SSD/object storage; cache-directory entries are **hints** rather than an authority to publish state. Replicas need content/schema/tenant hashes and leases.

A **fifth derived object, TransferPlan**, connects mismatched compute, parameter, state and cache owners over the physical network topology, with explicit shape, quant, copy, conversion, source/tenant policy and completion events. Together they form **one PlacementPlan**, not four independent uncoordinated global schedulers.

*Why this matters:* “layer on GPU-A and cache on machine B” describes **at least three execution implementations**:
- **remote cache hydrate:** copy B's needed KV/SSM/indexer state to A once, then compute locally;
- **remote stateful operator:** send A's query/activation to a qualified state compute worker on B, execute attention beside KV, return compact output;
- **remote state reads:** A directly pulls B's cache bytes every step; may be valid on fast coherent/RDMA fabrics but generally disastrous across a tunnel or WAN.

The planner must distinguish and cost each; never treat remotely *stored* cache as if it were coherent GPU-local memory.

## 2. Three graphs, two enduring runtime representations

**SemanticExecutionGraph:** existing SIR + TaskDriver stage/region DAG and explicit effect/state boundaries (canonical, device independent).

**ResourceAndPlacementGraph:** a **view within the compiled physical plan** binding compute regions and exact parameter/state/cache resource handles to physical owners, copies/collectives and remote event edges. It is assembled by a bounded placement solver from SIR, resource estimates and current topology. **Not a third durable IR.**

**TopologyGraph:** runtime snapshot of machines, devices, memory, stores, transports, trust/power domains and measured links, with generation/time validity. It may change dynamically; a StepPlan binds a **validated placement epoch**, not a raw mutable global topology map.

```
ModelDefinition + TaskDriver           Hardware/Peer Topology Discovery
            |                                      |
         SemanticProgram (math/state effects)  Node/Link Capabilities
            |                                      |
     legal closed regions -------------------------+
            |                                      |
     PlacementCandidate(compute, weights, state, immutable caches)
            |                 + routing/phase/shape/cost/rights
     compiled ExecutableBundle + CIR transfers/collectives
            |
     TaskCoordinator(session root + placement epoch)
            |
     StepPlan across local and RemoteRegionWorkers
            |
     Prepared state shards + event-ready cohort
            |
     Coordinator alone PublishRoot -> sequenced committed output
```

Only SemanticProgram and physical ExecutableBundle endure as compilation representations. A RemoteRegionWorker is **the same trusted compiled-region executor** deployed on a peer, not a cloned inference server/API/task engine.

## 3. Physical topology, device graph and measured transport

Each node declares a signed/validated **NodeCapabilityRecord** with node identity, trusted execution policy, available executable providers, topology snapshot generation, CPU/GPU/NPU model/driver/compiler/program ABI, physical RAM/HBM/UMA/pinned/headroom, SSD/object cache capacity, link interfaces, OS/cgroup constraints, thermal/power, in-flight queue/resource quotas and optional model/weight caches. **Claims and observed measurements are separately recorded.**

Network **LinkCapability** contains both direction metrics (may be asymmetric), throughput by transfer size and concurrency, RTT and P95 jitter, packet loss/retransmits, MTU, direct vs relay, data-plane eligibility, encryption and host CPU crypto cost, collective/RDMA prerequisites, egress charges and versioned trust policy. Measure continuously/periodically outside the inference inner hot path; do not believe advertised 100G port means effective 100G payload after overlays.

Device and network form **different but connected graph layers**: one physical machine can contain CPU, integrated GPU, discrete GPU, NPU and shared memory with mixed coherency; two machines may connect via LAN, Thunderbolt, PCIe, NVLink-scale fabric, RoCE/IB, QUIC/TCP direct or encrypted overlay. A data path can have multiple hops and bottleneck links.

### 3.1 Separate control plane from data plane

**Control/metadata plane:** peer identity, discovery/approval, capabilities, placement epochs, lease renewal, heartbeat, failure, transfer rendezvous and per-session authority. Over authenticated/tunneled reliable channels, bounded messages. It need not carry every tensor.

**Bulk state/activation plane:** negotiated data transfers of model blobs, per-layer activations, parameter shards, KV/SSM snapshots, expert results, device partial attention summaries and collectives. On an eligible trusted local fabric choose direct peer copy/RDMA where actual NIC/driver memory access and security allow; on general WAN/tunnels choose bounded authenticated stream-based copies, with explicit staging if GPU direct isn't available.

**Telemetry/hints plane:** optional lower-priority link probes/cache-directory updates, never a source of mathematically authoritative state or raw credentials. Do not allow a lossy datagram to become a committed StateRoot or an unacknowledged checkpoint.

### 3.2 Tunnel requirements

Support **existing trusted encrypted overlay/tunnels or direct authenticated peer links** as transport *options*, not core engine security assumptions:
- private direct peer through an encrypted overlay using a standard secure tunneling protocol, with NAT traversal where available;
- peer-relayed or DERP-like relay if direct blocked, automatically **classified as high-RTT/constrained** and re-costed; never silently keep RDMA/collective assumptions;
- authenticated TCP/TLS or QUIC streams as eligible transport implementations with versioned protocol and stream priority, but don't mandate nested QUIC-over-VPN when inferior;
- on-host UDS/shared memory and trusted fast peer/RDMA/Thunderbolt/NVLink/IB/RoCE where qualified;
- explicit user-approved remote endpoints, identity pinning/rotation/revocation and per-node access scope. Discovery **does not authorize** arbitrary execution, user prompt sharing or model-weight redistribution.

**Hard rule:** a tunnel does **not** create RoCE, GPUDirect RDMA, cache-coherent remote VRAM or near-zero P95 RTT. Use buffered send/receive with strict bounds and encryption/authorization unless physical network+driver prove special transports. A relayed WAN tunnel may be useful for capacity-first layer split or asynchronous snapshot migration but usually cannot sustain per-layer per-token attention↔FFN calls at datacenter-like latency.

**Security:** control channel and data channel both cryptographically peer-authenticated/authorized (overlay encryption alone isn't blindly taken as application identity); no open inbound public HTTP inference server by default; no remote code execution or arbitrary shell just because machine joins. Remote worker only runs already trusted, allowed compiled program/model artifact IDs. RDMA memory registration capabilities scoped to approved segments/epochs and revoked on disconnect/fencing; don't log memory keys or raw pointer values. Tenant/model weight rights and user data privacy are explicit placement policy restrictions.

## 4. Placement modes all represented by the same compiler and remote worker

| Mode | Compute assignment | State / weight / cache placement | Typical network usage | Caution |
|---|---|---|---|---|
| **Colocated** | entire model/TaskProgram on one worker | weights, mutable state and hot caches local | none | performance baseline; no network tax |
| **Device-local partition** | tensor/layer/expert parallel across local CPU/GPU/NPU | state per owning op or local shared memory | peer DMA/PCIe | device state/alias/precision |
| **Layer pipeline** | contiguous or noncontiguous legal layer group on distinct machines | each layer's KV/recurrent state **colocated** with its compute by default | hidden activations and stage control at split boundaries | C1 AR decode waits serial hops; throughput via microbatch |
| **Remote immutable cache** | model remains local | prefix snapshots/encoder features stored elsewhere | one-shot hydrate or asynchronous prefetch | transfer can cost more than recompute |
| **P/D disaggregated** | prefill on one node/pool, decode elsewhere | **entire compatible KV+SSM+indexer+RNG/modalities** handed off under resource handshake | bulk full state at handoff | TTFT transfer cost, placement admission |
| **Attention vs FFN** | attention operator on bandwidth/cache owner, FFN/MoE on compute-rich machine | **attention KV colocated with attention**, experts resident with FFN | query/activation/result each affected layer | repeated inter-node RTT; async overlap/batch needed |
| **Remote state reads** | attention compute on A | live KV on B | large KV reads each token/step | often prohibit on LAN/WAN unless true direct coherent/read fabric |
| **Sequence-state sharding** | per-token-range attention partial on multiple state workers | disjoint KV sequence shards, weightless attention nodes | query broadcast plus compact softmax summaries/reduction | exact supported attention math; not arbitrary recurrence/index |
| **Expert sharding** | routed experts across peers | expert weights near their compute, KV elsewhere | selected activation rows, partial sums, routing metadata | tiny decode C1 may lose vs local fetching |
| **Tensor/head sharding** | matmul/attention heads split per layer/rank | weights and state per shard | allreduce/allgather every layer | requires very fast links, generally not relayed WAN |
| **Task/encoder/decoder split** | audio/image encoder, text decoder, vocoder/denoiser separate | stage-specific parameters and state colocated with stage | stage output/features, plus state if needed | distinct output/frontier/codec |
| **Replica/tenant pool** | independent full or part replicas | optional remote full-prefix share | cache location hints and task routing | consistency, memory duplication |
| **Static graph/fabric** | one `RegionExecutionProvider` owns compiled multi-device program | device compiler-owned SRAM/HBM/streamed weights | internal static collective + external program events | don't host-micro-schedule device; StateBridge mandatory |

These **compose**: e.g. node A prefill, node B attention+KV, node C FFN/expert, node D remote prefix object store, with tensor/head sharding within B/C on fast fabrics. A chosen plan must be a **legal and cost-qualified composition**, not an arbitrary Cartesian product enabled without tests.

## 5. Per-layer state vs compute placement is first-class

`RegionPlacement` can be **per layer/per operator group**:
- `LayerOwner(layer_range, compute_node)`;
- `StateDomainOwner(session, layer, state_kind, shard, node, epoch)`;
- `ParameterShardOwner(artifact, layer, tensor, replica, node)`;
- `CacheReplicaOwner(prefix_or_encoder_key, node, immutable_epoch)`;
- `ExecutionRole(node, task_stage_or_phase)`.

State owner is the device/machine physically holding **the authoritative mutable candidate and committed logical version** for that state shard—not a second independent TaskCoordinator. The global session root stores a versioned manifest of references to owned shard versions, with location + lease/fencing and compatible schema. The **TaskCoordinator alone publishes the new root** after required participant Ready responses.

For a stage/layer on a remote node, the minimal execution protocol is the *same* `ExecuteClosedRegion` work with source/versioned input activation, state shard handles and output to the next stage; the receiver validates semantic program, quant/precision, shape/layout, state epoch and physical reservations. A weight shard can be fetched once and retained, while mutable state remains at this layer worker over many tokens. **No full model or whole KV must be transferred per token** for ordinary layer-pipeline.

**Noncontiguous layer placement** is representable if source math and state boundaries allow and cost model tolerates extra hops; prefer contiguous groups when sparse networks because each extra boundary adds latency. Highly nonuniform hybrid layers might justify different per-group owners on fast fabrics.

## 6. Live state separate from compute: three physical plans

### 6.1 Cache hydrate once then local execution

Fetch an immutable compatible prefix snapshot or transfer a committed mutable state version from remote cache owner to compute node. Check `StateCompatKey`, resource reservations, page alignment, transport checksum and secure tenant scope; publish new location/version only at a committed task frontier. The new compute node owns local copy/lease for subsequent steps.

**Use when:** repeated future local compute will amortize a bulk transfer, link fast, and state layout compatible. **Reject when:** state huge, remote bandwidth constrained, recent prompt cache has short remaining useful life or full hybrid snapshot missing; recompute or remote operator may win.

### 6.2 Execute stateful operator beside remote state

Keep KV/SSM or sparse indexer on B and send **small activation/query** from A to the qualified attention/recurrent operator program on B. B executes into provisional state, returns compact output and readiness events. FFN/dense projections can stay on A.

**Use when:** remote cache is large, per-step query/result smaller, B has required math/ISA and per-layer network RTT + queue can be hidden or amortized by batching. **Reject when:** RTT per layer/token makes ITL unacceptable, B only storage without compute, state mutation isn't rollback-safe or slow tunnel relay path.

**For recurrent GDN/KDA,** do not replace exact time-dependent recurrence with ordinary remote softmax. The operator's own StateDomain schema, step ordering and snapshot support govern what may execute remotely. A state-only cache server may **not** be capable of running attention/SSM math; capability discovery must prove it.

### 6.3 Remote live cache byte reads per step

Only legal when physical remote memory access/read consistency/latency and owner leases can satisfy the exact operator, ideally a verified direct high-throughput fabric. Naively streaming full growing KV across ordinary network every token is **not** a default. Planner must estimate bytes and reject when bandwidth/latency costs defeat other placements or violate SLO. A tunnel path generally favors hydrate/recompute or remote compute rather than per-token full-KV reads.

## 7. Distributed sequence attention: compact partial-result composition

For mathematically ordinary softmax attention, token-range KV shards may execute attention partials **at the KV owners**. Let a fixed query have per-shard score values. Each worker produces:
- `m_i`: maximum valid attention logit for its causal/masked shard;
- `z_i`: sum of exponentials of score minus `m_i`;
- `n_i`: vector sum of exponentials times values under the same scale.

Combiner takes global `m = max_i(m_i)`, total `z = sum_i(exp(m_i-m) * z_i)`, total `n = sum_i(exp(m_i-m) * n_i)`, output `n / z`. This is **mathematically the same softmax weighted sum** in real arithmetic when shards partition valid keys with correct position/mask/scale. Finite precision/reduction order may differ; declared numeric and full-model quality gate required. Empty shards (all masked) have special zero contribution and well-defined `-infinity` maximum handling.

**Caveats:** multihead/GQA geometry, RoPE positional phase, causal mask, attention bias, sliding/local windows, latent indexer-selected keys and compressed KV semantics must be honored. Sparse global top-k selection may require global score candidate aggregation before sharded attention; a generic local fixed top-k can be wrong. Full softmax partition doesn't automatically extend to GDN/KDA recurrent state or deep learned compressor/indexer. **Operator registry must declare `PartitionAlgebra` and proof/reference**, else sequence sharding prohibited. This is a **capability extension**, not a baked-in mandatory attention algorithm.

Benefits: KV storage scales across attention nodes, full KV need not move every token, compact query/summary travels instead. Costs: broadcast/collective at each attention layer, P95 RTT, partial state update and memory pressure. May be profitable on fast local/rack fabric for long contexts, not automatically tunneled wide-area networking.

## 8. Placement plan validity, versioning and state migration

`PlacementPlan` binds:
- `SemanticProgramKey` and task stage/regime;
- `TopologyEpoch` and participating allowed nodes/link capabilities;
- `PlanEpoch` and immutable compiled RegionExecutionProvider candidates/program IDs;
- exact ComputePlacement, ParameterPlacement, StatePlacement, CachePlacement and TransferPlan;
- `StateCompatKey`, per-shard `StateShardLease` with ownership/fencing version;
- physical memory and network reservations, output/source numeric policy and tenant security;
- `FallbackPlan`: colocated, simpler layer split, portable provider, migrate/replay/refuse on failure.

A plan stays frozen for a **safe microstep/collective group**. Dynamic topology discovery can propose a new plan asynchronously; switching during an active speculative/remote collective would corrupt state unless a compiled protocol explicitly supports it. Plan changes happen at a **committed TaskFrontier** or an operator-specific snapshot/phase boundary where all old cohort events are quiesced, candidate shards copied/validated and owner leases atomically replaced in the logical StateRoot.

**Two-phase relocation (not a database):**
1. Reserve new owners + transfer immutable/committed compatible model/state snapshots, warm needed program.
2. Verify hashes/state codec and readiness, stop or fence old writer for that region at approved TaskFrontier, publish new placement and new remote state-shard leases in one root epoch. Retire old location only after late operations invalidated/fenced.
3. If migration fails: old authoritative committed root and old qualified placement remain, or reconstruct from latest canonical checkpoint/committed history; never mix half-old and half-new state.

A single cold **KV prefix-cache hint** may be stale without affecting correctness: revalidate bytes/hashes/availability on use, fetch elsewhere or recompute. A **mutable state shard owner** must have stronger lease/fencing epoch and cannot be selected from gossip without verification.

## 9. Minimal control plane and remote worker protocol

**Default installation:** one process on one host, zero remote peer discovery/network threads or unnecessary collective tax. A user may explicitly create an authorized private peer group; node participation is a **capability/authorization**, not automatic trust of subnet/broadcast/tunnel. Early implementation may use configured peer IDs and addresses; optional mDNS/overlay discovery later.

Minimal **PeerAgent** on each authorized machine:
- exposes signed `NodeCapabilities`, version, quotas and heartbeat;
- accepts scoped `PrepareExecutable(artifact/program/hash/shape)`, `ReserveResources`, `ExecuteRegion`, `TransferState/Activation/Weight`, `Cancel/EpochFence`, `Release`;
- uses same local `RegionExecutionProvider`, `DeviceBackend` and `ResourceArbiter` as standalone zerogravity;
- does **not** run a separate chat API/server, model orchestrator, state-root publisher or arbitrary remote shell on behalf of peers.

Illustrative wire identity, **not frozen ABI**:
```text
protocol/schema version + cluster membership epoch + peer identity
model artifact + semantic op + quant/shape/numeric and program hash
session id (opaque capability) + TaskFrontier + coordinator generation
placement plan id/epoch + state shard id/version + resource lease token
region id, input/output shape and transfer descriptors + operation sequence
deadline, cancellation epoch, checksum/authenticated payload and ACK level
```

Encode bounded typed frames with explicit endian/version/limits, replay protection, per-stream quota and cryptographic transport identity. Peer only executes verified/allowed model programs and tensor operations; **joining a cluster is never permission to run arbitrary arbitrary model-supplied code or arbitrary process commands**.

Control plane can use authenticated QUIC/TCP over an existing private tunnel, with coarse session/task metadata. On suitable fabric a distinct data plane can use direct memcpy/IPC/P2P/RDMA. `TransportProvider` chooses physical implementation from measured `LinkCapability`. Prioritize state transfer and token-critical activation over optional cache warming/telemetry via credits. No transfer may outlive its source/destination BufferLease or stale RDMA registration.

## 10. Coordinator, split brain and transport failure

**One logical TaskCoordinator session writer** remains the authority for root publication; it may be placed on a chosen machine independently of model compute. Local peer workers only `Prepared/Ready/Failed` state versions for the same expected `StateRoot`, attempt/placement epochs and required participant cohort. A remote buffer ready event does not mean a new token is committed; task output sequences are emitted **after** coordinator PublishRoot.

**Network partition/leader loss:** losing the coordinator can lose volatile prepared work and possibly recent published outputs not durably replicated. We do **not** promise transparent failover or exactly-once delivery. To permit recovery:
- **SessionLease / fencing epoch** from a trusted coordinator or future quorum/lease service; a node with expired/older epoch must reject writes.
- if supported, persist or replicate **immutable committed checkpoints** and output cursor, with explicit durability level and privacy; reconstruct from last safely known checkpoint and compatible StateCompatKey, replay where exact and affordable;
- in a partition, **fail-stop or serve only sessions whose coordinator lease remains valid**; do not create two independent writers with competing roots; late old coordinator fenced on rejoin;
- worker/collective timeout after partial GPU/remote DMA: quarantine affected buffers and abort prepared candidate, not “release because socket closed”;
- queue/graceful drain/rebalance at safe stage/frontier, avoid hot plan thrash based on transient P95 jitter.

**Consistency distinction:** immutable weight/model/prefix artifacts can be content-addressed and eventually discoverable; **mutable authoritative live KV/recurrent state must be linearizable under its single session-root writer** within the promised volatile epoch semantics. Durable exactly-once distributed output/consensus is optional future scope, not implicit from network tunnels.

## 11. Network-aware cost planner and performance policy

Choose the physically best plan **by task phase/workload, not static number of GPUs**. Input includes actual state bytes and model/quant, activation boundary bytes, model layer FLOPs and measured kernel time, cache hits/age and acquisition cost, output/token/denoise work unit, concurrency/fairness, link throughput/RTT/P95/jitter/loss, transfer staging+crypto+double tunnel overhead, power/energy/egress and failure risk.

Useful qualitative cost model:
```text
Per-step critical path =
    longest dependency-path of device compute + remote region waiting +
    peer control latency + data movement + state snapshot/fences
    minus legally overlapped independent async work

Placement objective =
    minimize quality-constrained P95 task latency / resource cost
    subject to physical/transport/tenant rights/StateBridge/SLO budgets.
```

A transfer `T_move` at minimum includes `bytes / effective_link_rate + RTT_or_handshake + buffer_copy + crypto/IO costs`; **real** asynchronous overlap is measured, not assumed. Multiple separate per-layer interactions multiply link latency; single prefill/decode state transfer has large bytes only once. The measured link and cache transfer are directional and affected by other tasks.

**Plan modes:**
- **Latency**: local/state-colocated, minimum serial network cuts, no unnecessary remote per-token action.
- **Capacity**: contiguous layer groups, cached shards and longer latency acceptable if model otherwise cannot fit.
- **Throughput**: multi-session pipeline, expert/tensor/sequence sharding on fast links, prefill/decode pools and multiple replicas.
- **Cost/Energy**: prioritize existing idle nodes/storage and model sharing, but never violate correctness/SLO/privacy or turn off CPU/GPU safety.
- **Private**: only nodes authorized for specific model and tenant content; remote bridge may be denied even if fastest.

**Minimum performance qualification:** no generic “more machines = faster” claim. Compare all-local same model/quant when it fits, forced offload, layer split, remote cache hydrate, attention/FFN split, sequence shards, P/D and hybrid placement with controlled link emulation and real LAN/tunnel/relay links at C1 and C8+ with long context. A capacity-only win can be useful while decode t/s decreases; label it honestly.

## 12. Distributed placement by task kind

- **Language generation**: layer and attention KV/SSM state, MoE experts, prefill/decode, trained MTP verification and tokens; coherent causal checkpoints and sampler/grammar owner.
- **Long agent context**: immutable full-prefix snapshots shared across requests, decode KV sequence shards, remote attention/core versus local FFN, reducing repeated KV movement; application/tool calls still permissioned outside core.
- **Embeddings/rerank**: stateless or windowed encoders sharded/replicated per batch, remote static graph program likely efficient; no language KV required.
- **ASR/TTS**: audio preprocess/encoder/acoustic/vocoder stages on different machines if feature/output size makes sense; per-PCM/window frontier, link codec/latency, private speaker/audio data.
- **Image/video diffusion**: denoiser/encoder/decoder stages can be placed separately with large latent tensors or frame streams; model weights may dominate RAM, transfer cost vs compilation/step loop and media data rights must be measured. Stage full-program graph on target accelerators when appropriate.
- **Future training/adapter fine-tuning**: ParameterVersion/gradient/optimizer sharding and fault semantics are independent future TaskDriver capabilities; inference sessions pinned to immutable parameter versions, no silent cross-task weight mutation.

A `RegionExecutionProvider` can own a remote closed program across multiple local chips and return one Ready event; the host **must not emulate every internal TPU/wafer graph operation over the tunnel**.

## 13. Security, model rights and user experience

Local-first: no outside hosts used without explicit user enrollment. Maintain **node identity, authorized model/artifact set, tenant data permissions, signed program/source/quant provenance, transport encryption, certificate/key rotation, lease expiry and clear revocation**. Different administrative domains are mutually distrustful by default; no automatic prompt/embedding/model weight export, despite valid tunnel routing. Weight licenses may prohibit redistribution; a host's spare GPU capacity doesn't override model rights.

Monitoring exposes per-peer capability, direct/relay transport, egress bandwidth and cost, actual layer/attention/FFN/weight/cache/state placement, memory reservations, qualifying state schema, observed network P95, output/compute owner, and why a requested topology is rejected or slower. The CLI/SDK can offer simple **one-machine / add trusted peers / auto measured topology / pin group / explain plan** modes, while advanced placement can be declarative/locked. Never expose raw user data or RDMA memory keys in traces. A tunnel peer need not open a public API.

**No implicit uptime promise:** a tunnel relay may drop, NAT change or worker vanish; fail-stop/recover from last valid committed root and report why. No distributed dynamic load balancer, membership consensus database or Kubernetes dependence required for first 2–3 private nodes. Scale control-plane sophistication only with measured need.

## 14. Proof/test program and staged delivery

**Stage D (design/simulator, independent of physical network):**
1. 3 fake heterogeneous nodes, different compute/weight/state/cache placements, exact same SIR/TaskDriver and StateRoot, no cloned inference service.
2. Layer pipeline with KV colocated per layer; capacity-first and C1 serial latency, two chunk prefill overlaps.
3. Remote immutable prefix cache: hit/miss/partial state, full hybrid GDN/SSM/indexer compatibility, transfer once vs recompute.
4. Attention versus FFN: KV colocated with attention node, selected activations/results over slow and fast links, hybrid attention cost.
5. Sequence-token KV shards: mathematically exact softmax shard summary combine and numerical quality, reject unsupported sparse/indexer/recurrence.
6. Per-step remote full KV read negative test: cost planner must reject tunnel/WAN unless measured valid, compare query remote attention.
7. Transport topology: direct LAN vs high-RTT/tunnel peer relay; RDMA capability never inferred from overlay; bandwidth/crypto/MTU effects.
8. Coordinator fail/reconnect, duplicate frames, old-epoch remote writes, lost Ready ACK, network partition, no split brain or uncommitted output.
9. State migration across machines at committed frontier, disabled fast path and recovery old placement, no memory leaks or zombie DMA.
10. Different TaskDriver (encoder/ASR/image) stage placement and privacy/tenant restrictions without new backend server.

**Physical qualification (future, only with permission and accessible machines):**
- 2 local heterogeneous machines on Ethernet or direct high-performance link, actual model/checkpoint/quant and generated tokens, multi-node layer split;
- same through explicitly enrolled private tunnel with direct/relay path fingerprint, measured P50/P95 and energy, correct fallback;
- independent remote cache/prefix + optional remote attention/FFN on verified link, snapshot migration and per-state math reference;
- higher-bandwidth rack RDMA/collectives/topology and eventual TPU/wafer/ASIC compiled partition only if SDK/device available;
- mixed node drain/rejoin/failures without leaked state, at-most-once live delivery attempt or explicit cursor resume.

**Implementation staging:** P00 local CPU/GPU no network overhead → P07 optional transport seam/fake peer → P09 trusted peer enrollment/metadata → P10 per-state handles/cache directory → P16 work planner cost → P19 remote region worker / layer split first, then remote prefix/P-D, attention/FFN and sequence shards on qualified links → P22 matched hardware tests → P23 new topology extension drill. Nonessential service orchestration/consensus/distributed KV datastore is **deferred** until needed. Existing 24-phase IDs preserved.

**Plan acceptance statuses:** ARCHITECTURE_ONLY, SIMULATED, TRANSPORT_TESTED, SEMANTICALLY_VALIDATED, STATE_SAFE, PHYSICALLY_QUALIFIED, PERFORMANCE_QUALIFIED, PRODUCTION_QUALIFIED. Do not mark functional because a network library crate compiles. A model/task unsupported by any remote accelerator must still work in available qualified local plan when possible.

## 15. Architectural completeness test

A new machine with a different GPU, NPU or topology should require **only** NodeCapabilities, RegionExecutionProvider backend and a qualified peer TransportProvider; it must not require a new model math description, TaskDriver, API server, StateRoot coordinator or independent distributed execution engine.

A new placement strategy (KV remote attention, per-layer cache shard, P/D transfer, token-range attention or expert route) should require **only** a legal region/StateDomain partition strategy plus TransferPlan and cost/failure policy, leaving other models/task kinds untouched.

**Core invariant:** distribute *where it helps* and colocate *where it is necessary*, but never trade away source mathematical truth, full causal state, physical memory safety, authenticated remote access or a minimal performant single-host fast path.

## 16. v4.3 — model router load balancing versus distributed one-model sharding

**ModelRouter operates at TaskRequest/model admission; distributed PlacementPlan operates within an already resolved exact model binding.** A single physical `ResidentModel` may shard one checkpoint across several machines (pipeline/tensor/expert/attention/state), whereas two different `ResidentModel` deployments of the same exact checkpoint/quant/TaskDriver/numerical policy form an **equivalent replica group** eligible for request-level load balancing. Two distinct model checkpoints on different nodes are **not** equivalent replicas, even if user alias or API format seems similar.

Route choice factors: source/tenant authorization and model weight redistribution rights, per-peer RAM/VRAM/prefix cache/StateShard locality, measured link direct/relay RTT/P95, cold load/graph warm and KV migration cost, available replica queue, model-parameter/quant source fidelity, task phase and requested SLO. Request/session binding to an already live distributed StateRoot remains sticky unless compatible full-state and placement epoch migration. A helper remote peer executing only one layer doesn't expose its own OpenAI server or independent model routing. When a target/draft/encoder pipeline uses several different models, the parent task reserves each model deployment under one admission budget and separate state/quant identities.

No automatic remote use from a local OpenAI API request: explicit permission to offload user content and licensed model weights required. A runtime may expose many remote qualified models through **one** local loopback/API endpoint, with `GET /v1/models` filtered by current tenant and actual task support. A model alias hot reload never changes active peer-owned StateShard generation or model source. [Router](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md).
