# ZeroGravity — original history, design and open-work concordance

Date: 30 Nov 2026. Repository: `/home/pvl/spaces/abird/src/zerogravity`, existing `main`.
Historical source ceiling retained for this companion's inventories/open-work snapshot: `e98a66370914edc804ecc3bb840554f5d9173a7e`.
Recovered transfer continuation: signed `196f5e05e3cdc70608b29108f75a0092e19d9105`; exact qualification and acceptance are owned by the coordinator's current main handoff §0.
Purpose: preserve a navigable account from the original October design through the 29–30 Nov programmable/native work, together with every owning plan's literal unfinished-work markers and the complete retained document map.

This is the historical/design/open-work companion to [the current handoff](CURRENT_HANDOFF.md) and [30 Nov transfer recovery](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md). The coordinator's new main handoff owns the recovered Downloads phase's source, review, failed/interrupted scopes and final acceptance at `196f5e05`. This companion preserves its older historical snapshot and does not infer acceptance from a checked plan item. The exact pre-recovery accepted ceiling is `e98a6637`; the recovered continuation is recorded separately in Appendix B.

Read [AGENTS.md](../../AGENTS.md), [the plan rulebook](../plans/README.md), [current queue](../plans/TODO.md), current main handoff, and the selected owning TODO before implementation. Live source, tests and inspected execution outrank dated narrative. A design, example, metadata parser, compiled feature, synthetic fixture or historical checkbox is not evidence of a supported learned model or physical execution.

Navigation:

- [Original intent and invariants](#original-intent-and-invariants)
- [Beginning-to-current chronology](#beginning-to-current-chronology)
- [Accepted programmable stack and its boundaries](#accepted-programmable-stack-and-its-boundaries)
- [Current parallel lanes and preserved qualifications](#current-parallel-lanes-and-preserved-qualifications)
- [Plan ownership concordance](#plan-ownership-concordance)
- [Retained historical packs and original anchors](#retained-historical-packs-and-original-anchors)
- [Conflicts, obsolete instructions and how to read markers](#conflicts-obsolete-instructions-and-how-to-read-markers)
- [Appendix A: complete current document inventory](#appendix-a--complete-current-document-inventory).
- [Appendix B: every post-29-Nov-handoff commit through `e98a6637`, plus the exact OA7D-to-UX11D bridge, complete reachable-history coverage and signed recovered transfer continuation](#appendix-b--exact-post-29-nov-handoff-accepted-source-chronology).
- [Appendix C: exhaustive owning Uncommitted open/active/blocked marker extracts](#appendix-c--exhaustive-owning-uncommitted-marker-extracts).
- [Appendix D: additional specification/release markers outside owning TODOs](#appendix-d--additional-current-specification-and-release-markers).

## Original intent and invariants

The [10 Oct master plan, reviewed 12 Oct as v4.3](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md) defines a practical Rust-owned modular AI execution fabric: faithful trained-source mathematics, useful task/model breadth, latency/throughput, physical efficiency, reliability, security and a small cost of adding new models/devices. The first reachable design commit is `be95424837deb7919adf34503db71d27d3ad3adb` on 13 Oct; original document design dates precede Git's first commit. [Requirements U-001–U-022](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md), the [publication engineering specification ES-00–ES-15](../../docs/ENGINEERING_SPECIFICATION.md) and [whitepaper](../../docs/WHITEPAPER.md) preserve the original user argument and falsifiable ambitions. They do not assert that all architectural goals have shipped.

The durable design is to define mathematical semantics once, keep task control separate, substitute qualified closed regions, plan actual resource/async capabilities and reuse one loader, coordinator, scheduler, service and output lifecycle. Inference is the first product; general task/modality extensibility is the goal. Agent tools, RAG and external side effects remain above the trusted compute boundary. Optional gradients, optimizer state and ParameterVersion are future extensions; training support does not follow from their design seam.

Four concerns stay distinct: execution fabric; model mathematics/planning; native/library/capture/compiled implementation; physical backend. A mature BLAS library is neither a graph compiler nor another inference engine. Native CUDA/HIP can reuse suitable vendor/operator libraries under the original owners. Native Vulkan does not require IREE. New family semantics belong in model crates; shared operators and physical owners remain shared. Workload lengths, reference-case numbers and old source IDs are data/provenance, not production architecture names.

There are three preparation stages and **two enduring execution representations**. Source ingestion authenticates original configuration, tokenizer/processor, learned roles, axes, weights and immutable backing. ModelProgram/ForwardPlan carries canonical semantics, shapes, finite-precision meaning and effects. Preparation binds supported operators/providers and original source/resource owners into the physical executable. Source artifacts are inputs; RIR/KIR/provider compiler graphs are transient lowering views, not another canonical IR or hot-path interpreter. A digest alone cannot recreate an original source issuer or retained preparation.

The governing contracts remain [modular architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md), [composition](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [semantic/compiler refinement](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md), [minimal execution spine](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md), [state](STATE_CACHE_AND_TRANSACTIONS.md), [invariants](INVARIANTS_AND_FAILURE_SEMANTICS.md) and [async commands/resources](ASYNC_RESOURCE_COMMAND_IR.md). Their important invariants are:

- One logical StateRoot publisher per session. KV, recurrence/convolution and every other required state domain prepare private compatible versions at one causal frontier. Ready/Failed device events do not publish semantic state. Commit the complete root before exposing committed output.
- Cancellation, speculative rejection and failure cannot leak provisional tokens, latent/media output or partially committed state. Prefix reuse, forks and restore require complete-domain identity, positions, numerical/profile compatibility, page/COW generations and real reader lifetimes.
- Original backing/range/source/lease/generation and queue identities govern access. Shared immutable readers retain actual owners; independent mutable sessions remain private.
- One ResourceArbiter owns physical admission. Device pools/provider workspaces suballocate within it. Account source/parameters, persistent context/compiler/modules, scratch, code/captures, transfer/staging, synchronization and actual overlap. UMA/shared backing counts once.
- Logical eviction, retired envelopes, retained charged pools and physically freed driver/OS bytes are different observations. No implicit reclamation or per-provider global budget. Unknown submitted completion fences/quarantines original owners; process death is not retirement proof.
- One fair worker/cohort/scheduler lifecycle. Task control selects stages without becoming another token scheduler. Retaining all future pipeline model readers is distinct from reserving every stage's worst-case workspace in advance.
- A supported pre-enqueue shape/capability miss can refuse or select an already qualified prepared decomposition. Submitted failure cannot silently switch providers and retry against the same root.
- Default delivery is ordered attempted delivery. Durable recipes, native operation retention, output replay and exactly-once external effects have different guarantees. A dropped acknowledgement or observer is not permission to resubmit a mutation.

Source ecosystem, artifact representation and model architecture remain separate. HF is a distribution ecosystem; Safetensors/GGUF are representations; transformer/GDN/MoE/diffusion/audio describe mathematics. Primary sources remain authenticated original HF configuration/tokenizer/processor/indexed weights and verified GGUF with its own codecs/rounding. No mandatory ONNX conversion, Python model runtime, remote code or silent precision/source fallback. Original Qwen3.5 0.8B/2B and Qwen3.8 27B are first performance targets; Gemma, sparse/hybrid, media and other families require their own actual source/task/reference/physical acceptance.

## Beginning-to-current chronology

The table summarizes durable consequences. Exact original evidence, formulas, failed experiments and every older commit remain in the historical packs below and Git; this summary does not broaden their source/hardware/numerical scopes.

| Period / checkpoint | Work and durable consequence | Exact navigation |
| --- | --- | --- |
| 10–13 Oct | Initial architecture, comparative compiler/runtime research, v4 critique and v4.3 local UX/router/API. One state writer, two enduring representations, coarse global admission and optional closed native/graph/static-dataflow regions. | [Master §§1–15](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md), [critical review](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md), [reconciliation](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md), [publication dossier](../../docs/README.md) |
| 13–18 Oct | Immutable source and physical/state roots; sharded artifacts/cache transactions; CPU math; source/layout/tokenizer and Qwen/Gemma family contracts. Parser support stays distinct from trained execution. | [Immutable source spec](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md), [acquisition spec](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md), [Qwen/Gemma research inventory](#appendix-a--complete-current-document-inventory) |
| 19–22 Oct | Audited CubeCL/native CUDA/HIP, resident ownership, fair waves, task drivers/runtime/serving; BF16/quantized/state/attention publication. | [21 Nov pack](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md), [22 Nov pack](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md), owning model/numerics plans |
| 23–29 Oct | Single-binary CLI; source/device/PCI identities; ordinary source-derived CUDA versus finite captured qualification; context admission, aliases and acquisition. Captured-case success is not runtime generality. | [Numerics TODO](../plans/numerics-and-context/TODO.md), [routing TODO](../plans/cli-device-routing/TODO.md), [Fabric original decisions](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md) |
| 29 Oct–3 Nov | Fabric vNext transition consolidates source/model/state/runtime/SDK/serving and cold preparation. Bounded S/F/Q0/Q1/Q2 acceptance; deferred expansion survives. | [Transition README](../plans/fabric-vnext-transition/README.md), [transition TODO](../plans/fabric-vnext-transition/TODO.md), [parity matrix](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md), [decisions/acceptance](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md) |
| 5–8 Nov | Populated HIP, explicit total budget, resident 27B, real source/host lifetimes, source chunk reuse and feature-composition repairs. | [14 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md), [15 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md), model-execution archive |
| 9–13 Nov | CUDA B2/B4/B8, compact device feedback, GDN/attention/state kernels, temporal/chunked prefill, private state and single-root publication. Losing selectors retained as primitives. | [18 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md), [model execution](../plans/model-execution/TODO.md) |
| 14–20 Nov | X2/27B recovery; paged/hybrid KV/COW; fair refill; graph/cache/lifecycle trials; SSD/source-window transport and physical accounting. | [20 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md), [memory TODO](../plans/memory-and-streaming/TODO.md), [serving TODO](../plans/serving-and-speculation/TODO.md) |
| 21–23 Nov | Feature/build/product convergence, typed errors, public serving/UX designs, optimized-vLLM baselines, CUDA FA2/QK rotary/export and HIP cohorts. | [23 Nov §§5–16](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md), [baseline](CURRENT_BASELINE.md) |
| 24 Nov morning | gfx1150/gfx1151 exact projection/RMS/GDN trials, source-exact hoisted traversal and guarded triangular arithmetic, shared aligned prefill. Reuse mature native math while owning the fabric. | [24 Nov morning](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md), [25 Nov foundations §6.1](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md#61-detailed-24-nov-morning-to-first-foundation-work-historical) |
| 24–25 Nov | Shared source preparation, closed semantic/provider regions, original parameter materialization and accounting, source-derived loading, state/checkpoint/source/device/control contracts. Bounded Phase 1 exit at implementation `5a7535e7`, closeout `d5030ad4`. | [24 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md), [25 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md), [Phase 1 exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md) |
| 25–26 Nov UX1–10 | Shared presentation/control/downloads; canonical run/serve/config/profiles; native TUI then embedded Web with original actions, receipts and lifecycle. | [UX9B exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md), [OA7D complete UX ledger §7](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md#7-complete-phase-2-and-public-serving-chronology), [CLI guide](../../docs/CLI.md) |
| 26 Nov UX-P | Mouse/panes/theme/editor/ergonomics, toolbar-free contextual UI, full defaults/errors and source-bound live model observations. | [UX-P-M1](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md), [TUI design](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md), [performance UI contract](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md) |
| 26–27 Nov OA1–10 | Bounded public transport and semantic requests; Responses/Chat/Completions; capability-bound embedding/audio; OA7E learned translation `1585b579`; bounded native text Realtime `4735621b`; OA10 closes the tested supported subset. | [OA4B](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md), [OA7D + recovered OA7E appendix](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), [OpenAI plan](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md), [actual API guide](../../docs/OPENAI.md) |
| 27–28 Nov P3A/B/C | Restore optimized pinned X2 comparator; ordinary cohort/envelope readiness; compact HIP feedback; source-exact RMS/flattened GDN regions and paired C1/C8 baselines. P3D shutdown-rejected trace is diagnostic. | [Full plan §3](../plans/FULL_IMPLEMENTATION_PLAN.md#3-rocm--amd-parity), [baseline](CURRENT_BASELINE.md), backend/model TODOs |
| 28 Nov UX11A–D | Search/focus/diagnostics/tasks/logging/source-aware choices, real native Nix package and physical L5 launch/retirement. Accepted `683ac065`, assembled 2620/0/112, 327 suites. | [UX11 follow-up](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md#28-nov--ux-11-follow-up-user-priority-before-rocm-continuation), [29 Nov handoff §5](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md#5-historical-implementation-beginning-through-ux-11d) |
| 28–29 Nov discovery/reload | Native HF/GitHub/local discovery; exact immutable preview; HIP stable physical context with independent per-model lifetimes; CUDA stable ceiling/headroom; authenticated source diagnostics. Sequential reload is not simultaneous multi-model GPU support. | [29 Nov §§6–9](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md#6-provider-discovery-and-gpu-launchreload-after-ux-11d), [platform TODO](../plans/platform-and-release/TODO.md) |
| 29 Nov PS-F1/F2/F3 | Reusable Service/Client; retained operations; serial task/model/mapping authoring; atomic portable recipes and scoped command replay; original CPU region/checkpoint contracts; live CPU registrations, complete composition retention and guarded durable activation. | [29 Nov §§7–9](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md#7-ps-f1--reusable-native-service-and-sdk), [programmable committed TODO](../plans/programmable-service/TODO.md#committed) |
| 29 Nov MCP recovery | Initial SDK MCP `b262daba`; operational model/source/settings/listener/cache/run projection and rmcp writer/collector corrections `f9368ec1`; documentation `c86e2f2e`. | [29 Nov full handoff](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md), Appendix B below |
| 29–30 Nov M1/M2 | Acquisition/resources/subscriptions/private HTTP; authenticated Unix attachment/SSE/typed SDK/MCP; foreground host/run ownership; attached Web loading, inventories, maintenance, discovery/source editing, repository/partial/profile/listener/acquisition workflows. | Appendix B and [programmable TODO committed sections](../plans/programmable-service/TODO.md#committed), exact ceiling `e98a6637` |
| 30 Nov recovered Downloads | Interrupted live transfer observation/control recovery is coordinated separately; exact source/result/acceptance belong in the new main handoff. | [30 Nov recovery](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md), [next prompt](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md) |

Historical UX/OA/model phase numbers identify scopes, not universal support. An accepted bounded Phase 1 never required every future backend/compiler, and an accepted protocol projection never supplied missing model equations or physical qualification.

## Accepted programmable stack and its boundaries

[29 Nov handoff §§4,7–10](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md) preserves complete original accepted narratives. [Service design](../plans/programmable-service/README.md), [API/protocol contract](../plans/programmable-service/API_AND_PROTOCOLS.md), [composition/adaptive design](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md), [phase plan](../plans/programmable-service/IMPLEMENTATION_PHASES.md) and [owning TODO](../plans/programmable-service/TODO.md) distinguish targets from current surfaces.

PS-F1 supplies embedded Service/cheap Client around original Runtime, management supervision, bounded retained outcomes and wake-driven original receipt collection. CLI/TUI/Web use native shared behavior; logging failure does not replace the operation result. No implicit global runtime/signal/socket/UI in an embedded library. Direct calls do not serialize or require localhost HTTP.

PS-F2 supplies bounded serial-task drafts, immutable revisions, exact loaded bindings and original pipeline execution; distinct source-bound model/mapping drafts over ModelProgram/ForwardPlan; whole-program/region inspection; a **real but bounded stateless OnePlus RMS CPU provider**, not arbitrary model authoring or two-operation transformation. Atomic recipe/command storage gives exact scoped replay and fresh authenticated rebinding. Keyed CPU preparation safely interrupts accepted unstarted work; historical Started/CompletionUnknown does not reconstruct physical owners. Committed CPU checkpoint inspection and region estimates retain exact original codec/source/frontier/charge and advisory status.

PS-F3 supplies compatible live **CPU host-text** registration, complete admitted serial-composition reader retention, generation-guarded activation and durable intent/Started/publication reconciliation in the original store. Workspace is admitted at actual stage boundaries. Unsupported configuration/executors require drain/reprepare. Shared CUDA reader-retention evidence does not qualify GPU live-add. General policy transitions and full task continuation remain follow-ons.

M1 projects native owned Query/Command/operation semantics through optional official rmcp. Immutable host-selected grants, compiled capability filtering, exact decimal full-width IDs, original redaction and bounded structured results apply to tools, resources and subscriptions. The core advertised in these commits is 2026-07-28; older protocols/extensions are not implied. Three tools remain thin native projections, not a second engine/store. The actual writer bound sits below rmcp, covering internally generated error responses. Idle reads/subscriptions stay idle-capable while stalled writes/flush/shutdown are bounded.

Explicit acquisition at `bb28abdc` is original Client preview/pull: metadata-only preview; explicit consent and immutable file pin for pull; separate preview/acquire/online grants; host-fixed cache/transport/options; original payload holds, transfer admission and verified publication. `LoadAcquired` retains original AcquiredSource/cache context and custom-cache refusal. This is not all native quant/filter/release selection parity. Authorized resources `06ca3c16` use Service-bound canonical `zg://` identities and original queries; bounded control notifications `f08e9148` invalidate only original-ring publication coverage, not every resource mutation.

Private MCP HTTP at `dacefedc` uses official Streamable HTTP/Hyper with an explicit endpoint bearer, numeric loopback Host, every Origin refused, bounded request/connection/IO ownership and request-scoped SSE without a session/replay store. Public OAuth issuer/audience/discovery and remote TLS remain separate actual-deployment work. MCP credentials, browser bearer and native Unix credentials are separate authorities.

M2 starts at `e0383178`: authenticated private Linux Unix HTTP/JSON; component-wise no-follow path checking, peer credentials, retained instance lock and original Service identity. Stale cleanup needs established absence/refusal under that lock; auth/version/busy/unresponsive-live-owner errors do not trigger embedded fallback. Bounded native SSE `e9f42a08` streams the original ring with explicit cursors/gaps, heartbeats and cancelled-read parser continuity. Owned `ControlClient` at `5ed41ae4` dispatches direct or attached typed requests and MCP with pinned grants; transport uncertainty remains distinct from native errors and never retries mutations.

Foreground daemon/MCP modes `81dbbce0` reserve the endpoint before constructing Service and retain its lock through joined cleanup. `5f17ca79` streams the original foreground run receipt with exact initial acceptance and final task/model/usage/finish, bounded output, cancelled-read continuity and original cancellation on owner/peer/host loss. A foreground run is not silently made a retained background operation.

Attached Web `e56d9333` and subsequent commits reuse the original Web auth/action slot/observer presentation. They resolve host-relative configuration/cache/source context, preserve fixed grants, exact registrations/listener generations/retained observations and browser-safe errors. UI exit detaches accepted management observers and leaves the foreign Service alive; request-owned foreground output has explicit cancellation semantics. Cold partial files are samples, not live transfer handles. Profile activation historically validates a document; selecting future host actions requires an explicit contract. Source removal is not cache eviction; repository discovery is not payload consent. See Appendix B for each increment and its recorded full gate.

The actual learned existing-source lifecycle checks in these commits preserve original source/state/resource/receipt owners. New frontend/wire/metadata results add no GPU mathematical parity, performance acceptance or new weight-download authority.

## Current parallel lanes and preserved qualifications

The [28 Nov scheduling decision](../plans/FULL_IMPLEMENTATION_PLAN.md#delivery-order) supersedes older ROCm-before-CUDA serial order. UX11D and bounded PS-F1/F2/F3 are accepted. Ready ROCm, CUDA, MCP/native attachment, memory/resource and capability work proceeds independently through existing owners. A common-authority defect gates affected consumers; an adapter/backend-local blocker does not stop unrelated ready work. Vulkan is later Phase 5; concrete external providers are later Phase 6. Shared build/device contention is scheduling, not an additional architectural gate.

| Lane | Concrete remaining capability | Required qualification / preserved limit |
| --- | --- | --- |
| ROCm Phase 3 | Source/state/numerical and matched optimized parity; temporal/GDN/attention, ragged refill, direct paging and throughput | X2 exact models/profile/capacity; independent complete state and cancellation; fresh pairs after optimized changes; P3D failed shutdown is diagnostic |
| CUDA Phase 4 | Independent populated state/reference gaps and C4/B8 divergence; useful native BLAS/attention/paging/capture selection and matched serving | Missing approved active-context/2B references stay explicit; pre-submit miss differs from unknown submitted work; no selected-route fallback |
| Memory/serving | Logical context versus unique backing and unused guaranteed/progress/prepaid credit; dynamic checkout/growth/rollback/trim; demand-aware fair admission; direct page-table execution | One original ledger, immutable admitted obligations, COW/page/domain ownership and no hidden full-context staging; independent backend qualification |
| Tiered cache | Actual local RAM/SSD codecs/async IO, bounded queued bytes/staging/peak and verified manifest publication | Whole-checkpoint persistence does not establish bounded page/domain spill; logical demotion does not free backing; live parking needs PS-S continuation; remote providers require separate authorization |
| PS-M | Broader TUI/UI attach-or-embed, high-level attached borrowed/collected handles, artifact streams and unlike-feature result metadata | Existing owned control/MCP/run/Web paths are bounded accepted subsets; upload/import only with an actual client-local data consumer; no mutation replay |
| PS-C1/C2 | Bounded typed text fan-out/join/format graph; separately a useful source-bound authored model through normal catalog/load/run/serve | C1/C2 independent; intended model semantics validated against an independent reference before lowerings; no second graph interpreter |
| PS-K1/K2 | Many-to-many requested/prepared/executed provenance, actual resident chains and a replacement covering at least two canonical operations | One RMS lowering does not satisfy K2; preserve escaping values, separately rounded residuals, effects and post-mapping liveness; slower correct primitives may remain unselected |
| PS-E1/E2 | Full offered-work trials/lineage, then finite actual prepared selection/transition policy | Exact/sampled/aggregate/unavailable facts distinguished; bounded trials/compilation/interference; original activation/coexistence; production unchanged without qualified gain |
| PS-S | Real stop/restart/continue then useful task/pipeline resume/fork/migration | Neural state plus task/RNG/input/output/consumed/emitted frontiers and exact codec/source/backend/layout; recipe rerun is not resume |
| PS-X | Real isolated compiler/artifact/native trial and parent-authoritative resource IPC/supervision/retirement | Child process_shared or process death cannot mint/release credit; unknown GPU completion stays quarantined; honest dedicated/maintenance scope first where needed |
| Vulkan Phase 5 | Actual learned model/state/cohort/format correctness and competitive native performance | Bounded operators/coherent mapped backing are not whole-model parity, arbitrary UMA or foreign storage; use appropriate native Vulkan baseline, not imaginary vLLM Vulkan |
| Compiled Phase 6 | Actual optional MIGraphX/TensorRT/IREE/ORT region/model consumers and measured benefit | Prefer direct native graph construction for MIGraphX/TensorRT; ONNX import separately authenticated; admit repack/dequant/layout/persistent workspace and actual interop/completion |
| Source/model/media breadth | Broader providers/codecs/families, trained MiniLM, natural audio quality, TTS/image/video and distributed/heterogeneous work | Each owns exact source/license/authorization/reference/clock/state/physical gates; format/API skeletons and source-free mocks grant no learned support |

[Elastic context/residency](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md) is approved detailed design, not a completed implementation. Basic bounded scheduling does not wait for PS-E/MCP. Child quotas subdivide original authority; unique shared pages/UMA count once. Lower-cap policy drains old obligations while retaining spendable admitted guarantees and progress credit. Unknown demand is unavailable, not zero. Logical max context with a short request must not allocate maximum state per session. Direct append/attention must remove hidden full-context gather/staging on that selected path. Existing contiguous/gather routes retain their own demand/admission observations.

Tiered-cache descriptors rebind fresh owners; complete immutable extents precede durable manifest publication. Charge source/destination/staging and real async transfer lifetime. Prefix cache is dispensable; parking active task state is a different PS-S guarantee. Broader async/direct IO, foreign storage and remote tiers stay capability-bound.

OA6's synthetic BERT/source-bound runtime/protocol evidence is **not trained MiniLM acceptance**. OA7 learned Gemma4 audio/translation has exact built-in/native-only, processor/source and test-eligibility limits; natural speech/general quality remains open. OA8 synthesis/image edit/generation has no implied approved learned source. OA9 accepts bounded native text Realtime, not audio/video/duplex capability. MM-01–24, rational media clocks, complete VAE/tile/frame commit, VAD/barge-in, playback ACK/frontiers, source-granted context hints and quality metrics remain explicit in multimodal/serving owners.

Local Renoir/gfx90c remains held. Historical X2 resource authorizations do not authorize new model payloads, SDK/privilege changes, driver reset/recovery, services/configuration changes or deployment. Routine declared trusted Nix/Cargo dependencies are authorized by current AGENTS; do not resurrect obsolete extra-approval/offline-no-substitution requirements. Acquire dependencies before isolated execution. Use existing approved model bytes or controlled fixtures; no new weight download is authorized by this companion.

Performance remains governed by [CURRENT_BASELINE](CURRENT_BASELINE.md) and owning plans. Keep source/checkpoint/codec/numerics/hardware/context/batch/workload/resource/power comparable; separate cold/compile/warm, TTFT/ITL/tails, throughput/goodput and memory/energy; include all offered/refused/failed/cancelled/incomplete work and actual drain. Missing counters are unknown. Packaged launch, reload and protocol results are not parity.

Correct reusable GEMM/GDN/attention/norm/state/page/layout/transfer/capture/cache/admission/completion primitives survive a losing model-specific A/B. Remove the losing selector/temporary runner/wiring when appropriate. Deleting a correct reusable primitive needs a real correctness/safety/contract or strict-supersession reason. Public CUDA graph serving stayed Native by measured choice; its graph/cache substrate remains reusable. Historical FA2, page gather/scatter/tail-zero, ring, WMMA, RMS, key reduction, BF16 strategy and derived-state trials retain exact old outcomes and should not be replayed without a materially changed question.

## Plan ownership concordance

Queue ownership is current [plans/TODO.md](../plans/TODO.md). The source-marker appendix below preserves every literal open/active/blocked checkbox under each owning `## Uncommitted`; the counts are a dated navigation snapshot, not new assignments or a statement that each old checkbox is still a current blocker.

| Plan / status | Owning TODO and design/spec anchors | Main open scope |
| --- | --- | --- |
| programmable-service — Active P1, @pvl | [TODO](../plans/programmable-service/TODO.md#uncommitted), [README](../plans/programmable-service/README.md), [API](../plans/programmable-service/API_AND_PROTOCOLS.md), [phases](../plans/programmable-service/IMPLEMENTATION_PHASES.md), [composition](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md) | Remaining M1/M2 parity and UI consumers; C/K/E/S/X; independent backend/resource lanes |
| serving-and-speculation — Active P1, @pvl | [TODO](../plans/serving-and-speculation/TODO.md#uncommitted), [public API](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md), [batching/paged state](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md), [campaign](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md), [fused batching](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md) | Elastic admission/fairness/direct paging; actual model/media expansions; correctness/matched serving; speculation/context full-state semantics |
| numerics-and-context — Active P1, @pvl | [TODO](../plans/numerics-and-context/TODO.md#uncommitted), [correctness policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md), [correctness-first plan](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md) | Independent full-logit/all-domain/active-context/source-profile/backend cells; missing original 2B/CUDA reference material; captured/runtime separation |
| memory-and-streaming — Active P1, @pvl | [TODO](../plans/memory-and-streaming/TODO.md#uncommitted), [README](../plans/memory-and-streaming/README.md), [elastic/tiered design](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md), [virtual tensor/SSD contract](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md) | Dynamic original-ledger allocation/credit/paging/trim; remaining identity consumers, source/SSD/async IO and complete-domain COW/prefix qualification |
| cpu-gpu-optimization — Active P1, @pvl | [TODO](../plans/cpu-gpu-optimization/TODO.md#uncommitted), [next backend plan](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md), [parity](../plans/cpu-gpu-optimization/BACKEND_PARITY.md), [shared boundaries](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md), [container retirement](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md) | Real correctness then whole-request optimized parity; source-exact native regions, shared prepared bindings and retained reusable candidates |
| pipeline-composition — Active P1, @pvl | [TODO](../plans/pipeline-composition/TODO.md#uncommitted), [README](../plans/pipeline-composition/README.md), [regions/profiles](../plans/pipeline-composition/REGIONS_AND_PROFILES.md), [shared architecture](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md), [naming](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md), [reuse/profile policy](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md), [formats](../plans/pipeline-composition/FORMATS.md) | Real generic region/provider/interop consumers; family/core separation; resident cross-stage values/chains/fusion/capture, recursive authoring/profiles and qualification |
| cli-device-routing — Active P1, @pvl | [TODO](../plans/cli-device-routing/TODO.md#uncommitted), [README](../plans/cli-device-routing/README.md), [UX/lifecycle](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md), [TUI polish](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md) | Broader sources/CRUD/observations; ordinary source CPU capability; qualified local spill and explicit peer/NPU roles; historical Unit1 markers need reconciliation |
| model-execution — Active P2, @pvl | [TODO](../plans/model-execution/TODO.md#uncommitted), [README](../plans/model-execution/README.md), [populated HIP archive](../archive/2026-q4/plans/populated-hip-serving/TODO.md), [source/model semantics](MODEL_SEMANTICS_AND_COMPATIBILITY.md) | Independent CUDA/populated state/reference gaps; broader HIP/27B and family/context/concurrency cells; Gemma/sparse/media/codec execution |
| model-acquisition — Active P2, @pvl | [TODO](../plans/model-acquisition/TODO.md#uncommitted), [README](../plans/model-acquisition/README.md), [implementation spec](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md), [immutable sources](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md) | Additional discovery/providers/quant/filter/release and component UX; cloud/Xet/import/cleanup/filesystem profiles; exact provenance/source/license authorization |
| multimodal — Icebox | [TODO](../plans/multimodal/TODO.md#uncommitted), [V5.1 architecture](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md), [realtime/QoS](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md), research multimodal inventory | Source-real non-token/audio/TTS/image/video/decision tasks, rational clocks/commit/ACK/buffers/consent and MM-01–24 |
| distributed-execution — Icebox | [TODO](../plans/distributed-execution/TODO.md#uncommitted), [placement contract](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md), [peer/state transport](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md), [parallelism](DISTRIBUTED_PARALLELISM.md) | Explicit authenticated peers, independent compute/weight/live-state/cache placement, exact partition algebra, all-or-none admission and unknown-transfer fencing |
| platform-and-release — Icebox | [TODO](../plans/platform-and-release/TODO.md#uncommitted), [release gates](../plans/RELEASE_ACCEPTANCE_GATES.md), [security](SECURITY_AND_RELIABILITY.md), [publication checklist](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md) | Actual broader platform/linkage/installer/release matrices; provenance/license/fuzz/security/extension/cache invalidation; preserved physical owners |
| fabric-vnext — retained historical design, no Active queue line | [TODO](../plans/fabric-vnext/TODO.md#uncommitted--execution-hold), [README](../plans/fabric-vnext/README.md), [decisions](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md), [implementation](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md), [public library](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md), [prior art](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md) | Frozen resync/authorization and original intended architecture retained as history. Many implementation intents have landed in transition/later foundation. Do not restart the old resync/stop-before-coding workflow unless it is actually requested. |
| fabric-vnext-transition — Closed @pvl, source `8c43844` | [TODO](../plans/fabric-vnext-transition/TODO.md), [README](../plans/fabric-vnext-transition/README.md), [post-transition roadmap](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md) and full inventory | Empty owning Uncommitted at inspection. Closed bounded transition does not complete deferred model/backend/performance/media breadth. |

The `cli-ux` directory holds shared specifications owned through cli-device-routing/programming/serving as appropriate and has no separate TODO. `qwen-parity` holds CSV CLI/API frontier research seeds, not an independently checked execution plan or exhaustive parity proof. The model-execution archive stores completed populated-HIP history; archived unresolved-looking text is not another queue.

## Retained historical packs and original anchors

Each pack retains exact then-current scopes, failed/interrupted results, accepted narratives, inventories and Git history. Its old next-agent prompt is historical. The newer owning plan/source answers whether a marker remains open.

| Pack | Exact retained context |
| --- | --- |
| [29 Nov programmable stack](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md) | Entire 900-line main body and Appendices A–D: original mission/invariants, discovery/reload, F1/F2/F3, initial and operational MCP, performance/deferred contracts; Appendix B exact 39 post-UX11D commits plus `f9368ec1`; Appendix C stale-history corrections |
| [27 Nov OA7D](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md) | §§0–13 source/UX/serving, Appendix A engineering inventory, B dated unresolved markers, C complete reachable Git ledger, D every post-OA4B landing/plan delta and exact baseline, E prior OA4B main body, F interrupted OA7E recovery. OA7E subsequently accepted `1585b579`. |
| [27 Nov OA4B](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md) | Original async/public transport, semantic requests, Responses resources/background/poll/cancel; prior UX/default/error/lifecycle context |
| [26 Nov UX-P-M1](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md) | Original UX-P visual/interaction/default/error/live-performance decisions and preceding exact chronology |
| [26 Nov UX9B exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md) | UX1–9B and native/Web shared product ownership; whole source/control/listener/download/settings lifecycle |
| [25 Nov Phase1 exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md) | Complete 880 reachable commits at exit, exact 49-commit foundation delta, accepted detailed narratives, prior main body and bounded native/portable acceptance |
| [25 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md) | §3 original architecture, §6 full October-to-Nov chronology, §6.1 exact 24 Nov changes, §7 new foundation acceptance, §9 retained/rejected experiments, §12 original specification map; exhaustive inventory/open snapshot/Git/narrative appendices |
| [24 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md) | Source preparation through `17e2b717`, original region/source/physical design and earlier exact chronology |
| [24 Nov morning](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md) | Original mission/history, exact HIP/GDN/projection and CUDA/SSD/graph A/B outcomes and holds in §§3–15 |
| [23 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md) | §§5–8 features/errors/CUDA FA2/GDN and benchmark strategy; §§9–11 HIP/CUDA/SSD baselines; §§12–14 original full UX/OpenAI/backend designs; §15 exact delta; §16 then-open scopes |
| [22 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md), [21 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md) | Large original source/GPU/state/benchmark/evidence archives. Read the targeted experiment rather than promoting dated snapshot markers. |
| [20 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md), [18 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md) | GPU/capture/paging/streaming/27B and original ownership work |
| [15 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md), [14 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md) | Early complete implementation recovery and prior design chain |
| [28 Nov UX11D recovery](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md), [28 Nov prompt](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md) | Preserved older user work, untracked at this recovery entry; historical continuation, not replacement authority |
| [30 Nov main recovery](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md), [30 Nov next prompt](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md) | Current recovered transfer acceptance and exact next unit; authored independently by the coordinator |

Original October anchors that must survive:

- [Master v4.3 §§1–15](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md): mission, StateRoot correction to v3, region substitution, physical resource hierarchy, task/training seams, v4.1 minimum efficient region, v4.2 distributed placement and v4.3 router/local UX.
- [Integrated phase 0](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md), [implementation roadmap](../plans/IMPLEMENTATION_ROADMAP.md), [experiment program](../plans/EXPERIMENT_PROGRAM.md), [release gates](../plans/RELEASE_ACCEPTANCE_GATES.md), [requirements traceability](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md): original phase/experiment/user requirement identifiers remain coverage references, not a command to rerun completed phases.
- [10 Oct comparative research](prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md), [12 Oct critical review](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md), [final review](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md), [architecture authority reconciliation](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md), [license/provenance policy](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md): original alternatives, risks and legal reuse basis.
- [14 Oct multimodal v5](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md), [15 Oct v5.1](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md), [verified assemblies](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md), [realtime QoS](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md), [specialization/derived quant](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md), [virtual tensors/SSD](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md): actual geometry, clocks/effects, code/source/calibration identity and qualification remain precise.
- [15 Oct multimodal decisions/provenance](../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md), [acceptance roadmap](../plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md), [16 Oct Qwen basics](../plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md), [Gemma family contracts](../plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md), [GPU frontend roadmap](../plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md): research/candidate sources are distinct from normative contracts and implemented support.
- [20 Oct correctness-first plan](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md), [21 Oct regions/profile reuse](../plans/pipeline-composition/REGIONS_AND_PROFILES.md), [27 Oct benchmark campaign](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md): exact source/ref/state/measurement limits survive later architectural simplification.

## Conflicts, obsolete instructions and how to read markers

The exhaustive appendices deliberately preserve unresolved-looking source text without silently rewriting another owner's plan. Read each entry as a dated source claim with an owning link. Existing repeated or superseded items are not independently added work.

| Older statement / marker | Current interpretation |
| --- | --- |
| Full plan §2.4 says programmable implementation has not started | Later accepted F1/F2/F3 and committed programmable TODO supersede this stale paragraph; no new foundation restart |
| Historical ROCm-before-CUDA, old numerics “no subagents,” serial campaign order | Current AGENTS and 28 Nov parallel-lane decision govern; preserve exact original mathematics and campaign conditions, not obsolete orchestration |
| CPU/GPU TODO fresh 27B C1 and P3C assembled remainder | Fresh paired C1 2.25575/3.82090 and UX11D assembled closeout already recorded in full plan/baseline/current handoff; old checkboxes remain literal pending reconciliation |
| Full plan “X2 optimized closure unavailable” / queue ROCm environment-gated | Comparator was restored/GC-rooted and initial 0.8B/2B/27B C1/C8 pairs completed. No full parity follows. |
| cli-device-routing 48c00b22 assembled remainder | Subsequent GPU reuse/Foundation/adapter gates exist with exact source scopes. Do not invent a new gate debt from the old interrupted narrative; inspect applicable source evidence. |
| Old 4 GiB/finite-27B/ordinary-HIP-not-implemented and missing model-byte statements | Many later actual resident/streamed/ordinary implementations and source runs exist. Retain broader independent-reference/context/family gaps, not blanket obsolete absence claims. |
| Frozen Fabric vNext “resync then stop, future implementation authorization” | Historical original proposal and explicit-task conditions; transition and later shared foundation already implemented substantial intentions. This is not a fresh global stop instruction. |
| OA7D says recover OA7E | OA7E later accepted at `1585b579`. Natural/general-quality and future media remain separate. |
| OA6 BERT fixture or OA7 learned encoder/translation | Trained MiniLM/general media quality still unaccepted. Do not collapse bounded and general claims. |
| 29 Nov exact-next acquisition/resources/HTTP/M2 | Those increments landed through `e98a6637`; current next work comes from the 30 Nov main handoff and owning TODO |
| Old arbitrary-code, general checkpoint, policy, memory and GPU recovery wording | F2 records/checkpoint inspection/CPU no-submission reconciliation are bounded accepted subsets. Full PS-S/PS-E/PS-X, live dynamic policy and submitted GPU recovery remain separate. |
| Old offline/no-substitution/extra SDK-dependency approval | Current AGENTS permits routine declared trusted Nix/Cargo dependency acquisition; new model payload, exceptional SDK/privilege/recovery/deployment authority remains distinct |
| Checked dirty transfer section during recovery | A narrative/checkbox is not acceptance. The coordinator's inspected source/results and signed `196f5e05` in the new main handoff establish the recovered bounded unit; broader TUI/handle/metadata/artifact work stays open. |

No whole old handoff is duplicated here. Its exact original body and thousands of old ledger/inventory lines remain in place. Appendix C extracts only the actual owning TODO `## Uncommitted` open/active/blocked bullets and their immediate continuation context, grouped by source heading; accepted top-level bullets and separate Committed/Test sections are excluded. A mixed `[~]` bullet may itself contain accepted progress and remaining qualification: its full context is preserved intentionally. These marker extracts are exhaustive for the stated scan, but **not semantically adjudicated as 462 distinct live defects**.

Appendix D includes non-template markers in current specifications/release documents. It excludes code examples in the plan rulebook, historical handoffs/prompts, the root queue's plan-summary duplication and archived completed history. Normal prose without checkboxes is preserved by the full document map and targeted design synthesis. Original deleted/renamed sources remain retrievable from Git; no retired path is silently treated as a live file.

Only this companion was authored by the history agent. No build, inference, acquisition, device action, commit, push, worktree or change to an owning plan was performed for its historical analysis. Reported execution counts below are the owning committed TODO's records, not newly executed tests; they count feature-matrix executions, not unique tests.

## Appendix A — complete current document inventory

Inventory retrieved from the existing checkout. Every current file under these five engineering/documentation roots is linked; source files are navigated through the owning specifications and main handoff rather than duplicated. File presence does not establish current support or authority. Dated comprehensive packs and NEXT_AGENT prompts are historical except the new current entry.

### .agents/docs — 71 files
- [.agents/docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)
- [.agents/docs/ASYNC_RESOURCE_COMMAND_IR.md](ASYNC_RESOURCE_COMMAND_IR.md)
- [.agents/docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md](COMPOSITION_AND_EXTENSION_CONTRACTS.md)
- [.agents/docs/COST_MODEL_AND_AUTOTUNING.md](COST_MODEL_AND_AUTOTUNING.md)
- [.agents/docs/CURRENT_BASELINE.md](CURRENT_BASELINE.md)
- [.agents/docs/CURRENT_HANDOFF.md](CURRENT_HANDOFF.md)
- [.agents/docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)
- [.agents/docs/DEVICE_KERNEL_AND_CODEGEN.md](DEVICE_KERNEL_AND_CODEGEN.md)
- [.agents/docs/DISTRIBUTED_PARALLELISM.md](DISTRIBUTED_PARALLELISM.md)
- [.agents/docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md)
- [.agents/docs/ENGINE_CORE_EXECUTION_AND_PROTOCOL.md](ENGINE_CORE_EXECUTION_AND_PROTOCOL.md)
- [.agents/docs/EXAMPLE_EXECUTION_TRACES.md](EXAMPLE_EXECUTION_TRACES.md)
- [.agents/docs/EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md)
- [.agents/docs/FORMATS_QUANTIZATION_AND_LOADING.md](FORMATS_QUANTIZATION_AND_LOADING.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
- [.agents/docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)
- [.agents/docs/HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md)
- [.agents/docs/INVARIANTS_AND_FAILURE_SEMANTICS.md](INVARIANTS_AND_FAILURE_SEMANTICS.md)
- [.agents/docs/JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md)
- [.agents/docs/LINUX_DEV_NODE_SELECTORS_2026-10-25.md](LINUX_DEV_NODE_SELECTORS_2026-10-25.md)
- [.agents/docs/MEMORY_RESIDENCY_AND_IO.md](MEMORY_RESIDENCY_AND_IO.md)
- [.agents/docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md)
- [.agents/docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md)
- [.agents/docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md](MODEL_SEMANTICS_AND_COMPATIBILITY.md)
- [.agents/docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)
- [.agents/docs/NEXT_AGENT_2026-11-26_UX9C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md)
- [.agents/docs/NEXT_AGENT_2026-11-26_UX_P4B.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md)
- [.agents/docs/NEXT_AGENT_2026-11-27_OA4C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md)
- [.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md)
- [.agents/docs/NEXT_AGENT_2026-11-28_UX11D.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md)
- [.agents/docs/NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md](NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md)
- [.agents/docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md)
- [.agents/docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md](NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [.agents/docs/OPERATOR_AND_FUSION_CATALOG.md](OPERATOR_AND_FUSION_CATALOG.md)
- [.agents/docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md](PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [.agents/docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [.agents/docs/RUNTIME_SERVING_AND_UX.md](RUNTIME_SERVING_AND_UX.md)
- [.agents/docs/RUST_WORKSPACE_AND_ENGINEERING.md](RUST_WORKSPACE_AND_ENGINEERING.md)
- [.agents/docs/SCHEDULER_BATCHING_AND_SPECULATION.md](SCHEDULER_BATCHING_AND_SPECULATION.md)
- [.agents/docs/SECURITY_AND_RELIABILITY.md](SECURITY_AND_RELIABILITY.md)
- [.agents/docs/SEMANTIC_IR_AND_COMPILER.md](SEMANTIC_IR_AND_COMPILER.md)
- [.agents/docs/STATE_CACHE_AND_TRANSACTIONS.md](STATE_CACHE_AND_TRANSACTIONS.md)
- [.agents/docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md)
- [.agents/docs/TERMINOLOGY.md](TERMINOLOGY.md)
- [.agents/docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md)
- [.agents/docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md)
- [.agents/docs/UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md)
- [.agents/docs/VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md)
- [.agents/docs/VISION_SCOPE_AND_PRINCIPLES.md](VISION_SCOPE_AND_PRINCIPLES.md)
- [.agents/docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md)

### .agents/plans — 77 files
- [.agents/plans/CURRENT_STATUS_AND_TRACKING.md](../plans/CURRENT_STATUS_AND_TRACKING.md)
- [.agents/plans/EXPERIMENT_PROGRAM.md](../plans/EXPERIMENT_PROGRAM.md)
- [.agents/plans/FULL_IMPLEMENTATION_PLAN.md](../plans/FULL_IMPLEMENTATION_PLAN.md)
- [.agents/plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)
- [.agents/plans/IMPLEMENTATION_ROADMAP.md](../plans/IMPLEMENTATION_ROADMAP.md)
- [.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)
- [.agents/plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)
- [.agents/plans/README.md](../plans/README.md)
- [.agents/plans/RELEASE_ACCEPTANCE_GATES.md](../plans/RELEASE_ACCEPTANCE_GATES.md)
- [.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)
- [.agents/plans/TODO.md](../plans/TODO.md)
- [.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)
- [.agents/plans/cli-device-routing/README.md](../plans/cli-device-routing/README.md)
- [.agents/plans/cli-device-routing/TODO.md](../plans/cli-device-routing/TODO.md)
- [.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)
- [.agents/plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)
- [.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)
- [.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md](../plans/cpu-gpu-optimization/BACKEND_PARITY.md)
- [.agents/plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
- [.agents/plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)
- [.agents/plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)
- [.agents/plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md](../plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md)
- [.agents/plans/cpu-gpu-optimization/TODO.md](../plans/cpu-gpu-optimization/TODO.md)
- [.agents/plans/distributed-execution/TODO.md](../plans/distributed-execution/TODO.md)
- [.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)
- [.agents/plans/fabric-vnext/HANDOFF.md](../plans/fabric-vnext/HANDOFF.md)
- [.agents/plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)
- [.agents/plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
- [.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)
- [.agents/plans/fabric-vnext/README.md](../plans/fabric-vnext/README.md)
- [.agents/plans/fabric-vnext/TODO.md](../plans/fabric-vnext/TODO.md)
- [.agents/plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md)
- [.agents/plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md](../plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md)
- [.agents/plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md)
- [.agents/plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md)
- [.agents/plans/fabric-vnext-transition/HANDOFF.md](../plans/fabric-vnext-transition/HANDOFF.md)
- [.agents/plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md](../plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md)
- [.agents/plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md](../plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md)
- [.agents/plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md](../plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md)
- [.agents/plans/fabric-vnext-transition/README.md](../plans/fabric-vnext-transition/README.md)
- [.agents/plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)
- [.agents/plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md](../plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md)
- [.agents/plans/fabric-vnext-transition/TODO.md](../plans/fabric-vnext-transition/TODO.md)
- [.agents/plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
- [.agents/plans/memory-and-streaming/README.md](../plans/memory-and-streaming/README.md)
- [.agents/plans/memory-and-streaming/TODO.md](../plans/memory-and-streaming/TODO.md)
- [.agents/plans/model-acquisition/README.md](../plans/model-acquisition/README.md)
- [.agents/plans/model-acquisition/TODO.md](../plans/model-acquisition/TODO.md)
- [.agents/plans/model-execution/README.md](../plans/model-execution/README.md)
- [.agents/plans/model-execution/TODO.md](../plans/model-execution/TODO.md)
- [.agents/archive/2026-q4/plans/populated-hip-serving/TODO.md](../archive/2026-q4/plans/populated-hip-serving/TODO.md)
- [.agents/plans/multimodal/TODO.md](../plans/multimodal/TODO.md)
- [.agents/plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)
- [.agents/plans/numerics-and-context/CORRECTNESS_POLICY.md](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
- [.agents/plans/numerics-and-context/TODO.md](../plans/numerics-and-context/TODO.md)
- [.agents/plans/pipeline-composition/FORMATS.md](../plans/pipeline-composition/FORMATS.md)
- [.agents/plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)
- [.agents/plans/pipeline-composition/README.md](../plans/pipeline-composition/README.md)
- [.agents/plans/pipeline-composition/REGIONS_AND_PROFILES.md](../plans/pipeline-composition/REGIONS_AND_PROFILES.md)
- [.agents/plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md)
- [.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md)
- [.agents/plans/pipeline-composition/TODO.md](../plans/pipeline-composition/TODO.md)
- [.agents/plans/platform-and-release/TODO.md](../plans/platform-and-release/TODO.md)
- [.agents/plans/programmable-service/API_AND_PROTOCOLS.md](../plans/programmable-service/API_AND_PROTOCOLS.md)
- [.agents/plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
- [.agents/plans/programmable-service/IMPLEMENTATION_PHASES.md](../plans/programmable-service/IMPLEMENTATION_PHASES.md)
- [.agents/plans/programmable-service/README.md](../plans/programmable-service/README.md)
- [.agents/plans/programmable-service/README_PROPOSAL.md](../plans/programmable-service/README_PROPOSAL.md)
- [.agents/plans/programmable-service/TODO.md](../plans/programmable-service/TODO.md)
- [.agents/plans/qwen-parity/API_ROUTE_FRONTIER.csv](../plans/qwen-parity/API_ROUTE_FRONTIER.csv)
- [.agents/plans/qwen-parity/CLI_OPTION_FRONTIER.csv](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv)
- [.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)
- [.agents/plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md)
- [.agents/plans/serving-and-speculation/FUSED_GPU_BATCHING.md](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)
- [.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md)
- [.agents/plans/serving-and-speculation/README.md](../plans/serving-and-speculation/README.md)
- [.agents/plans/serving-and-speculation/TODO.md](../plans/serving-and-speculation/TODO.md)

### .agents/prior-art — 12 files
- [.agents/docs/prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md](prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md)
- [.agents/archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)
- [.agents/archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md)
- [.agents/docs/prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md](prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md)
- [.agents/plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md](../plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md)
- [.agents/archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md)
- [.agents/plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md](../plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md)
- [.agents/docs/prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md](prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md)
- [.agents/docs/prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md)
- [.agents/docs/prior-art/RESEARCH_SOURCE_ATLAS.md](prior-art/RESEARCH_SOURCE_ATLAS.md)
- [.agents/plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md](../plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md)
- [.agents/plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md](../plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md)

### .agents/research — 24 files
- [.agents/plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md](../plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md)
- [.agents/plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md](../plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md)
- [.agents/plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md](../plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md)
- [.agents/plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md](../plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md)
- [.agents/plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md](../plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md)
- [.agents/plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md](../plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md)
- [.agents/plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md](../plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md)
- [.agents/plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md](../plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md)
- [.agents/plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md](../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md)
- [.agents/plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md](../plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md)
- [.agents/plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md](../plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md)
- [.agents/plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md](../plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md)
- [.agents/research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md](../research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md)
- [.agents/docs/prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md](prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md)
- [.agents/plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md](../plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md)
- [.agents/docs/prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md](prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md)
- [.agents/plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md](../plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md](../plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md](../plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md](../plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md](../plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md](../plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md](../plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md)
- [.agents/plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md](../plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md)

### docs — 12 files
- [docs/CLI.md](../../docs/CLI.md)
- [docs/DEVELOPMENT.md](../../docs/DEVELOPMENT.md)
- [docs/ENGINEERING_SPECIFICATION.md](../../docs/ENGINEERING_SPECIFICATION.md)
- [docs/OPENAI.md](../../docs/OPENAI.md)
- [docs/PUBLICATION_AND_REVIEW_CHECKLIST.md](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md)
- [docs/README.md](../../docs/README.md)
- [docs/REFERENCES.md](../../docs/REFERENCES.md)
- [docs/WHITEPAPER.md](../../docs/WHITEPAPER.md)
- [docs/architecture-overview.svg](../../docs/architecture-overview.svg)
- [docs/screenshots/README.md](../../docs/screenshots/README.md)
- [docs/screenshots/cli.png](../../docs/screenshots/cli.png)
- [docs/screenshots/web.png](../../docs/screenshots/web.png)

## Appendix B — exact post-29-Nov-handoff accepted-source chronology

Actual Git history after implementation `f9368ec1be366cc2453eeadacb6e0005a84786a4` through `e98a66370914edc804ecc3bb840554f5d9173a7e`, in ancestry order. Git UTC dates can precede local 30 Nov labels in the original task notes. Inclusion is a source-history statement, not new qualification. Exact prior 39-commit history is retained in the [29 Nov Appendix B](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md#appendix-b--exact-complete-post-ux11d-accepted-commit-ledger). [OA7D Appendix C](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md#appendix-c--complete-implementation-and-decision-ledger) retains all 939 reachable commits through that checkpoint; the 22-entry bridge below supplies every intervening commit through UX11D `683ac065`.

| Full SHA / UTC commit date | Actual subject | Recorded assembled pass/fail/ignored | Significant contract and original owner |
| --- | --- | --- | --- |
| `c86e2f2e6db0fc63e5ece1b1d230a611b6708576`<br>2026-11-29T01:59:30Z | docs: preserve programmable stack recovery and full handoff | Documentation only | Preserved complete recovery, historical map and next prompt; no added inference capability. [Original record](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md) |
| `bb28abdc34726550811364410aea115826c16e10`<br>2026-11-29T03:15:26Z | feat(mcp): project explicit native acquisition | 2845/0/123; 340 suites | Explicit preview/pull, independent grants/consent/pins, original AcquiredSource/cache/publication and exact cooperative cancellation. [Original record](../plans/programmable-service/TODO.md#committed) |
| `06ca3c165710f57bede4d9c19cf58ee5b5c5a8b8`<br>2026-11-29T03:43:47Z | feat(mcp): expose authorized native resource views | 2851/0/123; 340 suites | Canonical Service-bound native resource/template reads with grants, redaction, bounded pages and exact retained operation links. [Original record](../plans/programmable-service/TODO.md#committed) |
| `f08e91480a97deae2eda7213c70753bedd4ea013`<br>2026-11-29T04:13:46Z | feat(mcp): project bounded native control notifications | 2863/0/123; 340 suites | Current-core bounded original-ring notifications, independent cursors/gaps and joined listener lifetime; no complete-resource-change claim. [Original record](../plans/programmable-service/TODO.md#committed) |
| `dacefedc12b54bc6061b1d577de341d0edf9c9e2`<br>2026-11-29T04:55:59Z | feat(mcp): host authenticated loopback HTTP | 2875/0/123; 344 suites | Explicit bearer private loopback MCP HTTP, numeric Host/Origin refusal, globally bounded IO/SDK ownership; public OAuth/TLS deferred. [Original record](../plans/programmable-service/TODO.md#committed) |
| `e0383178ed22e20d95ce160638ce33342581e1c3`<br>2026-11-29T05:46:42Z | feat(native): add authenticated local control attachment | 2925/0/123; 349 suites | Authenticated Unix control endpoint, no-follow/peer/lock identity, safe stale recovery and portable metadata separated from execution. [Original record](../plans/programmable-service/TODO.md#committed) |
| `e9f42a0817130710aaa0db6ffd23849771e4f62e`<br>2026-11-29T06:30:42Z | feat(native): stream bounded control observations | 2941/0/123; 349 suites | Original-ring native SSE with explicit cursor/gaps, 64 KiB frames, heartbeats, cancelled-read continuity and joined host ownership. [Original record](../plans/programmable-service/TODO.md#committed) |
| `5ed41ae4e4dde0fc221794b769df2ca1743787cb`<br>2026-11-29T10:50:47Z | feat(control): attach typed SDK and MCP clients | 2955/0/123; 353 suites | Typed direct/attached ControlClient and MCP, pinned grant context, schema-directed exact integers and explicit unlike-feature refusals. [Original record](../plans/programmable-service/TODO.md#committed) |
| `81dbbce052c9e703b117c1ef589aa92a4c1ed670`<br>2026-11-29T11:28:59Z | feat(cli): add headless service and MCP process modes | 2967/0/123; 363 suites | Foreground daemon/MCP process modes; bind before Service, lock retained through cleanup, no fallback for live/auth/version/busy uncertainty. [Original record](../plans/programmable-service/TODO.md#committed) |
| `5f17ca79b83a94313861cdefba508a1c30b9e976`<br>2026-11-29T12:10:22Z | feat(native): stream foreground runs over original receipts | 2979/0/124; 363 suites | Original foreground receipt SSE, exact acceptance/final usage, bounded output/backpressure, cancellation on owner loss; real Qwen 0.8B parity. [Original record](../plans/programmable-service/TODO.md#committed) |
| `e56d933333ef9951ace126600ba7689c916390de`<br>2026-11-29T12:53:39Z | feat(web): attach existing UI to native control hosts | 2988/0/125; 369 suites | Explicit attached Web, original auth/action slot, safe runtime snapshot/settings/invoke/unload and observer-only management retirement. [Original record](../plans/programmable-service/TODO.md#committed) |
| `29653f964f872e9cc196767720db16a150743eb8`<br>2026-11-29T13:31:51Z | feat(native): load configured routes for attached Web | 3007/0/126; 369 suites | Host-fixed configured/cached load and load-and-run through original planning/cache/admission; grant checks before side effects and exact returned registration. [Original record](../plans/programmable-service/TODO.md#committed) |
| `4f21c195dd0fe359f0efa98e567b5b64e0ffc040`<br>2026-11-29T14:15:23Z | feat(native): expose host cache and device inventories | 3014/0/126; 369 suites | Portable bounded host cache/device inventory, exact digest paging/load, cold invalidations; no client roots or inferred admission. [Original record](../plans/programmable-service/TODO.md#committed) |
| `0aa8dd894856db20036a90729f5ea02c14eaeb6d`<br>2026-11-29T15:24:19Z | feat(web): expose native cache maintenance | 3022/0/126; 369 suites | Original cache inspect/verify/alias/reclaim with exact digest/reference checks, explicit confirm, partial-work facts and retained reconnect ownership. [Original record](../plans/programmable-service/TODO.md#committed) |
| `571eda1d94ad91b1b4c640f3018a1c738ed0933c`<br>2026-11-29T16:06:52Z | feat(web): expose host source discovery | 3034/0/126; 369 suites | Fixed-host source/catalog inventory and exact local/curated/online browse intent, payload holds/private filtering; metadata does not acquire. [Original record](../plans/programmable-service/TODO.md#committed) |
| `261dc4fa3129bc5cf080dfa84723f7493f9f4053`<br>2026-11-29T16:30:19Z | feat(web): manage attached discovery sources | 3036/0/126; 369 suites | Staged attached source read/replace with exact observed bytes, hidden-root restoration and refusal of new local roots/provider conversion. [Original record](../plans/programmable-service/TODO.md#committed) |
| `d989e01ed07845796be397d78f4b36265de3bf47`<br>2026-11-29T17:14:49Z | feat(web): inspect attached repository files | 3041/0/126; 369 suites | Original repository pin/tree/file metadata, 4096-file/256 KiB whole-result bounds, exact byte strings and retained metadata-only operations. [Original record](../plans/programmable-service/TODO.md#committed) |
| `1366b42dd70dd5ba277c8184516a09de8cb34e28`<br>2026-11-29T17:57:44Z | feat(web): expose attached partial checkpoint inventory | 3051/0/126; 369 suites | Portable cold partial pages, duplicate positions, independent cursors and safe partial-only errors; checkpoint keys grant no live transfer authority. [Original record](../plans/programmable-service/TODO.md#committed) |
| `7b20a0830fec4a1034d9f97474ea1c48216ad4c9`<br>2026-11-29T18:50:20Z | feat(web): manage attached configuration profiles | 3066/0/126; 369 suites | Trusted named profile namespace, original Settings lifecycle/exact observations, protected host/default, inactive editor and rendered browser checks; activation remains validation. [Original record](../plans/programmable-service/TODO.md#committed) |
| `18ded29ed39e9c76ab1215d8a7292aafd66ff09c`<br>2026-11-29T19:46:49Z | feat(web): control attached native listeners | 3078/0/126; 369 suites | Portable listener inspection/start/stop, exact model and complete ListenerReference, explicit numeric loopback and foreign-host survival; actual learned/Firefox lifecycle. [Original record](../plans/programmable-service/TODO.md#committed) |
| `e98a66370914edc804ecc3bb840554f5d9173a7e`<br>2026-11-29T20:38:26Z | feat(web): acquire explicit sources through attached native host | 3086/0/126; 369 suites | Attached explicit acquisition with original grants/consent/immutable selections/cache identity/payload holds and controlled LICENSE publication; minimal client/Firefox verified. [Original record](../plans/programmable-service/TODO.md#committed) |

`f9368ec1` itself records 2840/0/123 across 339 suites and the actual cached Qwen CPU 51.69 s lifecycle, following `b262daba` initial MCP 2824/0/123. Those exact distinctions are preserved in the 29 Nov handoff. Transfer recovery results remain in the 30 Nov main handoff and the separate continuation addendum below; they are deliberately absent from this pre-recovery 21-entry table.


### Earlier bridge — every post-OA7D commit through UX11D

The preserved [28 Nov recovery Appendix A/B](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md#appendix-a--complete-committed-post-oa-7d-landing-narratives) holds the original post-OA7D accepted narratives and document deltas through the initial native package implementation. Its interrupted package hold is superseded by later qualified closeout `683ac065`, recorded in the [29 Nov main body](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md#5-historical-implementation-beginning-through-ux-11d) and current owning plans. The exact Git bridge also retains `3bab5e48` (qualification/recurrent-cost localization), `780985a4` (separate scheduling proposal), and both Nix source/cache repairs; the old 28 Nov pack does not contain those later commits. Commit subjects below are historical source facts, not independent execution acceptance.

| Full SHA / UTC commit date | Actual subject |
| --- | --- |
| `1585b5790634cd1276d7796c7aef0bba8f2c900a`<br>2026-11-27T10:23:41Z | feat(audio): qualify native speech-to-English translation |
| `4735621b9a567f932e087961af6f6be79d9f185e`<br>2026-11-27T13:19:33Z | feat(serving): add bounded native text realtime sessions |
| `3ce1d39b6befad95190ac56c9346d5a9f067f336`<br>2026-11-27T13:40:28Z | fix(serving): close out qualified OpenAI compatibility surface |
| `02b4fbb21262cf599df7c6fb774b759c5c377081`<br>2026-11-27T14:57:38Z | feat(bench): qualify ordinary Responses serving and close Phase 2 |
| `50f6e276395850ea66c93b3624e86d08217d96d4`<br>2026-11-27T15:21:36Z | feat(serving): resolve native cohort and exact ROCm envelope at preparation |
| `b4c52d4cc5242fe40f49b610b86ebfe92259a663`<br>2026-11-27T15:31:15Z | docs(ROCm): record physical public-path readiness and remaining baseline blocker |
| `56e0aed3c2ed30d036657fa1089f56f5c81aead5`<br>2026-11-27T16:35:50Z | docs(ROCm): accept restored pinned vLLM provider on X2 |
| `f79dce288abdd1c41bf788f54d8947317f02acc6`<br>2026-11-28T00:05:19Z | feat(hip): keep native greedy feedback in the resident source flight |
| `c0440c1502f9aaf1a4821770942f63f64acaf639`<br>2026-11-28T00:13:57Z | fix(bench): honor configured graceful provider shutdown interval |
| `4f148feda12c5e53b7b7ad8f5c9eeb5e68224bb2`<br>2026-11-28T00:15:36Z | style(hip): keep greedy width selection lint-clean |
| `5990d9aa92e9015da75f2cee7fa512644ee84f38`<br>2026-11-28T00:19:05Z | docs(ROCm): record compact feedback qualification and first paired baseline |
| `54b2c910f468acc63a8298e330ce194812e30e43`<br>2026-11-28T00:26:34Z | perf(hip): compose source-exact RMS rows and flattened recurrent gates |
| `72de2442df59f414adb51c49bb3e9330e035b769`<br>2026-11-28T00:48:35Z | docs(ROCm): qualify native row regions and refresh paired baseline |
| `f2d96eeb76c35d62fe792068ba802dea8ecb0793`<br>2026-11-28T01:23:06Z | feat(ux): focus search explicitly and expose observed model task progress |
| `6986470e46c1cc5d0ac4601dc9163cf041d73e7b`<br>2026-11-28T01:25:22Z | docs(ux): require durable mode-aware operational logging |
| `d2a96f457a266fd54d7bf474dfb089859871493c`<br>2026-11-28T02:08:01Z | feat(ux): persist operational logs and preserve typed action failures |
| `ac35fb14b8dcc059deeede24cecba8712decf9da`<br>2026-11-28T02:40:13Z | feat(ux): qualify source routes and wire native GPU package runtime |
| `3bab5e48576c171fe7df7f8b622e79f00fb6a228`<br>2026-11-28T03:17:02Z | docs(qualification): revalidate UX-11D and localize ROCm recurrent costs |
| `780985a46735a717cbbd820fb3d9d923d94f07b5`<br>2026-11-28T03:17:25Z | docs: separate concurrent scheduling proposal from qualification checkpoint |
| `28573dc0a9dec2d8c62e87466919217d3d23a786`<br>2026-11-28T03:31:18Z | fix(nix): preserve patched dependencies in Crane cache builds |
| `3ec574ab3eccd2828ed7f8757701b97d4b74f97b`<br>2026-11-28T03:39:06Z | fix(nix): retain complete declared package source trees |
| `683ac06507bbdfeccf18660e0328b7368dd8d773`<br>2026-11-28T04:03:54Z | docs(qualification): close UX-11D and authorize normal dependency realization |

This chain accounts for **all 1,022 reachable commits through `e98a6637`**: 939 in the OA7D ledger + 22 above + 39 in the 29 Nov post-UX11D ledger + operational MCP `f9368ec1` + 21 in this appendix's later table. The first reachable source remains `be954248`; the later transfer recovery is a separate coordinator-owned acceptance and source boundary.

### Recovered transfer continuation — 30 Nov

The coordinator accepted the recovered bounded native-download control unit at signed `196f5e05e3cdc70608b29108f75a0092e19d9105`, after inspecting source, failed/interrupted scopes and actual results. This continuation follows the 1,022-commit pre-recovery history above; it is not folded into the historical marker/inventory snapshot. [Current main handoff §0](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md#0-recovery-outcome-exact-scope-and-evidence) and the [owning committed checklist](../plans/programmable-service/TODO.md#committed) retain the complete acceptance and limits.

| Full SHA / UTC commit date | Actual subject | Coordinator-inspected scope |
| --- | --- | --- |
| `196f5e05e3cdc70608b29108f75a0092e19d9105`<br>2026-11-30T02:48:25Z | feat(web): control attached native downloads | Original live DownloadRef/View and default-denied observation/control through native SDK, attachment, MCP and attached Web; stale/terminal/service-instance refusals, independent grants, pause/range/reopen/receipt ownership, reconnect without replay and joined paused shutdown. Final assembled isolated gate 3094/0/126 across 369 Rust suites, 1196.193s; separate final typed-State acquisition/native/MCP download regression 6/0. |

The original process 14/15 failures and their two distinct fixes remain recorded: stale domain conflict becoming Web 503, then a fixture's duplicate startup-URL read. Recovered process coverage is 15/0; actual minimal-client Firefox flow is 1/0. The final typed-State classifier used a separately passed six-test rerun to close the source-timing gap after those earlier process/browser runs; unchanged lifetime/UI paths reuse applicable evidence. Controlled LICENSE acquisition is not a new model payload or GPU qualification. Broader TUI attachment/serialized UI attach-or-embed is next; future-action profiles, foreground handles, unlike-feature metadata and artifact transport remain open.

## Appendix C — exhaustive owning Uncommitted marker extracts

Literal open `[ ]`, active `[~]` and blocked `[!]` bullets under each immediate plan directory's `## Uncommitted`, with immediate continuation context. Source line labels are retrieval aids and may move; use the linked owning heading. The checkboxes below are quoted source statuses, rendered as bold labels rather than a second editable task list. Accepted top-level `[x]` entries, Committed sections, test-section duplicates and archives are not repeated. Historical contradictions remain visible; apply the correction table above and actual source.

| Owning plan | Literal markers |
| --- | --- |
| [cli-device-routing](../plans/cli-device-routing/TODO.md#uncommitted) | 41 |
| [cpu-gpu-optimization](../plans/cpu-gpu-optimization/TODO.md#uncommitted) | 51 |
| [distributed-execution](../plans/distributed-execution/TODO.md#uncommitted) | 12 |
| [fabric-vnext](../plans/fabric-vnext/TODO.md#uncommitted--execution-hold) | 35 |
| [fabric-vnext-transition](../plans/fabric-vnext-transition/TODO.md#uncommitted) | 0 |
| [memory-and-streaming](../plans/memory-and-streaming/TODO.md#uncommitted) | 30 |
| [model-acquisition](../plans/model-acquisition/TODO.md#uncommitted) | 16 |
| [model-execution](../plans/model-execution/TODO.md#uncommitted) | 65 |
| [multimodal](../plans/multimodal/TODO.md#uncommitted) | 12 |
| [numerics-and-context](../plans/numerics-and-context/TODO.md#uncommitted) | 39 |
| [pipeline-composition](../plans/pipeline-composition/TODO.md#uncommitted) | 42 |
| [platform-and-release](../plans/platform-and-release/TODO.md#uncommitted) | 15 |
| [programmable-service](../plans/programmable-service/TODO.md#uncommitted) | 46 |
| [serving-and-speculation](../plans/serving-and-speculation/TODO.md#uncommitted) | 58 |

Total: **462** literal markers across **14** owning TODOs.

### C — cli-device-routing

Source: [.agents/plans/cli-device-routing/TODO.md](../plans/cli-device-routing/TODO.md#uncommitted). 41 literal markers.

Owning section: [Other deferred work](../plans/cli-device-routing/TODO.md#other-deferred-work).

- **Source [ ] · L603:** Assembled gate follow-up after 48c00b22: current run passed fmt,
  architecture, HIP/Vulkan/CUDA compile and default CLI compilation.
  Canceled during default strict Clippy after 545s of cold rebuilds to
  finish relevant focused checks. Full unchanged-source prior
  fda84c16 gate 2629/0/112 remains historical evidence, not a fresh
  gate pass. Resume remaining original gate, without reopening physical
  launch/PTY evidence unnecessarily. Logs target/l5-execution-picker-
  assembled.log and l5-execution-picker-final-focused.log.

- **Source [ ] · L611:** Ordinary original-source CPU execution remains a separate model/
  backend capability; do not label original Safetensors as GGUF or
  present an unsupported CPU fallback.

- **Source [ ] · L627:** Additional source adapters and polished native source CRUD forms;
  native currently uses the existing typed configuration editor for
  source changes. Web browses preconfigured local roots but does not
  grant new filesystem access. Keep existing local model execution
  admission and capability boundaries. See model-acquisition TODO.

- **Source [ ] · L633:** Optional deeper exact per-request/phase and individual layer
  observations; keep profiling explicit and capability-bound.

- **Source [ ] · L635:** Optional terminal background helper only with dependency/offline
  approval; conservative Auto fallback must remain truthful. No additional
  theme catalog or persistent layout store now.

- **Source [ ] · L639:** Broader catalog presets, conversation history, dedicated graph
  visualization and unsupported routes remain explicit future scope.
  Existing direct text/JSON structural inspection is accepted.

- **Source [ ] · L642:** Extend advanced direct provider forced interactive/JSONL presentation
  and aggregate component download control without changing independently
  published receipts; existing direct provider progress and legacy sequential
  component executor remain valid. No general concurrent download scheduler,
  persistent event history or automatic partial deletion introduced.


Owning section: [Reviewed source checkpoint — 24 Oct](../plans/cli-device-routing/TODO.md#reviewed-source-checkpoint--24-oct).

- **Source [~] · L652:** Shared pre-Client transactional admission: accepted `f4746c23` adopts
  the original envelope before HIP source Client/runtime bootstrap; actual
  Qwen refusal/retry passes without leaked reservation or fencing.
  9ae6dd1e/e06213a5 now share exact context-free CUDA PCI and original
  configured provider reservation before Client on ordinary/pinned Linux
  CUDA routes, actual identity adoption and original live downward clamp
  with unused cold credit released. Real Qwen HF peer refusal (no new
  observed compute owner)/retry, pinned live fit and retirement, HF C1,
  GGUF pipeline/selective unload and HIP V2 C1/C8 pass. Existing Vulkan
  diagnostic attachment compiles. Logical pre-admission is conservative;
  current free memory still observed on actor after bootstrap when
  necessary. cbd2c119/197c2e26 add original shared host-backing constraint,
  immutable scoped caps, latest visible cgroup-v2 hard constraint, shared
  cold fit and real HIP local VRAM/driver intersection (no host/GTT sum).
  Original host lifetime upper remains logical; check actual next cold
  allocations. a6548863 extends original preadmission to ordinary Linux HIP
  and guarded native HIP; guarded exact-adapter Vulkan intersects local VRAM
  total/current use before original registration. Equal declared physical
  roles return no inter-domain transfer; distinct domains explicitly refuse.
  3b5a520d/fc38db03/e1decff5 close bounded explicit named Linux Vulkan
  registry reuse and physical admission: actual peer refusal/raced/warm
  reuse, independent envelope retirement and portable healthy/unknown.
  14bbbd48/5d952364/5a7535e7 qualify actual coherent mapped Vulkan
  producer on the original range and charge. No implicit zero-copy from
  colocated placement. Non-Linux, general host-visible GPU backing
  aliasing and OS hard-memory guarantees remain open.
  Minimum shared foundation exit review in the full plan; shared CLI
  presentation (UX-1) now accepted above, preserving the original runtime/selector.


Owning section: [Review and authorization](../plans/cli-device-routing/TODO.md#review-and-authorization).

- **Source [ ] · L683:** Recheck live source, ownership and accepted model/backend evidence before
  implementation; preserve root README, other plans and active implementation.


Owning section: [Explicit source-form addition — 24 Oct](../plans/cli-device-routing/TODO.md#explicit-source-form-addition--24-oct).

- **Source [ ] · L688:** Accept local paths, catalog/model names, `hf:`, `gh:`, `http:` and `https:`
  through one shared source selector and the existing acquisition/cache identity
  contracts. Recognized source schemes take precedence over local YAML suffix
  classification; only a local `.yaml`/`.yml` selector implies a run document.

- **Source [ ] · L692:** Resolve already acquired immutable exact sources, reject ambiguous variants
  and preserve explicit acquisition guidance when absent. URI parsing/resolution
  is not inference qualification. Reuse provider parsing/source identity rather
  than a second downloader or format-specific run loop; dry-run stays read-only.

- **Source [ ] · L696:** Every new CLI semantic option has a typed v2 field. Unit1 implementation
  and tests precede ROOT guarded fresh-mtime merge; final assembled gate remains
  required. Future split/NPU/remote units retain separate qualification.


Owning section: [Proposed unit 1 — useful local run policy](../plans/cli-device-routing/TODO.md#proposed-unit-1--useful-local-run-policy).

- **Source [ ] · L706:** Normalize `run`, backend aliases and common task flags into one library
  request; preserve compatible existing invocations and actionable diagnostics.

- **Source [ ] · L708:** Extend the canonical pipeline document/compiler to proposed v2 with one
  model table, explicit model/pipeline entrypoint and typed run policy/task/
  diagnostics; do not introduce a separate config interpreter or runtime.

- **Source [ ] · L711:** Implement unambiguous positional model/config and explicit selectors;
  selector-free run loads only absolute-XDG/HOME `abird/zerogravity/config.yaml`.
  Missing/unreadable/invalid config fails without fallback or initialization.

- **Source [ ] · L714:** Implement CLI > selected config > built-in resolution with per-field
  provenance, origin-correct paths, whole-list replacement and explicit boolean/
  zero/empty semantics. Preserve alias equivalence and final constraint checks.

- **Source [ ] · L717:** Migrate model metadata to `--model-config`; cover every existing task,
  tokenizer, teacher-ID, prefill and audit option with typed config equivalents.

- **Source [ ] · L719:** Retain bounded strict YAML/graph validation; check the complete merged
  document before effects. Declared routes remain inert under run; graph and
  recursive execution still need their independently qualified implementation.

- **Source [ ] · L722:** Resolve exact local source and bounded task/model requirements through
  existing adapters; catalog/metadata status grants no executable capability.

- **Source [ ] · L724:** Add read-only inventory and stable physical identity resolution; derive
  actual vendor/backend support and deduplicate cross-backend aliases.

- **Source [ ] · L726:** Implement strict ordered allowlists, CPU-terminal semantics, local-only
  auto and all-neural-stage forced-backend checks before preparation.

- **Source [ ] · L728:** Implement current-memory observation with explicit provenance/age/unknown
  status, OS/cgroup constraints and host/UMA domain relationships. Do not reuse
  `max_memory` as free memory or mutate established operator ceilings.

- **Source [ ] · L731:** Resolve a safe default operator-ceiling/bootstrap policy once for a new
  process before context effects, so bare `run` needs no manual resource caps;
  preserve established domains and benchmark/serving controls.

- **Source [ ] · L734:** Integrate complete cold/prefill/decode/native/compiler/state/output costs
  with original ledger snapshots and authentic existing backing/reuse. Close or
  expose pre-admission context-bootstrap gaps; unknown costs cannot claim fit.

- **Source [ ] · L737:** Implement configurable headroom, all-GPU full-fit scan and qualified CPU
  fallback; explain missing split support when a model would otherwise spill.

- **Source [ ] · L739:** Revalidate and admit through original owners; bound safe startup replanning,
  preserve unknown-work fences and retain all submitted owners.

- **Source [ ] · L741:** Provide `devices list`, `--dry-run`, `--explain` and structured refusals
  without hidden execution/network/cache mutation during diagnostics.

- **Source [ ] · L743:** Validate the assembled unit on approved source/hardware/backend tuples;
  document actual supported tuples and unavailable current-resource probes.


Owning section: [Proposed unit 2 — local layer spill with real state](../plans/cli-device-routing/TODO.md#proposed-unit-2--local-layer-spill-with-real-state).

- **Source [ ] · L753:** Define source-specific indivisible groups and embedding/head/shared-weight/
  MTP ownership; produce one complete feasible placement before any preparation.

- **Source [ ] · L755:** Extend original arbiter with all-or-none multi-domain admission if needed;
  collapse aliases and UMA domains, preserve prepaid-envelope/sublease rules.

- **Source [ ] · L757:** Integrate original state shards, typed activations and actual event/reader
  transfers into the existing prepared physical plan and fair workers; join all
  Ready events before the original SessionAuthority publishes one logical root.

- **Source [ ] · L760:** Prove same-backend multi-GPU and GPU↔CPU compositions separately before
  enabling each; qualify mixed CUDA/ROCm/Vulkan only with its own evidence.

- **Source [ ] · L762:** Verify full-logit/complete-state following-token parity, cancellation,
  partial preparation, transfer failure, unknown work and complete retirement.

- **Source [ ] · L764:** Compare full CPU and each feasible single/split route with complete cold/
  warm request costs; show capacity enabling separately from speedup.


Owning section: [Proposed unit 3 — qualified roles and explicit peers](../plans/cli-device-routing/TODO.md#proposed-unit-3--qualified-roles-and-explicit-peers).

- **Source [ ] · L771:** Introduce semantic stage-role constraints without model-family CLI routing
  branches; preserve full-run forced-backend policy and common allowlist.

- **Source [ ] · L773:** Qualify actual trained draft/MTP source and recursive state semantics;
  distinguish native MTP depth from supported proposal length.

- **Source [ ] · L775:** Add an NPU provider only through existing region/state/lifetime boundaries;
  prove end-to-end benefit versus available GPU draft and no-speculation routes,
  including transfer/verification/rejection/shared-domain costs.

- **Source [ ] · L778:** Resolve explicitly enrolled peer aliases to authenticated identities and
  capability/topology epochs; standalone auto performs no remote discovery.

- **Source [ ] · L780:** Coordinate bounded all-or-none holds through original per-host ledgers;
  implement authenticated transfers and exact state shard publication/fencing.

- **Source [ ] · L782:** Qualify first two-host contiguous layer/local-state composition on approved
  sources/hosts; report directional network/copy/crypto/queue costs and loss.

- **Source [ ] · L784:** Keep remote inference APIs that hide region/state contracts outside native
  device routing; no SSH/shell or implicit artifact downloads for placement.


### C — cpu-gpu-optimization

Source: [.agents/plans/cpu-gpu-optimization/TODO.md](../plans/cpu-gpu-optimization/TODO.md#uncommitted). 51 literal markers.

Owning section: [P3A — fresh ordinary ROCm readiness review (27 Nov)](../plans/cpu-gpu-optimization/TODO.md#p3a--fresh-ordinary-rocm-readiness-review-27-nov).

- **Source [ ] · L66:** Fresh paired 27B C1. No historical ratio as acceptance.

- **Source [ ] · L67:** Complete assembled gate remainder. P3C gate 1785/0/97 across
  237 completed suites, 1200s timeout during serving-only rebuild;
  strict production lint and physical region qualification passed.
  Resume remaining checks; no repeated physical A/B required.

- **Source [ ] · L82:** Measure and close remaining native costs, including temporal/GDN
  and attention regions, ragged/stateful
  cohort work, paged/prefix reuse and sustained refill. Reuse existing
  shared primitives and original state owners; do not promote by
  compile-only or narrow timing. No separate GPU engine.


Owning section: [Expanded owner target — 30 Oct](../plans/cpu-gpu-optimization/TODO.md#expanded-owner-target--30-oct).

- **Source [ ] · L91:** After correctness: optimize CUDA `.8B`/`2B` on l5 and ROCm `.8B`/`2B`/`27B`
  on x2 across fitted active contexts and C1/C4/C8/C16/C32/C64. High concurrency
  belongs on sufficiently capable hardware; preserve actual active/queued widths.

- **Source [ ] · L94:** Beat the matched, pinned vLLM baseline in every required feasible run;
  diagnose losses, retain all samples and separate throughput/latency metrics.
  Prefer simple shared-layer fixes and measured hot-path changes. Finite source
  diagnostics and old timings are not current ordinary-serving performance.

- **Source [ ] · L98:** x2 compute/memory/storage use is authorized without routine requests;
  do not relax numerical/source/ownership contracts to obtain a timing win.


Owning section: [Current source and campaign boundary — 27 Oct](../plans/cpu-gpu-optimization/TODO.md#current-source-and-campaign-boundary--27-oct).

- **Source [ ] · L116:** Run current-source `.8B`/`2B` model, cached, fault, shutdown and fitted-context
  qualification plus final full gate. `.8B` native/reference inputs were recovered
  offline on 29 Oct and fresh phase-1 capture passes with the existing 8 GiB
  reference host profile. Ordinary cuBLAS initialization now refuses a private
  driver export-table call before model math; preserve allocator ownership.

- **Source [ ] · L121:** Run the one serial campaign specified in
  `../serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md`. Preserve the
  historical `2B` C16 loss and all cap/resource asymmetries; no new benchmark
  was executed in this checkpoint.


Owning section: [Current correctness-first order — 26 Oct](../plans/cpu-gpu-optimization/TODO.md#current-correctness-first-order--26-oct).

- **Source [~] · L128:** [Shared vLLM/llama.cpp correctness policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
  across all models; .8B initial/cached47–50, then genuine long contexts and
  CPU/CUDA/ROCm/Vulkan. All agents GPT-6.1 Sol xhigh. Earlier B4/C16/27B order
  below is historical; no new performance or27B capture before correctness.

- **Source [ ] · L132:** Preserve case5 FAIL101 and quarantine. Original default vLLM N1/B4 also
  has the same six QKVZ BF16 differences at frontier47 with identical inputs,
  input RMS and48 prior planes. Width-specific original agreement and model
  accuracy are distinct; no arithmetic substitution or failed-run relabel.


Owning section: [Current B4 takeover — 25–26 Oct](../plans/cpu-gpu-optimization/TODO.md#current-b4-takeover--2526-oct).

- **Source [ ] · L139:** Current B4 → fresh optimized matched C16 (.8B +2B) → x2 original27B,
  latest owner order; no C2. Base `d0fff261`, all246 signatures verified;
  README unchanged. All current lanes: GPT-6.1 Sol xhigh, owner override.
  Owned run.
  Final evidence index.


Owning section: [Current source checkpoint — 24 Oct](../plans/cpu-gpu-optimization/TODO.md#current-source-checkpoint--24-oct).

- **Source [~] · L326:** User extends both-model sequence to C16, thenC32 andC64; NO C2. Implement
  genuine populations and honest active8/B4 observations. Latest user direction:
  resume all parallel tracks now. The78 signed logical commits are complete;
  C16 correction, Qwen27B, Gemma4, Vulkan, HIP and shared queue have independent
  Pi lanes. ROOT coordinates builds/physical ownership and quiet timings.
  Default pending count unlimited, optional configured cap, actual HOST
  admission unchanged. C32/C64 follow queue acceptance. C16 correction and
  grouped controls run separately from product source; old drafts preserved.
  Audit/store latest and best verified matching historical C1/C4/C8 plus new
  bands, with source/profile and stock arm from SAMEattempt, no cherry-picking.
- Historical source20 first-use refusal remains failed:446→448 attempts after
  readiness. Source21 fixes the two observed state recipes and passes actual
  both-model API/HTTP/C1/C4/C8 with cold/whole compiler0; see Committed above.
  Preserve original failed20/source15 artifacts; no warmed substitution.

- **Source [~] · L340:** C16 both executed on frozen21. Clean2B: ZG78.7859tok/s,1.62466s;
  vLLM95.9974tok/s,1.33337s. Each16offers/16completed/128tokens/0errors,
  original semantic/source/owner closure healthy, actual active8/B4 and compiler0.
  Rate refusal is a measured performance loss, not numerical/cleanup failure.
  First.8B timing overlaps audit scan; one repeat105.7331vs96.6544tok/s has an
  extra sampler and remains diagnostic, not quiet/best evidence. No third rerun.
  Scope review.
Historical source13 checkpoint (superseded by source20 above): ROOT adopted models118 plus source-bound2B
cachedB4 as one guarded173path unit (172effective/46new), fresh mtimes and
README/lock preserved. Full1629/selected492 source equality verified MAIN/ISO/
donor; optimized joint CLI/N1/B4 release13 CLOSED0, both-family actual nonlaunch
admission CLOSED0. Current23 CLOSED1: original19 and genuine2B trajectory/export/
healthyretirement pass; first new2B cached-conv fault fails an unchanged compound
retention assertion without its actual snapshot, last2 faults unrun. Source-first
fixture diagnosis continues; original SAMEPRIOR comparison of the healthy
closed trajectory now passes all15transitions/30plain+observed calls,8112sections/
576unrounded sums/fullstate/fullV/natural bits. Source13 only; serving/benchmarks
stay held until fault qualification. Combined strict,20sharedCPU,
5ABI-source controls, format and authentic2B inventory/reopen pass; excluded
vendor-test Cargo refusals stay explicit. Source-derived provider upper
4,767,472,640B within4608MiB and HOST4,080,276,698B within4GiB; fullhead remains
resident and only cachedB4 is admitted for2B. Its actual successful trajectory
fits this finite admission and retires healthy; whole fault/math/serving/speed
qualification remains open. Diagnostic14 only prints actual fault snapshots,
retains all assertions and changes no production source. Source11/12 below
remains the last accepted measured checkpoint.

Earlier numerical checkpoint24Oct: fixture-only source8/412paths exported all15
genuine transitions/35events/1,648,529,280B, with healthy source/native retirement
and final host/device0. Original same-prior reference3 now PASS: all15transitions/
30plain+observed calls, fullstate/fullV/24sums/natural bits and all controls exact.
Loaded320roles unchanged; final source/engine/process/container/group/EOF closure
healthy. Explicit state-initialized compositional proof, not a separately generated
original public trajectory. Earlier adapter failures and cross-width N1 diagnostic
remain preserved. Fresh API8 PASS24offers192tokens/provider, wave16actualB4
flights/64rows; ragged N1. Separate event-driven HTTPv2 now PASS: all5 genuine
N1prefills, A→mixed cachedB4, completedA→replacementE/refilledB4,5publications/
20rows/36natural tokens exact against actual same-cap original stock outputs.
All original source/owners close; v1's metadata-only adapter failure preserved.
Finite A4+BCD/E8 correctness scope, not a timing or general cancellation grant.
Quiet C1/C4
CLOSED0: ZG66.7151/17.5611 versus vLLM37.3407/49.0326tok/s. All32offers256tokens,
four original owner/source closures exact; singlepass preliminary. C4 regresses,
C8 hard-held. Separate direct diagnostic4 CLOSED0:185compiler trips/1480spans,
all8offers64tokens/source/owner/clock closure exact. In its3.72236s wave,79first-use
trips consume3.10167–3.10218s parent union; NVRTC2.18533–2.18585s and module load
.84863–.84915s are nested. Later decode/second wave have0compiler spans. This is
instrumented attribution, not a fraction/updated result of the quiet benchmark.
Shared admitted exact-recipe readiness now passes14distinct CPU contracts and
intended all-target strict configurations; independent Sol review finds no
must-fix. ROOT merged52guarded paths with fresh mtimes into MAIN/ISO source9
(420selected/1583complete build files); rootREADME unchanged. Optimized joint
CLI/N1/B4 release9 CLOSED0. Its actual18-case physical batch CLOSED1:16 cases
refused before inference at the compiler ABI guard; two N1 matrices first passed
their301 standalone finite checks, then correctly refused installing a fresh
compiler policy on that already-used actor. All18 original owner/group/one-reap/
fullEOF closures healthy. Installed CubeCL deliberately sets
`CompiledKernel.io=None` for handwritten kernels (conservative access analysis),
while the private PinnedKernel factory already enforces physical ABI<=32. The
new policy conflated optional access metadata with the actual ABI. Reviewed
four-path successor10 now merged MAIN/ISO; nine contracts and intended full
integration strict pass. ROOT verified all1583build files MAIN/frozenWORK plus
420selected MAIN/ISO and unchanged rootREADME; optimized joint build88097 CLOSED0.
The unchanged301-case qualifier now has its own original-owned fresh process;
reviewed19-case adapter requires its success/closure before all18model scopes.
Preserve release9/failures. Actual19physics97239 CLOSED1: standalone301, both
whole numerical matrices and all4B4 scopes PASS;12N1faults stop at stale fixture
accounting after expected retained/fenced/no-publication outcomes. All19 original
owner/group/one-reap/fullEOF closures healthy. N1 deliberately admits4608MiB
provider even for.8B; actual512MiB backend adds to5GiB, rather than the old
provider-only expectation. Reviewed fixture-only successor11 derives exact sum
from actual healthy leases, checks bothDEVICEowners/classes plus originalHOST
source/backend owners before/after. One guarded file applied MAIN/ISO/WORK;
optimized affected N1build93562 CLOSED0, unchanged CLI10/B4/libraries reused
byte-exactly. Fresh19batch25323 CLOSED0: all19 source/state/fault/lifetime scopes
and original owners pass; all12 exact HOST/DEVICE fault ledgers emitted. API94011
CLOSED0:24offers192tokens/provider exact, original sources/owners close. Genuine
HTTP70470 CLOSED0:5N1prefills→mixedB4/refill,5offers36natural tokens exact;
same-cap actual stock reuse explicit, compiler attempts/keysource/PTX deltas0.
Quiet current11 C1/C4 unit24047 CLOSED0: ZG67.7996/101.984 versus
vLLM37.4208/49.023tok/s; C8 gate passed, unit39371 CLOSED0:100.46vs61.9783.
All48offers384tokens/source/sixoriginalowners exact, compilerattempt/keysource/
PTX delta0; actualC4/C8 each16B4flights64rows,C8peak8. Single-pass preliminary,
pinned0.31 eager/BF16 recipe, no full parity/confidence grant. Fullgate17 stops
only at owned fixture formatting; rustfmt-only source12 applied MAIN/ISO/WORK,
CLI11/production unchanged. Fullgate18session56242 CLOSED0:1756Rust/0failed/
89explicitignored/271suites/allscriptchecks; full1583MAIN/WORK and420selectedISO/
README unchanged after gate. Current.8B checkpoint accepted within its finite
source/profile/singlepass scope. No budget or
production change from fixture correction/formatting. Isolated2B source-bound
cachedB4 family specialization now active; N1prefill/partialfallback retained,
authentic2B RMS/projection/catalog/reference and exact fit required.
Original2B B4 discovery passes all8calls/all24boundaries/all42state domains.
Capture1's exact fullimage layout refusal64/48absent FApackets stays failed.
Reviewed capture-only catalog pins54discovery+twoactual late-reflected fullimages;
fresh capture2 CLOSED0, all selected arguments present/driverfail0/all8scopes/
fullV/natural4×8 plain-observed exact. ROOT verifies source320/632/fullpayload,
all64original package members and both original process/container/group/reap/
fullEOF closures. No image hash normalization. Expected-only original reference
and complete native metadata do not grant ZG math/fit/serving or N1→B4
continuation; the shared2B implementation and independent SAMEPRIOR proof remain
open. Original failed capture is unchanged.
No new physical/performance grant. Actual detached
backend384MiB HOST/512MiB DEVICE uses the original domains; model quotas remain
unchanged. Exact pooled RMS definitions replace duplicated source metadata;
anchored bounds fit, fresh live inventory remains required. Live same-actor
compiler counters and actual retained lease charges are exposed for qualification.
CLI6 measurements above are historical; current CLI10/11 results and fullgate18
are the accepted checkpoint. Run the next complete gate last on the assembled
2B/model contribution; gate16 covers preceding316 only.


Owning section: [Ordered adoption — 21 Oct](../plans/cpu-gpu-optimization/TODO.md#ordered-adoption--21-oct).

- **Source [ ] · L566:** Shared compiler lifetime/readiness: fix checked all-exit raw NVRTC cleanup,
  retain/fence uncertain destruction and partial module loads; establish actual
  context-lifetime host/device ownership before eager exact-recipe preparation.
  No global DryRun, dummy roots or unpriced cache. Existing model-local128MiB
  loader is host scratch, not a persistent CUDA context charge. Numeric ceilings/
  complete fit remain unresolved; Sol HIGH implements the contained foundation.
  Astra architecture.

- **Source [ ] · L573:** After current C8/refill and source113 qualification: shared prepared matrix/
  compact IO reuse, temporal work, optimized eligible GEMM/attention/GDN, pages/
  full-domain prefix/COW, admitted prefetch and graph replay. Preserve numerical
  profiles; source113 CPU-order dot is not TensorCore/BLAS parity. Family and new
  model gaps are queued in model-execution; no hardware eligibility by name.

Gemma44 diagnostic source now integrated MAIN/ISO343 after binder316 gate16.
Frozen MAIN314+44 actual x2 HIP matrix PASS7cases/55completed/52commits/all35/
fullV/all15KV, zero mismatches; fresh unknown0roots/full16GiB fence and original
source/process closures PASS. One1MiB synchronous source page remains a
correctness baseline. New source-neutral physical owner and simultaneous
prepared sets need their own actual checks; no Gemma serving/performance grant.
Current HIP actor still refuses a second live native set; bounded lifecycle
extension remains in the next shared native-consumer unit.
The Astra follow-up
selects nonzero, never-reused logical streams through every actor cache/IO/driver
lookup, immutable source-service Client views, explicit cold32GiBprovider/
64GiBdevice/32GiBhost with two12GiB quotas and conservative compiler retention.
These are provisional design ceilings; complete cost/actual fit is unproved.
The Astra residency/set-key follow-up
accepts a private key carrying logical set plus the FULL original KernelId,
bounded full-Eq actual-driver routing and immutable SingleCompat/Scoped modes.
Sol HIGH implements separately from single-source Qwen numerics. Gemma's next
parallel unit retains repeated projection weights, widens exact row launches,
skips optional diagnostics before readback construction and uses original private
feedback/publication. Exact source selection/complete cold peaks precede fixed
profile admission; old16GiB proof remains distinct. Tied head768MiB plus2MiB
scratch is design arithmetic only; PLE full table4480MiB is not needed to stop
repeated projection uploads. No measured speedup or new fit claim.

Latest accepted shared-head extraction:290selected source paths, real exact
issuer/member/expert-range binding; both models' complete physical/state/fault/
API checks PASS. Full isolated gate13 PASS1737Rust/0failed/88ignored/269suites/
allscriptchecks. Shared implementation owns operand/residency/native invocation;
family adapter owns roles/tie/SSA/publication. Timings below remain the earlier
storage/rings release2. Native14+core2 and opt-in Qwen full4 convolution-state
transport now accepted301selected paths:198core/86Qwen/549GPU/8nativeartifact
tests and strict complete-feature checks PASS. Required release both models'
complete physical/state/fault/API scopes plus forced-streamed2B faults PASS.
Full isolated gate14 LAST PASS1747Rust/0failed/88ignored/269suites/allscriptchecks;
source/rootREADME unchanged. Actual x2 native3 +affected HIP/Vulkan transport12
also PASS, scoped to four native kernels and BF16 transport. No Gemma/Qwen27B
inference or fresh performance grant.

Successor shared CPU arithmetic now reviewed/integrated302selected paths:
explicit original normal-domain exp profile closes authentic H48 cached producer
and all786432state words bitexact, preserving legacy negative control. Actual
full64 replay3 now passes two independent sessions, each one INITIAL token ID11
then one cached token ID353,
all1040records/240896000float words/fullV/all112domains/ALL4Conv frames bitexact;
source/owned closures and finalhost0 pass. Four qualification-example corrections
are integrated MAIN/ISO. Natural/long/GPU/native/serving/performance remain open.
Existing native301 qualification/timings stay scoped to their immutable sources.

Prepared recipe successor now reviewed/integrated314selected source paths.
Sol HIGH implements; Astra HIGH architecture-only review accepts/no must-fix.
Same record/ForwardPlan: shared topology/source semantics, genuine per-request
operation/provenance and original physical/state authority. Exact source cache40
retains4MiB/shape, conservatively160MiB; request record bound512KiB replaces4MiB.
Warm binding runs outside cacheMutex. Core201/Qwen87/GPU549/default+provider
strict PASS; original joint release and both models' complete real source/state/
fault/API scopes plus forced-streamed2B faults PASS. Fresh .8B C1/C4/C8:
ZG64.8742/63.5759/60.7789 vsstock37.9990/49.3562/62.3861tok/s
(+70.73%/+28.81%/−2.58%). All48offers384tokens exact/all6owner/source/group/
container/EOF closures healthy. Singlepass/no confidence claim; C8 superiority
still unmet. Source/site/native checks and wrapper allocations remain; no
zero-allocation claim. Full assembled gate15 LAST PASS1752Rust/0failed/89ignored/
269suites/allscriptchecks after the four qualifier example corrections;
314selected sourcepaths/rootREADME unchanged. Frozen release/timing retain
their original pre-qualifier snapshot, with unchanged CLI/library bytes.

Shared binder unit Sol8 now reviewed/integrated MAIN/ISO316:
existing ColdModel owns bounded40 immutable analyses; warm actual-call/operator/
producer checks run outside cacheMutex before scope/attempt. Original source/
member/SSA/role/head checks stay in cold analysis, downstream physical/state/
native authority remains late. Retained first-record witness +site metadata
guarded inside512KiB/entry, full20MiB+64KiB host inventory. GPU551/0failed/
54ignored/provider+default strict PASS. Original joint release and both models'
complete real source/state/fault/API scopes plus forced-streamed2B faults PASS.
Fresh .8B C1/C4/C8 ZG67.2018/63.8830/60.9713 vsstock37.6230/50.4311/61.6415
tok/s (+78.62%/+26.67%/−1.09%). All48offers384tokens exact; six original
source/owner/group/container/full-EOF closures healthy. Singlepass only; C8
superiority remains unmet. Final assembled isolated gate16 PASS1752Rust/0failed/
89ignored/269suites/allscriptchecks;316sourcepaths/rootREADME unchanged. Source
and performance claims remain scoped to this frozen release. B4 loaded/inventory
changes reconcile against this donor. Genuine batching precedes further N1
microtuning.

Previous timed frozen storage/rings release2:287 MAIN/ISO selected source paths;
strict6,193core+543GPU tests and standalone default/CUDA/HIP/Vulkan/all-provider
targets pass. Both actual301finite+40natural/fullV/all42state/all5fault matrices
and matchedAPI24offers192tokens perprovider pass. Explicit forced-streamed2B
mid-head unknown/cancel also verifies original transfer retention/quarantine.
Fresh .8B C1/C4/C8 ZG62.3484/60.7822/57.4249 vsstock38.0862/49.9539/61.8017
tok/s (+63.70%/+21.68%/−7.08%).2B C1 ZG43.3738 vsstock37.6126tok/s
(+15.32%): full1017118720B resident head, explicit native4608MiB vsstock
request4096MiB+KV512MiB/no harddevicecap. Host4096/device5120MiB unchanged.
All timing owners/source/group/EOF closures closed. Singlepass/no confidence
claim. Native remains N1; C8 superiority is unmet. Full isolated gate12 PASS
1734Rust/0failed/88ignored/266suites/allscriptchecks;287sourcepaths/rootREADME
unchanged. Genuine B4/B8 batching remains open.

Previous checkpoint: frozenpair9 shared prepared content keys, cold GDN/FA copy
definitions and immutable source-seal reuse assembled with portable21/Gemma13/
diagnostic6,260MAIN/ISO sourcepaths exact. Strict focused checks/joint release
and original301edge+40natural/all5fault/matchedAPI checks PASS. Device counts/
fault scalars unchanged; cold cohort metadata +1400B is priced. Quiet C1ZG61.5227/
stock38.5419(+59.63%),C4ZG62.4174/stock49.6312(+25.76%),C8ZG62.5204/
stock61.2769(+2.03%)tok/s. All48offers384tokens exact/all6 originalowner/source/
EOFclosures reconciled. Singlepass only; small C8 margin is not stable confidence.
Full isolated gate11 PASS1724Rust/0failed/88ignored/266suites/allscriptchecks,
260sourcepaths/rootREADME unchanged.2B actual301edges+40natural/all5faults and
matchedAPI24offers192tokens eachprovider PASS. Quiet2BC1 ZG0.5298/stock37.0680
tok/s (stock69.97x);16offers128tokens exact/both originalclosures reconciled.
Further2B bands held for shared storage/streaming repair. Source shows1.017GB/
970uploads+streamwaits perforward; full attribution/fit remains open. Parallel
pool/boundary audits and shared APIs linked above.

Previous source checkpoint: shared ordered-enqueue actor6 passes frozen pair8
original301edge+40natural/all5fault/API checks; actual dispatch/finite/fault
scalars equal pair7. Full isolated gate10 PASS1715Rust/0failed/88ignored/
266suites/allscriptchecks over220selectedchangedpaths, source/rootREADME
unchanged. Quiet pair8 C1ZG60.8262/stock38.2050(+59.21%), C4ZG60.9697/
stock50.6970(+20.26%), C8ZG60.4256/stock63.2563(−4.47%)tok/s. All48offers/
384tokens exact; ROOT checked all6 originalowner/source closures. Preliminary
singlepass, no confidence claim or2B promotion. Current actor CPU/GPU-envelope
diagnostic precedes next optimization; earlier pair7 remains historical.
Portable corrected transport12 actual HIP/Vulkan modes separately pass on x2;
arithmetic10 actual HIP/Vulkan modes pass exact finite CPU-profile boundaries
and original fault/ownership closure; reviewed21paths merged MAIN, combined
gate pending. Gemma13 source contracts also merged; whole-model GPU remains
unqualified. Actor8 diagnostic closed with64exactforwards/432steps/all owners,
whole device-clock envelope.615946s/nestedHead.099558s, hostforward.860439s.
258usercycle samples/0lost identify allocator scans, kernel-key hashing and
driver submission; no wall/GPU percentage attribution. Prepared immutable key
unit proceeds without math/cap changes; no2B timing.

- **Source [ ] · L710:** **Parallel implementation, third merge — genuine BF16/HF request batching
  (owner directive,23Oct).** Develop the physical multi-request unit now; merge
  after current storage/residency/architecture fixes, before further N1 microtuning.
  Start with genuine canonical47 B4/B8 initial prefill (188/376 total tokens)
  through SAME independent roots into decode and correct partial-batch fallback;
  extend mixed frontiers through shared engine
  cohort/binding/workspace APIs. Reuse existing root-cohort publication, but
  implement compatible BF16 attention/GDN/projection lowering rather than
  enabling the older GGUF/F32 path. Preserve independent row states, natural
  feedback, fair work, cancellation/quarantine and current resource caps.
  Validate row permutations/full logits/all states and physical/API behavior,
  then matched C1/C4/C8; preserve the C1 fast path. Request batching is distinct
  from operation fusion; no speedup or superiority claim before measurement.

- **Source [ ] · L723:** Lift reusable source identity, bounded immutable reads, prepared bindings,
  actual-flight indices and resident matrix transport into shared components.
  Select qualified implementations using complete host/device live costs;
  a family adapter may restrict mathematics without duplicating common policy.

- **Source [ ] · L727:** Shared resident-backing pool + immutable layout/access metadata + bounded
  transfer/frame retirement, from23Oct parallel source audits. Keep existing
  model traversal/publication and current root/lease freshness; price live,
  idle and unknown owners until actual retirement. Expose minimal common APIs
  through existing prepare/bind/submission/completion objects. CUDA/HIP pinned
  staging and Vulkan queue/mapping need their own physical proof; no inferred
  speedup or zero-copy claim. Follow the coherent units in the linked design.

- **Source [ ] · L734:** Demonstrate superior matched .8B C1 AND C4, then run C8. Only after all
  three wins, optimize/benchmark2B. Keep original quality/source/caps and report
  single-pass uncertainty. Latest prepared-binding release1 observes C1+78.62%/
  C4+26.67%/C8−1.09%; C8 superiority remains open.2B head residency is fixed;
  actual physical/API pass and C1+15.32% with the explicit4608MiB profile.
  Genuine batching precedes wider fresh timing bands; stable superiority is unproved.

- **Source [ ] · L740:** Merge Qwen27B/Gemma contained units as ready in parallel. Their later GPU
  qualification/benchmarks use pvl-x2's AMD gfx1151 through ROCm/HIP.

- **Source [ ] · L742:** Bring Vulkan implementations to CUDA parity independently; AMD uses HIP,
  not an implicit Vulkan/CPU substitute. Preserve one engine/physical service,
  independent roots, fair work and completion/quarantine through each provider.
  Read-only pvl-x2 inventory confirms96GiB GPU memory, existing ROCm7.2.4 and
  RADV/Vulkan. Availability/compilation is not numerical or performance parity.
  [Shared components and backend implementation units](../plans/cpu-gpu-optimization/BACKEND_PARITY.md).

- **Source [ ] · L749:** **OPT-01 matched short baseline:** after parity, established same-source
  C1/C2/C4/C8 profiles, original ABBA+BAAB/offered-load controls, real TTFT/true
  token ITL/E2E tails, correct committed/delivered SLO-goodput and failures.
  Separate unprofiled timing from CPU/driver/kernel/copy/IO diagnostics; pin
  actual binary/profile/caps/EOS rather than retagging old GGUF workloads.
  Quick .8B canonical wave8 C1/C4 baseline completed: ZG0.9557/0.9511 output
  tok/s vsstock38.5021/49.6408. Owner23Oct now requires fixing the gap and
  beating vLLM first;2B/full repeated/ragged timing deferred. C8 pair6 is now
  completed above; earlier C8 cancellation is superseded. Preliminary
  single-pass result, no repeated-run confidence or stable-tail claim.

- **Source [ ] · L759:** **OPT-02 reusable bindings:** profile then qualify stable leased row/
  workspace metadata, bounded diff uploads, compact device feedback and removal
  of redundant source/state/readout copies in the original actor. Source/root/
  epoch/physical generations and unknown-completion ownership stay authoritative.
  After the current short baseline, measure the1MiB streamed vocabulary head's
  actual source reads/copies/launches. Qualify admitted larger windows or full
  residency where the complete model/root/workspace inventory fits; retain
  streaming when it does not. Investigate sharing serial cold-geometry storage
  by genuine liveness/alias proofs rather than summing six separate cohorts.
  Both are performance hypotheses, not measured gains or permission to raise caps.
  Current source uses485/970 authenticated1MiB reads+H2D+kernel+same-stream
  checkpoints per .8B/2B Head. Existing .8B original full-table selected-head
  actor offers a reuse path. Raw508,559,360B .8B table addition stays below the
  present4GiB provider/host upper bounds, before deriving new exact overheads;
  original estimate is now superseded by actual .8B validation below. 2B cannot
  inherit that fit claim; evaluate larger tiles and proved workspace reuse.
  Active isolated resident-head unit reuses original full-table actor, keeps
  same arithmetic/source/private ownership and actual4GiB/5GiB caps. Separate
  warmed-process CPU profile now closed healthy: sampled user CPU cycles57.573%
  SHA256,15.202% BF16 finite scanning,10.195% actor spin,7.341% memcmp. Private
  stripped addresses classified from actual instructions. These are CPU cycle
  fractions, not wall/GPU percentages; perf-stat file was empty. Static30.31GiB/
  31,040sync per64forwards is not a measured time percentage.
  Assembled resident .8B passes actual40 natural calls/all5 prompt lengths with
  exact boundaries/fullV/all-state/feedback and pressure/stale/precancel/retirement.
  Actual resident head508,559,360B; source-derived provider upper2,625,406,976B/
  host upper3,397,702,556B fit unchanged4GiB limits. Conv/recurrent/lastFA fault
  cases pass; head-unknown exposed verifier's old streamed-only error recognizer.
  Exactly2 resident strings added behind unchanged error/index254/fault20|21/
  actual-enqueue gates; two affected Head faults await rebuilt fixture. Vendor117
  CPU guards pass. No speedup or complete new-batch acceptance claim yet.
  Follow-up physical Headunknown+cancel PASS; matrix40+all5faults complete.
  Quiet resident CLI2 diagnostic8requests/64forwards exact, owned source/retirement
  closed: forward6.907854s, bind_program3.629112s, enqueue3.021396s,
  complete/readback0.148894s. Nested Head0.005158s,0H2D/0checkpoints/1native per
  call; prepare includes forward, so totals must not be added. Instrumented
  wave7.115s is not an unprofiled performance win. Next substantial host unit
  addresses reusable cold construction and attempt-local state proofs while
  preserving dynamic root/session/generation/fence/cancel/ownership checks.

- **Source [ ] · L798:** **OPT-03 prepared optimized regions:** close existing production graph
  admission in the serving plan; qualify exact producer/consumer fusion,
  prologue/epilogue layouts, finite decode/prefill/verify shape variants and
  source-derived packs. Preserve materialized casts/reductions, aliases and
  effective fused read lifetimes. Fewer graph submissions are not fewer kernels.

- **Source [ ] · L803:** **OPT-04 temporal/fair work:** extend existing native sequence batches
  with actual multi-token dense/GDN prefill and fair mixed-work chunks; retain
  independent state and profile-specific arithmetic. Serving owns scheduling
  integration; memory owns pages/prefix/COW. Re-run short concurrent baselines
  after singles and meaningful combinations before larger contexts.

- **Source [ ] · L808:** **OPT-05 state/residency composition:** full-domain compatible prefix
  intersection, pages/COW, exact source chunk/pack sharing, safe scratch reuse
  and bounded transfer readiness through existing owners. Benchmark cache hits,
  cold arrivals, long prefill versus decode, memory displacement and fair tails.

- **Source [ ] · L812:** **OPT-06 larger dense source:** after long-context prerequisites, original
  27B execution using authenticated layer/row windows, coalescing/batch reuse
  and admitted prefetch. Price every required dense matrix plus activation IO;
  a sparse expert cache cannot turn this checkpoint into a sparse model.

- **Source [ ] · L816:** **OPT-07 optional proposals:** target verifier/all-prefix rollback first,
  then bounded n-gram/Recall/suffix and compatible trained MTP/block drafters.
  Joint finite cost policy considers batch/graph/depth/IO/retained state and
  selects K=0 when it loses. Exact distribution, seeded trace, numeric profile
  and quality changes are distinct gates. No acquisition/training implied.

- **Source [ ] · L821:** **OPT-08 nested profiles:** reconcile primitives→recursive pipelines→
  profiles with the pipeline-composition plan. Compile/in-line/specialize closed
  regions through the original engine; no per-token interpreter/search, new
  serialized IR, model loop, allocator or publisher. Structural design can
  proceed in parallel; new framework implementation must not delay parity.

- **Source [ ] · L826:** **OPT-09 deferred capabilities:** typed sparse selection, grouped experts/
  protected SLRU/hotsets/replicas, deterministic PLE/Engram IO, source-dependent
  shared-KV/liveness, hardware-specific MMA/PDL and derived weight/state codecs.
  Activate only for qualified Qwen/Gemma variants, then other model/device work.

- **Source [ ] · L830:** **OPT-10 promotion:** source/full-logit/all-state/natural-output, actual
  cancel/pressure/unknown-completion/fair serving and complete isolated check.sh;
  repeated complete-request benefit including cold/setup/memory/energy and
  negative cases. Do not multiply external gains or promise universal superiority.


Owning section: [Owner follow-up — 21 Oct, reuse/harness/target coverage](../plans/cpu-gpu-optimization/TODO.md#owner-follow-up--21-oct-reuseharnesstarget-coverage).

- **Source [ ] · L840:** Qualify [cross-stage residency/fusion](../plans/pipeline-composition/REGIONS_AND_PROFILES.md#resident-values-and-cross-stage-lowering--owner21-oct)
  through the original engine after baseline: compare ordinary, resident-chain,
  graph and fused paths; retain intermediates/feedback on device where eligible,
  report actual H2D/D2H/device traffic, host waits and reasons for required
  bridges. Preserve arithmetic/declared approximation, original commits,
  lifetimes/cancel/fairness and measure complete-task benefit/negative cases.

- **Source [ ] · L846:** Complete the dedicated [ExLlamaV3 investigation](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md):
  pinned kernel/packing/transform/codec consumers, shape/model/backend limits,
  KV, batching/graphs, CPU offload and partition seams; exact file/dependency
  licenses and static C/Rust ABI versus direct-port disposition. Add independent
  fixtures and map mechanisms into existing plans; existing EXL3/QTIP calibration
  design is not missing and must not be duplicated. Initial scoping is not a
  completed audit or a new entry in the completed416-mechanism inventory.

- **Source [ ] · L853:** Implement native kernel-contract comparison/fixture support, reusing or
  directly porting suitable TensorFold harness/leaf code after license/ABI
  review. Add planted rounding/reduction/NaN/tail/no-write/alias/source defects
  and prove every expected rejection. Invalid hardware configurations refuse
  before launch. Keep broken controls test-only; independent oracles, actual
  model/all-state/physical checks and full isolated check.sh remain required.

- **Source [ ] · L859:** Implement the useful kernels/components identified by these investigations
  through existing providers, using static-native reuse first and faithful
  direct ports when unsuitable for linking. Qualify the implementation as well
  as the harness; an upstream passing test is not local runtime acceptance.

- **Source [ ] · L863:** Specialize first for the NVIDIA cards on both existing machines, then
  prioritize Strix Halo/gfx1151 ahead of all other new hardware and cluster
  work. Keep broad model/device/platform compatibility as the long-term target,
  with portable paths and actual per-target gates; retain the separate gfx90c
  hold. Hardware order does not alter parity→short→long→dense27B model order.

- **Source [ ] · L869:** Bench and hyper-optimize in strict user order:
  Qwen3.5 2B, dense Qwen3.8 27B including SSD/coalesced layer-window streaming;
  Gemma4 E2B/26B/31B; Qwen3.8 Flash-Next Q2/~3.5-bpw/Q4
  and MTP/drafter/n-gram pipeline. Optimize complete
  request goodput with the same model semantics, source quant
  calibration and StateRoot precision. Do not change the
  Renoir/gfx90c launch hold or assume measured superiority.
  Routed-expert streaming applies only to later source-defined MoE variants.

- **Source [ ] · L878:** Keep the local Renoir/gfx90c hold: 2B initialization aborted and automatic resets wedged it; no further launch/reset/recovery or Drop-retirement proof is implied.

- **Source [ ] · L879:** Establish controlled cold/warm request baselines across all five GPU/three CPU optimization targets; accepted five backend profiles do not mean five cards or fleet-wide maximal capability use.

- **Source [ ] · L880:** Qualify capability-selected AVX2/AVX512/VNNI quantized kernels, cache/thread/topology policies and source-derived repacking while preserving reduction/rounding/zero/subnormal rules.

- **Source [ ] · L881:** Measure native/Vulkan tiling, subgroup/vector loads, packing, source-exact fusion/prepared dispatch; gate tensor/MMA/WMMA/integer-dot use by exact arithmetic, not advertised support.

- **Source [ ] · L882:** Evaluate explicit NativeF32 projection policy only after physical FMA edge tests, all-codec trained vectors and whole-model/cancellation/replay gates; WideF64 stays default meanwhile.

- **Source [ ] · L883:** Profile then qualify captured graphs/replay, bounded device loops/persistent scheduling, CPU/GPU overlap and exact optional GPU tokenization/detokenization; prepared plans alone are not graph capture.

- **Source [ ] · L884:** Keep separate LLVM code-generation paths and broader accelerator backends unqualified until independently built and physically tested; accepted native paths use CPP NVRTC/HIPRTC.

- **Source [ ] · L885:** Qualify optional EXL3/QTIP/trellis/codebook/low-bit derived packs and calibration identity/quality separately from original source semantics. No hidden precision substitution or default steering.

- **Source [ ] · L886:** Promote only repeated complete-request gains with cold/warm cost, tails, memory, power, source correctness, negative results and qualified capability/version guards.

- **Source [ ] · L888:** Gate future compiler/driver/libm and fast-arithmetic profiles with scalar fingerprints, physical edge/stress and trained full-logit/state tests. WideF64 is qualified on measured inputs, not a universal IEEE FMA emulation.

- **Source [ ] · L889:** Qualify real deadline wakeups, concurrent/multi-stream scheduling and actual driver failure/recovery before broader worker claims; queue deadlines currently need scheduling/poll opportunities.

- **Source [ ] · L890:** Keep the local gfx90c hold. If a healthy/recovered profile is separately authorized, localize retained allocation/H2D/final-sync initialization before changing kernels; natural SIGABRT establishes neither Rust Drop quarantine nor reclaimed storage.

- **Source [ ] · L891:** Consider read-mostly publication only after representative contention and ownership evidence. If left-right fits, test deterministic dual replay without IO/RNG/admission/state/device effects, one writer, persistent non-Sync readers, short guards without await/load/device work and explicit publish/drain/shutdown. Account for both indexes/logs while sharing one payload; do not reopen the rejected cold-catalog migration.

- **Source [ ] · L893:** Resolve applicable SYK-011..016 source/derived-quality/LLVM/SLO/pressure/steering choices from the [specialization reference](../plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md) before that slice; proposed SYK-002..010 are not frozen user approvals. Preserve negative candidates and the default disabled steering policy.


### C — distributed-execution

Source: [.agents/plans/distributed-execution/TODO.md](../plans/distributed-execution/TODO.md#uncommitted). 12 literal markers.

Owning section: [Deferred mechanism reconciliation — 21 Oct](../plans/distributed-execution/TODO.md#deferred-mechanism-reconciliation--21-oct).

- **Source [ ] · L21:** Evaluate layer, tensor/head, context and expert partitions as independent
  placement choices under source-specific partition algebra. Distributed full
  softmax summaries and recurrent state are different contracts; changed reduction
  or8/16-bit activation wire formats need explicit numerical profiles.

- **Source [ ] · L25:** Admit shared collective/IPC/RDMA backing, staging, graph and encoded-reader
  ownership through original per-physical-resource ledgers. UMA host-visible
  transfer is not discrete GPUDirect; port ratings/tunnels do not attest throughput.

- **Source [ ] · L28:** Later MoE EP/replicas/EPLB/communication overlap: preserve logical expert
  source IDs, topology/version guards, old/new migration readers and rank-agreed
  batch/graph/verification shapes. PDL requires actual eligible hardware; DBO is
  not generic one-GPU prefill/decode overlap.

- **Source [ ] · L32:** Later produced-state P/D/encoder separation and remote prefix hydrate:
  complete hybrid source/profile/tenant/root-frontier handoff, authenticated
  producer/consumer epochs, completion notifications and failure fencing. Heartbeat
  expiry or peer silence cannot reclaim unknown DMA or publish partial roots.

- **Source [ ] · L36:** Compare placement against local batching and capacity needs using actual
  directional links/host copies/crypto/collectives/stragglers and offered-load
  tails/goodput. Retain two-device/tiny-model and grouped-pipeline negative cases;
  no universal speedup from more ranks or deferred global-service descriptions.

- **Source [ ] · L41:** Preserve zero-network standalone execution; add capability/transport/placement seams through the same model/task/coordinator/resource authorities.

- **Source [ ] · L42:** Qualify optional local CPU/GPU/NPU split projection, expert ownership and prefill/decode placement with actual event/memory/power-fabric safety; Stage N is independent of CPU/GPU release.

- **Source [ ] · L43:** Begin authorized two-node layer-group plus local-state execution and immutable full-state hydration; then evaluate P/D and attention+state versus FFN/expert disaggregation.

- **Source [ ] · L44:** Extend tensor/head/pipeline/data/context/expert/sequence parallelism and collectives only where exact state partition algebra, source numerics and transport cost support them.

- **Source [ ] · L45:** Authenticate/version source/state/tenant/session epochs and complete transfers; loss/timeout/stale peers cannot publish partial roots or release unknown in-flight storage.

- **Source [ ] · L46:** Qualify topology changes only at committed frontiers and compare collocation against fast/slow/tunneled links, including real transfer/copy/crypto cost and fairness.

- **Source [ ] · L47:** Add a peer/transport/placement without rewriting model, task, coordinator or API; fleet SSH qualification alone is not distributed inference.


### C — fabric-vnext

Source: [.agents/plans/fabric-vnext/TODO.md](../plans/fabric-vnext/TODO.md#uncommitted--execution-hold). 35 literal markers.

Owning section: [Phase 0: on next EXPLICIT user resynchronization request only](../plans/fabric-vnext/TODO.md#phase-0-on-next-explicit-user-resynchronization-request-only).

- **Source [ ] · L28:** Confirm the user has expressly initiated the **read-only resync/revalidation phase**.

- **Source [ ] · L29:** Read the full frozen Fabric vNext pack and literal user amendments, then AGENTS.md and current owner plans.

- **Source [ ] · L30:** Inspect current live HEAD, branch, checkout, recent commits, in-flight agents and true Cargo feature/dependency graph. Protect third-party work.

- **Source [ ] · L31:** Reconcile current source/architecture docs/active TODOs with historical 26-Oct analysis; classify old path anchors obsolete/new/already done.

- **Source [ ] · L32:** Reconfirm current in-source model families, generic semantics, numerical policies, physical provider, queues, state publication, resource services and source ownership.

- **Source [ ] · L33:** Reconfirm current model-neutral engine/SDK/CLI/serving responsibilities and look specifically for newly added server/engine library work.

- **Source [ ] · L34:** Re-evaluate public zerogravity facade + standalone zerogravity-serving crate + thin CLI against exact new code; revise module names/ownership for simplicity without weakening the newest user decision.

- **Source [ ] · L35:** Validate distinction among mathematical region, native ModelAssembly and multi-model TaskPipeline; complete-domain state and typed media clocks.

- **Source [ ] · L36:** Crosswalk every source/design gap with the current active P00–P23 workstreams, including source/quality/physical and model/backend holds.

- **Source [ ] · L37:** Produce source-grounded diagram, gap table, revised implementation plan, test evidence ledger and explicit remaining decisions. **Stop without coding.**


Owning section: [Phase 1: separate future implementation authorization required](../plans/fabric-vnext/TODO.md#phase-1-separate-future-implementation-authorization-required).

- **Source [ ] · L41:** Receive explicit user permission to start implementation after the source-grounded resync.

- **Source [ ] · L42:** Freeze a reproducible implementation/test baseline without corrupting active work.

- **Source [ ] · L43:** Introduce minimal generic SemanticProgram/closed-region and prepare/bundle paths from existing ForwardPlan; avoid second IR.

- **Source [ ] · L44:** Remove family math and source-specific source/ABI recipes from generic core, artifact, GPU and serving implementations.

- **Source [ ] · L45:** Refactor model family crates and reverse dependencies, no GPU → Qwen/Gemma import.

- **Source [ ] · L46:** Extract one model-neutral zerogravity-engine or equally enforceable cohesive engine boundary; one TaskCoordinator/StateRoot and physical ResourceArbiter.

- **Source [ ] · L47:** Provide source-qualified model instance/session/TaskDriver interfaces and cold built-in registration, not model-name switches in runtime.

- **Source [ ] · L48:** Implement public zerogravity Rust library for ALL functionality (run, inspect, load/pull/cache, admin, device planning, pipelines, metrics and serving).

- **Source [ ] · L49:** Create independent, embeddable **zerogravity-serving** Rust library for HTTP/OpenAI/Responses/stream/media service protocols and lifecycle; no CLI/model-kernel imports.

- **Source [ ] · L50:** Make zerogravity-cli ONLY call exported zerogravity library and own args/env/terminal/signal/output.

- **Source [ ] · L51:** Prove separate library embed and server start/stop, direct run and HTTP share same model/resource/state; strict auth/stream/errors.

- **Source [ ] · L52:** Prove Qwen3.5 0.8B/2B source-real CPU and selected GPU state/numeric/regression gates survive changes.

- **Source [ ] · L53:** Add Gemma source-real model through same engine and server without source-specific allocator/HTTP/scheduler branching.

- **Source [ ] · L54:** Record accepted and failed/unsupported paths per actual profile/driver/model/corpus and explicitly leave unrun hardware cases open.


Owning section: [Phase 2: high-performance and model breadth after foundation gates](../plans/fabric-vnext/TODO.md#phase-2-high-performance-and-model-breadth-after-foundation-gates).

- **Source [ ] · L58:** Persistent GPU slots, incremental row metadata, actual async bounded step submission and retirement.

- **Source [ ] · L59:** Native source-qualified continuous batching, real temporal prefill/decode overlap and fairness/ageing.

- **Source [ ] · L60:** Paged and complete-domain hybrid state/COW/prefix checkpoint reconciliation including sparse and recurrent state.

- **Source [ ] · L61:** Region fusion/capture/device-native feedback; optional speculation and draft/target full state semantics.

- **Source [ ] · L62:** Unified physical residency and SSD streaming on one source identity with byte-budgeted cache and real completion.

- **Source [ ] · L63:** Qwen3.8 27B exact source/CPU/selected GPU, Gemma E2B→26B-A4B→31B independent functionality; then richer sparse/quant targets.

- **Source [ ] · L64:** First real non-token task and multi-model typed pipeline via same public library/engine/serving.

- **Source [ ] · L65:** Qualified CPU+GPU+NPU, local split and authorized remote region workers only with actual source/state/physical/latency proof.

- **Source [ ] · L66:** Matched vLLM/llama.cpp complete-request/quality/TTFT/ITL/P95/goodput/memory/energy benchmarks and negative findings.

- **Source [ ] · L67:** Minimality/extension drills for new model, novel stateful op, backend, task, transport with measured shared source change radius.

- **Source [ ] · L68:** Consolidate normative docs/public whitepaper/current status after actual implementation acceptance.


### C — fabric-vnext-transition

Source: [.agents/plans/fabric-vnext-transition/TODO.md](../plans/fabric-vnext-transition/TODO.md#uncommitted). 0 literal markers.

No open/active/blocked checkbox under Uncommitted at inspection. Closed bounded scope does not erase explicitly deferred roadmap capabilities.

### C — memory-and-streaming

Source: [.agents/plans/memory-and-streaming/TODO.md](../plans/memory-and-streaming/TODO.md#uncommitted). 30 literal markers.

Owning section: [Elastic context and residency — 28 Nov](../plans/memory-and-streaming/TODO.md#elastic-context-and-residency--28-nov).

- **Source [ ] · L21:** Common logical context, unique physical backing and unused guaranteed/
  progress/prepaid credit in the original arbiter/pools. Child quotas subdivide
  parents; UMA and shared pages count once. Preserve StateRoot/completion and
  qualified contiguous paths. No second allocator or resource registry.

- **Source [ ] · L25:** Dynamic growth and batch checkout/rollback, bounded metadata, real idle
  trim and parent-credit adjustment after retirement. Keep logical eviction,
  charged idle, pinned and actually freed backing distinct. Preserve guaranteed/
  progress credit through lower-cap drain; enforce a completion/reclaim/explicit
  elastic-exhaustion exit rather than relying on a one-step margin. Demonstrate
  short requests at large logical limits avoid max-context backing per session.

- **Source [ ] · L31:** Common per-domain page bindings and operation demand, typed fixed
  recurrent/conv state, complete-domain prefix/COW and direct native consumers.
  Coordinate kernel work with serving; each backend qualifies independently.
  Bound table/append CPU and metadata cost as well as payload/staging. Existing
  contiguous/gather paths remain separately admitted and observable.

- **Source [ ] · L36:** Resource inspection, advisory estimate, desired/applied policy generation
  and bounded maintenance through existing Service/SDK/MCP/UI operations. Native
  fair scheduling uses bounded queue/session/step admission and real demand;
  no agent calls in dispatch. Qualify mixed-context goodput/capacity, age/fairness,
  guarantees, cancellation/reload/quota changes and actual final retirement as
  coherent serving batches, reusing unchanged evidence.

- **Source [ ] · L42:** Configurable tiered state cache: local RAM/SSD first, optional remote
  providers through real cold IO consumers. Portable descriptors bind fresh live
  owners; immutable extents precede complete-manifest publication. Admit source/
  destination/staging peak and queued bytes, retain shared transfer ownership,
  recheck generations/revocation and physically trim backing after readers retire.
  Current whole-checkpoint codecs do not establish bounded page/domain spill.
  Prefix cache is dispensable; live parking needs PS-S full continuation and
  sufficient retained/durable copies. Qualify local spill, then applicable live
  parking/remote consumers without gating resident parity. See [tiering](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md#5-tiered-state-cache-and-configurable-storage-providers).


Owning section: [Qwen long-context fit boundary — 27 Oct](../plans/memory-and-streaming/TODO.md#qwen-long-context-fit-boundary--27-oct).

- **Source [~] · L63:** Physically qualify each admitted context independently. Preserve current
  F32/F32/BF16 two-root semantics; never change precision/source/root semantics merely
  to make a cell fit. Public CUDA serving passes4K/8K/16K for both0.8B and2B with exact
  replay/frontiers and clean retirement;1K/2K separately retain all42/finite-state
  qualification.32K now has split status. The exact direct optimized0.8B32K
  retained qualifier has one full current-path pass in185.18s with exact replay,
  independent sessions, exact producer frontiers and clean shutdown. The next identical
  direct trace run was externally SIGKILLed at~80.7s after >60s of execution. Thus
  0.8B32K model capability is positively established once.2B32K public load succeeds and
  is now localized to a real long-context response deadline rather than infrastructure:
  current matched optimized runs survive normally to the retained SDK's600s
  first-response timeout (~616–617s total) without SIGKILL. Do not treat this as
  VRAM/admission failure. Simple partial-resident source placement (~2.9GiB resident),
  state-path-first pack ordering and a16MiB serial source page did not materially move
  the timeout, so those experimental production changes were removed. The obsolete
  CUDA-forward attention reserve is now removed from the real admission/ownership graph:
  the selected tile-local kernel uses no global scratch, saving138,428,516B at32K. This
  makes the low-level two-root2B32K inventory fully resident. Public active1 still
  retains four **logical** lifecycle roots, but the paged-state inventory now stops
  preallocating unreachable duplicate KV pages: active current roots own complete page
  sets while snapshots/displaced/Pending candidates share immutable prefixes and reserve
  only bounded divergent COW/appended pages. This preserves lifecycle authority and makes
  explicit paged2B32K fully weight-resident. Same-capacity1024-token public A/B improves
  283.22→28.56s, and full32766-token paged serving passes in224.80s. The21 Nov generic
  smart-config layer supersedes the fixed Contiguous default: canonical `QwenCuda` uses
  Enabled mode and Auto selects Paged64/64 when it preserves weight residency, while user
  values still win per knob. Final CUDA admission independently re-observes free VRAM from
  the original actor and clamps the provider envelope before allocation.

- **Source [~] · L91:** Preserve complete recurrent/conv/KV state history, chunk continuation,
  cancellation/quarantine and readback owners at512/1K/2K/4K/8K/16K, then32K.
  Public4K/8K/16K execution proves the current chunk-continuation/serving path;0.8B32K
  has one full retained public-SDK pass and2B32K now passes the full32766-token retained
  cell under explicit Paged64/64 in224.80s. Canonical default2B32K/1024 also physically
  Auto-selects that paged policy and passes through the live actor-side VRAM clamp. The
  independent populated all42 archive is absent on L5, so32K **numerical** closure remains
  open; use the retained32768 qualifier and current smart/storage policy rather than
  adding another context fixture or restoring the obsolete refusal assumption.

23Oct allocation/boundary adoption: [shared pools, layouts and transfer APIs](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md).
Two independent source audits are reconciled there; implementation remains open.

- **Source [~] · L104:** Bounded completed-root backing reuse is adopted in the shared resident layer.
  `ResidentPool`/`BackingPlane` retain one charged physical allocation while every
  checkout receives fresh `BufferLeaseId`/allocation generations. `ResidentReadback`
  and `ResidentReady` retain the checked-out lease/use; a set returns idle only after
  the device ledger proves every backing view idle. Failed/unknown retirement poisons
  the use and fences/quarantines instead of reusing it. CUDA-forward/HIP source
  sessions install this pool through `install_window_root_pool`. Remaining work in
  this roadmap item is the broader authenticated transfer-slot/ring and physical-
  backing identity adoption across source/staging paths; do not add another root pool.


Owning section: [Mechanism adoption — 21 Oct follow-up](../plans/memory-and-streaming/TODO.md#mechanism-adoption--21-oct-follow-up).

- **Source [~] · L119:** The first CUDA-forward source-page transfer cleanup now uses the existing
  **owned authenticated window** boundary directly. `TensorWindow` remains the exact
  source/cache/authentication owner and already carries the real `TransferStaging` lease;
  CUDA wraps only that owner in an `Arc`, installs it in the page's existing pending state
  before enqueue, and the original actor reuses its generic bounded owned-window H2D
  primitive. The existing page+consumer `sync_buffers` checkpoint is still the only serial
  reuse boundary. No payload `Vec`, second `Bytes`, CUDA pinned staging allocation, new pool
  or new retirement ring exists on this path; HIP/non-CUDA serial representation remains
  unchanged by cfg. The earlier `b839920` source-side pinned experiment is superseded: the
  CubeCL pinned `Bytes` controller has no cheap `duplicate`, so `bytes.clone()` deep-copied
  to Native and the generic writer then staged to pinned again. A cache-promotion variant
  (41.00s) and moving the pinned `Bytes` directly into the writer/drop-queue lifetime
  (44.88s) were both rejected against the same 2B/32K Contiguous/Streamed prompt48 cell.
  The final retained-owner actor upload passes that exact cell at **38.46s**, versus39.36s
  at `b839920` (~2.3% faster), with exact replay/frontiers, independent sessions and clean
  shutdown. The earlier direct SSD→pinned/cache-bypass prototype remains rejected at41.77s.
  The next simple overlap attempt is now rejected too: generalizing the existing two-slot
  retirement ring to CUDA while keeping one device page/same stream passed strict checks,
  but matched same-tree Contiguous/Streamed2B32K/prompt48 measured **38.323s serial vs
  39.281s ring** (~2.5% slower). The Qwen consumer/selector and temporary Contiguous policy
  switch were removed; an Auto control at24.267s chose paged state + resident weights and did
  not exercise this fallback. Keep the reusable mechanism: CUDA `OwnedCudaEvent` and HIP
  `OwnedHipTransferRetirement` directly implement `RetirementMark`; the zero-cost
  `CudaTransferRetirementRing<Owner>` / `HipTransferRetirementRing<Owner>` aliases reuse the
  existing generic bounded ring with no wrapper allocation or model policy. These dormant
  primitives are available to Gemma, larger streamed models, other CUDA/HIP devices or
  workload shapes that can separately prove exact ownership/admission and a measured benefit. Do not re-enable the
  rejected Qwen one-page selector merely because the primitive exists. A future second device
  page or copy stream still needs separate physical admission and a real workload case that
  requires streamed weights. No benchmark fixture/evidence pin was added. Direct/async source
  IO remains future work only if it composes with the verified cache/miss policy instead of
  bypassing it.

- **Source [~] · L151:** **25 Nov matrix window/transfer follow-up:** `7b36a879` and
  `0342e103` share authenticated window row validation, original owned CUDA
  H2D for cold packing, and the existing streamed pending/reuse checkpoint;
  resident access is direct, HIP retains its actual event retirement ring.
  Portable serial staging has an admitted copy/bounce bound. No new page
  allocator or cache. `fdfb467f` real Qwen 0.8B resident/streamed exact
  B1 full logits/all42 and native B4 tokens/scores/all42, streamed
  cancel/discard/retry, SDK C1 and native HIP regressions pass. Fresh
  compiler contexts avoid the cumulative PTX limit hit in the first
  combined comparison; do not raise the budget.

- **Source [~] · L174:** Canonical physical buffer identity now exists in the model-neutral device
  ledger. `DeviceBufferIdentity` is an opaque process-local **ledger namespace +
  allocation owner + exact byte range**: direct allocations are owned by their original
  lease allocation, while pooled/aliased views name the retained `DeviceBackingId`.
  The non-wrapping ledger namespace prevents identical local lease/backing counters from
  separate resident services from comparing equal. Equality/`same_allocation`/`overlaps`
  therefore describe real storage rather than hashes, chunk coordinates or backend
  handles. `DeviceEventLedger::buffer_identity` is the sole public constructor, and
  production overlapping-alias admission now uses the same identity semantics. The first
  resident consumer is the source-page immutable-cache/output alias guard: both HIP and
  CUDA paths validate all outputs through shared `ResidentService::overlaps_any`, which
  checks service ownership and performs one ledger lock with no heap allocation or
  per-lease identity field. The same primitive now replaces backend-handle range checks in
  the native B4 embedding preparation path for output/table/status and feedback aliases;
  its four-packet diagnostic pairwise check simply reuses `overlaps_any`. The production
  CUDA-forward body now has the first **prepared-set** consumer too: shared
  `ResidentService::pairwise_disjoint` validates the complete deduplicated resident lease
  set under one ledger lock before binding, while `BufferRange`/`OwnedRanges` remain only
  for their legitimate kernel-handle geometry role. The prepared streamed BF16 vocabulary
  head now reuses that same helper for its weight-staging/input/output lease triple, so
  distinct logical lease IDs cannot hide overlapping physical backing before the existing
  two-slot authenticated retirement ring starts. The ring, source-owner lifetime and
  same-stream overwrite/retirement protocol are unchanged; no second transfer abstraction
  was added. The production HIP resident-text path now uses the same authority too:
  cold workspace owners are pairwise ledger-checked once, while per-request root binding
  uses a one-lock incremental disjointness check against that already-validated workspace
  plus earlier new roots. This preserves the old O(root*workspace + root²) validation shape
  instead of rechecking workspace² on every token, and keeps exact handle ranges only for
  execution-view length/binding geometry. The helpers allocate nothing internally and cache
  no identity into leases. HIP source/public composition checks and the two existing host
  source-admission tests pass; X2 physical execution remains environment-gated. Existing B8
  public-SDK Contiguous/Paged execution remains exact/clean, and the retained 0.8B
  context1024/prompt48 public-SDK replay cell passes again after the shared helper refactor
  with exact tokens/frontiers, independent sessions and clean shutdown. No new alias fixture
  was added. Six backing-ledger tests cover cross-ledger separation, direct-vs-backed
  identity, exact offsets/ranges, overlap/disjoint aliases, continuous charge, cancellation
  and unknown fencing. Remaining adoption is to query this identity only where additional
  graph views or transfer consumers actually need it, without mandatory hot-path bookkeeping.
  Encoded/captured/queued readers still remain part of the broader retirement work.

- **Source [ ] · L213:** Add measured lifetime-aware scratch reuse/phase lending only when no live
  root, graph, transfer or reader needs the range. Price borrowed capacity,
  old/new COW copies and following decode residency; do not import a hidden arena.

- **Source [ ] · L216:** Protect demand/decode hotsets from transient prefill and unused predicted
  reads; compare protected segmented/recency/frequency policies under topic shifts.
  Different source codecs use byte-size classes under one cap. Cache policy may
  change residency, never source routing, expert count or arithmetic silently.

- **Source [ ] · L220:** Separate known source lookup IDs, dense next-layer windows, produced-state
  restore and predicted expert prefetch, while sharing fair bounded IO/host/device
  admission. Optional direct/async IO retains the same hash/short-read/cancel
  contract. A fully resident path performs no mandatory cache-miss bookkeeping.

- **Source [~] · L224:** Common-frontier prefix reconciliation is now implemented model-neutrally in
  `zerogravity-engine::state_cache`: `PrefixDomainCheckpoint` supplies each required
  domain's retained-through frontier and zero-based checkpoint alignment, and
  `reconcile_prefix_frontier` returns the largest request-bounded frontier legal for
  every domain. The hot check is allocation-free O(domains), uses an overflow-safe
  bounded LCM and returns0 when no nonempty common aligned checkpoint exists. Exact
  partial-tail COW is **already closed by the existing paged-state path**, not by this
  frontier algebra: `share_prefix` retains an immutable physical tail page with a narrowed
  valid extent; `fork_for_append` transactionally allocates a fresh page and emits a
  source→target copy for exactly the valid tail; the append plan pins both handles, the
  resident submission clones those Read/Write leases until physical completion, and only
  Ready candidate pages can enter the atomic root/domain swap. Displaced domains drop only
  after the new root commits. Existing physical materialization/boundary/source-fork
  qualifiers prove fresh generations, immutable source bytes, exact partial-tail copy,
  zero inactive tail and complete retirement. Do not add a second COW owner abstraction.
  Approximate truncated replay and moved-message reuse stay outside exact mode.

- **Source [ ] · L240:** For dense27B, compare layer-major/row-cohort source-window reuse against
  extra activation spill, retained states, IO amplification and fair decode
  progress. First correct execution may itself require streaming; no full-resident
  runtime is assumed feasible under the declared5GiB target.

- **Source [ ] · L245:** **Next SSD source execution:** integrate accepted original-index
  owned windows and an async I/O/readiness model with
  original CPU/GPU TensorSource and BufferLease, cancellation,
  cache/eviction/ABA and independently trained full-logit/StateRoot
  parity on real large weights.

- **Source [ ] · L251:** Shared one-process pipeline residency: source-exact immutable
  model/component buffers, per-session private StateRoots, one
  ResourceArbiter (UMA/GPU/RAM/SSD and device queue), cross-model
  lease/zero-copy only when physical placement, codec and lifetime
  permit it. Do not replicate weights per route or release a
  GPU buffer before actual completion/quarantine retirement.

- **Source [ ] · L257:** Prioritize Qwen3.5 2B resident then Qwen3.8 27B SSD
  streaming and Gemma4 E2B/26B/31B, then sparse Qwen Flash-Next
  learned 51B n-gram bank and 4B MTP head placements. Compare
  source-real logits, resident/streamed StateRoot, cold/warm
  TTFT/ITL, I/O/read amplification and throughput with full
  physical/cancel/error gates; live audio's soft deadline may
  demand resident codecs and refuse cold SSD layouts.

- **Source [~] · L265:** Host scopes share one original physical backing constraint
  (cbd2c119/197c2e26); all host lease admissions/retirements/partitions use
  the same arbiter. First observed ceiling and later known cgroup constraint
  separate; actual source/control/context cold fit, no hot OS polling.
  Qualified HIP intersects driver/local VRAM without summing host/GTT.
  Real CUDA and HIP source regressions pass; initial lifetime-upper-as-growth
  check corrected without weakening logical bound. Remaining direct/legacy
  unadmitted owners, general UMA backing alias mapping and non-Linux/OS
  hard limits still need qualified consumers. a6548863 shares
  original Linux HIP preadmission with the ordinary portable owner and
  guarded exact-adapter Vulkan local fit; same declared physical placement
  does not establish common backing or zero-copy. Actual portable HIP/Vulkan
  two-source healthy/unknown and peer refusal/retry pass.
  3b5a520d/fc38db03/e1decff5 close bounded named Linux Vulkan original
  service reuse and local fit; actual cold peer refusal/raced/warm reuse
  and independent envelope retirement. ce83cc18 exposes actual retained
  capture/cache/pin/accepted replay facts without another backing owner;
  original retirement/unknown retention remains authoritative.
  14bbbd48/5d952364/5a7535e7 qualify exact coherent Vulkan host producer
  on original managed backing/range; synchronous borrowed copy under
  exclusive Write and actual prior barrier, original Ready, no second
  charge. Actual GPU full/subrange/neighbor consumption and retirement,
  foreign/extent/duplicate/HIP refusal. General device-write host reads,
  foreign imports and aggregate UMA capacity remain unqualified.

- **Source [ ] · L289:** **Paged hybrid state allocator:** extend original leases/StateRoot with
  finite page pools/block tables, generations, valid tails, charged metadata
  and peak COW/candidate memory. Retain a qualified contiguous policy and typed
  recurrent/conv checkpoints. Pin encoded/captured/queued/in-flight readers;
  reclaim only after real completion, preserving cancellation/quarantine.
  Design and physical acceptance: [batching/paged state](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md#paged-state-allocator--memory-plan).
  Signed `0027c28` lands the logical-only shared block-table/COW planner:
  exact source/numerical/domain/layout + semantic page/unit compatibility,
  immutable full-page sharing, partial-tail COW, transactional allocation
  refusal and copy/write owner pinning. It deliberately owns no device allocator
  or Ready/root authority. Signed `54340a6` now binds it to a finite
  `ResidentPagePool` over existing `ResidentPool`/`ResidentLease` physical
  backing/generation/event/quarantine ownership. The CUDA physical qualifier
  passes finite pressure, fresh reuse generation, fork/read pinning, completed
  GPU readback reuse and submitted-unknown fencing/quarantine that diagnostic
  sync cannot reclaim. Signed `1eb6e0f` adds actual COW materialization under
  those original leases/events: fresh-page zero, partial-tail device copy and
  append H2D ranges physically pass page2048/unit512 with valid[2048,512],
  immutable source, zero inactive tail and complete retirement. Model KV
  block-table lowering remains open; recurrent/conv domains remain typed
  contiguous checkpoints. Signed `3ac2059` adds a typed paired K/V paged-domain
  representation and bounded gather-to-contiguous adapter. RTX3060 frontiers3/4/5
  around a four-token page match exact contiguous K/V bytes under a four-page
  peak cap, including boundary COW, full-page sharing/backing reuse, immutable
  parents, zero tails, capacity refusal and final release. At `3ac2059` it was
  not yet selected by `ResidentSession::Domain`. Signed `dc6a188` adds transient typed K/V
  staging plus device-to-device scatter from the unchanged contiguous candidate
  ABI into private pages. Physical prior3->candidate4 stays under one original
  flight, does gather2/prefix-copy2/scatter-COW2/scatter-append2 with no host
  readback after input, preserves the parent and retires all pages. Session
  integration and full-model parity remain the next allocator/COW gate. Signed
  `53336b3` adds the canonical paged-KV `Domain` representation and the exact
  original root-swap helper used by single-session commit; physical roots0->3->4
  publish with initialized page ownership, exact displaced parents and full
  retirement. Production ordinary sessions still select contiguous KV. Admission
  review rejects a separate full prior+candidate staging pair on top of paged
  state because that becomes a third state-sized envelope at full context.
  Signed `ef9e4d4` adds the ordinary KvInPlace execution contract: exact fresh
  prior/candidate staging alias, no zero/prefix-copy preparation, physical
  prefix/new-row/tail exactness and clean retirement. Next split ordinary root
  storage into admitted vector/page/staging pools, allow only exact initialized
  current-root full pages as inherited Ready state, and add paged snapshot/read/
  restore before selecting the production session route. Signed `93468b1`
  closes those semantic gates: paged partial/full snapshot +4->3->4 restore pass;
  Ready requires only new/COW page Writes and proves2 inherited full pages at
  4->5. A pure hybrid inventory plan now proves vector/staging/page maxima stay
  inside the old root byte envelope and rejects insufficient fork headroom.
  Signed `cb57e1d` constructs the real Vector/staging/page pool owner and
  verified-source installer. Physical4-vector-root +1-staging +24-page maximum
  equals the old67584-byte envelope exactly, reuses all idle backing and retires
  to resident0. Initial hybrid roots are zeroed Vector + empty paged KV; candidate
  allocation still refuses without the current root. Signed `b9b04aa` wires
  current-root-aware candidate execution: Vector candidate + one staging set +
  per-KV paged append under one exact submission, gather before the ordinary body,
  scatter after, Ready only for Vector/fresh-COW outputs and paged Domain creation
  after completion. Physical one-Vector/two-KV base3->4 is exact with gather4/
  scatter8, five Ready outputs, exact continuation/tails and final resident0.
  Signed `1413f72` adds the explicit low-level source policy while production
  registration stays Contiguous. Paged policy installs the accepted hybrid pools
  only for explicit page_tokens/max_append_tokens, enforces B1 and append bounds,
  and has an original-HF Contiguous-vs-Paged full-vocab/all42 page-boundary
  differential. The real L5 managed cache now contains approved0.8B/2B snapshots;
  original0.8B page4/append4 passes full-vocab/all42 at3/4/5/9.
  Signed `398e446` adds the matching paged B1 lifecycle target:
  prelaunch cancel, abandoned Ready, cancel-after-Ready discard, page-boundary
  commits, exact all42 restore and shutdown. Signed `3041457` corrects restore
  qualification to fresh root/epoch publication at the saved frontier.
  Cold-paged0.8B lifecycle is accepted by retained exit0 dotlink job
  `9feb1394...` with `contiguous_warmup=false`, exact lifecycle/all42 and
  shutdown. Signed `e6aac53` leaves the qualifier cold-only. Other null-exit
  attempts are signalled-Bubblewrap infrastructure events with zero cgroup
  OOM/pids and no observed dotlink restart/poll-failure evidence, not model
  failures. Deployed dotlink v0.17.3 records a signalled child as
  `Completed + exit_code=null + success=false` via `ExitStatus::code()==None`;
  main's richer signal enum is not deployed. A direct no-inner-supervisor run
  still reproduced null exit. Dotlink v0.17.4 follow-up corrects the earlier
  quiet-job interpretation: every connector-initiated stop is now logged, and
  the relevant window contains only an explicit `job_cancel`; a silent long
  sleep survived until cancellation. Earlier SIGKILL9s therefore belong to the
  surrounding harness/orchestration layer, not a dotlink quiet-job watchdog.
  With a heartbeat sidecar used only as harness plumbing and a foreground model,
  original2B
  page4/append4 is accepted: `38c1f321...` differential exits0 in703.17s with
  full-vocab/all42 exact at3/4/5/9; `744f36fd...` cold lifecycle exits0 in
  438.18s with exact cancel/abandon/restore/all42/shutdown. Signed `6b920a0`
  owns the native-GPU harness repair: reuse existing Bubblewrap user/PID
  isolation, seccomp-deny socket/io_uring creation when Bubblewrap networking is
  shared, retain outer user+net unshare otherwise, expose `--isolation-info`,
  and require `--require-private-network` for loopback callers. Signed `4688cba`
  adds recognition of an already-entered child netns only when self is loopback-only,
  PID1's network view differs and no socket FDs are inherited.31/31 harness tests
  plus real child-net loopback+CUDA smoke pass. Direct shared-net L5 still refuses;
  an explicit `bwrap --unshare-net --bind / / --dev-bind /dev /dev --` wrapper can
  supply the required private loopback namespace. Both small approved models clear source-real paged B1
  state/lifecycle. **19 Nov original0.8B also clears true in-flight cancellation:**
  a real post-enqueue/pre-Ready launch cut proves Vector/staging/page ownership is
  held until known physical completion, cancellation retirement creates no Ready
  or initialized candidate Write, committed root/all42 stay exact, pool occupancy
  returns exactly, replay continues and shutdown is clean. A deliberate submitted
  future drop proves the existing fail-safe unknown path fences the service and
  quarantines the pending event,396 handles and completion owners without pool
  reuse or root publication. Two externally SIGKILLed attempts remain incomplete;
  the terminal known/unknown runs pass. **19 Nov high-level selection is now
  explicit but still non-default at the19 Nov checkpoint:** `QwenCudaWithStatePolicy`
  carries public `QwenCudaStatePolicy::Paged`; the21 Nov smart-config layer supersedes
  the fixed Contiguous default while retaining this API as a user override. The
  `page_tokens` remains explicit. Native rows4/8 now share the same Hybrid pool
  and per-lane candidate abstraction: paged gather/body/scatter stays under the
  original cohort submission and only actual fresh/COW outputs can become Ready.
  Contiguous B8 keeps its existing optimized KV transition; paged uses the simple
  already-qualified `KvInPlace` append path. Focused selector/policy, strict clippy
  and serving-composition checks pass. The compact original0.8B native transport
  parity cell is now terminal-green for B2/B4/B8 prefill/decode/all42 (306.84s,
  clean shutdown); two earlier external-SIGKILL attempts remain incomplete only.
  Public SDK is also terminal-green with8 concurrent page-boundary requests,
  native B8 on both Contiguous/Paged, exact returned IDs and clean shutdown
  (340.78s). Public HTTP now passes the same workload under the proven child-private
  netns: native B8 on both, exact IDs, clean shutdown in358.07s. Prefix reuse and
  overlap are still later.

- **Source [ ] · L408:** **Complete-domain prefix reuse/COW:** the first physical fork substrate is
  accepted. `ResidentSession::fork_shared_prefix` seeds only a fresh destination,
  validates same source/service/capacity/all domains and publishes cloned immutable
  owners under the destination's own replacement root; resident-text usage additionally
  requires the same resident model. Original0.8B paged page4 prefix3 -> fork ->
  append1 matches independent replay for full logits/all42, keeps the cached snapshot
  immutable and retires cleanly in179.13s. No replay/readback/copy occurs at fork.
  The bounded lookup/eviction substrate is now implemented in the engine:
  `2df8cbb3` supersedes numeric compatibility placeholders:
  `PrefixCompatibility<K>` binds the actual typed prepared state key and sharing
  scope; `PrefixCache<U,T,K>` keeps exact units + immutable `Arc` payloads under
  entry/weight caps, does allocation-free greatest-prefix/newest-tie lookup, refreshes
  duplicates and evicts FIFO. It creates no restore authority. **Explicit scoped
  worker integration is now accepted:** nonzero `PrefixSharingScope` travels beside
  the admitted request; ordinary requests stay isolated, explicit SDK calls opt in.
  Restore is allowed only into a fresh executor state and must match its actual
  frontier; cache insertion happens only after committed state-only prompt progress.
  Qwen enables retention only for paged state, with model-local `active` entry and
  `active*context` semantic-token bounds. Original0.8B page4/max_append64 prompt65
  physically proves65 warm /1 same-scope /65 different-scope model-token work,
  identical generated ID and clean retirement in172.98s. The first run exposed and
  fixed cache-before-resident retirement ordering. Trusted server-side HTTP scope
  injection is now accepted: one `ServerBuilder` scope is fixed by the embedding
  application, absent from the wire format, and unaware services fail closed. The
  physical original0.8B prompt65 HTTP proof records65 warm /1 same scope /65 different
  server scope with exact output ID and clean shutdown in171.97s. **Actual FIFO/
  weight eviction with live snapshot owners and explicit stale-scope cache invalidation
  is now accepted.** `invalidate_prefix_scope` is the trusted retained-cache purge and
  reports exact removed entry/weight totals; it does not cancel already-admitted
  work. Stop/drain stale-scope admission first; server stop/scope switch alone does
  not purge.
  Qwen uses `2*active` entries and `active*context` semantic weight. Physical active1
  page4/max_append64 proves prefix64 FIFO oldest miss/newer hit, purge2/128 + invalidated
  scope miss, and independent512-weight pressure: prefix320 hit1 while evicted prefix256
  makes prompt257 replay257; final purge2/448, repeat purge0, clean shutdown in
 179.12s. **Externally imposed resident page-pool pressure is now accepted:** a
  qualification-only owner pins real pages from the same finite pool around a cached
  prefix64. Original0.8B page4/max_append64 holds5952 pages, fills6144/6144, gets
  prelaunch Capacity without root mutation or vector/staging leakage, then after
  release reproduces the complete baseline logits exactly and retires all pages
  before clean shutdown in168.51s. One startup SIGTERM attempt is incomplete only.
  Minimal production diagnostics expose current prefix-cache occupancy/bounds and
  paged-pool allocated/idle/occupied/max/page-byte values. No cumulative hot-path
  pressure counters were added. External host/device OOM and future multi-checkpoint
  domain sets remain outside this checkpoint.
  **25 Nov typed compatibility/admission follow-up accepted (`2df8cbb3`):**
  original resident service/plan/source/geometry/numerical/port/storage identity
  is shared by snapshots and sessions; independent preparations cannot reuse state.
  Restore/fork validate source/service/capacity/complete-domain/lease generations
  and paged logical frontiers and publish through the same root swap. State-only
  lookup excludes the last token (prompt64 against cached64 replays64, correct
  output). Admit cache backing before native prep; bound retained token arrays
  plus one incoming prefix; charge actual variable cloned snapshot metadata
  alongside existing control allowance. Drop cache and backing before resident
  retirement. Physical fork/restore, paged/contiguous B1, scoped reuse/eviction/
  exact-length/HTTP and native HIP regressions pass. No new portable persistence
  or cross-owner/provider restore. Missing recurrent state still requires an
  earlier complete checkpoint/recompute, never a KV-only full hit. Exact gates and serving owner:
  [prefix design](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md#complete-domain-prefix-reuse-and-cow--memory-plan).

- **Source [ ] · L482:** Extend to other qualified resident layouts/providers and general
  compatibility/security/tenant store UX, disk capacity and
  restore-versus-recompute. Diagnostic portable checkpoints are not
  product cross-provider persistence.

- **Source [ ] · L486:** Add immutable source extents and bounded coalesced IO/materialization with stable logical tensor identity, genuine copy readiness and original IO/device reader leases.

- **Source [ ] · L487:** Protect encoded-but-unsubmitted/captured expert reads and generation ABA; support mixed-codec expert size classes under one byte cap, source-exact routing and hot-cache preservation.

- **Source [ ] · L488:** Add bounded PLE/Engram lookup rows and separately governed disk state/media tiers; fully resident execution must incur no mandatory IO or host cache dispatch.

- **Source [ ] · L489:** Test source-exact resident/streamed parity, short/corrupt IO, cancellation, safe victim refusal, SSD QoS and actual physical lifetime before eviction/free-space claims.

- **Source [ ] · L490:** Optional direct/async/platform IO needs equivalent semantics and explicit support; large memory-pressure/SSD experiments require approved hardware/source scope.

- **Source [ ] · L492:** Distinguish logical envelope retirement from driver allocator pages/pools, fragmentation, cross-process use and actual OS release. Driver VRAM/GTT usage/max counters are not reservations or immediately free bytes.

- **Source [ ] · L493:** Prove trusted teardown/recovery before reclaiming unknown-work handles or clearing a fence. Diagnostic service sync/readback permits inspection/exit only and cannot synthesize Ready, retire unknown events or authorize reuse.


### C — model-acquisition

Source: [.agents/plans/model-acquisition/TODO.md](../plans/model-acquisition/TODO.md#uncommitted). 16 literal markers.

Owning section: [Uncommitted](../plans/model-acquisition/TODO.md#uncommitted).

- **Source [ ] · L391:** Extend provider discovery beyond HF, GitHub repository trees and
  immediate local folders: release-asset browsing, recursive/component
  sources and object/OCI/ModelScope adapters where their actual discovery
  capabilities permit. Existing explicit acquisition routes remain.
  Preserve the separation of discovery/selection/immutable acquisition
  and execution. Fold the typed discovery operations into Service/Client
  during the scheduled PS-F1 work; this slice does not implement PS-F1.

- **Source [ ] · L399:** Extend advanced forced interactive/JSONL and aggregate component
  control over independently published original receipts; keep exact
  provider refusal and cancellation semantics.

- **Source [ ] · L403:** Canonical source-pull execution order (18 Oct decision): Qwen3.5 .8B/
  2B, Qwen3.8 27B; Gemma4 E2B/26B-A4B/31B, each exact chosen GGUF
  quants or indexed original safetensors; QwenImage2.1 original
  Diffusers components; Qwen3 TTS/ASR; Whisper; NVIDIA Canary and
  NeMo Parakeet; Qwen3.8 Flash-Next original plus separately sourced
  Q2/~3.5-bpw/Q4 quants and independently verified MTP/n-gram
  embedding banks. Do not guess literal Q3.5 quant tags or conflate
  runtime speculative n-gram with trained n-gram checkpoint tensors.
  Implement exact typed presets/component assembly and run real
  metadata-only then authorized actual payload/sidecar/checksum
  publication gates. DeepSeek V4.1 Flash and GLM5.3 Flash have an
  explicit NO PAYLOAD download hold; prepare metadata pipeline only.

- **Source [ ] · L415:** Extend the new bounded HF/GitHub Auxiliary-only --bundle to
  source-verified Diffusers model_index nested shard sets, ASR/TTS
  processors/codecs, NeMo archive streaming/extraction and
  release-specific recursive dependencies under one pin/manifest.
  Current --bundle is a user-selected subset and cannot claim a
  complete model/codec assembly, support auto-loading, or run without
  newly qualified source parser and license checks.

- **Source [ ] · L423:** Extend cloud profiles beyond the narrow qualified AWS FULL_OBJECT SHA256 object route: broader S3 partitions/compatible vendors/credentials/checksum algorithms, Azure latest/SAS/managed chains and per-object digest-map prefixes. Keep explicit version, caller-SHA and conditional FirstSeen contracts distinct; never infer immutable versions or trusted raw hashes from unqualified validators or multipart COMPOSITE checksums.

- **Source [ ] · L424:** Extend ModelScope only through separately qualified alias authority and redirect/CDN/mirror/credential profiles. Selected missing sizes now use exact pinned HEAD; no alias-to-commit authority was established from revision echoes, timestamps or file last-modified IDs. The current profile does not close broader parity or independently prove server revision/membership behavior.

- **Source [ ] · L425:** Measure and qualify native Xet fetch coalescing/chunk caching and any persistent native-prefix protocol. The current bounded per-intersection complete-signed-set reader has counted overfetch/refetch and no performance claim; native process interruption restarts a full transfer. Keep per-term/partial-xorb proof limits, fixed CAS scope and existing elapsed-time/HTTP-trailer boundaries explicit.

- **Source [ ] · L426:** Close remaining finite convenience/compatibility gaps: required sidecar/adapter/sparse-quant policy, bounded auxiliary/presets, mirror/endpoint/env precedence and gate/license diagnostics. Preserve explicit source authority/no silent numeric fallback and separate loader/runtime plans.

- **Source [ ] · L428:** Qualify any future v1 migration only after separate authorization and proven reader/process quiescence; current removal supports originally protected roots only.

- **Source [ ] · L429:** Extend cleanup only through separately qualified exact ownership/recovery protocols for dead retained staging/general orphans and any later eviction policy. Current exact-snapshot operation deliberately retains them and every stable lock inode.

- **Source [ ] · L430:** Any additional lazy/raw-path/mmap consumer must adopt managed descriptor/open ownership or remain externally quiescent during removal. Observed named cache charge is not a process-global final-close/physical-free-space attestation.

- **Source [ ] · L431:** Qualify additional filesystem pairs before extending the explicit allowlist. Different st_dev values alone do not prove independent backing objects for Btrfs subvolumes, overlay/FUSE or virtualized views; retain branch-specific root device/mount checks and complete inode/ancestry exclusion. No unsupported pair gains acceptance from generic mocks.

- **Source [ ] · L432:** Separately authorize any needed namespace-only hidden-bind/subvolume/overlay filesystem fixtures before mount operations. Real target-root/unselected inode aliases and hidden bind aliases in both directions remain NOT RUN; no host mounts, block devices, new privileges or live cache actions are implied. Current tests use already existing distinct filesystems only.

- **Source [ ] · L433:** Independently qualify any broader local layouts, renamed/unnamespaced roots, missing mount identities or new destination-root creation before exposing support. Keep explicit selection, retained descriptors, bounded topology work and existing cancellation/rollback limits; real import still needs user-selected source/repository/commit/files and copying authorization.

- **Source [ ] · L434:** Finish the finite provider/loader parity ledger beyond qualified HF/GitHub/HTTPS/OCI/GCS/versioned-S3/Azure/ModelScope and explicit local-HF import slices: remaining external-cache layouts/filesystems, additional model hubs, unversioned/broader S3/Azure/compatible profiles, native Xet and broader OCI profiles. Opaque serialization/plugin loaders remain separate runtime work.

- **Source [ ] · L435:** Continue explicit source/license authorization and trusted-digest versus first-seen provenance through additional providers/loaders; acquisition grants no license or loading support.


### C — model-execution

Source: [.agents/plans/model-execution/TODO.md](../plans/model-execution/TODO.md#uncommitted). 65 literal markers.

Owning section: [Next continuation — no live campaign](../plans/model-execution/TODO.md#next-continuation--no-live-campaign).

- **Source [ ] · L693:** Establish independent large-CUDA distribution/state accuracy (session task44)
  under its declared numerical contract. Three matching IDs/112 finite domains
  and CPU-logit NMSE0.124241/0.090048/0.043837 are diagnostic, not a post-hoc
  tolerance grant. Preserve exact small-model references and original failures.
  The existing large composition diagnostic now reuses the independently accepted
  source-call archive reader to measure full-vocabulary and all112 state-domain
  cross-profile error together; CUDA Conv3 is compared explicitly with the retained
  history tail of original Conv4, while recurrent/KV retain their logical mappings.
  Results remain `same_contract_reference=false`/`full_reference_acceptance=false`:
  no27B CUDA-contract oracle exists on l5, and the retained22,126,120,608B original
  archive needed for the physical rerun is no longer present on this host.

- **Source [ ] · L766:** Localize ROCm2B C4 warmup and C16/32/64 warmup/timed divergence (task39),
  without repinning expected IDs or attributing an unlocalized failure to kernels.

- **Source [~] · L768:** Close ordinary27B HIP HTTP504 and populated1K/2K references/serving (task11).
  The historical504 still predates resident75GiB routing, but the20 Nov exact-current
  liveness rerun is now blocked before HIP allocation by the X2 runtime closure, not by
  ZeroGravity serving: both installed clr7.2.4 roots require an LLVM22 library needing
  GLIBC_2.44 while the locked dev shell is glibc2.42. Exact `HIP_PATH/ROCM_PATH` does
  not bridge that ABI mismatch. The temporary reference-free HTTP probe compiled under
  the accepted opt3/codegen16/non-LTO test profile and private child-net isolation was
  accepted, but runtime loading refused before GPU allocation. X2 stayed at the exact
 274,448,384B/0% baseline and was restored to `b599db3`; probe/bundle removed. Repair
  the X2 ROCm environment separately before another27B/ROCm2B run. Update24Nov:
  process-local compatible loader restores actual ROCm SDK execution for all three
  models; see CURRENT_HANDOFF and CURRENT_BASELINE. HTTP/populated context
  qualification and missing approved 66-call/1K/2K references remain separate.
  R10 audit is complete and mixed; R11 remains staged/unlaunched. Review its older
  binary/budget before any fresh successor. Both context captures remain interrupted;
  the waived12GiB host-available threshold is not a current blocker.

- **Source [ ] · L784:** Continue genuine shared inter-session batching beyond current B8 decode/chunked
  prefill cohorts. Aligned prompt chunks up to the model's admitted chunk size share
  projection GEMMs while retaining private roots; B8 decode reuses the qualified B4
  stateful kernels as two groups. Dynamic grouping remains open, but do **not**
  resurrect the rejected global-active/native-B16 experiment as the next step: a
  same-path0.8B B16 measurement was slightly worse than two B8 groups
  (78.389 vs79.380 tok/s), while2B B16 regressed catastrophically (~44.9s/~42.0s
  warm waves). `MAX_ACTIVE_PER_WORKER=8` and native4|8 therefore remain deliberate
  until a materially different architecture/measurement justifies revisiting them.
  Bounded queueing already handles larger offered populations without widening the
  resident/native ceiling: same non-LTO2B47+3 run stayed exact/native-width8 at
  offered8/16/32 with66.24/68.10/69.06 output tok/s respectively;16 and32 are
  simply two/four queued B8 groups, not hidden B16/B32 execution.
  **21 Nov mixed-prefill grouping candidate rejected.** Current source already admits
  reduction-compatible mixed prompt chunks (for example48/49) into one native B8 and
  shares projection/GDN work, but FlashAttention only batches consecutive equal-row B4
  groups. A temporary source-neutral experiment kept scheduler/fairness/publication
  order unchanged, stably clustered only the private physical lanes by prompt-row count,
  restored logical session/readback order before publication, and let the existing B4
  attention kernel consume every equal-row quartet with per-lane fallback for leftovers.
  It added no GPU allocation or kernel. The exact public-SDK interleaved
  [49,48,49,48,49,48,49,48] +3-output cell remained singleton-exact and native width8,
  but matched opt1/codegen64/non-LTO measured299.985ms on unchanged source versus
  324.231ms and313.585ms with the candidate (~8.1% and~4.5% slower). The Qwen-specific
  wiring/probe was removed, but the allocation-free lane regroup/equal-group primitive is
  retained in `performance_candidates::LaneRegroupPlan` for Qwen2B/27B, Gemma4 and other
  shapes. Dynamic grouping remains open; do not select this candidate for the measured
  .8B cell, but do not treat that loss as a global-model rejection. Move next to the admitted populated-context
  ladder on L5:4K first, then8K/longer-fit cells, reusing the existing64-row contract.

- **Source [ ] · L813:** Optimize measured CUDA2B/HIP hot paths and run controlled comparisons after
  relevant correctness. Existing short eager/direct-API rates are not general
  HTTP/context/graph performance or proof of vLLM superiority.


Owning section: [Current real-model feedback — items2/3](../plans/model-execution/TODO.md#current-real-model-feedback--items23).

- **Source [ ] · L1266:** Resolve ROCm2B batch-dependent output mismatch. Retained
  `qwen-rocm-benchmark-3gteresx/vllm-2b-summary-r1.json` confirms C4 warmup
  wave0/request_index3 differs, despite0/8 timed mismatches. C16/C32/C64 have
  2/32,2/64,6/128 timed mismatches, plus1/1/3 warmup mismatches. Expected
  [95726,26516,220], actual[95726,98019,271]. Warmup failures count; earlier
  “C1/C4/C8 match” shorthand was incorrect. Original summaries/logs unchanged.
  Failed run/source bytes/shutdown/original retirement retained. Cause unlocalized;
  not established as a ROCm kernel bug. Do not repin expected IDs or count these
  cells as accepted matched speedups.

Historical24GiB-total native sweep; output tok/s including prefill, offered clients.
Resident27B75GiB results are separate under signed`d16f096` below:

| C | HIP0.8B | vLLM0.8B | HIP2B | vLLM2B | HIP27B | vLLM27B |
|---|---:|---:|---:|---:|---:|---:|
|1|12.51|57.81|6.85|34.14|0.01243|3.85|
|4|12.28|79.12|6.96|60.23†|not run|7.18|
|8|12.14|125.70|6.86|74.85|not run|9.25|
|16|12.02|140.86|6.83|86.51†|not run|10.74|
|32|12.07|150.25|6.77|92.56†|not run|11.72|
|64|12.01|154.04|6.77|95.35†|not run|12.07|

- † Warmup or timed output mismatch; whole cell is not an accepted matched comparison.
- Same canonical47 input/3 greedy outputs/model, context1024, one warmup and two
  timed waves/cell. Both active limits8; above8 queues. Native physical batch1;
  vLLM actual peak-active/batch width uninstrumented.
- Native raw-text SDK delivery vs vLLM token-ID direct API; native CPU-source
  arithmetic vs stock ROCm BF16 execution. Not bitwise equivalence/full qualification.
- Native27B default24GiB TOTAL (including4GiB context) streams weights; vLLM uses78%
  of96GiB and loads50.22GiB weights. Not resource-matched. Native small scopes
  overlap runtime acquisition; device-free probes overlap part of27B. Exploratory.
- Load timers native/vLLM seconds:0.8B19.54/183.41,2B26.78/187.11,
  27B111.79/209.05. Different boundaries, not matched process cold starts.
- Native summary: `qwen-cuda-regeneration-tDW0EJ1I/hip-native-benchmark-summary-r1.json`.
  Runtime/results/audits: XDG state `qwen-rocm-benchmark-3gteresx`,
  `vllm-{08,2b,27b}-summary-r1.json`. All GPU owners retired; no active campaign.
  Benchmark helpers release-built/executed; subsequent assembled CPU gates passed
  (`composition-final-gate-r2.log`, `budget-final-gate-r1.log`).
  Reader preallocation repair passed and landed in`4f1e827` with its assembled
  final gate and ownership/dependency review.


Owning section: [Ordinary27B — retained qualification chronology](../plans/model-execution/TODO.md#ordinary27b--retained-qualification-chronology).

- **Source [ ] · L1314:** Complete actual27B ordinary HIP/SDK/serve, not the finite two-position route.
  Authenticated `Qwen/Qwen3.8-27B` geometry now drives the same ordinary template:
  64layers,112domains, untied head,851text roles/18shards. Finite CUDA profiles
  remain closed; source geometry grants no execution or numerical acceptance.

- **Source [ ] · L1318:** Qualify bounded weight streaming and source/physical final readers.
  Whole-source BF16 storage is priced before upload; use existing source-page
  transport when resident weights plus workspace/roots/native owners exceed the
  default24GiB total including4GiB context. Explicit residency uses the separately
  admitted75GiB total; host ledger remains16GiB. Original
  source extent is separate from resident allocation; no float kernels changed.

- **Source [ ] · L1324:** Independently audit the original CPU capture before native comparison.
  Existing approved source/image,66 genuine calls/two repeats, full64layers,
  fresh47/48/49/50 and uniform/ragged512→514. Capture completed:66 calls,
  19848 records,22126120608 raw bytes; contemporaneous foreground/group/container/
  EOF retirement recorded before owner receipt. Independent audit now passes
  all6 cases/6533182464 float words/851 roles, full digests, natural feedback and
  repeats. Accepted manifest`f226ad21`; raw`d9690f46`. No HIP parity, serving or
  CUDA-oracle claim follows. Accepted archive staged on x2 with full stream hashes.
  NativeR4 observed child exited0:66calls/6533182464 exact words, full vocabulary,
  natural feedback, independent roots and source/native final readers independently
  audited in `native-observed-reviewed-r4.json`. The supervisor then failed its
  stale descriptor-proxy PID/executable guard, before x2 rebooted. Observer-free
  never started; original terminal/results are absent. Preserve this failed
  campaign and limited observed acceptance; no full-R4/serving acceptance.
  Observer-free-only continuation keeps frozenR3/references; no observed rerun.
  Fresh guard pins boot/PID/starttime/executable without changing device/KFD/busy
  or12GiB checks. R6 staged but superseded unexecuted after
  review: mainPID0 did not ensure descendant retirement; post-start errors could
  skip watcher attachment. Watch`566a9940` cancelled. R7 reviewed/fixed/staged;
  pure/output controls and four stubbed-OS failure injections pass: launch
  timeout, receipt failure, transient status and interrupted wait. Observation
  survives these errors; signals stop only the exact owned invocation; attempted/
  indeterminate scopes are not labelled unrun. R7 manifest`730bcdeb`; watch
  `e89ad3c8` succeeded. Fresh guards/pins/unit/path checks passed with13650759680B
  available. Observer-free R7 launched2026-11-05T12:41:41Z, invocation
  `a31ca21457a24796ad21fb1ad0e3798e`. Only `state-parity`, unchangedR3/reference.
  Original terminal2026-11-05T14:37:14Z proves nonce/invocation, absent owned
  cgroup/KFD[]/busy0 and no supervision errors. Independent
  `native-state-reviewed-r7.json` passes all66calls/3137737728 state-logit words,
  611450880 KV-tail words, independent roots/natural feedback/final owners.
  Job2666 completed; monitor2667 stopped after retrieval/audit. R4 supervisor
  failure and missing original terminal remain; no full-R4 acceptance. Do not
  rerun observed numerics, duplicate launch/restage R7 or revive R6.

- **Source [ ] · L1357:** Run actual-source admission, full-vocabulary/state parity, observer-free
  execution, cancellation/replay/final-reader and ordinary serving checks; then
  the complete assembled gate. Host tests/strict feature checks pass15 tests,
  including retained finite-source boundaries and exact managed manifest.
  Two earlier host failures (stale helper argument/new frontier assertion) are
  retained and corrected; call-free frontier stays0, runtime calls own extents.
  Evidence: XDG state `qwen-ordinary-large-rHMls4mk`; implementation integrated
  by`4f1e827`, with HTTP/context exceptions preserved above.

- **Source [ ] · L1365:** Finish additive BF16/F32 GDN source storage qualification. Canonical host
  and x2 hostR2 exposed the same exact-type refusal: all48 original large-source
  `A_log` and GDN norm tensors are BF16; small-source F32 remains required.
  Shared CPU-source GDN descriptors now accept both independently, retaining
  original dtype/bytes and exact widening through existing upload; CUDA's F32
  contract stays closed. Model-source validation still requires its pinned types.
  Shared descriptor/ordinary-plan/storage regressions and strict checks pass;
  R7 release diagnostics/SDK built, but actual-source final-reader test failed
  on the tokenizer's old single-source pin. R6's test-helper type error remains.
  Tokenizer JSON differs only by seven added-token entries (33 total; max21B):
  source-specific BPE/automata accounting now shares the same authenticated
  NFC/Split/ByteLevel machinery and global owner; original26-token pricing stays.
  R9 assembled validation passes:22 tokenizer plus8 owner-accounting tests per
  exact source, strict HIP/CUDA consumers, release diagnostics/SDK and actual27B
  canonical source/plan/tokenizer/final-reader test. Small-source pricing stays
  unchanged; R8's incorrect special-token test expectation remains as a failure.
  Canonical514/active2 plan streams53786705920B original weights; host14720655712B,
  physical device15439853568B including4GiB context; estimates, not reservations.
  Repaired binariesR2 frozen unqualified. x2 host-capacityR3 passes all28 cells:
  contexts512/1K/2K active1/2/4/8 admitted as estimates;4K–32K refused under the
  original host/device caps. Source recheck and exact-invocation idle retirement
  pass. Frozen binariesR1 remain unqualified and predate both repairs.
  x2 hostR1 failed before source IO on noclobber lock opening; R2 source refusal
  retired its exact invocation/cgroup with KFD empty; both were host-only.
  Independent1K/2K original capture was interrupted by SIGTERM, child137; owned
  foreground/group/container/EOF retirement is recorded. Partial archive remains
  unqualified:104calls/3888records/all104 digests were the target, not a result.
  Host-private successorR2 preserved byte-identical inputs and R1's missing
  original-name absence evidence; it also received SIGTERM/child137, after11/104
  logged calls. Cleanup recorded; both partial archives remain unqualified.
  No active capture or accepted populated-context reference. A successor requires
  fresh identity and reviewed supervision. Shared scopes preserve small-model
  1K–16K and add large1K/2K schedules. R10 passes19 host reader controls/strict
  checks and release assembly; frozenR3 production bytes equal accepted hostR2.
  Capacity/refusal and reader preparation do not qualify actual contexts.
  Sequential C1 HTTP JSON/SSE/disconnect/replay coverage is authored separately
  from concurrency; existing population scopes stay unchanged. R11 stopped on
  a test-only constant-assert lint; runtime guard corrected. R12 strict/release
  assembly passes (1 host test,8 physical scopes ignored); SDK-onlyR4 frozen.
  Only HTTP qualification support differs from frozenR3; production and native
  example bytes are unchanged. No new HTTP physical acceptance.
  R5 lifecycle/SDK/sequential-HTTP campaign and terminal retrieval/audit are
  prepared only:13 fresh scopes. Its original full-R4 gate cannot pass after
  interruption. Successor R8 consumes limited observedR4 + accepted observer-freeR7
  honestly; same nativeR3/SDK-onlyR4 and deadlines/limits. Exact-owned supervisor
  failure controls and attempted/indeterminate/unrun runner controls pass;
  manifest`e8a35f90`, never staged/launched. Review found inter-case descendant,
  signal-handler lock and unit-name signal races. R8 preserved; R9 preparation
  adds case-cgroup checks, lock-free flags and pidfd-bound cancellation. Eleven
  ownership/four supervision controls pass; independent review found no launch
  blocker. Fresh exact guard/pins/paths passed; R9 exclusively staged and launched
  once2026-11-05T16:20:39Z, invocation`26c8c471c5f44b63896052bae63d596e`,
  nonce`9753bbec952d432abcf9562a33ddf8c8`; manifest`05e6cd11`, supervisor2729,
  monitor2730. SDK-complete/disconnect and healthy/session-known/snapshot-known/
  pending-known/readback-known/snapshot-readback-known exited0 with pass markers.
  HTTP-sequential failed101/HTTP504 at `qwen_hip_http.rs:98`, unchanged180s deadline;
  303.74s is cell duration. Stable live snapshot binds exact invocation and the
  HTTP after-boundary runner-only cgroup/KFD[]/busy0. All13 scopes then completed;
  independent retrieval/audit verifies12 semantic scopes plus HTTP101/504,
  authentic original retirement and no supervision errors.52 ordered case events/
  26 runner-only boundaries checked; indeterminate/unrun empty. Disposition:
  `ordinary-semantic-disposition-r9.json`. Original auditor's clean-supervision
  predicate also required semantic process success; supplemental disposition
  separates successful retirement from HTTP failure without changing old bytes.
  Staging log's inherited uppercase R8 labels are stale; filenames/hashes are R9.
  Never manufacture R4 terminal evidence. Retained-service bytes include state/
  scratch; do not confuse them with weight residency.
  Main now implements shared strided projection output/grouped partial windows
  for the concrete HTTP failure. Float operations/reductions/BF16, page/full-K,
  owners/cancellation and budgets are unchanged; all direct/prepared callers
  updated. Eight host mapping/status/scratch/extent controls and strict HIP/CUDA/
  Vulkan consumers and corrected R14 release assembly pass. Preserve R13's
  test-only integer-inference failure. FrozenR5 executed in R10: all15 scopes
  attempted,14 exited0 and HTTP101/504 retained. Logs report66 observed plus66
  observer-free calls, zero mismatches; independent retrieval/audit remains open.
  Original terminal records retirement for invocation`6448edba84244c1b9eb339908a7a2618`,
  nonce`42cfc1bc2aa8407ba8b1ceb07143254c`, owned cgroup absent/KFD[]/busy0;
  output errors include `BrokenPipeError(32, 'Broken pipe')`. No clean-supervision,
  whole-campaign or numerical acceptance before independent disposition.
  R10 is finished, not live; never restage/relaunch or overwrite its artifacts.
  Grouping did not resolve HTTP504; localize measured latency without changing
  deadlines or budgets. Row grouping is not cross-session native batching.
  No measured speedup, populated-context acceptance, current full gate or signature.
  Owner requires shared, additive capabilities—not per-model forks.

- **Source [ ] · L1449:** Complete independent CUDA references on l5; Main owns implementation and
  execution, no new or resumed subagents. Authenticate runtime/provider/source/kernel identities; fresh
  captures do not replace missing legacy executable authority.
  XDG run `qwen-cuda-regeneration-tDW0EJ1I`: exact RTX3060 UUID/SM86, driver595.91.07;
  original retained image passed a CUDA tensor probe. Runtime-addressable memory
  is6088359936B, distinct from physical6GiB; initial equality assertion failed and
  is retained. Upstream vLLM image then failed LLM import on CUDA13 torchcodec.
  Existing CPU-codec image`f57d77f5` (no installation/download) runs both0.8B/2B:
  two actual47-token greedy requests/model produce `[264,264,264]`; source hashes/
  identities before/after and original foreground/group/container/EOF inspected.
  Earlier controller mount exposed guest-writable CID/receipts; review limitation
  retained with supplemental current-name absence, never replacement receipts.
  New ownerR4 mounts only payload/cache, keeps control files host-private and
  independently checks the original container name after cleanup.
  Torch2.13/cu129, vLLM0.31, Transformers5.17, Triton3.7.1; eager/V2/FA2/Triton-GDN.
  Full-vocabulary R1 refused callable serialization; R2's FP32-only assertion
  rejected native BF16. Deferred async exception reporting masked that first
  error as uncleared pending state, not a proven hook bypass/forward overlap.
  R3 snapshots public `compute_logits` native returns and actual input buffers,
  defers CPU drain, returns the same object and exactly restores hooks/methods.
  No head dtype, arithmetic, async or serialization-security changes. Three
  CPU-only controls pass; both models'48calls/16requests independently audited:
  fresh47–50 uniform/alphabet, two repeats, genuine feedback, all248320 vocabulary
  words/call,11919360BF16 words/23838720rawB per model; exact repeats/source pins/
  foreground-group-container-EOF retirement. Raw08`36350f39`,2b`f0b70f7a`;
  `full-vocabulary-{08,2b}-reviewed-r3.json` are discovery-only acceptance.
  Both genuinely unobserved16-request runs independently match public outputs
  and termination, with exact source/options/retirement verified:
  `unobserved-{08,2b}-reviewed-r1.json`. No plain full-vocabulary/state-bit claim.
  Bounded async transport passes host and independent actual-CUDA native-bit/
  stride/mutation controls:40MiB GPU arena +24MiB minimal snapshots,128MiB pinned
  host; nonblocking producer, independent GPU/host retirement. Both expanded
  captures completed and retired; `expanded-{08,2b}-reviewed-r1.json` audit every
  archived byte (5925722312 /10564249800B), all24 original layer/deferred-add
  boundaries and4032 physical state snapshots/model. Captured valid prefixes
  preserve continuity/repeat bits; live views are disjoint. All320 original text
  parameters associate with actual loaded packing/casts, and parameters/buffers
  match before/after. This producer casts18 original F32 GDN norms/model to BF16;
  native source contracts unchanged. Full vocabulary equals R3, public output/
  termination equals unobserved runs. These expanded captures are not full-reference
  passes: they omit actual context slot mapping, owner-boundary mutable metadata
  and classification inputs; consumer successors below extend that coverage.
  Constructor buffers are not independently regenerated.
  KV layout is head×token×(K256|V256), not a leading K/V axis. Fresh Mamba backing
  is invalid history, not assumed zero. Producer/native CUDA use history3;
  CPU/HIP history4 is separate. Slab padding/plain-internal invariance remain
  unclaimed. At this expanded-capture stage CUPTI was inspected only; later
  standalone lineage diagnostics below do not grant model-wide ABI, native CUDA,
  matched performance or later roadmap acceptance. R1 review found incomplete
  chunk-storage attribution, metadata-reference provenance and lifecycle order,
  not capture corruption. R2 strengthens all three; both actual metadata archives
  and9 adversarial controls pass; both full R2 audits passed. Review then found
  inventory subview order was not linked to archive logical offsets. R3 fixes
  that link and rejects a coordinated descriptor/inventory swap: both metadata
  archives and10 adversaries pass. `expanded-{08,2b}-reviewed-r3.json` rehash both
  unchanged native/vocabulary archives, bind792/1334 chunks and explicitly reuse
  pinned R2 byte/layer/source checks. R1/R2 remain immutable; current scoped
  acceptance is R3, not exhaustive effective-state/reference/native closure.
  Read-only R3 review found no remaining concrete order hole; not reexecution.
  Actual-consumer observer captures KV/context mapping, conv/recurrent arguments,
  gather/mask/scatter and classification CPU/GPU inputs;12 real-Torch CPU controls
  pass. 08 consumerR2 completed48calls/37848records/6873374472B with original
  foreground/group/container/name/EOF retirement; vocabulary/public outputs match.
  Independent08 consumer auditR3 now passes all48 calls/8432 events, actual
  classification/counters/mappings, conv mutation and gather/mask/chunk/scatter
  bytes/order. Earlier audits wrongly treated padded GPU schedules as active CPU
  lists and prompt progress as total decode progress. Source-derived corrections
  check full padded allocations/roles, not weakened expectations;19 adversaries
  pass. `consumer-08-reviewed-r3.json`; failed auditors/logs remain immutable.
  2B consumerR2 failed at step28 after9 public requests; partial5987762129B and
  original cleanup retained. R3 removed duplicate chunk-return copying but failed
  at step1. Both original tracebacks identify host-ring admission, not GPU or
  record-budget exhaustion. Neither failure has a complete archive/contemporaneous
  GPU-after receipt; later idle observations never backfill those omissions.
  GPU retirement was already independent of disk work. Corrected transport splits
  GPU snapshot admission from coordinator-owned host admission/copy; host leases
  retire after raw consumption, record credits after bounded manifest writes.
  Drain acknowledges both GPU and exact host retirement. First failure is latched
  before diagnostics; uncertainty fences/quarantines before logging and survives
  query/close races. No producer waits, async/options/cap changes or extra temporaries.
  Fresh2B R4 completed48calls/38102records/11209912072B; all original foreground/
  group/container/name/EOF retirement independently verified, GPU before/after41MiB.
  Full audit verifies source bytes, all24 layers/4032 states/8432 consumer events,
  exact vocabulary/public outputs, masks/conv/scatter and all transport frontiers.
  `consumer-2b-reviewed-r4.json`;288 real scatter links plus7 adversaries pass.
  GPU transport peak11034368B, host90827008B; final used/padding/pending0, no
  failure/unknown/quarantine. Limits remain40MiB GPU+24MiB minimal/128MiB host.
  Transport controls:24 host scopes/20000 allocator operations/600records;
  actual CUDA9 native-bit/stride/mutation records and3 stalled-writer records.
  Latest `tensor-archive-r6.py` / `expanded-consumer-observation-r7.py` fixes a
  subsequent minimal-error publication race with deterministic interleaving and
  callback-fallback controls. Successful GPU/producer paths are byte-identical;
  reuse physical success evidence explicitly, no model recapture or physical
  uncertainty claim for that delta. Original clean R4 capture remains unchanged.
  `consumer-boundaries-reviewed-r5.json` binds both scoped audits and controls.
  Raw K/V candidateR8 and audit bodyR4 now observe actual entry arguments and
  compare logical page mutation through the existing transport. Both actual
  layouts/24 adversaries and original-once/same-return wrapper controls pass;
  no new model execution, backing-padding or complete effective-readset acceptance.
  Native callback recorder/offline typed lineage/checked ELF decoder assembled
  separately as qualification support. Runtime-compatible build replaces the
  failed host-libc probe; all failed bytes/logs stay. R3 repairs rejected nested
  calls incorrectly popping outer frames;15 native host scopes/400 concurrent
  calls/eight wire adversaries pass. No callback CUDA/GIL/file IO/capacity waits.
  Standalone RTX3060 R3 independently verifies13 primitive cases/launches, three
  public-edge-associated executable images,5544 callback records, original
  foreground/group/container/name/EOF retirement and no inter-case synchronization
  in its driver trace. Cubin-derived extents match eight successful parameter
  queries plus three terminal invalid-index responses;34 metadata/eight query
  adversaries pass. `cuda-parameter-lineage-reviewed-r4.json`. Original CUDA-info
  metadata has two explicitly checked link formats; retain R1's decoder refusal.
  Earlier R2 control staging waits and unload-fixture failure remain recorded.
  Independent constructor regeneration now passes for both source configs:
  `constructors-lineage-reviewed-r3.json`,268435488 fresh original CUDA bytes,
  all30 named buffers/model before/after (25 unique,5 aliases/phase), complete
  fresh archive/source/config and original retirement. Accepted consumer raw-byte
  audits explicitly reused; no observed tensor bytes supplied as constructor input.
  Its24 launches/10 images have typed lineage, but **zero captured arguments**:
  producer-version129 was unsupported. These24 ENTRY gaps are permanent for R3.
  Earlier constructor R1 missing-config-context and R2 enum-check failures stay;
  both precede kernels and lack contemporaneous GPU-after receipts.
  Native argument recorder `cuda-lineage-r6/`, approved-runtime buildR5, now
  supports witnessed123/128/129 metadata, live typed handles, declared host extents,
  packed extra/Ex attributes and explicit unmarked threads.32 native scopes,
  400 concurrent calls,14 actual schemas,166 malformed metadata cases and8 wire
  adversaries pass on CPU; source/binary pins and original retirement inspected.
  Binary`22a8dcaa2bc33f6e96a5bb141c4f60a0631b3ff96999a78d682f9730b8309f5f`.
  Initial native parser refusal remains. No GPU/model run of the new recorder,
  worker bootstrap/event attribution integration or actual GPU argument acceptance.
  Candidate `argument-wire-r1.py` still points to R5 readers; prepare/test an
  explicit successor, not an in-place rewrite of executed capture/audit inputs.
  Paused here by owner; no next campaign launched. Resume combined model-wide
  argument/image observation, effective-state read/write and recurrent-axis proof,
  then native CUDA/serving. Native CUDA history3 already exists; do not impose
  CPU/HIP history4. No aggregate-field/model-ABI/full-reference/native acceptance.
  No retained package found in the inspected readable local/remote scopes;
  five local container housekeeping paths denied.
  Exact2B cubin and original FLA/causal-conv/FlashAttention qualification remain
  unavailable. No CPU substitution or source repin; accepted new discovery is
  not full CUDA reference or legacy-authority acceptance.


Owning section: [Next end-to-end milestone](../plans/model-execution/TODO.md#next-end-to-end-milestone).

- **Source [ ] · L1592:** Extend populated contexts beyond accepted0.8B/2B HIP scopes to remaining
  CUDA/general27B routes; retain full-logit/state truth, cancellation and physical
  ownership at actual extents. The older32K refusal was a pre-streaming capacity result;
  current public2B32K load is admitted; execution is now localized to a reproducible
  >600s first-response performance boundary rather than an indeterminate external kill.

- **Source [ ] · L1597:** Extend/qualify serving concurrency through C1..C64 and general27B/CUDA;
  preserve missing-source/kernel/runtime refusals. Offered C64/active≤8 singleton
  execution is only a baseline, not native-batch acceptance.

- **Source [ ] · L1600:** Measure matched vLLM workloads as each implemented path passes its relevant
  correctness/capacity checks; do not wait for the whole roadmap or batching.
  Match workload/settings/concurrency, report losses and limits. Unqualified
  experiments stay exploratory; no superiority claim without matched measurements.


Owning section: [Deferred until Fabric and model/context correctness are complete](../plans/model-execution/TODO.md#deferred-until-fabric-and-modelcontext-correctness-are-complete).

- **Source [ ] · L1607:** Owner requirement: independently configure queue depth, active admission,
  batch members and per-step token budget; enable genuine continuous batching,
  including all eligible admitted work when it fits. Remove the universal
  eight-session/singleton policy ceiling, not physical/source/kernel safeguards.
  Reuse shared cohorts, original flights/roots and the arbiter. Cross-session
  kernels/state mappings and partial cancellation must work before promotion;
  no metadata-only batching or silent relabeling of serial work. This is queued,
  not part of the current populated-context correctness implementation.


Owning section: [Current physical checkpoint — 31 Oct](../plans/model-execution/TODO.md#current-physical-checkpoint--31-oct).

- **Source [ ] · L1625:** Owner30Oct explicitly resumes Qwen ROCm (HIP) on `pvl-x2` independently
  of wider CUDA reference gaps; approved2B/9B/27B model downloads into canonical
  XDG cache are allowed if needed. No subagents, source substitutions, SDK
  downloads or device-privilege changes. Current27B finite source/natural reports
  pass exact full64/fullV/all112-state with supervised exit/retirement in signed
  `825ade8`. Ordinary production/serving and general27B contexts remain open;
  bounded small-model HIP results follow below.

- **Source [ ] · L1632:** Implement ordinary HIP through shared operators/physical owners, not a
  backend flag on the CUDA plan. Declare actual numerical/storage contracts;
  generalize real model geometry beyond24 layers/42 domains for27B. Preserve
  source-priced admission, independent roots, flights and physical retirement.


Owning section: [Ordinary HIP continuation — 31 Oct](../plans/model-execution/TODO.md#ordinary-hip-continuation--31-oct).

- **Source [ ] · L1639:** Generalize actual geometry/backend execution for27B. Finite27B still
  pins2 positions/112 domains; it is not the ordinary small-model source path.
The former0.8B/2B populated-context continuation is complete in`8ffb511` below;
its1K–16K native/SDK/HTTP acceptance is not reopened by the27B extension.
[Numerics](../plans/numerics-and-context/TODO.md) retains independent evidence.


Owning section: [Ordinary Qwen execution checkpoint — 27 Oct](../plans/model-execution/TODO.md#ordinary-qwen-execution-checkpoint--27-oct).

- **Source [ ] · L1665:** Qualify `.8B` then `2B` full model, cached continuation, faults, shutdown
  and exact resource fit before enabling an ordinary serving route. Long-context,
  CPU, HIP and Vulkan cells remain independent gates.


Owning section: [Current owner direction — 26 Oct](../plans/model-execution/TODO.md#current-owner-direction--26-oct).

- **Source [~] · L1671:** Every existing/future registry target follows the shared
  [correctness policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md): declared
  per-op accuracy, pinned independent task/model quality, separate determinism
  and exact source/state/physical ownership. Registry metadata is no execution
  or model-access authorization; unsupported adapters remain unqualified.

- **Source [ ] · L1676:** Implement/qualify missing full-model/context/backend cells, beginning
  .8B47–50 then genuine long context on CPU/CUDA/ROCm/Vulkan. ROOT coordinates
  exclusively GPT-6.1 Sol xhigh lanes. Older Pi/Astra assignments and performance
  sequence below are superseded. The later30Oct mission resumes independent ROCm
  and correctness-gated timing; older blanket deferrals below are historical.

Historical24Oct: CLI and shared model units are integrated; Pi implements/executes,
Sol coordinates/reviews/merges, Astra designs/reviews architecture and math.
Local source21 shared state-certificate preparation passes the complete1793 CPU
gate, combined strict, five readiness contracts and optimized release build.
Current physical23/full2Bmath and both .8B/2B API/HTTP pass ROOT review;
current .8B/2B C1/C4/C8 singlepass rate AND wall wins are accepted. These
finite scopes do not grant fullmatrix/generalparity. Source20 x2's complete
shared HIP unit passes below. Independent Qwen natural feedback and learned
Gemma PLE hit/transfer coverage remain open; next whole-unit design proceeds in
parallel with local .8B→2B benchmark work. All78 signed commits are complete.
Latest user direction resumes all tracks now: separate Pi Qwen27B/Gemma4/
Vulkan/HIP/queue lanes alongside external C16 correction. C32/C64 follow shared
queue acceptance; physical jobs and quiet timings retain coordinated ownership.

Latest owner merge direction: complete the current Qwen27B/Gemma4/HIP/Vulkan/
queue units to a tested, mergeable checkpoint, assemble and reconcile shared
source, then integrate into main and retire completed checkouts. Keep original
reference roots while current checks use them. Broken source or a draft
controller is not a merge checkpoint; preserve pending physical scopes honestly.


Owning section: [H/G/V physical checkpoint — 25 Oct pass 3](../plans/model-execution/TODO.md#hgv-physical-checkpoint--25-oct-pass-3).

- **Source [~] · L1705:** Three passes executed on pvl-x2.
  Root causes of passes 1-2 fixed and verified on hardware
  (`06b89da` E0308, `c217c35` V parents, `e6ab074` census,
  `3941a3c` Gemma envelope). Pass 3: builds/admins/binds all PASS;
  h-known-qwen-reload + h-qwen-final-reader-unknown PASS (full
  semantic closures); three real failures preserved
  (h-gemma-feedback-unknown: session-state identity/policy/fence
  assert + `scope closes only between completed proposals`;
  g-resident: parity row-upload fixture contract vs legitimate PLE
  row dedup; v-resident: adapter validator requires a false-permit
  field the producer never emits — physical case itself passed);
  19 cases stopped as dependents. No product defect established
  (qualification-gated paths).


Owning section: [Current shared source20 hardware checkpoint — 24 Oct](../plans/model-execution/TODO.md#current-shared-source20-hardware-checkpoint--24-oct).

- **Source [~] · L1721:** Qwen natural2-position independent original comparison and Gemma learned
  PLE row-hit/H2D/full-state scope, retaining existing quotas/owners. ROOT reviewed
  Astra's complete next-unit design; two isolated Pi implementation/controller
  preparation lanes active, no GPU/reference execution before review. Qwen old
  teacher capture requires independently verified original fullV/prior/source
  join; otherwise fresh natural reference. Gemma reuses its genuine natural
  matrix and adds an actual-hit full35/fullV comparison plus final-owner scopes.
  No new public
  serving, source21 x2 artifact, general-fit or speed grant from source20 fixture.

- **Source [ ] · L1730:** Gemma PLE twofixture source draft and prepared controller need corrective
  review before merge/physical work. ROOT finds diagnosticD2H exactly1B gate
  instead of positive and regressed dataFD/bounds. Original valid source20
  math/lifetime results unchanged; new all-hit/final-reader scope unexecuted.


Owning section: [Qwen27B and Gemma4 optimization audit — 24 Oct](../plans/model-execution/TODO.md#qwen27b-and-gemma4-optimization-audit--24-oct).

- **Source [ ] · L1738:** Close isolated source113 as one checked model unit, then actual x2 source/
  state/fault/lifetime qualification: Qwen full64/all112, Gemma resident20/all35/
  fullV/all15KV and observer-free natural feedback. Grouped isolated CPU/strict
  checks PASS:5strict configurations,907CPU library tests/2comparators,46explicitly
  ignored cases. Exact source113/P1/P2 and original400v4 base remain unchanged;
  contextual410 continuous/compiler reconciliation is reviewed and affected
  strict/166boundary/7compiler-owner checks pass with all jobs closed;21physical
  cases explicitly ignored. Later RMS3/source6 excluded. Gemma's finite actual
  Resident20 and Qwen full64/armed-producer fault results follow below; Qwen's
  final Pending/Snapshot reader fault coverage is now closed on frozen469 below.
  Keep current C8 assembly separate.

- **Source [ ] · L1749:** Reconcile frozen models113/P1 hooks and Gemma final-feedback fix with current
  shared CUDA readiness source, preserve arithmetic/backend boundaries, perform
  affected assembled checks and final complete gate before model merge acceptance.

- **Source [ ] · L1752:** Qwen27: qualify natural and temporal decode/prefill, residency/admitted
  prefetch, packed projections, eligible optimized GEMM/attention/recurrent GDN,
  hybrid prefix checkpoints and serving through shared engine primitives.
  Current native route requires streamed weights and finite teacherfrontiers0/1;
  shared64-lane CPU-order BF16 dot is not TensorCore/BLAS. Preserve source/cast/
  reduction profiles rather than inheriting small-model CUDA permits.

- **Source [ ] · L1758:** Gemma E2B final-reader ownership: source466 review finds Session/Snapshot
  drop `loaded` before final committed feedback's independent12-byte Output
  lease. Native/modules/managed-source guard can retire before a true final
  feedback release refusal. Pending already has safe ordering. Isolated Sol
  fix+fixture unit authorized: place `loaded` after inner+feedback; Session/
  Snapshot × healthy/exact final Output-lease refusal, Weak-only diagnostics and
  original actual service/native/source/quarantine owners. Preserve frozen466,
  completed Qwen P1 and readiness sources. Frozen469 ten-path fix+fixture passes
  grouped6control/4probe/all-target strict checks; independent Sol review and ROOT
  complete source/control/cost/archive review pass. ROOT authorized one bounded
  fresh admin/offlinebuild/four-case unit. Admin33537/offline GPU-free build73520
  CLOSED0; first Session-known28952 FAILED_CLOSED at semantic verifier's exact
  `device_with_six_roots_bytes` formula after native child exited0. Actual groups/
  one-reap/fullEOF/source35FD/cache-parent closure healthy. ROOT and independent
  Sol identify verifier-only omission: greedy12336B+six256B alignment guards
  missing from both exact expected totals; production sums/caps are correct.
  Corrected local verifier6controls PASS; new saved Session-known revalidation
  PASS without GPU replay, original FAILED receipts unchanged. ROOT reviewed
  full225line local collector delta/17pins and authorized remaining3 serial
  native cases, exact-known-error-only/source35/cache/binary/originalowner
  closure required. All4actual scopes now close with corrected local acceptance;
  ROOT independently verifies every report/source/cache/original+reader owner.
  Known:184→0modules/sourcecloseOK/model0/context4GiBdevice+2GiBhost. Fault:
  actual12Bfinalreader refusal precedes native retirement,184modules/617handles
  retained/full20GiBfenced/sourceclose refused. Every full35/30planes/fullV/
  one natural commit; original failed remote collectors and SSH1 remain explicit.
  No Session replay/Rust rebuild/serving or performance grant. Existing source466
  cache reused with only actual publication/activity locks writable; no second
  10GB import. Current11+118path isolated combined8package/alltarget strict and
  189CPU PASS/33explicitphysicalignored; original source/owner/EOF closures pass,
  first controller-only compilerfile cap failure preserved. Current12 differs
  only by test-fixture rustfmt outside118. ROOT now adopted models118 plus the
  source-bound2B cachedB4 unit together:173selected/172effective/46new paths,
  fresh mtimes, original README/lock and all unrelated source preserved. Current13
  has1629full files/492selected; combined strict/20sharedCPU/5ABI-source controls/
  authentic2B CPU inventory/reopen pass. Original excluded-vendor Cargo refusals
  remain failed, not executed vendor-test evidence. Optimized13 CLOSED0 and all
  original19physical scopes/healthy2Btrajectory PASS; original2B same-prior30calls/
  8112sections/fullstate/fullV exact. New2B fault global-vs-flight count mismatch
  is diagnosed; fixture-only15 correction builds, preserving every graph/source/
  fence guard. Current assembled phase and final
  assembled gate still required. Prior.8B measured checkpoint remains source11/12.
  Combined assembly results.
  Four-case report.
  Independent source evidence.

- **Source [ ] · L1803:** Gemma E2B/E4B: dependency-based shared-tail fast prefill, PLE row reuse,
  optimized packed projections and eligible attention, physical SWA reclamation.
  E2B15owners/20shared tail exists; E4B needs24/18 and a new functional route.
  Optional vLLM fast prefill is off by default, not a universal baseline feature.

- **Source [ ] · L1807:** Add functional Gemma E4B and12B routes;12B uses Unified geometry/MM mapping,
  no PLE/shared tail. Extend source/profile contracts before learned qualification.

- **Source [ ] · L1809:** Gemma26B-A4B: learned router/grouped experts/dense+expert composition, then
  admitted expert sharing/hotsets/EP. Gemma31B is dense; qualify its learned dense
  path separately. Reuse the existing single raw K projection for configured
  K=V layers, preserving distinct K/V transforms and state. Select the exact
  optimized-router tie/reduction/scale profile; full-softmax fallback is not an
  identical floating-point schedule. Geometry/analytic contracts alone do not
  implement either learned route.

- **Source [ ] · L1816:** Both families: shared continuous serving/temporal work, paged KV/COW,
  full-domain compatible prefix intersection and graph/capture ownership after
  actual source qualification. Shared target verifier/all-prefix rollback before
  Qwen trained MTP or Gemma assistant/KV sharing/sparse draft vocabulary.

- **Source [ ] · L1820:** Later explicit codec/distributed/MM/LoRA profiles: do not substitute lossy
  FP8/FP4/KV codecs for original BF16 or assume source/hardware eligibility.
  CUDA-only fusion and CDNA/gfx12 AITER are not unconditional gfx1151 gaps;
  current ROCm Triton speculative GDN needs actual eligibility checks. Generic
  MXFP4 registry falls back for dense Linear; DBO rejects relevant hybrid/MM routes.


Owning section: [Parallel model work — contained integration, 22 Oct](../plans/model-execution/TODO.md#parallel-model-work--contained-integration-22-oct).

- **Source [ ] · L1912:** Continue Qwen27B/Gemma source/runtime integration independently; merge
  contained completed units promptly. Use pvl-x2 Radeon8060S/gfx1151 ROCm/HIP
  for their GPU qualification/benchmarks; preserve exact HF source identities,
  source-derived complete allocations and full logits/state/cancellation gates.
  Existing remote Ollama GGUF inputs are not approved-HF equivalents. Current
  Vulkan/CUDA parity work is a separate implementation/qualification obligation.

- **Source [ ] · L1918:** Gemma follow-on: qualify tokenizer/ordinary learned route and broader
  prompt/cached geometry plus learned cancellation/state lifecycle through the
  same engine; selected diagnostic exactness alone grants no public route.

- **Source [ ] · L1921:** Independent follow-on units continue while short-HF validation runs:
  Qwen authentic H48/128 GDN producer and full64/112-domain schedule, plus Gemma
  family source-bound CPU completion. Preserve actual source geometry and exact
  numerical limits; unavailable learned arithmetic must not use legacy fallback.

- **Source [ ] · L1925:** Gemma trained Rust execution requires exact learned BF16 arithmetic and
  independent source/state comparison. Payload/tokenizer/original CPU oracle
  now exist; native/serving/performance acceptance remains separate.


Owning section: [Source-specific optimization backlog — 21 Oct, deferred behind current order](../plans/model-execution/TODO.md#source-specific-optimization-backlog--21-oct-deferred-behind-current-order).

- **Source [ ] · L1936:** Dense27B: bind full trained source/state through bounded row/layer windows;
  amortize immutable reads across compatible prompt/request rows, account
  activation spill and genuine upload readiness. MTP metadata/tensors alone
  do not qualify target or drafter runtime; expert hotsets do not sparsify it.

- **Source [ ] · L1940:** Gemma4 variants: source-real PLE, normalization/logit caps, SWA/global
  attention, configured K=V/cross-layer sharing, head256/512 and26B-A4B routing.
  Check graph padding cannot route experts or advance roots. Matching trained
  assistants may share target KV/embedding only under actual architecture maps;
  first qualify target execution and complete branch/precision ownership.

- **Source [ ] · L1945:** Later sparse Qwen: stable finite top-k/tie/block ordering, source-selected
  expert grouping, hyperconnections and deterministic learned PLE lookup lane;
  runtime n-gram proposals are a separate stage. Source-dependent sparse masks
  and reduction/cast profiles cannot be grafted onto ordinary dense attention.

- **Source [ ] · L1949:** Later DeepSeek: exact CSA/HCA/MLA/indexer/compressor/mHC/YOCO/Engram and
  checkpoint-matched DSpark/Markov/confidence contracts; typed dependency/liveness
  proof may eliminate dead prompt work only after every future state read is
  covered. Truncated bounded replay and perturbed sampling are explicit changed
  profiles, not exact defaults. Existing payload acquisition hold persists.

- **Source [ ] · L1954:** Later GLM: distinguish KDA from GDN, MLA/DSA index/open-tail state, mHC and
  own trained MTP/taps. CPU/GPU placement, cached-expert group order and FP16
  prefill must have declared arithmetic; geometry or source names do not prove
  interchangeability. Existing payload/device holds persist.

- **Source [ ] · L1959:** **Independent trained BF16/FLA checkpoint gate:** original
  Qwen3.8-27B@1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 acquired
  through the existing bounded Rust cache pipeline; independent31-file/
  18-shard full hashes and1199-tensor header/index checks passed.
  Whole-model27B execution remains unqualified; bounded trained operator
  qualifications below do not establish full logits or112 StateRoot domains.
  Genuine original layer0 GDN reference now validates initial chunk64 and true
  cached continuation for teachers11/353,48 value heads and original BF16
  parameters. Plain/observed complete outputs, convolution/recurrent state,
  raw source readsets, full before/after source hashes and original owned
  retirement match. The serializer's V2 stride failure remains preserved;
  V3 raw-bit transport passes12 real PyTorch layouts. This is an independent
  public target. An isolated native composition now passes the authentic H48
  cached slice:804960 input and798720 output words, including the complete
  recurrent state, match independently before/after callers drop. The distinct
  BF16-gamma gated RMS slice also passes61632 intermediate,12288 final and
  24576 retained input words. Source hashes, original ownership, cancellation,
  real pressure and final reservations0 pass; strict/release builds and237
  focused tests pass. These operator changes remain isolated from MAIN;
  initial chunk64, native exp, complete GDN,112-domain state and full inference
  remain unqualified. A separate genuine public reference passes32 pure
  operator cases over16 roles,881856 raw BF16 input/output words, including
  complete248320-row head and17408-column down projection. The isolated
  native wide-role replay now matches all881856 words exactly; real pressure,
  pre-cancel, retained head/source after caller drop and final reservations0
  pass. Strict/release builds and17 source/relocation fixtures pass. External
  probes for other roles do not establish trained producers or full-model
  parity; these changes also remain isolated from MAIN.
  Six actual bounded native-provider startup/lifetime cases pass with the
  provider unloaded. Physical provider allocation/math admission remains open.
  Original
  Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc is now acquired
  by the same bounded Rust pipeline; independent official Git/LFS full12-file
  hashes,632 headers/320 text shapes,596BF16+36F32 tensors pass. Its4.548GB
  shard remains above the default4GiB complete-source guard. Genuine pinned
  official CPU two-profile reference capture now passes archive and owned
  cleanup validation: tokens11/353, four full248320 logits,168 canonical
  domains and60 actual intermediates. Official BF16 loading has617 BF16
  parameters; restoring only36 original F32 tensors gives581 BF16+36 F32.
  The profiles differ in47/49 raw tensors per step despite identical argmax;
  neither establishes Rust2B HF numerical qualification. First capture's
  cleanup-name bug is preserved; the repaired fresh run proves actual nonce
  container absence and process reap. Original Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17 pinned
  Transformers5.17/Torch2.13 CPU captures passed archive validation:
  tokens11,353, full248320 logits/all42 domains, actual layer0 stages.
  Keep official473-BF16 loader and source437-BF16+36-F32 profiles distinct;
  first-token argmax321 vs198. Explicit new CPU64 diagnostic vs source-mixed
  reference remains UNQUALIFIED: embeddings/direct layer0 norms and both
  QKV projections exact; layer0 convolution state exact,41/42 domains still
  differ. Full248320 logits differ214245/214285 words, maxabs .22119140625/
  .1875. First token exposes conv/SiLU signedzero; second exposes GDN state.
  Complete pinned convolution, chunk64/cached recurrent, coefficients and
  gated RMS arithmetic, then original GPU/FLA/state/streaming gates before enabling
  trained HF execution or27B serving. User authorizes required runtime/model
  acquisition/testing; dated source-free slice restrictions below are history.

- **Source [ ] · L2014:** **Next trained reference gate:** qualify exact original HF BF16
  rounding/FLA order and independent source-trained logits/StateRoot;
  then bind the original profile to the existing per-op
  MathematicalBackend/SessionAuthority, with full physical
  device/SSD resource admission. Earlier source-free slices establish no
  full27B logits,112-domain state, native provider admission or GPU support;
  current owner authorization covers the required acquisition and testing.

- **Source [ ] · L2022:** **Following ME-P0 real trained integration:** fuse the
  accepted analytical original source operators into the ONE
  existing forward_token/MathematicalBackend and
  SessionAuthority execution schedule, qualify original HF BF16
  intermediate casts and FLA GDN accuracy, source-trained exact
  full logits and StateRoot, tokenizer, physical mutable-state
  memory accounting, cancellation and device completion. No
  SSD/physical inference claim follows from the diagnostic bridge.

- **Source [ ] · L2031:** **ME-P0 next after diagnostics:** wire the analytically verified
  Qwen original operators into the ONE existing forward-plan and
  TaskDriver/SessionAuthority (no second token loop or state issuer),
  with exact source BF16 intermediate cast and original FLA GDN kernels,
  real trusted tokenizer and full 248320 logits/42-or-more StateRoot
  domains against the pinned checkpoint. Only then begin
  SSD-resident streaming and measured Qwen3.8-27B physical throughput.

- **Source [ ] · L2039:** **ME-P0 next numerical stage:** source-exact original Qwen
  full attention, GDN/MLP, grouped Q/K→V replication, A_log/gate
  transformation and BF16 intermediate numerical schedule using the
  shared original TaskDriver/StateRoot. Qualify tiny independent
  analytic operator/state gates before real approved trained Qwen3.8
  27B original full-vocabulary reference. Measured original Qwen3.5
  2B CPU/GPU end-to-end performance also remains open.

- **Source [ ] · L2047:** **ME-P0 next:** bind source-approved original Qwen3.8 27B
  tensor/index/config and tokenizer to the existing mathematical engine
  with authentic head/axis geometry, strict trained CPU full logits/
  StateRoot, then source-verifiable immutable SSD extents with stable
  leased memory and measured decode/prefill. First finish measured
  Qwen3.5 2B CPU/approved GPU end-to-end performance and
  cancellation/physical readiness. Preserve no model/SDK downloads
  and held device launch policies without explicit authorization.

- **Source [ ] · L2056:** **ACTIVE NEXT: ME-P0 Qwen3.5 2B then Qwen3.8 27B.**
  Begin with original qualified Qwen3.5 .8B/2B CPU and resident GPU
  source/state oracles, inspect release source ownership and exact
  model-2B profiling on the permitted CPU/GPU devices. Keep tests
  bounded to existing 8K context now; 16K/32K extensions remain
  separate numerical gates. Qualify a stable single-model fast path,
  original tokenizer/math/KV/recurrent/StateRoot and actual device
  completion first. Then implement checked immutable source shard leases
  above the present 4GiB executable-source gate and Qwen3.8 27B
  complete trained CPU logits, including SSD streaming and quant-aware
  physical placement. Do not fetch weights or launch held Renoir/gfx90c
  hardware without the corresponding permission and source integrity.

- **Source [ ] · L2068:** **NEXT after Qwen: ME-P1 Gemma4 E2B→26B-A4B→31B**, independently
  source-bind tensors/reference semantics, PLE/MoE/dense quantization
  and trained CPU→GPU correctness before measured throughput
  optimization. **ME-P2 Qwen3.8 Flash-Next** follows with separately
  verified learned n-gram embedding/4B MTP heads, QSA/GDN/MoE and
  explicit Q2/~3.5bpw/Q4 source quant choices (NOT guessed files),
  speculative n-gram as a distinct runtime optimization. Other OSS,
  ASR/TTS/image/video/decision execution and multi-model router remain
  on their own deferred source-real gates.

- **Source [ ] · L2077:** Preserve direct one-model-per-process execution and one
  shared-instance-many-pipelines as **one Rust fabric**; the accepted
  YAML DAG/compiler and extension schemas add no inference backend.
  Latest21Oct owner request authorizes parallel recursive pipeline/profile
  design after independent engine research. It must not delay ME-P0/P1 or
  imply new trained context/media/router execution.

- **Source [ ] · L2084:** Enforce new owner priority: Qwen3.5 .8B regression, Qwen3.5
  2B highest-perf trained CPU/GPU, Qwen3.8 27B with SSD
  streaming/owned shard tensors, Gemma4 E2B, 26B-A4B, dense 31B,
  then Qwen3.8 Flash-Next QSA/GDN/MoE/gated residual/MTP
  and 51B learned n-gram embeddings. Every additional DeepSeek,
  GLM/Muse/Mistral/Llama family has a typed NOT IMPLEMENTED
  source contract until distinct trained CPU and GPU gates pass.
  No subfamily is generalized from metadata-only source support.

- **Source [ ] · L2092:** Treat single-model local GGUF execution and multi-model
  pipeline-qualified execution as two frontends of ONE TaskDriver/
  SourceIdentity/StateRoot fabric. A reusable model instance
  serves multiple routes without another model process or implicit
  source promotion; named replicas/adapters require separate
  physical memory admission.

- **Source [ ] · L2099:** After the accepted source-acquisition v1 cutover, use the existing
  pinned HF index-first path to inspect explicit original Qwen3.8-27B and
  Gemma4 26B-A4B index/config/tokenizer/chat/processor identities
  (see [acquisition v1 handoff](../plans/model-acquisition/README.md)).
  Select an authorized exact revision and admitted local host. Do not treat
  synthetic >51GB transfer-plan tests, public model pages or cached bytes
  as authorization, execution-ready source, or trained CPU parity.
  2026-10-18 tokenless live metadata-only HF source observation resolved
  Qwen3.8-27B to `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`
  (18 shards, 55,586,113,293 selected bytes) and Gemma4-26B-A4B-it
  to `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
  (2 shards, 51,644,338,194 selected bytes); Gemma4 E2B-it commit
  `3e22461f65e89153144f8adb70e3b8c2cc9845a7`
  (1 unsharded safetensors, 10,278,848,001 selected bytes).
  No trained weights downloaded, locally owned, header-audited or
  model-execution-qualified yet.

- **Source [ ] · L2116:** Acquire/bind authorized original config/index/tokenizer/checkpoint identities and choose a capable admitted host. Large BF16 sources exceed current local RAM; current executable source limit stays 4 GiB.

- **Source [ ] · L2117:** Qualify real large (>4GiB) original trained shard payload on an
  authorized capable host using the already verified owned-shard
  implementation from 93a5622; independently measure resident
  allocation/physical RAM pressure and immutable lease lifetime. Next,
  develop the separately admitted SSD streaming extent architecture.
  The bounded source-only synthetic tests do not establish real large
  learned weight loading.

- **Source [ ] · L2124:** Qwen3.8 27B: original HF grouped-head ordering and Q/K replication 16→48, explicit converted-profile permutations, untied head and source-derived norm/RoPE geometry.

- **Source [ ] · L2125:** Gemma E2B/26B: shared GELU/multiply/scale/soft-cap, proportional RoPE, value norm/sliding/shared KV, E2B PLE/doubled FFN and 26B K=V/MoE branches; choose and qualify the exact reference-framework numerical schedule.

- **Source [ ] · L2126:** Qualify actual trained CPU operators/full vocabulary/state/nonzero replay, official tokenization/templates/reasoning/stop behavior, sessions, rollback/checkpoints and resource refusal.

- **Source [ ] · L2127:** Add the same source-bound forward plans and full physical GPU qualification per eligible device, preserving all state/actual-completion/cancellation guarantees.

- **Source [ ] · L2128:** Keep distinct future heavy/hybrid recipes (Qwen Flash-Next, GLM, MiMo and source-defined QSA/MLA/KDA/indexers/hyperconnections), and broaden dense/encoder/pooling/reranking/LoRA support only through independent model/codec/backend gates.

- **Source [ ] · L2129:** Preserve CPU-first family priorities; already-authorized parallel basics do not authorize model/SDK downloads or unsupported whole-model claims.

- **Source [ ] · L2131:** Bind explicit original HF versus converted Qwen source profiles. Conversion permutes grouped/tiled V projections/constants/convolution/output, uses -exp(A_log) and adds1 to non-GDN norms; GDN swish is SiLU while full-attention gating remains sigmoid.

- **Source [ ] · L2132:** Choose and independently qualify Gemma26B reference-framework routing/top-k/reduction/scale placement before production execution. Five analytic test-local routing cases are not trained source parity.


### C — multimodal

Source: [.agents/plans/multimodal/TODO.md](../plans/multimodal/TODO.md#uncommitted). 12 literal markers.

Owning section: [Uncommitted](../plans/multimodal/TODO.md#uncommitted).

- **Source [ ] · L12:** Opt-in, source-granted context-filter outputs as bounded,
  immutable, typed hints to ASR, acoustic-first diarization,
  transcript-text and separately source-qualified speaker-preserving
  translation stages. Default only prior committed session user/assistant
  records; opt-in tool call/result, app system/developer prompts and
  explicitly authorized shared data permitted. Generic include/exclude
  and typed decision-model choices operate after source ownership checks.
  Unsupported original ASR prompt dialect refuses or uses a separately
  verified correction stage. Actual audio A/B WER/CER/DER/translation
  adequacy, timestamp/partial-output correctness, consent/authorization
  and canceled-turn isolation are required before any runtime claim.

- **Source [ ] · L24:** Model each ASR (Qwen ASR/Whisper/Canary/Parakeet),
  diarization (separately sourced speaker recognition), LM, Qwen TTS,
  Qwen Image2.1 and future video as registered typed components,
  not separate per-node subprocesses. The ASR→speaker-tagged
  transcript→LLM→TTS single coherent pipeline must include rational
  clocks, codec validity, VAD, per-turn epochs, barge-in,
  bounded fanout/backpressure and correct playback ACK frontiers.
  Current TOML/audio/image graph skeleton has NO real media runtime.

- **Source [ ] · L32:** Enable native progressive image output only at complete
  source-valid VAE/tile/frame boundaries; partial latents or
  unverified solver steps are never playable. Actual media clocks,
  atomic commit barriers, ROS/transport and tested streaming
  quality/latency require source-real gates.

- **Source [ ] · L38:** Add typed sample/frame/codebook/latent/decision values, rational clocks, checked conversions and complete source-bound component/codec/processor assemblies.

- **Source [ ] · L39:** Prove a small real non-token encoder/decision task and bounded iterative task through the existing engine before broad media claims.

- **Source [ ] · L40:** Qualify CPU-first original ASR and non-AR TTS (Whisper/Parakeet and Kokoro candidates); then actual backend execution and measured streaming/audio quality.

- **Source [ ] · L41:** Add depth-AR/RVQ speech, dual-AR codebook TTS and genuine codec-based duplex neural audio (including Qwen-Omni) where source/license/resources permit; mock codecs or text cascades do not establish native support.

- **Source [ ] · L42:** Qualify seeded source-exact image flow/editing conditioner+VAE pipelines, then video temporal/3D-VAE/expert switching and synchronized AV commit groups; candidate families remain separately gated.

- **Source [ ] · L43:** Keep ternary PTQ/Hadamard codecs, schema/calibration decision heads and specialist encoders as independent codec/model/task gates, not aliases of Qwen.

- **Source [ ] · L44:** Implement RealtimeSession lanes/epochs, bounded media buffers, VAD/barge-in, presentation/ack/playback frontiers and transactional rollback without speculative/partial media leakage.

- **Source [ ] · L45:** Add per-model transport capabilities and authorized hosted TaskService adapters with privacy/cost/idempotency/Unknown reconciliation; no duplicate local runtime or guessed realtime guarantees.

- **Source [ ] · L46:** Complete MM-01..24 plus model-specific ASR/TTS/image/video/decision quality/clock/resource suites; no real media-model support follows from source-free mocks.


### C — numerics-and-context

Source: [.agents/plans/numerics-and-context/TODO.md](../plans/numerics-and-context/TODO.md#uncommitted). 39 literal markers.

Owning section: [Ordinary HIP multi-row implementation — 31 Oct](../plans/numerics-and-context/TODO.md#ordinary-hip-multi-row-implementation--31-oct).

- **Source [ ] · L534:** Implement genuine source-profile multi-row math and call-free lowering.
  Current GDN phases are `InitialOne`/`CachedOne`; attention/source records cap64.
  Pinned original multi-row GDN uses `torch.linalg.solve_triangular` on padded64
  systems, not the initial-one simplification. Preserve exact contracts and
  separate CPU-source BF16 residual/eager-attention semantics from CUDA math.
  Keep all prior accepted arithmetic/lifetime evidence; production stays disabled.


Owning section: [Remaining CUDA/ROCm qualification](../plans/numerics-and-context/TODO.md#remaining-cudarocm-qualification).

- **Source [ ] · L543:** Owner30Oct expands completion to `pvl-l5` CUDA `.8B`/`2B` and `pvl-x2`
  ROCm `.8B`/`2B`/`27B`, genuine active contexts through supported fit, then
  C1/C4/C8/C16/C32/C64 serving correctness and matched vLLM optimization.
  Use x2 resources as needed; no routine permission prompts. The current27B
  finite unit is a prerequisite, not completion of ordinary/context/concurrency
  routes. Performance follows qualified cells; record every loss/unrun scope.

**Continue and finish.** Exact `.8B` cached47→50 and lifecycle/source gates have
landed. Broader reference scopes remain open; production stays disabled.

- **Source [ ] · L553:** Recover the exact additional2B reference `TextCutlassBf16Sm80` image
  (3,965,472 bytes; identity in `cuda/native/cubin_manifests.rs`). Approved2B
  model bytes are already in the canonical cache and load successfully. No match
  among1,252 SM80 images extracted from retained cuBLAS/cuBLASLt/Torch/VLLM
  libraries, nor their accessible embedded ELF inventory. The remote project
  cache also has no matching-size candidate. No substitution/repin.

- **Source [ ] · L559:** Obtain independently trusted active-context comparison inputs. The retained
  Rust reference is finite cached47→50 at512 capacity; the Python reference
  protocol is also finite, and requires retained original/capture-source,
  observer/collector and owner inputs not found in the current qualification
  root. Capacity-only48-token runs and analytic32K attention do not close this.
  Do not restore deleted runs or weaken the reference to manufacture acceptance.

- **Source [ ] · L565:** Finish ROCm on `pvl-x2`, explicitly authorized30Oct without waiting for
  missing CUDA references. Reuse cached approved sources; owner permits needed
  2B/9B/27B downloads through canonical XDG cache. No SDK/device-privilege changes.
  Preserve completed CUDA lifecycle/source gates and separate wider numerical scopes.


Owning section: [Provider boundary investigation — 30 Oct](../plans/numerics-and-context/TODO.md#provider-boundary-investigation--30-oct).

- **Source [ ] · L591:** Broader CUDA active-context/2B numerical coverage remains open; the CUDA
  checkpoint's final gate passed. ROCm continuation is active as directed above.


Owning section: [Current physical continuation — 29 Oct](../plans/numerics-and-context/TODO.md#current-physical-continuation--29-oct).

- **Source [ ] · L608:** Resolve ordinary cuBLAS ownership before model math. Fresh phase 2 fails
  `cublasCreate_v2` status 1 with one denied `cuGetExportTable` call, UUID
  `6bd5fb6c5bf4e74a8987d93912fd9df9`; allocation attempts/charges are zero and
  observation buffers do not overflow. A legacy `cuGraphInstantiate` lookup
  also refuses. The existing model-free dynamic-row identity test reproduces
  the same startup failure, before any GEMM. No opaque table passthrough or
  preloading around admission.

- **Source [ ] · L615:** Resume fresh ordinary comparison using the independently retained digest;
  then physical lifecycle/shutdown and admitted contexts. Production routing
  stays disabled. CUDA correctness precedes ROCm on `pvl-x2`; no subagents or
  benchmark campaign during this continuation.


Owning section: [Ordinary source-derived continuation — 27 Oct](../plans/numerics-and-context/TODO.md#ordinary-source-derived-continuation--27-oct).

- **Source [ ] · L652:** Requalify cached47→48→49→50, affected faults/cancellation/retirement and
  real-model shutdown on the assembled source; then `.8B` 512/1K/2K/4K/8K and
  16K/32K. Admit `2B` contexts only where the exact two-root resource plan fits.

- **Source [ ] · L655:** Run the final isolated `scripts/check.sh`, then the single serial matched
  campaign in
  `../serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md`. No 27 Oct
  performance cell has run.


Owning section: [Reference capture and remaining runtime separation — 26 Oct](../plans/numerics-and-context/TODO.md#reference-capture-and-remaining-runtime-separation--26-oct).

- **Source [ ] · L669:** Remove remaining shared rotary fault assertions/fixed-prompt qualifier
  dependency and case-driven model/GDN/native dispatch. Implement genuine
  parameterized kernels and explicit numerical configurations; do not move or
  rename test whitelists into runtime descriptors. Original CUDA scalar/source
  facts stay Rust fixtures. Parametric source proof/design is available only.


Owning section: [Current owner order — 26 Oct](../plans/numerics-and-context/TODO.md#current-owner-order--26-oct).

- **Source [~] · L677:** Sequential continuation after serving shutdown: fresh .8B prompt47/48/49/50
  originals, matching native profiles, real-model shutdown/faults, genuine long
  contexts/backend routes, then optimized matched C16 and27B. All23 approved
  model members freshly SHA-verified. New parameterized reference collector
  preserves original math/state/fullV/source validators and exact owner; source
  controls pass. Fresh47/48/49/50 original pairs now pass all24/all42, fullV,
  consumed priors and natural feedback;47 uses explicit separate postvalidation
  after its original controller report-size failure. Fresh complete packed
  v3 captures47–50 now pass; native comparisons remain pending. Native fresh48–50 remains
  unsupported until actual source/ABI/physical qualification.

- **Source [~] · L692:** Apply [all-model correctness policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md), based on
  pinned vLLM/llama.cpp. Sol6.1 xhigh owns every lane; this supersedes older
  Pi/Astra assignments and performance-first continuations below.

- **Source [ ] · L695:** .8B initial47/48/49/50 and cached47→50: actual independent original and
  native outputs/state/physical closure. Original case5 strict FAIL101 remains;
  original N1/B4 QKVZ itself differs by six BF16 words at identical frontier47
  operands. The historical fifteen-transition archive lacks paired N1 frontier50;
  fresh47–50 original trajectories are now independently available. This explains
  the diagnostic, not native model acceptance.

- **Source [ ] · L701:** Genuine .8B512/1024/2048/4096/8192, then16K/32K context/state/feedback;
  corresponding original BF16 CPU/ROCm/Vulkan full-model routes are missing.
  GGUF, synthetic operators and finite other-model proofs stay separate. Local
  Renoir/gfx90c launch/recovery hold remains. Performance and27B follow this
  correctness sequence; earlier finite timing facts remain historical.

- **Source [ ] · L707:** **Next one short-HF unit, then matched benchmarks:** both approved .8B/2B
  sources, canonical/ragged47/57/62/67/72 plus genuine cached feedback, original
  active8/caps and existing worker. Stage generic bounded storage/liveness,
  checked runtime logical views/epochs, complete lowerer access/tap ownership and
  pooled primitive scratch; current metadata planner alone grants no alias/fit.
  Preserve old source/precision/native gates. Benchmark the whole qualified short
  matrix together, then extend long contexts; unrelated27B/Gemma continue.

- **Source [ ] · L715:** Actualcanonical47projectiondiscovery1 completed original PLAIN+OBSERVED/source/ownedcleanup, but exactcommon state.recurrent.after call0 differs. NewOBS cumsum/KKT/H/output selections differacceptedreference1; selectionvariance is verified, specificcause unproved. Independent actual metadata identity/layout gate now passes separately; no fullmodel/packedargs/native/perf acceptance.

- **Source [ ] · L716:** Qualify actual canonical short47input/max8output/EOS248046 and ragged57/62/67/72 prompts; exact source/profile/numerical schedule and original all24/all42/fullV/actual sampler. Extend genuine rotary/ABI/control coverage as required, then original worker/HTTP and C1/2/4/8. Old GGUF diagnostic shapes do not grant HF parity.

- **Source [ ] · L717:** Distinct native2B source opening/2048wide ordinary+dualRMS/projection+6144MLP/head/970window tied table+4096B source-row actor. Actual2B prefill PTX differs in cumsum, scaled-dot KKT, recompute W/U and chunk output; matching GDN geometry and different cache keys are not an execution permit. Preserve actual reference3/source/relative5GiB boundary; derive physical fit, then same fullmodel/natural/fault/serving closure. Matched short benchmarks, long contexts and dense27B follow actual parity. End-to-end benchmarks remain unexecuted.

- **Source [ ] · L718:** Investigate actual2B discovery2 PLAIN outlier: both lanes finish/source/ownedcleanup pass, OBSERVED matches acceptedreference3, but PLAIN first differs at call2/layer8 recurrent state and branch/residual, then consumed downstream/fullV. Conv.after is only its last3 cache rows; no proof all upstream conv outputs match. Ordinary layer0 RMS10boundaries/565248B match independently. Fullmodel discovery remains unaccepted; source audit confirms timing-based autotuning but no specific cause; unchanged PLAINrepeat1 completed with exact reproduction. Independent RMS leaf reference accepted after complete source/IR/byte gates (565248B boundaries/sourceembedding,4096B gamma); native2048 component physical comparisons/faults/fullgate20 now pass separately, explicit parent-failure boundary retained. Unchanged PLAINrepeat1 reproduces discovery2PLAIN exactly across113713152all42+11168652common+6117576final+565248RMS B, still548/21/3different records versusOBSERVED/reference3. Python-only actual selection2 diagnostic now completes18records/lane and strict source/common/final/prior/all42/RMS gates PASS despite four differing selected stageconfigs. Different configuration alone is insufficient; the earlier reproducible outlier remains unresolved.


Owning section: [Binding continuation — 21 Oct 09:30 UTC](../plans/numerics-and-context/TODO.md#binding-continuation--21-oct-0930-utc).

- **Source [ ] · L721:** Native continuation: genuine47 current-root/position/provider/cache coverage, cached2B histories and whole-model admission remain open. Isolated2B QKVZ/BA phase51 and actual six-node source prefix/GDN phase52 are accepted below; initial1/64 stops before GdnOut. Original full24 permit stays guarded.

- **Source [ ] · L722:** Current original2B KKT causal leaf1:29frozenchildren/23pure guards, actual original source/ownedcleanup and ordinaryRMS565248B pass. Four KKT configs/two repeats produce bit-identical A/F32+Ai/BF16 (all72comparisons0), but every solve uses the SAME2warps/4stages selected kernel: this does not compare solve variants. Strict original model reference still FAILS; current run reproduces prior PLAIN outlier byte-for-byte131564628B/27files. No tuner override or failure waiver; KKT config alone does not explain this case. Physical allocator peak remains unknown.

- **Source [ ] · L723:** Canonical47 failure narrowed in parallel: three separate PLAIN runs share the same all42 record differences; their OBSERVED lanes match acceptedreference1. Original late-H pair1 now reproduces oldbad PLAIN/good OBSERVED actual state bytes under healthy source/owned cleanup; original raw comparison remains FAIL. Inputs to H already differ: W59BF16words, U9BF16words (token34/head4); K/G/H0/history exact, Vnew=U, finalHT1002F32words differ. Later failed-pair solve-counterfactual1 directly captures equal operands/F32A and first solve.Ai differences, below. This earlier late-H capture alone did not localize the cause.

- **Source [ ] · L724:** Post-recompute47 investigation: attempt1 observer refused copied callable-grid assumption; original caller uses literal(1,16), failed attempt/cleanup retained. Narrowv2/28guards/peer review +48files/33parents/21runtime/3historypins PASS; actual attempt2 source/owned cleanup and original pair/common/fullV/all42 gates PASS. Seven actual K/V/beta/G/Ai/W/U records872320B/lane all equal good35; neither lane reproduces badW/U, so no historical cause/fix. Same-input original solve/recompute counterfactual proposed to test the actual observed warp2/warp4 solve selections without production tuner mutation.

- **Source [ ] · L725:** Repair47 exact arithmetic binding at existing provider/preparation seam; authenticate declared candidate and actual original code/ABI/launch histories, qualify finite owned solve variants, then connected full47+cached histories. Broad geometry/source equality cannot establish byte equivalence across two proven unequal solve implementations. No tuner forcing, expected-word selection, tolerance relaxation or failed-parent waiver; all18 GDN layer/eight-call identity coverage and fullmodel gates remain open.

- **Source [ ] · L727:** Retired2B postAttention1 parent gate remains CLOSED: bothlanes healthy/newlayer0pairedboundaries/source/native14op PASS. Fresh L8 pair3 source/lifetimes/full37paired archives verified after22observer+5host-schema guards: dual/RMS/QKVZ/BA/fullConv/preparedQKV/coefficients/cumulativeG/KKT A exact; FIRST solveAi14BF16differences, W96/U17/H2048. Actualsolve configs2warps/3stages versus4/4 and fullPTX differ; currentHT hashes reproduce prior same-lane split. Its original fullV/all42 failures remain fatal, RMSPASS. Separate new original MLP/ACT reference success and fixedOBS-only component successor do not accept this failedparent. Retired same-input originalsolve/cross-recompute leaf3 PASS: same actual794640B inputs; solve2warps/3stages reproducesPLAIN and4/4 reproducesOBS, Ai14/W96/U17 word split exact under BOTH recompute8/3 and8/4, twice; all12 returned completePTX/cachehashes equal actualoriginal variants. This isolates that split to solve configuration; it does not repair the original parent or prove earlier uncaptured inputs. Previous72 comparisons did not vary solve configuration.

- **Source [ ] · L728:** Next: all24/all42/fullV/feedback/cached47 histories and workerHTTP parity. New original2B MLP+activationcapture1 passes strict original common/fullV/prior/all42/RMS/postAttention/MLP reference gates and captures two6144activation packets; ROOTpostvalidation/native2B path/fullmodel remainpending. Earlier failed postAttention parents remainfailed; predeclared fixedOBSpost1 successor target unchanged. MatchedC1/2/4/8 benchmarks follow parity, then longcontexts and27B.

- **Source [ ] · L729:** Post-parity overhead follow-up: consider immutable GdnArithmetic same-object pointer shortcut before structural fallback; source-valid review only, no measured speedup or code change.


Owning section: [Bottom-up F32 repair — 20 Oct](../plans/numerics-and-context/TODO.md#bottom-up-f32-repair--20-oct).

- **Source [ ] · L885:** Qualify original-row Q4_0_8x8 QKV/Z using existing source projection math
  against native fields6/38 before changing any equation. Native operands are
  CPU_REPACK Q4_0, distinct from Q8_0/Zen BLAS; actual inner Q4 dispatch is
  source-derived, not freshly instrumented. QKV M6144 needs separate closed
  geometry; do not raise tinyBLAS limits. Then compose existing convolution,
  SiLU and grouped Q/K normalization with retained raw6144×3 history.

- **Source [ ] · L891:** Nonzero cached-prior, live producer, full temporal/default-bulk route/
  profile/state binding and default8K qualification. Retained native bulk64
  versus AR1 upstream inputs match2097152 words plus1572864 four-tap operand
  words; that comparison is not a Rust producer proof. Current
  Q/K/V/prior/Z remain explicit observations; gain lacks separate capture.
  Sliced CPU proofs confer no complete-model/vLLM or whole-host RAM qualification.

- **Source [ ] · L897:** MAIN full formatting still flags only the preserved SiLU draft
  `resident_program/silu.rs:91`; bytes match its pre-existing checkpoint.
  Do not alter another owner's draft.


Owning section: [Remaining qualification](../plans/numerics-and-context/TODO.md#remaining-qualification).

- **Source [ ] · L903:** **vLLM parity remains open:** implement and physically qualify its own
  CUDA arithmetic/cast/layout profile; complete initial/continued prefill and
  cached-decode GDN under that profile; close full .8B/2B/27B logits/state and
  long-context gates, then matched default/warm/concurrent serving performance.
  Current GGUF CPU operator proofs and historical cold-eager TTFT observations
  establish no completion percentage, cross-engine equivalence or new speedup.

- **Source [ ] · L910:** **Required three-model correctness gate (owner,20 Oct):** resolve
  independent original-source CPU8K GDN divergence for BOTH original
  Qwen3.5 models without loosening tolerances or changing declared source
  arithmetic. This is required alongside original Qwen3.8-27B correctness,
  matched serving/model benchmarks and shared-engine performance work.
  Short-context CPU/B1/native exactness and closed original-HF operator
  proofs do not close this independent GGUF long-context issue. Recover
  exact raw teacher prefixes and pinned native arithmetic/chunk settings,
  locate the first state/stage discrepancy, then rerun independent long
  context and the accepted short corpus after any implementation fix.

- **Source [ ] · L920:** Extend genuine resident GPU context/corpus qualification beyond the currently accepted 512 consumed tokens, including capacity/window/padding/replay boundaries.

- **Source [ ] · L921:** Run genuine whole-model 16K/32K CPU/GPU gates only after prerequisites; functional 8K success is not independent long-context numerical closure.

- **Source [ ] · L922:** Keep internal full-logit/all-state/trace bit parity distinct from independent native-source stage/top20 comparisons, including the known 2B 56 signed-zero distinctions.

- **Source [ ] · L923:** Broaden prompts/tokenizers/precision profiles and sampling quality only with independent oracles, exact history and explicit qualified ranges.

- **Source [ ] · L925:** Diagnose identical teacher-forced prefixes512/1024/2048/4096/8192 against pinned llama.cpp0.6.0/build11429 `d812350`, CPU/F32 KV and Flash Attention off. Fix the physical microbatch/chunk/arithmetic schedule and compare per-head GDN state, gain/beta, quantization and AR-versus-bulk recurrence; distinguish replay correctness from arithmetic.

- **Source [ ] · L926:** Compare native ubatch1/64/256/512 only within bounded feasible runs; the historical full ubatch1 capture did not finish. Use raw token IDs to avoid incomplete UTF-8 HTTP rows. Recheck short corpus, layers, state and actual8K after any fix; retain original functional0.45 shared-top20-logprob/0.05 top-token-probability limits and strict source-bit operator gates.


### C — pipeline-composition

Source: [.agents/plans/pipeline-composition/TODO.md](../plans/pipeline-composition/TODO.md#uncommitted). 42 literal markers.

Owning section: [Phase 1 — source, semantics and executable lowering](../plans/pipeline-composition/TODO.md#phase-1--source-semantics-and-executable-lowering).

- **Source [ ] · L491:** Extend qualified physical interop, other resident formats and
  broader shared host-visible GPU backing (device-write host read,
  foreign buffers/streams, aggregate UMA fit). General
  DAG/media/context authority, mixed backend/multi-source HF loading and
  pipeline transport activation remain unsupported. Continue source lifecycle/placement only through real
  consumers. Keep selected shape
  bands and typed ports, no naked
  scope or implicit retry. Contiguous text invocation/producer ports and the
  whole-text prepared boundary are implemented above; arbitrary explicit
  position tensors and host/IO effects remain unsupported. Extend
  stateful regions only with actual qualified state layouts/bridges:
  independent partial execution, committed-frontier conversion/recompute and
  arbitrary state schemas remain open. Native and captured consumers retain
  original source/numerical/state authority. Graph-only preparation may
  lower supported native semantic regions directly, without ONNX.
  Extend the bounded same-context CUDA managed-private/secondary-stream
  bridge only for real consumers: opaque external allocations, cross-device
  or cross-runtime transfers, other-backend completion and capture remain
  unsupported. No implicit copy/synchronization or independent publisher;
  no additional IR, allocator, scheduler or compiler framework.

- **Source [ ] · L511:** Keep external compiler integration and ONNX import out of the foundation
  dependency graph. The concrete MIGraphX/TensorRT direct-lowering adapters
  and optional graph import are tracked in
  [Phase 6](../plans/FULL_IMPLEMENTATION_PLAN.md#6-optional-compiled-execution-providers--after-native-parity);
  do not activate them before the ordered native backend campaigns.


Owning section: [Production/test separation — 26 Oct](../plans/pipeline-composition/TODO.md#productiontest-separation--26-oct).

- **Source [ ] · L525:** Finish remaining qualifier/fault and captured testcase dispatch boundaries
  across model/GDN/native paths. Parametric GDN source proof/design is ready;
  actual runtime implementation and source/state/physical validation remain.


Owning section: [Model containment and naming — 26 Oct](../plans/pipeline-composition/TODO.md#model-containment-and-naming--26-oct).

- **Source [ ] · L537:** Extend source-bound .8B qualification to fresh47–50-token prompts, genuine
  long contexts and original BF16 CPU/HIP/Vulkan routes. Existing cached
  frontiers48–50 and source fixtures do not establish those capabilities.

- **Source [ ] · L540:** After source-bound correctness and legitimate source access: current
  independent B4 physical/CPU suite, then optimized release +quiet same-attempt
  C16 for both small models; then trusted x2 original27B full-window capture
  under its remaining gates. [l5 benchmark container termination](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
  now has a supported cleanup-escalation inference; historical signal/OOM proof
  remains unavailable. No failed scope or capture gate is waived.


Owning section: [Shared HIP / model composition checkpoint — 24 Oct](../plans/pipeline-composition/TODO.md#shared-hip--model-composition-checkpoint--24-oct).

- **Source [ ] · L549:** Natural independent-reference and explicit Gemma row-hit/transfer scopes;
  no public serving, current source21 x2, general-fit or performance grant.


Owning section: [Model optimization reconciliation — 24 Oct](../plans/pipeline-composition/TODO.md#model-optimization-reconciliation--24-oct).

- **Source [ ] · L558:** Map each applicable strategy to existing primitive→model operation→family→
  model/profile owners: shared matrix storage/layout, compact outputs, prepared
  recipes, temporal work, pages/COW/prefix, graph ownership and target verifier
  once; Qwen GDN/state and Gemma PLE/KV-sharing/liveness select eligibility.
  No second registry/IR/runtime or per-token feature search. Reuse map/callers,
  source/math/backend/phase limits and complete costs precede profile selection.

- **Source [ ] · L564:** Preserve distinct numerical strategies: source113 CPU-order BF16 versus
  BLAS/TensorCore/split-K, packed casts and explicit lossy codecs. A common
  operation does not share its source permit, arithmetic grant or StateRoot.
  Genuine N1→B4 cross-width diagnostic first differs at QKVZ2; GdnOut7 has a
  separate projection difference even with exact input. Original same-prior B4
  comparison now passes all15transitions/30plain+observed/fullstate/fullV/24sums/
  natural bits, with genuine HTTP N1→mixedB4/refill separately exact. Explicit
  compositional proof, not an independently generated original public trajectory
  or universal N1/B4 bit equality. Preserve distinct strategies/source permits;
  no production reference imports, weakened limits or cross-width grant.
  Astra contract review.

- **Source [ ] · L575:** Use temporal/ragged pipeline liveness for Gemma E2B/E4B shared-tail fast
  prefill; retain requested prompt logits/taps and every future KV dependency.
  It is inapplicable to12B/26B/31B. Request B4 is not temporal prefill.

- **Source [ ] · L578:** Adopt source-bound phase selection for2B cachedB4 through the existing
  family/native adapter: one selector governs geometry/storage/inventory,
  native/GDN/RMS definitions, readiness, input admission and scheduler. Genuine
  N1prefill/partialfallback; unsupported2BinitialB4 refused before preparation.
  Derive width4 root18 from actual8current+4candidate+2Pending+2snapshot+
  2displaced, preserving sole retained capacity and physical readers. Exact
  selected-phase costs within existing4608MiBprovider+512backend/4GiBHOST;
  authentic2B native/RMS/catalog and same-prior numerical proof required.
  Guarded source13 adoption now includes the shared model foundation and2B
  specialization together. Authentic CPU inventory/reopen reports root18,
  fullhead1,017,118,720B, provider upper4,767,472,640B and HOST4,080,276,698B;
  remaining64,365,568B/214,690,598B respectively. These are complete source-derived
  bounds, not themselves GPU evidence. Optimized13 CLOSED0; original19physical
  scopes and genuine2B15transition trajectory/export/healthyretirement PASS.
  Original2B SAMEPRIOR30plain+observed/8112sections/fullstate/fullV/natural bits
  now exact; first newcached fault fails an unchanged compound retention check,
  last2faults unrun. Fixture-only14 logs full actual snapshots without relaxed
  checks; API/HTTP/timing/full assembled acceptance remain held.
  Astra architecture verdict.


Owning section: [Owner additions — 23 Oct, Astra high architecture review](../plans/pipeline-composition/TODO.md#owner-additions--23-oct-astra-high-architecture-review).

- **Source [ ] · L609:** Implement the Astra next-native redesign
  through Sol HIGH: source-neutral physical owner plus source-bound services,
  same envelope/queue/ledger/fence, exact model sub-admissions and independent
  source/close/reload lifetimes. No per-model bootstrap/cap increase or source
  equality weakening. Source work isolated while frozen single-source Gemma
  actual qualification and binder316 checks continue.
  Physical13 now integrated MAIN/ISO345 with guarded original parents/modes/
  README; logical564/provider+default strict PASS, Astra architecture accepts/no
  concrete must-fix. Original local required release/full both-model CUDA/state/
  fault/API checks PASS; x2 native3/portable6/rawtransport12 and corrected shared4
  HIP/Vulkan healthy/unknown PASS. Fixture Oracle shadow aliases corrected only;
  production unchanged in345v3. Interrupted original controller and missing
  local13 closure preserved separately from successful fresh replay. Final gate
  pending after coherent contributions; measured release remains316.

- **Source [ ] · L623:** Extend the original HIP actor's bounded prepared-set lifecycle for multiple
  independently source-bound models on one physical owner. Current actor
  deliberately refuses a second live set/legacy/graph; shared admission alone
  does not grant simultaneous Gemma/Qwen native execution. Preserve exact source/
  arithmetic/specialization identities, original envelope/global fence and actual
  per-set module/flight retirement. No learned payload sharing by code identity.
  Astra selected seam:
  nonzero never-reused logical StreamId through all compile/cache/IO/driver joins,
  immutable source-service Client including internal enqueue paths, maxphysical
  streams1 retained. Cold32/64/32GiB provider/device/host remains a candidate;
  derive quotas from complete costs before bootstrap. The earlier two12GiB
  draft must not force Gemma's resident projections back to streamed storage.
  Current candidate Qwen12GiB/Gemma16GiB plus one4GiBcontext fits the32GiB
  provider envelope arithmetically; complete host/init/scoped-key peaks remain
  to qualify. Qwen9,917,743,073B is model-only; Gemma13,174,234,632B plus the
  shared context gives27,386,945,001B before new metadata. No duplicate context
  subtraction, live cap growth or optimistic compiler-host release. Sol HIGH
  implements; actual multi-set remains open.
  Concrete ABI review:
  private scoped key nests the FULL original KernelId; bounded full-Eq routing
  reaches actual driver lookup despite Command dropping logical StreamId.
  Fixed SingleCompat/Scoped mode preserves original callers without fallback
  mixing. Per-set source/module/admission and global unknown fence remain.
  Astra HIGH draft-source/API review
  approves the bounded direction: shared-only Qwen reload after actual final
  reader/native/service retirement; exact pinned-client preflight with a cold
  Arc/Weak identity, without cache backedges. Sol implements both corrections.
  Cold full-Eq routes and actual family consumers were inspected; completed
  fixes, full costs, checks and two-source physical lifecycle remain unqualified.
  ROOT reviewed the complete scoped-source delta and compiler successor: Shared
  retains up to three admitted8GiB compiler leases on the original persistent
  context (two initial sets plus one reload), including cancelled attempts; model
  unload gives no compiler-cache credit. Reserve before queue submission so a
  fourth ordinary refusal cannot fence a healthy sibling. SingleCompat keeps its
  existing policy. Conditional complete HOST upper33,668,886,252B includes two
  scoped-metadata maxima and128MiB fixture allowance, leaving690,852,116B under
  fixed32GiB; actual costs/fit and two-source lifecycle remain open. Grouped
  GPU-free successor checks run separately; no physical or performance grant.
  Compiler lifetime correction.
  Frozenv4 whole7stage CPU unit now PASS: all3strict,171resident/12core/7compiler
  tests and2actual-type source-expression controls. Actual compiled scoped metadata
  is observed per set and joined exactly, not inferred as a residual. Corrected
  fullHOST upper34,205,757,164B includes separate512MiB supervisor, leaving
  153,981,204B under32GiB; startup checks actual coldplan+fixture+controller.
  ROOT complete source/control/owner review; isolated x2 optimizedbuild active,
  genuine same-actor healthy reload/globalunknown cases still pending.

- **Source [ ] · L669:** Record Qwen27B's one family traversal through the existing backend/plan
  with explicit MKL arithmetic revision,112logical domains/128ordinary planes/
  fullConv4, before native/multi-model serving. Current scalar-exp/H16/short-HF
  binders refuse; accepted CPU INITIAL1→cached1 proof cannot grant their reuse.

- **Source [ ] · L674:** Qualify the integrated `TextCallGeometry` extraction and actual Gemma
  consumer. It separates source-bound call metadata from model geometry and
  finite numerical/backend eligibility; six copied-core tests pass only.

- **Source [ ] · L677:** Move remaining closed family builders/geometry out of core after generic
  semantic consumers migrate. Separate family, numerical and implementation
  identity; retain explicit rounding/reduction contracts and actual shape gates.

- **Source [ ] · L680:** Use one prepared-model serving adapter for validation/session/accepted
  step/committed output/cancel, retaining the original router/workers/roots.

- **Source [ ] · L682:** Implement sealed NativeCohort in the SAME node loop: authentic perrow
  record/runtime/prior/candidate/borrowedphase joins through validation, View/
  storage/finite certification and terminal grouped proposals, original physical
  cohort flight/Ready and single all-or-none publisher. Physical188/376 is an
  explicit request axis, not temporal tokens. Call-local body and enforcedmax8
  sessions preserve22root bound. Actual canonical47B4 source discovery passes;
  complete native arguments and genuine Rust188prefill→same-rootB4 remain open.

- **Source [ ] · L689:** Share immutable recipe/topology/SSA/storage/native candidates inside the
  existing record API; bind small source-issued invocation/root/phase data late.
  Current percall record charge4MiB must not multiply into permanent Bplan
  rebuild/hash overhead. No new template IR or firstrow provenance shortcut.
  Sol18 now integrated MAIN/ISO314selected source paths; Astra HIGH completed
  architecture-only review and accepted with no must-fix. Source/profile/shape
  cache40 retains original host charges; topology/source semantics Arc-shared,
  actual operation/provenance remains invocation-local; warm bind outsideMutex.
  Per-call record bound512KiB, conservative fullcache160MiB. Core201/Qwen87/
  GPU549/default+provider strict PASS. Original source/site/native validation and
  wrapper allocations remain. Both models' complete actual CUDA/state/fault/API
  plus streamed2B faults PASS; .8B quiet C1+70.73%/C4+28.81%/C8−2.58%, singlepass.
  Full assembled gate15 LAST PASS1752Rust/0failed/89ignored/269suites/allchecks;
  314sourcepaths/rootREADME unchanged. No zero allocation/general pipeline claim.
  Architecture review.
  Residual Sol8 binder now integrated MAIN/ISO316: concrete existing ColdModel
  cache40, genuine invocation validation outside lock, original retained
  witness/site charges512KiB each +64KiB owner. GPU551/provider+default strict
  pass; original joint release and both models' full real source/state/fault/API
  plus streamed2B faults PASS. Quiet .8B C1+78.62%/C4+26.67%/C8−1.09%, singlepass;
  six original owner closures healthy. Final isolated gate16 PASS1752Rust/0failed/
  89ignored/269suites/allchecks;316sourcepaths/rootREADME unchanged. Astra
  next-native pass is architecture/planning only; Sol HIGH applies the redesign.

- **Source [ ] · L712:** Before Gemma HIP merge: retain authentic source/snapshot lifecycle through
  native unknown/retirement; unsafe lowlevel boundary with one validated safe
  facade caller, no safe Any-owner proof. Keep fixed hardware/context/compiler/
  module policy in shared backend preparation. Sol44v5 implements these Astra
  corrections and complete source/state/lifetime qualifier in donor; reachable
  strict/source tests pass. Original frozen MAIN314+44 on x2 now passes full
  seven-case/all35/state/fullV/natural/lifetime matrix and fresh actual unknown
  retention. Guarded Gemma44 integrated MAIN/ISO343; successor shared physical
  owner/serving/performance stay unqualified. Prior316 final gate16 passed;
  next assembled gate follows coherent successor/affected physical checks.

- **Source [ ] · L722:** Demonstrate one forced ordinary versus optimized region/profile slice
  with joint liveness/observers and device-resident typed stage edges. Build on
  existing region metadata and physical lowering, without a universal framework.

- **Source [ ] · L725:** Later multidevice/MoE reuse: source/range/codec identity separate from
  physical slot/generation/placement; pin queued/captured/inflight readers,
  charge migration old+new/staging, preserve fairness and complete root shards.
  Backend tuples qualify CUDA/HIP/Vulkan separately. No current sparse,
  distributed or media execution claim follows from this review.


Owning section: [Owner additions — 21 Oct, resident stages and fusion](../plans/pipeline-composition/TODO.md#owner-additions--21-oct-resident-stages-and-fusion).

- **Source [ ] · L741:** Carry eligible stage outputs through typed leased device bindings with
  source/profile/root, owner/device/context/generation/range, layout/extents,
  access and actual producer dependencies. Stage boundaries alone introduce no
  host return, serialization, allocation, payload copy or synchronization.

- **Source [ ] · L745:** Prepare cross-stage resident handoff, device chains/graphs, exact fused
  regions and explicit bridges through existing ports/providers; force the
  accepted decomposition for comparison. Resolve finite compatible candidates
  outside the hot loop; no new interpreter, tensor runtime or execution IR.

- **Source [ ] · L749:** Plan joint placement/layout/liveness and admitted scratch/graph/staging
  across eligible producers and all consumers. Qualify caller-owned native
  component buffers and stream hooks; expose hidden pools/copies/waits and
  retain cases where a copy or smaller region improves complete-task cost.

- **Source [ ] · L753:** Keep qualified intermediates, model state and compact generation feedback
  on device. Use real event dependencies and bounded control/status transfers;
  preserve sampler/grammar, context grants, independent model publication,
  cancellation/fairness and output-credit boundaries. Require typed trained/
  codec bridges between models; graph composition does not erase host decisions.

- **Source [ ] · L758:** Explain and attribute each required materialization/copy/readback/wait and
  graph split. Compare forced ordinary, resident-chain, graph and fused paths
  under the same numerical/approximation contract, source and output consumers.

- **Source [ ] · L761:** Prove zero intermediate H2D/D2H payload traffic and no stage-only host wait
  on a qualified compatible fixture; test incompatible bridges/refusals,
  tails/ragged/multiple-consumer/debug/alias, cancel/backpressure/reload and
  unknown completion. Separately qualify trained complete-task results and
  actual physical peak/tails; start NVIDIA, then Strix Halo, without assuming UMA
  implies zero-copy. Appropriate real-source/physical and full check.sh gates.


Owning section: [Owner additions — 21 Oct, approximation/components/shared policy](../plans/pipeline-composition/TODO.md#owner-additions--21-oct-approximationcomponentsshared-policy).

- **Source [ ] · L773:** Support explicitly approximate profiles beyond derived weight precision:
  declared methods/ranges, changed semantics, held-out quality limits and
  permitted adaptive choices; separate variant correctness from original-model
  fidelity. Bind effective variant/state formats into cache/snapshot/graph keys.

- **Source [ ] · L777:** Permit interchangeable allocator/pool, provider, codec, scheduling,
  residency and transfer implementations under the original ownership spine.
  Define replacement boundaries and old-allocation retirement; test old/new
  coexistence, failure, graph readers, cancellation and unknown completion.
  Replace/rebuild unsuitable modules when real implementations justify it.

- **Source [ ] · L782:** Resolve one shared versioned configuration visible to participating
  modules, with explicit local overrides, bounded operational observations and
  explainable choices. Existing coordination admits joint batch/graph/draft/
  prefetch cost; test conflicts, stale observations and reload boundaries.

- **Source [ ] · L786:** Apply audited MIT/Apache static-native reuse first to every implementation
  and harness; otherwise directly port the smallest useful implementation and
  fixtures, establish faithful behavior, then integrate through our contracts.
  Preserve upstream notices; no Python/PyTorch production runtime is implied.

- **Source [ ] · L790:** Consolidate profile/phase/backend equivalence acceptance: solo/concurrent,
  B1/batched reorder/refill, draft off/on/every keep, fresh/restored/COW,
  ordinary/graph/fused and contiguous/paged. State required bitwise/error/
  distribution/changed-semantic relation; reject incompatible combinations.

- **Source [ ] · L794:** Exercise the first useful region/profile with one reused or ported
  component and the native correctness harness; preserve the baseline, complete
  state/physical gates and measured complete-request results. New abstractions
  must not delay current parity or require a second execution stack.


Owning section: [Recursive composition and profiles — owner request21 Oct, design first](../plans/pipeline-composition/TODO.md#recursive-composition-and-profiles--owner-request21-oct-design-first).

- **Source [ ] · L806:** Define primitive semantics separately from their kernel implementations;
  typed ports/shapes/source/numerical policy and declared state/read/write effects.

- **Source [ ] · L808:** Define a pipeline node that may reference a bounded subpipeline: one
  inference's operator/kernel regions and compound multimodal task stages use
  consistent composition laws while retaining their distinct value/frontier types.

- **Source [ ] · L811:** Define immutable profiles combining named pipelines and permitted source/
  arithmetic/workload/placement strategies. Separate defaults/preferences from
  non-overridable source, authorization, physical and completion requirements.
  A saved profile is not a live SourceIdentity, Ready or allocation permit.

- **Source [ ] · L815:** Compile hierarchical views into existing semantic/physical plans; legal
  flatten/in-line/out-line, exact region replacement, prepared shape selection,
  graph replay and optional fused kernels. Preserve two enduring representations,
  no new interpreter/runtime/model loop/allocator or per-token plan search.

- **Source [ ] · L819:** Specify child-region effects/exports, alias/liveness after fusion, late
  source/root/epoch/generation binding, cancellation, backpressure and completion.
  Inner mathematical regions prepare; original session writer publishes once.
  Compound task boundaries must not imply global rollback of already committed
  model/media stages or allow recursive independent publishers.

- **Source [ ] · L824:** Profile examples: resident interactive, concurrent throughput, long/shared
  prefix, memory-bounded dense27B; future sparse/derived-precision/media/distributed.
  Mark prerequisites, conflicts, unsupported/fallback and actual qualification.

- **Source [ ] · L827:** Compare minimal efficient kernel paths with ordinary decomposition and
  captured schedules; retain cases where fusion loses occupancy or overlap.
  Distinguish semantic nodes, submissions and actual device kernel invocations.

- **Source [ ] · L830:** After parity and matched baseline, measure source-only preparation
  (e.g. exact gamma widening/shift) and legal normalization-region fusion as
  early candidates; preserve casts, original model ownership and admitted bytes.
  Compare complete-request cost and actual dispatches before promotion.

- **Source [ ] · L834:** Review extension drills for a new primitive/model/provider/task without
  unrelated scheduler/API changes; define exact-source/all-state/physical and
  complete-request performance gates before implementing these abstractions.


### C — platform-and-release

Source: [.agents/plans/platform-and-release/TODO.md](../plans/platform-and-release/TODO.md#uncommitted). 15 literal markers.

Owning section: [Uncommitted](../plans/platform-and-release/TODO.md#uncommitted).

- **Source [ ] · L12:** Owner23Oct: bring Vulkan execution to CUDA feature/correctness parity;
  use ROCm/HIP for AMD including pvl-x2 gfx1151. Vulkan source catalogue
  landed in `19ff059`; the real offline build PASSED on x2 25Oct (v-build,
  1,006.6s, three artifacts) and v-admin/v-bootstrap closures are green;
  V cases are blocked on the v-resident validator/producer field fix
  (PM handoff §2.3) — no Vulkan parity or performance claim yet. Reuse existing physical
  identity/arbiter/service/queue/quarantine. Separate compiled, available and
  qualified source/layout/math capabilities; refuse before allocation/launch
  when unsupported. Preserve gfx90c launch hold and source/SDK acquisition rules.

- **Source [ ] · L21:** Apply the owner-approved [static-native reuse/direct-port rule](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md#reuse-first-across-all-implementations-and-harnesses)
  to all implementations and correctness tooling: exact MIT/Apache file and
  transitive license/NOTICE review, suitable Rust/static C ABI library first,
  otherwise faithful smallest-component port with attribution and fixtures.

- **Source [ ] · L25:** Prove actual final binary linkage for selected reused components across
  supported targets: native toolchain and ABI/error/thread/allocator boundaries,
  no accidental Python/PyTorch/foreign-server runtime, declared optional device
  interfaces, native fixture/diagnostic support and feature-isolated packaging.
  Statically linked components do not alone prove the entire binary is static.

- **Source [ ] · L30:** Verify shared effective-configuration explanation/revision handling and
  replacement compatibility across allocator/provider implementations; preserve
  original resource/session/completion authorities and old-reader retirement.

- **Source [ ] · L33:** Generalize the working typed forward plan into verified effectful semantic regions/task control, closed provider substitution, bounded shape/kernel caches and explicit command/resource legality; no new persistent IR/runtime without a real need.

- **Source [ ] · L34:** Prove artifact→model→compiled task→coordinator→output and explain-plan for supported tasks, including source-qualified preselected fallback and no selected-GPU-error CPU substitution.

- **Source [ ] · L35:** Run extension drills for one stateful semantic op, device/provider, non-token TaskProgram, quant/storage/API adapter and optional ParameterVersion/TrainStep seam; future training is not thereby implemented.

- **Source [ ] · L36:** Finish per-file source/model/license/NOTICE/SBOM policy, malformed-input fuzzing and ownership/security review, authenticated APIs/private caches and qualified driver/device safety.

- **Source [ ] · L37:** Verify Nix/module/native/cross packages and installer/release behavior on actual Linux/Windows/macOS target access; packaging definitions alone do not prove platform support.
  UX-11D native package realized and physically qualified on L5
  at 3ec574ab (CUDA12.9/ROCm7.2.3). Normal trusted Nix realization
  fetched the declared closure; no lock changes. 28573dc0 preserves
  real registry path patches in shared Crane dependency builds;
  3ec574ab preserves complete declared package source trees. Exact
  source integrity, native release, clean wrapper startup, discovery,
  Auto CUDA original 0.8B generation, precise HIP capacity and source
  refusals, joined retirement passed. Portable and six cross-target
  feature boundaries remain CPU-only. Wider platform realization
  remains open. See CURRENT_HANDOFF. Ordinary declared build dependency
  fetching is authorized under AGENTS.md; do not disable substitution
  or require new approval for cache misses. Keep locked/offline
  compilation, not unnecessarily offline Nix acquisition.

- **Source [ ] · L51:** Maintain minimal/default/composed CPU-free feature isolation, one lock/version authority and truthful unsupported capability behavior.

- **Source [ ] · L52:** Gate bounded compiler/autotune/AOT caches by source/device/driver/shape and retain negative candidates; no unbounded first-request search.

- **Source [ ] · L53:** Complete reproducible/signing/release policy and fair model/task/quality/performance matrices with cold/warm, p50/p95/p99, memory/energy and uncertainty. Push/tag/release remain separately authorized actions.

- **Source [ ] · L54:** Demonstrate compatibility/invalidation of operator/task/state/plan caches and bounded change radius before broader platform claims.

- **Source [ ] · L56:** Before a true zero-copy strided View is enabled, validate contiguity against stored value provenance and test public PlanValue retargeting. Current View physically materializes dense output; retain cached-element and dynamic range guards.

- **Source [ ] · L57:** Preserve one GPU-library service/queue/quarantine owner and cold generic-plan admission through packaging changes; verify actual final downstream links, not only compiler/type checks.


### C — programmable-service

Source: [.agents/plans/programmable-service/TODO.md](../plans/programmable-service/TODO.md#uncommitted). 46 literal markers.

Owning section: [Documentation and prerequisite](../plans/programmable-service/TODO.md#documentation-and-prerequisite).

- **Source [ ] · L1901:** Retain API-preview labels until the examples' actual public SDK and
  execution capabilities are qualified; remaining package/Web/About metadata
  proposals are separate from the applied README and diagram.

Start with current AGENTS.md, this checklist, service design
§§2–4 and 12–14, the [API contract](../plans/programmable-service/API_AND_PROTOCOLS.md), and the selected parallel lane below. The provider design and acceptance remain in [model acquisition](../plans/model-acquisition/TODO.md) and
[CLI source discovery](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md).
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


Owning section: [Parallel backend lanes — existing owners](../plans/programmable-service/TODO.md#parallel-backend-lanes--existing-owners).

- **Source [ ] · L2034:** Resume retained ROCm P3C work after the foundation exit through
  [CPU/GPU optimization](../plans/cpu-gpu-optimization/TODO.md) and
  [model execution](../plans/model-execution/TODO.md); preserve original evidence.

- **Source [ ] · L2037:** Run CUDA correctness/parity independently after the same exit through
  those existing backend owners and [serving](../plans/serving-and-speculation/TODO.md).

- **Source [ ] · L2039:** Coordinate shared source/build/device capacity; neither backend's result
  nor MCP completion is a prerequisite for the other backend's work.

Memory/serving work follows the [shared dependency split](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md#7-delivery-and-acceptance):
one common accounting/pool/scheduler owner, independent HIP/CUDA direct
consumers, then integrated elasticity on each ready backend. Basic bounded
scheduling does not depend on PS-E; live parking needs its PS-S continuation
scope. Concrete implementation items stay in the owning memory/serving TODOs.

These are scheduling/integration items, not duplicate backend acceptance lists.
Vulkan and optional compiled providers keep the later priority in the full plan.


Owning section: [PS-M — SDK-hosted MCP and native attachment](../plans/programmable-service/TODO.md#ps-m--sdk-hosted-mcp-and-native-attachment).

- **Source [ ] · L2072:** Project other native acquisition selections when needed; quant/filter/release
  selections remain native-only. Live policy and missing memory/tier capabilities
  retain their actual consumers.

- **Source [ ] · L2081:** Project other resource invalidations when their actual consumers require
  them; extend original owner publication coverage before promising full changes.

- **Source [ ] · L2086:** Add public OAuth interoperability and remote TLS when an actual deployment
  consumes them; the preconfigured private host does not claim that authorization
  contract or native M2 attachment.

- **Source [ ] · L2110:** Complete unlike-feature region/preparation/checkpoint/authoring result metadata
  portability. Current typed responses require the local DTO feature intersection;
  unavailable result variants refuse without inventing an outcome.

- **Source [ ] · L2116:** M2 foreground handle parity: `Client::connect`, attached ModelHandle,
  collected `.start()`/drainable cancellation and artifact transport. Borrowed
  direct owners stay direct.

- **Source [ ] · L2151:** Define future-action profile selection without mutating immutable host policy
  or redirecting admitted owners; original activation only validates a document.

- **Source [ ] · L2162:** Extend broader TUI attachment and serialized UI attach-or-embed.
  Add explicit upload/import only when an actual
  client-local data consumer needs that boundary.

- **Source [ ] · L2165:** Extend M1/M2 equivalence to foreground handles and unlike-feature metadata;
  owned control SDK/MCP operations, reconnect and host shutdown are implemented.

- **Source [ ] · L2167:** Keep public inference, browser-safe control and privileged experiments
  separate under the common native authorization rules.


Owning section: [PS-C — task and model composition](../plans/programmable-service/TODO.md#ps-c--task-and-model-composition).

- **Source [ ] · L2172:** C1: simple chain plus bounded typed acyclic task graph; terminal text
  fan-out/join/format and final streaming over original admitted model calls.

- **Source [ ] · L2174:** C1: typed edge identities/capacities/backpressure/context checks, independent
  stage sessions, legal cancellation and staged publication.

- **Source [ ] · L2176:** C2: source-bound authored model with recognized primitives/reusable regions,
  actual parameter roles/numerics/state and one generic catalog/load adapter.

- **Source [ ] · L2178:** C2: generalize canonical values/outputs/state only for the concrete authored
  model; no second graph interpreter or canonical executable IR.

- **Source [ ] · L2180:** C2: validate intended model against independent specification/reference,
  then candidate lowering and all affected state against accepted semantics.

- **Source [ ] · L2182:** Joint exit: authored model in a useful task graph, through SDK first and
  MCP projection when available; C1 and C2 can progress independently.


Owning section: [PS-K — execution mapping and transforms](../plans/programmable-service/TODO.md#ps-k--execution-mapping-and-transforms).

- **Source [ ] · L2187:** K1: extend requested/prepared/executed many-to-many provenance with actual
  artifacts, placements, lifetimes, dependencies, bridges and unavailable detail.

- **Source [ ] · L2189:** K1: explicit typed resident kernel chains/layout/capture recipes through
  original providers and prepared ownership.

- **Source [ ] · L2191:** K2: execute one supported replacement covering at least two canonical
  semantic operations, preserving all escaping values/state/observations.

- **Source [ ] · L2193:** K2: preserve finite-precision rules, post-mapping physical liveness and
  qualified cancellation boundaries; compare the connected plan.

- **Source [ ] · L2195:** Distinguish source operations/submissions/dispatches, logical/measured bytes
  and fused-region timing; never invent missing internal measurements.

- **Source [ ] · L2197:** Save/rerun actual mappings. Unsupported requests stay explicit; a slower
  correct primitive can remain reusable without production selection.

- **Source [ ] · L2199:** Work on existing models immediately; new-definition mapping waits only
  for its particular C2 model, not generic task graph/MCP/parity completion.


Owning section: [PS-E — profiles, experiments and policies](../plans/programmable-service/TODO.md#ps-e--profiles-experiments-and-policies).

- **Source [ ] · L2204:** E1: record supported workload observations with exact/sampled/aggregate/
  unavailable provenance; metadata profiles are not exact replay inputs.

- **Source [ ] · L2206:** E1: authorized replay or declared synthetic workloads, full offered-work
  outcomes, correctness/state, latency/goodput/fairness and resource costs.

- **Source [ ] · L2208:** E1: bound trials, compilation, time, retained artifacts/traces, workspace,
  concurrent trials and live-serving interference.

- **Source [ ] · L2210:** E1: persist recipes/attempts/results/lineage and truthful no-gain outcomes;
  initial comparisons use existing qualified variants.

- **Source [ ] · L2212:** E2: finite prepared policies with actual phase/cohort/shape/layout/state/
  target/resource guards; common allowed variants for cohort members.

- **Source [ ] · L2214:** E2: pin session policy membership; qualify transitions and pre-submit
  baseline fallback while retaining submitted failure/retirement behavior.

- **Source [ ] · L2216:** E2: reuse F3 activation/coexistence and account retained code/captures/
  parameters plus peak concurrently live scratch/state.

- **Source [ ] · L2218:** E2: actual guarded selection, capacity/no-match, old sessions, generation
  conflict and bounded observation on a declared trial route; no speedup required.

- **Source [ ] · L2220:** Keep production policy unchanged without qualified gain. Add background
  bounded retuning with hysteresis only as a consumer of this same loop.


Owning section: [PS-S — qualified continuation](../plans/programmable-service/TODO.md#ps-s--qualified-continuation).

- **Source [ ] · L2225:** Extend qualified neural checkpoints with task/RNG/input/output/session
  frontiers and explicit source/backend/layout compatibility.

- **Source [ ] · L2227:** Implement supported continue/resume/rerun/fork using original state and
  durable command recovery; preserve emitted versus consumed output.

- **Source [ ] · L2229:** Qualify a real single-model stop/restart/continue first; add concrete
  pipeline stage/edge continuation when C1/C2 contracts support it.

- **Source [ ] · L2231:** Add state migration only for actual useful qualified pairs; no universal
  restoration claim from saved recipes or metadata.


Owning section: [PS-X — isolated extension](../plans/programmable-service/TODO.md#ps-x--isolated-extension).

- **Source [ ] · L2236:** Isolate bounded compilation/artifact intake and a real native trial.

- **Source [ ] · L2237:** Implement parent-issued resource envelopes, actual IPC admission/supervision/
  completion/retirement with the first resource-consuming child.

- **Source [ ] · L2239:** Preserve unavailable/quarantined domains on unknown completion; child
  process_shared and process death cannot mint/release global resource credit.

- **Source [ ] · L2241:** Qualify an honest dedicated/maintenance GPU scope first where needed;
  shared-device and GPU-fault containment claims require their own acceptance.

- **Source [ ] · L2243:** Execute a newly supplied known-contract implementation, record checks and
  benchmark results, and preserve its isolation during ordinary preparation.

- **Source [ ] · L2245:** Separate numerical/performance qualification from trusted in-process
  promotion or live activation; enforce the explicit trust boundary.

- **Source [ ] · L2247:** Extend missing semantics/providers by controlled normal build/host
  replacement unless a real supported extension ABI exists.


### C — serving-and-speculation

Source: [.agents/plans/serving-and-speculation/TODO.md](../plans/serving-and-speculation/TODO.md#uncommitted). 58 literal markers.

Owning section: [Elastic context / direct paged execution — 28 Nov](../plans/serving-and-speculation/TODO.md#elastic-context--direct-paged-execution--28-nov).

- **Source [ ] · L58:** Integrate qualified direct page-table append/attention and mixed
  recurrent/conv domains through existing forward/StateRoot owners.
  Bound tile/append scratch; no full-context gather on the selected direct
  path. Retain the accepted CUDA gather/contiguous baseline; Vulkan later.

- **Source [ ] · L62:** Separate bounded queued-request, retained session/state and active
  operation admission. Reuse original parent-scoped quotas and credit/backing
  conversion without double charging. Executor demand quotes exact incremental
  page/COW/vector/table and transient peak needs for the actual phase/chunk/
  cohort; original admission supplies the permit before enqueue.

- **Source [ ] · L67:** Extend existing ready selection with bounded compatible cohorts,
  fit-aware prefill chunks/width, decode service gaps and aging of prefill
  and capacity deferrals. Preserve dependency/output backpressure; waiting
  rows retain state but no unrelated scratch. Requested priority/QoS remains
  within grants, hard capacity and guarantee isolation.

- **Source [ ] · L72:** Enforce progress beyond a one-step margin: retain completion/retirement
  capacity plus a selected bounded completion envelope or qualified reclaim/
  park/recompute or explicit elastic-exhaustion path. Stop growth/admission
  when none can progress; resolve the permitted victim observably and return
  capacity only after actual retirement. Never consume another guarantee,
  silently truncate/reset state or reclaim unknown work.

- **Source [ ] · L78:** Coordinate batch page/slot checkout and idle trim with memory owner.
  Cache eviction/idle return is not physical reclaim; expose pending/retired/
  quarantined backing and original credit return. Shared source/state owners,
  weights, captures and transfers compete under the same physical parent.

- **Source [ ] · L82:** Expose per-request/effective policy, wait reasons and actual accounting
  through common Service/SDK/MCP observations, with local native scheduling.
  Qualify Auto and useful concurrency using existing short/long/ragged/prefix,
  refill, slow-client and pressure scenarios: TTFT/ITL, goodput, actual peak/
  idle memory, copy/dispatch, fairness and source/state/cancellation/retirement.
  Validate the coherent batch; no per-helper acceptance cycle or new ledger.

- **Source [ ] · L88:** Tier-aware asynchronous IO with bounded queued bytes/concurrency:
  admit source/destination/staging overlap; restore before cohort entry.
  Deduplicate compatible fetches and preserve independent cancellation.
  Protect decode/guarantees and publish
  verified destination state before releasing its source. Prefix miss can
  recompute; safe live parking needs applicable complete continuation support.
  Compare enabled tier policies under existing mixed concurrent scenarios.
  Follow the [tiered cache contract](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md#5-tiered-state-cache-and-configurable-storage-providers);
  no synchronous storage read in resident decode or unqualified context claim.


Owning section: [OA-1 — async serving transport (26 Nov; after UX-P)](../plans/serving-and-speculation/TODO.md#oa-1--async-serving-transport-26-nov-after-ux-p).

- **Source [ ] · L264:** OA-6 final trained-model acceptance: authorize/acquire only pinned
  MiniLM-L6-v2 original Safetensors (~90.9 MB) and exact config/tokenizer/
  vocab/module closure, qualify actual learned vectors and tokenizer IDs
  against independent reference and real memory/cancellation. Bind
  qualified built-in loader/public eligibility and rerun actual SDK.
  No fabricated embedding or separate execution owner. OA-6 remains open.

- **Source [ ] · L311:** Remaining OA-7: natural speech/general quality qualification before
  built-in production model promotion; synthesis/streaming only actual
  supported capability, no new model acquisition without authorization.
  No second source/runtime or fake text.


Owning section: [OA-9 — Realtime and remaining modalities](../plans/serving-and-speculation/TODO.md#oa-9--realtime-and-remaining-modalities).

- **Source [ ] · L320:** OA-8 actual generation/edit/variation: no eligible approved learned
  generator found in visible existing source inventory. No acquisition.

- **Source [ ] · L332:** Remaining OA-9: additional actual qualified modes only; no implicit
  streaming ASR/voice from finite speech, no audio/tool/VAD simulation
  or WebRTC claim. Then OA-10 applicable endpoint matrix/SDK/lifecycle
  closeout with explicit missing capability rows.


Owning section: [OA-10 — Supported-capability compatibility closeout](../plans/serving-and-speculation/TODO.md#oa-10--supported-capability-compatibility-closeout).

- **Source [ ] · L349:** Independent qualified model/media expansion remains in owning
  queues; do not block ordinary supported text serving benchmarks on
  unauthorized acquisition or unimplemented capabilities.


Owning section: [Ordinary serving benchmark / bounded Phase 2 exit — 27 Nov](../plans/serving-and-speculation/TODO.md#ordinary-serving-benchmark--bounded-phase-2-exit--27-nov).

- **Source [ ] · L403:** Phase 3 fresh matched optimized ROCm/vLLM original-source
  0.8B/2B/27B campaigns; L5 authoring, X2 execution only. Missing
  media/encoder qualification remains separate, no acquisition.


Owning section: [Current continuation — 22 Nov 2026](../plans/serving-and-speculation/TODO.md#current-continuation--22-nov-2026).

- **Source [ ] · L566:** Full isolated check.sh proceeds through CPU Clippy but stops at
  cache_prepare::role_and_staging_admission_fail_without_model_source_allocation
  (expected Error::Limit assertion). Investigate this separate CPU cache boundary
  before claiming the full gate. CUDA physical provider/correctness unchanged.

- **Source [ ] · L704:** Next HIP priority: localize shared prefill device costs after tiling.
  Keep actual shared composition; target remaining private GDN/conv/attention
  or projection throughput where measured. No speculative selector machinery
  or fixture proliferation. Restore unavailable pinned vLLM closure separately
  for fresh paired runs; no acquisition/repin merely to benchmark.

- **Source [ ] · L709:** Parallel CUDA correctness unit: localize and fix the deterministic C4/B8
  identical-lane divergence before using wider CUDA throughput as accepted evidence.
  The existing population benchmark is the reproducer; do not add a fixture corpus.

- **Source [ ] · L712:** After each coherent fix: rerun only the smallest real-model cells needed to
  prove correctness and compare against CURRENT_BASELINE. Prefer measured hot-path
  work over additional evidence administration.

- **Source [ ] · L779:** Treat X2 as a **shared physical resource**, not an exclusive test card.
  Record VRAM/KFD state before each run, execute only when the requested workload
  fits the currently available capacity, and verify only ZeroGravity's incremental
  process/VRAM/queue delta retires afterward. Existing KFD owners/VRAM remain
  other-workload baseline. Never reset/reclaim/restart/kill those owners merely to
  create an empty GPU. Missing27B/populated1K/2K references remain a separate
  numerical-acceptance blocker. **20 Nov update:** a near-empty274,448,384B/0% X2
  baseline was available and exact-current source plus the accepted private child-net
  wrapper were prepared successfully, but both installed clr7.2.4 closures fail
  `dlopen` because their LLVM22 requires GLIBC_2.44 while the current locked shell is
  glibc2.42. No HIP allocation occurred. Treat X2 ROCm model execution as environment-
  gated until that closure is repaired; do not weaken isolation or substitute SDKs.

- **Source [ ] · L791:** L5 remains the source/repository authority. X2 is execution/testing only and
  must be synced to the exact current l5 `main` before physical work; do not push
  merely to transfer local commits.


Owning section: [Expanded owner mission — 30 Oct](../plans/serving-and-speculation/TODO.md#expanded-owner-mission--30-oct).

- **Source [ ] · L797:** Finish ordinary correctness on `pvl-l5` CUDA `.8B`/`2B` through genuine
  active-context fit, and `pvl-x2` ROCm `.8B`/`2B`/`27B`. Current finite
  references/capacity checks do not fill missing routes or populated contexts.

- **Source [ ] · L800:** Qualify real C1/C4/C8/C16/C32/C64 scheduling, independent state, faults
  and shutdown; place higher concurrency on capable hardware, especially x2.

- **Source [ ] · L802:** Then optimize and execute every feasible matched vLLM cell under the
  [expanded campaign](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md). Per-run wins are the
  goal; preserve losses, active/offered widths and resource asymmetries.

- **Source [ ] · L805:** Use x2 resources as needed; continue without routine permission prompts.
  Only consequential external dependencies/decisions justify stopping to ask.
  This supersedes the earlier blanket benchmark deferral, not correctness gates.


Owning section: [Reviewed continuation — 29 Oct 2026](../plans/serving-and-speculation/TODO.md#reviewed-continuation--29-oct-2026).

- **Source [ ] · L815:** Owner resumed. Owned GEMM/RMS/rotary/attention now pass exact ordinary `.8B` cached47→50: full logits/all42/natural feedback and normal shutdown. Normal/fault lifecycle and final gate pass; long-active-context/2B numerical scopes need independent reference inputs; see [numerics](../plans/numerics-and-context/TODO.md). Original cuBLAS private interface remains correctly refused; no alternate allocator or relaxed reference.

- **Source [ ] · L816:** Then exact ordinary cached47→50 comparison, real after-launch cancellation/fault/retirement/shutdown, admitted context correctness and assembled gate. Reference capture alone closes none of those gates.

- **Source [ ] · L817:** Owner30Oct: continue through Qwen ROCm (HIP) on `pvl-x2` now; do not wait on wider CUDA reference gaps. Needed approved2B/9B/27B downloads may use canonical XDG cache. No subagents or benchmark detour; serving remains disabled.


Owning section: [Matched campaign checkpoint — 27 Oct](../plans/serving-and-speculation/TODO.md#matched-campaign-checkpoint--27-oct).

- **Source [ ] · L833:** Extend retained usage/timing for exact context prompt tokens and explicit
  provider-side prefill/first-token timing. Prepare strict canonical47, ragged
  47/57/62/67/72 and 512..32768 workload/lifecycle inputs under XDG state.

- **Source [ ] · L836:** After ordinary `.8B`/`2B` correctness, cached/fault/shutdown, long-context
  fit and final gate: execute one serial C1/C4/C8/C16, then admitted C32/C64 and
  context campaign with two balanced ABBA/BAAB repetitions; cold and warm stay
  separate. No 27 Oct timing has run.


Owning section: [Shutdown qualification — 26 Oct](../plans/serving-and-speculation/TODO.md#shutdown-qualification--26-oct).

- **Source [ ] · L843:** Replay applicable original-model/backend shutdown and fault scopes under
  their existing source/device gates before a benchmark qualification claim.


Owning section: [Current parity and post-parity optimization order — 23 Oct](../plans/serving-and-speculation/TODO.md#current-parity-and-post-parity-optimization-order--23-oct).

- **Source [ ] · L1039:** Profile and fix the .8B gap first, then beat the same matched vLLM C1/C4
  baseline without changing source/quality/caps. Broader2B/C8/ragged/repeated
  timing deferred by explicit owner priority; no unnecessary baseline sweep.
  Resident-head candidate passes all40 actual numerical calls/unchanged limits
  and all five fault scopes after narrow verifier recognizer repair. Quiet
  host phase diagnostic8requests/64forwards exact: binding3.629112s/enqueue
  3.021396s, nestedHead0.005158s/zeroH2D/zero checkpoints; original owned closure
  clean. Follow-on host unit passes fresh40+all5faults/14metadata guards/API24
  per-provider exact; strict GPU Clippy PASS. Fresh unprofiled canonical wave8:
  C1 native9.7748 vsstock38.0061 tok/s (6.54748s vs1.68394s); C4 native9.7972
  vsstock49.1130 (6.53247s vs1.30312s). All32 offers/256tokens exact, actual
  peaks1/4, batchmax1, all original owners/source/EOF close. Preliminary one
  pass only; still3.89x/5.01x slower, no certified win. Combined CPU+phase
  diagnostic finds memcmp70.66% of532 user-cycle samples/0lost; actual process
  6.72user+0.66system over6.77396wall. Nested bind3.074109s/enqueue2.945825s,
  complete/readback0.149683s; Head64launches/zeroH2D/checkpoints. CPU fractions
  are not GPU or wall fractions. Investigate deep GDN static-source identity
  comparisons at their shared metadata owner; do not weaken equality/authority.
  Exact static-source equality now preserves all field/content semantics while
  bypassing same-pointer+length text scans. Metadata10/strictGPU Clippy/joint
  release PASS; frozen pair4 passes fresh actual matrix40/all5faults and matched
  API24/24 per provider, exact output/state/owner closure. Fresh unprofiled pair4:
  C1 ZG40.4089 vsstock37.0951 tok/s (1.58381s vs1.72530s), native+8.93%;
  C4 ZG39.2740 vsstock48.2272 (1.62958s vs1.32705s), native18.57% lower.
  All32/32 offers/256tokens exact, original owners/source/EOF closed. One
  preliminary pass, no confidence/tail/fullparity claim. Actual HF batchmax1;
  source-safe B4 integration is under separate investigation, not yet a causal
  percentage attribution. Subsequent pair5 residentembedding reuse passes
  fresh40calls/allfivefaults/matchedAPI24offers192tokens perprovider. Quiet
  C1 ZG48.9151 vsstock38.8841tok/s (+25.80%); C4 ZG49.9998 vsstock50.4721
  (-0.94%), all32offers/256tokens exact/allfour owners/sourceclosed. Native
 64roots=forwards=outputs/432steps perarm/peak1|4/batchmax1. Singlepass only,
  no C4win/confidence claim. Periodic146path MAIN↔ROOT convergence preserves
  parents/freshmtimes; assembled gate5 PASS1645Rust/0failed/86ignored/265suites
  plus complete scripted checks. Later common preparation/cache work requires
  its own assembled gate and fresh physical/API checks. Models parallel.

- **Source [ ] · L1075:** Remaining .8B C4 optimization: source-safe HF physical coalescing/batching.
  Current CLI rejects native_rows, HFloaded batchNone/native_batchfalse and
  worker excludes originalHF; existing B2/B4/B8 BatchProgram requires GGUF F32.
  Reuse root-cohort validation/publication, not incompatible math admission.
  Unchanged N1 completioncohort needs genuine private lanes or registered
  cohort epochs/status taps; shared RMS/value/readback reuse must await actual
  completion. True BF16 B4 needs its own typed arithmetic/source/state lowering.
  Existing genuine47/57/62/67 B1 prefills then four distinct cached frontiers
  provide strong mixed-row/current-root oracles without another capture; test
  row permutations/all24boundaries/all42state/fullV/F32/feedback/fault closure.
  This is source planning; no B4 implementation or causal gap percentage claim.

- **Source [ ] · L1086:** After source/state/natural-serving parity, execute established short
  C1/C2/C4/C8 comparisons with unchanged source/profile/EOS/caps and original
  lifecycle controls. Then apply measured substantial generic improvements and
  rerun those profiles before long contexts and dense27B. Research alone adds
  no throughput/TTFT/goodput result.

- **Source [ ] · L1091:** After the already authorized matched benchmarks complete, implement
  graceful cancellation plus explicit forced/immediate cancellation with bounded
  escalation deadlines. Add hooks for detecting stalled progress, repeated model
  loops and runaway CPU work; allow the supervisor to break them cleanly. Define
  request/session/model scope, cooperative drain versus forced termination,
  timeout policy and observability. Release GPU/native/source resources only
  after confirmed completion/termination; keep unknown work fenced/quarantined.
  Cover disconnect, stuck execution, timeout/escalation and healthy-survivor
  recovery with real physical tests. Owner directive22Oct: defer this extension
  until after benchmarks; it must not delay the active parity/benchmark path.

- **Source [ ] · L1101:** Compose stable leased rows/diff metadata, compact readout, qualified
  production graph regions, exact fusion and true temporal prefill inside the
  existing worker. Price extra graph pools/padding, output backpressure and
  prefill/decode fairness; unknown capture/launch completion cannot eager-fallback
  through a fenced service.

- **Source [ ] · L1106:** Extend full-state branch verification before any proposer: prefix0..K,
  target correction, all recurrent/conv/KV/indexer/draft/RNG/grammar domains,
  EOS/stop and canceled/stale epochs. Compare n-gram/Recall/suffix, compatible
  trained MTP/block drafters and K=0 using useful complete-cycle work, not assumed
  acceptance or source kernel counts. Keep explicit sampler/distribution profiles.

- **Source [ ] · L1111:** Retain profile/shape/layout/source/context-grant compatibility at every
  batch/prefix/graph/proposal boundary; dynamic policy chooses only already
  qualified compatible variants. The user-facing profile combines pipelines,
  while original roots, physical admission and actual completion authorize work.

Research/priorities: [mechanism comparison](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md),
[optimization tasks](../plans/cpu-gpu-optimization/TODO.md),
[recursive composition](../plans/pipeline-composition/TODO.md).


Owning section: [Batching and paged-state follow-up — 21 Oct design only](../plans/serving-and-speculation/TODO.md#batching-and-paged-state-follow-up--21-oct-design-only).

- **Source [ ] · L1128:** Integrate both accepted GGUF/reference and newly qualified vLLM numerical
  profiles through the same session/worker/HTTP path. Bind profile/phase/schema
  to compiled plans and cache compatibility; reject incompatible state reuse.

- **Source [ ] · L1131:** Implement original-plan paged KV append and block-table QK/softmax/AV,
  preserving each profile's masks, positions, dtype/reductions and ownership.
  Qualify independent B1/B2/B4/B8, page boundaries and full logits/state;
  allocator/hybrid prefix/COW dependencies live in the
  [memory plan](../plans/memory-and-streaming/TODO.md).

- **Source [~] · L1136:** Extend bounded refill/regroup into fair aged chunked prefill/decode
  scheduling; qualify actual multi-token temporal prefill separately from
  request batching. **15 Nov fair-interleaving sub-slice accepted:** the shared
  engine owns a bounded fair-round policy above existing source/phase wave
  formation. Every eligible decode row is selected first; young prefill is
  deferred without dropping its original state/source owners; after two complete
  deferred rounds the oldest prefill wave must make progress. Round admission
  requires enough logical-token credit for one maximum admitted prefill wave plus
  every active decode row and refuses invalid/unbounded age/budget controls before
  worker/session creation. Focused model-neutral coverage passes 18 wave tests and
  14 worker tests, including owner retention/age rotation; strict engine clippy
  and production `qwen35-cuda`/CLI checks pass. Physical unequal-arrival HTTP
  qualification passes both approved 0.8B/2B CUDA models: B is admitted only
  after A's first actual ID, the first shared B2 cohort is no earlier than A
  output index 4, both sockets remain drained, CPU IDs/text/usage are exact, zero
  failed/refused/cancelled/discarded work, and final device use returns 41MiB.
  The complete `scripts/check.sh` command set is terminal-green on this exact
  source under isolated `native-gpu`: formatting/architecture, full GPU feature
  boundary, CPU clippy/workspace tests, minimal/core isolation, cache/source
  reference, serving/lifecycle, acquisition, release/installer/shell/Nix and
  qualification self-tests all pass. The monolithic connector wrapper itself
  disappeared during ordinary cached builds on repeated attempts without a
  compiler/test error, surviving child, cgroup OOM event or GPU residue; do not
  relabel those wrapper attempts as passes. This fair scheduling sub-slice is
  accepted from the complete constituent gate results. The broader item remains
  partial. The reusable native B2/B4/B8 equal-chunk candidate chain executes
  2..32 host teacher tokens through private candidate domains, keeps original
  session roots unpublished until one final all-row Ready, aggregates
  state/logit/readback/dispatch receipts and publishes one logical root advance
  for the whole chunk. **15 Nov 0.8B B2 functional physical acceptance:** the
  retained small `zerogravity-gpu` qualifier is now `temporal_prefill`, shared
  across B2/B4/B8. B2 proves abandoned 4-token rollback, one-root 4-token state
  publication, one-root 2-token terminal greedy, CPU/B1/full-all42 exactness,
  exact producer and final reserved0. The actual production CLI HTTP path passes
  prompt10 as chunks4+4+2 with CPU ID264/text ` a`, usage10/1, exactly3 B2
  publications, zero failures/refusals and final41MiB.
  **15 Nov temporal production checkpoint:** original2B independently
  passes full B2/B4/B8 resident qualification with CPU/B1/all42,
  rollback/publication/greedy/producer exact and final reserved0; retained bytes
  are 1,589,873,428 / 1,833,045,908 / 2,319,390,868. Two unsupervised B4 runs
  disappeared before temporal work; a heartbeat-supervised run completed exactly.
  Signed `eaec62d` promoted B4 and signed `8e6f14d` promotes **B8**. Production
  HTTP passes original0.8B and2B B4 as three exact4+4+2 B4 cohorts/publications with mixed
  JSON/SSE CPU text/usage exact, zero failed/refused work and clean retirement;
  B8 passes the same exact production contract on both sources. Retained2B B2 HTTP
  also passes. B2+B4+B8 now all select temporal4 with equal-frontier prefill.
  One earlier supervised0.8B B8 attempt remains incomplete. Canonical
  release-profile B2 remains open after another heartbeat-supervised thin-LTO
  build disappeared during CLI compile/link before the test ran, without terminal
  child/Rust/OOM/Xid/residue evidence; do not loop it.
  **Paged-state phase:** `0027c28`/`54340a6`/`1eb6e0f` establish the logical
  table, finite resident page ownership and actual CUDA COW materialization.
  Signed `3ac2059` adds a typed `StateLayout::Kv` page representation plus
  bounded gather-to-contiguous adapter without selecting it in sessions. K/V
  tables have distinct compatibility identities and paired frontiers. Final-byte
  RTX3060 page-boundary proof uses BF16 row512/page4 and a 4-page cap:
  frontiers3/4/5 gather byte-exact to contiguous (dispatches2/2/4), 3->4 performs
  two COW copies, 4->5 shares full first pages/reuses backing, prior state is
  immutable, inactive tails zero, capacity refusal and final retirement pass.
  Lower materialization and submitted-unknown quarantine cells remain green;
  production `qwen35-cuda` composition and strict clippy pass. The implementation
  also separates pre-submit fresh-target validation from post-Ready candidate
  validation, a lifecycle bug found by the first physical boundary attempt.
  At `dc6a188`, canonical session selection was still disabled; that commit adds
  the missing GPU-only bridge needed for the later wiring:
  transient `ResidentPagedKvStaging` exposes the exact old
  `StateBuffers::Kv` ABI, and private page appends can scatter only new rows
  from contiguous candidate staging under the same original flight while COWing
  the partial prior tail from immutable pages. Physical prior3->candidate4 passes
  with gather2, prefix-copy2, scatter-COW2, scatter-append2, no host readback
  after input, exact parent/child bytes and full retirement. The retained boundary,
  materialization and unknown-completion cells plus production composition/clippy
  remain green.
  Signed `53336b3` now lands the canonical `Domain`/root substrate itself:
  `StateBuffers::PagedKv` is a marker, `Domain` retains the actual paged owner
  and exact page lease/generation cohort, validation checks the original
  `StateRequirement::Kv`/source/service/readiness contract, legacy/native
  consumers fail closed, and single-session commit uses the factored original
  publication sequence. Physical roots0->3->4 publish successfully with2 page
  owners per committed frontier, exact displaced parent bytes and final release;
  all prior paged cells plus production composition/clippy remain green.
  **Production selection remains open.** Admission analysis rejects the earlier
  two-staging sketch: paged committed state + full prior staging + full candidate
  staging becomes three state envelopes at full context. Signed `ef9e4d4` now
  lands the one-staging execution contract: `StateBindingMode::KvInPlace`
  requires exact same fresh K/V lease identities for prior/candidate, and the
  actual ordinary `KvAppend` emits zero preparation launches instead of
  zeroing/copying the already-gathered prefix. Physical base3/capacity8 pass
  preserves the prefix, writes the new row exactly, leaves the tail zero and
  retires staging; all retained paged cells and production composition/clippy
  remain green. Next replace ordinary root allocation with hybrid admitted
  vector/page/staging pools, then select the paged route.
  Signed `93468b1` closes the Ready/snapshot semantics first: paged snapshot
  reads are typed, ordered and valid-tail bounded; physical partial/full snapshots
  plus4->3->4 restore pass. Ready classification permits only exact initialized
  full same-plane/index current-root pages as inherited, so3->4 has2 Writes and
  4->5 has2 inherited+2 Writes. The new pure hybrid inventory plan proves
  vector-root + staging + page maxima fit the old roots*state_bytes envelope and
  refuses insufficient active-fork headroom or heterogeneous page geometry.
  At `93468b1`, production selection remained open with physical pool
  construction and explicit page policy still pending.
  Signed `cb57e1d` now constructs the actual vector/staging/page pool owner and
  source-owned installer. Physical vector4+staging1+page24 residency equals the
  old67584-byte root envelope exactly and retires to0. Initial hybrid roots are
  zeroed vectors + empty paged KV; candidate allocation intentionally refuses
  until a current-root-aware path exists. Stable compatibility IDs use explicit
  numerical tags and checked physical/slab/capacity packing.
  Signed `b9b04aa` now lands the one-flight current-root candidate path itself.
  One `HybridCandidateBundle` owns Vector candidate + complete staging + all KV
  append plans; exact access deduplication merges current Reads and submitted
  Writes; gather precedes the unchanged ordinary program, scatter follows it, and
  only Vector + fresh/COW pages are promoted. Paged Domains materialize only
  after Ready. Physical one-Vector/two-KV base3->4 passes with gather4/scatter8,
  five Ready outputs, exact canonical Ready order/frontier4 continuation/zero
  tails and final resident0. The exact-current eight-cell suite and production
  strict checks pass.
  Signed `1413f72` adds the explicit low-level CUDA source-state policy while
  leaving public/default serving Contiguous. Paged source loading now requires
  `Paged { page_tokens, max_append_tokens }`, B1, and bounded positive policy;
  inventory/runtime append bounds are enforced. Invalid paged/native/bounds
  policy refuses before source IO. The original-HF differential compares
  Contiguous vs Paged full-vocab/all42 at page-1/page/page+1/2page+1.
  The approved managed0.8B/2B cache inputs are now visible on L5; original0.8B
  page4/append4 passes full-vocab/all42 exact at frontiers3,4,5,9.
  Signed `398e446` adds the matching source-real lifecycle target: prelaunch
  cancel, abandoned Ready, cancel-after-Ready discard, page-boundary commits and
  exact all42 restore to pre-boundary/boundary roots, final shutdown.
  Signed `3041457` corrects restore qualification to fresh root/epoch
  publication at the saved frontier. Cold-paged0.8B lifecycle is accepted by
  retained dotlink job `9feb1394...`: exit0,168.08s,
  `contiguous_warmup=false`, exact cancel/abandon/restore/all42/shutdown.
  Signed `e6aac53` removes the warmup/stage scaffolding and leaves the qualifier
  cold-only. Other intermittent null-exit jobs are signalled-Bubblewrap
  infrastructure events, not ZeroGravity failures. Correction: deployed dotlink
  v0.17.3 does not have main's `SharedProcessExit::Signal`; it records
  `ExitStatus::code()==None` for a signalled child, and its sandbox child is
  Bubblewrap. Timeout/cancel/failure use distinct statuses and Completed disarms
  containment before recording. Controlled inner/sandbox-shell SIGKILL paths
  report numeric137, while failure-time cgroup OOM/pids and restart/poll-failure
  evidence are0. A direct no-inner-supervisor cold run still reproduced null exit.
  **Original2B page4/append4 source-real acceptance is now green.** The repaired
  local native-GPU harness executes inside the existing Bubblewrap namespace.
  Dotlink v0.17.4 forensics correct the earlier interpretation: it logs every
  stop it initiates, and the relevant window shows only the explicit
  `job_cancel`; a silent long sleep survived until cancellation. Thus earlier
  SIGKILL9s are outside dotlink stop paths and do not establish a quiet-job
  watchdog or heartbeat requirement. With the model foreground and a heartbeat
  sidecar used only as harness plumbing,
  differential `38c1f321...` exits0 in703.17s with full-vocab/all42 exact at
  3/4/5/9, and cold lifecycle `744f36fd...` exits0 in438.18s with
  `cold_load=true`, exact cancel/abandon/restore/all42/shutdown.
  **19 Nov true in-flight cancellation gate accepted on original0.8B paged B1.**
  The qualification-only launch cut pauses only after the ordinary CUDA flight has
  actually enqueued work and before Ready. Known cancellation then waits for a
  physical status readback and retires the existing event without initializing
  submitted Writes or creating Ready: root/all42 remain exact, Vector/staging/page
  backing stays held until completion, returns to the exact preflight occupancy,
  replay commits successfully and final shutdown is clean. Dropping the same
  submitted future instead preserves the accepted fail-safe path: root binding is
  unchanged, service fenced, one event pending,396 submitted handles plus source
  completion owners quarantined and no pool reuse. Two externally SIGKILLed runs
  before terminal semantics remain incomplete; retained direct known-completion
  and heartbeat-assisted unknown-completion runs both exit0. Heartbeat is optional
  transport plumbing only. **19 Nov explicit high-level selector accepted without
  changing defaults:** public `QwenCudaStatePolicy::{Contiguous,Paged}` is exposed
  only through `ModelLoadRequest::QwenCudaWithStatePolicy`; that historical fixed
  `QwenCuda` Contiguous default is superseded by the21 Nov generic smart-config layer.
  Paged now admits native rows4/8
  through the same Hybrid owner; zero/out-of-context bounds still fail before
  source IO. Native B2/B4/B8 cohort state transport is implemented by reusing
  `OrdinaryCandidateState` gather/body/scatter per lane under one cohort flight.
  Contiguous B8 keeps its private-KV fast path; paged `KvInPlace` uses existing
  per-lane KV append. Focused policy tests, strict CUDA clippy and CUDA-serving
  composition check pass. The compact original0.8B Contiguous-vs-Paged B2/B4/B8
  prefill/decode/all42 cell is terminal-green: exit0 in306.84s, exact state/output
  and clean shutdown; two earlier external-SIGKILL attempts remain incomplete only.
  Public SDK paged serving is also terminal-green:8 concurrent page-boundary
  requests,2 outputs, native B8 observed for both Contiguous/Paged, exact token IDs,
  clean shutdown in340.78s. **Paged HTTP is now terminal-green** under the explicit
  child-private-net wrapper accepted by `4688cba`: the same8 concurrent page-boundary
  workload observes native B8 for Contiguous/Paged, exact token IDs and clean
  shutdown in358.07s. Strict test-target Clippy passes. Direct shared-net L5 still
  refuses `--require-private-network`; no isolation was weakened. Fresh matched-vLLM
  timing remains open because no local vLLM runtime is present and retained C8 data
  is not this workload. Full-gate composition found and fixed one generic
  `cuda-native` import boundary for shared hybrid inventory; targeted production
  `cuda-native` now checks cleanly. The warmed monolithic rerun was externally
  SIGKILLed later during ordinary-Qwen feature compilation with no diagnostic and
  remains incomplete. Matched-vLLM rerun is blocked by the retained pinned layer
  store no longer exposing the exact image ID to Podman from this connector; exact
  HF source remains intact and no reconstruction was attempted. **Prefix fork/COW
  substrate now passes physically:** fresh session, independent root, no replay,
  paged partial-tail3->4 COW, exact full logits/all42, immutable cached snapshot,
  clean shutdown in179.13s. **Bounded semantic prefix lookup/eviction is now
  implemented** in the shared engine with exact grouped compatibility, exact units,
  greatest-prefix/newest-tie lookup, duplicate refresh, deterministic FIFO eviction
  and explicit entry/weight caps; immutable payloads are `Arc`-shared and lookup
  allocates nothing. Two focused tests, strict engine Clippy and CUDA composition
  pass. **Scoped worker hit/miss is now accepted.** A validated nonzero
  `PrefixSharingScope` travels beside the queued request; ordinary `request_text`
  remains isolated and explicit `request_text_scoped` opts in. Generic worker restore
  verifies its cursor against actual executor frontier and caches only already-
  committed state-only prompt roots. Qwen owns a paged-only model-local bounded cache;
  contiguous state is unaffected. Physical0.8B page4/max_append64 prompt65 produces
  scheduler model-token deltas65 warm /1 same-scope /65 different-scope with exact
  output ID and clean shutdown in172.98s. The first run exposed and fixed retirement
  ordering by clearing cache snapshots before resident shutdown. **Trusted HTTP
  scoped hit/miss is now accepted:** `ServerBuilder::prefix_sharing_scope` supplies
  one fixed optional scope from the embedding application; no request field/header
  can set it, and unaware services reject scoped admission. Physical0.8B
  page4/max_append64 prompt65 over HTTP records scheduler model-token deltas65 warm /
  1 same scope7 /65 second-server scope8, exact output ID and clean shutdown in
 171.97s.7/7 server tests, strict serving Clippy and CUDA-serving composition pass.
  **Bounded live-snapshot eviction/cache invalidation is now accepted:** trusted
  `invalidate_prefix_scope` removes only currently retained entries for one scope and
  returns exact entry/weight totals; it does not cancel already-admitted work. Safe
  stale-scope handling is stop/drain admission, then invalidate; server lifecycle/
  scope switching alone does not purge.
  Qwen cache count=`2*active`, weight=`active*context`. Physical0.8B active1 proves
  FIFO prefix64 oldest miss/newer hit, purge2/128 + invalidated-scope miss, and512-token
  retained-weight pressure where prefix320 hits but prefix256 was evicted; final
  purge2/448, repeated purge0, clean shutdown in179.12s. Actual resident page-pool
  pressure is now qualified too: original0.8B page4/max_append64 cached prefix64 plus
 5952 externally held real pages fills6144/6144; the next tail returns prelaunch
  Capacity with unchanged root and no vector/staging leak, then exact full-logit
  recovery after release with all pages idle at shutdown in168.51s. One startup
  SIGTERM attempt remains incomplete only. Minimal Qwen diagnostics expose current
  prefix-cache occupancy/bounds and paged-pool allocated/idle/occupied/max/page bytes;
  no cumulative hot-path counters. Host/device OOM is not claimed. Physical overlap
  remains behind event/lease and independent-root gates.
  **Fresh overlap review checkpoint:** do not widen worker scheduling yet.
  `PhysicalQueue` is still single-active per physical card, `ResidentSubmission`
  completion is tied to trusted readback/physical retirement, and Qwen CUDA is pinned
  to one logical stream; more runnable work would therefore not establish physical
  overlap. The lower CUDA substrate now has a same-service fresh secondary stream and
  non-clone actor-owned event. Physical L5 proof records primary+secondary events
  before either wait on disjoint8MiB buffers; secondary was still not Ready on first
  query and both readbacks were exact (`P12_CUDA_SECONDARY_STREAM_EVENT_PASS`). This
  is explicitly a prerequisite, not a throughput/TTFT/ITL or prefill/decode overlap
  claim. **Resident event/lease in-flight ownership is now accepted:** one armed
  `ResidentSubmission` and one exact CUDA event stay coupled until explicit resolution.
  Known completion still requires original readback/validation before Ready;
  cancellation retires after event completion with writes uninitialized; unresolved
  drop fences/quarantines and retains the attached completion owner. Physical marker:
  `P12_CUDA_RESIDENT_INFLIGHT_EVENT_PASS ... queue_width_unchanged=true`.
  **Bounded multi-flight substrate is now accepted:** configurable active-ID set in
  `PhysicalQueue`, production registry still width1, and shared first-Submitted/
  last-Ready accounting over one prepaid model envelope. Existing event-ledger access
  admission remains authoritative. Physical bounded2 dual resident flights on distinct
  CUDA streams/outputs retire in reverse order with exact8MiB readbacks and reusable
  service (`P12_CUDA_RESIDENT_DUAL_FLIGHT_PASS`). Real Qwen/source feedback is now in:
  existing public B8 SDK,8 concurrent original0.8B,48+3, one warm then measured wave.
  Exact native B8 passes, but steady contiguous is4888.231ms/4.910 output tok/s and
  paged5080.588ms/4.724 tok/s. Mean first-token commits are4523ms/4567ms respectively,
  so prefill dominates; decode is ~44 tok/s contiguous and ~31-32 tok/s paged. The
  immediate bottleneck is not queue concurrency **or weight streaming**. Revalidation
  proves active8/context512 remains fully resident:18-root total2,076,877,813B plus B8
  runtime reserve still fits the4.5GiB provider envelope. The generic prefill cohort
  shares projections/stateless RMS but serializes the remaining stateful operators by
  lane; decode already has cached GDN batching and one-token B4/B8 attention. The
  stateless QK-RMS/gate/multiply/SiLU prefill lowering is retained: exact warm48+3 B8
  improved4888.231→4696.591ms contiguous (~3.9%) and5080.588→4907.715ms paged (~3.4%)
  versus the retained no-extension baseline. The historical captured engine
  is fixed B4/47 and qualification-only, so it is not a clean serving fallback. Next
  multi-token attention is now a reusable shared primitive and is wired into equal-row
  B4/B8 prefill groups; the warm48+3 wave stayed exact but TTFT was effectively flat
  (4696.591→4701.433ms contiguous;4907.715→5022.809ms paged), so attention is not the
  dominant remaining cost. Shared multi-token GDN prefill is now accepted: generic
  sequence-aware GDN geometry/workspace plus typed private-root import/export drives one
  B4/B8 cohort runtime over packed activations. Exact warm48+3 B8 moved4701.433→1007.301ms
  contiguous and5022.809→1160.106ms paged in the default unoptimized test profile.
  That profile is not a serving-performance baseline. The same commit/existing cell
  rebuilt non-LTO/opt1/codegen64 is183.932ms/130.483 output tok/s contiguous and
  242.488ms/98.974 paged, with exact tokens/native B8. This already clears the retained
  historical eager-vLLM B8 72.20 tok/s short-wave baseline on contiguous. Future perf
  feedback must use a matched optimized host profile. Continuous refill/regroup now has
  real public-SDK feedback too: active8/native8 with4 short +4 long survivors +4 queued
  rows exposed and fixed a reusable band-layout defect. Width8 cohort storage now retains
  exact B4 and B8 GDN ABI descriptors while sharing one max-width physical scratch arena;
  legal B4 fallback no longer binds B8 extents. Warm refill passed with `{4,8}` on every
  survivor/queued row, demonstrating B8→B4→refill→B8 regrouping. Opt1 goodput for68
  generated tokens:178.769 tok/s contiguous,136.488 paged. The first matched paged-gap
  optimization now removes host-zero allocation/H2D from paged KV staging and fresh-page
  initialization by reusing the bounded pinned device-side word-zero primitive. The same
  optimized8x48+3 SDK cell remains exact/native B8 and measures184.409ms/130.145 output
  tok/s contiguous versus205.724ms/116.661 paged, improving paged from the retained
 242.488ms/98.974 without moving contiguous materially; first-token commits are
 133.988/133.531ms. Physical zero work is now counted as dispatches, including Hybrid
  scatter accounting. The next shared transport slice now collapses per-page KV
  gather copies with a fixed15-page-pair/2-destination pinned ABI under the existing
 32-pointer ceiling; larger prefixes chunk through the same runtime-scalar kernel. The
 48-token/page4 workload therefore gathers12 key/value pages together instead of issuing
 24 page-copy launches per KV domain. The same matched cell passes exact/native B8 at
 176.800ms/135.746 tok/s contiguous and182.505ms/131.504 paged, leaving ~3.2%
  matched wall-time overhead. The final paired gather now also zero-fills the inactive
  staging tail when the bounded span permits it, eliminating the remaining two staging
  zero launches for this cell while preserving the explicit fallback for oversized or
  empty-prefix cases. The same matched cell passes at177.467ms/135.236 tok/s contiguous
  and180.520ms/132.949 paged, only ~1.7% overhead. The production refill shape was
  then rerun on unchanged `e72030c`:4 one-token +4 eight-token survivors +4 queued
  eight-token requests,68 generated tokens, matched opt1/codegen64/non-LTO. It passes
  at400.383ms/169.837 output tok/s contiguous and422.572ms/160.919 paged (~5.5%
  wall-time overhead), materially improving the retained old paged136.488 tok/s result.
  A device-scatter append-copy+tail-zero fusion was measured at421.159ms/161.459 paged,
  only ~0.3% faster than accepted source, and was removed rather than retaining another
  kernel path. The temporary refill probe was removed too. Fresh vLLM remains
  unavailable and is now explicitly owner-deferred. The admitted CUDA context ladder has
  now advanced through **4K,8K and16K on both0.8B and2B public SDK serving**:
  context-2 prompt +2 output, exact replay on a new session, exact GPU producer frontiers
  and clean shutdown. The retained qualifier is current-path capability evidence and
  does not substitute for the missing independent all42 populated archive. The first
  0.8B16K attempt was externally SIGKILLed during Rust compilation before test entry;
  clean residue/GPU/kernel checks plus a cached retry pass make that an infrastructure
  event, not a model result.2B16K passes too. The32K slice then invalidated the old
  admission assumption rather than producing a serving pass: the retained qualifier now
  accepts32768;0.8B32K was externally SIGKILLed twice soon after test entry, while2B32K
  public model load succeeded and the real qualifier ran~230s before external SIGKILL.
  Clean residue/GPU/kernel checks followed each termination. The old2B32K refusal came
  from the pre-streaming resident-weight calculation; shared source admission has had
  streamed-weight fallback since `d16f096`. Current32K storage is now closed from
  the loader's exact shared preflight:0.8B Resident total=3,427,684,813B;2B Streamed
  total=1,925,110,221B. The external SIGKILL also reproduces twice during compile-only
  current-source `cargo test --no-run`, before test entry, with no dotlink-cgroup
  OOM/CPU/pids-limit event and idle GPU. Do not force a refusal, add another context
  fixture, or retry-loop32K. Two later direct trace runs on the exact already-built
  optimized0.8B32K public-SDK binary produced one full pass and one external kill:
  run1 completed in185.18s with exact replay, independent sessions, exact producer
  frontiers and clean shutdown; run2 received `SIGKILL from outside` at~80.7s after
  >60s execution. So0.8B32K serving capability is now positively established once, but
  the old external-run reliability issue no longer obscures2B32K. Fresh matched optimized
  contiguous reruns stay alive normally and reproducibly hit the retained SDK's600s
  first-response timeout at~616–617s total, with no SIGKILL. Simple source-placement
  experiments (partial residency, state-path-first pack ordering, larger serial page
  through16MiB) did not materially improve that boundary. The actual fix is explicit
  paged-state admission with physically reachable COW-page pricing: it preserves the same
  four logical lifecycle roots while keeping all2B32K weights resident. Same32K capacity,
  1024-token public A/B is283.22s contiguous-streamed vs28.56s paged-resident (~9.9x),
  and the retained full32766-token paged run passes in224.80s execution/260.34s wall with
  exact replay/frontiers and clean shutdown. Canonical `QwenCuda` now runs Enabled smart
  config and jointly resolves state representation + native cohort width from exact current
  admission: resident weights first, then widest qualified B8/B4 cohort, then Contiguous
  as a tie-break. User values still win per knob under Enabled. The existing active8 SDK
  cell with native width unspecified Auto-selects8 and physically publishes `{8}` for both
  Contiguous and user-Paged halves at135.979/133.004 tok/s. No benchmark result
  from the earlier killed
  short2B B8 attempt is retained; do not return to residual paged micro-tuning.

- **Source [ ] · L1499:** Run profile-matched batching/paging/prefix-hit/overlap ablations and genuine
  pinned-vLLM comparisons: established short C1/2/4/8 first, then qualified long
  contexts. Record quality/full-state acceptance, true ITL/TTFT tails, committed
  SLO-goodput, offered/rejected/canceled work, fairness, actual dispatch/copy
  counts and physical memory/fragmentation. Preserve old-profile regressions;
  code presence or fewer launches cannot close serving/performance parity.


Owning section: [Resumed correctness-first continuation — 21 Oct](../plans/serving-and-speculation/TODO.md#resumed-correctness-first-continuation--21-oct).

- **Source [ ] · L1526:** **P12 ordered SiLU integration:** private CUDA B1/B2/B4/B8 operator
  passes204 physical old-GPU/CPU differential cases,171562710 exact bit
  comparisons and five fresh failure/abandonment processes. All17 intermediate
  checkpoints, status, canaries and original lease/quarantine ownership pass.
  Independent source review and candidate CUDA/Vulkan/default strict checks
  plus two row-partition tests pass. Candidate library, qualifier, server,
  worker and HTTP release artifacts compile; the exact-source diagnostic
  file-transport unit passes. Paused at the owner's request before starting
  the prepared60-case physical matrix. Full-model integration remains unaccepted:
  complete PTX/loaded-code witnesses, model/StateRoot/serving regressions, both
  original release parity routes, isolated full gate and fresh timing/count
  comparisons remain pending. Existing truncated PTX dump filenames overwrite
  specializations; retain that failed evidence and qualify a collision-safe
  diagnostic before claiming complete instruction coverage.

- **Source [ ] · L1541:** **Stock2B loader and matched benchmark:** genuine pinned stock2B
  V4 plain/observed loader and independent comparison now pass: all335
  stored tensors inventoried, exact15 MTP exclusions and320 backbone roles;
  both complete vocabularies,496640 native BF16 logit words, remain exact.
  Source/runtime and owned process/group/container/EOF cleanup pass; retain
  the original V3 observer refusal. Both model loaders are prerequisites,
  not cross-engine/full42/default-graph or throughput qualification.
  Actual0.8B eager HTTP policy passes for both providers: identical47 prompt
  IDs, original Rust tokenizer, effective greedy/EOS settings, observed
  cgroup12GiB/swap0/CPU4 caps and authenticated GPU process membership.
  Original owned cleanup closes. Podman unresolved HPIDs establish no
  ownership; every sampled GPU PID must match the numeric owned subset.
  Generated IDs differ under the declared activation/cast profiles. Actual
  0.8B full-output quality covers seven prompts; quality equivalence remains
  unqualified. First unprofiled eager/cold-process/solo comparison completes
  all eight ABBA/BAAB samples: four requests/32 raw tokens per provider.
  Median TTFT13.400s native versus1.561s stock; stock is faster here.
  Cold-process means first request after readiness, not storage-cache cold
  or complete startup latency. Both providers are internally stable, but
  cross-engine IDs/text/usage differ. One stock sample coalesces delivery;
  individual-token ITL and source-correct SLO-goodput remain unqualified.
  The2B eager/cold-process/solo run also completes all eight samples:
  four requests/32 tokens per provider, identical raw IDs/output hashes/
  usage/finish on that one prompt. Median TTFT14.540s native versus1.562s
  stock; all samples have individual token delivery, native ITL p95
  0.186–0.199s versus stock0.026–0.030s. Seven-prompt2B quality remains
  unqualified despite five matching full texts; this prompt establishes no
  numerical equivalence. Finish default-route, warm/concurrent workloads
  and physical counts;
  this bounded observation does not establish numerical or serving parity.

- **Source [ ] · L1572:** **Production CUDA graph admission:** signed `5bf440d` first made the
  graph identity/pin/replay/owner substrate available to production `cuda-native`
  without selecting it. Signed `db7be60` now adds explicit opaque graph-resource
  admission through the **same** resident ledger/provider envelope used by managed
  buffers and other foreign driver resources; no second ResourceArbiter domain was
  added. The policy reserve is deliberately labeled policy, not measured CUDA
  internals:64KiB control + one4KiB page per prepaid source-dispatch slot + Rust
  graph/receipt/lease-access-vector metadata. It is reserved before `graph_prepare`,
  can grow only before capture starts, must cover the captured dispatch count,
  travels with CaptureWindow/CapturedResidentGraph/quarantine owners, and releases
  only after the existing trusted retirement path. Capture and retirement queue
  work declare that already-prepaid footprint as `AllocationClass::Other`; the
  physical queue remains scheduling-only and never charges the global envelope
  twice. Actual CUDA driver graph bytes/node enumeration remain **unqualified**.

- **Source [~] · L1616:** One later repeat observed a transient post-capture total resident-byte
  mismatch of exactly15,339,840 bytes with pending_events=0 and an empty physical
  queue. The run failed closed before replay. The condition did **not** reproduce
  in four consecutive subsequent physical runs; all four returned41MiB and the
  final strengthened run explicitly proved charge-retained-while-live=true and
  charge-released-on-retire=true. Do not weaken the idle invariant. If it recurs,
  the `81b7c71` witness reports warm/steady foreign bytes, graph resource bytes,
  charge count and Arc strong counts so the actual ownership boundary can be
  localized. CUDA driver-internal graph bytes/node enumeration remain unqualified.
  This is correctness/lifetime qualification only, not graph performance or
  production serving selection.

- **Source [ ] · L1687:** **P12 fused continuous GPU serving:** extend the accepted CUDA B2/B4/B8
  HTTP path with paged hybrid KV/recurrent cache, physically safe
  prefill/decode overlap and fairness. Unequal decode frontiers and
  compatible refill are accepted within the B7 source/context scope.
  Extend full-logit/StateRoot qualification to other advertised trained
  profiles/backends and full GPU prefill. Measure actual p50/p95 TTFT,
  true token ITL, committed SLO-goodput, fairness, memory and physical
  dispatch counts against genuine pinned vLLM V1 with equivalent
  source/quant/tokenizer/hardware, cold/warm conditions and caps.
  Local release smoke and fewer launches do not qualify performance.
  Separate native0.8B B2 CUPTI diagnostic records64328 actual kernels and
  64328 successful direct launch calls, zero dropped records and exact source
  counter delta; plain/observed complete outputs and owned retirement match.
  A fresh accepted-baseline0.8B canonical C1 diagnostic also validates all
  four native/stock plain/observed processes:236270 actual native kernels
  and direct launches equal the source delta, zero dropped records/errors;
  exact provider-internal outputs and original owned retirement pass.
  Stock public profiler records9318 kernel activities/8810 host launches,
  but its losslessness/all-process coverage remains unverified. Independent
  validators and ROOT/peer metadata reviews pass. These observations qualify
  the native windows only; complete matched hardware counts, profiler device
  allocation admission, source-correct goodput and profiled timing remain
  unqualified. Equivalent default-route/warm/concurrent vLLM timing stays open.

- **Source [ ] · L1711:** Connect accepted core `ContextOwner`/`ContextReader` snapshot
  capability to the real router's authenticated session/turn frontier:
  source-scoped application/shared grants, per-application and per-tenant
  ownership, immutable complete context records, explicit ON/OFF context
  selection, short-lock optimistic source epochs and cancel/revoke
  invalidation. Recheck `require_fresh` at TaskCoordinator delivery and
  bind source/graph generations to model/media StateRoot publication.
  DecisionAdapter is a typed callback boundary, not trained NanoJev
  logits or actual ASR context support. Cross-session/host source sync,
  bounded CPU staging and QoS, media quality A/B and revocation/stream
  cancellation remain open.

- **Source [ ] · L1723:** One router must snapshot each enabled, source-granted context
  stream at the declared turn/graph epoch before live ASR. Default only
  committed user/assistant session content; explicitly selected tool
  call/result, application-owned system/developer prompts and authorized
  shared/cross-user records are eligible. Strict source ownership and
  requested grants, not a blanket category blacklist, govern access.
  No same-turn LLM feedback loop or unauthorized sources/tenants, raw
  unowned KV pointers or tool-secret leaks. The ON/OFF toggle leaves
  typed graph topology stable; OFF performs no retrieval. Bound
  configurable 4KiB..1MiB plus physical admission, ordered filters,
  typed decision models, credit/backpressure, stale ACKs and source-real
  accuracy/consent tests before live mode.

- **Source [ ] · L1736:** Make YAML/repeatable-flag compiled pipeline configs a first-class
  source-bound router input: many model IDs, many typed component DAGs,
  many explicit protocol/route bindings within ONE process; one model
  can serve standalone chat and ASR→diarization→LLM→TTS. Preserve
  direct one-model CLI execution with no config requirement. Current
  pipeline check is pure scaffolding; implement model residency,
  admission, TaskCoordinator execution, generation/hot reload and
  authenticated OpenAI/SSE/WebSocket/WebRTC transport, then enable
  pipeline run/serve only after source/physical tests.

- **Source [ ] · L1745:** Distinguish model-trained MTP weights and Qwen Flash-Next
  learned n-gram embedding bank from runtime n-gram/suffix
  speculative decoding (no extra source required). Verify
  accept/reject and complete rollback/grammar RNG across
  QSA/GDN/MoE before any speed claim.

- **Source [ ] · L1751:** Implement canonical TaskRequest/coordinator workers and CLI/SDK/API integration, model routing/residency lifecycle, explicit supported OpenAI/Anthropic interfaces, streaming/tools/reasoning/schema/sampling and truthful capabilities.

- **Source [ ] · L1752:** Enforce separate API/tenant payload, queued-prefill/residency and physical active-step admission; bounded overload, cancellation, disconnect, stale epochs and output backpressure.

- **Source [ ] · L1753:** Add real compatible continuous/grouped batches, aged chunked prefill, decode/media fairness and finite joint batch/draft/expert/kernel/placement plans; no per-token catalog/JSON/global-lock work.

- **Source [ ] · L1754:** Finish Qwen basics before optimizations; enumerate the complete pinned llama.cpp/vLLM union, public and internal surfaces. Preserve 105 provisional groups/145 document seeds and CLI/API frontiers as unreviewed inputs, not exhaustive parity.

- **Source [ ] · L1755:** Implement every applicable sampler/logits-processor/RNG/logprob/grammar/tool/stop/reasoning composition and its independently verified outputs.

- **Source [ ] · L1756:** Qualify target-authoritative MTP, draft model, n-gram/suffix, EAGLE, DFlash/DFlash2, DSpark and related registered strategies; DSpark2 exact primary source/version remains unresolved.

- **Source [ ] · L1757:** Test all accepted-prefix lengths, target-distribution correction, target/draft RNG/grammar ownership, full KV/recurrent/index/media rollback, physical branch admission and authentic cancellation/quarantine.

- **Source [ ] · L1758:** Jointly benchmark material combinations, adaptive depth/backoff and all offered/rejected/canceled work: committed SLO-goodput, TTFT/ITL tails, fairness, memory and energy versus equivalent pinned vLLM/V1/Omni.

- **Source [ ] · L1759:** Preserve zero untriaged frontier/disposition requirements before any full-parity claim; synthetic acceptance, fewer launches and competitor measurements do not establish local parity or speed.


## Appendix D — additional current specification and release markers

These markers are outside owning TODOs. They retain design/release scope and may duplicate a current owner; they do not create an alternative queue. Excluded: rulebook examples, root queue summaries, historical handoffs/prompts, this companion and archive files.

| Specification/release file | Literal markers |
| --- | --- |
| [.agents/docs/SECURITY_AND_RELIABILITY.md](SECURITY_AND_RELIABILITY.md) | 12 |
| [.agents/plans/FULL_IMPLEMENTATION_PLAN.md](../plans/FULL_IMPLEMENTATION_PLAN.md) | 38 |
| [.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md) | 1 |
| [.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md) | 1 |
| [.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md](../plans/cpu-gpu-optimization/BACKEND_PARITY.md) | 5 |
| [.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md) | 12 |
| [.agents/plans/pipeline-composition/FORMATS.md](../plans/pipeline-composition/FORMATS.md) | 6 |
| [.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md) | 8 |
| [docs/PUBLICATION_AND_REVIEW_CHECKLIST.md](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md) | 11 |

Total: **94** literal markers in **9** files.

### D — SECURITY_AND_RELIABILITY.md

Source: [.agents/docs/SECURITY_AND_RELIABILITY.md](SECURITY_AND_RELIABILITY.md).


Owning section: [12. Release security checklist](SECURITY_AND_RELIABILITY.md#12-release-security-checklist).

- **Source [ ] · L104:** Defined model file trust and network resolver policy.

- **Source [ ] · L105:** All external source/data licenses reviewed.

- **Source [ ] · L106:** No unchecked parser arithmetic or format downgrades.

- **Source [ ] · L107:** Public HTTP exposure is explicit and protected.

- **Source [ ] · L108:** Model-state snapshots private, bounded and versioned.

- **Source [ ] · L109:** Physical RAM admission and APU watchdog exercised on hardware.

- **Source [ ] · L110:** Fault injection on expert slots, snapshots, kernels and cancellation.

- **Source [ ] · L111:** No execution of arbitrary Python model/plugin scripts.

- **Source [ ] · L112:** Distributed transport identity/credential and fail-closed policy.

- **Source [ ] · L113:** GPU memory/FFI unsafe blocks audited and sanitizer tests recorded.

- **Source [ ] · L114:** Secrets/model traces excluded from CI and release artifacts.

- **Source [ ] · L115:** Performance and quality claims link reproducible evidence.


### D — FULL_IMPLEMENTATION_PLAN.md

Source: [.agents/plans/FULL_IMPLEMENTATION_PLAN.md](../plans/FULL_IMPLEMENTATION_PLAN.md).


Owning section: [1.1 Semantic model and execution composition](../plans/FULL_IMPLEMENTATION_PLAN.md#11-semantic-model-and-execution-composition).

- **Source [ ] · L365:** Reconcile model/source/format/codec/task registration and crate boundaries
  against the live Fabric transition. Keep family-specific mathematics in
  model crates, shared mathematical operators in core/shared libraries, and
  physical execution in backends. Remove only obsolete wiring; retain useful
  correct primitives and numerical variants.

- **Source [ ] · L370:** Preserve one authoritative source-bound `ModelProgram` / `ForwardPlan`
  and prepared physical executable. Typed values, state effects, layouts,
  regions and task dependencies determine valid execution. Distinguish a
  mathematical region, a native ModelAssembly and a multi-model TaskPipeline.
  Recursive composition is a semantic/planning view, not a recursive second
  runtime.

- **Source [ ] · L376:** Complete the existing `RegionExecutionProvider` / `PreparedExecutable`
  / `ExecutableBundle` seam for closed regions and whole-model regions.
  Preserve the original model/source identity, numerical contract, shape
  constraints, input/output bindings and state effects. No arbitrary
  subgraph replacement that bypasses the authoritative plan.

- **Source [ ] · L381:** Separate cold policy from physical capability: explicit backend,
  implementation/provider identity, numerical/approximation profile,
  execution mode and resolved region choices. Select a qualified executable
  at preparation or an explicitly supported committed-root boundary. Shape
  misses use a qualified pre-enqueue decomposition or refuse. Submitted
  failures cannot be retried as another provider on the same root.


Owning section: [1.2 Native and compiled provider architecture](../plans/FULL_IMPLEMENTATION_PLAN.md#12-native-and-compiled-provider-architecture).

- **Source [ ] · L424:** Generalize only proven shared mathematical contracts: keep the dense
  seam and add bounded native row-wise, normalization/gating, rotary, attention,
  recurrent, convolution and quantized operators as real consumers require.
  Keep compact row/batch layouts and explicit precision; avoid forcing every
  operator into GEMM or a universal dispatch object.

- **Source [ ] · L440:** Make borrowed device views and external execution/completion integration
  possible without promising universal zero-copy interop. A provider may
  plan/reuse local intermediate storage inside its admitted region. When it
  cannot import caller buffers or use the original stream, admit its internal
  memory and actual synchronization/transfers explicitly. No provider may
  publish StateRoot, schedule independent sessions or hide unaccounted memory.

- **Source [ ] · L446:** Keep provider features independently optional. Native execution and all
  primary model loading remain usable with no graph compiler installed.
  Concrete MIGraphX/TensorRT/IREE/ONNX Runtime build, runtime bindings and
  model/region support are Phase 6 work, not foundation exit requirements.


Owning section: [1.3 Immutable source and model lifecycle](../plans/FULL_IMPLEMENTATION_PLAN.md#13-immutable-source-and-model-lifecycle).

- **Source [ ] · L453:** Complete shared source acquisition/import/cache, verified shard/index
  and tensor-window identities, license/authorization, exact snapshot
  selection, config/tokenizer/processor/adapter validation and finite
  encoding/codec support. Preserve HF/Xet, GGUF, local and existing remote
  acquisition mechanisms; unsupported providers/format variants refuse
  explicitly. Native weights load without ONNX conversion or remote model code.

- **Source [ ] · L459:** Preserve one catalog/SDK source-lifecycle authority, transactional cache
  admission, cancellation, download resume, last-reader retirement and safe
  cleanup. Retain source provenance, checked metadata and byte bounds;
  avoid duplicate allocations for aliases and components. Make actual file
  descriptors, mappings and immutable readers the authority.

- **Source [ ] · L464:** Consolidate pre-Client fit/admission, stable device identity and source
  eligibility. Derive complete cold/prefill/decode/graph/provider/state/
  output cost and headroom from real geometry/physical observations; keep
  UMA overlap and host limits explicit. A typed capacity miss is distinct
  from a lifecycle error. No silent CPU/backend/profile substitution after
  work is submitted.


Owning section: [1.4 State, memory and scheduling](../plans/FULL_IMPLEMENTATION_PLAN.md#14-state-memory-and-scheduling).

- **Source [ ] · L473:** Close shared physical backing/range identity, original leases,
  immutable source readers, actual readiness and event-backed completion/
  quarantine. One ResourceArbiter; optional local allocator strategies and
  provider workspaces may vary under its authority. No global reset or
  reclamation of unrelated owners.

- **Source [ ] · L478:** Complete the common independent session-state and candidate-publication
  contract across KV, recurrent/conv and all required state domains.
  Paged/hybrid state, complete-domain prefix reuse and COW, bounded snapshots,
  cancellation/recovery and cache compatibility use the same StateRoot.
  Only actual completion and the original authority publish; unknown work
  retains all affected owners and fences the unsafe service.

- **Source [ ] · L484:** Implement the [elastic context and residency contract](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md):
  independent logical context limits, guaranteed or elastic admission,
  typed paged/fixed state, actual shared physical credit and completion-
  safe reclamation, direct native page-table attention and memory-aware
  scheduling. Preserve qualified contiguous/gather paths and numerical
  contracts. Use one memory owner with serving/backend consumers; extend
  the existing programmable Service/Client observations and policy
  boundaries. Distinguish queue/session/step admission, unused credit from
  physical backing, logical eviction from actual reclamation and saved defaults
  from live policy. Preserve an enforceable completion/reclaim/exhaustion exit.
  Optional tiers admit transfer peak and use full continuation for live parking.
  Delivery remains after PS-F1/F2/F3: one common memory/scheduling owner and
  independent backend consumers; integrated elasticity needs one ready backend.
  MCP, PS-E optimization and remote tiers are not prerequisites.

- **Source [ ] · L498:** Complete shared resident/paged/streamed tensor materialization and
  transfer-retirement boundaries. Preserve resident direct access with no
  mandatory host dispatch; actual SSD windows, page/weight cache, prefetch,
  bounded async IO and eviction policies mature in later native workloads.

- **Source [ ] · L502:** Finish model-neutral invocation/cohort, fair worker, batching/refill,
  backpressure, cancellation and task/pipeline control seams. Continuous
  batching, chunked/ragged prefill, speculation/MTP and multi-model placement
  share these owners. Do not grant unqualified execution modes from policy.

- **Source [ ] · L506:** Preserve typed media ports/clocks, realtime lanes and remote placement/
  transport boundaries without implementing every media codec or network
  topology now. Local single-process execution requires no network.


Owning section: [1.5 Library, build, verification and observability](../plans/FULL_IMPLEMENTATION_PLAN.md#15-library-build-verification-and-observability).

- **Source [ ] · L512:** Complete public Rust SDK and standalone serving library contracts;
  CLI/TUI/Web use the same runtime, catalog, configuration and control
  events, not a separate frontend-owned execution path. Keep model and
  backend features orthogonal, ordinary `all` free of diagnostic features,
  backend-only/model-only/serve-only dependency isolation and mixed GPU
  development shell. Integrate provider capabilities without requiring
  optional SDKs in default CPU builds.

- **Source [ ] · L522:** Close remaining applicable architecture/feature/test-boundary debt.
  Keep source, model arithmetic,
  quality, cancellation, physical readiness, state/root and real execution
  checks distinct. Qualify the existing working native paths; CUDA unresolved
  parity is an explicit gate before CUDA performance, not a pretext for
  starting its optimization campaign ahead of ROCm.

- **Source [ ] · L528:** Expose a common effective configuration, capabilities, resource
  snapshot, plan/region identity, structured error and execution metrics
  contract. Keep telemetry on demand, bounded and out of hot-path ownership
  decisions where possible. The UI builds on this rather than deriving
  semantics from logs.

**Exit:** one source-authenticated native run via public SDK/CLI; real supported
backend/provider paths use the common mathematical and physical contracts;
closed-region prepare/bind/retire seam accepts native semantic regions and
verified source bindings independently of artifact format, with explicit
unsupported capabilities; native paths require no ONNX or graph SDK; no new
ownership plane; feature and applicable full workspace
gates pass. Document remaining model/device/quality holds, not implied
support. Detailed owners: [composition](../plans/pipeline-composition/TODO.md),
[regions](../plans/pipeline-composition/REGIONS_AND_PROFILES.md),
[profile/reuse policy](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md),
[Fabric transition](../plans/fabric-vnext-transition/README.md),
[model execution](../plans/model-execution/TODO.md), [memory](../plans/memory-and-streaming/TODO.md),
[acquisition](../plans/model-acquisition/TODO.md), [numerics](../plans/numerics-and-context/TODO.md)
and [platform](../plans/platform-and-release/TODO.md).


Owning section: [3. ROCm — AMD parity](../plans/FULL_IMPLEMENTATION_PLAN.md#3-rocm--amd-parity).

- **Source [ ] · L1033:** Extend fresh paired coverage as optimized source/regions land;
  use standalone and historical cells for direction, not paired
  claims. Get quick real C1/C8 feedback.

- **Source [ ] · L1036:** Native row-wise and attention regions: eliminate unnecessary intermediate
  materialization and exact-reference scalar passes within explicitly
  qualified native arithmetic. Compose complete normalization/residual,
  gating, QK/rotary, attention and recurrent regions; reuse mature native
  kernels/providers where capability and model geometry fit. Keep GDN
  solve/products and source/reference implementations.

- **Source [ ] · L1042:** Use rocBLAS/hipBLASLt for dense products, appropriate CK, MIOpen and
  mature attention/flash-decode kernels, model-specific kernels where needed.
  Select measured GEMV/GEMM, quantized and batch shapes, not one blanket
  provider choice. Native command capture and larger execution regions
  amortize host/actor dispatch, without requiring MIGraphX.

- **Source [ ] · L1047:** Improve genuine shared prefill, independent stateful cohort work,
  continuous ragged refill/regroup, paged/hybrid KV and prefix/COW.
  Device-resident sampling/feedback, overlap, fair scheduling, native
  graph execution where material. Qualify cancellation and state effects.

- **Source [ ] · L1051:** Scale native resident and streamed weights, long context, real
  supported low-bit GGUF/source quantization, KV formats and SSD execution.
  Keep exact/source/native profiles separate; quantify quality against
  reference and compare equivalent precision/workload. Extend family support
  through existing registries and source bindings, not separate model loops.

- **Source [ ] · L1056:** Close the matched performance acceptance below on the required feasible
  AMD cells. Do not wait until the entire grid is green to measure and fix
  the dominant gaps. No actual graph compiler integration in this phase.

**Exit:** match or exceed optimized matched vLLM on the declared feasible
ROCm original model/serving campaign while preserving accepted quality,
memory/state/cancellation semantics. Report missing cells and refusals
honestly; no claim based on synthetic GEMM or incomparable eager baselines.
Owners: [execution](../plans/model-execution/TODO.md), [backend parity](../plans/cpu-gpu-optimization/TODO.md),
[batching/state](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md),
[serving](../plans/serving-and-speculation/TODO.md), [memory](../plans/memory-and-streaming/TODO.md),
[numerics](../plans/numerics-and-context/TODO.md).


Owning section: [4. CUDA — NVIDIA parity](../plans/FULL_IMPLEMENTATION_PLAN.md#4-cuda--nvidia-parity).

- **Source [ ] · L1071:** Revalidate actual current NVIDIA source paths before performance claims.
  Close deterministic C4/B8 identical-lane divergence, independent populated
  all-state-domain correctness and missing approved active-context/2B
  references. Preserve prior physical acceptance only within its scope.

- **Source [ ] · L1075:** Promote the existing owned cuBLAS/cuBLASLt dense adapter into ordinary
  execution through shared geometry and original physical owners. Use native
  tensor-core/CUTLASS and FlashAttention/FlashInfer where they win; preserve
  existing specialized GDN/state and transport alternatives.

- **Source [ ] · L1079:** Reuse ROCm phase's mathematical regions and native execution improvements;
  tune CUDA-specific attention/paging, continuous batching, compact
  device-resident sampling, larger captured graphs and dispatch amortization
  only from actual measurements. Keep pre-enqueue qualified misses distinct
  from unknown native submissions. Production selection must be physically
  accepted, not inferred from diagnostic graph/timing support.

- **Source [ ] · L1085:** Run matched optimized vLLM through the same public serving campaign on
  approved NVIDIA devices and feasible models/context/concurrency. Extend
  source/GGUF model coverage, native quantization and residency according to
  measured capacity. TensorRT remains optional Phase 6 work.

**Exit:** same matched correctness, serving and performance criteria as ROCm.
Owners: [execution](../plans/model-execution/TODO.md),
[backend parity](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md),
[numerics](../plans/numerics-and-context/TODO.md), [serving](../plans/serving-and-speculation/TODO.md).


Owning section: [5. Vulkan — native parity and portability](../plans/FULL_IMPLEMENTATION_PLAN.md#5-vulkan--native-parity-and-portability).

- **Source [ ] · L1097:** Reuse shared typed operations, region/shape contracts and device
  lifetime semantics. Close actual Vulkan model execution, independent
  recurrent/KV state, prefill/decode, cohort and resource safety, then
  required CPU/CUDA/HIP-compatible capabilities where available.

- **Source [ ] · L1101:** Evaluate mature ggml Vulkan cooperative-matrix GEMM implementations,
  capability-gated VK_KHR_cooperative_matrix and vendor variants, portable
  compute shaders for unsupported geometries, and applicable optimized
  quantized/attention kernels. Audit license/provenance and actual backend
  layout compatibility before reuse. No fictional universal Vulkan BLAS
  and no mandatory compute-engine fork.

- **Source [ ] · L1107:** Compare real model latency, throughput, memory and quality against
  native Vulkan baselines (e.g. llama.cpp/ggml) on the same device/format;
  use matching native/vLLM hardware comparisons only where meaningful.
  No unsupported vLLM Vulkan baseline. Extend Linux and other targets by
  actual capability and package qualification; retain clean backend feature
  isolation. IREE integration is Phase 6.

**Exit:** practical native whole-model Vulkan execution, source/format parity
for the chosen supported families, measured competitiveness with the
appropriate Vulkan baseline and explicit unavailable capabilities.
Owners: [backend parity](../plans/cpu-gpu-optimization/TODO.md),
[platform](../plans/platform-and-release/TODO.md), [execution](../plans/model-execution/TODO.md).


Owning section: [6. Optional compiled execution providers — after native parity](../plans/FULL_IMPLEMENTATION_PLAN.md#6-optional-compiled-execution-providers--after-native-parity).

- **Source [ ] · L1136:** MIGraphX on HIP: lower native semantic regions through programmatic
  graph construction, qualify runtime/hardware and external device arguments/
  stream interop, compile/prepare a closed FFN or other dense region, then
  compare native and compiled paths at actual model/serving level. Consider
  whole encoders/embeddings/ASR where source format and model semantics fit.

- **Source [ ] · L1141:** TensorRT on CUDA: lower native semantic regions through programmatic
  network construction, same closed-region/whole-model boundary, compatible
  caller-bound tensor addresses/context memory/stream, admitted engine
  compilation/cache and explicit supported shape/profile. Benchmark a real
  region or conventional model, not another complete LLM serving engine.

- **Source [ ] · L1146:** IREE: evaluate compiler/HAL interop on supported device targets, in
  particular Vulkan, and compare with the native cooperative-matrix path.
  Verify actual import/export/synchronization before promising zero-copy.

- **Source [ ] · L1149:** Optional graph import: authenticate ONNX graphs and external weights;
  establish their typed region, numerical and effect contracts through the
  existing source/preparation boundary. ONNX Runtime executes supported
  conventional models, encoder/vision/audio/embedding graphs, with device
  I/O binding or explicitly budgeted materialization. MIGraphX/TensorRT
  import support is independently qualified; it is not a prerequisite for
  direct native-region lowering. Other graph accelerators/TVM only when a
  concrete workload justifies them.

- **Source [ ] · L1157:** Native/compiled selection happens at admitted preparation, with source,
  numerical/quality, layout, shapes, device/runtime, actual costs and state
  compatibility explicit. Bound compilation/autotune/artifact caches and
  retain useful alternatives. Require actual external-resource lifetime and
  completion; a failed submission never falls back by hiding its failure.

- **Source [ ] · L1162:** Preserve one engine, state authority, resource fabric and model/pipeline
  interfaces. Whole-model opaque managed remote APIs are TaskService adapters,
  not native kernels or proof of local physical execution.

**Exit:** each planned compiled provider has a real supported consumer
through the original ownership boundary, or an explicit documented capability
blocker/owner-approved deferral. Measure actual consumers against the native
path; optional provider feature, source/license, capability, memory and
lifecycle checks pass. An initial useful integration is a checkpoint, not
completion of every provider. Unavailable providers remain optional.


### D — LIVE_MODEL_PERFORMANCE.md

Source: [.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md).


Owning section: [Implementation and acceptance](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md#implementation-and-acceptance).

- **Source [ ] · L153:** UX-P-M2 optional richer request and phase inspection beyond the presentation refinement:
  exact current response/request identity, per-request run progress,
  prompt/prefill/queue and decode timings where original boundaries
  provide them; optional bounded recent request samples/latency
  distribution only if justified, no unbounded history. Detailed
  layer/device topology across actual adapters including future mixed
  placement, layer roles/types from original model geometry, reported
  memory by owner class. Per-layer time is explicitly profiled, never
  estimated from model TPS or enabled via per-layer GPU synchronization
  by default. Reuse authoritative provider completion/timing contracts;
  qualify observer overhead and physical execution on relevant hardware.
  Keep unreported observations explicit. No requirement to invent
  unsupported split/offload or per-layer telemetry to fill a dashboard.


### D — TUI_POLISH_AND_MOUSE_INTERACTION.md

Source: [.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md).


Owning section: [8. Ordered implementation checkpoints](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md#8-ordered-implementation-checkpoints).

- **Source [ ] · L781:** **UX-P4 — finish ergonomics and acceptance:** Unicode wrapping/caret,
  scrollbar/follow/selection edge cases, small viewports, accessibility,
  focus order, no-color/ANSI, busy/disabled/stale/error/empty states,
  cross-client theme revision, browser retirement and terminal cleanup.
  Real cached resident inference/serve/download/config simultaneous
  regression through mouse and keyboard, full offline isolated gate,
  updated CLI guide/help and owner handoff. No physical GPU perf claim.


### D — BACKEND_PARITY.md

Source: [.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md](../plans/cpu-gpu-optimization/BACKEND_PARITY.md).


Owning section: [Ordered complete units](../plans/cpu-gpu-optimization/BACKEND_PARITY.md#ordered-complete-units).

- **Source [ ] · L108:** Portable arithmetic assembled integration: existing recorded typed embedding→ordinaryRMS→
  projection slice, same ResidentProgram traversal/service/flight, explicit
  TorchCpuBf16Avx2MixedSourceV1 contract. Reuse the existing64lane projection
  shader; preserve every RMS materialization/reduction and check actual bits.
  B1/H1024or2048/W<=32MiB, provider64MiB/physical256MiB/host128MiB diagnostic
  bounds; no model/state-root/serving grant. CUDA SM86 rsqrt/native profiles
  remain separately unavailable. ROOT reviewed runtime/reference source;
  strictHIP/Vulkan/CUDA and focused guards pass. Both authentic pinned public
  HF/Torch captures plus independent validators pass all11 boundaries. Actual
  ten-process HIP/Vulkan cohort now PASS: both healthy H1024/H2048 exact public
  boundaries plus private CPU stages/packed RMS/FP32 projection,3nodes/28
  dispatches/17readbacks/callback1/finalresident-event-physical0. RMS/projection
  unknown cuts on each provider and both shared-PCI directions retain actual
  source/234664B/pending1/unpromoted outputs/64or128MiB envelopes;0D2H/Ready/
  callback. ROOT independently reproduced exact collector/outcome/source/
  binary/reference/cap/test/group/reap/EOF checks; finaljobsnone/VRAMbaseline
  observed, notpeak. Reviewed21paths merged MAIN with freshmtimes/backups;
  ISO held for CUDA diagnostic. Next combined fullgate remains pending.
  Finite synthetic3node CPU-profile proof only; no broad32MiBgeometry, learned
  model, CUDA-specific profile, serving or performance grant. Full model parity
  needs its actual backend/reference contract, not a provider retag.
  Actual arithmetic results.

- **Source [ ] · L130:** Whole-model HF and serving profiles on each backend, with full vocabulary,
  every state domain, private natural feedback and independent concurrent roots.
  Gemma E2B whole35 bridge design
  maps direct gamma1536/grouped256/512, actual call-M/PV contraction, source
  row/full-K tiles and numeric-zero-tie262144 greedy into the original engine.
  Reviewed13path source/call/observation/tile contract checkpoint merged MAIN;
  core183/Gemma32/Qwen79/strictClippy/fmt pass. Original whole35 traversal,
  authentic gamma/unit-V roles, callM/projection/PV geometry and <=1MiB frame
  recipes preserve old profiles. Inventory prices one4MiB call; every other
  simultaneous call/frame/native owner still needs actual admission. Lowerers
  and full model/state/physical qualification continue in isolated checkouts
  from current MAIN+portable21. No second traversal/IR or monolithic fit grant.

- **Source [ ] · L142:** Before any large Vulkan matrix consumer, use the device's effective buffer
  and storage-binding limits. CubeCL's Vulkan index64 path can expose heap size
  as max_page_size; that is not a single-binding limit. Existing actual
  transport<=3MiB and arithmetic<=32MiB callers have independent small bounds.
  Gemma E2B PLE table262144x8960 BF16=4697620480B exceeds x2's effective
  0xfffffffc buffer/0xffffffff storage-binding bounds; use authenticated
  selected-row reads or checked paging. No monolithic admission/fit claim.

- **Source [ ] · L149:** Product execution/declarative packaging must use a mutually compatible
  host-libc/compiler/backend SDK closure. Preserve the actual per-job loader
  requirement in qualification; successful prefixed tests do not qualify a
  differently launched run-rocm/serving binary. Avoid global environment repair
  or repository-external configuration changes without applicable authorization.

- **Source [ ] · L154:** Matched performance after correctness. Existing owner order remains
  .8BC1+C4 superior → C8 superior →2B; Qwen27B/Gemma integrate independently,
  with their GPU qualification/benchmarks on pvl-x2 HIP. No timing promotion
  from compilation, missing reference runtime or an unmatched source/codec.

Cross-backend parity includes supported tasks and failure behavior. Numerical
profiles, compiler/device versions, measured memory and performance remain
explicit per-target evidence; an implementation flag never substitutes for it.


### D — PUBLIC_LIB_AND_SERVING.md

Source: [.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md).


Owning section: [9. Tests proving the 27 October amendments](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md#9-tests-proving-the-27-october-amendments).

- **Source [ ] · L318:** Compile a standalone Rust program depending ONLY on zerogravity and run a permitted local source/model task end-to-end.

- **Source [ ] · L319:** Compile a standalone Rust program depending ONLY on zerogravity and embed/start/stop a live API server and submit a request with real emitted events.

- **Source [ ] · L320:** Separate zerogravity-serving crate builds and integration tests WITHOUT zerogravity-cli or Qwen/Gemma/GPU import.

- **Source [ ] · L321:** zerogravity-cli depends on zerogravity facade only (and conventional CLI/terminal/logging helpers); no private engine/serving internals.

- **Source [ ] · L322:** All existing CLI actions have programmatic API equivalent with matching errors, rights and result semantics.

- **Source [ ] · L323:** Server and direct SDK share loaded immutable model/physical backing and ResourceArbiter; no duplication by alias/listener.

- **Source [ ] · L324:** Server ingress/reload/shutdown while active sessions run does not change their source/model generation/root unexpectedly.

- **Source [ ] · L325:** Strict loopback/auth/body/stream conformance; slow/disconnected clients do not leak GPU buffers/HTTP queues.

- **Source [ ] · L326:** A source-specific novel model executes via HTTP with no model-specific server or CLI branches.

- **Source [ ] · L327:** Native media/structured task SDK output and server transport share typed event contracts; prepared vs committed vs delivered distinct.

- **Source [ ] · L328:** CPU-only build requires neither network stack nor GPU compiler and can run without an HTTP daemon.

- **Source [ ] · L329:** Rustdoc/examples plus crate/features docs show library-first usage before CLI-specific flags.

The strongest release test is a library embedding a Runtime, direct model task, two model aliases and live HTTP server concurrently, with shared state/resource accounting, correct cancellation and clean teardown.


### D — FORMATS.md

Source: [.agents/plans/pipeline-composition/FORMATS.md](../plans/pipeline-composition/FORMATS.md).


Owning section: [Acceptance before support changes](../plans/pipeline-composition/FORMATS.md#acceptance-before-support-changes).

- **Source [ ] · L67:** Pin the exact released variant: original container metadata, byte order,
  block sizes, codes, scales/offsets, exceptional values and source hashes.
  Add recognition only with independently checked codec fixtures and bounded
  malformed/truncated/overflow refusals. Unknown variants remain Unsupported.

- **Source [ ] · L71:** Declare each operator's weight/input/output layout, activation coding,
  accumulation/reduction, rounding/cast and geometry contract before measuring.
  Preserve exact existing source-bit limits; a different contract is separately
  qualified rather than silently substituting dequantized F32 or BF16.

- **Source [ ] · L75:** Validate immutable source backing/identity/ranges, actual producer and
  TeacherSpan/SSA/state joins, ordered matrix segments and complete outputs.
  Descriptors and folder names mint no source owner, root or native permit.

- **Source [ ] · L78:** Qualify CPU, CUDA, HIP and Vulkan independently using actual original
  source and the selected compiler/SDK/driver/device/source/ABI identities.
  Exercise finite status, source refusals, cancellation, resource accounting,
  completion/fences, quarantine and healthy retirement. Keep gfx90c on hold.

- **Source [ ] · L82:** Qualify each complete model/checkpoint/profile/context against its pinned
  independent reference with declared model accuracy and state checks; operator
  fixtures do not fill missing model cells. Preserve failed/unsupported records.

- **Source [ ] · L85:** ROOT reviews assembled source, affected tests and final `scripts/check.sh`.
  Moving identical arithmetic changes source/type/binary/cache identity where
  applicable; do not attach old physical evidence to a renamed binary.

[The common correctness policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md) governs distinct semantic,
operator/model accuracy and determinism claims. This layout adds no tolerance
and no requirement for universal cross-batch or cross-backend bit equality.


### D — BATCHING_AND_PAGED_STATE.md

Source: [.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md).


Owning section: [Acceptance and implementation order](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md#acceptance-and-implementation-order).

- **Source [ ] · L1098:** **Source/profile integration:** use the actual source/profile and retain
  applicable contiguous/B1/batched results. Preserve the accepted llama.cpp
  regression lane; qualify new vLLM profiles against their actual source.
  Reject wrong profile/source/schema/page generations before device access.

- **Source [ ] · L1102:** **Allocator/COW:** test full/partial/tail pages, randomized physical block
  mapping, reference counts, simultaneous forks/readers, repeated reuse and
  exhaustion. Charge peak live+candidate+metadata bytes and verify final
  release or intentional quarantine under actual completion.

- **Source [ ] · L1106:** **Paged kernels:** compare independent contiguous reference, B1 and native
  batches at page_size-1/page_size/page_size+1 and multi-page boundaries;
  include asymmetric heads/positions. Poisoned inactive tails must be masked
  or rejected according to the profile contract. Compare full affected tensors,
  logits and all required state, followed by another token.

- **Source [ ] · L1111:** **Hybrid prefix reuse:** compare cache-disabled replay to miss/partial/full
  hit and forked continuations. Include KV hit with missing recurrent checkpoint,
  mismatched numerical profile, source/template/adapter and unauthorized tenant;
  invalidate stale epochs and corrupt/incompatible restore inputs safely.

- **Source [ ] · L1115:** **Real model composition:** both approved .8B/2B sources, full248320 logits
  and all42 domains, initial/continued-prefill to decode, repeated turns,
  B1/B2/B4/B8, row reorder, refill and canceled neighbor. Original27B/all112
  remains a separately admitted later gate, not implied by small-model success.

- **Source [ ] · L1119:** **Physical failures:** cancel before submit, in flight and after Ready
  before commit; abandoned candidates, stale roots, pressure, delayed/unknown
  completion and graph-held pages. No partial root publication, premature free,
  stale page reuse or clearing quarantine without separately approved recovery.

- **Source [ ] · L1123:** **Worker/HTTP:** real JSON/SSE, raw token IDs, text/usage/EOS/finish, aliases,
  staggered arrivals, slow/disconnected clients and refill. Check independent
  roots, fairness, bounded queue/output credits and actual owned retirement.

- **Source [ ] · L1126:** **Assembled acceptance:** relevant source/state/cancel/physical and release
  checks for the advertised routes, plus the complete isolated gate from
  AGENTS.md. Compilation, mocks and documentation do not establish execution.


### D — PUBLICATION_AND_REVIEW_CHECKLIST.md

Source: [docs/PUBLICATION_AND_REVIEW_CHECKLIST.md](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md).


Owning section: [1. Technical claims and source honesty](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md#1-technical-claims-and-source-honesty).

- **Source [ ] · L23:** When experimental code exists, add a **separate reproducibility/results appendix** with real model/quant/driver/OS/link/thermal/workload, independent quality, p95/energy, matched baseline and raw data. *Pending by design: no engine implementation.*


Owning section: [2. Architecture consistency](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md#2-architecture-consistency).

- **Source [ ] · L38:** When real source exists, confirm architecture with working multi-model, non-token and second backend **extension drills**, profiling and resource-fault injection. *Pending by design.*


Owning section: [3. Publication manuscript and bibliography](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md#3-publication-manuscript-and-bibliography).

- **Source [ ] · L47:** **Author credit/byline, institutional affiliation and contact** need the project's owner to select a public identity. No personal or organization attribution was invented.

- **Source [ ] · L48:** Confirm the publication artifact's licensing and third-party permissions before public release, following the owner's [MIT project policy](../../CONTRIBUTING.md) and [LICENSE](../../LICENSE). Separate third-party material and formal publication clearance still require review.

- **Source [ ] · L49:** **Trademark, third-party material and publication legal review** remain owner responsibility; prior-source code/weights/license rights must be reassessed if implementation incorporates them.

- **Source [ ] · L50:** **Persistent publication date/version/DOI/canonical URL** to be assigned when publicly submitted; internal paths are local developer references, not external URLs.

- **Source [ ] · L51:** **External link rot audit at actual publication time** and citation-style proofreading should be repeated; references were researched as of 12 October 2026.

- **Source [ ] · L52:** **PDF/HTML publication artifact, accessibility/print QA and figure export** optional for release; no PDF was requested, generated or claimed in this design pass.

- **Source [ ] · L53:** **Independent technical peer review** and copyedit/author signoff still required for a formal release.


Owning section: [4. Implementation planning and verification](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md#4-implementation-planning-and-verification).

- **Source [ ] · L63:** Before implementation, inspect the live source revision, working changes and agent ownership; follow [AGENTS.md](../../AGENTS.md).

- **Source [ ] · L64:** Record actual test commands/results, relevant model-content identities, fixtures/hardware, failures and unfinished work in the plan/run TODOs. Group completed work under its landing commit after its gates pass, following [README.md](../plans/README.md); no generated handoff or separate proof inventory is required.


## Inspection and preservation scope

Read in full: current AGENTS, plan README and the complete 29 Nov handoff including all appendices; the post-handoff committed programmable-service narratives through `e98a6637` and current programmable Uncommitted scope. Inspected: original master/design authority, full-plan current delivery/model priorities/backend lanes, older foundation architecture/chronology/rejected experiments, historical pack headings/appendix maps, root queue ownership, every immediate owning TODO's Uncommitted marker blocks, supplemental spec/release marker blocks, complete current document inventory, first reachable commits and exact post-handoff Git subjects/dates. The giant older archived ledgers are retained and precisely linked, not requalified or copied in full.

This companion intentionally does not reproduce unchanged historical test logs, source snapshots, hash inventories or whole older packs. It preserves original qualification limits and exact source/plan routes to them. No claim is made that all historical unchecked markers are live work, that narrative gates were rerun, or that the dirty Downloads phase is accepted. The new main recovery handoff supplies the final current checkpoint and precise next prompt.
