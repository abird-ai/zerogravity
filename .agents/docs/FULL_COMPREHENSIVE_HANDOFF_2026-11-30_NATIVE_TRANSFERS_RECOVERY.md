# ZeroGravity — comprehensive native-transfer recovery and programmable-stack handoff

Date: 30 November 2026 (Asia/Singapore).
Repository: `/home/pvl/spaces/abird/src/zerogravity`, existing `main`.
Recovery entry: `e98a6637` — accepted attached acquisition preview/pull.
Accepted recovery implementation: **`196f5e05e3cdc70608b29108f75a0092e19d9105`** — signed and signature-verified; `feat(web): control attached native downloads`.

Purpose: recover the interrupted attached download controls first, then preserve
the original design, implementation history, decisions, qualification limits and
all remaining work for a new agent. This is a requested navigation snapshot;
live source, inspected execution, [AGENTS.md](../../AGENTS.md), the
[plan rulebook](../plans/README.md), [queue](../plans/TODO.md) and owning TODOs
remain the authority. Historical plans are preserved, including rejected trials,
but old continuation prompts are not current instructions.

Read §§0–14, then the appendices. The companion
[complete history/specification/open-work concordance](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
preserves every current owning-plan open marker and the original document map.
The [next-agent prompt](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md) is copyable.

## 0. Recovery outcome, exact scope and evidence

### What was recovered

The prior turn stopped during focused qualification, not after acceptance.
The checkout retained the download adapter, portable metadata/schema changes,
attached Web controls, process/Firefox fixtures and four plan updates.
HEAD was `e98a6637`; no durable validation jobs remained active at entry.
The previous acquisition unit was already accepted and was not reimplemented.
The subsequent handoff turn stopped before finalization, but its complete isolated
gate had finished successfully. This recovery inspected every recorded suite and
the exit-zero job, confirmed all changed source/tests/assets preceded that gate,
and closed the one final-classifier coverage gap with six focused tests. The
implementation is now accepted at the signed commit above; no transfer or build
job remains active. This handoff follows as a separate documentation checkpoint.

The current unit observes and controls the **original native download owner**
from attached Web, native control and the existing MCP projection:

- `Query::Download` returns the current or last terminal native slot.
- `DownloadRef { service_id, id }` targets the exact live Service and transfer.
- Observation and the explicit default-denied `control_download` grant are separate.
- Pause/resume/cancel dispatch directly to that original owner while the original
  acquisition occupies its existing management worker.
- Browser refresh, reload and reconnect preserve the original acquisition outcome
  and never replay mutations. An attached client needs no local acquisition engine.
- Counts, references and rates retain exact unsigned integer values across the wire.
- Source/path disclosure remains separately authorized and bounded.
- No additional transfer executor, runtime, operation store or resource authority
  was introduced. No model weights were downloaded.

### Recovery fixes

1. **Domain conflict classification.** Stale, terminal or state-conflicting control
   was converted by a generic native error path into HTTP 500 and then Web 503.
   At the exact original `ControlPlane::control_download` boundary, its
   `Error::State` refusals now become 409 `download_conflict`, preserving the
   original cause. Non-State failures retain their original classification.
   The preceding Service-open check still returns 503 `service_closed`.
   Classification uses the typed variant, not diagnostic text.
2. **Reconnect fixture ownership.** The process test consumed a Web process's
   single startup URL, then tried to consume it again after reconnect/completion.
   The fixture now keeps the original Browser handle and replaces it exactly
   once when the process restarts. This fixes the test lifecycle without changing
   production startup or introducing a second browser handshake.
3. **Regression strength.** The existing native test now verifies denied control,
   invalid-state/terminal/replaced-selection conflicts, no cancellation of the
   replacement transfer, and the distinct closed-Service result.

### Inspected qualification

| Scope | Result and interpretation |
| --- | --- |
| Recovered frontend work | Nine frontend tests and production asset build passed; existing generated bundle retained |
| Recovered minimal SDK | Four download/schema/metadata tests passed |
| Acquisition-enabled SDK | Six passed; final-source isolated rerun also passed 6/0 in 9.557 s including compilation, covering exact original-slot control, full-width metadata, grants and conflicts |
| Recovered strict feature checks | Minimal/acquisition SDK, plain Web, minimal TUI and attached Web/native/TUI configurations passed |
| Browser input grammar | Exact integer/reference and unknown-field refusals passed |
| Minimal Web process suite | Eight passed; no local transfer implementation required |
| Recovered acquisition-host process suite | Fifteen passed after the native and fixture fixes; 3.72 s test execution, 9.443 s including compilation |
| Actual Firefox with minimal attached client | One passed in 8.29 s test execution, 8.488 s including invocation; all transfer milestones observed |
| Final complete isolated assembled gate | **3,094 passed / zero failed / 126 explicitly ignored across 369 Rust suites; 1,196.193 s.** All suite summaries and semantic/cleanup results inspected; completed job exit 0. Strict/feature checks, all 58 serving tests, portable release CLI, actual TUI/Web, installer, shell/Nix and qualification-script checks passed |
| Requested handoff completeness | 703 local file/heading references resolve; current document inventory 196/196; 462 owning-plan and 94 supplementary markers match their sources; all 1,023 reachable implementation/history commit IDs through 196f5e05 are represented across the retained chain |

Focused recovery logs are in
`tmp/ps-m2-transfers-recovery-20261130-3676/`:
`sdk-download.log`, `host-web-process-fixture.log`,
`browser-cross-feature.log`, `final-download-tests.log`, `gate.log` and
isolation-driver logs. Counts are executions across feature configurations,
not unique test cases; 1,301 filtered tests in the assembled log are not skips.
The prior focused logs remain under `tmp/ps-m2-transfers-20261130-4834/`.
Transient logs are not a new tracking requirement; durable scope and findings
are recorded here and in the owning plan.

The Firefox workflow runs the real existing Web bundle against a separate native
host using a minimal Web binary without acquisition/model features. It exercises
resume, accepted-prefix progress, acknowledged pause, reload, simulated observation
disconnect/reconnect with disabled controls and no POST replay, final resume,
the original durable transfer and mobile-width layout.
The process workflow additionally restarts the Web process while the transfer is
paused and verifies the same original operation.

The controlled transport uses one 1 KiB LICENSE file through the real original
acquisition path. Assertions inspect released response bodies, exact immutable
validator/range reopening, original operation/cache receipt, verified final bytes,
no model load, stale-selection refusal, independent grants, cancellation, paused
Service shutdown, zero retained response bodies and endpoint removal.
Live reopen correctly leaves the cold-recovery counter at zero.
The native classifier's final typed-State form was written after the successful
process/Firefox runs and before the complete gate. The gate compiled that
acquisition path and ran the portable metadata cases; the final isolated six-test
rerun exercised the exact final classifier, grant, stale/replaced/terminal and
closed-Service behavior. The unchanged acquisition/UI/lifetime paths reuse the
inspected process/Firefox results. No broader rerun was needed.

### Failed and interrupted scopes retained honestly

| Scope | Finding / disposition |
| --- | --- |
| Prior minimal SDK Clippy | Feature-dependent match triggered the strict Boolean-style lint; corrected before the recovered passing focused results |
| Prior acquisition-host process run | 14 passed / one failed: stale reference returned 503 instead of conflict; fixed at native domain boundary |
| First recovery process rerun | 14 passed / one failed: duplicate startup-URL read timed out; fixture handle ownership fixed |
| Firefox in interrupted turn | Not started; it was not a historical pass |
| Earlier fixture review | Live range reopen is not cold recovery; precise pause assertions need a blocked-read barrier. These existing corrections were retained |
| Subsequent interrupted handoff turn | The assembled gate completed successfully while plan/handoff prose still said pending. Recovered its exit-zero state and full log; finalized the accepted scope and signed commit |

Two interleaved global bridge jobs had exit 1 with command/output already released.
Their scopes cannot be attributed to this task and are not used as qualification
evidence. The named assembled gate and final focused run have independently
inspected logs and successful terminal states.

Unchanged model mathematics, source authenticity, scheduler, StateRoot,
ResourceArbiter, physical completion/quarantine and backend evidence are reused.
This adapter recovery makes no new GPU, numerical-parity or performance claim.

### Preserved state and ownership

- Source changes use **dotlink---l5 only**, in the existing L5 `main` checkout.
- Preserve unrelated `Cargo.toml` development `debug = "line-tables-only"` edits.
- Preserve the pre-existing untracked
  `.agents/archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md` and
  `.agents/archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md`.
- Root `README.md` is user-authored and unchanged.
- No new worktree/branch, new model payload, device recovery, deployment or push.
- Commit only explicitly owned paths with signing. The comprehensive requested
  documentation is a separate useful checkpoint from the implementation.
- The complete gate and final focused job are terminal; the latter's output was
  acknowledged. The implementation signature was verified using the configured
  public signing key in a temporary command-scoped allowed-signers file, without
  changing persistent signing/trust configuration.

### Next unit

Continue **broader TUI attachment and serialized UI attach-or-embed** through
the existing Service/ControlClient and presentation owners. Read the live
programmable-service TODO before selecting the bounded outcome.
This handoff does not begin that next implementation.
Future-action profiles, execution overrides, borrowed/collected handle parity,
remaining cross-feature metadata and artifact transport keep their own consumers.
Ready ROCm, CUDA, memory and other capability lanes remain independent.

## 1. Read-first sequence and authority

1. Read [AGENTS.md](../../AGENTS.md) completely.
2. Read [plans/README.md](../plans/README.md), the current delivery order and
   programmable-service ownership in [plans/TODO.md](../plans/TODO.md).
3. Read this handoff §§0–14, then its appendices and the
   [history/open-work companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md).
4. Read [programmable-service/TODO.md](../plans/programmable-service/TODO.md),
   especially the latest committed sections and remaining PS-M work.
5. Read the current implementation notes in
   [API_AND_PROTOCOLS.md](../plans/programmable-service/API_AND_PROTOCOLS.md),
   [IMPLEMENTATION_PHASES.md](../plans/programmable-service/IMPLEMENTATION_PHASES.md),
   the [service design](../plans/programmable-service/README.md) and
   [composition design](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md).
6. Read the relevant [full-plan](../plans/FULL_IMPLEMENTATION_PLAN.md) sections,
   actual source/tests, current worktree/staging and relevant live job state.
7. Before a backend/memory campaign read its owning TODO, exact source/numerical
   specifications and [CURRENT_BASELINE.md](CURRENT_BASELINE.md).

| Question | Authority |
| --- | --- |
| What exists and passed? | Current source, tests and inspected execution |
| What may change/run? | Current user instruction and AGENTS.md |
| Who owns unfinished work? | Current queue and owning plan TODO |
| What is delivery order? | Full implementation plan and current programmable phases |
| What are the exact math/state/source/resource contracts? | Original owning specifications and implementation |
| What happened earlier? | Git and retained historical comprehensive packs |
| What is this handoff? | Complete navigation and accepted-scope synthesis, not another task ledger |

The 29 Nov prompt's acquisition step and old CURRENT_HANDOFF attached-Web
load/inventory/profile/listener to-do list have since been completed.
Do not replay them or treat checked dirty prose as acceptance.
Design examples remain target APIs unless their exact supported consumer is
implemented and qualified. README API-preview labels still apply.
Historical test totals count executions across feature lanes, not unique cases.

## 2. Original mission and product argument

The [10 Oct master plan](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md), reviewed as v4.3 on 12 Oct, defines a practical modular Rust-owned AI execution runtime.
The first reachable Git design commit is `be95424837deb7919adf34503db71d27d3ad3adb`; the design dates precede it.
The goal combines trained-source mathematical fidelity, useful model/task breadth, latency/throughput, physical efficiency, reliability, security and extension cost.
Inference is the initial product; modality- and task-general execution is an extensibility goal.
Recognizing arbitrary model files or implementing every training/media task was never established by the architecture.

The differentiator is reuse of one execution spine:

- Define mathematics once with effects and an independent CPU/reference contract.
- Separate task control/output from model equations and device/quantization choices.
- Replace semantically closed regions with qualified native kernels, mature libraries, captures or compiled implementations.
- Plan and measure real device/resource/async capabilities.
- Give a task session one logical publication authority independent of workers.
- Reuse the service, loader, scheduler, delivery and physical budget across specializations.

Source formats and model architectures are different concepts.
Hugging Face is a source/distribution ecosystem; indexed Safetensors and GGUF are artifact representations.
Transformers, hybrid GDN/recurrent models, MoE, diffusion and audio describe model architectures.
Native support does not require ONNX export, a Python model runtime or remote model code.
Quantized and original checkpoints retain distinct codec, rounding and quality identities.

Original source priorities remain authenticated HF configuration/tokenizer/processor/weights and verified GGUF.
First performance models are original Qwen3.5 0.8B/2B and Qwen3.8 27B.
Other dense/hybrid/MoE/Gemma/audio/image families enter only through actual source/task/numerical acceptance.
Training/ParameterVersion, distributed execution, NPU cooperation and external agent workflows remain explicit extensions.
Agent tools and external workflows belong above the trusted compute boundary.

Integrated publication-facing authority is [ENGINEERING_SPECIFICATION.md](../../docs/ENGINEERING_SPECIFICATION.md), [WHITEPAPER.md](../../docs/WHITEPAPER.md) and [docs/README.md](../../docs/README.md).
They resolve cross-document ambiguity without discarding the original detailed operator/state/protocol specifications.

## 3. One architecture: source, semantics, executable and physical ownership

### Four concerns, one fabric

| Concern | Owns |
| --- | --- |
| Execution fabric | Catalog/lifecycle, admission, placement, scheduling/batching, pipelines, persistent state and serving |
| Model semantics/planning | Source-bound equations, typed programs/regions, shapes, numerical policy and state effects |
| Execution implementation | Native compositions, mature operator libraries, kernels, capture and optional compiled regions |
| Device backend | Physical storage, commands, readiness/completion and device-specific capabilities |

A mature BLAS/operator library is not a graph compiler.
A graph compiler is not a hardware backend.
A model-specific semantic adapter does not become another scheduler or allocator.
Native CUDA/HIP may reuse suitable mature libraries while preserving original owners and numerical contracts.
Native Vulkan does not require IREE; its whole-model capability must be established independently.

### Three stages and two enduring representations

1. **Source ingestion:** authenticate original weights, metadata, tensor roles/axes, tokenizer/processor, configuration and immutable content identity.
2. **Semantic program:** preserve canonical ModelProgram/ForwardPlan, typed ports/shapes, state effects and finite-precision meaning.
3. **Executable preparation:** bind supported native operators, libraries, capture or optional provider compilation to actual original owners.

Only semantic program and prepared executable are enduring execution representations.
Source artifacts are authenticated inputs, not another canonical IR.
Provider-local graphs/compiler views are lowering artifacts.
Do not introduce a second model IR, execution interpreter, universal non-dense GEMM abstraction or provider-specific model runtime.
Original source issuer and retained live preparation cannot be reconstructed from a digest.

MIGraphX/TensorRT should prefer direct programmatic construction from verified regions.
ONNX graph import is a separate optional interoperability route with graph/external-weight identity.
IREE/ONNX Runtime and concrete external compiler integrations retain the later compiled-provider phase.
The foundation seam does not establish any external SDK execution, whole-model support or performance gain.

### State and physical completion

- A session has one logical StateRoot publisher.
- KV, recurrent/conv and every other required domain prepare compatible private candidates at one frontier.
- Device events report ready/failed, never independent semantic commit.
- Publish compatible domains before visible committed output.
- Cancellation/failure cannot expose provisional output or partial state.
- Original source/backing/range/lease/generation identity governs access and reuse.
- Independent mutable session state remains private; shared immutable readers retain actual owners.
- Prefix reuse checks all relevant domains, positions, profiles and page/COW generations.
- Actual completion permits retirement; uncertainty fences/quarantines affected physical owners.
- No submitted failure may silently change provider and retry against the same root.

### Resource and scheduler authority

One ResourceArbiter owns physical admission and budget.
Device-local pools/provider workspaces suballocate within that authority.
Account persistent contexts/modules, source/parameters, scratch, captured resources, transfers, synchronization and actual overlap.
UMA host/VRAM overlap and shared backing count once.
Logical eviction, retained charged idle backing and physically freed bytes are distinct.
No implicit reclamation, independent child global budget or second per-provider inference loop.

Retain one fair worker/cohort/scheduler lifecycle.
Task control can select stages; it does not duplicate token/tensor scheduling.
Deferred stage ownership is distinct from pre-admitting every stage's worst-case compute workspace.
Session publication and physical retirement are independent authorities.

## 4. Service, Client, async operations and permissions

The reusable application boundary now sits in the existing Rust facade.
Runtime remains the advanced execution composition root.
Service owns application lifecycle/configuration/management/records/listeners around that original Runtime.
Client is a cheap cloneable handle to the same native behavior.
CLI/TUI/Web/MCP/native attachment/public inference are projections of appropriate capabilities.

Embedded Client calls use direct native calls/channels.
They do not require serialization, localhost HTTP or another Tokio runtime per request.
Borrowed advanced APIs remain valid.
Owned DTOs serve queued/retained data and process boundaries; do not add serde to every native borrowed object.
Native transport selection stays at a management/request boundary, outside token/tensor arithmetic.

| Object/event | Required lifetime meaning |
| --- | --- |
| Client clone/drop | Reference/view lifetime; it does not unload a model or terminate Service |
| Model client handle drop | Release client reference; explicit unload uses exact registration identity |
| Service-owned listener view drop | Stop observation; explicit stop checks exact listener generation |
| Ordinary foreground RunHandle | Request-scoped original receipt and explicit cancellation/terminal drain |
| Accepted management/background operation | Service-owned work with retained bounded outcome |
| MCP disconnect/cancellation | Protocol/request-local cleanup; accepted native work continues |
| Service shutdown | Stop admission, cancel/join owned work, retire original Runtime and report cleanup failures |
| Service owner process exit | Embedded host is not silently converted into a daemon |

Management supervision faithfully reuses existing native policy.
Inference remains in the existing scheduler.
Retained queued/running/terminal management outcomes are bounded by count, known bytes and expiry.
A lost observer does not erase a terminal outcome.
Wakeable shared collectors drain original receipts, preserve UTF-8/terminal order and join shutdown.
Do not busy-poll or block async executor threads on a synchronous token receiver.

Grants are immutable, service-wide capability restrictions on a restricted Client.
Observation, mutation, activation and private detail are distinct.
Check grants before native resolution/dispatch; IDs are not access tokens.
Host-selected command scopes support continuity, not tenant isolation.
Raw prompts/tokens/tensors, filesystem roots and diagnostic causes require their actual authorized boundary.
Browser-safe control, public inference and privileged experiments remain distinct projections.

Current MCP `Server::new(Client)` is observation-only.
A trusted embedder chooses restricted grants/scope through `Server::from_adapter`.
Requests cannot enlarge their authority.
Private HTTP MCP bearer authorization and native Unix endpoint credentials are different contracts; public OAuth/remote TLS remain separate consumers.
A discovery lock is not a cross-process physical allocator.

## 5. Historical implementation, beginning through UX-11D

The complete exact chronology remains in the historical packs listed in Appendix A.
This table preserves the architecture consequences; use original narratives for source/shape/numerical/host conditions.

| Period | Durable work |
| --- | --- |
| 10–13 Oct | Architecture/review/prior art; v4/v4.3 one spine, model/task/state/physical separation, two enduring representations |
| 13–18 Oct | Immutable/sharded sources, cache transactions, resource/state roots, CPU mathematics and Qwen/Gemma source/layout/tokenizer contracts |
| 19–22 Oct | CubeCL/native CUDA/HIP provenance, resident GPU ownership, fair waves, task/runtime/serving and batched state publication |
| 23–29 Oct | Single-binary CLI, model/device/PCI identity, ordinary source-derived CUDA versus finite capture, context admission/acquisition/aliases |
| 29 Oct–3 Nov | Fabric vNext transition: shared source/model/state/runtime/SDK/serving ownership and cold preparation |
| 5–8 Nov | Populated HIP, explicit total budget, resident 27B and real source/host lifetimes |
| 9–13 Nov | CUDA B2/B4/B8, device feedback, GDN/attention/state kernels, temporal prefill and canonical-root publication |
| 14–20 Nov | X2/27B recovery, paged/hybrid KV/COW, fair refill, graph/cache/lifecycle A/B, SSD/source-window transport and physical accounting |
| 21–24 Nov | Product/features/errors, benchmark baselines, HIP cohorts and shared native/provider/source preparation |
| 24–25 Nov | Bounded Phase 1: original source/region/state/resource, native/compiled seam, lifecycle/control/persistence/transport |
| 25–26 Nov | UX1–10 CLI/TUI/Web, unified configuration/profiles/downloads, shared control and actual client lifecycles |
| 26 Nov | UX-P mouse/panes/theme/editor/ergonomics, full defaults/errors, live model observations |
| 26–27 Nov | OA1–10 public transport/semantic requests/Responses/Chat/embeddings/audio/Realtime, capability-bound SDK qualification |
| 27–28 Nov | Fresh ROCm readiness, restored optimized comparator, compact feedback/source-exact row regions, paired C1/C8 baselines |
| 28 Nov | UX11A/B/C/D search/tasks/logging/source eligibility/native package and actual L5 launch |

Phase 1 exit was bounded to actual qualified native local text/portable consumers.
It did not require every future architecture feature or concrete graph SDK.
See [Phase1 exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md) §§0–13 and appendices.
Its accepted implementation `5a7535e7` and exit `d5030ad4` preserve mapped backing, original upload accounting and source/state/resource contracts.

The OA7D pack §7 preserves every UX1–UX-P and OA1–7D landing.
OA7E later landed at `1585b579` with actual learned translation and assembled checks.
OA9A bounded native text Realtime landed at `4735621b`.
OA10 closes the actual supported compatibility subset; it does not create synthesis/image generation or arbitrary codecs.
OA6 synthetic source-bound BERT evidence is not trained MiniLM acceptance.
Learned Gemma4 audio/translation evidence retains explicit built-in/native-only and test-eligibility limits.

UX11D accepted source-aware launch and actual Nix packaging at `683ac065`.
The complete assembled record is 2,620/0/112 across 327 suites.
Nix fixes `28573dc0` and `3ec574ab` preserve real patched dependency sources and complete package source/assets/kernels.
The actual L5 package uses declared CUDA12.9/ROCm7.2.3; earlier host-local CUDA13.5/ROCm7.2.4 receipts are different evidence.
Auto CUDA original 0.8B generation, precise HIP capacity refusal, source refusal, unload and joined host retirement passed.
Native Vulkan execution and successful HIP inference on L5 were not established by that canary.

## 6. Provider discovery and GPU launch/reload after UX-11D

The complete 39-commit post-UX11D delta is in the
[29 Nov pack, Appendix B](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md#appendix-b--exact-complete-post-ux11d-accepted-commit-ledger).
Accepted discovery lives in [model acquisition TODO](../plans/model-acquisition/TODO.md).
Native named HF/GitHub/local instances use original configuration and typed CLI/TUI/Web observations.
HF continuation, GitHub pages, immediate local-directory pages and exact repository/file-closure previews are bounded metadata discovery.
Selection, immutable acquisition and execution remain separate.
No discovery result grants model support, payload permission, credentials or a new filesystem root.
Web cannot grant new local roots; native configuration retains that authority.

The launch/reload closeout is [platform TODO](../plans/platform-and-release/TODO.md), committed sections `48c00b22` through `8a9ba962`.
Normal Nix package/dev environments share declared GPU runtime closure.
L5 CUDA canaries pass with original cached Qwen, while HIP reaches precise physical admission refusal.
X2 ordinary 0.8B/2B/27B canaries load all original layers, produce 11+3 tokens and retire.
These load durations are correctness/lifecycle canaries, not performance comparisons.

HIP reuse at `11ae77f7` separates stable physical registration/context/compiler/queue from per-model source-neutral scoped admission.
Deferred allocator frees drain before model namespace closes; uncertain cleanup retains/fences original authority.
X2 0.8B→2B→0.8B and 0.8B→27B→0.8B passed.
This is sequential reuse, not simultaneous multi-model execution.
Delayed immediate 27B driver reclamation is recorded; exact final idle retirement passed.

CUDA `3d0b1404`/`9c08ff3b` retains stable ceiling/compiler allowance and fits only model capacity against live original actor observations.
It avoids duplicate headroom accounting and preserves no fallback after selected-route error.
L5 mixed reload, fresh registration identities and stale invoke/unload refusal pass.
Authenticated diagnostics at `8a9ba962` derive snapshot identity from the retained authenticated manifest, not from a selector.
Final L5/X2 package mixed lifecycle passed with exact provenance and joined retirement.
Final idle was 37 MiB on L5 and 274452480 bytes on X2; no compute owners in those qualified scopes.

The assembled GPU-reuse closeout is 2,634/0/112 across 327 suites.
See platform TODO for original logs and exact segmented-gate scope.
No source/math/performance claim is broadened by those lifecycle tests.

## 7. PS-F1 — reusable native Service and SDK

Authoritative checklist: [programmable TODO](../plans/programmable-service/TODO.md), committed sections `70b575b1` through `273d626b`.

| Landing | Working result |
| --- | --- |
| `70b575b1` | Embedded Service/Client, supervised management, original await/stream/blocking receipts/listener and joined shutdown |
| `58940138` | Retained bounded management outcomes, one wake-driven foreground collector, settings/discovery/profile publication |
| `4e3f10a1` | TUI/Web actions share native behavior; autonomous terminals; Service-owned bounded operational history/sinks |
| `a020a03d` | Ordinary CLI joined Service lifecycle; native serve/source-GPU run/settings/discovery/cache inspection |
| `273d626b` | Original prepared CPU plan/source/tokenizer adoption, charged source/session/router/receipt owners and ordinary CPU run |

Service operations preserve exact original output, usage and finish.
A presentation action slot is released independently of UI polling.
Logging sink failure cannot replace the original management result or stop other sinks.
Embedding installs no implicit process-global log/signal/socket/UI.
Model-scoped listener health exposes only the selected registration/alias.

CpuPlanned is a small owning handle to the original prepared GGUF/config/tokenizer.
Its exclusive host/system-ram envelope includes actual source/session/receipt ownership.
State/feedback retire before credit becomes reusable.
Original teacher/audit diagnostics keep their explicit driver.
Default and explicit prefill chunks retain their meaning.

At the F1 exit, general provider acquisition and cache reclamation retained advanced original controls inside the joined Service scope.
Their later retained native/attached projections are recorded in §10; CLI formatting alone never grants parity.
Advanced borrowed APIs and cold Runtime inspection remain valid.
Sequential compatible live registration was F3 work, not silently included in F1.

Recorded F1 progression: 2,684/0/114 at retained outcomes; 2,692/0/114 after frontend integration; 2,694/0/114 after CLI; final 2,695/0/116 across 329 suites.
Actual cached SDK await/stream/start/HTTP output/usage/finish equality and joined shutdown passed repeatedly on the relevant assembled source.
Final CPU lifecycle was 50.22 s with no new download.
Source-bound CUDA CLI two-request/cancel/join canary passed separately; it is not new numerical parity, performance or mid-load cancellation qualification.

## 8. PS-F2 — typed programming, records and inspection

Authoritative checklist: programmable TODO committed sections `63a9cf18` through `5a87d357`.
The target API and each current supported surface are distinguished in [API_AND_PROTOCOLS](../plans/programmable-service/API_AND_PROTOCOLS.md).

| Landing | Actual increment | Recorded full gate |
| --- | --- | --- |
| `63a9cf18` | Bounded serial-task drafts, atomic optimistic edits, validation/freeze/derive, exact loaded bindings, original pipeline/run, restricted adapters | 2705/0/118 |
| `7ffc2718` | Portable task recipes, optional bounded atomic store and exact scoped command-key replay | 2711/0/118 |
| `9fd574de` | Original arbiter/scheduler inspection, safe bounded control pages/cursors and retained terminal observation | 2722/0/118 |
| `ca667494` | Distinct source-bound model/mapping drafts and actual CPU RMS provider/closed-region execution | 2732/0/120 |
| `a4de17b6` | Original program nodes/operators/ports and canonical complete boundary inspection | 2748/0/120 |
| `acf966a1` | Durable authenticated model/mapping recipes, source-normalized identity, fresh reauthentication/rebinding | 2762/0/120 |
| `abfbaa7a` | Durable keyed CPU preparation attempts, same-key replay, start fencing and safe unstarted reconciliation | 2780/0/122 |
| `bb6c4096` | Committed CPU checkpoint import/integrity/compatibility inspection through original codec/source/state owners | 2782/0/122 |
| `5a87d357` | Conservative additional host output/scratch advisories for original prepared CPU region | 2786/0/122 |

Counts are historical execution records, not an instruction to repeat all prior gates.
Use exact owning records when reusing unchanged evidence.
Each capability was qualified against original source/output/state/retirement where applicable, not only serialization tests.

Task authoring reuses Config/PipelinePatch and graph validation.
Only supported exact loaded model registrations bind prepared serial tasks.
Final-stage usage is explicitly FinalStage; request_id is initial submission.
A portable recipe contains no live registration, prepared owner or execution permit.
Fresh explicit bindings are required after restart.

Model/mapping authoring reuses canonical ModelProgram/ForwardPlan and prepare_region.
Model identity, actual source extent and closed node range remain exact.
CPU RMS execution is a real supported provider, not arbitrary model or multi-operation transform authoring.
Whole-program node/port inspection and region pages are bounded, with private detail grants checked before resolution.
Forgotten/foreign/stale references refuse.

The optional atomic store retains portable recipes and exact command continuity.
Store publication uses private staged bytes, file sync, atomic publication and parent sync.
Uncertain durable publication requires original-key reconciliation.
Keys/count/bytes are bounded and capacity refuses without silent key eviction.
Host-selected command namespace is not tenant isolation.
Corrupt/incompatible/oversized/replaced stores fail closed.

Keyed CPU preparation resolves and pins original inputs before acceptance.
Same key cannot create a second preparation.
Only accepted unstarted work can safely become Interrupted without invented execution/retirement.
Submitted GPU recovery/domain epochs remain unadvertised.
Reopening history never recreates physical owners or proves device completion.

Checkpoint inspection preserves actual codec/version/model/state/frontier/source/envelope/SHA256 identity and original charge.
It supports qualified existing committed CPU formats.
General task continuation, arbitrary migration and other backend codecs remain separate.
Region estimates are advisory additional host output/scratch bounds, not reservation, total process/device demand or permission to execute.
Actual execution independently performs original admission.

F2 final actual cached region lifecycle was 382.85 s, including exact source/numerics/recipe/rebinding, pressure refusal, advisory/accounting equality and retirement.
Final assembled 2,786/0/122 across 335 suites passed.
No new GPU launch, live policy framework, child ABI, resource registry or universal checkpoint support was claimed.

## 9. PS-F3 — live CPU ownership and guarded publication

Authoritative landings:
`1c15e03c5f15442827abd2f2fd04b524a3f32ed5` and
`7e04d55ca58a29639dded424d630c492d3219d55`.

Compatible CPU host-text models can be added to the original router while existing registrations/requests/sessions remain.
Preparation and route metadata work happen outside the lifecycle lock.
Publication adds only requested aliases after preparation succeeds.
Alias table bounds/reclamation and fresh registration identity prevent stale alias reuse.
Configuration changes/unsupported executors explicitly require drain/reprepare.
Capacity/conflict/source/preparation/shutdown failures do not damage existing owners.

An admitted serial composition retains every selected stage's original model reader, including future stages.
Stage workspace/queue admission still happens at actual stage boundaries.
Deferred reader retention is not a new performance sample.
Cancellation/failure releases unstarted stages.
Shutdown revokes deferred admission and joins active/queued work; retained backing stays charged until its last view drops.

Prepared serial-task activation is an optimistic generation-guarded exact binding.
Tombstones preserve history; active preparations cannot be forgotten.
Admission and publication serialize at the original bounded registry.
An admitted request retains its complete composition through later activation changes or model retirement.
No fallible compile/preparation occurs inside atomic publication.

Durable activation records separate desired intent, Started dispatch permission and observed publication.
The existing atomic command store owns these effects with recipes/preparation attempts.
Lost durable terminal receipts reconcile the original publication, including after later generations.
Store versions 1–3 read and migrate on mutation to version 4.
Reopened historical publication does not invent live native owners.
Activation has a distinct grant and kind-correct cancellation.

Actual cached Qwen 0.8B live A/B, direct/serial/HTTP, retained-stage retirement, cancellation and refusal passed at `1c15e03c`.
Its full gate was 2,790/0/122 across 335 suites.
The existing physical CUDA three-stage/selective-retirement consumer of the shared reader path passed in 35.32 s.
It does **not** qualify GPU live additions.

Final guarded activation/durability lifecycle passed in 126.47 s.
Focused native tests were 116 pass with six explicit skips.
Final assembled gate was 2,814/0/122 across 335 suites.
Unchanged F2 source/region/pressure/recovery/checkpoint and physical shared-reader evidence was reused appropriately.
This accepts the bounded common F1/F2/F3 exit.
Generalized continuation, live policy transitions and submitted GPU recovery remain owned follow-ons.

## 10. Native MCP, process ownership and attached controls after the foundations

The accepted foundation ends at `7e04d55c`. Initial SDK-hosted MCP is
`b262daba`; recovered management is `f9368ec1`. Subsequent milestones below
are inspected Git history and detailed in the
[owning TODO](../plans/programmable-service/TODO.md).
The [29 Nov pack](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
preserves the exact previous recovery and full foundation evidence.

### 10.1 M1: one native adapter, MCP tools, resources and private HTTP

| Commit | Working increment |
| --- | --- |
| `b262daba` | Optional SDK-hosted MCP over restricted native Client; typed authoring, preparation, activation, records, operations and observations |
| `f9368ec1` | Supported model/source/settings/listener/cache management and bounded Service-owned inference; recovered write/collector/source-root/schema boundaries |
| `bb28abdc` | Explicit native acquisition preview/pull with independent grants, consent, immutable pins, original holds and retained source/cache receipt |
| `06ca3c16` | Authorized Service-bound MCP resource discovery/read over original queries |
| `f08e9148` | Bounded native control-ring invalidation subscriptions with explicit cursors/gaps |
| `dacefedc` | Private authenticated loopback Streamable HTTP using the same MCP projection |

Current core advertisement remains the supported 2026-07-28 protocol through
official rmcp 3.12. No optional Tasks/Events or legacy compatibility is invented.
Three tools — capabilities, tagged native query and tagged native command —
project the native owned DTOs and immutable capability-filtered schemas.
`Server::new(Client)` is observation-only; trusted code supplies explicit
restricted mutation grants/context.

Full-width integers are canonical decimal strings; bounded page/node parameters
remain numbers. Unknown request/reference fields refuse. Native domain errors
remain typed/safe; malformed protocol inputs remain protocol errors.
Bounded frames, arguments/results, pending requests, negotiation and stalled
writes apply below the SDK's internal error-response path too. Idle reads are
not treated as stalled writes.

ManagementContext fixes original configuration/cache targets in trusted host code.
Restricted edits can retain/change/remove an existing Local source definition but
cannot grant a new filesystem root. Both source replacement and settings edits
check the complete proposal against the exact retained original document.
No root registry or client-chosen cache path is introduced.

The original six management domains and bounded run path retain independent
grants. Operation read/cancel requires the original kind's authority; result text
requires private_details. Management entries/text/result bytes and background
inference input/output/tokens have adapter ceilings; actual native admission can
refuse earlier. Oversized outcomes refuse explicitly rather than silently truncate.

Accepted background operations survive MCP or attached-client disconnect in the
original bounded Service registry. They are ephemeral retained outcomes, not
durable exactly-once/restart-replay promises. Lost acceptance is uncertain:
inspect existing native state, never automatically resubmit.
Foreground runs have a separate lifetime (§10.3).

Acquisition previews are metadata-only; online metadata requires online_sources.
Explicit files require an immutable complete pinned selection and consent.
Exact compiled catalog recipes remain capability-bound. Quant/filter/release
selection extensions remain native-only until a concrete projection is added.
Discovery/loading never silently acquire weights. `LoadAcquired` keeps the
original receipt/cache context and original custom-cache refusal.

MCP resource URIs are exact Service-bound `zg://` views of existing native queries.
They add no inventory/store. Notifications are URI-only hints from the original
bounded control ring, not a promise of all resource changes or durable events.
Clients resnapshot after gaps or reconnect; broader invalidations need actual
publication by their existing owners.

Private HTTP requires an explicit endpoint bearer on caller-bound loopback,
exact Host/Origin handling, bounded connections/requests/body/read/write,
and joined handlers/subscriptions. Public OAuth and remote TLS are open
actual-deployment consumers. They are distinct from native endpoint credentials.

### 10.2 M2: native endpoint, typed control client and process modes

| Commit | Working increment |
| --- | --- |
| `e0383178` | Optional Linux authenticated Unix HTTP/JSON endpoint; portable metadata and original Service identity |
| `e9f42a08` | Bounded original-ring SSE observations; caller-owned cursor/gap streams |
| `5ed41ae4` | Typed direct/attached ControlClient and the same attached MCP projection |
| `81dbbce0` | Foreground daemon and MCP stdio; endpoint reservation before Service creation; serialized attach-or-embed |
| `5f17ca79` | Owned foreground runs over original request receipts and native SSE |

Endpoint ownership uses checked private XDG or explicit Unix paths, no-follow
component traversal, pinned parent ownership, owner-only modes, peer UID
credentials, a lifetime lock and inode-safe cleanup.
A discovery lock is not cross-process GPU accounting.
Only verified absence permits fallback/create. Authentication, version,
busy endpoint or unresponsive live-owner errors must never spawn another Runtime.
Reservation remains held across failed startup, failed transport and joined
Service cleanup.

`Connection`/`ControlClient` pin the original live Service namespace and grants.
Reopening a host for the same Service may preserve accepted original operations;
a restarted/replacement Service is a different owner and cannot be silently
adopted. An existing client cannot silently adopt changed grants; a fresh explicit reconnect
creates a new pinned authority context.
Direct native calls remain direct; serde/wire is only at owned boundaries.
No detached client driver, mutation retry, additional runtime or event/run store
is required.

Observation streams retain bounded parser/IO state and advance their cursor only
after complete delivery. Original pages carry explicit gaps and heartbeat behavior.
Cancellation/drop ends observation, not accepted Service work.
Transport closure joins admitted handlers and IO; Service shutdown is a separate
owner obligation.

The current product supports Linux `daemon`, MCP stdio explicit
`--connect PATH`/`--embedded` and serialized automatic attachment/embedding.
Host options and grants apply only when creating a host.
An embedded owner process does not become immortal when another client attaches.
Its exit must stop admission, cancel/join and retire original resources.
A persistent host requires an explicitly running foreground daemon/service.

### 10.3 Foreground versus retained ownership

`ControlClient::run` wraps the original native receipt directly or streams it
through bounded native SSE. Exact initial acceptance precedes ordered text and
the complete original terminal/usage. Lost foreground owner cancels its request;
transport uncertainty does not invent a completed result or automatically replay.
Explicit background runs/management are Service-owned and survive observer loss.

Borrowed `Client::connect` parity, attached ModelHandle, collected `.start()` and
drainable cancellation are still open. The existing owned control API does not
mean all target borrowed/collected SDK examples compile.
Artifact streaming and some cross-feature region/preparation/checkpoint/authoring
result DTOs remain capability-bound.

### 10.4 Explicit attached Web progression

| Commit | Supported attached workflow |
| --- | --- |
| `e56d9333` | Existing Web presentation attaches over ControlClient; live loaded owners, invoke, exact unload, allowlisted host settings |
| `29653f96` | Fixed-host configured/cached-selector load and load-and-run, original policy and exact returned registrations |
| `4f21c195` | Bounded host cache/device inventories; exact cached selection and original cold invalidations |
| `0aa8dd89` | Original cache inspect/verify/alias/reclaim with exact reader/reference checks |
| `571eda1d` | Fixed-host source/catalog discovery; local, curated and explicitly online pages |
| `261dc4fa` | Staged source editing over original retained observations; hidden Local roots preserved |
| `d989e01e` | Read-only pinned repository/file metadata, exact optional sizes and payload holds |
| `1366b42d` | Cold partial checkpoint inventory; duplicate-preserving positions, exact sizes, independent cursors/failure isolation |
| `7b20a083` | Named profile inventory/lifecycle over original Settings; safe inactive editing and protected host/default |
| `18ded29e` | Original listener inspection and exact model-scoped loopback start/stop |
| `e98a6637` | Explicit acquisition preview/pull, consent, original cache policy and retained operation ownership |
| `196f5e05` | Exact original live download observation and pause/resume/cancel; accepted evidence in §0 |

`zerogravity web --connect PATH` attaches before reading local host configuration
or constructing a Service. Browser authentication remains separate from native
endpoint authority. Native grants/actual host capabilities control availability.
One process reactor drives the existing synchronous presentation workers.
The existing Web Actions slot and retained native operations remain the same owners.

Configured loading captures the trusted host document once in the original Load
operation. A wire selector may choose an allowed cached/catalog route, not a
new host path, URL, device override or cache root. Run/output grants are checked
before load-and-run side effects. Multi-route quick-run refusal precedes preparation.
Web exit detaches accepted load and skips a following run while the native Service
retains the loaded original owner.

Source editing uses retained document existence/bytes for optimistic conflicts.
Hidden Local roots survive remote-only editing. No new local root is authorized.
Profile activation validates its named document; it does not mutate immutable
host selection or redirect admitted work. Future-action profile selection remains
open. External settings changes may still need explicit Config refresh; original
stale-write refusal is authoritative.

Listener stop binds the complete observed Service/generation/address reference.
Start requires an exact ready alias/registration and numeric loopback address.
The attached native start does not inherit arbitrary profile listener credentials
or permit remote bind; original embedded profile behavior is unchanged.
Unavailable counters/auth/scope facts remain absent. UI exit stops observation,
not an accepted native listener; Service shutdown joins listeners.

Cold partial rows, live DownloadRef, retained acquisition OperationId and local
Web action ID are different identities. Never substitute one for another.
The original cold inventory is not proof that a live transfer exists or a grant
to resume/cancel it.

### 10.5 Download-control contract and meaningful limits

| Concern | Required behavior |
| --- | --- |
| Identity | Exact nonzero Service namespace plus original monotonic download ID; a later transfer replaces the single observed slot |
| Read authority | observe plus actual host Linux/acquisition capability |
| Control authority | observe and separately granted control_download; acquire does not imply control |
| Control result | Exact DownloadControlled reference acknowledges the request, not completed pause/cancel |
| State | Running → PauseRequested; only original executor acknowledgement yields Paused. Pause refuses Publishing or requested cancellation; resume accepts only PauseRequested/Paused before cancellation and wakes original ownership |
| Conflict | Stale/missing/terminal/unavailable transition returns native 409 download_conflict; closed Service remains 503 service_closed |
| Privacy | Source/repository/revision/path require private_details; no validator, cache path, credentials or raw transport error added |
| Bounds | Existing per-field 16 KiB and projected metadata 256 KiB limits; one current/last-terminal row |
| Progress | Exact counters; logical accepted-byte rate is not network throughput; checkpoint observation is not a recovery guarantee |
| Lifetimes | Original transaction, cache lock, quota, immutable source and receipt retain ownership while paused |
| Cleanup | Cooperative cancellation and joined native/Service shutdown; uncertainty does not imply rollback or physical completion |

Mid-object pause is supported by the original executor only for a known-length
HTTP body at a proper prefix with a qualifying validator. It checkpoints, releases
the response body, waits, revalidates and opens the exact pinned Range in the same
transaction. Xet, unknown-length/capped bodies, weak validators and full-prefix
bodies defer pause to the original completed-file boundary.
A pause request does not forcibly interrupt resolution or blocked IO.
Resume does not reset acquisition budgets or count as cold recovery.

Cancellation sets the original shared atomic and wakes parked execution.
The original result determines Cancelled, Failed, Durable or DurabilityUnknown.
Cancellation racing publication does not prove rollback.
Only actual terminal/cache changes invalidate cold inventory.

The existing Downloads panel retains the original acquisition action receipt.
It disables controls on missing grant, wrong Service, unavailable observation,
disconnect, pending command or incompatible native state.
It does not replay controls on refresh/reload/reconnect.
A download query failure shows a specific warning without erasing unrelated
runtime facts. Minimal attached builds decode metadata and issue supported
commands without embedding transfer execution.

`--allow control_download` on daemon/MCP creates no AcquisitionContext or cache.
It requires host acquisition capability; an offline host can control existing
work without granting acquisition or online metadata.
This is Service-wide authority to the exact current slot, not per-initiator
ownership or tenant isolation.

## 11. Performance authority, rejected experiments and preservation

[CURRENT_BASELINE](CURRENT_BASELINE.md) and original backend owners govern measurements.
A packaging, UX, service or MCP success does not establish GPU numerical or performance parity.
Use equal source/checkpoint/codec/numerics/hardware/context/batch/workload/resource/power conditions where applicable.
Separate cold start, compile/preparation, steady state, TTFT/ITL, latency tails, throughput, goodput and memory.
Include all offered/admitted/refused/failed/cancelled/incomplete work and exact measurement/drain boundaries.
Unavailable counters are unavailable, not zero.
Sampled/aggregate-derived observations are not exact device events.
Do not sum overlapping device durations as wall time.

Fresh paired ROCm baselines, with source conditions in CURRENT_BASELINE:

| Model / concurrency | Native output tok/s | Optimized vLLM output tok/s | Scope |
| --- | --- | --- | --- |
| 0.8B C1 / C8 | 24.1796 / 42.62495 | 65.21545 / 226.56605 | Fresh pre-region paired baseline |
| 2B C1 / C8 | 10.53485 / 30.67695 | 40.1755 / 144.6099 | Fresh pre-region f79dce28 |
| 27B C8 | 5.8652 | 13.51425 | Fresh post-region 54b2c910, 32 exact timed requests |
| 27B C1 | 2.25575 | 3.82090 | Retained exact post-region source, 32 exact timed requests |

These are bounded comparisons, not full numerical/state/SLO parity.
The optimized X2 vLLM closure was restored/qualified; older unavailable-closure statements are historical.
P3C source-exact RMS/flattened GDN gate has measured native gains, not parity.
P3D instrumented trace with failed joined shutdown was rejected as performance acceptance.
Its diagnostic localization cannot promote a production selector.

Preserve correct reusable GEMM/solve/GDN/attention/norm, page/state/layout, transfer/source-window, sampling/capture/cache/admission/completion primitives.
A losing A/B removes that consumer/selector, not a correct generic primitive.
Public CUDA graph serving remains Native by measured decision; retained graph/cache substrate remains useful.
Earlier page scatter/tail-zero, transfer retirement ring and scalar/layout/kernel alternatives retain their exact historical outcomes.
Do not repeat an old negative trial without a meaningful changed model/shape/device/implementation question.
Do not delete dormant implementations merely to silence warnings.

Preserve local Renoir/gfx90c launch hold, explicit unknown-fault quarantine and independent source/numerical/state limits.
Feature compilation is not physical support.
Native Vulkan bounded operators/mapped backing are not learned whole-model parity or generic UMA/foreign storage.
General source/model/codec/mixed-device/async SSD and external compiler capabilities remain explicit where unqualified.

## 12. Remaining work and real dependencies

The foundation exit unblocks ready independent lanes.
[Full plan](../plans/FULL_IMPLEMENTATION_PLAN.md) replaces the older ROCm-before-CUDA scheduling requirement.
Common interface/resource/state surfaces have one integration owner.
Shared build/GPU capacity is coordinated; it is not another architectural prerequisite.

| Lane | Concrete remaining outcome | Dependency boundary |
| --- | --- | --- |
| ROCm, Phase 3 | Source/numerical/state/serving correctness and matched optimized parity; temporal/GDN/attention, ragged/stateful/refill work | Foundation exit plus own source/environment/capacity |
| CUDA, Phase 4 | Close correctness/ownership gaps and matched optimized parity | Independent of ROCm/MCP completion |
| Memory/serving | Original-ledger dynamic credit/pool growth/trim, demand-aware fair admission, direct paging and useful elasticity | Shared core plus each ready backend |
| PS-M1 | Consumer-needed acquisition variants, broader original-owner invalidations, public OAuth/remote TLS and optional extensions | Core stdio/private HTTP, acquisition, resources and bounded notifications are accepted |
| PS-M2 | Broader TUI attachment and serialized UI attach-or-embed; future-action profiles, execution overrides, handle parity, remaining cross-feature metadata/artifacts | Native endpoint, owned SDK/MCP/foreground streams, daemon/MCP bootstrap and explicit attached Web are accepted |
| PS-C1 | Useful bounded typed acyclic text task with fan-out/join/format and terminal edges | Existing registered models; no C2 dependency |
| PS-C2 | Complete useful source-bound authored model through normal catalog/load/run/serve | Known primitives/source and independent semantic reference |
| PS-K1/K2 | Requested/prepared/executed provenance/chains and actual multi-operation replacement | Existing region/provider contracts; no new model required |
| PS-E1/E2 | Complete recorded workload trials and real finite qualified native selection policy | Observations/records/activation; actual candidate prerequisites only |
| PS-S | Full task/session checkpoint continuation, restart/resume/fork | Qualified codecs plus task/RNG/input/output/frontier contracts |
| PS-X | Real isolated compilation/artifact/trial with parent-authoritative resource IPC and retirement | Actual artifact/provider/worker consumer |
| Vulkan, Phase 5 | Native real-model feature/correctness/performance parity | Later priority, same owners/contracts |
| Compiled providers, Phase 6 | Concrete optional MIGraphX/TensorRT/IREE/ORT measured implementations | Later native-campaign priority and real admitted interop |

Memory's detailed approved design is [ELASTIC_CONTEXT_AND_RESIDENCY](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md).
The memory TODO retains exact open implementation items.
One accounting authority distinguishes logical context, unique backing and unused guaranteed/progress/prepaid credit.
Child quotas subdivide parent authority; shared pages/UMA count once.
Growth/checkout/rollback/trim and lower-cap drain preserve spendable admitted progress guarantees.
Show that large logical limits with short requests do not allocate max-context state per session.
Direct paged append/attention and per-domain bindings must remove hidden full-context staging on the selected path.
Each backend qualifies independently; existing contiguous/gather routes retain separate admission and observation.
Basic bounded scheduling does not wait for PS-E or MCP.

Tiered prefix cache starts with actual local RAM/SSD codec/IO consumers.
Portable descriptors bind fresh owners; complete immutable extents precede manifest publication.
Admit source/destination/staging peak, queued bytes and actual async transfer ownership.
Logical demotion is not physical reclamation.
A whole-checkpoint codec does not establish bounded page/domain spill.
Prefix cache is dispensable; parking a live task needs PS-S continuation and sufficient retained/durable state.
Remote providers remain independently authorized/capability-bound.

PS-C validates intended model semantics independently before validating its lowerings.
PS-K2 requires at least two canonical semantic operations; one RMS operation's fused lowering is insufficient.
Preserve escaping outputs and separately rounded residuals when replacing regions.
A slower correct replacement can establish capability while remaining unselected.
PS-E trials record honest no-gain outcomes; E2 still needs actual selection/transition mechanics.
No production policy change without qualified benefit.
PS-S recipe/rerun is not neural restore or full resumable continuation.
PS-X process death does not reclaim unknown submitted GPU resources; a child process_shared() is not global admission.
A dedicated device or explicit maintenance scope may be the first honest isolated GPU trial.

Active queue owners remain @pvl for programmable-service, serving-and-speculation, numerics-and-context, memory-and-streaming, cpu-gpu-optimization, pipeline-composition, cli-device-routing, model-execution and model-acquisition.
Icebox retains multimodal, distributed-execution and platform-and-release.
The old P-level narratives preserve ownership/history; they do not supersede current delivery order.
No fresh promotion or roadmap is created by this handoff.

### Precise next native/UI outcome

Use the existing CLI/TUI/Web ownership boundaries and the fixed host policy.
Start from the current PS-M checklist; the logical next unit is useful TUI
attachment plus the shared serialized UI bootstrap, not a rewrite of accepted Web
controls. Preserve explicit embedded/connect modes, service-relative paths,
original grants, endpoint reservation, no fallback on live-owner errors,
foreground cancellation and observer-only cleanup.
Confirm actual current source and choose an end-to-end outcome before editing;
a new agent should not execute an old per-helper continuation schedule.

Keep future-action profile selection separate from host mutation.
Add explicit upload/import only when a real client-local artifact consumer needs
it. Public inference, browser-safe control and privileged experiments remain
different projections. Do not turn remaining DTO, handle or protocol expansion
into a prerequisite for the independent backend/memory lanes.

The companion preserves all current open markers, including partially completed
historical bullets. Their presence is not a fresh promotion or proof that accepted
subparts must be repeated. Reconcile actual source and the newer committed section
before selecting any old unchecked item.

## 13. Current source and test navigation

Paths are navigation, not ownership transfer; inspect current exports/callers/features before editing.

| Responsibility | Existing source |
| --- | --- |
| Application Service lifecycle | `crates/zerogravity/src/service.rs`, `service/operations.rs`, `service/collector.rs` |
| Client/native results and run | `crates/zerogravity/src/client.rs`, `client/run.rs`, `run.rs` |
| Task/preparation/activation integration | `service/tasks.rs`, `service/preparations.rs`, `service/activations.rs` |
| Restricted owned protocol/grants | `client/adapter.rs`, `client/adapter/management.rs`, `client/adapter/inference.rs` |
| MCP schema/protocol/transport | `mcp.rs`, `mcp/schema.rs`, `mcp/transport.rs` |
| Drafts/records/original programs | `authoring.rs`, `authoring/programs.rs`, `authoring/recipes.rs`, `authoring/program_recipes.rs` |
| Qualified checkpoint inspection | `authoring/checkpoints.rs`, `client/checkpoints.rs` |
| Resource facade | `client/resources.rs`, original core `resource_arbiter.rs` and its subtree |
| Configuration and source discovery | `configuration.rs`, `configuration/file.rs`, `discovery.rs`, `discovery/remote.rs`, `client/discovery.rs` |
| Shared cold source preparation | `prepare.rs`, `prepare/source.rs`, `prepare/selection.rs` |
| Advanced Runtime/ControlPlane | `runtime.rs`, `control.rs`; original engine `runtime.rs` |
| Semantic/prepared executable | Core model contracts; engine `prepare.rs`, `executable.rs` |
| Pipeline admission/owner retention | Engine `pipeline.rs`; facade `pipelines.rs` and subtree |
| State publication | `crates/zerogravity-core/src/session_root.rs` |
| Actual physical admission | `crates/zerogravity-core/src/resource_arbiter.rs` and host/partition/workspace modules |
| Scheduler observations | `crates/zerogravity-engine/src/router/performance.rs` and original router |
| Native operational history/sinks | `crates/zerogravity/src/operational.rs`, `operational/writer.rs` |
| Presentation glue | CLI `control_host.rs`/subtree, `tui.rs`/subtree and `web.rs`/subtree |
| Actual existing-source integration | `crates/zerogravity/tests/service_sdk.rs`, `task_authoring.rs`, `mcp.rs` |
| Original SDK/physical pipeline support | `tests/fabric_sdk.rs`, `tests/qwen_hip_sdk.rs`, `tests/support/language_pipeline.rs` |
| CLI original-input lifecycle | `crates/zerogravity-cli/tests/run_unified.rs` |
| Public examples | `crates/zerogravity/examples/fabric_sdk.rs`, `examples/mcp_stdio.rs` |
| Final acceptance entry | `scripts/check.sh`, `scripts/native-gpu.py` |

Paths without a crate prefix in the facade rows live under `crates/zerogravity/src/`.
Keep OpenAI protocol behavior in its serving owner; avoid a serving→facade dependency cycle.
Only extract genuinely neutral shared transport helpers when both consumers need them.
CLI browser wire stays a restricted presentation projection.

### Native attachment and current transfer navigation

| Responsibility | Existing source |
| --- | --- |
| Direct/attached typed client | `crates/zerogravity/src/client/control.rs`, `client/control/runs.rs` |
| Portable exact-integer codec | `crates/zerogravity/src/wire.rs` |
| Native endpoint ownership | `crates/zerogravity/src/native/endpoint.rs`, `native/server.rs`, `native/connection.rs` |
| Native observations and request streams | `native/events.rs`, `native/server/events.rs`, `native/runs.rs`, `native/server/runs.rs` |
| MCP resources/subscriptions/private HTTP | `mcp/resources.rs`, `mcp/subscriptions.rs`, `mcp/http.rs` |
| Native acquisition/inventory/profiles | `client/adapter/acquisition.rs`, `client/adapter/inventory.rs`, `client/adapter/profiles.rs` |
| Portable live downloads | `client/adapter/downloads.rs`, `client/adapter.rs` |
| Original control state | `crates/zerogravity/src/control/downloads.rs`, `control/download_status.rs` |
| Actual checkpoint/range acquisition | `crates/zerogravity-artifacts/src/acquisition/executor.rs` |
| Foreground daemon/MCP ownership | `crates/zerogravity-cli/src/process_host.rs` |
| Attached presentation | CLI `control_host/attached.rs`, `web/attached.rs`, `web/actions.rs` |
| Browser live panel/action receipt | `crates/zerogravity-cli/web/src/main.jsx`, `work-state.js` |
| Real attached process/transfer fixture | `crates/zerogravity-cli/tests/web_attach.rs`, `tests/support/web_transfers.rs` |
| Real Firefox driver | `crates/zerogravity-cli/web/src/browser-smoke.mjs` |
| Native control SDK integration | `crates/zerogravity/tests/native.rs`, `tests/control.rs`, `tests/process.rs` |

Unprefixed native/facade rows are under `crates/zerogravity/src/`.
Browser source is rebuilt into the existing tracked `web/dist` bundle.
Keep fixtures in test support; no production acquisition/network path depends on
the controlled LICENSE transport.

## 14. Engineering, validation and continuation discipline

Use efficient native Rust with simple explicit ownership.
Reuse/reexport original semantic/source/state/provider/resource/receipt/artifact types.
Share implementations at their lowest appropriate existing owner before inventing abstractions.
Prefer concrete enums/slices/moves/borrows/static dispatch when useful.
Avoid a trait per helper, pervasive generics, compulsory allocations or unsafe shortcuts for theoretical zero cost.
Retain real heterogeneous/provider/transport boundaries where needed.
Resolve selectors, permissions, source identities, schemas, mappings and compilation before execution.
Keep token/tensor hot paths bound to original compact prepared owners.
No new graph interpreter, token scheduler, allocator, plugin registry or UI-private SDK.

Production code cannot depend on test helpers, fixture prompt schedules or finite captured qualification recipes.
Reusable execution primitives belong in production; comparison/fault/case orchestration remains test/diagnostic support.
A renamed whitelist is not a runtime capability.
Model geometry/IDs/state/source authentication validate independently of the test matrix.
A backend without a real kernel refuses explicitly.
Keep exact numerical/state/cancellation/physical tests, not placement-policy bureaucracy.

Work in substantial coherent implementation units.
Batch related changes, inspect independent review, resolve failures together and run the assembled gate last.
Do not invent an acceptance phase per helper or repeatedly rerun unrelated unchanged physical evidence.
Reuse applicable accepted evidence with exact scope.
Inspect all semantic and cleanup results, including interrupted/failed attempts.
Compilation/mocks do not establish inference, source, physical retirement or performance.

The prescribed isolated gate is in current AGENTS.md:
`CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 python3 scripts/native-gpu.py --require-private-network -- bash scripts/check.sh`.
Where the outer connector shares networking, supply a proven private child netns.
The verified recovery wrapper on L5 is:

```sh
CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
unshare --user --map-root-user --net -- \
python3 -B scripts/native-gpu.py --require-private-network -- bash scripts/check.sh
```

The nested user/net namespace supplies namespace-local loopback control; host networking
and privileges remain unchanged. A plain child bwrap netns with dropped network capabilities
could not bring up its private loopback; no tests ran in that failed setup attempt.
Never bypass require-private-network.
Coordinate build/runtime/GPU memory; reduce build parallelism for observed pressure.
Use python3 -B / PYTHONDONTWRITEBYTECODE for read-only agent preflight.
Do not let stale Cargo timestamps hide externally supplied source changes.

Normal declared Nix/Cargo dependency acquisition is authorized.
Use configured trusted caches/hash-verified sources and one lock/toolchain authority.
Acquire missing declared inputs before isolated locked/offline execution.
A cache miss is not an unavailable dependency.
No redundant exact pins, host-path restrictions, extra approval gate or historical-SHA restore without a concrete engineering reason.
Preserve signatures/trust/integrity/license/model/device boundaries.
New model payloads, exceptional manual SDK installs, privileges, recovery and deployment retain applicable authorization.

Maintain one persistent main checkout.
Only one writer owns an overlapping surface; parallel agents can inspect or use bounded ephemeral external scratch.
Preserve unrelated work; commit only own explicit paths after inspecting staged stat.
Commits remain signed.
Push/force-push/tag/publish/deploy/destructive changes require explicit confirmation for that action.
Do not silently change host drivers/services/configuration, reset another GPU owner or treat historical approval as new device recovery permission.

### Delegation and closeout

Current AGENTS.md explicitly selects GPT-6.1 Sol xhigh for delegated coordination,
implementation, execution and review. This recovery used independent native
contract review, focused process/Firefox recovery and historical documentation
lanes. Root inspected source and actual logs independently.
Keep one writer per overlapping source surface and one shared build owner.
L5 alone authors source; X2 is a shared AMD execution/testing host and A1 is not
a source-authoring fallback. Do not reset/kill other device owners.

The older root queue paragraph saying no new subagents belongs to historical
Fabric transition context and does not override the current AGENTS delegation
and latest user/developer direction.

A completed final report must state working behavior, accepted source, meaningful
limitations and next larger outcome. Counts alone do not prove correctness.
Do not stop for routine confirmation of already authorized reversible substeps.
Do not push/deploy because a task asked for a signed implementation commit.

### Exact next prompt

Use [NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md).
It begins with the current source/ownership check, reads this main body and the
historical concordance, then continues broader TUI attachment/serialized UI
bootstrap through original owners. It does not restart F1/F2/F3, accepted M1,
native transport, attached Web data/action work or this recovered transfer unit.

## Appendix A — complete original context and how to use it

This pack extends retained history; it does not discard the exact earlier inventories. The 30 Nov companion adds a complete source-linked current design/open-work map.

| Retained pack | What to read |
| --- | --- |
| [27 Nov OA7D](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md) | §§0–13 architecture/source/UX/serving; Appendix A full engineering inventory; B dated unresolved markers; C complete Git ledger; D exact post-OA4B narratives; E earlier main body; F recovered OA7E context |
| [27 Nov OA4B](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md) | All post-UX-P-M1 landings and original transport/Responses context |
| [26 Nov UX-P-M1](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md) | Complete preceding UX/polish/default/error/live-performance design and chronology |
| [26 Nov UX9B exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md) | Exact UX1–9B progression and shared native/Web product contracts |
| [25 Nov Phase1 exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md) | All 880 reachable commits at that exit; 49-commit foundation delta; exact accepted narratives; original previous body |
| [25 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md) | §3 original architecture; §6 October–Nov chronology; §9 rejected/held experiments; §12 specs/historical chain; inventories/ledger appendices |
| [24 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md) | Whole-program preparation through 17e2b717 and earlier exact source/physical design |
| [24 Nov morning](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md) | §§3–15 original mission, detailed historical decisions and retained experiments |
| [23 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md) | Build/features/product convergence and original performance boundaries |
| [22 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md), [21 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md) | Large original source/GPU/state/benchmark and evidence archives |
| [20 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md), [18 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md) | Earlier GPU/capture/streaming/27B and ownership work |
| [15 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md), [14 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md) | Early complete implementation recovery and prior design history |

Read an old main body for architecture, then the exact targeted experiment/landing appendix.
Its then-next prompt and pending snapshot are historical.
Look at newer owning TODO/source before treating a marker as unfinished.
Original Git retains superseded/removed specification bytes.
Do not regenerate thousands of historical inventory/receipt/hash lines for routine work.

Specification crosswalk:

| Subject | Existing authority |
| --- | --- |
| Vision/original ontology | [master](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md), [vision](VISION_SCOPE_AND_PRINCIPLES.md), [modular architecture](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md) |
| Source/model/codecs | [formats](FORMATS_QUANTIZATION_AND_LOADING.md), [semantics](MODEL_SEMANTICS_AND_COMPATIBILITY.md), [immutable source](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md), [acquisition](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md) |
| Regions/composition | [composition](COMPOSITION_AND_EXTENSION_CONTRACTS.md), [regions](../plans/pipeline-composition/REGIONS_AND_PROFILES.md), [shared execution](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md), [naming](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md) |
| State/failure/physical | [state](STATE_CACHE_AND_TRANSACTIONS.md), [invariants](INVARIANTS_AND_FAILURE_SEMANTICS.md), [command/resource](ASYNC_RESOURCE_COMMAND_IR.md), [execution spine](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) |
| Memory/IO | [residency](MEMORY_RESIDENCY_AND_IO.md), [virtual tensors/SSD](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md), [new elasticity/tiering](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md) |
| Numerics/performance | [correctness policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md), [baseline](CURRENT_BASELINE.md), [backend plan](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md) |
| Serving/UX | [public serving](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md), [CLI lifecycle](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md), [native polish](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md), [CLI guide](../../docs/CLI.md) |
| Programmable stack | [design](../plans/programmable-service/README.md), [API](../plans/programmable-service/API_AND_PROTOCOLS.md), [phases](../plans/programmable-service/IMPLEMENTATION_PHASES.md), [TODO](../plans/programmable-service/TODO.md) |
| Fabric evolution | [Fabric vNext](../plans/fabric-vnext/README.md), [transition](../plans/fabric-vnext-transition/README.md), original linked decisions/acceptance |
| Multimodal/distributed | [multimodal](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md), [distribution](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md), [peer state](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md) |

The OA7D Appendix A remains the exhaustive .agents/docs/plans/prior-art/research/docs inventory.
Its Appendix B is a dated literal unresolved snapshot, not current authority.
Appendix C supplies exact complete older chronology through OA7D. The
[companion Appendix B](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md#earlier-bridge--every-post-oa7d-commit-through-ux11d)
adds the exact 22-commit OA7D-to-UX11D bridge; the 29 Nov pack adds every
post-UX11D commit through f9368ec1, and Appendix B below records the subsequent
continuation. The bridge preserves commits that otherwise appeared only in the
untracked 28 Nov recovery narrative, plus two absent from earlier handoff ledgers.
No requested original context is discarded by using this linked historical chain.

## Appendix B — exact continuation ledger and complete history coverage

The retained chain accounts for all **1,022 reachable commits through recovery
entry `e98a6637`**: 939 through OA7D, the companion's 22-entry bridge through
UX11D `683ac065`, 39 post-UX11D entries through initial MCP `b262daba`, operational
recovery `f9368ec1`, and the 21 subsequent entries below. These are complete Git
references, not claims that every intermediate experiment passed. Accepted
transfer implementation `196f5e05e3cdc70608b29108f75a0092e19d9105` follows this
historical boundary and is recorded separately in §0 and the companion.

The 29 Nov pack Appendix B retains those 39 post-UX11D landings through initial
MCP `b262daba`, plus operational recovery `f9368ec1`.
The following **21 actual Git entries** are the complete subsequent sequence
through recovery-entry `e98a6637`. Commit inclusion records source history;
each owning TODO states its own executed qualification and limits.

| Full SHA | Actual subject |
| --- | --- |
| c86e2f2e6db0fc63e5ece1b1d230a611b6708576 | docs: preserve programmable stack recovery and full handoff |
| bb28abdc34726550811364410aea115826c16e10 | feat(mcp): project explicit native acquisition |
| 06ca3c165710f57bede4d9c19cf58ee5b5c5a8b8 | feat(mcp): expose authorized native resource views |
| f08e91480a97deae2eda7213c70753bedd4ea013 | feat(mcp): project bounded native control notifications |
| dacefedc12b54bc6061b1d577de341d0edf9c9e2 | feat(mcp): host authenticated loopback HTTP |
| e0383178ed22e20d95ce160638ce33342581e1c3 | feat(native): add authenticated local control attachment |
| e9f42a0817130710aaa0db6ffd23849771e4f62e | feat(native): stream bounded control observations |
| 5ed41ae4e4dde0fc221794b769df2ca1743787cb | feat(control): attach typed SDK and MCP clients |
| 81dbbce052c9e703b117c1ef589aa92a4c1ed670 | feat(cli): add headless service and MCP process modes |
| 5f17ca79b83a94313861cdefba508a1c30b9e976 | feat(native): stream foreground runs over original receipts |
| e56d933333ef9951ace126600ba7689c916390de | feat(web): attach existing UI to native control hosts |
| 29653f964f872e9cc196767720db16a150743eb8 | feat(native): load configured routes for attached Web |
| 4f21c195dd0fe359f0efa98e567b5b64e0ffc040 | feat(native): expose host cache and device inventories |
| 0aa8dd894856db20036a90729f5ea02c14eaeb6d | feat(web): expose native cache maintenance |
| 571eda1d94ad91b1b4c640f3018a1c738ed0933c | feat(web): expose host source discovery |
| 261dc4fa3129bc5cf080dfa84723f7493f9f4053 | feat(web): manage attached discovery sources |
| d989e01ed07845796be397d78f4b36265de3bf47 | feat(web): inspect attached repository files |
| 1366b42dd70dd5ba277c8184516a09de8cb34e28 | feat(web): expose attached partial checkpoint inventory |
| 7b20a0830fec4a1034d9f97474ea1c48216ad4c9 | feat(web): manage attached configuration profiles |
| 18ded29ed39e9c76ab1215d8a7292aafd66ff09c | feat(web): control attached native listeners |
| e98a66370914edc804ecc3bb840554f5d9173a7e | feat(web): acquire explicit sources through attached native host |

The current transfer recovery and requested new handoff are separate signed
checkpoints recorded in §0 after acceptance. No self-referential future SHA is
invented. The companion includes the exact dates/subjects, all retained
historical/design files, current owning-plan open markers and supplementary
non-template specification/release markers.

The historical chain starts with the 10 Oct master design and first reachable
Git source `be95424837deb7919adf34503db71d27d3ad3adb`.
The 25 Nov Phase1 pack preserves its then-complete 880-commit ledger and earlier
narratives; later packs retain every subsequent milestone/decision and link
the exact prior bodies. Git retains removed/superseded bytes.
This requested handoff adds the current missing boundary without manufacturing
a second engineering task database or deleting old context.

## Appendix C — reconciled stale statements and remaining cautions

| Older statement | Current interpretation |
| --- | --- |
| 29 Nov next-agent prompt: acquisition preview/pull is next | Native projection accepted at bb28abdc; attached Web projection at e98a6637 |
| Old CURRENT_HANDOFF next list: configured load, cold inventory, profile/listener/acquisition controls | Accepted through the explicit attached-Web progression in §10; broader TUI and UI auto bootstrap remain |
| Generic claim that TUI/Web both support automatic native attachment | Foreground daemon/MCP bootstrap and explicit Web connection are accepted; broader TUI and serialized UI attach-or-embed remain open |
| Foundation descriptions saying no live registration or deferred-reader retention | Bounded CPU live registration/admitted composition and task activation are accepted at F3 |
| Old source/provider audit tables in design docs | Historical starting audits; current implementation notes/TODO/source govern |
| Historical ROCm-before-CUDA requirement | 28 Nov foundations-then-parallel decision supersedes serial backend scheduling |
| Old extra build acquisition approvals or blanket offline cache policy | Current AGENTS authorizes normal declared trusted dependency acquisition |
| Cold partial records or acquisition receipt treated as live download control ID | Distinct identities; only exact Service/download reference controls current native slot |
| Pause response interpreted as Paused/completed | Request accepted first; original executor acknowledges actual pause |
| Live range reopen interpreted as cold recovery | Same transaction; resumed_bytes can remain zero |
| Cancellation response interpreted as rollback | Actual native terminal/publication receipt decides the outcome |
| Historical numerical/environment/qualification failures | Preserve their original scope; use current baseline and newer owning records before treating them as blockers |

The exhaustive open-marker appendix intentionally preserves partially completed
or superseded bullets with their context. It is a completeness aid, not current
priority ordering. Do not silently mark broader numerical/state/source/backends,
whole-model Vulkan, trained embeddings, synthesis/images, direct dynamic paged
memory or general checkpoint continuation complete because predecessor metadata
or bounded fixtures passed.

## Appendix D — continuation facts that must survive another window

- Original mission: one practical Rust execution fabric; inference first; people
  and agents can inspect/program useful layers live through native SDK/MCP.
- Preserve original source semantics, numerical identities, state publication,
  physical admission/completion, fair scheduling and retained readers.
- Preserve the bounded F1/F2/F3 exit, every M1/M2 accepted consumer, and explicit
  distinctions among current source, target examples, historical experiments and
  future capability.
- Preserve typed task/model/mapping domains, exact live references and fresh
  reauthentication/rebinding of portable recipes.
- Preserve direct native performance and original hot-path owners; no extra
  scheduler, allocator, graph interpreter or UI-private SDK.
- Preserve separate authority for observation, mutation, activation, private
  data, online metadata and payload acquisition.
- Preserve exact acceptance versus completion, foreground versus Service-owned
  work, volatile retention versus durable publication, and unknown outcomes.
- Preserve originals of every design/specification and complete chronological
  chain; use the companion for the exhaustive current open-work concordance.
- Preserve dynamic-resource/tiering design and constrained-concurrency goals
  without claiming their full implementation.
- Preserve honest offered-work performance, all numerical/state/physical
  conditions, rejected production selectors and correct dormant primitives.
- Preserve ready independent lane dependencies; no new all-backend/MCP/optimizer
  prerequisite or per-helper evidence bureaucracy.
- Preserve host/worktree/signing/push permissions, user README and unrelated work.
- Before handing off, ensure owned jobs are terminal/joined or explicitly
  transferred with supervision. A job ID alone is not a transfer of ownership.
