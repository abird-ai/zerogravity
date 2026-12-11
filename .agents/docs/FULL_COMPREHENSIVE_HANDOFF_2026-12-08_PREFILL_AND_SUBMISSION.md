# ZeroGravity — comprehensive handoff: exact prefill, decode and submission frontier

**8 December 2026 · implementation cutoff `06516294c1a4f5ab653500da5688a41bbad34a45` · L5 main**

This is a requested navigation and recovery snapshot, not a replacement
specification, evidence bureaucracy or new work queue. It includes the
original design/decision history, all implementation milestones through
the recovered cutoff, present selected routes, quantitative evidence,
rejected alternatives, and the remaining work in each owning plan.
[Exact history and complete document/open-work inventory](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md) ·
[copyable next-agent prompt](NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md).

## 0. Recovery outcome and authority

The turn reported stuck after “Computed ZeroGravity bandwidth and prefill
metrics” had in fact completed. On 8 Dec read-only recovery, both L5 and
X2 were clean at **06516294**, `perf(hip): reuse vectorized projections
across narrow prefill`. No reset or repeat implementation was necessary.
L5 main was 18 commits ahead of its local origin/main tracking ref
9ff56b978431f86726d4fd79a8f8f683c83dd2bf; the last remote verification
was the earlier authorized push, not a remote query today. X2's tracking
ref is not authoritative. 1,202 reachable commits at the source cutoff.
A subsequent documentation-only handoff commit is expected.

Recovered existing results, not a new inference campaign:

- L5 `target/prefill-dense-close-gate.log` records portable-release and
  tooling passed on 4ea53319. `target/prefill-projection-gate.log` records
  all 13 successful phases on the current implementation.
- X2 `target/prefill-projection-selected-trace/trace_kernel_trace.csv`:
  two P8 frames of **1,066** actual kernels, four D8 frames of **380**.
  Device busy samples P8 81.047/81.289 ms; D8
  23.979/24.036/24.067/24.026 ms.
- Both models: ten state/logit digest witnesses each in
  `tmp/zg-prefill-projection/state-{2b,08}.log` exactly equal the
  preceding 4ea53319 logs. Read the real semantic/withheld tests, not
  just digests. Normal profiled and tight SDK logs contain replay,
  native retirement and successful tests. 680 timed requests across
  120 waves and eight exit-zero retirements verified in retained log.
- X2 idle at 259,776,512 B VRAM, zero busy, empty KFD process list;
  current host available RAM was about 14.9 million KiB at preflight.
  No active owned hardware job. Other host users/jobs are not ours to
  terminate. The bridge-wide job list is not scoped to this conversation.
- L5 reports a signed commit with unestablished local trust; X2
  allowed-signers configuration is unavailable. No new trust change.
  No remote push, deployment, new weights or hardware run in recovery.

**Selected now:** original Qwen3.5 0.8B/2B HIP V2 small-model paths,
with exact private recurrence, grouped attention/prefill, packed
projection edges, original authenticated pitched weights and
provider-qualified vectorized/cyclic products. 2B D8 zero stock weight
GEMMs on the selected normal route. Both full-workload kernel-count
targets beat the previously measured optimized vLLM comparator
(1,334 P8-equivalent first-token wave / 389 D8). That is not universal
latency parity, and tight or unsupported routes may fall back.

**Next:** actor submission cost, per-command metadata transport,
rocBLAS solve synchronizations and large stock BF16 prefill. 2B
sustained C8 233.755 tok/s versus the earlier separately refreshed
vLLM 235.737; C1 and TTFT still lag. Do not restart staggered K/V or
chase counts without a delivered gain. Keep CUDA27B, row merge and
desktop maintenance independent. No unfinished gate on 06516294.

## 1. Read-first sequence

1. [AGENTS.md](../../AGENTS.md), [plan rulebook](../plans/README.md),
   [live queue](../plans/TODO.md) (Active/Icebox/Closed near the foot),
   [delivery order](../plans/FULL_IMPLEMENTATION_PLAN.md#delivery-order).
2. Read this handoff §§0–12 and the
   [8 Dec history/open-work companion](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md).
   Read [CURRENT_BASELINE](CURRENT_BASELINE.md) from the latest twelve
   7 Dec entries through the earlier cached-decode comparator and
   negative screens. Its dated entries contain the complete cells,
   adverse observations and exact qualifications summarized here.
3. Follow [7 Dec staggered K/V handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)
   §§2–7, and its [eleven-commit companion](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md);
   it is historical, particularly its disabled-selector statement.
   Read the [6 Dec cached-decode handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)
   §§5–6 and Appendix A for the original comparison and 109-commit bridge.
4. For foundations and product/release context read the
   [3 Dec desktop handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
   and [companion](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md),
   then [30 Nov native-transfer handoff](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
   and [complete earlier history/open-work inventory](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md).
   §§2–4 and the new companion resolve the original design, October
   decisions, exact historical ledger intervals and every spec path.
5. Read the live [model-execution](../plans/model-execution/TODO.md),
   [cpu-gpu-optimization](../plans/cpu-gpu-optimization/TODO.md) and
   [numerics-and-context](../plans/numerics-and-context/TODO.md) checklists;
   include their earlier accepted sections, archives and linked
   specifications, not only Uncommitted. §10 routes every other lane.

Read-only preflight:

    cd /home/pvl/spaces/abird/src/zerogravity
    git status --short --branch
    git log -1 --oneline
    git worktree list
    git rev-parse HEAD origin/main
    git merge-base --is-ancestor 06516294 HEAD
    git log --oneline 06516294..HEAD

Preserve all newer/unrelated work; report missing/non-ancestor checkpoint
instead of reset, push, branch or worktree. Existing L5 source is the
authority; a fresh remote checkout may lack the 18 implementation/history
commits after last recorded published main plus this docs handoff. Current
source, tests, executed results, live plans and current user instructions
outrank historical prose or prompts.

## 2. Original brief, contracts and decisions

The [vision and user journeys](VISION_SCOPE_AND_PRINCIPLES.md) and [10 Oct master plan](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md) predate the first Git commit (13 Oct). The aim was a local, usable inference product with faithfully implemented trained models, efficient physical execution and low cost to add a model, operator or device. **Reuse a mathematical model and an execution fabric, not a separate engine per model, provider or UI.** CLI, SDK, API and router use the same lifecycle. Training, arbitrary external effects and every proposed device/modality are not implicit product claims.

- **Decisions versus hypotheses.** The [12 Oct final architecture review](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md), [critique](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md) and [reconciliation](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md) distinguish user requirements U-001–022, proposals P-001–091 and open decisions O-001–071. Keep the original categories; not every proposal is an instruction. [Requirements and tests](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md), [phased roadmap P00–23](../plans/IMPLEMENTATION_ROADMAP.md), [experiments H01–86](../plans/EXPERIMENT_PROGRAM.md), [integrated Stage-0 gates](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md) and [release gates](../plans/RELEASE_ACCEPTANCE_GATES.md) preserve the proof obligations. Stage-0, NPU, V4, fabric, distributed and serve gates are scoped hypotheses, not 61 passes. [Engineering spec ES-00–15](../../docs/ENGINEERING_SPECIFICATION.md) and [whitepaper](../../docs/WHITEPAPER.md) are the original public design, not a performance report.
- **Representations.** Authenticate source (config, tokenizer/processor, tensor roles, axes, immutable backing); express trained math, precision, effects and shapes in a semantic program/forward plan; prepare an executable for real capabilities and owners. The semantic and prepared forms endure; compiler IRs are transient. Task/pipeline control is not another graph interpreter or token scheduler. Fuse/replace only closed regions preserving all escaping values, rounding and effects. [Semantic IR](SEMANTIC_IR_AND_COMPILER.md) · [task/compiler refinement](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md) · [minimal execution spine](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md) · [composition](COMPOSITION_AND_EXTENSION_CONTRACTS.md).
- **Sources and math.** HF is a distribution ecosystem; Safetensors/GGUF are representations; GDN, transformer and MoE are architectures. Authenticate exact source files and logical ranges; reference a real original owner, not a hash pretending to own bytes. GGUF codecs and derived quantizations have their own numerical contracts. Original Qwen3.5-0.8B/2B and Qwen3.8-27B are the first performance family, not fixture-sized implementations. No silent quantization, remote model code or mandatory ONNX/Python conversion. [Model semantics](MODEL_SEMANTICS_AND_COMPATIBILITY.md) · [formats](FORMATS_QUANTIZATION_AND_LOADING.md) · [immutable sharded sources](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md) · [acquisition](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md) · [derived quantization](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md).
- **State and output.** One logical publisher commits one complete `StateRoot` per session before exposing the committed output. KV, convolution, recurrence and position must agree at the same causal frontier. Fork/prefix/restore require complete-compatible domains, generation, layout, numerics and retained readers. A ready device event is not publication; cancellation, rejected speculation and withheld output must leave the prior root unchanged. A zero frontier is not proof of zero bytes. Durable recipes, attempted delivery, replay and exactly-once side effects are different promises. [State and transactions](STATE_CACHE_AND_TRANSACTIONS.md) · [failure semantics](INVARIANTS_AND_FAILURE_SEMANTICS.md) · [hybrid/speculative state](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md).
- **Physical authority.** One `ResourceArbiter` admits unique backing, weights, context/compiler/code, roots, scratch, transfers and actual overlap. A backend suballocates inside that budget. Retain real owners, checked views, actual solve operands and in-flight completions; UMA/shared backing is counted once. Pool retirement, releasing an envelope and driver memory returning to idle are different. Unknown submitted work fences/quarantines; a failed submission cannot silently switch providers and mutate the same root. One fair worker; no batch-padding with fictitious work. [Async commands/resources](ASYNC_RESOURCE_COMMAND_IR.md) · [memory and I/O](MEMORY_RESIDENCY_AND_IO.md) · [scheduling](SCHEDULER_BATCHING_AND_SPECULATION.md) · [backend contracts](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md).
- **Scope extensions.** v4.1: minimum efficient execution granularity across native and compiled fabrics. v4.2: independent compute, weights, live state and cache placement, with explicit authenticated transfers. v4.3: zero-config local UX, exact model routing, multi-model residency and public inference. v5/v5.1: multimodal tasks, verifiable assemblies, rational media clocks, causal output, bounded QoS and context hints. These extend the same state/resource/extension contracts. [Routing](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md) · [CLI/API](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md) · [distributed placement](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md) · [multimodal v5](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md) · [v5.1 architecture](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md) · [assemblies](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md) · [real-time QoS](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md).
- **Optimization.** Reuse mature operators where compatible; native CUDA/HIP/Vulkan do not require model export. Optimize actual delivered work after numerical, physical and lifecycle checks. vLLM is a performance comparator, **not** an arithmetic oracle. Keep correct reusable kernels/layouts/transports dormant when a consumer loses; remove the losing wiring, allocation and cold inventory. Don't propagate qualification case lists into production. [Numerics and benchmarks](NUMERICS_QUALITY_AND_BENCHMARKS.md) · [concurrent goodput](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md) · [gfx1151/UMA](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md) · [qualification policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md) · [structure/naming](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md).

For the other original specs (operators, codegen, cost/risk, transport, retained replay, SSD, NPU cooperation, security, examples, research and prior art), use the [complete classified document inventory](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md#appendix-a--complete-current-document-inventory) and the [3 Dec inventory and plan extracts](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md). Sources outside `.agents/docs` and `.agents/plans` stay in their authoritative places; this handoff links them rather than forking the spec.

## 3. History from the beginning (including the preservation limits)

### Original decisions and the pre-rewrite record

There are **two kinds of history**. The 6 Dec bridge counted 1,178 reachable commits through 6cab5d4e; the 7 Dec staggered-K/V boundary contained 1,189; the recovered current implementation contains 1,202. It does not recover the earlier, rewritten CPU/GPU commit graph. The [October master](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md) is the design; the original decision register and 17 Oct handoff preserve work deliberately retired from the live tree. These commands read them in place, without restoring old directories or worktrees:

```sh
# Verbatim owner decisions, proposals and questions; historical, not new grants.
git show 1b761119:.agents/plans/DECISION_REGISTER.md
# Recovered chronology, full phase tables, negative findings, 94-source catalog,
# original validation limits, later decisions, paused drafts and their exact scope.
git show 1a22597d:.agents/docs/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md
# Original v1 handoff embedded in v2, plus the v3 design as it then stood.
git show 7e61cb63:.agents/prior-art/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md
git show 7e61cb63:.agents/prior-art/DESIGN_EVOLUTION_V3_SNAPSHOT.md
```

By 17 Oct the published-design register had grown to **70 user decisions U-001–070, 96 proposals P-001–096 and 74 open questions O-001–074**. These are dated records, not 240 current requirements. U-001–022 cover Rust ownership, model breadth, specialization with safe fallback, local and distributed hardware, the native router and design publication. U-023–040 move from packaging to real small-model CPU/accuracy, GPU kernel/residency, asynchronous readback, failure fencing and adversarial review. U-041–055 cover multimodal/spec integration, preserving the user README and complete GPU operator/state paths. U-056–070 cover native CUDA/HIP, the first fleet, delegation, workspace layout, conditional concurrency, XDG acquisition, broad model ambitions, explicit approval boundaries and the simpler plan/TODO process. `631e59fd` moved the register and `ace934b4` pruned the superseded archives; **Git still contains the text**. For the multimodal additions see the [v5.1 decision and provenance record](../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md). The date on a note or an old push approval does not override today's instructions.

| Early implementation, before the current chronological bridge | Accepted scope and limits |
|---|---|
| Bootstrap and CPU | Rust/crane/Nix packaging, source GGUF and official config/tokenizer. Short original Qwen 0.8B/2B 8×32: 256/256 greedy choices per model after investigating real top-20 failures. Historical functional contexts through 8K (16/16); four 16K/32K cells deferred, not 20/20. Independent 8K GDN/logprob discrepancy was not erased by a functional pass. Later GPU capacity/serving claims have different inputs and acceptance. |
| P07-A–G3b | A/B: source Q4 + dynamic Q8, other codecs/F32, then host/hybrid comparisons. C/D: bounded keyed residency, source-cache reuse and typed events. E/F: actual async readback, retained original handles and uncertain completion quarantine. G1/G2: global physical admission, fair queue, attested device identity and real Vulkan execution; initial AMD strict-FP32 refusal. G3a/G3b: WideF64 qualification, forced abandonment, shared immutable model and independent sessions. A mock or selected region was not yet a full GPU model. |
| H1–H14 | H1–3 all 187 original GGUF projections, source RMS and grouped head norms. H4–8 private causal Conv3 history, recurrence, Q/K normalization, ordered SiLU and nonlinear coefficients. H4 initially missed 1,840/6,144 second-token values; fixed the stored FP32 boundary rather than changing tolerance. H9–12 RoPE/private KV, bounded QK, padded softmax and value accumulation including signed zero. H13–14 embedding/pointwise/residuals and dynamic activation quantization/status. |
| H15–H25 | H15's exact original title/ID was not recovered. H16–18 resident forward/state feedback, state-only prefill and genuine continuous 512-token all-domain qualification. H19–23 contiguous aliasing, prepared ranges, portable scoped checkpoints, view/certificate and projection bindings. H24–25 native CUDA/HIP enablement and promotion into the shared workspace. Historical 135 profile checks + 12 host fingerprints over five qualified profiles/four healthy GPUs; not a claim of acceptance on the held Renoir or of today's release binaries. |
| 17–18 Oct onward | Pinned metadata-only candidate discovery and explicit GGUF filename quant selection; the two paused drafts in the 17 Oct handoff were subsequently implemented as `04363c3e` (bounded full-path filters and exclusion closure) and `8195c18e` (verified required native Xet indexes). Don't restore old draft branches or treat them as pending. Later acquisition capabilities and real outstanding work are in the current owner. |

**Known preservation limits:** the October recovery found an older handoff through P07-G3b with **94 nested source sections**, 13 appendices and three shared snapshots in `7e61cb63:.agents/research/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md`. It did **not** recover the original 33-node Git graph, the later 129/191-source H4-era aggregates or the complete set of 70 deleted reports. Some early reports survive inside the 94 sections; later H4–H25 scope survives in the decision and owner records. Do not promise missing verbatim transcripts, hashes or exact H15 evidence. Consult the 17 Oct handoff's **“Correction and precise recovery boundary”** for exactly what was found.

### From that foundation to the current product

| Period | What changed and why it matters | Where to recover the details |
|---|---|---|
| 10–22 Oct | Reviewed the architecture; landed source identity/sharded cache transactions, CPU math and source/layout/tokenizer/Qwen/Gemma contracts. Audited CubeCL/native CUDA/HIP, resident owners, workers and semantic output publication. Parser support did not qualify a trained model. | [Master](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md), [beginning-to-current chronology](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md#beginning-to-current-chronology). |
| 23 Oct–3 Nov | Single-binary product, device/PCI/source selection, context admission, ordinary source-derived execution separated from finite captures. Fabric transition consolidated shared source/state/runtime/SDK/serving at `8c43844` (S/F and bounded Q0/Q1/Q2), not universal model or backend parity. | [Transition architecture](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md), [parity matrix](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md), [decisions, risk and acceptance](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md). |
| 5–20 Nov | Populated HIP, real budgets, resident 27B, source windows and lifetime repair. CUDA B2/B4/B8, compact feedback, GDN/attention and chunked prefill; X2/27B recovery, hybrid paged KV/COW, fair refill, graph/cache and SSD trials. Kept negative results and the boundary between fresh output and nonzero prior state. | [Populated-HIP archive](../archive/2026-q4/plans/populated-hip-serving/TODO.md); [14 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md), [15 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md), [18 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md), [20 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md). |
| 21–25 Nov | Typed failures, product/build and public serving, matched performance work; HIP projection/RMS and GDN trials. Shared authenticated materialization, closed regions, prepared resources/state/observations → bounded Phase 1 exit `5a7535e7` / `d5030ad4`. | [21 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md), [22 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md), [23 Nov](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md), [24 Nov trials](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md), [24 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md), [25 Nov foundations](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md), [Phase 1 exit](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md). |
| 25–28 Nov | UX-1–10: shared CLI/control/downloads, canonical run/serve/config/profiles, then TUI and embedded Web on original owners; UX-P interaction and observations. OA-1–10: bounded Responses/Chat/Completions, capability-gated embedding/audio, OA-7E learned translation `1585b579`, bounded text Realtime `4735621b`, supported-subset closeout. P3A/B/C restored the optimized X2 comparator and qualified bounded native regions. UX-11A–D native diagnostics/source-aware launch closed `683ac065`; P3D interrupted shutdown was diagnostic only. | [UX-9B](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md), [UX-P](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md), [OA-4B](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md), [OA-7D and recovery](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), [UX-11D recovery](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md), [supported HTTP routes](../../docs/OPENAI.md). |
| 28–30 Nov | Provider discovery and source-bound reload. PS-F1 shared `Service`/`Client` around `Runtime`, original operation/receipt owners; F2 typed serial authoring/recipes, scoped replay, CPU region/checkpoint inspection; F3 live CPU host-text registration, retained serial readers, guarded durable activation. No general GPU live-add. M1/M2 projected original operations via rmcp/private HTTP and authenticated Unix attachment/SSE. `196f5e05` recovered exact live transfer controls, separate grants and acknowledged pause/resume/cancel; no mutation replay. | [PS foundations and MCP](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md), [30 Nov recovery](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md), [original history and open-work companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md). |
| 30 Nov–3 Dec | Serialized attach-or-embed TUI/Web; host source/discovery/profiles and foreground runs; Pi text discovery, operational logs and explicit listener binds. Native SDK Linux discovery replaced CLI re-exec. Portable packaging/admission; `364fb3d0`/`7318982e` introduced Darwin primitives and exact native entry spelling on owner-private APFS (reject Unicode/case aliases). At *that* checkpoint Mac artifacts were built, not yet natively qualified. | [3 Dec desktop handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md), [exact 46-commit continuation](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md). Its desktop-first prompt is now historical. |
| 3–6 Dec | Native desktop/installer qualification, optional CUDA providers and original populated-state corrections, Linux-first delivery order, X2 ROCm 0.8B campaign, original 2B prefill rejection and selected cached decode. No push of these Linux decode commits. | [7 Dec staggered-K/V handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md) §§4–6 and the [exact 109-commit bridge](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md#appendix-a-exact-continuation-after-the-3-dec-source). |

**Coverage check.** Count reachable commits at the implementation boundary, not unique dates or headings. All intervals after the first exclude their left endpoint. Earlier handoffs often embed old tables verbatim; do not sum the overlaps.

| Ordinals | Inclusive last commit | Materialized record |
|---:|---|---|
| 1–939 | `05c54e5d` | [OA-7D handoff](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), Appendix C, from root `be95424837deb7919adf34503db71d27d3ad3adb`. |
| 940–961 | `683ac065` | [30 Nov companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md), Appendix B **Earlier bridge** (22). |
| 962–1000; 1001 | `b262daba`; `f9368ec1` | [29 Nov handoff](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md), Appendix B: 39 entries and the separately recorded MCP recovery. |
| 1002–1022; 1023 | `e98a6637`; `196f5e05` | [30 Nov companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md), Appendix B: first 21 plus **Recovered transfer continuation**. |
| 1024–1069 | `7318982e` | [3 Dec companion](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md), §B. This was its **source** cutoff; `4d555d94` was the subsequent docs commit. |
| 1070–1178 | `6cab5d4e` | [6 Dec handoff Appendix A](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md#appendix-a-exact-continuation-after-the-3-dec-source), including `4d555d94`. |
| 1179–1189 | `0bb9a5a7` | [7 Dec companion Appendix A](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md#a-exact-eleven-commit-continuation). |
| 1190–1202 | `06516294` | [8 Dec companion, exact continuation](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md#a-exact-thirteen-commit-continuation); includes documentation at 926fabef and all twelve selected implementation commits. |

Use `git show <sha>` for the actual patch, message and tests, `git log --follow -- <path>` to trace a rename, and `git show <sha>:<path>` to read the plan as of that decision. This recovers committed steps; uncommitted experiments are represented by their recorded decisions and qualification scope, not invented Git IDs.

Reachable counts at the interval ends were rechecked at the 8 Dec recovery; see the companion. The prior handoffs retain the earlier ancestry/ledger verification. The five original historical Git blobs listed there remain readable. This is coverage of the reachable history via its exact ledgers, not a claim that every lost early transcript was recovered.

## 4. Product, desktop, CUDA and Vulkan — independent lanes

### Product, release and CI

- **The product is not waiting on desktop transport.** Native macOS hosts and Windows SID-scoped local pipes, daemon/MCP and attached UIs run under the original service. Host-side model/listener controls, Discover/source editing, fixed-host preview and consented acquisition, active transfer controls, exact run handles, one-shot profile runs and metadata-only inspection landed. A partial download is not a live transfer; acquire is not load; profile execution is not activation. UI detach must not kill a foreign service. The public inference listener is distinct from Web control and MCP. [Service API](../plans/programmable-service/API_AND_PROTOCOLS.md) · [product checklist](../plans/programmable-service/TODO.md) · [CLI guide](../../docs/CLI.md).
- **Packaging.** Ten binary assets: GNU, static CPU musl, dynamic musl-Vulkan, Windows and macOS, each x86-64/ARM64. GNU is the Linux installer default. X2 served actual 0.8B GGUF over x86-64 musl/RADV (`Hello` → `,`, 1+1); ARM64 Alpine is software Vulkan smoke. Device-less musl clients also ran through attached GNU CUDA/ROCm services; that is not native musl CUDA/HIP. Windows x64 keeps CUDA/HIP/Vulkan; Windows ARM64 excludes HIP and embeds its unwinder. Direct Metal and desktop GPU inference parity are not claimed. [Asset builders](../../nix/release.nix) · [workflow](../../.github/workflows/build-binaries.yml) · [platform outcomes](../plans/platform-and-release/TODO.md).
- **From platform fixes to a real green.** `b9e253c0` bound checksum to selected asset. Linux/Nix/desktop fixes preserved pipeline YAML, strict host availability, independent suites, one-shot socket closure, exact Darwin source links/APFS allocation, and executable/install postconditions. Run [47315759940](https://github.com/abird-ai/zerogravity/actions/runs/47315759940) passed, including both native Macs; the Windows artifacts there were the earlier profile. `950aa75d` guarded draft name/identity/DACL/readback; `84cc09f2` selected the actual Windows products. Run [47356535243](https://github.com/abird-ai/zerogravity/actions/runs/47356535243) passed ARM64 but failed x64 `fs::rename(replacement, draft)` with `ERROR_SHARING_VIOLATION` and skipped its installer. The held parent requested `DELETE`; the rename's parent open did not share delete. `f6e7b1a0` kept a read/traverse pin during editing, then reopened the exact identity for cleanup. No relaxed ACL, recursive deletion or retry loop.
- **Last recorded hosted evidence:** [47483753577](https://github.com/abird-ai/zerogravity/actions/runs/47483753577) at `f6e7b1a0`: 23 jobs passed, only tag publication skipped. Downloaded x64 and ARM64 products each passed checksum, architecture, startup, all **14 NTFS CLI cases** and actual PowerShell installation. Intel/ARM Macs passed APFS import/refusal, publication, daemon/MCP shutdown and POSIX install. `6fc51cd2` recorded the result; `6bd6777f` changed delivery priority. **No release published; no hosted-green claim at `6cab5d4e`.** The later Linux workspace gate is not a substitute for native artifact CI.

### CUDA and Vulkan: results not to rediscover or overstate

- **Optional CUDA providers (SM86):** explicit FA2 v3 prefill preserved score status and BF16 denominator/NaN semantics; 581,632 operator words matched, TTFT did not win both orders. FlashInfer SIMT differed on 283/2,048 words; explicit MMA v3 matched 38,912/38,912 and full logits/all 42 state domains at frontiers 47–50, but delivered ITL was 22.15 vs 19.86 ms built-in. Keep qualified opt-ins, no automatic selector, no mandatory startup link. [Platform qualifications](../plans/platform-and-release/TODO.md).
- **Built-in CUDA:** setting shared memory once removed 427 driver calls per decode, not a demonstrated service gain. Reusing GDN schedules and later aligned singleton K64 improved original 0.8B C1; an earlier neutral K64 screen and losing submission-batch experiment are preserved (batch stays 32). Fixed missed packed chunks, RMS order, coefficient packing, interleaved two-row histories and the issued cache slot. The separate readback failure on mixed waves was cumulative compilation, not the same GDN bug: `8d2a0f0f` stopped keying identical code on runtime buffer extents; extents remain validated at launch. Loaded modules 325→99, image bytes 127.96→22.50 MiB, 528/528 exact responses under unchanged limits. Device root zeroing improved CUDA first-token latency; it did **not** thereby qualify the later HIP root-fill selector. Partition-scoped uploads, aligned K64/warp prefill and per-lane schedule reuse landed. [CUDA performance and failures](CURRENT_BASELINE.md#3-dec--l5-cuda-original-qwen35-08b-c1).
- **Actual workload scopes:** `22c98e81` qualified 32-row warp loads; `42216bc3` compared each fused head against singleton (0.8B C2/C4, 2B C8, 12-byte feedback). Mixed 2B C8 native/vLLM **217.69/316.73 tok/s**, TTFT 88.50/81.42 ms, ITL 28.90/17.00 ms; 80 timed + 32 warm requests per provider exact. Earlier mixed comparisons with different tokens are not equal-output results. Separate long prefill at 1,022+3 gave 0.8B TTFT 298.64/82.10 ms. `558f399d` followed actual 1,022-token priors; at frontiers 1022/1023/1024 IDs 580/324/264, full 248,320 logits and all 42 domains finite. Comparison to HF CPU is **cross-profile**; long-context capacity/replay is not independent numerical parity. [0.8B populated prefill](CURRENT_BASELINE.md#4-dec--l5-cuda-1022-token-prefill-at-c1) · [numerics owner](../plans/numerics-and-context/TODO.md).
- **27B CUDA:** `21417489` fixed Conv3 history `[channel, frame]` gather/scatter. Both history shifts bit-exact across 48 conv layers. HF-CPU all-state NMSE at 47/48/49 went `0.566129/0.566803/0.566209` → `0.000286/0.000281/0.000272`. A separate independent HF-CUDA eager trace (`9a9b4ccf`, Transformers 5.20.2/Torch 2.14.0+cu130, revision `1d4bf0f2`) streamed 851 authenticated parameters; 248,320 logits and 112 domains per frontier. Native and HF chose 343/288/830. Against HF-CUDA, logit NMSE `0.000160199/0.000135733/0.000136982`, state NMSE `0.000583498/0.000576848/0.000549270`, max absolute state difference 7.5. First input RMS 240,640 words exact; grouped B/A 4,512 exact under the specified reduction, default `F.linear` differed on 1,188; first prefill Conv3 differed on 6,373/30,720. **Neither HF CPU nor ordinary HF CUDA is the `CudaSm86Bf16ReferenceV1` oracle.** Do not infer a tolerance from these errors. The same-contract grouped QKV and recurrence reference remains open. Archives/commands in [model execution, “Next continuation — no live campaign”](../plans/model-execution/TODO.md#next-continuation--no-live-campaign).
- **Keep ROCm 27B and Vulkan separate:** the earlier genuine 75 GiB X2 27B 47+3 native/vLLM C1 was 2.25575/3.82090, C8 5.8652/13.51425 tok/s. No 27B uplift follows from this 2B decode unit. Vulkan has bounded operators, resident backing and the real one-token musl/RADV run, not learned full-model numerical or performance parity. Use an appropriate native Vulkan baseline, not a fictitious vLLM Vulkan provider.

**8 Dec delta:** all implementation commits after 0bb9a5a7 concern the
ROCm small-model performance lane and its common primitives. No new
CUDA 27B correctness acceptance, desktop physical GPU qualification,
hosted CI result, release publication or deployment was recorded. The
last recorded verified remote push is still 9ff56b97. Linux workspace
gates do not certify new hosted desktop artifacts.

## 5. Earlier ROCm work and recovered pending staggered K/V

The complete 5–6 Dec chronology and original benchmark live in
[6 Dec §§5–6](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md),
and the full eleven-commit 6–7 Dec continuation in
[7 Dec §§5–8](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md).
The [old companion](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)
contains each commit, touched path and decision. These are integral
history, not new instructions. Preserve their rejected alternatives
and scope, especially:

- Prior P3A/B/C and 0.8B/2B prefill, private-state transport, source-exact
  GDN/RMS, ragged decode; original 988 actual D8 to 736 on 6cab5d4e.
  Shared 2B prefill initially lost despite fewer commands; original
  root-clear, two-pass RMS and bounded Gram alternatives were not
  selected in that specific integration. Later exact multi-member
  consumers below are distinct measured selections.
- b79cd052 row-merged arithmetic: correct on screened 2B shape but
  18,410/258,048 differences on relocated 0.8B second matrix due to
  staggered stock traversal. Not a selected universal row merge.
  f5bd5d0c paired placement validated but neutral service; interrupted
  profiler and stale retirement assertion not a clean census.
- da1443da retained exact full-K packed primitive, fixed understanding
  of the reusable compiler reservation (8 GiB plus original 2 GiB
  context); adee59eb integrated exact full-K, selection initially closed.
  9ff56b97 authenticated the actual stock provider closure and selected
  676 D8. Stock provider/version equality alone is insufficient.
- 8f5daa08 gate/up + SiLU fusion retained dormant: exact, 676→628
  executions, ~0.50% delivered gain, not enough to choose.
  d87d9aee expanded full-K (610 D8); 88962411 selected vectorized head
  (609 D8, 12 stock calls). 5ce51324 rejected initial two-launch rotary
  and per-head recurrent replacement due to service/occupancy losses;
  reusable exact kernels retained. Subsequent grouped variants differ.
- 0bb9a5a7 proved independent cyclic K/V pair arithmetic but did not
  physically qualify the enabled route due to host cold-fit refusal.
  926fabef recorded that state. **ce83ffdb closed it** with actual
  cross-binary state, normal/tight finite SDK, all 13 gates. Do not
  repeat the old blocked campaign or leave the selector disabled.
  Normal 609→591 actual D8, 187 logical weights / 181 actual launches,
  zero stock decode calls. Tight fallback then retained 736/187 stock;
  later tight successes do not imply identical normal selection.

## 6. Every subsequent implementation decision (926fabef → 06516294)

[Companion A](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md#a-exact-thirteen-commit-continuation)
has every intervening commit and changed paths. The table is an
orientation summary; the linked baseline records actual per-model
timings, adversarial arithmetic, control/candidate scope and limitations.
C8 = offered concurrency; D8 = actual full eight-row decode flight;
P8 = actual complete eight-prompt prefill frame. 47+16 means 47 input
tokens and 16 generated tokens/request. TTFT/ITL p95 are per-wave
then median across timed waves. Planner counts, vendor calls and actual
GPU records are different measures. Never form a single longitudinal
throughput A/B from different control sessions.

| Commit / baseline | Accepted change, reason, rejected alternatives |
|---|---|
| 926fabef | [7 Dec takeover](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md). Documentation; preserve historical 609 selected / 591 predicted distinction. |
| ce83ffdb | [Staggered K/V](CURRENT_BASELINE.md#7-dec--x2-rocm-select-qualified-staggered-kv): actual qualified 591, zero stock weight calls; 360 exact earlier service requests, 2B C8 +0.84%, C1 median +1.31%. Real host-fit and fallback preserved. |
| 0e773b08 | [Cached GDN recurrence](CURRENT_BASELINE.md#7-dec--x2-rocm-native-cached-gdn-recurrence): shared ordered native FP32, key-major private state, eight ordered 16-key subtotals, 32-column LDS tile. D8 operator 58.184→30.069 µs; 18-layer GPU busy ~2.1→0.88 ms. D8 stays591, D2/D4 save18/54 launches; retain register/reread and CubeCL alternatives. First 7.2.3 fallback benchmark discarded. Both original models exact; 360 requests, 2B/0.8B C8 +2.13%/+2.96%. |
| 686720c5 | [Vectorized full-K tiles](CURRENT_BASELINE.md#7-dec--x2-rocm-vectorized-full-k-projection-tiles): 54 authentic matrices, nine K32/64/128 × wave-count variants. Select K64/2 medium, K128/4 head and tiny, preserve K16 accumulations and staggered K/V. Exact 360 requests, state, finite lifecycle, 13 gates; no extra weights, D8 remains591. |
| 56ba9e7c | [Compact prefill and private GDN](CURRENT_BASELINE.md#7-dec--x2-rocm-compact-prefill-regions-and-private-gdn-states): existing compact FFN with original prefill GEMM geometry, one gather/direct private state epilogue, scratch-sized batched sigmoid, selected-row head. P8 2677→2082; busy102.59→94.02 ms; D8 591. Fresh physical vLLM 1334/389; parent overwrote worker API trace and profiled worker required forced shutdown after exact finite output. 680 requests; 2B C8 TTFT149.50→140.08 ms, 0.8B117.63→112.08. Instrumented span regressed; ordinary delivered gains accepted. |
| 0bc30b85 | [Ordered QKV/direct RMS](CURRENT_BASELINE.md#7-dec--x2-rocm-exact-ordered-qkv-and-direct-rms): exact native row arithmetic, original BF16 boundaries, bounded grouped Gram. Direct RMS5.014→1.576 ms, Gram3.866→1.173, QKV4.436→3.703. Native residual RMS3.416→6.690 loses; restore original residual selector and retain reusable alternative. 1040 exact initial +170 refined requests; refined 2B C8 209.03 tok/s, TTFT132.40 ms. P8 2082/D8 591; selected busy87.49 ms. Full initial and affected final gates, later assembled gates cover selection. |
| 3041e585 | [Shared gathers and projection grids](CURRENT_BASELINE.md#7-dec--x2-rocm-shared-gathers-and-independent-projection-grids): authenticated prompt/committed gathers, private member Conv4, adjacent pack reuse, independent vectorized sibling workgroups (not merged weights). P8 2082→1564 (embedding376→1 + ID upload, convolution144→18); D8 591→507 (weight181→121, packs91→73). 680 exact requests; 2B C8 +1/+16 +3.85%/+1.41%; 0.8B C8 +16 +4.16%, small other regressions. CPU scheduler race passed unchanged on retry; remaining gates closed next turn. |
| 081ac730 | [Shared rotary and attention](CURRENT_BASELINE.md#7-dec--x2-rocm-shared-rotary-and-private-member-attention): head-local ordered Q/K, aligned trig and actual ragged positions; original private KV append, bounded score/value tiles. P8 1564→1174 (QK/rotary288→12; append48→6; score/value96→24); D8 507→465. 1000 exact requests, 2B C8 +2.47%/+0.52%. 0.8B +1 combined pooled −1.60% with median TTFT −1.61%; anomalous first profiled P8 weight time retained. All gates and state/lifecycle; prior 3041e585 remainder passed. |
| f93da04d | [Packed RMS/GDN projection edges](CURRENT_BASELINE.md#7-dec--x2-rocm-packed-normalization-and-gated-projection-edges): keep widened SSA result; immediate one-use admitted scratch pack; direct/residual RMS, exact GDN gamma/SiLU gate. Cached cohorts only. D8 465→380 (pack73→6, GDN normalize+gate36→18), P8 unchanged1174. Both kernel-count targets met. 1000 exact requests; sustained 2B/0.8B C8 +0.12%/+0.45%, 0.8B +1 combined −1.42%, no substantial busy-time gain. Full gates, no new backing. |
| a127cef6 | [Non-temporal medium projection operands](CURRENT_BASELINE.md#7-dec--x2-rocm-non-temporal-full-k-projection-operands): 12 variants on55 authentic matrices; streaming K64 medium only (incl paired), retain other compile-time tiling/cache policies dormant; head unchanged. Packed gate/up aggregate7.713/7.545→6.047/6.028 ms. Counts1174/380. 860 exact requests; all adjacent sustained pairs favored candidate, substantial shared-host drift in even unchanged paths prevents causal pooled gain attribution. All gates. |
| 75827004 | [Pitched tied head and fresh comparator](CURRENT_BASELINE.md#7-dec--x2-rocm-matched-optimized-comparator-and-pitched-tied-head): native→vLLM→native stable bracket, 255 exact requests. Screen five nonzero physical pitches and eight full-K variants, exact head bits. Select 128-byte pad + non-temporal K128, 31,784,960 B extra, one authentic tied matrix <1 GiB; 256-byte pad slightly faster but costs twice padding. Explicit placed-row borrow/pitch-aware prompt and committed gathers. First contiguous-view refusal fixed without weakening ownership. 340 exact requests; 2B C1 38.40→42.54, C8 214.92→226.10; 0.8B unchanged layout guard varied. Counts1174/380; head ~5 ms, D8 busy ~24. Final feature-boundary gate closed on next turn. |
| 4ea53319 | [Ordered paired FP32 prefill products](CURRENT_BASELINE.md#7-dec--x2-rocm-ordered-paired-fp32-prefill-products): small tiles share right operand of independent Gram/prior products; core/state same body. K128 stock SU32/SUS256/SUM0 cyclic FMA start (logical output-column macro-tile parity ×64), K64 starts0. Separate FP32 provider closure; bounded 16..256 head pairs,32..256 singles, multiples of16; 384-head not selected. Linear K128 mismatched; corrected exact. P8 1174→1138, FP32 calls180→144 (72 solve-related stock retained), busy10.577→8.770 ms. D8 unchanged380. 340 exact requests, 2B C8 +1 TTFT139→126 ms, C8 +16 232.65. Cold-plan borrow fixed. All final gates now complete (portable-release/tooling passed next turn). |
| 06516294 | [Narrow/short-prefill projections](CURRENT_BASELINE.md#7-dec--x2-rocm-narrow-and-short-prefill-bf16-projections): cooperative LDS screen exact but mostly slower than stock large products, not selected. Reuse existing native vectorized/cyclic body for selected ranges (§7); 15 original matrices, 1650 configurations; exhaustive 2112 stock-selection invocations /151,461,888 packed reference words. Exact 680 requests, both models' state and tight SDK, all13 gates. P8 1138→1066, stock BF16 calls186→138; 24 widened pairs replace48 stock projections +48 widen-columns kernels. D8 stays380; 2B sustained near-flat, 0.8B C1/C8 +8.31%/+5.68%. |

### Most recent ordinary serving baseline

Original BF16, context 1024, 24 GiB, one warm and five timed waves/cell/load;
ABBA on each original model. Exact request outputs and usage/finish.
See the baseline for every control/candidate cell and slow wave.

| Model / cell | Prior control | Current selected | Current median TTFT / delivered ITL |
|---|---:|---:|---:|
| 2B C8 47+1 | 60.997 t/s | 61.122 t/s | 125.858 ms / — |
| 2B C8 47+16 | 232.824 t/s | **233.755 t/s** | 125.161 / 28.477 ms |
| 2B C1 47+16 | 42.581 t/s | **42.545 t/s** | 44.190 / 22.259 ms |
| 0.8B C8 47+1 | 75.372 t/s | 75.967 t/s | 100.090 ms / — |
| 0.8B C8 47+16 | 284.851 t/s | **301.031 t/s** | 99.521 / 22.274 ms |
| 0.8B C1 47+16 | 54.552 t/s | **59.086 t/s** | 28.930 / 16.442 ms |

**Most recent stable cross-engine comparator** was on a127cef6 before
pitched head/FP32/narrow prefill changes (not an A/B of 06516294):

| 2B workload | Native at a127cef6 | Optimized vLLM0.33.0+rocm72 | Native / vLLM TTFT and ITL |
|---|---:|---:|---|
| C8 47+1 | 58.169 | 79.353 t/s | 130.576 / 98.599 ms TTFT |
| C1 47+16 | 38.377 | 49.451 t/s | 46.643 / 37.429 TTFT; 25.020 / 19.584 ITL |
| C8 47+16 | 214.679 | 235.737 t/s | 131.059 / 99.153 TTFT; 31.598 / 30.161 ITL |

The latest native C8 rate is 99.16% of that prior comparator and C1
about 86%, but this is cross-session context only; current 2B C8 first
token still roughly 126 ms versus prior vLLM 99 ms. Fresh matched
comparison remains open. Do not claim vLLM parity across models,
contexts, memory budgets, backends, latency or full serving SLOs.

## 7. Selected route, numerical order and ownership

| Aligned 2B normal path | P8 actual | D8 actual | Notes |
|---|---:|---:|---|
| Original D8 control | — | 988 | Historical |
| 6cab5d4e | — | 736 | Accepted cached path |
| 9ff56b97 | — | 676 | Authenticated full-K |
| d87d9aee / 88962411 | — | 610 / 609 | Expanded weights / head |
| ce83ffdb / 0e773b08 / 686720c5 | — | 591 | Staggered pair, GDN, vector tiles |
| 56ba9e7c / 0bc30b85 | 2082 | 591 | Before compact prefill2677 |
| 3041e585 | 1564 | 507 | Shared grids |
| 081ac730 | 1174 | 465 | Shared attention |
| f93da04d / a127cef6 / 75827004 | 1174 | 380 | Packed edges / bandwidth |
| 4ea53319 | 1138 | 380 | Paired FP32 |
| **06516294** | **1066** | **380** | Latest physical frames |
| Optimized vLLM historical physical | 1334 | 389 | Full first-token workload in two portions; different run |

380 is 61.5% below988, 1066 is about60% below2677. Latest 2B normal
selected trace: P8 stock BF16 still138 launches and ~34.0–34.2 ms;
FP32 chunk products improved; D8 busy ~24 ms and 121 native weight
calls, zero stock decode weights (actual count at earlier selected
route; latest narrow extension does not change D8 selection). Do not
interpret busy sum as wall clock or assume equal counts mean equal time.

**Cold capability / real geometry** (use source as authority):
- Resident BF16 authenticated source, qualified gfx1151 native FP mode
  and actual loaded stock rocBLAS table/code closure. Physical row pad
  generally128 B where admitted. Pitched tied248320×2048 head uses
  non-temporal K128/4 when admitted, otherwise original pitch/route.
  Padding does not change logical row identity; both embedding and
  head share the original owner and placed-row borrow.
- Full-K ordered WMMA K16 reductions, selected K64/2 streaming for
  medium D1..8 decode; cached K128/4 for M16/K1024 or2048 up to512
  activation rows and M512/K1024 up to384. M512/K2048 original stock
  selection uses SU32 cyclic through191, SU0 from192..512; only
  original compatible independent cyclic pair through191, cached
  K64/2 linear at192..384. M6144/K2048 short prefill through64 uses
  existing K64 (cached >8, streaming <=8). Unsupported, unqualified,
  nonresident or insufficient headroom retains stock. Original
  projected M/K/pitch, selected row, BF16 store and sticky status
  remain part of the contract. Do not infer coverage from a shape
  name or use arbitrary new quantization.
- Private GDN state: canonical key-major F32, exact ordered FP32
  recurrence, grouped coefficient transforms, explicit private
  prior/candidate handles. Chunk solve retains actual FP32 operation
  order; four small dense products share LDS/right operands with
  separate FMA sequences. Bounded Gram only on qualified grouped
  chunks. Direct ordered RMS and native QK/rotary preserve each
  original rounding; original residual RMS selected in ordinary
  prefill, packed residual variant selected only for exact cached
  adjacent producer. Existing staged paths remain reference/fallback.
- Cohort: independent original tokens/histories/causal positions,
  no fictitious rows. Packed BF16 scratch reuse is a single-use
  adjacent sealed-plan edge, not persistent activation format.
  Private state ready is not committed; no publication without all
  domains and validated feedback; cancellation/withholding preserves
  prior root. ResourceArbiter and flight retain actual backing and
  completion authority; bounded score/activation/compiler scratch
  and actual host capacity cannot be bypassed. No solver/transport
  substitution merely to reduce launch count.

## 8. Implementation navigation and rejected work

Follow the original owner map, not a new abstraction hierarchy.

| Boundary | Code and tests |
|---|---|
| Native cold selection, admission, compiled inventory | [cold](../../crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs), [layout](../../crates/zerogravity-gpu/src/resident_program/text_execution/layout.rs), [prepared](../../crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs), [provider closure](../../crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs), [rocBLAS](../../crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas.rs), [native](../../crates/zerogravity-gpu/src/hip/native.rs) |
| Original weights and physical ranges | [BF16 projections](../../crates/zerogravity-gpu/src/resident_program/bf16_projection.rs), [compact FFN](../../crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs), [resident matrix](../../crates/zerogravity-gpu/src/resident_leases/resident_matrix.rs), [placed-row view](../../crates/zerogravity-gpu/src/resident_leases/resident_matrix/view.rs), [authenticated window](../../crates/zerogravity-artifacts/src/source_weights/tensor_window.rs) |
| Shared native arithmetic | [raw launch](../../crates/zerogravity-gpu/src/hip/raw.rs), [WMMA](../../crates/zerogravity-gpu/src/hip/wmma.rs), [vectorized](../../crates/zerogravity-gpu/src/hip/wmma_vectorized.hip), [staggered](../../crates/zerogravity-gpu/src/hip/wmma_staggered.hip), [gate/up](../../crates/zerogravity-gpu/src/hip/wmma_gate_up.hip), [ordered arithmetic](../../crates/zerogravity-gpu/src/hip/ordered.hip), [ordered rows](../../crates/zerogravity-gpu/src/hip/ordered_rows.rs), [GDN](../../crates/zerogravity-gpu/src/hip/gdn.rs), [FP32 products](../../crates/zerogravity-gpu/src/hip/small_dense.rs) |
| Text execution and private-state lowering | [cohort](../../crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs), [cohort projections](../../crates/zerogravity-gpu/src/resident_program/text_execution/cohort/projections.rs), [member attention](../../crates/zerogravity-gpu/src/resident_program/text_execution/cohort/attention.rs), [execute](../../crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs), [math](../../crates/zerogravity-gpu/src/resident_program/text_execution/math.rs), [GDN chunk](../../crates/zerogravity-gpu/src/source_gdn/chunk/execution.rs), [attention member kernels](../../crates/zerogravity-gpu/src/source_attention/rows/member_kernels.rs) |
| Actor / completion / runtime | [vendor HIP server](../../crates/zerogravity-gpu/vendor/cubecl-hip/src/compute/server.rs), [CubeCL client](../../crates/zerogravity-gpu/vendor/cubecl-runtime/src/client.rs), [resident leases](../../crates/zerogravity-gpu/src/resident_leases.rs), [resident text](../../crates/zerogravity-gpu/src/resident_inference/resident_text.rs), [engine worker](../../crates/zerogravity-engine/src/router/worker.rs), [Qwen plan](../../crates/zerogravity-model-qwen35/src/plan/) |
| Exact regression, state and finite public path | [WMMA physical](../../crates/zerogravity-gpu/src/hip/wmma/tests.rs), [RMS regions](../../crates/zerogravity-gpu/src/source_rms/region.rs), [GDN head](../../crates/zerogravity-gpu/src/source_gdn/recurrent/head/tests.rs), [real-state witnesses](../../crates/zerogravity/src/builtins/text/qwen_source/load/ragged_decode_tests.rs), [HIP SDK](../../crates/zerogravity/tests/qwen_hip_sdk.rs), [population](../../crates/zerogravity/tests/support/qwen_hip_population.rs), [budget](../../crates/zerogravity/tests/support/qwen_source_budget.rs), [serve benchmark](../../tools/serve-bench.py) |

**Not selected / not proven:** read the linked baseline entries and
[older full decision trail](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md#6-complete-67-dec-rocm-weightregion-continuation).
Do not generalize merged rows or replace cyclic reductions with linear;
reject the tested large cooperative LDS prefill tiles (exact but
mostly slower), prior losing gate/up full-K activation fusion,
regressive native wide residual RMS, earlier per-head GDN/register
variants, prior root clear/initial shared prefill tests, and the tested
two-output-tile/inactive-row-load alternatives as defaults. Some
primitives later acquire a different profitable consumer (grouped
Gram, grouped QK/rotary, private state gather and packed RMS); do not
equate an old rejection with a blanket ban. Keep clean reusable
primitives dormant; do not keep temporary model-specific harnesses
as production dependencies. Current cooperative tile source and
screen remain run-local `tmp/zg-prefill-projection` on L5; results are
durably in the baseline, source can be reconstructed from the reusable
tiles/record if scratch is reclaimed. No new evidence-management
machinery, artificial fixture grid or arbitrary package pin.

## 9. Next bounded implementation unit — actual submission latency

**Do not redo 06516294 or its completed gate.** After read-only
orientation and user direction, start at the *current* actor/flight
submission path, preserving current selections and all backend
boundaries. Large BF16 prefill weight GEMMs are ~34 ms, and latest
P8 execution span ~125 ms vs ~81 ms summed busy; the gap is not
automatically all host overhead (scheduling, driver operations,
transfers, dependencies, profiler effects can contribute). D8 is
~24 ms busy vs ~28–29 ms delivered ITL; C1 remains behind the prior
vLLM rate. Need a trace-based causal diagnosis, not a count-only win.

1. Inspect the retained X2 kernel, HIP API and memory-copy traces
   for the current finite SDK, then current vendor HIP actor/server
   and CubeCL submission/client paths, [resource/command contract](ASYNC_RESOURCE_COMMAND_IR.md)
   and [state contract](STATE_CACHE_AND_TRANSACTIONS.md).
   Identify the largest repeated per-command metadata upload,
   solve/rocBLAS synchronization, queue/actor/stream wait or submission
   gap. Distinguish actual dependencies from redundant host waits.
   Use existing physical ownership and stream semantics, not
   unchecked async launch or a parallel scheduler.
2. Choose one coherent high-value change: e.g. reusable metadata
   binding within an already admitted flight, or eliminating a
   proven unnecessary synchronization without loosening completion.
   Reuse Rust abstractions with static/borrowed data and no hot-path
   speculative allocator/cross-stream owner. If evidence instead
   points to large stock BF16 prefill compute, target one exact-order
   geometry/region with a meaningful device/serving win. Reuse
   current shared tiles, preserve physical pitches, original SS/GSU/
   stagger and exact rounding. No duplicate backing or silent fallback
   after unknown work.
3. Screen the strongest candidate with a focused operator or submission
   differential, then real original 2B/0.8B full-state, full vocabulary,
   withheld/replay, aligned and ragged paths, normal/tight SDK and
   finite trace; reuse accepted unchanged evidence. Compare C1 and C8
   47+1/16 under matched control/candidate, retaining slow waves.
   Verify actual selection, retirement, observed capacity, errors and
   clean shutdown. Keep test overhead proportional; do not manufacture
   new fixture matrices for every helper.
4. Measure delivered gains; if a variant loses or is inconclusive,
   retain reusable safe primitive unselected or discard temporary
   integration. For meaningful improvement refresh the stable
   native/optimized-vLLM/native comparator (or counterbalanced
   equivalent) with same model, prompt, offered cells and budget.
   Separate per-kernel device time, trace span, actual execution count,
   provider commit latency and HTTP delivery. Do not benchmark while
   unrelated work contends or reclaim other owners.
5. Run the assembled relevant and complete workspace gates, record
   results in owner TODO and CURRENT_BASELINE, sign a coherent commit,
   sync X2 via bundle, verify no owned jobs and return. About 30 min
   per implementation turn; if blocked, preserve actual work and scope
   instead of silently accepting or repeatedly extending gates.

**Independent lane order:** Linux ROCm → CUDA → Vulkan. CUDA27B
independent same-contract reference work (not an NMSE tolerance)
and large-context/HIP27B remain separate. Keep desktop build/native
smoke maintenance green without reopening desktop-first migration.
Row merge independent. Do not broaden authorization, add weights,
publish or deploy from a historical prompt.

## 10. Every pending lane and its owner

The following is a routing guide, not an exhaustive rewording of thousands of lines of test results. **The linked plans are part of this handoff**: they preserve individual open items, accepted steps, scope, decisions and counterexamples. Read the *whole owning file*, not just `## Uncommitted`: the latest ROCm decisions are in the current continuation, and older historical sections can still say “next” or “blocked.” The 5 Dec delivery order supersedes earlier desktop-first priorities and stale claims that the X2 vLLM environment is unavailable.

| Queue at the source boundary | Owning plan(s) | What remains; what not to repeat |
|---|---|---|
| Active P1 `[ ]` | [programmable-service](../plans/programmable-service/TODO.md) · [phases](../plans/programmable-service/IMPLEMENTATION_PHASES.md) · [composition and adaptive execution](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md) | F1/F2/F3 accepted on bounded surfaces. PS-M: client-local artifacts/import, broader overrides/notifications and deployment-specific OAuth/TLS, not basic TUI attach. PS-C: typed fan-out/join and useful authored models; K: real multi-op substitution; E: bounded trials/lineage then guarded prepared policies; S: task/RNG/input/output frontiers and actual stop/restore/resume; X: isolated extensions with parent-authoritative resource accounting/retirement. No mutation replay, second service or blanket GPU live-add. |
| Active P1 `[ ]` | [serving-and-speculation](../plans/serving-and-speculation/TODO.md) · [OpenAI plan](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md) · [campaign](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md) | Direct paged append/attention, independent queue/session/step admission, fairness/progress and feasible C1/4/8/16/32/64 offered-load campaign; authenticated speculative verification/rollback. Offered 64 is not 64 fused rows. Trained MiniLM, broader speech/synthesis, image generation/edits and non-text Realtime still require genuine capability/quality. |
| Active P1 `[~]` | [numerics-and-context](../plans/numerics-and-context/TODO.md) · [correctness-first plan](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md) | Independent populated full-vocab/all-domain references, exact additional 2B CUDA SM80 input image and declared-contract large CUDA checks. Preserve already qualified small cells. Finite state, correct tokens, replay, cross-profile NMSE, independent oracle and production SLO each answer different questions. |
| Active P1 `[~]` | [memory-and-streaming](../plans/memory-and-streaming/TODO.md) · [elastic context/residency](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md) | Dynamic growth/rollback/trim, unique physical credit and fair progress, direct page consumers/actual IO, bounded RAM/SSD tiers and safe live parking. CUDA small-model public 4/8/16K, bounded 0.8B/2B 32K (including 32,766 prompt tokens for paged 2B) are real; neither an independent 32K state oracle nor generic async spill/restore follows. |
| Active P1 `[~]` | [cpu-gpu-optimization](../plans/cpu-gpu-optimization/TODO.md) · [backend parity and performance](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md) | Correctness then whole-request comparisons, not microbenchmark wins. X2 actual first-token and singleton latency: actor submission gaps, solve synchronization and large stock prefill GEMMs (§9). Staggered-pair and selected cached GDN work are complete. CUDA: gate/up and vocab head occupy 4.64/3.49 ms of the mixed 2B B8 step; target that real workload independently. Vulkan: original source/model state and competitive native performance. Compiled MIGraphX, TensorRT, IREE and ORT are later, optional, separately qualified. |
| Active P1 `[~]` | [pipeline-composition](../plans/pipeline-composition/TODO.md) · [shared execution architecture](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md) | Beyond serial text: richer task DAGs, authenticated mixed-backend/multi-source HF, region substitution/provenance, real resident cross-stage values and interop. Do not infer general foreign storage/streams, automatic UMA or provider restore. |
| Active P1 `[~]` | [cli-device-routing](../plans/cli-device-routing/TODO.md) · [UX/lifecycle spec](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md) | Broader catalogue/CRUD, explainable source/route selection, genuine local layer spill, explicit qualified peer/NPU roles, optional deeper observations. Keep model choice distinct from placement/fallback; no ordinary CPU fallback for original Qwen Safetensors by assumption. |
| Active P2 `[~]` | [model-execution](../plans/model-execution/TODO.md) · [archive of completed HIP work](../archive/2026-q4/plans/populated-hip-serving/TODO.md) | Continue the selected 0.8B/2B ROCm performance route (§9), independent CUDA 27B correctness and missing populated 27B HIP contexts; extend actual model/source/context/codec breadth. Add models within an established family by composing validated, source-derived primitives; deeper qualification for new math, changed numerical/physical paths or concrete failures. Gemma breadth later, not implied by parser or tiny fixtures. |
| Active P2 `[~]` | [model-acquisition](../plans/model-acquisition/TODO.md) · [source acquisition spec](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md) | Release-asset/recursive component discovery, verified sidecars/bundles, broader cloud/OCI/ModelScope, native Xet and safe reclamation/filesystems. Discovery ≠ payload consent ≠ loadability. DeepSeek V4.1 Flash and GLM5.3 Flash are metadata-only holds. |
| Active `[~]`, no P-level | [platform-and-release](../plans/platform-and-release/TODO.md) · [release gates](../plans/RELEASE_ACCEPTANCE_GATES.md) | Maintain ten clean products, native CI and installers. Windows local HF import, by-name alias/exchange and reclamation, full ConPTY and desktop physical GPU breadth remain deferred. Release signing/authenticity, licensing/NOTICE/SBOM, final link/feature isolation and NixOS service/secret lifecycle have separate gates. No release implied by hosted green. |
| Icebox `[ ]` | [multimodal](../plans/multimodal/TODO.md) | MM-01–24 and real ASR/diarization/TTS, images/video, clocks/ACK, rollback, backpressure and quality. Bounded learned audio/translation does not activate all modalities. |
| Icebox `[ ]` | [distributed-execution](../plans/distributed-execution/TODO.md) | Actual authenticated peers, partition algebra, compute/weight/state/cache placement, transfer resources, all-or-none admission and failure fencing. SSH access to a test host is not distributed inference. |
| Closed `[x]` | [fabric-vnext-transition](../plans/fabric-vnext-transition/TODO.md) · [post-transition roadmap](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md) | Bounded S/F and Q0/Q1/Q2 accepted; E01–E10 expansion not a reason to restart migration. Other historical closed queue entries (no present directories): `accepted-baseline` (`6d74f76`) and `handoff-cleanup` (`bfe672c`) are **queue labels, not resolvable commits in this graph**; `historical-records` (`9239719`) is reachable. |
| Unqueued, explicit hold | [fabric-vnext](../plans/fabric-vnext/TODO.md) · [decisions](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md) | Retained original design and resynchronization hold, **not** a live request to resync or implement. |
| Unqueued specifications | [cli-ux](../plans/cli-ux/) · [qwen-parity](../plans/qwen-parity/) | UX interaction/live-performance specs have owners above. The [API](../plans/qwen-parity/API_ROUTE_FRONTIER.csv) and [CLI](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv) frontiers are inventories, not implemented compatibility. Neither directory has a standalone TODO. |

All ten Active rows name `@pvl`; two Icebox, one closed plan directory and three unqueued directories make 16. For a literal work-item audit at this checkpoint (including qualifications outside `## Uncommitted`), use `git grep -nE '^[[:space:]]*[-*] \[[ ~!]\]' 06516294 -- .agents/plans/`. Read adjacent text and newer closeouts before calling a marker live. For all design/spec paths including non-Markdown inventories, use `git ls-tree -r --name-only 06516294 -- .agents/docs .agents/plans .agents/prior-art .agents/research docs`. Neither command requires a device or chat credentials.

**Source map beyond HIP.** [Core](../../crates/zerogravity-core/src/) owns shared semantic, resource, state and event contracts; [artifacts](../../crates/zerogravity-artifacts/src/) owns immutable source/cache transactions; [engine](../../crates/zerogravity-engine/src/) owns workers/scheduling/model instances. [Qwen](../../crates/zerogravity-model-qwen35/), [Gemma](../../crates/zerogravity-model-gemma4/) and [BERT](../../crates/zerogravity-model-bert/) own family semantics; [CPU](../../crates/zerogravity-cpu/) and [GPU](../../crates/zerogravity-gpu/) own backend implementations, not new model engines. [Platform](../../crates/zerogravity-platform/), [Service](../../crates/zerogravity/src/service.rs), [Client/ControlClient](../../crates/zerogravity/src/client/), [serving](../../crates/zerogravity-serving/) and [CLI](../../crates/zerogravity-cli/) are the starting points for discovery, hosting, transport, HTTP and presentation. Consult [terminology](TERMINOLOGY.md), [product/extension design](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md) and [security](SECURITY_AND_RELIABILITY.md) before moving responsibilities. Product changes must exercise the actual packaged or attached path; a crate build cannot establish native installer/transport behavior.

## 11. Execution environment and closeout

**Authority:** dotlink---l5 only for source authorship at
/home/pvl/spaces/abird/src/zerogravity. X2 AMD/ROCm execution/testing only;
A1 execution/testing only when relevant. No local held Renoir/gfx90c
launch, no durable side checkout. Single main, preserve other work and
root README. Roughly 30-minute coherent signed checkpoint, simple reusable
Rust, natural zero-cost abstraction, targeted hot performance, focused
meaningful checks; no over-granular evidence/receipts, repeated gates for
each helper or unneeded fixture expansion. Batch changes, run full gate
on accepted assembly, reuse valid evidence. Supervise and join owned jobs
before ending turn. No new authorization inferred for push, deployment,
tags, new weights, trust/privilege changes or destructive operations.

**Historical test environment:** X2 Radeon 8060S gfx1151, PCI
0000:c6:00.0, 1002:1586, original physical observation 96 GiB (not
available host RAM). Original BF16 snapshots already cached:
2B 88606494611dfa37253320ef82c88ca6ae6f665ac873fec28859fafd216dbf52
(rev 15852e8c16360a2fea060d615a32b45270f8a8fc);
0.8B d7c7bf56e176bd70a8190acb9873cc719e65b6b306181039f2896d6f9387b36c
(rev 2fc06364715b967f1860aea9cf38778875588b17).
XDG absolute bases under abird/zerogravity; historical X2 model cache
/home/pvl/.cache/abird/zerogravity/models. Preserve authenticated manifests,
tokenizer/config/weight windows, original math. No silent quantization;
Q8/F16 preferred downstream when requested, not substitute for BF16 test.

**Normal dependency workflow:** Nix realizes declared inputs from
trusted caches and hash-verified fetchers before private execution.
Do not default Nix offline or add arbitrary pins. Earlier missing
async-stream/http-body-util Cargo caches and direct fetch certificate
failure resolved by declared deps.cargoVendorDir realization; unrooted
vendor closure later GC'd, fixed with temporary --out-link and writable
copied Cargo config. No TLS bypass or lock repin. Build dependencies
are authorized per AGENTS.md; model acquisitions separate. Previous
Nix store/loader paths are evidence, not a permanent restriction.
HIP_DEVICE_LIB_PATH must point at amdgcn/bitcode, not package root.

Authorized assembled gate, use current Nix shell:

    export CARGO_BUILD_JOBS=8 RAYON_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
    nix --extra-experimental-features 'nix-command flakes' develop --no-write-lock-file .#default -c bash -c       'bwrap --unshare-net --bind / / --dev-bind /dev /dev --         python3 -B scripts/native-gpu.py --require-private-network -- bash scripts/check.sh'

The connector's outer network can be shared; use explicit private netns.
Never bypass --require-private-network. 13 phases: source, GPU, CPU,
SDK, cache, references, cpu-product, serving, native-protocol, native-ui,
acquisition, portable-release, tooling. Use implemented --phase selector
for deadline recovery; no granular approval workflow. Real state and
physical lifetime evidence are separate from compilation/gate.
Test entrypoints [scripts/check.sh](../../scripts/check.sh),
[native-gpu.py](../../scripts/native-gpu.py),
[GPU feature boundaries](../../scripts/check-gpu-feature-boundaries.sh).
Historical optimized matched build: release, LTO off, 16 codegen units.
Use same locked features/settings both arms. For actual physical tests
select ignored test with --ignored --nocapture; verify real execution,
no zero-test pass. Typical tests:
cargo test --locked --offline --release -p zerogravity-gpu --features hip-source --lib
and cargo test --locked --offline --release -p zerogravity --features
qwen35-hip,serve,acquisition --lib; --test qwen_hip_sdk for finite SDK.
Read exact current fixture env and names before running. State fixture
ZG_QWEN_CACHE_ROOT / ZG_QWEN_SOURCE_SNAPSHOT; SDK
ZG_QWEN_HIP_SDK_MODEL=2b or 08, ZG_QWEN_HIP_BENCH_CLIENTS=8,
ZG_QWEN_HIP_COHORT_WIDTH=8, ZG_QWEN_HIP_NATIVE_GEMM=1,
ZG_QWEN_HIP_TOTAL_DEVICE_BYTES=25769803776 (24 GiB) or 11292114944
(10769 MiB tight). Reverify current device/owner/capacity. Prior HTTP
profiler intercept of SIGTERM prevented join; finite SDK traces joined.
Do not treat a partial trace as complete.

Ordinary public ABBA: private loopback, source digest, --backend rocm
--numerical native --cohort-width 8 --device-mib 24576 --workers 1
--active-per-worker 8 --max-context 1024 --max-output 16 --offline
--enable-per-request-metrics. Same original prompt/IDs/usage, no prefix
reuse. C1/C8 offered, one warm/five timed waves per width/load, A1/B1/B2/A2.
For 47+16 alone C8 1280 outputs/arm and C1 160; two models 360 timed requests. Adding C8 47+1 gives 680 timed requests in the four-load-per-model ABBA; a single matched pair per model gives 340. These are workload denominators, not new fixture requirements.
Pooled output/all offered seconds; median wave p95 TTFT and eligible
delivered/native-commit ITL; separately median-wave tok/s. Keep all
slow/split waves, don't equate offered C8 and actual D8, kernel/event,
planner and service timing. Current recorded optimized comparator vLLM 0.33.0+rocm72 (fresh bracket on a127cef6; §6). The original comparator is historical;
[6 Dec §6](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md#6-latest-checkpoint-how-to-interpret-and-reproduce-the-comparison)
holds exact IDs, schedule, context, denominators and frame conventions.
Join servers/actors, inspect actual semantics per case, resource retirement,
idle, empty KFD and settled driver memory before next arm.

**Publishing:** last push published 31 pending commits through 9ff56b97.
HTTPS TLS used existing CA bundle; stale GH helper lacked sandbox login.
Existing SSH agent with GitHub host keys obtained over verified HTTPS
enabled one-shot push without persistent trust/config changes. Do not
reuse prior approval; future authorized push checks clean main, remote
ancestor and exact remote SHA, no force. No release or push in this
handoff. Commits signed with git commit -S and exact owned paths, inspect
staged stat. The recovered implementation 06516294 carries a signature; L5 reports
%G? U (principal/trust not established), X2 lacks a configured
allowed-signers file. Do not change trust to force a green marker.
Read tracked results/source/plan; older private archive paths and
transient scratch may be missing. This recovery re-read existing actual
results, not a new model or physical test campaign.

## 12. Recovered evidence, history and handoff maintenance

The prior implementation already completed. Revalidation during this
handoff compared the retained actual trace frames, state digest witnesses,
serving wave counts/retirement and both SDK logs; read the completed
L5 gate phases and reviewed the signed commit's actual source delta.
No repeat build or GPU launch was needed. The shell's plain X2 python3
was unavailable for the first read-only trace parse; using its existing
Nix Python resolved it. No source defect follows.

Useful run-local locations (not new dependencies or required durable
receipts): L5 `target/prefill-projection-gate.log`,
`target/prefill-dense-close-gate.log`, `tmp/zg-prefill-projection`
(screen sources). X2 `target/prefill-projection-selected-trace`
(kernel/API/copy CSV, serving/physical logs, order trace and screen);
`tmp/zg-prefill-projection` state/tight logs; preceding
`tmp/zg-prefill-dense/state-{2b,08}.log`. Earlier trace directories
`target/{packed-edges,wmma-bandwidth,head-bandwidth,prefill-dense}-selected-trace`
and `target/prefill-vllm-trace` preserve earlier observations where
still present. Prefer current source and the baseline; do not require
a transient path to exist to continue.

The [companion](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
links all exact historical ledger intervals and lists every tracked
design/plan/research/public doc at the source cutoff, plus the current
owning plan index. Historical missing reports remain explicitly
unrecovered (§3), not an invented completeness claim. The live
[plan queue](../plans/TODO.md) and individual TODOs remain the only
work list. This handoff is frozen at the source cutoff; future agents
record actual new work in those owners and update their source
references when producing the next requested handoff. No extra
gate just for changing documentation.
