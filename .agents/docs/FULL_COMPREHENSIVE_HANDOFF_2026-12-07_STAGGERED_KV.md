# ZeroGravity — comprehensive handoff through exact staggered K/V

**7 December 2026 · source cutoff `0bb9a5a7f48c67fc13f23d9195ee0b77aeb8c03f` · existing L5 `main`.**

## 0. Recovery outcome and current boundary

The interrupted checkpoint **exists**. L5 preflight found the single main
checkout clean, five commits ahead of its local `origin/main` tracking ref
`9ff56b978431f86726d4fd79a8f8f683c83dd2bf`. The last published checkpoint
was verified during the earlier push, not remotely polled for this handoff.
Source cutoff contains 1,189 reachable commits, including 11 after the
6 Dec source boundary. A later documentation commit is expected.

**Selected:** native HIP V2 cached decode, 609 actual GPU executions per
aligned 2B D8 step, 187 weight projections (175 native WMMA, 12 stock
rocBLAS). Latest selected performance change 88962411; 5ce51324 retains
dormant attention/GDN primitives; 0bb9a5a7 integrates the exact staggered
K/V pair with selection disabled. The last successful matched head
selection measured 181.5364→190.6415 tok/s C8, 32.5671→34.6740 C1.
The later, slower session measured 172.0766→173.5156 C8 against its own
control, not 190.6→173.5. Do not conflate session drift and a candidate
effect. Historical optimized vLLM 2B 47+16: 389 executions, 229.182 tok/s,
29.440 ms delivered ITL. Not remeasured since the original 6 Dec comparator.

**Pending:** exact staggered K/V operator and ordinary serving checks
passed, including all 13 enabled-candidate workspace phases. Actual
cross-binary full-state/withheld and finite physical/tight profiles did
not start: X2 control cold host admission refused 2 GiB with 975,179,176 B
usable after protected commitments/headroom. Keep
`QUALIFIED_STAGGERED_PAIR = false`. Predicted 591 D8 and zero stock
decode weight calls are not measured or shipping. Resume that bounded
qualification on adequate real capacity, then GDN bandwidth/occupancy.

This requested navigation snapshot is not a second queue or new authority.
The live source, [baseline](CURRENT_BASELINE.md), executed results, owner
TODOs and current user instructions outrank dated prose. No hardware
launch, implementation, model acquisition, push or deployment in this
handoff. [Copyable prompt](NEXT_AGENT_2026-12-07_STAGGERED_KV.md) ·
[exact history and document inventory](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md).

## 1. Read-first sequence

1. Read [AGENTS.md](../../AGENTS.md), [plan rulebook](../plans/README.md),
   [live queue](../plans/TODO.md) (Active/Icebox/Closed at its foot), and
   [delivery order](../plans/FULL_IMPLEMENTATION_PLAN.md#delivery-order).
2. Read this body §§0–11 and [history companion](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md).
   Then [6 Dec cached decode handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)
   §§5–6 and Appendix A for the original comparator and exact 109-commit
   bridge. §§2–4 below link the original design and all historical packs.
3. For original foundation and product detail read the
   [3 Dec desktop handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
   §§0–14 and [companion](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md),
   then the [30 Nov native-transfer recovery](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
   §§0–14 and [history/open-work companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md).
   Follow the exact older design/decision/spec/experiment references in §3;
   historical prompts and priorities are not current authorization.
4. Read [CURRENT_BASELINE](CURRENT_BASELINE.md), from the original cached
   decode comparison and all dated weight/region entries;
   [model-execution](../plans/model-execution/TODO.md), including the current
   priority reset and independent CUDA continuation;
   [backend optimization](../plans/cpu-gpu-optimization/TODO.md);
   [numerics](../plans/numerics-and-context/TODO.md).
   Read the whole relevant owning TODO and linked specifications, not
   only its Uncommitted section. §10 maps every lane.

Read-only checkout preflight:

    cd /home/pvl/spaces/abird/src/zerogravity
    git status --short --branch
    git log -1 --oneline
    git worktree list
    git rev-parse HEAD origin/main
    git log --oneline 0bb9a5a7..HEAD
    git merge-base --is-ancestor 0bb9a5a7 HEAD

If checkpoint absent/not ancestor or newer work exists, report the actual
boundary, read the delta and preserve it. No reset, branch, worktree or
push to recreate the snapshot. A fresh clone of last pushed main lacks
five commits from this source cutoff; use existing L5 or approved transfer.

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

## 3. History from the beginning

### Original decisions and the pre-rewrite record

There are **two kinds of history**. The 6 Dec bridge counted 1,178 reachable commits through 6cab5d4e; the new source cutoff contains 1,189. It does not recover the earlier, rewritten CPU/GPU commit graph. The [October master](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md) is the design; the original decision register and 17 Oct handoff preserve work deliberately retired from the live tree. These commands read them in place, without restoring old directories or worktrees:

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
| 3–6 Dec | Native desktop/installer qualification, optional CUDA providers and original populated-state corrections, Linux-first delivery order, X2 ROCm 0.8B campaign, original 2B prefill rejection and selected cached decode. No push of these Linux decode commits. | §§4–5 here and the [exact 109-commit bridge](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md#appendix-a-exact-continuation-after-the-3-dec-source). |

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

Use `git show <sha>` for the actual patch, message and tests, `git log --follow -- <path>` to trace a rename, and `git show <sha>:<path>` to read the plan as of that decision. This recovers committed steps; uncommitted experiments are represented by their recorded decisions and qualification scope, not invented Git IDs.

The cumulative counts and ancestry at the interval ends were rechecked for this handoff; see the companion. The five original historical Git blobs listed there remain readable. This is coverage of the reachable history via its exact ledgers, not a claim that every lost early transcript was recovered.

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

**7 Dec delta:** the eleven intervening commits are documentation or ROCm weight/region implementation and its checks. No new CUDA 27B numerical acceptance, desktop physical GPU qualification, hosted CI result, release publication or deployment was recorded. The last explicitly verified push was through 9ff56b97; the later Linux assembled gates do not certify new hosted desktop artifacts.

## 5. ROCm decision trail through 6cab5d4e — historical

Read the dated [performance baseline](CURRENT_BASELINE.md) for full cells, denominators, splits, adverse observations, tight-fit costs and earlier runs. **Do not concatenate these rates into a single benchmark**: models, offered workload, comparison statistic and control binaries changed. C8 means eight requests *offered*; D8 below means eight real decode rows actually executed together. TTFT is time to first token; ITL is the interval between successive tokens, measured separately at delivery and at native provider commit. `47+16` means 47 input tokens and 16 generated tokens per request. A planner command, vendor call and physical GPU execution are not interchangeable.

| Unit / original model | Decision and evidence |
|---|---|
| P3A–C, then `a1d50cf8`, `8d363d3a`, `ff44be23` · 0.8B focus | Restore pinned optimized comparator and ordinary native envelopes/compact feedback. Fuse five cached GDN update stages; batch rotary/parallelize Conv4 (prefill counted commands 20,585→7,193). Share STRTRI factors without merging the two original RHSs/copybacks: 7,864,320 words exact; factor/solve launches 80→44 in the measured scope. Preserve 64 MiB rocBLAS workspace, original stream and reference route. |
| `f992544a`, `a8d12235`, `464a2842`, `c4cbd8a9`, `d03afce1` · 0.8B | First refuse invalid mixed-frontier grouping unless the provider supports it. Pack independent GDN prefill rows at C2/4/8; retain priors/private candidate roots. Sort resolved ranges (`pairwise_disjoint_extension`, 768-root replay ~8.12→0.13 ms); keep exact FP32 arithmetic boundaries; precompute SiLU over all 65,280 finite BF16 encodings with optional priced space. Within the last combined comparison C8 47+16 median rate 116.36→154.96 tok/s. |
| `fe129a84`, `cbb905ac`, `0a5d5fb8`, `d1c0f692` · 0.8B | Batch triangular panels and cached GDN rows; tiled convolution and active-length attention reduce interior work without changing model geometry. Corresponding 47+16 C8 comparisons 154.86→189.53 and 189.24→200.54 tok/s. Keep disjoint priors, original solve destinations, actual context lengths, status and checked tails. |
| `ad4797bb`, `ef3378af`, `de32a7fe` · 0.8B | Fix mixed-feature workspace initialization; share sibling projection input packs, price physical row pitch where admitted. Logical K and all 187 projections unchanged; tied embedding stays dense. C8 +1/+3/+16 **median wave** rates 50.85→58.28 / 109.92→125.70 / 200.99→228.89 tok/s. Dense fallback at 8,466 MiB; observed allocator high-water is not simply the padding delta. |
| `a3b98353`, `be352353` · 0.8B · **primitives only** | Pointer-array pair: 19,293,504 BF16 words exact and 187→139 weight dispatches, but 47+16 C8 pooled 229.56→177.11. Keep `StockBbsProvider::prepare_projection_pair()`, not the consumer. Fresh-root fill removed 384 transfers (~349.5 MiB); all 30 experimental C8 waves split. Keep `zero_private_root_plane`, not its serving selector. No evidence that memset caused the splits. The separate unequal-shape hipBLASLt 128×48×32 screen was slower and **not** equivalent (47 fractional and 13,824 cancellation mismatches); don't pin its solver index. |
| `f25b2233`, `592e7664` · 0.8B · **selected** | Batched private GDN 144→18 and ordered RMS: initial ten-wave pooled loss is retained; fixed reversed confirmation across all 50 waves/arm 215.88→231.62 pooled. Then allow genuine disjoint, one-token **unequal-frontier** decodes under native V2 without a wait. Causal 1+7 at 47+64: 0→59 mixed D8 steps/wave, 100.71→250.01 pooled, 77.59→26.30 ms delivered ITL. Simultaneous 47+16 **lost 3.45%** in that comparison; not an aligned-win claim. |
| `5b088337`, `216a04a8` · 0.8B · **primitives only** | Two-pass GDN prefill RMS: device bracket 3.668→1.811 ms but primary TTFT flat, one pair worse. Bounded Gram exponential: 1,115,684,866 binary32 encodings, zero mismatches; device 3.799→1.146 ms, C8 +1 pooled +4.05% but C1 +1 23.54→17.44 tok/s (including a real 181.583 ms singleton). Keep the verified kernels, no serving caller/new cold inventory. |
| `55bebbf0` · **2B** · **prefill primitives only** | Batched embedding/gather, private GDN transport, Conv4 and rotary: actual C8 first-token executions 2,677→1,403, vLLM 1,334 for **1+7 prefills**, not one P8. Net −1,274 physical (−648 GDN, −252 attention, −374 movement); planner −1,275. No decode change: D8 988/988/389. C8 47+3 native A/B/vLLM whole-window 4,653/3,379/2,222. Both TTFT pairs improved, but all 240 tokens/arm took 2.526413→2.739901 s, 94.996→87.594 tok/s (−7.79%); B2 split 4+2+1+1. No rerun, no causal split claim, no serving promotion. Four physical primitive tests passed on dormant landing. |
| `6cab5d4e` · **2B primary, 0.8B guard** · **cached decode selected** | Fewer physical executions **and** better ordinary all-offered throughput, delivered and provider-commit ITL. The 2B prefill candidate above was not silently enabled. Detailed original gate, correctness and matched comparison: [6 Dec §6](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md#6-latest-checkpoint-how-to-interpret-and-reproduce-the-comparison). Later changes follow in §6. |

## 6. Complete 6–7 Dec ROCm weight/region continuation

[Companion Appendix A](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md#a-exact-eleven-commit-continuation)
lists every intervening commit and changed path. The dated baseline
sections below preserve full timing cells, denominators, failed attempts,
resource/lifetime results and test scope; inspect exact commit diffs and
owning plan deltas rather than reconstructing experiments from chat.

| Step | Decision and evidence |
|---|---|
| 5f314762 — takeover | [6 Dec full design/history](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md), 109-commit bridge through 6cab5d4e. Docs only. |
| b79cd052 — [row merge](CURRENT_BASELINE.md#6-dec--x2-rocm-row-merge-arithmetic-screen-no-selection) | Both installed rocBLAS 7.2.4 builds, widths 1–8, synthetic stress. 2B 6144×2048 pitch2112 zero/442,368 mismatches per build, D8 pair ~344→274 µs. 0.8B 3584×1024 pitch1088 18,410/258,048 mismatches in relocated second member because of SU32/SUS256. Same symbol is insufficient; reject general merged layout, no service/combined-owner claim. Earlier authentic layer-0 probe separate. |
| f5bd5d0c — [paired placement](CURRENT_BASELINE.md#6-dec--x2-rocm-paired-output-placement-validated-diagnostic) | Exact unequal-width differential, original GEMM descriptors. 360 timed requests exact; 2B C8 163.7999→164.6750 (+0.53%), 0.8B 262.3475→261.8552 (−0.19%). SDK diagnostic 1560 separate→780 paired placements. HTTP profiler prevented graceful shutdown; finite SDK arms failed same stale host-retirement assertion. No clean pure-D8 census. |
| da1443da — [full-K packed screen and retirement](CURRENT_BASELINE.md#6-dec--x2-rocm-full-k-small-tile-bf16-projection-screen) | Exact 8 GiB difference was reusable compiler reservation introduced 11ae77f7, plus original 2 GiB context. Check exact Scratch bytes/two reservations/backend owner, not weaken policy. Real 2B/0.8B lifecycle passes. Retain generic paired placement without consumer. Four-wave packed full-K: 24 original 2B 2048/6144×2048 matrices, all widths, 3,538,944 exact BF16 words; D8 rotating event 54.942→46.522 and 169.266→128.179 µs. Physical guards and 182 HIP units pass, 22 ignored. |
| adee59eb — [integrated full-K](CURRENT_BASELINE.md#6-dec--x2-rocm-integrated-full-k-decode-candidate-selection-pending) | Existing authenticated resident views/flight; packed FFN boundaries, direct widened destination. 2,359,296 expanded arithmetic comparisons; both model states/logits/withheld/ragged; 360 timed exact requests. 2B C1 +9.70%, C8 +6.41%, D8 736→676, 108/187 weights replaced, 60 conversions removed. Initial cold gate closed until provider proof. |
| 9ff56b97 — [qualified stock closure](CURRENT_BASELINE.md#6-dec--x2-rocm-qualified-cold-full-k-selection) | Actual loaded ELF/catalogue/code identity, default Tensile selection, SS1 operand mapping, unstaggered K16, FP mode 0xf0. Enable only inspected runtime; alternate same-version and 10769 MiB fallback use stock 736. Exact singleton/cohort, finite SDK 676. No solver override or new profile. Initial source/GPU passed; CPU deadline, later resumed. Last published main, earlier verified push of 31 commits, not a release. |
| 8f5daa08 — [gate/up/activation](CURRENT_BASELINE.md#6-dec--x2-rocm-fused-full-k-gateup-and-activation-not-selected) | Preserve independent BF16 rounding then table SiLU/product. 180 exact requests; C8 174.7864→175.6608 (+0.50%). D8 676→628 actual, 48 savings, staged/2-wave/4-wave 266.494/264.386/259.470 µs. Reject default consumer; retain separate source/kernel/test without selected module/cold inventory change. Previous gate completed through acquisition; portable/tooling passed later. |
| d87d9aee — [expanded full-K](CURRENT_BASELINE.md#7-dec--x2-rocm-extend-qualified-full-k-projection-coverage) | Same closure, add 16×2048, 4096×2048, 2048×6144; direct widened FFN down. 554,400 exact screen words; both models actual state/logits/singleton/withheld; 360 exact requests. 2B C1/C8 +3.76%/+3.72%, D8 676→610, stock79→13. Profile span regressed while busy and service improved; retain both observations. 512×2048 unstaggered substitution mismatched, small-tile head lost. Tight fallback and all 13 phases pass. |
| 88962411 — [vectorized tied head](CURRENT_BASELINE.md#7-dec--x2-rocm-select-vectorized-full-k-output-head) | 248320×2048, four waves, K128 loads, eight original K16 steps, direct BF16-rounded widened stores. 35,758,080 finite/category/status comparisons, actual state/logits and 360 exact requests. 2B C1/C8 +6.47%/+5.02%, D8 610→609, stock13→12, head busy 9.1–9.3→6.8–7.2 ms. Tight fallback and all 13 phases pass. |
| 5ce51324 — [larger attention/GDN regions](CURRENT_BASELINE.md#7-dec--x2-rocm-larger-attention-and-gdn-regions-not-selected) | Two-launch packed Q/gate/K/V norm/rotary/extraction + explicit member trig; exact operator, 360 exact requests, D8 609→567, 2B C8 +0.27%, 0.8B −1.60%, nearly flat busy. Reject consumer. Head GDN exact 2,359,296 next-state and 18,432 output words/variant; 303.382 vs 91.317 µs, up to 256 VGPRs vs 24 tiled. Reread prior 101.597 vs 80.368 µs matched, still loses. Retain simpler reread and rotary primitives dormant. Source/GPU/CPU pass, unrelated Gemma temp fixture failure cleared; remaining phases not repeated. |
| 0bb9a5a7 — [staggered K/V pair](CURRENT_BASELINE.md#7-dec--x2-rocm-exact-staggered-kv-pair-selection-pending) | Recover actual cyclic stock traversal; 12 variants ×258,048 output words, all twelve authentic K/V tensors and D1–8; paired two-wave K128 exact physical rotated-reference and guards, 360 exact service requests; 2B C8 +0.84%, C1 median +1.31% (pooled +9.46% with control outlier). All 13 enabled-candidate phases pass; actual state/finite trace campaign blocked at control cold host admission. Closed gate retained, final dormant source/GPU pass. 591 is predicted only. |

Never silently select dormant regions as a batch to chase the count.
Negative A/B rejects consumer, not a clean reusable kernel. Earlier
descriptor-preserving paired placement, pointer-array grouping, root clear,
prefill and fused gate/attention show count reduction is not enough.
The actual full-K provider proof must include order, split/stagger, tails,
rounding/status and closure. Same symbol, version, token sequence or low
NMSE is insufficient. 0.8B row merge and 512-row unstaggered K/V are concrete
counterexamples. Preserve authentic operands, roots and valid resource
headroom; no solver pin or relaxed tolerance to force acceptance.

## 7. Live selected route and source map

Qualified native 2B decode width1–8 on inspected gfx1151 stock closure:
padded M=16/2048/4096/6144 K=2048 or M=2048 K=6144 (pitch K+64 BF16
words); vectorized head M=248320 K=2048 pitch K, K128 loads, base/pitch
32-byte alignment. Stock route for unsupported shapes, prefill,
unknown/ambiguous provider and capacity fallback. No new storage layout,
weight copy, state owner, numerical profile or hot discovery.

| Aligned pure 2B D8 | Actual executions | Logical/physical weight calls | Stock | Status |
|---|---:|---|---:|---|
| Original control | 988 | 187/187 | 187 | Historical |
| 6cab5d4e | 736 | 187/187 | 187 | Accepted cached decode |
| 9ff56b97 | 676 | 187/187 | 79 | Selected full-K |
| 8f5daa08 gate/up experiment | 628 | 187/163 | 79 | Measured, not selected |
| d87d9aee | 610 | 187/187 | 13 | Selected expanded full-K |
| 88962411 / 5ce51324 / 0bb9a5a7 | **609** | 187/187 | **12** | Selected baseline unchanged by later dormant landings |
| 5ce51324 attention experiment | 567 | 187/187 | 12 | Measured, rejected consumer |
| 0bb9a5a7 staggered pair | **591 projected** | 187/181 projected | 0 projected | Disabled; no physical census |
| Historical optimized vLLM 47+16 | 389 | 115 comparator weight calls | — | Historical, not rerun |

609 is 38.4% below 988; 220 more executions to reach historical 389
(1.57× count). Selected 190.6415 vs historical 229.182 tok/s is about
83.2%; 34.456 vs 29.44 ms delivery ITL about 1.17×. Cross-session context,
not a new matched performance claim. Latest session's actual control
172.0766 C8. Target fewer than 389 **actual** D8 executions with better
delivered performance, not a lower planner count.

| Owner boundary | Primary source/test paths |
|---|---|
| Cold provider capability / catalogue | [full_k.rs](../../crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs), [rocblas.rs](../../crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas.rs), [cold.rs](../../crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs), [prepared.rs](../../crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs) |
| Source projections / real bindings | [bf16_projection.rs](../../crates/zerogravity-gpu/src/resident_program/bf16_projection.rs), [compact FFN](../../crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs), [resident matrix](../../crates/zerogravity-gpu/src/resident_leases/resident_matrix.rs), [source tensor window](../../crates/zerogravity-artifacts/src/source_weights/tensor_window.rs), [HIP dense](../../crates/zerogravity-gpu/src/hip/dense.rs) |
| Arithmetic and launches | [wmma.rs](../../crates/zerogravity-gpu/src/hip/wmma.rs), [wmma.hip](../../crates/zerogravity-gpu/src/hip/wmma.hip), [vectorized](../../crates/zerogravity-gpu/src/hip/wmma_vectorized.hip), [staggered](../../crates/zerogravity-gpu/src/hip/wmma_staggered.hip), [dormant gate/up](../../crates/zerogravity-gpu/src/hip/wmma_gate_up.hip), [physical WMMA tests](../../crates/zerogravity-gpu/src/hip/wmma/tests.rs) |
| State/row orchestration | [cohort](../../crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs), [execute](../../crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs), [math](../../crates/zerogravity-gpu/src/resident_program/text_execution/math.rs), [private attention](../../crates/zerogravity-gpu/src/resident_program/text_execution/cohort/attention.rs), [worker](../../crates/zerogravity-engine/src/router/worker.rs) |
| Dormant fusion | [paired placement/FFN tests](../../crates/zerogravity-gpu/src/resident_program/text_execution/compact_ffn_tests.rs), [rotary region](../../crates/zerogravity-gpu/src/source_attention/rows/rotary.rs), [rotary tests](../../crates/zerogravity-gpu/src/resident_program/text_execution/rotary_tests.rs), [GDN recurrence](../../crates/zerogravity-gpu/src/source_gdn/recurrent.rs), [reread head](../../crates/zerogravity-gpu/src/source_gdn/recurrent/head.rs), [head tests](../../crates/zerogravity-gpu/src/source_gdn/recurrent/head/tests.rs) |
| Real state/public lifecycle | [ragged/singleton tests](../../crates/zerogravity/src/builtins/text/qwen_source/load/ragged_decode_tests.rs), [HIP SDK](../../crates/zerogravity/tests/qwen_hip_sdk.rs), [population benchmark](../../crates/zerogravity/tests/support/qwen_hip_population.rs), [budget](../../crates/zerogravity/tests/support/qwen_source_budget.rs), [serving client](../../tools/serve-bench.py) |

Cold full-K capability verifies length-delimited SHA256 of actual loaded
ELF, lazy master, BF16 TN table, selected code object and helper image;
this is a numerical/ABI contract, not arbitrary dependency pinning.
Keep provider override/prior-load/architecture constraints and fallback
to stock on uncertainty. No new solver override, weight allocation,
fake rows or scheduler.

## 8. Exact last experiment — recovery boundary

### Arithmetic and implementation

Six original 512×2048 K/V pairs, pitch 2112. Stock nonbatched TN table
selects SU32/SUS256/SUM0, GSU1, DepthU32, WGM8, wave32 MI16×16×16.
Declared Tensile source reduces staggerUIter from 32 to 16 (64 unroll
iterations, stride shift2), masks logical WorkGroup0 with 15. K starts at
(logical output tile128 & 15)×128 and wraps in original K16 order.
Actual code object contains mask/shift/wrap and mode 0xf0, no mode writes.
Each matrix retains its own logical tile coordinate and immutable owner.
Pair places separate BF16-rounded widened outputs in existing columns.
No row merge, extra allocation, solver override or hot discovery.
Check FullKProjection::StaggeredPair, Bf16StaggeredPair and sibling lowerer.
`QUALIFIED_STAGGERED_PAIR = false` in cold.rs is intentional.

Twelve variants (1/2/4 waves, K16/K128, separate/paired), each
258,048 words: 36,864 synthetic +221,184 all twelve actual language-model
K/V tensors, widths1–8. Exact finite BF16, category/status, signed zero,
subnormal, cancellation, overflow, strided guards. Nonfinite payload
bits not compared. Two initial attempts stopped before kernels (Python
wrapper indentation and unused MTP inventory); corrected. Actual Rust
`hip::wmma::tests::staggered_pair_preserves_independent_matrix_order_and_columns`
passed 8,192 rotated-reference values, bounds and sticky flags.

| Alternating event, six original pairs | D1 µs/pair | D8 µs/pair |
|---|---:|---:|
| Two stock GEMMs | 83.098 | 82.918 |
| Two vectorized WMMA, 2 waves | 15.266 | 15.420 |
| Paired K128, 2 waves | 8.453 | 8.506 |
| Paired K128, 4 waves | 8.420 | 8.607 |

Nine samples/arm, event interval includes submission/stream effects,
not isolated kernel busy time or whole-model throughput.

### Matched ordinary service

| Model / width | Pooled tok/s A→B | TTFT p95 ms A→B | Delivery/commit ITL ms A→B |
|---|---:|---:|---:|
| 2B C1 | 29.3857→32.1653 | 51.478→51.947 | 29.889/29.899→29.413/29.335 |
| 2B C8 | 172.0766→173.5156 | 164.516→165.710 | 38.161/38.112→37.757/37.658 |
| 0.8B C1 | 50.4120→50.2900 | 32.621→32.596 | 18.751/18.752→18.838/18.746 |
| 0.8B C8 | 240.1211→239.4546 | 128.518→128.656 | 26.555/26.591→26.697/26.641 |

ABBA vs 5ce51324, original cached models, 24 GiB, context1024, eight
slots, 47+16, no prefix reuse, one warm/five timed waves per cell/load.
All 360 timed requests exact IDs/text/usage/finish; all eight servers
joined and C8 publications full width. C1 160 tokens/5.444829→4.974307s;
17.818 tok/s control wave retained, median31.904→32.321 (+1.31%);
pooled +9.46% inflated. C8 1280/7.438550→7.376859s (+0.84%).
0.8B unchanged route, small drift. Both arms slower than prior session;
don't use historical 190.6 as control or claim matched vLLM parity.

### What did not run

2B control cold host fit before inference refused requested
2,147,483,648 B with 975,179,176 B usable after headroom/protected
commitments. Host MemTotal32,483,084 KiB, MemAvailable afterward
3,225,288 KiB. Not device VRAM or the configured 24 GiB device budget.
No override, eviction or repeated admission. Both comparison binaries
built; no full-model state comparison or actual finite SDK trace/tight
candidate qualification. Predicted six pairs replace 12 stock GEMMs
+12 widening launches with six paired executions; 609→591, 187
logical/181 physical weights, zero stock in qualified decode. Not a
measured census. Enabled-candidate 13-phase gate passed, dormant final
source/GPU boundaries passed; full gate on dormant bytes not repeated.
Selected path remains 609. Operator and ordinary service results survive,
but not the missing qualification.

Previous turn reported X2 idle/scratch removed. L5 clean and exact gate
were rechecked here; no new X2 memory observation, hardware run or job
query in handoff. Transient comparison binaries/scripts and diagnostic
logs may no longer exist. Recover from source/tests/committed baseline,
not a stale scratch path.

## 9. Next bounded implementation unit and acceptance

1. Inspect L5 checkpoint and last commit, exact closed gate, owning
   model-execution TODO and physical budget owner. Before any X2 launch
   check actual available RAM/cgroup/protected commitments and other work;
   verify healthy device/identity, idle, no KFD contexts and historical
   settled memory (259,776,512 B). Do not stop unrelated jobs, clear
   unrelated caches, relax headroom or force allocation. If insufficient,
   report the actual usable bytes and needed capacity; request owner
   intervention if needed. Do not claim a failure to execute is arithmetic.
2. Match current dormant source against otherwise identical candidate
   opening the internal gate in an isolated execution snapshot only.
   L5 authors all changes; transfer approved bytes via Git bundle/patch
   with fresh mtimes; X2 executes only. One existing main, no durable
   side worktree/branch. Nix restores declared build inputs; no new
   weights or solver override. Keep default gate closed until proved.
3. Run existing native_hip_ragged_decode_matches_aligned_peers on original
   2B and 0.8B; compare full vocab/all 42 domains, singleton 47/48/49,
   aligned and actual 31/47 unequal-frontier C2/C4/C8, full/compact ID/max
   bits, withheld prior/replay, foreign/reordered refusal and retirement.
   Reuse fixture; if needed temporary cross-binary complete digest in
   same domain order, not a permanent witness catalog. Exact native
   arithmetic contract, not token equality alone.
4. Separate finite SDK physical profiles with
   population::public_source_population_benchmark, original 2B 47+3 C8
   control/candidate/tight, 72 output tokens and nine fused batches,
   actual replay, declared pipeline and host/context retirement. Actual
   later aligned pure D8 count (not whole diagnostic or prefill/initial
   mixed frames). Verify predicted 609→591 and 187 logical/181 physical,
   zero stock. Count graph children/copies/fills once. Measure busy/span
   and pair region. Tight 10769 MiB should remain stock when padding does
   not fit: historical 6,924,152,224 model bytes vs ordinary
   6,997,626,272 plus 4 GiB context. Check exact state, no WMMA on
   fallback, joined actors and driver memory. Alternate provider fallback
   remains conservative.
5. Reuse existing exact operator and ABBA evidence where same source,
   runtime and workload; no unnecessary new fixture campaign. If
   rebenchmarking, predeclare matched A/B and criterion; keep all offered
   seconds and slow/split waves, C1/TTFT/0.8B guards, both delivery/commit
   ITL, actual device time and execution count. Modest service gain
   requires actual physical/correctness proof. Reject on finite mismatch,
   status/root/ownership/retirement/fallback violation or material
   service loss. On warranted selection enable only qualified pair,
   complete final assembled gate and sign coherent owned checkpoint.
6. Then GDN state bandwidth/occupancy: start from selected 256-thread
   tiled cached update, not slower complete-head collapse. Examine
   private prior/candidate layout, coalesced/vectorized accesses,
   ordered subtotals/FP32 boundaries and output publication. Screen
   one independent candidate with exact state/output/status, actual
   busy/launch and ordinary service. Favor reusable minimal primitives,
   no duplicate allocation, per-token discovery or unnecessary
   proof administration. Keep CUDA 27B and platform lanes separate.

If blocked on physical capacity, keep selector off; advance independent
L5 design/source-only work only within actual authorization, no hardware
claim. The active TODO is the acceptance record, not this snapshot.

## 10. Every pending lane and its owner

The following is a routing guide, not an exhaustive rewording of thousands of lines of test results. **The linked plans are part of this handoff**: they preserve individual open items, accepted steps, scope, decisions and counterexamples. Read the *whole owning file*, not just `## Uncommitted`: the latest ROCm decisions are near the top, and older historical sections can still say “next” or “blocked.” The 5 Dec delivery order supersedes earlier desktop-first priorities and stale claims that the X2 vLLM environment is unavailable.

| Queue at the source boundary | Owning plan(s) | What remains; what not to repeat |
|---|---|---|
| Active P1 `[ ]` | [programmable-service](../plans/programmable-service/TODO.md) · [phases](../plans/programmable-service/IMPLEMENTATION_PHASES.md) · [composition and adaptive execution](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md) | F1/F2/F3 accepted on bounded surfaces. PS-M: client-local artifacts/import, broader overrides/notifications and deployment-specific OAuth/TLS, not basic TUI attach. PS-C: typed fan-out/join and useful authored models; K: real multi-op substitution; E: bounded trials/lineage then guarded prepared policies; S: task/RNG/input/output frontiers and actual stop/restore/resume; X: isolated extensions with parent-authoritative resource accounting/retirement. No mutation replay, second service or blanket GPU live-add. |
| Active P1 `[ ]` | [serving-and-speculation](../plans/serving-and-speculation/TODO.md) · [OpenAI plan](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md) · [campaign](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md) | Direct paged append/attention, independent queue/session/step admission, fairness/progress and feasible C1/4/8/16/32/64 offered-load campaign; authenticated speculative verification/rollback. Offered 64 is not 64 fused rows. Trained MiniLM, broader speech/synthesis, image generation/edits and non-text Realtime still require genuine capability/quality. |
| Active P1 `[~]` | [numerics-and-context](../plans/numerics-and-context/TODO.md) · [correctness-first plan](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md) | Independent populated full-vocab/all-domain references, exact additional 2B CUDA SM80 input image and declared-contract large CUDA checks. Preserve already qualified small cells. Finite state, correct tokens, replay, cross-profile NMSE, independent oracle and production SLO each answer different questions. |
| Active P1 `[~]` | [memory-and-streaming](../plans/memory-and-streaming/TODO.md) · [elastic context/residency](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md) | Dynamic growth/rollback/trim, unique physical credit and fair progress, direct page consumers/actual IO, bounded RAM/SSD tiers and safe live parking. CUDA small-model public 4/8/16K, bounded 0.8B/2B 32K (including 32,766 prompt tokens for paged 2B) are real; neither an independent 32K state oracle nor generic async spill/restore follows. |
| Active P1 `[~]` | [cpu-gpu-optimization](../plans/cpu-gpu-optimization/TODO.md) · [backend parity and performance](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md) | Correctness then whole-request comparisons, not microbenchmark wins. X2 staggered-pair qualification, then GDN state bandwidth and occupancy (§9). CUDA: gate/up and vocab head occupy 4.64/3.49 ms of the mixed 2B B8 step; target that real workload independently. Vulkan: original source/model state and competitive native performance. Compiled MIGraphX, TensorRT, IREE and ORT are later, optional, separately qualified. |
| Active P1 `[~]` | [pipeline-composition](../plans/pipeline-composition/TODO.md) · [shared execution architecture](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md) | Beyond serial text: richer task DAGs, authenticated mixed-backend/multi-source HF, region substitution/provenance, real resident cross-stage values and interop. Do not infer general foreign storage/streams, automatic UMA or provider restore. |
| Active P1 `[~]` | [cli-device-routing](../plans/cli-device-routing/TODO.md) · [UX/lifecycle spec](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md) | Broader catalogue/CRUD, explainable source/route selection, genuine local layer spill, explicit qualified peer/NPU roles, optional deeper observations. Keep model choice distinct from placement/fallback; no ordinary CPU fallback for original Qwen Safetensors by assumption. |
| Active P2 `[~]` | [model-execution](../plans/model-execution/TODO.md) · [archive of completed HIP work](../archive/2026-q4/plans/populated-hip-serving/TODO.md) | Continue 2B ROCm staggered-pair qualification and GDN bandwidth (§9), large-model independent CUDA and missing populated 27B HIP contexts; extend actual model/source/context/codec breadth. Add models within an established family by composing validated, source-derived primitives; deeper qualification for new math, changed numerical/physical paths or concrete failures. Gemma breadth later, not implied by parser or tiny fixtures. |
| Active P2 `[~]` | [model-acquisition](../plans/model-acquisition/TODO.md) · [source acquisition spec](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md) | Release-asset/recursive component discovery, verified sidecars/bundles, broader cloud/OCI/ModelScope, native Xet and safe reclamation/filesystems. Discovery ≠ payload consent ≠ loadability. DeepSeek V4.1 Flash and GLM5.3 Flash are metadata-only holds. |
| Active `[~]`, no P-level | [platform-and-release](../plans/platform-and-release/TODO.md) · [release gates](../plans/RELEASE_ACCEPTANCE_GATES.md) | Maintain ten clean products, native CI and installers. Windows local HF import, by-name alias/exchange and reclamation, full ConPTY and desktop physical GPU breadth remain deferred. Release signing/authenticity, licensing/NOTICE/SBOM, final link/feature isolation and NixOS service/secret lifecycle have separate gates. No release implied by hosted green. |
| Icebox `[ ]` | [multimodal](../plans/multimodal/TODO.md) | MM-01–24 and real ASR/diarization/TTS, images/video, clocks/ACK, rollback, backpressure and quality. Bounded learned audio/translation does not activate all modalities. |
| Icebox `[ ]` | [distributed-execution](../plans/distributed-execution/TODO.md) | Actual authenticated peers, partition algebra, compute/weight/state/cache placement, transfer resources, all-or-none admission and failure fencing. SSH access to a test host is not distributed inference. |
| Closed `[x]` | [fabric-vnext-transition](../plans/fabric-vnext-transition/TODO.md) · [post-transition roadmap](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md) | Bounded S/F and Q0/Q1/Q2 accepted; E01–E10 expansion not a reason to restart migration. Other historical closed queue entries (no present directories): `accepted-baseline` (`6d74f76`) and `handoff-cleanup` (`bfe672c`) are **queue labels, not resolvable commits in this graph**; `historical-records` (`9239719`) is reachable. |
| Unqueued, explicit hold | [fabric-vnext](../plans/fabric-vnext/TODO.md) · [decisions](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md) | Retained original design and resynchronization hold, **not** a live request to resync or implement. |
| Unqueued specifications | [cli-ux](../plans/cli-ux/) · [qwen-parity](../plans/qwen-parity/) | UX interaction/live-performance specs have owners above. The [API](../plans/qwen-parity/API_ROUTE_FRONTIER.csv) and [CLI](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv) frontiers are inventories, not implemented compatibility. Neither directory has a standalone TODO. |

All ten Active rows name `@pvl`; two Icebox, one closed plan directory and three unqueued directories make 16. For a literal work-item audit at this checkpoint (including qualifications outside `## Uncommitted`), use `git grep -nE '^[[:space:]]*[-*] \[[ ~!]\]' 0bb9a5a7 -- .agents/plans/`. Read adjacent text and newer closeouts before calling a marker live. For all design/spec paths including non-Markdown inventories, use `git ls-tree -r --name-only 0bb9a5a7 -- .agents/docs .agents/plans .agents/prior-art .agents/research docs`. Neither command requires a device or chat credentials.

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
C8 1280 outputs/arm, C1 160, two models 360 exact timed requests.
Pooled output/all offered seconds; median wave p95 TTFT and eligible
delivered/native-commit ITL; separately median-wave tok/s. Keep all
slow/split waves, don't equate offered C8 and actual D8, kernel/event,
planner and service timing. Historical comparator vLLM 0.33.0+rocm72,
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
staged stat. Source cutoff has a good ED25519 git signature but local
allowed-signers file absent, so principal/trust verification unavailable
(%G? U). Do not alter trust or claim identity verified. Read tracked
results/source/plan; older private archive paths and transient scratch
may be missing. No new hardware evidence claimed by this docs batch.
