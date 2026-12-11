# ZeroGravity — complete history bridge, design inventory and open-work concordance

**8 December 2026 · accepted source cutoff 3ead6187**

Read with [the comprehensive resident-upload handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md).
The earlier [complete 8 Dec history inventory](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
preserves all source/spec paths and ledger intervals through 06516294.
This companion extends it without rewriting historical decisions. Actual
open work lives in the current owning plan TODOs; this is navigation,
not a second tracker or a mandatory future evidence schema.

## A. Exact committed history coverage

All interval endpoints rechecked as ancestors of 3ead6187 on L5.
Counts are reachable commits, left endpoint excluded after the first.
The original rewritten early graph is distinct from this ledger.

| Ordinals | Last commit | Record covering the exact interval |
|---:|---|---|
| 1–939 | 05c54e5d | [OA-7D handoff](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md), Appendix C, from root be95424837deb7919adf34503db71d27d3ad3adb |
| 940–961 | 683ac065 | [30 Nov companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md), Appendix B earlier bridge |
| 962–1000;1001 | b262daba;f9368ec1 | [29 Nov handoff](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md), Appendix B, 39 entries and MCP recovery |
| 1002–1022;1023 | e98a6637;196f5e05 | [30 Nov companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md), Appendix B and recovered transfer continuation |
| 1024–1069 | 7318982e | [3 Dec companion](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md), §B |
| 1070–1178 | 6cab5d4e | [6 Dec handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md), Appendix A |
| 1179–1189 | 0bb9a5a7 | [7 Dec companion](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md), Appendix A |
| 1190–1202 | 06516294 | [Previous 8 Dec companion](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md), §A |
| 1203–1211 | 3ead6187 | §B below, nine exact new commits |
| later docs | This handoff's landing commit | Documentation only, not a new accepted implementation |

The original October decision register and all five recovered historical
objects were checked readable today. Retrieve original bytes without
restoring old paths or creating a branch:

    git show 1b761119:.agents/plans/DECISION_REGISTER.md
    git show 1a22597d:.agents/docs/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md
    git show 7e61cb63:.agents/prior-art/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md
    git show 7e61cb63:.agents/prior-art/DESIGN_EVOLUTION_V3_SNAPSHOT.md
    git show 7e61cb63:.agents/research/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md

Original U-001–070/P-001–096/O-001–074 preserve requirements,
proposals/questions, initial hypotheses, archived decisions and negative
results; not all are accepted requirements. The 94-source, 13-appendix,
three-snapshot aggregate survives, but the rewritten 33-node graph,
later 129/191-source aggregates, complete 70 deleted reports and exact
H15 title/evidence do not. The 17 Oct handoff's correction section
explains the precise recovery boundary. Git history is authoritative
for actual old patches. Do not claim a missing verbatim record.

## B. Every new commit and intervening uncommitted decision

The exact source commit, message, touched paths and all measurements
are reproduced or linked here. Use git show for the full actual delta;
the baseline contains the quantitative tables, including adverse cells.
No new performance data was generated during this handoff.

### 1203 — 30b0e3b2: prior comprehensive handoff

Recovered already-selected 06516294, all13 gates, physical P8 1066/D8
380 and exact original small-model state/SDK qualification. Created the
preceding comprehensive main/companion/prompt and updated navigation.
The 7 Dec disabled staggered-pair report was superseded by selected
ce83ffdb; no new physical run in recovery.

### 1204 — 68161faa: batch private-root initialization

Use the original prepared HIP actor and private initializing write
claims for every plane; batched zeroing removes separate H2D uploads,
preserves events/ownership, no scratch or numerical change. Selected
for first-token latency after exact720 requests and state/SDK replay.
Eight workspace phases passed initially; remaining five subsequently
closed at1207. Earlier pooled 2B C8/0.8B C1 regressions were open guards
until the later matched recheck, not erased from history.

### 1205 — 18ef2b70: approved README phase/status redesign

User explicitly approved completed foundation phases and concise combined
model support/benchmark section. Existing product/architecture README
otherwise left unchanged. No artificial percent completion or universal
support claim.

### 1206 — cf68bf13: combined SVG support and early benchmarks

User requested less text, badges and actual visual throughput rather
than split tables. Created docs/model-benchmarks.svg, original BF16
hardware/method notes, common zero-based scale, C1/C8, CPU/GGUF,
Vulkan preview/pending, upcoming Gemma 4/model list. SVG dark/light
CSS, accessible description; rendered and inspected. Later updates to
SVG only with actually measured selected routes.

### 1207 — 3a587d9b: root-clear gate and comparator closure

All13 workspace phases now complete for68161faa. Native/vLLM/native
255 exact requests, 2B C1/C8 42.467/231.114 vs48.746/233.078.
Separate original-root guard180 exact requests/eight retirements:
2B C8 +3.44%, 0.8B C1 near-flat +0.31%, TTFT−21.92%/−18.93%.
Earlier negative pooled cells did not reproduce. Stock BF16 solution
screen 900 alternatives/316 exact;52/52 follow-up; reject opaque
selector despite isolated gain (C8 sustained −6.92%,360 exact).
Temporary three source edits removed, no new production selector.
Original baseline and owning TODO preserve this negative work.

### 1208 — 4f94596f: shared packed singleton decode

Borrow shared cohort compact FFN/RMS/GDN helpers in unobserved singleton
decode; preserve observer/prefill paths and adjacency/ownership. Exact
small-model state/SDK, all13 workspace gates. 488→379 gather-to-argmax,
115→24 packing launches. ~18.2ms weight execution unchanged; C1 pooled
+0.75%/+1.38% 0.8B/2B, 0.8B C8 combined −1.67%, 2B C8 +3.16% cannot
be attributed to singleton. 900 exact timed requests/12 retirements.
Control trace overwritten then separately rerun, same counts. Later
fresh comparator recorded at1209; no count-only parity claim.

### 1209 — ca291428: exact cyclic full-K large decode

Reuse existing WMMA body with compile-time cyclic K traversal for
actual verified 27B stock BBS TN reduction order. Nine geometries,
ten placements, widths1..8;80 cells/560 alternatives/224 exact.
No duplicated storage, new padding or scratch. Same source/head
and native ABI. One matched pair90 exact (shortened due cold load,
third prelaunch refused and local filename restored), C1/C8
3.0986→3.3306/10.6325→11.1698; four full state/logit witnesses all112
domains, small-model smoke36 incl warm and all13 gates.
Also fresh2B comparator on4f94596f: 43.079/231.492 native vs
48.879/234.209 vLLM,255 exact, three clean retirements.

### 1210 — d47ada12: dormant two-activation-tile weight reuse

Refresh optimized27B comparison onca291428: C1/C8 3.326/11.164
native vs3.799/13.316,255 exact, three retirements. Native TTFT gap
~82/300ms; vLLM C8 SSE irregular, not a physical latency comparator.
Screen80 cells/1360 alternatives/728 exact; production body59
boundary cases16.9m exact words. Broad small-model selector regresses
C8 sustained −7.57%/−10.22% despite C1 TTFT improvement. All four
selection wiring changes removed; keep compile-time reusable body
without production consumer. 720 exact timed requests/eight retirements.
All13 candidate gate, focused final source/GPU gate and exact
small-model state/SDK; other11 and full27B not rerun on dormant
source at this point. Later selected cold source all13/27B replay
supersedes applicable gap.

### 1211 — 3ead6187: parallel admitted shard authentication

Bound independent original scans to four scoped workers, atomic
original HOST staging and worker-stack reservation; serial fallback.
Same whole-file and extent SHA, file stamps, authenticated parser
and complete original closure, no persistent cache or dependency.
Matched27B ABBA180 exact requests, readiness176.907→142.622s,
verified open60.547→22.744s, resident upload93.214→96.825s.
C1 unchanged/C8 −0.35%; all13 gates, exact full-state 27B four
digests, 112 domains, clean retirement. Current accepted source.

### Uncommitted next experiment — no implementation commit

The [resident-upload candidate](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch)
is the exact L5-authored six-file source diff preserved on both hosts.
Wider 8 MiB direct HIP resident windows, original host accounting,
dense borrowed bytes, same exact barriers and owner/coverage checks.
Both release builds completed, six gate phases passed, cancelled
cpu-product for handoff. No serving/state/physical qualification or
performance claim. See main handoff §§0,8–9 for commands, exact recovery
state and acceptance plan. Do not commit or apply this candidate as
accepted merely because this recovery artifact exists.

### Exact Git references and touched-file bridge


**1203. `30b0e3b2517868792feb80493fc3195d404fa9ed`** — docs: hand off exact prefill and decode performance frontier

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/docs/CURRENT_HANDOFF.md
A	.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md
A	.agents/docs/NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md
A	.agents/docs/ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md
M	.agents/plans/README.md
M	.agents/plans/TODO.md
```

**1204. `68161faadbc1dbdb09e9dd33182378c97790638a`** — perf(hip): batch device-local private root initialization

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/src/hip/native.rs
M	crates/zerogravity-gpu/src/resident_inference/state_pool.rs
M	crates/zerogravity-gpu/src/resident_leases.rs
M	crates/zerogravity-gpu/src/resident_leases/physical.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs
M	crates/zerogravity-gpu/vendor/cubecl-hip/src/prepared_native.rs
M	crates/zerogravity/src/builtins/text/qwen_source/load/ragged_decode_tests.rs
```

**1205. `18ef2b70200a62b04fc45797f5a5268b533b87ef`** — docs: simplify roadmap and model benchmarks

```text
M	README.md
```

**1206. `cf68bf13facfd1699019d3e3816f69062f3960b3`** — docs: visualize model support and early benchmarks

```text
M	README.md
A	docs/model-benchmarks.svg
```

**1207. `3a587d9bfe8fc9d9cf48c8af66b0f1d6fd813524`** — perf: close root-clear qualification and record ROCm parity results

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/plans/model-execution/TODO.md
M	docs/model-benchmarks.svg
```

**1208. `4f94596f2110eb05ae964aac0e5b61811d4f3a86`** — perf(hip): reuse packed projection edges in singleton decode

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cohort/projections.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/math.rs
M	docs/model-benchmarks.svg
```

**1209. `ca291428e2736832002d5b15cd73fb1728609d21`** — perf(hip): extend exact cyclic full-K projections to large decode

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/src/hip/wmma.rs
M	crates/zerogravity-gpu/src/hip/wmma_vectorized.hip
M	crates/zerogravity-gpu/src/resident_program/bf16_projection.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs
M	crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs
M	crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs
M	docs/model-benchmarks.svg
```

**1210. `d47ada126fca2c932e1738ccb82ad6e5987a8f8d`** — perf(hip): retain reusable activation-tile projection

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-gpu/src/hip/wmma.rs
M	crates/zerogravity-gpu/src/hip/wmma_vectorized.hip
```

**1211. `3ead61872daf7e8130b746cb80740087ac22addb`** — perf(artifacts): parallelize admitted original shard authentication

```text
M	.agents/docs/CURRENT_BASELINE.md
M	.agents/plans/model-execution/TODO.md
M	crates/zerogravity-artifacts/src/source_weights/tensor_window.rs
M	crates/zerogravity-artifacts/src/ssd_extent.rs
```

## C. Every open lane and owning specifications

Use [.agents/plans/TODO.md](../plans/TODO.md) Active/Icebox/Closed as
the ownership index; all ten active lines currently @pvl. This table
updates the prior 8 Dec handoff §10 only where later work changed scope.
The complete individual work items, history, design, tests, negatives and
remaining subtasks are in the linked files, including archived completed
sections and their referenced specifications. Read entire owning TODO,
not only unchecked markers; historical blockers may be closed later.

| Lane | Current scope / what remains | Source of detail |
|---|---|---|
| Active P2 model-execution | First resume wider resident upload (uncommitted); 27B cold/preparation and prefill, small-model bandwidth, independent CUDA27B numerical reference; native shape/capability/model breadth. Completed root clear, singleton, 27B cyclic decode and parallel source scans are not open. | [README](../plans/model-execution/README.md), [TODO](../plans/model-execution/TODO.md), [populated HIP archive](../archive/2026-q4/plans/populated-hip-serving/TODO.md) |
| Active P1 cpu-gpu-optimization | Correctness then delivered throughput. ROCm first, 27B prefill and remaining weight bandwidth. CUDA mixed2B gate/up/vocab head cost, C1/C8 and long prompts. Vulkan actual native parity; optional compiled providers later. | [TODO](../plans/cpu-gpu-optimization/TODO.md), [backend parity](../plans/cpu-gpu-optimization/BACKEND_PARITY.md), [next performance iteration](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md), [shared memory/boundaries](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md) |
| Active P1 numerics-and-context | Independent populated full-vocab/all-domain references and exact missing input-image/large CUDA same-contract reference. Original context support is not an independent oracle. No new tolerance inferred from cross-profile NMSE. | [TODO](../plans/numerics-and-context/TODO.md), [policy](../plans/numerics-and-context/CORRECTNESS_POLICY.md), [vLLM correctness-first](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md) |
| Active P1 programmable-service | F1/F2/F3 bounded foundations accepted. PS-M client-local artifacts/import, broader typed overrides/notifications and deployment-specific OAuth/TLS; PS-C typed fan-out/join, useful authored models; K actual closed multi-op substitution; E bounded trial/lineage and guarded prepared policies; S task/RNG/input/output checkpoint/stop/restore/resume; X isolated extensions with parent-authoritative accounting. No restart of basic native attach/MCP/transfer owners. | [TODO](../plans/programmable-service/TODO.md), [README](../plans/programmable-service/README.md), [API](../plans/programmable-service/API_AND_PROTOCOLS.md), [implementation phases](../plans/programmable-service/IMPLEMENTATION_PHASES.md), [adaptive composition](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md) |
| Active P1 serving-and-speculation | Direct paged append/attention, fair resource/admission/progress, offered concurrency1/4/8/16/32/64, feasible fused groups and retained speculative verification/rollback. Actual trained MiniLM, broader speech/media and non-text Realtime separate capabilities. | [TODO](../plans/serving-and-speculation/TODO.md), [README](../plans/serving-and-speculation/README.md), [OpenAI](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md), [batching/paged state](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md), [fused batching](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md), [campaign](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md) |
| Active P1 memory-and-streaming | Dynamic growth, rollback/trim, unique physical credit, real direct page consumers, bounded host/SSD tiers and live parking. Existing CUDA bounded 32K functional/paged results do not prove generic async spill/restore or independent 32K oracle. | [TODO](../plans/memory-and-streaming/TODO.md), [README](../plans/memory-and-streaming/README.md), [elastic spec](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md), [unified virtual tensors](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md) |
| Active P1 pipeline-composition | Richer task DAGs, authenticated mixed-source/backend HF, region substitution/provenance, real resident cross-stage values/interoperability. Preserve native physical and source authority. | [TODO](../plans/pipeline-composition/TODO.md), [README](../plans/pipeline-composition/README.md), [shared architecture](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md), [regions and profiles](../plans/pipeline-composition/REGIONS_AND_PROFILES.md), [profile/reuse](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md), [formats](../plans/pipeline-composition/FORMATS.md), [structure](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md) |
| Active P1 cli-device-routing | Broader catalogue/CRUD, explainable source/route selection, genuine local layer spill, explicit qualified peers/NPU, deeper observations. Separate profile selection from actual load and placement; no assumed ordinary CPU fallback for original Qwen Safetensors. | [TODO](../plans/cli-device-routing/TODO.md), [README](../plans/cli-device-routing/README.md), [CLI/UX lifecycle](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md), [mouse](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md), [live performance](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md) |
| Active P2 model-acquisition | Recursive components/release assets, verified sidecars/bundles, cloud/OCI/ModelScope/native Xet, safe reclamation and native filesystem breadth. Metadata discovery and loadability/consent separate. DeepSeek V4.1 Flash and GLM5.3 Flash metadata holds do not qualify models. | [TODO](../plans/model-acquisition/TODO.md), [README](../plans/model-acquisition/README.md), [implementation spec](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md), [original immutable shards](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md) |
| Active platform-and-release | Keep ten products and native CI/installers green; first public release, native filesystem breadth, Windows local import/alias/exchange/reclamation/ConPTY, signing/NOTICE/SBOM/feature isolation and secret lifecycle have own gates. Broader desktop GPU parity deferred; Linux ROCm→CUDA→Vulkan. | [TODO](../plans/platform-and-release/TODO.md), [release gates](../plans/RELEASE_ACCEPTANCE_GATES.md), [3 Dec pack](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md) |
| Icebox multimodal | MM-01–24, actual trained ASR/diarization/TTS/images/video, rational clocks, cancellation/ACK/rollback, QoS. Existing bounded learned speech and translation are not all modalities. | [TODO](../plans/multimodal/TODO.md), [v5](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md), [v5.1](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md), [QoS](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md) |
| Icebox distributed-execution | Real authenticated peers, partition algebra, compute/state/weight/cache placement, actual transfer/admission/retirement and failure fence. Test host sync is not distributed inference. | [TODO](../plans/distributed-execution/TODO.md), [distributed placement](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md), [remote handoff](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md), [parallelism](DISTRIBUTED_PARALLELISM.md) |
| Closed fabric-vnext-transition | S/F and bounded Q0/Q1/Q2 accepted; later expansion remains in actual owners, no migration restart. | [TODO](../plans/fabric-vnext-transition/TODO.md), [architecture](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md), [post-transition roadmap](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md), [feature parity](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md) |
| Unqueued fabric-vnext | Original design and hold, not a live resync/implementation request. | [TODO](../plans/fabric-vnext/TODO.md), [decisions](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md), [implementation/acceptance](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md) |
| Unqueued cli-ux/qwen-parity | Specs and actual option/API coverage inventories, not standalone work queues or blanket compatibility promises. | [CLI frontier](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv), [API frontier](../plans/qwen-parity/API_ROUTE_FRONTIER.csv), [CLI UX](../plans/cli-ux/) |

Historical closed labels accepted-baseline and handoff-cleanup refer to
retired graph labels, not necessarily resolvable current commits. The
previous history/open-work pack explains all closed/unqueued entries.
No global queue ownership change was made in this handoff.

For literal work-item audit at the accepted cutoff, including unchecked
markers in nested archives and non-Markdown inventories:

    git grep -nE '^[[:space:]]*[-*] \[[ ~!]\]' 3ead6187 -- .agents/plans/
    git ls-tree -r --name-only 3ead6187 -- .agents/docs .agents/plans .agents/prior-art .agents/research docs

These commands expose exact text/paths, not a new list to check off.
Current TODOs outrank frozen status, and this handoff adds the pending
resident-upload item to the owning model-execution checklist.

## D. Complete design, specification and prior handoff inventory

The following is the full tracked path inventory at the accepted
implementation boundary 3ead6187, including all nested archives and
CSV frontiers. Earlier comprehensive handoffs and their exact ledger
references are deliberately preserved in place. Original design and
decision/research/public documents outside docs/plans remain in their
original authoritative paths; links are inside this .agents/docs
concordance rather than moving or duplicating the specs.


### .agents/docs (82 paths)

- [ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)
- [ASYNC_RESOURCE_COMMAND_IR.md](ASYNC_RESOURCE_COMMAND_IR.md)
- [COMPOSITION_AND_EXTENSION_CONTRACTS.md](COMPOSITION_AND_EXTENSION_CONTRACTS.md)
- [COST_MODEL_AND_AUTOTUNING.md](COST_MODEL_AND_AUTOTUNING.md)
- [CURRENT_BASELINE.md](CURRENT_BASELINE.md)
- [CURRENT_HANDOFF.md](CURRENT_HANDOFF.md)
- [DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)
- [DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)
- [DEVICE_KERNEL_AND_CODEGEN.md](DEVICE_KERNEL_AND_CODEGEN.md)
- [DISTRIBUTED_PARALLELISM.md](DISTRIBUTED_PARALLELISM.md)
- [DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md)
- [ENGINE_CORE_EXECUTION_AND_PROTOCOL.md](ENGINE_CORE_EXECUTION_AND_PROTOCOL.md)
- [EXAMPLE_EXECUTION_TRACES.md](EXAMPLE_EXECUTION_TRACES.md)
- [EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md)
- [FORMATS_QUANTIZATION_AND_LOADING.md](FORMATS_QUANTIZATION_AND_LOADING.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)
- [FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)
- [HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md)
- [INVARIANTS_AND_FAILURE_SEMANTICS.md](INVARIANTS_AND_FAILURE_SEMANTICS.md)
- [JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md)
- [LINUX_DEV_NODE_SELECTORS_2026-10-25.md](LINUX_DEV_NODE_SELECTORS_2026-10-25.md)
- [MEMORY_RESIDENCY_AND_IO.md](MEMORY_RESIDENCY_AND_IO.md)
- [MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md)
- [MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md)
- [MODEL_SEMANTICS_AND_COMPATIBILITY.md](MODEL_SEMANTICS_AND_COMPATIBILITY.md)
- [MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)
- [NEXT_AGENT_2026-11-26_UX9C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md)
- [NEXT_AGENT_2026-11-26_UX_P4B.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md)
- [NEXT_AGENT_2026-11-27_OA4C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md)
- [NEXT_AGENT_2026-11-27_OA7E.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md)
- [NEXT_AGENT_2026-11-28_UX11D.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md)
- [NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md](NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md)
- [NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md)
- [NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md](NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md)
- [NEXT_AGENT_2026-12-06_CACHED_DECODE.md](NEXT_AGENT_2026-12-06_CACHED_DECODE.md)
- [NEXT_AGENT_2026-12-07_STAGGERED_KV.md](NEXT_AGENT_2026-12-07_STAGGERED_KV.md)
- [NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md](NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [NUMERICS_QUALITY_AND_BENCHMARKS.md](NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [OPERATOR_AND_FUSION_CATALOG.md](OPERATOR_AND_FUSION_CATALOG.md)
- [PERFORMANCE_HYPOTHESES_AND_RISKS.md](PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)
- [RUNTIME_SERVING_AND_UX.md](RUNTIME_SERVING_AND_UX.md)
- [RUST_WORKSPACE_AND_ENGINEERING.md](RUST_WORKSPACE_AND_ENGINEERING.md)
- [SCHEDULER_BATCHING_AND_SPECULATION.md](SCHEDULER_BATCHING_AND_SPECULATION.md)
- [SECURITY_AND_RELIABILITY.md](SECURITY_AND_RELIABILITY.md)
- [SEMANTIC_IR_AND_COMPILER.md](SEMANTIC_IR_AND_COMPILER.md)
- [STATE_CACHE_AND_TRANSACTIONS.md](STATE_CACHE_AND_TRANSACTIONS.md)
- [TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md)
- [TERMINOLOGY.md](TERMINOLOGY.md)
- [UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md)
- [UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md)
- [UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md)
- [VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md)
- [VISION_SCOPE_AND_PRINCIPLES.md](VISION_SCOPE_AND_PRINCIPLES.md)
- [ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md)

### .agents/plans (77 paths)

- [CURRENT_STATUS_AND_TRACKING.md](../plans/CURRENT_STATUS_AND_TRACKING.md)
- [EXPERIMENT_PROGRAM.md](../plans/EXPERIMENT_PROGRAM.md)
- [FULL_IMPLEMENTATION_PLAN.md](../plans/FULL_IMPLEMENTATION_PLAN.md)
- [IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)
- [IMPLEMENTATION_ROADMAP.md](../plans/IMPLEMENTATION_ROADMAP.md)
- [INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)
- [MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)
- [README.md](../plans/README.md)
- [RELEASE_ACCEPTANCE_GATES.md](../plans/RELEASE_ACCEPTANCE_GATES.md)
- [REQUIREMENTS_AND_TEST_TRACEABILITY.md](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)
- [TODO.md](../plans/TODO.md)
- [ZEROGRAVITY_MASTER_PLAN_2026-10-10.md](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)
- [cli-device-routing/README.md](../plans/cli-device-routing/README.md)
- [cli-device-routing/TODO.md](../plans/cli-device-routing/TODO.md)
- [cli-ux/LIVE_MODEL_PERFORMANCE.md](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)
- [cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)
- [cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)
- [cpu-gpu-optimization/BACKEND_PARITY.md](../plans/cpu-gpu-optimization/BACKEND_PARITY.md)
- [cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
- [cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)
- [cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)
- [cpu-gpu-optimization/SHORT_HF_RESULTS.md](../plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md)
- [cpu-gpu-optimization/TODO.md](../plans/cpu-gpu-optimization/TODO.md)
- [distributed-execution/TODO.md](../plans/distributed-execution/TODO.md)
- [fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md)
- [fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md](../plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md)
- [fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md)
- [fabric-vnext-transition/FEATURE_PARITY_MATRIX.md](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md)
- [fabric-vnext-transition/HANDOFF.md](../plans/fabric-vnext-transition/HANDOFF.md)
- [fabric-vnext-transition/PHASED_IMPLEMENTATION.md](../plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md)
- [fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md](../plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md)
- [fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md](../plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md)
- [fabric-vnext-transition/README.md](../plans/fabric-vnext-transition/README.md)
- [fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)
- [fabric-vnext-transition/STRUCTURAL_SKELETON.md](../plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md)
- [fabric-vnext-transition/TODO.md](../plans/fabric-vnext-transition/TODO.md)
- [fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)
- [fabric-vnext/HANDOFF.md](../plans/fabric-vnext/HANDOFF.md)
- [fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)
- [fabric-vnext/PRIOR_ART_AND_REVALIDATION.md](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
- [fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)
- [fabric-vnext/README.md](../plans/fabric-vnext/README.md)
- [fabric-vnext/TODO.md](../plans/fabric-vnext/TODO.md)
- [memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
- [memory-and-streaming/README.md](../plans/memory-and-streaming/README.md)
- [memory-and-streaming/TODO.md](../plans/memory-and-streaming/TODO.md)
- [model-acquisition/README.md](../plans/model-acquisition/README.md)
- [model-acquisition/TODO.md](../plans/model-acquisition/TODO.md)
- [model-execution/README.md](../plans/model-execution/README.md)
- [model-execution/TODO.md](../plans/model-execution/TODO.md)
- [model-execution/archive/populated-hip-serving/TODO.md](../archive/2026-q4/plans/populated-hip-serving/TODO.md)
- [multimodal/TODO.md](../plans/multimodal/TODO.md)
- [numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)
- [numerics-and-context/CORRECTNESS_POLICY.md](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
- [numerics-and-context/TODO.md](../plans/numerics-and-context/TODO.md)
- [pipeline-composition/FORMATS.md](../plans/pipeline-composition/FORMATS.md)
- [pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)
- [pipeline-composition/README.md](../plans/pipeline-composition/README.md)
- [pipeline-composition/REGIONS_AND_PROFILES.md](../plans/pipeline-composition/REGIONS_AND_PROFILES.md)
- [pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md)
- [pipeline-composition/STRUCTURE_AND_NAMING.md](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md)
- [pipeline-composition/TODO.md](../plans/pipeline-composition/TODO.md)
- [platform-and-release/TODO.md](../plans/platform-and-release/TODO.md)
- [programmable-service/API_AND_PROTOCOLS.md](../plans/programmable-service/API_AND_PROTOCOLS.md)
- [programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
- [programmable-service/IMPLEMENTATION_PHASES.md](../plans/programmable-service/IMPLEMENTATION_PHASES.md)
- [programmable-service/README.md](../plans/programmable-service/README.md)
- [programmable-service/README_PROPOSAL.md](../plans/programmable-service/README_PROPOSAL.md)
- [programmable-service/TODO.md](../plans/programmable-service/TODO.md)
- [qwen-parity/API_ROUTE_FRONTIER.csv](../plans/qwen-parity/API_ROUTE_FRONTIER.csv)
- [qwen-parity/CLI_OPTION_FRONTIER.csv](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv)
- [serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)
- [serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md)
- [serving-and-speculation/FUSED_GPU_BATCHING.md](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)
- [serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md)
- [serving-and-speculation/README.md](../plans/serving-and-speculation/README.md)
- [serving-and-speculation/TODO.md](../plans/serving-and-speculation/TODO.md)

### .agents/prior-art (12 paths)

- [ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md](prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md)
- [ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)
- [ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md)
- [COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md](prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md)
- [DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md](../plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md)
- [FINAL_ARCHITECTURE_REVIEW_2026-10-12.md](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md)
- [GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md](../plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md)
- [MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md](prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md)
- [PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md)
- [RESEARCH_SOURCE_ATLAS.md](prior-art/RESEARCH_SOURCE_ATLAS.md)
- [SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md](../plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md)
- [VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md](../plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md)

### .agents/research (24 paths)

- [EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md](../plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md)
- [GEMMA4_FAMILY_CONTRACTS_2026-10-16.md](../plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md)
- [GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md](../plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md)
- [HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md](../plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md)
- [INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md](../plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md)
- [MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md](../plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md)
- [MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md](../plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md)
- [MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md](../plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md)
- [MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md](../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md)
- [NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md](../plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md)
- [PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md](../plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md)
- [QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md](../plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md)
- [README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md](../research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md)
- [SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md](prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md)
- [SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md](../plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md)
- [STRIX_HALO_OPTIMIZATION_DOSSIER.md](prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md)
- [VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md](../plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md)
- [multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md](../plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md)
- [multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md](../plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md)
- [multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md](../plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md)
- [multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md](../plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md)
- [multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md](../plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md)
- [multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md](../plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md)
- [multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md](../plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md)

### docs (13 paths)

- [CLI.md](../../docs/CLI.md)
- [DEVELOPMENT.md](../../docs/DEVELOPMENT.md)
- [ENGINEERING_SPECIFICATION.md](../../docs/ENGINEERING_SPECIFICATION.md)
- [OPENAI.md](../../docs/OPENAI.md)
- [PUBLICATION_AND_REVIEW_CHECKLIST.md](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md)
- [README.md](../../docs/README.md)
- [REFERENCES.md](../../docs/REFERENCES.md)
- [WHITEPAPER.md](../../docs/WHITEPAPER.md)
- [architecture-overview.svg](../../docs/architecture-overview.svg)
- [model-benchmarks.svg](../../docs/model-benchmarks.svg)
- [screenshots/README.md](../../docs/screenshots/README.md)
- [screenshots/cli.png](../../docs/screenshots/cli.png)
- [screenshots/web.png](../../docs/screenshots/web.png)

### New recovery documents (this documentation checkpoint)

- [FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md)
- [ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md](NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md)
- [RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch)

Navigation pointers: [CURRENT_HANDOFF](CURRENT_HANDOFF.md), [plan rulebook](../plans/README.md), [owning model-execution TODO](../plans/model-execution/TODO.md). This new snapshot does not modify the older packs or historical Git objects.
