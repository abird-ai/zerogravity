# ZeroGravity — exact history, design inventory and open-work concordance

7 December 2026 · source cutoff `0bb9a5a7f48c67fc13f23d9195ee0b77aeb8c03f`.

Companion to the [full handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md) and [starting prompt](NEXT_AGENT_2026-12-07_STAGGERED_KV.md). Navigation snapshot only, not a second queue. Read the main body first. Live source, tests and owner plans remain authoritative. The new docs batch is excluded from the source-cutoff counts.

## A. Exact eleven-commit continuation

The retained graph contains 1,189 reachable commits. The [6 Dec handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md#appendix-a-exact-continuation-after-the-3-dec-source) has the earlier 109-commit bridge; earlier ledgers are mapped in the new main §3. Every commit after 6cab5d4e is below, chronological, with full hash and changed paths. Read git show <sha> for original patch and owner-plan delta, and main §6 for the corresponding baseline/evidence sections. The earlier documentation-only landing is included.

### 1179. docs: hand off design through ROCm cached decode

- Commit: `5f3147621fe5807a63dddc074a54d34cdc1ba75d`
- Committed: 2026-12-06T18:05:01+08:00

- `M` — `.agents/docs/CURRENT_HANDOFF.md`
- `A` — `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md`
- `A` — `.agents/docs/NEXT_AGENT_2026-12-06_CACHED_DECODE.md`
- `M` — `.agents/plans/README.md`
- `M` — `.agents/plans/TODO.md`

### 1180. docs(rocm): screen row-merged projection arithmetic on gfx1151

- Commit: `b79cd0523b639ea91da63aebb0f94b7a7a2100c4`
- Committed: 2026-12-06T10:49:59Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`

### 1181. docs(rocm): record paired placement qualification and serving comparison

- Commit: `f5bd5d0cb8457082037ef5cff89392fdecf2a008`
- Committed: 2026-12-06T11:30:54Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`

### 1182. feat(hip): retain full-K packed WMMA and close projection qualification

- Commit: `da1443da088fc76f89734979edc4c2b7ef03fbfa`
- Committed: 2026-12-06T13:03:03Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`
- `M` — `crates/zerogravity-gpu/src/bf16_projection_kernel/tests.rs`
- `M` — `crates/zerogravity-gpu/src/hip/wmma.hip`
- `M` — `crates/zerogravity-gpu/src/hip/wmma.rs`
- `M` — `crates/zerogravity-gpu/src/hip/wmma/tests.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/compact_ffn_tests.rs`
- `M` — `crates/zerogravity/tests/qwen_hip_sdk.rs`
- `M` — `crates/zerogravity/tests/support/qwen_hip_population.rs`

### 1183. perf(hip): retain measured full-K decode integration and direct widening

- Commit: `adee59eb0f41b910336f8ca6ac71ef46055bacd4`
- Committed: 2026-12-06T14:34:50Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`
- `M` — `crates/zerogravity-gpu/src/hip/wmma.hip`
- `M` — `crates/zerogravity-gpu/src/hip/wmma.rs`
- `M` — `crates/zerogravity-gpu/src/hip/wmma/tests.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`

### 1184. perf(hip): select full-K projections on qualified stock runtime closure

- Commit: `9ff56b978431f86726d4fd79a8f8f683c83dd2bf`
- Committed: 2026-12-06T15:43:28Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`
- `M` — `Cargo.lock`
- `M` — `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- `M` — `crates/zerogravity-gpu/vendor/cubecl-hip/Cargo.toml`
- `M` — `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas.rs`
- `A` — `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs`
- `M` — `crates/zerogravity/src/builtins/text/qwen_source/load/ragged_decode_tests.rs`

### 1185. perf(hip): retain full-K fused gate-up primitive without selection

- Commit: `8f5daa0867da14bafb699113c4749b86ca81adbb`
- Committed: 2026-12-06T16:14:16Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`
- `M` — `crates/zerogravity-gpu/src/hip/wmma.rs`
- `A` — `crates/zerogravity-gpu/src/hip/wmma_gate_up.hip`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/compact_ffn_tests.rs`

### 1186. perf(hip): extend qualified full-K decode projection coverage

- Commit: `d87d9aee9baa3f2fc1dd60beb6a340f8ba779ab0`
- Committed: 2026-12-06T16:49:30Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`
- `M` — `crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- `M` — `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs`

### 1187. perf(hip): select vectorized full-K vocabulary projection

- Commit: `88962411279dd1c7e4813fad002c0697e3e93170`
- Committed: 2026-12-06T18:04:59Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`
- `M` — `crates/zerogravity-gpu/src/hip/wmma.rs`
- `M` — `crates/zerogravity-gpu/src/hip/wmma/tests.rs`
- `A` — `crates/zerogravity-gpu/src/hip/wmma_vectorized.hip`
- `M` — `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/compact_ffn_tests.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- `M` — `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs`

### 1188. perf(hip): retain exact attention and GDN head fusion primitives

- Commit: `5ce51324821051c63b6874584f3d8a5eebe1b1aa`
- Committed: 2026-12-07T00:14:51Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution.rs`
- `A` — `crates/zerogravity-gpu/src/resident_program/text_execution/rotary_tests.rs`
- `M` — `crates/zerogravity-gpu/src/source_activation.rs`
- `M` — `crates/zerogravity-gpu/src/source_attention/rows.rs`
- `A` — `crates/zerogravity-gpu/src/source_attention/rows/rotary.rs`
- `M` — `crates/zerogravity-gpu/src/source_gdn/recurrent.rs`
- `A` — `crates/zerogravity-gpu/src/source_gdn/recurrent/head.rs`
- `A` — `crates/zerogravity-gpu/src/source_gdn/recurrent/head/tests.rs`
- `M` — `crates/zerogravity-gpu/src/source_rms/kernels.rs`
- `M` — `crates/zerogravity-gpu/src/source_rotary/kernels.rs`

### 1189. perf(hip): retain exact staggered sibling projection pair

- Commit: `0bb9a5a7f48c67fc13f23d9195ee0b77aeb8c03f`
- Committed: 2026-12-07T00:46:13Z

- `M` — `.agents/docs/CURRENT_BASELINE.md`
- `M` — `.agents/plans/model-execution/TODO.md`
- `M` — `crates/zerogravity-gpu/src/hip/wmma.rs`
- `M` — `crates/zerogravity-gpu/src/hip/wmma/tests.rs`
- `A` — `crates/zerogravity-gpu/src/hip/wmma_staggered.hip`
- `M` — `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- `M` — `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- `M` — `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs`

## B. Original-history preservation and verified intervals

All interval-end counts and adjacent ancestry relationships checked with Git. Single reachable root: `be95424837deb7919adf34503db71d27d3ad3adb`. Counts establish coverage of the reachable graph, not recovery of the earlier rewritten graph.

| Inclusive ordinals | End | Cumulative count | Exact record |
|---|---|---:|---|
| 1–939 | `05c54e5d` | 939 | [27 Nov OA-7D, Appendix C](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md) |
| 940–961 | `683ac065` | 961 | [30 Nov history, Appendix B earlier bridge](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md) |
| 962–1000 | `b262daba` | 1000 | [29 Nov pack, Appendix B](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md) |
| 1001–1001 | `f9368ec1` | 1001 | [29 Nov MCP recovery](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md) |
| 1002–1022 | `e98a6637` | 1022 | [30 Nov history, Appendix B first 21](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md) |
| 1023–1023 | `196f5e05` | 1023 | [30 Nov recovered transfer](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md) |
| 1024–1069 | `7318982e` | 1069 | [3 Dec history, §B](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md) |
| 1070–1178 | `6cab5d4e` | 1178 | [6 Dec Appendix A](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md#appendix-a-exact-continuation-after-the-3-dec-source) |
| 1179–1189 | `0bb9a5a7` | 1189 | [Appendix A above](#a-exact-eleven-commit-continuation) |

The original retired October records remain in Git. Each of the following blobs was checked on L5:

| Historical object | Bytes |
|---|---:|
| `1b761119:.agents/plans/DECISION_REGISTER.md` | 107,297 |
| `1a22597d:.agents/docs/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md` | 377,070 |
| `7e61cb63:.agents/prior-art/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md` | 51,878 |
| `7e61cb63:.agents/prior-art/DESIGN_EVOLUTION_V3_SNAPSHOT.md` | 80,189 |
| `7e61cb63:.agents/research/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md` | 2,796,909 |

Read with `git show <rev>:<path>` without restoring retired files/checkouts. The 17 Oct handoff contains the correction and precise recovery boundary; the 15 Oct aggregate contains 94 nested source sections, 13 appendices and three shared snapshots. The original 33-node pre-rewrite graph, later 129/191-section aggregates, complete 70 deleted-report set and exact H15 title remain unrecovered; no missing records were fabricated. Main §3 and earlier packs preserve surviving detail.

## C. All owning plan directories and exact open-work recovery

[Live queue](../plans/TODO.md) · [rulebook](../plans/README.md). Ten active, two icebox, one closed transition, three unqueued. Main §10 explains ownership and current priorities. The counts below are literal open/active/blocked bullet markers in each TODO, including historical scopes; not a task count or a new queue. Read each linked TODO in context. For immutable source-cutoff text, use `git show 0bb9a5a7f48c67fc13f23d9195ee0b77aeb8c03f:<path>`. The 3 Dec companion preserves earlier extracts; the eleven new commits preserve every newer model-execution plan delta.

| Plan | Queue at cutoff | Tracked files | TODO / literal marker count (open/active/blocked) |
|---|---|---:|---|
| [cli-device-routing](../plans/cli-device-routing/) | Active `[~]` | 2 | [TODO](../plans/cli-device-routing/TODO.md) — 66/1/0 |
| [cli-ux](../plans/cli-ux/) | Unqueued | 3 | Specification only; see inventory |
| [cpu-gpu-optimization](../plans/cpu-gpu-optimization/) | Active `[~]` | 6 | [TODO](../plans/cpu-gpu-optimization/TODO.md) — 64/7/0 |
| [distributed-execution](../plans/distributed-execution/) | Icebox `[ ]` | 1 | [TODO](../plans/distributed-execution/TODO.md) — 12/0/0 |
| [fabric-vnext](../plans/fabric-vnext/) | Unqueued — explicit hold | 7 | [TODO](../plans/fabric-vnext/TODO.md) — 42/0/0 |
| [fabric-vnext-transition](../plans/fabric-vnext-transition/) | Closed `[x]` | 12 | [TODO](../plans/fabric-vnext-transition/TODO.md) — 13/0/0 |
| [memory-and-streaming](../plans/memory-and-streaming/) | Active `[~]` | 3 | [TODO](../plans/memory-and-streaming/TODO.md) — 26/8/0 |
| [model-acquisition](../plans/model-acquisition/) | Active `[~]` | 2 | [TODO](../plans/model-acquisition/TODO.md) — 20/0/0 |
| [model-execution](../plans/model-execution/) | Active `[~]` | 3 | [TODO](../plans/model-execution/TODO.md) — 76/4/1 |
| [multimodal](../plans/multimodal/) | Icebox `[ ]` | 1 | [TODO](../plans/multimodal/TODO.md) — 27/0/0 |
| [numerics-and-context](../plans/numerics-and-context/) | Active `[~]` | 3 | [TODO](../plans/numerics-and-context/TODO.md) — 47/2/0 |
| [pipeline-composition](../plans/pipeline-composition/) | Active `[~]` | 7 | [TODO](../plans/pipeline-composition/TODO.md) — 54/0/1 |
| [platform-and-release](../plans/platform-and-release/) | Active `[~]` | 1 | [TODO](../plans/platform-and-release/TODO.md) — 19/0/0 |
| [programmable-service](../plans/programmable-service/) | Active `[ ]` | 6 | [TODO](../plans/programmable-service/TODO.md) — 51/0/0 |
| [qwen-parity](../plans/qwen-parity/) | Unqueued | 2 | Specification only; see inventory |
| [serving-and-speculation](../plans/serving-and-speculation/) | Active `[ ]` | 6 | [TODO](../plans/serving-and-speculation/TODO.md) — 56/2/0 |

For a literal audit of every open marker, including outside Uncommitted:

    git grep -nE '^[[:space:]]*[-*] \[[ ~!]\]' 0bb9a5a7f48c67fc13f23d9195ee0b77aeb8c03f -- .agents/plans/

For later changes inspect git log --oneline 0bb9a5a7f48c67fc13f23d9195ee0b77aeb8c03f..HEAD and git diff 0bb9a5a7f48c67fc13f23d9195ee0b77aeb8c03f..HEAD -- .agents/plans .agents/docs. Do not copy historical markers into a new live queue. Historical closed labels accepted-baseline (6d74f76) and handoff-cleanup (bfe672c) are not reachable commit references; historical-records (9239719) is.

## D. Complete tracked document inventory at source cutoff

Every tracked path under .agents/docs, .agents/plans, .agents/prior-art, .agents/research and docs (including non-Markdown inventories and archives), from exact source-cutoff git ls-tree. Public specifications and prior-art stay at their original authoritative paths. New navigation documents linked above. Historical prompts are not live instructions.

### .agents/docs (76 paths)

- [.agents/docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)
- [.agents/docs/ASYNC_RESOURCE_COMMAND_IR.md](ASYNC_RESOURCE_COMMAND_IR.md)
- [.agents/docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md](COMPOSITION_AND_EXTENSION_CONTRACTS.md)
- [.agents/docs/COST_MODEL_AND_AUTOTUNING.md](COST_MODEL_AND_AUTOTUNING.md)
- [.agents/docs/CURRENT_BASELINE.md](CURRENT_BASELINE.md)
- [.agents/docs/CURRENT_HANDOFF.md](CURRENT_HANDOFF.md)
- [.agents/docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)
- [.agents/docs/DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)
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
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)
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
- [.agents/docs/NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md](NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md)
- [.agents/docs/NEXT_AGENT_2026-12-06_CACHED_DECODE.md](NEXT_AGENT_2026-12-06_CACHED_DECODE.md)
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

### .agents/plans (77 paths)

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
- [.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)
- [.agents/plans/fabric-vnext/HANDOFF.md](../plans/fabric-vnext/HANDOFF.md)
- [.agents/plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)
- [.agents/plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
- [.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)
- [.agents/plans/fabric-vnext/README.md](../plans/fabric-vnext/README.md)
- [.agents/plans/fabric-vnext/TODO.md](../plans/fabric-vnext/TODO.md)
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

### .agents/prior-art (12 paths)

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

### .agents/research (24 paths)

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

### docs (12 paths)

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

## E. Scope and maintenance

No implementation, runtime, model, configuration, lockfile, user README, old handoff body, baseline measurements or owning plan checklist changed. Only latest navigation pointers advanced. Archives preserve available evidence, not a promise of removed scratch paths, external CI artifacts or missing pre-rewrite records. Check new live state before any execution. The host admission blocker and independent CUDA 27B gap are in main §§4, 8–10.
