# ZeroGravity — history, design inventory and open-work concordance

**8 December 2026 · source cutoff `06516294c1a4f5ab653500da5688a41bbad34a45`**

Read the [comprehensive handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md) for original design, selected
runtime, measured performance, rejected alternatives and next unit.
This companion is a navigation index over existing records, not another
plan, fixture inventory or mandatory evidence format. Every older
historical interval is retained in its original file. The current
`main` source, owner TODOs and executed results govern continuation.

## A. Exact thirteen-commit continuation

The earlier [7 Dec companion](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)
ends at ordinal 1189 (0bb9a5a7); the thirteen following commits are below.
Changed paths are the exact tracked changes, not an inference from
conversation. Use `git show <sha>` for full patches, decisions and
original tests. The latest accepted measurements are in
[CURRENT_BASELINE](CURRENT_BASELINE.md). No missing interval is filled
with invented commit IDs.

### 1190. `926fabef` — docs: hand off ROCm weight optimization and staggered K/V qualification

Full source reference: `926fabefb5154abd7ab784a9e0d884b165943aca`.

- M · `.agents/docs/CURRENT_HANDOFF.md`
- A · `.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md`
- A · `.agents/docs/NEXT_AGENT_2026-12-07_STAGGERED_KV.md`
- A · `.agents/docs/ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/TODO.md`

### 1191. `ce83ffdb` — perf(hip): select qualified staggered K/V projection pair

Full source reference: `ce83ffdbbc07428539f391a5b530421fadd37101`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`

### 1192. `0e773b08` — perf(hip): select exact native cached GDN recurrence

Full source reference: `0e773b08f56017ff869fce8b038ee8e26b626d32`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/hip.rs`
- A · `crates/zerogravity-gpu/src/hip/gdn.hip`
- A · `crates/zerogravity-gpu/src/hip/gdn.rs`
- A · `crates/zerogravity-gpu/src/hip/gdn/tests.rs`
- A · `crates/zerogravity-gpu/src/hip/raw.rs`
- M · `crates/zerogravity-gpu/src/hip/wmma.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/math.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/recurrent.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/recurrent/tests.rs`

### 1193. `686720c5` — perf(hip): select vectorized full-K projection tiles

Full source reference: `686720c53f82a0f6d35327324c7ff28b230e83e8`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/hip/wmma.rs`
- M · `crates/zerogravity-gpu/src/hip/wmma/tests.rs`
- M · `crates/zerogravity-gpu/src/hip/wmma_vectorized.hip`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/compact_ffn_tests.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`

### 1194. `56ba9e7c` — perf(hip): compact prefill regions and private GDN states

Full source reference: `56ba9e7c1fd627f9cd93c59b08a0fe5a3c2edd2e`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cohort/projections.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/math.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/math/cohort_gdn.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/chunk/execution.rs`

### 1195. `0bc30b85` — perf(hip): select exact ordered QKV and direct RMS regions

Full source reference: `0bc30b8570625f0ce79789666f44ae5d28676dac`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/hip.rs`
- M · `crates/zerogravity-gpu/src/hip/gdn.hip`
- M · `crates/zerogravity-gpu/src/hip/gdn.rs`
- A · `crates/zerogravity-gpu/src/hip/ordered.hip`
- A · `crates/zerogravity-gpu/src/hip/ordered_rows.hip`
- A · `crates/zerogravity-gpu/src/hip/ordered_rows.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/math.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/chunk.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/chunk/execution.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/chunk/normalization.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/chunk/normalization/tests.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/chunk/normalization/tests/gram_decay.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/chunk/prepared.rs`
- M · `crates/zerogravity-gpu/src/source_rms/region.rs`

### 1196. `3041e585` — perf(hip): share embedding and projection workgroup grids

Full source reference: `3041e5857dd8966e04efffde542b80012f44e074`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/hip/wmma.rs`
- M · `crates/zerogravity-gpu/src/hip/wmma/tests.rs`
- M · `crates/zerogravity-gpu/src/hip/wmma_vectorized.hip`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection/projection_pair/tests.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`

### 1197. `081ac730` — perf(hip): share rotary and private member attention regions

Full source reference: `081ac7305011e568793f70d867e1b015b9a06d2b`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/hip/ordered_rows.hip`
- M · `crates/zerogravity-gpu/src/hip/ordered_rows.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cohort/attention.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/rotary_tests.rs`
- M · `crates/zerogravity-gpu/src/source_attention/rows/member_kernels.rs`
- M · `crates/zerogravity-gpu/src/source_attention/rows/members.rs`
- M · `crates/zerogravity-gpu/src/source_attention/rows/prepared.rs`
- M · `crates/zerogravity-gpu/src/source_attention/rows/tests_active/cached.rs`

### 1198. `f93da04d` — perf(hip): pack normalization and gated projection edges

Full source reference: `f93da04d25049f614aa28b01959cf04ca04b045a`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/hip/ordered_rows.hip`
- M · `crates/zerogravity-gpu/src/hip/ordered_rows.rs`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cohort.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cohort/gdn.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cohort/projections.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/layout.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/math.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/math/cohort_gdn.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/recurrent/head/tests.rs`
- M · `crates/zerogravity-gpu/src/source_rms/region.rs`

### 1199. `a127cef6` — perf(hip): stream full-K medium projection operands

Full source reference: `a127cef6a024b67fd3531e003f508682ff5ef6c6`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/hip/wmma.rs`
- M · `crates/zerogravity-gpu/src/hip/wmma/tests.rs`
- M · `crates/zerogravity-gpu/src/hip/wmma_vectorized.hip`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/compact_ffn_tests.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`

### 1200. `75827004` — perf(hip): admit pitched tied vocabulary projections

Full source reference: `75827004a032f70ee2e3da849d9432510cc5c273`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/hip/native.rs`
- M · `crates/zerogravity-gpu/src/resident_inference/resident_text.rs`
- M · `crates/zerogravity-gpu/src/resident_leases/resident_matrix/view.rs`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection/compact_ffn.rs`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection/projection_pair/tests.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/execute.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`

### 1201. `4ea53319` — perf(hip): tile ordered paired FP32 prefill products

Full source reference: `4ea5331959bdb773b41ba83e133301e70fd47425`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/hip.rs`
- A · `crates/zerogravity-gpu/src/hip/small_dense.hip`
- A · `crates/zerogravity-gpu/src/hip/small_dense.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/layout.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/math.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- M · `crates/zerogravity-gpu/src/source_gdn/chunk/execution.rs`
- M · `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas.rs`
- M · `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs`

### 1202. `06516294` — perf(hip): reuse vectorized projections across narrow prefill

Full source reference: `06516294c1a4f5ab653500da5688a41bbad34a45`.

- M · `.agents/docs/CURRENT_BASELINE.md`
- M · `.agents/plans/README.md`
- M · `.agents/plans/model-execution/TODO.md`
- M · `crates/zerogravity-gpu/src/resident_program/bf16_projection.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/cold.rs`
- M · `crates/zerogravity-gpu/src/resident_program/text_execution/prepared.rs`
- M · `crates/zerogravity-gpu/vendor/cubecl-hip/src/rocblas/full_k.rs`

## B. Original-history preservation and verified intervals

The first source ancestor is be95424837deb7919adf34503db71d27d3ad3adb
(13 Oct); design begins before it. Read [10 Oct master plan](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md),
[original design requirements](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md),
and the [17 Oct recovered handoff](#b1-historical-objects), not the
historical queue as fresh authorization.

| Reachable ordinal interval | Last commit | Existing exact record |
|---|---|---|
| 1–939 | 05c54e5d | [27 Nov OA-7D Appendix C](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md) |
| 940–961 | 683ac065 | [30 Nov history Appendix B, Earlier bridge](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md) |
| 962–1000; 1001 | b262daba; f9368ec1 | [29 Nov Appendix B and MCP recovery](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md) |
| 1002–1022; 1023 | e98a6637; 196f5e05 | [30 Nov companion Appendix B plus recovered transfer](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md) |
| 1024–1069 | 7318982e | [3 Dec companion §B](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md) |
| 1070–1178 | 6cab5d4e | [6 Dec handoff Appendix A](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md) |
| 1179–1189 | 0bb9a5a7 | [7 Dec companion §A](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md) |
| 1190–1202 | 06516294 | §A above |

The interval counts at the listed ends were re-read on 8 Dec; 1202
reachable commits cover the current graph, excluding the forthcoming
documentation commit. Earlier packs preserve prior verified ledgers.
Git history records source authorship and actual deltas; uncommitted
experiments are represented by the recorded decisions and measured
scope, not a fictional commit sequence. The current last recorded
published boundary 9ff56b97 contains 1184 reachable commits.

### B1. Historical objects

The following exact Git objects were revalidated readable at recovery.
They retain the original decisions, proposals, open questions and
historical test/source sections, including material retired from the
working tree. Read them in place rather than restoring an old checkout.

- `git show 1b761119:.agents/plans/DECISION_REGISTER.md` — 107,297 bytes.
- `git show 1a22597d:.agents/docs/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md` — 377,070 bytes.
- `git show 7e61cb63:.agents/prior-art/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md` — 51,878 bytes.
- `git show 7e61cb63:.agents/prior-art/DESIGN_EVOLUTION_V3_SNAPSHOT.md` — 80,189 bytes.
- `git show 7e61cb63:.agents/research/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md` — 2,796,909 bytes.

The October 17 recovery preserves the original 70 user decisions,
96 proposals, 74 questions, 94 nested historical source sections,
and 13 appendices/three shared snapshots. It could not recover the
rewritten 33-node Git graph, later 129/191-source H4 aggregates, all
70 deleted reports or H15's exact title/evidence. These limits are
unchanged; the main handoff §3 explains the recovery. No claim of
verbatim completeness of unavailable early transcripts.

### B2. Earlier checkpoints and full specifications

All original design and intermediate handoffs remain listed in §D,
including vision/master plan, semantic and physical contracts,
multimodal refinements, engineering specifications, research/critique,
prior-art decisions, phase/qualification plans and the original
platform/product and programmable-stack histories. The [30 Nov
companion](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
and [3 Dec companion](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)
retain the earlier classified document map and complete owner history
extracts. The new main §§2–4 includes their essential semantics and
scope. Do not treat an old prompt, proposed API or finite acceptance
cell as an implemented/general capability.

## C. Every owning plan and complete open-work recovery

Read [plan rulebook](../plans/README.md), [current queue](../plans/TODO.md),
[delivery order](../plans/FULL_IMPLEMENTATION_PLAN.md#delivery-order)
and main §10. Ten Active owners @pvl, two Icebox, one closed plan
directory and three unqueued directories. The links below point at the
whole original file, including all TODOs outside Uncommitted and all
accepted/rejected scope. Literal marker counts include historical
items; they are not a new task count, acceptance claim or priority.
The immutable source-cutoff versions remain available through
`git show 06516294:<path>`; new work belongs in the live owner.

| Plan | Queue | Tracked paths | TODO / literal open / active / blocked |
|---|---|---:|---|
| [cli-device-routing](../plans/cli-device-routing/) | Active `[~]` | 2 | [TODO](../plans/cli-device-routing/TODO.md) — 66/1/0 |
| [cli-ux](../plans/cli-ux/) | Unqueued | 3 | Specification only; see §D |
| [cpu-gpu-optimization](../plans/cpu-gpu-optimization/) | Active `[~]` | 6 | [TODO](../plans/cpu-gpu-optimization/TODO.md) — 64/7/0 |
| [distributed-execution](../plans/distributed-execution/) | Icebox `[ ]` | 1 | [TODO](../plans/distributed-execution/TODO.md) — 12/0/0 |
| [fabric-vnext](../plans/fabric-vnext/) | Unqueued — explicit hold | 7 | [TODO](../plans/fabric-vnext/TODO.md) — 42/0/0 |
| [fabric-vnext-transition](../plans/fabric-vnext-transition/) | Closed `[x]` | 12 | [TODO](../plans/fabric-vnext-transition/TODO.md) — 13/0/0 |
| [memory-and-streaming](../plans/memory-and-streaming/) | Active `[~]` | 3 | [TODO](../plans/memory-and-streaming/TODO.md) — 26/8/0 |
| [model-acquisition](../plans/model-acquisition/) | Active `[~]` | 2 | [TODO](../plans/model-acquisition/TODO.md) — 20/0/0 |
| [model-execution](../plans/model-execution/) | Active `[~]` | 3 | [TODO](../plans/model-execution/TODO.md) — 76/4/0 |
| [multimodal](../plans/multimodal/) | Icebox `[ ]` | 1 | [TODO](../plans/multimodal/TODO.md) — 27/0/0 |
| [numerics-and-context](../plans/numerics-and-context/) | Active `[~]` | 3 | [TODO](../plans/numerics-and-context/TODO.md) — 47/2/0 |
| [pipeline-composition](../plans/pipeline-composition/) | Active `[~]` | 7 | [TODO](../plans/pipeline-composition/TODO.md) — 54/0/1 |
| [platform-and-release](../plans/platform-and-release/) | Active `[~]` | 1 | [TODO](../plans/platform-and-release/TODO.md) — 19/0/0 |
| [programmable-service](../plans/programmable-service/) | Active `[ ]` | 6 | [TODO](../plans/programmable-service/TODO.md) — 51/0/0 |
| [qwen-parity](../plans/qwen-parity/) | Unqueued | 2 | Specification only; see §D |
| [serving-and-speculation](../plans/serving-and-speculation/) | Active `[ ]` | 6 | [TODO](../plans/serving-and-speculation/TODO.md) — 56/2/0 |

For a literal full audit of all open/active/blocked markers and surrounding
text at this source cutoff:

    git grep -nE '^[[:space:]]*[-*] \[[ ~!]\]' 06516294 -- .agents/plans/
    git show 06516294:.agents/plans/model-execution/TODO.md
    git diff 06516294..HEAD -- .agents/plans .agents/docs
    git log --oneline 06516294..HEAD

The last two commands reveal newer changes; no reset or restore.
Current ROCm next work is submission and first-token/singleton latency,
not the old disabled staggered-pair step. On 06516294 the entire
13-phase gate passed and the predecessor's two pending phases closed.
Independent CUDA27B, contexts and desktop scope remain with the
original owners. Historical closed labels accepted-baseline (6d74f76)
and handoff-cleanup (bfe672c) are not reachable commit references;
historical-records (9239719) is. Older snapshots contain dated “next”
and “blocked” language; read newer closeouts before acting.

## D. Complete tracked document inventory at source cutoff

All files under the five tracked documentation roots are enumerated
below, including CSV inventories and historical plan archives.
Links resolve to the repository; `git show 06516294:<path>` recovers
their exact source-cutoff bytes even if a newer edit moves them.
These three new handoff files are added after the cutoff and are
intentionally not included in the inventory count.

### .agents/docs (79 paths)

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
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)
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
- [.agents/docs/NEXT_AGENT_2026-12-07_STAGGERED_KV.md](NEXT_AGENT_2026-12-07_STAGGERED_KV.md)
- [.agents/docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md](NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [.agents/docs/OPERATOR_AND_FUSION_CATALOG.md](OPERATOR_AND_FUSION_CATALOG.md)
- [.agents/docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md](PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [.agents/docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [.agents/docs/ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)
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

## E. Maintenance and scope

This snapshot is a user-requested comprehensive navigation record.
The live queue, source and original contracts remain authoritative.
Do not use this companion as a new test or evidence-management
system, regenerate it after each helper, or duplicate the owner
TODOs. New implementation goes into the existing main checkout with
a coherent signed checkpoint and actual validation; update the
original owning plan and baseline. A later requested comprehensive
handoff can extend the exact history interval without rewriting it.
No source or GPU changes, release, deployment or remote push in this
documentation recovery.
