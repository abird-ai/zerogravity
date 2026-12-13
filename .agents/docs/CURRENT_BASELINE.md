# Current performance baseline

Reconciled 13 December 2026, latest accepted runtime: H4 feasible
idle SSD placement, descended from `e7c448e5`.
This is the measured-result entrance, not a second handoff or priority
queue. See the [current handoff](CURRENT_HANDOFF.md) and
[full plan](../plans/FULL_IMPLEMENTATION_PLAN.md).

## Current selected lane: native HIP prefix retention

Original BF16 Qwen3.5 0.8B/2B; exact scoped Reference64 canonical
prefill and opt-in local tiers. Kernel campaign remains parked
(`6a0bf4eb`). [H4 measured placement and pressure report](../plans/memory-and-streaming/evidence/ROCM_SIZE_AWARE_PLACEMENT_2026-12-13.md):

| Model | Mixed FIFO/LRU steps | Long revisit FIFO/LRU TTFT | Feasible spill trace wall old/new |
| --- | ---: | ---: | ---: |
| 0.8B | 58957/42573 | 7976.771/48.646ms | 26.951/27.183s |
| 2B | 58726/42342 | 13260.064/106.878ms | 44.516/44.666s |

Mixed26/26 and placement20/20 paired outputs exact; eight serving
lifetimes retire. Both models save16384 steps with LRU at equal mixed
capacity. Eight actual page-pressure arms: independent singleton costs320
vs254 replay tokens, shared ancestor192 vs254. Keep cold pressure
selection. Idle spill feasibility fix reduces occupied pages3168→2412
at equal six entries/work and budgets (94.5MiB available capacity);
host44613632→121874432B, SSD0→22216704B. Single-trace wall +0.86%/+0.34%;
not freed VRAM, net UMA saving or throughput gain. Both physical
guards and all13 final-source workspace phases pass.
Next: measured recompute-value replacement with surviving compatible
frontiers and actual backing fit.

Prior H3e conservative idle restore qualification:

| Model | Previous idle SSD TTFT | Nearby resident TTFT | Executed steps | SSD restores |
| --- | ---: | ---: | ---: | ---: |
| 0.8B | 146.828ms | 63.798ms | 132→196 | 1→0 |
| 2B | 160.356ms | 130.669ms | 74→138 | 1→0 |

Same actual HTTP prefix 8197 and shorter request8145, shared aligned8128.
Six entries, resident target2, RAM128MiB/SSD512MiB, context18432,
active/cohort8, device24GiB/host16GiB. 12/12 matched outputs exact,
188/188 full-logit and 68/68 all-state physical checks, real lifetime
guards and13/13 workspace phases. Single paired revisits; elapsed
0.8B1.795→1.701s, 2B1.795→2.163s. No statistical throughput or decode
gain claim. [Exact H3e report](../plans/memory-and-streaming/evidence/ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md).

Prior [three-tier study](../plans/memory-and-streaming/evidence/ROCM_THREE_TIER_POLICY_2026-12-13.md):
60/60 paired exact outputs, 120 requests/12 retired lifetimes; LRU saves
8192 steps in measured serial trace, expiry remains lazy, mixed live
RAM promotion can refuse. [Competing tier costs](../plans/memory-and-streaming/evidence/ROCM_TIER_FRONTIER_COSTS_2026-12-13.md):
physical 8K/16320, 180/180 full logits, 60/60 all-state checks;
resident64 wins, SSD512+ wins in measured scopes. No general crossover.
No default change, broader 27B/CUDA/extended/cached-vLLM qualification.

## Kernel performance and workload comparison

- [Current numeric grid, normalization and recovered larger cells](../plans/model-execution/evidence/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)
  contains actual per-model C1/C8 tables, original prompt families and
  source-bound partial/refused cells. Its selected earlier runtime
  and later measured scopes are explicit; not a fresh H4 uncached run.
- [Real-workload baseline](../plans/model-execution/evidence/ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md),
  [physical 0.8B C8 attribution](../plans/model-execution/evidence/ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md)
  and [complete execution history](../plans/model-execution/evidence/PERFORMANCE_HISTORY.md)
  retain selected and rejected experiments and exact original
  measurements, not competing instructions to resume historical work.
- Example extended comparison: original 2B C1 61440:16384, actual61441
  input, natural stop5446/5687 ZG/vLLM output. TTFT55.619s/36.985s,
  elapsed285.577s/1139.935s, raw19.0697/4.9889 tok/s.
  Estimated equal-total-output ratio3.8279x; only vLLM normalized to
  actual5446, one request/provider. Native 24GiB device/20GiB host,
  context81920 and16MiB wire. No actual full16384 output or independent
  distribution claim. Other Short/Medium/Long results include
  substantial TTFT and aggregate performance deficits. Do not
  generalize a single extended win.
- CUDA and Vulkan: use their actual scoped source/lifecycle and
  measurement records in the [model execution TODO](../plans/model-execution/TODO.md)
  and [optimization TODO](../plans/cpu-gpu-optimization/TODO.md).
  A historical NVIDIA graph or vLLM run is not current A1 parity.

The [workload tool policy](../../tools/serve-workloads/README.md) owns
13 numeric profiles, original frozen corpus and natural EOS. Optimize
Medium/Long/Extended; Short fixed-cost diagnostics. Separate actual
raw rate, TTFT and token timing from estimated equal-output rate.
Use current exact-source matched cells, not superseded 47:3 rates.
Keep unsupported, partial, failed and unrun scopes explicit.

## Evidence by owner

- [Model execution evidence](../plans/model-execution/evidence/) —
  actual baseline/history, attribution, candidate measurements and
  retained source/test artifacts, including rejected variants.
- [Serving evidence](../plans/serving-and-speculation/evidence/) —
  exact scoped resident prefix, canonical arithmetic and historical
  reuse qualification; original [serving checklist](../plans/serving-and-speculation/TODO.md).
- [Memory evidence](../plans/memory-and-streaming/evidence/) —
  native host images, physical pool retirement, local tier transfers,
  guards, placement economics and conservative restore selection;
  [local tier design](../plans/memory-and-streaming/LOCAL_PREFIX_TIERS.md).
- [Retired context](../archive/2026-q4/RETIRED_CONTEXT.md) — exact
  historical Git references for older handoffs, duplicate snapshots,
  plans and status, not additional live reading requirements.
