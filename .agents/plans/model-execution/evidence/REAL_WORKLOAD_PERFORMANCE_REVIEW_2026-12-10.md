# Real-workload performance policy and historical retest review — 10 Dec 2026

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

User direction: optimize for the real distribution of work, especially
Everyday, Standard, medium/extended, Long and beyond. Micro is primarily a
fixed-cost/launch/decode diagnostic; Short is a useful small-request guard,
not the target distribution. Prefer improvement across all regimes, but
accept modest small-prompt costs for measured gains or a clean qualified
foundation for longer contexts. If gains grow with context, pursue them.
Do not weigh tiny prompts and expensive contexts equally or invent a
traffic distribution. This complements the existing compounding rule,
not a waiver of numerical, ownership, admission or completion contracts.

Authority: [AGENTS.md](../../../../AGENTS.md),
[workload policy and generator](../../../../tools/serve-workloads/README.md),
[plan rulebook](../../README.md), and the
[owning X2 queue](../TODO.md#8-dec--host-prioritized-performance-revisit-queue).
This review explains why to revisit particular experiments; it is not a
second checklist, additional evidence scheme or a requirement to repeat
every historical experiment. Current runtime at review: 5bc2cb8a.

## 1. Benchmark decisions

| Profile | Nominal input/output cap | Purpose |
|---|---:|---|
| Micro | 32/8 | Fast fixed-cost diagnosis, tiny regression guard |
| Short | 128/128 | Small realistic request/decode feedback |
| Everyday | 1024/128 | Primary routine serving anchor |
| Standard | 2048/256 | Primary substantial-prompt anchor |
| Extended | 8192/256 | Bridge between 2K and 16K, context scaling |
| Long | 16384/256 | Long-context prefill, latency and throughput |
| Larger | 32K-scale and beyond | Explicit source-valid/admitted context studies |

The existing generator defaults to Everyday/Standard preparation; all six
profiles are available. Extended is new, but uses the same frozen real-text
corpus, original tokenizer and template. It fills the large previous gap
without requiring a new model or configured context beyond18432.
Actual offline generation on X2 with the retained original2B tokenizer
and corpus: both default and explicit profile commands pass. All six
profiles have eight distinct measured prompts plus a distinct warmup;
the five historical profiles' JSON, warmup bytes and manifest entries
are identical to the retained comparison corpus. Extended measured
counts8197/8180/8213/8251/8190/8177/8184/8188, warmup8166, cap256;
all fit18432 and the original sizing tolerance. This is corpus/tooling
validation, not new GPU or serving timing. No new dependency/model.
Micro/Short remain quick and explicit. Long may use an explicit smaller
output cap such as64 for bounded iteration; record actual counts, don't
silently mix caps. For decode and mixed arrivals, keep enough actual
generated tokens to observe sustained behavior; prefill-only/one-output
tests are not decode evidence. Compare actual C1 and target cohort, not
every width. Use the same prompt bytes, output caps, source, budgets,
numerical contract, observed physical shape and cache/warm policy in
matched native A/B; refresh optimized vLLM at meaningful milestones.
Retain natural EOS, actual output lengths and honest comparison scopes.
When a material prefill/context change is being selected, measure a
representative 1K/2K anchor and relevant 8K/16K cell(s). A longer-context
trend should be measured where it matters, not extrapolated from Micro.
Use quick cells during development; no compulsory full matrix per helper.

32K nominal input plus output and the existing +/-5% prompt sizing
tolerance cannot be guaranteed to fit today's32768 capacity. For a
32K-scale test either use an explicitly smaller real-text input with
output headroom, or extend the source-valid capacity/admission contract
under X2-11 first. Do not label a configured32K capacity with a 47-token
prompt as a 32K input benchmark. Additional real local corpus may be
needed for larger contexts; no synthetic padding/repeating tokens.
Do not treat 16K gains as measured evidence at 32K or beyond.

Selection: compare absolute TTFT/elapsed/throughput/ITL, actual delivered
tokens, fit and memory, fairness, CPU/device work and maintainability.
A count of dispatches/graph children/copies is diagnostic, not alone a
serving win. Long sequences can amortize fixed setup or repeat a small
per-region/per-token improvement hundreds of times. Conversely, a
slower kernel repeated hundreds of times can lose more. Distinguish
these mechanisms using current traces; preserve a modest cost if its
real-workload benefit or architectural prerequisite is justified.
A correct enabling foundation is allowed without pretending it already
improves measured performance. Avoid gratuitous per-prompt selectors.
Keep actual losses and adverse cells visible. Never ignore a real
numerical/ownership/fit/fencing failure for a speed gain. Use matched
ordered-call state/readout evidence when baseline execution-shape
sensitivity confounds output comparisons.

Accepted example: [QK follow-up](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md).
On original2B, C8 Micro/Short output rate -0.38/-0.74%, Everyday/Standard
+0.02/+0.26%, Long +3.72% and TTFT -3.85%; C1 Long +3.97% rate and
-5.27% TTFT, medium nearly flat. Exact same-history qualification and
physical checks, all13 final workspace phases pass; no extra allocation
or dispatch. The QK primitive is selected, not a new threshold policy.
This is evidence for the trade-off rule, not a universal claim about
small-prompt loss or larger contexts.

## 2. Review method and priority

Review the live serving/model-execution/CPU-GPU/memory plans, historical
commit subjects and named decision diffs, CURRENT_BASELINE's November
and December sections, December ROCm history packs, the
[8 Dec limits/refusal audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md),
[9 Dec compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md),
[parity architecture](../../cpu-gpu-optimization/ROCM_PARITY_ARCHITECTURE_2026-12-09.md) and recent
Long experiments. The 9 Dec preservation audit (332b3509) already restored
four missing reusable mechanisms after scanning491 source-changing
commits/focused180/145 run-local patches. Reuse current live primitives
rather than replaying that census. This is a targeted decision audit of
the surviving records, not a fresh qualification or exhaustive recovery
of every historical source variant. Earlier unrecovered records remain
unrecovered. All old measurements retain their actual scopes. No new
physical performance numbers in this review.

### Highest priority: X2 current architecture

**A. Scratch-bounded GDN lane tiling — reopen (X2-07/12).**

- Original27B C64 at context512/86GiB (X2-06, 1afef773-era screen):
  Micro forward dispatches81898->18730 (-77.13%), TTFT8.678->8.741s,
  effective rate35.7431->35.5735 (-0.47%); all130 timed paired
  requests exact. Short440189 dispatches unchanged,44.1609->44.1094.
  The actual larger-row shapes in Short did not exercise the candidate
  under its old mandatory/scratch fit. The larger lane-tiling case is
  **unmeasured**, not a demonstrated loss. Independent tile-prefill
  state witness was originally unexecuted.
- 332b3509 recovered shared scratch-bounded lane tiling and qualified
  actual2B C8 full-width8/tile2/tile2+stock-equivalent, two32-row
  prefills plus next decode, complete state/logits exact. Current
  text_execution/cohort.rs still passes minimum_members=width into
  cohort/gdn.rs::try_gdn_scratch; full-width-or-serial is the selected
  policy. Do not recreate the old implementation.
- Recheck actual current root/arena/mandatory bytes and prepared
  provider geometry, choose smaller power-of-two tiles only within
  complete admission and prelaunch refusal rules. Profile the serial
  fallback versus smaller admitted tile at an actually exercised
  prefill shape; start with fit-capable2B wide/C8 or27B current fit.
  Compare Everyday/Standard then 8K/16K where real capacity permits.
  Preserve independent roots, same order and completion. Combine
  with independently batched GDN preparation/ordered64 carry and
  compact activations when the measured bottleneck warrants it. Do
  not assume27B C64 long fits; old27B context4096 host refusal is
  separately classified. Record actual tile use and device/host time.
  Source: [X2-06 baseline](PERFORMANCE_HISTORY.md#x2-06--corrected-matched-2b-serving-and-packed-gdn-lane-economics);
  retained tmp/zg-wide-economics/{tiled.patch,witness.patch} and
  332b3509 current shared code.

  Follow-up: actual2B C8 R64/page128/context18432 at14256MiB
  recovers four-member GDN tiles from serial fallback. Matched
  Everyday/Standard/Extended ABBA all96 requests/48 paired exact,
  rate+.98/+1.09/+1.18%, dispatch-28.28/-44.22/-53.90%.
  Actual32 complete state/readout comparisons exact, clean
  uninstrumented BA Standard/Extended all32 requests/16 pairs
  exact and positive (+1.79/+1.70% rate). See
  [current baseline](PERFORMANCE_HISTORY.md#10-dec--x2-07-scratch-bounded-gdn-lane-tiling-on-real-prompts).
  Selected shared prepared fitting tile down to2, not a new
  per-model selector; all13 final assembled workspace phases passed. Actual27B C64 larger-row and real long
  fit/economics remain separate. No duplicate recovery campaign.

**B. Wider outer prefill region and exact ordered projection — reopen R512,
not blanket wider selection (X2-07).**

- Existing exact original2B R256/512/1024 Long direct prefill
 13.821/13.568/17.833s; full state, terminal logits and following
  decode exact on that explicit projection traversal. R512 was a
  small positive signal (~1.8%) without matched serving confirmation,
  R1024 a real loss at the old geometry. Subsequent R256 selected
  with exact packed attention and compact FFN; direct page-aware KV
  and QK improvements materially change attention/scratch economics.
- Reuse the source-owned region capability and ordered64 GDN carries.
  Compare current R256 vs R512 singleton on actual 8K/16K and 2K
  anchor, including terminal tails; price actual workspace and retain
  cold fit fallback. Do not assume whole R512 projection order; use
  authenticated exact provider schedules or borrowed original64
  partition. For C8, investigate wider outer regions only after
  actual cohort activation/GDN/attention fit. R1024 only on changed
  implementation or a meaningful larger-context benefit hypothesis.
  See [R256/R512 history](PERFORMANCE_HISTORY.md#9-dec-x2-07--wider-exact-prefill-and-packed-temporal-values)
  and tmp/zg-prefill-regions, tmp/zg-prefill-major. Wider explicit
  capability is not a production selector.

  Follow-up: current direct-paged R512 initial ABBA Long
  TTFT-3.40%/rate+2.28%, but Everyday TTFT+36.23%. Isolated
  original257..511 projection tails fell back to tiled64;
  all35 actual original-weight operator shapes exact with
  retained wider solution (1.92..6.91x vs tiled64). Refined
  range through512 and same R512 loader BAAB improves all
  four profiles: TTFT-4.37/-3.91/-5.25/-4.96%,
  rate+.84/+1.56/+3.11/+3.68%, Long dispatch-9.92%.
  All48 refined requests/24 pairs exact, all4 complete-state/
  readout and next-decode comparisons exact, withheld proposals
  preserve prior state. Tight11008MiB R256 fallback exact.
  Model upper+104480768B, same host/root upper; no new
  per-prompt threshold or widened nonpaged policy. See
  [current baseline](PERFORMANCE_HISTORY.md#10-dec--x2-07-r512-direct-paged-prefill-and-exact-projection-tails).
  Initial broad R512 superseded; R1024 remains prior measured loss.
  All13 final assembled workspace phases passed; refined R512 selected.

**C. Surviving shared prefill operations — reattribute before recovering
anything (X2-07/12).**

- 55bebbf0 (old 47+3): 2B C8 prefill physical commands2677->1403
  (-47.6%); all240 delivered tokens per arm, aggregate rate95.00->87.59
  (-7.79%), median wave rate95.91->98.38, p95 TTFT162.35->157.36ms.
  One candidate wave split to smaller cohorts; no established causal
  connection to the kernels. 0.8B C8 +3.38% rate, TTFT129.25->122.69ms;
  complete prior/state/logit witnesses exact. No 1K/8K/16K serving
  comparison in that rejection. Many primitives are **already selected**
  by 7 Dec private state/gather/rotary, compact prefill and shared
  convolution/GDN lowering; later paging and fill reduce other costs.
- Audit current actual 8K/16K C8 call trace for repeated embedding,
  prior-state gather, projection placement, Conv4, sigmoid and
  per-member attention work. Reuse surviving exact producer/consumer
  fusions if a repeated launch/copy is still present, not the old
  full consumer. Combine compatible gains with A/B, preserve actual
  cohort history and avoid a full campaign per helper.
  [Old shared-prefill record](PERFORMANCE_HISTORY.md#6-dec--x2-rocm-shared-prefill-on-original-2b-not-selected);
  56ba9e7c,3041e585,081ac730 and current compact cohort execution.

**D. Exact wider projections / weight-fragment reuse — targeted reopen
(X2-07/12).**

- d47ada12: broad two-activation-tile consumer in47+1/16 serving,
  context1024, 2B C1 +2.6/+4.2% rate,0.8B C1 +10.9/+1.2%;
  2B/0.8B C8 sustained -7.57/-10.22% pooled, isolated exact N47..376
  favorable geometries. Much of the narrow singleton route already
  recovered in bce5456d (Stock region>128; Reference64 partials).
  Full tight-R128 reuse later lost Long; do not restore that wiring.
- Old exact stock-equivalent larger BF16 selector (-1162084922,
  2B M2048/K2048 or6144, N192..383, authenticated closure) won several
  operator cells, e.g. N256 72.008->58.258us and189.945->166.386us,
  but47+16 C8 pooled221.836->206.491 (-6.92%), both order pairs lost.
  Context1024 is not real medium prefill. 332b3509 restored
  ProjectionOrder::StockEquivalent and exact-reference64 lowering,
  actual tile2 witness exact. Current stock/default selection unchanged.
- Reattribute actual FFN/projection time, select only surviving
  shapes that are costly at real R64/R128/R256/C8; start with
  Everyday/Standard and 8K/16K using current resident packed/native
  projections. Measure whether sharing amortizes real work; no
  universal opaque solution-ID override. Keep original full-K/cyclic
  order and BF16 boundaries. Consider retained 27B larger FFN sibling
  stock-pair isolated positive (~6%, see compounding review) only
  against current native wider projection. Do not restore small
  pointer-array pairing already beaten by native vector pairs.
  See [two-tile](PERFORMANCE_HISTORY.md#8-dec--x2-rocm-reuse-weight-fragments-across-activation-tiles),
  [stock solution](PERFORMANCE_HISTORY.md#8-dec--x2-rocm-large-stock-bf16-solution-screen-not-selected),
  tmp/zg-{large-prefill,stock-prefill,compound-recover}, current
  hip/dense.rs and resident_program/bf16_projection.rs.

**E. Exact attention subgroup and PV reuse — isolate, not reapply the
combined losing Long variants (X2-07).**

- 5a34f8d8 R4/R2 combined grouping/table/QK-hoist/PV experiments had
  all48 fixed-shape model state/readout digests exact but **actual**
  C8 Long16K serving losses -7.83%/-0.87% output rate and unresolved
  untraced differences. Both reduced forward dispatches397642->390838
  (-6804); Micro R4+6.85% and R2+2.93% do not justify selection.
  These were not mistakenly rejected solely on Micro.
- 5bc2cb8a recovered the isolated QK hoist/writer with exact ordered
  histories and measured Long gains. Remaining subgroup/table binding
  and wider PV reuse have not been isolated against that new baseline.
  Prioritize actual largest residual; scope an independent subgroup-only
  or exact PV alternative on representative 8K/16K if trace identifies
  repeated per-member costs or improved V reuse. Price score scratch/
  tile fit, preserve original QK/PV arithmetic and state; no blanket
  R4/R2 revival. Follow real ordered-call qualification where needed.
  See [direct-paged history](../../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-rocm-direct-paged-history-and-open-work-2026-12-10-md),
  [QK follow-up](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md) and
  [archived patches](rocm-long-attention-2026-12-10/README.md).

### Launch amortization and scheduler opportunities

**F. Graph replay / compact feedback / eager delivery (X2-08/09; Host-01).**

- 599cb289 CUDA full-logit graph B2/B4/B8 average gains3.30/1.11/0.73%;
  not selected, old short workloads. Compact greedy avoids unnecessary
  readout; reuse current prepared capture/graph ownership, stable
  controls, source/packet/candidate lifetime and event/fencing.
  HIP accepted C8 Long attribution records10.658s inactive gap,
  9.214s outside traced HIP APIs (not proven scheduler or graph cost).
  Localize actual host work, then compare compact replay at stable
  shapes and real 1K/2K,8K/16K plus sustained decode. Count graph
  children separately from host submissions; no graph-specific
  arithmetic, scratch-lifetime or direct-page capture bypass.
- 906ee775 eager split delivery initial CUDA pair commit-to-receipt
  20.36->0.13ms, TTFT180.20->145.35ms; reverse/control failure due
  later-diagnosed cumulative compiler-output exhaustion, repaired
  by8d2a0f0f. Incomplete, not a measured loss. Reproduce only if
  current trace shows post-commit waiting; bounded output credits
  and original root authority. CUDA physical work stays A1/Host-01.
- Bounded initial ingress fill already selected (c97864be).
  Earlier Micro gains at wide cohorts and small wide-server C1
  latency cost are legitimate, but broader real mixed-arrival work
  is unmeasured. Extend actual work-conserving prefill/decode refill
  and stable shape tests to realistic 1K/2K/8K mixed lengths and
  output lengths, including fairness; never add live-decode wait
  merely to make Micro occupancy pretty.
- 5a95da56 mixed prefill regroup, 0.8B native B8 alternating49/48
  rows, wave299.985->324.231/313.585ms (-), exact. Retained
  fixed-width regroup primitive in performance_candidates.rs.
  Longer input shapes, grouped direct-paged and newer refill
  economics differ, but need a measured present regroup bottleneck.
  Revisit genuine mixed phases/tails, preserving membership/
  publication and numerical order, not force padded fake requests.
  Older CUDA shared pair3cadc3b2 and heterogeneous rotary265e970
  were order-sensitive near-neutral; retest with relevant current
  shapes and real sustained output, not on X2.
  [Prior compounding review §2](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md#2-reopen-low-cost-positives-with-scoped-selection);
  [limits audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md).

### Conditional: older portable/other-backend dispatch candidates

These are worth inventorying, but not automatically first in a native
gfx1151 prefill campaign. In each case inspect whether the old lowering
is still a current hot consumer; most old A1/gfx1150 measurements were
streamed or early resident 0.8B with 47+3/16. A longer prompt might change
invocation counts, not the cost of a fixed one-token GEMM itself.
Historical A1 HIP execution does not authorize current A1 ROCm work.

| Primitive / record | Actual old reason for no selection | Resume condition |
|---|---|---|
| Recurrent private-state cohort 11f692b/7fcc9c47/31eaf496 | C4 dispatch47758->45562, C8 87398->82610; C4 latency -0.24%, C8 +1.83% on old gfx1150 population | Current cached GDN/packed private state has superseded much of it; only a surviving repeated recurrent transport or portable fallback at current shape with actual long-output/medium-context cost. |
| Projection status coalescing ec6fb57/d15b02f6 and certified projection 5d51896/90537b6c | 47+3 commands17653->14557 (status) or14182 (certified); output16 73384->53310 or50504, but31.350s control vs31.518/31.886s on old streamed path | Large dispatch reduction, old path/time dominated by streaming. Retained shared alternate, check actual residual status scans in current fallback/native producers before retest; never drop finite checks or assume authenticated bytes imply finite values. |
| Reuse prepacked activation e1701e7/1d49ec7c | 144 fewer 47+3 launches, 6.359->6.613s, old gfx1150 | Current prepacked/packed edges already reduce duplicates; only where repeated pack still exists and actual producer owns compatible layout. |
| RMS scalar cascade b44a55c/11e61f85, fused normalize/weight/store tail9040492/654adbb1 | output16 dispatch30824->26330 or28314; latency.951->1.001/.963s on old resident gfx1150 | Native direct RMS now faster; inspect residual portable/wider row tails and source-accurate fusion, not replace faster selected direct lowering. |
| GDN key subtotal7d0b395b | Exact isolated -25.5% FP32/-27.8% BF16; 47+16 serving836.7->830.4ms (-0.75%), withheld for small gain/extra wiring | Reusable exact primitive, old gain floor no longer valid; current recurrent lowering must actually expose this cost. Combine with one coherent GDN/fallback screen. |
| Two-barrier ordered projection6f2ededf/971b58e7 | Exact isolated mixed gains <=1.5%, no model A/B | Low-cost positive if same current fallback/order is costly; no new per-shape selector without benefit. Old rows2/4, wave32, packed shuffle/inner-K variants had measured device losses/mixed results; only materially changed geometry or producer. |
| CUDA B8 attention e22c442e | Two B4 cached attention launches -> one B8, exact 47+16 rate156.21->157.37 (+0.74%), overlaps drift; removed extra ABI/kernel | Long populated KV/sustained output may materially alter reads/launch economics; inspect current prepared attention/graph path on A1, not recreate obsolete B8 ABI for its own sake. |
| CUDA grouped transport8f8b4648 | Four B4 GDN copies -> one, exact 47+16 rate157.47->151.82 (-3.6%) | Reusable typed transport only for a changed state layout/consumer or real transfer bottleneck, not simply replay old fusion. |
| CUDA M128/ordered N16/row-group/cache variants (3a14c482,ea9b83b5,af7f34c3,51c776b8,083cc6d9,c6f3c90b,7331ef1e) | Actual same-shape slower kernels or pack overhead; M128 47+16 serving -2.17%; N16 vs two N8 +20.7% device time | Conditional only on changed upstream layout/occupancy/actual source shape. Longer prompts alone do not rescue measured slower primitive on identical geometry. |

Older detailed source: [serving plan](../../serving-and-speculation/TODO.md)
(22 Nov ordinary serving continuation and mixed prefill regroup);
named Git decisions and retained cross-model primitives in 9122d1e0.
No fresh physical CUDA claim. Shared ROCm paths first; CUDA Host-01
when authorized/compatible. No new model acquisition or host changes.

## 3. Already recovered, genuine losses, and correctness holds

Do not double count selected mechanisms. Already recovered: native
root clears; shared gathers/rotary/Conv4/private GDN prefill; compact
FFN and native SiLU lookup; exact packed QK/PV schedules, widened
temporal P and current paged QK writer; narrow two-activation-tile
reuse and sibling placement; original R128 and scoped R256;
canonical BF16 KV, zero suffix and direct paging/batched append;
bounded idle fill; 27B small native pairs. Inspect current consumers
before enabling a historical alternate. See 332b3509, bce5456d,
44199196 and the current baseline.

Re-screened old fused gate/up8f5daa08, two-pass RMS5b088337 and
portable bounded Gram216a04a8 **against the newer selected native
operators**: exact but materially slower (gate/up D8 209.361->259.654us;
RMS groups16384 117.909->498.374us; bounded Gram heads512
129.836->1046.912us; latter retained cold-first noise caveat).
Do not blindly recover them again on the identical native geometry.
Complete-head GDN fusion5ce51324 had real D8 occupancy loss
(248 VGPRs versus24 staged; reread80.368->101.597us); new shape/
layout or lower-pressure design required. Old wide PV/packed P lost
at16K; R1024 lost real Long; larger24MiB upload later selected,
larger32/64/128MiB lost under its final pipeline. Cold loading is
separate from steady-state long-input timing.

One-page same-stream runahead CUDA fb90d9ee lost38.323->39.281s
on a 2B/32K-capacity prompt48 cell (not actual 32K prompt).
True independent admitted pages/copy/compute stream and changed
large streamed geometry are still X2-10/Host-01/03 opportunities;
never force streaming into a resident2B path.

Actual incorrect row relocation (0.8B cyclic reduction,18410
mismatches), unequal-frontier CUDA9204d75e state/logit divergence,
whole wider projection arithmetic mismatches, source/reference
identity failure, unsafe cancellation/ownership/unknown completion
remain correctness holds. Wider state/layout changes require
appropriate physical/state qualification before selection.
Unexercised fallback, old software caps, unavailable inputs and
actual memory refusal are not speed results. Respect all physical
admission and approved host/model boundaries.

## 4. Integration order

1. Continue X2-07 from the selected QK runtime: profile meaningful
   8K/16K and current stage residuals, then the strongest measured
   attention/GDN/projection opportunity. Reopen A (smaller-lane GDN
   where actual fallback occurs) and B (R512 economics) first when
   their shape/fit is relevant; fold in surviving C/D and isolated E
   according to the actual measured bottleneck, not a fixed list of
   micro-tuning campaigns. Existing X2-07 goals and correct
   reusable primitives stand.
2. X2-08/09: actual compact graph replay, mixed-arrival/ordered
   shape invariance and refill/eager delivery (F). Measure long
   output and realistic mixed context, not solely Micro.
3. X2-11: source-valid and actual fit at 32K-scale/beyond, bounded
   output and state/scratch liveness; feeds new geometry evidence
   back into A–E. X2-12: remaining applicable dormant primitives
   from the older records, with one meaningful changed hypothesis.
   X2-10/13 and Host/Inputs/Conditional deferrals retain scope.

Use existing numerical/state/ownership/serving tests and coherent
batch qualification. Retain useful correct primitives, do not ship
unmeasured selectors or repeat true losses without a changed
mechanism. No compulsory all-profile benchmark, new acceptance
manifest, hardware purchase, release or vLLM bitwise oracle.
