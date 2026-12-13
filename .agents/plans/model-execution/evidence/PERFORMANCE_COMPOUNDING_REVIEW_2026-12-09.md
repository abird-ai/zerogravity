# Performance compounding review — 9 Dec 2026

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

User correction: retain small, reproducible gains when the net cost is low.
Prefer simpler, reusable and architecture-improving changes even when the
individual end-to-end gain is small. No arbitrary minimum percentage and no
universal no-regression rule across unrelated regimes. A modest, documented
latency trade-off for materially better concurrent throughput is legitimate.
Do not treat existing scheduler/shape variation as a new candidate arithmetic
failure. Genuine numerical/ownership/fit faults still require correction.

10 Dec follow-up: [real-workload policy and retest review](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
supersedes the earlier Micro/Short-oriented selection policy. Keep them as
rapid diagnostics; optimize Everyday/Standard/8K/16K and larger admitted
contexts. Earlier results and recovery dispositions below are historical.

This is a priority retrospective of CURRENT_BASELINE, December ROCm history
packs, the 8 Dec limits audit, live model-execution/CPU-GPU/memory/serving plans,
named historical commits and selected current consumers. Not a fresh physical
qualification of every archived experiment. The owning plan remains the queue.

## 1. Promote the bounded initial ingress fill

Reconsider the prior rejection in
[ROCM_PARITY_ARCHITECTURE_2026-12-09.md](../../cpu-gpu-optimization/ROCM_PARITY_ARCHITECTURE_2026-12-09.md).
The existing measured patch (tmp/zg-parity-localize/fill.patch) adds the
shared typed optional InitialFill policy. HIP source fused-wave workers
collect an initial burst only when idle; quiet2ms, total wait deadline24ms.
Uses the original pending condition variable and admission, no spin loop,
new allocation, thread, GPU math, capacity, or publication path. Sequential
cohort0 remains unchanged; live decode and finite/restored-prefix work
retain existing non-wait behavior. No global configuration knob required.

Prior exact candidate A/B/B/A: 112 waves, 2488 completed requests, complete
provider token observations, all8 servers retired. Pooled tok/s A->B:
2B C32 Micro338.98->370.12 (+9.2%), 0.8B C16 361.78->401.78
(+11.1%), C32 411.93->473.39 (+14.9%), C64 404.91->413.93 (+2.2%).
2B C1 on wide server TTFT32.78->36.48ms and rate42.89->42.37;
0.8B C1 21.47->24.24ms and rate60.92->59.53. Absolute 3.70/2.77ms
cost (relative11.3/12.9%); not a dedicated singleton-path regression.
2B C8/C16 Micro pooled -0.66/-0.71%; 2B Short C8/C32 effectively flat;
0.8B Short C8 pooled181.32->171.83 (-5.2%, output variation), C64
408.99->411.17. Preserve the unfavorable cells. User accepts the bounded
idle-latency/throughput trade-off; do not claim universal improvement.

Recomputed all original records by model/profile/offered C/input index and
complete *observable* token-production frontier/cohort-width history.
Of1244 candidate requests,1201 have a matched control history. Every matching
control agrees exactly in complete IDs, raw prompt/output hashes, max tokens,
usage and finish; zero mismatches. Remaining43 histories not present in A,
so not a complete cross-shape equivalence proof. Same observable history
does not guarantee same hidden prefill partitions or state. Baseline A itself
has different outputs between repetitions at 2B C32, 0.8B C16/32/64, etc.
No new numerical lowering: do not reject this policy for existing batch-shape
variation. Keep shape-invariant numerics as independent X2-09 correctness work.
No blanket waiver of original exact arithmetic or permission to select an
unqualified kernel. New mixed-history equivalence must be investigated.

Additional actual 27B 86GiB/context512/active64 smoke, A/B one
Micro wave each C1/8/64 (146 measured requests): all complete IDs,
text, prompt, usage and finish exact. C1 TTFT413.669->415.862ms,
rate2.995->3.015; C8 1395.828->1395.617ms,16.2539->16.1298;
C64 8.290475->8.354567s,36.7475->36.5436. Both C8/C64 all8
full-width steps, unchanged dispatch14337/13850/81898; both
processes retired cleanly. Single pair: smoke, not a speed claim.
Raw X2 fill-27b-64-*-* in tmp/zg-parity-localize; L5 smoke
runner tmp/zg-compound-gains. No new source or wider fit claim. All13 assembled workspace phases
passed (L5 tmp/zg-compound-gains/full-gate.log).

## Follow-up: first compound recovery

Restored exact packed QK/PV compiler-visible schedules, narrow singleton
two-activation-tile reuse and disjoint compact sibling placement in one
batch; 2B Long TTFT7.347->7.027s, 1152 fewer commands; 0.8B singleton
dispatches3.5..3.7% lower, service near-flat. All7 actual state witnesses
and36 singleton requests exact. Wide40 waves/704 requests;339/352
candidate requests match control observed execution histories exactly,
13 unmatched, no demonstrated same-history discrepancy. Full-region
reuse regressed tight R128; partial-only still regressed Short.
Restrict Stock reuse to larger prepared regions instead of rejecting
all reuse; keep qualified Reference64 partials. See current baseline for final tight replay.
Re-screened old fused gate/up, two-pass RMS and bounded portable Gram:
all exact but slower than current selected native implementations.
Those gains are superseded, not further opportunities to stack unchanged.
Remaining surviving duplicate head preparation, narrow stock pair and
CUDA-dependent work stay scoped. No broad matrix restart.

## Follow-up: second compound recovery

Old packed Q/gate/K/V head prep is already superseded by native
two-launch trig+head preparation. Recovered the remaining duplicate
trig producer once per validated original invocation/member span,
using the existing TRIG scratch slot expanded by at most region_rows*64
FP32 words. Seven small-model cross-binary state witnesses exact,
actual2B C2/4/8 and0.8B C32 ragged qualification pass.

Stock pairing: current native vector pair already beats the recovered
stock small-geometry gain by large multiples. 0.8B3584x1024 stock
pair still slower including pointer-table init. Actual isolated
27B M48/1024 K5120 native pair exact for every N1..64; recover
qualified selector up to original64-row partition (was decode<=8).
C16 actual27B aligned/ragged full+compact state oracle passes.
Fresh native ABBA27B C32 pooled43.437->43.847tok/s (+0.94%),
p95 TTFT2.954->2.964s, all128 exact; 2B C8 232.418->228.255
(-1.79%), TTFT81.065->85.750ms, all32 exact. Keep explicit small
negative cell; select simpler invocation-level trig reuse and
qualified wider native pair, not a universal speedup claim.
See baseline. No additional producer/
address-guard mechanism. Retain positive isolated large27B FFN
stock-pair signal for actual wider projection architecture work,
not a reason to restore slower small paths. CUDA-specific
candidates remain separate. Return to main plan after this slice.

## 2. Reopen low-cost positives with scoped selection

These are actual earlier measurements, not additive projected speedups.
Carry forward correct shared primitives, not entire losing selectors.
Prefer one small combined current-runtime screen over a campaign per helper.

| Candidate | Historical measured benefit and limitation | Current priority |
|---|---|---|
| Compiler-visible ordered QK/PV scheduling (d20c5c8f, retained overlays) | 16K complete 256-query attention QK23.331->22.924ms (-1.7%), PV23.507->22.932ms (-2.4%); existing differential, exact output1K/8K/16K. QK1K slower. | **First compound batch:** builtin explicit FMA and noncontracted mul/add are simple; adapt to current temporal layout and actual size regimes. Use same original order, exceptional checks, existing operator/model witness. No per-call knobs. |
| Two activation tiles sharing weight fragments (d47ada12) | Original2B singleton47+16 41.531->43.269tok/s (+4.2%), 47+1 +2.6%; 0.8B C1+1 +10.9%, +16 +1.2%, TTFT23.862->21.710ms. All720 exact. Broad C8 sustained -7.57/-10.22%. | **Reopen narrow singleton/short-prefill**, not broad C8. Stock-order/dim/row guards already retained. Combine with medium attention fast-path tests; inspect current selection and source-order geometry. |
| Fused WMMA gate/up+SiLU (8f5daa08) | 2B C8 174.7864->175.6608 (+0.50%), C1 -0.15%; exact180 timed, isolated266.494->259.470us, 48 fewer D8 launches, no scratch increase. No full-state campaign for old consumer. | **Reopen compact FFN/decode:** old table/input placement changed since. Retained Bf16GateUp and shared staged body. Select where simpler actual producer-consumer fusion preserves both BF16 boundaries; batch with wide projection work. |
| Paired output placement (6 Dec baseline; widen_columns_pair) | 2B C8 +0.53%, C1+0.32%;0.8B C1+0.58%, C8 -0.19%. Exact360 timed. 1560 separate placements became780 in diagnostic; old SDK final assertion on both arms later corrected. | **Reopen narrow sibling placement** wherever both output views remain distinct and current compact consumers still issue two stores. No reason to require a large standalone service gain for eliminating a safe dispatch. Don't restore superseded widened temporary planes. |
| Packed decode Q/gate/K/V head preparation (5ce51324) | 2B C1+0.50%, C8+0.27%;0.8B C1+1.09%, C8-1.60%. Exact360 timed, 42 D8 executions saved, same state owners. | **Reopen only surviving duplicate preparation.** Compare current shared rotary/private member path (7 Dec selected) before restoring overlapping code; use geometry/scope with net benefit. |
| Bounded Gram exponential (216a04a8) | Exact 1,115,684,866 guarded binary32 values and full model witnesses; C8 +1 +4.05%, +16 +4.65%, Gram3.799->1.146ms (-69.8%). One singleton+1 slow wave dominated pooled -25.92%; median TTFT39.88->40.35ms. | **Reopen cohort/portable residual**, not revert accepted native IEEE/rare path of5c24b894. Check actual current bounded/native work; use bounded arithmetic only if it improves it. Existing shared source exp/fault differential. |
| Two-pass GDN RMS (5b088337) | Exact540 requests, full state, C8 RMS3.668->1.811ms with existing scratch. +0.33% primary pooled but mixed TTFT, C8 +16 -3.39% pooled (split), +3 +10.29%. | **Reopen larger independent head-row counts** if actual time saved; use current admitted scratch and shared two-pass primitive. New dispatch cost must be included. |
| Stock BF16 pointer-array pair GEMM (a3b98353) | 187->139 launches; median C8+16 +0.58%, pooled -22.85% with splits; isolated M16 pair47.64->24.11us vs M3584 pair70.27->73.11us. Exact540 timed and state. | **Narrow geometry recheck** versus now-selected native vector/pair code. Only if remaining separate small products win; do not replace faster native kernels with stock. New fill changes split economics. |
| Exact R512 wider region | Actual Long direct R25613.821s/R51213.568s in earlier screen; R1024 17.833s. Whole state exact for screened route, differences in compact FFN; no matched serving improvement. | Keep as small positive signal, not a proven loss. Reopen after independent GDN preparation/packed KV reduce wide-region cost; actual fit, avoid repeating old broad screen. |
| CUDA heterogeneous rotary (265e970) and shared pair (3cadc3b2) | Rotary224.499->226.805 then225.880->225.249 tok/s, ~+0.37% aggregate, exact. Shared-pair order flips (~1% aggregate with much larger drift). | **A1 later:** order-sensitive, not proven loss. Reuse current stable path if simplification survives; compare a combined narrow batch, not full suite for each. |
| CUDA full-logit graph widths (599cb289) | Mean B2/B4/B8 ~3.30/1.11/0.73% gains; public selector not chosen. | **A1 after HIP:** evaluate prepared compact greedy replay (X2-08 shared architecture). Reuse graph lifetime/fence, retain valid small wins, not require large full-logit gain. |
| CUDA eager split delivery (906ee775) | First pair commit-to-receipt20.36->0.13ms, TTFT180.20->145.35ms; reverse/control failed; compiler-output exhaustion subsequently fixed. | **Reopen, incomplete not loss.** Trace current split delivery; reuse original commit and credit, no arbitrary new output wait. A1-specific physical qualification only. |

## 3. Avoid double-counting and unsafe restores

- Device-local root clear (be352353): old rejected consumer had C1+6.6%
  but severe C8 fragmentation. Later 8 Dec batched private-root device
  clear selected; current cold.rs installs root-clear. Already recovered.
- Shared prefill55bebbf0: earlier 2B C8 pooled loss with one split,
  0.8B gains and exact state; subsequent 7 Dec compact regions/private
  GDN states and shared gather/rotary consumers already recover much of it.
  Inspect remaining dormant edges only, no wholesale reversion.
- Exact reference64 wider stock lowering490a6225: initially withheld
  but 0.8B/27B R128 later accepted; do not count twice. Current R128
  attention selection/scratch still independent opportunity.
- Native IEEE Gram arithmetic, device SiLU table, original exact packed attention, native
  packed FFN and paired inverse already selected in intervening work.
  Only measure the remaining incremental changes against current main.
- Certified BF16 fused PV: old exact whole attention -1.7% but extra
  certificate scratch/reset/branches; not an arbitrary gain cutoff.
  Reopen when producer-side KV/P can share the certificate cheaply.
  Four-head static unroll/wider widened temporal tile likewise keep as
  exact low-cost choices with current geometry; packed temporal P was
  actually slower at16K. No unconditional wider/packed selection.
- Stock alternate large projection selector lost C8 sustained6.92%
  despite isolated wins; only consider surviving positive exact geometry.
  GDN complete-head fusion actual wide occupancy loss, R1024 slower,
  one-page same-stream streaming lost, larger resident transfer windows
  genuinely measured slower on current pipeline. Retain generic useful
  primitives but do not stack demonstrated losers.32 RTC workers saved
  ~0.12s compile against16 at almost twice RSS; no default unless fit/
  readiness economics materially change.
- Incorrect row relocation, actual unequal-frontier state/logit failure,
  unknown completion or lifetime, physical fit and source-reference
  failures remain separate; no small-speed rule overrides them.

## 4. Execution rule for subsequent work

Use the current accepted baseline; small clean positive changes may land
in a coherent compound batch. First attack medium-context attention using
existing packed primitives; fold in compatible small scheduling/placement/
producer improvements. Keep active-shape correctness and work-conserving
refill independent of arbitrary speed thresholds. Measure relevant
Micro/Short and one substantial prefill case with actual output/state
witness; reuse established operator tests and full gate once per assembled
unit. If several compatible changes win together, keep the simple batch,
isolate a component only for a concrete regression or uncertainty. Record
real negative cells and distinguish missing evidence from genuine failure.
Do not multiply historical speed percentages or claim that isolated
operator wins are current end-to-end gains. See
[architecture priorities](../../cpu-gpu-optimization/ROCM_PARITY_ARCHITECTURE_2026-12-09.md) and
[previous limits audit](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md).
