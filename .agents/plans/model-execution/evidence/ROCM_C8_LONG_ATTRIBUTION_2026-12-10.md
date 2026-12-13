# 10 Dec — accepted C8 Long physical attribution and QK-only screen

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Owning task: [X2-07](../TODO.md#8-dec--host-prioritized-performance-revisit-queue).
Starting documentation HEAD 388ca2ed; accepted runtime db77d1d8.
See [direct paged handoff](../../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-full-comprehensive-handoff-2026-12-10-direct-paged-long-md)
and its [history](../../../archive/2026-q4/RETIRED_CONTEXT.md#retired-agents-docs-rocm-direct-paged-history-and-open-work-2026-12-10-md)
for the full design, rejected R4/R2 combined experiments and roadmap.
L5 source only; X2 physical execution only. No A1 execution, new model
acquisition, spending, host/trust changes or push. Existing unrelated
AGENTS.md preserved.

## Fresh accepted runtime and trace

Actual original Qwen3.5-2B BF16, native ROCm7.2.4 gfx1151, C8, R64,
page128, context18432, device24GiB, host16GiB. Original Long requests
input16386/16344/16370/16405/16386/16120/16391/16389, greedy cap64,
warm Micro then actual eight concurrent raw completions. Fresh HTTP
control p95 TTFT58.218s, 8.217tok/s, 8/8 complete, 512 output,
397642 forward dispatches, width8/4/2 counts299/20/20, zero
cohort admission refusals. Prior accepted58.527s/8.173tok/s remains
historical. Fresh control physically retired. Same source manifest
and tokenizer verified, no new vLLM comparison.

rocprofv3 7.2.3 kernel/memory-copy/HIP API tracing on the CLI reproduces
the pre-readiness SIGSEGV even on --version. Use original SDK path
with a run-local diagnostic test driving the same corpus, admission,
cohort, page policy, source and native selected runtime. The warmed
window completes all8x64 outputs, all8 ID sequences match the fresh
HTTP control, exactly397642 forward dispatches. Clock monotonic
492959966510871..493022902113663ns, elapsed62.935603s; 435976
actual kernel events, 52.276533s sum/union (one stream in this window);
288 copy records add1.125ms, total active union52.277658s,
device-inactive10.657944s. The SDK retire assertion expects
ObservationSupport::AtProducer from an older contiguous diagnostic;
actual paged capability is None. This is a diagnostic failure after
the completed measured wave, not a clean SDK retirement-test pass.
Process exited and GPU physically returned to idle/no KFD owners.
Fresh HTTP lifecycle retirement passed. Do not weaken actual
producer/state/completion checks or change product capability for
this diagnostic; correct the diagnostic's expected capability if
reusing it. Do not claim a profiled CLI serving run.

### Stage attribution (actual physical kernel and correlated API durations)

All durations seconds. FFN classification follows the adjacent
projection/activation sequence; GDN prepare/solve and ordered carry
split follows native execution and actual names. Shared sigmoid
and multiply, residual/RMS, packing/copies not over-assigned.
Host launch durations correlate by ROCm correlation ID; they overlap
GPU work, are not CPU-exclusive times, and are not added to device
time. Preparation vs carry buckets include named related work, not
a separately instrumented high-level scope.

|Stage|Device kernel s|HIP launch API s|
|---|---:|---:|
|QK|16.793831|1.101517|
|FFN projections + activation|9.088657|1.702986|
|PV|8.127028|1.159134|
|Other projections/packing|5.706054|2.317816|
|Attention normalization|3.321888|0.933782|
|GDN ordered carry/output|2.991374|1.903918|
|GDN preparation/solve|2.758452|2.573716|
|RMS/residual|1.516861|0.869667|
|Shared sigmoid/multiply|1.017095|1.186839|
|Convolution|0.725479|0.255495|
|Rotary/attention input QK normalization|0.114880|0.118437|
|Q packing|0.039455|0.285266|
|Shared device copies|0.030291|0 (copy API separate)|
|Other readout/embedding|0.026902|0.029637|
|Page append|0.018285|0.091366|

QK+PV+normalization28.242747s (54.0% device kernels). QK alone
32.1%; dominant zg_paged_compact_packed_q_scores 15.039867s,
28728 dispatches. Member packed/unpacked1.048262/.635857s,
singleton unpacked.069846s. PV temporal singleton7.177750s.
No case for prioritizing page append or number of commands alone.
HIP runtime API total41.165970s inclusive of overlap:
event sync25.718964s, three launch APIs14.529575s, HtoD enqueue
.477300s, memset.357208s, DtoH enqueue.042773s. Of GPU gaps,
1.443461s overlap traced HIP calls,9.214483s outside them.
10,969 copyBuffer records directly precede the first packed-Q
producer/paged QK, correlated to hipMemcpyHtoDAsync: .019965s
device and .384325s copy API. This is a trace-sequence attribution
of page-table transfer, not independent full CPU binding timing.
Actual table validation, physical address resolution/sort/guards,
scheduler, submission and other host work are not separately
resolved in the 9.214483s remainder. Use narrow aggregate host
spans if that becomes the next priority, not per-page evidence
pinning. No change to physical alias/guard checks from this trace.

## Isolated QK scheduling candidate

Measured dominance justifies reopening the aligned-page K address
hoist separately from the rejected grouped PV variants, and reducing
the four independent score reductions before one lane-zero writer
section. Only paged packed QK uses the combined writer section;
page geometry is power-of-two >=16 and key tile is aligned.
Keep original per-dot two partial FMAs, DPP reduction tree,
BF16 boundaries, causal mask (including computation/check of
masked dot), finite/sticky status, actual score pitches, page
ownership, query layout, member partition, PV and all admission.
No new allocation or dispatch. Candidate is a one-HIP-file
L5-authored overlay; no product selector change yet.

Existing fixed-shape C8 Long model oracle reused, no new fixture:
eight original prompts truncated16017,250x64+17 and next decode;
all48 complete state/readout digests exact to retained db77d1d8
control (frontiers1024/4096/8192/16000/16017/16018).
Candidate build and CLI build succeeded. Candidate witness93.13s
vs historical control100.04s, includes cold/readback, not a
serving improvement claim. X2 overlay reversed before running
the new CLI. Matched serving uses BAAB fresh processes.

## Artifact locations and continuation

Run-local L5/X2 tmp/zg-c8-long-attribution:
bench.py, sdk-trace.patch, build.sh, native-replay.sh,
summarize.py, stages.py, binding_gaps.py, candidate.patch,
witness.patch, qk-replay.sh, qk-bench.py. X2 additionally retains
serving/ fresh control, sdk-long/run.log and actual trace CSVs
(153MB total), summary.txt, stages.txt, binding_gaps.txt,
state-B.log, B-build.log, cli-build.log, candidate-cli, B-test,
bench.log and qk-serving/ actual HTTP receipts. Existing witness
control tmp/zg-grouped-long/state-A.log. Do not duplicate large
raw traces in Git or require new evidence manifests.

## BAAB serving result and disposition

Matched warmed independent HTTP processes, original C8 admission and
context, same corpus, all96 requests complete with provider-bound IDs,
zero admission refusals; all four processes retired. Actual forward
counts identical in every pair. Natural EOS for Micro/Short;
Long capped64. Per-arm mean of two per-wave p95 TTFTs and rates:

|Workload|A p95 s|B p95 s|A tok/s|B tok/s|TTFT change|Rate change|
|---|---:|---:|---:|---:|---:|---:|
|Micro32/8|0.078849|0.077476|239.0838|238.1649|-1.74%|-0.38%|
|Short128/128|0.473294|0.473655|153.3507|152.2213|+0.08%|-0.74%|
|Long cap64|59.171003|56.893299|8.09245|8.39305|-3.85%|+3.72%|

Both B Long samples (56.771942/57.014655s) beat both A samples
(59.103847/59.238158s); same397642 forward dispatches. Micro3522,
Short56377. This is repeatable measured end-to-end Long improvement,
not a claim that every kernel speed changed by that percentage.
All32 paired Micro/Short request ID comparisons exact. Long first
matched pair A1/B0 5/8 exact (lanes3,6,7 differ; lane6 has matching
visible producer frontier/cohort history). Second A2/B3 all8 exact.
Unchanged controls A1/A2 themselves6/8 exact (6,7 differ; both
different visible histories). B0/B3 6/8 exact (3,6 differ; different
visible histories). Lane7 B0/B3 matches one of the controls; lanes3
and6 B0 differ from both controls. Visible output histories do not
prove equality of hidden prefill/member ordering or physical shape.

**Promising, unselected.** Do not dismiss the performance win or
assume its numerical correctness from the aligned witness. Preserve
the exact QK-only [source patch](rocm-long-attention-2026-12-10/qk-page-writer.patch)
and actual evidence. No runtime mutation accepted, no new full
workspace gate (required last on a genuinely accepted assembled
implementation). X2 overlay reversed, main clean, VRAM250830848,
busy0, no KFD owners, all owned jobs joined/acknowledged.
No fresh Everyday/Standard campaign or vLLM comparison in this
unit. Prior R4/R2 rejection unchanged.

Next coherent X2-07 slice: recover actual ordered ragged
prefill/member shape history for the existing Long corpus (minimal
diagnostic aggregate/replay of the differing cases, reuse model
state/logit witness). Separate the baseline shape sensitivity from
candidate arithmetic effects; isolate page hoist alone if needed.
Keep the measured QK candidate and reusable primitive, not a
production selector. Qualify actual varying frontiers and state
publication, then run the full workspace gate last if selected.
Continue exact tiled attention, independent batched GDN preparation,
wider reusable projections, shape-stable scheduling, X2-08–13.
Retain other owner/host scopes. The older full historical reading
chain was not exhaustively reread in this unit; the current master,
new history, owning plan, baseline, parity/compounding and directly
relevant prior QK/paged records were reviewed before the overlay.
Expand remaining historical records when touching their areas.

## User follow-up: compound Long wins; extended workload qualification

User explicitly favors the measured Long improvement over the sub-1%
short-workload throughput costs, if medium/context scaling supports it.
Do not impose a universal no-regression rule or arbitrary gain floor.
Prefer the simple shared QK primitive over per-prompt tuning if numerically
qualified. This is approval of the performance trade-off, not a waiver of
source arithmetic, ownership, or completion.

Unchanged retained A/B executables, original native2B/context18432/page128,
24GiB device/16GiB host, C8 R64 and C1 R256. Fresh ABBA of Everyday
(cap128, natural EOS) and Standard (cap64) at C8, and those two profiles
plus Long(cap64) at C1; three distinct requests per singleton sample,
eight per concurrent sample. Means of two p95 TTFTs/rates per arm:

|Cell|A TTFT s|B TTFT s|A tok/s|B tok/s|TTFT change|Rate change|
|---|---:|---:|---:|---:|---:|---:|
|C8 Everyday|1.935817|1.913137|112.09270|112.11745|-1.17%|+0.02%|
|C8 Standard|3.781365|3.754506|90.58760|90.82265|-0.71%|+0.26%|
|C1 Everyday|.215162|.213971|40.96130|40.70455|-0.55%|-0.63%|
|C1 Standard|.459952|.457145|34.57965|34.55925|-0.61%|-0.06%|
|C1 Long|6.950189|6.584084|7.41030|7.70420|-5.27%|+3.97%|

All100 additional measured requests complete, all50 cross-arm paired
IDs/prompt hashes/usage/finish exact, same dispatches per cell and actual
state policy. C8 Everyday780 delivered tokens/wave,101780 dispatches;
Standard512/62117. C1 Everyday260/122914, Standard192/119910,
Long192/464145. Both singleton Long candidates6.570137/6.598032s beat
both controls6.927725/6.972654s. Same admission inventories:
C1 model7199916980B, host upper15026881308B;
C8 model10662499488B, host upper15324855104B. Eight native processes
retired. No new vLLM comparison or broader geometry claim.
Raw evidence X2 tmp/zg-c8-long-attribution/qk-medium/ and
qk-medium-c{1,8}.log, L5 qk-medium.py.
The performance case is positive: near-neutral medium/short throughput,
repeatable absolute Long latency gain, no extra resource or launch cost.

### Ordered real Long calls: resolve the shape-sensitivity distinction

Reuse the actual SDK population/greedy route with a temporary ordered
call trace (session label, phase, readout, base, row count and member
order); no permanent instrumentation or fixture. Correct the stale
paged observation capability expectation in this diagnostic to None,
keep the original retirement checks. Two actual original8-prompt Long
waves per arm, normal arrival order0..7 and reverse7..0; original
cap64/C8 R64/page128/context18432/24GiB/16GiB, no new source or budget.
Each A/B wave has exactly380 ordered calls and397642 forward dispatches.
All760 full ordered call signatures match cross-arm, all16 complete
output ID sequences exact (32 actual requests,2048 output tokens).
Changing order within the unchanged control changes lanes0,1,2,4,6;
the candidate changes precisely the same five output sequences, each
matching its corresponding control order. This establishes baseline
member-order sensitivity independently of the QK implementation;
it is not a universal cross-shape equivalence proof or a forensic
recovery of the original untraced HTTP history. Keep X2-09 numerical
shape invariance open. No new same-ordered-call candidate difference.

Both full SDK lifecycle/retirement tests pass, including the original
retained host/tokenizer and device-context checks. Existing physical
direct compact paged attention differential (19.91s) and compact
attention both head geometries/fault differential (61.40s) pass.
Reuse prior all48 aligned full-state/readout/withheld/next-decode
comparisons. No need new evidence fixture for every helper.
Raw X2 tmp/zg-qk-shape/{A.log,B.log,compare.txt,run.log,
actual_direct_compact_paged_attention.log,
compact_attention_matches_capacity_calls.log}; L5 temporary trace.patch
and replay.sh. Both diagnostic overlays removed from X2 before
physical work; all owned X2 jobs retired. Not a serving speed comparison.

Decision: select the one-file QK patch as tested, without additional
runtime thresholds, model-specific wiring or altered member partition
policy. Long gains at C1/C8, medium near-flat, sub-1% short rate costs
explicitly acceptable. Original arithmetic/order and physical admission
unchanged. The old R4/R2 subgroup/PV variants remain rejected. Full
workspace gate on this assembled source passed all13 phases
(L5 tmp/zg-qk-shape/full-gate.log). Selected runtime change; no fresh
vLLM, wider context or other backend performance claim.
