# ROCm — complete 11 Dec continuation history, design decisions and open work

This companion closes the history gap after the
[10 Dec flight-boundary master](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md)
and [its full history](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md).
The original design, exact chronology, source and prior negative
experiments remain in those records and their predecessor chain.
This is a user-requested navigation snapshot, not new tracking authority.
Live source/tests, AGENTS.md and owning TODOs take precedence. Do not
use historical next-agent prompts as current execution instructions.
Accepted measured runtime at recovery a4f311393f8f707d07c80f35ac0ffc7821b1d63e;
a parallel 0.8B paging candidate was in flight during documentation.

## A. Every intervening checkpoint

Ordinal counts are from the reachable history at the verified accepted
runtime (1302 commits). Earlier intervals1–1288 are fully mapped in
the previous master §3 and earlier exact chronological ledgers.

### 1289 — 6b47ecb76161a0754fe66b3fcf3aaf030ee6a07c

10 Dec comprehensive flight/workspace documentation checkpoint.
Runtime418f49f7 unchanged. All13 gate phases and the retained
GDN scratch qualification are already complete, including48 state,
760 ordered calls,16 output sequences and tight-fit no-retention.
Do not repeat that recovery.

### 1290 — 9de02c4e3cb7d890d54ec8299cdaeb36bb8e624f

Generic aligned four-score packed-paged QK writer. Existing ordered
four-key reduction retained. One 128-bit store only with packed paged
KT4, four-token pitch and aligned16B view; per-score masked-dot/finite
certification and scalar ragged/misaligned fallback. One shared
kernel, no extra dispatch/scratch/table/lease or model-specific selector.

Actual integrated20 operator geometries (8Q/2KV,24Q/4KV, misalignment)
exact, guard and sticky fault controls pass. 16K450.383→405.344us;
all48 state/readout domains and760 ordered Long calls/16 sequences
exact. Four clean ABBA servers,192 requests; actual equal work.
Throughput Micro/Short/Everyday/Standard/8K/16K:
-.552/-1.217/-.118/-.310/+1.348/+2.299%; TTFT
+.626/+.570/-.075/+.518/-1.353/-2.423%. Both candidate arms beat both
controls at8K/16K. Long untraced HTTP variation exists in both controls
and candidates; 94/96 matched IDs total; fixed-shape evidence exact.
All13 workspace phases pass. No new geometry specialization.

### 1291 — ce71676d8b80bbe3de6fd7949931f0ae2e3cb4b0

Realistic longer workload corpus, original engineering excerpts plus
eleven frozen October architecture docs at db3106d6, no generated filler.
30720/512 and61440/1024 targets leave input tolerance + generation
headroom within32768/65536. Original six prompt identities preserved.
Long64 preparation not runtime support. Original tokenizer used.

### 1292 — 58fb592e6e96894c7fb6aeab46c490e8e1302c81

Actual original BF16 three-model vLLM refresh on X2 with optimized pinned
vLLM0.33.0. Canonical caps8/128/128/256/256/256, not previous rapid64
8K/16K caps. 2B C1/C8 and0.8B C1 all six, some0.8B C8/27B arms
missing under bounded campaign. First actual 2B C1 30720:512 input30714,
507/512 output, TTFT16.887/12.542s, raw15.4113/7.8447tok/s.
One pair. 209/218 requests,88 matched pairs,11 clean lifetimes.
Raw old family retained; later recovered incomplete cells are in current
numeric baseline. No inference source change.

### 1293 — 7bccce4158c574d2eee764f1226a62927de48b40

User requested explicit input/output naming and equal-output comparison.
Use one actual smaller output arm, estimate only the longer arm's
post-first-text intervals by (S-n)/(L-n); keep measured TTFT and client
backlog, actual dispatch offsets. C1 subtract summed saved durations;
one-wave C8 subtract change in latest completion. Both real if equal
totals. No synthetic results for missing/invalid/timeout/refused arms or
unmodeled refill. ABBA/BAAB normalize each pair, not pooled synthetic
arms. Retain original raw rate/length guard. Long-output text-only client
bound16384, prompt512KiB, request3600s, original aggregate/SSE bytes
bounded; detailed wire observations512/600s unchanged. Source-free
bench/comparator/lifecycle/matrix checks pass.

User refined grouping: 32K/1K instead of 32K/2K; keep512 variant.
16K-output stress tier added. Do not infer generation from output cap.

### 1294 — 1997e92539b1ee26f919e220e60c7c1acddbab8f

Numeric input:output labels, both64K input variants Extended. Medium
crossed grid 1024/2048/8192 ×128/256. Same rendered prompt/warmup bytes
for each cap pair; same task/source start and nested excerpts across
input sizes. All13 actual tokenizer-prepared profiles,8 distinct lanes
and warmup. New1K/2K prompt family changes original prompt bytes;
8192:256 and non-Medium existing bytes preserved. Reuse only actual
identical populations and settings, never relabel historical 1K/2K.
27B independently renders same Medium bytes/counts, own tokenizer
identity. Portable hyphenated filenames/IDs; legacy aliases only.
No inference changes.

### 1295 — 4cca193ca57f6761dd14fd4219e4089ed5fcdcc5

Complete all24 small-model C1/C8 new-family Medium paired cells:
132 matched requests,220 fresh +44 verified reused completions.
Historical and new population results separate. 2B C8 normalized
1K/128 near parity, 1K/256 -10.6%, 2K/8K both caps native ahead.
0.8B C8 8192:128 equal1024 output, TTFT82.187/19.037s,
11.378/39.541tok/s. 0.8B C8 16384:256 all8 native time out;
2B C8 30720:512 one completes/seven timeout despite actual fit.
27B C8 short pair complete, two old cap64 peers missing.
Combined545/569 completions,51 paired cells/256 request pairs,
28 clean lifetimes. No inference change; genuine deadline blockers,
not hardware refusal or speed measurements.

### 1296 — 0a3fc9275c81bdb4afd3016299724e478c128b1e

User objective now explicit: beat optimized vLLM in TTFT, post-first
generation cost and equal-output throughput for each of original
0.8B/2B/27B on every13 profile, C1/C8 then relevant admitted wider
cohorts. Short diagnostic, not final exemption; do not average away
losses, missing coverage or measurement noise.

Finite server-owned response lifetime, default180s, positive≤3600s.
Core policy, ServerBuilder, control ServeOptions, client ServeBuilder,
typed ServeDoc, CLI --response-timeout-secs and control settings.
One absolute deadline before semantic/embedding admission, carried
through foreground/nonstream/stream, Responses background/terminal/
replay and realtime original owners; no deadline reset. Original
socket/speech progress and shutdown/fault/admission unchanged.
Cold bound and queued receipt cancellation/retirement tests pass.
All13 gate phases. Actual explicit540s recovers both prior native
timeouts (16/16 complete, provider-bound IDs, no refusal):
0.8B C8 16K TTFT340.057/37.466s, normalized5.0863/31.4892*tok/s
(1897/1940 actual), post-first129.020/156.931ms.
2B C8 30720:512 TTFT143.730/117.849s, normalized19.9762*/18.2731
(3844/3763), post-first89.877/269.913ms. Retained matched vLLM arms.
No inference speedup from lifetime. Combined561/585,53/272,30 lifetimes.

### 1297 — e346b2deeed933cb465048b455e13ec0da3fdcfc

Decouple ordinary text generation1024 from detailed observation512.
Shared CLI/router serving output policy; pre-admission observation
refusal, no silent trace truncation. Actual requested-cap decoder/
presentation charges, no larger default observation allocation.
Background replay actual max_tokens+8 slots, additional metadata
owner reservation above old512 allowance, original finite bytes.
Context32768 and original one-shot/captured limits retained.
Real2B/0.8B C1 30720:1024 at32768/24GiB actual30714 input:
2B 948/881 output natural stop, TTFT16.846/12.518s,
normalized19.7131*/8.4569, post-first31.635/104.155ms.
0.8B 825/848,18.509/10.773s,8.7125/9.4126*,92.451/93.294ms.
Both native HTTP observations1024 refused400 before inference.
Recovered both historical27B C8 cap64 vLLM arms: all16 complete,
512/512 output for each, TTFT29.774/17.774 and79.150/36.887s,
rates10.2825/14.0526 and5.0782/8.9994. Both losses, not new full-cap
Medium family. Full gate9+4 recovered and optional stale513→1025
boundary test passed. Combined581/605,57/290,35 lifetimes.

### 1298 — 325ebe0b761a16a471ecb912ac4522fc01846157

Native HIP V2 source/resident extent65536, transport65536 distinct
from actual source and admission. Preserve other contracts/CUDA32K,
one-shot bounds, original page-size and4096-member table bound,
cold group-fit fallback. Initial64K contiguous16GiB preflight
requested18860204828>17179869184B before physical work.
Correct paged host upper bound: zero only vector planes on empty
paged root initialization (3x actual vector bytes), retain complete
4x snapshot and all other resource/device bounds. Actual32K/64K R64
paged same prefix,24GiB device/16GiB host: exact42 domains at32768,
prefill32785/decode32786, withheld unchanged and repeated logits
exact. 105.96s physical pass. Actual2B C1 61440:1024 R512/page128,
61433 input,1024/1024 output; TTFT56.284/37.112s,10.4004/4.4655tok/s,
post-first41.219/187.876ms, model9643776692B/host16703357724B.
One actual pair, both measured, all13 phases pass. Separate first
20GiB test exposed fixed16GiB native compiler domain requirement.

### 1299 — 8cc881023d93489c14627fa5f24aba6337219f02

User authorized larger host admission for contiguous reference.
Resident HIP source context carries actual already registered
finite process HOST allowance (minimum16GiB), exact canonical
arbiter/key, matching detached compiler leases and reusable context.
Captured/shared qualification retains fixed original caps.
No alternate domain, bypass, OS change or default increase.
Actual2B same R64 contiguous/page128 differential,65536 context,
24GiB device/20GiB host, real61445 input; all42 domain digests
at32768/61445/61446, full terminal/following logits exact,
withheld preserves state. Contiguous host upper19062612764B,
paged16703357724B,217.76s, clean retirement. All13 phases pass.
Not independent Torch oracle or speed measurement.

### 1300 — fa84793cfc3808a19ec37a01038f612806ed0cd0

Explicit native ROCm host admission through --host-mib, typed
serve.host_mib, HipSourceBudget::with_host_bytes. Default16GiB,
finite min16GiB and larger cap checked against observed OS/cgroup
ceiling and original arbiter; no conflicting cap/live resize,
non-native source overrides rejected. Actual0.8B C1 61440:1024
context65536/24GiB/20GiB native host R128 contiguous,61433 input,
1024/1024 output length. TTFT63.471/33.147s, rate4.1919/4.7811,
post-first176.739/176.957ms, latency244.275/214.174s.
Host19062010652/model7164447412B, no refusal. Generation near
parity, prefill gap. Initial launcher lifecycle schema mistake
corrected; actual pair and all13 gates pass. Combined585/609,
59/292,39 clean lifetimes.

### 1301 — d75eedd69bdcef7bbe09f673b2a44a06be28407a

Concurrent user/other-agent common AGENTS.md and .gitignore scope
commit. No inference source change. Preserve actual shared rules
and tracking refs. No push or trust change by this recovery.

### 1302 — a4f311393f8f707d07c80f35ac0ffc7821b1d63e

Native HIP V2 source context81920/shared transport output16384;
other numerical/source, legacy and one-shot bounds remain
independently limited. Detailed observations512. Explicit
--response-mib/serve.response_mib1..16 default1 applies existing
finite emitted-byte admission, body/store quotas separate.
Replay base metadata threshold independent of observation count.
Original per-request decoder/presentation charges; no large
default trace. Actual2B R64/context81920/24GiB/20GiB real77824
input contiguous/page128 same state/logits through77825, exact42
domains at65536/77824/77825, withheld unchanged,304.43s pass.
Host20471898908/17522819868B, model10273573556/10273583796B,
root1027276800/reserve4109107200B. Source binding/optional HIP
boundary and original presenter16384 terminal pass.

Actual2B C1 61440:16384 input61441, context81920/24GiB, native
R512/page128/20GiB host/16MiB wire/1400s lifetime. Native5446
and vLLM5687 output, both natural stop. Native/vLLM TTFT55.619/
36.985s, latency285.577/1139.935s, raw19.0697/4.9889tok/s;
common5446 native measured19.0697 vs estimated vLLM4.981747,
3.827914x rate, TTFT+50.38%. Post-first42.233/193.976ms.
Native2527810 dispatches, no errors/refusals, actual oversized
observation400. Both actual provider lifetimes clean. Physical
generation >1024 proven, not actual16384 physical output or
full-length background replay. All13 assembled phases pass
(original11 plus recovered portable-release/tooling on unchanged
source). Accepted signed runtime synchronized. Combined587/611
requests,60 paired cells/293 matched request pairs,41 lifetimes.
No inference kernel optimization in this capacity checkpoint.

## B. Full result and experiment concordance

### B.1 Inherited records before 11 Dec

The prior master §§2–5 and history §§A–F preserve the initial design,
every earlier reachable commit interval and exact old experiments.
Read the actual documents in the required order. In particular:
[real-workload retest review](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md),
[Long attribution](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md),
[complete prior baseline with follow-ups](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md),
[parity architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md),
[compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md).
The prior complete history inventories surviving originals; use its actual
earlier documents rather than substitute this index. Original October
unrecovered records remain explicitly identified in prior master §3.1.

### B.2 QK writer decision and unselected alternatives

Initial actual 2B C8/R64/page128 Extended cap64 normal/reverse:
wave22.106/22.064s, device union18.999/19.138s, idle3.107/2.927s,
QK3.797/3.762s, PV1.725/1.752, norm.891/.912, FFN/projections
7.876/7.940. Long corresponding wave58.500/58.210, device
50.516/50.143, idle7.984/8.067, QK14.425/13.514, PV8.280/8.627,
norm3.408/3.457, FFN15.048/15.115. Flight boundary1.860/1.693
(8K),5.138/5.126 (16K); nested host waits not additive.
Long packed QK28728 calls12.808/12.220s; normal gridY2
22524 calls9.572s. Actual launcher four query heads per KV, row tile16.

Static8/2 geometry mostly1–2% win, one terminal tail10.3%.
Fixed16/unroll/key2/key8 and exponent-shortcut variants not
selected; retain exact useful primitives. Generic aligned vector
writer with fully-visible tile branch chosen over specialization.
Standalone screen all8/2 and24/4 plus deliberately misaligned
views exact; no claim from operator alone. Actual selected serving
and state qualification in §A1290 and prior baseline's 11 Dec
follow-up. All previous rejected grouped R4/R2, actor-only/table
coalescing, unrestricted wider prefill and persistent workspace
cache remain unselected. Do not blindly revive.

### B.3 Benchmark and capacity decisions

Read [complete 11 Dec numeric baseline](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)
in full: it retains every measured cell, raw and normalized time/rate,
actual output and historical/new family, incomplete and recovered
scope. Initial [11 Dec baseline](ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md)
retains old population results and first30K pair. The raw results and
generator manifest are still available on execution host. All changes
to labels/caps and user priorities are in §A and the [workload
specification](../../tools/serve-workloads/README.md). Do not conflate
the first eight labels, ten-profile revision, and final13-profile grid.

Important causal distinctions: 16K/30K cohort deadline failures were
actual timeouts after admission, recovered by finite lifetime, not
memory fit or speedup. 64K contiguous16GiB and fixed native16GiB
reference policy were preflight refusals; corrected explicit host
allowance and paged root pricing permitted tests. 80K capacity
witness compares same native arithmetic across storage policies,
not independent reference. Natural EOS5446/5687 under cap16384
is valid full-cap benchmark, not evidence of all16384 physical
generation. Full-prefix tokenizer re-decode cost diagnostic
0.021ms@128,0.955ms@5446,2.942ms@16384 in original Python binding;
native delivered chunk mean intervals41.278/41.874/42.627/43.120ms
across quarters. No attribution of that slope to tokenizer alone.
Retained background replay independent byte/storage quota remains
open; no unlimited log or silent truncation.

### B.4 0.8B actual C8 attention attribution and recovery

[Recovered physical attribution](ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md)
contains complete measured scope, source mapping and exact kernel/
interval summary. Actual eight shared8192:128 prompts, ordinary SDK
text, R64 contiguous,1024 total output,201515 forward dispatches.
Last first text80.179775s, device union78.472457s, idle1.707318s.
Generic score_members28.656954 and value_members41.893991 seconds,
6162 calls each, ~88% of wall. Whole wave87.867187s. This is now
the largest measured safe opportunity; don't optimize inclusive
hipEventSynchronize time as if it were removable host work.

[Harness recovery](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md)
records the first diagnostic build failure, runner filename mismatch,
schema error, outer deadline, reported tree-leftovers verdict, actual
retry/cleanup, and specific next-phase cleanup tasks. No inference
crash or known root cause of chat interruption. Another execution
lane began R64 direct-paged 0.8B qualification during recovery;
its result is a distinct in-flight candidate. See timestamped
observations there; verify actual current status instead of
restarting it.

## C. Current architecture and implementation boundaries

Retain previous master §2 in full, not a simplified design. Current
source adds the aligned QK writer and capacity policy, not another
inference engine. Model source authentication and native numerical
identity remain independent of workload labels. Request transport
maximum, source numerical/profile limit, configured model capacity,
actual prompt+output extent, physical host/device fit, detailed
observation limit, wire byte limit, replay quota and response deadline
are distinct. User-authorized host admission is a finite configured
ceiling, not free RAM, alternate arbiter or entitlement. StateRoot,
ledger, prepared command, ownership, cancellation, unknown completion
quarantine and immutable page backing remain original owners.

Immediate source map: previous master §9 and current master §9
preserve all relevant files. For 0.8B inspect source selector,
forward geometry, cohort attention/members, direct_hip and packed
ordered kernels. For output/host capacity inspect core run_policy/
numerics, router dispatch/token_metrics, source loader/plan,
HIP native context and reusable host ownership, text_execution cold/
layout, serving server/body/transport/Responses replay, canonical
CLI/ServeDoc/configuration. Do not mistake a test/benchmark helper
for a production capability.

## D. Remaining work, classification and owners

Full actual owning checklist:
[model-execution TODO](../plans/model-execution/TODO.md),
[full implementation plan](../plans/FULL_IMPLEMENTATION_PLAN.md)
and all plans in the master §8. This snapshot is not a replacement.
Priority order:
1. Recover any concurrently running 0.8B C8 paging candidate;
   if not accepted, qualify same-R64 direct paging independently
   of singleton R256. Actual full state/logits, terminal/withheld
   and ordered calls, real shared Medium/Long A/B, actual fit and
   no regression in original owners. Reprofile after selection.
   If still losing, isolate PV/QK and exact grouped arithmetic
   rather than force unsupported shape or generalize selector.
2. Remaining all-model baseline: 0.8B C8 30720:512 and C8
   30720:1024; 2B C8 30720:1024; both small-model C8 Extended
   actual fit and completion; 0.8B 61440:16384 C1; 27B full-cap
   crossed Medium and all other feasible missing Long/Extended
   and cohorts. Verify actual source/cap/host/device; no arbitrary
   27B large-fit claim or reduced-cap substitution. All13 ×3 ×
   C1/C8 is final objective, not a mandatory rerun per change.
   If newer evidence exists, update this list from live data.
3. X2-07/12 exact attention, residual 2B long TTFT, 27B measured
   projections/attention, independent GDN prep and wider exact
   projections. Protect existing 2B long-generation advantages.
4. X2-08 actual legal HIP capture/provider, compact stable replay
   only after ownership and legality; X2-09 shape-stable refill
   and order-sensitive arithmetic, mixed arrivals, fairness/eager
   delivery. X2-10 independent admitted transfers only where
   genuinely needed. X2-13 source-trained target-authoritative
   MTP, no new unapproved inputs.
5. X2-11 remaining physical full16384 output/retained replay and
   high-position independent source oracle, larger admitted
   contexts/widths beyond81920 when useful. Investigate exact
   incremental text presenter only on measured host cost, with
   Unicode replacement/flush behavior unchanged.
6. Harness cleanup in linked note. Consolidate simple helpers and
   actual job ownership/deadlines, no new ceremony.
7. Separate CUDA27B numerical correctness, A1 eager delivery/
   wider/graph work, desktop maintenance, other hardware/input
   gaps, Vulkan/compiled/distributed/multimodal future lanes.
   All actual pending plan items and historical conditions remain.

## E. Evidence and reproduction map

[Completed source recipe archive](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/README.md)
contains exact L5 run-local source and small retained recovery records.
Earlier [original October archive](../archive/2026-q4/docs/original-design-2026-10/README.md),
[Long variants](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)
and [flight recipes](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md)
remain intact. The prior companion §E is the map for older artifacts.

All paths below relative to repo; raw evidence host-local, retain:
|Run dir under tmp/|Role and actual artifacts|
|---|---|
|zg-takeover-20261211|L5 record.md, profile-extended.sh, qk-geometry.py; X2 zg-workspace-reuse/takeover-extended-20261211/{run.log,laps.txt,summary.jsonl,trace*csv}; prior Long boundary/|
|zg-qk-static-20261211; zg-qk-writer-20261211; zg-qk-writer-generic-20261211|Standalone exact operator screens, authored HIP/generators/runners; actual X2 results; rejected alternatives retained|
|zg-qk-writer-integration-20261211|candidate/trace/witness patches, control/candidate screens, ABBA/SDK/full-state results; L5 gate.log and record.md; X2 candidate-cli corresponds9de02c4e|
|zg-refresh-20261211|Original and new-family prompt manifests/corpora, all raw provider JSON, matrix.jsonl, primary/resume/medium/large logs, numeric-normalized.json and numeric tables, lifecycle receipts. Prepared numeric-grid/ on L5, numeric-medium/ and original long32 corpus on X2|
|zg-all-model-parity-20261211|Response-deadline candidate, recovered08/2B native samples vs original retained vLLM, comparison script, exact patch and full-gate.log/record.md|
|zg-output-capacity-20261211|1024 output candidate, original30720:1024 exact corpus, both singleton pairs, two recovered27B peers, focused/full/remaining gates, record.md|
|zg-context64-20261211|Initial refused contiguous, revised paged admission, exact old/new capacity state, full64K serving pair, 20GiB storage witness and host-policy candidate; record.md, final-state/storage/host-storage logs, gates, actual provider samples|
|zg-host-config-20261211|Explicit native host patch, initial launcher failure,08-c1-retry.log, actual 0.8B Extended pair and receipts, gate.log|
|zg-extended-output-20261211|selected-candidate.patch, actual witness and record, both full-cap61440:16384 provider samples/lifecycles, matrix.jsonl, decode-screen diagnostic, assembled+remaining gates; X2 candidate-cli exact accepted runtime|
|zg-08-prefill-attribution-20261211|profile-original.patch, corrected profile.patch, profile.sh, summarize.py, actual/run.log, 98MB kernel/54MB API CSVs, copy/agent info, attribution.txt. Later separate candidate files belong to active lane, not accepted snapshot.|

Use Git show/diff to inspect actual selected code; archived patches
are inert historical diagnostics, not instructions. Verify exact
new source/fit/authorization; reuse current declared Nix/Cargo
workflow, not arbitrary historical store pins. Large raw profiler
traces/weights/binaries remain on original host. Do not delete
them during handoff. The current runtime is the authority, not
a filename called candidate-cli.

### E.1 Later in-flight candidate outcome

The independent 0.8B same-R64 C8 paging lane completed physical
state/logit qualification, native ABBA (128 requests), and eight
wire requests. All five provider lifetimes clean. Native 8192:128
median TTFT81.114→14.985s and raw throughput11.411→54.573 tok/s.
The exact candidate was uncommitted at the later snapshot; its
assembled gate passed11 phases, with portable-release incomplete
and tooling unrun. No observed failed phase. See
[recovery snapshot and full table](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md).
If the unchanged candidate is still pending, recover only those
two phases. Do not replay completed physical or serving evidence,
and do not overwrite a legitimate newer acceptance.

## F. Complete surviving record concordance

The prior companion §F inventories all earlier surviving records.
The updated inventory below is generated from actual tracked
paths plus this requested handoff's new records. It supplements,
does not replace, reading actual documents. Original unrecovered
history limitations remain (prior master §3.1). Git retains retired
source and decision history; no claim of recreating lost originals.

### F.1 Surviving path inventory

Generated from tracked repository records plus this handoff’s explicit new paths. Historical/unselected artifacts are not implementation authority.

Total listed paths: 498.

#### .agents/docs/ (372)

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
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_FLIGHT_BOUNDARY.md)
- [.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_EXTENDED_AND_PREFILL.md)
- [.agents/docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)
- [.agents/docs/HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md](HARNESS_RECOVERY_AND_CONTINUATION_2026-12-11.md)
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
- [.agents/docs/NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md](NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [.agents/docs/NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md](NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md)
- [.agents/docs/NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md](NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md)
- [.agents/docs/NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md](NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md)
- [.agents/docs/NEXT_AGENT_2026-12-09_KV_STORAGE.md](NEXT_AGENT_2026-12-09_KV_STORAGE.md)
- [.agents/docs/NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md](NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md)
- [.agents/docs/NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md](NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md)
- [.agents/docs/NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md](NEXT_AGENT_2026-12-10_FLIGHT_BOUNDARY.md)
- [.agents/docs/NEXT_AGENT_2026-12-11_EXTENDED_AND_PREFILL.md](NEXT_AGENT_2026-12-11_EXTENDED_AND_PREFILL.md)
- [.agents/docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md](NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [.agents/docs/OPERATOR_AND_FUSION_CATALOG.md](OPERATOR_AND_FUSION_CATALOG.md)
- [.agents/docs/ORIGINAL_DECISION_REGISTER_2026-10-17.md](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
- [.agents/plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch](../plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch)
- [.agents/docs/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)
- [.agents/docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md](PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
- [.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [.agents/docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [.agents/docs/REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md](REAL_WORKLOAD_PERFORMANCE_REVIEW_2026-12-10.md)
- [.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [.agents/plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch)
- [.agents/docs/ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md](ROCM_08_C8_PREFILL_ATTRIBUTION_2026-12-11.md)
- [.agents/docs/ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md](ROCM_C8_LONG_ATTRIBUTION_2026-12-10.md)
- [.agents/docs/ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [.agents/docs/ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md](ROCM_DIRECT_PAGED_HISTORY_AND_OPEN_WORK_2026-12-10.md)
- [.agents/docs/ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md)
- [.agents/docs/ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md](ROCM_EXTENDED_AND_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-11.md)
- [.agents/docs/ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md](ROCM_FLIGHT_BOUNDARY_HISTORY_AND_OPEN_WORK_2026-12-10.md)
- [.agents/docs/ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md)
- [.agents/docs/ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md](ROCM_NUMERIC_WORKLOAD_BASELINE_2026-12-11.md)
- [.agents/docs/ROCM_PARITY_ARCHITECTURE_2026-12-09.md](ROCM_PARITY_ARCHITECTURE_2026-12-09.md)
- [.agents/docs/ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [.agents/docs/ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md)
- [.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md](ROCM_REAL_WORKLOAD_BASELINE_2026-12-10.md)
- [.agents/docs/ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md](ROCM_REAL_WORKLOAD_BASELINE_2026-12-11.md)
- [.agents/docs/ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)
- [.agents/docs/ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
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
- [.agents/docs/archive/original-design-2026-10/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md](../archive/2026-q4/docs/original-design-2026-10/COMPREHENSIVE_MULTIMODAL_DESIGN_HANDOFF_2026-10-15.md)
- [.agents/docs/archive/original-design-2026-10/DESIGN_EVOLUTION_V3_SNAPSHOT.md](../archive/2026-q4/docs/original-design-2026-10/DESIGN_EVOLUTION_V3_SNAPSHOT.md)
- [.agents/docs/archive/original-design-2026-10/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md](../archive/2026-q4/docs/original-design-2026-10/FULL_COMPREHENSIVE_AGENT_HANDOFF_2026-10-17.md)
- [.agents/docs/archive/original-design-2026-10/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md](../archive/2026-q4/docs/original-design-2026-10/PRIOR_ART_HISTORICAL_MASTER_HANDOFF_V2.md)
- [.agents/docs/archive/original-design-2026-10/README.md](../archive/2026-q4/docs/original-design-2026-10/README.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/README.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/README.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/actual/run.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/actual/run.log.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/attribution.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/attribution.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/bench.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/bench.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/bench.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/compare-abba.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/compare-abba.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/paging.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/paging.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile-original.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile-original.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile-retry.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile-retry.log.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.log.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/qualify-paging.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/qualify-paging.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/record.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/selected-candidate.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/selected-candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/summarize.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/summarize.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/wire-probe.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/wire-probe.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/wire-probe.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/wire-probe.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/witness.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-08-prefill-attribution-20261211/witness.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/build.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/compare-recovered.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/compare-recovered.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/record.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/recover.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/recover.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/recover.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/recover.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/response-deadline.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-all-model-parity-20261211/response-deadline.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/build.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/cli-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/cli-final.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/compare64.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/compare64.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-final.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-final.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-original.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-original.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-revised.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-revised.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-storage.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/context64-storage.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/edit.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/edit.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/explicit-host.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/explicit-host.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-envelope.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-envelope.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-selected.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-selected.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-storage.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/host-storage.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/original-state-test.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/original-state-test.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/record.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/revised.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/revised.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run-final.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run-final.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run-final.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/state-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/state-final.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/storage-test-full.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/storage-test-full.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/storage.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-context64-20261211/storage.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/2b-extended-native.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/2b-extended-native.log.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/2b-extended-vllm.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/2b-extended-vllm.log.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/build-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/build-final.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/candidate.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/compare-extended.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/compare-extended.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/decode-screen.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/decode-screen.log.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/decode-screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/decode-screen.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/explicit-host.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/explicit-host.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/extended-witness.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/extended-witness.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/make-witness.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/make-witness.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/matrix.jsonl.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/matrix.jsonl.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/prepare.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/prepare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/record.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/run-final.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/run-final.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/run-final.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/run-final.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/selected-candidate.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/selected-candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/witness.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-extended-output-20261211/witness.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/build.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/run.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/run.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-host-config-20261211/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/build.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/compare.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/compare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/output-capacity.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/output-capacity.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/record.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/recover-27b.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/recover-27b.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/recover-27b.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/recover-27b.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/run.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/run.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/test-limit.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/test-limit.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/test-limit.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-output-capacity-20261211/test-limit.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/make-screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/make-screen.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/screen.hip.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/screen.hip.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-static-20261211/screen.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/make-screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/make-screen.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/screen.hip.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/screen.hip.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-20261211/screen.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/make-screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/make-screen.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/screen.hip.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/screen.hip.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-generic-20261211/screen.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/bench.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/bench.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/bench.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/candidate.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/compare.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/compare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/prepare.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/prepare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/qualify.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/qualify.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/record.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/screen.hip.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/screen.hip.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/screen.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/screen.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/summarize.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/summarize.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/trace.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/trace.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/witness.patch.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-qk-writer-integration-20261211/witness.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/make-long-corpus.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/make-long-corpus.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/normalized-final.log.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/normalized-final.log.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-baseline-header.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-baseline-header.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-grid-manifest.json.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-grid-manifest.json.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-medium-27b-manifest.json.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-medium-27b-manifest.json.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-progress.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/numeric-progress.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/pairs.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/pairs.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/record.md)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/render-numeric-tables.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/render-numeric-tables.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/report-normalized.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/report-normalized.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/report-numeric.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/report-numeric.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume-27b.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume-27b.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume-27b.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume-27b.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/resume.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-large.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-large.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-large.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-large.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-medium.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-medium.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-medium.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run-medium.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-refresh-20261211/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/profile-extended.sh.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/profile-extended.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/qk-geometry.py.txt](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/qk-geometry.py.txt)
- [.agents/plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/record.md](../plans/model-execution/evidence/rocm-extended-prefill-2026-12-11/zg-takeover-20261211/record.md)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/README.md)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail-summary.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail-summary.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/detail.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare-profile.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare-profile.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/prepare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify-profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify-profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-borrow-access/qualify.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/binding_gaps.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/binding_gaps.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/compare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/compare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/native-replay.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/native-replay.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-medium.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-medium.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-replay.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/qk-replay.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/sdk-trace.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/sdk-trace.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/stages.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/stages.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/summarize.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/summarize.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/witness.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-c8-long-attribution/witness.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/boundary.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/boundary.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build-boundary.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build-boundary.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/prepare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/qualify.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-flight-plan/qualify.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-clean.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-clean.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-screen.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/build-screen.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/clean-bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/clean-bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/trace.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/trace.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-gdn-retile/witness.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/actor-screen.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/actor-screen.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build-detail.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build-detail.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/detail.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/detail.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare-detail.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare-detail.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/prepare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/run.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-host-enqueue/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/detail.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/detail.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/measured.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/measured.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/prepare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/qualify-profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-ledger-index/qualify-profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/compare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/compare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/replay.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/replay.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/trace.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-qk-shape/trace.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench-refined.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench-refined.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build-refined.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build-refined.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined-witness.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined-witness.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/refined.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails-projection.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails-projection.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/tails.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness-refined.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness-refined.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-r512-paged/witness.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/build-profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/build-profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/gaps.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/gaps.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/pairs.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/pairs.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-native.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-native.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-vllm.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/profile-vllm.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay-more.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay-more.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/replay.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/retokenize.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/retokenize.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run-more.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run-more.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/run.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace-summary.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace-summary.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/trace.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/vllm-trace.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-refresh-20261210/vllm-trace.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary-summary.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary-summary.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/boundary.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-boundary.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-boundary.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-clean.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-clean.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-screen.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/build-screen.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/fence.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/fence.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/gap-bands.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/gap-bands.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/long-gaps.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/long-gaps.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare-fences.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare-fences.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/prepare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/run.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/run.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/screen.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/screen.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/witness.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-table-coalesce/witness.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/alloc.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/alloc.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/bench.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/build.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/build.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/candidate.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/candidate.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/detail.patch.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/detail.patch.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/prepare.py.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/prepare.py.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/probe.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/probe.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile-candidate.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile-candidate.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/qualify-profile.sh.txt](../plans/model-execution/evidence/rocm-flight-boundary-2026-12-10/zg-workspace-reuse/qualify-profile.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench-r2.py.txt](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench-r2.py.txt)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench.py.txt](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/bench.py.txt)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/broad-paged-prefill.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/broad-paged-prefill.patch)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/coalesced-serial-tables.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/coalesced-serial-tables.patch)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/fixed-shape-c8-long-witness.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/fixed-shape-c8-long-witness.patch)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r2.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r2.patch)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r4.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/grouped-pv-r4.patch)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/interrupted-pv.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/interrupted-pv.patch)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/qk-page-writer.patch](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/qk-page-writer.patch)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay-r2.sh.txt](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay-r2.sh.txt)
- [.agents/plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay.sh.txt](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/replay.sh.txt)

#### .agents/plans/ (77)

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

#### .agents/prior-art/ (12)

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

#### .agents/research/ (24)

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

#### docs/ (13)

- [docs/CLI.md](../../docs/CLI.md)
- [docs/DEVELOPMENT.md](../../docs/DEVELOPMENT.md)
- [docs/ENGINEERING_SPECIFICATION.md](../../docs/ENGINEERING_SPECIFICATION.md)
- [docs/OPENAI.md](../../docs/OPENAI.md)
- [docs/PUBLICATION_AND_REVIEW_CHECKLIST.md](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md)
- [docs/README.md](../../docs/README.md)
- [docs/REFERENCES.md](../../docs/REFERENCES.md)
- [docs/WHITEPAPER.md](../../docs/WHITEPAPER.md)
- [docs/architecture-overview.svg](../../docs/architecture-overview.svg)
- [docs/model-benchmarks.svg](../../docs/model-benchmarks.svg)
- [docs/screenshots/README.md](../../docs/screenshots/README.md)
- [docs/screenshots/cli.png](../../docs/screenshots/cli.png)
- [docs/screenshots/web.png](../../docs/screenshots/web.png)
