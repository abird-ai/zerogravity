# ROCm direct paged KV, cohort execution and Long context — complete new history and open work

**10 December 2026.** Runtime accepted `db77d1d8`; documentation checkpoint
`5a34f8d8` (1,275 reachable commits before the new handoff). L5 is the only
source-authoring host. See the [current master handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md),
[copyable prompt](NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md), and
[CURRENT_BASELINE](CURRENT_BASELINE.md).

This companion extends, rather than replaces, the complete
[history through compact KV and zero suffix](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md).
The previous master and its historical chain retain the initial design,
original decisions, all earlier source changes, qualification, negative
experiments and pending work. Read the current master first; the literal
chronological records below retain earlier instructions and statuses for
provenance, not authority. No new model, benchmark, runtime code or acceptance
gate is introduced by this handoff.

## A. Every new checkpoint since 35c8d9d6

This is the complete eight-commit interval. The preceding history ledger
covers ordinals 1–1267; the original exact Git diff is the implementation
record. Documentation-only commits do not imply a runtime change.

|Ordinal|Commit and original UTC author time|Original subject|
|---:|---|---|
|1268| `8fe5ed69` · 2026-12-09T15:58:40Z|docs: hand off compact KV storage and recovered zero-suffix work|
|1269| `bbd6d453` · 2026-12-09T17:09:56Z|feat(hip): integrate direct compact paged resident text state|
|1270| `a446d53d` · 2026-12-09T17:40:04Z|perf(hip): select direct paged KV for long singleton serving|
|1271| `ac1e6d4c` · 2026-12-10T00:42:35Z|perf(hip): select direct paging for long-capacity C8 serving|
|1272| `5a3f1bbc` · 2026-12-10T00:42:35Z|perf(hip): batch compact page append and ragged decode attention|
|1273| `98a21c16` · 2026-12-10T01:14:45Z|perf(serving): scope prompt encoding scratch to tokenization|
|1274| `db77d1d8` · 2026-12-10T01:14:45Z|perf(hip): batch paged prefill within preferred grouped tile|
|1275| `5a34f8d8` · 2026-12-10T03:07:47Z|docs(hip): record rejected grouped Long PV variants|


### A.1 Implementation and decision crosswalk

|Checkpoint|What landed; why; what did not land|
|---|---|
|8fe5ed69|9 Dec compact KV handoff, complete earlier history/concordance and next prompt. Historical; no runtime change.|
|bbd6d453|Integrate explicitly admitted direct compact HIP page append/attention into the original prepared resident execution. Private partial-page COW, inherited immutable full pages, actual address binding/guards, aggregate host accounting, native source arithmetic and completion preserved. Physical primitive, full-state and ragged/serving scopes below. No default policy at this point; source/GPU gate, not full acceptance.|
|a446d53d|Widen page metadata admission through the original backend host owner (not dense/operator 32MiB cap); qualify actual27B six-head and unknown completion, C8 explicit and Standard ABBA; select only native2B C1 R256, aligned >=16K context page128, cold contiguous fallback. Health exposes actual policy. Full13 phases pass.|
|ac1e6d4c|Select measured active8/cohort8 native2B aligned >=16K long-capacity page128 with original R64 plan and maxappend64. Cold typed refusal retains normal contiguous preparation. Unforced actual C8 Micro/Short/Standard24 exact.|
|5a3f1bbc|Batch one changed page per independent member and single-query direct QK/normalization/PV; no padded reduction, one real address-table transfer. Reuse exact append arithmetic and completion guard. C2/4/8 state,27B C2 six-head, all96 C8 ABBA exact. Full13 workspace phases pass.|
|98a21c16|Scope original tokenizer scratch reservation to actual worker encoding; ingress still holds durable prompt/presentation charge and exact token bound, actual Vec capacity checked, typed deferred admission refusal. All134 engine tests and real C8 Long8/8 at original16GiB host policy. No host cap increase.|
|db77d1d8|Generalize aligned direct member prefill over original score/packed-Q arenas; reject unrestricted Long tiles, retain only 8Q/2KV whole preferred score-tile fit, previous per-member fallback. Exact same-shape model witness; Micro/Short/Standard96 exact before narrowing; final scoped Long6 matching visible histories exact,2 different histories unmatched. No six-head multi-query selection. Last runtime commit.|
|5a34f8d8|Recover interrupted validation (remaining native UI, acquisition, portable-release, tooling passed). Screen bounded member subgroups, aligned K page hoist and direct temporal PV R4/R2. Both fixed-shape C8 Long witnesses all48 exact; real HTTP Long throughput regressed or near-flat negative and output differences remained. Reject both; reverse only verified owned candidate changes, preserve source and measurements. Documentation only.|

### A.2 Prior source and history boundaries

Read the 9 Dec master §§2–5 and companion §§A–E in full. The complete
reachable ordinal map 1–1267, original decision register, every previous
handoff and actual owning TODO are integral, not optional alternatives.
Original surviving retired Git objects are now materialized verbatim in
[archive/original-design-2026-10](../archive/2026-q4/docs/original-design-2026-10/README.md)
with exact provenance and historical warnings. Known earlier lost records
are still explicitly unrecovered; no fabricated reconstruction.

## B. Complete chronological measured and decision record

The next seven sections are the retained original baseline records, in
chronological order, from the initial physical page primitive through the
final rejected R4/R2 variants. They are included to preserve every recorded
measurement, negative result, refusal, source distinction, test scope and
artifact path. **Earlier 'next', 'pending', 'unchanged selector' and dirty
checkout statements describe that historical point only.** Section C and
the master establish the current state.

### 10 Dec — X2-07: initial direct compact page primitive (historical, superseded above)

At the initial operator checkpoint, accepted runtime remains35c8d9d6, handoff8fe5ed69. Direct page-aware
append/attention implemented on L5, tested using a reversible overlay
on X2 (9 Dec UTC). Existing immutable planner and original resident
submission own all page reads, partial-page COW, private writes and
retirement. No contiguous active-prefix staging, new canonical cache
or new physical ownership scheme. Append reuses original BF16 kernel
on changed page-pair views; no copy of inherited complete pages.
Actor-local indirect table consists of actual K then V page addresses
(16B per page pair), with checked views/service/ranges, backing guards
and ordinary write scope; capture refused. Native ordered QK/PV
reuse existing reductions, causal mask, optional Q packing and
normalization; temporal PV resolves page once per 16-token block.
No ordinary runtime selector change. The candidate is not a release
or accepted production phase.

Actual X2 gfx1151 differential, 8Q/2KV, page16, capacity256, finite
14-module catalogue. Comparison against the existing contiguous
compact attention path and expected physical BF16 page contents:

|Frontier|Append tokens|Page-pair append dispatches|Attention incl table transfer|Exact|
|---:|---:|---:|---:|---|
|15|15|1|4|yes|
|18|3|2|4|yes|
|32|14|1|4|yes|
|33|1|1|4|yes|
|128|95|6|11|yes|

All full physical pages including +0 tails, outputs, sticky status
and inherited full page identities exact; covers partial/boundary
append, decode, ragged and packed-Q/temporal-PV calls. The finite
witness `actual_direct_compact_paged_attention` passed (20.13s).
L5 test compilation `cargo check --locked --offline -p
zerogravity-gpu --features qwen-source-qualification --tests` passed;
X2 release test compilation passed (36.24s). Initial compile errors
corrected. No full gate or model/serving/performance result for this
candidate. Existing contiguous selection and historical measurements
below remain authoritative.

L5 retained source patch `tmp/zg-direct-compact-pages/candidate-v2.patch`
SHA256 `9f5fd7c33f25ff001f481f0cb45922347fa546651cede1cba37952c873fb788e`;
L5 `check-tests-v2.log` and mirrored X2 `physical-v2.log` in the same
folder, physical SHA256
`03926e4abf23f060ad33d3dc2b9450a3855276958ef0ecbbc57112a9975159b2`.
X2 retains its test executable and build log; overlay reversed,
HEAD8fe5ed69 clean, GPU idle. No owned jobs left active. L5 retains
uncommitted candidate plus unrelated pre-existing AGENTS.md change.
No accepted code commit or new bundle yet.

Next integrate with original cold admission and prepared native
catalogue, singleton/ragged execution and actual root publication.
Enforce aggregate host/table/guard accounting for all concurrent
domain/member bindings rather than allowing an insufficient shared
host charge. Check six-head shape, fault/retirement, real-state
witness and targeted native serving; evaluate page geometry, per-page
append launches, table transfer and bound-address construction cost.
Do not select solely on operator exactness. Keep existing accepted
path and unchanged evidence; then continue X2-07 onward as specified
in the owning model-execution TODO.

### 10 Dec — X2-07: integrate direct HIP paging (ordinary selector unchanged)

The direct page primitive below is now integrated with original resident text
preparation, shared vector/page pools, private candidate/Ready publication,
and singleton and ragged cohort execution. Explicit
`admit_hip_forward_source_with_state_policy` selects direct paging on
the qualified native compact geometry. The ordinary admission wrapper remains
contiguous. No contiguous staging allocation for direct HIP paging, no
duplicate canonical cache, no new ownership or publication protocol.
CUDA staged paging remains distinct. Per-node observations are not
supported for direct paging; committed state snapshot witnesses remain.
Prefix-sharing eligibility is still CUDA-only. Pool health reports zero
staging sets for direct paging. Cold admission prices the actual page pool,
metadata and aggregate per-domain/member flight bindings; one device
address table is reused on the original stream. Direct access metadata is
prepared once per private append, reused for validation/enqueue, and
aggregate host demand is checked before submission.

Actual X2 2B BF16 native R256, page128, context18432, 24GiB:
Short122 and Long16386 complete state/logits/following decode match retained
35c8d9d6 exactly. Final math build v3 direct prefill single samples
0.063506s and 6.500765s; not a matched serving benchmark.
Model admission7199916980 vs7199914676 (+2304B), root reserve988545024
unchanged, host upper15026881308 vs15010915100 (+15966208B).
Context512 active8/width8: singleton and ragged C2/C4/C8 exact aligned
peer comparisons, withheld work, full and packet decode; model admission
6689688992, host upper13707754304. Both test processes retired.
Source/GPU feature gates passed on the assembled v3 math source.
Initial HTTP v2 rejected the mismatched CUDA prefix policy; v3 loaded and
started its listener but health returned500 because direct paging has no
staging pool. Both are integration/diagnostic failures, not measured losses.
Health correction v4 changes only optional staging-pool telemetry.
Final v4 source/GPU gates passed. Actual C1 HTTP at same context/24GiB:
Micro and Short one A/B pair; Long ABBA (completed two separate pairs
around the telemetry fix; same accepted A binary, final B binary for both).
All eight requests matched complete provider token IDs, prompt and output
hashes, usage and finish, no refusals/errors; all four measured providers
retired. Historical vLLM data not rerun.

|Workload|Contiguous tok/s|Paged tok/s|Change|
|---|---:|---:|---:|
|Micro (A/B)|42.1202|41.9803|-0.33%|
|Short (A/B)|43.9979|44.3554|+0.81%|
|Long (ABBA mean)|8.66895|12.1299|+39.92%|

Long mean TTFT6.500979->6.657510s (+2.41%), total latency
13.956886->9.973728s (-28.54%), 121 output tokens exact; dispatches
175457->177689 (+1.27%). Decode against long history is the large win,
not prefill. Candidate admitted device/host inventory matches state test.
Retain direct explicit policy as a tested implementation checkpoint;
ordinary selector unchanged pending wide serving, geometry and lifetime
qualification, and final assembled full gate. No physical CUDA result.
Artifacts: tmp/zg-direct-compact-integration/{integrated-v3.patch,
integrated-v4.patch,selector.patch,witness.patch,gate-v4.log} on L5;
state-v3-2b.log, ragged-v3-2b.log, abba-v3.log, abba-v4.log,
repeat-v4.log and raw JSON on X2. Selector/witness overlays are
qualification-only and not committed.

### 10 Dec — X2-07: select scoped long-context HIP paging; widen admission

Original explicit direct execution bbd6d453. C8/context18432 page128
initially refused the dense backing metadata 32MiB limit; then refused
the 32MiB tensor workspace cap during pool installation. Both were software
policy refusals, not performance or physical capacity losses. Direct page
metadata uses the existing checked backend host reservation, with the
vector/page metadata and aggregate flight binding charge acquired during
cold admission and transferred to the original pools. Same physical
envelope, original process host arbiter, no extra ownership scheme.
Preserve the previous dense and CUDA staged metadata limits; no new CUDA fit.

Original 27B 24Q/4KV, R128/page128/context2560/75GiB: all three full
state/logits/following-decode hashes exact vs retained accepted contiguous
Short122, Everyday1016, Standard2042. Direct prefill single samples
.437684/3.239008/6.682765s (control .431081/3.214434/6.694492s).
Admitted model58015995060B (+512B), host upper15598766876B,
state reserve1306525696B unchanged. No speed or larger-27B fit claim.

Existing physical native witness extended with actual unknown completion
after frontier32 plus one private append and indirect attention (inherited
complete pages are in flight). Original host owner, submitted handles and
native context retained; service fenced, pool checkout refused, private
candidate cannot publish, native retirement refused. X2 physical test
passed in18.42s, process retired. Reuse prior known-completion/withheld
evidence; no new fixture topology.

Actual C8 2B native24GiB/context18432, page128, original R64, one A/B
wave each Micro/Short. All32 requests exact complete provider IDs, prompt
and output hashes, usage and finish; same physical width histories and
no admission refusals. Both processes retire.

|Profile|Contiguous tok/s|Paged tok/s|p95 TTFT A->B ms|Dispatches A->B|
|---|---:|---:|---:|---:|
|Micro|222.0376|223.1322|95.356->78.738|3426->5202|
|Short|150.7148|149.9046|500.192->496.303|54679->68689|

Micro/Short rate essentially flat; per-member append/attention increases
dispatches. Additional Standard C8 cap64 with actual 2003..2076 input
tokens, same active8/context18432/24GiB/R64, warmed ABBA: all32 requests
exact, identical width8:91,width4:7 per wave, 512 output tokens each,
all four providers retired. Means:

|Profile|Contiguous tok/s|Paged tok/s|p95 TTFT A->B s|Dispatches A->B|
|---|---:|---:|---:|---:|
|Standard C8|54.8185|89.8322|7.084805->3.649975|60395->82361|

+63.87% rate, -48.48% p95 TTFT, both B outperform both A. Direct path
remains explicit for C8 in this checkpoint only because the newly qualified
automatic C1 selector and full gate are already complete. Immediate next
scope: select qualified 2B C8 long-capacity page128 via the same cold
admission and contiguous fallback; verify actual unforced serving.
Then batch changed-page append and direct attention across members,
avoid per-member table submissions and extra normalization dispatches
while preserving each exact frontier/order. No universal paging speed claim.

16K-input C8 Long, cap64: accepted contiguous control only, four requests
completed, four host-admission refusals (3 host_budget503 and one
resource_exhausted; requested728466184..741408768B, available123390948..
123968784B). No candidate measurement, no speed loss inference. X2
physical MemTotal32483084KiB; original host domain limit16GiB retained.
Revisit request-host charge/actual prompt resource bounds or separately
authorized host budget. Do not abandon the cell or relax host policy
silently. Standard ABBA is the measured medium-context result.

Serving selector: only existing native V2 Qwen2B R256 singleton route,
context capacity >=16384 and multiple128, page128/max_append256.
Use existing cold candidate, prefer direct state; on typed Resource or
Unsupported admission refusal try contiguous same region before reducing
region. Other errors propagate; no retry after GPU work. Generic explicit
API and per-node observed/contiguous paths unchanged. Chosen cutoff reflects
measured long configuration; not a claim for every context or model.
Report actual prepared state_policy in health. Unforced final CLI:
context18432 auto page128, Long exact121 outputs vs retained control,
TTFT6.489440s, latency9.798679s, effective12.3466tok/s, same177689 dispatches
as explicit. Context16385 auto contiguous R256, Micro completed,
3473 dispatches. Both retired. Ineligible path tested; no induced resource
refusal of otherwise eligible C1 selector. Initial C8 Long runner rejected
all requests for invalid max_tokens (fixture override); corrected capped
run hit real host admission as above. All13 workspace phases passed on
the final assembled source, L5 tmp/zg-direct-paged-selection-v2/full-gate.log.
No new vLLM benchmark; historical parity figures unchanged.

Retained X2 evidence: tmp/zg-direct-compact-integration/state-27b-paged.log;
tmp/zg-direct-paged-selection/{metadata-lifetime.patch,unknown.log,wide-B.log};
tmp/zg-direct-paged-selection-v2/{selection.patch,wide-B.log,
standard-c8-capped.log,standard-c8-repeat.log,standard-c8-capped/,
standard-c8-repeat/,long-c8-capped.log,long-c8-capped/,raw C8 JSON};
control tmp/zg-direct-compact-integration/suffix-wide-2b-8-0-A/;
tmp/zg-direct-paged-selection-final/{final.patch,auto-long.log,
auto-contiguous.log,raw JSON,candidate-cli}. Final source patch on L5 too;
forced policy used only for explicit C8 qualification. No weight acquisition.

### 10 Dec — X2-07: automatic C8 paging and batched direct decode

Control a446d53d. Extend the serving loader to the measured native V2
Qwen2B active8/cohort8 scope, context>=16384 divisible128. Preserve the
original R64 plan, direct page128/maxappend64; a cold Resource/Unsupported
refusal leaves the ordinary contiguous plan. Same singleton selector and
generic explicit/observed paths. No automatic new geometry or physical retry.

Unforced selector-only X2 CLI: context18432/24GiB, actual health paged
page128/maxappend64. Micro232.4751, Short151.3978, Standard cap64
89.1332tok/s, p95 TTFT .077859/.473590/3.682907s, dispatch5202/68689/82361.
All24 exact complete IDs, output/prompt hashes, usage/finish vs original
contiguous receipts. Provider retired. Retain this binary as the A arm.

Batch changed-page append only when every actual independent member has
exactly one changed K/V page. Reuse original member append kernel and
shared append_row arithmetic with page-local prior lengths, actual COW
proof and unread one-word zero for a fresh page. Cross-page append uses
the previous per-member path. No inherited full-page writes/copy.

For single-query attention (including ragged decode), group original page
lists K then V for each member in one actor-local address table. Compact
score scratch packs each actual frontier; no padded score or reduction.
One native QK grid with member axis, one probability kernel sharing the
original normalization body and per-member temporal layout, one native
PV grid with exact original stripe order. Table transfer plus three
kernels, one append when eligible: C8 40->5 commands per attention layer.
Reuse same physical page guard/flight/quarantine and host charge. Existing
one-member and multi-query attention fallback remains; no new capture
eligibility. Cold catalogue/actual table extent bound by supported width
<=8 and4096 actual addresses; C8/context18432/page128 table2304->18432B
(+16128B); original aggregate host binding charge and score arena unchanged.
No new canonical state or cohort scheduler.

Actual Qwen2B context512/page16/24GiB existing full-state/logit/packet
oracle: singleton digest unchanged, withheld work, C2/C4/C8 exact
aligned-peer comparison at prefixes31/47 then frontiers32/48,33/49
(partial-page and fresh page, temporal/non-temporal). Test overlay only
selects explicit page16 policy; no test fixture replacement. Actual Qwen27B 24Q/4KV context512/page16/75GiB, active2/cohort2,
same original ragged state oracle: singleton and C2 exact aligned-peer
full/packet/withheld, test51.56s, model57839523432B/host14701908776B.
Both model test processes retire. Existing single-member
unknown-completion witness covers the shared binding owner; no new
batched-specific unknown test or cross-binary27B speed claim.

Fresh actual C8/native2B/context18432/page128/24GiB unforced ABBA
selector-only vs batched, two repetitions each. All96 complete requests
exact, identical actual width histories, zero refusals, all providers
retired. Standard output capped64 as prior; natural EOS for Short.

|Workload|Before tok/s|Batched tok/s|Rate change|Mean p95 TTFT A->B ms|Dispatches A->B|
|---|---:|---:|---:|---:|---:|
|Micro|224.7004|226.6570|+0.87%|82.822->88.868|5202->3690|
|Short|150.9734|153.6122|+1.75%|479.479->474.639|68689->56659|
|Standard cap64|88.42065|91.41525|+3.39%|3721.454->3721.708|82361->67901|

Dispatch reduction29.07/17.51/17.56%; Micro TTFT +7.30%, Short -1.01%,
Standard near-flat. Select reusable net-positive batch path within actual
admission; no claim of universal speedup. Compared to earlier contiguous
Standard ABBA54.8185tok/s, the new91.41525 is a historical cross-run
comparison, not a new matched contiguous or vLLM benchmark.

Artifacts L5 tmp/zg-paged-cohort/{selector.patch,batch.patch,batch-final.patch,
ragged.patch,check.log,gate.log,full-gate.log}. X2 same directory
selector-cli, batch-cli, ragged-test, selector-bench.log, ragged-2b.log,
ragged-27b.log, batch-bench.log, batch-abba/ (raw JSON/lifecycle),
selector-only receipts.
Initial strict Clippy flagged CubeCL scalar modulo; corrected with same
existing scalar-lowering allowance (no math/source logic change).
All13 workspace phases passed on final assembled source (full-gate.log).
The optional additional ineligible C8 smoke did not start; cold fallback
logic is implemented but no new physical capacity refusal was induced.

Next biggest: batch aligned multi-query prefill QK/softmax/PV across
members instead of per-member table/attention calls. Reuse current
native member-axis bodies and packed-Q mode, price/fit actual score
tiles in existing scratch; preserve each original row/causal/frontier
and temporal normalization. Reuse cohort projection packing arena if
its exact views/liveness and alignment permit; otherwise cold-price
bounded query scratch or preserve existing fallback. Prefer no extra
history buffers and no unnecessary contiguous member kernel catalogue
on direct policy. Then exact tiled attention, independent GDN and
shape-stable scheduling. C8 16K input host-admission constraint
remains. Concrete inspection (not implemented): router/dispatch.rs
request_from_reader combines prompt_backing_bytes (token Vec bound plus
semantic PromptBounds.scratch_bytes) and decode_scratch_bound into one
RecurrentState ServingCharge on Scheduled. worker.rs Active::new
tokenizes once, but retains _prompt_charge through all generation.
Separate genuinely temporary tokenizer scratch from the pending/active
durable prompt and presentation charges. Existing ServingHost is already
passed into Active::new; charge the original exact per-prompt scratch
only across semantic_prompt_tokens, release before A::open, preserve
pending durable admission and model/tokenizer/source ownership.
Bound actual concurrent tokenizers and propagate typed admission failure
without spin/retry or weaker token bounds. Count-only request already
has local scratch scope. Verify actual 16K C8 admission and exact
outputs after the change; this is a proposed lifetime optimization,
not a measured fit. No host policy increase.

### 10 Dec — X2-07: batched aligned prefill over direct pages

Control 5a3f1bbc. Generalize the member-axis native QK/PV wrappers and
existing normalization body to a bounded query tile of each actual
member. One table binding for the whole invocation; original causal
mask, grouped row selection, packed-Q dot order and temporal PV stripe
folds retained. Pack each original frontier's score rows into the
existing arena, tile by aggregate actual words, no padded reduction.
Use the original cohort projection packing lease only when its
single-use edge is dead and exact extent fits. Otherwise retain the
existing per-member path. No new score arena, canonical storage or host
binding charge. Width<=8, rows<=64, actual4096 address bound as before.

Existing aligned prefill fixture run-local overlay selects native V2
page16/context512, active4/cohort4, actual C2. Same native cohort
arithmetic in both builds, not singleton shape equivalence. Distinct
real prompts, chunks64+64+17, withheld terminal prefill then greedy
feedback, following full-logit decode. All eight complete domain/readout
digests at frontiers64/128/145/146 match exactly. Packed-Q frontier128,
temporal and non-temporal tails, bounded score tiling. Both actual
model processes retired. Source/GPU gates passed.

Actual native2B C8 page128/context18432/24GiB ABBA previous batched
decode vs new prefill, all96 requests exact complete provider IDs,
hashes, usage/finish; identical actual width histories, no refusal.

|Workload|Before tok/s|After tok/s|Change|Mean p95 TTFT A->B ms|Dispatches A->B|
|---|---:|---:|---:|---:|---:|
|Micro|234.0932|240.84355|+2.88%|81.785->77.121|3690->3522|
|Short|153.75225|153.56025|-0.12%|474.283->474.916|56659->56377|
|Standard cap64|91.6312|91.72735|+0.10%|3715.348->3706.029|67901->62117|

Measured medium-scope net benefit; Standard saves5784 commands
per wave (-8.52%) but rate essentially flat. Broad candidate NOT
accepted: newly admitted actual C8 Long cap64 with both arms using
the tokenizer fix, original attention8.1672tok/s/p95 TTFT58.522644s/
406426 commands, broad multi-query5.2867tok/s/92.747570s/369616.
Rate-35.27%, TTFT+58.48%; grouped tile loses K reuse when the aggregate
arena cannot hold preferred rows. All8 requests completed both arms.
Six matched complete IDs, two differed (long-3/4) despite equal observed
decode frontier/width history; underlying cause unresolved, do not
waive exactness. Two other matching outputs had different visible
histories. No new vLLM claim. Narrow candidate requires whole preferred
grouped score tile fit before table binding, preserves per-member path
otherwise and limits new multi-query selection to 8Q/2KV. New six-head
multi-query physical qualification deferred; previous decode path remains.
Scoped Long replay (same tokenizer fix, same corpus/width counts):
8.1729tok/s, p95 TTFT58.526746s,397642 commands (-8784/-2.16%
vs host-only control), all8 completed,512 output. Six of eight match
both observable frontier/width histories and exact IDs/hashes/usage/
finish; remaining two have different visible histories and output.
No same-observed-history mismatch in the scoped pair; hidden partitions
not proven identical and no blanket cross-shape equivalence claim.
Select only the scoped whole-grouped-tile 8Q/2KV route; broad lowering
rejected. Final scoped release build on X2 and L5 qwen-source-qualification
check --tests pass. Full assembled gate before scope adjustment passed
source, GPU, CPU, SDK, cache, references, CPU product, serving and native
protocol; native UI was still running at checkpoint deadline. Full final
workspace gate not established; finish remaining phases at next boundary. Preserve all raw unfavorable results for next investigation.
Artifacts tmp/zg-prompt-lifetime/{host-only/,scoped/,long-c8/},
including exact scoped source overlay and final binaries on X2. Evidence L5/X2
tmp/zg-paged-prefill/{candidate.patch,witness.patch,check.log,gate.log,
state-A.log,state-B.log,bench.log,abba/}; control/candidate test executables
and candidate-cli retained on X2. All physical runs retired.

### 10 Dec — X2-07: scope tokenizer scratch to actual encoding

Original router/dispatch request_from_reader reserved PromptBounds.scratch_bytes
together with durable prompt token Vec and decode presentation storage, then
worker Active retained the combined lease through all generation. This was the
identified reason to investigate the prior C8 Long host refusals, not a reason
to reduce the tokenizer's conservative bound.

Ingress still admits durable prompt/presentation storage and exact model-owned
PromptBounds before enqueue. One PromptAdmission carries that charge and
bounds. Worker acquires the original full scratch_bytes as a temporary
ServingHost Scratch charge immediately before semantic_prompt_tokens.
Release on success/error before executor/session open; keep durable storage,
source reader and event owners unchanged. Actual returned Vec capacity must
fit the admitted token storage bound. Deferred scratch admission can fail
through the existing worker typed error path (not an HTTP pre-queue reserve);
no retry/spin, no uncharged encode or weakened model bounds. Count-only
path unchanged; existing direct diagnostic fixtures omit this owner as before.
New scoped-reservation and pressure refusal test plus all134 engine tests pass.
Initial test typo on static error code corrected.

Actual X2 native2B C8/context18432/page128/24GiB/R64, original host limit
17179869184B. Combined batched-prefill + lifetime candidate, prior real Long
corpus16120..16405 input tokens, cap64. All8 requests complete,512 tokens,
exact input usage, complete provider IDs, no errors/refusals, peak active8.
p95 TTFT92.747570s, effective5.2867tok/s,369616 commands, actual width
counts8:299/4:20/2:20. Before/after same total host reserved13398699149B,
serving532338B, original remaining3781170035B. Original earlier contiguous
control admitted only4/8; not a speed comparison. No physical memory or
host policy increase. Actual matched host-only control also all8/8 completed with peak8,
512 output tokens, complete IDs, no refusal. p95 TTFT58.522644s,
rate8.1672tok/s,406426 commands. Broad prefill candidate slower and
two outputs differ; scoped route restores latency58.526746s and rate
8.1729tok/s. Six matching visible histories exact, two unmatched,
see below. No Long parity claim.

Artifacts L5 tmp/zg-prompt-lifetime/{host.patch,prefill.patch,engine-test-v2.log,
full-gate.log}; X2 same directory candidate-cli, long-c8.log, long-c8/
raw JSON/lifecycle. Original contiguous host refusal in
tmp/zg-direct-paged-selection-v2/long-c8-capped/. All candidate providers
retired. No new weights.

### 10 Dec — X2-07: grouped-tile and direct temporal PV screen

Recovery at db77d1d8: outstanding native-ui, acquisition,
portable-release and tooling phases all passed (L5
tmp/zg-grouped-long/pending-gate.log). The old job record expired;
retained log has each phase PASS and overall selected-phase PASS.
The interrupted eight-file PV/QK experiment survived unchanged on L5.
X2 clean/idle at db77d1d8. No new weights or host policy changes.

Combined R4 candidate: hoist page resolution across the existing
aligned QK key tile; choose the largest unpadded power-of-two member
subgroup fitting a complete preferred grouped score tile. Bind one
original actor page table and partition exact member activation/table
views; pack Q once, reuse the original score arena across subgroups.
Width1 retains original per-member lowering. For native8Q/2KV,
temporal frontiers>=1024 and rows>=32, share each direct V load across
four query rows with independent exact carries/stripe folds.
No new canonical storage, physical/host charge or reduction order.
Source/GPU gates passed.

Actual native2B C8 page128/context18432/24GiB fixed same-shape model
witness: original Long corpus truncated16017 per member,250x64+17,
withheld terminal and following full-logit decode. All48 complete
state/readout digests exact across 8 lanes at 1024/4096/8192/
16000/16017/16018. Original control100.04s, candidate101.02s total
fixture time (includes cold and complete readback, not a serving speed
measurement). Both retired. Prior aligned C8 model-state coverage
was short; this witness directly covers the long subgroup and
singleton fallback transitions.

Actual C8 same budget/context one fresh A/B serving pair:

|Workload|Control tok/s|R4 candidate tok/s|Rate change|p95 TTFT A->B s|Dispatches A->B|
|---|---:|---:|---:|---:|---:|
|Micro|221.4328|236.5995|+6.85%|.082887->.081045|3522->3522|
|Short|142.3064|149.4599|+5.03%|.620244->.475586|56377->56377|
|Long cap64|7.9337|7.3127|-7.83%|60.398807->64.921257|397642->390838|

All48 requests complete, width counts identical per profile; Micro
and Short all8 pairs exact. Long only4/8 exact: long-1/6/7 different
visible execution histories and outputs; long-4 same visible history
but different output. Do not equate visible decode history with
hidden prefill/member partition identity. Fixed-shape model state
passed but does not excuse HTTP mismatch. R4 combined candidate
rejected for Long regression and unmatched output, not selected.
Short inputs do not use wider PV; no causal claim from short rates.

R2 screen uses the same subgroup/table/K hoist and two-query direct
temporal PV reuse, removes unselected R4 cold modules. Retained
run-local patches and raw evidence:
L5/X2 tmp/zg-grouped-long/{candidate.patch,witness.patch,gate.log,
state-A.log,state-B.log,bench.log,serving/,r2/}; L5
interrupted-pv.patch. R2 source/GPU gates pass; same fixed-shape
C8 witness all48 digests exact (105.01s including cold/readback).
Fresh reversed BA pair:

|Workload|Control tok/s|R2 candidate tok/s|Rate change|p95 TTFT A->B s|Dispatches A->B|
|---|---:|---:|---:|---:|---:|
|Micro|219.8456|226.2786|+2.93%|.086422->.082232|3522->3522|
|Short|140.1967|139.1184|-0.77%|.511686->.523282|56377->56377|
|Long cap64|7.7445|7.6771|-0.87%|61.262554->61.693745|397642->390838|

All48 complete, same width counts. Micro/Short all8 pairs exact;
Long4/8 exact, long-3/4 different outputs with matching observable
histories, long-6/7 different histories/output. Reject R2 as well:
no meaningful Long speedup, unresolved serving exactness. Neither
candidate selected; original runtime db77d1d8 retained. Both
exact code patches and actual binaries/raw receipts kept under
tmp/zg-grouped-long (R4) and r2/; reverse only verified owned
experiment diff on L5, unrelated AGENTS.md untouched.
Next profile actual C8 Long on accepted runtime, distinguish QK,
normalization, PV and independent GDN/projection time; prioritize
largest measured remaining stage. Reuse fixed-shape C8 Long oracle
for changed arithmetic. Recover exact member partition/order evidence
only where needed to resolve the existing HTTP variation; no new
vLLM comparison or broader numerical equivalence claim.

## C. Architecture details, recovery and live technical constraints

### C.1 Direct page implementation — live code map and numerical ownership

The existing CUDA paged path is a staging/gather/scatter bridge and remains
separate. Direct HIP is not a second canonical KV cache and not a CUDA
qualification. Canonical compact BF16 state and certified zero-tail reuse
remain available for contiguous state. In a direct page append, inherited
complete pages are read-only; only changed page pairs are private writes.
A new partial page copies the old partial prefix and writes actual new rows
and physical +0 suffix using the original append operator. Initial vector
states are cleared by the existing owner; initial paged tables are empty.

- `crates/zerogravity-gpu/src/resident_inference/paged_state.rs`:
  ResidentPagedTable/ResidentPagedAppend/ResidentPagedKvDomain/ResidentPagedKvAppend;
  private append plans, original domain/table geometry, complete access list,
  outputs and Ready conversion. Direct append caches its exact access list
  for the original private append, not a second storage identity.
- `resident_inference/paged_state/direct_hip.rs`:
  require_direct_requirement, direct_geometry/accesses/table bytes,
  checked BF16 page-local append and grouped changed-page append;
  bind_page_table uses actual native actor handles and holds host/native/page
  guard completion owners. enqueue_attention_hip and
  enqueue_attention_members_hip validate true member/table/scratch/frontier
  extents, then consume native QK/normalization/PV. Any fallback is chosen
  before enqueue. Actual page tables are K then V lists per member; each
  page pair costs16 table bytes. Guarded actual addresses, no raw address
  escaping, no capture eligibility. Known unknown completion fences
  original service and retains actual owners; no publication or recycling.
- `resident_inference/state_pool.rs`, `resident_leases/backing_pool.rs`:
  HybridStateInventoryPlan and HybridCandidateBundle share admitted vector,
  page and optional staging pools. Direct plan uses original root reserve
  and lazy compact pages, no staging. Preserve the dense/CUDA staged
  metadata ceiling. Checked page metadata and aggregate binding workspace
  reserved cold via the actual backend host arbiter; move leases into
  original pools. No duplicate source reservation or post-device retry.
- `vendor/cubecl-hip/src/prepared_native.rs`,
  `vendor/cubecl-hip/src/compute/server/indirect.rs`:
  actual read-address resolution on the original service/stream, checks
  disjoint ranges and alignment, ensure-written proof, PageGuard prevents
  relocation, at most4096 actual addresses, reserve_cpu/write_to_gpu under
  original ExecuteScope. Retain through original completion/quarantine.
- `resident_program/text_execution/cold.rs`: direct pool/table/host cold
  admission; original aligned scratch budget. Catalogues actual selected
  native modules and exact member/append kernels; no runtime compilation
  as part of a normal forward. Max-width8 direct group; original table cap.
  `layout.rs` prices the original score arena and packed-query views.
- `resident_program.rs`, `resident_program/forward_source.rs`,
  `resident_inference/resident_text/hip_cohort.rs`:
  typed PagedAppend identity in StateBuffers, effect receipts validate the
  exact Arc/append identity (not empty handle equivalence); disjoint roots,
  authenticated aggregate accesses and original proposal/commit lifecycle.
  Drop cloned bindings before recovering append ownership; only complete
  domain sets publish. Original GDN/recurrent/vector and projection packing
  remain independent and exact.
- `source_attention/rows.rs`, `rows/members.rs`,
  `rows/grouped_values.rs`, `rows/prepared.rs`, `rows/member_kernels.rs`:
  exact grouped row tile policy, original causal normalization and BF16
  round; actual member scores compact with true token pitch, no padding
  participating in arithmetic. One changed-page append across eligible
  members (otherwise existing per-member page-local path).
- `hip/ordered_attention.{rs,hip}`, `hip/packed_pv.hip`:
  direct compact scores and member-axis native wrappers, optional packed-Q
  (original pack producer), exact original FMA/ordered tree, softmax,
  temporal probability layout and PV separate RN mul/add/four stripe fold.
  Per-query causal mask and future-zero PV contraction unchanged.
- `resident_program/text_execution/cohort/attention.rs`, `cohort.rs`,
  `execute.rs`: use typed direct append and table workspace on original
  flight, validated actual member geometry and packed cohort activation
  views. Direct multi-query selected only on qualified 8Q/2KV geometry,
  preferred whole grouped score tile fits and packed projection scratch
  is available when required; six-head multi-query remains old path.
  No production subgroup/R2/R4 selector from rejected variants.
- `resident_inference/resident_text.rs` and
  `zerogravity/src/builtins/text/qwen_source/{load,execute}.rs`:
  explicit admit_hip_forward_source_with_state_policy retains its
  cold admission into actual preparation. Default contiguous API unchanged.
  Serving loader selects native2B C1 R256 or active8/cohort8 R64 aligned
  >=16384 context, page128/maxappend region; resource/unsupported cold
  fallback only. Health exposes actual prepared state_policy; direct per-node
  observation remains None; supports_shared_prefix is CUDA-only, not a
  claim of direct HIP prefix sharing. Ineligible selection test passed for C1
  context16385; no new induced C8 capacity refusal/ineligible smoke claim.

For more exact implementation details use `git show bbd6d453`,
`git show a446d53d`, `git show ac1e6d4c`, `git show 5a3f1bbc`,
`git show db77d1d8`. These committed changes, not prior patch bytes,
are the current source. All previous source identities and numerical
contract requirements remain.

### C.2 Tokenizer ownership and original host admission

`zerogravity-engine/src/model_instance.rs` PromptBounds tokens are retained
Vec capacity bound, scratch_bytes is transient actual encoding bound.
`router/dispatch.rs` PromptAdmission carries exact semantic prompt bounds
and durable ServingCharge, reserved before queue publication. Active::new
in `router/worker.rs` invokes PromptAdmission::tokenize before session open;
full original scratch charge lives only across semantic_prompt_tokens,
validates Vec capacity, drops on success/error. Prompt/presentation,
source reader, transport, backpressure and original event ownership retain
their scopes. Count-only route unchanged. Direct diagnostic Scheduled
fixtures omit admission only as already explicitly allowed. Worker may
produce typed deferred host_budget refusal, not a promise to always fit;
no spin or unbounded retry. No model tokenizer bound reduced. Original
test typo (static error code as_str) corrected, 134 tests pass. This fix
is independent from the attention candidate. See `git show 98a21c16`.

### C.3 Unselected variants and exactness discipline

Do not replay unrestricted multi-query prefill, R4/R2 grouped temporal
PV or older packed P/certified FMA merely to reduce launch counts. R4/R2
both include subgroup selection, K page address hoist and PV row reuse:
the experiments do not isolate which subchange caused the loss or output
variation. A reusable correct primitive may be revisited under changed
geometry and separately measured. The actual fixed-shape C8 Long oracle
uses all eight distinct prompts with each truncated to16017, 250x64+17,
same physical cohort, full state/readout hashes at 1024/4096/8192/16000/
16017/16018; withheld terminal and following full-logit decode. All48
comparisons exact for R4 and R2 against accepted control. Fixture runtimes
100.04s/101.02s/105.01s include cold and full readback; not latency claims.
Preserve the reusable [diagnostic overlay](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/fixed-shape-c8-long-witness.patch)
and [negative source variants/recipes](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md).
Do not create additional permanent fixtures just to duplicate evidence.

Actual HTTP cohort width counts and observable per-token decode histories
do not prove identical hidden prefill/member ordering. Existing Long
variability has both unmatched observable histories and same-observable-
history differences; fixed-shape success is stronger arithmetic evidence
for that shape but not proof of all routes. Reuse the real fixed-shape
oracle for changed arithmetic, then localize first differing frontier/
partition/projection/recurrent state only if a meaningful comparison
requires it. No forced expensive evidence pinning or universal cross-shape
equivalence requirement; do not waive unresolved same-contract mismatch
by calling it a speed win. Exact vLLM state is not required for performance
comparison, but native same-contract source order is required.

### C.4 Validation, status and recovery

- Runtime last changed at db77d1d8. Latest recorded docs-only
  5a34f8d8 includes rejected grouped PV experiments. Last actual recovery:
  both main checkouts synchronized, X2 clean, VRAM250830848B/busy0/empty KFD;
  L5 only unrelated AGENTS.md Nix-store-hygiene edit, no owned staged/dirty
  runtime bytes. Every owned test/server joined; do not touch unrelated jobs.
- a446d53d and 5a3f1bbc complete13-phase workspace gates passed.
  For db77d1d8 the combined pre-scope run passed first9 phases and timed
  out during native UI; final narrowed release build and focused Rust
  GPU check passed. Resume completed remaining native-ui, acquisition,
  portable-release and tooling. All13 categories covered across split
  runs; do not label it a single fresh full run on final bytes.
  Old job record for resumed remaining phases expired; retained log shows
  every PASS and overall selected PASS. No need repeat unchanged completed
  work to recover an expired job record.
- R4/R2 changed source/GPU gates passed, fixed-shape model and serving
  measurements complete, neither accepted. Only verified owned candidate
  patches reversed; no runtime change after db77d1d8.
- Local signed commits have good ED25519 signatures; signer principal
  verification lacks allowed_signers. Never change trust silently.
  Some Git wrappers reported tree:leftovers after successful commit/fetch;
  independent exact HEAD/status/idle checks confirmed completion. Do not
  blindly rerun a completed mutation. Previous verified bundles are kept
  in relevant tmp directories. No push or new model acquisition.
- Scope: no new physical CUDA test, no full 27B six-head multi-query
  qualification, no new fresh vLLM comparator. Previous accepted desktop,
  CPU/GPU/reference/product lanes remain distinct. Known direct single-
  member unknown-completion witness passed; no new batched-specific
  unknown-completion test claimed. Do not infer full phase support from
  compilation.

## D. All remaining work, owners and preserved records

The [live model-execution TODO](../plans/model-execution/TODO.md)
X2-07–13, Host-01–03, Inputs-01 and Conditional-01 are authoritative.
X2-01–06 foundations closed only on qualified scopes. X2-07 remains
active; direct paging and tokenizer admission are no longer pending.
The immediate work is current-stage attribution (not another blind PV
tile screen), then the highest measured hot cost in exact attention,
independently batched GDN, wider projections and shape-stable scheduling.
Maintain actual source arithmetic and completion/ownership. More details,
all independent product lanes and the reading order are in master §§6–9
and previous companion §C. The full current record inventory below is
a navigation map, not a new acceptance/evidence requirement. All original
plan checklists and nested archives remain; do not freeze a second
competing live TODO. Read exact files for the scope being changed.

## E. Artifact and reproduction map

|Location below repo tmp/|Actual role and retained records|
|---|---|
|zg-direct-compact-pages/|Initial direct compact physical primitive candidate-v2.patch, actual operator log/test; historical, superseded by integration.|
|zg-direct-compact-integration/|integrated-v3/v4.patch, selector/witness overlays; state-v3-2b.log, ragged-v3-2b.log, state-27b-paged.log, failed health v3 log, final/repeat v4 raw native serving; explicit v4 candidate-cli.|
|zg-direct-paged-selection/|Metadata/lifetime initial patch and physical unknown.log; first C8 refusal and corrected metadata work.|
|zg-direct-paged-selection-v2/|Cold admission correction, explicit C8 Micro/Short and Standard ABBA (standard-c8-capped/repeat), failed Long control host fit, raw JSON; all relevant logs in baseline.|
|zg-direct-paged-selection-final/|Final auto singleton CLI, final.patch, auto-long/auto-contiguous logs and receipts, accepted.bundle.|
|zg-paged-cohort/|selector-cli, batch-cli, ragged-test, selector-bench, ragged-2b/27b, batch-abba raw receipts, full-gate.log, accepted.bundle.|
|zg-paged-prefill/|candidate.patch, same-shape witness overlay, state-A/B, candidate CLI and ABBA raw results; broad candidate historical.|
|zg-prompt-lifetime/|host.patch, prefill.patch, engine-test-v2.log, full-gate.log; broad combined Long, host-only and scoped/ Long receipts, scoped/candidate-cli is latest accepted runtime binary, accepted.bundle.|
|zg-grouped-long/|Recovered interrupted PV patch, candidate.patch R4, witness.patch, state-A/B.log, serving/ raw receipts, gate.log, pending-gate.log, candidate-cli; r2/ corresponding variant, same oracle and BA results, accepted.bundle docs-only. Both rejected. Durable copies in archive.|
|zg-realistic-bench/selected-workloads/|Original actual workload corpus, manifest, prompt hashes/warmups. No new weights.|
|All earlier tmp directories|Previous master §9.2 and companion detailed records; no need preserve/recreate every ephemeral result to accept new work.|

Current X2 execution host is AMD gfx1151. Cached native control
`tmp/zg-prompt-lifetime/scoped/candidate-cli` represents db77d1d8 runtime
(the subsequent documentation commit changes no runtime). Do not select
`tmp/zg-grouped-long/{,r2/}candidate-cli` as the current control.
Use the same existing model cache and original native runtime closure;
check paths/availability live. Historical replay recipes have ancestor,
overlay and binary assumptions; derive new run-local scripts on L5,
transfer exact authored bytes only for execution on X2. Do not reapply
old candidate overlays. See master §9 for safe practical commands.

## F. Complete surviving source/design/plan record inventory

At the pre-handoff 5a34f8d8 checkpoint, Git tracks103 docs,77 plans,
12 prior-art,24 research and13 public docs files. Earlier handoff's
inventory §D covers the same surviving earlier surfaces; this generated
navigation index enumerates the actual pre-handoff tracked files plus the
new durable archives. Historical relative links inside verbatim archives
may require resolving the original Git tree. No new authority or
requirement is implied by a file's presence. Current owning TODOs are
the live work queue. A full chronological commit ledger exists across
the previous handoffs and §A; source remains retrievable with Git.

### docs (103)

- [`.agents/docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md`](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)
- [`.agents/docs/ASYNC_RESOURCE_COMMAND_IR.md`](ASYNC_RESOURCE_COMMAND_IR.md)
- [`.agents/docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md`](COMPOSITION_AND_EXTENSION_CONTRACTS.md)
- [`.agents/docs/COST_MODEL_AND_AUTOTUNING.md`](COST_MODEL_AND_AUTOTUNING.md)
- [`.agents/docs/CURRENT_BASELINE.md`](CURRENT_BASELINE.md)
- [`.agents/docs/CURRENT_HANDOFF.md`](CURRENT_HANDOFF.md)
- [`.agents/docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md`](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)
- [`.agents/docs/DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md`](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)
- [`.agents/docs/DEVICE_KERNEL_AND_CODEGEN.md`](DEVICE_KERNEL_AND_CODEGEN.md)
- [`.agents/docs/DISTRIBUTED_PARALLELISM.md`](DISTRIBUTED_PARALLELISM.md)
- [`.agents/docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md`](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md)
- [`.agents/docs/ENGINE_CORE_EXECUTION_AND_PROTOCOL.md`](ENGINE_CORE_EXECUTION_AND_PROTOCOL.md)
- [`.agents/docs/EXAMPLE_EXECUTION_TRACES.md`](EXAMPLE_EXECUTION_TRACES.md)
- [`.agents/docs/EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md`](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md)
- [`.agents/docs/FORMATS_QUANTIZATION_AND_LOADING.md`](FORMATS_QUANTIZATION_AND_LOADING.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md`](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md`](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md`](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md)
- [`.agents/docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md`](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md)
- [`.agents/docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md`](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)
- [`.agents/docs/HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md`](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md)
- [`.agents/docs/INVARIANTS_AND_FAILURE_SEMANTICS.md`](INVARIANTS_AND_FAILURE_SEMANTICS.md)
- [`.agents/docs/JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md`](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md)
- [`.agents/docs/LINUX_DEV_NODE_SELECTORS_2026-10-25.md`](LINUX_DEV_NODE_SELECTORS_2026-10-25.md)
- [`.agents/docs/MEMORY_RESIDENCY_AND_IO.md`](MEMORY_RESIDENCY_AND_IO.md)
- [`.agents/docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md`](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md)
- [`.agents/docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md`](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md)
- [`.agents/docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md`](MODEL_SEMANTICS_AND_COMPATIBILITY.md)
- [`.agents/docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md`](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)
- [`.agents/docs/NEXT_AGENT_2026-11-26_UX9C.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md)
- [`.agents/docs/NEXT_AGENT_2026-11-26_UX_P4B.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md)
- [`.agents/docs/NEXT_AGENT_2026-11-27_OA4C.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md)
- [`.agents/docs/NEXT_AGENT_2026-11-27_OA7E.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md)
- [`.agents/docs/NEXT_AGENT_2026-11-28_UX11D.md`](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md)
- [`.agents/docs/NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md`](NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md)
- [`.agents/docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md`](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md)
- [`.agents/docs/NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md`](NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md)
- [`.agents/docs/NEXT_AGENT_2026-12-06_CACHED_DECODE.md`](NEXT_AGENT_2026-12-06_CACHED_DECODE.md)
- [`.agents/docs/NEXT_AGENT_2026-12-07_STAGGERED_KV.md`](NEXT_AGENT_2026-12-07_STAGGERED_KV.md)
- [`.agents/docs/NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md`](NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [`.agents/docs/NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md`](NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md)
- [`.agents/docs/NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md`](NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md)
- [`.agents/docs/NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md`](NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md)
- [`.agents/docs/NEXT_AGENT_2026-12-09_KV_STORAGE.md`](NEXT_AGENT_2026-12-09_KV_STORAGE.md)
- [`.agents/docs/NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md`](NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md)
- [`.agents/docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md`](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [`.agents/docs/NUMERICS_QUALITY_AND_BENCHMARKS.md`](NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [`.agents/docs/OPERATOR_AND_FUSION_CATALOG.md`](OPERATOR_AND_FUSION_CATALOG.md)
- [`.agents/docs/ORIGINAL_DECISION_REGISTER_2026-10-17.md`](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
- [`.agents/plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch`](../plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch)
- [`.agents/docs/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md`](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)
- [`.agents/docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md`](PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [`.agents/docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md`](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
- [`.agents/docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md`](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [`.agents/docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md`](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [`.agents/docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md`](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [`.agents/docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md`](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [`.agents/plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch`](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch)
- [`.agents/docs/ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md`](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [`.agents/docs/ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md`](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md)
- [`.agents/docs/ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md`](ROCM_KV_STORAGE_HISTORY_AND_OPEN_WORK_2026-12-09.md)
- [`.agents/docs/ROCM_PARITY_ARCHITECTURE_2026-12-09.md`](ROCM_PARITY_ARCHITECTURE_2026-12-09.md)
- [`.agents/docs/ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md`](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [`.agents/docs/ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md`](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md)
- [`.agents/docs/ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md`](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)
- [`.agents/docs/ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md`](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [`.agents/docs/RUNTIME_SERVING_AND_UX.md`](RUNTIME_SERVING_AND_UX.md)
- [`.agents/docs/RUST_WORKSPACE_AND_ENGINEERING.md`](RUST_WORKSPACE_AND_ENGINEERING.md)
- [`.agents/docs/SCHEDULER_BATCHING_AND_SPECULATION.md`](SCHEDULER_BATCHING_AND_SPECULATION.md)
- [`.agents/docs/SECURITY_AND_RELIABILITY.md`](SECURITY_AND_RELIABILITY.md)
- [`.agents/docs/SEMANTIC_IR_AND_COMPILER.md`](SEMANTIC_IR_AND_COMPILER.md)
- [`.agents/docs/STATE_CACHE_AND_TRANSACTIONS.md`](STATE_CACHE_AND_TRANSACTIONS.md)
- [`.agents/docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md`](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md)
- [`.agents/docs/TERMINOLOGY.md`](TERMINOLOGY.md)
- [`.agents/docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md`](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md)
- [`.agents/docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md`](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md)
- [`.agents/docs/UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md`](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md)
- [`.agents/docs/VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md`](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md)
- [`.agents/docs/VISION_SCOPE_AND_PRINCIPLES.md`](VISION_SCOPE_AND_PRINCIPLES.md)
- [`.agents/docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md`](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md)

### plans (77)

- [`.agents/plans/CURRENT_STATUS_AND_TRACKING.md`](../plans/CURRENT_STATUS_AND_TRACKING.md)
- [`.agents/plans/EXPERIMENT_PROGRAM.md`](../plans/EXPERIMENT_PROGRAM.md)
- [`.agents/plans/FULL_IMPLEMENTATION_PLAN.md`](../plans/FULL_IMPLEMENTATION_PLAN.md)
- [`.agents/plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md`](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)
- [`.agents/plans/IMPLEMENTATION_ROADMAP.md`](../plans/IMPLEMENTATION_ROADMAP.md)
- [`.agents/plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md`](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)
- [`.agents/plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md`](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)
- [`.agents/plans/README.md`](../plans/README.md)
- [`.agents/plans/RELEASE_ACCEPTANCE_GATES.md`](../plans/RELEASE_ACCEPTANCE_GATES.md)
- [`.agents/plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md`](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)
- [`.agents/plans/TODO.md`](../plans/TODO.md)
- [`.agents/plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md`](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)
- [`.agents/plans/cli-device-routing/README.md`](../plans/cli-device-routing/README.md)
- [`.agents/plans/cli-device-routing/TODO.md`](../plans/cli-device-routing/TODO.md)
- [`.agents/plans/cli-ux/LIVE_MODEL_PERFORMANCE.md`](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)
- [`.agents/plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md`](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)
- [`.agents/plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md`](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)
- [`.agents/plans/cpu-gpu-optimization/BACKEND_PARITY.md`](../plans/cpu-gpu-optimization/BACKEND_PARITY.md)
- [`.agents/plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md`](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
- [`.agents/plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md`](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)
- [`.agents/plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md`](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)
- [`.agents/plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md`](../plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md)
- [`.agents/plans/cpu-gpu-optimization/TODO.md`](../plans/cpu-gpu-optimization/TODO.md)
- [`.agents/plans/distributed-execution/TODO.md`](../plans/distributed-execution/TODO.md)
- [`.agents/plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md`](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md)
- [`.agents/plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md`](../plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md)
- [`.agents/plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md`](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md)
- [`.agents/plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md`](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md)
- [`.agents/plans/fabric-vnext-transition/HANDOFF.md`](../plans/fabric-vnext-transition/HANDOFF.md)
- [`.agents/plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md`](../plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md)
- [`.agents/plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md`](../plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md)
- [`.agents/plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md`](../plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md)
- [`.agents/plans/fabric-vnext-transition/README.md`](../plans/fabric-vnext-transition/README.md)
- [`.agents/plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md`](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)
- [`.agents/plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md`](../plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md)
- [`.agents/plans/fabric-vnext-transition/TODO.md`](../plans/fabric-vnext-transition/TODO.md)
- [`.agents/plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md`](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)
- [`.agents/plans/fabric-vnext/HANDOFF.md`](../plans/fabric-vnext/HANDOFF.md)
- [`.agents/plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md`](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)
- [`.agents/plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md`](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
- [`.agents/plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md`](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)
- [`.agents/plans/fabric-vnext/README.md`](../plans/fabric-vnext/README.md)
- [`.agents/plans/fabric-vnext/TODO.md`](../plans/fabric-vnext/TODO.md)
- [`.agents/plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md`](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
- [`.agents/plans/memory-and-streaming/README.md`](../plans/memory-and-streaming/README.md)
- [`.agents/plans/memory-and-streaming/TODO.md`](../plans/memory-and-streaming/TODO.md)
- [`.agents/plans/model-acquisition/README.md`](../plans/model-acquisition/README.md)
- [`.agents/plans/model-acquisition/TODO.md`](../plans/model-acquisition/TODO.md)
- [`.agents/plans/model-execution/README.md`](../plans/model-execution/README.md)
- [`.agents/plans/model-execution/TODO.md`](../plans/model-execution/TODO.md)
- [`.agents/archive/2026-q4/plans/populated-hip-serving/TODO.md`](../archive/2026-q4/plans/populated-hip-serving/TODO.md)
- [`.agents/plans/multimodal/TODO.md`](../plans/multimodal/TODO.md)
- [`.agents/plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md`](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)
- [`.agents/plans/numerics-and-context/CORRECTNESS_POLICY.md`](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
- [`.agents/plans/numerics-and-context/TODO.md`](../plans/numerics-and-context/TODO.md)
- [`.agents/plans/pipeline-composition/FORMATS.md`](../plans/pipeline-composition/FORMATS.md)
- [`.agents/plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md`](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)
- [`.agents/plans/pipeline-composition/README.md`](../plans/pipeline-composition/README.md)
- [`.agents/plans/pipeline-composition/REGIONS_AND_PROFILES.md`](../plans/pipeline-composition/REGIONS_AND_PROFILES.md)
- [`.agents/plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md`](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md)
- [`.agents/plans/pipeline-composition/STRUCTURE_AND_NAMING.md`](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md)
- [`.agents/plans/pipeline-composition/TODO.md`](../plans/pipeline-composition/TODO.md)
- [`.agents/plans/platform-and-release/TODO.md`](../plans/platform-and-release/TODO.md)
- [`.agents/plans/programmable-service/API_AND_PROTOCOLS.md`](../plans/programmable-service/API_AND_PROTOCOLS.md)
- [`.agents/plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md`](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
- [`.agents/plans/programmable-service/IMPLEMENTATION_PHASES.md`](../plans/programmable-service/IMPLEMENTATION_PHASES.md)
- [`.agents/plans/programmable-service/README.md`](../plans/programmable-service/README.md)
- [`.agents/plans/programmable-service/README_PROPOSAL.md`](../plans/programmable-service/README_PROPOSAL.md)
- [`.agents/plans/programmable-service/TODO.md`](../plans/programmable-service/TODO.md)
- [`.agents/plans/qwen-parity/API_ROUTE_FRONTIER.csv`](../plans/qwen-parity/API_ROUTE_FRONTIER.csv)
- [`.agents/plans/qwen-parity/CLI_OPTION_FRONTIER.csv`](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv)
- [`.agents/plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md`](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)
- [`.agents/plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md`](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md)
- [`.agents/plans/serving-and-speculation/FUSED_GPU_BATCHING.md`](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)
- [`.agents/plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md`](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md)
- [`.agents/plans/serving-and-speculation/README.md`](../plans/serving-and-speculation/README.md)
- [`.agents/plans/serving-and-speculation/TODO.md`](../plans/serving-and-speculation/TODO.md)

### prior-art (12)

- [`.agents/docs/prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md`](prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md)
- [`.agents/archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md`](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)
- [`.agents/archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md`](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md)
- [`.agents/docs/prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md`](prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md)
- [`.agents/plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md`](../plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md)
- [`.agents/archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md`](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md)
- [`.agents/plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md`](../plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md)
- [`.agents/docs/prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md`](prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md)
- [`.agents/docs/prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md`](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md)
- [`.agents/docs/prior-art/RESEARCH_SOURCE_ATLAS.md`](prior-art/RESEARCH_SOURCE_ATLAS.md)
- [`.agents/plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md`](../plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md)
- [`.agents/plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md`](../plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md)

### research (24)

- [`.agents/plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md`](../plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md)
- [`.agents/plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md`](../plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md)
- [`.agents/plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md`](../plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md)
- [`.agents/plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md`](../plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md)
- [`.agents/plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md`](../plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md)
- [`.agents/plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md`](../plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md)
- [`.agents/plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md`](../plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md)
- [`.agents/plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md`](../plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md)
- [`.agents/plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md`](../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md)
- [`.agents/plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md`](../plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md)
- [`.agents/plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md`](../plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md)
- [`.agents/plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md`](../plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md)
- [`.agents/research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md`](../research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md)
- [`.agents/docs/prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md`](prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md)
- [`.agents/plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md`](../plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md)
- [`.agents/docs/prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md`](prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md)
- [`.agents/plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md`](../plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md`](../plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md`](../plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md`](../plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md`](../plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md`](../plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md`](../plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md)
- [`.agents/plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md`](../plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md)

### public docs (13)

- [`docs/CLI.md`](../../docs/CLI.md)
- [`docs/DEVELOPMENT.md`](../../docs/DEVELOPMENT.md)
- [`docs/ENGINEERING_SPECIFICATION.md`](../../docs/ENGINEERING_SPECIFICATION.md)
- [`docs/OPENAI.md`](../../docs/OPENAI.md)
- [`docs/PUBLICATION_AND_REVIEW_CHECKLIST.md`](../../docs/PUBLICATION_AND_REVIEW_CHECKLIST.md)
- [`docs/README.md`](../../docs/README.md)
- [`docs/REFERENCES.md`](../../docs/REFERENCES.md)
- [`docs/WHITEPAPER.md`](../../docs/WHITEPAPER.md)
- [`docs/architecture-overview.svg`](../../docs/architecture-overview.svg)
- [`docs/model-benchmarks.svg`](../../docs/model-benchmarks.svg)
- [`docs/screenshots/README.md`](../../docs/screenshots/README.md)
- [`docs/screenshots/cli.png`](../../docs/screenshots/cli.png)
- [`docs/screenshots/web.png`](../../docs/screenshots/web.png)

### New durable handoff and archival additions

- [New master](FULL_COMPREHENSIVE_HANDOFF_2026-12-10_DIRECT_PAGED_LONG.md)
- [Next-agent prompt](NEXT_AGENT_2026-12-10_DIRECT_PAGED_LONG.md)
- [Original archived design](../archive/2026-q4/docs/original-design-2026-10/README.md)
- [Rejected Long variants and reusable oracle](../plans/model-execution/evidence/rocm-long-attention-2026-12-10/README.md)

Both archive READMEs enumerate exact preserved files and provenance.
No older documents or plans removed. For complete live pending work use
`git grep -nE '^[[:space:]]*[-*] \[[ ~!]\]' -- .agents/plans/`
and read the associated owning specs; this is discovery, not a second queue.
