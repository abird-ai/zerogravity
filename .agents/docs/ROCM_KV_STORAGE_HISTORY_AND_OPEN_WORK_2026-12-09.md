# ROCm KV storage — complete new history and all owning open work

**9 Dec 2026.** Companion to
[FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_KV_STORAGE.md).
Runtime35c8d9d6. This is the explicit requested handoff continuity
record, not a new mandatory evidence system. Read live plans/source for
implementation authority. The earlier complete chronology and original
specifications remain integral; this adds the subsequent interval without
replacing or dropping those records.

## A. Complete historical chain and exact subsequent ledger

Read [packed-attention predecessor](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md)
§§0–9 for the ten commits1243–1252 and historical interrupted candidate.
Follow [admitted-prefill handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
and [history](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md) §§A–F for
the entire prior implementation, all original specs, previous handoffs,
and full chronology. The new master §§2–3 retains the initial architecture
and direct reading chain down to original October decisions. Read every
linked historical record as necessary, not merely the newest summary.
[Original decision register](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
retains the original decisions/proposals/questions; later actual decisions
supersede historical proposals. Known historically unrecovered rewritten
graphs/aggregates, deleted reports and exact H15 evidence remain explicitly
unrecovered as documented in the previous pack. No claim of recovering
missing history. Git objects, actual old records and live plans are the
source of truth.

The new exact interval is 6ca3a65d..35c8d9d6, reachable ordinals1253–1267.
All surviving original records and earlier history files at the starting
checkpoint are retained. Full commit subjects/IDs below; git show/diff supplies
the complete exact source and documentation deltas without a checkout
or new source-diff archive.

|Ordinal|Commit|Subject|
|---:|---|---|
|1253|`45f7933ef3ea3801896585d24d7768a6b5f9dbde`|docs: hand off widened prefill and interrupted packed attention|
|1254|`3d783c0f48d0974e0fefcbb0eadcbdc330723be4`|Select exact packed QK and parallel maximum for long native attention|
|1255|`d20c5c8f33051b02488b10cd3b90893f7d04d578`|Record post-packed-QK stage costs and exact scheduling screens|
|1256|`9c04bcfe0e8345ea0771bb684621af12d994a90b`|Initialize exact SiLU tables on device and select native packed FFN multiplication|
|1257|`57e4315f00e22c4550d9ef9a997fbaf1b8b4d06d`|Reuse wave-uniform addressing and temporal probability tiles in packed attention|
|1258|`5c24b894ce1bd3471a869c66f7980ef265b68b70`|Reuse packed triangular inverse and native source GDN arithmetic|
|1259|`87acc0c9bd7de0ddbfdc88c5306de0dffdf40501`|Record fresh ROCm benchmark coverage and historical checks|
|1260|`72df16e7aaa90716d9f07239228d499e1c42e35f`|docs: localize ROCm parity gaps and prioritize architecture|
|1261|`c97864be997cf417e989969fad2851f9238326ea`|perf: select bounded HIP ingress fill and compound small gains|
|1262|`bce5456dc8b9abe1c19f98e320e73070a7925426`|perf: recover scoped exact attention and projection reuse|
|1263|`44199196df2a162b3d80948e159bbe693db06007`|perf: share invocation rotary and widen qualified 27B projections|
|1264|`9df3402cb0804f4f0bbe07e8eaafc2010ea7d22b`|perf: extend native attention to medium frontiers and fit packed scratch|
|1265|`7c3aa372b96558dd4cee8314455bb1048e5f5e76`|perf: reuse native packed attention for six-head groups|
|1266|`d7c781929abb4cf3c8350e58c0e6fe1ccfd4336d`|perf: store canonical BF16 KV and consume it directly|
|1267|`35c8d9d6d923a07f9ee77ce5eda8d15c6080fed6`|perf: reuse certified zero suffixes on private KV backings|


## B. Complete new measured and decision record

The following are the full recorded CURRENT_BASELINE sections for this
interval, preserved in their original reverse chronological order. This
includes historical intermediate decisions, partial screens and the
interrupted packed-QK note (now resolved). Later entries and current
source supersede earlier "next" instructions. In particular, bounded
idle-fill is now selected, old packing selectors are superseded by
canonical compact KV, and the final zero-suffix phase is accepted.
The old 6ca3a65d wider-prefill and earlier sections remain in
CURRENT_BASELINE and the predecessor; no old record is removed.
The entries are observations at their exact configurations, not current
cross-provider equivalence or a new acceptance manifest.

## 9 Dec — X2-07: skip certified zero KV suffix on reused backings

Control d7c78192. Keep contiguous canonical compact BF16 roots and
independent private candidates. Existing CUDA paged bridge gathers into
contiguous staging, so selecting it on HIP would not remove prefix
movement. First remove unnecessary full-capacity tail writes without
changing canonical physical +0 tails.

A whole pooled recurrent-state backing can retain the earliest byte
of its known zero suffix (full extent = unknown). Original exclusive
Write admission consumes this proof before enqueue. A status-validated
completed private output, checked against its exact Ready lease, can
renew it before exposure to any other writer. Fresh/unpooled/unknown
backings use full writes; abandoned/failed/uncertain writes do not
renew it. No transfer of initialized flag, logical generation, lease,
root or publication authority. Initial complete root clear also
certifies zero. No new cache, allocation class, wait, kernel or
device scratch. Existing shared compact append writes through the
maximum of actual frontier and candidate's dirty extent. Each cohort
member has its own checked extent, grid covers largest needed extent;
inactive suffix is already physically zero. Other F32 paths unchanged.
Active prefix is still copied/validated; no COW/page or root-clear
speed claim. Keep existing independent retirement/withheld semantics.

Existing actual 2B R256 and0.8B R128 full-state/logit/following-decode
witnesses all7 exact, same native capacities and admitted bytes.
2B C2/4/8 plus singleton and0.8B C32 existing actual ragged oracle
pass, full/compact and withheld. Initial Clippy nested-if lint fixed;
final source/GPU gates pass. No new permanent fixture; reuse existing
witness and runner. Final source differs from first physical candidate
only equivalent guard syntax. Retained direct prefill diagnostic
2B Long6.536123->6.450409s, Everyday.213217->.209590;
0.8B Everyday.208395->.195195, Standard.427879->.403835.
Single direct observations, not matched end-to-end speed claims.

Fresh native serving24GiB/context18432,2B R256 ABBA (two/arm),
0.8B R128 A/B (one/arm). All24 timed requests exact complete
IDs/prompt/output/usage/finish, no errors/refusals. TTFT seconds
and effective delivered rate:

|Model/profile|TTFT A->B|tok/s A->B|
|---|---:|---:|
|2B Micro|.035691->.034293|39.95775->42.8527|
|2B Short|.045079->.044473|41.15635->43.93925|
|2B Everyday|.218534->.213079|33.44265->36.211|
|2B Long|6.637236->6.592696|8.56225->8.6456|
|0.8B Micro|.024426->.022721|54.579->60.4033|
|0.8B Short|.031459->.029393|56.7728->62.133|
|0.8B Everyday|.212004->.199389|45.5927->50.8542|
|0.8B Long|6.557370->6.411322|11.5795->11.7457|

Dispatch counts unchanged; no extra device allocation. 2B Short
+6.76%, Everyday+8.28% rate. 0.8B Short+9.44%, Everyday+11.54%
(single pairs). Long smaller gain as most of the capacity is active.
All6 serving processes retire. Actual 2B model7199914676B,0.8B
4825074356B, same root/reserve/host/weight charges as control.
Final same-pool 2B Long16386 then Short122 replay: both
complete state/logits/following decode exact, physical +0 tail
retained across backing reuse; direct6.441564s/.043693s. Final
27B R128/context2560/75GiB all3 original full-state witnesses
exact, model58015994548B, root326631424B, host15592868636B,
same resident weights and original admission. Direct Short
.431081s, Everyday3.214434, Standard6.694492; no new serving
comparison. Run-local dynamic budget type fixed (u64) after
diagnostic compile error; no production change. Both tests retire.
Actual native2B C8/active8/context18432/24GiB warmed ABBA,
Micro and heterogeneous Short, one wave per profile per arm.
All64 timed requests exact complete IDs/prompt/text/usage/finish.
Pooled Micro184.702->222.637tok/s (+20.54%), median p95
TTFT97.387->96.463ms; Short127.441->151.152tok/s (+18.61%),
p95 TTFT541.092->496.504ms (-8.24%). Dispatches3426/54679
unchanged. Actual Micro8 width8 steps in every wave; Short
width8:41,width4:29,width2:35 in every wave (singleton remainder
also unchanged). Both B faster than both A for each profile.
All4 servers retire. This is long-configured short-workload
native A/B, not the earlier context512 vLLM comparison. No
higher-width performance or full matrix claim. All owned
GPU work complete, X2 idle.

Next direct compact page-aware append and attention without the
existing full-capacity staging bridge: existing immutable page table,
private partial-page COW, bounded actual page lease/access bindings
and original completion. Then tiled attention, independently batched
GDN and shape-stable scheduling. Do not introduce another canonical
cache or enable gather/scatter solely to label it paged. No fresh
vLLM, full workspace rerun, new tight-capacity or27B Long fit claim.
Run-local artifacts tmp/zg-kv-zero-suffix.

## 9 Dec — X2-07: canonical compact BF16 KV, direct attention

Control7c3aa372. Native V2 original8Q/2KV and24Q/4KV select the
existing typed BF16 physical state requirement for KV only.
Canonical token-major order, little-endian BF16 word pairs; the
existing logical state/readback, generation, private candidate,
publication and retirement owners are unchanged. Conv/recurrent
and other numerical/geometry routes keep original F32 storage.
Append certifies both new BF16 source words before packing;
copies/validates finite prior pairs and writes the original
canonical +0 tail. No duplicate cache, persistent shadow or
in-place mutation of committed state. Singleton and member paths
share the same append and compile-time compact load. Native
grouped scores read compact K directly, optional query packing;
PV consumes canonical compact V pairs with the original temporal
probability and stripe fold. Portable small-call/member
arithmetic retains its original order. Direct diagnostic logical
readback reuses typed plane conversion/tail validation. Removed
the redundant production transient K/V scratch selector; keep
the original widened/packed primitives and scratch sizing for
other consumers. No prefix copy elimination yet: next use
existing immutable pages/private append tail ownership rather
than duplicate caching.

Existing physical attention differential extended to compact
KV for both geometries (invalid low-bit BF16 producer case still
belongs to append); exact finite outputs, masked overflow, guard
and sticky flags. Run-local existing operator screen, all seven
geometry/frontier cells exact. Old transient packed versus
compact with optional query pack median microseconds:
8Q64rows/128tokens195.92->69.19;128/1024 459.13->449.60;
256/2048 1709.38->1788.86 (small loss);
256/8192 7452.10->7394.12;256/16384 19750.03->19182.28;
24Q128/1024 1286.80->1309.55;128/2048 2759.09->2741.40.
Direct compact without query pack also exact, generally slower
at medium/long; retain as fit fallback. Two history pack launches
and the history-sized scratch eliminated; not a universal operator
speedup. Actual seven small-model full-state/terminal-logit/
next-decode witnesses exact against retained previous results.
Direct2B R256 Long6.757093->6.536123s, Everyday.235853->.213217;
0.8B R128 Everyday.285101->.208395, Standard.461409->.427879.
Single retained diagnostics, not matched service medians.
Actual2B singleton and ragged C2/4/8,0.8B C32 pass existing
full/compact state oracle including withheld work.

At context18432 /24GiB: root473628672->247136256B per root;
four-root reserve1894514688->988545024B (864MiB saved);
2B model8143633076->7199914676B,0.8B5768792756->4825074356B
(both save900MiB including eliminated K/V scratch); host upper
2B16596362012->15010915100,0.8B16595759900->15010312988B.
Resident weights/context budget unchanged. Initial strict Clippy
flag on CubeCL modulo corrected with existing lint convention;
source/GPU gates pass including final removal of dead selector.
Actual small-model paths unchanged by final selector cleanup.
Actual final27B R128/context2560/75GiB all3 original
full-state/terminal-logit/next-decode witnesses exact against
7c3aa372. Model58697568948->58015994548B (-650MiB),
root494403584->326631424B,4-root reserve1977614336->1306525696
(-640MiB); host16767273756->15592868636B. Weights/context
unchanged. Direct Short.435869->.541707s (single negative cell),
Everyday3.260399->3.235241,Standard6.713660->6.736592.
No claimed27B serving improvement; exact state and memory win.
Final original model test retires.
Final native serving, context18432/24GiB,2B R256 ABBA
(two observations/arm),0.8B R128 A/B (one observation/arm).
All24 prompt/text/complete IDs/usage/finish exact, no error/refusal.
TTFT seconds / effective delivered tok/s:

|Model/profile|TTFT A->B|tok/s A->B|
|---|---:|---:|
|2B Micro|.036921->.035293|38.5432->40.1299|
|2B Short|.048204->.045086|38.1487->41.16885|
|2B Everyday|.223971->.224941|31.86635->33.0666|
|2B Long|6.964476->6.798417|8.07305->8.45585|
|0.8B Micro|.026879->.023924|50.4381->55.415|
|0.8B Short|.033028->.031386|53.4855->56.9392|
|0.8B Everyday|.220531->.213159|42.65->45.5652|
|0.8B Long|7.165381->6.594770|10.6944->11.5015|

2B Short effective+7.92%,Long TTFT -2.38%,rate+4.74%,
Long commands176225->175457.0.8B Long single pair TTFT -7.96%,
rate+7.55%, commands276322->274786. Micro/Short commands
unchanged, Everyday2B TTFT near-flat. All6 servers retire;
X2 idle, no new context admission or wide throughput claim.
Accepted architecture: smaller canonical state, lower traffic
and removal of K/V scratch, measured small-model net gains.

No full workspace rerun, new broad matrix or fresh vLLM comparator.
No actual new tight-budget capacity, 27B wide-cohort or Long fit
claim. Keep original page ownership work separate; next address
capacity-wide append/copies using the existing paged-state
foundation, then exact tiled attention and GDN/scheduler plan.
Run-local artifacts tmp/zg-compact-kv.

## 9 Dec — X2-07: six-head native attention for 27B

Control9df3402c. Extend the shared exact packed PV template and
native QK geometry from four to six query heads per KV head for
actual24Q/4KV. Same native/widened/packed paths and existing actual
frontier/row tile selection, no new arithmetic, reduction order
or authoritative KV representation. Static tile dispatch, same
cold catalogue and capacity-aware optional scratch. The original
mandatory R256/large-context reservation remains specific to8Q/2KV;
all new24Q/4KV packed scratch is optional. Other geometries unchanged.

Existing physical full-call differential extended to both geometries;
remove stale exact launch-count assertion on the auto-selected path
(the medium path uses three instead of two launches). Masked overflow,
nonfinite, signed zero, output guards and original KV checks pass.
One run-local operator screen, ten geometry/frontier cells and existing
lowerings, all exact. Complete operator median old->selected:
128 rows/128 tokens1.418->.262ms;128/1024 11.722->1.330ms;
128/2048 26.783->2.700ms;128/8192 134.612->13.364ms.
Last cell is isolated, not actual27B long-context fit.

Actual original27B R128,context2560/75GiB, both arms all active
state domains, terminal logits and next decode exact (same retained
Short/Everyday/Standard digests). Direct prefill seconds:
Short122 .444307->.435869, Everyday1016 4.015574->3.260399,
Standard2042 10.063015->6.713660. Model58685510324->58697568948B
(+11.5MiB transient), host16767273756B, root494403584B,
resident weights53786705920B unchanged. Both retire.
Initial stale test assertion corrected; final source/GPU gates pass
after cold-only fit guard. Physical R128 and small-model paths are
identical to the screened patch; final guard preserves existing
admission on untested larger 27B regions.

Fresh native A/B at same context/budget/region, one warmed
natural-EOS observation per profile/arm. All8 prompt/text/IDs/
usage/finish exact, no errors/refusals. TTFT seconds / tok/s:
Micro .311947->.311792 /3.8059->3.8074;
Short .421221->.403649 /3.8268->3.8277;
Everyday4.123713->3.325908 /3.2293->3.3218;
Standard10.165635->6.845532 /3.1567->3.3275.
Everyday TTFT -19.35%, Standard -32.66%, rate +5.41%.
Micro commands9281 unchanged; Standard263078->265174: latency
win, not a dispatch reduction. Both serving processes retire.
Retained historical vLLM Everyday1.953099s/Standard4.240320s;
current ratios1.70x/1.61x. No fresh comparator or repeated
serving medians. Full workspace not rerun.

No fresh vLLM comparator, 27B long-context fit or wide-cohort
qualification. Next producer-side packed KV and exact tiled
attention, then GDN preparation/shape-stable scheduler. Keep
existing shared primitives; no new benchmark fixture or full matrix.
Run-local artifacts tmp/zg-six-head-attention.

## 9 Dec — X2-07: medium-context native attention and optional packed scratch

Control44199196. Existing native grouped QK/PV/softmax on measured
8Q/2KV geometry: rows>=32, actual frontier>=64; native widened
for frontier<128 or no admitted packing, packed at >=128.
Medium score reuse4 rows widened/8 packed; original16 for frontier
>=4096. Other geometries and cached decode unchanged. No new
kernel; prepare widened and packed alternatives once. Reuse
original disjoint scratch and sticky fault checks. Private packed
Q/K/V scratch grouped in one capacity descriptor. Preserve
existing R256/large-context allocation; for other regions fit
largest complete16-token frontier into remaining device room
after existing root/cohort/weight/padding/SiLU reservations.
Full capacity if it fits, no extra quota or lost ordinary fit;
larger frontier uses existing widened path. No new root format.

Physical existing fault differential and one medium operator
screen (17 capacity/region/frontier cells, 12 existing lowerings,
all exact). Complete operator medians including packing, us:
128/128 at capacity2560: old484.9->packed8-row102.5;
256/1024 at18432: old7180.3->872.2;
248/1016 terminal:6887.2->1140.2;
128/2048 at18432: old grouped5440.7->884.9.
Short native widened64/64 at512:178.0->50.1us.
Seven actual full-state/logits/next-decode witnesses exact (2B
Short/Everyday/Standard/Long,0.8B Short/Everyday/Standard).
Direct2B Everyday.345874->.235853,Standard.510089->.446530,
Long6.855015->6.757093s. 0.8B Everyday.331183->.285101,
Standard.550209->.461409. Single diagnostics.

Native singleton ABBA,24GiB/context18432,2B R256/0.8B R128.
All40 timed requests complete, exact prompt/text/IDs/usage/finish,
no refusal/error. Median TTFT seconds, delivered effective rate:

| Model/profile | TTFT A->B | tok/s A->B |
|---|---:|---:|
|2B Micro|.038333->.037989|37.671->38.618|
|2B Short|.050238->.047916|39.173->39.230|
|2B Everyday|.329813->.223620|29.771->31.872|
|2B Standard|.518762->.455310|29.742->30.183|
|2B Long|6.989025->6.895840|8.065->8.110|
|0.8B Micro|.026709->.026414|50.930->52.487|
|0.8B Short|.035912->.033192|53.453->53.493|
|0.8B Everyday|.320954->.222821|40.574->42.710|
|0.8B Standard|.557413->.455880|39.019->39.469|
|0.8B Long|10.870327->7.188441|9.013->10.669|

2B Everyday -32.2%, Standard -12.2%;0.8B Long -33.9% TTFT,
+18.4% effective rate. Micro commands unchanged. New separated
probability and packing increase forward commands:2B Everyday
25736->25832, Long176171->176225;0.8B Long273976->276322.
Measured latency wins, not dispatch-count wins. Model2B8143633076B
unchanged;0.8B5730519732->5768792756B (+36.5MiB); host/root/
weights unchanged. All8 retire. Historical (not rerun) vLLM2B
Everyday.150225/Standard.371530/Long5.291991s;0.8B
.089684/.249763/4.337919s. Remaining gaps; no parity claim.

Actual11800MiB R128 2B scratch fits partial capacity:
model8078219956B vs total model budget8078229504B (original
8053119668B with rotary). Initial Long10.669169s vs retained
12.307144s (different checkpoint/single sample). Short.047228s,
Everyday.322445,Standard.655862. Keep original16-row reuse
also for long widened fallback; final only affects beyond packed
capacity, not normal ABBA routes. Final10.497003s/6.5368tok/s,
exact complete token IDs/text/usage/finish; all5 initial tight
profiles and final Long match roomy control. Partial packed
frontier12000 tokens, actual beyond-frontier widened fallback.
Both tight processes retire. Single samples, not matched speedup.
Actual2B C8/active8/context512/24GiB native Short ABBA:
all32 timed requests exact across all4 waves (530 outputs/wave),
pooled148.390->148.854tok/s, median p95 TTFT504.976->504.899ms;
near-flat. All4 retire. The existing compare CLI's second slot
named vllm was the native candidate, not a comparator run.
Source/GPU gates passed on assembled candidate; passed again
on final long fallback. No full13 rerun; no new27B physical
scope or complete0.8B Long state witness (complete serving IDs
are exact).
One existing physical differential, one run-local screen, reused
state test and serving runner; no new permanent fixtures. Actual
run logs tmp/zg-medium-attention; not a new evidence framework.
Next 27B 24Q/4KV group geometry, producer-side packed KV and
tiled attention, independent GDN preparation, arbitrary-width
scheduler. Keep main plan and small-gain policy; no broad matrix
restart or silent numerical reassociation.

## 9 Dec — compound recovery: share rotary preparation and widen 27B small projections

Control bce5456d. The old packed Q/gate/K/V head-local consumer has
been superseded by native OrderedRows::attention_qk (already two
launches including trig). Recover the surviving duplication instead:
same positions, original immutable frequency/table and 64 rotary
dimensions across all attention layers. Native V2 reserves its
existing TRIG scratch slot for region_rows*64 FP32 words (at least64
rows, also covers up to64 ragged members). Invocation-local readiness,
never persistent cache, reuse only across the validated same call/
member span; aligned prefill broadcasts its original span. The old
portable route unchanged. No new root, allocation owner or arithmetic;
first trig launch performs original sticky fault checks. Planned
trig launches per forward6->1 for0.8B/2B,16->1 for27B.
Actual 2B R256 model8143567796->8143633076B (+65280);
0.8B R128 5730487220->5730519732B (+32512). Host upper/roots/
resident weights unchanged. All7 direct original state/logit/next
decode witnesses match previous accepted control exactly (2B
Short/Everyday/Standard/Long,0.8B Short/Everyday/Standard).
Direct 2B Long6.946787->6.855015s, Everyday.327999->.345874s;
0.8B Everyday.317114->.331183s, Standard.550341->.550209s.
Single sequential samples; not reliable per-profile performance claims.
Existing actual native ragged differential passed2B C2/4/8 and
singleton,0.8B C32 (31/47 original prefixes,two steps,all domains,
full logits and compact packet, withheld work). Relevant source/GPU
gates passed. Transfer of the planned new benchmark Python runner
was blocked by a tool safety check; did not retry the blocked transfer.
Existing state test and existing comparison CLI used instead.

Stock pointer-array BF16 pair recovery: run-local isolated native HIP
operator screen (same original pitches, independent equal matrices,
no trained weights or address readback). Each mode compared complete
compact output planes to separate stock TN. Mode1 includes one
device pointer-table init, excludes actual flight PageGuard/setup
overhead. Mode2 is original native vector pair, already selected for
small2B/0.8B and tiny27B. Warm repeated device-event medians, us:

| M x K, input rows | Separate stock | Stock pair + table | Native pair |
|---|---:|---:|---:|
|16x1024,N8|47.286|26.552|4.690|
|16x2048,N8|78.115|40.596|6.850|
|48x5120,N8|190.688|98.755|13.202|
|48x5120,N32|192.700|94.875|13.467|
|48x5120,N64|182.745|94.329|13.542|
|512x1024,N32|48.409|27.954|6.790|
|1024x5120,N32|202.157|104.917|42.866|
|1024x5120,N64|204.720|105.872|79.105|
|3584x1024,N8|70.571|75.288|--|
|3584x1024,N32|70.516|75.618|--|
|3584x1024,N64|70.798|75.616|--|
|17408x5120,N32|1801.319|1693.330|--|
|17408x5120,N64|1824.491|1704.834|--|

All19 measured shape/width stock pairs exact, native alternatives
exact when exercised. Additional 27B M48 and1024,K5120,lda5184,
N1..64 each (128 geometry cells), mixed exponent/signed-zero/
subnormal finite input set: both native output planes exact to
stock for every cell. No claim for N>64 or arbitrary providers.
Recover existing VectorizedK128 route for these two authenticated
27B geometries up to64 rows (original 64-row reference partitions
remain respected; >64 stays provider). No new kernel/catalogue/
allocation. Actual original Qwen3.8-27B C16 at context512,86GiB:
ragged31/47 two decode steps, aligned reference controls, full
logits and compact packet, withheld state all pass, model charge
64797760576B; clean retirement. This is intra-candidate ragged
equivalence plus isolated cross-implementation arithmetic,
not a cross-binary complete27B state digest. Combined source/GPU
gates pass. Small-model scopes unchanged from trig-only selection.

Actual native-to-native ABBA Qwen3.8-27B C32,active32,
context512/86GiB,8 repeated real corpus prompts per32-request
wave, cap8, distinct warmup, exact inputs and complete provider IDs.
All128 timed requests agree in raw prompt/text/IDs/usage/finish;
all4 waves produce8 complete width32 groups and256 output tokens.
Pooled effective rate43.437066->43.846895tok/s (+0.94%);
median p95 TTFT2.953511->2.964393s (+10.88ms/+0.37%).
A rates43.7659/43.1131; B44.1263/43.5710: overlapping samples,
small positive observed pooled change, not a robust isolated speedup.
All4 providers retire. Both are native; existing compare CLI's
second slot named vllm is only the candidate label, not a vLLM run.
No new current comparator claim. Small2B C8/active8/context512/24GiB native Micro ABBA,
same real corpus and cap8, all32 measured requests exact across
four fully aligned8-step waves and all4 retire. Pooled rate
232.418073->228.255207tok/s (-1.79%); median p95 TTFT
81.064675->85.750364ms (+4.69ms/+5.78%). A rates231.4101/
233.4349; B225.5412/231.0353. Keep the negative cell. Select
the small architecture improvement (same trig work once per
invocation and fewer dispatches; no arbitrary shape-dependent
regeneration) under the user compounding rule, not a claim of
small-model speedup. Reassess if a sustained relevant regression
appears in subsequent actual main-plan benchmarks. All8 serving
processes and earlier physical tests retired, X2 idle. Source/GPU
gates passed on final combined batch; full13 not rerun this slice.

Do not restore stock pointer-array path for already faster native
small matrices or slower0.8B FFN. For remaining27B large FFN pair
N32/64 signal -6.0/-6.6% operator time incl table; recheck against
native cyclic full-K widening and actual original flight guards,
not a full-model gain. Prior complete-head GDN fusion still
superseded/lost wide occupancy; no new consumer. Resume main
attention/general producer-reuse and arbitrary-width decode plan;
keep CUDA-specific recovery and deferred stock large-pair signal
in owning plan. Raw X2 logs, L5 scripts/patches under
tmp/zg-compound-head. No new permanent fixture.

## 9 Dec — compound recovery of exact attention and projection primitives

Control c97864be (selected idle fill in both arms). Restored compiler-
visible packed QK explicit FMA and packed/temporal PV separate RN mul/add
(no contraction/reassociation), original reduction/fault behavior. Narrow
singleton two-activation-tile weight reuse on authenticated original
linear stock shapes and pitches,33..128 only when Stock region>128;
Reference64 limited to64 and partial region. Do not enable on cohorts. Recovered paired compact
placement of adjacent dense siblings using two distinct aligned views of
the existing accumulation arena, only if both fit and no native pair or
direct route applies. Same cold prepared catalogue/flight, no allocation,
authoritative state or projection arithmetic change.

Existing physical attention/fault/guard, paired placement, native WMMA
and fused gate/up differential passed. Fresh direct full-state/logits/
following decode A/B, 2B R256 Short122/Everyday1016/Standard2042/Long16386
and 0.8B R128 Short/Everyday/Standard: all7 exact. Long digest
30a85046e8203028063963f5812f9aa8ff30732e2bc214bea267bc4c2badc8de.
Direct2B Short.069299->.068299, Everyday.369539->.327999,
Standard.515679->.513452, Long7.238194->6.946787s. Single direct
samples, not isolated component or matched serving speed claims.

Actual native singleton warmed ABBA,24GiB/context18432, one request/
profile/load, all36 complete IDs/prompt/text/usage/finish exact,
zero errors/refusals,8 clean retirements. Median TTFT seconds,
effective output rate, physical forward command counts:

|Model/profile|TTFT A->B|tok/s A->B|Dispatch A->B|
|---|---:|---:|---:|
|2B Micro|.037234->.038227|38.4217->38.3647|3513->3513|
|2B Short|.049826->.050440|39.0822->39.1103|17589->17547|
|2B Everyday|.326939->.328322|29.8474->29.6867|26073->26001|
|2B Standard|.524638->.520651|29.5977->29.6932|63323->63179|
|2B Long|7.347441->7.027043|7.83025->8.0365|178253->177101|
|0.8B Micro|.025868->.026118|51.9079->52.5105|4535->4367|
|0.8B Short|.035732->.035394|53.1483->53.0099|29453->28421|
|0.8B Everyday|.321582->.321084|40.5011->40.5439|50231->48491|
|0.8B Standard|.561354->.562049|38.8805->38.8527|139439->134591|

2B Long TTFT -4.36%, effective rate +2.63%, latency15.4524->15.0549s.
Both candidate Long samples faster than both controls. Short/medium
and small-model service near-flat;0.8B dispatches -3.48..3.70% with
no new allocations. No isolated attribution of individual changes.

Wide ABBA context512/active32/24GiB, 2B+0.8B, Micro C8/C32 four
waves/arm, Short C8 two/arm:40 waves/704 requests, all complete.
339/352 B requests with matching observable width/frontier histories
exact all IDs/hashes/usage/finish,13 unmatched; no claim of full
shape-invariant equivalence. Both arms all Micro waves fully aligned.
Pooled tok/s and median p95 TTFT:
2B MicroC8 232.932->233.764,79.428->79.360ms,3484->3466 dispatches;
C32 366.480->369.179,311.093->307.668ms,4602->4566;
ShortC8 148.180->148.155,500.946->501.319ms,55470->55398.
0.8B MicroC8 294.417->298.905,65.075->63.451ms,4416->4272;
C32 470.316->471.738,234.718->234.929ms,4896->4728;
ShortC8 175.165->175.325,340.818->342.163ms,91208.5->87325.5
dispatch medians with differing shape histories. All8 wide processes
retired. No new vLLM comparator; retained fresh2B Long5.292s reference
ratio1.328x, not current matched parity.

Other retained candidates screened against CURRENT selected operator:
old fused gate/up (current streaming vector pair + native table SiLU)
D1 210.366->259.300us, D4 208.422->259.960, D8 209.361->259.654;
all exact, three rotating6144x2048 pairs, warm matched events.
Two-pass RMS width128 now loses to native direct: groups1024
18.799->43.098us,4096 34.399->140.482,6016 46.855->195.447,
16384 117.909->498.374. Exact. Bounded portable Gram now loses
against selected IEEE path; heads128 74.798->203.435us and512
129.836->1046.912;16 cold-first events dominated, retained not
a warm comparison. All exact. Keep primitives, do not restore
superseded selectors. These are current operator measurements,
not whole-model losses for every possible future consumer.

Broad reuse first tight11800MiB R128 candidate Long14.655s vs
historical12.323s and fewer commands; full-R128 reuse not a good
default. Excluding full regions restored matched Long12.280572
->12.256827s (single pair), but Short.050118->.067945s and
rate39.1573->38.4408. Keep measured small wins without this
uncompensated tight Short penalty: final Stock reuse requires
prepared region>128, Reference64 <=64/partial region. Normal
2B R256 and0.8B R128 and both wide scopes unchanged by correction.
Final physical11800MiB R128 replay (one candidate sample against
the fresh control above): all3 complete IDs/prompt/text/usage/finish
exact. Micro38.144->37.821ms, Short50.118->50.838ms,
Long12.280572->12.307144s; rate37.662->37.6438,
39.1573->38.9556,5.9621->5.9511. Dispatches3513 unchanged,
17589->17547,221161->215785. Final tight fallback essentially
flat; no claimed speedup from single samples. Model8053087156B,
host16596362012B, roots/weights unchanged. Normal2B model8143567796B,
0.8B5730487220B, unchanged host upper/resident/root inventories.
All4 tight candidate/control processes retired cleanly.
Full13 workspace phases passed on broad assembled batch; relevant
source/GPU phases passed on partial-region-only narrowing and
again on final Stock region>128 selection.
No additional permanent fixtures. All L5 source/scripts and X2
raw records under tmp/zg-compound-recover. Retain broad patch
and binary only as run-local evidence. 27B fresh physical scope,
remaining head-prep/stock pair and CUDA-dependent screens remain
open; no generalized performance claim. Next recover remaining
surviving cheap producer/rotary edges, then medium attention
and architectural roadmap.

## 9 Dec — compound gains: bounded idle-ingress fill

User re-evaluated the earlier rejected bounded-fill scheduler: modest
wide-server singleton latency is acceptable for higher aggregate
throughput. Exact previous seven-source-file candidate restored,
optional shared InitialFill quiet2ms/deadline24ms from first dequeue,
only initially idle HIP source fused-wave route. No wait in sequential
cohort0 or live-decode/finite/restored-prefix paths; original queue,
admission, arithmetic, publication and resource owners. Existing
112-wave ABBA/2488 requests: pooled 2B C32 Micro338.98->370.12tok/s
(+9.2%), 0.8B C16 361.78->401.78 (+11.1%), C32 411.93->473.39
(+14.9%), C64 404.91->413.93 (+2.2%). Wide-server C1 TTFT
32.78->36.48ms (2B),21.47->24.24ms (0.8B); 0.8B Short C8 pooled
181.32->171.83 with output variation. All original cells retained.
Same observable width/frontier-history reanalysis:1201/1244 B
requests match control histories, all exact IDs/prompt/text/usage/
finish,43 unmatched. Baseline itself exhibits shape-associated
variation; no demonstrated same-history mismatch, not proof of
shape-invariant states. Track first arithmetic divergence independently.
Additional actual27B A/B Micro C1/8/64 at active64/86GiB/context512:
all146 exact, same dispatch14337/13850/81898, C8/C64 all8 full-width
steps per wave. Both retire; rate essentially flat, single pair,
no speed claim. All owned GPU work retired. Full13 workspace phases passed on
exact restored source; existing physical evidence reused. Prior raw fill records
and candidate binary in tmp/zg-parity-localize; L5 smoke in
tmp/zg-compound-gains. New compounding policy in repo-specific
AGENTS.md; detailed [review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md).
Reopen small positive scoped candidates, not broad losing selectors,
then combine compatible changes with medium attention and architecture
work. No requirement to finish exhaustive matrix or prove large
standalone gain per helper. Preserve exact numerical/ownership/fit
contracts and separate unqualified scopes.

## 9 Dec — physical parity localization and architecture reprioritization

[ROCm parity architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md): fresh
actual native/vLLM kernel traces at short, medium, Long and C8/16/32.
Long attention subtotal3.930s vs vLLM1.278s; Everyday old score/PV
121.128ms vs vLLM attention-name7.667ms. Native C8 Micro GPU sum
223.390 vs268.974ms; C32 566.155 vs441.223ms even fully populated.
Initial fill A/B 112 waves/2488 requests: pooled C32 +9.2% 2B/+14.9%
0.8B, but singleton latency, Short loss and pre-existing shape-associated
output divergence. Candidate not selected. User requests focused work,
not broad matrix completion. Runtime unchanged. Prioritize attention
fast-path reach, producer-side packed KV, shape-stable ragged/refill
scheduling, independently batched GDN preparation and compact decode.
## 9 Dec X2-07 — fresh three-model benchmark, partial matrix checkpoint

Runtime unchanged: `5c24b894`. X2 gfx1151, original BF16 snapshots,
pinned vLLM 0.33.0, same raw prompts, greedy natural EOS, prefix reuse
disabled. Five established realistic profiles; offered C1/2/4/8/16/32/64.
Single measured population per cell, warmup up to eight output tokens.
Fresh results are observations, not a new paired optimization acceptance.
C1 small models: 24 GiB/context18432/active1; 27B: 75 GiB/context2560.
Wide Micro/Short: context512; 0.8B active64 and 2B active32 at 24 GiB,
27B active64 at 86 GiB. C1 wide-server cells are distinct configurations.

85 completed observations, 924 requests, exact input lengths, no completed
cell errors/refusals. Unique native 45/105, vLLM 36/105, paired 36/105.
11 providers retired; GPU idle, no KFD owners. 27B Short C16 hit the
checkpoint time deadline (16 timeout errors), not a device-fit refusal.
No throughput/TTFT result for incomplete cells. No full-matrix claim.

Fresh singleton TTFT seconds / delivered tokens per second (ZG / vLLM),
Micro, Short, Everyday, Standard, Long in order:
- 0.8B TTFT .025762/.031636, .036203/.032537, .322916/.089684,
  .559022/.249763, 11.07109/4.337919; rate 52.5514/89.8557,
  53.0857/111.8591, 40.4673/85.0896, 38.8339/65.5351, 8.9277/13.4041.
- 2B TTFT .037518/.037458, .050536/.039944, .328820/.150225,
  .525148/.371530, 7.403127/5.291991; rate 38.0127/46.5604,
  39.0089/50.5668, 29.7917/40.8505, 29.5807/35.1886, 7.8383/9.9146.
- Qwen3.8-27B TTFT .32524/.30019, .42747/.34900, 4.14519/1.95310,
  10.29678/4.24032; rate 3.7822/3.9771, 3.8119/4.0454,
  3.2214/3.6246, 3.1429/3.4891. Long unmeasured.

2B C32 Micro rate 237.9137/516.7566, TTFT .433028/.234782;
Short 326.3578/542.9029, 1.270874/.872097. 0.8B C64 Micro
347.5789/974.9700, .810789/.306762; Short 403.5287/1111.2049,
1.898192/1.312223. 27B native Micro C64 36.8662, 8.229865;
Short C8 12.8705, 7.756509. Output lengths diverge in several Short
populations; raw observed rates retained, strict matched-work speed
ratios withheld where the existing 20% rule fails.

Historical vLLM raw identity comparison: exact-profile 2B C1 inputs,
output hashes, counts, finish reasons match retained December results.
Long TTFT 5.380354 (8 Dec), 5.444231 (earlier 9 Dec), 5.291991 fresh;
rates 9.9347, 9.7751, 9.9146. Fresh native/vLLM Long ratio 1.399x.
Do not interpret single-sample/warmup variation as a regression.
C32 Micro older vLLM median 520.6837, .231350 vs fresh 516.7566,
.234782; Short 540.86165, .801708 vs fresh 542.9029, .872097.
Exact input identity, output identity differs at concurrency.
Legacy 47+3 observations are separate, not matched fresh checks for
0.8B or 27B. No universal historical consistency claim.

Raw `tmp/zg-fresh-matrix-20261209/matrix.jsonl`, per-configuration
JSON and lifecycle receipts on X2; L5 authored runner and summarizer
in the matching tmp directory. User-facing HTML/CSV exported separately.
Next (superseded by user direction below): do not finish remaining 69
paired cells as a condition of optimization. Target discriminating
performance experiments instead. Keep 27B CUDA and desktop separate.

## 9 Dec X2-07 — paired inverse application and native GDN arithmetic

Actual original2B Long16386 R256 substage screen: exact complete
state/logits/next-decode witness; direct7.628216s with profiling.
Sampled ten actual regions, integral over64 full regions:
GDN1.571786s (prior coarse1.353104s; fine-event overhead, not a
regression comparison), solve.367979, coeff.206234, Gram epilogue
.192958, decay.118974, prior GEMM.109107, Gram.099601, QKV.099340,
state GEMM.075384, RMS.070582, core GEMM.057697, gate.048763,
state epilogue.044892, prior epilogue.042645, core epilogue.037630.
Not exhaustive device busy time. L5 tmp/zg-gdn-substages profile
overlay and replay; X2 profile.log.

Shared PanelPair retains provider TRTRI and packed inverse pitch128;
disjoint RHS column tiles own all64 rows, reuse factor for both
128-column RHS, original sequential K64 FMA and +0 epilogue.
All reads complete before in-place writes; no new workspace.
Physical gfx1151 supplied-factor TRSM-EX reference: all56 candidate
cells (7 tiles x16/32/48/128 heads x2 finite mixed-exponent input
sets including subnormals/cancellation/signed zero) exact.
Selected 32x16_4x4 apply-only medians, pair microseconds:
16 30.679->16.479; 32 45.119->20.840; 48 61.559->24.480;
128 132.476->47.879. Factor generation unchanged. Native selection
only for qualified ordered_f32 factored singleton heads16/32/48;
other routes retain provider methods. Initial standalone diagnostic
loader failure repaired only generated executable interpreter/rpath,
not host settings. L5 tmp/zg-paired-solve; X2 screen.log.

Native V2 coefficients reuse the original SLEEF softplus schedule
and existing IEEE add/mul/fused operations for finite operands;
division/correction and exceptional portable fallback retained.
Native negative exp uses original MKL HA normal-range schedule;
rare/underflow portable FP64 retained. Native decay_rows and
Gram-decay epilogue retain masks, signed zero, sticky status;
original bounded exp primitive remains. Existing complete padded
Gram/fault and coefficient private-stage differentials pass.
Source/GPU feature gates pass; no full workspace rerun.

Actual full Long direct7.481749->7.168928s; exact full witness
30a85046e8203028063963f5812f9aa8ff30732e2bc214bea267bc4c2badc8de.
Matched native ABBA original2B C1 R256 context18432 24GiB, one
measured request/profile/arm, all12 complete IDs/text/prompts/usage/
finish exact, no refusals/errors. Median TTFT micro32/8
39.087->37.522ms; short122/43 52.290->49.558ms; Long16386/121
7.548425->7.230382s (-4.21%); both B faster than both A on Long.
Long effective offered-window output rate7.7722->7.93195tok/s;
latency15.566959->15.253261s. Dispatch micro3531->3513,
short17625->17589, Long182879->178253 (-4626). Required device
model8143567796 bytes, host upper16596362012, root/weights/context
unchanged. Tight11800MiB R128 actual fit8053087156 unchanged;
all3 exact complete IDs vs previous tight, no errors/refusals.
Tight Long12.621201->12.323186s (single sample, not ABBA);
dispatch225787->221161. All jobs retired, X2 idle.
L5 tmp/zg-gdn-native selected.patch/gate.log/replay scripts;
X2 gram.log/coeff.log/state.log/abba.log/tight.log and JSON.
Historical vLLM Long5.443s; remaining gap1.787s / ratio1.328x.
No fresh comparator, broader model/cohort benchmark or isolated
end-to-end attribution of the combined changes. Post-selection
stage profile deferred to next phase; reuse existing observer.
Continue substantial exact attention/producer reuse and remaining
GDN/FFN costs, then broader models/cohorts. Avoid marginal repeats.

## 9 Dec X2-07 — wave-uniform packed attention and temporal P

Following the SiLU selection, actual Long attention dominated the
sampled stage integral (4.463s of8.163s). Three isolated screens
on X2, same 256-query8/2 geometry, exact output and existing fault
differential including tail, nonfinite V and masked dot overflow:
- Certified BF16 FMA: nonzero |V| in [2^-32,2^32], |P| in
  [2^-100,1], products exact FP32 (least bit >=2^-146);
  preserve signed zero, original stripes and separate RN fallback.
  Certify V during packing, P at probability producer; no new
  numerical approximation. 16K PV8.139->7.671ms, complete
  attention23.691->23.285ms; gain too small for extra certificate
  storage/reset and branches. Retain full run-local implementation
  in tmp/zg-pv-certified; no production selector.
- Temporal P: in-place complete 16-token stripe-major tiles,
  widened or packed BF16. Same original probability rounding and
  score pitch, read-before-permuted-write barrier, four original
  temporal steps per uniform vector load. At8K whole10.079ms,
  uniform-index only9.908, widened temporal1-row9.000,
  widened temporal2-row8.910; at16K22.998,21.722,21.628,21.569.
  Packed temporal P slower at16K; wider widened tile marginal.
  Both exact and retained without selection.
- Packed QK wave-uniform token coordinate and PV wave-uniform
  stripe coordinate. Combined screen, no static-head specialization:
  8K10.1925->8.5875ms,16K23.2305->20.978ms (15.7%/9.7%).
  Four-head unroll little extra benefit; retain run-local variant.
  All screen cells exact; no attribution to isolated arithmetic
  alone. Retained overlays/scripts in L5 tmp/zg-pv-temporal,
  tmp/zg-attention-uniform, corresponding X2 screen.log/fault.log.

Selected shared attention_wave() native scalar address lowering on
packed QK/PV, and widened temporal P for complete 16-token tiles
on existing packed V route; original token-major fallback for
incomplete tiles and nonpacked routes. Prepare both producer and
consumer at cold catalogue, not runtime compile. Packed P and
wider row temporal primitives remain available. Original QK FMA
tree, probability and output BF16 boundaries, separate PV RN
mul/add, stripe fold, all status, authoritative KV and private
flight unchanged. No additional scratch, root or dispatch.
Assembled physical differential passes (existing test plus two
complete-tile fault cases). L5 source/GPU feature gates pass.

Actual original2B Long16386 direct7.481749s vs prior8.312588s
(-10.0%), complete state, terminal logits and next decode exact.
Matched warmed native ABBA C1/R256/context18432/24GiB:

| Input/output | TTFT control -> candidate | Effective tok/s | Dispatches |
|---|---:|---:|---:|
|Micro32/8|39.353 -> 39.412ms|37.784 -> 38.288|3531|
|Short122/43|52.882 -> 52.683ms|38.977 -> 38.899|17625|
|Long16386/121|8.246578 -> 7.543426s|7.434 -> 7.775|182879|

All12 complete wire token IDs, prompt/text hashes, usage and finish
exact, no errors/refusals; both candidate Long runs beat both
controls. Long TTFT -8.53%, effective rate +4.60%, latency
16.2763->15.5608s. Historical optimized vLLM5.443s ratio1.386x
(not fresh comparator). Model bytes8143567796, host16596362012,
context4GiB, roots/weights unchanged. Actual11800MiB selects R128,
model8053087156B unchanged; all3 outputs/dispatches exact vs
retained tight control. Long12.6555->12.6212s single samples
(no matched speed claim). All5 servers retire; no additional fit
or broader model/cohort claims. L5 tmp/zg-attention-temporal-selected
selected.patch/gate.log/profile.patch and scripts; X2 fault.log,
state.log, abba.log/tight.log and per-request JSON.
Post-selection actual Long split profile exact, direct7.533772s;
same ten-region interpolation over64 full calls, terminal2 excluded.
Attention3.782349s (prior4.462585, -15.24%), GDN1.353104,
other projection.703876, FFN1.031762 (activation.039190,
gate/up.675514, down.303382, pack.013675), convolution.065852,
remaining.482911; total7.419854s. Sampled stream-event estimate,
not exhaustive kernel busy time. Attention still51.0%; GDN next
largest individual stage. Investigate actual GDN substages and
material attention algorithm/data reuse rather than re-running
marginal instruction screens. Remaining2B gap to historical vLLM
2.100s, so further exact work needed before parity. Other models,
wider cohorts and a fresh comparator remain open.

## 9 Dec X2-07 — device-initialized SiLU table and native packed FFN

Actual Long R256 FFN split localized1.156755s to activation. Existing
lookup was not selected: diagnostic mandatory host16393954076B,
limit17179869184B, current reservations2547269209B, device headroom
13436527692B, immutable fit and host FP environment both true;
after optional host table reservation, remaining quota below full
conservative mandatory envelope. Do not remove this guard or assume
all current reservations overlap the model inventory. Generate the
same immutable 256KiB table in its original admitted device allocation
using the shared exact source SiLU kernel. No host table staging,
host FP-mode dependency, new lease authority, or loosened host limit.
Cold V2 catalogue includes the table producer only if device fit
allows; initialize through original owned write/completion. Other
numerical profiles and no-fit arithmetic fallback unchanged.
Retain shared host reference table generation. Compact FFN uses
existing IEEE/RNE multiply for finite BF16 operands with original
exceptional arithmetic; keep both source BF16 rounding boundaries.
Existing table differential checks all65536 words exactly including
invalid slots; existing compact FFN sticky fault and output differential
passes for lookup and direct arithmetic. Isolated256-row6144-wide:
direct portable705.819us, existing lookup40.492us, IEEE lookup
17.875us (32 lanes; 64/128/256 no material gain). Preserve portable
variant. Initial operator screen retirement guard saw idle VRAM
fall from259776512 to250830848B; no KFD owner/busy work, both tests
passed; corrected diagnostic idle criterion to accept lower than
prior idle floor while still requiring zero busy/KFD owners.
Actual original2B Long16386 direct8.312588s vs diagnostic control
10.513955s, complete state/logits/next decode exact.
Matched warmed native ABBA same C1/R256/context18432/24GiB:

| Input/output | TTFT control -> candidate | Effective tok/s | Dispatches |
|---|---:|---:|---:|
|Micro32/8|44.543 -> 39.139ms|36.016 -> 38.333|3783 -> 3531|
|Short122/43|67.747 -> 52.632ms|36.549 -> 39.019|19173 -> 17625|
|Long16386/121|10.479670 -> 8.258171s|6.500 -> 7.426|187235 -> 182879|

All12 requests exact IDs, text hash, prompt, usage, finish;
zero errors/refusals, four exits0 and clean retirement. Long TTFT
-21.20%, effective tok/s +14.25%; historical vLLM5.443s ratio1.52x.
Model required8143305652->8143567796B (+256KiB); host upper,
context, resident weights and roots unchanged. Shared lookup also
enables previously qualified gated/cached paths; combined gain,
not attribution solely to packed FFN multiplication.
Actual11800MiB selects R128, model8053087156B (+256KiB);
all3 outputs exact to retained tight control, Long14.765->12.656s
(single sample), dispatches230143->225787. All5 servers retire.
L5 source/GPU feature boundary gates passed; no redundant full13
run for this scoped GPU change. Physical actual-model scope is2B C1;
no new 0.8B/27B or wider cohort benchmark claim. X2 tmp/zg-ffn-native
state.log, abba.log, tight.log, table.log, fault.log, screen.log
and per-request JSON; L5 gate.log and run-local overlays.
Post-selection actual Long split profile exact, direct8.422469s;
same ten-region interpolation over64 full calls, terminal2 excluded.
Attention4.462585s, GDN1.363689, other projections.728855,
FFN1.047576 (gate/up.683845, down+widen.309807,
activation.039977, pack.013946), convolution.066986, rest.493996;
total8.162686s. Compared to prior same split profile, activation
1.156755->.039977s, convolution.880700->.066986s, GDN
1.643430->1.363689s. These are sampled stream-event estimates;
not exhaustive kernel busy time. Attention now54.7%, largest
remaining target; GDN and projection/FFN next. Prior direct
measurement of admission refusal was recorded above; profile.log
now contains the post-selection split replay. Retained L5
admission.patch/selected-profile.patch and replay scripts.
Next investigate material exact attention reuse/producer packing
and recurrent GDN costs, then wider/other models at relevant
actual fit; no repeat of marginal instruction scheduling screens.

## 9 Dec X2-07 — selected packed QK and parallel maximum

Recovered exact nine-file candidate from the 45f7933e handoff;
no reapplication on L5. Existing 13/13 gate and physical attention
screens reused unchanged. Release-built actual original2B R256
Long16386/context18432 witness passes: direct prefill10.422544s
(previous direct11.963995s), complete terminal logits, all state
domains and next decode exact to the accepted witness.
Matched warmed native ABBA, same original BF16/tokenizer/raw prompts,
C1, 24GiB, actual R256, one measured request/profile/arm, natural EOS:

| Actual input/output | TTFT control -> candidate | Effective tok/s |
|---|---:|---:|
|Micro32/8|43.170 -> 44.708ms|35.972 -> 36.253|
|Short122/43|67.225 -> 67.680ms|37.263 -> 37.338|
|Long16386/121|11.906744 -> 10.511556s|6.042 -> 6.491|

Long -11.72% TTFT, +7.44% effective tok/s; both candidate samples
beat both controls. All12 requests exact input and output token IDs,
text hash, usage and finish; zero request errors/refusals. Micro
TTFT +3.56% with near-identical latency/rate; Short +0.68%.
Long dispatches186503->187235, not a dispatch-count win.
Model required bytes8123382708->8143305652 (+19MiB transient Q/K);
root, resident weights, host upper and 4GiB context unchanged.
Actual11800MiB cold fallback R128, model8052825012B, matches
prior tight inventory, outputs and dispatches on all3 profiles;
Long14.765s single sample, not a new matched comparison.
All5 native serving processes exit0, retire to idle GPU; replay
overlay reversed exactly. Accepted packed4-key score and parallel
ordered maximum preserve original arithmetic and prepared views.
Prior vLLM5.443s remains historical (1.93x current Long TTFT).
Post-selection actual Long stage replay exact to the same complete
witness; direct10.434289s. Ten region event spans, linearly interpolated
over 64 full R256 calls (terminal2 excluded); same method on prior
profile: attention5.829281->4.436810s, compactFFN2.109081->2.132899,
GDN1.627142->1.647200, conv.868907->.882049, projection.750405->.697772,
remaining.490514->.478201; total11.675332->10.274930s. Estimate, not
exhaustive kernel busy time. Attention still largest (43.2%); non-attention
alone ~5.84s, so substantial FFN/GDN/conv gains also necessary.
Two run-local arithmetic scheduling variants screened on X2 against
selected packed QK/PV, original fold and rounding preserved. Existing
fault differential and 256-query1K/8K/16K complete output checks pass.
PV compiler-visible separate RN multiply/add: at1K1.2845->1.2685ms,
8K10.594->10.133,16K23.507->22.932; QK builtin fmaf:
1K1.3925->1.479,8K10.258->9.9725,16K23.331->22.924ms.
ABBA medians per screen (including packing, with event instrumentation);
not assembled model speed claims. Both small gains, not selected,
not discarded or marked incorrect. Reproducible source overlays and
scripts retained on L5 in tmp/zg-pv-schedule and tmp/zg-qk-schedule,
X2 corresponding fault.log and screen.log. No new runtime knobs or
permanent fixtures. Next prioritize material FFN/GDN/conv improvements
and algorithmic attention bandwidth/reuse, not marginal dispatch work.
Actual compact FFN substage replay on same Long/R256, split event spans
without per-op synchronization: direct10.526678s, exact full witness.
Integrated FFN2.148778s: activation1.156755 (53.8%), gate/up.666010,
down+widen.311807, pack.014205. Attention4.438168, GDN1.643430,
total10.281643s by same ten-region integration. The surprising
activation cost is the next substantial reusable target: determine
actual lookup/source rounding and generated scalar arithmetic costs;
screen exact native/vectorized packed SiLU*up and table path, preserve
sticky status and both BF16 rounding boundaries. Do not assume a faster
approximate multiply or change provider traversal. Existing FFN fault
differential, actual Long witness and matched serving are sufficient
qualification if promising. Run-local L5 tmp/zg-ffn-stages
profile.patch/replay.sh/witness.patch; X2 profile.log, no product change.
Run-local X2 tmp/zg-qk-vector/state.log, abba.log, tight.log and
per-request JSON; unchanged L5 gate.log. No new evidence pinning.

## 9 Dec X2-07 — historical interrupted packed QK checkpoint (recovered above)

Accepted runtime remains6ca3a65d, Long TTFT11.947s. Recovery
confirmed its deferred acquisition/portable-release/tooling phases
all pass; previous gate now13/13. Current nine-file L5 candidate
matches retained selected.patch; its assembled13/13 gate also
completed. X2 clean at accepted runtime, retired/idle. Actual
assembled candidate build/state/HTTP did not start (malformed tool
call before execution). No new model/performance selection.

Real accepted R256 Long profile (10 actual stream-event samples,
integral estimate): attention5.917250s, compact FFN2.110012,
GDN1.623026, conv.869312, other projection.724877, KV append.170495,
RMS.165013, other.110655, rotary.023001, embedding.019143; total
11.732786s. Instrumented direct11.899174s, prior full state/logits/
next decode exact. Profile spans are not exhaustive kernel busy time.

Packed Q/K one uint4/lane, original BF16 certification at pack,
shared ordered score arithmetic, 2/4/8-key alternatives, packed-only
gfx1151 DPP XOR tree. Parallel maximum partitions each original
stripe into consecutive segments; right-biased finite/masked score
ties and original Vec8/sum/SLEEF/probability/PV unchanged.
Existing physical differential and three 256-query operator
screens exact; 16K complete attention including packing
29.384->25.8575->22.9705ms (-21.8% successive isolated screens),
four-key selected candidate, wider variants retained. DPP alone
negligible for four keys. Final packed4 at1K1.1695ms,8K9.904ms.
Actual model scratch/admission, state and matched serving pending.
Two transient Q/K planes planned +19MiB at R256/context18432;
no additional persistent root. Fast max also affects native R128.
Preserve current candidate; do not reapply on dirty L5.
[Full handoff and exact recovery](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md#6-interrupted-packed-qk-and-parallel-maximum--immediate-recovery).

## C. Architecture, user direction and all pending scopes

The two full design/decision records from this interval are integral:
[physical parity attribution and architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md)
and [compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md).
The initial fill rejection is historical; user accepted its documented
latency/throughput tradeoff. The compounding review preserves every
reopened/superseded/deferred candidate and associated historical evidence.
Actual stage attribution changed after medium attention, compact state
and zero-suffix, so reprofile meaningful current costs. Do not rerun all
screens. Master §§6–8 gives immediate page-aware slice and all open lanes.

The complete owning current X2 queue excerpt follows from the live
model-execution TODO (as of runtime35c8d9d6). It preserves the actual
remaining X2-07 history and all X2-08–13/host/input/conditional rows.
Read the entire owning TODO for other original model/backend work.
This dated excerpt is historical continuity; edit the actual owning
queue, not this copy.

- [ ] X2-07 — Larger prefill regions128/256 rows and long prompts:
  Existing packed-prefill serial/packed oracle now exact for2B
  C32/C64 and27B C32, two32-row calls including nonzero prefix.
  Larger singleton region diagnostic implemented:128/256 rows,
  shared projection/conv/attention, ordered64-token GDN subchunks
  with one private intermediate recurrent plane, original final
  candidate/completion. Actual2B R128 whole-projection exact on
  aligned320 history and real122/1016/2042 prompt state+logits;
  five Micro/Short/Everyday/Standard/Long serving outputs exact,
  TTFT0.106→0.068/0.892→0.566/2.023→1.376/57.286→45.776s
  (single samples). R256 whole and27B R128/R256 whole change
  numerical state; keeping64-row projection/sibling/compact-FFN
  shapes restores aligned exactness and2B R256 real-prompt exactness.
  R128 whole wins2B direct prefill vs R256 projection64.
  Selected2B singleton R128: explicit source-owned region geometry
  and one actual cold HIP admission retained through preparation;
  require native qualified stock full-K/ordered products and actual
  immutable/root/workspace fit. Cold Resource/Unsupported refusal
  falls back64 before physical preparation. Original ordered64 GDN,
  one private intermediate plane, actual selected plan shared by
  tokenizer/model/scheduler; no runtime override. All65..128 terminal
  sizes exact; final actual real122/1016/2042 state/logit+decode
  digests exact. Matched ABBA context18432/24GiB: all36 exact;
  TTFT Short.106456→.067966,Everyday.892460→.564855,
  Standard2.022109→1.363496,Long50.977572→44.866675s.
  Micro unchanged; +26,890,240B device workspace, host/root unchanged.
  Actual9970MiB tight fallback64 matches original inventory/output
  and dispatches; C8 and0.8B remain64, all34 additional requests
  complete. All13 final workspace phases pass at f76bc980.
  Recovery: public prefill_rows was stale64 while actual prepared
  capacity and scheduler used128. Report actual plan capacity;
  source/serving gates pass, fresh12 Micro/Short requests exact
  against previous selected/fallback outputs and dispatches;
  health rows128/64 equal prepared rows, identical inventories,
  both retire. No math/selection change or new full13 run.
  27B context4096 host-refused, context2304 fits unchanged
  policy; exact R128 projection64 real122/1016/2042 prefill
  .859→.864/7.004→7.003/16.188→16.021s (essentially tied).
  Separate0.8B R128 whole diagnostic actual10 HTTP requests,
  only Micro exact; all three medium state/logit witnesses differ.
  Not fit refusals; retain0.8B/27B original64, pursue fast exact-order
  projection geometry. Remaining: wider outer prefill cohorts and
  actual long-context stage costs/scratch economics,128/256 exact
  projection alternatives. See baseline; no blanket reject.
  9 Dec new exact-reference screen: original stock-backed12 matrix
  geometries × aligned128/256 all have explicit exact alternatives
  against tiled stock64 (two activation sets); common R128 solution
  families cut isolated GEMM device time roughly in half. Actual
  R128 full-model 0.8B and27B real122/1016/2042 terminal logits,
  all committed state domains and subsequent decode match retained64.
  Direct prefill vs retained control:0.8B .075/.537/1.098→
  .075/.371/1.179s;27B .859/7.004/16.188→1.708/5.555/12.475s.
  Not warmed matched HTTP; no automatic selector. Additional
  required model bytes23,547,904/81,981,440; roots unchanged.
  Actual0.8B warmed single paired Micro/Short HTTP exact all
  four requests including token IDs: TTFT .024458→.024109/
  .062847→.044577s; effective tok/s51.53→56.40/44.67→48.01.
  First candidate live host-fit refusal retried at same capacity
  successfully. 27B initial live host-fit refusal (2GiB requested,
  154MiB available) superseded by successful same75GiB/context2304
  warmed pair at recovered ~15GiB host availability. All8 exact:
  TTFT Micro .356886→.356847, Short .805819→.850100,
  Everyday7.106742→5.405142, Standard16.232381→12.449209s.
  Medium -23.9/-23.3%, Short slower; single pair, not selection.
  User reconfirmed retain reusable primitives: original provider
  explicit reference64 aligned128 and shared Dense borrowed64
  tiling alternate retained in main, real launch counts shared
  by ordinary/sibling/compact FFN; no new model-specific wiring.
  Stock pair refuses explicit nonbatched solution. Both models'
  six real-state/logit/next-decode witnesses exact with retained
  lowering; full13 workspace gate passes. Automatic consumers
  unchanged; partial-region order/performance, wider
  cohorts, long stages and repeat matched serving open. Review
  actual host reservation/liveness economics in X2-11; not a
  physical VRAM fit failure. Rocprofv3 serving prelaunch SIGSEGV
  is a tooling blocker, not device performance. See
  [exact-reference screen](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md).
  9 Dec preservation audit (15 Nov–9 Dec:491 source-changing
  commits, focused recent180,145 retained experiment patches).
  Four additional reusable mechanics were absent: scratch-bounded
  packed GDN lane tiling (X2-06), stock-equivalent BF16 prefill
  solution (8 Dec), split residual/inverse two-pass RMS and
  standalone padded Q/K wave32 normalization (removed by
  f25b2233). Restored in the original shared components, not as
  model-specific candidates. Exact-reference aligned256 also
  retained under the already authenticated provider contract.
  Separate whole-stock vs ordered64 projection contracts;
  shared GDN arena/private roots; existing RMS tail and Q/K
  inverse arithmetic. Default consumers remain unchanged.
  Original2B C8 full-width8 vs tile2 vs tile2+stock-equivalent
  actual two32-row prefills and next decode: all-state/logit
  witnesses exact, actual tile2 and alternate GEMMs observed.
  Existing physical RMS and Q/K tests cover both recovered
  alternatives, original rounding/status and output extents.
  Historical CUDA kernel families, transport, WMMA and retained
  candidates are not duplicated. Unsafe/incorrect and
  superseded wiring stays removed. Symbol/diff census is not
  an exhaustive inventory of unrecorded experiments; older
  unavailable source remains as previously documented.
  9 Dec selected partial-region extension: all768 original
  0.8B/27B geometry/65..128 width cells exact against tiled64
  (two BF16 inputs). Explicit source projection-reference partition
  distinct from physical region; common cold-admitted Dense lowering.
  Six real122/1016/2042 state/logit/next-decode witnesses exact;
  direct prefill .0675/.311/.874s and .655/4.987/11.986s.
  Matched Micro/Short singleton ABBA all16 exact, eight retirements.
  Short TTFT45.686->33.924ms and806.738->551.939ms; effective
  tok/s59.732->60.366 and3.715->3.766. Additional model bytes
  23,547,904/81,981,440, roots unchanged. Select original
  0.8B/2B/27B R128 with existing cold R64 fallback. Actual
  8019MiB 0.8B fallback64 exact four requests and dispatches.
  Workspace gate complete13/13 on 01a3a05c: original11 green,
  resumed portable-release/tooling both passed.
  No new cohort or R256 model selection. Remaining X2-07:
  wider outer-region/cohort eligibility, actual long-context
  stage and scratch economics, profiler compatibility.
  9 Dec actual long-stage attribution: original2B R128,
  context18432, real16386 input. Existing device-event spans
  after submission: attention6 layers25.36/58.33/256.45/
  593.49ms at1K/2K/8K/16K frontier, vs all projections
  ~22ms and GDN~13ms. Long prefill44.489s. Target full attention
  before additional region widening. Shared grouped QK/PV:
  reuse K/V per KV head; in-place original softmax; four independent
  PV stripes with original remainder/fold; exact guarded fallback.
  No additional scratch/root/weight storage. Existing physical
  attention differential passes, isolated 128-query16K
  98.192->58.648ms exact, grouped PV alone96.592->83.352ms.
  Original fused route and independently reusable variants retained.
  Select grouped four-head sharing for rows>=16/frontier>=1024.
  Actual2B R128 Long16386 prefill30.044s exact state/logits/next
  decode. Matched serving ABBA Long TTFT44.710->30.274s,
  effective2.291->3.151tok/s, all12 exact and four retirements.
  Micro/Short original route, model bytes unchanged8052825012.
  All13 workspace phases pass. Prior01a3a05c gate completed via
  portable-release/tooling resume. No fresh vLLM comparison;
  historical5.380s Long remains far ahead. Next cross-query tile
  reuse and softmax/PV traffic; wider region/cohort after that.
  9 Dec cross-query reuse: independently parameterized shared QK/PV
  row tiles and packed BF16 probability layout. Existing scratch
  only; source accumulation/tree/exception path preserved.
  In-place packed overwrite race corrected with uniform tile
  read barrier. Existing differential exact. Synthetic128-query
  8/2 heads: 16K grouped QK1/PV1 58.933ms -> QK4 54.102,
  QK8 52.279, QK16 51.450ms. QK16/PV1 selected for
  capacity>=8192; cold prepare tile16 and original row remainder.
  PV2/4 and packed layout exact but not selected at16K;
  retained reusable variants. Actual2B Long16386 R128 direct
  prefill30.044->27.726s, complete state/logits/next decode
  exact, unchanged model bytes. Matched singleton ABBA all12 exact,
  four retirements, Long TTFT30.146->28.003s (-7.11%),
  effective3.162->3.351tok/s, Micro/Short unchanged route.
  All13 workspace phases pass after lint-only correction.
  Next: reduce repeated arithmetic certification and actual
  long-row softmax/PV cost before further outer-region/cohort
  widening. Historical vLLM5.380s; no fresh matched vLLM arm.
  9 Dec largest-stage native attention screen: selected previous
  QK16/PV1 at16K QK11.185, softmax8.926, PV30.903ms; target PV.
  Qualified IEEE mode: native exact four-stripe PV, original
  source BF16 certification at producer/load, native QK tree,
  shared SLEEF exp polynomial and ordered normalization. No new
  scratch/root, numerical contract or provider. Existing physical
  fault differential and isolated128-query screens exact. Native
  QK/PV51.258->30.444ms; native softmax30.351->24.377ms;
  4-key Q reuse24.324->21.596ms (QK7.597/softmax2.932/
  PV10.824ms). 1/2/4-key and multiple PV row/dimension variants
  retained; larger PV tiles lose vs simple64-dim. Selected route uses
  native4-key/16-query QK, native softmax, nativePV1-row/64-dim
  on existing8/2 long-capacity grouped eligibility. Actual
  Long16386 R128 direct27.726->15.582s, full state/logits/next
  decode exact. Matched native ABBA all12 exact, four retirements;
  Long TTFT27.921->15.489s (-44.53%), effective3.357->5.125tok/s,
  unchanged model bytes/dispatches; Micro/Short prior route.
  Reattribute real whole-model stages after this large change;
  focus largest remaining costs, not small tile/dispatch wins.
  Fresh optimized vLLM single arm: Micro38.548ms, Short53.055ms,
  Long5.443s (native2.85x TTFT), same prompt lengths/BF16/context/C1;
  differing warmup and numerical policies, outputs8/44/142 vs
  native8/43/121. All13 workspace gates pass.
  9 Dec next-stage revisit: X2 already occupied by unrelated
  GPU work (about14.3GB resident,100% busy; not an owned job).
  No physical profile, R256 or performance result from this turn;
  keep selected2132d7fe arithmetic unchanged. Actual fresh vLLM log
  admits8192 prefill tokens; native region128. Read the installed
  BBS TN Euclidean table: original2B512x2048 K/V selects cyclic
  SU32 through the reference128 region, linear SU0 at256. At512/
  1024 other large projections also switch. R256's old whole-model
  numerical failure is not a blanket wide-region loss. Prepared
  a run-local R256 reference64 candidate: existing staggered pair
  retains cyclic K/V independently of outer row count; explicit
  candidate stock solution for wider linear shapes, checked same
  cold admission and original recurrent64/state owners. Indices
  are hypotheses until actual source/operator comparison. Prepared
  independent compact-FFN prefill candidate reusing existing
  exclusive-edge primitive, no new workspace. Combined candidates
  pass L5 HIP CLI cargo check, temporary overlay reversed. Neither
  selected; no new production primitives or fixtures required.
  Resume when X2 is idle: run-local `tmp/zg-prefill-cost-revisit/
  replay.sh` from repo (invoke with bash, route `profile` first;
  samples10 actual regions using existing event/witness path).
  Then `projection` screens actual original2B BF16 matrix shapes
  at255/256/512/1024 against tiled64, and `wide256` compares real
  Long all-state/logits/next-decode. `compact-ffn` is independent;
  measure if residual projection/FFN cost warrants it. These
  overlays and scripts remain unselected ignored scratch, not
  new production knobs. Reassess largest absolute stages first.
  9 Dec X2 available; recovered replay completed. Actual sampled
  Long stage integral estimates attention7.935s, projection2.905,
  GDN1.665, FFN activation1.145, conv.882; prior exact state.
  Same original2B five stock-backed shapes,20 tested widths
  255/256/512/1024 cells exact with explicit provider solutions
  against tiled64. Whole Long state/logits/next decode exact
  R25613.821s, R51213.568s, R102417.833s (last two compact FFN).
  Retain explicit wider capability, don't select1024/512 for
  negligible/lost measured speed. Shared packed temporal V
  plane, one pack per complete attention, original widened roots
  and four ordered stripes/left fold. Existing fault differential
  exact. Whole128-query attention at16K21.367->15.279ms including
  packing; 1K .909->.794ms,8K7.490->6.289ms. Other row tiles/
  packed P retained. Candidate cold R256 original2B long-context
  singleton, priced packed plane, existing compact FFN for >128
  rows, R128 then R64 fallback. Assembled actual122/1016/2042/
  16386 prompt state/logit/next decode exact to prior references;
  Long direct11.964s vs15.582s. Model bytes+70,557,696
  (region51,683,328, packedV18,874,368). Matched native ABBA
  all12 exact, Long15.374->11.947s, effective5.151->6.030tok/s,
  dispatches230143->186503; Micro/Short unchanged within1%.
  Previous fresh vLLM5.443s, now2.19x Long TTFT; not rerun.
  Next reprofile remaining absolute stages; prioritize further
  shared attention and dense/GDN/FFN savings. No automatic
  R512/1024 selection. Actual11800MiB budget selects original
  R128, all three prompts exact output/dispatches and retirement.
  Workspace initially10/13; deferred acquisition, portable-release
  and tooling all passed on resume, accepted6ca3a65d now13/13.
  Projection screen all20 completed; immediate idle check exited1,
  later idle verified before next job.
  9 Dec interrupted packed-QK continuation (uncommitted L5):
  actual R256 Long stage integral estimates attention5.917s,
  compactFFN2.110, GDN1.623, conv.869, projection.725, remainder
  .489; direct11.899174s, prior full-state/logit/next-decode exact.
  Shared vector-packed Q/K, original two partials/XOR tree with
  packed gfx1151 DPP, parallel ordered-stripe maximum using
  existing shared tile; preserve existing widened/packedPV and
  2/4/8-key alternatives. Existing fault differential and exact
  256-query 1K/8K/16K screens pass. 16K whole29.384->25.8575->
  22.9705ms with packing, successive isolated screens only.
  Candidate L5 nine-file diff matches retained selected.patch;
  all13 assembled workspace phases passed. X2 clean/idle at
  6ca3a65d. Final candidate model build/state/HTTP never started:
  malformed tool call, not a runtime failure. Preserve uncommitted
  source and recovery patch. No new TTFT baseline or actual fit.
  Recovered and selected: assembled original2B Long16386 R256
  terminal logits, all state domains and next decode exact,
  direct10.422544s vs previous11.963995s. Matched warmed native
  ABBA context18432/24GiB/C1, all12 exact IDs/text/usage/finish;
  Micro43.170->44.708ms, Short67.225->67.680ms, Long11.906744
  ->10.511556s (-11.72%); effective Long6.042->6.491tok/s,
  both candidate samples faster than both controls. Dispatches
  186503->187235; real time win, not a dispatch-only change.
  Actual model bytes8123382708->8143305652 (+19MiB), roots,
  host/context unchanged. Actual11800MiB fallback R128
  model8052825012B and all3 outputs/dispatches exact to retained
  tight control; all5 processes clean retirement. Exact nine
  source bytes match recovery patch, full13 gate reused. Prior
  vLLM5.443s remains historical, ratio1.93x. Signed runtime
  3d783c0f; X2 synced by verified bundle. Actual Long profile
  direct10.434289s, exact full-state/logits/next-decode. Same
  ten-region interpolation over64 full calls (terminal2 excluded):
  attention5.829->4.437s, compactFFN2.109->2.133, GDN1.627->1.647,
  conv.869->.882, projection.750->.698, rest.491->.478;
  total11.675->10.275s. Attention still43.2%, nonattention5.838s.
  Compiler scheduling screens: separate RN mul/add packedPV
  and builtin fused packedQK; both existing physical fault
  differential and exact1K/8K/16K outputs pass. ABBA medians of
  whole256-query16K attention23.507->22.932ms (PV) and
  23.331->22.924ms (QK); small gains only, not selected, no
  actual-model comparison for these alternatives. Retain L5
  tmp/zg-pv-schedule and tmp/zg-qk-schedule screen.patch/replay.sh;
  X2 corresponding logs. No new production wiring/fixtures.
  Prioritize significant exact FFN/GDN/conv and attention data
  reuse improvements; do not repeat completed gates for unchanged
  runtime. Actual Long compact FFN split replay exact, direct
  10.526678s; integrated2.148778s: activation1.156755s (53.8%),
  gate/up.666010, down+widen.311807, input pack.014205.
  Attention4.438168, GDN1.643430, all stages10.281643.
  Next inspect real activation lookup/source mode and generated
  arithmetic; screen exact native/vectorized packed SiLU*up and
  table path using existing FFN differential, then real state
  and serving if substantial. Preserve both BF16 rounding
  boundaries, sticky faults and physical ownership. Diagnostic
  overlays in L5 tmp/zg-ffn-stages, X2 profile.log, no runtime
  selection. No marginal scheduling replays without a new reason.
  9 Dec selected device-initialized SiLU lookup and native packed FFN:
  actual host preflight mandatory16.394GB, limit17.180GB, already
  reserved2.547GB, immutable fit and FP environment true; optional
  host table declined by remaining-vs-complete-envelope guard.
  No relaxation of host accounting: generate shared exact SiLU
  table directly in original admitted immutable device view;
  256KiB, same layout, cold prepared kernel, original init fence,
  no new host staging. Native finite BF16 multiply uses existing
  IEEE mode; exceptional/portable paths and both BF16 roundings
  retained. Existing all65536 table words and compact FFN fault
  differential pass; 256-row6144 isolated direct705.819us,
  lookup40.492us, native lookup17.875us. Actual Long16386 full
  state/logits/next decode exact, direct10.513955->8.312588s.
  Matched R256 native ABBA: Micro44.543->39.139ms,
  Short67.747->52.632ms, Long10.479670->8.258171s (-21.20%),
  Long6.500->7.426tok/s (+14.25%), dispatches187235->182879.
  All12 exact IDs/text/usage/finish, no errors/refusals. Shared
  table also activates qualified cached/gated paths; combined
  result. Actual11800MiB R128 fallback all3 exact, Long12.656s
  single sample; model required +256KiB, host/roots/context
  unchanged. All5 serving processes retire; source/GPU gates
  pass. No new wider/other-model benchmark or fresh vLLM arm;
  historical5.443s ratio1.52x. Post-selection actual Long split
  profile exact, direct8.422469s, ten-region integrated estimate:
  attention4.463s (54.7%), GDN1.364, other projection.729,
  compact FFN1.048 (activation.040, gate/up.684, down.310,
  pack.014), conv.067, rest.494; total8.163s. Activation
  1.157->.040 and conv.881->.067, GDN1.643->1.364.
  Next target material attention data/producer reuse, GDN and
  projection/FFN actual costs; preserve source arithmetic and
  cold admission. Do not repeat marginal QK/PV scheduling trials
  without a new mechanism. Other model and cohort work stays open.
  9 Dec selected wave-uniform packed QK/PV and temporal probability
  reuse. Existing exact fault differential and 256-query1K/8K/16K
  screens pass. Certified exact BF16 FMA with V/P exponent bounds
  and separate RN fallback: 16K23.691->23.285ms whole, small
  gain; retain safe run-local implementation, no cert selector.
  In-place complete16-token stripe-major P (widened/packed BF16),
  original score pitch and read-before-permutation barrier; vector
  read aligned with packed V. Scalar wave coordinate reuse reduces
  address overhead. Combined widened temporal1-row/native4-key
  screen8K10.1925->8.5875ms,16K23.2305->20.978ms. Static four-head
  unroll marginal; packed temporal slower at16K, wider widened
  marginal. Preserve exact reusable variants, no extra prod knobs.
  Select shared wave-uniform coordinate and widened temporal P
  only on packed V complete16-token route; prepare both temporal
  and original fallback, no new scratch or dispatch. Original
  state, BF16 boundaries, QK tree, PV stripe/fold and faults
  unchanged. Actual Long16386 direct8.312588->7.481749s exact
  complete state/logits/next decode. Matched native ABBA C1/R256:
  Micro39.353->39.412ms, Short52.882->52.683ms, Long8.246578
  ->7.543426s (-8.53%), effective7.434->7.775tok/s (+4.60%).
  All12 exact IDs/text/usage/finish, zero refusals/errors, both
  candidate Long samples faster than both controls. Model memory
  and dispatches unchanged. Actual11800MiB R128 all3 exact
  outputs/dispatches and unchanged inventory; Long12.621s single
  sample, not a matched gain. All5 retire; source/GPU gates pass.
  Historical vLLM5.443s ratio1.386x, no fresh comparator. Reuse
  diagnostic overlays in tmp/zg-pv-certified, zg-pv-temporal,
  zg-attention-uniform and selected runtime replay in
  zg-attention-temporal-selected. Post-selection actual Long profile
  exact, direct7.533772s, ten-region integral estimate: attention
  3.782s (prior4.463, -15.24%, now51.0%), GDN1.353, FFN1.032,
  other projections.704, conv.066, rest.483; total7.420s.
  Next isolate GDN substage costs and material exact attention
  data/algorithm reuse; no repeat of marginal scheduling screens.
  Historical comparator gap2.100s; broader models/cohorts open.
  GDN substages measured on actual Long; selected shared in-place
  paired inverse apply (provider TRTRI unchanged) and qualified native
  softplus/negative-exp/Gram arithmetic. Exact physical screens,
  original2B full witness and ABBA; Long7.548425->7.230382s,
  micro39.087->37.522ms, short52.290->49.558ms. Long4626 fewer
  dispatches; same inventory and exact tight R128 fallback.
  Historical vLLM gap1.787s; remaining attribution and broader
  model/cohort qualification open. See current baseline; next
  profile selected stage costs and pursue material exact attention/
  producer reuse and remaining GDN/FFN, not marginal screens.
  Fresh benchmark checkpoint on unchanged `5c24b894`: 85 completed
  observations/924 requests; unique 45 native and 36 vLLM cells of 105,
  36 paired. 27B Short C16 deadline incomplete, not fit refusal. All
  owned providers retired; actual measurements and historical checks in
  [CURRENT_BASELINE](CURRENT_BASELINE.md). Full matrix remains
  open: 27B wide vLLM, native Short C16/32/64, 2B C64, medium/Long wide
  populations and 27B Long. User explicitly stopped broad matrix;
  use targeted experiments instead. Historical 2B C1 identity exact; C32
  exact inputs with output differences. No full consistency or parity claim.
  9 Dec priority reset: [physical attribution and architecture](ROCM_PARITY_ARCHITECTURE_2026-12-09.md). First extend
  measured exact packed attention to 1K/2K and R128, price actual
  geometry, eliminate historical KV repacking/append copies. Separate
  independent GDN chunk preparation from exact recurrent carry;
  wide vocabulary producer-local reduction and graph replay. No
  silent numerical contract changes.
  [Packed attention handoff](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md).
  Continue shared projections/attention and exact-order variants
  before changing recurrence/reduction semantics.
  Target 27B TTFT and singleton bandwidth plus small-model C1/C8.
  X2-06 actual27B C64 Micro dispatch cut77.1% via smaller GDN
  lanes did not improve TTFT/throughput; larger prefill shapes did
  not fit that tile path. Investigate peak mandatory activation and
  projection scratch, actual provider-stage timing and preserved
  optional immutable stock-BBS padding under real fit, rather than
  repeating launch-count-only optimization.
  Realistic2B C1 initial smoke shows 16K TTFT52.702 vs optimized
  vLLM5.380s;1K0.898 vs0.167s,2K2.062 vs0.396s. Use the new
  real-text profiles for meaningful long-prefill checkpoints.
  Revisit retained two-activation-tile/stock geometry screens only
  with narrower shape/regime selection or changed stage economics.
  X2-04: actual128 single-panel factor supported; >128 factor is
  a layout/implementation boundary, not workspace rejection.
  Direct256/768 batches exact at256MiB; query direct512/3072
  needs960MiB, unexecuted. Keep64-token exact subchunks first.
  9 Dec user correction: small repeatable net-positive, low-cost
  changes are valuable and compound. No arbitrary minimum speedup
  or universal no-harm rule across different regimes. Reopen scoped
  candidates in [compounding review](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)
  before/alongside larger architecture work, not a separate full matrix:
  QK/PV compiler-visible exact scheduling, narrow two-activation-tile
  singleton, retained gate/up fusion and paired placement, surviving
  decode head-prep, bounded exp/two-pass RMS on actual residual work.
  Reuse existing physical tests; validate coherent batch once, not
  per-helper. Retain true losses and correct actual numerical faults.
  First compound recovery: packed QK/PV compiler-visible exact
  schedules, narrow singleton two-activation-tile partial regions,
  adjacent compact placement in existing aligned disjoint arena.
  Actual7 state/logit/next decode witnesses exact;36 singleton
  ABBA requests exact. 2B Long7.347->7.027s (-4.36%), commands
  178253->177101;0.8B dispatches -3.5..3.7%, rate near-flat.
  Wide40 waves/704 complete,339/352 B matched observable histories
  exact,13 unmatched; Micro fully aligned in both arms.
  Tight full-R128 reuse lost; partial-only still slowed Short.
  Restrict Stock reuse to prepared region>128 and Reference64
  to original partial<=64, leaving other recovered paths unchanged.
  Old fused gate/up, two-pass RMS and bounded portable Gram all
  exact but now substantially slower than current native operator;
  keep primitives, don't restore superseded consumers. See baseline.
  Second compound recovery: once-per-invocation rotary trig across
  attention layers, dedicated existing scratch extent (small increase
  explicitly admitted). Seven actual cross-binary small-model
  witnesses and ragged2B C2/4/8,0.8B C32 exact. Native stock-order
  27B M48/1024 K5120 N1..64 exact128 cells; widen selected native
  pair rather than pointer-array stock. Actual27B C16 full/compact
  ragged oracle passes. Actual native ABBA27B C32 +0.94% pooled
  rate, TTFT +10.9ms;2B C8 -1.79% rate,+4.69ms TTFT.
  All160 exact outputs and all8 clean retirements. Retain small
  trade-off for simpler reuse; no universal speedup claim.
  Large27B stock FFN pair has isolated6%
  signal; revisit with native wider cyclic projection work and
  actual guard economics. Small stock pairs superseded;0.8B FFN
  pair slower. CUDA screens separate. Resume main medium attention/
  producer reuse and architecture plan; no broad matrix restart.
  Medium native attention recovered for measured8Q/2KV: actual
  frontier64+ and rows32+, packed scratch independent of region
  and optional within remaining real budget; original widened
  fallback. No new kernel. Existing fault/operator screen exact;
  seven actual full-state witnesses,40 singleton ABBA exact.
  2B Everyday.329813->.223620s/Standard.518762->.455310;
  0.8B Long10.870327->7.188441s (+18.4% rate).
  0.8B scratch+36.5MiB,2B R256 unchanged; tight R128 partial
  capacity12000 fits. Final long widened tile retains old16-row
  reuse; actual tight Long10.497s and all tight outputs exact.
  C8 Short ABBA32 requests exact,148.39->148.85tok/s near-flat.
  Source/GPU checks pass. See baseline.
  27B 24Q/4KV generalized via same static grouped QK/PV templates,
  optional scratch, exact existing differential and all ten
  physical operator geometries. Original27B R128/context2560/75GiB
  three full-state/logits/next-decode witnesses exact; actual native
  A/B all8 requests exact. Everyday4.124->3.326s, Standard
  10.166->6.846s (-32.7%), effective rate +5.4%, scratch+11.5MiB.
  Micro flat; source/GPU gates pass. No fresh wide/Long fit claim.
  Canonical compact BF16 KV selected: existing typed
  physical state, shared singleton/member append (certify source,
  pack new, retain original +0 tail), direct compact K/V loads,
  optional query-only packing. No extra cache; logical state and
  private publication/retirement unchanged. Remove redundant
  production scratch selector, retain reusable widened/packed
  primitives. Ten original full state/logits/next-decode witnesses
  exact, ragged2B C2/4/8 and0.8B C32 pass. Actual admitted model
  -900MiB each small model at context18432,27B -650MiB at2560;
  existing root reserve -864/-640MiB respectively, host upper lower.
  Existing physical attention differential and seven screens exact,
  direct path near-flat or better except modest2K operator loss.
  Source/GPU gates pass after final selector cleanup. Native
  2B ABBA16 and0.8B A/B8 exact;2B Long6.964->6.798s,
  effective8.073->8.456tok/s,0.8B Long7.165->6.595s,
  10.694->11.502tok/s (single pair). 27B direct full state
  exact but Short negative single sample, medium near-flat;
  no new27B service gain claim. All owned tests/servers retire.
  Reused-root zero suffix: retain physical known-zero bound on
  retired whole pooled backing, consume on original exclusive
  write, renew only after validated completion. Compact singleton/
  member append covers actual frontier plus previous dirty tail;
  fresh/unknown full write, physical +0 and private ownership
  retained. Seven small-model state witnesses and existing ragged
  oracles pass. Native2B ABBA16 and0.8B A/B8 exact;2B Short
  +6.76%, Everyday+8.28% effective rate,0.8B +9.44/+11.54%
  single pairs. Same dispatch counts and admitted bytes. Source/GPU
  checks pass. Final Long->Short reuse exact and all3 original27B
  state witnesses exact. Actual C8/context18432 ABBA all64 exact:
  Micro184.702->222.637tok/s (+20.5%), Short127.441->151.152
  (+18.6%), p95 Short541.092->496.504ms; same widths/dispatches.
  All owned GPU work retired. Active prefix copies remain; existing CUDA page
  gather/scatter bridge not a direct HIP performance path.
  Next direct compact page-aware append/attention using existing
  immutable page ownership and partial-page COW, no duplicate
  canonical cache or capacity-wide staging. Then exact tiled
  attention, independent GDN and shape-stable scheduling.



- [ ] X2-08 — Compact greedy HIP graph replay, reuse prepared/capture
  ownership primitives, actual capture/provider/stream legality,
  stable controls and original graph completion/fencing. Compare
  real host dispatch and graph children, not launch count alone.
- [ ] X2-09 — Trace mixed-arrival scheduling, split-wave eligibility
  Follow-up user accepts tested bounded idle-ingress fill trade-off.
  ABBA112 waves/2488 requests; 2B C32 Micro pooled +9.2%, 0.8B
  C16 +11.1%, C32 +14.9%, C64 +2.2%; wide-server singleton
  +3.70/+2.77ms TTFT, sequential route unaffected. 0.8B Short C8
  loss5.2% with output variation. Reanalysis1201 matching observable
  frontier/width histories exact all IDs/hashes/usage/finish,43 new
  histories not compared; pre-existing A shape variation independent.
  Additional 27B actual86GiB/context512/active64 A/B Micro C1/8/64
  all146 exact, unchanged dispatch/widths, both retire; smoke, no
  new speed claim. Restored exact measured source, all13 workspace
  phases passed. Keep arbitrary-width/mixed-phase/refill and
  shape-invariant numerics open.
  Fresh actual C32/C64 fragmented 28/32 groups vs8; aligned C32
  still slower in device trace. Historical initial-fill rejection
  superseded by the follow-up user decision above. Localize
  first arithmetic divergence across shape/frontier, then arbitrary
  real-width tile masks and work-conserving token/time-budget refill.
  See linked architecture plan; no additional wait on live decode.
  and post-commit output waiting. Corrected2B C32 Micro ABBA
  actually commits four full C32 steps per run plus smaller widths;
  measure initial fill and refill, not offered concurrency alone.
  Revisit shared eager delivery if
  current HIP trace confirms the boundary; CUDA-specific old trial
  remains incomplete (compiler exhaustion fixed after the trial).
  X2-03: offered6 active3 max2 yields53.811tok/s vs active2 max2
  70.210tok/s (same2B SDK workload); actual singleton survivors,
  not B3. Investigate pair-fill/refill fairness before more complex
  width-specific kernels.
- [ ] X2-10 — Genuine independently admitted transfer buffers/pages
  and copy/consumer streams; larger authenticated16/32/64MiB pages
  for actual memory-constrained workloads, reuse retirement ring.
  X2 can exercise a constrained *admitted* envelope on cached models.
  Do not force streaming into a fully resident serving default or
  revive the measured-losing one-page same-stream ring.
- [ ] X2-11 — Context/output eligibility and liveness pricing:
  current32K/512 caps are software policy. Host-only exact fit,
  small-model64K/128K where source positional/state contracts allow,
  then27B/large cohorts where they fit. Bounded retained observations
  and backpressure for longer generation; avoid unreachable duplicate
  root/phase reservations. Long-context numerical oracle distinct
  from admitted execution. Defer only the specific non-fitting cells.
- [ ] X2-12 — Retained authentic row merge, narrow prefill/attention/GDN
  and other useful dormant primitives on changed shapes/layouts.
  Review old neutral/inconclusive/negative results in audit §4.
  Test only on a meaningful new hypothesis; fix real arithmetic
  differences (including cyclic relocation) before selection.
- [ ] X2-13 — Source-trained MTP and target-authoritative speculation
  where already approved cached source provides the trained tensors;
  verify target/rollback/grammar/state/quality before speed claims.
  No new source acquisition or broad model-family detour. If required
  inputs are absent, use the separate input-deferred row below.

**Deferred — after X2-local work, resume when the named condition holds**

- [ ] Host-01 — NVIDIA-specific eager-delivery reproduction, compact
  CUDA graph replay, larger prefill/cohorts, streaming pages and
  meaningful dormant CUDA primitive retries. Resume on an approved
  compatible NVIDIA execution host with enough actual capacity for
  the cell. Existing RTX3060-class small-model evidence remains valid;
  use a suitable existing execution host when permitted, not a new
  hardware purchase by default. Unequal-frontier CUDA prefill requires
  fixing real per-lane state/position mismatch before timing.
- [ ] Host-02 — Fully resident27B CUDA and larger-model/long-context/
  high-cohort cells which fail *actual* X2 fit. Resume when an approved
  host has enough allocatable device/host memory and compatible runtime
  for weights, state, scratch and context including headroom. Derive
  required capacity from the exact live plan, not a guessed VRAM SKU.
  Do not defer fit-capable X2 cells or treat higher logical caps as
  evidence of hardware insufficiency. Remaining high RTC/IO worker
  counts blocked by real X2 RAM/core availability belong here too.
- [ ] Host-03 — Cross-architecture AMD, NVIDIA and Vulkan performance
  qualification not represented by X2 gfx1151; discrete transfer
  bandwidth/overlap, different occupancy/driver behavior, multi-GPU
  and separate-memory transport where relevant. Resume on a suitable
  permitted physical target; X2 RADV can exercise its own Vulkan
  scope later in the established backend order, not substitute for
  another target. Desktop/other platform parity stays in owning plan.
- [ ] Inputs-01 — Separately input/contract-blocked: independent27B CUDA
  numerical oracle, missing populated-context/reference artifacts,
  other model/MTP inputs or provider versions as applicable. Resume
  when approved exact source/reference or a qualified successor is
  available. A more capable host alone is not a fix; don't silently
  substitute source, skip quality, or acquire new weights.
- [ ] Conditional-01 — Historically completed measured losers/neutral
  selectors (including one-page runahead, broad two-tile prefill,
  alternate stock solution, occupancy-limited fusion and historical
  CUDA variants) remain revisitable on materially new geometry,
  consumer, provider or implementation. Audit §4 is the complete
  preserved scope, not a mandate to rerun identical losing tests.
  Already superseded infrastructure/refusal cases remain historical;
  reopen only if the current path reproduces them.

Use live fit and fresh observations at every execution boundary, not
this dated inventory as authorization. Existing 27B TTFT/decode and
Linux ROCm→CUDA→Vulkan roadmap remain; do not promote new capabilities
from estimates or postpone real X2 work while a future host is absent.

## D. Surviving specification/history inventory and owning plans

Read the complete owning TODO and linked specification before editing its
lane. The original complete inventory/concordance is in the earlier
[history §F](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md#f-complete-preserved-documentspecification-inventory);
the main handoff §8.2 maps each independent product lane and scope.
The list below is the actual tracked .agents/docs, .agents/plans,
.agents/prior-art and .agents/research file set at the runtime checkpoint.
It includes archives, original prior-art/research and historical recovery
prompts; old candidate overlays are never current reapply instructions.
This is a navigation inventory for the requested beginning-to-current
handoff, not a hash pinning requirement. Original public docs and usage
examples are additionally linked by the previous companion §F.

### .agents/docs

- [docs/ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md](ACCELERATOR_EXECUTION_FAMILIES_AND_BACKEND_CONTRACT.md)
- [docs/ASYNC_RESOURCE_COMMAND_IR.md](ASYNC_RESOURCE_COMMAND_IR.md)
- [docs/COMPOSITION_AND_EXTENSION_CONTRACTS.md](COMPOSITION_AND_EXTENSION_CONTRACTS.md)
- [docs/COST_MODEL_AND_AUTOTUNING.md](COST_MODEL_AND_AUTOTUNING.md)
- [docs/CURRENT_BASELINE.md](CURRENT_BASELINE.md)
- [docs/CURRENT_HANDOFF.md](CURRENT_HANDOFF.md)
- [docs/DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md](DERIVED_QUANTIZATION_CONTRACT_2026-10-15.md)
- [docs/DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md](DESKTOP_PORTABILITY_HISTORY_AND_OPEN_WORK_2026-12-03.md)
- [docs/DEVICE_KERNEL_AND_CODEGEN.md](DEVICE_KERNEL_AND_CODEGEN.md)
- [docs/DISTRIBUTED_PARALLELISM.md](DISTRIBUTED_PARALLELISM.md)
- [docs/DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md](DISTRIBUTED_PLACEMENT_AND_NETWORK_EXECUTION_CONTRACT.md)
- [docs/ENGINE_CORE_EXECUTION_AND_PROTOCOL.md](ENGINE_CORE_EXECUTION_AND_PROTOCOL.md)
- [docs/EXAMPLE_EXECUTION_TRACES.md](EXAMPLE_EXECUTION_TRACES.md)
- [docs/EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md](EXTREME_HYBRID_MODELS_AND_SPECULATIVE_DRAFTER_SEMANTICS_2026-10-15.md)
- [docs/FORMATS_QUANTIZATION_AND_LOADING.md](FORMATS_QUANTIZATION_AND_LOADING.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-14.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-15.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-18.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-20.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-21.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-22.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-23.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-24_FOUNDATIONS.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_FOUNDATIONS.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-25_PHASE1_EXIT.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX9B_EXIT.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-26_UX_PM1.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA4B.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-27_OA7D.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md](../archive/2026-q4/notes/FULL_COMPREHENSIVE_HANDOFF_2026-11-28_UX11D_RECOVERY.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-29_PROGRAMMABLE_STACK.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md](FULL_COMPREHENSIVE_HANDOFF_2026-11-30_NATIVE_TRANSFERS_RECOVERY.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-03_DESKTOP_PORTABILITY_AND_RELEASE.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-06_CACHED_DECODE.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-07_STAGGERED_KV.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_PROVIDER_WORKSPACE.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-08_RESIDENT_UPLOAD.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_ADMITTED_PREFILL.md)
- [docs/FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-09_PACKED_ATTENTION.md)
- [docs/GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md](GFX1151_ROCM_KERNEL_COST_AND_UNIFIED_MEMORY_SAFETY_CONTRACT_2026-10-15.md)
- [docs/HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md](HETEROGENEOUS_PREFILL_AND_RETAINED_REPLAY_CONTRACT_2026-10-15.md)
- [docs/INVARIANTS_AND_FAILURE_SEMANTICS.md](INVARIANTS_AND_FAILURE_SEMANTICS.md)
- [docs/JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md](JOINT_CONCURRENT_SERVING_OPTIMIZATION_AND_GOODPUT_CONTRACT_2026-10-15.md)
- [docs/LINUX_DEV_NODE_SELECTORS_2026-10-25.md](LINUX_DEV_NODE_SELECTORS_2026-10-25.md)
- [docs/MEMORY_RESIDENCY_AND_IO.md](MEMORY_RESIDENCY_AND_IO.md)
- [docs/MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md](MINIMAL_EXECUTION_SPINE_AND_PROTOCOL_V4.md)
- [docs/MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md](MODEL_ROUTING_RESIDENCY_AND_MULTI_MODEL_SERVING_CONTRACT.md)
- [docs/MODEL_SEMANTICS_AND_COMPATIBILITY.md](MODEL_SEMANTICS_AND_COMPATIBILITY.md)
- [docs/MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md](MODULAR_AI_SYSTEMS_REFERENCE_ARCHITECTURE.md)
- [docs/NEXT_AGENT_2026-11-26_UX9C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX9C.md)
- [docs/NEXT_AGENT_2026-11-26_UX_P4B.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-26_UX_P4B.md)
- [docs/NEXT_AGENT_2026-11-27_OA4C.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA4C.md)
- [docs/NEXT_AGENT_2026-11-27_OA7E.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-27_OA7E.md)
- [docs/NEXT_AGENT_2026-11-28_UX11D.md](../archive/2026-q4/notes/NEXT_AGENT_2026-11-28_UX11D.md)
- [docs/NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md](NEXT_AGENT_2026-11-29_PROGRAMMABLE_STACK.md)
- [docs/NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md](NEXT_AGENT_2026-11-30_NATIVE_CONTINUATION.md)
- [docs/NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md](NEXT_AGENT_2026-12-03_DESKTOP_PORTABILITY.md)
- [docs/NEXT_AGENT_2026-12-06_CACHED_DECODE.md](NEXT_AGENT_2026-12-06_CACHED_DECODE.md)
- [docs/NEXT_AGENT_2026-12-07_STAGGERED_KV.md](NEXT_AGENT_2026-12-07_STAGGERED_KV.md)
- [docs/NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md](NEXT_AGENT_2026-12-08_PREFILL_AND_SUBMISSION.md)
- [docs/NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md](NEXT_AGENT_2026-12-08_PROVIDER_WORKSPACE.md)
- [docs/NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md](NEXT_AGENT_2026-12-08_RESIDENT_UPLOAD.md)
- [docs/NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md](NEXT_AGENT_2026-12-09_ADMITTED_PREFILL.md)
- [docs/NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md](NEXT_AGENT_2026-12-09_PACKED_ATTENTION.md)
- [docs/NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md](NPU_GPU_COOPERATIVE_EXECUTION_AND_TASK_PIPELINES.md)
- [docs/NUMERICS_QUALITY_AND_BENCHMARKS.md](NUMERICS_QUALITY_AND_BENCHMARKS.md)
- [docs/OPERATOR_AND_FUSION_CATALOG.md](OPERATOR_AND_FUSION_CATALOG.md)
- [docs/ORIGINAL_DECISION_REGISTER_2026-10-17.md](ORIGINAL_DECISION_REGISTER_2026-10-17.md)
- [docs/PACKED_QK_CANDIDATE_2026-12-09.patch](../plans/model-execution/evidence/PACKED_QK_CANDIDATE_2026-12-09.patch)
- [docs/PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md](PERFORMANCE_COMPOUNDING_REVIEW_2026-12-09.md)
- [docs/PERFORMANCE_HYPOTHESES_AND_RISKS.md](PERFORMANCE_HYPOTHESES_AND_RISKS.md)
- [docs/PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md](PERFORMANCE_LIMITS_AND_UNTESTED_OPPORTUNITIES_2026-12-08.md)
- [docs/PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md](PRODUCT_MODEL_PIPELINE_AND_EXTENSIONS.md)
- [docs/PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md](PROGRAMMABLE_STACK_HISTORY_AND_OPEN_WORK_2026-11-30.md)
- [docs/REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md](REALTIME_MULTIMODAL_SERVING_AND_QOS_V5_1_2026-10-15.md)
- [docs/REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md](REMOTE_PEER_TRANSPORT_AND_STATE_HANDOFF_PROTOCOL.md)
- [docs/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch](../plans/model-execution/evidence/RESIDENT_UPLOAD_CANDIDATE_2026-12-08.patch)
- [docs/ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_COLD_LOAD_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [docs/ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md](ROCM_EXACT_REFERENCE_PREFILL_SCREEN_2026-12-09.md)
- [docs/ROCM_PARITY_ARCHITECTURE_2026-12-09.md](ROCM_PARITY_ARCHITECTURE_2026-12-09.md)
- [docs/ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_PERFORMANCE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [docs/ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md](ROCM_PREFILL_HISTORY_AND_OPEN_WORK_2026-12-09.md)
- [docs/ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md](ROCM_WEIGHT_PROJECTION_HISTORY_AND_OPEN_WORK_2026-12-07.md)
- [docs/ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md](ROCM_WORKSPACE_HISTORY_AND_OPEN_WORK_2026-12-08.md)
- [docs/RUNTIME_SERVING_AND_UX.md](RUNTIME_SERVING_AND_UX.md)
- [docs/RUST_WORKSPACE_AND_ENGINEERING.md](RUST_WORKSPACE_AND_ENGINEERING.md)
- [docs/SCHEDULER_BATCHING_AND_SPECULATION.md](SCHEDULER_BATCHING_AND_SPECULATION.md)
- [docs/SECURITY_AND_RELIABILITY.md](SECURITY_AND_RELIABILITY.md)
- [docs/SEMANTIC_IR_AND_COMPILER.md](SEMANTIC_IR_AND_COMPILER.md)
- [docs/STATE_CACHE_AND_TRANSACTIONS.md](STATE_CACHE_AND_TRANSACTIONS.md)
- [docs/TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md](TASK_PROGRAM_AND_COMPILER_REFINEMENT_V4.md)
- [docs/TERMINOLOGY.md](TERMINOLOGY.md)
- [docs/UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md](UNIFIED_MULTIMODAL_EXECUTION_CONTRACT_V5_2026-10-14.md)
- [docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md](UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md)
- [docs/UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md](UNIVERSAL_MULTIMODAL_EXECUTION_ARCHITECTURE_V5_1_2026-10-15.md)
- [docs/VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md](VERIFIED_MODEL_ASSEMBLIES_AND_SPECIALIZATION_V5_1_2026-10-15.md)
- [docs/VISION_SCOPE_AND_PRINCIPLES.md](VISION_SCOPE_AND_PRINCIPLES.md)
- [docs/ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md](ZERO_CONFIG_CLI_CONFIG_AND_OPENAI_API_CONTRACT.md)

### .agents/plans

- [plans/CURRENT_STATUS_AND_TRACKING.md](../plans/CURRENT_STATUS_AND_TRACKING.md)
- [plans/EXPERIMENT_PROGRAM.md](../plans/EXPERIMENT_PROGRAM.md)
- [plans/FULL_IMPLEMENTATION_PLAN.md](../plans/FULL_IMPLEMENTATION_PLAN.md)
- [plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md](../plans/IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md)
- [plans/IMPLEMENTATION_ROADMAP.md](../plans/IMPLEMENTATION_ROADMAP.md)
- [plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md](../plans/INTEGRATED_PHASE_0_AND_DELIVERY_GATES.md)
- [plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md](../plans/MODEL_ACQUISITION_IMPLEMENTATION_SPEC.md)
- [plans/README.md](../plans/README.md)
- [plans/RELEASE_ACCEPTANCE_GATES.md](../plans/RELEASE_ACCEPTANCE_GATES.md)
- [plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md](../plans/REQUIREMENTS_AND_TEST_TRACEABILITY.md)
- [plans/TODO.md](../plans/TODO.md)
- [plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md](../plans/ZEROGRAVITY_MASTER_PLAN_2026-10-10.md)
- [plans/cli-device-routing/README.md](../plans/cli-device-routing/README.md)
- [plans/cli-device-routing/TODO.md](../plans/cli-device-routing/TODO.md)
- [plans/cli-ux/LIVE_MODEL_PERFORMANCE.md](../plans/cli-ux/LIVE_MODEL_PERFORMANCE.md)
- [plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md](../plans/cli-ux/NEXT_ITERATION_CLI_UX_AND_MODEL_LIFECYCLE.md)
- [plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md](../plans/cli-ux/TUI_POLISH_AND_MOUSE_INTERACTION.md)
- [plans/cpu-gpu-optimization/BACKEND_PARITY.md](../plans/cpu-gpu-optimization/BACKEND_PARITY.md)
- [plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md](../plans/cpu-gpu-optimization/BENCHMARK_CONTAINER_TERMINATION.md)
- [plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md](../plans/cpu-gpu-optimization/NEXT_ITERATION_BACKEND_PARITY_AND_EXECUTION_PERFORMANCE.md)
- [plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md](../plans/cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md)
- [plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md](../plans/cpu-gpu-optimization/SHORT_HF_RESULTS.md)
- [plans/cpu-gpu-optimization/TODO.md](../plans/cpu-gpu-optimization/TODO.md)
- [plans/distributed-execution/TODO.md](../plans/distributed-execution/TODO.md)
- [plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md](../plans/fabric-vnext-transition/ARCHITECTURE_AND_CRATE_CONTRACTS.md)
- [plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md](../plans/fabric-vnext-transition/CURRENT_SOURCE_RECONCILIATION.md)
- [plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md](../plans/fabric-vnext-transition/DECISIONS_RISKS_AND_ACCEPTANCE.md)
- [plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md](../plans/fabric-vnext-transition/FEATURE_PARITY_MATRIX.md)
- [plans/fabric-vnext-transition/HANDOFF.md](../plans/fabric-vnext-transition/HANDOFF.md)
- [plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md](../plans/fabric-vnext-transition/PHASED_IMPLEMENTATION.md)
- [plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md](../plans/fabric-vnext-transition/QUALIFICATION_AND_COMMIT_POLICY.md)
- [plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md](../plans/fabric-vnext-transition/QUANTIZATION_AND_NUMERICS.md)
- [plans/fabric-vnext-transition/README.md](../plans/fabric-vnext-transition/README.md)
- [plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md](../plans/fabric-vnext-transition/ROADMAP_AFTER_TRANSITION.md)
- [plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md](../plans/fabric-vnext-transition/STRUCTURAL_SKELETON.md)
- [plans/fabric-vnext-transition/TODO.md](../plans/fabric-vnext-transition/TODO.md)
- [plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md](../plans/fabric-vnext/DECISIONS_AND_OPEN_QUESTIONS.md)
- [plans/fabric-vnext/HANDOFF.md](../plans/fabric-vnext/HANDOFF.md)
- [plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md](../plans/fabric-vnext/IMPLEMENTATION_AND_ACCEPTANCE.md)
- [plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md](../plans/fabric-vnext/PRIOR_ART_AND_REVALIDATION.md)
- [plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md](../plans/fabric-vnext/PUBLIC_LIB_AND_SERVING.md)
- [plans/fabric-vnext/README.md](../plans/fabric-vnext/README.md)
- [plans/fabric-vnext/TODO.md](../plans/fabric-vnext/TODO.md)
- [plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md](../plans/memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
- [plans/memory-and-streaming/README.md](../plans/memory-and-streaming/README.md)
- [plans/memory-and-streaming/TODO.md](../plans/memory-and-streaming/TODO.md)
- [plans/model-acquisition/README.md](../plans/model-acquisition/README.md)
- [plans/model-acquisition/TODO.md](../plans/model-acquisition/TODO.md)
- [plans/model-execution/README.md](../plans/model-execution/README.md)
- [plans/model-execution/TODO.md](../plans/model-execution/TODO.md)
- [plans/model-execution/archive/populated-hip-serving/TODO.md](../archive/2026-q4/plans/populated-hip-serving/TODO.md)
- [plans/multimodal/TODO.md](../plans/multimodal/TODO.md)
- [plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md](../plans/numerics-and-context/CORRECTNESS_FIRST_VLLM_PLAN_2026-10-20.md)
- [plans/numerics-and-context/CORRECTNESS_POLICY.md](../plans/numerics-and-context/CORRECTNESS_POLICY.md)
- [plans/numerics-and-context/TODO.md](../plans/numerics-and-context/TODO.md)
- [plans/pipeline-composition/FORMATS.md](../plans/pipeline-composition/FORMATS.md)
- [plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md](../plans/pipeline-composition/PROFILE_POLICY_AND_COMPONENT_REUSE.md)
- [plans/pipeline-composition/README.md](../plans/pipeline-composition/README.md)
- [plans/pipeline-composition/REGIONS_AND_PROFILES.md](../plans/pipeline-composition/REGIONS_AND_PROFILES.md)
- [plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md](../plans/pipeline-composition/SHARED_EXECUTION_ARCHITECTURE.md)
- [plans/pipeline-composition/STRUCTURE_AND_NAMING.md](../plans/pipeline-composition/STRUCTURE_AND_NAMING.md)
- [plans/pipeline-composition/TODO.md](../plans/pipeline-composition/TODO.md)
- [plans/platform-and-release/TODO.md](../plans/platform-and-release/TODO.md)
- [plans/programmable-service/API_AND_PROTOCOLS.md](../plans/programmable-service/API_AND_PROTOCOLS.md)
- [plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md](../plans/programmable-service/COMPOSITION_AND_ADAPTIVE_EXECUTION.md)
- [plans/programmable-service/IMPLEMENTATION_PHASES.md](../plans/programmable-service/IMPLEMENTATION_PHASES.md)
- [plans/programmable-service/README.md](../plans/programmable-service/README.md)
- [plans/programmable-service/README_PROPOSAL.md](../plans/programmable-service/README_PROPOSAL.md)
- [plans/programmable-service/TODO.md](../plans/programmable-service/TODO.md)
- [plans/qwen-parity/API_ROUTE_FRONTIER.csv](../plans/qwen-parity/API_ROUTE_FRONTIER.csv)
- [plans/qwen-parity/CLI_OPTION_FRONTIER.csv](../plans/qwen-parity/CLI_OPTION_FRONTIER.csv)
- [plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md](../plans/serving-and-speculation/BATCHING_AND_PAGED_STATE.md)
- [plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md](../plans/serving-and-speculation/BENCHMARK_CAMPAIGN_2026-10-27.md)
- [plans/serving-and-speculation/FUSED_GPU_BATCHING.md](../plans/serving-and-speculation/FUSED_GPU_BATCHING.md)
- [plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md](../plans/serving-and-speculation/NEXT_ITERATION_OPENAI_COMPATIBLE_SERVING.md)
- [plans/serving-and-speculation/README.md](../plans/serving-and-speculation/README.md)
- [plans/serving-and-speculation/TODO.md](../plans/serving-and-speculation/TODO.md)

### .agents/prior-art

- [prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md](prior-art/ACCELERATOR_PRIOR_ART_AND_PLATFORM_RESEARCH_2026-10-12.md)
- [prior-art/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md](../archive/2026-q4/docs/ARCHITECTURE_RECONCILIATION_AND_AUTHORITY.md)
- [prior-art/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md](../archive/2026-q4/docs/ARCHITECTURE_V4_CRITICAL_REVIEW_2026-10-12.md)
- [prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md](prior-art/COMPARATIVE_COMPILER_AND_RUNTIME_RESEARCH_2026-10-10.md)
- [prior-art/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md](../plans/distributed-execution/research/DISTRIBUTED_PRIOR_ART_AND_TUNNEL_RESEARCH_2026-10-12.md)
- [prior-art/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md](../archive/2026-q4/docs/FINAL_ARCHITECTURE_REVIEW_2026-10-12.md)
- [prior-art/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md](../plans/distributed-execution/research/GUFO_FORK_AND_XDNA2_PREFILL_SOURCE_RESEARCH_2026-10-12.md)
- [prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md](prior-art/MULTI_MODEL_ROUTER_AND_API_PRIOR_ART_RESEARCH_2026-10-12.md)
- [prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md](prior-art/PRIOR_ART_LICENSE_AND_PROVENANCE_POLICY.md)
- [prior-art/RESEARCH_SOURCE_ATLAS.md](prior-art/RESEARCH_SOURCE_ATLAS.md)
- [prior-art/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md](../plans/memory-and-streaming/research/SSD_STREAMING_AND_RELATED_PRIOR_ART_2026-10-15.md)
- [prior-art/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md](../plans/serving-and-speculation/research/VLLM_CONCURRENCY_PRIOR_ART_AND_ARCH_RECONCILIATION_2026-10-15.md)

### .agents/research

- [research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md](../plans/cpu-gpu-optimization/research/EXTREME_MODEL_SPECIALIZATION_INTEGRATION_AND_ACCEPTANCE_2026-10-15.md)
- [research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md](../plans/model-execution/research/GEMMA4_FAMILY_CONTRACTS_2026-10-16.md)
- [research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md](../plans/cpu-gpu-optimization/research/GPU_TEXT_FRONTEND_AND_DEVICE_ORCHESTRATION_ROADMAP_2026-10-16.md)
- [research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md](../plans/cpu-gpu-optimization/research/HETEROGENEOUS_PREFILL_AND_REPLAY_ACCEPTANCE_2026-10-15.md)
- [research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md](../plans/cpu-gpu-optimization/research/INITIAL_HARDWARE_TARGETS_AND_OPTIMIZATION_2026-10-16.md)
- [research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md](../plans/model-acquisition/research/MODEL_PULL_XDG_CACHE_AND_SOURCE_PARITY_2026-10-16.md)
- [research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md](../plans/multimodal/research/MULTIMODAL_MODEL_FAMILY_SOURCE_ATLAS_AND_IMPLEMENTATION_2026-10-14.md)
- [research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md](../plans/multimodal/research/MULTIMODAL_V5_1_ACCEPTANCE_AND_ROADMAP_2026-10-15.md)
- [research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md](../plans/multimodal/research/MULTIMODAL_V5_1_DECISIONS_AND_PROVENANCE_2026-10-15.md)
- [research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md](../plans/cpu-gpu-optimization/research/NATIVE_FP32_FMA_QUALIFICATION_PROPOSAL_2026-10-16.md)
- [research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md](../plans/model-acquisition/research/PULL_A1_LOCAL_XDG_CACHE_2026-10-16.md)
- [research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md](../plans/serving-and-speculation/research/QWEN_BASICS_PARITY_AND_ADVANCED_DECODING_ROADMAP_2026-10-16.md)
- [research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md](../research/README_PRE_PRODUCT_REWRITE_SNAPSHOT_2026-10-15.md)
- [research/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md](prior-art/SPECIALIZATION_SOURCE_ATLAS_2026-10-15.md)
- [research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md](../plans/memory-and-streaming/research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md)
- [research/STRIX_HALO_OPTIMIZATION_DOSSIER.md](prior-art/STRIX_HALO_OPTIMIZATION_DOSSIER.md)
- [research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md](../plans/serving-and-speculation/research/VLLM_PARITY_AND_COMBINATORY_SPECIALIZATION_ACCEPTANCE_2026-10-15.md)
- [research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md](../plans/multimodal/research/multimodal/ASR_AND_STREAMING_SPEECH_UNDERSTANDING_2026-10-15.md)
- [research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md](../plans/multimodal/research/multimodal/CROSS_STREAM_ARCHITECTURE_RECONCILIATION_2026-10-15.md)
- [research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md](../plans/multimodal/research/multimodal/DECISION_MODELS_TERNARY_AND_SPECIALIST_TEXT_2026-10-15.md)
- [research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md](../plans/multimodal/research/multimodal/IMAGE_GENERATION_EDITING_AND_FLOW_MODELS_2026-10-15.md)
- [research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md](../plans/multimodal/research/multimodal/SERVING_API_AND_REALTIME_PRIOR_ART_2026-10-15.md)
- [research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md](../plans/multimodal/research/multimodal/TTS_VOICE_CODECS_AND_FULL_DUPLEX_2026-10-15.md)
- [research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md](../plans/multimodal/research/multimodal/VIDEO_TEMPORAL_MODELS_AND_SYNCHRONIZED_AV_2026-10-15.md)

All current TODOs, archives, complete earlier specs and original public
engineering records remain in the repository. These are the owning
work items, not a second frozen plan. No older file or tracked source
was removed by the new handoff.

## E. Recovery revalidation

At handoff, accepted35c8d9d6 source diff matched the final tested patch;
both existing main checkouts synchronized, X2 clean and idle
250830848B/0%/no KFD owners. L5 unrelated AGENTS.md remained unstaged.
All88 retained serving requests independently checked exact complete
provider IDs, prompt/output hashes, usage/finish, with 24 singleton
observations and64 C8 requests. Final source and GPU gates passed;
all state/ragged logs passed; Long→Short same-pool and actual27B state
witnesses completed. No open owned runtime job. No physical rerun or
new speed claim in this documentation-only revalidation. No push,
trust change, new weight or deployment.
