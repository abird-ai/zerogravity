# ZeroGravity — complete 12 Dec prefix-retention interval and next numerical boundary

12 Dec 2026, Singapore. Companion to
[FULL_COMPREHENSIVE_HANDOFF_2026-12-12_HISTORICAL_PREFIX_REUSE.md](FULL_COMPREHENSIVE_HANDOFF_2026-12-12_HISTORICAL_PREFIX_REUSE.md).
This is an append-only historical/decision record, not another live TODO.
The [serving TODO](../plans/serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention)
owns work selection. Read the complete linked measurements, earlier
masters and actual specifications; do not treat this compact interval
as a substitute for them.

## A. Reconciled checkpoint and every intervening commit

Inspected both existing main checkouts at
`bc1a38b6a8d1247a1ea736c7f8f2fb51dada90a9`.
Latest inference implementation `2824a615`; measured parent was
`f5f51439` plus the exact two-file overlay. Between those revisions
an independent owner committed `74705206` and `84a22f35` (Nix and
release inputs). Both were kept. The runtime Rust files match the
original tested overlay byte-for-byte; its full gate ran before the
independent build changes and is not a new acceptance of their
combined build revision. No newer inference delta was observed.
L5 origin/main tracking ref 586a04e2, 25 local commits ahead;
this is a local reference observation, not a fresh remote query.
X2's tracking history differs; use actual HEAD/ancestry, not ahead
count, as synchronization evidence. Both were clean; X2 idle
272351232B, busy0, KFD0. No new run or device authority in this handoff.

The previous 11 Dec master covers surviving reachable ordinals
1–1322 through 4a5c7c66 (with its linked predecessors).
The complete next interval is 1323–1339; the table below enumerates
every intervening commit. Git holds exact source and documentation
changes; use read-only git show/diff, never checkout/reset to a dated
state in the primary worktree.

|Reachable ordinal|Exact commit|Subject|
|---:|---|---|
|1323| `5ccdb7b118825fafc34b89a41ad233c1463adb8c` | docs(handoff): preserve full history and prefix retention continuation |
|1324| `ec8547552f0eb7a7afeb8a236bcfae568c07b062` | feat(serving): admit bounded LRU prefix retention |
|1325| `fe5fdf5f0a60d5c23effe933599a949f25620068` | docs(serving): close retained capacity workspace gate |
|1326| `365c73cc91216e93b64ecbb44653ec2edcc6ec6b` | feat(serving): reclaim prefix backing under actual pool pressure |
|1327| `aa11c0cc8cf199827231c8f4ada30b9b969c0e80` | feat(serving): expose bounded prefix retention controls |
|1328| `a5874f1a3c54c4017979b8331efd4fd0d16b9801` | fix(serving): retire listener prefix producers before scope purge |
|1329| `04053eeed877731668f11440f3389ccd1a2f0d5c` | docs(serving): qualify practical prefix retention workloads |
|1330| `88a9eafd3e6675ddfee78270f456faf235078055` | feat(serving): refresh pristine prefixes before prefill |
|1331| `c521d347c62eacd5ca17fc35f276f9fd07427e6a` | docs: qualify canonical prefix arithmetic reuse |
|1332| `59324371a0e803f891d5066e6736b9f0b24fa5a1` | feat(serving): admit explicit reference64 projection arithmetic |
|1333| `b57bf8fcd1ed61bbcf5fe039207caeec7bf6b09e` | feat(serving): coalesce qualified cold prefix producers |
|1334| `86188e1de9d158e1b64a6d7658f95ca3428b00e6` | docs(serving): qualify cold sharing and baseline edited histories |
|1335| `f5f51439adb2d775d630b07e41a0efa013965b8a` | feat(serving): share demanded common branch frontiers |
|1336| `747052063b9df6c537d25c465c6f0b914b3541fd` | build(nix): scope workspace and check inputs |
|1337| `84a22f35c634a12de1b7d2589ee2eab4904e45e8` | ci(nix): keep release builds read-only |
|1338| `2824a61552ae5ff707fa5ad8d3218961d009129c` | feat(serving): learn bounded historical prefix checkpoints |
|1339| `bc1a38b6a8d1247a1ea736c7f8f2fb51dada90a9` | docs(serving): recover historical prefix qualification |

### A.1 Handoff continuity (5ccdb7b1)

The complete previous
[master](FULL_COMPREHENSIVE_HANDOFF_2026-12-11_PREFIX_REUSE_AND_RETENTION.md),
[interval history](ROCM_PREFIX_REUSE_HISTORY_AND_OPEN_WORK_2026-12-11.md),
[original starting prompt](NEXT_AGENT_2026-12-11_PREFIX_REUSE_AND_RETENTION.md)
and [reading map](READING_MAP_2026-12-11_PREFIX_REUSE_AND_RETENTION.md)
remain intact. They bind the original 10 Oct architecture through the
11 Dec parked kernel baseline `6a0bf4eb`, initial FIFO cache
`9e9a3424`, concurrent exact repeated-read correction `56d0bf23`
and recovered qualification `4a5c7c66`. The older next steps there
are superseded by the accepted results below, not new work requests.

The initial two-root cache held a single history's last state-only
prompt and consumed continuation. It reused actual 2048 input tokens
of a 2063-token repeat, and 15 consumed generated tokens on limited
chat witnesses. Physical 127+17 COW forks were exact across all state
domains and logits. Concurrent eight-reader pressure needed exact
repeated initialized reads of the same original lease/range (not
distinct overlapping views or overlapping writes). Seven siblings
completed, one cancelled independently; invalidation300->288
occupied pages and final zero. Recovered 13/13 phases. Earlier +2MiB
driver idle difference was not identified as a leak; subsequent
per-run baseline retirement was exact. Preserve that uncertainty.

## B. Practical resident retention (milestones 1 and 2)

Authoritative chronological details:
[serving TODO, first through fifth 12 Dec slices](../plans/serving-and-speculation/TODO.md#12-dec--practical-retained-capacity-and-lru-first-slice),
[practical HTTP baseline](ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md),
[current baseline](CURRENT_BASELINE.md). Every older interim open
phase is superseded only where explicit recovery succeeded.

### B.1 ec854755 / fe5fdf5f — capacity and LRU

- Native direct HIP LRU default, FIFO selectable; CUDA keeps existing
  FIFO default. Bounded semantic scan, recency only after a successful
  fork of the exact still-present payload; no promotion on lookup,
  failed restore, replaced or invalidated entry.
- Cold model admission retains original active/candidate guarantee,
  Auto maximum eight complete retained roots, reduce optional capacity
  on actual physical and metadata fit refusal. No second allocator,
  root owner or speculative reclaim credit. Low-level default two.
  C8/R64/page128, context18432, device24GiB/host16GiB: original18
  roots/4448452608B, new24/5931270144B. Optional admission is an upper
  bound; original snapshot metadata still admitted on each insert.
  Lazy backing distinct from state reservation.
- Four alternating histories fit eight entries. Touch oldest, admit
  fifth: FIFO old revisit misses vs LRU2048/2063. Actual SDK first
  observed token 0.8B619.28->24.47ms,2B1206.95->34.23ms. Final rerun
  616.15->24.40ms and1204.21->34.16ms. Outputs/counts/finish exact;
  siblings/rotation and real COW rechecked. Tight12GiB0.8B/14GiB2B
  cold plans requested2/8 both admit2, before device load.
- Source/GPU/CPU/SDK/cache/references/CPU-product/serving passed;
  deadline at native-protocol. Final exact source, CUDA-only compile,
  strict default Clippy and six physical arms pass. fe5fdf5f recovers
  native-protocol/UI/acquisition/portable-release/tooling on unchanged
  ec854755; all13 phases covered. No duplicate physical campaign.
- Raw roots X2 tmp/zg-retention-20261212,
  tmp/zg-retention-final-20261212. Recovery L5
  tmp/zg-retention-pressure-20261212/gate-recovery.log.

### B.2 365c73cc — actual pre-submission pool-pressure retirement

- Only native direct-paged pre-submit capacity refusal considers at
  most eight cold-ordered snapshots. Existing append geometry and
  page/vector pool demand; host-admitted temporary maps on pressure,
  deduplicate shared full backing sets/pages, exclude external
  readers and incomplete/fenced/unknown completion. Bounded subset
  search for coldest sufficient group. No per-token pressure scan,
  persistent reference ledger or independent physical credit.
- Refcounts/ledger sole-view observations advisory. Remove exact
  selected cache refs; original PoolUse retirement and actual fit
  authorize at most one original open/prepare retry. No submitted
  work retried. No sufficient group => no unrelated eviction.
- Original 512/R64/page128 two-session finite diagnostic saturated
  all six vectors; pinned reader excluded candidate, release allowed
  two-entry one-set victim; idle vectors0->1, pages12->24, backing
  unchanged. Separate page-only witness with frontiers144/161 and
  active127+17: all288 slots occupied,24 fresh pages required.
  Pin both => refuse/no eviction; release => recover exactly36
  unique pages, not48, exact original retry. Both models, real
  provider/ownership; finite qualification probe not ordinary serving.
- Six original capacity/churn arms + two page-pressure arms passed,
  hot oldest LRU24.25/33.70ms vs FIFO613.77/1204.72, same inputs.
  All backing returns sampled272363520B, KFD0/busy0. No typical
  pressure frequency/global VRAM trim claim.
- Deadline during GPU/CPU compilation, no demonstrated test failure;
  final source/GPU, six core+six cache tests, final physical arms.
  Remaining11 workspace phases recovered during aa11c0cc turn on
  unchanged 365c73cc, all13. X2 tmp/zg-retention-pressure-20261212,
  tmp/zg-retention-page-20261212; L5 pressure and control gate logs.

### B.3 aa11c0cc — typed cold controls

- Shared `PrefixRetention` in SDK QwenServingProfile, canonical CLI,
  YAML/config editor. Auto/LRU/FIFO; explicit entries0..8 upper bound,
  Auto may be reduced by real admission. Zero disables model retention
  while preserving original 2*active+2 execution envelope. CUDA
  existing physical inventory preserved; explicit cap limits entries.
  Explicit positive unsupported routes refuse. Direct model Auto
  behavior retained. No per-request policy.
- Listener `prefix_cache` separate authenticated opt-in, default off.
  Model settings cold/load/reload, not resized on listener start.
  Idle seconds zero off; positive lazy monotonic expiry on lookup,
  insertion or pressure, not a timer. FIFO hit refreshes idle timeout
  but not replacement order. Read-only inventory can contain elapsed
  entries until maintenance. No clocks if disabled.
- FIFO4/idle5s:20 roots/4942725120B, Auto8=24/5931270144B,
  disabled18/4448452608B. Actual2063 prompt: cold/warm/expired SDK
  TTFT 634.28/23.87/620.60 and1226.09/33.32/1210.50ms.
  Warm2048, expired0. Disabled repeats613.18/1201.37ms, exact.
  All eight original physical arms retire272363520B. Existing
  C8/churn regressions pass; two histories fill four entries.
- Seven cache tests, config/CLI parsing, HIP-only test compile,
  source/default strict Clippy pass. X2 offline desktop Clippy
  missing async-stream; no download in this run. L5 cold
  LoadInput::Prepared settings boxed for enum size lint (not a
  suppression or execution-path change). CUDA/minimal CLI and
  remaining workspace recovered on unchanged aa11c0cc next turn.
  All13 by listener checkpoint. Raw tmp/zg-prefix-controls-20261212.

### B.4 a5874f1a — listener producer retirement and reload

- Every authenticated opt-in listener start issues fresh trusted scope;
  legacy SDK prefix_sharing_scope(Some(key)) is only opt-in, no
  cross-generation sharing with listener or direct SDK keys.
  Direct trusted explicit SDK scopes retain semantics.
  Scoped TextService ingress carries PrefixRequestScope; unknown
  adapter refuses. No authorization from content/request ID.
- ScopedProducer guard follows original Scheduled->Active owner,
  retiring after session and original model reader, even terminal/error.
  Accept owner stops ingress, joins/cancels protocol tasks, closes scope,
  waits actual producers, purges exact scope in weak original registry.
  Terminal delivery and dropped receipts do not prove producer exit.
  Original cancellation sweep releases cancelled queued work while
  unrelated worker remains blocked. No lock held across wait; no
  second registry/allocator. Draining registry included; already
  retired registry needs no new owner. Reload only rebinds when old
  registry gone.
- Controlled actual sockets ordinary completion, background Responses
  and Realtime hold post-terminal publication; stop must wait then
  purge, peer/replacement kept. Queued-peer case preserves independent
  active and queued SDK work. Auth/unknown-service refusal passes.
- Real 0.8B/2B public HTTP+background stop+reload: warm2048,
  peer miss0, surviving peer2048, replacement0, first after reload0,
  warm reload2048. All exact. Cache4->2 and pages408->204 after stop,
  final entries/pages0, vectors idle.23.75/32.57s lifecycle durations
  (not latency benchmark); idle272363520B. Test-only missing error
  import and pre-rendered chat prompt refusal corrected (send original
  semantic user content). Engine138, serving63 full lib tests and
  strict Clippy/source pass. New CUDA/minimal compile initially
  blocked by shared lock; previous gate13/13 recovered. a5874f1a
  full13 ultimately recovered in first-prefill refresh turn. No new
  physical CUDA/Realtime claim. Raw tmp/zg-listener-retirement-20261212.

### B.5 04053eee — practical same-runtime benchmark; no Rust change

Read [complete table/method/evidence](ROCM_PRACTICAL_PREFIX_RETENTION_BASELINE_2026-12-12.md).
Fresh original authenticated HTTP, natural EOS, identical prompt
corpus, disabled vs FIFO8/LRU8 equal enabled physical capacity.
Four alternating histories, oldest touch/new fifth/revisit, 2K cold
and warm C8, both small models. 12 Medium arms/228 requests,
152/152 enabled exact; Long actual two original histories cap256
adds four arms/16 requests,8/8 exact. Total244 requests/16 clean
lifetimes,160/160 enabled vs disabled exact. Single pass, not ABBA.

|Model|Repeat 2K TTFT off -> LRU|Repeat 8K|Repeat Long cap256|
|---|---:|---:|---:|
|0.8B|598.59 -> 28.10ms|2960.39 ->43.25ms|7745.87 ->55.64ms|
|2B|1186.87 ->48.22ms|5310.00 ->57.09ms|12333.13 ->79.01ms|

Repeat output tok/s 0.8B62.81->89.81/27.65->75.36/20.68->64.44,
2B31.88->45.74/14.17->41.55/8.18->33.29. Oldest after churn
FIFO misses, LRU hits, exact. Warm C8 avoids16384 input steps:
17408->1024 actual steps,1024 outputs each, 220->477 and142->283
tok/s. Cold C8 still duplicated all input, motivating stage3.
LRU8K post-drain occupied ~553MiB; allocated backing~692MiB
includes idle. Bound5656.5MiB is not actual allocation.
Cold differences small single pass; 2B Long post-first proxy
26.04->29.63ms/token, total4.07x from prefill savings. Keep that
caveat, do not claim unchanged decode everywhere. No fresh peer
vLLM/SGLang cache benchmark. 11/13 gate at docs commit, remaining
portable/tooling recovered in next turn =>13/13 a5874f1a. Stage1/2
accepted measured native HIP scope only, not all generated-history
or provider cells. Raw tmp/zg-practical-retention-20261212.

## C. Stage3 numerical attribution and typed arithmetic

### C.1 88a9eafd — first-prefill refresh; initial coalescing rejected

Original scope, previous committed snapshot and publication version:
successful insert increments version; no increment on touch/removal.
Only untouched zero-frontier scoped rows recheck before fair wave
formation/first step. Unchanged previous misses skip semantic lookup;
actual compatibility and original fork required; no forced wait in
selected narrow candidate. Already restored/executed rows unchanged.
Cancellation and cached usage remain authoritative.

Initial identical cold producer experiment saved17408->3072 actual
steps in both 2K C8 waves (14336 input cached,1024 output). 0.8B cold
TTFT2388->707ms,224.8->375.5tok/s;2B3674->1366ms,142->215.6.
All22 serial exact, all32 cold/warm concurrent outputs differ vs
original stock C8. Leader and followers agree internally; 0.8B first
difference emitted index23. Reject this stock coalescing, not a
selected speedup. Do not explain it away with cache COW or approximate
output tolerance. Keep rejected candidate.patch/results and numerical
failure in tmp/zg-prefill-recheck-20261212.

Narrow patch: engine140/140, both models actual late publication
127-token complete-state restore, unchanged and foreign misses,
clear-cache reader survives; original127+17 exact COW/pressure. A
fixture reservation type mismatch corrected with production host
admission. HTTP54/54 exact vs old LRU, original17408/1024 work,
strict engine/CLI Clippy/source. Full gate recovered across following
shape/typed turns; all13 on unchanged88a9eafd. No physical repeats
just because gate was split.

### C.2 c521d347 — same-owner arithmetic screen, docs only

Read [full attribution report](ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md).
Stock C1/C2/C4/C8 repeated same-shape exact but cross-width differences
at first state-only64: 0.8B all42 domains differ at all cohort widths;
2B C2 exact through2K+teacher readouts, C4 differs36/42, C8 all42.
Bounded original producer readbacks (not timing) embedding/RMS exact,
first observed QKV/Z output drift 0.8B C2/C4/C8,2B C8; 2B C4 layer3
attention projection. Exact word/logit evidence and omitted fused
intermediates recorded in report. Reproduced before cache or fork.

Diagnostic existing authenticated Reference64 reduction/partition
order, no padding: sampled full-state/logit exact across widths
1/2/4/8 through2048+2 both models. Preserves original singleton
digests16/16 per model; changes stock C8 digests0/16. Do not silently
select it as stock. Same-canonical independent vs diagnostic
coalesced:192 requests/eight lifetimes,96/96 paired outputs exact
at2K/8K (28/20 per model). Cold steps17408->3072 and66432->9536.
0.8B output227.26->370.22/58.15->183.85,2B145.16->214.95/
44.25->106.84; mixed17328->9328. Same-canonical comparison only;
stock 2K common subset4/20 exact per model. Warm2B -3.3% single
pass. All retire272363520B. Four diagnostic overlays and run-local
switches preserved in tmp/zg-prefix-shape-20261212; no production
env or inference changes in this commit. Gate10/13 then remaining
native-ui/acquisition/portable-release recovered.

### C.3 59324371 — typed actually admitted Reference64

ProjectionArithmetic::{Auto,Reference64} in original core numerics,
source plan and QwenServingProfile. CLI --projection-arithmetic,
YAML serve.projection_arithmetic; SDK field required, Default Auto.
Auto preserves stock/wide decisions. Explicit original small BF16
native HIP V2 active8/cohort8 R64/paged128, aligned context >=16384,
actual authenticated full-K/ordered-FP32 capability. Explicit refusal
on unsupported model/provider/shape/capacity, no silent contiguous/
stock fallback. Immutable existing SourcePlanGeometry reference rows
(Some64 even equal to per-call64, cohort flattens multiple rows) in
ResidentTextStateIdentity; no duplicate cache key. This is arithmetic
choice, independent of retention or scheduling.

Real 0.8B/2B 2049/8177 tokens, widths1/2/4/8, sampled complete-state
at64/128/512/2048 or8128, full logits private1/49 tail exact.
Explicit contiguous refused. Four physical arms retire. Eight HTTP
arms192 requests,176/176 comparable exact: Auto40 vs previous stock,
Reference64 56 at2K and40 at8K vs canonical independent, disabled40
vs enabled exact outputs/zero cached. Prior counts/work exact.
2K cold stock/reference64 rates227.36/226.14,142.44/144.78.
8K reference64 cold/warm58.15/366.58 and44.17/234.17, steps66432/1408.
No cold coalescing enabled yet. Last2B disabled phase timed out,
isolated retry passed, clean retirement. Strict Clippy guarded match
unit-expression correction only; final source/GPU pass, CPU phase
deadline; all remaining phases recovered in production coalescing
turn (13/13). Long guard prepared, later actual Long HTTP proof
below. Raw tmp/zg-prefix-arithmetic-20261212. No arbitrary shape,
stock equivalence, all-context or provider claim.

## D. Selected bounded production reuse

### D.1 b57bf8fc / 86188e1d — identical cold producer sharing

Read [complete production report](ROCM_COLD_PREFIX_PRODUCTION_2026-12-12.md).
Actually admitted Reference64 + native/paged/cache capability, same
prepared owner and trusted scope, identical tokenized pristine
prompt>=1024. Original active row inline Candidate/Producer/Waiting/
Off and original request ID; one wait on progressing earlier
producer, full nonterminal chunks, private final span. Wait on existing
ready population, progress/stall bound, no extra ingress delay,
producer registry, queue or state authority. On release normal
semantic lookup/fork; if producer lost/cancelled/refused/stalled
or publication missing/evicted/expired, independent fallback with
fair prefill age. Never re-elect wait. Counters cold_prefix_waits/hits
observe actual decisions/restores, not authority. Ordinary late hit
not cold producer. Auto/cache-disabled/unscoped/short unchanged.

Engine143, source/strict engine/CLI Clippy, both models physical
leader/follower cancellation, independent scope and tight one-entry
four duplicate pairs waits4/hits2, two misses, exact survivors.
Actual listener stop with3 waiting followers: peer2048, replacement0.
Four physical arms clean. 96/96 same-contract HTTP comparisons
2K/8K, waits7/hits7 for each identical C8; mixed waits4/hits4,
17328->9328. Interruption recovered exact ten-file tested overlay;
signed b57bf8fc.

|Model|Workload|Cold TTFT before -> shared|Output tok/s before -> shared|Actual model steps|
|---|---|---:|---:|---:|
|0.8B|2049:128|2324.3 ->709.9ms|226.14 ->373.89|17408 ->3072|
|2B|2049:128|3499.6 ->1368.8ms|144.78 ->216.15|17408 ->3072|
|0.8B|8177:128|14515.7 ->3030.6ms|58.15 ->185.33|66432 ->9536|
|2B|8177:128|18611.9 ->5501.5ms|44.17 ->108.11|66432 ->9536|
|0.8B|16386:256|42160 ->8021ms|34.29 ->129.06|132800 ->18112|
|2B|16386:256|50368 ->12762ms|17.27 ->56.36|132056 ->17368|

Long natural EOS214/121 actual output/request; seven restores16384
each,114688 input steps avoided; fresh independent Long controls.
Long32/32 exact, Auto2K56/56 exact including cached counts/work,
disabled8K40/40 exact, zero waits/hits and disabled cached0.
Staggered 8K peer already decoding, cold producer advances64,
later identical follower and unrelated cold request: all4 active
on deferral, one wait/hit8128, peer finishes during wait; both5
outputs exact including prime. Total234/234 comparable outputs,
266 measured requests/14 graceful lifetimes including32 fresh
Long controls. All retire per-run272351232B (12KiB below older
sample, no saving claim). New full13 gate on b57bf8fc passes.
86188e1d docs no runtime delta.

Separate historical branch baseline: original8177, one line edited
8167, actual exact common7054, full64 target7040; retained last8128
beyond edit, cached0 on first edit, TTFT2857/5277ms, repeat8128
cached46/59ms. Ten exact enabled/disabled comparisons,20 requests/
four graceful lifetimes. Faster lookup cannot restore missing state.
Raw tmp/zg-cold-prefix-20261212 (original and recovery scripts,
results/staggered-results/branch-results, qualification-summary).
Full Long16384:1024/Extended still open.

### D.2 f5f51439 — bounded divergent common-frontier demand

Read [complete branch report](ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md).
Existing one-wait active relation adds exact largest useful future
full-chunk target>=1024 below both final private spans, same actual
Reference64 owner and scope. Next-round demand recomputed from
live waiting rows at next actual committed full64 frontier; original
cache_prefix hook gains demanded bool. Optional original retention,
no per-token checkpoints. Release at target, original fork or fallback;
no chains. Cancelled demand removed, past frontier not nominated.
Design review corrected initial candidate: if currently admitted
distinct histories have identical peers, keep each group's suffix
producer rather than lose existing suffix sharing. No clairvoyance
or ingress batching wait for future arrivals. Initially passing
physical overlay replaced with refined exact source; final requalified.

Engine146/146, all13 final gate. Both models actual original8177/
edited8167 at7040 fork, all42 state domains/248320 logits exact
after divergent suffix, original producer unchanged. Six physical
arms including original cancellation/one-entry pressure and actual
listener stop. Controlled multiple-target/demand cancellation/past
target/duplicate-group tests. Actual branch-specific GPU cancellation
and fresh physical Auto/disabled not independently repeated this
slice; prior guards retained, final full gate passes.

42/42 paired HTTP outputs exact,84 requests/eight lifetimes. 8K pair
16598->9558, later edit8293->1253, saves7040 each. Multiple aligned
frontiers4544/6464,24951->13943; duplicate groups17608 unchanged,
six waits/hits. Later distinct edit TTFT2885->479/5330->803ms;
throughput28.07->60.52/15.30->33.71. Long inputs16386/16402/16401,
common14029/target14016, natural cap256, saves14016 each in pair
and later edit. Later TTFT7889->1566/12657->2306ms.
Actual outputs214/199/201,121/80/126. 8K pair post-drain entries6->7,
occupied pages2364->1704 each; later8->8,3156->1824. Long pair
4668->3372/4644->3348. Fewer unique shared backing pages, not
peak or freed VRAM; original admitted bounds unchanged.
All retire272351232B. Raw tmp/zg-branch-frontier-20261212.
No arbitrary historical hit if checkpoint absent.

## E. Independent build lane (do not overwrite or conflate gates)

- 74705206: scope Nix workspace fileset from Cargo.toml member
  source/test/example/bench trees, build.rs/config/notices, local
  path patches and reviewed complete vendor trees, checked-in web
  assets and explicit shared/model fixtures; exclude target/Git/
  direnv caches. Checks use minimal own source filesets (installer,
  shellcheck, workflow, nixfmt) and independent original reference
  inventory for workspace-integrity; do not derive comparison
  reference from filtered native.src. Crane still owns dependency
  artifacts. Changes nix/{checks,cross,default,native,source}.nix
  and docs/DEVELOPMENT.md.
- 84a22f35: CI/release Nix invocations read-only lock behavior;
  .github/workflows/build-binaries.yml and scripts/build-release-artifacts.sh.
  Read actual changes with git show. Preserve other owner and
  existing package inputs. No README rewrite or new push.
- Neither independent build commit changes the two historical
  adapter files. The subsequent 2824a615 tested overlay was authored
  on f5f51439 and integrated atop these commits after confirming
  source compatibility. Full gate evidence is for that tested
  candidate, not freshly assembled current Nix/CI revision.
  Coordinate the release/platform owner; run affected integration
  coverage in next coherent assembled batch, not an invented new
  physical benchmark merely for a docs handoff.

## F. 2824a615 / bc1a38b6 — adaptive historical checkpoint placement

Read [full historical report](ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md).
Selected exact two-file overlay:
- engine state_cache.rs: fits_without_eviction (checked observed
  logical entries/weight only) and compatible common_prefix_len.
  Semantic hint after real lookup miss; borrow entries, no payload
  clone, hit, recency, publication or physical pin. Actual lookup
  first expires eligible elapsed entries. Scope/source identity
  required. Test verifies overflow/refusal, exact common length,
  no foreign key or recency changes.
- qwen_source/execute.rs: common Reference64 geometry predicate,
  one historical_checkpoint scalar in original session State. After
  authorized pristine miss, choose one earlier full64>=1024 below
  ordinary last state-only frontier. Check spare logical slots for
  extra+two ordinary entries and weight target+2*context, at lookup
  and actual committed publication. Recheck duplicate target,
  optional snapshot metadata admission. Skip if no headroom; no
  eviction solely for speculative learning. Late ordinary hit
  clears hint. Partial hits do not learn. Live demanded branch
  publication and ordinary prompt/consumed continuation unchanged.
  No per-token persistent table, second allocator/owner or new policy
  switch. First historical edit must compute missing state; later
  edits can restore only a real retained compatible checkpoint.

147 engine tests, full13 phases on exact tested overlay, four real
original cancellation/pressure/listener arms. Serial original cold/
warm, first edit, later distinct edit, both repeats, original revisit.
8K LRU8 and tight4; Long16386/16402/16401 cap256. Matched previous
controls (including fresh matched tight4) and fixed comparator.

|Model|Later edit|Old -> adaptive TTFT|Actual steps|Output tok/s|
|---|---|---:|---:|---:|
|0.8B|8K|2883.0 ->479.3ms|8293 ->1253|28.28 ->60.63|
|2B|8K|5314.8 ->806.6ms|8293 ->1253|15.24 ->32.95|
|0.8B|Long|7821.0 ->1609.4ms|16602 ->2586|18.40 ->42.43|
|2B|Long|12686.2 ->2351.2ms|16527 ->2511|7.89 ->22.41|

First edit remains cold, computes learned7040/14016 only on actual
frontier. 8K first-edit entries6->7, occupied2364 unchanged, later
8->8/3156->2484 pages; Long first4668->4680 and4644->4656, later
6228->4932 and6204->4908. Post-drain, not released VRAM. Tight4
skips learning: old and adaptive14/14 exact, same cached/work/
entry/page counts; original revisit evicted normally, no demonstrated
eviction change. All adaptive28 + matched tight14 exact.

Fixed sparse diagnostic (not selected): one aligned75%-of-prior
on each cold miss with same headroom. Both first/later restore6080
vs adaptive0/7040. Fixed wins total saved work12160 vs7040 in this
edit-rich sequence; consumes6/8 vs4/8 slots before edit, pages1596
vs1572; after later fixed2028 vs adaptive2484. First/later TTFT
fixed853/853 and1443/1456ms, adaptive2836/479 and5291/807ms.
14/14 exact. Retain demand-only conservative default, not universal
adaptive superiority. Fresh0.8B four unrelated8K histories/churn:
adaptive and sparse each11/11 exact vs prior with same cached/work;
adaptive entry/page counts identical; sparse temporarily+2 entries/
+12 pages, then same warm hits, no observed extra miss.

Generated-history comparison below reveals inherited difference,
not adaptation regression. Final matched-control exact count88/88
(adaptive28, tight14, sparse14, capacity22, generated previous
enabled10),161 requests/23 HTTP lifetimes including controls,
distinct unmeasured warmups excluded; all actual work counters match,
graceful receipts/no SIGKILL, original idle272351232B restored.
Separate fresh comparison7/10 (three mismatches); do not combine
with exact matched-control claim. Raw tmp/zg-historical-prefix-20261212.
Initial prior generated-runtime retry refused by idle guard exit75
(other GPU owner), later safely completed. Signed 2824a615 and
bc1a38b6; no upstream push. Next numerical witness below.

## G. OPEN — generated assistant history: decode-origin vs prefill replay

The original sequential witnesses from 11 Dec were narrower; their
exactness is still valid in their measured scope, not a proof across
arbitrary generated history. Reference64 proves sampled prefill
cross-width and divergent prefill-state forks, not a decode-to-prefill
equivalence law. The following is an actual reproducible correctness
gap. Do not change the contract or optimize this path further before
attribution and exact/fallback qualification.

### G.1 Actual witness, independently recovered during this handoff

The original raw 8K engineering prompt is frozen history5 in
`tmp/zg-refresh-20261211/numeric-medium/8192-128.json`; 8177 tokens,
cap128, native greedy, both length finish. Shared original tokenizer,
raw prompt SHA256
`4d0092a20ee5c65d77c4fbe058344fea5607a2fedc68dc4f776fbcca64b2ae0b`.
Source manifest family medium-shared-256-v1; corpus SHA256
`748cf5f05a18331d9e26f51f523e123e1a0c208bd7f0f37d82704d7260d3e353`.
Tokenizer.json SHA256
`5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`.
Template jinja
`273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80`,
tokenizer_config.json
`49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c`.
Do not assume raw generated IDs equal retokenized text without
checking. Use original tokenizer and original rendered history.

First turn emits128 IDs, consumes127; actual committed continuation
frontier8177+127=8304. The final emitted token is not consumed.
Decode original emitted IDs with skip_special_tokens=true and
verify delivered text hash. Render original prompt + actual answer +
original chat turn delimiters and new user request; two different
followups; one interior assistant-word replacement; repeat edited
prompt. This is raw rendered multi-turn completion, not a new chat
endpoint test. Actual retained checkpoint hit is8304; fresh input8330.
All lengths, finish, input hashes match across old enabled/new enabled/
fresh disabled. Identical first output in all arms. New enabled vs
previous f5f51439 enabled10/10 exact, including cached counts;
both enabled vs fresh disabled7/10 exact. No cache/COW cause proved.
Reverified all six JSON arms, their hashes, generated-history metadata,
output IDs and divergence indices in this handoff (no new inference).

|Model|Request|Input|Cached|Cached/fresh TTFT ms|First differing emitted index (zero-based)|
|---|---|---:|---:|---:|---|
|0.8B|first turn|8177|0|2843.99 /2820.86|exact|
|0.8B|next-turn|8330|8304|43.16 /2924.21|9 (314 vs310)|
|0.8B|sibling-turn|8330|8304|40.56 /2961.56|0 (27775 vs3833)|
|0.8B|assistant-edit|8329|8128|118.12 /2966.39|exact|
|0.8B|edited-repeat|8329|8320|36.42 /3006.24|exact|
|2B|first turn|8177|0|5318.13 /5278.27|exact|
|2B|next-turn|8330|8304|54.60 /5363.01|46 (35672 vs32)|
|2B|sibling-turn|8330|8304|51.89 /5496.49|exact|
|2B|assistant-edit|8330|8128|179.83 /5411.58|exact|
|2B|edited-repeat|8330|8320|46.67 /5418.59|exact|

All rows output128/length. Assistant edit exact common8239 (0.8B)
or8241 (2B), restore8128 prompt checkpoint. Repeat8320 is a prefill
checkpoint in this measured input; distinguish it from decoded
continuation8304. This is useful evidence but not proof of root cause.

Retain the two actual first-turn emitted sequences here as a compact
teacher-forced diagnostic seed if ignored result directories vanish.
Use exactly the first127 IDs to reach8304 after original8177; full128
to reconstruct answer text. Do not force these outputs in performance
benchmarks; this seed is only for matched numerical witnesses.

0.8B delivered text SHA256
`0fe1247545f625582b468b5230890a8d8af5f6cf5724eebeab0a40abacc34261`:

```text
760,5839,3377,19457,303,411,1414,369,21873,2972,24336,11,2652,21916,11,321,
47072,4098,1558,10993,332,3808,94408,11436,11,11352,539,59724,7077,23956,
314,10207,1881,21118,1558,33877,11,3274,11450,11,321,6745,4939,6044,13,
271,3417,34826,18005,42873,303,279,1414,2830,25,198,16,13,220,2972,
40476,11428,82007,64700,30057,264,2972,11311,26492,4630,6737,65,1947,332,
310,9791,6745,24490,321,38731,13,1061,27028,23410,1558,13914,466,11312,
494,1602,19591,310,42994,24236,466,7370,11,21873,421,1558,13914,513,1132,
5698,1238,6745,893,536,34359,321,6227,9463,13,198,17,13,220,2972,
56898,3130,3922,5745,64700,2831,8566,264,2972,1349
```

2B delivered text SHA256
`4b7c0fa427934e47f0e13ca544bfe54feccf808e70863ffef6a6fda70d0ff0fd`:

```text
760,5839,3377,19457,369,21873,2972,24336,11,69892,11,321,1496,21408,4098,
1558,10993,332,3808,94408,11436,321,6150,3274,84452,13,271,3417,34826,
18005,2830,25,198,16,13,220,2972,1642,8566,37964,1253,1002,663,64700,
18307,9966,1954,11,64941,11,321,1558,6673,430,2503,16484,13,2570,10804,
318,4650,9039,8,4021,2723,303,73595,1528,466,8833,10337,24236,13,198,
17,13,220,2972,40476,5261,14157,35945,5262,64700,5261,85773,9307,47590,
48470,32480,321,40355,6043,694,635,524,8754,23410,5224,6526,466,3579,
632,80946,8976,84452,13,198,18,13,220,2972,5460,290,3130,9268,64700,
5272,49835,1510,1349,8179,82,63,364,1754,3669,13
```

Followup render is original+answer+"<|im_end|>\n"+"<|im_start|>user\n"+
question+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".
Questions: "Identify the most important implementation risk in your
answer." and "Give one practical test for the mechanism you just
described." (spaces as ordinary one-line text). Interior edit uses
the midpoint whitespace-split word, find it at/after text length/3
(or first occurrence), replace just that word by "review". The
original L5-authored turns.py remains the precise recipe. Verify
the actual hashes, not just template resemblance.

|Model|Next SHA256|Sibling SHA256|Edit SHA256|
|---|---|---|---|
|0.8B|638c26214b79823985f4ed4e5c4df2a3f975966faef2eeb0c540109f0075a422|21b1741c2df989d506174f81a9d02a02271fa4b93e875ec4a1173b969715e21b|12bd68758b77017521c031deeec673118268155138427266cb12b97a59fcdf1b|
|2B|d84085a711637c9076fecc572093c31d3daac53d2217e6172affad2135b7c8f2|e988e706888eaa2acb49faa5e07a81cfb599b9d33d0ef4e427918319dff3c8fb|dbbb5e29a40cfa01dc85f7e15e03f811a689b24230d9ce386df29e63fdce21ff|

### G.2 Next physical numerical investigation (proposed, not executed)

Reuse actual test rig in qwen_source/load/ragged_decode_tests.rs
(native_hip_reference64_prefix_matches_across_widths,
native_hip_reference64_branch_matches_replay and existing complete
domains/readout helpers). Original native HIP admitted Reference64
R64/page128, active/cohort8, context18432, actual approved BF16 and
original tokenizer. One model/process at a time, sample physical
baseline, original owner; keep actual state/domain/feedback/lifetime
proof and original arithmetic separate from diagnostic observation.

1. Build an uninstrumented matched teacher-history witness first.
   Run original prefill with actual private49-token tail/readout
   at8177, feed the observed first127 generated IDs through actual
   autoregressive Decode (diagnostic teacher tokens, no production
   output forcing), checkpoint8304. Compare against fresh ordinary
   prefill of the exact same consumed history and actual followup
   prefix with original chunk and final-readout rules. Verify same-
   route repeat and independent state/feedback. This distinguishes
   original root publication/COW from arithmetic shape. Record
   complete required domains and full-vocabulary logits, not just
   greedy result or an aggregate error tolerance.
2. Separate the prompt's private49-tail boundary from generated
   Decode vs Prefill partition. With exact teacher tokens, compare
   controls with the same original prompt split before replaying
   the suffix; also the normal fresh R64 cadence that crosses the
   original prompt end. Useful matching frontiers are8128,8177
   where a same-split comparison is legal,8192,8256,8304,8320
   and8330. Use actual supported invocation phases/extents; do not
   add artificial terminal readout or change a route merely to
   make an observation available. Reproduce first divergent state
   domain/word/producer edge with the smallest bounded readback
   that answers the question. Prior shape attribution is method,
   not proof the same projection causes this discrepancy.
3. Restore the actual consumed checkpoint into a fresh session,
   independently finish the identical raw followup, compare both
   against continuing from original root and against full prefill.
   If fork matches source but not fresh, distinguish arithmetic
   replay from state alias or off-by-one. If mismatch appears before
   restore, do not redesign COW. Inspect conv/GDN/KV, position,
   BF16 packing, actual readout/feedback, projection selection,
   recurrence, reduction order and phase-specific kernels only
   where first divergence directs it. No blanket kernel campaign.
4. Qualify a clean exact path if achievable through existing
   provider primitives and compatible arithmetic. Otherwise
   conservatively limit generated-origin restore compatibility to
   proven routes or choose the earlier eligible prefill checkpoint
   / ordinary recompute. Keep same-token match separate from
   arithmetic/replay identity and actual consumed frontier. Carry
   only necessary provenance in original cache compatibility or
   restore admission, no second state store/allocator. Do not
   invalidate safe prefill/branch reuse unnecessarily. Any policy
   change must explicitly preserve stock default and independent
   trusted scopes; refuse unsupported rather than silently bless
   approximate output. Document trade-offs in the owning plan.
5. Repeat the three inherited mismatches, both assistant edit/repeat
   controls and original first turn using actual emitted IDs, then
   test relevant original raw/chat continuation, cancellation,
   eviction and listener stop if affected. Exact outputs/usage/
   finish, complete-domain state and correct cached/model-token
   accounting, no new resource leak. Check affected ordinary
   prompt/coalescing, Auto/disabled and realistic contexts.
   Restore-vs-recompute measured, not synthetic step estimate.
   Assemble current workspace gate including the actual independent
   Nix/CI revision. Only then improve generated-history and partial-
   hit placement; measure memory/slot impact and existing scan
   cost before indexing. No new provider/tier authorization.

## H. Evidence access, preservation, and ownership

All raw previous run directories are ignored scratch, not a promised
permanent artifact store. Reports in docs/ and owning plans preserve
the decisions, measurements, errors, numerical scopes and exact
identity/provenance needed to reproduce. Original runtime bytes
are in signed Git history, not in a second source tree. The latest
historical result inventory has23 actual result/receipt hashes;
during handoff all23 files and receipts were verified on X2:
161 measured requests, completed/graceful/no SIGKILL, returned
sampled272351232B. L5 recovery-summary hash verified against report;
candidate and sparse patch/CLI hashes verified, actual two source
files byte-identical. No new gate/GPU run claimed in this handoff.

Keep needed raw logs/scripts/corpora under their original owners
while the next witness is unresolved; verify current availability
before relying on them. No ignored scratch sweeps or new large
artifact copies merely for documentation. If missing, recover
the relevant exact approved source/prompt/recipe and explicitly
record unavailable evidence rather than reconstructing a fictitious
pass. Read previous recipe archives in model-execution/evidence/
for parked kernel work. The [new reading map](READING_MAP_2026-12-12_HISTORICAL_PREFIX_REUSE.md)
includes every tracked retained record at inspected snapshot plus
public engineering and workload text; older archival reading itself
has not been fully completed. Historical unavailable October sources
remain documented in the master and original register.

## I. Remaining work and ordering

- Active Stage3: decode-origin vs prefill numerical equivalence or
  conservative exact fallback. Then generated-history multi-turn
  improvements and partial-hit learned cadence, actual edit/replay/
  pressure fairness and retained capacity. Measure scan/index cost
  (currently small native bound8); radix/hash only if useful, no
  assumption that an index can recover nonexistent state.
- Stage4 later: independently selectable FIFO/LRU/TTL/time/frequency/
  size/reclaimable-byte/cost-value and measured advanced policies,
  GPU/UMA/RAM/SSD and optional remote. Original authoritative
  continuation vs dispensable prefix distinction; real admission,
  verified copy/retirement, IO/completion/quarantine; no double
  count or speculative reclaim credit.
- Independent cache qualification: actual CUDA and 27B, broader
  real protocol/GPU Realtime, full Long16384:1024, Extended
  and other admitted context/concurrency cells, mixed shapes,
  cold/disabled cost and cached-peer vLLM/SGLang. Long cap256
  guards not full Long target. Keep all missing/unfit/refused/
  measured-loss cells distinct. Branch-specific actual cancellation
  remains an independently open witness where needed.
- Parked kernel goal all original BF16 three models/all workloads
  beat optimized vLLM across TTFT, actual equal-output throughput
  and generation cost. No averaged parity/Short exemption. All
  prior accepted/rejected/untested scopes in previous masters,
  numeric baseline and model-execution TODO; no reactivation
  merely because dated instructions say next.
- Preserve all independent product/dependency/platform/UX/
  programmable/media/distributed/acquisition plans and holds.
  Combined 74705206/84a22f35 build coverage not established by
  historical overlay gate. Historical archive orientation incomplete;
  known lost October records not recreated. No new push or authority.
