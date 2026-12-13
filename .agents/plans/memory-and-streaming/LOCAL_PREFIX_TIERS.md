# Local prefix tiers — staged implementation

Owner: existing serving + memory owners. 12 Dec 2026.
Continuation of [prefix reuse and retention §4](../serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md#4-better-eviction-and-retention--per-tier-policy-and-economics)
and [elastic residency §5](ELASTIC_CONTEXT_AND_RESIDENCY.md#5-tiered-state-cache-and-configurable-storage-providers).
Kernel optimization remains parked at6a0bf4eb. This is the next
implementation order, not authority to enable persistent storage, widen
numerical/provider eligibility or change the current defaults.

## Scope and constraints

Keep the practical resident cache, exact semantic index, model-local
scope, original resource/lease/session authorities and FIFO/LRU
policies. Improve placement first with local RAM; SSD and other
policies follow measured economics. The current <=8-entry scan is
sufficient at admitted resident scale. See the qualification report
for measured CPU cost; revisit indexing when a larger lower tier
actually changes lookup cost or branching behavior.

A reusable prefix is dispensable, not an authoritative parked session.
First qualify only in-process same-model native HIP Reference64
canonical full64 prompt roots with paged128 geometry, original small
BF16 models. Do not export private decode completion roots, sampler
state, request or output state. No new persisted format, external IO,
cross-process restore, encryption/secret management or network grant.
Host spill starts explicit/opt-in under the existing host admission;
resident-only behavior and existing Auto defaults remain unchanged.

### Measured starting geometry (X2)

Both original small models' admitted resident preparation has
131072-byte physical K/V pages and 20643840-byte vector sets.
Observed drained inventory per independent canonical root:

| Frontier | Occupied K/V pages | Page backing MiB | Vector set MiB | Total native backing MiB |
|---|---:|---:|---:|---:|
|8192|768|96|19.6875|115.6875|
|16384|1536|192|19.6875|211.6875|

This is unique-root physical backing, not serialized bytes, host peak,
or guaranteed reclaim credit. Related roots may share pages; copying a
second root into RAM may cost bytes without releasing any device
backing. 16K evidence here is2B; no new 64K geometry or fit claim.
UMA shares underlying DRAM: separate device/host budget labels cannot
manufacture extra physical memory. Measure actual placement/retirement
and account overlap before selecting a default.

At 8K previous measured median fresh/retained TTFT ~2905/39ms (0.8B)
and5324/50ms (2B); these establish a large recompute margin, not a
measured host transfer rate. At16K the later independent edit
fresh TTFT ~12362ms. Restore economics must include actual copy,
validation, admission, queueing and publication; amortize spill only
over real reuse. Never spend transfer cost just to improve a hit-rate
counter.

## Existing implementation seams

- `ResidentTextSnapshot` wraps the original `ResidentSnapshot` and
  reader scope; the model-local cache stores its Arc. Existing typed
  `ResidentTextStateIdentity` describes the actual prepared program,
  numerical and state geometry. `ResidentSession::fork_shared_prefix`
  accepts same-model immutable roots only into a pristine destination.
- `ResidentSnapshot::read_domains_retaining` already enumerates typed
  vector/KV planes, validates frontier, extent, finite values and zero
  inactive tails, submits real read-only flight and retains completion
  owner. It reads all backing then expands active elements to f32 for
  diagnostics. Do not use expanded data as the host cache representation.
  `ResidentPagedKvDomain::snapshot_planes` exposes native K then V
  page order, typed layout and valid extent; original table/lease/geometry
  checks remain the sole authority.
- `resident_text/checkpoint.rs` demonstrates bounded host reservation,
  validation, `ResidentInitialization::upload_owned_into`, real completion
  and `publish_initialized_replacement` under the original authority.
  It is restricted to native contiguous F32, with whole-plane staging.
  `ResidentModel::allocate_uninitialized_state` deliberately rejects
  hybrid storage; it cannot be reused blindly for paged restore.
- Hybrid pool and paged state owners already allocate vector sets and
  page leases. `allocate_hybrid_initial_state` is the existing vector
  checkout/domain construction template; `ResidentPagedKvDomain::empty_for_contract`
  binds original geometry. `fork_for_append(frontier)` on an empty
  private table checks full capacity and obtains exact new pages from
  the pool in one plan (no prior COW). Investigate reusing that plan and
  its initialized-candidate check for import, not a model forward or
  repeated append-copy chain. No new unpooled pages, externally
  constructible binding or second allocator.
- `reclaim_prefix_slots` uses `prefix_pressure_victims` and original
  pool-fit observation; eviction order is not a guarantee of physical
  credit. Preserve real retirement and one bounded retry.

## H1 — native committed snapshot transfer primitive (physical first)

1. Derive the ordered native plane/page extent from original immutable
   domain requirements and current canonical snapshot. Factor common
   enumeration with diagnostics only if doing so removes duplication
   cleanly; keep diagnostics unchanged. For initial same-process
   witness, preserve exact full page bytes including verified zero
   tail and native vector planes, no f32 expansion, compression or
   layout conversion. Store an immutable validated host image with
   frontier, actual model identity and scope provenance; no usable
   GPU lease or old RootBinding in that image. It owns admitted
   host bytes/metadata through the existing budget; source owner and
   transfer staging remain pinned through actual completion.
2. Price destination host bytes and metadata before copy. Preserve
   native per-plane/page representation, not a flattened whole-context
   copy. For the first explicit witness it is acceptable to admit one
   complete native-image transfer with its actual full staging peak
   through the existing read/initialization operation; do not call
   this bounded-chunk staging. Check ownership of returned bytes and
   host reservation lifetime; moving a raw Vec must not drop its
   credit. Retain original source through uncertain submission.
   No allocation or I/O under cache/global management lock.
3. Import into a private fresh candidate using existing vector and
   page pool checkout, exact table geometry and valid extents. Validate
   compatible prepared owner, numerical profile and canonical frontier
   before allocating. Use existing initialization/ready completion and
   sole `SessionAuthority::begin_validated_replacement` publication;
   invalidate derived state. `publish_initialized_replacement` checks
   one actual Ready's ordered lease/allocation-generation coverage of
   all candidate domains. Preserve that check for the first witness;
   do not synthesize or weaken Ready to permit chunked transfers.
   If whole-image staging is too costly for H2, qualify bounded
   cohort transfers with original complete-coverage authority first.
   Do not reuse source binding or publish partial/incomplete tables.
   Hold all image/transfer owners until physical completion even if
   cancelled. Failure leaves the destination unchanged and the
   dispensable host image can be dropped.
4. Qualify explicit roundtrip with original native HIP0.8B/2B; compare
   all42 domains and full248320 logits against independent same-canonical
   replay and original fork. Start2K, then8K/16K including full and
   partial physical page boundaries. Test actual refused capacity,
   cancelled/failed transfer and wrong identity/extent/scope. Drop
   source GPU snapshot before rehydrate in one arm, check actual page/
   vector pool ownership and exact final device/host retirement.
   Measure source/destination/staging peak, elapsed transfer and
   verification, not just copy microbenchmarks. Existing physical
   qualification helpers; no new generalized state framework.

H1 exit: original model can reproduce a canonical committed prefix
from admitted host bytes without a live source device root. Explicit
operation only. No transparent tier or policy change until qualified.

### H1 measured result (12 Dec)

[Physical report](evidence/ROCM_NATIVE_HOST_IMAGE_2026-12-12.md).
Explicit native image implemented using the original typed readback,
pool checkout, private append plan, owned upload and complete Ready.
Both original small models six frontiers2048/2112/8128/8192/16320/
16384, all12 roundtrips exact all42 domains/248320 logits. Source
GPU roots dropped before restore. Original host refusal, nonpristine
and cancelled destination unchanged; old model retires while host
image lives, replacement refuses; submitted unknown writes retain
image/staging and fence, both physically retire. No serving callsite.
Physical image identity is not scope or canonical-prefix authority;
H2 uses the original cache key and source publication boundary.

At16K restore51–53ms versus original independent prefill7.5/12.3s,
export68–71ms. At8K restore25–28ms. Host retained charge116.143/
212.518MiB at8K/16K, plus transient233.195/426.695MiB. This is
explicit whole-native-image staging, not a chunked spill. The
physical readback/initialization owner must retain the peak through
actual completion. Pool-idle is not retired VRAM. No new default,
persistent storage, broader model/provider claim or live parking.

## H2 — bounded RAM placement in the existing cache

Keep one semantic entry and one compatibility/scope namespace; a
placement-aware immutable payload may own a resident snapshot, a
verified host image, or temporarily both during an admitted move.
Avoid a second index/retention registry. Define effective separate
resident and host quotas without extending the existing logical
unbounded history count; admit actual host metadata/backing and
in-flight bytes. Begin with one optional small bounded host capacity,
same LRU/FIFO and idle expiry. Exact controls and telemetry belong
to existing serving SDK/runtime config. No new global daemon.

Use bounded cold operations, not mandatory per-token callbacks. First
demote a cold eligible cache-only resident root at a safe boundary,
if host quota and original physical victim economics warrant it.
Transfer retains source; verified destination is published only if
entry and scope/generation remain current. Drop resident reference
then verify actual original-pool credit; active readers may prevent
retirement. Do not spill every logical eviction, demote a shared root
that frees nothing, or wait on storage while holding the cache lock.
No extra authority over live session state.

Host hit chooses restore versus recompute using observed costs.
Promotion is a private admitted replacement; grant no hit until actual
successful restore. Cache miss on unavailable/corrupt/stale host state.
Preserve scheduler fairness and bounded cancellation/pressure; a
cancelled waiter cannot cancel other valid use. Recheck revocation
and tier drain generation on completion. Start with single bounded
transfer operation using existing completion/operation owner; extend
concurrency/single-flight only where measured need exists.

H2 initial slice: keep the current total logical cache entry limit,
resident-only defaults and qualified Reference64 canonical publication.
Explicit host byte quota (zero/disabled by default), no new logical
index. Distinguish retained host budget from transfer peak; begin
with at most one in-flight image operation. Choose a cold cache-only
victim at the existing pressure boundary using original physical
lease/pool eligibility; never hold the cache lock during export/
restore or spend credit until original backing actually becomes
available. A source-level promotion must preserve the original
scope and entry publication, grant no hit until the exact private
session replacement succeeds. If asynchronous placement integration
or staging peaks require a separate bounded slice, qualify that
before making any automatic policy claim. The H1 cold import holds
the original per-model allocation guard through completion; measure
or safely shorten that ownership boundary before claiming decode
fairness during host transfers.

The existing worker's ExecutionAdapter::restore_prefix and cache_prefix
hooks are synchronous (initial row open and first-prefill refresh),
and SourceText::reclaim_prefix_pressure sits inside the original
preparation/retry boundary. Do not hide whole-image async IO in a
cache lock or unconditional block_on on these hot worker paths.
First design a bounded placement operation at the existing admission/
scheduler ownership boundary; preserve resident lookup fast path and
publication-triggered refresh. Measure a synchronous explicit cold
qualification separately if useful, not as automatic serving fairness
evidence. Avoid a second cache registry or general IO scheduler until
the actual bounded operation needs one.

H2 exit: same frozen repeated/edited histories, mixed unrelated churn,
scope rotation, pressure and cancellation; compare resident-only,
RAM-enabled and disabled, actual work avoided, TTFT, byte budgets,
copy overhead, physical credit, peak and retirement. Do not promote
RAM automatically on X2 merely because the logical device cap is
full. Default changes require real benefit and appropriate hardware
qualification.

### H2a — idle admission placement, 12 Dec

[Measured idle RAM placement](evidence/ROCM_IDLE_RAM_PREFIX_PLACEMENT_2026-12-12.md).
Keep default resident-only; opt-in retained RAM MiB and soft resident
entry target within existing total logical bound. One transfer per
idle admission on original single source worker; live rows only
resident lookup/replay. Select independent physically eligible cold
root on an idle miss with spare logical entry/weight; revalidate
exact current entry, quota and eligibility after native export.
Host hit uses private Ready then exact current scope/entry check
and original commit under cache lock. No transfer under cache lock
or unconditional live-worker block. Initial 8K both models22/22
exact vs earlier fresh/resident, same executed work; three demotions
and three restores each, observed occupied pages2304 vs4608.
This is not actual driver-memory reduction or full H2 acceptance.

### H2b — physical publication guards and cold trim, 13 Dec

[Full H2b evidence](evidence/ROCM_RAM_PLACEMENT_GUARDS_AND_TRIM_2026-12-13.md).
H2a all13 workspace phases recovered. Actual native export and private
Ready publication interleavings qualify revoke/replace/expire/cancel
on both small models, no stale root or hit, unchanged destination
and original host/pool accounting. Actual24-vector and41472-page
pool pressure (only4 pages available), transactional refusal and
exact retry all42 domains/248320 logits. Final demotion rechecks
image identity/frontier and cancellation at publication.

Explicit isolated diagnostic trim of original returned idle backing:
8K/16K native115.7/211.7MiB retired from local ledger, pinned peer
and restored full state/logits exact. Trim7.6–20.3ms, restore27.6–62.3ms.
Observed RSS falls125.94/222MiB, driver VRAM ~unchanged, GTT unchanged.
No reliable net UMA DRAM or global admission credit; do not enable
automatic trim. Keep cold diagnostic gated; no live worker cleanup.

### H2c — live promotion economics and immutable upload, 13 Dec

[Full H2c measurements](evidence/ROCM_LIVE_RAM_PROMOTION_ECONOMICS_2026-12-13.md).
H2b final5 workspace phases recovered, all13. Isolated blocking
live-admission probe, no production enable, both small models8K and
2B16K, 33/33 paired exact. Live promotion avoids8K/16K prefill
and improves incoming TTFT from4.38/8.15/17.97s to0.12/0.18/0.24s,
leader commit p95 improves but worst gap increases (up to154ms
at16K). Original first16K import101ms vs49ms warm backing.
Allocation/validation and copy/write dominate, not physical queue.

Small immutable native host image improvement selected: keep
original validated independent backing as shared Bytes, avoid
second numeric scan and eager whole-plane host copy at import.
Revalidate actual owner/destination layout/extent/Ready, retain
same host/staging admission and completion/quarantine owners.
Both models physical8K/16320 exact42 domains/248320 logits,
restore~10ms/18–19ms; pressure/publication and submitted-abort
guards pass, all13 exact-source workspace phases. Live probe
8K physical17–25ms fresh/10ms warm, reduced single-gap cost
but no live scheduling claim. No numerical/default change.

### H2d — selected fair-prefill RAM promotion, 13 Dec

[Physical and serving evidence](evidence/ROCM_SELECTED_RAM_PROMOTION_2026-12-13.md).
Separate explicit live-promotion opt-in, false/default preserves
idle-only RAM. One actual attempt in already selected pristine
scoped prefill work after decode priority, bounded to16384 tokens/
224MiB native payload. No live demotion, no new backing: actual
idle-only checkout policy enforced in original page/vector pools
and preflight under original allocation authority. Safe refusal
runs ordinary prefill; successful actual Ready publication consumes
one quantum, private tail next round, cached counts only after
commit. No new worker, physical slot or cache owner.

Both small models physical2K exact42 domains/248320 logits;
4 idle pages despite41268 fresh-capacity pages refuses unchanged,
successful retry no newly allocated backing. Existing real
publication/pressure guards pass. 8K matched pairs30/30 exact,
first no-idle refusal, second8128 hit, model steps8496→368.
0.8B multi13/13 exact, one selected restore8192, other replay,
steps16817→8625. Lower sustained decode p95 with remaining
possible individual gap; not hard ITL bound or universal fairness.
2B Long15/15 exact, first refusal, later16320 hit steps16736→416,
TTFT18.79s→272ms, leader p95 67→30ms; max69→76ms.
All13 H2d workspace phases recovered on37d2b872.

Keep this initial bounded path. Do not default-enable, promise
all host hits or expand fresh allocation/parallel transfer.
Further bounded private allocation/transfer cohorts and multiple
eligible host rows are later measured improvements if coverage/
tail latency warrant them. H2d final assembled gate13/13 recovered;
continue H3 using existing semantic owner and opt-in admission.
No detached worker, second cache/queue or increase in physical slots.

## H3 — local SSD, then measured advanced policies

After native host image + placement owner proven, add opt-in bounded
local SSD consumer with exact typed extent/manifest integrity, unique
immutable publication, owned orphan cleanup, minimum free space and
explicit expiry/deletion. Use existing verified storage primitives
where compatible, not model cache paths or last-rename-wins persistence
as a shared-object authority. Reuse native image transfer and one
logical cache record; host staging must remain bounded. Local-only
before external provider, no persistence implied by RAM grant.

### H3a — explicit anonymous native local image, 13 Dec

[Physical and integrity report](evidence/ROCM_LOCAL_SSD_IMAGE_2026-12-13.md).
Linux-only explicit local image store: held authorized directory,
one block-rounded quota owner shared by clones, pre/post fstatvfs
free-space floor, actual preallocation/write/sync, require regular
unlinked inode and allocated data blocks within retained quota.
Anonymous O_TMPFILE|EXCL mode0600, final descriptor close retires
file before quota; no named path/orphan scan/restart persistence
or secure erasure. Reuse existing checked checkpoint SHA256
payload writer/reader, original named checkpoint unchanged.
Retained expected digest and typed manifest independent of disk,
bounded128KiB IO workspace admitted separately. No disk-derived
allocation sizes or external image constructor.

Native opaque host image -> SSD -> fully verified admitted RAM
image -> existing GPU private Ready and publication. Original
live service-generation identity mandatory, no canonical scope
authority inferred. Both small models5 frontiers2K/8K/16K,
10/10 exact42 domains/248320 logits; final allocated-block guard
4/4 exact8K/16K and actual two16K files443940864B under512MiB
quota, third safely refused. Original owner replacement refused,
actual host-pressure/cancel and final disk owner retirement.
Retained16K host charge212.5MiB→0.83MiB metadata, disk211.7MiB.
Advised verified read~154ms plus GPU~19ms, independent prefill
7.5/12.3s; not cold-media guarantee or serving TTFT. OS page
cache and filesystem metadata/COW distinct accounting. No
net UMA memory claim. No SSD serving integration yet.

### H3b — bounded idle SSD placement, 13 Dec

[Physical and serving evidence](evidence/ROCM_IDLE_SSD_PREFIX_PLACEMENT_2026-12-13.md).
H3a all13 workspace phases recovered. One explicit shared store
for original source aliases, exclusive cooperative directory
inode lock, no duplicate store opens or lock file.
Use one explicit shared LocalImageStore per configured storage
capacity (not separate quota instances for requests/models).
Operator-authorized directory, byte quota and minimum free floor;
zero/default no SSD. Third opaque payload in original semantic
cache, retained disk metadata charged as RAM, no second index.
One idle operation at a time: spill cold eligible host image
when RAM quota pressure and original logical headroom justify,
exact entry/scope/expiry/cancel recheck after synced write,
drop original host outside lock. On failure keep original.
No chained unbounded GPU->RAM->SSD or spill on forced logical
eviction, no live disk IO. On idle disk hit materialize fully
verified admitted host image, original private Ready and exact
entry/scope commit; count hit only after publication. Safe
capacity/stale/corruption fallback, invalidate only matching
confirmed corrupt payload. File owner drops on existing eviction/
expiry/scope/shutdown, no path sweep. Unknown submitted GPU work
remains fenced. Selected live promotion stays RAM-only.
Both models actual post-sync/Ready revoke/replace/expire/cancel
guards, host pressure refusal and selected SSD skip, exact retry
42 domains/248320 logits. Both8K paired24/24 exact, tight SSD
12/12 exact. At full8 entries7 resident/1 RAM→5 resident/1 RAM/
2 SSD, occupied pages5376→3840, idle SSD TTFT154/166ms.
Live disk-only arrival replays and retires replaced disk file.
No extra transfer on live path or strict drop/ITL bound.
2B Long12/12 exact, occupied pages10728→7656, idle SSD333ms;
Final-source suffix edit8192 reused/145 steps vs8337 fresh,
exact output. Final gate evidence in report.
All13 final-source H3b workspace phases recovered on8388dd84.
Broader coverage/physical allocation/transfer cohorts only as
measured follow-up; no persistent or external store.

### H3c — practical replacement and expiry measurements, 13 Dec

[Measured policy comparison](evidence/ROCM_THREE_TIER_POLICY_2026-12-13.md).
Same six logical entries, host128MiB/SSD512MiB, resident target2.
Both small models8K LRU/FIFO20/20 paired exact; LRU preserves8192
tokens on a touched history through eviction pressure, FIFO misses;
8192 fewer executed steps and final3840 vs4608 occupied pages.
Idle TTL actual61s hold vs off, both small models;18/18 exact,
lazy access expiry, disk charge drops on first replay, no sweeper.
Mixed live/idle22/22 exact; LRU selected RAM attempt refused on
both models, FIFO no attempt, same replay work. Total60/60
matched exact; keep LRU/FIFO/TTL choices.

### H3d — measured competing tier frontiers, 13 Dec

[Physical comparison](evidence/ROCM_TIER_FRONTIER_COSTS_2026-12-13.md).
Both models8K/16320, same actual scoped canonical state, three
samples per path at64/128/256/512/1024 delta;180/180 full logits,
60/60 complete state exact. Shorter resident64 wins all four
scopes, longer SSD512+ wins all. Narrow context-dependent margins
at128/256; no universal crossover or HTTP TTFT claim in H3d.

### H3e — conservative idle tier selection, 13 Dec

[Candidate and qualification](evidence/ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md).
H3e accepted in measured scope; both small models188 logits/68 full states exact; physical guards both pass; HTTP12/12 exact, TTFT146.8→63.8ms and160.4→130.7ms; one aligned64-token replay avoids SSD restore. No default or kernel change.
After complete gate, measure size/reclaimable-byte/recompute-value
placement and replacement before broadening.

Compare same physical capacity and real reuse under LRU/FIFO/TTL first.
Only then test size/reclaimable-byte and recompute-value policies,
frequency/admission/scan resistance, and optional adaptive algorithms.
Separate replacement, expiry, admission, placement and physical safety.
No new scoring framework or exotic default without measured gain.
Parked authoritative sessions, process restart and cross-device
migration are later distinct contracts.

### H4 — heterogeneous pressure and feasible local placement, 13 Dec

[Measured comparison and accepted fix](evidence/ROCM_SIZE_AWARE_PLACEMENT_2026-12-13.md).
Both original small models, mixed LRU/FIFO26/26 exact, LRU saves16384
steps at equal capacity. Eight physical arms compare cold-order group
and sufficient singleton with actual shared/pinned backing. Independent
singleton needs320 replay vs254; shared surviving ancestor needs192.
Reject universal size or fewest-victim preference; keep original
pressure selection and post-retirement fit/retry.

Idle SSD spill selection filters actual resident host-image prices by
remaining host capacity plus one eligible unique host payload, preserving
cold order and the original physical retirement proof. Oversize root
cannot hide a feasible later one. 20/20 paired exact, same executed
steps, same six entries, occupied pages3168→2412; more retained RAM/SSD,
one additional spill/disk restore, <1% single-trace wall cost. Both
physical guards and all13 workspace phases pass. Not a VRAM release,
net UMA saving or general replacement/default change.

### H5 — bounded recompute-value retention, 13 Dec

[Measured result](evidence/ROCM_RECOMPUTE_RETENTION_2026-12-13.md).
Explicit resident-only Reference64 policy uses surviving compatible
frontiers and bounded sufficient victims; real independent/shared/
vector replay254→254,254→192,128→64. Original fit/retry/retirement.
Both models84/84 exact,23488 fewer steps vs LRU with peak occupied
4704→5376 pages. No net memory saving. Short-hot scan misses expose
one-revisit limitation; keep original defaults. All13 gates passed.

### H6 — bounded reused-segment protection, 13 Dec

[Measured scope](evidence/ROCM_PROTECTED_RECOMPUTE_RETENTION_2026-12-13.md).
Explicit resident Reference64 `recompute-protected`, actual successful
restore protects at most half of entries; new reuses age coldest
protection. Real hot-short vector-pressure384→320, original guards.
Both models150/150 exact, first21 saves2048 vs H5, peak occupied
5376→4704 pages. Full25 phase shift +5120 vs H5 from later-reused
scan miss. No universal improvement or default/tier change.

### H7 — publication-aware aging, 13 Dec

[Measured scope](evidence/ROCM_AGED_RECOMPUTE_RETENTION_2026-12-13.md).
Explicit resident Reference64 `recompute-aged` uses existing protection
and newest-half recency; age after admitted publication and actual reuse.
Stale-pressure384→128, recent protection unchanged, exact retry/pinning.
Strict rejection screen448→512/four refusals rejected.
Both models232/232 exact, first25 -8192 vs H6/full29 -3072 vs H5,
peak occupied5376→4704 pages, later D misses. All13 gates pass.

### H8a — independent tier economics and nearby RAM, 13 Dec

[Measured scope](evidence/ROCM_NEARBY_RAM_RESTORE_2026-12-13.md).
Existing opt-in idle SSD8192..16320/64 tries compatible resident then
RAM, private Ready and original fallback. Actual342 logits/114
states exact, original/new guards, targeted28/28 pairs; +64 steps,
SSD restores3→1, first/repeated E faster. More occupied backing,
lower SSD charge, no net memory saving. Mixed6 LRU/FIFO controls and
candidate LRU no useful tier movement after full logical cache;
combined144/144 paired,230 requests/ten lifetimes, all13 gates.

### H8b — survivor-aware full-cache placement, 13 Dec

[Measured scope](evidence/ROCM_FULL_CACHE_PLACEMENT_2026-12-13.md).
Original FIFO/LRU one-insertion survivor view; no early eviction or
credit. Actual4 arms,192 reusable pages/one vector, six exact
restores; imminent export refused and spill skipped. Mixed6 both
models144/144 paired,144 new requests/six lifetimes; unchanged
work, peak4704→4608 occupied pages, RAM0→2/SSD0→3 restores.
Hot-short TTFT cost; no net UMA claim. Nearby8 unchanged.
All13 gates, original defaults.

### H8c — reuse-aware tier placement, 13 Dec

[Measured scope](evidence/ROCM_TIER_PLACEMENT_VALUE_2026-12-13.md).
Original reuse Boolean and singleton reusable backing rank, no
logical order change. Optional SSD spill excludes reused RAM.
Eight actual ranking arms and original guards. Rank-only58/58
screen rejected; refined144/144 exact, same work/peak4608,
RAM2→5/SSD3→0, later F faster with higher final GPU occupancy.
Nearby8 work preserved, all13 final gates. Original defaults.

### H8d — successive-admission spill screen, 13 Dec

[Measured negative](evidence/ROCM_SUCCESSIVE_ADMISSION_SPILL_SCREEN_2026-12-13.md).
Two-admission horizon physically passes,144/144 exact, all13 gates;
mixed and nearby placement/work unchanged, same unused LRU spill.
Reject more restrictive selector; H8c runtime retained.

### H8e — repeated idle RAM restore promotion, 13 Dec

[Measured scope](evidence/ROCM_REPEATED_IDLE_RESTORE_2026-12-13.md).
On the longest direct idle RAM hit with prior successful placement
reuse, try to retain the committed session snapshot. Charge reader
metadata, share immutable backing, then recheck the exact payload,
scope, frontier, identity, cancellation and pins under the original
owners. Change placement only. A refusal leaves the valid row alone.
No extra GPU checkout, upload, demotion, spill or quota credit.
Selected live RAM, nearby fallback and SSD restore unchanged.
Both models: 8K restores 8→2, hits 3–8 faster, at +768 occupied
pages and one vector. Mixed later displacement and nearby backing
costs remain. Exact independent continuation/COW, 166/166 HTTP pairs
and all 13 gates.

### H8f — optional SSD spill value, 13 Dec

[Measured scope](evidence/ROCM_IDLE_BACKING_SPILL_VALUE_2026-12-13.md).
Use the same singleton lease coverage and H8e rank. Only for
optional SSD spill, decline if idle pages **and** vector sets
already cover the preferred target's gain. Neither fresh capacity
nor a future demotion counts as idle. Unchanged actual admission,
revalidation and retirement. Mixed LRU avoids one write, three
demotions and two RAM restores. Nearby and useful full-cache
spill preserved. 166/166 plus 58/58 pairs exact, all 13 gates.

### H8g — direct GPU→RAM export value, 13 Dec

[Measured scope](evidence/ROCM_DIRECT_EXPORT_VALUE_2026-12-13.md). After the ordinary
survivor ranking selects a RAM-eligible root, defer its export only
if logical admission would displace an entry, its full page span
exceeds the prompt's and the current pool can fit the first append.
No alternate transfer, forecast credit or reservation. Retain actual
physical retry, ownership and publication rules. Faster short misses
at the cost of two more mixed LRU uploads and earlier backing growth.
Independent tier eviction, admission and parked continuations remain open.
