# H3b — bounded idle SSD prefix placement — 13 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Parent91ffed5f, [explicit SSD image](ROCM_LOCAL_SSD_IMAGE_2026-12-13.md),
[selected RAM promotion](ROCM_SELECTED_RAM_PROMOTION_2026-12-13.md),
[local tier plan](../LOCAL_PREFIX_TIERS.md).
Kernel optimization stays parked6a0bf4eb. H3a exact parent recovered
all13 workspace phases (remaining5 pass). X2 verified L5 bundle
37d2b872..91ffed5f SHA256
858de4bf4651465641bff9a9dedf9009854a1ab8b2d798170696f5912780957e.
Fast-forward reported leftover cleanup after success; independent
exact clean HEAD/idle verified. Current sampled283406336B VRAM,
KFD0/busy0; earlier sample268726272B, no H3b attribution.
No new branch/worktree, source acquisition, remote/trust change,
push, persistent storage/restart authority or kernel restart.

## Selected cold controls

Separate explicit storage authorization from Copy scheduling/retention
arithmetic and authenticated listener scope. CLI/document controls:

- serve.prefix_cache_ssd_directory / --prefix-cache-ssd-directory:
  operator-authorized existing absolute directory, never derived from
  the artifact cache. Operator must select appropriate local storage
  for sensitive data.
- serve.prefix_cache_ssd_mib / --prefix-cache-ssd-mib:
  positive finite quota (1..1048576MiB); absent/zero off.
- serve.prefix_cache_ssd_min_free_mib / --prefix-cache-ssd-min-free-mib:
  positive explicit free-space floor, same range. Positive quota
  requires both directory/floor, explicit Reference64 and nonzero
  RAM retention. A directory/floor without quota is refused;
  explicit zero quota can disable a previously configured path.

Carry the authorization through the original native Qwen load request
and cold route seam; no per-request storage policy. Only qualified
native HIP original small Reference64 route. Existing source router
allows one distinct original model shared by aliases; its single
CachedPrefixes owns one LocalImageStore, opened once before source
load. No process-global file index or independent model/request quotas.
LocalImageStore now holds an exclusive cooperative nonblocking
directory inode flock; its Arc (also retained by each extent's
reservation) prevents a second independent cooperating open of the
same directory, even with a different quota. No lock file, path
registry or host policy change. OS free space and unrelated disk
users still not globally reserved. Extents remain anonymous
O_TMPFILE|EXCL, mode0600, block-rounded charge/preallocation/sync/
actual allocated-data bound/independently retained SHA256; no
named or restart-persistent file. Unsupported filesystem operations
refuse; no named fallback. Final descriptor close can have filesystem
retirement cost; no explicit live disk payload read/write or sync,
not a strict latency guarantee for all descriptor drops.

## One original semantic cache and one idle operation

Add Ssd(ResidentTextSsdImage) to original immutable payload
alongside Resident and Host. No key/index/ACL/expiry/weight change.
Retained host_bytes includes metadata of SSD entries, original
full native RAM image charge of Host; host_entries means actual
RAM-only images. New health placement.ssd object only when opted in:
entries/bytes/metadata_host_bytes, original store reserved/limit
bytes (includes in-flight/retained file owners), spills/restores/
failures. Original RAM restore/demotion and selected counters remain
separate. No physical VRAM/UMA release assertion from occupied slots.

On idle compatible miss, original resident demotion remains first
choice. When resident count exceeds soft target, original logical
headroom exists and no physically useful resident candidate fits
remaining retained RAM quota, consider one cold unpinned Host image
whose actual payload release would make a useful original cold
resident candidate fit. Check both original cache payload Arc and
native host image unique owner, actual disk quota prefilter, original
resident physical eligibility. Select conservatively first original
cold candidate, no exhaustive policy scoring. Release cache lock
before actual spill. Original full image remains retained while
SSD file is preallocated/written/synced and independently admitted
metadata/IO workspace held. Recheck cancellation, original exact
still-retained unique payload, native owner identity/frontier/extent
and logical headroom before same cache replacement; never change
weight/entry/recency/publication generation. Drop original complete
RAM owner outside semantic cache lock. Failure keeps original image.
No chained GPU->RAM->SSD; later idle request may demote next root.
No disk transfer on forced logical eviction or live admission.
Tight disk quota without fitting extent is no-attempt, not error.

Idle exact SSD hit: original owner identity checked; read original
held descriptor with full hash/typed extent/finite/tail validation,
admit complete private RAM image and bounded IO workspace, then
original GPU private Ready. Same original exact entry/scope/expiry
check at synchronous commit, count SSD hit only after actual root
publication. Resident-only fallback if refused/stale/unavailable;
no additional tier operation in that idle admission. Confirmed
Malformed disk content invalidates exact still-retained hit only
(invalidate_hit uses original compatibility/frontier/Arc, no stale
replacement deletion); IO/limit/resource refusal preserves entry.
Unknown GPU submitted failure stays error/fenced, no optimistic
replay. Selected fair-prefill lookup excludes SSD; existing RAM
selection can still use shorter compatible host payload. Ordinary
live request may replay and replace old disk entry with actual
canonical resident root. Original logical eviction/scope/expiry/
shutdown drops file owners, no path sweep. Retained disk metadata
counts against RAM quota, transient full host image/staging against
original physical arbiter. No global disk/host page-cache credit.

## Physical qualification

L5-authored candidate.patch SHA256
3bfa329f6be8cde3e21c768719c51ef5eae9764fa301a8788ff6e46c864e04a5.
X2 release CLI
c72ad2a180b069b37a15867902df42bc49b14bf193cc9f4130ea83a75a28955f,
feature test
262f666c2f24259b43cc791001be3c2540747c9ef94389414a0ac18d719c13a9.
Private-network offline original pinned environment. Both native
small BF16 HIP V2 Reference64 R64/page128 models actual guard
processes pass14.03/18.17s, original2048 root, all42 domains and
248320 continuation logits exact. Reuse original physical fixture
and actual cache publication functions; no invented ready, file
or semantic authority. Actual synced spill then revoke/replace/
expire/cancel; exact original unchanged or invalidated as intended,
no stale publication and original host/disk charges exact.
Actual verified SSD->RAM->private GPU Ready then revoke/replace/
expire/cancel, no root commit or restore count; peer scope retained
except ordinary expiry; original file pinned until final reader.
Real original host arbiter exhausted, idle SSD restore safe miss,
no source mutation or charge leak. Selected live promotion skips
SSD; release pressure, exact actual idle restore, retained disk
owner retired on cache clear/final clone drop. Directory empty,
both processes exact sampled283406336B idle. Test emits existing
HIP_RAM_PLACEMENT_GUARDS_PASS outer fixture label for full-state
continuation plus explicit HIP_SSD_PLACEMENT_GUARDS_PASS.
Not arbitrary mid-DMA/HTTP shutdown race qualification; original
H1 submitted uncertainty guard unchanged. H3a actual disk quota/
corruption tests and exact generic stale-hit eviction are separate
evidence. No direct new corruption injection API into serving.

## Actual three-tier serving setup

Same release CLI for RAM-only, SSD, and insufficient SSD quota
controls. Original frozen numeric-medium8192:128 and Long16384:256
prompts; original model/manifest/tokenizer verified, native greedy
natural EOS, complete provider-bound actual token IDs/commit
observations. Context18432, active/cohort8, one worker, device24GiB/
host16GiB, total logical8, soft resident target2, selected RAM true.
RAM retained quota128MiB at8K,224MiB at16K, sufficient for one
native host image plus two disk manifests. SSD512MiB, explicit
owned directory0700 existing Btrfs SSD-flagged local mount and
1GiB free floor; tight SSD64MiB. No global storage policy change.
Warmup cap8, seven independent cold histories0..6; alternating
original GPU demotions and host spills on idle misses with headroom.
At full8 entries, RAM-only7 resident/1 host, SSD5 resident/1 host/
2 disk. Then idle repeat history0 (disk in SSD arm), history1
(RAM in SSD arm), history6 resident. Finally history0 arrives
after history6 already decoding (actual tail+8 model steps).
Disk payload reads/writes must not occur in live group. Compare
all prompts/IDs/text/usage/finish/wire with own cold and paired
arm, exact actual model-step accounting. No forced output.
All health checks verify logical entries sum and retained RAM/
disk quotas; quiescent original store charge equals retained
disk entries; no named directory entries throughout.

### 0.8B8K

12/12 paired SSD vs RAM-only exact. At full8 entries: occupied
pages5376→3840, 28.57% fewer occupied pool pages (not global
driver VRAM release). Original native host charge121784320B
vs122738688B (includes954368B disk metadata), disk242614272B,
two spills/three GPU demotions. At full logical headroom no
extra spill on repeats. Idle SSD read restores8192, RAM8128,
resident8128. Same actual model work for all idle repeats.

| Request | RAM-only TTFT ms | SSD-enabled TTFT ms | SSD cached | Model steps (SSD) |
|---|---:|---:|---:|---:|
|cold0|2850.11|2855.26|0|8324|
|history0 idle|36.03|153.55|8192|132|
|history1 idle|44.58|55.21|8128|179|
|history6 idle|45.15|45.17|8128|183|
|history0 live arrival|84.11|4380.66|0|8507 pair|

Live group no SSD restore/spill; ordinary replay publishes
resident checkpoint replacing original history0 disk payload,
one remaining disk extent121307136B,6 resident/1 RAM/1 SSD,
4608 occupied pages. Pair work315→8507, intentional trade-off
for freeing resident slots while never reading disk in live
decode; not a universal latency win. Pair wall2.061→6.175s.
Single matched observations, not performance distribution.
Tight64MiB SSD arm12/12 exact vs RAM-only including same cached
frontiers and59090 total model-token steps. No fitting extent:
zero disk bytes/entries/spills/restores/failures; same retained
RAM and resident count. All3 graceful lifetimes retire exactly
283406336B; no named files. Raw tiers-08.log and final-results/
tiers/*08*/results.json, actual lifecycle receipts.

Further model/Long/edit and assembled gate results below.
L5 check.log combined HIP ordinary test compile pass. Source
and GPU phases on candidate pass. Scratch L5/X2
tmp/zg-ssd-placement-20261213 candidate.patch/tgz, build.sh,
guard.sh, run.sh, private.sh, measure.py and logs. Earlier full
historical archival reading remains incomplete.

### 2B8K

12/12 paired exact, same original placement distribution and quota
as0.8B (5 resident/1 RAM/2 disk after fill vs7 resident/1 RAM).
Occupied pages5376→3840. Retained disk242614272B and metadata
954368B, original host total122738688B. No live disk IO.
Cold history0 natural EOS69 output tokens; do not force128.

| Request | RAM-only TTFT ms | SSD-enabled TTFT ms | SSD cached | Model steps (SSD) |
|---|---:|---:|---:|---:|
|cold0|5393.64|5410.88|0|8266|
|history0 idle|45.77|166.08|8192|74|
|history1 idle|112.19|75.30|8128|179|
|history6 idle|66.25|64.72|8128|183|
|history0 live arrival|134.68|8141.99|0|8449 pair|

Live pair work257→8449, wall3.236→10.044s. Ordinary canonical
replay retires matching SSD extent, 6 resident/1 RAM/1 SSD,
4608 occupied pages. Both graceful lifetimes retire283406336B.
Total8K60 measured HTTP requests/five lifetimes,36 paired exact
comparisons (SSD vs RAM both models24, tight vs RAM0.8B12).
Natural termination retained; single observations not latency
distribution. Raw tiers-2b.log and final-results/tiers/*2b*.

Candidate GPU and source gates passed; CPU-only strict Clippy
refused crate-private with_prefix_ssd dead code because native
route compiled out. Make the existing load-request builder
public/documented, no runtime policy/algorithm or physical
change. Visibility-only patch SHA256
e15cc37b3d6167ed5741c9cfdfbfedc02603c8fae4dcebdad9de901391aa3e3f.
Final exact combined source-only patch SHA256
6137c586428c13ce4e980b681a86af7ac789cb25a256ce93cd4ef8f10a3fd185.
Recovery gate validates final source/CPU/SDK/cache/references;
candidate GPU phase is pre-visibility-delta coverage, not a
separate final physical rerun. Final CLI rebuild and suffix
edit comparison planned against same exact source.

### 2B Long16384:256

Both arms12/12 paired exact, same own-cold outputs. Separate235s
budgets for each Long lifetime, no forced generation. Full8 entries
RAM-only7 resident/1 host vs SSD5 resident/1 host/2 SSD.
Occupied pages10728→7656,28.64% fewer occupied pool pages.
RAM-only retained222840832B, SSD224581632B incl1740800B disk
metadata, under224MiB; disk443940864B under512MiB.
Two successful spills/three resident demotions, one disk restore.

| Request | RAM-only TTFT ms | SSD-enabled TTFT ms | SSD cached | Model steps (SSD) |
|---|---:|---:|---:|---:|
|cold0|12544.96|12557.53|0|16507|
|history0 idle|60.11|332.69|16384|123|
|history1 idle|77.39|95.76|16320|159|
|history6 idle|61.84|60.02|16384|262|
|history0 live arrival|156.07|18887.18|0|16769 pair|

History0 natural EOS121, history1 natural EOS135, history6 cap256.
Live pair work385→16769, wall7.155→22.348s; no disk read/write
or sync in mixed group, actual replay replaces disk entry and
retires one221970432B extent,6 resident/1 RAM/1 disk and9192
occupied pages. Same logical capacity; not guaranteed goodput
improvement under mixed load. Both retire exact283406336B.
Total completed tier campaigns84 measured HTTP requests/seven
graceful lifetimes,48 paired exact comparisons (36 8K+12 Long).
Raw long-ram.log/long-ssd.log and final-results/tiers. No global
VRAM/net UMA/physical DRAM release claim.

## Next selected policy work

The initial three-tier policy is useful in its measured scope,
but same total entry limit8 and no spill on forced logical
eviction are intentional; adding SSD alone does not increase
logical history count. Keep defaults unchanged. Compare LRU/FIFO/
TTL with controlled identical capacity, explicit cold/idle and
live arrival mixes, physical occupancy and actual work; separate
expiry, admission, placement and replacement semantics. Use real
owner/reclaimable bytes and recompute value when proposing further
size/time/frequency/scan-resistant policies. Extend logical limits
only after measured bounded-scan/metadata costs and actual physical
admission, not a second index or speculative scoring framework.
Broader live SSD transfer or fresh backing/cohort work remains
later only if justified. No persistent or external store grant.

### Final-source suffix edit

Exact rebuilt final release CLI SHA256
2d6ec7a5df489dbc15cdb5a7b2697f7081e625fc871a81c6b093d06ac084a8ef,
final.patch above, no other overlay. 0.8B8K original history0
suffix rewrite after retained canonical frontier, exact actual
8210 input tokens. Independent cache-disabled fresh lifetime
and SSD lifetime with seven cold histories filling same8-entry
store. Both output128, exact prompt hash, IDs/text/usage/finish/
wire status. Fresh cached0/8337 actual model steps/2840.95ms
TTFT; SSD cached8192/145 steps/154.00ms. Actual one disk restore,
no duplicate semantic entry authority. Two graceful lifetimes
retire sampled283406336B. Nine measured requests including
seven setup requests and two edited responses, warmups excluded.
Total this turn93 measured HTTP requests/nine graceful lifetimes,
49 paired exact comparisons (48 tier +1 edit), two original
physical guard processes. All X2 owned jobs terminal/acknowledged;
exact clean91ffed5f, KFD0/busy0, original idle VRAM and empty
owned-extents directory. A1 untouched.
Raw final-build.log/edit.log/final-results/ssd-edit, final CLI
source hash and lifecycle/actual token receipts preserved.

Final exact-source gate-recovery passes source/CPU/SDK/cache/
references, exit0. LocalImageStore exclusive ownership and
corruption tests and generic exact stale-hit invalidation pass.
Candidate GPU phase passed before visibility-only correction;
final CLI rebuild/edited witness passed on corrected source.
Final gate-b attempts CPU-product/serving/tooling within remaining
bounded turn. Final status below.

Final gate-b reached110s deadline during CPU-product tests;
no completed phase in that attempt. Exact final-source5/13
(source/CPU/SDK/cache/references) pass, plus candidate GPU pass
before the documented visibility-only delta, final ordinary
release CLI and exact edit witness. Recover final GPU,
CPU-product, serving, native-protocol, native-UI, acquisition,
portable-release and tooling on signed checkpoint before next
policy changes. Do not count incomplete/older phases as exact
final-source passes. All owned jobs terminal and acknowledged.
No push, no default enable or kernel restart.

## Signed H3b final gate recovery

All13 exact final-source workspace phases now pass on8388dd84.
Previous final-source5/13 plus recovered GPU/CPU-product/serving/
native-protocol/native-UI/acquisition/portable-release/tooling, exit0.
Both hosts verified at the signed source before policy measurement.
L5 logs `tmp/zg-ssd-placement-20261213/gate-recovery.log` and
`tmp/zg-tier-policy-20261213/h3b-gate.log`. No source correction.
Independent audit and following matched policy work:
[Three-tier retention policy](ROCM_THREE_TIER_POLICY_2026-12-13.md).
