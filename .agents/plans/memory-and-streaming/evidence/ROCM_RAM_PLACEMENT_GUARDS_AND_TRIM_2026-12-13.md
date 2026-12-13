# H2b — RAM placement guards and explicit cold trim — 13 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Parent d9267f31, [idle RAM placement](ROCM_IDLE_RAM_PREFIX_PLACEMENT_2026-12-12.md),
[H1 native image](ROCM_NATIVE_HOST_IMAGE_2026-12-12.md) and
[local tiers](../LOCAL_PREFIX_TIERS.md).
Kernel optimization remains parked at6a0bf4eb. Native HIP V2
Reference64, original small BF16 models, admitted R64/page128,
context18432, active/cohort8, original24GiB device/16GiB host.
No source acquisition, new branch/worktree, trust/remote change,
push, new storage authorization or numerical/default change.

## Recovered H2a qualification

Exact signed d9267f31 clean L5. Prior6/13 workspace phases intact.
Recovered CPU-product, serving, native-protocol, native-UI,
acquisition in recovery-gate.log. That attempt reached its650s
deadline during portable-release; recovered only portable-release
and tooling in recovery-portable.log, exit0. All13 H2a phases now
complete; no incomplete phase counted. X2 clean ed7ddaba → exact
d9267f31 by verified L5-authored bundle SHA256
a0bdc0e9ab863b0cd75b1b2309979eb1af50eb3ad61b7872d9fa6ba147e0704a.
Bundle fast-forward command reported leftover cleanup; independent
exact clean HEAD and original idle GPU verified. Original sampled
VRAM268718080B, KFD0/busy0. Unrelated L5 job/staging untouched.

## Exact publication boundaries

Factor the actual post-export demotion and post-Ready restore
publication functions from the existing idle placement path.
No second index/owner, injected state, synthetic Ready, transfer
thread or new scheduler. Actual native export and import run
through H1. Tests then interleave invalidation/replacement/expiry/
cancellation at the precise completed transfer boundary. These are
deterministic real-physical-operation guards, not a claim to have
raced live HTTP listener teardown in the middle of H2D DMA.

- Demotion: revoke original scope after completed export; preserve
  peer scope, do not revive entry. Cancel before publication; retain
  original resident payload and release discarded host image.
  Replace same key; stale payload cannot overwrite replacement.
  Expire using original cache clock; no stale publication.
- Restore: prepare actual private complete Ready into pristine
  destination; revoke/replace/expire/cancel before the same
  synchronous commit function used in serving. All discard Ready
  without publication, with unchanged destination and cache-hit
  counters, exact host charge and occupied original pool counts
  restored; independent peer scope retained except ordinary expiry.
- Final review adds exact exported image identity/frontier check and
  a second cancellation check at demotion publication after physical
  eligibility scan. No change to resident lookup or placement policy.

Original vector pool exhausted using23 retained empty native
snapshots plus the receiving session; all24 vector sets occupied.
Actual idle restore returns miss without consuming/evicting RAM
image, changing binding or leaking transient host/device credit.
Feature-qualified page-pressure arm holds41468 of41472 original
pages, leaving4 for a private import needing192. Actual partial
checkout refusal returns miss, all originally held pages remain,
private vector and partially allocated page owners drop.
Release pressure, same retained host image restores2048, all42
domains and full248320 continuation logits match original canonical
root/continuation. No fake capacity bound or arithmetic.
Both models pass all expanded guards. Initial v1 fixture build
refused partial move of original HipTextAdmission; use Option::take
from mutable fixture parts, then v2 passes. Expanded combined
feature test passes. Prior H1 submitted-write-abort fencing remains
separate evidence; these tests qualify cancellation before semantic
publication and actual prelaunch capacity refusal/retry.
No in-process recovery from unknown physical completion claimed.

## Explicit cold trim witness, not automatic placement

Add hardware-abort-probe + HIP-only diagnostic to retire complete
idle backing sets in original ResidentPool using existing
BackingPlane destructor and ledger. Check selected sets have no
escaped backing owner, decrement actual allocated sets only on
original drop, retain unchanged cold-admitted envelope. No live
lease/page eviction. Diagnostic model entry requires all original
session permits, idle workspace/allocation, no model events,
and existing usable service. Use original allocator memory_cleanup
and fence/retain on uncertain cleanup. This is isolated explicit
qualification; cleanup waits across streams and the backend does
not guarantee any driver-visible release. Not a live worker hook,
not general concurrency authority, no automatic trimming.

Physical test builds actual canonical roots at8192 and16384, exports
RAM image, drops source session/snapshot, keeps independent2048
snapshot pinned. Active-session trim refuses unchanged. Retire
only number of idle pages/vector sets returned by demoted snapshot
(keep preceding idle backing). Verify exact local ledger delta,
pool allocated/idle counters, unchanged host admission, independent
pinned peer all42 domains, actual restored complete state and
continuation all42/248320 exact. All four tests pass.

| Model | Frontier | Pages | Vector sets | Ledger bytes retired | Trim ms | Restore ms |
|---|---:|---:|---:|---:|---:|---:|
|0.8B|8192|768|1|121307136|20.282|45.320|
|0.8B|16384|1536|1|221970432|12.663|62.254|
|2B|8192|768|1|121307136|7.642|27.636|
|2B|16384|1536|1|221970432|12.270|61.045|

OS/driver sample tuple (VRAM bytes, GTT bytes, process Rss KiB).
Before snapshot drop / idle after drop / after actual trim and
allocator cleanup, before restoring either peer or source:

| Model/frontier | Before | Idle | Trimmed |
|---|---|---|---|
|0.8B/8192|2513530880,46755840,767672|2513530880,46755840,767736|2513416192,46755840,638776|
|0.8B/16384|2513416192,46755840,942560|2513416192,46755840,942560|2513416192,46755840,715232|
|2B/8192|4677902336,46755840,795692|4677902336,46755840,795692|4677902336,46755840,666732|
|2B/16384|5728567296,46755840,963156|5728567296,46755840,963156|5728567296,46755840,735828|

Pool accounting retirement115.6875/211.6875MiB exact. RSS sample
decreases125.94/222.0MiB, but allocator-wide cleanup can release
unrelated idle staging and memory mappings. Driver VRAM falls only
114688B on first0.8B8K, zero other arms, GTT unchanged. These
are different overlapping accounting layers on UMA, not additive
or measured net system-wide physical DRAM savings. Original host
image remains admitted throughout trim. Device model envelope is
not reduced. Single cold observations, not allocator/TTFT
distributions or discrete-GPU conclusions.

Decision: retain diagnostic only; do not automatically trim on X2.
Current idle RAM placement frees useful logical pool slots, but
physical trim/reallocation overhead and net DRAM benefit do not
justify a new default. Revisit with measured device/host pressure
and allocator behavior, especially discrete GPU. Distinguish
resident slot pressure, local ledger backing, physical global
admission and OS/driver occupancy. No new memory credit owner.

## Reproducibility

L5/X2 tmp/zg-ram-guards-20261213:
guards.patch first fixture compile refusal; guards-v2.patch SHA256
895350c89838081bf9563feb3aead304941b08a5aea54b28db3e5bd0c7a667ef,
release test bff9ac4806ea3e616e5714285747e9b4023fbb34922480b2c3e1945972906541.
Both ordinary guard processes passed33.27/30.95s, retired268718080B.
Combined patch SHA256
587aa2b9e0554adff153043aab0720aba07b35e09ddf8063141f42996af58e18,
feature test ca26d1df4b1feb88c52d2319df65470693c261e6d425b9656124ee93ff1ebfcf.
Combined expanded guards29.35/37.32s, trim33.48/41.57s, all
retire268718080B exactly, KFD0/busy0. Private-network offline pinned
closure. Logs build-v2.log/run-v2.log/build-combined.log/
combined-guards.log/trim-run.log and per-model logs.
L5 full-gate.log flagged collapsible if from refactor; fix with
let-chain and final publication review noted above. Final patch
SHA256 a38bda9a4170bce07dd6f5ea8336c0dc6823975370d7ae789d095c37b34468a7.
Final gate and physical regression evidence below once complete.
Earlier archival reading remains incomplete.

## Next H2c

Idle-only integration is safe in measured scope. Prior mixed
live host-only arrival replayed entire8K, so a useful next step is
measuring whether limited concurrent promotion reduces that replay
without harming existing decode goodput/ITL. The current whole-image
restore holds per-model allocation guard and runs synchronous copies
and an actual completion barrier. Do not simply block_on this inside
live admission. First measure validation/copy/upload/queue/lock
intervals and decode delay under actual isolated concurrent stress.
Use original scheduler/admission/physical queue and private Ready
ownership; if a parked host-transfer row is justified, keep one
bounded admitted operation, exact scope/entry recheck and cancel/
drain semantics. Resident hits still immediate. Shorten or bound
staging/physical allocation ownership only with actual proof; no new
general transfer daemon or parallel cache registry. Revisit whether
idle-only tier is sufficient for practical initial product before
more complex scheduling. H3 local SSD remains later; no persistence
grant or advanced policy/default change.

## Final exact source regression

Final X2 feature test
7825ae8bdf38dc7e2766a75c53d1609604db6681bcbe6efa70d6e5ada06fd10e,
ordinary CLI
abcedba2db232e3858a32ec1bdd01483817e6857f2af613602dfb2361a5fae23.
Both expanded publication/pressure guards pass again on final
source (18.37/22.66s), exact42 domains/248320 logits. Trim witness
above is from combined patch; final delta changes only serving
publication checks, not trim or native transfer primitive.

Rebuilt ordinary CLI actual8192:128 churn (same frozen corpus,
both original small models, RAM512MiB/total8/soft resident2/LRU).
22/22 exact vs previous RAM candidate and retained disabled
fresh responses, same prompt/IDs/text/usage/finish/wire, same
cached frontiers, per-group model steps and cache report.
Both three demotions/three restores, final3 resident/3 host,
host365352960B, observed2304 idle pages/3 vectors. Medians of
three observed placement hits, not distributions:

| Model | Executed steps | GPU TTFT ms | RAM TTFT ms |
|---|---:|---:|---:|
|0.8B|42575|43.24|64.39|
|2B|42343|64.07|71.27|

Both final guard and HTTP lifetimes retire sampled268718080B,
KFD0/busy0. Logs build-final.log, final-guards.log, final-churn.log
and final-results/churn/*/results.json. All X2 jobs terminal and
acknowledged; exact clean d9267f31 and idle. A1 untouched.

Final combined L5 gate passed source/GPU/CPU/SDK/cache/references/
CPU-product/serving (8/13); native-protocol reached510s deadline.
Recover native-protocol, native-UI, acquisition, portable-release
and tooling on signed H2b checkpoint before H2c changes. Previous
H2a all13 recovered; do not count incomplete H2b phases as passes.
All owned jobs terminal and acknowledged, source-only final patch
reverse-checked. No push. H2b physical guards and diagnostic trim
selected in measured scope; final assembled repeat pending.

Recovered on exact signed3435fd93 before H2c source changes:
native-protocol/native-UI/acquisition/portable-release/tooling all
pass (tmp/zg-ram-guards-20261213/recovery-gate.log, exit0).
All13 H2b workspace phases now complete.
See [H2c live promotion economics](ROCM_LIVE_RAM_PROMOTION_ECONOMICS_2026-12-13.md).
