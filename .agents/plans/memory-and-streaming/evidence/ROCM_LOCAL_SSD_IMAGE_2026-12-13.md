# H3a — explicit anonymous local SSD native images — 13 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Parent37d2b872, [selected RAM promotion](ROCM_SELECTED_RAM_PROMOTION_2026-12-13.md),
[immutable host upload](ROCM_LIVE_RAM_PROMOTION_ECONOMICS_2026-12-13.md),
[H1 native image](ROCM_NATIVE_HOST_IMAGE_2026-12-12.md),
[local tier plan](../LOCAL_PREFIX_TIERS.md).
Kernel optimization parked6a0bf4eb. H2d final5 workspace phases
recovered on clean signed parent (all13). X2 exact verified
L5 bundle bdfe56b0..37d2b872 SHA256
4f03e99779eab07e236f360ed668b5c69dfb87d89ccb1c349b159190709ecc05;
fast-forward reported cleanup leftovers after success, independently
verified clean exact HEAD/idle. Current sampled268726272B driver
VRAM, KFD0/busy0 (prior sample268718080B; no attribution to H3).
No new branch/worktree, remote/trust change, acquisition, push,
kernel restart or live/automatic SSD placement.

## Explicit first storage contract

Reuse existing checkpoint checked-stream hashing, not its named
last-rename-wins publication contract. Factor the exact bounded
SHA256 payload writer/reader into checked_payload; original named
checkpoint keeps same 32-byte trailer, exact extent, atomic write
and public feature gate. Original checkpoint tests retained.
New Linux cache-feature local_image module has no model policy,
semantic key, index, GPU or external checkpoint importer.

LocalImageStore is an explicit cold physical owner with a pinned
directory descriptor, finite block-rounded byte quota and required
positive minimum free-space floor. Open final directory component
without symlink traversal; caller explicitly selects authorized
directory and filesystem. No implicit model-cache location or
automatic directory creation. One cloneable store owns quota for
all in-flight/retained extents; clones share admission. Separate
store opens do not coordinate; serving must create/share one
authoritative store per configured capacity, not per request/model
against the same advertised total. Quota is checked before file
allocation; fstatvfs available space minus minimum floor checked
before preallocation and again after sync. Actual fallocate,
write, exact length, sync and filesystem-reported data-block
bound required before publishing. OS free-space samples and
filesystem block reports are not a global disk reservation
against unrelated writers, filesystem metadata/COW overhead or
kernel page cache. No unpriced named staging files.

Use Linux O_TMPFILE|O_EXCL|O_RDWR|O_CLOEXEC mode0600 in the held
directory; EXCL prohibits linking the anonymous inode. No fallback
to named files on unsupported filesystems. Each extent owns the
actual descriptor, exact payload length, expected SHA256 digest
independently retained in process memory, and original quota
reservation. Require regular unlinked inode and allocated data
blocks <= reserved logical block-rounded extent after sync.
No public mutable file, pathname reopen, file registry, scan,
last-rename-wins or external digest constructor. Close actual
descriptor before returning charge; errors and final owner drop
retire only that inode. Process exit closes descriptors, so
no crash orphan path or startup sweep is needed. This is local
transient spill, not restart persistence, cross-process import,
encrypted-by-application storage or secure erasure. Operator must
select an authorized local filesystem for sensitive state.

Read from original pinned descriptor via existing positional
reader (independent cursor), exact bounded payload length and
full independently retained digest before returning decoded
value. Typed metadata is not parsed from disk. No attacker-
controlled extent/count allocations. Digest detects corruption,
not arbitrary hostile access to live process memory. Separate
fixed128KiB IO workspace admitted by caller before IO, 64KiB
stream buffer and hash/control overhead. New GPU API holds
metadata/source host charge; no disk operation in serving yet.

## Native typed image

ResidentTextHostImage::store_on_ssd takes explicit store and cancel,
preserves original immutable image until actual file sync and
publication. Reserve metadata-only host charge using same
metadata_bytes(count), plus bounded128KiB IO workspace. Retain
ordered domain slots, plane layout and active_elements, actual
original ResidentTextStateIdentity and frontier. Write native
payload in original plane order, no f32 expansion, second model
source, GPU root, lease or complete host payload retained in
ResidentTextSsdImage. Model-independent descriptor lifetime,
same-process original prepared generation for later restore.
Cancellation between planes and after sync refuses publication;
partial file and charges retire. No arbitrary external constructor
or canonical-prefix/scope authority inferred.

ResidentTextSsdImage::load_host_image requires original live
prepared model identity and geometry before admission/read,
admit complete native RAM image + its metadata, and separate
128KiB IO workspace. Read each exact typed plane extent from
trusted retained metadata, validate numeric finiteness and
canonical inactive zero tail, exact full coverage and independent
digest. Construct immutable shared Bytes backing. No usable
host image returned on mismatch, cancel or owner/host refusal.
Original H1 prepare/Ready/commit owns GPU publication unchanged.
SSD->RAM->GPU is whole-native-image rehydration, not direct
storage-to-device, streaming chunk restore or lower GPU staging
admission. H2c shared immutable upload preserved. On actual
reload, transient RAM image and existing GPU restore peak still
need physical admission. Retained disk metadata alone is small;
OS file cache can retain payload separately. No net UMA/system
memory savings assertion.

## Physical first-candidate roundtrips

Original native HIP V2 Reference64, BF16 0.8B and2B, admitted
R64/page128, context18432, active/cohort8, device24GiB/host16GiB.
Explicit isolated X2 scratch owned-extents directory mode0700
on existing Btrfs SSD-flagged mount, 512MiB image quota, 1GiB
minimum free-space floor; no host storage policy change.
Original manifests and frozen Long tokenized prompts, full64
state-only frontier plus17-token independent continuation.
Export native image and compare original complete state/continuation.
Drop original source session/snapshot, all original pool backing
idle. Spill to anonymous file, release complete RAM image before
reload. Real original host budget exhausted on reload, refusal
retains disk image and no charge leak. Cancel before store/read
safe. Per-file fadvise(DONTNEED) before read, hint only (no global
cache flush or guarantee of cold media). Verify host charge and
disk quota on clone/drop, original GPU restore after final disk
owner dropped; independently recomputed canonical prefix/tail
all42 domains/full248320 logits exact. All10/10 roundtrips pass,
full and half pages, both retire exact sampled268726272B.

| Model | Frontier | Native bytes | Retained host metadata B | Export ms | Write+sync ms | Advised verified read ms | GPU restore ms | Independent prefill ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.8B|2048|45809664|182272|11.856|35.363|31.507|4.717|608.675|
|0.8B|2112|47382528|188416|13.014|39.979|32.881|4.747|606.148|
|0.8B|8192|121307136|477184|38.149|86.764|84.097|11.256|2794.467|
|0.8B|16320|221970432|870400|179.192|152.378|153.928|18.702|7506.050|
|0.8B|16384|221970432|870400|74.904|153.880|153.538|18.708|7537.089|
|2B|2048|45809664|182272|12.575|37.625|31.573|4.662|1165.131|
|2B|2112|47382528|188416|13.073|36.277|32.921|4.640|1199.869|
|2B|8192|121307136|477184|39.111|86.741|84.794|11.505|5236.292|
|2B|16320|221970432|870400|71.921|155.268|153.311|18.748|12218.864|
|2B|16384|221970432|870400|82.024|153.721|153.515|18.222|12266.221|

Actual block-rounded disk quota and filesystem-reported allocated
data bytes match native payload at all ten frontiers on X2.
Retained RAM image charge before spill45,991,936/47,570,944/
121,784,320/222,840,832 B, after drop only metadata
182,272/188,416/477,184/870,400 B. At16K ~212.518MiB to
0.830MiB admitted retained host backing. Disk payload211.6875MiB.
Reload ~154ms plus ~18ms actual GPU restore; no forward compute
to recreate root. Independent prefill7.5/12.3s at16K. Single
cold-operation observations, not serving TTFT, raw SSD bandwidth
or cold-media latency distribution; export0.8B16320 anomalous179ms
retained as measured. Actual file storage and OS cache behavior
not equivalent to admitted memory. Do not enable automatic live
SSD reads/writes from these timings.

Both original model replacement tests pass17.44/22.10s: original
prepared model can shut down with SSD image alive; identical
source/geometry replacement has different generation and refuses
before host allocation/read or pool/root change; exact metadata
charge and disk quota returned on drop. Directory stays empty
throughout. Both retire sampled268726272B. Initial local image
unit passed corruption (same-length mutation), truncation,
incomplete/oversize/cancelled write, digest/extent refusal,
minimum-free floor, quota and final Arc owner release. Final
artifact suite67/67 pass incl original named checkpoint tests.

## Reproducibility

L5/X2 tmp/zg-ssd-image-20261213: artifact.patch/gpu.patch,
candidate.patch SHA256
49688bbcbb11259bfde93616486bc2d1a65376a5b829d9492870b8cb71445839,
release test
5e54aa56df5bcd76325af0e638d4c691d887a1cc39227406cd3e200a3e8ecd34.
Private network offline pinned closure; original candidate roundtrip
and owner runs completed/acknowledged. Logs build.log/roundtrip.log/
owner.log and per-model logs. Final narrow review guard quota.patch
SHA256 e533e61c600dbf87afedbd67094ad5e62f76ef052a35020de34de500c59cd095
requires actual allocated data blocks <= reserved and anonymous
regular inode, adds physical coexistence of two16K images and
third quota refusal, partial-write cancellation test. Final
combined source-only patch SHA256
9be2d1ed087ac53acbfe6d8ad14ecd16c36614b114c32ec244aead0bc2f0f8ab.
Initial gate-a retired deliberately during GPU phase to run final
source instead; no incomplete phase counted. Final artifact suite
and physical qualification/gates below. Prior historical archival
reading incomplete.

## Next H3b — bounded idle SSD placement

Do not default-enable, add persistence or change resident/RAM
scheduler. Create one explicit shared local store at cold serving
configuration with operator-authorized dedicated directory,
byte quota and minimum free floor (no implicit cache path).
Retained metadata counts against actual host arbiter and retained
RAM quota, distinct from native payload/disk quota. Existing
semantic cache entry/scope/weight/expiry and exact payload
replacement remain sole sharing authority. Add only third opaque
placement, no separate cache or file index.

Start idle-only: if cold eligible host-only payload blocks useful
RAM capacity and original logical headroom exists, transfer one
cold host image to SSD, exact current key/scope/entry and
cancellation recheck before replacing; drop original host owner
outside cache lock. No disk write on live admission or forced
logical eviction, no transfer under cache lock. One bounded
operation per idle admission; do not chain unbounded GPU->RAM->SSD.
Actual I/O/quota failure preserves original payload. Final file
descriptor/metadata owner drops on original logical eviction/
scope expiry/shutdown, no sweep of other paths. Store quota is
shared across all its retained/in-flight extents.

Idle SSD hit: materialize private admitted native host image with
exact original digest/typed owner; use original actual GPU Ready,
revalidate exact semantic entry/scope/expiry and cancellation
before original publication. Count hit only on commit, disk
payload may stay retained, transient host image drops when safe.
Physical host pressure or stale/corrupt/unavailable extent falls
back to original resident/host best match or replay without
granting a hit; confirmed corruption invalidates only exact
still-retained entry, no unrelated deletion. Unknown submitted
GPU work stays fenced, never silently replay. No selected live
SSD promotion: measured verified16K read~154ms before GPU
restore is too large to put into current fair prefill quantum.
H2d live promotion continues RAM-only. Qualify actual
scope/replacement/cancel/expiry interleaving, pressure, quota,
graceful retirement, real repeated/edited histories and churn,
same work/exact output; compare RAM vs disk vs recompute
economics at8K/16K. More advanced policies after practical
three-tier operation, not before. No new storage daemon or
global device concurrency grant.

## Final allocated-block and physical quota guards

Final X2 feature test SHA256
7962b4dc778e95ae80500ebd5b48094df9fc6b1fa61c158a2d990de551532c77,
built from exact candidate + quota delta, no runtime probe overlay.
Both models8K/16K complete final4/4 physical roundtrips exact,
all42 domains/248320 logits, original host refusal/cancel and
actual disk final-owner retirement. Each 16K witness stores two
actual221970432B extents simultaneously under512MiB quota
(443940864B held, 536870912B limit), third refused before IO,
unchanged original source image/host and disk charges. Drop
second, first remains readable, final drop returns zero.
Filesystem reported allocated data bytes exactly equal each
reserved payload; no extra data-block credit or global disk
free-space promise. Actual directory has zero named entries.

| Model | Frontier | Write+sync ms | Advised verified read ms | GPU restore ms | Independent prefill ms |
|---|---:|---:|---:|---:|---:|
|0.8B|8192|254.250|84.715|11.144|2881.657|
|0.8B|16384|150.561|152.989|19.343|7526.651|
|2B|8192|91.787|83.814|12.944|5241.647|
|2B|16384|150.718|155.047|18.883|12404.632|

The anomalous0.8B8K write+sync254ms is retained: real filesystem
sync latency varies. Verified read stable ~84–85ms/153–155ms
at8K/16K, not a hard bound. Prior first candidate 86–87ms8K,
152–155ms16K writes. Do not move SSD IO into selected live
prefill merely because repeated prefill is slower. All final
roundtrip processes retire sampled268726272B; KFD0/busy0.

L5 final-artifact.log all67/67 artifact library tests with
cache,state-checkpoint pass including original named checkpoint
codec and strengthened anonymous ownership/corruption/refusal.
Final gate-a started after original candidate gate retired;
only exact final source phases count toward final workspace gate.

Final-source owner-replacement physical tests both pass17.86/
22.56s. Old model retires with file/metadata held, replacement
identity refuses before read/admission, exact disk/host credits
return on final drop. Final logs final-build.log/final-roundtrip.log/
final-owner.log and per-model final-* logs. All eight physical
test process lifetimes across initial/final builds (two initial
roundtrip, two initial owner, two final roundtrip, two final
owner) retire exact sampled268726272B, KFD0/busy0. 14 complete
native roundtrips (10 initial +4 final) exact; four actual owner
replacement tests, final physical quota checks both models.
All X2 jobs terminal/acknowledged, clean37d2b872, owned-extents
directory empty. A1 untouched.

Exact final source gate-a passes all selected6 phases
(source/GPU/CPU/SDK/cache/references), exit0, no test failure.
Remaining7 phases attempted separately (final-gate-b.log).
Original source gate-a cancellation was deliberate before final
quota guard; not counted toward selected source coverage.

Final gate-b CPU-product and serving pass; native-protocol
reached225s deadline during compilation. Exact final source8/13
workspace phases complete, plus artifact67/67 and final physical
qualification above. Recover native-protocol, native-UI,
acquisition, portable-release and tooling on signed checkpoint
before H3b changes. No incomplete phase counted. All owned L5
and X2 jobs terminal/acknowledged. No push or SSD serving enable.

Recovered exact signed91ffed5f outstanding native-protocol,
native-UI, acquisition, portable-release and tooling, all pass
(tmp/zg-ssd-image-20261213/recovery-gate.log, exit0). All13 H3a
workspace phases complete. H3b [idle SSD placement](ROCM_IDLE_SSD_PREFIX_PLACEMENT_2026-12-13.md)
adds a cooperative exclusive directory-inode lock, superseding
the earlier independent store-open allowance; one configured
directory cannot have overlapping cooperating store owners.
