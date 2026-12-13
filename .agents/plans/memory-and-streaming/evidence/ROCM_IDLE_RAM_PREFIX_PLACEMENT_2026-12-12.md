# H2a — opt-in idle-bound RAM prefix placement

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

12 Dec continuation of [H1 native host image](ROCM_NATIVE_HOST_IMAGE_2026-12-12.md)
and [local prefix tiers](../LOCAL_PREFIX_TIERS.md).
Parent ed7ddaba. Kernel optimization stays parked at6a0bf4eb.
H1 final four workspace phases recovered before H2 authoring.

## Selected initial integration

Preserve the one original semantic PrefixCache, exact original
compatibility/scope, immutable payload, LRU/FIFO/TTL, total entry
and token-weight bounds. A payload is Resident(original snapshot)
or Host(original admitted opaque native image). No second index,
allocator, reference ledger, background thread or cache authority.

The first useful opt-in placement operation is deliberately idle-bound,
not general asynchronous swapping under live decode. Original source
router has one worker. Its existing admission loop knows whether
active/finite rows and global active count are zero; the new default
Executor idle-restore hook delegates to ordinary resident restore.
Only the opted-in original HIP Reference64 source takes a different
path. At most one image operation per idle admission. Non-idle
admission and first-prefill refresh search only resident placements
(best compatible resident or ordinary replay), never run host IO.
Default host quota zero; no policy/default/backend arithmetic change.

Controls (cold model-owned, distinct from authenticated listener
sharing permission):
- Existing prefix_cache_entries remains the total logical bound.
- prefix_cache_host_mib / --prefix-cache-host-mib: retained RAM
  quota in MiB, zero off.
- prefix_cache_resident_entries / --prefix-cache-resident-entries:
  soft resident target, auto half of actually admitted total (at
  least one). No extra total entries or physical admission.
  Explicit target must be positive and within the configured bound;
  effective target clamps to actual admission.
- Opt-in requires explicit Reference64, native ROCm original0.8B/
  2B, admitted R64/page128 geometry, active/cohort8 and existing
  trusted listener scope. Unsupported geometry/disabled logical
  cache rejected by cold validation. No SSD/persistence grant.

The soft target is not a hard GPU residency limit: a cold miss can
demote one independent cold root before the incoming ordinary root
is inserted. A hot resident hit needs no transfer, and a host hit
prioritizes restore. No demotion if no spare logical entry/weight
for the incoming checkpoint, quota insufficient, actual physical
eligibility absent or a reader pins the source. This initial slice
uses logical resident-target pressure at idle rather than performing
transfers inside the original live physical preparation/retry path.
The latter still uses reference-aware eviction of resident roots.

Demotion: inspect original cache-owned payloads and original GPU
pool retirement hints, not a raw Arc count as proof of reclaim.
Refactor existing shared-lease subset gain calculation, preserving
physical group eviction. Choose one cold independently useful root,
check actual native retained-image price against quota, retain the
original payload Arc; release cache lock for export. Recheck
cancellation, quota/headroom, current unique payload and actual
physical eligibility. Replace exactly that still-retained payload
in place (no new semantic publication/recency/weight/entry, no
revival after invalidation/expiry). Drop source outside cache lock;
observe actual original idle page/vector delta. Observational totals
not reservations and may include other concurrent retirement; never
spend these as credit. Original pool allocation may remain idle
and charged; do not infer reduced physical VRAM/UMA DRAM.

Promotion: choose exact longest matching cache entry, prepare the
native image into a private destination with original actual Ready
and RootAttempt but no session publication. Refactor H1 restore into
prepare_host_image and commit_host_image; explicit original restore
wraps them. Staging/model ownership remains retained until ready
candidate drop or publish. Cache lock not held across transfer.
Revalidate exact compatibility, prompt frontier, retained Arc and
expiry/scope at commit; synchronous original complete replacement
while holding original cache lock. On stale/cancel discard private
Ready, not a new root. Original prelaunch capacity refusals fall
back to resident hit or prefill; unknown submitted errors remain
errors/fenced via existing completion ownership, not silent misses.
Host hit only counted after actual publication. Retain RAM image
in cache; active destination is not a second retained cache entry.
Ordinary subsequent canonical publication may replace the image.

Health prefix_cache.placement reports effective target, host
quota/current admitted retained bytes, resident/host entries,
demotions/restores and observed idle pool slot deltas. Field only
present for opt-in; existing resident-only cache report unchanged.

## Actual 8K serving evidence

Candidate parent ed7ddaba, source patch SHA256
de7979cca6d1134a934a143b58ff4748479c455366be243c452537d12e82c76f.
X2 release CLI15c9323d11ff4796b35146885cde26de6d997a231d45658a5713b8849904d261,
lib b8b3e147f3538c2c0c11ada5815411dead77480b3a1d75a243a7018aaeb24a27.
Private-network offline build, original small BF16 model manifests
verified, R64/page128, context18432, active/cohort8, 24GiB device/
16GiB host, total8 entries, soft resident2, RAM512MiB, LRU.
Frozen 8192:128 actual churn corpus; 11 measured requests per model,
warmup excluded. Compare retained preceding disabled/resident
controls, exact prompt hashes/IDs/text/usage/finish/wire and
per-group actual model steps. All22/22 candidate-vs-both exact,
same cached frontiers and total work as original resident-only.

| Model | Executed steps | GPU-hit median TTFT ms | RAM-hit median TTFT ms |
|---|---:|---:|---:|
|0.8B|42575|43.68|66.14|
|2B|42343|64.44|72.76|

Three demotions and three RAM restores each. Final6 logical entries,
3 resident/3 RAM, host365352960B (348.43MiB), below536870912B.
Observed idle pool credit2304 pages and3 vector sets across three
demotions; maximum post-request occupied pages2304 vs preceding
resident4608. This is occupancy, not released driver memory.
Single observations/medians of three samples per placement,
not latency distributions or vLLM comparisons. Fresh baseline
medians2905.19/5324.29ms from preceding phase, not contemporaneous.
Both graceful listeners retire sampled268718080B exactly, KFD0/busy0.
New baseline slightly below prior sampled272351232B; no host policy
change or false attribution to H2. Scope and current source owner
are unchanged.

## Qualification and evidence

L5 full gate initial candidate found Clippy question-mark and newly
larger cold Load enum after adding retention controls. Use ? and
box the large cold native load request (not a hot path). No placement
policy change. Final source-only patch SHA256
146bdf6406f5002b941ed3f8e971799bd2daa1bccd600353027e4f142a334bf9.
Initial check also caught one test struct literal missing new fields;
corrected before physical campaign. First bundle command used raw
commit range without named ref and refused; verified named main
bundle fast-forward on X2. Cleanup boundary reported leftovers
after fast-forward; independent exact HEAD and clean/idle verified.

Scratch L5/X2 tmp/zg-ram-placement-20261212 candidate.patch,
candidate.tgz, build.sh, run.sh, private.sh, measure.py,
qualification-results/churn/*/results.json, build.log/churn.log;
L5 check.log/full-gate.log/final-gate.log. Final exact-source
overlay and measurement scripts final.patch/final.tgz/
final-build.sh/final-measure.py, final-results/ and separate logs.
No new model acquisition, branch/worktree/trust/network or push.
Earlier archival reading remains incomplete.

## Exact final-source physical follow-up

Final X2 release CLI
d8ca86a248753f98b5f07a75640a16a8e9961ad852d04fa0d8e3cc38e39b6232,
lib test
9b592352cd4683c6c2fc94e1ea0ab5050b142e900d87e9031121b9f98bc1977b.
The final patch above differs from the initial physical candidate
only by Clippy-equivalent Option extraction and boxed cold load
request. Rebuilt after both fixes.

2B Long16384:256 independent histories, 512MiB RAM/soft resident2/
total8. Seven requests: four distinct cold (cached0), three warm
revisits exact to their own independently computed cold response,
including IDs/text/usage/finish/wire; actual model-step accounting.
Cold history0 TTFT12601.14ms, first host restore168.24ms,
later restore108.01ms (both16384 reused). Resident warm history1
70.57ms (16320 reused). Two demotions, two restores, final5 logical
entries (3 resident/2 host);445681664B admitted RAM (425.036MiB),
observed3072 idle pages and2 vector sets, max post-drain occupied
4608 pages. Not fresh control for all four unique histories or a
latency distribution.

0.8B mixed8K, same opt-in: four cold, idle host hit for history0,
staggered cold history4 plus history0 while first already advancing,
then idle history0. All8/8 exact against retained same-history
fresh controls. Mixed group has two full cold prefills, zero
additional host restores; leader's prior idle admission may demote
one root. History0 with host-only hit during live work reports
cached0, replays, publishes ordinary resident checkpoint; subsequent
idle repeat reuses8192 from resident (36.15ms). This proves tested
idle-only boundary, not comprehensive decode goodput or fairness.

0.8B 64MiB quota, same11-request churn: all11/11 exact vs prior
fresh/resident, same42575 model steps and cached frontiers. No
image fits retained quota: demotions/restores/host bytes zero,
final6 resident entries. Soft resident target2 never forces
eviction or transfer when quota is insufficient.

All three final-source HTTP lifetimes retired sampled268718080B,
KFD0/busy0. Total this turn48 measured HTTP requests (22+7+8+11),
5 graceful lifetimes,44 exact response comparisons (22+3+8+11)
with stated paired/own-cold scopes. No new broad parity claim.
Actual H2a scope-revocation/expiry/replacement during transfer and
physical import pool exhaustion remain open despite exact generic
cache stale-entry unit test and earlier H1 physical fault proof.
Need explicit serving-level guards, latency/fairness and physical
pool trim/UMA host-device overlap economics before closing H2.
No SSD or automatic general live-worker transfers enabled.

Final-source existing resident one-entry physical lifetime tests
both pass (28.48/31.35s): follower/producer cancellation, scope
isolation, four waits/two hits, exact continuation and occupied0.
Both retire sampled268718080B exactly. These are resident regression
guards, not H2 host-transfer cancellation qualification. L5 generic
placement_replacement_preserves_semantics_and_cannot_revive_stale_entry
test passed. All X2 execution jobs completed/acknowledged, both
overlays reversed, clean ed7ddaba and idle GPU. A1 untouched.

Final combined L5 gate passed source/GPU/CPU/SDK/cache/references
(6/13); CPU-product compilation reached the660s deadline.
Recover CPU-product, serving, native-protocol, native-UI, acquisition,
portable-release and tooling on the signed checkpoint before broader
H2 changes. Do not count incomplete phases as passed. Physical
campaigns and generic stale-entry test above completed. All owned
jobs terminal and acknowledged; no push.


Recovered all remaining seven workspace phases on exact d9267f31:
CPU-product, serving, native-protocol, native-UI and acquisition
passed recovery-gate.log; portable-release/tooling passed separate
recovery-portable.log after first deadline. All13 H2a phases
complete. [H2b actual transfer guards and trim economics](ROCM_RAM_PLACEMENT_GUARDS_AND_TRIM_2026-12-13.md)
supersede remaining publication/pressure guard language above.
