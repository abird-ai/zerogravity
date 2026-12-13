# H1 — native paged host image transfer — 12 Dec

*Measured or research record at its original dated scope. Current work follows the [plan queue](../../TODO.md).*

Parent c1a66310 (runtime731d1b31), kernel parked6a0bf4eb.
Follow [local tiers](../LOCAL_PREFIX_TIERS.md)
and [resident qualification](../../serving-and-speculation/evidence/ROCM_PREFIX_STAGE3_QUALIFICATION_2026-12-12.md).
Original small BF16 models, native HIP V2 Reference64, admitted
R64/paged128, context18432, active/cohort8, 24GiB device/16GiB host.
No change to serving cache cadence, capacity, arithmetic, defaults,
eviction, scheduler, provider/SSD authorization or kernel selection.

## Design and ownership

Explicit opaque process-local ResidentTextHostImage shares one Arc
and original admitted host WindowWorkspace. Per-domain ordered
native BF16/F32 page/vector bytes, typed layout, valid active
extent, complete frontier and actual ResidentTextStateIdentity
(including original service generation). No GPU lease, model Arc,
old RootBinding, extra allocator, second root publisher or portable
format in the image. Detached host charge survives original model
retirement; the image cannot be rebound to a replacement owner.

Factor existing ResidentSnapshot typed plane enumeration and
physical read-only readback; diagnostic f32 expansion continues
on the original API only. Check native finite values and exact
zero inactive tails using the same functions. Copy raw readback
bytes into independent immutable admitted host backing. Full/half
pages retain native full page bytes, including zero inactive tails.

Import only into a pristine same-identity destination. Reuse the
original vector pool checkout and empty domain construction; reuse
one existing paged append plan from empty per KV domain to obtain
private full-frontier pages in K then V order (no forward, copy
kernel or repeated append chain). Match all typed planes, actual
extent/bytes/order, initialized state and finite/zero-tail constraints.
Submit ordered native bytes through ResidentInitialization; retain
original model, transient host staging and image Arc on the existing
physical completion owner. Complete actual Ready, finalize paged
candidates and publish through original
SessionAuthority::begin_validated_replacement /
publish_initialized_replacement with unchanged all-domain ordered
lease/generation check. A failed prelaunch operation cannot
advance the destination. Cooperative cancellation checked before
admission/submission and after physical completion before publication.
Unknown submitted work follows original fencing/quarantine, never
pretends the transfer completed or spends premature credit.

The physical primitive is deliberately not semantic cache authority:
aligned frontier and exact state identity do not prove canonical
prefill (see prior decode/prefill witness). Trusted serving caller
must supply canonical publication provenance and existing
PrefixCompatibility scope, not a duplicate scope key in the GPU
image. H1 has no serving export/restore callsite. All roundtrip
sources are actual canonical full64 state-only prompt roots.
H2 must enforce those conditions and scope revocation when storing
or promoting image payloads. No arbitrary external image constructor,
persistent bytes, cross-process/hardware restore or stock/CUDA/27B
numerical claim. Malformed portable input is not a supported surface.

## Measured physical roundtrips

Existing original Reference64 loader and full-state/continuation
fixture reused. Real tokenized frozen Long technical prompt (longest
of the retained eight), full64 state-only prefix and independent
17-token readout tail. Source and original GPU fork first prove
the exact state/continuation. Drop all source roots/snapshot before
rehydrating from admitted RAM; verify allocated pages and vector
sets are all idle. Fresh independent full64 prefill plus same
tail compare all42 domain digests and248320 full vocabulary bits.
Both models six frontiers, 12/12 complete roundtrips exact. Actual
host-capacity refusal on import, prior-root unchanged, prelaunch
cancel, nonpristine refusal, exact retained host-charge delta/drop
and final pool idle checked at each frontier. No new model sources.

| Model | Frontier | Native payload B | Retained host charge B | Export ms | Restore ms | Independent prefill ms |
|---|---:|---:|---:|---:|---:|---:|
|0.8B|2048|45809664|45991936|11.302|10.075|597.913|
|0.8B|2112|47382528|47570944|12.504|10.705|617.044|
|0.8B|8128|121307136|121784320|35.887|25.929|2768.684|
|0.8B|8192|121307136|121784320|35.223|25.484|2802.025|
|0.8B|16320|221970432|222840832|67.503|52.898|7569.166|
|0.8B|16384|221970432|222840832|69.092|51.317|7528.944|
|2B|2048|45809664|45991936|12.070|9.787|1163.117|
|2B|2112|47382528|47570944|12.723|10.814|1201.024|
|2B|8128|121307136|121784320|36.132|27.554|5165.057|
|2B|8192|121307136|121784320|39.595|27.563|5228.314|
|2B|16320|221970432|222840832|69.860|51.076|12216.896|
|2B|16384|221970432|222840832|70.890|51.165|12292.757|

Isolated checkpoint preparation wall times, single observations,
including native validation and publication; not serving TTFT or
a PCIe transfer benchmark. Full and half physical pages both exact.
Same underlying UMA DRAM; no discrete-GPU transfer claim.
All four normal processes retire sampled272351232B, KFD0/busy0.

### Admission cost (explicit whole image)

Metadata allowance 65536 + 512*planes bytes. Retained charge is
native payload+metadata, staging is 2*payload+4*metadata; original
queue separately admits its physical TransferStaging payload.
Actual retained charge was checked against original host arbiter
before/after and on final drop; transient staging is an admitted
conservative envelope, not measured OS RSS peak.

| Frontier | Planes | Retained host MiB | Transient host envelope MiB | Sum MiB |
|---|---:|---:|---:|---:|
|2048|228|43.861|88.070|131.932|
|2112|240|45.367|91.094|136.461|
|8192|804|116.143|233.195|349.338|
|16384|1572|212.518|426.695|639.213|

No whole-context f32 flattening, but this is still a whole-native
image staging operation. Do not call it bounded-chunk or asynchronous
streaming spill. H1 reuses the existing per-model allocation guard
through the import, as in the contiguous checkpoint path. This
is an explicit cold operation, not a qualified nonblocking
serving path. H2 must admit this actual peak and qualify
concurrent scheduling/allocation-lock behavior, or first qualify
smaller transfer cohorts without weakening complete Ready coverage.
Dropping source roots frees original pool slots, not necessarily
physical VRAM while idle pool allocations remain charged. No net
DRAM saving or automatic host placement claim on X2. Related roots
may share pages; duplicate host image copies can be counterproductive.

## Additional owner and fault qualification

On original0.8B/2B source, 2048 full64 frontier. Actual host export
admission refusal with original host budget exhausted; no retained
charge leak. Export image then shut down original model while image
alive. Reprepare same exact source/plan with a new live owner:
image import refused before any pool/host change, unchanged
destination, exact retained host credit on drop. Both pass
(17.82/21.79s). Same source digest/geometry alone insufficient.

Existing hardware-abort-probe hook reused after actual initialization
writes. Feature-qualified tests submit228 native writes, observe
pending events and additional retained host staging, drop restore
future, assert destination root unchanged and service fenced.
Drop caller image; quarantine keeps both image and staging charges.
Separate processes required for unknown-completion retirement.
Both pass (10.30/13.47s), exactly retire to sampled272351232B.
No in-process recovery/repromotion from fenced service asserted.
Direct device-pool exhaustion of this new import path not separately
measured here; H2 must qualify capacity refusal/retry under actual
placement pressure. Logical scope/entry generation validation belongs
to H2, not the lower-level physical image.

## Reproducibility and qualification

L5/X2 tmp/zg-host-prefix-20261212:
candidate.patch SHA256
103ef842fc432d442eb0d5cf2397730c358fbe164043c573c62b9189f3407cd9,
release physical test
80d60a4db2972de19776fa0b903790f031b963bbf60f2dac2a2ec832ff7e7af9.
X2 parent731d1b31, same source as L5 parentc1a66310 (docs only).
fault.patch SHA256
5e27228c30e94ddc3d10ce56a90fbee6da988e6ca3f5198d181cf8da7ed27aea,
feature test executable
65020b7005f75a982b2f4fe2e8f43100789d930c4a6f368cac474d57060151e6.
First L5 compile caught existing replacement publisher's feature
gate; widened same private publisher and owned upload helper,
compile passed. Initial X2 script supplied comma-separated model
argument instead of separate model labels: test refused missing
snapshot env before GPU load; recovered both models using same
verified binary. Not counted as physical pass.
Private-network offline build/run, existing pinned closure.
Logs build.log, short-run.log (argument refusal), short-recovery.log,
long-run.log, fault-build.log, owner-run.log, abort-run.log and
per-model roundtrip/fault logs. L5 check.log, check2.log, full-gate.log.
All X2 jobs completed/acknowledged and overlays removed. A1 untouched.
Earlier archival reading incomplete as previously recorded.

Combined source-only patch SHA256
4773c8e81dbbbb7e70933b51bb9e1b6f9c9d71249f3d71e246b3da6fcd9344bb.
First assembled candidate passed all13 workspace phases (exit0).
Final combined source adds only feature-gated submitted fault hook
and ignored owner/fault qualification tests; repeated gate passed
source/GPU/CPU/SDK/cache/references/CPU-product/serving/native-protocol
(9 phases), reached native-UI then460s deadline. Do not count
native-UI, acquisition, portable-release or tooling as revalidated on
the combined source; recover these four phases before H2 changes.
Original normal physical roundtrips and combined fault-feature
physical witnesses remain valid. All owned jobs terminated and
acknowledged, X2 clean731d1b31 with original idle allocation restored.
No push. H1 physical primitive selected, assembled final repeat
pending; do not expand numerical scope or enable RAM placement yet.

Recovered on exact signed ed7ddaba before H2 authoring:
native-UI, acquisition, portable-release, tooling all pass
(recovery-gate.log, exit0). All13 combined-source workspace phases
now complete across the original and recovered runs. X2 fast-forward
to ed7ddaba via verified L5 bundle, no upstream change.
