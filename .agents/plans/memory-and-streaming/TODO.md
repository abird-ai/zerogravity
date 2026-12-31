# Memory and streaming

**Current authority:** [plan queue](../TODO.md) and [implementation plan](../FULL_IMPLEMENTATION_PLAN.md)
set delivery order. Dated priority, continuation and status statements below
are historical evidence unless confirmed by the current selected scope; keep
all unfinished requirements and actual qualification limits.

**[HIP window placement](../../../crates/zerogravity-gpu/src/resident_program/window_projection/weights.rs).**
Host windows authenticate the source; they do not imply per-turn device
uploads. Plan once from the model's selected operand roles. Protect all
private banks and a turn before charging shared immutable pages, including
expanded factors. Place dense weights, whole expert stacks, then lookup
tables. Only explicit capacity misses stream. Missing roles, stale retained
sources and failed transfers do not fall back. Use the original lease for
completion even when dispatch binds an expert or page subrange. Ordinary
cached GGUF and the projector share row upload and dedicated weight
allocation, separate from reusable turn pools. [X2 results](../../docs/CURRENT_BASELINE.md#hip-window-weight-placement).

**[Windowed GGUF](../model-execution/TODO.md#execution-foundations):**
Linux CPU `run` and `serve` select windows when the single cached weight
exceeds configured host capacity. Explicit Linux ROCm uses windows for
every cached GGUF. Neither retries failed admission with another strategy.
Verify the whole source before binding and authenticate each staged extent.
In addition to the directory, bounded cache and small decoded parameters,
exclusive CPU serving may retain complete verified projections. Protect
the configured session, prompt expansion and worker headroom. Charge exact
tiles and directories to the original host. On pressure discard the
unpublished set; on a changed stamp read and authenticate the held extent
again. No retry of an I/O or authentication failure. Shared workers keep
short turns. The [split loader](../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/gguf.rs)
still requires every numbered part. Local GGUF loads keep the full copy.
X2 [CLI and HTTP](../serving-and-speculation/TODO.md#serving-and-speculation):
27B Q4 and Q8, 4 GiB host, 48 GiB total device on gfx1151.

- X2 `models-qwen38-gguf` (64 GiB): Unsloth 27B UD-Q4_K_M
  (16,564,259,744 B) at `4af51b3542f775b0a8e4b310bfb3f17e01c306c9`,
  original Qwen sidecars at
  `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. Two bounded transfers
  interrupted; the managed pull resumed and verified all three components.
  CacheStore bound their existing blobs as weights, config and tokenizer
  in snapshot `4b25dff65c5725c0dad395d1dec45e36d8c08e63e2498ae4e214095e1b5299ef`.
  Use this full snapshot for serving, not the separate component digests.
- X2 `models-qwen38-gguf-q8` (192 GiB): same revisions and sidecars,
  `Qwen3.8-27B-Q8_0.gguf` (29,047,086,048 B, trusted SHA-256). The
  64 GiB Q4 cache retained an interrupted Q8 pull and lacked the peak
  for a second, role-complete publication. No policy change or removal.
  The dedicated managed pull resumed three times and verified all three
  components. CacheStore bound the verified blobs in snapshot
  `59baa4fbd74e480fa7d1fbe356e5d85097340abbaa1d4ea884199416dfc05774`.
  Replay reads the established disk policy, not a fixed quota.
- Direct replay of both files under 4 GiB: 128 MiB retained window
  metadata/cache envelope plus 2 GiB reserved test workspace at the
  post-prefill sample. Not a measured peak or a minimum RAM estimate.
  Live pressure and final release passed. [HTTP scope](../serving-and-speculation/TODO.md#serving-and-speculation).
- [HIP upload](../../../crates/zerogravity-gpu/src/resident_leases/gguf_upload.rs):
  full resident device leases; host tiles target 16 MiB encoded rows.
  Reserve conversion, owned bytes and bounce separately from source rows
  on the same host ledger. Check all written buffers before advancing.
  On X2, exhausting the host ledger drained the private allocations without
  fencing the device. Dropping the Q4 retry after the first writes but before
  that barrier fenced the 40 GiB provider and retained the original model and
  91,131,256 B of staging until process exit. Healthy and post-launch
  unknown controls passed separately. KFD empty and VRAM back to
  274,448,384 B after retirement.

**[Admitted GGUF](../model-execution/TODO.md#execution-foundations):**
retain the actual host lease on the copied source. Unadmitted local
materialization stays capped at 4 GiB. CPU serving also reserves its
shared zero state. X2 27B IQ1/IQ2 (6,729,166,848 / 7,206,043,648 B):
one byte short refused before copying; both replay runs released to baseline.
The first IQ1 `run` charged the copied file again against free memory at
publication. Count all reservations against the original cap and only
potential growth against fresh availability after headroom. Exclude just
the live GGUF copy from growth; no credit for planned bytes or other owners.
Both files then ran with default headroom. No change to general UMA policy.

**[Indexed BF16 CPU windows](../model-execution/TODO.md#execution-foundations):**
when the original weights exceed configured host capacity, authenticate
all shards before reading rows. Keep only compact parameters, descriptors
and metadata between calls. Charge windows, roots, drafts and scratch to
the same host. No fallback on failed admission or new eviction policy.

**[Dynamic FP8 CPU state](../model-execution/evidence/CPU_QWEN_DYNAMIC_FP8_2026-12-13.md#host-admission--16-dec):**
the original host arbiter covers simultaneous proposals, retained
roots, outputs and transient workspace. Short Surogate pressure and
last-reference release passed. No general runtime or cache policy change.

**Parked after H8g:** independent tier eviction. Broader long-context
and large-model fit, elastic residency and bounded streaming remain
open. Keep authoritative continuations distinct from disposable prefixes.

Provenance commit: `6d74f76`.
Scope: P03/P05/P07/P10/P12/P16.
Contracts: [unified residency/SSD](../../docs/UNIFIED_VIRTUAL_TENSOR_RESIDENCY_AND_SSD_STREAMING_2026-10-15.md),
[SSD gates](research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md),
[large-source admission](../IMMUTABLE_SHARDED_SOURCE_IMPLEMENTATION_SPEC.md).

## Uncommitted

### Prefix-cache retention coordination — parked after H8g

Follow the [single ordered serving checklist](../serving-and-speculation/TODO.md#deferred-prefix-reuse-and-cache-retention)
and [design](../serving-and-speculation/PREFIX_REUSE_AND_RETENTION.md).
Practical resident reuse, page COW and byte-bounded reference-aware
LRU/FIFO passed on measured native HIP 0.8B/2B paths. Opt-in local
placement and restore do not select independent GPU/RAM/SSD eviction.
When resumed, measure per-tier capacity, expiry, recency/frequency,
size and restore/recompute cost before adding adaptive policies.
Reuse the elastic and tier owners below, not a second cache controller.

Reference64 numerical compatibility: see the serving owner’s
[12 Dec witness and fallback](../serving-and-speculation/evidence/ROCM_DECODE_PREFILL_COMPATIBILITY_2026-12-12.md).
Complete-domain fork itself is exact; decode-origin arithmetic is not
fresh prefill. Restrict publication at the source boundary, not the
physical pool. No new eviction policy or physical admission owner.

[Stage3 final qualification and measured index](../serving-and-speculation/evidence/ROCM_PREFIX_STAGE3_QUALIFICATION_2026-12-12.md):
bounded resident scan remains appropriate.
[H1 native paged host image](evidence/ROCM_NATIVE_HOST_IMAGE_2026-12-12.md)
implemented and physically qualified in measured small-model HIP
Reference64 scope (12/12 full-state/logit roundtrips, actual host
refusals, owner replacement and submitted-write quarantine).
[H2a idle RAM placement](evidence/ROCM_IDLE_RAM_PREFIX_PLACEMENT_2026-12-12.md):
opt-in quota/soft resident target, idle-only transfers, one semantic
owner; 8K both models22/22 exact, same work, 50% fewer occupied pool
pages; all13 H2a workspace gates recovered.
[H2b physical transfer guards and cold trim](evidence/ROCM_RAM_PLACEMENT_GUARDS_AND_TRIM_2026-12-13.md):
actual export/Ready revoke/replace/expire/cancel and vector/page
pressure exact both models; cold trim native backing retired,
RSS falls but driver VRAM/GTT near unchanged. Keep trim diagnostic,
no net UMA claim. [H2c live promotion economics and immutable upload](evidence/ROCM_LIVE_RAM_PROMOTION_ECONOMICS_2026-12-13.md):
actual live probe33/33 paired exact, far less prefill/TTFT and better
p95, but max single gap. Selected immutable host shared Bytes,
no repeated scan/copy, original admission unchanged; physical8K/
16320 restore~10/18–19ms, pressure/abort guards and13/13 gates pass.
[H2d bounded selected fair-prefill promotion](evidence/ROCM_SELECTED_RAM_PROMOTION_2026-12-13.md):
explicit opt-in, actual idle-only checkout, one selected quantum.
Both models exact physical guard and8K matched pairs, multi exact.
No automatic fresh allocation, trim, default or net memory claim.
H2d all13 workspace phases recovered.
[H3a explicit local SSD images](evidence/ROCM_LOCAL_SSD_IMAGE_2026-12-13.md):
anonymous owned descriptor, bounded quota/free floor/preallocation/
sync, checked digest and typed extent, same original owner; both
models10/10 native roundtrips + final4/4 and physical512MiB quota.
Retained16K metadata0.83MiB, disk211.7MiB, read~154ms + GPU~19ms.
H3a all13 workspace phases recovered.
[H3b idle SSD placement](evidence/ROCM_IDLE_SSD_PREFIX_PLACEMENT_2026-12-13.md):
explicit shared directory lock/quota/free floor, one semantic owner,
actual post-sync/Ready guard/host pressure and both8K24/24 exact,
tight12/12. No live disk read/write or restart persistence.
H3b all13 final-source gates recovered on8388dd84.
[H3c matched policies](evidence/ROCM_THREE_TIER_POLICY_2026-12-13.md):
LRU/FIFO both small8K20/20 exact, LRU preserves8192 touched tokens;
lazy60s TTL both small models18/18 exact; mixed LRU/FIFO22/22
exact, selected RAM refusal removes serial LRU benefit. Total60/60.
[Competing tier-frontier costs](evidence/ROCM_TIER_FRONTIER_COSTS_2026-12-13.md):
both models8K/16320,180 logits/60 complete state exact. Resident64
shorter wins all, SSD512+ wins all.
[H3e conservative idle selector](evidence/ROCM_CONSERVATIVE_TIER_SELECTOR_2026-12-13.md):
H3e accepted in measured scope; both small models188 logits/68 full states exact; physical guards both pass; HTTP12/12 exact, TTFT146.8→63.8ms and160.4→130.7ms; one aligned64-token replay avoids SSD restore. No default or kernel change.
[H4 heterogeneous pressure and size-aware idle placement](evidence/ROCM_SIZE_AWARE_PLACEMENT_2026-12-13.md):
mixed26/26 exact, LRU saves16384 steps both models; eight real pressure
arms reject unconditional fewest-victim policy. Feasible single-spill
selection20/20 exact, both guards, all13 gate phases. Occupied pages
3168→2412, +94.5MiB available page capacity, more RAM/disk charge,
not freed VRAM or net UMA.
[H5](evidence/ROCM_RECOMPUTE_RETENTION_2026-12-13.md):
opt-in resident-only recompute, actual sufficient-group fit and
surviving-prefix cost. Both models84/84 exact,23488 fewer steps vs
LRU, peak occupied4704→5376 pages; short-hot scan misses retained as
negative evidence. Original default and tier policies unchanged.
[H6](evidence/ROCM_PROTECTED_RECOMPUTE_RETENTION_2026-12-13.md):
actual reused half-segment protection, explicit resident policy.
Hot-short pressure replay384→320. Both models150/150 exact,
first21 work -2048 vs H5; peak5376→4704 occupied pages; phase
shift +5120 steps. Original tier/default unchanged.
[H7](evidence/ROCM_AGED_RECOMPUTE_RETENTION_2026-12-13.md) publication-aware aging, stale-pressure384→128,
strict admission448→512 rejected. Both models232/232 exact,
first25 -8192 vs H6, full29 -3072 vs H5, peak5376→4704 pages;
later D misses.
[H8a](evidence/ROCM_NEARBY_RAM_RESTORE_2026-12-13.md) nearby RAM64 at aligned8192..16320,
actual342 logits/114 states, guards,144/144 paired exact.
Target SSD restores3→1, +64 replay, occupied2412→3180,
disk charge halved. Mixed6 one short demotion/no restores, all13
gates.
[H8b](evidence/ROCM_FULL_CACHE_PLACEMENT_2026-12-13.md) one-insertion survivors under FIFO/LRU,
actual192 pages/one vector demoted, six exact restores. Both models
144/144 exact, mixed6 peak4704→4608, off-tier reuse with hot-short
TTFT cost; nearby8 unchanged.
[H8c](evidence/ROCM_TIER_PLACEMENT_VALUE_2026-12-13.md) reuse and marginal backing rank, optional
reused RAM spill veto. Eight actual ranking arms; rank-only58/58
rejected, refined144/144 exact, same work/peak4608, RAM2→5/SSD3→0,
final backing higher.
[H8d](evidence/ROCM_SUCCESSIVE_ADMISSION_SPILL_SCREEN_2026-12-13.md) successive-admission spill screen,
144/144 exact and all13, no change in placement or work; reject.
[H8e](evidence/ROCM_REPEATED_IDLE_RESTORE_2026-12-13.md) shares
the committed idle restore under existing snapshot admission. First
use and pinned repeat stay in RAM. Both models exact after independent
fork, scope purge and COW. 166/166 HTTP pairs; 8K restores 8→2 at
+768 occupied pages/one vector, no extra allocated pages in that
trace. Nearby allocated pages +768. All 13 gates.
[H8f](evidence/ROCM_IDLE_BACKING_SPILL_VALUE_2026-12-13.md) avoids
one 121307136B mixed LRU spill per arm with unchanged peak backing.
Four full-cache pressure arms still release 48 pages and one vector
on the following demotion; RAM/SSD state and logits exact. 166/166
plus 58/58 HTTP pairs and all 13 gates. Serving owns order.
[H8g](evidence/ROCM_DIRECT_EXPORT_VALUE_2026-12-13.md): full-cache
65-token misses skip a 2048-token export with slack; exhausted vector
capacity still releases 192 pages and one vector per arm. Mixed LRU:
earlier allocation, same sampled peak. 166/166 exact; all 13 gates.

### Elastic context and residency — 28 Nov

User-approved [design](ELASTIC_CONTEXT_AND_RESIDENCY.md), reconciled with the
[SDK/MCP resource contract](../programmable-service/API_AND_PROTOCOLS.md#45-resource-policy-and-cache-control).
Existing CUDA paged/COW and HIP/CUDA retirement evidence retains its scope;
elastic admission, direct paged attention and tiered live parking remain open.
F1/F2/F3 establish current supported contracts, then one common memory/scheduling
owner and independent native backend consumers. Integrated elasticity needs
the common core plus its backend, not every backend or MCP.

- [ ] Common logical context, unique physical backing and unused guaranteed/
  progress/prepaid credit in the original arbiter/pools. Child quotas subdivide
  parents; UMA and shared pages count once. Preserve StateRoot/completion and
  qualified contiguous paths. No second allocator or resource registry.
- [ ] Dynamic growth and batch checkout/rollback, bounded metadata, real idle
  trim and parent-credit adjustment after retirement. Keep logical eviction,
  charged idle, pinned and actually freed backing distinct. Preserve guaranteed/
  progress credit through lower-cap drain; enforce a completion/reclaim/explicit
  elastic-exhaustion exit rather than relying on a one-step margin. Demonstrate
  short requests at large logical limits avoid max-context backing per session.
- [ ] Common per-domain page bindings and operation demand, typed fixed
  recurrent/conv state, complete-domain prefix/COW and direct native consumers.
  Coordinate kernel work with serving; each backend qualifies independently.
  Bound table/append CPU and metadata cost as well as payload/staging. Existing
  contiguous/gather paths remain separately admitted and observable.
- [ ] Resource inspection, advisory estimate, desired/applied policy generation
  and bounded maintenance through existing Service/SDK/MCP/UI operations. Native
  fair scheduling uses bounded queue/session/step admission and real demand;
  no agent calls in dispatch. Qualify mixed-context goodput/capacity, age/fairness,
  guarantees, cancellation/reload/quota changes and actual final retirement as
  coherent serving batches, reusing unchanged evidence.
- [ ] Configurable tiered state cache: local RAM/SSD first, optional remote
  providers through real cold IO consumers. Portable descriptors bind fresh live
  owners; immutable extents precede complete-manifest publication. Admit source/
  destination/staging peak and queued bytes, retain shared transfer ownership,
  recheck generations/revocation and physically trim backing after readers retire.
  Current whole-checkpoint codecs do not establish bounded page/domain spill.
  Prefix cache is dispensable; live parking needs PS-S full continuation and
  sufficient retained/durable copies. Qualify local spill, then applicable live
  parking/remote consumers without gating resident parity. See [tiering](ELASTIC_CONTEXT_AND_RESIDENCY.md#5-tiered-state-cache-and-configurable-storage-providers).

### Qwen long-context fit boundary — 27 Oct

- [x] The current CUDA admission/storage choice is now re-derived from the **same
  helper the loader uses**, exposed host-only as
  `ResidentModel::cuda_forward_source_preflight`; no parallel estimator remains.
  Under active1/cohort_width0/provider4608MiB at32K:0.8B is Resident with
  source_weight=1,503,789,056B and total admission=3,427,684,813B;2B is Streamed with
  source_weight=3,762,552,832B, resident_weight=0 and total admission=1,925,110,221B.
  Both use4 roots of422,854,656B and11,736B runtime reserve. This supersedes the28Oct
  fully-resident2B32K refusal arithmetic and makes the current storage decision
  inspectable for future models without device allocation.
- [~] Physically qualify each admitted context independently. Preserve current
  F32/F32/BF16 two-root semantics; never change precision/source/root semantics merely
  to make a cell fit. Public CUDA serving passes4K/8K/16K for both0.8B and2B with exact
  replay/frontiers and clean retirement;1K/2K separately retain all42/finite-state
  qualification.32K now has split status. The exact direct optimized0.8B32K
  retained qualifier has one full current-path pass in185.18s with exact replay,
  independent sessions, exact producer frontiers and clean shutdown. The next identical
  direct trace run was externally SIGKILLed at~80.7s after >60s of execution. Thus
  0.8B32K model capability is positively established once.2B32K public load succeeds and
  is now localized to a real long-context response deadline rather than infrastructure:
  current matched optimized runs survive normally to the retained SDK's600s
  first-response timeout (~616–617s total) without SIGKILL. Do not treat this as
  VRAM/admission failure. Simple partial-resident source placement (~2.9GiB resident),
  state-path-first pack ordering and a16MiB serial source page did not materially move
  the timeout, so those experimental production changes were removed. The obsolete
  CUDA-forward attention reserve is now removed from the real admission/ownership graph:
  the selected tile-local kernel uses no global scratch, saving138,428,516B at32K. This
  makes the low-level two-root2B32K inventory fully resident. Public active1 still
  retains four **logical** lifecycle roots, but the paged-state inventory now stops
  preallocating unreachable duplicate KV pages: active current roots own complete page
  sets while snapshots/displaced/Pending candidates share immutable prefixes and reserve
  only bounded divergent COW/appended pages. This preserves lifecycle authority and makes
  explicit paged2B32K fully weight-resident. Same-capacity1024-token public A/B improves
  283.22→28.56s, and full32766-token paged serving passes in224.80s. The21 Nov generic
  smart-config layer supersedes the fixed Contiguous default: canonical `QwenCuda` uses
  Enabled mode and Auto selects Paged64/64 when it preserves weight residency, while user
  values still win per knob. Final CUDA admission independently re-observes free VRAM from
  the original actor and clamps the provider envelope before allocation.
- [~] Preserve complete recurrent/conv/KV state history, chunk continuation,
  cancellation/quarantine and readback owners at512/1K/2K/4K/8K/16K, then32K.
  Public4K/8K/16K execution proves the current chunk-continuation/serving path;0.8B32K
  has one full retained public-SDK pass and2B32K now passes the full32766-token retained
  cell under explicit Paged64/64 in224.80s. Canonical default2B32K/1024 also physically
  Auto-selects that paged policy and passes through the live actor-side VRAM clamp. The
  independent populated all42 archive is absent on L5, so32K **numerical** closure remains
  open; use the retained32768 qualifier and current smart/storage policy rather than
  adding another context fixture or restoring the obsolete refusal assumption.

23Oct allocation/boundary adoption: [shared pools, layouts and transfer APIs](../cpu-gpu-optimization/SHARED_MEMORY_AND_BOUNDARIES.md).
Two independent source audits are reconciled there; implementation remains open.

- [~] Bounded completed-root backing reuse is adopted in the shared resident layer.
  `ResidentPool`/`BackingPlane` retain one charged physical allocation while every
  checkout receives fresh `BufferLeaseId`/allocation generations. `ResidentReadback`
  and `ResidentReady` retain the checked-out lease/use; a set returns idle only after
  the device ledger proves every backing view idle. Failed/unknown retirement poisons
  the use and fences/quarantines instead of reusing it. CUDA-forward/HIP source
  sessions install this pool through `install_window_root_pool`. Remaining work in
  this roadmap item is the broader authenticated transfer-slot/ring and physical-
  backing identity adoption across source/staging paths; do not add another root pool.

### Mechanism adoption — 21 Oct follow-up

Source comparison: [families09–13](../fabric-vnext/PRIOR_ART_AND_REVALIDATION.md).
The following extends existing owners; source-byte qualification is not inference.

- [~] The first CUDA-forward source-page transfer cleanup now uses the existing
  **owned authenticated window** boundary directly. `TensorWindow` remains the exact
  source/cache/authentication owner and already carries the real `TransferStaging` lease;
  CUDA wraps only that owner in an `Arc`, installs it in the page's existing pending state
  before enqueue, and the original actor reuses its generic bounded owned-window H2D
  primitive. The existing page+consumer `sync_buffers` checkpoint is still the only serial
  reuse boundary. No payload `Vec`, second `Bytes`, CUDA pinned staging allocation, new pool
  or new retirement ring exists on this path; HIP/non-CUDA serial representation remains
  unchanged by cfg. The earlier `b839920` source-side pinned experiment is superseded: the
  CubeCL pinned `Bytes` controller has no cheap `duplicate`, so `bytes.clone()` deep-copied
  to Native and the generic writer then staged to pinned again. A cache-promotion variant
  (41.00s) and moving the pinned `Bytes` directly into the writer/drop-queue lifetime
  (44.88s) were both rejected against the same 2B/32K Contiguous/Streamed prompt48 cell.
  The final retained-owner actor upload passes that exact cell at **38.46s**, versus39.36s
  at `b839920` (~2.3% faster), with exact replay/frontiers, independent sessions and clean
  shutdown. The earlier direct SSD→pinned/cache-bypass prototype remains rejected at41.77s.
  The next simple overlap attempt is now rejected too: generalizing the existing two-slot
  retirement ring to CUDA while keeping one device page/same stream passed strict checks,
  but matched same-tree Contiguous/Streamed2B32K/prompt48 measured **38.323s serial vs
  39.281s ring** (~2.5% slower). The Qwen consumer/selector and temporary Contiguous policy
  switch were removed; an Auto control at24.267s chose paged state + resident weights and did
  not exercise this fallback. Keep the reusable mechanism: CUDA `OwnedCudaEvent` and HIP
  `OwnedHipTransferRetirement` directly implement `RetirementMark`; the zero-cost
  `CudaTransferRetirementRing<Owner>` / `HipTransferRetirementRing<Owner>` aliases reuse the
  existing generic bounded ring with no wrapper allocation or model policy. These dormant
  primitives are available to Gemma, larger streamed models, other CUDA/HIP devices or
  workload shapes that can separately prove exact ownership/admission and a measured benefit. Do not re-enable the
  rejected Qwen one-page selector merely because the primitive exists. A future second device
  page or copy stream still needs separate physical admission and a real workload case that
  requires streamed weights. No benchmark fixture/evidence pin was added. Direct/async source
  IO remains future work only if it composes with the verified cache/miss policy instead of
  bypassing it.
- [~] **25 Nov matrix window/transfer follow-up:** `7b36a879` and
  `0342e103` share authenticated window row validation, original owned CUDA
  H2D for cold packing, and the existing streamed pending/reuse checkpoint;
  resident access is direct, HIP retains its actual event retirement ring.
  Portable serial staging has an admitted copy/bounce bound. No new page
  allocator or cache. `fdfb467f` real Qwen 0.8B resident/streamed exact
  B1 full logits/all42 and native B4 tokens/scores/all42, streamed
  cancel/discard/retry, SDK C1 and native HIP regressions pass. Fresh
  compiler contexts avoid the cumulative PTX limit hit in the first
  combined comparison; do not raise the budget.
- [x] **25 Nov parameter materialization/retirement:** 687d9a24/06df027f/
  43928332/f4e09428 share authenticated complete parameters, exact storage policies
  and admitted staging via the original initialization. Retain sealed
  descriptor authority, retire raw/conversion backing only after actual
  completion, quarantine on uncertainty. Portable logical Write/shared
  Bytes handles padded views; native full-allocation matrix/page upload
  remains strict. L5 actual cold-ready/shutdown host staging baseline and
  resident/streamed exact B1/B4/all42 pass. X2 HIP V2 C1/C8 replay/
  retirement, artifact 30/30 and conversion 3/3 pass.
  X2 HIP portable typed slice 1024/2048 matches existing CPU/PyTorch
  references and original retirement (test-only typed refusal correction).
  Full isolated gate: 2393 Rust test executions, zero failures, 101 explicit skips; release/installer/scripts pass.
  Broader IO/cache/eviction and unknown-work recovery remain open.
- [~] Canonical physical buffer identity now exists in the model-neutral device
  ledger. `DeviceBufferIdentity` is an opaque process-local **ledger namespace +
  allocation owner + exact byte range**: direct allocations are owned by their original
  lease allocation, while pooled/aliased views name the retained `DeviceBackingId`.
  The non-wrapping ledger namespace prevents identical local lease/backing counters from
  separate resident services from comparing equal. Equality/`same_allocation`/`overlaps`
  therefore describe real storage rather than hashes, chunk coordinates or backend
  handles. `DeviceEventLedger::buffer_identity` is the sole public constructor, and
  production overlapping-alias admission now uses the same identity semantics. The first
  resident consumer is the source-page immutable-cache/output alias guard: both HIP and
  CUDA paths validate all outputs through shared `ResidentService::overlaps_any`, which
  checks service ownership and performs one ledger lock with no heap allocation or
  per-lease identity field. The same primitive now replaces backend-handle range checks in
  the native B4 embedding preparation path for output/table/status and feedback aliases;
  its four-packet diagnostic pairwise check simply reuses `overlaps_any`. The production
  CUDA-forward body now has the first **prepared-set** consumer too: shared
  `ResidentService::pairwise_disjoint` validates the complete deduplicated resident lease
  set under one ledger lock before binding, while `BufferRange`/`OwnedRanges` remain only
  for their legitimate kernel-handle geometry role. The prepared streamed BF16 vocabulary
  head now reuses that same helper for its weight-staging/input/output lease triple, so
  distinct logical lease IDs cannot hide overlapping physical backing before the existing
  two-slot authenticated retirement ring starts. The ring, source-owner lifetime and
  same-stream overwrite/retirement protocol are unchanged; no second transfer abstraction
  was added. The production HIP resident-text path now uses the same authority too:
  cold workspace owners are pairwise ledger-checked once, while per-request root binding
  uses a one-lock incremental disjointness check against that already-validated workspace
  plus earlier new roots. This preserves the old O(root*workspace + root²) validation shape
  instead of rechecking workspace² on every token, and keeps exact handle ranges only for
  execution-view length/binding geometry. The helpers allocate nothing internally and cache
  no identity into leases. HIP source/public composition checks and the two existing host
  source-admission tests pass; X2 physical execution remains environment-gated. Existing B8
  public-SDK Contiguous/Paged execution remains exact/clean, and the retained 0.8B
  context1024/prompt48 public-SDK replay cell passes again after the shared helper refactor
  with exact tokens/frontiers, independent sessions and clean shutdown. No new alias fixture
  was added. Six backing-ledger tests cover cross-ledger separation, direct-vs-backed
  identity, exact offsets/ranges, overlap/disjoint aliases, continuous charge, cancellation
  and unknown fencing. Remaining adoption is to query this identity only where additional
  graph views or transfer consumers actually need it, without mandatory hot-path bookkeeping.
  Encoded/captured/queued readers still remain part of the broader retirement work.
- [ ] Add measured lifetime-aware scratch reuse/phase lending only when no live
  root, graph, transfer or reader needs the range. Price borrowed capacity,
  old/new COW copies and following decode residency; do not import a hidden arena.
- [ ] Protect demand/decode hotsets from transient prefill and unused predicted
  reads; compare protected segmented/recency/frequency policies under topic shifts.
  Different source codecs use byte-size classes under one cap. Cache policy may
  change residency, never source routing, expert count or arithmetic silently.
- [ ] Separate known source lookup IDs, dense next-layer windows, produced-state
  restore and predicted expert prefetch, while sharing fair bounded IO/host/device
  admission. Optional direct/async IO retains the same hash/short-read/cancel
  contract. A fully resident path performs no mandatory cache-miss bookkeeping.
- [~] Common-frontier prefix reconciliation is now implemented model-neutrally in
  `zerogravity-engine::state_cache`: `PrefixDomainCheckpoint` supplies each required
  domain's retained-through frontier and zero-based checkpoint alignment, and
  `reconcile_prefix_frontier` returns the largest request-bounded frontier legal for
  every domain. The hot check is allocation-free O(domains), uses an overflow-safe
  bounded LCM and returns0 when no nonempty common aligned checkpoint exists. Exact
  partial-tail COW is **already closed by the existing paged-state path**, not by this
  frontier algebra: `share_prefix` retains an immutable physical tail page with a narrowed
  valid extent; `fork_for_append` transactionally allocates a fresh page and emits a
  source→target copy for exactly the valid tail; the append plan pins both handles, the
  resident submission clones those Read/Write leases until physical completion, and only
  Ready candidate pages can enter the atomic root/domain swap. Displaced domains drop only
  after the new root commits. Existing physical materialization/boundary/source-fork
  qualifiers prove fresh generations, immutable source bytes, exact partial-tail copy,
  zero inactive tail and complete retirement. Do not add a second COW owner abstraction.
  Approximate truncated replay and moved-message reuse stay outside exact mode.
- [ ] For dense27B, compare layer-major/row-cohort source-window reuse against
  extra activation spill, retained states, IO amplification and fair decode
  progress. First correct execution may itself require streaming; no full-resident
  runtime is assumed feasible under the declared5GiB target.

- [ ] **Next SSD source execution:** integrate accepted original-index
  owned windows and an async I/O/readiness model with
  original CPU/GPU TensorSource and BufferLease, cancellation,
  cache/eviction/ABA and independently trained full-logit/StateRoot
  parity on real large weights.

- [ ] Shared one-process pipeline residency: source-exact immutable
  model/component buffers, per-session private StateRoots, one
  ResourceArbiter (UMA/GPU/RAM/SSD and device queue), cross-model
  lease/zero-copy only when physical placement, codec and lifetime
  permit it. Do not replicate weights per route or release a
  GPU buffer before actual completion/quarantine retirement.
- [ ] Prioritize Qwen3.5 2B resident then Qwen3.8 27B SSD
  streaming and Gemma4 E2B/26B/31B, then sparse Qwen Flash-Next
  learned 51B n-gram bank and 4B MTP head placements. Compare
  source-real logits, resident/streamed StateRoot, cold/warm
  TTFT/ITL, I/O/read amplification and throughput with full
  physical/cancel/error gates; live audio's soft deadline may
  demand resident codecs and refuse cold SSD layouts.

- [~] Host scopes share one original physical backing constraint
  (cbd2c119/197c2e26); all host lease admissions/retirements/partitions use
  the same arbiter. First observed ceiling and later known cgroup constraint
  separate; actual source/control/context cold fit, no hot OS polling.
  Qualified HIP intersects driver/local VRAM without summing host/GTT.
  Real CUDA and HIP source regressions pass; initial lifetime-upper-as-growth
  check corrected without weakening logical bound. Remaining direct/legacy
  unadmitted owners, general UMA backing alias mapping and non-Linux/OS
  hard limits still need qualified consumers. a6548863 shares
  original Linux HIP preadmission with the ordinary portable owner and
  guarded exact-adapter Vulkan local fit; same declared physical placement
  does not establish common backing or zero-copy. Actual portable HIP/Vulkan
  two-source healthy/unknown and peer refusal/retry pass.
  3b5a520d/fc38db03/e1decff5 close bounded named Linux Vulkan original
  service reuse and local fit; actual cold peer refusal/raced/warm reuse
  and independent envelope retirement. ce83cc18 exposes actual retained
  capture/cache/pin/accepted replay facts without another backing owner;
  original retirement/unknown retention remains authoritative.
  14bbbd48/5d952364/5a7535e7 qualify exact coherent Vulkan host producer
  on original managed backing/range; synchronous borrowed copy under
  exclusive Write and actual prior barrier, original Ready, no second
  charge. Actual GPU full/subrange/neighbor consumption and retirement,
  foreign/extent/duplicate/HIP refusal. General device-write host reads,
  foreign imports and aggregate UMA capacity remain unqualified.
- [ ] **Paged hybrid state allocator:** extend original leases/StateRoot with
  finite page pools/block tables, generations, valid tails, charged metadata
  and peak COW/candidate memory. Retain a qualified contiguous policy and typed
  recurrent/conv checkpoints. Pin encoded/captured/queued/in-flight readers;
  reclaim only after real completion, preserving cancellation/quarantine.
  Design and physical acceptance: [batching/paged state](../serving-and-speculation/BATCHING_AND_PAGED_STATE.md#paged-state-allocator--memory-plan).
  Signed `0027c28` lands the logical-only shared block-table/COW planner:
  exact source/numerical/domain/layout + semantic page/unit compatibility,
  immutable full-page sharing, partial-tail COW, transactional allocation
  refusal and copy/write owner pinning. It deliberately owns no device allocator
  or Ready/root authority. Signed `54340a6` now binds it to a finite
  `ResidentPagePool` over existing `ResidentPool`/`ResidentLease` physical
  backing/generation/event/quarantine ownership. The CUDA physical qualifier
  passes finite pressure, fresh reuse generation, fork/read pinning, completed
  GPU readback reuse and submitted-unknown fencing/quarantine that diagnostic
  sync cannot reclaim. Signed `1eb6e0f` adds actual COW materialization under
  those original leases/events: fresh-page zero, partial-tail device copy and
  append H2D ranges physically pass page2048/unit512 with valid[2048,512],
  immutable source, zero inactive tail and complete retirement. Model KV
  block-table lowering remains open; recurrent/conv domains remain typed
  contiguous checkpoints. Signed `3ac2059` adds a typed paired K/V paged-domain
  representation and bounded gather-to-contiguous adapter. RTX3060 frontiers3/4/5
  around a four-token page match exact contiguous K/V bytes under a four-page
  peak cap, including boundary COW, full-page sharing/backing reuse, immutable
  parents, zero tails, capacity refusal and final release. At `3ac2059` it was
  not yet selected by `ResidentSession::Domain`. Signed `dc6a188` adds transient typed K/V
  staging plus device-to-device scatter from the unchanged contiguous candidate
  ABI into private pages. Physical prior3->candidate4 stays under one original
  flight, does gather2/prefix-copy2/scatter-COW2/scatter-append2 with no host
  readback after input, preserves the parent and retires all pages. Session
  integration and full-model parity remain the next allocator/COW gate. Signed
  `53336b3` adds the canonical paged-KV `Domain` representation and the exact
  original root-swap helper used by single-session commit; physical roots0->3->4
  publish with initialized page ownership, exact displaced parents and full
  retirement. Production ordinary sessions still select contiguous KV. Admission
  review rejects a separate full prior+candidate staging pair on top of paged
  state because that becomes a third state-sized envelope at full context.
  Signed `ef9e4d4` adds the ordinary KvInPlace execution contract: exact fresh
  prior/candidate staging alias, no zero/prefix-copy preparation, physical
  prefix/new-row/tail exactness and clean retirement. Next split ordinary root
  storage into admitted vector/page/staging pools, allow only exact initialized
  current-root full pages as inherited Ready state, and add paged snapshot/read/
  restore before selecting the production session route. Signed `93468b1`
  closes those semantic gates: paged partial/full snapshot +4->3->4 restore pass;
  Ready requires only new/COW page Writes and proves2 inherited full pages at
  4->5. A pure hybrid inventory plan now proves vector/staging/page maxima stay
  inside the old root byte envelope and rejects insufficient fork headroom.
  Signed `cb57e1d` constructs the real Vector/staging/page pool owner and
  verified-source installer. Physical4-vector-root +1-staging +24-page maximum
  equals the old67584-byte envelope exactly, reuses all idle backing and retires
  to resident0. Initial hybrid roots are zeroed Vector + empty paged KV; candidate
  allocation still refuses without the current root. Signed `b9b04aa` wires
  current-root-aware candidate execution: Vector candidate + one staging set +
  per-KV paged append under one exact submission, gather before the ordinary body,
  scatter after, Ready only for Vector/fresh-COW outputs and paged Domain creation
  after completion. Physical one-Vector/two-KV base3->4 is exact with gather4/
  scatter8, five Ready outputs, exact continuation/tails and final resident0.
  Signed `1413f72` adds the explicit low-level source policy while production
  registration stays Contiguous. Paged policy installs the accepted hybrid pools
  only for explicit page_tokens/max_append_tokens, enforces B1 and append bounds,
  and has an original-HF Contiguous-vs-Paged full-vocab/all42 page-boundary
  differential. The real L5 managed cache now contains approved0.8B/2B snapshots;
  original0.8B page4/append4 passes full-vocab/all42 at3/4/5/9.
  Signed `398e446` adds the matching paged B1 lifecycle target:
  prelaunch cancel, abandoned Ready, cancel-after-Ready discard, page-boundary
  commits, exact all42 restore and shutdown. Signed `3041457` corrects restore
  qualification to fresh root/epoch publication at the saved frontier.
  Cold-paged0.8B lifecycle is accepted by retained exit0 dotlink job
  `9feb1394...` with `contiguous_warmup=false`, exact lifecycle/all42 and
  shutdown. Signed `e6aac53` leaves the qualifier cold-only. Other null-exit
  attempts are signalled-Bubblewrap infrastructure events with zero cgroup
  OOM/pids and no observed dotlink restart/poll-failure evidence, not model
  failures. Deployed dotlink v0.17.3 records a signalled child as
  `Completed + exit_code=null + success=false` via `ExitStatus::code()==None`;
  main's richer signal enum is not deployed. A direct no-inner-supervisor run
  still reproduced null exit. Dotlink v0.17.4 follow-up corrects the earlier
  quiet-job interpretation: every connector-initiated stop is now logged, and
  the relevant window contains only an explicit `job_cancel`; a silent long
  sleep survived until cancellation. Earlier SIGKILL9s therefore belong to the
  surrounding harness/orchestration layer, not a dotlink quiet-job watchdog.
  With a heartbeat sidecar used only as harness plumbing and a foreground model,
  original2B
  page4/append4 is accepted: `38c1f321...` differential exits0 in703.17s with
  full-vocab/all42 exact at3/4/5/9; `744f36fd...` cold lifecycle exits0 in
  438.18s with exact cancel/abandon/restore/all42/shutdown. Signed `6b920a0`
  owns the native-GPU harness repair: reuse existing Bubblewrap user/PID
  isolation, seccomp-deny socket/io_uring creation when Bubblewrap networking is
  shared, retain outer user+net unshare otherwise, expose `--isolation-info`,
  and require `--require-private-network` for loopback callers. Signed `4688cba`
  adds recognition of an already-entered child netns only when self is loopback-only,
  PID1's network view differs and no socket FDs are inherited.31/31 harness tests
  plus real child-net loopback+CUDA smoke pass. Direct shared-net L5 still refuses;
  an explicit `bwrap --unshare-net --bind / / --dev-bind /dev /dev --` wrapper can
  supply the required private loopback namespace. Both small approved models clear source-real paged B1
  state/lifecycle. **19 Nov original0.8B also clears true in-flight cancellation:**
  a real post-enqueue/pre-Ready launch cut proves Vector/staging/page ownership is
  held until known physical completion, cancellation retirement creates no Ready
  or initialized candidate Write, committed root/all42 stay exact, pool occupancy
  returns exactly, replay continues and shutdown is clean. A deliberate submitted
  future drop proves the existing fail-safe unknown path fences the service and
  quarantines the pending event,396 handles and completion owners without pool
  reuse or root publication. Two externally SIGKILLed attempts remain incomplete;
  the terminal known/unknown runs pass. **19 Nov high-level selection is now
  explicit but still non-default at the19 Nov checkpoint:** `QwenCudaWithStatePolicy`
  carries public `QwenCudaStatePolicy::Paged`; the21 Nov smart-config layer supersedes
  the fixed Contiguous default while retaining this API as a user override. The
  `page_tokens` remains explicit. Native rows4/8 now share the same Hybrid pool
  and per-lane candidate abstraction: paged gather/body/scatter stays under the
  original cohort submission and only actual fresh/COW outputs can become Ready.
  Contiguous B8 keeps its existing optimized KV transition; paged uses the simple
  already-qualified `KvInPlace` append path. Focused selector/policy, strict clippy
  and serving-composition checks pass. The compact original0.8B native transport
  parity cell is now terminal-green for B2/B4/B8 prefill/decode/all42 (306.84s,
  clean shutdown); two earlier external-SIGKILL attempts remain incomplete only.
  Public SDK is also terminal-green with8 concurrent page-boundary requests,
  native B8 on both Contiguous/Paged, exact returned IDs and clean shutdown
  (340.78s). Public HTTP now passes the same workload under the proven child-private
  netns: native B8 on both, exact IDs, clean shutdown in358.07s. Prefix reuse and
  overlap are still later.
- [ ] **Complete-domain prefix reuse/COW:** the first physical fork substrate is
  accepted. `ResidentSession::fork_shared_prefix` seeds only a fresh destination,
  validates same source/service/capacity/all domains and publishes cloned immutable
  owners under the destination's own replacement root; resident-text usage additionally
  requires the same resident model. Original0.8B paged page4 prefix3 -> fork ->
  append1 matches independent replay for full logits/all42, keeps the cached snapshot
  immutable and retires cleanly in179.13s. No replay/readback/copy occurs at fork.
  The bounded lookup/eviction substrate is now implemented in the engine:
  `2df8cbb3` supersedes numeric compatibility placeholders:
  `PrefixCompatibility<K>` binds the actual typed prepared state key and sharing
  scope; `PrefixCache<U,T,K>` keeps exact units + immutable `Arc` payloads under
  entry/weight caps, does allocation-free greatest-prefix/newest-tie lookup, refreshes
  duplicates and evicts FIFO. It creates no restore authority. **Explicit scoped
  worker integration is now accepted:** nonzero `PrefixSharingScope` travels beside
  the admitted request; ordinary requests stay isolated, explicit SDK calls opt in.
  Restore is allowed only into a fresh executor state and must match its actual
  frontier; cache insertion happens only after committed state-only prompt progress.
  Qwen enables retention only for paged state, with model-local `active` entry and
  `active*context` semantic-token bounds. Original0.8B page4/max_append64 prompt65
  physically proves65 warm /1 same-scope /65 different-scope model-token work,
  identical generated ID and clean retirement in172.98s. The first run exposed and
  fixed cache-before-resident retirement ordering. Trusted server-side HTTP scope
  injection is now accepted: one `ServerBuilder` scope is fixed by the embedding
  application, absent from the wire format, and unaware services fail closed. The
  physical original0.8B prompt65 HTTP proof records65 warm /1 same scope /65 different
  server scope with exact output ID and clean shutdown in171.97s. **Actual FIFO/
  weight eviction with live snapshot owners and explicit stale-scope cache invalidation
  is now accepted.** `invalidate_prefix_scope` is the trusted retained-cache purge and
  reports exact removed entry/weight totals; it does not cancel already-admitted
  work. Stop/drain stale-scope admission first; server stop/scope switch alone does
  not purge.
  Qwen uses `2*active` entries and `active*context` semantic weight. Physical active1
  page4/max_append64 proves prefix64 FIFO oldest miss/newer hit, purge2/128 + invalidated
  scope miss, and independent512-weight pressure: prefix320 hit1 while evicted prefix256
  makes prompt257 replay257; final purge2/448, repeat purge0, clean shutdown in
 179.12s. **Externally imposed resident page-pool pressure is now accepted:** a
  qualification-only owner pins real pages from the same finite pool around a cached
  prefix64. Original0.8B page4/max_append64 holds5952 pages, fills6144/6144, gets
  prelaunch Capacity without root mutation or vector/staging leakage, then after
  release reproduces the complete baseline logits exactly and retires all pages
  before clean shutdown in168.51s. One startup SIGTERM attempt is incomplete only.
  Minimal production diagnostics expose current prefix-cache occupancy/bounds and
  paged-pool allocated/idle/occupied/max/page-byte values. No cumulative hot-path
  pressure counters were added. External host/device OOM and future multi-checkpoint
  domain sets remain outside this checkpoint.
  **25 Nov typed compatibility/admission follow-up accepted (`2df8cbb3`):**
  original resident service/plan/source/geometry/numerical/port/storage identity
  is shared by snapshots and sessions; independent preparations cannot reuse state.
  Restore/fork validate source/service/capacity/complete-domain/lease generations
  and paged logical frontiers and publish through the same root swap. State-only
  lookup excludes the last token (prompt64 against cached64 replays64, correct
  output). Admit cache backing before native prep; bound retained token arrays
  plus one incoming prefix; charge actual variable cloned snapshot metadata
  alongside existing control allowance. Drop cache and backing before resident
  retirement. Physical fork/restore, paged/contiguous B1, scoped reuse/eviction/
  exact-length/HTTP and native HIP regressions pass. No new portable persistence
  or cross-owner/provider restore. Missing recurrent state still requires an
  earlier complete checkpoint/recompute, never a KV-only full hit. Exact gates and serving owner:
  [prefix design](../serving-and-speculation/BATCHING_AND_PAGED_STATE.md#complete-domain-prefix-reuse-and-cow--memory-plan).
- [x] Bounded explicit native GGUF CPU committed persistence (1d5c4ada):
  optional state-checkpoint, source-derived compatibility and exact v2
  extent/SHA256, original diagnostic v1 body, same-directory atomic IO,
  original host import lease retained until last immutable reader and
  SessionAuthority replacement. Actual 0.8B/2B fresh-allocation exact
  continuation, corruption/wrong-model/budget/stale-draft refusal and
  final reader retirement. No prompt history, sampler or prefix grant.
  Diagnostic typed F32 contiguous import compile compatibility restored at
  35629e6c; non-F32/paged import refuses, no new physical qualification.
- [x] Bounded native HIP V2 contiguous F32 committed persistence
  (804d4882/d9b25205): original static source revision, exact prepared
  compatibility, committed snapshot, bounded file and native-plane decode,
  original host workspace/root pool/Ready/SessionAuthority; real HF 0.8B
  same/fresh-process exact all domains/full-vocab continuation, corrupt/
  stale refusal, known retirement and actual unknown upload retention/fence.
- [ ] Extend to other qualified resident layouts/providers and general
  compatibility/security/tenant store UX, disk capacity and
  restore-versus-recompute. Diagnostic portable checkpoints are not
  product cross-provider persistence.
- [ ] Add immutable source extents and bounded coalesced IO/materialization with stable logical tensor identity, genuine copy readiness and original IO/device reader leases.
- [ ] Protect encoded-but-unsubmitted/captured expert reads and generation ABA; support mixed-codec expert size classes under one byte cap, source-exact routing and hot-cache preservation.
- [ ] Add bounded PLE/Engram lookup rows and separately governed disk state/media tiers; fully resident execution must incur no mandatory IO or host cache dispatch.
- [ ] Test source-exact resident/streamed parity, short/corrupt IO, cancellation, safe victim refusal, SSD QoS and actual physical lifetime before eviction/free-space claims.
- [ ] Optional direct/async/platform IO needs equivalent semantics and explicit support; large memory-pressure/SSD experiments require approved hardware/source scope.

- [ ] Distinguish logical envelope retirement from driver allocator pages/pools, fragmentation, cross-process use and actual OS release. Driver VRAM/GTT usage/max counters are not reservations or immediately free bytes.
- [ ] Prove trusted teardown/recovery before reclaiming unknown-work handles or clearing a fence. Diagnostic service sync/readback permits inspection/exit only and cannot synthesize Ready, retire unknown events or authorize reuse.

## Committed

### `bd277cf76673` — shared host domains and device backing retirement

Related source commits: `35c9962d8633` (core-device-backing), `3e89f1919993` (gpu-resident-native-scc).
Aggregate source21 qualification applies to the assembled tree; no per-commit
build or general model/backend grant. Historical failures keep their source scope.

#### Mechanism adoption — 21 Oct follow-up

- [x] **Original-index owned tensor windows:** existing SourceWeights
  factory prepares a sealed VerifiedTensorSource with one original source
  identity, authenticated complete index/shard/header/bundle closure and
  retained opened descriptors. Whole SHA256 scanning is bounded4MiB;
  only full-width original OutputInput matrix rows can materialize.
  TensorWindow owns immutable staged bytes, exact original kind/shape/
  offset/row geometry and source owner through final drop. No borrowed
  whole TensorSource implementation or55GB resident allocation. Existing
  resident4GiB path remains unchanged. Original host ResourceArbiter
  admission precedes scan/window allocation; charge includes retained
  extent-offset metadata and carried descriptor vector capacity. Metadata
  is capped128MiB; labels/geometry/read counts are bounded. Cancellation
  checks retain synchronous IO owners until completed; pre-cancel/drop
  coverage does not prove asynchronous mid-read cancellation.

- [x] **Actual original Qwen3.8-27B source-window qualification:** exact
  revision1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0, acquired snapshot
  98cea13c169310196c4d8a113765f8fe58ab7a7961f0d1be69212c70dba8015e.
  One actual55,563,006,776-byte scan verifies all18 weights shards,
  original1199-tensor index/header closure and unchanged bundle digest.
  Twelve actual BF16 full-width row samples across QKV/embedding/last
  down-projection/head include four authenticated extent crossings;
  same-open-inode independent raw reads match every byte. Peak selected
  staging8,388,656B includes retained offsets; final reservation0 after
  the last window drops its source/metadata/FD ownership. Header/source/
  occupied-ledger refusals, pre-cancel, wrong axes/rank/name/ranges and
  attempted whole embedding materialization refuse without leaked charge.
  Root scan completed82.847s under512MiB address cap; measured process
  peakRSS17,328KiB. Configured metadata64MiB/host pool128MiB exercises
  the real shared ledger; it does NOT independently attest free RAM,
  account kernel page cache or qualify physical host admission/inference.
  Initial direct-rustc LTO link failed on dependency bitcode before payload
  execution; locked/offline isolated harness build and actual run passed.

- [x] **Window verification:** nine new synthetic ownership/source tests
  and seven SSD extent tests pass; exact mutation/short-read/rename,
  staging/metadata refusal and retained lifetime cases. Complete isolated
  check1202 Rust/0failed/69ignored/248 suites plus18Python/release/installer/
  Nix; strict CUDA/Vulkan/qualification Clippy and both approved original
  cache-direct/HF-import release routes pass full248320/all42. No GPU
  upload/Ready or model-root publication is performed by this source API.

### 35b9093 — source-only verified SSD extents

- [x] **Verified source-only SSD extent foundation:** original opened
  descriptor, SHA256-pinned complete chunk manifest, checked source
  offsets and per-range hashes, 4MiB chunk/32MiB read bounds,
  coalesced positional file IO and original ResourceArbiter
  transfer-staging admission before allocating/reading. Exact
  byte-window materialization returns immutable leased slices, never
  unsafe borrowed mutable-file views. Tests cover exact reads,
  truncation/hash mutation, path rename, rollback, insufficient
  host memory and sparse >5GiB metadata-only source.
  Six SSD-focused tests pass, and the entire isolated workspace
  gate passes 1,147/0 across 241 Rust suites. The Nix filtered
  source-integrity derivation cannot run offline because the
  pinned nixpkgs flake input is missing (not a source test failure).
  No trained resident-versus-SSD model, device copy or eviction yet.

### 6d74f76

- [x] Physical arbiter, original GPU leases/quarantine and committed session/checkpoint foundations accepted; global host/UMA, full-state prefix manager and SSD model streaming remain open.

## Tests and verification

- [ ] SSD-01..32: run the [full source/residency suite](research/SSD_STREAMING_IMPLEMENTATION_ROADMAP_AND_ACCEPTANCE_2026-10-15.md) for each claimed backing/backend; mock tiers cannot qualify physical IO or trained streaming.
- [ ] SSD-14/15: encoded-but-unsubmitted, queued and captured readers prevent generation-ABA slot reuse through actual GPU completion/cancellation.
- [ ] SSD-21/22/24: mixed Q2/Q4 expert sizes share one byte cap with safe victims and fair progress; hot-cache retention cannot bypass admission.
- [ ] SSD-32: an authorized original trained streamed model matches complete resident logits/StateRoot; measure cold/warm IO, staging, OS headroom and genuine resource lifetime.
