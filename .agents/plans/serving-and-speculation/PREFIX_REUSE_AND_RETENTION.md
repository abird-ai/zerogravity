Author: Project owner
Co-authors: GPT-6
Owner: @pvl

# Prefix reuse and cache retention

11 Dec 2026 — original user-directed delivery plan; selected
implementation/measurement follow-ups through 13 Dec.
[Current handoff](../../docs/CURRENT_HANDOFF.md).
Stages1–3 accepted in measured native HIP scopes; Reference64
decoded completion roots remain private (canonical prefill fallback).
[Final partial-hit guards and measured index](evidence/ROCM_PREFIX_STAGE3_QUALIFICATION_2026-12-12.md).
Native host images, bounded RAM/SSD tiers, H3e/H8a conservative
restore, H4/H8b/H8c placement and H5–H7 explicit resident value
policies accepted in measured scopes. H8c reuse/marginal backing
rank and reused-RAM spill veto remove mixed disk restores; higher
final resident occupancy, rank-only rejected. [H8d](../memory-and-streaming/evidence/ROCM_SUCCESSIVE_ADMISSION_SPILL_SCREEN_2026-12-13.md) successive-admission screen neutral and rejected.
[H8e](../memory-and-streaming/evidence/ROCM_REPEATED_IDLE_RESTORE_2026-12-13.md)
retains the already committed checkpoint on a direct idle RAM hit
with prior successful reuse. No extra upload; faster repeated 8K
hits at the cost of retained backing and a slower displaced mixed hit.
[H8f](../memory-and-streaming/evidence/ROCM_IDLE_BACKING_SPILL_VALUE_2026-12-13.md)
avoids optional SSD writes when the pool already has the predicted
gain idle. [H8g](../memory-and-streaming/evidence/ROCM_DIRECT_EXPORT_VALUE_2026-12-13.md)
defers oversized direct exports for small misses when ordinary
admission predicts eviction and the first append fits. No default change;
independent tier eviction and adaptive admission remain open. See [local prefix tiers](../memory-and-streaming/LOCAL_PREFIX_TIERS.md)
and [H8c evidence](../memory-and-streaming/evidence/ROCM_TIER_PLACEMENT_VALUE_2026-12-13.md).
Original design/pending language below retains historical context; the
live TODO and accepted checkpoints control continuation.

## Activation and scope

**Activated explicitly by the user on 11 Dec 2026.** Kernel optimization
is parked at signed checkpoint `6a0bf4eb`; its baseline, evidence and open
work remain intact. The serving TODO owns ordered delivery and validation.
The first practical resident prefix reuse path works on original native
HIP 0.8B/2B, including independent shared-prefix cohorts. See the serving
TODO for the accepted resident/eviction scope and current advanced
retention milestones.

Deliver in this order: **practical prefix reuse → practical eviction →
better prefix reuse → better eviction/retention, including tiering.**
Ship useful end-to-end behavior at the first two boundaries. Do not
require radix indexing, advanced admission scoring, a cache policy DSL,
RAM/SSD tiers, or all-provider parity before useful resident caching.
The owning [serving TODO](TODO.md#deferred-prefix-reuse-and-cache-retention)
is the single live checklist; memory work uses the same milestone order.

## Existing architecture and invariant boundaries

At the planning checkpoint 66768f3a, the shared engine has a bounded
semantic PrefixCache (longest exact retained prefix, FIFO), immutable
snapshots and page COW, typed state compatibility and physical leases.
CUDA paged scoped prompt-only reuse is qualified; ordinary CLI serving
does not configure the sharing scope, native HIP cross-request reuse is
not enabled, and HTTP conversation resources retain message history,
not the resident model session. Selected HIP direct paging and cached
decode do not themselves provide inter-request reuse. Recheck on
activation rather than treating this snapshot as a permanent limitation.

Logical prefix matching, retention/eviction, physical page placement,
and state publication are distinct responsibilities. Reuse StateRoot,
SessionAuthority, ResidentLease/page pools and ResourceArbiter rather
than creating another allocator, refcount authority, state store or
model-specific cache. The existing
[complete-domain contract](BATCHING_AND_PAGED_STATE.md#complete-domain-prefix-reuse-and-cow--memory-plan)
and [elastic residency contract](../memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md)
remain authoritative. vLLM-style paged backing and SGLang-style radix
indexing are complementary, not alternative physical execution engines.

All stages preserve:

- Exact effective token/content history, source and component revision,
  tokenizer/template/processor/adapter, position policy, numerical and
  domain/layout compatibility, and trusted authorization scope. Never
  infer cross-tenant sharing from a token match, conversation ID or
  client-supplied cache key. Ordinary authorized conversations should
  work without manual cache management; missing authorization is a miss.
- Greatest jointly restorable committed frontier across every required
  domain, including attention KV, recurrent/GDN and conv state. A token
  match or KV-only hit is not a full restore. Preserve the actual
  consumed-token frontier and terminal feedback boundary; the last
  emitted token need not yet be consumed by the model. Verify re-rendered/
  retokenized history, including assistant output and template delimiters,
  instead of assuming an append-only string is an exact token extension.
  Recompute the necessary terminal token/readout or unmatched suffix.
- Independently owned continuations; only immutable completed state is
  reusable. COW changed shared state and keep private sampler, RNG and
  grammar/task state. A cache is an optional optimization, not the sole
  authoritative copy of a suspended live continuation. Scope invalidation,
  reload, cancellation and unknown completion preserve original ownership,
  retirement and quarantine.
- Bounded semantic metadata and actual physical backing. Shared allocations
  are charged once under their owner; temporary copies, reservations and
  staging are also admitted. Dropping an index/cache reference is not proof
  that memory is physically reclaimed. No memory, IO, policy or host
  callbacks in the per-token kernel path.

## 1. Practical prefix reuse — useful resident cache first

Use the existing bounded exact-prefix index and current snapshot/fork
primitives initially. Connect them to qualified native HIP direct paged
execution, preserving existing CUDA reuse; qualify other layouts/backends
independently. Choose the simplest safe resident path, not a new cache
architecture. Keep current FIFO and bounded entry/weight/admission behavior
as the initial safety mechanism; no unlimited retention.

Make sequential multi-turn conversations and repeated stateless prompts
the first useful product behavior. Retain sparse useful prompt checkpoints
and the actual committed conversation continuation, including generated
history where eligible. Reuse the longest valid complete state from a
fresh destination or an explicitly retained session through the same
owners. Both explicit conversation/session APIs and transparent reuse of
matching OpenAI-compatible request histories must use these primitives.
Use a trusted server/session/user scope and compatible opt-in/disable/
invalidation controls; no broad public cache sharing by default.

Support a few simultaneous or alternating conversations without requiring
an operator to configure complex policies. Retain only admitted state;
miss, changed history, scope mismatch or capacity pressure falls back to
normal exact prefill when possible. Protect existing active/guaranteed
work. Prefer actual 0.8B/2B ROCm warm sequential and repeated-prefix
feedback early; include 27B where it fits and independently qualify CUDA.
Do not defer a usable first backend until all models/providers pass.

Exit: real ordinary chat turns reuse the exact consumed history and
compute the new suffix, distinct requests share authorized complete
checkpoints, edited/diverged histories and disabled/missing cache replay
correctly, and cancellation/reload/scope invalidation/retirement remain
safe. Show actual reused/computed tokens and warm vs cold TTFT; reuse
existing full-state and serving tests instead of a new general harness.

## 2. Practical eviction — good defaults for everyday sessions

Once reuse works, replace the initial retention behavior with simple
**reference-aware, physically byte-bounded LRU** as the proposed default.
Keep deterministic FIFO selectable as a baseline and fallback. Update
recency on successful use of a reusable frontier, not just insertion.
Use stable tie-breaking, bounded metadata and a small control surface.
Allow simple per-cache capacity/entry bounds and optional idle expiry;
derive practical Auto budgets from admitted capacity and headroom.
No extra mandatory tuning to run several chats.

Use the existing resource owner to distinguish active/in-flight/pinned,
shared and exclusive cache backing, charged idle pool backing, actually
reclaimable and actually retired bytes. The cache can drop its own
reference while a reader lives, but cannot reclaim its backing or spend
the credit until the original owner permits it. Do not use a raw
Arc::strong_count as a physical reclaim proof. Choose cold eligible
entries that can release useful capacity; if necessary reclaim a bounded
set of related cache owners. Avoid repeatedly evicting shared entries
that free nothing. Never evict active authoritative state or violate
guaranteed/progress credit. Pressure must end in actual progress,
bounded deferral/refusal, or recomputation rather than a reclaim loop.

Exit: a small cache holding several alternating sessions preserves a
frequently reused older history under churn; compare FIFO/LRU under the
same physical budget. Demonstrate real shared-page accounting, eviction
with outstanding readers, a safe miss/recompute, scope isolation and
physical retirement. Keep the default simple unless measured evidence
requires another policy. No tier migration or radix dependency.

## 3. Better prefix reuse — scale the useful resident implementation

Use observed hits, missed common frontiers, memory and scheduling cost to
improve the cache rather than replace the accepted state mechanism.

- Introduce a compact radix index if the measured branching/index scale
  warrants it, retaining exact comparisons and compatibility namespaces.
  Radix edges represent token history; only complete restorable checkpoints
  own state. Physical pages and recurrent checkpoints need not align with
  radix splits. Keep a simple hash/block or existing scan implementation
  available for comparison; choose the simplest sufficiently fast index.
- Improve checkpoint cadence and generated-history reuse for multi-turn,
  long contexts, edits, fork/rollback and parallel agents. Deduplicate
  immutable physical owners, avoid retaining a full recurrent snapshot
  per token, and resolve the best earlier safe frontier when needed.
- Coordinate bounded in-flight producers for identical authorized cold
  prefixes so a common history need only be prefetched once where latency
  and admission justify waiting. Integrate prefix-aware batching/scheduling
  with existing fair ageing, decode service and backpressure. Do not
  let a hot branch starve cold requests or make siblings share cancellation.
- Measure lookup, checkpoint metadata, retained bytes and actual prefill
  work avoided; do not assume a radix match or a shared page guarantees a
  hit on every required domain.

Exit: repeated, branching and concurrent cold-prefix workloads exhibit
real reuse beyond the initial sequential path with exact independent
continuations. Establish the improved prefix architecture before adding
advanced retention algorithms.

### Bounded cold-prefix sharing selected (12 Dec)

The selected initial production policy coordinates only identical cold
prompts >=1024 tokens, same original prepared Reference64 owner and
trusted scope, with admitted retention. Inline active-row dependency
to an existing progressing producer; complete state-only checkpoint,
private final span; one wait and independent fallback. No additional
ingress wait, registry, queue or state owner. Both cancellation roles,
scope/eviction and listener stop physically qualified. 96/96 HTTP
exact against independent Reference64 at2K/8K; not stock equivalence.
See [owning checkpoint](TODO.md#12-dec--bounded-production-cold-prefix-sharing-stage3).
Remaining Long, stock/disabled, broader fairness/staggered and gate
qualification precede branching and generated-history reuse.

### Historical miss adaptation (12 Dec)

[Measured report](evidence/ROCM_HISTORICAL_PREFIX_REUSE_2026-12-12.md).
One earlier compatible pristine miss target, retained only with observed
spare headroom. Fixed75% wins measured edit-rich work, adaptive
preserves slots before edits. Matched tight4 and independent-history
capacity guards complete. Actual consumed-history discrepancy is
inherited (10/10 exact vs prior enabled, both7/10 vs fresh).
Next compare complete decoded vs prefilled state at matched frontier,
qualify exact continuation or conservative fallback before widening
partial-hit cadence. No premature index or new owner.

### Canonical prefill compatibility (12 Dec)

[Recovered witness and qualification](evidence/ROCM_DECODE_PREFILL_COMPATIBILITY_2026-12-12.md).
Reference64 decoded completion roots differ before fork (layer0
GatedDelta); preserve private live continuations, retain aligned
state-only canonical prefill roots only. Fresh generated-history10/10,
churn44/44 and edited28/28 exact; all13 workspace and both listener
checks pass. One root per ordinary history makes four-entry retention
useful for four histories. Keep conservative spare headroom; next learn
one earlier full64 frontier strictly beyond an actual partial hit.

### Canonical partial-hit adaptation (12 Dec)

[Measured candidate](evidence/ROCM_PARTIAL_HIT_ADAPTATION_2026-12-12.md):
learn one compatible canonical full64 target beyond restored frontier
when spare headroom permits. Both small models generated-sibling and
2B Long hierarchical edited histories exact vs fresh, all13 gate
phases pass. [Final guards](evidence/ROCM_PREFIX_STAGE3_QUALIFICATION_2026-12-12.md)
passed on exact731d1b31 source; resident index scan retained after
measurement. No decode-origin reuse or new index.

### Common-frontier sharing selected (12 Dec)

[Complete evidence](evidence/ROCM_BRANCH_FRONTIER_REUSE_2026-12-12.md).
Live pristine divergent singleton requests now share an exact aligned
future frontier with an existing original producer. Demand only at
the next committed full64 chunk, ordinary cache owner; retain separate
identical cold groups, one wait/no chains. 42/42 paired outputs exact
at8K and Long cap256,146 engine tests and13 workspace phases pass.
Later edit can restore the earlier demanded checkpoint while retained.
First historical edit without actual earlier state remains cold.

Next measure historical misses and learn an earlier bounded demand
from compatible retained histories rather than storing a checkpoint
every chunk. Compare against a simple sparse cadence, actual
generated-history replay and session retention cost. Keep the original
bounded index/owners. Do not change advanced tiers or stock arithmetic.

### Next reuse slice: bounded branch frontiers (design only)

After the identical-prompt qualification, prefer actual missed shared
frontiers over replacing the small cache index. Current retained HIP
cadence is the last state-only prompt checkpoint plus consumed
continuation. An edited/sibling history can miss even with a long
common prefix if no complete-domain checkpoint exists there.

1. Measure exact token common prefixes of real edited and multi-turn
   histories, and matched scope/no-scope controls. Record existing
   retained frontier, actual restore and recomputed tokens. Distinguish
   completed-history reuse (already implemented) from a true branch miss.
2. For concurrently admitted divergent prompts, consider extending the
   existing one-wait active-row relation with an explicit common full64
   target, bounded by each request's nonterminal prompt extent. No
   partially processed or incompatible row joins the initial cold
   contract. Producer has to reach the target on original full-chunk
   cadence; leave suffix and final readout private. Use exact token
   comparison and existing scope/model/plan identity; no approximate
   matching. An earlier legal frontier must still have complete-domain
   physical state, not just a KV page or matching hash.
3. Evaluate publication only at a currently demanded target using the
   existing retained checkpoint path. Keep the default two-checkpoint
   cadence for unrelated work; do not retain every token or introduce
   a second table. Price any extra retained entry under existing host
   and physical pool bounds. Missing/refused/evicted publication releases
   the follower; no repeated elections. If an ephemeral direct fork
   would be simpler, require proof that it uses the same original
   snapshot/physical ownership and authorization before choosing it.
   Compare against simple existing cache insert/lookup first.
4. Qualify actual branch-specific full-domain state/logits, divergent
   final tails and natural output, cancellation, scope and bounded
   pressure, and unrelated live decode. Retained historical branches
   (without active producers) may need a different cadence policy;
   measure that separately, especially long contexts. Keep existing
   logical/physical accounting and independent final generation.

No implementation selected for this next slice. Small eight-entry
lookup remains the control. Only consider radix/compressed indexing
after measured branching population/cost warrants it.

### Typed arithmetic foundation (12 Dec)

The typed Reference64 cold plan is now admitted in the qualified native
small-model route; Auto remains stock, and original immutable plan
geometry is the compatibility authority. See the [owning checkpoint](TODO.md#12-dec--typed-admitted-reference64-arithmetic-stage3-foundation)
for physical/HTTP evidence. Production coalescing remains the next
bounded step: existing active producer/row lifetimes, complete state-only
64-token checkpoints, private independent final tails, no second registry.
Require actual admitted Reference64 capability, not requested settings.
Qualify mixed tails, cancellation/refusal/stall, eviction, pressure,
fairness and listener retirement before selection. Long guard outstanding.

### Measured follow-up after practical resident qualification (12 Dec)

The ordinary HTTP comparison at `a5874f1a` gives a clear first
stage-3 target: eight simultaneous requests for the same new2060-ish
token history still compute all eight independently. Both original
small models, at active8/cohort8, R64/page128, complete an actual
17,408 model-token steps in the cold2048:128 wave, versus1,024 in the
warm wave (16,384 cached input steps avoided; identical actual1024
output tokens). Do not equate this logical work reduction with wall
time: cohort arithmetic and decode still cost real time.

Prefer improvement of useful reuse over replacing a small adequate
index on principle. The selected cache has at most eight retained
complete checkpoints in the measured native HIP route, and its warm
behavior is already useful. Before introducing radix storage or a
second producer table, measure missed common frontiers and the scan/
restore overhead separately. Proposed initial order:

1. At the existing first-prefill boundary, consider rechecking only
   fresh zero-frontier rows whose admission may have preceded a
   compatible committed checkpoint. Keep the normal cold fast path
   and avoid a scan every token. Compare actual saved prefill with
   cache lookup/restore and fairness cost.
2. Qualify bounded common-cold-prefix scheduling with the original
   active rows and source owner. Exact authorized token prefix,
   compatible source/state/layout/numerical contract and legal
   complete-domain aligned frontier are prerequisites. A bounded
   leader/follower decision at the existing scheduler boundary may
   defer redundant fresh prefill; no new queue, background task,
   duplicate allocator, or second state authority. The leader
   computes a complete state-only checkpoint using the existing
   SessionAuthority and ResidentSnapshot; followers independently
   restore via the original fresh-destination fork. Leave each
   final prompt token/readout and all subsequent generation private.
   A cancelled/refused/failed producer or missed/evicted checkpoint
   must release its dependent deferral; followers elect a remaining
   eligible producer or execute their own exact prefill, never
   share cancellation or inherit a failed root. Do not defer forever,
   reserve extra unpriced state, wait under a model/registry/cache
   lock, or publish a partial/fenced root. Existing listener
   generation/producer retirement, physical completion, active and
   decode fairness remain governing. Nonsharing, disabled, diverged
   and insufficient-overlap requests keep the existing path.
3. Measure branch/edited history checkpoint cadence, generated
   continuation and actual long-context common prefix value. Only
   add compressed radix/hash/block index or more retained checkpoints
   if actual missed reuse, metadata cost, or scan time justifies it.
   The first candidate must not require advanced eviction/tier work.

These are design candidates, not implementation or a numerical
equivalence promise. Single-lane prefill versus native cohorts can
change numerical reduction; compare actual token IDs/text/usage and
complete-domain state on compatible execution shapes, record any
schedule-sensitive changes. Measure same frozen cold/warm C8
population, mixed unrelated work, staggered arrivals, cancellation
of leader/follower, scope rotation and cold/disabled regressions;
prioritize Medium/Long contexts. The existing practical cache and
parked kernel baseline stay available for comparison. No new GPU
backend or model authorization implied.

**12 Dec result:** singleton cold producer coalescing reduced completed
work17408->3072 on both small-model C8 waves but changed the original
concurrent token sequence (all32 cold/warm responses differ). It is
rejected, not a selected optimization. Retain only pristine-row
publication-triggered refresh after its independent exact qualification.
Before revisiting coalescing, compare complete-domain snapshots across
native singleton/cohort arithmetic at the same frontier and locate
the first divergence. Keep the original numerical contract and measure
actual avoided work, without padding or a second producer registry.
See the [owning checkpoint](TODO.md#12-dec--first-prefill-refresh-and-rejected-cold-producer-coalescing).

**12 Dec attribution and follow-up:** [complete physical/HTTP witness](evidence/ROCM_PREFIX_SHAPE_ATTRIBUTION_2026-12-12.md).
Stock singleton/cohort differences originate at the first observed
projection, before any reuse. Existing authenticated Reference64
makes sampled complete states/logits exact across widths in both
models; stock C8 digests change. Same-canonical independent versus
coalesced 96/96 exact across 2K/8K. Keep stock default, and integrate
an explicit cold typed plan arithmetic contract with actual provider
capability and exact cache identity before production selection.
No permanent diagnostic env control, second producer table, padded
work or silent numerical default change. Compare against same
arithmetic, keep stock comparison separate, qualify cancellation,
pressure, fairness, mixed tails, 16K and cold/disabled/warm overhead.
See [owning checkpoint](TODO.md#12-dec--prefix-projection-shape-attribution-and-canonical-reuse-candidate).

## 4. Better eviction and retention — per-tier policy and economics

Extend the simple resident policy incrementally. Policy ranks eligible
cache objects; admission determines what may be kept; placement determines
where an immutable copy resides; physical owners determine when bytes can
be released. Keep these separable. No parallel reference-count system,
second cache registry, per-model policy framework or mandatory daemon.
Expose small typed policy choices through the existing resource/SDK
controls; one primary replacement policy per tier with composable capacity,
expiry, admission and safety constraints. Preserve FIFO and LRU as
selectable simple policies, not special cases of an elaborate scoring
engine.

| Policy family | Later candidates and purpose |
|---|---|
| Insertion/recency | FIFO, LRU, segmented LRU/2Q; MRU only if a measured workload benefits |
| Time | Idle TTL since last reuse, absolute max age, expiration and time-decayed reuse; time alone grants no permission to delete live state |
| Frequency/admission | LFU with ageing, scan resistance, TinyLFU or admission-on-second-use; bounded counters |
| Size | Byte-bounded, size-aware victim selection, reclaimable rather than logical bytes, shared ancestry and leaf/subtree effects |
| Cost/value | Avoided prefill vs restore/IO and recomputation cost, reuse probability, latency/SLO and saved-work per reclaimable byte; GreedyDual-Size/Frequency where useful |
| Adaptive/exotic | ARC, CLOCK-style or workload-adaptive/hybrid policies; optional experiments only after real evidence and simple baselines |

The same policy vocabulary should be usable independently for GPU, RAM,
SSD and future explicitly configured tiers. They need not choose the same
policy, budget or TTL. Define actual configured/effective policy and
observations, not a new user-facing knob per algorithm.

| Tier | Candidate starting default, subject to measured qualification |
|---|---|
| GPU/UMA | Physically byte-bounded reference-aware LRU, active/progress protection; favor hot prefixes |
| Host RAM | Bounded LRU with idle expiry if useful; account for pinned/staging, favor warm reusable snapshots |
| Local SSD/NVMe | Opt-in bounded byte/age policy with recency/cost-aware retention when justified; reserve free space, bound write amplification/IO, integrity and deletion |
| Optional remote | Explicit authorization, bounded capacity/expiry and restore-cost policy only after local tiers work |

Demote cold immutable data only if the next tier is enabled and useful.
Admit transfer and destination peaks, complete and verify a replica before
releasing required source ownership, preserve exact frontier and
compatibility. Restore/promote only when it beats recomputation or serves a
required continuation; protect decode from IO delays. Use monotonic age
where applicable and a defined expiry/restart policy for durable records.
GPU/UMA and host memory must not double count overlapping physical capacity.
Apply per-tier quotas, retention/TTL, minimum free space and existing
desired/active policy generations at safe boundaries. Local memory is the
normal first target; SSD persistence and remote placement remain explicit,
scoped opt-ins with privacy, revocation and integrity controls.
Reusable prefix data may be dropped; authoritative parked sessions require
a compatible retained or durable continuation and separate recovery rules.
See [tiered state cache](../memory-and-streaming/ELASTIC_CONTEXT_AND_RESIDENCY.md#5-tiered-state-cache-and-configurable-storage-providers).

Exit in useful increments: first qualify resident-to-host/SSD spill and
restore with the simple policy, then measure additional per-tier or
advanced policy candidates. Keep only reusable mechanisms with a clear
benefit and maintenance-light design. Do not require every exotic policy,
remote tier or cross-device conversion to ship practical local caching.

## Measurement and implementation discipline

Use a small, real shared-prefix family in addition to the existing
independent-prompt performance suite: repeated 1K/2K and 8K/16K histories,
sequential chat, a few alternating sessions, shared repository/agent
prefixes, divergent branches, cold/hot mixtures and pressure; larger
admitted 32K/64K+ where useful. Compare cache-disabled, FIFO and the
selected defaults at equal actual capacity; later compare radix and
tier policies under representative reuse and churn. Record actual
model-prefill/reused tokens, complete-hit/partial-hit/miss, TTFT/ITL,
throughput and fair goodput, retained/pinned/reclaimable/retired bytes,
evictions, transfer/restore vs recompute time and IO amplification.
Obtain matched vLLM/SGLang feedback on real shared-prefix workloads
where available; keep peer, numerical and provider evidence scopes
explicit. No claimed latency factor from a token-count estimate.

Use existing source-real, ownership, serving and assembled checks, with
focused additional behavior only where a changed contract needs it.
Cold and cache-disabled execution must retain the existing kernel
optimization gains. Maintain source authorship on L5, independently
qualified provider execution, current host/resource and private-network
rules. Do not manufacture new acceptance machinery for every helper.
