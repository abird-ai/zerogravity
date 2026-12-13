# H8d — successive-admission spill feasibility

13 Dec 2026. Parent H8c `67dc232d`. Original native BF16 Qwen3.5
0.8B/2B on X2 gfx1151, explicit Reference64 local tiers.
Recovery: H8c was already signed and synchronized; exact Rust
diff matched the retained refined overlay, native binary and
CLI digests and all13 gate phases checked. Independent retained
audit rerun: all144 paired comparisons exact, no work deltas.
The rejected rank-only screen remains separate evidence.

## Motivation and candidate

H8c protects reused RAM against optional SSD movement, but the
mixed6 LRU trace still spills an unrestored8K-class root at revisit-C
(121307136B payload). The image gets no later SSD restore and
no intervening demotion before its eviction. Direct GPU→RAM
demotion can benefit immediately. A RAM→SSD spill by itself
cannot release GPU backing; useful further demotion requires
another idle admission boundary.

Generalize the original borrowed FIFO/LRU survivor view to an
explicit entry count and total weight. Direct demotion keeps
the original one-insertion full-context bound. Only optional
SSD spill uses a two-insertion bound, checked at full-context
weight for each insertion. Both the eligible host source and
resident target must lie within this suffix at selection;
the actual host source is revalidated against the same bound
after the original transfer. Do not claim a future demotion
reservation or that intervening requests will publish twice.
Exact duplicates, reuse, pressure and expiry can change the
eventual outcome. No quota credit until real retirement.
Keep the original reused-RAM veto, physical singleton gain,
smallest sufficient payload, cold ties, original Ready,
cancellation, pinning, expiry and quota/free floor.
No new policy, metadata, history index, owner or live IO.

## Qualification

Extend the original engine count/weight witness to two actual
successive FIFO/LRU insertions; check over-capacity and
unsupported recompute policies. Native physical test retains
the H8c shared/independent backing and reuse ranking cases.
Positive SSD ranking has four original roots and five logical
slots so both host options survive two insertions. Additional
four-slot witness has resident64, host1024, actually reused
host128 and resident512. Host1024 survives one but not two
admissions; host128 is excluded by actual reuse. Attempt a
real completed SSD write of host1024, publication refuses,
extent reservation returns; ordinary selection does not spill.
Restore the original1024 host image with exact complete state/
logits. Original H8c full-cache, RAM and SSD guards remain.
No claim that diagnostic extent write is a serving cost.

Reuse exact H8c mixed6 29-request FIFO/LRU and nearby8
14-request LRU controls, original model/source and prompt
digests, Reference64 paged128, context18432, active/cohort8,
24GiB device/16GiB host allowance, RAM128MiB/SSD512MiB,
resident target2, selected idle RAM, TTL off. Natural EOS.
Check exact output IDs/text/finish, actual executed work,
placement and retirement. Cache frontier differences allowed
and explicitly reported rather than forced to agree.

## Results and decision

Initial build refused the borrowed survivor iterator across the
cache-lock release (E0505). Scope the iterator before dropping the
lock; no semantic change. Rebuild, all13 final-source phases passed.
Both models pass the two-admission physical refusal and original
positive RAM/SSD placement cases; actual discarded extent and
restoration exact. Four physical lifetimes retire.

| Model | Workload / policy | Executed work (equal) | Wall old/new s | Demotions/spills/RAM/SSD (equal) |
|---|---|---:|---:|---|
|0.8B|mixed-tiers lru|102237|80.356/80.242|6/1/5/0|
|0.8B|mixed-tiers fifo|118621|88.694/89.537|7/0/5/0|
|0.8B|nearby-ram lru|43963|35.542/35.522|3/2/2/1|
|2B|mixed-tiers lru|101939|137.112/137.153|6/1/5/0|
|2B|mixed-tiers fifo|118323|149.289/149.436|7/0/5/0|
|2B|nearby-ram lru|43743|59.362/59.405|3/2/2/1|

144/144 matched outputs exact,144 new requests/six lifetimes.
All per-request cached frontiers, work deltas, complete cache
placement counters, occupied and allocated page/vector observations
are identical to H8c; original useful nearby-RAM/SSD route preserved.
Mixed LRU still writes121307136B on revisit-C, no subsequent SSD
restore and no intervening demotion before the extent is evicted.
FIFO still zero spills. Equal actual admitted limits, same peak
occupied4608 pages. Single-run timing variation is not a repeatable
performance gain. The two-admission forecast does not distinguish
the actual waste from useful movement. Do not infer precise root
identity from aggregate image bytes. The one- and two-insertion
views are conservative logical forecasts, not future demand.

Reject the production selector as unnecessary in measured scopes.
Do not retain a more restrictive forecast or additional public API
without a demonstrated benefit. Restore the exact H8c Rust tree;
retain the candidate and the generalized borrowed survivor helper
in run-local evidence for a changed regime, not a second runtime.
No default or kernel change. The unused spill remains an open
economic gap: revisit with a concrete placement/demand witness,
rather than lengthening the cold forecast blindly. Next qualify
repeated idle restore promotion (actual existing RAM restoration
cost, marginal resident backing and actual fit). Wider per-tier
eviction/admission/adaptation remain open.

## Reproduction

Parent H8c `67dc232d98fa15d5b828aa57a82e914ece4498a2`.
Final rejected Rust overlay SHA256
`9378383cd24c842a6e01132d512e82849f301b8eaf2b771345da4c7c4821f52c`.
Native executable SHA256
`b054d3958d5a258cb591b8f2c12a6892ddefeebdc77c40e9dae919dc64170c7b`,
CLI `97e98d7dee46489f90a202c8e6be3c7c5756a855842267a7978a6b5e90366353`.
L5 scratch `tmp/zg-spill-usefulness-20261213/`: original
build-refused.patch, final candidate.patch, gate-build-refusal.log,
gate.log, run-local scripts and audit-summary.log. X2 same final
patch, candidate binaries, build/guard/HTTP logs, full results,
receipts and audit-final.log. Original H8c exact controls retained
in `tmp/zg-placement-value-refined-20261213/`.
The rejected patch was fully checked before reversing only its
owned changes. L5/X2 no runtime change; idle283406336B, no KFD
owners or retained extents; all owned jobs retired; A1 untouched.
