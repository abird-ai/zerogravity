# H7 — publication-aware aging and admission screen

13 Dec 2026. Parent `47119365` (H6). Original native BF16 Qwen3.5
0.8B/2B on X2 gfx1151. Kernel optimization remains parked at
`6a0bf4eb`. H6 protects repeated short reuse but may retain stale
protection through new cold publications and displace useful later
scan roots. Do not overfit policy to a single workload.

## Design selection

Screen the existing H6 observed canonical frontier relationships,
using the actual measured request order, bounded entry population,
exact-known predecessor geometry and measured cached-token sequence.
The small advisory semantic replay reproduces all25 H5/H6 cached
frontiers and identifies the cause of the loss: old protected
ancestors C/D remain in the segment through cold admissions, even
as F and the new long scans become relevant. This is a selection
aid, not independent inference or physical qualification.

Candidate: explicit `recompute-aged`, using H6's existing Boolean,
cold deque, replay-cost group masks and original physical fit.
A successful exact restore still earns protection; only actually
reused roots in the newest floor(admitted entries/2) entries of
the whole deque may remain protected. Age after admitted
publication and successful reuse. Clear stale protection
irreversibly; removal of newer entries cannot revive it.
Do not promote a new root based on publication, stale hit or foreign
scope. Exact replacement preserves existing real reuse evidence;
it is an admitted publication and ages other roots accordingly.

Unlike H6, unreused new admissions consume the age window. This
adapts protection to changing demand without timestamps, counts,
ghost entries, index, allocation owner or new scoring abstraction.
No new persistent per-entry metadata. Same existing actual
sufficient-group score, priority, cold ties, logical limits,
pinned reader exclusions, unique backing, actual retirement,
one prelaunch retry, lazy TTL and scope invalidation. Reuse
original resident-only Reference64 route and config/CLI/SDK controls.
All four old policies/defaults remain unchanged; no tier or kernel
changes. The newest-half window remains a fixed bounded heuristic.

## Admission alternative

A strict value-based admission gate compares one-revisit loss of
the existing victim against the new root's marginal work and
rejects a lower-value incoming root. Semantic screen suggested no
gain on the H6 first25 under aging, and predicted repeated G
refusals later. Test the mechanism physically without adding a
public policy or new history owner. Original independent canonical
128/320 histories, one logical entry, initial320 warm. Four short
requests then one long. Same original execution and full vocabulary/
all domains; only diagnostic decision of whether to retain the
newly computed short root differs.

| Model | Admit original / strict gate replay | Strict gate refusals |
|---|---:|---:|
|0.8B|448 / 512|4|
|2B|448 / 512|4|

Strict gate starves the new repeatedly demanded128 root, even
though combined actual work is worse. Do not ship unconditional
reject-lower-value admission. No claim that all bounded admission
policies are inferior; future admission history/phase adaptation
needs separate measured demand evidence. H7 always admits new roots
on probation using the original logical replacement mechanism.

## Physical/semantic qualification

Reuse original Reference64 native test. Real shared/pinned page and
vector pressure controls retained. Add aged policy to recent hot
short case, and two stale-protection arms/model: four independent
128/320/192/256 roots, actual128 restore before three new cold
publications, four logical entries. Exhaust the actual original
vector pool with original held snapshots. H6 retains stale128
and chooses192, H7 ages128 and chooses it instead. Pin selected
victim to force a different physically sufficient choice.
Both actual retirements release one vector set, admit the
previously refused append and preserve identical incoming state.
Revisit all four plus repeated192 without new publication. Exact
original complete domains and logits, actual work not predicted.

| Case | Protected / aged replay units | 0.8B replay-only ms | 2B replay-only ms |
|---|---:|---:|---:|
|Recent hot short|320 / 320|87.045 / 87.335|177.916 / 178.787|
|Stale short|384 / 128|104.725 / 34.829|213.403 / 71.511|

All16 canonical physical arms (8/model), original H5/H6 page and
vector controls, and4 diagnostic admission arms pass. Full state/
logits, pinned-reader fallback, prelaunch fit/retry and all final
idle pool checks exact. Four physical lifetimes retire to
283406336B VRAM; separate cold route refusal test passes.
Engine regression covers aging after publication, preservation on
actual reuse, no resurrection by eviction and scope invalidation.
Config accepts only the original qualified resident Reference64
eligibility and refuses RAM/SSD as with H5/H6.

Overlay SHA256 `433eee931a22cc93f0a9d07ae2ec1a0718e7d5b46bd220049d78032b63d1cd22`.
Native binary `9bc82f52111245d9be8f565ab98edc6ec1d81cfb26e9e32c3d32b8b231efeabe`.
CLI `699eb45aa87855111e39a3c82f86876760355dc028025b40d2c678493d2a8153`.
Exact L5 overlay reverted on X2 H6.

## Matched HTTP trace

Same candidate binary all five policies, original H6 first25
requests plus four later demands G/G/D/F. Real original corpus,
natural EOS cap128, distinct122-input warmup cap8, context18432,
active/cohort8, Reference64 paged128, device24GiB/host16GiB, six
entries, no TTL or RAM/SSD. Counterbalance candidate/control order
across models. Compare first13 mixed, next8 stable scan, next4
phase shift, final4 emerging branch and old D revisit. Keep local
regressions, not only aggregate gains.

| Model | Policy | First25 executed | Full29 executed | Full trace wall s | Peak occupied pages | Peak allocated pages |
|---|---|---:|---:|---:|---:|---:|
|0.8B|fifo|109923|118621|88.369|4704|5376|
|0.8B|lru|93539|102237|80.355|4704|5376|
|0.8B|recompute|71075|79773|70.444|5376|5484|
|0.8B|recompute-protected|76195|91997|74.672|4704|5388|
|0.8B|recompute-aged|68003|76701|68.688|4704|5376|
|2B|fifo|109674|118323|149.271|4704|5376|
|2B|lru|93290|101939|136.911|4704|5376|
|2B|recompute|70826|79475|120.550|5376|5484|
|2B|recompute-protected|75946|91699|128.871|4704|5388|
|2B|recompute-aged|67754|76403|118.735|4704|5376|

232/232 matched policy comparisons exact,290 measured requests and
ten clean lifetimes. All four original policies reproduce first25
H6 cached frontiers, output IDs/text/finish, actual model steps and
occupied pages (200 cross-checks). Same actual admitted limits
38016 pages/22 vectors, six logical retained entries in all arms.
Aged preserves H6's first21 short-hot and long-history hits, saves
the later X8192 miss and executes8192 fewer steps vs H6 over first25.
Compared with ordinary recompute it saves3072 steps over both
first25 and full29, with peak occupied5376→4704 pages (84MiB).
Extra G demands hit; old D is cold, while ordinary recompute
retains D. Preserve the local loss. Actual times and useful work
are trace observations, not statistical throughput or freed VRAM.

| Model / request | Recompute TTFT ms | Protected TTFT ms | Aged TTFT ms |
|---|---:|---:|---:|
|0.8B hot-F2-0|314.433|22.621|22.869|
|0.8B hot-F3-0|333.861|24.386|24.218|
|0.8B final-A-0|68.468|51.129|51.144|
|0.8B shift-X-0|39.950|2990.086|40.407|
|0.8B emerging-G1-0|2561.758|2571.670|46.439|
|0.8B return-D-0|39.429|2867.947|2807.049|
|0.8B return-F-0|314.820|25.996|25.794|
|2B hot-F2-0|623.726|34.732|34.727|
|2B hot-F3-0|616.047|35.094|34.735|
|2B final-A-0|59.790|59.486|59.770|
|2B shift-X-0|51.095|5449.486|52.260|
|2B emerging-G1-0|4709.049|4707.294|66.258|
|2B return-D-0|50.490|5257.147|5268.547|
|2B return-F-0|616.315|37.475|36.173|

Select explicit resident-only aged protection in this measured
scope; original default and previous explicit policies unchanged.
The strict reject-lower-value admission alternative remains rejected.
Further admission history, adaptive window sizing and larger
population are not implied by this result. The next coherent lane
is independent GPU/RAM/SSD cost/value and physical-capacity
qualification, starting from actual restore/recompute and marginal
backing economics; do not blindly enable resident scoring across tiers.

## Acceptance

All13 final-source workspace phases pass. Initial L5 gate failed
before tests due to /dev/null permission in nested private sandbox;
fresh private device namespace resolved the setup without host
permission changes. Same source patch, mandatory private network.
Physical and source refusal checks pass both models. X2 idle
283406336B, empty KFD, busy0; owned jobs retired, A1 untouched.
Evidence: `tmp/zg-adaptive-retention-20261213/`, L5 source overlay,
screen.py, gate logs; X2 exact native binary/CLI, run.log/refusal.log,
http-08.log/http-2b.log, results.json and lifecycle receipts,
audit-08.log/audit-2b.log. Reader SHA256
`b65182510b4b438db594f5f733ae0edb8706ac201d77bfa64cd8947f021ca7bc`,
audit SHA256
`c16da1611804af4c08714477d6048501f77f0a82ab67b3f8283cff4524c4ea4a`.
Scratch is optional reproduction evidence, not a live queue.
