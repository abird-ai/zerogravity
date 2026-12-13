# H6 — bounded reuse protection and scan resistance

13 Dec 2026. Parent `a3304212` (H5). Original native BF16 Qwen3.5
0.8B/2B, X2 gfx1151. Kernel optimization stays parked at `6a0bf4eb`.
H5's one-revisit estimate preserves expensive prefixes but loses
short-hot F2/F3 through cold long scans. Test a minimal bounded
second-use policy rather than introduce an admission history or
persistent frequency index.

## Candidate and limits

Explicit `recompute-protected` on the existing resident-only
Reference64 path. New roots enter probation. Only a successful
restore of the exact still-retained payload under its compatibility
key and sharing scope marks it protected. Exact replacement preserves
previous protection, but does not promote an unseen root. A protected
segment contains at most floor(admitted entry count / 2) roots; a new
genuine reuse ages the coldest protection back to probation. This
is bounded second-touch protection, not general LFU, an unbounded
counter, or a ghost history for evicted entries. No mandatory tuning.

Use H5's original replay-cost candidate masks with one additional
lexicographic term: minimize protected roots lost, then lost replay
units relative to surviving exact compatible predecessors, then the
original cold order. Logical insertions and actual physically
sufficient victim groups use the same selection. Protection never
overrides required weight/entry bounds, unique backing ownership,
pinning, actual vector/page/fresh-byte fit, TTL or scope invalidation.
If only a protected victim can release sufficient backing, it remains
eligible; observe actual retirement and one original prelaunch retry.
No new allocator, owner, score table, or per-token inspection.
One Boolean field per existing entry is charged by its original metadata owner.
The extra bounded scan runs only after actual successful reuse.
Auto/FIFO/LRU/recompute remain controls; no change to default,
placement/restore, arithmetic, source admission or kernel path.

The existing typed config/CLI/SDK and native settings carry the
explicit policy. Same original Reference64 eligibility and eight
entry bound; RAM/SSD combination refused. Broad tier costs and
frequency history/admission-on-repeated-miss remain separate later
work. The protected segment is an entry-count bound, not an extra
physical reservation or protection of active authoritative state.

## Qualification scope

Extend the existing native Reference64 vector-pressure test, retain
the original independent/shared page-pressure and pinned-reader
controls. New case: two independent canonical histories128/320, actual
restore of128 before pressure. Under identical vector pressure,
compare LRU, recompute and recompute-protected, pin the long root
to force eligible short retirement, reobserve actual fit and retry.
Probe short/long/short/short without new publication so measured
work distinguishes repeated smaller-history demand. Verify complete
domains and full vocabulary, exact incoming state and final idle.
No synthetic model outputs.

Same final candidate binary for all four HTTP policy arms. Original
H5 21-request mixed/scan trace (same frozen source/prompt digests)
plus four later phase-change requests: X, Y, Z become reused long
histories, followed by F. Natural EOS cap128, one distinct short
warmup, six retained entries, resident-only, idle TTL off,
Reference64 paged128, context18432, active/cohort8, 24GiB device,
16GiB host allowance. Counterbalance policy order across models.
Measure first13 mixed, next8 scan, final4 shift separately. Record
all local misses and occupancy as well as aggregate useful work.
Exact per-request token IDs/text/finish, model-token deltas, actual
pool capacity, lifecycle retirement; not a broad throughput claim.

## Physical and semantic results

New protected-segment engine test passed: only exact actual reuse earns
protection, foreign scope and stale payload cannot promote, exact
replacement preserves existing protection, newer reuses demote the old
protection at half capacity, and lazy expiry removes it. Original H5
recompute group/compatibility tests also pass. Both typed config and
pre-source eligibility checks cover the new policy.

Original H5 page-pressure and canonical shared-ancestor vector controls
pass on both models. Independent/shared replay counts remain254/192 for
H5. New canonical hot-short vector-pressure arms on both models:
LRU and protected recompute retire the cold independent320 root;
ordinary recompute retires the reused128 root. All release exactly
one vector, actual prelaunch Capacity/retry works, pinned long root
forces the short victim even with protection. Subsequent four actual
revisits execute320/384/320 tokens (LRU/recompute/protected), not an
estimated loss. Full domains/vocabulary exact. Replay-only time:
0.8B87.264/105.011/87.120ms; 2B177.900/214.773/177.767ms.
One real successful restore of short root per arm before pressure;
four later revisits, exact original incoming state. Six new physical
hot-short arms across two models,24 replay comparisons plus six actual
initial restored-state comparisons. Original H5 tests and all four
physical lifetimes retire to283406336B VRAM.

L5-authored tested overlay SHA256
`eccb4577c1480d0ef493894ce2fe95d855ff1329c72ea1e8f7af2807d6fec830`.
Native binary SHA256
`5356d86afba17ec764138c8d986e35474012e3af45c9297e46821ba52748a971`.
CLI SHA256
`f452c2c54784c9e3ab684cca08116351aa82a6d8aac06f571b8f880bbd999977`.
X2 overlay exactly reverted on H5 parent. Source admission refusal
test also passed without source IO or new GPU work.

## Serving results

| Model | Policy | First21 executed | Full25 executed | Full trace wall s | Peak occupied pages | Peak allocated pages |
|---|---|---:|---:|---:|---:|---:|
|0.8B|fifo|109253|109923|80.290|4704|5376|
|0.8B|lru|92869|93539|72.323|4704|5376|
|0.8B|recompute|69381|71075|61.808|5376|5484|
|0.8B|recompute-protected|67333|76195|63.450|4704|5388|
|2B|fifo|109007|109674|135.164|4704|5376|
|2B|lru|92623|93290|122.813|4704|5376|
|2B|recompute|69135|70826|106.384|5376|5484|
|2B|recompute-protected|67087|75946|109.835|4704|5388|

150/150 matched policy comparisons exact, 200 measured requests and
eight clean serving lifetimes. All three original controls reproduce
the first21 H5 exact output IDs/text, cached frontiers, actual executed
steps and occupied pages (126 cross-checks). Same actual admitted
38016 page/22 vector limits and six logical entries in every arm.
Both models preserve the original long-history savings and improve
the H5 first21 by2048 executed tokens, while lowering peak occupied
pages5376→4704 (672 pages,84MiB reusable occupancy capacity).
The phase shift is deliberately adverse: ordinary recompute keeps
the formerly scanned X8K root; protected recompute does not. The
extra8192 replay is only partly offset by protecting F's1024 at the
shift and two scan revisits. The full25 trace executes5120 more than
ordinary recompute,17344 fewer than LRU. Not a universal winner.
No claim of net UMA saving, freed VRAM or statistical throughput.

| Model / request | Recompute TTFT ms | Protected TTFT ms |
|---|---:|---:|
|0.8B hot-F2-0|312.161|22.807|
|0.8B hot-F3-0|312.161|23.319|
|0.8B final-A-0|51.001|50.645|
|0.8B shift-X-0|39.904|3011.984|
|2B hot-F2-0|615.595|36.416|
|2B hot-F3-0|615.587|35.475|
|2B final-A-0|60.078|59.883|
|2B shift-X-0|51.878|5420.575|

Select explicit resident-only protected recompute in measured scopes,
not Auto. Half-segment cap is a deliberately simple fixed heuristic,
not a globally tuned fraction. Reused roots are not absolutely pinned.
Frequency is a binary second-touch signal, no count beyond current
entries. New roots are admitted on probation; actual reject-on-miss
admission and adaptive aging remain open. Next measure whether a
bounded admission/aging mechanism improves both scan and phase shift
without creating a new owner/index or sacrificing long-history value.
Broader independent RAM/SSD replacement and restore cost remain open.

## Acceptance and reproducibility

All13 final-source workspace phases passed, physical and source
eligibility guards passed both models. Exact runtime patch unchanged
through all qualification. X2 idle283406336B, busy0, empty KFD,
no retained extents. Owned jobs retired. A1 untouched.
Evidence in `tmp/zg-protected-retention-20261213/`:
L5 original gate logs and any same-source resumed phase logs,
X2 exact tested patch/binaries, run.log/refusal.log, complete
http-08.log/http-2b.log and per-arm lifecycle receipts/results.json,
audit-08.log/audit-2b.log. L5-authored reader SHA256
`633506caa5f1206f38c9633087480a19d7f12fe7878988df03fd022cbe42e458`,
audit SHA256
`45cd8eb297ef4dc36bd108b67126f5d4f3b7f003bc2afa22b3d19971d9bd54a5`.
Scratch is optional reproduction evidence, not a live queue.
