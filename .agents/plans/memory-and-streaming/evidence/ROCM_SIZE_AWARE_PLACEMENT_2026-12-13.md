# H4 — heterogeneous backing and feasible local placement

13 Dec 2026. Original Qwen3.5 0.8B/2B BF16 on X2 gfx1151.
H3e runtime `e7c448e5`; L5 parent `0b09693b` is documentation only.
The measured size/reclaimable-byte work does not restart the kernel
campaign, change default resident retention, or broaden numerical eligibility.

## Mixed-length replacement baseline

Same original authenticated frozen raw prompts and native Reference64
paged128 execution, six retained entries, resident target2,
RAM128MiB/SSD512MiB, context18432, active/cohort8, device24GiB/host16GiB,
TTL disabled. Both policies use the exact H3e CLI
SHA256 `940401061d1bf3352204bb71c6aad394f5656044ffafdf6e099bb0606eac8a44`.
Natural EOS cap128, one distinct122-token warmup cap8, 13 measured
requests per arm. Counterbalanced order 0.8B LRU/FIFO, 2B FIFO/LRU.

Trace: A16386/B122/C2063/D8145/E8197, touch A, F1044/G8180,
revisit A/B/C/D/E. The actual corpus has nested cross-length reuse:
D restores C's aligned2048, E restores D's8128, G restores F's1024.
Do not label those histories independent. Exact observed inputs,
output IDs/text/finish, actual model-token step deltas and source
identity checked on every request.

| Model | FIFO/LRU executed steps | FIFO/LRU cached input | FIFO/LRU total measured wall s | A revisit FIFO/LRU TTFT ms |
|---|---:|---:|---:|---:|
|0.8B|58957 / 42573|37760 / 54144|40.974 / 32.813|7976.771 / 48.646|
|2B|58726 / 42342|37760 / 54144|70.650 / 61.029|13260.064 / 106.878|

26/26 paired exact outputs (52 requests/4 lifetimes), both save16384
executed steps from the same long-history revisit. Output totals
1288/1051 per model, unchanged between arms. Both models/policies
peak3276 occupied pages and end3096, six resident vector sets, same
38016-page/22-vector capacity and same5436997632B state reserve.
Host peak22306816B; no SSD spill/restore. This is logical replacement
and resident/RAM reuse at equal admitted capacity, not actual
natural pool exhaustion or additional SSD performance qualification.
Single trace per arm; no statistical throughput claim.

## Physical heterogeneous victim comparison

Extend the existing ignored
`native_hip_shared_prefix_fork_matches_replay` qualification using
the original model/512-token bounded paged pool. No production
pressure selector change. Four actual arms/model: independent and
shared longer roots, cold-order group and diagnostic sufficient
singleton. Each pair starts with the same full physical page-pool
snapshot (288 pages), same original geometry/active pinned root
and incoming append127→144 requiring24 page sets. Retained roots:
two independent127, one128 and one320; in shared arm the128
checkpoint is an actual ancestor of320. Actual COW/page leases
and vectors remain the owners. Restrict the singleton diagnostic
to the physically sufficient longer root; reject it while a real
lookup pins its payload. Original cold selector chooses both
older short roots. Both actual retirements and re-observed fit,
exact retry and complete final idle pool checked.

| Root geometry / choice | Evicted entries | Reusable page sets | Reusable vector sets | Reusable pool bytes | Later executed replay |
|---|---:|---:|---:|---:|---:|
|Independent / cold group|2|24|2|44433408|254|
|Independent / singleton|1|36|1|25362432|320|
|Shared / cold group|2|24|2|44433408|254|
|Shared / singleton|1|24|1|23789568|192|

Both models have identical counts. Actual subsequent replay of
all three original histories without new cache publication:
24 replay full-vocabulary/all-state comparisons across eight
arms plus four active-suffix cross-arm full-logit comparisons;
active suffix all-state exact in every arm. The original pinned
reader/shared-page/vector-pressure checks also pass. Both test
processes return VRAM to283406336B, no KFD owner or busy device.
Actual replay-only intervals ms (cold/singleton):
0.8B independent94.253/88.321, shared70.689/52.993;
2B independent143.346/178.447, shared143.510/107.622.
Diagnostic timing includes ordered original calls/host overhead,
not statistical request performance. Exact work and fit are the
decision basis. Pool-idle backing is not freed VRAM or guaranteed
credit before observed retirement.

Reject unconditional fewest-victim or smallest/large-root preference:
the singleton retains one additional entry but loses more work
for independent histories. A surviving compatible128-token ancestor
changes the actual marginal replay of the evicted320 root. Keep
original cold-order pressure eviction and one post-retirement retry.
Future recompute-value study must consider surviving compatible
frontiers (not just nominal token length), actual physical gain,
recency/frequency, and real replay economics. No new ledger/index.

## Size-aware placement opportunity

In the existing opt-in SSD path, the old spill selector first picked
the coldest physically useful resident root, then searched for an
eligible RAM image that would make its price fit. A16K cannot fit
the entire128MiB host quota, even after one spill; it could block
an eligible later8K demotion indefinitely. The mixed-length trace
above did not exercise this because the six logical entries fill.

Candidate changes only the original idle SSD spill selection:
collect no new owner, compute the maximum original payload bytes
that one unpinned unique RAM image could release into an admissible
disk extent, then filter resident candidates by their actual native
host-image price (strictly above remaining RAM, within remaining
plus that one payload). Use the original physical retirement proof
and cold order among feasible candidates, then choose the coldest
eligible RAM spill supplying enough bytes. SSD metadata remains
charged; no speculative admission, multiple spills, new live I/O,
tier/default change or changed publication/restore/eviction logic.
Actual transfer, Ready, cancellation, ownership and quota/floor
checks remain authoritative.

Candidate patch SHA256
`5b337032de268de0f3e0a77b3ca76d0805895d88bd4c9aa93dd6e9f94c74c5f2`
(L5-authored two-file overlay on X2 H3e).

### Matched serving qualification

Same two original models and Reference64 geometry as the first trace,
with eight-entry limit (24-root pool), LRU, identical device/host/disk
allowances and resident target2. Warmup122/cap8; cold A16386, E8197,
G8180, B122, F1029; revisit E/A/B/G/warmup. Natural EOS cap128 except
the warmup/revisit cap8. At F both arms retain six entries, logical
weight33856. Baseline demotes warmup and B into RAM; candidate spills
warmup on B's cold arrival, then demotes feasible E8K on F's cold arrival.

| After F, both models | Baseline | Candidate |
|---|---:|---:|
| Occupied pages |3168|2412|
| Allocated pages |3204|3120|
| Idle pages |36|708|
| Resident vectors |4|4|
| GPU/RAM/SSD entries |4/2/0|4/1/1|
| Host charge B |44613632|121874432|
| SSD charge B |0|22216704|

Spilling warmup retains90112B host metadata. At equal geometry
the 756-page occupancy difference is99090432B (94.5MiB) more
available page capacity. Only 672 additional pages are allocated
idle after F; 84 fewer pages are allocated. After the revisits
0.8B allocated/idle3204/36→3216/804, 2B3204/36→3204/792,
both occupancy unchanged. Not a VRAM release or net UMA saving.

| Model | Cached tokens (both) | Executed steps (both) | Total trace wall s old/new | F cold TTFT ms old/new | Warmup revisit TTFT ms old/new |
|---|---:|---:|---:|---:|---:|
|0.8B|32832|35095|26.951/27.183|318.920/448.471|24.397/36.377|
|2B|32832|34943|44.516/44.666|615.338/705.551|45.661/57.943|

20/20 matched output IDs/text/usage/finish exact (40 requests/four
lifetimes); every observed step delta and cache frontier identical.
One spill and one disk restore replace one of two RAM restores.
Measured trace wall cost +0.86%/+0.34%; cold F extra129.551/90.213ms
includes the new demotion. Single traces, not a statistical throughput
gain. Accept the feasibility fix for explicitly enabled idle SSD:
it realizes a feasible placement at the original budgets and
retains exact work. Keep original pressure replacement, default
and all other policies unchanged.

Final combined candidate CLI SHA256
`4a0efa0078d582dea397b37ba58dd8a616891c844678d0c228eb0bc597f704be`;
native test executable
`692a8de3c149480d888d89e2bddd7f5446f4b7d6ff296e739584777364a755eb`.
Both actual native SSD placement guards pass at2048:
spill/restore revoke, replace, expire, cancel; host refusal,
selected SSD skip, exact retry, 42 state domains and248320 logits.
Test-only pressure patch `c48e5d0370690f9c3a2c73ceb39ea2cc65c8d76f7d6e7eb74168ce28749156c4`
and executable `f1fbebbe0d550c4b3f4cd377a92ce914d0d718353843ca6161bfdb3d738f628d`
qualified the identical pressure addition; the final SSD change
does not participate in that test. X2 build overlays exactly reverted.
All eight serving lifetimes retire; matched placement receipts
independently checked accepted, complete, cleaned, reaped, exit0.
All physical/server campaigns return to283406336B idle VRAM,
empty KFD, busy0; anonymous SSD directory empty.

Reproduction: existing private-network serving harness, L5-authored
scratch `tmp/zg-heterogeneous-retention-20261213/`,
`tmp/zg-heterogeneous-pressure-20261213/` and
`tmp/zg-size-placement-20261213/` on L5/X2 as applicable.
Retained baseline/candidate logs, per-model results.json with original
prompt identities and receipts, build/guard/run logs, exact overlays.
Size placement measure.py SHA256
`ce2c7b51cf7ad92de786df2f7b14b29fb4d9503b717447a8c813f5c7e9100740`.
Scratch is optional evidence; the original corpus, owning source and
tests remain authoritative.

## Acceptance and continuation

The final combined Rust diff matches the X2-tested overlay byte for byte.
L5 full `scripts/check.sh` ran in the standard Nix development shell
under the required private-network harness; exit0, all13 phases passed
(source, gpu, cpu, sdk, cache, references, cpu-product, serving,
native-protocol, native-ui, acquisition, portable-release, tooling).
Gate log: `tmp/zg-size-placement-20261213/gate.log`.
No kernel change, no new default, no broad size-aware replacement
claim, and no qualification beyond the measured native HIP scope.

Next: measure bounded recompute-value-aware replacement at equal
actual capacity. Preserve cold LRU/FIFO controls and the original
physical-fit authority. For each sufficient victim set, account for
the lost canonical frontier relative to the best surviving compatible
prefix; use actual replay/restore economics and explicit recency.
An independent long victim may cost more than two short victims;
an eligible surviving ancestor can reverse that decision. Compare
real later executed work, TTFT, occupancy and exact results, including
shared backing, pinned readers, pressure refusal, cancellation and
retirement. Do not introduce a second index, allocator or ledger;
retain the existing bounded subset mechanism. Further per-tier
replacement, frequency/admission/scan resistance and adaptive policies
remain open, selected only by measured benefits.
