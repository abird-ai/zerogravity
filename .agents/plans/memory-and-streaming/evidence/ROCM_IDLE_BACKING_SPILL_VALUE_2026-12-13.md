# H8f — optional SSD writes versus idle GPU backing

13 Dec 2026, [H8e](ROCM_REPEATED_IDLE_RESTORE_2026-12-13.md)
`99cc6f41` control. Original BF16 Qwen3.5 0.8B and 2B on X2 gfx1151.
Opt-in local tiers, native HIP Reference64. No new setting or default.

## Question and rule

H8e's SSD-off diagnostic avoided a mixed LRU write, three demotions
and two RAM restores, but without disk the nearby trace occupied
768 more GPU pages and one extra vector set. Different disk limits
did not qualify a selector. An unread spill may still enable useful
demotion. [H8d](ROCM_SUCCESSIVE_ADMISSION_SPILL_SCREEN_2026-12-13.md)'s
longer logical forecast did not distinguish these cases.

- Only after ordinary GPU→RAM placement fails to find a candidate:
  rank the same eligible resident survivors possible after one host
  spill. Original reuse preference, then greater **independently**
  reusable backing, then cold order. Use the existing physical
  singleton coverage and pool snapshot, not frontier or image size.
- If the pool already has at least the winner's page gain **and** at
  least its vector-set gain idle, decline the optional write. Test
  after ranking; don't substitute a hotter target to justify I/O.
  No second scan or extra metadata. Unused allocation capacity isn't
  idle backing. This is a value estimate, not a prediction of demand.
- Keep the existing smallest sufficient unpinned, unreused RAM image,
  actual quota/free-floor checks, one-admission survivors, original
  sync, revalidation, publication and last-reader retirement. No
  speculative capacity credit. A spill frees no GPU backing. A later
  idle operation must independently admit and complete the demotion.
  No change to direct demotion, pressure eviction, FIFO/LRU order,
  live paths, restore, cancellation or private Ready.

## Physical screen

Full four-entry FIFO, 64MiB RAM, resident target one, distinct scopes:
resident64 imminent, host1024, host128 and resident512. Both host
images suffice. Run with and without actual prior reuse of host128.

1. At least 48 pages and one vector set idle: no spill or reservation;
   pool and publication unchanged. Hold just idle vectors with original
   empty session snapshots, leaving idle pages unchanged.
2. Same full cache with zero idle vectors: spill 128, or 1024 if 128
   was reused. No occupied GPU change on spill. Ordinary independent
   64-token insertion evicts the original imminent root. Occupy its
   returned vector. The next idle placement demotes 512 and returns
   **48 pages and one vector set**. No synthetic quota or pressure.
3. Restore the actual SSD and new RAM payloads; continue both to
   2065. Four pressure arms, eight final comparisons exact against
   canonical replay across 42 state domains and 248320 logits. All
   extents and pool readers retire.

| Model | 128 spill / restore ms | 1024 spill / restore ms |
|---|---:|---:|
| 0.8B | 21.321 / 13.835 | 27.854 / 21.522 |
| 2B | 40.398 / 13.854 | 49.742 / 21.439 |

Single native observations, not HTTP. Both models also passed the
original shared/independent ranking, FIFO/LRU survival, pinning,
repeated restore/COW, expiry, supersession, cancellation, revocation,
RAM/vector/page pressure, selected refusal/retry and SSD skip cases.
Four native lifetimes. No new submission or completion path.

## Equal-limit HTTP

Same authenticated models, prompts, greedy natural EOS or cap 128
and admission as H8e. Reference64 paged128, context18432, active/cohort8,
one worker, device24GiB/host16GiB, RAM128MiB/SSD512MiB, free floor
1024MiB, resident target two, selected live RAM on, TTL off. Mixed
six entries (38016 pages / 22 vectors); nearby and repeat eight
(41472 / 24). Serial, post-drain pool samples, not instantaneous peaks.
Validate actual prompt digests, output IDs and text digests, usage,
finish and committed work per request. All comparisons below H8e → H8f.

### Original controls — 166/166 exact

166 new requests, eight lifetimes, compared with retained H8e results
from its qualified CLI. All cached frontiers and model steps identical.
Output counts in model order 0.8B / 2B. Each mixed policy: 3256 / 2946
tokens (7 / 19 natural stops); nearby: 1559 / 1337 (3 / 5 stops);
repeat: 1408 / 936 (0 / 8 stops).

| Trace | Cached | Steps 0.8B / 2B | 0.8B wall s | 2B wall s |
|---|---:|---:|---:|---:|
| Mixed LRU | 100032 | 102237 / 101939 | 80.564 → 80.032 | 136.959 → 137.043 |
| Mixed FIFO | 83648 | 118621 / 118323 | 88.249 → 88.574 | 149.508 → 149.520 |
| Nearby LRU | 57088 | 43963 / 43743 | 35.590 → 35.553 | 59.444 → 59.420 |
| Repeat LRU | 65536 | 26081 / 25617 | 27.275 → 27.336 | 38.889 → 38.875 |

**Mixed LRU**, both models:

- Revisit C starts full with 696 idle pages and three idle vector sets.
  Spills 1→0, peak SSD charge 121307136B→0. At C the RAM charge
  instead stays 121784320B rather than dropping to 477184B.
- Demotions 7→4; no demotion at scan X, scan Y or final A. After
  scan X, 3084→3096 occupied pages, 5→6 vectors: the H8e spill
  did enable a real demotion. Hot F1 is still a miss with a
  demotion, but ends with 68298752→121784320B retained host and
  1644→888 occupied pages. Don't infer victim identity from totals.
- F2/F3 fork instead of uploading 1024 twice; shift X still restores
  8192. RAM restores 3→1, SSD restores zero. At F3: occupied/allocated
  pages 3180/3216→2412/3180, occupied vectors 6→5, host 0→121784320B.
  Same peak 3936/4644 pages, 6/8 vectors and 121784320B host; same
  final 3072/4644 pages, 5/8 vectors, 121784320B host, disk zero.
  Pool and non-disk placement observations match the earlier SSD-off
  diagnostic, **with SSD enabled**. No claim of released VRAM.

**Other arms:** every post-request cache and pool observation matches
H8e, not just peak counts.

- FIFO: eight demotions, three RAM restores, zero disk movement;
  peak 4608/4644 pages, 6/8 vectors, 121784320B RAM.
- Nearby: cold Z and B each start with only 36 idle pages, two idle
  vector sets, four and six entries respectively. Both writes remain;
  three demotions, two RAM and one disk restore. E uses 8128 RAM then
  8192 resident. Peak 3948/4740 pages, 7/9 vectors, 122738688B host,
  242614272B disk. Last G SSD TTFT 152.853→150.773 / 179.286→179.108ms.
- Repeated E: two RAM restores then six resident forks, no disk I/O.
  Hits 3–8 median TTFT 36.967→36.854 / 45.632→45.704ms. Same 3072
  occupied pages and four vectors, 3108 / 3096 allocated pages, six
  allocated vectors; final retained host and disk zero.

### Reverse-order mixed LRU — 58/58 exact

Four fresh lifetimes (116 requests): 2B then 0.8B, H8f before H8e
for each. Per binary, all output, work, placement and pool samples
reproduce the first pass. TTFT in ms, always H8e → H8f:

| Model / pass | Revisit C (2063 input) | Hot F1 (1044 miss) | Hot F2 | Hot F3 | Shift X |
|---|---:|---:|---:|---:|---:|
| 0.8B first | 765.709 → 616.945 | 326.257 → 351.017 | 29.040 → 24.431 | 29.877 → 25.601 | 55.881 → 54.418 |
| 0.8B reverse | 714.875 → 617.450 | 328.336 → 351.916 | 30.247 → 24.554 | 29.460 → 25.670 | 55.990 → 55.234 |
| 2B first | 1341.069 → 1206.370 | 628.132 → 659.494 | 39.686 → 37.141 | 40.796 → 35.793 | 67.181 → 69.453 |
| 2B reverse | 1325.855 → 1210.244 | 629.463 → 651.768 | 41.239 → 35.809 | 40.530 → 36.179 | 68.983 → 65.594 |

Reverse wall 80.574→80.607 / 137.179→137.012s. Direction flips
for both models. Revisit B precedes the changed decision; its TTFT
also varies sharply (0.8B 103.650→180.637 then 213.864→196.252ms;
2B 214.683→263.140 then 295.567→241.869ms). Do not attribute
all trace timing variation to the selector.

## Decision

Accept for the measured opt-in tier route. Avoid one 121307136B
write, three demotions and two 1024 uploads per mixed LRU trace.
C improves 97–149ms and F2/F3 improve 2.5–5.7ms across both passes.
F1 costs 22–31ms more and intermediate retained RAM increases.
No consistent end-to-end throughput improvement or broader hardware
claim. Next measure direct GPU→RAM export value against immediate
backing, miss latency and displaced later hits; do not apply the
optional-spill rule to direct demotion by analogy.

## Verification

- All 13 L5 private-network `scripts/check.sh` phases passed.
  X2 release build, physical tests and serving ran with mandatory
  private networking. L5 authored the cumulative overlay on X2's
  clean `7f194b14`; X2 reverted only that overlay after the build.
- Four physical and twelve new HTTP lifetimes. Original owners
  retired; receipts checked for completed shutdown, closed endpoints,
  reaped leaders and empty owned process groups. Baseline 283406336B
  VRAM restored, GPU busy 0, KFD empty, no retained extent. A1 unused.
- L5/X2 `tmp/zg-spill-value-20261213/`: patches, gate, guard logs,
  results, lifecycle and audit. SHA-256 for the matched execution:
  - Diff from H8e `4c52c2ccafe2e20bef1d07bbbc1f93a1d79a5c7df0871258f062c78ae817cadc`
  - X2 overlay `cfc7849354ab113ab8dd546e090dd1b172495eefd85670593f1d2b60c3ad8a98`
  - Native test `3c9c4f7e04c3f684a5228c21d53efee4bd1ac7afdce901805a7bc967c1ef7095`
  - H8f CLI `cefc35e8acc54a43bfa8697b4fa6832d538a5706a1c081b659135a016dd06316`
  - H8e CLI `14c83b158c6c249cd2a3702e66dea5c887dc376c8e908af6da961e3688a4dffa`
