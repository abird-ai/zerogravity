# H8e — retaining a repeatedly used idle RAM restore

13 Dec 2026. Base `7f194b14`, runtime [H8c](ROCM_TIER_PLACEMENT_VALUE_2026-12-13.md)
`67dc232d`. [H8d](ROCM_SUCCESSIVE_ADMISSION_SPILL_SCREEN_2026-12-13.md)
was documentation only after rejection. Original BF16 Qwen3.5 0.8B/2B
on X2 gfx1151. No kernel or default change.

## Mechanism and bounds

- On the ordinary longest idle RAM hit, sample the existing placement
  reuse bit **before** recording this hit. It means a previous successful
  use of this retained semantic entry, not necessarily a RAM upload.
  It survives exact placement changes, not eviction. No frequency table.
- Keep the original private upload, complete Ready, exact cache/scope
  recheck, destination commit and reuse touch. Only after success, try
  the original session snapshot. This admits metadata via the original
  reader and shares the just-committed immutable page/vector backing.
  Retention adds no GPU checkout, upload, trim, spill or demotion.
- Check snapshot frontier and prepared identity; revalidate the original
  exact entry, tokens and scope after snapshot admission. Under the cache
  lock require only lookup + cache references and a unique native image,
  and check cancellation. Use `replace_payload`, not insertion. Expiry,
  revocation, replacement, pins or metadata refusal cannot revive state
  or turn a committed restore into a failure. The lookup holds the host
  image through replacement; actual final owner drop retires its charge.
- No new root allowance. The admitted semantic bound already excludes
  both active and private candidate populations. Normal append/COW,
  pressure retry and last-reader retirement remain authoritative.
  FIFO/LRU order, weight, logical publication, cache compatibility and
  historical hint stay with the original owners. No change to nearby
  fallback, disk restore, selected live RAM, resident-only or Auto.
  An earlier nearby hit can supply evidence for a later direct hit.

## Physical qualification

Both original models, Reference64 paged128, context18432, active/cohort8,
24GiB device/16GiB host. Ran the native HIP RAM/SSD placement
guards in four lifetimes. First use and a second use with a pinned payload
remain in RAM. The next restore replaces that exact payload; the cache
snapshot has the committed binding and unchanged semantic publication.
A fresh fourth row forks with an independent session, no upload and
no increase in occupied backing. Scope purge leaves both readers alive.
Advance each through 2065, including partial-tail COW from 1984, against
an independent canonical replay: all eight final comparisons exact across
42 state domains and 248320 logits. Actual pool idle at teardown.

| Model / policy / frontier | First / pinned / retaining RAM ms | Subsequent fork ms | Shared pages + vectors | Original RAM charge B |
|---|---:|---:|---:|---:|
| 0.8B FIFO 1024 | 3.353 / 2.656 / 2.540 | 0.025 | 96 + 1 | 33359872 |
| 2B FIFO 1024 | 3.114 / 2.560 / 2.578 | 0.038 | 96 + 1 | 33359872 |
| 0.8B LRU 1984 | 4.484 / 3.585 / 3.534 | 0.028 | 192 + 1 | 45991936 |
| 2B LRU 1984 | 4.384 / 3.486 / 3.414 | 0.026 | 192 + 1 | 45991936 |

Single native observations, not wire latency. 131072B/page and
20643840B/vector set: one shared 31.6875 or 43.6875MiB checkpoint,
not that much additional backing per fork. Not reclaimable while read.
Original H8c singleton ranking, shared backing and full-cache guards,
post-export/sync and Ready revoke/replace/expire/cancel, host refusal,
vector exhaustion, 41468 held pages, selected live refusal with only
four idle pages despite fresh capacity, idle-only retry and SSD skip
passed. No new submitted-work path; original unknown-work evidence
still applies.

## Matched serving

Reuse exact H8c mixed6 (29 each FIFO/LRU) and nearby8 (14 LRU)
results, authenticated original snapshots and prompts. Same admitted
Reference64 geometry, RAM128MiB / SSD512MiB / free floor1024MiB,
resident target2, selected live RAM enabled, TTL off. One worker,
serial authenticated HTTP, greedy natural EOS or cap128. Steps are
completed model work; timings are observed, not output-normalized.
Pool numbers are post-drain samples, not instantaneous peaks or
freed VRAM. Pairs compare prompt, actual token IDs, text digest,
input/output usage and finish; check actual cache/step deltas separately.

### Original controls: 144/144 exact

144 new requests, six clean lifetimes. All cached frontiers and executed
work unchanged. Mixed LRU/FIFO cached 100032/83648 tokens, outputs
3256 (0.8B; seven stops) or 2946 (2B; 19 stops) per arm. Measured
H8c → H8e:

| Model / policy | Steps | Wall s | Shift F TTFT ms | Return F TTFT ms | Shift X TTFT ms |
|---|---:|---:|---:|---:|---:|
| 0.8B LRU | 102237 | 80.356 → 80.564 | 32.480 → 29.056 | 30.146 → 26.460 | 44.049 → 55.881 |
| 0.8B FIFO | 118621 | 88.694 → 88.249 | 33.013 → 28.674 | 30.355 → 25.598 | 43.924 → 56.550 |
| 2B LRU | 101939 | 137.112 → 136.959 | 44.338 → 40.801 | 43.246 → 37.138 | 55.581 → 67.181 |
| 2B FIFO | 118323 | 149.289 → 149.508 | 45.010 → 40.565 | 40.909 → 37.410 | 55.267 → 66.880 |

- Hot F2/F3 still restore 1024 from RAM. After F3 the sampled cache
  changes 5 resident / 1 host → 6 / 0; 3084 → 3180 occupied pages.
  Final G (8180 input, 1024 cached), shift F and return F avoid three
  uploads. The later cold A miss now demotes one more root; shift X
  restores 8192 from RAM rather than forking. RAM restores 5 → 3,
  SSD restores zero. Fewer operations do **not** imply fewer bytes:
  five 33226752B uploads vs two plus one 121307136B upload, and the
  extra export. These are native payload sizes from qualified geometry
  and actual restore frontiers, not inferred per-entry IDs or DMA counters.
- LRU demotions 6 → 7, one unread SSD spill (121307136B) remains;
  FIFO 7 → 8, no spills. Freeing RAM after promotion changes the
  next cold choice. No general throughput win.

Nearby LRU preserves the original 8128 RAM alternative to 8192 SSD,
then 8192 resident repeat. Three demotions, two spills, two RAM and
one SSD restore per arm. Revisit D now retains a checkpoint with no
later use here; last G still needs SSD, with a measured regression.
57088 cached per arm.

| Model | Steps / output (stops) | Wall s | First / repeated E TTFT ms old → new | Last G TTFT ms |
|---|---:|---:|---:|---:|
| 0.8B | 43963 / 1559 (3) | 35.542 → 35.590 | 80.786 / 36.836 → 80.614 / 37.443 | 140.634 → 152.853 |
| 2B | 43743 / 1337 (5) | 59.362 → 59.444 | 105.195 / 45.518 → 107.925 / 46.301 | 164.946 → 179.286 |

Both models, equal admitted pages/vectors 38016/22 mixed and
41472/24 nearby. Occupied/allocated pool counts and retained charges:

| Arm | Peak pages | Peak vectors | Final occupied pages / vectors | Peak RAM B | Final RAM B |
|---|---:|---:|---:|---:|---:|
| Mixed LRU | 4608/5376 → 3936/4644 | 6/8 → 6/8 | 3840/5 → 3072/5 | 121784320 unchanged | 33359872 → 121784320 |
| Mixed FIFO | 4608/5376 → 4608/4644 | 5/7 → 6/8 | 4608/5 → 4608/6 | 79351808 → 121784320 | 33359872 → 0 |
| Nearby LRU | 3180/3972 → 3948/4740 | 6/8 → 7/9 | 3180/6 → 3948/7 | 122738688 unchanged | 122261504 → 477184 |

Final allocations equal sampled maxima; final disk charge zero mixed,
121307136B nearby (peak 242614272B) unchanged. Nearby trades one
115.6875MiB GPU checkpoint against retained RAM. Mixed allocates
91.5MiB less page backing but FIFO adds a vector set. No net UMA
or driver memory saving inferred.

### Repeated 8K: 22/22 exact

Run the retained H8c CLI (0.8B then 2B) and H8e (reverse order).
Use nearby LRU8, same limits and E warmup (8 output cap), cold G/X/Y,
then eight E requests **before** any spill. Each E has 8197 input,
8192 cached. All 11 measured requests per arm agree on steps and
output. E produces 128 tokens at cap on 0.8B and 69 at natural stop
on 2B. One demotion in setup. No further demotion, SSD spill or read.

| Model | Trace steps / output | Trace wall s | E1 / E2 TTFT ms | E3–8 median TTFT ms | E3–8 wall sum s |
|---|---:|---:|---:|---:|---:|
| 0.8B | 26081 / 1408 | 27.464 → 27.275 | 54.972 / 48.838 → 53.798 / 47.833 | 48.221 → 36.967 | 10.238 → 10.112 |
| 2B | 25617 / 936 | 38.862 → 38.889 | 67.605 / 55.532 → 69.990 / 54.920 | 56.524 → 45.632 | 10.143 → 10.077 |

Both models: eight RAM restores → two. Each of the six subsequent
hits beats the fastest corresponding H8c repeat (0.8B 36.830–38.653
vs 47.237–51.435ms; 2B 44.002–45.888 vs 55.555–58.848ms).
Six avoided 121307136B payload uploads per arm. This is steady demand
in one lifetime per binary/model, not six independent provider starts.

After E2, occupied pages/sets 2304/3 → 3072/4; peak allocated pages
unchanged (3108 / 3096 for 0.8B / 2B), allocated vectors 5 → 6.
Host tier 121784320B → 0, disk 0. Same 41472/24 admission. Retention
costs 768 occupied pages and one vector; no claim of free residency.

## Separate diagnostic: did the SSD writes help?

Same H8e CLI, original LRU mixed/nearby prompts, GPU and host
admission, RAM quota, target and policies. Omit the SSD configuration
only. Both original models, 86 additional measured requests in four
clean lifetimes. 86/86 paired outputs exact against the same H8e
controls; not counted in the 166 H8c comparisons. **Different disk allowance**: this isolates the
optional tier, not an equal-capacity replacement selector.

| Trace | 0.8B wall s with → without SSD | 2B wall s | Demotions / spills / RAM / SSD restores | Peak pages occupied / allocated |
|---|---:|---:|---:|---:|
| Mixed LRU | 80.564 → 80.616 | 136.959 → 136.759 | 7/1/3/0 → 4/0/1/0 | 3936/4644 unchanged |
| Nearby LRU | 35.590 → 35.223 | 59.444 → 59.179 | 3/2/2/1 → 1/0/2/0 | 3948/4740 → 4716/4752 |

- Mixed: the unread 121307136B spill at revisit C **did** make room
  for a demotion on scan X, the same request where the disk extent
  disappears. No demotion on intervening D/E. With disk, scan X ends
  12 occupied pages and one vector lower. The advantage reverses:
  by hot F3, 3180 occupied pages vs 2412 without disk. Without disk
  F2/F3 fork directly; shift X still restores 8192. Revisit C TTFT
  765.7→681.1 / 1341.1→1204.2ms. Identical steps, peak vectors 6/8,
  final pages, vectors and tier charges. No consistent trace wall win.
- Nearby: the two writes at cold Z/B precede actual demotions at
  shorter D/cold F. With disk, occupied pages are 1536 lower at cold F
  and 768 lower at the end; peak occupied/allocated vectors 7/9 vs
  8/10. Without disk, both E visits restore 8192 from RAM, not
  8128 RAM then 8192 resident. Cached 57088→57152; actual work
  43963→43899 / 43743→43679. Second E slows ~11ms; last G improves
  152.9→45.5 / 179.3→64.2ms. Final retained host/disk 477184B /
  121307136B → 0/0. A real placement trade-off, not a free speedup.
- Next compare useful GPU backing against spill cost at equal limits.
  At the mixed spill the cache was already full; both nearby spills
  occurred with room to grow. Treat this as a lead, not a veto:
  include a useful full-cache movement under pressure. Neither the
  absence of disk reads nor a longer admission forecast prices value.

## Decision and verification

Accept H8e for the existing opt-in native HIP path. Repeated 8K hits
save about 11ms TTFT on both models, and the shorter shift/return hits
also benefit. The extra retained backing, slower displaced hit, and
late nearby cost are real trade-offs. No general wall-time gain,
new policy knob, kernel change, or wider model/concurrency claim.

All 13 L5 private-network `scripts/check.sh` phases passed. X2 used
the exact L5 overlay under the same isolation, then restored its clean
base. H8e vs H8c: 166 exact pairs, 188 new measured requests including
both repeat arms, ten server lifetimes. Shutdown, endpoints, process
groups, leader reap, quotas, provider token/commit observations and
accounted model steps checked. Four native lifetimes separate. X2
returned to 283406336B VRAM, busy 0, KFD empty, no owned extent or
retained descriptor. A1 untouched.

L5/X2 scratch `tmp/zg-idle-restore-20261213/`: tested Rust diff,
gate, build, native and HTTP logs, per-request results, lifecycle and
audits. Original source/corpus as in H8c. SHA-256 for matched execution:

- H8c CLI `b1789a4f9799cfcf617c164df80911252dc6fe7c069e11509508405956cad499`
- H8e Rust diff `26e8a89dee76c8f3887fc832560844ebb6ece8e7a6265afdd8c76f1c132374f0`
- H8e native test `ead817e2c07237d71d83bfcaf51ecef46e800176c2f83e9fc23fe4c3e0cc817d`
- H8e CLI `14c83b158c6c249cd2a3702e66dea5c887dc376c8e908af6da961e3688a4dffa`
