# H8g — price the full export on cold misses, 13 Dec 2026

**Accept for the opt-in Reference64 HIP tier path.** Faster short
misses on both original BF16 Qwen3.5 models, at the cost of earlier
pool growth and two additional mixed LRU RAM restores. Not a throughput,
total transfer or memory saving. No new defaults.

## Decision and guards

- Vs [H8f](ROCM_IDLE_BACKING_SPILL_VALUE_2026-12-13.md) `9c8046eb`,
  retain cold survivor order and value rank. When full-context logical
  admission would displace an entry, defer a selected RAM export if
  its complete 128-token page span exceeds the incoming prompt's and
  the current pool fits a zero-frontier 64-token append. This prices
  the image, not its singleton retirement gain. No alternate victim
  or spill for that refusal. No forecast credit, reservation or promise
  of later fit. Physical pressure, cancellation, private publication,
  expiry, quota, pins and the separate SSD screen unchanged.
- X2 gfx1151, both models, FIFO and LRU. A 65-token unrelated miss
  leaves the full four-root cache, publication and pool unchanged.
  Hold the actual remaining vector sets via independent snapshots;
  same miss now demotes a 2048 root and makes the first append fit.
  Observed 192 pages and one vector released per arm. Useful spill
  under idle-vector pressure still permits subsequent 48-page release.
  All four isolated RAM/SSD runs passed, including continuation,
  pin/replacement/revocation, pressure, cancel, all 42 state domains
  and 248320 logits. No change to live rows or admission limits.

## Serial HTTP, H8f → H8g

Same H8f binaries as controls, exact prompts and greedy EOS/cap128,
context18432, active/cohort8, device24GiB, host16GiB, RAM128MiB,
SSD512MiB, floor1024MiB, target2, TTL off, selected live RAM on.
Mixed six entries/38016 pages/22 vectors; other traces eight/41472/24.
166/166 pairs exact: source/preparation, prompt and text digests, IDs,
usage, finishes, committed work and cached frontiers. Counts in model
order 0.8B / 2B. Wall seconds sum request groups, not listener setup.

| Trace | Steps | Output (natural stops) | 0.8B wall | 2B wall |
|---|---:|---:|---:|---:|
| Mixed LRU | 102237 / 101939 | 3256 (7) / 2946 (19) | 80.032→79.918 | 137.043→137.024 |
| Mixed FIFO | 118621 / 118323 | 3256 (7) / 2946 (19) | 88.574→88.562 | 149.520→149.530 |
| Nearby | 43963 / 43743 | 1559 (3) / 1337 (5) | 35.553→35.592 | 59.420→59.463 |
| Repeated 8K | 26081 / 25617 | 1408 (0) / 936 (8) | 27.336→27.368 | 38.875→38.966 |

- **LRU TTFT ms:** B (122 input) 180.637→43.474 / 263.140→80.903;
  F1 (1044) 351.017→315.215 / 659.494→617.046. Both miss-time
  exports avoided. H8f B also varied across prior runs; one H8g
  trace per model, not isolated DMA timing. F2/F3 now upload 1024
  each, costing 3.4–4.6ms per hit. X still uploads 8192. Demotions
  4→5, RAM restores 1→3; no disk. Work shifts to X/Y scans and
  final A; on 0.8B final A TTFT 7974→8056ms.
- **Physical trade:** at B, H8f recovered 672 pages and one vector;
  H8g occupies 3096 vs 2424 pages. At F1, H8f recovered 768 pages
  and one vector. H8g now occupies 1644 vs 888 pages, allocates
  3864 vs 3180 and retains 22306816 vs 121784320 host bytes.
  Same sampled LRU peaks 3936 occupied / 4644 allocated pages,
  6 / 8 vectors, 121784320 host bytes. Samples after drain, not
  transient maxima; no inference about aggregate bytes from counts.
- **FIFO:** demotions 8→6, three uploads, no disk. B faster by
  8.8 / 7.4ms. Same sampled peak 4608 / 4644 pages and 6 / 8 vectors;
  more intermediate vectors. **Nearby and repeated:** identical
  placement and pool samples including nearby two spills, one SSD
  restore; stable 8K two RAM uploads then six resident hits.

## Reproduction and retirement

L5-authored overlay on X2 clean `7f194b14`, reverted after build.
`tmp/zg-direct-value-20261213/` on L5/X2: isolated build and runners,
guard logs, HTTP results, lifecycle receipts and audited comparisons
against `tmp/zg-spill-value-20261213/`. No quantized source in this run.
Four native and eight HTTP lifetimes retired: leader/group, endpoints,
quota, extents and visible descriptors clear, VRAM back at 283406336B,
zero busy, empty KFD. L5 private-network `scripts/check.sh`: all
13 phases passed, 19:12:01–19:21:25 Singapore. Independent tier
eviction remains open; keep actual slot checks and phase-shift costs.
