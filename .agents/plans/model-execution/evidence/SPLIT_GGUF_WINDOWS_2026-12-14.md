# Split GGUF verified windows · 14 Dec 2026

Source access on Linux, not an execution route. No new weights.
[Qwen4 source review](QWEN4_TEXT_SOURCES_2026-12-14.md) motivates the
layout; neither Qwen4 family has been opened.

## Original-byte comparison

- Approved Unsloth Qwen3.5-0.8B-Q8_0, 811,843,840 bytes, SHA-256
  `0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c`.
  Local llama.cpp 1.1.1 `llama-gguf-split --split-max-tensors 160`
  produced two parts (546,477,504 and 265,366,560 bytes).
  `--merge` produced 811,843,936 bytes. The merged directory with
  `split.count = 0` passed standalone validation; neither part did.
- Imported only into a disposable local cache. Dropped the descriptor
  lease after preparing the plan. Opened through the same pinned files
  with 1 MiB authentication chunks and 16 MiB metadata admission.
  Compared each tensor by name, encoding, shape and byte length against
  original and merge, then checked its actual shard and file-local offset.
- Both passes matched **320/320 tensors**, 160 per shard, and all
  **800,881,920 payload bytes** against both controls: 115 vectors
  and 758,848 matrix rows in 628 windows. Headers and padding differ.
  The second pass used the final reader and reopened the same snapshot.
- 32 MiB host budget for verified windows. Maximum reservation sampled
  with a window held: 19,923,016 bytes; owner released and ledger zero
  after drop. Not peak RSS. Initial cache import refused 75,628,544 bytes
  against 32 MiB before reading the family. Retried setup with a separate
  128 MiB import budget and verified release before the 32 MiB read.
  No policy changes.

## Large-offset lookup control

- Used the [public text configuration](QWEN4_TEXT_SOURCES_2026-12-14.md)
  with installed Transformers 5.20.2 `Qwen4ExpTextNGramEmbedding`.
  Replaced only the final embedding allocation/lookup with an ID capture.
  The config omits `seed`; the reference default 1234 is a diagnostic,
  **not** authority for real checkpoint constants.
- Sixteen heads from prime sizes starting at 10,000,000: 160,003,086
  addressable rows, padded to 160,003,584 (multiple of 512), width 128.
  With a 192-byte single-tensor header, 72 or 136 bytes/row would give
  11,520,258,240 or 21,760,487,616 bytes, respectively. These match both
  second-part listings. File size does **not** establish encoding,
  location, scales or contents.
- Input IDs: `361 26003 29 248046 248068 0 248044 248319 23 18
  248044 248044 17 361 26003 29`. All 256 addresses matched scalar
  integer products/XOR/remainder and every two-chunk split with the
  preceding two IDs supplied. Current EOS retained its context; the
  following ID started fresh. 248046 did not reset. Rounding the three
  multipliers (23703573157769, 20109073645365, 8052911324071) through
  F32 changed **256/256** addresses. No Rust PLE or cache-state claim.
- Generated a two-part synthetic family with a dummy first member and
  a sparse Q4_0 table of that shape, distinct row markers at the selected
  addresses. Default source cap refused. Explicit 12 GiB *family* limit
  admitted the 11,520,258,536-byte family through the verified scan;
  no change to direct loading. Under the same 32 MiB reader budget,
  **262/262** reads matched bytes and offsets: 256 requests plus first,
  last, straddling and following rows at 4 and 8 GiB. 165 started above
  4 GiB. Past-end refused, maximum sampled reservation 18,874,416 bytes,
  zero after drop. Synthetic bytes only, not Qwen4 weights.

## Lookup staging cost

Reopened that synthetic snapshot with a 160 MiB host budget, 128 MiB
metadata envelope and 8 MiB prepaid window cache. Read the same 256
addresses in token/head order (232 distinct). All bytes matched and
every ledger returned to zero. For **18 KiB** of requested row data:

| Authentication chunk | Hits / requests | Verified bytes staged on misses |
|---|---:|---:|
| 4 MiB (default) | 0 / 256 | 1,024 MiB |
| 1 MiB | 0 / 256 | 256 MiB |
| 256 KiB | 0 / 256 | 64 MiB |

Checked each miss against the charge for complete intersected chunks
plus range metadata. Excludes the initial file scan. Not physical SSD
traffic or timing. Smaller chunks raise index costs: at 256 KiB, the
listed Q4/Q8 families would require 79,169,024 / 130,050,560 bytes
for the 8 MiB base and chunk records alone, before directories and
labels. No new default. Compare resident or batched, page-grouped
gathers before relying on one authenticated miss per head.

## Extent manifest preflight

16 Dec · [Window admission](../../../../crates/zerogravity-artifacts/src/source_weights/tensor_window.rs)
checks every shard before reserving metadata or starting scan workers,
for both split GGUF and indexed SafeTensors. [Scan geometry](../../../../crates/zerogravity-artifacts/src/ssd_extent.rs)
counts compact v1 JSON bytes from fixed fields, decimal offsets and the
actual tail length. No index allocation or chunk walk at preflight.
The scan still verifies source stamps and SHA-256, serializes the same
manifest and checks the 16 MiB cap before hashing it.

- Same 158,730 chunks: nine-byte tail fits exactly, ten exceeds by one byte.
- [Q8 part 1](QWEN4_TEXT_SOURCES_2026-12-14.md#x2-q8-snapshots) exceeds the byte cap
  at 256 KiB despite fitting the chunk count. The X2 SDK refused it
  before reading weights (4,848,403 process `rchar` bytes including
  native assets). Explicit 512 KiB retry opened both shards.
- Private isolation: strict Clippy, 136 focused tests and all 13 workspace
  phases passed. Restored SDK text tests: 10 passed, six external cases ignored.

## Regression scope

- [Cache bridge](../../../../crates/zerogravity-artifacts/tests/cache_source_bridge.rs):
  out-of-order manifest inputs, absent secondary architecture, Q8_0 rows
  and expert planes at identical relative offsets, native axes, bounds,
  cross-shard reuse, cancellation and final-owner release. Mutation
  invalidates new reads and reopening, not held immutable bytes.
- Missing/mixed files, duplicate ordinal/name, inconsistent totals,
  truncation, incorrect metadata type, incomplete merge and external
  scales refused on ordinary open. Single-file direct limit remains 4 GiB.
- Private network: strict Clippy and 135 focused tests (library, cache
  bridge, matrix binding, SSD extents, tensor windows and verified shards).
- No tokenization, model binding, physical GPU, serving or performance
  qualification. See later [scaled lookup](QWEN4_TEXT_SOURCES_2026-12-14.md#scaled-lookup)
  and the paired [dense](QWEN4_TEXT_SOURCES_2026-12-14.md#split-dense-projections)
  and [routed](QWEN4_TEXT_SOURCES_2026-12-14.md#routed-expert-scales) windows.
  Genuine checkpoint roles and working sets still require separate checks.
