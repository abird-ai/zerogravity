# Qwen4-35B-A3B text sources · 14 Dec 2026

[X2 Q4 snapshots](#x2-q4-snapshots) and [Q8 snapshots](#x2-q8-snapshots)
were initially CPU qualification only. See the [current matrix](../TODO.md#qwen-execution-matrix)
for subsequent CPU and ROCm delivery. No remote code execution. Both
listings declare Apache-2.0; check auxiliary assets separately.

The [CPU foundation sweep](CPU_GGML_WEIGHT_FAMILIES_2026-12-13.md#cpu-foundation-sweep) reran all ten
Qwen4 CPU/text tests, including cross-window replay and rollback.
Only Qwen3.5 used original weights in that sweep. See the subsequent
[short Q4 traces](#corrected-short-cpu-traces), [sparse continuation](#multi-batch-sparse-continuation)
and [framed answer through stop](#framed-natural-stop).

## Inputs and ownership

- [Qwen original][hf]: `Qwen4MoeForConditionalGeneration`, `qwen4_moe`,
  text `qwen4_moe_text`. [Index][index]: 1,466 entries, 33 SafeTensors
  files. 1,101 language tensors plus the untied LM head span **all 33**;
  333 vision and 31 MTP entries are not needed for ordinary text.
  Declared tensor bytes 113,646,523,896; listed files 113,646,722,552
  bytes. File names do not establish per-tensor dtypes or shapes.
- [Unsloth GGUF][gguf]: two independent choices, not four parts of one
  model. No root config or tokenizer JSON in that listing. Bind the
  original configuration and the chosen token protocol explicitly.

| Family | Part 1 bytes | Part 2 bytes | Total bytes |
|---|---:|---:|---:|
| UD-Q4_K_XL | 24,719,106,144 | 11,520,258,240 | 36,239,364,384 |
| UD-Q8_K_XL | 40,530,169,952 | 21,760,487,616 | 62,290,657,568 |

- [Acquisition](../../../../crates/zerogravity-artifacts/src/acquisition/executor.rs)
  checks selected split filenames, not their internal directories.
  [Canonical loading](../../../../crates/zerogravity-artifacts/src/cache/manifest.rs)
  requires one GGUF, config and tokenizer. Even the smaller part exceeds
  the [4 GiB direct materialization limit](../../../../crates/zerogravity-artifacts/src/source_weights.rs).
  Raising it or concatenating files does not solve source ownership.
- [Split windows](SPLIT_GGUF_WINDOWS_2026-12-14.md) authenticate the
  complete family and bind each tensor to its own file. Do not infer
  table location, dtype or optional scale from file size.

### Q4 acquisition preflight

15 Dec 2026 · User approved both Q4 parts and original
text assets **after correctness fixes**, separate 40 GiB managed cache
on **pvl-x2** only. Preflight below predates [acquisition](#x2-q4-snapshots).

- X2: 1.2 TiB free on /home, 30 GiB RAM (10–14 GiB available),
  existing 96 GiB root, no separate Q4 root yet. Use bounded CPU
  windows, not simultaneous full-model loads. X2 stores other models;
  L5 authors the code and retains smaller local controls.
- L5: Qwen3.8-27B exceeded host RAM. Verified the X2 manifest and
  all 31 payloads by SHA-256 before the user-approved L5 cleanup.
  Released the exact reference and discarded its interrupted pull
  under exclusive locks. Managed reclamation retained five shared
  blobs. All six remaining snapshots verified. Charge fell 70.60 →
  17.84 GiB, no quota change. Do not refill L5 with other models.
- [Component resolution](../../model-acquisition/README.md#explicit-components):
  `pull components` with one `tiktoken_text` original and one `weights`
  family. The [native pair](#paired-cache-snapshots) keeps the four
  root files in one independently pinned manifest. No compatibility
  JSON, opaque bundle or relaxation of ordinary pulls. Scripted split
  resolution, managed publication and offline reopening, existing strict
  closure controls and SDK checks passed (14 + 8 + 5). On X2 the
  release CLI dry-run selected exactly the six approved files,
  36,244,203,208 bytes. No credentials or implicit companions.
- Set `WindowOpenLimits::max_source_bytes` explicitly to the approved
  split sum, not the 4 GiB default. No direct materialization. From the
  published geometry, [state](#retained-state-admission) at 2,048 slots
  on x86-64 needs 87,818,240 KV and pooled-key bytes plus 132,327,424
  recurrent bytes and the owner. Metadata, vocabulary, authenticated
  staging and [operator workspaces](#logical-ggml-prefill) are extra.
  No actual directory, host fit or full-reference co-residency claim.

### X2 Q4 snapshots

15 Dec 2026 · `pvl-x2` only, separate 40 GiB cache
`$XDG_CACHE_HOME/abird/zerogravity/models-qwen4-q4` (default base
`$HOME/.cache`). Keep the existing 96 GiB root unchanged. Reopen by
the two manifest SHA-256 values, not by alias or guessed path:

- `original` [Qwen][hf]: `56e00ea50c18cb0bc3040d9d097bb0813b8a569aadfd22e96480127f91350f69`.
  The three JSON Git objects match the pinned tree. The rank file
  matches its LFS SHA-256 and all 248,044 ranks are contiguous.
  Stop IDs 248046 and 248044. No compatibility tokenizer.
- `weights` [Unsloth][gguf]: `2d74ff0e4c5eb76e6f93d5b239129abc0db17bc0b52cacaf734d4bfbfcc39d44`.
  Only `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`;
  both LFS SHA-256 values and lengths matched. Use
  `WindowOpenLimits::max_source_bytes = 36_239_364_384`.

### X2 Q8 snapshots

16 Dec 2026 · `pvl-x2` only, separate 64 GiB `models-qwen4-q8`
under the same XDG base. Preflight: 1.2 TiB free, 14 GiB RAM available.
The managed dry-run and pull selected exactly six files, 62,295,496,392
bytes. Verified two published manifests, empty staging and unchanged
40 GiB Q4 and 96 GiB ordinary policies.

- `original`: identical to [Q4](#x2-q4-snapshots), including all four file digests.
- `weights` [Unsloth][gguf]: `d7b2af17fffc6b2a2052118d33fcea7fcdb088bd0db72acc992c9dfefc8ba604`.
  Only `UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-0000{1,2}-of-00002.gguf`.
  The manifest matched both pinned LFS lengths and SHA-256 values.
  Set `WindowOpenLimits::max_source_bytes = 62_290_657_568` and use
  **512 KiB** scan chunks.
- Applying Q4’s 256 KiB setting to Q8 failed before inference and released
  all host reservations. Part 1 fits the 200,000-chunk limit (154,611), but its
  [extent manifest](../../../../crates/zerogravity-artifacts/src/ssd_extent.rs)
  needs 17,583,414 bytes, over 16 MiB. At 512 KiB the same index needs
  8,791,836 bytes (77,306 chunks). No limit or trust change.

### X2 original SafeTensors

29 Dec · Owner authorized the required downloads into X2's managed
ZeroGravity cache. Separate 128 GiB `models-qwen4-original` root under
the same XDG base. Do not change the ordinary or split-family policies.

- `pull components` at `Qwen/Qwen4-35B-A3B` revision
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`. Same four `tiktoken_text`
  inputs as [Q4](#x2-q4-snapshots); `weights` selects only
  `model.safetensors.index.json` and its resolved closure. No remote code.
- Dry-run: 113,651,751,634 logical bytes across both components. All
  33 shards have provider SHA-256, 113,646,722,552 bytes combined.
  Index, JSON, license and README are first-seen. Limits: 114,000,000,000
  snapshot bytes, 4,000,000,000 per file. No credentials.
- 30 Dec · The four-file snapshot matches the approved `original`
  manifest. [Managed retries](../../model-acquisition/TODO.md#managed-retries)
  credited five complete shards, not the retained partials. Rehashed and
  copied the existing prefix, then completed shards 6–7. For 8–33, the
  managed executor stopped after verified installation of each selected
  shard from the pinned plan. No subset snapshots, quota change or deletion.
- Published the complete `weights` component through the original executor:
  `43a39ce4be7d17432dbce8fe8a0b7e6b8bb749e838b549b7d7fdee19743311f5`.
  All 113,646,722,552 shard bytes reverified as hits. Complete weight
  manifest: 113,646,912,810 bytes including index and sidecars. Durable
  after 133.35 s of execution; charged 118,953,504,768 bytes, zero future
  reservation. Each acquisition process remained below 165 s.
- Separate isolated offline `pull components` verified both manifests and
  reopened all files. Weight index SHA-256
  `0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947`,
  not the manifest identity. Index/header census: 1,466 tensors, including
  1,102 text roles. Three I64 PLE controls (3/16/16); 128 BF16 tables
  `[1250028,128]`, fused indexer `[640,2048]` and routed gate/up
  `[256,1024,2048]`. No original inference claim from acquisition.

### X2 low-bit snapshots

30 Dec · [Matrix authorization](../../../docs/CURRENT_HANDOFF.md#6-operational-checkpoint-and-validation).
`pull candidates hf unsloth/Qwen4-35B-A3B-GGUF` resolved revision
`e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. The pinned card identifies
`Qwen/Qwen4-35B-A3B`, Apache-2.0. Dry-ran and acquired two independent
`pull components` plans in X2’s separate `models-qwen4-low` (64 GiB),
each with the [same four original files](#x2-q4-snapshots). No model code.

| Family | Weight bytes | Weight manifest SHA-256 |
|---|---:|---|
| UD-IQ1_M | 22,984,134,944 | `6c11506cbc70b3dc36f72f515feca0aa3b9c80b88d14bd30fe667f563465af0f` |
| UD-IQ2_XXS | 23,916,876,064 | `77d4308632364d9bd5e3bd696de1dbccf2a2f072ae5229d35399717ef8fbe5e6` |

- Both complete two-part families have provider SHA-256. IQ1 stopped at
  the first boundary; the next process reached its cap after publication.
  A fresh managed run verified the full pair and returned success. IQ2
  resumed 11,285,485,657 verified bytes and reused the identical
  11,520,258,240-byte second part. Retained partials left intact. Separate
  private-network `--offline` reopening passed for each pair.
- Both authenticated directories: 912 tensors, including BF16 ×24, F16 ×1,
  F32 ×335, IQ4_NL ×2. IQ1 adds IQ1_M ×8, IQ2_S/XS/XXS ×16/56/40,
  Q4_K/Q5_K ×66/32, Q8_0 ×332. IQ2 adds IQ2_S/XS/XXS ×16/64/24,
  IQ3_S/XXS ×8/8, Q4_K/Q5_K/Q6_K ×47/1/70 and Q8_0 ×312. These are
  mixed files, not uniform one- or two-bit weights.

### Original and split CPU execution

30 Dec · [Source binding](../../../../crates/zerogravity-model-qwen35/src/qwen4/mod.rs)
uses the approved configuration for both layouts. On indexed weights,
require the same upstream identity and config digest as the text supplier.
Admit metadata before copying the index and parse only authenticated shard
headers. The cache weight manifest, shard index and immutable source owner
remain separate. Check the complete text inventory; no MTP or vision execution.

- Preserve signed I64 controls before range checks. Gather global PLE rows
  across the 128 numeric shards into a single admitted permutation, including
  duplicates. Only selected expert planes and bounded dense rows are read.
- Original BF16 storage with `ProjectionContract::Source` FP32 arithmetic,
  **not** Torch BF16 parity. Use zero-centered grouped and attention norms,
  raw gated RMS, `-exp(A_log)`, grouped value heads, fused indexer Q/K,
  absolute sparse reduction positions and FP32 router probabilities.
  Keep converted GGUF head order, scales and logical GGML batches separate.
- [Private regression](../../../../crates/zerogravity/src/builtins/text/qwen4/tests.rs)
  `windowed_native_generation`: set `ZEROGRAVITY_QWEN4_CACHE` to the managed
  root, `ZEROGRAVITY_QWEN4_DISK_BYTES` to its policy and
  `ZEROGRAVITY_QWEN4_WEIGHT_SNAPSHOT` to the approved weight digest above.
  X2 release, four Rayon threads, private network, 4 GiB host admission,
  512 KiB scan chunks, capacity 512. The first five-ID original check used
  1 MiB chunks. No full-shard materialization.
- On original, UD-IQ1_M, UD-IQ2_XXS, UD-Q4_K_XL and UD-Q8_K_XL, leaving
  1 MiB available refused a session. After pressure release, prefill 5+7 IDs
  (`The capital of France is Paris. The capital of Italy is`), cancel after
  readout, verify unchanged root and retry. All 248,320 finite logits matched
  the cancelled attempt and an independent whole prefill bitwise. Feedback
  ID 21047 brought both to frontier 13 with identical logits. Within each
  source only; not cross-format or independent framework/state parity.
- All five raw scheduler requests returned ` Paris.` (5+2, length). GGUF
  completions matched direct GGML generation. Host reservations returned to
  baseline on shutdown; KFD empty and VRAM 274,448,384 bytes before/after
  each process. Complete checks took 118.60/36.81/56.64/59.63/126.50 s
  respectively, not throughput measurements. No sparse-boundary, ROCm or
  public serving credit from these CPU runs.

### X2 shared HIP weight placement

31 Dec · gfx1151, private network. The [window projector](../../../../crates/zerogravity-gpu/src/resident_program/window_projection/weights.rs)
places selected text operands at model load, not session open. No MTP or
vision. The host still coordinates transforms, small coefficients, token
history and activation transfers. [Uninterrupted public request](../../../docs/CURRENT_BASELINE.md#hip-window-weight-placement).

`physical_hip_projected_session`, release, `ZEROGRAVITY_TEST_WINDOW_RESIDENT=1`:
8 GiB host, 80 GiB device including 1.5 GiB runtime space. Two private
512-position sessions (220,118,016 B each) and a 32 MiB turn protected.
Unplaced bytes are original source extents, **not** transferred bytes.

| Weights | Device weight leases B | Unplaced B | Sampled VRAM increase B |
| --- | ---: | ---: | ---: |
| Original BF16 | 83,774,990,336 | 27,257,706,496 | 84,468,051,968 |
| UD-Q8_K_XL | 64,666,891,172 | 0 | 65,470,533,632 |
| UD-Q4_K_XL | 36,760,508,116 | 0 | 37,914,103,808 |
| UD-IQ2_XXS | 24,022,284,248 | 0 | 25,096,515,584 |
| UD-IQ1_M | 23,099,701,008 | 0 | 24,161,140,736 |

- All five: CPU Reference state and 248,320 logits bitwise at 5 and 6
  (`11751`, `13`); cancel, retry, duplicate-row continuation and state at
  14. Shared and routed four-row SwiGLU matched separate operations.
  Each fully placed GGUF chain uploaded only input and a status word.
  Q4 also matched after importing independent histories at 2,051 and
  advancing to 2,052 and 2,053. Not a new full-prefix numerical replay.
- Q4 pressure control: 512 MiB provider, 62,538,016 B retained and
  35,571,126,272 B unplaced. Same short results, third session refused.
  SDK peer cancellation, retry and HTTP 503 recovery released host and
  provider. Interrupted resident SwiGLU fenced the entire 78.5 GiB
  provider and prevented publication. All processes, including faults,
  returned to 272,351,232 B VRAM and empty KFD after deferred frees.

### X2 windowed HIP projections

30 Dec · Projection-only control, before [resident recurrence](#x2-resident-recurrence).
The [projected session](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward.rs)
uses the same source issuer, logical state authority and fixed reductions as
`TextSource::session`, **not** the SDK’s logical GGML batches. No CPU retry
after a device refusal.

- [HIP projector](../../../../crates/zerogravity-gpu/src/resident_program/window_projection.rs):
  verified dense rows, shared projections, selected expert planes and final
  readout. Inputs and outputs are token-major. Packed dots use their original
  activation partners; F32 uses the existing source tree. BF16 and F16
  widen stored weights and use ordered FP32 products and sums. No post-dot
  scale or unaligned Q4_0 support in this path.
- Host owned embedding and sharded PLE gathers, the squeezed GGUF shared
  gate, nonlinearities, routing and ranked reduction, history, GDN, KV and
  sparse selection. The short prompt fills one compressed indexer group
  and a partial group but does not cross the sparse cutoff. **Hybrid**,
  not full device residency, public serving or independent quality parity.
- [Release controls](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification/window_projection.rs):
  `zerogravity-gpu --lib --features qwen-source-qualification,hardware-abort-probe`,
  `physical_hip_projected_session` and `physical_hip_projected_unknown` in
  separate private processes with the CPU snapshot variables above. X2
  `0000:c6:00.0`, gfx1151 Wave32, 4 GiB host including a 512 MiB backend
  allowance, 512 MiB provider, 2 GiB device policy. Scan chunks 512 KiB,
  capacity 512, four Rayon threads. Admission limits, not RSS measurements.
- All five sources refused a 4 KiB model envelope without advancing or
  fencing. After retry with the full provider, `The capital of France is`
  picked 11751, then 13 on feedback. At both frontiers (5/6) all 248,320
  finite logits and committed lookup, convolution, recurrent, K/V, compressed
  keys and partial sums matched CPU bitwise. The feedback commit cancelled
  after readout and retried exactly. No live device tiles after readback;
  host and provider reservations restored after shutdown.
- UD-IQ1_M, UD-IQ2_XXS, UD-Q4_K_XL, UD-Q8_K_XL and original checks took
  36.05/34.92/59.20/88.43/81.35 s respectively, including CPU controls.
  The first IQ1 cleanup check stopped on deferred release; a preliminary
  IQ2 wrapper failed after its test. Both were checked for release separately
  and superseded by full runs. Every final case, including the fault below,
  returned to 274,448,384 VRAM bytes and empty KFD after process retirement.
- IQ1_M fault: interrupted a sibling after real launch with an already
  checked prefill awaiting publication. Both roots stayed unchanged, retry
  refused, PCI fenced. The 512 MiB provider stayed charged, including
  2,951,300 live device bytes. Host rose from 1,331,703,939 to 1,342,411,411
  bytes. No in-process recovery or credit for uncertain writes.
- [Packed control](../../../../crates/zerogravity-gpu/src/hip/packed_rows/tests.rs):
  all 24 encodings passed CPU comparisons at 1 and 16 inputs. Q6_K now
  rounds the corrected integer lane to FP32 before wide FMA emulation;
  the first crafted lane is −30,439,741. Reduction order and wide policy
  unchanged. These comparisons do not prove universal FMA equivalence.

### X2 resident recurrence

- Same source/host/device policy and release controls as the projection-only
  run. [Session-local banks](../../../../crates/zerogravity-gpu/src/resident_program/window_projection/recurrent.rs)
  hold three disjoint FP32 planes per GDN layer: one committed, two alternating
  private destinations. Only selectors and host state change at publication.
  Recheck local poison and cancellation under the global physical fence.
  The model admission retains the backend allowance through actual cleanup
  or quarantine. No host shadow of the matrices; one admitted matrix per
  projected session for diagnostic comparison.
- [Wave32 differential](../../../../crates/zerogravity-gpu/src/hip/gdn/tests.rs)
  passed grouped and tiled Q/K mapping (2 keys, 6 values), sticky overflow
  and the existing FMA check. With every lane underflowing to −0, HIP
  initially returned −0 instead of the X2 AVX2 reference’s +0. Both dots
  now add the same empty +0 tail. The signed-zero regression passed.
- Original BF16 (grouped) and UD-IQ1_M, UD-IQ2_XXS, UD-Q4_K_XL and
  UD-Q8_K_XL (tiled) passed the same 5+1 check. At frontiers 5 and 6
  all committed domains and 248,320 finite logits matched CPU bitwise;
  next IDs 11751 and 13. Completed in 86.83/36.29/38.32/67.24/91.73 s
  respectively including CPU, admission and rollback controls. Not benchmarks.
- 30 × 3 × 32 × 128² FP32 words = 180 MiB/session. Two live sessions
  fit; the third refused and released partial allocations. One byte short
  failed during bank construction; 4 KiB extra admitted banks but not
  the first tile. No fence, root advancement or charge leak on pressure.
  Post-launch cancellation drained a real recurrent write, then a cancelled
  two-token draft left the committed planes unchanged. Feedback cancellation
  after readout and retry also passed. Normal shutdown restored both ledgers.
- IQ1_M in separate `physical_hip_recurrent_unknown` and
  `physical_hip_projected_unknown` processes: interrupt a sibling’s actual
  state write or matrix launch after the first session finishes readout.
  Neither root advanced; retry and clean shutdown refused. Live device bytes
  377,536,900 / 380,438,660 respectively. After dropping sessions and the
  provider, PCI stayed fenced with 536,870,912 bytes reserved. Host still
  held 809,503,339 / 820,012,651 bytes against a 272,434,267 source baseline,
  including backend and staging. All runs returned to 274,448,384 VRAM bytes
  and empty KFD after retirement.
- This check kept convolution, gathers, stream mixing, routing, attention,
  KV and sparse selection on the host. No longer-context, concurrent
  generation, independent reference or public Qwen4 serving claim.

### X2 gathers, streams and convolution

- Same projected Reference sessions and limits. The [authenticated gather](../../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/gather.rs)
  validates the full issuer, follows actual shard extents and batches up to
  64 selected unique encoded rows across windows. HIP decodes token and PLE
  rows in local power-of-two batches, then the host restores request order
  including duplicates. Original BF16, Q8_0 and IQ4_NL; no scaled device
  lookup or widening of the public resident embedding profiles.
- [Ordered HIP](../../../../crates/zerogravity-gpu/src/resident_program/window_projection/ordered.rs):
  per-stream RMS, sigmoid-weighted mixing, broadcast injection, PLE gated
  dot, SiLU and SwiGLU, GDN Q/K normalization and gated readout. Separate
  original scalar and GGUF vector exponentials. Vector SiLU refuses outside
  ±256 before dispatch. Tail, nonfinite and interval controls passed without
  poisoning the owner. The existing ordered FP32 differential passed too.
- [Device convolution](../../../../crates/zerogravity-gpu/src/resident_program/window_projection/recurrent.rs):
  one three-slot history per GDN layer and per dilated PLE lane. GDN history
  and matrix share a selector; PLE lanes rotate independently. Only validated
  completions can feed another row; selectors publish with the same logical
  root. No host history shadow. Resident total 198,475,776 bytes/session,
  two fit, third refused with rollback. One byte short and first-tile
  pressure both remained recoverable.
- [Real-source control](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification/window_projection.rs):
  same 5+1 prompt/feedback, all 248,320 logits and committed state bitwise
  identical to CPU, 11751 then 13. Cancelled after GDN enqueue and after
  four draft tokens (one PLE lane reused); verified committed state, then
  cancelled feedback publication and retried. Eight more state-only tokens
  with repeated IDs crossed a 64-row PLE batch. All domains agreed at 14.
  Normal shutdown restored the ledgers.
- Original BF16 / UD-IQ1_M / UD-IQ2_XXS / UD-Q4_K_XL / UD-Q8_K_XL:
  136.92 / 46.43 / 54.54 / 80.93 / 128.43 s including CPU and fault-free
  controls. No performance comparison. First four restored 274,448,384 VRAM
  bytes and empty KFD. The first Q8 test passed internally but the wrapper
  stopped on a 2 MiB lower idle reading. Rechecked idle PCI, KFD and process
  retirement, then repeated Q8; 272,351,232 bytes and empty KFD both sides.
- IQ1_M: three separate post-launch interruptions (convolution, recurrence,
  projection). Each refused the other session’s pending commit, further use
  and clean shutdown. After dropping sessions and provider, PCI stayed fenced
  with 512 MiB reserved; host retained the backend allowance and in-flight
  staging. All returned to 272,351,232 VRAM bytes and empty KFD at retirement.
- This check kept routing and ranked expert reduction, the squeezed GGUF
  shared gate, attention, KV and QSA on the host.

### X2 routing and attention

- [Expert routing](../../../../crates/zerogravity-model-qwen35/src/qwen4/residual/experts.rs):
  HIP normalizes all logits before ranking, breaks ties by lower ID and
  renormalizes selected mass. Original scalar and GGUF vector reductions
  remain distinct. The host groups work by expert and restores unweighted
  rows to rank order. HIP accumulates in rank order, then adds the shared
  row with its own sigmoid gate. Squeezed F32 gates use the source Wave32
  FMA tree. Underflow ties, a scalar/vector rounding split, ranked order
  and a dot midpoint with a scalar tail passed on X2.
- [KV](../../../../crates/zerogravity-gpu/src/resident_program/window_projection/kv.rs):
  append-only K/V planes, no host shadow. Only a live authority can reset
  the private cursor. Q/K normalization, mapped QK, masked softmax, PV and
  output gating run on HIP. Preserved lanes skip interior holes but include
  terminal zero FMAs; compact lanes address the same selected absolute KV.
  The dense legacy 256-token padding policy is unchanged.
- [Operator differential](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification/window_projection.rs):
  bitwise CPU agreement for 12 supplied masks in both modes, including
  31/32/33, 2,051–2,056 and signed-zero padding at 2,080. These use synthetic
  rows, not a live sparse selector. The 8,192-position softmax ceiling is
  still in force; no long session qualification follows.
- Same 4 GiB host admission and 512 MiB provider. At capacity 512, resident
  state rose by 20 MiB to 219,447,296 bytes/session. Two fit, third refused;
  partial admission and first-tile refusal restored capacity. All five
  matched all 248,320 CPU logits and committed state at 5 and 6, tokens
  11751 then 13, and all state at 14. Post-launch cancellation, discarded
  four-token draft, cancelled publication and retry remained bitwise exact.
  BF16 / IQ1_M / IQ2_XXS / Q4_K_XL / Q8_K_XL controls including CPU:
  135.62 / 52.29 / 56.16 / 91.82 / 130.13 s. Not benchmarks.
- IQ1_M: interrupted KV append, convolution, recurrence and projection in
  separate processes. Each fenced the PCI owner and refused an outstanding
  sibling publication, further use and shutdown. After drop, all retained
  the 512 MiB reservation plus host backend and staging. Both healthy and
  fault cases returned to 272,351,232 VRAM bytes and empty KFD at retirement.
- This check kept token hashing, GDN coefficients, scatter gate preparation,
  PLE residual addition, rotary and QSA on the host.

### X2 rotary and sparse selection

- [HIP pooling](../../../../crates/zerogravity-gpu/src/resident_program/window_projection/pool.rs)
  owns append-only keys and three partial sum slots per attention layer.
  Ordered sums, group mean, RMS and source rotation at group start;
  query rotation at absolute position. Score in head order, break ties by
  lower group ID and return chronological groups. The model checks IDs and
  adds the unfinished tail. No host shadow of the pooled state.
- [Q8 selector](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification/window_projection.rs):
  actual layer 3 Q/K and norms, varying prompt embedding rows and a zero
  row for a cutoff tie. Not whole-model hidden activations. Dense at 2,051,
  first sparse at 2,052. Every sparse mask and tie flag matched CPU through
  2,060, including the first 512 groups at the all-equal cutoff at 2,056.
  Cancelled a launched group closure, drained and retried. Discarded a
  different continuation through 2,054. All committed pooled and partial
  words matched before and after discard at 2,051 and at 2,057 and 2,060.
- Same 4 GiB host and 512 MiB provider. Capacity 512 added 670,720 bytes to
  reach 220,118,016 device bytes/session. Two fit, third refused. Partial
  admission and first-tile pressure released capacity. All five matched all
  248,320 CPU logits and state at 5 and 6 (11751, 13) and duplicate-row
  state at 14, including cancellation, discard and retry. BF16 / IQ1_M /
  IQ2_XXS / Q4_K_XL / Q8_K_XL checks including CPU: 132.98 / 50.92 / 69.60 /
  78.18 / 132.95 s. Not benchmarks.
- IQ1_M: interrupted a pooled key write, KV, recurrence, convolution and
  projection in separate processes. Each fenced pending publication, reuse
  and clean shutdown. PCI retained 512 MiB after drop. For the pooled write
  the host held 809,326,811 bytes including staging against a 272,434,267
  source baseline. All checks returned to 272,351,232 VRAM bytes and empty
  KFD at retirement. No whole sparse session or public route claim.

### X2 token addressing and GDN coefficients

- [Lookup](../../../../crates/zerogravity-model-qwen35/src/qwen4/lookup.rs):
  HIP evaluates full-width integer XOR products and per-head remainders.
  EOS sees its predecessors, then clears both history IDs. The model checks
  every returned address against the corresponding source head before a
  verified gather and stages the next history from input IDs. Split rows,
  consecutive EOS, high U32 addresses and a bad modulus passed on gfx1151.
- [GDN](../../../../crates/zerogravity-gpu/src/resident_program/window_projection/recurrent.rs):
  one armed submission orders coefficient generation before recurrence.
  Packed triples, softplus and raw gains stay on device. For x ≤ 20, widen
  the rounded source expf for log1p, not the pre-rounding approximation.
  [Differential](../../../../crates/zerogravity-gpu/src/hip/ordered_f32/tests.rs):
  32,794 cases matched all five CPU words (softplus, raw, gain, beta, scale);
  nonfinite inputs set sticky status. The separate ReferenceV1 log(1 + exp)
  control passed unchanged. HIP also scales mixer rows, forms scatter gates
  and evaluates the two ordered PLE additions.
- Same 4 GiB host, 512 MiB provider and 220,118,016 device bytes/session at
  capacity 512. All five matched every CPU logit and committed state at 5
  and 6 (11751, 13), then duplicate-row state at 14, including cancellation,
  discard and retry. BF16 / IQ1_M / IQ2_XXS / Q4_K_XL / Q8_K_XL checks with
  CPU: 136.11 / 54.28 / 60.00 / 94.70 / 136.11 s. Not benchmarks.
  Q8 layer 3 matched through 2,060 again; 12 supplied masks passed in both
  lane modes. All five IQ1_M interruption cases refused pending publication,
  reuse and clean shutdown. The interrupted coefficient/recurrence flight
  retained 512 MiB on PCI and 809,522,555 host bytes after drop. Each
  process returned to 272,351,232 VRAM bytes and empty KFD at retirement.
- Private reference execution. Host still prepares source constants, groups
  expert work, moves intermediates, owns logical ID history, validates and
  publishes. Not fused residency, GGML parity, whole sparse replay or serving.

### X2 private scheduled HIP delivery

- The [private adapter](../../../../crates/zerogravity/src/builtins/text/qwen4/hip.rs)
  holds one source-bound projector per model. Each worker row owns a
  separate greedy session and device banks. One position per turn, no
  cross-request packing. Completion and publication are counted separately.
  CPU GGUF still uses logical GGML batches. No fallback.
- Initial IQ1_M load refused the CPU serving host key. The source, HIP
  workspace, worker and transport now share the original process `system-ram`
  domain. [Release checks](../../../../crates/zerogravity/src/builtins/text/tests/qwen4_hip.rs):
  4 GiB host, 512 MiB provider under a 2 GiB device limit, one worker,
  two slots, 512 positions, output cap 8. Private network, gfx1151.
- BF16 and all four split GGUFs: observed two populated sessions together
  (440,236,032–440,236,408 resident bytes). Cancelled comma after ID 220
  (499 then EOF), retried from scratch with the same ID. Peer `The` matched
  its isolated IDs, text and usage: `2614, 513` on BF16, Q4 and Q8;
  `220, 17` on IQ1_M and IQ2_XXS. Not cross-format equivalence.
- At 1 MiB remaining host credit, 503 and no commit. After pressure release
  all five served `The capital of France is` → ` Paris.` over private
  loopback, IDs `11751, 13`, 5+2 uncached, four state-only steps and two
  readouts. Every process restored the host baseline of 59,595 B with no
  serving charge, returned the provider unfenced, then retired to empty KFD
  and 272,351,232 VRAM bytes. No public route or interactive latency claim.

### X2 device-side expert chains and wide attention

30 Dec · isolated release, gfx1151. [Qualification](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification/window_projection.rs).

- [GDN output](../../../../crates/zerogravity-gpu/src/resident_program/window_projection/recurrent.rs):
  coefficients, recurrence, per-head RMS and sigmoid gate share one HIP
  submission and numerical status. Core and normalized rows stay local;
  the final gated row returns to the host. Rows without a downstream
  consumer skip both transforms. Q4 and original BF16 matched CPU for
  all 248,320 logits at five and six positions and all committed domains
  through 14. Cancelled dispatch and publication left the original root
  intact; retry exact. Interrupted Q4 recurrence fenced both roots and
  retained 440,336,580 device bytes. The 512 MiB reservation survived
  provider drop. After exit: 274,448,384 B VRAM, empty KFD.
- [Full-tile SwiGLU](../../../../crates/zerogravity-gpu/src/resident_program/window_projection/swiglu.rs):
  one queue submission binds gate/up, activation, down and numerical
  checks. Only down and status return to host. Unsupported geometry or
  insufficient preliminary credit leaves separate HIP tiles eligible;
  no fallback after admission. Windows and output publication remain
  host-managed. No claim of full residency or throughput improvement.
- Extended the flight to contiguous rows, including non-power-of-two
  expert counts. Check all block and output certificates, not just row
  zero. Four independent embeddings on Q4 (split) and BF16 (merged
  routed gate/up) matched separate HIP projections and activation on
  shared and routed experts. A Q4 interval violation in the **last** row
  refused the flight. Both rechecked all 13 mapped masks through 16,384.
  [Three-token profile comparison](../../serving-and-speculation/TODO.md#serving-and-speculation):
  the GGML and Reference winners differed; each matched its own control.
- Q4 and original BF16, first shared and a nonzero routed expert: full
  flights accepted for separate and merged inputs, output bitwise equal
  to separate HIP operations. A finite out-of-range Q4 gate refused
  without publishing or fencing the next flight. Unknown
  completion blocked sibling publication, retained 442,306,924 device
  bytes and fenced the 512 MiB provider through shutdown. After exit,
  274,448,384 B VRAM, KFD empty.
- All five weight families at 512 positions: 5+1 CPU/HIP comparison
  matched all 248,320 logits and state at both frontiers, then all state
  through 14. Two banks admitted, third refused. Cancelled expert flight
  and complete candidate discarded, populated retry exact. Zero final
  provider charge. Separate [public 9+2 and 5+2 under pressure](../../serving-and-speculation/TODO.md#serving-and-speculation)
  used up to eight prompt positions per HIP turn on Q4.
- With KV and pool certificates checked before retirement, Q8 layer 3
  discarded 2,054 over committed 2,051 and matched CPU pooled state and
  partial sums through 2,060 with a tie. Q4 session replay remained exact.
  Interrupted KV and pool submissions independently fenced publication,
  retained 440,240,132 / 440,239,260 device bytes and kept the 512 MiB
  reservation through provider drop. VRAM and KFD restored after exit.
- Q4 SDK recheck at eight prompt positions per turn: two live roots,
  cancelled comma, peer matched isolation, retry ID 220. With 1 MiB host
  left, 503 without a commit; after release 5+2 HTTP returned ` Paris.`
  in two GPU forwards and commits. Idle host 59,595 B, no serving charge.
- [Pooled selection](../../../../crates/zerogravity-gpu/src/hip/ordered_f32.hip):
  the same Wave32 score fold and lower-ID tie rule now rank up to 8,192
  groups. Preflight 24/48 KiB shared memory against bank capacity. Only
  queries above 4,096 completed groups launch the wider kernel; expert
  ranking is unchanged. At 4,097 and 8,192 groups a synthetic tied close
  selected the first 512, then a replacement selected the final group and
  the first 511. Q8 layer 3 rechecked through 2,060 with cutoff tie and
  discarded suffix over actual embedding projections.
- Q4: 14 mapped-attention cases through a 32,768-row synthetic KV bank.
  Compact and preserved lane orders matched CPU bitwise including gaps
  either side of 16K. Both workers restored VRAM 274,448,384 B and empty
  KFD. These are not 32K whole-model generations.

### X2 low-bit arithmetic controls

30 Dec · X2 private release, `The capital of France is` (five IDs).
On each complete UD-IQ1_M and UD-IQ2_XXS pair, CPU GGML matched the
same-file llama.cpp 1.1.1 Haswell readout and feedback (248,320 finite
logits per step, bitwise). HIP matched CPU Reference on every logit and
committed state word at both frontiers. All four paths independently
selected 11751 then 13. No equality claim between arithmetic profiles.
The Q4 ` 1 ` control still chose `2` on both GGML paths and `1` on both
Reference paths, then space. Host and device charges retired; 274,448,384 B
VRAM and empty KFD after driver retirement. No long or quality claim.

### X2 original HIP continuation

The [vector prefix](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward/checkpoint.rs)
binds the configuration, verified index and bundle, full ID history and
call boundaries. Both new and restored recurrent banks derive value-head
order from that source: grouped on indexed weights, tiled on converted
GGUF. The separate GGML format remains GGUF-only. Private qualification,
not a service snapshot or cross-format import.

30 Dec · X2 private release. The initial isolated release build hit its
160 s cap; the warm link passed. Original BF16 storage, Reference FP32,
4 GiB host and 512 MiB provider / 2 GiB device. HIP computed 16+3
engineering IDs. A fresh process restored the saved state and matched
every committed domain of an uninterrupted 19-token CPU prefill. An
alternate fourth group member was cancelled before publication, leaving
the root and payload unchanged. On retry and feedback all 248,320 logits
and all state matched at 20 and 21 (next IDs 279 and 3481). Host and
provider charges retired, KFD empty and VRAM 274,448,384 B after driver
retirement. The Q4 sparse check below also passed with this import path.
Not independent upstream BF16 parity or a sparse original-weight result.

- [Atomic publication](../../../../crates/zerogravity-artifacts/src/checkpoint.rs):
  complete and sync private staging before checking cancellation and the
  physical fence at rename. Late refusal retained the old file and removed
  staging. On X2 Q4, rejected a prepared suffix, saved five positions,
  advanced to six, then rejected the next export during physical readback
  validation. All previous state restored exactly at five. Provider fenced,
  charges retained through failed shutdown. Fresh original BF16 restart
  again matched through 21. Both processes returned to 274,448,384 B VRAM
  and empty KFD after deferred driver retirement.

### X2 Q4 sparse HIP continuation

30 Dec · [Full trunk](../../../../crates/zerogravity-gpu/src/resident_inference/portable_qualification/window_projection.rs),
UD-Q4_K_XL, isolated release, 4 GiB host, 512 MiB provider / 2 GiB device.

- CPU Reference computed 2,051 native IDs from the engineering prompt,
  saving after 256, seven more chunks of 224, then 227 positions.
  [Private continuation](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward/checkpoint.rs)
  separates vector and GGML arithmetic and binds source, IDs and calls.
  Restored twice into fresh sessions. One retained CPU state; the other
  moved to admitted HIP banks with the same authority. No live-root overlay.
- All domains agreed after import, including the unfinished group of
  three. Cancelled publication after evaluating a different fourth token;
  the root and every committed word were unchanged. Retried with the real
  token. All 248,320 logits and every committed state word matched CPU
  at 2,052 (first sparse selection, next ID 369) and 2,053 (feedback,
  next ID 524). Host and provider charges retired; VRAM returned to
  274,448,384 B after driver retirement, KFD empty.
- Separate HIP trajectory from position zero: each worker restores only
  previously committed HIP state via private host staging into fresh banks.
  The vector checkpoint binds the same native IDs but records different
  call boundaries from the CPU control. No input from the CPU-computed
  prefix until comparison. 21 segments of 96 plus 35 positions (at most
  16 per commit) under separate 160 s deadlines. All state matched at
  2,051. Alternate-token rollback, exact state and logits and both next
  IDs repeated through 2,053. Each worker retired to 274,448,384 B VRAM
  and empty KFD, including deferred driver releases.
- These checks are not 2K public HIP prefill, upstream GGML equality
  or 16K whole-model evidence. The [independent Q8 CPU comparison](#x2-q8-independent-sparse-sessions)
  uses GGML reductions.

### X2 Q8 text composition

- 912 tensors: 335 F32, one F16, 341 BF16 and 235 Q8_0. The PLE table
  is Q8_0 `[128, 160003584]` (21,760,487,424 bytes). The input and
  untied output matrices are Q8_0, 540,344,320 bytes each.
- Authenticated streamed Rust CPU, 2,048 slots, 3 GiB host limit.
  The model, prompt and session reserved 2,716,800,565 bytes before
  evaluation. No retained readout. Source released and reservations
  returned to zero.
- Same [France frame](#framed-natural-stop), four threads, independent
  greedy feedback. Callback-free llama.cpp 1.1.1 Haswell and Rust matched
  all 27 prompt IDs, 119 decisions including stop 248046, all 29,550,080
  finite FP32 logits bitwise and all 534 bytes (118 visible IDs). Paris
  after `</think>`. Rust kept the same source and session across 119
  commits, reaching frontier 145 without feeding back the stop.
- Single diagnostic through stop: Haswell 64.85 s, Rust 385.54 s.
  Setup excluded, intervening logit writes included; different source
  access and uncontrolled page cache. No matched serving or vLLM claim.
  This prompt did not test sparse execution, internal state parity or
  product eligibility.

### X2 Q8 sparse prefill and retry

17 Dec · Same [Q8 pair and original text assets](#x2-q8-snapshots),
[X2 journal](#multi-batch-sparse-continuation) and private-network CPU.
Four threads, 2,304 slots, GGML logical batches of 512, F32 KV and no
flash or repack in callback-free llama.cpp 1.1.1 Haswell. Streamed Rust
used 512 KiB authentication chunks and a 3 GiB host budget.

- Both tokenizers emitted the same first 2,083 IDs. Rust committed four
  512-token batches without readout, then 35 tokens across the 2,052-token
  sparse cutoff. The terminal readout and seven independent greedy
  feedback steps matched Haswell: **1,986,560 FP32 logits bit-identical**
  through frontier 2,090, final selection 460 at the decision cap.
- Cancelling a prepared sparse tail with a changed input preserved the
  2,048-token binding and per-class reservations. The actual tail and
  continuation then matched Haswell. Dropping the first feedback attempt
  preserved its prior frontier; retry reproduced its full readout bitwise.
- Rust held 2,727,826,665 bytes at session admission, not peak memory.
  Source and state owners dropped; host reservations returned to zero.
  An initial probe assertion confused the token budget with the group
  count; corrected only the probe and reused the completed Haswell arm.
  No state-byte, snapshot restore, retained readout, performance or GPU claim.

### X2 Q8 independent sparse sessions

30 Dec · [Same split GGUF and native text](#x2-q8-snapshots). Independent
CPU traversals from empty state. Both tokenizers agreed on the first 2,083
raw IDs of [engineering.md](../../../../tools/serve-workloads/engineering.md).
Four logical 512-ID batches, then 35 and singleton ID 11. No imported
activations. Four threads, 2,304 positions, private network and a 165 s
process limit. Not the [journal history](#x2-q8-sparse-prefill-and-retry).

- Callback-free llama.cpp 1.1.1 (`1579b02`), Haswell only, lazy mmap,
  F32 KV, flash and repacking off. Exported sequence 0 with flags 0;
  verified byte-for-byte reserialization on re-entry at 512 and 1,536.
  The initial driver link needed libllama's own glibc, not the older
  compiler runtime.
- [Rust replay](../../../../crates/zerogravity/src/builtins/text/qwen4/tests.rs):
  release, 512 KiB authentication, 4 GiB host. State-only full batches.
  [Private GGML continuation](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward/checkpoint.rs)
  binds the verified source, config, ordered IDs and call boundaries.
  Trusted local file with checked integrity, not an authenticated exchange
  format. Import only into a fresh, admitted root after validation. Each
  process returned to the 59,615 B Rayon baseline with no pending charge.
- **Bitwise state equality** at 512, 1,024, 1,536, 2,048, 2,083 and
  2,084. Compared both lookup predecessors, dilated PLE history reordered
  by lane, 30 GDN convolution histories and matrices, ten K/V prefixes
  (transpose upstream V), completed QSA keys from each fourth cell and
  ordered FP32 sums of incomplete raw keys. Excluded padding and drafts.
- At 2,083: 38,536,448 active FP32 words, 520 pools plus three raw keys
  per attention layer. At 2,084: 38,547,968 words, 521 pools and zero
  partial sums. Both **248,320-logit** vectors matched bitwise, selecting
  11 then 524. Repeated the tail from 2,048 and restarted from 2,083
  before feedback; both results still exact. Not a comparison of all
  intermediates, other files, HIP, serving eligibility or performance.
- Synthetic replay excluded an abandoned suffix, rejected changed IDs,
  batch boundaries and a damaged trailer, and matched state and next logits.
  Strict lint and all 13 private A1 `scripts/check.sh` phases passed;
  resumed `cpu`, `cpu-product` and `native-protocol` under the process cap.

### X2 Q8 sparse state replay

27 Dec · [Same approved Q8 pair](#x2-q8-snapshots), L5 `b5e3fb10`
operators on X2 CPU. Both tokenizers agreed on the first 2,083 raw IDs
of [engineering.md](../../../../tools/serve-workloads/engineering.md).
Four batches of 512, a 35-token tail crossing the sparse cutoff and
one feedback ID (11). Private networking, 12 threads, 165 s per process.
llama.cpp 1.1.1 Haswell only, F32 KV, 2,304 slots, no flash or repacking.
Saved and resumed the oracle at 2,048, checking the restored prefix IDs.

- Temporary Rust diagnostic: each operator started with empty history.
  Replayed Haswell `hc_mixed` rows entering attention and GDN, not
  Haswell state. PLE used block 0 output and the original token history.
  Streamed split weights with 512 KiB authentication under the 3 GiB arbiter.
  Model and operator charges returned to the 155,050-byte Rayon baseline.
- All 30 GDN matrices matched bitwise at 2,048, 2,083 and 2,084.
  GDN convolution and chronologically reordered PLE delay banks matched
  at 2,048 and 2,083.
- All ten attention layers matched every FP32 K/V append and raw index
  key through 2,084. Matched 520 complete pooled keys per layer plus
  the three-key partial sum at 2,083, then 521 pools and an empty tail.
  Excluded padded pools. All 330 sparse masks over visible positions
  (2,052–2,084) and all 36 tail/feedback attention outputs per layer
  matched.
- This isolates the state updates. It does not compare two independently
  generated session roots, expert routing or whole-model state bytes.
  [Independent free-running logits and retry](#x2-q8-sparse-prefill-and-retry)
  remain a separate result. No product, speed or GPU claim.

### X2 Q8 state-only prefill

- 18 Dec · Same approved Q8 pair, four CPU threads and 3 GiB admission.
  Two 512-ID prefill chunks from the engineering corpus, followed by 31
  identical IDs. All **248,320 logits matched bitwise** at frontier 1,055
  against regular readout on both chunks; session and model charges released.
- No last-layer attention queries, score selection, FFN or head readout
  for state-only chunks. Normalized rotary keys, values, QSA key groups and
  earlier state still commit. The separate sparse mask test skipped scoring
  while completing a group and resumed with the original masks and score bits.
- Prefix times: 473.0 s with forced intermediate readouts, 464.1 s without.
  One pair; not a comparison with previous production prefill or vLLM.
  The physical build preceded the invalid-scale refusal; the approved scale
  uses unchanged arithmetic. All 13 isolated workspace phases passed on
  the final source. No internal state-byte equivalence or public route claim.

### X2 Q8 private SDK

- X2, 3 GiB host, 2,048 slots, streamed readout. Temporary Q8 variant
  of the [Q4 lifecycle check](#private-sdk-task-lifecycle), same input.
  [Preflight](SPLIT_GGUF_WINDOWS_2026-12-14.md#extent-manifest-preflight) refused 256 KiB chunks
  before reading weights. Retried at 512 KiB in the same runtime.
- Loaded: 2,472,267,036 bytes reserved. A 512 MiB hold left 211,945,705
  bytes for a 220,145,800-byte state request: 503, EOF and zero commits.
  After release, active cancellation returned 499. Raw retry streamed
  ` Paris. The` (11751, 13, 561).
- Native frame: 27 prompt IDs, none cached, 118 visible, 534 bytes;
  streamed, decoded and terminal text agreed, with Paris after `</think>`.
  Natural stop, 119 roots, 145 consumed IDs. Shutdown drained the final
  admitted request; receipt drop restored the 59,615-byte baseline.
- Reused the independent replay above. This SDK check used streaming, not
  retained output weights. No general chat or public registration.

### Native Q8 conversation

- [Native segmentation](../../../../crates/zerogravity-model-qwen35/src/qwen4/tokenize/prompt.rs)
  follows the [published encoding contract][encoding] for high-effort text
  histories ending in a user turn. Developer messages use system framing;
  prior assistant text is trimmed and follows an empty think block. User
  data never introduces protocol IDs. Count and execution use the same
  segments and reserve by rendered byte extent and ID capacity before encode.
- 18 Dec · `scheduled_native_conversation`, release on X2 under private
  networking: same [approved Q8 pair](#x2-q8-snapshots), streamed CPU,
  four Rayon threads, 3 GiB and two 2,048-slot sessions. The default
  one-active limit refused the test configuration; retry set two only
  on the test runtime. SDK count and all 57 prompt IDs matched same-file
  `llama-tokenize` 1.1.1. Stream and terminal matched `llama-completion`'s
  119 visible bytes through a natural stop (28 visible IDs). No new
  full-logit or timing comparison.
- Unsupported trailing assistant input committed no roots. A raw request
  overlapped the chat, returned its own expected text, and peak active
  reached two. Shutdown released the source and receipt drop restored the
  host reservation baseline. Short occupied prefixes only; no broad fit or
  quality claim. No vLLM match for this GGUF route.
- No tools, media, typed reasoning history, response parsing or product grant.
  The private SDK streams the original text, including the reasoning boundary.

### Concurrent 2K Q8 conversations

- `concurrent_populated_conversations`, X2 release CPU under private
  networking: same approved streamed Q8 source, four Rayon threads,
  one 3 GiB runtime, two independent 2,304-slot histories. Prompts use
  separate excerpts from the tracked engineering workload. Same-file
  `llama-tokenize` 1.1.1 independently counted 2,079 and 2,051 IDs.
- With both requests live after their first committed IDs, 4,130 model
  tokens and 2,987,459,222 of 3,221,225,472 host bytes were recorded (not
  peak). Time to first token excluding model load: 2,018.5 s and 2,024.5 s.
  Both stopped naturally with the expected answers, `StateRoot` and
  `TaskCoordinator`. Each stream had exactly one native close (248069):
  40 of 54 and 32 of 79 completion IDs through the close. Streams matched
  terminals, no cache hits, reservations restored to baseline at shutdown.
- The first run was interrupted before a terminal; the same release
  binary passed on retry. All 13 isolated workspace phases passed on L5.
  This is one concurrent fit/answer check, not peak usage, interactive
  readiness or broad quality.

**llama.cpp C2 counterpart · 19 Dec.** X2 CPU, same split Q8 files, two
original rendered prompts (2,079/2,051 IDs), four inference threads,
two 2,304-slot sessions, 128-decision cap and no prefix hits. llama.cpp
1.1.1 used Zen4 + BLAS, 512-token batches, F32 KV, no flash/repack,
mmap and lazy lookup. Both requests were submitted together over a
private Unix socket; the server scheduled them differently from Rust.
Load excluded in both arms.

| Prompt IDs | Rust first token | llama.cpp first token | llama.cpp through stop |
| ---: | ---: | ---: | ---: |
| 2,079 | 2,018.5 s | 148.383 s | 484.015 s |
| 2,051 | 2,024.5 s | 227.482 s | 605.744 s |

Both llama.cpp lanes answered correctly and stopped after 55/95
decisions. The worker exited cleanly. mmap reached the 8 GiB cgroup
cap with no OOM or swap; Rust's 3 GiB runtime ledger was a different
constraint. One TTFT comparison, not equal-memory speed, identical
arithmetic, or vLLM parity.

**Bounded ZeroGravity profile · 19 Dec.** Same Rust C2 test on X2 before
float SIMD tiling. Stopped at 175.9 s: 40.1 s loading, ~135 s in
prefill, no first token. In ~118K request-phase user-cycle samples,
`avx2::float_dot` was 89.6%, SHA-256 6.1%, and packed Q8 kernels ~2.3%.
The process used 382.0 user + 9.6 system CPU seconds and read 73.1 GB
logically, 21.9 GB from storage. These are not wall-time shares. The
wrapper errored after the expected timeout and capture; no worker remained.

The mixed Q8 source has 341 BF16 and 335 F32 tensors. `PackedBatch`
uses multi-input kernels for packed Q8, but float `Matrix` selects only
the reduction order: it still calls one dot per prompt row per weight
row. Prioritize a shared SIMD multi-input float projection preserving
GGML reduction semantics. This bounded profile does not apportion the
full TTFT gap across kernels, scheduling, and memory policy.

**Float SIMD follow-up · 19 Dec.** On X2, the same 64 engineering IDs,
streamed Q8 source, four Rayon threads and 3 GiB runtime ledger took
44.10 → 23.12 s for prompt ingestion and terminal readout (1.91×).
Both arms committed frontier 64, released host reservations and matched
all 248,320 FP32 logits bit for bit. Including load, they finished in
87.0/64.2 s under a 165 s deadline per run. No llama.cpp parity claim.

**C2 after float SIMD · 19 Dec.** On X2, `12b37869` with the same
2,079/2,051 IDs, four Rayon threads and 3 GiB runtime ledger stopped at
171.4 s: 39.6 s loading and 131.7 s from submission to cutoff. One
512-token chunk committed between 100 and 110 s; both requests were active,
but native steps ran one at a time. The second chunk was still in flight;
no first token. Worker retired at the expected cutoff with no swap.

Of ~302K request-phase user-cycle samples (zero lost), SHA-256 extent
verification was the largest single hotspot (38.8%), followed by float
SIMD (31.9%) and packed Q8 dots (16.0%). The same ranking held before
any chunk committed. Over 130.6 s of process counters: 180.0 GB logical
reads, 58.6 GB storage reads, 166.5 user + 26.6 system CPU seconds.
These are not wall-time shares or a matched completed TTFT run.

**Wider expert dispatch · 19 Dec.** Size the FFN projection overlap
from live expert planes, not the largest trunk plane. The same 20 MiB
scratch lease and 32-row physical projections allow 283 instead of 160
routed rows per span: two spans instead of four for 512 tokens. Each span
shares authenticated expert windows across more rows; no source check,
logical reduction, or rank-order change.

Matched X2 Q8 A/B, one 512-ID engineering prefix, four Rayon threads,
3 GiB runtime ledger. Prefill plus final readout: 110.59 → 89.65 s (19%
less); logical reads 144.3 → 116.6 GB, storage reads 54.8 → 38.4 GB.
All 248,320 logits matched bitwise; both committed frontier 512 and
released reservations. Including source load, the runs took 154.2/131.9 s.
This is one prompt chunk, not concurrent TTFT parity. Further reuse
across physical activation tiles and requests remains open.

**Early ranked-row retirement · 19 Dec.** Keep expert order for weight
reuse, but consume each output as soon as its earlier ranks have arrived.
Count the peak number of deferred rows before projection; split if the
whole group cannot fit the unchanged scratch lease. The physical tile,
logical expert counts, FP32 addition order and source checks stay fixed.

Matched X2 Q8 512-ID prefix, four threads, 3 GiB runtime ledger. Against
`7e7114a8`, prefill plus readout took 88.22 → 83.74/84.46 s (4.3–5.1%
less). Logical reads fell 116.6 → 107.7 GB in both runs; storage reads
rose from 32.3 to 35.2/36.7 GB. Cgroup peaks varied (5.7/7.0/11 GiB;
12 GiB limit, no swap); the runtime ledger returned to baseline. All
three committed frontier 512 with 248,320 bit-identical logits and
finished in 125–130 s including load. CPU and Qwen4 regressions covered
workspace refusal before projection, physical tails, cancellation and
retry. No concurrent 2K TTFT or llama.cpp parity result.

### Private answer-only Q8

- `scheduled_answer_only_conversation`, X2 isolated release CPU: reused
  the approved [native conversation](#native-q8-conversation), streamed
  Q8 and 3 GiB. The stream and terminal both yielded exactly `Paris.`
  instead of the full 119-byte diagnostic. The same 57 prompt IDs and
  28 completion IDs reached natural stop. The concurrent raw request
  stayed unchanged and shutdown released reservations to baseline.
- The shared presenter tests exercise exact control ID selection (not
  its spelling), UTF-8, backpressure and fail-closed output. Completion
  count includes hidden IDs; reasoning usage is not yet carried on the
  wire. No stored replay, public route or new comparator measurement.
- All 13 isolated workspace phases passed on L5: 11 before interruption,
  then `portable-release` and `tooling` resumed on unchanged implementation.

### Reasoning usage and replay

- Same [private Q8 conversation](#private-answer-only-q8) on X2: `Paris.`
  only, 57 prompt IDs, 28 completion IDs including 26 reasoning IDs
  through the close; natural stop. The raw control stayed unchanged and
  reservations returned to baseline.
- Existing engine and serving tests cover capped empty output, invalid
  counts, answer-only terminal data, and exact stored Responses replay.
  Native wire treats omitted reasoning as zero. HTTP replay used the
  transport fixture, not a public Qwen4 registration. All 13 isolated
  workspace phases passed on L5.

### X2 Q8 retained readout

17 Dec · Baseline before [compact retention](#x2-q8-compact-retained-readout).
Same Q8 pair and 27-ID France frame, isolated X2 CPU, four threads,
512 KiB authentication chunks, one 256-slot GGML session.

- At 3 GiB, streaming reached stop, and a 2,048-slot state preflight passed.
  Retaining the output added 608,250,536 reserved bytes. With 140,802,651
  bytes available, state admission refused both 2,048 and 256 slots
  (220,145,800 and 143,304,840 bytes required). Zero reservations after drop.
- Retained-only retry at a 3.25 GiB diagnostic ceiling reserved
  3,242,852,061 bytes at session admission, not peak memory. The streamed
  result was not rerun. All **119 decisions, 29,550,080 FP32 logits and
  534 output bytes** matched bit-for-bit through stop 248046, frontier 145.
  Source and session ownership released; host reservations returned to zero.
- Logical feedback reads (`rchar`) fell from 690.42 to 626.57 GB (9.2%)
  in one serial pair. Page cache was uncontrolled; no SSD, latency or
  serving claim. Streaming remains the default; no new Haswell comparison.

### X2 Q8 compact retained readout

17 Dec · Same X2 checkpoint, frame, CPU settings and 256-slot session.
The shared projection retains exact packed weights and companion scales
under immutable-weight leases. Preparation reuses bounded verification
staging and copies only the authenticated subranges. Retained projections
still check the original descriptors and visit the same tiles without copies.

- **3 GiB**: admitted the session and generated through stop. Retention
  reserved 540,392,936 bytes (540,344,320 packed payload), down from
  608,250,536. Session admission: 3,174,994,461 bytes, 46,231,011 bytes
  free, not peak memory. The previous path refused this context at 3 GiB.
- Callback-free llama.cpp 1.1.1 Haswell matched 27 prompt IDs and all
  **119 decisions, 29,550,080 FP32 logits and 534 output bytes** through
  stop 248046. Rust released the source and returned reservations to zero.
- Scaled readout regression checks exact immutable charge, no retained
  transfer staging, companion mutation, retry and release. Strict Clippy
  and all 13 private-network workspace phases passed (GPU compile-only).
  Streaming stays default. No larger fit, timing or physical-device claim.

### X2 Q4 text composition

- `NativeTokenizer::from_snapshots` authenticated all 36,239,364,384
  weight bytes and bound 912 tensors (911 + 1). F32 335, F16 1, BF16 24,
  Q8_0 412, Q4_K 48, Q5_K 65, Q6_K 25, IQ4_NL 2; no external scales.
  Part 2 holds only `per_layer_token_embd.weight`: **IQ4_NL**, not
  Q4_0. GGUF axes [128, 160003584], offset 0 in the data section.
- Raw `The capital of France is` → 760 6511 314 9338 369. Exact native
  word ranks, round-trip bytes and no BOS. 3 GiB host limit, default
  4 MiB authenticated chunks and 8 MiB window cache. With the 2,048-slot
  session bound, the arbiter reported 2,716,789,653 bytes reserved;
  this includes the tokenizer and is not peak RSS.
- Dropped the input leases. Discarded the first complete proposal:
  frontier unchanged and all 248,320 FP32 logits bitwise equal on
  retry. Committed, then decoded two feedback steps. A fresh
  `greedy_text` stream (`Prefill::Ggml`) reproduced 11751 13 561 →
  ` Paris. The` (length). Host reservation returned to zero. Measured
  max RSS 197,228 KiB for the Rust process, not system page-cache
  usage, throughput or a long-context fit result.
- **Original failure.** Unmodified llama.cpp 1.1.1 Haswell CPU,
  four threads, mmap, lazy lookup, no repack or flash, F32 KV, context
  2,048, batch/ubatch 512. One five-ID batch then independent greedy
  feedback, final row only. Reference ran separately (13,385,004 KiB
  max RSS including mapped pages). All prompt and three generated IDs
  matched, but only **1 of 744,960** finite FP32 words was bit-identical.
  Max absolute gaps 1.348974, 0.705189 and 0.822009. First readout,
  logit 135885: −0.3747053 vs +0.9742689. Winning ID 11751: 17.31984 vs
  17.37612. Matching greedy IDs alone missed two arithmetic errors.

#### Corrected short CPU traces

15 Dec · same snapshots, Haswell library and CPU settings. Compared
GGML eval callbacks with a temporary L5-built diagnostic on X2;
checked the final logits again with uninstrumented Rust release
libraries and GGML callbacks disabled.

- Embeddings, PLE lookup and block 0 matched. Block 1 PLE query
  normalization matched, but 28,681/40,960 key × query products and
  4/20 gates differed. The first different expert appeared in block 2.
  [BF16 dense dispatch](#ggml-projection-corrections) restored all 40
  prompt layer outputs, 1,568 ranked routes and the first two readouts.
  The third still differed by up to 1.166033.
- Extended raw prompt: `The capital of France is Paris. The capital of Italy is Rome. The capital of Japan is` (19 IDs).
  PLE gates, gated values and normalized convolution inputs matched.
  At token seven the third nonzero tap entered the dilated window.
  GGML uses im2col + one-output F16 × F32 matmul, **not** the GDN
  convolution. Summing the same rounded products in FP32 differed at
  19,083/155,648 pre-SiLU values; the FP64 tail sum matched all.
  [Select the wide sum](../../../../crates/zerogravity-model-qwen35/src/qwen4/residual/ple.rs)
  only for F16 taps in GGML mode. Preserve GDN and reference order.
- **After both fixes:** two independent three-decision continuations,
  11751 13 561 (` Paris. The`) and 25358 13 561 (` Tokyo. The`).
  Both native prompts, all six greedy IDs and **1,489,920/1,489,920**
  finite FP32 logits matched bitwise. Discard/retry preserved the frontier
  and first logits for each; fresh byte streams matched and host charges
  returned to zero (201,536 KiB peak Rust RSS for both cases together).
- **State (19 + 1 + 1).** Separate instrumented replay preserved the
  same logits. Matched all 40 layer outputs and 6,576 ranked expert IDs,
  all 30 GDN matrices at each evaluation (47,185,920 FP32 words), GDN
  and PLE input histories at frontiers 0/19/20, PLE lookups and activated
  convolutions. Reordered the three delay banks chronologically for
  comparison. All ten attention layers matched K/V appends (107,520
  words each), raw index keys and five completed pools per layer.
  Excluded GGML's incomplete padded pool, not a selected group.
- Isolated source phase and strict owner Clippy passed. Release library
  tests: 143 CPU + 237 model passed, 13 ignored (external fixtures).
  Neither prompt crosses the 2,052-position sparse cutoff.

#### Multi-batch sparse continuation

15 Dec · X2 CPU, same Q4 pair and native ranks. Four threads, F32 KV,
no flash or repack, 2,304 slots, 3 GiB Rust host budget. First 2,051
IDs of a raw shipping journal, split 512 × 4 + 3. Read the last row of
each batch, then feed back 15 independently selected IDs for 16 greedy
decisions through 2,066. Both Haswell runs (with and without evaluation
callbacks) produced identical logits at all 20 readouts.

- **Initial failure.** All prompt and greedy IDs matched but only
  the first three full vocabularies were exact. Maximum absolute logit
  error 1.162784. Of 150 sparse queries, 56 had different scores and
  two different masks (2,059, layer 39; 2,066, layer 35). The first
  divergence preceded sparse selection.
- **Expert ordering.** Fourth batch, zero-based row 425 (position
  1,961), layer 10: experts 174 and 175 had identical router logits
  (`c090d768`) and probabilities (`3c06886e`). Haswell placed 175
  before 174 at ranks four and five. Ordering by ID changed three
  sampled residual words in that layer. The first change of expert
  membership was at layer 28, position 2,036.
- `llama-graph.cpp` ranks the full softmax with `ggml_argsort_top_k`,
  not the indexer's `ggml_top_k`. GGML CPU uses score-only `std::sort`.
  [Shared Rust ranking](../../../../crates/zerogravity-cpu/src/ops/experts.rs)
  follows the Haswell build's libstdc++ 16 partition order for GGML
  batches, including equal scores inside the selected prefix. Reference
  routing and QSA keep their lower-index tiebreak. Direct GGML controls:
  a tied cutoff and an all-equal 256-way row. No general cross-library
  tie-order guarantee.
- **Corrected replay.** Same schedule, instrumented Rust release on
  X2 with 256 KiB instead of 4 MiB authenticated chunks. Layer 10's
  fourth batch matched all 131,072 router logits and 131,072 softmax
  probabilities, including the tie. Across all readouts: **644,752**
  ranked IDs and **2,579,008** sampled residual words (eight channels
  per stream, final layer cropped) matched. All **4,966,400** finite
  FP32 logits were bit-identical to both Haswell runs. All 16 greedy
  decisions matched. No full long-context state or speed claim.
- **Selection.** At 2,051 visible tokens every indexer retained 512
  complete groups and three tail positions. At 2,052, layers 3, 7,
  …, 39 excluded groups 117, 123, 105, 6, 6, 7, 57, 28, 129, 132
  respectively (zero-based). All 77,160 sparse scores and 329,360
  visible mask cells across 2,051–2,066 matched, including incomplete
  tails. No cutoff ties; smallest gap 0.00025487. This is sparse
  **decode**, not a fresh multi-row sparse prompt.
- Both Rust sessions reserved 2,727,816,001 bytes at binding and
  released to zero. Corrected peak RSS 296,024 KiB, excluding system
  page cache. Strict owner Clippy, three focused CPU and eleven
  Qwen4 release tests passed. All 13 private-network workspace phases
  passed after the correction. No physical GPU execution.

**Fresh sparse prefill.** Same journal and X2 CPU settings, first
2,083 IDs (512 × 4 + 35). The final batch crossed the cutoff with 32
sparse queries per attention layer, spanning two physical tiles. Native
prompt IDs matched llama.cpp. Uninstrumented Rust release and callback-free
Haswell matched all **1,986,560** finite FP32 logits at the last prompt
row and seven independent feedback steps through 2,090. Both selected
`25 bicycles to Zurich. The return` (eight IDs). Rust released the source
and returned host reservations to zero. No intermediate mask or state
comparison on this run.

#### Framed release stream

- X2, same pair, 256 KiB authenticated chunks, uninstrumented release
  before and after the expert tie correction. `begin_greedy_text` with the high-effort
  single-user frame (21 journal entries and a question). All 542 prompt
  IDs matched independent tokenization of the explicit frame. Refused
  early readout and exhausted host admission left the initial root
  intact; retry committed 512. Cancelling the first readout preserved
  that root. The remaining 30 IDs and feedback matched Haswell on
  760 3296 25 2500 and all 17 streamed bytes, then length. Reserved
  2,647,898,412 bytes at start; zero after drop. Not a complete answer,
  logit comparison or general chat qualification.

## Source and lookup controls

- [Qwen4 adapter](../../../../crates/zerogravity-model-qwen35/src/qwen4/mod.rs):
  match an independently digested original config to typed primary
  `qwen4exp` metadata, trunk and optional draft roles. Check native
  axes, separate vs merged projections, one-based → zero-based PLE,
  U64 hash triples and contiguous head spans against the padded table.
  No Qwen3.5 alias or product grant. See [scaled lookup](#scaled-lookup)
  and [native text](#native-token-protocol) for separate controls.
- [Integer control](../../../../crates/zerogravity-model-qwen35/src/qwen4/lookup.rs):
  all 256 Transformers 5.20.2 diagnostic indices matched at all 17
  splits, including current, preceding and repeated EOS and 248046.
  Seed 1234 is test provenance only. Reject rounded multipliers.
- [Synthetic three-block family](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests.rs):
  640 Q4_0 values matched in token/head order over ten tokens and nine
  internal splits. [Gather](../../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/gather.rs)
  groups by authenticated chunk and decodes repeated rows once.
  Cancellation, invalid tokens and discarded branches preserve the input
  history. Reopening the same snapshot does not transfer history.
  Output retains the source reservation; final drop releases it.
- A malformed negative control enlarged a projection into its neighbour
  and failed directory validation. Shrinking it instead reached the
  intended model shape refusal. Wrong digest, layer, integer type,
  product overflow, overlap and padding also refused.
- Private focused checks: three Qwen4 tests, 114 artifact library,
  bridge and window tests, strict Clippy and formatting passed.
  The earlier 13-phase gate covers split windows only. Defer the
  assembled gate and measurements. No real Qwen4 weights or timings.

## Scaled lookup

15 Dec 2026 · synthetic split GGUF, CPU only.

- llama.cpp 1.1.1 `conversion/qwen4exp.py` preserves FP8 PLE bytes and
  emits a shared F32 `[1]`; conversion to float folds the scale instead.
  `src/models/qwen4exp.cpp`: lazy `per_layer_token_embd.weight`,
  optional `per_layer_token_embd.scale`, `ggml_get_rows` → `ggml_scale`
  → reshape. F8_E4M3 requires the companion. No dense dot or input scale.
- `TextSource::open` declares this lookup separately to the
  [split reader](../../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/gguf.rs).
  After directory closure, read the finite scalar once through the
  admitted verified extent on its actual shard. A sealed `VerifiedLookup`
  retains that issuer. Neither operand can issue a bare matrix or
  parameter. Ordinary opens reject all external scales.
- Same 20 row IDs as the unscaled control, including repeats. Scalar on
  the primary, table on the second member. Independent Haswell GGML
  graphs and Rust each matched the same exact F32 expressions:
  Q4_0 `(level × 0.75) × 0.7` and F8_E4M3 `(2 × level) × 0.5`,
  640/640 words each. Folding the Q4_0 multiplier changed 224/640
  words (a first 0.713 probe did not distinguish the orders).
- Scaled FP8 reproduced all 272 unscaled Q4_0 synthetic logit words
  bitwise. Reused [traversal](#transactional-text-traversal) controls:
  whole vs state-only split vs singles, cancellation, drop, retry,
  admission failure and release. A selected FP8 NaN and finite-scale
  overflow left roots unchanged; another row succeeded after the NaN.
- Lookup-only opening refused missing, orphan, wrong shape/type,
  nonfinite, input, output and expert scales. Foreign history and table
  handles refused. Gathered values retain their reservation after model
  drop; final release to zero.
- Private focused run after fixing test closure lifetimes: 115 artifact
  tests, six Qwen4 CPU/text and three binding-only tests passed; strict
  Clippy passed. No NVFP4 lookup, device or real checkpoint claim.

## Split dense projections

15 Dec 2026 · two synthetic shards, CPU only.

- llama.cpp 1.1.1 `src/models/qwen4exp.cpp` uses `build_lora_mm`
  for the untied readout and trunk projections. `llama-graph.cpp`
  passes the output companion to `ggml_mul_mat_ext`. The PLE lookup
  and convolution are not these dots. Reuse the [CPU arithmetic
  controls](CPU_GGML_EXTERNAL_SCALES_2026-12-14.md), not a new profile.
- [Paired windows](../../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/projection.rs):
  verify finite F32 scalar or per-output-row factors in bounded reads
  after directory closure. Require a pair for F8_E4M3 and NVFP4.
  Reauthenticate both operands through the same issuer, each at its
  actual shard offset. Validate scale-required codes on accessed tiles.
  `project_rows` multiplies once after the complete dot. No expanded
  weights or resident copy of the scale vector.
- [Role closure](../../../../crates/zerogravity-model-qwen35/src/qwen4/tensors.rs):
  count companions only on actual rank-two trunk and readout dots.
  Reject scaled token embeddings, norms, convolution, squeezed gates,
  drafts, input scales and unused roles. Ordinary and lookup-only opens
  still refuse dense scales. Routed planes require the separate grant below.
  No Qwen3.5 change.
- [Split control](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests/scales.rs):
  with the window cache off, scaled FP8 PLE, FP8 merged QKV/Z and
  untied output plus scaled Q8_0 indexer K matched **272/272** unscaled
  logit words exactly. Reused the corrected sigmoid control and whole,
  split, cancelled and single-step replay. The 96-row projection used
  tiles of 64 and 32 with period-three factors. Separate NVFP4 × Q8_0
  readout dot: all 16 rows matched the Haswell expression times their
  signed factors, including zero. Not an NVFP4 checkpoint run.
- Missing and invalid pairs, bare access, wrong issuer, cancellation,
  out-of-bounds rows and a one-byte staging shortfall refused. Invalid FP8/NVFP4
  codes or finite-factor overflow did not publish a root. A held slice
  kept both planes live after model drop; final host charge zero.
- First run hit the 8 MiB fixture disk cap. Reused the same large primary
  for malformed cases by varying only the small companion shard. No
  limit change. Private checks: 115 artifact, one CPU scaled-dot, nine
  Qwen4 CPU/text and three binding-only tests, strict Clippy and targeted
  rustfmt passed. No genuine weights, GPU or product grant.

## Routed expert scales

15 Dec 2026 · CPU only, synthetic split GGUF.

- llama.cpp 1.1.1: `build_lora_mm_id` passes the weight companion to
  `ggml_mul_mat_id_ext`. After reduction, GGML CPU
  `ggml_compute_forward_mul_mat_id_scale` loads the original expert ID
  from the route. For weight `[input,rows,experts]` use finite F32
  `[1]`, `[experts]` or `[rows,experts]` at index `0`, `id` or
  `id * rows + row`. Only trailing singleton axes are inert.
- [Split opening](../../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/gguf.rs):
  `open_with_gguf_experts` adds routed pairs to the dense grant.
  Ordinary, lookup-only, dense-only and direct single-file readers
  do not admit routed scales. No bare expert, input scale or folded transform.
- [VerifiedExperts](../../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/projection.rs):
  one stack per weight. The sealed selected plane fixes the factor
  offset too. Reuse the paired tile reader and post-dot multiply.
  [Qwen4](../../../../crates/zerogravity-model-qwen35/src/qwen4/residual/experts.rs)
  scales merged or separate gate/up before SwiGLU and down before ranked
  accumulation. No table expansion, per-expert catalog or router change.
- Two-thread Haswell GGML F32 graph and [Rust split controls](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests/scales.rs):
  `[64,32,4]`, routes `[3,1] [2,0] [1,3]`, inputs 1.713, −2.25,
  0.625 on channel 0. Both matched **192/192 words per layout** against
  the same expressions, including signed zero. First oracle incorrectly
  propagated negative input signs through empty dots (132/192 bit matches,
  all numerically equal). Use positive zero before multiplying those rows.
  Substituting rank changed ten values per non-scalar layout; restarting
  the row index at the second tile changed six. Expert 3 rows 15..18
  read factors 111..114 in the two-axis case.
- Added scaled FP8 merged and separate pairs, down and scaled Q8_0
  merged experts to the dense + PLE traversal. **272/272** logit words
  identical to unscaled replay. Wrong shapes, missing pairs, nonfinite
  factors, overflow, foreign issuer and invalid IDs refused. Invalid FP8
  in selected expert 3 left root and host charge unchanged. Same session
  retried with IDs 0 and 1. Held slices survived model drop; final charge zero.
- Private focused checks: 115 artifact, one CPU scaled-dot, ten Qwen4
  CPU/text and three binding-only tests passed. Rechecked all ten CPU/text
  tests after strengthening refusal and retry. Strict Clippy and targeted
  rustfmt passed. No actual checkpoint or GPU claim.

## Causal indexer

- [Qwen4 QSA](../../../../crates/zerogravity-model-qwen35/src/qwen4/indexer.rs)
  binds separate GGUF Q/K projections and shifted norm coefficients
  from the same full-attention trunk layer. One contiguous unpadded
  text sequence. Average raw K in position order; RMS and rotate at
  group start. Normalize each Q head and rotate at the current position.
  Below the first sparse query only K needs projecting.
- The returned mask lists ascending KV positions, not score order.
  Every query can revisit any complete group. Always append the visible
  incomplete group. The private layer reserves pooled keys, partial
  sums, norms, score/rank buffers and projection scratch before use.
  Abandoning an attempt keeps the prior frontier and sum. This is
  not a model-wide commit or a paged KV implementation.
- [Projected control](../../../../crates/zerogravity-model-qwen35/src/qwen4/indexer/tests.rs):
  four 128-wide heads, one key head, partial rotary width 64.
  Installed Transformers 5.20.2 CPU eager indexer with identity QK
  projection, F32 rows, cached prefix, boolean and additive causal
  masks. All patterned masks matched from 2,047 through 2,060 visible
  tokens. At 2,051 keep all 512 groups + 3 tail tokens. At 2,052
  drop only positions 1,784–1,787; at 2,053 drop 416–419 instead.
- llama.cpp 1.1.1 GGML Haswell graphs: pooled means, RMS, IMRoPE,
  lightning indexer and top-k. A separate multiply/add differed by
  one ULP at 2,053. Haswell uses `vfmadd231ss` after ReLU per head.
  Matching that schedule gave **4,623/4,623 exact F32 scores** over the
  nine sparse queries, and identical patterned membership.
- **Ties differ upstream.** With all-zero Q at 2,052, GGML omitted
  the group starting at 2,048; PyTorch 2.14 CPU omitted 684. Keep
  earlier indices on equal scores and expose `cutoff_tied()`. This
  matched GGML on the nine all-tied controls, not a general tie or
  model parity claim. vLLM 0.33 AMD `ops/qsa.py` pools across a raw-key
  ring and divides after summing rectified dots; not the GGML schedule.
- Synthetic split binding: F32 Q and packed Q8_0 K, private partial
  and completed groups, cancellation, poisoned and dropped branches,
  replay and capacity refusal. No published weights, main attention
  output, general masks, GPU execution or performance result.
- Private CPU and Qwen library tests: 341 passed, 13 ignored. Four
  Qwen4 tests reran after strengthening the partial-sum regression.
  Strict Clippy and formatting passed.

## Residual streams and experts

- [CPU stack](../../../../crates/zerogravity-model-qwen35/src/qwen4/residual.rs)
  repeats each token embedding over streams. Per-stream RMS uses the
  converted gamma directly. Scale both low-rank down and injection by
  1 / stream count before activation. Mean the sigmoid-gated normalized
  streams; inject the block output with twice the sigmoid per stream.
  The final head mixes without injection. This follows llama.cpp 1.1.1
  `qwen4exp.cpp`, not an ordinary final RMS.
- [PLE](../../../../crates/zerogravity-model-qwen35/src/qwen4/residual/ple.rs):
  before the configured layer, use rounded products and a double sum,
  signed square root with a 1e-6 magnitude floor (zero stays zero), then
  sigmoid. Three independent lanes of the shared four-tap convolution
  retain normalized gated values at lags 9, 6 and 3. Only the hash
  resets after EOS. The private chunk advances both histories or neither.
- [MoE](../../../../crates/zerogravity-model-qwen35/src/qwen4/residual/experts.rs):
  the original config omits `norm_topk_prob`; Transformers defaults
  true. Require softmax, unit scale and normalized routing. GGML
  `build_moe_ffn` ranks full probabilities, divides by the selected
  sum clamped at 2⁻¹⁴, then accumulates weighted down outputs in rank
  order. [GGML tie order](#multi-batch-sparse-continuation) differs
  from the lower-ID reference. Add the separately sigmoid-gated shared
  output last. GGML Haswell `argsort_top_k` graph: 8/8 ranked IDs
  and normalized F32 weights exact at 256 experts, no cutoff tie.
- [Synthetic control](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests/streams.rs):
  three blocks, two streams, hidden width 64, top two of four, shared
  gate vector and matrix, merged and separate siblings. Two-part GGUF,
  Q4_0 lookup, F32 operands and final block Q8_0 routed gate/up.
  Installed Transformers 5.20.2 CPU F32 `GatedResidual`, `PLELayer` and
  `SparseMoeBlock` with the same synthetic table values and software
  Q8_0 activation rounding on that projection. Attention/GDN replaced
  by x / 8 on both sides. Thirteen tokens including repeated EOS:
  26 active final channels within the preselected 1e-5 absolute bound
  for this comparison only; 806 other values zero. The earlier all-F32
  projection control also passed. No relaxation of source-bit checks.
- Five tokens then eight single steps matched all 832 uninterrupted
  F32 words. Invalid ID, incomplete proposal, missing block output and
  cancelled commit left the accepted prefix intact. Reservations returned
  to baseline and final release to zero. Reject disabled normalization
  or non-unit router scale. Reads use authenticated row tiles and only
  selected expert planes, not a decoded model cache. Authenticated
  staging can include adjacent bytes.
- Private checks: 424 passed, 13 ignored across artifacts, cache bridge,
  CPU and Qwen libraries; three binding-only Qwen4 tests also passed.
  Five Qwen4 tests reran after removing a head copy and checking replay
  bits. Strict Clippy and formatting passed. No model-wide publication,
  original weight, GPU or performance claim.

## Transactional text traversal

- [TextSource::session](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward.rs)
  uses the verified host owner for private layer banks, capacity-bounded
  KV, scratch, gather buffers and untied readout. No implied admission
  for the declared context. One contiguous unpadded text sequence.
  FFN, attention and readout use authenticated matrix rows, not expanded
  weights. No draft, GPU, paged KV, checkpoint or serving grant.
- [GDN](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward/gdn.rs):
  llama.cpp 1.1.1 `models/qwen4exp.cpp` concatenates QKV then Z and
  beta then alpha when merged. `conversion/qwen.py` tiles V heads and
  output columns, so V head h uses K head h modulo K count, not HF's
  grouped repeat. Four-tap causal history, SiLU, source two-stage L2,
  converted negative A and GGML Log1p softplus, value-major FMA update,
  post-dot scale and RMS followed by **sigmoid(Z)**. No Qwen3.5
  arithmetic or compatibility change.
- [Attention](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward/attention.rs):
  index the same mixed input as Q/K/V. Split Q and gate **per head**,
  normalize Q/K, rotate at absolute positions. Use chronological selected
  KV (including any visible tail) with ordered QK, softmax and PV,
  then sigmoid gate and output projection. Retain unselected history.
- Only successful rows advance the private stack. Before publication
  validate the complete residual proposal, each QSA and KV frontier,
  cancellation and the session root. After that only infallible state
  switches and one root commit. Dropped proposals cannot expose their
  KV suffix, pooled keys, convolution, recurrence or ID history.
- [Synthetic control](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests/traversal.rs):
  two GDN blocks (merged and separate, 2 K / 4 V), one indexed GQA
  block (2 Q / 1 KV), Q4_0 PLE and a Q8_0 routed pair. No substitute
  blocks. CPU PyTorch eager equations, software Q8_0 rounding for
  index keys and routed projections, earlier-group ties. Both streams
  contribute to the low-rank mix.
- One 17-token transaction, 7 state-only + 10 after dropped and
  cancelled divergent attempts, and 17 single steps: identical final
  logit bits. Checked empty/invalid IDs, context exhaustion, independent
  sessions, refused host admission and reservations back to baseline,
  then zero. The original traversal checks (231 Qwen library passes,
  one local-model test ignored, three binding-only passes) predate
  the output gate correction below.

### GDN output gate correction

- 15 Dec: Rust and the first eager control both used SiLU for Z. The bound
  `output_gate_type` is sigmoid; the GDN convolution keeps
  `hidden_act=silu`. See llama.cpp 1.1.1 `src/models/qwen4exp.cpp`
  (714–724, 1170, 1216), Transformers 5.20.2
  `Qwen4ExpTextGatedDeltaNet` and vLLM 0.33.0
  `qwen_gdn_linear_attn.py` (659–671). Do not use the standalone
  RMS gate's default. A config requesting SiLU on Z is refused.
- Rebuilt the 17-token CPU control with PyTorch 2.14.0,
  `torch_recurrent_gated_delta_rule` and the configured Transformers
  norm. Cross-checked both layers against full Transformers GDN
  forwards, mapping tiled V operands and output columns back to
  grouped order [0, 2, 1, 3]. Peak absolute differences between these
  controls: 5.97e-8 or less per block, 4.77e-7 or less across 272 logits.
- Recovered all 34 previous F32 channel values with SiLU. Correcting
  Q8_0 emulation alone left those logits unchanged. Switching Z to
  sigmoid changed **255/272** beyond 1e-5 (max absolute 4.60152).
  At 12–17 visible tokens both corrected controls selected complete
  groups 0/2, **1/2** (previously 0/1), 0/1, 0/1, 0/3, 0/3.
- Rust: **272/272** within the unchanged 1e-5 absolute bound against
  the corrected recurrent control. Scaled FP8 PLE and unscaled Q4_0
  logits bit-identical. Split, cancelled retry and single-step replay,
  greedy byte generation and retained-state admission passed. Synthetic
  evidence only, not a checkpoint accuracy threshold.
- Private focused checks: 7 CPU/text, 6 CPU and 4 text-only Qwen4
  test runs passed, plus strict Clippy with and without CPU and
  targeted rustfmt.

## Native token protocol

- [Rust tokenizer](../../../../crates/zerogravity-model-qwen35/src/qwen4/tokenize.rs):
  require independent SHA-256 expectations for original ranks, tokenizer
  config and generation config. Validate byte coverage, ordered ranks,
  regex, special IDs, no BOS insertion and both stops. Never interpret
  user bytes as protocol delimiters. Return token bytes before UTF-8
  assembly. No compatibility alias, remote Python or template execution.
- The [published tokenizer notes][tok] identify a shared base vocabulary.
  Enumerated the approved local Qwen3.5 BPE by rank and reversed its
  byte alphabet. LF serialization did not match. Base64, space, rank
  and CRLF reproduced the original [listing][hf] LFS size and SHA-256:
  248,044 ranks, 4,827,458 bytes,
  `0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315`.
  Only the verified serialization was used. No vocabulary download
  or implicit model/tokenizer substitution.
- Pinned original tokenizer config SHA-256
  `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15`,
  [generation config][gen]
  `fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc`.
  36/36 published single-user high-effort prompt IDs exact. Separately
  17,163/17,163 ordinary IDs matched installed tiktoken 0.14.0 on 203
  Unicode, special-looking and repeated strings. No broader chat, tools,
  tokenizer serving-memory admission or genuine checkpoint qualification.

## Bounded CPU generation

- [NativeTokenizer::greedy](../../../../crates/zerogravity-model-qwen35/src/qwen4/generation.rs)
  accepts raw text or the single-user high-effort frame. The tokenizer
  retains or borrows the model that checked all three token files. No second
  model, caller-supplied IDs or compatibility fallback. One private
  session for the checked prompt plus maximum output span.
- Charge construction, vocabulary, serialized Split regex and VM, BPE
  scratch and prompt IDs against the verified source's host budget.
  Input ≤1 MiB before framing. Prompt backing stays charged through
  the first decision or drop. Output bytes borrow the vocabulary;
  no growing transcript or per-token UTF-8 conversion.
- Publish intermediate prompt chunks without logits. For the final
  chunk and each feedback ID, use `greedy_finite` on the full readout,
  validate the winning ID, then commit **before** exposing bytes.
  No substitution for unmapped padding. A selected stop is neither
  returned as content nor fed back. Length counts the last presented ID
  without consuming it. Neither rule changes the PLE reset ID.
- [Split control](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests/generation.rs):
  three synthetic blocks, scaled F8_E4M3 PLE, 259 byte/BPE ranks, four
  protocol IDs, two padding rows. Distinct embedding channels drive
  known winners through the real residual path. Raw 16-token input
  (whole or four chunks) and 63-token framed input (chunks of eight)
  produced bytes `c3 a9` (é) then stop 261. Separate checks: immediate
  stop 259, length two, cancelled step, refused feedback allocation
  and retry, unchanged root on unmapped winner 263, invalid spans,
  rejected conversation and host reservations back to zero. Dropping
  a run with pending feedback freed its session; the borrowed byte
  remained valid through the tokenizer.
- 15 Dec, private focused checks after fixing a missing AtomicBool
  import: six CPU/text, four text-only and three binding-only Qwen4
  tests plus 23 shared tokenizer tests passed. Strict Clippy with
  and without CPU and targeted rustfmt passed.
- The initial split control used synthetic weights. See [subsequent
  checkpoint continuation](#multi-batch-sparse-continuation). No general
  chat, service admission, GPU execution or performance claim.

### Resumable prompt ingestion

- `begin_greedy` and `begin_greedy_text` encode and admit at frontier
  zero. Call `prefill_step` until `None`, then `next_token` or
  `next_step`. Each successful prefix step returns the new root;
  the final chunk stays pending for the first readout. The existing
  eager constructors drive the same loop.
- Retry uses the committed frontier, not a separate offset. A caller
  can yield between logical batches without replaying a prefix or
  exposing partially routed rows. No cross-session reuse.
- [Synthetic split test](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests/generation.rs):
  1,025 prompt IDs. An early readout, cancellation and host refusal
  preserved root 1 at 512. Retry published root 2 at 1,024. The last
  row and two feedback steps produced C3 A9 (é), then stop 261.
  All 11 private Qwen4 release tests, formatting and strict model
  Clippy passed.

### Generation across worker yields

- [`begin_owned_greedy`](../../../../crates/zerogravity-model-qwen35/src/qwen4/generation.rs)
  retains the admitted snapshot tokenizer and source. Each run keeps
  its own root and feedback. The split fixture interleaved two sessions
  and exercised both stops. No second publisher or scheduler registration.
- X2 CPU, [same 542-ID frame](#framed-release-stream): dropped caller
  handles, retried host refusal, moved the run at 512, cancelled and
  retried. Same session, four IDs and 17 bytes. Source and vocabulary
  released; host reservation returned to zero.
- [Shared presentation](../../../../crates/zerogravity-engine/src/router/dispatch.rs)
  separately honors `TextTokenizer::is_stop`. An alternate stop behind
  a full queue flushed partial UTF-8 once without a stop observation
  or usage increment.
- Strict Clippy and 63 focused release tests passed. All 13 isolated
  workspace phases passed (last five resumed after interruption).

### Private scheduler composition

- [Private CPU adapter](../../../../crates/zerogravity/src/builtins/text/qwen4.rs)
  (initially test-only): `Router::with_executor`, one process host domain.
  Encode once into scheduler storage. The model admits scratch, advances
  whole GGML batches and validates each greedy ID before committing.
  Presentation never supplies feedback.
- Reused the split family with two active requests. One parked after
  17 decisions. Its peers completed a 513-ID prompt (C3 A9 → é, then
  261) and a one-ID prompt (immediate 259). Neither stop produced an
  observation or usage. Delivery resumed in order; cancellation and
  an unmapped winner released their sessions. Host usage returned to
  the measured process thread-control baseline.
- X2 Q4 CPU release, 3 GiB host limit: the five-ID raw request
  streamed ` Paris. The` (3 observations, 7 consumed IDs, 3 roots).
  Replaying the [542-ID frame](#framed-release-stream) through the
  same adapter yielded at 512, then matched the four IDs and 17 bytes
  (545 consumed, 5 roots). Both finished by length and released to
  baseline. These checks reuse the reference decisions, not new logit
  comparisons. No public route.
- Strict Clippy and 63 focused release tests passed. All 13 isolated
  workspace phases passed, resuming at CPU after fixing a Gemma test
  directory collision.

## Native text streaming

15 Dec 2026 · synthetic CPU generation and independent byte controls.

- [`NativeTokenizer::greedy_text`](../../../../crates/zerogravity-model-qwen35/src/qwen4/generation/stream.rs)
  wraps the same `Greedy::next_token` and sole publisher. Append each
  `TextStep::text` through the terminal step. Count visible IDs, not
  nonempty strings. Bytes borrow the vocabulary; text borrows the reusable
  buffer. Inspect counts and root through `TextStream::generation`.
- [`Utf8Carry`](../../../../crates/zerogravity-core/src/task/utf8.rs)
  keeps only an incomplete scalar (≤3 bytes). Replace malformed sequences
  with U+FFFD. Flush a truncated scalar once: on the last ID for length,
  or without a visible ID at stop. No transcript or full-prefix decode.
  Unlike the service presenter, native rank bytes are available directly.
  llama.cpp 1.1.1 checks its accumulated UTF-8 tail; vLLM 0.33.0's slow
  detokenizer can defer a trailing replacement character. Here a literal
  U+FFFD is complete and does not block subsequent text.
- Charge the original host before construction: `3 × (largest token bytes + 1)`
  output bytes plus carry scratch. On the [split fixture](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests/generation.rs)
  this added 42 + 16 bytes on x86-64. Cancellation and admission failure
  between C3 and A9 kept the root, pending bytes and count. Retry produced
  é, then stop 261. E2 82 followed by stop 259 and C3 at length one each
  flushed once. FF then BPE 256 yielded � then ab. Host charge returned
  to zero. Raw generation requires no stream buffer.
- Local byte vocabulary, 507 streams (25,216 bytes): all final strings
  matched tiktoken 0.14.0 `decode` with replacement. All 8,523 chunks and
  flushes matched Node 24.22.3 streaming `TextDecoder` with `ignoreBOM`.
  **Timing distinction:** the first Python incremental comparison failed
  on ED A0. CPython deferred the already invalid ED A0–BF suffix at 960
  boundaries; Rust and Node emitted both replacements immediately.
  No other cumulative prefix differences; final output identical.
- Private checks after correcting Cargo test filter placement: three core
  task, ten Qwen4 CPU/text, four text-only and 23 shared tokenizer tests,
  strict Clippy and targeted rustfmt passed. Rechecked affected CPU and
  core tests plus both byte controls after adding the timing regression.
  No checkpoint, chat expansion or serving grant.

## Private CPU preparation

- [SDK preparation](../../../../crates/zerogravity/src/prepare.rs) takes two
  approved manifest digests and a scan chunk size. Sum only weight entries
  for the window ceiling. Open cancellable original and descriptor leases;
  the split reader authenticates the weights once. No direct load or ref lookup.
- [Private adapter](../../../../crates/zerogravity/src/builtins/text/qwen4.rs):
  `Prepared::from_cache` uses the SDK text limits and one serving host for
  the source, adapter, global Rayon pool and scheduler. Probe one session's
  state using the actual reservation, then release it without creating a
  root. Each open still needs live state and scratch admission. The split
  state test covered over-context refusal, host pressure and release.
- X2 release, 3 GiB host, 2,048 slots, 256 KiB scans: pre-cancel returned
  499. Retry retained both identities after dropping the store. The same
  five-ID request streamed ` Paris. The` (11751, 13, 561), length finish,
  seven consumed IDs and three roots. Source released; host returned to
  the measured thread-control and Rayon baseline. No new logit comparison.
- Strict Clippy, 11 model release tests and all 13 isolated phases passed.
  Normal CPU SDK builds compile the adapter; only private qualification
  starts it. No public model registration, `run` or `serve`.

### Private SDK task lifecycle

- [Private load](../../../../crates/zerogravity/src/builtins/text/qwen4.rs)
  uses the engine's `configure_text` slot for cache open, preparation and
  worker startup. Reuse the [runtime count limits](../../../../crates/zerogravity/src/builtins/registration.rs)
  for direct and declared CPU text loads.
  No new public model variant or task driver.
- X2 Q4 CPU release, same five-ID input. Unbounded pending work was
  refused before source IO. A pre-cancelled load left the slot reusable;
  a second load after publication returned `runtime_configured`.
- `Runtime::submit_task`: cancelled after ID 11751, drained a single
  499 terminal. Fresh retry on the same model streamed ` Paris. The`
  (11751, 13, 561), no cached prefix, seven consumed IDs and three roots.
- Shutdown drained an admitted nonstreaming request, released the model
  and rejected new work. The caller still received ` Paris` once. Dropping
  the stream returned host reservations to the shared thread baseline.
  Both successful requests finished by length, not natural stop.
- Strict SDK Clippy, 54 focused engine release tests and all 13 isolated
  phases passed. Reused the accepted raw decisions; no new logit comparison.

### Framed natural stop

- X2 Q4 CPU release, same [private SDK test](../../../../crates/zerogravity/src/builtins/text/qwen4.rs)
  and input `The capital of France is`, now with native single-user
  high-effort framing. Independently counted 27 prompt IDs from the
  approved ranks and delimiters. No cached prefix.
- The answer after `</think>` included Paris. Finish reason `stop` at
  101 visible IDs, below the 512-token cap. All 454 streamed bytes
  matched the terminal output and decoding those IDs without filtering.
  Ordered observations and usage excluded both configured stop IDs.
- 102 committed roots and 128 consumed IDs: one final selection, no
  feedback of the stop. EOF, shutdown delivery and release to the shared
  thread baseline passed. The stream does not identify which stop won.
- Strict SDK Clippy, three engine stop controls and all 13 isolated
  phases passed. No general chat qualification or product route.

**Independent replay · 16 Dec.** Same X2 Q4 pair and frame, four CPU
threads, 2,048 slots, 512-token cap. Callback-free llama.cpp 1.1.1
Haswell (mmap, lazy lookup, no repack or flash, F32 KV, batch/ubatch
512) tokenized the explicit frame without BOS. Rust release used
`high_effort_prompt` and `ggml_session` with 256 KiB authenticated chunks.
Each fed back its own greedy winners, never the stop.

- All 27 prompt IDs, **102/102 decisions**, **25,328,640/25,328,640**
  finite FP32 logits (248,320 per decision, bitwise) and all 454 output
  bytes matched. Both selected `<|im_end|>` (248046) at frontier 128.
  Rust committed 102 roots on one source/session, released the source
  and returned the 3 GiB host ledger to zero.
- Diagnostic only, Haswell then Rust. From prompt evaluation to first
  selection: 5.29 vs 12.07 s; through stop: 30.81 vs 262.25 s. Excludes
  setup, includes intervening logit writes. Different source access and
  uncontrolled page cache; not a serving benchmark or matched vLLM run.
- Between samples at 5 and 85 completed Rust readouts, process `rchar`
  rose 279.8 GB and `read_bytes` 220.6 GB. Samples include in-flight
  work. The counters alone do not explain the latency gap.

### Retained CPU readout

- Same X2 Q4 frame and release settings as [independent replay](#framed-natural-stop).
  The streamed control had 11 hits and 190,778 misses in the 8 MiB
  window cache over 101 feedback steps. Each step projected all 417,177,600
  packed bytes of `output.weight` in 100 tiles. PLE gathers rows, not the
  entire 11.52 GB table.
- [VerifiedProjection::retain_tiles](../../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/projection.rs)
  admits the directory and retains the actual paired windows and their
  leases. Check the original weight and any separate scale shard before
  and after reuse. No new trust after a stamp change. Stream by default;
  retention requires a platform with revalidatable descriptor stamps.
- [TextSource::retain_readout](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward.rs)
  opts in once per model, not per session. Candidate reservation with one
  session: 2,716,800,565 → 3,160,164,365 bytes under the same 3 GiB cap
  (+443,363,800 for retention including rounded extents and metadata).
  Original streamed build: 2,716,789,917 bytes. Not peak RSS or a fit
  guarantee for concurrent requests.

Serial runs in both orders. Seconds from evaluation start, including
retention and intervening logit writes, excluding common setup. Feedback
excludes the first selection. Process I/O through stop in decimal GB.

| Order | Readout | First | Feedback | Through stop | Logical (`rchar`) | Physical (`read_bytes`) |
|---|---|---:|---:|---:|---:|---:|
| 1 | Streamed | 11.87 | 199.27 | 211.14 | 360.49 | 32.69 |
| 2 | Retained | 11.79 | 172.95 | 184.74 | 318.37 | 39.76 |
| 3 | Retained | 9.74 | 167.69 | 177.44 | 318.37 | 29.43 |
| 4 | Streamed | 9.55 | 176.43 | 185.98 | 360.49 | 21.21 |

- Retention took 0.24–0.27 s. First selection was mixed. Feedback
  took 5.0–13.2% less time; through stop, 4.6–12.5% less. Feedback
  `rchar` fell from 350.65 to 308.50 GB (12.0%) in both orders.
  **Physical reads rose in both pairs.** Page cache was uncontrolled;
  no storage speedup, SDK timing or matched vLLM claim.
- All four runs matched the streamed control on 27 prompt IDs, 102
  independent greedy decisions ending in 248046, all 25,328,640 finite
  FP32 words bit-for-bit and 454 bytes. Each committed 102 roots on
  one source/session through frontier 128, released the source and
  returned the host ledger to zero. No new llama.cpp run.
- The split-scale test covers cancellation, tight admission, retry,
  reuse across sessions, companion mutation and release. Fixture
  reimport changes ctime via staging links; bind the retained reader
  last rather than relaxing the source check.
- Strict Clippy for the three affected crates, 128 focused release tests
  and all 13 isolated workspace phases passed.

### Private SDK readout admission

- [Private load](../../../../crates/zerogravity/src/builtins/text/qwen4.rs)
  takes `LoadOptions::retain_readout` (default false). Retain after
  Rayon admission and before the state fit probe, in the same host
  domain. No silent fallback or public configuration change.
- X2 CPU release, 3 GiB, 2,048 slots, one active request. Loaded:
  2,915,630,836 bytes reserved. A 128 MiB host hold left 171,235,089
  bytes for a 220,145,800-byte state request. The worker returned
  `503 resource_exhausted`, EOF and zero committed roots.
- After dropping the hold, the [same SDK task](#private-sdk-task-lifecycle)
  passed active cancellation, raw retry and shutdown delivery. The
  [framed answer](#framed-natural-stop) reached stop after 101 visible
  IDs and 454 bytes, 102 roots and 128 consumed IDs. At first framed
  output the host had 3,166,523,989 bytes reserved (not a peak).
  Dropping the last receipt restored the 59,615-byte process baseline.
- 281.60 s for the entire test, including loading and pressure checks.
  No matched SDK timing or new logit comparison.
- Strict SDK Clippy, 54 focused engine release tests and all 13 isolated
  workspace phases passed.

#### Full-batch retained prefill

- X2 CPU, same 3 GiB cap and 2,048 slots. Temporarily used the existing
  [542-ID frame](#framed-release-stream) in the ignored SDK release test.
  The scheduler committed one root at 512 consumed IDs without output.
  After the remaining 30 IDs the first selection was 760, followed by
  3296, 25 and 2500. All 17 bytes (`The question: How`) matched. Length
  finish, zero cached prompt IDs, five roots and 545 consumed IDs. No
  new logit comparison.
- Largest host reservation sampled with a 500 ms output poll timeout:
  3,218,439,268 bytes, leaving 2,786,204 bytes (2.66 MiB). Not a peak
  measurement or a concurrency guarantee. Pressure refusal, cancel/retry
  and shutdown delivery passed; final receipt drop restored 59,615 bytes.
- Restored the original test and rebuilt on L5: 10 SDK text tests passed,
  six external cases ignored. No runtime change; reused the workspace
  gate above.

## Paired cache snapshots

- [NativeTokenizer::from_snapshots](../../../../crates/zerogravity-model-qwen35/src/qwen4/tokenize/snapshots.rs)
  takes two independently approved manifest digests. Each covers its own
  revision, paths, roles, lengths and file hashes. Cache verification alone
  is not approval. No changes to acquisition, canonical loading or serving.
- Recheck held original files with `read_verified`: config and generation
  JSON (Config), tokenizer config (Tokenizer), tiktoken.model (Auxiliary).
  Admit copies before allocation on the split plan's host. Release them
  after parsing; retain the vocabulary, model and original weight issuer.
- Existing synthetic generation test: after replacing the rank path, then
  truncating the original inode and dropping both leases, the loaded model
  still emitted C3 A9 → é, stop 261. Fresh binding refused mutation,
  truncation, missing/wrong-role assets, oversize, either wrong identity,
  cancellation and insufficient staging space. Final host reservation zero.
- Private Qwen4 CPU/text, text-only and cache bridge tests, strict Clippy
  and formatting passed. No genuine Qwen4 weights or matched model timing.

## Retained state admission

- [State reservation](../../../../crates/zerogravity-model-qwen35/src/qwen4/state.rs):
  admit the requested capacity on the verified source's host arbiter
  before allocating banks. One atomic request covers `KvCache` (K/V
  payloads, handles, reference counts and complete QSA keys) and
  `RecurrentState` (shared owner and two banks of unfinished QSA sums,
  GDN and PLE histories). Standalone components pay for their own state.
  Only reached KV rows and pooled keys are populated. Scores, ranking,
  selected views and temporary rows remain under the 32 MiB operator
  limit. Staging still competes for the same host budget.
- [Authenticated split control](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests/state.rs):
  112 MiB host limit, two small GDN layers and one full layer with
  2 × 256 KV and one 128-wide pooled key per four tokens. Synthetic
  weights, not the original layer count, query geometry or selection budget.
  On x86-64, **8,192 / 16,387 reserved positions** cost 35,127,296 /
  70,267,072 bytes of `KvCache`. Recurrent payload: 17,408 bytes at
  either capacity, plus the owner. Score/order scratch grew 24,576 bytes.
- Either session fit alone. The second simultaneous reservation failed
  without changing charges or the first root. Leaving one byte after
  state admission forced an operator refusal and full rollback. After
  releasing pressure, **17 tokens executed** at each capacity: whole
  and 7 + 10 after cancelling a divergent branch gave identical final
  logit bits. This checks transactions, not long-context accuracy.
- Standalone indexer: 262,147 reserved positions (32 MiB pooled keys),
  four rows processed after dropping the model. Last drop released
  all host charges. Standalone PLE bank charge checked separately.
- 15 Dec: private focused checks passed (7 CPU/text, 6 CPU, 4 text-only
  Qwen4 runs, 13 cache bridge and 32 tensor window tests). Targeted
  rustfmt and strict Clippy passed.

## Bounded prompt gathers

- [Gather](../../../../crates/zerogravity-artifacts/src/source_weights/tensor_window/gather.rs):
  the 32 MiB operator limit covers one decode row plus a decoded row
  and two indices per request, including duplicates. Use the smaller
  of the embedding row limit and the PLE row limit divided by the
  bound head count. Both outputs and authenticated staging still
  compete for host admission.
- Published geometry on x86-64, **calculated**: 4,096 tokens would need
  33,628,160 bytes for embeddings and 34,603,520 for PLE. The limits
  are 4,087 tokens and 63,549 head rows (3,971 tokens), respectively.
  Use 3,971 + 125 inside one proposal. Not a 4K checkpoint run.
- [Residual stack](../../../../crates/zerogravity-model-qwen35/src/qwen4/residual.rs):
  validate the entire ID range and context before the first gather.
  Carry private predecessor IDs across windows as in GGML
  `qwen4exp.cpp` and vLLM `common/ops/ple.py`. Release both outputs
  before refilling or projecting final logits. A window is not a
  convolution reset, a generation chunk or a publication boundary.
- Synthetic width 64, two PLE heads: direct lookup refused 116,509
  repeated IDs. The stack staged 116,508 (59,652,096 output bytes),
  then dropped the attempt without executing the trunk. In the
  17-token replay, three-token windows within 7 + 10 matched whole
  and single-step final logits bitwise. A bad FP8 row in window two
  preserved the root and charges; retry committed once. An invalid
  suffix ID failed before decoding a bad first row.
- Private checks: 10 CPU/text and 4 text-only Qwen4 tests, 32 tensor
  window tests, strict Clippy and targeted rustfmt passed. No genuine
  Qwen4 weights, timing or product grant.

## Split prompt batches

- [CPU traversal](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward.rs):
  one temporary reservation on the same host, up to 32 positions
  inside a gather. The widest projection sets the 2 MiB plane limit;
  ranked expert rows and dispatch slots count toward the unchanged
  32 MiB workspace limit. Single-token calls need no batch reservation.
- [GGUF inputs](../../../../crates/zerogravity-cpu/src/source/gguf.rs)
  share each authenticated weight/scale window across selected rows and
  compatible activation packs across sibling projections. Split merged
  outputs per token. No expanded weights or new source authority.
- [Grouped experts](../../../../crates/zerogravity-cpu/src/ops/experts.rs):
  dispatch by original expert ID as in GGML `mul_mat_id`, then accumulate
  in each token's router order. Qwen4 owns selection, normalization,
  SwiGLU and the separate shared gate. PLE, GDN, QSA and KV advance
  chronologically. Only the final row needs vocabulary logits.
- Synthetic split replay: 34 tokens (32 + 2) matched single-row final
  logits bitwise with fewer window-cache visits, including gathers.
  The 7 + 10 replay, cancellation and retry passed. A bad expert
  selected only by token two left the root and reservations unchanged.
  Not an SSD measurement, checkpoint timing or product grant.
- Isolated rustfmt, strict Clippy and 42 focused release tests passed:
  10 synthetic Qwen4, 30 CPU and two real Qwen3.5 prefill controls.

## Cross-tile expert dispatch

15 Dec · X2 CPU, same [2,083-ID journal](#multi-batch-sparse-continuation),
four threads, 256 KiB authenticated chunks. Compared per-tile and grouped
release builds in both orders, one process at a time.
No cache flush. No matched vLLM GGUF path.

- GGML `mul_mat_id` groups before projecting. vLLM aligns token slots
  to expert blocks; its GPU kernel is not a CPU substitute.
  [Shared Rust dispatch](../../../../crates/zerogravity-cpu/src/ops/experts.rs)
  borrows selected rows across tiles, then bounds each expert projection.
  Scatter by original slot and sum in token rank order.
- [Qwen4](../../../../crates/zerogravity-model-qwen35/src/qwen4/residual/experts.rs)
  keeps reduction counts across all 512 rows. Here 160 rows share
  dispatch; projections stay at 32. Reuse idle trunk scratch, accounting
  separately for projection and reduction peaks. The reverse run adds
  the reduction cap for narrow top-k; both select the same geometry here.
- Session setup through first readout: **446.1–448.4 → 263.8–264.6 s**.
  Logical reads (`rchar`) fell from 628.2 to 294.6 GB. Physical reads
  (`read_bytes`) varied with cache state: 54.8 → 54.2 GB in the first
  pair, 37.6 → 50.9 GB comparing control to grouped in the reverse pair.
- Full request including source authentication, all eight selections
  and drop: **484.8–485.9 → 302.8–303.2 s**. The gain was in prefill;
  the seven feedback steps took 12.18–12.30 → 12.65–12.99 s.
- Both pairs matched native IDs and all 1,986,560 FP32 words bitwise
  against the Rust control. Same binding charge, zero after drop.
  Strict Clippy, 13 focused release tests and all 13 isolated workspace
  phases passed; rechecked source, GPU boundaries and CPU after the cap.

## Logical GGML prefill

15 Dec 2026 · L5 CPU, synthetic split files. No Qwen4 weights acquired.

- [`TextSource::ggml_session`](../../../../crates/zerogravity-model-qwen35/src/qwen4/forward.rs)
  takes complete logical operations, split internally at 512. Use
  `Prefill::Ggml` with `greedy` or `greedy_text` to publish at those
  boundaries. Do not split one logical batch into smaller transactions:
  later routes affect the reduction of earlier rows. `session` and
  integer chunk arguments retain the original vector control.
- llama.cpp 1.1.1 `ggml-cpu/tiled/tiled.cpp`: `mul_mat` selects by
  operation width in tokens, `mul_mat_id` by rows routed to **that
  expert**. For Q4_K/Q5_K/Q6_K use the shared block dot from eight
  rows, including physical one-row tails. Keep per-token rank order.
  `models/qwen4exp.cpp`: crop after final attention before FFN for
  ordinary single-output generation. No MTP or all-logit profile.
- Without flash attention, QSA masks the original KV axis. Borrow only
  selected slabs but use their absolute positions for softmax groups
  and PV lanes (eight for matrix, 32 for vector). No dense mask storage.
  vLLM's Qwen4Exp sparse MoE path is not a matching GGUF CPU control.
- [Operator checks](../../../../crates/zerogravity-cpu/src/ops/attention.rs)
  against the installed Haswell library: one selected probability and
  first/last PV channels matched bitwise with 21 of 64 cells visible
  for one and two queries. [Split Q4_K](../../../../crates/zerogravity-model-qwen35/src/qwen4/tests/scales.rs)
  matched column 7 of `mul_mat_id` bitwise at seven
  and eight routed rows. Same 17-token final logits bitwise for one
  physical tile, 8 + 8 + 1 and single rows; cancellation, retry and
  release passed. Synthetic 513-ID greedy stream published 512 first,
  emitted C3 A9 (é), then stopped at 261.
- Calculated for the listed geometry on x86-64: 21,047,296 bytes of
  residual, FFN and routing storage at 512 tokens plus 20,979,712 bytes
  for one 32-row tile. Separate charges on the same host, each within
  the 32 MiB operator cap. Not peak RSS or proof of checkpoint fit.
- Focused private release: 9 CPU controls, 11 Qwen4 and one Qwen3.5
  logical batch test passed. Strict Clippy passed. All 11 Qwen4 tests
  reran after adding single-row grouped workspace coverage.
- All 13 private `scripts/check.sh` phases passed on the assembled
  changes, including CPU product, serving and portable release.
  No physical GPU execution or Qwen4 product qualification.

### GGML projection corrections

15 Dec 2026 · L5, llama.cpp 1.1.1 Haswell, two CPU threads,
`ggml_mul_mat` / `ggml_mul_mat_id` on synthetic bytes without repacking.
The earlier split replay established tile invariance, not agreement with
GGML on the individual arithmetic paths.

- [Dense vs routed](../../../../crates/zerogravity-cpu/src/source/batch.rs):
  dense F32, F16 and BF16 use eight FMA lanes for at least two logical inputs
  when the **full** output width is divisible by four. Do not use the
  current authenticated window width. Routed and single-output dots use
  the vector tree. In the split fixture, output 1 of the same 64-wide
  F32 bytes gave `bfb9c893` dense vs `bfb9c895` routed.
- [Scalar weights](../../../../crates/zerogravity-cpu/src/source/quantization/float.rs):
  F16 keeps F32 input. BF16 rounds the input to nearest even.
  Controls at widths 2,048 and 35 matched selected words bitwise,
  including the initially failing F32 tail (last one to three products
  contracted in the installed build). Those BF16 words did **not**
  distinguish dense from vector arithmetic.
- [Packed dots](../../../../crates/zerogravity-cpu/src/source/quantization.rs):
  the eight-row threshold also applies to Q2_K, Q3_K, IQ4_XS and the
  seven IQ1/2/3 grids. Fold IQ1 shifts into each integer block. The
  same 11-block inputs matched native dense and routed controls for
  all 13 tiled types. Q4_0 retains lanes even on eight-row windows
  without repacking. The old span rule and serial half arithmetic stay
  in the explicit reference path, including provider controls.
- 10 CPU and 12 Qwen focused release checks, strict Clippy and all 13
  isolated workspace phases passed. No physical GPU qualification.
  The earlier 0.8B Q4_K_M/Q8_0 comparison used none of the newly
  corrected projection types. Not a rerun, tie-order guarantee, or
  genuine Qwen4 result.
- **BF16 follow-up (15 Dec).** Haswell retries tinyBLAS after converting
  the activation to BF16 (`ggml-cpu.c` → `llamafile/sgemm.cpp`). With
  unit weights and inputs 2²⁴, −2²⁴, 1.001, 1.001 at offsets 0/8/16/24
  of a zeroed 32-wide row, native GGML gave 2 for four outputs and
  2–5 inputs, 1 for one input or one output. Preserve the four-register
  vector tree for routed and single-output projections. The regression
  also checks dense dispatch at the eight-input boundary.
  On X2, this change alone fixed block 1 PLE gates and all 40 prompt
  layer outputs on the five-ID case. The third readout still differed.

## Text semantics and remaining checks

- [Config][config] and indexed roles agree: width 2,048, four residual
  streams with rank 256, 40 trunk blocks. 30 gated delta blocks (16 key,
  32 value heads × 128, convolution width 4). Every fourth block starting
  at zero-based 3 has attention (16 Q / 2 KV × 256, rotary width 64)
  **and an indexer**. All 40 have routed and shared experts: top 8 of
  256 plus shared, intermediate widths 512. Do not count MTP as a trunk
  block or use the configured 1,048,576 positions as an admission grant.
- Indexer: four query heads, one key head × 128. Transformers' eager
  reference selects up to 512 complete four-token groups plus the visible
  tail. [First sparse decode](#multi-batch-sparse-continuation) checked
  at 2,052 visible tokens; fresh prefill crossed the same cutoff.
  Keep [tie limits](#causal-indexer) explicit.
- Per-layer embedding (PLE): `ple_layer_ids: [2]` is **one-based**.
  The index places all PLE tensors at `layers.1`. The 128 lookup shards
  numbered 0–127 span 11 files. Use numeric shard order, not filename
  order. Preserve integer multipliers, offsets and vocabulary sizes from
  the source; F32 loses multiplier bits. Validate head ranges against the
  actual padded table. Eight bigram and eight trigram heads × 128 values.
- Hash current ID and up to two predecessors via integer products and
  XOR, then remainder per head plus offset. Missing history and history
  at or before a preceding PLE EOS use the EOS ID. Current EOS still
  reads its own context. Keep token history and PLE convolution distinct
  from GDN state across chunks, rollback and replay. A preserved FP8
  table's scalar follows the gather, not a matrix dot.
- [Token protocol][tok]: no automatic BOS. Text config EOS is 248044;
  [generation stops][gen] include 248046 and 248044. Do not substitute
  either the chat terminator or the whole stop set for the PLE reset.
  The published high-effort example encodes user text ` <think>` as
  361/26003/29, versus 220/13314/741/29 in compatibility mode. Both use
  248068 for the assistant delimiter. Verify token IDs, not just rendered
  text. The compatibility Jinja template is not proof of native parity.

Reference inspection: llama.cpp 1.1.1 `conversion/qwen4exp.py`,
`src/{llama-model-loader.cpp,models/qwen4exp.cpp}`; Transformers
`models/qwen4_exp/modeling_qwen4_exp.py`; vLLM 0.33.0
`models/qwen4_exp/common/ngram_embedding.py`. The GGML converter
registers the original Moe architecture; the inspected vLLM registry
lists Exp names. No runtime equivalence or matched benchmark assumed.

[hf]: https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8
[config]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json
[index]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json
[tok]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README-tokenizer.md
[encoding]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py
[gen]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/generation_config.json
[gguf]: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad
