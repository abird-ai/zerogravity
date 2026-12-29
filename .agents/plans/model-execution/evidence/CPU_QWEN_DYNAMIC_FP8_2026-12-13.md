# Qwen3.5 0.8B dynamic FP8 CPU — 13 Dec 2026

L5, after `a1440fe5`. Complete **diagnostic** text forward, not a
`run`/`serve` registration, vendor FP8 parity or GPU result.

## Source and arithmetic

- [Original managed inputs and hashes](CPU_QWEN_K_BLOCKS_Q8_AND_FP8_2026-12-13.md):
  `surogate/Qwen3.5-0.8B-FP8@1423a80c469215a6045bd4cdb9f342fcc293d0ea`.
  Base derivative, not the GGUF chat source. This time use
  `SnapshotLease::single_safetensors` directly, no diagnostic index.
  Pin config and actual file separately. Source reservation
  1,210,453,448 bytes → 0; not a total RSS figure.
- `CpuSource::bind_dynamic_fp8` binds 470 text tensors: 150 E4M3FN
  matrices, 150 positive finite F32 inverse-scale grids, 170 BF16.
  Check active module exclusions against actual roles. Tied embedding
  and head, GDN conv and A/B projections stay BF16, as do parameters
  including A_log and norm. Exclusions for absent layers do not create
  roles. 153 vision tensors outside text. No MTP route.
- Dynamic floating-scale profile follows the local vLLM
  `model_executor/layers/quantization/utils/fp8_utils.py` per-token
  group and block-scaled Triton equations, not UE8M0 or a claim about
  device instruction order. Transformers fine-grained FP8 routes dynamic
  per-K-block scales to external kernels; no remote kernel loaded.
  For each complete 128-wide group: BF16 input widened to F32,
  `s = max(max(abs(x)), 1e-10) * (1/448)`, clamp `x/s` to ±448 and
  round E4M3FN nearest-even. Reuse across rows. Eight ordered F32 lanes,
  reduce offsets 4,2,1. Multiply by s then the original 128×128 weight
  scale, add groups in order, round result BF16. Separate from the
  ordered weight-only F32 FMA operator. No expanded weight cache.
- AVX2+F16C shifts packed magnitude into binary16 with exponent bias
  difference 8, restoring the exact factor 256 after reduction. Native
  AVX2+FMA specialization also accelerates the shared Torch CPU BF16
  reduction without changing its 64-element register order or tails.
- `LayerMath::dynamic_fp8_diagnostic` with `StateBridge` reuses the
  BF16 boundaries, FP32 recurrence and atomic source-bound coordinator.
  Distinct state schemas. Single-file weights have no verified index;
  indexed traces refuse rather than substituting the file hash.

## Independent comparison

Initial 13 Dec result; [ordered replay and recovery](#ordered-replay-and-recovery--16-dec)
below supersedes the matched-order discrepancies.

Offline CPU PyTorch 2.14.0+cu130, Transformers 5.20.2
`Qwen3_5TextModel`, eager attention, original tokenizer/config, strict
assignment of unconverted parameters, tied BF16 head. Replaced only
the 150 converted linears with PyTorch tensor operations using the
above scale formula and `torch.float8_e4m3fn` casts. No native vendor
FP8 kernel, implicit dequantization fallback or alternate checkpoint.

- Captured all first-token (`The`, ID 760) linear inputs. Independent
  explicit PyTorch eight-lane reduction vs Rust portable and selected:
  **399,360/399,360 F32 outputs bit-exact** before BF16 casts.
- Full model: one token per call with cache, raw prompts, greedy,
  12 generated IDs each. Feed identical histories from the four-thread
  PyTorch F32 `bmm` per group + scaled group sum reference to both
  models. Compare all 248,320 logits per step via
  `tools/model-correctness/accuracy.py`, next ID as NLL target.
  Also replay those histories with one-thread PyTorch explicit ordered
  FP8 dots. These are separate controls, not an isolated thread A/B.

| Prompt | PyTorch dots | Top-1 | Mean KL | Max abs | Mean ΔNLL |
| --- | --- | ---: | ---: | ---: | ---: |
| France | bmm | 16/16 | 0.00483638 | 1.0 | +0.005067 |
| Fibonacci | bmm | 22/23 | 0.00453280 | 1.3125 | −0.005471 |
| France | ordered | 15/16 | 0.00549174 | 1.0 | −0.011008 |
| Fibonacci | ordered | 23/23 | 0.00643243 | 1.125 | −0.039905 |

- Free generation vs bmm: `The capital of France is` → ` Paris.`
  then repeats the sentence, 12/12 IDs equal. For
  `def fibonacci(n):\n    if n < 2:`, first 10/12 IDs equal,
  then Rust ` return fibonacci` (460, 73111) vs ` a,` (264, 11).
  Aligned position 21: logits for (264,460) were (20.75,20.625)
  reference vs (20.75,20.875) Rust. Ordered control disagrees instead
  at France position 4: reference tie 279/11751 at 14.6875 vs Rust
  14.625/15.0. Neither comparison establishes quality or logit parity.
- First token, same activations: ordered vs bmm changes five BF16
  outputs across all planes. First at zero-based layer 1 MLP down:
  two rounded rows (220,688), max pre-cast difference 2.98e−8. Only
  channel 688 survives the residual; next normalized input 0.359375
  vs 0.361328125. Substituting just that projection's bmm result in
  a side calculation restores the entire next QKV input and output.
  The unmodified replay preserved every first-token Rust logit.
  This explains one early divergence, not all drift.

## Ordered replay and recovery — 16 Dec

L5, same approved file, tokenizer, config and two prompts. Reproduced
both old misses before changing Rust. Same ordered PyTorch FP8 dots,
not a new tolerance or a switch to the four-thread `bmm` reduction.

- First token: the first differing projection **input** was layer 1
  GDN out (3/2,048); those differences did not change its FP8 output.
  Initial PyTorch uses padded chunk QK, not a cached recurrence on zeros.
  With identical layer 3 V and gate, FP32 sigmoid followed by one final
  BF16 cast reproduced all old Rust values. Casting sigmoid before the
  product reproduced PyTorch instead (601/2,048 values changed).
- Dynamic FP8 now composes the shared Torch CPU initial/cached GDN
  (normal-range MKL exp profile), eager BF16 rotary factors, products
  and gate, and causal QK/softmax/PV over immutable KV slabs. This
  recovered every aligned logit. Shared zero-centered RMS also removed
  remaining projection-boundary differences on both aligned traces.
  Same W8A8 dots and BF16 exceptions. State schema offset 0x40, not
  the prior scalar 0x30. Other diagnostic and GGUF profiles unchanged.
- On the original `bmm` histories, Rust vs ordered PyTorch: **39/39**
  top-1 and **9,684,480/9,684,480** finite FP32 logit words bit-exact.
  In a separate run feeding back each implementation's own choices,
  both 12-ID continuations and all 39 complete vocabularies again
  matched bitwise. France position 4 ties IDs 279 and 11751 at
  14.6875. Lower ID wins: ` the capital of the country.` then a
  newline and the prompt again. Fibonacci ends in ` return fibonacci`.
  Numerical agreement is not answer quality.
- Independent free replay: every published domain at all 39 steps
  matched the PyTorch cache bitwise (12,939,264 channel-major last-three
  convolution words, 184,025,088 FP32 recurrent words and 2,531,328
  time-major KV words, including prior rows). 42 domains per root.
- Different arithmetic: vs four-thread `bmm`, **37/39** aligned top-1,
  missing France 4 and Fibonacci 21. France/Fibonacci mean KL
  0.004819/0.004584, max abs 1.021484375/1.234375, mean ΔNLL
  +0.016075/+0.034434. Free IDs 0/12 and 10/12 equal. No matched
  vLLM comparison: its CPU block W8A8 kernel requires native AMX-FP8,
  unavailable on this Ryzen. W8A16 is not a substitute.
- Request cancellation before execution, during the fifth token and
  after preparation refused without publication. Mid-token interruption
  retained the exact binding and root at frontier 4; retry matched.
  `TaskCoordinator` restores only a sealed same-session snapshot. Rewind
  5 → 4 invalidated stale proposals; replay matched all logits and
  domains at epoch 2, output sequence 6. No portable import or new
  publisher. Source reservation 1,210,453,448 bytes → 0.
- Private isolation: formatting, strict all-target Clippy, core/CPU/Qwen
  release libraries (552 passed, 13 ignored) and `qwen_original_owned`
  (3 passed including the managed source). Earlier timings below
  predate this change. No speed claim.

## Longer context and state fit — 16 Dec

L5, same single-file Base derivative, ordered PyTorch CPU control and
one cached token per call. Existing `tools/serve-workloads.py`, one
request each, original template and tokenizer, no extra special tokens.
Each implementation selected its own greedy feedback. Stop at the source
text config EOS (248044) or 128 decisions, not at a chat delimiter.

| Profile | Input IDs | Decisions | Consumed | Bit-exact finite FP32 logits | Final state bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128:128 | 132 | 54 incl. EOS | 185 | 45,939,200/45,939,200 | 24,748,032 |
| 1024:128 | 1,029 | 128 (limit) | 1,156 | 287,057,920/287,057,920 | 48,611,328 |

- All 1,341 vocabularies and both continuations matched. All 42 domains
  matched bitwise at nine and thirteen sampled frontiers respectively,
  including 64/65, prompt end, first feedback, final state and, on the
  longer run, 512 and 1,024. 924 domains, 150,558,720 FP32 words.
  Not a chat, quality, throughput or `bmm` comparison.
- Cancelled prepared publication, unchanged root/binding, retry, rewind
  by one token and stale refusal at advances 65 and prompt end on both
  runs, also 1,025 on the longer run. Replays matched complete output
  and state with incremented epoch and output sequence.
- The slab path uses one new row and the real cached prefix. The older
  64-position eager probe is not its context limit. `StateBridge` now
  preflights the complete next root before embedding, checks actual
  staged bytes before readout and copies validated KV prefix bytes
  without re-encoding prior rows. Both runs matched pre-change Rust.
- This source: 18 convolution/recurrent pairs plus six KV domains =
  20,201,472 + 24,576 × consumed IDs in a nonempty root. Checked actual
  bytes on every advance. The 128 MiB aggregate allows 4,639 positions
  (8,192 bytes left), before 64 MiB/domain or 8,192 positions. A synthetic
  frontier verified 4,640 refused before token access without mutation;
  restore and retry passed. **Not** execution through 4,639.
- Source ledger 1,210,453,448 bytes throughout each trajectory → 0.
  It does not charge diagnostic roots, drafts, snapshots or scratch.
  Process high-water RSS with replay: 1,271,656 / 1,349,692 KiB.
  This run predates [host admission](#host-admission--16-dec).
- Isolated formatting, strict owner Clippy and all three
  `qwen_original_owned` tests passed. An overbroad `--include-ignored`
  also selected the external Qwen3.8 metadata test without its directory.
  The five local contracts passed; the same binary passed that one test
  against the preserved X2 config and index, no weights loaded.
- All 13 private-network `scripts/check.sh` phases passed on the
  assembled changes (09:32–09:59 Singapore). No physical GPU run.

## Host admission — 16 Dec

L5, same managed single-file source, release `qwen_original_owned`
including the ignored Surogate test. Five-token ordered control, not
a repeat of the longer PyTorch comparison or a new context limit.

- `SourceWeights::host_admission` derives the original host, owner and
  arbiter from the weights lease. `StateBridge` admits each token or
  layer before numerical allocation. One transaction covers KV, GDN,
  numerical readout, encoded output and peak sequential workspace.
  `partition_reserved` splits the lifetimes without a second fit check.
  Scratch includes decoded state, recurrence temporaries, KV slabs,
  attention planes, projection packs and FFN rows. Not total RSS,
  allocator overhead, thread stacks or general metadata admission.
- The existing `TaskCoordinator` accepts only the bound host draft.
  Publication moves each encoded vector into immutable `Bytes` without
  copying its payload. All domains of one root share a single charge.
  Even one retained slice pins that charge; the output is independent.
  No arithmetic, schema, source limit or public registration change.
- Two live roots and a held second-token proposal: a peer left
  22,237,184 bytes (next state plus both readouts), not enough for
  scratch. Refusal preserved the ledger, binding and root. After peer
  release the retry matched all logits. Dropped, wrong-session, stale
  and cancelled proposals released their charges. Cancellation before
  preparation and at publication left the same frontier.
- The snapshot alone preserved frontier 4 after advancing. Rewind,
  stale refusal and replay through 5 matched the full output and all
  42 domains, epoch 2 / sequence 6. Ordered tie 279 and 11751 at
  14.6875. With both sessions and source dropped, two four-byte
  slices retained 20,324,352 state bytes and 993,280 output bytes.
  Dropping the output slice then the domain slice returned the
  ledger to zero.
- Additional isolated checks on the same release objects: cancelled
  the fifth token with 9,338,880 scratch bytes live. Binding, root
  and charge returned unchanged; retry chose 279. Separately, fed
  the embedding of 760 directly to attention layer 3 for 1,156 steps.
  Charged every draft and live KV (4,734,976 bytes final). Peer pressure
  refused the extra 777,456 / 9,976,768 scratch bytes at 65 / 1,156;
  unchanged binding and root, retry and release passed. **Layer only**,
  not a full-model long-context execution or numerical comparison.
- Strict all-target core/Qwen Clippy and release tests passed:
  `qwen_original_owned -- --include-ignored` (3) and core
  `--lib state::tests::` (19 including host mismatch, raw and
  undersized publication refusals). Initial Clippy exposed two
  array comparisons needing explicit byte slices; fixed before tests.

## State-only prefill and decode — 16 Dec

- Same managed Surogate source, W8A8 order, BF16 exceptions and schemas.
  `StateBridge::prefill_dynamic_fp8` prechecks prompt IDs and extent, then
  commits complete token roots through `TaskCoordinator`. Omits the final
  FFN, normalization and vocabulary projection on intermediate prompt
  tokens. No readout allocation or output sequence for those commits.
  State and scratch remain admitted with live roots. Refusal or cancellation
  leaves the last complete token root; resume from its frontier.
- Existing `tools/serve-workloads.py` Standard `2048:256`, request 1, using
  the original tokenizer/template without extra special tokens. Set
  `ZG_QWEN_FP8_STANDARD_IDS` to the resulting JSON ID array for release
  `qwen_original_owned -- --include-ignored --nocapture` with
  `cpu,source-binding`. The 2,053-ID prompt used a 1,024 + 1,028 state-only
  split and one terminal readout. Through source EOS (248044): 232
  decisions, 2,284 consumed IDs, 76,333,056 final state bytes.
- Ordered Rust all-readout control on the same admitted source: bit-exact
  **57,610,240 logits**, and all **42 domains** after the prefix and after
  every delivered vocabulary. Delivery sequences 1–232. A peer refused the
  first continuation draft after 1,024 with only its next root bytes free.
  Root, binding and ledger unchanged; retry completed and release passed.
  Core test also fenced cancelled state-only publication and checked no
  readout charges. Short real-source invalid suffix, terminal parity and
  cancellation passed alongside the existing snapshot/retry regressions.
- Isolated strict core/Qwen Clippy, core state tests and all three managed
  release integration tests passed. Initial workload generation missed the
  cached Python module path; setting it inside the dev shell fixed the input.
  The assembled batch on `2cd9c8fd` passed all 13 private-network
  `scripts/check.sh` phases (16:34–17:03 Singapore), including GPU compile
  coverage only. No physical GPU run.
- The all-readout comparison is internal to Rust. See the separate independent
  check below.

## Independent Standard replay — 16 Dec

On L5, the private Rust state-only path above and the one-thread ordered PyTorch
CPU control used the same 2,053 Base-tokenized IDs. Each chose and fed back its
own greedy IDs. Both stopped at source EOS 248044 after 232 choices (2,284
consumed IDs, 76,333,056 final state bytes). All **57,610,240 logits** matched
bitwise. All **42 domains** matched at each of frontiers 1,024, 2,052, 2,053,
2,054 and 2,284. Rust released the state and source reservations. Both arms ran
in private network isolation.

The interrupted PyTorch run left 124 complete vocabularies. Resumed from its own
KV, recurrent and convolution cache at frontier 2,054, reconstructing the fourth
convolution tap from its preceding sample. All 122 overlapping vocabularies
matched the original PyTorch run before checking the 108 new ones. No Rust state
or decisions seeded PyTorch.

Numerical diagnostic only: no quality, product registration, device execution
or performance claim. No matched vLLM CPU W8A8 on L5 (no AMX-FP8); W8A16
is not a substitute.

## Longer prompt and concurrent host fit — 16 Dec

L5, same managed source and private Rust CPU path. Reused the Standard prompt
and the workload tool's existing corpus, template and natural-boundary recipe
at a 4K target. One shared source lease and two independent coordinators used
the existing 2 GiB host budget.

- The 4,231-ID request stopped at source EOS 248044 after 193 decisions,
  consuming 4,423 IDs (128,901,120 state bytes). The Standard root stayed live
  and unchanged during that decode at frontier 2,054 (70,680,576 state bytes).
- Pressure left 72,642,560 bytes free, enough for the Standard next state
  and readouts but not scratch. Refusal preserved both roots and the ledger.
  After releasing pressure, both terminal drafts prepared concurrently;
  1,604,054,472 bytes remained reserved with both drafts held after preparation,
  not a peak or RSS measurement. All 248,320 Standard terminal logits matched
  its standalone Rust control. Cancelling the prepared 4K terminal left its
  root and binding unchanged; the retry matched its full readout bitwise.
- Extending the final 4K root to a frontier of 4,640 refused without mutation.
  Dropping each root released its own charge; releasing the shared source
  returned the ledger to zero. The first run stopped in a scratch assertion
  that compared Standard's advanced root binding to its old one. The complete
  isolated rerun passed after correcting the assertion; engine unchanged.

This checks two live requests with overlapping terminal preparation, not
continuous batching, quality or performance. The 4,639-position payload
ceiling was not executed. The independent check below ran one request.

## Independent 4K replay — 17 Dec

Same 4,231-ID request and managed Surogate source as the host fit check.
Private Rust CPU used state-only prefill in 512-ID slices before terminal
readout. The one-thread ordered PyTorch CPU oracle used one cached token
per call. Both used their own greedy feedback and reached source EOS 248044
at decision 193, frontier 4,423. All **47,925,760 FP32 logits** matched
bitwise, as did all **42 domains** at frontiers 2,048, 4,230, 4,231, 4,232
and 4,423. Rust released the final 128,901,120-byte root and source charge.
Both arms and the comparison completed in private-network isolation.

No arithmetic change, additional fixture, wider context or device claim.

## Shared CPU attention — 20 Dec

- The Qwen state bridge borrows interleaved KV for single rows and
  windows. It still charges the conservative workspace, copies the
  committed prefix into a private draft and publishes only on success.
- The Torch CPU path reads widened BF16 keys directly and streams
  256 value channels at a time. Retain the ATen QK reduction, four
  ordered FP32 partials per PV column, tail in partial zero and final
  BF16 store. The complete contraction, not the visible prefix, sets
  the tail. Gemma's BF16 candidate shares this path for widths 256/512.
  GGML's different reduction and paged kernels are not substitutes.

L5 release, four physical cores (6/8/10/12), four Rayon threads, cached
Surogate, 2 GiB host ledger. Feed embeddings for the first 2,053 IDs
of the 8,188-ID engineering prompt directly to layer 3 (zero-based).
Time embedding, attention, publication and output writes, not binding
or the final KV dump. Against `09c3d71d`, control → candidate took
29.476 → 9.702 s; reversed order 9.543 vs 28.830 s. **67.0% less
mean time for this layer diagnostic**. All outputs and final KV bytes
matched in both orders. Not whole-model prefill or serving throughput.

- Separate layer growth: pressure refused and cancellation at publication
  preserved frontier 6,143, binding and ledger. Retry reproduced every
  output bit. The time guard stopped at 7,116 of 8,188 advances, with
  4,096 live KV bytes per token and zero remaining charge after release.
- Full model vs the same control: 127 state-only advances, terminal
  readout and first feedback. Both 248,320-logit vectors, decisions
  198/950 and 42 domains at 127/128/129 matched bitwise. Pressure,
  cancelled publication, retry and release passed.
- Gemma 4 E2B BF16 vs its prior column reader: four prompt IDs and
  one greedy step. Both 262,144-logit vectors and every KV row in
  all 15 domains matched. Pre-cancellation, source recheck and release passed.
- Synthetic BF16 vs one-thread PyTorch 2.14 AVX2: eight query heads,
  two KV heads, width 256. All QK dots, scores, probabilities and
  contexts exact for one query at 8,188/8,189/8,316 keys and masked
  calls with 2/6, 5/17 and 4/1,027 queries/keys.
- Isolated core, CPU, Gemma and Qwen library tests: 619 passed,
  13 ignored. Release CPU 151 passed/12 ignored; release
  `qwen_original_owned` 4/4 including both managed sources.
  All-target Clippy for these owners and the isolated source phase
  passed. No full workspace or GPU run.

The earlier 8,188-ID full-model attempt stopped before comparable
logits or state. The private FP8 limits (9,216 positions, 256 MiB
payload) do not prove admission or parity. See the completed replay below.

## Segmented 8K replay — 22 Dec

**Exact Rust and ordered PyTorch CPU replay through model-config EOS.**
L5 `d45c46bd` (implementation unchanged at `56bfb6d9`), cached Surogate
`1423a80c`, Rust release (`cpu,source-binding` without defaults).
Recreated the earlier attempt's 8,188 IDs from the 8K engineering
workload (request index 1, Base tokenizer). They matched the retained
input exactly. Each arm built its own state.
Private network, CPU only, 165 s hard cap per process. Independent
segments overlapped for correctness, not timing.

- Rust: `StateBridge::prefill_dynamic_fp8`, 2 GiB host ledger.
  Each restart reopens the verified snapshot and admits a complete
  state-only draft on a new model coordinator. Check the source,
  consumed IDs, frontier, all names, schemas, extents, finite words
  and EOF before publication. Payload charge follows the committed
  domains. This imports numerical values for the experiment, not a
  foreign `TaskSnapshot` or production persistence.
- PyTorch 2.14: one token per call, eager Transformers attention.
  Restore only its own cache, including every convolution tap.
  Check 48 cache tensors on reload; compare the same 42 numerical
  domains as before (three live taps, recurrence and interleaved KV).
- Bounded prefill and feedback control: compile only the ordered W8 dot with
  TorchInductor, contraction and unsafe math off. E4M3FN values fit
  exactly in FP16; widen before multiplication. Keep FP8 casts,
  8-lane reduction, group scales, group order and BF16 boundaries.
  Independent row work can use three threads. Cached grouped
  `conv1d` widens BF16 operands to FP32 and rounds the result back
  before activation. Compare directly with BF16 `conv1d` on the
  first four positions of each such segment and every 64 positions.
- Original single-thread eager vs compiled W8 prefill: all domains
  exact at 32, 64 and 128. Replaying positions 390–511 from the same
  PyTorch cache with and without explicit convolution widening matched
  all domains at 512. This is not an all-eager 8K run.

**Results on the 8,188-ID input:**

- Rust consumed the 8,187-ID prefix state-only. PyTorch resumed its
  own prefix from 7,116 in seven more segments. Neither arm used the
  other's state or decisions. From the final prompt token, all **106
  greedy choices and 26,321,920 finite FP32 logits** (106 × 248,320)
  matched bitwise through text-config EOS 248044. Both consumed 8,293
  IDs; EOS was selected but not fed back.
- All **42 domains** matched bitwise at 128, 512, 1,024, 2,048, 4,096,
  6,144, 8,187, 8,188, 8,189 and 8,293. Final numerical payload:
  **224,010,240 bytes**.
- From PyTorch's 8,187-token cache, the original single-thread eager control
  matched the compiled-dot run across 8,192: all eight choices, 1,986,560
  logits and all domains at 8,188 and 8,189. This branch stopped at eight
  decisions, not EOS.
- From their own states at 4,096, Rust and the original single-thread
  eager PyTorch control consumed the next 32 prompt IDs with readout.
  All 7,946,240 FP32 logits (32 × 248,320), 32 argmaxes and all 42
  domains at 4,097, 4,098 and 4,128 matched bitwise. This was
  teacher-forced, not greedy feedback.
- At 4,096 and 8,187 IDs, forced pressure left room for the next
  payload and both readout buffers but not scratch. Refusal and then
  cancellation of a prepared token left the root, binding and charges
  intact. The retry matched the cancelled readout bit for bit. The
  separate state-only path reached identical state at 4,128.
- All 23 state-only segments, the terminal and feedback run and the
  separate readout branch released state and source charges. This
  measures the host ledger, not RSS.

**Text protocol.** The workload used the checkpoint template with
`enable_thinking=false`. The approved native `QwenTokenizer` round-tripped
the rendered 38,835 bytes and reproduced all 8,188 IDs in raw mode.
Its chat renderer on the same user message produced the first 8,184
IDs only, omitting the empty thinking block (248068, 271, 248069, 271).

On the saved trace, tokenizer EOS 248046 (`<|im_end|>`) came at decision
104, then newline 198 and text-config EOS 248044 (`<|endoftext|>`) at
106. Decoding before each stop with special tokens skipped matched
Transformers: 103 IDs / 569 bytes vs 105 IDs / 570 bytes, one extra
newline. These are projections of the same sequence, not generation
on the shorter prompt or a serving result. Keep the diagnostic stop
distinct from any product policy.

No product, quality, device or speed claim from replay. No workspace
gate rerun on the unchanged implementation.

## Private SDK completion — 22 Dec

L5 CPU, same managed Surogate snapshot. The test-only
[adapter](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8.rs)
uses `Runtime::submit_task`, the sequential worker, approved native
tokenizer, `StateBridge` and the normal output presenter. One active
request, 512 configured positions. No public catalog, CLI, HTTP or chat route.
At this point `yoke` was a Linux dev dependency. It now retains the
same weight views in [private preparation](#verified-cpu-preparation--23-dec).

Independent one-thread eager PyTorch 2.14, ordered W8A8 as above.
Both sides used greedy feedback and **text-config** EOS 248044, not a
claim about default Transformers generation. Prompt IDs, non-stop
selections, decoded bytes and usage matched:

| Input | Prompt IDs | Completion IDs | Consumed | Output | Finish |
| --- | ---: | ---: | ---: | --- | --- |
| Raw `The capital of France is` | 5 | 6 | 10 | ` the capital of the country.` | length |
| `Reply with just the word Paris.` rendered by the original template, thinking off | 19 | 3 | 22 | `Paris\n` | stop |

- Both requests used raw mode. Implicit chat refused. The second
  prompt includes the empty thinking block. Selection 57590 emitted
  `Paris`, 248046 counted with no visible bytes, 198 emitted a newline.
  The readout selecting EOS committed, but EOS was not emitted,
  counted or fed back.
  Stream and terminal agreed. Neither case establishes answer quality.
- One 4 GiB host ledger: 15,991,063 bytes after process bootstrap and
  1,871,544,632 loaded. Under pressure the first draft needed 29,564,928
  bytes with 16,510,670 available. Refusal (503) committed no root.
  With pressure removed, cancelling after the first token returned
  499. Retry matched the reference. Shutdown drained a non-streaming
  request, released the model and refused new work. Dropping the final
  stream returned reservations to the bootstrap baseline.
- The cold release build hit 165 s; a warm retry passed. Narrowing the
  Linux dev dependency required another build, which hit the cap.
  With 16 codegen units for the SDK test crate only, the final build
  and run passed using unchanged CPU, model, engine, core and artifact
  libraries. Reproduce alone under private-network isolation:

```sh
CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=4 \
  cargo --config 'profile.release.package.zerogravity.codegen-units=16' \
  test --locked --offline --release -p zerogravity --lib \
  private_fp8_completion -- --ignored --test-threads=1
```

All 13 `scripts/check.sh` phases passed under private-network isolation
on the final dependency set. CPU, SDK and native protocol each passed
on a warm retry after the 165 s cap. The managed test above ran
separately; the workspace gate does not run it.

## Private SDK workloads — 23 Dec

Same managed checkpoint on L5 CPU. Test-only, 4 GiB host ledger, one
sequential worker, 2,048 configured positions. Generated eight prompts
per profile with `tools/serve-workloads.py` and passed the selected
rendered prompts verbatim as raw text. Output cap **12** rather than
128. No throughput, full-profile, chat, device or public route claim.

- `private_fp8_overlap`: requests 1 and 3 from `128-128.json`, 122 input
  IDs each. Both isolated streams matched independent eager PyTorch 2.14
  (ordered W8A8, three CPU threads) on all 12 IDs and decoded bytes.
  Both interleaved streams matched their isolated results through the
  length limit: 122 prompt, 12 completion and zero cached or reasoning
  tokens each; 266 committed roots total.
- After two observations each, both rows were still active. Each had
  consumed its own first prediction. The two runs sampled 247 combined
  commits and 2,201,358,191 reserved bytes vs 2,119,468,264 loaded.
  Those observations are not a peak or a fit threshold. This worker
  interleaves histories, not simultaneous drafts.
- In the second run, cancelling the first stream at that point returned
  terminal 499. The survivor retained every ID, byte, usage count and
  finish reason. Shutdown released the model and restored the process
  baseline (16,040,343 bytes). The earlier short completion, refusal and
  drain checks also passed at this setting.
- `private_fp8_longer_prompt`: request 5 from `1024-128.json`. One SDK
  request ran uninterrupted: 1,005 input IDs, 12 completion IDs,
  1,016 committed roots. The last prediction was not consumed.
  Stream, terminal and native full decode matched and shutdown returned
  to the same host baseline. Independent PyTorch matched all 12 greedy
  IDs and visible bytes. This compares completions, not every logit.
- The 1K control used the [ordered compiled dot](#segmented-8k-replay--22-dec)
  and resumed its own 48 cache tensors at 821 and 1,004. The first
  attempt failed before any save: initial convolution uses keyword
  arguments. Reran from zero with the native initial convolution,
  applying the checked widening only to cached steps.

All 13 isolated `scripts/check.sh` phases passed. CPU needed a warm
retry after the 165 s cap. The three ignored managed tests passed
separately.

Reproduce in the private CPU harness with the managed tokenizer and
a fresh ignored output directory. Build the SDK test library as above
with `--no-run`. Run each named test alone with `--ignored`,
`RAYON_NUM_THREADS=8` and eight physical cores. Keep the 165 s cap
per process.

```sh
python3 -B tools/serve-workloads.py --tokenizer "$snapshot/files" \
  --profiles 128:128 1024:128 --requests 8 --output "$ZEROGRAVITY_FP8_WORKLOADS"
```

## SDK host pressure — 23 Dec

`private_fp8_peer_pressure` used the [same worker and workload](#private-sdk-workloads--23-dec)
on L5. Run alone with four or eight physical cores and the same number
of Rayon threads. All byte counts below are host reservations, not RSS.
The 4 GiB ledger stayed fixed. A temporary lease left the stated
headroom **before** the lease's own inventory charge.

- **Load, 1,536 MiB headroom.** Tokenizer construction needed
  1,280,165,834 bytes; 947,698,946 / 699,825,730 remained on four /
  eight cores. Releasing the lease restored the bootstrap baseline.
  Loading on that same ledger then succeeded (1,871,545,768 /
  2,119,468,264 bytes including the worker).
- **Submission, 64 KiB.** The rendered Paris request needed 188,157
  bytes with 9,495 available. Synchronous 503 `host_budget`, no stream
  or counter change. Releasing the lease restored the loaded total.
- **First readout, 70 MiB.** Each request first completed alone under
  this pressure. Interleaving request 1 from `128-128.json` with Paris
  let both build state. Paris committed 18 prompt IDs. Its 19th needed
  31,993,856 bytes including two vocabulary buffers, with 31,408,167
  available. Its only event was 503 `resource_exhausted`. Two active
  requests, one failure, 151 model tokens and commits: 133 for the
  survivor plus 18 for Paris. No failed root was published.
- The 122-ID survivor matched its isolated stream through the 12-token
  limit. With **the same lease held**, retrying Paris after the survivor
  finished matched the isolated 19-input, three-output stop (`Paris\n`,
  22 commits). Both comparisons covered IDs, decoded bytes, usage and
  finish reason. Shutdown released the model and restored 15,991,063 /
  16,040,343 bootstrap bytes.

This checks refusal and recovery, not a minimum SDK budget or
simultaneous drafts. The [2 GiB experiment](#overlapping-8k-drafts--22-dec)
below used numerical coordinators, not the SDK.

All four ignored SDK tests passed separately on eight cores; the
pressure case also passed on four. All 13 isolated `scripts/check.sh`
phases passed. CPU needed one warm retry after the 165 s cap.

## Cold SDK fit — 23 Dec

**Before the [Split save correction](#eight-core-sdk-fit--23-dec),**
four cores served both short requests at 2 GiB. On eight cores,
tokenizer construction exceeded that budget before the model weights
loaded. Another 64 MiB let the same pair finish on eight cores.

L5, separate cold processes, managed Surogate checkpoint. Original
`ServingHost` from bootstrap through shutdown, no pressure lease.
Bytes reserved on that ledger, not RSS. “Live” is the observation
after two outputs per request, **not** a peak.

| Available cores / Rayon | MiB | Before constructor | With constructor | Loaded, two slots | Both live | After rollback or shutdown |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 / 4 | 2,048 | 678,903,381 | 1,959,069,215 | 1,871,545,768 | 1,953,435,695 | 15,991,063 |
| 8 / 8 | 2,048 | 926,825,877 | refused | — | — | 16,040,343 |
| 8 / 4 | 2,048 | 926,778,133 | refused | — | — | 15,992,599 |
| 8 / 8 | 2,112 | 926,825,877 | 2,206,991,711 | 2,119,468,264 | 2,201,358,191 | 16,040,343 |

- The constructor requested 1,280,165,834 bytes. At 2 GiB with eight
  cores and eight Rayon threads, only 1,220,657,771 remained: short
  by 59,508,063. Halving Rayon saved 47,744 bytes but left the approved
  regex inventory at eight pool stacks. Four available cores gave four
  stacks. The two-slot loaded total alone understates both startup
  and serving demand.
- In both admitted runs, [requests 1 and 3](#private-sdk-workloads--23-dec)
  matched the independent ordered PyTorch controls in isolation and
  their isolated streams when interleaved (122 input IDs, 12 outputs
  each, 266 commits). Both were active at 247 commits. Repeating with
  peer cancellation left the survivor unchanged. The worker interleaves
  histories; it does not run two drafts simultaneously.
- Separate four-core, 2 GiB run with one active slot: 1,871,544,632
  bytes loaded. The 1,005-ID input returned the same 12 output IDs
  and bytes as the earlier 4 GiB control. 1,016 commits; stream,
  terminal text and full decode agreed. Shutdown restored 15,991,063
  bytes. See [mixed-length requests](#mixed-length-sdk-requests--23-dec)
  for the separate run with a short peer.
- Reproduce with the [workload recipe](#private-sdk-workloads--23-dec).
  Set CPU affinity before process startup, `RAYON_NUM_THREADS` as above,
  and run each ignored test alone. `private_fp8_constructor_refusal`
  used 2 GiB here, then 1,920 MiB after the save correction. See
  [current rollback coverage](#split-reverse-cache-and-wider-sdk-fit--23-dec).
  `private_fp8_overlap` and `private_fp8_longer_prompt` read
  the test-only `ZEROGRAVITY_FP8_HOST_MIB` (default 4096). No public
  setting, lower bound on physical RAM or minimum serving budget.

The 4 GiB pressure and completion cases also passed on eight cores.
All 13 isolated `scripts/check.sh` phases passed, CPU on a warm
retry after the 165 s cap. Managed tests ran separately.

## Eight-core SDK fit — 23 Dec

**Eight physical cores, eight Rayon threads, 2 GiB from cold start.**
The same [two 122-ID requests](#cold-sdk-fit--23-dec) finished together.
On L5, regenerate the 128:128 prompts offline, set
`ZEROGRAVITY_FP8_HOST_MIB=2048`, use CPUs 0/2/4/6/8/10/12/14 and
run `private_fp8_overlap` alone in the serve-enabled release tests.
Private network, 165 s per process. Reservations, not RSS or peak samples.

- [Shared tokenizer bounds](../../../../crates/zerogravity-model-qwen35/src/tokenize/bounds.rs):
  the approved `fancy-regex` 0.14 Split program writes only start and
  end slots (instructions 3 and 59 of 61). The body has no slot writes,
  atomic groups or capturing delegates. Popping the lazy search branch
  removes the previous start before retry. The compiled-program test
  checks that structure. This applies to the verified Split, not a
  general two-slot assumption about arbitrary regex programs.
- Keep the million-branch stack with growth overlap (96,000,000 bytes),
  two live slots (16) and growth for two save deltas (128). The serialized
  VM reservation fell from 224,000,144 to **96,000,144 bytes** per
  verified tokenizer. Unverified full prompt scratch, all regex pool
  stacks, cache growth, constructor and original host owners unchanged.
- At 1,920 MiB, the constructor requested 1,280,165,834 bytes with
  798,825,877 already reserved. Only 1,214,440,043 remained. Refusal
  restored the 16,040,343-byte process baseline. The same
  constructor sum fits 2 GiB with 68,491,937 bytes to spare.
- Two-slot load: 1,991,468,384 bytes. After two outputs each:
  2,073,358,311 bytes, 247 commits. The earlier four-core 2 GiB and
  eight-core 2,112 MiB controls used 1,953,435,695 and 2,201,358,191
  bytes at that point. Both streams matched the isolated and independent
  controls through all 12 outputs (266 total commits). In a second pair
  cancellation preserved the survivor. Shutdown restored 16,040,343
  bytes. These are interleaved histories, not simultaneous drafts.

### HTTP and shared controls

- [HTTP pressure](#private-http-under-load--23-dec), same 2 GiB,
  on four and eight cores. Both reproduced the first-readout error
  and pre-stream 503 under pressure. Both completed the 122-ID peer
  unchanged and retried the shorter stream before releasing pressure.
  Each ended with 195 commits and the original host baseline.
- After release the original 7,680-token cap still worked on four
  cores. On eight the initial test expected success but received 503.
  The diagnostic rerun confirmed `host_budget`: the transport needed
  145,564,413 bytes with 100,352,144 available after earlier charges.
  On that same listener a 3,072-token cap returned the same `Paris\n`
  and usage (19 + 3). **Not** a successful 7,680-cap retry on eight
  cores. No implicit cap reduction or fallback in the worker.
  See [full-cap recovery](#large-output-reservations--23-dec) below.
- Eight-core startup rollback, retry, raw JSON and streams, chat and
  realtime refusals, disconnect and shutdown passed. The initial
  discovery assertion compared elapsed load time at two instants (0
  and 5 ms); the test now checks monotonic time and exact model facts.
- Full 16-thread mask: approved tokenizer, owner credits, population,
  alias cancellation and GGUF SDK/HTTP lifecycle passed. The 1 GiB
  retained-inventory refusal exposed a stale string-based test. It
  now checks typed 503 `resource_exhausted`, the original owner and
  requested versus available bytes. No change to error mapping.
  Shared Split accounting also applies to Qwen4's identical approved
  regex; no Qwen4 weights or physical GPU execution tested here.
- Serve-enabled Clippy passed. Rebuilt and traced the [ordinary CPU
  commands](#cpu-product-eligibility--23-dec) on eight cores. Both
  exited 2 with empty stdout, only manifest reads in the model cache
  and no bind, listen or connect.
- All 13 isolated `scripts/check.sh` phases passed. The CPU suite
  completed on unchanged sources after two 165 s interruptions.
  GPU feature checks only; no physical device run.

## Large output reservations — 23 Dec

**The original 7,680-token cap passed on four and eight cores at
2 GiB after releasing pressure.** Both JSON and ordinary SSE returned
`Paris\n` (19 input, three output, stop). This checks admission and
early completion, **not** generation of 7,680 tokens or peak RSS.

- [Verified ByteLevel](../../../../crates/zerogravity-model-qwen35/src/tokenize/bounds.rs):
  each ASCII symbol contributes one byte. A mapped non-ASCII byte
  uses at least two bytes of vocabulary spelling and contributes at
  most three after lossy UTF-8. Unmapped entries retain their valid
  spelling. Thus an entry of at most 256 bytes contributes at most
  384 decoded bytes, even across token boundaries. The decoder,
  generic sidecar allowance and token limits are unchanged.
- [Router](../../../../crates/zerogravity-engine/src/router/dispatch.rs):
  reserve growing IDs, decoded and staged prefixes, disjoint deltas,
  JSON projections, escaping, serializer growth and fixed framing.
  The 24 bytes per decoded byte cover six plain copies and three
  lengths of JSON with up to sixfold escaping. The 64 KiB fixed
  allowance includes [HTTP/1 queue](../../../../crates/zerogravity-serving/src/http/transport.rs)
  framing (16 buffers, up to 512 non-payload bytes per chunk before
  growth). Only observed requests add the trace and metrics response.
  The worker and receipt still share one charge; queued HTTP buffers
  retain the receipt. No discount for early EOS.
- Paris at cap 7,680: **101,169,970 fewer bytes reserved**. Other
  tokenizers retain their own width; small traced requests can cost
  more with explicit framing.

| Host reservation (bytes) | Before | After |
| --- | ---: | ---: |
| Prompt IDs and full-prefix decode | 55,486,616 | 28,943,000 |
| Ordinary transport | 145,564,413 | 70,938,059 |

New transport: `65,536 + 7,680 × (24 × 384 + 12)` plus 1,483 for the
lease, two bytes more than the prompt lease (`event-transport` vs
`prompt-tokens`).

[Pressure test](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8/http.rs):
same [private listener and workload](#private-http-under-load--23-dec),
CPUs 6/8/10/12 or 0/2/4/6/8/10/12/14 with matching Rayon threads.
Run each ignored case alone. Release SDK build passed on a warm
retry after the 165 s guard.

- Both masks, 70 MiB left: first readout needed 31,993,856 bytes
  with 31,252,887 available. The open stream reported
  `resource_exhausted` without tokens or usage. The large request
  then needed 28,943,000 bytes with 22,124,654 available and returned
  HTTP 503 `host_budget` before streaming. The 122-ID peer matched
  all 12 control IDs and bytes. The short retry needed only peer
  retirement; after pressure release both large requests passed.
- At the same cap, requesting IDs returned HTTP 400
  `token_metrics_capacity` without scheduling. A 512-token cap
  returned all three IDs, including the hidden delimiter. Each run:
  239 commits, one expected worker failure, zero cancellations.
  Shutdown restored 15,991,063 / 16,040,343 bytes respectively.
- Eight-core discovery, raw JSON and SSE, disconnect and shutdown
  cancellation passed. Approved-source release tests decoded every
  Base vocabulary and added-token ID. Shared admission, population,
  cancellation, host refusal and GGUF SDK/HTTP lifetime checks passed.
  Serve-enabled SDK Clippy passed. Rebuilt offline CPU `run` and
  `serve` refused with exit 2. Descriptor-resolved traces showed only
  manifest reads in the model cache and no bind, listen or connect.
- Separate observed SDK request at 2 GiB on eight cores:
  [whitepaper offset 640](#raw-continuations--23-dec), 64 input IDs,
  64 actual output IDs, length finish, 127 consumed. Stream, terminal,
  native and external decodes agreed on all 268 bytes. Shutdown
  restored 16,040,343 bytes. Not a long HTTP or quality result.
- The CPU suite exercised the full 16,384-token presenter with a
  test tokenizer. Blocked delivery, UTF-8, cancellation and the
  512-record boundary passed separately. Three CLI tests first
  saw the serve-enabled executable built for tracing, not their own
  feature set. The complete CPU phase passed unchanged with exclusive
  use of the debug output path. Serialize these builds.
- All 13 isolated `scripts/check.sh` phases passed. Native protocol
  passed on a warm retry after the 165 s guard. GPU feature checks
  only; no physical GPU execution.

## Sustained HTTP output — 23 Dec

[Managed HTTP tests](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8/http.rs),
L5 CPU, 2 GiB from startup, one sequential worker, two active slots,
2,048 context. Use the [release SDK build](#private-sdk-completion--22-dec)
with `--features serve --no-run` in place of the test filter and arguments.
Run each ignored test alone with `--nocapture` on [eight physical cores](#eight-core-sdk-fit--23-dec)
and eight Rayon threads, private network, 165 s per process.
Raw [whitepaper IDs 640..704](#raw-continuations--23-dec), no template.
Ordinary JSON and SSE request neither IDs nor token metrics.

- `private_fp8_http_sustained`: the isolated SDK observed 128 IDs.
  Streamed, terminal and native decoded text agreed. Ordinary JSON
  and SSE matched all 528 bytes, uncached usage (64 + 128) and
  `length`. Each consumed 191 IDs: no feedback of the last prediction.
- After 32 visible SSE deltas, the short Paris peer completed
  (19 + 3, `stop`) before the long response. Its three observed
  IDs included the hidden delimiter. The long request advanced
  another 24 commits during the short one. Total: 595 commits,
  387 generated tokens, no failures or cancellations.
- `private_fp8_http_long_stream`: two ordinary streams matched
  delta for delta through 32. Disconnected one with both active.
  The survivor delivered **576 visible deltas**, 2,336 bytes, usage
  64 + 576, `length` and `[DONE]`. One cancellation, no failure.
  Of 735 commits, 639 were for the survivor and 96 for the cancelled
  request. The latter can vary with disconnect timing. The test
  listener allowed 256 KiB instead of 64 KiB on the wire to include
  all chunk and SSE framing; the host budget did not change.
- `private_fp8_http_long_json`: 64 + 576, `length`, 639 commits.
  Separate processes kept each case within the guard (112 s for JSON,
  120 s for SSE with cancellation). Parsed the strings after `JSON 576:`
  and `SSE 576:`. All 2,336 UTF-8 bytes matched, including the entire
  `SDK 128:` prefix. Both texts round-tripped through the
  checkpoint tokenizer as 576 IDs. That is not a generated-ID trace.
  The same title appeared 16 times before an incomplete section 24.
  **Delivery evidence, not answer quality or a 7,680-token run.**

The short `private_fp8_http` regression also passed, including discovery,
raw-only refusals, disconnect and shutdown. All four processes released
the model and returned to 16,040,343 reserved host bytes. Serve-enabled
SDK Clippy and all 13 isolated `scripts/check.sh` phases passed. GPU
feature checks only. No production or public selection change.

## Mixed-length SDK requests — 23 Dec

**One 2 GiB CPU worker served both requests.** The 122-ID request
finished while the worker was still reading the 1,005-ID prompt.
Cancelling that prefill in a separate run left the short result intact.

- L5, managed Surogate. Reuse the [SDK workloads and isolated
  controls](#private-sdk-workloads--23-dec): request 5 from
  `1024-128.json`, then request 1 from `128-128.json`, raw rendered
  prompts, 12 outputs each. Release tests in
  `crates/zerogravity/src/builtins/text/tests/dynamic_fp8.rs`.
  Run each alone on CPUs 6/8/10/12 with `RAYON_NUM_THREADS=4`,
  `ZEROGRAVITY_FP8_HOST_MIB=2048`, two active slots, no pressure lease.
- Both runs sampled two active requests after the second short output:
  247 combined commits, 1,953,484,718 host bytes reserved vs
  1,871,545,768 loaded. The total exceeds the short request's entire
  133 commits but is below the longer prompt length. This proves
  overlap during prefill, not simultaneous drafts. These samples are
  not peak usage or RSS.
- `private_fp8_mixed_lengths`: at short completion, subtracting its
  122 prompt and 11 feedback IDs left **134** committed long prompt
  IDs. Both streams matched their isolated controls on all IDs, text,
  usage and length stops. **1,149** model tokens and commits
  (133 + 1,016). The test finished in 156.39 s under the 165 s cap.
- `private_fp8_cancel_prefill`: terminal 499 on the longer request
  with two short outputs observed. The short stream completed unchanged.
  **257** model tokens and commits (124 before cancellation on the
  longer request + 133 on the shorter one).
  No worker failures. Tests check progress and accounting, not an
  exact scheduling offset.
- Both shutdowns released the model and restored 15,991,063 reserved
  bytes. Rechecked the isolated 1,005-ID stream before the test change
  and the short pair including cancellation afterward. Reused the
  earlier ordered PyTorch comparisons. No production or routing change.

All 13 `scripts/check.sh` phases passed under private-network isolation.
The CPU phase hit the 165 s cap and passed on a warm retry. The
managed tests above ran separately. No physical GPU run.

## CPU product eligibility — 23 Dec

**Not eligible for ordinary CPU run or serve.** Both reject the managed
Surogate snapshot at source selection, before opening any model payload.
Neither command reached model memory admission or FP8 arithmetic.

L5 at `f225b165`, private network, four cores, 165 s per process.
No GPU or acquisition features. Set `fp8=sha256:<digest>` using
`SNAPSHOT` from the [private adapter](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8.rs).
The control was a local Unsloth 0.8B Q4_K_M with official 0.8B
config and tokenizer alongside. Verified both sets of weights and
sidecars against their manifests separately from the CLI observations.

```sh
cargo build --locked --offline -p zerogravity-cli --bin zerogravity \
  --no-default-features --features cpu,model-qwen35,serve
target/debug/zerogravity --offline run "$fp8" --backend cpu --raw \
  --prompt "The capital of France is" --max-tokens 6 --context 2048
target/debug/zerogravity --offline serve --model "fp8=$fp8" \
  --backend cpu --listen 127.0.0.1:0
```

- Run: exit 2, `unsupported`. Serve: exit 2, `unsupported_source_route`
  (400 in the CLI error, **not** an HTTP response). Both report:
  “Original Safetensors payloads require a supported original-source
  route; this is not a GGUF source”. Adding `--model "local=$gguf"`
  **before** the FP8 declaration rejected the entire set.
- `strace -f` on the three refusals showed the selected manifest, no
  model weights or sidecar opens, no file opens for writing and no
  bind, listen or connect. All three had empty stdout. No conversion,
  fallback or partial publication. A service startup log precedes
  preparation; it does not mean a listener started.
- Substituting the local GGUF in the run command opened all three
  files and generated six tokens from five. Separately the release
  [private FP8 completion](#private-sdk-completion--22-dec) passed
  the same raw prompt, natural stop case, pressure, cancellation,
  retry and shutdown. The existing CLI test
  `source_layout_refusals_are_not_reported_as_corruption` passed.
  No implementation change; the previous workspace gate applies.

### Why the private worker is not a product loader

- **Selection.** `loading::source::select_model_in` resolves the
  exact manifest, but this derivative is not an original Qwen
  inventory entry. Run reaches `run::cpu::Plan` → `CachedGguf::resolve`;
  serve reaches `loading::cached_route` before choosing a worker.
  Both call `SourceLayout::single_gguf_refusal`. Adding the digest to
  the indexed Qwen inventory would select original GPU policy, not
  CPU W8A8. Keep GGUF and original-source checks intact.
- **Preparation.** [Private CPU preparation](#verified-cpu-preparation--23-dec)
  consumes an already approved single-file snapshot. Neither run nor
  serve selects it. The [private SDK loader](#private-worker-startup--23-dec)
  now starts the worker. Tests supply the approved digest and limits.
- **Execution.** Direct `CpuPlanned` and declared CPU loads both use
  GGUF sessions. The private `Executor` now uses the
  [Qwen session](#model-owned-session--23-dec) on the existing
  sequential worker via `Router::with_executor`. Neither the test's
  2,048 positions nor the diagnostic state ceiling guarantees a fit.
- **Protocol.** Require raw input, model EOS 248044 and a counted
  but hidden 248046. Preserve refusal of implicit chat, including
  the CLI's non-raw default. Do not inherit GGUF's chat or realtime
  capabilities. Public registration, mixed route sets and device
  support remain unqualified.

## Model-owned session — 23 Dec

[DynamicFp8Session](../../../../crates/zerogravity-model-qwen35/src/reference/session.rs)
owns one source-bound `TaskCoordinator` per request. Each turn consumes
one prompt ID at the committed frontier or the last selected ID.
Intermediate prompt commits are state-only. The final prompt and
feedback steps use the existing ordered W8A8 math and full readout.
Greedy selection becomes visible only after cancellable publication.
Model EOS cannot be fed back. The [SDK adapter](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8.rs)
still owns test setup, not the model's token decisions.

L5 managed Surogate, isolated release tests on CPUs 6/8/10/12, four
Rayon threads, 165 s cap per process. Reused the ordered controls.

- `qwen_original_owned` FP8 case: four prompt commits without feedback,
  then the tied readout selected 279. Cancelled decode preserved the
  binding, selection and host reservations. Retry selected 6511 at
  frontier six. Dropping the session released its charges.
- [Private completion](#private-sdk-completion--22-dec): both raw
  outputs matched, including the counted but hidden 248046 and
  unbilled model stop. Chat refusal and active cancellation passed.
  [Peer pressure](#sdk-host-pressure--23-dec): first readout refused
  after 18 commits, survivor unchanged, retry returned `Paris\n`
  under the same pressure.
- [Mixed lengths](#mixed-length-sdk-requests--23-dec), 2 GiB:
  short finished at 134 long prompt commits. Both matched isolated
  controls (1,149 commits total). Cancelling long prefill after 124
  commits preserved the short result (257 total). Two slots reserved
  1,871,545,784 bytes loaded, 16 more than before. All four SDK
  tests returned to 15,991,063 bytes.
- Rebuilt and traced the [offline commands](#cpu-product-eligibility--23-dec).
  Both exited 2 with empty stdout. Only manifests opened in the
  model cache. No bind, listen or connect. No public route or GPU run.

All 13 isolated `scripts/check.sh` phases passed. The CPU phase hit
the 165 s cap and passed on a warm retry with unchanged source.
The managed tests ran separately.

## Verified CPU preparation — 23 Dec

[Linux preparation](../../../../crates/zerogravity/src/builtins/text/original_cpu.rs)
takes the caller's approved manifest SHA-256, `SnapshotLease`, host,
alias and context. The manifest binds the component hashes. The
[fixture](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8.rs)
retains the expected snapshot, config and weight digests.

- Require one unindexed weight. Match `model.safetensors`, `config.json`
  and `tokenizer.json` by path **and** role among one weight, three
  configs and three tokenizer entries. Read verified bytes from the
  same lease. `CpuSource::bind_dynamic_fp8` still checks geometry,
  dynamic activation scaling and BF16 exceptions.
- Keep the once-bound views with the original `SourceWeights` via
  `yoke` (Linux Qwen dependency). The tokenizer retains its own charges.
  The approved Base vocabulary must fit the model. Require a single
  text-config EOS matching `<|endoftext|>`, not `<|im_end|>`.
  No fixture IDs, implicit chat or public registration in preparation.

L5, private network, 165 s per process. Same release workloads and
four cores unless noted. Reused the ordered reference outputs.

- Role test rejected another weight, a mislabelled tokenizer and
  missing config despite alternative sidecars. All three
  `qwen_original_owned` cases passed. `private_fp8_source_refusal`
  refused the file digest as snapshot authority and zero context
  after binding. Both restored host totals.
- [Completion](#private-sdk-completion--22-dec) matched both outputs,
  stop behavior and usage. [Peer pressure](#sdk-host-pressure--23-dec)
  preserved the survivor and exact retry. Eight-core 2 GiB startup
  still refused tokenizer construction and restored 16,040,343 bytes.
- [Mixed lengths](#mixed-length-sdk-requests--23-dec) under 2 GiB:
  1,871,545,808 bytes loaded for two slots (+24). Both outputs matched
  after 1,149 commits. Separate prefill cancellation at 124 long IDs
  left the short output unchanged. Both returned to 15,991,063 bytes.
- Rebuilt and traced [offline run and serve](#cpu-product-eligibility--23-dec).
  Exit 2, empty stdout, only manifests opened in the model cache, no
  bind, listen or connect. No public routing change or device run.

All 13 isolated `scripts/check.sh` phases passed. CPU hit the 165 s
cap and passed on a warm retry with unchanged source. The six
managed SDK cases ran separately. Workload generation used the
installed Python 3.12 with the existing reference packages because
the venv interpreter symlink was stale.

## Private worker startup — 23 Dec

[Linux SDK loader](../../../../crates/zerogravity/src/builtins/text/original_cpu.rs):
caller alias, cache, approved snapshot digest, `TextConfig` and
cancellation flag. Validate runtime and worker limits before source
IO. Open the snapshot cancellably. Admit global Rayon, tokenizer,
weights and scheduler against the same host ledger. One sequential
worker uses the existing Qwen session. Only tests call this loader.

- [Runtime](../../../../crates/zerogravity-engine/src/runtime.rs)
  checks cancellation before loading and under the lifecycle lock
  before publishing the router. Rejected workers retire outside
  the lock before the load slot reopens. Cancellation is cooperative:
  individual tokenizer construction, weight copy and binding calls
  need not stop mid-operation.
- [Managed tests](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8.rs):
  L5 CPU, isolated release processes, 165 s each. Four cores unless
  noted. Same Surogate snapshot and prior ordered output controls.
- `private_fp8_startup`, 2 GiB: pre-cancellation (499) and excess
  active slots left the cold ledger unchanged. Context 9,217 failed
  after binding. No scheduler published. Retry on the same runtime
  registered only `raw-base` with 64 context, six output and one
  pending. Duplicate startup refused. The rendered prompt returned
  `Paris\n`, IDs 57590, 248046, 198, stop. After both late refusal and
  shutdown: 15,991,066 bytes reserved, zero serving bytes.
- Source refusal, both [raw completions](#private-sdk-completion--22-dec),
  [peer pressure and retry](#sdk-host-pressure--23-dec), and eight-core
  2 GiB constructor refusal passed. Under 2 GiB on four cores the two
  122-ID streams matched isolated results, including the survivor
  after cancellation. The [mixed pair](#mixed-length-sdk-requests--23-dec)
  matched at 1,149 commits. Separate cancellation at 124 long prompt
  IDs preserved the short stream. All three runs returned to
  15,991,063 reserved bytes.
- Rebuilt and traced [offline run and serve](#cpu-product-eligibility--23-dec):
  exit 2, empty stdout, only manifests opened in the model cache,
  no bind, listen or connect. No FP8 HTTP or device claim.

All 13 isolated `scripts/check.sh` phases passed. CPU and native
protocol hit the 165 s cap and passed on warm retries. The engine
lifecycle test cancelled an already started, model-free worker before
publication and verified release and retry. The eight managed SDK
cases ran separately.

## Private loopback completions — 23 Dec

[Managed HTTP test](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8/http.rs):
L5, original Surogate snapshot, four cores (6/8/10/12), four Rayon
threads, 165 s per process. Use the [SDK release test](#private-sdk-completion--22-dec)
with `--features serve` and filter `private_fp8_http`. Run alone in
the private network namespace with its loopback up. The private loader
and `Runtime::server` share one sequential worker, two active slots
and a 2 GiB host budget. Bind only `127.0.0.1:0`.

- `/v1/completions`: ordinary JSON and streamed responses matched
  the [direct SDK controls](#private-sdk-completion--22-dec) on text,
  finish reason and usage. Cached and reasoning counts were zero.
  With per-request metrics enabled, both full streams also matched
  every expected token ID, then finish, usage and one `[DONE]`.
- Raw prefix: `" the capital of the country."`, length, 5 prompt +
  6 completion. Rendered Base input: `Paris\n`, stop, 19 + 3.
  Token 248046 added no bytes but counted. Model EOS did not count.
  The two delivery modes together committed 20 and 44 roots respectively.
  `/v1/chat/completions` returned 400 `raw_only` before any worker step.
- Two active requests at the first raw output in each pair. Disconnecting
  the raw client preserved the rendered HTTP stream. Stopping and joining
  the listener cancelled its raw stream but the direct SDK request
  completed unchanged. Two cancellations, no worker failures.
  Terminal delivery can precede active-row destruction. Runtime shutdown
  joined the worker, released the model and restored 15,991,063 host bytes.
- The separate `private_fp8_completion` control and tiny GGUF
  `source_bound_sdk_http_lifecycle` passed. Updated stale GGUF assertions
  for live config conflicts, cancellation terminals and detailed usage.
  Rebuilt and traced [offline run and serve](#cpu-product-eligibility--23-dec):
  both exited 2 with empty stdout, only manifests opened in the model
  cache, no bind, listen or connect. No public selection or device change.

All 13 isolated `scripts/check.sh` phases passed on the first attempt.
The three release cases above ran separately. Earlier test assertions
omitted usage details and sampled the active count before retirement.
No runtime changes were needed.

## Private HTTP under load — 23 Dec

L5, same [private loopback](#private-loopback-completions--23-dec)
and [rendered SDK controls](#private-sdk-workloads--23-dec), four
cores, 165 s per release process. Regenerated both workload files
offline with the managed tokenizer. Use `--features serve`, run
each ignored test alone. One sequential CPU worker, 2 GiB including
ingress, 8 KiB request body and 64 KiB wire output limits. No public
route or device change. Host figures are reservations, not RSS.

- `private_fp8_http_longer_prompt`: request 5 from `1024-128.json`,
  4,405 prompt bytes, 1,005 input IDs. All 12 output IDs and text
  matched the direct SDK and prior ordered PyTorch control. Length
  stop, 1,017 tokens in usage, 1,016 commits. No failure or
  cancellation. Test finished in 140.15 s. Not a 128-output run.
- `private_fp8_http_pressure`: two active slots, context 8,192.
  Leave 70 MiB after listener startup, before the pressure lease's
  own charge. Start request 1 from `128-128.json` (122 IDs) and
  the rendered Paris prompt. Both clients request streaming.
  - **After HTTP 200:** Paris (cap 6) committed 18 prompt IDs.
    First readout needed 31,993,856 bytes with 31,235,879 available.
    One SSE `resource_exhausted` error, then `[DONE]`. No token,
    usage or successful finish. The SDK observer recorded status 503.
  - **Before streaming:** while the survivor was active, the same
    prompt with a 7,680-token output cap and no token metrics returned
    JSON 503 `host_budget`. Admission needed 55,486,616 bytes with
    22,091,982 available. No additional worker failure or commit.
  - The survivor matched all 12 SDK control IDs, text, usage and
    length stop. 151 commits (133 + 18). With pressure unchanged,
    retrying the failed stream after the peer finished returned
    `Paris\n`. Released the temporary lease and retried the larger
    request on the same listener. Its ordinary stream emitted the
    same text without token IDs. Both stopped at 19 prompt + 3
    completion, not at the cap. 195 commits total, one worker failure
    and no cancellations.
- The short HTTP and disconnect regression also passed. All three
  runs released the model and restored 15,991,063 host bytes.
  Serve-enabled SDK Clippy passed. Rebuilt and traced [offline run
  and serve](#cpu-product-eligibility--23-dec): both exited 2 with
  empty stdout, only manifests opened in the model cache and no
  bind, listen or connect.

All 13 isolated `scripts/check.sh` phases passed on the first attempt.
The three managed HTTP tests ran separately. GPU checks were compile
and source-only, not physical execution.

## Private CPU capabilities — 23 Dec

L5, managed Surogate. Same [private loopback](#private-loopback-completions--23-dec)
and release controls. Run each ignored test alone on four cores with
`--features serve`, private networking and the 165 s guard.

- [FP8 preparation](../../../../crates/zerogravity/src/builtins/text/original_cpu.rs)
  charges the retained snapshot digest to the model. The
  [source lease](../../../../crates/zerogravity-artifacts/src/source_weights.rs)
  reported **1,210,453,448 bytes** for weights and directory, not
  the wrapper, tokenizer, worker, session or RSS. After dropping
  the cache lease, `private_fp8_source_refusal` checked the enclosing
  digest, component bindings and source reservation. Wrong digest,
  invalid context, rollback and final release passed.
- [Direct CPU reporting](../../../../crates/zerogravity/src/builtins/text/cpu.rs)
  is shared with GGUF. `source_bound_sdk_http_lifecycle` passed on
  the GGUF control. For FP8, the SDK catalog matched the live owner
  and `/health`: one Qwen3.5 SafeTensors snapshot, vocabulary 248,320,
  native CPU on all 24 layers, no prefix sharing, chat or realtime.
  No authenticated remote revision, prepared program, numerical
  profile, session memory bound or resident policy was reported.
- [`private_fp8_http`](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8/http.rs)
  checked model list and detail against the scheduler (2,048 context,
  six output tokens) under 2 GiB. Chat Completions, Responses and
  Responses input-token counting with a user message returned HTTP
  400 `raw_only`. A valid realtime upgrade returned 404
  `model_not_found`. Zero scheduler attempts before raw generation.
  Both JSON and streaming controls, disconnect and shutdown passed.
- Repeated the [pressure case](#private-http-under-load--23-dec).
  Both refusals, the survivor and two retries matched, 195 commits.
  Both HTTP tests released the model and restored 15,991,063 host
  bytes. The prior 1,005-ID result was not remeasured.

Serve-enabled SDK Clippy passed. Rebuilt and traced [offline CPU run
and serve](#cpu-product-eligibility--23-dec). Both returned status 2
with empty stdout. Only manifests opened in the model cache. No bind,
listen or connect.

All 13 isolated `scripts/check.sh` phases passed. After the 165 s
guard, GPU feature checks needed two warm retries and CPU, CPU product
and native protocol one each. No physical GPU execution.

## Overlapping 8K drafts — 22 Dec

Separate Rust CPU fit check, same source and 2 GiB host ledger.
Two independent coordinators re-admitted roots from the same prompt.
The first held its draft while the second requested admission. No
artificial pressure.

- At 7,824 + 8,064 consumed IDs both drafts fit. The second requested
  288,626,928 bytes with 291,668,536 available. After scratch release
  both drafts and prior roots held 2,076,208,584 bytes including source.
- At 8,064 + 8,064 the second request had only 279,872,056 bytes free.
  It refused without changing either root, binding or charge. After
  publishing the first and releasing its output, **one byte** retained
  from its prior root still pinned 218,382,336 bytes. The second request
  refused again with 281,858,616 free.
- Dropping that slice let the second request advance while the first
  remained live. All 248,320 logits and 42 domains at 8,065 matched the
  fitting pair's second request bitwise. Each root released its own
  charge; dropping the shared source returned the ledger to zero.

Overlapping lifetimes, not parallel compute, RSS or a general fit guarantee.

## BF16 quality comparison — 17 Dec

L5, cached `Qwen/Qwen3.5-0.8B@2fc06364` as the BF16 control, not a claim
that it is the exact published FP8 parent. The original and derivative
have byte-identical tokenizers. The 134 retained BF16 text tensors match
exactly; all 36 original F32 tensors match after rounding to BF16. Using
published block scales to quantize sampled official weights reproduced
5,397/5,400 values across all 150 FP8 matrices. The comparison includes
checkpoint encoding and runtime arithmetic; it does not isolate W8A8.

One raw excerpt from `tools/serve-workloads/engineering.md`, no chat framing.
One-thread eager PyTorch CPU retained the original source dtypes; Rust used
the private ordered W8A8 path. Both consumed the same fixed IDs and scored
512 next-token targets after a 64-token starting history. The existing
`tools/model-correctness/accuracy.py` measured 127,139,840 full-vocabulary
logit pairs. FP8 source and state charges returned to zero.

| Metric | Result |
| --- | ---: |
| BF16 → FP8 mean NLL (nats) | 3.793507 → 3.804071 (+0.010564) |
| BF16 → FP8 perplexity | 44.4119 → 44.8835 (+1.06%) |
| BF16 → FP8 KL, mean / max | 0.012709 / 0.128682 |
| Same top choice | 473/512 (92.4%) |

Initial reference startup failed before scoring because meta initialization
left an unmaterialized rotary buffer. Normal CPU construction fixed it and
the isolated rerun completed both arms. Single-excerpt observation, no
acceptance threshold, answer-quality, vendor parity or performance claim.

## Additional BF16 samples — 22 Dec

Same cached control and metric as above, L5 CPU, private network.
Both tokenizers agreed on each complete file at `56bfb6d9` without
extra special tokens. Both arms scored tokens 65–192 (one-based) on the
preceding 64–191 IDs, no template or generated feedback. Single-thread
eager PyTorch kept the original 284 BF16 and 36 F32 text tensors and
resumed only its own cache. Private Rust W8A8 released all host charges
after each excerpt. Each process stayed within 165 s.

| Input (128 targets each) | BF16 → FP8 perplexity | Change | Mean KL | Same top choice |
| --- | ---: | ---: | ---: | ---: |
| `docs/WHITEPAPER.md` | 70.3488 → 71.6421 | +1.84% | 0.010573 | 122 |
| `crates/zerogravity-core/src/state.rs` | 6.8538 → 6.9835 | +1.89% | 0.011274 | 122 |
| `LICENSE` | 1.0102 → 1.0140 | +0.37% | 0.003576 | 128 |

Across **95,354,880** full-vocabulary logit pairs, mean NLL rose from
2.062813 to 2.076380 nats (perplexity 7.8681 → 7.9755, +1.37%).
Mean/max BF16 → FP8 KL: 0.008474 / 0.123418. Top choices agreed on
372/384; both predicted 245 targets correctly, including all 128
license tokens. The predictable license text lowers the pooled result.
Keep the 512-target comparison separate. No general quality threshold.

## Raw continuations — 23 Dec

**FP8 and BF16 produced identical continuations on two of eight
prefixes. Neither reproduced a full source suffix.** Both repeated
text, including in the two cases where they agreed. This small sample
does not establish answer quality, code correctness or the effect of
quantization alone.

- L5 CPU, same [official control and derivative](#bf16-quality-comparison--17-dec).
  Checked weights and configs against the managed manifests. Both
  copies of `tokenizer.json` were byte-identical.
  At `9836bcb2`, tokenize `docs/WHITEPAPER.md` and
  `crates/zerogravity-core/src/state.rs` without special tokens.
  Use zero-based offsets **128, 384, 640, 896** in each file. Decode
  64 IDs as the raw prefix and keep the next 64 aside. Check both
  tokenizers on the full file and round-trip the prefixes. No template.
- Both arms reset state for every prefix, consumed one ID per step,
  and fed back only their own greedy selections until model EOS
  (248044) or 64 outputs. All 16 runs reached the cap, consuming 127
  IDs each. No EOS, reference suffix or final prediction was fed back.
- BF16: eager Transformers 5.20.2, PyTorch 2.14 CPU, one thread.
  Loaded the official text model strictly at source precision (284
  BF16, 36 F32 tensors). Tied embedding readout, finite logits.
- FP8: run `private_fp8_raw_continuations` alone in the [release SDK
  harness](#private-sdk-workloads--23-dec) per file, four physical
  cores, four Rayon threads, `ZEROGRAVITY_FP8_HOST_MIB=2048`. Supply
  `$ZEROGRAVITY_FP8_WORKLOADS/raw.json` with a `requests` array of
  `prompt` strings and matching `input_ids` arrays. Each raw prefix
  matched native tokenization. Streamed, terminal, native and external
  decodes agreed. Each request reported 64 input and 64 completion
  tokens, zero cached or reasoning tokens, 127 commits. Both workers
  shut down and returned to 15,991,063 host bytes.

| Four samples each | Source LCS, BF16 / FP8 | Repeated four-token windows, source / BF16 / FP8 |
| --- | ---: | ---: |
| Whitepaper | 47 / 44 | 1 / 87 / 41 |
| Rust | 105 / 106 | 15 / 66 / 93 |

- LCS sums the longest common subsequence of token IDs with each
  source suffix (256 possible per row, gaps allowed). Repetition
  counts overlapping four-token windows after their first occurrence
  **within the same suffix** (244 windows per row). Lower repetition
  in prose did not carry over to Rust.
- Each model matched the same number of initial source tokens on
  every case: 0/1/12/0 for prose, 1/1/2/4 for Rust. The models agreed
  with each other for 11/4/64/9 and 64/4/12/4 tokens respectively.
  Unlike the [fixed-history comparison](#additional-bf16-samples--22-dec),
  later predictions can condition on different text.
- At whitepaper offset 640 both repeated the same section title
  instead of advancing the contents. At Rust offset 384 FP8 repeated
  the same field declaration; BF16 cycled through field names too.
  Different wording need not be wrong; shared output need not be good.

The five earlier managed SDK tests also passed, including natural stop,
peer cancellation, pressure and the 1,005-ID input. All 13 isolated
`scripts/check.sh` phases passed. CPU needed one warm retry after the
165 s cap. The managed tests ran separately.

## Longer raw context — 23 Dec

**Tripling the input did not reliably reduce repetition.** FP8 repeated
more on the whitepaper and slightly less on Rust. BF16 moved in the
opposite direction on each file. At every boundary, both models
first diverged from the source at the same token as before.

- Reused the [64-ID results and definitions](#raw-continuations--23-dec).
  The whitepaper and Rust source were unchanged at `ef45a4f1`.
  Start at token offsets 0, 256, 512 and 768 in each file.
  The same held-out 64 tokens begin at zero-based
  boundaries **192, 448, 704, 960**. Each new 192-ID input ended
  with the exact earlier 64-ID prefix. Both checkpoint tokenizers
  agreed; only the prefix went to inference.
- Same L5 CPU controls: private ordered W8A8 SDK on four cores at
  2 GiB, single-thread eager BF16 with original tensor dtypes.
  Each request started fresh and consumed only its own predictions
  after prefill. All 16 reached 64 outputs without EOS, consuming
  255 IDs each. Four SDK processes ran two requests each in sequence.
  Input IDs, streamed and terminal text, native and external decode,
  usage and commit counts agreed. Each shutdown restored 15,991,063
  reserved bytes.

Counts below show 64 → 192 input tokens, with output length fixed.

| File | Model | Repeated four-token windows / 244 | Source LCS / 256 |
| --- | --- | ---: | ---: |
| Whitepaper | BF16 | 87 → 54 | 47 → 53 |
| Whitepaper | FP8 | 41 → 99 | 44 → 53 |
| Rust | BF16 | 66 → 79 | 105 → 101 |
| Rust | FP8 | 93 → 87 | 106 → 102 |

- The models agreed throughout on three of eight outputs, up from
  two. Neither reproduced a full source suffix. The exact source
  prefix lengths stayed at 0/1/12/0 for prose and 1/1/2/4 for Rust.
  LCS allows gaps, so higher overlap need not mean a better start.
- At whitepaper boundary 448 one repeated FP8 sentence accounted
  for 42 of the 58 additional repeated windows. At 704 both models
  reused the section 3 heading for sections 8 and 9 instead of
  repeating section 7 as before. The heading changed; the loop stayed.
- At Rust boundary 448 FP8 repeated `coordinator: TaskCoordinator`;
  BF16 switched from `coordinator` to repeated `task` fields. At 960,
  **zero** repeated windows within either output hid a different
  failure: both generated `self.binding()` instead of
  `self.authority.binding()`, then echoed earlier documentation.
  The final 58 output IDs (positions `6..64`) matched input positions
  `24..82`, all in the added context. No generated code was run.

This compares eight fixed positions, not general quality. The release
SDK and both CPU models ran under private-network isolation and the
165 s process cap. No implementation changed; the preceding workspace
gate still applies.

## Paired record retrieval — 23 Dec

**FP8 and BF16 each retrieved the exact code on both sides of all
eight changed-answer pairs.** Both also kept the right answer on
all eight distractor edits and followed the new assignments on all
eight name reversals. These are eight short queries with shared
controls, not 32 independent tasks.

- Query each of four records in both formats. In row order, keys
  and original → replacement codes: Alder `K7M2` → `V4R6`, Birch
  `P3H8` → `F9N5`, Cedar `T6W1` → `D2L7`, Dover `B8S4` → `J5Q3`.
  Concatenate the header, four rows and query (literal LF for `\n`;
  four spaces before each Rust tuple):

```text
Dispatch register:\n
{key} uses route code "{code}".\n
\nAccording to the register, the route code for {query} is "

let route = std::collections::HashMap::from([\n
    ("{key}", "{code}"),\n
]);\n\nassert_eq!(route["{query}"], "
```

- **A**: original. **B**: replace only the requested code. **C**:
  instead replace only the next row's code, wrapping after Dover.
  Each edit changed four token IDs. Queries and lengths stayed fixed:
  65 IDs for the Alder register query, 64 for the other three and
  71 for Rust.
- Scoring fixed before generation: take the visible bytes from the
  start of the continuation up to the first ASCII double quote.
  Require that quote. No trimming, case folding or credit for later
  matches. A pair passes only if **both** values are exact. A/B tests
  a changed answer; A/C tests an unchanged answer despite a changed
  distractor.
- Separate follow-up **D**: reverse just the four names, not the codes
  or query. This changes every answer while preserving the multiset
  of input token IDs. A/D tests whether the answer follows the new
  association rather than the original row.

Each model scored **24/24** fields on A–C and **8/8** on D. Full
64-token continuations matched between models on only **12/24**
and **3/8**, respectively. After answering Cedar correctly, FP8
repeated the same register sentence three more times on A, B and C;
BF16 did so on C. On the Cedar Rust query C, FP8 later indexed
`route["InvalidKey"]`, absent from the map. No generated code ran.
The field score says nothing about correctness after the quote.

- Same [raw L5 CPU setup](#raw-continuations--23-dec), managed
  weights and configs verified, identical tokenizers. No chat
  template. Both models started fresh per request and fed back only
  their own greedy IDs. The quote was a scoring boundary, not a stop.
  All requests reached 64 outputs without EOS. Per model: 2,164
  prompt IDs, 2,048 outputs, 4,180 IDs consumed (the last prediction
  of each request was not fed back).
- Private ordered W8A8 SDK, four cores and 2 GiB. One process per
  A–C triple, then one per format for D, sequential requests within
  each. Checked prompt IDs, usage and 4,180 commits. Streamed and
  terminal text matched native and external decode. Including hidden
  tokens did not change any scored field. All ten shutdowns released
  the model and restored 15,991,063 reserved bytes.
- Private-network isolation, 165 s per process. No implementation
  change; the previous workspace gate applies.

## Retrieval under load — 23 Dec

**FP8 and BF16 retrieved both codes. Each concurrent FP8 stream exactly
matched its own isolated result.** One changed-answer pair, not a general
quality or throughput result.

- Extend the [Cedar register A/B pair](#paired-record-retrieval--23-dec)
  after Dover with Elm U4G9, Flint A5J2, Grove C9X3, Harbor H2F6,
  Ivy S7K4, Jasper N6Y8, Lake R1V5 and Maple W4P7, in order.
  Identical query and 11 distractors. Both tokenizers gave 159 raw IDs;
  only positions 34–37 (zero-based) changed.
- **Quality:** exact first field including the required closing quote:
  `T6W1"` on A, `D2L7"` on B, with or without hidden tokens. Both
  models generated 64 tokens. On A, FP8 and BF16 matched all IDs and
  219 bytes. On B, the first 15 IDs matched; FP8 continued with Dover
  (220 total bytes), BF16 with Elm (219). Neither stopped at the quote.
- **Isolation:** one sequential worker, two active slots, 2 GiB from
  startup. After two observations per stream both were active, each
  with committed feedback: 321 combined commits, 1,829,976,660 bytes
  reserved vs 1,743,545,888 loaded. Not simultaneous drafts or peak RSS.
  Each stream matched its isolated IDs, text, usage (159 + 64, zero
  cached or reasoning) and `length`. Stream, terminal and external
  decode agreed. Each schedule took 444 model tokens and commits
  (222 per request). No failures or cancellations on the final run.
  Shutdown released the model and restored 15,991,063 host bytes.
- First attempt drained one stream to completion after two tokens
  each. The unread peer hit `503 backpressure` on the 16-event queue.
  Alternating reads fixed the test without changing worker limits.

L5 CPU, [raw setup](#raw-continuations--23-dec), verified managed
sources, private network, 165 s per process. BF16 A completed before
the cap interrupted B; reran B alone from fresh state. Run the ignored
release SDK test `private_fp8_raw_overlap` alone with both rows in
`raw.json`, CPUs 6/8/10/12, four Rayon threads and
`ZEROGRAVITY_FP8_HOST_MIB=2048`. It runs the isolated controls first.
Serve-enabled SDK Clippy and all 13 isolated `scripts/check.sh` phases
passed across the original run and phase resumes. CPU passed on a warm
retry after two interruptions at the cap. No public route or GPU run.

## Mixed SDK queue — 23 Dec

L5 CPU, private network, 2 GiB from startup. One sequential worker,
two active and two pending slots. Run
[`private_fp8_mixed_queue`](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8.rs)
alone in the [release SDK tests](#private-sdk-completion--22-dec)
with `--features serve`, four Rayon threads on CPUs 0/4/12/14 and
the [128:128 workload](#private-sdk-workloads--23-dec). Reuse the
64-ID whitepaper prefix from the [HTTP tests](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8/http.rs).

- Submitted request 1 (122 IDs) during whitepaper decode.
  Queued the Paris and length controls. Another Paris submission
  returned `429 queue_full`. With two requests still pending, counters
  advanced by 32 commits and 16 whitepaper outputs. Both histories
  progressed on the same worker; the second was still in prefill.
- The whitepaper stream matched its isolated 64 IDs and text. The
  queued requests then finished in the freed slot. During a successful
  Paris retry, prefill advanced from 95 to 119 of 122 IDs. The 12-token
  result and all three short completions matched the control IDs and
  text. Usage, finish reasons and streamed versus final text agreed.
- 127 commits isolated, 314 under load (127 + 133 + 22 + 10 + 22).
  Queue drained, no failures or cancellations. Shutdown released the
  model and restored 15,991,063 reserved host bytes.

Two earlier runs targeting 208 whitepaper outputs under contention
also showed progress and queue refusal but hit the 165 s process cap.
Neither establishes retry, delivery or release at that length. The
64-output run completed in 111 s. No throughput or public route claim.

Serve-enabled SDK Clippy and all 13 isolated `scripts/check.sh` phases
passed. CPU product and CPU passed on warm retries after the 165 s
cap. GPU feature boundaries only; no device execution.

## Longer SDK histories — 23 Dec

L5 CPU, one sequential worker, 2 GiB from startup, four Rayon threads.
No pressure lease. These are reservations on the original host ledger,
not RSS, peak samples or simultaneous drafts.

- Reused the [whitepaper and Rust sources](#raw-continuations--23-dec)
  at the [448 boundary](#longer-raw-context--23-dec). Take Base IDs
  `0..448` from each, no template. Both isolated requests reached
  64 outputs (`length`), 511 commits each. Stream, terminal, native
  and external decode agreed on 190 / 221 bytes. Not an answer-quality
  comparison.
- Run [the SDK tests](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8.rs)
  alone in release with `--features serve`, private network,
  `ZEROGRAVITY_FP8_HOST_MIB=2048`, 165 s per process. First run
  `private_fp8_raw_continuations` on CPUs 6/8/10/12. It took 164 s,
  so a second schedule would not fit. In scratch, attach each
  `Raw i` result to its own `raw.json` request as `isolated`.
  The test rechecks IDs, decode, finish and commit count; only the
  prompt reaches the worker. Omitting the results still runs
  controls in process. Four CPUs as above; eight: 0/2/4/6/8/10/12/14.

| Visible CPUs | Loaded bytes | Bytes after two outputs each | Result |
| --- | ---: | ---: | --- |
| 4 | 1,743,545,888 | 1,851,329,188 | Both exact |
| 8 | 1,991,420,640 | 2,099,203,940 | Time cap during decode |
| 9 | 2,053,389,328 | No paired readout | One 503, survivor exact |

- `private_fp8_raw_overlap`: after two observations each, 899 commits.
  Each history had consumed feedback. Verified geometry gives a
  62,472,192-byte minimum for two roots at frontier 449.
  Both samples were 107,783,300 bytes above load, including other
  live charges. On four cores both traces matched isolation (IDs,
  bytes, usage, finish). 1,022 commits, no failures or cancellations.
  Isolated and paired shutdowns restored 15,991,063 bytes.
- All three eight-core attempts reached both readouts and committed
  feedback before hitting the 165 s cap. No observed memory refusal;
  full delivery and release unverified at eight.
- `private_fp8_raw_prefill_refusal`: same even-numbered CPUs as the
  eight-core run plus CPU 1 (one SMT sibling). Exposing a ninth CPU
  added 61,968,688 reserved bytes at load, including the additional
  [tokenizer pool stack](#eight-core-sdk-fit--23-dec). The
  [tokenizer plan](../../../../crates/zerogravity-model-qwen35/src/tokenize.rs)
  uses the cached pool capacity of `regex-automata` 0.4.18, not
  Rayon's thread count. Startup still fit. After 291 whitepaper
  commits, the next draft requested 36,716,544 bytes with
  36,687,724 available. Terminal `503 resource_exhausted`, no output.
  The Rust request matched its isolated result. Exactly 802 commits
  (291 + 511), one worker refusal, no cancellation. Shutdown released
  the model and restored 15,992,983 bytes.

The four-core pair ran before separating the prefill refusal check.
After that test-only refactor, the original in-process comparison
also passed on IDs `384..448` of both files: 254 paired commits,
both traces exact and host baseline restored. No production change.

Serve-enabled SDK Clippy and all 13 isolated `scripts/check.sh` phases
passed. CPU passed after two 165 s interruptions (`run_unified`, then
CPU unit tests). GPU feature checks only; no device execution.

## Split reverse cache and wider SDK fit — 23 Dec

Only the [approved Split reservation](../../../../crates/zerogravity-model-qwen35/src/tokenize/bounds.rs)
changes. No change to tokenizer execution, weights, scheduling or routing.

- `tokenizers` 0.22.2 uses `find_iter` on this literal. Qwen4 checks
  the same literal and uses the same `fancy-regex` 0.14 VM. All 17
  delegates have equal start/end group indices: the VM uses anchored
  `search_half`, never slot search. In `regex-automata` 0.4.18 the
  four hybrid delegates search only the forward DFA. A lazy failure
  goes to `search_half_nofail`, not a reverse scan.
- Both caches are built. For the reverse direction keep both sparse
  sets, start slots, three sentinel rows (unknown, dead, quit), handles,
  map and payloads. The stack and builder stay empty. The compiled
  Split test checks each delegate against its descriptor and bounds
  initial cache usage. Forward growth, fallback engines, VM, ByteLevel
  and constructor scratch remain charged as before.
- Keep the actual pool size `P`, owner and all stack caches. Retained
  storage falls by `(P + 1) × 26,870,804` bytes; the shared growth
  allowance falls by 6,696,514 more. At P16 the Base tokenizer reserves
  690,844,855 retained + 10,358,170 growth + 96,000,144 VM bytes,
  excluding process bootstrap. Reservations, not RSS or measured peaks.

[Longer pair](#longer-sdk-histories--23-dec), same L5 inputs, four
Rayon threads, 2 GiB from cold start. Regenerated the two
isolated controls before the change. External decode matched all 190
and 221 bytes. Replayed `private_fp8_raw_overlap` with those controls.
No extra pressure. One worker, two active slots.

- **Nine visible CPUs** (eight cores plus one SMT sibling): loaded
  1,777,984,774 bytes, down 275,404,554. At 899 commits, 1,885,768,074
  bytes reserved. Instead of refusing after 291 whitepaper IDs, both
  requests matched all 64 outputs, bytes, usage and finish. 1,022
  commits, no failures or cancellations. Restored 15,992,983 bytes.
- **All 16 logical CPUs**: loaded 2,023,669,962 bytes. At the same
  899 commits, 2,131,453,262 reserved (16,030,386 left). Both exact
  through 1,022 commits, no failures or cancellations. Restored
  15,995,671 bytes. Finished in 164.86 s under the 165 s cap.

Eight cores and eight Rayon threads, same [short inputs](#eight-core-sdk-fit--23-dec).
Constructor rollback passed at 1,536 MiB. It requested 1,280,165,834
bytes with 550,292,127 already reserved. At the former failure point
of 1,920 MiB, two-slot startup now succeeded (1,742,934,634 bytes
loaded). The first run reached 247 paired commits before the time
cap. Rerunning `private_fp8_overlap` alone passed in 121.99 s. Both
122-ID requests matched their 12-token controls. Cancelling one on
the second pass preserved the survivor. Restored 16,040,343 bytes.

Full mask, separate serve-enabled release processes under private
network isolation. These runs used four Rayon threads:

- `private_fp8_constructor_refusal`, 1,536 MiB: constructor requested
  1,280,165,834 bytes, 779,585,281 available. Refused with the correct
  owner and restored 15,995,671 bytes.
- `private_fp8_startup`, 2 GiB: cancellation, rollback, same-runtime
  retry, raw answer and release passed. `private_fp8_http`, 2 GiB:
  SDK/HTTP discovery, raw-only refusals, length and stop via JSON
  and SSE, two cancellations and surviving requests passed. Shutdown
  restored 15,995,671 bytes.
- Approved Base tokenizer and owner credits passed. The GGUF inventory
  refusal now uses 512 MiB because the retained inventory fits 1 GiB.
  The direct CPU test still expected a generic limit at one byte;
  it now checks the arbiter's typed refusal, exact planning bytes and
  zero reservation. All five shared GGUF checks passed on rerun,
  including alias cancellation and SDK/HTTP lifecycle. No change to
  admission policy. Qwen4 weights and GPU execution not tested.

Serve-enabled SDK Clippy and all 13 private-network `scripts/check.sh`
phases passed. Retried the release test build, CPU test preparation,
GPU feature checks and portable release checks after the 165 s cap.
Stopped the detached PTY test child from the interrupted release check.

## Base output width and full-mask HTTP — 23 Dec

At `617328c9`, the 7,680-cap retry **after** releasing pressure
opened HTTP 200 but its first SSE event was `resource_exhausted`.
JSON and final release were not reached. L5, 16 logical CPUs visible,
four Rayon threads, the [same 2 GiB pressure test](#large-output-reservations--23-dec).
An initial attempt without private loopback failed before any request.

- The [Base source](../../../../crates/zerogravity-model-qwen35/src/tokenize/source.rs)
  has a 256-byte maximum vocabulary spelling, but decodes to at most
  **128 bytes per ID** (128 spaces). Checked all 248,044 vocabulary
  and 26 added IDs with the pinned Rust decoder. ByteLevel collects
  raw bytes before lossy UTF-8 conversion. Joining fragments can repair
  an incomplete suffix, not exceed the sum of individual lossy lengths.
  Those lengths also cover the raw bytes. Skipped specials add nothing.
  The bound covers a whole prefix, not each SSE delta: the presenter
  may hold incomplete UTF-8 and later emit several IDs together.
- Use this bound for full-prefix scratch and transport only with the
  authenticated Base tokenizer. Keep 256 for cloned vocabulary strings,
  384 for the other approved profile and the existing generic fallback.
  No change to the decoder, JSON escaping, lease lifetimes or cap.
- Paris, 7,680 requested: prompt IDs and decode scratch including
  inventory fell from 28,943,000 to 11,247,256 bytes; ordinary transport
  from 70,938,059 to 23,752,139. **64,881,664 fewer reserved bytes**,
  not RSS. The width-dependent terms are `9 × tokens + 4` for scratch
  and `24 × tokens` for transport, each multiplied by the byte width.

[Managed pressure test](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8/http.rs):
serve-enabled release, isolated loopback, 165 s per process, same
122-ID peer, 8,192 context and 70 MiB headroom target. Reran the
original four- and eight-core controls with matching Rayon counts.

| Visible CPUs / Rayon | Available before pressure | Reserved after shutdown |
| --- | ---: | ---: |
| 4 / 4 | 544,919,312 | 15,991,063 |
| 8 / 8 | 404,480,032 | 16,040,343 |
| 16 / 4 | 123,744,704 | 15,995,671 |

On the full mask, the former two charges alone would leave at most
23,863,645 bytes, less than one 31,993,856-byte readout. With the
Base width they leave 88,745,309 before other request and state costs.

All three runs:

- After HTTP 200, first readout needed 31,993,856 bytes with 31,406,999
  available. SSE `resource_exhausted` then `[DONE]`, no output or usage.
  Before streaming, the 7,680-cap request now fit the prompt charge but
  not transport (23,752,139 needed, 10,979,798 available). JSON 503
  `host_budget`, no additional worker failure.
- The peer matched all 12 control IDs and text. The short retry passed
  with pressure unchanged. After release, ordinary SSE and JSON at the
  original cap returned `Paris\n`, usage 19 + 3, stop. Not 7,680 outputs.
  ID traces at 7,680 refused before scheduling; 512 matched all three IDs.
  239 commits, one expected worker failure, no cancellations. All three
  shutdowns restored the original baseline.

Full mask, four Rayon threads, separate [576-token deliveries](#sustained-http-output--23-dec):
`private_fp8_http_long_json` and `private_fp8_http_long_stream`
matched on all 2,336 bytes, 64 + 576 usage and length stop. The two
streams agreed through 32 deltas before disconnecting one. The
survivor emitted 576 deltas; 639 commits plus 96 for the cancelled
peer. Both processes restored 15,995,671 bytes. The repeated heading
remains a quality limitation.

Approved Base tokenizer checks, source-owner credits, all five shared
GGUF checks and serve-enabled SDK Clippy passed. All 13 private-network
`scripts/check.sh` phases passed. GPU feature checks only; no device run.

## Full-mask mixed prefill — 23 Dec

Repeat the [four-core SDK pair](#mixed-length-sdk-requests--23-dec)
on L5 with all 16 logical CPUs visible, `RAYON_NUM_THREADS=4` and
`ZEROGRAVITY_FP8_HOST_MIB=2048`. Same managed Surogate, 1,005 and
122 raw input IDs, 12 outputs each, two slots on one sequential
worker. Serve-enabled release tests, private network, 165 s per
process. No pressure lease, public registration or native chat.

- Before the state change, two `private_fp8_mixed_lengths` runs
  reached the process cap. The short result matched after 134 long
  prompt commits each time. No observed resource refusal; neither
  run established long delivery or release. Direct cancellation and
  the HTTP disconnect below passed separately.
- [GDN state](../../../../crates/zerogravity-model-qwen35/src/reference/layer.rs):
  derive the two checked lengths without allocating a zero prefix
  to measure it on every noninitial layer visit. Only frontier zero
  needs that prefix. Across the 18 linear layers this avoids requesting
  `18 × (3 × 6,144 + 16 × 128²) × 4 = 20,201,472` bytes of temporary
  vectors per subsequent token. Not an RSS or reservation reduction.
- The [bridge](../../../../crates/zerogravity-model-qwen35/src/reference/state.rs)
  reuses `all_finite_f32` for encode/decode and appends little-endian
  words in one iterator extension. No change to state bytes, schema,
  arithmetic, per-token publication or admission.

`private_fp8_mixed_lengths` completed in **161.72 s**. After two
short outputs, both requests were active: 247 commits and
2,105,338,768 bytes reserved vs 2,023,669,962 loaded. Not a peak.
The short response finished after 134 long prompt commits. Both
streams matched the [isolated controls](#private-sdk-workloads--23-dec)
on IDs, text, usage and length stops. 1,149 model tokens and commits
(133 + 1,016), no failures or cancellations. Shutdown restored
15,995,671 reserved bytes. Host load varied across attempts; this is
an end-to-end fit result, not a controlled timing comparison.

- `private_fp8_cancel_prefill`: two short outputs observed, same 247
  combined commits. Cancelling the long prefill returned `499 cancelled`.
  The short stream matched all 12 outputs. 124 + 133 commits.
- [Private loopback](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8/http.rs),
  `private_fp8_http_cancel_prefill`: a third request (Paris) waited
  behind the same two streams. At the second short delta, closed the
  long socket before its first readout. At delta ten the queue was empty,
  two requests were active and 262 commits had completed. Even allowing
  all 133 short commits and all 124 on the disconnected request, at least
  five belonged to Paris before the short response finished.
  Both survivors matched IDs, text, usage and finish: 122 + 12 length
  and 19 + 3 stop. 279 commits including the 22 for Paris.
- Both cancellation runs: one cancellation, no worker failures,
  shutdown restored 15,995,671 bytes. No listener shutdown needed to
  trigger cancellation. Counts are observations, not scheduler offsets.

The domain encoding regression covers byte order, an appended tail
and rejection without extending the buffer. All four release
`qwen_original_owned` checks passed, including managed FP8 state and
rollback, indexed BF16 exact replay and MTP. Serve-enabled SDK
Clippy and all 13 isolated `scripts/check.sh` phases passed. CPU
passed after two 165 s interruptions, in `run_unified` and then
Qwen library tests. GPU feature checks only; no device run.

## 32-row retrieval under load — 23 Dec

**Both models retrieved Cedar's code after a code change and a
separate name swap. Each interleaved FP8 response matched its own isolated run.**
Three prompts sharing one query, not a general accuracy or speed result.

- **A/B:** extend the [12-row register](#retrieval-under-load--23-dec)
  after Maple, in order: Noble Q8D3, Orion V6N9, Pine E3B7, Quartz
  Z5A2, River G9F1, Stone L4X8, Timber M2J5, Union Y7C3, Valley F1K6,
  Willow J3R9, York X8P4, Zinc A6S5, Amber W2B1, Brook U9M7, Cliff
  P4Z8, Drift K1H6, Frost C5G4, Green N8V2, Hill B3Y7, Indigo R6Q9.
  B changes only Cedar's code (zero-based positions 34–37).
- **P:** start from A and exchange just the names Cedar and Quartz
  (rows 3 and 16, token positions 28–29 and 183–184). Same query,
  code positions and token multiset. Both tokenizers gave 394 raw
  IDs on each input.
- [Exact first field](#paired-record-retrieval--23-dec), FP8 and
  original BF16, including the closing quote: A `T6W1"`, B `D2L7"`,
  P `Z5A2"`. Including hidden tokens made no difference.
  A and B matched across models for all 64 IDs and 219 bytes each.
  On P the first 33 IDs matched. Both continued with River, then
  FP8 named Stone and Timber correctly (222 bytes total). BF16 named
  Willow correctly but assigned York's `X8P4` to **Oak**, absent from
  the register (220 bytes total). No score for unsolicited text.

L5 at `1536daa6`, [raw greedy setup](#raw-continuations--23-dec),
verified managed inputs, private network, 165 s per process. Each
one-thread BF16 run resumed after 240 prompt IDs. Checked the prefix
and all 48 cache tensors byte for byte before continuing.

- Serve-enabled release, 16 logical CPUs visible, four Rayon threads,
  2 GiB from startup. Run `private_fp8_raw_continuations` separately
  per input, then `private_fp8_raw_overlap` on A/B and A/P with
  [saved controls](#longer-sdk-histories--23-dec).
- After two outputs each, both histories had committed feedback on
  one sequential worker. Both samples: 791 commits, at least 59,817,984
  state bytes and 2,126,359,048 host bytes reserved vs 2,023,669,962
  loaded. These are reservations, not peak usage or RSS.
- Each pair: 914 model tokens and commits (457 per request), no
  failures or cancellations. IDs, stream and terminal bytes, usage
  (394 + 64, zero cached or reasoning) and `length` matched isolation.
  All five shutdowns released the model and restored 15,995,671 bytes.
  No timeouts. No code changes; the previous workspace gate applies.

**2K capacity limit.** With one slot, load reserved 2,023,668,818
bytes, leaving 123,814,830. The [source geometry](../../../../crates/zerogravity-model-qwen35/src/source/safetensors.rs)
requires `20,201,472 + 24,576 × frontier` state bytes. At 1,984 inputs
and 64 outputs, the last prediction would require the
[live root and draft](../../../../crates/zerogravity-core/src/state/host.rs)
at 2,046 and 2,047 together: 140,992,512 bytes, **17,177,682 over**
before scratch or transport. Derived lower bound, not an observed 503.

## Split stack and 2K capacity — 23 Dec

**The private worker has room for the final 2K transaction at 2 GiB.
Full delivery is unverified.** L5, all 16 logical CPUs, four Rayon
threads, same verified Surogate snapshot. Reservations, not RSS.

- The [approved Split](../../../../crates/zerogravity-model-qwen35/src/tokenize/bounds.rs)
  can reach all one million branches. Compiled repeats include
  `Split(28, 30)` at 29 and `Split(51, 53)` at 52. Retry pops the
  search branch and failed negative lookaround discards branches,
  but neither prevents growth within a run. On the pinned regex,
  600,000 letters matched; 600,000 spaces before X matched 599,999
  spaces. One million letters hit `StackOverflow`.
- `fancy-regex` 0.14 pushes one three-word branch at a time from an
  empty vector. Pops never shrink capacity. The pinned RawVec doubles
  from four slots: largest overlap `(524,288 + 1,048,576) × 24` =
  37,748,736 bytes. With [saves](#eight-core-sdk-fit--23-dec), the
  verified owner prepays 37,748,880 instead of 96,000,144 bytes.
  No change to the stack limit, regex, pools or generic 224,000,144
  allowance. The regression checks actual growth through the limit.
  Both approved Qwen3.5 inventories and [Qwen4's serialized Split](../../../../crates/zerogravity-model-qwen35/src/qwen4/tokenize.rs)
  use that row. No new Qwen4 model run.

[Release SDK tests](../../../../crates/zerogravity/src/builtins/text/tests/dynamic_fp8.rs),
`--features serve`, run separately with private networking and 165 s
per process. Use [raw.json](#raw-continuations--23-dec) with the first
1,984 Base IDs of `docs/WHITEPAPER.md` at `28cb4c78` (10,263 bytes).

- `private_fp8_raw_continuations`, `ZEROGRAVITY_FP8_HOST_MIB=2048`:
  one slot loaded at 1,965,417,554 bytes, **58,251,264 fewer**.
  The 1,984 + 64 request hit the time cap without a reported refusal.
  No completed stream or release result from that process.
- [Final step](../../../../crates/zerogravity-model-qwen35/src/reference/state.rs)
  if all 64 tokens are generated: [live root and draft](#32-row-retrieval-under-load--23-dec)
  140,992,512 + scratch 17,489,680 + two 993,280-byte vocabulary
  buffers = **160,468,752 bytes**. One-slot headroom after load:
  182,066,094 before request charges.
- `private_fp8_context_pressure`: two slots loaded at 1,965,418,698.
  The same prompt advanced 23 → 47 commits while another Paris
  request completed under a 100,663,296-byte lease (two full K/V
  payloads, reserved as pressure rather than fabricated state).
  At peer readout, the lease plus three GDN banks (long root, peer
  root and peer draft) accounted for at least **161,267,712 bytes**,
  more than the calculated final step. Cancelled prefill at 47.
  Paris matched all three IDs, text, usage and stop before, during
  and after pressure. No failures. Shutdown restored 15,995,671 bytes.
- Earlier test attempts assumed enqueue meant encode was done, then
  assumed terminal delivery meant slot retirement. Neither is a fence.
  The 96,330,012-byte encode scratch cannot overlap the extra lease.
  Check committed progress and peak occupancy instead.

Constructor refusal at 1,536 MiB, startup retry at 2 GiB and
[HTTP pressure](#base-output-width-and-full-mask-http--23-dec)
passed: 181,995,968 bytes free before pressure, both 503 paths,
unaffected peer, SSE/JSON retries, 239 commits and full release.
Approved tokenizer, owner credits, five shared GGUF checks and
serve-enabled SDK Clippy passed. All 13 isolated `scripts/check.sh`
phases passed. CPU and the native/UI/acquisition group passed on
warm retries after 165 s interruptions in `run_unified` and
`ssd_extent`, respectively. GPU feature checks only; no device run.

## Ordered CPU prefill — 24 Dec

L5, same [private 2 GiB worker and inputs](#split-stack-and-2k-capacity--23-dec),
16 logical CPUs, four Rayon threads. One release SDK process per case,
private network, 165 s cap. Compare the [1,005 + 12 control](#private-sdk-workloads--23-dec)
and 1,984 + 64 whitepaper request.

- Before (`cb7dee4f`), the 1K run took 140.93 s. The 2K run timed
  out without a reported refusal. At 99 Hz, two `FlatMap::next`
  specializations took 27.0% / 26.5% of sampled user cycles. Both
  came from cached GDN. Dynamic AVX2 projections took 41% in each.
- [Cached recurrence](../../../../crates/zerogravity-cpu/src/numerics/torch_cpu/recurrent.rs):
  apply decay and read memory together, then update and read the
  query together on a private bank. The same [key reduction](../../../../crates/zerogravity-cpu/src/numerics/torch_cpu/reduction.rs)
  handles materialized and generated terms, eight sequential 16-key
  subtotals. No FMA, reassociation or change to query division.
  This avoids four temporary banks per layer (72 MiB of logical
  writes per cached token, not peak or reserved bytes).
- [FP8 projection](../../../../crates/zerogravity-cpu/src/source/fp8.rs):
  sign-extend once, shift seven bits and clear the duplicate sign
  in bit 14. Identical binary16 operands including subnormals and
  signed zero. No change to group scales or ordered dots.
- Checked GGML `ggml-cpu/ops.cpp` and vLLM `sgl-kernels/fla.cpp`
  and `gemm_fp8_w8a8.cpp`. Their reductions, scaling or ISA differ;
  retain the existing Torch arithmetic and packed source.

**Private SDK results:**

- `private_fp8_longer_prompt`: 140.93 → **58.00 s**. The same 12 IDs,
  decoded bytes, usage, length stop and 1,016 committed roots. A
  recurrence-only attempt under unrelated host saturation timed out;
  no separate timing claim for either change. Approximate user cycles
  fell from 737 to 393 billion. Dynamic AVX2 now accounts for
  64.6%, cached GDN 1.9%. One profiled run per build, not a
  throughput benchmark.
- `private_fp8_raw_continuations`, unprofiled: **131.74 s**. All
  1,984 raw IDs matched. Stream, terminal bytes and native decode
  agreed on 64 outputs; `length`, zero cached or reasoning tokens,
  2,047 model steps and commits. Not an independent quality check.
- `private_fp8_context_pressure`: 23 → 47 commits under the same
  100,663,296-byte lease, cancelled at 47. Peer and retry exact.
  All completed runs released the model and restored 15,995,671
  reserved bytes. No release claim for interrupted runs.
- **Retrieval at 1K**: start from [register A](#32-row-retrieval-under-load--23-dec).
  Insert Station 00 to Station 42 before Quartz, codes `J0Z0` to
  `J4Z2` (tens then units). Swap only Cedar and Quartz for the
  second input. Both 75-row prompts had 996 IDs. Both exact first
  fields were correct: `T6W1"` at row 3 and `Z5A2"` at row 59.
  The first isolated process hit 165 s during the second request
  under CPU contention. Reused the completed first trace, reran
  the second alone and checked both with the external tokenizer.
  `private_fp8_raw_overlap` matched both isolated traces through
  64 outputs each (2,118 commits, both `length`, no errors).
  After two outputs each: two active histories, at least 89,407,488
  state bytes and 2,112,531,170 host bytes reserved. Not a peak.
  Shutdown restored the baseline. No BF16 comparison on this pair.

Release Torch CPU checks covered every captured cached head-0 state
and output word, separate rounding, head independence and overflow.
Managed `qwen_original_owned` passed source binding, all 42 state
domains, tied logits, cancellation, stale publication, replay and
last-slice release. All 13 isolated `scripts/check.sh` phases passed.
The source/GPU and CPU groups passed on warm retries after 165 s
interruptions in GPU feature checks and `run_unified`, respectively.
No physical GPU run.

## Anchored Split and longer SDK context — 24 Dec

[Approved Split](../../../../crates/zerogravity-model-qwen35/src/tokenize/bounds.rs)
only. Its [four lazy DFAs](#split-reverse-cache-and-wider-sdk-fit--23-dec)
each match one Unicode class. Verified the compiled delegates against
the pinned Thompson NFAs: 336/311/97/335 states, no assertions, only
the unanchored search has a union. Anchored transitions leave at most
one ID after skipping captures. Allow one row per non-capture state,
three sentinels, one delayed match and a scratch builder. Even the
largest forward cache fits below 2 MiB; no quit bytes or clears, so
no fallback heaps. All Unicode scalars in one cache per delegate:
at most 216,980 reported bytes. This check did not set the bound.

At 16 logical CPUs the Base tokenizer retains 118,924,463 bytes plus
443,294 growth and 37,748,880 VM: **581,835,268 fewer reserved bytes**.
All pool stacks, initial reverse caches and constructor scratch remain
charged. Same Split plan for both approved inventories and Qwen4;
no new Qwen4 model run. Not an RSS claim.

L5 private [release SDK](#ordered-cpu-prefill--24-dec), same snapshot,
four Rayon threads and 165 s cap. Set `ZEROGRAVITY_FP8_CONTEXT` and
use the first context minus 64 Base IDs of `docs/WHITEPAPER.md`.

- At 1 GiB, constructor admission refused 1,280,165,834 bytes with
  882,800,901 available. Restored the 15,995,671-byte baseline.
- With `ZEROGRAVITY_FP8_HOST_MIB=1536`, one slot loaded at
  1,383,582,286 bytes. `private_fp8_raw_continuations` delivered
  1,984 + 64 in 118.79 s (same 64 IDs as before) and 2,496 + 64
  in 161.58 s. Stream, terminal text, native decode, usage, length
  stops and 2,047 / 2,559 commits agreed. Both released to baseline.
  Single runs, not a speed comparison.
- At 2 GiB, `private_fp8_context_pressure` accepted 8,128 IDs
  (42,384 bytes). Prefill advanced 23 → 47 under a 402,653,184-byte
  lease for two full K/V histories. Cancelled at 47; peers, retry and
  release passed. Not full 8K generation.

GGUF and FP8 tests now share a pressure lease. Bootstrap before
constraining GGUF to 96 MiB free: the former 512 MiB budget alone
no longer refuses the retained inventory. Source ownership, peer
survival, both HTTP 503 paths, retries and shutdown passed. The GGUF
lifecycle test passed after enabling the isolated namespace's loopback
with the workspace helper; the first attempt left it down.

Serve-enabled SDK Clippy and all 13 isolated `scripts/check.sh` phases
passed. CPU passed on a warm retry after the 165 s limit. GPU feature
checks only; no device execution.

## Shared CPU worker and long prompt — 25 Dec

L5, [same private SDK and raw inputs](#anchored-split-and-longer-sdk-context--24-dec),
2 GiB. Enter the existing projection pool once per token. Widen 16
FP8 weights together, keeping the two ordered Vec8 additions. Borrow
aligned recurrence banks from the immutable root; still stage all
domains before publication. At longer prefixes, validate slabs and
evaluate independent heads on the pool. Softmax writes directly to
the admitted probability plane. No change to the per-token scheduler.

- Four Rayon threads, 16 logical CPUs, 99 Hz user cycles: 1,984 + 64
  completed in 101.78 s. All 64 IDs, text, length stop and 2,047
  commits matched the 119.63 s control on `70527cac`. Both released
  to 15,995,671 bytes. Control used 16 codegen units for the test
  crate, candidate the default release build; not a matched speedup.
  The W8A8 inner loop took ~63% of sampled user cycles on the candidate.
- Eight physical cores and eight Rayon threads: 4,032 + 64 loaded
  at 1,371,985,966 bytes but reached the 165 s process limit. No
  reported refusal. No delivery or cleanup claim for this attempt.
- 8,128-ID pressure: advanced from 23 to 47 commits under the same
  384 MiB reservation. Cancellation, peer results, retry and release
  passed. This is not full generation.
- 1,005 + 12 matched the existing independent control. Both private
  HTTP 503 paths, survivor, retries, 239 commits and release passed.
  Managed FP8 and indexed BF16 0.8B and [2B](../TODO.md#execution-foundations)
  replay passed, as did serve-enabled SDK Clippy. No matched vLLM
  CPU comparison: its W8A8 kernel needs AMX-FP8, absent on L5.

All 13 isolated `scripts/check.sh` phases passed. GPU feature checks,
CPU, SDK, CPU product, native protocol, native UI and acquisition
needed warm retries after the 165 s cap. No device execution.

## Independent projection blocks — 25 Dec

On AVX2 + F16C, interleave four independent 128-channel dots when
the row divides evenly; otherwise use one. Both use the same kernel,
eight ordered lanes per dot, reduction offsets 4/2/1 and sequential
block sum after activation then weight scale. No repacking or new lease.

- L5, same 2 GiB SDK and raw whitepaper, four Rayon workers on all
  16 logical CPUs, 99 Hz user cycles. Release, 16 codegen units for
  the SDK test crate only (default candidate build hit 165 s twice).
  Grouped then original kernel at 1,984 + 64: **94.93 vs 136.73 s**,
  ~790 vs 989 billion sampled cycles. All 64 IDs, text, length stop,
  2,047 commits and release to 15,995,671 bytes matched. One pair
  under variable host load, not a repeatable speedup estimate. The
  grouped projection still took ~60% of sampled cycles.
- 4,032 + 64 loaded but hit 165 s with both four and eight workers.
  No delivery, refusal or cleanup result. A pinned eight-core 2K
  control under host contention also timed out.
- Independent 1,005 + 12 passed. Pressure on 8,128 IDs again went
  from 23 to 47 commits; cancellation, peers and retry passed. Both
  HTTP 503 paths, survivor, SSE/JSON retries and release passed.

All 13 isolated workspace phases passed on the assembled batch.
GPU feature checks needed one retry and CPU three after 165 s
timeouts. No physical GPU execution.

## Ordered register reductions — 25 Dec

Same private SDK, 2 GiB and four workers. On `d5cb4f69`, the
4,032 + 64 request timed out. Comparing its first 40 s with the
last 45 s, W8A8 fell from 69% to 48% of sampled user cycles; the
BF16 dot rose from 2% to 10% and slab validation from 2% to 9%.

- Keep the eight Torch dot accumulators in AVX2 registers instead
  of spilling two-lane FMAs. Preserve the reduction tree and both
  tails. Use the same four PV streams without contraction. Check
  BF16 finiteness and the zero low word with one unsigned maximum.
  Release code confirmed YMM FMAs and vector integer maxima.
- Share the ordered sum across Torch, GGML and dynamic FP8, and
  the finite peak across GGML and FP8. No change to signed ties,
  activation rounding, W8A8 scale order, storage or publication.
- Independent 1,005 + 12: **38.57 s**, 1,016 commits. At 1,984 + 64,
  **82.09 s** (~710 billion user cycles, 65% W8A8). All 64 IDs,
  text, length stop and 2,047 commits matched the prior stream.
  Two earlier 2K attempts timed out under load. Not a matched
  speedup. The 4,032 + 64 request still hit the 165 s cap, even
  immediately after the successful 2K. No delivery, refusal or
  cleanup result for interrupted runs.
- The 8,128-ID pressure case advanced from 23 to 47, cancelled
  and matched peers and retry. Both HTTP 503 paths, survivor,
  retries and 239 commits passed. Completed SDK cases returned
  to 15,995,671 reserved bytes. Managed FP8 state and both indexed
  BF16 replays (0.8B and 2B, including trained K=1) passed.

All 13 isolated workspace phases passed. CPU, GPU feature checks,
native protocol and native UI needed warm retries. Restarted at
SDK after an interruption. No physical GPU execution.

## FP8 row reuse and four-tap convolution — 25 Dec

Same 2 GiB SDK, release settings, 99 Hz user cycles and four
workers for 1,984 + 64. All runs matched the [previous
stream](#ordered-register-reductions--25-dec). Single observations
under variable load, not a speedup estimate.

- **Not selected:** reuse an activation across four output rows
  as in GGML `ggml_vec_dot_f16_unroll`. Each E4M3 product is exact
  in F32; only the lane addition rounds. Keep both scales separate.
  The first version took 100.27 s; preserving array extents removed
  per-block callbacks and brought it to 88.04 s (~791 billion cycles),
  still behind contiguous groups (82.09 s, ~710 billion). Keep the
  tested tile dormant. vLLM’s unpacked CPU fallback refuses per-group
  scales; no AMX-FP8 on L5.
- **Not selected:** padding the 516-byte activation pack to 544
  bytes for aligned loads. With the Conv4 changes below this took
  97.46 s. Both row trials and this padded trial (eight physical
  cores for the latter) loaded 4,032 + 64 but hit 165 s. No
  delivery or cleanup claim for interrupted runs.
- **Selected:** original compact pack and contiguous groups. GDN and
  convolution share BF16 validation. Dispatch the same four independent
  `mul_add` partials to hardware FMA where present. GGML SSM and vLLM
  causal convolution use a different accumulation; preserve the Torch
  signed-zero and underflow cases. Hardware Conv4 accounted for 0.42%
  of sampled user cycles. The full 2K run took 87.59 s (~740
  billion cycles, 66% W8A8), slower than the previous 82.09 s.
  The independent 1,005 + 12 control took 39.90 s vs 38.57 s.
  No full 4K result for the selected build.

Managed FP8 state passed. At 8,128 IDs the pressure case advanced
23 → 47 commits; cancellation, peer results and retry passed. Both
HTTP 503 paths, survivor and retries passed (239 commits). Completed
SDK runs released to 15,995,671 reserved bytes.

All 13 isolated workspace phases passed. GPU feature checks and CPU
each passed on one warm retry after 165 s. No physical GPU execution.

## Staged interleaved KV — 25 Dec

Private SDK, same L5 Base inputs, 2 GiB, four Rayon workers, release
settings and 99 Hz user-cycle sampling as [above](#independent-projection-blocks--25-dec).

- Validate and copy contiguous spans into spare capacity in the private
  draft. At 1 MiB and up, split 64 KiB spans on the current pool.
  As in GGML's same-type dup, no conversion on little-endian hosts.
  vLLM CPU's transposed key cache is not this state format.
- Read the checked immutable interleaved prefix directly; build slab
  views only for the new rows. No new KV lease, storage format, root
  or scheduler change. Staged vs serial: all dots, scores, probabilities,
  context and encoded words exact; a malformed final word left the
  destination length unchanged.
- 1,984 + 64: **75.57 s**, ~735 billion sampled cycles (63% W8A8)
  vs 87.59 s and ~740 billion previously. Variable load; not a
  matched speedup. The 4,032 + 64 case loaded but hit 165 s.
- **Not selected:** AVX2 FMA on the four interleaved dots. Only
  the addition rounds for these unscaled E4M3 products. The release
  loop used native FMAs, separate scale multiplies and ordered adds.
  Under contention 2K took 114.59 s. A quieter repeat took 79.50 s
  (~756 billion cycles, 475 billion in W8A8 vs 462 billion without
  FMA). Keep this reusable kernel tested but dormant. All three 2K
  runs matched all 64 IDs, text, length stop and 2,047 commits.
- 4K with FMA also timed out. First 40 s → last 45 s of sampled
  user cycles: W8A8 69 → 44%, copy 6 → 12%, validation 4 → 11%,
  BF16 dot 2 → 11%, PV 1 → 8%. No terminal result or release claim
  for interrupted requests. No 8K delivery attempt.

Selected build: managed FP8 state, indexed BF16 0.8B and 2B
(including trained K=1) passed. Independent 1,005 + 12: 36.07 s.
The 8,128-ID pressure case advanced 23 → 47 commits, cancelled at
47 and matched peers and retry. In a separate mixed queue the short
request finished correctly after cancellation at 124 long IDs.
Both HTTP 503 paths, survivor and retries passed (239 commits).
Completed SDK cases released to 15,995,671 reserved host bytes.

All 13 isolated workspace phases passed. CPU passed on one warm
retry after the 165 s cap interrupted `run_unified`. GPU feature
checks only; no device execution.

## Paired GQA and streamed KV — 25 Dec

Private SDK on L5, same Base inputs, 2 GiB, four Rayon workers and
[release sampling](#independent-projection-blocks--25-dec).

- Share K/V across two queries of one KV head when a single row has
  at least 256 tokens and enough pairs for the pool. As in vLLM CPU
  GQA, reuse the row; do not split the reduction or change cache
  format. Keep independent softmax, four PV streams and contraction
  tails. Release PV used separate vector multiplies and adds. Dots,
  scores, probabilities and context matched serial bits.
- LLVM separated the initial copy from validation. For spans of at
  least 16 KiB on AVX2, stream whole aligned lines to private spare
  capacity; fence on each worker before return, including rejection.
  The release loop used unsigned maxima and two non-temporal stores
  per line, reloading both source vectors in the same iteration.
  Encoded bytes matched; bad first, interior and last words each
  left the destination length unchanged.
- 1,984 + 64: paired with extracted copy **75.94 s** (~729 billion
  sampled user cycles), streamed **74.07 s** (~687 billion) vs
  75.57 s (~735 billion) before. Both matched all 64 IDs, text,
  length stop and 2,047 commits. Variable load; not a matched speedup.
- Both 4,032 + 64 runs loaded but reached 165 s. In the streamed
  trial, first 40 s → final 45 s: W8A8 68 → 47%, checked streaming
  copy 6 → 17%, BF16 dots 1 → 10%, PV 1 → 7% of sampled user cycles.
  No terminal result or release claim for either. No full 8K attempt.

Managed FP8 state and indexed BF16 0.8B and 2B replays (including
trained K=1) passed. The independent 1,005 + 12 control took 41.94 s
vs 36.07 s before. Under pressure the 8,128-ID prefill advanced
23 → 47 commits; cancellation at 47, peers and retry matched. The
mixed short request survived cancellation at 124 long IDs (257
commits). Both HTTP 503 paths, survivor and retries passed (239
commits). Completed SDK cases released to 15,995,671 reserved bytes.

After the PV iterator lint fix, 1,984 + 64 matched again in
**73.38 s** (~675 billion sampled cycles, 63% W8A8). Addressing
changed, not the vector multiply/add sequence. The controls and
4K measurements above preceded this iteration-only edit.

All 13 isolated workspace phases passed. After the lint fix, reran
GPU feature checks, CPU and CPU product. SDK/cache/references,
native protocol and CPU each passed on a warm retry after 165 s.
No GPU execution.

## Immutable host KV append — 25 Dec

Private Surogate 0.8B Base SDK on L5, four Rayon workers, 2 GiB,
165 s per process. Same [release sampling](#independent-projection-blocks--25-dec)
and raw inputs. No public route change.

- Like llama.cpp `ggml_set_rows`, write just the new rows; unlike
  a mutable cache or vLLM block table, expose each root as complete
  immutable contiguous bytes. Only the coordinator can extend an
  allocation. A stale tail, capacity change or rewind behind the
  writer forks a fresh prefix. The last slice keeps its lease.
- From 256 committed positions, state-only FP8 drafts reserve the
  whole KV allocation rounded to 64 positions plus the staged suffix,
  alongside existing roots and scratch. Charged even when sharing;
  no credit for reuse. Each prefix owns its current charge, not the
  preceding root's state lease. Readouts still stage full copies.
- Append with full validation: 1,984 + 64 in 73.26 s, **4,032 + 64
  in 156.51 s**. Reusing successful validation only for a live
  allocation's immutable words, separately for F32 and widened BF16:
  69.47 s and **141.87 s**. Variable host load; not a speedup estimate.
  Indexed BF16 0.8B and 2B replays including trained K=1 passed.

Final owner: a temporary cursor upgrade retains both allocation and
lease, even if the last external slice drops concurrently. 202 core,
160 CPU and 235 model tests passed. Cancellation, retry, divergent
restore, retained slices, foreign NaN rejection and precision separation
checked. Managed FP8: pin at 318, append through 322 across the 320
boundary, restore and replay four full-copy readouts. All 42 domains
matched byte for byte; the reservation returned to baseline.

- **1,984 + 64 in 68.40 s**, ~632 billion sampled user cycles;
  **4,032 + 64 in 160.84 s**, ~1,519 billion. The final 4K run had
  only 4.16 s margin. First 40 s → last 40.84 s: W8A8 71 → 53%,
  BF16 dots 2 → 16%, PV 1 → 7%, checked copy 3 → 3%.
- All three 4K runs agreed on all 64 IDs, text, length stop and 4,095
  committed positions. Repeatability, not a new independent oracle.
  2K matched prior output and 2,047 commits. Independent 1,005 + 12
  took 41.82 s (previously 41.94 s).
- With pressure, 8,128-ID prefill advanced 23 → 47, cancelled at 47;
  peers and retry exact. Mixed cancellation at 124 long IDs preserved
  the short request (257 commits). HTTP 503 `resource_exhausted` and
  `host_budget`, survivor, retries, 7,680 cap SSE/JSON and 512 observed
  matched (239 commits). Completed SDK cases released to 15,995,671
  reserved host bytes.
- **Full 8,128 + 64 attempt:** loaded at 1,383,582,310 reserved host
  bytes. Interrupted at 165 s (124); no terminal response or release
  claim. In the final ~45 s, W8A8 accounted for 53%, BF16 dots and
  PV 24%, checked copy 2% of sampled user cycles.

All 13 isolated workspace phases passed. After 165 s limits the
source/GPU feature group needed two warm retries; CPU, SDK/cache/
references, native protocol and native UI needed one each. No GPU
execution.

## Shared FP8 prompt projections — 25 Dec

Same L5 private Base SDK inputs, four Rayon workers, 2 GiB and
[release sampling](#independent-projection-blocks--25-dec). Single
active slot only. No change to ordinary `run` or `serve`.

- From 256 commits, evaluate four intermediate prompt IDs together.
  Share FFN and GDN weight reads. Keep per-row activation packs, ordered
  recurrence and each attention row's own softmax and PV length. No
  padded contractions, lookahead into decode or wider publication.
- GGML unrolled dots share an operand; vLLM's packed micro-GEMM does
  not guarantee this reduction. Reuse the existing E4M3 widening
  across four independent eight-lane accumulators. Exact products
  permit FMA before scaling. Release assembly showed four YMM chains
  and separate rebias, activation and weight multiplies, then addition.
- Reserve all intermediate recurrent states and KV suffixes. Each turn
  still admits and publishes one root. Bind queued work to the exact
  root and next prompt ID. Discard an unaffordable window and retry
  the serial step. Multi-slot workers stay serial per request.
- On managed FP8, each of 319–322 matched all 42 domains after rewind
  to 318 and full-copy readouts. Tight pressure admitted one step;
  cancellation dropped pending rows without advancing the root.
  Indexed BF16 0.8B/2B replays and trained K=1 passed, as did the
  core, CPU and model suites.
- First trial: 1,984 + 64 in **52.33 s** (~396 billion sampled user
  cycles) and 4,032 + 64 in **105.21 s** (~830 billion), vs
  [68.40 s and 160.84 s](#immutable-host-kv-append--25-dec)
  (~632 and ~1,519 billion). Not a matched speedup estimate.
- Selected build: **51.82 s** (~395 billion) and **103.86 s**
  (~820 billion). Both builds matched prior IDs, text, length stop,
  2,047 and 4,095 commits. Independent 1,005 + 12 **27.93 s**
  (previously 41.82 s), 1,016 commits.
- Multi-slot controls: 8,128-ID pressure advanced 23 → 47 commits,
  cancelled at 47, peers and retry exact. Mixed cancellation after
  124 long IDs preserved the short request (257 commits). HTTP
  `resource_exhausted` and `host_budget` 503s, survivor, retry and
  7,680-cap SSE/JSON with 512 observed passed (239 commits).
  Completed SDK cases released to 15,995,671 reserved host bytes.
- Full 8,128 + 64 loaded (1,383,582,334 reserved host bytes) but
  hit 165 s. No terminal or release claim. In the final ~45 s,
  BF16 dots took 24.65%, PV 19.03% and the two W8A8 kernels together
  26.97% of sampled user cycles.

All 13 isolated workspace phases passed. Source/GPU feature checks and
CPU each needed one warm retry after 165 s. No GPU execution.

## Shared prompt attention — 25 Dec

Same [private SDK setup](#shared-fp8-prompt-projections--25-dec).
Borrow the common KV prefix across four cached steps, not GGML's tiled
online softmax or vLLM's packed cache. Preserve each step's BF16 QK
store, scaled score, softmax length and four-stream PV tail. The
256-wide dot compiled to 32 YMM FMAs; PV kept separate multiplies
and adds. Share the output projection and admit all live rows. Single
slot only; still one root per turn.

- Sharing reads from 256 commits: 1,984 + 64 **51.19 s**, 4,032 + 64
  **104.06 s** (~387 and ~802 billion sampled user cycles). No clear
  wall-time gain alone.
- Start at the first complete state-only window, omit the unused dot
  plane and specialize the dot width: **51.12 s** and **99.30 s**
  (~360 and ~747 billion). Both builds matched previous IDs, text,
  length stop and 2,047/4,095 commits. Independent 1,005 + 12:
  **26.33 s**, 1,016 commits. Not a matched speedup estimate.
- The initial window exposed a request to validate an empty history.
  Use the existing empty staging path at frontier zero; no relaxed
  activation checks. Managed FP8, including the first window, snapshot
  replay across growth (42 domains per root), pressure fallback and
  queued cancellation passed. All four PV tail lengths matched serial
  context bits. Both indexed BF16 replays with trained K=1 passed.
- Multi-slot pressure 23 → 47 commits, cancellation, exact peers and
  retry passed. Mixed cancellation at 124 long IDs (257 commits) and
  both HTTP 503s, survivor, retry and SSE/JSON controls (239 commits)
  passed. Completed SDK cases released to 15,995,671 host bytes.
- Full 8,128 + 64 loaded at 1,383,582,334 reserved host bytes but
  hit 165 s. No terminal or release claim. W8A8 took 41.84% of
  sampled user cycles overall. In the last ~45 s: W8A8 30.13%,
  PV 19.05%, BF16 dots 14.24%.

All 13 isolated workspace phases passed. CPU needed one warm retry
after 165 s; no GPU execution.

## Register-tiled PV and native softmax — 25 Dec

Same [private SDK setup](#shared-prompt-attention--25-dec).
Four cached queries share a 16-token V panel. Like vLLM CPU vector
GEMM, keep two vectors per query in registers, but retain four
separate ordered streams, unfused products and each contraction tail.

- Tried GGML-style activation reuse across two output rows and four
  prompts. 2K/4K **52.28/102.99 s**. Keeping the fixed block extent
  removed a per-block array conversion (**48.32/97.08 s**), but
  the projection still took ~163/332 billion sampled user cycles
  vs ~151/305 billion with one output. Keep the paired kernel tested
  but dormant. PV fell from ~47 to ~29 billion at 4K in both trials.
- The softmax loop called rounding and eight FMA helpers per ordinary
  lane. Select AVX2/FMA for the existing SLEEF expression; neither
  GGML's softmax sum nor vLLM's fast exponential guarantees this contract.
  Release assembly showed one rounding instruction and eight FMAs.
  The existing golden matched 11,280 words and three refusals.
- Selected: 1,005 + 12 **24.23 s**, 1,984 + 64 **47.28 s** and
  4,032 + 64 **93.75 s** (~336/691 billion cycles at 2K/4K).
  Independent 1K control passed. Both trials and the selection matched
  previous 2K/4K IDs, text, length stops and 2,047/4,095 commits.
  Variable host load; not a matched speedup estimate.
- Managed FP8 state and indexed BF16 0.8B/2B replays with trained
  K=1 passed. Pressure 23 → 47, exact peers/retry, mixed cancellation
  at 124 long IDs and both HTTP 503/recovery controls passed. Completed
  SDK cases released to 15,995,671 host bytes.
- 8,128 + 64 loaded at 1,383,582,334 reserved bytes and hit 165 s.
  No terminal or release claim. W8A8 was 47% of sampled user cycles
  overall and 39% in the last ~45 s; late BF16 dots and PV each 14%.

All 13 isolated workspace phases passed. CPU needed one warm retry
at the 165 s cap. No GPU execution.

## Packed prompt rows and native gates — 26 Dec

Same [private L5 SDK setup](#register-tiled-pv-and-native-softmax--25-dec).
Share a weight across eight state-only prompt rows; on staging
pressure try four, then one. Two groups of four attend only to
their own causal prefixes. Still one admitted root per turn.

- Eight rows alone: 1,984 + 64 in **48.84 s**, 4,032 + 64 in **93.28 s**.
  Pack each pair of activation vectors in weight-consumption order
  instead. Sampled tile cycles fell from ~145/293 to ~125/244 billion.
  Release: 16 conversions, 128 vector FMAs, three separate multiplies
  and the ordered block add. No packed weight copy.
- The native SiLU wrapper jumped to a baseline iterator with library
  rounding and eight FMA calls per ordinary lane. Keep the loop in
  AVX2/FMA for SiLU and sigmoid; retain SLEEF and the original sigmoid
  scalar tail, not GGML/vLLM approximations. Both release loops used
  hardware rounding and FMAs. Gate goldens passed.
- Selected: 1,005 + 12 **19.82 s**, 1,984 + 64 **39.52 s**,
  4,032 + 64 **75.03 s** (~290/573 billion cycles at 2K/4K).
  Independent 1K control passed. Both builds matched the previous
  2K/4K IDs, text, length stops and 2,047/4,095 commits. Variable
  load; not a matched speedup estimate.
- Managed FP8 matched all 42 domains after restore and full-copy
  replay at frontiers 319–326. Cancellation, serial fallback,
  indexed BF16 0.8B/2B and trained K=1 passed. Pressure 23 → 47,
  peers/retry, mixed cancellation at 124 long IDs and both HTTP
  503/recovery controls passed. Completed requests released to
  15,995,671 host bytes.
- 8,128 + 64 loaded at 1,383,582,334 bytes but hit 165 s. No
  terminal result or release claim. W8A8 took 42% of sampled user
  cycles overall; late W8A8/BF16 dots/PV took 33/21/16%. Last tiled
  sample at ~163 s. The final second showed single-row projections
  and packed BF16 dots, not a count of delivered IDs.

All 13 isolated workspace phases passed. CPU needed one warm retry
at the 165 s cap during `run_unified`. No GPU execution.

## Shared QKV and eight-position attention — 26 Dec

**8,128 prompt IDs + 64 generated in 155.45 s at 2 GiB.** The
unprofiled SDK run verified input IDs, decoded text, usage, length
stop and 8,191 model tokens and committed roots. Shutdown restored
the baseline. One completed request, not independent output parity
or a latency guarantee. No public route or matched vLLM result.

Same [private L5 SDK setup](#packed-prompt-rows-and-native-gates--26-dec).
One slot shares dynamic Q/K/V projections, retaining per-head norms,
per-position RoPE and one root per turn. Reuse each KV traversal across
eight positions. AVX2 keeps four queries per PV register group with
unfused products. Each query retains its own softmax extent and PV tail.
GGML and vLLM CPU tiling informed reuse, not the arithmetic.

- QKV and KV prefetch alone: 2K/4K 38.10/73.68 s. Blocking four
  activation groups across 16 outputs: 37.63/73.55 s, but the tile
  cost ~130/273 vs ~129/261 billion sampled user cycles. Keep the
  tested panel dormant. Both trials hit 165 s at 8K.
- Selected: stream one output, reduce eight independent rows in
  registers (offsets 4, 2, 1), retain all three scale multiplies.
  1,005 + 12 **24.12 s** (slower than 19.82 s), 1,984 + 64 **36.57 s**,
  4,032 + 64 **71.67 s** (~258/524 billion cycles at 2K/4K).
  Independent 1K control passed. All three builds matched prior 2K/4K
  IDs, text, stops and 2,047/4,095 commits. Load varied; not matched A/B.
- Eight cached contexts matched serial bits. Managed snapshot/restore
  matched all 42 domains. Indexed BF16 0.8B/2B and trained K=1 passed
  on the shared QKV change. Pressure 23 → 47, exact peers/retry,
  mixed cancellation at 124 long IDs and both HTTP 503/recovery
  controls passed. Completed SDK cases released to 15,995,671 bytes.
- Profiled 8,128 + 64 loaded at 1,383,582,334 bytes but hit 165 s
  during tiled work. Late W8A8/BF16 dots/PV: 38/9/14% of sampled
  user cycles. No terminal or release claim for interrupted runs.

All 13 isolated workspace phases passed. CPU passed on one warm
retry after reaching 165 s in `run_unified`. No GPU execution.

## Concurrent 2K delivery — 26 Dec

L5, `b6879fcd`, same 2 GiB private SDK and four Rayon threads.
`private_fp8_raw_overlap` completed in **140.28 s**. Two active
slots interleaved one-token advances, not parallel drafts.

- First and last 1,984 IDs of the 8K raw workload. Reused the
  [first isolated result](#shared-qkv-and-eight-position-attention--26-dec);
  the second took 42.81 s. Both paired streams matched all 64 IDs,
  text, usage and length stops. Only prompts went to the worker.
- Both live after feedback: 3,971 commits, at least 137,969,664
  state bytes, 1,523,408,584 reserved host bytes (not peak or RSS).
  4,094 total commits, no failures or cancellations. Shutdown
  restored 15,995,671 bytes. No change to code or public routing.

## Raw 4K repetition — 26 Dec

Reused the [private SDK result](#shared-qkv-and-eight-position-attention--26-dec)
on the first 4,032 raw IDs of `docs/WHITEPAPER.md`. Both checkpoint
tokenizers agreed. Over 64 new tokens, [repeated four-token windows](#raw-continuations--23-dec)
were **39/61 FP8, 3/61 official BF16, 0/61 held-out source**. Both
greedy runs reached the length limit without EOS or the chat delimiter.

- They diverged at decision one: FP8 chose `/` (14), BF16 chose
  ` mapping` (12366). Given the preceding FP8 IDs instead, BF16
  agreed on **61/64** choices. Only decisions 1, 8 and 11 differed.
  BF16 also preferred every token in the remaining 53, including
  the repeated `-block` pattern.
- L5, isolated CPU, Transformers 5.20.2, PyTorch 2.14 eager, eight
  threads, original 284 BF16 and 36 F32 tensors. One-process prefill
  hit 165 s. Ran all 4,032 positions through six groups of four
  layers, carrying hidden states, then restored all 48 cache tensors
  bitwise for each branch. Applied final norm once before readout.
  All segmented processes passed.
- This shows sensitivity to early decisions, not a missed stop.
  BF16 used bulk prefill; the SDK used ordered W8A8. The comparison
  does not isolate quantization or qualify general output quality.

## Release measurements and checks — 13 Dec

Ryzen 7 5800H, four Rayon threads. Separate A/B/B/A comparisons;
do not multiply the speedups.

- All 150 projections on the above real inputs, 8 passes per arm
  visit, portable branch vs selected (16 observations each):
  median **93.267 → 26.668 ms** (3.50×). Binding excluded.
- Same selected W8A8 in both arms, before/after shared BF16 fast path:
  first 12 aligned France forwards per visit including prepare and
  publication, 24 observations each, median **248.489 → 114.006 ms**
  (2.18×). Loading and result writes excluded. All logits at every
  step and 42 final state domains byte-identical. Final optimized
  replay also matched pre-optimization Rust logits and generated IDs
  for both full traces. Not long-context, serving or vendor speed.
- Release `qwen_original_owned` (3 incl. ignored real source):
  config/file disagreement, unsupported static or missing exclusions,
  foreign and stale publication, dropped proposal, invalid token,
  independent continuation, full domains, Paris ID and release.
  Reproduce under the private harness with
  `cargo test --locked --offline --release -p zerogravity-model-qwen35 --features cpu,source-binding --test qwen_original_owned -- --include-ignored`
  using the pinned managed snapshot and existing 96 GiB cache policy.
- CPU cache-feature library 133 passed/12 ignored, Qwen CPU +
  source-binding library 202 passed/1 ignored, both all-target Clippy
  clean. Assembled private-network `scripts/check.sh` all 13 phases
  passed 21:14:30–21:33:27 Singapore. Initial test closure borrow
  fixed before these gates. Auxiliary PyTorch reduction probe aborted
  at import on a non-monotonic clock; rerun pinned to one CPU passed.
- Still open: broader quality/context, product admission, GPU consumers
  and matched serving.
