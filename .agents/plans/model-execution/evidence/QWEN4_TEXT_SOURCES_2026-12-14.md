# Qwen4-35B-A3B text sources · 14 Dec 2026

Public listings, configuration, tokenizer documentation, compatibility
template and tensor index only. No weight download, remote code execution,
published GGUF header inspection or model qualification. Both listings declare
Apache-2.0; check auxiliary assets separately.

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
| UD-Q4_K_XL first | 24,719,106,144 | 11,520,258,240 | 36,239,364,384 |
| UD-Q8_K_XL later | 40,530,169,952 | 21,760,487,616 | 62,290,657,568 |

- [Acquisition](../../../../crates/zerogravity-artifacts/src/acquisition/executor.rs)
  checks selected split filenames, not their internal directories.
  [Canonical loading](../../../../crates/zerogravity-artifacts/src/cache/manifest.rs)
  requires one GGUF, config and tokenizer. Even the smaller part exceeds
  the [4 GiB direct materialization limit](../../../../crates/zerogravity-artifacts/src/source_weights.rs).
  Raising it or concatenating files does not solve source ownership.
- [Split windows](SPLIT_GGUF_WINDOWS_2026-12-14.md) authenticate the
  complete family and bind each tensor to its own file. Do not infer
  table location, dtype or optional scale from file size.

## Source and lookup controls

- [Qwen4 adapter](../../../../crates/zerogravity-model-qwen35/src/qwen4/mod.rs):
  match an independently digested original config to typed primary
  `qwen4exp` metadata, trunk and optional draft roles. Check native
  axes, separate vs merged projections, one-based → zero-based PLE,
  U64 hash triples and contiguous head spans against the padded table.
  No Qwen3.5 plan, scaled lookup, tokenizer or generation grant.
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
  Strict Clippy and formatting passed. Assembled sweep deferred.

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
  order. Lower ID wins exact ties here. Add the separately sigmoid-gated
  shared output last. GGML Haswell `argsort_top_k` graph: 8/8 ranked IDs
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
  original weight, GPU or performance claim. Extended sweep pending.

## Text semantics to verify

- [Config][config] and indexed roles agree: width 2,048, four residual
  streams with rank 256, 40 trunk blocks. 30 gated delta blocks (16 key,
  32 value heads × 128, convolution width 4). Every fourth block starting
  at zero-based 3 has attention (16 Q / 2 KV × 256, rotary width 64)
  **and an indexer**. All 40 have routed and shared experts: top 8 of
  256 plus shared, intermediate widths 512. Do not count MTP as a trunk
  block or use the configured 1,048,576 positions as an admission grant.
- Indexer: four query heads, one key head × 128. Transformers' eager
  reference selects up to 512 complete four-token groups plus the visible
  tail. Test 2,051 vs 2,052 visible tokens: the latter first drops a
  complete group. Check causal masks, selection ties and split history.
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
[gen]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/generation_config.json
[gguf]: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad
