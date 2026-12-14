# Qwen4-35B-A3B text sources · 14 Dec 2026

Public listings, configuration, tokenizer documentation, compatibility
template and tensor index only. No weight download, remote code execution,
GGUF header inspection or model qualification. Both listings declare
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
- Next: validate a complete authenticated family before issuing a tensor
  map. Match one-based filenames to zero-based `split.no`, `split.count`
  and `split.tensors.count`; check the global count, duplicate names,
  architecture consistency and each file's own offsets, alignment and EOF.
  Preserve the ordered identity and shard leases; admit actual working
  sets, including gathered rows, rather than copying the full bundle.
  Reject partial families, mixed revisions and unbound companions.
  Do not infer the table location, dtype or optional scale from file size.
  Exercise with local split controls before seeking new weights.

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
